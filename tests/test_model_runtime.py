"""End-to-end paths using a tiny model and local synthetic count data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData
from lightning.pytorch import Trainer
from scipy.sparse import csr_matrix
from torch.utils.data import DataLoader

from scprint2 import scPRINT2
from scprint2.tasks import (
    Denoiser,
    Embedder,
    GeneEmbeddingExtractor,
    Generate,
    GNInfer,
    Imputer,
)
from scprint2.trainer import TrainingMode

ORGANISM = "NCBITaxon:9606"
LABEL = "cell_type_ontology_term_id"


@pytest.fixture
def model():
    """Create a small transformer with an expression and a classification head."""
    torch.manual_seed(42)
    return scPRINT2(
        genes={ORGANISM: [f"gene{i}" for i in range(16)]},
        organisms=[ORGANISM],
        d_model=32,
        nhead=2,
        num_heads_kv=2,
        nlayers=1,
        dropout=0,
        classes={LABEL: 2},
        label_decoders={LABEL: {0: "A", 1: "B"}},
        layers_cls=[16],
        freeze_embeddings=False,
    )


@pytest.fixture
def batch():
    """Use nonzero depths and a mixture of classes across four cells."""
    x = torch.arange(64).view(4, 16).float() % 7
    return {
        "x": x,
        "genes": torch.arange(16).repeat(4, 1),
        "depth": x.sum(1),
        "class": torch.tensor([[0], [1], [0], [1]]),
    }


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_inference_and_gradients(model, batch, device):
    """Check outputs and backpropagation on each available accelerator."""
    if (
        device != "cpu"
        and not (torch.cuda if device == "cuda" else torch.backends.mps).is_available()
    ):
        pytest.skip(f"{device} unavailable")
    model.to(device).eval()
    out = model(
        batch["genes"].to(device),
        batch["x"].to(device),
        req_depth=batch["depth"].to(device),
        do_class=True,
        get_gene_emb=True,
    )
    assert out["mean"].shape == (4, 16)
    assert out["mean"].device.type == device
    assert out["cls_output_" + LABEL].shape == (4, 2)
    assert out["output_cell_embs"].shape == (4, 2, 32)
    for key in ("mean", "disp", "zero_logits", "output_cell_embs"):
        assert torch.isfinite(out[key]).all()
    out["mean"].square().mean().backward()
    grad = model.gene_encoder.embeddings.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_fit_validate_checkpoint_and_predict(model, batch, tmp_path):
    """Exercise Lightning optimization, validation, serialization and prediction."""
    loader = DataLoader([batch, batch], batch_size=None)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        logger=False,
        callbacks=[TrainingMode(noise=[0.2], mask_ratio=[0.3], doplot=False)],
    )
    before = model.gene_encoder.embeddings.weight.detach().clone()
    trainer.fit(model, loader, loader)
    assert trainer.global_step == 2
    assert not torch.equal(before, model.gene_encoder.embeddings.weight)
    for key in ("train_loss", "val_loss"):
        assert torch.isfinite(trainer.callback_metrics[key])
    metrics = trainer.test(model, dataloaders=loader)
    assert np.isfinite(metrics[0]["test_loss"])
    path = tmp_path / "trained.ckpt"
    trainer.save_checkpoint(path)
    restored = scPRINT2.load_from_checkpoint(path, map_location="cpu")
    assert restored.genes == model.genes
    with torch.no_grad():
        for net in (model, restored):
            net.eval().on_predict_epoch_start()
            net.predict_step(batch, 0)
    torch.testing.assert_close(restored.embs[LABEL], model.embs[LABEL])
    torch.testing.assert_close(restored.expr_pred[0], model.expr_pred[0])


@pytest.mark.parametrize(
    "task",
    ["embed", "denoise", "network", "genes", "masking", "generative", "generate"],
)
def test_anndata_inference(model, batch, task):
    """Use the public task APIs on sparse counts without a registry."""
    adata = AnnData(
        X=csr_matrix(batch["x"].numpy()),
        obs=pd.DataFrame(
            {"organism_ontology_term_id": [ORGANISM] * 4}, index=list("abcd")
        ),
        var=pd.DataFrame(
            {"organism": ORGANISM, "symbol": model.genes}, index=model.genes
        ),
    )
    options = dict(
        batch_size=2, num_workers=0, how="some", genelist=model.genes, use_knn=False
    )
    if task == "embed":
        result, _ = Embedder(
            **options, max_len=16, pred_embedding=[LABEL], doplot=False, doclass=False
        )(model, adata)
        emb = result.obsm["scprint_emb"]
        assert emb.shape == (4, 32) and np.isfinite(emb).all()
    elif task == "denoise":
        _, _, result = Denoiser(**options, max_len=16)(model, adata)
        assert result.shape == adata.shape
        assert result.obs_names.equals(adata.obs_names)
        with torch.no_grad():
            expected = model(
                batch["genes"],
                batch["x"],
                req_depth=batch["depth"] * 4,
                depth_mult=batch["depth"] * 4,
            )
        np.testing.assert_allclose(
            result.layers["scprint_mu"], expected["mean"].numpy(), rtol=1e-5, atol=1e-5
        )
    elif task == "genes":
        # The shorter final batch must contribute in proportion to its cell count.
        extract = GeneEmbeddingExtractor(
            genelist=model.genes[::-1], batch_size=3, num_workers=0
        )
        cells = extract(model, adata)
        extract.average = True
        average = extract(model, adata)
        assert list(cells.var_names) == model.genes
        np.testing.assert_allclose(
            average.varm["scprint_emb"], cells.uns["all_embeddings"].mean(0), atol=1e-6
        )
    elif task in ("generative", "masking"):
        impute = Imputer(
            genes_to_use=model.genes[:12],
            genes_to_impute=model.genes[12:],
            method=task,
            batch_size=3,
            num_workers=0,
            use_knn=False,
        )
        _, result = impute(model, adata)
        assert result.obs_names.equals(adata.obs_names)
        # Withheld counts must not leak into the model via library size.
        changed = adata.copy()
        changed.X = csr_matrix(adata.X.toarray() + np.array([0] * 12 + [100] * 4))
        _, repeated = impute(model, changed)
        np.testing.assert_allclose(
            result.layers["scprint_mu"], repeated.layers["scprint_mu"]
        )
        assert set(model.genes[12:]).issubset(result.var_names)
        assert np.isfinite(result.layers["scprint_mu"]).all()
    elif task == "generate":
        # Unequal latent widths must be decoded before stacking tokens.
        model = scPRINT2(
            **{**model.hparams, "compress_class_dim": {"default": 8, LABEL: 12}}
        )
        embedded, _ = Embedder(**options, max_len=16, doplot=False, doclass=False)(
            model, adata
        )
        result = Generate(model.genes[:8], batch_size=2)(model, embedded)
        assert result.shape == (4, 8)
        assert np.isfinite(result.X).all()
    else:
        result = GNInfer(
            **options, num_genes=16, head_agg="mean_full", filtration="none"
        )(model, adata)
        assert result.varp["GRN"].shape == (16, 16)


def test_zero_depth_and_default_depth(model, batch):
    """Empty selected gene sets must not introduce NaNs in other predictions."""
    batch["x"][0] = 0
    with torch.no_grad():
        out = model.eval()(batch["genes"], batch["x"])
    assert torch.isfinite(out["mean"]).all()
    assert out["mean"][0].count_nonzero() == 0


def test_pretrained_checkpoint():
    """Smoke-test a local small-v2 checkpoint without any network requests."""
    path = Path(__file__).with_name("small-v2.ckpt")
    if not path.exists():
        pytest.skip("place small-v2.ckpt next to the test to check pretrained weights")
    model = scPRINT2.load_from_checkpoint(
        path, map_location="cpu", precpt_gene_emb=None, gene_pos_file=None
    ).eval()
    genes = torch.arange(128).repeat(2, 1)
    with torch.no_grad():
        out = model(genes, genes.float() % 5, do_class=True)
    assert out["mean"].shape == genes.shape
    assert torch.isfinite(out["mean"]).all()
    assert torch.isfinite(out["cls_output_" + LABEL]).all()


def test_cli_finetune_and_embed(model, batch, tmp_path):
    """Run both CLI commands with a local checkpoint and aligned H5AD file."""
    import lightning

    from scprint2.__main__ import main

    adata = AnnData(
        X=csr_matrix(batch["x"].numpy()),
        obs=pd.DataFrame(
            {
                "organism_ontology_term_id": ORGANISM,
                LABEL: ["A", "B", "A", "B"],
                "batch": "sample",
            },
            index=list("abcd"),
        ),
        var=pd.DataFrame({"organism": ORGANISM}, index=model.genes),
    )
    adata.write_h5ad("cells.h5ad")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning.__version__,
        },
        "initial.ckpt",
    )
    args = [
        "--adata=cells.h5ad",
        "--preprocessed=true",
        "--output_filename=sample",
        "--max_len=12",
        "--num_workers=0",
        "--batch_size=2",
    ]
    main(
        [
            "finetune",
            "--ckpt_path=initial.ckpt",
            "--num_epochs=1",
            "--frac_train=0.5",
            *args,
        ]
    )
    tuned = scPRINT2.load_from_checkpoint("sample_finetuned.ckpt", map_location="cpu")
    assert not torch.equal(
        tuned.gene_encoder.embeddings.weight, model.gene_encoder.embeddings.weight
    )
    main(
        [
            "embed",
            "--ckpt_path=sample_finetuned.ckpt",
            "--doplot=false",
            "--doclass=false",
            *args,
        ]
    )
    from anndata import read_h5ad

    result = read_h5ad(tmp_path / "sample_embedded.h5ad")
    assert result.obs_names.equals(adata.obs_names)
    assert np.isfinite(result.obsm["scprint_emb"]).all()
