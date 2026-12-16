import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from anndata import AnnData
from scdataloader.data import SimpleAnnDataset
from simpler_flash import FlashTransformer
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

from ._model_genes import inference_collator


class GeneEmbeddingExtractor:
    def __init__(
        self,
        genelist: list[str],
        batch_size: int = 64,
        num_workers: int = 8,
        save_every: int = 4_000,
        average: bool = False,
        save_dir: str = None,
        use_knn: bool = False,
    ):
        """
        Args:
            genelist (list[str]): List of genes to restrict to.
            batch_size (int): Batch size for the DataLoader. Defaults to 64.
            num_workers (int): Number of workers for DataLoader. Defaults to 8.
            save_every (int): Save embeddings every `save_every` batches. Defaults to 4000.
            average (bool): Whether to average embeddings across all cells. Defaults to False.
            save_dir (str): Directory to save embeddings. If None, embeddings are not saved. Defaults to None.
            use_knn (bool): Whether to use k-nearest neighbors information. Defaults to False.

        """
        self.genelist = genelist
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.save_every = save_every
        self.average = average
        self.save_dir = save_dir
        self.use_knn = use_knn

    def __call__(self, model, adata):
        """Return gene embeddings in model order, optionally averaged over cells.

        Per-cell tensors are stored in uns["all_embeddings"] and averages in
        varm["scprint_emb"]. When splitting the output, return the last chunk.
        """
        model.eval()
        model.pred_log_adata = False
        model.predict_mode = "none"

        # Determine which genes to use
        requested = set(self.genelist)
        gene_list = [g for g in model.genes if g in requested]
        if len(gene_list) == 0:
            raise ValueError("No overlap between provided gene_list and model.genes")

        # Set up dataset and dataloader
        # If needed, ensure adata.obs contains 'organism_ontology_term_id' or adapt Collator arguments
        if "organism_ontology_term_id" not in adata.obs:
            # Assign a default organism if needed
            adata.obs["organism_ontology_term_id"] = (
                "NCBITaxon:9606"  # or your relevant organism ID
            )

        adataset = SimpleAnnDataset(adata, obs_to_output=["organism_ontology_term_id"])
        col = inference_collator(
            model,
            adata,
            max_len=0,
            how="some",
            genelist=gene_list,
        )
        dataloader = DataLoader(
            adataset,
            collate_fn=col,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )

        all_embeddings = []
        expr = []
        model.on_predict_epoch_start()
        count = 0
        full_embeddings = None
        dtype = (
            torch.float16
            if isinstance(model.transformer, FlashTransformer)
            else torch.float32
        )
        # Use autocast to ensure half precision if required by the model
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=model.device.type,
                dtype=dtype,
                enabled=model.device.type == "cuda",
            ),
        ):
            for index, batch in enumerate(dataloader):
                gene_pos, expression, depth = (
                    batch["genes"].to(model.device),
                    batch["x"].to(model.device),
                    batch["depth"].to(model.device),
                )

                # Run encode_only to get transformer outputs
                output = model(
                    gene_pos=gene_pos,
                    expression=expression,
                    req_depth=depth,
                    depth_mult=expression.sum(1),
                    get_gene_emb=True,
                )
                # transformer_output shape: (B, cell_embs_count + num_genes, d_model)
                # Extract gene embeddings:
                gene_embeddings = output["gene_embedding"]
                # shape: (B, num_genes, d_model)
                if self.average:
                    if full_embeddings is None:
                        # Sum first so a partial last batch has the right weight.
                        full_embeddings = gene_embeddings.float().sum(dim=0)
                    else:
                        full_embeddings += gene_embeddings.float().sum(dim=0)
                    count += len(gene_embeddings)
                else:
                    all_embeddings.append(gene_embeddings.cpu().numpy())
                expr.append(batch["x"].numpy())
                if (
                    (len(all_embeddings) * self.batch_size) >= self.save_every
                    and not self.average
                    and index + 1 < len(dataloader)
                ):
                    # Save embeddings to disk or process them as needed
                    ad = AnnData(
                        X=np.concatenate(expr, axis=0),
                        var=pd.DataFrame(index=gene_list),
                        uns={"all_embeddings": np.concatenate(all_embeddings, axis=0)},
                    )
                    if self.save_dir is None:
                        print(
                            "reached max len, need to save embeddings but did not specify save_dir"
                        )
                        print("using default save_dir: ./data/")
                        self.save_dir = "./data/"
                    if not os.path.exists(self.save_dir):
                        os.makedirs(self.save_dir)
                    ad.write_h5ad(
                        os.path.join(self.save_dir, f"embeddings_{count}.h5ad")
                    )
                    count += 1
                    del ad
                    all_embeddings = []
                    expr = []
                del output
                torch.cuda.empty_cache()
        ad = AnnData(
            X=np.concatenate(expr, axis=0),
            var=pd.DataFrame(index=gene_list),
            uns=(
                {"all_embeddings": np.concatenate(all_embeddings, axis=0)}
                if not self.average
                else None
            ),
            varm={"scprint_emb": full_embeddings.cpu().numpy() / count}
            if self.average
            else None,
        )
        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)
            ad.write_h5ad(os.path.join(self.save_dir, f"embeddings_{count}.h5ad"))
            print("save {} embeddings files under {}".format(count, self.save_dir))
        return ad
