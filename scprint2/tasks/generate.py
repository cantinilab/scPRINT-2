import os
from typing import Any, Dict, List, Optional

import bionty as bt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import torch
from anndata import AnnData, concat
from scdataloader import Collator, Preprocessor
from scdataloader.data import SimpleAnnDataset
from scdataloader.utils import get_descendants, random_str
from scipy.stats import spearmanr
from simpler_flash import FlashTransformer
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

FILE_LOC = os.path.dirname(os.path.realpath(__file__))


class Generate:
    def __init__(
        self,
        genelist: List[str],
        batch_size: int = 64,
        embedding_to_use: List[str] = [
            "all",
        ],
    ):
        """
        Embedder a class to embed and annotate cells using a model

        Args:
            genelist (List[str]): The list of genes for which to generate expression data.
            batch_size (int, optional): The size of the batches to be used in the DataLoader. Defaults to 64.
            embedding_to_use (List[str], optional): The list of embeddings to be used for generating expression. Defaults to ["all"].
        """
        self.batch_size = batch_size
        self.embedding_to_use = embedding_to_use
        self.genelist = genelist if genelist is not None else []

    def __call__(self, model: torch.nn.Module, adata: AnnData) -> AnnData:
        """Generate counts from cell embeddings in the order expected by the decoder.

        Pass the per-token embeddings produced by Embedder with pred_embedding=["all"].
        The returned AnnData has one column per requested gene and retains cell IDs.
        """
        model.predict_mode = "none"
        model.eval()
        model.on_predict_epoch_start()
        device = model.device.type
        dtype = (
            torch.float16
            if isinstance(model.transformer, FlashTransformer)
            else model.dtype
        )
        if self.embedding_to_use == ["all"]:
            # _generate expects the other token first, then one per class.
            use = ["scprint_emb_" + key for key in ["other", *model.classes]]
        else:
            use = self.embedding_to_use
        res = []
        with (
            torch.no_grad(),
            torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"),
        ):
            gene_pos = torch.tensor(
                [model.genes.index(g) for g in self.genelist],
            ).to(device=device)
            gene_pos = gene_pos.unsqueeze(0).repeat_interleave(self.batch_size, 0)
            req_depth = torch.as_tensor(
                np.asarray(adata.X.sum(1)).reshape(-1), device=device, dtype=model.dtype
            )

            for start in tqdm(range(0, adata.n_obs, self.batch_size)):
                embeddings = []
                end = min(start + self.batch_size, adata.n_obs)
                for emb in use:
                    token = torch.as_tensor(
                        adata.obsm[emb][start:end], device=device, dtype=model.dtype
                    )
                    # Embedder stores the default VAE encoder state, class
                    # means, and the inputs to finite scalar quantization.
                    if model.compressor is not None and self.embedding_to_use == [
                        "all"
                    ]:
                        key = emb.removeprefix("scprint_emb_")
                        key = "default" if key == "other" else key
                        if key in model.compressor:
                            codec = model.compressor[key]
                            if hasattr(codec, "fc_mu"):
                                if key == "default":
                                    token = codec.fc_mu(token)
                                token = codec.decoder(token)
                            elif key != "default":
                                token = codec.project_out(codec.quantize(token))
                    embeddings.append(token.unsqueeze(1))
                embeddings = torch.concat(embeddings, dim=1).to(device=device)

                output = model._generate(
                    gene_pos=gene_pos[0 : end - start, :],
                    cell_embs=embeddings,
                    depth_mult=req_depth[start:end],
                    req_depth=req_depth[start:end],
                    metacell_token=None,
                )
                res.append(
                    torch.concat(
                        [
                            output["mean"].detach().cpu().unsqueeze(0),
                            output["disp"].detach().cpu().unsqueeze(0),
                            output["zero_logits"].detach().cpu().unsqueeze(0),
                        ]
                    )
                    if "disp" in output
                    else output["mean"].detach().cpu().unsqueeze(0)
                )
                torch.cuda.empty_cache()
        res = torch.concat(res, dim=1)
        pred_adata = AnnData(
            X=res[0, :, :].numpy(),
            obs=adata.obs.copy(),
            var=pd.DataFrame(
                index=pd.Index(self.genelist),
            ),
            layers=None
            if res.shape[0] == 1
            else {
                "disp": res[1, :, :].numpy(),
                "zero_logits": res[2, :, :].numpy(),
            },
        )
        return pred_adata
