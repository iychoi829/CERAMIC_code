#!/usr/bin/env python
"""Assign every TCGA training patient to its nearest prototype in each Stage 1 codebook.

Inputs (written by run_stage1_tcga.py into $CERAMIC_ROOT/checkpoints/<ckpt_dir_name>/):
    tcga_train_text_embeds.pt, tcga_train_raw_omics_data.pt, tcga_train_img_features.pt
    tcga_text_projector.pt, tcga_omics_encoder.pt, tcga_omics_projector.pt, tcga_img_projector.pt
    tcga_text_codebook.pt, tcga_omics_codebook.pt, tcga_img_codebook.pt
Outputs ($CERAMIC_ROOT/outputs/interpretability/, the layout read by figures/):
    gsea_results/omics_codebook_assignments.npy
    text_interp_results/codebook_assignments.npy
    image_interp_results/image_codebook_assignments.npy   (-1 for patients without a slide)

Assignment uses cosine similarity, the same rule as Stage 2 retrieval.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from ceramic.models.encoders import OmicsEncoder, Projector

PROJ_DIM = 2048


def load_codebook(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        obj = next(v for v in obj.values() if torch.is_tensor(v) and v.ndim == 2)
    return obj.float()


def load_module(module, path):
    module.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    return module.eval()


@torch.no_grad()
def assign(features, codebook):
    sim = F.normalize(features, dim=-1) @ F.normalize(codebook, dim=-1).T
    return sim.argmax(dim=-1).numpy()


def main():
    root = os.environ.get("CERAMIC_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=os.path.join(root, "checkpoints", "stage1"))
    ap.add_argument("--out_dir", default=os.path.join(root, "outputs", "interpretability"))
    args = ap.parse_args()
    ck = lambda name: os.path.join(args.ckpt_dir, name)

    text = torch.load(ck("tcga_train_text_embeds.pt"), map_location="cpu", weights_only=False).float()
    omics = torch.load(ck("tcga_train_raw_omics_data.pt"), map_location="cpu", weights_only=False).float()
    img = torch.load(ck("tcga_train_img_features.pt"), map_location="cpu", weights_only=False).float()

    text_proj = load_module(Projector(text.shape[1], PROJ_DIM), ck("tcga_text_projector.pt"))
    omics_enc = load_module(OmicsEncoder(input_dim=omics.shape[1], output_dim=768), ck("tcga_omics_encoder.pt"))
    omics_proj = load_module(Projector(768, PROJ_DIM), ck("tcga_omics_projector.pt"))
    img_proj = load_module(Projector(img.shape[1], PROJ_DIM), ck("tcga_img_projector.pt"))

    with torch.no_grad():
        text_a = assign(text_proj(text), load_codebook(ck("tcga_text_codebook.pt")))
        omics_a = assign(omics_proj(omics_enc(omics)), load_codebook(ck("tcga_omics_codebook.pt")))
        has_img = (img.abs().sum(dim=1) > 0).numpy()
        img_a = np.full(len(img), -1, dtype=np.int64)
        img_a[has_img] = assign(img_proj(img[torch.from_numpy(has_img)]), load_codebook(ck("tcga_img_codebook.pt")))

    for sub, name, arr in [("gsea_results", "omics_codebook_assignments.npy", omics_a),
                           ("text_interp_results", "codebook_assignments.npy", text_a),
                           ("image_interp_results", "image_codebook_assignments.npy", img_a)]:
        d = os.path.join(args.out_dir, sub)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, name), arr)
        used = len(set(arr[arr >= 0].tolist()))
        print(f"{sub}/{name}: N={len(arr)}, prototypes used={used}")


if __name__ == "__main__":
    main()
