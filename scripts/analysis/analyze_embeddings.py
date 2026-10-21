#!/usr/bin/env python
"""Script 3: Analyze embedding quality using trained TCGA CERAMIC model.

- Load codebooks + projectors from Stage 1 checkpoints
- Load training embeddings (saved during Stage 1)
- Simulate imputation: for each sample, pretend one modality is missing,
  impute via codebook, compare imputed vs real projected embedding.
- Compute L2 distance and cosine similarity between imputed and real.
- Save embeddings + statistics for later visualization.
"""

import os
import pickle
import sys

import numpy as np
import torch
import torch.nn.functional as F

BASE_DIR = os.environ.get("CERAMIC_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints", os.environ.get("CKPT_DIR_NAME", "stage1"))
OUT_DIR = os.path.join(BASE_DIR, "analysis_results")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)


def load_codebook(path):
    """Load a codebook checkpoint, handling dict or raw tensor."""
    if not os.path.exists(path):
        print(f"  Codebook not found: {path}")
        return None
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(loaded, dict) and "codebook" in loaded:
        return loaded["codebook"]
    elif torch.is_tensor(loaded):
        return loaded
    else:
        print(f"  Unknown codebook format at {path}")
        return None


def load_projector(path, input_dim, output_dim):
    """Load a Projector checkpoint."""
    from ceramic.models.encoders import Projector
    proj = Projector(input_dim, output_dim)
    if os.path.exists(path):
        proj.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        return proj
    print(f"  Projector not found: {path}")
    return None


def load_encoder(path, input_dim, output_dim=768):
    """Load an OmicsEncoder checkpoint."""
    from ceramic.models.encoders import OmicsEncoder
    enc = OmicsEncoder(input_dim=input_dim, output_dim=output_dim)
    if os.path.exists(path):
        enc.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        return enc
    print(f"  Encoder not found: {path}")
    return None


def codebook_impute(available_features, codebook, temperature=0.1):
    """Impute using cosine similarity to codebook entries.

    available_features: [N, D]
    codebook: [K, D]
    Returns: [N, D]
    """
    feat_norm = F.normalize(available_features, dim=-1, eps=1e-8)
    cb_norm = F.normalize(codebook, dim=-1, eps=1e-8)
    sim = torch.matmul(feat_norm, cb_norm.T)  # [N, K]
    weights = F.softmax(sim / temperature, dim=-1)
    imputed = torch.matmul(weights, codebook)  # [N, D]
    return imputed


def compute_metrics(real, imputed):
    """Compute L2 distance and cosine similarity between real and imputed."""
    l2 = torch.norm(real - imputed, dim=-1)  # [N]
    cos = F.cosine_similarity(real, imputed, dim=-1)  # [N]
    return l2, cos


def main():
    print("=" * 70)
    print("EMBEDDING QUALITY ANALYSIS (TCGA)")
    print("=" * 70)

    PROJ_DIM = 2048

    # Load codebooks
    print("\nLoading codebooks...")
    text_cb = load_codebook(os.path.join(CKPT_DIR, "tcga_text_codebook.pt"))
    omics_cb = load_codebook(os.path.join(CKPT_DIR, "tcga_omics_codebook.pt"))
    img_cb = load_codebook(os.path.join(CKPT_DIR, "tcga_img_codebook.pt"))

    codebooks = {"text": text_cb, "omics": omics_cb, "image": img_cb}
    for name, cb in codebooks.items():
        if cb is not None:
            print(f"  {name} codebook: shape={cb.shape}")
        else:
            print(f"  {name} codebook: NOT LOADED")

    # Load projectors
    print("\nLoading projectors...")
    text_proj = load_projector(os.path.join(CKPT_DIR, "tcga_text_projector.pt"), 768, PROJ_DIM)
    omics_proj = load_projector(os.path.join(CKPT_DIR, "tcga_omics_projector.pt"), 768, PROJ_DIM)
    img_proj = load_projector(os.path.join(CKPT_DIR, "tcga_img_projector.pt"), 1024, PROJ_DIM)

    # Load omics encoder
    print("\nLoading omics encoder...")
    omics_enc = load_encoder(os.path.join(CKPT_DIR, "tcga_omics_encoder.pt"), 216, 768)

    # Load raw training data saved during Stage 1
    print("\nLoading training embeddings/features...")
    text_embeds_path = os.path.join(CKPT_DIR, "tcga_train_text_embeds.pt")
    omics_raw_path = os.path.join(CKPT_DIR, "tcga_train_raw_omics_data.pt")
    img_features_path = os.path.join(CKPT_DIR, "tcga_train_img_features.pt")

    text_embeds = None
    omics_raw = None
    img_features = None

    if os.path.exists(text_embeds_path):
        text_embeds = torch.load(text_embeds_path, map_location="cpu", weights_only=False)
        print(f"  text_embeds: {text_embeds.shape}")
    else:
        print(f"  text_embeds not found at {text_embeds_path}")

    if os.path.exists(omics_raw_path):
        omics_raw = torch.load(omics_raw_path, map_location="cpu", weights_only=False)
        print(f"  omics_raw: {omics_raw.shape}")
    else:
        print(f"  omics_raw not found at {omics_raw_path}")

    if os.path.exists(img_features_path):
        img_features = torch.load(img_features_path, map_location="cpu", weights_only=False)
        print(f"  img_features: {img_features.shape}")
    else:
        print(f"  img_features not found at {img_features_path}")

    # Project features into shared space
    print("\nProjecting features into shared 2048d space...")
    with torch.no_grad():
        projected = {}
        if text_embeds is not None and text_proj is not None:
            projected["text"] = text_proj(text_embeds)
            print(f"  text_projected: {projected['text'].shape}")

        if omics_raw is not None and omics_enc is not None and omics_proj is not None:
            omics_encoded = omics_enc(omics_raw)
            projected["omics"] = omics_proj(omics_encoded)
            print(f"  omics_projected: {projected['omics'].shape}")

        if img_features is not None and img_proj is not None:
            projected["image"] = img_proj(img_features)
            print(f"  image_projected: {projected['image'].shape}")

    # Find common sample count (min across modalities)
    n_samples_list = [v.shape[0] for v in projected.values()]
    if not n_samples_list:
        print("ERROR: No projected features available. Exiting.")
        return
    N = min(n_samples_list)
    print(f"\nUsing {N} samples (min across modalities)")

    # Trim to common size
    for k in projected:
        projected[k] = projected[k][:N]

    # ──────────────────────────────────────────────
    # Imputation analysis: for each modality, pretend it's missing,
    # impute from the other two, compare with real
    # ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("IMPUTATION QUALITY ANALYSIS")
    print("=" * 70)

    modality_names = sorted(projected.keys())
    imputation_results = {}

    for missing_mod in modality_names:
        if codebooks.get(missing_mod) is None:
            print(f"\n  Skipping {missing_mod} (no codebook)")
            continue

        real = projected[missing_mod]
        cb = codebooks[missing_mod]
        available_mods = [m for m in modality_names if m != missing_mod]

        if not available_mods:
            continue

        print(f"\n--- Missing: {missing_mod} (imputed from {available_mods}) ---")

        # Average imputation from available modalities
        imputed_sum = torch.zeros_like(real)
        n_available = 0
        per_mod_results = {}

        for avail_mod in available_mods:
            avail_feat = projected[avail_mod]
            imputed = codebook_impute(avail_feat, cb)
            l2, cos = compute_metrics(real, imputed)
            per_mod_results[avail_mod] = {
                "l2_mean": l2.mean().item(),
                "l2_std": l2.std().item(),
                "cos_mean": cos.mean().item(),
                "cos_std": cos.std().item(),
            }
            print(f"  From {avail_mod}:")
            print(f"    L2 distance:      {l2.mean():.4f} +/- {l2.std():.4f}")
            print(f"    Cosine similarity: {cos.mean():.4f} +/- {cos.std():.4f}")
            imputed_sum += imputed
            n_available += 1

        # Combined (average of all available)
        combined_imputed = imputed_sum / n_available
        l2_combined, cos_combined = compute_metrics(real, combined_imputed)
        print(f"  Combined (avg of {n_available} modalities):")
        print(f"    L2 distance:      {l2_combined.mean():.4f} +/- {l2_combined.std():.4f}")
        print(f"    Cosine similarity: {cos_combined.mean():.4f} +/- {cos_combined.std():.4f}")

        imputation_results[missing_mod] = {
            "per_modality": per_mod_results,
            "combined_l2_mean": l2_combined.mean().item(),
            "combined_l2_std": l2_combined.std().item(),
            "combined_cos_mean": cos_combined.mean().item(),
            "combined_cos_std": cos_combined.std().item(),
        }

    # ──────────────────────────────────────────────
    # Feature statistics
    # ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PROJECTED FEATURE STATISTICS")
    print("=" * 70)
    feature_stats = {}
    for mod_name in modality_names:
        feat = projected[mod_name]
        norms = feat.norm(dim=-1)
        feature_stats[mod_name] = {
            "mean_norm": norms.mean().item(),
            "std_norm": norms.std().item(),
            "mean": feat.mean().item(),
            "std": feat.std().item(),
            "min": feat.min().item(),
            "max": feat.max().item(),
        }
        print(f"\n  {mod_name}:")
        print(f"    Mean L2 norm: {norms.mean():.4f} +/- {norms.std():.4f}")
        print(f"    Mean value:   {feat.mean():.6f} +/- {feat.std():.4f}")
        print(f"    Range:        [{feat.min():.4f}, {feat.max():.4f}]")

    # Cross-modality cosine similarities
    print("\n--- Cross-modality cosine similarity ---")
    for i, m1 in enumerate(modality_names):
        for m2 in modality_names[i+1:]:
            cos = F.cosine_similarity(projected[m1], projected[m2], dim=-1)
            print(f"  {m1} vs {m2}: {cos.mean():.4f} +/- {cos.std():.4f}")

    # ──────────────────────────────────────────────
    # Save embeddings pickle
    # ──────────────────────────────────────────────
    save_data = {
        "projected_features": {k: v.numpy() for k, v in projected.items()},
        "codebooks": {k: v.numpy() for k, v in codebooks.items() if v is not None},
        "imputation_results": imputation_results,
        "feature_stats": feature_stats,
        "n_samples": N,
    }

    pkl_path = os.path.join(OUT_DIR, "embeddings.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(save_data, f)
    print(f"\nSaved embeddings and analysis to {pkl_path}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Missing Mod':<12} {'Combined L2':>12} {'Combined Cos':>13}")
    print("-" * 40)
    for mod, res in imputation_results.items():
        print(f"{mod:<12} {res['combined_l2_mean']:>12.4f} {res['combined_cos_mean']:>13.4f}")


if __name__ == "__main__":
    main()
