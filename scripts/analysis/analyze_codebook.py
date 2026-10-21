#!/usr/bin/env python
"""Script 4: Analyze codebook utilization from trained TCGA Stage 1.

For each of 3 codebooks (text, omics, image):
  - Load codebook [K, D] and training features
  - Compute nearest-neighbor assignments for all training samples
  - Analyze usage distribution: frequency histogram, active entries,
    Gini coefficient, top/bottom entries

Also analyzes MIMIC and AD codebooks if available.
"""

import csv
import os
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
    """Load codebook, return tensor or None."""
    if not os.path.exists(path):
        return None
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(loaded, dict) and "codebook" in loaded:
        return loaded["codebook"]
    elif torch.is_tensor(loaded):
        return loaded
    return None


def gini_coefficient(counts):
    """Compute Gini coefficient of a distribution."""
    counts = np.array(counts, dtype=float)
    if counts.sum() == 0:
        return 0.0
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    cumsum = np.cumsum(sorted_counts)
    return (2.0 * np.sum((np.arange(1, n + 1) * sorted_counts)) /
            (n * cumsum[-1]) - (n + 1) / n)


def compute_assignments(features, codebook):
    """Compute nearest-neighbor codebook assignments.

    features: [N, D]
    codebook: [K, D]
    Returns: assignment indices [N]
    """
    # Use cosine similarity (matching imputation logic)
    feat_norm = F.normalize(features, dim=-1, eps=1e-8)
    cb_norm = F.normalize(codebook, dim=-1, eps=1e-8)
    # Process in chunks to avoid OOM
    chunk_size = 1000
    assignments = []
    for i in range(0, features.shape[0], chunk_size):
        chunk = feat_norm[i:i+chunk_size]
        sim = torch.matmul(chunk, cb_norm.T)  # [chunk, K]
        idx = sim.argmax(dim=-1)  # [chunk]
        assignments.append(idx)
    return torch.cat(assignments)


def analyze_codebook(name, codebook, features, encoder=None, projector=None):
    """Full analysis of one codebook.

    Returns dict with analysis results.
    """
    K = codebook.shape[0]
    D = codebook.shape[1]

    # Project features if needed
    with torch.no_grad():
        if encoder is not None:
            features = encoder(features)
        if projector is not None:
            features = projector(features)

    N = features.shape[0]

    # Compute assignments
    assignments = compute_assignments(features, codebook)

    # Usage counts
    counts = torch.zeros(K, dtype=torch.long)
    for idx in assignments:
        counts[idx.item()] += 1
    counts_np = counts.numpy()

    # Active entries (used at least once)
    active = int((counts > 0).sum())

    # Gini coefficient
    gini = gini_coefficient(counts_np)

    # Top-5 and bottom-5 (non-zero)
    sorted_indices = np.argsort(-counts_np)
    top5 = [(int(sorted_indices[i]), int(counts_np[sorted_indices[i]]))
            for i in range(min(5, K))]

    # Bottom 5 among active entries
    active_indices = sorted_indices[:active]
    bottom5_indices = active_indices[-min(5, active):]
    bottom5 = [(int(idx), int(counts_np[idx])) for idx in bottom5_indices]

    # Codebook entry statistics
    cb_norms = codebook.norm(dim=-1)

    # Inter-entry distances (sample if K is large)
    if K <= 256:
        cb_norm_mat = F.normalize(codebook, dim=-1, eps=1e-8)
        sim_matrix = torch.matmul(cb_norm_mat, cb_norm_mat.T)
        # Upper triangle (excluding diagonal)
        mask = torch.triu(torch.ones(K, K, dtype=torch.bool), diagonal=1)
        inter_sims = sim_matrix[mask]
    else:
        inter_sims = torch.tensor([0.0])  # Skip for very large codebooks

    result = {
        "name": name,
        "K": K,
        "D": D,
        "N_samples": N,
        "active_entries": active,
        "active_pct": active / K * 100,
        "gini": gini,
        "max_usage": int(counts_np.max()),
        "min_usage_active": int(counts_np[counts_np > 0].min()) if active > 0 else 0,
        "mean_usage": float(counts_np[counts_np > 0].mean()) if active > 0 else 0,
        "std_usage": float(counts_np[counts_np > 0].std()) if active > 0 else 0,
        "top5": top5,
        "bottom5": bottom5,
        "cb_norm_mean": cb_norms.mean().item(),
        "cb_norm_std": cb_norms.std().item(),
        "inter_cos_mean": inter_sims.mean().item(),
        "inter_cos_std": inter_sims.std().item(),
        "counts": counts_np,
    }
    return result


def print_analysis(result):
    """Pretty-print analysis for one codebook."""
    print(f"\n{'='*50}")
    print(f"Codebook: {result['name']}")
    print(f"{'='*50}")
    print(f"  Size: {result['K']} entries x {result['D']}d")
    print(f"  Training samples: {result['N_samples']}")
    print(f"  Active entries: {result['active_entries']}/{result['K']} ({result['active_pct']:.1f}%)")
    print(f"  Gini coefficient: {result['gini']:.4f} (0=uniform, 1=maximally concentrated)")
    print(f"  Usage stats (active only):")
    print(f"    Max: {result['max_usage']}, Min: {result['min_usage_active']}")
    print(f"    Mean: {result['mean_usage']:.1f} +/- {result['std_usage']:.1f}")
    print(f"  Codebook entry norms: {result['cb_norm_mean']:.4f} +/- {result['cb_norm_std']:.4f}")
    print(f"  Inter-entry cosine sim: {result['inter_cos_mean']:.4f} +/- {result['inter_cos_std']:.4f}")

    print(f"  Top-5 entries: ", end="")
    for idx, count in result['top5']:
        print(f"#{idx}({count})", end=" ")
    print()

    print(f"  Bottom-5 active entries: ", end="")
    for idx, count in result['bottom5']:
        print(f"#{idx}({count})", end=" ")
    print()


def main():
    print("=" * 70)
    print("CODEBOOK UTILIZATION ANALYSIS")
    print("=" * 70)

    all_results = []

    # ──────────────────────────────────────────────
    # TCGA codebooks
    # ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TCGA CODEBOOKS")
    print("=" * 70)

    # Text codebook: features are already BERT embeddings (768d), projected to 2048d
    text_cb = load_codebook(os.path.join(CKPT_DIR, "tcga_text_codebook.pt"))
    text_embeds_path = os.path.join(CKPT_DIR, "tcga_train_text_embeds.pt")
    if text_cb is not None and os.path.exists(text_embeds_path):
        text_embeds = torch.load(text_embeds_path, map_location="cpu", weights_only=False)
        # Load text projector
        try:
            from ceramic.models.encoders import Projector
            text_projector = Projector(768, 2048)
            tp_path = os.path.join(CKPT_DIR, "tcga_text_projector.pt")
            if os.path.exists(tp_path):
                text_projector.load_state_dict(torch.load(tp_path, map_location="cpu", weights_only=False))
            result = analyze_codebook("tcga_text", text_cb, text_embeds, projector=text_projector)
            print_analysis(result)
            all_results.append(result)
        except Exception as e:
            print(f"  Failed to analyze text codebook: {e}")

    # Omics codebook: raw 216d -> OmicsEncoder -> 768d -> Projector -> 2048d
    omics_cb = load_codebook(os.path.join(CKPT_DIR, "tcga_omics_codebook.pt"))
    omics_raw_path = os.path.join(CKPT_DIR, "tcga_train_raw_omics_data.pt")
    if omics_cb is not None and os.path.exists(omics_raw_path):
        omics_raw = torch.load(omics_raw_path, map_location="cpu", weights_only=False)
        try:
            from ceramic.models.encoders import OmicsEncoder, Projector
            omics_enc = OmicsEncoder(input_dim=omics_raw.shape[1], output_dim=768)
            oe_path = os.path.join(CKPT_DIR, "tcga_omics_encoder.pt")
            if os.path.exists(oe_path):
                omics_enc.load_state_dict(torch.load(oe_path, map_location="cpu", weights_only=False))
            omics_projector = Projector(768, 2048)
            op_path = os.path.join(CKPT_DIR, "tcga_omics_projector.pt")
            if os.path.exists(op_path):
                omics_projector.load_state_dict(torch.load(op_path, map_location="cpu", weights_only=False))
            result = analyze_codebook("tcga_omics", omics_cb, omics_raw,
                                       encoder=omics_enc, projector=omics_projector)
            print_analysis(result)
            all_results.append(result)
        except Exception as e:
            print(f"  Failed to analyze omics codebook: {e}")

    # Image codebook: features are UNI 1024d -> Projector -> 2048d
    img_cb = load_codebook(os.path.join(CKPT_DIR, "tcga_img_codebook.pt"))
    img_features_path = os.path.join(CKPT_DIR, "tcga_train_img_features.pt")
    if img_cb is not None and os.path.exists(img_features_path):
        img_features = torch.load(img_features_path, map_location="cpu", weights_only=False)
        try:
            from ceramic.models.encoders import Projector
            img_projector = Projector(img_features.shape[1], 2048)
            ip_path = os.path.join(CKPT_DIR, "tcga_img_projector.pt")
            if os.path.exists(ip_path):
                img_projector.load_state_dict(torch.load(ip_path, map_location="cpu", weights_only=False))
            result = analyze_codebook("tcga_image", img_cb, img_features, projector=img_projector)
            print_analysis(result)
            all_results.append(result)
        except Exception as e:
            print(f"  Failed to analyze image codebook: {e}")

    # ──────────────────────────────────────────────
    # MIMIC codebooks
    # ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("MIMIC CODEBOOKS")
    print("=" * 70)

    for mod_name, feat_file, input_dim, needs_encoder in [
        ("text", "mimic_train_text_embeds.pt", 768, False),
        ("omics", "mimic_train_raw_omics_data.pt", 150, True),
        ("image", "mimic_train_img_features.pt", 4096, False),
    ]:
        cb_file = f"mimic_{'img' if mod_name == 'image' else mod_name}_codebook.pt"
        cb = load_codebook(os.path.join(CKPT_DIR, cb_file))
        feat_path = os.path.join(CKPT_DIR, feat_file)
        if cb is None or not os.path.exists(feat_path):
            print(f"  Skipping mimic_{mod_name} (missing files)")
            continue

        features = torch.load(feat_path, map_location="cpu", weights_only=False)
        try:
            from ceramic.models.encoders import OmicsEncoder, Projector
            enc = None
            if needs_encoder:
                enc = OmicsEncoder(input_dim=features.shape[1], output_dim=768)
                enc_path = os.path.join(CKPT_DIR, f"mimic_{mod_name}_encoder.pt")
                if os.path.exists(enc_path):
                    enc.load_state_dict(torch.load(enc_path, map_location="cpu", weights_only=False))
                proj_input = 768
            else:
                proj_input = features.shape[1]

            proj_name = f"mimic_{'img' if mod_name == 'image' else mod_name}_projector.pt"
            proj = Projector(proj_input, 2048)
            proj_path = os.path.join(CKPT_DIR, proj_name)
            if os.path.exists(proj_path):
                proj.load_state_dict(torch.load(proj_path, map_location="cpu", weights_only=False))

            result = analyze_codebook(f"mimic_{mod_name}", cb, features,
                                       encoder=enc, projector=proj)
            print_analysis(result)
            all_results.append(result)
        except Exception as e:
            print(f"  Failed to analyze mimic_{mod_name} codebook: {e}")

    # ──────────────────────────────────────────────
    # AD codebooks
    # ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("AD CODEBOOKS")
    print("=" * 70)

    for mod_name, feat_file in [
        ("rna", "ad_train_raw_rna.pt"),
        ("atac", "ad_train_raw_atac.pt"),
        ("comp", "ad_train_raw_comp.pt"),
    ]:
        cb = load_codebook(os.path.join(CKPT_DIR, f"ad_{mod_name}_codebook.pt"))
        feat_path = os.path.join(CKPT_DIR, feat_file)
        if cb is None or not os.path.exists(feat_path):
            print(f"  Skipping ad_{mod_name} (missing files)")
            continue

        features = torch.load(feat_path, map_location="cpu", weights_only=False)
        try:
            from ceramic.models.encoders import OmicsEncoder, Projector
            enc = OmicsEncoder(input_dim=features.shape[1], output_dim=768)
            enc_path = os.path.join(CKPT_DIR, f"ad_{mod_name}_encoder.pt")
            if os.path.exists(enc_path):
                enc.load_state_dict(torch.load(enc_path, map_location="cpu", weights_only=False))
            proj = Projector(768, 2048)
            proj_path = os.path.join(CKPT_DIR, f"ad_{mod_name}_projector.pt")
            if os.path.exists(proj_path):
                proj.load_state_dict(torch.load(proj_path, map_location="cpu", weights_only=False))

            result = analyze_codebook(f"ad_{mod_name}", cb, features,
                                       encoder=enc, projector=proj)
            print_analysis(result)
            all_results.append(result)
        except Exception as e:
            print(f"  Failed to analyze ad_{mod_name} codebook: {e}")

    # ──────────────────────────────────────────────
    # Save CSV
    # ──────────────────────────────────────────────
    out_path = os.path.join(OUT_DIR, "codebook_utilization.csv")
    if all_results:
        fieldnames = ["name", "K", "D", "N_samples", "active_entries", "active_pct",
                       "gini", "max_usage", "min_usage_active", "mean_usage", "std_usage",
                       "cb_norm_mean", "cb_norm_std", "inter_cos_mean", "inter_cos_std"]
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in all_results:
                row = {k: r[k] for k in fieldnames}
                # Format floats
                for k in ["active_pct", "gini", "mean_usage", "std_usage",
                          "cb_norm_mean", "cb_norm_std", "inter_cos_mean", "inter_cos_std"]:
                    row[k] = f"{row[k]:.4f}"
                writer.writerow(row)
        print(f"\nSaved codebook utilization to {out_path}")

    # ──────────────────────────────────────────────
    # Summary table
    # ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CODEBOOK UTILIZATION SUMMARY")
    print("=" * 70)
    header = f"{'Codebook':<16} {'K':>4} {'Active':>7} {'Active%':>8} {'Gini':>6} {'MaxUse':>7} {'MeanUse':>8} {'InterCos':>9}"
    print(header)
    print("-" * len(header))
    for r in all_results:
        print(f"{r['name']:<16} {r['K']:>4} {r['active_entries']:>7} "
              f"{r['active_pct']:>7.1f}% {r['gini']:>6.3f} "
              f"{r['max_usage']:>7} {r['mean_usage']:>8.1f} {r['inter_cos_mean']:>9.4f}")


if __name__ == "__main__":
    main()
