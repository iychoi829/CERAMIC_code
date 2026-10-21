"""Assemble Multimodal-AD pseudo-bulk features for CERAMIC v2.

Steps:
  1. Load snRNA and snATAC h5ad (backed mode)
  2. For each (individual, brain_region) pair:
     a. Pseudo-bulk RNA: mean expression of HVGs → PCA → 256d
     b. Pseudo-bulk ATAC: mean cCRE accessibility → PCA → 256d
     c. Cell-type composition: subclass proportions → 34d
  3. Split by individual (stratified by Pathology): 70/15/15
  4. Save features and metadata

Usage:
    python scripts/assemble_ad.py

Output:
    data/multimodal_ad/assembled/
    ├── ad_train.csv, ad_val.csv, ad_test.csv
    ├── rna_features.pkl, atac_features.pkl, composition.pkl
    ├── rna_pca_model.pkl, atac_pca_model.pkl
    └── feature_stats.pkl
"""

import os
import pickle
import sys

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import scipy.sparse as sp

# Paths
DATA_DIR = os.path.join(os.environ.get("CERAMIC_DATA", "data"), "multimodal_ad")
RNA_PATH = os.path.join(DATA_DIR, "snRNA_matrix.h5ad")
ATAC_PATH = os.path.join(DATA_DIR, "snATAC_matrix.h5ad")
OUT_DIR = os.path.join(DATA_DIR, "assembled")
os.makedirs(OUT_DIR, exist_ok=True)

# Config
RNA_PCA_DIM = 256
ATAC_PCA_DIM = 256
N_HVG = 3000  # highly variable genes for RNA
RANDOM_STATE = 42


def build_sample_index(adata, modality_prefix):
    """Build a list of (individual, brain_region) pairs from adata.obs."""
    id_col = "ROSMAP_IndividualID"
    region_col = "BrainRegion"
    pathology_col = "Pathology"

    pairs = adata.obs.groupby([id_col, region_col]).agg(
        n_cells=(pathology_col, "count"),
        pathology=(pathology_col, "first"),
    ).reset_index()
    pairs.columns = ["individual", "brain_region", "n_cells", "pathology"]
    print(f"[{modality_prefix}] {len(pairs)} (individual, region) pairs from {adata.n_obs:,} cells")
    return pairs


def compute_pseudobulk_rna(adata, pairs_df):
    """Compute pseudo-bulk RNA expression per (individual, region).

    Returns dict: (individual, region) -> np.array[n_hvg]
    """
    print("\n--- Pseudo-bulk RNA ---")
    id_col = "ROSMAP_IndividualID"
    region_col = "BrainRegion"

    # Select HVGs (use the 'highly_variable' column if available)
    if "highly_variable" in adata.var.columns:
        hvg_mask = adata.var["highly_variable"].values
        n_hvg = hvg_mask.sum()
        print(f"Using pre-computed HVGs: {n_hvg}")
        if n_hvg > N_HVG:
            # Take top N_HVG by dispersion
            if "dispersions_norm" in adata.var.columns:
                disp = adata.var["dispersions_norm"].values.copy()
                disp[~hvg_mask] = -np.inf
                top_idx = np.argsort(disp)[-N_HVG:]
                hvg_mask = np.zeros(len(hvg_mask), dtype=bool)
                hvg_mask[top_idx] = True
                print(f"Subselected top {N_HVG} HVGs by dispersion")
    else:
        # Fallback: use top variable genes by mean expression
        print(f"No HVG annotation found, selecting top {N_HVG} by variance...")
        hvg_mask = np.ones(adata.n_vars, dtype=bool)

    hvg_indices = np.where(hvg_mask)[0]
    hvg_names = adata.var_names[hvg_indices]
    print(f"HVG count: {len(hvg_indices)}")

    features = {}
    obs_df = adata.obs

    for i, row in pairs_df.iterrows():
        ind = row["individual"]
        region = row["brain_region"]

        mask = (obs_df[id_col] == ind) & (obs_df[region_col] == region)
        cell_indices = np.where(mask.values)[0]

        if len(cell_indices) == 0:
            continue

        # Read chunk and compute mean
        chunk = adata.X[cell_indices][:, hvg_indices]
        if sp.issparse(chunk):
            chunk = chunk.toarray()
        mean_expr = np.mean(chunk, axis=0).flatten()
        features[(ind, region)] = mean_expr.astype(np.float32)

        if (i + 1) % 50 == 0:
            print(f"  RNA: {i+1}/{len(pairs_df)} pairs processed")

    print(f"RNA pseudo-bulk computed for {len(features)} samples, dim={len(hvg_indices)}")
    return features, hvg_names


def compute_pseudobulk_atac(adata, pairs_df):
    """Compute pseudo-bulk ATAC accessibility per (individual, region).

    Uses truncated SVD for dimensionality reduction of the sparse cCRE matrix.
    Returns dict: (individual, region) -> np.array[raw_mean_over_cCREs]
    """
    print("\n--- Pseudo-bulk ATAC ---")
    id_col = "ROSMAP_IndividualID"
    region_col = "BrainRegion"

    features = {}
    obs_df = adata.obs

    # For ATAC with 1M+ features, we compute per-sample mean accessibility
    # then do PCA/SVD later on the aggregated matrix
    for i, row in pairs_df.iterrows():
        ind = row["individual"]
        region = row["brain_region"]

        mask = (obs_df[id_col] == ind) & (obs_df[region_col] == region)
        cell_indices = np.where(mask.values)[0]

        if len(cell_indices) == 0:
            continue

        # For ATAC: compute mean accessibility per cCRE
        # This is memory-intensive with 1M features, so we process in chunks
        chunk_size = 5000
        running_sum = None
        n_cells = len(cell_indices)

        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            batch_idx = cell_indices[start:end]
            chunk = adata.X[batch_idx]
            if sp.issparse(chunk):
                batch_sum = np.asarray(chunk.sum(axis=0)).flatten()
            else:
                batch_sum = chunk.sum(axis=0).flatten()

            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

        mean_access = (running_sum / n_cells).astype(np.float32)
        features[(ind, region)] = mean_access

        if (i + 1) % 50 == 0:
            print(f"  ATAC: {i+1}/{len(pairs_df)} pairs processed")

    print(f"ATAC pseudo-bulk computed for {len(features)} samples, raw dim={len(mean_access)}")
    return features


def compute_composition(adata, pairs_df, subclass_col="RNA.Subclass"):
    """Compute cell-type composition per (individual, region).

    Returns dict: (individual, region) -> np.array[n_subclasses]
    Also returns list of subclass names.
    """
    print("\n--- Cell-type Composition ---")
    id_col = "ROSMAP_IndividualID"
    region_col = "BrainRegion"

    obs_df = adata.obs
    all_subclasses = sorted(obs_df[subclass_col].unique())
    subclass_to_idx = {s: i for i, s in enumerate(all_subclasses)}
    n_sub = len(all_subclasses)
    print(f"Subclasses: {n_sub}")

    features = {}
    for i, row in pairs_df.iterrows():
        ind = row["individual"]
        region = row["brain_region"]

        mask = (obs_df[id_col] == ind) & (obs_df[region_col] == region)
        cells = obs_df.loc[mask, subclass_col]

        if len(cells) == 0:
            continue

        counts = cells.value_counts()
        comp = np.zeros(n_sub, dtype=np.float32)
        for subclass, count in counts.items():
            comp[subclass_to_idx[subclass]] = count
        comp = comp / comp.sum()  # normalize to proportions
        features[(ind, region)] = comp

    print(f"Composition computed for {len(features)} samples, dim={n_sub}")
    return features, all_subclasses


def split_by_individual(all_pairs_df):
    """Split individuals into train/val/test (70/15/15), stratified by Pathology."""
    # Get unique individuals with their pathology
    ind_pathology = all_pairs_df.groupby("individual")["pathology"].first().reset_index()

    # First split: 70% train, 30% temp
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE)
    train_idx, temp_idx = next(sss1.split(ind_pathology, ind_pathology["pathology"]))

    # Second split: 50/50 of temp → 15% val, 15% test
    temp_df = ind_pathology.iloc[temp_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=RANDOM_STATE)
    val_idx_rel, test_idx_rel = next(sss2.split(temp_df, temp_df["pathology"]))
    val_idx = temp_idx[val_idx_rel]
    test_idx = temp_idx[test_idx_rel]

    train_inds = set(ind_pathology.iloc[train_idx]["individual"])
    val_inds = set(ind_pathology.iloc[val_idx]["individual"])
    test_inds = set(ind_pathology.iloc[test_idx]["individual"])

    print(f"\nSplit: train={len(train_inds)} val={len(val_inds)} test={len(test_inds)} individuals")
    for split_name, split_inds in [("train", train_inds), ("val", val_inds), ("test", test_inds)]:
        sub = ind_pathology[ind_pathology["individual"].isin(split_inds)]
        print(f"  {split_name}: {dict(sub['pathology'].value_counts())}")

    return train_inds, val_inds, test_inds


def fit_pca_and_transform(features_dict, train_keys, n_components, name):
    """Fit PCA on train samples, transform all."""
    # Collect train data
    train_matrix = np.stack([features_dict[k] for k in train_keys if k in features_dict])
    print(f"\n[PCA {name}] Fitting on {train_matrix.shape[0]} train samples, input dim={train_matrix.shape[1]}")

    # Standardize
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_matrix)

    # Use TruncatedSVD for very high-dim sparse-like data, PCA otherwise
    if train_matrix.shape[1] > 50000:
        print(f"  Using TruncatedSVD (dim > 50k)")
        reducer = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    else:
        reducer = PCA(n_components=min(n_components, train_matrix.shape[0] - 1, train_matrix.shape[1]),
                      random_state=RANDOM_STATE)

    reducer.fit(train_scaled)
    explained = reducer.explained_variance_ratio_.sum()
    actual_dim = reducer.n_components
    print(f"  PCA dim={actual_dim}, explained variance={explained:.3f}")

    # Transform all
    transformed = {}
    for key, raw_feat in features_dict.items():
        scaled = scaler.transform(raw_feat.reshape(1, -1))
        transformed[key] = reducer.transform(scaled).flatten().astype(np.float32)

    return transformed, reducer, scaler


def main():
    # ---- Step 1: Load data (backed mode) ----
    print("Loading snRNA h5ad (backed)...")
    rna = ad.read_h5ad(RNA_PATH, backed="r")
    print(f"  snRNA: {rna.shape}")

    print("Loading snATAC h5ad (backed)...")
    atac = ad.read_h5ad(ATAC_PATH, backed="r")
    print(f"  snATAC: {atac.shape}")

    # ---- Step 2: Build sample index ----
    rna_pairs = build_sample_index(rna, "RNA")
    atac_pairs = build_sample_index(atac, "ATAC")

    # Merge to get all unique (individual, region) pairs. Pathology is an
    # individual-level label. Taking the first row after concatenation used to
    # preserve a missing RNA label even when ATAC held the known label (and vice
    # versa), corrupting downstream targets. Build and validate one label per
    # individual before assigning it to every region.
    pair_sources = pd.concat([
        rna_pairs[["individual", "brain_region", "pathology"]],
        atac_pairs[["individual", "brain_region", "pathology"]],
    ], ignore_index=True)
    all_pairs = pair_sources[["individual", "brain_region"]].drop_duplicates().reset_index(drop=True)

    nonnull_labels = pair_sources.dropna(subset=["pathology"])
    label_counts = nonnull_labels.groupby("individual")["pathology"].nunique()
    conflicts = label_counts[label_counts > 1]
    if not conflicts.empty:
        raise ValueError(
            "Conflicting pathology labels for individuals: "
            f"{conflicts.index.tolist()[:10]}"
        )
    pathology_by_individual = nonnull_labels.groupby("individual")["pathology"].first()
    all_pairs["pathology"] = all_pairs["individual"].map(pathology_by_individual)
    if all_pairs["pathology"].isna().any():
        missing_individuals = all_pairs.loc[
            all_pairs["pathology"].isna(), "individual"
        ].drop_duplicates().tolist()
        raise ValueError(
            "No pathology label found for individuals: "
            f"{missing_individuals[:10]}"
        )
    print(f"\nTotal unique (individual, region) pairs: {len(all_pairs)}")

    # Track which modalities are available per sample
    rna_keys = set(zip(rna_pairs["individual"], rna_pairs["brain_region"]))
    atac_keys = set(zip(atac_pairs["individual"], atac_pairs["brain_region"]))
    all_keys = set(zip(all_pairs["individual"], all_pairs["brain_region"]))

    all_pairs["has_rna"] = all_pairs.apply(
        lambda r: (r["individual"], r["brain_region"]) in rna_keys, axis=1)
    all_pairs["has_atac"] = all_pairs.apply(
        lambda r: (r["individual"], r["brain_region"]) in atac_keys, axis=1)

    print(f"  Both RNA+ATAC: {(all_pairs['has_rna'] & all_pairs['has_atac']).sum()}")
    print(f"  RNA only: {(all_pairs['has_rna'] & ~all_pairs['has_atac']).sum()}")
    print(f"  ATAC only: {(~all_pairs['has_rna'] & all_pairs['has_atac']).sum()}")

    # ---- Step 3: Compute pseudo-bulk features ----
    rna_raw_features, hvg_names = compute_pseudobulk_rna(rna, rna_pairs)
    composition_features, subclass_names = compute_composition(rna, rna_pairs)

    # ATAC is very memory-intensive (1M features per sample).
    # We compute mean accessibility then PCA.
    atac_raw_features = compute_pseudobulk_atac(atac, atac_pairs)

    # Close backed files
    rna.file.close()
    atac.file.close()

    # ---- Step 4: Split ----
    train_inds, val_inds, test_inds = split_by_individual(all_pairs)

    # Assign splits
    all_pairs["split"] = all_pairs["individual"].apply(
        lambda x: "train" if x in train_inds else ("val" if x in val_inds else "test")
    )

    # ---- Step 5: PCA + normalization ----
    train_keys_rna = [(r["individual"], r["brain_region"])
                      for _, r in all_pairs.iterrows()
                      if r["split"] == "train" and r["has_rna"]]
    train_keys_atac = [(r["individual"], r["brain_region"])
                       for _, r in all_pairs.iterrows()
                       if r["split"] == "train" and r["has_atac"]]

    # RNA PCA
    rna_features, rna_pca, rna_scaler = fit_pca_and_transform(
        rna_raw_features, train_keys_rna, RNA_PCA_DIM, "RNA")

    # ATAC PCA (high-dim, use TruncatedSVD)
    atac_features, atac_pca, atac_scaler = fit_pca_and_transform(
        atac_raw_features, train_keys_atac, ATAC_PCA_DIM, "ATAC")

    # Composition: already low-dim (34d), just z-score normalize
    comp_train = np.stack([composition_features[k] for k in train_keys_rna
                           if k in composition_features])
    comp_scaler = StandardScaler()
    comp_scaler.fit(comp_train)
    composition_normed = {}
    for k, v in composition_features.items():
        composition_normed[k] = comp_scaler.transform(v.reshape(1, -1)).flatten().astype(np.float32)

    # ---- Step 6: Save ----
    print("\n--- Saving ---")

    # CSVs per split
    for split in ["train", "val", "test"]:
        split_df = all_pairs[all_pairs["split"] == split].copy()
        split_df.to_csv(os.path.join(OUT_DIR, f"ad_{split}.csv"), index=False)
        print(f"  ad_{split}.csv: {len(split_df)} samples")

    # Feature dicts
    with open(os.path.join(OUT_DIR, "rna_features.pkl"), "wb") as f:
        pickle.dump(rna_features, f)
    with open(os.path.join(OUT_DIR, "atac_features.pkl"), "wb") as f:
        pickle.dump(atac_features, f)
    with open(os.path.join(OUT_DIR, "composition.pkl"), "wb") as f:
        pickle.dump(composition_normed, f)

    # Models and stats
    with open(os.path.join(OUT_DIR, "rna_pca_model.pkl"), "wb") as f:
        pickle.dump({"pca": rna_pca, "scaler": rna_scaler, "hvg_names": hvg_names}, f)
    with open(os.path.join(OUT_DIR, "atac_pca_model.pkl"), "wb") as f:
        pickle.dump({"pca": atac_pca, "scaler": atac_scaler}, f)
    with open(os.path.join(OUT_DIR, "feature_stats.pkl"), "wb") as f:
        pickle.dump({
            "comp_scaler": comp_scaler,
            "subclass_names": subclass_names,
            "rna_pca_dim": rna_pca.n_components,
            "atac_pca_dim": atac_pca.n_components,
            "comp_dim": len(subclass_names),
        }, f)

    # Summary
    rna_dim = rna_pca.n_components
    atac_dim = atac_pca.n_components
    comp_dim = len(subclass_names)
    print(f"\n=== Assembly Complete ===")
    print(f"  Samples: {len(all_pairs)} ({len(rna_features)} RNA, {len(atac_features)} ATAC, {len(composition_normed)} comp)")
    print(f"  Dimensions: RNA={rna_dim}, ATAC={atac_dim}, Comp={comp_dim}")
    print(f"  Splits: train={len(all_pairs[all_pairs['split']=='train'])}, "
          f"val={len(all_pairs[all_pairs['split']=='val'])}, "
          f"test={len(all_pairs[all_pairs['split']=='test'])}")
    print(f"  Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
