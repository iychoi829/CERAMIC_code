"""Assemble TCGA multi-modal CSV files from downloaded raw data.

Joins clinical (TCGA-CDR), RPPA protein expression, pathology reports,
and WSI embedding metadata into train/val/test CSVs for CERAMIC.

Generates both pan-cancer and per-cancer splits.

Usage:
    python scripts/assemble_tcga_csv.py \
        --data_root $CERAMIC_DATA/tcga \
        --output_dir $CERAMIC_DATA/tcga/assembled \
        --split_seed 42
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# 1. Load each data source
# ---------------------------------------------------------------------------

def load_clinical(data_root: str) -> pd.DataFrame:
    """Load TCGA-CDR clinical/survival data."""
    path = os.path.join(data_root, "clinical", "TCGA-CDR.tsv")
    cdr = pd.read_csv(path, sep="\t")
    # Keep essential columns
    keep = [
        "bcr_patient_barcode", "type",
        "age_at_initial_pathologic_diagnosis", "gender",
        "OS", "OS.time", "PFI", "PFI.time",
    ]
    cdr = cdr[[c for c in keep if c in cdr.columns]].copy()
    cdr.rename(columns={"bcr_patient_barcode": "patient_id",
                         "type": "tumor_type"}, inplace=True)
    print(f"[Clinical] Loaded {len(cdr)} patients, {cdr['tumor_type'].nunique()} cancer types")
    return cdr


def load_rppa(data_root: str, max_missing_pct: float = 5.0) -> pd.DataFrame:
    """Load RPPA protein expression, filter low-quality proteins.

    Returns DataFrame: rows = patients, columns = proteins.
    """
    path = os.path.join(data_root, "rppa", "TCGA_RPPA_pancan.tsv")
    # proteins as rows, samples as columns
    rppa_raw = pd.read_csv(path, sep="\t", index_col=0)

    # Filter proteins by missing percentage
    missing_pct = rppa_raw.isnull().mean(axis=1) * 100
    good_proteins = missing_pct[missing_pct <= max_missing_pct].index.tolist()
    rppa_filtered = rppa_raw.loc[good_proteins]
    print(f"[RPPA] {len(rppa_raw)} proteins -> {len(good_proteins)} after filtering (<={max_missing_pct}% missing)")

    # Transpose: patients as rows, proteins as columns
    rppa_t = rppa_filtered.T
    rppa_t.index.name = "sample_id"
    rppa_t.reset_index(inplace=True)

    # Extract patient_id from sample_id (TCGA-XX-XXXX-01 -> TCGA-XX-XXXX)
    rppa_t["patient_id"] = rppa_t["sample_id"].str[:12]

    # If multiple samples per patient, take the first (usually -01 primary tumor)
    rppa_t.sort_values("sample_id", inplace=True)
    rppa_t = rppa_t.drop_duplicates(subset="patient_id", keep="first")
    rppa_t.drop(columns=["sample_id"], inplace=True)

    # Fill remaining NaN with 0
    protein_cols = [c for c in rppa_t.columns if c != "patient_id"]
    rppa_t[protein_cols] = rppa_t[protein_cols].fillna(0).astype(np.float32)

    print(f"[RPPA] {len(rppa_t)} unique patients, {len(protein_cols)} protein features")
    return rppa_t, protein_cols


def load_reports(data_root: str) -> pd.DataFrame:
    """Load pathology report texts from Arrow dataset."""
    arrow_path = os.path.join(
        data_root, "pathology_reports", "tcga_reports_en",
        "data-00000-of-00001.arrow"
    )
    table = pa.ipc.open_stream(arrow_path).read_all()
    df = table.to_pandas()

    # Extract patient_id from patient_filename (TCGA-XX-XXXX.uuid -> TCGA-XX-XXXX)
    df["patient_id"] = df["patient_filename"].str.split(".").str[0]
    df.rename(columns={"question_en": "text"}, inplace=True)
    df = df[["patient_id", "text"]].drop_duplicates(subset="patient_id", keep="first")

    # Clean: remove very short reports
    df = df[df["text"].str.len() >= 50].copy()
    print(f"[Reports] {len(df)} patients with text (>=50 chars)")
    return df


def load_wsi_index(data_root: str) -> dict:
    """Build patient_id -> WSI embedding lookup from UNI Arrow files.

    Returns dict: patient_id -> {file_idx, row_idx, embedding_shape}
    """
    uni_dir = os.path.join(data_root, "wsi_features", "lab_rasool_uni")
    index = {}

    for file_idx in range(4):
        arrow_path = os.path.join(uni_dir, f"data-{file_idx:05d}-of-00004.arrow")
        if not os.path.exists(arrow_path):
            continue
        table = pa.ipc.open_stream(arrow_path).read_all()
        patient_ids = table.column("PatientID").to_pylist()
        shapes = table.column("embedding_shape").to_pylist()

        for row_idx, (pid, shape) in enumerate(zip(patient_ids, shapes)):
            if pid not in index:  # keep first slide per patient
                index[pid] = {
                    "file_idx": file_idx,
                    "row_idx": row_idx,
                    "embedding_shape": shape,
                }

    print(f"[WSI-UNI] Indexed {len(index)} unique patients")
    return index


# ---------------------------------------------------------------------------
# 2. Join all sources
# ---------------------------------------------------------------------------

def join_all(clinical: pd.DataFrame, rppa: pd.DataFrame,
             reports: pd.DataFrame, wsi_index: dict) -> pd.DataFrame:
    """Inner-join clinical + RPPA + reports; left-join WSI availability."""
    # Inner join: must have clinical + RPPA + reports
    merged = clinical.merge(rppa, on="patient_id", how="inner")
    merged = merged.merge(reports, on="patient_id", how="inner")

    # Mark WSI availability
    merged["has_wsi"] = merged["patient_id"].isin(wsi_index).astype(int)

    # Add compatibility columns for the CERAMIC code
    merged["time"] = merged["OS.time"]
    merged["event"] = merged["OS"]

    # Drop rows with missing survival data
    merged = merged.dropna(subset=["time", "event"]).copy()
    merged["event"] = merged["event"].astype(int)

    print(f"[Join] {len(merged)} patients after inner join")
    print(f"  with WSI: {merged['has_wsi'].sum()}")
    print(f"  cancer types: {merged['tumor_type'].nunique()}")
    return merged


# ---------------------------------------------------------------------------
# 3. Stratified split
# ---------------------------------------------------------------------------

def stratified_split(df: pd.DataFrame, train_ratio: float, val_ratio: float,
                     seed: int, stratify_col: str = "tumor_type"):
    """Split into train/val/test with stratification by cancer type."""
    test_ratio = 1.0 - train_ratio - val_ratio

    # First split: train vs (val+test)
    train_df, valtest_df = train_test_split(
        df, test_size=(val_ratio + test_ratio),
        random_state=seed, stratify=df[stratify_col]
    )

    # Second split: val vs test (proportion within the valtest set)
    val_frac = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        valtest_df, test_size=(1 - val_frac),
        random_state=seed, stratify=valtest_df[stratify_col]
    )

    return train_df, val_df, test_df


def per_cancer_split(df: pd.DataFrame, train_ratio: float, val_ratio: float,
                     seed: int, min_size: int = 50):
    """Generate per-cancer-type splits for types with >= min_size patients."""
    results = {}
    type_counts = df["tumor_type"].value_counts()
    eligible = type_counts[type_counts >= min_size].index.tolist()

    for cancer in eligible:
        sub = df[df["tumor_type"] == cancer].copy()
        # Use simple random split (no stratification needed within single type)
        test_ratio = 1.0 - train_ratio - val_ratio
        train, valtest = train_test_split(sub, test_size=(val_ratio + test_ratio),
                                          random_state=seed)
        val_frac = val_ratio / (val_ratio + test_ratio)
        val, test = train_test_split(valtest, test_size=(1 - val_frac),
                                     random_state=seed)
        results[cancer] = {"train": train, "val": val, "test": test}

    skipped = type_counts[type_counts < min_size].index.tolist()
    if skipped:
        print(f"[Per-cancer] Skipped {len(skipped)} types with <{min_size} patients: {skipped}")
    print(f"[Per-cancer] Generated splits for {len(results)} cancer types")
    return results


# ---------------------------------------------------------------------------
# 4. Save outputs
# ---------------------------------------------------------------------------

def save_split(df: pd.DataFrame, output_dir: str, prefix: str = "tcga"):
    """Save a single DataFrame as CSV (helper)."""
    os.makedirs(output_dir, exist_ok=True)


def save_pan_cancer(train_df, val_df, test_df, output_dir: str):
    """Save pan-cancer train/val/test CSVs."""
    pan_dir = os.path.join(output_dir, "pan_cancer")
    os.makedirs(pan_dir, exist_ok=True)

    train_df.to_csv(os.path.join(pan_dir, "tcga_train.csv"), index=False)
    val_df.to_csv(os.path.join(pan_dir, "tcga_val.csv"), index=False)
    test_df.to_csv(os.path.join(pan_dir, "tcga_test.csv"), index=False)
    print(f"[Save] Pan-cancer: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")


def save_per_cancer(per_cancer_splits: dict, output_dir: str):
    """Save per-cancer-type train/val/test CSVs."""
    for cancer, splits in per_cancer_splits.items():
        cancer_dir = os.path.join(output_dir, "per_cancer", cancer)
        os.makedirs(cancer_dir, exist_ok=True)

        for split_name, split_df in splits.items():
            fname = f"tcga_{cancer}_{split_name}.csv"
            split_df.to_csv(os.path.join(cancer_dir, fname), index=False)

        n = {k: len(v) for k, v in splits.items()}
        print(f"  {cancer}: train={n['train']}, val={n['val']}, test={n['test']}")


def save_wsi_index(wsi_index: dict, output_dir: str):
    """Save WSI embedding lookup table."""
    path = os.path.join(output_dir, "wsi_embedding_index.pkl")
    with open(path, "wb") as f:
        pickle.dump(wsi_index, f)
    print(f"[Save] WSI index: {len(wsi_index)} patients -> {path}")


def save_stats(merged: pd.DataFrame, per_cancer_splits: dict,
               protein_cols: list, output_dir: str):
    """Save dataset statistics as JSON."""
    stats = {
        "total_patients": len(merged),
        "cancer_types": merged["tumor_type"].value_counts().to_dict(),
        "n_proteins": len(protein_cols),
        "protein_names": protein_cols,
        "patients_with_wsi": int(merged["has_wsi"].sum()),
        "per_cancer_types": list(per_cancer_splits.keys()),
        "per_cancer_sizes": {
            cancer: {split: len(df) for split, df in splits.items()}
            for cancer, splits in per_cancer_splits.items()
        },
    }
    path = os.path.join(output_dir, "patient_stats.json")
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[Save] Stats -> {path}")


def save_config(args, output_dir: str):
    """Save assembly configuration for reproducibility."""
    config = {
        "data_root": args.data_root,
        "output_dir": args.output_dir,
        "split_seed": args.split_seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "min_cancer_size": args.min_cancer_size,
        "max_rppa_missing_pct": args.max_rppa_missing_pct,
        "survival_endpoint": "OS (primary), PFI (secondary)",
        "wsi_encoder": "UNI (1024d)",
        "rppa_filtering": f"<={args.max_rppa_missing_pct}% missing",
    }
    path = os.path.join(output_dir, "assembly_config.yaml")
    with open(path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"[Save] Config -> {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Assemble TCGA multi-modal CSV files")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory of downloaded TCGA data")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for assembled CSVs")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--min_cancer_size", type=int, default=50,
                        help="Minimum patients per cancer type for per-cancer splits")
    parser.add_argument("--max_rppa_missing_pct", type=float, default=5.0,
                        help="Max missing %% to keep an RPPA protein")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Step 1: Load data sources
    print("=" * 60)
    print("Step 1: Loading data sources")
    print("=" * 60)
    clinical = load_clinical(args.data_root)
    rppa, protein_cols = load_rppa(args.data_root, max_missing_pct=args.max_rppa_missing_pct)
    reports = load_reports(args.data_root)
    wsi_index = load_wsi_index(args.data_root)

    # Step 2: Join
    print("\n" + "=" * 60)
    print("Step 2: Joining data sources")
    print("=" * 60)
    merged = join_all(clinical, rppa, reports, wsi_index)

    # Step 3: Split
    print("\n" + "=" * 60)
    print("Step 3: Generating splits")
    print("=" * 60)

    # Pan-cancer
    print("\n--- Pan-cancer (stratified by tumor_type) ---")
    train_df, val_df, test_df = stratified_split(
        merged, args.train_ratio, args.val_ratio, args.split_seed
    )

    # Per-cancer
    print("\n--- Per-cancer ---")
    pc_splits = per_cancer_split(
        merged, args.train_ratio, args.val_ratio, args.split_seed, args.min_cancer_size
    )

    # Step 4: Save
    print("\n" + "=" * 60)
    print("Step 4: Saving outputs")
    print("=" * 60)
    save_pan_cancer(train_df, val_df, test_df, args.output_dir)
    save_per_cancer(pc_splits, args.output_dir)
    save_wsi_index(wsi_index, args.output_dir)
    save_stats(merged, pc_splits, protein_cols, args.output_dir)
    save_config(args, args.output_dir)

    # Summary
    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Pan-cancer: {len(train_df)} / {len(val_df)} / {len(test_df)}  (train/val/test)")
    print(f"Per-cancer: {len(pc_splits)} cancer types")
    print(f"Features: {len(protein_cols)} RPPA proteins + text + WSI(1024d)")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
