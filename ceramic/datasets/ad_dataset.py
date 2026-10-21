"""Multimodal-AD dataset for CERAMIC v2.

Loads assembled AD data (RNA expression + ATAC accessibility + cell composition)
with missing modality simulation. This is a 3-class CLASSIFICATION task
(nonAD=0, earlyAD=1, lateAD=2), NOT a survival task.

All 3 modalities are numerical (no text/BERT needed):
    - RNA: 256d pseudo-bulk gene expression
    - ATAC: 256d pseudo-bulk chromatin accessibility
    - Composition: 34d cell-type proportions (always available)

Missing codes:
    0=complete, 1=RNA missing, 2=ATAC missing
    (Composition is always available since it's derived from whichever modality exists)
"""

import os
import pickle
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# Label mapping
LABEL_MAP = {"nonAD": 0, "earlyAD": 1, "lateAD": 2}


class ADDatasetV2(Dataset):
    """Multimodal-AD dataset for CERAMIC v2.

    Returns dict compatible with CERAMIC v2:
        - "rna": RNA expression tensor [rna_dim]
        - "atac": ATAC accessibility tensor [atac_dim]
        - "composition": cell-type composition tensor [comp_dim]
        - "label": class label (int, 0/1/2)
        - "missing_type": missing modality code (float, 0/1/2)
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        missing_info: Optional[Dict] = None,
        rna_stats: Optional[Dict] = None,
        atac_stats: Optional[Dict] = None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.missing_info = missing_info or {}

        # Load split CSV (contains sample metadata)
        csv_path = os.path.join(data_dir, f"ad_{split}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Split file not found: {csv_path}")

        self.df = pd.read_csv(csv_path)
        print(f"AD {split}: {len(self.df)} samples")

        # Load pre-computed features from pickle files
        self.rna_features = self._load_pickle("rna_features.pkl")
        self.atac_features = self._load_pickle("atac_features.pkl")
        self.comp_features = self._load_pickle("composition.pkl")

        # Feature dimensions
        if self.rna_features:
            first_key = next(iter(self.rna_features))
            self.rna_dim = len(self.rna_features[first_key])
        else:
            self.rna_dim = 256

        if self.atac_features:
            first_key = next(iter(self.atac_features))
            self.atac_dim = len(self.atac_features[first_key])
        else:
            self.atac_dim = 256

        if self.comp_features:
            first_key = next(iter(self.comp_features))
            self.comp_dim = len(self.comp_features[first_key])
        else:
            self.comp_dim = 34

        print(f"  RNA dim: {self.rna_dim}, ATAC dim: {self.atac_dim}, "
              f"Comp dim: {self.comp_dim}")

        # Build sample keys as (individual, brain_region) tuples to match pickle keys
        self.sample_ids = list(zip(self.df["individual"], self.df["brain_region"]))

        # Parse labels. Missing/unknown pathology is not equivalent to nonAD and
        # must never be silently converted into the negative class.
        if "label" in self.df.columns:
            label_col = "label"
        elif "pathology" in self.df.columns:
            label_col = "pathology"
        else:
            raise ValueError("CSV must have 'label' or 'pathology' column")

        mapped_labels = self.df[label_col].map(LABEL_MAP)
        if mapped_labels.isna().any():
            bad = self.df.loc[mapped_labels.isna(), label_col].value_counts(
                dropna=False
            ).to_dict()
            raise ValueError(
                f"AD {split} contains {int(mapped_labels.isna().sum())} "
                f"missing/unknown {label_col} values: {bad}. "
                "Repair the assembled metadata instead of mapping them to nonAD."
            )
        self.labels = mapped_labels.astype(int).values

        # Natural missing indicators
        self.has_rna = self.df.get("has_rna", pd.Series([True] * len(self.df))).values.astype(bool)
        self.has_atac = self.df.get("has_atac", pd.Series([True] * len(self.df))).values.astype(bool)

        # Precompute feature arrays for fast access
        self.rna_array = self._build_feature_array(
            self.rna_features, self.sample_ids, self.rna_dim
        )
        self.atac_array = self._build_feature_array(
            self.atac_features, self.sample_ids, self.atac_dim
        )
        self.comp_array = self._build_feature_array(
            self.comp_features, self.sample_ids, self.comp_dim
        )

        # Normalize RNA and ATAC features (z-score)
        if rna_stats is not None:
            self.rna_mean = rna_stats["mean"]
            self.rna_std = rna_stats["std"]
        else:
            self.rna_mean = np.nanmean(self.rna_array, axis=0)
            self.rna_std = np.nanstd(self.rna_array, axis=0)
            self.rna_std[self.rna_std < 1e-6] = 1.0

        if atac_stats is not None:
            self.atac_mean = atac_stats["mean"]
            self.atac_std = atac_stats["std"]
        else:
            self.atac_mean = np.nanmean(self.atac_array, axis=0)
            self.atac_std = np.nanstd(self.atac_array, axis=0)
            self.atac_std[self.atac_std < 1e-6] = 1.0

        self.rna_array = np.nan_to_num(
            (self.rna_array - self.rna_mean) / self.rna_std, 0.0
        )
        self.atac_array = np.nan_to_num(
            (self.atac_array - self.atac_mean) / self.atac_std, 0.0
        )
        # Composition features are proportions (already normalized to sum=1)
        self.comp_array = np.nan_to_num(self.comp_array, 0.0)

        # Missing modality table
        self.simulate_missing = self.missing_info.get("simulate_missing", False)
        missing_ratio = self.missing_info.get("ratio", 0.0)
        missing_type = self.missing_info.get("type", "both")
        missing_table_root = self.missing_info.get("missing_table_root", "")

        self.missing_table = self._build_missing_table(
            missing_ratio, missing_type, missing_table_root
        )

        # Stats
        label_counts = np.bincount(self.labels, minlength=3)
        n_natural_rna_missing = (~self.has_rna).sum()
        n_natural_atac_missing = (~self.has_atac).sum()
        print(f"  Labels: nonAD={label_counts[0]}, earlyAD={label_counts[1]}, "
              f"lateAD={label_counts[2]}")
        print(f"  Natural missing: RNA={n_natural_rna_missing}, "
              f"ATAC={n_natural_atac_missing}")

    def _load_pickle(self, filename):
        """Load a pickle file from data_dir."""
        path = os.path.join(self.data_dir, filename)
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
            print(f"  Loaded {filename}: {len(data)} entries")
            return data
        else:
            print(f"  WARNING: {filename} not found at {path}")
            return {}

    @staticmethod
    def _build_feature_array(feature_dict, sample_ids, dim):
        """Build a numpy array from a feature dict indexed by sample_id."""
        array = np.zeros((len(sample_ids), dim), dtype=np.float32)
        for i, sid in enumerate(sample_ids):
            if sid in feature_dict:
                feat = feature_dict[sid]
                if isinstance(feat, torch.Tensor):
                    feat = feat.numpy()
                feat = np.asarray(feat, dtype=np.float32).flatten()
                array[i, : len(feat)] = feat[: dim]
        return array

    def _build_missing_table(self, ratio, mtype, table_root):
        """Build missing modality table combining natural and simulated missing."""
        n = len(self.df)
        table = np.zeros(n, dtype=np.int32)

        # Apply natural missing first
        for i in range(n):
            if not self.has_rna[i] and not self.has_atac[i]:
                # Both missing (shouldn't happen for AD, but handle gracefully)
                table[i] = 1  # Default to RNA missing
            elif not self.has_rna[i]:
                table[i] = 1  # RNA missing
            elif not self.has_atac[i]:
                table[i] = 2  # ATAC missing

        # Apply simulated missing on top of complete samples
        if ratio > 0 and self.simulate_missing:
            # Only apply to samples that are currently complete
            complete_idx = np.where(table == 0)[0]
            n_to_miss = int(len(complete_idx) * ratio)

            if n_to_miss > 0:
                # Check for existing table
                if table_root:
                    os.makedirs(table_root, exist_ok=True)
                    mr_str = str(ratio).replace(".", "")
                    table_name = f"ad_{self.split}_missing_{mtype}_{mr_str}.pt"
                    table_path = os.path.join(table_root, table_name)

                    if os.path.exists(table_path):
                        saved = torch.load(table_path, weights_only=True)
                        if len(saved) == n:
                            print(f"  Loaded missing table: {table_path}")
                            return saved.numpy()

                miss_idx = np.random.choice(
                    complete_idx, n_to_miss, replace=False
                )

                if mtype == "rna":
                    table[miss_idx] = 1
                elif mtype == "atac":
                    table[miss_idx] = 2
                elif mtype == "both":
                    codes = np.random.choice([1, 2], size=n_to_miss)
                    table[miss_idx] = codes

                # Save table for reproducibility
                if table_root:
                    os.makedirs(table_root, exist_ok=True)
                    mr_str = str(ratio).replace(".", "")
                    table_name = f"ad_{self.split}_missing_{mtype}_{mr_str}.pt"
                    table_path = os.path.join(table_root, table_name)
                    torch.save(torch.tensor(table), table_path)

        return table

    def get_rna_stats(self):
        """Return normalization stats for sharing across splits."""
        return {"mean": self.rna_mean, "std": self.rna_std}

    def get_atac_stats(self):
        """Return normalization stats for sharing across splits."""
        return {"mean": self.atac_mean, "std": self.atac_std}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # RNA features (pre-normalized)
        rna = torch.tensor(self.rna_array[idx], dtype=torch.float32)

        # ATAC features (pre-normalized)
        atac = torch.tensor(self.atac_array[idx], dtype=torch.float32)

        # Composition features
        comp = torch.tensor(self.comp_array[idx], dtype=torch.float32)

        # Label
        label = int(self.labels[idx])

        # Missing modality
        missing_code = int(self.missing_table[idx])

        # Apply missing: zero out missing modality features
        if missing_code == 1:  # RNA missing
            rna = torch.zeros_like(rna)
        elif missing_code == 2:  # ATAC missing
            atac = torch.zeros_like(atac)

        return {
            "rna": rna,
            "atac": atac,
            "composition": comp,
            "label": torch.tensor(label, dtype=torch.long),
            "missing_type": torch.tensor(missing_code, dtype=torch.float32),
            "idx": torch.tensor(idx, dtype=torch.long),
        }
