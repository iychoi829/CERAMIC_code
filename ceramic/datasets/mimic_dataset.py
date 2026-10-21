"""MIMIC-IV multimodal dataset for CERAMIC v2.

Loads assembled MIMIC data (labs + text + CXR embeddings) with missing modality simulation.
Compatible with the CERAMIC v2 framework — returns the same dict format as TCGADataset.
"""

import os
import pickle
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class MIMICDatasetV2(Dataset):
    """MIMIC multimodal dataset for CERAMIC v2.

    Returns dict compatible with CERAMIC v2:
        - "omics": lab features tensor [num_lab_features]
        - "text": discharge note string (tuple with encoding in collate)
        - "image": CXR embedding tensor [cxr_dim]
        - "time": survival time (float)
        - "event": event indicator (int)
        - "label": mortality label (int)
        - "missing_type": missing modality code (float, 0-6)

    Missing codes (same as TCGA):
        0=none, 1=text, 2=omics(labs), 3=image(cxr),
        4=text+omics, 5=text+image, 6=omics+image
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        max_text_len: int = 512,
        missing_info: Dict = None,
        cxr_embedding_path: str = None,
        lab_stats: Dict = None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.max_text_len = max_text_len
        self.missing_info = missing_info or {}

        # Load split CSV
        csv_path = os.path.join(data_dir, f"mimic_{split}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Split file not found: {csv_path}")

        self.df = pd.read_csv(csv_path)
        print(f"MIMIC {split}: {len(self.df)} samples")

        # Identify lab feature columns
        self.lab_cols = sorted([c for c in self.df.columns if c.startswith("lab_")])
        self.num_lab_features = len(self.lab_cols)
        print(f"  Lab features: {self.num_lab_features}")

        # Normalize lab features (z-score)
        if lab_stats is not None:
            self.lab_mean = lab_stats["mean"]
            self.lab_std = lab_stats["std"]
        else:
            lab_data = self.df[self.lab_cols].values.astype(np.float32)
            self.lab_mean = np.nanmean(lab_data, axis=0)
            self.lab_std = np.nanstd(lab_data, axis=0)
            self.lab_std[self.lab_std < 1e-6] = 1.0

        # Precompute normalized lab tensor
        lab_raw = self.df[self.lab_cols].values.astype(np.float32)
        self.lab_tensor = (lab_raw - self.lab_mean) / self.lab_std
        self.lab_tensor = np.nan_to_num(self.lab_tensor, 0.0)

        # Load CXR embeddings
        if cxr_embedding_path is None:
            cxr_embedding_path = os.path.join(data_dir, "cxr_embeddings.pkl")

        if os.path.exists(cxr_embedding_path):
            with open(cxr_embedding_path, "rb") as f:
                self.cxr_embeddings = pickle.load(f)
            print(f"  CXR embeddings loaded: {len(self.cxr_embeddings)} entries")
        else:
            print(f"  WARNING: CXR embeddings not found at {cxr_embedding_path}")
            self.cxr_embeddings = {}

        # CXR embedding dimension
        if self.cxr_embeddings:
            first_emb = next(iter(self.cxr_embeddings.values()))
            self.cxr_dim = len(first_emb)
        else:
            self.cxr_dim = 4096

        # Load pre-computed text embeddings (must match the model's expected hidden_size).
        # supports separate pkls per encoder via env var MIMIC_TEXT_EMB_PKL,
        # so (base 768d) and (large 1024d) caches can coexist.
        text_pkl_name = os.environ.get("MIMIC_TEXT_EMB_PKL", "text_embeddings.pkl")
        text_emb_path = os.path.join(data_dir, text_pkl_name)
        if os.path.exists(text_emb_path):
            with open(text_emb_path, "rb") as f:
                self.text_embeddings = pickle.load(f)
            sample_dim = (
                len(next(iter(self.text_embeddings.values())))
                if self.text_embeddings else 0
            )
            print(
                f"  Text embeddings loaded: {len(self.text_embeddings)} entries "
                f"({sample_dim}d) from {text_pkl_name}"
            )
            self.use_precomputed_text = True
        else:
            self.text_embeddings = {}
            self.use_precomputed_text = False
            print(
                f"  WARNING: No precomputed text embeddings at {text_emb_path}, "
                f"will use raw text (slow!)"
            )

        # Pre-index hadm_ids for fast CXR lookup
        self.hadm_ids = self.df["hadm_id"].values

        # Missing modality table
        self.simulate_missing = self.missing_info.get("simulate_missing", False)
        missing_ratio = self.missing_info.get("ratio", 0.0)
        missing_type = self.missing_info.get("type", "both")
        missing_table_root = self.missing_info.get("missing_table_root", "")

        self.missing_table = self._load_or_create_missing_table(
            missing_ratio, missing_type, missing_table_root
        )

        # Stats
        n_with_cxr = sum(1 for h in self.hadm_ids if h in self.cxr_embeddings)
        mortality_rate = self.df["mortality_1yr"].mean()
        print(f"  With CXR: {n_with_cxr}/{len(self.df)}")
        print(f"  Mortality rate: {mortality_rate:.3f}")

    def _load_or_create_missing_table(self, ratio, mtype, table_root):
        """Load existing or create new missing table."""
        n = len(self.df)

        if table_root and ratio > 0:
            os.makedirs(table_root, exist_ok=True)
            mr_str = str(ratio).replace(".", "")
            table_name = f"mimic_{self.split}_missing_{mtype}_{mr_str}.pt"
            table_path = os.path.join(table_root, table_name)

            if os.path.exists(table_path):
                table = torch.load(table_path, weights_only=True)
                if len(table) == n:
                    print(f"  Loaded missing table: {table_path}")
                    return table.numpy()

        # Create new table
        table = np.zeros(n, dtype=np.int32)
        if ratio > 0:
            n_missing = int(n * ratio)
            missing_idx = np.random.choice(n, n_missing, replace=False)

            if mtype == "text":
                table[missing_idx] = 1
            elif mtype == "omics":
                table[missing_idx] = 2
            elif mtype == "image":
                table[missing_idx] = 3
            elif mtype == "both":
                codes = np.random.choice([1, 2, 3, 4, 5, 6], size=n_missing)
                table[missing_idx] = codes

            if table_root:
                os.makedirs(table_root, exist_ok=True)
                mr_str = str(ratio).replace(".", "")
                table_name = f"mimic_{self.split}_missing_{mtype}_{mr_str}.pt"
                table_path = os.path.join(table_root, table_name)
                torch.save(torch.tensor(table), table_path)

        return table

    def get_lab_stats(self):
        """Return normalization stats for sharing across splits."""
        return {"mean": self.lab_mean, "std": self.lab_std}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Lab features (pre-normalized)
        omics = torch.tensor(self.lab_tensor[idx], dtype=torch.float32)

        # Text — use precomputed BERT embedding if available
        hadm_id = self.hadm_ids[idx]
        if self.use_precomputed_text and hadm_id in self.text_embeddings:
            text = torch.tensor(self.text_embeddings[hadm_id], dtype=torch.float32)
        elif self.use_precomputed_text:
            text = torch.zeros(768, dtype=torch.float32)
        else:
            text_str = str(row.get("text", "")) if pd.notna(row.get("text")) else ""
            text = (text_str,)  # raw text tuple for TextEncoder

        # CXR embedding
        if hadm_id in self.cxr_embeddings:
            cxr = torch.tensor(self.cxr_embeddings[hadm_id], dtype=torch.float32)
        else:
            cxr = torch.zeros(self.cxr_dim, dtype=torch.float32)

        # Survival / mortality
        time_val = float(row["time"])
        event_val = int(row["event"])
        label_val = int(row["mortality_1yr"])

        # Missing modality
        missing_code = int(self.missing_table[idx])

        # Apply missing simulation
        if missing_code in [1, 4, 5]:  # text missing
            if self.use_precomputed_text:
                text = torch.zeros(768, dtype=torch.float32)
            else:
                text = ("",)
        if missing_code in [2, 4, 6]:  # labs missing
            omics = torch.zeros_like(omics)
        if missing_code in [3, 5, 6]:  # cxr missing
            cxr = torch.zeros_like(cxr)

        # Wrap raw text strings in tuple for collate; tensors stay as-is
        if not torch.is_tensor(text):
            text = (text,) if isinstance(text, str) else text

        return {
            "omics": omics,
            "text": text,
            "image": cxr,
            "time": torch.tensor(time_val, dtype=torch.float32),
            "event": torch.tensor(event_val, dtype=torch.long),
            "label": torch.tensor(label_val, dtype=torch.long),
            "missing_type": torch.tensor(missing_code, dtype=torch.float32),
        }
