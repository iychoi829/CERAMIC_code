"""Multimodal-AD DataModule for CERAMIC v2 framework.

Standalone LightningDataModule — bypasses MTDataModule / BaseDataModule
since ADDatasetV2 uses a simple dict-of-tensors format without text tokenization.

All 3 modalities (RNA, ATAC, Composition) are pre-computed numerical features.
"""

import os

import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader

from ceramic.datasets.ad_dataset import ADDatasetV2


def ad_collate_fn(batch):
    """Custom collate for ADDatasetV2.

    All modalities are tensors — just stack them.
    No text tokenization needed.
    """
    return {
        "rna": torch.stack([s["rna"] for s in batch]),
        "atac": torch.stack([s["atac"] for s in batch]),
        "composition": torch.stack([s["composition"] for s in batch]),
        "label": torch.stack([s["label"] for s in batch]),
        "missing_type": torch.stack([s["missing_type"] for s in batch]),
        "idx": torch.stack([s["idx"] for s in batch]),
    }


class ADDataModuleV2(LightningDataModule):
    """LightningDataModule for Multimodal-AD classification data."""

    def __init__(self, _config):
        super().__init__()
        self.data_dir = _config["data_root"]
        self.batch_size = _config.get("per_gpu_batchsize", 16)
        self.num_workers = _config.get("num_workers", 4)

        # Missing modality config — flatten from nested dicts
        ratio_cfg = _config.get("missing_ratio", {})
        type_cfg = _config.get("missing_type", {})
        test_ratio = _config.get("test_ratio", None)
        test_type = _config.get("test_type", None)

        self._missing_cfgs = {}
        for split in ("train", "val", "test"):
            r = ratio_cfg.get(split, 0) if isinstance(ratio_cfg, dict) else 0
            t = type_cfg.get(split, "both") if isinstance(type_cfg, dict) else "both"
            self._missing_cfgs[split] = {
                "ratio": r,
                "type": t,
                "missing_table_root": _config.get("missing_table_root", ""),
                "simulate_missing": _config.get("simulate_missing", False),
            }

        # Override val/test with explicit test_ratio / test_type if provided
        if test_ratio is not None:
            for split in ("val", "test"):
                self._missing_cfgs[split]["ratio"] = test_ratio
        if test_type is not None:
            for split in ("val", "test"):
                self._missing_cfgs[split]["type"] = test_type

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self._rna_stats = None
        self._atac_stats = None

    def setup(self, stage=None):
        if self.train_dataset is not None:
            return  # already set up

        # Train first — compute normalization stats
        self.train_dataset = ADDatasetV2(
            data_dir=self.data_dir,
            split="train",
            missing_info=self._missing_cfgs["train"],
        )
        self._rna_stats = self.train_dataset.get_rna_stats()
        self._atac_stats = self.train_dataset.get_atac_stats()

        # Val / Test share train's normalization stats
        self.val_dataset = ADDatasetV2(
            data_dir=self.data_dir,
            split="val",
            missing_info=self._missing_cfgs["val"],
            rna_stats=self._rna_stats,
            atac_stats=self._atac_stats,
        )
        self.test_dataset = ADDatasetV2(
            data_dir=self.data_dir,
            split="test",
            missing_info=self._missing_cfgs["test"],
            rna_stats=self._rna_stats,
            atac_stats=self._atac_stats,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=ad_collate_fn,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=ad_collate_fn,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=ad_collate_fn,
        )
