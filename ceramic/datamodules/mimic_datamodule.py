"""MIMIC-IV DataModule for CERAMIC v2 framework.

Standalone LightningDataModule — bypasses MTDataModule / BaseDataModule
since MIMICDatasetV2 uses a simpler dict-of-tensors format without Arrow tables.
"""

import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader

from ceramic.datasets.mimic_dataset import MIMICDatasetV2


def mimic_collate_fn(batch):
    """Custom collate for MIMICDatasetV2.

    Stacks tensors. Text can be either pre-computed 768d embeddings (tensor)
    or raw strings (tuple) — handle both.
    """
    first_text = batch[0]["text"]
    if torch.is_tensor(first_text):
        # Pre-computed BERT embeddings — stack as tensor
        texts = torch.stack([s["text"] for s in batch])
    else:
        # Raw text strings — collect into list for TextEncoder
        texts = [s["text"][0] for s in batch]
    omics = torch.stack([s["omics"] for s in batch])
    image = torch.stack([s["image"] for s in batch])
    missing_type = torch.stack([s["missing_type"] for s in batch])

    # Remap missing codes for AD-classification baselines (max code 2):
    # text→rna(1), omics→atac(2), image→comp(ignored by AD baselines)
    # code 3(img only) → 0, code 4(text+omics) → random 1/2,
    # code 5(text+img) → 1, code 6(omics+img) → 2
    mt_ad = missing_type.clone()
    mt_ad[missing_type == 3] = 0
    mask4 = (missing_type == 4)
    if mask4.any():
        mt_ad[mask4] = torch.randint(1, 3, (mask4.sum().item(),)).float()
    mt_ad[missing_type == 5] = 1
    mt_ad[missing_type == 6] = 2

    return {
        "text": texts,
        "omics": omics,
        "image": image,
        # AD-classification baseline aliases: text→rna, omics→atac, image→composition
        "rna": texts if torch.is_tensor(texts) else None,
        "atac": omics,
        "composition": image,
        "time": torch.stack([s["time"] for s in batch]),
        "event": torch.stack([s["event"] for s in batch]),
        "label": torch.stack([s["label"] for s in batch]),
        "missing_type": mt_ad,           # remapped for baselines (0-2)
        "missing_type_full": missing_type, # original (0-6) for CERAMIC survival
    }


class MIMICDataModuleV2(LightningDataModule):
    """LightningDataModule for MIMIC-IV multimodal survival data."""

    def __init__(self, _config):
        super().__init__()
        self.data_dir = _config["data_root"]
        self.batch_size = _config.get("per_gpu_batchsize", 16)
        self.num_workers = _config.get("num_workers", 4)
        self.max_text_len = _config.get("max_text_len", 256)

        # CXR embedding path (optional override)
        self.cxr_embedding_path = _config.get("cxr_embedding_path", None)

        # Missing modality config — flatten from TCGA-style nested dicts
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
        self._lab_stats = None

    def setup(self, stage=None):
        if self.train_dataset is not None:
            return  # already set up

        # Train first — compute lab stats
        self.train_dataset = MIMICDatasetV2(
            data_dir=self.data_dir,
            split="train",
            max_text_len=self.max_text_len,
            missing_info=self._missing_cfgs["train"],
            cxr_embedding_path=self.cxr_embedding_path,
        )
        self._lab_stats = self.train_dataset.get_lab_stats()

        # Val / Test share train's lab normalization stats
        self.val_dataset = MIMICDatasetV2(
            data_dir=self.data_dir,
            split="val",
            max_text_len=self.max_text_len,
            missing_info=self._missing_cfgs["val"],
            cxr_embedding_path=self.cxr_embedding_path,
            lab_stats=self._lab_stats,
        )
        self.test_dataset = MIMICDatasetV2(
            data_dir=self.data_dir,
            split="test",
            max_text_len=self.max_text_len,
            missing_info=self._missing_cfgs["test"],
            cxr_embedding_path=self.cxr_embedding_path,
            lab_stats=self._lab_stats,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=mimic_collate_fn,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=mimic_collate_fn,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=mimic_collate_fn,
        )
