"""Simple baselines for missing modality handling.

All three share CERAMIC's encoders, projectors, fusion, and survival head.
They differ only in how missing modalities are imputed.

Also includes classification-mode base class (_BaselineClassificationEncoder)
for AD tasks, where all 3 modalities are numerical (no BERT/TextEncoder).
"""

from typing import Any, Dict, List

import os
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn

from ..encoders import OmicsEncoder, Projector, TextEncoder
from ..fusion import SurvivalFusion
from ..heads import ClassificationHead, SurvivalHead
from ..losses import SurvivalLoss
from ..metrics import calculate_classification_metrics
from ..results_io import dump_test_metrics
from ..model_base import BaseMultiModalSurvivalModule


class _BaselineWithSharedEncoder(BaseMultiModalSurvivalModule):
    """Shared encoder/projector/head setup for all simple baselines.

    Subclasses override `_handle_missing_modalities` only.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        torch.set_float32_matmul_precision("high")

        self.path_prefix = config["path_prefix"]
        self.log_dir = os.path.join(self.path_prefix, "logs")
        os.makedirs(self.log_dir, exist_ok=True)

        self.batch_size = config.get("batch_size", 16)
        self.max_text_len = config.get("max_text_len", 512)
        self.PROJ_DIM = 2048
        self.OMICS_INPUT_DIM = config.get("omics_input_dim", 216)
        self.IMAGE_INPUT_DIM = config.get("image_input_dim", 1024)

        # Encoders / projectors (same as CERAMIC)
        self.text_encoder = TextEncoder(config)
        self.omics_encoder = OmicsEncoder(
            input_dim=self.OMICS_INPUT_DIM, output_dim=768
        )
        self.text_projector = Projector(768, self.PROJ_DIM)
        self.img_projector = Projector(self.IMAGE_INPUT_DIM, self.PROJ_DIM)
        self.omics_projector = Projector(768, self.PROJ_DIM)

        # Fusion and heads (same as CERAMIC)
        self.fusion = SurvivalFusion(self.PROJ_DIM, num_modalities=3)
        self.survival_head = SurvivalHead(self.PROJ_DIM * 3)

        # Load pre-trained Stage 1 weights (encoders + projectors)
        self._load_pretrained_weights()

    def _load_pretrained_weights(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Dataset-specific checkpoint prefix (tcga or mimic)
        ckpt_prefix = self.config.get("ckpt_prefix", "tcga")
        ckpt_dir_name = self.config.get("ckpt_dir_name", "stage1")

        # Omics encoder
        omics_path = f"{self.path_prefix}/checkpoints/{ckpt_dir_name}/{ckpt_prefix}_omics_encoder.pt"
        if os.path.exists(omics_path):
            self.omics_encoder.load_state_dict(
                torch.load(omics_path, map_location=device, weights_only=False)
            )
            print("Loaded pre-trained omics encoder")

        # Projectors
        projector_paths = {
            "text": f"{self.path_prefix}/checkpoints/{ckpt_dir_name}/{ckpt_prefix}_text_projector.pt",
            "omics": f"{self.path_prefix}/checkpoints/{ckpt_dir_name}/{ckpt_prefix}_omics_projector.pt",
            "img": f"{self.path_prefix}/checkpoints/{ckpt_dir_name}/{ckpt_prefix}_img_projector.pt",
        }
        for name, path in projector_paths.items():
            proj = getattr(self, f"{name}_projector")
            if os.path.exists(path):
                proj.load_state_dict(
                    torch.load(path, map_location=device, weights_only=False)
                )
                print(f"Loaded pre-trained {name} projector")

    # ---------- modality processing (identical to CERAMIC) ----------
    def _process_text(self, batch):
        if "text" not in batch:
            return torch.zeros(len(batch.get("time", [0])), 768, device=self.device)
        text_data = batch["text"]
        if torch.is_tensor(text_data):
            return text_data.to(self.device)
        return self.text_encoder(text_data)

    def _process_image(self, batch):
        if "image" not in batch:
            return torch.zeros(
                len(batch.get("time", [0])), self.PROJ_DIM, device=self.device
            )
        if isinstance(batch["image"], list):
            if all(torch.is_tensor(img) for img in batch["image"]):
                images = torch.stack(batch["image"]).to(self.device)
            else:
                images = torch.zeros(
                    len(batch["time"]), 3, 224, 224, device=self.device
                )
        else:
            images = batch["image"].to(self.device)

        if images.dim() == 2:
            return self.img_projector(images)
        else:
            return self.img_projector(images.view(images.size(0), -1))

    def _process_omics(self, batch):
        if "omics" not in batch:
            return torch.zeros(len(batch.get("time", [0])), 768, device=self.device)
        omics_data = batch["omics"].to(self.device)
        if omics_data.shape[1] < self.OMICS_INPUT_DIM:
            padding = torch.zeros(
                (omics_data.shape[0], self.OMICS_INPUT_DIM - omics_data.shape[1]),
                device=self.device,
            )
            omics_data = torch.cat([omics_data, padding], dim=1)
        return self.omics_encoder(omics_data)

    # ---------- abstract: subclass overrides this ----------
    def _handle_missing_modalities(self, text_proj, image_proj, omics_proj, missing_type):
        raise NotImplementedError

    # ---------- forward & loss ----------
    def forward_and_loss(self, batch):
        text_raw = self._process_text(batch)
        omics_raw = self._process_omics(batch)
        image_proj = self._process_image(batch)

        text_proj = self.text_projector(text_raw)
        omics_proj = self.omics_projector(omics_raw)

        missing_type = batch.get("missing_type")
        if missing_type is not None:
            missing_type = missing_type.to(self.device)
        else:
            missing_type = torch.zeros(text_proj.size(0), device=self.device)

        text_proj, image_proj, omics_proj = self._handle_missing_modalities(
            text_proj, image_proj, omics_proj, missing_type
        )

        fused_features, _ = self.fusion(text_proj, image_proj, omics_proj)
        log_hazard = self.survival_head(fused_features)

        survival_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        if "time" in batch and "event" in batch:
            time = batch["time"].to(self.device)
            event = batch["event"].to(self.device)
            survival_loss = SurvivalLoss.cox_ph_loss(log_hazard, time, event)

        return {
            "survival_loss": survival_loss,
            "log_hazard": log_hazard,
            "survival_time": batch.get(
                "time", torch.zeros(log_hazard.size(0), device=self.device)
            ),
            "survival_event": batch.get(
                "event", torch.zeros(log_hazard.size(0), device=self.device)
            ),
        }

    def configure_optimizers(self):
        param_groups = [
            {"params": self.survival_head.parameters(), "lr": 1e-4},
            {"params": self.fusion.transformer.parameters(), "lr": 5e-5},
            {"params": self.text_projector.parameters(), "lr": 1e-5},
            {"params": self.img_projector.parameters(), "lr": 1e-5},
            {"params": self.omics_projector.parameters(), "lr": 1e-5},
        ]
        optimizer = torch.optim.AdamW(
            param_groups, eps=1e-8, betas=(0.9, 0.98), weight_decay=0.01
        )
        from torch.optim.lr_scheduler import CosineAnnealingLR

        scheduler = CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
        return [optimizer], [scheduler]


# ============================================================================
# Baseline 1: Zero Imputation
# ============================================================================
MISSING_PATTERNS = {"text": [1, 4, 5], "image": [3, 5, 6], "omics": [2, 4, 6]}


class ZeroImputeModel(_BaselineWithSharedEncoder):
    """Replace missing modality features with zero vectors."""

    def _handle_missing_modalities(self, text_proj, image_proj, omics_proj, missing_type):
        target_dtype = text_proj.dtype
        image_proj = image_proj.to(dtype=target_dtype)
        omics_proj = omics_proj.to(dtype=target_dtype)

        # Build masks: True = present, False = missing
        text_mask = torch.ones(text_proj.size(0), 1, device=self.device, dtype=target_dtype)
        image_mask = torch.ones(image_proj.size(0), 1, device=self.device, dtype=target_dtype)
        omics_mask = torch.ones(omics_proj.size(0), 1, device=self.device, dtype=target_dtype)

        for modality, patterns in MISSING_PATTERNS.items():
            for p in patterns:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if modality == "text":
                    text_mask = text_mask * (1.0 - is_p)
                elif modality == "image":
                    image_mask = image_mask * (1.0 - is_p)
                else:
                    omics_mask = omics_mask * (1.0 - is_p)

        return text_proj * text_mask, image_proj * image_mask, omics_proj * omics_mask


# ============================================================================
# Baseline 2: Mean Imputation
# ============================================================================
class MeanImputeModel(_BaselineWithSharedEncoder):
    """Replace missing modality features with running mean of seen features.

    During training, maintains an exponential moving average of each modality's
    projected features. Missing modalities are replaced with this running mean.
    """

    def __init__(self, config):
        super().__init__(config)
        self.ema_decay = 0.99
        # Register buffers for running means (updated during training)
        self.register_buffer("text_mean", torch.zeros(self.PROJ_DIM))
        self.register_buffer("image_mean", torch.zeros(self.PROJ_DIM))
        self.register_buffer("omics_mean", torch.zeros(self.PROJ_DIM))
        self.register_buffer("means_initialized", torch.tensor(False))

    def _update_means(self, text_proj, image_proj, omics_proj, missing_type):
        """Update EMA means using non-missing samples only."""
        with torch.no_grad():
            for modality, patterns in MISSING_PATTERNS.items():
                # Find samples where this modality is NOT missing
                is_missing = torch.zeros(len(missing_type), dtype=torch.bool, device=self.device)
                for p in patterns:
                    is_missing |= (missing_type == p)
                present_idx = torch.where(~is_missing)[0]
                if len(present_idx) == 0:
                    continue

                if modality == "text":
                    feat = text_proj[present_idx]
                    mean_attr = "text_mean"
                elif modality == "image":
                    feat = image_proj[present_idx]
                    mean_attr = "image_mean"
                else:
                    feat = omics_proj[present_idx]
                    mean_attr = "omics_mean"

                batch_mean = feat.mean(dim=0).to(dtype=self.text_mean.dtype)
                current = getattr(self, mean_attr)
                if not self.means_initialized:
                    setattr(self, mean_attr, batch_mean)
                else:
                    updated = self.ema_decay * current + (1 - self.ema_decay) * batch_mean
                    setattr(self, mean_attr, updated)

            if not self.means_initialized:
                self.means_initialized = torch.tensor(True, device=self.device)

    def _handle_missing_modalities(self, text_proj, image_proj, omics_proj, missing_type):
        target_dtype = text_proj.dtype
        image_proj = image_proj.to(dtype=target_dtype)
        omics_proj = omics_proj.to(dtype=target_dtype)

        # Update running means during training
        if self.training:
            self._update_means(text_proj, image_proj, omics_proj, missing_type)

        # Build masks: 1 = present, 0 = missing
        text_mask = torch.ones(text_proj.size(0), 1, device=self.device, dtype=target_dtype)
        image_mask = torch.ones(image_proj.size(0), 1, device=self.device, dtype=target_dtype)
        omics_mask = torch.ones(omics_proj.size(0), 1, device=self.device, dtype=target_dtype)

        for modality, patterns in MISSING_PATTERNS.items():
            for p in patterns:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if modality == "text":
                    text_mask = text_mask * (1.0 - is_p)
                elif modality == "image":
                    image_mask = image_mask * (1.0 - is_p)
                else:
                    omics_mask = omics_mask * (1.0 - is_p)

        # Replace missing with mean: present * feature + missing * mean
        text_proj = text_proj * text_mask + (1.0 - text_mask) * self.text_mean.to(dtype=target_dtype)
        image_proj = image_proj * image_mask + (1.0 - image_mask) * self.image_mean.to(dtype=target_dtype)
        omics_proj = omics_proj * omics_mask + (1.0 - omics_mask) * self.omics_mean.to(dtype=target_dtype)

        return text_proj, image_proj, omics_proj


# ============================================================================
# Baseline 3: Modality Dropout (training-time augmentation, no imputation)
# ============================================================================
class ModalityDropoutModel(_BaselineWithSharedEncoder):
    """During training, randomly drop each modality with probability p_drop.

    At test time, missing modalities are replaced with zero vectors.
    This mimics training-time robustness via stochastic modality dropout,
    similar to approaches used in SMIL and other works.
    """

    def __init__(self, config):
        super().__init__(config)
        self.p_drop = config.get("modality_dropout_p", 0.3)

    def _handle_missing_modalities(self, text_proj, image_proj, omics_proj, missing_type):
        target_dtype = text_proj.dtype
        image_proj = image_proj.to(dtype=target_dtype)
        omics_proj = omics_proj.to(dtype=target_dtype)

        B = text_proj.size(0)

        # Build actual-missing masks (1=present, 0=missing)
        text_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        image_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        omics_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)

        for modality, patterns in MISSING_PATTERNS.items():
            for p in patterns:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if modality == "text":
                    text_mask = text_mask * (1.0 - is_p)
                elif modality == "image":
                    image_mask = image_mask * (1.0 - is_p)
                else:
                    omics_mask = omics_mask * (1.0 - is_p)

        # During training: additional random dropout (vectorized)
        if self.training:
            dropout_text = (torch.rand(B, 1, device=self.device) > self.p_drop).to(dtype=target_dtype)
            dropout_image = (torch.rand(B, 1, device=self.device) > self.p_drop).to(dtype=target_dtype)
            dropout_omics = (torch.rand(B, 1, device=self.device) > self.p_drop).to(dtype=target_dtype)
            text_mask = text_mask * dropout_text
            image_mask = image_mask * dropout_image
            omics_mask = omics_mask * dropout_omics

        return text_proj * text_mask, image_proj * image_mask, omics_proj * omics_mask


# ============================================================================
# Classification Base Class for AD (no TextEncoder, 3 OmicsEncoders)
# ============================================================================
# AD missing codes: 0=complete, 1=RNA missing, 2=ATAC missing
AD_MISSING_PATTERNS = {"rna": [1], "atac": [2]}


class _BaselineClassificationEncoder(pl.LightningModule):
    """Base class for AD classification baselines.

    Uses 3 OmicsEncoders (RNA, ATAC, Composition) instead of
    TextEncoder + OmicsEncoder. Uses CrossEntropyLoss and classification metrics.

    Subclasses override ``_handle_missing_modalities`` only.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config

        torch.set_float32_matmul_precision("high")

        self.path_prefix = config["path_prefix"]
        self.log_dir = os.path.join(self.path_prefix, "logs")
        os.makedirs(self.log_dir, exist_ok=True)

        self.batch_size = config.get("batch_size", 16)
        self.PROJ_DIM = 2048
        self.num_classes = config.get("num_classes", 3)

        self.RNA_INPUT_DIM = config.get("rna_input_dim", 256)
        self.ATAC_INPUT_DIM = config.get("atac_input_dim", 256)
        self.COMP_INPUT_DIM = config.get("comp_input_dim", 34)

        # Encoders (all OmicsEncoder)
        self.rna_encoder = OmicsEncoder(input_dim=self.RNA_INPUT_DIM, output_dim=768)
        self.atac_encoder = OmicsEncoder(input_dim=self.ATAC_INPUT_DIM, output_dim=768)
        self.comp_encoder = OmicsEncoder(input_dim=self.COMP_INPUT_DIM, output_dim=768)

        # Projectors
        self.rna_projector = Projector(768, self.PROJ_DIM)
        self.atac_projector = Projector(768, self.PROJ_DIM)
        self.comp_projector = Projector(768, self.PROJ_DIM)

        # Fusion and classification head
        self.fusion = SurvivalFusion(self.PROJ_DIM, num_modalities=3)
        self.classification_head = ClassificationHead(
            self.PROJ_DIM * 3, num_classes=self.num_classes
        )

        # Loss
        self.criterion = nn.CrossEntropyLoss()

        # Tracking
        self.train_losses: List[float] = []
        self.val_logits: List[torch.Tensor] = []
        self.val_labels: List[torch.Tensor] = []
        self.val_losses: List[float] = []
        self.test_logits: List[torch.Tensor] = []
        self.test_labels: List[torch.Tensor] = []
        self.training_logs: List[Dict[str, Any]] = []

        # Load pretrained weights
        self._load_pretrained_weights()

    def _load_pretrained_weights(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_prefix = self.config.get("ckpt_prefix", "ad")
        ckpt_dir = f"{self.path_prefix}/checkpoints/{self.config.get('ckpt_dir_name', 'stage1')}"

        for name, attr in [("rna", "rna_encoder"), ("atac", "atac_encoder"),
                           ("comp", "comp_encoder")]:
            path = os.path.join(ckpt_dir, f"{ckpt_prefix}_{name}_encoder.pt")
            if os.path.exists(path):
                getattr(self, attr).load_state_dict(
                    torch.load(path, map_location=device, weights_only=False)
                )
                print(f"Loaded pre-trained {name} encoder")

        for name in ("rna", "atac", "comp"):
            path = os.path.join(ckpt_dir, f"{ckpt_prefix}_{name}_projector.pt")
            if os.path.exists(path):
                getattr(self, f"{name}_projector").load_state_dict(
                    torch.load(path, map_location=device, weights_only=False)
                )
                print(f"Loaded pre-trained {name} projector")

    # ---------- modality processing ----------
    def _process_rna(self, batch):
        if "rna" not in batch:
            B = batch["label"].size(0)
            return torch.zeros(B, 768, device=self.device)
        return self.rna_encoder(batch["rna"].to(self.device))

    def _process_atac(self, batch):
        if "atac" not in batch:
            B = batch["label"].size(0)
            return torch.zeros(B, 768, device=self.device)
        return self.atac_encoder(batch["atac"].to(self.device))

    def _process_comp(self, batch):
        if "composition" not in batch:
            B = batch["label"].size(0)
            return torch.zeros(B, 768, device=self.device)
        return self.comp_encoder(batch["composition"].to(self.device))

    # ---------- abstract ----------
    def _handle_missing_modalities(self, rna_proj, atac_proj, comp_proj, missing_type):
        raise NotImplementedError

    # ---------- forward & loss ----------
    def forward_and_loss(self, batch):
        rna_raw = self._process_rna(batch)
        atac_raw = self._process_atac(batch)
        comp_raw = self._process_comp(batch)

        rna_proj = self.rna_projector(rna_raw)
        atac_proj = self.atac_projector(atac_raw)
        comp_proj = self.comp_projector(comp_raw)

        missing_type = batch.get("missing_type")
        if missing_type is not None:
            missing_type = missing_type.to(self.device)
        else:
            missing_type = torch.zeros(rna_proj.size(0), device=self.device)

        rna_proj, atac_proj, comp_proj = self._handle_missing_modalities(
            rna_proj, atac_proj, comp_proj, missing_type
        )

        fused_features, _ = self.fusion(rna_proj, atac_proj, comp_proj)
        logits = self.classification_head(fused_features)

        labels = batch["label"].to(self.device)
        loss = self.criterion(logits, labels)

        return {"loss": loss, "logits": logits, "labels": labels}

    # ---------- Lightning hooks ----------
    def training_step(self, batch, batch_idx):
        output = self.forward_and_loss(batch)
        loss = output["loss"]
        self.log("train/loss", loss, on_step=True, prog_bar=True)
        self.train_losses.append(loss.item())
        return loss

    def on_train_epoch_end(self):
        if self.train_losses:
            epoch_loss = float(np.mean(self.train_losses))
            self.log("train/epoch_loss", epoch_loss, on_epoch=True, prog_bar=True)
            self.training_logs.append({
                "epoch": self.current_epoch,
                "train_loss": epoch_loss,
            })
        self.train_losses = []

    def validation_step(self, batch, batch_idx):
        output = self.forward_and_loss(batch)
        loss = output["loss"]
        self.val_logits.append(output["logits"].detach().cpu())
        self.val_labels.append(output["labels"].detach().cpu())
        self.val_losses.append(loss.item())
        self.log("val/loss", loss, on_step=True, prog_bar=False)
        return loss

    def on_validation_epoch_end(self):
        if not self.val_logits:
            return
        all_logits = torch.cat(self.val_logits, dim=0).numpy()
        all_labels = torch.cat(self.val_labels, dim=0).numpy()
        metrics = calculate_classification_metrics(all_logits, all_labels)
        auc = metrics.get("auc_macro")
        f1 = metrics.get("f1_macro")
        acc = metrics.get("accuracy")
        if auc is not None:
            self.log("val/auc_macro", auc, on_epoch=True, prog_bar=True)
        if f1 is not None:
            self.log("val/f1_macro", f1, on_epoch=True)
        if acc is not None:
            self.log("val/accuracy", acc, on_epoch=True)
        self.val_logits = []
        self.val_labels = []
        self.val_losses = []

    def test_step(self, batch, batch_idx):
        output = self.forward_and_loss(batch)
        self.test_logits.append(output["logits"].detach().cpu())
        self.test_labels.append(output["labels"].detach().cpu())
        return output["loss"]

    def on_test_epoch_end(self):
        if not self.test_logits:
            return
        all_logits = torch.cat(self.test_logits, dim=0).numpy()
        all_labels = torch.cat(self.test_labels, dim=0).numpy()
        metrics = calculate_classification_metrics(all_logits, all_labels)
        dump_test_metrics(self, metrics)
        auc = metrics.get("auc_macro")
        f1 = metrics.get("f1_macro")
        acc = metrics.get("accuracy")
        if auc is not None:
            self.log("test/auc_macro", auc, on_epoch=True)
        if f1 is not None:
            self.log("test/f1_macro", f1, on_epoch=True)
        if acc is not None:
            self.log("test/accuracy", acc, on_epoch=True)
        self.test_logits = []
        self.test_labels = []

    def configure_optimizers(self):
        param_groups = [
            {"params": self.classification_head.parameters(), "lr": 1e-4},
            {"params": self.fusion.transformer.parameters(), "lr": 5e-5},
            {"params": self.rna_projector.parameters(), "lr": 1e-5},
            {"params": self.atac_projector.parameters(), "lr": 1e-5},
            {"params": self.comp_projector.parameters(), "lr": 1e-5},
        ]
        optimizer = torch.optim.AdamW(
            param_groups, eps=1e-8, betas=(0.9, 0.98), weight_decay=0.01
        )
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-6)
        return [optimizer], [scheduler]


# ============================================================================
# AD Baseline 1: Zero Imputation (Classification)
# ============================================================================
class ZeroImputeADModel(_BaselineClassificationEncoder):
    """Replace missing modality features with zero vectors (AD classification)."""

    def _handle_missing_modalities(self, rna_proj, atac_proj, comp_proj, missing_type):
        target_dtype = rna_proj.dtype
        B = rna_proj.size(0)

        rna_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        atac_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)

        for modality, patterns in AD_MISSING_PATTERNS.items():
            for p in patterns:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if modality == "rna":
                    rna_mask = rna_mask * (1.0 - is_p)
                elif modality == "atac":
                    atac_mask = atac_mask * (1.0 - is_p)

        return rna_proj * rna_mask, atac_proj * atac_mask, comp_proj


# ============================================================================
# AD Baseline 2: Mean Imputation (Classification)
# ============================================================================
class MeanImputeADModel(_BaselineClassificationEncoder):
    """Replace missing modality features with running mean (AD classification)."""

    def __init__(self, config):
        super().__init__(config)
        self.ema_decay = 0.99
        self.register_buffer("rna_mean", torch.zeros(self.PROJ_DIM))
        self.register_buffer("atac_mean", torch.zeros(self.PROJ_DIM))
        self.register_buffer("means_initialized", torch.tensor(False))

    def _update_means(self, rna_proj, atac_proj, missing_type):
        with torch.no_grad():
            for modality, patterns in AD_MISSING_PATTERNS.items():
                is_missing = torch.zeros(len(missing_type), dtype=torch.bool, device=self.device)
                for p in patterns:
                    is_missing |= (missing_type == p)
                present_idx = torch.where(~is_missing)[0]
                if len(present_idx) == 0:
                    continue

                if modality == "rna":
                    feat = rna_proj[present_idx]
                    mean_attr = "rna_mean"
                else:
                    feat = atac_proj[present_idx]
                    mean_attr = "atac_mean"

                batch_mean = feat.mean(dim=0).to(dtype=self.rna_mean.dtype)
                current = getattr(self, mean_attr)
                if not self.means_initialized:
                    setattr(self, mean_attr, batch_mean)
                else:
                    updated = self.ema_decay * current + (1 - self.ema_decay) * batch_mean
                    setattr(self, mean_attr, updated)

            if not self.means_initialized:
                self.means_initialized = torch.tensor(True, device=self.device)

    def _handle_missing_modalities(self, rna_proj, atac_proj, comp_proj, missing_type):
        target_dtype = rna_proj.dtype
        B = rna_proj.size(0)

        if self.training:
            self._update_means(rna_proj, atac_proj, missing_type)

        rna_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        atac_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)

        for modality, patterns in AD_MISSING_PATTERNS.items():
            for p in patterns:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if modality == "rna":
                    rna_mask = rna_mask * (1.0 - is_p)
                elif modality == "atac":
                    atac_mask = atac_mask * (1.0 - is_p)

        rna_proj = rna_proj * rna_mask + (1.0 - rna_mask) * self.rna_mean.to(dtype=target_dtype)
        atac_proj = atac_proj * atac_mask + (1.0 - atac_mask) * self.atac_mean.to(dtype=target_dtype)

        return rna_proj, atac_proj, comp_proj


# ============================================================================
# AD Baseline 3: Modality Dropout (Classification)
# ============================================================================
class ModalityDropoutADModel(_BaselineClassificationEncoder):
    """Random modality dropout during training for AD classification."""

    def __init__(self, config):
        super().__init__(config)
        self.p_drop = config.get("modality_dropout_p", 0.3)

    def _handle_missing_modalities(self, rna_proj, atac_proj, comp_proj, missing_type):
        target_dtype = rna_proj.dtype
        B = rna_proj.size(0)

        rna_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        atac_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)

        for modality, patterns in AD_MISSING_PATTERNS.items():
            for p in patterns:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if modality == "rna":
                    rna_mask = rna_mask * (1.0 - is_p)
                elif modality == "atac":
                    atac_mask = atac_mask * (1.0 - is_p)

        if self.training:
            dropout_rna = (torch.rand(B, 1, device=self.device) > self.p_drop).to(dtype=target_dtype)
            dropout_atac = (torch.rand(B, 1, device=self.device) > self.p_drop).to(dtype=target_dtype)
            rna_mask = rna_mask * dropout_rna
            atac_mask = atac_mask * dropout_atac

        return rna_proj * rna_mask, atac_proj * atac_mask, comp_proj
