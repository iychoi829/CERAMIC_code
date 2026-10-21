"""CERAMIC v2 module for MIMIC-IV binary CLASSIFICATION (1-year mortality).

Same architecture as model_mimic.py (survival version) but with:
    - ClassificationHead (-> 2 classes) instead of SurvivalHead (-> 1)
    - CrossEntropyLoss instead of Cox PH loss
    - Metrics: AUC, F1, Accuracy instead of C-index
    - Uses "label" (mortality_1yr) from batch, not "time"/"event"

Checkpoint prefix: "mimic_" (shares Stage 1 with survival version)
"""

from typing import Any, Dict, List

import os

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn

from .encoders import OmicsEncoder, Projector, TextEncoder
from .fusion import SurvivalFusion
from .heads import ClassificationHead
from .imputation import MultiModalImputationModule
from .metrics import calculate_classification_metrics
from .results_io import dump_test_metrics


class CeramicMIMICClassificationModuleV2(pl.LightningModule):
    """CERAMIC v2 model for MIMIC-IV binary mortality classification."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config

        torch.set_float32_matmul_precision("high")

        self.path_prefix = config["path_prefix"]
        self.log_dir = os.path.join(self.path_prefix, "logs")
        os.makedirs(self.log_dir, exist_ok=True)

        self.batch_size = config.get("batch_size", 16)
        self.max_text_len = config.get("max_text_len", 256)
        self.PROJ_DIM = 2048
        self.num_classes = config.get("num_classes", 2)

        # MIMIC dimensions
        self.OMICS_INPUT_DIM = config.get("omics_input_dim", 150)
        self.IMAGE_INPUT_DIM = config.get("image_input_dim", 1376)

        # Encoders / projectors (same as survival version)
        self.text_encoder = TextEncoder(config)
        self.omics_encoder = OmicsEncoder(
            input_dim=self.OMICS_INPUT_DIM, output_dim=768
        )

        self.text_projector = Projector(768, self.PROJ_DIM)
        self.img_projector = Projector(self.IMAGE_INPUT_DIM, self.PROJ_DIM)
        self.omics_projector = Projector(768, self.PROJ_DIM)

        # Codebooks
        self.register_buffer("text_codebook", None)
        self.register_buffer("img_codebook", None)
        self.register_buffer("omics_codebook", None)

        # Fusion
        self.fusion = SurvivalFusion(self.PROJ_DIM, num_modalities=3)

        # Classification head (binary: 2 classes)
        self.classification_head = ClassificationHead(
            self.PROJ_DIM * 3, num_classes=self.num_classes
        )

        # Imputation
        from .imputation_learned import build_imputation_module
        self.imputation_module = build_imputation_module(config, proj_dim=self.PROJ_DIM)
        print(f"[imputation] type={config.get('imputation_type', 'cosine_softmax')} "
              f"-> {type(self.imputation_module).__name__}", flush=True)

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

        # Load pre-trained Stage 1 weights (shared with survival version)
        self._load_pretrained_weights()

    # ---------- weight & codebook loading ----------
    def _load_pretrained_weights(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_dir = f"{self.path_prefix}/checkpoints/{self.config.get('ckpt_dir_name', 'stage1')}"

        # Omics encoder
        omics_path = os.path.join(ckpt_dir, "mimic_omics_encoder.pt")
        if os.path.exists(omics_path):
            self.omics_encoder.load_state_dict(
                torch.load(omics_path, map_location=device, weights_only=False)
            )
            print("Loaded pre-trained MIMIC omics encoder")

        # Projectors
        for name in ("text", "omics", "img"):
            path = os.path.join(ckpt_dir, f"mimic_{name}_projector.pt")
            if os.path.exists(path):
                getattr(self, f"{name}_projector").load_state_dict(
                    torch.load(path, map_location=device, weights_only=False)
                )
                print(f"Loaded pre-trained MIMIC {name} projector")
            else:
                print(f"MIMIC {name} projector not found at {path} "
                      f"(training from scratch)")

        # Codebooks
        for name, attr in [("text", "text_codebook"),
                           ("omics", "omics_codebook"),
                           ("img", "img_codebook")]:
            path = os.path.join(ckpt_dir, f"mimic_{name}_codebook.pt")
            cb = self._load_codebook(name, path, device)
            if cb is not None:
                setattr(self, attr, cb)

    @staticmethod
    def _load_codebook(name: str, path: str, device: torch.device):
        if not os.path.exists(path):
            print(f"Codebook '{name}' not found at {path}")
            return None
        try:
            loaded = torch.load(path, map_location=device, weights_only=False)
            if isinstance(loaded, dict) and "codebook" in loaded:
                tensor = loaded["codebook"]
            elif torch.is_tensor(loaded):
                tensor = loaded
            else:
                print(f"Could not extract tensor for codebook '{name}'")
                return None
            print(f"Loaded {name} codebook with shape {tensor.shape}")
            return tensor
        except Exception as e:
            print(f"Error loading codebook '{name}': {e}")
            return None

    # ---------- modality processing ----------
    def _process_text(self, batch: Dict[str, Any]) -> torch.Tensor:
        if "text" not in batch:
            B = batch["label"].size(0)
            return torch.zeros(B, 768, device=self.device)
        text_data = batch["text"]
        if torch.is_tensor(text_data):
            return text_data.to(self.device)
        return self.text_encoder(text_data)

    def _process_image(self, batch: Dict[str, Any]) -> torch.Tensor:
        if "image" not in batch:
            B = batch["label"].size(0)
            return torch.zeros(B, self.PROJ_DIM, device=self.device)
        images = batch["image"].to(self.device)
        if images.dim() == 2:
            return self.img_projector(images)
        else:
            return self.img_projector(images.view(images.size(0), -1))

    def _process_omics(self, batch: Dict[str, Any]) -> torch.Tensor:
        if "omics" not in batch:
            B = batch["label"].size(0)
            return torch.zeros(B, 768, device=self.device)
        omics_data = batch["omics"].to(self.device)
        if omics_data.shape[1] < self.OMICS_INPUT_DIM:
            padding = torch.zeros(
                (omics_data.shape[0], self.OMICS_INPUT_DIM - omics_data.shape[1]),
                device=self.device,
            )
            omics_data = torch.cat([omics_data, padding], dim=1)
        return self.omics_encoder(omics_data)

    # ---------- missing handling (same as survival) ----------
    def _handle_missing_modalities(
        self,
        text_projected: torch.Tensor,
        image_projected: torch.Tensor,
        omics_projected: torch.Tensor,
        missing_type: torch.Tensor,
    ):
        target_dtype = text_projected.dtype
        image_projected = image_projected.to(dtype=target_dtype)
        omics_projected = omics_projected.to(dtype=target_dtype)

        missing_patterns = {
            "text": [1, 4, 5], "image": [3, 5, 6], "omics": [2, 4, 6]
        }
        codebook_attr = {
            "text": "text_codebook",
            "image": "img_codebook",
            "omics": "omics_codebook",
        }

        for modality, patterns in missing_patterns.items():
            matching_indices = []
            for p in patterns:
                matches = torch.where(missing_type == p)[0]
                if len(matches) > 0:
                    matching_indices.append(matches)
            if not matching_indices:
                continue

            missing_idx = torch.cat(matching_indices)
            if len(missing_idx) == 0:
                continue

            available = {}
            if modality != "text":
                available["text"] = text_projected[missing_idx]
            if modality != "image":
                available["image"] = image_projected[missing_idx]
            if modality != "omics":
                available["omics"] = omics_projected[missing_idx]

            codebook = getattr(self, codebook_attr[modality])
            if codebook is None:
                continue
            codebook = codebook.to(dtype=target_dtype)

            if available:
                imputed = self.imputation_module.weighted_imputation(
                    missing_idx, available, codebook
                ).to(dtype=target_dtype)

                if modality == "text":
                    text_projected[missing_idx] = imputed
                elif modality == "image":
                    image_projected[missing_idx] = imputed
                else:
                    omics_projected[missing_idx] = imputed

        return text_projected, image_projected, omics_projected

    # ---------- forward ----------
    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        text_raw = self._process_text(batch)
        omics_raw = self._process_omics(batch)
        image_proj = self._process_image(batch)

        text_proj = self.text_projector(text_raw)
        omics_proj = self.omics_projector(omics_raw)

        mt_key = "missing_type_full" if "missing_type_full" in batch else "missing_type"
        if mt_key in batch and batch[mt_key].sum() > 0:
            missing_type = batch[mt_key].to(self.device)
            text_proj, image_proj, omics_proj = self._handle_missing_modalities(
                text_proj, image_proj, omics_proj, missing_type
            )

        fused_features, attn_weights = self.fusion(
            text_proj, image_proj, omics_proj
        )
        logits = self.classification_head(fused_features)

        return {"logits": logits, "attention_weights": attn_weights}

    # ---------- Lightning hooks ----------
    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        output = self.forward(batch)
        logits = output["logits"]
        labels = batch["label"].to(self.device)
        loss = self.criterion(logits, labels)
        self.log("train/loss", loss, on_step=True, prog_bar=True)
        self.train_losses.append(loss.item())
        return loss

    def on_train_epoch_end(self) -> None:
        if self.train_losses:
            epoch_loss = np.mean(self.train_losses)
            self.log("train/epoch_loss", epoch_loss, on_epoch=True, prog_bar=True)
            self.training_logs.append({
                "epoch": self.current_epoch,
                "train_loss": epoch_loss,
                "val_loss": None,
                "val_auc": None, "val_f1": None, "val_accuracy": None,
            })
        self.train_losses = []

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        output = self.forward(batch)
        logits = output["logits"]
        labels = batch["label"].to(self.device)
        loss = self.criterion(logits, labels)
        self.val_logits.append(logits.detach().cpu())
        self.val_labels.append(labels.detach().cpu())
        self.val_losses.append(loss.item())
        self.log("val/loss", loss, on_step=True, prog_bar=False)
        return loss

    def on_validation_epoch_end(self) -> None:
        if not self.val_logits:
            return
        all_logits = torch.cat(self.val_logits, dim=0).numpy()
        all_labels = torch.cat(self.val_labels, dim=0).numpy()
        val_loss = float(np.mean(self.val_losses)) if self.val_losses else 0.0

        metrics = calculate_classification_metrics(all_logits, all_labels)
        auc = metrics.get("auc_macro", None)
        f1 = metrics.get("f1_macro", None)
        accuracy = metrics.get("accuracy", None)

        if auc is not None:
            self.log("val/auc_macro", auc, on_epoch=True, prog_bar=True)
        if f1 is not None:
            self.log("val/f1_macro", f1, on_epoch=True)
        if accuracy is not None:
            self.log("val/accuracy", accuracy, on_epoch=True)

        if self.training_logs:
            self.training_logs[-1].update({
                "val_loss": val_loss,
                "val_auc": auc, "val_f1": f1, "val_accuracy": accuracy,
            })
        if self.log_dir:
            self._save_training_logs()

        self.val_logits = []
        self.val_labels = []
        self.val_losses = []

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        output = self.forward(batch)
        logits = output["logits"]
        labels = batch["label"].to(self.device)
        loss = self.criterion(logits, labels)
        self.test_logits.append(logits.detach().cpu())
        self.test_labels.append(labels.detach().cpu())
        return loss

    def on_test_epoch_end(self) -> None:
        if not self.test_logits:
            return
        all_logits = torch.cat(self.test_logits, dim=0).numpy()
        all_labels = torch.cat(self.test_labels, dim=0).numpy()

        metrics = calculate_classification_metrics(all_logits, all_labels)
        dump_test_metrics(self, metrics)
        auc = metrics.get("auc_macro", None)
        f1 = metrics.get("f1_macro", None)
        accuracy = metrics.get("accuracy", None)

        if auc is not None:
            self.log("test/auc_macro", auc, on_epoch=True)
        if f1 is not None:
            self.log("test/f1_macro", f1, on_epoch=True)
        if accuracy is not None:
            self.log("test/accuracy", accuracy, on_epoch=True)

        self.test_logits = []
        self.test_labels = []

    def _save_training_logs(self):
        import pandas as pd
        log_df = pd.DataFrame(self.training_logs)
        cols = ["epoch", "train_loss", "val_loss",
                "val_auc", "val_f1", "val_accuracy"]
        for col in cols:
            if col not in log_df.columns:
                log_df[col] = None
        log_df = log_df[cols]
        log_file = os.path.join(self.log_dir, "mimic_training_logs.csv")
        log_df.to_csv(log_file, index=False)

    # ---------- optimizers ----------
    def configure_optimizers(self):
        param_groups = [
            {"params": self.classification_head.parameters(), "lr": 1e-4},
            {"params": self.fusion.transformer.parameters(), "lr": 5e-5},
            {"params": self.text_projector.parameters(), "lr": 1e-5},
            {"params": self.img_projector.parameters(), "lr": 1e-5},
            {"params": self.omics_projector.parameters(), "lr": 1e-5},
        ]
        optimizer = torch.optim.AdamW(
            param_groups, eps=1e-8, betas=(0.9, 0.98), weight_decay=0.01
        )
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-6)
        return [optimizer], [scheduler]
