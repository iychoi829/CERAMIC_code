"""CERAMIC v2 module for Multimodal-AD 3-class classification.

KEY DIFFERENCES from TCGA/MIMIC:
    - 3-class CLASSIFICATION (nonAD/earlyAD/lateAD), NOT survival
    - All 3 modalities are numerical (no BERT/TextEncoder):
        RNA (256d) -> OmicsEncoder -> 768d -> Projector -> 2048d
        ATAC (256d) -> OmicsEncoder -> 768d -> Projector -> 2048d
        Composition (34d) -> OmicsEncoder -> 768d -> Projector -> 2048d
    - Uses ClassificationHead (-> 3 classes) instead of SurvivalHead (-> 1)
    - Uses CrossEntropyLoss instead of Cox PH loss
    - Metrics: AUC (macro), F1 (macro), Accuracy instead of C-index
    - Missing codes: 0=complete, 1=RNA missing, 2=ATAC missing
      (Composition is always available)
    - Does NOT inherit from BaseMultiModalSurvivalModule (standalone LightningModule)

Checkpoint prefix: "ad_"
"""

from typing import Any, Dict, List

import os

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import OmicsEncoder, Projector
from .fusion import SurvivalFusion, CrossAttentionFusionV4
from .fusion_gated import GatedCrossAttentionFusion
from .heads import ClassificationHead
from .imputation import MultiModalImputationModule
from .metrics import calculate_classification_metrics
from .results_io import dump_test_metrics


class CeramicADModuleV2(pl.LightningModule):
    """CERAMIC v2 model for Multimodal-AD classification.

    Uses 3 OmicsEncoders (RNA, ATAC, Composition) instead of
    TextEncoder + OmicsEncoder + ImageProjector.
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

        # Modality input dimensions
        self.RNA_INPUT_DIM = config.get("rna_input_dim", 256)
        self.ATAC_INPUT_DIM = config.get("atac_input_dim", 256)
        self.COMP_INPUT_DIM = config.get("comp_input_dim", 34)

        # Encoders: all 3 modalities use OmicsEncoder (no BERT needed)
        self.rna_encoder = OmicsEncoder(
            input_dim=self.RNA_INPUT_DIM, output_dim=768
        )
        self.atac_encoder = OmicsEncoder(
            input_dim=self.ATAC_INPUT_DIM, output_dim=768
        )
        self.comp_encoder = OmicsEncoder(
            input_dim=self.COMP_INPUT_DIM, output_dim=768
        )

        # Projectors: all -> shared 2048d space
        self.rna_projector = Projector(768, self.PROJ_DIM)
        self.atac_projector = Projector(768, self.PROJ_DIM)
        self.comp_projector = Projector(768, self.PROJ_DIM)

        # Codebooks (loaded from Stage 1, registered as buffers)
        self.register_buffer("rna_codebook", None)
        self.register_buffer("atac_codebook", None)
        self.register_buffer("comp_codebook", None)

        # Fusion
        fusion_type = config.get("fusion_type", "transformer")
        if fusion_type == "crossattn":
            self.fusion = CrossAttentionFusionV4(self.PROJ_DIM, num_modalities=3, num_layers=1)
        elif fusion_type == "gated_xattn":
            self.fusion = GatedCrossAttentionFusion(
                self.PROJ_DIM, num_modalities=3,
                num_heads=config.get("fusion_num_heads", 8),
                dropout=config.get("fusion_dropout", 0.1),
            )
        else:
            self.fusion = SurvivalFusion(self.PROJ_DIM, num_modalities=3)

        # Classification head instead of SurvivalHead
        self.classification_head = ClassificationHead(
            self.PROJ_DIM * 3, num_classes=self.num_classes
        )

        # switchable imputation (default = cosine+softmax, training-free)
        from .imputation_learned import build_imputation_module
        self.imputation_module = build_imputation_module(config, proj_dim=self.PROJ_DIM)

        # Loss
        _cw=__import__('os').environ.get('CLASS_WEIGHTS','')
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor([float(x) for x in _cw.split(',')]) if _cw else None)

        # Tracking state
        self.train_losses: List[float] = []
        self.val_logits: List[torch.Tensor] = []
        self.val_labels: List[torch.Tensor] = []
        self.val_losses: List[float] = []
        self.test_logits: List[torch.Tensor] = []
        self.test_labels: List[torch.Tensor] = []

        self.training_logs: List[Dict[str, Any]] = []

        # Load pre-trained Stage 1 weights
        self._load_pretrained_weights()

    # ---------- weight & codebook loading ----------
    def _load_pretrained_weights(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_dir = f"{self.path_prefix}/checkpoints/{self.config.get('ckpt_dir_name', 'stage1')}"

        # Encoders
        encoder_paths = {
            "rna": ("rna_encoder", f"{ckpt_dir}/ad_rna_encoder.pt"),
            "atac": ("atac_encoder", f"{ckpt_dir}/ad_atac_encoder.pt"),
            "comp": ("comp_encoder", f"{ckpt_dir}/ad_comp_encoder.pt"),
        }
        for name, (attr, path) in encoder_paths.items():
            if os.path.exists(path):
                getattr(self, attr).load_state_dict(
                    torch.load(path, map_location=device, weights_only=False)
                )
                print(f"Loaded pre-trained AD {name} encoder")
            else:
                print(f"AD {name} encoder not found at {path} (training from scratch)")

        # Projectors
        for name in ("rna", "atac", "comp"):
            path = os.path.join(ckpt_dir, f"ad_{name}_projector.pt")
            if os.path.exists(path):
                getattr(self, f"{name}_projector").load_state_dict(
                    torch.load(path, map_location=device, weights_only=False)
                )
                print(f"Loaded pre-trained AD {name} projector")
            else:
                print(f"AD {name} projector not found at {path} (training from scratch)")

        # Codebooks
        for name, attr in [("rna", "rna_codebook"), ("atac", "atac_codebook"),
                           ("comp", "comp_codebook")]:
            path = os.path.join(ckpt_dir, f"ad_{name}_codebook.pt")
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
    def _process_rna(self, batch: Dict[str, Any]) -> torch.Tensor:
        if "rna" not in batch:
            B = batch["label"].size(0)
            return torch.zeros(B, 768, device=self.device)
        rna_data = batch["rna"].to(self.device)
        return self.rna_encoder(rna_data)

    def _process_atac(self, batch: Dict[str, Any]) -> torch.Tensor:
        if "atac" not in batch:
            B = batch["label"].size(0)
            return torch.zeros(B, 768, device=self.device)
        atac_data = batch["atac"].to(self.device)
        return self.atac_encoder(atac_data)

    def _process_comp(self, batch: Dict[str, Any]) -> torch.Tensor:
        if "composition" not in batch:
            B = batch["label"].size(0)
            return torch.zeros(B, 768, device=self.device)
        comp_data = batch["composition"].to(self.device)
        return self.comp_encoder(comp_data)

    # ---------- missing handling ----------
    def _handle_missing_modalities(
        self,
        rna_projected: torch.Tensor,
        atac_projected: torch.Tensor,
        comp_projected: torch.Tensor,
        missing_type: torch.Tensor,
    ):
        """Handle missing modalities via codebook imputation.

        AD missing codes:
            0 = complete
            1 = RNA missing
            2 = ATAC missing
        Composition is always available.
        """
        target_dtype = rna_projected.dtype
        atac_projected = atac_projected.to(dtype=target_dtype)
        comp_projected = comp_projected.to(dtype=target_dtype)

        # RNA missing (code 1)
        rna_missing_idx = torch.where(missing_type == 1)[0]
        if len(rna_missing_idx) > 0 and self.rna_codebook is not None:
            available = {
                "atac": atac_projected[rna_missing_idx],
                "comp": comp_projected[rna_missing_idx],
            }
            codebook = self.rna_codebook.to(dtype=target_dtype)
            imputed = self.imputation_module.weighted_imputation(
                rna_missing_idx, available, codebook
            ).to(dtype=target_dtype)
            rna_projected[rna_missing_idx] = imputed

        # ATAC missing (code 2)
        atac_missing_idx = torch.where(missing_type == 2)[0]
        if len(atac_missing_idx) > 0 and self.atac_codebook is not None:
            available = {
                "rna": rna_projected[atac_missing_idx],
                "comp": comp_projected[atac_missing_idx],
            }
            codebook = self.atac_codebook.to(dtype=target_dtype)
            imputed = self.imputation_module.weighted_imputation(
                atac_missing_idx, available, codebook
            ).to(dtype=target_dtype)
            atac_projected[atac_missing_idx] = imputed

        return rna_projected, atac_projected, comp_projected

    # ---------- forward ----------
    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        rna_raw = self._process_rna(batch)
        atac_raw = self._process_atac(batch)
        comp_raw = self._process_comp(batch)

        rna_proj = self.rna_projector(rna_raw)
        atac_proj = self.atac_projector(atac_raw)
        comp_proj = self.comp_projector(comp_raw)

        # Handle missing modalities
        if "missing_type" in batch and batch["missing_type"].sum() > 0:
            missing_type = batch["missing_type"].to(self.device)
            rna_proj, atac_proj, comp_proj = self._handle_missing_modalities(
                rna_proj, atac_proj, comp_proj, missing_type
            )

        # Fusion (SurvivalFusion expects 3 modality tensors)
        fused_features, attn_weights = self.fusion(rna_proj, atac_proj, comp_proj)

        # Classification
        logits = self.classification_head(fused_features)

        return {
            "logits": logits,
            "attention_weights": attn_weights,
        }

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
                "val_auc_macro": None,
                "val_f1_macro": None,
                "val_accuracy": None,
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

        auc_macro = metrics.get("auc_macro", None)
        f1_macro = metrics.get("f1_macro", None)
        accuracy = metrics.get("accuracy", None)

        if auc_macro is not None:
            self.log("val/auc_macro", auc_macro, on_epoch=True, prog_bar=True)
        if f1_macro is not None:
            self.log("val/f1_macro", f1_macro, on_epoch=True)
        if accuracy is not None:
            self.log("val/accuracy", accuracy, on_epoch=True)

        if self.training_logs:
            self.training_logs[-1].update({
                "val_loss": val_loss,
                "val_auc_macro": auc_macro,
                "val_f1_macro": f1_macro,
                "val_accuracy": accuracy,
            })

        # Save training logs
        if self.log_dir:
            self._save_training_logs()

        # Reset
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
        if "idx" in batch:
            if not hasattr(self, "test_idx"):
                self.test_idx = []
            self.test_idx.append(batch["idx"].detach().cpu())

        return loss

    def on_test_epoch_end(self) -> None:
        if not self.test_logits:
            return

        all_logits = torch.cat(self.test_logits, dim=0).numpy()
        all_labels = torch.cat(self.test_labels, dim=0).numpy()

        metrics = calculate_classification_metrics(all_logits, all_labels)
        dump_test_metrics(self, metrics)

        auc_macro = metrics.get("auc_macro", None)
        f1_macro = metrics.get("f1_macro", None)
        accuracy = metrics.get("accuracy", None)

        if auc_macro is not None:
            self.log("test/auc_macro", auc_macro, on_epoch=True)
        if f1_macro is not None:
            self.log("test/f1_macro", f1_macro, on_epoch=True)
        if accuracy is not None:
            self.log("test/accuracy", accuracy, on_epoch=True)

        _dump=__import__("os").environ.get("DUMP_PREDS","")
        if _dump and getattr(self, "test_idx", None):
            try:
                import numpy as _np, torch as _t, os as _os
                _os.makedirs(_os.path.dirname(_dump) or ".", exist_ok=True)
                _np.savez(_dump, logits=all_logits, labels=all_labels, idx=_t.cat(self.test_idx).numpy())
                print(f"[DUMP_PREDS] saved {all_logits.shape[0]} test predictions to {_dump}")
            except Exception as _e:
                print(f"[DUMP_PREDS] FAILED ({_e}); metrics unaffected")
        # Reset
        self.test_logits = []
        self.test_labels = []
        self.test_idx = []

    def _save_training_logs(self):
        """Save training logs to CSV."""
        import pandas as pd

        log_df = pd.DataFrame(self.training_logs)
        cols = ["epoch", "train_loss", "val_loss",
                "val_auc_macro", "val_f1_macro", "val_accuracy"]
        for col in cols:
            if col not in log_df.columns:
                log_df[col] = None
        log_df = log_df[cols]

        log_file = os.path.join(self.log_dir, "training_logs.csv")
        log_df.to_csv(log_file, index=False)

    # ---------- optimizers ----------
    def configure_optimizers(self):
        param_groups = [
            {"params": self.classification_head.parameters(), "lr": float(__import__("os").environ.get("LR_HEAD", 1e-4))},
            {"params": self.fusion.parameters(), "lr": float(__import__("os").environ.get("LR_FUSION", 5e-5))},
            {"params": self.rna_projector.parameters(), "lr": 1e-5},
            {"params": self.atac_projector.parameters(), "lr": 1e-5},
            {"params": self.comp_projector.parameters(), "lr": 1e-5},
            {"params": self.rna_encoder.parameters(), "lr": 1e-5},
            {"params": self.atac_encoder.parameters(), "lr": 1e-5},
            {"params": self.comp_encoder.parameters(), "lr": 1e-5},
        ]

        imputation_params = [
            p for p in self.imputation_module.parameters() if p.requires_grad
        ]
        if imputation_params:
            param_groups.append({"params": imputation_params, "lr": 5e-5})

        optimizer = torch.optim.AdamW(
            param_groups, eps=1e-8, betas=(0.9, 0.98), weight_decay=0.01
        )

        from torch.optim.lr_scheduler import CosineAnnealingLR

        scheduler = CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-6)
        return [optimizer], [scheduler]
