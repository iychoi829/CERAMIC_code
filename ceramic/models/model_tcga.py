from typing import Any, Dict

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import OmicsEncoder, Projector, TextEncoder
from .encoders_ft_transformer import FTTransformerOmicsEncoder
from .encoders_saint import SAINTOmicsEncoder
from .fusion import SurvivalFusion, CrossAttentionFusionV4
from .fusion_gated import GatedCrossAttentionFusion
from .heads import SurvivalHead
from .heads_deepsurv import DeepSurvHead
from .imputation import MultiModalImputationModule
from .losses import SurvivalLoss
from .model_base import BaseMultiModalSurvivalModule


class CeramicTCGAModuleV2(BaseMultiModalSurvivalModule):
    """Refactored TCGA survival model using modular v2 components."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        torch.set_float32_matmul_precision("high")

        self.path_prefix = config["path_prefix"]
        self.ckpt_dir_name = config.get("ckpt_dir_name", "stage1")
        self.log_dir = os.path.join(self.path_prefix, "logs")
        os.makedirs(self.log_dir, exist_ok=True)

        self.batch_size = config.get("batch_size", 16)
        self.max_text_len = config.get("max_text_len", 512)
        self.PROJ_DIM = 2048
        # Omics input dim: 216 (quality-filtered RPPA proteins with ≤5% missing)
        self.OMICS_INPUT_DIM = config.get("omics_input_dim", 216)

        # Encoders / projectors
        self.text_encoder = TextEncoder(config)
        # prep: pull text hidden dim from encoder (768 for base, 1024 for large).
        self.TEXT_HIDDEN = self.text_encoder.hidden_size
        omics_encoder_type = config.get("omics_encoder_type", "mlp")
        if omics_encoder_type == "ft_transformer":
            self.omics_encoder = FTTransformerOmicsEncoder(
                input_dim=self.OMICS_INPUT_DIM, output_dim=768
            )
        elif omics_encoder_type == "saint":
            self.omics_encoder = SAINTOmicsEncoder(
                input_dim=self.OMICS_INPUT_DIM, output_dim=768
            )
        else:
            self.omics_encoder = OmicsEncoder(
                input_dim=self.OMICS_INPUT_DIM, output_dim=768
            )

        # Image input dim: 1024 for UNI features, 2048 for ResNet/patch features,
        # or 150528 for raw pixels (legacy). Configurable via config["image_input_dim"].
        self.IMAGE_INPUT_DIM = config.get("image_input_dim", 1024)

        self.text_projector = Projector(self.TEXT_HIDDEN, self.PROJ_DIM)
        self.img_projector = Projector(self.IMAGE_INPUT_DIM, self.PROJ_DIM)
        self.omics_projector = Projector(768, self.PROJ_DIM)

        # Codebooks (loaded later, registered as buffers for state_dict/GPU handling)
        self.register_buffer("text_codebook", None)
        self.register_buffer("img_codebook", None)
        self.register_buffer("omics_codebook", None)

        # Fusion and heads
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

        head_type = config.get("head_type", "mlp")
        if head_type == "deepsurv":
            self.survival_head = DeepSurvHead(self.PROJ_DIM * 3, out_dim=1)
        else:
            self.survival_head = SurvivalHead(self.PROJ_DIM * 3)

        # Imputation
        # switchable imputation (default = cosine+softmax, training-free)
        from .imputation_learned import build_imputation_module
        self.imputation_module = build_imputation_module(config, proj_dim=self.PROJ_DIM)
        print(f"[imputation] type={config.get('imputation_type', 'cosine_softmax')} "
              f"-> {type(self.imputation_module).__name__}", flush=True)

        # Load pre-trained weights (Stage 1 checkpoints)
        self._load_pretrained_weights()

    # ---------- weight & codebook loading ----------
    def _load_pretrained_weights(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        map_location = device

        # Omics encoder
        omics_path = f"{self.path_prefix}/checkpoints/{self.ckpt_dir_name}/tcga_omics_encoder.pt"
        if os.path.exists(omics_path):
            try:
                self.omics_encoder.load_state_dict(
                    torch.load(omics_path, map_location=map_location, weights_only=False)
                )
                print("Loaded pre-trained omics encoder")
            except (RuntimeError, KeyError) as e:
                print(f"Omics encoder ckpt incompatible with current type ({type(self.omics_encoder).__name__}): {e}")
                print("Using random init for omics encoder; train fresh Stage 1 if needed.")

        # Projectors (all three from Stage 1)
        projector_paths = {
            "text": f"{self.path_prefix}/checkpoints/{self.ckpt_dir_name}/tcga_text_projector.pt",
            "omics": f"{self.path_prefix}/checkpoints/{self.ckpt_dir_name}/tcga_omics_projector.pt",
            "img": f"{self.path_prefix}/checkpoints/{self.ckpt_dir_name}/tcga_img_projector.pt",
        }

        for name, path in projector_paths.items():
            projector_to_load = getattr(self, f"{name}_projector")
            if os.path.exists(path):
                checkpoint = torch.load(
                    path, map_location=map_location, weights_only=False
                )
                projector_to_load.load_state_dict(checkpoint)
                print(f"Loaded pre-trained {name} projector")
            else:
                print(f"Projector file not found at: {path}")

        # Codebooks — assign to registered buffers
        text_cb = self._load_codebook(
            "text", f"{self.path_prefix}/checkpoints/{self.ckpt_dir_name}/tcga_text_codebook.pt", device
        )
        if text_cb is not None:
            self.text_codebook = text_cb

        omics_cb = self._load_codebook(
            "omics", f"{self.path_prefix}/checkpoints/{self.ckpt_dir_name}/tcga_omics_codebook.pt", device
        )
        if omics_cb is not None:
            self.omics_codebook = omics_cb

        image_cb = self._load_codebook(
            "image",
            f"{self.path_prefix}/checkpoints/{self.ckpt_dir_name}/tcga_img_codebook.pt",
            device,
        )
        if image_cb is not None:
            self.img_codebook = image_cb

    @staticmethod
    def _load_codebook(name: str, path: str, device: torch.device):
        if not os.path.exists(path):
            print(f"Codebook '{name}' not found at {path}")
            return None

        try:
            loaded = torch.load(path, map_location=device, weights_only=False)
            if isinstance(loaded, dict) and "codebook" in loaded:
                codebook_tensor = loaded["codebook"]
            elif torch.is_tensor(loaded):
                codebook_tensor = loaded
            else:
                print(f"Could not extract tensor for codebook '{name}'")
                return None

            print(f"Loaded {name} codebook with shape {codebook_tensor.shape}")
            return codebook_tensor
        except Exception as e:
            print(f"Error loading codebook '{name}': {e}")
            return None

    # ---------- modality processing ----------
    def _process_text(self, batch: Dict[str, Any]) -> torch.Tensor:
        # Iter2: prefer cached text embeddings (PubMedBERT etc) if available
        if "text_embed" in batch and torch.is_tensor(batch["text_embed"]):
            return batch["text_embed"].to(self.device)
        if "text" not in batch:
            return torch.zeros(len(batch.get("time", [0])), self.TEXT_HIDDEN, device=self.device)
        return self.text_encoder(batch["text"])

    def _process_image(self, batch: Dict[str, Any]) -> torch.Tensor:
        if "image" not in batch:
            return torch.zeros(len(batch.get("time", [0])), self.PROJ_DIM, device=self.device)

        if isinstance(batch["image"], list):
            if all(torch.is_tensor(img) for img in batch["image"]):
                images = torch.stack(batch["image"]).to(self.device)
            else:
                batch_size = len(batch["time"])
                images = torch.zeros(
                    batch_size, 3, 224, 224, device=self.device
                )
        else:
            images = batch["image"].to(self.device)

        # If images are already feature vectors (e.g., pre-extracted embeddings),
        # project directly. Otherwise flatten spatial dims first.
        if images.dim() == 2:
            # Already [B, feature_dim] — pre-extracted embeddings
            return self.img_projector(images)
        else:
            img_flattened = images.view(images.size(0), -1)
            return self.img_projector(img_flattened)

    def _process_omics(self, batch: Dict[str, Any]) -> torch.Tensor:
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

    # ---------- missing handling ----------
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

        missing_patterns = {"text": [1, 4, 5], "image": [3, 5, 6], "omics": [2, 4, 6]}
        # Map modality name to buffer attribute name
        codebook_attr = {"text": "text_codebook", "image": "img_codebook", "omics": "omics_codebook"}

        for modality, patterns in missing_patterns.items():
            matching_indices = []
            for p in patterns:
                pattern_matches = torch.where(missing_type == p)[0]
                if len(pattern_matches) > 0:
                    matching_indices.append(pattern_matches)

            if not matching_indices:
                continue

            missing_idx = torch.cat(matching_indices)
            if len(missing_idx) == 0:
                continue

            available_modalities = {}
            if modality != "text":
                available_modalities["text"] = text_projected[missing_idx]
            if modality != "image":
                available_modalities["image"] = image_projected[missing_idx]
            if modality != "omics":
                available_modalities["omics"] = omics_projected[missing_idx]

            codebook = getattr(self, codebook_attr[modality])
            if codebook is None:
                continue
            codebook = codebook.to(dtype=target_dtype)

            if available_modalities:
                imputed_features = self.imputation_module.weighted_imputation(
                    missing_idx, available_modalities, codebook
                ).to(dtype=target_dtype)

                if modality == "text":
                    text_projected[missing_idx] = imputed_features
                elif modality == "image":
                    image_projected[missing_idx] = imputed_features
                else:
                    omics_projected[missing_idx] = imputed_features

        return text_projected, image_projected, omics_projected

    # ---------- main forward & loss ----------
    def forward_and_loss(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        text_raw = self._process_text(batch)
        omics_raw = self._process_omics(batch)
        image_proj = self._process_image(batch)

        text_proj = self.text_projector(text_raw)
        omics_proj = self.omics_projector(omics_raw)

        if "missing_type" in batch and batch["missing_type"].sum() > 0:
            missing_type = batch["missing_type"].to(self.device)
            text_proj, image_proj, omics_proj = self._handle_missing_modalities(
                text_proj, image_proj, omics_proj, missing_type
            )

        fused_features, _ = self.fusion(text_proj, image_proj, omics_proj)
        log_hazard = self.survival_head(fused_features)

        survival_loss = torch.tensor(
            0.0, device=self.device, requires_grad=True
        )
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

    # ---------- optimizers ----------
    def configure_optimizers(self):
        param_groups = [
            {"params": self.survival_head.parameters(), "lr": 1e-4},
            {"params": self.fusion.parameters(), "lr": 5e-5},
            {"params": self.text_projector.parameters(), "lr": 1e-5},
            {"params": self.img_projector.parameters(), "lr": 1e-5},
            {"params": self.omics_projector.parameters(), "lr": 1e-5},
        ]

        # / contain trainable imputation parameters. They must be
        # registered explicitly because they are not children of the fusion or
        # projector modules. The legacy cosine retriever has no parameters.
        imputation_params = [
            p for p in self.imputation_module.parameters() if p.requires_grad
        ]
        if imputation_params:
            param_groups.append({"params": imputation_params, "lr": 5e-5})

        optimizer = torch.optim.AdamW(
            param_groups, eps=1e-8, betas=(0.9, 0.98), weight_decay=0.01
        )

        from torch.optim.lr_scheduler import CosineAnnealingLR

        scheduler = CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
        return [optimizer], [scheduler]
