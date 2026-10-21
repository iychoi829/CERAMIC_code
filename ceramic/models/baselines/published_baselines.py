"""Published baseline models adapted for 3-modality TCGA survival prediction.

All baselines share CERAMIC's encoders, projectors, and survival head.
They differ in how missing modalities are handled (imputation/fusion).

Adapted from:
    - ShaSpec (CVPR 2023): Shared-specific feature decomposition
    - MAP (CVPR 2023): Missing-aware prompts injected into fusion transformer
    - M3Care: GCN-based imputation from similar samples in batch
    - FlexMoE (NeurIPS 2024): Combination-specific learned embeddings + MoE routing
    - FuseMoE: Sparse mixture-of-experts fusion

Also includes AD classification variants (_*ADModel) that use
3 OmicsEncoders, CrossEntropyLoss, and classification metrics.
"""

from typing import Any, Dict, List

import os
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoders import OmicsEncoder, Projector, TextEncoder
from ..fusion import SurvivalFusion, _init_weights
from ..heads import ClassificationHead, SurvivalHead
from ..losses import SurvivalLoss
from ..metrics import calculate_classification_metrics
from ..results_io import dump_test_metrics
from ..model_base import BaseMultiModalSurvivalModule

# Missing pattern codes: 0=none, 1=text, 2=omics, 3=image,
# 4=text+omics, 5=text+image, 6=omics+image
MISSING_PATTERNS = {"text": [1, 4, 5], "image": [3, 5, 6], "omics": [2, 4, 6]}
NUM_MISSING_CODES = 7  # 0-6


class _BaselineWithSharedEncoder(BaseMultiModalSurvivalModule):
    """Shared encoder/projector/head setup for published baselines."""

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

        self.text_encoder = TextEncoder(config)
        self.omics_encoder = OmicsEncoder(
            input_dim=self.OMICS_INPUT_DIM, output_dim=768
        )
        self.text_projector = Projector(768, self.PROJ_DIM)
        self.img_projector = Projector(self.IMAGE_INPUT_DIM, self.PROJ_DIM)
        self.omics_projector = Projector(768, self.PROJ_DIM)

        self._load_pretrained_weights()

    def _load_pretrained_weights(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_prefix = self.config.get("ckpt_prefix", "tcga")
        ckpt_dir_name = self.config.get("ckpt_dir_name", "stage1")
        omics_path = f"{self.path_prefix}/checkpoints/{ckpt_dir_name}/{ckpt_prefix}_omics_encoder.pt"
        if os.path.exists(omics_path):
            self.omics_encoder.load_state_dict(
                torch.load(omics_path, map_location=device, weights_only=False)
            )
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

    def _get_missing_indices(self, modality, missing_type):
        """Get indices of samples missing a given modality."""
        patterns = MISSING_PATTERNS[modality]
        indices = []
        for p in patterns:
            idx = torch.where(missing_type == p)[0]
            if len(idx) > 0:
                indices.append(idx)
        return torch.cat(indices) if indices else torch.tensor([], dtype=torch.long, device=self.device)

    def _default_optimizer(self, extra_params=None):
        param_groups = [
            {"params": self.survival_head.parameters(), "lr": 1e-4},
            {"params": self.text_projector.parameters(), "lr": 1e-5},
            {"params": self.img_projector.parameters(), "lr": 1e-5},
            {"params": self.omics_projector.parameters(), "lr": 1e-5},
        ]
        if hasattr(self, "fusion"):
            param_groups.append(
                {"params": self.fusion.transformer.parameters(), "lr": 5e-5}
            )
        if extra_params:
            param_groups.extend(extra_params)
        optimizer = torch.optim.AdamW(
            param_groups, eps=1e-8, betas=(0.9, 0.98), weight_decay=0.01
        )
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
        return [optimizer], [scheduler]


# ============================================================================
# ShaSpec: Shared-Specific Feature Decomposition (CVPR 2023)
# ============================================================================
class ShaSpecModel(_BaselineWithSharedEncoder):
    """ShaSpec: Learn shared (modality-invariant) and specific (modality-unique) features.

    When a modality is missing, fall back to shared features from available modalities.
    Extra losses: L1 alignment between shared features + domain classifier on specific features.
    """

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM

        # Shared/specific decomposition layers (applied after projection)
        self.shared_layer = nn.Sequential(
            nn.Linear(D, D), nn.LayerNorm(D), nn.GELU()
        )
        self.text_specific = nn.Sequential(
            nn.Linear(D, D), nn.LayerNorm(D), nn.GELU()
        )
        self.image_specific = nn.Sequential(
            nn.Linear(D, D), nn.LayerNorm(D), nn.GELU()
        )
        self.omics_specific = nn.Sequential(
            nn.Linear(D, D), nn.LayerNorm(D), nn.GELU()
        )

        # Compositional layer: fuse shared + specific via residual
        self.compos_conv = nn.Sequential(
            nn.Linear(D * 2, D), nn.GELU()
        )

        # Domain classifier (predict which modality from specific features)
        self.domain_classifier = nn.Sequential(
            nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, 3)
        )

        self.fusion = SurvivalFusion(D, num_modalities=3)
        self.survival_head = SurvivalHead(D * 3)
        self.alpha = 0.1  # shared alignment loss weight
        self.beta = 0.02  # domain classifier loss weight

    def _decompose(self, proj, specific_layer):
        shared = self.shared_layer(proj)
        specific = specific_layer(proj)
        return shared, specific

    def _compose(self, shared, specific):
        residual = self.compos_conv(torch.cat([shared, specific], dim=-1))
        return shared + residual

    def forward_and_loss(self, batch):
        text_raw = self._process_text(batch)
        omics_raw = self._process_omics(batch)
        image_proj = self._process_image(batch)

        text_proj = self.text_projector(text_raw)
        omics_proj = self.omics_projector(omics_raw)

        # Decompose into shared + specific
        text_shared, text_spec = self._decompose(text_proj, self.text_specific)
        image_shared, image_spec = self._decompose(image_proj, self.image_specific)
        omics_shared, omics_spec = self._decompose(omics_proj, self.omics_specific)

        # Handle missing modalities using masks (no in-place modification)
        if "missing_type" in batch:
            missing_type = batch["missing_type"].to(self.device)
        else:
            missing_type = torch.zeros(text_proj.size(0), dtype=torch.long, device=self.device)

        B = text_proj.size(0)
        target_dtype = text_proj.dtype

        # Build masks: 1=present, 0=missing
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

        # Average of all shared features as fallback for missing
        avg_shared = (text_shared + image_shared + omics_shared) / 3.0

        # For missing: use average shared as fallback, zero out specific
        text_shared = text_shared * text_mask + avg_shared * (1.0 - text_mask)
        image_shared = image_shared * image_mask + avg_shared * (1.0 - image_mask)
        omics_shared = omics_shared * omics_mask + avg_shared * (1.0 - omics_mask)

        text_spec = text_spec * text_mask
        image_spec = image_spec * image_mask
        omics_spec = omics_spec * omics_mask

        # Compose: shared + specific → fused
        text_fused = self._compose(text_shared, text_spec)
        image_fused = self._compose(image_shared, image_spec)
        omics_fused = self._compose(omics_shared, omics_spec)

        fused_features, _ = self.fusion(text_fused, image_fused, omics_fused)
        log_hazard = self.survival_head(fused_features)

        # Compute losses
        survival_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        if "time" in batch and "event" in batch:
            time = batch["time"].to(self.device)
            event = batch["event"].to(self.device)
            survival_loss = SurvivalLoss.cox_ph_loss(log_hazard, time, event)

        # Shared alignment loss: pairwise L1 between shared features
        shared_loss = (
            F.l1_loss(text_shared, image_shared)
            + F.l1_loss(image_shared, omics_shared)
            + F.l1_loss(omics_shared, text_shared)
        )

        # Domain classifier loss
        B = text_spec.size(0)
        spec_all = torch.cat([text_spec, image_spec, omics_spec], dim=0)
        domain_labels = torch.cat([
            torch.zeros(B, dtype=torch.long, device=self.device),
            torch.ones(B, dtype=torch.long, device=self.device),
            2 * torch.ones(B, dtype=torch.long, device=self.device),
        ])
        domain_logits = self.domain_classifier(spec_all.detach())
        domain_loss = F.cross_entropy(domain_logits, domain_labels)

        total_loss = survival_loss + self.alpha * shared_loss + self.beta * domain_loss

        return {
            "survival_loss": total_loss,
            "log_hazard": log_hazard,
            "survival_time": batch.get("time", torch.zeros(log_hazard.size(0), device=self.device)),
            "survival_event": batch.get("event", torch.zeros(log_hazard.size(0), device=self.device)),
        }

    def configure_optimizers(self):
        extra = [
            {"params": self.shared_layer.parameters(), "lr": 5e-5},
            {"params": self.text_specific.parameters(), "lr": 5e-5},
            {"params": self.image_specific.parameters(), "lr": 5e-5},
            {"params": self.omics_specific.parameters(), "lr": 5e-5},
            {"params": self.compos_conv.parameters(), "lr": 5e-5},
            {"params": self.domain_classifier.parameters(), "lr": 1e-4},
        ]
        return self._default_optimizer(extra)


# ============================================================================
# MAP: Missing-Aware Prompts (CVPR 2023)
# ============================================================================
class MAPModel(_BaselineWithSharedEncoder):
    """MAP: Inject learnable prompt tokens based on missing pattern.

    7 prompt tensors (one per missing code 0-6) are selected per-sample
    and concatenated to the input of the fusion transformer.
    """

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM
        self.prompt_length = 8  # tokens per prompt

        # 7 learnable prompts (one per missing code)
        self.prompts = nn.ParameterList([
            nn.Parameter(torch.randn(self.prompt_length, D) * 0.02)
            for _ in range(NUM_MISSING_CODES)
        ])

        # Custom fusion that accepts prompts (modified SurvivalFusion)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=D, nhead=8, dim_feedforward=1024,
                dropout=0.1, activation="gelu", batch_first=True,
            ),
            num_layers=4,
        )
        self.attention_weights = nn.Sequential(
            nn.Linear(D, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 3),
        )
        self.transformer.apply(_init_weights)
        self.survival_head = SurvivalHead(D * 3)

    def forward_and_loss(self, batch):
        text_raw = self._process_text(batch)
        omics_raw = self._process_omics(batch)
        image_proj = self._process_image(batch)

        text_proj = self.text_projector(text_raw)
        omics_proj = self.omics_projector(omics_raw)

        target_dtype = text_proj.dtype
        image_proj = image_proj.to(dtype=target_dtype)
        omics_proj = omics_proj.to(dtype=target_dtype)

        B = text_proj.size(0)

        # Build masks for missing modalities (1=present, 0=missing)
        if "missing_type" in batch:
            missing_type = batch["missing_type"].to(self.device)
        else:
            missing_type = torch.zeros(B, dtype=torch.long, device=self.device)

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

        text_proj = text_proj * text_mask
        image_proj = image_proj * image_mask
        omics_proj = omics_proj * omics_mask

        # Build per-sample prompts
        prompt_tokens = []
        for i in range(B):
            code = int(missing_type[i].item())
            prompt_tokens.append(self.prompts[code].unsqueeze(0))
        prompt_tokens = torch.cat(prompt_tokens, dim=0).to(dtype=target_dtype)  # [B, prompt_length, D]

        # Stack: [prompt, text, image, omics]
        features = torch.cat([
            prompt_tokens,
            text_proj.unsqueeze(1),
            image_proj.unsqueeze(1),
            omics_proj.unsqueeze(1),
        ], dim=1)  # [B, prompt_length + 3, D]

        transformed = self.transformer(features)

        # Extract modality features (skip prompt tokens)
        modality_feats = transformed[:, self.prompt_length:, :]  # [B, 3, D]

        pooled = modality_feats.mean(dim=1)
        attn = F.softmax(self.attention_weights(pooled), dim=1)
        weighted = modality_feats * attn.unsqueeze(-1)
        fused = weighted.view(B, -1)  # [B, 3*D]

        log_hazard = self.survival_head(fused)

        survival_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        if "time" in batch and "event" in batch:
            time = batch["time"].to(self.device)
            event = batch["event"].to(self.device)
            survival_loss = SurvivalLoss.cox_ph_loss(log_hazard, time, event)

        return {
            "survival_loss": survival_loss,
            "log_hazard": log_hazard,
            "survival_time": batch.get("time", torch.zeros(log_hazard.size(0), device=self.device)),
            "survival_event": batch.get("event", torch.zeros(log_hazard.size(0), device=self.device)),
        }

    def configure_optimizers(self):
        extra = [
            {"params": self.prompts.parameters(), "lr": 1e-3},
            {"params": self.transformer.parameters(), "lr": 5e-5},
            {"params": self.attention_weights.parameters(), "lr": 5e-5},
        ]
        return self._default_optimizer(extra)


# ============================================================================
# M3Care: GCN-Based Imputation from Similar Samples (KDD 2022)
# ============================================================================
class M3CareModel(_BaselineWithSharedEncoder):
    """M3Care: Impute missing modalities from similar samples in the batch.

    Uses multi-scale Gaussian kernel similarity + 2-layer GCN to aggregate
    features from similar samples. Available modalities are refined;
    missing modalities are imputed from neighbors.
    """

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM

        # Similarity projection (one per modality)
        self.simi_proj_text = nn.Sequential(
            nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D)
        )
        self.simi_proj_image = nn.Sequential(
            nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D)
        )
        self.simi_proj_omics = nn.Sequential(
            nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D)
        )

        # Learnable blending parameters
        self.eps_text = nn.Parameter(torch.ones(1))
        self.eps_image = nn.Parameter(torch.ones(1))
        self.eps_omics = nn.Parameter(torch.ones(1))
        self.threshold = nn.Parameter(torch.ones(1))

        # GCN layers (2 layers per modality)
        self.gcn1_text = nn.Linear(D, D)
        self.gcn2_text = nn.Linear(D, D)
        self.gcn1_image = nn.Linear(D, D)
        self.gcn2_image = nn.Linear(D, D)
        self.gcn1_omics = nn.Linear(D, D)
        self.gcn2_omics = nn.Linear(D, D)

        # Fusion weights (GCN vs original)
        self.weight_net1 = nn.Linear(D, 1)
        self.weight_net2 = nn.Linear(D, 1)

        self.fusion = SurvivalFusion(D, num_modalities=3)
        self.survival_head = SurvivalHead(D * 3)

    @staticmethod
    def _gaussian_kernel(x, kernel_mul=2.0, kernel_num=3):
        """Multi-scale Gaussian kernel similarity."""
        N = x.size(0)
        # Pairwise L2 distances
        xx = (x * x).sum(dim=1, keepdim=True)
        dist = xx + xx.T - 2.0 * x @ x.T
        dist = dist.clamp(min=0)

        bandwidth = dist.sum() / max(N * N - N, 1)
        bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

        kernel_val = sum(torch.exp(-dist / (bw + 1e-8)) for bw in bandwidth_list)
        return kernel_val / kernel_num

    def _gcn_forward(self, adj, x, gcn1, gcn2):
        h = F.relu(adj @ gcn1(x))
        h = F.relu(adj @ gcn2(h))
        return h

    def forward_and_loss(self, batch):
        text_raw = self._process_text(batch)
        omics_raw = self._process_omics(batch)
        image_proj = self._process_image(batch)

        text_proj = self.text_projector(text_raw)
        omics_proj = self.omics_projector(omics_raw)

        target_dtype = text_proj.dtype
        image_proj = image_proj.to(dtype=target_dtype)
        omics_proj = omics_proj.to(dtype=target_dtype)

        B = text_proj.size(0)

        # Get missing info
        if "missing_type" in batch and batch["missing_type"].sum() > 0:
            missing_type = batch["missing_type"].to(self.device)
        else:
            missing_type = torch.zeros(B, dtype=torch.long, device=self.device)

        # Build per-modality availability masks (1=present, 0=missing)
        text_avail = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        image_avail = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        omics_avail = torch.ones(B, 1, device=self.device, dtype=target_dtype)

        for modality, patterns in MISSING_PATTERNS.items():
            for p in patterns:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if modality == "text":
                    text_avail = text_avail * (1.0 - is_p)
                elif modality == "image":
                    image_avail = image_avail * (1.0 - is_p)
                else:
                    omics_avail = omics_avail * (1.0 - is_p)

        # Compute similarity matrices per modality
        def _compute_simi(proj_feat, simi_proj, eps, avail_mask):
            proj_path = self._gaussian_kernel(simi_proj(proj_feat))
            raw_path = self._gaussian_kernel(proj_feat)
            blend = (1 - torch.sigmoid(eps)) * proj_path + torch.sigmoid(eps) * raw_path
            # Mask: only where both samples have this modality
            adj_mask = avail_mask @ avail_mask.T
            return blend * adj_mask

        sim_text = _compute_simi(text_proj, self.simi_proj_text, self.eps_text, text_avail)
        sim_image = _compute_simi(image_proj, self.simi_proj_image, self.eps_image, image_avail)
        sim_omics = _compute_simi(omics_proj, self.simi_proj_omics, self.eps_omics, omics_avail)

        # Aggregate similarity
        sim_combined = (sim_text + sim_image + sim_omics) / 3.0
        sim_combined = F.relu(sim_combined - torch.sigmoid(self.threshold))

        # GCN aggregation per modality
        text_gcn = self._gcn_forward(sim_combined, text_proj, self.gcn1_text, self.gcn2_text)
        image_gcn = self._gcn_forward(sim_combined, image_proj, self.gcn1_image, self.gcn2_image)
        omics_gcn = self._gcn_forward(sim_combined, omics_proj, self.gcn1_omics, self.gcn2_omics)

        # Blend: for available modalities, learn to mix original + GCN;
        # for missing modalities, use pure GCN
        def _blend_or_impute(original, gcn_feat, avail_mask):
            w1 = torch.sigmoid(self.weight_net1(gcn_feat))
            w2 = torch.sigmoid(self.weight_net2(original))
            w1 = w1 / (w1 + w2 + 1e-8)
            blended = w1 * gcn_feat + (1 - w1) * original

            result = original.clone()
            avail_flat = avail_mask.squeeze(-1).bool()
            result[avail_flat] = blended[avail_flat]
            result[~avail_flat] = gcn_feat[~avail_flat]
            return result

        text_final = _blend_or_impute(text_proj, text_gcn, text_avail)
        image_final = _blend_or_impute(image_proj, image_gcn, image_avail)
        omics_final = _blend_or_impute(omics_proj, omics_gcn, omics_avail)

        fused_features, _ = self.fusion(text_final, image_final, omics_final)
        log_hazard = self.survival_head(fused_features)

        survival_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        if "time" in batch and "event" in batch:
            time = batch["time"].to(self.device)
            event = batch["event"].to(self.device)
            survival_loss = SurvivalLoss.cox_ph_loss(log_hazard, time, event)

        return {
            "survival_loss": survival_loss,
            "log_hazard": log_hazard,
            "survival_time": batch.get("time", torch.zeros(log_hazard.size(0), device=self.device)),
            "survival_event": batch.get("event", torch.zeros(log_hazard.size(0), device=self.device)),
        }

    def configure_optimizers(self):
        extra = [
            {"params": self.simi_proj_text.parameters(), "lr": 5e-5},
            {"params": self.simi_proj_image.parameters(), "lr": 5e-5},
            {"params": self.simi_proj_omics.parameters(), "lr": 5e-5},
            {"params": [self.eps_text, self.eps_image, self.eps_omics, self.threshold], "lr": 1e-3},
            {"params": list(self.gcn1_text.parameters()) + list(self.gcn2_text.parameters()), "lr": 5e-5},
            {"params": list(self.gcn1_image.parameters()) + list(self.gcn2_image.parameters()), "lr": 5e-5},
            {"params": list(self.gcn1_omics.parameters()) + list(self.gcn2_omics.parameters()), "lr": 5e-5},
            {"params": list(self.weight_net1.parameters()) + list(self.weight_net2.parameters()), "lr": 1e-4},
        ]
        return self._default_optimizer(extra)


# ============================================================================
# FlexMoE: Combination-Specific Learned Embeddings + MoE (NeurIPS 2024)
# ============================================================================
class FlexMoEModel(_BaselineWithSharedEncoder):
    """FlexMoE: Learned imputation bank indexed by missing combination + MoE routing.

    Maintains a bank of learned embeddings for each missing combination (7 codes × 3 modalities).
    Uses sparse MoE with modality-combination-aware expert routing.
    """

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM
        self.num_experts = 8
        self.top_k = 2

        # Learned missing embedding bank: [num_codes, num_modalities, D]
        self.missing_embeds = nn.Parameter(
            torch.randn(NUM_MISSING_CODES, 3, D) * 0.02
        )

        # MoE: experts are MLPs
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(D * 3, D * 2), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(D * 2, D * 3),
            )
            for _ in range(self.num_experts)
        ])

        # Gating network
        self.gate = nn.Linear(D * 3, self.num_experts)
        self.gate_noise = nn.Linear(D * 3, self.num_experts)

        self.survival_head = SurvivalHead(D * 3)
        self.gate_loss_weight = 0.01

    def _moe_forward(self, x, combination_ids):
        """Sparse MoE with combination-aware routing."""
        B = x.size(0)

        # Gate logits
        clean_logits = self.gate(x)  # [B, num_experts]
        if self.training:
            noise_std = F.softplus(self.gate_noise(x))
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_std
            logits = noisy_logits
        else:
            logits = clean_logits

        # Top-k selection
        top_logits, top_indices = logits.topk(self.top_k, dim=-1)
        top_gates = F.softmax(top_logits, dim=-1)  # [B, top_k]

        # Expert computation (sparse dispatch)
        output = torch.zeros_like(x)
        for k_idx in range(self.top_k):
            expert_indices = top_indices[:, k_idx]  # [B]
            gate_values = top_gates[:, k_idx]  # [B]

            for e_idx in range(self.num_experts):
                sample_mask = expert_indices == e_idx
                if sample_mask.sum() == 0:
                    continue
                expert_out = self.experts[e_idx](x[sample_mask])
                output[sample_mask] += gate_values[sample_mask].unsqueeze(-1) * expert_out

        # Load balancing loss (CV squared)
        gate_loss = torch.tensor(0.0, device=x.device)
        if self.training:
            gates_full = F.softmax(logits, dim=-1)
            importance = gates_full.sum(0)
            cv_sq = (importance.std() / (importance.mean() + 1e-8)) ** 2
            gate_loss = cv_sq

        return output, gate_loss

    def forward_and_loss(self, batch):
        text_raw = self._process_text(batch)
        omics_raw = self._process_omics(batch)
        image_proj = self._process_image(batch)

        text_proj = self.text_projector(text_raw)
        omics_proj = self.omics_projector(omics_raw)

        target_dtype = text_proj.dtype
        image_proj = image_proj.to(dtype=target_dtype)
        omics_proj = omics_proj.to(dtype=target_dtype)

        B = text_proj.size(0)

        if "missing_type" in batch:
            missing_type = batch["missing_type"].to(self.device)
        else:
            missing_type = torch.zeros(B, dtype=torch.long, device=self.device)

        # Build masks and impute missing from learned bank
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

        # For each modality: keep present features, replace missing with learned embeddings
        # missing_embeds: [num_codes, 3, D] — index by missing_type code
        text_imputed = self.missing_embeds[missing_type.long(), 0].to(dtype=target_dtype)
        image_imputed = self.missing_embeds[missing_type.long(), 1].to(dtype=target_dtype)
        omics_imputed = self.missing_embeds[missing_type.long(), 2].to(dtype=target_dtype)

        text_proj = text_proj * text_mask + text_imputed * (1.0 - text_mask)
        image_proj = image_proj * image_mask + image_imputed * (1.0 - image_mask)
        omics_proj = omics_proj * omics_mask + omics_imputed * (1.0 - omics_mask)

        # Concatenate and route through MoE
        concat_feat = torch.cat([text_proj, image_proj, omics_proj], dim=-1)  # [B, 3*D]
        moe_output, gate_loss = self._moe_forward(concat_feat, missing_type)

        log_hazard = self.survival_head(moe_output)

        survival_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        if "time" in batch and "event" in batch:
            time = batch["time"].to(self.device)
            event = batch["event"].to(self.device)
            survival_loss = SurvivalLoss.cox_ph_loss(log_hazard, time, event)

        total_loss = survival_loss + self.gate_loss_weight * gate_loss

        return {
            "survival_loss": total_loss,
            "log_hazard": log_hazard,
            "survival_time": batch.get("time", torch.zeros(log_hazard.size(0), device=self.device)),
            "survival_event": batch.get("event", torch.zeros(log_hazard.size(0), device=self.device)),
        }

    def configure_optimizers(self):
        extra = [
            {"params": [self.missing_embeds], "lr": 1e-3},
            {"params": self.experts.parameters(), "lr": 5e-5},
            {"params": list(self.gate.parameters()) + list(self.gate_noise.parameters()), "lr": 1e-4},
        ]
        return self._default_optimizer(extra)


# ============================================================================
# FuseMoE: Sparse MoE Fusion (replaces Transformer fusion)
# ============================================================================
class FuseMoEModel(_BaselineWithSharedEncoder):
    """FuseMoE: Replace transformer fusion with sparse mixture-of-experts.

    Each expert is an MLP that processes concatenated modality features.
    Top-k gating selects experts per sample. Missing modalities are zeroed.
    """

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM
        self.num_experts = 16
        self.top_k = 4

        # Self-attention per modality (before fusion)
        self.text_self_attn = nn.TransformerEncoderLayer(
            d_model=D, nhead=8, dim_feedforward=1024,
            dropout=0.1, activation="gelu", batch_first=True,
        )
        self.image_self_attn = nn.TransformerEncoderLayer(
            d_model=D, nhead=8, dim_feedforward=1024,
            dropout=0.1, activation="gelu", batch_first=True,
        )
        self.omics_self_attn = nn.TransformerEncoderLayer(
            d_model=D, nhead=8, dim_feedforward=1024,
            dropout=0.1, activation="gelu", batch_first=True,
        )

        # MoE experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(D * 3, D * 2), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(D * 2, D * 3),
            )
            for _ in range(self.num_experts)
        ])
        self.gate = nn.Linear(D * 3, self.num_experts)
        self.gate_noise = nn.Linear(D * 3, self.num_experts)

        self.survival_head = SurvivalHead(D * 3)
        self.gate_loss_weight = 0.01

    def forward_and_loss(self, batch):
        text_raw = self._process_text(batch)
        omics_raw = self._process_omics(batch)
        image_proj = self._process_image(batch)

        text_proj = self.text_projector(text_raw)
        omics_proj = self.omics_projector(omics_raw)

        target_dtype = text_proj.dtype
        image_proj = image_proj.to(dtype=target_dtype)
        omics_proj = omics_proj.to(dtype=target_dtype)

        # Mask missing modalities (1=present, 0=missing)
        B = text_proj.size(0)
        if "missing_type" in batch:
            missing_type = batch["missing_type"].to(self.device)
        else:
            missing_type = torch.zeros(B, dtype=torch.long, device=self.device)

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

        text_proj = text_proj * text_mask
        image_proj = image_proj * image_mask
        omics_proj = omics_proj * omics_mask

        # Per-modality self-attention
        text_proj = self.text_self_attn(text_proj.unsqueeze(1)).squeeze(1)
        image_proj = self.image_self_attn(image_proj.unsqueeze(1)).squeeze(1)
        omics_proj = self.omics_self_attn(omics_proj.unsqueeze(1)).squeeze(1)

        # Concatenate for MoE fusion
        concat_feat = torch.cat([text_proj, image_proj, omics_proj], dim=-1)

        # MoE routing
        clean_logits = self.gate(concat_feat)
        if self.training:
            noise_std = F.softplus(self.gate_noise(concat_feat))
            logits = clean_logits + torch.randn_like(clean_logits) * noise_std
        else:
            logits = clean_logits

        top_logits, top_indices = logits.topk(self.top_k, dim=-1)
        top_gates = F.softmax(top_logits, dim=-1)

        output = torch.zeros_like(concat_feat)
        for k_idx in range(self.top_k):
            expert_indices = top_indices[:, k_idx]
            gate_values = top_gates[:, k_idx]
            for e_idx in range(self.num_experts):
                mask = expert_indices == e_idx
                if mask.sum() == 0:
                    continue
                output[mask] += gate_values[mask].unsqueeze(-1) * self.experts[e_idx](concat_feat[mask])

        log_hazard = self.survival_head(output)

        survival_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        if "time" in batch and "event" in batch:
            time = batch["time"].to(self.device)
            event = batch["event"].to(self.device)
            survival_loss = SurvivalLoss.cox_ph_loss(log_hazard, time, event)

        # Load balancing loss
        gate_loss = torch.tensor(0.0, device=self.device)
        if self.training:
            gates_full = F.softmax(logits, dim=-1)
            importance = gates_full.sum(0)
            cv_sq = (importance.std() / (importance.mean() + 1e-8)) ** 2
            gate_loss = cv_sq

        total_loss = survival_loss + self.gate_loss_weight * gate_loss

        return {
            "survival_loss": total_loss,
            "log_hazard": log_hazard,
            "survival_time": batch.get("time", torch.zeros(log_hazard.size(0), device=self.device)),
            "survival_event": batch.get("event", torch.zeros(log_hazard.size(0), device=self.device)),
        }

    def configure_optimizers(self):
        extra = [
            {"params": self.text_self_attn.parameters(), "lr": 5e-5},
            {"params": self.image_self_attn.parameters(), "lr": 5e-5},
            {"params": self.omics_self_attn.parameters(), "lr": 5e-5},
            {"params": self.experts.parameters(), "lr": 5e-5},
            {"params": list(self.gate.parameters()) + list(self.gate_noise.parameters()), "lr": 1e-4},
        ]
        return self._default_optimizer(extra)


# ============================================================================
# AD Classification Base Class (shared by all published AD baselines)
# ============================================================================
# AD missing codes: 0=complete, 1=RNA missing, 2=ATAC missing
AD_MISSING_PATTERNS = {"rna": [1], "atac": [2]}
AD_NUM_MISSING_CODES = 3  # 0, 1, 2


class _PublishedADBaselineBase(pl.LightningModule):
    """Base class for published AD classification baselines.

    Uses 3 OmicsEncoders (RNA, ATAC, Composition) + CrossEntropyLoss.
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

        self.rna_encoder = OmicsEncoder(input_dim=self.RNA_INPUT_DIM, output_dim=768)
        self.atac_encoder = OmicsEncoder(input_dim=self.ATAC_INPUT_DIM, output_dim=768)
        self.comp_encoder = OmicsEncoder(input_dim=self.COMP_INPUT_DIM, output_dim=768)

        self.rna_projector = Projector(768, self.PROJ_DIM)
        self.atac_projector = Projector(768, self.PROJ_DIM)
        self.comp_projector = Projector(768, self.PROJ_DIM)

        self.criterion = nn.CrossEntropyLoss()

        # Tracking
        self.train_losses: List[float] = []
        self.val_logits: List[torch.Tensor] = []
        self.val_labels: List[torch.Tensor] = []
        self.val_losses: List[float] = []
        self.test_logits: List[torch.Tensor] = []
        self.test_labels: List[torch.Tensor] = []
        self.training_logs: List[Dict[str, Any]] = []

        self._load_pretrained_weights()

    def _load_pretrained_weights(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_prefix = self.config.get("ckpt_prefix", "ad")
        ckpt_dir = f"{self.path_prefix}/checkpoints/{self.config.get('ckpt_dir_name', 'stage1')}"
        for name, attr in [("rna", "rna_encoder"), ("atac", "atac_encoder"),
                           ("comp", "comp_encoder")]:
            path = os.path.join(ckpt_dir, f"{ckpt_prefix}_{name}_encoder.pt")
            if os.path.exists(path):
                getattr(self, attr).load_state_dict(
                    torch.load(path, map_location=device, weights_only=False))
        for name in ("rna", "atac", "comp"):
            path = os.path.join(ckpt_dir, f"{ckpt_prefix}_{name}_projector.pt")
            if os.path.exists(path):
                getattr(self, f"{name}_projector").load_state_dict(
                    torch.load(path, map_location=device, weights_only=False))

    def _process_rna(self, batch):
        if "rna" not in batch:
            return torch.zeros(batch["label"].size(0), 768, device=self.device)
        return self.rna_encoder(batch["rna"].to(self.device))

    def _process_atac(self, batch):
        if "atac" not in batch:
            return torch.zeros(batch["label"].size(0), 768, device=self.device)
        return self.atac_encoder(batch["atac"].to(self.device))

    def _process_comp(self, batch):
        if "composition" not in batch:
            return torch.zeros(batch["label"].size(0), 768, device=self.device)
        return self.comp_encoder(batch["composition"].to(self.device))

    def _get_missing_indices(self, modality, missing_type):
        patterns = AD_MISSING_PATTERNS.get(modality, [])
        indices = []
        for p in patterns:
            idx = torch.where(missing_type == p)[0]
            if len(idx) > 0:
                indices.append(idx)
        return torch.cat(indices) if indices else torch.tensor([], dtype=torch.long, device=self.device)

    def _default_optimizer(self, extra_params=None):
        param_groups = [
            {"params": self.rna_projector.parameters(), "lr": 1e-5},
            {"params": self.atac_projector.parameters(), "lr": 1e-5},
            {"params": self.comp_projector.parameters(), "lr": 1e-5},
        ]
        if hasattr(self, "classification_head"):
            param_groups.append({"params": self.classification_head.parameters(), "lr": 1e-4})
        if hasattr(self, "fusion"):
            param_groups.append({"params": self.fusion.transformer.parameters(), "lr": 5e-5})
        if extra_params:
            param_groups.extend(extra_params)
        optimizer = torch.optim.AdamW(
            param_groups, eps=1e-8, betas=(0.9, 0.98), weight_decay=0.01)
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-6)
        return [optimizer], [scheduler]

    # ---------- Lightning hooks ----------
    def training_step(self, batch, batch_idx):
        output = self.forward_and_loss(batch)
        loss = output["loss"]
        self.log("train/loss", loss, on_step=True, prog_bar=True)
        self.train_losses.append(loss.item())
        return loss

    def on_train_epoch_end(self):
        if self.train_losses:
            self.log("train/epoch_loss", float(np.mean(self.train_losses)),
                     on_epoch=True, prog_bar=True)
        self.train_losses = []

    def validation_step(self, batch, batch_idx):
        output = self.forward_and_loss(batch)
        self.val_logits.append(output["logits"].detach().cpu())
        self.val_labels.append(output["labels"].detach().cpu())
        self.val_losses.append(output["loss"].item())
        self.log("val/loss", output["loss"], on_step=True)
        return output["loss"]

    def on_validation_epoch_end(self):
        if not self.val_logits:
            return
        all_logits = torch.cat(self.val_logits, dim=0).numpy()
        all_labels = torch.cat(self.val_labels, dim=0).numpy()
        metrics = calculate_classification_metrics(all_logits, all_labels)
        for k, v in metrics.items():
            if v is not None:
                self.log(f"val/{k}", v, on_epoch=True, prog_bar=(k == "auc_macro"))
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
        for k, v in metrics.items():
            if v is not None:
                self.log(f"test/{k}", v, on_epoch=True)
        self.test_logits = []
        self.test_labels = []


# ============================================================================
# AD ShaSpec (Classification)
# ============================================================================
class ShaSpecADModel(_PublishedADBaselineBase):
    """ShaSpec adapted for AD classification with 3 OmicsEncoders."""

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM

        self.shared_layer = nn.Sequential(
            nn.Linear(D, D), nn.LayerNorm(D), nn.GELU())
        self.rna_specific = nn.Sequential(
            nn.Linear(D, D), nn.LayerNorm(D), nn.GELU())
        self.atac_specific = nn.Sequential(
            nn.Linear(D, D), nn.LayerNorm(D), nn.GELU())
        self.comp_specific = nn.Sequential(
            nn.Linear(D, D), nn.LayerNorm(D), nn.GELU())

        self.compos_conv = nn.Sequential(nn.Linear(D * 2, D), nn.GELU())
        self.domain_classifier = nn.Sequential(
            nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, 3))

        self.fusion = SurvivalFusion(D, num_modalities=3)
        self.classification_head = ClassificationHead(D * 3, num_classes=self.num_classes)
        self.alpha = 0.1
        self.beta = 0.02

    def _decompose(self, proj, specific_layer):
        shared = self.shared_layer(proj)
        specific = specific_layer(proj)
        return shared, specific

    def _compose(self, shared, specific):
        residual = self.compos_conv(torch.cat([shared, specific], dim=-1))
        return shared + residual

    def forward_and_loss(self, batch):
        rna_raw = self._process_rna(batch)
        atac_raw = self._process_atac(batch)
        comp_raw = self._process_comp(batch)

        rna_proj = self.rna_projector(rna_raw)
        atac_proj = self.atac_projector(atac_raw)
        comp_proj = self.comp_projector(comp_raw)

        rna_shared, rna_spec = self._decompose(rna_proj, self.rna_specific)
        atac_shared, atac_spec = self._decompose(atac_proj, self.atac_specific)
        comp_shared, comp_spec = self._decompose(comp_proj, self.comp_specific)

        missing_type = batch.get("missing_type", torch.zeros(rna_proj.size(0))).to(self.device)
        B = rna_proj.size(0)
        target_dtype = rna_proj.dtype

        rna_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        atac_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        for mod, pats in AD_MISSING_PATTERNS.items():
            for p in pats:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if mod == "rna":
                    rna_mask = rna_mask * (1.0 - is_p)
                elif mod == "atac":
                    atac_mask = atac_mask * (1.0 - is_p)

        avg_shared = (rna_shared + atac_shared + comp_shared) / 3.0
        rna_shared = rna_shared * rna_mask + avg_shared * (1.0 - rna_mask)
        atac_shared = atac_shared * atac_mask + avg_shared * (1.0 - atac_mask)
        rna_spec = rna_spec * rna_mask
        atac_spec = atac_spec * atac_mask

        rna_fused = self._compose(rna_shared, rna_spec)
        atac_fused = self._compose(atac_shared, atac_spec)
        comp_fused = self._compose(comp_shared, comp_spec)

        fused_features, _ = self.fusion(rna_fused, atac_fused, comp_fused)
        logits = self.classification_head(fused_features)
        labels = batch["label"].to(self.device)

        cls_loss = self.criterion(logits, labels)
        shared_loss = (F.l1_loss(rna_shared, atac_shared) +
                       F.l1_loss(atac_shared, comp_shared) +
                       F.l1_loss(comp_shared, rna_shared))
        spec_all = torch.cat([rna_spec, atac_spec, comp_spec], dim=0)
        domain_labels = torch.cat([
            torch.zeros(B, dtype=torch.long, device=self.device),
            torch.ones(B, dtype=torch.long, device=self.device),
            2 * torch.ones(B, dtype=torch.long, device=self.device)])
        domain_logits = self.domain_classifier(spec_all.detach())
        domain_loss = F.cross_entropy(domain_logits, domain_labels)

        total_loss = cls_loss + self.alpha * shared_loss + self.beta * domain_loss
        return {"loss": total_loss, "logits": logits, "labels": labels}

    def configure_optimizers(self):
        extra = [
            {"params": self.shared_layer.parameters(), "lr": 5e-5},
            {"params": self.rna_specific.parameters(), "lr": 5e-5},
            {"params": self.atac_specific.parameters(), "lr": 5e-5},
            {"params": self.comp_specific.parameters(), "lr": 5e-5},
            {"params": self.compos_conv.parameters(), "lr": 5e-5},
            {"params": self.domain_classifier.parameters(), "lr": 1e-4},
        ]
        return self._default_optimizer(extra)


# ============================================================================
# AD MAP (Classification)
# ============================================================================
class MAPADModel(_PublishedADBaselineBase):
    """MAP adapted for AD classification."""

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM
        self.prompt_length = 8

        self.prompts = nn.ParameterList([
            nn.Parameter(torch.randn(self.prompt_length, D) * 0.02)
            for _ in range(AD_NUM_MISSING_CODES)
        ])

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=D, nhead=8, dim_feedforward=1024,
                dropout=0.1, activation="gelu", batch_first=True),
            num_layers=4)
        self.attention_weights = nn.Sequential(
            nn.Linear(D, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 3))
        self.transformer.apply(_init_weights)
        self.classification_head = ClassificationHead(D * 3, num_classes=self.num_classes)

    def forward_and_loss(self, batch):
        rna_raw = self._process_rna(batch)
        atac_raw = self._process_atac(batch)
        comp_raw = self._process_comp(batch)

        rna_proj = self.rna_projector(rna_raw)
        atac_proj = self.atac_projector(atac_raw)
        comp_proj = self.comp_projector(comp_raw)

        target_dtype = rna_proj.dtype
        B = rna_proj.size(0)
        missing_type = batch.get("missing_type", torch.zeros(B)).to(self.device)

        rna_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        atac_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        for mod, pats in AD_MISSING_PATTERNS.items():
            for p in pats:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if mod == "rna":
                    rna_mask = rna_mask * (1.0 - is_p)
                elif mod == "atac":
                    atac_mask = atac_mask * (1.0 - is_p)

        rna_proj = rna_proj * rna_mask
        atac_proj = atac_proj * atac_mask

        prompt_tokens = []
        for i in range(B):
            code = int(missing_type[i].item())
            prompt_tokens.append(self.prompts[code].unsqueeze(0))
        prompt_tokens = torch.cat(prompt_tokens, dim=0).to(dtype=target_dtype)

        features = torch.cat([
            prompt_tokens,
            rna_proj.unsqueeze(1), atac_proj.unsqueeze(1), comp_proj.unsqueeze(1),
        ], dim=1)

        transformed = self.transformer(features)
        modality_feats = transformed[:, self.prompt_length:, :]

        pooled = modality_feats.mean(dim=1)
        attn = F.softmax(self.attention_weights(pooled), dim=1)
        weighted = modality_feats * attn.unsqueeze(-1)
        fused = weighted.view(B, -1)

        logits = self.classification_head(fused)
        labels = batch["label"].to(self.device)
        loss = self.criterion(logits, labels)

        return {"loss": loss, "logits": logits, "labels": labels}

    def configure_optimizers(self):
        extra = [
            {"params": self.prompts.parameters(), "lr": 1e-3},
            {"params": self.transformer.parameters(), "lr": 5e-5},
            {"params": self.attention_weights.parameters(), "lr": 5e-5},
        ]
        return self._default_optimizer(extra)


# ============================================================================
# AD M3Care (Classification)
# ============================================================================
class M3CareADModel(_PublishedADBaselineBase):
    """M3Care adapted for AD classification."""

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM

        self.simi_proj_rna = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D))
        self.simi_proj_atac = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D))
        self.simi_proj_comp = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D))

        self.eps_rna = nn.Parameter(torch.ones(1))
        self.eps_atac = nn.Parameter(torch.ones(1))
        self.eps_comp = nn.Parameter(torch.ones(1))
        self.threshold = nn.Parameter(torch.ones(1))

        self.gcn1_rna = nn.Linear(D, D)
        self.gcn2_rna = nn.Linear(D, D)
        self.gcn1_atac = nn.Linear(D, D)
        self.gcn2_atac = nn.Linear(D, D)
        self.gcn1_comp = nn.Linear(D, D)
        self.gcn2_comp = nn.Linear(D, D)

        self.weight_net1 = nn.Linear(D, 1)
        self.weight_net2 = nn.Linear(D, 1)

        self.fusion = SurvivalFusion(D, num_modalities=3)
        self.classification_head = ClassificationHead(D * 3, num_classes=self.num_classes)

    @staticmethod
    def _gaussian_kernel(x, kernel_mul=2.0, kernel_num=3):
        N = x.size(0)
        xx = (x * x).sum(dim=1, keepdim=True)
        dist = xx + xx.T - 2.0 * x @ x.T
        dist = dist.clamp(min=0)
        bandwidth = dist.sum() / max(N * N - N, 1)
        bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        kernel_val = sum(torch.exp(-dist / (bw + 1e-8)) for bw in bandwidth_list)
        return kernel_val / kernel_num

    def _gcn_forward(self, adj, x, gcn1, gcn2):
        h = F.relu(adj @ gcn1(x))
        h = F.relu(adj @ gcn2(h))
        return h

    def forward_and_loss(self, batch):
        rna_raw = self._process_rna(batch)
        atac_raw = self._process_atac(batch)
        comp_raw = self._process_comp(batch)

        rna_proj = self.rna_projector(rna_raw)
        atac_proj = self.atac_projector(atac_raw)
        comp_proj = self.comp_projector(comp_raw)

        target_dtype = rna_proj.dtype
        B = rna_proj.size(0)
        missing_type = batch.get("missing_type", torch.zeros(B)).to(self.device)

        rna_avail = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        atac_avail = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        comp_avail = torch.ones(B, 1, device=self.device, dtype=target_dtype)

        for mod, pats in AD_MISSING_PATTERNS.items():
            for p in pats:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if mod == "rna":
                    rna_avail = rna_avail * (1.0 - is_p)
                elif mod == "atac":
                    atac_avail = atac_avail * (1.0 - is_p)

        def _compute_simi(proj_feat, simi_proj, eps, avail_mask):
            proj_path = self._gaussian_kernel(simi_proj(proj_feat))
            raw_path = self._gaussian_kernel(proj_feat)
            blend = (1 - torch.sigmoid(eps)) * proj_path + torch.sigmoid(eps) * raw_path
            adj_mask = avail_mask @ avail_mask.T
            return blend * adj_mask

        sim_rna = _compute_simi(rna_proj, self.simi_proj_rna, self.eps_rna, rna_avail)
        sim_atac = _compute_simi(atac_proj, self.simi_proj_atac, self.eps_atac, atac_avail)
        sim_comp = _compute_simi(comp_proj, self.simi_proj_comp, self.eps_comp, comp_avail)

        sim_combined = (sim_rna + sim_atac + sim_comp) / 3.0
        sim_combined = F.relu(sim_combined - torch.sigmoid(self.threshold))

        rna_gcn = self._gcn_forward(sim_combined, rna_proj, self.gcn1_rna, self.gcn2_rna)
        atac_gcn = self._gcn_forward(sim_combined, atac_proj, self.gcn1_atac, self.gcn2_atac)
        comp_gcn = self._gcn_forward(sim_combined, comp_proj, self.gcn1_comp, self.gcn2_comp)

        def _blend_or_impute(original, gcn_feat, avail_mask):
            w1 = torch.sigmoid(self.weight_net1(gcn_feat))
            w2 = torch.sigmoid(self.weight_net2(original))
            w1 = w1 / (w1 + w2 + 1e-8)
            blended = w1 * gcn_feat + (1 - w1) * original
            result = original.clone()
            avail_flat = avail_mask.squeeze(-1).bool()
            result[avail_flat] = blended[avail_flat]
            result[~avail_flat] = gcn_feat[~avail_flat]
            return result

        rna_final = _blend_or_impute(rna_proj, rna_gcn, rna_avail)
        atac_final = _blend_or_impute(atac_proj, atac_gcn, atac_avail)
        comp_final = _blend_or_impute(comp_proj, comp_gcn, comp_avail)

        fused_features, _ = self.fusion(rna_final, atac_final, comp_final)
        logits = self.classification_head(fused_features)
        labels = batch["label"].to(self.device)
        loss = self.criterion(logits, labels)

        return {"loss": loss, "logits": logits, "labels": labels}

    def configure_optimizers(self):
        extra = [
            {"params": self.simi_proj_rna.parameters(), "lr": 5e-5},
            {"params": self.simi_proj_atac.parameters(), "lr": 5e-5},
            {"params": self.simi_proj_comp.parameters(), "lr": 5e-5},
            {"params": [self.eps_rna, self.eps_atac, self.eps_comp, self.threshold], "lr": 1e-3},
            {"params": list(self.gcn1_rna.parameters()) + list(self.gcn2_rna.parameters()), "lr": 5e-5},
            {"params": list(self.gcn1_atac.parameters()) + list(self.gcn2_atac.parameters()), "lr": 5e-5},
            {"params": list(self.gcn1_comp.parameters()) + list(self.gcn2_comp.parameters()), "lr": 5e-5},
            {"params": list(self.weight_net1.parameters()) + list(self.weight_net2.parameters()), "lr": 1e-4},
        ]
        return self._default_optimizer(extra)


# ============================================================================
# AD FlexMoE (Classification)
# ============================================================================
class FlexMoEADModel(_PublishedADBaselineBase):
    """FlexMoE adapted for AD classification."""

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM
        self.num_experts = 8
        self.top_k = 2

        self.missing_embeds = nn.Parameter(
            torch.randn(AD_NUM_MISSING_CODES, 3, D) * 0.02)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(D * 3, D * 2), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(D * 2, D * 3))
            for _ in range(self.num_experts)])

        self.gate = nn.Linear(D * 3, self.num_experts)
        self.gate_noise = nn.Linear(D * 3, self.num_experts)
        self.classification_head = ClassificationHead(D * 3, num_classes=self.num_classes)
        self.gate_loss_weight = 0.01

    def forward_and_loss(self, batch):
        rna_raw = self._process_rna(batch)
        atac_raw = self._process_atac(batch)
        comp_raw = self._process_comp(batch)

        rna_proj = self.rna_projector(rna_raw)
        atac_proj = self.atac_projector(atac_raw)
        comp_proj = self.comp_projector(comp_raw)

        target_dtype = rna_proj.dtype
        B = rna_proj.size(0)
        missing_type = batch.get("missing_type", torch.zeros(B)).to(self.device)

        rna_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        atac_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        for mod, pats in AD_MISSING_PATTERNS.items():
            for p in pats:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if mod == "rna":
                    rna_mask = rna_mask * (1.0 - is_p)
                elif mod == "atac":
                    atac_mask = atac_mask * (1.0 - is_p)

        rna_imputed = self.missing_embeds[missing_type.long(), 0].to(dtype=target_dtype)
        atac_imputed = self.missing_embeds[missing_type.long(), 1].to(dtype=target_dtype)
        comp_imputed = self.missing_embeds[missing_type.long(), 2].to(dtype=target_dtype)

        rna_proj = rna_proj * rna_mask + rna_imputed * (1.0 - rna_mask)
        atac_proj = atac_proj * atac_mask + atac_imputed * (1.0 - atac_mask)
        # Composition is always available, but add imputed for consistency
        comp_proj = comp_proj + comp_imputed * 0.0

        concat_feat = torch.cat([rna_proj, atac_proj, comp_proj], dim=-1)

        clean_logits = self.gate(concat_feat)
        if self.training:
            noise_std = F.softplus(self.gate_noise(concat_feat))
            logits = clean_logits + torch.randn_like(clean_logits) * noise_std
        else:
            logits = clean_logits

        top_logits, top_indices = logits.topk(self.top_k, dim=-1)
        top_gates = F.softmax(top_logits, dim=-1)

        output = torch.zeros_like(concat_feat)
        for k_idx in range(self.top_k):
            expert_indices = top_indices[:, k_idx]
            gate_values = top_gates[:, k_idx]
            for e_idx in range(self.num_experts):
                sample_mask = expert_indices == e_idx
                if sample_mask.sum() == 0:
                    continue
                output[sample_mask] += gate_values[sample_mask].unsqueeze(-1) * \
                    self.experts[e_idx](concat_feat[sample_mask])

        gate_loss = torch.tensor(0.0, device=self.device)
        if self.training:
            gates_full = F.softmax(logits, dim=-1)
            importance = gates_full.sum(0)
            cv_sq = (importance.std() / (importance.mean() + 1e-8)) ** 2
            gate_loss = cv_sq

        cls_logits = self.classification_head(output)
        labels = batch["label"].to(self.device)
        cls_loss = self.criterion(cls_logits, labels)
        total_loss = cls_loss + self.gate_loss_weight * gate_loss

        return {"loss": total_loss, "logits": cls_logits, "labels": labels}

    def configure_optimizers(self):
        extra = [
            {"params": [self.missing_embeds], "lr": 1e-3},
            {"params": self.experts.parameters(), "lr": 5e-5},
            {"params": list(self.gate.parameters()) + list(self.gate_noise.parameters()), "lr": 1e-4},
        ]
        return self._default_optimizer(extra)


# ============================================================================
# AD FuseMoE (Classification)
# ============================================================================
class FuseMoEADModel(_PublishedADBaselineBase):
    """FuseMoE adapted for AD classification."""

    def __init__(self, config):
        super().__init__(config)
        D = self.PROJ_DIM
        self.num_experts = 16
        self.top_k = 4

        self.rna_self_attn = nn.TransformerEncoderLayer(
            d_model=D, nhead=8, dim_feedforward=1024,
            dropout=0.1, activation="gelu", batch_first=True)
        self.atac_self_attn = nn.TransformerEncoderLayer(
            d_model=D, nhead=8, dim_feedforward=1024,
            dropout=0.1, activation="gelu", batch_first=True)
        self.comp_self_attn = nn.TransformerEncoderLayer(
            d_model=D, nhead=8, dim_feedforward=1024,
            dropout=0.1, activation="gelu", batch_first=True)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(D * 3, D * 2), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(D * 2, D * 3))
            for _ in range(self.num_experts)])
        self.gate = nn.Linear(D * 3, self.num_experts)
        self.gate_noise = nn.Linear(D * 3, self.num_experts)
        self.classification_head = ClassificationHead(D * 3, num_classes=self.num_classes)
        self.gate_loss_weight = 0.01

    def forward_and_loss(self, batch):
        rna_raw = self._process_rna(batch)
        atac_raw = self._process_atac(batch)
        comp_raw = self._process_comp(batch)

        rna_proj = self.rna_projector(rna_raw)
        atac_proj = self.atac_projector(atac_raw)
        comp_proj = self.comp_projector(comp_raw)

        target_dtype = rna_proj.dtype
        B = rna_proj.size(0)
        missing_type = batch.get("missing_type", torch.zeros(B)).to(self.device)

        rna_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        atac_mask = torch.ones(B, 1, device=self.device, dtype=target_dtype)
        for mod, pats in AD_MISSING_PATTERNS.items():
            for p in pats:
                is_p = (missing_type == p).unsqueeze(1).to(dtype=target_dtype)
                if mod == "rna":
                    rna_mask = rna_mask * (1.0 - is_p)
                elif mod == "atac":
                    atac_mask = atac_mask * (1.0 - is_p)

        rna_proj = rna_proj * rna_mask
        atac_proj = atac_proj * atac_mask

        rna_proj = self.rna_self_attn(rna_proj.unsqueeze(1)).squeeze(1)
        atac_proj = self.atac_self_attn(atac_proj.unsqueeze(1)).squeeze(1)
        comp_proj = self.comp_self_attn(comp_proj.unsqueeze(1)).squeeze(1)

        concat_feat = torch.cat([rna_proj, atac_proj, comp_proj], dim=-1)

        clean_logits = self.gate(concat_feat)
        if self.training:
            noise_std = F.softplus(self.gate_noise(concat_feat))
            logits = clean_logits + torch.randn_like(clean_logits) * noise_std
        else:
            logits = clean_logits

        top_logits, top_indices = logits.topk(self.top_k, dim=-1)
        top_gates = F.softmax(top_logits, dim=-1)

        output = torch.zeros_like(concat_feat)
        for k_idx in range(self.top_k):
            expert_indices = top_indices[:, k_idx]
            gate_values = top_gates[:, k_idx]
            for e_idx in range(self.num_experts):
                mask = expert_indices == e_idx
                if mask.sum() == 0:
                    continue
                output[mask] += gate_values[mask].unsqueeze(-1) * \
                    self.experts[e_idx](concat_feat[mask])

        gate_loss = torch.tensor(0.0, device=self.device)
        if self.training:
            gates_full = F.softmax(logits, dim=-1)
            importance = gates_full.sum(0)
            cv_sq = (importance.std() / (importance.mean() + 1e-8)) ** 2
            gate_loss = cv_sq

        cls_logits = self.classification_head(output)
        labels = batch["label"].to(self.device)
        cls_loss = self.criterion(cls_logits, labels)
        total_loss = cls_loss + self.gate_loss_weight * gate_loss

        return {"loss": total_loss, "logits": cls_logits, "labels": labels}

    def configure_optimizers(self):
        extra = [
            {"params": self.rna_self_attn.parameters(), "lr": 5e-5},
            {"params": self.atac_self_attn.parameters(), "lr": 5e-5},
            {"params": self.comp_self_attn.parameters(), "lr": 5e-5},
            {"params": self.experts.parameters(), "lr": 5e-5},
            {"params": list(self.gate.parameters()) + list(self.gate_noise.parameters()), "lr": 1e-4},
        ]
        return self._default_optimizer(extra)
