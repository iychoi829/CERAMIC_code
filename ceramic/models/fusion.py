from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

def _init_weights(module):
    """Weight initialization for transformer layers.

    Uses Xavier uniform for Linear layers (appropriate for GELU activation).
    The previous Kaiming-ReLU init was mismatched with the GELU activation
    used in the TransformerEncoderLayer.
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)


class CrossAttentionFusionV4(nn.Module):
    """Iter4: Cross-attention fusion with per-modality anchor + context.

    For each modality, treats it as anchor and other modalities as context.
    Applies cross-attention from anchor to context, refining the anchor.
    Outputs concatenated refined modalities [B, num_modalities * proj_dim]
    so downstream head is unchanged.
    """

    def __init__(self, proj_dim: int, num_modalities: int = 3, num_heads: int = 8, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.proj_dim = proj_dim
        self.num_modalities = num_modalities
        self.num_layers = num_layers

        # Shared cross-attention layers (used by all anchors) — weight tying
        self.cross_attn_layers = nn.ModuleList([
            nn.ModuleDict({
                "q_norm": nn.LayerNorm(proj_dim),
                "kv_norm": nn.LayerNorm(proj_dim),
                "attn": nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True),
                "ffn_norm": nn.LayerNorm(proj_dim),
                "ffn": nn.Sequential(
                    nn.Linear(proj_dim, proj_dim),  # smaller FFN (no 2x expansion)
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(proj_dim, proj_dim),
                    nn.Dropout(dropout),
                ),
            })
            for _ in range(num_layers)  # shared across modalities
        ])

        # Global gating to weight modalities at the end
        self.gate = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 4),
            nn.GELU(),
            nn.Linear(proj_dim // 4, 1),
        )

    def _cross_attend(self, layer, anchor, context):
        # anchor: [B, D], context: [B, N, D]
        q = layer["q_norm"](anchor).unsqueeze(1)  # [B, 1, D]
        kv = layer["kv_norm"](context)
        out, _ = layer["attn"](q, kv, kv, need_weights=False)
        anchor = anchor + out.squeeze(1)
        anchor = anchor + layer["ffn"](layer["ffn_norm"](anchor))
        return anchor

    def forward(
        self, text_proj: torch.Tensor, image_proj: torch.Tensor, omics_proj: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        modalities = [text_proj, image_proj, omics_proj]
        # For each anchor modality, attend over the other two using SHARED layers
        refined = []
        for i in range(self.num_modalities):
            anchor = modalities[i]
            context_list = [modalities[j] for j in range(self.num_modalities) if j != i]
            context = torch.stack(context_list, dim=1)  # [B, N_ctx, D]
            for layer in self.cross_attn_layers:
                anchor = self._cross_attend(layer, anchor, context)
            refined.append(anchor)

        stacked = torch.stack(refined, dim=1)  # [B, N, D]
        # Global gating
        gate_logits = self.gate(stacked).squeeze(-1)  # [B, N]
        attn = F.softmax(gate_logits, dim=-1)
        weighted = stacked * attn.unsqueeze(-1)
        fused = weighted.view(weighted.size(0), -1)  # [B, N*D]
        return fused, attn


class SurvivalFusion(nn.Module):
    """Transformer + attention based fusion, matching the v1 behavior."""

    def __init__(self, proj_dim: int, num_modalities: int = 3):
        super().__init__()
        self.proj_dim = proj_dim
        self.num_modalities = num_modalities

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=proj_dim,
                nhead=8,
                dim_feedforward=1024,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
            ),
            num_layers=4,
        )

        self.attention_weights = nn.Sequential(
            nn.Linear(proj_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, num_modalities),
        )

        self.transformer.apply(_init_weights)

    def forward(
        self, text_proj: torch.Tensor, image_proj: torch.Tensor, omics_proj: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse three modalities into a single feature vector.

        Returns:
            fused_features: [B, num_modalities * proj_dim]
            attention: [B, num_modalities]
        """
        features = torch.stack([text_proj, image_proj, omics_proj], dim=1)
        transformed = self.transformer(features)

        pooled = transformed.mean(dim=1)
        attn = F.softmax(self.attention_weights(pooled), dim=1)
        weighted = transformed * attn.unsqueeze(-1)

        fused = weighted.view(weighted.size(0), -1)
        return fused, attn


