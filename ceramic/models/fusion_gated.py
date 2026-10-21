"""Gated cross-attention fusion.

Replaces standard TransformerEncoder fusion  with explicit
gated cross-modality attention. Each modality forms a query, attends to the other
two modalities through a learned gate.

Mechanism:
1. Stack 3 modality projections → [B, 3, D] tokens
2. For each modality (query), cross-attend to the other 2 (key/value)
3. Per-token gate: g = sigmoid(W_g · [self; attn_out]) → blend self and attn
4. Concat all 3 gated outputs → [B, 3*D]

Params: 3× (xattn=4D² + gate=D + out_proj=D²) ≈ 25M for D=2048.

Why gated vs vanilla cross-attn? Gate lets each modality protect its self-information
when other modalities are noisy or missing (mask via 0 input).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class GatedCrossAttentionFusion(nn.Module):
    """Each modality queries the other two; learned gate balances self vs cross-attn."""

    def __init__(self, proj_dim: int, num_modalities: int = 3, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.proj_dim = proj_dim
        self.num_modalities = num_modalities

        # One MHA per modality (queries that modality, KV = concat of others)
        self.cross_attns = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=proj_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                for _ in range(num_modalities)
            ]
        )
        # Gate per modality: sigmoid(W * [self, attn_out])
        self.gates = nn.ModuleList(
            [nn.Linear(proj_dim * 2, proj_dim) for _ in range(num_modalities)]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(proj_dim) for _ in range(num_modalities)]
        )
        self.dropout = nn.Dropout(dropout)
        self.apply(_init_weights)

    def forward(
        self,
        text_proj: torch.Tensor,
        image_proj: torch.Tensor,
        omics_proj: torch.Tensor,
    ):
        # [B, D] each → [B, 1, D] tokens
        modalities = [text_proj.unsqueeze(1), image_proj.unsqueeze(1), omics_proj.unsqueeze(1)]

        outputs = []
        for i in range(self.num_modalities):
            self_mod = modalities[i]  # [B, 1, D]
            others = torch.cat([modalities[j] for j in range(self.num_modalities) if j != i], dim=1)  # [B, 2, D]
            attn_out, _ = self.cross_attns[i](self_mod, others, others)  # [B, 1, D]
            attn_out = self.dropout(attn_out)
            # Gate
            gate_in = torch.cat([self_mod, attn_out], dim=-1)  # [B, 1, 2D]
            g = torch.sigmoid(self.gates[i](gate_in))  # [B, 1, D]
            fused = g * attn_out + (1 - g) * self_mod
            fused = self.norms[i](fused)
            outputs.append(fused.squeeze(1))  # [B, D]

        # Concat for survival head input (consistent with )
        fused = torch.cat(outputs, dim=-1)  # [B, 3D]
        attn_weights = None  # GatedFusion doesn't expose; return for API compat
        return fused, attn_weights
