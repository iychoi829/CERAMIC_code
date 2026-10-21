"""FT-Transformer omics encoder.

Replaces 2-layer MLP with token-per-feature self-attention.
- Each input feature → 1 token (small linear projection per feature group)
- N tokens go through Transformer encoder
- [CLS] token output → output_dim representation

Params for 216 omics input -> 768 output:
- 216 feature embeddings (size d_token=64) ~14k
- 4-layer Transformer (d_token=64, nhead=4) ~50k
- CLS pooling + output projection ~50k
Total: ~5M params (well under 10M, much lighter than TabPFN's 50M).

Reference: Gorishniy et al. 2021, NeurIPS, "Revisiting Deep Learning Models for Tabular Data".
"""

import torch
import torch.nn as nn


class FTTransformerOmicsEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 768,
        d_token: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_token = d_token

        self.feature_embed = nn.Parameter(torch.randn(input_dim, d_token) * 0.02)
        self.feature_bias = nn.Parameter(torch.zeros(input_dim, d_token))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Sequential(
            nn.Linear(d_token, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, input_dim] scalar features
        B = x.shape[0]
        # Tokenize: [B, N] * [N, d] -> [B, N, d]
        tokens = x.unsqueeze(-1) * self.feature_embed.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        # Prepend CLS
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)  # [B, N+1, d]
        # Transformer
        out = self.transformer(tokens)
        out = self.norm(out)
        # CLS pool
        cls_out = out[:, 0, :]
        return self.head(cls_out)
