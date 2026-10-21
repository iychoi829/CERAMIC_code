"""SAINT-style omics encoder (Self-Attention and Intersample Attention).

SAINT (Somepalli et al., NeurIPS 2021) combines:
- Self-attention over features (like FT-Transformer)
- Intersample attention (rows attend to other rows in batch)

The intersample attention is the key differentiator from FT-Transformer.
For TCGA RPPA (216 features), intersample attention may help learn from
within-cohort patterns.

Implementation:
- Each feature -> token (linear per feature + bias)
- L blocks of: SelfAttn over features (per-row), then IntersampleAttn over rows (per-token)
- CLS token aggregates per-row representation -> output_dim

Params for 216 features, d_token=64, 4 blocks:
- Feature embed: 216 * 64 = 14k
- 4 blocks * (selfattn + intersample): ~150k
- Total: ~5M (similar to FT-Transformer)

Reference: https://arxiv.org/abs/2106.01342
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SAINTBlock(nn.Module):
    def __init__(self, d_token: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        # Self-attention over features (within a row)
        self.self_attn = nn.MultiheadAttention(d_token, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_token)
        # Intersample attention (across rows for the same token position)
        self.intersample_attn = nn.MultiheadAttention(d_token, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_token)
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_token * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token * 4, d_token),
        )
        self.ln3 = nn.LayerNorm(d_token)

    def forward(self, x: torch.Tensor, intersample_chunk: int = 256) -> torch.Tensor:
        # x: [B, N, d]
        # 1. Self-attention over features
        x = x + self.self_attn(self.ln1(x), self.ln1(x), self.ln1(x))[0]
        # 2. Intersample attention — chunked over batch to avoid OOM
        B, N, D = x.shape
        if B <= intersample_chunk:
            x_t = x.transpose(0, 1)  # [N, B, d]
            attn_out, _ = self.intersample_attn(self.ln2(x_t), self.ln2(x_t), self.ln2(x_t))
            x_t = x_t + attn_out
            x = x_t.transpose(0, 1)
        else:
            # Chunked: random shuffle into chunks of size <=intersample_chunk
            perm = torch.randperm(B, device=x.device)
            chunks = perm.split(intersample_chunk)
            out = x.clone()
            for chunk_idx in chunks:
                xc = x[chunk_idx]  # [b, N, d]
                xc_t = xc.transpose(0, 1)
                attn_out, _ = self.intersample_attn(self.ln2(xc_t), self.ln2(xc_t), self.ln2(xc_t))
                xc_t = xc_t + attn_out
                out[chunk_idx] = xc_t.transpose(0, 1)
            x = out
        # 3. FFN
        x = x + self.ffn(self.ln3(x))
        return x


class SAINTOmicsEncoder(nn.Module):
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

        # Per-feature embedding
        self.feature_embed = nn.Parameter(torch.randn(input_dim, d_token) * 0.02)
        self.feature_bias = nn.Parameter(torch.zeros(input_dim, d_token))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.blocks = nn.ModuleList(
            [SAINTBlock(d_token, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Sequential(
            nn.Linear(d_token, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        # Tokenize: [B, N] * [N, d] -> [B, N, d]
        tokens = x.unsqueeze(-1) * self.feature_embed.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)  # [B, N+1, d]
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        return self.head(tokens[:, 0, :])
