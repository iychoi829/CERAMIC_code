"""DeepSurv-style survival head with residual skip connections.

Standard SurvivalHead is 4-layer MLP with dropout=0.2. Issues:
- No skip connections → gradient flow can degrade
- LayerNorm but no BatchNorm (BN better when output stats matter)
- Dropout=0.2 high for fused 6144d input (already regularized by fusion)

DeepSurv (Katzman et al. 2018, BMC Bioinformatics) is the canonical survival MLP
with BN + dropout=0.1 + ReLU. We extend with residual blocks.
"""

import torch
import torch.nn as nn


class DeepSurvHead(nn.Module):
    """DeepSurv-style head with residual blocks + BN.

    Args:
        input_dim: input feature dim (e.g., 6144 for 3-modal × 2048 PROJ_DIM)
        hidden_dims: list of hidden layer dims (residual at each), default [512, 256, 128]
        dropout: dropout rate (default 0.1, lower than 's 0.2)
        out_dim: 1 for survival (log hazard) or num_classes for classification
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = None,
        dropout: float = 0.1,
        out_dim: int = 1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.blocks = nn.ModuleList()
        for i in range(len(hidden_dims) - 1):
            in_d = hidden_dims[i]
            out_d = hidden_dims[i + 1]
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "main": nn.Sequential(
                            nn.Linear(in_d, out_d),
                            nn.BatchNorm1d(out_d),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(out_d, out_d),
                            nn.BatchNorm1d(out_d),
                        ),
                        "skip": nn.Linear(in_d, out_d) if in_d != out_d else nn.Identity(),
                        "act": nn.GELU(),
                    }
                )
            )

        self.out = nn.Linear(hidden_dims[-1], out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            residual = block["skip"](h)
            h = block["main"](h)
            h = block["act"](h + residual)
        return self.out(h)


class DeepSurvClassifierHead(DeepSurvHead):
    def __init__(self, input_dim: int, num_classes: int = 3, **kwargs):
        super().__init__(input_dim=input_dim, out_dim=num_classes, **kwargs)
