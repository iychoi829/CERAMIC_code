"""Finite Scalar Quantization (FSQ) codebook.

Drop-in replacement for NormEMAVectorQuantizer. FSQ has no codebook collapse,
no EMA updates needed, no separate codebook embedding table.

Each latent dim is independently quantized to one of L levels (e.g., L=[8,5,5,5]).
Effective codebook size = product(L). For matching K=256, use L=[4,4,4,4] or [8,8,4].

Reference: Mentzer et al. 2024, ICLR, "Finite Scalar Quantization: VQ-VAE Made Simple".

To match the API of NormEMAVectorQuantizer:
- forward(z): returns (loss, quantized_z, encoding_indices)
- codebook property: synthesizes [K, D] table by enumerating all codes

The challenge: FSQ outputs limited D (=len(levels)). We project to/from FSQ inner dim.
- input D=2048 (proj_dim) -> proj_in -> fsq_dim=4-8 -> FSQ quantize -> proj_out -> 2048
- The Stage 2 imputation code accesses codebooks as [K, 2048]. We need to expose this.
- Solution: store a learned "codebook expansion" projection that maps each FSQ code to 2048d.

This is more like RVQ wrapping than pure FSQ. For pure FSQ, the 2048d input itself
would need to be reduced to 4-8d which loses too much. We use FSQ as a bottleneck
quantizer instead.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FSQ(nn.Module):
    """Bare FSQ quantization (no projection)."""

    def __init__(self, levels: list):
        super().__init__()
        levels_t = torch.tensor(levels, dtype=torch.float32)
        self.register_buffer("levels", levels_t)
        # Each level set => discrete codebook size = product(levels)
        self.K = int(levels_t.prod().item())
        self.dim = len(levels)

    def round_ste(self, x: torch.Tensor) -> torch.Tensor:
        """Straight-through estimator: forward = round, backward = identity."""
        return x + (x.round() - x).detach()

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        """Bound z into [-half_l, half_l]."""
        half_l = (self.levels - 1) * 0.5
        # tanh squash then scale
        return torch.tanh(z) * half_l

    def quantize(self, z: torch.Tensor) -> torch.Tensor:
        """Quantize and shift to integer grid [0, L-1] per dim, then center."""
        bounded = self.bound(z)
        quantized = self.round_ste(bounded)
        # Shift so range is [0, L-1] then normalize to [-1, 1]
        half_l = (self.levels - 1) * 0.5
        return quantized / half_l  # [-1, 1]

    def codes_to_indices(self, codes: torch.Tensor) -> torch.Tensor:
        """[B, D] codes in [-1,1] -> [B] integer indices."""
        half_l = (self.levels - 1) * 0.5
        # Recover integer per dim
        ints = (codes * half_l + half_l).round().long()  # [B, D] in [0, L-1]
        # Mixed-radix encoding
        radix = torch.cat([self.levels.new_tensor([1]), self.levels[:-1]]).cumprod(0).long()
        return (ints * radix).sum(dim=-1)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """z: [B, dim]. Returns (quantized, indices)."""
        codes = self.quantize(z)
        indices = self.codes_to_indices(codes)
        return codes, indices


class FSQVectorQuantizer(nn.Module):
    """API-compatible wrapper around FSQ, exposing pseudo-codebook for Stage 2.

    Internal: project D=2048 -> fsq_dim (e.g., 8), FSQ quantize, project back -> 2048.
    """

    def __init__(
        self,
        num_embeddings: int = 256,
        embedding_dim: int = 2048,
        levels: list = None,
        **kwargs,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        # Pick levels so product matches num_embeddings
        if levels is None:
            # K=256 -> [4,4,4,4] (256), K=128 -> [8,4,4] (128), K=512 -> [8,8,8] (512), K=1024 -> [8,8,4,4] (1024)
            preset = {
                128: [8, 4, 4],
                256: [4, 4, 4, 4],
                512: [8, 8, 8],
                1024: [8, 8, 4, 4],
            }
            levels = preset.get(num_embeddings, [4, 4, 4, 4])
        self.fsq = FSQ(levels)
        # Effective K from FSQ may differ from requested num_embeddings
        self.num_embeddings = self.fsq.K
        self.fsq_dim = self.fsq.dim

        self.proj_in = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, self.fsq_dim),
        )
        self.proj_out = nn.Sequential(
            nn.Linear(self.fsq_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    @property
    def embed(self) -> torch.Tensor:
        """API compat with NormEMAVectorQuantizer.embed.

        Returns synthesized codebook; differentiable through proj_out.
        """
        K = self.num_embeddings
        levels = self.fsq.levels
        device = next(self.parameters()).device
        ranges = [torch.arange(int(L.item()), device=device) for L in levels]
        grids = torch.meshgrid(*ranges, indexing="ij")
        ints = torch.stack(grids, dim=-1).reshape(-1, self.fsq_dim).float()
        half_l = (levels - 1) * 0.5
        codes = (ints - half_l) / half_l
        full_codes = self.proj_out(codes)
        return F.normalize(full_codes, dim=-1)

    @torch.no_grad()
    def get_codebook(self) -> torch.Tensor:
        """Synthesize the full [K, D] codebook by enumerating all FSQ codes."""
        K = self.num_embeddings
        levels = self.fsq.levels  # [fsq_dim]
        device = next(self.parameters()).device
        # Generate all combinations
        ranges = [torch.arange(int(L.item()), device=device) for L in levels]
        grids = torch.meshgrid(*ranges, indexing="ij")
        ints = torch.stack(grids, dim=-1).reshape(-1, self.fsq_dim).float()  # [K, fsq_dim]
        half_l = (levels - 1) * 0.5
        codes = (ints - half_l) / half_l  # [-1, 1]
        # Project back to embedding_dim
        full_codes = self.proj_out(codes)  # [K, D]
        return F.normalize(full_codes, dim=-1)

    def forward(self, z: torch.Tensor):
        """z: [B, D] -> (quantized, indices, commit_loss, extra_dict).

        Matches the NormEMAVectorQuantizer 4-tuple signature used by Stage 1 trainer.
        """
        z_fsq = self.proj_in(z)
        codes_q, indices = self.fsq(z_fsq)
        q = self.proj_out(codes_q)
        commit_loss = F.mse_loss(z, q.detach()) + F.mse_loss(z.detach(), q)
        q = F.normalize(q, dim=-1)
        return q, indices, commit_loss, {}
