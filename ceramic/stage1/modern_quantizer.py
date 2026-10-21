"""Modern drop-in replacement for NormEMAVectorQuantizer.

Wraps `lucidrains/vector-quantize-pytorch` `VectorQuantize` with the legacy
CERAMIC API so all existing Stage 1 scripts work unchanged:

    (quantized, indices, loss, info) = quantizer(z)
    codebook = quantizer.embed  # [K, D] tensor

Key improvements over the 2017-era EMA VQ:
  * `kmeans_init=True` seeds the codebook from the first forward pass.
  * `threshold_ema_dead_code=2` revives dead codes automatically (fixes our
    "alignment loss stuck at 5.6" problem, which is a textbook collapse
    symptom).
  * `use_cosine_sim=True` keeps the codebook on the unit sphere so the
    cross-codebook contrastive/diversity losses in Stage 1 still make sense.
  * `decay=0.8` is closer to SoundStream/Encodec defaults than 0.99.

Iter1: this is the minimum-diff change. Keeps classname, dim, interface
identical; Stage 2 codebook loaders still see a plain tensor.

"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vector_quantize_pytorch import VectorQuantize


class NormEMAVectorQuantizer(nn.Module):
    """Drop-in replacement. Same constructor signature, same forward output."""

    def __init__(
        self,
        n_embed: int,
        embedding_dim: int,
        beta: float = 1.0,
        decay: float = 0.8,
        eps: float = 1e-5,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        usage_penalty: float = 0.0,
        min_usage: float = 0.1,
        reinit_on_low_usage: bool = False,
    ):
        super().__init__()
        self.n_embed = n_embed
        self.embedding_dim = embedding_dim
        self.beta = beta

        self.vq = VectorQuantize(
            dim=embedding_dim,
            codebook_size=n_embed,
            decay=decay,
            commitment_weight=beta,
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
            threshold_ema_dead_code=2,
            use_cosine_sim=True,
            sync_codebook=False,
        )

        self.register_buffer("inited", torch.tensor(1))

    @property
    def embed(self) -> torch.Tensor:
        """Return codebook as a [K, D] tensor (view into VQ state)."""
        cb = self.vq.codebook
        if cb.dim() == 3:
            cb = cb.squeeze(0)
        return cb

    @property
    def cluster_size(self) -> torch.Tensor:
        cs = getattr(self.vq._codebook, "cluster_size", None)
        if cs is None:
            return torch.zeros(self.n_embed, device=self.embed.device)
        if cs.dim() == 2:
            cs = cs.squeeze(0)
        return cs

    def forward(
        self,
        z: torch.Tensor,
        epoch: Optional[int] = None,
        max_epochs: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Same signature as the original NormEMAVectorQuantizer.

        Input shapes supported: [B, D] or [B, N, D].
        Output: (quantized, indices, total_loss, info_dict).
        """
        input_shape = z.shape
        if z.dim() == 2:
            z = z.unsqueeze(1)
        elif z.dim() != 3:
            raise ValueError(f"Expected 2D or 3D input, got {input_shape}")

        quantized, indices, commit_loss = self.vq(z)

        cb = self.embed
        diversity_loss = self._diversity_loss(cb)

        with torch.no_grad():
            flat = z.reshape(-1, z.shape[-1])
            flat_idx = indices.reshape(-1)
            usage = flat_idx.unique().numel() / float(self.n_embed)

        if len(input_shape) == 2:
            quantized = quantized.squeeze(1)
            indices = indices.squeeze(1)

        total_loss = commit_loss + 0.01 * diversity_loss

        info = {
            "diversity_loss": float(diversity_loss.detach()),
            "codebook_usage": usage,
            "usage_penalty": 0.0,
            "beta": self.beta,
            "commit_loss": float(commit_loss.detach()),
        }
        return quantized, indices, total_loss, info

    @staticmethod
    def _diversity_loss(codebook: torch.Tensor) -> torch.Tensor:
        cb = F.normalize(codebook, dim=-1)
        sim = torch.matmul(cb, cb.T)
        mask = 1.0 - torch.eye(cb.size(0), device=cb.device)
        return (sim * mask).pow(2).mean()

    def get_codebook(self) -> torch.Tensor:
        return self.embed.data.clone()
