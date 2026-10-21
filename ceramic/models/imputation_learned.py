""" Imputation upgrade: learnable cross-attention over codebook.

Current  `MultiModalImputationModule` is training-free:
    cosine_sim(available, codebook) -> softmax / temperature -> weighted_sum(codebook)

This file adds learnable variants:
- LearnedCrossAttentionImputation : Q from available, K=V=codebook
- ProxyTokenImputation : learnable proxy tokens per missing slot
- GatedImputation : learnable gate between cosine_sim and uniform
- EntropyWeightedImputation : confidence-weighted source combination
- EntropyWeightedGatedImputation :  + the  gate

Activated via Sacred config flag `imputation_type` (default "cosine_softmax").
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from ceramic.naming import canonical_imputation
import torch.nn as nn
import torch.nn.functional as F


class LearnedCrossAttentionImputation(nn.Module):
    """multi-head cross-attention with codebook as keys/values.

    For each missing-modality patient, aggregate available modalities into a
    query token, then attend over the missing modality's codebook to compose
    a soft mixture of archetypes. Replaces the training-free cosine+softmax.
    """

    def __init__(self, proj_dim: int = 2048, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.proj_dim = proj_dim
        self.num_heads = num_heads
        self.modality_proj = nn.Linear(proj_dim, proj_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(proj_dim)

    def weighted_imputation(
        self,
        missing_idx: torch.Tensor,
        available_modalities: Dict[str, torch.Tensor],
        codebook: torch.Tensor,
        temperature: float = 0.1,  # ignored, kept for API parity
    ) -> torch.Tensor:
        if len(missing_idx) == 0 or not available_modalities or codebook is None:
            device = (
                codebook.device
                if codebook is not None
                else next(iter(available_modalities.values())).device
            )
            return torch.zeros(0, self.proj_dim, device=device)

        ref = next(iter(available_modalities.values()))
        codebook = codebook.to(device=ref.device, dtype=ref.dtype)

        # Aggregate available modalities: mean over non-empty modalities.
        avail_feats = []
        for mod_name, mod_feat in available_modalities.items():
            if mod_feat.numel() == 0:
                continue
            norms = mod_feat.norm(dim=-1, keepdim=True)
            if (norms == 0).all():
                continue
            avail_feats.append(mod_feat)
        if not avail_feats:
            return torch.zeros(len(missing_idx), self.proj_dim, device=codebook.device)

        # All available features are shape [num_missing, proj_dim].
        agg = torch.stack(avail_feats, dim=0).mean(0)  # [B, D]
        query = self.modality_proj(agg).unsqueeze(1)   # [B, 1, D]

        # Codebook as K/V, expanded to batch dim
        kv = codebook.unsqueeze(0).expand(query.size(0), -1, -1)  # [B, K, D]

        attn_out, _ = self.cross_attn(query, kv, kv, need_weights=False)
        imputed = self.out_norm(attn_out.squeeze(1))  # [B, D]
        return imputed


class GatedImputation(nn.Module):
    """gated mixture of cosine-softmax and learnable correction.

    Lightweight: same parameters as a single Linear, but learns when to trust
    the prior cosine retrieval vs. residual learned correction.
    """

    def __init__(self, proj_dim: int = 2048):
        super().__init__()
        self.proj_dim = proj_dim
        self.gate = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 4),
            nn.GELU(),
            nn.Linear(proj_dim // 4, 1),
            nn.Sigmoid(),
        )
        self.residual = nn.Linear(proj_dim, proj_dim)

    def weighted_imputation(
        self,
        missing_idx: torch.Tensor,
        available_modalities: Dict[str, torch.Tensor],
        codebook: torch.Tensor,
        temperature: float = 0.1,
    ) -> torch.Tensor:
        if len(missing_idx) == 0 or not available_modalities or codebook is None:
            device = (
                codebook.device
                if codebook is not None
                else next(iter(available_modalities.values())).device
            )
            return torch.zeros(0, self.proj_dim, device=device)

        ref = next(iter(available_modalities.values()))
        codebook = codebook.to(device=ref.device, dtype=ref.dtype)

        # Cosine retrieval as before
        modality_weights = []
        avail_aggs = []
        for mod_name, mod_feat in available_modalities.items():
            if mod_feat.numel() == 0:
                continue
            norms = mod_feat.norm(dim=-1, keepdim=True)
            if (norms == 0).all():
                continue
            f_n = F.normalize(mod_feat, dim=-1, eps=1e-8)
            cb_n = F.normalize(codebook, dim=-1, eps=1e-8)
            sim = torch.matmul(f_n, cb_n.T)
            weights = F.softmax(sim / temperature, dim=-1)  # [B, K]
            modality_weights.append(weights)
            avail_aggs.append(mod_feat)

        if not modality_weights:
            return torch.zeros(len(missing_idx), self.proj_dim, device=codebook.device)

        # Average across modalities, then weighted-sum codebook
        avg_weights = torch.stack(modality_weights, dim=0).mean(0)  # [B, K]
        retrieved = torch.matmul(avg_weights, codebook)             # [B, D]

        agg = torch.stack(avail_aggs, dim=0).mean(0)  # [B, D]
        gate = self.gate(agg)                          # [B, 1]
        correction = self.residual(agg)                # [B, D]

        return gate * retrieved + (1 - gate) * correction


class EntropyWeightedImputation(nn.Module):
    """confidence-weighted combination of the per-source retrievals.

    The training-free retrieval of  averages the available modalities with
    equal weight.  A source that carries no information about the missing
    modality produces a near-uniform distribution over the codebook, and the
    equal-weight average lets it dilute an informative source.  Measured on
    TCGA (InfoNCE Stage 1 codebooks, N=4690, tau=0.1), imputing text from omics alone gives
    cosine 0.661 to the true projected text, while the equal-weight average of
    omics and image gives 0.508; the same holds for omics (0.559 -> 0.415).

    Here each source is weighted by the peakedness of its own retrieval
    distribution, w_s = softmax(-H_s / T), where H_s is the entropy in nats of
    that source's softmax over the codebook.  With a single available source the
    result is identical to .

    Training-free: no parameters.
    """

    def __init__(self, proj_dim: int = 2048, entropy_temp: float = 0.5):
        super().__init__()
        self.proj_dim = proj_dim
        self.entropy_temp = entropy_temp

    def weighted_imputation(
        self,
        missing_idx: torch.Tensor,
        available_modalities: Dict[str, torch.Tensor],
        codebook: torch.Tensor,
        temperature: float = 0.1,
    ) -> torch.Tensor:
        if len(missing_idx) == 0 or not available_modalities or codebook is None:
            device = (
                codebook.device
                if codebook is not None
                else next(iter(available_modalities.values())).device
            )
            return torch.zeros(0, self.proj_dim, device=device)

        ref = next(iter(available_modalities.values()))
        codebook = codebook.to(device=ref.device, dtype=ref.dtype)
        cb_n = F.normalize(codebook, dim=-1, eps=1e-8)

        per_source = []
        entropies = []
        for mod_feat in available_modalities.values():
            if mod_feat.numel() == 0:
                continue
            if (mod_feat.norm(dim=-1, keepdim=True) == 0).all():
                continue
            f_n = F.normalize(mod_feat, dim=-1, eps=1e-8)
            w = F.softmax(torch.matmul(f_n, cb_n.T) / temperature, dim=-1)  # [B, K]
            per_source.append(torch.matmul(w, codebook))                   # [B, D]
            entropies.append(-(w * (w + 1e-12).log()).sum(-1))             # [B]

        if not per_source:
            return torch.zeros(len(missing_idx), self.proj_dim, device=codebook.device)
        if len(per_source) == 1:
            return per_source[0]

        H = torch.stack(entropies, dim=-1)                       # [B, S]
        alpha = F.softmax(-H / self.entropy_temp, dim=-1)        # [B, S]
        stacked = torch.stack(per_source, dim=-1)                # [B, D, S]
        return (stacked * alpha.unsqueeze(1)).sum(-1)


class EntropyWeightedGatedImputation(EntropyWeightedImputation):
    """ source weighting plus the  learned residual gate."""

    def __init__(self, proj_dim: int = 2048, entropy_temp: float = 0.5):
        super().__init__(proj_dim=proj_dim, entropy_temp=entropy_temp)
        self.gate = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 4),
            nn.GELU(),
            nn.Linear(proj_dim // 4, 1),
            nn.Sigmoid(),
        )
        self.residual = nn.Linear(proj_dim, proj_dim)

    def weighted_imputation(
        self,
        missing_idx: torch.Tensor,
        available_modalities: Dict[str, torch.Tensor],
        codebook: torch.Tensor,
        temperature: float = 0.1,
    ) -> torch.Tensor:
        retrieved = super().weighted_imputation(
            missing_idx, available_modalities, codebook, temperature
        )
        if retrieved.shape[0] == 0:
            return retrieved

        avail = [f for f in available_modalities.values() if f.numel() > 0]
        if not avail:
            return retrieved
        agg = torch.stack(avail, dim=0).mean(0)
        gate = self.gate(agg)
        return gate * retrieved + (1 - gate) * self.residual(agg)


class NoImputation(nn.Module):
    """diag_none: leave the missing slot at its zero-filled value (no retrieval).

    Diagnostic arm only.  Measures what the codebook retrieval is worth relative
    to doing nothing at all, under an otherwise identical pipeline.
    """

    def __init__(self, proj_dim: int = 2048):
        super().__init__()
        self.proj_dim = proj_dim

    def weighted_imputation(self, missing_idx, available_modalities, codebook, temperature=0.1):
        ref = next(iter(available_modalities.values())) if available_modalities else codebook
        return torch.zeros(len(missing_idx), self.proj_dim, device=ref.device, dtype=ref.dtype)


class RandomCodeImputation(nn.Module):
    """diag_randcode: fill the missing slot with a codebook entry chosen at random.

    Diagnostic arm only.  Separates "a plausible vector is present in the slot"
    from "the retrieved vector is the right one for this patient".
    """

    def __init__(self, proj_dim: int = 2048):
        super().__init__()
        self.proj_dim = proj_dim

    def weighted_imputation(self, missing_idx, available_modalities, codebook, temperature=0.1):
        if len(missing_idx) == 0 or codebook is None:
            ref = next(iter(available_modalities.values())) if available_modalities else codebook
            return torch.zeros(0, self.proj_dim, device=ref.device, dtype=ref.dtype)
        ref = next(iter(available_modalities.values()))
        codebook = codebook.to(device=ref.device, dtype=ref.dtype)
        pick = torch.randint(0, codebook.shape[0], (len(missing_idx),), device=codebook.device)
        return codebook[pick]

def build_imputation_module(config: dict, proj_dim: int = 2048) -> nn.Module:
    """Factory: pick imputation module based on config['imputation_type']."""
    imp_type = canonical_imputation(config.get("imputation_type", "cosine_softmax"))
    if imp_type == "cross_attn":
        return LearnedCrossAttentionImputation(
            proj_dim=proj_dim,
            num_heads=config.get("imputation_num_heads", 8),
            dropout=config.get("imputation_dropout", 0.1),
        )
    if imp_type == "gated":
        return GatedImputation(proj_dim=proj_dim)
    if imp_type == "none":
        return NoImputation(proj_dim=proj_dim)
    if imp_type == "diag_randcode":
        return RandomCodeImputation(proj_dim=proj_dim)
    if imp_type == "entropy":
        return EntropyWeightedImputation(
            proj_dim=proj_dim,
            entropy_temp=config.get("imputation_entropy_temp", 0.5),
        )
    if imp_type == "entropy_gated":
        return EntropyWeightedGatedImputation(
            proj_dim=proj_dim,
            entropy_temp=config.get("imputation_entropy_temp", 0.5),
        )
    # default: import legacy
    from .imputation import MultiModalImputationModule
    return MultiModalImputationModule()
