""" Stage 1 contrastive losses (InfoNCE / BYOL / MoCo).

Method-level upgrade over  MSE pairwise alignment. Activated via Sacred
config flag `stage1_loss` (defaults to legacy "mse" in all entry scripts).

Implementations:
- info_nce_pair: symmetric InfoNCE for a pair of modalities
- info_nce_3modal: three-way symmetric InfoNCE (sums over modality pairs)
- info_nce_with_hard_neg: InfoNCE with hard-negative re-weighting

Designed to be drop-in replacements for the MSE-based pairwise alignment block
in `train_stage1` / `train_stage1_mimic`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce_pair(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    temperature: float = 0.07,
    hard_neg_k: int = 0,
    hard_neg_weight: float = 2.0,
    chunk_size: int = 2048,
    max_n: int = 4096,
) -> torch.Tensor:
    """Symmetric InfoNCE between two modalities.

    If N > max_n, randomly subsample `max_n` paired rows from (z_a, z_b) for
    InfoNCE. This avoids the O(N²) memory blowup that breaks full-batch Stage 1
    on MIMIC (75K patients ⇒ 75K² sim matrix). For TCGA / AD where N < max_n,
    we use all rows.
    """
    N = z_a.size(0)
    if N > max_n:
        idx = torch.randperm(N, device=z_a.device)[:max_n]
        z_a = z_a[idx]
        z_b = z_b[idx]
        N = max_n
    z_a = F.normalize(z_a, dim=-1)
    z_b = F.normalize(z_b, dim=-1)

    N = z_a.size(0)
    device = z_a.device

    # Skip chunking if it would never trigger OOM (small N or large memory).
    use_chunking = N > chunk_size

    def _strip_loss(za_strip: torch.Tensor, zb_full: torch.Tensor,
                    offset: int) -> torch.Tensor:
        # za_strip: [c, D]; zb_full: [N, D]. Logits shape [c, N].
        logits = za_strip @ zb_full.T / temperature
        c = za_strip.size(0)
        targets_local = torch.arange(offset, offset + c, device=device)
        if hard_neg_k > 0 and N > hard_neg_k + 1:
            # Hard-negative re-weighting on this strip.
            diag_mask = torch.zeros_like(logits, dtype=torch.bool)
            diag_mask[torch.arange(c, device=device), targets_local] = True
            off_diag = logits.masked_fill(diag_mask, float("-inf"))
            _, topk_idx = off_diag.topk(hard_neg_k, dim=-1)
            weighted = logits.clone()
            row_idx = torch.arange(c, device=device).unsqueeze(-1).expand(-1, hard_neg_k)
            weighted[row_idx, topk_idx] = logits[row_idx, topk_idx] * hard_neg_weight
            return F.cross_entropy(weighted, targets_local)
        return F.cross_entropy(logits, targets_local)

    if use_chunking:
        # Average per-strip losses (weighted by chunk size to recover mean).
        total_loss_ab = torch.tensor(0.0, device=device)
        total_loss_ba = torch.tensor(0.0, device=device)
        for i in range(0, N, chunk_size):
            c = min(chunk_size, N - i)
            total_loss_ab = total_loss_ab + _strip_loss(z_a[i:i+c], z_b, i) * c
            total_loss_ba = total_loss_ba + _strip_loss(z_b[i:i+c], z_a, i) * c
        loss_ab = total_loss_ab / N
        loss_ba = total_loss_ba / N
    else:
        # Single-shot: same as before for small N (TCGA, AD).
        sim_ab = z_a @ z_b.T / temperature
        targets = torch.arange(N, device=device)
        if hard_neg_k > 0 and N > hard_neg_k + 1:
            loss_ab = _strip_loss(z_a, z_b, 0)
            loss_ba = _strip_loss(z_b, z_a, 0)
        else:
            loss_ab = F.cross_entropy(sim_ab, targets)
            loss_ba = F.cross_entropy(sim_ab.T, targets)

    return (loss_ab + loss_ba) / 2.0


def info_nce_3modal(
    text_proj: torch.Tensor,
    omics_proj: torch.Tensor,
    img_proj: torch.Tensor,
    image_mask: torch.Tensor | None = None,
    temperature: float = 0.07,
    hard_neg_k: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three-modality symmetric InfoNCE.

    Returns (l_text_omics, l_text_img, l_omics_img). Image pairs respect
    `image_mask` (skip patients without WSI / CXR).
    """
    device = text_proj.device

    l_text_omics = info_nce_pair(text_proj, omics_proj, temperature, hard_neg_k)

    l_text_img = torch.tensor(0.0, device=device)
    l_omics_img = torch.tensor(0.0, device=device)
    if image_mask is not None and image_mask.sum() > 1:
        t_m = text_proj[image_mask]
        o_m = omics_proj[image_mask]
        i_m = img_proj[image_mask]
        l_text_img = info_nce_pair(t_m, i_m, temperature, hard_neg_k)
        l_omics_img = info_nce_pair(o_m, i_m, temperature, hard_neg_k)

    return l_text_omics, l_text_img, l_omics_img


def byol_loss_pair(z_a: torch.Tensor, z_b_target: torch.Tensor) -> torch.Tensor:
    """BYOL-style asymmetric cosine loss with stop-gradient on the target.

    Caller is responsible for passing a detached target (e.g. EMA-updated branch).
    """
    z_a = F.normalize(z_a, dim=-1)
    z_b_target = F.normalize(z_b_target.detach(), dim=-1)
    return 2 - 2 * (z_a * z_b_target).sum(dim=-1).mean()
