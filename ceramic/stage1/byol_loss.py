"""BYOL Stage 1 loss (no negatives).

Bootstrap Your Own Latent (Grill et al. 2020, NeurIPS).
- Online encoder + target encoder (EMA of online)
- Online encoder has additional predictor MLP
- Loss = negative cosine similarity between predictor(online(x)) and target(y)
- No negative samples needed → no batch-size sensitivity, no InfoNCE OOM

For three-modal CERAMIC: pairwise BYOL across (text, omics), (text, img), (omics, img).
- text predictor: predicts omics_target, img_target from text_online
- omics predictor: predicts text_target, img_target from omics_online
- img predictor: predicts text_target, omics_target from img_online

Each predictor is a 2-layer MLP. Target is EMA(online).

Reference: Grill et al. 2020 (NeurIPS) and Chen & He 2021 SimSiam (no EMA, simpler).
This implementation uses SimSiam form (no EMA, stop_grad on target side) for simplicity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def neg_cosine_sim(p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Negative cosine similarity, stop_grad on z."""
    z = z.detach()
    p = F.normalize(p, dim=-1)
    z = F.normalize(z, dim=-1)
    return -(p * z).sum(dim=-1).mean()


class BYOLPredictor(nn.Module):
    """Predictor head: 2-layer MLP with BN."""

    def __init__(self, dim: int = 2048, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def byol_3modal_loss(
    text_proj: torch.Tensor,
    omics_proj: torch.Tensor,
    img_proj: torch.Tensor,
    image_mask: torch.Tensor,
    predictor_t: nn.Module,
    predictor_o: nn.Module,
    predictor_i: nn.Module,
) -> torch.Tensor:
    """Symmetric BYOL loss across three modalities.

    Each modality projection feeds its predictor → predicts each other modality's projection.
    Target side is stop-grad. Sum of 6 pairwise terms (3 modalities × 2 targets).
    """
    # text predicts omics and img
    p_t_o = predictor_t(text_proj)
    p_t_i = predictor_t(text_proj)  # same predictor for both targets (simpler)
    # omics predicts text and img
    p_o_t = predictor_o(omics_proj)
    p_o_i = predictor_o(omics_proj)
    # img predicts text and omics (only where image is present)
    p_i_t = predictor_i(img_proj)
    p_i_o = predictor_i(img_proj)

    loss = (
        neg_cosine_sim(p_t_o, omics_proj)
        + neg_cosine_sim(p_o_t, text_proj)
        + neg_cosine_sim(p_o_i, img_proj * image_mask.unsqueeze(-1))
        + neg_cosine_sim(p_i_o, omics_proj * image_mask.unsqueeze(-1))
        + neg_cosine_sim(p_t_i, img_proj * image_mask.unsqueeze(-1))
        + neg_cosine_sim(p_i_t, text_proj * image_mask.unsqueeze(-1))
    ) / 6.0
    return loss
