from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiModalImputationModule(nn.Module):
    """Handles missing modality imputation using codebooks.

    This is a direct extraction from the v1 implementation to keep behavior identical.
    """

    def __init__(self):
        super().__init__()

    def weighted_imputation(
        self,
        missing_idx: torch.Tensor,
        available_modalities: Dict[str, torch.Tensor],
        codebook: torch.Tensor,
        temperature: float = 0.1,
    ) -> torch.Tensor:
        """
        Perform weighted imputation using available modalities.
        This function assumes all input features and the codebook are
        in the same projected space.

        Args:
            missing_idx: Indices of samples with the missing modality.
            available_modalities: Dict of available modality features, already projected.
            codebook: Target modality codebook [codebook_size, proj_dim].
            temperature: Temperature for softmax weighting.

        Returns:
            Imputed features [len(missing_idx), proj_dim].
        """
        if len(missing_idx) == 0 or not available_modalities:
            proj_dim = codebook.shape[1] if codebook is not None else 2048
            device = codebook.device if codebook is not None else "cpu"
            return torch.zeros(0, proj_dim, device=device)

        # Ensure codebook is on the correct device
        ref_feature = next(iter(available_modalities.values()))
        codebook = codebook.to(device=ref_feature.device, dtype=ref_feature.dtype)

        modality_weights = {}
        total_weight = 0.0

        # Compute similarity for each available modality
        for mod_name, mod_features in available_modalities.items():
            if mod_features.numel() == 0:
                continue

            # Skip zero vectors to avoid NaN from F.normalize(zero_vec)
            norms = mod_features.norm(dim=-1, keepdim=True)
            if (norms == 0).all():
                continue

            # Normalize features and codebook for cosine similarity.
            # Add eps to prevent NaN for any remaining zero vectors in the batch.
            features_norm = F.normalize(mod_features, dim=-1, eps=1e-8)
            codebook_norm = F.normalize(codebook, dim=-1, eps=1e-8)

            # [B, D] @ [D, N] -> [B, N]
            sim = torch.matmul(features_norm, codebook_norm.T)
            weights = F.softmax(sim / temperature, dim=-1)
            modality_weights[mod_name] = weights
            total_weight += 1.0

        if total_weight == 0:
            proj_dim = codebook.shape[1]
            return torch.zeros(len(missing_idx), proj_dim, device=codebook.device)

        proj_dim = codebook.shape[1]
        combined_imputation = torch.zeros(len(missing_idx), proj_dim, device=codebook.device)

        for _, weights in modality_weights.items():
            # [B, N] @ [N, D] -> [B, D]
            weighted_codebook = torch.matmul(weights, codebook)
            combined_imputation += weighted_codebook / total_weight

        return combined_imputation


