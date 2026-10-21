"""Canonical option names for Stage 1 losses and Stage 2 imputation modules.

Older configuration files used development-era names; both spellings are accepted.
"""

STAGE1_LOSS_ALIASES = {
    "iter1_mse": "mse",
    "iter15_info_nce": "info_nce",
    "iter15_info_nce_hard_neg": "info_nce_hard_neg",
    "iter16_byol": "byol",
    "iter27_byol": "byol",
}

IMPUTATION_ALIASES = {
    "iter1_cosine_softmax": "cosine_softmax",
    "iter19a_cross_attn": "cross_attn",
    "iter19c_gated": "gated",
    "diag_none": "none",
    "iter35_entropy": "entropy",
    "iter35c_entropy_gated": "entropy_gated",
}


def canonical_stage1_loss(name: str) -> str:
    """mse | info_nce | info_nce_hard_neg | byol"""
    return STAGE1_LOSS_ALIASES.get(name, name)


def canonical_imputation(name: str) -> str:
    """cosine_softmax (training-free retrieval) | gated | cross_attn | none"""
    return IMPUTATION_ALIASES.get(name, name)
