"""Baseline models for missing modality comparison.

All baselines share the same encoders, projectors, and survival head as CERAMIC.
They differ only in how missing modalities are handled (imputation/fusion).

Simple baselines:
    - ZeroImputeModel: Replace missing modality with zero vectors
    - MeanImputeModel: Replace missing modality with training set mean
    - ModalityDropoutModel: Random modality dropout during training (no imputation)

Published baselines (integrated from open-source repos):
    - ShaSpecModel: ShaSpec (shared-specific feature separation)
    - MAPModel: MAP (missing-aware prompts)
    - M3CareModel: M3Care (GCN-based imputation from similar samples)
    - FlexMoEModel: FlexMoE (combination-specific learned embeddings + MoE)
    - FuseMoEModel: FuseMoE (sparse mixture-of-experts fusion)

AD classification baselines (3 OmicsEncoders, CrossEntropyLoss):
    - ZeroImputeADModel, MeanImputeADModel, ModalityDropoutADModel
    - ShaSpecADModel, MAPADModel, M3CareADModel, FlexMoEADModel, FuseMoEADModel
"""

from .simple_baselines import (
    ZeroImputeModel, MeanImputeModel, ModalityDropoutModel,
    ZeroImputeADModel, MeanImputeADModel, ModalityDropoutADModel,
)
from .published_baselines import (
    ShaSpecModel,
    MAPModel,
    M3CareModel,
    FlexMoEModel,
    FuseMoEModel,
    ShaSpecADModel,
    MAPADModel,
    M3CareADModel,
    FlexMoEADModel,
    FuseMoEADModel,
)

# Survival baselines (TCGA/MIMIC)
BASELINE_REGISTRY = {
    # Simple baselines
    "zero_impute": ZeroImputeModel,
    "mean_impute": MeanImputeModel,
    "modality_dropout": ModalityDropoutModel,
    # Published baselines
    "shaspec": ShaSpecModel,
    "map": MAPModel,
    "m3care": M3CareModel,
    "flexmoe": FlexMoEModel,
    "fusemoe": FuseMoEModel,
}

# AD classification baselines
AD_BASELINE_REGISTRY = {
    # Simple baselines
    "zero_impute": ZeroImputeADModel,
    "mean_impute": MeanImputeADModel,
    "modality_dropout": ModalityDropoutADModel,
    # Published baselines
    "shaspec": ShaSpecADModel,
    "map": MAPADModel,
    "m3care": M3CareADModel,
    "flexmoe": FlexMoEADModel,
    "fusemoe": FuseMoEADModel,
}


def get_baseline_model(name: str, config: dict):
    """Factory function to create a survival baseline model by name."""
    if name not in BASELINE_REGISTRY:
        available = ", ".join(sorted(BASELINE_REGISTRY.keys()))
        raise ValueError(f"Unknown baseline '{name}'. Available: {available}")
    return BASELINE_REGISTRY[name](config)


def get_ad_baseline_model(name: str, config: dict):
    """Factory function to create an AD classification baseline model by name."""
    if name not in AD_BASELINE_REGISTRY:
        available = ", ".join(sorted(AD_BASELINE_REGISTRY.keys()))
        raise ValueError(f"Unknown AD baseline '{name}'. Available: {available}")
    return AD_BASELINE_REGISTRY[name](config)
