"""Loss functions: SBCL, InfoNCE, RCL, and the combined MBCE objective."""

from mbce.losses.contrastive import (
    SpectralBandContrastiveLoss,
    InfoNCELoss,
    NTXentLoss,
    RelationContrastiveLoss,
    MBCELoss,
)

__all__ = [
    "SpectralBandContrastiveLoss",
    "InfoNCELoss",
    "NTXentLoss",
    "RelationContrastiveLoss",
    "MBCELoss",
]
