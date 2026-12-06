"""MBCE: Multi-Band Contrastive Encoding for frequency-aware ultrasound
representation learning.

Public API re-exports the core building blocks so they can be imported directly
from the top-level package, e.g. ``from mbce import MBCE, MBCELoss``.
"""

from mbce.models.mbce import MBCE, CrossAttentionFusion, SpatialProjectionHead
from mbce.models.backbone import ResNet50
from mbce.losses.contrastive import (
    InfoNCELoss,
    MBCELoss,
    NTXentLoss,
    RelationContrastiveLoss,
    SpectralBandContrastiveLoss,
)
from mbce.data.datasets import (
    SSLUltrasoundDataset,
    PreprocessTransform,
    get_ssl_dataloader,
    get_supervised_dataloader,
)

__version__ = "1.0.0"

__all__ = [
    "MBCE",
    "CrossAttentionFusion",
    "SpatialProjectionHead",
    "ResNet50",
    "SpectralBandContrastiveLoss",
    "InfoNCELoss",
    "NTXentLoss",
    "RelationContrastiveLoss",
    "MBCELoss",
    "SSLUltrasoundDataset",
    "PreprocessTransform",
    "get_ssl_dataloader",
    "get_supervised_dataloader",
]
