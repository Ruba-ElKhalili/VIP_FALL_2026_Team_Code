"""Models: shared ResNet-50 backbone and the MBCE fusion architecture."""

from mbce.models.backbone import ResNet50
from mbce.models.mbce import (
    MBCE,
    CrossAttentionFusion,
    SpatialProjectionHead,
    FEATURE_DIM,
    BOTTLENECK_DIM,
    PROJECTION_DIM,
)

__all__ = [
    "ResNet50",
    "MBCE",
    "CrossAttentionFusion",
    "SpatialProjectionHead",
    "FEATURE_DIM",
    "BOTTLENECK_DIM",
    "PROJECTION_DIM",
]
