"""Stella Sora Monolith UI detector library."""

from .constants import ImageCategory, ItemCategory
from .infer import (
    BBox,
    DetectionItemResult,
    DetectionResult,
    ImageInput,
    MonolithUIInfer,
)

__all__ = [
    "BBox",
    "DetectionItemResult",
    "DetectionResult",
    "ImageCategory",
    "ImageInput",
    "ItemCategory",
    "MonolithUIInfer",
]
