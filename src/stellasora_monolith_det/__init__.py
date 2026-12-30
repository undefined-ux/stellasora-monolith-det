"""Stella Sora Monolith UI detector library."""

from .constants import Category
from .infer import BBox, DetectionResult, ImageInput, MonolithUIInfer

__all__ = ["BBox", "Category", "DetectionResult", "ImageInput", "MonolithUIInfer"]
