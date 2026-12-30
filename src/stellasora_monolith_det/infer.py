"""ONNX Runtime inference wrapper for Stella Sora Monolith UI detection."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Final, Self

import numpy as np
import numpy.typing as npt
from onnxruntime import InferenceSession, SessionOptions
from PIL import Image

from ._models import resolve_model
from .constants import ImageCategory, ItemCategory

__all__ = [
    "BBox",
    "DetectionItemResult",
    "DetectionResult",
    "ImageInput",
    "MonolithUIInfer",
]

type Fp32NDArray = npt.NDArray[np.float32]
type Int64NDArray = npt.NDArray[np.int64]
type UInt8NDArray = npt.NDArray[np.uint8]
type ImageInput = Image.Image | UInt8NDArray
type BBox = tuple[float, float, float, float]
type Provider = str | tuple[str, dict[str, Any]]


@dataclass(frozen=True, slots=True)
class DetectionItemResult:
    """Single detected UI element in original image coordinates.

    Attributes:
        category: Predicted UI element category.
        confidence: Model confidence score in ``[0, 1]``.
        bbox: Bounding box as ``(x1, y1, x2, y2)`` pixel coordinates in the
            original image space.
    """

    category: ItemCategory
    confidence: float
    bbox: BBox

    @property
    def center(self) -> tuple[float, float]:
        """Return the ``(x, y)`` center point of ``bbox``."""
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2


_ITEM_TO_IMAGE_CATEGORY: Final[dict[ItemCategory, ImageCategory]] = {
    item_category: image_category
    for image_category in ImageCategory
    for item_category in image_category.value
}


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Detection output for a single image, including inferred scene category.

    Attributes:
        category: Inferred high-level UI scene category, or
            :attr:`ImageCategory.UNKNOWN` if no scene-specific items were detected.
        items: Detected UI elements meeting the confidence threshold.
    """

    category: ImageCategory
    items: list[DetectionItemResult]

    @classmethod
    def init(cls, items: list[DetectionItemResult]) -> Self:
        """Construct a result and infer ``category`` from detected items.

        Sums confidences of items belonging to each :class:`ImageCategory` and
        selects the highest-scoring category (breaking ties by maximum single-item
        confidence). Returns :attr:`ImageCategory.UNKNOWN` when no scene-specific
        items are present.

        Args:
            items: Detected UI items for the image.

        Returns:
            A :class:`DetectionResult` with the inferred scene category.
        """
        scores: dict[ImageCategory, float] = {}
        max_scores: dict[ImageCategory, float] = {}
        for item in items:
            image_category = _ITEM_TO_IMAGE_CATEGORY.get(item.category)
            if image_category is None:
                continue
            scores[image_category] = scores.get(image_category, 0.0) + item.confidence
            if item.confidence > max_scores.get(image_category, -1.0):
                max_scores[image_category] = item.confidence

        category = (
            max(scores, key=lambda cat: (scores[cat], max_scores[cat]))
            if scores
            else ImageCategory.UNKNOWN
        )
        return cls(category=category, items=items)


class MonolithUIInfer:
    """Run UI element detection on Stella Sora Monolith screenshots via ONNX Runtime."""

    INPUT_SIZE: ClassVar[tuple[int, int]] = (640, 640)
    _session: InferenceSession
    _threshold: float

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        threshold: float = 0.5,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        providers: Sequence[Provider] | None = None,
        sess_options: SessionOptions | None = None,
    ) -> None:
        """Initialize the ONNX Runtime inference session.

        Args:
            model_path: Optional path to a local ONNX model file. When omitted,
                the pinned model is resolved from Hugging Face Hub.
            threshold: Default confidence threshold in ``[0, 1]``.
            cache_dir: Optional cache directory used when downloading from the Hub.
            local_files_only: If ``True``, do not attempt network access when resolving
                the model from Hugging Face Hub.
            providers: Optional ONNX Runtime execution providers sequence. Defaults
                to ``["CPUExecutionProvider"]`` when ``None``.
            sess_options: Optional ``onnxruntime.SessionOptions`` instance passed to
                ``InferenceSession``.

        Raises:
            ValueError: If ``threshold`` is outside ``[0, 1]`` or ``providers``
                is empty.
            FileNotFoundError: If ``model_path`` is provided and does not exist.
        """
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

        resolved_providers: list[Provider] = (
            ["CPUExecutionProvider"] if providers is None else list(providers)
        )
        if not resolved_providers:
            raise ValueError("providers must not be empty")

        model = resolve_model(
            model_path, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self._session = InferenceSession(
            str(model),
            sess_options=sess_options,
            providers=resolved_providers,
        )
        self._threshold = threshold

    @property
    def threshold(self) -> float:
        """Default confidence threshold used when calling this detector."""
        return self._threshold

    @staticmethod
    def _preprocess(
        image: ImageInput,
    ) -> tuple[Fp32NDArray, Int64NDArray]:
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Expected RGB uint8 image with shape (H, W, 3)")
            image = Image.fromarray(image)
        elif not isinstance(image, Image.Image):
            raise TypeError(
                f"Expected PIL.Image.Image or numpy.ndarray, got {type(image).__name__}"
            )

        if image.mode != "RGB":
            image = image.convert("RGB")

        original_size = np.array([image.size], dtype=np.int64)

        image = image.resize(
            MonolithUIInfer.INPUT_SIZE,
            Image.Resampling.BILINEAR,
        )

        normalized = np.asarray(image, dtype=np.float32) / 255.0
        inp: Fp32NDArray = np.ascontiguousarray(
            normalized.transpose(2, 0, 1)[None, ...]
        )

        return inp, original_size

    @staticmethod
    def _postprocess(
        labels: npt.NDArray[Any],
        boxes: npt.NDArray[Any],
        scores: npt.NDArray[Any],
        threshold: float,
    ) -> DetectionResult:
        keep = scores[0] >= threshold

        return DetectionResult.init(
            [
                DetectionItemResult(
                    category=ItemCategory(int(label)),
                    confidence=float(score),
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                )
                for label, (x1, y1, x2, y2), score in zip(
                    labels[0][keep],
                    boxes[0][keep],
                    scores[0][keep],
                    strict=True,
                )
            ]
        )

    def __call__(
        self,
        image: ImageInput,
        *,
        threshold: float | None = None,
    ) -> DetectionResult:
        """Detect UI elements in a single image.

        Args:
            image: Input image as a ``PIL.Image.Image`` (converted to RGB if needed)
                or a ``numpy.ndarray`` of dtype ``uint8`` and shape ``(H, W, 3)`` in
                **RGB** channel order (not OpenCV BGR).
            threshold: Optional confidence threshold override in ``[0, 1]``. Defaults
                to :attr:`threshold` when ``None``.

        Returns:
            A :class:`DetectionResult` containing the inferred scene category and
            detected UI elements meeting or exceeding the confidence threshold.

        Raises:
            TypeError: If ``image`` is neither a ``PIL.Image.Image`` nor a
                ``numpy.ndarray``, or if the ONNX model returns unexpected output types.
            ValueError: If ``threshold`` is outside ``[0, 1]`` or a ``numpy.ndarray``
                input does not have dtype ``uint8`` and shape ``(H, W, 3)``.
        """
        threshold = threshold if threshold is not None else self._threshold
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        inp, original_size = self._preprocess(image)

        labels, boxes, scores = self._session.run(
            None, {"images": inp, "orig_target_sizes": original_size}
        )

        if not (
            isinstance(labels, np.ndarray)
            and isinstance(boxes, np.ndarray)
            and isinstance(scores, np.ndarray)
        ):
            raise TypeError("Expected ndarray outputs from ONNX model")

        return self._postprocess(labels, boxes, scores, threshold)
