"""Local MediaPipe semantic masks for clothing and exposed body skin."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.mediapipe_runtime import task_resources

BODY_SKIN_CLASS_INDEX = 2
CLOTHING_CLASS_INDEX = 4
SEMANTIC_CLASS_COUNT = 6
_MODEL_FILENAME = "selfie_multiclass_256x256.tflite"


@dataclass(frozen=True, slots=True)
class SemanticMatte:
    """Source-sized soft masks; accessories are deliberately not part of clothing."""

    clothing: NDArray[np.float32]
    person: NDArray[np.float32]
    clothing_coverage: float
    body_skin: NDArray[np.float32] | None = None


class ClothingSegmenter(Protocol):
    @property
    def available(self) -> bool: ...

    def matte(self, image: RGBImage, *, include_body_skin: bool = False) -> SemanticMatte: ...


def refine_semantic_matte(
    image: RGBImage,
    confidence_masks: NDArray[np.float32],
    category_mask: NDArray[np.uint8],
    *,
    output_size: tuple[int, int] | None = None,
    include_body_skin: bool = False,
) -> SemanticMatte:
    """Refine model probabilities without inventing clothing from body landmarks.

    MediaPipe's Python API numbers classes from zero: background, hair, body skin,
    face skin, clothes, accessories. Its printed model card uses one-based labels.
    """
    if confidence_masks.ndim != 3 or confidence_masks.shape[0] != SEMANTIC_CLASS_COUNT:
        raise ValueError("The semantic segmenter must return exactly six confidence masks.")
    if category_mask.shape != confidence_masks.shape[1:]:
        raise ValueError("Category and confidence masks must have the same dimensions.")
    if not np.all(np.isfinite(confidence_masks)):
        raise ValueError("The semantic segmenter returned non-finite confidence values.")

    height, width = image.shape[:2]
    size = (width, height)
    category = cv2.resize(category_mask, size, interpolation=cv2.INTER_NEAREST)
    clothing_confidence = cv2.resize(
        np.clip(confidence_masks[CLOTHING_CLASS_INDEX], 0, 1),
        size,
        interpolation=cv2.INTER_LINEAR,
    )
    # Keep low-confidence transitions out of the editable area, then feather just
    # the predicted boundary instead of bleeding a torso-shaped mask onto the background.
    clothing_confidence *= category == CLOTHING_CLASS_INDEX
    clothing_confidence = cv2.GaussianBlur(clothing_confidence, (0, 0), 0.7)
    clothing = np.clip((clothing_confidence - 0.42) / 0.43, 0.0, 1.0)
    person = cv2.resize(
        np.clip(1.0 - confidence_masks[0], 0.0, 1.0),
        size,
        interpolation=cv2.INTER_LINEAR,
    )
    guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    radius = max(2, round(min(height, width) / 256))
    clothing = cv2.ximgproc.guidedFilter(guide, clothing, radius, 0.001)
    person = cv2.ximgproc.guidedFilter(guide, person, radius + 1, 0.002)
    destination = output_size or (width, height)
    if destination != size:
        clothing = cv2.resize(clothing, destination, interpolation=cv2.INTER_LINEAR)
        person = cv2.resize(person, destination, interpolation=cv2.INTER_LINEAR)
    body_skin = None
    if include_body_skin:
        body_category = category == BODY_SKIN_CLASS_INDEX
        confidence = cv2.resize(
            np.clip(confidence_masks[BODY_SKIN_CLASS_INDEX], 0, 1),
            size,
            interpolation=cv2.INTER_LINEAR,
        )
        confidence = cv2.GaussianBlur(confidence * body_category, (0, 0), 0.75)
        body_skin = np.clip((confidence - 0.54) / 0.34, 0.0, 1.0)
        if destination != size:
            body_skin = cv2.resize(body_skin, destination, interpolation=cv2.INTER_LINEAR)
            body_category = cv2.resize(
                body_category.astype(np.uint8), destination, interpolation=cv2.INTER_NEAREST,
            ) != 0
        body_skin *= body_category
    clothing = np.ascontiguousarray(np.clip(clothing, 0, 1), dtype=np.float32)
    person = np.ascontiguousarray(np.clip(person, 0, 1), dtype=np.float32)
    return SemanticMatte(
        clothing=clothing,
        person=person,
        clothing_coverage=float(np.count_nonzero(clothing >= 0.35) / clothing.size),
        body_skin=body_skin,
    )


class MediaPipeClothingSegmenter:
    """Lazy, reusable selfie-multiclass segmenter with Unicode-safe model loading."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path or (
            Path(__file__).resolve().parent.parent / "models" / _MODEL_FILENAME
        )
        self._segmenter: vision.ImageSegmenter | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.model_path.is_file()

    def matte(self, image: RGBImage, *, include_body_skin: bool = False) -> SemanticMatte:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Clothing segmentation expects an RGB uint8 image.")
        if not self.available:
            raise FileNotFoundError(f"Clothing segmentation model not found: {self.model_path}")
        height, width = image.shape[:2]
        scale = min(1.0, 768 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        thumbnail = np.ascontiguousarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        with self._lock, task_resources():
            if self._segmenter is None:
                options = vision.ImageSegmenterOptions(
                    base_options=mp_tasks.BaseOptions(model_asset_buffer=self.model_path.read_bytes()),
                    running_mode=vision.RunningMode.IMAGE,
                    output_category_mask=True,
                    output_confidence_masks=True,
                )
                self._segmenter = vision.ImageSegmenter.create_from_options(options)
            result = self._segmenter.segment(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=thumbnail)
            )
            if not result.confidence_masks or len(result.confidence_masks) != SEMANTIC_CLASS_COUNT:
                raise RuntimeError("Clothing segmentation did not return all six semantic classes.")
            if result.category_mask is None:
                raise RuntimeError("Clothing segmentation did not return a category mask.")
            confidence = np.stack(
                [mask.numpy_view() for mask in result.confidence_masks]
            ).astype(np.float32)
            category = result.category_mask.numpy_view().astype(np.uint8)
        return refine_semantic_matte(
            thumbnail, confidence, category, output_size=(width, height),
            include_body_skin=include_body_skin,
        )

    def close(self) -> None:
        with self._lock:
            if self._segmenter is not None:
                self._segmenter.close()
                self._segmenter = None
