"""Color-space conversion and feathered tonal weights."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage


def smoothstep(values: NDArray[np.float32], lower: float, upper: float) -> NDArray[np.float32]:
    weight = np.clip((values - lower) / (upper - lower), 0.0, 1.0)
    return weight * weight * (3.0 - 2.0 * weight)


def rgb_to_lab(image: RGBImage) -> NDArray[np.float32]:
    return cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def lab_to_rgb(image: NDArray[np.float32]) -> RGBImage:
    return np.rint(np.clip(lab_to_rgb_float(image), 0.0, 1.0) * 255).astype(np.uint8)


def rgb_to_lab_float(image: NDArray[np.float32]) -> NDArray[np.float32]:
    return cv2.cvtColor(image, cv2.COLOR_RGB2LAB)


def lab_to_rgb_float(image: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.clip(cv2.cvtColor(image, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)
