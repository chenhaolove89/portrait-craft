"""Color-space conversion and feathered tonal weights."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage


def smoothstep(values: NDArray[np.float32], lower: float, upper: float) -> NDArray[np.float32]:
    arr = np.asarray(values, dtype=np.float32)
    inv = np.float32(1.0 / (upper - lower))
    w = np.subtract(arr, np.float32(lower))
    w *= inv
    np.clip(w, np.float32(0.0), np.float32(1.0), out=w)
    poly = np.multiply(w, np.float32(-2.0))
    poly += np.float32(3.0)
    w *= w
    w *= poly
    return w


def rgb_to_lab(image: RGBImage) -> NDArray[np.float32]:
    return cv2.cvtColor(image.astype(np.float32) * np.float32(1.0 / 255.0), cv2.COLOR_RGB2LAB)


def lab_to_rgb(image: NDArray[np.float32]) -> RGBImage:
    out = cv2.cvtColor(image, cv2.COLOR_LAB2RGB)
    np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
    out *= np.float32(255.0)
    np.rint(out, out=out)
    return out.astype(np.uint8)


def rgb_to_lab_float(image: NDArray[np.float32]) -> NDArray[np.float32]:
    return cv2.cvtColor(image, cv2.COLOR_RGB2LAB)


def lab_to_rgb_float(image: NDArray[np.float32]) -> NDArray[np.float32]:
    out = cv2.cvtColor(image, cv2.COLOR_LAB2RGB)
    np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
    return out.astype(np.float32, copy=False)
