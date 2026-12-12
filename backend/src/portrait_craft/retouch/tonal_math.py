"""Color-space conversion and feathered tonal weights."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage

# Exact IEC 61966-2-1 sRGB <-> CIE Lab (D65) matrices matching OpenCV's D65 primaries
# without OpenCV COLOR_RGB2LAB's internal 512-entry (9-bit) LUT quantization.
_RGB_TO_XYZ_D65_NORM = np.array(
    [
        [0.412453 / 0.950456, 0.357580 / 0.950456, 0.180423 / 0.950456],
        [0.212671, 0.715160, 0.072169],
        [0.019334 / 1.088754, 0.119193 / 1.088754, 0.950227 / 1.088754],
    ],
    dtype=np.float32,
)
_XYZ_D65_NORM_TO_RGB = np.linalg.inv(_RGB_TO_XYZ_D65_NORM.astype(np.float64)).astype(np.float32)
_F_TO_LAB_MAT = np.array(
    [
        [0.0, 116.0, 0.0, -16.0],
        [500.0, -500.0, 0.0, 0.0],
        [0.0, 200.0, -200.0, 0.0],
    ],
    dtype=np.float32,
)
_LAB_TO_F_MAT = np.array(
    [
        [1.0 / 116.0, 1.0 / 500.0, 0.0, 16.0 / 116.0],
        [1.0 / 116.0, 0.0, 0.0, 16.0 / 116.0],
        [1.0 / 116.0, 0.0, -1.0 / 200.0, 16.0 / 116.0],
    ],
    dtype=np.float32,
)
_LAB_DELTA = np.float32(6.0 / 29.0)
_LAB_EPS = np.float32((6.0 / 29.0) ** 3)
_LAB_KAPPA_FWD = np.float32(1.0 / (3.0 * (6.0 / 29.0) ** 2))
_LAB_KAPPA_INV = np.float32(3.0 * (6.0 / 29.0) ** 2)
_LAB_OFFSET = np.float32(4.0 / 29.0)
_SRGB_TO_LIN_THRESH = np.float32(0.04045)
_LIN_TO_SRGB_THRESH = np.float32(0.04045 / 12.92)
_LAB_TILE_ROWS = 128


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
    return rgb_to_lab_float(image.astype(np.float32) * np.float32(1.0 / 255.0))


def lab_to_rgb(image: NDArray[np.float32]) -> RGBImage:
    out = lab_to_rgb_float(image)
    out *= np.float32(255.0)
    np.rint(out, out=out)
    return out.astype(np.uint8)


def rgb_to_lab_float(image: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert float32 sRGB [0, 1] to exact CIE Lab (D65) preserving full 16-bit precision."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return np.empty_like(image, dtype=np.float32)
    out = np.empty((h, w, 3), dtype=np.float32)
    for y0 in range(0, h, _LAB_TILE_ROWS):
        y1 = min(h, y0 + _LAB_TILE_ROWS)
        c = np.ascontiguousarray(image[y0:y1], dtype=np.float32)
        np.clip(c, np.float32(0.0), np.float32(1.0), out=c)
        lin = cv2.pow((c + np.float32(0.055)) * np.float32(1.0 / 1.055), 2.4)
        low = c <= _SRGB_TO_LIN_THRESH
        if np.any(low):
            lin[low] = c[low] * np.float32(1.0 / 12.92)
        xyz = cv2.transform(lin, _RGB_TO_XYZ_D65_NORM)
        np.maximum(xyz, np.float32(0.0), out=xyz)
        f = cv2.pow(xyz, 1.0 / 3.0)
        low_x = xyz <= _LAB_EPS
        if np.any(low_x):
            f[low_x] = xyz[low_x] * _LAB_KAPPA_FWD + _LAB_OFFSET
        out[y0:y1] = cv2.transform(f, _F_TO_LAB_MAT)
    return out


def lab_to_rgb_float(image: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert float32 CIE Lab (D65) to exact sRGB [0, 1] preserving full 16-bit precision."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return np.empty_like(image, dtype=np.float32)
    out = np.empty((h, w, 3), dtype=np.float32)
    for y0 in range(0, h, _LAB_TILE_ROWS):
        y1 = min(h, y0 + _LAB_TILE_ROWS)
        tile = np.ascontiguousarray(image[y0:y1], dtype=np.float32)
        f = cv2.transform(tile, _LAB_TO_F_MAT)
        xyz = f * f * f
        low_f = f <= _LAB_DELTA
        if np.any(low_f):
            xyz[low_f] = (f[low_f] - _LAB_OFFSET) * _LAB_KAPPA_INV
        lin = cv2.transform(xyz, _XYZ_D65_NORM_TO_RGB)
        np.clip(lin, np.float32(0.0), np.float32(1.0), out=lin)
        srgb = cv2.pow(lin, 1.0 / 2.4)
        srgb *= np.float32(1.055)
        srgb -= np.float32(0.055)
        low_l = lin <= _LIN_TO_SRGB_THRESH
        if np.any(low_l):
            srgb[low_l] = lin[low_l] * np.float32(12.92)
        np.clip(srgb, np.float32(0.0), np.float32(1.0), out=srgb)
        out[y0:y1] = srgb
    return out
