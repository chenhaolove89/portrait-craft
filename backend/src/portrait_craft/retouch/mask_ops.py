"""Exact finite-support operations for the face masks, measured separately on Apple Silicon."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.ai_runtime.coreml import is_apple_silicon

# Expanding a 24 MP portrait to 1:1 produces a 9 MP face mask. The common
# fit and switch views were under 1 MP and did not improve consistently.
_LARGE_MASK_PIXELS = 4 * 1024 * 1024


def _use_local(pixels: int) -> bool:
    return pixels >= _LARGE_MASK_PIXELS and is_apple_silicon()


def _support(image: np.ndarray, margin: int) -> tuple[slice, slice] | None:
    if not _use_local(image.size) or min(image.shape) <= 1:
        return None
    binary = image if image.dtype == np.uint8 else (image != 0).view(np.uint8)
    x, y, w, h = cv2.boundingRect(binary)
    height, width = image.shape
    # Keep the same SIMD tail at the right edge as on the original image.
    x0 = max(0, (x - margin) // 64 * 64)
    x1 = width - max(0, (width - x - w - margin) // 64 * 64)
    y0, y1 = max(0, y - margin), min(height, y + h + margin)
    if (x1 - x0) * (y1 - y0) >= image.size * 0.85:
        return None
    return slice(y0, y1), slice(x0, x1)


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Call the same GaussianBlur over the nonzero footprint and a zero apron."""
    # OpenCV chooses a radius near 3 sigma for byte masks, 4 sigma for float.
    # One further zero pixel prevents REFLECT_101 from introducing an echo at the crop edge.
    box = _support(image, math.ceil(4 * sigma) + 2)
    if box is None:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    result = np.zeros_like(image)
    result[box] = cv2.GaussianBlur(image[box], (0, 0), sigma)
    return result


def dilate(image: np.ndarray, kernel: NDArray[np.uint8]) -> np.ndarray:
    """Dilation of a nonnegative mask by a centered, odd-sized kernel."""
    box = _support(image, max(kernel.shape) // 2 + 1)
    if box is None:
        return cv2.dilate(image, kernel)
    result = np.zeros_like(image)
    result[box] = cv2.dilate(image[box], kernel)
    return result


def touches_border(
    outside: NDArray[np.bool_], candidates: NDArray[np.bool_], radius: int,
) -> NDArray[np.bool_]:
    """Return candidates within the OpenCV ellipse of an outside pixel, no radius approximation."""
    size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    if radius < 12 or not _use_local(outside.size) or outside.size > 2**31 - 1:
        return candidates & (cv2.dilate(outside.view(np.uint8), kernel) != 0)
    hits = np.zeros_like(candidates)
    if not candidates.any() or not outside.any():
        return hits
    # Each half-row of a discrete OpenCV ellipse is no wider than the row above.
    # Its exact support is the union of the centered rectangles ending at each
    # change in width. A nonempty rectangle can be tested with four integer reads.
    half = np.count_nonzero(kernel[radius:], axis=1) // 2
    rects = [(dy, int(dx)) for dy, dx in enumerate(half) if dy == radius or dx != half[dy + 1]]
    rects.sort(key=lambda p: p[0] * p[1], reverse=True)
    h, w = outside.shape
    sums = cv2.integral(outside.astype(np.uint8), sdepth=cv2.CV_32S)

    def occupied(y, x, dy, dx):
        top, bottom = np.maximum(y - dy, 0), np.minimum(y + dy + 1, h)
        left, right = np.maximum(x - dx, 0), np.minimum(x + dx + 1, w)
        return (sums[bottom, right] - sums[bottom, left]) != (sums[top, right] - sums[top, left])

    # Bound the temporary index arrays even on a dark high-resolution portrait.
    stripe = max(1, 131072 // w)
    for start in range(0, h, stripe):
        y, x = np.nonzero(candidates[start:start + stripe])
        if not y.size:
            continue
        y += start
        possible = occupied(y, x, radius, radius)
        y, x = y[possible], x[possible]
        for dy, dx in rects:
            if not y.size:
                break
            touch = occupied(y, x, dy, dx)
            hits[y[touch], x[touch]] = True
            y, x = y[~touch], x[~touch]
    return hits
