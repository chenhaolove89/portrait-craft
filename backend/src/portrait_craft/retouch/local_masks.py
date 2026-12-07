"""Source-space, non-destructive local brush masks and tonal blending."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    LocalAdjustment,
    LocalToneAdjustments,
)
from portrait_craft.retouch.adjustments import _adjust_color
from portrait_craft.retouch.face import RGBImage

_NEUTRAL_LOCAL = LocalToneAdjustments()


def rasterize_local_mask(
    layer: LocalAdjustment,
    size: tuple[int, int],
) -> NDArray[np.float32]:
    """Rasterize bounded source-space strokes into a floating-point opacity mask."""
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("Mask dimensions must be positive.")
    mask = np.zeros((height, width), dtype=np.float32)
    for stroke in layer.strokes:
        radius = max(0.75, stroke.size * min(width, height) * 0.5)
        points = [
            (round(x * (width - 1)), round(y * (height - 1)))
            for x, y in stroke.points
        ]
        padding = int(np.ceil(radius * (1 + stroke.feather) + 2))
        left = max(0, min(x for x, _ in points) - padding)
        top = max(0, min(y for _, y in points) - padding)
        right = min(width, max(x for x, _ in points) + padding + 1)
        bottom = min(height, max(y for _, y in points) + padding + 1)
        canvas = np.zeros((bottom - top, right - left), dtype=np.float32)
        local_points = [(x - left, y - top) for x, y in points]
        if len(local_points) == 1:
            cv2.circle(
                canvas, local_points[0], max(1, round(radius)), 1.0,
                thickness=-1, lineType=cv2.LINE_AA,
            )
        else:
            cv2.polylines(
                canvas, [np.asarray(local_points, dtype=np.int32)], False, 1.0,
                thickness=max(1, round(radius * 2)), lineType=cv2.LINE_AA,
            )
        if stroke.feather:
            sigma = max(0.35, radius * stroke.feather * 0.5)
            canvas = cv2.GaussianBlur(canvas, (0, 0), sigma)
        alpha = np.clip(canvas * stroke.flow, 0, 1)
        region = mask[top:bottom, left:right]
        if stroke.mode == "erase":
            region *= 1 - alpha
        else:
            region += (1 - region) * alpha
    return np.clip(mask * layer.opacity, 0, 1).astype(np.float32)


def apply_local_adjustments(
    rgb: RGBImage,
    layers: list[LocalAdjustment],
) -> RGBImage:
    """Composite local tonal effects in layer order without touching unmasked pixels."""
    result = rgb
    for layer in layers:
        if not layer.visible or not layer.strokes or layer.adjustments == _NEUTRAL_LOCAL:
            continue
        mask = rasterize_local_mask(layer, (rgb.shape[1], rgb.shape[0]))
        if not np.any(mask):
            continue
        settings = ColorAdjustments(**layer.adjustments.model_dump())
        adjusted = _adjust_color(result, settings)
        blended = np.empty_like(result)
        for top in range(0, rgb.shape[0], 192):
            alpha = mask[top:top + 192, :, None]
            mixed = (
                adjusted[top:top + 192] * alpha
                + result[top:top + 192] * (1 - alpha)
            )
            blended[top:top + 192] = (
                mixed if rgb.dtype == np.float32 else np.rint(mixed).astype(np.uint8)
            )
        result = blended
    return result
