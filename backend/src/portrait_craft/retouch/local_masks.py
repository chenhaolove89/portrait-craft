"""Source-space, non-destructive local brush masks and tonal blending."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    LocalAdjustment,
    LocalToneAdjustments,
)
from portrait_craft.retouch.adjustments import _adjust_color
from portrait_craft.retouch.brush import paint_mask
from portrait_craft.retouch.face import RGBImage

_NEUTRAL_LOCAL = LocalToneAdjustments()


def rasterize_local_mask(
    layer: LocalAdjustment,
    size: tuple[int, int],
    *,
    crop_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> NDArray[np.float32]:
    """Rasterize bounded source-space strokes into a floating-point opacity mask."""
    width, height = size
    target_w, target_h = crop_size if crop_size is not None else size
    if width <= 0 or height <= 0 or target_w <= 0 or target_h <= 0:
        raise ValueError("Mask dimensions must be positive.")
    mask = np.zeros((target_h, target_w), dtype=np.float32)
    paint_mask(mask, layer.strokes, size, origin=origin)
    return np.clip(mask * layer.opacity, 0, 1).astype(np.float32)


def apply_local_adjustments(
    rgb: RGBImage,
    layers: list[LocalAdjustment],
    *,
    full_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> RGBImage:
    """Composite local tonal effects in layer order without touching unmasked pixels."""
    result = rgb
    canvas_size = (rgb.shape[1], rgb.shape[0])
    source_size = full_size or canvas_size
    for layer in layers:
        if not layer.visible or not layer.strokes or layer.adjustments == _NEUTRAL_LOCAL:
            continue
        mask = rasterize_local_mask(
            layer,
            source_size,
            crop_size=canvas_size if full_size is not None else None,
            origin=origin,
        )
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
