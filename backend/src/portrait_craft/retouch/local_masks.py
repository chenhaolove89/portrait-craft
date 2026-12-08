"""Source-space, non-destructive local brush, linear/radial gradient masks, invert, and tonal blending."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    LinearGradientMask,
    LocalAdjustment,
    LocalToneAdjustments,
    RadialGradientMask,
)
from portrait_craft.retouch.adjustments import _adjust_color
from portrait_craft.retouch.brush import paint_mask
from portrait_craft.retouch.face import RGBImage

_NEUTRAL_LOCAL = LocalToneAdjustments()


def layer_has_active_mask(layer: LocalAdjustment) -> bool:
    """Return True if this local adjustment layer contributes visible non-neutral masking."""
    if not layer.visible or layer.opacity <= 0 or layer.adjustments == _NEUTRAL_LOCAL:
        return False
    if layer.mask_type in ("linear_gradient", "radial_gradient"):
        return True
    return bool(layer.strokes) or layer.invert


def _linear_gradient_mask(
    grad: LinearGradientMask,
    size: tuple[int, int],
    target_size: tuple[int, int],
    origin: tuple[int, int],
) -> NDArray[np.float32]:
    width, height = size
    target_w, target_h = target_size
    ox, oy = origin
    sx = grad.start[0] * max(1, width - 1)
    sy = grad.start[1] * max(1, height - 1)
    ex = grad.end[0] * max(1, width - 1)
    ey = grad.end[1] * max(1, height - 1)
    vx = ex - sx
    vy = ey - sy
    len2 = vx * vx + vy * vy
    if len2 < 1e-6:
        return np.full((target_h, target_w), 0.5, dtype=np.float32)

    xs = (ox + np.arange(target_w, dtype=np.float32))[None, :]
    ys = (oy + np.arange(target_h, dtype=np.float32))[:, None]
    t = np.clip(((xs - sx) * vx + (ys - sy) * vy) / len2, 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)


def _radial_gradient_mask(
    rad: RadialGradientMask,
    size: tuple[int, int],
    target_size: tuple[int, int],
    origin: tuple[int, int],
) -> NDArray[np.float32]:
    width, height = size
    target_w, target_h = target_size
    ox, oy = origin
    cx = rad.center[0] * max(1, width - 1)
    cy = rad.center[1] * max(1, height - 1)
    rx = max(1.0, rad.radii[0] * max(1, width - 1))
    ry = max(1.0, rad.radii[1] * max(1, height - 1))
    theta = math.radians(-rad.angle)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    xs = (ox + np.arange(target_w, dtype=np.float32))[None, :] - cx
    ys = (oy + np.arange(target_h, dtype=np.float32))[:, None] - cy
    u = xs * cos_t - ys * sin_t
    v = xs * sin_t + ys * cos_t
    dist = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
    if rad.feather <= 1e-4:
        return (dist <= 1.0).astype(np.float32)
    inner = max(0.0, 1.0 - rad.feather)
    t = np.clip((dist - inner) / rad.feather, 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)


def rasterize_local_mask(
    layer: LocalAdjustment,
    size: tuple[int, int],
    *,
    crop_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> NDArray[np.float32]:
    """Rasterize source-space brush, linear/radial gradient, optional invert, and layer opacity."""
    width, height = size
    target_w, target_h = crop_size if crop_size is not None else size
    if width <= 0 or height <= 0 or target_w <= 0 or target_h <= 0:
        raise ValueError("Mask dimensions must be positive.")

    if layer.mask_type == "linear_gradient":
        grad = layer.linear_gradient or LinearGradientMask()
        mask = _linear_gradient_mask(grad, size, (target_w, target_h), origin)
        if layer.strokes:
            paint_mask(mask, layer.strokes, size, origin=origin)
    elif layer.mask_type == "radial_gradient":
        rad = layer.radial_gradient or RadialGradientMask()
        mask = _radial_gradient_mask(rad, size, (target_w, target_h), origin)
        if layer.strokes:
            paint_mask(mask, layer.strokes, size, origin=origin)
    else:
        mask = np.zeros((target_h, target_w), dtype=np.float32)
        if layer.strokes:
            paint_mask(mask, layer.strokes, size, origin=origin)

    if layer.invert:
        mask = 1.0 - mask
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
        if not layer_has_active_mask(layer):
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
            alpha = mask[top : top + 192, :, None]
            mixed = (
                adjusted[top : top + 192] * alpha
                + result[top : top + 192] * (1 - alpha)
            )
            blended[top : top + 192] = (
                mixed if rgb.dtype == np.float32 else np.rint(mixed).astype(np.uint8)
            )
        result = blended
    return result
