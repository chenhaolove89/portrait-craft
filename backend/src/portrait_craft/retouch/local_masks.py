"""Source-space, non-destructive composite local masks (brush, linear/radial, subject/background, range masks)."""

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
    RangeMaskSettings,
)
from portrait_craft.retouch.adjustments import _adjust_color
from portrait_craft.retouch.brush import paint_mask
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.tonal_math import rgb_to_lab, rgb_to_lab_float, smoothstep

_NEUTRAL_LOCAL = LocalToneAdjustments()


def layer_has_active_mask(layer: LocalAdjustment) -> bool:
    """Return True if this local adjustment layer contributes visible non-neutral masking."""
    if not layer.visible or layer.opacity <= 0 or layer.adjustments == _NEUTRAL_LOCAL:
        return False
    if layer.mask_type in ("linear_gradient", "radial_gradient", "subject", "background"):
        return True
    return bool(layer.strokes) or layer.invert


def local_layers_need_subject_matte(
    layers: list[LocalAdjustment],
    *,
    preview_layer_id: str | None = None,
) -> bool:
    """Return True if any active layer (or previewed layer) needs a subject/background matte."""
    for layer in layers:
        if layer.mask_type in ("subject", "background") and (
            layer_has_active_mask(layer) or (preview_layer_id is not None and layer.id == preview_layer_id)
        ):
            return True
    return False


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


def compute_range_mask_weight(
    rgb: RGBImage,
    range_mask: RangeMaskSettings,
) -> NDArray[np.float32] | None:
    """Compute a smooth [0, 1] luminance or CIE Lab color range limiter for a local mask."""
    if range_mask.mode == "none":
        return None

    floating = rgb.dtype == np.float32
    if range_mask.mode == "luminance":
        arr = rgb if floating else (rgb.astype(np.float32) / 255.0)
        luma = (
            (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]) * 100.0
        ).astype(np.float32)
        min_l = float(range_mask.min_luma)
        max_l = float(range_mask.max_luma)
        feather = max(2.5, float(range_mask.smoothness) * 0.62)
        if min_l <= 0.0:
            low_w = np.ones_like(luma, dtype=np.float32)
        else:
            low_w = smoothstep(luma, min_l - feather, min_l + feather)
        if max_l >= 100.0:
            high_w = np.ones_like(luma, dtype=np.float32)
        else:
            high_w = 1.0 - smoothstep(luma, max_l - feather, max_l + feather)
        return np.clip(low_w * high_w, 0.0, 1.0).astype(np.float32)

    # Color range mask in CIE Lab perceptual color-difference space.
    lab = rgb_to_lab_float(rgb) if floating else rgb_to_lab(rgb)
    target_pixel = np.array([[list(range_mask.target_rgb)]], dtype=np.float32)
    target_lab = rgb_to_lab_float(target_pixel)[0, 0]

    dl = lab[:, :, 0] - float(target_lab[0])
    da = lab[:, :, 1] - float(target_lab[1])
    db = lab[:, :, 2] - float(target_lab[2])
    # Slightly de-emphasize luminance delta so evenly shaded foliage or skin stays cohesive.
    delta_e = np.sqrt(0.32 * dl * dl + da * da + db * db).astype(np.float32)

    radius = 4.0 + float(range_mask.tolerance) * 0.68
    soft = max(2.0, radius * (0.14 + 0.86 * (float(range_mask.smoothness) / 100.0)))
    inner = max(0.0, radius - soft * 0.5)
    outer = radius + soft * 0.5
    return np.clip(1.0 - smoothstep(delta_e, inner, outer), 0.0, 1.0).astype(np.float32)


def rasterize_local_mask(
    layer: LocalAdjustment,
    size: tuple[int, int],
    *,
    crop_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    subject_matte: NDArray[np.float32] | None = None,
    source_rgb: RGBImage | None = None,
) -> NDArray[np.float32]:
    """Rasterize composite local mask: base shape/semantic matte + add/erase strokes + invert + range mask."""
    width, height = size
    target_w, target_h = crop_size if crop_size is not None else size
    if width <= 0 or height <= 0 or target_w <= 0 or target_h <= 0:
        raise ValueError("Mask dimensions must be positive.")

    if layer.mask_type == "linear_gradient":
        grad = layer.linear_gradient or LinearGradientMask()
        mask = _linear_gradient_mask(grad, size, (target_w, target_h), origin)
    elif layer.mask_type == "radial_gradient":
        rad = layer.radial_gradient or RadialGradientMask()
        mask = _radial_gradient_mask(rad, size, (target_w, target_h), origin)
    elif layer.mask_type == "subject":
        if subject_matte is not None and subject_matte.shape == (target_h, target_w):
            mask = np.clip(subject_matte, 0.0, 1.0).astype(np.float32).copy()
        else:
            mask = np.zeros((target_h, target_w), dtype=np.float32)
    elif layer.mask_type == "background":
        if subject_matte is not None and subject_matte.shape == (target_h, target_w):
            mask = np.clip(1.0 - subject_matte, 0.0, 1.0).astype(np.float32).copy()
        else:
            mask = np.ones((target_h, target_w), dtype=np.float32)
    else:
        mask = np.zeros((target_h, target_w), dtype=np.float32)

    # Every mask type supports boolean brush add/erase refinements in source space.
    if layer.strokes:
        paint_mask(mask, layer.strokes, size, origin=origin)

    if layer.invert:
        mask = 1.0 - mask

    if source_rgb is not None and layer.range_mask.mode != "none":
        range_weight = compute_range_mask_weight(source_rgb, layer.range_mask)
        if range_weight is not None and range_weight.shape == mask.shape:
            mask = mask * range_weight

    return np.clip(mask * layer.opacity, 0.0, 1.0).astype(np.float32)


def apply_local_adjustments(
    rgb: RGBImage,
    layers: list[LocalAdjustment],
    *,
    full_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    subject_matte: NDArray[np.float32] | None = None,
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
            subject_matte=subject_matte,
            source_rgb=result,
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
