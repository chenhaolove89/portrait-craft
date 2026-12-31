"""Non-destructive manual Neutral-Gray Dodge & Burn compositing (Soft Light, ROI & PSD consistent)."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import DodgeBurnStroke
from portrait_craft.core.precision import FloatRGB
from portrait_craft.retouch.brush import Bounds, rasterize_pressure_path
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.tonal_math import smoothstep

FloatMask = NDArray[np.float32]

_STROKE_GAIN = 0.36
_MAX_OFFSET = 0.48


def _dodge_burn_bounds(
    stroke: DodgeBurnStroke,
    size: tuple[int, int],
    clip: Bounds | None = None,
) -> Bounds | None:
    width, height = size
    radius = max(0.75, stroke.radius * min(width, height))
    points = [(round(x * (width - 1)), round(y * (height - 1))) for x, y in stroke.points]
    padding = int(np.ceil(radius * (1.0 + stroke.feather) + 2.0))
    bounds = (0, 0, width, height) if clip is None else clip
    left = max(bounds[0], min(x for x, _ in points) - padding)
    top = max(bounds[1], min(y for _, y in points) - padding)
    right = min(bounds[2], max(x for x, _ in points) + padding + 1)
    bottom = min(bounds[3], max(y for _, y in points) + padding + 1)
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _rasterize_dodge_burn_region(
    stroke: DodgeBurnStroke,
    size: tuple[int, int],
    region: Bounds,
) -> tuple[Bounds, FloatMask] | None:
    """Rasterize full unclipped feather context then slice to region for bit-exact ROI parity."""
    width, height = size
    full_bounds = _dodge_burn_bounds(stroke, size, (0, 0, width, height))
    if full_bounds is None:
        return None
    ox0 = max(region[0], full_bounds[0])
    oy0 = max(region[1], full_bounds[1])
    ox1 = min(region[2], full_bounds[2])
    oy1 = min(region[3], full_bounds[3])
    if ox1 <= ox0 or oy1 <= oy0:
        return None

    left, top, right, bottom = full_bounds
    radius = max(0.75, stroke.radius * min(width, height))
    points = [(round(x * (width - 1)) - left, round(y * (height - 1)) - top) for x, y in stroke.points]
    canvas = rasterize_pressure_path(
        points,
        (bottom - top, right - left),
        radius,
        pressures=stroke.pressures,
    )
    if stroke.feather > 0.0:
        canvas = cv2.GaussianBlur(
            canvas,
            (0, 0),
            max(0.35, radius * stroke.feather * 0.5),
        )
    patch = canvas[oy0 - top : oy1 - top, ox0 - left : ox1 - left]
    return (ox0, oy0, ox1, oy1), np.clip(patch, 0.0, 1.0)


def _tonal_range_weight(luma: FloatMask, tonal_range: str) -> FloatMask:
    """Smooth tonal gate for shadows, midtones, or highlights using perceptual luma."""
    if tonal_range == "shadows":
        return smoothstep(1.0 - luma, 0.35, 0.88)
    if tonal_range == "highlights":
        return smoothstep(luma, 0.42, 0.90)
    # Midtones bell curve: full response across skin midtones, gentle rolloff at black/white
    return np.power(np.clip(1.0 - np.abs(luma - 0.5) * 2.0, 0.0, 1.0), 0.65).astype(np.float32)


def compute_manual_dodge_burn_offset(
    luma: FloatMask,
    strokes: list[DodgeBurnStroke],
    *,
    full_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> FloatMask:
    """Compute signed neutral-gray offset in [-0.48, +0.48] (0 = 50% neutral gray)."""
    h, w = luma.shape[:2]
    offset = np.zeros((h, w), dtype=np.float32)
    if not strokes:
        return offset
    canvas_size = full_size if full_size is not None else (w, h)
    ox, oy = origin
    region = (ox, oy, ox + w, oy + h)

    for stroke in strokes:
        raster = _rasterize_dodge_burn_region(stroke, canvas_size, region)
        if raster is None:
            continue
        (bx0, by0, bx1, by1), patch = raster
        sl_x = slice(bx0 - ox, bx1 - ox)
        sign = 1.0 if stroke.mode == "dodge" else -1.0
        # Compute the tonal gate only under the stroke. Caching all three
        # ranges at camera resolution was expensive even for a tiny brush.
        for y in range(by0, by1, 128):
            end = min(y + 128, by1)
            sl_y = slice(y - oy, end - oy)
            tonal = _tonal_range_weight(luma[sl_y, sl_x], stroke.range)
            brush = patch[y - by0:end - by0]
            offset[sl_y, sl_x] += sign * brush * stroke.flow * tonal * _STROKE_GAIN

    return np.clip(offset, -_MAX_OFFSET, _MAX_OFFSET, out=offset)


def apply_manual_dodge_burn(
    rgb: FloatRGB,
    strokes: list[DodgeBurnStroke],
    *,
    full_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> tuple[FloatRGB, FloatMask | None]:
    """Composite manual dodge & burn strokes onto float32 RGB via W3C Soft Light luma shift.

    Returns (adjusted_rgb, gray_offset) where gray_offset is centered at 0.0 (50% gray = 0.5).
    """
    if not strokes:
        return rgb, None
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    offset = compute_manual_dodge_burn_offset(
        luma,
        strokes,
        full_size=full_size,
        origin=origin,
    )
    if cv2.norm(offset, cv2.NORM_INF) <= np.float32(1e-5):
        return rgb, None

    # Use the same luma response for a crop and the master. Skip unpainted
    # rows and keep the RGB temporaries within the painted part of a strip.
    output = rgb.copy()
    for y in range(0, rgb.shape[0], 128):
        band = offset[y:y + 128]
        left, top, w, h = cv2.boundingRect((band != 0).view(np.uint8))
        if not w:
            continue
        box = np.s_[y + top:y + top + h, left:left + w]
        light = luma[box]
        dodge_curve = np.where(
            light <= 0.25,
            ((16.0 * light - 12.0) * light + 4.0) * light,
            np.sqrt(np.maximum(light, 0.0)),
        )
        signed = 2.0 * offset[box]
        response = np.where(signed >= 0.0, dodge_curve - light, light * (1.0 - light))
        tile = output[box]
        delta = np.clip(signed * response, -tile.min(axis=2), 1.0 - tile.max(axis=2))
        tile += delta[..., None]
        np.clip(tile, 0.0, 1.0, out=tile)
    return output, offset


def merge_manual_offset_into_psd_gray(
    existing_canvas: RGBImage | None,
    manual_offset: FloatMask,
) -> RGBImage:
    """Merge a manual dodge & burn offset into an existing 50%-gray PSD canvas or create one."""
    height, width = manual_offset.shape[:2]
    result = np.empty((height, width, 3), dtype=np.uint8)
    for y in range(0, height, 128):
        stroke = manual_offset[y:y + 128]
        if existing_canvas is not None and existing_canvas.shape[:2] == (height, width):
            merged = existing_canvas[y:y + 128, :, 0] / np.float32(255.0)
            merged += stroke
        else:
            merged = np.float32(0.5) + stroke
        np.clip(merged, 0.0, 1.0, out=merged)
        result[y:y + 128] = np.rint(merged * 255.0)[..., None]
    return result
