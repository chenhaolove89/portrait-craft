"""Non-destructive manual Neutral-Gray Dodge & Burn compositing (Soft Light, ROI & PSD consistent)."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import DodgeBurnStroke
from portrait_craft.core.precision import FloatRGB
from portrait_craft.retouch.brush import Bounds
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
    canvas = np.zeros((bottom - top, right - left), dtype=np.float32)
    if len(points) == 1:
        cv2.circle(
            canvas,
            points[0],
            max(1, round(radius)),
            1.0,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
    else:
        cv2.polylines(
            canvas,
            [np.asarray(points, dtype=np.int32)],
            False,
            1.0,
            thickness=max(1, round(radius * 2.0)),
            lineType=cv2.LINE_AA,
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

    tonal_cache: dict[str, FloatMask] = {}
    for stroke in strokes:
        raster = _rasterize_dodge_burn_region(stroke, canvas_size, region)
        if raster is None:
            continue
        (bx0, by0, bx1, by1), patch = raster
        sl_y = slice(by0 - oy, by1 - oy)
        sl_x = slice(bx0 - ox, bx1 - ox)
        tonal = tonal_cache.get(stroke.range)
        if tonal is None:
            tonal = _tonal_range_weight(luma, stroke.range)
            tonal_cache[stroke.range] = tonal
        sign = 1.0 if stroke.mode == "dodge" else -1.0
        delta = sign * patch * stroke.flow * tonal[sl_y, sl_x] * _STROKE_GAIN
        offset[sl_y, sl_x] += delta

    return np.clip(offset, -_MAX_OFFSET, _MAX_OFFSET)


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
    if not np.any(np.abs(offset) > 1e-5):
        return rgb, None

    # W3C Compositing & Blending Soft Light applied to luma preserves natural hue & pore detail.
    dodge_curve = np.where(
        luma <= 0.25,
        ((16.0 * luma - 12.0) * luma + 4.0) * luma,
        np.sqrt(np.maximum(luma, 0.0)),
    )
    signed = 2.0 * offset
    response = np.where(signed >= 0.0, dodge_curve - luma, luma * (1.0 - luma))
    delta = signed * response
    delta = np.clip(delta, -rgb.min(axis=2), 1.0 - rgb.max(axis=2))
    return np.clip(rgb + delta[..., None], 0.0, 1.0).astype(np.float32), offset


def merge_manual_offset_into_psd_gray(
    existing_canvas: RGBImage | None,
    manual_offset: FloatMask,
) -> RGBImage:
    """Merge a manual dodge & burn offset into an existing 50%-gray PSD canvas or create one."""
    if existing_canvas is not None and existing_canvas.shape[:2] == manual_offset.shape[:2]:
        base = existing_canvas[:, :, 0].astype(np.float32) / 255.0
    else:
        base = np.full(manual_offset.shape[:2], 0.5, dtype=np.float32)
    merged = np.clip(base + manual_offset, 0.0, 1.0)
    gray_u8 = np.rint(merged * 255.0).astype(np.uint8)
    return np.repeat(gray_u8[:, :, None], 3, axis=2)
