"""Rasterize source-space strokes for local edits and repair tools."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import BrushPath, BrushStroke

FloatMask = NDArray[np.float32]
Bounds = tuple[int, int, int, int]


def rasterize_pressure_path(
    local_points: list[tuple[int, int]],
    shape: tuple[int, int],
    radius: float,
    pressures: list[float] | None = None,
) -> FloatMask:
    """Rasterize a local-coordinate stroke path with optional per-point tablet pressure.

    When `pressures` is omitted or constant 1.0, executes the exact fast cv2.polylines path
    for 100% backward compatibility. When stylus pressure varies along the stroke, interpolates
    spacing smoothly along segments and composites per-dab peak opacity so pen transitions feel
    continuous without dab stacking artifacts.
    """
    h, w = shape
    canvas = np.zeros((h, w), dtype=np.float32)
    if not local_points or h <= 0 or w <= 0:
        return canvas

    has_dynamic_pressure = (
        pressures is not None
        and len(pressures) == len(local_points)
        and min(pressures) < 0.999
    )
    if not has_dynamic_pressure:
        if len(local_points) == 1:
            cv2.circle(
                canvas,
                local_points[0],
                max(1, round(radius)),
                1.0,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
        else:
            cv2.polylines(
                canvas,
                [np.asarray(local_points, dtype=np.int32)],
                False,
                1.0,
                thickness=max(1, round(radius * 2)),
                lineType=cv2.LINE_AA,
            )
        return canvas

    assert pressures is not None
    r_eff = max(1.0, float(radius))
    r_int = int(math.ceil(r_eff))
    ky, kx = np.ogrid[-r_int : r_int + 1, -r_int : r_int + 1]
    dist = np.sqrt((kx * kx + ky * ky).astype(np.float32))
    # 1px anti-aliased disc stamp matching LINE_AA smoothness
    stamp = np.clip(r_eff + 0.5 - dist, 0.0, 1.0).astype(np.float32)

    def _stamp_dab(cx: float, cy: float, p_val: float) -> None:
        if p_val <= 1e-4:
            return
        ix = round(cx)
        iy = round(cy)
        x0, y0 = ix - r_int, iy - r_int
        x1, y1 = ix + r_int + 1, iy + r_int + 1
        ox0, oy0 = max(0, x0), max(0, y0)
        ox1, oy1 = min(w, x1), min(h, y1)
        if ox1 <= ox0 or oy1 <= oy0:
            return
        sub = stamp[oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0] * p_val
        dst = canvas[oy0:oy1, ox0:ox1]
        np.maximum(dst, sub, out=dst)

    if len(local_points) == 1:
        _stamp_dab(
            float(local_points[0][0]),
            float(local_points[0][1]),
            float(np.clip(pressures[0], 0.0, 1.0)),
        )
        return canvas

    step = max(1.0, r_eff * 0.24)
    for idx in range(len(local_points) - 1):
        x0, y0 = local_points[idx]
        x1, y1 = local_points[idx + 1]
        p0 = float(np.clip(pressures[idx], 0.0, 1.0))
        p1 = float(np.clip(pressures[idx + 1], 0.0, 1.0))
        seg_len = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(seg_len / step)))
        start_s = 0 if idx == 0 else 1
        for s in range(start_s, steps + 1):
            t = s / steps
            _stamp_dab(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, p0 + (p1 - p0) * t)
    return canvas


def stroke_bounds(
    stroke: BrushPath,
    size: tuple[int, int],
    bounds: Bounds | None = None,
) -> Bounds | None:
    """Compute pixel-aligned bounding box for a stroke within full or bounded canvas coordinates."""
    width, height = size
    radius = max(0.75, stroke.size * min(width, height) * 0.5)
    points = [(round(x * (width - 1)), round(y * (height - 1))) for x, y in stroke.points]
    padding = int(np.ceil(radius * (1 + stroke.feather) + 2))
    clip = (0, 0, width, height) if bounds is None else bounds
    left = max(clip[0], min(x for x, _ in points) - padding)
    top = max(clip[1], min(y for _, y in points) - padding)
    right = min(clip[2], max(x for x, _ in points) + padding + 1)
    bottom = min(clip[3], max(y for _, y in points) + padding + 1)
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def rasterize_brush(
    stroke: BrushPath, size: tuple[int, int], bounds: Bounds,
) -> tuple[Bounds, FloatMask] | None:
    width, height = size
    computed = stroke_bounds(stroke, size, bounds)
    if computed is None:
        return None
    radius = max(0.75, stroke.size * min(width, height) * 0.5)
    points = [(round(x * (width - 1)), round(y * (height - 1))) for x, y in stroke.points]
    left, top, right, bottom = computed

    local_points = [(x - left, y - top) for x, y in points]
    canvas = rasterize_pressure_path(
        local_points,
        (bottom - top, right - left),
        radius,
        pressures=stroke.pressures,
    )
    if stroke.feather:
        canvas = cv2.GaussianBlur(
            canvas, (0, 0), max(0.35, radius * stroke.feather * 0.5),
        )
    return (left, top, right, bottom), canvas


def rasterize_brush_region(
    stroke: BrushPath,
    size: tuple[int, int],
    region: Bounds,
) -> tuple[Bounds, FloatMask] | None:
    """Rasterize the full unclipped stroke for complete feather context, then slice to region."""
    full_canvas = (0, 0, size[0], size[1])
    full_bounds = stroke_bounds(stroke, size, full_canvas)
    if full_bounds is None:
        return None
    ox0 = max(region[0], full_bounds[0])
    oy0 = max(region[1], full_bounds[1])
    ox1 = min(region[2], full_bounds[2])
    oy1 = min(region[3], full_bounds[3])
    if ox1 <= ox0 or oy1 <= oy0:
        return None
    raster = rasterize_brush(stroke, size, full_bounds)
    if raster is None:
        return None
    (left, top, _, _), brush = raster
    if (ox0, oy0, ox1, oy1) == full_bounds:
        return full_bounds, brush
    patch = brush[oy0 - top:oy1 - top, ox0 - left:ox1 - left]
    return (ox0, oy0, ox1, oy1), patch


def paint_mask(
    mask: FloatMask, strokes: list[BrushStroke], size: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
) -> None:
    """Apply ordered paint and erase operations to a mask or a region of it."""
    x, y = origin
    region_bounds = (x, y, x + mask.shape[1], y + mask.shape[0])
    for stroke in strokes:
        raster = rasterize_brush_region(stroke, size, region_bounds)
        if raster is None:
            continue
        (ox0, oy0, ox1, oy1), patch = raster
        alpha = np.clip(patch * stroke.flow, 0, 1)
        region = mask[oy0 - y:oy1 - y, ox0 - x:ox1 - x]
        if stroke.mode == "erase":
            region *= 1 - alpha
        else:
            region += (1 - region) * alpha


def correct_mask(
    mask: NDArray[np.uint8], strokes: list[BrushStroke], size: tuple[int, int],
    origin: tuple[int, int],
) -> NDArray[np.uint8]:
    if not strokes:
        return mask
    alpha = mask.astype(np.float32) / 255.0
    paint_mask(alpha, strokes, size, origin)
    return np.rint(alpha * 255).astype(np.uint8)


def render_protect_mask(
    strokes: list[BrushStroke],
    size: tuple[int, int],
    region_shape: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
) -> FloatMask:
    """Render an AI-immunity protection mask in [0, 1] over the requested region."""
    mask = np.zeros(region_shape, dtype=np.float32)
    if not strokes:
        return mask
    paint_mask(mask, strokes, size, origin)
    return np.clip(mask, 0.0, 1.0, out=mask)


def exclude_protect_mask(
    mask: NDArray[np.uint8],
    strokes: list[BrushStroke],
    size: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
) -> NDArray[np.uint8]:
    """Softly exclude manually protected areas (dimples, moles, stickers, makeup) from a working mask."""
    if not strokes:
        return mask
    protect = render_protect_mask(strokes, size, mask.shape[:2], origin)
    if not np.any(protect > 1e-4):
        return mask
    attenuated = mask.astype(np.float32) * (1.0 - protect)
    return np.rint(np.clip(attenuated, 0.0, 255.0)).astype(np.uint8)


def restore_protected_pixels(
    before: NDArray[np.uint8], edited: NDArray[np.uint8], strokes: list[BrushStroke],
) -> None:
    """Composite source-space protection once, before portrait geometry moves the pixels."""
    if not strokes:
        return
    h, w = edited.shape[:2]
    boxes = [box for stroke in strokes if (box := stroke_bounds(stroke, (w, h))) is not None]
    if not boxes:
        return
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[2] for box in boxes)
    bottom = max(box[3] for box in boxes)
    alpha = render_protect_mask(strokes, (w, h), (bottom - top, right - left), (left, top))
    # Bound RGB workspace even for a long stroke on a full-size RAW.
    for row in range(top, bottom, 128):
        end = min(row + 128, bottom)
        weight = alpha[row - top:end - top, :, None]
        if np.any(weight):
            dst = edited[row:end, left:right]
            dst[:] = np.rint(dst * (1.0 - weight) + before[row:end, left:right] * weight)
