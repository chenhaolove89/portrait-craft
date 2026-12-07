"""Rasterize source-space strokes for local edits and repair tools."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import BrushPath, BrushStroke

FloatMask = NDArray[np.float32]
Bounds = tuple[int, int, int, int]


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
        canvas = cv2.GaussianBlur(
            canvas, (0, 0), max(0.35, radius * stroke.feather * 0.5),
        )
    return (left, top, right, bottom), canvas


def paint_mask(
    mask: FloatMask, strokes: list[BrushStroke], size: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
) -> None:
    """Apply ordered paint and erase operations to a mask or a region of it."""
    x, y = origin
    bounds = (x, y, x + mask.shape[1], y + mask.shape[0])
    for stroke in strokes:
        raster = rasterize_brush(stroke, size, bounds)
        if raster is None:
            continue
        (left, top, right, bottom), brush = raster
        alpha = np.clip(brush * stroke.flow, 0, 1)
        region = mask[top - y:bottom - y, left - x:right - x]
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
