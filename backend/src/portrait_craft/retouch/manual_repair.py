"""Non-destructive texture-preserving repair and clone strokes on float32 images."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import RepairStroke
from portrait_craft.retouch.brush import Bounds, FloatMask, rasterize_brush
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter, texture_preserving_inpaint

FloatImage = NDArray[np.float32]


def _heal(
    rgb: FloatImage,
    bounds: Bounds,
    alpha: FloatMask,
    flow: float,
    *,
    inpainter: OptionalOnnxLamaInpainter | None = None,
) -> None:
    left, top, right, bottom = bounds
    hole = (alpha >= 0.20).astype(np.uint8)
    if not np.any(hole):
        return
    height, width = rgb.shape[:2]
    stroke_span = max(right - left, bottom - top)
    inpaint_radius = float(np.clip(stroke_span * 0.28, 3.0, 14.0))
    context = max(10, min(32, int(round(inpaint_radius * 2.2))))
    x0, y0 = max(0, left - context), max(0, top - context)
    x1, y1 = min(width, right + context), min(height, bottom + context)
    patch = rgb[y0:y1, x0:x1]
    mask = np.zeros(patch.shape[:2], dtype=np.uint8)
    rows = slice(top - y0, bottom - y0)
    cols = slice(left - x0, right - x0)
    mask[rows, cols] = hole * 255
    if np.all(mask):
        return
    pixels = np.rint(patch * 255.0).astype(np.uint8)
    if inpainter is not None:
        healed = inpainter.inpaint(pixels, mask, inpaint_radius)
    else:
        healed = texture_preserving_inpaint(pixels, mask, inpaint_radius)
    delta = (healed[rows, cols].astype(np.float32) - pixels[rows, cols].astype(np.float32)) / 255.0
    region = patch[rows, cols]
    region[:] = np.clip(region + delta * (alpha * flow)[..., None], 0.0, 1.0)


def _clone(
    rgb: FloatImage, bounds: Bounds, alpha: FloatMask, stroke: RepairStroke,
) -> None:
    if stroke.source is None:
        return
    height, width = rgb.shape[:2]
    dest_x, dest_y = stroke.points[0]
    source_x, source_y = stroke.source
    dx = round(source_x * (width - 1)) - round(dest_x * (width - 1))
    dy = round(source_y * (height - 1)) - round(dest_y * (height - 1))
    left, top, right, bottom = bounds
    x0, x1 = max(left, -dx), min(right, width - dx)
    y0, y1 = max(top, -dy), min(bottom, height - dy)
    if x0 >= x1 or y0 >= y1:
        return
    target = rgb[y0:y1, x0:x1]
    sample = rgb[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    weight = (alpha[y0 - top:y1 - top, x0 - left:x1 - left] * stroke.flow)[..., None]
    target[:] = target * (1 - weight) + sample * weight


def apply_repairs(
    rgb: FloatImage,
    strokes: list[RepairStroke],
    *,
    inpainter: OptionalOnnxLamaInpainter | None = None,
) -> FloatImage:
    if not strokes:
        return rgb
    edited = rgb.copy()
    height, width = rgb.shape[:2]
    for stroke in strokes:
        raster = rasterize_brush(stroke, (width, height), (0, 0, width, height))
        if raster is None:
            continue
        bounds, alpha = raster
        if stroke.kind == "heal":
            _heal(edited, bounds, alpha, stroke.flow, inpainter=inpainter)
        else:
            _clone(edited, bounds, alpha, stroke)
    return edited
