"""Non-destructive texture-preserving repair and clone strokes on float32 images."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import RepairStroke
from portrait_craft.retouch.brush import Bounds, FloatMask, rasterize_brush
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter, texture_preserving_inpaint

FloatImage = NDArray[np.float32]
CloneSampleProvider = Callable[[Bounds, int], FloatImage]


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
    rgb: FloatImage,
    bounds: Bounds,
    alpha: FloatMask,
    stroke: RepairStroke,
    *,
    full_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    sample_source: FloatImage | None = None,
    sample_provider: CloneSampleProvider | None = None,
    stroke_index: int = 0,
) -> None:
    if stroke.source is None:
        return
    height, width = rgb.shape[:2]
    src_w, src_h = full_size if full_size is not None else (width, height)
    ox, oy = origin
    dest_x, dest_y = stroke.points[0]
    source_x, source_y = stroke.source
    dx = round(source_x * (src_w - 1)) - round(dest_x * (src_w - 1))
    dy = round(source_y * (src_h - 1)) - round(dest_y * (src_h - 1))
    left, top, right, bottom = bounds  # in full-source coordinates
    if sample_source is not None:
        x0 = max(left, ox, -dx)
        x1 = min(right, ox + width, src_w - dx)
        y0 = max(top, oy, -dy)
        y1 = min(bottom, oy + height, src_h - dy)
        if x0 >= x1 or y0 >= y1:
            return
        target = rgb[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        sample = sample_source[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        weight = (alpha[y0 - top:y1 - top, x0 - left:x1 - left] * stroke.flow)[..., None]
        target[:] = target * (1 - weight) + sample * weight
        return

    if full_size is not None and sample_provider is not None:
        x0 = max(left, ox, -dx)
        x1 = min(right, ox + width, src_w - dx)
        y0 = max(top, oy, -dy)
        y1 = min(bottom, oy + height, src_h - dy)
        if x0 >= x1 or y0 >= y1:
            return
        sx0, sy0, sx1, sy1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
        target = rgb[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        if sx0 >= ox and sy0 >= oy and sx1 <= ox + width and sy1 <= oy + height:
            sample = rgb[sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox]
        else:
            sample = sample_provider((sx0, sy0, sx1, sy1), stroke_index)
            ix0, iy0 = max(sx0, ox), max(sy0, oy)
            ix1, iy1 = min(sx1, ox + width), min(sy1, oy + height)
            if ix1 > ix0 and iy1 > iy0:
                sample = sample.copy()
                sample[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0] = rgb[
                    iy0 - oy:iy1 - oy, ix0 - ox:ix1 - ox
                ]
        weight = (alpha[y0 - top:y1 - top, x0 - left:x1 - left] * stroke.flow)[..., None]
        target[:] = target * (1 - weight) + sample * weight
        return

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
    full_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    sample_source: FloatImage | None = None,
    sample_provider: CloneSampleProvider | None = None,
) -> FloatImage:
    if not strokes:
        return rgb
    edited = rgb.copy()
    height, width = rgb.shape[:2]
    src_w, src_h = full_size if full_size is not None else (width, height)
    ox, oy = origin
    region = (ox, oy, ox + width, oy + height)
    for stroke_index, stroke in enumerate(strokes):
        raster = rasterize_brush(stroke, (src_w, src_h), region)
        if raster is None:
            continue
        bounds, alpha = raster
        local_bounds = (bounds[0] - ox, bounds[1] - oy, bounds[2] - ox, bounds[3] - oy)
        if stroke.kind == "heal":
            _heal(edited, local_bounds, alpha, stroke.flow, inpainter=inpainter)
        else:
            _clone(
                edited,
                bounds if (sample_source is not None or sample_provider is not None) else local_bounds,
                alpha,
                stroke,
                full_size=(src_w, src_h),
                origin=origin,
                sample_source=sample_source,
                sample_provider=sample_provider,
                stroke_index=stroke_index,
            )
    return edited
