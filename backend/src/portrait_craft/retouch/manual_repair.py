"""Non-destructive texture-preserving repair and clone strokes on float32 images."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import RepairStroke
from portrait_craft.retouch.brush import (
    Bounds,
    FloatMask,
    rasterize_brush,
    rasterize_brush_region,
    stroke_bounds,
)
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter, texture_preserving_inpaint

FloatImage = NDArray[np.float32]
CloneSampleProvider = Callable[[Bounds, int], FloatImage]


def _heal_context(
    bounds: Bounds,
    *,
    engine_mode: Literal["auto", "ai", "cv"] = "auto",
    ai_available: bool = False,
) -> tuple[int, float]:
    stroke_span = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    inpaint_radius = float(np.clip(stroke_span * 0.28, 3.0, 14.0))
    if (engine_mode == "ai" or (engine_mode == "auto" and stroke_span >= 36)) and ai_available:
        context = max(48, min(220, int(round(stroke_span * 1.65))))
    else:
        context = max(10, min(32, int(round(inpaint_radius * 2.2))))
    return context, inpaint_radius


def _heal(
    rgb: FloatImage,
    bounds: Bounds,
    alpha: FloatMask,
    flow: float,
    *,
    inpainter: OptionalOnnxLamaInpainter | None = None,
    engine_mode: Literal["auto", "ai", "cv"] = "auto",
) -> None:
    left, top, right, bottom = bounds
    hole = (alpha >= 0.20).astype(np.uint8)
    if not np.any(hole):
        return
    height, width = rgb.shape[:2]
    ai_ready = inpainter is not None and inpainter.available
    context, inpaint_radius = _heal_context(bounds, engine_mode=engine_mode, ai_available=ai_ready)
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
        healed = inpainter.inpaint(pixels, mask, inpaint_radius, engine_mode=engine_mode)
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
        if stroke.kind == "heal":
            full_bounds = stroke_bounds(stroke, (src_w, src_h))
            if full_bounds is None:
                continue
            fl, ft, fr, fb = full_bounds
            ix0, iy0 = max(fl, ox), max(ft, oy)
            ix1, iy1 = min(fr, ox + width), min(fb, oy + height)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            ai_ready = inpainter is not None and inpainter.available
            context, _ = _heal_context(
                full_bounds, engine_mode=stroke.engine, ai_available=ai_ready,
            )
            need_box = (
                max(0, fl - context),
                max(0, ft - context),
                min(src_w, fr + context),
                min(src_h, fb + context),
            )
            nx0, ny0, nx1, ny1 = need_box
            if nx0 >= ox and ny0 >= oy and nx1 <= ox + width and ny1 <= oy + height:
                local_bounds = (fl - ox, ft - oy, fr - ox, fb - oy)
                raster = rasterize_brush(stroke, (src_w, src_h), full_bounds)
                if raster is not None:
                    _, alpha = raster
                    _heal(
                        edited,
                        local_bounds,
                        alpha,
                        stroke.flow,
                        inpainter=inpainter,
                        engine_mode=stroke.engine,
                    )
            elif sample_provider is not None:
                raster = rasterize_brush(stroke, (src_w, src_h), full_bounds)
                if raster is None:
                    continue
                _, full_alpha = raster
                work_patch = sample_provider(need_box, stroke_index).copy()
                ox0, oy0 = max(ox, nx0), max(oy, ny0)
                ox1, oy1 = min(ox + width, nx1), min(oy + height, ny1)
                if ox1 > ox0 and oy1 > oy0:
                    work_patch[oy0 - ny0:oy1 - ny0, ox0 - nx0:ox1 - nx0] = edited[
                        oy0 - oy:oy1 - oy, ox0 - ox:ox1 - ox
                    ]
                _heal(
                    work_patch,
                    (fl - nx0, ft - ny0, fr - nx0, fb - ny0),
                    full_alpha,
                    stroke.flow,
                    inpainter=inpainter,
                    engine_mode=stroke.engine,
                )
                edited[iy0 - oy:iy1 - oy, ix0 - ox:ix1 - ox] = work_patch[
                    iy0 - ny0:iy1 - ny0, ix0 - nx0:ix1 - nx0
                ]
            else:
                raster = rasterize_brush_region(stroke, (src_w, src_h), region)
                if raster is not None:
                    bounds, alpha = raster
                    local_bounds = (bounds[0] - ox, bounds[1] - oy, bounds[2] - ox, bounds[3] - oy)
                    _heal(
                        edited,
                        local_bounds,
                        alpha,
                        stroke.flow,
                        inpainter=inpainter,
                        engine_mode=stroke.engine,
                    )
            continue

        raster = rasterize_brush_region(stroke, (src_w, src_h), region)
        if raster is None:
            continue
        bounds, alpha = raster
        local_bounds = (bounds[0] - ox, bounds[1] - oy, bounds[2] - ox, bounds[3] - oy)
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
