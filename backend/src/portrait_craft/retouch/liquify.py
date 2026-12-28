"""Non-destructive manual liquify (Forward Warp, reconstruct, freeze protection) & single-remap composition."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import BrushStroke, ManualLiquifyStroke
from portrait_craft.retouch.brush import Bounds, paint_mask

FloatField = NDArray[np.float32]

_MAX_SUBSTEPS_PER_STROKE = 320
_MAX_PUSH_FACTOR = 0.85


@dataclass(slots=True)
class DisplacementPatch:
    """Relative inverse displacement (dx, dy) over a bounded canvas region."""

    bounds: Bounds
    dx: FloatField
    dy: FloatField
    affected: FloatField


def _stroke_bbox(
    stroke: ManualLiquifyStroke,
    size: tuple[int, int],
) -> Bounds:
    width, height = size
    radius = max(2.0, stroke.radius * min(width, height))
    pad = int(math.ceil(radius + 6.0))
    xs = [pt[0] * (width - 1) for pt in stroke.points]
    ys = [pt[1] * (height - 1) for pt in stroke.points]
    x0 = max(0, int(math.floor(min(xs))) - pad)
    y0 = max(0, int(math.floor(min(ys))) - pad)
    x1 = min(width, int(math.ceil(max(xs))) + pad + 1)
    y1 = min(height, int(math.ceil(max(ys))) + pad + 1)
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


def _boxes_intersect(a: Bounds, b: Bounds) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _union_box(boxes: list[Bounds]) -> Bounds:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _resolve_work_box(
    strokes: list[ManualLiquifyStroke],
    size: tuple[int, int],
    roi_bounds: Bounds | None,
) -> tuple[Bounds, list[ManualLiquifyStroke]] | None:
    if not strokes:
        return None
    stroke_boxes = [_stroke_bbox(st, size) for st in strokes]
    if roi_bounds is None:
        return _union_box(stroke_boxes), strokes

    # Expand transitive dependency cluster overlapping roi_bounds so sequential overlapping
    # strokes produce bit-identical results in ROI vs full-resolution export.
    selected_indices: set[int] = set()
    cluster = roi_bounds
    changed = True
    while changed:
        changed = False
        for idx, box in enumerate(stroke_boxes):
            if idx not in selected_indices and _boxes_intersect(cluster, box):
                selected_indices.add(idx)
                cluster = _union_box([cluster, box])
                changed = True
    if not selected_indices:
        return None
    relevant = [strokes[idx] for idx in sorted(selected_indices)]
    return cluster, relevant


def _sample_polyline_steps(
    points_px: list[tuple[float, float]],
    step_px: float,
    max_steps: int = _MAX_SUBSTEPS_PER_STROKE,
) -> list[tuple[float, float]]:
    if not points_px:
        return []
    if len(points_px) == 1:
        return [points_px[0]]
    sampled: list[tuple[float, float]] = [points_px[0]]
    total_len = 0.0
    for (x0, y0), (x1, y1) in zip(points_px, points_px[1:], strict=False):
        total_len += math.hypot(x1 - x0, y1 - y0)
    eff_step = max(step_px, total_len / max(1, max_steps - 1)) if total_len > 0 else step_px
    for (x0, y0), (x1, y1) in zip(points_px, points_px[1:], strict=False):
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-4:
            continue
        n_steps = max(1, int(math.ceil(seg_len / eff_step)))
        for k in range(1, n_steps + 1):
            t = k / n_steps
            sampled.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
            if len(sampled) >= max_steps:
                return sampled
    return sampled


def build_manual_liquify_displacement(
    size: tuple[int, int],
    strokes: list[ManualLiquifyStroke],
    freeze_strokes: list[BrushStroke],
    *,
    roi_bounds: Bounds | None = None,
) -> DisplacementPatch | None:
    """Compute relative inverse displacement (dx, dy) for manual liquify strokes.

    Target pixel (x, y) samples source coordinate (x + dx, y + dy).
    """
    resolved = _resolve_work_box(strokes, size, roi_bounds)
    if resolved is None:
        return None
    work_box, relevant_strokes = resolved
    wx0, wy0, wx1, wy1 = work_box
    ww = wx1 - wx0
    wh = wy1 - wy0
    width, height = size

    protect = np.ones((wh, ww), dtype=np.float32)
    if freeze_strokes:
        freeze_mask = np.zeros((wh, ww), dtype=np.float32)
        paint_mask(freeze_mask, freeze_strokes, size, origin=(wx0, wy0))
        protect = np.clip(1.0 - freeze_mask, 0.0, 1.0).astype(np.float32)

    dx = np.zeros((wh, ww), dtype=np.float32)
    dy = np.zeros((wh, ww), dtype=np.float32)
    affected = np.zeros((wh, ww), dtype=np.float32)

    for stroke in relevant_strokes:
        radius_px = max(2.0, stroke.radius * min(width, height))
        inv_r2 = 1.0 / (radius_px * radius_px)
        pts_local = [
            (pt[0] * (width - 1) - wx0, pt[1] * (height - 1) - wy0)
            for pt in stroke.points
        ]

        if stroke.mode == "reconstruct":
            samples = _sample_polyline_steps(pts_local, max(1.0, radius_px * 0.25))
            r_int = int(math.ceil(radius_px))
            for cx, cy in samples:
                x0 = max(0, int(math.floor(cx)) - r_int)
                y0 = max(0, int(math.floor(cy)) - r_int)
                x1 = min(ww, int(math.ceil(cx)) + r_int + 1)
                y1 = min(wh, int(math.ceil(cy)) + r_int + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                xs = np.arange(x0, x1, dtype=np.float32)[None, :]
                ys = np.arange(y0, y1, dtype=np.float32)[:, None]
                r2 = ((xs - cx) ** 2 + (ys - cy) ** 2) * inv_r2
                w = np.maximum(0.0, 1.0 - r2)
                weight = (w * w) * stroke.strength * protect[y0:y1, x0:x1]
                decay = 1.0 - weight
                dx[y0:y1, x0:x1] *= decay
                dy[y0:y1, x0:x1] *= decay
                affected[y0:y1, x0:x1] = np.maximum(affected[y0:y1, x0:x1], np.minimum(1.0, weight))
            continue

        # Forward Warp push stroke
        if len(pts_local) < 2:
            continue
        samples = _sample_polyline_steps(pts_local, max(1.0, radius_px * 0.18))
        eff_strength = min(_MAX_PUSH_FACTOR, stroke.strength * 0.85)
        max_sub_move = max(0.5, radius_px * 0.28)
        r_int = int(math.ceil(radius_px)) + 1

        for (p0x, p0y), (p1x, p1y) in zip(samples, samples[1:], strict=False):
            vx = p1x - p0x
            vy = p1y - p0y
            dist = math.hypot(vx, vy)
            if dist < 1e-4:
                continue
            sub_n = max(1, int(math.ceil((dist * eff_strength) / max_sub_move)))
            step_vx = (vx / sub_n) * eff_strength
            step_vy = (vy / sub_n) * eff_strength

            for k in range(sub_n):
                cx = p0x + (vx * (k + 0.5)) / sub_n
                cy = p0y + (vy * (k + 0.5)) / sub_n
                x0 = max(0, int(math.floor(cx)) - r_int)
                y0 = max(0, int(math.floor(cy)) - r_int)
                x1 = min(ww, int(math.ceil(cx)) + r_int + 1)
                y1 = min(wh, int(math.ceil(cy)) + r_int + 1)
                if x1 <= x0 or y1 <= y0:
                    continue

                patch_w = x1 - x0
                patch_h = y1 - y0
                local_x = np.arange(patch_w, dtype=np.float32)[None, :]
                local_y = np.arange(patch_h, dtype=np.float32)[:, None]
                gx = local_x + x0
                gy = local_y + y0
                r2 = ((gx - cx) ** 2 + (gy - cy) ** 2) * inv_r2
                w = np.maximum(0.0, 1.0 - r2)
                w2 = w * w
                prot_patch = protect[y0:y1, x0:x1]
                step_mask = w2 * prot_patch
                if not np.any(step_mask > 1e-5):
                    continue

                delta_x = step_mask * step_vx
                delta_y = step_mask * step_vy
                src_x = np.broadcast_to(local_x, (patch_h, patch_w)) - delta_x
                src_y = np.broadcast_to(local_y, (patch_h, patch_w)) - delta_y

                prev_dx = cv2.remap(
                    dx[y0:y1, x0:x1],
                    src_x,
                    src_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                prev_dy = cv2.remap(
                    dy[y0:y1, x0:x1],
                    src_x,
                    src_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                dx[y0:y1, x0:x1] = (prev_dx - delta_x) * prot_patch
                dy[y0:y1, x0:x1] = (prev_dy - delta_y) * prot_patch
                affected[y0:y1, x0:x1] = np.maximum(affected[y0:y1, x0:x1], step_mask)

    if roi_bounds is not None:
        rx0, ry0, rx1, ry1 = roi_bounds
        sl_y = slice(ry0 - wy0, ry1 - wy0)
        sl_x = slice(rx0 - wx0, rx1 - wx0)
        return DisplacementPatch(
            bounds=roi_bounds,
            dx=np.ascontiguousarray(dx[sl_y, sl_x]),
            dy=np.ascontiguousarray(dy[sl_y, sl_x]),
            affected=np.ascontiguousarray(affected[sl_y, sl_x]),
        )
    return DisplacementPatch(bounds=work_box, dx=dx, dy=dy, affected=affected)


def _sample_coordinates(grid: FloatField, delta: FloatField) -> FloatField:
    """Quantize to OpenCV's interpolation table *before* adding the crop origin.

    Otherwise adding the same float32 offset to e.g. row 255 and row 282 can
    round it to different interpolation phases in a crop and the full frame.
    """
    phases = delta * cv2.INTER_TAB_SIZE
    np.rint(phases, out=phases)
    phases /= cv2.INTER_TAB_SIZE
    phases += grid
    return phases


def apply_displacement_single_remap(
    image: NDArray[np.uint8] | NDArray[np.float32],
    dx: FloatField,
    dy: FloatField,
    affected: FloatField,
    *,
    bounds: Bounds | None = None,
) -> NDArray[np.uint8] | NDArray[np.float32]:
    """Apply a single cv2.remap over `bounds` (or the whole image) preserving dtype and untouched pixels."""
    if not np.any(affected > 1e-4):
        return image.copy()
    h, w = image.shape[:2]
    bx0, by0, bx1, by1 = bounds if bounds is not None else (0, 0, w, h)
    pw, ph = bx1 - bx0, by1 - by0
    if pw <= 0 or ph <= 0:
        return image.copy()

    if bounds is None or (bx0 == 0 and by0 == 0 and bx1 == w and by1 == h):
        grid_x, grid_y = np.meshgrid(
            np.arange(w, dtype=np.float32),
            np.arange(h, dtype=np.float32),
        )
        warped = cv2.remap(
            image,
            _sample_coordinates(grid_x, dx),
            _sample_coordinates(grid_y, dy),
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        result = image.copy()
        changed = affected > 1e-4
        result[changed] = warped[changed]
        return result

    # Expand read window around bounds to accommodate displacement without artificial clipping
    max_shift = int(math.ceil(max(float(np.max(np.abs(dx))), float(np.max(np.abs(dy))), 0.0))) + 4
    rx0 = max(0, bx0 - max_shift)
    ry0 = max(0, by0 - max_shift)
    rx1 = min(w, bx1 + max_shift)
    ry1 = min(h, by1 + max_shift)
    grid_x, grid_y = np.meshgrid(
        np.arange(bx0 - rx0, bx0 - rx0 + pw, dtype=np.float32),
        np.arange(by0 - ry0, by0 - ry0 + ph, dtype=np.float32),
    )
    warped = cv2.remap(
        image[ry0:ry1, rx0:rx1],
        _sample_coordinates(grid_x, dx),
        _sample_coordinates(grid_y, dy),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    result = image.copy()
    changed = affected > 1e-4
    patch_out = result[by0:by1, bx0:bx1]
    patch_out[changed] = warped[changed]
    return result


def warp_mask_by_displacement(
    mask: NDArray[np.uint8] | NDArray[np.float32],
    patch: DisplacementPatch,
) -> NDArray[np.uint8] | NDArray[np.float32]:
    """Synchronize a 2D float32 [0,1] or uint8 [0,255] mask with a geometry DisplacementPatch (no cubic ringing)."""
    if not np.any(patch.affected > 1e-4):
        return mask.copy()
    h, w = mask.shape[:2]
    bx0, by0, bx1, by1 = patch.bounds
    # Clip bounds defensively to mask dimensions
    ix0, iy0 = max(0, bx0), max(0, by0)
    ix1, iy1 = min(w, bx1), min(h, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return mask.copy()
    dx = patch.dx[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
    dy = patch.dy[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
    aff = patch.affected[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
    if not np.any(aff > 1e-4):
        return mask.copy()

    pw, ph = ix1 - ix0, iy1 - iy0
    max_shift = int(math.ceil(max(float(np.max(np.abs(dx))), float(np.max(np.abs(dy))), 0.0))) + 4
    rx0 = max(0, ix0 - max_shift)
    ry0 = max(0, iy0 - max_shift)
    rx1 = min(w, ix1 + max_shift)
    ry1 = min(h, iy1 + max_shift)
    grid_x, grid_y = np.meshgrid(
        np.arange(ix0 - rx0, ix0 - rx0 + pw, dtype=np.float32),
        np.arange(iy0 - ry0, iy0 - ry0 + ph, dtype=np.float32),
    )
    warped = cv2.remap(
        mask[ry0:ry1, rx0:rx1],
        _sample_coordinates(grid_x, dx),
        _sample_coordinates(grid_y, dy),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    result = mask.copy()
    changed = aff > 1e-4
    sub = result[iy0:iy1, ix0:ix1]
    if mask.dtype == np.float32:
        sub[changed] = np.clip(warped[changed], 0.0, 1.0)
    else:
        sub[changed] = np.clip(warped[changed], 0, 255).astype(mask.dtype)
    return result


def compose_inverse_displacements(
    first_dx: FloatField,
    first_dy: FloatField,
    second_dx: FloatField,
    second_dy: FloatField,
) -> tuple[FloatField, FloatField]:
    """Compose two inverse displacements (first pass followed by second pass) into a single remap offset."""
    h, w = second_dx.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    qx = grid_x + second_dx
    qy = grid_y + second_dy
    sampled_first_dx = cv2.remap(
        first_dx,
        qx,
        qy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    sampled_first_dy = cv2.remap(
        first_dy,
        qx,
        qy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return second_dx + sampled_first_dx, second_dy + sampled_first_dy


def estimate_liquify_roi_halo(
    strokes: list[ManualLiquifyStroke],
    source_size: tuple[int, int],
) -> int:
    """Compute a conservative pixel halo bound for manual liquify strokes."""
    if not strokes:
        return 0
    min_dim = min(source_size)
    max_r = max(st.radius for st in strokes) * min_dim
    return min(420, int(math.ceil(max_r * 1.5)) + 16)
