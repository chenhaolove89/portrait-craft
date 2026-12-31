"""Non-destructive manual liquify (Forward Warp, reconstruct, freeze protection) & single-remap composition."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import BrushStroke, ManualLiquifyStroke
from portrait_craft.retouch.brush import Bounds, paint_mask, render_protect_mask, stroke_bounds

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
        # Keep the stroke in global pixels until we have the integer
        # bounds of a dab. Subtracting a crop origin in float32 first can
        # send the same pixel to adjacent OpenCV interpolation phases.
        points_px = [
            (pt[0] * (width - 1), pt[1] * (height - 1))
            for pt in stroke.points
        ]

        if stroke.mode == "reconstruct":
            samples = _sample_polyline_steps(points_px, max(1.0, radius_px * 0.25))
            r_int = int(math.ceil(radius_px))
            for cx, cy in samples:
                x0 = max(0, int(math.floor(cx)) - r_int - wx0)
                y0 = max(0, int(math.floor(cy)) - r_int - wy0)
                x1 = min(ww, int(math.ceil(cx)) + r_int + 1 - wx0)
                y1 = min(wh, int(math.ceil(cy)) + r_int + 1 - wy0)
                if x1 <= x0 or y1 <= y0:
                    continue
                xs = np.arange(x1 - x0, dtype=np.float32)[None, :] + (wx0 + x0 - cx)
                ys = np.arange(y1 - y0, dtype=np.float32)[:, None] + (wy0 + y0 - cy)
                r2 = (xs * xs + ys * ys) * inv_r2
                w = np.maximum(0.0, 1.0 - r2)
                weight = (w * w) * stroke.strength * protect[y0:y1, x0:x1]
                decay = 1.0 - weight
                dx[y0:y1, x0:x1] *= decay
                dy[y0:y1, x0:x1] *= decay
                affected[y0:y1, x0:x1] = np.maximum(affected[y0:y1, x0:x1], np.minimum(1.0, weight))
            continue

        # Forward Warp push stroke
        if len(points_px) < 2:
            continue
        samples = _sample_polyline_steps(points_px, max(1.0, radius_px * 0.18))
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
                x0 = max(0, int(math.floor(cx)) - r_int - wx0)
                y0 = max(0, int(math.floor(cy)) - r_int - wy0)
                x1 = min(ww, int(math.ceil(cx)) + r_int + 1 - wx0)
                y1 = min(wh, int(math.ceil(cy)) + r_int + 1 - wy0)
                if x1 <= x0 or y1 <= y0:
                    continue

                patch_w = x1 - x0
                patch_h = y1 - y0
                local_x = np.arange(patch_w, dtype=np.float32)[None, :]
                local_y = np.arange(patch_h, dtype=np.float32)[:, None]
                gx = local_x + (wx0 + x0 - cx)
                gy = local_y + (wy0 + y0 - cy)
                r2 = (gx * gx + gy * gy) * inv_r2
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


def _remap_region(
    source: NDArray[np.uint8] | NDArray[np.float32],
    dx: FloatField,
    dy: FloatField,
    affected: FloatField,
    bounds: Bounds,
    *,
    mask: bool,
) -> NDArray[np.uint8] | NDArray[np.float32]:
    """Sample the original image once per output pixel. Bound maps even for a full-body warp."""
    result = source.copy()
    h, w = source.shape[:2]
    left, top, right, bottom = bounds
    x0, y0, x1, y1 = max(0, left), max(0, top), min(w, right), min(h, bottom)
    if x1 <= x0 or y1 <= y0:
        return result
    rows = max(1, min(192, 512 * 1024 // (x1 - x0)))
    for y in range(y0, y1, rows):
        end = min(y + rows, y1)
        scope = np.s_[y - top:end - top, x0 - left:x1 - left]
        changed = affected[scope] > 1e-4
        if not np.any(changed):
            continue
        sx, sy = dx[scope], dy[scope]
        # Allow every interpolation tap to reach the original, including
        # reflected samples at canvas edges and offsets across strip edges.
        margin = math.ceil(max(cv2.norm(sx, cv2.NORM_INF), cv2.norm(sy, cv2.NORM_INF))) + 4
        rx, ry = max(0, x0 - margin), max(0, y - margin)
        read = source[ry:min(h, end + margin), rx:min(w, x1 + margin)]
        warped = cv2.remap(
            read,
            _sample_coordinates(np.arange(x0 - rx, x1 - rx, dtype=np.float32)[None, :], sx),
            _sample_coordinates(np.arange(y - ry, end - ry, dtype=np.float32)[:, None], sy),
            interpolation=cv2.INTER_LINEAR if mask else cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE if mask else cv2.BORDER_REFLECT_101,
        )
        if mask and source.dtype == np.float32:
            np.clip(warped, 0.0, 1.0, out=warped)
        if source.ndim == 3:
            changed = changed[..., None]
            if warped.ndim == 2:
                warped = warped[..., None]
        np.copyto(result[y:end, x0:x1], warped, where=changed)
    return result


def apply_displacement_single_remap(
    image: NDArray[np.uint8] | NDArray[np.float32],
    dx: FloatField,
    dy: FloatField,
    affected: FloatField,
    *,
    bounds: Bounds | None = None,
) -> NDArray[np.uint8] | NDArray[np.float32]:
    """Apply the composed displacement without resampling any pixel twice."""
    box = bounds if bounds is not None else (0, 0, image.shape[1], image.shape[0])
    return _remap_region(image, dx, dy, affected, box, mask=False)


def warp_mask_by_displacement(
    mask: NDArray[np.uint8] | NDArray[np.float32],
    patch: DisplacementPatch,
) -> NDArray[np.uint8] | NDArray[np.float32]:
    """Align a scalar mask with the same geometry, avoiding cubic ringing."""
    return _remap_region(mask, patch.dx, patch.dy, patch.affected, patch.bounds, mask=True)


def aligned_protect_region(
    strokes: list[BrushStroke],
    size: tuple[int, int],
    region: Bounds,
    displacement: DisplacementPatch | None,
) -> tuple[Bounds, FloatField] | None:
    """Return the protected area in local output coordinates, including strokes moved into a crop."""
    boxes = [
        box for stroke in strokes
        if stroke.mode == "paint" and (box := stroke_bounds(stroke, size)) is not None
    ]
    if not boxes:
        return None
    left, top, right, bottom = _union_box(boxes)
    ox, oy, end_x, end_y = region
    # The output only needs the brush footprint plus the largest local
    # inverse displacement. Include a zero border for bilinear sampling.
    margin = 0
    if displacement is not None and _boxes_intersect(displacement.bounds, region):
        x, y, x1, y1 = displacement.bounds
        local = np.s_[max(0, oy - y):min(y1, end_y) - y, max(0, ox - x):min(x1, end_x) - x]
        reach = max(
            cv2.norm(displacement.dx[local], cv2.NORM_INF),
            cv2.norm(displacement.dy[local], cv2.NORM_INF),
        )
        if reach > 0:
            margin = math.ceil(reach) + 1
    x0 = max(0, ox - margin, left - margin)
    y0 = max(0, oy - margin, top - margin)
    x1 = min(size[0], end_x + margin, right + margin)
    y1 = min(size[1], end_y + margin, bottom + margin)
    ax, ay = max(ox, x0), max(oy, y0)
    bx, by = min(end_x, x1), min(end_y, y1)
    if ax >= bx or ay >= by:
        return None
    alpha = render_protect_mask(strokes, size, (y1 - y0, x1 - x0), (x0, y0))
    if margin and displacement is not None and _boxes_intersect(displacement.bounds, (ax, ay, bx, by)):
        px, py, ex, ey = displacement.bounds
        ix, iy, jx, jy = max(px, ax), max(py, ay), min(ex, bx), min(ey, by)
        crop = np.s_[iy - py:jy - py, ix - px:jx - px]
        patch = DisplacementPatch(
            (ix - x0, iy - y0, jx - x0, jy - y0),
            displacement.dx[crop], displacement.dy[crop], displacement.affected[crop],
        )
        alpha = warp_mask_by_displacement(alpha, patch)
    result = alpha[ay - y0:by - y0, ax - x0:bx - x0]
    if not np.any(result):
        return None
    return (ax - ox, ay - oy, bx - ox, by - oy), result


def compose_inverse_displacements(
    first_dx: FloatField,
    first_dy: FloatField,
    second_dx: FloatField,
    second_dy: FloatField,
) -> tuple[FloatField, FloatField]:
    """Compose two inverse displacements (first pass followed by second pass) into a single remap offset."""
    h, w = second_dx.shape[:2]
    qx = _sample_coordinates(np.arange(w, dtype=np.float32)[None, :], second_dx)
    qy = _sample_coordinates(np.arange(h, dtype=np.float32)[:, None], second_dy)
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
