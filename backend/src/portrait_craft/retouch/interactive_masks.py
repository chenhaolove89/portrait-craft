"""Resolve local prompts from colour and geometry when the SAM model is unavailable."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import PREVIEW_MAX_EDGE
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.mask_refinement import FloatMask, _guided_refine
from portrait_craft.retouch.tonal_math import rgb_to_lab, smoothstep


def _prompt_color_distance(lab: NDArray[np.float32], color: FloatMask) -> FloatMask:
    """Give lightness less weight so that shade can stay in the same selection."""
    return np.sqrt(
        0.35 * (lab[..., 0] - color[..., 0]) ** 2
        + (lab[..., 1] - color[..., 1]) ** 2
        + (lab[..., 2] - color[..., 2]) ** 2
    )


def _nearest_prompt_tone(samples: FloatMask, palette: FloatMask) -> FloatMask:
    """Compare short rows of Lab samples without expanding the full image."""
    return np.min(_prompt_color_distance(samples[:, None], palette[None]), axis=1)


def _box_palette(lab: NDArray[np.float32], count: int) -> FloatMask:
    edge = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    return edge[::max(1, len(edge) // count)]


def _prompt_background(
    lab: NDArray[np.float32],
    inside: NDArray[np.bool_] | None,
) -> FloatMask | None:
    """Use a uniform exterior as evidence when the box centre may be empty."""
    h, w = lab.shape[:2]
    radius = max(2, round(min(h, w) * 0.024))
    if inside is None:
        ring = np.ones((h, w), dtype=bool)
        ring[radius:-radius, radius:-radius] = False
    else:
        kernel = np.ones((radius * 2 + 1, radius * 2 + 1), dtype=np.uint8)
        ring = cv2.dilate(inside.astype(np.uint8), kernel).astype(bool) & ~inside
    samples = lab[ring]
    if len(samples) < 16:
        return None
    color = np.median(samples, axis=0)
    spread = float(np.percentile(_prompt_color_distance(samples, color), 85))
    if spread <= 8.0:
        distance = _prompt_color_distance(lab, color)
        threshold = max(3.5, spread * 1.2)
        return smoothstep(distance, threshold, threshold + 5.0)

    # The object may straddle a few different surfaces. Estimate a small
    # palette only when it describes almost all of the exterior ring.
    bins = np.floor((samples + 128.0) / (17.0, 10.0, 10.0)).astype(np.int32)
    bins = (bins[:, 0] * 32 + bins[:, 1]) * 32 + bins[:, 2]
    counts = np.bincount(bins)
    nearest = np.full(len(samples), np.inf, np.float32)
    palette = []
    for index in np.argsort(counts)[::-1][:8]:
        if counts[index] < len(samples) * 0.025:
            break
        part = bins == index
        if (nearest[part] < 6.0).mean() > 0.8:
            continue
        center = np.median(samples[part], axis=0)
        np.minimum(nearest, _prompt_color_distance(samples, center), out=nearest)
        palette.append(center)
        if (nearest < 8.0).mean() > 0.93:
            distance = np.full((h, w), np.inf, np.float32)
            for tone in palette:
                np.minimum(distance, _prompt_color_distance(lab, tone), out=distance)
            return smoothstep(distance, 6.0, 13.0)
    return None


def _prompt_components(
    scores: FloatMask | NDArray[np.uint8], seeds: list[tuple[int, int]],
) -> NDArray[np.bool_] | None:
    """Keep only the components reached by the positive clicks."""
    foreground = (scores >= 0.36).astype(np.uint8)
    if len(seeds) == 1:
        x, y = seeds[0]
        if not foreground[y, x]:
            return None
        cv2.floodFill(foreground, None, (x, y), 2, flags=8)
        return foreground == 2
    count, labels = cv2.connectedComponents(foreground, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    for x, y in seeds:
        keep[labels[y, x]] = True
    keep[0] = False
    return keep[labels] if keep.any() else None


def _printed_prompt_support(
    lab: NDArray[np.float32],
    scores: FloatMask,
    seed: tuple[int, int],
    contrast: FloatMask | None,
) -> FloatMask:
    """Find material on both sides of a small printed detail."""
    h, w = scores.shape
    if scores.mean() > 0.025:
        return scores
    x, y = seed
    if contrast is not None and contrast[y, x] > 0.8:
        region = _prompt_components(contrast, [seed])
        if region is not None:
            rx, ry, rw, rh = cv2.boundingRect(region.astype(np.uint8))
            if (
                min(rx, ry, w - rx - rw, h - ry - rh) > 0
                and max(rw, rh) > max(w, h) * 0.34
                and min(rw, rh) * 2 < max(rw, rh)
                and region.mean() < 0.15
            ):
                return contrast * region

    # On a bend both the motif and the underlying fabric may intersect the
    # box exterior. Look for a repeated local colour on either side of it.
    radius = max(5, round(max(w, h) * 0.02))
    if min(x, y, w - x - 1, h - y - 1) < radius:
        return scores
    patch = lab[y - radius:y + radius + 1, x - radius:x + radius + 1]
    shades = np.concatenate((patch[:2], patch[-2:], patch[:, :2], patch[:, -2:]), axis=None).reshape(-1, 3)
    base = np.median(shades, axis=0)
    if (_prompt_color_distance(shades, base) < 6.0).mean() < 0.42:
        return scores
    if _prompt_color_distance(lab[y, x], base) < 13.0:
        return scores
    close = 1.0 - smoothstep(_prompt_color_distance(lab, base), 3.5, 8.0)
    wide = np.maximum(scores, close)
    span = (radius + 4) | 1
    wide = cv2.morphologyEx(wide, cv2.MORPH_CLOSE, np.ones((span, span), np.uint8))
    region = _prompt_components(wide, [seed])
    if region is None:
        return scores
    rx, ry, rw, rh = cv2.boundingRect(region.astype(np.uint8))
    if min(rx, ry, w - rx - rw, h - ry - rh) <= 0 or region.mean() > 0.15:
        return scores
    if max(rw, rh) < max(w, h) * 0.3 or min(rw, rh) * 2 > max(rw, rh):
        return scores
    return wide * region


def _clear_prompt_object(
    scores: FloatMask,
    seed: tuple[int, int],
    contrast: FloatMask | None,
    piece: FloatMask,
) -> bool:
    """Do not let a line in the background replace an already distinct object."""
    region = _prompt_components(scores, [seed])
    if region is None:
        return False
    outlines, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    short, long = sorted(cv2.minAreaRect(np.concatenate(outlines))[1])
    area = np.count_nonzero(region)
    if contrast is not None:
        # An edge pair may come from a single stripe in a larger fabric.
        # Preserve a well separated foreground that extends to both sides.
        count = np.count_nonzero(piece >= 0.5)
        if 0 < 2 * count < area and np.mean(contrast[region]) > 0.84:
            return True
    if long < 0.08 * max(scores.shape) and long <= 1.6 * max(2.0, short):
        # A compact pin can sit on a much longer ribbon. Only consider
        # it a print if its colour recurs elsewhere on that same strip.
        repeats = (piece > 0.5) & (scores > 0.5) & ~region
        return np.count_nonzero(repeats) < 0.8 * area
    return (
        long > max(3.0 * short, max(scores.shape) * 0.35)
        and area > 0.83 * short * long
    )


def _prompt_lines(rgb: RGBImage) -> list[tuple[float, float, float, float, float]]:
    """Detect usable edges once per analysis grid, regardless of the number of points."""
    if not hasattr(cv2, "createLineSegmentDetector"):
        return []
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    segments = cv2.createLineSegmentDetector().detect(gray)[0]
    lines = []
    if segments is not None:
        minimum = max(19.0, max(gray.shape) * 0.065)
        for x0, y0, x1, y1 in segments[:, 0].tolist():
            dx, dy = x1 - x0, y1 - y0
            size = (dx * dx + dy * dy) ** 0.5
            if size >= minimum:
                lines.append((size, dx / size, dy / size, x0, y0))
    return lines


def _straight_prompt_strip(
    lab: NDArray[np.float32],
    point: tuple[int, int] | None,
    lines: list[tuple[float, float, float, float, float]],
) -> FloatMask | None:
    """Find a pair of parallel, continuous edges across print or reflections."""
    h, w = lab.shape[:2]
    narrow, long = min(h, w), max(h, w)
    if narrow < 12 or long < 64:
        return None
    px, py = point if point is not None else (w // 2, h // 2)
    edges = []
    for size, ux, uy, x0, y0 in lines:
        distance = (x0 - px) * uy - (y0 - py) * ux
        if abs(distance) < min(long * 0.13, narrow * 0.46):
            edges.append((size, ux, uy, distance))

    # Opposite directions mean the same polarity on both sides of the object.
    # Confirm them along the full length before trusting the geometric shape.
    edges.sort(reverse=True)
    for i, (_, ux, uy, a) in enumerate(edges[:12]):
        for _, vx, vy, b in edges[i + 1:12]:
            if a * b <= 0.0 or ux * vx + uy * vy > -0.999:
                continue
            width = abs(a + b)
            if width < 5 or min(abs(a), abs(b)) < width * 0.16:
                continue
            if point is None and not 0.15 * narrow < width < 0.8 * narrow:
                continue
            direction = ((ux - vx) * 0.5, (uy - vy) * 0.5)
            shift = (a - b) * 0.5
            strip = _verified_prompt_strip(lab, (px, py), direction, shift, width, boxed=point is None)
            if strip is not None:
                return strip
    return None


def _verified_prompt_strip(
    lab: NDArray[np.float32],
    origin: tuple[int, int],
    direction: tuple[float, float],
    shift: float,
    width: float,
    *,
    boxed: bool,
) -> FloatMask | None:
    h, w = lab.shape[:2]
    long = max(h, w)
    px, py = origin
    ux, uy = direction
    px, py = px + uy * shift, py - ux * shift
    travel = np.arange(-long, long + 1, dtype=np.float32)
    delta = max(1.5, min(5.0, width * 0.17))
    support = []
    for side in (-0.5, 0.5):
        transverse = side * width + np.array([[-delta], [delta]], np.float32)
        xs = px + ux * travel + uy * transverse
        ys = py + uy * travel - ux * transverse
        inner, outer = cv2.remap(lab, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        valid = np.all((xs >= 0) & (xs < w) & (ys >= 0) & (ys < h), axis=0)
        support.append((_prompt_color_distance(inner, outer) > 7.0) & valid)
    # Stop at a persistent change of material (for example a hand holding a
    # prop). A brief change from a printed mark may be bridged below.
    offset = width * np.array([[-0.30], [0.0], [0.30]], np.float32)
    xs = px + ux * travel + uy * offset
    ys = py + uy * travel - ux * offset
    interior = cv2.remap(lab, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    radius = round(width)
    center = np.median(interior[:, long - radius:long + radius + 1], axis=(0, 1))
    similar = _prompt_color_distance(np.median(interior, axis=0), center) < 23.0
    both = support[0] & support[1] & similar
    span = max(7, round(width * 0.85) | 1)
    support_u8 = both[None, :].astype(np.uint8)
    connected = cv2.morphologyEx(support_u8, cv2.MORPH_CLOSE, np.ones((1, span), np.uint8))
    start = np.flatnonzero(connected[0, :long + 1] == 0)
    stop = np.flatnonzero(connected[0, long:] == 0)
    if not len(start) or not len(stop):
        return None
    a, b = start[-1] + 1, long + stop[0]
    # Printed markings may interrupt the long edges in the middle. Only
    # accept sustained support at the ends, so a stray edge beyond the tip
    # (e.g. a spectacle rim) does not extend the selection across skin.
    sustained = cv2.morphologyEx(support_u8, cv2.MORPH_OPEN, np.ones((1, 3), np.uint8))
    ends = np.flatnonzero(sustained[0, a:b])
    if not len(ends):
        return None
    a, b = a + ends[0], a + ends[-1] + 1
    minimum = max(long * (0.6 if boxed else 0.26), width * (5.0 if boxed else 5.75))
    if b - a < minimum or both[a:b].mean() < 0.56:
        return None
    if boxed and long < min(h, w) * 2.7:
        # A tilted strap can have a nearly square box. Only consider
        # diagonal edges that account for most of its horizontal and vertical span.
        if abs(ux) * (b - a) + abs(uy) * width < 0.60 * w or abs(uy) * (b - a) + abs(ux) * width < 0.60 * h:
            return None
        if abs(shift) > width * 0.28:
            return None
    yy = np.arange(h, dtype=np.float32)[:, None] - py
    xx = np.arange(w, dtype=np.float32)[None, :] - px
    along = xx * ux + yy * uy + long
    across = xx * uy - yy * ux
    line = smoothstep(width * 0.5 - np.abs(across), -1.0, 1.0)
    line *= smoothstep(np.minimum(along - a, b - along), -2.0, 1.0)
    return line


def _isolated_prompt_detail(
    source_u8: RGBImage,
    point: tuple[float, float],
    negatives: list[tuple[float, float]],
) -> tuple[int, int, FloatMask] | None:
    """Keep a small, fully enclosed detail that would vanish at grid resolution."""
    h, w = source_u8.shape[:2]
    radius = min(112, round(max(w, h) * 0.04))
    x = min(w - 1, max(0, round(point[0])))
    y = min(h - 1, max(0, round(point[1])))
    x0, y0 = max(0, x - radius), max(0, y - radius)
    x1, y1 = min(w, x + radius + 1), min(h, y + radius + 1)
    patch = source_u8[y0:y1, x0:x1]
    # A piece may touch the image edge. Require enclosure only at the
    # artificial boundaries of our sample.
    edges = []
    if y0 > 0:
        edges.append(np.s_[0, :])
    if y1 < h:
        edges.append(np.s_[-1, :])
    if x0 > 0:
        edges.append(np.s_[:, 0])
    if x1 < w:
        edges.append(np.s_[:, -1])
    samples = np.concatenate([source_u8[y, x:x + 1], *(patch[edge] for edge in edges)])
    if len(samples) < 17:
        return None
    tones = rgb_to_lab(samples[None, ...])[0]
    ring = tones[1:]
    bg = np.median(ring, axis=0)
    spread = float(np.percentile(_prompt_color_distance(ring, bg), 92))
    gap = float(_prompt_color_distance(tones[0], bg))
    if spread > 6.0 or gap < max(14.0, 4.0 * spread):
        return None
    distance = _prompt_color_distance(rgb_to_lab(patch), bg)
    weight = smoothstep(distance, max(2.0 * spread, 0.16 * gap), 0.75 * gap)
    part = _prompt_components(weight, [(x - x0, y - y0)])
    if part is None or any(part[edge].any() for edge in edges):
        return None
    for nx, ny in negatives:
        ix, iy = round(nx), round(ny)
        if x0 <= ix < x1 and y0 <= iy < y1 and part[iy - y0, ix - x0]:
            return None
    left, top, width, height = cv2.boundingRect(part.astype(np.uint8))
    region = np.s_[top:top + height, left:left + width]
    return x0 + left, y0 + top, weight[region] * part[region]


def _fallback_edge_guided_interactive_mask(
    source_u8: RGBImage,
    points_px: list[tuple[float, float]],
    labels: list[int],
    box_px: tuple[float, float, float, float] | None,
) -> tuple[FloatMask, float]:
    """Edge-aware colour and connectivity fallback when SAM 2.1 is unavailable."""
    h, w = source_u8.shape[:2]
    prompts = list(zip(points_px, labels, strict=False))
    if box_px is not None:
        left, top, right, bottom = box_px
        # A box constrains the fallback. A point outside must not be
        # clamped to a different object on the cropped analysis grid.
        prompts = [(p, lb) for p, lb in prompts if left <= p[0] <= right and top <= p[1] <= bottom]
    positive = list(dict.fromkeys(p for p, lb in prompts if lb == 1))
    negative = list(dict.fromkeys(p for p, lb in prompts if lb == 0))
    if not positive and box_px is None:
        return np.zeros((h, w), dtype=np.float32), 0.0

    # Keep only a small patch for each isolated detail, even with dozens
    # of clicks. Each prompt contributes to the same final output buffer.
    details: list[tuple[int, int, FloatMask]] = []
    if box_px is None and max(w, h) > 512:
        rest = []
        for click in positive:
            detail = _isolated_prompt_detail(source_u8, click, negative)
            if detail is None:
                rest.append(click)
            else:
                details.append(detail)
        positive = rest
    if box_px is not None and max(w, h) > 512:
        left, top, right, bottom = box_px
        span = max(right - left, bottom - top)
        if 0.0 < span < max(w, h) * 0.24:
            # A tiny box can collapse to two pixels on the full-frame grid.
            # Keep the original detail and some surrounding background.
            pad = max(24, round(span * 0.75))
            ox, oy = max(0, round(left) - pad), max(0, round(top) - pad)
            end_x, end_y = min(w, round(right) + pad + 1), min(h, round(bottom) + pad + 1)
            patch = source_u8[oy:end_y, ox:end_x]
            bounds = (left - ox, top - oy, right - ox, bottom - oy)
            mask = _interactive_grid_mask(
                patch, [(x - ox, y - oy) for x, y in positive],
                [(x - ox, y - oy) for x, y in negative], bounds,
            )
            out = np.zeros((h, w), dtype=np.float32)
            out[oy:end_y, ox:end_x] = mask
            return out, 0.72

    if positive or box_px is not None:
        out = _interactive_grid_mask(source_u8, positive, negative, box_px)
    else:
        out = np.zeros((h, w), dtype=np.float32)
    for x, y, mask in details:
        region = out[y:y + mask.shape[0], x:x + mask.shape[1]]
        np.maximum(region, mask, out=region)
    return out, 0.72


@dataclass
class _PromptGrid:
    rgb: RGBImage
    lab: NDArray[np.float32]
    xx: FloatMask
    yy: FloatMask
    inside: NDArray[np.bool_] | None
    contrast: FloatMask | None

    @cached_property
    def smoothed(self) -> NDArray[np.float32]:
        return cv2.GaussianBlur(self.lab, (5, 5), 0.85)

    @cached_property
    def surfaces(self) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
        # Work once per prompt on the same bounded grid as the colour scores.
        gradient = cv2.morphologyEx(self.lab, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        flat = cv2.inRange(gradient, (0, 0, 0), (3.5, 3.5, 3.5))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
        return labels, stats

    @cached_property
    def lines(self) -> list[tuple[float, float, float, float, float]]:
        return _prompt_lines(self.rgb)


def _compact_prompt_detail(
    lab: NDArray[np.float32],
    smooth: NDArray[np.float32],
    scores: FloatMask,
    seed: tuple[int, int],
    *,
    boxed: bool,
) -> FloatMask | None:
    """Detect a bounded button or bead before including similar material nearby."""
    h, w = scores.shape
    x, y = seed
    if min(x, y, w - 1 - x, h - 1 - y) < 5:
        return None
    tone = np.median(smooth[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3), axis=0)
    difference = _prompt_color_distance(smooth, tone)
    component = _prompt_components((difference < 7.0).astype(np.float32), [seed])
    if component is None:
        return None
    left, top, rw, rh = cv2.boundingRect(component.astype(np.uint8))
    if (
        min(left, top, w - left - rw, h - top - rh) < 3
        or min(rw, rh) < 5 or (not boxed and max(rw, rh) > 2.0 * min(rw, rh))
        or np.count_nonzero(component) < 0.60 * rw * rh
    ):
        return None
    if boxed:
        if (
            not 0.04 < component.mean() < 0.4
            or abs(2 * left + rw - w) > 0.16 * w
            or abs(2 * top + rh - h) > 0.16 * h
        ):
            return None
        # An adjacent twin may cross a corner. Colour across two
        # opposing sides is often the background seen through a hole.
        opposite = (difference[[0, -1]], difference[:, [0, -1]].T)
        if any(((sides < 9.0).mean(axis=1) > 0.10).all() for sides in opposite):
            return None
    elif max(rw, rh) > max(w, h) * 0.20:
        return None

    area = np.count_nonzero(component)
    if not boxed:
        # A small difference in coverage can be the blurred perimeter
        # itself. Only intervene if the seed has leaked far beyond it.
        if _prompt_color_distance(lab[y, x], tone) > 10.0:
            return None
        prior = _prompt_components(scores, [seed])
        if prior is not None and np.count_nonzero(prior) < 2.25 * area:
            return None
    # A real perimeter has to separate most of the shape from its surround.
    border = cv2.dilate(component.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if np.mean(difference[border & ~component] > 10.0) < 0.52:
        return None
    part = cv2.dilate(component.astype(np.uint8), np.ones((5, 5), np.uint8))
    return part * (1.0 - smoothstep(_prompt_color_distance(lab, tone), 7.0, 13.0))


def _closed_prompt_surface(
    distance: FloatMask, seed: tuple[int, int],
) -> FloatMask | None:
    """Prefer a bounded, distinct colour surface to a coincident line or backdrop."""
    h, w = distance.shape
    region = _prompt_components((distance < 17.0).astype(np.float32), [seed])
    if region is None:
        return None
    mask = region.astype(np.uint8)
    x, y, rw, rh = cv2.boundingRect(mask)
    if (
        min(rw, rh) < 7 or min(x, y, w - x - rw, h - y - rh) < 3
        or max(rw, rh) > min(0.59 * max(w, h), 2.35 * min(rw, rh))
    ):
        return None
    area = np.count_nonzero(mask)
    if area < 0.17 * rw * rh:
        return None
    if area < h * w * 0.01 and np.count_nonzero(distance < 11.0) > 2.5 * area:
        return None
    border = cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(bool) & ~region
    if (distance[border] > 21.0).mean() < 0.72:
        return None
    if area >= 0.6 * rw * rh and area > h * w * 0.06:
        return None
    if area < 0.6 * rw * rh:
        # A bracelet can be large but have little solid area.
        edges = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        if len(edges) < 2 or sorted(cv2.contourArea(edge) for edge in edges)[-2] < rw * rh * 0.09:
            return None
    return (1.0 - smoothstep(distance, 8.0, 28.0)) * cv2.dilate(mask, np.ones((3, 3), np.uint8))


def _shaded_prompt_surface(
    lab: NDArray[np.float32], distance: FloatMask, seed: tuple[int, int],
) -> FloatMask | None:
    """Follow a smooth change of lighting up to a distinct material boundary."""
    h, w = distance.shape
    # Floating range compares neighbours, so a gradual change can span more
    # than one colour tolerance without crossing a hard edge next to the click.
    mask = np.zeros((h + 2, w + 2), np.uint8)
    step = (5.0, 5.0, 5.0)
    area, _, _, (x, y, rw, rh) = cv2.floodFill(
        lab, mask, seed, 0, step, step, flags=4 | cv2.FLOODFILL_MASK_ONLY,
    )
    if (
        min(x, y, w - x - rw, h - y - rh) < 2
        or area < 0.015 * h * w or area > 0.32 * h * w
        or area < 0.52 * rw * rh
    ):
        return None
    part = mask[1:-1, 1:-1] != 0
    light = lab[..., 0][part]
    dim, bright = np.percentile(light, (10, 90))
    if dim < 60.0 or bright - dim < 6.0 or np.percentile(distance[part], 95) > 20.0:
        return None
    # Reject gradients that fade into a similar background at the boundary.
    rim = cv2.dilate(mask[1:-1, 1:-1], np.ones((3, 3), np.uint8)).astype(bool) & ~part
    if (distance[rim] > 20.0).mean() < 0.64:
        return None
    return part.astype(np.float32)


def _limit_bright_prompt(
    lab: NDArray[np.float32],
    color: FloatMask,
    scores: FloatMask,
) -> bool:
    """Limit colour drift across bright material without cutting at a shadow."""
    if color[0] <= 55.0:
        return False
    chroma = float(np.hypot(color[1], color[2]))
    strength = min(1.0, (color[0] - 55.0) / 16.0)
    if chroma < 14.0:
        # Ivory in shade may be much darker than the rest of the dress.
        # Skin adjacent to it usually has a higher chroma.
        amount = strength * min(1.0, (14.0 - chroma) / 5.0)
        saturation = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
        if chroma < 8.0:
            shade = 1.0 - smoothstep(color[0] - lab[..., 0], 26.0, 52.0)
            shade *= 1.0 - smoothstep(saturation, 7.0, 13.0)
            # Keep a shadow below the confidence used to link separate surfaces.
            np.maximum(scores, 0.65 * amount * shade, out=scores)
        scores *= 1.0 - amount * smoothstep(saturation, 10.0, 17.0)
        return amount > 0.5
    if color[0] > 68.0 and chroma > 18.0:
        # Estimate the hue from bright material, even if the click landed
        # on a fold. Only penalize a hue change accompanied by a loss of
        # colour along this axis. The same material can darken in shade.
        core = lab[(scores > 0.8) & (lab[..., 0] > 75.0)]
        if len(core) < 40:
            return False
        tone = np.median(core[core[:, 0] >= np.median(core[:, 0])], axis=0)
        chroma = float(np.hypot(tone[1], tone[2]))
        if chroma < 20.0:
            return False
        axis = tone[1:] / chroma
        hue = np.abs(lab[..., 1] * axis[1] - lab[..., 2] * axis[0])
        projection = lab[..., 1] * axis[0] + lab[..., 2] * axis[1]
        loss = smoothstep(chroma - projection, 1.5, 6.0)
        drift = np.maximum(loss * smoothstep(hue, 4.0, 9.0), smoothstep(hue, 10.0, 16.0))
        scores *= 1.0 - drift
        return True
    return False


def _point_prompt_scores(
    grid: _PromptGrid,
    point: tuple[float, float],
    seed: tuple[int, int],
) -> FloatMask:
    """Estimate this object's colours independently of other positive clicks."""
    sx, sy = point
    ix, iy = seed
    lab, contrast = grid.lab, grid.contrast
    sh, sw = lab.shape[:2]
    patch = lab[max(0, iy - 2):iy + 3, max(0, ix - 2):ix + 3]
    seed_lab = np.median(patch.reshape(-1, 3), axis=0)
    # On a fine chain the background can occupy most of the patch.
    if (
        grid.inside is not None and contrast is not None and contrast[iy, ix] > 0.8
        and np.median(contrast[max(0, iy - 2):iy + 3, max(0, ix - 2):ix + 3]) < 0.3
    ):
        seed_lab = lab[iy, ix]
    de = _prompt_color_distance(lab, seed_lab)
    if grid.inside is None and seed_lab[0] > 68.0 and np.hypot(*seed_lab[1:]) > 18.0:
        shaded = _shaded_prompt_surface(lab, de, seed)
        if shaded is not None:
            return shaded
    if contrast is not None:
        enclosed = _closed_prompt_surface(de, seed)
        if enclosed is not None and (grid.inside is None or not np.any(enclosed[~grid.inside] > 0.5)):
            return enclosed
    dx, dy = (grid.xx - sx) / sw, (grid.yy - sy) / sh
    sp = np.sqrt(dx * dx + dy * dy)
    aff = 1.0 - smoothstep(de, 8.0, 28.0)
    spatial = 1.0 - smoothstep(sp, 0.16, 0.55)
    if contrast is not None and contrast[iy, ix] > 0.8 and seed_lab[0] > 55.0:
        # A background colour can also occur in the folds of a broad
        # fabric. Do not cut the surface into strips if the colours match
        # the click throughout this neighbourhood.
        radius = max(6, round(min(sh, sw) * 0.044))
        near = np.s_[max(0, iy - radius):iy + radius + 1, max(0, ix - radius):ix + radius + 1]
        if (
            (aff[near] > 0.75).mean() > 0.82
            and (contrast[near] < 0.36).mean() > 0.24
            and np.std(lab[near][..., 0]) > 4.0
        ):
            contrast = None
    if contrast is not None and contrast[iy, ix] > 0.8:
        # Extend along a narrow object only while the colour stays
        # close to the sample. Avoid expanding into adjacent objects.
        similar = 1.0 - smoothstep(de, 5.0, 11.0)
        extension = similar * (1.0 - smoothstep(sp, 0.36, 0.64))
        np.maximum(spatial, extension, out=spatial)
        aff *= contrast
    else:
        # A click on a small printed detail can differ from the
        # surrounding fabric. Add the local median on textured seeds.
        spread = _prompt_color_distance(patch, seed_lab)
        if np.percentile(spread, 80) > 9.0:
            patch = lab[max(0, iy - 5):iy + 6, max(0, ix - 5):ix + 6]
            wide = np.median(patch.reshape(-1, 3), axis=0)
            close = _prompt_color_distance(patch, wide) <= 18.0
            surround = (
                (close[:3].mean() > 0.35 and close[-3:].mean() > 0.35)
                or (close[:, :3].mean() > 0.35 and close[:, -3:].mean() > 0.35)
            )
            if surround and _prompt_color_distance(wide, seed_lab) <= max(14.0, spread.max()):
                nearby = 1.0 - smoothstep(_prompt_color_distance(lab, wide), 8.0, 18.0)
                np.maximum(aff, nearby, out=aff)
    if contrast is None:
        bright_surface = _limit_bright_prompt(lab, seed_lab, aff)
        # On bright material, a second distance to the shadow under a
        # standalone click cuts off its highlights. A box can keep a
        # tighter seed because it supplies the missing outline separately.
        limit_chroma = grid.inside is not None or not bright_surface
        if limit_chroma and np.hypot(seed_lab[1], seed_lab[2]) > 24.0 and np.max(spread) < 4.0:
            chroma_shift = np.hypot(lab[..., 1] - seed_lab[1], lab[..., 2] - seed_lab[2])
            aff *= 1.0 - smoothstep(chroma_shift, 7.0, 15.0)
    aff *= spatial

    # Bridge the print across a strap only within likely foreground.
    if contrast is not None and contrast[iy, ix] > 0.8:
        span = max(7, round(min(sw, sh) * 0.056) | 1)
        close = cv2.morphologyEx(aff, cv2.MORPH_CLOSE, np.ones((span, span), dtype=np.uint8))
        np.maximum(aff, close * contrast, out=aff)
    # Skip line detection on broad continuous material. Retain it for
    # low-contrast props that would otherwise blend into their surroundings.
    if (contrast is None or contrast[iy, ix] > 0.8) and aff.mean() > 0.10:
        region = _prompt_components(aff, [seed])
        if region is not None and np.count_nonzero(region) > 0.09 * sh * sw:
            return aff
    piece = _straight_prompt_strip(lab, seed, grid.lines)
    if piece is None:
        piece = _printed_prompt_support(lab, aff, seed, contrast)
    if piece is not aff and _clear_prompt_object(aff, seed, contrast, piece):
        piece = aff
    if piece is aff and grid.contrast is not None:
        detail = _compact_prompt_detail(lab, grid.smoothed, piece, seed, boxed=False)
        if detail is not None:
            return detail
    return piece


def _boxed_fabric(
    distance: FloatMask,
    scores: FloatMask,
) -> FloatMask | None:
    """Find a band interrupted by repeated bright marks, even on a bend."""
    h, w = scores.shape
    short, long = sorted((h, w))
    if long < max(84, 1.65 * short):
        return None
    close = (distance < 4.5).astype(np.uint8)
    if not 0.08 < close.mean() < 0.56:
        return None
    # Require a substantial colour surface on both sides of the gaps.
    # Avoid connecting two neighbouring strips across their width.
    along, across = max(7, round(long * 0.048) | 1), max(3, round(short * 0.045) | 1)
    shape = (along, across) if h >= w else (across, along)
    joined = cv2.morphologyEx(close, cv2.MORPH_CLOSE, np.ones(shape, np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(joined, connectivity=8)
    for index in np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:2] + 1:
        x, y, rw, rh, area = stats[index]
        if area < 0.1 * w * h or max(rw, rh) < 0.66 * long:
            continue
        cx, cy = centers[index]
        if min(x, y, w - x - rw, h - y - rh) <= 0 or abs(cx / w - 0.5) + abs(cy / h - 0.5) > 0.14:
            continue
        region = labels == index
        if scores[region].mean() > 0.70 or close[region].mean() < 0.63:
            continue
        # Keep the adjustment inside the two long edges.
        return region.astype(np.float32)
    return None


def _enclosed_box_detail(lab: NDArray[np.float32], scores: FloatMask) -> FloatMask | None:
    """Resolve a bounded material when the colour estimate leaks or keeps only its edges."""
    h, w = scores.shape
    if min(h, w) < 34 or max(h, w) > min(h, w) * 2.1:
        return None
    perimeter = np.concatenate((scores[0], scores[-1], scores[:, 0], scores[:, -1]))
    spill = float(perimeter.mean())
    if spill < 0.09 and (scores >= 0.5).mean() > 0.125:
        return None
    # Look for continuous changes in material. Weaken lightness edges
    # so that shading on polished metal or the weave in cloth can vary.
    smooth = cv2.GaussianBlur(lab, (5, 5), 0.95)
    smooth[:, :, 0] *= 0.28
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.25)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.25)
    energy = np.sum(dx * dx + dy * dy, axis=2)
    # Start with wider, connected interiors. A finer threshold can
    # separate two low-contrast surfaces that were joined by a weak edge.
    thresholds = (2.0, 1.45)
    if spill > 0.65:
        # Light metal can meet a very similar material at a short edge.
        # Probe fainter transitions only when most of the border leaked.
        thresholds += (1.0,)
    for threshold in thresholds:
        field = (energy < threshold**2).astype(np.uint8)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(field)
        if count < 3:
            continue
        u, v, rw, rh, area = stats.T
        valid = (
            (u >= 2) & (v >= 2) & (u + rw <= w - 2) & (v + rh <= h - 2)
            & (area > 0.043 * h * w) & (rw > 0.50 * w) & (rh > 0.50 * h)
            & (np.abs(centers[:, 0] / w - 0.5) < 0.225)
            & (np.abs(centers[:, 1] / h - 0.5) < 0.225)
        )
        valid[0] = False
        if not valid.any():
            continue
        index = int(np.argmax(rw * rh * valid))
        # Small noisy patches can join across a textured surface. They have
        # little solid material and should not replace a coherent selection.
        core = (labels == index).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        if cv2.morphologyEx(core, cv2.MORPH_CLOSE, kernel).sum() > 1.28 * area[index]:
            continue
        # Split the transition at equal distance from the two smooth interiors.
        exterior = (field > 0) & (labels != index)
        outside = cv2.distanceTransform((labels != index).astype(np.uint8), cv2.DIST_L2, 3)
        inside = cv2.distanceTransform((~exterior).astype(np.uint8), cv2.DIST_L2, 3)
        # A large smooth region can be the interior of a thin wire loop.
        # Prefer the narrow transition when the material on either side is
        # indistinguishable and the first pass selected the entire box.
        sample = lab[labels == index]
        matches = _nearest_prompt_tone(sample[::max(1, len(sample) // 64)], _box_palette(lab, 96))
        if np.mean(matches < 3.0) > 0.82:
            if spill < 0.86:
                continue
            band = (outside > 1.0) & (outside < 10.0) & (inside > 1.0)
            if not 0.04 < band.mean() < 0.24:
                continue
            return band.astype(np.float32)
        return ((outside <= inside) & (outside <= 4.0)).astype(np.float32)
    return None


def _round_box_detail(lab: NDArray[np.float32], scores: FloatMask) -> FloatMask | None:
    """Recover the edge of a button or ring broken by low-contrast fabric."""
    h, w = scores.shape
    if min(h, w) < 44 or max(h, w) > 1.45 * min(h, w):
        return None
    # Measure colour changes along rays, not just brightness. Reject
    # boundaries supported by a few bright fragments of a textured backdrop.
    radius = min(w, h) * 0.5
    angle = np.arange(96, dtype=np.float32)[:, None] * (np.pi / 48)
    offset = np.arange(round(radius), dtype=np.float32)[None, :] / radius
    x = (w - 1) * 0.5 + np.cos(angle) * (w * 0.5) * offset
    y = (h - 1) * 0.5 + np.sin(angle) * (h * 0.5) * offset
    smooth = cv2.GaussianBlur(lab, (5, 5), 0.85)
    polar = cv2.remap(smooth, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    strength = np.linalg.norm(polar[:, 4:] - polar[:, :-4], axis=2)
    agreement = np.minimum(strength / 12.0, 1.0).mean(axis=0)
    low, high = round(radius * 0.57) - 2, round(radius * 0.92) - 2
    peaks = np.flatnonzero(agreement[low:high] > 0.74) + low
    if not len(peaks):
        return None
    start = max(low, peaks[-1] - 4)
    boundary = start + int(np.argmax(agreement[start:peaks[-1] + 1]))
    if np.mean(strength[:, boundary] > 7.0) < 0.69:
        return None
    # Petals or folds can also cross most rays at this radius. For a
    # round outline, their strongest local edges should align as well.
    start = max(0, boundary - 6)
    strongest = start + np.argmax(strength[:, start:boundary + 7], axis=1)
    if np.mean(np.abs(strongest - boundary) <= 2) < 2 / 3:
        return None
    upper = boundary - 5
    lower = round(boundary * 0.54)
    if upper <= lower:
        return None
    inside = lower + int(np.argmax(agreement[lower:upper]))
    double = agreement[inside] > 0.73 and agreement[inside:boundary].min() < 0.62
    u = (np.arange(w, dtype=np.float32) - (w - 1) / 2) / w
    v = (np.arange(h, dtype=np.float32) - (h - 1) / 2) / h
    r = np.hypot(u[None, :], v[:, None]) * (2 * radius)
    outer = r <= boundary + 2.25
    coverage = scores[outer].mean()
    if coverage > 0.78 and scores[~outer].mean() < 0.18:
        return None
    # An existing rim with a clear centre may be an opening of a different
    # shape. Reconstruct only when the original selection lost the object.
    if coverage > 0.28 and scores[r < boundary * 0.42].mean() < 0.23:
        return None
    if double:
        sample = polar[:, inside // 2]
        edge = polar[:, -2]
        same = _nearest_prompt_tone(sample, edge)
        if np.mean(same < 7.0) > 0.65:
            rim = outer & (r > inside + 1.75)
            if scores[rim].mean() > 0.65 and scores[r < inside].mean() < 0.3:
                return None
            return rim.astype(np.float32)
    elif np.median(strength[:, :max(3, boundary // 2)]) > 2.5:
        return None
    return outer.astype(np.float32)


def _boxed_opening(
    rgb: RGBImage,
    lab: NDArray[np.float32],
    scores: FloatMask,
) -> FloatMask | None:
    """Look for a hollow rim when reflections break the material into separate colours."""
    h, w = scores.shape
    if min(h, w) < 32 or max(h, w) > 2.2 * min(h, w):
        return None
    blurred = cv2.GaussianBlur(rgb, (3, 3), 0.75)
    edges = cv2.Canny(blurred, 28, 57, L2gradient=True)
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    outlines = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    for hole in outlines:
        area = cv2.contourArea(hole)
        if not 0.07 * w * h < area < 0.48 * w * h:
            continue
        x, y, rw, rh = cv2.boundingRect(hole)
        margin = min(x, y, w - x - rw, h - y - rh)
        if margin < 8 or abs(2 * x + rw - w) > 0.13 * w or abs(2 * y + rh - h) > 0.13 * h:
            continue
        if (
            area < 0.91 * cv2.contourArea(cv2.convexHull(hole))
            or cv2.pointPolygonTest(hole, (w // 2, h // 2), False) < 0
        ):
            continue
        # A second edge should follow most of the opening at a similar distance.
        center = cv2.drawContours(np.zeros_like(edges), [hole], 0, 1, -1)
        distance = cv2.distanceTransform(1 - center, cv2.DIST_L2, 5)
        bins = np.rint(distance).astype(np.int32)
        counts = np.bincount(bins.ravel())
        hits = np.bincount(bins[edges > 0], minlength=len(counts))
        support = np.convolve(hits, np.ones(5), mode="same") / np.maximum(counts, 1)
        width = 6 + int(np.argmax(support[6:margin]))
        if support[width] < 0.88:
            continue
        rim = (distance > 0.0) & (distance < width + 0.5)
        # A filled button can also have a concentric outline. Require a
        # substantial part of the interior to match the surrounding background.
        inner = lab[cv2.erode(center, kernel) > 0]
        outer = _box_palette(lab, 96)
        if len(inner) < 16:
            continue
        inner = inner[::max(1, len(inner) // 48)]
        nearest = _nearest_prompt_tone(inner, outer)
        rim_score = scores[rim].mean()
        inner_score = scores[center > 0].mean()
        if np.mean(nearest < 7.0) > 0.65:
            if rim_score > 0.68 and inner_score < 0.35:
                return None
            return rim.astype(np.float32)
        # A highly coloured inlay on a distinct outer band is part of
        # the object. Do not mistake it for background through a ring.
        if (
            min(rim_score, inner_score) < 0.52 and max(rim_score, inner_score) > 0.62
            and min((rw + 2 * width) / w, (rh + 2 * width) / h) > 0.6
            and np.mean(nearest > 14.0) > 0.86
            and np.median(np.hypot(inner[:, 1], inner[:, 2])) > 22.0
        ):
            # Patterned cloth just outside a small solid button can also
            # supply a second edge. The rim itself must be a separate material.
            band = lab[rim]
            band = band[::max(1, len(band) // 48)]
            difference = _nearest_prompt_tone(band, outer)
            distinct = np.mean(difference > 8.0) > 0.65
            if not distinct and width >= 9:
                # The band can share a colour with a distant background
                # patch. Look for a well traced outer edge and a quiet band,
                # instead of growing a button into patterned cloth.
                inside = (distance > 3.0) & (distance < width - 3.0)
                contour = bins == width
                if contour.any() and inside.any() and (edges[inside] > 0).mean() < 0.025:
                    edge = cv2.dilate(edges, np.ones((5, 5), np.uint8))
                    distinct = (edge[contour] > 0).mean() > 0.86
            if distinct:
                return (distance < width + 0.5).astype(np.float32)
    return _round_box_detail(lab, scores)


def _separated_material(
    pair: NDArray[np.bool_], labels: NDArray[np.int32], stats: NDArray[np.int32],
    *, restore_print: bool,
) -> tuple[int, bool] | None:
    """Distinguish a crossing strap from a band that ends at the outline."""
    hull = cv2.convexHull(cv2.findNonZero(pair.astype(np.uint8)))
    region = cv2.fillConvexPoly(np.zeros(pair.shape, np.uint8), hull, 1)
    area = cv2.countNonZero(region)
    gap = area - np.count_nonzero(pair)
    if not 0.10 * area < gap < 0.68 * area:
        return None
    counts = np.bincount(labels[(region != 0) & ~pair])
    counts[0] = 0
    obstacle = int(counts.argmax())
    inside = counts[obstacle]
    if inside < 0.45 * gap:
        return None
    size = stats[obstacle, 4]
    # A background enclosing the whole subject can appear between stripes.
    crosses = 1.4 * inside <= size < 0.5 * pair.size
    printed = restore_print and size <= 1.06 * inside and inside > 0.65 * gap and gap < 0.45 * area
    if not crosses and not printed:
        return None
    if crosses:
        # A backdrop can occupy the gap but also wrap around both objects.
        frame = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
        if np.count_nonzero(frame == obstacle) > 0.5 * frame.size:
            return None
    region.fill(0)
    cv2.drawContours(region, [hull], -1, 1, 1)
    _, _, w, h = cv2.boundingRect(hull)
    if printed:
        region = cv2.dilate(region, np.ones((5, 5), np.uint8))
    region[labels != obstacle] = 0
    _, _, width, height = cv2.boundingRect(region)
    if max(width / w, height / h) < 0.68:
        return None
    return obstacle, bool(printed)


def _trim_prompt_exterior(scores: FloatMask, margin: NDArray[np.uint8]) -> None:
    # The gradient splits off enclosed shadows and lettering too. Trim only
    # the exterior, preserving the user's existing coverage inside each piece.
    surround = cv2.copyMakeBorder(margin, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    cv2.floodFill(surround, None, (0, 0), 2)
    scores[surround[1:-1, 1:-1] == 2] = 0.0


def _crossed_prompt_surface(
    grid: _PromptGrid, scores: FloatMask, seeds: list[tuple[int, int]],
    bounds: tuple[int, int, int, int] | None,
    *, allow_print: bool = False,
) -> None:
    """A point selects a visible piece. A box may also cover the matching piece behind a strap."""
    h, w = scores.shape
    selected = scores >= 0.5
    x, y = seeds[0] if seeds else (0, 0)
    if bounds is None:
        if scores[y, x] < 0.7 or np.count_nonzero(selected) < 0.035 * scores.size:
            return
        left, top, right, bottom = 2, 2, w - 2, h - 2
        min_area = 0.007 * scores.size
    else:
        left, top, right, bottom = bounds
        if min(right - left, bottom - top) < 44:
            return
        min_area = 0.038 * (right - left) * (bottom - top)
    labels, stats = grid.surfaces
    candidates = []
    for k in np.flatnonzero(stats[:, 4] > min_area):
        x0, y0, rw, rh, area = stats[k]
        if k and min(rw, rh) >= 12 and area >= 0.26 * rw * rh and (
            x0 >= left and y0 >= top and x0 + rw <= right and y0 + rh <= bottom
        ):
            candidates.append(k)
    if len(candidates) < 2:
        return
    candidates.sort(key=lambda i: -stats[i, 4])
    # A click can also target the crossing material itself.
    seed_label = labels[y, x] if bounds is None else 0
    clicked_side = seed_label in candidates
    if clicked_side:
        first = seed_label
        candidates.remove(first)
        candidates = candidates[:4]
    else:
        first, candidates = candidates[0], candidates[1:2]

    primary = labels == first
    if clicked_side and np.count_nonzero(selected & primary) < 0.7 * stats[first, 4]:
        return
    tone = np.array(cv2.mean(grid.lab, mask=primary.astype(np.uint8))[:3], dtype=np.float32)
    for second in candidates:
        if not 0.18 <= stats[second, 4] / stats[first, 4] <= 5.0:
            continue
        other = labels == second
        colour = np.array(cv2.mean(grid.lab, mask=other.astype(np.uint8))[:3], dtype=np.float32)
        if _prompt_color_distance(tone, colour) > 8.0:
            continue
        pair = primary | other
        if bounds is not None:
            _, _, rw, rh = cv2.boundingRect(pair.astype(np.uint8))
            if min(rw / (right - left), rh / (bottom - top)) < 0.60:
                continue
        split = _separated_material(pair, labels, stats, restore_print=allow_print)
        if split is None:
            continue
        middle, printed = split
        if printed:
            # Add missing print without trimming other stripes beyond this pair.
            if selected[primary].mean() > 0.6 and selected[other].mean() > 0.6:
                ink = cv2.dilate((labels == middle).astype(np.uint8), np.ones((5, 5), np.uint8))
                assert grid.inside is not None
                ink[~grid.inside] = 0
                np.maximum(scores, ink, out=scores)
            return

        if clicked_side:
            margin = cv2.dilate(primary.astype(np.uint8), np.ones((5, 5), np.uint8))
            if np.count_nonzero(selected & (margin == 0)) > 0.08 * stats[first, 4]:
                _trim_prompt_exterior(scores, margin)
            return
        if seeds and all(labels[py, px] == middle for px, py in seeds):
            support = labels == middle
        elif bounds is not None:
            support = pair
        else:
            return
        margin = cv2.dilate(support.astype(np.uint8), np.ones((5, 5), np.uint8))
        if bounds is not None:
            assert grid.inside is not None
            margin[~grid.inside] = 0
        if any(not margin[py, px] for px, py in seeds):
            return
        if seeds:
            prompted = _prompt_components(margin, seeds)
            if prompted is None:
                return
            margin[~prompted] = 0
        # Keep the finer original edge if both estimates already agree.
        foreground = margin != 0
        if np.count_nonzero(selected & foreground) < 0.92 * np.count_nonzero(selected | foreground):
            _trim_prompt_exterior(scores, margin)
            scores[foreground] = 1.0
        return


def _occluded_box_surface(
    distance: FloatMask, scores: FloatMask, labels: NDArray[np.int32], stats: NDArray[np.int32],
) -> FloatMask | None:
    """Keep matching halves of a material on opposite sides of an occluder."""
    h, w = scores.shape
    if len(stats) < 3:
        return None
    first, second = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:2] + 1
    a, b = stats[first], stats[second]
    if b[4] < 0.045 * w * h or a[4] + b[4] < 0.18 * w * h:
        return None
    if min(a[4] / (a[2] * a[3]), b[4] / (b[2] * b[3])) < 0.28:
        return None
    # Both areas must justify the extent of the box. Ignore pairs of
    # distant spots and stripes covering only one side of the prompt.
    x, y = min(a[0], b[0]), min(a[1], b[1])
    right, bottom = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    if min((right - x) / w, (bottom - y) / h) < 0.61:
        return None
    dx = abs(a[0] - b[0] + (a[2] - b[2]) / 2) / w
    dy = abs(a[1] - b[1] + (a[3] - b[3]) / 2) / h
    if max(dx, dy) < 0.34 or min(dx, dy) > 0.28:
        return None
    pieces = ((labels == first) | (labels == second)).astype(np.uint8)
    margin = cv2.dilate(pieces, np.ones((7, 7), np.uint8))
    # Look for a crossing strip between the two halves. Isolated
    # accessories without a centre obstruction keep their own contours.
    center = np.s_[h * 2 // 5:h * 3 // 5, w * 2 // 5:w * 3 // 5]
    if np.mean(distance[center] > 10.0) < 0.46:
        return None
    if np.mean(scores[center]) < 0.35 and scores[pieces > 0].mean() > 0.85:
        return None
    return margin * (1.0 - smoothstep(distance, 6.5, 14.0))


def _printed_box_surface(
    lab: NDArray[np.float32], scores: FloatMask, edges: tuple[bool, bool, bool, bool],
) -> FloatMask | None:
    """Resolve a printed panel when the median mixes the lettering with the material."""
    h, w = lab.shape[:2]
    if min(h, w) < 45 or max(h, w) > 2.65 * min(h, w):
        return None
    stride = max(1, min(h, w) // 36)
    sample = lab[::stride, ::stride].reshape(-1, 3)
    bins = np.floor((sample + 128.0) / (15.0, 10.0, 10.0)).astype(np.int32)
    index = (bins[:, 0] * 32 + bins[:, 1]) * 32 + bins[:, 2]
    dominant = int(np.bincount(index).argmax())
    core = sample[index == dominant]
    if len(core) < 0.085 * len(sample):
        return None
    tone = np.median(core, axis=0)
    distance = _prompt_color_distance(lab, tone)
    close = (distance < 10.0).astype(np.uint8)
    if not 0.16 < close.mean() < 0.78:
        return None
    outside = np.concatenate((close[0], close[-1], close[:, 0], close[:, -1]))
    if outside.mean() > 0.28:
        return None
    kernel = np.ones((3, 3), np.uint8)
    joined = cv2.morphologyEx(close, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    if np.mean(outside) < 0.08:
        parted = _occluded_box_surface(distance, scores, labels, stats)
        if parted is not None:
            return parted
    k = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    x, y, rw, rh, area = stats[k]
    if min(rw / w, rh / h) < 0.58 or area < 0.24 * w * h or area < 0.45 * rw * rh:
        return None
    region = (labels == k).astype(np.uint8)
    surround = cv2.copyMakeBorder(region, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    # A glyph cut off by the photograph itself can still be part of the
    # panel. Never close a boundary drawn by the user inside the picture.
    sides = (surround[1:-1, 0], surround[0, 1:-1], surround[1:-1, -1], surround[-1, 1:-1])
    for clipped, side, values in zip(edges, sides, (region[:, 0], region[0], region[:, -1], region[-1]), strict=True):
        if clipped:
            hits = np.flatnonzero(values)
            if len(hits) > 0.36 * len(values):
                side[hits[0]:hits[-1] + 1] = 1
    cv2.floodFill(surround, None, (0, 0), 2)
    holes = ((surround[1:-1, 1:-1] == 0) | ((region > 0) & (close == 0))).astype(np.uint8)
    if holes.sum() < 0.04 * area:
        return None
    ink = holes > 0
    if np.mean(distance[ink] > 18.0) < 0.62 or scores[ink].mean() > 0.87:
        return None
    # A single broad opening can also lie entirely inside a surface.
    # Keep it clear if its colour can be found along the box exterior.
    _, _, sizes, _ = cv2.connectedComponentsWithStats(holes)
    gaps = sizes[1:, cv2.CC_STAT_AREA]
    if gaps.max() > 0.08 * area and gaps.max() > 0.75 * gaps.sum():
        marks = lab[ink][::max(1, int(holes.sum()) // 72)]
        nearest = _nearest_prompt_tone(marks, _box_palette(lab, 128))
        if np.mean(nearest < 7.0) > 0.64:
            return None
    # When the base colour was already selected, keep its gradual shading
    # at the edges. Otherwise replace a low-confidence median between inks.
    panel = (surround[1:-1, 1:-1] != 2).astype(np.float32)
    # A printed stroke can reach the outer edge of the sign. Look for
    # separate marks matching the repeated ink. Ignore matching clothing
    # and other surfaces that extend beyond the outline of the sign.
    if np.count_nonzero(gaps >= 4) >= 3:
        mark = np.median(lab[ink], axis=0)
        similar = _prompt_color_distance(lab, mark) < 9.0
        if similar[ink].mean() > 0.64:
            hull = cv2.convexHull(cv2.findNonZero(region))
            support = cv2.fillConvexPoly(np.zeros_like(region), hull, 1)
            count, ids, parts, _ = cv2.connectedComponentsWithStats(similar.astype(np.uint8))
            inside = np.bincount(ids[support > 0], minlength=count)
            keep = (inside == parts[:, cv2.CC_STAT_AREA]) & (inside < 0.06 * area)
            keep[0] = False
            panel[keep[ids]] = 1.0
    if scores[region > 0].mean() > 0.75 and scores[ink].mean() > 0.33:
        np.maximum(panel, scores, out=panel)
    return panel


def _box_surface(
    lab: NDArray[np.float32],
    scores: FloatMask,
) -> FloatMask | None:
    """Check for a continuous outer surface before selecting the empty centre of a loop."""
    h, w = scores.shape
    if min(h, w) < 18 or scores.mean() > 0.5:
        return None
    smooth = cv2.GaussianBlur(lab, (5, 5), 0.85)
    # Several edges through the box can give the centre a background
    # colour. Inspect the most prevalent shades, including the rim itself.
    bins = np.floor((smooth + 128.0) / (9.0, 6.0, 6.0)).astype(np.int32)
    index = (bins[..., 0] * 64 + bins[..., 1]) * 64 + bins[..., 2]
    shades, counts = np.unique(index, return_counts=True)
    x, y = w // 2, h // 2
    for j in np.argsort(-counts)[:4]:
        if counts[j] < 0.045 * w * h:
            break
        tone = np.median(smooth[index == shades[j]], axis=0)
        distance = _prompt_color_distance(smooth, tone)
        outside = np.concatenate((distance[0], distance[-1], distance[:, 0], distance[:, -1]))
        if (outside < 6.0).mean() > 0.34:
            continue
        if (outside < 4.5).mean() < 0.18:
            fabric = _boxed_fabric(distance, scores)
            if fabric is not None:
                return fabric
        if distance[y, x] < 7.0:
            continue
        base = (distance < 2.85).astype(np.uint8)
        base = cv2.morphologyEx(base, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, tree = cv2.findContours(base, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if tree is None:
            continue
        for k, outline in enumerate(contours):
            if tree[0, k, 3] < 0 or cv2.contourArea(outline) < 0.065 * w * h:
                continue
            if cv2.pointPolygonTest(outline, (x, y), False) < 0:
                continue
            # Only trust an enclosing material. A flat background around
            # an isolated object has ample support at the edges of the box.
            rim = contours[tree[0, k, 3]]
            foreground = cv2.drawContours(np.zeros_like(base), [rim], 0, 1, -1)
            foreground &= base
            edge = np.concatenate((foreground[0], foreground[-1], foreground[:, 0], foreground[:, -1]))
            if edge.mean() > 0.12 or not 0.085 < foreground.mean() < 0.58:
                continue
            solid = foreground.astype(bool)
            if scores[solid].mean() > 0.75 and scores[y, x] < 0.25:
                return None
            # A coloured centre separated by a printed rim is part of a
            # solid pin. Require some evidence of the surrounding background
            # inside the contour before cutting through an existing selection.
            if scores[y, x] > 0.5:
                middle = cv2.drawContours(np.zeros_like(base), [outline], 0, 1, -1)
                inner = lab[middle > 0]
                inner = inner[::max(1, len(inner) // 64)]
                closest = _nearest_prompt_tone(inner, _box_palette(lab, 128))
                if np.mean(closest < 7.0) < 0.24 and np.median(np.hypot(inner[:, 1], inner[:, 2])) > 16.0:
                    return None
            region = cv2.dilate(foreground, np.ones((3, 3), np.uint8))
            return region * (1.0 - smoothstep(_prompt_color_distance(lab, tone), 4.0, 11.0))

    if scores[y, x] < 0.36:
        return _compact_prompt_detail(lab, smooth, scores, (x, y), boxed=True)
    return None


def _box_prompt_scores(
    grid: _PromptGrid,
    bounds: tuple[int, int, int, int],
) -> FloatMask:
    bx0, by0, bx1, by1 = bounds
    lab, contrast, inside = grid.lab, grid.contrast, grid.inside
    assert inside is not None
    # A uniform dress can share its colour with one of the surfaces
    # outside. Prefer the centre when its colour is concentrated inside.
    dx, dy = (bx1 - bx0) // 4, (by1 - by0) // 4
    center = lab[by0 + dy:by1 - dy, bx0 + dx:bx1 - dx]
    color = np.median(center.reshape(-1, 3), axis=0)
    affinity = 1.0 - smoothstep(_prompt_color_distance(lab, color), 10.0, 32.0)
    fg_scores = affinity
    if contrast is not None and np.count_nonzero(contrast[inside] > 0.8) > 0.012 * inside.sum():
        edge = cv2.dilate(inside.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)).astype(bool) & ~inside
        concentration = float(affinity[inside].mean() - affinity[edge].mean()) if edge.any() else 0.0
        if concentration < 0.18:
            fg_scores = contrast
    # Ignore fragments of another item cut by the box when a complete
    # target can be identified inside it.
    count, labels_grid = cv2.connectedComponents((fg_scores >= 0.45).astype(np.uint8), connectivity=8)
    contained = np.bincount(labels_grid[inside], minlength=count)
    contained[0] = 0
    fraction = contained / np.maximum(np.bincount(labels_grid.ravel(), minlength=count), 1)
    if np.any((fraction > 0.88) & (contained > 0.025 * inside.sum())):
        other = (fraction < 0.48) & (contained > 0)
        fg_scores[other[labels_grid]] = 0.0

    roi = np.s_[by0:by1, bx0:bx1]
    short, long = sorted((by1 - by0, bx1 - bx0))
    if (
        fg_scores is affinity and short >= 36 and long < 2.7 * short
        and _limit_bright_prompt(lab[roi], color, fg_scores[roi])
        and fg_scores[roi].mean() > 0.22
    ):
        # Ignore disconnected furniture or other objects in the corners.
        region = fg_scores[roi]
        _, parts, stats, _ = cv2.connectedComponentsWithStats((region >= 0.73).astype(np.uint8))
        if len(stats) > 1:
            largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
            if stats[largest, cv2.CC_STAT_AREA] > 0.20 * region.size:
                kept = cv2.dilate((parts == largest).astype(np.uint8), np.ones((5, 5), np.uint8))
                region *= kept
    if short >= 12 and long >= 64 and (
        long >= short * 2.7 or fg_scores[roi].mean() < 0.52
    ):
        strip = _straight_prompt_strip(lab[roi], None, _prompt_lines(grid.rgb[roi]))
        limit = 0.10 if long >= short * 2.7 else 0.20
        if strip is not None and np.abs(fg_scores[roi] - strip).sum() > limit * strip.sum():
            fg_scores[roi] = strip
    edges = bx0 == 0, by0 == 0, bx1 == lab.shape[1], by1 == lab.shape[0]
    panel = _printed_box_surface(lab[roi], fg_scores[roi], edges)
    if panel is not None:
        fg_scores[roi] = panel
        return fg_scores
    surface = _box_surface(lab[roi], fg_scores[roi])
    if surface is not None:
        fg_scores[roi] = surface
    ring = _boxed_opening(grid.rgb[roi], lab[roi], fg_scores[roi])
    if ring is not None:
        fg_scores[roi] = ring
    else:
        detail = _enclosed_box_detail(lab[roi], fg_scores[roi])
        if detail is not None:
            fg_scores[roi] = detail
    return fg_scores


def _retain_prompt_scores(
    scores: FloatMask, seeds: list[tuple[int, int]], *, ambiguous_background: bool = False,
) -> None:
    kept = _prompt_components(scores, seeds)
    if kept is not None:
        # In a studio the garment and backdrop can touch through a thin
        # low-confidence bridge. Use the core around the click to check for
        # a second surface. Keep a margin for shadows and folds.
        if ambiguous_background and np.count_nonzero(kept) > 0.09 * kept.size:
            ix, iy = seeds[0]
            _, labels = cv2.connectedComponents((scores >= 0.70).astype(np.uint8), connectivity=8)
            label = labels[iy, ix]
            if label:
                span = max(7, round(min(scores.shape) * 0.036) | 1)
                core = cv2.dilate((labels == label).astype(np.uint8), np.ones((span, span), np.uint8))
                distant = kept & (core == 0) & (scores > 0.54)
                if np.count_nonzero(distant) > 0.012 * kept.size and np.count_nonzero(core) > 0.04 * kept.size:
                    kept &= core > 0
        keep_soft = cv2.GaussianBlur(kept.astype(np.float32), (0, 0), 2.0)
        scores *= np.maximum(kept, np.clip(keep_soft * 1.4, 0.0, 1.0))


def _exclude_prompt_points(
    grid: _PromptGrid,
    scores: FloatMask,
    negatives: list[tuple[float, float]],
    seeds: list[tuple[int, int]],
) -> bool:
    """Limit exclusion to the connected object and preserve positive anchors."""
    sh, sw = scores.shape
    linked = _prompt_components(scores, seeds) if seeds else None
    minus = np.ones((sh, sw), dtype=np.uint8)
    penalty = np.zeros_like(scores)
    for nx, ny in negatives:
        ix = min(sw - 1, max(0, round(nx)))
        iy = min(sh - 1, max(0, round(ny)))
        if linked is not None and not linked[iy, ix]:
            continue
        minus[iy, ix] = 0
        left, right = max(0, int(nx - 0.30 * sw)), int(nx + 0.30 * sw) + 1
        top, bottom = max(0, int(ny - 0.30 * sh)), int(ny + 0.30 * sh) + 1
        roi = np.s_[top:bottom, left:right]
        distance = _prompt_color_distance(grid.lab[roi], grid.lab[iy, ix])
        dx = (grid.xx[:, left:right] - nx) / sw
        dy = (grid.yy[top:bottom, :] - ny) / sh
        spatial = np.sqrt(dx * dx + dy * dy)
        repel = (1.0 - smoothstep(distance, 5.0, 18.0)) * (1.0 - smoothstep(spatial, 0.08, 0.30))
        # Several clicks on the same patch should not compound into a hole.
        np.maximum(penalty[roi], repel, out=penalty[roi])
    if minus.all():
        return False
    np.minimum(penalty * 1.15, 1.0, out=penalty)
    if seeds:
        plus = np.ones_like(minus)
        for ix, iy in seeds:
            plus[iy, ix] = 0
        to_add = cv2.distanceTransform(plus, cv2.DIST_L2, 5)
        to_remove = cv2.distanceTransform(minus, cv2.DIST_L2, 5)
        # Prefer the nearer click in overlapping positive/negative regions.
        preference = (to_add - to_remove) / np.maximum(to_add + to_remove, 1.0)
        penalty *= smoothstep(preference, -0.4, 0.3)
        penalty[minus == 0] = 1.0
    scores *= 1.0 - penalty
    return True


def _print_backing(
    lab: NDArray[np.float32], outline: FloatMask, seed: tuple[int, int], clipped: bool,
) -> tuple[NDArray[np.bool_], FloatMask] | None:
    """Find a single backing, including holes where a box estimate missed the ink."""
    x, y = seed
    span = min(23, max(5, (min(outline.shape) // 9) | 1))
    kernel = np.ones((span, span), np.uint8)
    closed = cv2.morphologyEx((outline > 0.45).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, labels, parts, _ = cv2.connectedComponentsWithStats(closed)
    if count < 2:
        return None
    index = labels[y, x] or 1 + np.argmax(parts[1:, cv2.CC_STAT_AREA])
    surface = labels == index
    if surface.mean() < 0.16:
        return None
    paper = np.median(lab[surface][::4], axis=0)
    near = cv2.dilate(surface.astype(np.uint8), kernel)
    near[_prompt_color_distance(lab, paper) >= 14.0] = 0
    if clipped:
        # At the photo edge the material may have no closed exterior.
        width = min(41, span * 2 + 1)
        backing = cv2.morphologyEx(
            near, cv2.MORPH_CLOSE, np.ones((width, width), np.uint8), borderType=cv2.BORDER_REPLICATE,
        )
    else:
        small = np.ones((3, 3), np.uint8)
        backing = cv2.morphologyEx(near, cv2.MORPH_CLOSE, small)
        contours, _ = cv2.findContours(backing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(backing, contours, -1, 1, cv2.FILLED)
        cv2.erode(backing, small, dst=backing)
    region = _prompt_components(backing, [seed])
    if region is None or region.mean() < 0.16:
        return None
    return region, paper


def _looks_like_print(
    core: NDArray[np.uint8], labels: NDArray[np.int32], areas: NDArray[np.int32],
    valid: NDArray[np.bool_],
) -> bool:
    """Require varied, complex strokes rather than a row of similar buttons, rivets or rings."""
    counts = areas[valid]
    ink = counts.sum()
    width, height = cv2.minAreaRect(cv2.findNonZero(core))[1]
    if min(width, height) < 5 or counts.max() >= 0.46 * ink:
        return False
    strokes = 0
    indented = 0
    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y = contour[0, 0]
        area = areas[labels[y, x]]
        perimeter = cv2.arcLength(contour, True)
        if perimeter * perimeter > 29 * area:
            strokes += area
        # Digits and letters with similar sizes can have deep indentations.
        # Thin bars and hoops generally follow their convex outline.
        if perimeter > 1.35 * cv2.arcLength(cv2.convexHull(contour), True):
            indented += area
    if indented > 0.30 * ink or (indented > 0.15 * ink and strokes > 0.50 * ink):
        return True
    spread = counts.std() / counts.mean()
    if spread <= 0.11 or (ink < 0.255 * width * height and spread < 0.52):
        return False
    return strokes > 0.4 * ink


@dataclass
class _PrintSelection:
    ink: FloatMask
    paper: FloatMask
    blocked: NDArray[np.bool_] | None


def _boxed_print(
    lab: NDArray[np.float32], outline: FloatMask, current: FloatMask,
    seeds: list[tuple[int, int]], excluded: list[tuple[int, int]],
    edges: tuple[bool, bool, bool, bool],
) -> _PrintSelection | None:
    """Resolve lettering and individual fittings on a common backing."""
    backing = _print_backing(lab, outline, seeds[0], any(edges))
    if backing is None:
        return None
    region, paper = backing
    x, y = seeds[0]
    # A narrow stroke may only partly cover the sampled pixel on the fit grid.
    patch = lab[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3)
    contrast = _prompt_color_distance(patch, paper)
    if contrast[4] < 11.0:
        return None
    best = int(np.argmax(contrast - 0.45 * _prompt_color_distance(patch, lab[y, x])))
    separation = float(contrast[best])
    if separation < 19.0:
        return None
    ink = patch[best]
    distance = _prompt_color_distance(lab, ink)
    limit = min(27.0, max(10.0, 0.48 * separation))
    rough = ((distance < limit) & region).astype(np.uint8)
    _, labels, parts, _ = cv2.connectedComponentsWithStats(rough)
    areas = parts[:, cv2.CC_STAT_AREA]
    valid = (areas >= max(4, 0.0001 * region.size)) & (areas < 0.23 * region.size)
    valid[0] = False
    for side, clipped in zip((labels[0], labels[-1], labels[:, 0], labels[:, -1]), edges, strict=True):
        if not clipped:
            valid[side] = False
    if not 3 <= np.count_nonzero(valid) <= 192:
        return None
    first = labels[y, x] or labels[y + best // 3 - 1, x + best % 3 - 1]
    if not valid[first] or any(not valid[labels[j, i]] for i, j in seeds[1:]):
        return None
    core = valid[labels].astype(np.uint8)
    if not 0.016 < core.sum() / region.sum() < 0.32:
        return None
    ring = cv2.dilate(core, np.ones((7, 7), np.uint8)) > core
    if not ring.any() or (_prompt_color_distance(lab[ring], paper) < 13.0).mean() <= 0.5:
        return None
    kernel = np.ones((3, 3), np.uint8)
    lettering = _looks_like_print(core, labels, areas, valid)
    blocked = None
    if not lettering:
        # When a click leaks over several separate fittings, keep just the
        # components that were requested. Leave a clean individual pick alone.
        if any(edges) or separation < 24.0 or areas[valid].max() >= 0.46 * core.sum():
            return None
        valid[:] = False
        valid[first] = True
        for i, j in seeds[1:]:
            valid[labels[j, i]] = True
        if np.count_nonzero(current >= 0.5) < 1.5 * areas[valid].sum():
            return None
    if excluded or not lettering:
        for i, j in excluded:
            valid[labels[j, i]] = False
        if not valid[first] or any(not valid[labels[j, i]] for i, j in seeds[1:]):
            return None
        kept = valid[labels].astype(np.uint8)
        blocked = (cv2.dilate(core - kept, kernel) > 0) & (kept == 0)
        core = kept
    margin = cv2.dilate(core, kernel)
    current[:] = margin * (1.0 - smoothstep(distance, 0.5 * limit, min(0.88 * separation, 1.68 * limit)))
    if lettering and not any(edges):
        # A thin accent can disappear on the analysis grid. Let the original
        # pixels decide along the inside of the same closed backing.
        ring &= cv2.erode(region.astype(np.uint8), kernel) != 0
        contrast = _prompt_color_distance(lab[ring], paper)
        extra = 0.55 * smoothstep(contrast, 0.08 * separation, 0.32 * separation)
        current[ring] = np.maximum(current[ring], extra)
    if blocked is not None:
        current[blocked] = 0.0
    return _PrintSelection(ink, paper, blocked)


def _refine_print(
    rgb: RGBImage, scores: FloatMask, box: tuple[int, int, int, int], ink: FloatMask, paper: FloatMask,
) -> None:
    """Resolve thin strokes against the original pixels without converting a full portrait to Lab."""
    x0, y0, x1, y1 = box
    gap = float(_prompt_color_distance(ink, paper))
    step = max(1, 65536 // (x1 - x0 + 1))
    for y in range(y0, y1 + 1, step):
        roi = np.s_[y:min(y + step, y1 + 1), x0:x1 + 1]
        weights = scores[roi]
        active = weights > 0.035
        if not active.any():
            weights.fill(0.0)
            continue
        lab = rgb_to_lab(rgb[roi][active][None, ...])[0]
        to_ink = _prompt_color_distance(lab, ink)
        to_paper = _prompt_color_distance(lab, paper)
        affinity = to_paper / (to_paper + to_ink + 0.0001)
        support = weights[active]
        weights.fill(0.0)
        weights[active] = (
            smoothstep(affinity, 0.27, 0.71) * smoothstep(support, 0.035, 0.33)
            * (1.0 - smoothstep(to_ink, 0.59 * gap + 0.9, 0.86 * gap + 4.0))
        )


def _aligned_box_seeds(
    lab: NDArray[np.float32], bounds: tuple[int, int, int, int],
    seeds: list[tuple[int, int]], rgb: RGBImage, clicks: list[tuple[float, float]],
) -> list[tuple[int, int]]:
    """Resolve a mixed fit pixel against the actual colour under the pointer."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = bounds
    if (w, h) == (lab.shape[1], lab.shape[0]) or min(y1 - y0, x1 - x0) < 44:
        return seeds
    samples = np.array([[
        rgb[min(h - 1, max(0, round(y))), min(w - 1, max(0, round(x)))] for x, y in clicks
    ]])
    chosen = []
    for (x, y), color in zip(seeds, rgb_to_lab(samples)[0], strict=True):
        if x0 < x < x1 - 1 and y0 < y < y1 - 1:
            errors = _prompt_color_distance(lab[y - 1:y + 2, x - 1:x + 2], color)
            if errors[1, 1] > 9.0:
                j, i = divmod(int(np.argmin(errors)), 3)
                if errors[j, i] < min(9.0, 0.55 * errors[1, 1]):
                    x, y = x + i - 1, y + j - 1
        chosen.append((x, y))
    return chosen


def _support_box_clicks(
    grid: _PromptGrid,
    bounds: tuple[int, int, int, int],
    scores: FloatMask,
    seeds: list[tuple[int, int]],
    excluded: list[tuple[int, int]],
) -> _PrintSelection | None:
    """Trust the outline of a clicked object when print or glare breaks its colour mask."""
    x0, y0, x1, y1 = bounds
    if min(x1 - x0, y1 - y0) < 36:
        return None
    roi = np.s_[y0:y1, x0:x1]
    current = scores[roi]
    # A click is also used to choose just one object in a loose box.
    # Leave small, isolated details alone.
    selected = current >= 0.5
    x, y = seeds[0]
    possible_print = False
    if min(current.shape) >= 44 and x0 < x < x1 - 1 and y0 < y < y1 - 1:
        same = _prompt_color_distance(grid.lab[roi], grid.lab[y, x]) < 13.0
        if same.mean() <= 0.4:
            _, _, pieces, _ = cv2.connectedComponentsWithStats(same.astype(np.uint8))
            possible_print = np.count_nonzero(pieces[1:, cv2.CC_STAT_AREA] > 4) >= 3
    if not possible_print and selected.mean() < 0.10:
        return None
    base = _box_prompt_scores(grid, bounds)
    if possible_print:
        edges = y0 == 0, y1 == scores.shape[0], x0 == 0, x1 == scores.shape[1]
        local = [(px - x0, py - y0) for px, py in seeds + excluded]
        detail = _boxed_print(
            grid.lab[roi], base[roi], current, local[:len(seeds)], local[len(seeds):], edges,
        )
        if detail is not None:
            return detail
        if selected.mean() < 0.10:
            return None
    if any(base[y, x] < 0.8 for x, y in seeds) or any(base[y, x] > 0.25 for x, y in excluded):
        return None
    proposed = base[roi]
    kept = _prompt_components(proposed, [(x - x0, y - y0) for x, y in seeds])
    if kept is None:
        return None
    region = (proposed >= 0.5) & kept
    if not 0.08 < region.mean() < 0.80:
        return None
    hit = np.count_nonzero(region & selected)
    coverage = hit / np.count_nonzero(region)
    if coverage < 0.35:
        return None
    # A loose colour match can run onto the backdrop all the way to
    # the box edges. A closed contour offers a better stopping point.
    def contact(mask: NDArray[np.bool_]) -> float:
        return float(np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1])).mean())

    edge = contact(region)
    selected_edge = contact(selected)
    # A printed detail can be enclosed by the clicked object. A shape
    # entering through the box edge can be a hand in front of it. Keep
    # the closed selection when the box would open it onto the border.
    if edge > 0.12 or (edge > 0.0 and selected_edge == 0.0):
        return None
    if selected_edge > edge + 0.25 and coverage > 0.72:
        current[:] = proposed * kept
        return None
    if coverage >= 0.98 or hit < 0.84 * np.count_nonzero(selected):
        return None
    # A fine chain or rim often has a sharper outline under the point
    # than under the box. Restore broad missing patches, never a thin fringe.
    gap = (region & ~selected).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    core = cv2.erode(gap, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if np.count_nonzero(core) <= 0.02 * np.count_nonzero(region) or (proposed[region] > 0.9).mean() <= 0.75:
        return None
    # A point's gradual distance limit may cut off a far corner of the
    # same paper. For a nearly complete object require the missing patch
    # to agree with a clicked material before restoring its outline.
    if coverage > 0.90:
        missing = grid.lab[roi][core != 0]
        if not any(
            (_prompt_color_distance(missing, grid.lab[py, px]) < 9.0).mean() > 0.8 for px, py in seeds
        ):
            return None
    # A large logo can account for much of the surface while sharing
    # none of its outline. A click on the logo should select just the logo.
    inner = cv2.erode(region.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    rim = region & (inner == 0)
    if np.count_nonzero(rim & selected) >= np.count_nonzero(rim) / 3:
        np.maximum(current, proposed * kept, out=current)
    return None


def _interactive_grid_mask(
    source_u8: RGBImage,
    positive: list[tuple[float, float]],
    negative: list[tuple[float, float]],
    box_px: tuple[float, float, float, float] | None,
) -> FloatMask:
    h, w = source_u8.shape[:2]
    max_side = max(h, w)
    # Pass the native image through the same fit grid used to place the
    # prompt. Direct resampling can shift a thin edge enough to change which
    # connected region is selected.
    view = source_u8
    if max_side > PREVIEW_MAX_EDGE:
        scale = PREVIEW_MAX_EDGE / max_side
        size = max(1, round(w * scale)), max(1, round(h * scale))
        view = cv2.resize(source_u8, size, interpolation=cv2.INTER_AREA)
    vh, vw = view.shape[:2]
    scale = min(1.0, 512.0 / max(vh, vw))
    sw, sh = max(16, round(vw * scale)), max(16, round(vh * scale))
    small = cv2.resize(view, (sw, sh), interpolation=cv2.INTER_AREA) if (sw, sh) != (vw, vh) else view
    lab = rgb_to_lab(small)
    xx = np.arange(sw, dtype=np.float32)[None, :]
    yy = np.arange(sh, dtype=np.float32)[:, None]
    sx = (sw - 1) / max(1, w - 1)
    sy = (sh - 1) / max(1, h - 1)

    def sample(px: float, py: float) -> tuple[int, int]:
        return max(0, min(sw - 1, round(px))), max(0, min(sh - 1, round(py)))

    inside = None
    bounds = None
    if box_px is not None:
        # Include both box endpoints, even for a prompt against a frame edge.
        bx0, by0 = sample(box_px[0] * sx, box_px[1] * sy)
        bx1, by1 = sample(box_px[2] * sx, box_px[3] * sy)
        bx1 = min(sw, max(bx0 + 2, bx1 + 1))
        by1 = min(sh, max(by0 + 2, by1 + 1))
        bounds = bx0, by0, bx1, by1
        inside = (xx >= bx0) & (xx < bx1) & (yy >= by0) & (yy < by1)
    grid = _PromptGrid(small, lab, xx, yy, inside, _prompt_background(lab, inside))
    positive = sorted(positive)
    points = [(x * sx, y * sy) for x, y in positive]
    seeds = [sample(*p) for p in points]
    excluded = [sample(x * sx, y * sy) for x, y in negative]
    if bounds is not None and seeds:
        aligned = _aligned_box_seeds(lab, bounds, seeds + excluded, source_u8, positive + negative)
        seeds, excluded = aligned[:len(seeds)], aligned[len(seeds):]
    print_detail = None
    if seeds:
        # Merge on the bounded analysis grid. Adding a second object must
        # preserve any detail or long edge found for the first click.
        scores = np.zeros((sh, sw), np.float32)
        for point, seed in zip(points, seeds, strict=True):
            # A click already covered by the interior of a selection remains
            # a positive anchor for subtraction. Reuse the existing coverage.
            ix, iy = seed
            if scores[iy, ix] > 0.985 and scores[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4].min() > 0.96:
                continue
            piece = _point_prompt_scores(grid, point, seed)
            if inside is not None:
                piece[~inside] = 0.0
            _retain_prompt_scores(
                piece, [seed], ambiguous_background=grid.contrast is None and inside is None,
            )
            if bounds is None:
                _crossed_prompt_surface(grid, piece, [seed], None)
            np.maximum(scores, piece, out=scores)
        if bounds is not None:
            print_detail = _support_box_clicks(grid, bounds, scores, seeds, excluded)
    else:
        assert bounds is not None and inside is not None
        scores = _box_prompt_scores(grid, bounds)
        scores[~inside] = 0.0
    if bounds is not None and print_detail is None:
        _crossed_prompt_surface(grid, scores, seeds, bounds, allow_print=not seeds and not negative)
    if negative and print_detail is None:
        applied = _exclude_prompt_points(grid, scores, [(x * sx, y * sy) for x, y in negative], seeds)
        if seeds and applied:
            _retain_prompt_scores(scores, seeds)

    # Close tiny gaps only after the selected pieces are known.
    if grid.contrast is None:
        cv2.morphologyEx(scores, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8), dst=scores)
    refined = _guided_refine(small, scores, radius_scale=1 / 160)
    if print_detail is not None and print_detail.blocked is not None:
        # Guided filtering can bleed from the letter next to a rejected stroke.
        assert bounds is not None
        x0, y0, x1, y1 = bounds
        refined[y0:y1, x0:x1][print_detail.blocked] = 0.0
    if (sw, sh) != (w, h):
        refined = cv2.resize(refined, (w, h), interpolation=cv2.INTER_LINEAR)
    if box_px is not None:
        # Constrain the base mask after filtering and interpolation. The
        # caller can still feather it or paint outside this box explicitly.
        x0, y0, x1, y1 = (round(v) for v in box_px)
        refined[:y0] = 0.0
        refined[y1 + 1:] = 0.0
        refined[y0:y1 + 1, :x0] = 0.0
        refined[y0:y1 + 1, x1 + 1:] = 0.0
        if print_detail is not None:
            _refine_print(source_u8, refined, (x0, y0, x1, y1), print_detail.ink, print_detail.paper)
    return refined
