"""Estimate sky on a bounded grid and keep it off the subject."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.mask_refinement import FloatMask, _guided_refine
from portrait_craft.retouch.tonal_math import rgb_to_lab, smoothstep


def limit_sky_to_background(mask: FloatMask, subject: FloatMask | None) -> None:
    """Prevent interpolation or feathering from painting sky over the subject."""
    if subject is None or subject.shape != mask.shape:
        return
    for top in range(0, mask.shape[0], 192):
        rows = slice(top, top + 192)
        background = np.subtract(1.0, subject[rows], dtype=np.float32)
        np.maximum(background, 0.0, out=background)
        np.minimum(mask[rows], background, out=mask[rows])


@dataclass(slots=True)
class _SkyGrid:
    """Colour, texture and subject evidence on the bounded analysis image."""

    light: FloatMask
    a: FloatMask
    b: FloatMask
    hue: FloatMask
    saturation: FloatMask
    blue_hue: FloatMask
    gradient: FloatMask
    background: FloatMask
    y: FloatMask
    upper: slice
    has_depth: bool


def _sky_grid(small_u8: RGBImage, background: FloatMask, *, has_depth: bool) -> _SkyGrid:
    sh, sw = background.shape
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
    lab = rgb_to_lab(small_u8)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    hsv = cv2.cvtColor(small_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue_deg = hsv[:, :, 0] * 2.0  # [0, 360]
    sat_n = hsv[:, :, 1] / 255.0

    gray = cv2.cvtColor(small_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), max(1.0, min(sw, sh) * 0.008))
    blue_hue = (1.0 - smoothstep(np.abs(((hue_deg - 210.0 + 180.0) % 360.0) - 180.0), 22.0, 52.0))
    upper = slice(0, max(2, round(sh * 0.09)))
    return _SkyGrid(
        light=l_ch, a=a_ch, b=b_ch, hue=hue_deg, saturation=sat_n, blue_hue=blue_hue,
        gradient=grad_mag, background=background, y=ys, upper=upper, has_depth=has_depth,
    )


def _blue_hour(grid: _SkyGrid) -> tuple[float, bool]:
    """Return support for darker blues and for a sky filling the frame."""
    if grid.has_depth:
        return 0.0, False
    sh = grid.light.shape[0]
    upper = grid.upper
    # In blue hour the zenith can be quite dark. Look for a wide band
    # which gets lighter towards the horizon before admitting dark blues.
    fading = (
        (grid.hue[upper] > 191.0) & (grid.hue[upper] < 237.0)
        & (grid.saturation[upper] > 0.25) & (grid.gradient[upper] < 0.027)
        & (grid.background[upper] > 0.8) & (grid.light[upper] < 55.0)
    )
    clear_zenith = False
    twilight = 0.0
    if fading.mean() > 0.5:
        mid = slice(round(sh * 0.15), round(sh * 0.23))
        rise = (
            (grid.light[mid] > grid.light[upper].mean(axis=0) + 4.0)
            & (grid.blue_hue[mid] > 0.75) & (grid.background[mid] > 0.8)
        )
        twilight = float(np.clip((rise.mean() - 0.3) / 0.30, 0.0, 1.0))
        # The sky may fill the frame, with no visible horizon. Look for
        # a smooth, saturated field getting lighter towards the ground.
        lower = slice(round(sh * 0.70), round(sh * 0.90))
        clear_zenith = bool(
            fading.mean() > 0.82 and (grid.saturation[upper] > 0.45).mean() > 0.7
            and (
                (grid.light[lower] > grid.light[upper].mean() + 2.0)
                & (grid.blue_hue[lower] > 0.8) & (grid.saturation[lower] > 0.28)
                & (grid.gradient[lower] < 0.027) & (grid.background[lower] > 0.88)
            ).mean() > 0.67
        )
        if clear_zenith:
            twilight = 1.0
    return twilight, clear_zenith


def _sky_colors(grid: _SkyGrid, twilight: float) -> tuple[FloatMask, FloatMask, bool]:
    """Combine blue, cloud and warm sky scores, retaining the blue channel for edge tests."""
    sh = grid.light.shape[0]
    upper = grid.upper
    smooth_score = (1.0 - smoothstep(grid.gradient, 0.035, 0.14)).astype(np.float32)
    # Keep the dusk exception to saturated blues, not grey roads.
    blue_light = smoothstep(grid.light, 34.0, 58.0)
    if twilight:
        low_light = smoothstep(grid.light, 14.0, 34.0)
        blue_light += (low_light - blue_light) * twilight * smoothstep(-grid.b, 15.0, 24.0)
    blue_sky = (
        np.maximum(smoothstep(-grid.b, 2.0, 18.0), grid.blue_hue * smoothstep(grid.saturation, 0.08, 0.30))
        * blue_light
        * (0.25 + 0.75 * smooth_score)
    )

    chroma = np.hypot(grid.a, grid.b)
    # A broad, neutral band can be a dim overcast sky. Do not relax the
    # brightness test for small patches of grey on buildings and clothing.
    cloud = (
        (chroma[upper] < 12.0)
        & (grid.light[upper] > 56.0) & (grid.light[upper] < 84.0)
        & (grid.gradient[upper] < 0.021)
        & (grid.background[upper] > 0.8)
    )
    spread = float(np.clip((cloud.mean() - 0.60) / 0.25, 0.0, 1.0))
    # In backlit landscapes the sky can shift from grey to gold above
    # the horizon. Require a broad, smooth transition over dark ground.
    middle = slice(round(sh * 0.13), round(sh * 0.24))
    warm_light = (
        (grid.b[middle] > grid.b[upper].mean(axis=0) + 10.0)
        & (grid.b[middle] > 10.0) & (grid.gradient[middle] < 0.035)
        & (grid.light[middle] > 58.0) & (grid.background[middle] > 0.83)
    )
    glow = bool(
        not grid.has_depth and warm_light.mean() > 0.38
        and (grid.gradient[upper] < 0.027).mean() > 0.72
        and ((grid.light[sh // 2:] < 40.0) & (grid.background[sh // 2:] > 0.90)).mean() > 0.46
    )
    overcast_sky = (
        smoothstep(grid.light, 68.0 - 16.0 * spread, 86.0 - 12.0 * spread)
        * (1.0 - smoothstep(chroma, 7.0, 18.0))
        * smooth_score
        * (1.0 - smoothstep(grid.y, 0.34, 0.60) if not grid.has_depth else 1.0 - smoothstep(grid.y, 0.26, 0.50))
    )

    sunset_sky = (
        smoothstep(grid.light, 50.0, 74.0)
        * smoothstep(grid.b, 6.0, 22.0)
        * (1.0 - smoothstep(grid.a, 34.0, 52.0))
        * smooth_score
        * (1.0 - smoothstep(grid.y, 0.22, 0.52))
    )

    color_sky = np.clip(np.maximum.reduce([blue_sky, overcast_sky * 0.88, sunset_sky * 0.85]), 0.0, 1.0)
    if glow:
        transition = (
            smoothstep(grid.light, 38.0, 62.0) * smooth_score
            * (1.0 - smoothstep(chroma, 26.0, 45.0)) * (1.0 - smoothstep(grid.y, 0.22, 0.46))
        )
        np.maximum(color_sky, transition * 0.85, out=color_sky)
    return color_sky, blue_sky, glow


def _suppress_sky_below_roofs(grid: _SkyGrid, raw_sky: FloatMask, blue_sky: FloatMask) -> None:
    """Reject bright reflections below a roof while allowing fine wires overhead."""
    sh, sw = raw_sky.shape
    # Count cumulative obstructions in each column, not just consecutive rows.
    occluded = np.cumsum(raw_sky < 0.22, axis=0, dtype=np.int32)
    max_overhead_gap = max(4, int(round(sh * 0.07)))
    above_horizon = (occluded <= max_overhead_gap).astype(np.float32)
    above_horizon = cv2.GaussianBlur(above_horizon, (0, 0), max(1.0, min(sw, sh) * 0.008))
    raw_sky *= np.clip(above_horizon * 1.35, 0.0, 1.0)
    if grid.has_depth:
        return

    # A wide jump back to saturated blue near the horizon can be the
    # edge of a reflective facade. A continuous roof is also an occluder
    # even if sky is visible in adjacent columns.
    step = max(2, round(sh * 0.025))
    barrier = np.zeros_like(raw_sky)
    darker_blue = (
        smoothstep(grid.b[:-step] - grid.b[step:], 4.0, 9.0)
        * (1.0 - smoothstep(grid.light[step:] - grid.light[:-step], 0.0, 3.5))
        * (blue_sky[:-step] > 0.50) * (blue_sky[step:] > 0.42)
    )
    barrier[step:] = darker_blue * smoothstep(grid.y[step:], 0.19, 0.30)
    roof = cv2.morphologyEx(
        (raw_sky < 0.18).astype(np.uint8), cv2.MORPH_OPEN,
        np.ones((max(3, round(sh * 0.032)), 1), dtype=np.uint8),
    )
    np.maximum(barrier, roof * smoothstep(grid.y, 0.16, 0.26), out=barrier)
    edge = cv2.blur(barrier, (max(3, round(sw * 0.025) | 1), 1))
    edge = smoothstep(edge, 0.18, 0.6)
    raw_sky *= 1.0 - np.maximum.accumulate(edge, axis=0)


def _blue_backdrop(grid: _SkyGrid) -> float:
    """Detect a smooth blue studio background continuing behind the shoulders."""
    sh = grid.light.shape[0]
    upper = grid.upper
    bottom = slice(round(sh * 0.68), round(sh * 0.95))
    visible = (grid.background[bottom] > 0.90) & (grid.background[upper].mean(axis=0) > 0.85)
    same = (
        visible & (grid.blue_hue[bottom] > 0.78) & (grid.saturation[bottom] > 0.15)
        & (grid.gradient[bottom] < 0.03) & (grid.blue_hue[upper].mean(axis=0) > 0.70)
        & (np.abs(grid.light[bottom] - grid.light[upper].mean(axis=0)) < 18.0)
        & (np.abs(grid.b[bottom] - grid.b[upper].mean(axis=0)) < 11.0)
    )
    uniform = np.count_nonzero(same) / max(np.count_nonzero(visible), visible.size * 0.15)
    return float(np.clip((uniform - 0.54) / 0.24, 0.0, 1.0))


def _sky_component_weights(
    likelihood: FloatMask,
    grid: _SkyGrid,
    blue: FloatMask,
    blue_core: NDArray[np.bool_],
    uniform_opening: NDArray[np.bool_],
    *,
    clear_zenith: bool,
) -> FloatMask:
    """A bright wall and a cloudy sky can have the same colour.

    Accept top-connected blue sky, or a distant band with a visible horizon.
    Measurements use the small analysis grid. Narrow overhead wires can link
    the sky on both sides, but are not filled into the final selection.
    """
    h, w = likelihood.shape
    candidate = (likelihood > 0.34).astype(np.uint8)
    top = candidate[:max(2, round(0.08 * h))]
    if not top.any():
        return np.zeros_like(likelihood)

    radius = max(1, round(min(h, w) * 0.012))
    kernel = np.ones((2 * radius + 1, 1), dtype=np.uint8)
    # Only bridge narrow, extended gaps (wires). A single accidental
    # connection over a roof would admit an entire reflected surface.
    closed = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    bridge = cv2.morphologyEx(closed - candidate, cv2.MORPH_OPEN, kernel.T)
    linked = candidate | bridge
    count, labels, stats, _ = cv2.connectedComponentsWithStats(linked, connectivity=4)
    first = top.argmax(axis=0)
    cols = np.arange(w)
    seeds = labels[first, cols]
    seeds[~top.any(axis=0)] = 0
    support = np.bincount(seeds, minlength=count)
    anchored = support[labels] > 0
    anchored[labels == 0] = False
    if grid.has_depth:
        # The input likelihood already gates by relative distance.
        kept = anchored.astype(np.float32)
    else:
        light, background = grid.light, grid.background
        areas = stats[:, cv2.CC_STAT_AREA].astype(np.float32)
        blue_pixels = np.bincount(labels[blue > 0.75], minlength=count)
        clear = smoothstep(blue_pixels / np.maximum(areas, 1.0), 0.01, 0.11)
        clear *= smoothstep(blue_pixels / (w * h), 0.00035, 0.0015)
        # Signs can touch the upper edge. Only a smooth open patch near
        # the top can anchor the rest of the blue component.
        band_labels = labels[:top.shape[0]]
        cores = np.bincount(band_labels[blue_core[:top.shape[0]]], minlength=count)
        top_blue = np.bincount(band_labels[blue[:top.shape[0]] > 0.75], minlength=count)
        sky_fraction = smoothstep(cores / np.maximum(top_blue, 1), 0.11, 0.38)
        clear *= np.maximum(
            sky_fraction,
            smoothstep(support / w, 0.36, 0.73) * smoothstep(blue_pixels / np.maximum(areas, 1), 0.1, 0.4),
        )
        uninterrupted = np.bincount(seeds[uniform_opening], minlength=count)
        smooth_top = smoothstep(uninterrupted / np.maximum(support, 1), 0.12, 0.56)
        clear *= np.maximum(smooth_top, smoothstep(sky_fraction, 0.75, 1.0) * (support < w * 0.3))

        # Ignore dark hair and clothes. Look for a sustained drop in
        # luminance underneath the same opening, beyond the subject.
        band = slice(round(h * 0.10), round(h * 0.62))
        below = (
            (background[band] > 0.90)
            & (light[band] < np.minimum(light[first, cols] - 18.0, 61.0))
            & (candidate[band] == 0)
        )
        edge = below.sum(axis=0) >= max(2, round(h * 0.08))
        horizon_cols = np.bincount(seeds[edge], minlength=count)
        horizon = smoothstep(horizon_cols / np.maximum(support, 1), 0.17, 0.40)
        # Small neutral highlights, e.g. ceiling lamps, lack a broad sky band.
        broad = smoothstep(areas / (w * h), 0.035, 0.085)
        broad *= smoothstep(support / w, 0.14, 0.36)
        # A surface repeated well below the putative horizon is often a
        # backdrop. Count only visible background, never the portrait itself.
        lower = slice(round(h * 0.66), round(h * 0.94))
        same = (
            (background[lower] > 0.90)
            & (np.abs(light[lower] - light[first, cols]) < 9.0)
            & (np.abs(blue[lower] - blue[first, cols]) < 0.3)
        )
        continuous = same.sum(axis=0) >= max(2, round(h * 0.105))
        repeated = np.bincount(seeds[continuous], minlength=count) / np.maximum(support, 1)
        wall = smoothstep(repeated, 0.16, 0.50)
        if not clear_zenith:
            clear *= 1.0 - wall * (1.0 - horizon)
        broad *= (1.0 - wall) * smooth_top
        # An unobstructed light band may end behind pale buildings or a
        # portrait instead of a dark horizon.
        ground = background[lower] > 0.90
        detail = np.count_nonzero(ground & (grid.gradient[lower] > 0.026)) / max(
            np.count_nonzero(ground), ground.size * 0.07,
        )
        texture = float(np.clip((detail - 0.40) / 0.20, 0.0, 1.0))
        horizon = np.maximum(horizon, smoothstep(uninterrupted / w, 0.25, 0.41) * texture)
        # A small blue opening can touch a sunlit building. Evidence from the
        # blue portion must not qualify the entire warm facade as sky.
        kept = np.maximum(clear[labels] * blue, (broad * horizon)[labels])
        kept *= anchored
    return cv2.GaussianBlur(kept.astype(np.float32, copy=False), (0, 0), max(1.2, min(w, h) * 0.009))


def _retain_sky_openings(
    grid: _SkyGrid,
    raw_sky: FloatMask,
    blue_sky: FloatMask,
    *,
    glow: bool,
    twilight: float,
    clear_zenith: bool,
) -> None:
    """Keep well supported openings and small gaps through foliage."""
    sh, sw = raw_sky.shape
    upper = grid.upper
    clear_blue = (
        smoothstep(-grid.b, 2.0, 11.0) * smoothstep(grid.blue_hue, 0.35, 0.8)
        * smoothstep(grid.saturation, 0.055, 0.16)
        * smoothstep(grid.light, 43.0 - 29.0 * twilight, 58.0 - 24.0 * twilight)
    )
    blue_core = (
        (clear_blue > 0.75) & (grid.gradient < 0.027)
        & ((grid.a < -3.5) | (grid.b < -21.0)) & (grid.hue < 221.0)
    )
    quiet = (
        (grid.gradient[upper] < 0.021) & (grid.background[upper] > 0.82)
        & ((grid.light[upper] > 58.0) | glow | (twilight > 0.0) | (blue_core[upper] & (grid.light[upper] > 48.0)))
        & (grid.saturation[upper] < (1.0 if twilight else 0.8))
    )
    keep = _sky_component_weights(
        raw_sky, grid, clear_blue, blue_core, quiet.mean(axis=0) > 0.66,
        clear_zenith=clear_zenith,
    )
    if not grid.has_depth and not clear_zenith:
        keep *= 1.0 - _blue_backdrop(grid)
    raw_sky *= np.clip(keep * 1.45, 0.0, 1.0)

    # Openings under a tree canopy are disconnected from the sky at the
    # frame edge. Only recover them if an actual blue opening is visible,
    # and only under textured vegetation of the upper background.
    anchor = blue_core & (raw_sky > 0.68) & (grid.y < 0.16)
    if not grid.has_depth and np.count_nonzero(anchor) > 0.001 * sw * sh:
        canopy = (grid.a < -4.0) & (grid.b > 4.0) & (grid.gradient > 0.045) & (grid.background > 0.85)
        leaves_above = np.cumsum(canopy, axis=0, dtype=np.float32)
        leaves_above = cv2.blur(leaves_above, (max(3, round(sw * 0.04) | 1), 1))
        similar = (
            smoothstep(grid.light - np.median(grid.light[anchor]), -12.0, -3.0)
            * (1.0 - smoothstep(np.abs(grid.hue - np.median(grid.hue[anchor])), 9.0, 16.0))
        )
        opening = blue_sky * grid.background * similar * clear_blue
        opening *= (1.0 - smoothstep(grid.y, 0.23, 0.34)) * smoothstep(leaves_above, sh * 0.008, sh * 0.03)
        np.maximum(raw_sky, opening, out=raw_sky)


def _estimate_sky_mask_full(
    source_u8: RGBImage,
    subject_matte: FloatMask | None,
    depth_map: FloatMask | None,
) -> FloatMask:
    """Estimate a clean, edge-aware sky mask from background, depth, color, and top-edge connectivity."""
    h, w = source_u8.shape[:2]
    max_side = max(h, w)
    scale = min(1.0, 512.0 / max(1, max_side))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small_u8 = (
        cv2.resize(source_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        if (sw, sh) != (w, h)
        else source_u8
    )

    if subject_matte is not None and subject_matte.shape == (h, w):
        subj_s = cv2.resize(subject_matte, (sw, sh), interpolation=cv2.INTER_AREA)
        bg_weight = np.clip(1.0 - subj_s, 0.0, 1.0).astype(np.float32)
    else:
        bg_weight = np.ones((sh, sw), dtype=np.float32)

    has_depth = depth_map is not None and depth_map.shape == (h, w)
    if has_depth and depth_map is not None:
        depth_s = cv2.resize(depth_map, (sw, sh), interpolation=cv2.INTER_AREA)
        # Depth Anything V2: 1=near, 0=far; real sky sits tightly in the farthest background band.
        far_weight = (1.0 - smoothstep(depth_s, 0.14, 0.38)).astype(np.float32)
    else:
        far_weight = np.ones((sh, sw), dtype=np.float32)

    grid = _sky_grid(small_u8, bg_weight, has_depth=has_depth)
    twilight, clear_zenith = _blue_hour(grid)
    color_sky, blue_sky, glow = _sky_colors(grid, twilight)
    vertical_prior = 1.0 if clear_zenith else 1.0 - smoothstep(grid.y, 0.35, 0.70)
    depth_gate = (0.08 + 0.92 * far_weight) if has_depth else far_weight
    raw_sky = (
        color_sky
        * bg_weight
        * depth_gate
        * (0.10 + 0.90 * vertical_prior)
    ).astype(np.float32)
    if not clear_zenith:
        _suppress_sky_below_roofs(grid, raw_sky, blue_sky)
    _retain_sky_openings(
        grid, raw_sky, blue_sky, glow=glow, twilight=twilight, clear_zenith=clear_zenith,
    )
    refined_s = _guided_refine(small_u8, raw_sky, radius_scale=1 / 140)
    refined_s = np.clip(refined_s * bg_weight, 0.0, 1.0).astype(np.float32)
    if (sw, sh) != (w, h):
        full = cv2.resize(refined_s, (w, h), interpolation=cv2.INTER_LINEAR)
        limit_sky_to_background(full, subject_matte)
        return full
    return refined_s
