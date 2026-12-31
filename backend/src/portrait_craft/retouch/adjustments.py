"""Apply the same tone, color, curve, dehaze, vignette, and detail adjustments in preview and export."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    DetailAdjustments,
    EditSettings,
    ToneCurvePoints,
)
from portrait_craft.core.luts import CubeLUT, apply_lut_float
from portrait_craft.core.precision import analysis_rgb8
from portrait_craft.retouch.backdrop import apply_backdrop_refinement, backdrop_is_active
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.pro_color import (
    apply_camera_calibration,
    apply_color_grading,
    apply_defringe,
    camera_calibration_is_active,
    color_grading_is_active,
    defringe_is_active,
)
from portrait_craft.retouch.relight import apply_low_frequency_relight, relight_is_active
from portrait_craft.retouch.restore import (
    apply_ai_restore,
    apply_face_restore,
    face_restore_is_active,
    restore_is_active,
)
from portrait_craft.retouch.tonal_math import (
    lab_to_rgb,
    lab_to_rgb_float,
    rgb_to_lab,
    rgb_to_lab_float,
    smoothstep,
)

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
    from portrait_craft.retouch.clothing import SemanticMatte
    from portrait_craft.retouch.liquify import DisplacementPatch
    from portrait_craft.retouch.local_masks import LocalMaskPreview

_NEUTRAL_COLOR = ColorAdjustments()
_NEUTRAL_DETAIL = DetailAdjustments()
_IDENTITY_CURVE: ToneCurvePoints = (0.0, 0.25, 0.5, 0.75, 1.0)
_CURVE_LUT_SIZE = 4096
_CURVE_LUT_X = np.linspace(0.0, 1.0, _CURVE_LUT_SIZE, dtype=np.float32)
_LIGHTNESS_GRID = np.linspace(0.0, 100.0, _CURVE_LUT_SIZE, dtype=np.float32)
_HUE_RANGES = {
    "red": (0, 31), "orange": (30, 31), "yellow": (59, 35), "green": (120, 55),
    "aqua": (180, 39), "blue": (226, 42), "purple": (276, 37), "magenta": (323, 39),
}


def _is_identity_curve(curve: ToneCurvePoints) -> bool:
    return all(abs(a - b) <= 1e-6 for a, b in zip(curve, _IDENTITY_CURVE, strict=True))


@lru_cache(maxsize=128)
def _pchip_curve_lut(curve: ToneCurvePoints) -> NDArray[np.float32] | None:
    """Build a C1 monotonic piecewise-cubic Hermite LUT over [0, 1] without overshoot."""
    if _is_identity_curve(curve):
        return None
    y = np.asarray(curve, dtype=np.float64)
    h = 0.25
    d = np.diff(y) / h
    m = np.zeros(5, dtype=np.float64)
    for k in range(1, 4):
        if d[k - 1] * d[k] > 0.0:
            m[k] = 2.0 * d[k - 1] * d[k] / (d[k - 1] + d[k])

    def _endpoint_slope(d0: float, d1: float) -> float:
        val = 1.5 * d0 - 0.5 * d1
        if val * d0 <= 0.0:
            return 0.0
        if d0 * d1 <= 0.0 and abs(val) > 3.0 * abs(d0):
            return 3.0 * d0
        return val

    m[0] = _endpoint_slope(d[0], d[1])
    m[4] = _endpoint_slope(d[3], d[2])

    x_grid = np.linspace(0.0, 1.0, _CURVE_LUT_SIZE, dtype=np.float64)
    seg = np.minimum(3, np.floor(x_grid / h).astype(np.int32))
    t = (x_grid - seg * h) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    y_lut = h00 * y[seg] + h10 * h * m[seg] + h01 * y[seg + 1] + h11 * h * m[seg + 1]
    return np.clip(y_lut, 0.0, 1.0).astype(np.float32)


def _apply_channel_curves(image: RGBImage, settings: ColorAdjustments) -> RGBImage:
    luts = (
        _pchip_curve_lut(settings.curve_red),
        _pchip_curve_lut(settings.curve_green),
        _pchip_curve_lut(settings.curve_blue),
    )
    if all(lut is None for lut in luts):
        return image
    if image.dtype == np.float32:
        out = image.copy()
        for ch, lut in enumerate(luts):
            if lut is not None:
                out[:, :, ch] = np.interp(out[:, :, ch], _CURVE_LUT_X, lut).astype(np.float32)
        return out
    out = image.copy()
    x_u8 = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    for ch, lut in enumerate(luts):
        if lut is not None:
            table_u8 = np.rint(np.interp(x_u8, _CURVE_LUT_X, lut) * 255.0).astype(np.uint8)
            out[:, :, ch] = table_u8[out[:, :, ch]]
    return out


@lru_cache(maxsize=128)
def _tone_lut(
    exposure: float,
    contrast: float,
    shadows: float,
    highlights: float,
    blacks: float,
    whites: float,
    black_point: float,
    white_point: float,
    gamma: float,
    curve: ToneCurvePoints,
) -> NDArray[np.float32]:
    """Precompute exact 1D tone transfer curve at 4096-point precision over L* in [0, 100]."""
    light = _LIGHTNESS_GRID
    level = light / np.float32(100.0)
    linear = np.where(level > 0.08, ((level + 0.16) / 1.16) ** 3, light / 903.3)
    exposed = linear * np.float32(2**exposure)
    level = np.where(exposed > 0.008856, 1.16 * np.cbrt(exposed) - 0.16, exposed * 9.033).astype(np.float32)
    # Keep the ordering of bright samples during an exposure push. A later
    # highlight or whites reduction can bring them back into display range.
    overflow = None
    if exposure > 0 and (highlights < 0 or whites < 0):
        overflow = np.maximum(level - 1.0, 0.0) * np.float32(2**contrast)
    np.minimum(level, 1.0, out=level)
    level = (level - np.float32(0.5)) * np.float32(2**contrast) + np.float32(0.5)
    # Anchor pure blacks (hair/pupils/rims) when lifting shadows; use `blacks` for black-point shifts.
    shadow_bell = smoothstep(level, 0.015, 0.14) * (np.float32(1.0) - smoothstep(level, 0.12, 0.68))
    shadow_delta = np.float32(0.32 * shadows) * shadow_bell
    if shadows < 0:
        # A strong cut can reverse the rising side of the shadow bell,
        # putting a light outline around deep blacks. Preserve at least
        # 15% of the incoming slope. Leave all unaffected LUT nodes exact.
        free_slope = np.float32(0.85) * level + shadow_delta
        shadow_delta += np.maximum.accumulate(free_slope) - free_slope
    level += shadow_delta
    level += np.float32(0.27 * highlights) * smoothstep(level, 0.37, 0.98)
    level += np.float32(0.17 * blacks) * (np.float32(1.0) - smoothstep(level, 0.0, 0.28))
    level += np.float32(0.17 * whites) * smoothstep(level, 0.71, 1.0)
    if overflow is not None:
        # Use only the headroom created by the recovery sliders. The bounded
        # shoulder leaves black/white points, gamma and user curves downstream.
        recovery = -0.27 * min(0.0, highlights) - 0.17 * min(0.0, whites)
        room = np.float32(min(recovery, 1.0 - float(level[-1])))
        if room > 0:
            level += room * overflow / (room + overflow)
    normalized = np.clip((level - black_point) / (white_point - black_point), 0.0, 1.0).astype(np.float32)
    normalized = np.power(normalized, np.float32(1.0 / gamma))
    lut = _pchip_curve_lut(curve)
    curved = normalized if lut is None else np.interp(normalized, _CURVE_LUT_X, lut).astype(np.float32)
    return (curved * np.float32(100.0)).astype(np.float32)


def lightness_before_tone(
    target: float, *, contrast: float, shadows: float, highlights: float, blacks: float, whites: float,
) -> float:
    """Find the post-exposure L* that produces a metered midtone with neutral curves."""
    lut = _tone_lut(
        0.0, contrast, shadows, highlights, blacks, whites, 0.0, 1.0, 1.0, _IDENTITY_CURVE,
    )
    return float(np.interp(target, lut, _LIGHTNESS_GRID))


def _adjust_tone(light: NDArray[np.float32], settings: ColorAdjustments) -> NDArray[np.float32]:
    lut = _tone_lut(
        settings.exposure,
        settings.contrast,
        settings.shadows,
        settings.highlights,
        settings.blacks,
        settings.whites,
        settings.black_point,
        settings.white_point,
        settings.gamma,
        settings.curve,
    )
    scaled = np.clip(
        light * np.float32((_CURVE_LUT_SIZE - 1) / 100.0),
        np.float32(0.0),
        np.float32(_CURVE_LUT_SIZE - 1),
    )
    fl = np.minimum(np.floor(scaled), np.float32(_CURVE_LUT_SIZE - 2))
    frac = scaled - fl
    idx = fl.astype(np.int32)
    base = lut[idx]
    return base + (lut[idx + 1] - base) * frac


def _adjust_hsl(image: RGBImage, settings: ColorAdjustments) -> RGBImage:
    scale = np.float32(1.0 if image.dtype == np.float32 else (1.0 / 255.0))
    hsl = cv2.cvtColor(
        image if image.dtype == np.float32 else (image.astype(np.float32) * scale),
        cv2.COLOR_RGB2HLS,
    )
    hue, light, saturation = hsl.transpose(2, 0, 1)
    if settings.hsl:
        original_hue = hue.copy()
        original_saturation = saturation.copy()
        chroma = smoothstep(original_saturation, 0.025, 0.18)
        for band_name, band in settings.hsl.items():
            center, width = _HUE_RANGES[band_name]
            distance = np.abs((original_hue - center + 180) % 360 - 180)
            influence = (np.float32(1.0) - smoothstep(distance, 0, width)) * chroma
            if band.saturation_limit < 1:
                influence *= np.float32(1.0) - smoothstep(
                    original_saturation, band.saturation_limit - 0.15, band.saturation_limit,
                )
            hue += influence * np.float32(band.hue)
            light += np.float32(0.32 * band.lightness) * influence
            saturation += np.float32(0.65 * band.saturation) * influence

    if settings.saturation or settings.vibrance:
        saturation *= np.float32(1.0 + settings.saturation) + np.float32(0.7 * settings.vibrance) * (
            np.float32(1.0) - saturation
        )
    if settings.hsl:
        np.mod(hue, np.float32(360.0), out=hue)
        np.clip(light, np.float32(0.0), np.float32(1.0), out=light)
    np.clip(saturation, np.float32(0.0), np.float32(1.0), out=saturation)
    rgb = cv2.cvtColor(hsl, cv2.COLOR_HLS2RGB)
    if image.dtype == np.float32:
        return rgb.astype(np.float32, copy=False)
    rgb *= np.float32(255.0)
    np.rint(rgb, out=rgb)
    return rgb.astype(np.uint8)


def _balance_lab(
    lab: NDArray[np.float32], graded_light: NDArray[np.float32], da: float, db: float,
) -> None:
    """Allow a neutralising correction on white fabric without tinting clipped highlights."""
    light, red, yellow = lab.transpose(2, 0, 1)
    weight = smoothstep(graded_light, 2, 22) * (1 - 0.50 * smoothstep(graded_light, 90, 100))
    length_sq = da * da + db * db
    if length_sq > 1e-10 and np.any(light > 91):
        # Use source lightness. Pulling the whites slider down doesn't bring
        # back colour information that was clipped in the original exposure.
        guard = smoothstep(light, 91, 99.5)
        guard *= 1 - smoothstep(red * red + yellow * yellow, 2**2, 9**2)
        # Project onto the requested direction in Lab. Stop at the point
        # closest to neutral, keeping the full shift on already coloured areas.
        neutral = -(da * red + db * yellow) / length_sq
        np.clip(neutral, 0, weight, out=neutral)
        weight -= guard * (weight - neutral)
    red += da * weight
    yellow += db * weight


def _adjust_color(image: RGBImage, settings: ColorAdjustments) -> RGBImage:
    if settings == _NEUTRAL_COLOR:
        return image

    floating = image.dtype == np.float32
    to_lab = rgb_to_lab_float if floating else rgb_to_lab
    from_lab = lab_to_rgb_float if floating else lab_to_rgb
    # Only mix in gamut compression when the photographer requests both
    # an exposure push and highlight recovery. Fade it in near zero.
    rolloff = max(0.0, min(1.0, settings.exposure * 6, -min(settings.highlights, settings.whites) * 8))
    output = np.empty_like(image)
    for top in range(0, image.shape[0], 192):
        tile = image[top : top + 192]
        lab = to_lab(tile)
        graded_light = _adjust_tone(lab[..., 0], settings)
        if settings.tint or settings.temperature:
            _balance_lab(lab, graded_light, 10 * settings.tint + 2.5 * settings.temperature, 20 * settings.temperature)
        lab[..., 0] = graded_light
        tile = from_lab(lab, highlight_rolloff=rolloff)
        if settings.hsl or settings.vibrance or settings.saturation:
            tile = _adjust_hsl(tile, settings)
        tile = _apply_channel_curves(tile, settings)
        output[top : top + 192] = tile
    return output


def estimate_atmospheric_light(image: RGBImage) -> tuple[float, float, float]:
    """Estimate portrait-safe atmospheric airlight RGB in [0, 1] from dark channel top pixels."""
    arr = image if image.dtype == np.float32 else (image.astype(np.float32) / 255.0)
    h, w = arr.shape[:2]
    max_side = max(h, w)
    if max_side > 256:
        scale = 256.0 / max_side
        small = cv2.resize(
            arr,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = arr
    dark = np.min(small, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dark_eroded = cv2.erode(dark, kernel)
    flat_dark = dark_eroded.ravel()
    flat_rgb = small.reshape(-1, 3)
    n_top = max(1, min(flat_dark.size, int(math.ceil(flat_dark.size * 0.003))))
    top_idx = np.argpartition(flat_dark, -n_top)[-n_top:]
    candidates = flat_rgb[top_idx]
    luma_rank = np.sum(candidates, axis=1)
    brightest = candidates[luma_rank >= np.percentile(luma_rank, 60)]
    if len(brightest) == 0:
        brightest = candidates
    raw = np.median(brightest, axis=0)
    clamped = np.clip(raw, 0.70, 0.98)
    mean_val = float(np.mean(clamped))
    balanced = (0.65 * clamped + 0.35 * mean_val).astype(np.float32)

    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_dh = get_builtin_micro_suite().predict_neural_dehaze(small.astype(np.float32))
    if nn_dh is not None:
        _, nn_air = nn_dh
        balanced = np.clip(0.52 * nn_air + 0.48 * balanced, 0.65, 0.99).astype(np.float32)
    return float(balanced[0]), float(balanced[1]), float(balanced[2])


def _apply_dehaze(
    rgb: RGBImage,
    dehaze_percent: float,
    *,
    atmospheric_light: tuple[float, float, float] | None = None,
    reference_size: tuple[int, int] | None = None,
    depth_map: NDArray[np.float32] | None = None,
) -> RGBImage:
    amount = float(np.clip(dehaze_percent / 100.0, -1.0, 1.0))
    if abs(amount) < 1e-4:
        return rgb
    floating = rgb.dtype == np.float32
    arr = rgb if floating else (rgb.astype(np.float32) / 255.0)
    air = np.array(
        atmospheric_light if atmospheric_light is not None else estimate_atmospheric_light(arr),
        dtype=np.float32,
    )
    h, w = arr.shape[:2]
    ref_w, ref_h = reference_size if reference_size is not None else (w, h)
    luma = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]).astype(np.float32)

    if amount > 0:
        norm = arr / np.maximum(air, 0.15)[None, None, :]
        dark = np.min(norm, axis=2)
        k_size = max(3, min(19, int(round(min(ref_w, ref_h) * 0.008)) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
        dark_eroded = cv2.erode(dark, kernel)
        omega = 0.68 * amount
        raw_t = np.clip(1.0 - omega * dark_eroded, 0.05, 1.0).astype(np.float32)
        has_valid_depth = depth_map is not None and depth_map.shape == (h, w) and np.all(np.isfinite(depth_map))
        if has_valid_depth and depth_map is not None:
            # Physical depth-coupled atmospheric scattering t(x) = exp(-beta * d(x)):
            # `depth_map` in [0, 1] has 1.0 = near subject, 0.0 = distant horizon/sky.
            far_dist = np.clip(1.0 - depth_map.astype(np.float32), 0.0, 1.0)
            t_depth = np.exp(-0.52 * amount * far_dist).astype(np.float32)
            raw_t = np.clip(0.72 * raw_t + 0.28 * (raw_t * t_depth + 0.14 * amount * (1.0 - far_dist)), 0.05, 1.0).astype(np.float32)

        # Fuse MIT NAFNet `pc_neural_dehaze_v1.onnx` transmission prior so near-camera white bridal gowns,
        # white shirts, and bright foreground props never turn muddy gray under 2009 Dark Channel Prior.
        from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

        nn_dh = get_builtin_micro_suite().predict_neural_dehaze(
            arr.astype(np.float32),
            depth_map.astype(np.float32) if (has_valid_depth and depth_map is not None) else None,
        )
        if nn_dh is not None:
            t_nn, _ = nn_dh
            t_nn_scaled = np.clip(1.0 - amount * (1.0 - t_nn), 0.08, 1.0).astype(np.float32)
            if has_valid_depth and depth_map is not None:
                near_white_w = smoothstep(depth_map.astype(np.float32), 0.58, 0.85) * smoothstep(dark_eroded, 0.62, 0.86)
                nn_mix = np.clip(0.42 + 0.46 * near_white_w, 0.42, 0.88).astype(np.float32)
                raw_t = np.clip(raw_t * (1.0 - nn_mix) + np.maximum(raw_t, t_nn_scaled) * nn_mix, 0.05, 1.0).astype(np.float32)
            else:
                raw_t = np.clip(0.58 * raw_t + 0.42 * t_nn_scaled, 0.05, 1.0).astype(np.float32)
        radius = max(8, min(32, k_size * 2))
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
            t_smooth = cv2.ximgproc.guidedFilter(
                guide=luma, src=raw_t, radius=radius, eps=1e-3,
            )
        else:
            t_smooth = cv2.GaussianBlur(raw_t, (0, 0), max(2.0, radius * 0.5))
        t_safe = np.maximum(t_smooth, 0.28).astype(np.float32)
        recovered = (arr - air[None, None, :]) / t_safe[:, :, None] + air[None, None, :]
        # Soft shadow toe & highlight protection to avoid crushed blacks or color clipping
        recovered = np.where(recovered < 0.06, 0.06 * np.tanh(np.maximum(0.0, recovered) / 0.06), recovered)
        recovered = np.clip(recovered, 0.0, 1.0)
        # Guard excessive saturation boost in portraits
        src_chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
        rec_chroma = np.max(recovered, axis=2) - np.min(recovered, axis=2)
        rec_luma = (
            0.2126 * recovered[:, :, 0]
            + 0.7152 * recovered[:, :, 1]
            + 0.0722 * recovered[:, :, 2]
        )[..., None]
        chroma_scale = np.minimum(1.0, (src_chroma * 1.38 + 0.04) / np.maximum(rec_chroma, 1e-4))[..., None]
        recovered = rec_luma + (recovered - rec_luma) * chroma_scale
        mix = 0.85 * amount
        out = np.clip(arr * (1.0 - mix) + recovered * mix, 0.0, 1.0).astype(np.float32)
    else:
        haze = (-amount) * 0.52
        sigma = max(4.0, min(48.0, min(ref_w, ref_h) * 0.02))
        glow = cv2.GaussianBlur(arr, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
        air_soft = np.maximum(air, 0.84)[None, None, :]
        veil = 0.65 * air_soft + 0.35 * glow
        out = np.clip(arr * (1.0 - haze * 0.65) + veil * (haze * 0.65), 0.0, 1.0).astype(np.float32)

    if floating:
        return out
    return np.rint(out * 255.0).astype(np.uint8)


def apply_vignette(
    rgb: RGBImage,
    settings: EditSettings,
    *,
    full_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> RGBImage:
    """Apply post-crop radial vignette centered on full framed canvas (ROI-consistent)."""
    amount = float(np.clip(settings.vignette_amount / 100.0, -1.0, 1.0))
    if abs(amount) < 1e-4:
        return rgb
    floating = rgb.dtype == np.float32
    h, w = rgb.shape[:2]
    fw, fh = full_size if full_size is not None else (w, h)
    ox, oy = origin

    cx = max(0.0, (fw - 1) * 0.5)
    cy = max(0.0, (fh - 1) * 0.5)
    rx = max(1.0, fw * 0.5)
    ry = max(1.0, fh * 0.5)

    xs = (ox + np.arange(w, dtype=np.float32))[None, :]
    ys = (oy + np.arange(h, dtype=np.float32))[:, None]
    dx2 = ((xs - cx) / rx) ** 2
    dy2 = ((ys - cy) / ry) ** 2

    midpoint = float(np.clip(settings.vignette_midpoint / 100.0, 0.0, 1.0))
    feather = float(np.clip(settings.vignette_feather / 100.0, 0.0, 1.0))
    r_mid = 0.18 + 0.72 * midpoint
    soft = 0.10 + 0.70 * feather
    # Geometry stays in framed coordinates when processing a crop.
    # Bound the radial field and gamma conversions to a strip.
    output = np.empty_like(rgb)
    for top in range(0, h, 128):
        rows = slice(top, top + 128)
        arr = rgb[rows] if floating else rgb[rows].astype(np.float32) / 255.0
        dist = np.sqrt(dx2 + dy2[rows]) / math.sqrt(2.0)
        weight = smoothstep(dist, r_mid - soft * 0.5, r_mid + soft * 0.5)
        if amount < 0:
            gain = np.power(2.0, amount * 2.4 * weight)[..., None]
            linear = np.power(np.clip(arr, 0.0, 1.0), 2.2) * gain
            out = np.power(np.clip(linear, 0.0, 1.0), 1.0 / 2.2)
        else:
            lift = (amount * 0.65 * weight)[..., None]
            out = np.clip(arr + (1.0 - arr) * lift, 0.0, 1.0)
        output[rows] = out if floating else np.rint(out * 255.0)
    return output


def solve_white_balance_for_patch(
    patch_rgb: NDArray[np.float32],
    base_color: ColorAdjustments,
) -> tuple[float, float]:
    """Solve (temperature, tint) in [-1, 1] that neutralizes the median color of `patch_rgb`."""
    if patch_rgb.ndim != 3 or patch_rgb.shape[2] != 3 or patch_rgb.size == 0:
        return float(base_color.temperature), float(base_color.tint)
    median_rgb = np.median(patch_rgb.reshape(-1, 3), axis=0).astype(np.float32)
    tiny = median_rgb.reshape(1, 1, 3)

    # First evaluate the sample without temperature/tint offset (preserving exposure/tone/curve/HSL)
    neutral_wb = base_color.model_copy(update={"temperature": 0.0, "tint": 0.0})
    graded = _adjust_color(tiny, neutral_wb) if neutral_wb != _NEUTRAL_COLOR else tiny
    lab = rgb_to_lab_float(graded)
    light = float(lab[0, 0, 0])
    a_val = float(lab[0, 0, 1])
    b_val = float(lab[0, 0, 2])
    weight = float(smoothstep(np.array([light], dtype=np.float32), 2.0, 22.0)[0]) * (
        1.0 - 0.50 * float(smoothstep(np.array([light], dtype=np.float32), 90.0, 100.0)[0])
    )
    eff_w = max(0.15, weight)
    temp = float(np.clip(-b_val / (20.0 * eff_w), -1.0, 1.0))
    tint = float(np.clip((-a_val / eff_w - 2.5 * temp) / 10.0, -1.0, 1.0))

    # Refine once if HSL or channel curves are active so the final output is neutral gray
    if base_color.hsl or base_color.vibrance or base_color.saturation or any(
        not _is_identity_curve(c) for c in (base_color.curve_red, base_color.curve_green, base_color.curve_blue)
    ):
        for _ in range(3):
            probe = base_color.model_copy(update={"temperature": temp, "tint": tint})
            probe_rgb = _adjust_color(tiny, probe)
            probe_lab = rgb_to_lab_float(probe_rgb)
            pa = float(probe_lab[0, 0, 1])
            pb = float(probe_lab[0, 0, 2])
            if abs(pa) < 0.2 and abs(pb) < 0.2:
                break
            temp = float(np.clip(temp - 0.7 * pb / (20.0 * eff_w), -1.0, 1.0))
            tint = float(np.clip(tint - 0.7 * (pa / eff_w + 2.5 * (-0.7 * pb / (20.0 * eff_w))) / 10.0, -1.0, 1.0))

    return round(temp, 4), round(tint, 4)


def _build_skin_protect_mask(
    faces: Sequence[AnalyzedFace] | None,
    shape: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
) -> NDArray[np.float32] | None:
    """Slice and union face skin masks (already excluding eyes, brows, lips) for the active tile."""
    if not faces:
        return None
    h, w = shape
    ox, oy = origin
    combined: NDArray[np.uint8] | None = None
    for face in faces:
        mask = face.skin_mask
        mh, mw = mask.shape[:2]
        if mh == h and mw == w and ox == 0 and oy == 0:
            crop = mask
        elif ox >= 0 and oy >= 0 and oy + h <= mh and ox + w <= mw:
            crop = mask[oy : oy + h, ox : ox + w]
        else:
            continue
        combined = crop.copy() if combined is None else np.maximum(combined, crop)
    if combined is None or not np.any(combined):
        return None
    return combined.astype(np.float32) * (1.0 / 255.0)


def _adjust_detail(
    image: RGBImage,
    settings: DetailAdjustments,
    *,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    skin_protect_mask: NDArray[np.float32] | None = None,
) -> RGBImage:
    if settings == _NEUTRAL_DETAIL:
        return image

    floating = image.dtype == np.float32
    lab = rgb_to_lab_float(image) if floating else rgb_to_lab(image)
    light = lab[:, :, 0].copy()
    ref_w, ref_h = reference_size if reference_size is not None else (image.shape[1], image.shape[0])
    # Scale spatial detail kernels smoothly across preview (1440px) vs full-res (4K–6K+) exports
    # so sharpening crispness and noise reduction match what the retoucher sees in preview.
    detail_scale = max(1.0, min(ref_h, ref_w) / 1200.0)
    if settings.noise_reduction:
        nr_amt = float(np.clip(settings.noise_reduction, 0.0, 1.0))
        nr_d = min(13, max(7, int(round(7.0 * (detail_scale ** 0.5))) | 1))
        nr_sigma_space = min(6.0, 2.0 * (detail_scale ** 0.65))
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
            # Edge-guided structure-preserving luminance + high-ISO color speckle denoising (zero plastic halo)
            l_01 = np.clip(light / 100.0, 0.0, 1.0).astype(np.float32)
            g_rad = min(9, max(2, int(round(2.6 * (detail_scale ** 0.60)))))
            g_eps = float((0.0022 + 0.0085 * nr_amt) ** 2)
            softened = np.clip(cv2.ximgproc.guidedFilter(l_01, l_01, g_rad, g_eps) * 100.0, 0.0, 100.0)
            c_rad = min(13, max(4, g_rad * 2))
            a_den = cv2.ximgproc.guidedFilter(l_01, lab[:, :, 1].astype(np.float32), c_rad, 0.0015)
            b_den = cv2.ximgproc.guidedFilter(l_01, lab[:, :, 2].astype(np.float32), c_rad, 0.0015)
            chroma_mix = min(0.85, nr_amt * 0.85)
            lab[:, :, 1] = lab[:, :, 1] + chroma_mix * (a_den - lab[:, :, 1])
            lab[:, :, 2] = lab[:, :, 2] + chroma_mix * (b_den - lab[:, :, 2])
        else:
            softened = cv2.bilateralFilter(light, nr_d, 5.5, nr_sigma_space)
        light += nr_amt * (softened - light)
    if settings.clarity:
        radius = max(2.0, min(ref_h, ref_w) * 0.004)
        local = cv2.GaussianBlur(light, (0, 0), radius)
        clarity_delta = settings.clarity * 0.55 * np.clip(light - local, -15.0, 15.0)
        if settings.clarity > 0 and skin_protect_mask is not None:
            # Protect smooth facial skin from harsh positive clarity while preserving negative soft-glow.
            clarity_delta = clarity_delta * (1.0 - 0.60 * np.clip(skin_protect_mask, 0.0, 1.0))
        light += clarity_delta
    if settings.sharpening:
        sharpen_sigma = min(3.2, 0.95 * (detail_scale ** 0.72))
        soft = cv2.GaussianBlur(light, (0, 0), sharpen_sigma)
        fine = np.clip(light - soft, -7, 7)
        edge_gate = smoothstep(np.abs(fine), 0.35, 2.0)
        if skin_protect_mask is not None:
            # Suppress micro-pore sharpening over AI-segmented facial skin (keeping velvety softness)
            # while applying full crispness to eyes, brows, lashes, lips, hair, and macro edges.
            skin_damp = 1.0 - 0.78 * np.clip(skin_protect_mask, 0.0, 1.0)
            macro_edge = smoothstep(np.abs(fine), 3.2, 6.2)
            edge_gate = edge_gate * np.maximum(skin_damp, macro_edge * 0.65)
        light += settings.sharpening * fine * edge_gate
    if settings.grain:
        # Anchor grain texture to a canonical 1440px reference grid so full-res (4K-6K) exports
        # preserve the exact physical grain size and visual density seen in preview & 1:1 ROI.
        max_ref = max(ref_w, ref_h)
        if max_ref > 1440:
            g_scale = 1440.0 / float(max_ref)
            gw = max(1, round(ref_w * g_scale))
            gh = max(1, round(ref_h * g_scale))
            base_grain = np.random.default_rng(42).standard_normal((gh, gw), dtype=np.float32)
            full_grain = cv2.resize(base_grain, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
            std = float(full_grain.std())
            if std > 1e-4:
                full_grain = full_grain * (1.0 / std)
        else:
            full_grain = np.random.default_rng(42).standard_normal((ref_h, ref_w), dtype=np.float32)
        if reference_size is not None and (ref_w, ref_h) != (image.shape[1], image.shape[0]):
            ox, oy = origin
            grain = full_grain[oy : oy + image.shape[0], ox : ox + image.shape[1]]
        else:
            grain = full_grain
        light += grain * (settings.grain * 2.4)
    lab[:, :, 0] = np.clip(light, 0, 100)
    return lab_to_rgb_float(lab) if floating else lab_to_rgb(lab)


def _mix_subject_background(
    graded: RGBImage,
    matte: NDArray[np.float32],
    settings: EditSettings,
    sign_probability: NDArray[np.float32] | None,
    *,
    reuse_graded: bool,
) -> RGBImage:
    """Blend matching bands while retaining the unmodified analysis source."""
    output = graded if reuse_graded else np.empty_like(graded)
    floating = graded.dtype == np.float32
    # Preserve the photographer's exposure, tint and tone controls on
    # signs. Only the background cooling is suppressed, with a soft onset.
    no_cooling = (
        settings.background.model_copy(update={"temperature": 0.0})
        if sign_probability is not None else None
    )
    strength = min(1.0, max(0.0, (-settings.background.temperature - 0.02) / 0.06))
    for top in range(0, graded.shape[0], 192):
        rows = slice(top, top + 192)
        tile = graded[rows]
        fg = _adjust_color(tile, settings.subject)
        bg = _adjust_color(tile, settings.background)
        if sign_probability is not None and no_cooling is not None:
            signs = sign_probability[rows]
            if np.any(signs > 0.15):
                weight = smoothstep(signs, 0.15, 0.55)[:, :, None] * strength
                protected = bg * (1.0 - weight) + _adjust_color(tile, no_cooling) * weight
                bg = protected if floating else np.rint(protected).astype(np.uint8)
        alpha = matte[rows, :, None]
        mixed = fg * alpha + bg * (1 - alpha)
        output[rows] = mixed if floating else np.rint(mixed).astype(np.uint8)
    return output


def _adjust_clothing(
    rgb: RGBImage,
    settings: ColorAdjustments,
    matte: NDArray[np.float32] | None,
) -> RGBImage:
    if matte is None or not np.any(matte):
        return rgb
    if matte.shape != rgb.shape[:2] or not np.all(np.isfinite(matte)):
        raise ValueError("Clothing matte must be finite and match the source dimensions.")
    output = rgb.copy()
    for top in range(0, rgb.shape[0], 192):
        tile = rgb[top : top + 192]
        alpha = np.clip(matte[top : top + 192, :, None], 0, 1)
        adjusted = _adjust_color(tile, settings)
        mixed = adjusted * alpha + tile * (1 - alpha)
        output[top : top + 192] = (
            mixed if rgb.dtype == np.float32 else np.rint(mixed).astype(np.uint8)
        )
    return output


def _blur_background(
    rgb: RGBImage,
    matte: NDArray[np.float32],
    amount: float,
    *,
    reference_size: tuple[int, int] | None = None,
) -> RGBImage:
    """Blur overlapping tiles without allocating a full-size second image."""
    if matte.shape != rgb.shape[:2] or not np.all(np.isfinite(matte)):
        raise ValueError("Person matte must be finite and match the source dimensions.")
    height, width = rgb.shape[:2]
    ref_w, ref_h = reference_size if reference_size is not None else (width, height)
    sigma = min(80.0, max(0.35, min(ref_h, ref_w) * 0.015 * amount))
    padding = max(8, int(np.ceil(sigma * 3.5)))
    output = rgb.copy()
    for top in range(0, height, 384):
        bottom = min(height, top + 384)
        pad_top, pad_bottom = max(0, top - padding), min(height, bottom + padding)
        for left in range(0, width, 384):
            right = min(width, left + 384)
            pad_left, pad_right = max(0, left - padding), min(width, right + padding)
            padded = rgb[pad_top:pad_bottom, pad_left:pad_right]
            blurred = cv2.GaussianBlur(
                padded, (0, 0), sigmaX=sigma, sigmaY=sigma,
                borderType=cv2.BORDER_REFLECT101,
            )
            y, x = top - pad_top, left - pad_left
            tile = padded[y : y + bottom - top, x : x + right - left]
            blur_tile = blurred[y : y + bottom - top, x : x + right - left]
            alpha = np.clip(matte[top:bottom, left:right, None], 0, 1)
            mixed = tile * alpha + blur_tile * (1 - alpha)
            output[top:bottom, left:right] = (
                mixed if rgb.dtype == np.float32 else np.rint(mixed).astype(np.uint8)
            )
    return output


def _disc_aperture_kernel(sigma: float) -> NDArray[np.float32]:
    """Build a normalized soft-edged circular optical aperture disc kernel bounded to radius <= 1.65*sigma."""
    radius = max(1.0, float(sigma) * 1.45)
    half = max(1, min(15, int(np.ceil(radius + 0.75))))
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    dist = np.hypot(xx, yy)
    # Anti-aliased circular aperture disc with slight spherical aberration edge softness
    disc = np.clip(radius + 0.55 - dist, 0.0, 1.0).astype(np.float32)
    total = float(disc.sum())
    if total <= 1e-6:
        out = np.zeros((3, 3), dtype=np.float32)
        out[1, 1] = 1.0
        return out
    return (disc / total).astype(np.float32)


def _blur_background_depth_3d(
    rgb: RGBImage,
    matte: NDArray[np.float32],
    depth_map: NDArray[np.float32],
    amount: float,
    *,
    focal_plane: float = 0.78,
    auto_focus: bool = True,
    aperture: float = 0.65,
    reference_size: tuple[int, int] | None = None,
    focal_depth_override: float | None = None,
) -> RGBImage:
    """Progressive 3D optical bokeh with focal plane control and foreground anti-bleed."""
    if matte.shape != rgb.shape[:2] or depth_map.shape != rgb.shape[:2]:
        raise ValueError("Person matte and depth map must match the source dimensions.")
    if not np.all(np.isfinite(matte)) or not np.all(np.isfinite(depth_map)):
        raise ValueError("Person matte and depth map must contain finite values.")

    height, width = rgb.shape[:2]
    ref_w, ref_h = reference_size if reference_size is not None else (width, height)
    max_sigma = min(80.0, max(1.2, min(ref_h, ref_w) * 0.018 * amount))
    sigmas = (
        0.0,
        max(0.6, max_sigma * 0.22),
        max(1.0, max_sigma * 0.45),
        max(1.5, max_sigma * 0.72),
        max(2.0, max_sigma),
    )

    if focal_depth_override is not None:
        focal = float(np.clip(focal_depth_override, 0.0, 1.0))
    elif auto_focus and np.any(matte >= 0.65):
        focal = float(np.median(depth_map[matte >= 0.65]))
    else:
        focal = float(np.clip(focal_plane, 0.0, 1.0))

    rear_diff = np.maximum(0.0, focal - depth_map) / max(0.18, focal)
    front_diff = (
        np.maximum(0.0, depth_map - focal - 0.14) / max(0.20, 1.0 - focal)
    ) * 0.45
    aperture_gain = 0.55 + 1.15 * float(np.clip(aperture, 0.0, 1.0))
    raw_coc = np.clip(np.maximum(rear_diff, front_diff) * aperture_gain, 0.0, 1.0).astype(np.float32)
    coc_sigma = max(1.2, min(4.8, min(ref_w, ref_h) * 0.0016))
    raw_coc = cv2.GaussianBlur(raw_coc, (0, 0), coc_sigma)

    matte_clipped = np.clip(matte, 0.0, 1.0).astype(np.float32)
    bg_support = np.clip(1.0 - matte_clipped, 0.0, 1.0)
    coc = raw_coc * bg_support
    level_map = np.clip(coc * 4.0, 0.0, 4.0)

    padding = max(10, int(np.ceil(max_sigma * 3.5)))
    floating = rgb.dtype == np.float32
    output = rgb.copy()

    for top in range(0, height, 384):
        bottom = min(height, top + 384)
        pad_top, pad_bottom = max(0, top - padding), min(height, bottom + padding)
        for left in range(0, width, 384):
            right = min(width, left + 384)
            pad_left, pad_right = max(0, left - padding), min(width, right + padding)

            y0, x0 = top - pad_top, left - pad_left
            th, tw = bottom - top, right - left
            tile_matte = matte_clipped[top:bottom, left:right]
            if float(tile_matte.min()) >= 0.999:
                continue

            padded_rgb = rgb[pad_top:pad_bottom, pad_left:pad_right].astype(np.float32)
            rgb_scale = np.float32(1.0) if floating else np.float32(255.0)
            norm_rgb = np.clip(padded_rgb / rgb_scale, 0.0, 1.0)
            # Operate in physical linear light (gamma 2.2) with circular disc aperture kernels for true bokeh highlights
            lin_rgb = np.power(norm_rgb, np.float32(2.2))
            lin_luma = 0.2126 * lin_rgb[:, :, 0] + 0.7152 * lin_rgb[:, :, 1] + 0.0722 * lin_rgb[:, :, 2]
            spec_boost = (1.0 + (0.28 * float(np.clip(amount, 0.0, 1.0))) * smoothstep(lin_luma, 0.62, 0.96))[:, :, None]
            padded_w = np.clip(1.0 - matte_clipped[pad_top:pad_bottom, pad_left:pad_right], 0.02, 1.0)
            eff_w = (padded_w[:, :, None] * spec_boost).astype(np.float32)
            weighted_src = lin_rgb * eff_w

            levels: list[NDArray[np.float32]] = [
                padded_rgb[y0 : y0 + th, x0 : x0 + tw],
            ]
            ph, pw = padded_rgb.shape[:2]
            for sig in sigmas[1:]:
                if sig > 9.0 and min(ph, pw) >= 96:
                    scale = max(0.22, min(1.0, 7.5 / sig))
                    sw, sh = max(16, round(pw * scale)), max(16, round(ph * scale))
                    kern = _disc_aperture_kernel(sig * scale)
                    small_num = cv2.filter2D(
                        cv2.resize(weighted_src, (sw, sh), interpolation=cv2.INTER_AREA),
                        cv2.CV_32F,
                        kern,
                        borderType=cv2.BORDER_REFLECT101,
                    )
                    small_den = cv2.filter2D(
                        cv2.resize(eff_w, (sw, sh), interpolation=cv2.INTER_AREA),
                        cv2.CV_32F,
                        kern,
                        borderType=cv2.BORDER_REFLECT101,
                    )
                    if small_den.ndim == 2:
                        small_den = small_den[:, :, None]
                    small_lin = np.clip(small_num / np.maximum(small_den, 1e-4), 0.0, 1.0)
                    lin_up = cv2.resize(small_lin, (pw, ph), interpolation=cv2.INTER_LINEAR)
                else:
                    kern = _disc_aperture_kernel(sig)
                    num = cv2.filter2D(
                        weighted_src, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT101,
                    )
                    den = cv2.filter2D(
                        eff_w, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT101,
                    )
                    if den.ndim == 2:
                        den = den[:, :, None]
                    lin_up = np.clip(num / np.maximum(den, 1e-4), 0.0, 1.0)
                norm = np.power(np.clip(lin_up[y0 : y0 + th, x0 : x0 + tw], 0.0, 1.0), np.float32(1.0 / 2.2)) * rgb_scale
                levels.append(norm)

            tile_lvl = level_map[top:bottom, left:right]
            idx_low = np.minimum(3, np.floor(tile_lvl).astype(np.int32))
            frac = (tile_lvl - idx_low)[:, :, None]
            stack = np.stack(levels, axis=0)
            yy, xx = np.ogrid[:th, :tw]
            blur_tile = stack[idx_low, yy, xx] * (1.0 - frac) + stack[idx_low + 1, yy, xx] * frac

            src_tile = levels[0]
            alpha = tile_matte[:, :, None]
            mixed = src_tile * alpha + blur_tile * (1.0 - alpha)
            output[top:bottom, left:right] = (
                mixed if floating else np.rint(np.clip(mixed, 0.0, 255.0)).astype(np.uint8)
            )
    return output


def _apply_adjustment_array(
    rgb: np.ndarray,
    settings: EditSettings,
    subject_matte: Callable[[RGBImage], NDArray[np.float32]],
    clothing_matte: Callable[[RGBImage], NDArray[np.float32] | None] | None,
    lut: CubeLUT | None,
    *,
    depth_map: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    surface_normals: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    vision_suite: HeavyAIVisionSuite | None = None,
    faces: Sequence[AnalyzedFace] | None = None,
    full_source_u8: RGBImage | None = None,
    displacement: DisplacementPatch | None = None,
    scene_source_fn: Callable[[], RGBImage] | None = None,
    source_faces: Sequence[AnalyzedFace] | None = None,
    local_preview: LocalMaskPreview | None = None,
    source_sha256: str | None = None,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    atmospheric_light: tuple[float, float, float] | None = None,
    apply_post_crop_vignette: bool = True,
    skip_restore: bool = False,
    parsed_by_face: dict[int, tuple[tuple[int, int, int, int], Any]] | None = None,
    semantic_matte_fn: Callable[[RGBImage], SemanticMatte | None] | None = None,
    subject_matte_full: NDArray[np.float32] | None = None,
    depth_map_full_fn: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
) -> np.ndarray:
    working = rgb
    # 1. Pre-grade AI tiled restoration (denoise/deblur) & source-only face detail enhancement
    if not skip_restore and restore_is_active(settings.restore):
        working, _ = apply_ai_restore(
            working,
            settings.restore,
            vision_suite=vision_suite,
        )
    if face_restore_is_active(settings.restore) and faces:
        working, _ = apply_face_restore(
            working,
            settings.restore,
            faces,
            # Use source-detail enhancement only. Never synthesize a replacement face.
            vision_suite=None,
            origin=origin,
            full_source_u8=full_source_u8,
            parsed_by_face=parsed_by_face,
            protect_strokes=settings.mask_corrections.protect,
            displacement=displacement,
        )

    # 2. Optical defringe (high-contrast edge CA removal) & Camera Calibration (front of color pipeline)
    if defringe_is_active(settings.defringe):
        working = apply_defringe(working, settings.defringe, reference_size=reference_size)
    if camera_calibration_is_active(settings.camera_calibration):
        working = apply_camera_calibration(working, settings.camera_calibration)

    graded = _adjust_color(working, settings.color)
    if color_grading_is_active(settings.color_grading):
        graded = apply_color_grading(graded, settings.color_grading)
    matte: NDArray[np.float32] | None = None
    resolved_depth: NDArray[np.float32] | None = None
    analysis_view: RGBImage | None = None

    from portrait_craft.retouch.local_masks import (
        apply_local_adjustments,
        local_layers_need_semantic_context,
        local_layers_need_sky,
        local_layers_need_subject_matte,
    )
    from portrait_craft.retouch.semantic_masks import SemanticMaskContext

    preview_id = local_preview.layer_id if local_preview else None
    local_semantics = local_layers_need_semantic_context(settings.local_adjustments, preview_layer_id=preview_id)
    protect_signs = settings.background.temperature < -0.02 and vision_suite is not None
    semantic_ctx: SemanticMaskContext | None = None
    post_geometry = displacement is not None and full_source_u8 is not None

    def analysis() -> RGBImage:
        nonlocal analysis_view
        if analysis_view is None:
            if post_geometry and semantic_ctx is not None and reference_size is None:
                analysis_view = semantic_ctx.scene_source
            if analysis_view is None:
                analysis_view = analysis_rgb8(working)
        return analysis_view

    if local_semantics or protect_signs or post_geometry:
        canvas_wh = (working.shape[1], working.shape[0])
        semantic_ctx = SemanticMaskContext(
            full_size=reference_size or canvas_wh,
            origin=origin,
            crop_size=canvas_wh if reference_size is not None else None,
            full_source_u8=full_source_u8 if full_source_u8 is not None else analysis(),
            scene_source_fn=scene_source_fn,
            clothing_matte_fn=semantic_matte_fn,
            depth_map_fn=depth_map_full_fn or depth_map,
            faces=source_faces if source_faces is not None else faces,
            face_displacement=displacement if full_source_u8 is not None else None,
            vision_suite=vision_suite,
            parsed_by_face=parsed_by_face,
            source_sha256=source_sha256,
        )

    if settings.subject != _NEUTRAL_COLOR or settings.background != _NEUTRAL_COLOR:
        matte = subject_matte(analysis())
        # Keep white signs neutral when cooling the background.
        sign_probability = None
        if protect_signs and semantic_ctx is not None:
            sign_full = semantic_ctx.predict_signboard(
                keep_sky=local_layers_need_sky(settings.local_adjustments, preview_layer_id=preview_id),
            )
            if sign_full is not None and float(sign_full.max()) > 0.15:
                ch_h, ch_w = working.shape[:2]
                ox, oy = origin
                if (
                    ox >= 0
                    and oy >= 0
                    and oy + ch_h <= sign_full.shape[0]
                    and ox + ch_w <= sign_full.shape[1]
                    and (reference_size is None or (sign_full.shape[1], sign_full.shape[0]) == reference_size)
                ):
                    sign_probability = sign_full[oy : oy + ch_h, ox : ox + ch_w]
                else:
                    sign_probability = cv2.resize(sign_full, (ch_w, ch_h), interpolation=cv2.INTER_LINEAR)
            del sign_full
        graded = _mix_subject_background(
            graded, matte, settings, sign_probability, reuse_graded=graded is not working,
        )
        del sign_probability
    if settings.clothing != _NEUTRAL_COLOR and clothing_matte is not None:
        graded = _adjust_clothing(graded, settings.clothing, clothing_matte(analysis()))
    if settings.lut is not None and settings.lut.strength > 0:
        if lut is None:
            raise ValueError("A validated 3D LUT is required for the selected creative look.")
        if working.dtype == np.float32:
            graded = apply_lut_float(graded, lut, settings.lut.strength)
        else:
            graded = np.rint(
                apply_lut_float(graded.astype(np.float32) / 255, lut, settings.lut.strength) * 255
            ).astype(np.uint8)
    if backdrop_is_active(settings.backdrop):
        if matte is None:
            matte = subject_matte(analysis())
        from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter

        bd_inpainter = OptionalOnnxLamaInpainter(vision_suite=vision_suite) if vision_suite is not None else None
        graded = apply_backdrop_refinement(
            graded,
            matte,
            settings.backdrop,
            reference_size=reference_size,
            origin=origin,
            inpainter=bd_inpainter,
            full_source_u8=full_source_u8,
            full_subject_matte=subject_matte_full,
        )
    if settings.background_blur > 0:
        if matte is None:
            matte = subject_matte(analysis())
        if settings.background_blur_mode == "depth_3d" and depth_map is not None:
            resolved_depth = depth_map(analysis())
        if resolved_depth is not None and resolved_depth.shape == graded.shape[:2]:
            focal_override: float | None = None
            if (
                settings.depth_auto_focus
                and reference_size is not None
                and reference_size != (graded.shape[1], graded.shape[0])
                and subject_matte_full is not None
                and depth_map_full_fn is not None
            ):
                full_depth = depth_map_full_fn(full_source_u8 if full_source_u8 is not None else analysis())
                if (
                    full_depth is not None
                    and full_depth.shape == subject_matte_full.shape
                    and np.any(subject_matte_full >= 0.65)
                ):
                    focal_override = float(np.median(full_depth[subject_matte_full >= 0.65]))
            graded = _blur_background_depth_3d(
                graded,
                matte,
                resolved_depth,
                settings.background_blur,
                focal_plane=settings.depth_focal_plane,
                auto_focus=settings.depth_auto_focus,
                aperture=settings.depth_aperture,
                reference_size=reference_size,
                focal_depth_override=focal_override,
            )
        else:
            graded = _blur_background(
                graded,
                matte,
                settings.background_blur,
                reference_size=reference_size,
            )
    if abs(settings.dehaze) > 1e-4:
        if resolved_depth is None and depth_map is not None:
            resolved_depth = depth_map(analysis())
        graded = _apply_dehaze(
            graded,
            settings.dehaze,
            atmospheric_light=atmospheric_light,
            reference_size=reference_size,
            depth_map=resolved_depth if (resolved_depth is not None and resolved_depth.shape == graded.shape[:2]) else None,
        )

    if relight_is_active(settings.relight):
        if matte is None:
            matte = subject_matte(analysis())
        if resolved_depth is None and depth_map is not None:
            resolved_depth = depth_map(analysis())
        normals = surface_normals(analysis()) if surface_normals is not None else None
        face_boxes = [face.bounds for face in faces] if faces else None
        graded = apply_low_frequency_relight(
            graded,
            settings.relight,
            subject_matte=matte,
            depth_map=resolved_depth,
            surface_normals=normals,
            face_boxes=face_boxes,
            reference_size=reference_size,
            origin=origin,
        )

    skin_protect_mask = (
        _build_skin_protect_mask(faces, graded.shape[:2], origin=origin)
        if faces and (settings.detail.sharpening > 0 or settings.detail.clarity > 0)
        else None
    )
    detailed = _adjust_detail(
        graded,
        settings.detail,
        reference_size=reference_size,
        origin=origin,
        skin_protect_mask=skin_protect_mask,
    )
    if local_layers_need_subject_matte(settings.local_adjustments, preview_layer_id=preview_id) and matte is None:
        matte = subject_matte(analysis())

    if local_semantics and semantic_ctx is not None:
        full_shape = semantic_ctx.full_size[::-1]
        semantic_ctx.subject_matte_crop = matte
        semantic_ctx.subject_matte_full = subject_matte_full
        if subject_matte_full is None and matte is not None and matte.shape == full_shape:
            semantic_ctx.subject_matte_full = matte
        if resolved_depth is not None and resolved_depth.shape == full_shape:
            semantic_ctx.depth_map_full = resolved_depth

    localized = apply_local_adjustments(
        detailed,
        settings.local_adjustments,
        full_size=reference_size,
        origin=origin,
        subject_matte=matte,
        semantic_ctx=semantic_ctx if local_semantics else None,
        preview=local_preview,
        atmospheric_light=atmospheric_light,
    )
    if apply_post_crop_vignette and abs(settings.vignette_amount) > 1e-4:
        return apply_vignette(localized, settings, full_size=reference_size, origin=origin)
    return localized


def _is_neutral(
    settings: EditSettings,
    *,
    include_vignette: bool = True,
    include_restore: bool = True,
) -> bool:
    return (
        settings.color == settings.subject == settings.background == settings.clothing == _NEUTRAL_COLOR
        and not color_grading_is_active(settings.color_grading)
        and not camera_calibration_is_active(settings.camera_calibration)
        and not defringe_is_active(settings.defringe)
        and not backdrop_is_active(settings.backdrop)
        and settings.background_blur == 0
        and (settings.lut is None or settings.lut.strength == 0)
        and settings.detail == _NEUTRAL_DETAIL
        and not relight_is_active(settings.relight)
        and (not include_restore or not restore_is_active(settings.restore))
        and not face_restore_is_active(settings.restore)
        and abs(settings.dehaze) <= 1e-4
        and (not include_vignette or abs(settings.vignette_amount) <= 1e-4)
        and not settings.local_adjustments
    )


def apply_adjustments(
    image: Image.Image,
    settings: EditSettings,
    subject_matte: Callable[[RGBImage], NDArray[np.float32]],
    *,
    clothing_matte: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    depth_map: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    surface_normals: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    vision_suite: HeavyAIVisionSuite | None = None,
    faces: Sequence[AnalyzedFace] | None = None,
    source_sha256: str | None = None,
    lut: CubeLUT | None = None,
    atmospheric_light: tuple[float, float, float] | None = None,
    apply_post_crop_vignette: bool = True,
    skip_restore: bool = False,
    parsed_by_face: dict[int, tuple[tuple[int, int, int, int], Any]] | None = None,
    semantic_matte_fn: Callable[[RGBImage], SemanticMatte | None] | None = None,
    subject_matte_full: NDArray[np.float32] | None = None,
    depth_map_full_fn: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
) -> Image.Image:
    if _is_neutral(settings, include_vignette=apply_post_crop_vignette, include_restore=not skip_restore):
        return image
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return Image.fromarray(
        _apply_adjustment_array(
            rgb,
            settings,
            subject_matte,
            clothing_matte,
            lut,
            depth_map=depth_map,
            surface_normals=surface_normals,
            vision_suite=vision_suite,
            faces=faces,
            source_sha256=source_sha256,
            atmospheric_light=atmospheric_light,
            apply_post_crop_vignette=apply_post_crop_vignette,
            skip_restore=skip_restore,
            parsed_by_face=parsed_by_face,
            semantic_matte_fn=semantic_matte_fn,
            subject_matte_full=subject_matte_full,
            depth_map_full_fn=depth_map_full_fn,
        )
    )


def apply_adjustments_float(
    image: NDArray[np.float32],
    settings: EditSettings,
    subject_matte: Callable[[RGBImage], NDArray[np.float32]],
    *,
    clothing_matte: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    depth_map: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    surface_normals: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    vision_suite: HeavyAIVisionSuite | None = None,
    faces: Sequence[AnalyzedFace] | None = None,
    full_source_u8: RGBImage | None = None,
    displacement: DisplacementPatch | None = None,
    scene_source_fn: Callable[[], RGBImage] | None = None,
    source_faces: Sequence[AnalyzedFace] | None = None,
    local_preview: LocalMaskPreview | None = None,
    source_sha256: str | None = None,
    lut: CubeLUT | None = None,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    atmospheric_light: tuple[float, float, float] | None = None,
    apply_post_crop_vignette: bool = True,
    skip_restore: bool = False,
    parsed_by_face: dict[int, tuple[tuple[int, int, int, int], Any]] | None = None,
    semantic_matte_fn: Callable[[RGBImage], SemanticMatte | None] | None = None,
    subject_matte_full: NDArray[np.float32] | None = None,
    depth_map_full_fn: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
) -> NDArray[np.float32]:
    """Apply the same controls to 0..1 float sRGB without intermediate quantization."""
    if _is_neutral(settings, include_vignette=apply_post_crop_vignette, include_restore=not skip_restore):
        return image
    result = _apply_adjustment_array(
        image,
        settings,
        subject_matte,
        clothing_matte,
        lut,
        depth_map=depth_map,
        surface_normals=surface_normals,
        vision_suite=vision_suite,
        faces=faces,
        full_source_u8=full_source_u8,
        displacement=displacement,
        source_faces=source_faces,
        local_preview=local_preview,
        source_sha256=source_sha256,
        reference_size=reference_size,
        origin=origin,
        atmospheric_light=atmospheric_light,
        apply_post_crop_vignette=apply_post_crop_vignette,
        skip_restore=skip_restore,
        parsed_by_face=parsed_by_face,
        semantic_matte_fn=semantic_matte_fn,
        subject_matte_full=subject_matte_full,
        depth_map_full_fn=depth_map_full_fn,
        scene_source_fn=scene_source_fn,
    )
    # An active adjustment can still return its input (e.g. no clothing matte).
    # Preserve the independent, writable result in that case only.
    copy = not result.flags.writeable or np.may_share_memory(result, image)
    return result.astype(np.float32, copy=copy)
