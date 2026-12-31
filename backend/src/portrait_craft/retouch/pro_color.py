"""Commercial darkroom color science: 3-way Color Grading, Camera Calibration, and Optical Defringe."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import (
    CameraCalibrationSettings,
    ColorGradingSettings,
    DefringeSettings,
)
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.tonal_math import (
    lab_to_rgb_float,
    rgb_to_lab_float,
    smoothstep,
)

_NEUTRAL_GRADING = ColorGradingSettings()
_NEUTRAL_CALIBRATION = CameraCalibrationSettings()
_NEUTRAL_DEFRINGE = DefringeSettings()


def color_grading_is_active(settings: ColorGradingSettings) -> bool:
    for wheel in (settings.shadows, settings.midtones, settings.highlights):
        if wheel.saturation > 1e-4 or abs(wheel.luminance) > 1e-4:
            return True
    return False


def camera_calibration_is_active(settings: CameraCalibrationSettings) -> bool:
    return (
        abs(settings.shadow_tint) > 1e-4
        or abs(settings.red_hue) > 1e-4
        or abs(settings.red_saturation) > 1e-4
        or abs(settings.green_hue) > 1e-4
        or abs(settings.green_saturation) > 1e-4
        or abs(settings.blue_hue) > 1e-4
        or abs(settings.blue_saturation) > 1e-4
    )


def defringe_is_active(settings: DefringeSettings) -> bool:
    return settings.purple_amount > 1e-4 or settings.green_amount > 1e-4


def _srgb_to_linear(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(rgb, 0.0, 1.0)
    return np.where(
        clipped <= 0.04045,
        clipped / 12.92,
        np.power((clipped + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def _linear_to_srgb(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(rgb, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308,
        clipped * 12.92,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def _build_camera_calibration_matrix(settings: CameraCalibrationSettings) -> NDArray[np.float32]:
    """Build a white-point-preserving 3x3 linear sRGB primary calibration matrix.

    Every row sums strictly to 1.0 so neutral grays remain invariant while saturated
    primaries rotate and scale with Lightroom Camera Calibration ergonomics.
    """
    rh = float(settings.red_hue) / 100.0 * 0.42
    gh = float(settings.green_hue) / 100.0 * 0.42
    bh = float(settings.blue_hue) / 100.0 * 0.42

    # Column k is the destination of input primary k:
    # red_hue > 0 shifts red toward orange/yellow (+G); < 0 shifts toward magenta (+B)
    col_r = np.array([1.0 - abs(rh), max(0.0, rh), max(0.0, -rh)], dtype=np.float64)
    # green_hue > 0 shifts green toward cyan/blue (+B); < 0 shifts toward yellow/orange (+R)
    col_g = np.array([max(0.0, -gh), 1.0 - abs(gh), max(0.0, gh)], dtype=np.float64)
    # blue_hue > 0 shifts blue toward purple/magenta (+R); < 0 shifts toward cyan/teal (+G)
    col_b = np.array([max(0.0, bh), max(0.0, -bh), 1.0 - abs(bh)], dtype=np.float64)

    rs = float(settings.red_saturation) / 100.0 * 0.55
    gs = float(settings.green_saturation) / 100.0 * 0.55
    bs = float(settings.blue_saturation) / 100.0 * 0.55

    def _scale_primary_chroma(col: NDArray[np.float64], sat: float) -> NDArray[np.float64]:
        mean_v = float(np.mean(col))
        return col + sat * (col - mean_v)

    col_r = _scale_primary_chroma(col_r, rs)
    col_g = _scale_primary_chroma(col_g, gs)
    col_b = _scale_primary_chroma(col_b, bs)

    mat = np.column_stack([col_r, col_g, col_b])
    row_sums = np.sum(mat, axis=1, keepdims=True)
    safe_sums = np.where(np.abs(row_sums) < 1e-6, 1.0, row_sums)
    mat = mat / safe_sums
    return mat.astype(np.float32)


def apply_camera_calibration(
    image: RGBImage,
    settings: CameraCalibrationSettings,
) -> RGBImage:
    """Apply Camera Calibration (shadow tint + RGB primary hue/saturation) in linear sRGB."""
    if not camera_calibration_is_active(settings):
        return image

    floating = image.dtype == np.float32
    arr = image if floating else (image.astype(np.float32) / 255.0)
    mat = _build_camera_calibration_matrix(settings)
    has_matrix = not np.allclose(mat, np.eye(3, dtype=np.float32), atol=1e-6)
    shadow_tint = float(settings.shadow_tint) / 100.0

    output = np.empty_like(arr)
    for top in range(0, arr.shape[0], 192):
        tile = arr[top : top + 192]
        lin = _srgb_to_linear(tile)

        if abs(shadow_tint) > 1e-4:
            luma = (0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]).astype(np.float32)
            # Shadow tint: negative -> green, positive -> magenta (matching LR Calibration)
            w_shadow = np.power(1.0 - smoothstep(luma, 0.0, 0.42), 1.5) * smoothstep(luma, 0.0, 0.025)
            shift = (shadow_tint * 0.065 * w_shadow).astype(np.float32)
            lin = lin.copy()
            lin[:, :, 0] += shift * 0.55
            lin[:, :, 1] -= shift * 0.85
            lin[:, :, 2] += shift * 0.55
            np.clip(lin, 0.0, 1.0, out=lin)

        if has_matrix:
            calibrated = np.tensordot(lin, mat.T, axes=([2], [0])).astype(np.float32)
            np.clip(calibrated, 0.0, 1.0, out=calibrated)
        else:
            calibrated = lin

        output[top : top + 192] = _linear_to_srgb(calibrated)

    if floating:
        return output
    return np.rint(np.clip(output, 0.0, 1.0) * 255.0).astype(np.uint8)


def _hue_to_lab_direction(hue_deg: float) -> tuple[float, float]:
    """Map an HSV/wheel hue angle [0..360] to a unit-length (a*, b*) chromatic direction in CIE Lab."""
    hsv_pixel = np.array([[[float(hue_deg % 360.0), 1.0, 0.82]]], dtype=np.float32)
    rgb_pixel = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2RGB)
    lab_pixel = rgb_to_lab_float(rgb_pixel)
    a = float(lab_pixel[0, 0, 1])
    b = float(lab_pixel[0, 0, 2])
    norm = math.hypot(a, b)
    if norm < 1e-6:
        rad = math.radians(hue_deg)
        return math.cos(rad), math.sin(rad)
    return a / norm, b / norm


def compute_three_way_weights(
    luma: NDArray[np.float32],
    blending: float,
    balance: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Compute smooth C1 normalized (shadows, midtones, highlights) weights over luma in [0, 1]."""
    blend_n = float(np.clip(blending / 100.0, 0.0, 1.0))
    bal_n = float(np.clip(balance / 100.0, -1.0, 1.0))

    # Positive balance pushes highlights deeper into midtones; negative lifts shadows higher.
    pivot = 0.50 - 0.24 * bal_n
    half_width = 0.16 + 0.34 * blend_n

    shadow_raw = 1.0 - smoothstep(luma, max(0.0, pivot - half_width), min(1.0, pivot + 0.25 * half_width))
    high_raw = smoothstep(luma, max(0.0, pivot - 0.25 * half_width), min(1.0, pivot + half_width))

    sigma_mid = 0.16 + 0.22 * blend_n
    mid_bell = np.exp(-0.5 * np.square((luma - pivot) / sigma_mid)).astype(np.float32)
    mid_raw = np.clip(1.0 - shadow_raw - high_raw, 0.0, 1.0) + (0.35 + 0.55 * blend_n) * mid_bell

    total = np.maximum(shadow_raw + mid_raw + high_raw, 1e-6)
    return (
        (shadow_raw / total).astype(np.float32),
        (mid_raw / total).astype(np.float32),
        (high_raw / total).astype(np.float32),
    )


def apply_color_grading(
    image: RGBImage,
    settings: ColorGradingSettings,
) -> RGBImage:
    """Apply smooth 3-way Color Grading (Shadows / Midtones / Highlights) in float32 CIE Lab."""
    if not color_grading_is_active(settings):
        return image

    floating = image.dtype == np.float32
    arr = image if floating else (image.astype(np.float32) / 255.0)

    wheels = (settings.shadows, settings.midtones, settings.highlights)
    dirs = [_hue_to_lab_direction(w.hue) for w in wheels]
    chroma_scale = 26.0
    luma_scale = 18.0
    da_vals = [dirs[i][0] * (wheels[i].saturation / 100.0) * chroma_scale for i in range(3)]
    db_vals = [dirs[i][1] * (wheels[i].saturation / 100.0) * chroma_scale for i in range(3)]
    dl_vals = [(wheels[i].luminance / 100.0) * luma_scale for i in range(3)]

    output = np.empty_like(arr)
    for top in range(0, arr.shape[0], 192):
        tile = arr[top : top + 192]
        lab = rgb_to_lab_float(tile)
        l_norm = np.clip(lab[:, :, 0] / 100.0, 0.0, 1.0).astype(np.float32)
        w_s, w_m, w_h = compute_three_way_weights(l_norm, settings.blending, settings.balance)

        # Protect pure black and pure white anchors from color cast or clipping.
        chroma_env = smoothstep(l_norm, 0.0, 0.06) * (1.0 - 0.88 * smoothstep(l_norm, 0.93, 1.0))
        luma_env = smoothstep(l_norm, 0.0, 0.07) * (1.0 - smoothstep(l_norm, 0.92, 1.0))

        delta_l = (w_s * dl_vals[0] + w_m * dl_vals[1] + w_h * dl_vals[2]) * luma_env
        delta_a = (w_s * da_vals[0] + w_m * da_vals[1] + w_h * da_vals[2]) * chroma_env
        delta_b = (w_s * db_vals[0] + w_m * db_vals[1] + w_h * db_vals[2]) * chroma_env

        lab[:, :, 0] = np.clip(lab[:, :, 0] + delta_l, 0.0, 100.0)
        lab[:, :, 1] = np.clip(lab[:, :, 1] + delta_a, -127.0, 127.0)
        lab[:, :, 2] = np.clip(lab[:, :, 2] + delta_b, -127.0, 127.0)
        output[top : top + 192] = lab_to_rgb_float(lab)

    if floating:
        return output
    return np.rint(np.clip(output, 0.0, 1.0) * 255.0).astype(np.uint8)


def _hue_band_weight(
    hue_deg: NDArray[np.float32],
    low_deg: float,
    high_deg: float,
    feather_deg: float = 14.0,
) -> NDArray[np.float32]:
    """Smooth circular membership weight in [0, 1] for hue angles in [low_deg, high_deg]."""
    center = 0.5 * (low_deg + high_deg)
    half_span = max(1.0, 0.5 * (high_deg - low_deg))
    dist = np.abs((hue_deg - center + 180.0) % 360.0 - 180.0).astype(np.float32)
    return (1.0 - smoothstep(dist, half_span, half_span + feather_deg)).astype(np.float32)


def apply_defringe(
    image: RGBImage,
    settings: DefringeSettings,
    *,
    reference_size: tuple[int, int] | None = None,
) -> RGBImage:
    """Remove axial/lateral purple and green chromatic aberration strictly at high-contrast edges.

    Non-edge solid purple fabrics, lipstick, or green foliage remain untouched because the
    edge gate requires both strong local luminance contrast and sharp gradient proximity.
    """
    if not defringe_is_active(settings):
        return image

    floating = image.dtype == np.float32
    arr = image if floating else (image.astype(np.float32) / 255.0)

    luma = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]).astype(np.float32)
    # Scale chromatic-aberration detection & cleanup kernels smoothly with resolution
    # so 4K/6K exports clean wide purple/green fringes just as cleanly as the 1440px preview.
    h, w = luma.shape[:2]
    ref_min = min(reference_size) if reference_size is not None and min(reference_size) > 0 else min(h, w)
    defringe_scale = max(1.0, ref_min / 1200.0)
    k_contrast_sz = min(19, max(7, int(round(7.0 * (defringe_scale ** 0.72))) | 1))
    k_grad_sz = min(15, max(5, int(round(5.0 * (defringe_scale ** 0.72))) | 1))
    clean_sigma = min(7.2, 2.4 * (defringe_scale ** 0.72))
    k_contrast = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_contrast_sz, k_contrast_sz))
    k_grad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_grad_sz, k_grad_sz))

    local_max = cv2.dilate(luma, k_contrast)
    local_min = cv2.erode(luma, k_contrast)
    local_contrast = local_max - local_min

    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy).astype(np.float32)
    grad_near = cv2.dilate(grad, k_grad)

    # Require high local dynamic range, bright highlight side, and immediate edge gradient.
    edge_gate = (
        smoothstep(local_contrast, 0.18, 0.46)
        * smoothstep(local_max, 0.42, 0.78)
        * smoothstep(grad_near, 0.09, 0.30)
    ).astype(np.float32)

    if not np.any(edge_gate > 1e-4):
        return image

    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    sat_gate = smoothstep(sat, 0.08, 0.26)

    fringe_strength = np.zeros_like(luma)
    if settings.purple_amount > 1e-4:
        p_weight = _hue_band_weight(hue, settings.purple_hue_low, settings.purple_hue_high)
        fringe_strength = np.maximum(
            fringe_strength,
            p_weight * (float(settings.purple_amount) / 100.0),
        )
    if settings.green_amount > 1e-4:
        g_weight = _hue_band_weight(hue, settings.green_hue_low, settings.green_hue_high)
        fringe_strength = np.maximum(
            fringe_strength,
            g_weight * (float(settings.green_amount) / 100.0),
        )

    fringe_mask = np.clip(edge_gate * sat_gate * fringe_strength, 0.0, 1.0).astype(np.float32)
    if not np.any(fringe_mask > 1e-4):
        return image

    lab = rgb_to_lab_float(arr)
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    # Normalized healthy-neighbor chroma replacement combined with neutral desaturation.
    healthy_w = np.clip(1.0 - fringe_mask, 0.03, 1.0).astype(np.float32)
    den = cv2.GaussianBlur(healthy_w, (0, 0), sigmaX=clean_sigma, sigmaY=clean_sigma, borderType=cv2.BORDER_REFLECT101)
    a_clean = cv2.GaussianBlur(
        a_ch * healthy_w, (0, 0), sigmaX=clean_sigma, sigmaY=clean_sigma, borderType=cv2.BORDER_REFLECT101,
    ) / np.maximum(den, 1e-4)
    b_clean = cv2.GaussianBlur(
        b_ch * healthy_w, (0, 0), sigmaX=clean_sigma, sigmaY=clean_sigma, borderType=cv2.BORDER_REFLECT101,
    ) / np.maximum(den, 1e-4)

    target_a = a_clean * 0.18
    target_b = b_clean * 0.18

    lab[:, :, 1] = a_ch * (1.0 - fringe_mask) + target_a * fringe_mask
    lab[:, :, 2] = b_ch * (1.0 - fringe_mask) + target_b * fringe_mask
    lab_rgb = lab_to_rgb_float(lab)
    # Composite strictly over fringe_mask so non-edge pixels suffer zero color-space roundtrip drift.
    blend_alpha = fringe_mask[:, :, None]
    out = (arr * (1.0 - blend_alpha) + lab_rgb * blend_alpha).astype(np.float32)

    if floating:
        return out
    return np.rint(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
