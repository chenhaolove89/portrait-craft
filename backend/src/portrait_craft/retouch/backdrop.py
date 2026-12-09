"""Studio backdrop cleanup & precision background replacement with foreground color decontamination (Route B-2).

All operations run cleanly in native float32 (or uint8) precision, honor `reference_size` and `origin`
for 1:1 full-vs-ROI parity, and return an untouched input when inactive.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import BackdropSettings
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float, smoothstep

FloatMap = NDArray[np.float32]


def backdrop_is_active(settings: BackdropSettings) -> bool:
    return settings.cleanup_strength > 1e-4 or settings.replace_mode != "none"


def _parse_hex_rgb_float(hex_color: str) -> NDArray[np.float32]:
    raw = hex_color.lstrip("#")
    return np.array(
        [int(raw[0:2], 16) / 255.0, int(raw[2:4], 16) / 255.0, int(raw[4:6], 16) / 255.0],
        dtype=np.float32,
    )


def _fast_blur_3c(arr: NDArray[np.float32], sigma: float) -> NDArray[np.float32]:
    h, w = arr.shape[:2]
    if sigma <= 7.5 or min(h, w) < 128:
        return cv2.GaussianBlur(arr, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
    scale = max(0.18, min(1.0, 6.5 / sigma))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), sigma * scale, borderType=cv2.BORDER_REFLECT101)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def _weighted_bg_estimate(
    arr: NDArray[np.float32],
    weight: FloatMap,
    sigma: float,
) -> NDArray[np.float32]:
    """Estimate smooth local background color strictly from pure-background pixels (anti-bleed)."""
    w_clip = np.clip(weight, 0.0, 1.0).astype(np.float32)
    num = _fast_blur_3c(arr * w_clip[:, :, None], sigma)
    den = _fast_blur_3c(w_clip, sigma)
    return num / np.maximum(den[:, :, None], np.float32(1e-4))


def _decontaminate_foreground(
    arr: NDArray[np.float32],
    alpha: FloatMap,
    strength: float,
    ref_min: float,
) -> NDArray[np.float32]:
    """Unmix old background color spillover along semi-transparent hair & veil edges.

    Solves C = alpha * F + (1 - alpha) * B_old for clean foreground F in the transition zone
    0.03 < alpha < 0.94, regularized against noise amplification and anchored by interior core F.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return arr

    # Identify semi-transparent fringe band (hair wisps, bridal veil, motion-softened edges).
    fringe = (alpha > 0.02) & (alpha < 0.95)
    if not np.any(fringe):
        return arr

    pure_bg = smoothstep(np.float32(1.0) - alpha, 0.84, 0.97)
    pure_fg = smoothstep(alpha, 0.86, 0.98)
    if float(pure_bg.max()) < 0.05 or float(pure_fg.max()) < 0.05:
        return arr

    bg_sigma = max(4.0, min(32.0, ref_min * 0.016))
    fg_sigma = max(3.0, min(20.0, ref_min * 0.010))
    bg_est = _weighted_bg_estimate(arr, pure_bg, bg_sigma)
    fg_core = _weighted_bg_estimate(arr, pure_fg, fg_sigma)

    # Regularized linear unmixing: F_unmix = (C - (1 - a) * B_est) / max(a, 0.22)
    a3 = alpha[:, :, None]
    denom = np.maximum(a3, np.float32(0.22))
    f_unmix = np.clip((arr - (np.float32(1.0) - a3) * bg_est) / denom, np.float32(0.0), np.float32(1.0))
    # For very low-alpha wisps (< 0.35), blend smoothly with nearby pure foreground core to avoid color noise.
    core_trust = (np.float32(1.0) - smoothstep(alpha, 0.12, 0.45))[:, :, None]
    f_clean = f_unmix * (np.float32(1.0) - core_trust * np.float32(0.65)) + fg_core * (core_trust * np.float32(0.65))

    fringe_w = (
        smoothstep(alpha, 0.02, 0.14)
        * (np.float32(1.0) - smoothstep(alpha, 0.78, 0.95))
        * np.float32(s)
    )[:, :, None]
    return np.clip(arr * (np.float32(1.0) - fringe_w) + f_clean * fringe_w, np.float32(0.0), np.float32(1.0))


def _build_replacement_backdrop(
    shape: tuple[int, int],
    settings: BackdropSettings,
    *,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> NDArray[np.float32]:
    """Generate seamless solid or studio-gradient replacement backdrop in [0, 1] float32 RGB."""
    h, w = shape
    base_rgb = _parse_hex_rgb_float(settings.replace_color)
    if settings.replace_mode == "solid":
        return np.broadcast_to(base_rgb[None, None, :], (h, w, 3)).copy()

    # Studio gradient: soft radial highlight centered slightly above mid-frame + gentle edge falloff.
    ref_w, ref_h = reference_size if reference_size is not None else (w, h)
    ox, oy = origin
    xs = (np.arange(w, dtype=np.float32) + np.float32(ox)) / np.float32(max(1, ref_w - 1))
    ys = (np.arange(h, dtype=np.float32) + np.float32(oy)) / np.float32(max(1, ref_h - 1))
    dx = (xs[None, :] - np.float32(0.50)) * np.float32(1.15)
    dy = (ys[:, None] - np.float32(0.42)) * np.float32(1.05)
    dist = np.hypot(dx, dy)
    edge_darken = float(np.clip(settings.gradient_edge_darken, 0.0, 1.0))
    vignette = np.float32(1.0) - smoothstep(dist, 0.18, 0.92) * np.float32(0.42 * edge_darken)
    center_glow = (np.float32(1.0) - smoothstep(dist, 0.0, 0.55)) * np.float32(0.06 * edge_darken)
    return np.clip(base_rgb[None, None, :] * vignette[:, :, None] + center_glow[:, :, None], np.float32(0.0), np.float32(1.0))


def _clean_studio_backdrop(
    arr: NDArray[np.float32],
    alpha: FloatMap,
    strength: float,
    ref_min: float,
) -> NDArray[np.float32]:
    """Remove studio floor scuffs, backdrop paper creases, and patchy stains while sparing textured outdoor scenes."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return arr

    bg_mask = np.clip(np.float32(1.0) - alpha, np.float32(0.0), np.float32(1.0))
    pure_bg = smoothstep(bg_mask, 0.72, 0.95)
    if float(pure_bg.max()) < 0.05:
        return arr

    lab = rgb_to_lab_float(arr)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Broad low-frequency illumination plane preserves studio light falloff while smoothing out creases & scuffs.
    broad_sig = max(12.0, min(96.0, ref_min * 0.055))
    den = _fast_blur_3c(pure_bg, broad_sig)
    l_smooth = _fast_blur_3c(light * pure_bg, broad_sig) / np.maximum(den, np.float32(1e-4))
    a_smooth = _fast_blur_3c(a_ch * pure_bg, broad_sig) / np.maximum(den, np.float32(1e-4))
    b_smooth = _fast_blur_3c(b_ch * pure_bg, broad_sig) / np.maximum(den, np.float32(1e-4))

    # Uniformity gate: clean smooth studio walls/paper strongly while sparing complex outdoor architecture.
    local_dev = np.abs(light - l_smooth)
    dev_sig = max(8.0, min(48.0, ref_min * 0.030))
    regional_busyness = _fast_blur_3c(local_dev * pure_bg, dev_sig) / np.maximum(
        _fast_blur_3c(pure_bg, dev_sig), np.float32(1e-4)
    )
    # Studio backdrops have regional deviation < 7 L*; complex outdoor buildings/foliage exceed 12+ L*.
    studio_gate = np.float32(1.0) - smoothstep(regional_busyness, 6.5, 14.5)
    # Also avoid flattening intentional crisp dark borders/furniture edges in studio corners.
    edge_protect = np.float32(1.0) - smoothstep(local_dev, 18.0, 34.0)

    clean_w = np.clip(pure_bg * studio_gate * edge_protect * np.float32(s * 0.88), np.float32(0.0), np.float32(0.90))
    if float(clean_w.max()) < 0.005:
        return arr

    # Retain subtle micro-grain (15%) so cleaned paper doesn't look artificially banded.
    grain_sig = max(1.0, min(2.5, ref_min * 0.0012))
    micro_grain = light - cv2.GaussianBlur(light, (0, 0), grain_sig)
    target_l = l_smooth + micro_grain * np.float32(0.22)
    lab[:, :, 0] = np.clip(light + (target_l - light) * clean_w, np.float32(0.0), np.float32(100.0))
    lab[:, :, 1] = a_ch + (a_smooth - a_ch) * (clean_w * np.float32(0.85))
    lab[:, :, 2] = b_ch + (b_smooth - b_ch) * (clean_w * np.float32(0.85))
    converted = lab_to_rgb_float(lab)
    # Keep foreground & untouched pixels bit-exact without RGB<->Lab round-trip drift.
    blend = smoothstep(clean_w, 0.002, 0.03)[:, :, None]
    return np.clip(arr * (np.float32(1.0) - blend) + converted * blend, np.float32(0.0), np.float32(1.0))


def apply_backdrop_refinement(
    rgb: RGBImage | NDArray[np.float32],
    matte: FloatMap,
    settings: BackdropSettings,
    *,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> RGBImage | NDArray[np.float32]:
    """Apply studio backdrop cleanup and/or decontaminated background replacement."""
    if not backdrop_is_active(settings):
        return rgb
    if matte.shape != rgb.shape[:2] or not np.all(np.isfinite(matte)):
        raise ValueError("Subject matte must be finite and match source dimensions.")

    floating = rgb.dtype == np.float32
    arr = rgb.astype(np.float32, copy=True) if floating else (rgb.astype(np.float32) * np.float32(1.0 / 255.0))
    alpha = np.clip(matte.astype(np.float32), np.float32(0.0), np.float32(1.0))
    ref_w, ref_h = reference_size if reference_size is not None else (arr.shape[1], arr.shape[0])
    ref_min = float(min(ref_w, ref_h))

    if settings.replace_mode != "none":
        fg_clean = _decontaminate_foreground(arr, alpha, settings.decontaminate_edges, ref_min)
        new_bg = _build_replacement_backdrop(
            arr.shape[:2],
            settings,
            reference_size=reference_size,
            origin=origin,
        )
        # Subtle edge ambient light wrap helps the subject sit naturally against the new backdrop.
        if settings.edge_match_strength > 1e-4:
            edge_sig = max(1.5, min(14.0, ref_min * 0.005))
            alpha_soft = _fast_blur_3c(alpha, edge_sig)
            inner_rim = np.clip(
                smoothstep(alpha, 0.30, 0.85) * (np.float32(1.0) - alpha_soft) * np.float32(2.2),
                np.float32(0.0),
                np.float32(1.0),
            )
            wrap_w = (inner_rim * np.float32(settings.edge_match_strength * 0.28))[:, :, None]
            fg_clean = np.clip(fg_clean * (np.float32(1.0) - wrap_w) + new_bg * wrap_w, np.float32(0.0), np.float32(1.0))
        a3 = alpha[:, :, None]
        out_f = np.clip(fg_clean * a3 + new_bg * (np.float32(1.0) - a3), np.float32(0.0), np.float32(1.0))
    else:
        out_f = _clean_studio_backdrop(arr, alpha, settings.cleanup_strength, ref_min)

    if floating:
        return out_f.astype(np.float32, copy=False)
    out_u8 = np.rint(np.clip(out_f, np.float32(0.0), np.float32(1.0)) * np.float32(255.0))
    return out_u8.astype(np.uint8)
