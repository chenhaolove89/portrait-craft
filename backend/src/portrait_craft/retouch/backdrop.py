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
    return (
        settings.cleanup_strength > 1e-4
        or settings.edge_extend > 1e-4
        or settings.replace_mode != "none"
    )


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


def _extend_studio_backdrop_edges(
    arr: NDArray[np.float32],
    alpha: FloatMap,
    strength: float,
    ref_min: float,
    *,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    inpainter: object | None = None,
    full_source_u8: RGBImage | None = None,
    full_subject_matte: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Seamlessly extend studio backdrop illumination across peripheral black corners, stands & floor seams."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return arr

    h, w = arr.shape[:2]
    bg_mask = np.clip(np.float32(1.0) - alpha, np.float32(0.0), np.float32(1.0))
    pure_bg = smoothstep(bg_mask, 0.75, 0.96)
    if float(pure_bg.max()) < 0.05:
        return arr

    ref_w, ref_h = reference_size if reference_size is not None else (w, h)
    ox, oy = origin
    xs = (np.arange(w, dtype=np.float32) + np.float32(ox)) / np.float32(max(1, ref_w - 1))
    ys = (np.arange(h, dtype=np.float32) + np.float32(oy)) / np.float32(max(1, ref_h - 1))
    edge_dist = np.minimum(
        np.minimum(xs[None, :], np.float32(1.0) - xs[None, :]),
        np.minimum(ys[:, None], np.float32(1.0) - ys[:, None]),
    ).astype(np.float32)

    interior_bg = (pure_bg > 0.75) & (edge_dist > 0.17)
    if int(np.count_nonzero(interior_bg)) < 64:
        interior_bg = (pure_bg > 0.70) & (edge_dist > 0.08)

    lab = rgb_to_lab_float(arr)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    is_roi = (w, h) != (ref_w, ref_h) or ox != 0 or oy != 0
    use_full_ref = (
        is_roi
        and full_source_u8 is not None
        and full_subject_matte is not None
        and full_source_u8.size > 0
        and full_subject_matte.size > 0
    )
    full_noise_std: float | None = None

    if use_full_ref:
        assert full_source_u8 is not None and full_subject_matte is not None
        fh, fw = full_source_u8.shape[:2]
        f_matte = np.clip(full_subject_matte.astype(np.float32), np.float32(0.0), np.float32(1.0))
        if f_matte.shape[:2] != (fh, fw):
            f_matte = cv2.resize(f_matte, (fw, fh), interpolation=cv2.INTER_LINEAR)
        max_full = max(fh, fw)
        if max_full > 768:
            ds_scale = 768.0 / float(max_full)
            sw, sh = max(32, round(fw * ds_scale)), max(32, round(fh * ds_scale))
            f_src_small = cv2.resize(full_source_u8, (sw, sh), interpolation=cv2.INTER_AREA)
            f_matte_small = cv2.resize(f_matte, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = fw, fh
            f_src_small = full_source_u8
            f_matte_small = f_matte
        f_bg = np.clip(np.float32(1.0) - f_matte_small, np.float32(0.0), np.float32(1.0))
        f_pure_bg = smoothstep(f_bg, 0.75, 0.96)
        f_xs = np.arange(sw, dtype=np.float32) / np.float32(max(1, sw - 1))
        f_ys = np.arange(sh, dtype=np.float32) / np.float32(max(1, sh - 1))
        f_edge_dist = np.minimum(
            np.minimum(f_xs[None, :], np.float32(1.0) - f_xs[None, :]),
            np.minimum(f_ys[:, None], np.float32(1.0) - f_ys[:, None]),
        ).astype(np.float32)
        f_interior_bg = (f_pure_bg > 0.75) & (f_edge_dist > 0.17)
        if int(np.count_nonzero(f_interior_bg)) < 64:
            f_interior_bg = (f_pure_bg > 0.70) & (f_edge_dist > 0.08)
        if int(np.count_nonzero(f_interior_bg)) < 32:
            return arr

        f_arr = (
            f_src_small.astype(np.float32)
            if f_src_small.dtype == np.float32
            else (f_src_small.astype(np.float32) * np.float32(1.0 / 255.0))
        )
        f_lab = rgb_to_lab_float(f_arr)
        f_light, f_a, f_b = f_lab[:, :, 0], f_lab[:, :, 1], f_lab[:, :, 2]
        med_l = float(np.median(f_light[f_interior_bg]))
        med_a = float(np.median(f_a[f_interior_bg]))
        med_b = float(np.median(f_b[f_interior_bg]))
        f_dist_to_med = np.sqrt(
            (f_light - np.float32(med_l)) ** 2
            + np.float32(1.35) * ((f_a - np.float32(med_a)) ** 2 + (f_b - np.float32(med_b)) ** 2)
        ).astype(np.float32)
        interior_dev = f_dist_to_med[f_interior_bg]
        p75_dev = float(np.percentile(interior_dev, 75))
        # Avoid aggressively rewriting busy outdoor street/foliage edges.
        conf_t = max(0.0, min(1.0, (p75_dev - 18.0) / 14.0))
        studio_conf = 1.0 - conf_t * conf_t * (3.0 - 2.0 * conf_t)
        if studio_conf <= 0.05:
            return arr
        tol_e = max(9.0, min(24.0, float(np.percentile(interior_dev, 82)) * 1.85))
        f_grain_sig = max(1.0, min(2.4, float(min(sw, sh)) * 0.0012))
        f_hf = f_light - cv2.GaussianBlur(f_light, (0, 0), f_grain_sig)
        full_noise_std = float(np.clip(np.std(f_hf[f_interior_bg]), 0.12, 1.2))
        # Align ungraded full-frame backdrop median with any pre-backdrop color grading applied to `arr`.
        if (
            full_source_u8.shape[:2] == (ref_h, ref_w)
            and ox >= 0
            and oy >= 0
            and ox + w <= fw
            and oy + h <= fh
        ):
            src_crop_raw = full_source_u8[oy : oy + h, ox : ox + w]
            src_crop_f = (
                src_crop_raw.astype(np.float32)
                if src_crop_raw.dtype == np.float32
                else (src_crop_raw.astype(np.float32) * np.float32(1.0 / 255.0))
            )
            src_crop_lab = rgb_to_lab_float(src_crop_f)
            src_dist = np.sqrt(
                (src_crop_lab[:, :, 0] - np.float32(med_l)) ** 2
                + np.float32(1.35)
                * (
                    (src_crop_lab[:, :, 1] - np.float32(med_a)) ** 2
                    + (src_crop_lab[:, :, 2] - np.float32(med_b)) ** 2
                )
            )
            clean_roi_bg = (pure_bg > 0.70) & (src_dist <= tol_e * 1.5)
            if int(np.count_nonzero(clean_roi_bg)) >= 16:
                med_l = float(
                    np.clip(
                        med_l + float(np.median(light[clean_roi_bg] - src_crop_lab[:, :, 0][clean_roi_bg])),
                        0.0,
                        100.0,
                    )
                )
                med_a = float(med_a + float(np.median(a_ch[clean_roi_bg] - src_crop_lab[:, :, 1][clean_roi_bg])))
                med_b = float(med_b + float(np.median(b_ch[clean_roi_bg] - src_crop_lab[:, :, 2][clean_roi_bg])))
        dist_to_med = np.sqrt(
            (light - np.float32(med_l)) ** 2
            + np.float32(1.35) * ((a_ch - np.float32(med_a)) ** 2 + (b_ch - np.float32(med_b)) ** 2)
        ).astype(np.float32)
    else:
        if int(np.count_nonzero(interior_bg)) < 32:
            return arr

        med_l = float(np.median(light[interior_bg]))
        med_a = float(np.median(a_ch[interior_bg]))
        med_b = float(np.median(b_ch[interior_bg]))
        dist_to_med = np.sqrt(
            (light - np.float32(med_l)) ** 2
            + np.float32(1.35) * ((a_ch - np.float32(med_a)) ** 2 + (b_ch - np.float32(med_b)) ** 2)
        ).astype(np.float32)

        interior_dev = dist_to_med[interior_bg]
        p75_dev = float(np.percentile(interior_dev, 75))
        # Avoid aggressively rewriting busy outdoor street/foliage edges.
        conf_t = max(0.0, min(1.0, (p75_dev - 18.0) / 14.0))
        studio_conf = 1.0 - conf_t * conf_t * (3.0 - 2.0 * conf_t)
        if studio_conf <= 0.05:
            return arr

        tol_e = max(9.0, min(24.0, float(np.percentile(interior_dev, 82)) * 1.85))

    inlier_w = (
        pure_bg
        * (np.float32(1.0) - smoothstep(dist_to_med, tol_e, tol_e * 2.1))
        * smoothstep(edge_dist, 0.03, 0.16)
    ).astype(np.float32)
    if not use_full_ref and float(inlier_w.max()) < 0.05:
        return arr

    # Multi-scale weighted extrapolation preserves original studio lighting falloff gradients.
    extrap_sig = max(24.0, min(180.0, ref_min * 0.13))
    den = _fast_blur_3c(inlier_w, extrap_sig)
    safe_den = np.maximum(den, np.float32(1e-4))
    ext_l = _fast_blur_3c(light * inlier_w, extrap_sig) / safe_den
    ext_a = _fast_blur_3c(a_ch * inlier_w, extrap_sig) / safe_den
    ext_b = _fast_blur_3c(b_ch * inlier_w, extrap_sig) / safe_den

    # Blend far-corner low-support regions smoothly back to median backdrop tone.
    support = smoothstep(den, 0.002, 0.04)
    ext_l = ext_l * support + np.float32(med_l) * (np.float32(1.0) - support)
    ext_a = ext_a * support + np.float32(med_a) * (np.float32(1.0) - support)
    ext_b = ext_b * support + np.float32(med_b) * (np.float32(1.0) - support)

    periphery_w = (np.float32(1.0) - smoothstep(edge_dist, 0.14, 0.28)).astype(np.float32)
    anom_e = np.sqrt(
        (light - ext_l) ** 2
        + np.float32(1.5) * ((a_ch - ext_a) ** 2 + (b_ch - ext_b) ** 2)
    ).astype(np.float32)
    anom_gate = smoothstep(anom_e, 5.5, 16.0)

    raw_clutter = (periphery_w * anom_gate * pure_bg) > 0.22
    if not np.any(raw_clutter):
        return arr

    dil_r = max(3, min(18, round(ref_min * 0.012)))
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r * 2 + 1, dil_r * 2 + 1))
    clutter_dil = cv2.dilate(raw_clutter.astype(np.uint8) * 255, dk)
    clutter_soft = _fast_blur_3c(clutter_dil.astype(np.float32) * np.float32(1.0 / 255.0), max(2.0, dil_r * 0.65))

    fill_w = np.clip(
        clutter_soft * periphery_w * pure_bg * np.float32(studio_conf * s),
        np.float32(0.0),
        np.float32(0.98),
    )
    if float(fill_w.max()) < 0.005:
        return arr

    # Prefer 1:1 native-resolution neural backdrop paper synthesis (LaMa / MI-GAN) — zero random fake noise!
    inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None) if inpainter is not None else None
    has_nn_inp = bool(getattr(inpainter, "has_neural_inpainter", False))
    ref_u8 = (interior_bg & (clutter_dil == 0)).astype(np.uint8) * 255
    has_ref_context = bool(np.any(ref_u8)) or (use_full_ref and bool(np.any((pure_bg > 0.70) & (clutter_dil == 0))))
    if has_nn_inp and callable(inpaint_tiles_fn) and has_ref_context:
        arr_u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        inp_u8 = inpaint_tiles_fn(arr_u8, clutter_dil, max(4.0, float(dil_r)), reference_mask=None)
        inp_f = inp_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        converted = np.clip(arr + (inp_f - arr) * fill_w[:, :, None], np.float32(0.0), np.float32(1.0))
    else:
        # T0 offline fallback when no neural ONNX inpaint model is installed
        if int(np.count_nonzero(interior_bg)) >= 16:
            grain_sig = max(1.0, min(2.4, ref_min * 0.0012))
            interior_hf = light - cv2.GaussianBlur(light, (0, 0), grain_sig)
            noise_std = float(np.clip(np.std(interior_hf[interior_bg]), 0.12, 1.2))
        else:
            noise_std = full_noise_std if full_noise_std is not None else 0.35
        grain_seed = int(round(med_l * 100.0)) + 137
        max_ref = max(ref_w, ref_h)
        if max_ref > 1440:
            g_scale = 1440.0 / float(max_ref)
            gw = max(1, round(ref_w * g_scale))
            gh = max(1, round(ref_h * g_scale))
            base_g = np.random.default_rng(grain_seed).standard_normal((gh, gw), dtype=np.float32)
            full_g = cv2.resize(base_g, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
            g_std = float(full_g.std())
            if g_std > 1e-4:
                full_g = full_g * (1.0 / g_std)
        else:
            full_g = np.random.default_rng(grain_seed).standard_normal((ref_h, ref_w), dtype=np.float32)
        if reference_size is not None and (ref_w, ref_h) != (w, h):
            subtle_grain = (full_g[oy : oy + h, ox : ox + w] * np.float32(noise_std * 0.45)).astype(np.float32)
        else:
            subtle_grain = (full_g * np.float32(noise_std * 0.45)).astype(np.float32)

        lab_out = lab.copy()
        lab_out[:, :, 0] = np.clip(
            light + (ext_l + subtle_grain - light) * fill_w,
            np.float32(0.0),
            np.float32(100.0),
        )
        lab_out[:, :, 1] = a_ch + (ext_a - a_ch) * fill_w
        lab_out[:, :, 2] = b_ch + (ext_b - b_ch) * fill_w
        converted = lab_to_rgb_float(lab_out)
        if inpainter is not None and bool(getattr(inpainter, "available", False)):
            inpaint_fn = getattr(inpainter, "inpaint", None)
            if callable(inpaint_fn) and np.any(ref_u8):
                arr_u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                inp_u8 = inpaint_fn(arr_u8, clutter_dil, max(4.0, float(dil_r)), reference_mask=ref_u8)
                inp_f = inp_u8.astype(np.float32) * np.float32(1.0 / 255.0)
                converted = np.clip(converted * np.float32(0.45) + inp_f * np.float32(0.55), 0.0, 1.0)
    blend = smoothstep(fill_w, 0.002, 0.03)[:, :, None]
    return np.clip(arr * (np.float32(1.0) - blend) + converted * blend, np.float32(0.0), np.float32(1.0))


def apply_backdrop_refinement(
    rgb: RGBImage | NDArray[np.float32],
    matte: FloatMap,
    settings: BackdropSettings,
    *,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    inpainter: object | None = None,
    full_source_u8: RGBImage | None = None,
    full_subject_matte: NDArray[np.float32] | None = None,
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
        out_f = arr
        if settings.edge_extend > 1e-4:
            out_f = _extend_studio_backdrop_edges(
                out_f,
                alpha,
                settings.edge_extend,
                ref_min,
                reference_size=reference_size,
                origin=origin,
                inpainter=inpainter,
                full_source_u8=full_source_u8,
                full_subject_matte=full_subject_matte,
            )
        if settings.cleanup_strength > 1e-4:
            out_f = _clean_studio_backdrop(out_f, alpha, settings.cleanup_strength, ref_min)

    if floating:
        return out_f.astype(np.float32, copy=False)
    out_u8 = np.rint(np.clip(out_f, np.float32(0.0), np.float32(1.0)) * np.float32(255.0))
    return out_u8.astype(np.uint8)
