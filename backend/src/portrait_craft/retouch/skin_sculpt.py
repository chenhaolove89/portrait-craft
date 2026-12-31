"""Face-scale adaptive 4-band skin decomposition and linear wrinkle sculpting."""

from __future__ import annotations

import cv2
import numpy as np

from portrait_craft.retouch.face import Mask, RGBImage
from portrait_craft.retouch.skin_guards import (
    _DXX_KERNEL,
    _DXY_KERNEL,
    _DYY_KERNEL,
    FacialAccessoryMasks,
    FloatMap,
    _connected_face_parsing_skin,
    _detect_eyeglass_masks,
    _detect_sticker_mask,
    _exclude_boundary_hair_and_nostrils,
    _fast_gaussian_blur,
    _normalized_gauss,
    _odd_int,
    _synthetic_landmarks_valid,
    build_accessory_guards,
    detect_dimple_mask,
    effective_face_width,
    face_axes,
    infill_masked_channel,
    nose_highlight_guard,
    weighted_blur,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

__all__ = [
    "FacialAccessoryMasks",
    "FloatMap",
    "_connected_face_parsing_skin",
    "_detect_eyeglass_masks",
    "_detect_sticker_mask",
    "_exclude_boundary_hair_and_nostrils",
    "_fast_gaussian_blur",
    "_normalized_gauss",
    "_odd_int",
    "_synthetic_landmarks_valid",
    "build_accessory_guards",
    "detect_dimple_mask",
    "detect_linear_wrinkles",
    "effective_face_width",
    "face_axes",
    "infill_masked_channel",
    "nose_highlight_guard",
    "sculpt_skin_bands",
    "weighted_blur",
]


def detect_linear_wrinkles(
    l_filled: FloatMap,
    clean_weight: FloatMap,
    face_width: float,
) -> FloatMap:
    """Detect multi-scale anisotropic dark creases (fine lines & folds) while ignoring compact moles."""
    if not np.any(clean_weight > 0.15):
        return np.zeros(l_filled.shape, dtype=np.float32)

    scales = (
        max(0.75, face_width * 0.0028),
        max(1.4, face_width * 0.0056),
        max(2.6, face_width * 0.0110),
    )
    best_response = np.zeros(l_filled.shape, dtype=np.float32)
    for sigma in scales:
        smoothed = cv2.GaussianBlur(l_filled, (0, 0), sigma)
        ixx = cv2.filter2D(smoothed, cv2.CV_32F, _DXX_KERNEL, borderType=cv2.BORDER_REFLECT_101)
        iyy = cv2.filter2D(smoothed, cv2.CV_32F, _DYY_KERNEL, borderType=cv2.BORDER_REFLECT_101)
        ixy = cv2.filter2D(smoothed, cv2.CV_32F, _DXY_KERNEL, borderType=cv2.BORDER_REFLECT_101)

        scale_norm = sigma * sigma
        ixx *= scale_norm
        iyy *= scale_norm
        ixy *= scale_norm

        trace = ixx + iyy
        diff = ixx - iyy
        disc = np.sqrt(diff * diff + 4.0 * ixy * ixy)
        lam1 = 0.5 * (trace + disc)
        lam2 = 0.5 * (trace - disc)

        aniso = np.clip((lam1 - np.abs(lam2)) / np.maximum(lam1, 1e-4), 0.0, 1.0)
        ridge = np.maximum(0.0, lam1) * smoothstep(aniso, 0.22, 0.56)
        best_response = np.maximum(best_response, ridge)

    wrinkles = smoothstep(best_response, 0.85, 3.6)
    return wrinkles * smoothstep(clean_weight, 0.15, 0.50)


def _band_limited_pore_grain(
    shape: tuple[int, int],
    sigma_h: float,
    seed: int,
) -> FloatMap:
    """Deterministic band-limited zero-mean micro-texture matching natural pore frequency."""
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    noise = rng.standard_normal(shape, dtype=np.float32)
    fine = cv2.GaussianBlur(noise, (0, 0), max(0.45, sigma_h * 0.50))
    coarse = cv2.GaussianBlur(fine, (0, 0), max(0.95, sigma_h * 1.45))
    band = fine - coarse
    std = float(np.std(band))
    return band / max(std, 1e-5)


def _sculpt_pores(
    band_h_l: FloatMap,
    core: np.ndarray,
    ridge_map: FloatMap,
    erase_w: FloatMap,
    local_valley: FloatMap,
    s_mid: float,
    tex_keep: float,
    face_width: float,
    sigma_h: float,
) -> FloatMap:
    """Keep fine-band intermediates out of the later tone and color passes."""
    shape = band_h_l.shape
    # --- Band H: Preserve fine micro-pores cleanly (no reverse noise amplification > 100%) ---
    clean_non_ridge = core & (ridge_map < 0.20)
    sample_pool = band_h_l[clean_non_ridge] if int(np.count_nonzero(clean_non_ridge)) >= 32 else band_h_l[core]
    mad_h = float(np.median(np.abs(sample_pool - float(np.median(sample_pool)))))
    tau_h = float(np.clip(1.4826 * mad_h, 0.25, 3.2))

    neg_val = np.maximum(0.0, -band_h_l)
    valley_thresh = tau_h * (1.90 - 1.55 * erase_w)
    excess_neg = np.maximum(0.0, neg_val - valley_thresh)
    clamp_ratio = np.clip(0.92 * erase_w, 0.0, 0.97)
    direct_ridge_damp = np.clip(erase_w * (0.35 + 0.65 * ridge_map) * 0.88, 0.0, 0.94)
    new_neg = (neg_val - excess_neg * clamp_ratio) * (1.0 - direct_ridge_damp)

    pore_active = np.clip(
        np.maximum(erase_w * 0.85, np.maximum(local_valley * 0.40, s_mid * 0.85)),
        0.0,
        1.0,
    )
    eff_tex_keep = 1.0 - (1.0 - tex_keep) * pore_active
    new_h_l = np.where(band_h_l < 0.0, -new_neg * eff_tex_keep, band_h_l * eff_tex_keep)

    # Strictly bounded micro-grain infill ONLY where deep linear creases were heavily suppressed,
    # never amplifying healthy skin HF_std above source noise floor.
    suppressed_amount = np.maximum(0.0, new_h_l - band_h_l)
    if tau_h > 0.65 and float(np.max(suppressed_amount)) > 0.85:
        seed = int(round(face_width * 17.0) + shape[0] * 31 + shape[1] * 97)
        grain = _band_limited_pore_grain(shape, sigma_h, seed)
        fill_weight = (
            smoothstep(suppressed_amount, 0.85, 2.6)
            * smoothstep(erase_w, 0.42, 0.85)
            * eff_tex_keep
        )
        new_h_l = np.clip(
            new_h_l + grain * (tau_h * 0.24) * fill_weight,
            -np.maximum(np.abs(band_h_l), tau_h * 1.2),
            np.maximum(np.abs(band_h_l), tau_h * 1.2),
        )
    return new_h_l


def sculpt_skin_bands(
    image: RGBImage,
    clean_skin_mask: Mask,
    *,
    face_width: float,
    smooth_mid_strength: float = 0.0,
    wrinkle_strength: float = 0.0,
    preserve_texture: float = 0.94,
    active_region_mask: FloatMap | None = None,
    wrinkle_zone_map: FloatMap | None = None,
    valley_lift_map: FloatMap | None = None,
    aegyo_sal_protect: FloatMap | None = None,
    anatomy_protect_map: FloatMap | None = None,
    dimple_protect_map: FloatMap | None = None,
    makeup_protect_map: FloatMap | None = None,
    mid_face_lift_map: FloatMap | None = None,
    mid_face_lift_strength: float = 0.0,
    strict_ridge_gate: bool = True,
) -> RGBImage:
    """Decompose skin into H / M_fine / M_struct / L bands for localized or global crease sculpting.

    When `active_region_mask` is provided (e.g. under-eye or nasolabial corridors), pixels outside
    the corridor remain bit-exact untouched so local specialties never over-smooth the full face.
    """
    if (
        not np.any(clean_skin_mask)
        or (
            smooth_mid_strength <= 0.0
            and wrinkle_strength <= 0.0
            and mid_face_lift_strength <= 0.0
            and valley_lift_map is None
        )
    ):
        return image.copy()

    shape = image.shape[:2]
    weight = clean_skin_mask.astype(np.float32) / 255.0
    fade_edge = smoothstep(weight, 0.06, 0.42)
    if active_region_mask is not None:
        region_alpha = np.clip(active_region_mask, 0.0, 1.0) * fade_edge
        if float(region_alpha.max()) < 0.002:
            return image.copy()
        # Tight ROI crop with full 3-sigma filter support padding avoids recomputing
        # multi-scale Hessian + Gaussian pyramids over untouched facial regions.
        ys, xs = np.nonzero(region_alpha > 0.002)
        pad = max(24, round(face_width * 0.16))
        sy0 = max(0, int(ys.min()) - pad)
        sy1 = min(shape[0], int(ys.max()) + 1 + pad)
        sx0 = max(0, int(xs.min()) - pad)
        sx1 = min(shape[1], int(xs.max()) + 1 + pad)
        if (sy1 - sy0) * (sx1 - sx0) < int(shape[0] * shape[1] * 0.72):
            sub_sl = np.s_[sy0:sy1, sx0:sx1]
            sub_out = sculpt_skin_bands(
                image[sub_sl],
                clean_skin_mask[sub_sl],
                face_width=face_width,
                smooth_mid_strength=smooth_mid_strength,
                wrinkle_strength=wrinkle_strength,
                preserve_texture=preserve_texture,
                active_region_mask=active_region_mask[sub_sl],
                wrinkle_zone_map=wrinkle_zone_map[sub_sl] if wrinkle_zone_map is not None else None,
                valley_lift_map=valley_lift_map[sub_sl] if valley_lift_map is not None else None,
                aegyo_sal_protect=aegyo_sal_protect[sub_sl] if aegyo_sal_protect is not None else None,
                anatomy_protect_map=anatomy_protect_map[sub_sl] if anatomy_protect_map is not None else None,
                dimple_protect_map=dimple_protect_map[sub_sl] if dimple_protect_map is not None else None,
                makeup_protect_map=makeup_protect_map[sub_sl] if makeup_protect_map is not None else None,
                mid_face_lift_map=mid_face_lift_map[sub_sl] if mid_face_lift_map is not None else None,
                mid_face_lift_strength=mid_face_lift_strength,
                strict_ridge_gate=strict_ridge_gate,
            )
            result = image.copy()
            result[sub_sl] = sub_out
            return result
    else:
        region_alpha = fade_edge

    core = clean_skin_mask > 127
    if not np.any(core):
        return image.copy()

    lab = rgb_to_lab(image)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Normalized-convolution source weights exclude transition edges & jet-black frames/nostrils
    # so dark accessory borders can never bleed gray haze into adjacent bright skin.
    skin_l_med = float(np.median(light[core]))
    pure_skin_w = smoothstep(weight, 0.42, 0.88)
    non_dark_artifact = smoothstep(light, 18.0, 34.0) if skin_l_med > 44.0 else np.ones(shape, dtype=np.float32)
    sample_w = np.clip(pure_skin_w * non_dark_artifact, 0.0, 1.0)
    if float(sample_w.max()) < 0.05:
        sample_w = weight

    sigma_infill = max(2.0, face_width * 0.012)
    l_fill = infill_masked_channel(light, sample_w, sigma_infill)

    # Detect linear creases first so non-crease skin envelopes aren't pulled down by parallel wrinkles.
    ridge_map = detect_linear_wrinkles(l_fill, weight, face_width)
    empty = np.zeros(shape, dtype=np.float32)
    zone_w = np.clip(wrinkle_zone_map, 0.0, 1.0) if wrinkle_zone_map is not None else empty
    valley_w = np.clip(valley_lift_map, 0.0, 1.0) if valley_lift_map is not None else empty
    aegyo_prot = np.clip(aegyo_sal_protect, 0.0, 1.0) if aegyo_sal_protect is not None else empty
    anat_prot = np.clip(anatomy_protect_map, 0.0, 1.0) if anatomy_protect_map is not None else empty
    dimple_prot = np.clip(dimple_protect_map, 0.0, 1.0) if dimple_protect_map is not None else empty
    makeup_prot = np.clip(makeup_protect_map, 0.0, 1.0) if makeup_protect_map is not None else empty

    if float(dimple_prot.max()) > 0.01:
        dimple_att = 1.0 - 0.88 * dimple_prot
        zone_w = zone_w * dimple_att
        valley_w = valley_w * dimple_att
        ridge_map = ridge_map * dimple_att

    s_mid = float(np.clip(smooth_mid_strength, 0.0, 1.0))
    s_wrinkle = float(np.clip(wrinkle_strength, 0.0, 1.0))
    tex_keep = float(np.clip(preserve_texture, 0.72, 1.0))

    # Downweight detected dark ridges when computing the clean surrounding skin surface reference.
    clean_surface_w = np.clip(
        sample_w * (1.0 - 0.88 * np.maximum(ridge_map * max(0.35, s_wrinkle), zone_w * ridge_map)),
        0.0,
        1.0,
    ) * (sample_w > 0.02)

    # Fine micro-pore band H (~1.9px at 660px face_w) stays strictly intact outside creases;
    # M_fine captures 2..6px bumps/dry lines, while M_struct covers 6..25px mottled blotches & folds.
    sigma_h = max(0.85, min(2.15, face_width * 0.0029))
    sigma_m1 = max(2.0, face_width * 0.0110)
    sigma_m2 = max(6.0, face_width * 0.052)

    def _decompose(
        ch: FloatMap, ch_fallback: FloatMap, sample_w: FloatMap, clean_surface_w: FloatMap,
    ) -> tuple[FloatMap, FloatMap, FloatMap, FloatMap]:
        h_low = _normalized_gauss(ch, sample_w, sigma_h, ch_fallback)
        m1_low = _normalized_gauss(h_low, clean_surface_w, sigma_m1, ch_fallback)
        m2_low = _normalized_gauss(m1_low, clean_surface_w, sigma_m2, m1_low)
        return ch - h_low, h_low - m1_low, m1_low - m2_low, m2_low

    a_fill = infill_masked_channel(red, sample_w, sigma_infill)
    b_fill = infill_masked_channel(yellow, sample_w, sigma_infill)
    band_h_l, m_fine_l, m_struct_l, l_m2 = _decompose(light, l_fill, sample_w, clean_surface_w)
    band_h_a, m_fine_a, m_struct_a, a_m2 = _decompose(red, a_fill, sample_w, clean_surface_w)
    band_h_b, m_fine_b, m_struct_b, b_m2 = _decompose(yellow, b_fill, sample_w, clean_surface_w)
    # A full-size face can span millions of pixels. Release the support
    # maps before the high-frequency and color passes allocate their own.
    del l_fill, a_fill, b_fill, sample_w, clean_surface_w
    del pure_skin_w, non_dark_artifact, weight, fade_edge
    l_m1 = l_m2 + m_struct_l

    # Guard stray dark lashes/eyeliner & dark rim edges without blocking normal wrinkles or backlit skin shadows.
    feature_keep = np.maximum(
        smoothstep(skin_l_med - light, 34.0, 44.0) * smoothstep(28.0 - light, 0.0, 10.0),
        smoothstep(l_m1 - light, 18.0, 28.0) * smoothstep(45.0 - light, 0.0, 12.0),
    )
    del l_m1
    anat_prot = np.clip(np.maximum(anat_prot, feature_keep), 0.0, 1.0)

    # Within localized corridors (nasolabial / under-eye), keep Band H & M_fine pore attenuation
    # anchored on detected linear ridges when strict_ridge_gate=True; for broader perioral shadow/bracket
    # corridors (strict_ridge_gate=False), allow softer grayish folds to be sculpted cleanly too.
    local_valley = valley_w
    local_zone = zone_w
    if active_region_mask is not None:
        if strict_ridge_gate:
            ridge_gate = 0.02 + 0.98 * smoothstep(ridge_map, 0.22, 0.56)
        else:
            ridge_gate = 0.46 + 0.54 * smoothstep(ridge_map, 0.14, 0.48)
        local_valley = valley_w * ridge_gate
        local_zone = zone_w * ridge_gate

    # Strong bipolar aegyo-sal guard (> 0.55) preserves both the bright cushion AND its paired shadow line.
    aegyo_shadow_guard = 1.0 - 0.90 * smoothstep(aegyo_prot, 0.52, 0.82)

    # Suppress high-frequency dark lines ONLY along linear creases / anatomical wrinkle zones.
    ridge_suppress = np.clip(ridge_map * 0.95 + local_zone * 0.85, 0.0, 1.0)
    erase_w = np.clip(
        np.maximum(s_wrinkle * ridge_suppress, local_zone * (0.62 + 0.38 * ridge_map)),
        0.0,
        0.97,
    ) * (1.0 - 0.97 * anat_prot) * (1.0 - 0.88 * dimple_prot) * aegyo_shadow_guard

    new_h_l = _sculpt_pores(
        band_h_l, core, ridge_map, erase_w, local_valley,
        s_mid, tex_keep, face_width, sigma_h,
    )
    del band_h_l

    # --- Band M_fine: Smooth mid-frequency bumps & patchiness without flattening micro-relief ---
    damp_protect = np.clip((1.0 - 0.96 * anat_prot) * (1.0 - 0.86 * dimple_prot), 0.04, 1.0)
    fine_texture_room = 0.68 + 0.32 * np.clip(ridge_map * 1.35 + zone_w * 0.85, 0.0, 1.0)
    # A high texture setting should also retain visible relief between the
    # pore band and broad facial shading. Keep full smoothing on colored
    # patches and creases, and leave targeted under-eye / smile-line work alone.
    luma_mid: float | FloatMap = s_mid
    if active_region_mask is None and s_mid > 0 and tex_keep > 0.72:
        color_detail = np.maximum(
            np.hypot(m_fine_a, m_fine_b), 0.65 * np.hypot(m_struct_a, m_struct_b),
        )
        patch = smoothstep(color_detail, 0.9, 3.6) * (1.0 - makeup_prot)
        repair = np.maximum(patch, ridge_map)
        protect = 0.78 * ((tex_keep - 0.72) / 0.28) * (1.0 - 0.55 * s_mid)
        luma_mid = s_mid * (1.0 - protect * (1.0 - repair))
        del color_detail, patch, repair
    eff_mid_fine = luma_mid * fine_texture_room
    att_fine_neg = np.clip(
        (0.56 * eff_mid_fine + 0.80 * local_valley + 0.56 * erase_w) * damp_protect * aegyo_shadow_guard,
        0.0,
        0.92,
    )
    att_fine_pos = np.clip(
        (0.40 * eff_mid_fine + 0.36 * local_valley) * (1.0 - 0.82 * aegyo_prot) * damp_protect,
        0.0,
        0.70,
    )
    new_m_fine_l = np.where(
        m_fine_l < 0.0,
        m_fine_l * (1.0 - att_fine_neg),
        m_fine_l * (1.0 - att_fine_pos),
    )
    # Decouple chroma from luma wrinkle smoothing and strictly shield blush/eyeshadow regions.
    chroma_protect = damp_protect * (1.0 - np.clip(makeup_prot * 1.25, 0.0, 1.0))
    att_fine_chroma = np.clip((0.28 * (s_mid * fine_texture_room) + 0.36 * local_valley) * chroma_protect, 0.0, 0.50)
    new_m_fine_a = m_fine_a * (1.0 - att_fine_chroma)
    new_m_fine_b = m_fine_b * (1.0 - att_fine_chroma)

    # --- Band M_struct: Preserve 3D cheek/jaw/nose shading; target only narrow folds & subtle mottle ---
    contour_guard = 1.0 - smoothstep(np.abs(m_struct_l), 4.2, 10.5) * (1.0 - np.clip(valley_w * 1.05, 0.0, 1.0))
    att_struct_neg = np.clip(
        (0.50 * luma_mid * contour_guard + 0.78 * valley_w + 0.42 * s_wrinkle * ridge_map)
        * damp_protect
        * aegyo_shadow_guard,
        0.0,
        0.84,
    )
    att_struct_pos = np.clip(0.40 * luma_mid * contour_guard * damp_protect, 0.0, 0.46) * (1.0 - 0.85 * aegyo_prot)
    new_m_struct_l = np.where(
        m_struct_l < 0.0,
        m_struct_l * (1.0 - att_struct_neg),
        m_struct_l * (1.0 - att_struct_pos),
    )
    att_struct_chroma = np.clip((0.24 * s_mid * contour_guard + 0.34 * valley_w) * chroma_protect, 0.0, 0.44)
    new_m_struct_a = m_struct_a * (1.0 - att_struct_chroma)
    new_m_struct_b = m_struct_b * (1.0 - att_struct_chroma)

    # --- Band L Base: Subtle mid-face & perioral volume lift (restrained so cheeks stay 3D) ---
    lift_base = np.zeros(shape, dtype=np.float32)
    if mid_face_lift_strength > 0.0 and mid_face_lift_map is not None:
        s_lift = float(np.clip(mid_face_lift_strength, 0.0, 1.0))
        zone_lift = np.clip(mid_face_lift_map, 0.0, 1.0) * damp_protect
        skin_l_p75 = float(np.percentile(l_m2[core], 75))
        shadow_room = smoothstep(skin_l_p75 - l_m2 + 2.0, 0.0, 14.0)
        headroom = 1.0 - smoothstep(light, 76.0, 90.0)
        lift_base = (0.75 + 1.65 * shadow_room) * zone_lift * s_lift * headroom

    out_l = np.clip(l_m2 + new_m_struct_l + new_m_fine_l + new_h_l + lift_base, 0.0, 100.0)
    # Cap extreme single-pixel lightening so accidental black lashes never turn bright skin-tone.
    out_l = np.minimum(out_l, light + 22.0)
    out_a = a_m2 + new_m_struct_a + new_m_fine_a + band_h_a
    out_b = b_m2 + new_m_struct_b + new_m_fine_b + band_h_b

    # These last operations are pointwise. Convert a few rows at a time so
    # the stacked Lab, RGB and blending buffers never coexist at face size.
    out = image.copy()
    for top in range(0, shape[0], 128):
        rows = slice(top, top + 128)
        changed = region_alpha[rows] > 0.002
        if not np.any(changed):
            continue
        converted = lab_to_rgb(np.stack((out_l[rows], out_a[rows], out_b[rows]), axis=-1))
        alpha = (region_alpha[rows] * (1.0 - 0.90 * feature_keep[rows]))[..., None]
        blended = image[rows].astype(np.float32) * (1.0 - alpha) + converted.astype(np.float32) * alpha
        out[rows][changed] = np.rint(np.clip(blended[changed], 0.0, 255.0)).astype(np.uint8)
    return out
