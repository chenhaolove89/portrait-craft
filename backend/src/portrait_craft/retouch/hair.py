"""AI semantic hair retouching (Route B-2): scalp hair-part filling & luminous hair shine.

Driven by AI FaceParsing hair/skin/hat masks and normalized 0..1 user parameters.
Zero slider always returns an untouched copy. Hair volume (crown lift) lives in geometry.py
so all warps compose in a single native float32 remap pass without double interpolation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.skin_sculpt import (
    _fast_gaussian_blur,
    effective_face_width,
    face_axes,
    weighted_blur,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

FloatMap = NDArray[np.float32]


def _resolve_hair_mask(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    face_width: float,
    face_parsing: FaceParsingMaps | None,
) -> tuple[FloatMap, FloatMap, NDArray[np.float32], NDArray[np.float32]]:
    """Return (hair_weight, crown_region, right_axis, down_axis) excluding face oval, hats & clips."""
    h, w = image.shape[:2]
    right_axis, down_axis, _ = face_axes(landmarks)

    oval_pts = np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)
    oval_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(oval_mask, [oval_pts], 255)
    oval_pad = max(2, round(face_width * 0.015))
    ok = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (oval_pad * 2 + 1, oval_pad * 2 + 1))
    oval_soft = cv2.GaussianBlur(cv2.dilate(oval_mask, ok).astype(np.float32) / 255.0, (0, 0), max(1.2, oval_pad * 0.7))

    # Build crown/scalp-part search band above forehead top (landmark 10).
    forehead_top = landmarks[10]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rel_x = (xx - forehead_top[0]) * right_axis[0] + (yy - forehead_top[1]) * right_axis[1]
    rel_up = -((xx - forehead_top[0]) * down_axis[0] + (yy - forehead_top[1]) * down_axis[1])
    crown_h = smoothstep(rel_up, -face_width * 0.04, face_width * 0.08) * (
        1.0 - smoothstep(rel_up, face_width * 0.45, face_width * 0.75)
    )
    crown_w = 1.0 - smoothstep(np.abs(rel_x), face_width * 0.36, face_width * 0.58)
    crown_region = (crown_h * crown_w * (1.0 - oval_soft)).astype(np.float32)

    if face_parsing is not None and float(face_parsing.hair.max()) > 0.25:
        hair_prob = np.clip(face_parsing.hair, 0.0, 1.0)
        excl = np.clip(
            face_parsing.hat * 1.4
            + face_parsing.earrings * 1.4
            + face_parsing.clothing
            + face_parsing.eyeglass_frame * 1.4,
            0.0,
            1.0,
        )
        hair_w = hair_prob * (1.0 - excl) * (1.0 - oval_soft * 0.92)
    else:
        # Geometric fallback when SegFormer is not installed: dark/rich hair crown outside face oval.
        lab = rgb_to_lab(image)
        light = lab[:, :, 0]
        core_skin = skin_mask > 170
        skin_l = float(np.median(light[core_skin])) if int(np.count_nonzero(core_skin)) >= 24 else 68.0
        # Hair around head crown extending slightly outward along sides & top
        head_hull = np.vstack((
            landmarks[list(FACE_OVAL)],
            forehead_top - down_axis * (face_width * 0.65) - right_axis * (face_width * 0.58),
            forehead_top - down_axis * (face_width * 0.65) + right_axis * (face_width * 0.58),
        ))
        head_bin = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(head_bin, cv2.convexHull(np.rint(head_hull).astype(np.int32)), 255)
        hair_luma = 1.0 - smoothstep(light, max(28.0, skin_l - 12.0), max(46.0, skin_l + 6.0))
        head_region = (head_bin.astype(np.float32) / 255.0) * (1.0 - oval_soft)
        dark_hair = head_region * hair_luma
        # Close narrow silver/white strands embedded inside darker hair without grabbing open bright sky.
        close_r = max(3, min(14, round(face_width * 0.025)))
        ck_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1))
        closed_bin = cv2.morphologyEx((dark_hair > 0.32).astype(np.uint8) * 255, cv2.MORPH_CLOSE, ck_h)
        closed_soft = cv2.GaussianBlur(closed_bin.astype(np.float32) / 255.0, (0, 0), 1.0)
        hair_w = np.maximum(dark_hair, closed_soft * head_region)

    return np.clip(hair_w, 0.0, 1.0), np.clip(crown_region, 0.0, 1.0), right_axis, down_axis


_RIGHT_BROW_TOP_IDX: tuple[int, ...] = (70, 63, 105, 66, 107)
_LEFT_BROW_TOP_IDX: tuple[int, ...] = (336, 296, 334, 293, 300)


def _build_baby_hair_lut(seed: int = 20261210, size_u: int = 256, size_v: int = 256) -> FloatMap:
    """Precompute a non-periodic single-direction baby-hair micro-fluff LUT (zero moire at 200% zoom)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=(size_v, size_u)).astype(np.float32)
    pad = 36
    padded = np.pad(noise, ((pad, pad), (pad, pad)), mode="wrap")
    wisps = cv2.GaussianBlur(padded, (0, 0), sigmaX=11.0, sigmaY=0.90)[pad : pad + size_v, pad : pad + size_u]
    fine = cv2.GaussianBlur(padded, (0, 0), sigmaX=5.0, sigmaY=0.60)[pad : pad + size_v, pad : pad + size_u]
    merged = 0.65 * wisps + 0.35 * fine
    std = max(1e-4, float(merged.std()))
    return np.clip(merged / (std * 2.2), -1.0, 1.0).astype(np.float32)


_BABY_HAIR_LUT: FloatMap = _build_baby_hair_lut()


def _apply_hairline_fluff_fill(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    face_width: float,
    strength: float,
    right_axis: NDArray[np.float32],
    down_axis: NDArray[np.float32],
    *,
    face_parsing: FaceParsingMaps | None = None,
    protect_mask: FloatMap | None = None,
) -> RGBImage:
    """Restrained M-shaped receding hairline corner fluff & scalp micro-transition fill (Route H3).

    Anti-wig-edge invariants:
    - Strictly zero geometric warping (preserves native facial thirds / bone structure 100%).
    - Locks tightly onto the narrow M-temple concave band where hair meets upper forehead skin;
      center clean forehead and brow regions are hard-shielded.
    - Samples neighboring native hair Lab tone + synthesizes sub-pixel anisotropic baby-hair
      micro-fluff fading exponentially into native forehead pore texture (zero hard black border,
      zero muddy gray blotches).
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.001 or face_width < 24.0 or len(landmarks) <= 338:
        return image

    h, w = image.shape[:2]
    forehead_top = landmarks[10]
    brow_pts = landmarks[list(_RIGHT_BROW_TOP_IDX + _LEFT_BROW_TOP_IDX)]
    brow_min_down = float(np.min((brow_pts - forehead_top) @ down_axis))
    # Hard safety floor above eyebrows so lower/mid forehead stays 100% untouched.
    brow_safe_limit = max(face_width * 0.04, brow_min_down - face_width * 0.14)

    # Tight forehead + M-temple ROI (generous upward reach covers high M-shaped receding hairline arches).
    rx_span = face_width * 0.72
    up_span = face_width * 0.56
    dn_span = max(face_width * 0.24, brow_safe_limit + face_width * 0.06)
    corners = np.array([
        forehead_top - right_axis * rx_span - down_axis * up_span,
        forehead_top + right_axis * rx_span - down_axis * up_span,
        forehead_top - right_axis * rx_span + down_axis * dn_span,
        forehead_top + right_axis * rx_span + down_axis * dn_span,
    ], dtype=np.float32)
    x0 = max(0, int(np.floor(float(corners[:, 0].min()))))
    y0 = max(0, int(np.floor(float(corners[:, 1].min()))))
    x1 = min(w, int(np.ceil(float(corners[:, 0].max()))))
    y1 = min(h, int(np.ceil(float(corners[:, 1].max()))))
    if x1 - x0 < 16 or y1 - y0 < 12:
        return image

    rh, rw = y1 - y0, x1 - x0
    sub_rgb = image[y0:y1, x0:x1]
    sub_skin_u8 = skin_mask[y0:y1, x0:x1]
    lab = rgb_to_lab(sub_rgb)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Reference forehead skin lightness/chroma from clean lower-forehead skin.
    skin_core = sub_skin_u8 > 150
    if int(np.count_nonzero(skin_core)) < 24:
        return image
    skin_l_med = float(np.median(l_ch[skin_core]))
    skin_a_med = float(np.median(a_ch[skin_core]))
    skin_b_med = float(np.median(b_ch[skin_core]))

    # Build forehead anatomical coordinates (x_rel across temples, d_rel downward from landmark 10) first
    # so both SegFormer and geometric-fallback hair localization respect exact brow safety & 3/4 yaw temples.
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - float(forehead_top[0])
    dy = yy - float(forehead_top[1])
    x_rel = dx * float(right_axis[0]) + dy * float(right_axis[1])
    d_rel = dx * float(down_axis[0]) + dy * float(down_axis[1])

    # Obtain unclipped raw hair & skin semantic probability maps along the forehead boundary.
    if face_parsing is not None and face_parsing.hair.shape == (h, w) and float(face_parsing.hair[y0:y1, x0:x1].max()) > 0.25:
        raw_hair = np.clip(face_parsing.hair[y0:y1, x0:x1], 0.0, 1.0)
        excl = np.clip(
            face_parsing.hat[y0:y1, x0:x1] * 1.4
            + face_parsing.eyeglass_frame[y0:y1, x0:x1] * 1.4
            + face_parsing.clothing[y0:y1, x0:x1],
            0.0,
            1.0,
        )
        raw_hair = raw_hair * (1.0 - excl)
        raw_skin = np.clip(
            np.maximum(face_parsing.skin[y0:y1, x0:x1], sub_skin_u8.astype(np.float32) / 255.0),
            0.0,
            1.0,
        )
    else:
        # Geometric fallback when SegFormer is absent: detect genuine dark hair along upper forehead/temples
        # (strictly above brow_safe_limit so eyebrows are never mistaken for hairline, while allowing real
        # temple hair overlapping the FACE_OVAL boundary on 3/4 portraits to remain accurately detected).
        oval_u8 = np.zeros((rh, rw), dtype=np.uint8)
        local_oval = np.rint(landmarks[list(FACE_OVAL)] - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
        if len(np.unique(local_oval, axis=0)) >= 3:
            cv2.fillPoly(oval_u8, [local_oval], 255)
        raw_skin = np.maximum(
            sub_skin_u8.astype(np.float32) / 255.0,
            cv2.GaussianBlur(oval_u8.astype(np.float32) / 255.0, (0, 0), max(1.5, face_width * 0.01)),
        )
        above_brows = 1.0 - smoothstep(d_rel, brow_safe_limit * 0.85, brow_safe_limit * 1.15)
        dark_prob = 1.0 - smoothstep(l_ch, max(20.0, skin_l_med - 22.0), max(34.0, skin_l_med - 8.0))
        raw_hair = np.clip(dark_prob * above_brows, 0.0, 1.0)

    # Identify solid native hair roots inside ROI.
    hair_solid = (raw_hair >= 0.48) & (l_ch <= max(44.0, skin_l_med - 7.0))
    if int(np.count_nonzero(hair_solid)) < 24:
        return image

    # Pose-adaptive left/right M-temple lateral bounds anchored to actual FaceMesh temple landmarks
    # (103/54 on image-left temple, 332/284 on image-right temple) so 3/4 yaw portraits align accurately.
    r_outer_x = float(np.max(np.abs((landmarks[[103, 54, 21]] - forehead_top) @ right_axis))) / max(16.0, face_width)
    l_outer_x = float(np.max(np.abs((landmarks[[332, 284, 251]] - forehead_top) @ right_axis))) / max(16.0, face_width)
    r_outer_x = float(np.clip(r_outer_x, 0.30, 0.62))
    l_outer_x = float(np.clip(l_outer_x, 0.30, 0.62))

    x_norm = x_rel / max(16.0, face_width)
    r_side_peak = smoothstep(-x_norm, r_outer_x * 0.28, r_outer_x * 0.56) * (
        1.0 - smoothstep(-x_norm, r_outer_x * 1.04, r_outer_x * 1.24)
    )
    l_side_peak = smoothstep(x_norm, l_outer_x * 0.28, l_outer_x * 0.56) * (
        1.0 - smoothstep(x_norm, l_outer_x * 1.04, l_outer_x * 1.24)
    )
    temple_peak = np.maximum(r_side_peak, l_side_peak)
    abs_x_norm = np.abs(x_norm)
    center_whisper = (1.0 - smoothstep(abs_x_norm, 0.08, 0.20)) * 0.20
    lateral_w = np.clip(np.maximum(temple_peak, center_whisper), 0.0, 1.0)
    # Allow M-temples to curve slightly lower along the upper temple arch while keeping center forehead strictly clean.
    temple_drop = np.clip(temple_peak * face_width * 0.16, 0.0, brow_safe_limit * 0.68)
    lower_start = np.minimum(face_width * 0.08 + temple_drop, brow_safe_limit * 0.72)
    lower_end = np.minimum(face_width * 0.16 + temple_drop, brow_safe_limit * 0.96)
    vertical_w = (
        smoothstep(d_rel, -face_width * 0.52, -face_width * 0.24)
        * (1.0 - smoothstep(d_rel - lower_start, 0.0, np.maximum(4.0, lower_end - lower_start)))
    )
    m_zone = lateral_w * vertical_w
    if float(m_zone.max()) < 0.05:
        return image

    # Scale transition band width proportionally to face_width so 24MP portraits get authentic baby-hair reach.
    band_depth = float(np.clip(face_width * 0.060, 4.0, 96.0))
    dist_out = cv2.distanceTransform((~hair_solid).astype(np.uint8), cv2.DIST_L2, 3)
    dist_norm = dist_out / max(2.0, band_depth)

    # Outer baby-hair fade band: smooth exponential decay from hairline root -> 0.0 (zero hard wig border).
    outer_decay = np.exp(-2.1 * np.power(np.clip(dist_norm, 0.0, 2.0), 1.25)).astype(np.float32)
    outer_decay *= (1.0 - smoothstep(dist_norm, 0.65, 1.0)) * (dist_out > 0.0).astype(np.float32)

    # Inner sparse scalp show-through band: pixels inside soft hair edge that still show pale scalp.
    inner_sparse = smoothstep(raw_hair, 0.14, 0.55) * (1.0 - smoothstep(raw_hair, 0.65, 0.92))
    scalp_pale = smoothstep(l_ch, max(24.0, skin_l_med - 24.0), max(38.0, skin_l_med - 6.0))
    inner_band = inner_sparse * scalp_pale

    # Skin/edge fence ensures background sky/wall outside head is NEVER darkened.
    skin_dil_r = max(3, int(round(band_depth * 0.65)))
    skin_support = cv2.dilate(
        (raw_skin > 0.22).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (skin_dil_r * 2 + 1, skin_dil_r * 2 + 1)),
    )
    skin_fence = cv2.GaussianBlur(skin_support.astype(np.float32) / 255.0, (0, 0), max(1.2, skin_dil_r * 0.45))

    # Protect bright hair accessories / glasses / pure white background.
    hair_l_med = float(np.median(l_ch[hair_solid]))
    hair_a_med = float(np.median(a_ch[hair_solid]))
    hair_b_med = float(np.median(b_ch[hair_solid]))
    # Very pale blonde/platinum hair has minimal scalp contrast -> keep ultra subtle.
    contrast_scale = 0.35 if skin_l_med - hair_l_med < 6.0 else 1.0

    # Sample local neighboring hair color smoothly via weighted blur from solid hair roots.
    hair_sample_w = hair_solid.astype(np.float32)
    sample_sigma = max(4.0, band_depth * 1.4)
    w_support = _fast_gaussian_blur(hair_sample_w, sample_sigma)
    loc_hl = np.where(w_support > 1e-3, weighted_blur(l_ch, hair_sample_w, sample_sigma), hair_l_med)
    loc_ha = np.where(w_support > 1e-3, weighted_blur(a_ch, hair_sample_w, sample_sigma), hair_a_med)
    loc_hb = np.where(w_support > 1e-3, weighted_blur(b_ch, hair_sample_w, sample_sigma), hair_b_med)

    # Anti-muddy-gray chromatic target: keep soft translucent warmth between hair tone and skin tone,
    # slightly lighter than solid hair roots so baby hairs read as airy fine fluff instead of black ink.
    target_l = np.clip(loc_hl + np.maximum(4.0, (skin_l_med - loc_hl) * 0.18), 15.0, max(24.0, skin_l_med - 5.0))
    target_a = loc_ha * 0.72 + skin_a_med * 0.28
    target_b = loc_hb * 0.72 + skin_b_med * 0.28

    # Deterministic organic single-axis baby-hair micro-fluff aligned to natural temple sweep (zero moire at 200%).
    side_sign = np.where(x_rel >= 0.0, 1.0, -1.0).astype(np.float32)
    sweep_ang = np.float32(0.58)  # ~33 deg natural downward-outward temple sweep
    u_anat = (np.abs(x_rel) * float(np.cos(sweep_ang)) + d_rel * float(np.sin(sweep_ang))) / max(16.0, face_width)
    v_anat = (-np.abs(x_rel) * float(np.sin(sweep_ang)) + d_rel * float(np.cos(sweep_ang))) / max(16.0, face_width)
    phase_side = np.where(side_sign > 0.0, 0.0, 0.43).astype(np.float32)
    lh, lw = _BABY_HAIR_LUT.shape
    map_x = np.mod((u_anat * 2.8 + phase_side) * lw, float(lw)).astype(np.float32)
    map_y = np.mod((v_anat * 16.0 + phase_side * 1.7) * lh, float(lh)).astype(np.float32)
    fluff_wave = cv2.remap(_BABY_HAIR_LUT, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    # Wispy tips: farther from solid hair, only finer wispy fluff peaks survive while gaps stay pure skin.
    fluff_base = np.clip(0.58 - 0.32 * np.clip(dist_norm, 0.0, 1.0), 0.20, 0.58)
    fluff_mod = np.clip(fluff_base + 0.42 * fluff_wave, 0.14, 1.0).astype(np.float32)

    raw_band = np.maximum(outer_decay * fluff_mod, inner_band * (0.58 + 0.42 * fluff_mod))
    # Gentle edge feather ensures zero step jump in gradient at 200% zoom.
    raw_band = cv2.GaussianBlur(raw_band, (0, 0), max(0.75, min(1.8, face_width * 0.0035)))

    alpha = np.clip(
        raw_band * m_zone * skin_fence * scalp_pale * np.float32(0.70 * s * contrast_scale),
        0.0,
        0.72,
    )

    if protect_mask is not None and protect_mask.shape == (h, w):
        p_sub = np.clip(protect_mask[y0:y1, x0:x1].astype(np.float32), 0.0, 1.0)
        alpha = np.where(p_sub > 0.01, 0.0, alpha * (1.0 - p_sub))

    affected = alpha > 1e-3
    if not np.any(affected):
        return image

    # Frequency-separated forehead pore preservation: adjust low-frequency tone & add ultra-fine fluff
    # contrast while retaining 100% of native forehead skin pores.
    sigma_pore = max(1.4, face_width * 0.011)
    l_low = _fast_gaussian_blur(l_ch, sigma_pore)
    l_high = l_ch - l_low

    # Only gently converge bright pale scalp/edge downward toward translucent hair fluff (never lighten dark hair).
    delta_l = np.minimum(0.0, target_l - l_low) * alpha
    # Add whisper-fine micro-strand texture modulation proportional to alpha so 200% shows real baby hairs.
    contrast_norm = float(np.clip((skin_l_med - hair_l_med - 6.0) / 20.0, 0.0, 1.0))
    micro_strand = np.clip(fluff_wave, -1.0, 1.0) * np.float32(2.6 * contrast_norm) * alpha
    l_out = np.clip(l_low + delta_l + l_high + micro_strand, 0.0, 100.0)
    a_out = a_ch + (target_a - a_ch) * (alpha * 0.72)
    b_out = b_ch + (target_b - b_ch) * (alpha * 0.72)

    converted = lab_to_rgb(np.stack((l_out, a_out, b_out), axis=-1))
    out = image.copy()
    sub_out = out[y0:y1, x0:x1]
    sub_out[affected] = converted[affected]
    return out


def refine_hair(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    part_fill_strength: float = 0.0,
    shine_strength: float = 0.0,
    white_hair_darken_strength: float = 0.0,
    root_touchup_strength: float = 0.0,
    hairline_fluff_fill_strength: float = 0.0,
    face_parsing: FaceParsingMaps | None = None,
    protect_mask: FloatMap | None = None,
) -> RGBImage:
    """Fill hair-part gaps, M-temple hairline micro-fluff, silver hairs, dyed roots, and silky shine."""
    s_part = float(np.clip(part_fill_strength, 0.0, 1.0))
    s_shine = float(np.clip(shine_strength, 0.0, 1.0))
    s_white = float(np.clip(white_hair_darken_strength, 0.0, 1.0))
    s_root = float(np.clip(root_touchup_strength, 0.0, 1.0))
    s_fluff = float(np.clip(hairline_fluff_fill_strength, 0.0, 1.0))
    if (
        s_part <= 0.0
        and s_shine <= 0.0
        and s_white <= 0.0
        and s_root <= 0.0
        and s_fluff <= 0.0
    ) or not np.any(skin_mask):
        return image.copy()

    h, w = image.shape[:2]
    face_width = effective_face_width(landmarks, skin_mask)
    if face_width < 24.0:
        return image.copy()

    working = image
    if s_fluff > 0.0:
        r_ax, d_ax, _ = face_axes(landmarks)
        working = _apply_hairline_fluff_fill(
            working,
            landmarks,
            skin_mask,
            face_width,
            s_fluff,
            r_ax,
            d_ax,
            face_parsing=face_parsing,
            protect_mask=protect_mask,
        )
        if s_part <= 0.0 and s_shine <= 0.0 and s_white <= 0.0 and s_root <= 0.0:
            return working.copy() if working is image else working

    hair_w, crown_region, _, _ = _resolve_hair_mask(
        working, landmarks, skin_mask, face_width, face_parsing,
    )
    if float(hair_w.max()) < 0.15:
        return working.copy() if working is image else working

    # Tight ROI crop around hair mask for fast processing on 24MP portraits.
    ys, xs = np.nonzero((hair_w > 0.04) | (crown_region > 0.08))
    if len(ys) < 32:
        return working.copy() if working is image else working
    pad = max(12, round(face_width * 0.08))
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)

    sub_img = working[y0:y1, x0:x1]
    sub_hair = hair_w[y0:y1, x0:x1]
    sub_crown = crown_region[y0:y1, x0:x1]

    lab = rgb_to_lab(sub_img)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    new_l = light.copy()
    new_a = a_ch.copy()
    new_b = b_ch.copy()
    changed_mask = np.zeros(light.shape, dtype=bool)

    # Protect bright crisp hairpins/clips/tiaras (wide bright solid objects; narrow white strands are not blocked).
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)
    clip_cand = smoothstep(light, 74.0, 88.0) * smoothstep(grad_mag, 6.0, 14.0)
    if float(clip_cand.max()) > 0.15:
        cp = max(2, min(10, round(face_width * 0.010)))
        open_r = max(2, min(8, round(face_width * 0.016)))
        ok_clip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_r * 2 + 1, open_r * 2 + 1))
        wide_clip = cv2.morphologyEx((clip_cand > 0.22).astype(np.uint8) * 255, cv2.MORPH_OPEN, ok_clip)
        if np.any(wide_clip):
            ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cp * 2 + 1, cp * 2 + 1))
            clip_guard = cv2.GaussianBlur(
                cv2.dilate(wide_clip, ck),
                (0, 0),
                max(1.0, cp * 0.6),
            ).astype(np.float32) / 255.0
        else:
            clip_guard = np.zeros_like(light)
    else:
        clip_guard = np.zeros_like(light)
    safe_hair = sub_hair * (1.0 - clip_guard)

    # 1) Hair-part scalp gap filling: locate bright skin-toned strips enclosed by hair inside crown_region.
    if s_part > 0.0 and float(sub_crown.max()) > 0.15:
        hair_core = safe_hair > 0.55
        if int(np.count_nonzero(hair_core)) >= 32:
            hair_l_p50 = float(np.median(light[hair_core]))
            # Dilate+close hair mask slightly so narrow exposed scalp slits between hair halves are enclosed.
            close_r = max(3, min(20, round(face_width * 0.032)))
            ck_part = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1))
            hair_closed = cv2.morphologyEx((safe_hair > 0.35).astype(np.uint8) * 255, cv2.MORPH_CLOSE, ck_part)
            enclosed = (hair_closed.astype(np.float32) / 255.0) * sub_crown * (1.0 - clip_guard)

            # Scalp pixels are visibly brighter than surrounding hair AND exhibit warm skin-like chroma
            # (or bright low-chroma scalp gleam), surrounded tightly by true hair strands.
            skin_core = skin_mask[y0:y1, x0:x1] > 160
            if int(np.count_nonzero(skin_core)) >= 16:
                ref_skin_a = float(np.median(a_ch[skin_core]))
                ref_skin_b = float(np.median(b_ch[skin_core]))
                ref_skin_l = float(np.median(light[skin_core]))
            else:
                ref_skin_a, ref_skin_b, ref_skin_l = 10.0, 12.0, max(58.0, hair_l_p50 + 22.0)

            scalp_chroma_dist = np.hypot(a_ch - ref_skin_a, b_ch - ref_skin_b)
            scalp_color_ok = 1.0 - smoothstep(scalp_chroma_dist, 14.0, 30.0)
            bright_over_hair = smoothstep(light - hair_l_p50, 9.0, 24.0) * smoothstep(
                light, max(28.0, ref_skin_l * 0.45), max(45.0, ref_skin_l * 0.72)
            )
            # Require nearby hair density so background sky above the head is never misclassified as scalp.
            hair_neighbor = _fast_gaussian_blur((safe_hair > 0.50).astype(np.float32), max(2.5, face_width * 0.028))
            surrounded_by_hair = smoothstep(hair_neighbor, 0.38, 0.72)

            part_raw = enclosed * bright_over_hair * scalp_color_ok * surrounded_by_hair
            part_soft = cv2.GaussianBlur(part_raw, (0, 0), max(0.9, face_width * 0.008)) * enclosed
            if float(part_soft.max()) >= 0.05:
                # Sample clean surrounding hair base color (excluding the bright scalp gap itself).
                clean_hair_w = np.clip(safe_hair * (1.0 - np.clip(part_soft * 2.5, 0.0, 1.0)), 0.0, 1.0)
                if float(clean_hair_w.max()) > 0.08:
                    ref_sig = max(4.0, face_width * 0.055)
                    target_l = weighted_blur(light, clean_hair_w, ref_sig)
                    target_a = weighted_blur(a_ch, clean_hair_w, ref_sig)
                    target_b = weighted_blur(b_ch, clean_hair_w, ref_sig)
                    # Blend scalp pixels smoothly toward natural hair roots while keeping fine strand texture.
                    fine_sig = max(0.7, min(1.8, face_width * 0.0045))
                    strand_detail = light - _fast_gaussian_blur(light, fine_sig)
                    alpha_p = np.clip(part_soft * np.float32(s_part * 0.82), 0.0, 0.82)
                    filled_l = np.clip(
                        light + (target_l - light) * alpha_p + strand_detail * (alpha_p * np.float32(0.35)),
                        0.0,
                        100.0,
                    )
                    new_l = filled_l
                    new_a = a_ch + (target_a - a_ch) * alpha_p
                    new_b = b_ch + (target_b - b_ch) * alpha_p
                    changed_mask |= alpha_p > 0.005

    # 2) White/gray hair natural darkening (silver strands -> local healthy hair tone, keeping strand texture).
    if s_white > 0.0 and float(safe_hair.max()) >= 0.15:
        hair_core = safe_hair > 0.45
        if int(np.count_nonzero(hair_core)) >= 32:
            base_l = float(np.percentile(new_l[hair_core], 35))
            p55_l = float(np.percentile(new_l[hair_core], 55))
            if base_l < 58.0:
                dark_sel = hair_core & (new_l <= max(base_l + 6.0, p55_l))
                base_a = float(np.median(new_a[dark_sel])) if np.any(dark_sel) else 0.0
                base_b = float(np.median(new_b[dark_sel])) if np.any(dark_sel) else 0.0

                strand_r = max(2, min(12, round(face_width * 0.016)))
                k_strand = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strand_r * 2 + 1, strand_r * 2 + 1))
                opened_l = cv2.morphologyEx(new_l, cv2.MORPH_OPEN, k_strand)
                top_hat = np.maximum(np.float32(0.0), new_l - opened_l)

                # Local dark-hair envelope respects studio lighting falloff without turning hair flat black.
                erode_r = max(3, min(14, round(face_width * 0.022)))
                k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
                local_dark_l = _fast_gaussian_blur(cv2.erode(new_l, k_erode), max(2.0, erode_r * 0.8))
                local_dark_l = np.minimum(local_dark_l, np.float32(p55_l + 6.0))

                chroma_mag = np.hypot(new_a, new_b)
                achromatic = np.float32(1.0) - smoothstep(chroma_mag, 7.5, 17.5)
                over_base = smoothstep(new_l - local_dark_l, 8.0, 22.0)
                strand_gate = smoothstep(top_hat, 4.5, 14.0)
                w_silver = np.clip(
                    safe_hair * strand_gate * over_base * achromatic * np.float32(s_white * 0.92),
                    np.float32(0.0),
                    np.float32(0.92),
                )
                if float(w_silver.max()) >= 0.02:
                    fine_sig = max(0.7, min(1.8, face_width * 0.004))
                    micro_tex = new_l - _fast_gaussian_blur(new_l, fine_sig)
                    target_l = np.clip(local_dark_l + micro_tex * np.float32(0.35), np.float32(3.0), np.float32(100.0))
                    new_l = np.clip(new_l + (target_l - new_l) * w_silver, np.float32(0.0), np.float32(100.0))
                    new_a = new_a + (np.float32(base_a) - new_a) * w_silver
                    new_b = new_b + (np.float32(base_b) - new_b) * w_silver
                    changed_mask |= w_silver > 0.005

    # 3) Dyed-hair root regrowth touch-up (unify darker achromatic crown roots with main dyed hair hue/tone).
    if s_root > 0.0 and float(sub_crown.max()) > 0.15 and float(safe_hair.max()) >= 0.15:
        dyed_zone = (safe_hair > 0.55) & (sub_crown < 0.35)
        if int(np.count_nonzero(dyed_zone)) < 24:
            dyed_zone = safe_hair > 0.55
        if int(np.count_nonzero(dyed_zone)) >= 24:
            chroma_all = np.hypot(new_a, new_b)
            dyed_chromas = chroma_all[dyed_zone]
            c_lo = float(np.percentile(dyed_chromas, 55))
            c_hi = float(np.percentile(dyed_chromas, 90))
            rich_sel = dyed_zone & (chroma_all >= c_lo) & (chroma_all <= max(c_lo + 1.0, c_hi))
            if int(np.count_nonzero(rich_sel)) < 16:
                rich_sel = dyed_zone
            dyed_l = float(np.median(new_l[rich_sel]))
            dyed_a = float(np.median(new_a[rich_sel]))
            dyed_b = float(np.median(new_b[rich_sel]))
            dyed_c = float(np.hypot(dyed_a, dyed_b))
            if dyed_c >= 5.5 or dyed_l >= 28.0:
                chroma_gap = np.maximum(np.float32(0.0), np.float32(dyed_c) - chroma_all)
                luma_gap = np.maximum(np.float32(0.0), np.float32(dyed_l) - new_l)
                root_gate = sub_crown * safe_hair * smoothstep(
                    chroma_gap + luma_gap * np.float32(0.45),
                    3.5,
                    12.0,
                )
                alpha_r = np.clip(root_gate * np.float32(s_root * 0.85), np.float32(0.0), np.float32(0.85))
                if float(alpha_r.max()) >= 0.02:
                    strand_tex = new_l - _fast_gaussian_blur(new_l, max(0.8, face_width * 0.005))
                    # Retain subtle ~10% natural root depth so crown transition never looks flat or floating.
                    target_rl = np.float32(dyed_l * 0.90) + strand_tex * np.float32(0.45)
                    new_l = np.clip(
                        new_l + (target_rl - new_l) * (alpha_r * np.float32(0.72)),
                        np.float32(0.0),
                        np.float32(100.0),
                    )
                    new_a = new_a + (np.float32(dyed_a) - new_a) * alpha_r
                    new_b = new_b + (np.float32(dyed_b) - new_b) * alpha_r
                    changed_mask |= alpha_r > 0.005

    # 4) Silky hair shine & strand clarity inside safe_hair (angel-ring specular lift + rich depth).
    if s_shine > 0.0 and float(safe_hair.max()) >= 0.15:
        hair_core = safe_hair > 0.45
        if int(np.count_nonzero(hair_core)) >= 32:
            h_p50 = float(np.median(new_l[hair_core]))
            h_p85 = float(np.percentile(new_l[hair_core], 85))
            # Softly deepen mid-shadow hair richness while lifting existing natural hair highlights.
            fine_sig = max(0.75, min(2.0, face_width * 0.0045))
            mid_sig = max(2.5, face_width * 0.025)
            l_fine = new_l - _fast_gaussian_blur(new_l, fine_sig)
            l_mid = _fast_gaussian_blur(new_l, mid_sig)

            # Natural angel-ring band: highlights slightly above local hair median without clipping.
            hi_band = smoothstep(new_l, max(h_p50 + 3.0, h_p85 - 8.0), max(h_p50 + 14.0, h_p85 + 6.0)) * (
                1.0 - smoothstep(new_l, 76.0, 92.0)
            )
            # Subtle richness anchor on slightly washed mid-dark strands (prevents muddy gray hair).
            shadow_rich = smoothstep(new_l, 8.0, 22.0) * (1.0 - smoothstep(new_l, max(24.0, h_p50 + 4.0), max(38.0, h_p50 + 16.0)))
            gloss_delta = (
                hi_band * np.float32(5.2 * s_shine)
                - shadow_rich * np.float32(2.6 * s_shine)
                + np.clip(l_fine, -5.0, 5.0) * np.float32(0.28 * s_shine)
                + np.clip(new_l - l_mid, -4.0, 6.0) * np.float32(0.14 * s_shine)
            ) * safe_hair
            new_l = np.clip(new_l + gloss_delta, 0.0, 100.0)
            # Slightly enrich warm/dyed hair chroma without shifting neutral black hair.
            chroma_boost = np.float32(1.0 + 0.08 * s_shine) * safe_hair + (np.float32(1.0) - safe_hair)
            new_a = new_a * chroma_boost
            new_b = new_b * chroma_boost
            changed_mask |= safe_hair > 0.01

    if not np.any(changed_mask):
        return working.copy() if working is image else working

    if protect_mask is not None and protect_mask.shape == (h, w):
        p_sub = protect_mask[y0:y1, x0:x1]
        changed_mask &= p_sub <= 0.01

    if not np.any(changed_mask):
        return working.copy() if working is image else working

    converted = lab_to_rgb(np.stack((new_l, new_a, new_b), axis=-1))
    out = working.copy()
    sub_out = out[y0:y1, x0:x1]
    sub_out[changed_mask] = converted[changed_mask]
    return out
