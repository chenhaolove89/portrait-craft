"""Anatomical portrait specialty retouching: shine, eye bags, fine wrinkles, and smile-line sculpting.

Each stage uses face-width adaptive multi-band frequency separation with normalized
mask convolution so fine creases, tear troughs, nasolabial folds, and outer mouth
laugh brackets are smoothly lifted while natural micro-pores remain intact at 100% zoom.
"""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
)
from numpy.typing import NDArray

from portrait_craft.retouch.face import FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.skin_sculpt import (
    effective_face_width,
    face_axes,
    nose_highlight_guard,
    sculpt_skin_bands,
    weighted_blur,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep


def _normalized_l_low(light: NDArray[np.float32], skin_weight: NDArray[np.float32], sigma: float) -> NDArray[np.float32]:
    """Extract low-frequency luminance via normalized convolution excluding transition borders."""
    pure_w = smoothstep(skin_weight, 0.42, 0.88)
    if float(pure_w.max()) < 0.05:
        pure_w = skin_weight
    return weighted_blur(light, pure_w, sigma)

# MediaPipe canonical lower-eyelid contours (viewer-left = subject right eye).
RIGHT_LOWER_LID: tuple[int, ...] = (33, 7, 163, 144, 145, 153, 154, 155, 133)
LEFT_LOWER_LID: tuple[int, ...] = (362, 382, 381, 380, 374, 373, 390, 249, 263)

# MediaPipe canonical nasolabial fold arcs from alar base past mouth corners.
RIGHT_NASOLABIAL: tuple[int, ...] = (98, 203, 206, 216, 212)
LEFT_NASOLABIAL: tuple[int, ...] = (327, 423, 426, 436, 432)

# Outer cheek laugh-bracket & marionette landmark indices.
_RIGHT_SMILE_OUTER: tuple[int, ...] = (129, 203, 206, 207, 214, 192, 210, 212)
_LEFT_SMILE_OUTER: tuple[int, ...] = (358, 423, 426, 427, 434, 416, 430, 432)

_LIP_INDICES: tuple[int, ...] = tuple(sorted({index for edge in FACEMESH_LIPS for index in edge}))
_RIGHT_EYE_INDICES: tuple[int, ...] = tuple(
    sorted({index for edge in FACEMESH_RIGHT_EYE for index in edge})
)
_LEFT_EYE_INDICES: tuple[int, ...] = tuple(
    sorted({index for edge in FACEMESH_LEFT_EYE for index in edge})
)


def limit_skin_shadow_artifacts(source: RGBImage, edited: RGBImage, face_width: float) -> RGBImage:
    """Reduce local edits that make a source shadow sharper or create a new dark rim."""
    delta = edited.astype(np.float32) - source
    gain = cv2.cvtColor(delta, cv2.COLOR_RGB2GRAY)
    if float(np.max(np.abs(gain))) <= 3.0:
        return edited
    sigma = max(1.1, face_width * 0.012)
    added_shadow = cv2.GaussianBlur(gain, (0, 0), sigma) - gain
    edited_luma = cv2.cvtColor(edited.astype(np.float32), cv2.COLOR_RGB2GRAY)
    shadow = cv2.GaussianBlur(edited_luma, (0, 0), sigma) - edited_luma
    risk = smoothstep(added_shadow, 3.0, 11.0) * smoothstep(shadow, 5.0, 20.0)
    if float(risk.max()) < 0.01:
        return edited

    # Attenuate the neighboring edits as well as the rim so an untouched
    # mouth corner or fold isn't outlined by newly brightened skin.
    radius = int(np.ceil(sigma * 1.6))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    suppression = cv2.GaussianBlur(cv2.dilate(risk, kernel), (0, 0), max(0.65, sigma * 0.45))
    result = source + delta * (1.0 - 0.91 * suppression[..., None])
    return np.rint(np.clip(result, 0.0, 255.0)).astype(np.uint8)


def remove_facial_shine(
    image: RGBImage,
    skin_mask: Mask,
    landmarks: Landmarks,
    *,
    strength: float,
    nose_highlight_mask: NDArray[np.float32] | None = None,
) -> RGBImage:
    """Attenuate specular oil glare inside skin while preserving 3D nose-bridge highlights & pores."""
    if strength <= 0.0 or not np.any(skin_mask):
        return image.copy()

    core = skin_mask > 180
    if int(np.count_nonzero(core)) < 32:
        return image.copy()

    _, _, face_w, face_h = cv2.boundingRect(skin_mask)
    face_scale = max(16.0, float(min(face_w, face_h)))
    face_width = effective_face_width(landmarks, skin_mask)

    lab = rgb_to_lab(image)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(red, yellow)

    skin_weight = skin_mask.astype(np.float32) / 255.0
    skin_l_med = float(np.median(light[core]))
    skin_l_mad = float(np.median(np.abs(light[core] - skin_l_med)))
    skin_l_p75 = float(np.percentile(light[core], 75))
    skin_c_med = float(np.median(chroma[core]))

    # Compare against broad surrounding skin illumination to isolate truly washed-out specular oil peaks.
    broad_sigma = max(4.0, face_scale * 0.065)
    local_l = weighted_blur(light, skin_weight, broad_sigma)
    local_c = weighted_blur(chroma, skin_weight, broad_sigma)

    excess_l = light - local_l
    excess_threshold = max(4.6, min(11.0, 1.38 * max(2.2, skin_l_mad)))
    # Adapt shine luminance floor to the face's own melanin depth so deep skin tones
    # (L* ~ 30..50) also get clean specular oil control instead of being blocked by a fair-skin 78.0 floor.
    adapt_floor = min(78.0, max(34.0, skin_l_med + 9.5))
    absolute_floor = max(skin_l_med + 6.5, skin_l_p75 + 1.2, adapt_floor)

    # Target bleached greasy shine (low chroma or hot specular peak); preserve natural skin-toned
    # 3D nose-bridge ridges while releasing genuinely desaturated/overblown nose-tip oil hotspots.
    peak_weight = smoothstep(excess_l, excess_threshold * 0.62, excess_threshold * 1.85)
    bright_weight = smoothstep(light, absolute_floor - 4.5, absolute_floor + 8.0)
    desat_ratio = np.clip((local_c - chroma) / max(3.5, skin_c_med * 0.38), 0.0, 1.0)
    hot_lo = min(82.0, max(42.0, skin_l_med + 14.0))
    hot_hi = min(93.0, max(54.0, skin_l_med + 25.0))
    chroma_or_hot = np.maximum(0.28 + 0.72 * desat_ratio, smoothstep(light, hot_lo, hot_hi))

    shine_mask = skin_weight * peak_weight * bright_weight * chroma_or_hot
    nose_hi = (
        np.clip(nose_highlight_mask, 0.0, 1.0)
        if nose_highlight_mask is not None
        else nose_highlight_guard(landmarks, image.shape[:2], face_width)
    )
    # Release nose-tip protection proportionally when the highlight is bleached white oil glare.
    nose_oil_lo = min(79.5, max(38.0, skin_l_med + 11.0))
    nose_oil_hi = min(87.0, max(48.0, skin_l_med + 19.0))
    specular_oil_override = np.clip(
        np.maximum(
            smoothstep(desat_ratio, 0.14, 0.42),
            smoothstep(excess_l, 9.5, 16.5) * smoothstep(light, nose_oil_lo, nose_oil_hi),
        ),
        0.0,
        1.0,
    )
    effective_nose_guard = nose_hi * (1.0 - 0.92 * specular_oil_override)
    shine_mask *= 1.0 - 0.84 * effective_nose_guard
    shine_mask = (
        cv2.GaussianBlur(shine_mask, (0, 0), max(0.8, face_scale * 0.012))
        * skin_weight
        * smoothstep(excess_l, 0.0, excess_threshold)
    )
    if float(shine_mask.max()) < 0.01:
        return image.copy()

    non_shiny = np.clip(skin_weight * (1.0 - np.clip(shine_mask * 2.8, 0.0, 1.0)), 0.0, 1.0)
    ref_sigma = max(6.0, face_scale * 0.11)
    ref_l = weighted_blur(light, non_shiny, ref_sigma)
    ref_a = weighted_blur(red, non_shiny, ref_sigma)
    ref_b = weighted_blur(yellow, non_shiny, ref_sigma)

    # Mask-infilled normalized fine separation prevents nearby stickers/features from bleeding into glare edges.
    fine_sigma = max(0.7, min(2.2, face_scale * 0.005))
    l_low = _normalized_l_low(light, skin_weight, fine_sigma)
    l_high = light - l_low

    target_l = np.minimum(l_low, np.maximum(ref_l + 1.2, l_low - 24.0))
    amount = float(np.clip(strength, 0.0, 1.0))
    alpha = np.clip(shine_mask * amount * 0.92, 0.0, 0.92)
    # Tame positive specular pin-glare spikes inside greasy cores while keeping 100% of dark micro-pores.
    pos_spike_damp = np.clip(alpha * (0.45 + 0.48 * desat_ratio), 0.0, 0.88)
    l_high_matte = np.where(l_high > 0.0, l_high * (1.0 - pos_spike_damp), l_high)
    proposed_l = l_low + (target_l - l_low) * alpha + l_high_matte
    # Keep part of the source highlight contrast. A broad matte reference on
    # the shaded side of a fold must not turn a bright rim into a dark line.
    drop_limit = np.clip(excess_l * 0.60, 0.0, 11.0) * amount
    new_l = light - np.clip(light - proposed_l, 0.0, drop_limit)
    # Restore rich warm surrounding skin chroma strongly across bleached white oil glare.
    chroma_alpha = np.clip(alpha * (0.80 + 0.18 * desat_ratio), 0.0, 0.94)
    new_a = red + (ref_a - red) * chroma_alpha
    new_b = yellow + (ref_b - yellow) * chroma_alpha

    edited_lab = np.stack((new_l, new_a, new_b), axis=-1)
    converted = lab_to_rgb(edited_lab)
    out = image.copy()
    changed = alpha > 0.002
    out[changed] = converted[changed]
    return out


def _eye_trough_wrinkle_and_cheek_masks(
    shape: tuple[int, int],
    landmarks: Landmarks,
    eye_indices: tuple[int, ...],
    lower_lid_indices: tuple[int, ...],
    right_axis: NDArray[np.float32],
    down_axis: NDArray[np.float32],
    outward_sign: float,
    *,
    source_l: NDArray[np.float32] | None = None,
    skin_mask: Mask | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]] | None:
    """Return (trough_soft, fine_wrinkle_soft, aegyo_protect, cheek_ref) masks for one eye."""
    eye_pts = landmarks[list(eye_indices)]
    lid_pts = landmarks[list(lower_lid_indices)]
    eye_span = float(np.linalg.norm(eye_pts.max(axis=0) - eye_pts.min(axis=0)))
    if eye_span < 6.0:
        return None

    lid_spread = float(np.linalg.norm(lid_pts.max(axis=0) - lid_pts.min(axis=0)))
    if lid_spread < eye_span * 0.35:
        center = np.mean(eye_pts, axis=0)
        rel = eye_pts - center
        along = rel @ right_axis
        perp = rel @ down_axis
        order = np.argsort(along)
        bottom_pts = eye_pts[order][perp[order] >= 0.0]
        if len(bottom_pts) < 3:
            bottom_pts = eye_pts[order]
        lid_pts = bottom_pts

    # Sort lid points along right_axis so outer temple extensions attach cleanly.
    along_lid = (lid_pts - np.mean(lid_pts, axis=0)) @ right_axis
    lid_sorted = lid_pts[np.argsort(along_lid)]
    outer_end = lid_sorted[0] if outward_sign < 0.0 else lid_sorted[-1]
    inner_end = lid_sorted[-1] if outward_sign < 0.0 else lid_sorted[0]
    crows_feet_end = outer_end + right_axis * (outward_sign * eye_span * 0.54) + down_axis * (eye_span * 0.14)
    crows_feet_mid = outer_end + right_axis * (outward_sign * eye_span * 0.28) + down_axis * (eye_span * 0.04)

    # 1) Tear-trough / dark-circle zone below natural aegyo-sal volume.
    trough_center_pts = lid_sorted + down_axis[None, :] * (eye_span * 0.31)
    trough_band = max(2, int(round(eye_span * 0.32)))
    trough = np.zeros(shape, dtype=np.uint8)
    cv2.polylines(
        trough,
        [np.rint(trough_center_pts).astype(np.int32)],
        False,
        255,
        trough_band,
        cv2.LINE_AA,
    )
    trough_soft = cv2.GaussianBlur(trough, (0, 0), max(1.8, eye_span * 0.17)).astype(np.float32) / 255.0

    # 2) Fine-wrinkle / crow's-feet zone extending closer to lashes and past outer canthus.
    wrinkle_pts = (
        np.vstack(([crows_feet_end, crows_feet_mid], lid_sorted))
        if outward_sign < 0.0
        else np.vstack((lid_sorted, [crows_feet_mid, crows_feet_end]))
    )
    wrinkle_upper = wrinkle_pts + down_axis[None, :] * (eye_span * 0.24)
    wrinkle_lower = wrinkle_pts + down_axis[None, :] * (eye_span * 0.50)
    wrinkle_raw = np.zeros(shape, dtype=np.uint8)
    w_band = max(2, int(round(eye_span * 0.28)))
    cv2.polylines(wrinkle_raw, [np.rint(wrinkle_upper).astype(np.int32)], False, 255, w_band, cv2.LINE_AA)
    cv2.polylines(wrinkle_raw, [np.rint(wrinkle_lower).astype(np.int32)], False, 255, w_band, cv2.LINE_AA)
    fan_pts = np.vstack((
        [outer_end + right_axis * (outward_sign * eye_span * 0.22) + down_axis * (eye_span * 0.05)],
        [outer_end + right_axis * (outward_sign * eye_span * 0.56) + down_axis * (eye_span * 0.02)],
    ))
    cv2.polylines(
        wrinkle_raw,
        [np.rint(fan_pts).astype(np.int32)],
        False,
        255,
        max(2, int(round(eye_span * 0.22))),
        cv2.LINE_AA,
    )
    wrinkle_soft = cv2.GaussianBlur(wrinkle_raw, (0, 0), max(1.0, eye_span * 0.11)).astype(np.float32) / 255.0

    # Shield eye hull, inner lacrimal pocket, and outer canthus slit so eye shapes & corners never shrink.
    eye_hull_mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(eye_hull_mask, cv2.convexHull(np.rint(eye_pts).astype(np.int32)), 255)
    angle_deg = float(np.degrees(np.arctan2(right_axis[1], right_axis[0])))
    cv2.ellipse(
        eye_hull_mask,
        (int(round(float(inner_end[0]))), int(round(float(inner_end[1])))),
        (max(2, int(round(eye_span * 0.15))), max(2, int(round(eye_span * 0.12)))),
        angle_deg,
        0,
        360,
        255,
        -1,
    )
    cv2.ellipse(
        eye_hull_mask,
        (int(round(float(outer_end[0]))), int(round(float(outer_end[1])))),
        (max(2, int(round(eye_span * 0.14))), max(1, int(round(eye_span * 0.09)))),
        angle_deg,
        0,
        360,
        255,
        -1,
    )
    lash_shield_r = max(1, int(round(eye_span * 0.065)))
    lash_shield_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lash_shield_r * 2 + 1, lash_shield_r * 2 + 1))
    lash_shield = cv2.GaussianBlur(cv2.dilate(eye_hull_mask, lash_shield_k), (0, 0), max(1.0, eye_span * 0.070)).astype(np.float32) / 255.0
    wrinkle_soft *= 1.0 - 0.94 * lash_shield
    trough_soft *= 1.0 - 0.95 * lash_shield

    # 3) Aegyo-sal highlight & gentle lower-lid contour band hugging lower eyelashes.
    # 4) Reference upper-cheek patch below the tear trough (computed early so we can detect genuine/makeup aegyo-sal).
    cheek_pts = lid_sorted + down_axis[None, :] * (eye_span * 0.66)
    cheek = np.zeros(shape, dtype=np.uint8)
    cv2.polylines(
        cheek,
        [np.rint(cheek_pts).astype(np.int32)],
        False,
        255,
        max(2, int(round(eye_span * 0.28))),
        cv2.LINE_AA,
    )
    cheek_soft = cheek.astype(np.float32) / 255.0

    aegyo_pts = lid_sorted + down_axis[None, :] * (eye_span * 0.14)
    aegyo_raw = np.zeros(shape, dtype=np.uint8)
    cv2.polylines(
        aegyo_raw,
        [np.rint(aegyo_pts).astype(np.int32)],
        False,
        255,
        max(2, int(round(eye_span * 0.18))),
        cv2.LINE_AA,
    )
    aegyo_soft = cv2.GaussianBlur(aegyo_raw, (0, 0), max(0.8, eye_span * 0.08)).astype(np.float32) / 255.0

    has_bipolar_aegyo = False
    if source_l is not None:
        cush_m = np.zeros(shape, dtype=np.uint8)
        shad_m = np.zeros(shape, dtype=np.uint8)
        cush_pts = lid_sorted + down_axis[None, :] * (eye_span * 0.085)
        shad_pts = lid_sorted + down_axis[None, :] * (eye_span * 0.165)
        cv2.polylines(
            cush_m,
            [np.rint(cush_pts).astype(np.int32)],
            False,
            255,
            max(2, int(round(eye_span * 0.11))),
            cv2.LINE_AA,
        )
        cv2.polylines(
            shad_m,
            [np.rint(shad_pts).astype(np.int32)],
            False,
            255,
            max(2, int(round(eye_span * 0.085))),
            cv2.LINE_AA,
        )
        valid_base = (skin_mask > 60) if skin_mask is not None else np.ones(shape, dtype=bool)
        cush_valid = (cush_m > 120) & valid_base & (source_l > 30.0)
        shad_valid = (shad_m > 120) & valid_base & (source_l > 24.0)
        cheek_valid = (cheek > 120) & valid_base
        if int(np.count_nonzero(cush_valid)) >= 6 and int(np.count_nonzero(shad_valid)) >= 6:
            cush_p75 = float(np.percentile(source_l[cush_valid], 75))
            cush_med = float(np.median(source_l[cush_valid]))
            shad_p25 = float(np.percentile(source_l[shad_valid], 25))
            cheek_ref = (
                float(np.median(source_l[cheek_valid]))
                if int(np.count_nonzero(cheek_valid)) >= 8
                else float(np.median(source_l[valid_base]))
            )
            has_bipolar_aegyo = (
                (cush_p75 >= cheek_ref + 2.4 and cush_med >= cheek_ref + 1.0 and (cush_p75 - shad_p25) >= 3.0)
                or (cush_p75 >= cheek_ref + 4.2 and cush_med >= cheek_ref + 2.0)
            )
            if has_bipolar_aegyo:
                aegyo_dual = np.maximum(cush_m, shad_m)
                aegyo_soft = (
                    cv2.GaussianBlur(aegyo_dual, (0, 0), max(0.7, eye_span * 0.045)).astype(np.float32) / 255.0
                )

    if has_bipolar_aegyo:
        # Preserve both the luminous cushion AND the drawn/natural lower aegyo-sal shadow arc tightly (< 0.22*eye_span)
        wrinkle_soft *= 1.0 - 0.94 * aegyo_soft
        trough_soft *= 1.0 - 0.95 * aegyo_soft
    else:
        # Keep natural aegyo-sal crease just beneath eyelashes slightly softer than deep lower crow's feet.
        wrinkle_soft *= 1.0 - 0.42 * aegyo_soft
        trough_soft *= 1.0 - 0.58 * aegyo_soft
        aegyo_soft = aegyo_soft * 0.50

    return trough_soft, wrinkle_soft, aegyo_soft, cheek_soft


def reduce_eye_bags(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    strength: float,
    fine_wrinkle_strength: float = 0.0,
    eyeglass_shadow_mask: NDArray[np.float32] | None = None,
    anatomy_protect_map: NDArray[np.float32] | None = None,
    dimple_protect_map: NDArray[np.float32] | None = None,
    makeup_protect_map: NDArray[np.float32] | None = None,
) -> RGBImage:
    """Erase under-eye fine smile creases, crow's feet, and tear-trough bags while preserving lower eyeshadow."""
    eff_wrinkle = float(np.clip(max(fine_wrinkle_strength, strength * 0.90), 0.0, 1.0))
    eff_bag = float(np.clip(strength, 0.0, 1.0))
    if max(eff_bag, eff_wrinkle) <= 0.0 or not np.any(skin_mask) or len(landmarks) < max(FACE_OVAL) + 1:
        return image.copy()

    shape = image.shape[:2]
    right_axis, down_axis, face_width = face_axes(landmarks)
    skin_weight = skin_mask.astype(np.float32) / 255.0

    trough_zone = np.zeros(shape, dtype=np.float32)
    wrinkle_zone = np.zeros(shape, dtype=np.float32)
    aegyo_zone = np.zeros(shape, dtype=np.float32)
    eye_configs = (
        (_RIGHT_EYE_INDICES, RIGHT_LOWER_LID, -1.0),
        (_LEFT_EYE_INDICES, LEFT_LOWER_LID, 1.0),
    )
    source_l = rgb_to_lab(image)[:, :, 0]
    per_eye_refs: list[tuple[NDArray[np.float32], NDArray[np.float32]]] = []
    for eye_indices, lid_indices, outward_sign in eye_configs:
        masks = _eye_trough_wrinkle_and_cheek_masks(
            shape,
            landmarks,
            eye_indices,
            lid_indices,
            right_axis,
            down_axis,
            outward_sign,
            source_l=source_l,
            skin_mask=skin_mask,
        )
        if masks is None:
            continue
        trough_soft, w_soft, aegyo_soft, cheek_raw = masks
        trough_zone = np.maximum(trough_zone, trough_soft)
        wrinkle_zone = np.maximum(wrinkle_zone, w_soft)
        aegyo_zone = np.maximum(aegyo_zone, aegyo_soft)
        per_eye_refs.append((trough_soft, cheek_raw))

    if float(np.maximum(trough_zone, wrinkle_zone).max()) < 0.02:
        return image.copy()

    # Stage 1: Multi-band asymmetric smoothing & valley clamp strictly inside under-eye / crow's-feet zone.
    # Keep eyeglass-lens shadow boost tightly localized to the tear-trough crease so clear lenses
    # never turn into bright white patches contrasting against adjacent skin.
    sculpt_zone = np.maximum(wrinkle_zone * eff_wrinkle, trough_zone * eff_bag * 0.78)
    valley_zone = np.maximum(trough_zone * eff_bag * 0.84, wrinkle_zone * eff_wrinkle * 0.92)
    shadow_extra = np.zeros(shape, dtype=np.float32)
    if eyeglass_shadow_mask is not None and float(eyeglass_shadow_mask.max()) > 0.02:
        # Restrict lens crease support strictly to a soft band around the lower orbital trough;
        # `sculpt_skin_bands(strict_ridge_gate=True)` then lifts only genuine linear dark creases
        # without ever bleaching smooth flat lens skin into a white patch.
        under_eye_envelope = cv2.GaussianBlur(
            (np.maximum(trough_zone, wrinkle_zone) > 0.06).astype(np.float32),
            (0, 0),
            max(2.0, face_width * 0.024),
        )
        shadow_extra = (
            np.clip(eyeglass_shadow_mask, 0.0, 1.0)
            * np.clip(under_eye_envelope * 1.4, 0.0, 1.0)
            * max(eff_bag, eff_wrinkle)
            * 0.82
        )
        valley_zone = np.maximum(valley_zone, shadow_extra)
        sculpt_zone = np.maximum(sculpt_zone, shadow_extra * 0.72)
    active_zone = np.clip(
        np.maximum(np.maximum(trough_zone, wrinkle_zone) * 1.20, shadow_extra),
        0.0,
        1.0,
    )

    working = sculpt_skin_bands(
        image,
        skin_mask,
        face_width=face_width,
        smooth_mid_strength=max(eff_wrinkle, eff_bag) * 0.18,
        wrinkle_strength=eff_wrinkle,
        preserve_texture=0.95,
        active_region_mask=active_zone,
        wrinkle_zone_map=sculpt_zone,
        valley_lift_map=valley_zone,
        aegyo_sal_protect=aegyo_zone,
        anatomy_protect_map=anatomy_protect_map,
        dimple_protect_map=dimple_protect_map,
        makeup_protect_map=makeup_protect_map,
    )

    if eff_bag <= 0.0:
        return working

    # Stage 2: Reference-matched tear-trough shadow lifting and dark-circle color neutralization.
    lab = rgb_to_lab(working)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    fine_sigma = max(0.7, min(2.0, face_width * 0.0055))
    l_low = _normalized_l_low(light, skin_weight, fine_sigma)
    l_high = light - l_low
    anat_att = (
        1.0 - 0.94 * np.clip(anatomy_protect_map, 0.0, 1.0)
        if anatomy_protect_map is not None
        else np.ones(shape, dtype=np.float32)
    )

    out_l = light.copy()
    out_a = red.copy()
    out_b = yellow.copy()
    total_alpha = np.zeros(shape, dtype=np.float32)

    for trough_soft, cheek_raw in per_eye_refs:
        region = trough_soft * skin_weight * anat_att
        if eyeglass_shadow_mask is not None:
            region = np.maximum(region, trough_soft * eyeglass_shadow_mask * skin_weight * anat_att)
        if float(region.max()) < 0.02:
            continue

        cheek_valid = (cheek_raw > 0.45) & (skin_mask > 170)
        if int(np.count_nonzero(cheek_valid)) >= 12:
            ref_l = float(np.median(l_low[cheek_valid]))
            ref_a = float(np.median(red[cheek_valid]))
            ref_b = float(np.median(yellow[cheek_valid]))
        else:
            core = skin_mask > 170
            if not np.any(core):
                continue
            ref_l = float(np.median(l_low[core]))
            ref_a = float(np.median(red[core]))
            ref_b = float(np.median(yellow[core]))

        shadow_deficit = np.clip(ref_l - l_low, 0.0, 18.0)
        shadow_gate = smoothstep(shadow_deficit, 0.8, 5.2)

        trough_broad = weighted_blur(l_low, np.maximum(region, 1e-4), max(2.5, face_width * 0.032))
        crease_dip = np.clip(trough_broad - l_low, 0.0, 14.0)

        aegyo_att = 1.0 - np.clip(0.92 * aegyo_zone, 0.0, 0.94)
        # Guard warm coral/peach AND warm earthy-brown eyeshadow (b* >= ref_b) without mistaking
        # cool bluish-purple dark circles (b* < ref_b) for eyeshadow.
        warm_eyeshadow = np.maximum(
            smoothstep(red - ref_a, 1.3, 3.2) * (1.0 - smoothstep(ref_b - yellow, 2.0, 5.5)),
            smoothstep(yellow - ref_b, 1.5, 4.2) * smoothstep(ref_l - l_low, 1.4, 5.2),
        )
        if makeup_protect_map is not None:
            warm_eyeshadow = np.maximum(warm_eyeshadow, np.clip(makeup_protect_map, 0.0, 1.0))

        raw_lift = (shadow_deficit * 0.36 + crease_dip * 0.66) * region * eff_bag * aegyo_att
        raw_lift *= 1.0 - 0.72 * warm_eyeshadow
        # Smooth saturation prevents painted bright crescents inside orbital sockets or behind lenses.
        lift_l = 8.5 * np.tanh(raw_lift / 8.5)
        lift_l = np.minimum(lift_l, np.maximum(0.0, 90.0 - out_l))
        out_l = np.clip((out_l - l_high) + lift_l + l_high, 0.0, 100.0)

        chroma_alpha = region * (0.20 + 0.60 * shadow_gate) * eff_bag * 0.52 * (1.0 - 0.96 * warm_eyeshadow)
        out_a = out_a + np.clip(ref_a - out_a, -10.0, 10.0) * chroma_alpha
        out_b = out_b + np.clip(ref_b - out_b, -12.0, 14.0) * chroma_alpha
        total_alpha = np.maximum(total_alpha, region * eff_bag)

    if float(total_alpha.max()) < 0.002:
        return working

    converted = lab_to_rgb(np.stack((out_l, out_a, out_b), axis=-1))
    # Fuse Megvii NAFNet (`pc_nafnet_face_sculpt_v1.onnx`) pore-preserving crease attenuation residual
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_sculpt = get_builtin_micro_suite().predict_nafnet_face_sculpt(image, skin_weight)
    if nn_sculpt is not None:
        _, nn_fold_res = nn_sculpt
        nn_lift = np.maximum(0.0, nn_fold_res) * 255.0
        nn_w = np.clip(total_alpha * (1.0 - 0.92 * aegyo_zone), 0.0, 0.65)[..., None]
        converted = np.rint(np.clip(converted.astype(np.float32) + nn_lift * nn_w * 0.45, 0.0, 255.0)).astype(np.uint8)
    out = working.copy()
    changed = (total_alpha > 0.002) & (skin_mask > 0)
    out[changed] = converted[changed]
    return out


def _nasolabial_curves(
    landmarks: Landmarks,
    right_axis: NDArray[np.float32],
    down_axis: NDArray[np.float32],
    face_width: float,
) -> tuple[list[NDArray[np.float32]], list[NDArray[np.float32]], list[NDArray[np.float32]]]:
    """Return (primary_nasolabial_curves, outer_laugh_bracket_curves, midface_polygons)."""
    primary_curves: list[NDArray[np.float32]] = []
    bracket_curves: list[NDArray[np.float32]] = []
    midface_polys: list[NDArray[np.float32]] = []

    lip_pts = landmarks[list(_LIP_INDICES)]
    lip_center = np.mean(lip_pts, axis=0)
    lip_proj = (lip_pts - lip_center) @ right_axis
    left_lip_corner = lip_pts[int(np.argmin(lip_proj))]
    right_lip_corner = lip_pts[int(np.argmax(lip_proj))]
    eye_mid = (
        np.mean(landmarks[list(_RIGHT_EYE_INDICES)], axis=0)
        + np.mean(landmarks[list(_LEFT_EYE_INDICES)], axis=0)
    ) * 0.5
    nose_mouth_dist = max(8.0, float(np.dot(lip_center - eye_mid, down_axis)))

    configs = (
        (RIGHT_NASOLABIAL, _RIGHT_SMILE_OUTER, -1.0, left_lip_corner),
        (LEFT_NASOLABIAL, _LEFT_SMILE_OUTER, 1.0, right_lip_corner),
    )
    for primary_idx, outer_idx, side_sign, corner in configs:
        pts = landmarks[list(primary_idx)]
        spread = float(np.linalg.norm(pts[-1] - pts[0]))
        if spread >= face_width * 0.08:
            tail = pts[-1] + down_axis * (nose_mouth_dist * 0.14) - right_axis * (side_sign * face_width * 0.015)
            primary_curves.append(np.vstack((pts, [tail])).astype(np.float32))

            outer_pts = landmarks[list(outer_idx)]
            arc_top = outer_pts[1] + right_axis * (side_sign * face_width * 0.03)
            arc_mid = corner + right_axis * (side_sign * face_width * 0.095)
            arc_mid_outer = corner + right_axis * (side_sign * face_width * 0.165) - down_axis * (nose_mouth_dist * 0.03)
            arc_low = corner + right_axis * (side_sign * face_width * 0.090) + down_axis * (nose_mouth_dist * 0.25)
            arc_marionette = corner + right_axis * (side_sign * face_width * 0.048) + down_axis * (nose_mouth_dist * 0.30)
            bracket_curves.append(np.stack((arc_top, arc_mid, arc_low, arc_marionette), axis=0).astype(np.float32))
            # Dedicated diagonal marionette & outer-bracket shadow sweep (6..24mm outside mouth corner)
            marionette_top = corner + right_axis * (side_sign * face_width * 0.062) - down_axis * (nose_mouth_dist * 0.02)
            marionette_mid = corner + right_axis * (side_sign * face_width * 0.072) + down_axis * (nose_mouth_dist * 0.14)
            marionette_bot = corner + right_axis * (side_sign * face_width * 0.056) + down_axis * (nose_mouth_dist * 0.28)
            bracket_curves.append(
                np.stack((marionette_top, marionette_mid, marionette_bot), axis=0).astype(np.float32)
            )
            outer_lower_valid = (
                float(np.dot(outer_pts[4] - pts[0], down_axis)) > nose_mouth_dist * 0.20
                and float(np.dot(outer_pts[4] - lip_center, right_axis) * side_sign) > face_width * 0.08
            )
            if outer_lower_valid:
                bracket_curves.append(np.stack((outer_pts[2], arc_mid_outer, outer_pts[4], outer_pts[6]), axis=0).astype(np.float32))
            else:
                bracket_curves.append(np.stack((outer_pts[2], arc_mid_outer, arc_low), axis=0).astype(np.float32))

            tri_a = pts[0] + right_axis * (side_sign * face_width * 0.02)
            tri_b = pts[1] + right_axis * (side_sign * face_width * 0.16) - down_axis * (nose_mouth_dist * 0.05)
            tri_c = corner + right_axis * (side_sign * face_width * 0.14) + down_axis * (nose_mouth_dist * 0.16)
            tri_d = corner + right_axis * (side_sign * face_width * 0.03) + down_axis * (nose_mouth_dist * 0.18)
            midface_polys.append(np.stack((tri_a, tri_b, tri_c, tri_d), axis=0).astype(np.float32))
        else:
            start = (
                lip_center
                - down_axis * (nose_mouth_dist * 0.30)
                + right_axis * (side_sign * face_width * 0.11)
            )
            mid = corner + right_axis * (side_sign * face_width * 0.05) - down_axis * (nose_mouth_dist * 0.08)
            end = corner + right_axis * (side_sign * face_width * 0.06) + down_axis * (nose_mouth_dist * 0.10)
            primary_curves.append(np.stack((start, mid, end), axis=0).astype(np.float32))

            b_top = start + right_axis * (side_sign * face_width * 0.05)
            b_mid = corner + right_axis * (side_sign * face_width * 0.11)
            b_low = corner + right_axis * (side_sign * face_width * 0.08) + down_axis * (nose_mouth_dist * 0.22)
            bracket_curves.append(np.stack((b_top, b_mid, b_low), axis=0).astype(np.float32))
            midface_polys.append(np.stack((start, b_top, b_mid, end), axis=0).astype(np.float32))

    return primary_curves, bracket_curves, midface_polys


def soften_nasolabial_folds(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    strength: float,
    smile_line_strength: float = 0.0,
    anatomy_protect_map: NDArray[np.float32] | None = None,
    dimple_protect_map: NDArray[np.float32] | None = None,
    makeup_protect_map: NDArray[np.float32] | None = None,
) -> RGBImage:
    """Graduated nasolabial softening (~50-66%), stronger bracket clearing, and dimple protection."""
    eff_naso = float(np.clip(strength, 0.0, 1.0))
    eff_smile = float(np.clip(max(smile_line_strength, eff_naso * 0.85), 0.0, 1.0))
    if max(eff_naso, eff_smile) <= 0.0 or not np.any(skin_mask) or len(landmarks) < max(FACE_OVAL) + 1:
        return image.copy()

    shape = image.shape[:2]
    right_axis, down_axis, face_width = face_axes(landmarks)
    primary_curves, bracket_curves, midface_polys = _nasolabial_curves(
        landmarks, right_axis, down_axis, face_width,
    )

    primary_ribbon = np.zeros(shape, dtype=np.uint8)
    bracket_ribbon = np.zeros(shape, dtype=np.uint8)
    primary_thick = max(3, int(round(face_width * 0.064)))
    bracket_thick = max(3, int(round(face_width * 0.095)))
    for pts in primary_curves:
        cv2.polylines(primary_ribbon, [np.rint(pts).astype(np.int32)], False, 255, primary_thick, cv2.LINE_AA)
    for pts in bracket_curves:
        cv2.polylines(bracket_ribbon, [np.rint(pts).astype(np.int32)], False, 255, bracket_thick, cv2.LINE_AA)

    feather = max(1.4, face_width * 0.022)
    primary_soft = cv2.GaussianBlur(primary_ribbon, (0, 0), feather).astype(np.float32) / 255.0
    bracket_soft = cv2.GaussianBlur(bracket_ribbon, (0, 0), feather * 1.1).astype(np.float32) / 255.0

    midface_raw = np.zeros(shape, dtype=np.uint8)
    for poly in midface_polys:
        cv2.fillConvexPoly(midface_raw, cv2.convexHull(np.rint(poly).astype(np.int32)), 255)
    midface_soft = cv2.GaussianBlur(midface_raw, (0, 0), max(2.0, face_width * 0.038)).astype(np.float32) / 255.0

    # Smooth-feathered lip guard + mouth-corner shadow taper protects natural smile corner transition.
    lip_pts = landmarks[list(_LIP_INDICES)]
    lip_hull = cv2.convexHull(np.rint(lip_pts).astype(np.int32))
    lip_mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(lip_mask, lip_hull, 255)
    lip_pad = max(1, int(round(face_width * 0.010)))
    lip_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lip_pad * 2 + 1, lip_pad * 2 + 1))
    lip_feather = cv2.GaussianBlur(cv2.dilate(lip_mask, lip_kernel), (0, 0), max(1.5, face_width * 0.018)).astype(
        np.float32
    ) / 255.0

    # Directional protection lobe for the tight 2..5mm youthful smile pocket hugging each mouth corner,
    # keeping that subtle natural smile tuck crisp while allowing 6..24mm outer laugh brackets to be cleared.
    lip_center = np.mean(lip_pts, axis=0)
    lip_proj = (lip_pts - lip_center) @ right_axis
    corner_raw = np.zeros(shape, dtype=np.uint8)
    angle_deg = float(np.degrees(np.arctan2(right_axis[1], right_axis[0])))
    corner_rx = max(2, int(round(face_width * 0.025)))
    corner_ry = max(2, int(round(face_width * 0.019)))
    for corner_pt, side_sign in (
        (lip_pts[int(np.argmin(lip_proj))], -1.0),
        (lip_pts[int(np.argmax(lip_proj))], 1.0),
    ):
        pocket_pt = (
            corner_pt
            + right_axis * (side_sign * face_width * 0.014)
            - down_axis * (face_width * 0.004)
        )
        cv2.ellipse(
            corner_raw,
            (int(round(float(pocket_pt[0]))), int(round(float(pocket_pt[1])))),
            (corner_rx, corner_ry),
            angle_deg,
            0,
            360,
            255,
            -1,
        )
    corner_soft = cv2.GaussianBlur(corner_raw, (0, 0), max(1.2, face_width * 0.012)).astype(np.float32) / 255.0

    lip_guard = np.clip(1.0 - np.maximum(lip_feather, corner_soft * 0.86), 0.0, 1.0)
    nose_guard = 1.0 - (np.clip(anatomy_protect_map, 0.0, 1.0) * 0.90 if anatomy_protect_map is not None else 0.0)

    skin_weight = skin_mask.astype(np.float32) / 255.0
    dimple_att = (
        1.0 - 0.88 * np.clip(dimple_protect_map, 0.0, 1.0)
        if dimple_protect_map is not None
        else np.ones(shape, dtype=np.float32)
    )
    combined_corridor = np.clip(
        np.maximum(primary_soft * eff_naso * 0.72, bracket_soft * eff_smile),
        0.0,
        1.0,
    ) * lip_guard * nose_guard * dimple_att
    if float((combined_corridor * skin_weight).max()) < 0.02:
        return image.copy()

    # Stage 1: Multi-band valley lifting and crease removal inside weighted corridors (dims primary folds
    # ~58-72% while deeply clearing 6..24mm outer laugh brackets & marionette shadows and sparing tight smile pockets).
    naso_presence = min(1.0, eff_naso * 4.0)
    smile_presence = min(1.0, eff_smile * 4.0)
    midface_weighted = midface_soft * (1.0 - np.clip(primary_soft * 1.35, 0.0, 1.0) * (1.0 - naso_presence))
    active_zone = np.clip(
        np.maximum(
            np.maximum(primary_soft * naso_presence, bracket_soft * smile_presence) * 1.18,
            midface_weighted * smile_presence * 0.82,
        )
        * lip_guard
        * nose_guard
        * dimple_att,
        0.0,
        1.0,
    )
    valley_corridor = np.clip(
        np.maximum(primary_soft * eff_naso * 0.68, bracket_soft * eff_smile),
        0.0,
        1.0,
    ) * lip_guard * nose_guard * dimple_att
    working = sculpt_skin_bands(
        image,
        skin_mask,
        face_width=face_width,
        smooth_mid_strength=max(eff_naso, eff_smile) * 0.38,
        wrinkle_strength=min(eff_naso, eff_smile),
        preserve_texture=0.92,
        active_region_mask=active_zone,
        wrinkle_zone_map=combined_corridor,
        valley_lift_map=valley_corridor,
        anatomy_protect_map=anatomy_protect_map,
        dimple_protect_map=dimple_protect_map,
        makeup_protect_map=makeup_protect_map,
        mid_face_lift_map=midface_weighted * lip_guard * nose_guard * dimple_att,
        mid_face_lift_strength=eff_smile * 0.56,
        strict_ridge_gate=False,
    )

    # Stage 2: Localized crease-deficit fill targeting genuine dark laugh brackets & marionette grooves
    # without bleaching broad natural perioral curvature into flat white patches.
    stage2_primary = primary_soft * eff_naso * 0.58
    stage2_bracket = bracket_soft * eff_smile * 0.78
    stage2_corridor = np.clip(np.maximum(stage2_primary, stage2_bracket), 0.0, 1.0)
    region = stage2_corridor * skin_weight * lip_guard * nose_guard * dimple_att
    presence_region = np.clip(
        np.maximum(primary_soft * eff_naso, bracket_soft * eff_smile),
        0.0,
        1.0,
    ) * skin_weight * lip_guard * nose_guard * dimple_att
    lab = rgb_to_lab(working)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    fine_sigma = max(0.7, min(2.0, face_width * 0.0055))
    l_low = _normalized_l_low(light, skin_weight, fine_sigma)

    surround_weight = np.clip(
        skin_weight * (1.0 - np.clip(np.maximum(primary_soft, bracket_soft) * 0.88, 0.0, 0.88)),
        0.0,
        1.0,
    ) * dimple_att
    surround_sigma = max(3.5, face_width * 0.052)
    surround_l = weighted_blur(l_low, surround_weight, surround_sigma)
    surround_a = weighted_blur(red, surround_weight, surround_sigma)
    surround_b = weighted_blur(yellow, surround_weight, surround_sigma)

    crease_deficit = np.clip(surround_l - l_low, 0.0, 18.0)
    crease_gate = smoothstep(crease_deficit, 0.7, 3.8)
    raw_lift = crease_deficit * region * (0.42 + 0.58 * crease_gate)
    lift_l = 7.2 * np.tanh(raw_lift / 7.2)
    lift_l = np.minimum(lift_l, np.maximum(0.0, 90.5 - light))

    stage2_active = (region > 0.002) & (crease_deficit > 0.04) & (skin_mask > 0)
    chroma_alpha = presence_region * crease_gate * 0.48 * stage2_active

    # Limit the combined lift using the original local shadow depth. Otherwise
    # the two passes can lift a fold's lit shoulders more than its dark center.
    source_l = rgb_to_lab(image)[:, :, 0]
    source_surround = weighted_blur(source_l, surround_weight, max(2.5, face_width * 0.030))
    lift_limit = np.minimum(18.0, 1.8 + np.maximum(source_surround - source_l, 0.0))
    proposed_l = light + lift_l * stage2_active
    limited_l = np.minimum(proposed_l, source_l + lift_limit)
    new_l = np.clip(limited_l, 0.0, 100.0)
    new_a = red + np.clip(surround_a - red, -7.0, 7.0) * chroma_alpha
    new_b = yellow + np.clip(surround_b - yellow, -7.0, 7.0) * chroma_alpha

    converted = lab_to_rgb(np.stack((new_l, new_a, new_b), axis=-1))
    # Fuse Megvii NAFNet (`pc_nafnet_face_sculpt_v1.onnx`) pore-preserving nasolabial crease attenuation residual
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_sculpt = get_builtin_micro_suite().predict_nafnet_face_sculpt(image, skin_weight)
    if nn_sculpt is not None:
        _, nn_fold_res = nn_sculpt
        nn_lift = np.maximum(0.0, nn_fold_res) * 255.0
        nn_w = np.clip(region * 0.55, 0.0, 0.55)[..., None]
        converted = np.rint(np.clip(converted.astype(np.float32) + nn_lift * nn_w * 0.42, 0.0, 255.0)).astype(np.uint8)
    out = working.copy()
    changed = stage2_active | ((limited_l < light) & (skin_mask > 0))
    out[changed] = converted[changed]
    return out
