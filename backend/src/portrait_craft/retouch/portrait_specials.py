"""Anatomical portrait specialty retouching: shine, eye bags, and nasolabial folds.

Each stage separates fine micro-texture from low-frequency luminance/chroma
defects so natural skin pores and facial structure remain intact at 100% zoom.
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
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

# MediaPipe canonical lower-eyelid contours (viewer-left = subject right eye).
RIGHT_LOWER_LID: tuple[int, ...] = (33, 7, 163, 144, 145, 153, 154, 155, 133)
LEFT_LOWER_LID: tuple[int, ...] = (362, 382, 381, 380, 374, 373, 390, 249, 263)

# MediaPipe canonical nasolabial fold arcs from alar base past mouth corners.
RIGHT_NASOLABIAL: tuple[int, ...] = (98, 203, 206, 216, 212)
LEFT_NASOLABIAL: tuple[int, ...] = (327, 423, 426, 436, 432)

_LIP_INDICES: tuple[int, ...] = tuple(sorted({index for edge in FACEMESH_LIPS for index in edge}))
_RIGHT_EYE_INDICES: tuple[int, ...] = tuple(
    sorted({index for edge in FACEMESH_RIGHT_EYE for index in edge})
)
_LEFT_EYE_INDICES: tuple[int, ...] = tuple(
    sorted({index for edge in FACEMESH_LEFT_EYE for index in edge})
)


def _face_axes(landmarks: Landmarks) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
    """Return unit (right_axis, down_axis, face_width) aligned to the eyes and mouth."""
    right_eye = np.mean(landmarks[list(_RIGHT_EYE_INDICES)], axis=0)
    left_eye = np.mean(landmarks[list(_LEFT_EYE_INDICES)], axis=0)
    mouth = np.mean(landmarks[list(_LIP_INDICES)], axis=0)

    axis = left_eye - right_eye
    span = float(np.linalg.norm(axis))
    if span < 4.0:
        right_axis = np.array([1.0, 0.0], dtype=np.float32)
        down_axis = np.array([0.0, 1.0], dtype=np.float32)
    else:
        right_axis = (axis / span).astype(np.float32)
        down_axis = np.array([-right_axis[1], right_axis[0]], dtype=np.float32)
        eye_mid = (right_eye + left_eye) * 0.5
        if float(np.dot(down_axis, mouth - eye_mid)) < 0.0:
            down_axis = -down_axis

    oval = landmarks[list(FACE_OVAL)]
    proj_x = oval @ right_axis
    face_width = max(16.0, float(proj_x.max() - proj_x.min()))
    return right_axis, down_axis, face_width


def _weighted_blur(values: NDArray[np.float32], weights: NDArray[np.float32], sigma: float) -> NDArray[np.float32]:
    total = cv2.GaussianBlur(weights, (0, 0), sigma)
    weighted = cv2.GaussianBlur(values * weights, (0, 0), sigma)
    return weighted / np.maximum(total, 1e-5)


def remove_facial_shine(
    image: RGBImage,
    skin_mask: Mask,
    landmarks: Landmarks,
    *,
    strength: float,
) -> RGBImage:
    """Attenuate specular oil glare inside skin while restoring local skin chroma and pores."""
    del landmarks
    if strength <= 0.0 or not np.any(skin_mask):
        return image.copy()

    core = skin_mask > 180
    if int(np.count_nonzero(core)) < 32:
        return image.copy()

    _, _, face_w, face_h = cv2.boundingRect(skin_mask)
    face_scale = max(16.0, float(min(face_w, face_h)))

    lab = rgb_to_lab(image)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(red, yellow)

    skin_weight = skin_mask.astype(np.float32) / 255.0
    skin_l_med = float(np.median(light[core]))
    skin_l_mad = float(np.median(np.abs(light[core] - skin_l_med)))
    skin_l_p75 = float(np.percentile(light[core], 75))
    skin_c_med = float(np.median(chroma[core]))

    # Compare against broad surrounding skin illumination to isolate localized specular peaks.
    broad_sigma = max(4.0, face_scale * 0.065)
    local_l = _weighted_blur(light, skin_weight, broad_sigma)
    local_c = _weighted_blur(chroma, skin_weight, broad_sigma)

    excess_l = light - local_l
    excess_threshold = max(4.5, min(11.0, 1.35 * max(2.2, skin_l_mad)))
    absolute_floor = max(skin_l_med + 5.0, skin_l_p75 - 1.5, 58.0)

    # Specular reflection lifts lightness above surround and drops chroma relative to skin.
    peak_weight = smoothstep(excess_l, excess_threshold * 0.55, excess_threshold * 1.9)
    bright_weight = smoothstep(light, absolute_floor - 4.0, absolute_floor + 10.0)
    desat_ratio = np.clip((local_c - chroma) / max(4.0, skin_c_med * 0.45), 0.0, 1.0)
    # Strong diffuse glare (L > 82) triggers even when chroma drop is modest.
    chroma_or_hot = np.maximum(0.45 + 0.55 * desat_ratio, smoothstep(light, 78.0, 92.0))

    shine_mask = skin_weight * peak_weight * bright_weight * chroma_or_hot
    shine_mask = cv2.GaussianBlur(shine_mask, (0, 0), max(0.8, face_scale * 0.012)) * skin_weight
    if float(shine_mask.max()) < 0.01:
        return image.copy()

    # Estimate non-shiny reference skin tone around each glare patch.
    non_shiny = np.clip(skin_weight * (1.0 - np.clip(shine_mask * 2.5, 0.0, 1.0)), 0.0, 1.0)
    ref_sigma = max(5.0, face_scale * 0.085)
    ref_l = _weighted_blur(light, non_shiny, ref_sigma)
    ref_a = _weighted_blur(red, non_shiny, ref_sigma)
    ref_b = _weighted_blur(yellow, non_shiny, ref_sigma)

    # Separate fine micro-texture so attenuating oil glare never smudges skin pores.
    fine_sigma = max(0.8, min(2.2, face_scale * 0.008))
    l_low = cv2.GaussianBlur(light, (0, 0), fine_sigma)
    l_high = light - l_low

    # Pull specular low-frequency lobe toward surrounding diffuse highlight, capped cleanly.
    target_l = np.minimum(l_low, np.maximum(ref_l + 3.5, l_low - 18.0))
    alpha = np.clip(shine_mask * float(np.clip(strength, 0.0, 1.0)) * 0.82, 0.0, 0.82)
    new_l = np.clip(l_low + (target_l - l_low) * alpha + l_high, 0.0, 100.0)
    chroma_alpha = alpha * 0.65
    new_a = red + (ref_a - red) * chroma_alpha
    new_b = yellow + (ref_b - yellow) * chroma_alpha

    edited_lab = np.stack((new_l, new_a, new_b), axis=-1)
    converted = lab_to_rgb(edited_lab)
    out = image.copy()
    changed = alpha > 0.002
    out[changed] = converted[changed]
    return out


def _eye_trough_and_cheek_masks(
    shape: tuple[int, int],
    landmarks: Landmarks,
    eye_indices: tuple[int, ...],
    lower_lid_indices: tuple[int, ...],
    down_axis: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
    eye_pts = landmarks[list(eye_indices)]
    lid_pts = landmarks[list(lower_lid_indices)]
    eye_span = float(np.linalg.norm(eye_pts.max(axis=0) - eye_pts.min(axis=0)))
    if eye_span < 6.0:
        return None

    # Detect whether canonical lower-lid landmarks are distinct or synthetic-collapsed.
    lid_spread = float(np.linalg.norm(lid_pts.max(axis=0) - lid_pts.min(axis=0)))
    if lid_spread < eye_span * 0.35:
        # Geometric fallback along the bottom arc of the eye polygon.
        center = np.mean(eye_pts, axis=0)
        right_axis = np.array([down_axis[1], -down_axis[0]], dtype=np.float32)
        rel = eye_pts - center
        along = rel @ right_axis
        perp = rel @ down_axis
        order = np.argsort(along)
        bottom_pts = eye_pts[order][perp[order] >= 0.0]
        if len(bottom_pts) < 3:
            bottom_pts = eye_pts[order]
        lid_pts = bottom_pts

    # Keep a thin buffer below the lashes to protect natural aegyo-sal (卧蚕).
    trough_center_pts = lid_pts + down_axis[None, :] * (eye_span * 0.23)
    band_thickness = max(2, int(round(eye_span * 0.24)))

    trough = np.zeros(shape, dtype=np.uint8)
    cv2.polylines(
        trough,
        [np.rint(trough_center_pts).astype(np.int32)],
        False,
        255,
        band_thickness,
        cv2.LINE_AA,
    )
    feather = max(1.2, eye_span * 0.10)
    trough_soft = cv2.GaussianBlur(trough, (0, 0), feather).astype(np.float32) / 255.0

    # Sample reference cheek patch directly below the tear trough.
    cheek_pts = lid_pts + down_axis[None, :] * (eye_span * 0.58)
    cheek = np.zeros(shape, dtype=np.uint8)
    cv2.polylines(
        cheek,
        [np.rint(cheek_pts).astype(np.int32)],
        False,
        255,
        max(2, int(round(eye_span * 0.26))),
        cv2.LINE_AA,
    )
    cheek_soft = cheek.astype(np.float32) / 255.0
    return trough_soft, cheek_soft


def reduce_eye_bags(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    strength: float,
) -> RGBImage:
    """Soften tear-trough eye-bag shadows and dark-circle discoloration while keeping pores."""
    if strength <= 0.0 or not np.any(skin_mask) or len(landmarks) < max(FACE_OVAL) + 1:
        return image.copy()

    shape = image.shape[:2]
    _, down_axis, face_width = _face_axes(landmarks)
    skin_weight = skin_mask.astype(np.float32) / 255.0
    lab = rgb_to_lab(image)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    fine_sigma = max(0.8, min(2.0, face_width * 0.008))
    l_low = cv2.GaussianBlur(light, (0, 0), fine_sigma)
    l_high = light - l_low

    out_l = light.copy()
    out_a = red.copy()
    out_b = yellow.copy()
    total_alpha = np.zeros(shape, dtype=np.float32)

    s = float(np.clip(strength, 0.0, 1.0))
    for eye_indices, lid_indices in (
        (_RIGHT_EYE_INDICES, RIGHT_LOWER_LID),
        (_LEFT_EYE_INDICES, LEFT_LOWER_LID),
    ):
        masks = _eye_trough_and_cheek_masks(shape, landmarks, eye_indices, lid_indices, down_axis)
        if masks is None:
            continue
        trough_soft, cheek_raw = masks
        region = trough_soft * skin_weight
        if float(region.max()) < 0.02:
            continue

        cheek_valid = (cheek_raw > 0.5) & (skin_mask > 180)
        if int(np.count_nonzero(cheek_valid)) >= 12:
            ref_l = float(np.median(l_low[cheek_valid]))
            ref_a = float(np.median(red[cheek_valid]))
            ref_b = float(np.median(yellow[cheek_valid]))
        else:
            core = skin_mask > 180
            if not np.any(core):
                continue
            ref_l = float(np.median(l_low[core]))
            ref_a = float(np.median(red[core]))
            ref_b = float(np.median(yellow[core]))

        # Only lift pixels darker than the upper cheek reference (true trough shadow / dark circle).
        shadow_deficit = np.clip(ref_l - l_low, 0.0, 22.0)
        shadow_gate = smoothstep(shadow_deficit, 0.6, 4.5)

        # Also gently compress structural eye-bag shadow/highlight micro-bulge inside the trough.
        trough_broad = _weighted_blur(l_low, np.maximum(region, 1e-4), max(2.5, face_width * 0.032))
        crease_dip = np.clip(trough_broad - l_low, 0.0, 14.0)

        lift_l = (shadow_deficit * 0.58 + crease_dip * 0.42) * region * s
        lift_l = np.minimum(lift_l, np.maximum(0.0, 92.0 - out_l))
        # Preserve high-frequency pore detail strictly.
        out_l = np.clip((out_l - l_high) + lift_l + l_high, 0.0, 100.0)

        # Neutralize dark-circle bluish/purplish/brownish chroma drift toward healthy cheek skin.
        chroma_alpha = region * (0.25 + 0.75 * shadow_gate) * s * 0.55
        out_a = out_a + np.clip(ref_a - out_a, -10.0, 10.0) * chroma_alpha
        out_b = out_b + np.clip(ref_b - out_b, -10.0, 12.0) * chroma_alpha
        total_alpha = np.maximum(total_alpha, region * s)

    if float(total_alpha.max()) < 0.002:
        return image.copy()

    converted = lab_to_rgb(np.stack((out_l, out_a, out_b), axis=-1))
    out = image.copy()
    changed = (total_alpha > 0.002) & (skin_mask > 0)
    out[changed] = converted[changed]
    return out


def _nasolabial_curves(
    landmarks: Landmarks,
    right_axis: NDArray[np.float32],
    down_axis: NDArray[np.float32],
    face_width: float,
) -> list[NDArray[np.float32]]:
    """Return left/right nasolabial curves from canonical landmarks or geometric fallback."""
    curves: list[NDArray[np.float32]] = []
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

    for indices, side_sign, corner in (
        (RIGHT_NASOLABIAL, -1.0, left_lip_corner),
        (LEFT_NASOLABIAL, 1.0, right_lip_corner),
    ):
        pts = landmarks[list(indices)]
        spread = float(np.linalg.norm(pts[-1] - pts[0]))
        if spread >= face_width * 0.08:
            curves.append(pts)
        else:
            # Geometric fallback when synthetic tests leave interior landmarks collapsed.
            start = (
                lip_center
                - down_axis * (nose_mouth_dist * 0.30)
                + right_axis * (side_sign * face_width * 0.11)
            )
            mid = corner + right_axis * (side_sign * face_width * 0.05) - down_axis * (nose_mouth_dist * 0.08)
            end = corner + right_axis * (side_sign * face_width * 0.06) + down_axis * (nose_mouth_dist * 0.10)
            curves.append(np.stack((start, mid, end), axis=0).astype(np.float32))
    return curves


def soften_nasolabial_folds(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    strength: float,
) -> RGBImage:
    """Soften nasolabial crease shadows while keeping smile anatomy and skin pores natural."""
    if strength <= 0.0 or not np.any(skin_mask) or len(landmarks) < max(FACE_OVAL) + 1:
        return image.copy()

    shape = image.shape[:2]
    right_axis, down_axis, face_width = _face_axes(landmarks)
    curves = _nasolabial_curves(landmarks, right_axis, down_axis, face_width)

    ribbon = np.zeros(shape, dtype=np.uint8)
    thickness = max(3, int(round(face_width * 0.068)))
    for pts in curves:
        cv2.polylines(ribbon, [np.rint(pts).astype(np.int32)], False, 255, thickness, cv2.LINE_AA)

    feather = max(1.5, face_width * 0.022)
    ribbon_soft = cv2.GaussianBlur(ribbon, (0, 0), feather).astype(np.float32) / 255.0

    # Extra lip protection so the mouth corner is never washed out.
    lip_hull = cv2.convexHull(np.rint(landmarks[list(_LIP_INDICES)]).astype(np.int32))
    lip_mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(lip_mask, lip_hull, 255)
    lip_pad = max(2, int(round(face_width * 0.022)))
    lip_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lip_pad * 2 + 1, lip_pad * 2 + 1))
    lip_guard = 1.0 - (
        cv2.GaussianBlur(cv2.dilate(lip_mask, lip_kernel), (0, 0), max(1.0, lip_pad * 0.5)).astype(
            np.float32
        )
        / 255.0
    )

    skin_weight = skin_mask.astype(np.float32) / 255.0
    region = ribbon_soft * skin_weight * lip_guard
    if float(region.max()) < 0.02:
        return image.copy()

    lab = rgb_to_lab(image)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    fine_sigma = max(0.8, min(2.0, face_width * 0.008))
    l_low = cv2.GaussianBlur(light, (0, 0), fine_sigma)
    l_high = light - l_low

    # Reference surrounding cheek brightness outside the crease center.
    surround_weight = np.clip(skin_weight * (1.0 - np.clip(ribbon_soft * 0.75, 0.0, 0.75)), 0.0, 1.0)
    surround_sigma = max(3.5, face_width * 0.045)
    surround_l = _weighted_blur(l_low, surround_weight, surround_sigma)
    surround_a = _weighted_blur(red, surround_weight, surround_sigma)
    surround_b = _weighted_blur(yellow, surround_weight, surround_sigma)

    # Lift ONLY dark crease shadows; cap at ~68% so facial expression stays authentic.
    crease_deficit = np.clip(surround_l - l_low, 0.0, 18.0)
    s = float(np.clip(strength, 0.0, 1.0))
    lift_l = crease_deficit * 0.68 * region * s
    lift_l = np.minimum(lift_l, np.maximum(0.0, 93.0 - light))

    crease_gate = smoothstep(crease_deficit, 0.8, 5.0)
    chroma_alpha = region * crease_gate * s * 0.35

    new_l = np.clip(l_low + lift_l + l_high, 0.0, 100.0)
    new_a = red + np.clip(surround_a - red, -6.0, 6.0) * chroma_alpha
    new_b = yellow + np.clip(surround_b - yellow, -6.0, 6.0) * chroma_alpha

    converted = lab_to_rgb(np.stack((new_l, new_a, new_b), axis=-1))
    out = image.copy()
    changed = (region > 0.002) & (crease_deficit > 0.05)
    out[changed] = converted[changed]
    return out
