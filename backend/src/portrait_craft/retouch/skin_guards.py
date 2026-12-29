"""Facial anatomical, accessory (eyeglasses/stickers), dimple, and highlight guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_RIGHT_EYEBROW,
)
from numpy.typing import NDArray

from portrait_craft.retouch.face import FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.skin_guard_accessories import (
    _LEFT_EYE_INDICES,
    _LIP_INDICES,
    _RIGHT_EYE_INDICES,
    _detect_eyeglass_masks,
    _detect_sticker_mask,
    face_axes,
)
from portrait_craft.retouch.skin_guard_accessories import (
    _odd_int as _odd_int,
)
from portrait_craft.retouch.tonal_math import rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

FloatMap = NDArray[np.float32]

_RIGHT_BROW_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_RIGHT_EYEBROW for i in edge}))
_LEFT_BROW_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_LEFT_EYEBROW for i in edge}))

# Nose bridge, alar rim, and nostril contours that must stay crisp during cheek/fold sculpting.
_NOSE_RIM_INDICES: tuple[int, ...] = (129, 49, 102, 64, 98, 97, 2, 326, 327, 294, 331, 279, 358)
_NOSE_BRIDGE_INDICES: tuple[int, ...] = (6, 197, 195, 5, 4, 1)
_NOSTRIL_ZONE_INDICES: tuple[int, ...] = (98, 64, 49, 4, 279, 294, 327, 2, 94)
_PHILTRUM_INDICES: tuple[int, ...] = (2, 164, 0, 37, 267)

# Upper-orbit arch & eyelid arcs separating double-eyelid creases from under-eye smoothing.
_RIGHT_UPPER_ORBIT_INDICES: tuple[int, ...] = (226, 247, 30, 29, 27, 28, 56, 190)
_RIGHT_UPPER_LID_INDICES: tuple[int, ...] = (33, 246, 161, 160, 159, 158, 157, 173, 133)
_LEFT_UPPER_ORBIT_INDICES: tuple[int, ...] = (446, 467, 260, 259, 257, 258, 286, 414)
_LEFT_UPPER_LID_INDICES: tuple[int, ...] = (263, 466, 388, 387, 386, 385, 384, 398, 362)
_RIGHT_LOWER_LID_INDICES: tuple[int, ...] = (33, 7, 163, 144, 145, 153, 154, 155, 133)
_LEFT_LOWER_LID_INDICES: tuple[int, ...] = (362, 382, 381, 380, 374, 373, 390, 249, 263)

_DXX_KERNEL = np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32)
_DYY_KERNEL = _DXX_KERNEL.T
_DXY_KERNEL = np.array([[-0.25, 0.0, 0.25], [0.0, 0.0, 0.0], [0.25, 0.0, -0.25]], dtype=np.float32)


@dataclass(slots=True)
class FacialAccessoryMasks:
    """Dual-track semantic skin masks separating texture sculpting from continuous tone adjustments.

    - `working_skin_mask`: texture/wrinkle sculpting mask protecting double-eyelid creases & aegyo-sal.
    - `tone_skin_mask`: continuous full-face tone/brightening mask covering upper forehead up to
      hairline, upper eyelids, clear eyeglass lens skin, and soft ears without tonal cutout holes.
    """

    working_skin_mask: Mask
    eyeglass_frame_mask: Mask
    eyeglass_shadow_mask: FloatMap
    sticker_mask: Mask
    anatomy_protect_mask: FloatMap
    dimple_protect_mask: FloatMap | None = None
    nose_highlight_mask: FloatMap | None = None
    makeup_protect_mask: FloatMap | None = None
    tone_skin_mask: Mask | None = None


def effective_face_width(landmarks: Landmarks | None, skin_mask: Mask) -> float:
    """Resolve face width from landmarks, falling back to skin mask bounds for synthetic masks."""
    if landmarks is not None and len(landmarks) >= max(FACE_OVAL) + 1:
        _, _, width = face_axes(landmarks)
        if width >= 24.0:
            return width
    if np.any(skin_mask):
        _, _, w, h = cv2.boundingRect(skin_mask)
        return max(16.0, float(min(w, h) if w > h * 1.4 else max(w, round(h * 0.85))))
    return 64.0


def _fast_gaussian_blur(values: FloatMap, sigma: float) -> FloatMap:
    """Scale-invariant low-pass Gaussian blur avoiding O(H*W*sigma) stalls on huge high-res kernels."""
    if sigma <= 0.1:
        return values.copy()
    h, w = values.shape[:2]
    if sigma <= 8.0 or min(h, w) < 24:
        return cv2.GaussianBlur(values, (0, 0), sigma)
    scale = max(0.0625, 6.0 / sigma)
    sw = max(8, int(round(w * scale)))
    sh = max(8, int(round(h * scale)))
    small = cv2.resize(values, (sw, sh), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), sigma * scale)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def weighted_blur(values: FloatMap, weights: FloatMap, sigma: float) -> FloatMap:
    """Normalized Gaussian convolution preventing unmasked features from bleeding into skin."""
    if sigma <= 0.1:
        return values.copy()
    total = _fast_gaussian_blur(weights, sigma)
    weighted = _fast_gaussian_blur(values * weights, sigma)
    return weighted / np.maximum(total, 1e-5)


def infill_masked_channel(values: FloatMap, clean_weight: FloatMap, sigma_fill: float) -> FloatMap:
    """Extrapolate clean surrounding skin smoothly across excluded pixels before multi-band filtering."""
    smooth_bg = weighted_blur(values, clean_weight, sigma_fill)
    return values * clean_weight + smooth_bg * (1.0 - clean_weight)


def _normalized_gauss(
    values: FloatMap,
    valid_weight: FloatMap,
    sigma: float,
    fallback: FloatMap,
) -> FloatMap:
    """Normalized Gaussian convolution that avoids dark border bleeding and low-support overshoot."""
    if sigma <= 0.1:
        return values.copy()
    total = _fast_gaussian_blur(valid_weight, sigma)
    weighted = _fast_gaussian_blur(values * valid_weight, sigma)
    return np.where(total > 0.04, weighted / np.maximum(total, 1e-4), fallback)


def _synthetic_landmarks_valid(landmarks: Landmarks, face_width: float) -> bool:
    """Check whether interior facial landmarks (nose/lips) are distinct rather than collapsed."""
    if len(landmarks) < max(FACE_OVAL) + 1:
        return False
    nose_pts = landmarks[list(_NOSE_RIM_INDICES)]
    return float(np.linalg.norm(nose_pts.max(axis=0) - nose_pts.min(axis=0))) >= face_width * 0.10


def _nostril_protection(light: FloatMap, zone: Mask, skin_l_med: float, face_width: float) -> FloatMap:
    """Keep dark openings protected without tracing the landmark polygon across shaded skin."""
    cutoff = min(44.0, skin_l_med - 15.0)
    protection = np.zeros_like(light, dtype=np.float32)
    x, y, w, h = cv2.boundingRect(zone)
    if cutoff <= 0 or w == 0 or h == 0:
        return protection
    # A fixed one-pixel feather becomes a visible step on full-resolution exports.
    # Limit the temporary buffers to the nose and keep the falloff proportional to the face.
    sigma = max(1.0, face_width * 0.010)
    margin = int(np.ceil(4 * sigma)) + 1
    region = np.s_[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]
    darkness = 1.0 - smoothstep(light[region], 0.60 * cutoff, cutoff)
    darkness[zone[region] == 0] = 0.0
    soft = _fast_gaussian_blur(darkness, sigma)
    protection[region] = np.minimum(1.0, soft * 1.15)
    return protection


def _exclude_boundary_hair_and_nostrils(
    lab: NDArray[np.float32],
    landmarks: Landmarks | None,
    skin_mask: Mask,
    face_width: float,
) -> tuple[Mask, FloatMap, FloatMap, FloatMap]:
    """Strip dark perimeter hair/nostrils/lashes/lips and separate eyelid structure guard from tone mask.

    Returns `(tone_clean, lid_structure_guard, compact_feature_excl, anatomy_prot)` where:
    - `tone_clean` excludes perimeter hair, nostrils, tight eyeballs/lashes, and vermilion lips while
      keeping upper-eyelid & aegyo-sal skin intact so brightening never punches tonal cutout holes.
    - `lid_structure_guard` holds the upper-eyelid double-crease fan & aegyo-sal ridge for texture
      sculpting (`working_skin_mask`) only.
    - `compact_feature_excl` holds tight eyeball/lash/vermilion/nostril exclusions so additive
      FaceParsing skin union still strictly protects eyes, lashes, nostrils, and lips.
    """
    height, width = lab.shape[:2]
    empty_prot = np.zeros((height, width), dtype=np.float32)
    core = skin_mask > 160
    if int(np.count_nonzero(core)) < 32:
        return skin_mask.copy(), empty_prot, empty_prot, empty_prot

    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    skin_l_med = float(np.median(light[core]))
    skin_a_med = float(np.median(red[core]))
    skin_b_med = float(np.median(yellow[core]))

    # 1) Strip dark non-skin perimeter hair/shadow intrusion connected to outer mask border.
    cleaned = skin_mask.copy()
    compact_excl = np.zeros((height, width), dtype=np.float32)
    outer_border = skin_mask == 0
    edge_dist_r = max(4, round(face_width * 0.085))
    edge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_dist_r * 2 + 1, edge_dist_r * 2 + 1))
    near_outer = cv2.dilate(outer_border.astype(np.uint8), edge_k) > 0
    chroma_dist = np.hypot(red - skin_a_med, yellow - skin_b_med)
    # Exclude only true dark hair/collar intrusions touching outer boundary, leaving backlit & deep skin intact.
    dark_cut = min(26.0, skin_l_med * 0.38)
    dark_chroma_cut = min(32.0, skin_l_med * 0.46)
    non_skin_dark = (skin_mask > 10) & (
        ((light < dark_cut) & ((skin_l_med - light) > max(12.0, skin_l_med * 0.42)))
        | ((light < dark_chroma_cut) & ((skin_l_med - light) > max(10.0, skin_l_med * 0.36)) & (chroma_dist > 26.0))
    )
    if landmarks is not None and len(landmarks) >= max(FACE_OVAL) + 1:
        right_eye = np.mean(landmarks[list(_RIGHT_EYE_INDICES)], axis=0)
        left_eye = np.mean(landmarks[list(_LEFT_EYE_INDICES)], axis=0)
        eye_dist = float(np.linalg.norm(left_eye - right_eye))
        if eye_dist >= 16.0:
            right_axis, down_axis, _ = face_axes(landmarks)
            eye_mid = (right_eye + left_eye) * 0.5
            yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
            along = (xx - eye_mid[0]) * right_axis[0] + (yy - eye_mid[1]) * right_axis[1]
            down = (xx - eye_mid[0]) * down_axis[0] + (yy - eye_mid[1]) * down_axis[1]
            inner_orbit = (
                (np.abs(along) <= eye_dist * 1.18)
                & (down >= -eye_dist * 0.44)
                & (down <= eye_dist * 0.80)
            )
            non_skin_dark &= ~inner_orbit
    # Keep only components touching near_outer so interior eyeglass frames remain for separate handling.
    if np.any(non_skin_dark & near_outer):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(non_skin_dark.astype(np.uint8), connectivity=8)
        hair_mask = np.zeros((height, width), dtype=np.uint8)
        for label in range(1, count):
            bx = int(stats[label, cv2.CC_STAT_LEFT])
            by = int(stats[label, cv2.CC_STAT_TOP])
            bw = int(stats[label, cv2.CC_STAT_WIDTH])
            bh = int(stats[label, cv2.CC_STAT_HEIGHT])
            sub_comp = labels[by : by + bh, bx : bx + bw] == label
            if np.any(sub_comp & near_outer[by : by + bh, bx : bx + bw]):
                hair_mask[by : by + bh, bx : bx + bw][sub_comp] = 255
        if np.any(hair_mask):
            pad = max(1, round(face_width * 0.004))
            hk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
            hair_soft = cv2.GaussianBlur(cv2.dilate(hair_mask, hk), (0, 0), max(0.8, pad * 0.9))
            cleaned = np.rint(
                np.clip((cleaned.astype(np.float32) / 255.0) * (1.0 - hair_soft.astype(np.float32) / 255.0), 0.0, 1.0)
                * 255.0
            ).astype(np.uint8)

    if landmarks is None or not _synthetic_landmarks_valid(landmarks, face_width):
        return cleaned, empty_prot, compact_excl, empty_prot

    # 2) Protect nostrils and nose alar rim / nose bridge / philtrum structure from flattening.
    nostril_hull = cv2.convexHull(np.rint(landmarks[list(_NOSTRIL_ZONE_INDICES)]).astype(np.int32))
    nostril_roi = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(nostril_roi, nostril_hull, 255)
    nostril_f = _nostril_protection(light, nostril_roi, skin_l_med, face_width)
    np.maximum(compact_excl, nostril_f, out=compact_excl)
    cleaned = np.rint(cleaned.astype(np.float32) * (1.0 - nostril_f)).astype(np.uint8)

    # Structural protection map (soft 0..1) preserves 3D nose rim, nose bridge, philtrum,
    # outer lash contrast, and gentle mouth-corner commissure taper.
    prot = np.zeros((height, width), dtype=np.uint8)
    rim_pts = np.rint(landmarks[list(_NOSE_RIM_INDICES)]).astype(np.int32)
    cv2.polylines(prot, [rim_pts], False, 255, max(2, round(face_width * 0.018)), cv2.LINE_AA)
    bridge_pts = np.rint(landmarks[list(_NOSE_BRIDGE_INDICES)]).astype(np.int32)
    cv2.polylines(prot, [bridge_pts], False, 215, max(2, round(face_width * 0.045)), cv2.LINE_AA)
    right_axis, down_axis, _ = face_axes(landmarks)
    for side_sign in (-1.0, 1.0):
        contour_pts = np.rint(
            landmarks[list(_NOSE_BRIDGE_INDICES)] + right_axis[None, :] * (side_sign * face_width * 0.038)
        ).astype(np.int32)
        cv2.polylines(prot, [contour_pts], False, 190, max(2, round(face_width * 0.028)), cv2.LINE_AA)
    philtrum_pts = np.rint(landmarks[list(_PHILTRUM_INDICES)]).astype(np.int32)
    cv2.polylines(prot, [philtrum_pts], False, 210, max(2, round(face_width * 0.025)), cv2.LINE_AA)

    lip_pts = landmarks[list(_LIP_INDICES)]
    lip_center = np.mean(lip_pts, axis=0)
    lip_proj = (lip_pts - lip_center) @ right_axis
    corner_r = max(2, round(face_width * 0.020))
    for corner_pt in (lip_pts[int(np.argmin(lip_proj))], lip_pts[int(np.argmax(lip_proj))]):
        cv2.circle(prot, (int(round(float(corner_pt[0]))), int(round(float(corner_pt[1])))), corner_r, 175, -1)

    # Guard upper eyelids/double-eyelid creases, expanded eye corners, eyelash roots, and narrow aegyo-sal ridge.
    orbital_hard = np.zeros((height, width), dtype=np.uint8)
    upper_lid_fan = np.zeros((height, width), dtype=np.uint8)
    aegyo_band = np.zeros((height, width), dtype=np.uint8)

    eye_groups = (
        (_RIGHT_EYE_INDICES, _RIGHT_BROW_INDICES, _RIGHT_UPPER_ORBIT_INDICES, _RIGHT_UPPER_LID_INDICES, _RIGHT_LOWER_LID_INDICES),
        (_LEFT_EYE_INDICES, _LEFT_BROW_INDICES, _LEFT_UPPER_ORBIT_INDICES, _LEFT_UPPER_LID_INDICES, _LEFT_LOWER_LID_INDICES),
    )
    angle_deg = float(np.degrees(np.arctan2(right_axis[1], right_axis[0])))

    for eye_idx, brow_idx, orbit_idx, ulid_idx, llid_idx in eye_groups:
        eye_pts = landmarks[list(eye_idx)]
        eye_hull = cv2.convexHull(np.rint(eye_pts).astype(np.int32))
        eye_center = np.mean(eye_pts, axis=0)
        eye_span = max(8.0, float(np.linalg.norm(eye_pts.max(axis=0) - eye_pts.min(axis=0))))
        corner_rx = max(3, round(max(face_width * 0.024, eye_span * 0.14)))
        corner_ry = max(2, round(max(face_width * 0.014, eye_span * 0.08)))

        # Expand horizontal inner/outer eye corners safely so corners never shrink or fill with skin tone.
        eye_proj = (eye_pts - eye_center) @ right_axis
        for corner_pt in (eye_pts[int(np.argmin(eye_proj))], eye_pts[int(np.argmax(eye_proj))]):
            cv2.ellipse(
                orbital_hard,
                (int(round(float(corner_pt[0]))), int(round(float(corner_pt[1])))),
                (corner_rx, corner_ry),
                angle_deg,
                0,
                360,
                255,
                -1,
            )
        hull_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, eye_hull, 255)
        hull_pad = max(1, round(face_width * 0.008))
        hull_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hull_pad * 2 + 1, hull_pad * 2 + 1))
        orbital_hard = np.maximum(orbital_hard, cv2.dilate(hull_mask, hull_k))

        # Protect the entire upper eyelid & hooded eye socket spanning from eyelashes up to the eyebrow,
        # so double eyelids, outer hooded folds, and inner-socket contours never flatten during sculpting.
        brow_pts = landmarks[list(brow_idx)]
        brow_spread = float(np.linalg.norm(brow_pts.max(axis=0) - brow_pts.min(axis=0)))
        max_brow_dist = float(np.max(np.linalg.norm(brow_pts - eye_center, axis=1)))
        orbit_pts = landmarks[list(orbit_idx)]
        ulid_pts = landmarks[list(ulid_idx)]
        orbit_spread = float(np.linalg.norm(orbit_pts.max(axis=0) - orbit_pts.min(axis=0)))
        max_orbit_dist = float(np.max(np.linalg.norm(orbit_pts - eye_center, axis=1)))
        if brow_spread >= eye_span * 0.60 and max_brow_dist <= eye_span * 2.10:
            brow_ord = np.argsort((brow_pts - eye_center) @ right_axis)
            ulid_valid = ulid_pts if orbit_spread >= eye_span * 0.60 and max_orbit_dist <= eye_span * 1.60 else eye_pts
            ulid_ord = np.argsort((ulid_valid - eye_center) @ right_axis)
            fan_poly = np.vstack((brow_pts[brow_ord], ulid_valid[ulid_ord][::-1]))
            cv2.fillPoly(upper_lid_fan, [np.rint(fan_poly).astype(np.int32)], 255)
        elif orbit_spread >= eye_span * 0.60 and max_orbit_dist <= eye_span * 1.60:
            orbit_ord = np.argsort((orbit_pts - eye_center) @ right_axis)
            ulid_ord = np.argsort((ulid_pts - eye_center) @ right_axis)
            upper_arch = orbit_pts[orbit_ord] - down_axis[None, :] * (face_width * 0.010)
            fan_poly = np.vstack((upper_arch, ulid_pts[ulid_ord][::-1]))
            cv2.fillPoly(upper_lid_fan, [np.rint(fan_poly).astype(np.int32)], 255)
        else:
            rel_eye = eye_pts - eye_center
            upper_pts = eye_pts[(rel_eye @ down_axis) <= 0.0]
            if len(upper_pts) >= 3:
                ord_u = np.argsort((upper_pts - eye_center) @ right_axis)
                crease_arc = upper_pts[ord_u] - down_axis[None, :] * (face_width * 0.015)
                cv2.polylines(
                    upper_lid_fan,
                    [np.rint(crease_arc).astype(np.int32)],
                    False,
                    220,
                    max(2, round(face_width * 0.018)),
                    cv2.LINE_AA,
                )

        # Preserve lower-eyelid lash rim & 3D aegyo-sal (highlight cushion + tightly coupled lower shadow line).
        # Activate full dual-band protection when an actual bright cushion / shadow-line relief is present,
        # while keeping lower dry wrinkles (>= 0.25 * eye_span) and bare tear-trough bags cleanly editable.
        llid_pts = landmarks[list(llid_idx)]
        llid_spread = float(np.linalg.norm(llid_pts.max(axis=0) - llid_pts.min(axis=0)))
        if llid_spread < eye_span * 0.35:
            rel_eye = eye_pts - eye_center
            cand_l = eye_pts[(rel_eye @ down_axis) >= 0.0]
            llid_pts = cand_l if len(cand_l) >= 3 else eye_pts
        llid_ord = np.argsort((llid_pts - eye_center) @ right_axis)
        llid_sorted = llid_pts[llid_ord]
        aegyo_arc = llid_sorted + down_axis[None, :] * (face_width * 0.006)
        cv2.polylines(
            aegyo_band,
            [np.rint(aegyo_arc).astype(np.int32)],
            False,
            235,
            max(2, round(face_width * 0.011)),
            cv2.LINE_AA,
        )

        # Detect genuine / makeup aegyo-sal relief (bright cushion 0.04..0.14*eye_span + shadow arc 0.13..0.21*eye_span)
        cushion_m = np.zeros((height, width), dtype=np.uint8)
        shadow_m = np.zeros((height, width), dtype=np.uint8)
        cheek_m = np.zeros((height, width), dtype=np.uint8)
        cushion_arc = llid_sorted + down_axis[None, :] * (eye_span * 0.085)
        shadow_arc = llid_sorted + down_axis[None, :] * (eye_span * 0.165)
        cheek_arc = llid_sorted + down_axis[None, :] * (eye_span * 0.56)
        cv2.polylines(
            cushion_m,
            [np.rint(cushion_arc).astype(np.int32)],
            False,
            255,
            max(2, round(eye_span * 0.11)),
            cv2.LINE_AA,
        )
        cv2.polylines(
            shadow_m,
            [np.rint(shadow_arc).astype(np.int32)],
            False,
            255,
            max(2, round(eye_span * 0.085)),
            cv2.LINE_AA,
        )
        cv2.polylines(
            cheek_m,
            [np.rint(cheek_arc).astype(np.int32)],
            False,
            255,
            max(2, round(eye_span * 0.22)),
            cv2.LINE_AA,
        )
        cushion_valid = (cushion_m > 120) & (skin_mask > 80) & (light > 30.0)
        shadow_valid = (shadow_m > 120) & (skin_mask > 80) & (light > 24.0)
        cheek_valid = (cheek_m > 120) & (skin_mask > 140)
        if int(np.count_nonzero(cushion_valid)) >= 6 and int(np.count_nonzero(shadow_valid)) >= 6:
            cush_p75 = float(np.percentile(light[cushion_valid], 75))
            cush_med = float(np.median(light[cushion_valid]))
            shad_p25 = float(np.percentile(light[shadow_valid], 25))
            cheek_ref = float(np.median(light[cheek_valid])) if int(np.count_nonzero(cheek_valid)) >= 8 else skin_l_med
            # Genuine / makeup aegyo-sal has an actually brighter lifted cushion above cheek baseline,
            # distinguishing it from flat under-eye skin sitting above a dark tear-trough bag.
            has_bipolar_aegyo = (
                (cush_p75 >= cheek_ref + 2.4 and cush_med >= cheek_ref + 1.0 and (cush_p75 - shad_p25) >= 3.0)
                or (cush_p75 >= cheek_ref + 4.2 and cush_med >= cheek_ref + 2.0)
            )
            if has_bipolar_aegyo:
                aegyo_struct = np.maximum(cushion_m, shadow_m)
                aegyo_band = np.maximum(aegyo_band, aegyo_struct)
                upper_lid_fan = np.maximum(upper_lid_fan, np.rint(aegyo_struct.astype(np.float32) * 0.92).astype(np.uint8))

    upper_fan_soft = cv2.GaussianBlur(upper_lid_fan, (0, 0), max(1.8, face_width * 0.014))
    aegyo_band_soft = cv2.GaussianBlur(aegyo_band, (0, 0), max(0.7, face_width * 0.003))
    prot = np.maximum(prot, np.clip(np.maximum(upper_fan_soft, aegyo_band_soft), 0, 255).astype(np.uint8))

    prot_soft = cv2.GaussianBlur(prot, (0, 0), max(1.3, face_width * 0.010)).astype(np.float32) / 255.0

    # Strongly shield expanded eye corners, squinting dark palpebral fissures, and tight lash roots.
    lash_roi = np.zeros((height, width), dtype=np.uint8)
    for eye_idx in (_RIGHT_EYE_INDICES, _LEFT_EYE_INDICES):
        eye_hull = cv2.convexHull(np.rint(landmarks[list(eye_idx)]).astype(np.int32))
        cv2.fillConvexPoly(lash_roi, eye_hull, 255)
    lash_pad = max(3, round(face_width * 0.025))
    lash_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lash_pad * 2 + 1, lash_pad * 2 + 1))
    lash_band = cv2.dilate(lash_roi, lash_k) > 0
    dark_lashes = lash_band & (light < min(48.0, skin_l_med - 11.0))

    orbital_soft = cv2.GaussianBlur(orbital_hard, (0, 0), max(0.8, face_width * 0.003)).astype(np.float32) / 255.0
    compact_orbit_guard = orbital_soft.copy()
    if np.any(dark_lashes):
        mk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        lash_feather = max(1.4, face_width * 0.0040)
        dark_soft = cv2.GaussianBlur(cv2.dilate(dark_lashes.astype(np.uint8) * 255, mk), (0, 0), lash_feather)
        compact_orbit_guard = np.maximum(compact_orbit_guard, dark_soft.astype(np.float32) / 255.0)

    # Keep upper-eyelid & aegyo-sal guard separate so tone/brightening stays seamless across the eyelids.
    lid_structure_guard = np.clip(
        np.maximum(
            (upper_fan_soft.astype(np.float32) / 255.0) * 0.94,
            (aegyo_band_soft.astype(np.float32) / 255.0) * 0.42,
        ),
        0.0,
        1.0,
    ).astype(np.float32)

    compact_excl = np.maximum(compact_excl, np.clip(compact_orbit_guard, 0.0, 1.0))
    cleaned = np.rint(
        np.clip((cleaned.astype(np.float32) / 255.0) * (1.0 - np.clip(compact_orbit_guard, 0.0, 1.0)), 0.0, 1.0)
        * 255.0
    ).astype(np.uint8)

    # Shield ONLY genuine high-chroma lipstick/vermilion connected to the exact lip contour,
    # never excluding shaded perioral skin (philtrum, mouth corners, mentolabial fold) from whitening.
    lip_pts = landmarks[list(_LIP_INDICES)]
    lip_hull = cv2.convexHull(np.rint(lip_pts).astype(np.int32))
    lip_hull_raw = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(lip_hull_raw, lip_hull, 255)
    outer_lip_ring = (
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
        375, 321, 405, 314, 17, 84, 181, 91, 146,
    )
    outer_lip_pts = np.rint(landmarks[list(outer_lip_ring)]).astype(np.int32)
    lip_exact_raw = np.zeros((height, width), dtype=np.uint8)
    if len(np.unique(outer_lip_pts, axis=0)) >= 8:
        cv2.fillPoly(lip_exact_raw, [outer_lip_pts], 255)
    lip_roi_raw = (
        lip_exact_raw
        if int(np.count_nonzero(lip_hull_raw)) >= 16
        and int(np.count_nonzero(lip_exact_raw)) >= int(np.count_nonzero(lip_hull_raw) * 0.62)
        else lip_hull_raw
    )
    lip_search_r = max(2, round(face_width * 0.012))
    lip_sk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lip_search_r * 2 + 1, lip_search_r * 2 + 1))
    lip_band = cv2.dilate(lip_roi_raw, lip_sk) > 0
    # Strict vermilion chroma gate outside the contour; interior dark mouth slits stay strictly inside lip_roi_raw.
    vermilion_raw = (
        (lip_band & (red > skin_a_med + 7.5) & ((red - yellow * 0.35) > skin_a_med + 3.5))
        | ((lip_roi_raw > 0) & (light < min(36.0, skin_l_med - 22.0)))
    )
    vermilion = np.zeros((height, width), dtype=np.uint8)
    if np.any(vermilion_raw):
        lip_seed = lip_roi_raw > 0
        v_cnt, v_lbls = cv2.connectedComponents(vermilion_raw.astype(np.uint8), connectivity=8)
        for v_id in range(1, v_cnt):
            comp = v_lbls == v_id
            if np.any(comp & lip_seed):
                vermilion[comp] = 255
    if np.any(vermilion):
        lip_excl = cv2.GaussianBlur(
            vermilion,
            (0, 0),
            max(0.8, face_width * 0.0022),
        )
        lip_excl_f = lip_excl.astype(np.float32) / 255.0
        compact_excl = np.maximum(compact_excl, lip_excl_f)
        cleaned = np.rint(
            np.clip((cleaned.astype(np.float32) / 255.0) * (1.0 - lip_excl_f), 0.0, 1.0) * 255.0
        ).astype(np.uint8)

    # Shield natural eyebrow edges and drawn/elongated makeup brow tails extending past MediaPipe
    # eyebrow landmarks toward the temples (strictly above the eye & crow's-feet sector).
    brow_corridor = np.zeros((height, width), dtype=np.uint8)
    yy_b, xx_b = np.mgrid[0:height, 0:width].astype(np.float32)
    brow_groups = (
        (_RIGHT_BROW_INDICES, _RIGHT_EYE_INDICES, -1.0),
        (_LEFT_BROW_INDICES, _LEFT_EYE_INDICES, 1.0),
    )
    for brow_idx, eye_idx, out_sign in brow_groups:
        brow_pts = landmarks[list(brow_idx)]
        eye_pts = landmarks[list(eye_idx)]
        eye_center = np.mean(eye_pts, axis=0)
        eye_span = max(8.0, float(np.linalg.norm(eye_pts.max(axis=0) - eye_pts.min(axis=0))))
        brow_proj = (brow_pts - np.mean(brow_pts, axis=0)) @ right_axis
        brow_span = float(brow_proj.max() - brow_proj.min())
        if brow_span < eye_span * 0.55:
            continue
        brow_single = np.zeros((height, width), dtype=np.uint8)
        brow_hull = cv2.convexHull(np.rint(brow_pts).astype(np.int32))
        cv2.fillConvexPoly(brow_single, brow_hull, 255)
        b_pad = max(2, round(face_width * 0.016))
        b_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (b_pad * 2 + 1, b_pad * 2 + 1))
        brow_single = cv2.dilate(brow_single, b_k)

        outer_pt = brow_pts[int(np.argmin(brow_proj))] if out_sign < 0.0 else brow_pts[int(np.argmax(brow_proj))]
        tail_end = (
            outer_pt
            + right_axis * (out_sign * brow_span * 0.45)
            + down_axis * (brow_span * 0.16)
        )
        cv2.line(
            brow_single,
            (int(round(float(outer_pt[0]))), int(round(float(outer_pt[1])))),
            (int(round(float(tail_end[0]))), int(round(float(tail_end[1])))),
            255,
            max(3, round(face_width * 0.036)),
            cv2.LINE_AA,
        )
        # Keep brow tail search strictly above the upper eyelid / crow's-feet corridor
        eye_top = float(np.min((eye_pts - eye_center) @ down_axis))
        signed_down_eye = (xx_b - float(eye_center[0])) * down_axis[0] + (yy_b - float(eye_center[1])) * down_axis[1]
        brow_single[signed_down_eye > eye_top - eye_span * 0.06] = 0
        brow_corridor = np.maximum(brow_corridor, brow_single)

    if np.any(brow_corridor > 0):
        close_r = max(3, min(19, round(face_width * 0.026)))
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1))
        brow_bg_l = cv2.morphologyEx(light, cv2.MORPH_CLOSE, close_k)
        # Match dark/brown/taupe brow hairs and pencil tails while rejecting bright red isolated acne spots.
        brow_makeup = (
            (brow_corridor > 0)
            & (((brow_bg_l - light) > 4.5) | ((skin_l_med - light) > 7.0))
            & ((red - skin_a_med) < 7.5)
        )
        if np.any(brow_makeup):
            bk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            brow_excl = cv2.GaussianBlur(
                cv2.dilate(brow_makeup.astype(np.uint8) * 255, bk),
                (0, 0),
                max(1.0, face_width * 0.0040),
            )
            brow_excl_f = brow_excl.astype(np.float32) / 255.0
            compact_excl = np.maximum(compact_excl, brow_excl_f)
            prot_soft = np.maximum(prot_soft, brow_excl_f)
            cleaned = np.rint(
                np.clip((cleaned.astype(np.float32) / 255.0) * (1.0 - brow_excl_f), 0.0, 1.0) * 255.0
            ).astype(np.uint8)

    return cleaned, lid_structure_guard, np.clip(compact_excl, 0.0, 1.0), np.clip(prot_soft, 0.0, 1.0)


def _connected_face_parsing_skin(
    face_parsing: FaceParsingMaps,
    seed_mask: Mask,
    landmarks: Landmarks | None,
    face_width: float,
) -> FloatMap:
    """Build an additive, neighbor-isolated full-face semantic skin map from 19-class FaceParsing.

    Uses connected-component ownership anchored on `seed_mask` so full forehead (up to hairline),
    clear eyeglass lens skin, and profile cheeks are recovered 100% seamlessly while adjacent faces
    in tight group portraits (separated by hair or background) are never bled into.
    """
    height, width = seed_mask.shape[:2]
    parsed_frame = np.clip(face_parsing.eyeglass_frame, 0.0, 1.0)
    parsed_lens_skin = np.clip(face_parsing.eyeglass_region * (1.0 - np.clip(parsed_frame * 1.15, 0.0, 1.0)), 0.0, 1.0)
    parsed_eyes = (
        np.clip(face_parsing.eyes, 0.0, 1.0)
        if face_parsing.eyes is not None and face_parsing.eyes.shape == (height, width)
        else np.zeros((height, width), dtype=np.float32)
    )
    parsed_ears = (
        np.clip(face_parsing.ears, 0.0, 1.0)
        if face_parsing.ears is not None and face_parsing.ears.shape == (height, width)
        else np.zeros((height, width), dtype=np.float32)
    )
    if (
        face_parsing.eyebrows is not None
        and face_parsing.lips is not None
        and face_parsing.eyebrows.shape == (height, width)
        and face_parsing.lips.shape == (height, width)
    ):
        # Boost delicate eyebrow tail sensitivity while tightening lip edges to avoid dark perioral rings.
        brow_excl = np.maximum(face_parsing.eyebrows, smoothstep(face_parsing.eyebrows, 0.10, 0.42))
        lip_excl_parsed = smoothstep(face_parsing.lips, 0.38, 0.72)
        brows_lips_boost = np.maximum(brow_excl, lip_excl_parsed)
    else:
        brows_lips_boost = np.maximum(
            face_parsing.lips_and_brows,
            smoothstep(face_parsing.lips_and_brows, 0.10, 0.42),
        )
    parsed_excl = np.clip(
        np.maximum.reduce(
            [
                face_parsing.hair,
                face_parsing.hat,
                face_parsing.earrings,
                face_parsing.neck_jewelry,
                brows_lips_boost,
                parsed_eyes,
                face_parsing.clothing,
            ]
        ),
        0.0,
        1.0,
    )

    # Core facial skin + clear lens skin (excluding neck & non-skin classes)
    cand_skin = np.clip(
        np.maximum(face_parsing.skin, parsed_lens_skin) * (1.0 - parsed_excl * 0.96) * (1.0 - face_parsing.neck * 0.92),
        0.0,
        1.0,
    )

    # Spatial ownership envelope prevents bleeding into a touching neighbor's face in group photos.
    envelope = np.ones((height, width), dtype=np.float32)
    ear_envelope = np.zeros((height, width), dtype=np.float32)
    if landmarks is not None and len(landmarks) >= max(FACE_OVAL) + 1:
        oval_pts = landmarks[list(FACE_OVAL)]
        ox0 = float(oval_pts[:, 0].min())
        ox1 = float(oval_pts[:, 0].max())
        oy0 = float(oval_pts[:, 1].min())
        oy1 = float(oval_pts[:, 1].max())
        ow = max(16.0, ox1 - ox0)
        oh = max(16.0, oy1 - oy0)
        ey0 = max(0, int(round(oy0 - oh * 0.48)))
        ey1 = min(height, int(round(oy1 + oh * 0.08)))
        ex0 = max(0, int(round(ox0 - ow * 0.28)))
        ex1 = min(width, int(round(ox1 + ow * 0.28)))
        envelope[:] = 0.0
        envelope[ey0:ey1, ex0:ex1] = 1.0
        # Ears belong to this subject only along left/right mid-face bands adjacent to FACE_OVAL
        ear_y0 = max(0, int(round(oy0 + oh * 0.14)))
        ear_y1 = min(height, int(round(oy1 - oh * 0.05)))
        ear_x0 = max(0, int(round(ox0 - ow * 0.24)))
        ear_x1 = min(width, int(round(ox1 + ow * 0.24)))
        ear_envelope[ear_y0:ear_y1, ear_x0:ear_x1] = 1.0

    cand_bin = (cand_skin > 0.22) & (envelope > 0.5)
    seed_core = seed_mask > 110
    kept_skin = np.zeros((height, width), dtype=np.float32)
    if np.any(cand_bin) and np.any(seed_core):
        cnt, lbls, _, _ = cv2.connectedComponentsWithStats(cand_bin.astype(np.uint8), connectivity=8)
        # Dilate seed slightly so thin eyeglass bridges or hairline gaps don't disconnect upper forehead
        bridge_r = max(2, round(face_width * 0.015))
        bridge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_r * 2 + 1, bridge_r * 2 + 1))
        seed_reach = cv2.dilate(seed_core.astype(np.uint8), bridge_k) > 0
        owned = np.zeros((height, width), dtype=np.uint8)
        for lb in range(1, cnt):
            comp = lbls == lb
            if np.any(comp & seed_reach):
                owned[comp] = 255
        if np.any(owned):
            owned_soft = cv2.GaussianBlur(
                owned.astype(np.float32) / 255.0,
                (0, 0),
                max(0.8, min(3.0, face_width * 0.004)),
            )
            kept_skin = cand_skin * np.clip(owned_soft * 1.15, 0.0, 1.0)
    elif np.any(cand_bin):
        kept_skin = cand_skin * envelope

    # Gently include the subject's visible ears so skin tone stays continuous around cheeks/hairline
    if float(parsed_ears.max()) > 0.15 and np.any(ear_envelope > 0.5):
        ear_clean = parsed_ears * ear_envelope * (1.0 - parsed_excl * 0.96) * (1.0 - face_parsing.neck * 0.85) * 0.85
        kept_skin = np.maximum(kept_skin, ear_clean)

    feather_sigma = max(0.75, min(2.4, face_width * 0.0032))
    kept_skin = cv2.GaussianBlur(kept_skin, (0, 0), feather_sigma)
    return np.clip(kept_skin * (1.0 - parsed_excl * 0.96), 0.0, 1.0).astype(np.float32)


def build_accessory_guards(
    image: RGBImage,
    landmarks: Landmarks | None,
    skin_mask: Mask,
    *,
    face_width: float | None = None,
    face_parsing: FaceParsingMaps | None = None,
) -> FacialAccessoryMasks:
    """Build dual-track tone & texture skin masks excluding hair, nostrils, frames and stickers."""
    height, width = image.shape[:2]
    empty_u8 = np.zeros((height, width), dtype=np.uint8)
    empty_f = np.zeros((height, width), dtype=np.float32)
    if not np.any(skin_mask > 20) or min(height, width) < 16:
        return FacialAccessoryMasks(
            working_skin_mask=skin_mask.copy(),
            eyeglass_frame_mask=empty_u8,
            eyeglass_shadow_mask=empty_f,
            sticker_mask=empty_u8,
            anatomy_protect_mask=empty_f,
            tone_skin_mask=skin_mask.copy(),
        )

    resolved_w = face_width if face_width is not None else effective_face_width(landmarks, skin_mask)
    lab = rgb_to_lab(image)
    tone_base, lid_structure_guard, compact_feature_excl, anatomy_prot = _exclude_boundary_hair_and_nostrils(
        lab, landmarks, skin_mask, resolved_w,
    )
    sticker = _detect_sticker_mask(image, lab, tone_base, resolved_w)
    if landmarks is not None and len(landmarks) >= max(FACE_OVAL) + 1:
        frame_mask, shadow_mask = _detect_eyeglass_masks(lab, landmarks, tone_base, resolved_w)
        if np.any(frame_mask > 20):
            frame_buffer = cv2.GaussianBlur(frame_mask, (0, 0), max(1.2, resolved_w * 0.0038)).astype(np.float32) / 255.0
            anatomy_prot = np.clip(np.maximum(anatomy_prot, frame_buffer * 0.96), 0.0, 1.0)
    else:
        frame_mask = empty_u8
        shadow_mask = empty_f

    parsing_makeup_prot: FloatMap | None = None
    if face_parsing is not None and face_parsing.skin.shape == (height, width):
        # Integrate 19-class semantic parsing BOTH additively (recover full forehead up to hairline,
        # clear lens skin, and soft ears) and subtractively (strictly exclude hair, hats, earrings,
        # necklaces, eyeballs, lips/brows, and slender physical eyeglass frames).
        parsed_eyes = (
            face_parsing.eyes
            if face_parsing.eyes is not None and face_parsing.eyes.shape == (height, width)
            else empty_f
        )
        if (
            face_parsing.eyebrows is not None
            and face_parsing.lips is not None
            and face_parsing.eyebrows.shape == (height, width)
            and face_parsing.lips.shape == (height, width)
        ):
            brow_excl = np.maximum(face_parsing.eyebrows, smoothstep(face_parsing.eyebrows, 0.10, 0.42))
            lip_excl_parsed = smoothstep(face_parsing.lips, 0.38, 0.72)
            brows_lips_boost = np.maximum(brow_excl, lip_excl_parsed)
        else:
            brows_lips_boost = np.maximum(
                face_parsing.lips_and_brows,
                smoothstep(face_parsing.lips_and_brows, 0.10, 0.42),
            )
        parsed_excl = np.clip(
            np.maximum.reduce(
                [
                    face_parsing.hair,
                    face_parsing.hat,
                    face_parsing.earrings,
                    face_parsing.neck_jewelry,
                    brows_lips_boost,
                    parsed_eyes,
                ]
            ),
            0.0,
            1.0,
        )
        parsed_skin_union = _connected_face_parsing_skin(face_parsing, skin_mask, landmarks, resolved_w)
        # Re-apply compact landmark eye/lash/nostril/lip protection on top of the additive union
        parsed_skin_union *= 1.0 - compact_feature_excl
        tone_f = np.maximum(
            (tone_base.astype(np.float32) / 255.0) * (1.0 - parsed_excl * 0.95),
            parsed_skin_union,
        )
        tone_base = np.rint(np.clip(tone_f, 0.0, 1.0) * 255.0).astype(np.uint8)

        if float(face_parsing.eyeglass_frame.max()) > 0.05:
            parsed_frame_u8 = np.rint(np.clip(face_parsing.eyeglass_frame, 0.0, 1.0) * 255.0).astype(np.uint8)
            frame_mask = np.maximum(frame_mask, parsed_frame_u8)
            anatomy_prot = np.clip(np.maximum(anatomy_prot, face_parsing.eyeglass_frame * 0.96), 0.0, 1.0)
        if float(face_parsing.eyeglass_region.max()) > 0.35:
            # Keep shadow_mask gentle and strictly exclude detected slender frames
            shadow_mask = np.clip(
                np.maximum(shadow_mask * 0.65, face_parsing.eyeglass_region * (1.0 - face_parsing.eyeglass_frame) * 0.35),
                0.0,
                0.65,
            )
        anatomy_prot = np.clip(
            np.maximum(anatomy_prot, face_parsing.lips_and_brows * 0.92),
            0.0,
            1.0,
        )
        parsing_makeup_prot = np.clip(face_parsing.makeup_protect, 0.0, 1.0).astype(np.float32)

    guard = np.maximum(
        sticker.astype(np.float32) / 255.0,
        np.clip(frame_mask.astype(np.float32) / 230.0, 0.0, 1.0),
    )
    # Shield only compact ultra-dark moles inside skin without touching broad backlit shadows.
    core = tone_base > 140
    if np.any(core):
        skin_l_med = float(np.median(lab[:, :, 0][core]))
        ultra_dark = (tone_base > 10) & (lab[:, :, 0] < min(24.0, skin_l_med - 36.0))
        if np.any(ultra_dark):
            cnt, lbls, st, _ = cv2.connectedComponentsWithStats(ultra_dark.astype(np.uint8), connectivity=8)
            max_mole_area = max(12, int(round((resolved_w * 0.035) ** 2)))
            moles = np.zeros((height, width), dtype=np.uint8)
            for lb in range(1, cnt):
                if int(st[lb, cv2.CC_STAT_AREA]) <= max_mole_area:
                    moles[lbls == lb] = 255
            if np.any(moles):
                mk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                dark_soft = cv2.GaussianBlur(
                    cv2.dilate(moles, mk), (0, 0), 0.7
                ).astype(np.float32) / 255.0
                guard = np.maximum(guard, dark_soft)

    tone_mask = np.rint(np.clip((tone_base.astype(np.float32) / 255.0) * (1.0 - guard), 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    # Texture/wrinkle sculpting mask additionally shields double-eyelid creases & aegyo-sal ridge.
    working = np.rint(
        np.clip((tone_mask.astype(np.float32) / 255.0) * (1.0 - lid_structure_guard), 0.0, 1.0) * 255.0
    ).astype(np.uint8)

    clean_w = working.astype(np.float32) / 255.0
    l_fill_dimple = infill_masked_channel(lab[:, :, 0], np.maximum(clean_w, 1e-4), max(2.0, resolved_w * 0.012))
    dimple_mask = detect_dimple_mask(l_fill_dimple, landmarks, clean_w, resolved_w)
    nose_hi_mask = nose_highlight_guard(landmarks, (height, width), resolved_w)

    return FacialAccessoryMasks(
        working_skin_mask=working,
        eyeglass_frame_mask=frame_mask,
        eyeglass_shadow_mask=shadow_mask,
        sticker_mask=sticker,
        anatomy_protect_mask=anatomy_prot,
        dimple_protect_mask=dimple_mask,
        nose_highlight_mask=nose_hi_mask,
        makeup_protect_mask=parsing_makeup_prot,
        tone_skin_mask=tone_mask,
    )


def detect_dimple_mask(
    l_filled: FloatMap,
    landmarks: Landmarks | None,
    clean_weight: FloatMap,
    face_width: float,
) -> FloatMap:
    """Detect 2D isotropic bowl-shaped cheek dimples and lower perioral dimples while rejecting 1D creases.

    Smile brackets are narrow 1D valleys (aspect > 3, lam2 ~ 0), whereas dimples are smooth 2D concave
    bowls with both Hessian principal curvatures positive (lam1 > 0, lam2 > 0, lam2 / lam1 >= 0.32),
    positive Gaussian curvature, soft perimeter gradients, and compact aspect ratios (< 2.4).
    """
    shape = l_filled.shape[:2]
    empty = np.zeros(shape, dtype=np.float32)
    if (
        landmarks is None
        or len(landmarks) < max(FACE_OVAL) + 1
        or not np.any(clean_weight > 0.15)
        or face_width < 24.0
    ):
        return empty

    lip_pts = landmarks[list(_LIP_INDICES)]
    lip_spread = float(np.linalg.norm(lip_pts.max(axis=0) - lip_pts.min(axis=0)))
    if lip_spread < face_width * 0.08:
        return empty

    right_axis, down_axis, _ = face_axes(landmarks)
    lip_center = np.mean(lip_pts, axis=0)
    lip_proj = (lip_pts - lip_center) @ right_axis
    corners = (
        (lip_pts[int(np.argmin(lip_proj))], -1.0),
        (lip_pts[int(np.argmax(lip_proj))], 1.0),
    )

    roi_raw = np.zeros(shape, dtype=np.uint8)
    angle_deg = float(np.degrees(np.arctan2(right_axis[1], right_axis[0])))
    for corner_pt, side_sign in corners:
        # Cheek dimple basin: ~0.08..0.24 * face_width outward from mouth corner, slightly above to level.
        cheek_c = corner_pt + right_axis * (side_sign * face_width * 0.155) - down_axis * (face_width * 0.045)
        cv2.ellipse(
            roi_raw,
            (int(round(float(cheek_c[0]))), int(round(float(cheek_c[1])))),
            (max(3, int(round(face_width * 0.095))), max(3, int(round(face_width * 0.085)))),
            angle_deg,
            0,
            360,
            255,
            -1,
        )
        # Pear-dimple (perioral dimple) basin: ~0.04..0.12 * face_width outward, below mouth corner.
        pear_c = corner_pt + right_axis * (side_sign * face_width * 0.075) + down_axis * (face_width * 0.068)
        cv2.ellipse(
            roi_raw,
            (int(round(float(pear_c[0]))), int(round(float(pear_c[1])))),
            (max(2, int(round(face_width * 0.055))), max(2, int(round(face_width * 0.055)))),
            angle_deg,
            0,
            360,
            255,
            -1,
        )

    # Exclude lips tightly so mouth-corner commissures never look like dimples.
    lip_hull = cv2.convexHull(np.rint(lip_pts).astype(np.int32))
    lip_excl = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(lip_excl, lip_hull, 255)
    lip_pad = max(2, round(face_width * 0.025))
    lip_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lip_pad * 2 + 1, lip_pad * 2 + 1))
    roi_valid = (roi_raw > 0) & (cv2.dilate(lip_excl, lip_k) == 0) & (clean_weight > 0.25)
    if not np.any(roi_valid):
        return empty

    # Broad local cheek brightness baseline and edge-sharpness map to distinguish soft bowls from dark moles.
    bg_l = _normalized_gauss(l_filled, clean_weight, max(3.5, face_width * 0.055), l_filled)
    dip = bg_l - l_filled
    gx = cv2.Sobel(l_filled, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(l_filled, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)

    scales = (max(1.8, face_width * 0.013), max(2.8, face_width * 0.022))
    best_bowl = np.zeros(shape, dtype=np.float32)
    best_iso = np.zeros(shape, dtype=np.float32)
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

        pos_both = (lam1 > 0.25) & (lam2 > 0.0)
        iso_ratio = np.where(pos_both, lam2 / np.maximum(lam1, 1e-4), 0.0)
        gauss_curv = np.where(pos_both, np.sqrt(np.maximum(0.0, lam1 * lam2)), 0.0)
        bowl = gauss_curv * smoothstep(iso_ratio, 0.28, 0.56)
        mask_better = bowl > best_bowl
        best_bowl = np.where(mask_better, bowl, best_bowl)
        best_iso = np.where(mask_better, iso_ratio, best_iso)

    cand = roi_valid & (best_bowl > 0.65) & (best_iso >= 0.40) & (dip >= 2.8) & (dip <= 20.0)
    if not np.any(cand):
        return empty

    count, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    min_area = max(9, int(round((face_width * 0.011) ** 2)))
    max_area = max(140, int(round((face_width * 0.145) ** 2)))
    dimple_raw = np.zeros(shape, dtype=np.uint8)
    edge_kernel = np.ones((3, 3), dtype=np.uint8)

    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not min_area <= area <= max_area:
            continue
        bx = int(stats[label, cv2.CC_STAT_LEFT])
        by = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        px0, py0 = max(0, bx - 1), max(0, by - 1)
        px1, py1 = min(shape[1], bx + bw + 1), min(shape[0], by + bh + 1)
        sub_comp = labels[py0:py1, px0:px1] == label
        peak_dip = float(np.max(dip[py0:py1, px0:px1][sub_comp]))
        if not (4.2 <= peak_dip <= 19.5):
            continue
        sy, sx = np.where(sub_comp)
        pts = np.column_stack((sx + px0, sy + py0)).astype(np.float32)
        (_, (w_rot, h_rot), _) = cv2.minAreaRect(pts)
        minor = max(1.0, float(min(w_rot, h_rot)))
        major = float(max(w_rot, h_rot))
        if (major / minor) >= 1.95:
            continue
        mean_iso = float(np.mean(best_iso[py0:py1, px0:px1][sub_comp]))
        if mean_iso < 0.42:
            continue
        # Reject diffuse mouth-corner laugh-bracket shadows below the lip line unless deeply spherical.
        comp_center = np.mean(pts, axis=0)
        comp_down_from_lip = float(np.dot(comp_center - lip_center, down_axis))
        if comp_down_from_lip > face_width * 0.02 and (peak_dip < 5.5 or mean_iso < 0.48):
            continue
        ring = (cv2.dilate(sub_comp.astype(np.uint8), edge_kernel) > 0) & (~sub_comp)
        p90_edge_grad = float(np.percentile(grad_mag[py0:py1, px0:px1][ring], 90)) if np.any(ring) else 0.0
        # Soft concave cheek dimples exhibit gradual edge slopes vs crisp pinpoint dark moles.
        if (p90_edge_grad / max(peak_dip, 1.0)) > 1.35 and area < max(16, int(round((face_width * 0.022) ** 2))):
            continue
        dimple_raw[py0:py1, px0:px1][sub_comp] = 255

    if not np.any(dimple_raw):
        return empty

    pad_r = max(2, round(face_width * 0.012))
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_r * 2 + 1, pad_r * 2 + 1))
    dimple_dilated = cv2.dilate(dimple_raw, dk)
    feather = max(1.5, face_width * 0.016)
    dimple_soft = cv2.GaussianBlur(dimple_dilated, (0, 0), feather).astype(np.float32) / 255.0
    return np.clip(dimple_soft * clean_weight * 1.15, 0.0, 0.96).astype(np.float32)


def nose_highlight_guard(
    landmarks: Landmarks | None,
    shape: tuple[int, int],
    face_width: float,
) -> FloatMap:
    """Protect 3D nose bridge highlight ridge, tip point, and inner-canthus pearl spots."""
    out = np.zeros(shape, dtype=np.float32)
    if landmarks is None or not _synthetic_landmarks_valid(landmarks, face_width):
        return out
    mask = np.zeros(shape, dtype=np.uint8)
    bridge_pts = np.rint(landmarks[list(_NOSE_BRIDGE_INDICES)]).astype(np.int32)
    cv2.polylines(mask, [bridge_pts], False, 255, max(2, round(face_width * 0.022)), cv2.LINE_AA)
    nose_tip = bridge_pts[-2]
    cv2.circle(mask, (int(nose_tip[0]), int(nose_tip[1])), max(2, round(face_width * 0.024)), 255, -1)
    for corner_idx in (133, 362):
        pt = landmarks[corner_idx]
        cv2.circle(mask, (int(round(float(pt[0]))), int(round(float(pt[1])))), max(1, round(face_width * 0.014)), 210, -1)
    return np.clip(cv2.GaussianBlur(mask, (0, 0), max(1.0, face_width * 0.012)).astype(np.float32) / 255.0, 0.0, 1.0)

