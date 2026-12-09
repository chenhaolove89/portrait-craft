"""Restrained, texture-preserving manual makeup & contour enhancement using FaceParsing + FaceMesh."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.couture_makeup import (
    apply_dewy_skin_highlight,
    apply_eyebrow_fill,
    apply_iris_clarity_and_lens,
)
from portrait_craft.retouch.face import Landmarks, Mask, RGBImage
from portrait_craft.retouch.skin_sculpt import face_axes
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

FloatMask = NDArray[np.float32]

# MediaPipe outer and inner lip contour rings (clockwise)
_OUTER_LIP_RING = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
)
_INNER_LIP_RING = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95,
)

# Upper & lower eyelid arcs (inner corner -> outer corner)
_LEFT_UPPER_LID = (133, 173, 157, 158, 159, 160, 161, 246, 33)
_RIGHT_UPPER_LID = (362, 398, 384, 385, 386, 387, 388, 466, 263)
_LEFT_LOWER_LID = (133, 155, 154, 153, 145, 144, 163, 7, 33)
_RIGHT_LOWER_LID = (362, 382, 381, 380, 374, 373, 390, 249, 263)

# Lower eyebrow boundary arcs (inner -> outer)
_LEFT_BROW_LOWER = (55, 65, 52, 53, 46)
_RIGHT_BROW_LOWER = (285, 295, 282, 283, 276)

# Cheekbone apple-cheek landmarks
_LEFT_CHEEK_PTS = (50, 118, 123, 205, 187)
_RIGHT_CHEEK_PTS = (280, 347, 352, 425, 411)

# Nose bridge and side contour landmarks
_NOSE_BRIDGE_PTS = (168, 6, 197, 195, 5, 4)

_LIPSTICK_SHADES: dict[str, tuple[float, float, float]] = {
    "bean_paste": (0.74, 0.34, 0.37),
    "peach": (0.87, 0.45, 0.40),
    "crimson": (0.73, 0.13, 0.18),
    "brick_red": (0.67, 0.21, 0.16),
}

_BLUSH_LAB_DELTAS: dict[str, tuple[float, float, float]] = {
    # (delta_L, delta_a, delta_b) for luminous translucent cream blush (never muddies bright skin)
    "peach": (-0.35, 7.6, 3.8),
    "rose": (-0.45, 9.2, 0.8),
    "apricot": (-0.30, 6.4, 5.4),
    "berry": (-0.75, 8.8, -1.6),
}


def _yaw_side_visibility(
    landmarks: Landmarks,
    right_axis: NDArray[np.float32],
    face_width: float,
) -> tuple[float, float]:
    """Return (viewer_left_vis, viewer_right_vis) in [0.15, 1.0] so 3/4 profile contour stays anatomical."""
    nose_x = float(landmarks[4] @ right_axis)
    oval_x = landmarks[[234, 454]] @ right_axis
    left_span = max(1.0, nose_x - float(oval_x[0]))
    right_span = max(1.0, float(oval_x[1]) - nose_x)
    ratio = (left_span - right_span) / max(1.0, left_span + right_span)
    # ratio > 0 means viewer-left cheek is nearer & viewer-right is far side
    left_vis = float(np.clip(1.0 - max(0.0, -ratio - 0.14) * 2.4, 0.15, 1.0))
    right_vis = float(np.clip(1.0 - max(0.0, ratio - 0.14) * 2.4, 0.15, 1.0))
    del face_width
    return left_vis, right_vis


def _soft_light_blend(base: NDArray[np.float32], blend: NDArray[np.float32]) -> NDArray[np.float32]:
    """W3C Soft Light compositing in float32 [0, 1]."""
    d = np.where(
        base <= 0.25,
        ((16.0 * base - 12.0) * base + 4.0) * base,
        np.sqrt(np.maximum(base, 0.0)),
    )
    return np.where(
        blend <= 0.5,
        base - (1.0 - 2.0 * blend) * base * (1.0 - base),
        base + (2.0 * blend - 1.0) * (d - base),
    )


def _poly_mask(shape: tuple[int, int], points: NDArray[np.float32]) -> NDArray[np.uint8]:
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.rint(points).astype(np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [pts], 255)
    return mask


def _hull_mask(shape: tuple[int, int], points: NDArray[np.float32]) -> NDArray[np.uint8]:
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.rint(points).astype(np.int32)
    if len(np.unique(pts, axis=0)) >= 3:
        cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    return mask


def _lip_mask(
    shape: tuple[int, int],
    landmarks: Landmarks,
    face_width: float,
    face_parsing: FaceParsingMaps | None,
) -> FloatMask:
    outer = _poly_mask(shape, landmarks[list(_OUTER_LIP_RING)])
    inner = _poly_mask(shape, landmarks[list(_INNER_LIP_RING)])
    landmark_lips = np.clip(outer.astype(np.float32) - inner.astype(np.float32), 0.0, 255.0) / 255.0

    if face_parsing is not None and face_parsing.classes_19.shape == shape:
        # Canonical 19-class indices: 11 = u_lip, 12 = l_lip (13 is hair!)
        parsed_lips = ((face_parsing.classes_19 == 11) | (face_parsing.classes_19 == 12)).astype(np.float32)
        if float(parsed_lips.max()) > 0.5:
            # Fuse semantic lip segmentation with landmark inner-mouth exclusion so teeth are never tinted
            inner_f = inner.astype(np.float32) / 255.0
            fused = np.maximum(parsed_lips * (1.0 - inner_f * 0.92), landmark_lips * 0.7)
            sigma = max(0.6, face_width * 0.0045)
            return np.clip(cv2.GaussianBlur(fused, (0, 0), sigma), 0.0, 1.0)

    sigma = max(0.7, face_width * 0.005)
    return np.clip(cv2.GaussianBlur(landmark_lips, (0, 0), sigma), 0.0, 1.0)


def _blush_mask(
    shape: tuple[int, int],
    landmarks: Landmarks,
    skin_float: FloatMask,
    face_width: float,
) -> FloatMask:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    right_axis, down_axis, _ = face_axes(landmarks)
    roll_rad = float(np.arctan2(right_axis[1], right_axis[0]))
    left_vis, right_vis = _yaw_side_visibility(landmarks, right_axis, face_width)

    for idx, (cheek_indices, vis) in enumerate(((_LEFT_CHEEK_PTS, left_vis), (_RIGHT_CHEEK_PTS, right_vis))):
        pts = landmarks[list(cheek_indices)]
        # Anchor blush high on the apple of the cheek, rotated cleanly with head roll.
        center = np.mean(pts, axis=0) - down_axis * (face_width * 0.018)
        cx, cy = float(center[0]), float(center[1])
        rx = max(6.0, face_width * 0.155)
        ry = max(5.0, face_width * 0.115)
        angle = roll_rad + np.deg2rad(-14.0 if idx == 0 else 14.0)
        cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
        dx = x_grid - cx
        dy = y_grid - cy
        u = (dx * cos_a + dy * sin_a) / rx
        v = (-dx * sin_a + dy * cos_a) / ry
        r = np.sqrt(u * u + v * v)
        ellipse = np.exp(-0.5 * (u * u + v * v) * 2.0).astype(np.float32)
        ellipse *= (1.0 - smoothstep(r, 0.72, 1.45)) * vis
        mask = np.maximum(mask, ellipse)

    # Strictly restrict blush to skin mask with gentle feather
    soft_skin = cv2.GaussianBlur(skin_float, (0, 0), max(1.0, face_width * 0.014))
    return np.clip(mask * soft_skin, 0.0, 1.0)


def _eyeshadow_mask(
    shape: tuple[int, int],
    landmarks: Landmarks,
    face_width: float,
) -> FloatMask:
    h, w = shape
    eye_exclude = np.zeros((h, w), dtype=np.uint8)
    for conn in (FACEMESH_LEFT_EYE, FACEMESH_RIGHT_EYE):
        pts = landmarks[sorted({p for e in conn for p in e})]
        eye_exclude = np.maximum(eye_exclude, _hull_mask(shape, pts))
    # Dilate slightly so lashes & lid margin remain 100% crisp and untouched
    lash_k = max(3, int(round(face_width * 0.012)) | 1)
    eye_exclude = cv2.dilate(eye_exclude, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lash_k, lash_k)))
    eye_keepout = cv2.GaussianBlur(eye_exclude.astype(np.float32) / 255.0, (0, 0), max(0.8, face_width * 0.005))

    brow_exclude = np.zeros((h, w), dtype=np.uint8)
    for conn in (FACEMESH_LEFT_EYEBROW, FACEMESH_RIGHT_EYEBROW):
        pts = landmarks[sorted({p for e in conn for p in e})]
        brow_exclude = np.maximum(brow_exclude, _hull_mask(shape, pts))
    brow_keepout = cv2.GaussianBlur(brow_exclude.astype(np.float32) / 255.0, (0, 0), max(1.0, face_width * 0.007))

    band = np.zeros((h, w), dtype=np.float32)
    for lid_idx, brow_idx in ((_LEFT_UPPER_LID, _LEFT_BROW_LOWER), (_RIGHT_UPPER_LID, _RIGHT_BROW_LOWER)):
        lid = landmarks[list(lid_idx)]
        brow = landmarks[list(brow_idx)]
        # Sample crease ridge ~45% from upper lid toward eyebrow lower margin
        brow_interp = np.stack(
            [
                np.interp(np.linspace(0, 1, len(lid)), np.linspace(0, 1, len(brow)), brow[:, 0]),
                np.interp(np.linspace(0, 1, len(lid)), np.linspace(0, 1, len(brow)), brow[:, 1]),
            ],
            axis=1,
        ).astype(np.float32)
        crease = lid * 0.56 + brow_interp * 0.44
        # Slight outer-corner wing extension for natural depth
        outer_vec = crease[-1] - crease[-2]
        wing = crease[-1] + outer_vec * 0.45
        polygon = np.vstack([lid, wing[None, :], crease[::-1]])
        raw = _poly_mask(shape, polygon).astype(np.float32) / 255.0
        band = np.maximum(band, raw)

    sigma = max(1.5, face_width * 0.018)
    feathered = cv2.GaussianBlur(band, (0, 0), sigma)
    safe = feathered * (1.0 - np.clip(eye_keepout * 1.15, 0.0, 1.0)) * (1.0 - np.clip(brow_keepout * 0.9, 0.0, 1.0))
    return np.clip(safe * 1.35, 0.0, 1.0)


def _aegyo_sal_masks(
    shape: tuple[int, int],
    landmarks: Landmarks,
    skin_float: FloatMask,
    face_width: float,
) -> tuple[FloatMask, FloatMask]:
    """Build anatomical lower-lid aegyo-sal cushion highlight and subtle warm under-crease masks."""
    h, w = shape
    eye_exclude = np.zeros((h, w), dtype=np.uint8)
    for conn in (FACEMESH_LEFT_EYE, FACEMESH_RIGHT_EYE):
        pts = landmarks[sorted({p for e in conn for p in e})]
        eye_exclude = np.maximum(eye_exclude, _hull_mask(shape, pts))
    lash_k = max(3, int(round(face_width * 0.011)) | 1)
    eye_exclude = cv2.dilate(eye_exclude, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lash_k, lash_k)))
    eye_keepout = cv2.GaussianBlur(eye_exclude.astype(np.float32) / 255.0, (0, 0), max(0.7, face_width * 0.005))

    right_axis, down_axis, _ = face_axes(landmarks)
    left_vis, right_vis = _yaw_side_visibility(landmarks, right_axis, face_width)

    hi_band = np.zeros((h, w), dtype=np.float32)
    sh_band = np.zeros((h, w), dtype=np.float32)
    hi_thick = max(2, int(round(face_width * 0.022)))
    sh_thick = max(2, int(round(face_width * 0.014)))

    for lid_idx, vis in ((_LEFT_LOWER_LID, left_vis), (_RIGHT_LOWER_LID, right_vis)):
        pts = landmarks[list(lid_idx)]
        # Focus along inner-mid to mid-outer lower lid (indices 1..7), tapering cleanly at corners.
        core = pts[1:8]
        t = np.linspace(0.0, 1.0, len(core), dtype=np.float32)
        arch = np.maximum(0.0, np.sin(np.pi * t)).astype(np.float32) ** 0.75
        hi_pts = core + down_axis[None, :] * (face_width * (0.024 + 0.016 * arch)[:, None])
        sh_pts = core[1:-1] + down_axis[None, :] * (face_width * (0.056 + 0.018 * arch[1:-1])[:, None])
        cv2.polylines(
            hi_band,
            [np.rint(hi_pts).astype(np.int32)],
            False,
            float(0.92 * vis),
            thickness=hi_thick,
            lineType=cv2.LINE_AA,
        )
        cv2.polylines(
            sh_band,
            [np.rint(sh_pts).astype(np.int32)],
            False,
            float(0.70 * vis),
            thickness=sh_thick,
            lineType=cv2.LINE_AA,
        )

    hi_soft = cv2.GaussianBlur(hi_band, (0, 0), max(1.4, face_width * 0.015))
    sh_soft = cv2.GaussianBlur(sh_band, (0, 0), max(1.6, face_width * 0.017))
    # Prevent shadow line from overlapping the cushion peak.
    sh_clean = sh_soft * (1.0 - np.clip(hi_soft * 1.4, 0.0, 0.92))
    soft_skin = cv2.GaussianBlur(skin_float, (0, 0), max(1.0, face_width * 0.012))
    keep = (1.0 - np.clip(eye_keepout * 1.2, 0.0, 1.0)) * soft_skin
    return np.clip(hi_soft * keep, 0.0, 1.0), np.clip(sh_clean * keep, 0.0, 1.0)


def _contour_offset(
    shape: tuple[int, int],
    landmarks: Landmarks,
    skin_float: FloatMask,
    face_width: float,
) -> FloatMask:
    """Build roll- & yaw-aligned 3D sculpting field (+T-zone/bridge/apple-cheek/chin, -nose sides & jaw hollow)."""
    h, w = shape
    highlight = np.zeros((h, w), dtype=np.float32)
    shadow = np.zeros((h, w), dtype=np.float32)
    right_axis, down_axis, _ = face_axes(landmarks)
    roll_deg = float(np.degrees(np.arctan2(right_axis[1], right_axis[0])))
    left_vis, right_vis = _yaw_side_visibility(landmarks, right_axis, face_width)

    # 1. Slender 3D nose bridge highlight ridge (stop short of oily nose tip ball)
    bridge_pts = np.rint(landmarks[list(_NOSE_BRIDGE_PTS[:-1])]).astype(np.int32)
    bridge_thick = max(2, int(round(face_width * 0.026)))
    cv2.polylines(highlight, [bridge_pts], False, 0.85, thickness=bridge_thick, lineType=cv2.LINE_AA)

    # Forehead glabella & chin point subtle 3D highlights (aligned to face down_axis)
    t_pt = landmarks[9] - down_axis * (face_width * 0.13)
    cv2.ellipse(
        highlight,
        (int(round(float(t_pt[0]))), int(round(float(t_pt[1])))),
        (max(3, int(round(face_width * 0.105))), max(2, int(round(face_width * 0.060)))),
        roll_deg,
        0,
        360,
        0.52,
        -1,
        lineType=cv2.LINE_AA,
    )
    chin_pt = landmarks[152] - down_axis * (face_width * 0.065)
    cv2.ellipse(
        highlight,
        (int(round(float(chin_pt[0]))), int(round(float(chin_pt[1])))),
        (max(3, int(round(face_width * 0.068))), max(2, int(round(face_width * 0.042)))),
        roll_deg,
        0,
        360,
        0.46,
        -1,
        lineType=cv2.LINE_AA,
    )
    # Soft apple-cheek high-point glow (sculpted studio bounce light)
    for cheek_idx, vis in ((_LEFT_CHEEK_PTS, left_vis), (_RIGHT_CHEEK_PTS, right_vis)):
        c_pt = np.mean(landmarks[list(cheek_idx)], axis=0) - down_axis * (face_width * 0.032)
        cv2.ellipse(
            highlight,
            (int(round(float(c_pt[0]))), int(round(float(c_pt[1])))),
            (max(3, int(round(face_width * 0.088))), max(2, int(round(face_width * 0.058)))),
            roll_deg,
            0,
            360,
            float(0.45 * vis),
            -1,
            lineType=cv2.LINE_AA,
        )

    # 2. Nose side shadows along roll-aligned `right_axis`, attenuated on far side of 3/4 yaw
    side_shift = max(3.0, face_width * 0.068)
    side_thick = max(2, int(round(face_width * 0.028)))
    for sign, vis in ((-1.0, left_vis), (1.0, right_vis)):
        shifted = landmarks[list(_NOSE_BRIDGE_PTS)].copy() + (right_axis[None, :] * (sign * side_shift))
        cv2.polylines(
            shadow,
            [np.rint(shifted).astype(np.int32)],
            False,
            float(0.80 * vis),
            thickness=side_thick,
            lineType=cv2.LINE_AA,
        )

    # 3. Sub-cheekbone & jaw-edge shadows (yaw-weighted so 3/4 profile far edge stays clean)
    for cheek_pts, vis in (((137, 215, 172), left_vis), ((366, 435, 397), right_vis)):
        pts = np.rint(landmarks[list(cheek_pts)]).astype(np.int32)
        cv2.polylines(
            shadow,
            [pts],
            False,
            float(0.68 * vis),
            thickness=max(3, int(round(face_width * 0.062))),
            lineType=cv2.LINE_AA,
        )

    sigma_hi = max(2.0, face_width * 0.024)
    sigma_sh = max(2.4, face_width * 0.028)
    hi_soft = cv2.GaussianBlur(highlight, (0, 0), sigma_hi)
    sh_soft = cv2.GaussianBlur(shadow, (0, 0), sigma_sh)
    # Prevent bilateral nose-side shadow tails from overlapping across the central bridge ridge.
    sh_clean = sh_soft * (1.0 - np.clip(hi_soft * 1.45, 0.0, 0.92))
    soft_skin = cv2.GaussianBlur(skin_float, (0, 0), max(1.0, face_width * 0.014))
    return np.clip((hi_soft * 0.24 - sh_clean * 0.19) * soft_skin, -0.24, 0.24)


def apply_lip_wrinkle_smooth(
    rgb: NDArray[np.float32],
    lip_alpha: FloatMask,
    strength: float,
    face_width: float,
) -> NDArray[np.float32]:
    """Soften deep vertical lip wrinkles and heal dry chapped whitish flakes while keeping crisp lip borders."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4 or float(lip_alpha.max()) <= 1e-3:
        return rgb

    ys, xs = np.nonzero(lip_alpha > 0.05)
    if len(ys) < 16:
        return rgb
    h, w = rgb.shape[:2]
    pad = max(4, round(face_width * 0.025))
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)

    sub_alpha = lip_alpha[y0:y1, x0:x1]
    lip_bin = (sub_alpha > 0.35).astype(np.uint8)
    if int(np.count_nonzero(lip_bin)) < 16:
        return rgb

    # Interior distance weight keeps outer vermilion lip border & corners razor-sharp.
    dist = cv2.distanceTransform(lip_bin, cv2.DIST_L2, 3)
    border_w = max(1.6, min(8.0, face_width * 0.012))
    inner_core = smoothstep(dist / np.float32(border_w), 0.30, 1.0)
    interior_w = np.clip(sub_alpha * inner_core, np.float32(0.0), np.float32(1.0))
    if float(interior_w.max()) < 0.05:
        return rgb

    sub_u8 = np.rint(np.clip(rgb[y0:y1, x0:x1], 0.0, 1.0) * 255.0).astype(np.uint8)
    lab = rgb_to_lab(sub_u8)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    core_sel = interior_w > 0.45
    if int(np.count_nonzero(core_sel)) < 12:
        core_sel = lip_bin > 0
    med_l = float(np.median(l_ch[core_sel]))
    med_a = float(np.median(a_ch[core_sel]))
    med_b = float(np.median(b_ch[core_sel]))

    # Edge-preserving bilateral base + morphological closing upper envelope fills deep dark lip creases.
    sigma_space = max(2.2, min(12.0, face_width * 0.024))
    l_f32 = l_ch.astype(np.float32)
    l_base = cv2.bilateralFilter(l_f32, 0, 22.0, sigma_space)
    crease_r = max(2, min(7, round(face_width * 0.016)))
    k_crease = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (crease_r * 2 + 1, crease_r * 2 + 1))
    l_closed = cv2.GaussianBlur(cv2.morphologyEx(l_f32, cv2.MORPH_CLOSE, k_crease), (0, 0), 1.0)
    l_fill_ref = np.maximum(l_base, np.minimum(l_closed, np.float32(med_l + 6.0)))
    a_base = cv2.bilateralFilter(a_ch.astype(np.float32), 0, 14.0, sigma_space)
    b_base = cv2.bilateralFilter(b_ch.astype(np.float32), 0, 14.0, sigma_space)

    # 1) Deep vertical wrinkle valleys: fill dark creases while sparing natural closed-mouth shadow seam.
    seam_guard = smoothstep(l_f32, max(12.0, med_l * 0.30), max(22.0, med_l * 0.50))
    wrinkle_valley = np.maximum(np.float32(0.0), l_fill_ref - l_f32)
    l_filled = l_f32 + wrinkle_valley * (np.float32(0.80 * s) * interior_w * seam_guard)

    # 2) Dry chapped flakes: pale desaturated patches inside lip interior (excluding clean glossy highlights).
    a_drop = np.maximum(np.float32(0.0), np.float32(med_a) - a_ch)
    specular_guard = np.float32(1.0) - smoothstep(l_ch, 82.0, 94.0)
    flake_gate = (
        smoothstep(a_drop, 3.0, 11.0)
        * smoothstep(l_ch - l_base, -1.5, 4.5)
        * specular_guard
        * interior_w
        * np.float32(s)
    )
    flake_w = np.clip(flake_gate * np.float32(0.82), np.float32(0.0), np.float32(0.82))

    # Gentle overall micro-chapping softness across lip interior while preserving glossy specular peaks.
    soft_w = np.clip(interior_w * seam_guard * specular_guard * np.float32(0.32 * s), np.float32(0.0), np.float32(0.45))

    lab_out = lab.copy()
    l_target = l_filled + (l_base - l_filled) * np.maximum(flake_w * np.float32(0.85), soft_w)
    lab_out[:, :, 0] = np.clip(l_target, np.float32(0.0), np.float32(100.0))
    lab_out[:, :, 1] = a_ch + (a_base - a_ch) * soft_w + (np.float32(med_a) - a_ch) * flake_w
    lab_out[:, :, 2] = b_ch + (b_base - b_ch) * soft_w + (np.float32(med_b) - b_ch) * flake_w

    repaired_f32 = lab_to_rgb(lab_out).astype(np.float32) * np.float32(1.0 / 255.0)
    out = rgb.copy()
    blend = smoothstep(interior_w, 0.01, 0.08)[:, :, None]
    out[y0:y1, x0:x1] = np.clip(
        rgb[y0:y1, x0:x1] * (np.float32(1.0) - blend) + repaired_f32 * blend,
        np.float32(0.0),
        np.float32(1.0),
    )
    return out


def apply_manual_makeup(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    strengths: RetouchStrengths,
    *,
    face_width: float,
    face_parsing: FaceParsingMaps | None = None,
    protect_mask: FloatMask | None = None,
    child_safe: bool = False,
) -> RGBImage:
    """Apply lip wrinkle repair, lipstick, blush, eyeshadow, aegyo-sal, contour, and couture H1 makeup."""
    eff_aegyo = 0.0 if child_safe else float(strengths.aegyo_sal)
    eff_lip_smooth = min(0.25, float(strengths.lip_wrinkle_smooth)) if child_safe else float(strengths.lip_wrinkle_smooth)
    eff_brow_fill = 0.0 if child_safe else float(strengths.eyebrow_fill)
    eff_iris_clarity = min(0.25, float(strengths.iris_clarity)) if child_safe else float(strengths.iris_clarity)
    eff_lens_tint = 0.0 if child_safe else float(strengths.contact_lens_tint)
    eff_dewy = 0.0 if child_safe else float(strengths.dewy_skin_highlight)
    if (
        max(
            eff_lip_smooth,
            strengths.lipstick,
            strengths.blush,
            strengths.eyeshadow,
            strengths.contour,
            eff_aegyo,
            eff_brow_fill,
            eff_iris_clarity,
            eff_lens_tint,
            eff_dewy,
        )
        <= 0.0
    ):
        return image.copy()

    shape = image.shape[:2]
    rgb = image.astype(np.float32) / 255.0
    skin_float = skin_mask.astype(np.float32) / 255.0
    guard = (
        np.clip(1.0 - protect_mask, 0.0, 1.0).astype(np.float32)
        if protect_mask is not None and protect_mask.shape == shape
        else np.ones(shape, dtype=np.float32)
    )
    if face_parsing is not None and face_parsing.eyeglass_frame.shape == shape:
        guard = guard * (1.0 - smoothstep(face_parsing.eyeglass_frame, 0.15, 0.55))

    lip_alpha_cached: FloatMask | None = None
    if eff_lip_smooth > 0.0 or strengths.lipstick > 0.0:
        lip_alpha_cached = _lip_mask(shape, landmarks, face_width, face_parsing) * guard

    # 0. Dry chapped lip flake removal & deep vertical lip wrinkle softening (strictly protects outer lip line)
    if eff_lip_smooth > 0.0 and lip_alpha_cached is not None:
        rgb = apply_lip_wrinkle_smooth(rgb, lip_alpha_cached, eff_lip_smooth, face_width)

    # 1. Lipstick (Multiply + Soft Light with original lip high-frequency crease & specular retention)
    if strengths.lipstick > 0.0 and lip_alpha_cached is not None:
        lip_alpha = lip_alpha_cached
        if float(lip_alpha.max()) > 1e-4:
            shade = np.array(
                _LIPSTICK_SHADES.get(strengths.lipstick_shade, _LIPSTICK_SHADES["bean_paste"]),
                dtype=np.float32,
            )[None, None, :]
            luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            # Preserve natural lip highlights so lips stay dimensional and never look painted flat
            specular_preserve = 1.0 - 0.55 * smoothstep(luma, 0.72, 0.94)
            high_freq = luma - cv2.GaussianBlur(luma, (0, 0), max(0.8, face_width * 0.008))

            multiplied = rgb * (0.28 + 0.72 * shade)
            soft_lit = _soft_light_blend(rgb, np.broadcast_to(shade, rgb.shape))
            tinted = 0.58 * soft_lit + 0.42 * multiplied
            # Restore micro lip-line contrast
            tinted = np.clip(tinted + high_freq[..., None] * 0.35, 0.0, 1.0)

            eff_alpha = (lip_alpha * specular_preserve * (0.58 * strengths.lipstick))[..., None]
            rgb = rgb * (1.0 - eff_alpha) + tinted * eff_alpha

            # Commercial lipstick finish modulation: velvet matte vs. glassy gloss (satin stays unchanged)
            finish = strengths.lipstick_finish
            if finish == "matte":
                lip_luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                lip_vals = lip_luma[lip_alpha > 0.35]
                if lip_vals.size >= 16:
                    target_l = float(np.percentile(lip_vals, 58))
                    excess = np.maximum(0.0, lip_luma - target_l)
                    damp = (lip_alpha * (0.62 * strengths.lipstick) * smoothstep(lip_luma, target_l, target_l + 0.16))[..., None]
                    matte_rgb = np.clip(rgb - excess[..., None] * 0.52, 0.0, 1.0)
                    rgb = rgb * (1.0 - damp) + matte_rgb * damp
            elif finish == "gloss":
                # Concentric lip-belly highlight modulated by distance from lip edge & natural curvature
                lip_bin = (lip_alpha > 0.45).astype(np.uint8)
                if int(np.count_nonzero(lip_bin)) >= 16:
                    dist = cv2.distanceTransform(lip_bin, cv2.DIST_L2, 3)
                    d_max = max(1.0, float(dist.max()))
                    belly = smoothstep(dist / d_max, 0.35, 0.85)
                    lip_luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    luma_hi = smoothstep(lip_luma, float(np.percentile(lip_luma[lip_bin > 0], 55)), 0.92)
                    gloss_mask = cv2.GaussianBlur(belly * (0.45 + 0.55 * luma_hi) * lip_alpha, (0, 0), max(0.8, face_width * 0.008))
                    gloss_amt = (gloss_mask * (0.34 * strengths.lipstick))[..., None]
                    gloss_tint = np.array([1.0, 0.97, 0.96], dtype=np.float32)[None, None, :]
                    rgb = np.clip(rgb + gloss_amt * (gloss_tint - rgb), 0.0, 1.0)

    # 2. Blush (luminous Lab-space translucent cheek tint preserving pores & highlight brightness)
    if strengths.blush > 0.0:
        blush_alpha = _blush_mask(shape, landmarks, skin_float, face_width) * guard
        if float(blush_alpha.max()) > 1e-4:
            dl_s, da_s, db_s = _BLUSH_LAB_DELTAS.get(strengths.blush_shade, _BLUSH_LAB_DELTAS["peach"])
            u8_curr = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
            lab_b = rgb_to_lab(u8_curr)
            l_b = lab_b[:, :, 0]
            # Adapt dark-edge guard to the face's own skin luminance so deep skin tones retain natural blush
            skin_core_b = skin_float > 0.55
            skin_l_med = float(np.median(l_b[skin_core_b])) if np.any(skin_core_b) else 62.0
            dark_lo = min(26.0, max(8.0, skin_l_med * 0.40))
            dark_hi = min(44.0, max(16.0, skin_l_med * 0.68))
            # Protect dark lashes/hair edges & preserve peak specular luster
            luma_gate = smoothstep(l_b, dark_lo, dark_hi) * (1.0 - 0.35 * smoothstep(l_b, 84.0, 96.0))
            eff_b = blush_alpha * luma_gate * float(np.clip(strengths.blush, 0.0, 1.0)) * 0.72
            lab_b[:, :, 0] = np.clip(l_b + dl_s * eff_b, 0.0, 100.0)
            lab_b[:, :, 1] = lab_b[:, :, 1] + da_s * eff_b
            lab_b[:, :, 2] = lab_b[:, :, 2] + db_s * eff_b
            rgb = lab_to_rgb(lab_b).astype(np.float32) / 255.0

    # 3. Eyeshadow (warm taupe-brown dimensional lid shading, eyes & lashes excluded)
    if strengths.eyeshadow > 0.0:
        shadow_alpha = _eyeshadow_mask(shape, landmarks, face_width) * guard
        if float(shadow_alpha.max()) > 1e-4:
            taupe = np.array([0.42, 0.29, 0.24], dtype=np.float32)[None, None, :]
            shaded = 0.65 * (rgb * taupe) + 0.35 * _soft_light_blend(rgb, np.broadcast_to(taupe, rgb.shape))
            eff_alpha = (shadow_alpha * (0.38 * strengths.eyeshadow))[..., None]
            rgb = rgb * (1.0 - eff_alpha) + shaded * eff_alpha

    # 4. Aegyo-sal (warm luminous lower-lid cushion + whisper-soft warm taupe crease, adult only)
    if eff_aegyo > 0.0:
        aegyo_hi, aegyo_sh = _aegyo_sal_masks(shape, landmarks, skin_float, face_width)
        aegyo_hi = aegyo_hi * guard * eff_aegyo
        aegyo_sh = aegyo_sh * guard * eff_aegyo
        if float(aegyo_hi.max()) > 1e-4 or float(aegyo_sh.max()) > 1e-4:
            pearl_tint = np.array([1.0, 0.96, 0.91], dtype=np.float32)[None, None, :]
            hi_alpha = np.clip(aegyo_hi * 0.16, 0.0, 0.22)[..., None]
            rgb = np.clip(rgb + hi_alpha * (pearl_tint - rgb * 0.65), 0.0, 1.0)
            crease_tint = np.array([0.46, 0.34, 0.28], dtype=np.float32)[None, None, :]
            sh_alpha = np.clip(aegyo_sh * 0.12, 0.0, 0.16)[..., None]
            rgb = rgb * (1.0 - sh_alpha) + (rgb * crease_tint) * sh_alpha

    # 5. Facial Contour & 3D Highlight (warm-balanced Soft Light sculpting, never dull gray)
    if strengths.contour > 0.0:
        offset = _contour_offset(shape, landmarks, skin_float, face_width) * guard * strengths.contour
        if float(np.max(np.abs(offset))) > 1e-5:
            luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            dodge_curve = np.where(
                luma <= 0.25,
                ((16.0 * luma - 12.0) * luma + 4.0) * luma,
                np.sqrt(np.maximum(luma, 0.0)),
            )
            signed = 2.0 * offset
            response = np.where(signed >= 0.0, dodge_curve - luma, luma * (1.0 - luma))
            delta = signed * response
            delta = np.clip(delta, -rgb.min(axis=2), 1.0 - rgb.max(axis=2))
            rgb = np.clip(rgb + delta[..., None], 0.0, 1.0)
            # Keep contour shadows softly warm-taupe rather than muddy cool gray.
            neg_warm = np.maximum(0.0, -delta) * 0.22
            rgb[:, :, 0] = np.clip(rgb[:, :, 0] + neg_warm * 0.45, 0.0, 1.0)
            rgb[:, :, 2] = np.clip(rgb[:, :, 2] - neg_warm * 0.55, 0.0, 1.0)

    # 6. Route H1 Couture Makeup: dewy specular highlights (pure low-freq RGB), eyebrow fill & iris/lens (Lab).
    if eff_dewy > 0.0:
        rgb = apply_dewy_skin_highlight(
            rgb,
            landmarks,
            skin_float,
            face_width,
            eff_dewy,
            guard,
        )

    if max(eff_brow_fill, eff_iris_clarity, eff_lens_tint) > 0.0:
        u8_pre = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        lab_c = rgb_to_lab(u8_pre)
        lab_before = lab_c.copy()
        if eff_brow_fill > 0.0:
            apply_eyebrow_fill(
                lab_c,
                landmarks,
                face_width,
                eff_brow_fill,
                guard,
                face_parsing=face_parsing,
            )
        if eff_iris_clarity > 0.0 or eff_lens_tint > 0.0:
            apply_iris_clarity_and_lens(
                lab_c,
                landmarks,
                face_width,
                iris_clarity=eff_iris_clarity,
                contact_lens_tint=eff_lens_tint,
                contact_lens_shade=strengths.contact_lens_shade,
                guard=guard,
            )
        # Convert only pixels actually touched by H1 so untouched/protected pixels have strict zero rounding drift.
        changed = np.max(np.abs(lab_c - lab_before), axis=2) > 1e-4
        if np.any(changed):
            converted_u8 = lab_to_rgb(lab_c)
            out_u8 = u8_pre.copy()
            out_u8[changed] = converted_u8[changed]
            return out_u8
        return u8_pre

    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
