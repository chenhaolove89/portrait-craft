"""Opt-in, bounded local face geometry using a single inverse-warp remap."""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.face import (
    EYE_REGIONS,
    FACE_OVAL,
    Landmarks,
    RGBImage,
    extract_head_euler_degrees,
)
from portrait_craft.retouch.face_symmetry import (
    apply_eye_and_brow_symmetry_warp,
    apply_head_tilt_warp,
    compute_3d_yaw_near_far_boost,
)
from portrait_craft.retouch.tonal_math import smoothstep

LIP_POINTS = sorted({point for edge in FACEMESH_LIPS for point in edge})
LEFT_EYE_POINTS = sorted({point for edge in FACEMESH_LEFT_EYE for point in edge})
RIGHT_EYE_POINTS = sorted({point for edge in FACEMESH_RIGHT_EYE for point in edge})
LEFT_BROW_POINTS = sorted({point for edge in FACEMESH_LEFT_EYEBROW for point in edge})
RIGHT_BROW_POINTS = sorted({point for edge in FACEMESH_RIGHT_EYEBROW for point in edge})
NOSE_BRIDGE_POINTS: tuple[int, ...] = (168, 6, 197, 195, 5, 4, 1)
NOSE_SHIELD_POINTS: tuple[int, ...] = (
    168,
    6,
    197,
    195,
    5,
    4,
    1,
    2,
    129,
    49,
    102,
    64,
    98,
    97,
    326,
    327,
    294,
    331,
    279,
    358,
)


def face_geometry_strength(strengths: RetouchStrengths) -> float:
    """Return maximum active facial geometry magnitude across all facial reshape controls."""
    return max(
        abs(strengths.eye_size),
        abs(strengths.nose_width),
        abs(strengths.mouth_width),
        strengths.jaw_slim,
        strengths.cheekbone_slim,
        strengths.smooth_face_contour,
        abs(strengths.chin_length),
        abs(strengths.face_scale),
        strengths.smile_lift,
        abs(strengths.hairline_height),
        abs(strengths.eye_distance),
        strengths.double_chin_removal * 0.55,
        strengths.hair_volume * 0.65,
        strengths.eye_symmetry,
        strengths.brow_symmetry,
        strengths.head_tilt_correct,
    )


def _gaussian_smooth_1d(arr: NDArray[np.float32], sigma: float) -> NDArray[np.float32]:
    if sigma <= 0.1 or arr.size < 3:
        return arr.copy()
    radius = max(1, int(round(sigma * 3.0)))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (xs / sigma) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.pad(arr, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _extract_side_contour_profiles(
    oval: NDArray[np.float32],
    mid_origin: NDArray[np.float32],
    top_ref: NDArray[np.float32],
    right_axis: NDArray[np.float32],
    down_axis: NDArray[np.float32],
    face_h_axis: float,
    fallback_half_w: float,
    v_samples: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Sample left (u < 0) and right (u > 0) half-width curves along normalized face height v."""
    rel = oval - mid_origin[None, :]
    u_oval = rel @ right_axis
    v_oval = ((oval - top_ref[None, :]) @ down_axis) / max(8.0, face_h_axis)

    def _one_side(side_mask: NDArray[np.bool_], sign: float) -> NDArray[np.float32]:
        vs = v_oval[side_mask]
        ws = (u_oval[side_mask] * sign).astype(np.float32)
        if vs.size < 4:
            # Smooth elliptical fallback for minimal synthetic contours.
            s = np.clip((v_samples - 0.5) / 0.52, -1.0, 1.0)
            return (fallback_half_w * np.sqrt(np.maximum(0.05, 1.0 - s * s))).astype(np.float32)
        order = np.argsort(vs)
        vs_sorted = vs[order]
        ws_sorted = np.maximum(0.0, ws[order])
        # Collapse near-duplicate v coordinates by taking outer envelope width.
        v_uniq: list[float] = [0.0]
        w_uniq: list[float] = [max(4.0, float(ws_sorted[0]) * 0.35)]
        for v_pt, w_pt in zip(vs_sorted.tolist(), ws_sorted.tolist(), strict=True):
            if v_pt - v_uniq[-1] < 0.015:
                w_uniq[-1] = max(w_uniq[-1], w_pt)
            else:
                v_uniq.append(v_pt)
                w_uniq.append(w_pt)
        if v_uniq[-1] < 1.0:
            v_uniq.append(1.0)
            w_uniq.append(0.0)
        sampled = np.interp(
            v_samples,
            np.asarray(v_uniq, dtype=np.float32),
            np.asarray(w_uniq, dtype=np.float32),
        ).astype(np.float32)
        return _gaussian_smooth_1d(sampled, 1.2)

    left_w = _one_side(u_oval < 0.0, -1.0)
    right_w = _one_side(u_oval > 0.0, 1.0)
    return left_w, right_w


def _has_valid_nose_landmarks(
    shifted_landmarks: Landmarks,
    oval: NDArray[np.float32],
    face_h_axis: float,
) -> bool:
    """Return True when interior nose landmarks represent real 3D anatomy rather than collapsed placeholders."""
    if len(shifted_landmarks) <= max(NOSE_SHIELD_POINTS):
        return False
    nose_bridge = shifted_landmarks[168]
    nose_tip = shifted_landmarks[1]
    span = float(np.linalg.norm(nose_tip - nose_bridge))
    if span < max(4.0, face_h_axis * 0.06):
        return False
    oval_min = np.min(oval, axis=0)
    oval_max = np.max(oval, axis=0)
    pad = max(8.0, face_h_axis * 0.15)
    for pt in (nose_bridge, nose_tip):
        if (
            pt[0] < oval_min[0] - pad
            or pt[0] > oval_max[0] + pad
            or pt[1] < oval_min[1] - pad
            or pt[1] > oval_max[1] + pad
        ):
            return False
    return True


def _compute_yaw_side_profile(
    shifted_landmarks: Landmarks,
    oval: NDArray[np.float32],
    eye_infos: list[tuple[float, float, float, float, NDArray[np.float32]]],
    mid_origin: NDArray[np.float32],
    eye_mid_pt: NDArray[np.float32],
    top_ref: NDArray[np.float32],
    right_axis: NDArray[np.float32],
    down_axis: NDArray[np.float32],
    face_w_axis: float,
    face_h_axis: float,
    pose_matrix: NDArray[np.float32] | None = None,
) -> tuple[float, float, float, float]:
    """Compute asymmetric 3D-yaw side safety weights (left_safety, right_safety, left_ratio, right_ratio).

    On 3/4 turned faces, the away-facing side's MediaPipe FACE_OVAL collapses directly onto the
    far brow, outer eye orbit, eyelashes, and nose rim. That away-facing side must smoothly decay
    all the way to 0.0 (for side_ratio <= 0.65) while frontal faces (side_ratio >= 0.85) retain
    full 1.0 contour sculpting strength.
    """
    valid_nose = _has_valid_nose_landmarks(shifted_landmarks, oval, face_h_axis)
    if valid_nose:
        nose_bridge = shifted_landmarks[168]
        nose_tip = shifted_landmarks[1]
        axis_origin = (nose_bridge * 0.5 + nose_tip * 0.5).astype(np.float32)
    else:
        axis_origin = mid_origin

    u_oval = (oval - axis_origin[None, :]) @ right_axis
    v_oval = ((oval - top_ref[None, :]) @ down_axis) / max(8.0, face_h_axis)
    mid_band = (v_oval >= 0.28) & (v_oval <= 0.80)
    left_mask = mid_band & (u_oval < 0.0)
    right_mask = mid_band & (u_oval > 0.0)
    w_left = float(np.max(-u_oval[left_mask])) if np.any(left_mask) else 0.0
    w_right = float(np.max(u_oval[right_mask])) if np.any(right_mask) else 0.0
    w_max = max(w_left, w_right, 1e-4)

    ratio_l = float(np.clip(w_left / w_max, 0.0, 1.0))
    ratio_r = float(np.clip(w_right / w_max, 0.0, 1.0))

    # Primary yaw decay: <= 0.65 -> strict 0.0, [0.65, 0.85] -> smoothstep, >= 0.85 -> full 1.0.
    left_safety = float(smoothstep(np.array([ratio_l], dtype=np.float32), 0.65, 0.85)[0])
    right_safety = float(smoothstep(np.array([ratio_r], dtype=np.float32), 0.65, 0.85)[0])

    if len(eye_infos) >= 2:
        left_eye_pts = eye_infos[0][4]
        right_eye_pts = eye_infos[-1][4]
        eye_w_l = max(1.0, float(np.ptp(left_eye_pts @ right_axis)))
        eye_w_r = max(1.0, float(np.ptp(right_eye_pts @ right_axis)))
        eye_w_max = max(eye_w_l, eye_w_r, 1e-4)
        eye_ratio_l = eye_w_l / eye_w_max
        eye_ratio_r = eye_w_r / eye_w_max

        # Eye-to-oval clearance prevents inward contour pull whenever an outer eye corner sits near the edge.
        outer_eye_l = max(4.0, float(-np.min((left_eye_pts - axis_origin[None, :]) @ right_axis)))
        outer_eye_r = max(4.0, float(np.max((right_eye_pts - axis_origin[None, :]) @ right_axis)))
        clear_l = float(smoothstep(np.array([w_left / outer_eye_l], dtype=np.float32), 1.12, 1.32)[0])
        clear_r = float(smoothstep(np.array([w_right / outer_eye_r], dtype=np.float32), 1.12, 1.32)[0])
        eye_vis_l = float(smoothstep(np.array([eye_ratio_l], dtype=np.float32), 0.72, 0.88)[0])
        eye_vis_r = float(smoothstep(np.array([eye_ratio_r], dtype=np.float32), 0.72, 0.88)[0])

        left_safety *= clear_l * eye_vis_l
        right_safety *= clear_r * eye_vis_r

    if valid_nose:
        nose_tip = shifted_landmarks[1]
        nose_yaw = float(np.dot(nose_tip - eye_mid_pt, right_axis)) / max(8.0, face_w_axis)
        if nose_yaw < 0.0:
            left_safety *= float(1.0 - smoothstep(np.array([-nose_yaw], dtype=np.float32), 0.035, 0.075)[0])
        elif nose_yaw > 0.0:
            right_safety *= float(1.0 - smoothstep(np.array([nose_yaw], dtype=np.float32), 0.035, 0.075)[0])

    euler_3d = extract_head_euler_degrees(pose_matrix)
    if euler_3d is not None:
        yaw_deg, _pitch_deg, _roll_deg = euler_3d
        abs_yaw = abs(yaw_deg)
        if abs_yaw > 12.0:
            far_atten = float(1.0 - smoothstep(np.array([abs_yaw], dtype=np.float32), 14.0, 34.0)[0])
            if w_left <= w_right:
                left_safety *= far_atten
            else:
                right_safety *= far_atten

    return (
        float(np.clip(left_safety, 0.0, 1.0)),
        float(np.clip(right_safety, 0.0, 1.0)),
        ratio_l,
        ratio_r,
    )


def _build_facial_feature_shield(
    height: int,
    width: int,
    shifted_landmarks: Landmarks,
    oval: NDArray[np.float32],
    eye_infos: list[tuple[float, float, float, float, NDArray[np.float32]]],
    right_axis: NDArray[np.float32],
    down_axis: NDArray[np.float32],
    face_w_axis: float,
    face_h_axis: float,
) -> NDArray[np.float32]:
    """Build a [0, 1] hard-core facial feature shield covering eyes + lashes, brows, and nose.

    Multiplying face-contour displacement fields by (1.0 - shield) mathematically guarantees
    zero pixel distortion across eye orbits, false eyelashes, brow arches, and nose bridge/alae
    while smoothly feathering out to 0.0 before reaching the cheeks and jawline.
    """
    hard_core = np.zeros((height, width), dtype=np.uint8)
    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False, dtype=np.float32)

    # 1. Eye orbits + expanded eyelash safety zone (extra lateral reach toward outer corner)
    eye_hulls: list[tuple[float, NDArray[np.float32]]] = []
    for idx, (ecx, ecy, _, _, eye_pts) in enumerate(eye_infos):
        ew = max(4.0, float(np.ptp(eye_pts @ right_axis)))
        eh = max(2.0, float(np.ptp(eye_pts @ down_axis)))
        hull = cv2.convexHull(np.rint(eye_pts).astype(np.int32))
        cv2.fillConvexPoly(hard_core, hull, 255)

        # Asymmetric expansion: wider toward outer lash wing & higher over upper lid/lashes.
        outer_sign = -1.0 if (len(eye_infos) >= 2 and idx == 0) else 1.0
        shift_u = outer_sign * ew * 0.14
        shift_v = -eh * 0.12
        rx = ew * 0.88
        ry = max(eh * 1.15, ew * 0.44)
        cx_vec = np.array([ecx, ecy], dtype=np.float32) + right_axis * shift_u + down_axis * shift_v
        ring = (
            cx_vec[None, :]
            + np.cos(angles)[:, None] * rx * right_axis[None, :]
            + np.sin(angles)[:, None] * ry * down_axis[None, :]
        )
        cv2.fillPoly(hard_core, [np.rint(ring).astype(np.int32)], 255)
        eye_hulls.append((ecx, ring))

    # 2. Eyebrow arches + brow-to-outer-eye bridge so outer temples/brow tails never cave in
    brow_pad = max(2, int(round(face_w_axis * 0.030)))
    brow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (brow_pad * 2 + 1, brow_pad * 2 + 1))
    brow_mask = np.zeros((height, width), dtype=np.uint8)
    for brow_indices in (RIGHT_BROW_POINTS, LEFT_BROW_POINTS):
        if len(shifted_landmarks) <= max(brow_indices):
            continue
        brow_pts = shifted_landmarks[brow_indices]
        bw = float(np.ptp(brow_pts @ right_axis))
        if bw < 4.0:
            continue
        bhull = cv2.convexHull(np.rint(brow_pts).astype(np.int32))
        cv2.fillConvexPoly(brow_mask, bhull, 255)
        # Bridge the brow arch down to its matching eye orbit to seal the upper-orbital socket.
        if eye_hulls:
            bcx = float(np.mean(brow_pts[:, 0]))
            _, nearest_ring = min(eye_hulls, key=lambda item: abs(item[0] - bcx))
            combined_pts = np.vstack([brow_pts, nearest_ring]).astype(np.float32)
            bridge_hull = cv2.convexHull(np.rint(combined_pts).astype(np.int32))
            cv2.fillConvexPoly(hard_core, bridge_hull, 255)
    if np.any(brow_mask):
        hard_core = cv2.max(hard_core, cv2.dilate(brow_mask, brow_kernel))

    # 3. Nose bridge, tip, and alar rim (when real 3D nose landmarks are present)
    if _has_valid_nose_landmarks(shifted_landmarks, oval, face_h_axis):
        nose_mask = np.zeros((height, width), dtype=np.uint8)
        nose_pts = shifted_landmarks[list(NOSE_SHIELD_POINTS)]
        nhull = cv2.convexHull(np.rint(nose_pts).astype(np.int32))
        cv2.fillConvexPoly(nose_mask, nhull, 255)
        bridge_pts = np.rint(shifted_landmarks[list(NOSE_BRIDGE_POINTS)]).astype(np.int32)
        cv2.polylines(
            nose_mask,
            [bridge_pts],
            False,
            255,
            max(3, int(round(face_w_axis * 0.055))),
            cv2.LINE_AA,
        )
        nose_pad = max(2, int(round(face_w_axis * 0.026)))
        nose_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (nose_pad * 2 + 1, nose_pad * 2 + 1))
        hard_core = cv2.max(hard_core, cv2.dilate(nose_mask, nose_kernel))

    if not np.any(hard_core):
        return np.zeros((height, width), dtype=np.float32)

    dist = cv2.distanceTransform((hard_core == 0).astype(np.uint8), cv2.DIST_L2, 5)
    feather_px = max(6.0, face_w_axis * 0.055)
    return (1.0 - smoothstep(dist, 0.0, feather_px)).astype(np.float32)


def _compute_smooth_contour_push_1d(
    w_orig: NDArray[np.float32],
    v_samples: NDArray[np.float32],
    face_width: float,
    strength: float,
    side_safety: float,
    v_start: float = 0.40,
) -> NDArray[np.float32]:
    """Fit a low-curvature golden oval/V-line envelope and compute smooth inward push per v.

    Action is strictly bounded below the outer eye corner horizontal line (v_start) down to
    the chin side so temples, forehead corners, and brow arches are never pulled inward.
    """
    if strength <= 0.0 or side_safety <= 0.01:
        return np.zeros_like(w_orig)

    v_lo = float(np.clip(v_start, 0.38, 0.54))
    v_ramp_hi = min(0.66, v_lo + 0.11)

    # Upper temple anchor (v in [0.26, 0.36]) preserves natural forehead & temple proportion.
    temple_band = (v_samples >= 0.26) & (v_samples <= 0.36)
    mid_band = (v_samples >= max(0.34, v_lo - 0.04)) & (v_samples <= 0.72)
    w_temple = float(np.percentile(w_orig[temple_band], 70)) if np.any(temple_band) else float(np.max(w_orig))
    w_mid_max = float(np.max(w_orig[mid_band])) if np.any(mid_band) else w_temple
    w_anchor = max(8.0, min(w_temple * 1.01, w_mid_max * 0.965))

    # Golden low-curvature oval/V-line envelope from temple (v=0.28) to chin tip (v=1.0).
    s = np.clip((v_samples - 0.28) / 0.72, 0.0, 1.0)
    w_ideal = w_anchor * np.power(np.maximum(0.0, 1.0 - np.power(s, 2.18)), 0.56)

    # 1) Flatten localized outward bulges (zygomatic arch protrusions & square jaw corners).
    bulge_excess = np.maximum(0.0, w_orig - w_ideal)

    # 2) Progressive graceful taper along zygoma -> cheek -> jaw -> chin side (natural oval, never pointy).
    zygoma_bump = smoothstep(v_samples, v_lo, v_ramp_hi) * (1.0 - smoothstep(v_samples, 0.60, 0.74))
    jaw_chin_bump = smoothstep(v_samples, max(0.54, v_lo + 0.12), 0.76) * (1.0 - smoothstep(v_samples, 0.90, 0.99))
    taper_push = w_orig * (0.042 * zygoma_bump + 0.064 * jaw_chin_bump)

    # Blend bulge-flattening with progressive oval taper so both uneven contours and broad jaws refine smoothly.
    raw_push = np.maximum(bulge_excess * 0.72, taper_push) + bulge_excess * 0.14
    v_env = smoothstep(v_samples, v_lo, v_ramp_hi) * (1.0 - smoothstep(v_samples, 0.91, 0.995))
    scaled = raw_push * v_env * float(np.clip(strength, 0.0, 1.0)) * side_safety
    max_push = face_width * 0.052 * float(np.clip(strength, 0.0, 1.0)) * side_safety
    clamped = np.minimum(scaled, max_push)
    smoothed = _gaussian_smooth_1d(clamped.astype(np.float32), 3.0)
    # Re-apply strict upper vertical cutoff after 1D smoothing so zero push leaks above v_lo.
    strict_gate = smoothstep(v_samples, v_lo - 0.015, v_lo + 0.035)
    return (smoothed * strict_gate).astype(np.float32)


def _scale_region(
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    affected: NDArray[np.float32],
    *,
    center: tuple[float, float],
    radii: tuple[float, float],
    scale_x: float,
    scale_y: float = 1.0,
) -> NDArray[np.float32]:
    """Blend a compact local inverse scale into the shared remap coordinates."""
    height, width = map_x.shape
    x = np.arange(width, dtype=np.float32)[None, :]
    y = np.arange(height, dtype=np.float32)[:, None]
    dx = x - center[0]
    dy = y - center[1]
    radius = (dx / max(2.0, radii[0])) ** 2 + (dy / max(2.0, radii[1])) ** 2
    weight = np.clip(1.0 - radius, 0.0, 1.0) ** 2
    map_x += dx * (1.0 / (1.0 + (np.clip(scale_x, 0.75, 1.30) - 1.0) * weight) - 1.0)
    map_y += dy * (1.0 / (1.0 + (np.clip(scale_y, 0.75, 1.30) - 1.0) * weight) - 1.0)
    return np.maximum(affected, weight)


def _translate_region_flat_top(
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    affected: NDArray[np.float32],
    *,
    center: tuple[float, float],
    inner_radii: tuple[float, float],
    outer_radii: tuple[float, float],
    shift_x: float,
    shift_y: float = 0.0,
) -> NDArray[np.float32]:
    """Rigid flat-top local translation inside inner_radii with smooth decay to outer_radii.

    Preserves circular pupil geometry completely when shifting eye distance.
    """
    height, width = map_x.shape
    x = np.arange(width, dtype=np.float32)[None, :]
    y = np.arange(height, dtype=np.float32)[:, None]
    dx = x - center[0]
    dy = y - center[1]
    r_inner = np.sqrt((dx / max(2.0, inner_radii[0])) ** 2 + (dy / max(2.0, inner_radii[1])) ** 2)
    r_outer = np.sqrt((dx / max(3.0, outer_radii[0])) ** 2 + (dy / max(3.0, outer_radii[1])) ** 2)
    # Weight is 1.0 inside r_inner <= 1.0 and smoothly decays to 0.0 at r_outer >= 1.0
    t = np.where(
        r_inner <= 1.0,
        0.0,
        np.clip((r_inner - 1.0) / np.maximum(1e-4, r_inner - r_outer + 1e-4), 0.0, 1.0),
    )
    # Use clean radial interpolation based on outer normalized distance with flat plateau
    ratio_inner = min(0.75, max(0.15, inner_radii[0] / max(outer_radii[0], 1e-4)))
    weight = 1.0 - smoothstep(r_outer, ratio_inner, 1.0)
    _ = t
    # Inverse warp: moving target feature by (+shift_x, +shift_y) samples from (-shift_x, -shift_y)
    map_x -= shift_x * weight
    map_y -= shift_y * weight
    return np.maximum(affected, weight)


def accumulate_face_reshape_displacement(
    dx: NDArray[np.float32],
    dy: NDArray[np.float32],
    affected: NDArray[np.float32],
    landmarks: Landmarks,
    strengths: RetouchStrengths,
    *,
    offset: tuple[int, int] = (0, 0),
    rigid_protect_mask: NDArray[np.float32] | None = None,
    pose_matrix: NDArray[np.float32] | None = None,
) -> None:
    """Accumulate bounded local face geometry relative inverse displacements (dx, dy) in-place."""
    if not strengths.allow_face_reshape or face_geometry_strength(strengths) <= 0:
        return

    height, width = dx.shape
    ox, oy = offset
    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    local_affected = np.zeros((height, width), dtype=np.float32)
    shifted_landmarks = landmarks - np.array([ox, oy], dtype=np.float32)
    oval = shifted_landmarks[list(FACE_OVAL)]
    face_left, face_top = np.min(oval, axis=0)
    face_right, face_bottom = np.max(oval, axis=0)
    face_width = max(8.0, float(face_right - face_left))
    face_height = max(8.0, float(face_bottom - face_top))
    center_x = float((face_left + face_right) / 2.0)
    center_y = float((face_top + face_bottom) / 2.0)

    x_grid = np.arange(width, dtype=np.float32)[None, :]
    y_grid = np.arange(height, dtype=np.float32)[:, None]

    eye_infos: list[tuple[float, float, float, float, NDArray[np.float32]]] = []
    for connections in EYE_REGIONS:
        indices = sorted({point for edge in connections for point in edge})
        points = shifted_landmarks[indices]
        left, top = np.min(points, axis=0)
        right, bottom = np.max(points, axis=0)
        eye_width = float(right - left)
        eye_height = float(bottom - top)
        if eye_width >= 4 and eye_height >= 2:
            eye_infos.append(
                (float((left + right) / 2.0), float((top + bottom) / 2.0), eye_width, eye_height, points)
            )
    eye_infos.sort(key=lambda item: item[0])
    eye_centers = [(c[0], c[1], c[2], c[3]) for c in eye_infos]
    eye_y = (
        float(np.mean([c[1] for c in eye_centers]))
        if eye_centers
        else face_top + face_height * 0.36
    )
    lip_points = shifted_landmarks[LIP_POINTS]
    chin_y = float(shifted_landmarks[152, 1])

    # Build roll-aligned face local coordinate system (right_axis, down_axis, mid_origin) up front
    # so yaw attenuation, facial feature shield, smile lift, and contour sculpting all share one frame.
    if len(eye_centers) >= 2:
        eye_vec = np.array(
            [eye_centers[-1][0] - eye_centers[0][0], eye_centers[-1][1] - eye_centers[0][1]],
            dtype=np.float32,
        )
        eye_span_vec = float(np.linalg.norm(eye_vec))
        if eye_span_vec >= 4.0:
            right_axis = (eye_vec / eye_span_vec).astype(np.float32)
            down_axis = np.array([-right_axis[1], right_axis[0]], dtype=np.float32)
            if down_axis[1] < 0.0:
                down_axis = -down_axis
        else:
            right_axis = np.array([1.0, 0.0], dtype=np.float32)
            down_axis = np.array([0.0, 1.0], dtype=np.float32)
        eye_mid_pt = np.array(
            [(eye_centers[0][0] + eye_centers[-1][0]) * 0.5, (eye_centers[0][1] + eye_centers[-1][1]) * 0.5],
            dtype=np.float32,
        )
    else:
        right_axis = np.array([1.0, 0.0], dtype=np.float32)
        down_axis = np.array([0.0, 1.0], dtype=np.float32)
        eye_mid_pt = np.array([center_x, eye_y], dtype=np.float32)

    lip_mid_pt = np.mean(lip_points, axis=0).astype(np.float32)
    mid_origin = (eye_mid_pt * 0.55 + lip_mid_pt * 0.45).astype(np.float32)
    oval_down = oval @ down_axis
    v_min_proj = float(np.min(oval_down))
    v_max_proj = float(np.max(oval_down))
    face_h_axis = max(8.0, v_max_proj - v_min_proj)
    oval_right = oval @ right_axis
    face_w_axis = max(8.0, float(np.max(oval_right) - np.min(oval_right)))
    top_ref = oval[int(np.argmin(oval_down))].astype(np.float32)

    left_safety, right_safety, left_yaw_ratio, right_yaw_ratio = _compute_yaw_side_profile(
        shifted_landmarks,
        oval,
        eye_infos,
        mid_origin,
        eye_mid_pt,
        top_ref,
        right_axis,
        down_axis,
        face_w_axis,
        face_h_axis,
        pose_matrix=pose_matrix,
    )

    needs_contour_shield = (
        strengths.face_scale != 0
        or strengths.smooth_face_contour > 0
        or strengths.cheekbone_slim > 0
        or strengths.jaw_slim > 0
        or strengths.chin_length != 0
    )
    contour_allow = (
        1.0
        - _build_facial_feature_shield(
            height,
            width,
            shifted_landmarks,
            oval,
            eye_infos,
            right_axis,
            down_axis,
            face_w_axis,
            face_h_axis,
        )
        if needs_contour_shield
        else np.ones((height, width), dtype=np.float32)
    )

    # 1. Overall face scale (positive => subtly smaller face without background distortion)
    if strengths.face_scale != 0:
        scale_val = 1.0 - 0.085 * float(np.clip(strengths.face_scale, -1.0, 1.0))
        r_x = (x_grid - center_x) / (face_width * 0.72)
        r_y = (y_grid - center_y) / (face_height * 0.68)
        r = np.sqrt(r_x * r_x + r_y * r_y)
        weight = (1.0 - smoothstep(r, 0.45, 1.0)) ** 1.5
        u_scale = (x_grid - mid_origin[0]) * right_axis[0] + (y_grid - mid_origin[1]) * right_axis[1]
        side_scale_gate = np.ones((height, width), dtype=np.float32)
        if left_safety < 0.99:
            side_scale_gate *= left_safety + (1.0 - left_safety) * smoothstep(
                u_scale, -face_w_axis * 0.02, face_w_axis * 0.08
            )
        if right_safety < 0.99:
            side_scale_gate *= right_safety + (1.0 - right_safety) * (
                1.0 - smoothstep(u_scale, -face_w_axis * 0.08, face_w_axis * 0.02)
            )
        scale_allow = contour_allow * side_scale_gate
        inv_factor = (1.0 / (1.0 + (scale_val - 1.0) * weight) - 1.0) * scale_allow
        map_x += (x_grid - center_x) * inv_factor
        map_y += (y_grid - center_y) * inv_factor
        local_affected = np.maximum(local_affected, weight * scale_allow)

    # 2. Eye size (naturally vertical-biased aperture enlargement keeping compact radii away from rims)
    if strengths.eye_size != 0:
        for ecx, ecy, eye_width, eye_height in eye_centers:
            local_affected = _scale_region(
                map_x,
                map_y,
                local_affected,
                center=(ecx, ecy),
                radii=(eye_width * 1.08, max(eye_height * 1.52, eye_width * 0.54)),
                scale_x=1.0 + 0.13 * strengths.eye_size,
                scale_y=1.0 + 0.22 * strengths.eye_size,
            )

    # 3. Eye distance (rigid flat-top horizontal shift keeps pupils perfectly circular)
    if strengths.eye_distance != 0 and len(eye_centers) >= 2:
        left_eye = eye_centers[0]
        right_eye = eye_centers[-1]
        inter_ocular = max(face_width * 0.25, right_eye[0] - left_eye[0])
        shift_px = float(np.clip(strengths.eye_distance, -1.0, 1.0)) * inter_ocular * 0.095
        for idx, (ecx, ecy, ew, eh) in enumerate((left_eye, right_eye)):
            direction = -1.0 if idx == 0 else 1.0
            local_affected = _translate_region_flat_top(
                map_x,
                map_y,
                local_affected,
                center=(ecx, ecy),
                inner_radii=(ew * 0.78, max(eh * 1.15, ew * 0.48)),
                outer_radii=(ew * 1.45, max(eh * 2.1, ew * 0.92)),
                shift_x=direction * shift_px,
            )

    # 3b. Eye & eyebrow symmetry calibration (yaw-compensated aperture & roll-aligned brow leveling)
    if strengths.eye_symmetry > 0 or strengths.brow_symmetry > 0:
        local_affected = apply_eye_and_brow_symmetry_warp(
            map_x,
            map_y,
            local_affected,
            shifted_landmarks=shifted_landmarks,
            eye_infos=eye_infos,
            left_brow_points=LEFT_BROW_POINTS,
            right_brow_points=RIGHT_BROW_POINTS,
            right_axis=right_axis,
            down_axis=down_axis,
            face_h_axis=face_h_axis,
            left_yaw_ratio=left_yaw_ratio,
            right_yaw_ratio=right_yaw_ratio,
            strengths=strengths,
            scale_region_fn=_scale_region,
            translate_flat_top_fn=_translate_region_flat_top,
        )

    # 4. Nose width
    if strengths.nose_width != 0:
        nose_center_x = float((shifted_landmarks[98, 0] + shifted_landmarks[327, 0]) / 2.0)
        nose_center_y = float((shifted_landmarks[1, 1] + shifted_landmarks[2, 1]) / 2.0)
        nose_width = max(face_width * 0.12, float(abs(shifted_landmarks[327, 0] - shifted_landmarks[98, 0])))
        local_affected = _scale_region(
            map_x,
            map_y,
            local_affected,
            center=(nose_center_x, nose_center_y),
            radii=(nose_width * 1.4, face_height * 0.18),
            scale_x=1.0 + 0.16 * strengths.nose_width,
        )

    # 5. Mouth width
    if strengths.mouth_width != 0:
        left, top = np.min(lip_points, axis=0)
        right, bottom = np.max(lip_points, axis=0)
        mouth_width = float(right - left)
        mouth_height = float(bottom - top)
        if mouth_width >= 4 and mouth_height >= 2:
            local_affected = _scale_region(
                map_x,
                map_y,
                local_affected,
                center=(float((left + right) / 2.0), float((top + bottom) / 2.0)),
                radii=(mouth_width * 1.35, max(mouth_height * 1.8, face_height * 0.08)),
                scale_x=1.0 + 0.18 * strengths.mouth_width,
            )

    # 6. Smile lift (roll-aligned subtle natural corner lift with 3/4-profile perspective scaling)
    if strengths.smile_lift > 0:
        left_corner = shifted_landmarks[61]
        right_corner = shifted_landmarks[291]
        if float(np.dot(right_corner - left_corner, right_axis)) < 0.0:
            left_corner, right_corner = right_corner, left_corner
        mouth_span = max(8.0, float(np.linalg.norm(right_corner - left_corner)))
        lift_px = float(np.clip(strengths.smile_lift, 0.0, 1.0)) * min(face_height * 0.036, mouth_span * 0.135)
        out_px = lift_px * 0.26
        radius_x = mouth_span * 0.30
        radius_y = max(mouth_span * 0.23, face_height * 0.052)
        # Scale far-side mouth corner lift/outward pull by perspective visibility so 3/4 profiles stay natural.
        smile_vis = (
            float(smoothstep(np.array([left_yaw_ratio], dtype=np.float32), 0.30, 0.82)[0]),
            float(smoothstep(np.array([right_yaw_ratio], dtype=np.float32), 0.30, 0.82)[0]),
        )
        for idx, corner in enumerate((left_corner, right_corner)):
            vis = smile_vis[idx]
            if vis <= 0.01:
                continue
            cx, cy = float(corner[0]), float(corner[1])
            rx_local = (x_grid - cx) * right_axis[0] + (y_grid - cy) * right_axis[1]
            ry_local = (x_grid - cx) * down_axis[0] + (y_grid - cy) * down_axis[1]
            dx_c = rx_local / max(3.0, radius_x)
            dy_c = ry_local / max(3.0, radius_y)
            r2 = dx_c * dx_c + dy_c * dy_c
            w = (np.clip(1.0 - r2, 0.0, 1.0) ** 2) * vis
            # Moving corner upward along -down_axis => inverse warp samples along +down_axis
            out_dir = -1.0 if idx == 0 else 1.0
            corner_out = out_px * (vis ** 0.5)
            map_x += w * (lift_px * down_axis[0] - out_dir * corner_out * right_axis[0])
            map_y += w * (lift_px * down_axis[1] - out_dir * corner_out * right_axis[1])
            local_affected = np.maximum(local_affected, w)

    # 7. Unified roll-aligned contour sculpting: smooth_face_contour + cheekbone_slim + jaw_slim
    if (
        strengths.smooth_face_contour > 0
        or strengths.cheekbone_slim > 0
        or strengths.jaw_slim > 0
    ):
        u_grid = (x_grid - mid_origin[0]) * right_axis[0] + (y_grid - mid_origin[1]) * right_axis[1]
        v_grid = (
            (x_grid - top_ref[0]) * down_axis[0] + (y_grid - top_ref[1]) * down_axis[1]
        ) / face_h_axis

        v_samples = np.linspace(0.0, 1.0, 65, dtype=np.float32)
        left_w_1d, right_w_1d = _extract_side_contour_profiles(
            oval,
            mid_origin,
            top_ref,
            right_axis,
            down_axis,
            face_h_axis,
            face_w_axis * 0.5,
            v_samples,
        )

        # Restrict vertical contour sculpting strictly below the outer eye corner horizontal line.
        eye_v = float(np.dot(eye_mid_pt - top_ref, down_axis)) / face_h_axis
        if len(eye_infos) >= 2:
            l_outer_pt = eye_infos[0][4][int(np.argmin(eye_infos[0][4] @ right_axis))]
            r_outer_pt = eye_infos[-1][4][int(np.argmax(eye_infos[-1][4] @ right_axis))]
            v_outer_l = float(np.dot(l_outer_pt - top_ref, down_axis)) / face_h_axis
            v_outer_r = float(np.dot(r_outer_pt - top_ref, down_axis)) / face_h_axis
            v_eye_outer = max(eye_v, v_outer_l, v_outer_r)
        else:
            v_eye_outer = eye_v
        v_contour_start = float(np.clip(max(0.39, v_eye_outer + 0.015), 0.39, 0.52))

        smooth_l_1d = np.zeros_like(v_samples)
        smooth_r_1d = np.zeros_like(v_samples)
        cheek_l_1d = np.zeros_like(v_samples)
        cheek_r_1d = np.zeros_like(v_samples)
        jaw_l_1d = np.zeros_like(v_samples)
        jaw_r_1d = np.zeros_like(v_samples)

        # 7a. Smooth face contour (golden oval/V-line curve smoothing: strictly below outer eye line)
        if strengths.smooth_face_contour > 0:
            smooth_l_1d = _compute_smooth_contour_push_1d(
                left_w_1d, v_samples, face_w_axis, strengths.smooth_face_contour, left_safety, v_start=v_contour_start,
            )
            smooth_r_1d = _compute_smooth_contour_push_1d(
                right_w_1d, v_samples, face_w_axis, strengths.smooth_face_contour, right_safety, v_start=v_contour_start,
            )

        yaw_boost_l, yaw_boost_r = compute_3d_yaw_near_far_boost(
            left_safety, right_safety, left_yaw_ratio, right_yaw_ratio,
        )

        # 7b. Cheekbone slim (softly tapers zygomatic arches below eye corners along actual contour edge)
        if strengths.cheekbone_slim > 0:
            s_cheek = float(np.clip(strengths.cheekbone_slim, 0.0, 1.0))
            lip_v = float(np.dot(lip_mid_pt - top_ref, down_axis)) / face_h_axis
            c_top = max(v_contour_start, eye_v + 0.06)
            c_mid = max(c_top + 0.04, eye_v + (lip_v - eye_v) * 0.50)
            c_bot = min(0.84, lip_v + 0.08)
            v_cheek = smoothstep(v_samples, c_top, c_mid) * (
                1.0 - smoothstep(v_samples, max(c_mid + 0.03, c_bot - 0.08), c_bot)
            )
            cheek_l_1d = left_w_1d * (0.095 * s_cheek * left_safety * yaw_boost_l) * v_cheek
            cheek_r_1d = right_w_1d * (0.095 * s_cheek * right_safety * yaw_boost_r) * v_cheek

        # 7c. Jaw slim (tapers lower cheek, jaw angle & chin sides cleanly without touching forehead or far profile)
        if strengths.jaw_slim > 0:
            s_jaw = float(np.clip(strengths.jaw_slim, 0.0, 1.0))
            lip_v = float(np.dot(lip_mid_pt - top_ref, down_axis)) / face_h_axis
            j_start = max(v_contour_start, eye_v + (lip_v - eye_v) * 0.28)
            j_mid = min(0.84, eye_v + (lip_v - eye_v) * 0.90)
            v_jaw = smoothstep(v_samples, j_start, max(j_start + 0.04, j_mid)) * (
                1.0 - smoothstep(v_samples, max(j_mid + 0.04, 0.91), 0.995)
            )
            jaw_l_1d = left_w_1d * (0.125 * s_jaw * left_safety * yaw_boost_l) * v_jaw
            jaw_r_1d = right_w_1d * (0.125 * s_jaw * right_safety * yaw_boost_r) * v_jaw

        # Soft-blend contour controls (dominant max + gentle synergy) and cap total push so
        # combining sliders produces a graceful oval without over-pinching or hair-wave folds.
        def _combine_push(a: NDArray[np.float32], b: NDArray[np.float32], c: NDArray[np.float32]) -> NDArray[np.float32]:
            peak = np.maximum(np.maximum(a, b), c)
            rest = (a + b + c) - peak
            return peak + rest * 0.28

        max_total_push = face_w_axis * 0.062
        push_l_1d = np.minimum(_gaussian_smooth_1d(_combine_push(smooth_l_1d, cheek_l_1d, jaw_l_1d), 3.0), max_total_push)
        push_r_1d = np.minimum(_gaussian_smooth_1d(_combine_push(smooth_r_1d, cheek_r_1d, jaw_r_1d), 3.0), max_total_push)
        # Preserve strict zero push when a turned far side has safety == 0.
        if left_safety <= 0.01:
            push_l_1d.fill(0.0)
        if right_safety <= 0.01:
            push_r_1d.fill(0.0)

        v_clipped = np.clip(v_grid, 0.0, 1.0)
        is_left = u_grid < 0.0
        w_side = np.where(
            is_left,
            np.interp(v_clipped, v_samples, left_w_1d),
            np.interp(v_clipped, v_samples, right_w_1d),
        ).astype(np.float32)
        push_px = np.where(
            is_left,
            np.interp(v_clipped, v_samples, push_l_1d),
            np.interp(v_clipped, v_samples, push_r_1d),
        ).astype(np.float32)

        # Keep vertical validity strictly below the outer eye corner horizontal line down to chin side.
        v_valid = smoothstep(v_grid, v_contour_start - 0.01, v_contour_start + 0.06) * (
            1.0 - smoothstep(v_grid, 0.96, 1.03)
        )
        # Wide absolute outer decay span (based on face_w_axis) guarantees Jacobian > 0.65 everywhere,
        # eliminating hair-strand ripples while strictly decaying to 0 before background railings.
        abs_u = np.abs(u_grid)
        r_u = abs_u / np.maximum(8.0, w_side)
        inner_ramp = smoothstep(r_u, 0.54, 0.94)
        outer_span = np.maximum(w_side * 0.44, face_w_axis * 0.25)
        outer_decay = 1.0 - smoothstep(abs_u - w_side, face_w_axis * 0.015, outer_span)
        radial_w = inner_ramp * outer_decay * v_valid

        disp = push_px * radial_w
        # Smooth the 2D displacement field lightly on a 1/4-scale grid (fast & silky, zero hair kinks).
        disp_sigma = max(1.8, face_w_axis * 0.014)
        sign_u = np.where(is_left, -1.0, 1.0).astype(np.float32)
        raw_dx = (disp * sign_u * right_axis[0]).astype(np.float32)
        raw_dy = (disp * sign_u * right_axis[1]).astype(np.float32)
        if min(height, width) >= 128 and disp_sigma >= 2.0:
            ds_w, ds_h = max(16, width // 4), max(16, height // 4)
            ds_sig = max(0.8, disp_sigma * 0.25)
            dx_small = cv2.GaussianBlur(
                cv2.resize(raw_dx, (ds_w, ds_h), interpolation=cv2.INTER_AREA),
                (0, 0),
                ds_sig,
            )
            dy_small = cv2.GaussianBlur(
                cv2.resize(raw_dy, (ds_w, ds_h), interpolation=cv2.INTER_AREA),
                (0, 0),
                ds_sig,
            )
            disp_x = cv2.resize(dx_small, (width, height), interpolation=cv2.INTER_LINEAR)
            disp_y = cv2.resize(dy_small, (width, height), interpolation=cv2.INTER_LINEAR)
        else:
            disp_x = cv2.GaussianBlur(raw_dx, (0, 0), disp_sigma)
            disp_y = cv2.GaussianBlur(raw_dy, (0, 0), disp_sigma)
        # Keep strict zero displacement above outer eye corner line, on shielded far-side half,
        # outside outer falloff envelope, and across the hard facial feature shield.
        far_side_gate = np.ones((height, width), dtype=np.float32)
        if left_safety <= 0.01:
            far_side_gate *= smoothstep(u_grid, -face_w_axis * 0.01, face_w_axis * 0.05)
        if right_safety <= 0.01:
            far_side_gate *= 1.0 - smoothstep(u_grid, -face_w_axis * 0.05, face_w_axis * 0.01)
        envelope = (
            smoothstep(v_grid, v_contour_start - 0.02, v_contour_start + 0.04)
            * (1.0 - smoothstep(abs_u - w_side, outer_span * 0.85, outer_span * 1.15))
            * far_side_gate
            * contour_allow
        )
        disp_x *= envelope
        disp_y *= envelope
        # Inverse warp: moving contour edge inward toward midline samples further outward along sign_u * right_axis.
        map_x += disp_x
        map_y += disp_y
        disp_mag = np.hypot(disp_x, disp_y)
        local_affected = np.maximum(local_affected, np.clip(disp_mag / 0.25, 0.0, 1.0))

    # 9. Chin length (-1 shorter chin, +1 longer chin; strictly below lower lip)
    if strengths.chin_length != 0:
        lower_lip_y = float(shifted_landmarks[17, 1])
        chin_x = float(shifted_landmarks[152, 0])
        chin_span = max(face_height * 0.10, chin_y - lower_lip_y)
        r_x = np.abs(x_grid - chin_x) / (face_width * 0.44)
        horiz = 1.0 - smoothstep(r_x, 0.30, 1.05)
        v_top = smoothstep(y_grid, lower_lip_y + chin_span * 0.12, lower_lip_y + chin_span * 0.72)
        v_bot = 1.0 - smoothstep(y_grid, chin_y + chin_span * 0.18, chin_y + chin_span * 0.75)
        weight = horiz * v_top * v_bot * contour_allow
        shift_y = float(np.clip(strengths.chin_length, -1.0, 1.0)) * face_height * 0.095
        # Lengthening chin (+shift_y) moves chin downward => inverse warp samples upward (-shift_y)
        map_y -= weight * shift_y
        local_affected = np.maximum(local_affected, weight)

    # 10. Hairline height (-1 lower hairline to reduce high forehead, +1 raise hairline)
    if strengths.hairline_height != 0:
        top_x = float(shifted_landmarks[10, 0])
        top_y = float(shifted_landmarks[10, 1])
        brow_y = float(min(shifted_landmarks[105, 1], shifted_landmarks[334, 1]))
        forehead_h = max(face_height * 0.14, brow_y - top_y)
        r_x = np.abs(x_grid - top_x) / (face_width * 0.62)
        horiz = 1.0 - smoothstep(r_x, 0.35, 1.12)
        band_top = top_y - forehead_h * 0.85
        band_mid = top_y - forehead_h * 0.05
        band_bot = brow_y - forehead_h * 0.22
        v_up = smoothstep(y_grid, band_top, max(band_top + 2.0, band_mid))
        v_down = 1.0 - smoothstep(y_grid, max(band_mid + 2.0, top_y + forehead_h * 0.20), max(top_y + forehead_h * 0.25, band_bot))
        weight = horiz * v_up * v_down
        # Negative hairline_height lowers hairline (shifts hair down => samples from above, -dy).
        # Positive hairline_height raises hairline (shifts hair up => samples from below, +dy).
        shift_y = float(np.clip(strengths.hairline_height, -1.0, 1.0)) * forehead_h * 0.36
        map_y += weight * shift_y
        local_affected = np.maximum(local_affected, weight)

    # 11. Subtle submental double-chin contour tuck (upward lift strictly beneath chin line).
    if strengths.double_chin_removal > 0:
        chin_x = float(shifted_landmarks[152, 0])
        chin_y = float(shifted_landmarks[152, 1])
        sub_h = max(8.0, face_height * 0.18)
        r_x = np.abs(x_grid - chin_x) / (face_width * 0.42)
        horiz = 1.0 - smoothstep(r_x, 0.25, 1.0)
        v_top = smoothstep(y_grid, chin_y - sub_h * 0.08, chin_y + sub_h * 0.30)
        v_bot = 1.0 - smoothstep(y_grid, chin_y + sub_h * 0.45, chin_y + sub_h * 1.25)
        weight = horiz * v_top * v_bot * contour_allow
        tuck_y = float(np.clip(strengths.double_chin_removal, 0.0, 1.0)) * face_height * 0.036
        # Lifting submental bulge upward => inverse warp samples from lower neck (+tuck_y).
        map_y += weight * tuck_y
        local_affected = np.maximum(local_affected, weight)

    # 12. Crown hair volume lift (strictly above forehead top landmark 10, locking brows & forehead).
    if strengths.hair_volume > 0:
        top_x = float(shifted_landmarks[10, 0])
        top_y = float(shifted_landmarks[10, 1])
        r_x = np.abs(x_grid - top_x) / (face_width * 0.72)
        horiz = 1.0 - smoothstep(r_x, 0.22, 1.05)
        v_top = smoothstep(y_grid, top_y - face_height * 0.78, top_y - face_height * 0.34)
        v_bot = 1.0 - smoothstep(y_grid, top_y - face_height * 0.14, top_y + face_height * 0.03)
        weight = horiz * v_top * v_bot
        lift_y = float(np.clip(strengths.hair_volume, 0.0, 1.0)) * face_height * 0.085
        # Lifting crown hair upward => inverse warp samples from lower crown (+lift_y).
        map_y += weight * lift_y
        local_affected = np.maximum(local_affected, weight)

    # 13. Mild head-tilt roll straightening around neck-base pivot
    if strengths.head_tilt_correct > 0:
        local_affected = apply_head_tilt_warp(
            map_x,
            map_y,
            local_affected,
            eye_centers=eye_centers,
            center_x=center_x,
            center_y=center_y,
            chin_x=float(shifted_landmarks[152, 0]),
            chin_y=chin_y,
            face_width=face_width,
            face_height=face_height,
            strength=strengths.head_tilt_correct,
        )

    base_x, base_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    rel_dx = map_x - base_x
    rel_dy = map_y - base_y
    if rigid_protect_mask is not None and rigid_protect_mask.shape == (height, width):
        rigid_allow = np.clip(1.0 - rigid_protect_mask, 0.0, 1.0)
        rel_dx *= rigid_allow
        rel_dy *= rigid_allow
        local_affected *= rigid_allow
    dx += rel_dx
    dy += rel_dy
    np.maximum(affected, local_affected, out=affected)


def apply_face_reshape(
    image: RGBImage,
    landmarks: Landmarks,
    strengths: RetouchStrengths,
) -> RGBImage:
    """Apply explicit local geometry without generative synthesis or global warping."""
    if not strengths.allow_face_reshape or face_geometry_strength(strengths) <= 0:
        return image.copy()

    height, width = image.shape[:2]
    dx = np.zeros((height, width), dtype=np.float32)
    dy = np.zeros((height, width), dtype=np.float32)
    affected = np.zeros((height, width), dtype=np.float32)
    accumulate_face_reshape_displacement(dx, dy, affected, landmarks, strengths)
    base_x, base_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    warped = cv2.remap(
        image,
        base_x + dx,
        base_y + dy,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    result = image.copy()
    changed = affected > 0.0001
    result[changed] = warped[changed]
    return result
