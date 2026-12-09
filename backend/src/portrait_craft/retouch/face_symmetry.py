"""Facial symmetry calibration (eyes, eyebrows), head-tilt straightening & 3D yaw-aware slim boost."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.face import Landmarks
from portrait_craft.retouch.tonal_math import smoothstep


def compute_3d_yaw_near_far_boost(
    left_safety: float,
    right_safety: float,
    left_ratio: float,
    right_ratio: float,
) -> tuple[float, float]:
    """Compute asymmetric 3D-yaw contouring multipliers (left_boost, right_boost).

    On frontal faces (|left_ratio - right_ratio| <= 0.12), both sides stay strictly 1.0.
    On 3/4 turned faces, the camera-facing near cheek/jaw gets a mild perspective slimming
    boost while the away-facing far side remains fully governed by its yaw safety decay.
    """
    asym = abs(float(left_ratio) - float(right_ratio))
    if asym <= 0.12:
        return 1.0, 1.0
    extra = 0.20 * float(np.clip(asym - 0.10, 0.0, 0.55))
    if left_ratio > right_ratio:
        return 1.0 + extra * float(np.clip(left_safety, 0.0, 1.0)), 1.0
    return 1.0, 1.0 + extra * float(np.clip(right_safety, 0.0, 1.0))


def apply_eye_and_brow_symmetry_warp(
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    local_affected: NDArray[np.float32],
    *,
    shifted_landmarks: Landmarks,
    eye_infos: list[tuple[float, float, float, float, NDArray[np.float32]]],
    left_brow_points: list[int],
    right_brow_points: list[int],
    right_axis: NDArray[np.float32],
    down_axis: NDArray[np.float32],
    face_h_axis: float,
    left_yaw_ratio: float,
    right_yaw_ratio: float,
    strengths: RetouchStrengths,
    scale_region_fn: Callable[..., NDArray[np.float32]],
    translate_flat_top_fn: Callable[..., NDArray[np.float32]],
) -> NDArray[np.float32]:
    """Symmetrize uneven eye apertures and eyebrow heights in the roll-aligned face frame."""
    if len(eye_infos) < 2:
        return local_affected

    left_eye = eye_infos[0]
    right_eye = eye_infos[-1]
    l_cx, l_cy, l_ew, l_eh, l_pts = left_eye
    r_cx, r_cy, r_ew, r_eh, r_pts = right_eye

    # 1. Eye symmetry (compensates for 3D yaw foreshortening before comparing eye sizes)
    if strengths.eye_symmetry > 0.0:
        s_eye = float(np.clip(strengths.eye_symmetry, 0.0, 1.0))
        min_yaw = min(left_yaw_ratio, right_yaw_ratio)
        frontal_gate = float(smoothstep(np.array([min_yaw], dtype=np.float32), 0.58, 0.78)[0])
        if frontal_gate > 0.02:
            l_axis_w = max(2.0, float(np.ptp(l_pts @ right_axis)))
            l_axis_h = max(1.5, float(np.ptp(l_pts @ down_axis)))
            r_axis_w = max(2.0, float(np.ptp(r_pts @ right_axis)))
            r_axis_h = max(1.5, float(np.ptp(r_pts @ down_axis)))

            # Compensate mild perspective narrowing on turned faces
            l_norm_w = l_axis_w / max(0.75, float(left_yaw_ratio))
            r_norm_w = r_axis_w / max(0.75, float(right_yaw_ratio))
            l_norm_h = l_axis_h / max(0.78, float(left_yaw_ratio))
            r_norm_h = r_axis_h / max(0.78, float(right_yaw_ratio))

            h_diff = (r_norm_h - l_norm_h) / max(l_norm_h, r_norm_h, 1e-3)
            w_diff = (r_norm_w - l_norm_w) / max(l_norm_w, r_norm_w, 1e-3)
            if abs(h_diff) > 0.025 or abs(w_diff) > 0.025:
                # Positive h_diff => right eye is larger => enlarge left, gently ease right
                l_sy = 1.0 + float(np.clip(h_diff * (0.76 if h_diff > 0 else 0.24), -0.06, 0.18)) * s_eye * frontal_gate
                r_sy = 1.0 + float(np.clip(-h_diff * (0.76 if h_diff < 0 else 0.24), -0.06, 0.18)) * s_eye * frontal_gate
                l_sx = 1.0 + float(np.clip(w_diff * (0.62 if w_diff > 0 else 0.20), -0.04, 0.11)) * s_eye * frontal_gate
                r_sx = 1.0 + float(np.clip(-w_diff * (0.62 if w_diff < 0 else 0.20), -0.04, 0.11)) * s_eye * frontal_gate

                local_affected = scale_region_fn(
                    map_x,
                    map_y,
                    local_affected,
                    center=(l_cx, l_cy),
                    radii=(l_ew * 1.02, max(l_eh * 1.48, l_ew * 0.52)),
                    scale_x=l_sx,
                    scale_y=l_sy,
                )
                local_affected = scale_region_fn(
                    map_x,
                    map_y,
                    local_affected,
                    center=(r_cx, r_cy),
                    radii=(r_ew * 1.02, max(r_eh * 1.48, r_ew * 0.52)),
                    scale_x=r_sx,
                    scale_y=r_sy,
                )

    # 2. Eyebrow symmetry (level left/right brow heights relative to each eye center along face axes)
    if strengths.brow_symmetry > 0.0 and len(shifted_landmarks) > max(*left_brow_points, *right_brow_points):
        s_brow = float(np.clip(strengths.brow_symmetry, 0.0, 1.0))
        b1 = shifted_landmarks[left_brow_points]
        b2 = shifted_landmarks[right_brow_points]
        c1 = np.mean(b1, axis=0)
        c2 = np.mean(b2, axis=0)
        # Match left-most brow in image axis to eye_infos[0]
        if float(c1 @ right_axis) <= float(c2 @ right_axis):
            lb_pts, rb_pts = b1, b2
            lb_c, rb_c = c1, c2
        else:
            lb_pts, rb_pts = b2, b1
            lb_c, rb_c = c2, c1

        l_eye_c = np.array([l_cx, l_cy], dtype=np.float32)
        r_eye_c = np.array([r_cx, r_cy], dtype=np.float32)
        dist_l = float(-np.dot(lb_c - l_eye_c, down_axis))
        dist_r = float(-np.dot(rb_c - r_eye_c, down_axis))
        diff = dist_l - dist_r  # > 0 => left brow sits higher than right brow
        max_shift = face_h_axis * 0.055
        clamped_diff = float(np.clip(diff, -max_shift, max_shift))
        if abs(clamped_diff) >= 0.75:
            # Move left brow along +down_axis by +0.48*clamped_diff, right brow opposite
            step = 0.48 * clamped_diff * s_brow
            for brow_pts, brow_c, eye_c, ew, dir_sign in (
                (lb_pts, lb_c, l_eye_c, l_ew, 1.0),
                (rb_pts, rb_c, r_eye_c, r_ew, -1.0),
            ):
                bw = max(ew * 0.95, float(np.ptp(brow_pts @ right_axis)))
                bh = max(3.5, float(np.ptp(brow_pts @ down_axis)))
                eye_gap = max(4.0, float(-np.dot(brow_c - eye_c, down_axis)))
                outer_ry = min(max(bh * 1.9, face_h_axis * 0.065), eye_gap * 0.82)
                inner_ry = min(max(bh * 0.85, face_h_axis * 0.028), outer_ry * 0.58)
                shift_vec = down_axis * (step * dir_sign)
                local_affected = translate_flat_top_fn(
                    map_x,
                    map_y,
                    local_affected,
                    center=(float(brow_c[0]), float(brow_c[1])),
                    inner_radii=(bw * 0.58, inner_ry),
                    outer_radii=(bw * 0.95, outer_ry),
                    shift_x=float(shift_vec[0]),
                    shift_y=float(shift_vec[1]),
                )

    return local_affected


def apply_head_tilt_warp(
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    local_affected: NDArray[np.float32],
    *,
    eye_centers: list[tuple[float, float, float, float]],
    center_x: float,
    center_y: float,
    chin_x: float,
    chin_y: float,
    face_width: float,
    face_height: float,
    strength: float,
) -> NDArray[np.float32]:
    """Straighten mild head roll around the lower-neck pivot with a zero-seam elliptical falloff."""
    if strength <= 0.0 or len(eye_centers) < 2:
        return local_affected

    s = float(np.clip(strength, 0.0, 1.0))
    eye_dx = float(eye_centers[-1][0] - eye_centers[0][0])
    eye_dy = float(eye_centers[-1][1] - eye_centers[0][1])
    if eye_dx < 4.0:
        return local_affected

    roll_rad = math.atan2(eye_dy, eye_dx)
    abs_deg = abs(math.degrees(roll_rad))
    if abs_deg < 0.8 or abs_deg > 22.0:
        return local_affected

    # Smoothly attenuate extreme creative tilts (>14 deg) so lying poses are never distorted.
    tilt_gate = float(
        smoothstep(np.array([abs_deg], dtype=np.float32), 0.8, 2.2)[0]
        * (1.0 - smoothstep(np.array([abs_deg], dtype=np.float32), 14.0, 22.0)[0])
    )
    if tilt_gate <= 0.01:
        return local_affected

    # Target forward rotation angle to level the eyes toward horizontal
    rot_angle = -roll_rad * s * 0.82 * tilt_gate
    height, width = map_x.shape
    head_cx = center_x
    head_cy = center_y - face_height * 0.06

    # Guarantee outer falloff stays strictly inside the crop box so boundary displacement is exact 0.0
    max_rx = min(head_cx - 2.0, (width - 3.0) - head_cx)
    max_ry = min(head_cy - 2.0, (height - 3.0) - head_cy)
    outer_rx = min(face_width * 0.84, max(4.0, max_rx))
    outer_ry = min(face_height * 0.76, max(4.0, max_ry))
    if outer_rx < 8.0 or outer_ry < 8.0:
        return local_affected

    x_grid = np.arange(width, dtype=np.float32)[None, :]
    y_grid = np.arange(height, dtype=np.float32)[:, None]
    r_ell = np.sqrt(((x_grid - head_cx) / outer_rx) ** 2 + ((y_grid - head_cy) / outer_ry) ** 2)
    # Rigid flat top inside r <= 0.56 (eyes, nose, lips rotate rigidly without shear), zero at r >= 0.96
    weight = (1.0 - smoothstep(r_ell, 0.56, 0.96)).astype(np.float32)

    pivot_x = float(chin_x)
    pivot_y = float(chin_y + face_height * 0.18)
    rel_x = x_grid - pivot_x
    rel_y = y_grid - pivot_y
    # Inverse warp for forward rotation (+rot_angle) samples from (-rot_angle * weight)
    inv_theta = (-rot_angle * weight).astype(np.float32)
    cos_t = np.cos(inv_theta)
    sin_t = np.sin(inv_theta)
    src_x = pivot_x + rel_x * cos_t - rel_y * sin_t
    src_y = pivot_y + rel_x * sin_t + rel_y * cos_t

    map_x += (src_x - x_grid)
    map_y += (src_y - y_grid)
    return np.maximum(local_affected, weight)
