"""Commercial body sculpting warps (swan neck, trapezius, accessory breast, shoulder balance, height)."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.pose import BodyPose
from portrait_craft.retouch.skin_sculpt import _fast_gaussian_blur
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep


def _landmark_if_visible(pose: BodyPose, idx: int, min_vis: float = 0.45) -> NDArray[np.float32] | None:
    if idx < len(pose.landmarks) and float(pose.landmarks[idx, 2]) >= min_vis:
        return pose.landmarks[idx, :2].astype(np.float32)
    return None


def _apply_local_shift(
    warp: Any,
    center: tuple[float, float],
    radii: tuple[float, float],
    *,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    extra_weight: NDArray[np.float32] | None = None,
) -> None:
    """Apply a smooth bounded forward displacement (shift_x, shift_y) via inverse remap coordinates."""
    roi = warp._roi(center, radii)
    if roi is None:
        return
    rows, cols, x, y = roi
    dx = (x - center[0]) / max(2.0, radii[0])
    dy = (y - center[1]) / max(2.0, radii[1])
    r2 = dx * dx + dy * dy
    weight = (np.clip(1.0 - r2, 0.0, 1.0) ** 2) * warp.person_weight[rows, cols]
    if extra_weight is not None:
        ew = extra_weight[rows] if extra_weight.shape[1] == 1 else extra_weight[rows, cols]
        weight *= ew
    # Forward shift (+shift_x, +shift_y) => inverse remap samples from (-shift_x, -shift_y)
    warp.map_x[rows, cols] -= np.float32(shift_x) * weight
    warp.map_y[rows, cols] -= np.float32(shift_y) * weight
    warp.affected[rows, cols] = np.maximum(warp.affected[rows, cols], weight)


def accumulate_pro_body_warps(
    warp: Any,
    shape: tuple[int, ...],
    pose: BodyPose,
    strengths: RetouchStrengths,
) -> None:
    """Accumulate swan neck, trapezius slim, accessory breast tuck, shoulder balance & height warps."""
    sh_l = _landmark_if_visible(pose, 11, 0.45)
    sh_r = _landmark_if_visible(pose, 12, 0.45)
    hip_l = _landmark_if_visible(pose, 23, 0.45)
    hip_r = _landmark_if_visible(pose, 24, 0.45)
    if sh_l is None or sh_r is None:
        return

    # Sort left/right in image X space so side formulas remain invariant to facing direction
    if float(sh_l[0]) > float(sh_r[0]):
        sh_left, sh_right = sh_r, sh_l
    else:
        sh_left, sh_right = sh_l, sh_r

    shoulder_center = 0.5 * (sh_left + sh_right)
    shoulder_width = max(12.0, float(np.linalg.norm(sh_right - sh_left)))
    if hip_l is not None and hip_r is not None:
        hip_center = 0.5 * (hip_l + hip_r)
        torso_height = max(16.0, float(hip_center[1] - shoulder_center[1]))
    else:
        hip_center = np.array([shoulder_center[0], shoulder_center[1] + shoulder_width * 1.25], dtype=np.float32)
        torso_height = shoulder_width * 1.25

    height, width = shape[:2]
    nose = _landmark_if_visible(pose, 0, 0.45)

    # 1. Swan neck elongation & slenderizing (rigid head lift + gentle neck narrowing)
    if strengths.swan_neck > 0.0 and nose is not None:
        s = float(np.clip(strengths.swan_neck, 0.0, 1.0))
        neck_h = float(shoulder_center[1] - nose[1])
        if neck_h >= 12.0:
            neck_cx = float(0.5 * (nose[0] + shoulder_center[0]))
            neck_cy = float(shoulder_center[1] - neck_h * 0.34)
            warp.scale(
                (neck_cx, neck_cy),
                (shoulder_width * 0.40, neck_h * 0.46),
                scale_x=1.0 - 0.085 * s,
                scale_y=1.0,
            )
            # Lift head & upper neck upward smoothly while keeping chest/shoulders anchored
            lift_px = neck_h * 0.075 * s
            top_head_y = max(0.0, float(nose[1] - neck_h * 0.95))
            head_center_y = 0.5 * (top_head_y + float(shoulder_center[1]))
            rad_y = max(16.0, float(shoulder_center[1] - top_head_y) * 0.65)
            roi = warp._roi((neck_cx, head_center_y), (shoulder_width * 0.85, rad_y))
            if roi is not None:
                rows, cols, x, y = roi
                horiz = 1.0 - smoothstep(np.abs(x - neck_cx) / max(8.0, shoulder_width * 0.52), 0.55, 1.05)
                # Ramp from 0 below shoulders to 1 across upper neck & head (constant inside head => no face stretch)
                v_neck = 1.0 - smoothstep(y, float(shoulder_center[1]) - neck_h * 0.45, float(shoulder_center[1]) + neck_h * 0.06)
                v_top = smoothstep(y, top_head_y - neck_h * 0.25, top_head_y + neck_h * 0.15)
                w_lift = horiz * v_neck * v_top * warp.person_weight[rows, cols]
                # Lifting head upward => inverse remap samples from below (+lift_px)
                warp.map_y[rows, cols] += np.float32(lift_px) * w_lift
                warp.affected[rows, cols] = np.maximum(warp.affected[rows, cols], w_lift)

    # 2. Trapezius slim (press upper trapezius ridge downward for clean right-angle shoulders)
    if strengths.trapezius_slim > 0.0:
        s = float(np.clip(strengths.trapezius_slim, 0.0, 1.0))
        neck_base = np.array([shoulder_center[0], shoulder_center[1] - shoulder_width * 0.06], dtype=np.float32)
        press_px = shoulder_width * 0.065 * s
        for sh_pt in (sh_left, sh_right):
            trap_pt = neck_base * 0.52 + sh_pt * 0.48
            trap_center = (float(trap_pt[0]), float(trap_pt[1] - shoulder_width * 0.05))
            _apply_local_shift(
                warp,
                trap_center,
                (shoulder_width * 0.25, shoulder_width * 0.20),
                shift_x=0.0,
                shift_y=press_px,
            )

    # 3. Accessory breast geometric inward tuck (anterior axillary bulge pulled gently inward)
    if strengths.accessory_breast_removal > 0.0:
        s = float(np.clip(strengths.accessory_breast_removal, 0.0, 1.0))
        push_px = shoulder_width * 0.055 * s
        for sh_idx, el_idx, hp_idx in ((11, 13, 23), (12, 14, 24)):
            sh_p = _landmark_if_visible(pose, sh_idx, 0.45)
            el_p = _landmark_if_visible(pose, el_idx, 0.40)
            hp_p = _landmark_if_visible(pose, hp_idx, 0.40)
            if sh_p is None:
                continue
            if el_p is not None and float(np.linalg.norm(el_p - sh_p)) >= 6.0:
                u_arm = (el_p - sh_p) / float(np.linalg.norm(el_p - sh_p))
            else:
                u_arm = np.array([0.0, 1.0], dtype=np.float32)
            if hp_p is not None and float(np.linalg.norm(hp_p - sh_p)) >= 6.0:
                u_torso = (hp_p - sh_p) / float(np.linalg.norm(hp_p - sh_p))
            else:
                u_torso = np.array([0.0, 1.0], dtype=np.float32)
            bulge_center = sh_p + u_arm * (shoulder_width * 0.11) + u_torso * (shoulder_width * 0.17)
            inward = shoulder_center - bulge_center
            inward[1] *= 0.35
            in_norm = float(np.linalg.norm(inward))
            if in_norm < 1e-3:
                continue
            u_in = inward / in_norm
            _apply_local_shift(
                warp,
                (float(bulge_center[0]), float(bulge_center[1])),
                (shoulder_width * 0.20, shoulder_width * 0.18),
                shift_x=float(u_in[0]) * push_px,
                shift_y=float(u_in[1]) * push_px,
            )

    # 4. Shoulder balance (auto-level asymmetric shoulders while skipping raised-arm / tilted poses)
    if strengths.shoulder_balance > 0.0:
        s = float(np.clip(strengths.shoulder_balance, 0.0, 1.0))
        el_l = _landmark_if_visible(pose, 13, 0.45)
        el_r = _landmark_if_visible(pose, 14, 0.45)
        raised_arm = (
            (el_l is not None and float(el_l[1]) < float(sh_l[1]) - shoulder_width * 0.05)
            or (el_r is not None and float(el_r[1]) < float(sh_r[1]) - shoulder_width * 0.05)
        )
        dx_sh = max(1.0, float(sh_right[0] - sh_left[0]))
        dy_sh = float(sh_right[1] - sh_left[1])
        tilt_deg = abs(math.degrees(math.atan2(dy_sh, dx_sh)))
        if not raised_arm and 0.6 <= tilt_deg <= 22.0:
            clamped_dy = float(np.clip(dy_sh, -shoulder_width * 0.14, shoulder_width * 0.14))
            # Left shoulder moves by +0.5*clamped_dy, right shoulder moves by -0.5*clamped_dy
            half_shift = 0.5 * clamped_dy * s
            _apply_local_shift(
                warp,
                (float(sh_left[0]), float(sh_left[1])),
                (shoulder_width * 0.56, torso_height * 0.46),
                shift_y=half_shift,
            )
            _apply_local_shift(
                warp,
                (float(sh_right[0]), float(sh_right[1])),
                (shoulder_width * 0.56, torso_height * 0.46),
                shift_y=-half_shift,
            )

    # 5. Background-locked full-body height elongation (head & chest strictly 0% stretched)
    if strengths.full_body_height > 0.0 and hip_l is not None and hip_r is not None:
        s = float(np.clip(strengths.full_body_height, 0.0, 1.0))
        knees = [pt for idx in (25, 26) if (pt := _landmark_if_visible(pose, idx, 0.40)) is not None]
        ankles = [pt for idx in (27, 28) if (pt := _landmark_if_visible(pose, idx, 0.35)) is not None]
        if ankles or knees:
            hip_y = float(hip_center[1])
            knee_y = float(np.mean([k[1] for k in knees])) if knees else (hip_y + torso_height * 0.72)
            ankle_y = float(np.max([a[1] for a in ankles])) if ankles else (knee_y + torso_height * 0.68)
            chest_y = float(shoulder_center[1] + torso_height * 0.28)
            span_y = ankle_y - float(shoulder_center[1])
            if span_y >= 40.0 and ankle_y > knee_y > hip_y > chest_y:
                total_lift = float(np.clip(span_y * 0.075 * s, 0.0, height * 0.09))
                head_top_y = max(
                    0.0,
                    float(nose[1] - shoulder_width * 0.65)
                    if nose is not None
                    else float(shoulder_center[1] - shoulder_width * 0.95),
                )
                y_knots = np.array(
                    [
                        max(0.0, head_top_y - shoulder_width * 0.45),
                        max(1.0, head_top_y - shoulder_width * 0.12),
                        chest_y,
                        hip_y,
                        knee_y,
                        ankle_y,
                        min(float(height), ankle_y + shoulder_width * 0.25),
                    ],
                    dtype=np.float32,
                )
                # Ensure strictly non-decreasing knots
                for k_i in range(1, len(y_knots)):
                    if y_knots[k_i] <= y_knots[k_i - 1]:
                        y_knots[k_i] = y_knots[k_i - 1] + 1.0
                # Piecewise lift profile U(y): 48% calves, 34% thighs, 18% waist, 0% chest/head stretch
                u_vals = np.array(
                    [
                        0.0,
                        total_lift,
                        total_lift,
                        total_lift * 0.82,
                        total_lift * 0.48,
                        0.0,
                        0.0,
                    ],
                    dtype=np.float32,
                )
                body_cx = float(0.5 * (shoulder_center[0] + hip_center[0]))
                body_half_w = max(shoulder_width * 1.15, float(width) * 0.16)
                y0 = max(0, int(math.floor(float(y_knots[0]))))
                y1 = min(height, int(math.ceil(float(y_knots[-1]))) + 1)
                x0 = max(0, int(math.floor(body_cx - body_half_w)))
                x1 = min(width, int(math.ceil(body_cx + body_half_w)) + 1)
                if y1 > y0 and x1 > x0:
                    ys = np.arange(y0, y1, dtype=np.float32)
                    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
                    lift_1d = np.interp(ys, y_knots, u_vals).astype(np.float32)[:, None]
                    horiz_w = 1.0 - smoothstep(np.abs(xs - body_cx) / max(8.0, body_half_w), 0.72, 1.0)
                    pw = warp.person_weight[y0:y1, x0:x1]
                    w_eff = horiz_w * pw
                    # Upward elongation => inverse remap samples from below (+lift)
                    warp.map_y[y0:y1, x0:x1] += lift_1d * w_eff
                    warp.affected[y0:y1, x0:x1] = np.maximum(
                        warp.affected[y0:y1, x0:x1],
                        np.clip((lift_1d / max(1.0, total_lift)) * w_eff, 0.0, 1.0),
                    )


def apply_accessory_breast_cleanup(
    image: RGBImage,
    pose: BodyPose,
    strength: float,
    face: AnalyzedFace | None = None,
    clothing_matte: NDArray[np.float32] | None = None,
) -> tuple[RGBImage, bool]:
    """Soften anterior-axillary accessory breast crease shadows while protecting garments & skin pores."""
    if strength <= 0.0 or pose.segmentation is None:
        return image.copy(), False
    height, width = image.shape[:2]
    if pose.segmentation.shape[:2] != (height, width):
        return image.copy(), False

    sh_l = _landmark_if_visible(pose, 11, 0.45)
    sh_r = _landmark_if_visible(pose, 12, 0.45)
    if sh_l is None or sh_r is None:
        return image.copy(), False
    shoulder_width = max(24.0, float(np.linalg.norm(sh_r - sh_l)))

    crease_raw = np.zeros((height, width), dtype=np.uint8)
    ring_raw = np.zeros((height, width), dtype=np.uint8)
    for sh_idx, el_idx, hp_idx in ((11, 13, 23), (12, 14, 24)):
        sh_p = _landmark_if_visible(pose, sh_idx, 0.45)
        el_p = _landmark_if_visible(pose, el_idx, 0.40)
        hp_p = _landmark_if_visible(pose, hp_idx, 0.40)
        if sh_p is None:
            continue
        u_arm = (
            (el_p - sh_p) / max(1e-4, float(np.linalg.norm(el_p - sh_p)))
            if el_p is not None and float(np.linalg.norm(el_p - sh_p)) >= 6.0
            else np.array([0.0, 1.0], dtype=np.float32)
        )
        u_torso = (
            (hp_p - sh_p) / max(1e-4, float(np.linalg.norm(hp_p - sh_p)))
            if hp_p is not None and float(np.linalg.norm(hp_p - sh_p)) >= 6.0
            else np.array([0.0, 1.0], dtype=np.float32)
        )
        # Anterior chest-axilla junction (slightly medial & lower than deep underarm pit)
        center = sh_p + u_arm * (shoulder_width * 0.08) + u_torso * (shoulder_width * 0.18)
        cx, cy = int(round(float(center[0]))), int(round(float(center[1])))
        cv2.ellipse(
            crease_raw,
            (cx, cy),
            (max(5, round(shoulder_width * 0.17)), max(4, round(shoulder_width * 0.14))),
            0,
            0,
            360,
            255,
            -1,
        )
        cv2.circle(ring_raw, (cx, cy), max(8, round(shoulder_width * 0.34)), 255, -1)

    if not np.any(crease_raw):
        return image.copy(), False
    bx, by, bw, bh = cv2.boundingRect(ring_raw)
    pad = max(6, round(shoulder_width * 0.10))
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(width, bx + bw + pad), min(height, by + bh + pad)
    if x1 <= x0 or y1 <= y0:
        return image.copy(), False

    crop = image[y0:y1, x0:x1]
    matte_crop = smoothstep(pose.segmentation[y0:y1, x0:x1].astype(np.float32), 0.32, 0.80)
    cloth_excl = (
        1.0 - smoothstep(clothing_matte[y0:y1, x0:x1].astype(np.float32), 0.25, 0.62)
        if clothing_matte is not None and clothing_matte.shape[:2] == (height, width)
        else np.ones(crop.shape[:2], dtype=np.float32)
    )
    lab = rgb_to_lab(crop)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    if face is not None and np.any(face.skin_mask > 210):
        fx0, fy0, fx1, fy1 = face.bounds
        fx0, fy0 = max(0, fx0), max(0, fy0)
        fx1, fy1 = min(width, fx1), min(height, fy1)
        f_mask = face.skin_mask[fy0:fy1, fx0:fx1] > 210
        if np.any(f_mask):
            f_lab = rgb_to_lab(image[fy0:fy1, fx0:fx1])
            ref_a_f = float(np.median(f_lab[:, :, 1][f_mask]))
            ref_b_f = float(np.median(f_lab[:, :, 2][f_mask]))
            skin_chroma = 1.0 - smoothstep(np.hypot(a_ch - ref_a_f, b_ch - ref_b_f), 18.0, 40.0)
        else:
            skin_chroma = smoothstep(a_ch, -2.0, 6.0) * smoothstep(b_ch, -1.0, 8.0)
    else:
        skin_chroma = smoothstep(a_ch, -2.0, 6.0) * smoothstep(b_ch, -1.0, 8.0)

    skin_gate = matte_crop * cloth_excl * skin_chroma * smoothstep(light, 8.0, 22.0)
    soft_zone = _fast_gaussian_blur(
        crease_raw[y0:y1, x0:x1].astype(np.float32) / 255.0,
        max(2.0, shoulder_width * 0.04),
    )
    weight = soft_zone * skin_gate
    if float(weight.max()) < 0.05:
        return image.copy(), False

    ring_zone = (ring_raw[y0:y1, x0:x1] > 0) & (crease_raw[y0:y1, x0:x1] == 0) & (skin_gate > 0.45) & (light > 24.0)
    if int(np.count_nonzero(ring_zone)) < 16:
        ring_zone = (skin_gate > 0.45) & (light > 24.0)
    if int(np.count_nonzero(ring_zone)) < 12:
        return image.copy(), False

    ref_l = float(np.percentile(light[ring_zone], 60))
    ref_a = float(np.median(a_ch[ring_zone]))
    ref_b = float(np.median(b_ch[ring_zone]))

    sigma_fine = max(1.0, min(8.0, shoulder_width * 0.008))
    sigma_mid = max(2.2, min(22.0, shoulder_width * 0.025))
    l_fine = _fast_gaussian_blur(light, sigma_fine)
    l_low = _fast_gaussian_blur(l_fine, sigma_mid)
    l_high = light - l_fine

    s = float(np.clip(strength, 0.0, 1.0))
    shadow_deficit = np.maximum(0.0, ref_l - l_low)
    valley_depth = np.maximum(0.0, l_low - l_fine)
    gate = smoothstep(shadow_deficit + valley_depth * 1.4, 2.0, 14.0) * weight * s
    l_lift = (np.minimum(shadow_deficit * 0.52, 13.0) + valley_depth * 0.45) * gate

    lab_out = lab.copy()
    lab_out[:, :, 0] = np.clip(l_fine + l_lift + l_high * (1.0 - 0.12 * gate), 0.0, 100.0)
    lab_out[:, :, 1] = a_ch + (ref_a - a_ch) * (0.38 * gate)
    lab_out[:, :, 2] = b_ch + (ref_b - b_ch) * (0.38 * gate)

    converted = lab_to_rgb(lab_out)
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_sculpt = get_builtin_micro_suite().predict_nafnet_face_sculpt(crop, weight)
    if nn_sculpt is not None:
        _, nn_fold_res = nn_sculpt
        nn_lift = np.maximum(0.0, nn_fold_res) * 255.0
        converted = np.rint(
            np.clip(converted.astype(np.float32) + nn_lift * np.clip(gate, 0.0, 0.65)[..., None] * 0.45, 0.0, 255.0)
        ).astype(np.uint8)
    output = image.copy()
    active = weight > 0.01
    output[y0:y1, x0:x1][active] = converted[active]
    return output, True


def apply_hand_beautify(
    image: RGBImage,
    pose: BodyPose,
    strength: float,
    face: AnalyzedFace | None = None,
    clothing_matte: NDArray[np.float32] | None = None,
    hands_skin_mask: NDArray[np.float32] | None = None,
    hand_ring_nail_guard: NDArray[np.float32] | None = None,
    *,
    allow_auto_detect: bool = True,
) -> tuple[RGBImage, bool]:
    """Soften hand/knuckle creases & redness and align hand skin tone smoothly with the portrait face.

    Strictly protects face skin (for chin-resting poses), garments/sleeves, bouquets, rings & manicure nails.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4 or pose.segmentation is None:
        return image.copy(), False
    height, width = image.shape[:2]
    if pose.segmentation.shape[:2] != (height, width):
        return image.copy(), False

    sh_l = _landmark_if_visible(pose, 11, 0.30)
    sh_r = _landmark_if_visible(pose, 12, 0.30)
    if sh_l is not None and sh_r is not None:
        shoulder_width = max(24.0, float(np.linalg.norm(sh_r - sh_l)))
    else:
        bx0, by0, bx1, by1 = pose.bounds
        shoulder_width = max(24.0, float(max(bx1 - bx0, by1 - by0)) * 0.25)

    hand_raw = np.zeros((height, width), dtype=np.uint8)
    for wrist_idx, finger_indices in ((15, (17, 19, 21)), (16, (18, 20, 22))):
        wrist = _landmark_if_visible(pose, wrist_idx, 0.30)
        if wrist is None:
            continue
        vis_fingers = [
            pt
            for idx in finger_indices
            if idx < len(pose.landmarks) and (pt := _landmark_if_visible(pose, idx, 0.30)) is not None
        ]
        if not vis_fingers:
            continue

        palm_mid = np.mean(np.stack(vis_fingers, axis=0), axis=0)
        hand_span = max(8.0, float(np.linalg.norm(palm_mid - wrist)))
        cap_r = max(4, round(max(shoulder_width * 0.085, hand_span * 0.42)))

        hull_pts: list[NDArray[np.float32]] = [wrist]
        for fpt in vis_fingers:
            tip = wrist + (fpt - wrist) * np.float32(1.48)
            hull_pts.append(fpt)
            hull_pts.append(tip)
            p0 = tuple(np.rint(wrist).astype(np.int32).tolist())
            p1 = tuple(np.rint(tip).astype(np.int32).tolist())
            cv2.line(hand_raw, p0, p1, 255, max(4, cap_r * 2))
            cv2.circle(hand_raw, p1, cap_r, 255, -1)
        tip_mid = wrist + (palm_mid - wrist) * np.float32(1.55)
        hull_pts.append(tip_mid)
        pts_i32 = np.rint(np.stack(hull_pts, axis=0)).astype(np.int32)
        if len(np.unique(pts_i32, axis=0)) >= 3:
            cv2.fillConvexPoly(hand_raw, cv2.convexHull(pts_i32), 255)
        cv2.circle(hand_raw, tuple(np.rint(wrist).astype(np.int32).tolist()), cap_r, 255, -1)

    if allow_auto_detect and (hands_skin_mask is None or hand_ring_nail_guard is None):
        from portrait_craft.retouch.foundation_vision import get_foundation_hand_analyzer

        auto_hand = get_foundation_hand_analyzer().build_semantic_masks(image)
        if auto_hand is not None:
            if hands_skin_mask is None:
                hands_skin_mask = auto_hand.hands_skin
            if hand_ring_nail_guard is None:
                hand_ring_nail_guard = auto_hand.nail_and_ring_guard

    if hands_skin_mask is not None and hands_skin_mask.shape[:2] == (height, width):
        person_hands = (hands_skin_mask * np.clip(pose.segmentation.astype(np.float32), 0.0, 1.0)) >= 0.32
        if int(np.count_nonzero(person_hands)) >= 24:
            hand_raw = cv2.max(hand_raw, person_hands.astype(np.uint8) * 255)

    if not np.any(hand_raw):
        return image.copy(), False

    bx, by, bw, bh = cv2.boundingRect(hand_raw)
    pad = max(6, round(shoulder_width * 0.06))
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(width, bx + bw + pad), min(height, by + bh + pad)
    if x1 <= x0 or y1 <= y0:
        return image.copy(), False

    crop = image[y0:y1, x0:x1]
    matte_crop = smoothstep(pose.segmentation[y0:y1, x0:x1].astype(np.float32), 0.25, 0.78)
    cloth_excl = (
        1.0 - smoothstep(clothing_matte[y0:y1, x0:x1].astype(np.float32), 0.20, 0.58)
        if clothing_matte is not None and clothing_matte.shape[:2] == (height, width)
        else np.ones(crop.shape[:2], dtype=np.float32)
    )

    lab = rgb_to_lab(crop)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Reference portrait face skin Lab for both color-gating (exclude bouquets/props) and tone alignment.
    face_ref: tuple[float, float, float] | None = None
    face_excl = np.ones(crop.shape[:2], dtype=np.float32)
    if face is not None and np.any(face.skin_mask > 200):
        fx0, fy0, fx1, fy1 = face.bounds
        fx0, fy0 = max(0, fx0), max(0, fy0)
        fx1, fy1 = min(width, fx1), min(height, fy1)
        f_mask = face.skin_mask[fy0:fy1, fx0:fx1] > 200
        if int(np.count_nonzero(f_mask)) >= 16:
            f_lab = rgb_to_lab(image[fy0:fy1, fx0:fx1])
            face_ref = (
                float(np.median(f_lab[:, :, 0][f_mask])),
                float(np.median(f_lab[:, :, 1][f_mask])),
                float(np.median(f_lab[:, :, 2][f_mask])),
            )
        # Protect face skin & mouth completely when hand rests on chin/cheek.
        f_sub = face.skin_mask[y0:y1, x0:x1]
        if np.any(f_sub > 0):
            fk = max(3, round(shoulder_width * 0.015) | 1)
            f_dil = cv2.dilate(f_sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fk, fk)))
            f_soft = cv2.GaussianBlur(f_dil.astype(np.float32) / 255.0, (0, 0), max(1.2, fk * 0.5))
            face_excl = np.clip(np.float32(1.0) - f_soft * np.float32(1.15), np.float32(0.0), np.float32(1.0))

    if face_ref is not None:
        chroma_dist = np.hypot(a_ch - np.float32(face_ref[1]), b_ch - np.float32(face_ref[2]))
        skin_chroma = np.float32(1.0) - smoothstep(chroma_dist, 19.0, 38.0)
    else:
        skin_chroma = smoothstep(a_ch, -1.0, 6.0) * smoothstep(b_ch, 0.0, 8.0)

    # Guard crisp bright rings, bracelets, watches, and glossy nails.
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)
    jewel_cand = smoothstep(light, 82.0, 93.0) * smoothstep(grad_mag, 4.0, 10.5)
    if float(jewel_cand.max()) > 0.15:
        jp = max(2, min(8, round(shoulder_width * 0.010)))
        jk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (jp * 2 + 1, jp * 2 + 1))
        jewel_guard = (
            cv2.GaussianBlur(cv2.dilate((jewel_cand > 0.20).astype(np.uint8) * 255, jk), (0, 0), max(0.8, jp * 0.5))
            .astype(np.float32)
            / 255.0
        )
    else:
        jewel_guard = np.zeros_like(light)
    if hand_ring_nail_guard is not None and hand_ring_nail_guard.shape[:2] == (height, width):
        nn_guard = np.clip(hand_ring_nail_guard[y0:y1, x0:x1].astype(np.float32), 0.0, 1.0)
        # Full 1.0 neural protection covers dark red, black, and French gel manicured nails (even when L* < 82)
        jewel_guard = np.maximum(jewel_guard, nn_guard)

    feather = max(1.2, min(6.0, shoulder_width * 0.022))
    hand_soft = cv2.GaussianBlur(hand_raw[y0:y1, x0:x1].astype(np.float32) / 255.0, (0, 0), feather)
    if hands_skin_mask is not None and hands_skin_mask.shape[:2] == (height, width):
        s_hand_crop = np.clip(hands_skin_mask[y0:y1, x0:x1].astype(np.float32), 0.0, 1.0)
        if float(s_hand_crop.max()) >= 0.20:
            hand_soft = np.clip(hand_soft * (0.25 + 0.75 * s_hand_crop), 0.0, 1.0).astype(np.float32)
    weight = (
        hand_soft
        * matte_crop
        * cloth_excl
        * face_excl
        * skin_chroma
        * smoothstep(light, 10.0, 24.0)
        * (np.float32(1.0) - np.clip(jewel_guard * np.float32(1.1), np.float32(0.0), np.float32(1.0)))
    )
    core = weight > 0.35
    if int(np.count_nonzero(core)) < 24:
        return image.copy(), False

    hand_med_l = float(np.median(light[core]))
    hand_med_a = float(np.median(a_ch[core]))
    hand_med_b = float(np.median(b_ch[core]))

    # 1) Knuckle crease & vein-shadow softening while retaining ~42% natural fine skin texture.
    sigma_space = max(2.2, min(14.0, shoulder_width * 0.028))
    l_smooth = cv2.bilateralFilter(light.astype(np.float32), 0, 14.0, sigma_space)
    l_broad = _fast_gaussian_blur(l_smooth, max(2.5, min(18.0, shoulder_width * 0.040)))
    l_high = light - l_smooth

    knuckle_valley = np.maximum(np.float32(0.0), l_broad - light)
    valley_lift = knuckle_valley * np.float32(0.62 * s)
    smooth_base = light + (l_smooth - light) * np.float32(0.58 * s) + valley_lift
    # Preserve natural micro-pores so hands never look plastic.
    l_refined = smooth_base + l_high * np.float32(0.42 * s * 0.35)

    # 2) Calm reddish knuckle patches toward clean hand skin median.
    red_excess = np.maximum(np.float32(0.0), a_ch - np.float32(hand_med_a))
    a_refined = a_ch - red_excess * np.float32(0.42 * s)
    b_refined = b_ch + (np.float32(hand_med_b) - b_ch) * np.float32(0.22 * s)

    # 3) Harmonize hand skin brightness & warmth toward portrait face skin tone (fixes dark/red hands).
    if face_ref is not None:
        face_l, face_a, face_b = face_ref
        l_shift = float(np.clip((face_l - hand_med_l) * 0.50, -3.0, 8.0)) * s
        a_shift = float(np.clip((face_a - hand_med_a) * 0.45, -6.5, 4.5)) * s
        b_shift = float(np.clip((face_b - hand_med_b) * 0.45, -6.5, 6.5)) * s
        l_refined = l_refined + np.float32(l_shift)
        a_refined = a_refined + np.float32(a_shift)
        b_refined = b_refined + np.float32(b_shift)

    lab_out = lab.copy()
    w_eff = np.clip(weight, np.float32(0.0), np.float32(1.0))
    lab_out[:, :, 0] = np.clip(light + (l_refined - light) * w_eff, np.float32(0.0), np.float32(100.0))
    lab_out[:, :, 1] = a_ch + (a_refined - a_ch) * w_eff
    lab_out[:, :, 2] = b_ch + (b_refined - b_ch) * w_eff

    converted = lab_to_rgb(lab_out)
    # Fuse Megvii NAFNet (`pc_nafnet_face_sculpt_v1.onnx`) pore-preserving knuckle crease & vein shadow lift
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_sculpt = get_builtin_micro_suite().predict_nafnet_face_sculpt(crop, w_eff)
    if nn_sculpt is not None:
        _, nn_fold_res = nn_sculpt
        nn_lift = np.maximum(0.0, nn_fold_res) * 255.0
        converted = np.rint(
            np.clip(converted.astype(np.float32) + nn_lift * (w_eff * s * 0.48)[..., None], 0.0, 255.0)
        ).astype(np.uint8)
    output = image.copy()
    active = w_eff > 0.01
    output[y0:y1, x0:x1][active] = converted[active]
    return output, True
