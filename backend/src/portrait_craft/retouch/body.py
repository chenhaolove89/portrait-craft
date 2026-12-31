"""Pose-constrained body skin care and explicitly permitted local body geometry."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.models import FaceRetouchOverrides, RetouchStrengths
from portrait_craft.retouch.body_pro import (
    accumulate_pro_body_warps,
    apply_accessory_breast_cleanup,
    apply_hand_beautify,
)
from portrait_craft.retouch.demographics import (
    FaceDemographics,
    adapt_strengths_for_demographics,
)
from portrait_craft.retouch.face import AnalyzedFace, Mask, RGBImage
from portrait_craft.retouch.pose import LEFT_ARM, LEFT_LEG, RIGHT_ARM, RIGHT_LEG, BodyPose
from portrait_craft.retouch.skin import smooth_skin
from portrait_craft.retouch.skin_sculpt import _fast_gaussian_blur
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep


@dataclass(slots=True)
class BodyRetouchResult:
    image: RGBImage
    skin_poses: int = 0
    reshaped_poses: int = 0


def body_geometry_strength(strengths: RetouchStrengths) -> float:
    return max(
        abs(strengths.head_scale),
        abs(strengths.shoulder_width),
        strengths.waist_slim,
        strengths.arm_slim,
        abs(strengths.hip_width),
        strengths.leg_slim,
        abs(strengths.leg_length),
        strengths.swan_neck,
        strengths.trapezius_slim,
        strengths.accessory_breast_removal,
        strengths.shoulder_balance,
        strengths.full_body_height,
    )


def body_processing_requested(strengths: RetouchStrengths) -> bool:
    return (
        strengths.body_skin_smoothing > 0
        or strengths.body_skin_evenness > 0
        or strengths.hand_beautify > 0
        or strengths.underarm_cleanup > 0
        or strengths.accessory_breast_removal > 0
        or (strengths.allow_body_reshape and body_geometry_strength(strengths) > 0)
    )


def _points(pose: BodyPose, indices: tuple[int, ...]) -> NDArray[np.float32] | None:
    points = pose.landmarks[list(indices)]
    if np.any(points[:, 2] < 0.55):
        return None
    return points[:, :2]


def _person_weight(pose: BodyPose, shape: tuple[int, ...]) -> NDArray[np.float32]:
    if pose.segmentation is None:
        return np.zeros(shape[:2], dtype=np.float32)
    matte = smoothstep(pose.segmentation.astype(np.float32), 0.10, 0.78)
    shoulder_width = float(
        np.linalg.norm(pose.landmarks[11, :2] - pose.landmarks[12, :2])
    )
    # Include a narrow background apron so a shrinking contour has somewhere to go.
    # Without it, multiplying by the matte pins every silhouette edge in place.
    radius = max(2, min(32, round(shoulder_width * 0.12)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    expanded = cv2.dilate(matte, kernel)
    return cv2.GaussianBlur(expanded, (0, 0), max(0.8, radius * 0.35))


def _capsule(
    shape: tuple[int, ...],
    start: NDArray[np.float32],
    end: NDArray[np.float32],
    radius: float,
) -> Mask:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    points = np.rint([start, end]).astype(np.int32)
    cv2.line(mask, tuple(points[0]), tuple(points[1]), 255, max(2, round(radius * 2)))
    cv2.circle(mask, tuple(points[0]), max(1, round(radius)), 255, -1)
    cv2.circle(mask, tuple(points[1]), max(1, round(radius)), 255, -1)
    return mask


def build_body_skin_mask(
    image: RGBImage,
    pose: BodyPose,
    face: AnalyzedFace | None = None,
    *,
    clothing_matte: NDArray[np.float32] | None = None,
    body_skin_mask: NDArray[np.float32] | None = None,
) -> Mask:
    """Gate limb, hand, and exposed chest/collarbone/back skin by pose matte, clothing exclusion & skin chroma."""
    anatomical = np.zeros(image.shape[:2], dtype=np.uint8)
    shoulder_width = float(
        np.linalg.norm(pose.landmarks[11, :2] - pose.landmarks[12, :2])
    )
    for chain, radius_fraction in (
        (LEFT_ARM, 0.14),
        (RIGHT_ARM, 0.14),
        (LEFT_LEG, 0.19),
        (RIGHT_LEG, 0.19),
    ):
        points = _points(pose, chain)
        if points is None:
            continue
        for start, end in zip(points, points[1:], strict=False):
            radius = max(2.0, shoulder_width * radius_fraction)
            anatomical = cv2.max(anatomical, _capsule(image.shape, start, end, radius))

    # Extend to hands (wrists 15/16 -> fingers 17/19/21 & 18/20/22) for bouquets, chin-resting hands & rings.
    for wrist_idx, finger_indices in ((15, (17, 19, 21)), (16, (18, 20, 22))):
        if pose.landmarks[wrist_idx, 2] < 0.35:
            continue
        wrist_pt = pose.landmarks[wrist_idx, :2]
        visible_fingers = [
            pose.landmarks[idx, :2]
            for idx in finger_indices
            if idx < len(pose.landmarks) and pose.landmarks[idx, 2] >= 0.35
        ]
        if visible_fingers:
            hand_r = max(2.0, shoulder_width * 0.085)
            for fpt in visible_fingers:
                anatomical = cv2.max(anatomical, _capsule(image.shape, wrist_pt, fpt, hand_r))

    # Extend to exposed décolletage / collarbone / upper-chest & back skin when clothing matte is provided
    # (safely excludes dresses, gowns, collars, and facial skin while unifying strapless/bridal skin).
    if (
        shoulder_width >= 16.0
        and pose.landmarks[11, 2] >= 0.35
        and pose.landmarks[12, 2] >= 0.35
    ):
        sh_l = pose.landmarks[11, :2]
        sh_r = pose.landmarks[12, :2]
        sh_mid = 0.5 * (sh_l + sh_r)
        sh_vec = sh_r - sh_l
        sh_unit = sh_vec / max(1e-4, shoulder_width)
        down_vec = np.array([-sh_unit[1], sh_unit[0]], dtype=np.float32)
        if down_vec[1] < 0:
            down_vec = -down_vec
        has_hips = pose.landmarks[23, 2] >= 0.35 and pose.landmarks[24, 2] >= 0.35
        if clothing_matte is not None and clothing_matte.shape[:2] == image.shape[:2]:
            # Full exposed torso envelope (collarbone + chest/back down toward waist/hips); clothing_matte carves garments out.
            if has_hips:
                hip_l, hip_r = pose.landmarks[23, :2], pose.landmarks[24, :2]
            else:
                hip_l = sh_l + down_vec * (shoulder_width * 1.15)
                hip_r = sh_r + down_vec * (shoulder_width * 1.15)
            neck_top = sh_mid - down_vec * (shoulder_width * 0.28)
            torso_poly = np.array(
                [
                    neck_top - sh_unit * (shoulder_width * 0.24),
                    neck_top + sh_unit * (shoulder_width * 0.24),
                    sh_r + sh_unit * (shoulder_width * 0.08),
                    hip_r,
                    hip_l,
                    sh_l - sh_unit * (shoulder_width * 0.08),
                ],
                dtype=np.float32,
            )
            torso_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(torso_mask, cv2.convexHull(np.rint(torso_poly).astype(np.int32)), 255)
            anatomical = cv2.max(anatomical, torso_mask)

    if not np.any(anatomical) or pose.segmentation is None:
        return np.zeros(image.shape[:2], dtype=np.uint8)
    bx, by, bw, bh = cv2.boundingRect(anatomical)
    feather = max(0.8, min(4.0, shoulder_width * 0.018))
    pad = max(4, int(np.ceil(feather * 3.0)))
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(image.shape[1], bx + bw + pad), min(image.shape[0], by + bh + pad)
    light, red, yellow = rgb_to_lab(image[y0:y1, x0:x1]).transpose(2, 0, 1)
    if face is not None and np.any(face.skin_mask > 210):
        fx0, fy0, fx1, fy1 = face.bounds
        fx0, fy0 = max(0, fx0), max(0, fy0)
        fx1, fy1 = min(image.shape[1], fx1), min(image.shape[0], fy1)
        f_mask = face.skin_mask[fy0:fy1, fx0:fx1] > 210
        if np.any(f_mask):
            f_lab = rgb_to_lab(image[fy0:fy1, fx0:fx1])
            reference_red = float(np.median(f_lab[:, :, 1][f_mask]))
            reference_yellow = float(np.median(f_lab[:, :, 2][f_mask]))
            chroma_distance = np.hypot(red - reference_red, yellow - reference_yellow)
            skin_color = 1.0 - smoothstep(chroma_distance, 17.0, 39.0)
        else:
            skin_color = smoothstep(red, -1.0, 7.0) * smoothstep(yellow, 0.0, 9.0)
    else:
        skin_color = smoothstep(red, -1.0, 7.0) * smoothstep(yellow, 0.0, 9.0)
    skin_color *= smoothstep(light, 8.0, 26.0)
    skin_color *= 1.0 - smoothstep(light, 96.0, 100.0)
    matte = smoothstep(pose.segmentation[y0:y1, x0:x1].astype(np.float32), 0.20, 0.78)
    anatomical_soft = cv2.GaussianBlur(anatomical[y0:y1, x0:x1], (0, 0), feather).astype(np.float32) / 255.0
    alpha = anatomical_soft * matte * skin_color
    if body_skin_mask is not None and body_skin_mask.shape[:2] == image.shape[:2]:
        s_body_crop = np.clip(body_skin_mask[y0:y1, x0:x1].astype(np.float32), 0.0, 1.0)
        if float(s_body_crop.max()) >= 0.20:
            alpha *= 0.20 + 0.80 * smoothstep(s_body_crop, 0.15, 0.65)
    if clothing_matte is not None and clothing_matte.shape[:2] == image.shape[:2]:
        cloth_excl = smoothstep(clothing_matte[y0:y1, x0:x1].astype(np.float32), 0.18, 0.62)
        alpha *= 1.0 - cloth_excl
    if face is not None:
        face_excl = cv2.GaussianBlur(
            face.skin_mask[y0:y1, x0:x1].astype(np.float32) / 255.0,
            (0, 0),
            max(1.0, feather),
        )
        alpha *= 1.0 - np.clip(face_excl * 1.15, 0.0, 1.0)
    # Guard crisp bright jewelry (pearl necklaces, metallic rings, watches) against smoothing.
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)
    bright_jewel = smoothstep(light, 84.0, 94.0) * smoothstep(grad_mag, 4.2, 11.0)
    if float(bright_jewel.max()) > 0.15:
        jp = max(2, min(8, round(shoulder_width * 0.008)))
        jk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (jp * 2 + 1, jp * 2 + 1))
        j_guard = cv2.GaussianBlur(
            cv2.dilate((bright_jewel > 0.20).astype(np.uint8) * 255, jk),
            (0, 0),
            max(1.0, jp * 0.6),
        ).astype(np.float32) / 255.0
        alpha *= 1.0 - j_guard
    out = np.zeros(image.shape[:2], dtype=np.uint8)
    out[y0:y1, x0:x1] = np.rint(np.clip(alpha, 0.0, 1.0) * 255).astype(np.uint8)
    return out


def apply_body_skin(
    image: RGBImage,
    pose: BodyPose,
    strengths: RetouchStrengths,
    face: AnalyzedFace | None = None,
    *,
    clothing_matte: NDArray[np.float32] | None = None,
    body_skin_mask: NDArray[np.float32] | None = None,
) -> tuple[RGBImage, bool]:
    """Even limb, hand, and exposed torso skin while preserving fine texture and clothing/jewelry."""
    mask = build_body_skin_mask(
        image,
        pose,
        face,
        clothing_matte=clothing_matte,
        body_skin_mask=body_skin_mask,
    )
    if not np.any(mask) or max(strengths.body_skin_smoothing, strengths.body_skin_evenness) <= 0:
        return image.copy(), False
    result = image
    bx, by, bw, bh = cv2.boundingRect(mask)
    if bw <= 0 or bh <= 0:
        return image.copy(), False
    if strengths.body_skin_evenness > 0:
        sigma_even = max(2.0, bw * 0.045)
        pad_e = max(8, min(128, int(np.ceil(sigma_even * 2.5))))
        ex0, ey0 = max(0, bx - pad_e), max(0, by - pad_e)
        ex1, ey1 = min(result.shape[1], bx + bw + pad_e), min(result.shape[0], by + bh + pad_e)
        lab = rgb_to_lab(result[ey0:ey1, ex0:ex1])
        local_light = _fast_gaussian_blur(lab[:, :, 0], sigma_even)
        mask_crop = mask[ey0:ey1, ex0:ex1]
        alpha = mask_crop.astype(np.float32) / 255.0 * strengths.body_skin_evenness * 0.48
        lab[:, :, 0] += (local_light - lab[:, :, 0]) * alpha
        converted = lab_to_rgb(lab)
        changed = mask_crop > 0
        result = result.copy()
        result[ey0:ey1, ex0:ex1][changed] = converted[changed]
    if strengths.body_skin_smoothing > 0:
        pad = max(12, min(48, round(min(bw, bh) * 0.08)))
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(result.shape[1], bx + bw + pad)
        y1 = min(result.shape[0], by + bh + pad)
        ref_skin_w = (
            max(48.0, float(face.face_height * 0.82))
            if face is not None
            else max(48.0, min(640.0, float(min(bw, bh) * 0.50)))
        )
        smoothed_crop = smooth_skin(
            result[y0:y1, x0:x1],
            mask[y0:y1, x0:x1],
            strength=min(0.5, strengths.body_skin_smoothing * 0.70),
            preserve_texture=max(0.94, strengths.preserve_texture),
            face_width=ref_skin_w,
        )
        if result is image:
            result = result.copy()
        result[y0:y1, x0:x1] = smoothed_crop
    return result, True


def apply_underarm_cleanup(
    image: RGBImage,
    pose: BodyPose,
    strength: float,
    face: AnalyzedFace | None = None,
    clothing_matte: NDArray[np.float32] | None = None,
) -> tuple[RGBImage, bool]:
    """Soften deep underarm crease shadows and uneven skin hue without warping any background lines."""
    if strength <= 0.0 or pose.segmentation is None:
        return image.copy(), False

    height, width = image.shape[:2]
    if pose.segmentation.shape[:2] != (height, width):
        return image.copy(), False

    p11, p12 = pose.landmarks[11], pose.landmarks[12]
    if p11[2] >= 0.45 and p12[2] >= 0.45:
        shoulder_width = max(24.0, float(np.linalg.norm(p11[:2] - p12[:2])))
    else:
        shoulder_width = max(24.0, float(face.face_height * 2.1) if face is not None else 96.0)

    axilla_raw = np.zeros((height, width), dtype=np.uint8)
    ring_raw = np.zeros((height, width), dtype=np.uint8)
    for shoulder_idx, elbow_idx, hip_idx in ((11, 13, 23), (12, 14, 24)):
        sh = pose.landmarks[shoulder_idx]
        el = pose.landmarks[elbow_idx]
        hp = pose.landmarks[hip_idx]
        if sh[2] < 0.45 or el[2] < 0.45:
            continue
        arm_vec = el[:2] - sh[:2]
        arm_len = float(np.linalg.norm(arm_vec))
        if arm_len < 6.0:
            continue
        u_arm = arm_vec / arm_len
        if hp[2] >= 0.45 and float(np.linalg.norm(hp[:2] - sh[:2])) >= 6.0:
            torso_vec = hp[:2] - sh[:2]
            u_torso = torso_vec / float(np.linalg.norm(torso_vec))
        else:
            u_torso = np.array([0.0, 1.0], dtype=np.float32)

        center_a = sh[:2] + u_arm * (shoulder_width * 0.14) + u_torso * (shoulder_width * 0.16)
        center_b = sh[:2] + u_arm * (shoulder_width * 0.21) + u_torso * (shoulder_width * 0.07)
        angle_deg = float(np.degrees(np.arctan2(u_arm[1], u_arm[0])))
        cv2.ellipse(
            axilla_raw,
            (int(round(float(center_a[0]))), int(round(float(center_a[1])))),
            (max(5, round(shoulder_width * 0.21)), max(4, round(shoulder_width * 0.16))),
            angle_deg,
            0,
            360,
            255,
            -1,
        )
        cv2.ellipse(
            axilla_raw,
            (int(round(float(center_b[0]))), int(round(float(center_b[1])))),
            (max(4, round(shoulder_width * 0.15)), max(3, round(shoulder_width * 0.11))),
            angle_deg,
            0,
            360,
            255,
            -1,
        )
        cv2.circle(
            ring_raw,
            (int(round(float(center_a[0]))), int(round(float(center_a[1])))),
            max(8, round(shoulder_width * 0.40)),
            255,
            -1,
        )

    if not np.any(axilla_raw):
        return image.copy(), False

    bx, by, bw, bh = cv2.boundingRect(ring_raw)
    pad = max(8, round(shoulder_width * 0.12))
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(width, bx + bw + pad)
    y1 = min(height, by + bh + pad)
    if x1 <= x0 or y1 <= y0:
        return image.copy(), False

    crop = image[y0:y1, x0:x1]
    matte_crop = smoothstep(pose.segmentation[y0:y1, x0:x1].astype(np.float32), 0.32, 0.80)
    cloth_excl = (
        1.0 - smoothstep(clothing_matte[y0:y1, x0:x1].astype(np.float32), 0.28, 0.65)
        if clothing_matte is not None and clothing_matte.shape[:2] == (height, width)
        else np.ones(crop.shape[:2], dtype=np.float32)
    )

    lab = rgb_to_lab(crop)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    if face is not None and np.any(face.skin_mask > 210):
        fx0, fy0, fx1, fy1 = face.bounds
        fx0, fy0 = max(0, fx0), max(0, fy0)
        fx1, fy1 = min(width, fx1), min(height, fy1)
        f_mask = face.skin_mask[fy0:fy1, fx0:fx1] > 210
        if np.any(f_mask):
            face_lab = rgb_to_lab(image[fy0:fy1, fx0:fx1])
            ref_a_face = float(np.median(face_lab[:, :, 1][f_mask]))
            ref_b_face = float(np.median(face_lab[:, :, 2][f_mask]))
            chroma_dist = np.hypot(red - ref_a_face, yellow - ref_b_face)
            skin_chroma = 1.0 - smoothstep(chroma_dist, 18.0, 40.0)
        else:
            skin_chroma = smoothstep(red, -2.0, 6.0) * smoothstep(yellow, -1.0, 8.0)
    else:
        skin_chroma = smoothstep(red, -2.0, 6.0) * smoothstep(yellow, -1.0, 8.0)

    skin_gate = matte_crop * cloth_excl * skin_chroma * smoothstep(light, 7.0, 22.0)
    axilla_soft = _fast_gaussian_blur(
        axilla_raw[y0:y1, x0:x1].astype(np.float32) / 255.0,
        max(2.0, shoulder_width * 0.045),
    )
    weight = axilla_soft * skin_gate
    if float(weight.max()) < 0.05:
        return image.copy(), False

    ring_zone = (ring_raw[y0:y1, x0:x1] > 0) & (axilla_raw[y0:y1, x0:x1] == 0) & (skin_gate > 0.45) & (light > 24.0)
    if int(np.count_nonzero(ring_zone)) < 24:
        ring_zone = (skin_gate > 0.45) & (light > 26.0)
    if int(np.count_nonzero(ring_zone)) < 16:
        return image.copy(), False

    ref_l = float(np.percentile(light[ring_zone], 62))
    ref_a = float(np.median(red[ring_zone]))
    ref_b = float(np.median(yellow[ring_zone]))

    sigma_fine = max(1.0, min(10.0, shoulder_width * 0.009))
    sigma_mid = max(2.2, min(26.0, shoulder_width * 0.028))
    l_fine = _fast_gaussian_blur(light, sigma_fine)
    l_low = _fast_gaussian_blur(l_fine, sigma_mid)
    l_high = light - l_fine

    shadow_deficit = np.maximum(0.0, ref_l - l_low)
    shadow_gate = smoothstep(shadow_deficit, 2.0, 15.0) * weight
    eff_strength = min(1.0, max(0.0, float(strength)))
    l_lift = np.minimum(shadow_deficit * 0.56, 15.5) * shadow_gate * eff_strength
    # Slightly ease deep linear crease valleys while keeping natural micro-pore texture intact.
    crease_relief = np.maximum(0.0, l_low - l_fine) * 0.35 * shadow_gate * eff_strength
    lab_out = lab.copy()
    lab_out[:, :, 0] = np.clip(l_fine + l_lift + crease_relief + l_high * (1.0 - 0.15 * shadow_gate * eff_strength), 0.0, 100.0)
    chroma_blend = 0.42 * shadow_gate * eff_strength
    lab_out[:, :, 1] = red + (ref_a - red) * chroma_blend
    lab_out[:, :, 2] = yellow + (ref_b - yellow) * chroma_blend

    converted = lab_to_rgb(lab_out)
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_sculpt = get_builtin_micro_suite().predict_nafnet_face_sculpt(crop, weight)
    if nn_sculpt is not None:
        _, nn_fold_res = nn_sculpt
        nn_lift = np.maximum(0.0, nn_fold_res) * 255.0
        converted = np.rint(
            np.clip(
                converted.astype(np.float32) + nn_lift * np.clip(shadow_gate * eff_strength, 0.0, 0.65)[..., None] * 0.45,
                0.0,
                255.0,
            )
        ).astype(np.uint8)
    output = image.copy()
    active = weight > 0.01
    output[y0:y1, x0:x1][active] = converted[active]
    return output, True


class _BodyWarp:
    """Accumulate anatomical local inverse maps, then resample only once."""

    def __init__(self, shape: tuple[int, ...], person_weight: NDArray[np.float32]) -> None:
        height, width = shape[:2]
        self.map_x, self.map_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        self.affected = np.zeros((height, width), dtype=np.float32)
        self.person_weight = person_weight

    def _roi(self, center: tuple[float, float], radii: tuple[float, float]) -> tuple[
        slice, slice, NDArray[np.float32], NDArray[np.float32]
    ] | None:
        height, width = self.map_x.shape
        left = max(0, int(np.floor(center[0] - radii[0])))
        right = min(width, int(np.ceil(center[0] + radii[0])) + 1)
        top = max(0, int(np.floor(center[1] - radii[1])))
        bottom = min(height, int(np.ceil(center[1] + radii[1])) + 1)
        if right <= left or bottom <= top or min(radii) < 2:
            return None
        x = np.arange(left, right, dtype=np.float32)[None, :]
        y = np.arange(top, bottom, dtype=np.float32)[:, None]
        return slice(top, bottom), slice(left, right), x, y

    def scale(
        self,
        center: tuple[float, float],
        radii: tuple[float, float],
        scale_x: float,
        scale_y: float = 1.0,
        region: NDArray[np.float32] | None = None,
    ) -> None:
        roi = self._roi(center, radii)
        if roi is None:
            return
        rows, columns, x, y = roi
        dx, dy = x - center[0], y - center[1]
        radius = (dx / radii[0]) ** 2 + (dy / radii[1]) ** 2
        weight = np.clip(1.0 - radius, 0.0, 1.0) ** 2
        weight *= self.person_weight[rows, columns]
        if region is not None:
            region_weight = region[rows] if region.shape[1] == 1 else region[rows, columns]
            weight *= region_weight
        sx = 1.0 + (np.clip(scale_x, 0.82, 1.16) - 1.0) * weight
        sy = 1.0 + (np.clip(scale_y, 0.85, 1.10) - 1.0) * weight
        self.map_x[rows, columns] += dx * (1.0 / sx - 1.0)
        self.map_y[rows, columns] += dy * (1.0 / sy - 1.0)
        self.affected[rows, columns] = np.maximum(self.affected[rows, columns], weight)

    def slim_limb(self, points: NDArray[np.float32], strength: float, *, leg: bool) -> None:
        scale = 1.0 - np.clip(strength, -1.0, 1.0) * (0.13 if leg else 0.15)
        for start, end in zip(points, points[1:], strict=False):
            delta = end - start
            length = float(np.linalg.norm(delta))
            if length < 8:
                continue
            direction = delta / length
            normal = np.array([-direction[1], direction[0]], dtype=np.float32)
            radius = max(3.0, length * (0.24 if leg else 0.28))
            center = (start + end) / 2
            roi = self._roi(tuple(center), (length * 0.65 + radius, length * 0.65 + radius))
            if roi is None:
                continue
            rows, columns, x, y = roi
            offset = np.stack(
                np.broadcast_arrays(x - start[0], y - start[1]),
                axis=-1,
            )
            along = np.sum(offset * direction, axis=2) / length
            perpendicular = np.sum(offset * normal, axis=2)
            radial = np.clip(1.0 - (perpendicular / radius) ** 2, 0.0, 1.0) ** 2
            taper = np.maximum(0.0, np.sin(np.clip(along, 0.0, 1.0) * np.pi)) ** 0.65
            inside = ((along >= 0) & (along <= 1)).astype(np.float32)
            weight = radial * taper * inside * self.person_weight[rows, columns]
            shift = perpendicular * (1.0 / (1.0 + (scale - 1.0) * weight) - 1.0)
            self.map_x[rows, columns] += normal[0] * shift
            self.map_y[rows, columns] += normal[1] * shift
            self.affected[rows, columns] = np.maximum(self.affected[rows, columns], weight)

    def lengthen_leg(self, points: NDArray[np.float32], strength: float) -> None:
        hip, knee, ankle = points
        leg_height = float(ankle[1] - hip[1])
        if leg_height < 20 or leg_height < float(np.linalg.norm(ankle - hip)) * 0.65:
            return
        delta = np.clip(strength, -1.0, 1.0) * leg_height * 0.10
        new_hip_y = float(hip[1] - delta)
        center = (float((hip[0] + ankle[0]) / 2), float((hip[1] + ankle[1]) / 2))
        roi = self._roi(center, (leg_height * 0.55, leg_height * 0.72))
        if roi is None:
            return
        rows, columns, x, y = roi
        progress = np.clip((y - new_hip_y) / max(1.0, float(ankle[1]) - new_hip_y), 0.0, 1.0)
        center_x = float(hip[0]) * (1.0 - progress) + float(knee[0]) * progress
        side = np.clip(1.0 - ((x - center_x) / (leg_height * 0.22)) ** 2, 0.0, 1.0) ** 2
        ends = smoothstep(y, new_hip_y - leg_height * 0.07, new_hip_y + leg_height * 0.04)
        ends *= 1.0 - smoothstep(y, float(ankle[1]), float(ankle[1]) + leg_height * 0.08)
        weight = side * ends * self.person_weight[rows, columns]
        self.map_y[rows, columns] += delta * (1.0 - progress) * weight
        self.affected[rows, columns] = np.maximum(self.affected[rows, columns], weight)

    def render(self, image: RGBImage) -> RGBImage:
        warped = cv2.remap(
            image,
            self.map_x,
            self.map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        result = image.copy()
        changed = self.affected > 0.0001
        result[changed] = warped[changed]
        return result


def build_body_geometry_warp(
    shape: tuple[int, ...],
    pose: BodyPose,
    strengths: RetouchStrengths,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]] | None:
    """Build relative inverse displacement (dx, dy, affected) for one body pose."""
    if not strengths.allow_body_reshape or body_geometry_strength(strengths) <= 0:
        return None
    person_weight = _person_weight(pose, shape)
    if not np.any(person_weight):
        return None
    shoulders = _points(pose, (11, 12))
    if shoulders is None:
        return None
    hips = _points(pose, (23, 24))
    warp = _BodyWarp(shape, person_weight)
    shoulder_center = np.mean(shoulders, axis=0)
    shoulder_width = max(8.0, float(np.linalg.norm(shoulders[1] - shoulders[0])))
    if hips is not None:
        hip_center: NDArray[np.float32] | None = np.mean(hips, axis=0)
        torso_height = max(12.0, float(hip_center[1] - shoulder_center[1]))
    else:
        hip_center = None
        torso_height = max(12.0, shoulder_width * 1.25)

    if strengths.head_scale != 0 and pose.landmarks[0, 2] >= 0.55:
        nose = pose.landmarks[0, :2]
        neck_distance = float(shoulder_center[1] - nose[1])
        center = (float(nose[0]), float(nose[1] + neck_distance * 0.18))
        radius_y = max(shoulder_width * 0.48, neck_distance * 0.92)
        y = np.arange(shape[0], dtype=np.float32)[:, None]
        head_zone = 1.0 - smoothstep(
            y,
            float(shoulder_center[1]) - radius_y * 0.20,
            float(shoulder_center[1]) + radius_y * 0.32,
        )
        scale = 1.0 + strengths.head_scale * 0.10
        warp.scale(center, (shoulder_width * 0.85, radius_y), scale, scale, head_zone)
    if strengths.shoulder_width != 0:
        warp.scale(
            (float(shoulder_center[0]), float(shoulder_center[1])),
            (shoulder_width * 1.25, torso_height * 0.36),
            1.0 + strengths.shoulder_width * 0.14,
        )
    if hip_center is not None and strengths.waist_slim > 0:
        center = (shoulder_center + hip_center) / 2
        center[1] += torso_height * 0.17
        warp.scale(
            (float(center[0]), float(center[1])),
            (shoulder_width * 0.98, torso_height * 0.44),
            1.0 - strengths.waist_slim * 0.18,
        )
    if hip_center is not None and strengths.hip_width != 0:
        warp.scale(
            (float(hip_center[0]), float(hip_center[1])),
            (shoulder_width * 0.96, torso_height * 0.37),
            1.0 + strengths.hip_width * 0.12,
        )
    for chain, leg in ((LEFT_ARM, False), (RIGHT_ARM, False), (LEFT_LEG, True), (RIGHT_LEG, True)):
        if leg and hip_center is None:
            continue
        points = _points(pose, chain)
        if points is None:
            continue
        strength = strengths.leg_slim if leg else strengths.arm_slim
        if strength > 0:
            warp.slim_limb(points, strength, leg=leg)
        if leg and strengths.leg_length != 0:
            warp.lengthen_leg(points, strengths.leg_length)

    accumulate_pro_body_warps(warp, shape, pose, strengths)

    if not np.any(warp.affected > 1e-4):
        return None
    height, width = shape[:2]
    base_x, base_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    return warp.map_x - base_x, warp.map_y - base_y, warp.affected


def render_background_locked_warp(
    image: NDArray[np.uint8] | NDArray[np.float32],
    dx: NDArray[np.float32],
    dy: NDArray[np.float32],
    affected: NDArray[np.float32],
    person_matte: NDArray[np.float32],
    *,
    bounds: tuple[int, int, int, int] | None = None,
    inpainter: object | None = None,
) -> NDArray[np.uint8] | NDArray[np.float32]:
    """Composite a body geometry warp with background pixels 100% locked against bending.

    - Foreground subject pixels are warped cleanly along (dx, dy) without background halo bleed.
    - Pure background pixels outside the subject remain bit-for-bit stationary (no bent railings/doorframes).
    - Narrow disocclusion crescents exposed by slimming are filled smoothly from stationary background pixels.
    """
    if not np.any(affected > 1e-4):
        return image.copy()

    h, w = image.shape[:2]
    bx0, by0, bx1, by1 = bounds if bounds is not None else (0, 0, w, h)
    # Tighten computation to the active affected bounding box with displacement margin
    ys, xs = np.nonzero(affected > 1e-4)
    if ys.size == 0:
        return image.copy()
    max_shift = int(np.ceil(max(float(np.max(np.abs(dx))), float(np.max(np.abs(dy))), 0.0))) + 8
    ax0 = max(bx0, bx0 + int(xs.min()) - max_shift)
    ay0 = max(by0, by0 + int(ys.min()) - max_shift)
    ax1 = min(bx1, bx0 + int(xs.max()) + 1 + max_shift)
    ay1 = min(by1, by0 + int(ys.max()) + 1 + max_shift)
    if ax1 <= ax0 or ay1 <= ay0:
        return image.copy()

    floating = image.dtype == np.float32
    roi_src = image[ay0:ay1, ax0:ax1]
    roi_f = roi_src.astype(np.float32) if floating else (roi_src.astype(np.float32) * np.float32(1.0 / 255.0))
    matte_roi = np.clip(person_matte[ay0:ay1, ax0:ax1].astype(np.float32), 0.0, 1.0)
    dx_roi = dx[ay0 - by0 : ay1 - by0, ax0 - bx0 : ax1 - bx0]
    dy_roi = dy[ay0 - by0 : ay1 - by0, ax0 - bx0 : ax1 - bx0]
    aff_roi = affected[ay0 - by0 : ay1 - by0, ax0 - bx0 : ax1 - bx0]

    rh, rw = roi_f.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(rw, dtype=np.float32),
        np.arange(rh, dtype=np.float32),
    )
    map_x = grid_x + dx_roi
    map_y = grid_y + dy_roi

    # Clean foreground alpha & its warped silhouette
    fg_alpha = smoothstep(matte_roi, 0.22, 0.78)
    warped_fg_alpha = np.clip(
        cv2.remap(fg_alpha, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
        0.0,
        1.0,
    ).astype(np.float32)

    # Extend foreground colors slightly across the silhouette edge before remapping so
    # shrinking limbs/waist never pull dark/colored background halo pixels inside the subject.
    fg_support = smoothstep(matte_roi, 0.48, 0.86)
    bleed_sig = 3.2
    bleed_den = cv2.GaussianBlur(fg_support, (0, 0), bleed_sig)
    bleed_num = cv2.GaussianBlur(roi_f * fg_support[:, :, None], (0, 0), bleed_sig)
    fg_clean = np.where(
        (fg_support[:, :, None] > 0.75) | (bleed_den[:, :, None] < 0.03),
        roi_f,
        bleed_num / np.maximum(bleed_den[:, :, None], 1e-4),
    ).astype(np.float32)
    warped_fg = np.clip(
        cv2.remap(fg_clean, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101),
        0.0,
        1.0,
    ).astype(np.float32)

    # Lock stationary background; fill narrow disocclusion crescents strictly from PURE stationary
    # background pixels (fg_alpha <= 0.05) so old body colors never ghost into the slimmed contour.
    bg_filled = roi_f.copy()
    disocc = (fg_alpha > 0.04) & (warped_fg_alpha < 0.96) & (aff_roi > 1e-4)
    if np.any(disocc):
        dys, dxs = np.nonzero(disocc)
        bg_pad = 18
        gx0, gy0 = max(0, int(dxs.min()) - bg_pad), max(0, int(dys.min()) - bg_pad)
        gx1, gy1 = min(rw, int(dxs.max()) + 1 + bg_pad), min(rh, int(dys.max()) + 1 + bg_pad)
        sub_fg = fg_alpha[gy0:gy1, gx0:gx1]
        sub_roi = roi_f[gy0:gy1, gx0:gx1]
        # Mask the entire original subject silhouette inside the tight disocclusion window so
        # cv2.inpaint extends ONLY stationary pure-background pixels inward into the revealed strip.
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        inpaint_mask = cv2.dilate((sub_fg > 0.05).astype(np.uint8) * 255, dil_k)
        # Keep pure-background pixels outside the subject completely locked
        if np.any(inpaint_mask) and np.any(inpaint_mask == 0):
            sub_u8 = np.rint(np.clip(sub_roi, 0.0, 1.0) * 255.0).astype(np.uint8)
            inpainted_u8: NDArray[np.uint8] | None = None
            if inpainter is not None and bool(getattr(inpainter, "available", False)):
                pure_bg_ref = (inpaint_mask == 0).astype(np.uint8) * 255
                inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None)
                if bool(getattr(inpainter, "has_neural_inpainter", False)) and callable(inpaint_tiles_fn):
                    try:
                        inpainted_u8 = inpaint_tiles_fn(
                            sub_u8,
                            inpaint_mask,
                            5.0,
                            reference_mask=pure_bg_ref,
                            clip_mask=inpaint_mask,
                        )
                    except TypeError:
                        inpainted_u8 = inpaint_tiles_fn(
                            sub_u8,
                            inpaint_mask,
                            5.0,
                            reference_mask=pure_bg_ref,
                        )
                else:
                    inpaint_fn = getattr(inpainter, "inpaint", None)
                    if callable(inpaint_fn):
                        inpainted_u8 = inpaint_fn(sub_u8, inpaint_mask, 5.0, reference_mask=pure_bg_ref)
            if inpainted_u8 is None:
                inpainted_u8 = cv2.inpaint(sub_u8, inpaint_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            inpainted_f = inpainted_u8.astype(np.float32) * np.float32(1.0 / 255.0)
            # Only apply background fill inside the original subject envelope; exterior stays bit-exact!
            fill_w = smoothstep(sub_fg, 0.02, 0.14)
            bg_filled[gy0:gy1, gx0:gx1] = (
                sub_roi * (1.0 - fill_w[:, :, None]) + inpainted_f * fill_w[:, :, None]
            )

    # Composite warped foreground cleanly onto locked + gap-filled background
    comp = bg_filled * (1.0 - warped_fg_alpha[:, :, None]) + warped_fg * warped_fg_alpha[:, :, None]
    active_change = (aff_roi > 1e-4) & ((fg_alpha > 0.02) | (warped_fg_alpha > 0.02))
    out_roi = np.where(active_change[:, :, None], comp, roi_f)

    result = image.copy()
    if floating:
        result[ay0:ay1, ax0:ax1] = np.clip(out_roi, 0.0, 1.0).astype(np.float32)
    else:
        result[ay0:ay1, ax0:ax1] = np.rint(np.clip(out_roi, 0.0, 1.0) * 255.0).astype(np.uint8)
    return result


def apply_body_geometry(
    image: RGBImage,
    pose: BodyPose,
    strengths: RetouchStrengths,
) -> RGBImage:
    """Bound local proportions with background-locked layered compositing; no anatomy synthesis."""
    built = build_body_geometry_warp(image.shape, pose, strengths)
    if built is None:
        return image.copy()
    dx, dy, affected = built
    if pose.segmentation is not None and pose.segmentation.shape == image.shape[:2]:
        return render_background_locked_warp(
            image, dx, dy, affected, pose.segmentation,
        )
    height, width = image.shape[:2]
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


def apply_body_retouch(
    image: RGBImage,
    bodies: list[BodyPose],
    associations: dict[int, int],
    faces: list[AnalyzedFace],
    global_strengths: RetouchStrengths,
    overrides: dict[int, FaceRetouchOverrides],
    *,
    geometry_allowed: bool,
    skin_allowed: bool = True,
    clothing_matte: NDArray[np.float32] | None = None,
    body_skin_mask: NDArray[np.float32] | None = None,
    hands_skin_mask: NDArray[np.float32] | None = None,
    hand_ring_nail_guard: NDArray[np.float32] | None = None,
    demographics_by_face: dict[int, FaceDemographics] | None = None,
    allow_hand_auto_detect: bool = True,
) -> BodyRetouchResult:
    """Resolve body parameters per matched face, falling back to global settings."""
    output = image.copy()
    skin_poses = 0
    reshaped_poses = 0
    resolved_plans: list[tuple[BodyPose, AnalyzedFace | None, RetouchStrengths]] = []
    for body_index, pose in enumerate(bodies):
        face_index = associations.get(body_index)
        strengths = global_strengths
        local = overrides.get(face_index) if face_index is not None else None
        explicit_keys: set[str] = set()
        role_override = None
        if local is not None:
            values = local.strength_updates()
            values.pop("allow_face_reshape", None)
            role_override = local.subject_role_override
            explicit_keys = set(values.keys())
            if values:
                strengths = strengths.model_copy(update=values)
        if face_index is not None and demographics_by_face is not None and face_index in demographics_by_face:
            eff_for_adapt = (
                strengths
                if strengths.auto_subject_adaptation
                else strengths.model_copy(update={"auto_subject_adaptation": True})
            )
            strengths = adapt_strengths_for_demographics(
                eff_for_adapt,
                demographics_by_face[face_index],
                explicit_override_keys=explicit_keys,
            )
        elif role_override is not None and role_override != "auto":
            demo = FaceDemographics(
                age_group="child"
                if role_override == "child"
                else ("senior" if role_override == "senior" else "adult"),
                gender_hint="male"
                if role_override == "male"
                else ("female" if role_override == "female" else "neutral"),
                source="manual-override",
            )
            strengths = adapt_strengths_for_demographics(
                strengths.model_copy(update={"auto_subject_adaptation": True}),
                demo,
                explicit_override_keys=explicit_keys,
            )
        if not geometry_allowed:
            strengths = strengths.model_copy(update={"allow_body_reshape": False})
        if not body_processing_requested(strengths):
            continue
        face = faces[face_index] if face_index is not None and face_index < len(faces) else None
        resolved_plans.append((pose, face, strengths))

    if skin_allowed:
        for pose, face, strengths in resolved_plans:
            output, skin_changed = apply_body_skin(
                output,
                pose,
                strengths,
                face,
                clothing_matte=clothing_matte,
                body_skin_mask=body_skin_mask,
            )
            underarm_changed = False
            if strengths.underarm_cleanup > 0:
                output, underarm_changed = apply_underarm_cleanup(
                    output, pose, strengths.underarm_cleanup, face, clothing_matte=clothing_matte,
                )
            acc_changed = False
            if strengths.accessory_breast_removal > 0:
                output, acc_changed = apply_accessory_breast_cleanup(
                    output, pose, strengths.accessory_breast_removal, face, clothing_matte=clothing_matte,
                )
            hand_changed = False
            if strengths.hand_beautify > 0:
                output, hand_changed = apply_hand_beautify(
                    output,
                    pose,
                    strengths.hand_beautify,
                    face,
                    clothing_matte=clothing_matte,
                    hands_skin_mask=hands_skin_mask,
                    hand_ring_nail_guard=hand_ring_nail_guard,
                    allow_auto_detect=allow_hand_auto_detect,
                )
            skin_poses += int(skin_changed or underarm_changed or acc_changed or hand_changed)

    if geometry_allowed:
        for pose, _face, strengths in resolved_plans:
            if not strengths.allow_body_reshape:
                continue
            before = output
            output = apply_body_geometry(output, pose, strengths)
            reshaped_poses += int(not np.array_equal(before, output))
    return BodyRetouchResult(output, skin_poses, reshaped_poses)
