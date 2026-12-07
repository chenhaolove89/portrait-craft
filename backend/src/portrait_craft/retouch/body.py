"""Pose-constrained body skin care and explicitly permitted local body geometry."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.models import FaceRetouchOverrides, RetouchStrengths
from portrait_craft.retouch.face import AnalyzedFace, Mask, RGBImage
from portrait_craft.retouch.pose import LEFT_ARM, LEFT_LEG, RIGHT_ARM, RIGHT_LEG, BodyPose
from portrait_craft.retouch.skin import smooth_skin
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
    )


def body_processing_requested(strengths: RetouchStrengths) -> bool:
    return (
        strengths.body_skin_smoothing > 0
        or strengths.body_skin_evenness > 0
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
) -> Mask:
    """Gate limb capsules by a pose matte and skin chroma, never by face masks."""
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

    if not np.any(anatomical) or pose.segmentation is None:
        return np.zeros(image.shape[:2], dtype=np.uint8)
    light, red, yellow = rgb_to_lab(image).transpose(2, 0, 1)
    if face is not None and np.any(face.skin_mask > 210):
        reference_red = float(np.median(red[face.skin_mask > 210]))
        reference_yellow = float(np.median(yellow[face.skin_mask > 210]))
        chroma_distance = np.hypot(red - reference_red, yellow - reference_yellow)
        skin_color = 1.0 - smoothstep(chroma_distance, 17.0, 39.0)
    else:
        skin_color = smoothstep(red, -1.0, 7.0) * smoothstep(yellow, 0.0, 9.0)
    skin_color *= smoothstep(light, 8.0, 26.0)
    skin_color *= 1.0 - smoothstep(light, 96.0, 100.0)
    matte = smoothstep(pose.segmentation.astype(np.float32), 0.20, 0.78)
    feather = max(0.8, min(4.0, shoulder_width * 0.018))
    anatomical_soft = cv2.GaussianBlur(anatomical, (0, 0), feather).astype(np.float32) / 255.0
    alpha = anatomical_soft * matte * skin_color
    return np.rint(np.clip(alpha, 0.0, 1.0) * 255).astype(np.uint8)


def apply_body_skin(
    image: RGBImage,
    pose: BodyPose,
    strengths: RetouchStrengths,
    face: AnalyzedFace | None = None,
) -> tuple[RGBImage, bool]:
    """Even limb skin while preserving fine texture and all unmasked pixels."""
    mask = build_body_skin_mask(image, pose, face)
    if not np.any(mask) or max(strengths.body_skin_smoothing, strengths.body_skin_evenness) <= 0:
        return image.copy(), False
    result = image
    if strengths.body_skin_evenness > 0:
        lab = rgb_to_lab(result)
        _, _, width, _ = cv2.boundingRect(mask)
        local_light = cv2.GaussianBlur(lab[:, :, 0], (0, 0), max(2.0, width * 0.045))
        alpha = mask.astype(np.float32) / 255.0 * strengths.body_skin_evenness * 0.48
        lab[:, :, 0] += (local_light - lab[:, :, 0]) * alpha
        converted = lab_to_rgb(lab)
        changed = mask > 0
        result = result.copy()
        result[changed] = converted[changed]
    if strengths.body_skin_smoothing > 0:
        bx, by, bw, bh = cv2.boundingRect(mask)
        if bw > 0 and bh > 0:
            pad = max(12, min(48, round(min(bw, bh) * 0.08)))
            x0 = max(0, bx - pad)
            y0 = max(0, by - pad)
            x1 = min(result.shape[1], bx + bw + pad)
            y1 = min(result.shape[0], by + bh + pad)
            smoothed_crop = smooth_skin(
                result[y0:y1, x0:x1],
                mask[y0:y1, x0:x1],
                strength=min(0.5, strengths.body_skin_smoothing * 0.70),
                preserve_texture=max(0.94, strengths.preserve_texture),
            )
            if result is image:
                result = result.copy()
            result[y0:y1, x0:x1] = smoothed_crop
    return result, True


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


def apply_body_geometry(
    image: RGBImage,
    pose: BodyPose,
    strengths: RetouchStrengths,
) -> RGBImage:
    """Bound local proportions; no anatomy synthesis, identity inference or free liquify."""
    if not strengths.allow_body_reshape or body_geometry_strength(strengths) <= 0:
        return image.copy()
    person_weight = _person_weight(pose, image.shape)
    if not np.any(person_weight):
        return image.copy()
    shoulders = _points(pose, (11, 12))
    hips = _points(pose, (23, 24))
    if shoulders is None or hips is None:
        return image.copy()
    warp = _BodyWarp(image.shape, person_weight)
    shoulder_center = np.mean(shoulders, axis=0)
    hip_center = np.mean(hips, axis=0)
    shoulder_width = max(8.0, float(np.linalg.norm(shoulders[1] - shoulders[0])))
    torso_height = max(12.0, float(hip_center[1] - shoulder_center[1]))

    if strengths.head_scale != 0 and pose.landmarks[0, 2] >= 0.55:
        nose = pose.landmarks[0, :2]
        neck_distance = float(shoulder_center[1] - nose[1])
        center = (float(nose[0]), float(nose[1] + neck_distance * 0.18))
        radius_y = max(shoulder_width * 0.48, neck_distance * 0.92)
        y = np.arange(image.shape[0], dtype=np.float32)[:, None]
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
    if strengths.waist_slim > 0:
        center = (shoulder_center + hip_center) / 2
        center[1] += torso_height * 0.17
        warp.scale(
            (float(center[0]), float(center[1])),
            (shoulder_width * 0.98, torso_height * 0.44),
            1.0 - strengths.waist_slim * 0.18,
        )
    if strengths.hip_width != 0:
        warp.scale(
            (float(hip_center[0]), float(hip_center[1])),
            (shoulder_width * 0.96, torso_height * 0.37),
            1.0 + strengths.hip_width * 0.12,
        )
    for chain, leg in ((LEFT_ARM, False), (RIGHT_ARM, False), (LEFT_LEG, True), (RIGHT_LEG, True)):
        points = _points(pose, chain)
        if points is None:
            continue
        strength = strengths.leg_slim if leg else strengths.arm_slim
        if strength > 0:
            warp.slim_limb(points, strength, leg=leg)
        if leg and strengths.leg_length != 0:
            warp.lengthen_leg(points, strengths.leg_length)
    return warp.render(image)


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
) -> BodyRetouchResult:
    """Resolve body parameters per matched face, falling back to global settings."""
    output = image.copy()
    skin_poses = 0
    reshaped_poses = 0
    for body_index, pose in enumerate(bodies):
        strengths = global_strengths
        local = overrides.get(associations.get(body_index, -1))
        if local is not None:
            values = local.model_dump(exclude_none=True)
            values.pop("allow_face_reshape", None)
            strengths = strengths.model_copy(update=values)
        if not geometry_allowed:
            strengths = strengths.model_copy(update={"allow_body_reshape": False})
        if not body_processing_requested(strengths):
            continue
        face_index = associations.get(body_index)
        face = faces[face_index] if face_index is not None and face_index < len(faces) else None
        if skin_allowed:
            output, changed = apply_body_skin(output, pose, strengths, face)
            skin_poses += int(changed)
        if geometry_allowed and strengths.allow_body_reshape:
            before = output
            output = apply_body_geometry(output, pose, strengths)
            reshaped_poses += int(not np.array_equal(before, output))
    return BodyRetouchResult(output, skin_poses, reshaped_poses)
