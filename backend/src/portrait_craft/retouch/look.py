"""Foreground-aware grading and face-specific light for Vivid Portrait."""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import FACEMESH_LIPS
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.face import EYE_REGIONS, Landmarks, Mask, RGBImage
from portrait_craft.retouch.tonal_math import (
    lab_to_rgb,
    lab_to_rgb_float,
    rgb_to_lab,
    rgb_to_lab_float,
    smoothstep,
)

_LIP_POINTS = sorted({point for edge in FACEMESH_LIPS for point in edge})
_SCENE_LIGHTNESS = (0, 12, 28, 44, 60, 78, 91, 100)
_VIVID_LIGHTNESS = (0, 10, 23, 36, 47, 56, 66, 94)


def vivid_skin_mask(image: RGBImage, skin_mask: Mask, landmarks: Landmarks) -> Mask:
    """Reduce corrections near the eyes and on cool or reflective features."""
    lab = rgb_to_lab(image)
    light, red, yellow = lab.transpose(2, 0, 1)
    skin_color = smoothstep(light, 27, 46)
    skin_color *= smoothstep(red, -1, 5) * smoothstep(yellow, -1, 6)
    skin_color *= 1.0 - smoothstep(light, 86, 97)
    feathered_color = cv2.GaussianBlur(skin_color, (0, 0), max(1.0, image.shape[0] * 0.007))
    guard = np.minimum(feathered_color, skin_color + 0.24)

    y = np.arange(image.shape[0], dtype=np.float32)[:, None]
    x = np.arange(image.shape[1], dtype=np.float32)[None, :]
    for connections in EYE_REGIONS:
        points = landmarks[sorted({point for edge in connections for point in edge})]
        left, top = np.min(points, axis=0)
        right, bottom = np.max(points, axis=0)
        eye_width = max(2.0, float(right - left))
        dx = (x - (left + right) * 0.5) / (0.67 * eye_width)
        dy = (y - (top + bottom) * 0.5 - eye_width * 0.16) / (0.46 * eye_width)
        guard *= 1.0 - 0.78 * np.exp(-0.5 * (dx * dx + dy * dy))

    return np.rint(skin_mask * guard).astype(np.uint8)


def apply_vivid_face_light(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    strengths: RetouchStrengths,
) -> RGBImage:
    """Lift each face according to its own skin exposure and retain highlight detail."""
    lab = rgb_to_lab(image)
    light, red, yellow = lab.transpose(2, 0, 1)
    alpha = skin_mask.astype(np.float32) / 255.0
    reliable_skin = skin_mask > 148
    if np.any(reliable_skin):
        middle = float(np.median(light[reliable_skin]))
        exposure_gap = np.clip((76.0 - middle) / 33.0, 0.0, 0.75)
        fill = (0.75 + 16 * exposure_gap) * strengths.dodge_burn
        shade = 1.0 - smoothstep(light, 45, 80)
        shadow_fill = shade * (6 + 15 * exposure_gap) * strengths.shadow_lift
        shadow_fill += shade * strengths.under_eye_cleanup * 1.6
        light += (fill + shadow_fill) * (1.0 - smoothstep(light, 77, 94)) * alpha
        red += 14.0 * strengths.warmth_shift * alpha
        yellow += 20.0 * strengths.warmth_shift * alpha

    lip_mask = np.zeros(skin_mask.shape, dtype=np.uint8)
    lip_hull = cv2.convexHull(np.rint(landmarks[_LIP_POINTS]).astype(np.int32))
    cv2.fillConvexPoly(lip_mask, lip_hull, 255)
    lip = cv2.GaussianBlur(lip_mask, (0, 0), max(0.9, image.shape[0] * 0.003))
    tint = lip.astype(np.float32) / 255.0
    tint *= smoothstep(red, 12, 24) * smoothstep(light, 29, 47)
    tint *= 1.0 - smoothstep(light, 73, 89)
    tint *= max(0.0, strengths.warmth_shift)
    red += 30.0 * tint
    yellow += 11.0 * tint

    affected = (skin_mask > 0) | (tint > 0)
    result = image.copy()
    result[affected] = lab_to_rgb(lab)[affected]
    return result


def _apply_vivid_lab(
    lab: NDArray[np.float32], subject_matte: NDArray[np.float32],
) -> NDArray[np.float32]:
    light, red, yellow = lab.transpose(2, 0, 1)
    person = subject_matte
    # Preserve strong warm colors such as signage, and keep skin believable if
    # part of a person falls outside the segmentation matte.
    warm = smoothstep(red, 4, 12) * smoothstep(yellow, 8, 18)
    bright = smoothstep(light, 93, 100)
    background = (1.0 - person) * (1.0 - 0.79 * warm) * (1.0 - 0.4 * bright)
    cool = smoothstep(-yellow, 5, 16) * (1.0 - smoothstep(red, 0, 10))
    cool *= smoothstep(light, 22, 56) * (1.0 - smoothstep(light, 93, 100))
    mapped_light = np.interp(light, _SCENE_LIGHTNESS, _VIVID_LIGHTNESS).astype(np.float32)
    light += (mapped_light - light - 7.5 * cool) * background
    red -= 8.5 * cool * background
    yellow -= 14.5 * cool * background
    skin = warm * (1.0 - smoothstep(red, 24, 39)) * person
    light += 2.35 * skin * (1.0 - smoothstep(light, 78, 96))
    red += 0.65 * skin
    yellow += 0.95 * skin
    return lab


def apply_vivid_grade(image: RGBImage, subject_matte: NDArray[np.float32]) -> RGBImage:
    """Deepen the scene and cooler colors around a softly protected foreground."""
    result = np.empty_like(image)
    for top in range(0, image.shape[0], 192):
        bottom = top + 192
        lab = _apply_vivid_lab(rgb_to_lab(image[top:bottom]), subject_matte[top:bottom])
        result[top:bottom] = lab_to_rgb(lab)
    return result


def apply_vivid_grade_float(
    image: NDArray[np.float32], subject_matte: NDArray[np.float32],
) -> NDArray[np.float32]:
    """The same scene look without an intermediate 8-bit quantization."""
    result = np.empty_like(image)
    for top in range(0, image.shape[0], 192):
        bottom = top + 192
        lab = _apply_vivid_lab(rgb_to_lab_float(image[top:bottom]), subject_matte[top:bottom])
        result[top:bottom] = lab_to_rgb_float(lab)
    return result
