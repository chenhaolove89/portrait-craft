"""Landmark-guided under-eye and backlit-face tonal adjustments."""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_RIGHT_EYE,
)

from portrait_craft.retouch.face import Landmarks, Mask, RGBImage


def _luma(image: RGBImage) -> np.ndarray:
    rgb = image.astype(np.float32) / 255.0
    return rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722


def estimate_background_luma(image: RGBImage) -> float:
    """Estimate scene brightness from a small full-frame thumbnail."""
    height, width = image.shape[:2]
    scale = min(1.0, 256.0 / max(height, width))
    thumbnail = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return float(np.median(_luma(thumbnail)))


def _under_eye_mask(shape: tuple[int, int], landmarks: Landmarks) -> Mask:
    mask = np.zeros(shape, dtype=np.uint8)
    for connections in (FACEMESH_LEFT_EYE, FACEMESH_RIGHT_EYE):
        indices = sorted({index for edge in connections for index in edge})
        points = landmarks[indices]
        x0, y0 = np.min(points, axis=0)
        x1, y1 = np.max(points, axis=0)
        eye_width = max(2.0, float(x1 - x0))
        center = (
            int(round((x0 + x1) / 2.0)),
            int(round(y1 + eye_width * 0.13)),
        )
        axes = (
            max(1, int(round(eye_width * 0.55))),
            max(1, int(round(eye_width * 0.20))),
        )
        eye = np.zeros(shape, dtype=np.uint8)
        cv2.ellipse(eye, center, axes, 0, 0, 360, 255, -1)
        eye[: max(0, int(round(y1))), :] = 0
        eye = cv2.GaussianBlur(eye, (0, 0), max(1.0, eye_width * 0.08))
        mask = cv2.max(mask, eye)
    return mask


def apply_local_lighting(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    under_eye_strength: float,
    face_light_strength: float,
    background_luma: float,
) -> RGBImage:
    """Apply feathered, low-strength gamma lifts without changing facial geometry."""
    if not np.any(skin_mask):
        return image.copy()
    normalized = image.astype(np.float32) / 255.0
    output = normalized.copy()

    if under_eye_strength > 0:
        under_eye = cv2.min(_under_eye_mask(image.shape[:2], landmarks), skin_mask)
        alpha = under_eye.astype(np.float32) / 255.0
        gamma = 1.0 - min(0.12, under_eye_strength * 0.12)
        lifted = np.power(np.clip(output, 0.0, 1.0), gamma)
        output += (lifted - output) * alpha[:, :, None]

    skin = skin_mask > 160
    if face_light_strength > 0 and np.any(skin):
        luma = _luma(image)
        face_luma = float(np.median(luma[skin]))
        contrast_trigger = np.clip((background_luma - face_luma - 0.04) / 0.22, 0.0, 1.0)
        dark_trigger = np.clip((0.46 - face_luma) / 0.28, 0.0, 1.0)
        backlit_weight = float(max(contrast_trigger, dark_trigger * 0.65))
        if backlit_weight > 0:
            gamma = 1.0 - min(0.18, face_light_strength * 0.18 * backlit_weight)
            lifted = np.power(np.clip(output, 0.0, 1.0), gamma)
            shadow_weight = np.clip((0.72 - luma) / 0.55, 0.0, 1.0)
            alpha = skin_mask.astype(np.float32) / 255.0 * shadow_weight
            output += (lifted - output) * alpha[:, :, None]

    changed = skin_mask > 0
    result = image.copy()
    result[changed] = np.rint(np.clip(output[changed] * 255.0, 0, 255)).astype(np.uint8)
    return result
