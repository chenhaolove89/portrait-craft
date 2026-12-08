"""Opt-in, bounded local face geometry using a single inverse-warp remap."""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import FACEMESH_LIPS
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.face import EYE_REGIONS, FACE_OVAL, Landmarks, RGBImage
from portrait_craft.retouch.tonal_math import smoothstep

LIP_POINTS = sorted({point for edge in FACEMESH_LIPS for point in edge})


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


def accumulate_face_reshape_displacement(
    dx: NDArray[np.float32],
    dy: NDArray[np.float32],
    affected: NDArray[np.float32],
    landmarks: Landmarks,
    strengths: RetouchStrengths,
    *,
    offset: tuple[int, int] = (0, 0),
) -> None:
    """Accumulate bounded local face geometry relative inverse displacements (dx, dy) in-place."""
    geometry = max(
        abs(strengths.eye_size),
        abs(strengths.nose_width),
        abs(strengths.mouth_width),
        strengths.jaw_slim,
    )
    if not strengths.allow_face_reshape or geometry <= 0:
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

    if strengths.eye_size != 0:
        for connections in EYE_REGIONS:
            indices = sorted({point for edge in connections for point in edge})
            points = shifted_landmarks[indices]
            left, top = np.min(points, axis=0)
            right, bottom = np.max(points, axis=0)
            eye_width = float(right - left)
            eye_height = float(bottom - top)
            if eye_width < 4 or eye_height < 2:
                continue
            local_affected = _scale_region(
                map_x,
                map_y,
                local_affected,
                center=(float((left + right) / 2), float((top + bottom) / 2)),
                radii=(eye_width * 1.25, max(eye_height * 1.8, eye_width * 0.65)),
                scale_x=1.0 + 0.18 * strengths.eye_size,
                scale_y=1.0 + 0.18 * strengths.eye_size,
            )

    if strengths.nose_width != 0:
        nose_center_x = float((shifted_landmarks[98, 0] + shifted_landmarks[327, 0]) / 2)
        nose_center_y = float((shifted_landmarks[1, 1] + shifted_landmarks[2, 1]) / 2)
        nose_width = max(face_width * 0.12, float(abs(shifted_landmarks[327, 0] - shifted_landmarks[98, 0])))
        local_affected = _scale_region(
            map_x,
            map_y,
            local_affected,
            center=(nose_center_x, nose_center_y),
            radii=(nose_width * 1.4, face_height * 0.18),
            scale_x=1.0 + 0.16 * strengths.nose_width,
        )

    if strengths.mouth_width != 0:
        points = shifted_landmarks[LIP_POINTS]
        left, top = np.min(points, axis=0)
        right, bottom = np.max(points, axis=0)
        mouth_width = float(right - left)
        mouth_height = float(bottom - top)
        if mouth_width >= 4 and mouth_height >= 2:
            local_affected = _scale_region(
                map_x,
                map_y,
                local_affected,
                center=(float((left + right) / 2), float((top + bottom) / 2)),
                radii=(mouth_width * 1.35, max(mouth_height * 1.8, face_height * 0.08)),
                scale_x=1.0 + 0.18 * strengths.mouth_width,
            )

    if strengths.jaw_slim > 0:
        eye_ys = [
            float(np.mean(shifted_landmarks[sorted({pt for e in reg for pt in e}), 1]))
            for reg in EYE_REGIONS
        ]
        eye_y = float(np.mean(eye_ys))
        lip_y = float(np.mean(shifted_landmarks[LIP_POINTS, 1]))
        chin_y = float(shifted_landmarks[152, 1])
        center_x = float((face_left + face_right) / 2)
        x = np.arange(width, dtype=np.float32)[None, :]
        y = np.arange(height, dtype=np.float32)[:, None]

        # Span masseter-to-jawline contour smoothly and decay cleanly outside facial edges
        # so hair and architectural background lines stay completely straight.
        r_x = np.abs(x - center_x) / (face_width * 0.5)
        inner_ramp = smoothstep(r_x, 0.34, 0.90)
        outer_decay = 1.0 - smoothstep(r_x, 1.08, 1.46)
        side = inner_ramp * outer_decay

        jaw_start = eye_y + (lip_y - eye_y) * 0.25
        jaw_mid = eye_y + (lip_y - eye_y) * 0.88
        vertical_up = smoothstep(y, jaw_start, max(jaw_start + 2.0, jaw_mid))
        vertical_down = 1.0 - smoothstep(y, max(jaw_mid + 2.0, chin_y - face_height * 0.04), chin_y + face_height * 0.08)
        weight = side * vertical_up * vertical_down

        scale = 1.0 - 0.165 * float(np.clip(strengths.jaw_slim, 0.0, 1.0))
        map_x += (x - center_x) * (1.0 / (1.0 + (scale - 1.0) * weight) - 1.0)
        local_affected = np.maximum(local_affected, weight)

    base_x, base_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    dx += map_x - base_x
    dy += map_y - base_y
    np.maximum(affected, local_affected, out=affected)


def apply_face_reshape(
    image: RGBImage,
    landmarks: Landmarks,
    strengths: RetouchStrengths,
) -> RGBImage:
    """Apply explicit local geometry without generative synthesis or global warping."""
    geometry = max(
        abs(strengths.eye_size),
        abs(strengths.nose_width),
        abs(strengths.mouth_width),
        strengths.jaw_slim,
    )
    if not strengths.allow_face_reshape or geometry <= 0:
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
