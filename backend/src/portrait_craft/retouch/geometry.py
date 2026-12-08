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


def face_geometry_strength(strengths: RetouchStrengths) -> float:
    """Return maximum active facial geometry magnitude across all 10 facial reshape controls."""
    return max(
        abs(strengths.eye_size),
        abs(strengths.nose_width),
        abs(strengths.mouth_width),
        strengths.jaw_slim,
        strengths.cheekbone_slim,
        abs(strengths.chin_length),
        abs(strengths.face_scale),
        strengths.smile_lift,
        abs(strengths.hairline_height),
        abs(strengths.eye_distance),
    )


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

    eye_centers: list[tuple[float, float, float, float]] = []
    for connections in EYE_REGIONS:
        indices = sorted({point for edge in connections for point in edge})
        points = shifted_landmarks[indices]
        left, top = np.min(points, axis=0)
        right, bottom = np.max(points, axis=0)
        eye_width = float(right - left)
        eye_height = float(bottom - top)
        if eye_width >= 4 and eye_height >= 2:
            eye_centers.append((float((left + right) / 2.0), float((top + bottom) / 2.0), eye_width, eye_height))
    eye_centers.sort(key=lambda item: item[0])
    eye_y = (
        float(np.mean([c[1] for c in eye_centers]))
        if eye_centers
        else face_top + face_height * 0.36
    )
    lip_points = shifted_landmarks[LIP_POINTS]
    lip_y = float(np.mean(lip_points[:, 1]))
    chin_y = float(shifted_landmarks[152, 1])

    # 1. Overall face scale (positive => subtly smaller face without background distortion)
    if strengths.face_scale != 0:
        scale_val = 1.0 - 0.085 * float(np.clip(strengths.face_scale, -1.0, 1.0))
        r_x = (x_grid - center_x) / (face_width * 0.72)
        r_y = (y_grid - center_y) / (face_height * 0.68)
        r = np.sqrt(r_x * r_x + r_y * r_y)
        weight = (1.0 - smoothstep(r, 0.45, 1.0)) ** 1.5
        inv_factor = 1.0 / (1.0 + (scale_val - 1.0) * weight) - 1.0
        map_x += (x_grid - center_x) * inv_factor
        map_y += (y_grid - center_y) * inv_factor
        local_affected = np.maximum(local_affected, weight)

    # 2. Eye size
    if strengths.eye_size != 0:
        for ecx, ecy, eye_width, eye_height in eye_centers:
            local_affected = _scale_region(
                map_x,
                map_y,
                local_affected,
                center=(ecx, ecy),
                radii=(eye_width * 1.25, max(eye_height * 1.8, eye_width * 0.65)),
                scale_x=1.0 + 0.18 * strengths.eye_size,
                scale_y=1.0 + 0.18 * strengths.eye_size,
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

    # 6. Smile lift (subtle natural corner lift without parting closed lips or exposing fake teeth)
    if strengths.smile_lift > 0:
        left_corner = shifted_landmarks[61]
        right_corner = shifted_landmarks[291]
        mouth_span = max(8.0, float(np.linalg.norm(right_corner - left_corner)))
        lift_px = float(np.clip(strengths.smile_lift, 0.0, 1.0)) * min(face_height * 0.038, mouth_span * 0.14)
        out_px = lift_px * 0.28
        radius_x = mouth_span * 0.30
        radius_y = max(mouth_span * 0.24, face_height * 0.055)
        for idx, corner in enumerate((left_corner, right_corner)):
            cx, cy = float(corner[0]), float(corner[1])
            dx_c = (x_grid - cx) / max(3.0, radius_x)
            dy_c = (y_grid - cy) / max(3.0, radius_y)
            r2 = dx_c * dx_c + dy_c * dy_c
            w = np.clip(1.0 - r2, 0.0, 1.0) ** 2
            # Moving corner upward => sample from lower y (+lift_px)
            map_y += w * lift_px
            # Subtle outward pull away from mouth center
            out_dir = -1.0 if idx == 0 else 1.0
            map_x -= w * out_dir * out_px
            local_affected = np.maximum(local_affected, w)

    # 7. Cheekbone slim (softly tapers zygomatic arches while preserving eye corners & background)
    if strengths.cheekbone_slim > 0:
        r_x = np.abs(x_grid - center_x) / (face_width * 0.5)
        inner_ramp = smoothstep(r_x, 0.42, 0.92)
        outer_decay = 1.0 - smoothstep(r_x, 1.06, 1.42)
        side = inner_ramp * outer_decay

        cheek_top = eye_y + face_height * 0.02
        cheek_mid = eye_y + (lip_y - eye_y) * 0.42
        cheek_bottom = lip_y + face_height * 0.04
        v_up = smoothstep(y_grid, cheek_top, max(cheek_top + 2.0, cheek_mid))
        v_down = 1.0 - smoothstep(y_grid, max(cheek_mid + 2.0, cheek_bottom - face_height * 0.06), cheek_bottom)
        weight = side * v_up * v_down

        scale = 1.0 - 0.125 * float(np.clip(strengths.cheekbone_slim, 0.0, 1.0))
        map_x += (x_grid - center_x) * (1.0 / (1.0 + (scale - 1.0) * weight) - 1.0)
        local_affected = np.maximum(local_affected, weight)

    # 8. Jaw slim
    if strengths.jaw_slim > 0:
        r_x = np.abs(x_grid - center_x) / (face_width * 0.5)
        inner_ramp = smoothstep(r_x, 0.34, 0.90)
        outer_decay = 1.0 - smoothstep(r_x, 1.08, 1.46)
        side = inner_ramp * outer_decay

        jaw_start = eye_y + (lip_y - eye_y) * 0.25
        jaw_mid = eye_y + (lip_y - eye_y) * 0.88
        vertical_up = smoothstep(y_grid, jaw_start, max(jaw_start + 2.0, jaw_mid))
        vertical_down = 1.0 - smoothstep(
            y_grid,
            max(jaw_mid + 2.0, chin_y - face_height * 0.04),
            chin_y + face_height * 0.08,
        )
        weight = side * vertical_up * vertical_down

        scale = 1.0 - 0.165 * float(np.clip(strengths.jaw_slim, 0.0, 1.0))
        map_x += (x_grid - center_x) * (1.0 / (1.0 + (scale - 1.0) * weight) - 1.0)
        local_affected = np.maximum(local_affected, weight)

    # 9. Chin length (-1 shorter chin, +1 longer chin; strictly below lower lip)
    if strengths.chin_length != 0:
        lower_lip_y = float(shifted_landmarks[17, 1])
        chin_x = float(shifted_landmarks[152, 0])
        chin_span = max(face_height * 0.10, chin_y - lower_lip_y)
        r_x = np.abs(x_grid - chin_x) / (face_width * 0.44)
        horiz = 1.0 - smoothstep(r_x, 0.30, 1.05)
        v_top = smoothstep(y_grid, lower_lip_y + chin_span * 0.12, lower_lip_y + chin_span * 0.72)
        v_bot = 1.0 - smoothstep(y_grid, chin_y + chin_span * 0.18, chin_y + chin_span * 0.75)
        weight = horiz * v_top * v_bot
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
