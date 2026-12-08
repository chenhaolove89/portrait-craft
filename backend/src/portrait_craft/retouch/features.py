"""Conservative, non-geometric facial feature refinements using FaceMesh landmarks."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LEFT_IRIS,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
    FACEMESH_RIGHT_IRIS,
)
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.face import Landmarks, RGBImage
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

EYE_SPECS = (
    (FACEMESH_LEFT_EYE, 473, FACEMESH_LEFT_IRIS),
    (FACEMESH_RIGHT_EYE, 468, FACEMESH_RIGHT_IRIS),
)
BROW_CONNECTIONS = (FACEMESH_LEFT_EYEBROW, FACEMESH_RIGHT_EYEBROW)
LIP_POINTS = sorted({point for edge in FACEMESH_LIPS for point in edge})
_OUTER_LIP_RING = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
)
_INNER_LIP_RING = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95,
)


def _points(landmarks: Landmarks, connections: Iterable[tuple[int, int]]) -> NDArray[np.float32]:
    indices = sorted({point for edge in connections for point in edge})
    return landmarks[indices]


def _region_mask(
    shape: tuple[int, int],
    points: NDArray[np.float32],
    *,
    feather: float = 0.7,
) -> NDArray[np.float32]:
    mask = np.zeros(shape, dtype=np.uint8)
    rounded = np.rint(points).astype(np.int32)
    if len(np.unique(rounded, axis=0)) < 3:
        return mask.astype(np.float32)
    cv2.fillConvexPoly(mask, cv2.convexHull(rounded), 255)
    softened = cv2.GaussianBlur(mask, (0, 0), feather)
    return softened.astype(np.float32) / 255.0


def _mouth_regions(
    shape: tuple[int, int],
    landmarks: Landmarks,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    points = landmarks[LIP_POINTS]
    left, top = np.min(points, axis=0)
    right, bottom = np.max(points, axis=0)
    width, height = float(right - left), float(bottom - top)
    if width < 4 or height < 2:
        lips = _region_mask(shape, points, feather=0.8)
        return lips, np.zeros(shape, dtype=np.float32)

    # Prefer exact Cupid's-bow outer/inner lip contour rings when geometrically valid (real FaceMesh);
    # fall back cleanly to hull + inner ellipse on simplified synthetic landmark tests where lip
    # indices are placed monotonically around a single ellipse.
    outer_pts = np.rint(landmarks[list(_OUTER_LIP_RING)]).astype(np.int32)
    inner_pts = np.rint(landmarks[list(_INNER_LIP_RING)]).astype(np.int32)
    hull_m = np.zeros(shape, dtype=np.uint8)
    hull_pts = np.rint(points).astype(np.int32)
    if len(np.unique(hull_pts, axis=0)) >= 3:
        cv2.fillConvexPoly(hull_m, cv2.convexHull(hull_pts), 255)
    hull_area = int(np.count_nonzero(hull_m))
    outer_m = np.zeros(shape, dtype=np.uint8)
    if len(np.unique(outer_pts, axis=0)) >= 8:
        cv2.fillPoly(outer_m, [outer_pts], 255)
    outer_area = int(np.count_nonzero(outer_m))
    inner_m = np.zeros(shape, dtype=np.uint8)
    if len(np.unique(inner_pts, axis=0)) >= 6:
        cv2.fillPoly(inner_m, [inner_pts], 255)
    inner_area = int(np.count_nonzero(inner_m))

    if hull_area >= 16 and outer_area >= int(hull_area * 0.62) and inner_area <= int(outer_area * 0.60):
        if inner_area < max(4, int(outer_area * 0.04)):
            center = (round((left + right) / 2), round((top + bottom) / 2))
            axes = (max(1, round(width * 0.32)), max(1, round(height * 0.22)))
            cv2.ellipse(inner_m, center, axes, 0, 0, 360, 255, -1)
        lips = cv2.GaussianBlur(outer_m, (0, 0), max(0.65, width * 0.012)).astype(np.float32) / 255.0
        inner_soft = cv2.GaussianBlur(inner_m, (0, 0), 0.55).astype(np.float32) / 255.0
        return np.clip(lips - inner_soft, 0.0, 1.0), inner_soft

    lips = _region_mask(shape, points, feather=0.8)
    inner = np.zeros(shape, dtype=np.uint8)
    center = (round((left + right) / 2), round((top + bottom) / 2))
    axes = (max(1, round(width * 0.32)), max(1, round(height * 0.22)))
    cv2.ellipse(inner, center, axes, 0, 0, 360, 255, -1)
    inner_soft = cv2.GaussianBlur(inner, (0, 0), 0.55).astype(np.float32) / 255.0
    return np.clip(lips - inner_soft, 0.0, 1.0), inner_soft


def apply_facial_features(
    image: RGBImage,
    landmarks: Landmarks,
    strengths: RetouchStrengths,
) -> RGBImage:
    """Refine eyes, teeth, lips and brows without warping facial geometry.

    Color and landmark gates restrict each operation. In particular, eye whites
    exclude the central iris, teeth stay inside the inner mouth, and lip color
    excludes that inner mouth region. Pixels outside every active mask are copied.
    """
    if max(
        strengths.eye_white,
        strengths.teeth_whitening,
        strengths.lip_color,
        strengths.eyebrow_detail,
    ) <= 0:
        return image.copy()

    shape = image.shape[:2]
    lab = rgb_to_lab(image)
    light, red, yellow = lab.transpose(2, 0, 1)
    eye_alpha = np.zeros(shape, dtype=np.float32)
    x = np.arange(shape[1], dtype=np.float32)[None, :]
    y = np.arange(shape[0], dtype=np.float32)[:, None]
    for connections, iris_center_idx, iris_conns in EYE_SPECS:
        points = _points(landmarks, connections)
        left, top = np.min(points, axis=0)
        right, bottom = np.max(points, axis=0)
        width, height = float(right - left), float(bottom - top)
        if width < 4 or height < 2:
            continue
        region = _region_mask(shape, points)
        iris_indices = sorted({pt for edge in iris_conns for pt in edge})
        use_iris_lm = len(landmarks) > max(iris_center_idx, *iris_indices)
        if use_iris_lm:
            ic = landmarks[iris_center_idx]
            ir = float(np.median(np.linalg.norm(landmarks[iris_indices] - ic, axis=1)))
            # Guard against collapsed synthetic iris points sitting outside eye bounds.
            use_iris_lm = (
                ir >= max(1.5, width * 0.10)
                and left - 2.0 <= float(ic[0]) <= right + 2.0
                and top - 2.0 <= float(ic[1]) <= bottom + 2.0
            )
        if use_iris_lm:
            dist_iris = np.hypot(x - float(ic[0]), y - float(ic[1]))
            iris_guard = smoothstep(dist_iris, ir * 1.02, ir * 1.24)
        else:
            dx = (x - (left + right) / 2) / max(2.0, width * 0.24)
            dy = (y - (top + bottom) / 2) / max(2.0, height * 0.65)
            iris_guard = smoothstep(np.sqrt(dx * dx + dy * dy), 0.65, 1.15)
        # Allow backlit / glass-shaded sclera (L* down to ~26) while strictly protecting dark lashes/iris.
        white = region * iris_guard * smoothstep(light, 24.0, 56.0)
        white *= 1.0 - smoothstep(np.abs(red), 8.5, 19.0)
        white *= 1.0 - smoothstep(np.abs(yellow), 10.0, 24.0)
        eye_alpha = np.maximum(eye_alpha, white)
    eye_alpha *= 0.78 * strengths.eye_white

    lip_region, inner_mouth = _mouth_regions(shape, landmarks)
    teeth_alpha = inner_mouth * smoothstep(light, 45, 72)
    teeth_alpha *= 1.0 - smoothstep(red, 14, 26)
    teeth_alpha *= 1.0 - smoothstep(yellow, 24, 42)
    teeth_alpha *= 0.65 * strengths.teeth_whitening

    lip_alpha = lip_region * smoothstep(red, 5, 15)
    lip_alpha *= 1.0 - smoothstep(light, 78, 95)
    lip_alpha *= 0.55 * strengths.lip_color

    # Separate fine lip-crease high frequency so lip color & gloss preserve 100% native lip texture.
    lip_l_low = cv2.GaussianBlur(light, (0, 0), 1.4)
    lip_l_high = light - lip_l_low
    lip_pts = landmarks[LIP_POINTS]
    lip_left, lip_top = np.min(lip_pts, axis=0)
    lip_right, lip_bottom = np.max(lip_pts, axis=0)
    lip_w = max(4.0, float(lip_right - lip_left))
    lip_h = max(2.0, float(lip_bottom - lip_top))
    lip_cx = float((lip_left + lip_right) * 0.5)
    lower_lip_cy = float(lip_top + lip_h * 0.72)
    yy_lip, xx_lip = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    gloss_r2 = ((xx_lip - lip_cx) / max(2.0, lip_w * 0.28)) ** 2 + (
        (yy_lip - lower_lip_cy) / max(1.5, lip_h * 0.22)
    ) ** 2
    lip_gloss = np.exp(-0.5 * gloss_r2 * 2.2).astype(np.float32) * lip_region * smoothstep(lip_l_low, 36.0, 62.0)

    brow_alpha = np.zeros(shape, dtype=np.float32)
    for connections in BROW_CONNECTIONS:
        region = _region_mask(shape, _points(landmarks, connections), feather=0.8)
        brow_alpha = np.maximum(brow_alpha, region)
    brow_alpha *= 1.0 - smoothstep(light, 32, 65)
    brow_alpha *= 0.45 * strengths.eyebrow_detail

    light += np.minimum(20.0, (93.0 - light) * 0.68) * eye_alpha
    red *= 1.0 - 0.58 * eye_alpha
    yellow *= 1.0 - 0.68 * eye_alpha
    light += (96.0 - light) * teeth_alpha
    red *= 1.0 - 0.60 * teeth_alpha
    yellow *= 1.0 - 0.80 * teeth_alpha
    red += 18.5 * lip_alpha
    yellow += 3.6 * lip_alpha
    # Keep lips luminous & hydrated instead of dulling them, with subtle lower-lip plump highlight
    # while restoring 100% of native high-frequency lip crease texture.
    lip_lift = (1.9 * lip_alpha + 5.6 * lip_gloss * strengths.lip_color) * (1.0 - smoothstep(lip_l_low, 72.0, 88.0))
    light[:] = np.where(lip_alpha > 0.0001, np.clip(lip_l_low + lip_lift + lip_l_high, 0.0, 100.0), light)
    brow_detail = light - cv2.GaussianBlur(light, (0, 0), 1.0)
    light += brow_detail * brow_alpha - 2.0 * brow_alpha

    affected = (eye_alpha + teeth_alpha + lip_alpha + brow_alpha) > 0.0001
    result = image.copy()
    converted = lab_to_rgb(lab)
    result[affected] = converted[affected]
    return result
