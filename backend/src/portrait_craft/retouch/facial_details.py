"""Conservative landmark-guided flyaway, teeth, and catchlight refinements."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_IRIS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_IRIS,
)

from portrait_craft.retouch.face import FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.inpaint import texture_preserving_inpaint

HAIRLINE: tuple[int, ...] = (162, 21, 54, 103, 67, 109, 10, 338, 297, 332)
MOUTH_INNER: tuple[int, ...] = (
    78,
    191,
    80,
    81,
    82,
    13,
    312,
    311,
    310,
    415,
    308,
    324,
    318,
    402,
    317,
    14,
    87,
    178,
    88,
    95,
)
LEFT_IRIS_CENTER = 473
RIGHT_IRIS_CENTER = 468


@dataclass(slots=True)
class FacialDetailResult:
    image: RGBImage
    mask: Mask
    candidates: int


def _empty_result(image: RGBImage) -> FacialDetailResult:
    return FacialDetailResult(
        image=image.copy(),
        mask=np.zeros(image.shape[:2], dtype=np.uint8),
        candidates=0,
    )


def _line_kernel(length: int, angle: float) -> np.ndarray:
    kernel = np.zeros((length, length), dtype=np.uint8)
    center = (length - 1) / 2
    radius = center
    radians = np.deg2rad(angle)
    dx = round(np.cos(radians) * radius)
    dy = round(np.sin(radians) * radius)
    cv2.line(
        kernel,
        (round(center - dx), round(center - dy)),
        (round(center + dx), round(center + dy)),
        1,
        1,
    )
    return kernel


def _elongated_components(
    candidates: Mask,
    *,
    min_length: float,
    max_width: float,
) -> tuple[Mask, int]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    selected = np.zeros_like(candidates)
    accepted = 0
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 4:
            continue
        ys, xs = np.nonzero(labels == label)
        points = np.column_stack((xs, ys)).astype(np.float32)
        points -= points.mean(axis=0)
        covariance = points.T @ points / max(1, len(points))
        eigenvalues = np.linalg.eigvalsh(covariance)
        short_axis = 4 * np.sqrt(max(0.0, float(eigenvalues[0])))
        long_axis = 4 * np.sqrt(max(0.0, float(eigenvalues[1])))
        if long_axis < min_length or long_axis < max(2.5, short_axis * 2.8):
            continue
        if short_axis > max_width:
            continue
        selected[labels == label] = 255
        accepted += 1
    return selected, accepted


def remove_flyaways(
    image: RGBImage,
    landmarks: Landmarks,
    *,
    enabled: bool,
    strength: float,
    edit_mask: Callable[[Mask], Mask] | None = None,
) -> FacialDetailResult:
    """Inpaint only thin dark ridges inside a narrow upper-hairline band."""
    if not enabled or strength <= 0 or len(landmarks) < max(FACE_OVAL) + 1:
        return _empty_result(image)

    height, width = image.shape[:2]
    points = np.asarray(landmarks, dtype=np.float32)
    oval_points = np.rint(points[list(FACE_OVAL)]).astype(np.int32)
    x, y, face_width, face_height = cv2.boundingRect(oval_points)
    if face_width < 24 or face_height < 24:
        return _empty_result(image)

    oval = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(oval, [oval_points], 255)
    guard_size = max(1, round(face_height * 0.004))
    guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (guard_size * 2 + 1,) * 2)
    protected_interior = cv2.erode(oval, guard)

    roi = np.zeros((height, width), dtype=np.uint8)
    hairline = np.rint(points[list(HAIRLINE)]).astype(np.int32)
    band = max(2, round(face_height * 0.038))
    cv2.polylines(roi, [hairline], False, 255, band, cv2.LINE_AA)
    eyebrow_y = float(np.mean(points[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300], 1]))
    protected_interior[round(eyebrow_y) :, :] = 0
    roi[round(eyebrow_y) :, :] = 0
    roi = cv2.bitwise_and(roi, protected_interior)
    if edit_mask is None and not np.any(roi):
        return _empty_result(image)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    line_length = int(np.clip(round(face_width * 0.09), 7, 31))
    if line_length % 2 == 0:
        line_length += 1
    response = np.zeros_like(gray)
    for angle in range(0, 180, 30):
        closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, _line_kernel(line_length, angle))
        response = np.maximum(response, cv2.subtract(closed, gray))

    local_background = cv2.GaussianBlur(gray, (0, 0), max(1.0, line_length / 3))
    dark_ridges = cv2.subtract(local_background, gray)
    roi_pixels = gray[roi > 0]
    skin_ceiling = (
        float(np.clip(np.percentile(roi_pixels, 75) - 10.0, 140.0, 210.0))
        if roi_pixels.size >= 16
        else 185.0
    )
    candidates = np.where(
        (roi > 0) & (response >= 12) & (dark_ridges >= 8) & (gray < skin_ceiling),
        255,
        0,
    ).astype(np.uint8)
    selected, accepted = _elongated_components(
        candidates,
        min_length=max(5.0, face_width * 0.035),
        max_width=max(2.0, face_height * 0.016),
    )
    if accepted == 0 and edit_mask is None:
        return _empty_result(image)

    radius = max(1, round(face_height * 0.003))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    inpaint_mask = cv2.bitwise_and(cv2.dilate(selected, kernel), roi)
    soft_mask = cv2.GaussianBlur(inpaint_mask, (0, 0), max(0.45, radius * 0.45))
    soft_mask = cv2.bitwise_and(soft_mask, roi)
    if edit_mask is not None:
        soft_mask = cv2.bitwise_and(edit_mask(soft_mask), protected_interior)
        inpaint_mask = (soft_mask >= 16).astype(np.uint8) * 255
    if not np.any(inpaint_mask):
        return _empty_result(image)

    repaired = texture_preserving_inpaint(
        image,
        inpaint_mask,
        max(2.0, face_height * 0.006),
        reference_mask=protected_interior,
    )
    # Never let inpainting drag adjacent dark bangs/hair onto bright skin.
    repaired = np.maximum(image, repaired)
    alpha = (soft_mask.astype(np.float32) / 255.0 * min(1.0, strength))[:, :, None]
    blended = image.astype(np.float32) * (1.0 - alpha) + repaired.astype(np.float32) * alpha
    output = image.copy()
    changed = soft_mask > 0
    output[changed] = np.rint(np.clip(blended[changed], 0, 255)).astype(np.uint8)
    return FacialDetailResult(image=output, mask=soft_mask, candidates=max(1, accepted))


def _mouth_mask(shape: tuple[int, ...], landmarks: Landmarks) -> tuple[Mask, float, float]:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    inner = np.rint(landmarks[list(MOUTH_INNER)]).astype(np.int32)
    hull = cv2.convexHull(inner)
    cv2.fillConvexPoly(mask, hull, 255)
    x, y, width, height = cv2.boundingRect(hull)
    del x, y
    mouth_width = float(np.linalg.norm(landmarks[61] - landmarks[291]))
    return mask, mouth_width, float(height)


def whiten_teeth(
    image: RGBImage,
    landmarks: Landmarks,
    *,
    enabled: bool,
    strength: float,
) -> FacialDetailResult:
    """Lift and desaturate visible tooth-colored pixels without touching closed mouths."""
    if not enabled or strength <= 0 or len(landmarks) < 309:
        return _empty_result(image)
    mouth, mouth_width, mouth_height = _mouth_mask(image.shape, landmarks)
    if mouth_width < 8 or mouth_height < max(2.0, mouth_width * 0.055) or not np.any(mouth):
        return _empty_result(image)

    pixels = image.astype(np.float32)
    red, green, blue = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    neutral = saturation <= 48
    yellow_hue = (hue >= 4) & (hue <= 42) & (saturation <= 150)
    tooth_colors = (
        (value >= 80)
        & (neutral | yellow_hue)
        & (green >= red * 0.78)
        & (blue >= red * 0.45)
        & (blue <= green * 1.10)
        & (red >= green * 0.88)
    )
    candidates = np.where((mouth > 0) & tooth_colors, 255, 0).astype(np.uint8)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    cleaned = np.zeros_like(candidates)
    min_component = max(3, round(cv2.countNonZero(mouth) * 0.008))
    for label in range(1, component_count):
        if stats[label, cv2.CC_STAT_AREA] >= min_component:
            cleaned[labels == label] = 255
    if cv2.countNonZero(cleaned) < max(20, round(mouth_width * 0.30)):
        return _empty_result(image)

    inner_guard = cv2.erode(mouth, np.ones((3, 3), dtype=np.uint8))
    cleaned = cv2.bitwise_and(cleaned, inner_guard)
    if not np.any(cleaned):
        return _empty_result(image)
    soft_mask = cv2.GaussianBlur(cleaned, (0, 0), 0.55)
    soft_mask = cv2.bitwise_and(soft_mask, mouth)
    soft_mask[~tooth_colors] = 0
    alpha = soft_mask.astype(np.float32) / 255.0

    edited_hsv = hsv.copy()
    original_value = value.astype(np.float32)
    hue = hsv[:, :, 0].astype(np.float32)
    yellow_weight = ((hue >= 4) & (hue <= 42)).astype(np.float32)
    yellow_weight *= np.clip((saturation.astype(np.float32) - 12) / 90.0, 0.0, 1.0)
    saturation_delta = strength * 22.0 * yellow_weight * alpha
    value_delta = strength * (6.0 + 6.0 * (1.0 - original_value / 255.0)) * alpha
    value_delta = np.minimum(value_delta, np.maximum(0.0, 238.0 - original_value))
    edited_hsv[:, :, 1] = np.rint(
        np.clip(saturation.astype(np.float32) - saturation_delta, 0, 255)
    ).astype(np.uint8)
    edited_hsv[:, :, 2] = np.rint(np.clip(original_value + value_delta, 0, 255)).astype(np.uint8)
    edited = cv2.cvtColor(edited_hsv, cv2.COLOR_HSV2RGB)

    output = image.copy()
    changed = soft_mask > 0
    output[changed] = edited[changed]
    return FacialDetailResult(image=output, mask=soft_mask, candidates=1)


def _iris_disk(
    shape: tuple[int, ...],
    landmarks: Landmarks,
    center_index: int,
    iris_connections: set[tuple[int, int]],
    eye_connections: set[tuple[int, int]],
) -> tuple[Mask, tuple[int, int], int] | None:
    eye_indices = sorted({index for edge in eye_connections for index in edge})
    eye_hull = cv2.convexHull(np.rint(landmarks[eye_indices]).astype(np.int32))
    eye_mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(eye_mask, eye_hull, 255)
    if not np.any(eye_mask):
        return None

    iris_indices = sorted({index for edge in iris_connections for index in edge})
    if len(landmarks) > max(center_index, *iris_indices):
        center = landmarks[center_index]
        ring = landmarks[iris_indices]
        radius = float(np.median(np.linalg.norm(ring - center, axis=1)))
    else:
        x, y, width, height = cv2.boundingRect(eye_hull)
        center = np.array([x + width / 2, y + height / 2], dtype=np.float32)
        radius = min(width, height) * 0.32
    radius = max(1.5, radius)
    center_xy = np.rint(center).astype(int)
    iris = np.zeros_like(eye_mask)
    cv2.circle(iris, tuple(center_xy), max(2, round(radius * 1.05)), 255, -1, cv2.LINE_AA)
    iris = cv2.bitwise_and(iris, eye_mask)
    if not np.any(iris):
        return None
    return iris, (int(center_xy[0]), int(center_xy[1])), round(radius)


def enhance_catchlights(
    image: RGBImage,
    landmarks: Landmarks,
    *,
    enabled: bool,
    strength: float,
) -> FacialDetailResult:
    """Add small positive-only luminance detail inside existing iris/pupil regions."""
    if not enabled or strength <= 0:
        return _empty_result(image)
    specifications = (
        (LEFT_IRIS_CENTER, FACEMESH_LEFT_IRIS, FACEMESH_LEFT_EYE),
        (RIGHT_IRIS_CENTER, FACEMESH_RIGHT_IRIS, FACEMESH_RIGHT_EYE),
    )
    regions = [
        region
        for specification in specifications
        if (region := _iris_disk(image.shape, landmarks, *specification)) is not None
    ]
    if not regions:
        return _empty_result(image)

    luma = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    enhanced_luma = luma.copy()
    combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    affected = 0
    for iris, _, radius in regions:
        local_mean = cv2.GaussianBlur(luma, (0, 0), max(0.8, radius * 0.42))
        positive_detail = np.maximum(0.0, luma - local_mean)
        soft_iris = cv2.GaussianBlur(iris, (0, 0), max(0.45, radius * 0.16))
        soft_iris = cv2.bitwise_and(soft_iris, iris)
        alpha = soft_iris.astype(np.float32) / 255.0
        lift = strength * (7.0 * (1.0 - luma / 255.0) + positive_detail * 0.16)
        lift = np.minimum(lift * alpha, np.maximum(0.0, 244.0 - luma))
        enhanced_luma += lift
        combined_mask = cv2.max(combined_mask, soft_iris)
        affected += 1

    scale = enhanced_luma / np.maximum(luma, 1.0)
    output = image.copy()
    changed = combined_mask > 0
    adjusted = np.clip(image.astype(np.float32) * scale[:, :, None], 0, 255)
    output[changed] = np.rint(adjusted[changed]).astype(np.uint8)
    return FacialDetailResult(image=output, mask=combined_mask, candidates=affected)
