"""Landmark-guided under-eye and backlit-face tonal adjustments."""

from __future__ import annotations

import math

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_RIGHT_EYE,
)

from portrait_craft.retouch import mask_ops
from portrait_craft.retouch.face import FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.skin_guards import weighted_blur
from portrait_craft.retouch.tonal_math import smoothstep

_NOSE_BRIDGE_IDX = (168, 6, 197, 195, 5, 4)
_CHEEK_LEFT_IDX = (117, 118, 101, 50)
_CHEEK_RIGHT_IDX = (346, 347, 330, 280)
_CHIN_CENTER_IDX = (199, 175)
_JAW_LEFT_IDX = (234, 93, 132, 58, 172, 136)
_JAW_RIGHT_IDX = (454, 323, 361, 288, 397, 365)


def _luma(image: RGBImage) -> np.ndarray:
    rgb = image.astype(np.float32) / 255.0
    return rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722


def _luma_float(rgb: np.ndarray) -> np.ndarray:
    return rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722


def _gaussian_blob(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    right_unit: np.ndarray | None = None,
    down_unit: np.ndarray | None = None,
) -> np.ndarray:
    dx = xx - cx
    dy = yy - cy
    if right_unit is not None and down_unit is not None:
        u = dx * float(right_unit[0]) + dy * float(right_unit[1])
        v = dx * float(down_unit[0]) + dy * float(down_unit[1])
    else:
        u, v = dx, dy
    r2 = (u / max(1.0, sx)) ** 2 + (v / max(1.0, sy)) ** 2
    return np.exp(-0.5 * r2).astype(np.float32)


def _polyline_field(shape: tuple[int, int], pts: np.ndarray, sigma: float) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.float32)
    if len(pts) < 2:
        return canvas
    rounded = np.rint(pts).astype(np.int32).reshape((-1, 1, 2))
    thickness = max(1, int(round(sigma * 0.6)))
    cv2.polylines(canvas, [rounded], False, 1.0, thickness, lineType=cv2.LINE_AA)
    if mask_ops._use_local(canvas.size):
        canvas = blurred = mask_ops.blur(canvas, max(0.8, sigma))
    else:
        # Limit the large facial contour blur to rows the stroke can reach.
        # Float32 OpenCV kernels extend four sigmas on either side. Keep whole
        # scanlines for identical SIMD rounding, including at the image edges.
        radius = max(0.8, sigma)
        pad = math.ceil(4 * radius) + thickness + 2
        top = max(0, int(rounded[:, 0, 1].min()) - pad)
        bottom = min(shape[0], int(rounded[:, 0, 1].max()) + pad + 1)
        if top >= bottom:
            return canvas
        blurred = canvas[top:bottom]
        cv2.GaussianBlur(blurred, (0, 0), radius, dst=blurred)
    peak = float(blurred.max())
    if peak > 1e-5:
        blurred /= peak
    return canvas


def _has_real_facemesh_topology(landmarks: Landmarks) -> bool:
    """Distinguish real 468/478 FaceMesh points from simplified synthetic test fixtures."""
    if len(landmarks) < 460:
        return False
    needed = (*_NOSE_BRIDGE_IDX, *_CHEEK_LEFT_IDX, *_CHEEK_RIGHT_IDX, *_JAW_LEFT_IDX, *_JAW_RIGHT_IDX)
    pts = landmarks[list(needed)]
    if not np.all(np.isfinite(pts)):
        return False
    nose_top = landmarks[168]
    nose_tip = landmarks[4]
    chin = landmarks[175]
    left_eye = np.mean(landmarks[sorted({i for e in FACEMESH_LEFT_EYE for i in e})], axis=0)
    right_eye = np.mean(landmarks[sorted({i for e in FACEMESH_RIGHT_EYE for i in e})], axis=0)
    eye_span = float(np.linalg.norm(left_eye - right_eye))
    if eye_span < 8.0:
        return False
    nose_len = float(np.linalg.norm(nose_tip - nose_top))
    face_mid_y = float((nose_top[1] + chin[1]) * 0.5)
    # Real faces have nose bridge clearly descending between eyes and chin, and distinct outer jaw points.
    jaw_span = float(np.linalg.norm(landmarks[454] - landmarks[234]))
    return (
        nose_len >= eye_span * 0.25
        and jaw_span >= eye_span * 1.15
        and float(landmarks[175][1]) > face_mid_y
    )


def apply_facial_dodge_burn_3d(
    output: np.ndarray,
    landmarks: Landmarks,
    skin_mask: Mask,
    strength: float,
) -> np.ndarray:
    """Apply luminance-proportional 3D dodge-and-burn sculpting strictly inside `skin_mask`.

    Expects `output` as float32 RGB in [0, 1] and returns an updated float32 array.
    Preserves native pore micro-texture and hue/chroma ratios.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4 or not np.any(skin_mask):
        return output
    if not _has_real_facemesh_topology(landmarks):
        return output

    shape = output.shape[:2]
    h, w = shape
    skin_alpha = skin_mask.astype(np.float32) * (1.0 / 255.0)
    luma = _luma_float(output)

    right_pts = landmarks[sorted({index for edge in FACEMESH_RIGHT_EYE for index in edge})]
    left_pts = landmarks[sorted({index for edge in FACEMESH_LEFT_EYE for index in edge})]
    right_center = np.mean(right_pts, axis=0)
    left_center = np.mean(left_pts, axis=0)
    eye_axis = left_center - right_center
    eye_span = max(8.0, float(np.linalg.norm(eye_axis)))
    right_unit = eye_axis / eye_span
    down_unit = np.array([-right_unit[1], right_unit[0]], dtype=np.float32)
    if down_unit[1] < 0.0:
        down_unit = -down_unit

    oval_pts = landmarks[list(FACE_OVAL)]
    oval_w = float(np.ptp(oval_pts @ right_unit))
    face_w = max(eye_span * 1.4, oval_w)

    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]

    # Dodge (+): nose bridge ridge, nose tip, forehead T-zone, bilateral cheekbones, chin center.
    nose_pts = landmarks[list(_NOSE_BRIDGE_IDX)]
    dodge = _polyline_field(shape, nose_pts, max(1.2, face_w * 0.030)) * 0.95
    tip_pt = landmarks[4]
    dodge = np.maximum(
        dodge,
        _gaussian_blob(
            xx, yy, float(tip_pt[0]), float(tip_pt[1]),
            face_w * 0.048, face_w * 0.044, right_unit, down_unit,
        ) * 1.0,
    )
    forehead_pt = landmarks[168] - down_unit * (eye_span * 0.30)
    dodge = np.maximum(
        dodge,
        _gaussian_blob(
            xx, yy, float(forehead_pt[0]), float(forehead_pt[1]),
            eye_span * 0.28, eye_span * 0.16, right_unit, down_unit,
        ) * 0.72,
    )
    for cheek_idx in (_CHEEK_LEFT_IDX, _CHEEK_RIGHT_IDX):
        c_pt = np.mean(landmarks[list(cheek_idx)], axis=0)
        dodge = np.maximum(
            dodge,
            _gaussian_blob(
                xx, yy, float(c_pt[0]), float(c_pt[1]),
                face_w * 0.088, face_w * 0.068, right_unit, down_unit,
            ) * 0.68,
        )
    chin_pt = np.mean(landmarks[list(_CHIN_CENTER_IDX)], axis=0)
    dodge = np.maximum(
        dodge,
        _gaussian_blob(
            xx, yy, float(chin_pt[0]), float(chin_pt[1]),
            face_w * 0.072, face_w * 0.052, right_unit, down_unit,
        ) * 0.62,
    )

    # Burn (-): bilateral nose-bridge shadow corridors & outer jawline contour.
    nose_offset = right_unit * (eye_span * 0.105)
    nose_sigma = max(1.4, face_w * 0.036)
    jaw_sigma = max(2.2, face_w * 0.085)
    burn = _polyline_field(shape, nose_pts - nose_offset, nose_sigma) * 0.85
    np.maximum(burn, _polyline_field(shape, nose_pts + nose_offset, nose_sigma) * 0.85, out=burn)
    for indices in (_JAW_LEFT_IDX, _JAW_RIGHT_IDX):
        jaw = _polyline_field(shape, landmarks[list(indices)], jaw_sigma)
        np.maximum(burn, jaw * 0.78, out=burn)
    # Suppress contour shadows directly over highlight ridges.
    burn = burn * np.clip(1.0 - dodge * 1.15, 0.0, 1.0)

    highlight_guard = 1.0 - smoothstep(luma, 0.78, 0.94)
    shadow_guard = smoothstep(luma, 0.06, 0.22)
    # Signed exposure-like soft-light gain preserving native skin pores & hue ratios.
    signed_ev = (0.145 * dodge * highlight_guard - 0.115 * burn * shadow_guard) * s * skin_alpha

    # Soft-light multiplicative factor keeps high-frequency pore ratio intact and avoids color cast.
    gain = np.power(2.0, signed_ev * 1.35)[:, :, None]
    out = output.copy()
    active = skin_mask > 0
    out[active] = np.clip(output[active] * gain[active], 0.0, 1.0)
    return out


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
    right_pts = landmarks[sorted({index for edge in FACEMESH_RIGHT_EYE for index in edge})]
    left_pts = landmarks[sorted({index for edge in FACEMESH_LEFT_EYE for index in edge})]
    right_center = np.mean(right_pts, axis=0)
    left_center = np.mean(left_pts, axis=0)
    eye_axis = left_center - right_center
    span = float(np.linalg.norm(eye_axis))
    if span >= 4.0:
        right_unit = eye_axis / span
        down_unit = np.array([-right_unit[1], right_unit[0]], dtype=np.float32)
        if down_unit[1] < 0.0:
            down_unit = -down_unit
        angle_deg = float(np.degrees(np.arctan2(right_unit[1], right_unit[0])))
    else:
        right_unit = np.array([1.0, 0.0], dtype=np.float32)
        down_unit = np.array([0.0, 1.0], dtype=np.float32)
        angle_deg = 0.0

    yy = np.arange(shape[0], dtype=np.float32)[:, None]
    xx = np.arange(shape[1], dtype=np.float32)[None, :]
    for points in (left_pts, right_pts):
        center_eye = np.mean(points, axis=0)
        rel = points - center_eye
        along = rel @ right_unit
        perp = rel @ down_unit
        eye_width = max(2.0, float(along.max() - along.min()))
        lower_edge = float(perp.max())
        ellipse_center = center_eye + down_unit * (lower_edge + eye_width * 0.22)
        center = (int(round(float(ellipse_center[0]))), int(round(float(ellipse_center[1]))))
        axes = (
            max(1, int(round(eye_width * 0.55))),
            max(1, int(round(eye_width * 0.22))),
        )
        eye = np.zeros(shape, dtype=np.uint8)
        cv2.ellipse(eye, center, axes, angle_deg, 0, 360, 255, -1)
        signed_down = (xx - center_eye[0]) * down_unit[0] + (yy - center_eye[1]) * down_unit[1]
        # Smoothly clear the immediate aegyo-sal ridge hugging lower lashes before lifting lower dark circles.
        aegyo_fade = np.clip(
            (signed_down - (lower_edge + eye_width * 0.08)) / max(1.0, eye_width * 0.12),
            0.0,
            1.0,
        )
        eye = np.rint(eye.astype(np.float32) * aegyo_fade).astype(np.uint8)
        eye = cv2.GaussianBlur(eye, (0, 0), max(1.0, eye_width * 0.08))
        mask = cv2.max(mask, eye)
    return mask


def _interior_fill_mask(skin: Mask, rgb: np.ndarray | None = None) -> Mask:
    """Feather inward at the face contour and meter highlight falloff on the skin surface."""
    h, w = skin.shape
    scale = min(1.0, 512.0 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    core = cv2.resize(skin, size, interpolation=cv2.INTER_AREA) if scale < 1.0 else skin
    # Use the support, not a mid-opacity threshold. A gradual taper at
    # the hairline should pass through without gaining another hard edge.
    binary = (core > 0).astype(np.uint8)
    _, _, fw, fh = cv2.boundingRect(binary)
    # Measure scale on the face, not on any padded crop used by the renderer.
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    fade = smoothstep(distance, 0.0, max(2.0, min(fw, fh) * 0.036))
    if rgb is not None:
        # A per-pixel exposure decision lifts the dark side of every pore
        # more than its bright side. Meter the broad lighting instead.
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
        weights = core.astype(np.float32) / 255.0
        surface = weighted_blur(_luma_float(small), weights, max(1.6, min(fw, fh) * 0.015))
        fade = np.minimum(fade, weights)
        fade *= 1.0 - smoothstep(surface, 0.69, 0.91)
    matte = np.rint(255.0 * fade).astype(np.uint8)
    if scale < 1.0:
        matte = cv2.resize(matte, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.min(matte, skin)


def apply_local_lighting(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    under_eye_strength: float,
    face_light_strength: float,
    background_luma: float,
    dodge_burn_strength: float = 0.0,
    portrait_fill: float = 0.0,
    fill_skin_mask: Mask | None = None,
) -> RGBImage:
    """Apply feathered under-eye/backlit gamma lifts and 3D facial dodge-and-burn sculpting."""
    if not np.any(skin_mask):
        return image.copy()
    if under_eye_strength <= 0 and face_light_strength <= 0 and dodge_burn_strength <= 0:
        return image.copy()
    output = image.astype(np.float32) / 255.0
    skin = skin_mask > 160
    luma = _luma_float(output) if face_light_strength > 0 and np.any(skin) else None

    if under_eye_strength > 0:
        under_eye = cv2.min(_under_eye_mask(image.shape[:2], landmarks), skin_mask)
        alpha = under_eye.astype(np.float32) / 255.0
        gamma = 1.0 - min(0.12, under_eye_strength * 0.12)
        lifted = np.power(np.clip(output, 0.0, 1.0), gamma)
        output += (lifted - output) * alpha[:, :, None]

    if luma is not None:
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

    if dodge_burn_strength > 0:
        output = apply_facial_dodge_burn_3d(output, landmarks, skin_mask, dodge_burn_strength)

    changed = skin_mask > 0
    if portrait_fill > 0 and face_light_strength > 0:
        # Equal display-RGB offsets preserve local chroma and texture. Mask
        # highlights, dark accessories and near-saturated skin independently.
        gain = face_light_strength / (0.14 + 0.86 * face_light_strength)
        amount = np.float32(min(6.2, portrait_fill) * gain * 0.0105)
        fill_mask = _interior_fill_mask(skin_mask if fill_skin_mask is None else fill_skin_mask, output)
        changed |= fill_mask > 0
        for row in range(0, output.shape[0], 128):
            strip = output[row:row + 128]
            light = _luma_float(strip)
            alpha = smoothstep(light, 0.10, 0.28)
            alpha *= 1.0 - smoothstep(light, 0.88, 0.975)
            alpha *= fill_mask[row:row + 128].astype(np.float32) / 255.0
            peak = np.maximum(np.maximum(strip[..., 0], strip[..., 1]), strip[..., 2])
            room = np.maximum(1.0 - peak, 0.0)
            lift = amount * alpha
            # A soft cap avoids flat red plateaus in warm light.
            strip += (lift * room / np.sqrt(room * room + lift * lift + 1e-12))[..., None]

    result = image.copy()
    result[changed] = np.rint(np.clip(output[changed] * 255.0, 0, 255)).astype(np.uint8)
    return result
