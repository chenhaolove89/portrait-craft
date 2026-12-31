"""Foreground-aware grading and face-specific light for Vivid Portrait."""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYEBROW,
)
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.face import EYE_REGIONS, FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.tonal_math import (
    lab_to_rgb,
    lab_to_rgb_float,
    rgb_to_lab,
    rgb_to_lab_float,
    smoothstep,
)

_LIP_POINTS = sorted({point for edge in FACEMESH_LIPS for point in edge})
_SCENE_LIGHTNESS = (0, 12, 28, 44, 60, 78, 91, 100)
_VIVID_BASE_LIGHTNESS = (0, 11, 26, 41, 55, 72, 85, 97)


def vivid_skin_mask(image: RGBImage, skin_mask: Mask, landmarks: Landmarks) -> Mask:
    """Reduce corrections near the eyes and on cool or reflective features."""
    lab = rgb_to_lab(image)
    light, red, yellow = lab.transpose(2, 0, 1)
    core = skin_mask > 180
    if np.any(core):
        skin_l_med = float(np.median(light[core]))
        # Adapt the dark-hair/shadow floor for darker skin tones and backlit portraits
        # while still rejecting very dark bangs and eyebrows.
        low_l = float(np.clip(skin_l_med - 24.0, 14.0, 27.0))
        high_l = float(np.clip(low_l + 19.0, 32.0, 46.0))
    else:
        low_l, high_l = 27.0, 46.0
    skin_color = smoothstep(light, low_l, high_l)
    # Cool outdoor-shade skin keeps warm a* while b* can dip slightly negative;
    # still reject neutral gray/white glare and strongly cool blue reflections.
    skin_color *= smoothstep(red, 0.5, 4.0) * smoothstep(yellow, -10.0, -3.5)
    skin_color *= 1.0 - smoothstep(light, 86, 97)
    feathered_color = cv2.GaussianBlur(skin_color, (0, 0), max(1.0, image.shape[0] * 0.015))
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


def _vivid_face_light_alpha(
    skin_mask: Mask,
    landmarks: Landmarks,
    light: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Reconstruct a smooth face-lighting envelope across eyebrow polygons."""
    if not np.any(skin_mask):
        return np.zeros(skin_mask.shape, dtype=np.float32)
    _, _, _, face_h = cv2.boundingRect(np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32))
    face_h = max(face_h, 1)
    brow_mask = np.zeros(skin_mask.shape, dtype=np.uint8)
    for connections in (FACEMESH_LEFT_EYEBROW, FACEMESH_RIGHT_EYEBROW):
        indices = sorted({point for edge in connections for point in edge})
        hull = cv2.convexHull(np.rint(landmarks[indices]).astype(np.int32))
        cv2.fillConvexPoly(brow_mask, hull, 255)
    pad = max(2, round(face_h * 0.018))
    brow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
    brow_region = cv2.dilate(brow_mask, brow_kernel)
    inpainted_mask = cv2.inpaint(
        skin_mask,
        brow_region,
        max(3.0, face_h * 0.015),
        cv2.INPAINT_TELEA,
    )
    light_alpha = (
        cv2.GaussianBlur(inpainted_mask, (0, 0), max(2.0, face_h * 0.016)).astype(np.float32)
        / 255.0
    )

    eye_exclusion = np.zeros(skin_mask.shape, dtype=np.uint8)
    for connections in EYE_REGIONS:
        indices = sorted({point for edge in connections for point in edge})
        hull = cv2.convexHull(np.rint(landmarks[indices]).astype(np.int32))
        cv2.fillConvexPoly(eye_exclusion, hull, 255)
    eye_soft = (
        cv2.GaussianBlur(eye_exclusion, (0, 0), max(1.0, face_h * 0.008)).astype(np.float32)
        / 255.0
    )
    eye_guard = np.where(eye_exclusion > 0, 0.0, 1.0 - eye_soft)

    # Keep dark eyebrow hairs and extended brow-tail makeup crisp instead of lifting them into gray haze.
    reliable_skin = skin_mask > 148
    skin_l_med = float(np.median(light[reliable_skin])) if np.any(reliable_skin) else 62.0
    brow_zone = brow_region.copy()
    if len(landmarks) >= 301:
        r_brow = landmarks[sorted({p for e in FACEMESH_RIGHT_EYEBROW for p in e})]
        l_brow = landmarks[sorted({p for e in FACEMESH_LEFT_EYEBROW for p in e})]
        axis = np.mean(l_brow, axis=0) - np.mean(r_brow, axis=0)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm >= 4.0:
            right_u = axis / axis_norm
            down_u = np.array([-right_u[1], right_u[0]], dtype=np.float32)
            if down_u[1] < 0.0:
                down_u = -down_u
            tail_w = max(2, round(face_h * 0.030))
            for pts, out_sign in ((r_brow, -1.0), (l_brow, 1.0)):
                proj = (pts - np.mean(pts, axis=0)) @ right_u
                b_span = max(4.0, float(proj.max() - proj.min()))
                outer_pt = pts[int(np.argmin(proj))] if out_sign < 0.0 else pts[int(np.argmax(proj))]
                tail_end = outer_pt + right_u * (out_sign * b_span * 0.45) + down_u * (b_span * 0.16)
                cv2.line(
                    brow_zone,
                    (int(round(float(outer_pt[0]))), int(round(float(outer_pt[1])))),
                    (int(round(float(tail_end[0]))), int(round(float(tail_end[1])))),
                    255,
                    tail_w,
                    cv2.LINE_AA,
                )
    brow_zone_soft = (
        cv2.GaussianBlur(brow_zone, (0, 0), max(1.0, face_h * 0.010)).astype(np.float32) / 255.0
    )
    dark_brow_hair = smoothstep(skin_l_med - light, 6.0, 16.0)
    brow_guard = 1.0 - 0.92 * brow_zone_soft * dark_brow_hair

    return light_alpha * eye_guard * brow_guard * smoothstep(light, 20, 36)


def apply_vivid_face_light(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    strengths: RetouchStrengths,
) -> RGBImage:
    """Lift each face according to its own skin exposure and retain highlight detail."""
    lab = rgb_to_lab(image)
    light, red, yellow = lab.transpose(2, 0, 1)
    alpha = _vivid_face_light_alpha(skin_mask, landmarks, light)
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

    affected = (alpha > 0) | (tint > 0)
    result = image.copy()
    result[affected] = lab_to_rgb(lab)[affected]
    if strengths.dodge_burn > 0 and np.any(skin_mask):
        from portrait_craft.retouch.lighting import apply_facial_dodge_burn_3d

        sculpted_f = apply_facial_dodge_burn_3d(
            result.astype(np.float32) * (1.0 / 255.0),
            landmarks,
            skin_mask,
            strengths.dodge_burn * 0.70,
        )
        changed = skin_mask > 0
        result[changed] = np.rint(np.clip(sculpted_f[changed] * 255.0, 0.0, 255.0)).astype(np.uint8)
    return result


def _apply_vivid_lab(
    lab: NDArray[np.float32], subject_matte: NDArray[np.float32],
) -> NDArray[np.float32]:
    light, red, yellow = lab.transpose(2, 0, 1)
    person = subject_matte
    chroma = np.hypot(red, yellow)
    rel_sat = chroma / np.maximum(light, np.float32(28.0))

    # Preserve warm signage/foliage accents, sunlit highlights, and shaded neutral-white surfaces
    # (e.g. white storefronts/signage illuminated by cool blue sky bounce) so white signs stay white.
    warm = smoothstep(red, 4, 12) * smoothstep(yellow, 8, 18)
    bright = smoothstep(light, 93, 100)
    neutral_white = smoothstep(light, 56.0, 75.0) * (1.0 - smoothstep(chroma, 12.5, 20.0))
    background = (
        (1.0 - person)
        * (1.0 - 0.79 * warm)
        * (1.0 - 0.45 * bright)
        * (1.0 - 0.88 * neutral_white)
    )

    # Require genuine blue/cyan sky chroma & relative saturation before applying cool deepening,
    # and roll off smoothly on already-saturated skies to avoid painted teal clipping & branch halos.
    cool_hue = smoothstep(-yellow, 6.0, 16.0) * (1.0 - smoothstep(red, -1.0, 8.0))
    cool_chroma_gate = smoothstep(chroma, 14.0, 21.5) * smoothstep(rel_sat, 0.17, 0.255)
    chroma_headroom = 1.0 - 0.76 * smoothstep(chroma, 27.0, 44.0)
    sky_l_headroom = 0.35 + 0.65 * smoothstep(light, 46.0, 76.0)
    cool = (
        cool_hue
        * cool_chroma_gate
        * smoothstep(light, 24.0, 54.0)
        * (1.0 - smoothstep(light, 94.0, 100.0))
    )

    mapped_light = np.interp(light, _SCENE_LIGHTNESS, _VIVID_BASE_LIGHTNESS).astype(np.float32)
    sky_depth = (5.0 + 13.5 * chroma_headroom) * sky_l_headroom * cool
    light += (mapped_light - light - sky_depth) * background
    red -= 4.2 * cool * chroma_headroom * background
    yellow -= 13.5 * cool * chroma_headroom * background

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
