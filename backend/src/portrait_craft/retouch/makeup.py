"""Restrained, texture-preserving manual makeup & contour enhancement using FaceParsing + FaceMesh."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.face import Landmarks, Mask, RGBImage
from portrait_craft.retouch.tonal_math import smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

FloatMask = NDArray[np.float32]

# MediaPipe outer and inner lip contour rings (clockwise)
_OUTER_LIP_RING = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
)
_INNER_LIP_RING = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95,
)

# Upper eyelid arcs (inner corner -> outer corner)
_LEFT_UPPER_LID = (133, 173, 157, 158, 159, 160, 161, 246, 33)
_RIGHT_UPPER_LID = (362, 398, 384, 385, 386, 387, 388, 466, 263)

# Lower eyebrow boundary arcs (inner -> outer)
_LEFT_BROW_LOWER = (55, 65, 52, 53, 46)
_RIGHT_BROW_LOWER = (285, 295, 282, 283, 276)

# Cheekbone apple-cheek landmarks
_LEFT_CHEEK_PTS = (50, 118, 123, 205, 187)
_RIGHT_CHEEK_PTS = (280, 347, 352, 425, 411)

# Nose bridge and side contour landmarks
_NOSE_BRIDGE_PTS = (168, 6, 197, 195, 5, 4)

_LIPSTICK_SHADES: dict[str, tuple[float, float, float]] = {
    "bean_paste": (0.74, 0.34, 0.37),
    "peach": (0.87, 0.45, 0.40),
    "crimson": (0.73, 0.13, 0.18),
    "brick_red": (0.67, 0.21, 0.16),
}

_BLUSH_SHADES: dict[str, tuple[float, float, float]] = {
    "peach": (0.93, 0.56, 0.49),
    "rose": (0.89, 0.46, 0.57),
    "apricot": (0.94, 0.62, 0.43),
    "berry": (0.76, 0.35, 0.48),
}


def _soft_light_blend(base: NDArray[np.float32], blend: NDArray[np.float32]) -> NDArray[np.float32]:
    """W3C Soft Light compositing in float32 [0, 1]."""
    d = np.where(
        base <= 0.25,
        ((16.0 * base - 12.0) * base + 4.0) * base,
        np.sqrt(np.maximum(base, 0.0)),
    )
    return np.where(
        blend <= 0.5,
        base - (1.0 - 2.0 * blend) * base * (1.0 - base),
        base + (2.0 * blend - 1.0) * (d - base),
    )


def _poly_mask(shape: tuple[int, int], points: NDArray[np.float32]) -> NDArray[np.uint8]:
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.rint(points).astype(np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [pts], 255)
    return mask


def _hull_mask(shape: tuple[int, int], points: NDArray[np.float32]) -> NDArray[np.uint8]:
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.rint(points).astype(np.int32)
    if len(np.unique(pts, axis=0)) >= 3:
        cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    return mask


def _lip_mask(
    shape: tuple[int, int],
    landmarks: Landmarks,
    face_width: float,
    face_parsing: FaceParsingMaps | None,
) -> FloatMask:
    outer = _poly_mask(shape, landmarks[list(_OUTER_LIP_RING)])
    inner = _poly_mask(shape, landmarks[list(_INNER_LIP_RING)])
    landmark_lips = np.clip(outer.astype(np.float32) - inner.astype(np.float32), 0.0, 255.0) / 255.0

    if face_parsing is not None and face_parsing.classes_19.shape == shape:
        # Canonical 19-class indices: 11 = u_lip, 12 = l_lip (13 is hair!)
        parsed_lips = ((face_parsing.classes_19 == 11) | (face_parsing.classes_19 == 12)).astype(np.float32)
        if float(parsed_lips.max()) > 0.5:
            # Fuse semantic lip segmentation with landmark inner-mouth exclusion so teeth are never tinted
            inner_f = inner.astype(np.float32) / 255.0
            fused = np.maximum(parsed_lips * (1.0 - inner_f * 0.92), landmark_lips * 0.7)
            sigma = max(0.6, face_width * 0.0045)
            return np.clip(cv2.GaussianBlur(fused, (0, 0), sigma), 0.0, 1.0)

    sigma = max(0.7, face_width * 0.005)
    return np.clip(cv2.GaussianBlur(landmark_lips, (0, 0), sigma), 0.0, 1.0)


def _blush_mask(
    shape: tuple[int, int],
    landmarks: Landmarks,
    skin_float: FloatMask,
    face_width: float,
) -> FloatMask:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)

    for idx, cheek_indices in enumerate((_LEFT_CHEEK_PTS, _RIGHT_CHEEK_PTS)):
        pts = landmarks[list(cheek_indices)]
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        rx = max(6.0, face_width * 0.145)
        ry = max(5.0, face_width * 0.105)
        angle = np.deg2rad(-16.0 if idx == 0 else 16.0)
        cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
        dx = x_grid - cx
        dy = y_grid - cy
        u = (dx * cos_a + dy * sin_a) / rx
        v = (-dx * sin_a + dy * cos_a) / ry
        ellipse = np.exp(-0.5 * (u * u + v * v) * 2.1).astype(np.float32)
        ellipse *= 1.0 - smoothstep(np.sqrt(u * u + v * v), 0.75, 1.45)
        mask = np.maximum(mask, ellipse)

    # Strictly restrict blush to skin mask with gentle feather
    soft_skin = cv2.GaussianBlur(skin_float, (0, 0), max(1.0, face_width * 0.012))
    return np.clip(mask * soft_skin, 0.0, 1.0)


def _eyeshadow_mask(
    shape: tuple[int, int],
    landmarks: Landmarks,
    face_width: float,
) -> FloatMask:
    h, w = shape
    eye_exclude = np.zeros((h, w), dtype=np.uint8)
    for conn in (FACEMESH_LEFT_EYE, FACEMESH_RIGHT_EYE):
        pts = landmarks[sorted({p for e in conn for p in e})]
        eye_exclude = np.maximum(eye_exclude, _hull_mask(shape, pts))
    # Dilate slightly so lashes & lid margin remain 100% crisp and untouched
    lash_k = max(3, int(round(face_width * 0.012)) | 1)
    eye_exclude = cv2.dilate(eye_exclude, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lash_k, lash_k)))
    eye_keepout = cv2.GaussianBlur(eye_exclude.astype(np.float32) / 255.0, (0, 0), max(0.8, face_width * 0.005))

    brow_exclude = np.zeros((h, w), dtype=np.uint8)
    for conn in (FACEMESH_LEFT_EYEBROW, FACEMESH_RIGHT_EYEBROW):
        pts = landmarks[sorted({p for e in conn for p in e})]
        brow_exclude = np.maximum(brow_exclude, _hull_mask(shape, pts))
    brow_keepout = cv2.GaussianBlur(brow_exclude.astype(np.float32) / 255.0, (0, 0), max(1.0, face_width * 0.007))

    band = np.zeros((h, w), dtype=np.float32)
    for lid_idx, brow_idx in ((_LEFT_UPPER_LID, _LEFT_BROW_LOWER), (_RIGHT_UPPER_LID, _RIGHT_BROW_LOWER)):
        lid = landmarks[list(lid_idx)]
        brow = landmarks[list(brow_idx)]
        # Sample crease ridge ~45% from upper lid toward eyebrow lower margin
        brow_interp = np.stack(
            [
                np.interp(np.linspace(0, 1, len(lid)), np.linspace(0, 1, len(brow)), brow[:, 0]),
                np.interp(np.linspace(0, 1, len(lid)), np.linspace(0, 1, len(brow)), brow[:, 1]),
            ],
            axis=1,
        ).astype(np.float32)
        crease = lid * 0.56 + brow_interp * 0.44
        # Slight outer-corner wing extension for natural depth
        outer_vec = crease[-1] - crease[-2]
        wing = crease[-1] + outer_vec * 0.45
        polygon = np.vstack([lid, wing[None, :], crease[::-1]])
        raw = _poly_mask(shape, polygon).astype(np.float32) / 255.0
        band = np.maximum(band, raw)

    sigma = max(1.5, face_width * 0.018)
    feathered = cv2.GaussianBlur(band, (0, 0), sigma)
    safe = feathered * (1.0 - np.clip(eye_keepout * 1.15, 0.0, 1.0)) * (1.0 - np.clip(brow_keepout * 0.9, 0.0, 1.0))
    return np.clip(safe * 1.35, 0.0, 1.0)


def _contour_offset(
    shape: tuple[int, int],
    landmarks: Landmarks,
    skin_float: FloatMask,
    face_width: float,
) -> FloatMask:
    """Build signed neutral-gray sculpting field (+highlight T-zone/nose bridge, -shadow nose sides & hollow)."""
    h, w = shape
    highlight = np.zeros((h, w), dtype=np.float32)
    shadow = np.zeros((h, w), dtype=np.float32)

    # 1. Nose bridge highlight line
    bridge_pts = np.rint(landmarks[list(_NOSE_BRIDGE_PTS)]).astype(np.int32)
    bridge_thick = max(2, int(round(face_width * 0.032)))
    cv2.polylines(highlight, [bridge_pts], False, 1.0, thickness=bridge_thick, lineType=cv2.LINE_AA)

    # Forehead T-zone soft highlight
    t_center = (
        int(round(float(landmarks[9, 0]))),
        int(round(float(landmarks[9, 1] - face_width * 0.13))),
    )
    cv2.ellipse(
        highlight,
        t_center,
        (max(3, int(round(face_width * 0.11))), max(2, int(round(face_width * 0.065)))),
        0,
        0,
        360,
        0.55,
        -1,
        lineType=cv2.LINE_AA,
    )

    # 2. Nose side shadows (offset left & right of bridge)
    side_shift = max(2.5, face_width * 0.056)
    side_thick = max(2, int(round(face_width * 0.034)))
    for sign in (-1.0, 1.0):
        shifted = landmarks[list(_NOSE_BRIDGE_PTS)].copy()
        shifted[:, 0] += sign * side_shift
        cv2.polylines(
            shadow,
            [np.rint(shifted).astype(np.int32)],
            False,
            0.85,
            thickness=side_thick,
            lineType=cv2.LINE_AA,
        )

    # 3. Sub-cheekbone hollow shadows (under cheekbone toward jaw)
    for cheek_pts in ((137, 215, 172), (366, 435, 397)):
        pts = np.rint(landmarks[list(cheek_pts)]).astype(np.int32)
        cv2.polylines(
            shadow,
            [pts],
            False,
            0.70,
            thickness=max(3, int(round(face_width * 0.065))),
            lineType=cv2.LINE_AA,
        )

    sigma_hi = max(2.0, face_width * 0.028)
    sigma_sh = max(2.5, face_width * 0.036)
    hi_soft = cv2.GaussianBlur(highlight, (0, 0), sigma_hi)
    sh_soft = cv2.GaussianBlur(shadow, (0, 0), sigma_sh)
    soft_skin = cv2.GaussianBlur(skin_float, (0, 0), max(1.0, face_width * 0.012))
    return np.clip((hi_soft * 0.19 - sh_soft * 0.21) * soft_skin, -0.26, 0.24)


def apply_manual_makeup(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    strengths: RetouchStrengths,
    *,
    face_width: float,
    face_parsing: FaceParsingMaps | None = None,
    protect_mask: FloatMask | None = None,
) -> RGBImage:
    """Apply restrained lipstick, blush, eyeshadow, and facial contour preserving pores & lip texture."""
    if max(strengths.lipstick, strengths.blush, strengths.eyeshadow, strengths.contour) <= 0.0:
        return image.copy()

    shape = image.shape[:2]
    rgb = image.astype(np.float32) / 255.0
    skin_float = skin_mask.astype(np.float32) / 255.0
    guard = (
        np.clip(1.0 - protect_mask, 0.0, 1.0).astype(np.float32)
        if protect_mask is not None and protect_mask.shape == shape
        else np.ones(shape, dtype=np.float32)
    )

    # 1. Lipstick (Multiply + Soft Light with original lip high-frequency crease & specular retention)
    if strengths.lipstick > 0.0:
        lip_alpha = _lip_mask(shape, landmarks, face_width, face_parsing) * guard
        if float(lip_alpha.max()) > 1e-4:
            shade = np.array(
                _LIPSTICK_SHADES.get(strengths.lipstick_shade, _LIPSTICK_SHADES["bean_paste"]),
                dtype=np.float32,
            )[None, None, :]
            luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            # Preserve natural lip highlights so lips stay dimensional and never look painted flat
            specular_preserve = 1.0 - 0.55 * smoothstep(luma, 0.72, 0.94)
            high_freq = luma - cv2.GaussianBlur(luma, (0, 0), max(0.8, face_width * 0.008))

            multiplied = rgb * (0.28 + 0.72 * shade)
            soft_lit = _soft_light_blend(rgb, np.broadcast_to(shade, rgb.shape))
            tinted = 0.58 * soft_lit + 0.42 * multiplied
            # Restore micro lip-line contrast
            tinted = np.clip(tinted + high_freq[..., None] * 0.35, 0.0, 1.0)

            eff_alpha = (lip_alpha * specular_preserve * (0.58 * strengths.lipstick))[..., None]
            rgb = rgb * (1.0 - eff_alpha) + tinted * eff_alpha

    # 2. Blush (soft feathered Multiply + Soft Light on apple cheeks)
    if strengths.blush > 0.0:
        blush_alpha = _blush_mask(shape, landmarks, skin_float, face_width) * guard
        if float(blush_alpha.max()) > 1e-4:
            shade = np.array(
                _BLUSH_SHADES.get(strengths.blush_shade, _BLUSH_SHADES["peach"]),
                dtype=np.float32,
            )[None, None, :]
            blended = 0.55 * (rgb * shade) + 0.45 * _soft_light_blend(rgb, np.broadcast_to(shade, rgb.shape))
            eff_alpha = (blush_alpha * (0.30 * strengths.blush))[..., None]
            rgb = rgb * (1.0 - eff_alpha) + blended * eff_alpha

    # 3. Eyeshadow (warm taupe-brown dimensional lid shading, eyes & lashes excluded)
    if strengths.eyeshadow > 0.0:
        shadow_alpha = _eyeshadow_mask(shape, landmarks, face_width) * guard
        if float(shadow_alpha.max()) > 1e-4:
            taupe = np.array([0.42, 0.29, 0.24], dtype=np.float32)[None, None, :]
            shaded = 0.65 * (rgb * taupe) + 0.35 * _soft_light_blend(rgb, np.broadcast_to(taupe, rgb.shape))
            eff_alpha = (shadow_alpha * (0.38 * strengths.eyeshadow))[..., None]
            rgb = rgb * (1.0 - eff_alpha) + shaded * eff_alpha

    # 4. Facial Contour & Nose Highlight (luma-preserving Soft Light sculpting)
    if strengths.contour > 0.0:
        offset = _contour_offset(shape, landmarks, skin_float, face_width) * guard * strengths.contour
        if float(np.max(np.abs(offset))) > 1e-5:
            luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            dodge_curve = np.where(
                luma <= 0.25,
                ((16.0 * luma - 12.0) * luma + 4.0) * luma,
                np.sqrt(np.maximum(luma, 0.0)),
            )
            signed = 2.0 * offset
            response = np.where(signed >= 0.0, dodge_curve - luma, luma * (1.0 - luma))
            delta = signed * response
            delta = np.clip(delta, -rgb.min(axis=2), 1.0 - rgb.max(axis=2))
            rgb = np.clip(rgb + delta[..., None], 0.0, 1.0)

    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
