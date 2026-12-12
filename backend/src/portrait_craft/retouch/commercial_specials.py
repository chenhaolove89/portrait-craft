"""Commercial portrait specialties (Route B-1): eyeglass glare, double-chin, and neck-wrinkle refinement.

All operators are strictly driven by AI semantic/landmark masks and normalized 0..1 user parameters
(returning an exact untouched copy when strength == 0 or when the target anatomy/accessory is absent).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_IRIS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_IRIS,
)
from numpy.typing import NDArray

from portrait_craft.retouch.face import FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.skin_sculpt import (
    _fast_gaussian_blur,
    effective_face_width,
    face_axes,
    weighted_blur,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

FloatMap = NDArray[np.float32]

_RIGHT_EYE_INDICES: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_RIGHT_EYE for i in e}))
_LEFT_EYE_INDICES: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_LEFT_EYE for i in e}))
_RIGHT_IRIS_INDICES: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_RIGHT_IRIS for i in e}))
_LEFT_IRIS_INDICES: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_LEFT_IRIS for i in e}))
# Lower jaw contour from viewer-left jaw angle through chin tip (152) to viewer-right jaw angle.
_LOWER_JAW_ARC: tuple[int, ...] = (172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397)


def _iris_catchlight_guard(
    shape: tuple[int, int],
    landmarks: Landmarks,
    light: FloatMap,
) -> FloatMap:
    """Protect genuine pinpoint specular catchlights inside the visible iris discs."""
    h, w = shape
    guard = np.zeros((h, w), dtype=np.float32)
    for center_idx, ring_indices, eye_indices in (
        (468, _LEFT_IRIS_INDICES, _LEFT_EYE_INDICES),
        (473, _RIGHT_IRIS_INDICES, _RIGHT_EYE_INDICES),
    ):
        eye_pts = landmarks[list(eye_indices)]
        if len(eye_pts) < 4:
            continue
        eye_hull = cv2.convexHull(np.rint(eye_pts).astype(np.int32))
        eye_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(eye_mask, eye_hull, 255)
        if not np.any(eye_mask):
            continue
        if len(landmarks) > max(center_idx, *ring_indices):
            center = landmarks[center_idx]
            radius = max(2.0, float(np.median(np.linalg.norm(landmarks[list(ring_indices)] - center, axis=1))))
        else:
            x, y, bw, bh = cv2.boundingRect(eye_hull)
            center = np.array([x + bw * 0.5, y + bh * 0.5], dtype=np.float32)
            radius = max(2.0, min(bw, bh) * 0.34)
        iris = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(iris, (int(round(float(center[0]))), int(round(float(center[1])))), max(2, round(radius * 1.15)), 255, -1)
        iris &= eye_mask
        iris_bool = iris > 0
        if int(np.count_nonzero(iris_bool)) < 4:
            continue
        # Only compact specular highlights inside the dark iris disc are real eye catchlights
        # (large diffuse haze veils covering >45% of the iris are lens glare and should be cleaned).
        iris_med = float(np.median(light[iris_bool]))
        bright = iris_bool & (light > max(58.0, iris_med + 18.0))
        bright_frac = float(np.count_nonzero(bright)) / max(1, int(np.count_nonzero(iris_bool)))
        if 0.0 < bright_frac < 0.42:
            soft = cv2.GaussianBlur(bright.astype(np.float32), (0, 0), max(0.8, radius * 0.18))
            guard = np.maximum(guard, np.clip(soft * 1.6, 0.0, 1.0))
    return guard


def _resolve_lens_interior_mask(
    shape: tuple[int, int],
    landmarks: Landmarks,
    face_width: float,
    face_parsing: FaceParsingMaps | None,
    eyeglass_shadow_mask: FloatMap | None,
) -> tuple[FloatMap, FloatMap] | None:
    """Return (lens_interior, frame_guard) float masks when eyeglasses are detected, else None."""
    h, w = shape
    frame_guard = np.zeros((h, w), dtype=np.float32)
    lens_raw: FloatMap | None = None

    if face_parsing is not None and float(face_parsing.eyeglass_region.max()) > 0.25:
        reg = (face_parsing.eyeglass_region > 0.25).astype(np.uint8) * 255
        if int(np.count_nonzero(reg)) >= max(36, int((face_width * 0.08) ** 2)):
            # Fill interior holes of the semantic eyeglass mask to obtain full lens footprint.
            pad_close = max(3, min(19, round(face_width * 0.018)))
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_close * 2 + 1, pad_close * 2 + 1))
            filled = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, k_close)
            frame_bin = (face_parsing.eyeglass_frame > 0.22).astype(np.uint8) * 255
            if np.any(frame_bin):
                pad_f = max(2, min(14, round(face_width * 0.011)))
                kf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_f * 2 + 1, pad_f * 2 + 1))
                frame_guard = cv2.GaussianBlur(cv2.dilate(frame_bin, kf), (0, 0), max(1.0, pad_f * 0.65)).astype(np.float32) / 255.0
            lens_raw = np.clip((filled.astype(np.float32) / 255.0) * (1.0 - np.clip(frame_guard * 1.25, 0.0, 1.0)), 0.0, 1.0)
    elif eyeglass_shadow_mask is not None and float(eyeglass_shadow_mask.max()) > 0.22:
        # Fallback without SegFormer: derive lens interior from eye-orbit enclosure around detected glasses shadow.
        shad = (eyeglass_shadow_mask > 0.20).astype(np.uint8) * 255
        if int(np.count_nonzero(shad)) >= max(36, int((face_width * 0.07) ** 2)):
            pad_e = max(5, min(28, round(face_width * 0.045)))
            ke = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_e * 2 + 1, pad_e * 2 + 1))
            lens_raw = cv2.GaussianBlur(cv2.morphologyEx(shad, cv2.MORPH_CLOSE, ke), (0, 0), max(1.5, pad_e * 0.25)).astype(np.float32) / 255.0

    if lens_raw is None or float(lens_raw.max()) < 0.25:
        return None
    lens_soft = cv2.GaussianBlur(lens_raw, (0, 0), max(1.0, face_width * 0.008))
    return np.clip(lens_soft, 0.0, 1.0), np.clip(frame_guard, 0.0, 1.0)


def remove_eyeglass_glare(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    strength: float,
    face_parsing: FaceParsingMaps | None = None,
    eyeglass_shadow_mask: FloatMap | None = None,
    sticker_mask: Mask | None = None,
    inpainter: Any = None,
) -> RGBImage:
    """Suppress anti-reflective coating tints (green/blue/violet) and specular haze inside eyeglass lenses.

    Strictly gated by AI eyeglass detection: subjects without glasses return immediately untouched.
    Preserves rigid eyeglass rims, natural pinpoint iris catchlights, and facial stickers.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0 or not np.any(skin_mask):
        return image.copy()

    h, w = image.shape[:2]
    face_width = effective_face_width(landmarks, skin_mask)
    if face_width < 24.0:
        return image.copy()

    resolved = _resolve_lens_interior_mask(
        (h, w), landmarks, face_width, face_parsing, eyeglass_shadow_mask,
    )
    if resolved is None:
        return image.copy()
    lens_mask, frame_guard = resolved

    lab = rgb_to_lab(image)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(a_ch, b_ch)

    # Estimate clean cheek skin reference outside the eyeglass lens region.
    cheek_valid = (skin_mask > 170) & (lens_mask < 0.12) & (frame_guard < 0.12)
    if int(np.count_nonzero(cheek_valid)) < 32:
        cheek_valid = skin_mask > 160
    if int(np.count_nonzero(cheek_valid)) < 16:
        return image.copy()

    ref_l_face = float(np.median(light[cheek_valid]))
    ref_a_face = float(np.median(a_ch[cheek_valid]))
    ref_b_face = float(np.median(b_ch[cheek_valid]))
    ref_c_face = max(6.0, float(np.hypot(ref_a_face, ref_b_face)))

    # 1) Detect anti-reflective coating reflections (green/cyan -a*, blue/violet -b*) inside lenses.
    green_tint = np.maximum(np.float32(0.0), np.float32(ref_a_face - 2.5) - a_ch)
    blue_tint = np.maximum(np.float32(0.0), np.float32(ref_b_face - 4.5) - b_ch)
    # Require non-trivial brightness so dark eyebrows/eyelashes inside the lens aren't misread as coating tint.
    tint_luma_gate = smoothstep(light, max(16.0, ref_l_face * 0.28), max(30.0, ref_l_face * 0.50))
    coating_raw = np.clip(
        np.maximum(
            smoothstep(green_tint, 3.8, 14.0),
            smoothstep(blue_tint, 5.5, 18.0) * np.float32(0.92),
        )
        * tint_luma_gate,
        0.0,
        1.0,
    )

    # 2) Detect bright white/neutral specular glare veils on lenses (local luma jump + desaturated veil).
    broad_sigma = max(4.0, face_width * 0.065)
    lens_clean_hint = np.clip(lens_mask * (1.0 - coating_raw * 0.85), 0.0, 1.0)
    local_l = weighted_blur(light, np.maximum(lens_clean_hint, (skin_mask > 140).astype(np.float32) * 0.35), broad_sigma)
    excess_l = light - local_l
    desat = np.clip((np.float32(ref_c_face) - chroma) / np.float32(max(4.5, ref_c_face * 0.55)), 0.0, 1.0)
    bright_floor = max(ref_l_face + 6.0, 74.0)
    white_glare_raw = np.clip(
        smoothstep(excess_l, 7.5, 21.0)
        * smoothstep(light, bright_floor - 5.0, bright_floor + 10.0)
        * (np.float32(0.32) + np.float32(0.68) * desat),
        0.0,
        1.0,
    )

    # Protect iris pinpoint catchlights, eyeglass rims, and decorative stickers.
    catch_guard = _iris_catchlight_guard((h, w), landmarks, light)
    sticker_guard = (
        cv2.GaussianBlur((sticker_mask > 16).astype(np.float32), (0, 0), 1.2)
        if sticker_mask is not None and np.any(sticker_mask > 16)
        else np.zeros((h, w), dtype=np.float32)
    )
    safe_lens = lens_mask * (1.0 - frame_guard) * (1.0 - catch_guard) * (1.0 - np.clip(sticker_guard * 1.3, 0.0, 1.0))

    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_deglare = get_builtin_micro_suite().predict_eyeglass_deglare(image, safe_lens)
    nn_prob: FloatMap | None = None
    nn_res: NDArray[np.float32] | None = None
    if nn_deglare is not None:
        nn_prob, nn_res = nn_deglare

    base_glare = np.maximum(coating_raw, white_glare_raw)
    if nn_prob is not None:
        base_glare = np.maximum(base_glare, nn_prob * 0.92)
    glare_strength = np.clip(base_glare * safe_lens, 0.0, 1.0)
    glare_soft = cv2.GaussianBlur(glare_strength, (0, 0), max(0.9, face_width * 0.008)) * safe_lens
    if float(glare_soft.max()) < 0.04:
        return image.copy()

    # Build clean reference fields from non-glare pixels inside and immediately around the lens.
    non_glare_skin = np.clip((skin_mask.astype(np.float32) / 255.0) * (1.0 - frame_guard) * (1.0 - np.clip(glare_soft * 2.5, 0.0, 1.0)), 0.0, 1.0)
    if float(non_glare_skin.max()) < 0.05:
        return image.copy()
    ref_sigma = max(5.5, face_width * 0.085)
    clean_l = weighted_blur(light, non_glare_skin, ref_sigma)
    clean_a = weighted_blur(a_ch, non_glare_skin, ref_sigma)
    clean_b = weighted_blur(b_ch, non_glare_skin, ref_sigma)

    # Preserve underlying fine eye/lash/skin structure while subtracting additive glare haze.
    fine_sigma = max(0.8, min(2.2, face_width * 0.0055))
    l_low = _fast_gaussian_blur(light, fine_sigma)
    l_high = light - l_low

    # Distinguish eye/brow dark interior from skin interior so we never paint skin color over dark iris/lashes.
    eye_region_mask = np.zeros((h, w), dtype=np.float32)
    if face_parsing is not None and face_parsing.eyes is not None:
        eye_region_mask = np.clip(face_parsing.eyes, 0.0, 1.0)
    else:
        for e_idx in (_LEFT_EYE_INDICES, _RIGHT_EYE_INDICES):
            hull = cv2.convexHull(np.rint(landmarks[list(e_idx)]).astype(np.int32))
            tmp = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(tmp, hull, 255)
            eye_region_mask = np.maximum(eye_region_mask, tmp.astype(np.float32) / 255.0)
    eye_soft = cv2.GaussianBlur(eye_region_mask, (0, 0), max(1.0, face_width * 0.008))

    alpha = np.clip(glare_soft * s * 0.90, 0.0, 0.90)
    # Remove additive glare lift and gently recover compressed micro-contrast beneath specular veils.
    target_l = np.minimum(l_low, np.maximum(clean_l + 1.0, l_low - 28.0))
    # Over eyes/brows, suppress additive haze more conservatively to keep natural sclera/iris contrast.
    l_alpha = alpha * (1.0 - 0.35 * eye_soft)
    contrast_restore = 1.0 + 0.35 * alpha * (1.0 - 0.4 * eye_soft)
    l_high_clean = np.where(l_high > 0.0, l_high * (1.0 - 0.45 * alpha), l_high * contrast_restore)
    new_l = np.clip(l_low + (target_l - l_low) * l_alpha + l_high_clean, 0.0, 100.0)

    # Neutralize green/blue coating color cast toward clean skin (or neutral gray over dark eyes).
    target_a = clean_a * (1.0 - eye_soft * 0.72)
    target_b = clean_b * (1.0 - eye_soft * 0.72)
    chroma_alpha = np.clip(np.maximum(coating_raw * safe_lens * s * 0.95, alpha * 0.85), 0.0, 0.94)
    new_a = a_ch + (target_a - a_ch) * chroma_alpha
    new_b = b_ch + (target_b - b_ch) * chroma_alpha

    converted = lab_to_rgb(np.stack((new_l, new_a, new_b), axis=-1))
    if nn_res is not None and nn_prob is not None:
        nn_clean_rgb = np.clip(image.astype(np.float32) + nn_res * 255.0, 0.0, 255.0)
        nn_w = np.clip(nn_prob * safe_lens * s * 0.48 * (1.0 - 0.35 * eye_soft), 0.0, 0.55)[:, :, None]
        converted = np.rint(
            np.clip(converted.astype(np.float32) * (1.0 - nn_w) + nn_clean_rgb * nn_w, 0.0, 255.0)
        ).astype(np.uint8)

    # Neural 1:1 tiled LaMa / MI-GAN generative structure recovery on specular glare & heavy AR-coating cores
    if inpainter is not None:
        glare_core = (
            (safe_lens > 0.38)
            & (eye_soft < 0.28)
            & ((light > 90.0) | ((glare_soft >= 0.34) & ((white_glare_raw > 0.42) | (coating_raw > 0.55))))
        )
        max_glare_area = max(64, int((face_width * 0.24) ** 2))
        if 4 <= int(np.count_nonzero(glare_core)) <= max_glare_area:
            inpaint_m = cv2.dilate(glare_core.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            inpaint_m = np.where(safe_lens > 0.25, inpaint_m, 0).astype(np.uint8)
            ref_m = ((non_glare_skin > 0.22) & (inpaint_m == 0)).astype(np.uint8) * 255
            inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None)
            rad = max(2.0, min(6.0, face_width * 0.012))
            if callable(inpaint_tiles_fn):
                inp_rgb = inpaint_tiles_fn(converted, inpaint_m, rad, reference_mask=None)
            else:
                inp_rgb = inpainter.inpaint(converted, inpaint_m, rad, reference_mask=ref_m)
            inp_w = (cv2.GaussianBlur(inpaint_m.astype(np.float32) / 255.0, (0, 0), 1.1) * safe_lens * s * 0.78)[:, :, None]
            converted = np.rint(
                np.clip(converted.astype(np.float32) * (1.0 - inp_w) + inp_rgb.astype(np.float32) * inp_w, 0.0, 255.0)
            ).astype(np.uint8)

    out = image.copy()
    changed = np.maximum(alpha, chroma_alpha) > 0.003
    out[changed] = converted[changed]
    return out


def _build_neck_skin_mask(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    face_width: float,
    face_parsing: FaceParsingMaps | None,
) -> tuple[FloatMap, FloatMap, NDArray[np.float32], NDArray[np.float32]]:
    """Build AI-gated (neck_skin_weight, double_chin_corridor, right_axis, down_axis) excluding jewelry/clothing."""
    h, w = image.shape[:2]
    right_axis, down_axis, _ = face_axes(landmarks)
    jaw_pts = landmarks[list(_LOWER_JAW_ARC)]
    chin_pt = landmarks[152]

    # Build anatomical double-chin corridor strictly beneath the lower jaw arc (0.01 .. 0.22 * fw).
    upper_curve = jaw_pts + down_axis[None, :] * (face_width * 0.01)
    lower_curve = jaw_pts + down_axis[None, :] * (face_width * 0.22)
    chin_poly = np.vstack((upper_curve, lower_curve[::-1]))
    chin_bin = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(chin_bin, [np.rint(chin_poly).astype(np.int32)], 255)

    # Exclude face oval above the chin line so double-chin / neck passes never alter cheeks or lips.
    oval_pts = np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)
    oval_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(oval_mask, [oval_pts], 255)
    oval_soft = cv2.GaussianBlur(oval_mask.astype(np.float32) / 255.0, (0, 0), max(1.2, face_width * 0.012))

    # Build neck skin mask: prefer SegFormer semantic neck minus jewelry/clothing/hair; else anatomical fallback.
    lab = rgb_to_lab(image)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    core_face = skin_mask > 170
    if int(np.count_nonzero(core_face)) >= 24:
        ref_a = float(np.median(a_ch[core_face]))
        ref_b = float(np.median(b_ch[core_face]))
        ref_l = float(np.median(light[core_face]))
        chroma_dist = np.hypot(a_ch - ref_a, b_ch - ref_b)
        skin_chroma_ok = (1.0 - smoothstep(chroma_dist, 16.0, 34.0)) * smoothstep(light, max(10.0, ref_l * 0.22), max(22.0, ref_l * 0.42))
    else:
        skin_chroma_ok = smoothstep(a_ch, 1.0, 9.0) * smoothstep(b_ch, 2.0, 11.0) * smoothstep(light, 14.0, 30.0)

    if face_parsing is not None and float(face_parsing.neck.max()) > 0.25:
        neck_prob = np.clip(face_parsing.neck, 0.0, 1.0)
        excl = np.clip(
            face_parsing.hair + face_parsing.clothing + face_parsing.neck_jewelry * 1.4 + face_parsing.earrings,
            0.0,
            1.0,
        )
        # Dilate jewelry/clothing exclusion slightly to keep pearl necklaces & collars crisp.
        excl_pad = max(2, min(14, round(face_width * 0.012)))
        ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (excl_pad * 2 + 1, excl_pad * 2 + 1))
        excl_soft = cv2.GaussianBlur(
            cv2.dilate((excl > 0.18).astype(np.uint8) * 255, ek),
            (0, 0),
            max(1.0, excl_pad * 0.65),
        ).astype(np.float32) / 255.0
        neck_w = neck_prob * (1.0 - excl_soft) * (1.0 - oval_soft * 0.92) * (0.35 + 0.65 * skin_chroma_ok)
    else:
        # Geometric anatomical neck trapezoid beneath jaw arc extending ~0.68 * face_width downwards.
        left_jaw = landmarks[172]
        right_jaw = landmarks[397]
        neck_top_l = left_jaw + right_axis * (face_width * 0.08)
        neck_top_r = right_jaw - right_axis * (face_width * 0.08)
        neck_bot_l = chin_pt - right_axis * (face_width * 0.42) + down_axis * (face_width * 0.72)
        neck_bot_r = chin_pt + right_axis * (face_width * 0.42) + down_axis * (face_width * 0.72)
        neck_poly = np.array([neck_top_l, neck_top_r, neck_bot_r, neck_bot_l], dtype=np.float32)
        neck_bin = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(neck_bin, [np.rint(neck_poly).astype(np.int32)], 255)
        neck_soft = cv2.GaussianBlur(neck_bin.astype(np.float32) / 255.0, (0, 0), max(2.0, face_width * 0.025))
        neck_w = neck_soft * (1.0 - oval_soft * 0.92) * skin_chroma_ok

    # Protect crisp bright jewelry (pearls, metal pendants, chains) even when SegFormer misses thin chains.
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)
    bright_jewelry = smoothstep(light, 84.0, 94.0) * smoothstep(grad_mag, 4.0, 11.0)
    if float(bright_jewelry.max()) > 0.15:
        jp = max(2, min(10, round(face_width * 0.008)))
        jk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (jp * 2 + 1, jp * 2 + 1))
        j_guard = cv2.GaussianBlur(cv2.dilate((bright_jewelry > 0.20).astype(np.uint8) * 255, jk), (0, 0), max(1.0, jp * 0.6)).astype(np.float32) / 255.0
        neck_w *= 1.0 - j_guard

    chin_soft = cv2.GaussianBlur(chin_bin.astype(np.float32) / 255.0, (0, 0), max(1.8, face_width * 0.022))
    chin_corridor = chin_soft * neck_w
    return np.clip(neck_w, 0.0, 1.0), np.clip(chin_corridor, 0.0, 1.0), right_axis, down_axis


def reduce_double_chin(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    strength: float,
    face_parsing: FaceParsingMaps | None = None,
) -> RGBImage:
    """Soften submental double-chin fold shadows and bulges while preserving natural jaw-to-neck depth."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0 or not np.any(skin_mask):
        return image.copy()

    face_width = effective_face_width(landmarks, skin_mask)
    if face_width < 24.0:
        return image.copy()

    neck_w, chin_corridor, _, _ = _build_neck_skin_mask(
        image, landmarks, skin_mask, face_width, face_parsing,
    )
    if float(chin_corridor.max()) < 0.05:
        return image.copy()

    lab = rgb_to_lab(image)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Separate fine skin micro-pores from broader submental crease shadows.
    fine_sigma = max(0.8, min(2.2, face_width * 0.0055))
    l_low = weighted_blur(light, np.maximum(neck_w, 0.02), fine_sigma)
    l_high = light - l_low

    broad_sigma = max(4.5, face_width * 0.075)
    l_broad = weighted_blur(l_low, neck_w, broad_sigma)
    a_broad = weighted_blur(a_ch, neck_w, broad_sigma)
    b_broad = weighted_blur(b_ch, neck_w, broad_sigma)

    # Target only genuine submental crease dark valleys & subtle secondary bulge transitions
    # without erasing the primary anatomical shadow directly under the mandible bone.
    dark_valley = np.maximum(np.float32(0.0), l_broad - l_low)
    valley_gate = smoothstep(dark_valley, 1.8, 7.5)
    lift = np.minimum(dark_valley * (0.48 * s), np.float32(6.5 * s)) * valley_gate * chin_corridor

    # Also gently smooth mid-frequency bulge luminance variation inside the double-chin corridor.
    mid_delta = np.clip(l_broad - l_low, -5.0, 6.0) * (0.28 * s) * chin_corridor
    new_l = np.clip(l_low + lift + mid_delta + l_high, 0.0, 100.0)
    chroma_blend = np.clip(chin_corridor * (0.24 * s + 0.26 * s * valley_gate), 0.0, 0.55)
    new_a = a_ch + (a_broad - a_ch) * chroma_blend
    new_b = b_ch + (b_broad - b_ch) * chroma_blend

    converted = lab_to_rgb(np.stack((new_l, new_a, new_b), axis=-1))
    out = image.copy()
    changed = chin_corridor > 0.01
    out[changed] = converted[changed]
    return out


def remove_neck_wrinkles(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    strength: float,
    face_parsing: FaceParsingMaps | None = None,
) -> RGBImage:
    """Attenuate horizontal neck creases via directional vertical 2nd-derivative filtering, preserving jewelry & pores."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0 or not np.any(skin_mask):
        return image.copy()

    face_width = effective_face_width(landmarks, skin_mask)
    if face_width < 24.0:
        return image.copy()

    neck_w, _, right_axis, down_axis = _build_neck_skin_mask(
        image, landmarks, skin_mask, face_width, face_parsing,
    )
    if float(neck_w.max()) < 0.08:
        return image.copy()

    lab = rgb_to_lab(image)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Fine pore retention separation.
    fine_sigma = max(0.75, min(2.0, face_width * 0.005))
    l_low = weighted_blur(light, np.maximum(neck_w, 0.02), fine_sigma)
    l_high = light - l_low

    # Directional horizontal-crease detector: positive 2nd derivative along the face down_axis
    # responds specifically to horizontal dark valleys (neck rings) while rejecting vertical
    # sternocleidomastoid shading and lateral neck contour falloff.
    dx_v, dy_v = float(down_axis[0]), float(down_axis[1])
    rx_v, ry_v = float(right_axis[0]), float(right_axis[1])
    best_crease = np.zeros_like(light)
    for frac in (0.010, 0.020, 0.034):
        sig = max(1.2, face_width * frac)
        sm = _fast_gaussian_blur(l_low, sig)
        gxx = cv2.Sobel(sm, cv2.CV_32F, 2, 0, ksize=3)
        gyy = cv2.Sobel(sm, cv2.CV_32F, 0, 2, ksize=3)
        gxy = cv2.Sobel(sm, cv2.CV_32F, 1, 1, ksize=3)
        # Directional curvature perpendicular to horizontal neck rings (along down_axis) vs along rings (right_axis).
        curv_perp = (dx_v * dx_v) * gxx + 2.0 * (dx_v * dy_v) * gxy + (dy_v * dy_v) * gyy
        curv_along = (rx_v * rx_v) * gxx + 2.0 * (rx_v * ry_v) * gxy + (ry_v * ry_v) * gyy
        # Horizontal dark valley has strong positive curvature across the crease and small curvature along it.
        aniso = np.maximum(np.float32(0.0), curv_perp - np.abs(curv_along) * np.float32(0.65)) * np.float32(sig * sig)
        best_crease = np.maximum(best_crease, aniso)

    crease_gate = smoothstep(best_crease, 2.2, 10.5) * neck_w
    crease_soft = cv2.GaussianBlur(crease_gate, (0, 0), max(1.0, face_width * 0.008)) * neck_w
    if float(crease_soft.max()) < 0.02:
        return image.copy()

    # Estimate clean surrounding neck luminance/chroma excluding crease cores.
    clean_w = np.clip(neck_w * (1.0 - np.clip(crease_soft * 2.2, 0.0, 0.95)), 0.0, 1.0)
    ref_sigma = max(4.0, face_width * 0.055)
    ref_l = weighted_blur(l_low, clean_w, ref_sigma)
    ref_a = weighted_blur(a_ch, clean_w, ref_sigma)
    ref_b = weighted_blur(b_ch, clean_w, ref_sigma)

    deficit = np.maximum(np.float32(0.0), ref_l - l_low)
    alpha = np.clip(crease_soft * s * 0.88, 0.0, 0.88)
    lift = np.minimum(deficit * alpha, np.float32(8.5 * s))
    # Preserve natural skin micro-grain while softly lifting the dark horizontal crease valley.
    new_l = np.clip(l_low + lift + l_high * (1.0 - 0.18 * alpha), 0.0, 100.0)
    new_a = a_ch + (ref_a - a_ch) * (alpha * 0.55)
    new_b = b_ch + (ref_b - b_ch) * (alpha * 0.55)

    converted = lab_to_rgb(np.stack((new_l, new_a, new_b), axis=-1))
    out = image.copy()
    changed = alpha > 0.003
    out[changed] = converted[changed]
    return out


def refine_chin_and_neck(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    double_chin_strength: float = 0.0,
    neck_wrinkle_strength: float = 0.0,
    face_parsing: FaceParsingMaps | None = None,
) -> RGBImage:
    """Combined single-pass double-chin & horizontal neck-wrinkle pass sharing one Lab + neck-mask build."""
    s_chin = float(np.clip(double_chin_strength, 0.0, 1.0))
    s_neck = float(np.clip(neck_wrinkle_strength, 0.0, 1.0))
    if (s_chin <= 0.0 and s_neck <= 0.0) or not np.any(skin_mask):
        return image.copy()

    face_width = effective_face_width(landmarks, skin_mask)
    if face_width < 24.0:
        return image.copy()

    neck_w, chin_corridor, right_axis, down_axis = _build_neck_skin_mask(
        image, landmarks, skin_mask, face_width, face_parsing,
    )
    active = (chin_corridor > 0.01) if s_neck <= 0.0 else (neck_w > 0.02)
    if not np.any(active):
        return image.copy()

    # Tight bounding-box ROI crop with filter padding avoids blurring the untouched upper face/hair.
    ys, xs = np.nonzero(active)
    h, w = image.shape[:2]
    pad = max(16, round(face_width * 0.14))
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)

    sub_img = image[y0:y1, x0:x1]
    sub_neck = neck_w[y0:y1, x0:x1]
    sub_chin = chin_corridor[y0:y1, x0:x1]

    lab = rgb_to_lab(sub_img)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    fine_sigma = max(0.75, min(2.0, face_width * 0.0052))
    l_low = weighted_blur(light, np.maximum(sub_neck, np.float32(0.02)), fine_sigma)
    l_high = light - l_low

    cur_l = l_low.copy()
    cur_a = a_ch.copy()
    cur_b = b_ch.copy()
    high_atten = np.zeros_like(light)
    changed_mask = np.zeros(light.shape, dtype=bool)

    if s_chin > 0.0 and float(sub_chin.max()) >= 0.05:
        broad_sigma = max(4.5, face_width * 0.075)
        l_broad = weighted_blur(cur_l, sub_neck, broad_sigma)
        a_broad = weighted_blur(cur_a, sub_neck, broad_sigma)
        b_broad = weighted_blur(cur_b, sub_neck, broad_sigma)
        dark_valley = np.maximum(np.float32(0.0), l_broad - cur_l)
        valley_gate = smoothstep(dark_valley, 1.8, 7.5)
        lift = np.minimum(dark_valley * np.float32(0.48 * s_chin), np.float32(6.5 * s_chin)) * valley_gate * sub_chin
        mid_delta = np.clip(l_broad - cur_l, -5.0, 6.0) * np.float32(0.28 * s_chin) * sub_chin
        cur_l = np.clip(cur_l + lift + mid_delta, 0.0, 100.0)
        chroma_blend = np.clip(sub_chin * np.float32(0.24 * s_chin + 0.26 * s_chin) * (0.5 + 0.5 * valley_gate), 0.0, 0.55)
        cur_a = cur_a + (a_broad - cur_a) * chroma_blend
        cur_b = cur_b + (b_broad - cur_b) * chroma_blend
        changed_mask |= sub_chin > 0.01

    if s_neck > 0.0 and float(sub_neck.max()) >= 0.08:
        dx_v, dy_v = float(down_axis[0]), float(down_axis[1])
        rx_v, ry_v = float(right_axis[0]), float(right_axis[1])
        best_crease = np.zeros_like(cur_l)
        for frac in (0.010, 0.020, 0.034):
            sig = max(1.2, face_width * frac)
            sm = _fast_gaussian_blur(cur_l, sig)
            gxx = cv2.Sobel(sm, cv2.CV_32F, 2, 0, ksize=3)
            gyy = cv2.Sobel(sm, cv2.CV_32F, 0, 2, ksize=3)
            gxy = cv2.Sobel(sm, cv2.CV_32F, 1, 1, ksize=3)
            curv_perp = (dx_v * dx_v) * gxx + 2.0 * (dx_v * dy_v) * gxy + (dy_v * dy_v) * gyy
            curv_along = (rx_v * rx_v) * gxx + 2.0 * (rx_v * ry_v) * gxy + (ry_v * ry_v) * gyy
            aniso = np.maximum(np.float32(0.0), curv_perp - np.abs(curv_along) * np.float32(0.65)) * np.float32(sig * sig)
            best_crease = np.maximum(best_crease, aniso)
        crease_gate = smoothstep(best_crease, 2.2, 10.5) * sub_neck
        crease_soft = cv2.GaussianBlur(crease_gate, (0, 0), max(1.0, face_width * 0.008)) * sub_neck
        if float(crease_soft.max()) >= 0.02:
            clean_w = np.clip(sub_neck * (1.0 - np.clip(crease_soft * 2.2, 0.0, 0.95)), 0.0, 1.0)
            ref_sigma = max(4.0, face_width * 0.055)
            ref_l = weighted_blur(cur_l, clean_w, ref_sigma)
            ref_a = weighted_blur(cur_a, clean_w, ref_sigma)
            ref_b = weighted_blur(cur_b, clean_w, ref_sigma)
            deficit = np.maximum(np.float32(0.0), ref_l - cur_l)
            alpha = np.clip(crease_soft * np.float32(s_neck * 0.88), 0.0, 0.88)
            lift = np.minimum(deficit * alpha, np.float32(8.5 * s_neck))
            cur_l = np.clip(cur_l + lift, 0.0, 100.0)
            cur_a = cur_a + (ref_a - cur_a) * (alpha * np.float32(0.55))
            cur_b = cur_b + (ref_b - cur_b) * (alpha * np.float32(0.55))
            high_atten = np.maximum(high_atten, alpha * np.float32(0.18))
            changed_mask |= alpha > 0.003

    if not np.any(changed_mask):
        return image.copy()

    final_l = np.clip(cur_l + l_high * (np.float32(1.0) - high_atten), 0.0, 100.0)
    converted = lab_to_rgb(np.stack((final_l, cur_a, cur_b), axis=-1))
    # Fuse Megvii NAFNet (`pc_nafnet_face_sculpt_v1.onnx`) pore-preserving neck/submental crease attenuation
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_sculpt = get_builtin_micro_suite().predict_nafnet_face_sculpt(sub_img, sub_neck)
    if nn_sculpt is not None:
        _, nn_fold_res = nn_sculpt
        nn_lift = np.maximum(0.0, nn_fold_res) * 255.0
        eff_corridor = np.clip(np.maximum(sub_chin * s_chin, sub_neck * s_neck * 0.65), 0.0, 0.65)[..., None]
        converted = np.rint(
            np.clip(converted.astype(np.float32) + nn_lift * eff_corridor * 0.45, 0.0, 255.0)
        ).astype(np.uint8)
    out = image.copy()
    sub_out = out[y0:y1, x0:x1]
    sub_out[changed_mask] = converted[changed_mask]
    return out
