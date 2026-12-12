"""Eyeglass frame/shadow and facial sticker/sequin mask detectors."""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
)
from numpy.typing import NDArray

from portrait_craft.retouch.face import FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.tonal_math import rgb_to_lab, smoothstep

FloatMap = NDArray[np.float32]

_LIP_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_LIPS for i in edge}))
_RIGHT_EYE_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_RIGHT_EYE for i in edge}))
_LEFT_EYE_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_LEFT_EYE for i in edge}))


def face_axes(landmarks: Landmarks) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
    """Return unit (right_axis, down_axis, face_width) aligned to eyes and mouth."""
    right_eye = np.mean(landmarks[list(_RIGHT_EYE_INDICES)], axis=0)
    left_eye = np.mean(landmarks[list(_LEFT_EYE_INDICES)], axis=0)
    mouth = np.mean(landmarks[list(_LIP_INDICES)], axis=0)

    axis = left_eye - right_eye
    span = float(np.linalg.norm(axis))
    if span < 4.0:
        right_axis = np.array([1.0, 0.0], dtype=np.float32)
        down_axis = np.array([0.0, 1.0], dtype=np.float32)
    else:
        right_axis = (axis / span).astype(np.float32)
        down_axis = np.array([-right_axis[1], right_axis[0]], dtype=np.float32)
        eye_mid = (right_eye + left_eye) * 0.5
        if float(np.dot(down_axis, mouth - eye_mid)) < 0.0:
            down_axis = -down_axis

    oval = landmarks[list(FACE_OVAL)]
    proj_x = oval @ right_axis
    face_width = max(16.0, float(proj_x.max() - proj_x.min()))
    return right_axis, down_axis, face_width


def _odd_int(value: float, minimum: int = 3, maximum: int = 31) -> int:
    k = max(minimum, min(maximum, int(round(value))))
    return k if k % 2 == 1 else k + 1


def _detect_sticker_mask(
    image: RGBImage,
    lab: NDArray[np.float32],
    skin_mask: Mask,
    face_width: float,
) -> Mask:
    """Detect and solid-fill compact, hard-edged bright decals/sequins (e.g. under-eye star stickers)."""
    height, width = image.shape[:2]
    core = skin_mask > 140
    if int(np.count_nonzero(core)) < 32:
        return np.zeros((height, width), dtype=np.uint8)

    median_k = _odd_int(face_width * 0.036, minimum=5, maximum=35)
    if min(height, width) >= 96 and median_k >= 7:
        half = cv2.resize(
            image,
            (max(1, width // 2), max(1, height // 2)),
            interpolation=cv2.INTER_AREA,
        )
        half_k = _odd_int(median_k * 0.5, minimum=5, maximum=23)
        bg_small = cv2.medianBlur(half, half_k)
        local_bg = cv2.resize(bg_small, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        local_bg = cv2.medianBlur(image, min(median_k, (min(height, width) - 1) | 1))

    bg_lab = rgb_to_lab(local_bg)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    l_excess = light - bg_lab[:, :, 0]
    bg_chroma = np.hypot(bg_lab[:, :, 1], bg_lab[:, :, 2])
    cur_chroma = np.hypot(red, yellow)
    chroma_diff = np.hypot(red - bg_lab[:, :, 1], yellow - bg_lab[:, :, 2])
    lab_diff = np.hypot(l_excess, chroma_diff)

    skin_l_med = float(np.median(light[core]))
    skin_c_med = float(np.median(cur_chroma[core]))
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)

    # White sequins have high L + low chroma vs surrounding skin; colorful decals have high chroma jump.
    # Include pure-white core pixels inside large sequins where medianBlur fills in white as local_bg.
    pure_white_core = (
        (skin_mask > 20)
        & (light > max(82.0, skin_l_med + 14.0))
        & (cur_chroma < max(6.5, skin_c_med * 0.42))
    )
    bright_cand = (
        (skin_mask > 20)
        & (light > max(76.0, skin_l_med + 9.0))
        & ((l_excess > 10.5) | ((bg_chroma - cur_chroma > max(5.0, skin_c_med * 0.35)) & (l_excess > 5.0)))
    ) | pure_white_core
    # Colorful non-skin decals must be crisp-edged and distinct from dark reddish skin blemishes.
    vivid_cand = (
        (skin_mask > 20)
        & (chroma_diff > 34.0)
        & (grad_mag > 8.0)
        & (light >= bg_lab[:, :, 0] - 8.0)
    )
    candidates = bright_cand | vivid_cand
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    lesion_seg = get_builtin_micro_suite().predict_skin_lesion_seg(image, skin_mask)
    if lesion_seg is not None:
        nn_decal = (
            (skin_mask > 20)
            & (lesion_seg.decal_sequin >= 0.48)
            & ((l_excess > 4.5) | (chroma_diff > 18.0))
            & (grad_mag > 4.2)
        )
        # Disambiguate diffuse nose/forehead oil hotspots from physical decals via neural oil_shine head
        diffuse_oil = (lesion_seg.oil_shine >= 0.62) & (lesion_seg.decal_sequin < 0.35) & (grad_mag < 8.5)
        candidates = (candidates | nn_decal) & (~diffuse_oil)
    if not np.any(candidates):
        return np.zeros((height, width), dtype=np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8), connectivity=8)
    min_area = max(3, int(round((face_width * 0.0035) ** 2)))
    max_area = max(48, int(round((face_width * 0.065) ** 2)))

    out = np.zeros((height, width), dtype=np.uint8)
    edge_kernel = np.ones((3, 3), dtype=np.uint8)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not min_area <= area <= max_area:
            continue
        x0 = max(0, int(stats[label, cv2.CC_STAT_LEFT]) - 2)
        y0 = max(0, int(stats[label, cv2.CC_STAT_TOP]) - 2)
        x1 = min(width, x0 + int(stats[label, cv2.CC_STAT_WIDTH]) + 4)
        y1 = min(height, y0 + int(stats[label, cv2.CC_STAT_HEIGHT]) + 4)
        roi_comp = (labels[y0:y1, x0:x1] == label).astype(np.uint8)
        roi_diff = lab_diff[y0:y1, x0:x1]
        roi_grad = grad_mag[y0:y1, x0:x1]

        ring = (cv2.dilate(roi_comp, edge_kernel) > 0) & (cv2.erode(roi_comp, edge_kernel) == 0)
        if not np.any(ring):
            continue
        peak_diff = float(np.max(roi_diff[roi_comp > 0]))
        p50_grad = float(np.median(roi_grad[ring]))
        p85_grad = float(np.percentile(roi_grad[ring], 85))
        # Physical stickers/sequins have crisp 360-degree borders (high median & p85 edge gradient),
        # whereas smooth specular skin oil hotspots (e.g. nose tip) fall off gradually (p85 < 10).
        if (p50_grad > 5.8 or (p50_grad > 4.6 and p85_grad > 11.0)) and (p85_grad / max(peak_diff, 1.0)) > 0.17:
            # Solid-fill exterior contours so decal centers never become hollow skin targets.
            contours, _ = cv2.findContours(roi_comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(roi_comp)
            cv2.drawContours(filled, contours, -1, 255, thickness=-1)
            out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], filled)

    if not np.any(out):
        return out

    # Tight 1px dilation + tight feather keeps adjacent fine under-eye wrinkles completely editable.
    pad = max(1, min(2, round(face_width * 0.0014)))
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
    tight = cv2.dilate(out, dilate_k)
    feather = max(0.55, min(1.1, face_width * 0.0013))
    return np.rint(np.clip(cv2.GaussianBlur(tight, (0, 0), feather), 0, 255)).astype(np.uint8)


def _detect_eyeglass_masks(
    lab: NDArray[np.float32],
    landmarks: Landmarks,
    skin_mask: Mask,
    face_width: float,
) -> tuple[Mask, FloatMap]:
    """Detect dark eyeglass frames/temples inside the orbital band and compute cast-shadow zones."""
    height, width = lab.shape[:2]
    empty_mask = np.zeros((height, width), dtype=np.uint8)
    empty_shadow = np.zeros((height, width), dtype=np.float32)
    if len(landmarks) < max(FACE_OVAL) + 1:
        return empty_mask, empty_shadow

    right_eye = np.mean(landmarks[list(_RIGHT_EYE_INDICES)], axis=0)
    left_eye = np.mean(landmarks[list(_LEFT_EYE_INDICES)], axis=0)
    eye_dist = float(np.linalg.norm(left_eye - right_eye))
    if eye_dist < 16.0:
        return empty_mask, empty_shadow

    right_axis, down_axis, _ = face_axes(landmarks)
    eye_mid = (right_eye + left_eye) * 0.5
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    rel_x = xx - eye_mid[0]
    rel_y = yy - eye_mid[1]
    along = rel_x * right_axis[0] + rel_y * right_axis[1]
    down = rel_x * down_axis[0] + rel_y * down_axis[1]

    # Keep dark frame seeding strictly interior away from outer temple hair while letting hysteresis extend outward.
    eye_roi = (
        (np.abs(along) <= eye_dist * 1.25)
        & (down >= -eye_dist * 0.48)
        & (down <= eye_dist * 0.85)
    )
    seed_roi = (
        (np.abs(along) <= eye_dist * 0.94)
        & (down >= -eye_dist * 0.40)
        & (down <= eye_dist * 0.72)
    )
    outer_border = skin_mask == 0
    outer_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, round(face_width * 0.035)) * 2 + 1,) * 2)
    near_outer = cv2.dilate(outer_border.astype(np.uint8), outer_k) > 0
    cheek_sample = (skin_mask > 160) & (down > eye_dist * 0.58)
    if int(np.count_nonzero(cheek_sample)) < 24:
        cheek_sample = skin_mask > 160
    if int(np.count_nonzero(cheek_sample)) < 16:
        return empty_mask, empty_shadow

    light = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    cheek_ref_l = float(np.median(light[cheek_sample]))
    cheek_ref_a = float(np.median(lab[:, :, 1][cheek_sample]))
    cheek_ref_b = float(np.median(lab[:, :, 2][cheek_sample]))
    cheek_ref_c = float(np.median(chroma[cheek_sample]))
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)
    color_dist_cheek = np.hypot(lab[:, :, 1] - cheek_ref_a, lab[:, :, 2] - cheek_ref_b)

    dark_cand = (
        seed_roi
        & (skin_mask > 20)
        & (~near_outer)
        & (
            (
                (light < min(31.0, cheek_ref_l * 0.46))
                & ((cheek_ref_l - light) > max(14.0, min(25.0, cheek_ref_l * 0.38)))
            )
            | (
                # Colored, gold-wire, or clear-acrylic crisp rims inside orbital zone
                (grad_mag > 12.5)
                & (
                    (color_dist_cheek > 20.0)
                    | ((light > cheek_ref_l + 18.0) & (grad_mag > 14.5))
                )
            )
        )
    )
    if not np.any(dark_cand):
        return empty_mask, empty_shadow

    # Morphologically strip thick dark shadow/hair blobs attached to frames so only slender rims remain.
    max_frame_r = max(2, round(face_width * 0.020))
    blob_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max_frame_r * 2 + 1, max_frame_r * 2 + 1))
    fat_blobs = cv2.morphologyEx(dark_cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, blob_k)
    if np.any(fat_blobs):
        fat_blobs = cv2.dilate(fat_blobs, np.ones((5, 5), dtype=np.uint8))
        dark_cand = dark_cand & (fat_blobs == 0)
    if not np.any(dark_cand):
        return empty_mask, empty_shadow

    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark_cand.astype(np.uint8), connectivity=8)
    min_area = max(14, int(round((face_width * 0.020) ** 2)))
    min_span = max(8.0, face_width * 0.095)
    frame_core = np.zeros((height, width), dtype=np.uint8)
    edge_kernel = np.ones((3, 3), dtype=np.uint8)

    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        bx = int(stats[label, cv2.CC_STAT_LEFT])
        by = int(stats[label, cv2.CC_STAT_TOP])
        w_box = int(stats[label, cv2.CC_STAT_WIDTH])
        h_box = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area < min_area or max(w_box, h_box) < min_span:
            continue
        # Reject chunky non-frame blobs; eyeglasses form slender open rings rather than solid ovals.
        if w_box * h_box > 0 and (area / float(w_box * h_box)) > 0.62:
            continue
        px0, py0 = max(0, bx - 1), max(0, by - 1)
        px1, py1 = min(width, bx + w_box + 1), min(height, by + h_box + 1)
        sub_comp = labels[py0:py1, px0:px1] == label
        # True eyeglass frames wrap beneath the eye line (not just upper-temple hair streaks).
        if float(np.max(down[py0:py1, px0:px1][sub_comp])) <= eye_dist * 0.12:
            continue
        ring = (cv2.dilate(sub_comp.astype(np.uint8), edge_kernel) > 0) & (~sub_comp)
        p80_grad = float(np.percentile(grad_mag[py0:py1, px0:px1][ring], 80)) if np.any(ring) else 0.0
        p25_l = float(np.percentile(light[py0:py1, px0:px1][sub_comp], 25))
        if p80_grad >= 5.2 and (p25_l < 25.0 or (cheek_ref_l - p25_l) > 30.0):
            frame_core[py0:py1, px0:px1][sub_comp] = 255

    if not np.any(frame_core):
        return empty_mask, empty_shadow

    # Hysteresis growth captures glossy dark-gray frame arcs & nose pads while strictly rejecting
    # soft under-eye/nose-bridge skin shadows that could create unsmoothed blotch islands inside the lens.
    glossy_cand = (
        eye_roi
        & (skin_mask > 10)
        & (
            ((light < min(33.0, cheek_ref_l * 0.48)) & ((cheek_ref_l - light) > 23.0))
            | (
                (light < min(52.0, cheek_ref_l - 12.0))
                & (chroma < min(8.5, cheek_ref_c * 0.36))
                & ((grad_mag > 3.8) | (light < min(41.0, cheek_ref_l - 18.0)))
            )
        )
    )
    # Strip any diffuse lens-shadow patches thicker than a slender frame rim.
    glossy_blob_r = max(4, round(face_width * 0.015))
    glossy_blob_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (glossy_blob_r * 2 + 1, glossy_blob_r * 2 + 1))
    glossy_fat = cv2.morphologyEx(glossy_cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, glossy_blob_k)
    if np.any(glossy_fat):
        glossy_fat = cv2.dilate(glossy_fat, np.ones((3, 3), dtype=np.uint8))
        glossy_cand = glossy_cand & (glossy_fat == 0)

    close_r = max(2, round(face_width * 0.007))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1))
    glossy_closed = cv2.morphologyEx((glossy_cand | (frame_core > 0)).astype(np.uint8) * 255, cv2.MORPH_CLOSE, close_k)
    full_cand = ((frame_core > 0) | ((glossy_closed > 0) & (light < min(52.0, cheek_ref_l - 10.0)))).astype(np.uint8)
    ext_cnt, ext_lbls, _, _ = cv2.connectedComponentsWithStats(full_cand, connectivity=8)
    extended_core = frame_core.copy()
    frame_touch = cv2.dilate(frame_core, edge_kernel) > 0
    for lb in range(1, ext_cnt):
        comp = ext_lbls == lb
        if np.any(comp & frame_touch):
            extended_core[comp] = 255

    pad = max(2, min(5, round(face_width * 0.0052)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
    dilated = cv2.dilate(extended_core, k)
    rim = (dilated > 0) & (
        (extended_core > 0)
        | (light < min(41.0, cheek_ref_l * 0.56))
        | ((light < min(53.0, cheek_ref_l - 10.0)) & (chroma < min(9.5, cheek_ref_c * 0.42)) & (grad_mag > 3.0))
    )
    frame_raw = rim.astype(np.uint8) * 255
    frame_soft = np.rint(
        np.clip(cv2.GaussianBlur(frame_raw, (0, 0), max(0.85, face_width * 0.0024)), 0, 255)
    ).astype(np.uint8)

    frame_float = frame_raw.astype(np.float32) / 255.0
    dx = int(round(float(down_axis[0]) * face_width * 0.032))
    dy = int(round(float(down_axis[1]) * face_width * 0.032))
    shift_mat = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    shifted = cv2.warpAffine(frame_float, shift_mat, (width, height), borderValue=0.0)
    shadow_zone = cv2.GaussianBlur(
        np.maximum(frame_float * 0.45, shifted * 0.90),
        (0, 0),
        max(3.5, face_width * 0.045),
    )
    inner_lens = smoothstep(
        (eye_dist * 0.62 - np.abs(down - eye_dist * 0.16)) / max(4.0, eye_dist * 0.36),
        0.0,
        1.0,
    ) * smoothstep((eye_dist * 1.02 - np.abs(along)) / max(4.0, eye_dist * 0.36), 0.0, 1.0)
    shadow_zone = np.clip(np.maximum(shadow_zone * 1.15, inner_lens * 0.72), 0.0, 0.92)
    frame_halo = cv2.GaussianBlur(frame_raw, (0, 0), max(1.8, face_width * 0.0045)).astype(np.float32) / 255.0
    shadow_zone *= 1.0 - np.clip(frame_halo * 1.15, 0.0, 1.0)
    shadow_zone *= skin_mask.astype(np.float32) / 255.0
    return frame_soft, shadow_zone
