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
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LEFT_IRIS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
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
_RIGHT_BROW_INDICES: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_RIGHT_EYEBROW for i in e}))
_LEFT_BROW_INDICES: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_LEFT_EYEBROW for i in e}))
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
    for ring_indices, eye_indices in (
        (_LEFT_IRIS_INDICES, _LEFT_EYE_INDICES),
        (_RIGHT_IRIS_INDICES, _RIGHT_EYE_INDICES),
    ):
        eye_pts = landmarks[list(eye_indices)]
        if len(eye_pts) < 4:
            continue
        eye_hull = cv2.convexHull(np.rint(eye_pts).astype(np.int32))
        eye_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(eye_mask, eye_hull, 255)
        if not np.any(eye_mask):
            continue
        eye_center = np.mean(eye_pts, axis=0)
        x, y, bw, bh = cv2.boundingRect(eye_hull)
        if len(landmarks) > max(473, *ring_indices):
            ring_pts = landmarks[list(ring_indices)]
            ring_center = np.mean(ring_pts, axis=0)
            if float(np.linalg.norm(ring_center - eye_center)) <= max(bw, bh) * 0.75:
                center = ring_center
                radius = max(2.0, float(np.median(np.linalg.norm(ring_pts - center, axis=1))))
            else:
                c468, c473 = landmarks[468], landmarks[473]
                center = c468 if float(np.linalg.norm(c468 - eye_center)) <= float(np.linalg.norm(c473 - eye_center)) else c473
                radius = max(2.0, min(bw, bh) * 0.34)
        else:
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


def _push_pull_skin_fill(values: FloatMap, valid_weight: FloatMap, *, levels: int = 4) -> FloatMap:
    """Multi-scale pyramid harmonic boundary interpolation from clean skin anchors into glare holes."""
    vw = np.clip(valid_weight, 0.0, 1.0).astype(np.float32)
    pyr_v = [values.astype(np.float32) * vw]
    pyr_w = [vw]
    for _ in range(levels):
        ch, cw = pyr_w[-1].shape[:2]
        if min(ch, cw) < 16:
            break
        nh, nw = max(4, (ch + 1) // 2), max(4, (cw + 1) // 2)
        pv = cv2.GaussianBlur(pyr_v[-1], (0, 0), 1.0)
        pw = cv2.GaussianBlur(pyr_w[-1], (0, 0), 1.0)
        pyr_v.append(cv2.resize(pv, (nw, nh), interpolation=cv2.INTER_AREA))
        pyr_w.append(cv2.resize(pw, (nw, nh), interpolation=cv2.INTER_AREA))

    valid_core = vw > 0.3
    global_med = float(np.median(values[valid_core])) if np.any(valid_core) else float(np.median(values))
    cur = np.where(pyr_w[-1] > 1e-4, pyr_v[-1] / np.maximum(pyr_w[-1], 1e-5), global_med).astype(np.float32)
    for lvl in range(len(pyr_w) - 2, -1, -1):
        th, tw = pyr_w[lvl].shape[:2]
        up = cv2.resize(cur, (tw, th), interpolation=cv2.INTER_LINEAR)
        w_l = pyr_w[lvl]
        v_l = pyr_v[lvl]
        blend = np.clip(w_l * np.float32(1.35), 0.0, 1.0)
        local_est = np.where(w_l > 1e-4, v_l / np.maximum(w_l, 1e-4), up)
        cur = local_est * blend + up * (1.0 - blend)
        cur = cv2.GaussianBlur(cur, (0, 0), 0.9)
    cur = values * vw + cur * (1.0 - vw)
    return cv2.GaussianBlur(cur, (0, 0), 1.4).astype(np.float32)


def _fill_external_contours(mask_u8: Mask) -> Mask:
    """Solid-fill interior holes (e.g. eye cutouts) inside binary lens masks."""
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask_u8)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=-1)
    return filled


def _trace_polar_lens_masks(
    lab: NDArray[np.float32],
    landmarks: Landmarks,
    frame_mask_u8: Mask | None,
    cheek_ref_l: float,
    cheek_ref_a: float,
    cheek_ref_b: float,
) -> tuple[FloatMap, FloatMap, Mask, FloatMap, int]:
    """Trace convex left/right eyeglass lens openings and luminance-aware rim guard via polar rays."""
    h, w = lab.shape[:2]
    empty_u8 = np.zeros((h, w), dtype=np.uint8)
    empty_f = np.zeros((h, w), dtype=np.float32)
    if len(landmarks) < max(FACE_OVAL) + 1:
        return empty_f, empty_f, empty_u8, empty_f, 0

    right_eye = np.mean(landmarks[list(_RIGHT_EYE_INDICES)], axis=0)
    left_eye = np.mean(landmarks[list(_LEFT_EYE_INDICES)], axis=0)
    eye_dist = float(np.linalg.norm(left_eye - right_eye))
    if eye_dist < 14.0:
        return empty_f, empty_f, empty_u8, empty_f, 0

    right_axis, down_axis, _ = face_axes(landmarks)
    eye_mid = (right_eye + left_eye) * 0.5
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(a_ch, b_ch)
    color_dist_cheek = np.hypot(a_ch - cheek_ref_a, b_ch - cheek_ref_b)
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad = np.hypot(gx, gy)

    eye_core = np.zeros((h, w), dtype=np.uint8)
    for e_idx in (_RIGHT_EYE_INDICES, _LEFT_EYE_INDICES):
        hull = cv2.convexHull(np.rint(landmarks[list(e_idx)]).astype(np.int32))
        cv2.fillConvexPoly(eye_core, hull, 255)
    eye_pad = max(3, round(eye_dist * 0.08))
    eye_core_d = cv2.dilate(eye_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eye_pad * 2 + 1,) * 2))

    brow_core = np.zeros((h, w), dtype=np.uint8)
    for b_idx in (_RIGHT_BROW_INDICES, _LEFT_BROW_INDICES):
        hull = cv2.convexHull(np.rint(landmarks[list(b_idx)]).astype(np.int32))
        cv2.fillConvexPoly(brow_core, hull, 255)
    brow_pad = max(2, round(eye_dist * 0.03))
    brow_d = cv2.dilate(brow_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (brow_pad * 2 + 1,) * 2))

    has_frame_seed = frame_mask_u8 is not None and frame_mask_u8.shape == (h, w) and np.any(frame_mask_u8 > 40)
    frame_seed = (frame_mask_u8 > 40).astype(np.float32) if has_frame_seed else empty_f
    dark_rim = ((light < min(43.0, cheek_ref_l * 0.65)) & (eye_core_d == 0) & (chroma < 17.0)).astype(np.float32)
    in_brow = brow_d > 0
    dark_rim[in_brow] = np.where((light[in_brow] < 25.0) & (grad[in_brow] > 9.0), dark_rim[in_brow], 0.0)
    dark_edge = smoothstep(grad, 4.5, 14.0)
    rim_score = np.clip(np.maximum(frame_seed * 1.4, dark_rim * (0.35 + 0.75 * dark_edge)), 0.0, 1.5)

    lens_total = np.zeros((h, w), dtype=np.uint8)
    rim_band_total = np.zeros((h, w), dtype=np.uint8)
    total_hits = 0
    n_ang = 72
    angles = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False, dtype=np.float32)

    for eye_center, side_sign in ((right_eye, -1.0), (left_eye, 1.0)):
        center = eye_center + down_axis * (eye_dist * 0.14)
        radii = np.zeros(n_ang, dtype=np.float32)
        confs = np.zeros(n_ang, dtype=np.float32)
        prior = np.zeros(n_ang, dtype=np.float32)
        seed_hits = 0

        for k, ang in enumerate(angles):
            u_along = float(np.cos(ang))
            u_down = float(np.sin(ang))
            d_vec = right_axis * u_along + down_axis * u_down
            is_inner = (u_along * (-side_sign)) > 0.2
            r_min = eye_dist * (0.21 if abs(u_down) > 0.4 else 0.24)
            rx_p = eye_dist * (0.38 if is_inner else 0.49)
            ry_p = eye_dist * (0.38 if u_down < 0.0 else 0.50)
            r_prior = 1.0 / float(np.hypot(u_along / rx_p, u_down / ry_p))
            prior[k] = r_prior

            r_max = eye_dist * (0.48 if is_inner else (0.62 if u_down < -0.2 else 0.74))
            if u_along * (-side_sign) > 0.05:
                c_along = float(np.dot(center - eye_mid, right_axis))
                dist_to_mid = max(eye_dist * 0.16, abs(c_along) - eye_dist * 0.04)
                r_max = min(r_max, dist_to_mid / max(0.05, abs(u_along)))

            rs = np.arange(r_min, r_max, 1.0, dtype=np.float32)
            if len(rs) < 4:
                radii[k] = r_prior
                continue
            xs_r = np.rint(center[0] + d_vec[0] * rs).astype(np.int32)
            ys_r = np.rint(center[1] + d_vec[1] * rs).astype(np.int32)
            valid = (xs_r >= 0) & (xs_r < w) & (ys_r >= 0) & (ys_r < h)
            if not np.any(valid):
                radii[k] = r_prior
                continue
            rs, xs_r, ys_r = rs[valid], xs_r[valid], ys_r[valid]
            scores = rim_score[ys_r, xs_r]
            hits = np.where(scores > 0.58)[0]
            if len(hits) > 0:
                h0 = int(hits[0])
                h_end = min(len(rs), h0 + max(4, round(eye_dist * 0.08)))
                run_end = h0
                while run_end < len(rs) and scores[run_end] > 0.35:
                    run_end += 1
                run_w = run_end - h0
                hit_seed = bool(has_frame_seed and np.any(frame_seed[ys_r[h0:h_end], xs_r[h0:h_end]] > 0.2))
                if hit_seed:
                    seed_hits += 1
                if hit_seed or run_w <= eye_dist * 0.20:
                    radii[k] = rs[h0]
                    confs[k] = 1.0 if hit_seed else 0.8
                else:
                    radii[k] = rs[h0]
                    confs[k] = 0.35
            else:
                radii[k] = r_prior
                confs[k] = 0.0

        good_cnt = int(np.count_nonzero(confs >= 0.5))
        if good_cnt < 12 and seed_hits < 4:
            continue
        total_hits += good_cnt

        out_r = radii.copy()
        for k in range(n_ang):
            if confs[k] < 0.5:
                d_ang = np.abs(np.arctan2(np.sin(angles - angles[k]), np.cos(angles - angles[k])))
                w_k = confs * np.exp(-(d_ang**2) / (2.0 * 0.45**2))
                w_sum = float(w_k.sum())
                if w_sum > 1e-4:
                    ratio = float((w_k * (radii / np.maximum(prior, 1.0))).sum()) / w_sum
                    out_r[k] = float(np.clip(prior[k] * ratio, eye_dist * 0.24, eye_dist * 0.74))
        pad = 4
        wrapped = np.concatenate([out_r[-pad:], out_r, out_r[:pad]])
        med = np.array([np.median(wrapped[i : i + 5]) for i in range(pad - 2, pad - 2 + n_ang)], dtype=np.float32)
        wrapped2 = np.concatenate([med[-pad:], med, med[:pad]])
        kern = np.array([0.06, 0.24, 0.40, 0.24, 0.06], dtype=np.float32)
        smooth_r = np.convolve(wrapped2, kern, mode="valid")[pad - 2 : pad - 2 + n_ang]

        pts_in = np.array(
            [
                center + (right_axis * float(np.cos(a)) + down_axis * float(np.sin(a))) * max(4.0, float(smooth_r[k]) + 1.0)
                for k, a in enumerate(angles)
            ],
            dtype=np.float32,
        )
        hull_in = cv2.convexHull(np.rint(pts_in).astype(np.int32))
        lens_eye = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(lens_eye, hull_in, 255)

        rim_r = max(3, min(10, round(eye_dist * 0.055)))
        rk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim_r * 2 + 1, rim_r * 2 + 1))
        rim_inner = cv2.erode(lens_eye, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        rim_eye = cv2.subtract(cv2.dilate(lens_eye, rk), rim_inner)

        lens_total = cv2.bitwise_or(lens_total, lens_eye)
        rim_band_total = cv2.bitwise_or(rim_band_total, rim_eye)

    if total_hits == 0 or not np.any(lens_total):
        return empty_f, empty_f, empty_u8, empty_f, 0

    rim_zone = (rim_band_total > 0) | (frame_seed > 0.2)
    is_dark_rim_px = (light < min(45.0, cheek_ref_l * 0.68)) & (chroma < 18.0)
    is_colored_rim_px = (frame_seed > 0.5) & (grad > 10.0) & (color_dist_cheek > 18.0)
    outer_rim = (rim_band_total > 0) & (lens_total == 0)
    phys_frame = ((rim_zone & (is_dark_rim_px | is_colored_rim_px)) | outer_rim).astype(np.float32)
    frame_guard = cv2.GaussianBlur(phys_frame, (0, 0), 0.65)
    # Never let frame_guard bleed protection onto bright white glare right inside the inner rim.
    inner_bright_glare = (lens_total > 0) & (light > max(56.0, cheek_ref_l * 0.85)) & (chroma < 18.0)
    frame_guard = np.where(inner_bright_glare, frame_guard * np.float32(0.25), frame_guard)

    lens_f = cv2.GaussianBlur(lens_total.astype(np.float32) / 255.0, (0, 0), 0.85)
    return np.clip(lens_f, 0.0, 1.0), np.clip(frame_guard, 0.0, 1.0), lens_total, phys_frame, total_hits


def _resolve_lens_interior_mask(
    shape: tuple[int, int],
    landmarks: Landmarks,
    face_width: float,
    face_parsing: FaceParsingMaps | None,
    eyeglass_shadow_mask: FloatMap | None,
    *,
    lab: NDArray[np.float32] | None = None,
    eyeglass_frame_mask: Mask | None = None,
    cheek_ref_lab: tuple[float, float, float] = (65.0, 14.0, 16.0),
) -> tuple[FloatMap, FloatMap, Mask, FloatMap] | None:
    """Return `(lens_interior, frame_guard, lens_u8, phys_frame)` when eyeglasses are detected, else None."""
    h, w = shape
    frame_guard = np.zeros((h, w), dtype=np.float32)
    phys_frame = np.zeros((h, w), dtype=np.float32)
    lens_u8 = np.zeros((h, w), dtype=np.uint8)
    lens_raw: FloatMap | None = None

    has_parsing_glasses = face_parsing is not None and float(face_parsing.eyeglass_region.max()) > 0.25
    has_shadow_glasses = eyeglass_shadow_mask is not None and float(eyeglass_shadow_mask.max()) > 0.22
    has_frame_glasses = eyeglass_frame_mask is not None and eyeglass_frame_mask.shape == (h, w) and int(eyeglass_frame_mask.max()) > 60

    if has_parsing_glasses and face_parsing is not None:
        reg = (face_parsing.eyeglass_region > 0.25).astype(np.uint8) * 255
        if int(np.count_nonzero(reg)) >= max(36, int((face_width * 0.08) ** 2)):
            pad_close = max(3, min(19, round(face_width * 0.018)))
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_close * 2 + 1, pad_close * 2 + 1))
            filled = _fill_external_contours(cv2.morphologyEx(reg, cv2.MORPH_CLOSE, k_close))
            frame_bin = (face_parsing.eyeglass_frame > 0.22).astype(np.uint8) * 255
            if has_frame_glasses and eyeglass_frame_mask is not None:
                frame_bin = cv2.bitwise_or(frame_bin, (eyeglass_frame_mask > 80).astype(np.uint8) * 255)
            if np.any(frame_bin):
                pad_f = max(1, min(10, round(face_width * 0.008)))
                kf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_f * 2 + 1, pad_f * 2 + 1))
                dil_f = cv2.dilate(frame_bin, kf)
                phys_frame = (dil_f > 0).astype(np.float32)
                frame_guard = cv2.GaussianBlur(phys_frame, (0, 0), max(0.8, pad_f * 0.55))
            lens_u8 = filled
            lens_raw = np.clip((filled.astype(np.float32) / 255.0) * (1.0 - np.clip(frame_guard * 1.20, 0.0, 1.0)), 0.0, 1.0)
    elif has_shadow_glasses or has_frame_glasses:
        # Without SegFormer: first trace exact convex left/right rims via polar rays when physical rims exist.
        polar_ok = False
        if lab is not None and len(landmarks) >= max(FACE_OVAL) + 1:
            p_lens, p_fg, p_u8, p_phys, hits = _trace_polar_lens_masks(
                lab,
                landmarks,
                eyeglass_frame_mask,
                cheek_ref_lab[0],
                cheek_ref_lab[1],
                cheek_ref_lab[2],
            )
            if hits >= 12 and int(np.count_nonzero(p_u8)) >= max(36, int((face_width * 0.07) ** 2)):
                lens_raw = p_lens
                frame_guard = p_fg
                lens_u8 = p_u8
                phys_frame = p_phys
                polar_ok = True

        if not polar_ok and eyeglass_shadow_mask is not None and has_shadow_glasses:
            shad = (eyeglass_shadow_mask > 0.20).astype(np.uint8) * 255
            if int(np.count_nonzero(shad)) >= max(36, int((face_width * 0.07) ** 2)):
                pad_e = max(5, min(28, round(face_width * 0.045)))
                ke = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_e * 2 + 1, pad_e * 2 + 1))
                closed = _fill_external_contours(cv2.morphologyEx(shad, cv2.MORPH_CLOSE, ke))
                lens_u8 = closed
                lens_raw = cv2.GaussianBlur(closed.astype(np.float32) / 255.0, (0, 0), max(1.2, pad_e * 0.20))
                if has_frame_glasses and eyeglass_frame_mask is not None:
                    phys_frame = (eyeglass_frame_mask > 80).astype(np.float32)
                    frame_guard = cv2.GaussianBlur(phys_frame, (0, 0), 0.9)

    if lens_raw is None or float(lens_raw.max()) < 0.25:
        return None
    lens_soft = cv2.GaussianBlur(lens_raw, (0, 0), max(0.85, min(2.2, face_width * 0.005)))
    return np.clip(lens_soft, 0.0, 1.0), np.clip(frame_guard, 0.0, 1.0), lens_u8, phys_frame


def remove_eyeglass_glare(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    strength: float,
    face_parsing: FaceParsingMaps | None = None,
    eyeglass_frame_mask: Mask | None = None,
    eyeglass_shadow_mask: FloatMap | None = None,
    sticker_mask: Mask | None = None,
    inpainter: Any = None,
) -> RGBImage:
    """Suppress anti-reflective coating tints and diffuse/textured specular veils inside eyeglass lenses.

    Strictly gated by AI/accessory eyeglass detection: subjects without glasses return immediately untouched.
    Uses per-lens polar rim enclosure (when SegFormer is absent), physical eye veiling-glare inversion over
    eyes/lids/brows/outer-hair, and multi-scale clean-skin harmonic reconstruction + matched cheek pore grain
    over heavy lens reflections while preserving rigid eyeglass rims, natural pinpoint iris catchlights,
    double-eyelid anatomy, and facial stickers outside the lenses.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0 or not np.any(skin_mask):
        return image.copy()

    h, w = image.shape[:2]
    face_width = effective_face_width(landmarks, skin_mask)
    if face_width < 24.0:
        return image.copy()

    lab = rgb_to_lab(image)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(a_ch, b_ch)

    has_full_landmarks = len(landmarks) >= max(FACE_OVAL) + 1
    if has_full_landmarks:
        right_eye = np.mean(landmarks[list(_RIGHT_EYE_INDICES)], axis=0)
        left_eye = np.mean(landmarks[list(_LEFT_EYE_INDICES)], axis=0)
        eye_dist = max(14.0, float(np.linalg.norm(left_eye - right_eye)))
        right_axis, down_axis, _ = face_axes(landmarks)
        eye_mid = (right_eye + left_eye) * 0.5
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        down = (xx - eye_mid[0]) * down_axis[0] + (yy - eye_mid[1]) * down_axis[1]
        cheek_samp = (skin_mask > 150) & (down > eye_dist * 0.72)
    else:
        eye_dist = max(14.0, face_width * 0.44)
        right_axis = np.array([1.0, 0.0], dtype=np.float32)
        down_axis = np.array([0.0, 1.0], dtype=np.float32)
        eye_mid = np.array([w * 0.5, h * 0.42], dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        down = yy - eye_mid[1]
        cheek_samp = skin_mask > 150

    if int(np.count_nonzero(cheek_samp)) < 32:
        cheek_samp = skin_mask > 150
    if int(np.count_nonzero(cheek_samp)) < 16:
        return image.copy()

    cheek_ref_l = float(np.median(light[cheek_samp]))
    cheek_ref_a = float(np.median(a_ch[cheek_samp]))
    cheek_ref_b = float(np.median(b_ch[cheek_samp]))

    resolved = _resolve_lens_interior_mask(
        (h, w),
        landmarks,
        face_width,
        face_parsing,
        eyeglass_shadow_mask,
        lab=lab,
        eyeglass_frame_mask=eyeglass_frame_mask,
        cheek_ref_lab=(cheek_ref_l, cheek_ref_a, cheek_ref_b),
    )
    if resolved is None:
        return image.copy()
    lens_mask, frame_guard, lens_u8, phys_frame = resolved

    s_eff = float(s**0.78)
    catch_guard = _iris_catchlight_guard((h, w), landmarks, light)
    # Stickers outside glasses stay untouched; inside a lens, only vivid colored decals (not white glare sparkles) are shielded.
    vivid_decal = np.zeros((h, w), dtype=np.float32)
    if sticker_mask is not None and np.any(sticker_mask > 16):
        cheek_ref_c_init = max(6.0, float(np.hypot(cheek_ref_a, cheek_ref_b)))
        is_vivid_inside = (sticker_mask > 16) & (chroma > cheek_ref_c_init + 12.0)
        if np.any(is_vivid_inside):
            vivid_decal = cv2.GaussianBlur(is_vivid_inside.astype(np.float32), (0, 0), 1.0)

    safe_lens = np.clip(
        lens_mask
        * (1.0 - np.clip(frame_guard * 1.15, 0.0, 1.0))
        * (1.0 - catch_guard)
        * (1.0 - np.clip(vivid_decal * 1.3, 0.0, 1.0)),
        0.0,
        1.0,
    )
    if float(safe_lens.max()) < 0.08:
        return image.copy()

    # Build anatomical orbital masks so double-eyelid creases, eye sockets, inner/outer corners & brows stay authentic.
    eye_open = np.zeros((h, w), dtype=np.uint8)
    upper_socket = np.zeros((h, w), dtype=np.uint8)
    brow_bin = np.zeros((h, w), dtype=np.uint8)
    if has_full_landmarks:
        for e_idx, b_idx in ((_RIGHT_EYE_INDICES, _RIGHT_BROW_INDICES), (_LEFT_EYE_INDICES, _LEFT_BROW_INDICES)):
            ep = landmarks[list(e_idx)]
            bp = landmarks[list(b_idx)]
            cv2.fillConvexPoly(eye_open, cv2.convexHull(np.rint(ep).astype(np.int32)), 255)
            cv2.fillConvexPoly(brow_bin, cv2.convexHull(np.rint(bp).astype(np.int32)), 255)
            ec = np.mean(ep, axis=0)
            sock_pts = list(bp)
            for p in ep:
                rel = p - ec
                along_p = float(np.dot(rel, right_axis))
                down_p = float(np.dot(rel, down_axis))
                p_adj = p + right_axis * (float(np.sign(along_p)) * eye_dist * 0.028)
                if down_p > 0.0:
                    p_adj = p_adj + down_axis * (eye_dist * 0.020)
                sock_pts.append(p_adj)
            cv2.fillConvexPoly(upper_socket, cv2.convexHull(np.rint(np.array(sock_pts)).astype(np.int32)), 255)
    if face_parsing is not None and face_parsing.eyes is not None and face_parsing.eyes.shape == (h, w):
        eye_open = np.maximum(eye_open, (face_parsing.eyes > 0.35).astype(np.uint8) * 255)
    if face_parsing is not None and face_parsing.eyebrows is not None and face_parsing.eyebrows.shape == (h, w):
        brow_bin = np.maximum(brow_bin, (face_parsing.eyebrows > 0.35).astype(np.uint8) * 255)

    eye_open_soft = cv2.GaussianBlur(eye_open.astype(np.float32) / 255.0, (0, 0), max(0.9, eye_dist * 0.012))
    socket_soft = cv2.GaussianBlur(upper_socket.astype(np.float32) / 255.0, (0, 0), max(2.6, eye_dist * 0.038))
    brow_soft = cv2.GaussianBlur(brow_bin.astype(np.float32) / 255.0, (0, 0), max(1.4, eye_dist * 0.020))

    # 1) Estimate clean spatially-varying reference skin field from clean cheek/nose skin adjacent to the frames.
    dil_r = max(3, round(eye_dist * 0.045))
    lens_dil = cv2.dilate(lens_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r * 2 + 1,) * 2))
    near_r = max(12, round(eye_dist * 0.42))
    near_ring = cv2.dilate(lens_dil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near_r * 2 + 1,) * 2))
    sticker_out = ((sticker_mask > 16) & (lens_dil == 0)) if sticker_mask is not None else np.zeros((h, w), dtype=bool)
    base_clean = (
        (skin_mask > 150).astype(np.float32)
        * (lens_dil == 0).astype(np.float32)
        * (1.0 - np.clip(frame_guard * 1.4, 0.0, 1.0))
        * (1.0 - np.clip(socket_soft * 1.3, 0.0, 1.0))
        * (1.0 - sticker_out.astype(np.float32))
        * smoothstep(light, max(30.0, cheek_ref_l - 15.0), max(42.0, cheek_ref_l - 5.0))
    )
    if int(np.count_nonzero(base_clean > 0.25)) < 32:
        base_clean = (
            (skin_mask > 140).astype(np.float32)
            * (lens_mask < 0.15).astype(np.float32)
            * (1.0 - np.clip(frame_guard * 1.3, 0.0, 1.0))
        )
    if int(np.count_nonzero(base_clean > 0.20)) < 16:
        base_clean = (skin_mask > 140).astype(np.float32)

    near_face_skin = base_clean * np.where(near_ring > 0, np.float32(1.0), np.float32(0.22))
    clean_l = _push_pull_skin_fill(light, near_face_skin, levels=4)
    clean_a = _push_pull_skin_fill(a_ch, near_face_skin, levels=4)
    clean_b = _push_pull_skin_fill(b_ch, near_face_skin, levels=4)
    clean_c = np.maximum(np.float32(6.0), np.hypot(clean_a, clean_b))

    # 2) Physical veiling-glare inversion across eyes, double eyelids, eye sockets, brows & outer lens hair.
    src_f = image.astype(np.float32) / 255.0
    dehazed_f = src_f.copy()
    has_eye_veil = False
    if has_full_landmarks:
        for e_idx, iris_idx in (
            (_RIGHT_EYE_INDICES, _RIGHT_IRIS_INDICES),
            (_LEFT_EYE_INDICES, _LEFT_IRIS_INDICES),
        ):
            ep_arr = landmarks[list(e_idx)]
            ehull = cv2.convexHull(np.rint(ep_arr).astype(np.int32))
            em = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(em, ehull, 255)
            e_bool = (em > 0) & (safe_lens > 0.35)
            if int(np.count_nonzero(e_bool)) < 16:
                continue
            p08 = np.percentile(src_f[e_bool], 8, axis=0).astype(np.float32)
            # Natural un-veiled dark pupil/lash floor sits around ~0.07..0.11; only invert genuine milky haze above 0.115.
            target_black = np.float32(0.115)
            veil_rgb = np.maximum(np.float32(0.0), p08 - target_black)
            veil_luma = float(np.mean(veil_rgb))
            if veil_luma <= 0.03:
                continue
            has_eye_veil = True
            v_est = float(np.clip(veil_luma / 0.90, 0.0, 0.44))
            ec = np.mean(ep_arr, axis=0)
            d_eye = np.hypot(xx - ec[0], yy - ec[1])
            local_w = (1.0 - smoothstep(d_eye, eye_dist * 0.44, eye_dist * 0.74)) * safe_lens
            brow_atten = 1.0 - 0.55 * brow_soft
            eye_vs_lid = 0.62 + 0.38 * eye_open_soft
            w_eff = np.clip(local_w * s_eff * brow_atten * eye_vs_lid * (1.0 - catch_guard * 0.85), 0.0, 0.92)
            denom = np.maximum(np.float32(0.54), np.float32(1.0) - np.float32(v_est * 0.85) * w_eff)
            luma_src = 0.299 * src_f[:, :, 0] + 0.587 * src_f[:, :, 1] + 0.114 * src_f[:, :, 2]
            sclera_keep = smoothstep(luma_src, 0.74, 0.94)
            sub_vec = veil_rgb[None, None, :] * (w_eff * (1.0 - 0.45 * sclera_keep))[:, :, None]
            dehazed_i = np.clip((src_f - sub_vec) / denom[:, :, None], 0.0, 1.0)

            # Softly clean broad cloudy glare patches sitting directly on top of the iris while preserving pinpoint glints.
            if len(landmarks) > max(473, *iris_idx):
                ring_pts = landmarks[list(iris_idx)]
                ring_c = np.mean(ring_pts, axis=0)
                _, _, ebw, ebh = cv2.boundingRect(ehull)
                if float(np.linalg.norm(ring_c - ec)) <= max(ebw, ebh) * 0.75:
                    ic = ring_c
                    ir_r = max(2.5, float(np.median(np.linalg.norm(ring_pts - ic, axis=1))))
                else:
                    c468, c473 = landmarks[468], landmarks[473]
                    ic = c468 if float(np.linalg.norm(c468 - ec)) <= float(np.linalg.norm(c473 - ec)) else c473
                    ir_r = max(2.5, min(ebw, ebh) * 0.36)
                iris_m = np.zeros((h, w), dtype=np.uint8)
                cv2.circle(
                    iris_m,
                    (int(round(float(ic[0]))), int(round(float(ic[1])))),
                    max(2, round(ir_r * 1.05)),
                    255,
                    -1,
                )
                iris_m &= em
                ib = iris_m > 0
                if int(np.count_nonzero(ib)) >= 12:
                    d_luma = 0.299 * dehazed_i[:, :, 0] + 0.587 * dehazed_i[:, :, 1] + 0.114 * dehazed_i[:, :, 2]
                    ir_p25 = float(np.percentile(d_luma[ib], 25))
                    broad_iris_glare = ib & (d_luma > max(0.32, ir_p25 + 0.14))
                    glare_frac = float(np.count_nonzero(broad_iris_glare)) / max(1, int(np.count_nonzero(ib)))
                    if glare_frac > 0.16:
                        peak_l = float(np.max(d_luma[ib]))
                        pinpoint = ib & (d_luma > max(0.70, peak_l - 0.10))
                        if float(np.count_nonzero(pinpoint)) / max(1, int(np.count_nonzero(ib))) < 0.12:
                            pin_soft = cv2.GaussianBlur(pinpoint.astype(np.float32), (0, 0), 0.85)
                        else:
                            pin_soft = np.zeros((h, w), dtype=np.float32)
                        ir_dark_rgb = np.percentile(dehazed_i[ib], 22, axis=0).astype(np.float32)
                        haze_w = (
                            cv2.GaussianBlur(broad_iris_glare.astype(np.float32), (0, 0), max(0.9, ir_r * 0.16))
                            * (iris_m.astype(np.float32) / 255.0)
                            * (1.0 - np.clip(pin_soft * 1.5, 0.0, 1.0))
                            * s_eff
                            * 0.58
                        )
                        dehazed_i = dehazed_i * (1.0 - haze_w[:, :, None]) + ir_dark_rgb[None, None, :] * haze_w[:, :, None]

            half_w = np.clip(local_w, 0.0, 1.0)[:, :, None]
            dehazed_f = dehazed_f * (1.0 - half_w) + dehazed_i * half_w

    dehazed_u8 = np.rint(np.clip(dehazed_f * 255.0, 0.0, 255.0)).astype(np.uint8)
    d_lab = rgb_to_lab(dehazed_u8)
    d_l, d_a, d_b = d_lab[:, :, 0], d_lab[:, :, 1], d_lab[:, :, 2]

    # 3) Protect true dark hair/background behind oversized outer rims (strictly inside lens, never bleeding from frame).
    strict_inside = (lens_u8 > 0) & (phys_frame < 0.25)
    outer_hair_raw = (
        strict_inside.astype(np.float32)
        * smoothstep(clean_l - light, 11.0, 24.0)
        * smoothstep(50.0 - light, 0.0, 16.0)
        * (1.0 - smoothstep(chroma, 11.0, 20.0))
    )
    outer_hair_soft = cv2.GaussianBlur(outer_hair_raw, (0, 0), max(1.0, eye_dist * 0.012)) * (
        1.0 - smoothstep(light, 48.0, 62.0)
    )

    # 4) Multi-cue glare estimation (AR coating tints + global skin-referenced white/milky veil + neural micro-model).
    l_excess = light - clean_l
    c_drop = np.clip((clean_c - chroma) / np.maximum(np.float32(6.0), clean_c), 0.0, 1.0)
    green_tint = np.maximum(np.float32(0.0), (clean_a - np.float32(2.5)) - a_ch)
    blue_tint = np.maximum(np.float32(0.0), (clean_b - np.float32(3.5)) - b_ch)
    tint_luma_gate = smoothstep(light, max(16.0, cheek_ref_l * 0.25), max(30.0, cheek_ref_l * 0.45))
    coating_raw = np.clip(
        np.maximum(
            smoothstep(green_tint, 3.2, 12.5),
            smoothstep(blue_tint, 4.5, 15.5) * np.float32(0.95),
        )
        * tint_luma_gate,
        0.0,
        1.0,
    )
    bright_veil = smoothstep(l_excess, 2.0, 12.0) * (np.float32(0.38) + np.float32(0.62) * smoothstep(c_drop, 0.05, 0.36))
    # Require L near/above clean_l so naturally cooler/darker upper eye-socket shadows are not misread as white veil.
    milky_veil = smoothstep(c_drop, 0.16, 0.46) * smoothstep(l_excess, -6.5, 1.5) * smoothstep(light, 38.0, 56.0)
    veil_raw = np.clip(np.maximum(bright_veil, milky_veil), 0.0, 1.0)

    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_deglare = get_builtin_micro_suite().predict_eyeglass_deglare(image, safe_lens)
    nn_prob: FloatMap | None = None
    nn_res: NDArray[np.float32] | None = None
    if nn_deglare is not None:
        nn_prob, nn_res = nn_deglare

    extreme_white_streak = smoothstep(l_excess, 5.5, 15.0) * smoothstep(c_drop, 0.18, 0.45)
    anat_protect = np.clip(
        np.maximum(
            eye_open_soft,
            np.maximum(socket_soft, brow_soft) * (1.0 - extreme_white_streak * 0.85),
        ),
        0.0,
        1.0,
    )
    lower_cheek_region = smoothstep(down, eye_dist * 0.01, eye_dist * 0.11)
    lower_lash_prot = cv2.GaussianBlur(eye_open.astype(np.float32) / 255.0, (0, 0), max(1.4, eye_dist * 0.018))
    effective_eye_prot = anat_protect * (1.0 - lower_cheek_region) + lower_lash_prot * lower_cheek_region

    skin_zone = np.clip(
        safe_lens * (1.0 - effective_eye_prot) * (1.0 - np.clip(outer_hair_soft * 1.15, 0.0, 1.0)),
        0.0,
        1.0,
    )
    nn_gated = (
        nn_prob * np.float32(0.80) * smoothstep(l_excess, -5.0, 4.0)
        if nn_prob is not None
        else np.zeros((h, w), dtype=np.float32)
    )
    dense_seed = np.clip(np.maximum(veil_raw, nn_gated), 0.0, 1.0) * skin_zone
    close_r = max(3, min(11, round(eye_dist * 0.055)))
    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1))
    dense_closed = cv2.morphologyEx((dense_seed > 0.28).astype(np.uint8) * 255, cv2.MORPH_CLOSE, ck)
    dense_env = cv2.GaussianBlur(dense_closed.astype(np.float32) / 255.0, (0, 0), max(1.8, eye_dist * 0.022))

    opaque_raw = np.clip(
        np.maximum(
            veil_raw,
            dense_env
            * smoothstep(light, 34.0, 52.0)
            * (np.float32(0.45) + np.float32(0.55) * smoothstep(c_drop, 0.08, 0.34)),
        ),
        0.0,
        1.0,
    )
    opaque_soft = np.clip(cv2.GaussianBlur(opaque_raw, (0, 0), max(1.0, eye_dist * 0.012)) * skin_zone, 0.0, 1.0)
    glare_raw = np.maximum.reduce([coating_raw, veil_raw, opaque_raw, nn_gated])
    glare_soft = np.clip(cv2.GaussianBlur(glare_raw, (0, 0), max(0.9, eye_dist * 0.010)) * skin_zone, 0.0, 1.0)

    if float(glare_soft.max()) < 0.04 and not has_eye_veil:
        return image.copy()

    # 5) Reconstruct clean skin over glare zones with subject-matched natural pore micro-texture & orbital depth.
    fine_sigma = max(0.9, min(2.0, face_width * 0.0055))
    l_low = _fast_gaussian_blur(light, fine_sigma)
    l_high = light - l_low

    clean_cheek_bool = (base_clean > 0.5) & (down > eye_dist * 0.65)
    if int(np.count_nonzero(clean_cheek_bool)) < 48:
        clean_cheek_bool = base_clean > 0.5
    pore_std = float(np.std(l_high[clean_cheek_bool])) if np.any(clean_cheek_bool) else 1.2
    pore_std = float(np.clip(pore_std, 0.55, 3.2))

    seed = int(round(float(eye_mid[0]) * 37.0 + float(eye_mid[1]) * 91.0 + h * 13 + w * 7)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((h, w), dtype=np.float32)
    n1 = cv2.GaussianBlur(noise, (0, 0), max(0.55, fine_sigma * 0.45))
    n2 = cv2.GaussianBlur(n1, (0, 0), fine_sigma * 1.55)
    n3 = cv2.GaussianBlur(n2, (0, 0), fine_sigma * 3.4)
    band_fine = n1 - n2
    band_mid = n2 - n3
    pore_synth = (
        (band_fine / max(float(np.std(band_fine)), 1e-5)) * (pore_std * 0.90)
        + (band_mid / max(float(np.std(band_mid)), 1e-5)) * (pore_std * 0.38)
    )

    # Subtle authentic aegyo-sal cushion + orbital groove right below lower lashes so eyes stay grounded in 3D.
    if np.any(eye_open):
        dist_from_eye = cv2.distanceTransform((eye_open == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        below_eye = smoothstep(down, eye_dist * 0.02, eye_dist * 0.12)
        aegyo_hi = (
            np.exp(-((dist_from_eye - eye_dist * 0.045) ** 2) / (2.0 * (eye_dist * 0.025) ** 2))
            * below_eye
            * skin_zone
            * np.float32(1.4)
        )
        aegyo_sh = (
            np.exp(-((dist_from_eye - eye_dist * 0.105) ** 2) / (2.0 * (eye_dist * 0.040) ** 2))
            * below_eye
            * skin_zone
            * np.float32(2.4)
        )
    else:
        aegyo_hi = np.zeros((h, w), dtype=np.float32)
        aegyo_sh = np.zeros((h, w), dtype=np.float32)

    dl_broad = _fast_gaussian_blur(d_l, max(5.0, face_width * 0.075))
    natural_shade_offset = np.clip(dl_broad - clean_l, -2.5, 2.2) * np.float32(0.30)

    alpha_skin_full = np.clip(glare_soft * 0.96, 0.0, 0.96)
    alpha_opaque_full = np.clip(opaque_soft * 0.95, 0.0, 0.95)

    # Warm any residual cool milky tint on the upper eyelid / orbital socket when milky eye veil was present.
    base_a = d_a
    base_b = d_b
    if has_eye_veil:
        upper_cool_fix = np.clip(
            (1.0 - lower_cheek_region) * (1.0 - eye_open_soft) * (1.0 - brow_soft) * safe_lens * s_eff * 0.55,
            0.0,
            0.65,
        )
        base_a = base_a + np.maximum(np.float32(0.0), clean_a - base_a) * upper_cool_fix
        base_b = base_b + np.maximum(np.float32(0.0), clean_b - base_b) * upper_cool_fix
    else:
        # Still gently neutralize AR coating color cast over eyes/sockets if present without white milky veil.
        eye_coat_w = np.clip(coating_raw * safe_lens * s_eff * 0.85 * (1.0 - eye_open_soft * 0.45), 0.0, 0.85)
        target_eye_a = clean_a * (1.0 - eye_open_soft * 0.72)
        target_eye_b = clean_b * (1.0 - eye_open_soft * 0.72)
        base_a = base_a + (target_eye_a - base_a) * eye_coat_w
        base_b = base_b + (target_eye_b - base_b) * eye_coat_w
    base_rgb_f = lab_to_rgb(np.stack((np.clip(d_l, 0.0, 100.0), base_a, base_b), axis=-1)).astype(np.float32)

    target_l_trans = np.minimum(l_low, np.maximum(clean_l + 0.8, l_low - 28.0))
    l_trans = l_low + (target_l_trans - l_low) * alpha_skin_full + l_high * (1.0 - 0.55 * alpha_skin_full)
    target_l_opaque = clean_l + natural_shade_offset + aegyo_hi - aegyo_sh + pore_synth
    new_l = l_trans * (1.0 - alpha_opaque_full) + target_l_opaque * alpha_opaque_full

    ab_alpha_full = np.clip(
        np.maximum(coating_raw * skin_zone * 0.96, np.maximum(alpha_skin_full * 0.92, alpha_opaque_full * 0.96)),
        0.0,
        0.97,
    )
    new_a = a_ch + (clean_a - a_ch) * ab_alpha_full
    new_b = b_ch + (clean_b - b_ch) * ab_alpha_full
    skin_rgb = lab_to_rgb(np.stack((np.clip(new_l, 0.0, 100.0), new_a, new_b), axis=-1)).astype(np.float32)

    # Gently blend neural micro-model residual only on non-opaque translucent glare regions where NN output refines color.
    if nn_res is not None and nn_prob is not None:
        nn_clean_rgb = np.clip(image.astype(np.float32) + nn_res * 255.0, 0.0, 255.0)
        nn_w = np.clip(nn_prob * skin_zone * 0.35 * (1.0 - alpha_opaque_full), 0.0, 0.40)[:, :, None]
        skin_rgb = skin_rgb * (1.0 - nn_w) + nn_clean_rgb * nn_w

    zone_a_w = np.clip(skin_zone * np.maximum(alpha_skin_full, np.maximum(alpha_opaque_full, ab_alpha_full)) * s_eff, 0.0, 0.97)
    lens_out = base_rgb_f * (1.0 - zone_a_w[:, :, None]) + skin_rgb * zone_a_w[:, :, None]

    # When a true neural LaMa / MI-GAN ONNX inpainter is installed, apply gentle generative refinement on clipped cores.
    if inpainter is not None and bool(getattr(inpainter, "available", False)):
        glare_core = (
            (skin_zone > 0.45)
            & (eye_open_soft < 0.15)
            & ((light > 91.0) | ((opaque_soft >= 0.65) & (l_excess > 12.0)))
        )
        max_glare_area = max(96, int((face_width * 0.38) ** 2))
        if 8 <= int(np.count_nonzero(glare_core)) <= max_glare_area:
            inpaint_m = cv2.dilate(glare_core.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            inpaint_m = np.where(skin_zone > 0.35, inpaint_m, 0).astype(np.uint8)
            base_u8 = np.rint(np.clip(lens_out, 0.0, 255.0)).astype(np.uint8)
            inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None)
            rad = max(2.0, min(6.0, face_width * 0.012))
            if callable(inpaint_tiles_fn):
                inp_rgb = inpaint_tiles_fn(base_u8, inpaint_m, rad, reference_mask=None)
            else:
                ref_m = ((base_clean > 0.25) & (inpaint_m == 0)).astype(np.uint8) * 255
                inp_rgb = inpainter.inpaint(base_u8, inpaint_m, rad, reference_mask=ref_m)
            inp_w = (cv2.GaussianBlur(inpaint_m.astype(np.float32) / 255.0, (0, 0), 1.4) * skin_zone * s_eff * 0.50)[:, :, None]
            lens_out = lens_out * (1.0 - inp_w) + inp_rgb.astype(np.float32) * inp_w

    out_f = image.astype(np.float32) * (1.0 - safe_lens[:, :, None]) + lens_out * safe_lens[:, :, None]
    fg_keep = np.clip(frame_guard, 0.0, 1.0)[:, :, None]
    out_f = out_f * (1.0 - fg_keep) + image.astype(np.float32) * fg_keep
    return np.rint(np.clip(out_f, 0.0, 255.0)).astype(np.uint8)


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
