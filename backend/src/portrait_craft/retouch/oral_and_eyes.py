"""Eye redness removal, multi-shape synthetic catchlight patterns & oral retouch (teeth gaps + gummy smile)."""

from __future__ import annotations

import math

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_IRIS,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_IRIS,
)
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import CatchlightStyle
from portrait_craft.retouch.face import Landmarks, RGBImage
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

_EYE_SPECS = (
    (FACEMESH_LEFT_EYE, 473, FACEMESH_LEFT_IRIS),
    (FACEMESH_RIGHT_EYE, 468, FACEMESH_RIGHT_IRIS),
)
_MOUTH_INNER: tuple[int, ...] = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
)
_LIP_POINTS = sorted({pt for edge in FACEMESH_LIPS for pt in edge})


def remove_eye_redness(
    image: RGBImage,
    landmarks: Landmarks,
    strength: float,
    *,
    face_parsing: object | None = None,
) -> RGBImage:
    """Neutralize scleral bloodshot redness while preserving irises, lashes & natural pink inner canthus."""
    if strength <= 0.0 or len(landmarks) < 380:
        return image.copy()

    s = float(np.clip(strength, 0.0, 1.0))
    h, w = image.shape[:2]
    lab = rgb_to_lab(image)
    light = lab[:, :, 0].copy()
    a_ch = lab[:, :, 1].copy()
    b_ch = lab[:, :, 2].copy()

    eye_boxes: list[tuple[NDArray[np.float32], int, set[tuple[int, int]], float, float, float, float]] = []
    for eye_conns, iris_center_idx, iris_conns in _EYE_SPECS:
        indices = sorted({pt for edge in eye_conns for pt in edge})
        pts = landmarks[indices]
        left, top = np.min(pts, axis=0)
        right, bottom = np.max(pts, axis=0)
        ew, eh = float(right - left), float(bottom - top)
        if ew >= 4.0 and eh >= 2.0:
            eye_boxes.append((pts, iris_center_idx, iris_conns, float(left), float(top), float(right), float(bottom)))
    if not eye_boxes:
        return image.copy()

    face_mid_x = float(np.mean([(b[3] + b[5]) * 0.5 for b in eye_boxes])) if len(eye_boxes) >= 2 else (w * 0.5)
    x_grid = np.arange(w, dtype=np.float32)[None, :]
    y_grid = np.arange(h, dtype=np.float32)[:, None]

    any_changed = False
    active_mask = np.zeros((h, w), dtype=np.float32)

    for pts, iris_center_idx, iris_conns, left, top, right, bottom in eye_boxes:
        ew = max(4.0, right - left)
        eh = max(2.0, bottom - top)
        eye_mask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(eye_mask_u8, cv2.convexHull(np.rint(pts).astype(np.int32)), 255)
        eye_soft = cv2.GaussianBlur(eye_mask_u8, (0, 0), max(0.5, ew * 0.025)).astype(np.float32) / 255.0
        parsed_eyes = getattr(face_parsing, "eyes", None) if face_parsing is not None else None
        if isinstance(parsed_eyes, np.ndarray) and parsed_eyes.shape == (h, w) and float(parsed_eyes.max()) > 0.25:
            eye_soft = np.clip(eye_soft * (0.30 + 0.70 * np.clip(parsed_eyes, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)

        # Guard iris disk
        iris_indices = sorted({pt for edge in iris_conns for pt in edge})
        use_iris_lm = len(landmarks) > max(iris_center_idx, *iris_indices)
        if use_iris_lm:
            ic = landmarks[iris_center_idx]
            ir = float(np.median(np.linalg.norm(landmarks[iris_indices] - ic, axis=1)))
            use_iris_lm = (
                ir >= max(1.5, ew * 0.10)
                and left - 2.0 <= float(ic[0]) <= right + 2.0
                and top - 2.0 <= float(ic[1]) <= bottom + 2.0
            )
        if use_iris_lm:
            dist_iris = np.hypot(x_grid - float(ic[0]), y_grid - float(ic[1]))
            iris_guard = smoothstep(dist_iris, ir * 1.05, ir * 1.26)
        else:
            dx = (x_grid - (left + right) * 0.5) / max(2.0, ew * 0.24)
            dy = (y_grid - (top + bottom) * 0.5) / max(2.0, eh * 0.65)
            iris_guard = smoothstep(np.sqrt(dx * dx + dy * dy), 0.68, 1.15)

        # Protect the natural pink inner canthus (caruncle) facing the nasal bridge
        eye_cx = 0.5 * (left + right)
        if eye_cx < face_mid_x:
            # Left eye in image: inner corner is at `right`
            caruncle_guard = 1.0 - smoothstep(x_grid, right - ew * 0.22, right - ew * 0.06)
        else:
            # Right eye in image: inner corner is at `left`
            caruncle_guard = smoothstep(x_grid, left + ew * 0.06, left + ew * 0.22)

        sclera = (
            eye_soft
            * iris_guard
            * caruncle_guard
            * smoothstep(light, 22.0, 48.0)
            * (1.0 - smoothstep(b_ch, 18.0, 34.0))
        )
        valid = sclera > 0.22
        if int(np.count_nonzero(valid)) < 8:
            continue

        base_a = float(np.clip(np.percentile(a_ch[valid], 28), -1.5, 4.5))
        red_excess = np.maximum(0.0, a_ch - base_a)
        fine_red = np.maximum(0.0, a_ch - cv2.GaussianBlur(a_ch, (0, 0), max(1.2, ew * 0.08)))
        red_gate = smoothstep(red_excess + fine_red * 1.35, 1.4, 9.5) * sclera * s
        if float(red_gate.max()) <= 0.01:
            continue

        a_ch = a_ch - red_excess * (0.82 * red_gate)
        # Subtle luminance recovery where congested veins darkened the sclera
        light = np.clip(light + np.minimum(10.0, red_excess * 0.42) * red_gate, 0.0, 95.0)
        b_ch = b_ch - np.maximum(0.0, b_ch - 3.5) * (0.28 * red_gate)
        active_mask = np.maximum(active_mask, red_gate)
        any_changed = True

    if not any_changed:
        return image.copy()
    converted = lab_to_rgb(np.stack((light, a_ch, b_ch), axis=-1))
    output = image.copy()
    changed = active_mask > 0.005
    output[changed] = converted[changed]
    return output


def build_catchlight_style_boost(
    dx_n: NDArray[np.float32],
    dy_n: NDArray[np.float32],
    r_norm: NDArray[np.float32],
    style: CatchlightStyle,
) -> NDArray[np.float32]:
    """Generate a normalized [0, 1] synthetic optical catchlight pattern in iris-normalized space."""
    if style == "natural":
        return np.zeros_like(r_norm, dtype=np.float32)

    # Soft upper-eyelid shading attenuation keeps synthetic highlights physically plausible
    lid_atten = (0.35 + 0.65 * smoothstep(dy_n, -0.92, -0.35)).astype(np.float32)

    if style == "crescent":
        # Classic upper-left crescent reflection + delicate lower-right refraction glow
        ang = np.arctan2(dy_n, dx_n)
        # Upper-left arc centered around -2.15 rad (~10:30 o'clock)
        ang_diff = np.abs(((ang - (-2.15) + np.pi) % (2.0 * np.pi)) - np.pi)
        arc = np.exp(-0.5 * (ang_diff / 0.52) ** 2) * np.exp(-0.5 * ((r_norm - 0.48) / 0.13) ** 2)
        lower = np.exp(-0.5 * (((dx_n - 0.18) / 0.34) ** 2 + ((dy_n - 0.44) / 0.18) ** 2)) * 0.36
        return np.clip((arc * 0.95 + lower) * lid_atten, 0.0, 1.0).astype(np.float32)

    if style == "octabox":
        # Studio octagonal softbox reflection at 10:30 o'clock
        u = (dx_n + 0.32) / 0.24
        v = (dy_n + 0.30) / 0.24
        oct_dist = np.maximum(np.maximum(np.abs(u), np.abs(v)), (np.abs(u) + np.abs(v)) * 0.70710678)
        main = (1.0 - smoothstep(oct_dist, 0.55, 1.12)) * 0.95
        fill = np.exp(-0.5 * (((dx_n - 0.26) / 0.18) ** 2 + ((dy_n - 0.30) / 0.15) ** 2)) * 0.24
        return np.clip((main + fill) * lid_atten, 0.0, 1.0).astype(np.float32)

    if style == "ring":
        # Beauty ring-light surrounding pupil without clouding the dark pupil core
        ring = np.exp(-0.5 * ((r_norm - 0.52) / 0.10) ** 2)
        ring_lid = (0.45 + 0.55 * smoothstep(dy_n, -0.82, -0.18)) * (1.0 - 0.30 * smoothstep(dy_n, 0.55, 0.92))
        return np.clip(ring * ring_lid * 0.85, 0.0, 1.0).astype(np.float32)

    if style == "window":
        # Natural angled 2x2 windowpane reflection in upper-left quadrant
        c_ang = math.cos(math.radians(-14.0))
        s_ang = math.sin(math.radians(-14.0))
        rx = (dx_n + 0.28) * c_ang - (dy_n + 0.28) * s_ang
        ry = (dx_n + 0.28) * s_ang + (dy_n + 0.28) * c_ang
        box_x = 1.0 - smoothstep(np.abs(rx), 0.16, 0.26)
        box_y = 1.0 - smoothstep(np.abs(ry), 0.18, 0.28)
        mullion = 1.0 - 0.58 * np.maximum(
            1.0 - smoothstep(np.abs(rx), 0.015, 0.048),
            1.0 - smoothstep(np.abs(ry), 0.015, 0.048),
        )
        return np.clip(box_x * box_y * mullion * lid_atten * 0.92, 0.0, 1.0).astype(np.float32)

    if style == "dual_dot":
        # Primary 10:30 specular dot + delicate secondary 4:30 accent sparkle
        dot1 = np.exp(-0.5 * (((dx_n + 0.35) / 0.16) ** 2 + ((dy_n + 0.33) / 0.16) ** 2)) * 0.96
        dot2 = np.exp(-0.5 * (((dx_n - 0.31) / 0.10) ** 2 + ((dy_n - 0.27) / 0.10) ** 2)) * 0.52
        return np.clip((dot1 + dot2) * lid_atten, 0.0, 1.0).astype(np.float32)

    return np.zeros_like(r_norm, dtype=np.float32)


def refine_oral_details(
    image: RGBImage,
    landmarks: Landmarks,
    *,
    teeth_neatness: float = 0.0,
    gummy_smile_reduce: float = 0.0,
    face_parsing: object | None = None,
    inpainter: object | None = None,
) -> RGBImage:
    """Refine visible tooth gaps/edges and soften gummy smiles while keeping closed mouths untouched."""
    s_neat = float(np.clip(teeth_neatness, 0.0, 1.0))
    s_gum = float(np.clip(gummy_smile_reduce, 0.0, 1.0))
    if max(s_neat, s_gum) <= 0.0 or len(landmarks) < 416:
        return image.copy()

    h, w = image.shape[:2]
    inner_pts = np.rint(landmarks[list(_MOUTH_INNER)]).astype(np.int32)
    hull = cv2.convexHull(inner_pts)
    inner_mouth = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(inner_mouth, hull, 255)
    # Refine oral cavity with neural 19-class FaceParsing (`mouth` class id == 10) when available
    classes_19 = getattr(face_parsing, "classes_19", None) if face_parsing is not None else None
    if isinstance(classes_19, np.ndarray) and classes_19.shape == (h, w):
        nn_mouth_cavity = (classes_19 == 10).astype(np.uint8) * 255
        if int(cv2.countNonZero(nn_mouth_cavity)) >= 16:
            inner_mouth = cv2.bitwise_or(inner_mouth, cv2.bitwise_and(nn_mouth_cavity, cv2.dilate(inner_mouth, np.ones((5, 5), np.uint8))))
    mx, my, mw_box, mh_box = cv2.boundingRect(hull)
    mouth_w = max(float(mw_box), float(np.linalg.norm(landmarks[61] - landmarks[291])))
    mouth_h = float(mh_box)
    mouth_area = int(cv2.countNonZero(inner_mouth))
    # Strictly skip closed or barely parted mouths
    if mouth_w < 8.0 or mouth_h < max(3.0, mouth_w * 0.06) or mouth_area < 24:
        return image.copy()

    work = image.copy()
    lab = rgb_to_lab(work)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Identify visible bright tooth enamel pixels inside the inner mouth cavity
    tooth_bool = (
        (inner_mouth > 0)
        & (light >= 42.0)
        & (a_ch <= 14.5)
        & (b_ch <= 34.0)
        & (b_ch >= -6.0)
    )
    tooth_count = int(np.count_nonzero(tooth_bool))
    if tooth_count < max(16, int(mouth_area * 0.06)):
        return image.copy()

    # 1. Gummy smile reduction (gentle upper-lip drape + upper-gingiva redness/gloss softening)
    if s_gum > 0.0:
        t_ys, t_xs = np.nonzero(tooth_bool)
        tooth_top_y = float(np.percentile(t_ys, 12))
        tooth_mid_y = float(np.median(t_ys))
        yy_grid = np.arange(h, dtype=np.float32)[:, None]
        gum_bool = (
            (inner_mouth > 0)
            & (yy_grid < tooth_top_y + 2.5)
            & (yy_grid < tooth_mid_y)
            & (a_ch >= 13.0)
            & (light >= 20.0)
        )
        gum_count = int(np.count_nonzero(gum_bool))
        if gum_count >= max(10, round(mouth_w * 0.22)):
            g_ys, g_xs = np.nonzero(gum_bool)
            gum_top = float(g_ys.min())
            gum_bot = float(g_ys.max())
            gum_h = max(2.0, gum_bot - gum_top)
            lip_pts = landmarks[_LIP_POINTS]
            lip_left, lip_top = np.min(lip_pts, axis=0)
            lip_right, _ = np.max(lip_pts, axis=0)
            lip_cx = 0.5 * float(lip_left + lip_right)
            lip_half_w = max(6.0, 0.5 * float(lip_right - lip_left))

            # Subtle downward upper-lip cover drape over upper gingiva (zero tooth body distortion)
            drape_px = float(min(gum_h * 0.38, mouth_h * 0.16)) * s_gum
            if drape_px >= 0.4:
                x_grid = np.arange(w, dtype=np.float32)[None, :]
                horiz = 1.0 - smoothstep(np.abs(x_grid - lip_cx) / (lip_half_w * 0.92), 0.35, 1.0)
                v_top = smoothstep(yy_grid, float(lip_top) - gum_h * 0.4, max(float(lip_top) + 1.0, gum_top))
                v_bot = 1.0 - smoothstep(yy_grid, gum_top + gum_h * 0.45, tooth_top_y + max(2.0, gum_h * 0.35))
                w_drape = (horiz * v_top * v_bot).astype(np.float32)
                map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
                # Downward shift (+drape_px) => inverse remap samples upward (-drape_px)
                map_y -= drape_px * w_drape
                warped = cv2.remap(work, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
                changed = w_drape > 0.005
                work[changed] = warped[changed]
                lab = rgb_to_lab(work)
                light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

            # Soften exposed pink gingiva saturation & wet specular glare
            gum_u8 = (gum_bool.astype(np.uint8)) * 255
            gum_soft = cv2.GaussianBlur(gum_u8, (0, 0), max(0.8, gum_h * 0.18)).astype(np.float32) / 255.0
            gum_soft *= (inner_mouth > 0).astype(np.float32)
            a_ch = a_ch - np.maximum(0.0, a_ch - 10.0) * (0.28 * s_gum * gum_soft)
            # Ease bright wet specular highlights on upper gums
            glare = np.maximum(0.0, light - 58.0)
            light = light - glare * (0.30 * s_gum * gum_soft)
            lab[:, :, 0] = np.clip(light, 0.0, 100.0)
            lab[:, :, 1] = a_ch
            converted = lab_to_rgb(lab)
            g_active = gum_soft > 0.01
            work[g_active] = converted[g_active]

    # 2. Teeth gap bridging & incisal edge smoothing
    if s_neat > 0.0:
        lab = rgb_to_lab(work)
        light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        tooth_u8 = (
            (inner_mouth > 0)
            & (light >= 42.0)
            & (a_ch <= 14.5)
            & (b_ch <= 34.0)
        ).astype(np.uint8) * 255
        if int(cv2.countNonZero(tooth_u8)) >= 16:
            tooth_med_l = float(np.median(light[tooth_u8 > 0]))
            # Horizontal closing bridges narrow vertical gaps between adjacent teeth without touching corners
            gap_k = int(np.clip(round(mouth_w * 0.075), 5, 41))
            if gap_k % 2 == 0:
                gap_k += 1
            h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap_k, max(3, min(7, int(round(mouth_w * 0.012)) | 1))))
            closed = cv2.morphologyEx(tooth_u8, cv2.MORPH_CLOSE, h_kernel)
            raw_gaps = (
                (closed > 0)
                & (tooth_u8 == 0)
                & (inner_mouth > 0)
                & (light < tooth_med_l - 11.0)
            ).astype(np.uint8) * 255

            num_c, labels_c, stats_c, _ = cv2.connectedComponentsWithStats(raw_gaps, connectivity=8)
            valid_gaps = np.zeros_like(raw_gaps)
            max_gap_w = max(3, round(mouth_w * 0.065))
            max_gap_h = max(4, round(mouth_h * 0.85))
            for cid in range(1, num_c):
                gw = int(stats_c[cid, cv2.CC_STAT_WIDTH])
                gh = int(stats_c[cid, cv2.CC_STAT_HEIGHT])
                area = int(stats_c[cid, cv2.CC_STAT_AREA])
                if area >= 2 and gw <= max_gap_w and gh <= max_gap_h:
                    valid_gaps[labels_c == cid] = 255

            changed_oral = np.zeros((h, w), dtype=np.bool_)
            sig_y = max(1.2, min(4.0, mouth_w * 0.008))
            feather_t = max(0.7, min(2.4, mouth_w * 0.005))
            if np.any(valid_gaps):
                inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None) if inpainter is not None else None
                has_nn_inp = bool(getattr(inpainter, "has_neural_inpainter", False))
                gap_soft = cv2.GaussianBlur(valid_gaps, (0, 0), feather_t).astype(np.float32) / 255.0
                if has_nn_inp and callable(inpaint_tiles_fn) and int(np.count_nonzero(valid_gaps)) >= 4:
                    nn_oral = inpaint_tiles_fn(work, valid_gaps, max(2.0, gap_k * 0.35), reference_mask=inner_mouth)
                    nn_lab = rgb_to_lab(nn_oral)
                    alpha_gap = gap_soft * (0.78 * s_neat)
                    light = light + np.maximum(0.0, nn_lab[:, :, 0] - light) * alpha_gap
                    a_ch = a_ch + (nn_lab[:, :, 1] - a_ch) * alpha_gap
                    b_ch = b_ch + (nn_lab[:, :, 2] - b_ch) * alpha_gap
                    changed_oral |= alpha_gap > 0.01
                else:
                    # Normalized horizontal convolution fallback when no neural inpaint model is installed
                    t_w = (tooth_u8 > 0).astype(np.float32)
                    sig_x = max(2.0, gap_k * 0.48)
                    den = cv2.GaussianBlur(t_w, (0, 0), sigmaX=sig_x, sigmaY=sig_y)
                    fill_l = cv2.GaussianBlur(light * t_w, (0, 0), sigmaX=sig_x, sigmaY=sig_y) / np.maximum(den, 1e-4)
                    fill_a = cv2.GaussianBlur(a_ch * t_w, (0, 0), sigmaX=sig_x, sigmaY=sig_y) / np.maximum(den, 1e-4)
                    fill_b = cv2.GaussianBlur(b_ch * t_w, (0, 0), sigmaX=sig_x, sigmaY=sig_y) / np.maximum(den, 1e-4)
                    alpha_gap = gap_soft * (0.78 * s_neat) * (den > 0.08)
                    light = light + (fill_l - light) * alpha_gap
                    a_ch = a_ch + (fill_a - a_ch) * alpha_gap
                    b_ch = b_ch + (fill_b - b_ch) * alpha_gap
                    changed_oral |= alpha_gap > 0.01

            # Gentle horizontal smoothing along teeth surface to even uneven micro-shadows/edges
            t_soft = cv2.GaussianBlur(tooth_u8, (0, 0), feather_t).astype(np.float32) / 255.0
            smooth_l = cv2.GaussianBlur(
                light,
                (0, 0),
                sigmaX=max(1.2, mouth_w * 0.025),
                sigmaY=max(0.8, min(2.6, mouth_w * 0.0055)),
            )
            edge_alpha = t_soft * (0.28 * s_neat)
            light = light + (smooth_l - light) * edge_alpha
            changed_oral |= edge_alpha > 0.01

            if np.any(changed_oral):
                lab_out = np.stack((np.clip(light, 0.0, 100.0), a_ch, b_ch), axis=-1)
                converted = lab_to_rgb(lab_out)
                work[changed_oral] = converted[changed_oral]

    return work
