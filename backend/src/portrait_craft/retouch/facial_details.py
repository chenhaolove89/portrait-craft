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

from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, Landmarks, Mask, RGBImage
from portrait_craft.retouch.inpaint import texture_preserving_inpaint
from portrait_craft.retouch.skin_sculpt import effective_face_width
from portrait_craft.retouch.tonal_math import rgb_to_lab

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


def outer_head_bounds(
    face: AnalyzedFace,
    image_shape: tuple[int, ...],
) -> tuple[int, int, int, int]:
    """Compute expanded head-silhouette bounds covering top hair crown and outer ears."""
    height, width = image_shape[:2]
    x0, y0, x1, y1 = face.bounds
    fw = max(1, x1 - x0)
    fh = max(1, y1 - y0)
    return (
        max(0, x0 - round(fw * 0.45)),
        max(0, y0 - round(fh * 0.52)),
        min(width, x1 + round(fw * 0.45)),
        min(height, y1 + round(fh * 0.16)),
    )


def _background_normalized_fill(
    crop: RGBImage,
    inpaint_mask: Mask,
    pure_bg_mask: Mask,
    face_width: float,
) -> RGBImage:
    """Fill outer stray hair exclusively from clean background pixels to prevent dark-hair halos."""
    binary = inpaint_mask > 0
    if not np.any(binary):
        return crop.copy()
    if int(np.count_nonzero(pure_bg_mask)) < 8:
        # Fallback if no pure background exists: never let darker hair pixels contaminate.
        return crop.copy()

    src_f = crop.astype(np.float32)
    bg_valid = pure_bg_mask > 0
    # Nearest pure background pixel guarantees a halo-free fallback everywhere inside the mask.
    _, nearest_labels = cv2.distanceTransformWithLabels(
        (~bg_valid).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    bg_ys, bg_xs = np.nonzero(bg_valid)
    # OpenCV assigns 1-based labels corresponding to zero pixels in scanline order.
    mapped_idx = np.clip(nearest_labels - 1, 0, len(bg_ys) - 1)
    nearest_bg = src_f[bg_ys[mapped_idx], bg_xs[mapped_idx]]

    bg_weight = bg_valid.astype(np.float32)
    sigma = float(np.clip(face_width * 0.018, 2.0, 12.0))
    total = cv2.GaussianBlur(bg_weight, (0, 0), sigma)
    weighted = cv2.GaussianBlur(src_f * bg_weight[:, :, None], (0, 0), sigma)
    smooth_bg = np.where(
        total[:, :, None] > 0.04,
        weighted / np.maximum(total[:, :, None], 1e-4),
        nearest_bg,
    )

    # Reconstruct matching fine background grain from pure background samples only.
    luma = cv2.cvtColor(src_f, cv2.COLOR_RGB2GRAY)
    grain_sigma = float(np.clip(sigma * 0.35, 0.75, 2.0))
    bg_high = luma - cv2.GaussianBlur(luma, (0, 0), grain_sigma)
    dil_r = max(4, min(14, round(face_width * 0.03)))
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r * 2 + 1, dil_r * 2 + 1))
    local_bg_ring = (cv2.dilate(inpaint_mask, ring_kernel) > 0) & bg_valid
    ring_std = float(np.std(bg_high[local_bg_ring])) if int(np.count_nonzero(local_bg_ring)) >= 16 else 0.0
    if ring_std >= 0.35:
        ys, xs = np.nonzero(binary)
        seed = int(xs.mean() * 37 + ys.mean() * 101 + binary.size) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(luma.shape, dtype=np.float32)
        fine = cv2.GaussianBlur(noise, (0, 0), max(0.55, grain_sigma * 0.45))
        coarse = cv2.GaussianBlur(fine, (0, 0), grain_sigma * 1.45)
        band = fine - coarse
        band_std = float(np.std(band[binary]))
        if band_std > 1e-5:
            amp = min(ring_std * 0.80, 7.5)
            smooth_bg = smooth_bg + (band / band_std * amp)[:, :, None]

    # Clamp against dragging darker pixels from adjacent hair boundaries.
    repaired = np.maximum(src_f, smooth_bg)
    out = crop.copy()
    out[binary] = np.rint(np.clip(repaired[binary], 0.0, 255.0)).astype(np.uint8)
    return out


def _outer_stray_components(
    candidates: Mask,
    core_subject: Mask,
    *,
    face_width: float,
    min_length: float,
    max_width: float,
    child_safe: bool,
) -> tuple[Mask, int]:
    """Filter isolated thin hair strands while rejecting dense hair, accessories, and geometric lines."""
    height, width = candidates.shape[:2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    selected = np.zeros_like(candidates)
    accepted = 0
    if np.any(core_subject):
        dist_to_core = cv2.distanceTransform((core_subject == 0).astype(np.uint8), cv2.DIST_L2, 5)
    else:
        dist_to_core = np.full((height, width), float(face_width), dtype=np.float32)

    min_anisotropy = 3.4 if child_safe else 2.8
    max_length = face_width * (0.42 if child_safe else 0.65)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 5:
            continue
        bx = int(stats[label, cv2.CC_STAT_LEFT])
        by = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        comp = labels == label
        ys, xs = np.nonzero(comp)
        points = np.column_stack((xs, ys)).astype(np.float32)
        mean_pt = points.mean(axis=0)
        centered = points - mean_pt
        cov = centered.T @ centered / max(1, len(points))
        eigvals, eigvecs = np.linalg.eigh(cov)
        short_axis = 4.0 * float(np.sqrt(max(0.0, float(eigvals[0]))))
        long_axis = 4.0 * float(np.sqrt(max(0.0, float(eigvals[1]))))
        if long_axis < min_length or long_axis > max_length:
            continue
        if short_axis > max_width:
            continue
        if long_axis < max(3.0, short_axis * min_anisotropy):
            continue

        # Reject rigid straight architectural lines (window frames, wall joints) that touch ROI borders
        # or run completely straight far away from the main hair mass.
        minor_vec = eigvecs[:, 0]
        ortho_err = float(np.sqrt(np.mean((centered @ minor_vec) ** 2)))
        straightness_ratio = ortho_err / max(long_axis, 1.0)
        min_core_dist = float(np.min(dist_to_core[comp]))
        touches_border = bx <= 1 or by <= 1 or (bx + bw) >= width - 1 or (by + bh) >= height - 1
        if straightness_ratio < 0.022 and (
            (touches_border and long_axis > face_width * 0.16)
            or (min_core_dist > face_width * 0.06 and long_axis > face_width * 0.24)
        ):
            continue

        selected[comp] = 255
        accepted += 1
    return selected, accepted


def remove_outer_flyaways(
    image: RGBImage,
    faces: list[AnalyzedFace],
    subject_matte: np.ndarray | None,
    *,
    enabled: bool,
    strength: float,
    child_safe: bool = False,
    roi_bounds: tuple[int, int, int, int] | None = None,
) -> FacialDetailResult:
    """Clean isolated thin stray hairs along outer head silhouette over background."""
    if not enabled or strength <= 0 or not faces or subject_matte is None:
        return _empty_result(image)

    height, width = image.shape[:2]
    if subject_matte.shape[:2] != (height, width):
        return _empty_result(image)

    output = image.copy()
    total_mask = np.zeros((height, width), dtype=np.uint8)
    total_candidates = 0
    eff_strength = min(0.45, float(strength)) if child_safe else min(1.0, float(strength))

    for face in faces:
        ox0, oy0, ox1, oy1 = outer_head_bounds(face, image.shape)
        if ox1 - ox0 < 24 or oy1 - oy0 < 24:
            continue
        if roi_bounds is not None:
            rx0, ry0, rx1, ry1 = roi_bounds
            if ox1 <= rx0 or ox0 >= rx1 or oy1 <= ry0 or oy0 >= ry1:
                continue

        crop = output[oy0:oy1, ox0:ox1]
        matte_crop = np.clip(subject_matte[oy0:oy1, ox0:ox1].astype(np.float32), 0.0, 1.0)
        local_lm = face.landmarks - np.array([ox0, oy0], dtype=np.float32)
        if len(local_lm) < max(FACE_OVAL) + 1:
            continue
        oval_pts = np.rint(local_lm[list(FACE_OVAL)]).astype(np.int32)
        _, fy, _, fh = cv2.boundingRect(oval_pts)
        face_width = effective_face_width(local_lm, face.skin_mask[oy0:oy1, ox0:ox1])
        if face_width < 20.0 or fh < 20:
            continue

        # Build the outer silhouette band [face_width * 0.015 .. 0.14] around the dense subject core.
        core_thresh = 0.78 if child_safe else 0.70
        core_subject = (matte_crop >= core_thresh).astype(np.uint8) * 255
        if not np.any(core_subject):
            continue
        r_inner = max(1, round(face_width * (0.022 if child_safe else 0.015)))
        r_outer = max(r_inner + 3, round(face_width * (0.115 if child_safe else 0.14)))
        k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_inner * 2 + 1, r_inner * 2 + 1))
        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_outer * 2 + 1, r_outer * 2 + 1))
        inner_guard = cv2.dilate(core_subject, k_inner)
        outer_reach = cv2.dilate(core_subject, k_outer)
        band = (outer_reach > 0) & (inner_guard == 0)
        # Include transitional alpha fringe where fine hairs protrude into bright background.
        band |= (matte_crop >= 0.04) & (matte_crop < core_thresh) & (inner_guard == 0) & (outer_reach > 0)

        # Exclude inside of face oval and lower jaw/collar region to protect earrings & shoulders.
        face_oval_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.fillPoly(face_oval_mask, [oval_pts], 255)
        oval_pad = max(2, round(face_width * 0.025))
        oval_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (oval_pad * 2 + 1, oval_pad * 2 + 1))
        face_oval_mask = cv2.dilate(face_oval_mask, oval_k)
        jaw_cutoff = round(fy + fh * 0.86)
        band &= face_oval_mask == 0
        band[jaw_cutoff:, :] = False
        if not np.any(band):
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        lab = rgb_to_lab(crop)
        light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

        # Estimate clean background luma and chroma strictly from low-alpha background pixels.
        r_bg_est = max(5, round(face_width * 0.055))
        bg_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_bg_est * 2 + 1, r_bg_est * 2 + 1))
        closed_luma = cv2.morphologyEx(light, cv2.MORPH_CLOSE, bg_close_k)
        bg_support = (matte_crop < 0.22) & (light >= closed_luma - 7.0)
        bg_w = bg_support.astype(np.float32)
        bg_sigma = max(2.8, face_width * 0.042)
        bg_denom = cv2.GaussianBlur(bg_w, (0, 0), bg_sigma)
        bg_l = np.where(
            bg_denom > 0.04,
            cv2.GaussianBlur(light * bg_w, (0, 0), bg_sigma) / np.maximum(bg_denom, 1e-4),
            closed_luma,
        )
        bg_a = np.where(
            bg_denom > 0.04,
            cv2.GaussianBlur(a_ch * bg_w, (0, 0), bg_sigma) / np.maximum(bg_denom, 1e-4),
            a_ch,
        )
        bg_b = np.where(
            bg_denom > 0.04,
            cv2.GaussianBlur(b_ch * bg_w, (0, 0), bg_sigma) / np.maximum(bg_denom, 1e-4),
            b_ch,
        )

        # Avoid dense hair clumps where dark pixels occupy a high local neighborhood fraction.
        dark_rel = ((bg_l - light) >= 12.0).astype(np.float32)
        dense_fraction = cv2.GaussianBlur(dark_rel, (0, 0), max(2.5, face_width * 0.032))
        not_dense_clump = dense_fraction < (0.28 if child_safe else 0.36)

        line_length = int(np.clip(round(face_width * 0.095), 7, 31))
        if line_length % 2 == 0:
            line_length += 1
        line_resp = np.zeros_like(gray)
        for angle in range(0, 180, 30):
            closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, _line_kernel(line_length, angle))
            line_resp = np.maximum(line_resp, cv2.subtract(closed, gray))

        dark_jump = bg_l - light
        chroma_jump = np.hypot(a_ch - bg_a, b_ch - bg_b)
        contrast_jump = np.hypot(np.maximum(0.0, dark_jump), chroma_jump * 0.65)
        min_line = 12 if child_safe else 8
        min_contrast = 11.0 if child_safe else 8.0
        min_dark = 6.5 if child_safe else 4.5
        # Guard against bright glossy accessories or bright specular background edges.
        candidates = np.where(
            band
            & not_dense_clump
            & (line_resp >= min_line)
            & (contrast_jump >= min_contrast)
            & (dark_jump >= min_dark),
            255,
            0,
        ).astype(np.uint8)
        if not np.any(candidates):
            continue

        selected, accepted = _outer_stray_components(
            candidates,
            core_subject,
            face_width=face_width,
            min_length=max(6.0, face_width * (0.045 if child_safe else 0.032)),
            max_width=max(3.6, face_width * (0.018 if child_safe else 0.025)),
            child_safe=child_safe,
        )
        if accepted == 0:
            continue

        dilate_r = max(1, round(face_width * 0.0038))
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_r * 2 + 1, dilate_r * 2 + 1))
        inpaint_mask = cv2.dilate(selected, dilate_k)
        inpaint_mask &= (core_subject == 0).astype(np.uint8) * 255
        if not np.any(inpaint_mask):
            continue

        # Pure background mask strictly excludes the dense subject, all detected strands, and dark pixels.
        excl_dil = cv2.dilate(inpaint_mask, np.ones((5, 5), dtype=np.uint8))
        pure_bg = np.where(
            (matte_crop < 0.22)
            & (core_subject == 0)
            & (excl_dil == 0)
            & (light >= bg_l - 7.0),
            255,
            0,
        ).astype(np.uint8)

        repaired = _background_normalized_fill(crop, inpaint_mask, pure_bg, face_width)
        soft_mask = cv2.GaussianBlur(inpaint_mask, (0, 0), max(0.55, dilate_r * 0.55))
        soft_mask[core_subject > 0] = 0
        alpha = (soft_mask.astype(np.float32) / 255.0 * eff_strength)[:, :, None]
        blended = crop.astype(np.float32) * (1.0 - alpha) + repaired.astype(np.float32) * alpha
        changed = soft_mask > 0
        crop[changed] = np.rint(np.clip(blended[changed], 0, 255)).astype(np.uint8)
        total_mask[oy0:oy1, ox0:ox1] = cv2.max(total_mask[oy0:oy1, ox0:ox1], soft_mask)
        total_candidates += accepted

    return FacialDetailResult(image=output, mask=total_mask, candidates=total_candidates)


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
