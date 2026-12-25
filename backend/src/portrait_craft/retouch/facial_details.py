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

from portrait_craft.core.edit_settings import CatchlightStyle
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, Landmarks, Mask, RGBImage
from portrait_craft.retouch.inpaint import texture_preserving_inpaint
from portrait_craft.retouch.oral_and_eyes import build_catchlight_style_boost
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


def _fast_blur(channel: np.ndarray, sigma: float) -> np.ndarray:
    """Downsample-accelerated Gaussian blur for large low-frequency envelopes."""
    if sigma <= 7.5 or min(channel.shape[:2]) < 128:
        return cv2.GaussianBlur(channel, (0, 0), sigma)
    scale = max(0.20, min(1.0, 7.0 / sigma))
    h, w = channel.shape[:2]
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small = cv2.resize(channel, (sw, sh), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), sigma * scale)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def _fast_morph_ellipse(mask_or_ch: np.ndarray, radius: int, op: int) -> np.ndarray:
    """Downsample-accelerated large-radius elliptical dilate/close (identical envelope, 10-20x faster)."""
    if radius <= 16 or min(mask_or_ch.shape[:2]) < 128:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        if op == cv2.MORPH_DILATE:
            return cv2.dilate(mask_or_ch, k)
        return cv2.morphologyEx(mask_or_ch, op, k)
    scale = max(0.20, min(1.0, 14.0 / radius))
    h, w = mask_or_ch.shape[:2]
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    sr = max(2, round(radius * scale))
    small = cv2.resize(mask_or_ch, (sw, sh), interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sr * 2 + 1, sr * 2 + 1))
    out_small = cv2.dilate(small, k) if op == cv2.MORPH_DILATE else cv2.morphologyEx(small, op, k)
    up = cv2.resize(out_small, (w, h), interpolation=cv2.INTER_LINEAR)
    if mask_or_ch.dtype == np.uint8:
        return np.where(up >= 127, 255, 0).astype(np.uint8) if op == cv2.MORPH_DILATE else up
    return up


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
        bx = int(stats[label, cv2.CC_STAT_LEFT])
        by = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        sub_comp = labels[by : by + bh, bx : bx + bw] == label
        ys, xs = np.nonzero(sub_comp)
        points = np.column_stack((xs + bx, ys + by)).astype(np.float32)
        points -= points.mean(axis=0)
        covariance = points.T @ points / max(1, len(points))
        eigenvalues = np.linalg.eigvalsh(covariance)
        short_axis = 4 * np.sqrt(max(0.0, float(eigenvalues[0])))
        long_axis = 4 * np.sqrt(max(0.0, float(eigenvalues[1])))
        if long_axis < min_length or long_axis < max(2.5, short_axis * 2.8):
            continue
        if short_axis > max_width:
            continue
        selected[by : by + bh, bx : bx + bw][sub_comp] = 255
        accepted += 1
    return selected, accepted


def remove_flyaways(
    image: RGBImage,
    landmarks: Landmarks,
    *,
    enabled: bool,
    strength: float,
    edit_mask: Callable[[Mask], Mask] | None = None,
    face_parsing: object | None = None,
    inpainter: object | None = None,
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
    parsed_hair = getattr(face_parsing, "hair", None) if face_parsing is not None else None
    if not (isinstance(parsed_hair, np.ndarray) and parsed_hair.shape == (height, width)):
        from portrait_craft.retouch.foundation_vision import get_foundation_hair_segmenter

        parsed_hair = get_foundation_hair_segmenter().predict_hair_matte(image)
    has_nn_hair = isinstance(parsed_hair, np.ndarray) and parsed_hair.shape == (height, width)
    nn_strand_boost = (parsed_hair >= 0.16) if has_nn_hair else np.zeros((height, width), dtype=np.bool_)

    candidates = np.where(
        (roi > 0)
        & (gray < skin_ceiling)
        & (((response >= 12) & (dark_ridges >= 8)) | (nn_strand_boost & (response >= 7) & (dark_ridges >= 5))),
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

    rad_f = max(2.0, face_height * 0.006)
    inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None) if inpainter is not None else None
    if bool(getattr(inpainter, "has_neural_inpainter", False)) and callable(inpaint_tiles_fn):
        repaired = inpaint_tiles_fn(
            image,
            inpaint_mask,
            rad_f,
            reference_mask=protected_interior,
        )
    else:
        repaired = texture_preserving_inpaint(
            image,
            inpaint_mask,
            rad_f,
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
        sub_comp = labels[by : by + bh, bx : bx + bw] == label
        ys, xs = np.nonzero(sub_comp)
        points = np.column_stack((xs + bx, ys + by)).astype(np.float32)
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
        min_core_dist = float(np.min(dist_to_core[by : by + bh, bx : bx + bw][sub_comp]))
        touches_border = bx <= 1 or by <= 1 or (bx + bw) >= width - 1 or (by + bh) >= height - 1
        if straightness_ratio < 0.022 and (
            (touches_border and long_axis > face_width * 0.16)
            or (min_core_dist > face_width * 0.06 and long_axis > face_width * 0.24)
        ):
            continue

        selected[by : by + bh, bx : bx + bw][sub_comp] = 255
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
    inpainter: object | None = None,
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
        inner_guard = _fast_morph_ellipse(core_subject, r_inner, cv2.MORPH_DILATE)
        outer_reach = _fast_morph_ellipse(core_subject, r_outer, cv2.MORPH_DILATE)
        band = (outer_reach > 0) & (inner_guard == 0)
        # Include transitional alpha fringe where fine hairs protrude into bright background.
        band |= (matte_crop >= 0.04) & (matte_crop < core_thresh) & (inner_guard == 0) & (outer_reach > 0)

        # Exclude inside of face oval and lower jaw/collar region to protect earrings & shoulders.
        face_oval_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.fillPoly(face_oval_mask, [oval_pts], 255)
        oval_pad = max(2, round(face_width * 0.025))
        face_oval_mask = _fast_morph_ellipse(face_oval_mask, oval_pad, cv2.MORPH_DILATE)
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
        closed_luma = _fast_morph_ellipse(light, r_bg_est, cv2.MORPH_CLOSE)
        bg_support = (matte_crop < 0.22) & (light >= closed_luma - 7.0)
        bg_w = bg_support.astype(np.float32)
        bg_sigma = max(2.8, face_width * 0.042)
        bg_denom = _fast_blur(bg_w, bg_sigma)
        bg_l = np.where(
            bg_denom > 0.04,
            _fast_blur(light * bg_w, bg_sigma) / np.maximum(bg_denom, 1e-4),
            closed_luma,
        )
        bg_a = np.where(
            bg_denom > 0.04,
            _fast_blur(a_ch * bg_w, bg_sigma) / np.maximum(bg_denom, 1e-4),
            a_ch,
        )
        bg_b = np.where(
            bg_denom > 0.04,
            _fast_blur(b_ch * bg_w, bg_sigma) / np.maximum(bg_denom, 1e-4),
            b_ch,
        )

        # Avoid dense hair clumps where dark pixels occupy a high local neighborhood fraction.
        dark_rel = ((bg_l - light) >= 12.0).astype(np.float32)
        dense_fraction = _fast_blur(dark_rel, max(2.5, face_width * 0.032))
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
        # Fuse neural BiRefNet / SubjectMasker sub-pixel alpha filaments (`0.04 <= matte_crop <= 0.58`)
        # so fine wispy stray hairs are captured even against low-contrast textured backdrops.
        alpha_filament = (
            band
            & not_dense_clump
            & (matte_crop >= 0.045)
            & (matte_crop <= (0.52 if child_safe else 0.60))
            & (line_resp >= max(4, min_line - 4))
            & (contrast_jump >= max(5.0, min_contrast * 0.65))
            & (dark_jump >= max(2.8, min_dark * 0.65))
        )
        candidates = np.where(
            (
                band
                & not_dense_clump
                & (line_resp >= min_line)
                & (contrast_jump >= min_contrast)
                & (dark_jump >= min_dark)
            )
            | alpha_filament,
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

        repaired: RGBImage | None = None
        if inpainter is not None and bool(getattr(inpainter, "available", False)) and np.any(pure_bg):
            inpaint_radius = max(2.0, min(8.0, float(face_width * 0.012)))
            inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None)
            if bool(getattr(inpainter, "has_neural_inpainter", False)) and callable(inpaint_tiles_fn):
                writable_clip = (core_subject == 0).astype(np.uint8) * 255
                try:
                    repaired = inpaint_tiles_fn(
                        crop,
                        inpaint_mask,
                        inpaint_radius,
                        reference_mask=pure_bg,
                        clip_mask=writable_clip,
                    )
                except TypeError:
                    repaired = inpaint_tiles_fn(
                        crop,
                        inpaint_mask,
                        inpaint_radius,
                        reference_mask=pure_bg,
                    )
            else:
                inpaint_fn = getattr(inpainter, "inpaint", None)
                if callable(inpaint_fn):
                    repaired = inpaint_fn(
                        crop,
                        inpaint_mask,
                        inpaint_radius,
                        reference_mask=pure_bg,
                    )
        if repaired is None:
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
            bx = int(stats[label, cv2.CC_STAT_LEFT])
            by = int(stats[label, cv2.CC_STAT_TOP])
            bw = int(stats[label, cv2.CC_STAT_WIDTH])
            bh = int(stats[label, cv2.CC_STAT_HEIGHT])
            sub_comp = labels[by : by + bh, bx : bx + bw] == label
            cleaned[by : by + bh, bx : bx + bw][sub_comp] = 255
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
    style: CatchlightStyle = "natural",
) -> FacialDetailResult:
    """Four-layer optical eye brightening with optional multi-shape synthetic catchlight patterns."""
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

    from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

    s = float(np.clip(strength, 0.0, 1.0))
    lab = rgb_to_lab(image)
    light, a_ch, b_ch = lab[:, :, 0].copy(), lab[:, :, 1].copy(), lab[:, :, 2].copy()
    orig_l = lab[:, :, 0]
    h, w = image.shape[:2]
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    affected = 0

    for iris, (cx, cy), radius in regions:
        r_f = max(2.0, float(radius))
        pad = int(np.ceil(r_f * 1.45)) + 4
        x0, y0 = max(0, cx - pad), max(0, cy - pad)
        x1, y1 = min(w, cx + pad + 1), min(h, cy + pad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        iris_crop = iris[y0:y1, x0:x1]
        iris_bool = iris_crop > 0
        if int(np.count_nonzero(iris_bool)) < 4:
            continue

        soft_iris = cv2.GaussianBlur(iris_crop, (0, 0), max(0.45, r_f * 0.14))
        soft_iris = cv2.bitwise_and(soft_iris, iris_crop)
        alpha = soft_iris.astype(np.float32) / 255.0

        l_sub = orig_l[y0:y1, x0:x1]
        a_sub = a_ch[y0:y1, x0:x1]
        b_sub = b_ch[y0:y1, x0:x1]

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dy_n = (yy - float(cy)) / r_f
        dx_n = (xx - float(cx)) / r_f
        r_norm = np.hypot(dx_n, dy_n)

        iris_l_vals = l_sub[iris_bool]
        l_p55 = float(np.percentile(iris_l_vals, 55))
        local_mean = cv2.GaussianBlur(l_sub, (0, 0), max(0.8, r_f * 0.42))
        pos_detail = np.maximum(0.0, l_sub - local_mean)
        # Adapt gently for backlit or lens-shaded irises whose native reflectance is dimmer.
        dim_iris_boost = 1.0 + 0.36 * float(smoothstep(np.array([34.0 - l_p55], dtype=np.float32), 0.0, 18.0)[0])

        # 1) Specular catchlight focus: boost native high-contrast reflections without fogging dark pupils.
        spec_gate = np.clip(
            smoothstep(l_sub - l_p55, 3.0, 18.0) * 0.88
            + smoothstep(pos_detail, 1.5, 8.8) * 0.80,
            0.0,
            1.0,
        )
        catch_lift = (24.0 + 1.55 * np.minimum(pos_detail, 18.0)) * spec_gate * s * dim_iris_boost
        if style != "natural":
            style_pattern = build_catchlight_style_boost(dx_n, dy_n, r_norm, style)
            style_lift = (44.0 + 20.0 * (1.0 - np.clip(l_sub / 90.0, 0.0, 1.0))) * style_pattern * s
            catch_lift = np.maximum(catch_lift, style_lift)
            spec_gate = np.maximum(spec_gate, style_pattern * 0.92)
        # Keep existing specular highlight strictly non-decreasing with a crystalline (non-clipped) ceiling.
        ceiling = 92.5 if style != "natural" else 91.5
        catch_lift = np.minimum(catch_lift, np.maximum(0.0, ceiling - l_sub))

        # 2) Crescent iris clarity: luminous amber-glass refraction across lower mid-iris ring.
        mid_ring = smoothstep(r_norm, 0.24, 0.42) * (1.0 - smoothstep(r_norm, 0.72, 0.90))
        lower_arc = smoothstep(dy_n, -0.22, 0.45)
        mid_luma = smoothstep(l_sub, 7.0, 20.0) * (1.0 - smoothstep(l_sub, 66.0, 84.0))
        iris_glow = 15.0 * mid_ring * (0.32 + 0.68 * lower_arc) * mid_luma * (1.0 - spec_gate) * s * dim_iris_boost

        # 3) Limbal ring & pupil-core depth anchor: preserve crisp dark iris contrast (anti-cataract).
        limbal = smoothstep(r_norm, 0.74, 0.92) * (1.0 - smoothstep(r_norm, 0.95, 1.06))
        pupil_core = 1.0 - smoothstep(r_norm, 0.16, 0.34)
        depth_lock = -(
            (8.0 * limbal + 5.5 * pupil_core)
            * (1.0 - spec_gate)
            * smoothstep(l_sub, 6.0, 28.0)
            * s
        )

        # 4) Fine iris fiber micro-clarity (taper positive boost near catchlight ceiling).
        iris_fine = np.clip(l_sub - cv2.GaussianBlur(l_sub, (0, 0), max(0.6, r_f * 0.14)), -8.0, 8.0)
        clarity_delta = iris_fine * 0.48 * s * (1.0 - 0.55 * spec_gate)
        clarity_delta = np.where(
            clarity_delta > 0.0,
            clarity_delta * (1.0 - smoothstep(l_sub + catch_lift, 82.0, 91.5)),
            clarity_delta,
        )

        delta_l = (catch_lift + iris_glow + depth_lock + clarity_delta) * alpha
        new_l = np.clip(l_sub + delta_l, 0.0, 100.0)
        # Keep pure specular catchlights crisp white while subtly enriching warm amber iris midtones.
        spec_desat = 0.48 * spec_gate * smoothstep(new_l, 52.0, 80.0) * s * alpha
        amber_boost = 0.14 * mid_ring * (0.30 + 0.70 * lower_arc) * mid_luma * (1.0 - spec_gate) * s * alpha
        new_a = a_sub * (1.0 - spec_desat) + np.clip(a_sub, 0.0, 12.0) * amber_boost
        new_b = b_sub * (1.0 - spec_desat) + np.clip(b_sub + 2.5, 0.0, 16.0) * amber_boost

        light[y0:y1, x0:x1] = np.where(soft_iris > 0, new_l, light[y0:y1, x0:x1])
        a_ch[y0:y1, x0:x1] = np.where(soft_iris > 0, new_a, a_ch[y0:y1, x0:x1])
        b_ch[y0:y1, x0:x1] = np.where(soft_iris > 0, new_b, b_ch[y0:y1, x0:x1])
        combined_mask[y0:y1, x0:x1] = cv2.max(combined_mask[y0:y1, x0:x1], soft_iris)
        affected += 1

    converted = lab_to_rgb(np.stack((light, a_ch, b_ch), axis=-1))
    output = image.copy()
    changed = combined_mask > 0
    output[changed] = converted[changed]
    return FacialDetailResult(image=output, mask=combined_mask, candidates=affected)
