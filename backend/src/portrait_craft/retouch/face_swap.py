"""Group-photo & burst-sequence Open-Eye Best-Face Rescue (合影/连拍一键睁眼换脸).

Strictly identity-locked & non-destructive:
- Checks all faces for a unique reciprocal match using compatible identity
  embeddings and burst positions before considering sharpness and expression.
- Aligns the sharpest open-eye donor face via sub-pixel orbital/facial anchor affine
  registration, harmonizes CIE Lab skin illumination in the boundary ring, and blends
  seamlessly via localized `cv2.seamlessClone` (Poisson multi-band integration).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.culling.models import FaceCullMetrics
from portrait_craft.culling.scoring import score_native_faces
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, FaceAnalyzer, RGBImage
from portrait_craft.retouch.identity import (
    FaceIdentityFeature,
    VisionSuiteFaceEmbedder,
    cosine_similarity,
    extract_photo_identities,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab

SwapRegionMode = Literal["eyes_only", "full_face"]

# Rigid outer orbital + nasal bridge + brow anchor indices in 468/478 FaceMesh topology
_RIGHT_ORBITAL_ANCHORS: tuple[int, ...] = (33, 133, 46, 52, 65, 55, 70, 168, 6, 197, 195)
_LEFT_ORBITAL_ANCHORS: tuple[int, ...] = (362, 263, 276, 282, 295, 285, 300, 168, 6, 197, 195)
_ORBITAL_ANCHOR_INDICES: tuple[int, ...] = (
    33, 133, 159, 145, 46, 52, 65, 55, 70,
    362, 263, 386, 374, 276, 282, 295, 285, 300,
    168, 6, 197, 195,
)
_RIGHT_ORBIT_POLY: tuple[int, ...] = (46, 53, 52, 65, 55, 193, 133, 155, 154, 153, 145, 144, 163, 7, 33, 246, 70)
_LEFT_ORBIT_POLY: tuple[int, ...] = (276, 283, 282, 295, 285, 417, 362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 300)
_FULL_FACE_ANCHORS: tuple[int, ...] = (*_ORBITAL_ANCHOR_INDICES, 1, 2, 61, 291, 152, 234, 454)


@dataclass(slots=True)
class RescuedFaceDetail:
    target_face_index: int
    donor_source: str
    donor_face_index: int
    identity_similarity: float
    before_eye_status: str
    after_eye_status: str
    donor_sharpness: float
    region_mode: SwapRegionMode


@dataclass(slots=True)
class BurstEyeSwapResult:
    composite_rgb: RGBImage
    rescued_faces: list[RescuedFaceDetail]
    skipped_reasons: list[str]
    models_used: list[str] | None = None


def _face_window(face: AnalyzedFace, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Provide room for the dilated eye mask and Poisson border in native pixels."""
    x0, y0, x1, y1 = face.bounds
    pad = max(32, round(max(x1 - x0, y1 - y0) * 0.40))
    # Even offsets preserve round-to-even for landmarks on half pixels.
    return (
        max(0, (x0 - pad) & ~1), max(0, (y0 - pad) & ~1),
        min(shape[1], x1 + pad), min(shape[0], y1 + pad),
    )


def _neighbour_mask(
    face: AnalyzedFace, scene: Sequence[AnalyzedFace], shape: tuple[int, ...],
) -> NDArray[np.uint8] | None:
    """Reserve adjacent faces in this crop, including eyes and lips missing from skin masks."""
    x0, y0, x1, y1 = _face_window(face, shape)
    a, b, c, d = face.bounds
    margin = max(8, round(max(c - a, d - b) * 0.12))
    blocked = None
    for other in scene:
        if other is face:
            continue
        left, top, right, bottom = other.bounds
        if left >= c + margin or right <= a - margin or top >= d + margin or bottom <= b - margin:
            continue
        if blocked is None:
            blocked = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        np.maximum(blocked, other.skin_mask[y0:y1, x0:x1], out=blocked)
        points = other.landmarks[:468]
        if len(points) < 468 or not np.isfinite(points).all():
            # An incomplete detection can obstruct the subject, even though
            # it cannot be a source for facial alignment.
            cv2.rectangle(blocked, (left - x0, top - y0), (right - x0, bottom - y0), 255, -1)
            continue
        valid = (
            (points[:, 0] >= left) & (points[:, 0] <= right)
            & (points[:, 1] >= top) & (points[:, 1] <= bottom)
        )
        if np.count_nonzero(valid) >= 3:
            local = np.rint(points[valid]).astype(np.int32) - np.array([x0, y0], dtype=np.int32)
            cv2.fillConvexPoly(blocked, cv2.convexHull(local), 255)
    if blocked is not None:
        cv2.threshold(blocked, 0, 255, cv2.THRESH_BINARY, dst=blocked)
    return blocked


def _crop_donor(
    rgb: RGBImage, face: AnalyzedFace, scene: Sequence[AnalyzedFace],
) -> tuple[RGBImage, AnalyzedFace, NDArray[np.uint8] | None]:
    """Keep the winning face at source resolution without pinning its entire frame."""
    x0, y0, x1, y1 = _face_window(face, rgb.shape)
    roi = np.s_[y0:y1, x0:x1]
    offset = np.array([x0, y0], dtype=np.float32)
    left, top, right, bottom = face.bounds
    local = replace(
        face, landmarks=face.landmarks - offset, skin_mask=face.skin_mask[roi].copy(),
        bounds=(left - x0, top - y0, right - x0, bottom - y0),
    )
    # A view, including a contiguous row slice, still owns its parent.
    pixels = rgb[roi].copy()
    blocked = _neighbour_mask(face, scene, rgb.shape)
    if blocked is not None:
        # Keep another person's colours out of both refinement and enhancement.
        local.skin_mask[blocked > 0] = 0
        pixels[blocked > 0] = np.rint(cv2.mean(pixels, mask=local.skin_mask)[:3])
        cv2.dilate(blocked, np.ones((5, 5), dtype=np.uint8), dst=blocked)
    return pixels, local, blocked


def _blend_parts(
    face: AnalyzedFace, metric: FaceCullMetrics, mode: SwapRegionMode,
) -> Iterable[tuple[tuple[int, ...], tuple[int, ...]]]:
    if mode == "full_face":
        yield _FULL_FACE_ANCHORS, FACE_OVAL
        return
    # Use each blink independently. Basic face meshes may have no
    # blendshapes, so preserve a clearly open eye for a frontal wink too.
    bs = face.blendshapes or {}
    if "eyeBlinkRight" in bs and "eyeBlinkLeft" in bs:
        blink_r = float(bs["eyeBlinkRight"])
        blink_l = float(bs["eyeBlinkLeft"])
        keep_right = blink_r < 0.22 and blink_l >= 0.45
        keep_left = blink_l < 0.22 and blink_r >= 0.45
    else:
        frontal = abs(metric.yaw_deg) < 25.0
        keep_right = frontal and metric.ear_right >= 0.22 and metric.ear_left < 0.135
        keep_left = frontal and metric.ear_left >= 0.22 and metric.ear_right < 0.135
    if not keep_right:
        yield _RIGHT_ORBITAL_ANCHORS, _RIGHT_ORBIT_POLY
    if not keep_left:
        yield _LEFT_ORBITAL_ANCHORS, _LEFT_ORBIT_POLY


def _eye_visible(blocked: NDArray[np.uint8], landmarks: NDArray[np.float32], a: int, b: int) -> bool:
    """Check the central aperture, not how much of the eyebrow is unobstructed."""
    corners = landmarks[[a, b]]
    cx, cy = np.rint(corners.mean(axis=0)).astype(int)
    radius = max(1, round(float(np.linalg.norm(corners[1] - corners[0])) * 0.16))
    h, w = blocked.shape
    if not (0 <= cx < w and 0 <= cy < h):
        return False
    area = blocked[max(0, cy - radius):min(h, cy + radius + 1), max(0, cx - radius):min(w, cx + radius + 1)]
    return area.size > 0 and cv2.countNonZero(area) < 0.70 * area.size


def _build_component_mask(
    shape: tuple[int, int], face: AnalyzedFace, indices: tuple[int, ...], mode: SwapRegionMode,
    projected_lid: NDArray[np.float32] | None,
) -> NDArray[np.uint8]:
    points = np.rint(face.landmarks[list(indices)]).astype(np.int32)
    mask = np.zeros(shape, dtype=np.uint8)
    if mode == "full_face":
        center = np.mean(points.astype(np.float32), axis=0)
        shrunk = np.rint(center + (points.astype(np.float32) - center) * 0.92).astype(np.int32)
        cv2.fillPoly(mask, [shrunk], 255, lineType=cv2.LINE_AA)
        return mask
    if projected_lid is not None:
        points = np.vstack((points, np.rint(projected_lid).astype(np.int32)))
    cv2.fillConvexPoly(mask, cv2.convexHull(points), 255, lineType=cv2.LINE_AA)
    radius = max(3, round((face.bounds[2] - face.bounds[0]) * 0.045))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    return cv2.dilate(mask, kernel)


def _harmonize_donor_lab_to_target(
    warped_donor_roi: RGBImage,
    target_roi: RGBImage,
    mask_roi_u8: NDArray[np.uint8],
) -> RGBImage:
    """Match donor Lab tone & warmth to target in the perimeter skin ring to erase flash/shadow jumps."""
    dil = cv2.dilate(mask_roi_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    ero = cv2.erode(mask_roi_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ring = (dil > 128) & (ero == 0)
    if int(np.count_nonzero(ring)) < 24:
        ring = mask_roi_u8 > 128
    if int(np.count_nonzero(ring)) < 12:
        return warped_donor_roi

    d_lab = rgb_to_lab(warped_donor_roi)
    t_lab = rgb_to_lab(target_roi)
    out_lab = d_lab.copy()
    for ch, max_shift, scale_bounds in ((0, 16.0, (0.78, 1.25)), (1, 10.0, (0.82, 1.20)), (2, 12.0, (0.82, 1.20))):
        d_vals = d_lab[:, :, ch][ring]
        t_vals = t_lab[:, :, ch][ring]
        d_med = float(np.median(d_vals))
        t_med = float(np.median(t_vals))
        d_std = max(1.5, float(np.std(d_vals)))
        t_std = max(1.5, float(np.std(t_vals)))
        gain = float(np.clip(t_std / d_std, scale_bounds[0], scale_bounds[1]))
        shift = float(np.clip(t_med - d_med, -max_shift, max_shift))
        out_lab[:, :, ch] = (d_lab[:, :, ch] - d_med) * (0.55 + 0.45 * gain) + d_med + shift
    out_lab[:, :, 0] = np.clip(out_lab[:, :, 0], 0.0, 100.0)
    return lab_to_rgb(out_lab)


def _estimate_well_conditioned_affine(
    src_pts: NDArray[np.float32],
    dst_pts: NDArray[np.float32],
    *,
    allow_full_affine: bool,
) -> NDArray[np.float64] | None:
    """Estimate affine alignment while rejecting degenerate shears/scales."""
    if allow_full_affine and len(src_pts) >= 6:
        aff6, _ = cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.LMEDS)
        if aff6 is not None:
            s_vals = np.linalg.svd(aff6[:, :2], compute_uv=False)
            det = float(np.linalg.det(aff6[:, :2]))
            if (
                det > 0.0
                and float(s_vals.min()) >= 0.65
                and float(s_vals.max()) <= 1.55
                and (float(s_vals.max()) / max(1e-6, float(s_vals.min()))) <= 1.45
            ):
                return aff6
    aff4, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    if aff4 is None:
        return None
    scale = float(np.hypot(aff4[0, 0], aff4[1, 0]))
    if not (0.60 <= scale <= 1.65):
        return None
    return aff4


def _orbital_correction(
    target: RGBImage, warped: RGBImage, lid: NDArray[np.float32],
) -> NDArray[np.float64] | None:
    """Align nearby skin without tracking the moving lid or distorting the iris."""
    a, b = lid[0], lid[8]
    span = float(np.linalg.norm(b - a))
    if span < 10.0:
        return None
    radius = int(np.ceil(span * 1.16))
    cx, cy = np.rint((a + b) * 0.5).astype(int)
    h, w = target.shape[:2]
    x0, y0 = max(0, cx - radius), max(0, cy - radius)
    x1, y1 = min(w, cx + radius), min(h, cy + radius)
    if x1 - x0 < 1.6 * span or y1 - y0 < 1.6 * span:
        return None
    # Fit small eyes on a finer grid to avoid integer rounding in ECC's
    # mask and gradients. The final colour samples still come from the donor.
    scale = 2.0 if span < 20.0 else min(1.0, 160.0 / max(x1 - x0, y1 - y0))
    shape = round((x1 - x0) * scale), round((y1 - y0) * scale)

    def gray(rgb: RGBImage) -> NDArray[np.uint8]:
        view = rgb[y0:y1, x0:x1]
        if scale != 1.0:
            interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            view = cv2.resize(view, shape, interpolation=interpolation)
        return cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)

    t, d = gray(target), gray(warped)
    mask = np.zeros_like(t)
    length = span * scale
    center = (round((cx - x0) * scale), round((cy - y0) * scale))
    cv2.circle(mask, center, round(length * 1.03), 255, -1)
    cv2.ellipse(
        mask, center, (round(0.74 * length), round(0.42 * length)),
        float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))), 0, 360, 0, -1,
    )
    if cv2.countNonZero(mask) < 160 or cv2.meanStdDev(t, mask=mask)[1][0, 0] < 8.0:
        return None
    before = cv2.computeECC(t, d, mask)
    if not 0.0 < before < 0.998:
        return None
    coarse = before <= 0.60
    if coarse:
        # Fine strands can move farther than their own width between frames.
        # Check the wider structures too, then require agreement again at
        # native detail before accepting the alignment.
        sigma = min(1.8, max(1.25, length * 0.025))
        base = cv2.GaussianBlur(t, (0, 0), sigma)
        ref = cv2.GaussianBlur(d, (0, 0), sigma)
        if not cv2.computeECC(base, ref, mask) > 0.68:
            return None
    pivot = (a.astype(np.float64) + b) * 0.5
    focus = (pivot - [x0, y0] + 0.5) * scale - 0.5
    seed = np.eye(2, 3, dtype=np.float32)
    best = before
    correction = None
    for model in (cv2.MOTION_TRANSLATION, cv2.MOTION_AFFINE):
        if model == cv2.MOTION_AFFINE and (span < 16.0 or best > 0.996):
            break
        try:
            _, transform = cv2.findTransformECC(
                t, d, seed.copy(), model,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.003), mask, 5 if coarse else 3,
            )
        except cv2.error:
            continue
        if not np.isfinite(transform).all():
            continue
        # Keep only a similarity transform about the eye centre. A free
        # affine fit could compensate for a blink by stretching the iris.
        linear = transform[:, :2]
        u = (linear[0, 0] + linear[1, 1]) * 0.5
        v = (linear[1, 0] - linear[0, 1]) * 0.5
        rigid = np.array([[u, -v], [v, u]], dtype=np.float64)
        zoom = float(np.hypot(u, v))
        if u <= 0 or abs(v) > 0.12 or np.linalg.norm(linear - rigid) > 0.09:
            continue
        delta = linear @ focus + transform[:, 2] - focus
        displacement = float(np.linalg.norm(delta)) / length
        if not 0.85 < zoom < 1.15 or displacement > 0.20:
            continue
        trial = np.column_stack((rigid, focus + delta - rigid @ focus))
        shifted = cv2.warpAffine(d, trial, shape, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        score = cv2.computeECC(t, shifted, mask)
        if not score > max(0.80, best + 0.002):
            continue
        if coarse and score < 0.86:
            continue
        if abs(zoom - 1.0) > 0.10 or displacement > 0.12:
            # A frame rim or a brow on one side can dominate the whole
            # fit. Require agreement on both sides for a larger correction.
            halves = (np.s_[:, :center[0]], np.s_[:, center[0]:])
            if score < 0.96 or not all(
                cv2.meanStdDev(t[p], mask=mask[p])[1][0, 0] >= 8
                and cv2.computeECC(t[p], shifted[p], mask[p]) > 0.92 for p in halves
            ):
                continue
        best = score
        seed = trial.astype(np.float32)
        full = np.column_stack((rigid, pivot + delta / scale - rigid @ pivot))
        correction = cv2.invertAffineTransform(full)
    return correction


def _preserve_open_lid(
    target: RGBImage, source: RGBImage, blended: RGBImage, mask: NDArray[np.uint8], lid: NDArray[np.float32],
) -> RGBImage:
    """Keep donor detail at the lid and iris, fading to the seamless skin transition."""
    width = max(3.0, float(np.linalg.norm(lid[0] - lid[8])))
    contour = cv2.convexHull(np.rint(lid).astype(np.int32))
    outer = np.full(mask.shape, 255, dtype=np.uint8)
    cv2.fillConvexPoly(outer, contour, 0)
    distance = cv2.distanceTransform(outer, cv2.DIST_L2, 5)
    # A robust per-channel ratio on neighbouring pixels corrects small
    # exposure/white balance changes without sampling the closed eyelid.
    valid = (distance > width * 0.18) & (distance < width * 0.52) & (mask > 128)
    if np.count_nonzero(valid) < 16:
        return blended
    gain = np.median((target[valid].astype(np.float32) + 4.0) / (source[valid] + np.float32(4.0)), axis=0)
    gain = np.clip(gain, 0.72, 1.38)
    corrected = np.clip((source.astype(np.float32) + 4.0) * gain - 4.0, 0.0, 255.0)
    edge = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    alpha = np.clip((0.38 - distance / width) / 0.30, 0.0, 1.0)
    alpha *= np.clip(edge / max(1.0, width * 0.10), 0.0, 1.0)
    alpha = (alpha * alpha * (3.0 - 2.0 * alpha))[..., None]
    return np.rint(blended + (corrected - blended) * alpha).astype(np.uint8)


def _warp_and_poisson_blend_component(
    composite: RGBImage,
    chosen_rgb: RGBImage,
    affine: NDArray[np.float64],
    component_mask: NDArray[np.uint8],
    face_bounds: tuple[int, int, int, int],
    projected_lid: NDArray[np.float32] | None,
    donor_blocked: NDArray[np.uint8] | None,
) -> bool:
    """Warp donor into padded ROI and seamlessClone a single connected mask component with 0px offset."""
    th, tw = composite.shape[:2]
    if cv2.countNonZero(component_mask) < 16:
        return False

    pad = max(24, round(max(face_bounds[2] - face_bounds[0], face_bounds[3] - face_bounds[1]) * 0.25))
    left, top, width, height = cv2.boundingRect(component_mask)
    rx0, ry0 = max(0, left - pad), max(0, top - pad)
    rx1, ry1 = min(tw, left + width + pad), min(th, top + height + pad)
    rw, rh = rx1 - rx0, ry1 - ry0

    local_affine = affine.copy()
    local_affine[0, 2] -= float(rx0)
    local_affine[1, 2] -= float(ry0)
    warped_roi = cv2.warpAffine(
        chosen_rgb,
        local_affine,
        (rw, rh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT101,
    )
    target_roi = composite[ry0:ry1, rx0:rx1].copy()
    mask_roi = component_mask[ry0:ry1, rx0:rx1].copy()

    # Keep 3px margin inside ROI border so cv2.seamlessClone never raises boundary errors
    mask_roi[:3, :] = 0
    mask_roi[-3:, :] = 0
    mask_roi[:, :3] = 0
    mask_roi[:, -3:] = 0
    if int(np.count_nonzero(mask_roi)) < 16:
        return False

    lid = None
    if projected_lid is not None:
        lid = projected_lid - np.array([rx0, ry0], dtype=np.float32)
        correction = _orbital_correction(target_roi, warped_roi, lid)
        if correction is not None:
            # Compose both steps before sampling the original donor.
            local_affine = correction @ np.vstack((local_affine, [0.0, 0.0, 1.0]))
            lid = cv2.transform(lid[None], correction)[0]
            cv2.warpAffine(
                chosen_rgb, local_affine, (rw, rh), dst=warped_roi,
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101,
            )
    if donor_blocked is not None:
        # Project with the final transform, including the orbital refinement.
        # Keep the four-tap cubic sampling footprint clear of the adjacent face.
        foreign = cv2.warpAffine(donor_blocked, local_affine, (rw, rh), flags=cv2.INTER_NEAREST)
        if lid is not None and not _eye_visible(foreign, lid, 0, 8):
            return False
        mask_roi[foreign > 0] = 0
        if cv2.countNonZero(mask_roi) < 16:
            return False
        cv2.copyTo(target_roi, foreign, warped_roi)
        component_mask[ry0:ry1, rx0:rx1] = mask_roi
    harmonized_roi = _harmonize_donor_lab_to_target(warped_roi, target_roi, mask_roi)
    # Match OpenCV seamlessClone's exact internal boundingRect integer-division center `(bx + bw // 2, by + bh // 2)`!
    bx, by, bw, bh = cv2.boundingRect(mask_roi)
    if bw < 4 or bh < 4:
        return False
    cx_roi = bx + bw // 2
    cy_roi = by + bh // 2

    try:
        cloned_roi = cv2.seamlessClone(
            cv2.cvtColor(harmonized_roi, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(target_roi, cv2.COLOR_RGB2BGR),
            mask_roi.copy(),
            (cx_roi, cy_roi),
            cv2.NORMAL_CLONE,
        )
        blended_roi = cv2.cvtColor(cloned_roi, cv2.COLOR_BGR2RGB)
    except cv2.error:
        feather = cv2.GaussianBlur(mask_roi.astype(np.float32) / 255.0, (0, 0), max(2.0, rw * 0.025))[..., None]
        blended_roi = np.rint(
            target_roi.astype(np.float32) * (1.0 - feather) + harmonized_roi.astype(np.float32) * feather
        ).astype(np.uint8)

    if lid is not None:
        blended_roi = _preserve_open_lid(target_roi, warped_roi, blended_roi, mask_roi, lid)

    # Poisson solves the bounding rectangle and the fallback feathers its
    # edges. Neither may write through a hole reserved for hair or frames.
    cv2.copyTo(blended_roi, mask_roi, composite[ry0:ry1, rx0:rx1])
    return True


@dataclass(slots=True)
class _DonorMatch:
    label: str
    rank: float
    similarity: float
    metric: FaceCullMetrics
    # Never retain a decoded preview or a preview-sized mask.
    pixels: tuple[RGBImage, AnalyzedFace, NDArray[np.uint8] | None] | None


def _burst_detail(
    t: FaceIdentityFeature, d: FaceIdentityFeature, motion: float, *, expression_changed: bool,
) -> float:
    """Check aligned patches without treating a blink as a different identity."""
    if t.local_signature is None or d.local_signature is None:
        return 0.0
    u = t.local_signature.astype(np.float32)
    v = d.local_signature.astype(np.float32)
    detail = cosine_similarity(u[0].ravel(), v[0].ravel())
    if motion > 0.65:
        return detail if detail >= 0.90 else 0.0
    # Exclude the orbital band in the wider patch. A stationary subject
    # may also have a frame crossing the brow or a change of expression.
    outside = cosine_similarity(
        np.concatenate((u[1, :3], u[1, 9:])).ravel(),
        np.concatenate((v[1, :3], v[1, 9:])).ravel(),
    )
    if detail >= 0.86 or outside >= 0.89:
        return max(detail, outside)
    if motion <= 0.20:
        lower = cosine_similarity(u[1, 9:].ravel(), v[1, 9:].ravel())
        sides = cosine_similarity(
            np.concatenate((u[1, :, :4], u[1, :, -4:])).ravel(),
            np.concatenate((v[1, :, :4], v[1, :, -4:])).ravel(),
        )
        if lower >= 0.96 or sides >= 0.97:
            return max(lower, sides)
        if expression_changed:
            # A changing mouth removes the lower-face evidence too. Require
            # agreement on both the forehead and outer contours at the same
            # position, without relying on the eye or mouth texture.
            brow = cosine_similarity(u[1, :4].ravel(), v[1, :4].ravel())
            edge = cosine_similarity(
                np.concatenate((u[1, :, :3], u[1, :, -3:])).ravel(),
                np.concatenate((v[1, :, :3], v[1, :, -3:])).ravel(),
            )
            if brow >= 0.97 and edge >= 0.90:
                return min(brow, edge)
    return 0.0


def _face_pairs(
    target_ids: list[FaceIdentityFeature],
    donor_ids: list[FaceIdentityFeature],
    target_metrics: list[FaceCullMetrics],
    donor_metrics: list[FaceCullMetrics],
) -> list[tuple[int, int, float, float]]:
    """Require a unique mutual match before filtering by eye state or requested index."""
    scores = np.full((len(target_ids), len(donor_ids)), -np.inf, dtype=np.float32)
    evidence: dict[tuple[int, int], tuple[float, float]] = {}
    for i, t in enumerate(target_ids):
        for j, d in enumerate(donor_ids):
            if t.embedding_model != d.embedding_model or t.norm_center is None or d.norm_center is None:
                continue
            sim = cosine_similarity(t.embedding, d.embedding)
            minimum = 0.54 if max(scores.shape) > 1 else 0.45
            if not np.isfinite(sim) or sim < minimum:
                continue
            dx, dy = t.norm_center[0] - d.norm_center[0], t.norm_center[1] - d.norm_center[1]
            distance = float(np.hypot(dx, dy))
            if distance > 0.35 and sim < 0.78:
                continue
            # Frame-relative distance alone makes adjacent people on a wide
            # group shot look co-located. Measure motion in face widths too.
            a, b = target_metrics[i].face_box, donor_metrics[j].face_box
            motion = float(np.hypot(dx / max(1e-5, (a[2] + b[2]) * 0.5), dy / max(1e-5, (a[3] + b[3]) * 0.5)))
            if t.embedding_model is None:
                detail = _burst_detail(
                    t, d, motion, expression_changed=target_metrics[i].awkward_mouth != donor_metrics[j].awkward_mouth,
                )
                if detail <= 0.0 or (motion > 0.65 and sim < 0.78):
                    continue
                score = 0.5 * sim + 0.5 * detail
            else:
                score = sim
            scores[i, j] = score - 0.12 * min(motion, 1.5)
            evidence[i, j] = (sim, distance)

    # A closed or unrequested neighbour still owns its reference. Skip ties
    # instead of resolving them by iteration order or assigning a second choice.
    pairs = []
    for (i, j), (sim, distance) in evidence.items():
        threshold = scores[i, j] - 0.02
        if np.count_nonzero(scores[i] >= threshold) == 1 and np.count_nonzero(scores[:, j] >= threshold) == 1:
            pairs.append((i, j, sim, distance))
    return pairs


def _burst_faces(
    rgb: RGBImage, analyzer: FaceAnalyzer, *, scene: list[AnalyzedFace] | None = None,
) -> tuple[list[AnalyzedFace], list[FaceCullMetrics]]:
    ordered = sorted(analyzer.analyze(rgb), key=lambda f: f.bounds[0] + f.bounds[2])
    if scene is not None:
        scene.extend(ordered)
    # A partial mesh cannot safely supply eyelid anchors. Do not let a
    # missing face shift the requested index onto its neighbour.
    indices = [
        i for i, face in enumerate(ordered)
        if len(face.landmarks) >= 468 and np.isfinite(face.landmarks).all()
        and face.bounds[2] > face.bounds[0] and face.bounds[3] > face.bounds[1]
    ]
    faces = [ordered[i] for i in indices]
    metrics = score_native_faces(rgb, faces)
    for source, metric in zip(indices, metrics, strict=True):
        metric.face_index = source
        metric.label = f"人物 {source + 1}"
    return faces, metrics


def _has_clearer_eyes(
    target: FaceCullMetrics,
    donor: FaceCullMetrics,
    target_face: AnalyzedFace,
    donor_face: AnalyzedFace,
    mode: SwapRegionMode,
    *,
    requested: bool,
) -> bool:
    """An eligible open eye still needs a better frame, not just another exposure."""
    if donor.eye_status == "closed":
        return False
    gain = donor.ear_effective - target.ear_effective
    more_open = gain >= max(0.04, 0.18 * target.ear_effective)
    left = donor.ear_left - target.ear_left
    right = donor.ear_right - target.ear_right
    # Small changes in aperture can be caused by compression or head
    # motion. Require independent evidence from both blink scores.
    before, after = target_face.blendshapes or {}, donor_face.blendshapes or {}
    if not more_open and gain >= 0.025 and min(left, right) > 0:
        def both_improved(signal: str, minimum: float) -> bool:
            return all(
                key in before and key in after and float(before[key]) - float(after[key]) >= minimum
                for key in (signal + "Left", signal + "Right")
            )

        if min(left, right) > 0.01:
            more_open = both_improved("eyeBlink", 0.02)
        else:
            # With small eyes a lens rim can hide most of one aperture.
            # Require both eyes to relax on both signals, with no closing lid.
            more_open = both_improved("eyeBlink", 0.04) and both_improved("eyeSquint", 0.05)
    sharper = (
        gain >= -0.025 and min(left, right) >= -0.04
        and donor.eye_sharpness - target.eye_sharpness >= max(6.0, target.eye_sharpness * 0.10)
    )
    if donor.eye_status == "squint":
        # A smile can leave both eyes visible. Do not borrow a half-blink.
        blink = max(float(after.get(key, 0.0)) for key in ("eyeBlinkRight", "eyeBlinkLeft"))
        return (
            (more_open or (target.eye_status == "open" and sharper))
            and blink < 0.30 and abs(donor.yaw_deg) < 25.0
            and donor.ear_effective >= 0.23 and min(donor.ear_left, donor.ear_right) >= 0.19
        )
    if target.eye_status == "closed" or (mode == "full_face" and target.awkward_mouth):
        return True
    if target.eye_status == "squint":
        return more_open
    # The workbench enables already-open faces for the whole group when
    # culling sees no clear blinks. An explicit person request is narrower.
    return requested or sharper or (more_open and donor.eye_sharpness >= 0.90 * target.eye_sharpness)


def _choose_donors(
    target_label: str,
    target_rgb: RGBImage,
    donors: Iterable[tuple[str, RGBImage]],
    analyzer: FaceAnalyzer,
    embedder: VisionSuiteFaceEmbedder | None,
    target_face_indices: Sequence[int] | None,
    allow_already_open: bool,
    region_mode: SwapRegionMode,
    *,
    preview: bool,
    scene: list[AnalyzedFace] | None = None,
) -> tuple[list[AnalyzedFace], list[FaceCullMetrics], dict[int, _DonorMatch], list[str], bool]:
    targets, metrics = _burst_faces(target_rgb, analyzer, scene=scene)
    if not targets:
        return [], [], {}, ["目标照片未检测到人脸。"], False
    requested = set(target_face_indices) if target_face_indices else None
    active = []
    for i, metric in enumerate(metrics):
        if requested is not None:
            if metric.face_index in requested:
                active.append(i)
        elif allow_already_open or metric.eye_status != "open" or (region_mode == "full_face" and metric.awkward_mouth):
            active.append(i)
    missing = (requested or set()) - {metric.face_index for metric in metrics}
    skipped = [f"人物 {idx + 1}：未检测到完整的眼部标记" for idx in sorted(missing)]
    if not active:
        return targets, metrics, {}, skipped, False

    ids = extract_photo_identities(target_label, target_rgb, targets, embedder=embedder)
    winners: dict[int, _DonorMatch] = {}
    has_faces = False
    for label, rgb in donors:
        nearby: list[AnalyzedFace] = []
        faces, quality = _burst_faces(rgb, analyzer, scene=nearby)
        if not faces:
            del nearby, rgb
            continue
        has_faces = True
        refs = extract_photo_identities(label, rgb, faces, embedder=embedder)
        for i, j, similarity, distance in _face_pairs(ids.faces, refs.faces, metrics, quality):
            t, d = metrics[i], quality[j]
            if i not in active or (region_mode == "full_face" and d.awkward_mouth):
                continue
            if not _has_clearer_eyes(t, d, targets[i], faces[j], region_mode, requested=requested is not None):
                continue
            if d.focus_status == "blurry" and d.eye_sharpness < max(16.0, t.eye_sharpness * 0.72):
                continue
            pose = abs(t.yaw_deg - d.yaw_deg) + abs(t.pitch_deg - d.pitch_deg)
            if pose > 24.0:
                continue
            rank = (
                d.face_score + d.eye_sharpness * 0.35 + d.ear_effective * 40.0
                + similarity * 22.0 - pose * 1.1 - distance * 18.0
            )
            if i not in winners or rank > winners[i].rank:
                pixels = None if preview else _crop_donor(rgb, faces[j], nearby)
                winners[i] = _DonorMatch(label, rank, similarity, d, pixels)
        del nearby, faces, rgb

    if not has_faces:
        return targets, metrics, {}, ["同组参考照片中均未检测到可用人脸。"], True
    for i in active:
        if i not in winners:
            skipped.append(f"人物 {metrics[i].face_index + 1}：同组连拍中未找到更合适的睁眼帧")
    return targets, metrics, winners, skipped, True


def select_best_donor_labels_streaming(
    target_label: str,
    target_preview_rgb: RGBImage,
    donor_previews: Iterable[tuple[str, RGBImage]],
    face_analyzer: FaceAnalyzer,
    *,
    vision_suite: Any = None,
    target_face_indices: Sequence[int] | None = None,
    allow_already_open: bool = False,
    region_mode: SwapRegionMode = "eyes_only",
) -> tuple[list[str], list[str], bool]:
    """Phase-1 bounded-RAM streaming donor selector for 60MP+ multi-frame RAW bursts.

    Streams donor previews one frame at a time (never holding 24 full-res frames in RAM) and returns
    `(unique_winning_donor_labels, skipped_reasons, target_needs_any_rescue)`.
    """
    embedder = VisionSuiteFaceEmbedder(vision_suite) if vision_suite is not None else None
    _, _, matches, skipped, needed = _choose_donors(
        target_label, target_preview_rgb, donor_previews, face_analyzer, embedder,
        target_face_indices, allow_already_open, region_mode, preview=True,
    )
    winners = list(dict.fromkeys(matches[i].label for i in sorted(matches)))
    return winners, skipped, needed


_RIGHT_EYE_CORE_IDS: tuple[int, ...] = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_LEFT_EYE_CORE_IDS: tuple[int, ...] = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
_FFHQ_5PT_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def _compute_neural_occlusion_exclusion(
    vision_suite: Any,
    target_rgb: RGBImage,
    t_face: AnalyzedFace,
    models_used: list[str],
) -> NDArray[np.uint8] | None:
    """Use neural 19-class FaceParsing (SegFormer/BiSeNet) or MediaPipeHairSegmenter to exclude bangs & eyeglass rims."""
    if vision_suite is None or not hasattr(vision_suite, "face_parsing_crop_bounds"):
        return None
    px0, py0, px1, py1 = vision_suite.face_parsing_crop_bounds(t_face, target_rgb.shape)
    if px1 <= px0 or py1 <= py0:
        return None

    crop = target_rgb[py0:py1, px0:px1]
    parsed = None
    if hasattr(vision_suite, "manager") and vision_suite.manager.resolve_slot_candidates("face_parsing"):
        parsed = vision_suite.predict_face_parsing_for_crop(crop)
    if parsed is None and hasattr(vision_suite, "synthesize_foundation_face_parsing"):
        local_lm = t_face.landmarks - np.array([[float(px0), float(py0)]], dtype=np.float32)
        local_skin = t_face.skin_mask[py0:py1, px0:px1]
        parsed = vision_suite.synthesize_foundation_face_parsing(crop, local_lm, local_skin)
    if parsed is None:
        return None

    if parsed.model_id and parsed.model_id not in models_used:
        models_used.append(parsed.model_id)

    occ_crop = ((parsed.hair >= 0.45) | (parsed.eyeglass_frame >= 0.35)).astype(np.uint8) * 255
    if not np.any(occ_crop):
        return None

    # Keep only this face's working window, not a full image for each person.
    x0, y0, x1, y1 = _face_window(t_face, target_rgb.shape)
    left, top, right, bottom = max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1)
    if right <= left or bottom <= top:
        return None
    blocked = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    blocked[top - y0:bottom - y0, left - x0:right - x0] = occ_crop[
        top - py0:bottom - py0, left - px0:right - px0,
    ]
    return blocked


def _enhance_soft_donor_face_neural(
    vision_suite: Any,
    donor_rgb: RGBImage,
    d_face: AnalyzedFace,
    models_used: list[str],
) -> RGBImage:
    """Enhance soft open-eye donor face crop via high-fidelity CodeFormer (`restore_face_crop`, w=0.84)."""
    if (
        vision_suite is None
        or len(d_face.landmarks) < 468
        or not hasattr(vision_suite, "manager")
        or not vision_suite.manager.resolve_slot_candidates("face_restore")
    ):
        return donor_rgb

    lm = d_face.landmarks
    src_5pt = np.array(
        [
            np.mean(lm[[33, 133, 159, 145]], axis=0),
            np.mean(lm[[362, 263, 386, 374]], axis=0),
            lm[1],
            lm[61],
            lm[291],
        ],
        dtype=np.float32,
    )
    aff, _ = cv2.estimateAffinePartial2D(src_5pt, _FFHQ_5PT_512, method=cv2.LMEDS)
    if aff is None:
        return donor_rgb

    aligned_512 = cv2.warpAffine(donor_rgb, aff, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)
    restored = vision_suite.restore_face_crop(aligned_512, fidelity_w=0.84)
    if restored is None:
        return donor_rgb
    restored_512, model_id = restored
    if model_id and model_id not in models_used:
        models_used.append(model_id)

    inv_aff = cv2.invertAffineTransform(aff)
    h, w = donor_rgb.shape[:2]
    x0, y0, x1, y1 = d_face.bounds
    pad = max(16, round(max(x1 - x0, y1 - y0) * 0.20))
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
    local_inv = inv_aff.copy()
    local_inv[0, 2] -= float(rx0)
    local_inv[1, 2] -= float(ry0)

    warped_back = cv2.warpAffine(
        np.rint(np.clip(restored_512 * 255.0 if restored_512.max() <= 1.5 else restored_512, 0.0, 255.0)).astype(np.uint8),
        local_inv,
        (rx1 - rx0, ry1 - ry0),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    mask_512 = np.zeros((512, 512), dtype=np.float32)
    cv2.circle(mask_512, (256, 260), 195, 1.0, -1)
    mask_512 = cv2.GaussianBlur(mask_512, (0, 0), 18.0)
    alpha = cv2.warpAffine(mask_512, local_inv, (rx1 - rx0, ry1 - ry0), flags=cv2.INTER_LINEAR)[..., None] * 0.65

    out = donor_rgb.copy()
    base_sub = out[ry0:ry1, rx0:rx1].astype(np.float32)
    out[ry0:ry1, rx0:rx1] = np.rint(np.clip(base_sub * (1.0 - alpha) + warped_back.astype(np.float32) * alpha, 0.0, 255.0)).astype(np.uint8)
    return out


def _collect_high_residual_seam_ring(
    before_rgb: RGBImage,
    after_rgb: RGBImage,
    applied_mask: NDArray[np.uint8],
    target_faces: Sequence[AnalyzedFace] = (),
) -> NDArray[np.uint8] | None:
    """Detect any transition perimeter ring with residual lighting/crease gradient discontinuity for LaMa healing."""
    ys, xs = np.nonzero(applied_mask > 0)
    if ys.size < 24:
        return None
    h, w = after_rgb.shape[:2]
    rx0, ry0 = max(0, int(xs.min()) - 8), max(0, int(ys.min()) - 8)
    rx1, ry1 = min(w, int(xs.max()) + 9), min(h, int(ys.max()) + 9)
    sub_m = applied_mask[ry0:ry1, rx0:rx1]
    dil = cv2.dilate(sub_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ero = cv2.erode(sub_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    ring = ((dil > 128) & (ero == 0)).astype(np.uint8) * 255
    if int(np.count_nonzero(ring)) < 16:
        return None

    sub_after_gray = cv2.cvtColor(after_rgb[ry0:ry1, rx0:rx1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    sub_before_gray = cv2.cvtColor(before_rgb[ry0:ry1, rx0:rx1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx_a = cv2.Sobel(sub_after_gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_a = cv2.Sobel(sub_after_gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gx_b = cv2.Sobel(sub_before_gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_b = cv2.Sobel(sub_before_gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    added_grad = np.hypot(gx_a - gx_b, gy_a - gy_b)
    ring_p90 = float(np.percentile(added_grad[ring > 0], 90))
    if ring_p90 < 12.5:
        return None

    hot_seam = ((ring > 0) & (added_grad >= 9.5)).astype(np.uint8) * 255
    if int(np.count_nonzero(hot_seam)) < 8:
        return None
    hot_seam = cv2.dilate(hot_seam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    full_seam = np.zeros((h, w), dtype=np.uint8)
    full_seam[ry0:ry1, rx0:rx1] = hot_seam

    # Hard-protect newly pasted crisp eyeballs/irises/lashes so LaMa ONLY heals outer skin transition seams!
    for tf in target_faces:
        if len(tf.landmarks) >= 468:
            pts_i32 = np.rint(tf.landmarks).astype(np.int32)
            eye_prot = np.zeros((h, w), dtype=np.uint8)
            for core_ids in (_RIGHT_EYE_CORE_IDS, _LEFT_EYE_CORE_IDS):
                cv2.fillPoly(eye_prot, [pts_i32[list(core_ids)]], 255)
            eye_prot = cv2.dilate(eye_prot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            full_seam[eye_prot > 0] = 0
    return full_seam if np.any(full_seam) else None


def swap_open_eyes_from_donors(
    target_label: str,
    target_rgb: RGBImage,
    donors: Iterable[tuple[str, RGBImage]],
    face_analyzer: FaceAnalyzer,
    *,
    vision_suite: Any = None,
    inpainter: Any = None,
    target_face_indices: Sequence[int] | None = None,
    region_mode: SwapRegionMode = "eyes_only",
    allow_already_open: bool = False,
) -> BurstEyeSwapResult:
    """Rescue closed/squinting faces in `target_rgb` using open-eye donor frames of the same person."""
    if not donors:
        raise ValueError("请至少提供 1 张同组连拍参考照片用于睁眼换脸。")

    th, tw = target_rgb.shape[:2]
    embedder = VisionSuiteFaceEmbedder(vision_suite) if vision_suite is not None else None
    scene: list[AnalyzedFace] = []
    target_faces, metrics, matches, skipped, _ = _choose_donors(
        target_label, target_rgb, donors, face_analyzer, embedder,
        target_face_indices, allow_already_open, region_mode, preview=False, scene=scene,
    )
    composite = target_rgb.copy()
    rescued: list[RescuedFaceDetail] = []
    models_used: list[str] = []
    if embedder is not None and embedder.name != "vision-suite-face-embed":
        models_used.append(embedder.name)

    # Keep model routing batched per stage. Each pass holds local crops only.
    occlusion_by_face = {
        i: _compute_neural_occlusion_exclusion(vision_suite, target_rgb, target_faces[i], models_used)
        for i in matches
    }
    # Work at full pixel resolution within each face. Distant subjects in a
    # group must not inflate the seam gradient buffers to the full canvas.
    inpaint = getattr(inpainter, "inpaint_native_tiles", None)
    heal = callable(inpaint) and bool(getattr(inpainter, "has_neural_inpainter", False))
    seam_mask: NDArray[np.uint8] | None = None
    for i in sorted(matches):
        match = matches.pop(i)
        if match.pixels is None:
            continue
        t_face, t_metric = target_faces[i], metrics[i]
        f_idx = t_metric.face_index
        donor_work_rgb, chosen_face, donor_blocked = match.pixels
        chosen_met = match.metric
        if chosen_met.eye_sharpness < max(22.0, t_metric.eye_sharpness * 0.86):
            donor_work_rgb = _enhance_soft_donor_face_neural(vision_suite, donor_work_rgb, chosen_face, models_used)
        blocked = occlusion_by_face.pop(i)
        adjacent = _neighbour_mask(t_face, scene, target_rgb.shape)
        if adjacent is not None:
            if blocked is None:
                blocked = adjacent
            else:
                cv2.bitwise_or(blocked, adjacent, dst=blocked)
        x0, y0, x1, y1 = _face_window(t_face, target_rgb.shape)
        roi = np.s_[y0:y1, x0:x1]
        local_rgb = composite[roi]
        offset = np.array([x0, y0], dtype=np.float32)
        left, top, right, bottom = t_face.bounds
        local_face = replace(
            t_face, landmarks=t_face.landmarks - offset, skin_mask=t_face.skin_mask[roi],
            bounds=(left - x0, top - y0, right - x0, bottom - y0),
        )
        applied = np.zeros(local_rgb.shape[:2], dtype=np.uint8) if heal else None
        blended_any = False
        full = region_mode == "full_face"
        for anchors, polygon in _blend_parts(t_face, t_metric, region_mode):
            if blocked is not None:
                if full:
                    if not t_metric.awkward_mouth and not (
                        _eye_visible(blocked, local_face.landmarks, 33, 133)
                        or _eye_visible(blocked, local_face.landmarks, 362, 263)
                    ):
                        continue
                elif not _eye_visible(blocked, local_face.landmarks, anchors[0], anchors[1]):
                    continue
            src = chosen_face.landmarks[list(anchors)].astype(np.float32)
            dst = t_face.landmarks[list(anchors)].astype(np.float32)
            affine = _estimate_well_conditioned_affine(src, dst, allow_full_affine=full)
            if affine is None:
                continue
            affine[:, 2] -= offset
            projected_lid = None
            if not full:
                core = _RIGHT_EYE_CORE_IDS if anchors[0] == 33 else _LEFT_EYE_CORE_IDS
                projected_lid = cv2.transform(chosen_face.landmarks[None, list(core)], affine)[0]
                corners = local_face.landmarks[[core[0], core[8]]]
                span = float(np.linalg.norm(corners[0] - corners[1]))
                error = np.linalg.norm(projected_lid[[0, 8]] - corners, axis=1)
                if span < 3.0 or error.max() > max(1.5, 0.25 * span):
                    continue
            mask = _build_component_mask(local_rgb.shape[:2], local_face, polygon, region_mode, projected_lid)
            if blocked is not None:
                mask[blocked > 0] = 0
                if cv2.countNonZero(mask) < (32 if full else 24):
                    continue
            if _warp_and_poisson_blend_component(
                local_rgb, donor_work_rgb, affine, mask, t_face.bounds, projected_lid, donor_blocked,
            ):
                blended_any = True
                if applied is not None:
                    np.maximum(applied, mask, out=applied)

        if not blended_any:
            skipped.append(f"人物 {f_idx + 1}：遮挡或姿态差异过大，未进行融合")
            continue

        if applied is not None:
            seam = _collect_high_residual_seam_ring(target_rgb[roi], local_rgb, applied, [local_face])
            if seam is not None:
                if blocked is not None:
                    seam[blocked > 0] = 0
                if np.any(seam):
                    if seam_mask is None:
                        seam_mask = np.zeros((th, tw), dtype=np.uint8)
                    np.maximum(seam_mask[roi], seam, out=seam_mask[roi])

        rescued.append(
            RescuedFaceDetail(
                target_face_index=f_idx,
                donor_source=match.label,
                donor_face_index=chosen_met.face_index,
                identity_similarity=round(match.similarity, 3),
                before_eye_status=t_metric.eye_status,
                after_eye_status=chosen_met.eye_status,
                donor_sharpness=chosen_met.eye_sharpness,
                region_mode=region_mode,
            )
        )

    if seam_mask is not None and callable(inpaint):
        repaired = inpaint(composite, seam_mask, 3.0)
        cv2.copyTo(repaired, seam_mask, composite)
        inp_id = getattr(inpainter, "active_model_id", None)
        if inp_id and inp_id not in models_used:
            models_used.append(str(inp_id))

    return BurstEyeSwapResult(composite, rescued, skipped, models_used=models_used)
