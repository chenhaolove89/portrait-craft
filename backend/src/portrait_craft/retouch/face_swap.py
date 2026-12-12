"""Group-photo & burst-sequence Open-Eye Best-Face Rescue (合影/连拍一键睁眼换脸).

Strictly identity-locked & non-destructive:
- Matches the exact same person across burst frames using neural identity embeddings
  (`VisionSuiteFaceEmbedder` / `extract_photo_identities`) + spatial layout proximity
  (never pastes Person A's face onto Person B).
- Aligns the sharpest open-eye donor face via sub-pixel orbital/facial anchor affine
  registration, harmonizes CIE Lab skin illumination in the boundary ring, and blends
  seamlessly via localized `cv2.seamlessClone` (Poisson multi-band integration).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.culling.models import FaceCullMetrics
from portrait_craft.culling.scoring import analyze_photo_array
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, FaceAnalyzer, RGBImage
from portrait_craft.retouch.identity import VisionSuiteFaceEmbedder, extract_photo_identities
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab

SwapRegionMode = Literal["eyes_only", "full_face"]

# Rigid outer orbital + nasal bridge + brow anchor indices in 468/478 FaceMesh topology
_RIGHT_ORBITAL_ANCHORS: tuple[int, ...] = (33, 133, 159, 145, 46, 52, 65, 55, 70, 168, 6, 197, 195)
_LEFT_ORBITAL_ANCHORS: tuple[int, ...] = (362, 263, 386, 374, 276, 282, 295, 285, 300, 168, 6, 197, 195)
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


def _cosine_sim(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    if a.shape != b.shape or a.size == 0:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-6 or nb <= 1e-6:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _build_swap_region_mask(
    shape_hw: tuple[int, int],
    landmarks: NDArray[np.float32],
    face: AnalyzedFace,
    mode: SwapRegionMode,
) -> NDArray[np.uint8]:
    """Build a binary 0/255 mask in full target coordinates for the orbital or inner-face swap region."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    fw = max(16.0, float(face.bounds[2] - face.bounds[0]))

    if len(landmarks) >= 468:
        pts_i32 = np.rint(landmarks).astype(np.int32)
        if mode == "eyes_only":
            for poly_ids in (_RIGHT_ORBIT_POLY, _LEFT_ORBIT_POLY):
                hull = cv2.convexHull(pts_i32[list(poly_ids)])
                cv2.fillConvexPoly(mask, hull, 255, lineType=cv2.LINE_AA)
            dil_r = max(3, round(fw * 0.045))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r * 2 + 1, dil_r * 2 + 1))
            mask = cv2.dilate(mask, k)
        else:
            oval_pts = pts_i32[list(FACE_OVAL)]
            center = np.mean(oval_pts.astype(np.float32), axis=0)
            # Shrink oval inward by 8% to avoid hair fringe & background border seams
            shrunk = np.rint(center + (oval_pts.astype(np.float32) - center) * 0.92).astype(np.int32)
            cv2.fillPoly(mask, [shrunk], 255, lineType=cv2.LINE_AA)
    else:
        x0, y0, x1, y1 = face.bounds
        cx = round(0.5 * (x0 + x1))
        if mode == "eyes_only":
            cy = round(y0 + (y1 - y0) * 0.38)
            rx = max(6, round((x1 - x0) * 0.36))
            ry = max(4, round((y1 - y0) * 0.16))
        else:
            cy = round(0.5 * (y0 + y1))
            rx = max(8, round((x1 - x0) * 0.42))
            ry = max(8, round((y1 - y0) * 0.44))
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 255, -1)
    return mask


def _extract_alignment_points(
    landmarks: NDArray[np.float32],
    face: AnalyzedFace,
    mode: SwapRegionMode,
) -> NDArray[np.float32]:
    indices = _ORBITAL_ANCHOR_INDICES if mode == "eyes_only" else _FULL_FACE_ANCHORS
    if len(landmarks) >= 468:
        return landmarks[list(indices)].astype(np.float32)
    x0, y0, x1, y1 = face.bounds
    fw, fh = max(1.0, float(x1 - x0)), max(1.0, float(y1 - y0))
    return np.array(
        [
            [x0 + fw * 0.32, y0 + fh * 0.38],
            [x0 + fw * 0.68, y0 + fh * 0.38],
            [x0 + fw * 0.50, y0 + fh * 0.54],
            [x0 + fw * 0.36, y0 + fh * 0.74],
            [x0 + fw * 0.64, y0 + fh * 0.74],
        ],
        dtype=np.float32,
    )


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


def _build_single_orbit_mask(
    shape_hw: tuple[int, int],
    landmarks: NDArray[np.float32],
    face: AnalyzedFace,
    poly_ids: tuple[int, ...],
) -> NDArray[np.uint8]:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    fw = max(16.0, float(face.bounds[2] - face.bounds[0]))
    pts_i32 = np.rint(landmarks).astype(np.int32)
    hull = cv2.convexHull(pts_i32[list(poly_ids)])
    cv2.fillConvexPoly(mask, hull, 255, lineType=cv2.LINE_AA)
    dil_r = max(3, round(fw * 0.045))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r * 2 + 1, dil_r * 2 + 1))
    return cv2.dilate(mask, k)


def _warp_and_poisson_blend_component(
    composite: RGBImage,
    chosen_rgb: RGBImage,
    affine: NDArray[np.float64],
    component_mask: NDArray[np.uint8],
    face_bounds: tuple[int, int, int, int],
) -> bool:
    """Warp donor into padded ROI and seamlessClone a single connected mask component with 0px offset."""
    th, tw = composite.shape[:2]
    ys, xs = np.nonzero(component_mask > 0)
    if ys.size < 16:
        return False

    pad = max(24, round(max(face_bounds[2] - face_bounds[0], face_bounds[3] - face_bounds[1]) * 0.25))
    rx0 = max(0, int(xs.min()) - pad)
    ry0 = max(0, int(ys.min()) - pad)
    rx1 = min(tw, int(xs.max()) + 1 + pad)
    ry1 = min(th, int(ys.max()) + 1 + pad)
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
            mask_roi,
            (cx_roi, cy_roi),
            cv2.NORMAL_CLONE,
        )
        blended_roi = cv2.cvtColor(cloned_roi, cv2.COLOR_BGR2RGB)
    except cv2.error:
        feather = cv2.GaussianBlur(mask_roi.astype(np.float32) / 255.0, (0, 0), max(2.0, rw * 0.025))[..., None]
        blended_roi = np.rint(
            target_roi.astype(np.float32) * (1.0 - feather) + harmonized_roi.astype(np.float32) * feather
        ).astype(np.uint8)

    composite[ry0:ry1, rx0:rx1] = blended_roi
    return True


def select_best_donor_labels_streaming(
    target_label: str,
    target_preview_rgb: RGBImage,
    donor_previews: Iterable[tuple[str, RGBImage]],
    face_analyzer: FaceAnalyzer,
    *,
    vision_suite: Any = None,
    target_face_indices: Sequence[int] | None = None,
    allow_already_open: bool = False,
) -> tuple[list[str], list[str], bool]:
    """Phase-1 bounded-RAM streaming donor selector for 60MP+ multi-frame RAW bursts.

    Streams donor previews one frame at a time (never holding 24 full-res frames in RAM) and returns
    `(unique_winning_donor_labels, skipped_reasons, target_needs_any_rescue)`.
    """
    th, tw = target_preview_rgb.shape[:2]
    target_faces = sorted(face_analyzer.analyze(target_preview_rgb), key=lambda f: (f.bounds[0] + f.bounds[2]) * 0.5)
    if not target_faces:
        return [], ["目标照片未检测到人脸。"], False

    target_cull, _ = analyze_photo_array(
        target_label, target_preview_rgb, _PrecomputedFaceAnalyzer(target_faces), vision_suite=vision_suite,
    )
    embedder = VisionSuiteFaceEmbedder(vision_suite) if vision_suite is not None else None
    target_ids = extract_photo_identities(target_label, target_preview_rgb, target_faces, embedder=embedder)

    requested_set = set(target_face_indices) if target_face_indices else None
    active_targets: list[tuple[int, AnalyzedFace, FaceCullMetrics, Any]] = []
    for f_idx, t_face in enumerate(target_faces):
        if f_idx >= len(target_cull.faces) or f_idx >= len(target_ids.faces):
            continue
        if requested_set is not None and f_idx not in requested_set:
            continue
        t_metric = target_cull.faces[f_idx]
        needs_rescue = (
            t_metric.eye_status != "open"
            or t_metric.awkward_mouth
            or requested_set is not None
            or allow_already_open
        )
        if needs_rescue:
            active_targets.append((f_idx, t_face, t_metric, target_ids.faces[f_idx]))

    if not active_targets:
        return [], [], False

    best_per_target: dict[int, tuple[float, str]] = {}
    any_donor_had_faces = False

    for d_label, d_rgb in donor_previews:
        d_faces = sorted(face_analyzer.analyze(d_rgb), key=lambda f: (f.bounds[0] + f.bounds[2]) * 0.5)
        if not d_faces:
            continue
        any_donor_had_faces = True
        d_cull, _ = analyze_photo_array(
            d_label, d_rgb, _PrecomputedFaceAnalyzer(d_faces), vision_suite=vision_suite,
        )
        d_ids = extract_photo_identities(d_label, d_rgb, d_faces, embedder=embedder)
        dh, dw = d_rgb.shape[:2]

        for f_idx, t_face, t_metric, t_id_feat in active_targets:
            tx_norm = 0.5 * (t_face.bounds[0] + t_face.bounds[2]) / max(1.0, float(tw))
            ty_norm = 0.5 * (t_face.bounds[1] + t_face.bounds[3]) / max(1.0, float(th))
            for df_idx, d_face in enumerate(d_faces):
                if df_idx >= len(d_cull.faces) or df_idx >= len(d_ids.faces):
                    continue
                d_met = d_cull.faces[df_idx]
                if d_met.eye_status != "open":
                    continue
                if d_met.focus_status == "blurry" and d_met.eye_sharpness < max(16.0, t_metric.eye_sharpness * 0.72):
                    continue
                sim = _cosine_sim(t_id_feat.embedding, d_ids.faces[df_idx].embedding)
                dx_norm = 0.5 * (d_face.bounds[0] + d_face.bounds[2]) / max(1.0, float(dw))
                dy_norm = 0.5 * (d_face.bounds[1] + d_face.bounds[3]) / max(1.0, float(dh))
                spatial_dist = float(np.hypot(tx_norm - dx_norm, ty_norm - dy_norm))
                min_sim = 0.54 if len(target_faces) > 1 else 0.45
                if sim < min_sim or (len(target_faces) > 1 and spatial_dist > 0.35 and sim < 0.78):
                    continue
                pose_diff = abs(t_metric.yaw_deg - d_met.yaw_deg) + abs(t_metric.pitch_deg - d_met.pitch_deg)
                if pose_diff > 24.0:
                    continue
                rank_score = (
                    d_met.face_score
                    + d_met.eye_sharpness * 0.35
                    + d_met.ear_effective * 40.0
                    + sim * 22.0
                    - pose_diff * 1.1
                    - spatial_dist * 18.0
                )
                prev = best_per_target.get(f_idx)
                if prev is None or rank_score > prev[0]:
                    best_per_target[f_idx] = (rank_score, d_label)

    if not any_donor_had_faces:
        return [], ["同组参考照片中均未检测到可用人脸。"], True

    skipped: list[str] = []
    winners: list[str] = []
    for f_idx, _, _, _ in active_targets:
        hit = best_per_target.get(f_idx)
        if hit is None:
            skipped.append(f"人物 {f_idx + 1}：同组连拍中未找到同一人的清晰睁眼帧")
        elif hit[1] not in winners:
            winners.append(hit[1])
    return winners, skipped, True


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
    h, w = target_rgb.shape[:2]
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

    full_occ = np.zeros((h, w), dtype=np.uint8)
    full_occ[py0:py1, px0:px1] = occ_crop

    # Always keep the tight palpebral eyeball aperture unblocked so open pupils are never clipped by halo
    if len(t_face.landmarks) >= 468:
        pts_i32 = np.rint(t_face.landmarks).astype(np.int32)
        for core_ids in (_RIGHT_EYE_CORE_IDS, _LEFT_EYE_CORE_IDS):
            cv2.fillPoly(full_occ, [pts_i32[list(core_ids)]], 0)
    return full_occ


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
        borderMode=cv2.BORDER_TRANSPARENT,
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
    donors: Sequence[tuple[str, RGBImage]],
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
    target_faces = sorted(face_analyzer.analyze(target_rgb), key=lambda f: (f.bounds[0] + f.bounds[2]) * 0.5)
    if not target_faces:
        return BurstEyeSwapResult(target_rgb.copy(), [], ["目标照片未检测到人脸。"])

    static_target_an = _PrecomputedFaceAnalyzer(target_faces)
    target_cull, _ = analyze_photo_array(
        target_label, target_rgb, static_target_an, vision_suite=vision_suite,
    )
    embedder = VisionSuiteFaceEmbedder(vision_suite) if vision_suite is not None else None
    target_ids = extract_photo_identities(target_label, target_rgb, target_faces, embedder=embedder)

    # Pre-analyze all donor frames
    donor_records: list[tuple[str, RGBImage, list[AnalyzedFace], list[FaceCullMetrics], Any]] = []
    for d_label, d_rgb in donors:
        d_faces = sorted(face_analyzer.analyze(d_rgb), key=lambda f: (f.bounds[0] + f.bounds[2]) * 0.5)
        if not d_faces:
            continue
        d_cull, _ = analyze_photo_array(
            d_label, d_rgb, _PrecomputedFaceAnalyzer(d_faces), vision_suite=vision_suite,
        )
        d_ids = extract_photo_identities(d_label, d_rgb, d_faces, embedder=embedder)
        donor_records.append((d_label, d_rgb, d_faces, d_cull.faces, d_ids))

    if not donor_records:
        return BurstEyeSwapResult(target_rgb.copy(), [], ["同组参考照片中均未检测到可用人脸。"])

    requested_set = set(target_face_indices) if target_face_indices else None
    composite = target_rgb.copy()
    rescued: list[RescuedFaceDetail] = []
    skipped: list[str] = []
    models_used: list[str] = []
    if embedder is not None and embedder.name != "vision-suite-face-embed":
        models_used.append(embedder.name)

    # Collect all matched face jobs first so heavy GPU models run in Stage-First (Model-Major) batches
    # without VRAM eviction thrashing in serial_mode!
    planned_jobs: list[
        tuple[int, AnalyzedFace, FaceCullMetrics, SwapRegionMode, str, RGBImage, AnalyzedFace, FaceCullMetrics, float]
    ] = []

    for f_idx, t_face in enumerate(target_faces):
        if f_idx >= len(target_cull.faces) or f_idx >= len(target_ids.faces):
            continue
        if requested_set is not None and f_idx not in requested_set:
            continue

        t_metric = target_cull.faces[f_idx]
        t_id_feat = target_ids.faces[f_idx]
        needs_rescue = (
            t_metric.eye_status != "open"
            or t_metric.awkward_mouth
            or requested_set is not None
            or allow_already_open
        )
        if not needs_rescue:
            continue

        effective_mode: SwapRegionMode = (
            "full_face" if (region_mode == "full_face" or t_metric.awkward_mouth) else "eyes_only"
        )

        # Search all donor frames for the sharpest OPEN-EYE match of THIS EXACT PERSON
        best_match: tuple[float, str, RGBImage, AnalyzedFace, FaceCullMetrics, float] | None = None
        tx_norm = 0.5 * (t_face.bounds[0] + t_face.bounds[2]) / max(1.0, float(tw))
        ty_norm = 0.5 * (t_face.bounds[1] + t_face.bounds[3]) / max(1.0, float(th))

        for d_label, d_rgb, d_faces, d_metrics, d_ids in donor_records:
            dh, dw = d_rgb.shape[:2]
            for df_idx, d_face in enumerate(d_faces):
                if df_idx >= len(d_metrics) or df_idx >= len(d_ids.faces):
                    continue
                d_met = d_metrics[df_idx]
                if d_met.eye_status != "open":
                    continue
                if d_met.focus_status == "blurry" and d_met.eye_sharpness < max(16.0, t_metric.eye_sharpness * 0.72):
                    continue

                d_id_feat = d_ids.faces[df_idx]
                sim = _cosine_sim(t_id_feat.embedding, d_id_feat.embedding)
                dx_norm = 0.5 * (d_face.bounds[0] + d_face.bounds[2]) / max(1.0, float(dw))
                dy_norm = 0.5 * (d_face.bounds[1] + d_face.bounds[3]) / max(1.0, float(dh))
                spatial_dist = float(np.hypot(tx_norm - dx_norm, ty_norm - dy_norm))

                # Group-photo safety gate: require strong identity match AND plausible burst position
                min_sim = 0.54 if len(target_faces) > 1 else 0.45
                if sim < min_sim or (len(target_faces) > 1 and spatial_dist > 0.35 and sim < 0.78):
                    continue
                pose_diff = abs(t_metric.yaw_deg - d_met.yaw_deg) + abs(t_metric.pitch_deg - d_met.pitch_deg)
                if pose_diff > 24.0:
                    continue

                rank_score = (
                    d_met.face_score
                    + d_met.eye_sharpness * 0.35
                    + d_met.ear_effective * 40.0
                    + sim * 22.0
                    - pose_diff * 1.1
                    - spatial_dist * 18.0
                )
                if best_match is None or rank_score > best_match[0]:
                    best_match = (rank_score, d_label, d_rgb, d_face, d_met, sim)

        if best_match is None:
            skipped.append(f"人物 {f_idx + 1}：同组连拍中未找到同一人的清晰睁眼帧")
            continue

        _score, chosen_label, chosen_rgb, chosen_face, chosen_met, chosen_sim = best_match
        planned_jobs.append(
            (f_idx, t_face, t_metric, effective_mode, chosen_label, chosen_rgb, chosen_face, chosen_met, chosen_sim)
        )

    if not planned_jobs:
        return BurstEyeSwapResult(composite, rescued, skipped, models_used=models_used)

    # --- Model Stage 1: Neural Occlusion Parsing (SegFormer-B5 / BiSeNet / MediaPipeHairSegmenter) ---
    # Batched across all active target faces so bangs/forehead hair strands & eyeglass rims are never ghosted!
    occlusion_by_face: dict[int, NDArray[np.uint8] | None] = {}
    for f_idx, t_face, *_ in planned_jobs:
        occlusion_by_face[f_idx] = _compute_neural_occlusion_exclusion(vision_suite, target_rgb, t_face, models_used)

    # --- Model Stage 2: Neural Clarity Alignment (CodeFormer high-fidelity w=0.84) ---
    # Batched across any donor face that is noticeably softer than target focus!
    enhanced_donors: dict[int, RGBImage] = {}
    for f_idx, _t_face, t_metric, _eff_mode, _c_lbl, chosen_rgb, chosen_face, chosen_met, _sim in planned_jobs:
        if chosen_met.eye_sharpness < max(22.0, t_metric.eye_sharpness * 0.86):
            enhanced_donors[f_idx] = _enhance_soft_donor_face_neural(vision_suite, chosen_rgb, chosen_face, models_used)
        else:
            enhanced_donors[f_idx] = chosen_rgb

    # --- Stage 3A: Per-Orbit / Affine Geometric Registration + Poisson Fusion ---
    combined_applied_masks = np.zeros((th, tw), dtype=np.uint8)

    for f_idx, t_face, t_metric, effective_mode, chosen_label, _orig_d_rgb, chosen_face, chosen_met, chosen_sim in planned_jobs:
        donor_work_rgb = enhanced_donors[f_idx]
        occ_excl = occlusion_by_face.get(f_idx)
        blended_any = False

        if effective_mode == "eyes_only" and len(t_face.landmarks) >= 468 and len(chosen_face.landmarks) >= 468:
            bs = t_face.blendshapes or {}
            blink_r = float(bs.get("eyeBlinkRight", 0.5))
            blink_l = float(bs.get("eyeBlinkLeft", 0.5))
            skip_right = (not allow_already_open) and bool(bs) and blink_r < 0.22 and blink_l >= 0.45
            skip_left = (not allow_already_open) and bool(bs) and blink_l < 0.22 and blink_r >= 0.45

            for skip_orb, anchor_ids, poly_ids in (
                (skip_right, _RIGHT_ORBITAL_ANCHORS, _RIGHT_ORBIT_POLY),
                (skip_left, _LEFT_ORBITAL_ANCHORS, _LEFT_ORBIT_POLY),
            ):
                if skip_orb:
                    continue
                s_pts = chosen_face.landmarks[list(anchor_ids)].astype(np.float32)
                d_pts = t_face.landmarks[list(anchor_ids)].astype(np.float32)
                orb_aff = _estimate_well_conditioned_affine(s_pts, d_pts, allow_full_affine=False)
                if orb_aff is None:
                    continue
                orb_mask = _build_single_orbit_mask((th, tw), t_face.landmarks, t_face, poly_ids)
                if occ_excl is not None:
                    trimmed = np.where(occ_excl > 0, 0, orb_mask).astype(np.uint8)
                    if int(np.count_nonzero(trimmed)) >= 24:
                        orb_mask = trimmed
                if _warp_and_poisson_blend_component(composite, donor_work_rgb, orb_aff, orb_mask, t_face.bounds):
                    blended_any = True
                    combined_applied_masks = np.maximum(combined_applied_masks, orb_mask)
        else:
            src_pts = _extract_alignment_points(chosen_face.landmarks, chosen_face, effective_mode)
            dst_pts = _extract_alignment_points(t_face.landmarks, t_face, effective_mode)
            affine = _estimate_well_conditioned_affine(
                src_pts, dst_pts, allow_full_affine=(effective_mode == "full_face"),
            )
            if affine is not None:
                swap_mask = _build_swap_region_mask((th, tw), t_face.landmarks, t_face, effective_mode)
                if occ_excl is not None:
                    trimmed = np.where(occ_excl > 0, 0, swap_mask).astype(np.uint8)
                    if int(np.count_nonzero(trimmed)) >= 32:
                        swap_mask = trimmed
                if _warp_and_poisson_blend_component(composite, donor_work_rgb, affine, swap_mask, t_face.bounds):
                    blended_any = True
                    combined_applied_masks = np.maximum(combined_applied_masks, swap_mask)

        if not blended_any:
            skipped.append(f"人物 {f_idx + 1}：姿态差异过大，放弃几何对齐")
            continue

        rescued.append(
            RescuedFaceDetail(
                target_face_index=f_idx,
                donor_source=chosen_label,
                donor_face_index=chosen_met.face_index,
                identity_similarity=round(chosen_sim, 3),
                before_eye_status=t_metric.eye_status,
                after_eye_status=chosen_met.eye_status,
                donor_sharpness=chosen_met.eye_sharpness,
                region_mode=effective_mode,
            )
        )

    # --- Model Stage 3B: Neural Seam Healing (1:1 Tiled LaMa / MI-GAN) ---
    # Batched in one pass across any residual lighting/crease seam rings!
    if rescued and inpainter is not None and bool(getattr(inpainter, "has_neural_inpainter", False)):
        seam_mask = _collect_high_residual_seam_ring(target_rgb, composite, combined_applied_masks, target_faces)
        inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None)
        if seam_mask is not None and callable(inpaint_tiles_fn):
            composite = inpaint_tiles_fn(composite, seam_mask, 3.0)
            inp_id = getattr(inpainter, "active_model_id", None)
            if inp_id and inp_id not in models_used:
                models_used.append(str(inp_id))

    return BurstEyeSwapResult(composite, rescued, skipped, models_used=models_used)


class _PrecomputedFaceAnalyzer(FaceAnalyzer):
    name = "precomputed-faces"

    def __init__(self, faces: list[AnalyzedFace]) -> None:
        self._faces = faces

    def analyze(self, image: RGBImage) -> list[AnalyzedFace]:
        del image
        return self._faces
