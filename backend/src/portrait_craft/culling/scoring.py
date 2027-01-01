"""Per-photo eye openness (EAR), eye-ROI sharpness, gaze, expression, and exposure scoring."""

from __future__ import annotations

import math
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
    from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite

from portrait_craft.culling.grouping import _build_visual_signature
from portrait_craft.culling.models import (
    _CENTER_FALLBACK_MAX_EDGE,
    _CULL_DETECTION_MAX_EDGE,
    _CULL_TINY_FACE_MAX_EDGE,
    _LEFT_EYE_6,
    _LEFT_EYE_RING,
    _LEFT_IRIS,
    _RIGHT_EYE_6,
    _RIGHT_EYE_RING,
    _RIGHT_IRIS,
    _ROI_SHARPNESS_MAX_EDGE,
    EyeStatus,
    FaceCullMetrics,
    FocusStatus,
    PhotoCullAnalysis,
    _clamp01,
    _clamp100,
    _VisualSignature,
)
from portrait_craft.retouch.face import (
    FACE_OVAL,
    AnalyzedFace,
    FaceAnalyzer,
    Landmarks,
    RGBImage,
    extract_head_euler_degrees,
)
from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite


def _estimate_head_pose(landmarks: Landmarks) -> tuple[float, float]:
    """Estimate approximate yaw & pitch degrees from 2D FaceMesh landmarks."""
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]
    nose_tip = landmarks[1]
    glabella = landmarks[6]
    chin = landmarks[152]

    cheek_span = max(4.0, float(np.linalg.norm(right_cheek - left_cheek)))
    mid_cheek_x = 0.5 * float(left_cheek[0] + right_cheek[0])
    yaw_ratio = max(-1.0, min(1.0, (float(nose_tip[0]) - mid_cheek_x) / (0.5 * cheek_span)))
    # 2D nose protrusion exaggerates lateral ratio; scale to match real 3D yaw angle (~0..55 deg)
    yaw_deg = math.degrees(math.asin(yaw_ratio * 0.72))

    face_h = max(4.0, float(chin[1] - glabella[1]))
    nose_rel_y = (float(nose_tip[1]) - float(glabella[1])) / face_h
    # Neutral frontal face has nose tip ~0.44 of glabella-chin span
    pitch_deg = max(-45.0, min(45.0, (nose_rel_y - 0.44) * 95.0))
    return round(yaw_deg, 1), round(pitch_deg, 1)


def _eye_ear_6pt(landmarks: Landmarks, indices: tuple[int, int, int, int, int, int]) -> float:
    p0, p3, p1, p5, p2, p4 = (landmarks[idx] for idx in indices)
    horiz = max(1e-3, float(np.linalg.norm(p0 - p3)))
    v1 = float(np.linalg.norm(p1 - p5))
    v2 = float(np.linalg.norm(p2 - p4))
    # Include center lid landmarks for 468+ stability when available
    return (v1 + v2) / (2.0 * horiz)


def _eye_bbox_norm(
    landmarks: Landmarks,
    indices: tuple[int, ...],
    width: int,
    height: int,
    *,
    pad_x_ratio: float = 0.35,
    pad_y_ratio: float = 0.85,
) -> tuple[float, float, float, float]:
    pts = landmarks[list(indices)]
    x0, y0 = np.min(pts, axis=0)
    x1, y1 = np.max(pts, axis=0)
    ew = max(4.0, float(x1 - x0))
    eh = max(3.0, float(y1 - y0))
    cx = 0.5 * float(x0 + x1)
    cy = 0.5 * float(y0 + y1)
    box_w = max(ew * (1.0 + 2.0 * pad_x_ratio), eh * 1.8)
    box_h = max(eh * (1.0 + 2.0 * pad_y_ratio), ew * 0.65)
    nx0 = _clamp01((cx - 0.5 * box_w) / max(1, width))
    ny0 = _clamp01((cy - 0.5 * box_h) / max(1, height))
    nx1 = _clamp01((cx + 0.5 * box_w) / max(1, width))
    ny1 = _clamp01((cy + 0.5 * box_h) / max(1, height))
    return (nx0, ny0, max(0.005, nx1 - nx0), max(0.005, ny1 - ny0))


def _combined_eyes_crop_box(
    left_box: tuple[float, float, float, float],
    right_box: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x0 = min(left_box[0], right_box[0])
    y0 = min(left_box[1], right_box[1])
    x1 = max(left_box[0] + left_box[2], right_box[0] + right_box[2])
    y1 = max(left_box[1] + left_box[3], right_box[1] + right_box[3])
    w = max(0.02, x1 - x0)
    h = max(0.015, y1 - y0)
    pad_x = w * 0.10
    pad_y = max(h * 0.28, w * 0.08)
    cx0 = _clamp01(x0 - pad_x)
    cy0 = _clamp01(y0 - pad_y)
    cx1 = _clamp01(x1 + pad_x)
    cy1 = _clamp01(y1 + pad_y)
    return (round(cx0, 5), round(cy0, 5), round(max(0.02, cx1 - cx0), 5), round(max(0.015, cy1 - cy0), 5))


def _extract_roi_gray_f32(
    rgb: RGBImage,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    max_edge: int = _ROI_SHARPNESS_MAX_EDGE,
) -> NDArray[np.float32]:
    """Convert only a bounded local ROI crop to float32 luma (avoids full-frame allocation)."""
    h, w = rgb.shape[:2]
    cx0 = max(0, min(w, x0))
    cy0 = max(0, min(h, y0))
    cx1 = max(cx0, min(w, x1))
    cy1 = max(cy0, min(h, y1))
    roi = rgb[cy0:cy1, cx0:cx1]
    rh, rw = roi.shape[:2]
    if rh <= 0 or rw <= 0:
        return np.empty((0, 0), dtype=np.float32)
    max_dim = max(rh, rw)
    if max_dim > max_edge:
        scale = max_edge / float(max_dim)
        roi = cv2.resize(
            roi,
            (max(1, round(rw * scale)), max(1, round(rh * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _compute_pupil_contrast(
    rgb: RGBImage,
    landmarks: Landmarks,
    indices: tuple[int, ...],
) -> float:
    h, w = rgb.shape[:2]
    pts = landmarks[list(indices)]
    x0 = max(0, int(math.floor(float(np.min(pts[:, 0])))))
    x1 = min(w, int(math.ceil(float(np.max(pts[:, 0])))) + 1)
    y0 = max(0, int(math.floor(float(np.min(pts[:, 1])))))
    y1 = min(h, int(math.ceil(float(np.max(pts[:, 1])))) + 1)
    if x1 - x0 < 5 or y1 - y0 < 3:
        return 0.0
    # Expand vertically to compare pupil/eyelid contrast inside socket vs nearby lid skin
    pad_y = max(2, (x1 - x0) // 4)
    sy0 = max(0, y0 - pad_y)
    sy1 = min(h, y1 + pad_y)
    socket = _extract_roi_gray_f32(rgb, x0, sy0, x1, sy1, max_edge=_ROI_SHARPNESS_MAX_EDGE)
    sh, sw = socket.shape[:2]
    if sh <= 0 or sw <= 0 or socket.size < 12:
        return 0.0
    span_y = max(1, sy1 - sy0)
    ry0 = max(0, min(sh - 1, int(math.floor((y0 - sy0) * sh / span_y))))
    ry1 = max(ry0 + 1, min(sh, int(math.ceil((y1 - sy0) * sh / span_y))))
    patch = socket[ry0:ry1, :]
    if patch.size < 6:
        return 0.0
    p10 = float(np.percentile(patch, 12))
    p90 = float(np.percentile(socket, 88))
    mean_l = float(np.mean(socket))
    contrast = (p90 - p10) / max(24.0, mean_l + 22.0)
    return _clamp01(contrast / 0.85)


def _patch_sharpness_score(patch_gray: NDArray[np.float32]) -> float:
    """Compute brightness- and scale-normalized Tenengrad + Laplacian eye sharpness (0..100)."""
    ph, pw = patch_gray.shape[:2]
    if ph < 8 or pw < 10:
        return 0.0

    # Normalize patch scale horizontally to ~96px so 6MP/24MP/phone photos share a unified metric
    target_w = 96
    scale = target_w / float(pw)
    target_h = max(12, min(220, int(round(ph * scale))))
    if abs(scale - 1.0) > 0.08:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        norm_patch = cv2.resize(patch_gray, (target_w, target_h), interpolation=interp)
    else:
        norm_patch = patch_gray

    # Light Gaussian suppression against high-ISO sensor grain false sharpness
    denoised = cv2.GaussianBlur(norm_patch, (0, 0), 0.65)
    mean_luma = float(np.mean(denoised))
    norm_denom = max(22.0, mean_luma + 18.0)

    gx = cv2.Sobel(denoised, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(denoised, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    grad_energy = np.sqrt(gx * gx + gy * gy) / norm_denom
    top_k = max(12, grad_energy.size // 7)
    tenengrad = float(np.mean(np.partition(grad_energy.ravel(), -top_k)[-top_k:]))

    lap = np.abs(cv2.Laplacian(denoised, cv2.CV_32F, ksize=3)) / norm_denom
    lap_top = float(np.mean(np.partition(lap.ravel(), -top_k)[-top_k:]))

    combined = 0.65 * tenengrad + 0.35 * lap_top
    # Calibrated smooth curve separating crisp eye focus (72..97), soft (42..68), and blur (5..38)
    score = 100.0 * (1.0 - math.exp(-combined * 4.5))
    if combined < 0.065:
        score *= combined / 0.065
    return _clamp100(score)


def _compute_eye_sharpness_from_boxes(
    rgb: RGBImage,
    left_box: tuple[float, float, float, float],
    right_box: tuple[float, float, float, float],
    yaw_deg: float,
) -> float:
    h, w = rgb.shape[:2]

    def crop(box: tuple[float, float, float, float]) -> NDArray[np.float32]:
        x0 = max(0, int(math.floor(box[0] * w)))
        y0 = max(0, int(math.floor(box[1] * h)))
        x1 = min(w, int(math.ceil((box[0] + box[2]) * w)))
        y1 = min(h, int(math.ceil((box[1] + box[3]) * h)))
        return _extract_roi_gray_f32(rgb, x0, y0, x1, y1, max_edge=_ROI_SHARPNESS_MAX_EDGE)

    s_left = _patch_sharpness_score(crop(left_box))
    s_right = _patch_sharpness_score(crop(right_box))
    # For turned profile shots, the near-camera eye carries true focus more than the foreshortened eye
    if abs(yaw_deg) >= 24.0:
        return round(0.75 * max(s_left, s_right) + 0.25 * min(s_left, s_right), 1)
    return round(0.60 * max(s_left, s_right) + 0.40 * min(s_left, s_right), 1)


def _compute_center_subject_sharpness_and_luma(rgb: RGBImage) -> tuple[float, float]:
    """Bounded fallback sharpness and mean luma on central subject region when no faces exist."""
    h, w = rgb.shape[:2]
    y0, y1 = int(h * 0.22), int(h * 0.78)
    x0, x1 = int(w * 0.22), int(w * 0.78)
    roi = _extract_roi_gray_f32(rgb, x0, y0, x1, y1, max_edge=_CENTER_FALLBACK_MAX_EDGE)
    if roi.size < 64:
        return 50.0, 128.0
    mean_luma = float(np.mean(roi))
    # Divide into 3x3 blocks and take top-3 sharpest blocks (ignores bokeh corners)
    blocks: list[float] = []
    bh, bw = max(16, roi.shape[0] // 3), max(16, roi.shape[1] // 3)
    for r in range(3):
        for c in range(3):
            patch = roi[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            if patch.shape[0] >= 12 and patch.shape[1] >= 12:
                blocks.append(_patch_sharpness_score(patch))
    if not blocks:
        return _patch_sharpness_score(roi), mean_luma
    blocks.sort(reverse=True)
    top = blocks[: max(1, min(3, len(blocks)))]
    return round(float(sum(top) / len(top)), 1), mean_luma


def _compute_expression_and_gaze(
    landmarks: Landmarks,
    yaw_deg: float,
    eye_status: EyeStatus,
) -> tuple[float, float, bool, float]:
    """Compute smile_score, mouth_open_ratio, awkward_mouth, and gaze_score."""
    left_corner = landmarks[61]
    right_corner = landmarks[291]
    upper_inner = landmarks[13]
    lower_inner = landmarks[14]
    left_inner = landmarks[78]
    right_inner = landmarks[308]

    mouth_w = max(4.0, float(np.linalg.norm(right_corner - left_corner)))
    inner_w = max(3.0, float(np.linalg.norm(right_inner - left_inner)))
    inner_h = float(np.linalg.norm(upper_inner - lower_inner))
    cheek_w = max(mouth_w * 1.4, float(np.linalg.norm(landmarks[454] - landmarks[234])))
    face_h = max(mouth_w * 1.4, float(np.linalg.norm(landmarks[152] - landmarks[6])))

    mouth_open_ratio = round(inner_h / max(1.0, mouth_w), 3)
    inner_open_face = inner_h / face_h

    # Corner lift relative to mid-lip center (negative Y is higher on image)
    mid_lip_y = 0.5 * float(upper_inner[1] + lower_inner[1])
    avg_corner_y = 0.5 * float(left_corner[1] + right_corner[1])
    corner_lift = (mid_lip_y - avg_corner_y) / mouth_w
    width_ratio = mouth_w / cheek_w

    # Natural neutral mouth width_ratio ~ 0.34..0.38, corner_lift ~ 0.00; smile lifts & widens
    smile_raw = (
        50.0
        + (corner_lift - 0.015) * 320.0
        + (width_ratio - 0.37) * 180.0
    )
    smile_score = _clamp100(smile_raw)

    # Detect mid-speech / awkward open mouth: tall opening without wide symmetric smile
    aspect_open = inner_h / inner_w
    awkward_mouth = bool(
        (aspect_open > 0.27 or inner_open_face > 0.068)
        and (smile_score < 58.0 or aspect_open > 0.42)
    )

    # Gaze score using MediaPipe 478 iris centers when available
    gaze_score = 78.0
    if len(landmarks) >= 478 and eye_status != "closed":
        r_iris = np.mean(landmarks[list(_RIGHT_IRIS)], axis=0)
        l_iris = np.mean(landmarks[list(_LEFT_IRIS)], axis=0)

        def _iris_center_offset(
            iris_pt: NDArray[np.float32],
            outer_pt: NDArray[np.float32],
            inner_pt: NDArray[np.float32],
        ) -> float:
            axis = inner_pt - outer_pt
            length = max(2.0, float(np.linalg.norm(axis)))
            unit = axis / length
            proj = float(np.dot(iris_pt - outer_pt, unit)) / length
            return abs(proj - 0.5)

        r_off = _iris_center_offset(r_iris, landmarks[33], landmarks[133])
        l_off = _iris_center_offset(l_iris, landmarks[362], landmarks[263])
        mean_off = 0.5 * (r_off + l_off)
        yaw_penalty = max(0.0, abs(yaw_deg) - 14.0) * 0.85
        gaze_score = _clamp100(100.0 - mean_off * 185.0 - yaw_penalty)
    elif eye_status == "closed":
        gaze_score = 20.0
    else:
        gaze_score = _clamp100(92.0 - max(0.0, abs(yaw_deg) - 12.0) * 1.4)

    return smile_score, mouth_open_ratio, awkward_mouth, gaze_score


def _compute_face_exposure_and_clipping_from_det(
    det_rgb: RGBImage,
    det_face: AnalyzedFace,
) -> tuple[float, float, bool]:
    dh, dw = det_rgb.shape[:2]
    x0 = max(0, min(dw, det_face.bounds[0]))
    y0 = max(0, min(dh, det_face.bounds[1]))
    x1 = max(x0, min(dw, det_face.bounds[2]))
    y1 = max(y0, min(dh, det_face.bounds[3]))
    face_rgb = det_rgb[y0:y1, x0:x1]
    skin_patch = det_face.skin_mask[y0:y1, x0:x1]
    if skin_patch.shape[:2] == face_rgb.shape[:2] and face_rgb.size > 0:
        skin_mask = skin_patch > 96
        pixels = face_rgb[skin_mask] if np.any(skin_mask) else face_rgb.reshape(-1, 3)
    elif face_rgb.size > 0:
        pixels = face_rgb.reshape(-1, 3)
    else:
        return 0.0, 0.0, False

    if pixels.size == 0:
        return 0.0, 0.0, False

    max_ch = np.max(pixels, axis=1)
    luma = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
    over_ratio = float(np.mean((max_ch >= 251) | (luma >= 245)))
    under_ratio = float(np.mean(luma <= 26))

    oval = det_face.landmarks[list(FACE_OVAL)]
    margin = max(2.0, min(dw, dh) * 0.008)
    edge_clipped = bool(
        float(np.min(oval[:, 0])) <= margin
        or float(np.min(oval[:, 1])) <= margin
        or float(np.max(oval[:, 0])) >= dw - 1 - margin
        or float(np.max(oval[:, 1])) >= dh - 1 - margin
    )
    return round(over_ratio, 3), round(under_ratio, 3), edge_clipped


def _resize_rgb_max_edge(rgb: RGBImage, max_edge: int) -> RGBImage:
    h, w = rgb.shape[:2]
    max_side = max(h, w)
    if max_side <= max_edge:
        return rgb
    scale = max_edge / float(max_side)
    return cv2.resize(
        rgb,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


_SIGLIP2_IQA_CACHE: dict[int, tuple[NDArray[np.float32], NDArray[np.float32]]] | None = None


def _predict_siglip2_iqa_head(embedding: NDArray[np.float32] | None) -> tuple[float, float, float] | None:
    """Evaluate calibrated SigLIP 2 (sharpness_100, exposure_100, aesthetic_100) linear head in 0.01 ms."""
    global _SIGLIP2_IQA_CACHE
    if embedding is None or embedding.ndim != 1:
        return None
    if _SIGLIP2_IQA_CACHE is None:
        npz_path = Path(__file__).resolve().parent.parent / "models" / "siglip2_iqa_head.npz"
        loaded_map: dict[int, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}
        if npz_path.is_file():
            try:
                with np.load(npz_path) as data:
                    for key in data.files:
                        if key.startswith("w_"):
                            dim_str = key[2:]
                            b_key = f"b_{dim_str}"
                            if dim_str.isdigit() and b_key in data.files:
                                loaded_map[int(dim_str)] = (
                                    np.asarray(data[key], dtype=np.float32),
                                    np.asarray(data[b_key], dtype=np.float32),
                                )
            except Exception:
                loaded_map = {}
        _SIGLIP2_IQA_CACHE = loaded_map

    head = _SIGLIP2_IQA_CACHE.get(int(embedding.shape[0]))
    if head is None:
        return None
    w_lin, b_lin = head
    scores_01 = np.clip(embedding @ w_lin + b_lin, 0.0, 1.0)
    return (
        round(float(scores_01[0]) * 100.0, 1),
        round(float(scores_01[1]) * 100.0, 1),
        round(float(scores_01[2]) * 100.0, 1),
    )


def score_native_faces(rgb: RGBImage, faces: list[AnalyzedFace]) -> list[FaceCullMetrics]:
    """Score already detected faces in native coordinates and the caller's exact order."""
    return _score_faces(rgb, rgb, [(f.landmarks, f.bounds, f) for f in faces])


def _score_faces(
    rgb: RGBImage,
    det_img: RGBImage,
    prepared_faces: list[tuple[Landmarks, tuple[int, int, int, int], AnalyzedFace]],
) -> list[FaceCullMetrics]:
    h, w = rgb.shape[:2]
    face_metrics: list[FaceCullMetrics] = []

    for idx, (lm, face_bounds, det_face) in enumerate(prepared_faces):
        euler_3d = extract_head_euler_degrees(det_face.pose_matrix)
        if euler_3d is not None:
            yaw_deg, pitch_deg, _roll_deg = euler_3d
        else:
            yaw_deg, pitch_deg = _estimate_head_pose(lm)
        cos_yaw = max(0.55, math.cos(math.radians(min(55.0, abs(yaw_deg)))))

        ear_right_raw = _eye_ear_6pt(lm, _RIGHT_EYE_6)
        ear_left_raw = _eye_ear_6pt(lm, _LEFT_EYE_6)

        # Horizontal foreshortening inflates raw EAR on turned faces; downward pitch reduces it slightly
        pitch_comp = 1.0 + max(-0.18, min(0.18, pitch_deg * 0.004))
        ear_right = round(ear_right_raw * (0.65 + 0.35 * cos_yaw) * pitch_comp, 3)
        ear_left = round(ear_left_raw * (0.65 + 0.35 * cos_yaw) * pitch_comp, 3)

        if abs(yaw_deg) >= 26.0:
            # Side profile: rely primarily on the near-camera eye (higher width / visibility)
            ear_effective = round(max(ear_right, ear_left) * 0.8 + min(ear_right, ear_left) * 0.2, 3)
        else:
            ear_effective = round(0.5 * (ear_right + ear_left), 3)

        c_right = _compute_pupil_contrast(rgb, lm, _RIGHT_EYE_RING)
        c_left = _compute_pupil_contrast(rgb, lm, _LEFT_EYE_RING)
        pupil_contrast = round(0.5 * (c_right + c_left), 3)

        left_box = _eye_bbox_norm(lm, _LEFT_EYE_RING, w, h)
        right_box = _eye_bbox_norm(lm, _RIGHT_EYE_RING, w, h)
        eye_crop_box = _combined_eyes_crop_box(left_box, right_box)

        eye_sharpness = _compute_eye_sharpness_from_boxes(rgb, left_box, right_box, yaw_deg)
        if eye_sharpness >= 58.0:
            focus_status: FocusStatus = "sharp"
        elif eye_sharpness >= 36.0:
            focus_status = "soft"
        else:
            focus_status = "blurry"

        # Precompute geometric expression baseline, then upgrade with 52-dim neural blendshapes if available
        geom_smile, mouth_open_ratio, geom_awkward, _ = _compute_expression_and_gaze(
            lm, yaw_deg, "open"
        )
        bs = det_face.blendshapes
        if bs:
            blink_l = float(bs.get("eyeBlinkLeft", 0.0))
            blink_r = float(bs.get("eyeBlinkRight", 0.0))
            squint_l = float(bs.get("eyeSquintLeft", 0.0))
            squint_r = float(bs.get("eyeSquintRight", 0.0))
            smile_nn = 0.5 * (float(bs.get("mouthSmileLeft", 0.0)) + float(bs.get("mouthSmileRight", 0.0)))
            jaw_open_nn = float(bs.get("jawOpen", 0.0))
            funnel_nn = float(bs.get("mouthFunnel", 0.0))
            frown_nn = 0.5 * (float(bs.get("mouthFrownLeft", 0.0)) + float(bs.get("mouthFrownRight", 0.0)))

            smile_score = _clamp100(0.74 * (38.0 + smile_nn * 68.0 - frown_nn * 28.0) + 0.26 * geom_smile)
            awkward_mouth = bool(
                ((jaw_open_nn >= 0.34 or funnel_nn >= 0.36) and smile_nn < 0.38)
                or (geom_awkward and jaw_open_nn >= 0.22)
            )
            blink_eff = min(blink_l, blink_r) * 0.25 + max(blink_l, blink_r) * 0.75 if abs(yaw_deg) < 25.0 else min(blink_l, blink_r)
            squint_eff = 0.5 * (squint_l + squint_r)
            single_wink_nn = abs(yaw_deg) < 25.0 and max(blink_l, blink_r) >= 0.62
            geom_closed = ear_effective < 0.155 or (ear_effective < 0.180 and pupil_contrast < 0.16)
            if blink_eff >= 0.54 or single_wink_nn or (blink_eff >= 0.42 and geom_closed):
                eye_status: EyeStatus = "closed"
            elif (squint_eff >= 0.38 or blink_eff >= 0.30 or ear_effective < 0.220) and (
                smile_score >= 52.0 or pupil_contrast >= 0.24
            ):
                eye_status = "squint"
            else:
                eye_status = "open"

            _, _, _, geom_gaze = _compute_expression_and_gaze(lm, yaw_deg, eye_status)
            if eye_status == "closed":
                gaze_score = 20.0
            else:
                look_dev_h = 0.5 * (
                    abs(float(bs.get("eyeLookOutLeft", 0.0)) - float(bs.get("eyeLookInLeft", 0.0)))
                    + abs(float(bs.get("eyeLookOutRight", 0.0)) - float(bs.get("eyeLookInRight", 0.0)))
                )
                look_dev_v = 0.5 * (
                    max(float(bs.get("eyeLookUpLeft", 0.0)), float(bs.get("eyeLookDownLeft", 0.0)))
                    + max(float(bs.get("eyeLookUpRight", 0.0)), float(bs.get("eyeLookDownRight", 0.0)))
                )
                nn_gaze = _clamp100(100.0 - (look_dev_h * 55.0 + look_dev_v * 45.0) - max(0.0, abs(yaw_deg) - 14.0) * 0.8)
                gaze_score = _clamp100(0.65 * nn_gaze + 0.35 * geom_gaze)
        else:
            smile_score = geom_smile
            awkward_mouth = geom_awkward
            min_eye = min(ear_right, ear_left)
            single_eye_blink = abs(yaw_deg) < 25.0 and min_eye < 0.135
            if ear_effective < 0.165 or (ear_effective < 0.190 and pupil_contrast < 0.18) or single_eye_blink:
                eye_status = "closed"
            elif ear_effective < 0.225 and (smile_score >= 52.0 or pupil_contrast >= 0.25):
                eye_status = "squint"
            else:
                eye_status = "open"
            _, _, _, gaze_score = _compute_expression_and_gaze(lm, yaw_deg, eye_status)

        over_ratio, under_ratio, edge_clipped = _compute_face_exposure_and_clipping_from_det(
            det_img, det_face
        )

        # Face sub-scores
        if eye_status == "open":
            eye_open_comp = _clamp100(86.0 + min(14.0, (ear_effective - 0.22) * 95.0))
        elif eye_status == "squint":
            eye_open_comp = _clamp100(68.0 + (pupil_contrast - 0.2) * 25.0)
        else:
            eye_open_comp = _clamp100(max(2.0, ear_effective * 75.0))

        expr_comp = _clamp100(0.55 * max(40.0, smile_score) + 0.45 * gaze_score - (32.0 if awkward_mouth else 0.0))
        expo_comp = _clamp100(
            96.0
            - over_ratio * 110.0
            - under_ratio * 85.0
            - (18.0 if edge_clipped else 0.0)
        )

        face_score = (
            0.38 * eye_open_comp
            + 0.32 * eye_sharpness
            + 0.18 * expr_comp
            + 0.12 * expo_comp
        )
        if eye_status == "closed":
            face_score = min(face_score, 44.0)
        elif focus_status == "blurry":
            face_score = min(face_score, 49.0)
        face_score = _clamp100(face_score)

        issues: list[tuple[str, str]] = []
        if eye_status == "closed":
            issues.append(("eyes_closed", "闭眼"))
        elif eye_status == "squint":
            issues.append(("smile_squint", "微笑眯眼"))
        if focus_status == "blurry":
            issues.append(("eyes_blurry", "眼部跑焦"))
        elif focus_status == "soft":
            issues.append(("soft_focus", "轻微柔焦"))
        if awkward_mouth:
            issues.append(("awkward_mouth", "张嘴抓拍"))
        if over_ratio > 0.12:
            issues.append(("face_overexposed", "面部过曝"))
        if under_ratio > 0.25:
            issues.append(("face_underexposed", "面部欠曝"))
        if edge_clipped:
            issues.append(("edge_clipped", "构图截断"))

        fx0, fy0, fx1, fy1 = face_bounds
        face_box = [
            round(_clamp01(fx0 / max(1, w)), 5),
            round(_clamp01(fy0 / max(1, h)), 5),
            round(_clamp01((fx1 - fx0) / max(1, w)), 5),
            round(_clamp01((fy1 - fy0) / max(1, h)), 5),
        ]
        face_metrics.append(
            FaceCullMetrics(
                face_index=idx,
                label=f"人物 {idx + 1}",
                face_box=face_box,
                eye_crop_box=list(eye_crop_box),
                left_eye_box=[round(v, 5) for v in left_box],
                right_eye_box=[round(v, 5) for v in right_box],
                ear_left=ear_left,
                ear_right=ear_right,
                ear_effective=ear_effective,
                eye_status=eye_status,
                pupil_contrast=pupil_contrast,
                eye_sharpness=eye_sharpness,
                focus_status=focus_status,
                smile_score=smile_score,
                mouth_open_ratio=mouth_open_ratio,
                awkward_mouth=awkward_mouth,
                gaze_score=gaze_score,
                overexposed_ratio=over_ratio,
                underexposed_ratio=under_ratio,
                edge_clipped=edge_clipped,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                face_score=face_score,
                issues=[label for _, label in issues],
                reason_codes=[code for code, _ in issues],
            )
        )

    return face_metrics


def analyze_photo_array(
    path: str,
    rgb: RGBImage,
    face_analyzer: FaceAnalyzer,
    *,
    captured_at: datetime | None = None,
    is_raw: bool = False,
    cached: bool = False,
    vision_suite: HeavyAIVisionSuite | None = None,
    micro_suite: BuiltinMicroModelSuite | None = None,
) -> tuple[PhotoCullAnalysis, _VisualSignature]:
    """Analyze one decoded image using neural blendshapes, 3D pose, SigLIP 2 & micro-IQA."""
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    resolved_micro = micro_suite if micro_suite is not None else get_builtin_micro_suite()

    # Always run 478-landmark detection on bounded downsampled views (<=1600px, retry <=2400px)
    # Never resize per-face skin masks back to full native (w, h) or allocate full-frame float32 gray.
    det_img = _resize_rgb_max_edge(rgb, _CULL_DETECTION_MAX_EDGE)
    det_faces = face_analyzer.analyze(det_img)
    need_retry = (
        max(h, w) > _CULL_DETECTION_MAX_EDGE
        and (
            not det_faces
            or max((f.bounds[2] - f.bounds[0]) / float(max(1, det_img.shape[1])) for f in det_faces) < 0.11
        )
    )
    if need_retry:
        retry_img = _resize_rgb_max_edge(rgb, _CULL_TINY_FACE_MAX_EDGE)
        retry_faces = face_analyzer.analyze(retry_img)
        if retry_faces or not det_faces:
            det_img = retry_img
            det_faces = retry_faces

    dh, dw = det_img.shape[:2]
    inv = np.array([w / float(max(1, dw)), h / float(max(1, dh))], dtype=np.float32)

    prepared_faces: list[tuple[Landmarks, tuple[int, int, int, int], AnalyzedFace]] = []
    for f in det_faces:
        lm_native = f.landmarks * inv
        bx0 = max(0, int(round(f.bounds[0] * inv[0])))
        by0 = max(0, int(round(f.bounds[1] * inv[1])))
        bx1 = min(w, int(round(f.bounds[2] * inv[0])))
        by1 = min(h, int(round(f.bounds[3] * inv[1])))
        prepared_faces.append((lm_native, (bx0, by0, bx1, by1), f))

    # Match face rescue and identity extraction exactly. Rounding horizontal
    # position to 1% and sorting by area can swap front and back rows.
    prepared_faces.sort(key=lambda item: item[1][0] + item[1][2])

    face_metrics = _score_faces(rgb, det_img, prepared_faces)
    closed_faces = [fm.face_index for fm in face_metrics if fm.eye_status == "closed"]
    blurry_faces = [fm.face_index for fm in face_metrics if fm.focus_status == "blurry"]
    awkward_faces = [fm.face_index for fm in face_metrics if fm.awkward_mouth]
    any_blendshapes = any(f.blendshapes for f in det_faces)

    # Aggregate photo-level scores (group portrait rule: primary subjects' worst eye/focus pulls down photo)
    if face_metrics:
        max_face_w = max(fm.face_box[2] for fm in face_metrics)
        primary_indices = {
            fm.face_index
            for fm in face_metrics
            if fm.face_box[2] >= max_face_w * 0.45
        }
        primary_faces = [fm for fm in face_metrics if fm.face_index in primary_indices]
        closed_faces = [idx for idx in closed_faces if idx in primary_indices]
        blurry_faces = [idx for idx in blurry_faces if idx in primary_indices]
        awkward_faces = [idx for idx in awkward_faces if idx in primary_indices]

        eye_vals = [
            88.0 + min(12.0, (fm.ear_effective - 0.22) * 90.0)
            if fm.eye_status == "open"
            else (70.0 if fm.eye_status == "squint" else 8.0)
            for fm in primary_faces
        ]
        eye_open_score = _clamp100(0.72 * min(eye_vals) + 0.28 * (sum(eye_vals) / len(eye_vals)))
        focus_vals = [fm.eye_sharpness for fm in primary_faces]
        focus_score = _clamp100(0.62 * min(focus_vals) + 0.38 * (sum(focus_vals) / len(focus_vals)))

        expr_vals = [
            0.55 * max(40.0, fm.smile_score)
            + 0.45 * fm.gaze_score
            - (32.0 if fm.awkward_mouth else 0.0)
            for fm in primary_faces
        ]
        expression_score = _clamp100(0.55 * min(expr_vals) + 0.45 * (sum(expr_vals) / len(expr_vals)))

        expo_vals = [
            96.0
            - fm.overexposed_ratio * 110.0
            - fm.underexposed_ratio * 85.0
            - (18.0 if fm.edge_clipped else 0.0)
            for fm in primary_faces
        ]
        exposure_comp_score = _clamp100(sum(expo_vals) / len(expo_vals))
    else:
        focus_score, luma = _compute_center_subject_sharpness_and_luma(rgb)
        eye_open_score = 72.0
        expression_score = 68.0
        exposure_comp_score = _clamp100(92.0 - abs(luma - 128.0) * 0.35)

    # Neural IQA / Aesthetics: prefer Google SigLIP 2 calibrated IQA head (`siglip2_iqa_head.npz`)
    # fused with built-in `pc_portrait_iqa_v1.onnx` when available!
    iqa_pred = resolved_micro.predict_portrait_iqa(det_img) if resolved_micro is not None else None
    cull_emb = vision_suite.predict_culling_embedding(det_img) if vision_suite is not None else None
    semantic_vec = cull_emb.embedding if cull_emb is not None else None
    emb_model_id = cull_emb.model_id if cull_emb is not None else None
    siglip_iqa = _predict_siglip2_iqa_head(semantic_vec)

    if siglip_iqa is not None:
        sig_sharp, sig_expo, sig_aesth = siglip_iqa
        aesthetic_score = (
            _clamp100(0.72 * sig_aesth + 0.28 * iqa_pred.aesthetic_score)
            if iqa_pred is not None
            else _clamp100(sig_aesth)
        )
        if not face_metrics:
            focus_score = _clamp100(0.45 * focus_score + 0.55 * sig_sharp)
        exposure_comp_score = _clamp100(0.60 * exposure_comp_score + 0.40 * sig_expo)
    elif iqa_pred is not None:
        aesthetic_score = iqa_pred.aesthetic_score
        if not face_metrics:
            focus_score = _clamp100(0.55 * focus_score + 0.45 * iqa_pred.sharpness_iq)
        exposure_comp_score = _clamp100(0.68 * exposure_comp_score + 0.32 * iqa_pred.exposure_quality)
    else:
        aesthetic_score = round(0.5 * focus_score + 0.5 * exposure_comp_score, 1)

    overall = (
        0.36 * eye_open_score
        + 0.30 * focus_score
        + 0.17 * expression_score
        + 0.10 * exposure_comp_score
        + 0.07 * aesthetic_score
    )
    if closed_faces:
        overall = min(overall, 48.0)
    if blurry_faces:
        overall = min(overall, 52.0)
    if not face_metrics and focus_score < 36.0:
        overall = min(overall, 50.0)
    overall_score = _clamp100(overall)

    has_closed = len(closed_faces) > 0
    has_blurry = len(blurry_faces) > 0 or (not face_metrics and focus_score < 36.0)
    has_awkward = len(awkward_faces) > 0

    tags: list[tuple[str, str]] = []
    if closed_faces:
        tags.extend(("eyes_closed", f"人物{i + 1}闭眼") for i in closed_faces[:2])
    if blurry_faces:
        tags.extend(("eyes_blurry", f"人物{i + 1}跑焦") for i in blurry_faces[:2])
    elif not face_metrics and focus_score < 36.0:
        tags.append(("subject_blurry", "主体跑焦"))
    if awkward_faces:
        tags.append(("awkward_mouth", "张嘴抓拍"))
    if not has_closed and face_metrics:
        if any(fm.eye_status == "squint" for fm in primary_faces):
            tags.append(("smile_squint", "微笑眯眼"))
        else:
            tags.append(("all_eyes_open", "全员睁眼") if len(primary_faces) > 1 else ("eyes_open", "眼部睁开"))
    if not has_blurry and focus_score >= 68.0:
        tags.append(("eyes_sharp", "眼部锐利") if face_metrics else ("subject_sharp", "主体清晰"))
    if face_metrics and max(fm.smile_score for fm in primary_faces) >= 62.0 and not has_awkward:
        tags.append(("natural_smile", "自然微笑"))
    if iqa_pred is not None and aesthetic_score >= 76.0 and not has_closed and not has_blurry:
        tags.append(("good_lighting", "高审美光影"))
    if face_metrics and any(fm.overexposed_ratio > 0.12 for fm in primary_faces):
        tags.append(("face_overexposed", "面部过曝"))
    if face_metrics and any(fm.edge_clipped for fm in primary_faces):
        tags.append(("edge_clipped", "边缘截断"))
    if not face_metrics:
        tags.append(("no_face", "无人脸回退"))

    sig = _build_visual_signature(
        rgb,
        face_metrics,
        captured_at=captured_at,
        path=path,
        semantic_embedding=semantic_vec,
        embedding_model=emb_model_id,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    analysis = PhotoCullAnalysis(
        path=path,
        filename=Path(path).name,
        is_raw=is_raw,
        width=w,
        height=h,
        captured_at=captured_at.isoformat() if captured_at else None,
        overall_score=overall_score,
        eye_open_score=eye_open_score,
        focus_score=focus_score,
        expression_score=expression_score,
        exposure_composition_score=exposure_comp_score,
        aesthetic_score=aesthetic_score,
        embedding_model=emb_model_id,
        blendshapes_active=any_blendshapes,
        face_count=len(face_metrics),
        closed_eye_faces=closed_faces,
        blurry_eye_faces=blurry_faces,
        awkward_mouth_faces=awkward_faces,
        has_closed_eye=has_closed,
        has_blurry_eye=has_blurry,
        has_awkward_mouth=has_awkward,
        tags=[label for _, label in tags[:5]],
        reason_codes=[code for code, _ in tags[:5]],
        faces=face_metrics,
        cached=cached,
        duration_ms=elapsed_ms,
    )
    return analysis, sig


