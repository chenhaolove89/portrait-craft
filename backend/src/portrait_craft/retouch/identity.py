"""Local zero-weight face identity embedding, cross-photo clustering, and tone consistency."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from numpy.typing import NDArray

from portrait_craft.core.models import FaceEdit, SessionToneTarget
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, Landmarks, Mask, RGBImage
from portrait_craft.retouch.skin_sculpt import face_axes
from portrait_craft.retouch.skin_tone import (
    SkinToneMetrics,
    adaptive_whitening_gains,
    compute_ita_metrics,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

_RIGHT_EYE_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_RIGHT_EYE for i in edge}))
_LEFT_EYE_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_LEFT_EYE for i in edge}))
_RIGHT_BROW_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_RIGHT_EYEBROW for i in edge}))
_LEFT_BROW_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_LEFT_EYEBROW for i in edge}))
_LIP_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_LIPS for i in edge}))

# Standard ArcFace 112x112 5-point similarity template:
# [viewer-left eye, viewer-right eye, nose tip, viewer-left mouth corner, viewer-right mouth corner]
_ARCFACE_112_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class FaceEmbedder(Protocol):
    """Pluggable deep face identity embedder boundary (e.g. commercial ONNX ArcFace/GhostFaceNet)."""

    @property
    def name(self) -> str: ...

    def embed(self, image: RGBImage, face: AnalyzedFace) -> NDArray[np.float32] | None: ...


def align_face_112(image: RGBImage, face: AnalyzedFace) -> RGBImage | None:
    """Align a detected face to the canonical 112x112 5-point similarity frame."""
    landmarks = face.landmarks
    if len(landmarks) >= max(FACE_OVAL) + 1:
        # MediaPipe left/right are anatomical; viewer-left eye is smaller x on upright faces.
        r_eye = np.mean(landmarks[list(_RIGHT_EYE_INDICES)], axis=0)
        l_eye = np.mean(landmarks[list(_LEFT_EYE_INDICES)], axis=0)
        eyes = sorted([r_eye, l_eye], key=lambda pt: float(pt[0]))
        mouths = sorted([landmarks[61], landmarks[291]], key=lambda pt: float(pt[0]))
        nose_tip = landmarks[1]
        src_pts = np.array([eyes[0], eyes[1], nose_tip, mouths[0], mouths[1]], dtype=np.float32)
        if float(np.linalg.norm(eyes[1] - eyes[0])) >= 4.0:
            mat, _ = cv2.estimateAffinePartial2D(src_pts, _ARCFACE_112_DST, method=cv2.LMEDS)
            if mat is not None:
                return cv2.warpAffine(
                    image,
                    mat,
                    (112, 112),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
    x0, y0, x1, y1 = face.bounds
    crop = image[max(0, y0) : min(image.shape[0], y1), max(0, x0) : min(image.shape[1], x1)]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)


class OptionalOnnxArcFaceEmbedder:
    """Optional pluggable ONNX ArcFace-compatible embedder (returns None when model absent)."""

    def __init__(self, model_path: str | Path | None = None, *, providers: Sequence[str] | None = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self._auto_provider = providers is None
        self._providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self._session: Any | None = None
        self._input_name: str | None = None
        self._input_dtype: np.dtype[Any] = np.dtype(np.float32)
        self._input_nhwc: bool = False
        self._load_attempted = False
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"onnx-arcface({self.model_path.name})" if self.model_path else "onnx-arcface(disabled)"

    def close(self) -> None:
        """Release the underlying ONNX Runtime session cleanly."""
        with self._lock:
            sess = self._session
            self._session = None
            self._input_name = None
            self._load_attempted = False
            close_fn = getattr(sess, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    def _ensure_session_locked(self) -> bool:
        if self._session is not None:
            return True
        if self._load_attempted or self.model_path is None or not self.model_path.is_file():
            return False
        self._load_attempted = True
        try:
            import onnxruntime as ort

            from portrait_craft.ai_runtime.coreml import image_session, is_apple_silicon

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            if "DmlExecutionProvider" in self._providers:
                opts.enable_mem_pattern = False
                exec_mode = getattr(ort, "ExecutionMode", None)
                if exec_mode is not None and hasattr(exec_mode, "ORT_SEQUENTIAL"):
                    opts.execution_mode = exec_mode.ORT_SEQUENTIAL
            if self._auto_provider and is_apple_silicon():
                sess = image_session(ort, self.model_path, opts=opts)
            else:
                sess = ort.InferenceSession(
                    str(self.model_path), sess_options=opts, providers=self._providers,
                )
            inp = sess.get_inputs()[0]
            self._input_name = inp.name
            type_str = str(getattr(inp, "type", "tensor(float)")).lower()
            self._input_dtype = np.dtype(np.float16) if "float16" in type_str else np.dtype(np.float32)
            shape = getattr(inp, "shape", None)
            self._input_nhwc = bool(
                isinstance(shape, (list, tuple))
                and len(shape) == 4
                and shape[3] == 3
                and shape[1] != 3
            )
            self._session = sess
            return True
        except Exception:
            self._session = None
            return False

    def _ensure_session(self) -> bool:
        with self._lock:
            return self._ensure_session_locked()

    def embed(self, image: RGBImage, face: AnalyzedFace) -> NDArray[np.float32] | None:
        aligned = align_face_112(image, face)
        if aligned is None:
            return None
        blob = (aligned.astype(np.float32) - 127.5) / 128.0
        with self._lock:
            if not self._ensure_session_locked() or self._session is None or self._input_name is None:
                return None
            tensor = (
                blob[None, ...] if self._input_nhwc else np.transpose(blob, (2, 0, 1))[None, ...]
            )
            feed = np.ascontiguousarray(tensor.astype(self._input_dtype))
            try:
                outputs = self._session.run(None, {self._input_name: feed})
            except Exception:
                return None
        vec = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        norm = _l2_normalize(vec)
        return norm if float(np.linalg.norm(norm)) > 0.5 else None


class VisionSuiteFaceEmbedder:
    """ModelPool-managed deep face identity embedder backed by HeavyAIVisionSuite (`face_embed` / `culling_iq`)."""

    def __init__(self, vision_suite: Any) -> None:
        self._vision_suite = vision_suite
        self._last_model = "vision-suite-face-embed"

    @property
    def name(self) -> str:
        return self._last_model

    def embed(self, image: RGBImage, face: AnalyzedFace) -> NDArray[np.float32] | None:
        if self._vision_suite is None:
            return None
        embed_fn = getattr(self._vision_suite, "embed_face", None)
        if not callable(embed_fn):
            return None
        res = embed_fn(image, face)
        if res is None:
            return None
        vec, model_id = res
        self._last_model = str(model_id)
        return vec


@dataclass(slots=True)
class FaceIdentityFeature:
    """Compact normalized face geometry + exposure-invariant appearance descriptor."""

    face_index: int
    embedding: NDArray[np.float32]
    skin_metrics: SkinToneMetrics
    box: tuple[int, int, int, int]
    norm_center: tuple[float, float] | None = None


@dataclass(slots=True)
class SessionPhotoFaces:
    """Extracted face features for one image in a studio session."""

    photo_id: str
    faces: list[FaceIdentityFeature]


@dataclass(slots=True)
class AssignedFaceIdentity:
    """Identity cluster assignment for a specific face in one photo."""

    photo_id: str
    face_index: int
    person_id: str
    person_label: str
    similarity: float
    skin_metrics: SkinToneMetrics
    norm_center: tuple[float, float] | None = None


@dataclass(slots=True)
class PersonClusterSummary:
    """Aggregated cross-photo identity cluster and robust target skin tone."""

    person_id: str
    person_label: str
    occurrences: int
    target_l_med: float
    target_a_med: float
    target_b_med: float
    target_ita_deg: float
    centroid: NDArray[np.float32]


@dataclass(slots=True)
class SessionIdentityResult:
    """Complete cross-photo clustering output for a batch or gallery selection."""

    assignments: dict[str, list[AssignedFaceIdentity]]
    clusters: list[PersonClusterSummary]


def _l2_normalize(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-6 or not math.isfinite(norm):
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _person_label_for_index(index: int) -> tuple[str, str]:
    if index < 26:
        letter = chr(ord("A") + index)
        return f"person_{letter.lower()}", f"人物 {letter}"
    number = index + 1
    return f"person_{number}", f"人物 {number}"


def _geometry_descriptor(landmarks: Landmarks) -> tuple[NDArray[np.float32], bool]:
    """Compute yaw-, roll-, scale-, and expression-tolerant 2D facial proportion ratios."""
    if len(landmarks) < max(FACE_OVAL) + 1:
        return np.zeros(38, dtype=np.float32), False

    right_eye_pts = landmarks[list(_RIGHT_EYE_INDICES)]
    left_eye_pts = landmarks[list(_LEFT_EYE_INDICES)]
    right_eye = np.mean(right_eye_pts, axis=0)
    left_eye = np.mean(left_eye_pts, axis=0)
    eye_dist = float(np.linalg.norm(left_eye - right_eye))
    if eye_dist < 4.0:
        return np.zeros(38, dtype=np.float32), False

    right_axis, down_axis, _ = face_axes(landmarks)

    def span_along(pts: NDArray[np.float32], axis: NDArray[np.float32]) -> float:
        proj = pts @ axis
        return float(proj.max() - proj.min())

    def h_dist(idx_a: int, idx_b: int) -> float:
        return abs(float(np.dot(landmarks[idx_a] - landmarks[idx_b], right_axis)))

    def v_dist(pt_a: NDArray[np.float32], pt_b: NDArray[np.float32]) -> float:
        return abs(float(np.dot(pt_a - pt_b, down_axis)))

    # Normalize horizontal structure by cheek width (both scale symmetrically under yaw)
    # and vertical anatomy by glabella-to-chin span (invariant to yaw and forehead caps).
    cheek_w = max(eye_dist * 1.4, float(np.linalg.norm(landmarks[454] - landmarks[234])))
    glabella_chin = max(eye_dist * 1.2, v_dist(landmarks[152], landmarks[6]))

    eye_ratio = eye_dist / cheek_w
    r_eye_w = span_along(right_eye_pts, right_axis) / cheek_w
    l_eye_w = span_along(left_eye_pts, right_axis) / cheek_w
    avg_eye_ar = 0.5 * (
        span_along(right_eye_pts, down_axis) / max(span_along(right_eye_pts, right_axis), 2.0)
        + span_along(left_eye_pts, down_axis) / max(span_along(left_eye_pts, right_axis), 2.0)
    )

    r_brow_pts = landmarks[list(_RIGHT_BROW_INDICES)]
    l_brow_pts = landmarks[list(_LEFT_BROW_INDICES)]
    r_brow_y = v_dist(right_eye, np.mean(r_brow_pts, axis=0)) / glabella_chin
    l_brow_y = v_dist(left_eye, np.mean(l_brow_pts, axis=0)) / glabella_chin
    brow_w = 0.5 * (span_along(r_brow_pts, right_axis) + span_along(l_brow_pts, right_axis)) / cheek_w

    nose_len = v_dist(landmarks[1], landmarks[6]) / glabella_chin
    nose_full = v_dist(landmarks[2], landmarks[6]) / glabella_chin
    nose_alar_w = h_dist(129, 358) / cheek_w
    nostril_w = h_dist(98, 327) / cheek_w

    lip_pts = landmarks[list(_LIP_INDICES)]
    philtrum_len = v_dist(landmarks[0], landmarks[2]) / glabella_chin
    mouth_w = h_dist(61, 291) / cheek_w
    chin_drop = v_dist(landmarks[152], np.mean(lip_pts, axis=0)) / glabella_chin

    jaw_w = h_dist(172, 397) / cheek_w
    forehead_w = h_dist(54, 284) / cheek_w
    forehead_h = v_dist(landmarks[6], landmarks[10]) / glabella_chin
    face_aspect = cheek_w / max(v_dist(landmarks[152], landmarks[10]), 4.0)
    nose_shape = h_dist(129, 358) / max(v_dist(landmarks[2], landmarks[6]), 3.0)

    features = np.array(
        [
            eye_ratio,
            r_eye_w,
            l_eye_w,
            avg_eye_ar,
            r_brow_y,
            l_brow_y,
            brow_w,
            nose_len,
            nose_full,
            nose_alar_w,
            nostril_w,
            philtrum_len,
            mouth_w,
            chin_drop,
            jaw_w,
            forehead_w,
            forehead_h,
            face_aspect,
            nose_shape,
        ],
        dtype=np.float32,
    )
    # Phase-encode normalized proportions [cos(a*x), sin(a*x)] so cosine similarity
    # equals weighted feature agreement cos(a*(x_a - x_b)) without origin singularity.
    # Calibrated sensitivity per dimension: downweight transient eye_ar/mouth_w/forehead_h.
    phase_scales = np.array(
        [
            18.0, 20.0, 20.0, 4.5,
            16.0, 16.0, 19.0,
            16.0, 16.0, 20.0, 20.0,
            22.0, 8.5, 16.0,
            18.0, 17.0, 8.5,
            11.0, 10.0,
        ],
        dtype=np.float32,
    )
    # Estimate 3D yaw asymmetry from nose tip to left/right cheek contour span.
    # Under strong 3/4 profile turns, horizontal ratios foreshorten while vertical bony ratios stay stable.
    nose_x = float(landmarks[4] @ right_axis)
    oval_x = landmarks[[234, 454]] @ right_axis
    left_span = max(1.0, abs(nose_x - float(oval_x[0])))
    right_span = max(1.0, abs(float(oval_x[1]) - nose_x))
    yaw_asym = abs(left_span - right_span) / max(1.0, left_span + right_span)
    horiz_damp = float(np.clip(1.0 - max(0.0, yaw_asym - 0.16) * 1.15, 0.42, 1.0))
    vert_boost = float(1.0 + max(0.0, yaw_asym - 0.16) * 0.55)

    dim_weights = np.array(
        [
            1.0 * horiz_damp, 0.85 * horiz_damp, 0.85 * horiz_damp, 0.45,
            0.85 * vert_boost, 0.85 * vert_boost, 0.90 * horiz_damp,
            1.0 * vert_boost, 1.0 * vert_boost, 1.1 * horiz_damp, 1.0 * horiz_damp,
            1.1 * vert_boost, 0.55 * horiz_damp, 0.95 * vert_boost,
            1.0 * horiz_damp, 0.9 * horiz_damp, 0.55 * vert_boost,
            0.85 * horiz_damp, 0.80 * horiz_damp,
        ],
        dtype=np.float32,
    )
    theta = np.clip(features, 0.0, 1.8) * phase_scales
    w_sqrt = np.sqrt(dim_weights).astype(np.float32)
    encoded = np.concatenate([np.cos(theta) * w_sqrt, np.sin(theta) * w_sqrt]).astype(np.float32)
    return _l2_normalize(encoded), True


def _appearance_descriptor(
    image: RGBImage,
    lab: NDArray[np.float32],
    face: AnalyzedFace,
    skin_metrics: SkinToneMetrics,
) -> NDArray[np.float32]:
    """Build expression- and illumination-tolerant facial structure + continuous chroma descriptor."""
    landmarks = face.landmarks
    x0, y0, x1, y1 = face.bounds
    bw = max(8, x1 - x0)
    bh = max(8, y1 - y0)

    if len(landmarks) >= max(FACE_OVAL) + 1:
        r_eye = np.mean(landmarks[list(_RIGHT_EYE_INDICES)], axis=0)
        l_eye = np.mean(landmarks[list(_LEFT_EYE_INDICES)], axis=0)
        # Anchor the third warp vertex at rigid nasal base (subnasale 2) instead of mouth
        # so broad smiles or open-mouth expressions do not warp mid/upper facial geometry.
        nose_base = landmarks[2]
        eye_dist = float(np.linalg.norm(l_eye - r_eye))
    else:
        eye_dist = 0.0

    if eye_dist >= 6.0:
        src_pts = np.array([r_eye, l_eye, nose_base], dtype=np.float32)
        dst_pts = np.array([[10.0, 11.0], [22.0, 11.0], [16.0, 18.5]], dtype=np.float32)
        mat = cv2.getAffineTransform(src_pts, dst_pts)
        aligned = cv2.warpAffine(
            image,
            mat,
            (32, 32),
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    else:
        crop = image[max(0, y0):min(image.shape[0], y1), max(0, x0):min(image.shape[1], x1)]
        if crop.size == 0:
            return np.zeros(36, dtype=np.float32)
        aligned = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)

    # Local high-pass illumination normalization suppresses cap/side-light shadow gradients.
    gray = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY).astype(np.float32)
    shading = cv2.GaussianBlur(gray, (0, 0), 3.6)
    reflectance = gray - shading
    # Focus structural descriptor on rigid brow-eye-nose bridge region [3:23, 4:28].
    mid_face = reflectance[3:23, 4:28]
    zncc = (mid_face - float(mid_face.mean())) / max(float(mid_face.std()), 1.0)
    # Detect potential eyeglass-frame occlusion across the orbital band [4:13, :] so
    # wearing vs. removing glasses retains stable nasal-bridge & brow-cheek identity cues.
    gx = cv2.Sobel(zncc, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(zncc, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    eye_band_grad = float(np.mean(mag[4:13, :]))
    cheek_band_grad = max(0.25, float(np.mean(mag[13:20, :])))
    frame_ratio = eye_band_grad / cheek_band_grad
    orbital_weight = np.ones_like(zncc, dtype=np.float32)
    if frame_ratio > 2.05:
        damp = float(np.clip(1.0 - (frame_ratio - 2.05) * 0.22, 0.52, 1.0))
        orbital_weight[4:13, :] = damp
    weighted_zncc = zncc * orbital_weight
    weighted_mag = mag * orbital_weight
    grid = cv2.resize(weighted_zncc, (4, 4), interpolation=cv2.INTER_AREA).reshape(-1)

    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    hog = np.zeros(8, dtype=np.float32)
    bin_idx = np.clip((ang / 22.5).astype(np.int32), 0, 7)
    for b in range(8):
        hog[b] = float(np.sum(weighted_mag[bin_idx == b]))
    hog = _l2_normalize(hog)

    # Relative feature chromas (invariant to uniform white-balance/exposure shifts).
    rel_feats: list[float] = []
    h, w = image.shape[:2]
    if len(landmarks) >= max(FACE_OVAL) + 1 and eye_dist >= 6.0:
        for indices in (
            _LIP_INDICES,
            _RIGHT_BROW_INDICES + _LEFT_BROW_INDICES,
            _RIGHT_EYE_INDICES + _LEFT_EYE_INDICES,
        ):
            pts = np.rint(landmarks[list(indices)]).astype(np.int32)
            rx0 = max(0, int(pts[:, 0].min()) - 2)
            ry0 = max(0, int(pts[:, 1].min()) - 2)
            rx1 = min(w, int(pts[:, 0].max()) + 3)
            ry1 = min(h, int(pts[:, 1].max()) + 3)
            if rx1 > rx0 and ry1 > ry0:
                sub = lab[ry0:ry1, rx0:rx1]
                rel_feats.extend(
                    [
                        math.tanh((float(np.median(sub[:, :, 0])) - skin_metrics.l_med) / 30.0),
                        math.tanh((float(np.median(sub[:, :, 1])) - skin_metrics.a_med) / 14.0),
                        math.tanh((float(np.median(sub[:, :, 2])) - skin_metrics.b_med) / 16.0),
                    ]
                )
            else:
                rel_feats.extend([0.0, 0.0, 0.0])
    else:
        aspect = math.tanh((bw / bh - 0.82) * 2.0)
        rel_feats.extend([aspect, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Continuous skin hue/chroma anchor without ITA's L=50 branch discontinuity under shadows.
    chroma_mag = max(4.0, math.hypot(skin_metrics.a_med, skin_metrics.b_med))
    tone_anchor = np.array(
        [
            skin_metrics.a_med / chroma_mag,
            skin_metrics.b_med / chroma_mag,
            math.tanh(skin_metrics.a_med / 18.0),
            math.tanh(skin_metrics.b_med / 22.0),
        ],
        dtype=np.float32,
    )
    structural = _l2_normalize(np.concatenate([grid, hog]).astype(np.float32))
    chroma_vec = _l2_normalize(np.concatenate([np.array(rel_feats, dtype=np.float32), tone_anchor]))
    return np.concatenate([structural * 0.65, chroma_vec * 0.35]).astype(np.float32)


def extract_face_identity(
    image: RGBImage,
    face: AnalyzedFace,
    face_index: int = 0,
    *,
    lab_image: NDArray[np.float32] | None = None,
    embedder: FaceEmbedder | None = None,
) -> FaceIdentityFeature:
    """Extract a compact normalized identity embedding and skin-tone stats for one face."""
    lab = lab_image if lab_image is not None else rgb_to_lab(image)
    skin_metrics = compute_ita_metrics(lab, face.skin_mask)
    deep_vec = embedder.embed(image, face) if embedder is not None else None
    if deep_vec is not None and deep_vec.size > 0:
        combined = _l2_normalize(deep_vec.astype(np.float32))
    else:
        geom_vec, geom_valid = _geometry_descriptor(face.landmarks)
        app_vec = _appearance_descriptor(image, lab, face, skin_metrics)
        if geom_valid:
            combined = np.concatenate([geom_vec * 0.44, _l2_normalize(app_vec) * 0.56])
        else:
            combined = _l2_normalize(app_vec)
    h, w = image.shape[:2]
    x0, y0, x1, y1 = face.bounds
    norm_cx = float(np.clip((x0 + x1) / (2.0 * max(1, w)), 0.0, 1.0))
    norm_cy = float(np.clip((y0 + y1) / (2.0 * max(1, h)), 0.0, 1.0))
    return FaceIdentityFeature(
        face_index=face_index,
        embedding=_l2_normalize(combined),
        skin_metrics=skin_metrics,
        box=face.bounds,
        norm_center=(round(norm_cx, 4), round(norm_cy, 4)),
    )


def extract_photo_identities(
    photo_id: str,
    image: RGBImage,
    faces: Sequence[AnalyzedFace],
    *,
    embedder: FaceEmbedder | None = None,
) -> SessionPhotoFaces:
    """Extract identity embeddings for all detected faces in one photo."""
    if not faces:
        return SessionPhotoFaces(photo_id=photo_id, faces=[])
    lab = rgb_to_lab(image)
    ordered = sorted(faces, key=lambda item: (item.bounds[0] + item.bounds[2]) / 2)
    features = [
        extract_face_identity(image, face, idx, lab_image=lab, embedder=embedder)
        for idx, face in enumerate(ordered)
    ]
    return SessionPhotoFaces(photo_id=photo_id, faces=features)


def cosine_similarity(vec_a: NDArray[np.float32], vec_b: NDArray[np.float32]) -> float:
    """Cosine similarity in [-1, 1] between two unit-normalized identity vectors."""
    if vec_a.shape != vec_b.shape or vec_a.size == 0:
        return 0.0
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom <= 1e-6:
        return 0.0
    return float(np.clip(np.dot(vec_a, vec_b) / denom, -1.0, 1.0))


def _max_weight_one_to_one_assignment(
    scores: NDArray[np.float32],
    min_score: float,
) -> list[tuple[int, int, float]]:
    """Find globally optimal 1-to-1 face-to-cluster pairs with similarity >= min_score.

    Uses a rectangular Jonker-Volgenant / Hungarian formulation (current faces x
    [eligible candidate clusters + per-face dummy columns]) and short-circuits when
    no pair crosses ``min_score``, avoiding cubic scaling in accumulated session clusters.
    """
    n_rows, n_cols = scores.shape
    if n_rows == 0 or n_cols == 0:
        return []

    eligible = scores >= min_score
    if not np.any(eligible):
        return []

    active_cols = np.flatnonzero(np.any(eligible, axis=0))
    n_active = int(active_cols.size)
    if n_active == 0:
        return []
    if n_rows == 1:
        best_pos = int(np.argmax(scores[0, active_cols]))
        best_col = int(active_cols[best_pos])
        best_score = float(scores[0, best_col])
        return [(0, best_col, best_score)] if best_score >= min_score else []
    if n_active == 1:
        orig_col = int(active_cols[0])
        best_row = int(np.argmax(scores[:, orig_col]))
        best_score = float(scores[best_row, orig_col])
        return [(best_row, orig_col, best_score)] if best_score >= min_score else []

    # Rectangular cost matrix: n_rows current faces x (n_active candidates + n_rows dummy columns).
    sub_scores = scores[:, active_cols]
    total_cols = n_active + n_rows
    cost = np.zeros((n_rows, total_cols), dtype=np.float64)
    cost[:, :n_active] = np.where(
        sub_scores >= min_score,
        -(sub_scores.astype(np.float64) - min_score + 0.05),
        0.0,
    )

    # 1-indexed rectangular Jonker-Volgenant / Hungarian min-cost assignment (n_rows <= total_cols).
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(total_cols + 1, dtype=np.float64)
    p = np.zeros(total_cols + 1, dtype=np.int32)
    way = np.zeros(total_cols + 1, dtype=np.int32)
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(total_cols + 1, math.inf, dtype=np.float64)
        used = np.zeros(total_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            row_costs = cost[i0 - 1]
            unused_cols = ~used[1:]
            reduced = row_costs - u[i0] - v[1:]
            better = unused_cols & (reduced < minv[1:])
            if np.any(better):
                minv[1:] = np.where(better, reduced, minv[1:])
                way[1:] = np.where(better, j0, way[1:])
            masked_minv = np.where(unused_cols, minv[1:], math.inf)
            best_idx_0 = int(np.argmin(masked_minv))
            delta = float(masked_minv[best_idx_0])
            j1 = best_idx_0 + 1

            u[p[used]] += delta
            v[used] -= delta
            unused = ~used
            minv[unused] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    matches: list[tuple[int, int, float]] = []
    for j in range(1, n_active + 1):
        row = int(p[j]) - 1
        if row >= 0:
            orig_col = int(active_cols[j - 1])
            score = float(scores[row, orig_col])
            if score >= min_score:
                matches.append((row, orig_col, score))
    matches.sort(key=lambda item: item[0])
    return matches


def cluster_session_identities(
    photos: Sequence[SessionPhotoFaces],
    *,
    similarity_threshold: float = 0.72,
) -> SessionIdentityResult:
    """Cluster faces across session photos while enforcing cannot-link within each photo."""
    cluster_sums: list[NDArray[np.float32]] = []
    cluster_centroids: list[NDArray[np.float32]] = []
    cluster_metrics: list[list[SkinToneMetrics]] = []
    assignments: dict[str, list[AssignedFaceIdentity]] = {}

    for photo in photos:
        photo_assignments: list[AssignedFaceIdentity | None] = [None] * len(photo.faces)
        if not photo.faces:
            assignments[photo.photo_id] = []
            continue

        if cluster_centroids:
            faces_mat = np.stack([face_feat.embedding for face_feat in photo.faces], axis=0)
            centroids_mat = np.stack(cluster_centroids, axis=0)
            if faces_mat.shape[1] == centroids_mat.shape[1] and faces_mat.shape[1] > 0:
                face_norms = np.linalg.norm(faces_mat, axis=1, keepdims=True)
                centroid_norms = np.linalg.norm(centroids_mat, axis=1, keepdims=True).T
                denom = face_norms * centroid_norms
                raw_dots = faces_mat @ centroids_mat.T
                sim_matrix = np.where(
                    denom > 1e-6,
                    raw_dots / np.maximum(denom, 1e-6),
                    0.0,
                )
                sim_matrix = np.clip(sim_matrix, -1.0, 1.0).astype(np.float32)
            else:
                sim_matrix = np.zeros((len(photo.faces), len(cluster_centroids)), dtype=np.float32)
            matched = _max_weight_one_to_one_assignment(sim_matrix, similarity_threshold)
        else:
            matched = []

        matched_faces = {f_idx for f_idx, _, _ in matched}
        for f_idx, c_idx, score in matched:
            feat = photo.faces[f_idx]
            cluster_sums[c_idx] = cluster_sums[c_idx] + feat.embedding
            cluster_centroids[c_idx] = _l2_normalize(cluster_sums[c_idx])
            cluster_metrics[c_idx].append(feat.skin_metrics)
            pid, plabel = _person_label_for_index(c_idx)
            photo_assignments[f_idx] = AssignedFaceIdentity(
                photo_id=photo.photo_id,
                face_index=feat.face_index,
                person_id=pid,
                person_label=plabel,
                similarity=round(score, 4),
                skin_metrics=feat.skin_metrics,
                norm_center=feat.norm_center,
            )

        for f_idx, feat in enumerate(photo.faces):
            if f_idx in matched_faces:
                continue
            new_idx = len(cluster_centroids)
            cluster_sums.append(feat.embedding.copy())
            cluster_centroids.append(_l2_normalize(feat.embedding))
            cluster_metrics.append([feat.skin_metrics])
            pid, plabel = _person_label_for_index(new_idx)
            photo_assignments[f_idx] = AssignedFaceIdentity(
                photo_id=photo.photo_id,
                face_index=feat.face_index,
                person_id=pid,
                person_label=plabel,
                similarity=1.0,
                skin_metrics=feat.skin_metrics,
                norm_center=feat.norm_center,
            )

        assignments[photo.photo_id] = [item for item in photo_assignments if item is not None]

    clusters: list[PersonClusterSummary] = []
    for idx, metrics_list in enumerate(cluster_metrics):
        pid, plabel = _person_label_for_index(idx)
        target_l = float(np.median([m.l_med for m in metrics_list]))
        target_a = float(np.median([m.a_med for m in metrics_list]))
        target_b = float(np.median([m.b_med for m in metrics_list]))
        target_ita = math.atan2(target_l - 50.0, max(target_b, 1.0)) * (180.0 / math.pi)
        clusters.append(
            PersonClusterSummary(
                person_id=pid,
                person_label=plabel,
                occurrences=len(metrics_list),
                target_l_med=round(target_l, 2),
                target_a_med=round(target_a, 2),
                target_b_med=round(target_b, 2),
                target_ita_deg=round(target_ita, 2),
                centroid=cluster_centroids[idx],
            )
        )
    return SessionIdentityResult(assignments=assignments, clusters=clusters)


def remap_face_edits_by_identity(
    source_assignments: Sequence[AssignedFaceIdentity],
    source_face_edits: Sequence[FaceEdit],
    target_assignments: Sequence[AssignedFaceIdentity],
) -> list[FaceEdit]:
    """Remap per-face edits from source photo to target photo by clustered person_id."""
    if not source_face_edits:
        return []
    source_by_index = {item.face_index: item.person_id for item in source_assignments}
    target_by_person = {item.person_id: item.face_index for item in target_assignments}
    remapped: dict[int, FaceEdit] = {}
    for edit in source_face_edits:
        person_id = source_by_index.get(edit.face_index)
        if person_id is None:
            continue
        target_index = target_by_person.get(person_id)
        if target_index is None:
            continue
        remapped[target_index] = FaceEdit(
            face_index=target_index,
            overrides=edit.overrides.model_copy(deep=True),
        )
    return [remapped[idx] for idx in sorted(remapped)]


def build_session_tone_targets(
    identity_result: SessionIdentityResult,
    *,
    strength: float = 0.65,
    min_occurrences: int = 2,
    whitening_strength: float = 0.0,
) -> dict[str, list[SessionToneTarget]]:
    """Create per-photo SessionToneTarget lists for identities appearing multiple times."""
    eff_strength = float(min(1.0, max(0.0, strength)))
    targets: dict[str, list[SessionToneTarget]] = {}
    if eff_strength <= 0.0:
        return targets

    cluster_items: dict[str, list[AssignedFaceIdentity]] = {}
    for items in identity_result.assignments.values():
        for item in items:
            cluster_items.setdefault(item.person_id, []).append(item)

    cluster_targets: dict[str, tuple[float, float, float, float]] = {}
    for person_id, items in cluster_items.items():
        if len(items) < min_occurrences:
            continue
        est_l: list[float] = []
        est_a: list[float] = []
        est_b: list[float] = []
        for item in items:
            m = item.skin_metrics
            if whitening_strength > 0.0:
                _, dl, da, db = adaptive_whitening_gains(m, whitening_strength)
                # Adaptive skin tone applies smooth lift and chroma refinement softly across core skin.
                est_l.append(min(84.0, m.l_med + dl * 0.72))
                est_a.append(m.a_med + da * 0.72)
                est_b.append(m.b_med + db * 0.72)
            else:
                est_l.append(m.l_med)
                est_a.append(m.a_med)
                est_b.append(m.b_med)

        if len(est_l) == 2 and abs(est_l[0] - est_l[1]) > 7.0:
            # Bias slightly toward the better-lit frame when one frame is strongly backlit.
            target_l = float(0.38 * min(est_l) + 0.62 * max(est_l))
        else:
            target_l = float(np.median(est_l))
        target_a = float(np.median(est_a))
        target_b = float(np.median(est_b))
        target_ita = math.atan2(target_l - 50.0, max(target_b, 1.0)) * (180.0 / math.pi)
        cluster_targets[person_id] = (
            round(target_l, 2),
            round(target_a, 2),
            round(target_b, 2),
            round(target_ita, 2),
        )

    for photo_id, items in identity_result.assignments.items():
        photo_targets: list[SessionToneTarget] = []
        for item in items:
            resolved = cluster_targets.get(item.person_id)
            if resolved is None:
                continue
            target_l, target_a, target_b, target_ita = resolved
            photo_targets.append(
                SessionToneTarget(
                    person_id=item.person_id,
                    face_index=item.face_index,
                    target_l_med=target_l,
                    target_a_med=target_a,
                    target_b_med=target_b,
                    target_ita_deg=target_ita,
                    strength=eff_strength,
                    norm_cx=item.norm_center[0] if item.norm_center else None,
                    norm_cy=item.norm_center[1] if item.norm_center else None,
                )
            )
        if photo_targets:
            targets[photo_id] = photo_targets
    return targets


def remap_session_tone_targets(
    targets: Sequence[SessionToneTarget] | None,
    target_regions: Sequence[dict[str, int]],
    image_size: tuple[int, int],
    *,
    max_center_distance: float = 0.22,
) -> list[SessionToneTarget] | None:
    """Align session tone targets to the export pass's detected face boxes using normalized locations."""
    if not targets:
        return None
    if not target_regions:
        return []
    width = max(1, int(image_size[0]))
    height = max(1, int(image_size[1]))

    spatial_indices = [
        idx for idx, t in enumerate(targets) if t.norm_cx is not None and t.norm_cy is not None
    ]
    remapped: dict[int, SessionToneTarget] = {}
    claimed_faces: set[int] = set()

    if spatial_indices:
        region_centers = [
            (
                (float(reg.get("x", 0)) + float(reg.get("width", 0)) * 0.5) / width,
                (float(reg.get("y", 0)) + float(reg.get("height", 0)) * 0.5) / height,
            )
            for reg in target_regions
        ]
        scores = np.full((len(spatial_indices), len(region_centers)), -1.0, dtype=np.float32)
        for row, t_idx in enumerate(spatial_indices):
            t = targets[t_idx]
            assert t.norm_cx is not None and t.norm_cy is not None
            for col, (rcx, rcy) in enumerate(region_centers):
                dist = math.hypot(rcx - t.norm_cx, rcy - t.norm_cy)
                if dist <= max_center_distance:
                    scores[row, col] = float(1.0 - dist / max_center_distance)
        for row, col, _score in _max_weight_one_to_one_assignment(scores, min_score=0.0):
            t = targets[spatial_indices[row]]
            remapped[col] = t.model_copy(update={"face_index": col})
            claimed_faces.add(col)

    for idx, t in enumerate(targets):
        if idx in spatial_indices:
            continue
        if 0 <= t.face_index < len(target_regions) and t.face_index not in claimed_faces:
            remapped[t.face_index] = t
            claimed_faces.add(t.face_index)

    return [remapped[f_idx] for f_idx in sorted(remapped)]


def apply_session_tone_consistency(
    crop: RGBImage,
    skin_mask: Mask,
    target: SessionToneTarget,
    *,
    makeup_protect_map: NDArray[np.float32] | None = None,
    child_safe: bool = False,
) -> RGBImage:
    """Gently align one face crop's post-retouch skin tone toward its session cluster median."""
    if target.strength <= 0.0 or not np.any(skin_mask > 20):
        return crop

    lab = rgb_to_lab(crop)
    current = compute_ita_metrics(lab, skin_mask)
    dl = target.target_l_med - current.l_med
    da = target.target_a_med - current.a_med
    db = target.target_b_med - current.b_med
    if abs(dl) < 0.45 and math.hypot(da, db) < 0.35:
        return crop

    eff_strength = target.strength * (0.45 if child_safe else 1.0)
    shift_l = float(np.clip(dl * 0.78 * eff_strength, -6.5, 6.5))
    shift_a = float(np.clip(da * 0.72 * eff_strength, -3.2, 3.2))
    shift_b = float(np.clip(db * 0.72 * eff_strength, -3.8, 3.8))

    light = lab[:, :, 0]
    skin_w = smoothstep(skin_mask.astype(np.float32) / 255.0, 0.12, 0.85)
    headroom = (1.0 - smoothstep(light, 79.0, 94.0)) * smoothstep(light, 12.0, 28.0)
    weight = skin_w * headroom
    if makeup_protect_map is not None and makeup_protect_map.shape == skin_w.shape:
        weight *= 1.0 - np.clip(makeup_protect_map, 0.0, 0.85)

    lab_out = lab.copy()
    lab_out[:, :, 0] = np.clip(light + shift_l * weight, 0.0, 100.0)
    lab_out[:, :, 1] = lab[:, :, 1] + shift_a * weight
    lab_out[:, :, 2] = lab[:, :, 2] + shift_b * weight

    converted = lab_to_rgb(lab_out)
    output = crop.copy()
    changed = weight > 0.01
    output[changed] = converted[changed]
    return output
