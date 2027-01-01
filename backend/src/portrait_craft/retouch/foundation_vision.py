"""Apache-2.0 foundation vision & self-owned ONNX micro-model runtime adapters.

Provides:
  1. `MediaPipeHandAnalyzer`: 21-point 3D hand skeleton + palm/finger skin & ring/nail guards
  2. `MediaPipeHairSegmenter`: Dedicated neural hair confidence map (`hair_segmenter.tflite`)
  3. `BuiltinMicroModelSuite`: Thread-safe ONNX Runtime inference for Portrait Craft's 5 built-in
     Apache-2.0 micro-models (`pc_skin_unet_v2`, `pc_neural_color_lut_v1`, `pc_eyeglass_deglare_v1`,
     `pc_portrait_iqa_v1`, `pc_face_restore_unet_v1`).
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.foundation_models import resolve_foundation_model_path
from portrait_craft.retouch.mediapipe_runtime import task_resources

if TYPE_CHECKING:
    from mediapipe.tasks.python import vision

FloatMap = NDArray[np.float32]

# MediaPipe 21-point hand skeleton bone chains and anatomical zones
_HAND_BONE_CHAINS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),      # Thumb
    (0, 5, 6, 7, 8),      # Index
    (0, 9, 10, 11, 12),   # Middle
    (0, 13, 14, 15, 16),  # Ring
    (0, 17, 18, 19, 20),  # Pinky
)
_PALM_LOOP: tuple[int, ...] = (0, 1, 5, 9, 13, 17)
_FINGERTIP_NAIL_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
_DISTAL_PHALANX_PAIRS: tuple[tuple[int, int], ...] = ((3, 4), (7, 8), (11, 12), (15, 16), (19, 20))

INTENT_ROUTER_LABELS: tuple[str, ...] = (
    "exposure_up",
    "exposure_down",
    "wb_warmer",
    "wb_cooler",
    "skin_smooth",
    "neutral_gray",
    "skin_whiten",
    "skin_unify",
    "blemish_clean",
    "eyeglass_deglare",
    "shine_control",
    "eye_bag_fatigue",
    "fine_wrinkle",
    "nasolabial_fold",
    "teeth_whiten",
    "outer_flyaway",
    "clothing_dewrinkle",
    "bg_blur",
    "denoise",
    "deblur_face_restore",
    "relight_fill",
    "dehaze_clarity",
    "hand_neck_refine",
    "autopilot_all",
)


def encode_fnv1a_char_ngrams(text: str, dim: int = 1024) -> NDArray[np.float32]:
    """Bit-exact OS-independent FNV-1a 32-bit signed char 1/2/3/4-gram hashing into L2-unit vector."""
    norm = " ".join(text.strip().casefold().split())
    vec = np.zeros(dim, dtype=np.float32)
    if not norm:
        return vec
    padded = f"^{norm}$"
    grams: list[str] = [ch for ch in norm if "\u4e00" <= ch <= "\u9fff"]
    for n_len in (2, 3, 4):
        if len(padded) >= n_len:
            for i in range(len(padded) - n_len + 1):
                grams.append(padded[i : i + n_len])

    for g in grams:
        h = 2166136261
        for b in g.encode("utf-8"):
            h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        idx = h % dim
        sign = 1.0 if ((h >> 17) & 1) == 0 else -1.0
        vec[idx] += sign

    norm_val = float(np.linalg.norm(vec))
    if norm_val > 1e-6:
        vec /= norm_val
    return vec


@dataclass(slots=True)
class SkinLesionSegMaps:
    """5-class semantic skin lesion & decal probability maps `[0, 1]` from `pc_skin_lesion_seg_v1.onnx`."""

    acne_redness: FloatMap
    freckle_pigment: FloatMap
    mole_nevus: FloatMap
    decal_sequin: FloatMap
    oil_shine: FloatMap


def _crop_bytes(value: NDArray[Any] | tuple[NDArray[Any], ...]) -> int:
    return sum(item.nbytes for item in value) if isinstance(value, tuple) else value.nbytes


def _expand_map(values: FloatMap, shape: tuple[int, int]) -> FloatMap:
    """Give each caller private, writable pixels while retaining just the model grid."""
    if values.shape[:2] == shape:
        return values.copy()
    return cv2.resize(values, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def _expand_residual(
    maps: tuple[FloatMap, FloatMap],
    shape: tuple[int, int],
    limits: tuple[float, float] = (0.0, 1.0),
) -> tuple[FloatMap, FloatMap]:
    # Clip after interpolation. Clipping the small grid first changes boundary pixels.
    mask = _expand_map(maps[0], shape)
    np.clip(mask, limits[0], limits[1], out=mask)
    return mask, _expand_map(maps[1], shape)


def _expand_lesions(probs: FloatMap, mask: FloatMap) -> SkinLesionSegMaps:
    def masked(index: int) -> FloatMap:
        channel = _expand_map(probs[index], mask.shape[:2])
        channel *= mask
        return channel

    return SkinLesionSegMaps(
        acne_redness=masked(0),
        freckle_pigment=masked(1),
        mole_nevus=masked(2),
        decal_sequin=masked(3),
        oil_shine=masked(4),
    )


def _expand_folds(residual: FloatMap, shape: tuple[int, int]) -> FloatMap:
    out = _expand_map(residual, shape)
    np.clip(out, -0.20, 0.20, out=out)
    return out


@dataclass(slots=True)
class DetectedHand:
    """21-point hand skeleton in source pixels with handedness label."""

    landmarks: NDArray[np.float32]  # (21, 3): x_px, y_px, z_rel
    handedness: str
    score: float
    bounds: tuple[int, int, int, int]


@dataclass(slots=True)
class HandSemanticMasks:
    """Source-sized soft masks built from 21-point neural hand landmarks."""

    hands_skin: FloatMap
    nail_and_ring_guard: FloatMap
    hands_count: int


@dataclass(slots=True)
class PortraitIQAPrediction:
    """Neural portrait aesthetic, sharpness & scene lighting diagnosis scores in [0, 1]."""

    aesthetic_score: float       # 0..100 scaled for UI/culling
    sharpness_iq: float          # 0..100 subject crispness
    exposure_quality: float      # 0..100 tonal balance
    backlight_prob: float        # [0, 1]
    warm_indoor_prob: float      # [0, 1]
    cool_shade_prob: float       # [0, 1]
    studio_backdrop_prob: float  # [0, 1]
    model_id: str = "pc_portrait_iqa_v1"


class MediaPipeHandAnalyzer:
    """Lazy, thread-safe Apache-2.0 21-point Hand Landmarker (`hand_landmarker.task`)."""

    name = "mediapipe-hands-21"

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        max_hands: int = 8,
        detection_max_side: int = 1280,
        min_detection_confidence: float = 0.45,
    ) -> None:
        self._explicit_path = model_path
        self.max_hands = max_hands
        self.detection_max_side = detection_max_side
        self.min_detection_confidence = min_detection_confidence
        self._landmarker: vision.HandLandmarker | None = None
        self._unavailable = False
        self._lock = threading.Lock()

    @property
    def model_path(self) -> Path:
        return resolve_foundation_model_path("hand_landmarker.task", self._explicit_path)

    @property
    def available(self) -> bool:
        return (not self._unavailable) and self.model_path.is_file()

    def _get_landmarker(self) -> vision.HandLandmarker | None:
        if self._unavailable:
            return None
        if self._landmarker is not None:
            return self._landmarker
        path = self.model_path
        if not path.is_file():
            return None
        try:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            opts = vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=self.max_hands,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=0.45,
            )
            with task_resources():
                self._landmarker = vision.HandLandmarker.create_from_options(opts)
        except Exception:
            self._unavailable = True
            self._landmarker = None
        return self._landmarker

    def analyze(self, image: RGBImage) -> list[DetectedHand]:
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            return []
        height, width = image.shape[:2]
        scale = min(1.0, self.detection_max_side / max(height, width))
        thumb = (
            cv2.resize(
                image,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1.0
            else image
        )
        with self._lock:
            landmarker = self._get_landmarker()
            if landmarker is None:
                return []
            import mediapipe as mp

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(thumb, dtype=np.uint8))
            try:
                res = landmarker.detect(mp_img)
            except Exception:
                return []

        hands: list[DetectedHand] = []
        raw_lms = res.hand_landmarks or []
        raw_handed = res.handedness or []
        sx, sy = float(max(1, width - 1)), float(max(1, height - 1))
        for idx, lm_list in enumerate(raw_lms):
            if len(lm_list) != 21:
                continue
            pts = np.array([(p.x * sx, p.y * sy, p.z) for p in lm_list], dtype=np.float32)
            x0 = max(0, int(np.floor(float(pts[:, 0].min()))))
            y0 = max(0, int(np.floor(float(pts[:, 1].min()))))
            x1 = min(width, int(np.ceil(float(pts[:, 0].max()))) + 1)
            y1 = min(height, int(np.ceil(float(pts[:, 1].max()))) + 1)
            label = "Right"
            score = 0.8
            if idx < len(raw_handed) and raw_handed[idx]:
                cat = raw_handed[idx][0]
                label = str(getattr(cat, "category_name", "Right") or "Right")
                score = float(getattr(cat, "score", 0.8))
            hands.append(DetectedHand(landmarks=pts, handedness=label, score=score, bounds=(x0, y0, x1, y1)))
        return hands

    def build_semantic_masks(self, image: RGBImage) -> HandSemanticMasks | None:
        """Build 21-point anatomical hand skin and fingernail/wedding-ring protection masks."""
        hands = self.analyze(image)
        if not hands:
            return None
        h, w = image.shape[:2]
        skin_u8 = np.zeros((h, w), dtype=np.uint8)
        guard_u8 = np.zeros((h, w), dtype=np.uint8)

        for hand in hands:
            pts_xy = hand.landmarks[:, :2]
            palm_span = max(8.0, float(np.linalg.norm(pts_xy[0] - pts_xy[9])))
            # Fill palm polygon
            palm_pts = np.rint(pts_xy[list(_PALM_LOOP)]).astype(np.int32)
            cv2.fillConvexPoly(skin_u8, cv2.convexHull(palm_pts), 255)

            # Draw tapered finger bone capsules
            for chain_idx, chain in enumerate(_HAND_BONE_CHAINS):
                base_r = palm_span * (0.17 if chain_idx == 0 else 0.145)
                for seg_i in range(len(chain) - 1):
                    p0 = pts_xy[chain[seg_i]]
                    p1 = pts_xy[chain[seg_i + 1]]
                    taper = 1.0 - 0.14 * seg_i
                    rad = max(2, int(round(base_r * taper)))
                    c0 = (int(round(float(p0[0]))), int(round(float(p0[1]))))
                    c1 = (int(round(float(p1[0]))), int(round(float(p1[1]))))
                    cv2.line(skin_u8, c0, c1, 255, rad * 2, lineType=cv2.LINE_AA)
                    cv2.circle(skin_u8, c1, rad, 255, -1, lineType=cv2.LINE_AA)

            # Protect fingernails along oriented distal phalanges (DIP -> TIP, including extended gel manicure tips)
            # plus wedding/engagement rings on ring (13->14) & middle (9->10) fingers and wrist watch/bracelet (0).
            nail_rx = max(2, int(round(palm_span * 0.115)))
            nail_ry = max(2, int(round(palm_span * 0.082)))
            for dip_idx, tip_idx in _DISTAL_PHALANX_PAIRS:
                dip_p = pts_xy[dip_idx]
                tip_p = pts_xy[tip_idx]
                vec = tip_p - dip_p
                v_len = float(np.linalg.norm(vec))
                ang_deg = float(np.degrees(np.arctan2(vec[1], vec[0]))) if v_len > 1.0 else 0.0
                # Shift nail oval slightly past fingertip landmark to cover extended manicure tips of any color
                nail_center = tip_p + (vec / max(v_len, 1.0)) * (palm_span * 0.028)
                cv2.ellipse(
                    guard_u8,
                    (int(round(float(nail_center[0]))), int(round(float(nail_center[1])))),
                    (nail_rx, nail_ry),
                    ang_deg,
                    0,
                    360,
                    245,
                    -1,
                    lineType=cv2.LINE_AA,
                )
            for mcp_i, pip_i, val_u8 in ((13, 14, 225), (9, 10, 175)):
                ring_pt = 0.52 * pts_xy[mcp_i] + 0.48 * pts_xy[pip_i]
                cv2.circle(
                    guard_u8,
                    (int(round(float(ring_pt[0]))), int(round(float(ring_pt[1])))),
                    max(2, int(round(palm_span * 0.115))),
                    val_u8,
                    -1,
                    lineType=cv2.LINE_AA,
                )

        skin_soft = cv2.GaussianBlur(skin_u8.astype(np.float32) / 255.0, (0, 0), max(1.2, min(h, w) * 0.0025))
        guard_soft = cv2.GaussianBlur(guard_u8.astype(np.float32) / 255.0, (0, 0), max(1.0, min(h, w) * 0.002))
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
            guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            skin_soft = np.clip(
                cv2.ximgproc.guidedFilter(guide, skin_soft, max(2, round(min(h, w) / 260)), 1e-3),
                0.0,
                1.0,
            ).astype(np.float32)
        return HandSemanticMasks(
            hands_skin=np.ascontiguousarray(np.clip(skin_soft, 0.0, 1.0), dtype=np.float32),
            nail_and_ring_guard=np.ascontiguousarray(np.clip(guard_soft, 0.0, 1.0), dtype=np.float32),
            hands_count=len(hands),
        )

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None


class MediaPipeHairSegmenter:
    """Lazy, thread-safe Apache-2.0 neural hair segmenter (`hair_segmenter.tflite`)."""

    name = "mediapipe-hair-segmenter"

    def __init__(self, *, model_path: Path | None = None) -> None:
        self._explicit_path = model_path
        self._segmenter: vision.ImageSegmenter | None = None
        self._unavailable = False
        self._lock = threading.Lock()

    @property
    def model_path(self) -> Path:
        return resolve_foundation_model_path("hair_segmenter.tflite", self._explicit_path)

    @property
    def available(self) -> bool:
        return (not self._unavailable) and self.model_path.is_file()

    def predict_hair_matte(self, image: RGBImage) -> FloatMap | None:
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0 or self._unavailable:
            return None
        path = self.model_path
        if not path.is_file():
            return None

        h, w = image.shape[:2]
        scale = min(1.0, 768.0 / max(h, w))
        thumb = (
            np.ascontiguousarray(
                cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA),
                dtype=np.uint8,
            )
            if scale < 1.0
            else np.ascontiguousarray(image, dtype=np.uint8)
        )
        with self._lock:
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_tasks
                from mediapipe.tasks.python import vision

                if self._segmenter is None:
                    opts = vision.ImageSegmenterOptions(
                        base_options=mp_tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
                        running_mode=vision.RunningMode.IMAGE,
                        output_category_mask=False,
                        output_confidence_masks=True,
                    )
                    with task_resources():
                        self._segmenter = vision.ImageSegmenter.create_from_options(opts)
                res = self._segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=thumb))
                if not res.confidence_masks or len(res.confidence_masks) < 2:
                    return None
                hair_small = np.asarray(res.confidence_masks[1].numpy_view(), dtype=np.float32).squeeze().copy()
            except Exception:
                self._unavailable = True
                return None

        resized = cv2.resize(np.clip(hair_small, 0.0, 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
            guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            r = max(2, min(10, round(min(h, w) / 240)))
            resized = cv2.ximgproc.guidedFilter(guide, resized.astype(np.float32), r, 8e-4)
        return np.ascontiguousarray(np.clip(resized, 0.0, 1.0), dtype=np.float32)

    def close(self) -> None:
        with self._lock:
            if self._segmenter is not None:
                self._segmenter.close()
                self._segmenter = None


# ============================================================================
# Exact 64-dim Color LUT Descriptor (matches PyTorch training 1:1)
# ============================================================================

_QUANT_LEVELS = np.array([0.02, 0.08, 0.16, 0.25, 0.38, 0.50, 0.62, 0.75, 0.84, 0.92, 0.98], dtype=np.float32)
_HUE_CENTERS = (-2.618, -1.571, -0.524, 0.524, 1.571, 2.618)


def extract_color_lut_descriptor(rgb_01: NDArray[np.float32]) -> NDArray[np.float32]:
    """Extract the 64-dim multi-band & opponent-hue descriptor for `pc_neural_color_lut_v1.onnx`."""
    flat = np.clip(rgb_01.reshape(-1, 3).astype(np.float32, copy=False), 0.0, 1.0)
    if flat.shape[0] > 16384:
        stride = max(1, flat.shape[0] // 16384)
        flat = flat[::stride]
    if flat.shape[0] == 0:
        return np.zeros((1, 64), dtype=np.float32)

    r = flat[:, 0]
    g = flat[:, 1]
    b = flat[:, 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    rg = r - g
    yb = 0.5 * (r + g) - b
    chroma = np.sqrt(rg * rg + yb * yb + 1e-8).astype(np.float32)

    l_sorted = np.sort(luma)
    n_pts = l_sorted.shape[0]
    q_idx = np.clip(np.rint(_QUANT_LEVELS * (n_pts - 1)).astype(np.int64), 0, n_pts - 1)
    l_quants = l_sorted[q_idx]  # (11,)

    means = np.array(
        [r.mean(), g.mean(), b.mean(), luma.mean(), rg.mean(), yb.mean(), chroma.mean()],
        dtype=np.float32,
    )
    ddof = 1 if n_pts > 1 else 0
    stds = np.array(
        [r.std(ddof=ddof), g.std(ddof=ddof), b.std(ddof=ddof), luma.std(ddof=ddof), rg.std(ddof=ddof), yb.std(ddof=ddof)],
        dtype=np.float32,
    )

    w_sh = np.clip((0.36 - luma) / 0.26, 0.0, 1.0)
    w_hi = np.clip((luma - 0.60) / 0.26, 0.0, 1.0)
    w_mid = np.clip(1.0 - w_sh - w_hi, 0.0, 1.0)
    band_list: list[float] = []
    for wb in (w_sh, w_mid, w_hi):
        w_sum = float(wb.sum()) + 1e-4
        band_list.extend(
            [
                float(wb.mean()),
                float((wb * r).sum() / w_sum),
                float((wb * g).sum() / w_sum),
                float((wb * b).sum() / w_sum),
                float((wb * rg).sum() / w_sum),
                float((wb * yb).sum() / w_sum),
            ]
        )

    ang = np.arctan2(yb, rg)
    c_gate = np.clip((chroma - 0.03) / 0.15, 0.0, 1.0)
    sec_list: list[float] = []
    for c_ang in _HUE_CENTERS:
        diff = np.mod(ang - c_ang + math.pi, 2.0 * math.pi) - math.pi
        sw = np.clip(1.0 - np.abs(diff) / (math.pi / 3.0), 0.0, 1.0) * c_gate
        sw_sum = float(sw.sum()) + 1e-4
        sec_list.extend(
            [
                float(sw.mean()),
                float((sw * chroma).sum() / sw_sum),
                float((sw * luma).sum() / sw_sum),
            ]
        )

    extras = np.array(
        [
            float(l_quants[-1] - l_quants[0]),
            float(l_quants[8] - l_quants[2]),
            float((chroma > 0.12).mean()),
            float((luma > 0.82).mean()),
        ],
        dtype=np.float32,
    )
    vec = np.concatenate(
        [
            l_quants,
            means,
            stds,
            np.asarray(band_list, dtype=np.float32),
            np.asarray(sec_list, dtype=np.float32),
            extras,
        ]
    ).astype(np.float32)
    return np.ascontiguousarray(vec[None, :], dtype=np.float32)


# ============================================================================
# Built-in Self-Owned Apache-2.0 ONNX Micro-Model Suite
# ============================================================================

# Built-in ONNX micro-models trained on / derived from MIT-Adobe FiveK (research/non-commercial dataset).
# Excluded in strict commercial builds and blocked at runtime whenever `allow_fivek_micro_models` is False.
FIVEK_RESEARCH_MICRO_MODELS: frozenset[str] = frozenset(
    {
        "pc_fivek_adaptive_3dlut_v1.onnx",
        "pc_nafnet_face_sculpt_v1.onnx",
        "pc_nafnet_dewrinkle_v1.onnx",
        "pc_skin_lesion_seg_v1.onnx",
        "pc_pair_param_regressor_v1.onnx",
        "pc_neural_dehaze_v1.onnx",
        "pc_horizon_upright_v1.onnx",
    }
)

BUILTIN_MICRO_MODEL_PROVENANCE: dict[str, dict[str, Any]] = {
    "pc_skin_unet_v2.onnx": {
        "license": "Apache-2.0",
        "data_provenance": "synthetic_procedural",
        "commercial_safe_provenance": True,
    },
    "pc_neural_color_lut_v1.onnx": {
        "license": "Apache-2.0",
        "data_provenance": "synthetic_procedural",
        "commercial_safe_provenance": True,
    },
    "pc_eyeglass_deglare_v1.onnx": {
        "license": "Apache-2.0",
        "data_provenance": "synthetic_procedural",
        "commercial_safe_provenance": True,
    },
    "pc_portrait_iqa_v1.onnx": {
        "license": "Apache-2.0",
        "data_provenance": "synthetic_procedural",
        "commercial_safe_provenance": True,
    },
    "pc_face_restore_unet_v1.onnx": {
        "license": "Apache-2.0",
        "data_provenance": "synthetic_procedural",
        "commercial_safe_provenance": True,
    },
    "pc_intent_router_v1.onnx": {
        "license": "Apache-2.0",
        "data_provenance": "synthetic_text",
        "commercial_safe_provenance": True,
    },
    "pc_fivek_adaptive_3dlut_v1.onnx": {
        "license": "Apache-2.0 (code) / MIT-Adobe FiveK (dataset)",
        "data_provenance": "mit_adobe_fivek_research",
        "commercial_safe_provenance": False,
    },
    "pc_nafnet_face_sculpt_v1.onnx": {
        "license": "MIT (arch) / MIT-Adobe FiveK (dataset)",
        "data_provenance": "mit_adobe_fivek_research",
        "commercial_safe_provenance": False,
    },
    "pc_nafnet_dewrinkle_v1.onnx": {
        "license": "MIT (arch) / MIT-Adobe FiveK (dataset)",
        "data_provenance": "mit_adobe_fivek_research",
        "commercial_safe_provenance": False,
    },
    "pc_skin_lesion_seg_v1.onnx": {
        "license": "MIT (arch) / MIT-Adobe FiveK (dataset)",
        "data_provenance": "mit_adobe_fivek_research",
        "commercial_safe_provenance": False,
    },
    "pc_pair_param_regressor_v1.onnx": {
        "license": "MIT (arch) / MIT-Adobe FiveK (dataset)",
        "data_provenance": "mit_adobe_fivek_research",
        "commercial_safe_provenance": False,
    },
    "pc_neural_dehaze_v1.onnx": {
        "license": "MIT (arch) / MIT-Adobe FiveK (dataset)",
        "data_provenance": "mit_adobe_fivek_research",
        "commercial_safe_provenance": False,
    },
    "pc_horizon_upright_v1.onnx": {
        "license": "MIT (arch) / MIT-Adobe FiveK (dataset)",
        "data_provenance": "mit_adobe_fivek_research",
        "commercial_safe_provenance": False,
    },
}


def _pad_multiple(arr: NDArray[np.float32], mult: int = 8) -> tuple[NDArray[np.float32], int, int]:
    """Pad NCHW tensor along H and W with reflection to a multiple of `mult`."""
    _, _, h, w = arr.shape
    ph = (mult - (h % mult)) % mult
    pw = (mult - (w % mult)) % mult
    if ph == 0 and pw == 0:
        return arr, h, w
    mode = "reflect" if (h > ph and w > pw) else "edge"
    padded = np.pad(arr, ((0, 0), (0, 0), (0, ph), (0, pw)), mode=mode)
    return np.ascontiguousarray(padded, dtype=np.float32), h, w


class BuiltinMicroModelSuite:
    """Thread-safe lazy ONNX Runtime executor for the built-in micro-models."""

    # DirectML has a 5D tensor reshape driver bug on `(B, N, N, N, 3)`.
    _DML_EXCLUDED_MODELS: frozenset[str] = frozenset(
        {"pc_neural_color_lut_v1.onnx", "pc_fivek_adaptive_3dlut_v1.onnx"}
    )

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        prefer_cpu: bool = False,
        strict_commercial_provenance: bool | None = None,
    ) -> None:
        self._models_dir = models_dir
        self._prefer_cpu = prefer_cpu
        self._strict_commercial_provenance = strict_commercial_provenance
        self._sessions: dict[str, Any] = {}
        self._session_uses_dml: dict[str, bool] = {}
        self._cpu_fallback_models: set[str] = set()
        self._model_locks: dict[str, threading.Lock] = {}
        self._failed: set[str] = set()
        self._meta_lock = threading.Lock()
        self._crop_cache_lock = threading.Lock()
        self._crop_infer_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        # Retain inference grids, never a full-size set of maps for every face
        # in a batch. Also bound custom inference sizes independently of count.
        self._crop_cache_max_entries = 48
        self._crop_cache_max_bytes = 96 * 1024 * 1024
        self._crop_cache_bytes = 0

    @staticmethod
    def _array_digest(arr: NDArray[Any] | None) -> tuple[Any, ...] | None:
        if arr is None:
            return None
        return (
            arr.shape,
            str(arr.dtype),
            hashlib.blake2b(np.ascontiguousarray(arr), digest_size=12).digest(),
        )

    @staticmethod
    def _crop_cache_key(
        model_name: str,
        crop_rgb: NDArray[Any],
        mask: NDArray[Any],
        max_infer_edge: int,
    ) -> tuple[Any, ...]:
        crop_h = hashlib.blake2b(np.ascontiguousarray(crop_rgb), digest_size=12).digest()
        mask_h = hashlib.blake2b(np.ascontiguousarray(mask), digest_size=12).digest()
        return (model_name, crop_rgb.shape, str(crop_rgb.dtype), mask.shape, str(mask.dtype), max_infer_edge, crop_h, mask_h)

    def _crop_cache_get(self, key: tuple[Any, ...]) -> Any | None:
        with self._crop_cache_lock:
            hit = self._crop_infer_cache.get(key)
            if hit is not None:
                self._crop_infer_cache.move_to_end(key)
            return hit

    def _crop_cache_put(self, key: tuple[Any, ...], value: NDArray[Any] | tuple[NDArray[Any], ...]) -> None:
        size = _crop_bytes(value)
        with self._crop_cache_lock:
            previous = self._crop_infer_cache.pop(key, None)
            if previous is not None:
                self._crop_cache_bytes -= _crop_bytes(previous)
            if size > self._crop_cache_max_bytes:
                return
            self._crop_infer_cache[key] = value
            self._crop_cache_bytes += size
            while (
                len(self._crop_infer_cache) > self._crop_cache_max_entries
                or self._crop_cache_bytes > self._crop_cache_max_bytes
            ):
                _, evicted = self._crop_infer_cache.popitem(last=False)
                self._crop_cache_bytes -= _crop_bytes(evicted)

    def _is_strict_commercial_provenance(self) -> bool:
        if self._strict_commercial_provenance is not None:
            return self._strict_commercial_provenance
        from portrait_craft.core.edition import get_edition_policy

        return not get_edition_policy().allow_fivek_micro_models

    def is_model_blocked(self, filename: str) -> bool:
        """Return True when `filename` is blocked by commercial dataset-provenance policy."""
        return self._is_strict_commercial_provenance() and filename in FIVEK_RESEARCH_MICRO_MODELS

    def resolve_path(self, filename: str) -> Path:
        return resolve_foundation_model_path(filename, models_dir=self._models_dir)

    def has_model(self, filename: str) -> bool:
        if self.is_model_blocked(filename):
            return False
        return filename not in self._failed and self.resolve_path(filename).is_file()

    def _lock_for(self, filename: str) -> threading.Lock:
        with self._meta_lock:
            lk = self._model_locks.get(filename)
            if lk is None:
                lk = threading.Lock()
                self._model_locks[filename] = lk
            return lk

    def _get_session(self, filename: str) -> Any | None:
        if self.is_model_blocked(filename):
            return None
        if filename in self._failed:
            return None
        cached = self._sessions.get(filename)
        if cached is not None:
            return cached
        model_lock = self._lock_for(filename)
        with model_lock:
            if filename in self._failed:
                return None
            cached = self._sessions.get(filename)
            if cached is not None:
                return cached
            path = self.resolve_path(filename)
            if not path.is_file():
                return None
            try:
                from portrait_craft.ai_runtime.coreml import (
                    COREML,
                    maybe_specialize_crops,
                    micro_coreml,
                )
                from portrait_craft.ai_runtime.cuda_loader import preload_nvidia_cuda_runtime

                preload_nvidia_cuda_runtime()
                import onnxruntime as ort

                from portrait_craft.ai_runtime.mlx_provider import MLX, AppleSession, micro_provider

                avail = list(ort.get_available_providers())
                cpu_requested = self._prefer_cpu or filename in self._cpu_fallback_models
                route = None if cpu_requested else micro_provider(path)
                if route == MLX:
                    try:
                        accelerated = AppleSession(path)
                    except Exception:
                        self._cpu_fallback_models.add(filename)
                        cpu_requested = True
                    else:
                        self._sessions[filename] = accelerated
                        self._session_uses_dml[filename] = False
                        return accelerated
                opts = ort.SessionOptions()
                source: str | bytes = str(path)
                if cpu_requested or route == "CPUExecutionProvider":
                    provs: list[Any] = ["CPUExecutionProvider"]
                    uses_dml = False
                else:
                    candidates = [
                        p
                        for p in (
                            "CUDAExecutionProvider",
                            "CoreMLExecutionProvider",
                            "DmlExecutionProvider",
                            "CPUExecutionProvider",
                        )
                        if p in avail and not (p == "DmlExecutionProvider" and filename in self._DML_EXCLUDED_MODELS)
                    ] or ["CPUExecutionProvider"]
                    uses_dml = "DmlExecutionProvider" in candidates and candidates[0] == "DmlExecutionProvider"
                    provs = []
                    for p in candidates:
                        if p == "CUDAExecutionProvider":
                            provs.append(
                                (
                                    "CUDAExecutionProvider",
                                    {
                                        "arena_extend_strategy": "kSameAsRequested",
                                        "cudnn_conv_algo_search": "HEURISTIC",
                                    },
                                )
                            )
                        elif p == COREML:
                            source, provider = micro_coreml(opts, path)
                            provs.append(provider)
                        else:
                            provs.append(p)
                opts.log_severity_level = 3
                cpu_only = provs == ["CPUExecutionProvider"]
                opts.enable_mem_pattern = not (cpu_only or uses_dml)
                opts.enable_cpu_mem_arena = not cpu_only
                if uses_dml:
                    exec_mode = getattr(ort, "ExecutionMode", None)
                    if exec_mode is not None and hasattr(exec_mode, "ORT_SEQUENTIAL"):
                        opts.execution_mode = exec_mode.ORT_SEQUENTIAL
                try:
                    sess = ort.InferenceSession(source, sess_options=opts, providers=provs)
                except Exception:
                    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
                    uses_dml = False
                actual_provs = list(sess.get_providers())
                if actual_provs[:1] == [COREML]:
                    sess = maybe_specialize_crops(ort, path, sess)
                self._session_uses_dml[filename] = bool(actual_provs and actual_provs[0] == "DmlExecutionProvider")
                self._sessions[filename] = sess
                return sess
            except Exception:
                self._failed.add(filename)
                return None

    def _force_cpu_session(self, filename: str) -> Any | None:
        """Replace a GPU session after an execution failure or non-finite output."""
        model_lock = self._lock_for(filename)
        with model_lock:
            self._cpu_fallback_models.add(filename)
            existing = self._sessions.get(filename)
            if existing is not None:
                provs = list(existing.get_providers()) if hasattr(existing, "get_providers") else []
                if provs and provs[0] == "CPUExecutionProvider":
                    return existing
                self._sessions.pop(filename, None)
                self._session_uses_dml.pop(filename, None)
                close_fn = getattr(existing, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()
            path = self.resolve_path(filename)
            if not path.is_file():
                return None
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                opts.enable_mem_pattern = False
                opts.enable_cpu_mem_arena = False
                sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
                self._session_uses_dml[filename] = False
                self._sessions[filename] = sess
                return sess
            except Exception:
                self._failed.add(filename)
                return None

    @staticmethod
    def _outputs_are_finite(outs: list[Any]) -> bool:
        for out in outs:
            arr = np.asarray(out)
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                return False
        return True

    def _run_session(self, filename: str, sess: Any, feeds: dict[str, Any]) -> list[Any]:
        # CUDAExecutionProvider & CPUExecutionProvider C++ sessions are thread-safe for concurrent Run().
        # DirectML ORT_SEQUENTIAL requires per-session serialization.
        try:
            if self._session_uses_dml.get(filename, False):
                with self._lock_for(filename):
                    outs = list(sess.run(None, feeds))
            else:
                outs = list(sess.run(None, feeds))
            if self._outputs_are_finite(outs):
                return outs
        except Exception:
            # Some Apple graphs only reject particular input shapes at run time.
            if not hasattr(sess, "get_providers") or sess.get_providers()[:1] not in (
                ["CoreMLExecutionProvider"], ["MLXExecutionProvider"],
            ):
                raise
        provs = list(sess.get_providers()) if hasattr(sess, "get_providers") else []
        if provs and provs[0] != "CPUExecutionProvider":
            cpu_sess = self._force_cpu_session(filename)
            if cpu_sess is not None:
                cpu_outs = list(cpu_sess.run(None, feeds))
                if self._outputs_are_finite(cpu_outs):
                    return cpu_outs
        raise ValueError(f"Non-finite output tensor from built-in ONNX micro-model '{filename}'")

    def active_providers(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for fname, sess in list(self._sessions.items()):
            with contextlib.suppress(Exception):
                provs = list(sess.get_providers())
                if provs:
                    out[fname] = str(provs[0])
        return out

    def predict_skin_unet(
        self,
        crop_rgb: RGBImage,
        skin_mask_u8: NDArray[np.uint8],
        *,
        max_infer_edge: int = 512,
    ) -> tuple[FloatMap, NDArray[np.float32]] | None:
        """Run `pc_skin_unet_v2.onnx` returning `(blemish_prob [H, W], skin_residual [H, W, 3])`."""
        if crop_rgb.size == 0:
            return None
        sess = self._get_session("pc_skin_unet_v2.onnx")
        if sess is None:
            return None

        cache_key = self._crop_cache_key("pc_skin_unet_v2.onnx", crop_rgb, skin_mask_u8, max_infer_edge)
        cached = self._crop_cache_get(cache_key)
        if cached is not None:
            return _expand_residual(cached, crop_rgb.shape[:2])

        h, w = crop_rgb.shape[:2]
        scale = min(1.0, float(max_infer_edge) / float(max(h, w)))
        if scale < 1.0:
            iw, ih = max(8, round(w * scale)), max(8, round(h * scale))
            rgb_s = cv2.resize(crop_rgb, (iw, ih), interpolation=cv2.INTER_AREA)
            msk_s = cv2.resize(skin_mask_u8, (iw, ih), interpolation=cv2.INTER_AREA)
        else:
            rgb_s = crop_rgb
            msk_s = skin_mask_u8

        rgb_f = rgb_s.astype(np.float32) / 255.0 - 0.5
        msk_f = (msk_s.astype(np.float32) / 255.0)[..., None]
        nchw = np.concatenate([rgb_f, msk_f], axis=2).transpose(2, 0, 1)[None, ...]
        padded, ih_orig, iw_orig = _pad_multiple(np.ascontiguousarray(nchw, dtype=np.float32), 8)

        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session("pc_skin_unet_v2.onnx", sess, {in_name: padded})
        except Exception:
            return None

        prob = np.asarray(outs[0], dtype=np.float32)[0, 0, :ih_orig, :iw_orig]
        res = np.asarray(outs[1], dtype=np.float32)[0, :, :ih_orig, :iw_orig].transpose(1, 2, 0)
        result = (prob.copy(), res.copy())
        self._crop_cache_put(cache_key, result)
        return _expand_residual(result, (h, w))

    def predict_neural_color_lut(
        self,
        source_rgb_01: NDArray[np.float32],
        ref_rgb_01: NDArray[np.float32],
    ) -> NDArray[np.float32] | None:
        """Run `pc_neural_color_lut_v1.onnx` returning a `(17, 17, 17, 3)` float32 LUT table."""
        sess = self._get_session("pc_neural_color_lut_v1.onnx")
        if sess is None:
            return None
        src_f = extract_color_lut_descriptor(source_rgb_01)
        ref_f = extract_color_lut_descriptor(ref_rgb_01)
        try:
            inputs = sess.get_inputs()
            outs = self._run_session(
                "pc_neural_color_lut_v1.onnx",
                sess,
                {inputs[0].name: src_f, inputs[1].name: ref_f},
            )
        except Exception:
            return None
        lut = np.asarray(outs[0], dtype=np.float32).reshape(17, 17, 17, 3)
        return np.ascontiguousarray(np.clip(lut, 0.0, 1.0), dtype=np.float32)

    def predict_eyeglass_deglare(
        self,
        crop_rgb: RGBImage,
        lens_mask_01: FloatMap,
        *,
        max_infer_edge: int = 384,
    ) -> tuple[FloatMap, NDArray[np.float32]] | None:
        """Run `pc_eyeglass_deglare_v1.onnx` returning `(glare_prob [H, W], clean_residual [H, W, 3])`."""
        if crop_rgb.size == 0:
            return None
        sess = self._get_session("pc_eyeglass_deglare_v1.onnx")
        if sess is None:
            return None

        cache_key = self._crop_cache_key("pc_eyeglass_deglare_v1.onnx", crop_rgb, lens_mask_01, max_infer_edge)
        cached = self._crop_cache_get(cache_key)
        if cached is not None:
            return _expand_residual(cached, crop_rgb.shape[:2])

        h, w = crop_rgb.shape[:2]
        scale = min(1.0, float(max_infer_edge) / float(max(h, w)))
        if scale < 1.0:
            iw, ih = max(8, round(w * scale)), max(8, round(h * scale))
            rgb_s = cv2.resize(crop_rgb, (iw, ih), interpolation=cv2.INTER_AREA)
            msk_s = cv2.resize(lens_mask_01, (iw, ih), interpolation=cv2.INTER_AREA)
        else:
            rgb_s = crop_rgb
            msk_s = lens_mask_01

        rgb_f = rgb_s.astype(np.float32) / 255.0
        msk_f = np.clip(msk_s.astype(np.float32), 0.0, 1.0)[..., None]
        nchw = np.concatenate([rgb_f, msk_f], axis=2).transpose(2, 0, 1)[None, ...]
        padded, ih_orig, iw_orig = _pad_multiple(np.ascontiguousarray(nchw, dtype=np.float32), 8)

        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session("pc_eyeglass_deglare_v1.onnx", sess, {in_name: padded})
        except Exception:
            return None

        prob = np.asarray(outs[0], dtype=np.float32)[0, 0, :ih_orig, :iw_orig]
        res = np.asarray(outs[1], dtype=np.float32)[0, :, :ih_orig, :iw_orig].transpose(1, 2, 0)
        result = (prob.copy(), res.copy())
        self._crop_cache_put(cache_key, result)
        return _expand_residual(result, (h, w))

    def predict_portrait_iqa(
        self,
        image: RGBImage | NDArray[np.float32],
    ) -> PortraitIQAPrediction | None:
        """Run `pc_portrait_iqa_v1.onnx` on an uint8 or float32 [0, 1] RGB image."""
        if image.size == 0:
            return None
        sess = self._get_session("pc_portrait_iqa_v1.onnx")
        if sess is None:
            return None
        resized = cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA)
        arr = (
            np.clip(resized, 0.0, 1.0).astype(np.float32)
            if image.dtype == np.float32
            else (resized.astype(np.float32) / 255.0)
        )
        tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        try:
            in_name = sess.get_inputs()[0].name
            outs_iqa = self._run_session("pc_portrait_iqa_v1.onnx", sess, {in_name: tensor})
            scores = np.asarray(outs_iqa[0], dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if scores.size < 7:
            return None
        return PortraitIQAPrediction(
            aesthetic_score=round(float(np.clip(scores[0] * 100.0, 0.0, 100.0)), 1),
            sharpness_iq=round(float(np.clip(scores[1] * 100.0, 0.0, 100.0)), 1),
            exposure_quality=round(float(np.clip(scores[2] * 100.0, 0.0, 100.0)), 1),
            backlight_prob=round(float(np.clip(scores[3], 0.0, 1.0)), 4),
            warm_indoor_prob=round(float(np.clip(scores[4], 0.0, 1.0)), 4),
            cool_shade_prob=round(float(np.clip(scores[5], 0.0, 1.0)), 4),
            studio_backdrop_prob=round(float(np.clip(scores[6], 0.0, 1.0)), 4),
        )

    def predict_face_restore_512(
        self,
        aligned_512_rgb: RGBImage,
        *,
        fidelity_w: float = 0.80,
    ) -> RGBImage | None:
        """Run `pc_face_restore_unet_v1.onnx` on a 512x512 aligned face crop."""
        if aligned_512_rgb.size == 0:
            return None
        sess = self._get_session("pc_face_restore_unet_v1.onnx")
        if sess is None:
            return None
        clamped_w = round(float(np.clip(fidelity_w, 0.65, 0.95)), 3)
        cache_key = (
            "pc_face_restore_unet_v1.onnx",
            self._array_digest(aligned_512_rgb),
            clamped_w,
        )
        cached = self._crop_cache_get(cache_key)
        if cached is not None:
            return cached.copy()
        h, w = aligned_512_rgb.shape[:2]
        rgb_f = aligned_512_rgb.astype(np.float32) / 255.0 - 0.5
        fid_f = np.full((h, w, 1), clamped_w, dtype=np.float32)
        nchw = np.concatenate([rgb_f, fid_f], axis=2).transpose(2, 0, 1)[None, ...]
        padded, ih_orig, iw_orig = _pad_multiple(np.ascontiguousarray(nchw, dtype=np.float32), 8)
        try:
            in_name = sess.get_inputs()[0].name
            outs_f = self._run_session("pc_face_restore_unet_v1.onnx", sess, {in_name: padded})
            out_raw = np.asarray(outs_f[0], dtype=np.float32)
        except Exception:
            return None
        pred = out_raw[0, :, :ih_orig, :iw_orig].transpose(1, 2, 0)
        res_u8 = np.rint(np.clip(pred, 0.0, 1.0) * 255.0).astype(np.uint8)
        self._crop_cache_put(cache_key, res_u8)
        return res_u8.copy()

    def predict_fivek_adaptive_3dlut(
        self,
        image: RGBImage | NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
        """Run Apache-2.0 MIT-Adobe FiveK Expert-C `pc_fivek_adaptive_3dlut_v1.onnx` -> `(weights [3], lut_33 [33,33,33,3])`."""
        if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
            return None
        sess = self._get_session("pc_fivek_adaptive_3dlut_v1.onnx")
        if sess is None:
            return None
        arr_01 = (
            np.clip(image, 0.0, 1.0).astype(np.float32)
            if image.dtype == np.float32
            else (image.astype(np.float32) / 255.0)
        )
        resized = cv2.resize(arr_01, (256, 256), interpolation=cv2.INTER_AREA)
        tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session("pc_fivek_adaptive_3dlut_v1.onnx", sess, {in_name: tensor})
        except Exception:
            return None
        weights = np.asarray(outs[0], dtype=np.float32).reshape(3)
        lut_33 = np.asarray(outs[1], dtype=np.float32).reshape(33, 33, 33, 3)
        return weights, np.ascontiguousarray(np.clip(lut_33, 0.0, 1.0), dtype=np.float32)

    def predict_nafnet_face_sculpt(
        self,
        rgb: RGBImage | NDArray[np.float32],
        skin_mask_01: FloatMap,
        normals_xyz: NDArray[np.float32] | None = None,
        *,
        max_infer_edge: int = 384,
    ) -> tuple[FloatMap, NDArray[np.float32]] | None:
        """Run MIT Megvii NAFNet `pc_nafnet_face_sculpt_v1.onnx` -> `(neutral_gray [H,W], fold_residual [H,W,3])`."""
        if rgb.size == 0 or rgb.ndim != 3:
            return None
        sess = self._get_session("pc_nafnet_face_sculpt_v1.onnx")
        if sess is None:
            return None

        h, w = rgb.shape[:2]
        valid_normals = (
            normals_xyz if (normals_xyz is not None and normals_xyz.shape[:2] == (h, w)) else None
        )
        cache_key = (
            "pc_nafnet_face_sculpt_v1.onnx",
            self._array_digest(rgb),
            self._array_digest(skin_mask_01),
            self._array_digest(valid_normals),
            max_infer_edge,
        )
        cached = self._crop_cache_get(cache_key)
        if cached is not None:
            return _expand_residual(cached, (h, w), (0.34, 0.66))

        rgb_01 = (
            np.clip(rgb, 0.0, 1.0).astype(np.float32)
            if rgb.dtype == np.float32
            else (rgb.astype(np.float32) / 255.0)
        )
        msk_01 = np.clip(skin_mask_01.astype(np.float32), 0.0, 1.0)

        scale = min(1.0, float(max_infer_edge) / float(max(h, w)))
        if scale < 1.0:
            iw, ih = max(16, round(w * scale)), max(16, round(h * scale))
            rgb_s = cv2.resize(rgb_01, (iw, ih), interpolation=cv2.INTER_AREA)
            msk_s = cv2.resize(msk_01, (iw, ih), interpolation=cv2.INTER_AREA)
            norm_s = (
                cv2.resize(valid_normals, (iw, ih), interpolation=cv2.INTER_LINEAR)
                if valid_normals is not None
                else None
            )
        else:
            ih, iw = h, w
            rgb_s = rgb_01
            msk_s = msk_01
            norm_s = valid_normals

        if norm_s is None:
            # Smooth anatomical convexity proxy normal field when 3D Metric3D normals were not precomputed
            yy, xx = np.mgrid[0:ih, 0:iw].astype(np.float32)
            nx = ((xx / max(1.0, float(iw - 1))) * 2.0 - 1.0) * 0.55 * msk_s
            ny = ((yy / max(1.0, float(ih - 1))) * 2.0 - 1.0) * 0.45 * msk_s
            nz = np.sqrt(np.maximum(0.05, 1.0 - nx * nx - ny * ny))
            norm_s = np.stack([nx, ny, nz], axis=-1).astype(np.float32)

        in_7 = np.concatenate(
            [rgb_s - 0.5, norm_s.astype(np.float32), msk_s[..., None]],
            axis=2,
        ).transpose(2, 0, 1)[None, ...]
        padded, ih_o, iw_o = _pad_multiple(np.ascontiguousarray(in_7, dtype=np.float32), 8)
        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session("pc_nafnet_face_sculpt_v1.onnx", sess, {in_name: padded})
        except Exception:
            return None

        ng = np.asarray(outs[0], dtype=np.float32)[0, 0, :ih_o, :iw_o]
        fold = np.asarray(outs[1], dtype=np.float32)[0, :, :ih_o, :iw_o].transpose(1, 2, 0)
        result = (ng.copy(), fold.copy())
        self._crop_cache_put(cache_key, result)
        return _expand_residual(result, (h, w), (0.34, 0.66))

    def predict_nafnet_clothing_dewrinkle(
        self,
        crop_rgb: RGBImage,
        cloth_mask_01: FloatMap,
        print_guard_01: FloatMap,
        *,
        max_infer_edge: int = 512,
    ) -> NDArray[np.float32] | None:
        """Run MIT Megvii NAFNet `pc_nafnet_dewrinkle_v1.onnx` -> `wrinkle_residual [H, W, 3]` in `[-0.20, 0.20]`."""
        if crop_rgb.size == 0 or crop_rgb.ndim != 3:
            return None
        sess = self._get_session("pc_nafnet_dewrinkle_v1.onnx")
        if sess is None:
            return None

        cache_key = (
            "pc_nafnet_dewrinkle_v1.onnx",
            self._array_digest(crop_rgb),
            self._array_digest(cloth_mask_01),
            self._array_digest(print_guard_01),
            max_infer_edge,
        )
        cached = self._crop_cache_get(cache_key)
        if cached is not None:
            return _expand_folds(cached, crop_rgb.shape[:2])

        h, w = crop_rgb.shape[:2]
        rgb_01 = crop_rgb.astype(np.float32) / 255.0
        scale = min(1.0, float(max_infer_edge) / float(max(h, w)))
        if scale < 1.0:
            iw, ih = max(16, round(w * scale)), max(16, round(h * scale))
            rgb_s = cv2.resize(rgb_01, (iw, ih), interpolation=cv2.INTER_AREA)
            cm_s = cv2.resize(cloth_mask_01.astype(np.float32), (iw, ih), interpolation=cv2.INTER_AREA)
            pg_s = cv2.resize(print_guard_01.astype(np.float32), (iw, ih), interpolation=cv2.INTER_AREA)
        else:
            rgb_s = rgb_01
            cm_s = cloth_mask_01.astype(np.float32)
            pg_s = print_guard_01.astype(np.float32)

        in_5 = np.concatenate(
            [
                rgb_s - 0.5,
                np.clip(cm_s, 0.0, 1.0)[..., None],
                np.clip(pg_s, 0.0, 1.0)[..., None],
            ],
            axis=2,
        ).transpose(2, 0, 1)[None, ...]
        padded, ih_o, iw_o = _pad_multiple(np.ascontiguousarray(in_5, dtype=np.float32), 8)
        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session("pc_nafnet_dewrinkle_v1.onnx", sess, {in_name: padded})
        except Exception:
            return None
        res = np.asarray(outs[0], dtype=np.float32)[0, :, :ih_o, :iw_o].transpose(1, 2, 0)
        result = res.copy()
        self._crop_cache_put(cache_key, result)
        return _expand_folds(result, (h, w))

    def predict_skin_lesion_seg(
        self,
        crop_rgb: RGBImage,
        skin_mask_u8: NDArray[np.uint8],
        *,
        max_infer_edge: int = 384,
    ) -> SkinLesionSegMaps | None:
        """Run MIT Megvii NAFNet `pc_skin_lesion_seg_v1.onnx` -> 5-class semantic skin lesion & decal maps."""
        if crop_rgb.size == 0 or crop_rgb.ndim != 3:
            return None
        sess = self._get_session("pc_skin_lesion_seg_v1.onnx")
        if sess is None:
            return None

        cache_key = self._crop_cache_key("pc_skin_lesion_seg_v1.onnx", crop_rgb, skin_mask_u8, max_infer_edge)
        cached = self._crop_cache_get(cache_key)
        msk_01 = np.clip(skin_mask_u8.astype(np.float32) / 255.0, 0.0, 1.0)
        if cached is not None:
            return _expand_lesions(cached, msk_01)

        h, w = crop_rgb.shape[:2]
        rgb_01 = crop_rgb.astype(np.float32) / 255.0
        scale = min(1.0, float(max_infer_edge) / float(max(h, w)))
        if scale < 1.0:
            iw, ih = max(16, round(w * scale)), max(16, round(h * scale))
            rgb_s = cv2.resize(rgb_01, (iw, ih), interpolation=cv2.INTER_AREA)
            msk_s = cv2.resize(msk_01, (iw, ih), interpolation=cv2.INTER_AREA)
        else:
            rgb_s = rgb_01
            msk_s = msk_01

        in_4 = np.concatenate([rgb_s - 0.5, msk_s[..., None]], axis=2).transpose(2, 0, 1)[None, ...]
        padded, ih_o, iw_o = _pad_multiple(np.ascontiguousarray(in_4, dtype=np.float32), 8)
        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session("pc_skin_lesion_seg_v1.onnx", sess, {in_name: padded})
        except Exception:
            return None
        probs = np.clip(np.asarray(outs[0], dtype=np.float32)[0, :, :ih_o, :iw_o], 0.0, 1.0)
        self._crop_cache_put(cache_key, probs)
        return _expand_lesions(probs, msk_01)

    def predict_pair_parameters(
        self,
        before_01: NDArray[np.float32],
        after_01: NDArray[np.float32],
        skin_mask_01: FloatMap,
    ) -> dict[str, float] | None:
        """Run Siamese `pc_pair_param_regressor_v1.onnx` -> 16 coupled white-box darkroom & portrait parameters."""
        if before_01.ndim != 3 or after_01.ndim != 3 or before_01.size == 0 or after_01.size == 0:
            return None
        sess = self._get_session("pc_pair_param_regressor_v1.onnx")
        if sess is None:
            return None

        b64 = cv2.resize(np.clip(before_01, 0.0, 1.0).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
        a64 = cv2.resize(np.clip(after_01, 0.0, 1.0).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
        s64 = cv2.resize(np.clip(skin_mask_01, 0.0, 1.0).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
        d64 = a64 - b64
        in_10 = np.concatenate(
            [b64.transpose(2, 0, 1), a64.transpose(2, 0, 1), d64.transpose(2, 0, 1), s64[None, ...]],
            axis=0,
        )[None, ...]
        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session(
                "pc_pair_param_regressor_v1.onnx",
                sess,
                {in_name: np.ascontiguousarray(in_10, dtype=np.float32)},
            )
        except Exception:
            return None
        v = np.asarray(outs[0], dtype=np.float32).reshape(16)
        keys = (
            "exposure",
            "contrast",
            "highlights",
            "shadows",
            "whites",
            "blacks",
            "temperature",
            "tint",
            "vibrance",
            "saturation",
            "skin_smoothing",
            "neutral_gray",
            "skin_whitening",
            "skin_tone_unify",
            "blemish_removal",
            "warmth_shift",
        )
        return {k: float(v[i]) for i, k in enumerate(keys)}

    def predict_neural_dehaze(
        self,
        rgb_01: NDArray[np.float32],
        depth_01: FloatMap | None = None,
        *,
        max_infer_edge: int = 256,
    ) -> tuple[FloatMap, NDArray[np.float32]] | None:
        """Run `pc_neural_dehaze_v1.onnx` -> `(transmission_map [H,W] in [0.12,1.0], airlight_rgb [3])`."""
        if rgb_01.ndim != 3 or rgb_01.size == 0:
            return None
        sess = self._get_session("pc_neural_dehaze_v1.onnx")
        if sess is None:
            return None

        h, w = rgb_01.shape[:2]
        valid_depth = (
            depth_01
            if (depth_01 is not None and depth_01.shape[:2] == (h, w) and np.all(np.isfinite(depth_01)))
            else None
        )
        cache_key = (
            "pc_neural_dehaze_v1.onnx",
            self._array_digest(rgb_01),
            self._array_digest(valid_depth),
            max_infer_edge,
        )
        cached = self._crop_cache_get(cache_key)
        if cached is not None:
            return _expand_map(cached[0], (h, w)), cached[1].copy()

        scale = min(1.0, float(max_infer_edge) / float(max(h, w)))
        iw, ih = (max(16, round(w * scale)), max(16, round(h * scale))) if scale < 1.0 else (w, h)
        rgb_s = (
            cv2.resize(np.clip(rgb_01, 0.0, 1.0).astype(np.float32), (iw, ih), interpolation=cv2.INTER_AREA)
            if (ih, iw) != (h, w)
            else np.clip(rgb_01, 0.0, 1.0).astype(np.float32)
        )
        if valid_depth is not None:
            dep_s = (
                cv2.resize(np.clip(valid_depth, 0.0, 1.0).astype(np.float32), (iw, ih), interpolation=cv2.INTER_AREA)
                if (ih, iw) != (h, w)
                else np.clip(valid_depth, 0.0, 1.0).astype(np.float32)
            )
        else:
            dep_s = np.full((ih, iw), 0.5, dtype=np.float32)

        in_4 = np.concatenate([rgb_s, dep_s[..., None]], axis=2).transpose(2, 0, 1)[None, ...]
        padded, ih_o, iw_o = _pad_multiple(np.ascontiguousarray(in_4, dtype=np.float32), 8)
        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session("pc_neural_dehaze_v1.onnx", sess, {in_name: padded})
        except Exception:
            return None
        t_small = np.clip(np.asarray(outs[0], dtype=np.float32)[0, 0, :ih_o, :iw_o], 0.12, 1.0)
        air = np.clip(np.asarray(outs[1], dtype=np.float32).reshape(3), 0.55, 0.99)
        self._crop_cache_put(cache_key, (t_small, air))
        return _expand_map(t_small, (h, w)), air.copy()

    def predict_auto_upright(
        self,
        image: RGBImage | NDArray[np.float32],
    ) -> tuple[float, float, float] | None:
        """Run `pc_horizon_upright_v1.onnx` -> `(straighten_angle_deg, perspective_vertical, confidence)`."""
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            return None
        sess = self._get_session("pc_horizon_upright_v1.onnx")
        if sess is None:
            return None

        arr_01 = (
            np.clip(image, 0.0, 1.0).astype(np.float32)
            if image.dtype == np.float32
            else (image.astype(np.float32) / 255.0)
        )
        sub = cv2.resize(arr_01, (128, 128), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        mag = np.hypot(gx, gy)
        gate = np.clip(mag / 0.025, 0.0, 1.0)
        denom = np.maximum(mag, 0.015)
        nx = (gx / denom) * gate
        ny = (gy / denom) * gate
        in_5 = np.stack([gray - 0.5, nx, ny, nx * nx - ny * ny, 2.0 * nx * ny], axis=0)[None, ...]
        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session(
                "pc_horizon_upright_v1.onnx",
                sess,
                {in_name: np.ascontiguousarray(in_5, dtype=np.float32)},
            )
        except Exception:
            return None
        v = np.asarray(outs[0], dtype=np.float32).reshape(3)
        return (
            float(np.clip(v[0], -15.0, 15.0)),
            float(np.clip(v[1], -35.0, 35.0)),
            float(np.clip(v[2], 0.0, 1.0)),
        )

    def predict_edit_intents(
        self,
        instruction: str,
    ) -> dict[str, float] | None:
        """Run Apache-2.0 bilingual CN/EN `pc_intent_router_v1.onnx` -> `{intent_name: prob}`."""
        if not instruction or not instruction.strip():
            return None
        sess = self._get_session("pc_intent_router_v1.onnx")
        if sess is None:
            return None
        # Evaluate full instruction + individual clauses in one batched forward pass so long compound
        # multi-edit instructions never dilute shorter trailing clauses via global L2 normalization.
        clauses = [
            seg.strip()
            for seg in re.split(r"[，,；;。!\n]+|\band\b|\bplus\b|\balso\b|顺便|同时|另外", instruction, flags=re.IGNORECASE)
            if len(seg.strip()) >= 3
        ]
        segments = [instruction.strip(), *(c for c in clauses if c != instruction.strip())]
        batch_vecs = np.stack([encode_fnv1a_char_ngrams(seg, dim=1024) for seg in segments[:8]], axis=0)
        try:
            in_name = sess.get_inputs()[0].name
            outs = self._run_session(
                "pc_intent_router_v1.onnx",
                sess,
                {in_name: np.ascontiguousarray(batch_vecs, dtype=np.float32)},
            )
        except Exception:
            return None
        raw_probs = np.clip(np.asarray(outs[0], dtype=np.float32), 0.0, 1.0)
        probs = raw_probs if raw_probs.ndim == 1 else np.max(raw_probs, axis=0)
        if probs.shape[0] != len(INTENT_ROUTER_LABELS):
            return None
        return {name: float(probs[i]) for i, name in enumerate(INTENT_ROUTER_LABELS)}

    def unload_all(self) -> int:
        with self._meta_lock:
            names = list(self._sessions.keys())
        count = 0
        for fname in names:
            with self._lock_for(fname):
                sess = self._sessions.pop(fname, None)
                self._session_uses_dml.pop(fname, None)
                if sess is not None:
                    count += 1
                    close_fn = getattr(sess, "close", None)
                    if callable(close_fn):
                        with contextlib.suppress(Exception):
                            close_fn()
                    del sess
        with self._crop_cache_lock:
            self._crop_infer_cache.clear()
            self._crop_cache_bytes = 0
        return count

    def close(self) -> None:
        self.unload_all()


_GLOBAL_MICRO_SUITE: BuiltinMicroModelSuite | None = None
_GLOBAL_MICRO_LOCK = threading.Lock()


def get_builtin_micro_suite() -> BuiltinMicroModelSuite:
    """Return the shared process-wide BuiltinMicroModelSuite singleton."""
    global _GLOBAL_MICRO_SUITE
    with _GLOBAL_MICRO_LOCK:
        if _GLOBAL_MICRO_SUITE is None:
            _GLOBAL_MICRO_SUITE = BuiltinMicroModelSuite()
        return _GLOBAL_MICRO_SUITE


def builtin_micro_models_audit(
    *,
    models_dir: Path | None = None,
    strict_commercial_provenance: bool | None = None,
) -> dict[str, Any]:
    """Return structured dataset-provenance audit for all 13 built-in ONNX micro-models."""
    from portrait_craft.core.edition import get_edition_policy

    strict = (
        (not get_edition_policy().allow_fivek_micro_models)
        if strict_commercial_provenance is None
        else bool(strict_commercial_provenance)
    )
    items: list[dict[str, Any]] = []
    enabled_non_commercial_count = 0
    for filename, meta in BUILTIN_MICRO_MODEL_PROVENANCE.items():
        path = resolve_foundation_model_path(filename, models_dir=models_dir)
        present = path.is_file()
        blocked = strict and filename in FIVEK_RESEARCH_MICRO_MODELS
        active = present and not blocked
        if active and not meta["commercial_safe_provenance"]:
            enabled_non_commercial_count += 1
        items.append(
            {
                "filename": filename,
                "license": meta["license"],
                "data_provenance": meta["data_provenance"],
                "commercial_safe_provenance": meta["commercial_safe_provenance"],
                "present_on_disk": present,
                "blocked_by_policy": blocked,
                "active": active,
            }
        )
    return {
        "strict_commercial_provenance": strict,
        "total_models": len(items),
        "active_count": sum(1 for it in items if it["active"]),
        "blocked_count": sum(1 for it in items if it["blocked_by_policy"]),
        "commercial_provenance_compliant": enabled_non_commercial_count == 0,
        "models": items,
    }


def unload_global_builtin_micro_suite() -> int:
    """Release all GPU/CPU sessions held by the global BuiltinMicroModelSuite singleton."""
    with _GLOBAL_MICRO_LOCK:
        if _GLOBAL_MICRO_SUITE is None:
            return 0
        return _GLOBAL_MICRO_SUITE.unload_all()


_GLOBAL_HAND_ANALYZER: MediaPipeHandAnalyzer | None = None
_GLOBAL_HAIR_SEGMENTER: MediaPipeHairSegmenter | None = None
_GLOBAL_FOUNDATION_LOCK = threading.Lock()


def get_foundation_hand_analyzer() -> MediaPipeHandAnalyzer:
    """Return shared lazy 21-point Apache-2.0 `MediaPipeHandAnalyzer` singleton."""
    global _GLOBAL_HAND_ANALYZER
    with _GLOBAL_FOUNDATION_LOCK:
        if _GLOBAL_HAND_ANALYZER is None:
            _GLOBAL_HAND_ANALYZER = MediaPipeHandAnalyzer()
        return _GLOBAL_HAND_ANALYZER


def get_foundation_hair_segmenter() -> MediaPipeHairSegmenter:
    """Return shared lazy Apache-2.0 `MediaPipeHairSegmenter` singleton."""
    global _GLOBAL_HAIR_SEGMENTER
    with _GLOBAL_FOUNDATION_LOCK:
        if _GLOBAL_HAIR_SEGMENTER is None:
            _GLOBAL_HAIR_SEGMENTER = MediaPipeHairSegmenter()
        return _GLOBAL_HAIR_SEGMENTER
