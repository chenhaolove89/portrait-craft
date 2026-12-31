"""ONNX inference for human parsing, face detection, face attributes, and scene parsing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.ai_runtime.cache import AssetMapCache, compute_array_sha256
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.manifest import ModelSpec
from portrait_craft.ai_runtime.pool import LoadedSession, NonFiniteOutputError
from portrait_craft.retouch.face import RGBImage

FloatMap = NDArray[np.float32]
AgeGroupLiteral = Literal["child", "adult", "senior"]
GenderHintLiteral = Literal["female", "male", "neutral"]

# Meta Sapiens-Seg 28-class official id2label indices
_SAPIENS_APPAREL_IDS: tuple[int, ...] = (1, 12, 22)  # Apparel, Lower Clothing, Upper Clothing
_SAPIENS_FOOTWEAR_IDS: tuple[int, ...] = (8, 9, 17, 18)  # Left/Right Shoe & Sock
_SAPIENS_HANDS_IDS: tuple[int, ...] = (5, 14)  # Left Hand, Right Hand
_SAPIENS_BODY_SKIN_IDS: tuple[int, ...] = (
    4,   # Left Foot
    5,   # Left Hand
    6,   # Left Lower Arm
    7,   # Left Lower Leg
    10,  # Left Upper Arm
    11,  # Left Upper Leg
    13,  # Right Foot
    14,  # Right Hand
    15,  # Right Lower Arm
    16,  # Right Lower Leg
    19,  # Right Upper Arm
    20,  # Right Upper Leg
    21,  # Torso
)
_SAPIENS_FACE_NECK_ID = 2
_SAPIENS_HAIR_ID = 3

# Commercial MIT SCHP ATR-18 class id2label indices
# 0:Background 1:Hat 2:Hair 3:Sunglasses 4:Upper-clothes 5:Skirt 6:Pants 7:Dress
# 8:Belt 9:Left-shoe 10:Right-shoe 11:Face 12:Left-leg 13:Right-leg
# 14:Left-arm 15:Right-arm 16:Bag 17:Scarf
_SCHP_ATR_APPAREL_IDS: tuple[int, ...] = (1, 4, 5, 6, 7, 8, 16, 17)
_SCHP_ATR_FOOTWEAR_IDS: tuple[int, ...] = (9, 10)
_SCHP_ATR_BODY_SKIN_IDS: tuple[int, ...] = (12, 13, 14, 15)
_SCHP_ATR_FACE_ID = 11
_SCHP_ATR_HAIR_ID = 2

# Commercial Apache-2.0 FairFace 9-bucket age classification midpoints
# id2label: 0:"0-2", 1:"3-9", 2:"10-19", 3:"20-29", 4:"30-39", 5:"40-49", 6:"50-59", 7:"60-69", 8:"more than 70"
_FAIRFACE_AGE_MIDPOINTS = np.array(
    [1.5, 6.0, 14.5, 24.5, 34.5, 44.5, 54.5, 64.5, 76.0],
    dtype=np.float32,
)

# ADE20K 150-class official id2label indices (UperNet-ConvNeXt / SegFormer-B5)
_ADE_SKY_ID = 2
# A lit sign may be labelled as a TV, screen, CRT or monitor.
_ADE_SIGNBOARD_IDS: tuple[int, ...] = (43, 89, 100, 130, 141, 143)
_ADE_BUILDING_IDS: tuple[int, ...] = (0, 1, 8, 48)  # wall, building, windowpane, skyscraper
_ADE_VEGETATION_IDS: tuple[int, ...] = (4, 9, 17)  # tree, grass, plant
_ADE_WATER_IDS: tuple[int, ...] = (21, 26, 113)  # water, sea, waterfall
_ADE_PERSON_ID = 12


@dataclass(slots=True)
class HumanParsingMaps:
    """High-resolution human parsing masks (SCHP ATR-18 / Sapiens-Seg 28) aligned to source image."""

    clothing: FloatMap
    body_skin: FloatMap
    hands_skin: FloatMap
    face_neck_skin: FloatMap
    hair: FloatMap
    footwear: FloatMap
    person: FloatMap
    model_id: str


@dataclass(slots=True)
class DetectedFaceBox:
    """One multi-scale face detection box with optional 5 facial keypoints."""

    bounds: tuple[int, int, int, int]
    score: float
    keypoints_5: NDArray[np.float32] | None
    model_id: str


@dataclass(slots=True)
class DemographicsPrediction:
    """Neural age regression & gender classification output for one face crop."""

    age_years: float
    age_group: AgeGroupLiteral
    gender_hint: GenderHintLiteral
    female_prob: float
    confidence: float
    model_id: str


@dataclass(slots=True)
class SceneParsingMaps:
    """ADE20K 150-class semantic scene masks aligned to the source image."""

    sky: FloatMap
    signboard: FloatMap
    building_structure: FloatMap
    vegetation: FloatMap
    water: FloatMap
    person: FloatMap
    model_id: str


def _input_numpy_dtype(input_meta: Any) -> np.dtype[Any]:
    type_str = str(getattr(input_meta, "type", "tensor(float)")).lower()
    if "float16" in type_str:
        return np.dtype(np.float16)
    if "uint8" in type_str:
        return np.dtype(np.uint8)
    return np.dtype(np.float32)


def _resolve_input_hw(
    input_meta: Any,
    fallback_hw: tuple[int, int],
    *,
    multiple_of: int = 32,
) -> tuple[int, int, bool]:
    """Return `(target_h, target_w, is_static)` from ONNX input shape metadata."""
    shape = getattr(input_meta, "shape", None)
    if isinstance(shape, (list, tuple)) and len(shape) >= 4:
        h_dim, w_dim = shape[2], shape[3]
        if isinstance(h_dim, int) and isinstance(w_dim, int) and h_dim >= 64 and w_dim >= 64:
            return int(h_dim), int(w_dim), True
    th = max(multiple_of, (int(fallback_hw[0]) // multiple_of) * multiple_of)
    tw = max(multiple_of, (int(fallback_hw[1]) // multiple_of) * multiple_of)
    return th, tw, False


def _softmax_logits(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    # One working grid is enough for all classes. Leave the model output
    # untouched, including when it is a read-only view of a cached tensor.
    scores = logits - np.max(logits, axis=0, keepdims=True)
    np.clip(scores, -30.0, 30.0, out=scores)
    np.exp(scores, out=scores)
    scores /= np.maximum(np.sum(scores, axis=0, keepdims=True), 1e-6)
    return scores


def _fit_grid(h: int, w: int, th: int, tw: int) -> tuple[float, int, int]:
    scale = min(tw / max(1, w), th / max(1, h))
    nw = max(1, min(tw, int(round(w * scale))))
    nh = max(1, min(th, int(round(h * scale))))
    return scale, nh, nw


def _letterbox_rgb(
    image: RGBImage,
    target_hw: tuple[int, int],
    *,
    pad_rgb: tuple[int, int, int] = (124, 116, 104),
) -> tuple[RGBImage, float, int, int]:
    """Aspect-preserving top-left letterbox resize into `(target_h, target_w)`."""
    h, w = image.shape[:2]
    th, tw = target_hw
    scale, nh, nw = _fit_grid(h, w, th, tw)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    canvas = np.empty((th, tw, 3), dtype=np.uint8)
    canvas[:, :] = np.array(pad_rgb, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, float(scale), nh, nw


def _crop_mask_padding(
    mask_small: FloatMap,
    target_hw: tuple[int, int],
    nh: int,
    nw: int,
) -> FloatMap:
    th, tw = target_hw
    mh, mw = mask_small.shape[:2]
    crop_h = max(1, min(mh, int(round(mh * (nh / max(1, th))))))
    crop_w = max(1, min(mw, int(round(mw * (nw / max(1, tw))))))
    return np.clip(mask_small[:crop_h, :crop_w], 0.0, 1.0).astype(np.float32)


def _unletterbox_mask(
    mask_small: FloatMap,
    orig_hw: tuple[int, int],
    target_hw: tuple[int, int],
    nh: int,
    nw: int,
) -> FloatMap:
    """Crop padded region on low-res mask and bilinearly resize back to original `(H, W)`."""
    orig_h, orig_w = orig_hw
    valid = _crop_mask_padding(mask_small, target_hw, nh, nw)
    if valid.shape == (orig_h, orig_w):
        return np.ascontiguousarray(valid, dtype=np.float32)
    resized = cv2.resize(valid, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(np.clip(resized, 0.0, 1.0), dtype=np.float32)


def _guided_snap(guide_gray: FloatMap, mask: FloatMap, *, radius: int, eps: float = 1e-3) -> FloatMap:
    safe_mask = mask.astype(np.float32, copy=False)
    if not np.all(np.isfinite(safe_mask)):
        safe_mask = np.nan_to_num(safe_mask, nan=0.0, posinf=1.0, neginf=0.0)
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        refined = cv2.ximgproc.guidedFilter(guide_gray, safe_mask, radius, eps)
        if not np.all(np.isfinite(refined)):
            refined = np.nan_to_num(refined, nan=0.0, posinf=1.0, neginf=0.0)
        return np.ascontiguousarray(np.clip(refined, 0.0, 1.0), dtype=np.float32)
    return np.ascontiguousarray(np.clip(safe_mask, 0.0, 1.0), dtype=np.float32)


def _imagenet_nchw_from_canvas(
    canvas_rgb: RGBImage,
    dtype: np.dtype[Any],
    *,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> NDArray[Any]:
    arr = canvas_rgb.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
    m = np.array(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    s = np.array(std, dtype=np.float32).reshape(1, 3, 1, 1)
    return np.ascontiguousarray(((arr - m) / s).astype(dtype))


def _quantize_u8(mask: FloatMap) -> NDArray[np.uint8]:
    return np.rint(np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)


def _dequantize_u8(arr: NDArray[Any]) -> FloatMap:
    return np.ascontiguousarray(arr.astype(np.float32) / 255.0, dtype=np.float32)


def _sum_channels(probs: NDArray[np.float32], indices: Sequence[int]) -> FloatMap:
    total = np.zeros(probs.shape[1:], dtype=np.float32)
    c_count = probs.shape[0]
    for idx in indices:
        if 0 <= idx < c_count:
            total += probs[idx]
    return np.clip(total, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Meta Sapiens-Seg 28-class High-Res Human / Body Skin / Hands / Apparel
# ---------------------------------------------------------------------------


_SCHP_GRID = (512, 512)
_BODY_CHANNELS = ("clothing", "body_skin", "hands_skin", "face_neck_skin", "hair", "footwear", "person")


def _finish_human_maps(
    image: RGBImage, model_id: str, planes: dict[str, FloatMap], dimensions: tuple[int, int, int, int],
) -> HumanParsingMaps:
    """Apply the same unpadding, guide and skin exclusions on a cold run and a grid cache hit."""
    h, w = orig_hw = image.shape[:2]
    th, tw, nh, nw = dimensions
    target_hw = (th, tw)
    clothing = _unletterbox_mask(planes["clothing"], orig_hw, target_hw, nh, nw)
    footwear = _unletterbox_mask(planes["footwear"], orig_hw, target_hw, nh, nw)
    hands_skin = _unletterbox_mask(planes["hands_skin"], orig_hw, target_hw, nh, nw)
    body_skin = _unletterbox_mask(planes["body_skin"], orig_hw, target_hw, nh, nw)
    face_neck_skin = _unletterbox_mask(planes["face_neck_skin"], orig_hw, target_hw, nh, nw)
    hair = _unletterbox_mask(planes["hair"], orig_hw, target_hw, nh, nw)
    person = _unletterbox_mask(planes["person"], orig_hw, target_hw, nh, nw)

    guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    radius = max(2, min(10, round(min(h, w) / 240)))
    clothing = _guided_snap(guide, clothing, radius=radius, eps=1e-3)
    body_skin = _guided_snap(guide, body_skin, radius=radius, eps=1e-3)
    hands_skin = _guided_snap(guide, hands_skin, radius=max(2, radius - 1), eps=8e-4)
    hair = _guided_snap(guide, hair, radius=radius, eps=1e-3)
    person = _guided_snap(guide, person, radius=radius + 1, eps=1.5e-3)
    body_skin = np.clip(body_skin * np.clip(1.0 - (clothing + footwear) * 0.9, 0.0, 1.0), 0.0, 1.0).astype(
        np.float32
    )

    return HumanParsingMaps(
        clothing=clothing,
        body_skin=body_skin,
        hands_skin=hands_skin,
        face_neck_skin=face_neck_skin,
        hair=hair,
        footwear=footwear,
        person=person,
        model_id=model_id,
    )


def _read_schp_maps(
    image: RGBImage, model_id: str, cached: dict[str, NDArray[Any]],
) -> HumanParsingMaps | None:
    h, w = image.shape[:2]
    th, tw = _SCHP_GRID
    large = h * w > th * tw
    shape = _SCHP_GRID if large else (h, w)
    if any(
        name not in cached or cached[name].shape != shape or cached[name].dtype != np.float32
        or not np.all(np.isfinite(cached[name])) for name in _BODY_CHANNELS
    ):
        return None
    if large:
        _, nh, nw = _fit_grid(h, w, th, tw)
        return _finish_human_maps(image, model_id, cached, (th, tw, nh, nw))
    return HumanParsingMaps(model_id=model_id, **{name: cached[name] for name in _BODY_CHANNELS})


def predict_human_parsing(
    manager: ModelManager,
    providers: tuple[str, ...],
    image: RGBImage,
    *,
    source_sha256: str | None = None,
) -> HumanParsingMaps | None:
    """Run SCHP or Sapiens human parsing with aspect-safe letterbox and caching."""
    candidates = manager.resolve_slot_candidates("human_parsing")
    if not candidates or image.size == 0:
        return None

    h, w = image.shape[:2]
    sha = source_sha256 or compute_array_sha256(image)
    primary_id = candidates[0][0].id
    snap = manager.snapshot
    exact = snap.gpu.vendor == "apple" and primary_id == "schp-atr-18-int8"
    variant = f"fp32_{h}x{w}" if exact else f"{h}x{w}"
    cached = manager.map_cache.get(sha, "human_parsing", primary_id, variant)
    if cached is not None and exact:
        hit = _read_schp_maps(image, primary_id, cached)
        if hit is not None:
            return hit
    elif cached is not None and all(k in cached for k in _BODY_CHANNELS):
        return HumanParsingMaps(model_id=primary_id, **{k: _dequantize_u8(cached[k]) for k in _BODY_CHANNELS})

    reusable: dict[str, NDArray[Any]] = {}

    def _run_human_parser(loaded: LoadedSession, _tile: int) -> HumanParsingMaps:
        spec = manager.catalog.get(loaded.model_id)
        assert spec is not None
        style = str(spec.preprocess.get("pipeline_style", "sapiens_seg_28"))
        input_meta = loaded.session.get_inputs()[0]
        dtype = _input_numpy_dtype(input_meta)
        default_hw_raw = spec.preprocess.get("input_hw", (512, 512) if style == "schp_atr_18" else (1024, 768))
        fallback_hw = (int(default_hw_raw[0]), int(default_hw_raw[1]))
        th, tw, _ = _resolve_input_hw(input_meta, fallback_hw, multiple_of=16)
        mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
        std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
        canvas, _scale, nh, nw = _letterbox_rgb(image, (th, tw))
        tensor = _imagenet_nchw_from_canvas(canvas, dtype, mean=mean, std=std)
        outputs = loaded.session.run(None, {input_meta.name: tensor})
        logits = np.asarray(outputs[0], dtype=np.float32).squeeze()
        if logits.ndim == 4:
            logits = logits[0]
        if logits.size == 0 or not np.all(np.isfinite(logits)):
            raise NonFiniteOutputError(
                f"Non-finite human_parsing logits from {loaded.model_id} ({loaded.provider})"
            )

        is_schp_atr = style == "schp_atr_18" or (logits.ndim == 3 and logits.shape[0] == 18)
        if is_schp_atr:
            if logits.ndim != 3 or logits.shape[0] < 18:
                raise ValueError(f"Expected 18-class SCHP ATR logits, got shape {logits.shape}")
            probs = _softmax_logits(logits)
            clothing_s = _sum_channels(probs, _SCHP_ATR_APPAREL_IDS)
            footwear_s = _sum_channels(probs, _SCHP_ATR_FOOTWEAR_IDS)
            hands_s = np.zeros(probs.shape[1:], dtype=np.float32)
            body_raw_s = _sum_channels(probs, _SCHP_ATR_BODY_SKIN_IDS)
            body_s = np.clip(body_raw_s * np.clip(1.0 - (clothing_s + footwear_s), 0.0, 1.0), 0.0, 1.0)
            face_neck_s = np.clip(probs[_SCHP_ATR_FACE_ID], 0.0, 1.0).astype(np.float32)
            hair_s = np.clip(probs[_SCHP_ATR_HAIR_ID], 0.0, 1.0).astype(np.float32)
            person_s = np.clip(1.0 - probs[0], 0.0, 1.0).astype(np.float32)
        else:
            if logits.ndim != 3 or logits.shape[0] < 23:
                raise ValueError(f"Expected 28-class Sapiens logits, got shape {logits.shape}")
            # Aggregate on low-res model output grid before resizing to prevent OOM on 24MP+ images.
            probs = _softmax_logits(logits)
            clothing_s = _sum_channels(probs, _SAPIENS_APPAREL_IDS)
            footwear_s = _sum_channels(probs, _SAPIENS_FOOTWEAR_IDS)
            hands_s = _sum_channels(probs, _SAPIENS_HANDS_IDS)
            body_raw_s = _sum_channels(probs, _SAPIENS_BODY_SKIN_IDS)
            body_s = np.clip(body_raw_s * np.clip(1.0 - (clothing_s + footwear_s), 0.0, 1.0), 0.0, 1.0)
            face_neck_s = np.clip(probs[_SAPIENS_FACE_NECK_ID], 0.0, 1.0).astype(np.float32)
            hair_s = np.clip(probs[_SAPIENS_HAIR_ID], 0.0, 1.0).astype(np.float32)
            person_s = np.clip(1.0 - probs[0], 0.0, 1.0).astype(np.float32)

        planes = {
            "clothing": clothing_s, "body_skin": body_s, "hands_skin": hands_s, "face_neck_skin": face_neck_s,
            "hair": hair_s, "footwear": footwear_s, "person": person_s,
        }
        dimensions = (th, tw, nh, nw)
        maps = _finish_human_maps(image, loaded.model_id, planes, dimensions)
        # A full 24 MP set would consume 641 MiB in FP32. Keep the smaller of
        # the seven final channels and the model grid (7 MiB) at original precision.
        if exact and loaded.model_id == primary_id and (th, tw) == _SCHP_GRID:
            if h * w <= th * tw:
                reusable.update({k: getattr(maps, k) for k in _BODY_CHANNELS})
            elif all(plane.shape == _SCHP_GRID for plane in planes.values()):
                reusable.update(planes)
        return maps

    res = manager.pool.run_with_oom_guard(
        candidates,
        _run_human_parser,
        providers=providers,
        initial_tile_size=snap.active_profile.tile_size,
    )
    if res is None:
        return None
    maps = res.value
    if not exact:
        reusable = {k: _quantize_u8(getattr(maps, k)) for k in _BODY_CHANNELS}
    if reusable and (not exact or res.model_id == primary_id):
        manager.map_cache.put(sha, "human_parsing", res.model_id, reusable, variant)
    return maps


# ---------------------------------------------------------------------------
# 2. Face and 5-keypoint detection
# ---------------------------------------------------------------------------


def _decode_scrfd_single_view(
    loaded: LoadedSession,
    view_rgb: RGBImage,
    *,
    target_hw: tuple[int, int],
    strides: tuple[int, ...],
    score_thresh: float,
    offset_xy: tuple[int, int] = (0, 0),
) -> tuple[list[tuple[float, float, float, float]], list[float], list[NDArray[np.float32] | None]]:
    input_meta = loaded.session.get_inputs()[0]
    dtype = _input_numpy_dtype(input_meta)
    th, tw = target_hw
    vh, vw = view_rgb.shape[:2]
    canvas, scale, _nh, _nw = _letterbox_rgb(view_rgb, (th, tw), pad_rgb=(0, 0, 0))
    arr = (canvas.astype(np.float32) - 127.5) / 128.0
    tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...].astype(dtype))
    outputs = loaded.session.run(None, {input_meta.name: tensor})

    fmc = len(strides)
    if len(outputs) < fmc * 2:
        return [], [], []
    has_kps = len(outputs) >= fmc * 3

    ox, oy = offset_xy
    boxes: list[tuple[float, float, float, float]] = []
    scores_out: list[float] = []
    kps_out: list[NDArray[np.float32] | None] = []

    for idx, stride in enumerate(strides):
        raw_scores = np.asarray(outputs[idx], dtype=np.float32).reshape(-1)
        if raw_scores.size == 0:
            continue
        if float(raw_scores.min()) < -0.05 or float(raw_scores.max()) > 1.05:
            raw_scores = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -20.0, 20.0)))

        bbox_preds = np.asarray(outputs[idx + fmc], dtype=np.float32).reshape(-1, 4) * float(stride)
        kps_preds = (
            np.asarray(outputs[idx + fmc * 2], dtype=np.float32).reshape(-1, 10) * float(stride)
            if has_kps
            else None
        )

        fh = max(1, th // stride)
        fw = max(1, tw // stride)
        grid_count = fh * fw
        if raw_scores.size < grid_count or bbox_preds.shape[0] != raw_scores.size:
            continue
        num_anchors = max(1, raw_scores.size // grid_count)
        if num_anchors * grid_count != raw_scores.size:
            continue

        keep = np.where(raw_scores >= score_thresh)[0]
        if keep.size == 0:
            continue

        yv, xv = np.mgrid[:fh, :fw]
        centers = np.stack([xv, yv], axis=-1).astype(np.float32).reshape(-1, 2) * float(stride)
        if num_anchors > 1:
            centers = np.repeat(centers, num_anchors, axis=0)

        sel_centers = centers[keep]
        sel_bbox = bbox_preds[keep]
        sel_scores = raw_scores[keep]
        sel_kps = kps_preds[keep] if kps_preds is not None and kps_preds.shape[0] == raw_scores.size else None

        inv_scale = 1.0 / max(1e-6, scale)
        x1 = np.clip((sel_centers[:, 0] - sel_bbox[:, 0]) * inv_scale, 0.0, float(vw)) + ox
        y1 = np.clip((sel_centers[:, 1] - sel_bbox[:, 1]) * inv_scale, 0.0, float(vh)) + oy
        x2 = np.clip((sel_centers[:, 0] + sel_bbox[:, 2]) * inv_scale, 0.0, float(vw)) + ox
        y2 = np.clip((sel_centers[:, 1] + sel_bbox[:, 3]) * inv_scale, 0.0, float(vh)) + oy

        for k_i in range(keep.size):
            bx1, by1, bx2, by2 = float(x1[k_i]), float(y1[k_i]), float(x2[k_i]), float(y2[k_i])
            if bx2 - bx1 < 6.0 or by2 - by1 < 6.0:
                continue
            boxes.append((bx1, by1, bx2, by2))
            scores_out.append(float(sel_scores[k_i]))
            if sel_kps is not None:
                kp = np.empty((5, 2), dtype=np.float32)
                kp[:, 0] = np.clip((sel_centers[k_i, 0] + sel_kps[k_i, 0::2]) * inv_scale, 0.0, float(vw)) + ox
                kp[:, 1] = np.clip((sel_centers[k_i, 1] + sel_kps[k_i, 1::2]) * inv_scale, 0.0, float(vh)) + oy
                kps_out.append(kp)
            else:
                kps_out.append(None)

    return boxes, scores_out, kps_out


def _decode_yunet(
    loaded: LoadedSession,
    image: RGBImage,
    *,
    max_side: int,
    score_thresh: float,
) -> tuple[list[tuple[float, float, float, float]], list[float], list[NDArray[np.float32] | None]]:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    resized_h, resized_w = max(1, round(h * scale)), max(1, round(w * scale))
    padded_h, padded_w = (resized_h + 31) // 32 * 32, (resized_w + 31) // 32 * 32
    canvas = image
    if (resized_h, resized_w) != (h, w):
        canvas = cv2.resize(canvas, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    if (resized_h, resized_w) != (padded_h, padded_w):
        canvas = cv2.copyMakeBorder(
            canvas, 0, padded_h - resized_h, 0, padded_w - resized_w, cv2.BORDER_CONSTANT,
        )
    tensor = cv2.dnn.blobFromImage(canvas, swapRB=True)
    strides = (8, 16, 32)
    names = [f"{head}_{stride}" for head in ("cls", "obj", "bbox", "kps") for stride in strides]
    input_name = loaded.session.get_inputs()[0].name
    outputs = dict(zip(names, loaded.session.run(names, {input_name: tensor}), strict=True))

    boxes: list[tuple[float, float, float, float]] = []
    scores_out: list[float] = []
    keypoints: list[NDArray[np.float32] | None] = []
    inverse_scale = np.array([w / resized_w, h / resized_h], dtype=np.float32)
    image_extent = np.array([w, h], dtype=np.float32)
    # OpenCV FaceDetectorYN uses a stride-relative center, log-size, and five landmark offsets.
    for stride in strides:
        cls = outputs[f"cls_{stride}"].reshape(-1).clip(0, 1)
        obj = outputs[f"obj_{stride}"].reshape(-1).clip(0, 1)
        scores = np.sqrt(cls * obj)
        selected = np.flatnonzero(scores >= score_thresh)
        rows, cols = np.divmod(selected, padded_w // stride)
        grid = np.column_stack((cols, rows)).astype(np.float32)
        offsets = outputs[f"bbox_{stride}"].reshape(-1, 4)[selected]
        center = (grid + offsets[:, :2]) * stride
        half_size = np.exp(offsets[:, 2:].clip(-16, 16)) * (stride / 2)
        top_left = ((center - half_size) * inverse_scale).clip(0, image_extent)
        bottom_right = ((center + half_size) * inverse_scale).clip(0, image_extent)
        landmarks = outputs[f"kps_{stride}"].reshape(-1, 5, 2)[selected]
        landmarks = ((grid[:, None, :] + landmarks) * stride * inverse_scale).clip(0, image_extent)

        valid = np.flatnonzero(np.all(bottom_right - top_left >= 6, axis=1))
        for idx in valid:
            x0, y0 = top_left[idx]
            x1, y1 = bottom_right[idx]
            boxes.append((float(x0), float(y0), float(x1), float(y1)))
            scores_out.append(float(scores[selected[idx]]))
            keypoints.append(landmarks[idx] if np.all(np.isfinite(landmarks[idx])) else None)
    return boxes, scores_out, keypoints


def detect_faces(
    manager: ModelManager,
    providers: tuple[str, ...],
    image: RGBImage,
    *,
    source_sha256: str | None = None,
    score_thresh: float | None = None,
    nms_thresh: float = 0.40,
) -> list[DetectedFaceBox] | None:
    """Detect face candidates for MediaPipe landmark recovery."""
    candidates = manager.resolve_slot_candidates("face_detector")
    if not candidates or image.size == 0:
        return None

    h, w = image.shape[:2]
    sha = source_sha256 or compute_array_sha256(image)
    primary_id = candidates[0][0].id
    preference = manager.config.model_preference
    variant = f"recover_{h}x{w}_{preference}_s{score_thresh}_n{nms_thresh}"
    cached = manager.map_cache.get(sha, "face_detector", primary_id, variant)
    if cached is not None and "boxes" in cached and "scores" in cached:
        c_boxes = cached["boxes"]
        c_scores = cached["scores"]
        c_kps = cached.get("kps")
        results: list[DetectedFaceBox] = []
        for idx in range(len(c_scores)):
            b = c_boxes[idx]
            kp = c_kps[idx].astype(np.float32) if c_kps is not None and idx < len(c_kps) and np.all(np.isfinite(c_kps[idx])) else None
            results.append(
                DetectedFaceBox(
                    bounds=(int(b[0]), int(b[1]), int(b[2]), int(b[3])),
                    score=float(c_scores[idx]),
                    keypoints_5=kp,
                    model_id=primary_id,
                )
            )
        return results

    yunet = next((spec for spec, _ in candidates if spec.preprocess.get("pipeline_style") == "yunet"), None)
    initial_size = manager.snapshot.active_profile.tile_size
    efficiency_size = initial_size
    if yunet is not None:
        efficiency_size = int(yunet.preprocess.get("efficiency_input_size", yunet.input_size))
        initial_size = efficiency_size if preference == "efficiency" else yunet.input_size

    def _run_detector(loaded: LoadedSession, size: int) -> list[DetectedFaceBox]:
        spec = manager.catalog.get(loaded.model_id)
        assert spec is not None
        threshold = (
            score_thresh if score_thresh is not None else float(spec.preprocess.get("score_threshold", 0.38))
        )
        if spec.preprocess.get("pipeline_style") == "yunet":
            boxes, scores, keypoints = _decode_yunet(loaded, image, max_side=size, score_thresh=threshold)
            detections = _suppress_overlaps(loaded.model_id, boxes, scores, keypoints, threshold)
            if efficiency_size < min(size, max(h, w)):
                boxes, scores, keypoints = _decode_yunet(
                    loaded, image, max_side=efficiency_size, score_thresh=threshold,
                )
                # Keep the second crop available when landmark recovery fails at the first scale.
                detections.extend(_suppress_overlaps(loaded.model_id, boxes, scores, keypoints, threshold))
            return detections
        boxes, scores, keypoints = _run_scrfd(loaded, spec, threshold)
        return _suppress_overlaps(loaded.model_id, boxes, scores, keypoints, threshold)

    def _run_scrfd(
        loaded: LoadedSession,
        spec: ModelSpec,
        threshold: float,
    ) -> tuple[list[tuple[float, float, float, float]], list[float], list[NDArray[np.float32] | None]]:
        input_meta = loaded.session.get_inputs()[0]
        th, tw, is_static = _resolve_input_hw(
            input_meta,
            (spec.input_size, spec.input_size),
            multiple_of=32,
        )
        strides_raw = spec.preprocess.get("strides", (8, 16, 32))
        strides = tuple(int(s) for s in strides_raw)

        all_boxes, all_scores, all_kps = _decode_scrfd_single_view(
            loaded,
            image,
            target_hw=(th, tw),
            strides=strides,
            score_thresh=threshold,
        )

        # For fixed 640px flagship detectors (e.g. SCRFD-34G) on large group shots, run 2x2 tiles.
        if (
            is_static
            and max(th, tw) <= 640
            and bool(spec.preprocess.get("multi_tile_large_image", False))
            and max(h, w) >= 1600
        ):
            tile_h = max(320, int(round(h * 0.62)))
            tile_w = max(320, int(round(w * 0.62)))
            for top in (0, max(0, h - tile_h)):
                for left in (0, max(0, w - tile_w)):
                    sub = image[top : top + tile_h, left : left + tile_w]
                    tb, ts, tk = _decode_scrfd_single_view(
                        loaded,
                        sub,
                        target_hw=(th, tw),
                        strides=strides,
                        score_thresh=threshold,
                        offset_xy=(left, top),
                    )
                    all_boxes.extend(tb)
                    all_scores.extend(ts)
                    all_kps.extend(tk)

        return all_boxes, all_scores, all_kps

    def _suppress_overlaps(
        model_id: str,
        boxes: list[tuple[float, float, float, float]],
        scores: list[float],
        keypoints: list[NDArray[np.float32] | None],
        threshold: float,
    ) -> list[DetectedFaceBox]:
        if not boxes:
            return []

        xywh = [
            [int(round(b[0])), int(round(b[1])), max(1, int(round(b[2] - b[0]))), max(1, int(round(b[3] - b[1])))]
            for b in boxes
        ]
        kept = cv2.dnn.NMSBoxes(xywh, scores, threshold, nms_thresh)
        if len(kept) == 0:
            return []

        kept_indices = [int(i) for i in np.asarray(kept).reshape(-1)]
        kept_indices.sort(key=lambda idx: scores[idx], reverse=True)
        out: list[DetectedFaceBox] = []
        for idx in kept_indices:
            bx1, by1, bx2, by2 = boxes[idx]
            x0 = max(0, min(w - 1, int(round(bx1))))
            y0 = max(0, min(h - 1, int(round(by1))))
            x1 = max(x0 + 1, min(w, int(round(bx2))))
            y1 = max(y0 + 1, min(h, int(round(by2))))
            out.append(
                DetectedFaceBox(
                    bounds=(x0, y0, x1, y1),
                    score=float(scores[idx]),
                    keypoints_5=keypoints[idx],
                    model_id=model_id,
                )
            )
        return out

    res = manager.pool.run_with_oom_guard(
        candidates,
        _run_detector,
        providers=providers,
        initial_tile_size=initial_size,
    )
    if res is None:
        return None
    detected = res.value
    if res.tile_size < initial_size:
        return detected
    boxes_arr = (
        np.array([item.bounds for item in detected], dtype=np.int32)
        if detected
        else np.zeros((0, 4), dtype=np.int32)
    )
    scores_arr = (
        np.array([item.score for item in detected], dtype=np.float32)
        if detected
        else np.zeros((0,), dtype=np.float32)
    )
    kps_arr = (
        np.stack(
            [
                item.keypoints_5 if item.keypoints_5 is not None else np.full((5, 2), np.nan, dtype=np.float32)
                for item in detected
            ],
            axis=0,
        )
        if detected
        else np.zeros((0, 5, 2), dtype=np.float32)
    )
    manager.map_cache.put(
        sha,
        "face_detector",
        res.model_id,
        {"boxes": boxes_arr, "scores": scores_arr, "kps": kps_arr},
        variant,
    )
    return detected


# ---------------------------------------------------------------------------
# 3. ViT-Base Dual-Head Age Regression + Gender Classification
# ---------------------------------------------------------------------------


def _softmax_1d(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    shifted = arr - float(np.max(arr))
    exp = np.exp(np.clip(shifted, -30.0, 30.0))
    return (exp / max(float(np.sum(exp)), 1e-6)).astype(np.float32)


def _decode_demographics_logits(
    raw_logits: NDArray[np.float32],
    *,
    model_id: str,
) -> DemographicsPrediction:
    flat = np.asarray(raw_logits, dtype=np.float32).reshape(-1)
    if flat.size < 2:
        raise ValueError(f"Expected >= 2 demographics outputs (age, female_prob), got shape {raw_logits.shape}")
    age_years = float(np.clip(flat[0], 0.0, 100.0))
    raw_gender = float(flat[1])
    if raw_gender < -0.05 or raw_gender > 1.05:
        female_prob = float(1.0 / (1.0 + np.exp(-np.clip(raw_gender, -20.0, 20.0))))
    else:
        female_prob = float(np.clip(raw_gender, 0.0, 1.0))

    if age_years < 13.5:
        age_group: AgeGroupLiteral = "child"
    elif age_years >= 58.0:
        age_group = "senior"
    else:
        age_group = "adult"

    if female_prob >= 0.55:
        gender_hint: GenderHintLiteral = "female"
    elif female_prob <= 0.45:
        gender_hint = "male"
    else:
        gender_hint = "neutral"

    confidence = float(np.clip(flat[2], 0.0, 1.0)) if flat.size >= 3 else float(max(female_prob, 1.0 - female_prob))
    return DemographicsPrediction(
        age_years=age_years,
        age_group=age_group,
        gender_hint=gender_hint,
        female_prob=female_prob,
        confidence=confidence,
        model_id=model_id,
    )


def _decode_fairface_demographics(
    age_logits: NDArray[np.float32],
    *,
    gender_logits: NDArray[np.float32] | None,
    model_id: str,
) -> DemographicsPrediction:
    """Decode FairFace 9-bucket age logits + optional 2-class gender logits (0=Female, 1=Male)."""
    age_flat = np.asarray(age_logits, dtype=np.float32).reshape(-1)
    if age_flat.size < 9:
        raise ValueError(f"Expected 9-bucket FairFace age logits, got shape {age_logits.shape}")
    age_probs = _softmax_1d(age_flat[:9])
    age_years = float(np.clip(np.dot(age_probs, _FAIRFACE_AGE_MIDPOINTS), 0.5, 95.0))
    child_prob = float(age_probs[0] + age_probs[1])
    senior_prob = float(age_probs[7] + age_probs[8])

    if age_years < 13.5 or child_prob >= 0.50:
        age_group: AgeGroupLiteral = "child"
    elif age_years >= 58.0 or senior_prob >= 0.55:
        age_group = "senior"
    else:
        age_group = "adult"

    age_conf = float(np.max(age_probs))
    if gender_logits is not None:
        g_flat = np.asarray(gender_logits, dtype=np.float32).reshape(-1)
        if g_flat.size >= 2:
            # Verified against onnx-community/fairface_gender_image_detection-ONNX config.json:
            # id2label = {"0": "Female", "1": "Male"}
            g_probs = _softmax_1d(g_flat[:2])
            female_prob = float(g_probs[0])
            gender_conf = float(max(g_probs[0], g_probs[1]))
            confidence = float(0.5 * age_conf + 0.5 * gender_conf)
        else:
            female_prob = 0.5
            confidence = age_conf
    else:
        female_prob = 0.5
        confidence = age_conf

    if female_prob >= 0.55:
        gender_hint: GenderHintLiteral = "female"
    elif female_prob <= 0.45:
        gender_hint = "male"
    else:
        gender_hint = "neutral"

    return DemographicsPrediction(
        age_years=age_years,
        age_group=age_group,
        gender_hint=gender_hint,
        female_prob=female_prob,
        confidence=confidence,
        model_id=model_id,
    )


def predict_face_demographics(
    manager: ModelManager,
    providers: tuple[str, ...],
    face_crop_rgb: RGBImage,
    *,
    crop_sha256: str | None = None,
) -> DemographicsPrediction | None:
    """Predict real age (years) and gender probability from one RGB face crop via ViT ONNX."""
    candidates = manager.resolve_slot_candidates("demographics")
    if not candidates or face_crop_rgb.size == 0:
        return None

    sha = crop_sha256 or compute_array_sha256(face_crop_rgb)
    primary_id = candidates[0][0].id
    cached = manager.map_cache.get(sha, "demographics", primary_id, "v1")
    if cached is not None and "pred" in cached and cached["pred"].size >= 2 and np.all(np.isfinite(cached["pred"])):
        return _decode_demographics_logits(cached["pred"].astype(np.float32), model_id=primary_id)

    snap = manager.snapshot

    def _run_vit(loaded: LoadedSession, _tile: int) -> DemographicsPrediction:
        spec = manager.catalog.get(loaded.model_id)
        assert spec is not None
        style = str(spec.preprocess.get("pipeline_style", "vit_age_gender"))
        input_meta = loaded.session.get_inputs()[0]
        dtype = _input_numpy_dtype(input_meta)
        th, tw, _ = _resolve_input_hw(input_meta, (spec.input_size, spec.input_size), multiple_of=16)
        mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
        std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
        interp = cv2.INTER_AREA if max(face_crop_rgb.shape[:2]) > max(th, tw) else cv2.INTER_CUBIC
        resized = cv2.resize(face_crop_rgb, (tw, th), interpolation=interp)
        tensor = _imagenet_nchw_from_canvas(resized, dtype, mean=mean, std=std)
        outputs = loaded.session.run(None, {input_meta.name: tensor})
        raw_out = np.asarray(outputs[0], dtype=np.float32)
        if raw_out.size == 0 or not np.all(np.isfinite(raw_out)):
            raise NonFiniteOutputError(
                f"Non-finite demographics output from {loaded.model_id} ({loaded.provider})"
            )

        if style == "fairface_age_9" or raw_out.reshape(-1).size == 9:
            gender_out: NDArray[np.float32] | None = None
            gender_path = manager.resolve_auxiliary_by_role(spec, "gender_classifier")
            if gender_path is not None:
                try:
                    gender_sess = manager.pool.acquire_auxiliary(
                        f"{spec.id}:gender_classifier",
                        gender_path,
                        providers=(loaded.provider, "CPUExecutionProvider"),
                    )
                    g_meta = gender_sess.get_inputs()[0]
                    g_dtype = _input_numpy_dtype(g_meta)
                    g_tensor = tensor if g_dtype == dtype else np.ascontiguousarray(tensor.astype(g_dtype))
                    g_outputs = gender_sess.run(None, {g_meta.name: g_tensor})
                    cand_gender = np.asarray(g_outputs[0], dtype=np.float32)
                    if cand_gender.size > 0 and np.all(np.isfinite(cand_gender)):
                        gender_out = cand_gender
                except Exception:
                    if loaded.provider == "MLXExecutionProvider":
                        # Retry the complete two-model prediction on CPU.
                        raise
                    gender_out = None
            return _decode_fairface_demographics(
                raw_out,
                gender_logits=gender_out,
                model_id=loaded.model_id,
            )

        return _decode_demographics_logits(raw_out, model_id=loaded.model_id)

    res = manager.pool.run_with_oom_guard(
        candidates,
        _run_vit,
        providers=providers,
        initial_tile_size=snap.active_profile.tile_size,
    )
    if res is None:
        return None
    pred = res.value
    manager.map_cache.put(
        sha,
        "demographics",
        res.model_id,
        {"pred": np.array([pred.age_years, pred.female_prob, pred.confidence], dtype=np.float32)},
        "v1",
    )
    return pred


# ---------------------------------------------------------------------------
# 4. SegFormer-B5 ADE20K 150-Class Panoramic Scene Parsing
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SceneBackground:
    """Only the display mask and, when requested, the sky at editing resolution."""

    signboard: FloatMap
    sky: FloatMap | None


@dataclass(slots=True)
class _SceneGrid:
    channels: dict[str, FloatMap]
    model_id: str
    source: str


def _scene_scores(
    manager: ModelManager,
    providers: tuple[str, ...],
    image: RGBImage,
    source_sha256: str | None,
) -> _SceneGrid | None:
    """Cache the unpadded model grid. Never quantize full resolution mattes
    between previews or allocate unused channels at camera resolution.
    """
    candidates = manager.resolve_slot_candidates("scene_parsing")
    if not candidates or image.size == 0:
        return None

    h, w = image.shape[:2]
    sha = source_sha256 or compute_array_sha256(image)
    primary_id = candidates[0][0].id
    variant = f"ade-grid-v3-{h}x{w}"
    cached = manager.map_cache.get(sha, "scene_parsing", primary_id, variant)
    required = ("sky", "signboard", "building_structure", "vegetation", "water", "person")
    if cached is not None and "sky" in cached:
        shape = cached["sky"].shape
        if len(shape) == 2 and min(shape) > 0 and all(
            k in cached and cached[k].dtype == np.float32 and cached[k].shape == shape
            and np.isfinite(cached[k]).all() for k in required
        ):
            return _SceneGrid(cached, primary_id, sha)

    snap = manager.snapshot

    def _run_ade20k(loaded: LoadedSession, _tile: int) -> dict[str, FloatMap]:
        spec = manager.catalog.get(loaded.model_id)
        assert spec is not None
        input_meta = loaded.session.get_inputs()[0]
        dtype = _input_numpy_dtype(input_meta)
        th, tw, _ = _resolve_input_hw(input_meta, (spec.input_size, spec.input_size), multiple_of=32)
        mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
        std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
        canvas, _scale, nh, nw = _letterbox_rgb(image, (th, tw))
        tensor = _imagenet_nchw_from_canvas(canvas, dtype, mean=mean, std=std)
        outputs = loaded.session.run(None, {input_meta.name: tensor})
        logits = np.asarray(outputs[0], dtype=np.float32).squeeze()
        if logits.ndim == 4:
            logits = logits[0]
        if logits.size == 0 or not np.all(np.isfinite(logits)):
            raise NonFiniteOutputError(
                f"Non-finite scene_parsing logits from {loaded.model_id} ({loaded.provider})"
            )
        if logits.ndim != 3 or logits.shape[0] < 50:
            raise ValueError(f"Expected 150-class ADE20K logits, got shape {logits.shape}")

        # Aggregate the 150 classes before resizing, on the model output grid.
        probs = _softmax_logits(logits)
        sky_raw_s = np.clip(probs[_ADE_SKY_ID], 0.0, 1.0).astype(np.float32)
        sign_s = _sum_channels(probs, _ADE_SIGNBOARD_IDS)
        bldg_s = _sum_channels(probs, _ADE_BUILDING_IDS)
        veg_s = _sum_channels(probs, _ADE_VEGETATION_IDS)
        water_s = _sum_channels(probs, _ADE_WATER_IDS)
        person_s = np.clip(probs[_ADE_PERSON_ID], 0.0, 1.0).astype(np.float32)

        # Strictly suppress signboards, walls, buildings, and people from sky probabilities.
        clean_sky_s = (
            sky_raw_s
            * np.clip(1.0 - (sign_s + bldg_s) * 1.4, 0.0, 1.0)
            * np.clip(1.0 - person_s * 1.3, 0.0, 1.0)
        ).astype(np.float32)

        scores = (clean_sky_s, sign_s, bldg_s, veg_s, water_s, person_s)
        return {
            key: _crop_mask_padding(channel, (th, tw), nh, nw)
            for key, channel in zip(required, scores, strict=True)
        }

    res = manager.pool.run_with_oom_guard(
        candidates,
        _run_ade20k,
        providers=providers,
        initial_tile_size=snap.active_profile.tile_size,
    )
    if res is None:
        return None
    manager.map_cache.put(sha, "scene_parsing", res.model_id, res.value, variant)
    return _SceneGrid(res.value, res.model_id, sha)


def _expand_scene_channel(grid: FloatMap, hw: tuple[int, int]) -> FloatMap:
    h, w = hw
    if grid.shape == hw:
        return grid.copy()
    channel = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(channel, 0.0, 1.0, out=channel)


def _scene_background(
    grid: _SceneGrid, image: RGBImage, cache: AssetMapCache, *, include_sky: bool,
) -> SceneBackground:
    hw = image.shape[:2]
    radius = max(2, min(12, round(min(hw) / 200)))
    # Keep recent editing-size results in the shared LRU. Only compact
    # model scores go to disk. A native export must not evict the LRU.
    # Two refined masks must never displace the scores used to derive them.
    channel_bytes = hw[0] * hw[1] * np.dtype(np.float32).itemsize
    reuse = (
        cache.max_memory_items >= 3
        and channel_bytes <= min(32 * 1024 * 1024, cache.max_memory_bytes // 8)
        and sum(value.nbytes for value in grid.channels.values()) + 2 * channel_bytes <= cache.max_memory_bytes
    )
    guide = None

    def refine(name: str, r: int, eps: float, sign: FloatMap | None = None) -> FloatMap:
        nonlocal guide
        variant = f"ade-{name}-v3-{hw[0]}x{hw[1]}"
        if reuse:
            hit = cache.get(grid.source, "scene_parsing", grid.model_id, variant, memory_only=True)
            if hit is not None and name in hit and hit[name].shape == hw and hit[name].dtype == np.float32:
                return hit[name]
        if guide is None:
            guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
            guide /= 255.0
        mask = _guided_snap(guide, _expand_scene_channel(grid.channels[name], hw), radius=r, eps=eps)
        if sign is not None:
            # Edge refinement can move sky back over a white sign.
            for top in range(0, hw[0], 192):
                band = slice(top, top + 192)
                mask[band] *= np.clip(1.0 - sign[band] * 1.5, 0.0, 1.0)
        if reuse:
            cache.put(
                grid.source, "scene_parsing", grid.model_id,
                {name: mask.copy()}, variant, memory_only=True,
            )
        return mask

    sign = refine("signboard", max(2, radius - 1), 8e-4)
    sky = refine("sky", radius, 1e-3, sign) if include_sky else None
    return SceneBackground(signboard=sign, sky=sky)


def predict_scene_background(
    manager: ModelManager,
    providers: tuple[str, ...],
    image: RGBImage,
    *,
    include_sky: bool,
    source_sha256: str | None = None,
) -> SceneBackground | None:
    result = _scene_scores(manager, providers, image, source_sha256)
    if result is None:
        return None
    return _scene_background(result, image, manager.map_cache, include_sky=include_sky)


def predict_scene_parsing(
    manager: ModelManager,
    providers: tuple[str, ...],
    image: RGBImage,
    *,
    source_sha256: str | None = None,
) -> SceneParsingMaps | None:
    """Return all six ADE20K channels to callers that need the complete scene."""
    result = _scene_scores(manager, providers, image, source_sha256)
    if result is None:
        return None
    scores, model_id = result.channels, result.model_id
    hw = image.shape[:2]
    background = _scene_background(result, image, manager.map_cache, include_sky=True)
    assert background.sky is not None
    return SceneParsingMaps(
        sky=background.sky,
        signboard=background.signboard,
        building_structure=_expand_scene_channel(scores["building_structure"], hw),
        vegetation=_expand_scene_channel(scores["vegetation"], hw),
        water=_expand_scene_channel(scores["water"], hw),
        person=_expand_scene_channel(scores["person"], hw),
        model_id=model_id,
    )
