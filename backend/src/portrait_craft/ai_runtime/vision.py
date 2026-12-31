"""v4.1 Heavy AI vision suite: BiRefNet matting, 19-class FaceParsing, Depth V2, and LaMa inpainting."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.cloud_slot_bridge import CloudSlotBridge

from portrait_craft.ai_runtime.cache import (
    compute_array_sha256,
    pack_preview_crop,
    preview_maps,
    unpack_preview_crop,
)
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.heavy_perception import (
    DemographicsPrediction,
    DetectedFaceBox,
    HumanParsingMaps,
    SceneBackground,
    SceneParsingMaps,
    _dequantize_u8,
    _quantize_u8,
    _softmax_logits,
    detect_faces,
    predict_face_demographics,
    predict_human_parsing,
    predict_scene_background,
    predict_scene_parsing,
)
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.manifest import ModelSpec
from portrait_craft.ai_runtime.matte_source import (
    MODEL_SIDES,
    MatteSource,
    can_share,
    grid_key,
    valid_grid,
)
from portrait_craft.ai_runtime.mlx_provider import MLX, apple_providers, denoiser_precision
from portrait_craft.ai_runtime.pool import LoadedSession, NonFiniteOutputError
from portrait_craft.ai_runtime.tiled import (
    nafnet_noise_mix,
    preserve_scunet_texture,
    preserve_sidd_texture,
    run_nafnet_tile,
    run_tiled_rgb_inference,
    select_adaptive_tile_size,
)
from portrait_craft.retouch.face import AnalyzedFace, Mask, RGBImage
from portrait_craft.retouch.tonal_math import smoothstep

FloatMap = NDArray[np.float32]

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

# Canonical class ID mappings for 19-class CelebAMask-HQ schemas
_SEGFORMER_IDS: dict[str, int] = {
    "background": 0,
    "skin": 1,
    "nose": 2,
    "eye_g": 3,
    "l_eye": 4,
    "r_eye": 5,
    "l_brow": 6,
    "r_brow": 7,
    "l_ear": 8,
    "r_ear": 9,
    "mouth": 10,
    "u_lip": 11,
    "l_lip": 12,
    "hair": 13,
    "hat": 14,
    "ear_r": 15,
    "neck_l": 16,
    "neck": 17,
    "cloth": 18,
}

_BISENET_IDS: dict[str, int] = {
    "background": 0,
    "skin": 1,
    "l_brow": 2,
    "r_brow": 3,
    "l_eye": 4,
    "r_eye": 5,
    "eye_g": 6,
    "l_ear": 7,
    "r_ear": 8,
    "ear_r": 9,
    "nose": 10,
    "mouth": 11,
    "u_lip": 12,
    "l_lip": 13,
    "neck": 14,
    "neck_l": 15,
    "cloth": 16,
    "hair": 17,
    "hat": 18,
}

_CANONICAL_CLASS_ORDER: tuple[str, ...] = (
    "background",
    "skin",
    "nose",
    "eye_g",
    "l_eye",
    "r_eye",
    "l_brow",
    "r_brow",
    "l_ear",
    "r_ear",
    "mouth",
    "u_lip",
    "l_lip",
    "hair",
    "hat",
    "ear_r",
    "neck_l",
    "neck",
    "cloth",
)


@dataclass(slots=True)
class FaceParsingMaps:
    """Full-image or crop-aligned 19-class facial semantic probabilities."""

    classes_19: NDArray[np.uint8]
    skin: FloatMap
    eyeglass_region: FloatMap
    eyeglass_frame: FloatMap
    hair: FloatMap
    makeup_protect: FloatMap
    lips_and_brows: FloatMap
    earrings: FloatMap
    neck: FloatMap
    neck_jewelry: FloatMap
    clothing: FloatMap
    hat: FloatMap
    model_id: str
    eyes: FloatMap | None = None
    ears: FloatMap | None = None
    lips: FloatMap | None = None
    eyebrows: FloatMap | None = None


@dataclass(slots=True)
class InteractiveMaskResult:
    """Interactive segmentation result from point/box prompts (SAM 2.1 Apache-2.0)."""

    mask: FloatMap
    binary_mask: Mask
    iou_score: float
    model_id: str


@dataclass(slots=True)
class CullingEmbeddingResult:
    """L2-normalized visual semantic embedding for smart culling / clustering (SigLIP 2 Apache-2.0)."""

    embedding: NDArray[np.float32]
    model_id: str


def _input_numpy_dtype(input_meta: Any) -> np.dtype[Any]:
    type_str = str(getattr(input_meta, "type", "tensor(float)")).lower()
    if "float16" in type_str:
        return np.dtype(np.float16)
    if "uint8" in type_str:
        return np.dtype(np.uint8)
    return np.dtype(np.float32)


def _resolve_hw(input_meta: Any, default_size: int, *, multiple_of: int = 32) -> tuple[int, int]:
    shape = getattr(input_meta, "shape", None)
    if isinstance(shape, (list, tuple)) and len(shape) >= 4:
        h_dim, w_dim = shape[2], shape[3]
        if isinstance(h_dim, int) and isinstance(w_dim, int) and h_dim >= 128 and w_dim >= 128:
            return h_dim, w_dim
    aligned = max(multiple_of, (default_size // multiple_of) * multiple_of)
    return aligned, aligned


def _prepare_imagenet_nchw(
    image: RGBImage,
    target_hw: tuple[int, int],
    dtype: np.dtype[Any],
    *,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> NDArray[Any]:
    th, tw = target_hw
    interp = cv2.INTER_AREA if (image.shape[0] > th or image.shape[1] > tw) else cv2.INTER_CUBIC
    resized = cv2.resize(image, (tw, th), interpolation=interp)
    arr = resized.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
    m = np.array(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    s = np.array(std, dtype=np.float32).reshape(1, 3, 1, 1)
    norm = (arr - m) / s
    return np.ascontiguousarray(norm.astype(dtype))


def _ensure_finite_output(arr: NDArray[Any], *, label: str, model_id: str, provider: str) -> None:
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise NonFiniteOutputError(f"Non-finite {label} output from {model_id} ({provider})")


def _face_planes(
    probabilities: FloatMap, mapping: dict[str, int], size: tuple[int, int], classes: NDArray[np.uint8],
) -> Iterator[FloatMap]:
    """Yield foreground channels in canonical order and retain the first maximum on ties."""
    w, h = size
    if w * h < 1024 * 1024 or not is_apple_silicon():
        planes = np.empty((19, h, w), dtype=np.float32)
        for i, name in enumerate(_CANONICAL_CLASS_ORDER):
            planes[i] = cv2.resize(probabilities[mapping[name]], size, interpolation=cv2.INTER_LINEAR)
        classes[:] = np.argmax(planes, axis=0)
        yield from planes[1:]
        return

    # A full (19,H,W) array plus argmax's transposed copy can exceed a GiB for
    # one face. Retain the running maximum only. Interpolate before comparing.
    best = cv2.resize(probabilities[mapping["background"]], size, interpolation=cv2.INTER_LINEAR)
    classes.fill(0)
    higher = np.empty((h, w), dtype=bool)
    for index, name in enumerate(_CANONICAL_CLASS_ORDER[1:], 1):
        plane = cv2.resize(probabilities[mapping[name]], size, interpolation=cv2.INTER_LINEAR)
        np.greater(plane, best, out=higher)
        np.copyto(classes, np.uint8(index), where=higher)
        np.maximum(plane, best, out=best)
        yield plane


def _build_face_parsing_maps(
    crop_rgb: RGBImage,
    raw_logits: NDArray[np.float32],
    *,
    scheme: str,
    model_id: str,
) -> FaceParsingMaps:
    """Decode raw (19, h, w) logits into canonical semantic protection masks."""
    h, w = crop_rgb.shape[:2]
    logits = np.asarray(raw_logits, dtype=np.float32).squeeze()
    if logits.ndim == 4:
        logits = logits[0]
    if logits.ndim != 3 or logits.shape[0] != 19:
        raise ValueError(f"Expected 19-class face-parsing logits, got shape {logits.shape}")
    if not np.all(np.isfinite(logits)):
        raise NonFiniteOutputError(f"Non-finite face_parsing logits from {model_id}")

    probs_small = _softmax_logits(logits)
    src_map = _BISENET_IDS if scheme == "celeba_bisenet" else _SEGFORMER_IDS

    classes_19 = np.empty((h, w), dtype=np.uint8)
    planes = _face_planes(probs_small, src_map, (w, h), classes_19)
    skin = np.clip(next(planes) + next(planes) * 0.96, 0.0, 1.0)
    eye_g = np.clip(next(planes), 0.0, 1.0)
    eyes = np.clip(next(planes) + next(planes), 0.0, 1.0)
    brows = np.clip(next(planes) + next(planes), 0.0, 1.0)
    ears = np.clip(next(planes) + next(planes), 0.0, 1.0)
    mouth, upper_lip, lower_lip = next(planes), next(planes), next(planes)
    mouth_lips = np.clip(mouth + upper_lip + lower_lip, 0.0, 1.0)
    lips_only = np.clip(upper_lip + lower_lip, 0.0, 1.0)
    del upper_lip, lower_lip
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter") and float(lips_only.max()) > 0.15:
        # Snap 512px upsampled lip probability tightly onto true physical vermilion edges so
        # soft lip blur never leaks outward onto perioral skin and creates a dark ring around lips.
        rg_guide = np.clip(
            (crop_rgb[:, :, 0].astype(np.float32) - crop_rgb[:, :, 1].astype(np.float32) * 0.72 + 80.0) / 260.0,
            0.0,
            1.0,
        ).astype(np.float32)
        lip_r = max(2, min(8, round(min(h, w) / 96)))
        lips_only = np.clip(
            cv2.ximgproc.guidedFilter(rg_guide, lips_only, lip_r, 8e-4),
            0.0,
            1.0,
        ).astype(np.float32)
        mouth_lips = np.clip(np.maximum(lips_only, mouth), 0.0, 1.0)
    del mouth
    hair, hat, earrings, neck_jewelry, neck, clothing = (np.clip(p, 0.0, 1.0) for p in planes)

    # Separate ONLY slender opaque eyeglass rims / nose-pads from transparent lens skin.
    # Broad shadows inside lenses (backlit cheek, orbital socket) must NEVER be classified as
    # frames — use morphological black-hat + fat-blob stripping instead of global brightness cuts.
    region_mask = eye_g > 0.28
    eyeglass_frame = np.zeros((h, w), dtype=np.float32)
    if np.any(region_mask):
        lab_u8 = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB)
        l_ch = lab_u8[:, :, 0].astype(np.float32)
        a_rel = lab_u8[:, :, 1].astype(np.float32) - 128.0
        b_rel = lab_u8[:, :, 2].astype(np.float32) - 128.0
        chroma = np.hypot(a_rel, b_rel)

        skin_ref_mask = (skin > 0.55) & (eye_g < 0.15)
        if int(np.count_nonzero(skin_ref_mask)) < 32:
            skin_ref_mask = skin > 0.45
        if np.any(skin_ref_mask):
            ref_l = float(np.median(l_ch[skin_ref_mask]))
            ref_a = float(np.median(a_rel[skin_ref_mask]))
            ref_b = float(np.median(b_rel[skin_ref_mask]))
            ref_c = float(np.median(chroma[skin_ref_mask]))
        else:
            ref_l = float(np.median(l_ch))
            ref_a = float(np.median(a_rel))
            ref_b = float(np.median(b_rel))
            ref_c = float(np.median(chroma))
        color_dist_skin = np.hypot(a_rel - ref_a, b_rel - ref_b)

        min_dim = min(h, w)
        # Maximum physical rim half-thickness (~1.6% of crop minor axis); thicker dark regions
        # inside lenses are broad facial shadows rather than slender frames.
        max_rim_r = max(2, min(14, round(min_dim * 0.016)))
        close_r = max(4, min(28, round(max_rim_r * 2.1)))
        if min_dim >= 256:
            half_l = cv2.resize(lab_u8[:, :, 0], (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            half_r = max(2, round(close_r * 0.5))
            close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (half_r * 2 + 1, half_r * 2 + 1))
            env_small = cv2.morphologyEx(half_l, cv2.MORPH_CLOSE, close_k)
            local_l_env = cv2.resize(env_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        else:
            close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1))
            local_l_env = cv2.morphologyEx(lab_u8[:, :, 0], cv2.MORPH_CLOSE, close_k).astype(np.float32)

        blackhat = np.maximum(0.0, local_l_env - l_ch)
        eg_zone = eye_g > 0.20

        # Protect eyeball + tight upper/lower lash crease from being misclassified as eyeglass rim.
        eye_pad_r = max(2, min(14, round(min_dim * 0.014)))
        eye_pad_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eye_pad_r * 2 + 1, eye_pad_r * 2 + 1))
        eye_core_excl = cv2.dilate((eyes > 0.30).astype(np.uint8) * 255, eye_pad_k) > 0

        # Physical eyeglass rims, bridges, and nose pads live strictly along the perimeter ring
        # of `eye_g`; deep inside the lens interior, dark areas are shaded cheek/orbital skin,
        # never an opaque frame.
        eg_bin = (eye_g > 0.35).astype(np.uint8) * 255
        band_r = max(2, min(14, round(min_dim * 0.018)))
        band_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_r * 2 + 1, band_r * 2 + 1))
        outer_band = (cv2.dilate(eg_bin, band_k) > 0) & (cv2.erode(eg_bin, band_k) == 0)

        ring_in_r = max(3, min(20, round(max_rim_r * 1.45)))
        ring_in_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_in_r * 2 + 1, ring_in_r * 2 + 1))
        rim_ring = (cv2.dilate(eg_bin, band_k) > 0) & (cv2.erode(eg_bin, ring_in_k) == 0)

        gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        edge = np.hypot(gx, gy)

        # 1) Slender dark rims & nose pads: strictly truly opaque dark neutral pixels along `rim_ring`
        #    so broad backlit cheek shadows inside lens edges (L_u8 ~ 50..90) can never leak in.
        dark_slender = (
            eg_zone
            & rim_ring
            & (~eye_core_excl)
            & (
                (
                    (blackhat > 42.0)
                    & (l_ch < min(78.0, ref_l * 0.48))
                    & (chroma < min(9.5, max(7.0, ref_c * 0.50)))
                )
                | (
                    (l_ch < min(50.0, ref_l * 0.31))
                    & (chroma < min(8.5, max(6.0, ref_c * 0.45)))
                )
            )
        )
        # Strip broad shaded cheek/socket blobs thicker than a physical frame rim, expanding the
        # rejection back across the soft shadow skirt while preserving genuinely jet-black rim cores.
        blob_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max_rim_r * 2 + 1, max_rim_r * 2 + 1))
        fat_blobs = cv2.morphologyEx(dark_slender.astype(np.uint8) * 255, cv2.MORPH_OPEN, blob_k)
        if np.any(fat_blobs):
            skirt_r = max(2, round(max_rim_r * 0.9))
            skirt_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (skirt_r * 2 + 1, skirt_r * 2 + 1))
            shadow_skirt = cv2.dilate(fat_blobs, skirt_k) > 0
            jet_black_rim = outer_band & (l_ch < min(36.0, ref_l * 0.22)) & (chroma < 6.5)
            dark_slender = dark_slender & ((~shadow_skirt) | jet_black_rim)

        # 2) Metallic, colored (gold/rose-gold/tortoise/plastic), and clear-acrylic thin rims
        #    strictly along the outer perimeter band of `eye_g` without assuming frames are black.
        metal_rim = outer_band & (~eye_core_excl) & (edge > 14.0) & (chroma < min(10.0, max(7.0, ref_c * 0.52)))
        colored_or_clear_rim = (
            outer_band
            & (~eye_core_excl)
            & (
                ((edge > 12.5) & (color_dist_skin > 16.0))
                | ((edge > 10.5) & (l_ch > ref_l + 20.0))
                | (edge > 17.5)
            )
        )

        frame_cand = (dark_slender | metal_rim | colored_or_clear_rim).astype(np.uint8)
        # Topological rim ownership: real frames, bridges, temples, and nose pads connect to the
        # outer perimeter band of `eye_g` (never isolated skin creases floating mid-lens under eyes).
        rim_anchor_r = max(3, min(18, round(min_dim * 0.022)))
        rim_anchor_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim_anchor_r * 2 + 1, rim_anchor_r * 2 + 1))
        rim_anchor = cv2.dilate(outer_band.astype(np.uint8), rim_anchor_k) > 0

        min_comp_area = max(12, int(round((min_dim * 0.008) ** 2)))
        cnt, lbls, stats, _ = cv2.connectedComponentsWithStats(frame_cand, connectivity=8)
        clean_frame = np.zeros((h, w), dtype=np.uint8)
        for lb in range(1, cnt):
            area = int(stats[lb, cv2.CC_STAT_AREA])
            bx = int(stats[lb, cv2.CC_STAT_LEFT])
            by = int(stats[lb, cv2.CC_STAT_TOP])
            bw = int(stats[lb, cv2.CC_STAT_WIDTH])
            bh = int(stats[lb, cv2.CC_STAT_HEIGHT])
            if area < min_comp_area or max(bw, bh) < max(5, round(min_dim * 0.025)):
                continue
            # Reject compact solid patches (e.g. sticker or shadow pocket) unless clearly slender/open
            if bw * bh > 0 and (area / float(bw * bh)) > 0.72 and max(bw, bh) < round(min_dim * 0.09):
                continue
            sub_comp = lbls[by : by + bh, bx : bx + bw] == lb
            if not np.any(sub_comp & rim_anchor[by : by + bh, bx : bx + bw]):
                continue
            clean_frame[by : by + bh, bx : bx + bw][sub_comp] = 255

        if np.any(clean_frame):
            pad_f = max(1, min(3, round(min_dim * 0.0022)))
            fk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_f * 2 + 1, pad_f * 2 + 1))
            frame_dil = cv2.dilate(clean_frame, fk).astype(np.float32) / 255.0
            raw_frame = frame_dil * np.clip((eye_g - 0.12) / 0.35, 0.0, 1.0)
            eyeglass_frame = cv2.GaussianBlur(raw_frame, (0, 0), max(0.8, min_dim * 0.0014))
            eyeglass_frame = np.clip(eyeglass_frame, 0.0, 1.0).astype(np.float32)

    # Protect lips, brows, eyelashes, and outer eye corners from makeup washout.
    pad_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eye_halo = cv2.GaussianBlur(
        cv2.dilate((eyes > 0.35).astype(np.uint8) * 255, pad_k), (0, 0), max(1.2, min(h, w) * 0.012),
    ).astype(np.float32) / 255.0
    lips_and_brows = np.clip(np.maximum(mouth_lips, brows), 0.0, 1.0).astype(np.float32)
    makeup_protect = np.clip(np.maximum(lips_and_brows, eye_halo * 0.72), 0.0, 1.0).astype(np.float32)

    return FaceParsingMaps(
        classes_19=classes_19,
        skin=skin,
        eyeglass_region=eye_g,
        eyeglass_frame=eyeglass_frame,
        hair=hair,
        makeup_protect=makeup_protect,
        lips_and_brows=lips_and_brows,
        earrings=earrings,
        neck=neck,
        neck_jewelry=neck_jewelry,
        clothing=clothing,
        hat=hat,
        model_id=model_id,
        eyes=eyes,
        ears=ears,
        lips=lips_only,
        eyebrows=brows,
    )


def _normalize_depth(raw_depth: NDArray[np.float32], target_hw: tuple[int, int]) -> FloatMap:
    """Normalize relative inverse depth / disparity to [0, 1] (1=near, 0=far)."""
    arr = np.asarray(raw_depth, dtype=np.float32).squeeze()
    if arr.ndim == 3:
        arr = arr[0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    p_low = float(np.percentile(arr, 1.0))
    p_high = float(np.percentile(arr, 99.0))
    span = max(1e-5, p_high - p_low)
    norm = np.clip((arr - p_low) / span, 0.0, 1.0).astype(np.float32)
    th, tw = target_hw
    resized = cv2.resize(norm, (tw, th), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(np.clip(resized, 0.0, 1.0), dtype=np.float32)


def _snap_supported_size(target: int, supported_sizes: Sequence[int]) -> int:
    """Pick the largest valid discrete input size <= target (or smallest supported size)."""
    ordered = sorted(int(s) for s in supported_sizes if int(s) >= 64)
    if not ordered:
        return max(252, (target // 14) * 14)
    fitting = [s for s in ordered if s <= target]
    return fitting[-1] if fitting else ordered[0]


def _edge_refine_matte(image: RGBImage, matte: FloatMap) -> FloatMap:
    """Edge-guided matte snapping that preserves hair strands while stripping outer shoulder halos."""
    safe_matte = matte.astype(np.float32, copy=False)
    if not np.all(np.isfinite(safe_matte)):
        safe_matte = np.nan_to_num(safe_matte, nan=0.0, posinf=1.0, neginf=0.0)
    clipped = np.clip(safe_matte, 0.0, 1.0)
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        r = max(2, min(16, round(min(image.shape[:2]) / 220)))
        refined = cv2.ximgproc.guidedFilter(guide, clipped, r, 5e-4)
        if not np.all(np.isfinite(refined)):
            refined = np.nan_to_num(refined, nan=0.0, posinf=1.0, neginf=0.0)
        # Blend edge-snapped matte and gently suppress faint outer background mist (< 0.08) that
        # causes bright halos around shoulders and arms when grading background vs subject.
        blended = 0.42 * clipped + 0.58 * np.clip(refined, 0.0, 1.0)
        snapped = smoothstep(blended, 0.08, 0.92)
        return np.ascontiguousarray(np.clip(snapped, 0.0, 1.0), dtype=np.float32)
    return np.ascontiguousarray(np.clip(smoothstep(clipped, 0.08, 0.92), 0.0, 1.0), dtype=np.float32)


class HeavyAIVisionSuite:
    """Unified high-level inference facade over ModelManager, ModelPool, AssetMapCache, and optional CloudSlotBridge."""

    def __init__(
        self,
        manager: ModelManager,
        *,
        cloud_bridge: CloudSlotBridge | None = None,
    ) -> None:
        self.manager = manager
        self.cloud_bridge = cloud_bridge
        self._hand_analyzer: Any = None
        self._hair_segmenter: Any = None

    def _get_hand_analyzer(self) -> Any:
        if self._hand_analyzer is None:
            from portrait_craft.retouch.foundation_vision import MediaPipeHandAnalyzer

            self._hand_analyzer = MediaPipeHandAnalyzer()
        return self._hand_analyzer

    def _get_hair_segmenter(self) -> Any:
        if self._hair_segmenter is None:
            from portrait_craft.retouch.foundation_vision import MediaPipeHairSegmenter

            self._hair_segmenter = MediaPipeHairSegmenter()
        return self._hair_segmenter

    def _providers(self) -> tuple[str, ...]:
        snap = self.manager.snapshot
        preferred = snap.selected_provider
        chain = [preferred]
        for fallback in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
            if fallback not in chain and (fallback == "CPUExecutionProvider" or fallback in snap.available_providers):
                chain.append(fallback)
        return tuple(chain)

    def predict_matte(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
        matte_source: MatteSource | None = None,
    ) -> tuple[FloatMap, str] | None:
        h, w = image.shape[:2]
        sha = source_sha256 or compute_array_sha256(image)
        variant = f"source-v2_{h}x{w}"

        if self.cloud_bridge is not None:
            comm_only = self.manager.config.commercial_only
            cloud_spec = self.cloud_bridge.resolve_slot_model("matte", commercial_only=comm_only)
            if cloud_spec is not None:
                cloud_id = f"cloud:{cloud_spec.model_id}"
                cached_cloud = self.manager.map_cache.get(sha, "matte", cloud_id, variant)
                if cached_cloud is not None and "matte" in cached_cloud:
                    cached_arr = cached_cloud["matte"].astype(np.float32)
                    if cached_arr.shape == (h, w) and np.all(np.isfinite(cached_arr)):
                        return cached_arr, cloud_id
                cloud_out = self.cloud_bridge.predict_matte(image, commercial_only=comm_only)
                if cloud_out is not None and np.all(np.isfinite(cloud_out[0])):
                    refined = _edge_refine_matte(image, cloud_out[0])
                    self.manager.map_cache.put(sha, "matte", cloud_out[1], {"matte": refined}, variant)
                    return refined, cloud_out[1]

        candidates = self.manager.resolve_slot_candidates("matte")
        if not candidates:
            return None

        primary_id = candidates[0][0].id
        side = MODEL_SIDES.get(primary_id)
        share = can_share(self.manager.snapshot, primary_id)
        if not share or (matte_source is not None and matte_source.model_id != primary_id):
            matte_source = None
        if matte_source is not None:
            # Different originals can round to the same fit image. Keep their
            # native-model results separate, and do not reuse the old fit grid.
            variant = f"fit-native-v1_{h}x{w}_{matte_source.digest}"
        # Older previews could cache edited pixels under the original image hash; also discard any
        # stale non-finite matte entries written by an older GPU FP16 run.
        cached = self.manager.map_cache.get(sha, "matte", primary_id, variant)
        if cached is not None and "matte" in cached:
            cached_arr = cached["matte"].astype(np.float32)
            if cached_arr.shape == (h, w) and np.all(np.isfinite(cached_arr)):
                return cached_arr, primary_id

        snap = self.manager.snapshot
        grid_digest, key = sha, grid_key(h, w)
        if matte_source is not None:
            grid_digest = matte_source.digest
            key = grid_key(matte_source.height, matte_source.width)

        def _refine(raw: FloatMap, model_id: str, provider: str) -> FloatMap:
            resized = cv2.resize(np.clip(raw, 0.0, 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
            refined = _edge_refine_matte(image, resized)
            _ensure_finite_output(refined, label="matte", model_id=model_id, provider=provider)
            return refined

        if share and side is not None and (matte_source is not None or max(h, w) > side):
            grid = None
            with suppress(MemoryError):
                grid = valid_grid(self.manager.map_cache.get(grid_digest, "matte", primary_id, key), side)
            if grid is not None:
                refined = _refine(grid, primary_id, MLX)
                self.manager.map_cache.put(sha, "matte", primary_id, {"matte": refined}, variant)
                return refined, primary_id

        used_source = False

        def _run_matte(loaded: LoadedSession, tile_size: int) -> FloatMap:
            nonlocal used_source
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            input_meta = loaded.session.get_inputs()[0]
            dtype = _input_numpy_dtype(input_meta)
            # If dynamic shape is supported, constrain by tile_size for OOM resilience
            th, tw = _resolve_hw(input_meta, min(spec.input_size, tile_size if tile_size < spec.input_size else spec.input_size))
            mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
            std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
            use_source = (
                matte_source is not None and loaded.model_id == primary_id
                and (th, tw) == matte_source.pixels.shape[:2] and loaded.provider == MLX
            )
            pixels = matte_source.pixels if use_source and matte_source is not None else image
            tensor = _prepare_imagenet_nchw(pixels, (th, tw), dtype, mean=mean, std=std)
            outputs = loaded.session.run(None, {input_meta.name: tensor})
            # Multi-scale BiRefNet exports may emit auxiliary coarse maps alongside the final high-res head.
            # Pick the last output that attains the maximum 2D spatial resolution.
            best_area = -1
            chosen = None
            for out_arr in outputs:
                cand = np.asarray(out_arr, dtype=np.float32).squeeze()
                if cand.ndim == 3:
                    cand = cand[-1]
                if cand.ndim != 2:
                    continue
                area = int(cand.shape[0]) * int(cand.shape[1])
                if area >= best_area:
                    best_area = area
                    chosen = cand
            raw = chosen if chosen is not None else np.asarray(outputs[-1], dtype=np.float32).squeeze()
            if raw.ndim == 3:
                raw = raw[-1]
            _ensure_finite_output(raw, label="matte", model_id=loaded.model_id, provider=loaded.provider)
            if float(raw.min()) < 0.0 or float(raw.max()) > 1.0:
                raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
            refined = _refine(raw, loaded.model_id, loaded.provider)
            used_source = use_source
            if use_source and raw.shape == (th, tw):
                # A cache snapshot is optional. Keep the completed MLX prediction
                # if the extra allocation fails instead of restarting it on CPU.
                with suppress(MemoryError, OSError):
                    self.manager.map_cache.put(grid_digest, "matte", primary_id, {"alpha": raw}, key)
            return refined

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_matte,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        matte = res.value
        if matte_source is not None and not used_source:
            # A smaller tile, fallback model or CPU retry saw fit pixels only.
            # Keep it out of the namespace for the full-resolution prediction.
            variant = f"source-v2_{h}x{w}"
        self.manager.map_cache.put(sha, "matte", res.model_id, {"matte": matte}, variant)
        return matte, res.model_id

    def predict_depth(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
    ) -> tuple[FloatMap, str] | None:
        h, w = image.shape[:2]
        sha = source_sha256 or compute_array_sha256(image)
        variant = f"source-v2_{h}x{w}"

        if self.cloud_bridge is not None:
            comm_only = self.manager.config.commercial_only
            cloud_spec = self.cloud_bridge.resolve_slot_model("depth", commercial_only=comm_only)
            if cloud_spec is not None:
                cloud_id = f"cloud:{cloud_spec.model_id}"
                cached_cloud = self.manager.map_cache.get(sha, "depth", cloud_id, variant)
                if cached_cloud is not None and "depth" in cached_cloud:
                    cached_arr = cached_cloud["depth"].astype(np.float32)
                    if cached_arr.shape == (h, w) and np.all(np.isfinite(cached_arr)):
                        return cached_arr, cloud_id
                cloud_out = self.cloud_bridge.predict_depth(image, commercial_only=comm_only)
                if cloud_out is not None and np.all(np.isfinite(cloud_out[0])):
                    self.manager.map_cache.put(sha, "depth", cloud_out[1], {"depth": cloud_out[0]}, variant)
                    return cloud_out

        candidates = self.manager.resolve_slot_candidates("depth")
        if not candidates:
            return None

        primary_id = candidates[0][0].id
        cached = self.manager.map_cache.get(sha, "depth", primary_id, variant)
        if cached is not None and "depth" in cached:
            cached_arr = cached["depth"].astype(np.float32)
            if cached_arr.shape == (h, w) and np.all(np.isfinite(cached_arr)):
                return cached_arr, primary_id

        snap = self.manager.snapshot

        def _run_depth(loaded: LoadedSession, tile_size: int) -> FloatMap:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            style = str(spec.preprocess.get("pipeline_style", "da2_disparity"))
            input_meta = loaded.session.get_inputs()[0]
            dtype = _input_numpy_dtype(input_meta)
            shape = getattr(input_meta, "shape", None)
            if (
                isinstance(shape, (list, tuple))
                and len(shape) >= 4
                and isinstance(shape[2], int)
                and isinstance(shape[3], int)
                and shape[2] >= 64
                and shape[3] >= 64
            ):
                th, tw = int(shape[2]), int(shape[3])
            elif style == "da3_mono_disparity":
                supported = spec.preprocess.get("supported_sizes", (252, 364, 518, 728, 1036))
                base = min(spec.input_size, max(252, tile_size))
                snapped = _snap_supported_size(base, supported)
                th = tw = snapped
            elif "input_hw" in spec.preprocess:
                raw_hw = spec.preprocess["input_hw"]
                th, tw = int(raw_hw[0]), int(raw_hw[1])
            else:
                base = min(spec.input_size, max(392, tile_size))
                th = tw = max(280, (base // 14) * 14)

            work_image = image
            rotated_portrait = False
            if bool(spec.preprocess.get("rotate_portrait", False)) and h > w and tw > th:
                work_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                rotated_portrait = True

            mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
            std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
            tensor = _prepare_imagenet_nchw(work_image, (th, tw), dtype, mean=mean, std=std)
            outputs = loaded.session.run(None, {input_meta.name: tensor})
            raw = np.asarray(outputs[0], dtype=np.float32).squeeze()
            if raw.ndim == 3:
                raw = raw[0]
            if not np.all(np.isfinite(raw)):
                if loaded.provider != "CPUExecutionProvider" or float(np.mean(~np.isfinite(raw))) > 0.01:
                    _ensure_finite_output(raw, label="depth", model_id=loaded.model_id, provider=loaded.provider)
                raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            if rotated_portrait:
                raw = cv2.rotate(raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if style == "da3_relative_depth" or bool(spec.preprocess.get("invert_depth", False)):
                pos = np.maximum(raw, 0.0)
                eps = max(1e-4, float(np.percentile(pos, 1.0)) * 0.05 + 1e-3)
                raw = (1.0 / (pos + eps)).astype(np.float32)
            return _normalize_depth(raw, (h, w))

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_depth,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        depth_map = res.value
        self.manager.map_cache.put(sha, "depth", res.model_id, {"depth": depth_map}, variant)
        return depth_map, res.model_id

    @staticmethod
    def face_parsing_crop_bounds(
        face: AnalyzedFace, image_shape: tuple[int, ...],
    ) -> tuple[int, int, int, int]:
        h, w = image_shape[:2]
        x0, y0, x1, y1 = face.bounds
        fw = max(1, x1 - x0)
        fh = max(1, y1 - y0)
        return (
            max(0, x0 - round(fw * 0.40)),
            max(0, y0 - round(fh * 0.48)),
            min(w, x1 + round(fw * 0.40)),
            min(h, y1 + round(fh * 0.56)),
        )

    def predict_face_parsing_for_crop(
        self,
        crop_rgb: RGBImage,
        *,
        crop_sha256: str | None = None,
    ) -> FaceParsingMaps | None:
        candidates = self.manager.resolve_slot_candidates("face_parsing")
        if not candidates or crop_rgb.size == 0:
            return None

        sha = crop_sha256 or compute_array_sha256(crop_rgb)
        primary_id = candidates[0][0].id
        ch, cw = crop_rgb.shape[:2]
        # MLX returns FP32 logits. Rounding them on disk can flip the winning
        # face class near a boundary when opening the same image after a tier switch.
        snap = self.manager.snapshot
        exact = snap.gpu.vendor == "apple"
        variant = f"fp32_{ch}x{cw}" if exact else f"{ch}x{cw}"
        cached = self.manager.map_cache.get(sha, "face_parsing", primary_id, variant)
        stored = cached.get("logits_small") if cached else None
        if (
            stored is not None and stored.ndim == 3 and stored.shape[0] == 19
            and min(stored.shape[1:]) > 1
            and (stored.dtype == np.float32 or (not exact and stored.dtype == np.float16))
            and np.all(np.isfinite(stored))
        ):
            scheme = candidates[0][0].preprocess.get("label_scheme", "celeba_segformer")
            return _build_face_parsing_maps(
                crop_rgb, stored, scheme=scheme, model_id=primary_id,
            )

        def _run_parse(loaded: LoadedSession, _tile: int) -> tuple[NDArray[np.float32], ModelSpec]:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            input_meta = loaded.session.get_inputs()[0]
            dtype = _input_numpy_dtype(input_meta)
            th, tw = _resolve_hw(input_meta, spec.input_size, multiple_of=32)
            mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
            std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
            tensor = _prepare_imagenet_nchw(crop_rgb, (th, tw), dtype, mean=mean, std=std)
            outputs = loaded.session.run(None, {input_meta.name: tensor})
            logits = np.asarray(outputs[0], dtype=np.float32).squeeze()
            if logits.ndim == 4:
                logits = logits[0]
            _ensure_finite_output(logits, label="face_parsing", model_id=loaded.model_id, provider=loaded.provider)
            return logits, spec

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_parse,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        logits, used_spec = res.value
        scheme = str(used_spec.preprocess.get("label_scheme", "celeba_segformer"))
        self.manager.map_cache.put(
            sha, "face_parsing", used_spec.id, {"logits_small": logits if exact else logits.astype(np.float16)}, variant,
        )
        return _build_face_parsing_maps(crop_rgb, logits, scheme=scheme, model_id=used_spec.id)

    def inpaint_roi(
        self,
        patch_rgb: RGBImage,
        mask: Mask,
        *,
        engine_mode: Literal["auto", "ai", "cv"] = "auto",
        local_only: bool = False,
    ) -> tuple[RGBImage, str] | None:
        if engine_mode == "cv" or not np.any(mask > 0):
            return None
        if not local_only and self.cloud_bridge is not None:
            cloud_out = self.cloud_bridge.inpaint_roi(
                patch_rgb, mask, commercial_only=self.manager.config.commercial_only
            )
            if cloud_out is not None:
                return cloud_out
        candidates = self.manager.resolve_slot_candidates("inpaint")
        if not candidates:
            return None

        h, w = patch_rgb.shape[:2]
        snap = self.manager.snapshot
        binary = (mask > 0).astype(np.uint8) * 255

        def _run_inpaint(loaded: LoadedSession, _tile: int) -> RGBImage:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            inputs = loaded.session.get_inputs()
            style = str(spec.preprocess.get("pipeline_style", "lama_512"))
            size = spec.input_size

            # Resize or pad cleanly to model resolution
            if style == "migan_v2" and _input_numpy_dtype(inputs[0]) == np.uint8:
                # migan_pipeline_v2 typically takes arbitrary-res uint8 RGB (1,3,H,W) and mask (1,1,H,W)
                # or fixed 512x512 depending on export. Check input shape dynamically.
                ih, iw = _resolve_hw(inputs[0], size, multiple_of=64) if (
                    isinstance(inputs[0].shape[2], int) and isinstance(inputs[0].shape[3], int)
                ) else (h, w)
                img_u8 = patch_rgb if (ih, iw) == (h, w) else cv2.resize(patch_rgb, (iw, ih), interpolation=cv2.INTER_AREA)
                msk_u8 = binary if (ih, iw) == (h, w) else cv2.resize(binary, (iw, ih), interpolation=cv2.INTER_NEAREST)
                img_in = np.ascontiguousarray(img_u8.transpose(2, 0, 1)[None, ...], dtype=np.uint8)
                msk_in = np.ascontiguousarray((255 - msk_u8)[None, None, ...], dtype=np.uint8)
                out_raw = loaded.session.run(None, {inputs[0].name: img_in, inputs[1].name: msk_in})[0][0]
                if out_raw.dtype == np.uint8:
                    pred_rgb = out_raw.transpose(1, 2, 0)
                else:
                    arr = np.asarray(out_raw, dtype=np.float32)
                    _ensure_finite_output(arr, label="inpaint", model_id=loaded.model_id, provider=loaded.provider)
                    if arr.max() <= 1.5:
                        arr = arr * 255.0
                    pred_rgb = np.rint(np.clip(arr.transpose(1, 2, 0), 0.0, 255.0)).astype(np.uint8)
            else:
                th, tw = _resolve_hw(inputs[0], size, multiple_of=64)
                dtype0 = _input_numpy_dtype(inputs[0])
                dtype1 = _input_numpy_dtype(inputs[1])
                img_r = cv2.resize(patch_rgb, (tw, th), interpolation=cv2.INTER_AREA)
                msk_r = cv2.resize(binary, (tw, th), interpolation=cv2.INTER_NEAREST)
                img_t = np.ascontiguousarray((img_r.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0).astype(dtype0))
                msk_t = np.ascontiguousarray(((msk_r > 0).astype(np.float32)[None, None, ...]).astype(dtype1))
                pred = np.asarray(
                    loaded.session.run(None, {inputs[0].name: img_t, inputs[1].name: msk_t})[0][0],
                    dtype=np.float32,
                )
                _ensure_finite_output(pred, label="inpaint", model_id=loaded.model_id, provider=loaded.provider)
                if float(pred.max()) <= 1.5:
                    pred = pred * 255.0
                pred_rgb = np.rint(np.clip(pred.transpose(1, 2, 0), 0.0, 255.0)).astype(np.uint8)

            restored = cv2.resize(pred_rgb, (w, h), interpolation=cv2.INTER_CUBIC) if pred_rgb.shape[:2] != (h, w) else pred_rgb
            if local_only:
                # The editor owns the single inward feather and hard selection boundary.
                return np.where(binary[..., None] > 0, restored, patch_rgb)
            soft_mask = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (0, 0), 1.4)
            soft_mask = np.where(binary > 0, np.maximum(soft_mask, 0.85), soft_mask * 0.5)
            alpha = np.clip(soft_mask, 0.0, 1.0)[..., None]
            blended = patch_rgb.astype(np.float32) * (1.0 - alpha) + restored.astype(np.float32) * alpha
            out = patch_rgb.copy()
            active = alpha[:, :, 0] > 0.01
            out[active] = np.rint(np.clip(blended[active], 0.0, 255.0)).astype(np.uint8)
            return out

        providers = self._providers()
        if any(spec.id == "lama-inpaint-large" for spec, _ in candidates):
            # The Fourier MatMul in this LaMa graph can abort the process on DirectML.
            providers = tuple(p for p in providers if p != "DmlExecutionProvider") or ("CPUExecutionProvider",)
        # Resolve cloud routing, licensing and installed weights *before* looking
        # up a local prediction. The downstream feather depends on local_only.
        cache = preview_maps.get()
        key = None
        if cache is not None and patch_rgb.nbytes <= cache.max_memory_bytes:
            primary, path = candidates[0]
            route = apple_providers(primary.id, providers) if self.manager.pool.unified_memory else providers
            with suppress(OSError, MemoryError):
                stat = path.stat()
                variant = (
                    primary.sha256, str(path), stat.st_size, stat.st_mtime_ns,
                    route[0], self.manager.config.commercial_only, engine_mode, local_only,
                    compute_array_sha256(binary),
                )
                key = (compute_array_sha256(patch_rgb), "inpaint", primary.id, repr(variant))
                hit = cache.get(*key)
                if hit is not None:
                    return unpack_preview_crop(patch_rgb, hit), primary.id
        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_inpaint,
            providers=providers,
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        if (
            cache is not None and key is not None
            and res.model_id == primary.id and res.provider == route[0]
            and res.downgraded_from is None
        ):
            # Do not pin a fallback or turn a successful repair into a failed
            # preview when memory is tight.
            with suppress(MemoryError):
                cache.put(*key[:3], pack_preview_crop(patch_rgb, res.value), variant=key[3])
        return res.value, res.model_id

    def predict_surface_normals(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
    ) -> tuple[NDArray[np.float32], str] | None:
        """Predict per-pixel unit surface normal map (H, W, 3) in [-1, 1] for low-freq relighting."""
        h, w = image.shape[:2]
        sha = source_sha256 or compute_array_sha256(image)
        variant = f"source-v2_{h}x{w}"

        if self.cloud_bridge is not None:
            comm_only = self.manager.config.commercial_only
            cloud_spec = self.cloud_bridge.resolve_slot_model("relight", commercial_only=comm_only)
            if cloud_spec is not None:
                cloud_id = f"cloud:{cloud_spec.model_id}"
                cached_cloud = self.manager.map_cache.get(sha, "relight", cloud_id, variant)
                if cached_cloud is not None and "normals" in cached_cloud:
                    cached_arr = cached_cloud["normals"].astype(np.float32)
                    if cached_arr.shape[:2] == (h, w) and np.all(np.isfinite(cached_arr)):
                        return cached_arr, cloud_id
                cloud_out = self.cloud_bridge.predict_surface_normals(image, commercial_only=comm_only)
                if cloud_out is not None and np.all(np.isfinite(cloud_out[0])):
                    self.manager.map_cache.put(
                        sha, "relight", cloud_out[1], {"normals": cloud_out[0].astype(np.float16)}, variant
                    )
                    return cloud_out

        candidates = self.manager.resolve_slot_candidates("relight")
        if not candidates:
            return None

        primary_id = candidates[0][0].id
        cached = self.manager.map_cache.get(sha, "relight", primary_id, variant)
        if cached is not None and "normals" in cached:
            cached_arr = cached["normals"].astype(np.float32)
            if cached_arr.shape[:2] == (h, w) and np.all(np.isfinite(cached_arr)):
                return cached_arr, primary_id

        snap = self.manager.snapshot

        def _run_normals(loaded: LoadedSession, tile_size: int) -> NDArray[np.float32]:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            inputs = loaded.session.get_inputs()
            input_meta = inputs[0]
            dtype = _input_numpy_dtype(input_meta)
            style = str(spec.preprocess.get("pipeline_style", "moge_normal"))

            shape = getattr(input_meta, "shape", None)
            if (
                isinstance(shape, (list, tuple))
                and len(shape) >= 4
                and isinstance(shape[2], int)
                and isinstance(shape[3], int)
                and shape[2] >= 128
                and shape[3] >= 128
            ):
                th, tw = shape[2], shape[3]
            else:
                base = min(spec.input_size, max(392, tile_size))
                default_mult = 14 if style in ("moge_normal", "metric3d_normal") else 32
                mult = int(spec.preprocess.get("align_multiple", default_mult))
                th = tw = max(252 if mult == 14 else 256, (base // mult) * mult)

            if spec.preprocess.get("normalize") == "imagenet":
                mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
                std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
                tensor = _prepare_imagenet_nchw(image, (th, tw), dtype, mean=mean, std=std)
            elif spec.preprocess.get("range") == "raw_0_255" or style == "metric3d_normal":
                # Metric3D v2 ONNX exports bake ImageNet mean/std normalization inside the graph
                # and expect raw 0..255 float RGB NCHW inputs.
                interp = cv2.INTER_AREA if (h > th or w > tw) else cv2.INTER_CUBIC
                resized = cv2.resize(image, (tw, th), interpolation=interp)
                arr = resized.astype(np.float32).transpose(2, 0, 1)[None, ...]
                tensor = np.ascontiguousarray(arr.astype(dtype))
            else:
                interp = cv2.INTER_AREA if (h > th or w > tw) else cv2.INTER_CUBIC
                resized = cv2.resize(image, (tw, th), interpolation=interp)
                arr = resized.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
                tensor = np.ascontiguousarray(arr.astype(dtype))

            feeds: dict[str, Any] = {input_meta.name: tensor}
            for extra in inputs[1:]:
                ename = extra.name.lower()
                if "token" in ename:
                    edtype = np.int64 if "int64" in str(extra.type).lower() else np.int32
                    feeds[extra.name] = np.array(1200, dtype=edtype)
                elif "fov" in ename:
                    feeds[extra.name] = np.array([50.0], dtype=_input_numpy_dtype(extra))

            outputs = loaded.session.run(None, feeds)
            out_metas = loaded.session.get_outputs() if hasattr(loaded.session, "get_outputs") else []
            chosen: NDArray[np.float32] | None = None
            for idx, out in enumerate(outputs):
                name = str(getattr(out_metas[idx], "name", "")).lower() if idx < len(out_metas) else ""
                if "normal" in name and "conf" not in name:
                    cand = np.asarray(out, dtype=np.float32)
                    if cand.ndim >= 3 and (
                        (cand.ndim == 4 and (cand.shape[1] == 3 or cand.shape[-1] == 3))
                        or (cand.ndim == 3 and (cand.shape[0] == 3 or cand.shape[-1] == 3))
                    ):
                        chosen = cand
                        break
            if chosen is None:
                for out in outputs:
                    arr = np.asarray(out, dtype=np.float32)
                    if arr.ndim == 4 and (arr.shape[1] == 3 or arr.shape[-1] == 3):
                        chosen = arr
                        break
            if chosen is None:
                chosen = np.asarray(outputs[0], dtype=np.float32)

            arr = chosen.squeeze()
            if arr.ndim == 4:
                arr = arr[0]
            if arr.ndim != 3:
                raise ValueError(f"Unexpected normal map output shape: {arr.shape}")
            if arr.shape[0] == 3 and arr.shape[2] != 3:
                arr = arr.transpose(1, 2, 0)
            if not np.all(np.isfinite(arr)):
                if loaded.provider != "CPUExecutionProvider" or float(np.mean(~np.isfinite(arr))) > 0.01:
                    _ensure_finite_output(arr, label="normals", model_id=loaded.model_id, provider=loaded.provider)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            # Some normal models output [0, 1] encoded normals; remap if strictly non-negative
            if (
                style != "metric3d_normal"
                and float(arr.min()) >= -0.02
                and float(arr.max()) <= 1.05
                and float(arr[:, :, 0].mean()) > 0.25
            ):
                arr = arr * 2.0 - 1.0

            # Normalize to unit length with +Z facing camera
            norm_len = np.sqrt(np.sum(arr * arr, axis=2, keepdims=True))
            arr = arr / np.maximum(norm_len, 1e-5)
            if float(np.median(arr[:, :, 2])) < 0.0:
                arr[:, :, 2] = -arr[:, :, 2]
            resized_n = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
            r_len = np.sqrt(np.sum(resized_n * resized_n, axis=2, keepdims=True))
            return np.ascontiguousarray(resized_n / np.maximum(r_len, 1e-5), dtype=np.float32)

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_normals,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        normals = res.value
        self.manager.map_cache.put(
            sha, "relight", res.model_id, {"normals": normals.astype(np.float16)}, variant,
        )
        return normals, res.model_id

    def _try_restore_with_sdcpp_gguf(
        self,
        image_float_rgb: NDArray[np.float32],
        sha: str,
        variant: str,
    ) -> tuple[NDArray[np.float32], str, int] | None:
        """Invoke local SeedVR2 GGUF via SdCppRunner when an `sdcpp_gguf` restore model is active & ready."""
        gguf_candidates = self.manager.resolve_slot_candidates("restore", runtime="sdcpp_gguf")
        override_id = self.manager.config.slot_overrides.get("restore")
        onnx_candidates = self.manager.resolve_slot_candidates("restore", runtime="onnx")
        # Trigger GGUF path when explicitly overridden to a GGUF model, or when GGUF is the only installed restore model
        if not gguf_candidates:
            return None
        if onnx_candidates and (override_id is None or all(c[0].id != override_id for c in gguf_candidates)):
            return None

        spec, gguf_path = gguf_candidates[0]
        cached = self.manager.map_cache.get(sha, "restore", spec.id, variant)
        if cached is not None and "restored_rgb" in cached:
            return cached["restored_rgb"], spec.id, spec.input_size

        try:
            import json as _json

            from portrait_craft.ai_runtime.personal_catalog import (
                PersonalModelSpec,
                SdCppRecipeSpec,
                SdCppWeightFile,
            )
            from portrait_craft.ai_runtime.sdcpp_runner import SdCppRunner, resolve_sdcpp_binary

            sdcpp_cfg_path = self.manager.models_dir / "sdcpp_engine_config.json"
            runtime_root = self.manager.models_dir / "sdcpp"
            weights_root = self.manager.models_dir
            if sdcpp_cfg_path.is_file():
                raw_cfg = _json.loads(sdcpp_cfg_path.read_text(encoding="utf-8"))
                if raw_cfg.get("runtime_dir"):
                    runtime_root = Path(str(raw_cfg["runtime_dir"]))
                if raw_cfg.get("weights_dir"):
                    weights_root = Path(str(raw_cfg["weights_dir"]))
            if resolve_sdcpp_binary(runtime_root) is None:
                return None

            vae_candidates = [
                weights_root / "seedvr2" / "ema_vae_fp16.safetensors",
                gguf_path.parent / "ema_vae_fp16.safetensors",
            ]
            vae_path = next((p for p in vae_candidates if p.is_file()), None)
            if vae_path is None:
                return None

            runner = SdCppRunner(
                runtime_root,
                weights_root=gguf_path.parent,
                gpu=self.manager.snapshot.gpu,
                tier=self.manager.snapshot.effective_tier,
                verify_hashes=False,
            )
            rel_vae = (
                str(vae_path.relative_to(gguf_path.parent)).replace("\\", "/")
                if vae_path.is_relative_to(gguf_path.parent)
                else None
            )
            if rel_vae is None:
                return None

            p_spec = PersonalModelSpec(
                id=spec.id,
                name=spec.name,
                slot="restore",
                min_tier=spec.tier,
                min_vram_gb=spec.min_vram_gb,
                est_vram_mb=spec.est_vram_mb,
                runtime="sdcpp_gguf",
                precision=spec.precision if spec.precision != "q4f16" else "q4_k_m",
                input_size=spec.input_size,
                license=spec.license,
                license_tier="commercial_safe",
                commercial_ok=True,
                sdcpp_recipe=SdCppRecipeSpec(
                    recipe_id=spec.id,
                    architecture="seedvr2",
                    input_mode="vid_upscale",
                    weights=[
                        SdCppWeightFile(role="diffusion_model", relative_path=gguf_path.name),
                        SdCppWeightFile(role="vae", relative_path=rel_vae),
                    ],
                    default_size=min(2048, spec.input_size),
                    steps=int(spec.preprocess.get("steps", 1)),
                    guidance=None,
                ),
            )
            src_u8 = np.rint(np.clip(image_float_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
            with self.manager.pool.exclusive_vram_lease(f"sdcpp:{spec.id}"):
                run_res = runner.run(p_spec, src_u8, size=min(2048, max(src_u8.shape[:2])))
            if run_res is None:
                return None
            h, w = image_float_rgb.shape[:2]
            out_rgb = (
                run_res.image
                if run_res.image.shape[:2] == (h, w)
                else cv2.resize(run_res.image, (w, h), interpolation=cv2.INTER_CUBIC)
            )
            restored_f32 = np.ascontiguousarray(out_rgb.astype(np.float32) / 255.0, dtype=np.float32)
            self.manager.map_cache.put(sha, "restore", spec.id, {"restored_rgb": restored_f32}, variant)
            return restored_f32, spec.id, run_res.size_used
        except Exception:
            return None

    def _apple_restore_limit(self, ram_mb: int) -> int:
        return 256 if ram_mb < 16384 else (384 if ram_mb < 24576 else 512)

    def restore_image_tiled(
        self,
        image_float_rgb: NDArray[np.float32],
        *,
        mode: Literal["denoise", "deblur"] = "denoise",
        source_sha256: str | None = None,
        local_onnx_only: bool = False,
    ) -> tuple[NDArray[np.float32], str, int] | None:
        """Run Cloud GPU (SeedVR2-7B FP16) or adaptive cosine-feathered tiled ONNX restoration."""
        input_sha = compute_array_sha256(image_float_rgb)
        sha = source_sha256 or input_sha
        variant = f"float32_v2_{mode}_{input_sha}"

        if not local_onnx_only and self.cloud_bridge is not None:
            comm_only = self.manager.config.commercial_only
            cloud_spec = self.cloud_bridge.resolve_slot_model("restore", commercial_only=comm_only)
            if cloud_spec is not None:
                cloud_id = f"cloud:{cloud_spec.model_id}"
                cached_cloud = self.manager.map_cache.get(sha, "restore", cloud_id, variant)
                if cached_cloud is not None and "restored_rgb" in cached_cloud:
                    return cached_cloud["restored_rgb"], cloud_id, cloud_spec.max_input_size
                cloud_out = self.cloud_bridge.restore_image(
                    image_float_rgb, mode=mode, commercial_only=comm_only
                )
                if cloud_out is not None:
                    self.manager.map_cache.put(
                        sha, "restore", cloud_out[1], {"restored_rgb": cloud_out[0]}, variant
                    )
                    return cloud_out[0], cloud_out[1], cloud_spec.max_input_size

        if not local_onnx_only:
            gguf_out = self._try_restore_with_sdcpp_gguf(image_float_rgb, sha, variant)
            if gguf_out is not None:
                return gguf_out

        all_candidates = self.manager.resolve_slot_candidates("restore", runtime="onnx")
        if not all_candidates:
            return None

        # Prioritize models matching requested task (`deblur` vs `denoise`), preserving override first
        override_id = self.manager.config.slot_overrides.get("restore")
        if mode == "deblur":
            matching = [c for c in all_candidates if c[0].preprocess.get("task") == "deblur"]
            others = [c for c in all_candidates if c not in matching]
            candidates = (
                [c for c in all_candidates if c[0].id == override_id]
                + [c for c in matching if c[0].id != override_id]
                + [c for c in others if c[0].id != override_id]
            )
        else:
            matching = [c for c in all_candidates if c[0].preprocess.get("task", "denoise") == "denoise"]
            others = [c for c in all_candidates if c not in matching]
            candidates = (
                [c for c in all_candidates if c[0].id == override_id]
                + [c for c in matching if c[0].id != override_id]
                + [c for c in others if c[0].id != override_id]
            )

        def local_variant(model: ModelSpec) -> str:
            model_id = model.id
            # Older SIDD cache entries can contain finite color spikes on dark fabrics.
            key = variant
            if model_id == "scunet-psnr-denoise":
                key += "_scunet_texture_v1"
            elif model_id == "nafnet-sidd-width64":
                key += "_sidd_v7_apple" if snap.gpu.vendor == "apple" else "_sidd_v6"
            if snap.gpu.vendor == "apple" and apple_providers(model_id, self._providers())[0] == MLX:
                mode = denoiser_precision(model.filename, (1, 3, requested_edge, requested_edge))
                if mode != "fp32":
                    key += f"_mlx_{mode}_{requested_edge}_v1"
            return key

        snap = self.manager.snapshot
        requested_edge = snap.active_profile.tile_size
        if snap.gpu.vendor == "apple":
            # Apply this before building the OOM retry list. Clamping inside the loop
            # repeats the same allocation for each nominally larger tile size.
            requested_edge = min(requested_edge, self._apple_restore_limit(snap.ram_total_mb))

        def _run_tiled(loaded: LoadedSession, requested_tile: int) -> NDArray[np.float32]:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            input_meta = loaded.session.get_inputs()[0]
            dtype = _input_numpy_dtype(input_meta)
            align = int(spec.preprocess.get("align_multiple", 16))
            avail_mb = self.manager.pool.available_vram_mb + loaded.est_vram_mb
            # The fused SCUNet graph can exhaust an 8 GiB DirectML adapter on a 512px tile.
            # Keep its input at native scale and cover larger photos with overlapping tiles.
            small_dml_tiles = (
                loaded.model_id == "scunet-psnr-denoise"
                and loaded.provider == "DmlExecutionProvider"
                and snap.gpu.vram_total_mb <= 8192
            )
            # The 8/16 GB Windows presets assume dedicated VRAM. Apple needs room for
            # the input photo, overlapping tiles and the full-resolution blend buffers.
            max_tile = 256 if small_dml_tiles else 1024
            tile_sz, overlap = select_adaptive_tile_size(
                avail_mb,
                requested_tile,
                min_tile=max(256, align * 4),
                max_tile=max_tile,
            )
            shape = getattr(input_meta, "shape", None)
            fixed_hw = (
                (int(shape[2]), int(shape[3]))
                if (
                    isinstance(shape, (list, tuple))
                    and len(shape) >= 4
                    and isinstance(shape[2], int)
                    and isinstance(shape[3], int)
                    and shape[2] >= 128
                    and shape[3] >= 128
                )
                else None
            )
            if fixed_hw is not None:
                tile_sz = min(tile_sz, fixed_hw[0], fixed_hw[1])
                overlap = min(overlap, tile_sz // 4)

            is_sidd = loaded.model_id == "nafnet-sidd-width64"
            noise_mix = nafnet_noise_mix(image_float_rgb) if is_sidd else 0.0

            def _predict(work: NDArray[np.float32]) -> NDArray[np.float32]:
                nchw = np.ascontiguousarray(work.transpose(2, 0, 1)[None, ...].astype(dtype))
                out_raw = np.asarray(loaded.session.run(None, {input_meta.name: nchw})[0], dtype=np.float32)
                _ensure_finite_output(out_raw, label="restore", model_id=loaded.model_id, provider=loaded.provider)
                if out_raw.ndim == 4:
                    out_raw = out_raw[0]
                return out_raw.transpose(1, 2, 0) if out_raw.shape[0] == 3 else out_raw

            def _infer_tile(patch_float: NDArray[np.float32]) -> NDArray[np.float32]:
                ph, pw = patch_float.shape[:2]
                work = patch_float
                if fixed_hw is not None and (ph, pw) != fixed_hw:
                    work = cv2.resize(patch_float, (fixed_hw[1], fixed_hw[0]), interpolation=cv2.INTER_LINEAR)
                pred = run_nafnet_tile(work, _predict, noise_mix) if is_sidd else _predict(work)
                if loaded.model_id == "scunet-psnr-denoise":
                    pred = preserve_scunet_texture(work, pred)
                elif is_sidd and snap.gpu.vendor == "apple":
                    pred = preserve_sidd_texture(work, pred, noise_mix)
                elif not is_sidd and float(pred.max()) > 2.0:
                    pred = pred / 255.0
                pred = np.clip(pred, 0.0, 1.0).astype(np.float32)
                if pred.shape[:2] != (ph, pw):
                    pred = cv2.resize(pred, (pw, ph), interpolation=cv2.INTER_CUBIC)
                return pred

            return run_tiled_rgb_inference(
                image_float_rgb,
                _infer_tile,
                tile_size=tile_sz,
                overlap=overlap,
                align_multiple=align,
            )

        # Keep the preferred model first on every request. Only look up a lower
        # tier after the previous model exhausted its own device and tile retries.
        # A saved fallback must not masquerade as a successful higher-tier result.
        for spec, path in candidates:
            key = local_variant(spec)
            cached = self.manager.map_cache.get(sha, "restore", spec.id, key)
            if cached is not None and "restored_rgb" in cached and np.all(np.isfinite(cached["restored_rgb"])):
                cached_size = cached.get("tile_size")
                tile = int(cached_size.item()) if cached_size is not None else requested_edge
                return cached["restored_rgb"], spec.id, tile

            res = self.manager.pool.run_with_oom_guard(
                [(spec, path)],
                _run_tiled,
                providers=self._providers(),
                initial_tile_size=requested_edge,
            )
            if res is None:
                continue
            self.manager.map_cache.put(
                sha, "restore", res.model_id,
                {"restored_rgb": res.value, "tile_size": np.array([res.tile_size], dtype=np.int32)},
                key,
            )
            return res.value, res.model_id, res.tile_size
        return None

    def restore_face_crop(
        self,
        aligned_face_rgb: RGBImage,
        *,
        fidelity_w: float = 0.80,
        crop_sha256: str | None = None,
    ) -> tuple[RGBImage, str] | None:
        """Restore one 512x512 aligned face crop via Cloud GPU (OSDFace) or CodeFormer ONNX."""
        if aligned_face_rgb.size == 0:
            return None

        w_clamped = float(np.clip(fidelity_w, 0.65, 0.95))
        sha = crop_sha256 or compute_array_sha256(aligned_face_rgb)
        variant = f"w{int(round(w_clamped * 100))}"

        if self.cloud_bridge is not None:
            comm_only = self.manager.config.commercial_only
            cloud_spec = self.cloud_bridge.resolve_slot_model("face_restore", commercial_only=comm_only)
            if cloud_spec is not None:
                cloud_id = f"cloud:{cloud_spec.model_id}"
                cached_cloud = self.manager.map_cache.get(sha, "face_restore", cloud_id, variant)
                if cached_cloud is not None and "face_u8" in cached_cloud:
                    return cached_cloud["face_u8"].astype(np.uint8), cloud_id
                cloud_out = self.cloud_bridge.restore_face_crop(aligned_face_rgb, commercial_only=comm_only)
                if cloud_out is not None:
                    self.manager.map_cache.put(sha, "face_restore", cloud_out[1], {"face_u8": cloud_out[0]}, variant)
                    return cloud_out

        candidates = self.manager.resolve_slot_candidates("face_restore")
        if not candidates:
            # Commercial-safe slot fallback: if `nafnet-gopro-deblur` (MIT) is installed in `restore`,
            # use it directly on the 512x512 aligned face crop to eliminate motion/focus blur!
            deblur_cands = [
                c
                for c in self.manager.resolve_slot_candidates("restore")
                if c[0].preprocess.get("task") == "deblur"
            ]
            if deblur_cands:
                deb_spec = deblur_cands[0][0]
                cached_deb = self.manager.map_cache.get(sha, "face_restore", deb_spec.id, variant)
                if cached_deb is not None and "face_u8" in cached_deb:
                    return cached_deb["face_u8"].astype(np.uint8), deb_spec.id
                arr_f = aligned_face_rgb.astype(np.float32) / 255.0
                deb_res = self.restore_image_tiled(arr_f, mode="deblur", source_sha256=sha)
                if deb_res is not None:
                    restored_f, used_id, _ = deb_res
                    blend_w = float(np.clip(1.35 - 0.55 * w_clamped, 0.55, 1.0))
                    mixed = np.clip(arr_f * (1.0 - blend_w) + restored_f * blend_w, 0.0, 1.0)
                    face_u8 = np.rint(mixed * 255.0).astype(np.uint8)
                    self.manager.map_cache.put(sha, "face_restore", used_id, {"face_u8": face_u8}, variant)
                    return face_u8, used_id
            return None

        primary_id = candidates[0][0].id
        cached = self.manager.map_cache.get(sha, "face_restore", primary_id, variant)
        if cached is not None and "face_u8" in cached:
            return cached["face_u8"].astype(np.uint8), primary_id

        snap = self.manager.snapshot

        def _run_codeformer(loaded: LoadedSession, _tile: int) -> RGBImage:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            style = str(spec.preprocess.get("pipeline_style", "codeformer_512"))
            inputs = loaded.session.get_inputs()
            img_meta = inputs[0]
            dtype = _input_numpy_dtype(img_meta)

            if style == "realesrgan_x4":
                # Run lightweight Real-ESRGAN x4 on 128->512 or 256->1024->512 face crop, modulated by fidelity_w
                base_sz = min(256, max(128, spec.input_size))
                small = cv2.resize(aligned_face_rgb, (base_sz, base_sz), interpolation=cv2.INTER_AREA)
                tensor_sr = np.ascontiguousarray(
                    (small.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...].astype(dtype)
                )
                sr_raw = np.asarray(loaded.session.run(None, {img_meta.name: tensor_sr})[0], dtype=np.float32)
                _ensure_finite_output(sr_raw, label="face_restore", model_id=loaded.model_id, provider=loaded.provider)
                if sr_raw.ndim == 4:
                    sr_raw = sr_raw[0]
                sr_rgb = sr_raw.transpose(1, 2, 0) if sr_raw.shape[0] == 3 else sr_raw
                if float(sr_rgb.max()) <= 2.0:
                    sr_rgb = sr_rgb * 255.0
                sr_u8 = np.rint(np.clip(sr_rgb, 0.0, 255.0)).astype(np.uint8)
                sr_aligned = (
                    sr_u8
                    if sr_u8.shape[:2] == aligned_face_rgb.shape[:2]
                    else cv2.resize(
                        sr_u8,
                        (aligned_face_rgb.shape[1], aligned_face_rgb.shape[0]),
                        interpolation=cv2.INTER_AREA,
                    )
                )
                keep = float(np.clip((w_clamped - 0.65) / 0.30 * 0.40, 0.0, 0.40))
                blended = sr_aligned.astype(np.float32) * (1.0 - keep) + aligned_face_rgb.astype(np.float32) * keep
                return np.rint(np.clip(blended, 0.0, 255.0)).astype(np.uint8)

            th, tw = _resolve_hw(img_meta, spec.input_size, multiple_of=64)
            resized = (
                aligned_face_rgb
                if aligned_face_rgb.shape[:2] == (th, tw)
                else cv2.resize(aligned_face_rgb, (tw, th), interpolation=cv2.INTER_CUBIC)
            )
            arr = resized.astype(np.float32) / 255.0
            if spec.preprocess.get("range", "neg1_1") == "neg1_1":
                arr = (arr - 0.5) / 0.5
            tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...].astype(dtype))
            feeds: dict[str, Any] = {img_meta.name: tensor}

            # Optional second scalar input `w` (fidelity weight) in CodeFormer exports
            if len(inputs) >= 2:
                w_meta = inputs[1]
                w_type_str = str(getattr(w_meta, "type", "tensor(double)")).lower()
                if "double" in w_type_str or "float64" in w_type_str:
                    w_dtype: Any = np.float64
                elif "float16" in w_type_str:
                    w_dtype = np.float16
                else:
                    w_dtype = np.float32
                w_shape = getattr(w_meta, "shape", None)
                if isinstance(w_shape, (list, tuple)) and len(w_shape) == 0:
                    feeds[w_meta.name] = np.array(w_clamped, dtype=w_dtype)
                elif isinstance(w_shape, (list, tuple)) and len(w_shape) == 1:
                    feeds[w_meta.name] = np.array([w_clamped], dtype=w_dtype)
                else:
                    feeds[w_meta.name] = np.array(w_clamped, dtype=w_dtype)

            out_raw = np.asarray(loaded.session.run(None, feeds)[0], dtype=np.float32)
            _ensure_finite_output(out_raw, label="face_restore", model_id=loaded.model_id, provider=loaded.provider)
            if out_raw.ndim == 4:
                out_raw = out_raw[0]
            pred = out_raw.transpose(1, 2, 0) if out_raw.shape[0] == 3 else out_raw
            if float(pred.min()) < -0.05:
                pred = (pred * 0.5 + 0.5) * 255.0
            elif float(pred.max()) <= 1.5:
                pred = pred * 255.0
            pred_u8 = np.rint(np.clip(pred, 0.0, 255.0)).astype(np.uint8)
            if pred_u8.shape[:2] != aligned_face_rgb.shape[:2]:
                pred_u8 = cv2.resize(
                    pred_u8,
                    (aligned_face_rgb.shape[1], aligned_face_rgb.shape[0]),
                    interpolation=cv2.INTER_CUBIC,
                )
            return pred_u8

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_codeformer,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        face_u8 = res.value
        self.manager.map_cache.put(sha, "face_restore", res.model_id, {"face_u8": face_u8}, variant)
        return face_u8, res.model_id

    def predict_human_parsing(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
    ) -> HumanParsingMaps | None:
        hp_maps: HumanParsingMaps | None = None
        cloud_cache_meta: tuple[str, str, str] | None = None
        if self.cloud_bridge is not None:
            comm_only = self.manager.config.commercial_only
            cloud_spec = self.cloud_bridge.resolve_slot_model(
                "human_parsing", commercial_only=comm_only
            )
            if cloud_spec is not None:
                h, w = image.shape[:2]
                sha = source_sha256 or compute_array_sha256(image)
                variant = f"human_{h}x{w}"
                cloud_id = f"cloud:{cloud_spec.model_id}"
                cached_cloud = self.manager.map_cache.get(sha, "human_parsing", cloud_id, variant)
                if cached_cloud is not None and {
                    "clothing",
                    "body_skin",
                    "hands_skin",
                    "face_neck_skin",
                    "hair",
                    "footwear",
                    "person",
                }.issubset(cached_cloud):
                    hp_maps = HumanParsingMaps(
                        clothing=_dequantize_u8(cached_cloud["clothing"]),
                        body_skin=_dequantize_u8(cached_cloud["body_skin"]),
                        hands_skin=_dequantize_u8(cached_cloud["hands_skin"]),
                        face_neck_skin=_dequantize_u8(cached_cloud["face_neck_skin"]),
                        hair=_dequantize_u8(cached_cloud["hair"]),
                        footwear=_dequantize_u8(cached_cloud["footwear"]),
                        person=_dequantize_u8(cached_cloud["person"]),
                        model_id=cloud_id,
                    )
                else:
                    cloud_maps = self.cloud_bridge.predict_human_parsing(
                        image, commercial_only=comm_only
                    )
                    if cloud_maps is not None:
                        hp_maps = cloud_maps
                        cloud_cache_meta = (sha, cloud_maps.model_id, variant)

        if hp_maps is None:
            hp_maps = predict_human_parsing(
                self.manager,
                self._providers(),
                image,
                source_sha256=source_sha256,
            )

        if hp_maps is not None and float(hp_maps.hands_skin.max()) < 0.05:
            # Enrich SCHP ATR-18 (both cloud and local, which lack a dedicated hands class)
            # with Apache-2.0 21-pt HandLandmarker!
            hand_masks = self._get_hand_analyzer().build_semantic_masks(image)
            if hand_masks is not None and hand_masks.hands_skin.shape == image.shape[:2]:
                clean_hands = np.clip(
                    hand_masks.hands_skin * (1.0 - np.clip(hp_maps.clothing * 0.85, 0.0, 0.85)),
                    0.0,
                    1.0,
                ).astype(np.float32)
                hp_maps = HumanParsingMaps(
                    clothing=hp_maps.clothing,
                    body_skin=np.maximum(hp_maps.body_skin, clean_hands).astype(np.float32),
                    hands_skin=clean_hands,
                    face_neck_skin=hp_maps.face_neck_skin,
                    hair=hp_maps.hair,
                    footwear=hp_maps.footwear,
                    person=np.maximum(hp_maps.person, clean_hands).astype(np.float32),
                    model_id=hp_maps.model_id,
                )

        if hp_maps is not None and cloud_cache_meta is not None:
            sha_c, model_id_c, variant_c = cloud_cache_meta
            self.manager.map_cache.put(
                sha_c,
                "human_parsing",
                model_id_c,
                {
                    "clothing": _quantize_u8(hp_maps.clothing),
                    "body_skin": _quantize_u8(hp_maps.body_skin),
                    "hands_skin": _quantize_u8(hp_maps.hands_skin),
                    "face_neck_skin": _quantize_u8(hp_maps.face_neck_skin),
                    "hair": _quantize_u8(hp_maps.hair),
                    "footwear": _quantize_u8(hp_maps.footwear),
                    "person": _quantize_u8(hp_maps.person),
                },
                variant_c,
            )
        return hp_maps

    def detect_faces(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
        score_thresh: float | None = None,
        nms_thresh: float = 0.40,
    ) -> list[DetectedFaceBox] | None:
        return detect_faces(
            self.manager,
            self._providers(),
            image,
            source_sha256=source_sha256,
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
        )

    def predict_face_demographics(
        self,
        face_crop_rgb: RGBImage,
        *,
        crop_sha256: str | None = None,
    ) -> DemographicsPrediction | None:
        return predict_face_demographics(
            self.manager,
            self._providers(),
            face_crop_rgb,
            crop_sha256=crop_sha256,
        )

    def predict_scene_background(
        self,
        image: RGBImage,
        *,
        include_sky: bool,
        source_sha256: str | None = None,
    ) -> SceneBackground | None:
        return predict_scene_background(
            self.manager, self._providers(), image,
            include_sky=include_sky, source_sha256=source_sha256,
        )

    def predict_scene_parsing(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
    ) -> SceneParsingMaps | None:
        return predict_scene_parsing(
            self.manager,
            self._providers(),
            image,
            source_sha256=source_sha256,
        )

    def predict_interactive_mask(
        self,
        image: RGBImage,
        *,
        points: Sequence[tuple[float, float]] = (),
        labels: Sequence[int] = (),
        box: tuple[float, float, float, float] | None = None,
        source_sha256: str | None = None,
    ) -> InteractiveMaskResult | None:
        """Predict an interactive segmentation mask from point and/or box prompts (SAM 2.1)."""
        if image.size == 0 or (not points and box is None):
            return None
        raw_candidates = self.manager.resolve_slot_candidates("interactive_seg")
        if not raw_candidates:
            return None

        # Only keep candidates whose companion mask_decoder ONNX is also installed on disk.
        candidates = [
            (spec, path)
            for spec, path in raw_candidates
            if self.manager.resolve_auxiliary_by_role(spec, "mask_decoder") is not None
        ]
        if not candidates:
            return None

        h, w = image.shape[:2]
        sha = source_sha256 or compute_array_sha256(image)
        snap = self.manager.snapshot

        def _build_prompts(th: int, tw: int) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
            sx = float(tw) / max(1.0, float(w))
            sy = float(th) / max(1.0, float(h))
            coords_list: list[list[float]] = []
            labels_list: list[int] = []
            for idx, (px, py) in enumerate(points):
                coords_list.append([float(px) * sx, float(py) * sy])
                lbl = int(labels[idx]) if idx < len(labels) else 1
                labels_list.append(lbl)
            if box is not None:
                x0, y0, x1, y1 = box
                coords_list.append([float(x0) * sx, float(y0) * sy])
                labels_list.append(2)
                coords_list.append([float(x1) * sx, float(y1) * sy])
                labels_list.append(3)
            coords = np.asarray(coords_list, dtype=np.float32).reshape(1, len(coords_list), 2)
            lbls = np.asarray(labels_list, dtype=np.int64).reshape(1, len(labels_list))
            return coords, lbls

        def _run_sam2(loaded: LoadedSession, _tile: int) -> InteractiveMaskResult:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            decoder_path = self.manager.resolve_auxiliary_by_role(spec, "mask_decoder")
            if decoder_path is None:
                raise FileNotFoundError(f"Missing mask_decoder auxiliary ONNX for {spec.id}")

            enc_meta = loaded.session.get_inputs()[0]
            enc_dtype = _input_numpy_dtype(enc_meta)
            th, tw = _resolve_hw(enc_meta, spec.input_size, multiple_of=64)
            # Keep encoder precision across clicks. Rounding the shared features
            # to half precision can flip mask edges on the next preview.
            embed_variant = f"embed-f32-v2-{th}x{tw}"
            cached_embed = self.manager.map_cache.get(sha, "interactive_seg", spec.id, embed_variant)
            keys = ("image_embed", "high_res_0", "high_res_1")
            if cached_embed is not None and all(
                name in cached_embed and cached_embed[name].dtype == np.float32
                and cached_embed[name].size and np.isfinite(cached_embed[name]).all()
                for name in keys
            ):
                image_embed = cached_embed["image_embed"]
                high_res_0 = cached_embed["high_res_0"]
                high_res_1 = cached_embed["high_res_1"]
            else:
                mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
                std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
                enc_tensor = _prepare_imagenet_nchw(image, (th, tw), enc_dtype, mean=mean, std=std)
                enc_outputs = loaded.session.run(None, {enc_meta.name: enc_tensor})
                enc_out_metas = loaded.session.get_outputs() if hasattr(loaded.session, "get_outputs") else []
                named: dict[str, NDArray[np.float32]] = {}
                for idx, out in enumerate(enc_outputs):
                    oname = str(getattr(enc_out_metas[idx], "name", f"out_{idx}")).lower() if idx < len(enc_out_metas) else f"out_{idx}"
                    named[oname] = np.asarray(out, dtype=np.float32)
                image_embed = next(
                    (v for k, v in named.items() if "embed" in k),
                    np.asarray(enc_outputs[0], dtype=np.float32),
                )
                high_res_0 = next(
                    (v for k, v in named.items() if "0" in k and ("high" in k or "feat" in k)),
                    np.asarray(enc_outputs[1], dtype=np.float32) if len(enc_outputs) > 1 else image_embed,
                )
                high_res_1 = next(
                    (v for k, v in named.items() if "1" in k and ("high" in k or "feat" in k)),
                    np.asarray(enc_outputs[2], dtype=np.float32) if len(enc_outputs) > 2 else image_embed,
                )
                # Detach the cache from session-owned buffers. The decoder
                # can read the original arrays directly on the first call.
                embeddings = (image_embed, high_res_0, high_res_1)
                for name, feature in zip(keys, embeddings, strict=True):
                    _ensure_finite_output(feature, label=name, model_id=spec.id, provider=loaded.provider)
                self.manager.map_cache.put(
                    sha, "interactive_seg", spec.id,
                    {name: feature.copy() for name, feature in zip(keys, embeddings, strict=True)},
                    embed_variant,
                )

            decoder_sess = self.manager.pool.acquire_auxiliary(
                f"{spec.id}:mask_decoder",
                decoder_path,
                providers=(loaded.provider, "CPUExecutionProvider"),
            )
            coords_f32, labels_i64 = _build_prompts(th, tw)
            dec_feeds: dict[str, Any] = {}
            for dec_in in decoder_sess.get_inputs():
                dname = str(dec_in.name).lower()
                ddtype = _input_numpy_dtype(dec_in)
                if "embed" in dname:
                    dec_feeds[dec_in.name] = np.ascontiguousarray(image_embed, dtype=ddtype)
                elif "0" in dname and ("high" in dname or "feat" in dname):
                    dec_feeds[dec_in.name] = np.ascontiguousarray(high_res_0, dtype=ddtype)
                elif "1" in dname and ("high" in dname or "feat" in dname):
                    dec_feeds[dec_in.name] = np.ascontiguousarray(high_res_1, dtype=ddtype)
                elif "coord" in dname:
                    dec_feeds[dec_in.name] = np.ascontiguousarray(coords_f32, dtype=ddtype)
                elif "label" in dname:
                    t_str = str(getattr(dec_in, "type", "tensor(int64)")).lower()
                    if "int64" in t_str:
                        dec_feeds[dec_in.name] = np.ascontiguousarray(labels_i64.astype(np.int64))
                    elif "int32" in t_str:
                        dec_feeds[dec_in.name] = np.ascontiguousarray(labels_i64.astype(np.int32))
                    else:
                        dec_feeds[dec_in.name] = np.ascontiguousarray(labels_i64.astype(np.float32))
                elif "has_mask" in dname:
                    dec_feeds[dec_in.name] = np.zeros((1,), dtype=ddtype)
                elif "mask" in dname:
                    dec_feeds[dec_in.name] = np.zeros((1, 1, 256, 256), dtype=ddtype)
                elif "orig" in dname or "im_size" in dname:
                    t_str = str(getattr(dec_in, "type", "tensor(int64)")).lower()
                    dec_feeds[dec_in.name] = np.array([h, w], dtype=np.int64 if "int64" in t_str else np.float32)

            dec_outputs = decoder_sess.run(None, dec_feeds)
            dec_out_metas = decoder_sess.get_outputs() if hasattr(decoder_sess, "get_outputs") else []
            masks_arr: NDArray[np.float32] | None = None
            iou_arr: NDArray[np.float32] | None = None
            for idx, out in enumerate(dec_outputs):
                oname = str(getattr(dec_out_metas[idx], "name", "")).lower() if idx < len(dec_out_metas) else ""
                arr = np.asarray(out, dtype=np.float32)
                if "mask" in oname or (masks_arr is None and arr.ndim >= 3 and arr.shape[-1] >= 32):
                    masks_arr = arr
                elif "iou" in oname or "score" in oname or (iou_arr is None and arr.ndim <= 2):
                    iou_arr = arr
            if masks_arr is None:
                masks_arr = np.asarray(dec_outputs[0], dtype=np.float32)

            masks_3d = masks_arr.squeeze(0) if masks_arr.ndim == 4 else masks_arr
            if masks_3d.ndim == 2:
                masks_3d = masks_3d[None, ...]
            num_masks = masks_3d.shape[0]
            if iou_arr is not None and iou_arr.size >= num_masks:
                iou_flat = iou_arr.reshape(-1)[:num_masks]
                best_idx = int(np.argmax(iou_flat))
                best_iou = float(np.clip(iou_flat[best_idx], 0.0, 1.0))
            else:
                best_idx = 0
                best_iou = 0.85

            raw_logits = np.nan_to_num(masks_3d[best_idx], nan=-10.0, posinf=10.0, neginf=-10.0)
            probs = (1.0 / (1.0 + np.exp(-np.clip(raw_logits, -20.0, 20.0)))).astype(np.float32)
            resized = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR)
            if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
                guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                r = max(2, min(10, round(min(h, w) / 240)))
                resized = np.clip(cv2.ximgproc.guidedFilter(guide, resized, r, 1e-3), 0.0, 1.0).astype(np.float32)
            soft = np.ascontiguousarray(np.clip(resized, 0.0, 1.0), dtype=np.float32)
            binary = np.ascontiguousarray((soft >= 0.5).astype(np.uint8) * 255, dtype=np.uint8)
            return InteractiveMaskResult(
                mask=soft,
                binary_mask=binary,
                iou_score=best_iou,
                model_id=spec.id,
            )

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_sam2,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        return res.value

    def predict_culling_embedding(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
    ) -> CullingEmbeddingResult | None:
        """Compute an L2-normalized SigLIP 2 visual embedding for semantic culling & clustering."""
        if image.size == 0:
            return None
        candidates = self.manager.resolve_slot_candidates("culling_iq")
        if not candidates:
            return None

        sha = source_sha256 or compute_array_sha256(image)
        primary_id = candidates[0][0].id
        cached = self.manager.map_cache.get(sha, "culling_iq", primary_id, "v1")
        if cached is not None and "embedding" in cached:
            return CullingEmbeddingResult(
                embedding=np.ascontiguousarray(cached["embedding"], dtype=np.float32).reshape(-1),
                model_id=primary_id,
            )

        snap = self.manager.snapshot

        def _run_siglip2(loaded: LoadedSession, _tile: int) -> NDArray[np.float32]:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            input_meta = loaded.session.get_inputs()[0]
            dtype = _input_numpy_dtype(input_meta)
            th, tw = _resolve_hw(input_meta, spec.input_size, multiple_of=16)
            mean = spec.preprocess.get("mean", (0.5, 0.5, 0.5))
            std = spec.preprocess.get("std", (0.5, 0.5, 0.5))
            tensor = _prepare_imagenet_nchw(image, (th, tw), dtype, mean=mean, std=std)
            outputs = loaded.session.run(None, {input_meta.name: tensor})
            out_metas = loaded.session.get_outputs() if hasattr(loaded.session, "get_outputs") else []
            chosen: NDArray[np.float32] | None = None
            for idx, out in enumerate(outputs):
                oname = str(getattr(out_metas[idx], "name", "")).lower() if idx < len(out_metas) else ""
                if "pooler" in oname or "embed" in oname:
                    chosen = np.asarray(out, dtype=np.float32)
                    break
            if chosen is None:
                for out in outputs:
                    arr = np.asarray(out, dtype=np.float32)
                    if arr.ndim == 2:
                        chosen = arr
                        break
            if chosen is None:
                chosen = np.asarray(outputs[0], dtype=np.float32)

            if chosen.ndim == 3:
                vec = np.mean(chosen[0], axis=0).astype(np.float32)
            elif chosen.ndim == 2:
                vec = chosen[0].astype(np.float32)
            else:
                vec = chosen.reshape(-1).astype(np.float32)
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-6:
                vec = vec / norm
            return np.ascontiguousarray(vec, dtype=np.float32)

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_siglip2,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        emb = res.value
        self.manager.map_cache.put(sha, "culling_iq", res.model_id, {"embedding": emb}, "v1")
        return CullingEmbeddingResult(embedding=emb, model_id=res.model_id)

    def embed_face(
        self,
        image: RGBImage,
        face: AnalyzedFace,
        *,
        crop_sha256: str | None = None,
    ) -> tuple[NDArray[np.float32], str] | None:
        """Compute L2-normalized neural face identity embedding via `face_embed` ONNX or commercial `SigLIP 2`."""
        from portrait_craft.retouch.identity import align_face_112

        aligned_112 = align_face_112(image, face)
        if aligned_112 is None or aligned_112.size == 0:
            return None

        sha = crop_sha256 or compute_array_sha256(aligned_112)
        candidates = self.manager.resolve_slot_candidates("face_embed")
        if candidates:
            primary_id = candidates[0][0].id
            cached = self.manager.map_cache.get(sha, "face_embed", primary_id, "v1")
            if cached is not None and "embedding" in cached:
                return np.ascontiguousarray(cached["embedding"], dtype=np.float32).reshape(-1), primary_id

            snap = self.manager.snapshot

            def _run_face_embed(loaded: LoadedSession, _tile: int) -> NDArray[np.float32]:
                spec = self.manager.catalog.get(loaded.model_id)
                assert spec is not None
                style = str(spec.preprocess.get("pipeline_style", "arcface_112"))
                in_meta = loaded.session.get_inputs()[0]
                dtype = _input_numpy_dtype(in_meta)
                shape = getattr(in_meta, "shape", None)
                is_nhwc = bool(
                    isinstance(shape, (list, tuple))
                    and len(shape) == 4
                    and shape[3] == 3
                    and shape[1] != 3
                )
                if style == "dinov2_224":
                    tensor = _prepare_imagenet_nchw(
                        aligned_112,
                        (224, 224),
                        dtype,
                        mean=spec.preprocess.get("mean", (0.485, 0.456, 0.406)),
                        std=spec.preprocess.get("std", (0.229, 0.224, 0.225)),
                    )
                    outs = loaded.session.run(None, {in_meta.name: tensor})
                    # Prefer explicit 2D pooler_output if present, else [CLS] token 0 from (1, N_tokens, D)
                    raw_choice = None
                    for item in outs:
                        a = np.asarray(item, dtype=np.float32)
                        if a.ndim == 2:
                            raw_choice = a[0]
                            break
                    if raw_choice is None:
                        a0 = np.asarray(outs[0], dtype=np.float32)
                        raw_choice = a0[0, 0] if a0.ndim == 3 else a0.reshape(-1)
                    vec = np.nan_to_num(raw_choice.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
                elif style == "sface_bgr_255":
                    # OpenCV SFace expects raw 0..255 BGR 112x112 float32
                    bgr = aligned_112[:, :, ::-1].astype(np.float32)
                    arr = bgr[None, ...] if is_nhwc else bgr.transpose(2, 0, 1)[None, ...]
                    tensor = np.ascontiguousarray(arr.astype(dtype))
                    out_raw = np.asarray(loaded.session.run(None, {in_meta.name: tensor})[0], dtype=np.float32)
                    vec = np.nan_to_num(out_raw.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
                else:
                    norm_rgb = (aligned_112.astype(np.float32) - 127.5) / 128.0
                    arr = norm_rgb[None, ...] if is_nhwc else norm_rgb.transpose(2, 0, 1)[None, ...]
                    tensor = np.ascontiguousarray(arr.astype(dtype))
                    out_raw = np.asarray(loaded.session.run(None, {in_meta.name: tensor})[0], dtype=np.float32)
                    vec = np.nan_to_num(out_raw.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-6:
                    vec = vec / nrm
                return np.ascontiguousarray(vec, dtype=np.float32)

            res = self.manager.pool.run_with_oom_guard(
                candidates,
                _run_face_embed,
                providers=self._providers(),
                initial_tile_size=snap.active_profile.tile_size,
            )
            if res is not None and float(np.linalg.norm(res.value)) > 0.5:
                self.manager.map_cache.put(sha, "face_embed", res.model_id, {"embedding": res.value}, "v1")
                return res.value, res.model_id

        # Commercial-safe fallback: use SigLIP 2 (`culling_iq`) on the 5-point aligned face crop!
        siglip_res = self.predict_culling_embedding(aligned_112, source_sha256=f"face112:{sha}")
        if siglip_res is not None and float(np.linalg.norm(siglip_res.embedding)) > 0.5:
            return siglip_res.embedding, f"siglip2-face:{siglip_res.model_id}"
        return None

    def synthesize_foundation_face_parsing(
        self,
        crop_rgb: RGBImage,
        local_landmarks: NDArray[np.float32],
        skin_mask: NDArray[np.uint8],
    ) -> FaceParsingMaps | None:
        """Synthesize Apache-2.0 FaceParsingMaps using neural `MediaPipeHairSegmenter` + 478 mesh topology.

        Used in default commercial-only mode when CelebAMask-HQ `face_parsing` weights are disabled,
        eliminating blind color-threshold hair/lip/brow guessing.
        """
        if crop_rgb.size == 0 or len(local_landmarks) < 468:
            return None
        hair_prob = self._get_hair_segmenter().predict_hair_matte(crop_rgb)
        if hair_prob is None:
            return None

        h, w = crop_rgb.shape[:2]
        z_map = np.zeros((h, w), dtype=np.float32)
        pts_i32 = np.rint(local_landmarks).astype(np.int32)

        def _poly(indices: Sequence[int], *, hull: bool = False) -> FloatMap:
            canvas = np.zeros((h, w), dtype=np.uint8)
            valid = [i for i in indices if 0 <= i < len(pts_i32)]
            if len(valid) >= 3:
                arr = pts_i32[valid]
                if hull:
                    arr = cv2.convexHull(arr).reshape(-1, 2)
                cv2.fillPoly(canvas, [arr], 255, lineType=cv2.LINE_AA)
            return (canvas.astype(np.float32) / 255.0).astype(np.float32)

        outer_lip = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
        inner_lip = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
        r_brow = (46, 53, 52, 65, 55, 107, 66, 105, 63, 70)
        l_brow = (276, 283, 282, 295, 285, 336, 296, 334, 293, 300)
        r_eye = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
        l_eye = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)

        lips_only = np.clip(_poly(outer_lip) - _poly(inner_lip), 0.0, 1.0)
        mouth_all = _poly(outer_lip)
        brows = np.clip(_poly(r_brow) + _poly(l_brow), 0.0, 1.0)
        eyes = np.clip(_poly(r_eye) + _poly(l_eye), 0.0, 1.0)

        sig = max(0.7, min(h, w) * 0.003)
        lips_soft = cv2.GaussianBlur(lips_only, (0, 0), sig)
        brows_soft = cv2.GaussianBlur(brows, (0, 0), sig * 1.2)
        eyes_soft = cv2.GaussianBlur(eyes, (0, 0), sig)
        lips_and_brows = np.clip(np.maximum(cv2.GaussianBlur(mouth_all, (0, 0), sig), brows_soft), 0.0, 1.0)
        skin_f = np.clip(
            (skin_mask.astype(np.float32) / 255.0) * (1.0 - hair_prob * 0.92) * (1.0 - lips_and_brows * 0.90),
            0.0,
            1.0,
        ).astype(np.float32)

        classes = np.zeros((h, w), dtype=np.uint8)
        classes[skin_f > 0.40] = 1
        classes[eyes_soft > 0.45] = 4
        classes[brows_soft > 0.45] = 6
        classes[lips_soft > 0.45] = 11
        classes[hair_prob > 0.48] = 13

        return FaceParsingMaps(
            classes_19=classes,
            skin=skin_f,
            eyeglass_region=z_map,
            eyeglass_frame=z_map,
            hair=hair_prob,
            makeup_protect=np.clip(np.maximum(lips_and_brows, eyes_soft * 0.72), 0.0, 1.0).astype(np.float32),
            lips_and_brows=lips_and_brows.astype(np.float32),
            earrings=z_map,
            neck=z_map,
            neck_jewelry=z_map,
            clothing=z_map,
            hat=z_map,
            model_id="mediapipe-hair+facemesh-478",
            eyes=eyes_soft.astype(np.float32),
            ears=z_map,
            lips=lips_soft.astype(np.float32),
            eyebrows=brows_soft.astype(np.float32),
        )

    def refine_body_pose_rtmpose(
        self,
        image: RGBImage,
        bounds: tuple[int, int, int, int],
        base_points_33: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Refine MediaPipe 33-point BodyPose joints via `body_pose` ONNX (`vitpose-base-fp16` / `rtmpose-m-wholebody`)."""
        candidates = self.manager.resolve_slot_candidates("body_pose")
        if not candidates or base_points_33.shape != (33, 3):
            return base_points_33

        h, w = image.shape[:2]
        x0, y0, x1, y1 = bounds
        bw, bh = max(16, x1 - x0), max(16, y1 - y0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        def _run_pose_model(loaded: LoadedSession, _tile: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
            spec = self.manager.catalog.get(loaded.model_id)
            raw_hw = spec.preprocess.get("input_hw", [384, 288]) if spec is not None else [384, 288]
            in_h, in_w = int(raw_hw[0]), int(raw_hw[1])
            box_h = max(bh * 1.25, bw * 1.25 * (in_h / float(in_w)))
            box_w = box_h * (in_w / float(in_h))
            src_tri = np.array(
                [
                    [cx - 0.5 * box_w, cy - 0.5 * box_h],
                    [cx + 0.5 * box_w, cy - 0.5 * box_h],
                    [cx - 0.5 * box_w, cy + 0.5 * box_h],
                ],
                dtype=np.float32,
            )
            dst_tri = np.array([[0.0, 0.0], [float(in_w), 0.0], [0.0, float(in_h)]], dtype=np.float32)
            affine = cv2.getAffineTransform(src_tri, dst_tri)
            inv_affine = cv2.getAffineTransform(dst_tri, src_tri)
            crop = cv2.warpAffine(image, affine, (in_w, in_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

            in_meta = loaded.session.get_inputs()[0]
            dtype = _input_numpy_dtype(in_meta)
            tensor = _prepare_imagenet_nchw(
                crop,
                (in_h, in_w),
                dtype,
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            )
            outs = loaded.session.run(None, {in_meta.name: tensor})
            out0 = np.asarray(outs[0], dtype=np.float32)

            # Case A: ViTPose 2D spatial heatmaps `(1, K, Hm, Wm)` -> DarkPose quarter-pixel sub-pixel decode
            if len(outs) == 1 or out0.ndim == 4:
                hm = out0[0] if out0.ndim == 4 else out0
                k_joints, hm_h, hm_w = hm.shape
                flat = hm.reshape(k_joints, -1)
                max_idx = np.argmax(flat, axis=-1)
                conf = np.max(flat, axis=-1)
                # Sigmoid normalize if raw unbounded logits
                if float(conf.max()) > 1.5 or float(conf.min()) < -0.5:
                    conf = 1.0 / (1.0 + np.exp(-np.clip(conf, -20.0, 20.0)))
                hy = (max_idx // hm_w).astype(np.int32)
                hx = (max_idx % hm_w).astype(np.int32)
                px = hx.astype(np.float32)
                py = hy.astype(np.float32)
                for j in range(k_joints):
                    ix, iy = int(hx[j]), int(hy[j])
                    if 0 < ix < hm_w - 1:
                        px[j] += 0.25 * float(np.sign(hm[j, iy, ix + 1] - hm[j, iy, ix - 1]))
                    if 0 < iy < hm_h - 1:
                        py[j] += 0.25 * float(np.sign(hm[j, iy + 1, ix] - hm[j, iy - 1, ix]))
                px = (px + 0.5) * (float(in_w) / float(max(1, hm_w)))
                py = (py + 0.5) * (float(in_h) / float(max(1, hm_h)))
                pts_crop = np.stack([px, py, np.ones_like(px)], axis=-1)
                pts_img = (pts_crop @ inv_affine.T).astype(np.float32)
                return pts_img, conf.astype(np.float32)

            # Case B: RTMPose SimCC 1D coordinate distributions `(1, K, W*2)` & `(1, K, H*2)`
            simcc_x = out0[0] if out0.ndim == 3 else out0
            simcc_y = np.asarray(outs[1], dtype=np.float32)
            if simcc_y.ndim == 3:
                simcc_y = simcc_y[0]
            split_x = max(1.0, float(simcc_x.shape[-1]) / float(in_w))
            split_y = max(1.0, float(simcc_y.shape[-1]) / float(in_h))
            px = np.argmax(simcc_x, axis=-1).astype(np.float32) / split_x
            py = np.argmax(simcc_y, axis=-1).astype(np.float32) / split_y
            conf = np.minimum(np.max(simcc_x, axis=-1), np.max(simcc_y, axis=-1))
            pts_crop = np.stack([px, py, np.ones_like(px)], axis=-1)
            pts_img = (pts_crop @ inv_affine.T).astype(np.float32)
            return pts_img, conf.astype(np.float32)

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_pose_model,
            providers=self._providers(),
            initial_tile_size=self.manager.snapshot.active_profile.tile_size,
        )
        if res is None:
            return base_points_33

        pts_133, conf_133 = res.value
        refined = base_points_33.copy()
        # COCO-WholeBody index -> MediaPipe 33-point index mapping
        coco_to_mp33 = {
            0: 0,
            5: 11,
            6: 12,
            7: 13,
            8: 14,
            9: 15,
            10: 16,
            11: 23,
            12: 24,
            13: 25,
            14: 26,
            15: 27,
            16: 28,
            17: 31,
            19: 29,
            20: 32,
            22: 30,
        }
        for c_idx, mp_idx in coco_to_mp33.items():
            if c_idx < len(pts_133) and float(conf_133[c_idx]) >= 0.35:
                rx, ry = float(pts_133[c_idx, 0]), float(pts_133[c_idx, 1])
                if 0.0 <= rx < float(w) and 0.0 <= ry < float(h):
                    # Smooth 75% RTMPose / 25% BlazePose blend when confidence is high
                    refined[mp_idx, 0] = 0.75 * rx + 0.25 * refined[mp_idx, 0]
                    refined[mp_idx, 1] = 0.75 * ry + 0.25 * refined[mp_idx, 1]
                    refined[mp_idx, 2] = max(float(refined[mp_idx, 2]), min(1.0, float(conf_133[c_idx])))
        return refined

    def precompute_image_assets(
        self,
        image: RGBImage,
        faces: Sequence[AnalyzedFace],
        *,
        source_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Synchronously (or via asyncio.to_thread) warm matte, depth, human/scene & face parsing caches."""
        sha = source_sha256 or compute_array_sha256(image)
        computed: dict[str, Any] = {"source_sha256": sha}
        matte_res = self.predict_matte(image, source_sha256=sha)
        if matte_res is not None:
            computed["matte_model"] = matte_res[1]
        depth_res = self.predict_depth(image, source_sha256=sha)
        if depth_res is not None:
            computed["depth_model"] = depth_res[1]
        human_res = self.predict_human_parsing(image, source_sha256=sha)
        if human_res is not None:
            computed["human_parsing_model"] = human_res.model_id
        scene_res = self.predict_scene_parsing(image, source_sha256=sha)
        if scene_res is not None:
            computed["scene_parsing_model"] = scene_res.model_id
        parsed_count = 0
        for face in faces:
            x0, y0, x1, y1 = self.face_parsing_crop_bounds(face, image.shape)
            if x1 > x0 and y1 > y0 and self.predict_face_parsing_for_crop(image[y0:y1, x0:x1]) is not None:
                parsed_count += 1
        computed["parsed_faces"] = parsed_count
        return computed
