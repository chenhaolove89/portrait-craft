"""v4.1 Heavy AI vision suite: BiRefNet matting, 19-class FaceParsing, Depth V2, and LaMa inpainting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.ai_runtime.cache import compute_array_sha256
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.manifest import ModelSpec
from portrait_craft.ai_runtime.pool import LoadedSession
from portrait_craft.retouch.face import AnalyzedFace, Mask, RGBImage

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


def _softmax_logits(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp = np.exp(np.clip(shifted, -30.0, 30.0))
    return (exp / np.maximum(np.sum(exp, axis=0, keepdims=True), 1e-6)).astype(np.float32)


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

    probs_small = _softmax_logits(logits)
    src_map = _BISENET_IDS if scheme == "celeba_bisenet" else _SEGFORMER_IDS

    canonical_probs = np.empty((19, h, w), dtype=np.float32)
    for out_idx, cname in enumerate(_CANONICAL_CLASS_ORDER):
        src_idx = src_map[cname]
        canonical_probs[out_idx] = cv2.resize(
            probs_small[src_idx],
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

    classes_19 = np.argmax(canonical_probs, axis=0).astype(np.uint8)
    skin = np.clip(canonical_probs[1] + canonical_probs[2] * 0.85, 0.0, 1.0).astype(np.float32)
    eye_g = np.clip(canonical_probs[3], 0.0, 1.0).astype(np.float32)
    eyes = np.clip(canonical_probs[4] + canonical_probs[5], 0.0, 1.0).astype(np.float32)
    brows = np.clip(canonical_probs[6] + canonical_probs[7], 0.0, 1.0).astype(np.float32)
    mouth_lips = np.clip(
        canonical_probs[10] + canonical_probs[11] + canonical_probs[12], 0.0, 1.0,
    ).astype(np.float32)
    hair = np.clip(canonical_probs[13], 0.0, 1.0).astype(np.float32)
    hat = np.clip(canonical_probs[14], 0.0, 1.0).astype(np.float32)
    earrings = np.clip(canonical_probs[15], 0.0, 1.0).astype(np.float32)
    neck_jewelry = np.clip(canonical_probs[16], 0.0, 1.0).astype(np.float32)
    neck = np.clip(canonical_probs[17], 0.0, 1.0).astype(np.float32)
    clothing = np.clip(canonical_probs[18], 0.0, 1.0).astype(np.float32)

    # Separate opaque eyeglass frames from transparent lens skin so rims are strictly protected
    # against bleed without locking under-eye skin inside clear lenses.
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    edge = np.hypot(gx, gy)
    region_mask = eye_g > 0.28
    eyeglass_frame = np.zeros((h, w), dtype=np.float32)
    if np.any(region_mask):
        local_l_med = float(np.median(gray[skin > 0.45])) if np.any(skin > 0.45) else float(np.median(gray))
        dark_rim = np.clip((local_l_med - gray - 18.0) / 48.0, 0.0, 1.0)
        edge_rim = np.clip((edge - 7.5) / 18.0, 0.0, 1.0)
        raw_frame = np.maximum(dark_rim, edge_rim) * np.clip((eye_g - 0.20) / 0.45, 0.0, 1.0)
        eyeglass_frame = cv2.GaussianBlur(raw_frame, (0, 0), 0.9)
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
    )


def _normalize_depth(raw_depth: NDArray[np.float32], target_hw: tuple[int, int]) -> FloatMap:
    """Normalize Depth Anything V2 relative inverse depth to [0, 1] (1=near, 0=far)."""
    arr = np.asarray(raw_depth, dtype=np.float32).squeeze()
    if arr.ndim == 3:
        arr = arr[0]
    p_low = float(np.percentile(arr, 1.0))
    p_high = float(np.percentile(arr, 99.0))
    span = max(1e-5, p_high - p_low)
    norm = np.clip((arr - p_low) / span, 0.0, 1.0).astype(np.float32)
    th, tw = target_hw
    resized = cv2.resize(norm, (tw, th), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(np.clip(resized, 0.0, 1.0), dtype=np.float32)


def _edge_refine_matte(image: RGBImage, matte: FloatMap) -> FloatMap:
    """Light edge-guided refinement preserving fine transparent hair strands."""
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        r = max(1, min(4, round(min(image.shape[:2]) / 480)))
        refined = cv2.ximgproc.guidedFilter(guide, matte, r, 1e-4)
        # Keep confident core and soft hair halos intact, suppress faint background noise.
        blended = 0.72 * matte + 0.28 * np.clip(refined, 0.0, 1.0)
        return np.ascontiguousarray(np.clip(blended, 0.0, 1.0), dtype=np.float32)
    return np.ascontiguousarray(np.clip(matte, 0.0, 1.0), dtype=np.float32)


class HeavyAIVisionSuite:
    """Unified high-level inference facade over ModelManager, ModelPool, and AssetMapCache."""

    def __init__(self, manager: ModelManager) -> None:
        self.manager = manager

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
    ) -> tuple[FloatMap, str] | None:
        candidates = self.manager.resolve_slot_candidates("matte")
        if not candidates:
            return None

        sha = source_sha256 or compute_array_sha256(image)
        primary_id = candidates[0][0].id
        cached = self.manager.map_cache.get(sha, "matte", primary_id, f"{image.shape[0]}x{image.shape[1]}")
        if cached is not None and "matte" in cached:
            return cached["matte"].astype(np.float32), primary_id

        snap = self.manager.snapshot
        h, w = image.shape[:2]

        def _run_matte(loaded: LoadedSession, tile_size: int) -> FloatMap:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            input_meta = loaded.session.get_inputs()[0]
            dtype = _input_numpy_dtype(input_meta)
            # If dynamic shape is supported, constrain by tile_size for OOM resilience
            th, tw = _resolve_hw(input_meta, min(spec.input_size, tile_size if tile_size < spec.input_size else spec.input_size))
            mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
            std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
            tensor = _prepare_imagenet_nchw(image, (th, tw), dtype, mean=mean, std=std)
            outputs = loaded.session.run(None, {input_meta.name: tensor})
            raw = np.asarray(outputs[-1], dtype=np.float32).squeeze()
            if raw.ndim == 3:
                raw = raw[-1]
            if float(raw.min()) < 0.0 or float(raw.max()) > 1.0:
                raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
            resized = cv2.resize(np.clip(raw, 0.0, 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
            return _edge_refine_matte(image, resized)

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_matte,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        matte = res.value
        self.manager.map_cache.put(sha, "matte", res.model_id, {"matte": matte}, f"{h}x{w}")
        return matte, res.model_id

    def predict_depth(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
    ) -> tuple[FloatMap, str] | None:
        candidates = self.manager.resolve_slot_candidates("depth")
        if not candidates:
            return None

        sha = source_sha256 or compute_array_sha256(image)
        primary_id = candidates[0][0].id
        h, w = image.shape[:2]
        cached = self.manager.map_cache.get(sha, "depth", primary_id, f"{h}x{w}")
        if cached is not None and "depth" in cached:
            return cached["depth"].astype(np.float32), primary_id

        snap = self.manager.snapshot

        def _run_depth(loaded: LoadedSession, tile_size: int) -> FloatMap:
            spec = self.manager.catalog.get(loaded.model_id)
            assert spec is not None
            input_meta = loaded.session.get_inputs()[0]
            dtype = _input_numpy_dtype(input_meta)
            shape = getattr(input_meta, "shape", None)
            if isinstance(shape, (list, tuple)) and len(shape) >= 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                th, tw = shape[2], shape[3]
            else:
                base = min(spec.input_size, max(392, tile_size))
                th = tw = max(280, (base // 14) * 14)
            mean = spec.preprocess.get("mean", (0.485, 0.456, 0.406))
            std = spec.preprocess.get("std", (0.229, 0.224, 0.225))
            tensor = _prepare_imagenet_nchw(image, (th, tw), dtype, mean=mean, std=std)
            outputs = loaded.session.run(None, {input_meta.name: tensor})
            return _normalize_depth(outputs[0], (h, w))

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_depth,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        depth_map = res.value
        self.manager.map_cache.put(sha, "depth", res.model_id, {"depth": depth_map}, f"{h}x{w}")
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
        cached = self.manager.map_cache.get(sha, "face_parsing", primary_id, f"{ch}x{cw}")
        if cached is not None and "logits_small" in cached:
            scheme = candidates[0][0].preprocess.get("label_scheme", "celeba_segformer")
            return _build_face_parsing_maps(
                crop_rgb, cached["logits_small"], scheme=scheme, model_id=primary_id,
            )

        snap = self.manager.snapshot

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
            sha, "face_parsing", used_spec.id, {"logits_small": logits.astype(np.float16)}, f"{ch}x{cw}",
        )
        return _build_face_parsing_maps(crop_rgb, logits, scheme=scheme, model_id=used_spec.id)

    def inpaint_roi(
        self,
        patch_rgb: RGBImage,
        mask: Mask,
        *,
        engine_mode: Literal["auto", "ai", "cv"] = "auto",
    ) -> tuple[RGBImage, str] | None:
        if engine_mode == "cv" or not np.any(mask > 0):
            return None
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
                if float(pred.max()) <= 1.5:
                    pred = pred * 255.0
                pred_rgb = np.rint(np.clip(pred.transpose(1, 2, 0), 0.0, 255.0)).astype(np.uint8)

            restored = cv2.resize(pred_rgb, (w, h), interpolation=cv2.INTER_CUBIC) if pred_rgb.shape[:2] != (h, w) else pred_rgb
            soft_mask = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (0, 0), 1.4)
            soft_mask = np.where(binary > 0, np.maximum(soft_mask, 0.85), soft_mask * 0.5)
            alpha = np.clip(soft_mask, 0.0, 1.0)[..., None]
            blended = patch_rgb.astype(np.float32) * (1.0 - alpha) + restored.astype(np.float32) * alpha
            out = patch_rgb.copy()
            active = alpha[:, :, 0] > 0.01
            out[active] = np.rint(np.clip(blended[active], 0.0, 255.0)).astype(np.uint8)
            return out

        res = self.manager.pool.run_with_oom_guard(
            candidates,
            _run_inpaint,
            providers=self._providers(),
            initial_tile_size=snap.active_profile.tile_size,
        )
        if res is None:
            return None
        return res.value, res.model_id

    def precompute_image_assets(
        self,
        image: RGBImage,
        faces: Sequence[AnalyzedFace],
        *,
        source_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Synchronously (or via asyncio.to_thread) warm matte, depth, and face parsing caches."""
        sha = source_sha256 or compute_array_sha256(image)
        computed: dict[str, Any] = {"source_sha256": sha}
        matte_res = self.predict_matte(image, source_sha256=sha)
        if matte_res is not None:
            computed["matte_model"] = matte_res[1]
        depth_res = self.predict_depth(image, source_sha256=sha)
        if depth_res is not None:
            computed["depth_model"] = depth_res[1]
        parsed_count = 0
        for face in faces:
            x0, y0, x1, y1 = self.face_parsing_crop_bounds(face, image.shape)
            if x1 > x0 and y1 > y0 and self.predict_face_parsing_for_crop(image[y0:y1, x0:x1]) is not None:
                parsed_count += 1
        computed["parsed_faces"] = parsed_count
        return computed
