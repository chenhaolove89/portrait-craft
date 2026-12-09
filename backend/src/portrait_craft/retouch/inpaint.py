"""Texture-preserving local inpainting with optional ONNX LaMa runtime hook."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import Mask, RGBImage

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite


def _healthy_ring(mask: Mask, radius: int, valid_mask: Mask | None = None) -> Mask:
    dilate_r = max(3, min(18, radius + 3))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_r * 2 + 1, dilate_r * 2 + 1))
    ring = cv2.subtract(cv2.dilate(mask, kernel), mask)
    if valid_mask is not None:
        ring = cv2.bitwise_and(ring, (valid_mask > 127).astype(np.uint8) * 255)
    return ring


def texture_preserving_inpaint(
    image: RGBImage,
    mask: Mask,
    radius: float,
    *,
    reference_mask: Mask | None = None,
    preserve_grain: float = 0.85,
) -> RGBImage:
    """Inpaint a masked region while reconstructing matched high-frequency skin grain.

    On flat or noise-free surfaces (e.g. uniform patches), the surrounding ring's
    high-frequency energy is near zero so no artificial noise is injected.
    """
    binary = (mask > 0).astype(np.uint8) * 255
    if not np.any(binary):
        return image.copy()

    inpaint_radius = float(np.clip(radius, 2.0, 14.0))
    base_fill = cv2.inpaint(image, binary, inpaint_radius, cv2.INPAINT_TELEA)
    if preserve_grain <= 0.0:
        return base_fill

    ring = _healthy_ring(binary, int(round(inpaint_radius)), reference_mask)
    ring_pixels = ring > 0
    if int(np.count_nonzero(ring_pixels)) < 16:
        return base_fill

    src_f = image.astype(np.float32)
    fill_f = base_fill.astype(np.float32)
    grain_sigma = float(np.clip(inpaint_radius * 0.24, 0.9, 2.2))
    src_luma = cv2.cvtColor(src_f, cv2.COLOR_RGB2GRAY)
    low_luma = cv2.GaussianBlur(src_luma, (0, 0), grain_sigma)
    high_luma = src_luma - low_luma

    ring_high = high_luma[ring_pixels]
    ring_std = float(np.std(ring_high))
    if ring_std < 0.35:
        return base_fill

    # Deterministic per-mask grain synthesis band-limited to the surrounding pore scale.
    ys, xs = np.nonzero(binary)
    seed = int(xs.mean() * 31 + ys.mean() * 97 + binary.size) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(src_luma.shape, dtype=np.float32)
    fine = cv2.GaussianBlur(noise, (0, 0), max(0.55, grain_sigma * 0.45))
    coarse = cv2.GaussianBlur(fine, (0, 0), grain_sigma * 1.45)
    band_grain = fine - coarse
    band_std = float(np.std(band_grain[binary > 0]))
    if band_std < 1e-5:
        return base_fill

    # Match surrounding pore amplitude conservatively so repaired regions keep crisp texture.
    target_amp = min(ring_std * preserve_grain, 9.0)
    grain_delta = (band_grain / band_std) * target_amp
    soft_interior = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (0, 0), 0.7)
    soft_interior *= (binary > 0).astype(np.float32)
    reconstructed = fill_f + (grain_delta * soft_interior)[:, :, None]
    out = image.copy()
    hole = binary > 0
    out[hole] = np.rint(np.clip(reconstructed[hole], 0.0, 255.0)).astype(np.uint8)
    return out


class OptionalOnnxLamaInpainter:
    """Optional local LaMa / MI-GAN ONNX runner backed by v4 ModelPool or manifest hook."""

    def __init__(
        self,
        manifest_path: Path | None = None,
        *,
        vision_suite: HeavyAIVisionSuite | None = None,
    ) -> None:
        self.manifest_path = manifest_path
        self._vision_suite = vision_suite
        self._session: Any | None = None
        self._input_size: int = 512
        self._lock = threading.Lock()
        self._checked = False
        self._available = False

    def _load_manifest(self) -> Path | None:
        if self.manifest_path is None or not self.manifest_path.is_file():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        model_rel = data.get("model_path")
        if not isinstance(model_rel, str) or not model_rel:
            return None
        candidate = Path(model_rel)
        if not candidate.is_absolute():
            candidate = (self.manifest_path.parent / candidate).resolve()
        if not candidate.is_file():
            return None
        size = data.get("input_size", 512)
        if isinstance(size, int) and 128 <= size <= 2048:
            self._input_size = size
        return candidate

    @property
    def available(self) -> bool:
        if self._vision_suite is not None and self._vision_suite.manager.resolve_slot_candidates("inpaint"):
            return True
        with self._lock:
            if self._checked:
                return self._available
            self._checked = True
            model_path = self._load_manifest()
            if model_path is None:
                return False
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]

                providers = ort.get_available_providers()
                selected = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in providers]
                self._session = ort.InferenceSession(str(model_path), providers=selected or None)
                self._available = True
            except Exception:
                self._session = None
                self._available = False
            return self._available

    @property
    def active_model_id(self) -> str | None:
        if self._vision_suite is not None:
            candidates = self._vision_suite.manager.resolve_slot_candidates("inpaint")
            if candidates:
                return candidates[0][0].id
        return "onnx-lama-hook" if self._available else None

    def inpaint(
        self,
        image: RGBImage,
        mask: Mask,
        radius: float,
        *,
        reference_mask: Mask | None = None,
        engine_mode: Literal["auto", "ai", "cv"] = "auto",
    ) -> RGBImage:
        """Run v4 LaMa/MI-GAN ONNX for structural holes; keep tiny pores/blemishes at native resolution."""
        use_ai = engine_mode == "ai"
        if engine_mode == "auto" and self._vision_suite is not None:
            # Tiny dot blemishes (< 24px max span) on high-res portraits are sharper and 100x faster
            # with native-resolution pore-preserving inpaint than downsampling the whole face to 512px LaMa.
            h, w = image.shape[:2]
            if max(h, w) <= 640 or radius >= 12.0:
                use_ai = True
            else:
                cnt, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
                max_span = 0
                for lbl in range(1, cnt):
                    max_span = max(
                        max_span,
                        int(stats[lbl, cv2.CC_STAT_WIDTH]),
                        int(stats[lbl, cv2.CC_STAT_HEIGHT]),
                    )
                use_ai = max_span >= 28
        if use_ai and self._vision_suite is not None:
            result = self._vision_suite.inpaint_roi(image, mask, engine_mode=engine_mode)
            if result is not None:
                return result[0]
        if engine_mode == "cv" or not use_ai or not self.available or self._session is None:
            return texture_preserving_inpaint(
                image, mask, radius, reference_mask=reference_mask,
            )
        height, width = image.shape[:2]
        size = self._input_size
        resized_img = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize((mask > 0).astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST)
        img_tensor: NDArray[np.float32] = (
            resized_img.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
        )
        mask_tensor: NDArray[np.float32] = (
            (resized_mask > 0).astype(np.float32)[None, None, ...]
        )
        inputs = self._session.get_inputs()
        feed = {inputs[0].name: img_tensor, inputs[1].name: mask_tensor}
        with self._lock:
            pred = self._session.run(None, feed)[0][0]
        if pred.max() <= 1.5:
            pred = pred * 255.0
        pred_rgb = np.rint(np.clip(pred.transpose(1, 2, 0), 0.0, 255.0)).astype(np.uint8)
        restored = cv2.resize(pred_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        out = image.copy()
        hole = mask > 0
        out[hole] = restored[hole]
        return out
