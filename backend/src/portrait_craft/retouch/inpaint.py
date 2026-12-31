"""Texture-preserving local inpainting with optional ONNX LaMa runtime hook."""

from __future__ import annotations

import json
import math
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
    ring = cv2.dilate(mask, kernel)
    cv2.subtract(ring, mask, dst=ring)
    if valid_mask is not None:
        ring[valid_mask <= 127] = 0
    return ring


def _ring_contrast(image: RGBImage, ring: Mask, sigma: float, rows: int) -> float:
    """Read just the bands intersecting the donor ring, in row-major order."""
    contrast = np.empty(cv2.countNonZero(ring), np.float32)
    if contrast.size < 16:
        return 0.0
    pad = math.ceil(sigma * 4)
    offset = 0
    height = image.shape[0]
    for y in range(0, height, rows):
        end = min(height, y + rows)
        selected = ring[y:end] != 0
        count = np.count_nonzero(selected)
        if not count:
            continue
        top, bottom = max(0, y - pad), min(height, end + pad)
        luma = cv2.cvtColor(image[top:bottom].astype(np.float32), cv2.COLOR_RGB2GRAY)
        low = cv2.GaussianBlur(luma, (0, 0), sigma)
        span = slice(y - top, end - top)
        contrast[offset:offset + count] = luma[span][selected] - low[span][selected]
        offset += count
    return float(np.std(contrast))


def _masked_grain(
    mask: Mask, sigma: float, rng: np.random.Generator, rows: int,
) -> NDArray[np.float32]:
    """Generate the same noise field as a full raster, retaining only the holes."""
    height, width = mask.shape
    fine_sigma, coarse_sigma = max(0.55, sigma * 0.45), sigma * 1.45
    # Each blur has finite four-sigma support in OpenCV's float path.
    pad = math.ceil(4 * fine_sigma) + math.ceil(4 * coarse_sigma)
    noise = np.empty((min(height, rows + 2 * pad), width), dtype=np.float32)
    grain = np.empty(cv2.countNonZero(mask), dtype=np.float32)
    old_top = old_end = offset = 0
    for y in range(0, height, rows):
        end = min(height, y + rows)
        top, bottom = max(0, y - pad), min(height, end + pad)
        overlap = old_end - top
        if overlap:
            noise[:overlap] = noise[top - old_top:old_end - old_top]
        rng.standard_normal(dtype=np.float32, out=noise[overlap:bottom - top])
        old_top, old_end = top, bottom
        selected = mask[y:end] != 0
        count = np.count_nonzero(selected)
        if not count:
            continue
        fine = cv2.GaussianBlur(noise[:bottom - top], (0, 0), fine_sigma)
        coarse = cv2.GaussianBlur(fine, (0, 0), coarse_sigma)
        span = slice(y - top, end - top)
        grain[offset:offset + count] = fine[span][selected] - coarse[span][selected]
        offset += count
    return grain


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
    grain_sigma = float(np.clip(inpaint_radius * 0.24, 0.9, 2.2))
    rows = max(64, 256 * 1024 // max(1, binary.shape[1]))
    ring_std = _ring_contrast(image, ring, grain_sigma, rows)
    del ring
    if ring_std < 0.35:
        return base_fill

    # Deterministic per-mask grain synthesis band-limited to the surrounding pore scale.
    moments = cv2.moments(binary, binaryImage=True)
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    seed = int(cx * 31 + cy * 97 + binary.size) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    band_grain = _masked_grain(binary, grain_sigma, rng, rows)
    band_std = float(np.std(band_grain))
    if band_std < 1e-5:
        return base_fill

    # Match surrounding pore amplitude conservatively so repaired regions keep crisp texture.
    target_amp = min(ring_std * preserve_grain, 9.0)
    band_grain /= band_std
    band_grain *= target_amp
    height = binary.shape[0]
    offset = 0
    for y in range(0, height, rows):
        end = min(height, y + rows)
        hole = binary[y:end] > 0
        count = np.count_nonzero(hole)
        if not count:
            continue
        top, bottom = max(0, y - 3), min(height, end + 3)
        weight = binary[top:bottom].astype(np.float32) / 255.0
        cv2.GaussianBlur(weight, (0, 0), 0.7, dst=weight)
        delta = band_grain[offset:offset + count] * weight[y - top:end - top][hole]
        part = base_fill[y:end]
        samples = part[hole].astype(np.float32) + delta[:, None]
        part[hole] = np.rint(np.clip(samples, 0.0, 255.0)).astype(np.uint8)
        offset += count
    return base_fill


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
        if self._vision_suite is not None:
            if hasattr(self._vision_suite, "manager"):
                if self._vision_suite.manager.resolve_slot_candidates("inpaint"):
                    return True
            elif callable(getattr(self._vision_suite, "inpaint_roi", None)):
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
        if self._vision_suite is not None and hasattr(self._vision_suite, "manager"):
            candidates = self._vision_suite.manager.resolve_slot_candidates("inpaint")
            if candidates:
                return candidates[0][0].id
        return "onnx-lama-hook" if self._available else None

    @property
    def has_neural_inpainter(self) -> bool:
        """Return True when an actual ONNX neural inpainting model (LaMa / MI-GAN) is ready."""
        if self._vision_suite is not None:
            if hasattr(self._vision_suite, "manager"):
                if self._vision_suite.manager.resolve_slot_candidates("inpaint"):
                    return True
            elif callable(getattr(self._vision_suite, "inpaint_roi", None)):
                return True
        return bool(self.available and self._session is not None)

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
            if radius >= 8.0:
                use_ai = True
            else:
                # Tiny isolated pore/blemish spots stay at native resolution; medium structural
                # marks, reflections, and flyaway bands route directly to LaMa / MI-GAN ONNX.
                _, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
                dimensions = stats[1:, cv2.CC_STAT_WIDTH : cv2.CC_STAT_HEIGHT + 1]
                min_ai_span = 18 if max(image.shape[:2]) <= 640 else 22
                use_ai = dimensions.max(initial=0) >= min_ai_span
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

    def inpaint_native_tiles(
        self,
        image: RGBImage,
        mask: Mask,
        radius: float,
        *,
        reference_mask: Mask | None = None,
        clip_mask: Mask | None = None,
        tile_size: int = 512,
        max_tiles: int = 6,
    ) -> RGBImage:
        """Run 1:1 native-resolution tiled neural inpainting (LaMa / MI-GAN) without full-image downsampling.

        Clusters mask components into compact `<= tile_size` context windows, reflect-pads sub-512 crops
        to exact `tile_size x tile_size` so ZERO resize interpolation blurs surrounding pores/weave/hair,
        and blends strictly inside the feathered mask boundary. `reference_mask` is reserved solely for
        texture-preserving fallback grain sampling; pass `clip_mask` explicitly to restrict writable pixels.
        """
        binary = ((mask > 0).astype(np.uint8)) * 255
        if not np.any(binary):
            return image.copy()
        if not self.has_neural_inpainter:
            return texture_preserving_inpaint(image, binary, radius, reference_mask=reference_mask)

        h, w = image.shape[:2]
        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((binary > 0).astype(np.uint8), connectivity=8)
        if num_lbl <= 1:
            return image.copy()

        # Build initial component bounding boxes (x0, y0, x1, y1, [label_ids])
        max_cluster_span = max(96, tile_size - 96)
        clusters: list[tuple[int, int, int, int, list[int]]] = []
        for lbl in range(1, num_lbl):
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if bw <= 0 or bh <= 0:
                continue
            bx1, by1 = bx + bw, by + bh
            merged = False
            for idx, (cx0, cy0, cx1, cy1, ids) in enumerate(clusters):
                nx0, ny0 = min(cx0, bx), min(cy0, by)
                nx1, ny1 = max(cx1, bx1), max(cy1, by1)
                if (nx1 - nx0) <= max_cluster_span and (ny1 - ny0) <= max_cluster_span:
                    clusters[idx] = (nx0, ny0, nx1, ny1, [*ids, lbl])
                    merged = True
                    break
            if not merged:
                clusters.append((bx, by, bx1, by1, [lbl]))

        # Cap total neural tiles per call by greedily merging nearest clusters if needed
        while len(clusters) > max_tiles:
            best_pair = (0, 1)
            best_span = 10**9
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    nx0 = min(clusters[i][0], clusters[j][0])
                    ny0 = min(clusters[i][1], clusters[j][1])
                    nx1 = max(clusters[i][2], clusters[j][2])
                    ny1 = max(clusters[i][3], clusters[j][3])
                    sp = max(nx1 - nx0, ny1 - ny0)
                    if sp < best_span:
                        best_span = sp
                        best_pair = (i, j)
            i, j = best_pair
            ci, cj = clusters[i], clusters[j]
            clusters[i] = (
                min(ci[0], cj[0]),
                min(ci[1], cj[1]),
                max(ci[2], cj[2]),
                max(ci[3], cj[3]),
                [*ci[4], *cj[4]],
            )
            clusters.pop(j)

        work = image.copy()
        any_succeeded = False

        for cx0, cy0, cx1, cy1, lbl_ids in clusters:
            c_span = max(cx1 - cx0, cy1 - cy0)
            mid_x = (cx0 + cx1) // 2
            mid_y = (cy0 + cy1) // 2

            if c_span <= tile_size - 32:
                win_w = min(w, tile_size)
                win_h = min(h, tile_size)
                wx0 = max(0, min(w - win_w, mid_x - win_w // 2))
                wy0 = max(0, min(h - win_h, mid_y - win_h // 2))
                wx1, wy1 = wx0 + win_w, wy0 + win_h
            else:
                pad_big = max(32, c_span // 5)
                wx0 = max(0, cx0 - pad_big)
                wy0 = max(0, cy0 - pad_big)
                wx1 = min(w, cx1 + pad_big)
                wy1 = min(h, cy1 + pad_big)
                win_w, win_h = wx1 - wx0, wy1 - wy0

            sub_lbl = labels[wy0:wy1, wx0:wx1]
            sub_mask_bool = np.isin(sub_lbl, lbl_ids)
            if not np.any(sub_mask_bool):
                continue
            sub_rgb = work[wy0:wy1, wx0:wx1]
            sub_msk = sub_mask_bool.astype(np.uint8) * 255

            # Reflect-pad smaller crops to exact `tile_size x tile_size` so 512px LaMa/MI-GAN runs at 1:1 native pixels!
            pad_t = max(0, (tile_size - win_h) // 2) if win_h < tile_size and win_w <= tile_size else 0
            pad_b = max(0, tile_size - win_h - pad_t) if win_h < tile_size and win_w <= tile_size else 0
            pad_l = max(0, (tile_size - win_w) // 2) if win_w < tile_size and win_h <= tile_size else 0
            pad_r = max(0, tile_size - win_w - pad_l) if win_w < tile_size and win_h <= tile_size else 0

            if pad_t or pad_b or pad_l or pad_r:
                run_rgb = cv2.copyMakeBorder(sub_rgb, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
                run_msk = cv2.copyMakeBorder(sub_msk, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)
            else:
                run_rgb = sub_rgb
                run_msk = sub_msk

            pred_full: RGBImage | None = None
            if self._vision_suite is not None:
                try:
                    res = self._vision_suite.inpaint_roi(run_rgb, run_msk, engine_mode="ai", local_only=True)
                except TypeError:
                    res = self._vision_suite.inpaint_roi(run_rgb, run_msk, engine_mode="ai")
                if res is not None:
                    pred_full = res[0]
            if pred_full is None and self._session is not None:
                pred_full = self.inpaint(run_rgb, run_msk, radius, engine_mode="ai")
            if pred_full is None:
                continue

            pred_sub = pred_full[pad_t : pad_t + win_h, pad_l : pad_l + win_w]
            if pred_sub.shape[:2] != (win_h, win_w):
                pred_sub = cv2.resize(pred_sub, (win_w, win_h), interpolation=cv2.INTER_CUBIC)

            soft = cv2.GaussianBlur(sub_msk.astype(np.float32) / 255.0, (0, 0), 1.0)
            alpha = np.where(sub_msk > 0, np.maximum(soft, 0.90), soft * 0.45)
            if clip_mask is not None and clip_mask.shape == (h, w):
                clip_sub = clip_mask[wy0:wy1, wx0:wx1]
                alpha = np.where(clip_sub > 0, alpha, 0.0)
            active = alpha > 1e-3
            if np.any(active):
                blended = (
                    sub_rgb.astype(np.float32) * (1.0 - alpha[..., None])
                    + pred_sub.astype(np.float32) * alpha[..., None]
                )
                sub_out = sub_rgb.copy()
                sub_out[active] = np.rint(np.clip(blended[active], 0.0, 255.0)).astype(np.uint8)
                work[wy0:wy1, wx0:wx1] = sub_out
                any_succeeded = True

        if not any_succeeded:
            return texture_preserving_inpaint(image, binary, radius, reference_mask=reference_mask)
        return work
