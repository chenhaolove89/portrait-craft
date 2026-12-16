"""Synchronous-safe Cloud Slot Offload bridge connecting HeavyAIVisionSuite to CloudComputeProvider.

When a user connects a high-VRAM Cloud GPU Worker (e.g. Google AI Ultra Colab G4 96GB /
A100 40G & 80G / L4 24G), this bridge offloads heavy perception and restoration slots
(`matte`, `depth`, `relight`, `inpaint`, `restore`, `face_restore`) over binary PNG
transfer, while keeping 16-bit RAW decoding, 3-band pore locking, and PSD export local.
If the cloud worker is unconfigured, unreachable, or times out, every method returns `None`
so `HeavyAIVisionSuite` transparently falls back to local ONNX (e.g. RTX 2080 8GB).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from collections.abc import Coroutine
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.ai_runtime.heavy_perception import (
    _SAPIENS_APPAREL_IDS,
    _SAPIENS_BODY_SKIN_IDS,
    _SAPIENS_FACE_NECK_ID,
    _SAPIENS_FOOTWEAR_IDS,
    _SAPIENS_HAIR_ID,
    _SAPIENS_HANDS_IDS,
    _SCHP_ATR_APPAREL_IDS,
    _SCHP_ATR_BODY_SKIN_IDS,
    _SCHP_ATR_FACE_ID,
    _SCHP_ATR_FOOTWEAR_IDS,
    _SCHP_ATR_HAIR_ID,
    HumanParsingMaps,
)
from portrait_craft.compute.cloud_provider import (
    CloudCapabilities,
    CloudComputeProvider,
    CloudProviderError,
    CloudSlotModelInfo,
    CloudSlotResult,
)
from portrait_craft.retouch.face import Mask, RGBImage

_LOG = logging.getLogger(__name__)
FloatMap = NDArray[np.float32]


def _run_async_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    """Execute an async coroutine safely from synchronous worker threads or inside an active loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def _is_host_level_failure(exc: Exception) -> bool:
    """Return True for tunnel/network outages so remaining slots fail over locally immediately."""
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "failed after retries",
            "http 502",
            "http 503",
            "http 504",
            "http 401",
            "connection refused",
            "connecterror",
            "connecttimeout",
        )
    )


class CloudSlotBridge:
    """Thread-safe slot offload adapter with cooldown-guarded auto-fallback to local GPU."""

    def __init__(
        self,
        cloud_provider: CloudComputeProvider,
        *,
        enabled: bool = True,
        failure_cooldown_seconds: float = 30.0,
        require_commercial_only: bool = False,
    ) -> None:
        self.cloud = cloud_provider
        self.enabled = enabled
        self.failure_cooldown_seconds = failure_cooldown_seconds
        self.require_commercial_only = require_commercial_only
        self._lock = threading.Lock()
        self._last_failure_at: float = 0.0
        self._slot_failures: dict[str, float] = {}

    def _in_cooldown(self, slot: str | None = None) -> bool:
        now = time.monotonic()
        with self._lock:
            if self._last_failure_at > 0.0 and (now - self._last_failure_at) < self.failure_cooldown_seconds:
                return True
            if slot is not None:
                slot_failed_at = self._slot_failures.get(slot, 0.0)
                if slot_failed_at > 0.0 and (now - slot_failed_at) < self.failure_cooldown_seconds:
                    return True
        return False

    def reset_cooldown(self) -> None:
        with self._lock:
            self._last_failure_at = 0.0
            self._slot_failures.clear()

    def _get_capabilities(self) -> CloudCapabilities | None:
        if not self.enabled or not self.cloud.is_configured or self._in_cooldown():
            return None
        caps = self.cloud.cached_capabilities
        if caps is not None:
            return caps
        try:
            return _run_async_sync(self.cloud.fetch_slot_capabilities(force=True))
        except CloudProviderError as exc:
            _LOG.warning("Cloud capabilities probe failed; falling back to local GPU: %s", exc)
            with self._lock:
                self._last_failure_at = time.monotonic()
            return None

    def resolve_slot_model(
        self,
        slot: str,
        *,
        commercial_only: bool = False,
    ) -> CloudSlotModelInfo | None:
        """Return the highest-quality cloud model advertised for `slot`, honoring license policy."""
        if self._in_cooldown(slot):
            return None
        caps = self._get_capabilities()
        if caps is None:
            return None
        enforce_commercial = bool(commercial_only or self.require_commercial_only)
        if self.require_commercial_only and not caps.commercial_only:
            _LOG.warning(
                "Blocked cloud worker offload for slot '%s': remote worker does not enforce commercial_only.",
                slot,
            )
            return None
        candidates = [
            item
            for item in caps.slots
            if item.slot == slot
            and (not enforce_commercial or (item.commercial_ok and item.license_tier == "commercial_safe"))
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda s: (int(s.loaded_in_vram), s.max_input_size), reverse=True)
        return candidates[0]

    def _invoke(
        self,
        slot: str,
        image: Image.Image,
        *,
        model_id: str | None = None,
        params: dict[str, Any] | None = None,
        mask: Image.Image | None = None,
    ) -> CloudSlotResult | None:
        try:
            result = _run_async_sync(
                self.cloud.invoke_slot(
                    slot,
                    image,
                    model_id=model_id,
                    params=params,
                    mask=mask,
                )
            )
            with self._lock:
                self._slot_failures.pop(slot, None)
            return result
        except CloudProviderError as exc:
            _LOG.warning("Cloud slot '%s' failed; falling back to local GPU: %s", slot, exc)
            now = time.monotonic()
            with self._lock:
                self._slot_failures[slot] = now
                if _is_host_level_failure(exc):
                    self._last_failure_at = now
            return None

    def predict_matte(
        self,
        image: RGBImage,
        *,
        commercial_only: bool = False,
    ) -> tuple[FloatMap, str] | None:
        spec = self.resolve_slot_model("matte", commercial_only=commercial_only)
        if spec is None:
            return None
        h, w = image.shape[:2]
        res = self._invoke(
            "matte",
            Image.fromarray(image, mode="RGB"),
            model_id=spec.model_id,
            params={"input_size": spec.max_input_size},
        )
        if res is None or res.array is None:
            return None
        arr = np.asarray(res.array)
        if arr.ndim == 3:
            arr = arr[..., -1] if arr.shape[2] == 4 else arr[..., 0]
        denom = 65535.0 if arr.dtype == np.uint16 or float(arr.max()) > 255.0 else 255.0
        matte = np.clip(arr.astype(np.float32) / denom, 0.0, 1.0)
        if matte.shape[:2] != (h, w):
            matte = cv2.resize(matte, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(matte, dtype=np.float32), f"cloud:{res.model_id}"

    def predict_depth(
        self,
        image: RGBImage,
        *,
        commercial_only: bool = False,
    ) -> tuple[FloatMap, str] | None:
        spec = self.resolve_slot_model("depth", commercial_only=commercial_only)
        if spec is None:
            return None
        h, w = image.shape[:2]
        res = self._invoke(
            "depth",
            Image.fromarray(image, mode="RGB"),
            model_id=spec.model_id,
            params={"input_size": spec.max_input_size},
        )
        if res is None or res.array is None:
            return None
        arr = np.asarray(res.array, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        p_low = float(np.percentile(arr, 1.0))
        p_high = float(np.percentile(arr, 99.0))
        span = max(1e-5, p_high - p_low)
        norm = np.clip((arr - p_low) / span, 0.0, 1.0).astype(np.float32)
        if norm.shape[:2] != (h, w):
            norm = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.ascontiguousarray(np.clip(norm, 0.0, 1.0), dtype=np.float32), f"cloud:{res.model_id}"

    def predict_surface_normals(
        self,
        image: RGBImage,
        *,
        commercial_only: bool = False,
    ) -> tuple[NDArray[np.float32], str] | None:
        spec = self.resolve_slot_model("relight", commercial_only=commercial_only)
        if spec is None:
            return None
        h, w = image.shape[:2]
        res = self._invoke(
            "relight",
            Image.fromarray(image, mode="RGB"),
            model_id=spec.model_id,
            params={"input_size": spec.max_input_size},
        )
        if res is None or res.image is None:
            return None
        rgb = np.asarray(res.image.convert("RGB"), dtype=np.float32) / 255.0
        normals = rgb * 2.0 - 1.0
        if normals.shape[:2] != (h, w):
            normals = cv2.resize(normals, (w, h), interpolation=cv2.INTER_LINEAR)
        norm_len = np.sqrt(np.sum(normals * normals, axis=2, keepdims=True))
        normals = normals / np.maximum(norm_len, 1e-5)
        if float(np.median(normals[:, :, 2])) < 0.0:
            normals[:, :, 2] = -normals[:, :, 2]
        return np.ascontiguousarray(normals, dtype=np.float32), f"cloud:{res.model_id}"

    def predict_human_parsing(
        self,
        image: RGBImage,
        *,
        commercial_only: bool = False,
    ) -> HumanParsingMaps | None:
        """Offload 28-class Sapiens2 / 18-class SCHP human parsing to Cloud GPU worker."""
        spec = self.resolve_slot_model("human_parsing", commercial_only=commercial_only)
        if spec is None:
            return None
        h, w = image.shape[:2]
        res = self._invoke(
            "human_parsing",
            Image.fromarray(image, mode="RGB"),
            model_id=spec.model_id,
            params={"input_size": spec.max_input_size},
        )
        if res is None or res.array is None:
            return None
        labels = np.asarray(res.array)
        if labels.ndim == 3:
            labels = labels[..., 0]
        labels_u8 = labels.astype(np.uint8)
        if labels_u8.shape[:2] != (h, w):
            labels_u8 = cv2.resize(labels_u8, (w, h), interpolation=cv2.INTER_NEAREST)

        schema = str(res.metadata.get("schema", "sapiens_28")).lower()
        is_schp = "schp" in schema
        if is_schp:
            clothing = np.isin(labels_u8, _SCHP_ATR_APPAREL_IDS).astype(np.float32)
            footwear = np.isin(labels_u8, _SCHP_ATR_FOOTWEAR_IDS).astype(np.float32)
            hands_skin = np.zeros((h, w), dtype=np.float32)
            body_raw = np.isin(labels_u8, _SCHP_ATR_BODY_SKIN_IDS).astype(np.float32)
            face_neck_skin = (labels_u8 == _SCHP_ATR_FACE_ID).astype(np.float32)
            hair = (labels_u8 == _SCHP_ATR_HAIR_ID).astype(np.float32)
        else:
            clothing = np.isin(labels_u8, _SAPIENS_APPAREL_IDS).astype(np.float32)
            footwear = np.isin(labels_u8, _SAPIENS_FOOTWEAR_IDS).astype(np.float32)
            hands_skin = np.isin(labels_u8, _SAPIENS_HANDS_IDS).astype(np.float32)
            body_raw = np.isin(labels_u8, _SAPIENS_BODY_SKIN_IDS).astype(np.float32)
            face_neck_skin = (labels_u8 == _SAPIENS_FACE_NECK_ID).astype(np.float32)
            hair = (labels_u8 == _SAPIENS_HAIR_ID).astype(np.float32)

        person = (labels_u8 > 0).astype(np.float32)
        body_skin = np.clip(body_raw * np.clip(1.0 - (clothing + footwear), 0.0, 1.0), 0.0, 1.0).astype(
            np.float32
        )
        return HumanParsingMaps(
            clothing=np.ascontiguousarray(clothing, dtype=np.float32),
            body_skin=np.ascontiguousarray(body_skin, dtype=np.float32),
            hands_skin=np.ascontiguousarray(hands_skin, dtype=np.float32),
            face_neck_skin=np.ascontiguousarray(face_neck_skin, dtype=np.float32),
            hair=np.ascontiguousarray(hair, dtype=np.float32),
            footwear=np.ascontiguousarray(footwear, dtype=np.float32),
            person=np.ascontiguousarray(person, dtype=np.float32),
            model_id=f"cloud:{res.model_id}",
        )

    def inpaint_roi(
        self,
        patch_rgb: RGBImage,
        mask: Mask,
        *,
        commercial_only: bool = False,
    ) -> tuple[RGBImage, str] | None:
        spec = self.resolve_slot_model("inpaint", commercial_only=commercial_only)
        if spec is None:
            return None
        h, w = patch_rgb.shape[:2]
        binary = (mask > 0).astype(np.uint8) * 255
        res = self._invoke(
            "inpaint",
            Image.fromarray(patch_rgb, mode="RGB"),
            model_id=spec.model_id,
            mask=Image.fromarray(binary, mode="L"),
        )
        if res is None or res.image is None:
            return None
        out = np.asarray(res.image.convert("RGB"), dtype=np.uint8)
        if out.shape[:2] != (h, w):
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.ascontiguousarray(out, dtype=np.uint8), f"cloud:{res.model_id}"

    def restore_image(
        self,
        image_float_rgb: NDArray[np.float32],
        *,
        mode: str = "denoise",
        commercial_only: bool = False,
    ) -> tuple[NDArray[np.float32], str] | None:
        spec = self.resolve_slot_model("restore", commercial_only=commercial_only)
        if spec is None:
            return None
        h, w = image_float_rgb.shape[:2]
        u8 = np.clip(np.round(image_float_rgb * 255.0), 0, 255).astype(np.uint8)
        res = self._invoke(
            "restore",
            Image.fromarray(u8, mode="RGB"),
            model_id=spec.model_id,
            params={"mode": mode},
        )
        if res is None or res.image is None:
            return None
        out_f32 = np.asarray(res.image.convert("RGB"), dtype=np.float32) / 255.0
        if out_f32.shape[:2] != (h, w):
            out_f32 = cv2.resize(out_f32, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.ascontiguousarray(np.clip(out_f32, 0.0, 1.0), dtype=np.float32), f"cloud:{res.model_id}"

    def restore_face_crop(
        self,
        aligned_face_rgb: RGBImage,
        *,
        commercial_only: bool = False,
    ) -> tuple[RGBImage, str] | None:
        spec = self.resolve_slot_model("face_restore", commercial_only=commercial_only)
        if spec is None:
            return None
        h, w = aligned_face_rgb.shape[:2]
        res = self._invoke(
            "face_restore",
            Image.fromarray(aligned_face_rgb, mode="RGB"),
            model_id=spec.model_id,
        )
        if res is None or res.image is None:
            return None
        out = np.asarray(res.image.convert("RGB"), dtype=np.uint8)
        if out.shape[:2] != (h, w):
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.ascontiguousarray(out, dtype=np.uint8), f"cloud:{res.model_id}"
