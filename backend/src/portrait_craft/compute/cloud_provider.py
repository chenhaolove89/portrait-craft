"""Cloud compute provider using httpx.AsyncClient with env-configured credentials and Slot Offload."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from portrait_craft.ai_runtime.hardware import (
    TIER_CODE_MAP,
    HardwareTier,
    recommend_cloud_tier,
)
from portrait_craft.compute.base import ComputeProvider
from portrait_craft.core.color import read_srgb
from portrait_craft.core.models import (
    ComputeMode,
    FaceDetectionSummary,
    LayerPlan,
    PresetConfig,
    SessionToneTarget,
)


class CloudProviderError(RuntimeError):
    """Raised when a remote cloud compute request fails."""


class CloudProviderNotConfiguredError(CloudProviderError):
    """Raised when cloud compute is invoked without PORTRAIT_CRAFT_CLOUD_URL configured."""


class CloudSlotModelInfo(BaseModel):
    """Single heavy model advertised as available by a remote cloud GPU worker."""

    slot: str
    model_id: str
    name: str = ""
    precision: str = "bf16"
    license: str = ""
    license_tier: str = "personal_non_commercial"
    commercial_ok: bool = False
    loaded_in_vram: bool = False
    max_input_size: int = 2048


class CloudCapabilities(BaseModel):
    """Hardware and slot capability snapshot returned by `GET /v1/capabilities`."""

    status: str = "ready"
    gpu_name: str = "Unknown Cloud GPU"
    vram_total_mb: int = Field(default=0, ge=0)
    vram_free_mb: int = Field(default=0, ge=0)
    cloud_tier: HardwareTier = "ultra"
    tier_code: str = "T4"
    commercial_only: bool = False
    resident_mode: bool = False
    worker_version: str = "1.0"
    slots: list[CloudSlotModelInfo] = Field(default_factory=list)


@dataclass(slots=True)
class CloudSlotResult:
    """Decoded payload returned from a `POST /v1/slots/{slot}` remote inference call."""

    slot: str
    model_id: str
    output_kind: Literal["rgb", "rgba", "mask16", "depth16", "normal_rgb", "json"]
    image: Image.Image | None = None
    array: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0


def _encode_image_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_image_png_bytes(image: Image.Image, *, preserve_mode: bool = False) -> bytes:
    buf = io.BytesIO()
    target = image if preserve_mode else image.convert("RGB")
    target.save(buf, format="PNG")
    return buf.getvalue()


def _decode_image_b64(payload: str) -> Image.Image:
    raw = base64.b64decode(payload)
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB")


def _validate_cloud_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and host:
        return cleaned
    if parsed.scheme == "http" and host in {"127.0.0.1", "localhost", "::1"}:
        return cleaned
    raise ValueError("云端 Worker 地址必须使用 HTTPS（本地调试仅允许 http://127.0.0.1 或 localhost）。")


class CloudComputeProvider(ComputeProvider):
    """Remote inference client communicating over HTTPS JSON and binary Slot Offload contracts."""

    name = "cloud"
    mode = ComputeMode.CLOUD

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        *,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        raw_url = (
            base_url if base_url is not None else os.environ.get("PORTRAIT_CRAFT_CLOUD_URL", "")
        )
        self.base_url = raw_url.rstrip("/")
        self._token = (
            token if token is not None else os.environ.get("PORTRAIT_CRAFT_CLOUD_TOKEN", "")
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._injected_client = client
        self._cached_capabilities: CloudCapabilities | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    @property
    def cached_capabilities(self) -> CloudCapabilities | None:
        return self._cached_capabilities

    def configure(self, base_url: str, token: str | None = None) -> None:
        """Update remote cloud worker URL and optional Bearer token at runtime."""
        self.base_url = _validate_cloud_url(base_url)
        if token is not None:
            self._token = token.strip()
        self._cached_capabilities = None

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json, image/png"}
        if json_content:
            headers["Content-Type"] = "application/json"
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise CloudProviderNotConfiguredError(
                "Cloud compute is not configured. Set PORTRAIT_CRAFT_CLOUD_URL "
                "(and optionally PORTRAIT_CRAFT_CLOUD_TOKEN)."
            )

    async def _request(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._require_configured()
        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None

        async def _send_with(client: httpx.AsyncClient) -> dict[str, Any]:
            nonlocal last_exc
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.request(
                        method,
                        url,
                        json=json_body,
                        headers=self._headers(),
                    )
                    if response.status_code in {502, 503, 504} and attempt < self.max_retries:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
                        continue
                    response.raise_for_status()
                    data = response.json()
                    if not isinstance(data, dict):
                        raise CloudProviderError("Cloud endpoint returned non-object JSON")
                    return data
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
                        continue
                    raise CloudProviderError(f"Cloud request failed after retries: {exc}") from exc
                except httpx.HTTPStatusError as exc:
                    raise CloudProviderError(
                        f"Cloud endpoint returned HTTP {exc.response.status_code}"
                    ) from exc
            raise CloudProviderError(f"Cloud request failed: {last_exc}")

        if self._injected_client is not None:
            return await _send_with(self._injected_client)

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            return await _send_with(client)

    async def healthcheck(self) -> dict[str, Any]:
        if not self.is_configured:
            return {
                "provider": self.name,
                "mode": self.mode.value,
                "configured": False,
                "status": "unconfigured",
            }
        try:
            payload = await self._request("GET", "/v1/health")
            return {
                "provider": self.name,
                "mode": self.mode.value,
                "configured": True,
                "status": payload.get("status", "ready"),
                "remote": payload,
            }
        except CloudProviderError as exc:
            return {
                "provider": self.name,
                "mode": self.mode.value,
                "configured": True,
                "status": "unreachable",
                "error": str(exc),
            }

    async def inspect_faces(self, image_path: Path) -> FaceDetectionSummary:
        encoded = _encode_image_b64(read_srgb(image_path))
        data = await self._request(
            "POST",
            "/v1/inspect-faces",
            {"filename": image_path.name, "image_b64": encoded},
        )
        return FaceDetectionSummary(
            faces_detected=int(data.get("faces_detected", 0)),
            subject_regions=list(data.get("subject_regions", [])),
            provider=self.name,
            notes=str(data.get("notes", "cloud face inspection")),
        )

    async def retouch_portrait(
        self,
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        session_tone_targets: Sequence[SessionToneTarget] | None = None,
    ) -> tuple[Image.Image, list[LayerPlan]]:
        payload: dict[str, Any] = {
            "image_b64": _encode_image_b64(image),
            "preset": preset.model_dump(mode="json"),
            "face_summary": face_summary.model_dump(mode="json"),
        }
        if session_tone_targets:
            payload["session_tone_targets"] = [
                t.model_dump(mode="json") for t in session_tone_targets
            ]
        data = await self._request(
            "POST",
            "/v1/retouch",
            payload,
        )
        out_img = _decode_image_b64(data["image_b64"])
        raw_layers = data.get("layers", [])
        layers = [LayerPlan.model_validate(item) for item in raw_layers]
        if not layers:
            layers = [
                LayerPlan(
                    name="Cloud Retouch",
                    kind="retouch_skin",
                    blend_mode="Normal",
                    opacity=1.0,
                    notes=f"Processed by remote cloud provider ({preset.name})",
                )
            ]
        return out_img, layers

    async def color_grade(
        self,
        image: Image.Image,
        preset: PresetConfig,
    ) -> Image.Image:
        data = await self._request(
            "POST",
            "/v1/color-grade",
            {
                "image_b64": _encode_image_b64(image),
                "preset": preset.model_dump(mode="json"),
            },
        )
        return _decode_image_b64(data["image_b64"])

    async def fetch_capabilities(self, *, force: bool = False) -> CloudCapabilities:
        """Query `GET /v1/capabilities` to discover remote GPU VRAM, tier (T4-T6), and ready slots."""
        if not force and self._cached_capabilities is not None:
            return self._cached_capabilities
        raw = await self._request("GET", "/v1/capabilities")
        vram_mb = int(raw.get("vram_total_mb", 0))
        inferred_tier = recommend_cloud_tier(vram_mb) if vram_mb > 0 else raw.get("cloud_tier", "ultra")
        tier = raw.get("cloud_tier") or inferred_tier
        tier_code = raw.get("tier_code") or TIER_CODE_MAP.get(tier, "T4")
        caps = CloudCapabilities.model_validate({
            **raw,
            "cloud_tier": tier,
            "tier_code": tier_code,
        })
        self._cached_capabilities = caps
        return caps

    async def invoke_slot(
        self,
        slot: str,
        image: Image.Image,
        *,
        model_id: str | None = None,
        params: dict[str, Any] | None = None,
        mask: Image.Image | None = None,
        extra_refs: Sequence[Image.Image] = (),
    ) -> CloudSlotResult:
        """Dispatch a single heavy capability slot to the remote GPU worker via binary PNG upload.

        Local 16-bit RAW decoding, 3-band pore locking, illumination ratio fusion, ArcFace
        identity gating, and PSD assembly stay completely on the user's local machine.
        """
        self._require_configured()
        url = f"{self.base_url}/v1/slots/{slot}"
        files: list[tuple[str, tuple[str, bytes, str]]] = [
            ("image", ("input.png", _encode_image_png_bytes(image), "image/png")),
        ]
        if mask is not None:
            files.append(
                ("mask", ("mask.png", _encode_image_png_bytes(mask, preserve_mode=True), "image/png"))
            )
        for idx, ref in enumerate(extra_refs, start=1):
            files.append(
                (f"ref_{idx}", (f"ref_{idx}.png", _encode_image_png_bytes(ref), "image/png"))
            )

        form_data: dict[str, str] = {}
        if model_id:
            form_data["model_id"] = model_id
        if params:
            form_data["params_json"] = json.dumps(params, ensure_ascii=False)

        async def _send_with(client: httpx.AsyncClient) -> CloudSlotResult:
            last_exc: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.post(
                        url,
                        files=files,
                        data=form_data,
                        headers=self._headers(json_content=False),
                    )
                    if response.status_code in {502, 503, 504} and attempt < self.max_retries:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
                        continue
                    response.raise_for_status()
                    content_type = (response.headers.get("content-type") or "").lower()
                    if content_type.startswith("image/"):
                        with Image.open(io.BytesIO(response.content)) as raw_img:
                            raw_img.load()
                            out_image = raw_img.copy()
                            out_arr = np.asarray(out_image)
                        raw_kind = response.headers.get("x-slot-output-kind", "rgb")
                        valid_kinds = {"rgb", "rgba", "mask16", "depth16", "normal_rgb", "json"}
                        output_kind = raw_kind if raw_kind in valid_kinds else "rgb"
                        raw_meta = response.headers.get("x-slot-metadata")
                        meta = json.loads(raw_meta) if raw_meta else {}
                        return CloudSlotResult(
                            slot=slot,
                            model_id=response.headers.get("x-slot-model-id", model_id or slot),
                            output_kind=output_kind,  # type: ignore[arg-type]
                            image=out_image,
                            array=out_arr,
                            metadata=meta if isinstance(meta, dict) else {},
                            elapsed_ms=float(response.headers.get("x-slot-elapsed-ms", "0") or 0.0),
                        )

                    payload = response.json()
                    if not isinstance(payload, dict):
                        raise CloudProviderError("Cloud slot endpoint returned non-object JSON")
                    out_image = None
                    out_arr = None
                    if "image_b64" in payload and payload["image_b64"]:
                        raw_bytes = base64.b64decode(payload["image_b64"])
                        with Image.open(io.BytesIO(raw_bytes)) as decoded:
                            decoded.load()
                            out_image = decoded.copy()
                            out_arr = np.asarray(out_image)
                    raw_kind = str(payload.get("output_kind", "json" if out_image is None else "rgb"))
                    valid_kinds = {"rgb", "rgba", "mask16", "depth16", "normal_rgb", "json"}
                    output_kind = raw_kind if raw_kind in valid_kinds else "json"
                    return CloudSlotResult(
                        slot=slot,
                        model_id=str(payload.get("model_id", model_id or slot)),
                        output_kind=output_kind,  # type: ignore[arg-type]
                        image=out_image,
                        array=out_arr,
                        metadata=dict(payload.get("metadata", {})),
                        elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
                    )
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
                        continue
                    raise CloudProviderError(f"Cloud slot '{slot}' failed after retries: {exc}") from exc
                except httpx.HTTPStatusError as exc:
                    raise CloudProviderError(
                        f"Cloud slot '{slot}' returned HTTP {exc.response.status_code}"
                    ) from exc
            raise CloudProviderError(f"Cloud slot '{slot}' failed: {last_exc}")

        if self._injected_client is not None:
            return await _send_with(self._injected_client)

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            return await _send_with(client)
