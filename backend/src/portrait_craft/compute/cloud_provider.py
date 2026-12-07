"""Cloud compute provider using httpx.AsyncClient with env-configured credentials."""

from __future__ import annotations

import asyncio
import base64
import io
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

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


def _encode_image_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_image_b64(payload: str) -> Image.Image:
    raw = base64.b64decode(payload)
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB")


class CloudComputeProvider(ComputeProvider):
    """Remote inference client communicating over HTTPS JSON contracts."""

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

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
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
