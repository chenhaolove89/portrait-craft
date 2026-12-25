"""Optional Cloud GPU compute provider (BYO Google Cloud Run / Colab / custom HTTPS + Slot Offload)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import ipaddress
import json
import os
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from portrait_craft.ai_runtime.hardware import (
    ALL_CAPABILITY_SLOTS,
    TIER_CODE_MAP,
    CapabilitySlot,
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

CloudProviderKind = Literal["gcp_cloud_run", "gcp_gce_tunnel", "gcp_vertex", "custom"]

_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "100.100.100.200",
    }
)
_LOCAL_TUNNEL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class CloudProviderError(RuntimeError):
    """Raised when a remote cloud compute request fails."""


class CloudProviderNotConfiguredError(CloudProviderError):
    """Raised when cloud compute is invoked without an active cloud GPU endpoint."""


class CloudEndpointValidationError(ValueError):
    """Raised when a cloud compute endpoint URL violates HTTPS or SSRF safety rules."""


def validate_cloud_endpoint_url(raw_url: str) -> str:
    """Validate a BYO cloud GPU URL (HTTPS remote or localhost SSH tunnel; blocks metadata/SSRF)."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if len(cleaned) > 1024:
        raise CloudEndpointValidationError("Cloud endpoint URL exceeds 1024 characters.")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"https", "http"}:
        raise CloudEndpointValidationError("Cloud endpoint must use https:// (or http://localhost for SSH tunnels).")
    if not parsed.hostname:
        raise CloudEndpointValidationError("Cloud endpoint URL must include a hostname.")
    if parsed.username or parsed.password:
        raise CloudEndpointValidationError("Cloud endpoint URL must not embed credentials; use Bearer token.")
    if parsed.query or parsed.fragment:
        raise CloudEndpointValidationError("Cloud endpoint base URL must not contain query or fragment strings.")

    host = parsed.hostname.lower().rstrip(".")
    if host in _BLOCKED_METADATA_HOSTS:
        raise CloudEndpointValidationError(f"Blocked cloud metadata host: {host}")

    is_local_tunnel = host in _LOCAL_TUNNEL_HOSTS
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
            raise CloudEndpointValidationError(f"Blocked non-routable IP address: {host}")
        if ip_obj.is_loopback:
            is_local_tunnel = True

    if parsed.scheme == "http" and not is_local_tunnel:
        raise CloudEndpointValidationError(
            "Remote cloud GPU endpoints must use https://. Plain http:// is only allowed for localhost SSH tunnels."
        )
    return cleaned


class CloudComputeSettings(BaseModel):
    """Persisted optional BYO cloud GPU configuration (disabled by default for local-first privacy)."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    provider_kind: CloudProviderKind = "gcp_cloud_run"
    base_url: str = ""
    token: str = ""
    timeout_seconds: float = Field(default=90.0, ge=5.0, le=600.0)
    fallback_to_local: bool = True


_VALID_LICENSE_TIERS: frozenset[str] = frozenset(
    {"commercial_safe", "conditional_community", "personal_non_commercial"}
)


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

    @field_validator("license_tier", mode="before")
    @classmethod
    def _normalize_license_tier(cls, value: Any) -> str:
        text = str(value or "").strip()
        return text if text in _VALID_LICENSE_TIERS else "personal_non_commercial"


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


_HEAVY_GEN_SLOTS = frozenset(
    {
        "generative_edit",
        "generative_relight",
        "generative_retouch",
        "restore",
        "inpaint",
    }
)
_HIGH_RES_PERCEPTION_SLOTS = frozenset({"matte", "restore"})


def _downscale_for_upload(
    image: Image.Image,
    max_edge: int,
    *,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> Image.Image:
    """Downscale an image proportionally if its longest edge exceeds `max_edge`."""
    if max_edge <= 0 or max(image.size) <= max_edge:
        return image
    resized = image.copy()
    resized.thumbnail((max_edge, max_edge), resample)
    return resized


def _extract_http_error_detail(response: httpx.Response) -> str:
    """Extract a concise, actionable error message from a cloud worker HTTP error response."""
    try:
        data = response.json()
        if isinstance(data, dict):
            detail = data.get("detail") or data.get("error") or data.get("message")
            if detail:
                return str(detail).strip()[:300]
    except ValueError:
        pass
    text = (response.text or "").strip()
    if text and "<html" not in text.lower():
        return text[:200]
    return ""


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


class CloudComputeProvider(ComputeProvider):
    """Optional remote GPU inference client over HTTPS JSON and binary Slot Offload contracts."""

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
        config_path: Path | None = None,
    ) -> None:
        self._config_path = config_path
        self.provider_kind: CloudProviderKind = "gcp_cloud_run"
        self.fallback_to_local = True
        raw_url = (
            base_url if base_url is not None else os.environ.get("PORTRAIT_CRAFT_CLOUD_URL", "")
        )
        self.base_url = raw_url.strip().rstrip("/")
        self._token = (
            token if token is not None else os.environ.get("PORTRAIT_CRAFT_CLOUD_TOKEN", "")
        )
        self.enabled = bool(self.base_url)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._injected_client = client
        self._cached_capabilities: CloudCapabilities | None = None
        if base_url is None and token is None and self._config_path is not None:
            self._load_persisted_config()

    def _load_persisted_config(self) -> None:
        if self._config_path is None or not self._config_path.is_file():
            return
        try:
            raw = json.loads(self._config_path.read_text(encoding="utf-8"))
            cfg = CloudComputeSettings.model_validate(raw)
            validated_url = validate_cloud_endpoint_url(cfg.base_url) if cfg.base_url else ""
            self.enabled = bool(cfg.enabled and validated_url)
            self.provider_kind = cfg.provider_kind
            self.base_url = validated_url
            if cfg.token:
                self._token = cfg.token
            self.timeout_seconds = float(cfg.timeout_seconds)
            self.fallback_to_local = bool(cfg.fallback_to_local)
        except (OSError, ValueError):
            return

    def _save_persisted_config(self) -> None:
        if self._config_path is None:
            return
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = CloudComputeSettings(
            enabled=self.enabled,
            provider_kind=self.provider_kind,
            base_url=self.base_url,
            token=self._token,
            timeout_seconds=self.timeout_seconds,
            fallback_to_local=self.fallback_to_local,
        ).model_dump_json(indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix="cloud-cfg-", dir=str(self._config_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            with contextlib.suppress(OSError):
                os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, self._config_path)
        finally:
            if os.path.exists(tmp_name):
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)

    def configure(
        self,
        base_url: str | None = None,
        token: str | None = None,
        *,
        enabled: bool | None = None,
        provider_kind: CloudProviderKind | None = None,
        clear_token: bool = False,
        timeout_seconds: float | None = None,
        fallback_to_local: bool | None = None,
    ) -> dict[str, Any]:
        """Update BYO / Personal cloud GPU settings live and persist securely (without echoing secrets)."""
        next_url = self.base_url
        if base_url is not None:
            next_url = validate_cloud_endpoint_url(base_url)
        if enabled is None:
            next_enabled = bool(next_url) if base_url is not None else self.enabled
        else:
            next_enabled = bool(enabled)
        if next_enabled and not next_url:
            raise CloudEndpointValidationError("请先填写云端 GPU 服务地址，再开启可选云算力。")

        self.base_url = next_url
        self.enabled = next_enabled
        if provider_kind is not None:
            self.provider_kind = provider_kind
        if clear_token:
            self._token = ""
        elif token is not None:
            if token.strip():
                self._token = token.strip()
            elif not next_url:
                self._token = ""
        if timeout_seconds is not None:
            self.timeout_seconds = float(max(5.0, min(600.0, timeout_seconds)))
        if fallback_to_local is not None:
            self.fallback_to_local = bool(fallback_to_local)
        self._cached_capabilities = None
        self._save_persisted_config()
        return self.public_status()

    def public_status(self) -> dict[str, Any]:
        """Return safe UI-ready cloud compute status without leaking the Bearer token."""
        return {
            "enabled": self.enabled,
            "configured": self.is_configured,
            "provider_kind": self.provider_kind,
            "base_url": self.base_url,
            "has_token": bool(self._token),
            "timeout_seconds": self.timeout_seconds,
            "fallback_to_local": self.fallback_to_local,
        }

    @property
    def is_configured(self) -> bool:
        return bool(self.enabled and self.base_url)

    @property
    def cached_capabilities(self) -> CloudCapabilities | None:
        return self._cached_capabilities

    def _headers(
        self,
        token_override: str | None = None,
        *,
        json_content: bool = True,
    ) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json, image/png"}
        if json_content:
            headers["Content-Type"] = "application/json"
        tok = self._token if token_override is None else token_override
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        return headers

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise CloudProviderNotConfiguredError(
                "Optional cloud GPU compute is disabled or not configured. "
                "Local GPU execution remains active, or configure a BYO cloud GPU endpoint."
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
                except httpx.ReadTimeout as exc:
                    raise CloudProviderError(
                        f"Cloud request timed out waiting for GPU response: {exc}"
                    ) from exc
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
                        continue
                    raise CloudProviderError(f"Cloud request failed after retries: {exc}") from exc
                except httpx.HTTPStatusError as exc:
                    detail = _extract_http_error_detail(exc.response)
                    suffix = f": {detail}" if detail else ""
                    raise CloudProviderError(
                        f"Cloud endpoint returned HTTP {exc.response.status_code}{suffix}"
                    ) from exc
            raise CloudProviderError(f"Cloud request failed: {last_exc}")

        if self._injected_client is not None:
            return await _send_with(self._injected_client)

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            return await _send_with(client)

    async def test_connection(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> dict[str, Any]:
        """Probe `/v1/health` on the saved or draft cloud GPU endpoint without altering local mode."""
        target_url = validate_cloud_endpoint_url(base_url) if base_url is not None else self.base_url
        if not target_url:
            raise CloudEndpointValidationError("请先输入云端 GPU 服务地址（如 Google Cloud Run HTTPS URL）。")
        tok = token.strip() if token is not None and token.strip() else self._token
        started = time.perf_counter()
        try:
            if self._injected_client is not None:
                resp = await self._injected_client.get(
                    f"{target_url}/v1/health",
                    headers=self._headers(tok),
                )
            else:
                async with httpx.AsyncClient(timeout=max(3.0, min(60.0, timeout_seconds))) as client:
                    resp = await client.get(
                        f"{target_url}/v1/health",
                        headers=self._headers(tok),
                    )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise CloudProviderError("Cloud healthcheck returned non-object JSON")
            return {
                "ok": True,
                "status": str(payload.get("status", "ready")),
                "latency_ms": latency_ms,
                "remote": payload,
                "error": None,
            }
        except (httpx.HTTPError, ValueError, CloudProviderError) as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            return {
                "ok": False,
                "status": "unreachable",
                "latency_ms": latency_ms,
                "remote": None,
                "error": str(exc),
            }

    async def healthcheck(self) -> dict[str, Any]:
        if not self.is_configured:
            return {
                "provider": self.name,
                "mode": self.mode.value,
                "configured": False,
                "enabled": self.enabled,
                "provider_kind": self.provider_kind,
                "status": "unconfigured",
            }
        try:
            payload = await self._request("GET", "/v1/health")
            return {
                "provider": self.name,
                "mode": self.mode.value,
                "configured": True,
                "enabled": self.enabled,
                "provider_kind": self.provider_kind,
                "status": payload.get("status", "ready"),
                "remote": payload,
            }
        except CloudProviderError as exc:
            return {
                "provider": self.name,
                "mode": self.mode.value,
                "configured": True,
                "enabled": self.enabled,
                "provider_kind": self.provider_kind,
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

    def clear_cached_capabilities(self) -> None:
        """Invalidate any cached remote GPU capabilities (e.g., after a failed health probe)."""
        self._cached_capabilities = None

    async def fetch_slot_capabilities(self, *, force: bool = False) -> CloudCapabilities:
        """Query `GET /v1/capabilities` to discover remote GPU VRAM, tier (T4-T6), and ready slots."""
        if not force and self._cached_capabilities is not None:
            return self._cached_capabilities
        try:
            raw = await self._request("GET", "/v1/capabilities")
        except CloudProviderError:
            self._cached_capabilities = None
            raise
        vram_mb = int(raw.get("vram_total_mb", 0))
        inferred_tier = (
            recommend_cloud_tier(vram_mb)[0] if vram_mb > 0 else raw.get("cloud_tier", "ultra")
        )
        tier = raw.get("cloud_tier") or inferred_tier
        tier_code = raw.get("tier_code") or TIER_CODE_MAP.get(tier, "T4")
        caps = CloudCapabilities.model_validate({
            **raw,
            "cloud_tier": tier,
            "tier_code": tier_code,
        })
        self._cached_capabilities = caps
        return caps

    async def unload_models(self, model_id: str | None = None) -> dict[str, Any]:
        """Request the remote cloud worker to evict cached models from VRAM via `POST /v1/unload`."""
        body: dict[str, Any] = {}
        if model_id:
            body["model_id"] = model_id
        result = await self._request("POST", "/v1/unload", body)
        self._cached_capabilities = None
        return result

    async def invoke_slot(
        self,
        slot: str,
        image: Image.Image,
        *,
        model_id: str | None = None,
        params: dict[str, Any] | None = None,
        mask: Image.Image | None = None,
        extra_refs: Sequence[Image.Image] = (),
        max_upload_edge: int | None = None,
    ) -> CloudSlotResult:
        """Dispatch a single heavy capability slot to the remote GPU worker via binary PNG upload.

        Local 16-bit RAW decoding, 3-band pore locking, illumination ratio fusion, ArcFace
        identity gating, and PSD assembly stay completely on the user's local machine.
        Oversized source photos (e.g. 45-60MP camera RAWs) are downscaled proportionally
        before upload to stay comfortably within Cloudflare Tunnel's 100 MB payload limit
        while keeping native full-resolution fusion local.
        """
        self._require_configured()
        url = f"{self.base_url}/v1/slots/{slot}"

        if max_upload_edge is None:
            raw_input_size = params.get("input_size") if params else None
            if isinstance(raw_input_size, (int, float)) and raw_input_size > 0:
                eff_max_edge = max(1024, min(4096, int(raw_input_size)))
            elif slot in _HIGH_RES_PERCEPTION_SLOTS:
                eff_max_edge = 3072
            else:
                eff_max_edge = 2048
        else:
            eff_max_edge = int(max_upload_edge)

        upload_image = _downscale_for_upload(image, eff_max_edge)
        upload_mask = mask
        if upload_mask is not None and upload_image.size != image.size:
            upload_mask = upload_mask.resize(upload_image.size, Image.Resampling.BILINEAR)

        ref_max_edge = min(eff_max_edge, 2048) if eff_max_edge > 0 else 0
        files: list[tuple[str, tuple[str, bytes, str]]] = [
            ("image", ("input.png", _encode_image_png_bytes(upload_image), "image/png")),
        ]
        if upload_mask is not None:
            files.append(
                (
                    "mask",
                    ("mask.png", _encode_image_png_bytes(upload_mask, preserve_mode=True), "image/png"),
                )
            )
        for idx, ref in enumerate(extra_refs, start=1):
            upload_ref = _downscale_for_upload(ref, ref_max_edge)
            files.append(
                (f"ref_{idx}", (f"ref_{idx}.png", _encode_image_png_bytes(upload_ref), "image/png"))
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
                        meta: Any = {}
                        if raw_meta:
                            with contextlib.suppress(ValueError):
                                meta = json.loads(raw_meta)
                        elapsed_val = 0.0
                        with contextlib.suppress(ValueError):
                            elapsed_val = float(response.headers.get("x-slot-elapsed-ms", "0") or 0.0)
                        return CloudSlotResult(
                            slot=slot,
                            model_id=response.headers.get("x-slot-model-id", model_id or slot),
                            output_kind=output_kind,  # type: ignore[arg-type]
                            image=out_image,
                            array=out_arr,
                            metadata=meta if isinstance(meta, dict) else {},
                            elapsed_ms=elapsed_val,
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
                except httpx.ReadTimeout as exc:
                    raise CloudProviderError(
                        f"Cloud slot '{slot}' timed out waiting for GPU inference: {exc}"
                    ) from exc
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
                        continue
                    raise CloudProviderError(f"Cloud slot '{slot}' failed after retries: {exc}") from exc
                except httpx.HTTPStatusError as exc:
                    detail = _extract_http_error_detail(exc.response)
                    suffix = f": {detail}" if detail else ""
                    raise CloudProviderError(
                        f"Cloud slot '{slot}' returned HTTP {exc.response.status_code}{suffix}"
                    ) from exc
            raise CloudProviderError(f"Cloud slot '{slot}' failed: {last_exc}")

        if self._injected_client is not None:
            return await _send_with(self._injected_client)

        read_timeout = max(
            self.timeout_seconds,
            300.0 if slot in _HEAVY_GEN_SLOTS else 120.0,
        )
        split_timeout = httpx.Timeout(
            connect=15.0,
            read=read_timeout,
            write=60.0,
            pool=15.0,
        )
        async with httpx.AsyncClient(timeout=split_timeout) as client:
            return await _send_with(client)

    async def fetch_capabilities(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> dict[str, Any]:
        """Query shared `/v1/capabilities` contract (falls back to `/v1/health` on v1 workers)."""
        target_url = validate_cloud_endpoint_url(base_url) if base_url is not None else self.base_url
        if not target_url:
            return {
                "ok": False,
                "configured": False,
                "capabilities": None,
                "error": "Cloud GPU endpoint is not configured.",
            }
        tok = token.strip() if token is not None and token.strip() else self._token
        started = time.perf_counter()

        async def _probe(client: httpx.AsyncClient) -> httpx.Response:
            resp = await client.get(f"{target_url}/v1/capabilities", headers=self._headers(tok))
            if resp.status_code == 404:
                resp = await client.get(f"{target_url}/v1/health", headers=self._headers(tok))
            return resp

        try:
            if self._injected_client is not None:
                resp = await _probe(self._injected_client)
            else:
                async with httpx.AsyncClient(timeout=max(3.0, min(60.0, timeout_seconds))) as client:
                    resp = await _probe(client)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise CloudProviderError("Cloud capabilities returned non-object JSON")
            gpu_raw = payload.get("gpu")
            if isinstance(gpu_raw, dict):
                vram_total_mb = int(gpu_raw.get("vram_total_mb", 0))
            else:
                vram_total_mb = int(payload.get("vram_total_mb", 0))
                payload["gpu"] = {
                    "name": str(gpu_raw or "Cloud GPU"),
                    "backend": str(payload.get("backend", "cuda")),
                    "vram_total_mb": vram_total_mb,
                }
            if vram_total_mb > 0:
                inferred_tier, inferred_ultra = recommend_cloud_tier(vram_total_mb)
            else:
                inferred_tier = payload.get("effective_tier") or "lite"
                inferred_ultra = None
            payload.setdefault("remote_tier", inferred_tier)
            payload.setdefault("ultra_memory_class", inferred_ultra)
            payload.setdefault("commercial_only", True)
            return {
                "ok": True,
                "configured": True,
                "latency_ms": latency_ms,
                "capabilities": payload,
                "error": None,
            }
        except (httpx.HTTPError, ValueError, CloudProviderError) as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            return {
                "ok": False,
                "configured": True,
                "latency_ms": latency_ms,
                "capabilities": None,
                "error": str(exc),
            }

    async def run_slot(
        self,
        slot: CapabilitySlot,
        image: Image.Image | np.ndarray,
        *,
        params: dict[str, Any] | None = None,
        mask: Image.Image | np.ndarray | None = None,
        model_id: str | None = None,
        require_commercial: bool = True,
    ) -> dict[str, Any]:
        """Execute one capability slot via shared `POST /v1/slots/{slot}` contract."""
        if slot not in ALL_CAPABILITY_SLOTS:
            raise CloudProviderError(f"Unsupported capability slot: {slot!r}")
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
        body: dict[str, Any] = {
            "image_b64": _encode_image_b64(pil_img),
            "params": dict(params or {}),
        }
        if model_id:
            body["model_id"] = model_id
        if mask is not None:
            pil_mask = (
                mask.convert("L")
                if isinstance(mask, Image.Image)
                else Image.fromarray(np.asarray(mask, dtype=np.uint8), mode="L")
            )
            buf = io.BytesIO()
            pil_mask.save(buf, format="PNG")
            body["mask_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")

        data = await self._request("POST", f"/v1/slots/{slot}", body)
        if require_commercial and (
            not bool(data.get("commercial_ok", False))
            or data.get("license_tier") != "commercial_safe"
        ):
            raise CloudProviderError(
                f"Commercial compliance guardrail rejected remote output from model "
                f"{data.get('model_id')!r} (license={data.get('license')!r}, "
                f"license_tier={data.get('license_tier')!r})."
            )
        return data


def decode_slot_mask_b64(payload: str) -> np.ndarray:
    """Decode a base64 grayscale PNG mask into float32 [0, 1]."""
    raw = base64.b64decode(payload)
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("L"), dtype=np.float32) / 255.0


def decode_slot_depth_u16_b64(payload: str) -> np.ndarray:
    """Decode a 16-bit base64 depth PNG into float32 [0, 1]."""
    raw = base64.b64decode(payload)
    with Image.open(io.BytesIO(raw)) as img:
        arr = np.asarray(img, dtype=np.float32)
        if arr.max() > 255.0:
            return np.clip(arr / 65535.0, 0.0, 1.0).astype(np.float32)
        return np.clip(arr / 255.0, 0.0, 1.0).astype(np.float32)


def decode_slot_normals_b64(payload: str) -> np.ndarray:
    """Decode a unit-normal RGB PNG into float32 [-1, 1] unit vectors."""
    raw = base64.b64decode(payload)
    with Image.open(io.BytesIO(raw)) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0 * 2.0 - 1.0
        norm = np.sqrt(np.sum(arr * arr, axis=2, keepdims=True))
        return np.ascontiguousarray(arr / np.maximum(norm, 1e-5), dtype=np.float32)
