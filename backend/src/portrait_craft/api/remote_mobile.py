"""Remote mobile BYOC (Bring Your Own Compute) gateway for Portrait Craft home workstations.

Exposes authenticated endpoints so an Android / mobile client can:
1. Discover home workstation GPU/VRAM & foundation model readiness.
2. Pair via a loopback-only generated ``PCM1:`` pairing code (never leaked over LAN).
3. Stage photos captured on the phone safely into the workstation's non-destructive inbox.
4. Request bandwidth-friendly WebP previews rendered by the workstation's full AI pipeline.
5. Render and stream full-resolution retouched exports back to the phone.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import mimetypes
import os
import secrets
import socket
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft import __version__
from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.exif_meta import compute_rgb_histogram_256, extract_photo_exif_summary
from portrait_craft.core.models import (
    ComputeMode,
    EditPreviewRequest,
    ExportRecipe,
    TetherRequest,
)
from portrait_craft.core.pipeline import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_RAW_EXTENSIONS
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.security import PathGuard, PathSecurityError, is_loopback_host
from portrait_craft.core.tether import TetherNotFoundError
from portrait_craft.core.watermark import sanitize_filename_stem
from portrait_craft.retouch.foundation_models import get_foundation_models_status
from portrait_craft.retouch.lens_profiles import resolve_auto_lens_profile
from portrait_craft.runtime import AppContainer

MAX_MOBILE_UPLOAD_BYTES = 80 * 1024 * 1024
# Base64 expands 3 bytes -> 4 chars, allow small margin for data-URL prefix & whitespace.
_MAX_UPLOAD_B64_CHARS = int(MAX_MOBILE_UPLOAD_BYTES * 4 / 3) + 4096


class MobileUploadRequest(BaseModel):
    """Base64-encoded image upload from mobile client into the home rig staging inbox."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    data_b64: str = Field(min_length=4, max_length=_MAX_UPLOAD_B64_CHARS)


class MobileWebpPreviewRequest(EditPreviewRequest):
    """Mobile-optimized preview request returning compact WebP payloads."""

    max_edge: int = Field(default=1280, ge=320, le=2048)
    webp_quality: int = Field(default=82, ge=50, le=95)


class MobileRenderDownloadRequest(ExportRecipe):
    """Full-resolution export request streamed back to the paired mobile device."""

    input_path: str = Field(min_length=1, max_length=4096)
    create_psd: bool = False
    create_proof: bool = False


class MobileTetherStartRequest(BaseModel):
    """Start a non-destructive hot-folder tether session on the home workstation."""

    model_config = ConfigDict(extra="forbid")

    watch_dir: str = Field(min_length=1, max_length=4096)
    recursive: bool = False


def _resolve_mobile_dirs(path_guard: PathGuard) -> tuple[Path, Path]:
    """Resolve non-destructive staging inbox and sibling export directory."""
    if path_guard.write_roots:
        base = path_guard.write_roots[0] / "_mobile_remote"
    else:
        env_dir = os.getenv("PORTRAIT_CRAFT_MOBILE_DIR", "").strip()
        base = (
            Path(env_dir).expanduser().resolve(strict=False)
            if env_dir
            else (Path.cwd() / ".portrait-craft" / "mobile_remote").resolve(strict=False)
        )
    inbox_dir = base / "inbox"
    exports_dir = base / "exports"
    return inbox_dir, exports_dir


def _classify_lan_ip(ip_text: str) -> tuple[int, str] | None:
    """Rank LAN / virtual-LAN IPv4 candidates; lower rank means higher priority."""
    try:
        addr = ipaddress.ip_address(ip_text)
    except ValueError:
        return None
    if addr.version != 4 or addr.is_loopback or addr.is_link_local or addr.is_unspecified:
        return None
    cgnat = ipaddress.ip_network("100.64.0.0/10")  # Tailscale / WireGuard / CGNAT overlays
    if addr in cgnat:
        return (1, str(addr))
    if str(addr).startswith("192.168."):
        return (0, str(addr))
    if addr.is_private:
        return (2, str(addr))
    return None


def _discover_lan_urls(port: int) -> list[str]:
    """Probe local LAN and Tailscale/ZeroTier IPv4 addresses without transmitting packets."""
    candidates: dict[str, int] = {}

    # 1. Preferred outbound interface via non-sending UDP connect probe.
    for probe_target in ("192.168.1.1", "10.0.0.1", "100.100.100.100", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect((probe_target, 9))
                local_ip = sock.getsockname()[0]
                ranked = _classify_lan_ip(local_ip)
                if ranked is not None:
                    rank, normalized = ranked
                    candidates[normalized] = min(candidates.get(normalized, rank), rank)
        except OSError:
            continue

    # 2. Hostname interface enumeration.
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip_text = str(info[4][0])
            ranked = _classify_lan_ip(ip_text)
            if ranked is not None:
                rank, normalized = ranked
                candidates[normalized] = min(candidates.get(normalized, rank), rank)
    except OSError:
        pass

    ordered_ips = [ip for ip, _ in sorted(candidates.items(), key=lambda item: (item[1], item[0]))]
    urls = [f"http://{ip}:{port}" for ip in ordered_ips]
    if not urls:
        urls.append(f"http://127.0.0.1:{port}")
    return urls


def _encode_pairing_code(*, urls: list[str], token: str, host: str) -> str:
    payload = {"v": 1, "urls": urls, "token": token, "host": host}
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"PCM1:{encoded}"


def _resize_for_mobile(image: Image.Image, max_edge: int) -> Image.Image:
    width, height = image.size
    longest = max(width, height)
    if longest <= max_edge or longest <= 0:
        return image
    scale = max_edge / float(longest)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _encoded_webp(image: Image.Image, *, max_edge: int, quality: int) -> str:
    resized = _resize_for_mobile(image, max_edge)
    if resized.mode not in ("RGB", "RGBA"):
        resized = resized.convert("RGB")
    buffer = BytesIO()
    resized.save(buffer, format="WEBP", quality=quality, method=4, icc_profile=SRGB_ICC)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_upload_bytes(data_b64: str) -> bytes:
    payload = data_b64.strip()
    if payload.startswith("data:"):
        comma = payload.find(",")
        if comma == -1:
            raise ValueError("Invalid data URL payload.")
        payload = payload[comma + 1 :].strip()
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    if not raw:
        raise ValueError("Uploaded image payload is empty.")
    return raw


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{secrets.token_hex(6)}.tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def register_remote_mobile_routes(
    api: FastAPI,
    deps: AppContainer,
    *,
    authorize_admin: Callable[[Request], None],
    admin_token: str | None,
) -> None:
    """Register remote mobile workstation endpoints on the FastAPI app."""

    @api.get("/api/remote/node-info")
    async def remote_node_info(request: Request) -> dict[str, Any]:
        authorize_admin(request)
        mgr = deps.local_compute.model_manager
        snap = mgr.snapshot
        foundation = get_foundation_models_status(models_dir=mgr.models_dir)
        inbox_dir, _ = _resolve_mobile_dirs(deps.path_guard)
        return {
            "hostname": socket.gethostname(),
            "version": __version__,
            "gpu_name": snap.gpu.name,
            "vram_total_mb": snap.gpu.vram_total_mb,
            "effective_tier": snap.effective_tier,
            "foundation_ready": bool(foundation.get("all_installed", False)),
            "mobile_inbox_dir": str(inbox_dir),
        }

    @api.get("/api/remote/pairing-info")
    async def remote_pairing_info(request: Request) -> dict[str, Any]:
        host = request.client.host if request.client else ""
        if not is_loopback_host(host):
            raise HTTPException(
                status_code=403,
                detail="Pairing info can only be requested from the local home workstation loopback interface.",
            )
        authorize_admin(request)
        port = request.url.port or int(os.getenv("PORTRAIT_CRAFT_PORT", "8765"))
        hostname = socket.gethostname()
        urls = _discover_lan_urls(port)
        token_ready = bool(admin_token and len(admin_token) >= 32)
        pairing_code = (
            _encode_pairing_code(urls=urls, token=admin_token, host=hostname)
            if token_ready and admin_token is not None
            else None
        )
        return {
            "hostname": hostname,
            "port": port,
            "urls": urls,
            "token_configured": token_ready,
            "pairing_code": pairing_code,
            "hint": (
                "Scan or copy this PCM1 pairing code into Portrait Craft Mobile."
                if token_ready
                else "Set PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN (>=32 chars) before pairing remote mobile devices."
            ),
        }

    @api.post("/api/remote/upload")
    async def remote_upload_photo(payload: MobileUploadRequest, request: Request) -> dict[str, Any]:
        authorize_admin(request)
        # Validate filename suffix against supported portrait extensions before touching disk.
        raw_name = Path(payload.filename.replace("\\", "/")).name
        ext = Path(raw_name).suffix.lower()
        if not ext or ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported mobile upload extension '{ext or '(none)'}'.",
            )
        try:
            raw_bytes = await asyncio.to_thread(_decode_upload_bytes, payload.data_b64)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if len(raw_bytes) > MAX_MOBILE_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds {MAX_MOBILE_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
            )

        clean_stem = sanitize_filename_stem(Path(raw_name).stem, fallback="mobile_photo", max_length=80)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        inbox_dir, _ = _resolve_mobile_dirs(deps.path_guard)
        candidate = inbox_dir / f"{clean_stem}_{digest[:10]}{ext}"
        try:
            staged = deps.path_guard.validate_write_path(candidate)
            await asyncio.to_thread(_atomic_write_bytes, staged, raw_bytes)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=422, detail=f"Failed to stage mobile upload: {exc}") from exc

        return {
            "staged_path": str(staged),
            "filename": staged.name,
            "size_bytes": len(raw_bytes),
            "sha256": digest,
            "is_raw": ext in SUPPORTED_RAW_EXTENSIONS,
        }

    @api.post("/api/remote/preview-webp")
    async def remote_preview_webp(payload: MobileWebpPreviewRequest, request: Request) -> dict[str, Any]:
        authorize_admin(request)
        try:
            preset = resolve_preset(
                payload.preset,
                payload.strength_overrides,
                adjustments=payload.adjustments,
                face_edits=payload.face_edits,
            )
            if payload.untrimmed_framing:
                preset = preset.model_copy(
                    update={
                        "adjustments": preset.adjustments.model_copy(
                            update={
                                "framing": preset.adjustments.framing.model_copy(
                                    update={"crop_box": None, "aspect_ratio": "free"},
                                ),
                            },
                        ),
                    },
                )
            preview = await deps.pipeline.render_preview_details(
                payload.input_path,
                preset,
                portrait_mask=payload.portrait_mask,
                local_mask_layer_id=payload.local_mask_layer_id,
                color_match_settings=payload.color_match,
                crop_rect=payload.crop_rect,
                full_resolution_roi=payload.full_resolution_roi,
                freq_sep_view=payload.freq_sep_view,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        before_webp, after_webp = await asyncio.to_thread(
            lambda: (
                _encoded_webp(preview.before, max_edge=payload.max_edge, quality=payload.webp_quality),
                _encoded_webp(preview.after, max_edge=payload.max_edge, quality=payload.webp_quality),
            ),
        )
        exif_summary = await asyncio.to_thread(extract_photo_exif_summary, Path(payload.input_path))
        lens_profile = resolve_auto_lens_profile(exif_summary)
        return {
            "before": before_webp,
            "after": after_webp,
            "histogram_rgb": compute_rgb_histogram_256(preview.after, preview.face_regions),
            "exif": exif_summary.model_dump(mode="json"),
            "auto_lens_profile": lens_profile.model_dump(mode="json"),
            "semantic_mask": preview.semantic_mask,
            "faces": preview.faces,
            "face_regions": [region.model_dump(mode="json") for region in preview.face_regions],
            "source_size": list(preview.source_size),
            "framed_size": list(preview.framed_size),
            "roi_box": list(preview.roi_box) if preview.roi_box is not None else None,
            "full_resolution_roi": preview.full_resolution_roi,
        }

    @api.post("/api/remote/render-download")
    async def remote_render_download(payload: MobileRenderDownloadRequest, request: Request) -> FileResponse:
        authorize_admin(request)
        _, exports_dir = _resolve_mobile_dirs(deps.path_guard)
        try:
            src, dst = deps.path_guard.ensure_non_destructive_file(payload.input_path, exports_dir)
            preset = resolve_preset(
                payload.preset,
                payload.strength_overrides,
                adjustments=payload.adjustments,
                face_edits=payload.face_edits,
                export_format=payload.export_format,
                export_bit_depth=payload.export_bit_depth,
                export_color_space=payload.export_color_space,
                preserve_exif=payload.preserve_exif,
                tiff_compression=payload.tiff_compression,
                export_quality=payload.export_quality,
                export_max_edge=payload.export_max_edge,
                create_psd=payload.create_psd,
                create_proof=payload.create_proof,
                watermark=payload.watermark,
                filename_template=payload.filename_template,
            )
            deps.pipeline.validate_export_preset(preset)
            color_match = (
                await deps.pipeline.resolve_color_match(payload.color_match)
                if payload.color_match is not None and payload.color_match.reference_path.strip()
                else None
            )
            result = await deps.pipeline.process_image(
                src,
                dst,
                preset,
                ComputeMode.LOCAL,
                color_match=color_match,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if result.status != "succeeded" or not result.output_export_path:
            raise HTTPException(
                status_code=422,
                detail=result.error or "Failed to render full-resolution export on home workstation.",
            )

        export_path = Path(result.output_export_path)
        if not export_path.is_file():
            raise HTTPException(status_code=500, detail="Rendered export file is missing on disk.")

        media_type, _ = mimetypes.guess_type(str(export_path))
        headers = {
            "X-Exported-Filename": export_path.name,
            "X-Compute-Provider": result.compute_provider or "local",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        }
        return FileResponse(
            path=export_path,
            filename=export_path.name,
            media_type=media_type or "application/octet-stream",
            headers=headers,
        )

    @api.post("/api/remote/tether/start", status_code=201)
    async def remote_start_tether(payload: MobileTetherStartRequest, request: Request) -> dict[str, Any]:
        authorize_admin(request)
        inbox_dir, _ = _resolve_mobile_dirs(deps.path_guard)
        session_dir = inbox_dir.parent / "tether_sessions" / f"live_{secrets.token_hex(4)}"
        try:
            session = await deps.tether_manager.start_session(
                TetherRequest(
                    watch_dir=payload.watch_dir,
                    session_dir=str(session_dir),
                    recursive=payload.recursive,
                ),
            )
            return session.model_dump(mode="json")
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, NotADirectoryError, IsADirectoryError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.delete("/api/remote/tether/sessions/{session_id}")
    async def remote_stop_tether(session_id: str, request: Request) -> dict[str, Any]:
        authorize_admin(request)
        try:
            stopped = await deps.tether_manager.stop_session(session_id)
            return stopped.model_dump(mode="json")
        except TetherNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
