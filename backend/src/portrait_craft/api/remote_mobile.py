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
import math
import mimetypes
import os
import re
import secrets
import shutil
import socket
import time
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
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
from portrait_craft.core.preset_v2 import PresetV2, resolve_preset_v2_slots_to_config
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.project_models import (
    PROJECT_ID_PATTERN,
    MobileProjectIngestRequest,
    MobileProjectIngestResult,
    MobileProjectSyncRequest,
    MobileProjectSyncResult,
)
from portrait_craft.core.projects import ProjectNotFoundError
from portrait_craft.core.security import PathGuard, PathSecurityError, is_loopback_host
from portrait_craft.core.tether import TetherNotFoundError
from portrait_craft.core.watermark import sanitize_filename_stem
from portrait_craft.retouch.foundation_models import get_foundation_models_status
from portrait_craft.retouch.lens_profiles import resolve_auto_lens_profile
from portrait_craft.runtime import AppContainer

MAX_MOBILE_UPLOAD_BYTES = 80 * 1024 * 1024
# Base64 expands 3 bytes -> 4 chars, allow small margin for data-URL prefix & whitespace.
_MAX_UPLOAD_B64_CHARS = int(MAX_MOBILE_UPLOAD_BYTES * 4 / 3) + 4096
DEFAULT_CHUNK_BYTES = 2 * 1024 * 1024
MIN_CHUNK_BYTES = 64 * 1024
MAX_CHUNK_BYTES = 4 * 1024 * 1024
CHUNK_SESSION_TTL_SECONDS = 3600
_SAFE_UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class MobileUploadRequest(BaseModel):
    """Base64-encoded image upload from mobile client into the home rig staging inbox."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    data_b64: str = Field(min_length=4, max_length=_MAX_UPLOAD_B64_CHARS)
    project_id: str | None = Field(default=None, pattern=PROJECT_ID_PATTERN)


class MobileChunkUploadInitRequest(BaseModel):
    """Initialize a resumable binary chunked upload session for large RAW/JPEG files."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    total_bytes: int = Field(ge=1, le=MAX_MOBILE_UPLOAD_BYTES)
    chunk_size: int = Field(default=DEFAULT_CHUNK_BYTES, ge=MIN_CHUNK_BYTES, le=MAX_CHUNK_BYTES)
    total_chunks: int | None = Field(default=None, ge=1, le=2048)
    project_id: str | None = Field(default=None, pattern=PROJECT_ID_PATTERN)


class MobileChunkUploadCompleteRequest(BaseModel):
    """Finalize a resumable chunked upload and optionally verify SHA-256 integrity."""

    model_config = ConfigDict(extra="forbid")

    expected_sha256: str | None = Field(default=None, min_length=64, max_length=64)


class MobileWebpPreviewRequest(EditPreviewRequest):
    """Mobile-optimized preview request returning compact WebP payloads."""

    max_edge: int = Field(default=1280, ge=320, le=2048)
    webp_quality: int = Field(default=82, ge=50, le=95)
    v2_portrait_id: str | None = Field(default=None, max_length=96)
    v2_scene_id: str | None = Field(default=None, max_length=96)
    v2_combo_id: str | None = Field(default=None, max_length=96)


class MobileRenderDownloadRequest(ExportRecipe):
    """Full-resolution export request streamed back to the paired mobile device."""

    input_path: str = Field(min_length=1, max_length=4096)
    create_psd: bool = False
    create_proof: bool = False
    v2_portrait_id: str | None = Field(default=None, max_length=96)
    v2_scene_id: str | None = Field(default=None, max_length=96)
    v2_combo_id: str | None = Field(default=None, max_length=96)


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


def _validate_upload_id(upload_id: str) -> str:
    cleaned = upload_id.strip()
    if not _SAFE_UPLOAD_ID_RE.match(cleaned):
        raise HTTPException(status_code=400, detail="Invalid upload session identifier.")
    return cleaned


def _cleanup_stale_chunk_sessions(chunks_root: Path, *, max_age_seconds: int = CHUNK_SESSION_TTL_SECONDS) -> int:
    """Remove expired incomplete chunk upload directories to prevent disk accumulation."""
    if not chunks_root.is_dir():
        return 0
    now = time.time()
    removed = 0
    for entry in chunks_root.iterdir():
        if not entry.is_dir():
            continue
        meta_path = entry / "meta.json"
        ref_mtime = meta_path.stat().st_mtime if meta_path.is_file() else entry.stat().st_mtime
        if now - ref_mtime > max_age_seconds:
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
    return removed


def _assemble_chunks_atomically(
    session_dir: Path,
    *,
    total_chunks: int,
    expected_total_bytes: int,
    expected_sha256: str | None,
    inbox_dir: Path,
    clean_stem: str,
    ext: str,
    path_guard: PathGuard,
) -> tuple[Path, int, str]:
    """Stream-assemble verified chunks into the inbox via atomic os.replace."""
    missing = [i for i in range(total_chunks) if not (session_dir / f"chunk_{i:05d}.part").is_file()]
    if missing:
        raise ValueError(f"Missing chunks before completion: {missing[:10]}")

    inbox_dir.mkdir(parents=True, exist_ok=True)
    tmp_assembled = inbox_dir / f".assemble_{secrets.token_hex(8)}.tmp"
    hasher = hashlib.sha256()
    written = 0
    try:
        with tmp_assembled.open("wb") as out_f:
            for idx in range(total_chunks):
                part_path = session_dir / f"chunk_{idx:05d}.part"
                with part_path.open("rb") as in_f:
                    while True:
                        block = in_f.read(256 * 1024)
                        if not block:
                            break
                        out_f.write(block)
                        hasher.update(block)
                        written += len(block)
        if written != expected_total_bytes:
            raise ValueError(
                f"Assembled byte length mismatch: expected {expected_total_bytes}, got {written}.",
            )
        digest = hasher.hexdigest()
        if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 integrity mismatch: expected {expected_sha256.lower()}, got {digest}.",
            )

        candidate = inbox_dir / f"{clean_stem}_{digest[:10]}{ext}"
        staged = path_guard.validate_write_path(candidate)
        staged.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp_assembled, staged)
        return staged, written, digest
    except Exception:
        tmp_assembled.unlink(missing_ok=True)
        raise


def _serialize_mobile_preset_v2(item: PresetV2, lookup: dict[str, PresetV2]) -> dict[str, Any]:
    """Serialize one workstation PresetV2 into a compact mobile sync item."""
    raw_color = item.payload.adjustments.get("color")
    if not isinstance(raw_color, dict) and item.kind == "combo" and item.combo_refs and item.combo_refs.scene_id:
        scene = lookup.get(item.combo_refs.scene_id)
        if scene is not None and isinstance(scene.payload.adjustments.get("color"), dict):
            raw_color = scene.payload.adjustments.get("color")
    preview_color: dict[str, float] = {}
    if isinstance(raw_color, dict):
        for key in ("exposure", "contrast", "highlights", "shadows", "temperature", "tint", "vibrance", "saturation"):
            val = raw_color.get(key)
            if isinstance(val, (int, float)):
                preview_color[key] = float(val)
    combo_refs = None
    if item.combo_refs is not None:
        combo_refs = {
            "portrait_id": item.combo_refs.portrait_id,
            "scene_id": item.combo_refs.scene_id,
        }
    return {
        "id": item.id,
        "kind": item.kind,
        "name": item.name,
        "category": item.category,
        "tags": list(item.tags),
        "description": item.description,
        "builtin": item.builtin,
        "favorite": item.favorite,
        "swatch": item.swatch or "natural_portrait",
        "child_safe": item.child_safe,
        "origin_source": item.origin.source,
        "combo_refs": combo_refs,
        "preview_color": preview_color,
    }


def _resolve_mobile_render_preset(
    deps: AppContainer,
    payload: MobileWebpPreviewRequest | MobileRenderDownloadRequest,
    *,
    export_updates: dict[str, Any] | None = None,
) -> Any:
    """Resolve either full workstation PresetV2 slots or legacy mobile preset parameters."""
    if payload.v2_portrait_id or payload.v2_scene_id or payload.v2_combo_id:
        lookup = deps.preset_library.all_by_id()
        resolved = resolve_preset_v2_slots_to_config(
            lookup,
            portrait_id=payload.v2_portrait_id,
            scene_id=payload.v2_scene_id,
            combo_id=payload.v2_combo_id,
        )
        if resolved is None:
            raise FileNotFoundError("Requested workstation Preset v2 was not found.")
        preset, _, _ = resolved
        updates: dict[str, Any] = {}
        if payload.face_edits:
            updates["face_edits"] = payload.face_edits
        if export_updates:
            updates.update(export_updates)
        return preset.model_copy(update=updates) if updates else preset
    if export_updates:
        return resolve_preset(
            payload.preset,
            payload.strength_overrides,
            adjustments=payload.adjustments,
            face_edits=payload.face_edits,
            **export_updates,
        )
    return resolve_preset(
        payload.preset,
        payload.strength_overrides,
        adjustments=payload.adjustments,
        face_edits=payload.face_edits,
    )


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
        client_scope = request.headers.get("X-Portrait-Craft-Client", "").strip().lower()
        if not is_loopback_host(host) or client_scope == "mobile-p2p":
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
        target_dir = inbox_dir / payload.project_id if payload.project_id else inbox_dir
        candidate = target_dir / f"{clean_stem}_{digest[:10]}{ext}"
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

    @api.post("/api/remote/upload/init")
    async def remote_upload_chunk_init(
        payload: MobileChunkUploadInitRequest,
        request: Request,
    ) -> dict[str, Any]:
        authorize_admin(request)
        raw_name = Path(payload.filename.replace("\\", "/")).name
        ext = Path(raw_name).suffix.lower()
        if not ext or ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported mobile upload extension '{ext or '(none)'}'.",
            )
        expected_chunks = max(1, math.ceil(payload.total_bytes / payload.chunk_size))
        if payload.total_chunks is not None and payload.total_chunks != expected_chunks:
            raise HTTPException(
                status_code=422,
                detail=f"total_chunks ({payload.total_chunks}) does not match ceil(total_bytes / chunk_size) ({expected_chunks}).",
            )

        inbox_dir, _ = _resolve_mobile_dirs(deps.path_guard)
        chunks_root = inbox_dir / ".chunks"
        upload_id = f"up_{secrets.token_hex(8)}"
        session_dir = chunks_root / upload_id
        clean_stem = sanitize_filename_stem(Path(raw_name).stem, fallback="mobile_photo", max_length=80)
        meta = {
            "upload_id": upload_id,
            "filename": raw_name,
            "clean_stem": clean_stem,
            "ext": ext,
            "total_bytes": payload.total_bytes,
            "chunk_size": payload.chunk_size,
            "total_chunks": expected_chunks,
            "project_id": payload.project_id,
            "created_at": time.time(),
        }
        try:
            deps.path_guard.validate_write_path(session_dir / "meta.json")
            await asyncio.to_thread(_cleanup_stale_chunk_sessions, chunks_root)
            await asyncio.to_thread(
                _atomic_write_bytes,
                session_dir / "meta.json",
                json.dumps(meta).encode("utf-8"),
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=422, detail=f"Failed to initialize chunk upload: {exc}") from exc

        return {
            "upload_id": upload_id,
            "chunk_size": payload.chunk_size,
            "total_chunks": expected_chunks,
            "received_chunks": [],
        }

    @api.put("/api/remote/upload/{upload_id}/chunk")
    async def remote_upload_chunk_part(
        upload_id: str,
        request: Request,
        index: int = Query(..., ge=0, le=2047),
    ) -> dict[str, Any]:
        authorize_admin(request)
        safe_id = _validate_upload_id(upload_id)
        inbox_dir, _ = _resolve_mobile_dirs(deps.path_guard)
        session_dir = inbox_dir / ".chunks" / safe_id
        meta_path = session_dir / "meta.json"
        if not meta_path.is_file():
            raise HTTPException(status_code=404, detail="Chunk upload session not found or expired.")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Corrupted chunk upload metadata: {exc}") from exc

        total_chunks = int(meta["total_chunks"])
        chunk_size = int(meta["chunk_size"])
        total_bytes = int(meta["total_bytes"])
        if index >= total_chunks:
            raise HTTPException(
                status_code=422,
                detail=f"Chunk index {index} out of range [0, {total_chunks - 1}].",
            )

        chunk_bytes = await request.body()
        expected_len = (
            total_bytes - (total_chunks - 1) * chunk_size
            if index == total_chunks - 1
            else chunk_size
        )
        if not chunk_bytes or len(chunk_bytes) > chunk_size or len(chunk_bytes) != expected_len:
            raise HTTPException(
                status_code=422,
                detail=f"Chunk {index} size {len(chunk_bytes)} does not match expected {expected_len} bytes.",
            )

        part_path = session_dir / f"chunk_{index:05d}.part"
        try:
            deps.path_guard.validate_write_path(part_path)
            await asyncio.to_thread(_atomic_write_bytes, part_path, chunk_bytes)
            os.utime(meta_path, None)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=422, detail=f"Failed to persist upload chunk: {exc}") from exc

        received_count = sum(1 for _ in session_dir.glob("chunk_*.part"))
        return {
            "ok": True,
            "upload_id": safe_id,
            "index": index,
            "size_bytes": len(chunk_bytes),
            "received_count": received_count,
            "total_chunks": total_chunks,
        }

    @api.post("/api/remote/upload/{upload_id}/complete")
    async def remote_upload_chunk_complete(
        upload_id: str,
        request: Request,
        payload: MobileChunkUploadCompleteRequest | None = None,
    ) -> dict[str, Any]:
        authorize_admin(request)
        safe_id = _validate_upload_id(upload_id)
        expected_sha = payload.expected_sha256.strip().lower() if (payload and payload.expected_sha256) else None
        if expected_sha is not None and not _SHA256_HEX_RE.match(expected_sha):
            raise HTTPException(status_code=422, detail="expected_sha256 must be a 64-char hex digest.")

        inbox_dir, _ = _resolve_mobile_dirs(deps.path_guard)
        session_dir = inbox_dir / ".chunks" / safe_id
        meta_path = session_dir / "meta.json"
        if not meta_path.is_file():
            raise HTTPException(status_code=404, detail="Chunk upload session not found or expired.")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Corrupted chunk upload metadata: {exc}") from exc

        ext = str(meta["ext"])
        target_inbox_dir = inbox_dir / str(meta["project_id"]) if meta.get("project_id") else inbox_dir
        try:
            staged, size_bytes, digest = await asyncio.to_thread(
                _assemble_chunks_atomically,
                session_dir,
                total_chunks=int(meta["total_chunks"]),
                expected_total_bytes=int(meta["total_bytes"]),
                expected_sha256=expected_sha,
                inbox_dir=target_inbox_dir,
                clean_stem=str(meta["clean_stem"]),
                ext=ext,
                path_guard=deps.path_guard,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            msg = str(exc)
            if "Missing chunks" in msg:
                # Keep chunks intact so client can resume uploading missing indices.
                raise HTTPException(status_code=400, detail=msg) from exc
            # Integrity/size mismatch: clean up corrupted session cleanly.
            shutil.rmtree(session_dir, ignore_errors=True)
            raise HTTPException(status_code=422, detail=msg) from exc
        except OSError as exc:
            raise HTTPException(status_code=422, detail=f"Failed to finalize chunk upload: {exc}") from exc

        shutil.rmtree(session_dir, ignore_errors=True)
        return {
            "staged_path": str(staged),
            "filename": staged.name,
            "size_bytes": size_bytes,
            "sha256": digest,
            "is_raw": ext in SUPPORTED_RAW_EXTENSIONS,
        }

    @api.get("/api/remote/presets/v2")
    async def remote_list_presets_v2(request: Request) -> dict[str, Any]:
        authorize_admin(request)
        all_presets = deps.preset_library.list()
        lookup = deps.preset_library.all_by_id()
        serialized = [_serialize_mobile_preset_v2(item, lookup) for item in all_presets]
        return {
            "count": len(serialized),
            "presets": serialized,
        }

    @api.post("/api/remote/preview-webp")
    async def remote_preview_webp(payload: MobileWebpPreviewRequest, request: Request) -> dict[str, Any]:
        authorize_admin(request)
        try:
            preset = _resolve_mobile_render_preset(deps, payload)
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
            preset = _resolve_mobile_render_preset(
                deps,
                payload,
                export_updates={
                    "export_format": payload.export_format,
                    "export_bit_depth": payload.export_bit_depth,
                    "export_color_space": payload.export_color_space,
                    "preserve_exif": payload.preserve_exif,
                    "tiff_compression": payload.tiff_compression,
                    "export_quality": payload.export_quality,
                    "webp_lossless": payload.webp_lossless,
                    "export_max_edge": payload.export_max_edge,
                    "create_psd": payload.create_psd,
                    "create_proof": payload.create_proof,
                    "watermark": payload.watermark,
                    "filename_template": payload.filename_template,
                    "art_frame": payload.art_frame,
                    "export_before_after": payload.export_before_after,
                    "before_after_layout": payload.before_after_layout,
                },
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

    @api.post("/api/remote/projects/sync", response_model=MobileProjectSyncResult)
    async def remote_sync_mobile_project(
        payload: MobileProjectSyncRequest,
        request: Request,
    ) -> MobileProjectSyncResult:
        authorize_admin(request)
        try:
            return await deps.projects.sync_mobile_project(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/remote/projects/{project_id}/ingest", response_model=MobileProjectIngestResult)
    async def remote_ingest_mobile_project_photo(
        project_id: str,
        payload: MobileProjectIngestRequest,
        request: Request,
    ) -> MobileProjectIngestResult:
        authorize_admin(request)
        inbox_dir, _ = _resolve_mobile_dirs(deps.path_guard)
        preset_lookup = deps.preset_library.all_by_id()
        try:
            return await deps.projects.ingest_mobile_photo(
                project_id,
                payload,
                inbox_root=inbox_dir,
                preset_lookup=preset_lookup,
            )
        except ProjectNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
