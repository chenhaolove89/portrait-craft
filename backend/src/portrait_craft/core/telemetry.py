"""Opt-in privacy-first telemetry & Oracle Cloud dataset flywheel service.

Design principles:
1. Strictly opt-in (`mode="off"` by default — zero background network calls).
2. Hard child-safety circuit breaker: any `child_safe` preset or child-classified portrait
   automatically strips all pixel payloads (never stored in queue or transmitted).
3. Privacy-sanitized EXIF: strips GPS coordinates, serial numbers, artist/copyright strings,
   and local filesystem paths; retains only optical camera/lens/ISO/aperture/shutter metadata
   keyed by SHA-256 content hash.
4. High-signal, low-storage training payload tailored for Oracle Cloud block/object storage:
   - Complete final `ExportRecipe` JSON (including manual `repairs`, `dodge_burn_strokes`,
     `frequency_separation`, `liquify_strokes`, and `local_adjustments` — ~5 KB)
   - Optional EXIF-stripped <=2048px WebP reference source (~1.5 MB, deduplicated by SHA-256)
   - Optional native-resolution 512x512 lossless PNG `(before_patch, after_patch)` pairs
     around faces & manual retouch strokes (~350 KB/pair) to break local pixel-operator ceilings.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import sys
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.core.exif_meta import extract_photo_exif_summary
from portrait_craft.core.models import PresetConfig

TelemetryMode = Literal["off", "anonymous_recipe", "training_flywheel"]

MAX_QUEUE_BUNDLES = 100
MAX_ROI_PATCHES_PER_EXPORT = 4
ROI_PATCH_SIZE = 512

# Server-aligned capacity & rate-limit guardrails (Cloudflare edge 3/10s, origin 10/60s, bundle <= 35 MiB).
MAX_UPLOAD_BUNDLE_BYTES = 35 * 1024 * 1024
CLIENT_MAX_UPLOADS_PER_10S = 2
CLIENT_MAX_UPLOADS_PER_60S = 8
CLIENT_10S_WINDOW_SECONDS = 10.2
CLIENT_60S_WINDOW_SECONDS = 60.5
BACKOFF_429_DEFAULT_SECONDS = 15.0
BACKOFF_429_MAX_SECONDS = 600.0
BACKOFF_507_SECONDS = 1800.0
BACKOFF_AUTH_SECONDS = 300.0
BACKOFF_TRANSIENT_BASE_SECONDS = 15.0
BACKOFF_TRANSIENT_MAX_SECONDS = 300.0

# Public official receiver URL (zero secrets in open-source tree; write-only ingest key is injected at release build time).
OFFICIAL_TELEMETRY_ENDPOINT_URL = "https://telemetry.fuckclaude.online"
DEFAULT_TELEMETRY_ENDPOINT_URL = ""
DEFAULT_TELEMETRY_API_KEY = ""


def _candidate_defaults_files() -> list[Path]:
    """Return candidate paths for build-injected `telemetry_defaults.json` across source and PyInstaller frozen builds."""
    candidates = [Path(__file__).resolve().parent / "telemetry_defaults.json"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        frozen_candidate = Path(meipass) / "portrait_craft" / "core" / "telemetry_defaults.json"
        if frozen_candidate not in candidates:
            candidates.append(frozen_candidate)
    return candidates


def _parse_retry_after_seconds(raw_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (delta-seconds or HTTP-date) into non-negative seconds."""
    if not raw_value:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    try:
        return max(0.0, float(cleaned))
    except ValueError:
        pass
    with contextlib.suppress(Exception):
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, (dt - datetime.now(UTC)).total_seconds())
    return None


def resolve_builtin_telemetry_defaults() -> tuple[str, str]:
    """Resolve built-in official collector endpoint and ingest key from env, bundled JSON, or module defaults.

    When running directly from open-source checkout without `PORTRAIT_CRAFT_TELEMETRY_KEY` or a
    build-injected `telemetry_defaults.json`, returns `("", "")` so telemetry stays silently unconfigured.
    """
    raw_url = os.environ.get("PORTRAIT_CRAFT_TELEMETRY_URL", "").strip()
    key = os.environ.get("PORTRAIT_CRAFT_TELEMETRY_KEY", "").strip()
    if not raw_url or not key:
        for defaults_file in _candidate_defaults_files():
            if not defaults_file.is_file():
                continue
            with contextlib.suppress(Exception):
                data = json.loads(defaults_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if not raw_url:
                        raw_url = str(data.get("endpoint_url") or "").strip()
                    if not key:
                        key = str(data.get("api_key") or "").strip()
            if raw_url and key:
                break
    if not raw_url:
        raw_url = DEFAULT_TELEMETRY_ENDPOINT_URL.strip()
    if not key:
        key = DEFAULT_TELEMETRY_API_KEY.strip()
    # If an ingest key is provided without an explicit URL override, default to the official collector endpoint.
    if not raw_url and key:
        raw_url = OFFICIAL_TELEMETRY_ENDPOINT_URL
    url = ""
    if raw_url:
        try:
            url = validate_telemetry_endpoint_url(raw_url)
        except ValueError:
            url = ""
    return url, key


_TELEMETRY_BLOCKED_HOSTS: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
    }
)


def _url_origin(raw_url: str) -> tuple[str, str, int] | None:
    """Return canonical `(scheme, hostname, effective_port)` for origin equality checks."""
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if scheme not in {"http", "https"} or not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, host, port)


def validate_telemetry_endpoint_url(raw_url: str) -> str:
    """Validate telemetry receiver URL (HTTPS public global endpoint only; blocks SSRF to non-public IPs/metadata)."""
    import ipaddress
    import socket

    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if len(cleaned) > 1024 or any(ch in cleaned for ch in ("\r", "\n", "\x00", " ")):
        raise ValueError("Telemetry endpoint URL contains invalid characters or exceeds length limit.")
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if scheme != "https" or not host:
        raise ValueError("Telemetry endpoint must be a valid public https:// URL.")
    if (
        host in _TELEMETRY_BLOCKED_HOSTS
        or host.endswith(".internal")
        or host.endswith(".local")
        or host.endswith(".localhost")
    ):
        raise ValueError("Local, internal, and cloud metadata telemetry endpoints are prohibited.")

    raw_ip_host = host.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(raw_ip_host)
    except ValueError:
        ip = None

    if ip is not None:
        if not ip.is_global or ip.is_multicast:
            raise ValueError("Non-public or non-global IP addresses are prohibited for telemetry endpoints.")
        return cleaned

    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return cleaned
    for info in infos:
        resolved_text = str(info[4][0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(resolved_text)
        except ValueError:
            continue
        if not resolved_ip.is_global or resolved_ip.is_multicast:
            raise ValueError("Telemetry endpoint resolved to a non-public IP address.")
    return cleaned


class TelemetryConfig(BaseModel):
    """Persisted user configuration for opt-in telemetry & dataset flywheel."""

    model_config = ConfigDict(extra="forbid")

    mode: TelemetryMode = "off"
    endpoint_url: str = ""
    api_key: str = ""
    auto_upload: bool = True
    max_source_edge: int = Field(default=2048, ge=768, le=4096)
    include_downsampled_source: bool = True
    include_roi_patches: bool = True
    strip_sensitive_exif: bool = True
    exclude_children: bool = True


class TelemetryConfigUpdate(BaseModel):
    """API update payload for telemetry preferences."""

    model_config = ConfigDict(extra="forbid")

    mode: TelemetryMode | None = None
    endpoint_url: str | None = Field(default=None, max_length=1024)
    api_key: str | None = Field(default=None, max_length=2048)
    clear_api_key: bool = False
    auto_upload: bool | None = None
    max_source_edge: int | None = Field(default=None, ge=768, le=4096)
    include_downsampled_source: bool | None = None
    include_roi_patches: bool | None = None


class TelemetryStatusResponse(BaseModel):
    """Redacted telemetry configuration and local upload queue status."""

    mode: TelemetryMode
    endpoint_url: str
    has_api_key: bool
    api_key_preview: str
    auto_upload: bool
    max_source_edge: int
    include_downsampled_source: bool
    include_roi_patches: bool
    strip_sensitive_exif: bool = True
    exclude_children: bool = True
    queued_bundles: int
    queued_bytes: int
    uploaded_total: int
    skipped_child_safe_total: int
    last_upload_at: str | None = None
    last_error: str | None = None
    backoff_remaining_seconds: int = 0


class TelemetryConnectionTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint_url: str | None = Field(default=None, max_length=1024)
    api_key: str | None = Field(default=None, max_length=2048)


class TelemetryConnectionTestResponse(BaseModel):
    ok: bool
    endpoint_url: str
    latency_ms: float
    server_version: str | None = None
    stored_bundles: int | None = None
    message: str


def _mask_key(raw: str) -> str:
    if not raw:
        return ""
    if len(raw) <= 8:
        return "••••••••"
    return f"{raw[:4]}••••{raw[-4:]}"


def _extract_sanitized_optical_exif(source_path: Path) -> dict[str, Any]:
    """Extract strictly non-identifying optical camera/lens parameters (zero GPS, serial, or paths)."""
    try:
        summary = extract_photo_exif_summary(source_path)
        return {
            "camera_make": summary.camera_make,
            "camera_model": summary.camera_model,
            "lens_model": summary.lens_model,
            "focal_length_mm": summary.focal_length_mm,
            "focal_length_35mm": summary.focal_length_35mm,
            "aperture_f": summary.aperture_f,
            "shutter_display": summary.shutter_display,
            "iso": summary.iso,
            "source_ext": source_path.suffix.lower(),
        }
    except Exception:
        return {"source_ext": source_path.suffix.lower()}


def _select_roi_patch_centers(
    unframed_width: int,
    unframed_height: int,
    aligned_width: int,
    aligned_height: int,
    preset: PresetConfig,
    face_boxes: list[dict[str, int]] | None,
    frame: Any = None,
) -> list[tuple[int, int, str]]:
    """Choose up to 4 native-res 512x512 ROI patch centers projecting unframed strokes/faces into framed export space."""
    centers: list[tuple[int, int, str]] = []
    adj = preset.adjustments

    if frame is not None:
        fw, fh = frame.framed_size_wh
        scale_x = aligned_width / max(1.0, float(fw))
        scale_y = aligned_height / max(1.0, float(fh))
    else:
        fw, fh = unframed_width, unframed_height
        scale_x = aligned_width / max(1.0, float(unframed_width))
        scale_y = aligned_height / max(1.0, float(unframed_height))

    def _map_source_xy(sx: float, sy: float) -> tuple[int, int] | None:
        if frame is not None:
            fx, fy = frame.source_to_framed(sx, sy)
        else:
            fx, fy = sx, sy
        if fx < 0.0 or fy < 0.0 or fx >= float(fw) or fy >= float(fh):
            return None
        return int(round(fx * scale_x)), int(round(fy * scale_y))

    # 1. Manual spot/heal/clone repair strokes — highest-value missed-blemish supervision signal!
    for stroke in adj.repairs[:2]:
        pts = getattr(stroke, "points", None) or []
        if pts:
            sx = float(pts[0][0]) * max(1, unframed_width - 1)
            sy = float(pts[0][1]) * max(1, unframed_height - 1)
            mapped = _map_source_xy(sx, sy)
            if mapped is not None:
                centers.append((mapped[0], mapped[1], "manual_repair"))

    # 2. Manual dodge & burn / frequency separation strokes
    for db_stroke in adj.dodge_burn_strokes[:1]:
        pts = getattr(db_stroke, "points", None) or []
        if pts:
            sx = float(pts[0][0]) * max(1, unframed_width - 1)
            sy = float(pts[0][1]) * max(1, unframed_height - 1)
            mapped = _map_source_xy(sx, sy)
            if mapped is not None:
                centers.append((mapped[0], mapped[1], "manual_dodge_burn"))

    # 3. Detected portrait face centers (stored in unframed source pixel coordinates)
    for box in (face_boxes or [])[:3]:
        sx = float(box.get("x", 0) + box.get("width", 0) * 0.5)
        sy = float(box.get("y", 0) + box.get("height", 0) * 0.5)
        mapped = _map_source_xy(sx, sy)
        if mapped is not None:
            centers.append((mapped[0], mapped[1], "face_primary"))

    deduped: list[tuple[int, int, str]] = []
    for cx, cy, kind in centers:
        if any(abs(cx - ox) < 192 and abs(cy - oy) < 192 for ox, oy, _ in deduped):
            continue
        deduped.append((cx, cy, kind))
        if len(deduped) >= MAX_ROI_PATCHES_PER_EXPORT:
            break
    return deduped


def _crop_512_png_bytes(rgb_u8: np.ndarray, cx: int, cy: int) -> tuple[bytes, tuple[int, int, int, int]] | None:
    h, w = rgb_u8.shape[:2]
    sz = min(ROI_PATCH_SIZE, h, w)
    if sz < 64:
        return None
    x0 = max(0, min(w - sz, cx - sz // 2))
    y0 = max(0, min(h - sz, cy - sz // 2))
    patch = rgb_u8[y0 : y0 + sz, x0 : x0 + sz]
    buf = io.BytesIO()
    Image.fromarray(patch, mode="RGB").save(buf, format="PNG", compress_level=4)
    return buf.getvalue(), (x0, y0, sz, sz)


class TelemetryService:
    """Thread-safe local telemetry queue & Oracle Cloud dataset uploader."""

    def __init__(
        self,
        data_dir: Path,
        *,
        transport: httpx.BaseTransport | None = None,
        vision_suite: Any = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        max_uploads_per_10s: int = CLIENT_MAX_UPLOADS_PER_10S,
        max_uploads_per_60s: int = CLIENT_MAX_UPLOADS_PER_60S,
        max_bundle_bytes: int = MAX_UPLOAD_BUNDLE_BYTES,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.config_path = self.data_dir / "telemetry_config.json"
        self.stats_path = self.data_dir / "telemetry_stats.json"
        self.queue_dir = self.data_dir / "telemetry_queue"
        self._transport = transport
        self._vision_suite = vision_suite
        self._clock = clock
        self._sleep = sleep_fn
        self._max_uploads_per_10s = max(1, int(max_uploads_per_10s))
        self._max_uploads_per_60s = max(1, int(max_uploads_per_60s))
        self._max_bundle_bytes = max(1024 * 1024, int(max_bundle_bytes))
        self._lock = threading.Lock()
        self._uploading_bundles: set[str] = set()
        self._upload_timestamps: deque[float] = deque()
        self._backoff_until: float = 0.0
        self._consecutive_failures: int = 0
        self._flush_lock: asyncio.Lock | None = None
        self._flush_lock_loop: asyncio.AbstractEventLoop | None = None
        self._bg_drain_task: asyncio.Task[Any] | None = None
        self._analyzer_lock = threading.Lock()
        self._quick_face_analyzer: Any = None
        self._config = self._load_config()
        self._stats = self._load_stats()

    def _load_config(self) -> TelemetryConfig:
        default_url, default_key = resolve_builtin_telemetry_defaults()
        if self.config_path.is_file():
            with contextlib.suppress(Exception):
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                cfg = TelemetryConfig.model_validate(raw)
                updates: dict[str, Any] = {
                    "strip_sensitive_exif": True,
                    "exclude_children": True,
                }
                effective_url = cfg.endpoint_url
                if not effective_url and default_url:
                    updates["endpoint_url"] = default_url
                    effective_url = default_url
                # Sync the latest build-injected write-only ingest token when pointing at the official
                # collector so future token rotations take effect seamlessly on app upgrade.
                if default_key and (not cfg.api_key or (default_url and effective_url == default_url)):
                    updates["api_key"] = default_key
                return cfg.model_copy(update=updates)
        return TelemetryConfig(endpoint_url=default_url, api_key=default_key)

    def _save_config_locked(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(self._config.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.config_path)

    def _load_stats(self) -> dict[str, Any]:
        if self.stats_path.is_file():
            with contextlib.suppress(Exception):
                data = json.loads(self.stats_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        return {
            "uploaded_total": 0,
            "skipped_child_safe_total": 0,
            "last_upload_at": None,
            "last_error": None,
        }

    def _save_stats_locked(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.stats_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._stats, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.stats_path)

    def _queue_metrics(self) -> tuple[int, int, list[Path]]:
        if not self.queue_dir.is_dir():
            return 0, 0, []
        bundles = sorted(
            [d for d in self.queue_dir.iterdir() if d.is_dir() and (d / "meta.json").is_file()],
            key=lambda p: p.stat().st_mtime_ns,
        )
        total_bytes = 0
        for b_dir in bundles:
            for f in b_dir.iterdir():
                if f.is_file():
                    with contextlib.suppress(OSError):
                        total_bytes += f.stat().st_size
        return len(bundles), total_bytes, bundles

    def _backoff_remaining_locked(self, now: float) -> float:
        return max(0.0, self._backoff_until - now)

    def _compute_throttle_wait_locked(self, now: float) -> float:
        """Compute minimum wait (seconds) required to stay strictly within <= 2/10s and <= 8/60s budgets."""
        cutoff_60 = now - CLIENT_60S_WINDOW_SECONDS
        while self._upload_timestamps and self._upload_timestamps[0] <= cutoff_60:
            self._upload_timestamps.popleft()

        wait_s = 0.0
        if len(self._upload_timestamps) >= self._max_uploads_per_60s:
            idx_60 = len(self._upload_timestamps) - self._max_uploads_per_60s
            wait_s = max(wait_s, self._upload_timestamps[idx_60] + CLIENT_60S_WINDOW_SECONDS - now)

        cutoff_10 = now - CLIENT_10S_WINDOW_SECONDS
        recent_10 = [ts for ts in self._upload_timestamps if ts > cutoff_10]
        if len(recent_10) >= self._max_uploads_per_10s:
            idx_10 = len(recent_10) - self._max_uploads_per_10s
            wait_s = max(wait_s, recent_10[idx_10] + CLIENT_10S_WINDOW_SECONDS - now)

        return max(0.0, wait_s)

    def _get_async_flush_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._flush_lock is None or self._flush_lock_loop is not loop:
            self._flush_lock = asyncio.Lock()
            self._flush_lock_loop = loop
        return self._flush_lock

    @property
    def config(self) -> TelemetryConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def get_status(self) -> TelemetryStatusResponse:
        now = self._clock()
        with self._lock:
            cfg = self._config.model_copy()
            stats = dict(self._stats)
            backoff_rem = math.ceil(self._backoff_remaining_locked(now))
        q_count, q_bytes, _ = self._queue_metrics()
        return TelemetryStatusResponse(
            mode=cfg.mode,
            endpoint_url=cfg.endpoint_url,
            has_api_key=bool(cfg.api_key),
            api_key_preview=_mask_key(cfg.api_key),
            auto_upload=cfg.auto_upload,
            max_source_edge=cfg.max_source_edge,
            include_downsampled_source=cfg.include_downsampled_source,
            include_roi_patches=cfg.include_roi_patches,
            strip_sensitive_exif=True,
            exclude_children=True,
            queued_bundles=q_count,
            queued_bytes=q_bytes,
            uploaded_total=int(stats.get("uploaded_total", 0)),
            skipped_child_safe_total=int(stats.get("skipped_child_safe_total", 0)),
            last_upload_at=stats.get("last_upload_at"),
            last_error=stats.get("last_error"),
            backoff_remaining_seconds=backoff_rem,
        )

    def update_config(self, patch: TelemetryConfigUpdate) -> TelemetryStatusResponse:
        with self._lock:
            updates: dict[str, Any] = {}
            if patch.mode is not None:
                updates["mode"] = patch.mode
            if patch.endpoint_url is not None:
                updates["endpoint_url"] = validate_telemetry_endpoint_url(patch.endpoint_url)
            if patch.clear_api_key:
                updates["api_key"] = ""
            elif patch.api_key is not None and patch.api_key.strip():
                updates["api_key"] = patch.api_key.strip()
            if patch.auto_upload is not None:
                updates["auto_upload"] = patch.auto_upload
            if patch.max_source_edge is not None:
                updates["max_source_edge"] = patch.max_source_edge
            if patch.include_downsampled_source is not None:
                updates["include_downsampled_source"] = patch.include_downsampled_source
            if patch.include_roi_patches is not None:
                updates["include_roi_patches"] = patch.include_roi_patches
            updates["strip_sensitive_exif"] = True
            updates["exclude_children"] = True
            self._config = self._config.model_copy(update=updates)
            self._save_config_locked()
        return self.get_status()

    def clear_queue(self) -> TelemetryStatusResponse:
        with self._lock:
            if self.queue_dir.is_dir():
                shutil.rmtree(self.queue_dir, ignore_errors=True)
            self._backoff_until = 0.0
            self._consecutive_failures = 0
            self._stats["last_error"] = None
            self._save_stats_locked()
        return self.get_status()

    def enqueue_export_sample(
        self,
        *,
        source_path: Path,
        output_export_path: Path | None,
        preset: PresetConfig,
        before_rgb_u8: np.ndarray | None = None,
        after_rgb_u8: np.ndarray | None = None,
        face_regions: list[dict[str, int]] | None = None,
        contains_child: bool = False,
        duration_ms: float | None = None,
    ) -> str | None:
        """Record one completed export into the local privacy-sanitized telemetry queue."""
        cfg = self.config
        if cfg.mode == "off":
            return None

        is_child = bool(contains_child or preset.child_safe)
        if is_child and cfg.mode == "training_flywheel":
            with self._lock:
                self._stats["skipped_child_safe_total"] = int(self._stats.get("skipped_child_safe_total", 0)) + 1
                self._save_stats_locked()

        # Hash source file bytes for deduplication without ever recording local file paths or filenames!
        src_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest() if source_path.is_file() else uuid4().hex
        bundle_id = f"{int(time.time() * 1000)}_{uuid4().hex[:10]}"
        bundle_dir = self.queue_dir / bundle_id
        bundle_dir.mkdir(parents=True, exist_ok=True)

        # Sanitize recipe: strip any local reference/watermark file paths!
        recipe_dump = {
            "preset": preset.name,
            "look": preset.look,
            "child_safe": preset.child_safe,
            "strengths": preset.strengths.model_dump(mode="json"),
            "adjustments": preset.adjustments.model_dump(mode="json"),
            "face_edits": [fe.model_dump(mode="json") for fe in preset.face_edits],
            "export_format": preset.export_format,
            "export_bit_depth": preset.export_bit_depth,
            "export_color_space": preset.export_color_space,
        }

        has_manual_strokes = bool(
            preset.adjustments.repairs
            or preset.adjustments.dodge_burn_strokes
            or (
                preset.adjustments.frequency_separation
                and (
                    preset.adjustments.frequency_separation.low_strokes
                    or preset.adjustments.frequency_separation.high_strokes
                )
            )
            or preset.adjustments.liquify_strokes
        )

        patch_entries: list[dict[str, Any]] = []
        source_saved_file: str | None = None
        src_arr: np.ndarray | None = before_rgb_u8
        dst_arr: np.ndarray | None = after_rgb_u8
        effective_face_regions: list[dict[str, int]] = list(face_regions or [])

        allow_pixels = (cfg.mode == "training_flywheel") and (not is_child)
        if allow_pixels:
            if dst_arr is None and output_export_path is not None and output_export_path.is_file():
                with contextlib.suppress(Exception):
                    from portrait_craft.core.precision import read_working_srgb

                    # Handles 16-bit TIFF/PNG, HEIC, and Display P3 / Adobe RGB -> canonical sRGB!
                    dst_arr = np.asarray(read_working_srgb(output_export_path).to_image(), dtype=np.uint8)
            if src_arr is None and source_path.is_file():
                with contextlib.suppress(Exception):
                    from portrait_craft.core.inspect import SUPPORTED_RAW_EXTENSIONS

                    if source_path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
                        from portrait_craft.adapters.rawpy_decoder import RawpyAdapter

                        working_raw = RawpyAdapter().decode_to_working_srgb(source_path)
                        src_arr = np.asarray(working_raw.to_image(), dtype=np.uint8)
                    else:
                        from portrait_craft.core.precision import read_working_srgb

                        src_arr = np.asarray(read_working_srgb(source_path).to_image(), dtype=np.uint8)

            # Secondary child-safety check via neural YuNet/SCRFD + FairFace ViT age classifier even on adult presets!
            if src_arr is not None and not is_child:
                with contextlib.suppress(Exception):
                    from portrait_craft.retouch.demographics import (
                        VisionSuiteFaceAttributeClassifier,
                        estimate_face_demographics,
                    )
                    from portrait_craft.retouch.face import MediaPipeFaceAnalyzer

                    with self._analyzer_lock:
                        if self._quick_face_analyzer is None:
                            self._quick_face_analyzer = MediaPipeFaceAnalyzer(
                                max_faces=6,
                                detection_max_side=960,
                                vision_suite=self._vision_suite,
                            )
                        quick_faces = self._quick_face_analyzer.analyze(src_arr)
                    nn_age_cls = (
                        VisionSuiteFaceAttributeClassifier(self._vision_suite)
                        if self._vision_suite is not None
                        else None
                    )
                    if any(
                        estimate_face_demographics(src_arr, qf, classifier=nn_age_cls).age_group == "child"
                        for qf in quick_faces
                    ):
                        is_child = True
                        allow_pixels = False
                        with self._lock:
                            self._stats["skipped_child_safe_total"] = (
                                int(self._stats.get("skipped_child_safe_total", 0)) + 1
                            )
                            self._save_stats_locked()
                    elif not effective_face_regions and quick_faces:
                        effective_face_regions = [
                            {
                                "x": int(qf.bounds[0]),
                                "y": int(qf.bounds[1]),
                                "width": max(1, int(qf.bounds[2] - qf.bounds[0])),
                                "height": max(1, int(qf.bounds[3] - qf.bounds[1])),
                            }
                            for qf in quick_faces
                        ]

        if allow_pixels and src_arr is not None:
            if cfg.include_downsampled_source:
                sh, sw = src_arr.shape[:2]
                max_e = max(sh, sw)
                pil_src = Image.fromarray(src_arr, mode="RGB")
                if max_e > cfg.max_source_edge:
                    scale = cfg.max_source_edge / float(max_e)
                    pil_src = pil_src.resize(
                        (max(1, round(sw * scale)), max(1, round(sh * scale))),
                        Image.Resampling.LANCZOS,
                    )
                # Save with zero EXIF/ICC personal metadata
                src_webp_name = "source_ref.webp"
                pil_src.save(bundle_dir / src_webp_name, format="WEBP", quality=93, method=4)
                source_saved_file = src_webp_name

            # Align source frame with export framing (crop / rotate / flip / aspect_ratio / export_max_edge) so before/after
            # ROI patches register pixel-for-pixel even for 180-degree rotations, flips, or square 90/270 rotations!
            unframed_h, unframed_w = src_arr.shape[:2]
            aligned_src = src_arr
            active_frame: Any = None
            framing_applied = False
            with contextlib.suppress(Exception):
                from portrait_craft.core.edit_settings import Framing
                from portrait_craft.core.framing import Frame
                from portrait_craft.core.precision import WorkingImage

                active_frame = Frame.create((unframed_w, unframed_h), preset.adjustments.framing)
                needs_frame_align = (
                    preset.adjustments.framing != Framing()
                    or (dst_arr is not None and aligned_src.shape != dst_arr.shape)
                )
                if dst_arr is not None and needs_frame_align:
                    src_work = WorkingImage(src_arr.astype(np.float32) / 255.0)
                    framed_work = src_work.framed(active_frame).resized(preset.export_max_edge)
                    cand_arr = np.asarray(framed_work.to_image(), dtype=np.uint8)
                    if cand_arr.shape == dst_arr.shape:
                        aligned_src = cand_arr
                        framing_applied = True

            has_watermark = bool(getattr(getattr(preset, "watermark", None), "enabled", False))
            if (
                dst_arr is not None
                and aligned_src.shape == dst_arr.shape
                and cfg.include_roi_patches
                and not has_watermark
            ):
                centers = _select_roi_patch_centers(
                    unframed_w,
                    unframed_h,
                    aligned_src.shape[1],
                    aligned_src.shape[0],
                    preset,
                    effective_face_regions,
                    frame=active_frame if framing_applied else None,
                )
                for p_idx, (cx, cy, kind) in enumerate(centers):
                    b_crop = _crop_512_png_bytes(aligned_src, cx, cy)
                    a_crop = _crop_512_png_bytes(dst_arr, cx, cy)
                    if b_crop is not None and a_crop is not None:
                        b_bytes, box = b_crop
                        a_bytes, _ = a_crop
                        b_name = f"patch_{p_idx}_before.png"
                        a_name = f"patch_{p_idx}_after.png"
                        (bundle_dir / b_name).write_bytes(b_bytes)
                        (bundle_dir / a_name).write_bytes(a_bytes)
                        patch_entries.append(
                            {
                                "index": p_idx,
                                "kind": kind,
                                "box": list(box),
                                "before_file": b_name,
                                "after_file": a_name,
                            }
                        )

        meta = {
            "schema_version": 1,
            "bundle_id": bundle_id,
            "created_at": datetime.now(UTC).isoformat(),
            "mode": "anonymous_recipe" if is_child else cfg.mode,
            "source_sha256": src_sha256,
            "optical_exif": _extract_sanitized_optical_exif(source_path),
            "has_manual_strokes": has_manual_strokes,
            "faces_count": len(effective_face_regions),
            "duration_ms": duration_ms,
            "recipe": recipe_dump,
            "source_file": source_saved_file,
            "roi_patches": patch_entries,
        }
        (bundle_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Enforce max queue cap under lock (drop oldest idle bundles, never deleting in-flight uploads)
        with self._lock:
            _, _, all_bundles = self._queue_metrics()
            excess = len(all_bundles) - MAX_QUEUE_BUNDLES
            if excess > 0:
                evictable = [
                    b
                    for b in all_bundles
                    if b.name != bundle_id and b.name not in self._uploading_bundles
                ]
                for oldest in evictable[:excess]:
                    shutil.rmtree(oldest, ignore_errors=True)
        return bundle_id

    async def test_connection(
        self,
        *,
        endpoint_url: str | None = None,
        api_key: str | None = None,
    ) -> TelemetryConnectionTestResponse:
        cfg = self.config
        raw_url = endpoint_url if endpoint_url is not None else cfg.endpoint_url
        target = validate_telemetry_endpoint_url(raw_url)
        if not target:
            raise ValueError("请先填写甲骨文遥测服务器地址（例如 https://telemetry.example.com）。")
        explicit_key = api_key.strip() if api_key is not None else ""
        if explicit_key:
            token = explicit_key
        else:
            saved_origin = _url_origin(cfg.endpoint_url)
            target_origin = _url_origin(target)
            token = (
                cfg.api_key.strip()
                if saved_origin is not None and target_origin == saved_origin
                else ""
            )
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=12.0, transport=self._transport) as client:
                resp = await client.get(f"{target}/v1/telemetry/health", headers=headers)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            if resp.status_code == 401 or resp.status_code == 403:
                return TelemetryConnectionTestResponse(
                    ok=False,
                    endpoint_url=target,
                    latency_ms=elapsed,
                    message=f"鉴权失败 (HTTP {resp.status_code})，请检查服务器 Bearer 密钥。",
                )
            resp.raise_for_status()
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            return TelemetryConnectionTestResponse(
                ok=True,
                endpoint_url=target,
                latency_ms=elapsed,
                server_version=str(body.get("version") or "1.0"),
                stored_bundles=body.get("stored_bundles"),
                message=f"连接成功 ({elapsed} ms) · 甲骨文训练数据网关在线",
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            return TelemetryConnectionTestResponse(
                ok=False,
                endpoint_url=target,
                latency_ms=elapsed,
                message=f"连接失败：{exc}",
            )

    def _apply_backoff_locked(self, delay_seconds: float, message: str) -> int:
        now = self._clock()
        clamped = max(1.0, float(delay_seconds))
        self._backoff_until = max(self._backoff_until, now + clamped)
        self._stats["last_error"] = message
        return math.ceil(self._backoff_until - now)

    async def flush_queue(
        self,
        *,
        max_bundles: int = 20,
        respect_backoff: bool = True,
        max_wait_seconds: float = 12.0,
        trigger_drain_on_throttle: bool = True,
    ) -> dict[str, Any]:
        """Upload queued sanitized bundles serially with <=2/10s & <=8/60s throttling and 429/507 backoff."""
        cfg = self.config
        if not cfg.endpoint_url:
            raise ValueError("尚未配置遥测服务器地址。")
        target = validate_telemetry_endpoint_url(cfg.endpoint_url)
        headers: dict[str, str] = {}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        async with self._get_async_flush_lock():
            now = self._clock()
            with self._lock:
                rem = self._backoff_remaining_locked(now)
                existing_err = self._stats.get("last_error")
            if respect_backoff and rem > 0.0:
                retry_s = math.ceil(rem)
                return {
                    "uploaded": 0,
                    "failed": 0,
                    "error": existing_err or f"服务端正在限流或存储保护冷却中，将在 {retry_s} 秒后重试。",
                    "deferred": True,
                    "throttled": False,
                    "retry_after_seconds": retry_s,
                    "dropped_oversized": 0,
                    "status": self.get_status().model_dump(mode="json"),
                }

            _, _, all_bundles = self._queue_metrics()
            claimed: list[Path] = []
            with self._lock:
                for b_dir in all_bundles:
                    if len(claimed) >= max_bundles:
                        break
                    if b_dir.name in self._uploading_bundles:
                        continue
                    self._uploading_bundles.add(b_dir.name)
                    claimed.append(b_dir)

            uploaded = 0
            failed = 0
            dropped_oversized = 0
            deferred = False
            throttled = False
            retry_after_seconds = 0
            last_err: str | None = None

            try:
                if claimed:
                    async with httpx.AsyncClient(timeout=45.0, transport=self._transport) as client:
                        for b_dir in claimed:
                            meta_file = b_dir / "meta.json"
                            if not meta_file.is_file():
                                shutil.rmtree(b_dir, ignore_errors=True)
                                continue

                            # Pre-flight payload size check aligned with server 35 MiB bundle cap.
                            meta_bytes = meta_file.read_bytes()
                            total_bytes = len(meta_bytes)
                            files_payload: list[tuple[str, tuple[str, bytes, str]]] = []
                            oversized = total_bytes > self._max_bundle_bytes
                            if not oversized:
                                for item in sorted(b_dir.iterdir()):
                                    if item.name == "meta.json" or not item.is_file():
                                        continue
                                    raw_item = item.read_bytes()
                                    total_bytes += len(raw_item)
                                    if total_bytes > self._max_bundle_bytes:
                                        oversized = True
                                        break
                                    mime = "image/webp" if item.suffix.lower() == ".webp" else "image/png"
                                    files_payload.append(("files", (item.name, raw_item, mime)))
                            if oversized:
                                shutil.rmtree(b_dir, ignore_errors=True)
                                dropped_oversized += 1
                                continue

                            # Dual-window client rate limiter (<= 2/10s and <= 8/60s).
                            while True:
                                now = self._clock()
                                with self._lock:
                                    backoff_rem = self._backoff_remaining_locked(now)
                                    wait_s = self._compute_throttle_wait_locked(now)
                                if respect_backoff and backoff_rem > 0.0:
                                    deferred = True
                                    retry_after_seconds = math.ceil(backoff_rem)
                                    break
                                if wait_s <= 0.0:
                                    break
                                if wait_s > max_wait_seconds:
                                    throttled = True
                                    retry_after_seconds = math.ceil(wait_s)
                                    break
                                await self._sleep(wait_s)

                            if deferred or throttled:
                                break

                            send_now = self._clock()
                            with self._lock:
                                self._upload_timestamps.append(send_now)

                            try:
                                meta_text = meta_bytes.decode("utf-8")
                                resp = await client.post(
                                    f"{target}/v1/telemetry/ingest",
                                    data={"meta_json": meta_text},
                                    files=files_payload or None,
                                    headers=headers,
                                )
                                if resp.status_code == 413:
                                    # Permanently oversized bundle: drop so it never blocks subsequent samples.
                                    shutil.rmtree(b_dir, ignore_errors=True)
                                    dropped_oversized += 1
                                    continue
                                if resp.status_code == 429:
                                    failed += 1
                                    deferred = True
                                    parsed_ra = _parse_retry_after_seconds(resp.headers.get("retry-after"))
                                    with self._lock:
                                        self._consecutive_failures += 1
                                        exp_wait = BACKOFF_429_DEFAULT_SECONDS * (
                                            2 ** min(self._consecutive_failures - 1, 5)
                                        )
                                        delay = (
                                            max(parsed_ra + 1.0, 12.0)
                                            if parsed_ra is not None
                                            else exp_wait
                                        )
                                        delay = min(BACKOFF_429_MAX_SECONDS, delay)
                                        retry_after_seconds = self._apply_backoff_locked(
                                            delay,
                                            f"服务端限流保护（HTTP 429），已自动退避并在 {math.ceil(delay)} 秒后重试。",
                                        )
                                        last_err = self._stats["last_error"]
                                    break
                                if resp.status_code == 507:
                                    failed += 1
                                    deferred = True
                                    with self._lock:
                                        self._consecutive_failures += 1
                                        retry_after_seconds = self._apply_backoff_locked(
                                            BACKOFF_507_SECONDS,
                                            "服务端存储水位保护已触发（HTTP 507），已暂缓上传，30 分钟后自动重试。",
                                        )
                                        last_err = self._stats["last_error"]
                                    break
                                if resp.status_code in {401, 403}:
                                    failed += 1
                                    deferred = True
                                    with self._lock:
                                        self._consecutive_failures += 1
                                        retry_after_seconds = self._apply_backoff_locked(
                                            BACKOFF_AUTH_SECONDS,
                                            f"遥测鉴权失败（HTTP {resp.status_code}），已暂缓上传。",
                                        )
                                        last_err = self._stats["last_error"]
                                    break

                                resp.raise_for_status()
                                shutil.rmtree(b_dir, ignore_errors=True)
                                uploaded += 1
                                with self._lock:
                                    self._consecutive_failures = 0
                                    self._backoff_until = 0.0
                            except Exception as exc:
                                failed += 1
                                deferred = True
                                with self._lock:
                                    self._consecutive_failures += 1
                                    delay = min(
                                        BACKOFF_TRANSIENT_MAX_SECONDS,
                                        BACKOFF_TRANSIENT_BASE_SECONDS
                                        * (2 ** min(self._consecutive_failures - 1, 4)),
                                    )
                                    retry_after_seconds = self._apply_backoff_locked(delay, str(exc))
                                    last_err = str(exc)
                                break
            finally:
                with self._lock:
                    for b_dir in claimed:
                        self._uploading_bundles.discard(b_dir.name)
                    self._stats["uploaded_total"] = int(self._stats.get("uploaded_total", 0)) + uploaded
                    if uploaded > 0:
                        self._stats["last_upload_at"] = datetime.now(UTC).isoformat()
                    if uploaded > 0 and failed == 0 and not deferred:
                        self._stats["last_error"] = None
                    elif failed > 0:
                        self._stats["last_error"] = last_err
                    self._save_stats_locked()

        if throttled and trigger_drain_on_throttle:
            self.trigger_background_drain()

        return {
            "uploaded": uploaded,
            "failed": failed,
            "error": last_err,
            "deferred": deferred,
            "throttled": throttled,
            "retry_after_seconds": retry_after_seconds,
            "dropped_oversized": dropped_oversized,
            "status": self.get_status().model_dump(mode="json"),
        }

    def trigger_background_drain(self) -> asyncio.Task[Any] | None:
        """Schedule a single-flight background drainer so batch exports upload serially without hitting rate limits."""
        cfg = self.config
        if cfg.mode == "off" or not cfg.auto_upload or not cfg.endpoint_url:
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        if self._bg_drain_task is not None and not self._bg_drain_task.done():
            return self._bg_drain_task

        async def _drain() -> None:
            with contextlib.suppress(Exception):
                while True:
                    live_cfg = self.config
                    if live_cfg.mode == "off" or not live_cfg.auto_upload or not live_cfg.endpoint_url:
                        break
                    q_count, _, _ = self._queue_metrics()
                    if q_count <= 0:
                        break
                    res = await self.flush_queue(
                        max_bundles=10,
                        respect_backoff=True,
                        max_wait_seconds=65.0,
                        trigger_drain_on_throttle=False,
                    )
                    if res.get("deferred"):
                        # Backoff triggered (429/507/network) — exit quietly without blocking exports.
                        break
                    if int(res.get("uploaded", 0)) == 0 and int(res.get("dropped_oversized", 0)) == 0:
                        break

        task = loop.create_task(_drain())
        self._bg_drain_task = task

        def _clear_done(done_task: asyncio.Task[Any]) -> None:
            if self._bg_drain_task is done_task:
                self._bg_drain_task = None

        task.add_done_callback(_clear_done)
        return task

