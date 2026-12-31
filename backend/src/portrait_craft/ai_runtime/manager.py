"""Secure manifest-driven AI model center, runtime config, and download manager."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import json
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse, urlunparse
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field

from portrait_craft.ai_runtime.cache import AssetMapCache
from portrait_craft.ai_runtime.hardware import (
    ALL_CAPABILITY_SLOTS,
    LOCAL_PRO_MIN_MB,
    TIER_ORDER,
    CapabilitySlot,
    HardwareProfiler,
    HardwareSnapshot,
    HardwareTier,
    TierMode,
    live_apple_memory,
)
from portrait_craft.ai_runtime.manifest import (
    ALLOWED_DOWNLOAD_HOSTS,
    AuxiliaryWeightFile,
    ModelCatalog,
    ModelRuntime,
    ModelSpec,
    load_builtin_manifest,
    load_extended_onnx_manifest,
    validate_commercial_compliance,
)
from portrait_craft.ai_runtime.pool import ModelPool, PoolStats, tier_downgrade_order

DownloadMirrorMode = Literal["auto", "official", "hf_mirror"]
ModelPreference = Literal["quality", "efficiency"]
ExecutionMode = Literal["serial", "auto", "resident"]
_DEFAULT_HF_MIRROR_HOST = "hf-mirror.com"
_FALLBACK_HTTP_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$", re.IGNORECASE)
_PARALLEL_MIN_BYTES_DEFAULT = 16 * 1024 * 1024
_PARALLEL_MIN_SEGMENT_BYTES_DEFAULT = 4 * 1024 * 1024
_PARALLEL_CONNECTIONS_DEFAULT = 4
_PARALLEL_CONNECTIONS_LARGE = 6
_PARALLEL_LARGE_THRESHOLD_BYTES = 256 * 1024 * 1024
_META_FLUSH_INTERVAL_BYTES = 4 * 1024 * 1024
_SLOW_SWITCH_GRACE_SECONDS_DEFAULT = 8.0
_SLOW_SWITCH_MIN_BPS_DEFAULT = 150 * 1024
_NON_EDITOR_PACK_SLOTS: frozenset[CapabilitySlot] = frozenset(
    {"face_restore", "generative_retouch", "generative_edit", "generative_relight"}
)


class _SlowDownloadError(RuntimeError):
    """Raised when a download stream stalls while a fallback mirror is available."""


class _MirrorSwitchedError(RuntimeError):
    """Raised when user changes download_mirror mid-transfer to re-route immediately."""


class _RangeNotSupportedError(RuntimeError):
    """Raised when a remote endpoint declines ranged requests during chunked download."""


def _assert_safe_redirect_url(final_url: str) -> None:
    """Verify final/redirected HTTPS destination is not localhost or private/loopback IP."""
    parsed_final = urlparse(final_url)
    final_host = (parsed_final.hostname or "").strip("[]").lower()
    if parsed_final.scheme != "https" or not final_host or final_host == "localhost":
        raise ModelSecurityError(f"Insecure redirect blocked: {final_url}")
    try:
        ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(
            final_host
        )
    except ValueError:
        ip_obj = None
    if ip_obj is not None and (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
    ):
        raise ModelSecurityError(f"Private/loopback redirect blocked: {final_url}")


def _part_meta_path(part_path: Path) -> Path:
    return part_path.with_suffix(part_path.suffix + ".meta")


def _read_part_progress(part_path: Path, meta_path: Path | None = None) -> int:
    """Return actual downloaded byte count for either a ranged `.part`+`.meta` or legacy `.part`."""
    resolved_meta = meta_path or _part_meta_path(part_path)
    if resolved_meta.is_file():
        try:
            raw = json.loads(resolved_meta.read_text(encoding="utf-8"))
            segments = raw.get("segments")
            if isinstance(segments, list):
                return sum(max(0, int(seg.get("written", 0))) for seg in segments if isinstance(seg, dict))
        except (OSError, ValueError, TypeError):
            return 0
    return part_path.stat().st_size if part_path.is_file() else 0


def _save_part_meta(
    meta_path: Path,
    total_bytes: int,
    expected_sha256: str,
    segments: list[dict[str, int]],
) -> None:
    payload = {
        "total_bytes": total_bytes,
        "expected_sha256": expected_sha256,
        "segments": segments,
    }
    tmp_path = meta_path.with_suffix(meta_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, meta_path)


def _load_valid_segments(
    part_path: Path,
    meta_path: Path,
    file_total: int,
    expected_sha256: str,
) -> list[dict[str, int]] | None:
    if not (meta_path.is_file() and part_path.is_file()):
        return None
    try:
        if part_path.stat().st_size != file_total:
            return None
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(raw.get("total_bytes", -1)) != file_total:
            return None
        if raw.get("expected_sha256") != expected_sha256:
            return None
        raw_segments = raw.get("segments")
        if not isinstance(raw_segments, list) or not raw_segments:
            return None
        segments: list[dict[str, int]] = []
        cursor = 0
        for item in raw_segments:
            if not isinstance(item, dict):
                return None
            start = int(item["start"])
            end = int(item["end"])
            written = int(item["written"])
            seg_len = end - start + 1
            if start != cursor or seg_len <= 0 or written < 0 or written > seg_len:
                return None
            segments.append({"start": start, "end": end, "written": written})
            cursor = end + 1
        if cursor != file_total:
            return None
        return segments
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _build_segments(
    file_total: int,
    num_connections: int,
    min_segment_bytes: int,
    *,
    contiguous_prefix: int = 0,
) -> list[dict[str, int]]:
    segments: list[dict[str, int]] = []
    prefix = max(0, min(contiguous_prefix, file_total))
    if prefix > 0:
        segments.append({"start": 0, "end": prefix - 1, "written": prefix})
    remaining = file_total - prefix
    if remaining <= 0:
        return segments
    seg_count = max(1, min(num_connections, remaining // max(1, min_segment_bytes)))
    base_size, extra = divmod(remaining, seg_count)
    offset = prefix
    for idx in range(seg_count):
        seg_len = base_size + (1 if idx < extra else 0)
        segments.append({"start": offset, "end": offset + seg_len - 1, "written": 0})
        offset += seg_len
    return segments


class _SpeedTracker:
    """Sliding-window throughput estimator for live UI speed/ETA and slow-mirror detection."""

    def __init__(self, window_seconds: float = 3.0) -> None:
        self._window = window_seconds
        self._samples: list[tuple[float, int]] = []
        self._started_at = time.monotonic()
        self._session_bytes = 0

    def record(self, delta_bytes: int, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else now
        if delta_bytes > 0:
            self._session_bytes += delta_bytes
            self._samples.append((ts, delta_bytes))
        cutoff = ts - self._window
        while len(self._samples) > 1 and self._samples[0][0] < cutoff:
            self._samples.pop(0)
        if not self._samples:
            return 0.0
        span = max(0.25, ts - max(self._started_at, cutoff))
        return sum(b for _, b in self._samples) / span

    def session_elapsed(self, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else now
        return max(0.0, ts - self._started_at)

    def session_avg_speed(self, now: float | None = None) -> float:
        elapsed = self.session_elapsed(now)
        if elapsed <= 0.0:
            return 0.0
        return self._session_bytes / elapsed


class ModelSecurityError(ValueError):
    """Raised when a model request violates manifest allowlist or path-safety rules."""


def _normalize_mirror_host(raw: str, allowed_hosts: frozenset[str]) -> str:
    candidate = raw.strip()
    if "://" in candidate:
        parsed = urlparse(candidate)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ModelSecurityError(f"Mirror URL must use HTTPS with a valid host: {raw!r}")
        host = parsed.hostname.lower()
    else:
        host = candidate.strip("/").lower()
    if not host or host not in allowed_hosts:
        raise ModelSecurityError(f"Blocked unapproved mirror host: {host!r}")
    return host


def resolve_download_urls(
    raw_url: str,
    mirror_mode: DownloadMirrorMode = "auto",
    *,
    env_mirror_host: str | None = None,
    allowed_hosts: frozenset[str] = ALLOWED_DOWNLOAD_HOSTS,
) -> list[str]:
    """Build ordered HTTPS candidate URLs for model downloads with allowlisted HF mirror fallback."""
    parsed = urlparse(raw_url)
    raw_host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or raw_host not in allowed_hosts:
        raise ModelSecurityError(f"Blocked unapproved model download host: {raw_host!r}")

    raw_env = env_mirror_host if env_mirror_host is not None else os.environ.get("PORTRAIT_CRAFT_HF_MIRROR")
    resolved_env_host: str | None = None
    if raw_env is not None and raw_env.strip():
        resolved_env_host = _normalize_mirror_host(raw_env, allowed_hosts)

    if raw_host != "huggingface.co":
        return [raw_url]

    mirror_host = resolved_env_host or _DEFAULT_HF_MIRROR_HOST
    if mirror_host not in allowed_hosts:
        raise ModelSecurityError(f"Blocked unapproved mirror host: {mirror_host!r}")
    mirrored = urlunparse(parsed._replace(netloc=mirror_host))

    if mirror_mode == "official":
        return [raw_url]
    if mirror_mode == "hf_mirror":
        return [mirrored]
    if resolved_env_host is not None:
        return [mirrored] if mirrored == raw_url else [mirrored, raw_url]
    return [raw_url] if mirrored == raw_url else [raw_url, mirrored]


class RuntimeConfig(BaseModel):
    """Persisted user runtime configuration for hardware tier, scheduling mode, and per-slot overrides."""

    tier_override: TierMode = "auto"
    model_preference: ModelPreference = "quality"
    execution_mode: ExecutionMode = "serial"
    slot_overrides: dict[CapabilitySlot, str | None] = Field(default_factory=dict)
    idle_unload_seconds: float = Field(default=180.0, ge=15.0, le=3600.0)
    download_mirror: DownloadMirrorMode = "auto"
    commercial_only: bool = False


class DownloadProgress(BaseModel):
    """Real-time progress state for a single model download."""

    model_id: str
    status: LiteralStatus = "idle"
    downloaded_bytes: int = 0
    total_bytes: int = 0
    progress: float = 0.0
    speed_bytes_per_sec: float = 0.0
    eta_seconds: float | None = None
    active_source: str | None = None
    error: str | None = None
    verified_sha256: str | None = None


LiteralStatus = str  # "idle" | "queued" | "downloading" | "verifying" | "completed" | "failed" | "cancelled"


def default_models_root() -> Path:
    """Resolve safe user-local directory for downloaded weights (never inside Git repo)."""
    override = os.environ.get("PORTRAIT_CRAFT_MODELS_DIR")
    if override:
        return Path(override).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return (Path(local_app_data) / "PortraitCraft" / "models").resolve()
    xdg_data = os.environ.get("XDG_DATA_HOME")
    if xdg_data:
        return (Path(xdg_data) / "PortraitCraft" / "models").resolve()
    return (Path.home() / ".local" / "share" / "PortraitCraft" / "models").resolve()


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class ModelManager:
    """Coordinates hardware profiling, model downloads, runtime config, pool, and cache."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        cache_dir: Path | None = None,
        profiler: HardwareProfiler | None = None,
        catalog: ModelCatalog | None = None,
        extra_catalog: ModelCatalog | None = None,
        pool: ModelPool | None = None,
        map_cache: AssetMapCache | None = None,
        http_client_factory: Callable[[], httpx.AsyncClient] | None = None,
        allow_custom_url_hosts: set[str] | None = None,
        strict_commercial_edition: bool | None = None,
    ) -> None:
        from portrait_craft.core.edition import get_edition_policy

        self._strict_commercial_edition = (
            get_edition_policy().commercial_only_locked
            if strict_commercial_edition is None
            else bool(strict_commercial_edition)
        )
        self.models_dir = (models_dir or default_models_root()).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        resolved_cache = (cache_dir or (self.models_dir.parent / "cache")).resolve()
        self.profiler = profiler or HardwareProfiler()
        self._base_catalog = catalog if catalog is not None else load_builtin_manifest(require_commercial=True)
        if self._strict_commercial_edition and extra_catalog is not None:
            non_comm = validate_commercial_compliance(extra_catalog)
            if non_comm:
                raise ModelSecurityError(
                    "Commercial edition forbids registering non-commercial extra_catalog models."
                )
        self._explicit_extra_catalog = extra_catalog
        self._extended_overlay_catalog = (
            load_extended_onnx_manifest()
            if (not self._strict_commercial_edition and catalog is None and extra_catalog is None)
            else None
        )
        self.catalog = (
            self._base_catalog.merged(extra_catalog)
            if extra_catalog is not None
            else self._base_catalog
        )
        self._config_path = self.models_dir / "ai_runtime_config.json"
        self._config = self._load_config()
        self._rebuild_active_catalog()
        self._snapshot_lock = threading.Lock()
        self._cloud_vram_total_mb: int | None = None
        self._snapshot = self.profiler.profile(tier_override=self._config.tier_override)
        budget_mb, max_loaded, keep_resident, serial_mode = self._resolve_pool_settings(self._snapshot)
        self.pool = pool or ModelPool(
            vram_budget_mb=budget_mb,
            max_loaded_models=max_loaded,
            keep_resident=keep_resident,
            serial_mode=serial_mode,
            unified_memory=self._snapshot.gpu.vendor == "apple",
            idle_unload_seconds=self._config.idle_unload_seconds,
        )
        self.map_cache = map_cache or AssetMapCache(cache_dir=resolved_cache)
        self._http_client_factory = http_client_factory
        self._allowed_hosts = frozenset(
            ALLOWED_DOWNLOAD_HOSTS | {h.lower() for h in (allow_custom_url_hosts or set())}
        )
        self._download_lock = threading.Lock()
        self._bundle_lock = threading.Lock()
        self._bundle_status: dict[str, tuple[str, bool]] = {}
        self._downloads: dict[str, DownloadProgress] = {}
        self._download_tasks: dict[str, asyncio.Task[Any]] = {}
        self._download_semaphores: dict[int, asyncio.Semaphore] = {}
        self._max_concurrent_downloads = 2
        self._parallel_min_bytes = _PARALLEL_MIN_BYTES_DEFAULT
        self._parallel_min_segment_bytes = _PARALLEL_MIN_SEGMENT_BYTES_DEFAULT
        self._parallel_connections_default = _PARALLEL_CONNECTIONS_DEFAULT
        self._parallel_connections_large = _PARALLEL_CONNECTIONS_LARGE
        self._slow_switch_grace_seconds = _SLOW_SWITCH_GRACE_SECONDS_DEFAULT
        self._slow_switch_min_bps = _SLOW_SWITCH_MIN_BPS_DEFAULT
        self._preferred_auto_host: str | None = None

    def enforce_commercial_edition_lock(self) -> None:
        """Irreversibly lock this ModelManager instance to strict commercial-only mode."""
        self._strict_commercial_edition = True
        self._extended_overlay_catalog = None
        if not self._config.commercial_only:
            self._config = self._config.model_copy(
                update={
                    "commercial_only": True,
                    "slot_overrides": self._commercial_overrides(self._config.slot_overrides),
                }
            )
        self._rebuild_active_catalog(commercial_only=True)
        for loaded_item in self.pool.status().loaded_models:
            lid = str(loaded_item.get("model_id", ""))
            spec = self.catalog.get(lid)
            if spec is None or not spec.is_commercial_safe:
                self.pool.unload(lid)

    @property
    def strict_commercial_edition(self) -> bool:
        return self._strict_commercial_edition

    def _rebuild_active_catalog(self, *, commercial_only: bool | None = None) -> None:
        """Overlay optional extended ONNX weights whenever user disables commercial_only."""
        if self._explicit_extra_catalog is not None:
            self.catalog = self._base_catalog.merged(self._explicit_extra_catalog)
            return
        strict = True if self._strict_commercial_edition else (
            self._config.commercial_only if commercial_only is None else commercial_only
        )
        if not strict and self._extended_overlay_catalog is not None:
            self.catalog = self._base_catalog.merged(self._extended_overlay_catalog)
        else:
            self.catalog = self._base_catalog

    def _resolve_pool_settings(self, snapshot: HardwareSnapshot) -> tuple[int, int, bool, bool]:
        """Derive (vram_budget_mb, max_loaded_models, keep_resident, serial_mode) from execution_mode."""
        active = snapshot.active_profile
        mode = self._config.execution_mode
        if snapshot.gpu.vendor == "apple":
            # Even a CPU retry allocates from the same physical pool as Metal and photo buffers.
            # Keep a single active model on 8/16 GB Macs, including after importing a resident preset.
            if snapshot.ram_total_mb < 24576:
                return active.vram_budget_mb, 1, False, True
            if mode == "serial":
                return active.vram_budget_mb, min(active.max_loaded_models, 2), False, True
        if mode == "serial":
            vram = snapshot.gpu.vram_total_mb
            # Strict serial mode only runs one heavy GPU model at a time, so 8 GB cards
            # (e.g. RTX 2080) can safely dedicate ~82% VRAM (~6.5 GB) and 12 GB cards ~9.5 GB.
            if vram >= 10752:
                serial_budget = max(active.vram_budget_mb, min(9728, int(vram * 0.82)))
            elif vram >= LOCAL_PRO_MIN_MB:
                serial_budget = max(active.vram_budget_mb, min(6656, int(vram * 0.82)))
            else:
                serial_budget = active.vram_budget_mb
            return serial_budget, max(3, active.max_loaded_models), False, True
        if mode == "resident":
            return active.vram_budget_mb, max(4, active.max_loaded_models), True, False
        return active.vram_budget_mb, active.max_loaded_models, active.keep_resident, False

    def _load_config(self) -> RuntimeConfig:
        if self._config_path.is_file():
            try:
                raw = json.loads(self._config_path.read_text(encoding="utf-8"))
                config = RuntimeConfig.model_validate(raw)
                if self._strict_commercial_edition:
                    config = config.model_copy(update={"commercial_only": True})
                if config.commercial_only:
                    config.slot_overrides = self._commercial_overrides(config.slot_overrides)
                return config
            except (OSError, ValueError):
                pass
        return RuntimeConfig(commercial_only=self._strict_commercial_edition)

    def _save_config(self) -> None:
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._config_path.with_suffix(".tmp.json")
        tmp.write_text(self._config.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, self._config_path)

    def _commercial_overrides(
        self, overrides: dict[CapabilitySlot, str | None],
    ) -> dict[CapabilitySlot, str | None]:
        return {
            slot: model_id
            for slot, model_id in overrides.items()
            if model_id is not None
            and (spec := self.catalog.get(model_id)) is not None
            and spec.slot == slot
            and spec.is_commercial_safe
        }

    def refresh_hardware(self, *, cloud_vram_total_mb: int | None = None) -> HardwareSnapshot:
        with self._snapshot_lock:
            if cloud_vram_total_mb is not None:
                self._cloud_vram_total_mb = cloud_vram_total_mb if cloud_vram_total_mb > 0 else None
            self._snapshot = self.profiler.profile(
                tier_override=self._config.tier_override,
                cloud_vram_total_mb=self._cloud_vram_total_mb,
            )
            budget_mb, max_loaded, keep_resident, serial_mode = self._resolve_pool_settings(self._snapshot)
            self.pool.configure(
                vram_budget_mb=budget_mb,
                max_loaded_models=max_loaded,
                keep_resident=keep_resident,
                serial_mode=serial_mode,
            )
            return self._snapshot

    @property
    def snapshot(self) -> HardwareSnapshot:
        with self._snapshot_lock:
            return self._snapshot

    @property
    def config(self) -> RuntimeConfig:
        return self._config

    def _validate_model_id(
        self,
        model_id: str,
        *,
        enforce_commercial: bool = False,
    ) -> ModelSpec:
        spec = self.catalog.get(model_id)
        if spec is None:
            raise ModelSecurityError(
                f"Model '{model_id}' is not registered in models_manifest.json."
            )
        if enforce_commercial and not spec.is_commercial_safe:
            raise ModelSecurityError(
                f"Model '{model_id}' ({spec.license}, tier={spec.license_tier}) is blocked under "
                "commercial_only compliance policy."
            )
        parsed = urlparse(spec.url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or host not in self._allowed_hosts:
            raise ModelSecurityError(f"Blocked unapproved model download host: {host!r}")
        for aux in spec.auxiliary_files:
            aux_parsed = urlparse(aux.url)
            aux_host = (aux_parsed.hostname or "").lower()
            if aux_parsed.scheme != "https" or aux_host not in self._allowed_hosts:
                raise ModelSecurityError(f"Blocked unapproved auxiliary download host: {aux_host!r}")
        return spec

    def resolve_model_path(self, spec: ModelSpec) -> Path:
        """Resolve local model file path strictly within `self.models_dir`."""
        model_root = (self.models_dir / spec.id).resolve()
        if not model_root.is_relative_to(self.models_dir):
            raise ModelSecurityError(f"Path traversal detected for model id '{spec.id}'.")
        target = (model_root / spec.filename).resolve()
        if not target.is_relative_to(model_root):
            raise ModelSecurityError(f"Path traversal detected for filename '{spec.filename}'.")
        return target

    def resolve_auxiliary_path(self, spec: ModelSpec, aux: AuxiliaryWeightFile) -> Path:
        """Resolve an auxiliary weight file path strictly within `self.models_dir / spec.id`."""
        model_root = (self.models_dir / spec.id).resolve()
        if not model_root.is_relative_to(self.models_dir):
            raise ModelSecurityError(f"Path traversal detected for model id '{spec.id}'.")
        target = (model_root / aux.filename).resolve()
        if not target.is_relative_to(model_root):
            raise ModelSecurityError(f"Path traversal detected for auxiliary filename '{aux.filename}'.")
        return target

    def resolve_auxiliary_by_role(self, spec: ModelSpec, role: str) -> Path | None:
        """Return installed auxiliary weight path matching `role`, if present on disk."""
        if not self._bundle_ready(spec):
            return None
        for aux in spec.auxiliary_files:
            if aux.role == role:
                path = self.resolve_auxiliary_path(spec, aux)
                if path.is_file() and path.stat().st_size > 0:
                    return path
        return None

    def is_installed(self, model_id: str) -> bool:
        return self.installed_path(model_id) is not None

    def _weights(self, spec: ModelSpec) -> list[tuple[Path, ModelSpec | AuxiliaryWeightFile]]:
        return [
            (self.resolve_model_path(spec), spec),
            *((self.resolve_auxiliary_path(spec, aux), aux) for aux in spec.auxiliary_files),
        ]

    def _resume_bytes(self, spec: ModelSpec) -> int:
        """Include earlier components when resuming or cancelling a decoder download."""
        completed = 0
        weights = self._weights(spec)
        for index, (path, item) in enumerate(weights):
            partial = _read_part_progress(path.with_suffix(path.suffix + ".part"))
            if partial or index == len(weights) - 1:
                return completed + partial
            try:
                if path.stat().st_size != item.size_bytes:
                    return completed
            except OSError:
                return completed
            completed += item.size_bytes
        return completed

    @staticmethod
    def _weight_stamp(path: Path, expected_sha: str) -> tuple[str, str, int, int, int, int]:
        stat = path.stat()
        return path.name, expected_sha, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino

    # Diagnostics must not add or invalidate receipts in an existing model library.
    _write_receipts = True

    def _bundle_ready(
        self, spec: ModelSpec, *, verified: list[tuple[str, str, int, int, int, int]] | None = None,
    ) -> bool:
        """An encoder and all its sidecars become usable as one verified set.

        Receipts are keyed by the manifest hashes and the identity of every
        file. Hand-copied bundles are verified once. Polling only stats files.
        """
        if not spec.auxiliary_files:
            return True
        weights = self._weights(spec)
        receipt = weights[0][0].parent / ".installed.json"
        with self._bundle_lock:
            try:
                stamps = [self._weight_stamp(path, item.sha256) for path, item in weights]
                if any(stamp[2] != item.size_bytes for stamp, (_, item) in zip(stamps, weights, strict=True)):
                    return False
                fingerprint = json.dumps(stamps, separators=(",", ":"))
                cached = self._bundle_status.get(spec.id)
                if verified is not None:
                    if stamps != verified:
                        return False
                    valid = True
                elif cached and cached[0] == fingerprint:
                    return cached[1]
                elif receipt.is_file() and receipt.read_bytes() == fingerprint.encode():
                    self._bundle_status[spec.id] = (fingerprint, True)
                    return True
                else:
                    valid = all(_sha256_file(path) == item.sha256 for path, item in weights)
                    if stamps != [self._weight_stamp(path, item.sha256) for path, item in weights]:
                        return False
                self._bundle_status[spec.id] = (fingerprint, valid)
            except OSError:
                return False
            if valid and self._write_receipts:
                tmp = receipt.with_suffix(f".{uuid4().hex}.tmp")
                try:
                    tmp.write_bytes(fingerprint.encode())
                    os.replace(tmp, receipt)
                except OSError:
                    # Read-only manual installations can still use the in-memory result.
                    with contextlib.suppress(OSError):
                        tmp.unlink(missing_ok=True)
            return valid

    def installed_path(self, model_id: str) -> Path | None:
        spec = self.catalog.get(model_id)
        if spec is None:
            return None
        path = self.resolve_model_path(spec)
        try:
            return path if path.is_file() and path.stat().st_size > 0 and self._bundle_ready(spec) else None
        except OSError:
            return None

    def recommended_models_for_tier(
        self,
        tier: HardwareTier | None = None,
        *,
        commercial_only: bool | None = None,
    ) -> dict[CapabilitySlot, str | None]:
        """Resolve model recommendations within the selected hardware tier and user preference."""
        snap = self.snapshot
        chosen_tier: HardwareTier = tier or snap.effective_tier
        if chosen_tier not in TIER_ORDER:
            raise ModelSecurityError(f"Invalid tier: {chosen_tier!r}")
        if self._config.model_preference == "efficiency" and chosen_tier in (
            "pro",
            "pro_max",
            "ultra",
            "cloud_studio",
            "cloud_flagship",
        ):
            chosen_tier = "standard"
        enforce_commercial = (
            True
            if self._strict_commercial_edition
            else (self._config.commercial_only if commercial_only is None else commercial_only)
        )
        raw_map = dict(snap.profiles[chosen_tier].recommended_models)
        if not enforce_commercial:
            # Fill slots left empty in commercial-only tier profiles (e.g. face_parsing, face_restore)
            # from the active extended catalog so personal/extended mode uses real AI models instead of fallback.
            tier_ladder = [chosen_tier, *tier_downgrade_order(chosen_tier)]
            for slot in ALL_CAPABILITY_SLOTS:
                if raw_map.get(slot):
                    continue
                slot_specs = self.catalog.for_slot(slot)
                if not slot_specs:
                    continue
                picked_ext: str | None = None
                for t in tier_ladder:
                    for spec in slot_specs:
                        if t in spec.recommended_tiers:
                            picked_ext = spec.id
                            break
                    if picked_ext is not None:
                        break
                raw_map[slot] = picked_ext
            return raw_map

        safe_map: dict[CapabilitySlot, str | None] = {}
        for slot in ALL_CAPABILITY_SLOTS:
            rec_id = raw_map.get(slot)
            if rec_id:
                spec = self.catalog.get(rec_id)
                if spec is not None and spec.is_commercial_safe:
                    safe_map[slot] = rec_id
                    continue
            # Fall back down the tier ladder first, then pick best commercial-safe model in the slot
            picked: str | None = None
            for lower_tier in tier_downgrade_order(chosen_tier):
                cand_id = snap.profiles[lower_tier].recommended_models.get(slot)
                if not cand_id:
                    continue
                cand_spec = self.catalog.get(cand_id)
                if cand_spec is not None and cand_spec.is_commercial_safe:
                    picked = cand_id
                    break
            if picked is None:
                tier_idx = TIER_ORDER.index(chosen_tier)
                commercial_in_slot = [
                    s
                    for s in self.catalog.for_slot(slot, commercial_only=True)
                    if TIER_ORDER.index(s.tier) <= tier_idx
                ]
                if commercial_in_slot:
                    commercial_in_slot.sort(key=lambda s: TIER_ORDER.index(s.tier), reverse=True)
                    picked = commercial_in_slot[0].id
            safe_map[slot] = picked
        return safe_map

    def set_runtime_config(
        self,
        *,
        tier_override: TierMode | None = None,
        model_preference: ModelPreference | None = None,
        execution_mode: ExecutionMode | None = None,
        slot_overrides: dict[CapabilitySlot, str | None] | None = None,
        clear_slot_overrides: bool = False,
        download_mirror: DownloadMirrorMode | None = None,
        commercial_only: bool | None = None,
    ) -> HardwareSnapshot:
        update_data: dict[str, Any] = {}
        if self._strict_commercial_edition and commercial_only is False:
            raise ModelSecurityError(
                "Commercial edition locks commercial_only=True; non-commercial research weights cannot be unlocked."
            )
        next_commercial_only = (
            True
            if self._strict_commercial_edition
            else (self._config.commercial_only if commercial_only is None else bool(commercial_only))
        )
        if commercial_only is not None:
            update_data["commercial_only"] = next_commercial_only
        # Refresh catalog visibility before validating slot_overrides so extended models can be selected atomically.
        self._rebuild_active_catalog(commercial_only=next_commercial_only)
        try:
            if tier_override is not None:
                update_data["tier_override"] = tier_override
            if model_preference is not None:
                update_data["model_preference"] = model_preference
            if execution_mode is not None:
                update_data["execution_mode"] = execution_mode
            if download_mirror is not None:
                update_data["download_mirror"] = download_mirror
                self._preferred_auto_host = None
            if clear_slot_overrides:
                update_data["slot_overrides"] = {}
            elif slot_overrides is not None or commercial_only is True:
                merged = dict(self._config.slot_overrides)
                for slot, mid in (slot_overrides or {}).items():
                    if mid is None or mid == "auto":
                        merged.pop(slot, None)
                    else:
                        spec = self._validate_model_id(mid)
                        if spec.slot != slot:
                            raise ModelSecurityError(
                                f"Model '{mid}' belongs to slot '{spec.slot}', not '{slot}'."
                            )
                        if next_commercial_only and not spec.is_commercial_safe:
                            raise ModelSecurityError(
                                f"Model '{mid}' ({spec.license}) is non-commercial. "
                                "Disable 'commercial_only' to unlock non-commercial research weights."
                            )
                        merged[slot] = mid
                update_data["slot_overrides"] = self._commercial_overrides(merged) if next_commercial_only else merged
        except Exception:
            self._rebuild_active_catalog()
            raise
        self._config = self._config.model_copy(update=update_data)
        self._rebuild_active_catalog()
        if next_commercial_only:
            # Unload any non-commercial model that was previously resident in VRAM.
            for loaded_item in self.pool.status().loaded_models:
                lid = str(loaded_item.get("model_id", ""))
                spec = self.catalog.get(lid)
                if spec is None or not spec.is_commercial_safe:
                    self.pool.unload(lid)
        self._save_config()
        return self.refresh_hardware()

    def resolve_slot_candidates(
        self,
        slot: CapabilitySlot,
        *,
        runtime: ModelRuntime | None = "onnx",
    ) -> list[tuple[ModelSpec, Path]]:
        """Return ordered `(ModelSpec, path)` fallback chain for a capability slot.

        1. Explicit user slot override (if set & installed)
        2. Active tier recommended model (honoring commercial_only policy)
        3. Lower tiers descending (`T6 -> ... -> T0`) any installed model in the slot
        """
        return [
            (spec, path) for spec in self._slot_specs(slot, runtime)
            if (path := self.installed_path(spec.id)) is not None
        ]

    def _slot_specs(self, slot: CapabilitySlot, runtime: ModelRuntime | None) -> list[ModelSpec]:
        """Share preference and licensing order between inference and model status."""
        snap = self.snapshot
        enforce_commercial = self._config.commercial_only
        ordered_ids: list[str] = []
        override_id = self._config.slot_overrides.get(slot)
        if override_id:
            ordered_ids.append(override_id)

        active_rec = self.recommended_models_for_tier(snap.effective_tier).get(slot)
        if active_rec and active_rec not in ordered_ids:
            ordered_ids.append(active_rec)

        for tier in tier_downgrade_order(snap.effective_tier):
            rec = self.recommended_models_for_tier(tier).get(slot)
            if rec and rec not in ordered_ids:
                ordered_ids.append(rec)

        # Also allow any other installed model in the same slot as last-resort fallback.
        for spec in self.catalog.for_slot(slot, runtime=runtime):
            if spec.id not in ordered_ids:
                ordered_ids.append(spec.id)

        candidates: list[ModelSpec] = []
        for mid in ordered_ids:
            spec = self.catalog.get(mid)
            if spec is None or spec.slot != slot:
                continue
            if runtime is not None and spec.runtime != runtime:
                continue
            if enforce_commercial and not spec.is_commercial_safe:
                continue
            # These GGUFs cannot run the pinned Metal program, even when carried
            # over from a Windows installation. Keep them visible for file management.
            if snap.gpu.vendor == "apple" and spec.preprocess.get("pipeline_style") == "seedvr2_gguf":
                continue
            candidates.append(spec)
        return candidates

    def active_slot_states(
        self, *, pool_stats: PoolStats | None = None, installed_ids: set[str] | None = None,
    ) -> dict[CapabilitySlot, dict[str, Any]]:
        snap = self.snapshot
        recommended_map = self.recommended_models_for_tier(snap.effective_tier)
        if pool_stats is None:
            pool_stats = self.pool.status()
        loaded_ids = {m["model_id"] for m in pool_stats.loaded_models}
        fallback_labels: dict[CapabilitySlot, str] = {
            "matte": "v3-mediapipe-opencv",
            "face_parsing": "v3-mediapipe-opencv",
            "human_parsing": "v3-mediapipe-multiclass",
            "face_detector": "v3-mediapipe-facemesh",
            "demographics": "v3-geometric-demographics",
            "scene_parsing": "v4-depth-color-sky",
            "depth": "v3-mediapipe-opencv",
            "inpaint": "v3-mediapipe-opencv",
            "relight": "v4-depth-physics-relight",
            "restore": "v3-guided-denoise",
            "face_restore": "v3-unsharp-preserve",
            "face_embed": "v3-local-geometry-embed",
            "body_pose": "v3-mediapipe-pose-33",
            "interactive_seg": "v3-grabcut-brush-mask",
            "generative_retouch": "v3-trueskin-freq-sep",
            "generative_edit": "disabled-commercial-local",
            "generative_relight": "v4-physical-3d-relight",
            "neural_color_match": "pc-neural-color-lut-v1",
            "culling_iq": "v3-ear-sharpness-cull",
            "vlm_agent": "v3-offline-rule-agent",
        }
        builtin_micro_map: dict[CapabilitySlot, str] = {
            "face_parsing": "mediapipe-hair+facemesh-478",
            "face_restore": "pc_face_restore_unet_v1",
            "neural_color_match": "pc_neural_color_lut_v1",
            "culling_iq": "pc_portrait_iqa_v1+face_landmarker_v2",
            "body_pose": "hand_landmarker_21pt+pose_33pt",
            "generative_retouch": "pc_skin_unet_v2",
        }
        states: dict[CapabilitySlot, dict[str, Any]] = {}
        available = self.is_installed if installed_ids is None else installed_ids.__contains__
        for slot in ALL_CAPABILITY_SLOTS:
            override_id = self._config.slot_overrides.get(slot)
            target_id = override_id or recommended_map.get(slot)
            active_spec = next((spec for spec in self._slot_specs(slot, None) if available(spec.id)), None)
            states[slot] = {
                "slot": slot,
                "target_model_id": target_id,
                "override_model_id": override_id,
                "active_model_id": active_spec.id if active_spec else None,
                "active_model_name": active_spec.name if active_spec else None,
                "installed": active_spec is not None,
                "loaded_in_vram": bool(active_spec and active_spec.id in loaded_ids),
                "fallback_engine": fallback_labels[slot],
                "builtin_micro_model": builtin_micro_map.get(slot),
            }
        return states

    def compliance_audit(self) -> dict[str, Any]:
        """Return structured commercial licensing audit for the active catalog and configuration."""
        tier_counts: dict[str, int] = {
            "commercial_safe": 0,
            "conditional_community": 0,
            "personal_non_commercial": 0,
        }
        for spec in self.catalog.models:
            tier_counts[spec.license_tier] = tier_counts.get(spec.license_tier, 0) + 1
        violations = validate_commercial_compliance(self.catalog)
        active_catalog = (
            self.catalog.commercial_subset() if self._config.commercial_only else self.catalog
        )
        active_violations = validate_commercial_compliance(active_catalog)
        return {
            "edition": "commercial" if self._strict_commercial_edition else "personal",
            "commercial_only": self._config.commercial_only,
            "commercial_only_locked": self._strict_commercial_edition,
            "catalog_commercial_compliant": len(violations) == 0,
            "active_policy_compliant": len(active_violations) == 0,
            "catalog_model_count": len(self.catalog.models),
            "commercial_safe_count": tier_counts["commercial_safe"],
            "counts_by_license_tier": tier_counts,
            "violations": active_violations if self._config.commercial_only else violations,
        }

    def verify_model(self, model_id: str) -> dict[str, Any]:
        spec = self._validate_model_id(model_id)
        path = self.resolve_model_path(spec)
        if not path.is_file():
            return {"model_id": model_id, "installed": False, "verified": False, "reason": "not_installed"}
        actual = _sha256_file(path)
        primary_verified = actual == spec.sha256
        aux_results: list[dict[str, Any]] = []
        aux_all_ok = True
        for aux in spec.auxiliary_files:
            aux_path = self.resolve_auxiliary_path(spec, aux)
            if not aux_path.is_file():
                aux_all_ok = False
                aux_results.append(
                    {
                        "role": aux.role,
                        "filename": aux.filename,
                        "installed": False,
                        "verified": False,
                        "expected_sha256": aux.sha256,
                    }
                )
                continue
            aux_sha = _sha256_file(aux_path)
            ok = aux_sha == aux.sha256
            if not ok:
                aux_all_ok = False
            aux_results.append(
                {
                    "role": aux.role,
                    "filename": aux.filename,
                    "installed": True,
                    "verified": ok,
                    "expected_sha256": aux.sha256,
                    "actual_sha256": aux_sha,
                    "size_bytes": aux_path.stat().st_size,
                }
            )
        result: dict[str, Any] = {
            "model_id": model_id,
            "installed": primary_verified and aux_all_ok,
            "verified": primary_verified and aux_all_ok,
            "expected_sha256": spec.sha256,
            "actual_sha256": actual,
            "size_bytes": path.stat().st_size,
        }
        if aux_results:
            result["auxiliary_files"] = aux_results
            if not result["verified"] and self._write_receipts:
                with self._bundle_lock:
                    self._bundle_status.pop(spec.id, None)
                    with contextlib.suppress(OSError):
                        (path.parent / ".installed.json").unlink(missing_ok=True)
        return result

    def delete_model(self, model_id: str) -> dict[str, Any]:
        spec = self._validate_model_id(model_id)
        self.pool.unload(spec.id)
        target = self.resolve_model_path(spec)
        deleted = False
        if target.is_file():
            target.unlink()
            deleted = True
        part = target.with_suffix(target.suffix + ".part")
        if part.is_file():
            part.unlink()
        part_meta = _part_meta_path(part)
        part_meta.unlink(missing_ok=True)
        part_meta.with_suffix(part_meta.suffix + ".tmp").unlink(missing_ok=True)
        for aux in spec.auxiliary_files:
            aux_path = self.resolve_auxiliary_path(spec, aux)
            if aux_path.is_file():
                aux_path.unlink()
                deleted = True
            aux_part = aux_path.with_suffix(aux_path.suffix + ".part")
            if aux_part.is_file():
                aux_part.unlink()
            aux_meta = _part_meta_path(aux_part)
            aux_meta.unlink(missing_ok=True)
            aux_meta.with_suffix(aux_meta.suffix + ".tmp").unlink(missing_ok=True)
        model_dir = target.parent
        if spec.auxiliary_files:
            with self._bundle_lock:
                self._bundle_status.pop(spec.id, None)
                (model_dir / ".installed.json").unlink(missing_ok=True)
        if model_dir.is_dir() and not any(model_dir.iterdir()):
            model_dir.rmdir()
        with self._download_lock:
            self._downloads.pop(model_id, None)
        return {"model_id": model_id, "deleted": deleted}

    def _order_candidate_urls(self, raw_url: str) -> list[str]:
        urls = resolve_download_urls(
            raw_url,
            self._config.download_mirror,
            allowed_hosts=self._allowed_hosts,
        )
        if (
            self._config.download_mirror == "auto"
            and self._preferred_auto_host
            and len(urls) > 1
        ):
            preferred = self._preferred_auto_host
            promoted = [u for u in urls if (urlparse(u).hostname or "").lower() == preferred]
            others = [u for u in urls if (urlparse(u).hostname or "").lower() != preferred]
            if promoted:
                return promoted + others
        return urls

    def _should_switch_mirror(self, raw_url: str, active_candidate_url: str) -> bool:
        mode = self._config.download_mirror
        if mode == "auto":
            return False
        desired = resolve_download_urls(raw_url, mode, allowed_hosts=self._allowed_hosts)
        return bool(desired) and active_candidate_url != desired[0]

    def _update_download_progress(
        self,
        *,
        model_id: str,
        agg_written: int,
        effective_total: int,
        speed_bps: float,
        active_source: str | None,
    ) -> None:
        remaining = max(0, effective_total - agg_written)
        eta = round(remaining / speed_bps, 1) if speed_bps > 1024 else None
        with self._download_lock:
            self._downloads[model_id] = DownloadProgress(
                model_id=model_id,
                status="downloading",
                downloaded_bytes=agg_written,
                total_bytes=effective_total,
                progress=round(min(0.99, agg_written / max(1, effective_total)), 4),
                speed_bytes_per_sec=round(max(0.0, speed_bps), 1),
                eta_seconds=eta,
                active_source=active_source,
            )

    async def _stream_open_response(
        self,
        resp: httpx.Response,
        *,
        model_id: str,
        raw_url: str,
        candidate_url: str,
        part_path: Path,
        resume_from: int,
        expected_size: int,
        base_written: int,
        total_bytes_all: int,
        has_next: bool,
    ) -> None:
        content_len = resp.headers.get("content-length")
        file_total = (
            (resume_from + int(content_len))
            if content_len and content_len.isdigit()
            else expected_size
        )
        effective_total = max(total_bytes_all, base_written + file_total)
        mode = "ab" if resp.status_code == 206 and resume_from > 0 else "wb"
        written = resume_from
        source_host = (urlparse(candidate_url).hostname or "").lower() or None
        tracker = _SpeedTracker()
        last_ui_update = time.monotonic()
        with part_path.open(mode) as handle:
            async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                if not chunk:
                    continue
                if self._should_switch_mirror(raw_url, candidate_url):
                    raise _MirrorSwitchedError("Download mirror preference changed")
                handle.write(chunk)
                chunk_len = len(chunk)
                written += chunk_len
                now = time.monotonic()
                speed_bps = tracker.record(chunk_len, now)
                if now - last_ui_update >= 0.12 or written >= file_total:
                    last_ui_update = now
                    self._update_download_progress(
                        model_id=model_id,
                        agg_written=base_written + written,
                        effective_total=effective_total,
                        speed_bps=speed_bps,
                        active_source=source_host,
                    )
                if (
                    has_next
                    and file_total >= self._parallel_min_bytes
                    and tracker.session_elapsed(now) >= self._slow_switch_grace_seconds
                    and tracker.session_avg_speed(now) < self._slow_switch_min_bps
                ):
                    raise _SlowDownloadError(
                        f"Stream from {source_host} too slow ({tracker.session_avg_speed(now):.0f} B/s)"
                    )

    async def _download_parallel_ranges(
        self,
        client: httpx.AsyncClient,
        *,
        model_id: str,
        raw_url: str,
        candidate_url: str,
        part_path: Path,
        meta_path: Path,
        expected_sha256: str,
        expected_size: int,
        base_written: int,
        total_bytes_all: int,
        has_next: bool,
    ) -> bool:
        """Probe range support and download a large file concurrently across byte ranges.

        Returns True when the file has been fully written to `part_path`, or False to let
        the caller fall back to sequential streaming.
        """
        source_host = (urlparse(candidate_url).hostname or "").lower() or None
        resolved_url: str | None = None
        file_total = 0

        async with client.stream("GET", candidate_url, headers={"Range": "bytes=0-0"}) as probe:
            if probe.status_code == 416:
                return False
            if probe.status_code not in (200, 206):
                probe.raise_for_status()
            _assert_safe_redirect_url(str(probe.url))
            if probe.status_code == 200:
                # Server ignored Range header and started sending full body: consume directly.
                meta_path.unlink(missing_ok=True)
                await self._stream_open_response(
                    probe,
                    model_id=model_id,
                    raw_url=raw_url,
                    candidate_url=candidate_url,
                    part_path=part_path,
                    resume_from=0,
                    expected_size=expected_size,
                    base_written=base_written,
                    total_bytes_all=total_bytes_all,
                    has_next=has_next,
                )
                return True

            content_range = probe.headers.get("content-range", "").strip()
            match = _CONTENT_RANGE_RE.match(content_range)
            if not match:
                return False
            file_total = int(match.group(3))
            if file_total < self._parallel_min_bytes:
                return False
            resolved_url = str(probe.url)
            # Drain the 1-byte probe cleanly so keep-alive connection can be reused.
            async for _ in probe.aiter_bytes(chunk_size=1024):
                break

        effective_total = max(total_bytes_all, base_written + file_total)
        num_connections = (
            self._parallel_connections_large
            if file_total >= _PARALLEL_LARGE_THRESHOLD_BYTES
            else self._parallel_connections_default
        )

        segments = _load_valid_segments(part_path, meta_path, file_total, expected_sha256)
        if segments is None:
            legacy_prefix = (
                part_path.stat().st_size
                if (part_path.is_file() and not meta_path.is_file())
                else 0
            )
            if 0 < legacy_prefix < file_total:
                segments = _build_segments(
                    file_total,
                    num_connections,
                    self._parallel_min_segment_bytes,
                    contiguous_prefix=legacy_prefix,
                )
                with part_path.open("r+b") as prealloc:
                    prealloc.truncate(file_total)
            elif legacy_prefix == file_total:
                # Legacy sequential download already finished writing all bytes.
                return True
            else:
                segments = _build_segments(
                    file_total,
                    num_connections,
                    self._parallel_min_segment_bytes,
                )
                with part_path.open("wb") as prealloc:
                    prealloc.truncate(file_total)
            _save_part_meta(meta_path, file_total, expected_sha256, segments)

        initial_written = sum(seg["written"] for seg in segments)
        if initial_written >= file_total:
            return True

        tracker = _SpeedTracker()
        shared = {
            "written": initial_written,
            "since_meta_flush": 0,
            "last_ui_update": time.monotonic(),
        }
        self._update_download_progress(
            model_id=model_id,
            agg_written=base_written + initial_written,
            effective_total=effective_total,
            speed_bps=0.0,
            active_source=source_host,
        )

        stop_event = asyncio.Event()
        write_lock = threading.Lock()

        with part_path.open("r+b") as handle:

            async def _download_segment(seg: dict[str, int]) -> None:
                seg_len = seg["end"] - seg["start"] + 1
                if seg["written"] >= seg_len:
                    return
                use_resolved = True
                retries = 0
                max_retries = 3
                while seg["written"] < seg_len and not stop_event.is_set():
                    if self._should_switch_mirror(raw_url, candidate_url):
                        raise _MirrorSwitchedError("Download mirror preference changed")
                    req_start = seg["start"] + seg["written"]
                    req_end = seg["end"]
                    seg_url = (resolved_url if (use_resolved and resolved_url) else candidate_url)
                    try:
                        async with client.stream(
                            "GET",
                            seg_url,
                            headers={"Range": f"bytes={req_start}-{req_end}"},
                        ) as resp:
                            if resp.status_code in (401, 403, 410) and seg_url != candidate_url:
                                use_resolved = False
                                continue
                            if resp.status_code == 200:
                                raise _RangeNotSupportedError("Remote returned 200 for Range request")
                            if resp.status_code != 206:
                                resp.raise_for_status()
                            _assert_safe_redirect_url(str(resp.url))
                            cr_hdr = resp.headers.get("content-range", "").strip()
                            if cr_hdr:
                                cr_match = _CONTENT_RANGE_RE.match(cr_hdr)
                                if not cr_match or int(cr_match.group(1)) != req_start:
                                    raise _RangeNotSupportedError(
                                        f"Unexpected Content-Range '{cr_hdr}' for start {req_start}"
                                    )

                            async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                                if not chunk:
                                    continue
                                if stop_event.is_set():
                                    return
                                if self._should_switch_mirror(raw_url, candidate_url):
                                    raise _MirrorSwitchedError("Download mirror preference changed")
                                remaining_in_seg = seg["end"] - (seg["start"] + seg["written"]) + 1
                                if remaining_in_seg <= 0:
                                    break
                                if len(chunk) > remaining_in_seg:
                                    chunk = chunk[:remaining_in_seg]
                                offset = seg["start"] + seg["written"]
                                with write_lock:
                                    handle.seek(offset)
                                    handle.write(chunk)
                                chunk_len = len(chunk)
                                seg["written"] += chunk_len
                                shared["written"] += chunk_len
                                shared["since_meta_flush"] += chunk_len
                                now = time.monotonic()
                                speed_bps = tracker.record(chunk_len, now)
                                if (
                                    now - shared["last_ui_update"] >= 0.12
                                    or shared["written"] >= file_total
                                ):
                                    shared["last_ui_update"] = now
                                    self._update_download_progress(
                                        model_id=model_id,
                                        agg_written=base_written + shared["written"],
                                        effective_total=effective_total,
                                        speed_bps=speed_bps,
                                        active_source=source_host,
                                    )
                                if shared["since_meta_flush"] >= _META_FLUSH_INTERVAL_BYTES:
                                    shared["since_meta_flush"] = 0
                                    _save_part_meta(meta_path, file_total, expected_sha256, segments)
                                if (
                                    has_next
                                    and tracker.session_elapsed(now) >= self._slow_switch_grace_seconds
                                    and tracker.session_avg_speed(now) < self._slow_switch_min_bps
                                ):
                                    raise _SlowDownloadError(
                                        f"Parallel stream from {source_host} too slow "
                                        f"({tracker.session_avg_speed(now):.0f} B/s)"
                                    )
                    except (httpx.TransportError, TimeoutError):
                        use_resolved = False
                        retries += 1
                        if retries > max_retries or stop_event.is_set():
                            raise
                        await asyncio.sleep(min(2.0, 0.4 * retries))
                        continue
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code in _FALLBACK_HTTP_STATUSES and retries < max_retries:
                            use_resolved = False
                            retries += 1
                            await asyncio.sleep(min(2.0, 0.4 * retries))
                            continue
                        raise

                    if seg["written"] < seg_len and not stop_event.is_set():
                        # Early EOF before segment end: retry remaining sub-range.
                        use_resolved = False
                        retries += 1
                        if retries > max_retries:
                            raise httpx.ReadError(
                                f"Incomplete segment {seg['start']}-{seg['end']} "
                                f"({seg['written']}/{seg_len} bytes)"
                            )
                        await asyncio.sleep(min(1.5, 0.3 * retries))

            pending: set[asyncio.Task[None]] = {
                asyncio.create_task(_download_segment(seg))
                for seg in segments
                if seg["written"] < (seg["end"] - seg["start"] + 1)
            }
            first_exc: BaseException | None = None
            try:
                while pending:
                    done, pending = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_EXCEPTION
                    )
                    for task in done:
                        if task.cancelled():
                            continue
                        exc = task.exception()
                        if exc is not None:
                            if first_exc is None:
                                first_exc = exc
                            stop_event.set()
                    if first_exc is not None:
                        for task in pending:
                            task.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        raise first_exc
            finally:
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                handle.flush()
                _save_part_meta(meta_path, file_total, expected_sha256, segments)

        return True

    async def _download_single_file(
        self,
        client: httpx.AsyncClient,
        *,
        model_id: str,
        raw_url: str,
        target: Path,
        expected_sha256: str,
        expected_size: int,
        force: bool,
        base_written: int,
        total_bytes_all: int,
    ) -> tuple[str, int]:
        part_path = target.with_suffix(target.suffix + ".part")
        meta_path = _part_meta_path(part_path)
        if target.is_file() and not force:
            digest = await asyncio.to_thread(_sha256_file, target)
            if digest == expected_sha256:
                part_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                return digest, target.stat().st_size
        if force:
            target.unlink(missing_ok=True)
            part_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)

        mirror_switches = 0
        max_mirror_switches = 2
        while True:
            candidate_urls = self._order_candidate_urls(raw_url)
            switched_mirror = False
            for idx, candidate_url in enumerate(candidate_urls):
                has_next = idx < len(candidate_urls) - 1
                try:
                    use_parallel = (
                        expected_size >= self._parallel_min_bytes or meta_path.is_file()
                    )
                    if use_parallel:
                        try:
                            completed_parallel = await self._download_parallel_ranges(
                                client,
                                model_id=model_id,
                                raw_url=raw_url,
                                candidate_url=candidate_url,
                                part_path=part_path,
                                meta_path=meta_path,
                                expected_sha256=expected_sha256,
                                expected_size=expected_size,
                                base_written=base_written,
                                total_bytes_all=total_bytes_all,
                                has_next=has_next,
                            )
                        except _RangeNotSupportedError:
                            # Endpoint declined Range mid-transfer: drop meta and fall back sequentially.
                            meta_path.unlink(missing_ok=True)
                            part_path.unlink(missing_ok=True)
                            completed_parallel = False
                        if completed_parallel:
                            if idx > 0 and self._config.download_mirror == "auto":
                                self._preferred_auto_host = (
                                    urlparse(candidate_url).hostname or ""
                                ).lower() or None
                            break

                    # Sequential stream download (small files or endpoints without Range support).
                    if meta_path.is_file():
                        meta_path.unlink(missing_ok=True)
                        part_path.unlink(missing_ok=True)
                    resume_from = part_path.stat().st_size if part_path.is_file() else 0
                    headers: dict[str, str] = {}
                    if resume_from > 0:
                        headers["Range"] = f"bytes={resume_from}-"
                    async with client.stream("GET", candidate_url, headers=headers) as resp:
                        if resp.status_code == 416 and part_path.is_file():
                            break
                        if resp.status_code not in (200, 206):
                            resp.raise_for_status()
                        _assert_safe_redirect_url(str(resp.url))
                        if resp.status_code == 200 and resume_from > 0:
                            resume_from = 0
                            part_path.unlink(missing_ok=True)
                        await self._stream_open_response(
                            resp,
                            model_id=model_id,
                            raw_url=raw_url,
                            candidate_url=candidate_url,
                            part_path=part_path,
                            resume_from=resume_from,
                            expected_size=expected_size,
                            base_written=base_written,
                            total_bytes_all=total_bytes_all,
                            has_next=has_next,
                        )
                    if idx > 0 and self._config.download_mirror == "auto":
                        self._preferred_auto_host = (
                            urlparse(candidate_url).hostname or ""
                        ).lower() or None
                    break
                except _MirrorSwitchedError:
                    if mirror_switches < max_mirror_switches:
                        mirror_switches += 1
                        switched_mirror = True
                        break
                    raise
                except _SlowDownloadError:
                    if has_next:
                        continue
                    raise
                except httpx.HTTPStatusError as exc:
                    if has_next and exc.response.status_code in _FALLBACK_HTTP_STATUSES:
                        continue
                    raise
                except (httpx.TransportError, TimeoutError):
                    if has_next:
                        continue
                    raise
            if not switched_mirror:
                break

        with self._download_lock:
            part_size = part_path.stat().st_size if part_path.is_file() else 0
            self._downloads[model_id] = DownloadProgress(
                model_id=model_id,
                status="verifying",
                downloaded_bytes=base_written + part_size,
                total_bytes=total_bytes_all,
                progress=0.99,
                speed_bytes_per_sec=0.0,
                eta_seconds=0.0,
            )

        actual_sha = await asyncio.to_thread(_sha256_file, part_path)
        if actual_sha != expected_sha256:
            part_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for '{model_id}' ({target.name}): "
                f"expected {expected_sha256}, got {actual_sha}"
            )
        os.replace(part_path, target)
        meta_path.unlink(missing_ok=True)
        return actual_sha, target.stat().st_size

    async def download_model(
        self,
        model_id: str,
        *,
        force: bool = False,
    ) -> DownloadProgress:
        """Download a manifest-registered model (+ auxiliary files) with mandatory SHA-256 checks."""
        spec = self._validate_model_id(model_id, enforce_commercial=self._config.commercial_only)
        target = self.resolve_model_path(spec)
        target.parent.mkdir(parents=True, exist_ok=True)
        total_expected = spec.size_bytes + sum(aux.size_bytes for aux in spec.auxiliary_files)

        if force:
            self.pool.unload(model_id)

        resume_from = 0 if force else self._resume_bytes(spec)
        progress = DownloadProgress(
            model_id=model_id,
            status="downloading",
            downloaded_bytes=resume_from,
            total_bytes=total_expected,
            progress=round(min(0.99, resume_from / max(1, total_expected)), 4),
        )
        with self._download_lock:
            self._downloads[model_id] = progress

        def _make_client() -> httpx.AsyncClient:
            if self._http_client_factory is not None:
                return self._http_client_factory()
            return httpx.AsyncClient(
                follow_redirects=True,
                limits=httpx.Limits(max_connections=24, max_keepalive_connections=12),
                timeout=httpx.Timeout(connect=10.0, read=45.0, write=30.0, pool=15.0),
            )

        try:
            async with _make_client() as client:
                primary_sha, primary_size = await self._download_single_file(
                    client,
                    model_id=model_id,
                    raw_url=spec.url,
                    target=target,
                    expected_sha256=spec.sha256,
                    expected_size=spec.size_bytes,
                    force=force,
                    base_written=0,
                    total_bytes_all=total_expected,
                )
                cumulative_bytes = primary_size
                checked = [self._weight_stamp(target, primary_sha)]
                for aux in spec.auxiliary_files:
                    aux_target = self.resolve_auxiliary_path(spec, aux)
                    aux_sha, aux_size = await self._download_single_file(
                        client,
                        model_id=model_id,
                        raw_url=aux.url,
                        target=aux_target,
                        expected_sha256=aux.sha256,
                        expected_size=aux.size_bytes,
                        force=force,
                        base_written=cumulative_bytes,
                        total_bytes_all=total_expected,
                    )
                    cumulative_bytes += aux_size
                    checked.append(self._weight_stamp(aux_target, aux_sha))
                if not self._bundle_ready(spec, verified=checked):
                    raise ValueError(f"模型 {model_id} 的文件不完整或已变化，请重试。")

            done = DownloadProgress(
                model_id=model_id,
                status="completed",
                downloaded_bytes=cumulative_bytes,
                total_bytes=cumulative_bytes,
                progress=1.0,
                speed_bytes_per_sec=0.0,
                eta_seconds=0.0,
                verified_sha256=primary_sha,
            )
            with self._download_lock:
                self._downloads[model_id] = done
            return done
        except asyncio.CancelledError:
            partial_bytes = self._resume_bytes(spec)
            cancelled = DownloadProgress(
                model_id=model_id,
                status="cancelled",
                downloaded_bytes=partial_bytes,
                total_bytes=total_expected,
                progress=round(min(0.99, partial_bytes / max(1, total_expected)), 4),
                speed_bytes_per_sec=0.0,
                eta_seconds=None,
                error=None,
            )
            with self._download_lock:
                self._downloads[model_id] = cancelled
            raise
        except Exception as exc:
            partial_bytes = self._resume_bytes(spec)
            failed = DownloadProgress(
                model_id=model_id,
                status="failed",
                downloaded_bytes=partial_bytes,
                total_bytes=total_expected,
                progress=round(min(0.99, partial_bytes / max(1, total_expected)), 4),
                speed_bytes_per_sec=0.0,
                eta_seconds=None,
                error=str(exc),
            )
            with self._download_lock:
                self._downloads[model_id] = failed
            raise

    def _get_download_semaphore(self) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        sem = self._download_semaphores.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(self._max_concurrent_downloads)
            self._download_semaphores[loop_id] = sem
        return sem

    def start_download_task(
        self,
        model_id: str,
        *,
        force: bool = False,
        on_installed: Callable[[], None] | None = None,
        _allow_cloud_slot: bool = False,
    ) -> DownloadProgress:
        """Schedule an asynchronous download task if not already running."""
        spec = self._validate_model_id(model_id, enforce_commercial=self._config.commercial_only)
        if spec.runtime == "cloud_slot" and not _allow_cloud_slot:
            raise ModelSecurityError(
                f"Model {model_id!r} runs only on remote Cloud GPU workers (cloud_slot) and cannot be downloaded locally."
            )
        total_expected = spec.size_bytes + sum(aux.size_bytes for aux in spec.auxiliary_files)
        resumed_bytes = 0 if force else self._resume_bytes(spec)
        with self._download_lock:
            existing_task = self._download_tasks.get(model_id)
            if existing_task is not None and not existing_task.done():
                return self._downloads.get(
                    model_id,
                    DownloadProgress(
                        model_id=model_id,
                        status="downloading",
                        downloaded_bytes=resumed_bytes,
                        total_bytes=total_expected,
                        progress=round(min(0.99, resumed_bytes / max(1, total_expected)), 4),
                    ),
                )
            initial = DownloadProgress(
                model_id=model_id,
                status="queued",
                downloaded_bytes=resumed_bytes,
                total_bytes=total_expected,
                progress=round(min(0.99, resumed_bytes / max(1, total_expected)), 4),
            )
            self._downloads[model_id] = initial

            sem = self._get_download_semaphore()

            async def _runner() -> None:
                try:
                    # Limit concurrent streams so smaller weights finish quickly and become active right away.
                    async with sem:
                        # Error state is already recorded on self._downloads[model_id]
                        await self.download_model(model_id, force=force)
                        if on_installed is not None:
                            on_installed()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    return

            self._download_tasks[model_id] = asyncio.create_task(_runner())
            return initial

    def _mark_download_cancelled(self, model_id: str) -> DownloadProgress:
        spec = self.catalog.get(model_id)
        existing = self._downloads.get(model_id)
        total_expected = (
            spec.size_bytes + sum(aux.size_bytes for aux in spec.auxiliary_files)
            if spec is not None
            else (existing.total_bytes if existing is not None else 0)
        )
        partial_bytes = existing.downloaded_bytes if existing is not None else 0
        if spec is not None:
            partial_bytes = max(partial_bytes, self._resume_bytes(spec))
        cancelled = DownloadProgress(
            model_id=model_id,
            status="cancelled",
            downloaded_bytes=partial_bytes,
            total_bytes=total_expected,
            progress=round(min(0.99, partial_bytes / max(1, total_expected)), 4)
            if total_expected > 0
            else 0.0,
            speed_bytes_per_sec=0.0,
            eta_seconds=None,
            error=None,
        )
        self._downloads[model_id] = cancelled
        return cancelled

    def cancel_download(self, model_id: str) -> DownloadProgress | None:
        """Cancel a queued or active download while preserving `.part` files for resume."""
        self._validate_model_id(model_id)
        with self._download_lock:
            task = self._download_tasks.pop(model_id, None)
            existing = self._downloads.get(model_id)
            active_task = task is not None and not task.done()
            active_state = existing is not None and existing.status in (
                "queued",
                "downloading",
                "verifying",
            )
            if not active_task and not active_state:
                return existing
            if task is not None and not task.done():
                task.cancel()
            return self._mark_download_cancelled(model_id)

    def cancel_all_downloads(self) -> list[DownloadProgress]:
        """Cancel every queued or active download task while keeping partial files for resume."""
        cancelled: list[DownloadProgress] = []
        with self._download_lock:
            target_ids: set[str] = {
                mid for mid, task in self._download_tasks.items() if not task.done()
            }
            target_ids.update(
                mid
                for mid, prog in self._downloads.items()
                if prog.status in ("queued", "downloading", "verifying")
            )
            for mid in sorted(target_ids):
                task = self._download_tasks.pop(mid, None)
                if task is not None and not task.done():
                    task.cancel()
                cancelled.append(self._mark_download_cancelled(mid))
        return cancelled

    def disk_space_info(self) -> dict[str, int | None]:
        """Return total and free bytes on the filesystem hosting `models_dir`."""
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            usage = shutil.disk_usage(self.models_dir)
            return {
                "disk_total_bytes": int(usage.total),
                "disk_free_bytes": int(usage.free),
            }
        except OSError:
            return {
                "disk_total_bytes": None,
                "disk_free_bytes": None,
            }

    def install_recommended_pack(
        self,
        tier: HardwareTier | None = None,
        *,
        commercial_only: bool | None = None,
        include_cloud_slots: bool = False,
        include_heavy_generative: bool = False,
        on_installed: Callable[[], None] | None = None,
    ) -> list[DownloadProgress]:
        """Queue downloads for all uninstalled models recommended for the target tier.

        By default excludes `cloud_slot` (unless cloud tier / `include_cloud_slots`) and
        multi-GB `sdcpp_gguf` generative models (unless `include_heavy_generative=True`).
        """
        if self._strict_commercial_edition and commercial_only is False:
            raise ModelSecurityError(
                "Commercial edition locks commercial_only=True; cannot install non-commercial pack."
            )
        snap = self.snapshot
        chosen_tier: HardwareTier = tier or snap.effective_tier
        recommended_map = self.recommended_models_for_tier(
            chosen_tier,
            commercial_only=commercial_only,
        )
        allow_cloud_runtime = include_cloud_slots
        queued: list[DownloadProgress] = []
        pending_specs: list[ModelSpec] = []
        seen_ids: set[str] = set()
        for model_id in recommended_map.values():
            if not model_id or model_id in seen_ids:
                continue
            seen_ids.add(model_id)
            spec = self.catalog.get(model_id)
            if spec is None:
                continue
            if spec.runtime == "cloud_slot" and not allow_cloud_runtime:
                continue
            if spec.runtime == "sdcpp_gguf":
                if not include_heavy_generative:
                    continue
            elif (
                spec.runtime != "onnx" or spec.slot in _NON_EDITOR_PACK_SLOTS
            ) and not allow_cloud_runtime:
                continue
            if self.is_installed(model_id):
                total_bytes = spec.size_bytes + sum(aux.size_bytes for aux in spec.auxiliary_files)
                queued.append(
                    DownloadProgress(
                        model_id=model_id,
                        status="completed",
                        downloaded_bytes=total_bytes,
                        total_bytes=total_bytes,
                        progress=1.0,
                        verified_sha256=spec.sha256,
                    )
                )
                continue
            pending_specs.append(spec)
        # Queue smallest weights first so essential capabilities come online within seconds.
        pending_specs.sort(
            key=lambda s: s.size_bytes + sum(aux.size_bytes for aux in s.auxiliary_files)
        )
        for spec in pending_specs:
            if allow_cloud_runtime:
                queued.append(
                    self.start_download_task(
                        spec.id,
                        on_installed=on_installed,
                        _allow_cloud_slot=True,
                    )
                )
            else:
                queued.append(
                    self.start_download_task(
                        spec.id,
                        on_installed=on_installed,
                    )
                )
        return queued

    def list_models_status(self) -> list[dict[str, Any]]:
        snap = self.snapshot
        recommended_map = self.recommended_models_for_tier(snap.effective_tier)
        pool_stats = self.pool.status()
        loaded_ids = {item["model_id"] for item in pool_stats.loaded_models}
        # The async downloader publishes "completed" after the files are ready.
        # Read progress first, then resolve activation and installation from the
        # same file snapshot. Never hold the download lock across disk access.
        with self._download_lock:
            dl_copy = {k: v.model_dump(mode="json") for k, v in self._downloads.items()}
        models = self.catalog.models
        paths = {spec.id: self.installed_path(spec.id) for spec in models}
        installed_ids = {key for key, path in paths.items() if path is not None}
        active_slots = self.active_slot_states(pool_stats=pool_stats, installed_ids=installed_ids)
        out: list[dict[str, Any]] = []
        for spec in models:
            path = paths[spec.id]
            installed = path is not None
            disk_bytes = 0
            for weight, _ in self._weights(spec):
                try:
                    disk_bytes += weight.stat().st_size
                except OSError:
                    continue
            dl = dl_copy.get(spec.id)
            if not installed and dl and dl["status"] == "completed":
                dl = None
            out.append(
                {
                    **spec.model_dump(mode="json"),
                    "installed": installed,
                    "disk_bytes": disk_bytes,
                    "local_path": str(path) if installed else None,
                    "loaded_in_vram": spec.id in loaded_ids,
                    "recommended_for_current_tier": (
                        recommended_map.get(spec.slot) == spec.id
                    ),
                    "active_for_slot": active_slots[spec.slot]["active_model_id"] == spec.id,
                    "download": dl,
                }
            )
        return out

    def acceleration_status(self) -> dict[str, Any]:
        snap = self.snapshot
        if snap.gpu.vendor == "apple":
            snap = live_apple_memory(snap)
        disk = self.disk_space_info()
        pool_stats = self.pool.status()
        return {
            "hardware": snap.model_dump(mode="json"),
            "runtime_config": self._config.model_dump(mode="json"),
            "models_dir": str(self.models_dir),
            "disk_free_bytes": disk["disk_free_bytes"],
            "disk_total_bytes": disk["disk_total_bytes"],
            "slots": self.active_slot_states(pool_stats=pool_stats),
            "pool": pool_stats.model_dump(mode="json"),
            "map_cache": self.map_cache.stats(),
            "compliance": self.compliance_audit(),
        }
