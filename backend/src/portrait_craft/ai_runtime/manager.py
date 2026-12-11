"""Secure manifest-driven AI model center, runtime config, and download manager."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse, urlunparse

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
    is_cloud_tier,
)
from portrait_craft.ai_runtime.manifest import (
    ALLOWED_DOWNLOAD_HOSTS,
    AuxiliaryWeightFile,
    ModelCatalog,
    ModelRuntime,
    ModelSpec,
    load_builtin_manifest,
    validate_commercial_compliance,
)
from portrait_craft.ai_runtime.pool import ModelPool, tier_downgrade_order

DownloadMirrorMode = Literal["auto", "official", "hf_mirror"]
ModelPreference = Literal["quality", "efficiency"]
ExecutionMode = Literal["serial", "auto", "resident"]
_DEFAULT_HF_MIRROR_HOST = "hf-mirror.com"
_FALLBACK_HTTP_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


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
    commercial_only: bool = True


class DownloadProgress(BaseModel):
    """Real-time progress state for a single model download."""

    model_id: str
    status: LiteralStatus = "idle"
    downloaded_bytes: int = 0
    total_bytes: int = 0
    progress: float = 0.0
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
    ) -> None:
        self.models_dir = (models_dir or default_models_root()).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        resolved_cache = (cache_dir or (self.models_dir.parent / "cache")).resolve()
        self.profiler = profiler or HardwareProfiler()
        base_catalog = catalog if catalog is not None else load_builtin_manifest(require_commercial=True)
        self.catalog = base_catalog.merged(extra_catalog) if extra_catalog is not None else base_catalog
        self._config_path = self.models_dir / "ai_runtime_config.json"
        self._config = self._load_config()
        self._snapshot_lock = threading.Lock()
        self._cloud_vram_total_mb: int | None = None
        self._snapshot = self.profiler.profile(tier_override=self._config.tier_override)
        budget_mb, max_loaded, keep_resident, serial_mode = self._resolve_pool_settings(self._snapshot)
        self.pool = pool or ModelPool(
            vram_budget_mb=budget_mb,
            max_loaded_models=max_loaded,
            keep_resident=keep_resident,
            serial_mode=serial_mode,
            idle_unload_seconds=self._config.idle_unload_seconds,
        )
        self.map_cache = map_cache or AssetMapCache(cache_dir=resolved_cache)
        self._http_client_factory = http_client_factory
        self._allowed_hosts = frozenset(
            ALLOWED_DOWNLOAD_HOSTS | {h.lower() for h in (allow_custom_url_hosts or set())}
        )
        self._download_lock = threading.Lock()
        self._downloads: dict[str, DownloadProgress] = {}
        self._download_tasks: dict[str, asyncio.Task[Any]] = {}

    def _resolve_pool_settings(self, snapshot: HardwareSnapshot) -> tuple[int, int, bool, bool]:
        """Derive (vram_budget_mb, max_loaded_models, keep_resident, serial_mode) from execution_mode."""
        active = snapshot.active_profile
        mode = self._config.execution_mode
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
                if config.commercial_only:
                    config.slot_overrides = self._commercial_overrides(config.slot_overrides)
                return config
            except (OSError, ValueError):
                pass
        return RuntimeConfig()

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
        for aux in spec.auxiliary_files:
            if aux.role == role:
                path = self.resolve_auxiliary_path(spec, aux)
                if path.is_file() and path.stat().st_size > 0:
                    return path
        return None

    def is_installed(self, model_id: str) -> bool:
        spec = self.catalog.get(model_id)
        if spec is None:
            return False
        path = self.resolve_model_path(spec)
        return path.is_file() and path.stat().st_size > 0

    def installed_path(self, model_id: str) -> Path | None:
        spec = self.catalog.get(model_id)
        if spec is None:
            return None
        path = self.resolve_model_path(spec)
        return path if path.is_file() and path.stat().st_size > 0 else None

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
        enforce_commercial = self._config.commercial_only if commercial_only is None else commercial_only
        raw_map = dict(snap.profiles[chosen_tier].recommended_models)
        if not enforce_commercial:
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
        next_commercial_only = (
            self._config.commercial_only if commercial_only is None else bool(commercial_only)
        )
        if commercial_only is not None:
            update_data["commercial_only"] = next_commercial_only
        if tier_override is not None:
            update_data["tier_override"] = tier_override
        if model_preference is not None:
            update_data["model_preference"] = model_preference
        if execution_mode is not None:
            update_data["execution_mode"] = execution_mode
        if download_mirror is not None:
            update_data["download_mirror"] = download_mirror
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
        self._config = self._config.model_copy(update=update_data)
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

        candidates: list[tuple[ModelSpec, Path]] = []
        for mid in ordered_ids:
            spec = self.catalog.get(mid)
            if spec is None or spec.slot != slot:
                continue
            if runtime is not None and spec.runtime != runtime:
                continue
            if enforce_commercial and not spec.is_commercial_safe:
                continue
            path = self.installed_path(mid)
            if path is not None:
                candidates.append((spec, path))
        return candidates

    def active_slot_states(self) -> dict[CapabilitySlot, dict[str, Any]]:
        snap = self.snapshot
        recommended_map = self.recommended_models_for_tier(snap.effective_tier)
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
            "neural_color_match": "v3-3dlut-color-matcher",
            "culling_iq": "v3-ear-sharpness-cull",
            "vlm_agent": "v3-offline-rule-agent",
        }
        states: dict[CapabilitySlot, dict[str, Any]] = {}
        for slot in ALL_CAPABILITY_SLOTS:
            override_id = self._config.slot_overrides.get(slot)
            target_id = override_id or recommended_map.get(slot)
            candidates = self.resolve_slot_candidates(slot, runtime=None)
            active_spec = candidates[0][0] if candidates else None
            states[slot] = {
                "slot": slot,
                "target_model_id": target_id,
                "override_model_id": override_id,
                "active_model_id": active_spec.id if active_spec else None,
                "active_model_name": active_spec.name if active_spec else None,
                "installed": active_spec is not None,
                "loaded_in_vram": bool(active_spec and active_spec.id in loaded_ids),
                "fallback_engine": fallback_labels[slot],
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
            "commercial_only": self._config.commercial_only,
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
            "installed": True,
            "verified": primary_verified and aux_all_ok,
            "expected_sha256": spec.sha256,
            "actual_sha256": actual,
            "size_bytes": path.stat().st_size,
        }
        if aux_results:
            result["auxiliary_files"] = aux_results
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
        for aux in spec.auxiliary_files:
            aux_path = self.resolve_auxiliary_path(spec, aux)
            if aux_path.is_file():
                aux_path.unlink()
                deleted = True
            aux_part = aux_path.with_suffix(aux_path.suffix + ".part")
            if aux_part.is_file():
                aux_part.unlink()
        model_dir = target.parent
        if model_dir.is_dir() and not any(model_dir.iterdir()):
            model_dir.rmdir()
        with self._download_lock:
            self._downloads.pop(model_id, None)
        return {"model_id": model_id, "deleted": deleted}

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
        if target.is_file() and not force:
            digest = await asyncio.to_thread(_sha256_file, target)
            if digest == expected_sha256:
                return digest, target.stat().st_size
        if force and target.is_file():
            target.unlink()

        candidate_urls = resolve_download_urls(
            raw_url,
            self._config.download_mirror,
            allowed_hosts=self._allowed_hosts,
        )
        for idx, candidate_url in enumerate(candidate_urls):
            has_next = idx < len(candidate_urls) - 1
            resume_from = part_path.stat().st_size if part_path.is_file() else 0
            headers: dict[str, str] = {}
            if resume_from > 0:
                headers["Range"] = f"bytes={resume_from}-"
            try:
                async with client.stream("GET", candidate_url, headers=headers) as resp:
                    if resp.status_code == 416 and part_path.is_file():
                        break
                    if resp.status_code not in (200, 206):
                        resp.raise_for_status()
                    # Verify redirect destination stayed on public HTTPS host
                    final_url = str(resp.url)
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
                        raise ModelSecurityError(
                            f"Private/loopback redirect blocked: {final_url}"
                        )

                    if resp.status_code == 200 and resume_from > 0:
                        resume_from = 0
                        part_path.unlink(missing_ok=True)
                    content_len = resp.headers.get("content-length")
                    file_total = (
                        (resume_from + int(content_len))
                        if content_len and content_len.isdigit()
                        else expected_size
                    )
                    effective_total = max(total_bytes_all, base_written + file_total)
                    mode = "ab" if resp.status_code == 206 and resume_from > 0 else "wb"
                    written = resume_from
                    last_ui_update = time.monotonic()
                    with part_path.open(mode) as handle:
                        async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                            if not chunk:
                                continue
                            handle.write(chunk)
                            written += len(chunk)
                            now = time.monotonic()
                            if now - last_ui_update >= 0.1 or written >= file_total:
                                last_ui_update = now
                                agg_written = base_written + written
                                with self._download_lock:
                                    self._downloads[model_id] = DownloadProgress(
                                        model_id=model_id,
                                        status="downloading",
                                        downloaded_bytes=agg_written,
                                        total_bytes=effective_total,
                                        progress=round(
                                            min(0.99, agg_written / max(1, effective_total)), 4
                                        ),
                                    )
                break
            except httpx.HTTPStatusError as exc:
                if has_next and exc.response.status_code in _FALLBACK_HTTP_STATUSES:
                    continue
                raise
            except (httpx.TransportError, TimeoutError):
                if has_next:
                    continue
                raise

        with self._download_lock:
            part_size = part_path.stat().st_size if part_path.is_file() else 0
            self._downloads[model_id] = DownloadProgress(
                model_id=model_id,
                status="verifying",
                downloaded_bytes=base_written + part_size,
                total_bytes=total_bytes_all,
                progress=0.99,
            )

        actual_sha = await asyncio.to_thread(_sha256_file, part_path)
        if actual_sha != expected_sha256:
            part_path.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for '{model_id}' ({target.name}): "
                f"expected {expected_sha256}, got {actual_sha}"
            )
        os.replace(part_path, target)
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

        part_path = target.with_suffix(target.suffix + ".part")
        resume_from = part_path.stat().st_size if part_path.is_file() else 0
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
                timeout=httpx.Timeout(connect=20.0, read=120.0, write=30.0, pool=20.0),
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
                for aux in spec.auxiliary_files:
                    aux_target = self.resolve_auxiliary_path(spec, aux)
                    _, aux_size = await self._download_single_file(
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

            done = DownloadProgress(
                model_id=model_id,
                status="completed",
                downloaded_bytes=cumulative_bytes,
                total_bytes=cumulative_bytes,
                progress=1.0,
                verified_sha256=primary_sha,
            )
            with self._download_lock:
                self._downloads[model_id] = done
            return done
        except Exception as exc:
            failed = DownloadProgress(
                model_id=model_id,
                status="failed",
                downloaded_bytes=part_path.stat().st_size if part_path.is_file() else 0,
                total_bytes=total_expected,
                progress=0.0,
                error=str(exc),
            )
            with self._download_lock:
                self._downloads[model_id] = failed
            raise

    def start_download_task(
        self,
        model_id: str,
        *,
        force: bool = False,
        on_installed: Callable[[], None] | None = None,
    ) -> DownloadProgress:
        """Schedule an asynchronous download task if not already running."""
        spec = self._validate_model_id(model_id, enforce_commercial=self._config.commercial_only)
        total_expected = spec.size_bytes + sum(aux.size_bytes for aux in spec.auxiliary_files)
        with self._download_lock:
            existing_task = self._download_tasks.get(model_id)
            if existing_task is not None and not existing_task.done():
                return self._downloads.get(
                    model_id,
                    DownloadProgress(model_id=model_id, status="downloading", total_bytes=total_expected),
                )
            initial = DownloadProgress(
                model_id=model_id,
                status="queued",
                downloaded_bytes=0,
                total_bytes=total_expected,
                progress=0.0,
            )
            self._downloads[model_id] = initial

            async def _runner() -> None:
                with contextlib.suppress(Exception):
                    # Error state is already recorded on self._downloads[model_id]
                    await self.download_model(model_id, force=force)
                    if on_installed is not None:
                        on_installed()

            self._download_tasks[model_id] = asyncio.create_task(_runner())
            return initial

    def install_recommended_pack(
        self,
        tier: HardwareTier | None = None,
        *,
        commercial_only: bool | None = None,
        include_cloud_slots: bool = False,
        on_installed: Callable[[], None] | None = None,
    ) -> list[DownloadProgress]:
        """Queue downloads for all uninstalled models recommended for the target tier."""
        snap = self.snapshot
        chosen_tier: HardwareTier = tier or snap.effective_tier
        recommended_map = self.recommended_models_for_tier(
            chosen_tier,
            commercial_only=commercial_only,
        )
        allow_cloud_runtime = include_cloud_slots or is_cloud_tier(chosen_tier)
        queued: list[DownloadProgress] = []
        for model_id in recommended_map.values():
            if not model_id:
                continue
            spec = self.catalog.get(model_id)
            if spec is None:
                continue
            if spec.runtime == "cloud_slot" and not allow_cloud_runtime:
                continue
            if self.is_installed(model_id):
                queued.append(
                    DownloadProgress(
                        model_id=model_id,
                        status="completed",
                        downloaded_bytes=spec.size_bytes,
                        total_bytes=spec.size_bytes,
                        progress=1.0,
                        verified_sha256=spec.sha256,
                    )
                )
                continue
            queued.append(self.start_download_task(model_id, on_installed=on_installed))
        return queued

    def list_models_status(self) -> list[dict[str, Any]]:
        snap = self.snapshot
        recommended_map = self.recommended_models_for_tier(snap.effective_tier)
        pool_stats = self.pool.status()
        loaded_ids = {item["model_id"] for item in pool_stats.loaded_models}
        active_slots = self.active_slot_states()
        out: list[dict[str, Any]] = []
        with self._download_lock:
            dl_copy = {k: v.model_dump(mode="json") for k, v in self._downloads.items()}
        for spec in self.catalog.models:
            path = self.resolve_model_path(spec)
            installed = path.is_file() and path.stat().st_size > 0
            disk_bytes = path.stat().st_size if installed else 0
            for aux in spec.auxiliary_files:
                aux_path = self.resolve_auxiliary_path(spec, aux)
                if aux_path.is_file():
                    disk_bytes += aux_path.stat().st_size
            dl = dl_copy.get(spec.id)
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
        return {
            "hardware": snap.model_dump(mode="json"),
            "runtime_config": self._config.model_dump(mode="json"),
            "models_dir": str(self.models_dir),
            "slots": self.active_slot_states(),
            "pool": self.pool.status().model_dump(mode="json"),
            "map_cache": self.map_cache.stats(),
            "compliance": self.compliance_audit(),
        }
