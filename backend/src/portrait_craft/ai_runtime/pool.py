"""VRAM-budgeted LRU ONNX session pool with 180s idle eviction and OOM circuit breaker."""

from __future__ import annotations

import contextlib
import gc
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from portrait_craft.ai_runtime.coreml import COREML, CPU, coreml_provider, is_apple_silicon
from portrait_craft.ai_runtime.hardware import TIER_ORDER, CapabilitySlot, HardwareTier
from portrait_craft.ai_runtime.manifest import ModelSpec
from portrait_craft.ai_runtime.mlx_provider import MLX, AppleSession, apple_providers


class ModelOomError(RuntimeError):
    """Raised when session creation or inference exhausts device or host memory."""


class NonFiniteOutputError(ValueError):
    """Raised when an ONNX provider emits NaN or Inf tensors (e.g. Windows GPU FP16 overflow)."""


def is_oom_error(exc: BaseException) -> bool:
    """Detect CUDA / DirectML / host memory allocation errors across runtimes."""
    if isinstance(exc, (MemoryError, ModelOomError)):
        return True
    # Windows ORT can fail to decode the localized text following the HRESULT.
    if isinstance(exc, UnicodeDecodeError) and b"8007000e" in exc.object.lower():
        return True
    msg = str(exc).lower()
    keywords = (
        "out of memory",
        "cuda_error_out_of_memory",
        "cuda out of memory",
        "failed to allocate",
        "bfcarena",
        "oom",
        "not enough memory",
        "insufficient memory",
        "e_outofmemory",
        "8007000e",
        "dml_error_out_of_memory",
        "dxgi_error_device_removed",
        "dxgi_error_device_hung",
        "device removed",
        "0x887a0005",
        "cannot allocate memory",
        "failed to allocate buffer",
        "mtlcommandbuffererroroutofmemory",
    )
    return any(tok in msg for tok in keywords)


@dataclass(slots=True)
class LoadedSession:
    """Active inference session tracked inside ModelPool."""

    model_id: str
    slot: CapabilitySlot
    tier: HardwareTier
    est_vram_mb: int
    provider: str
    model_path: Path
    session: Any
    loaded_at: float
    last_used_at: float
    use_count: int = 0
    pin_count: int = 0
    pending_close: bool = False


class PoolStats(BaseModel):
    """Serializable snapshot of current VRAM pool usage and fallback telemetry."""

    vram_budget_mb: int
    used_vram_mb: int
    max_loaded_models: int
    keep_resident: bool
    serial_mode: bool = False
    idle_unload_seconds: float
    loaded_count: int
    loaded_models: list[dict[str, Any]]
    oom_events: int = 0
    evictions: int = 0
    last_fallback_reason: str | None = None


SessionFactory = Callable[[Path, Sequence[str]], Any]


def default_onnx_session_factory(model_path: Path, providers: Sequence[str]) -> Any:
    """Create an ONNX Runtime InferenceSession with graceful CPU fallback."""
    if providers and providers[0] == MLX:
        return AppleSession(model_path)
    session = _open_onnx_session(model_path, providers)
    if model_path.name == "scunet_psnr.onnx" and session.get_providers()[0] == "DmlExecutionProvider":
        input_meta = session.get_inputs()[0]
        if any(isinstance(dim, str) for dim in input_meta.shape):
            return _ScunetDirectMLSession(model_path, session.get_providers(), input_meta)
    return session


class _ScunetDirectMLSession:
    """Bind the dynamic SCUNet graph to the actual NCHW tile before executing it on DirectML."""

    def __init__(self, path: Path, providers: Sequence[str], input_meta: Any) -> None:
        self._path = path
        self._providers = list(providers)
        self._input = input_meta
        self._session: Any = None
        self._shape: tuple[int, ...] = ()

    def get_inputs(self) -> list[Any]:
        # The tiler needs the original dynamic dimensions when the next photo or tile size changes.
        return [self._input]

    def get_providers(self) -> list[str]:
        return self._providers

    def run(self, outputs: list[str] | None, feeds: dict[str, Any]) -> Any:
        shape = feeds[self._input.name].shape
        if self._session is None or shape != self._shape:
            dimensions = {
                name: size for name, size in zip(self._input.shape, shape, strict=True)
                if isinstance(name, str)
            }
            # Drop the old graph before allocating the new one, including on an OOM retry.
            self._session = None
            bound = _open_onnx_session(self._path, self._providers, dimensions)
            if bound.get_providers()[0] != "DmlExecutionProvider":
                raise RuntimeError("SCUNet DirectML session unavailable for this tile shape")
            if tuple(bound.get_inputs()[0].shape) != shape:
                raise RuntimeError("Could not bind SCUNet DirectML input dimensions")
            self._session = bound
            self._shape = shape
        return self._session.run(outputs, feeds)


def _open_onnx_session(
    model_path: Path, providers: Sequence[str], dimensions: dict[str, int] | None = None,
) -> Any:
    from portrait_craft.ai_runtime.cuda_loader import preload_nvidia_cuda_runtime

    preload_nvidia_cuda_runtime()
    import onnxruntime as ort  # type: ignore[import-not-found]
    available = ort.get_available_providers()
    selected = [p for p in providers if p in available]
    if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    cpu_only = not selected or selected[0] == "CPUExecutionProvider"
    uses_dml = "DmlExecutionProvider" in selected
    opts = ort.SessionOptions()
    if dimensions:
        for name, size in dimensions.items():
            opts.add_free_dimension_override_by_name(name, size)
    # DirectML requires disabling mem_pattern and running sequentially; CPU-only also avoids BFC hoarding.
    opts.enable_mem_pattern = not (cpu_only or uses_dml or COREML in selected)
    opts.enable_cpu_mem_arena = not cpu_only and COREML not in selected
    if uses_dml:
        exec_mode = getattr(ort, "ExecutionMode", None)
        if exec_mode is not None and hasattr(exec_mode, "ORT_SEQUENTIAL"):
            opts.execution_mode = exec_mode.ORT_SEQUENTIAL
    # Prevent verbose stdout noise in FastAPI/desktop runtime.
    opts.log_severity_level = 3
    configured_providers: list[Any] = []
    for prov in selected:
        if prov == "CUDAExecutionProvider":
            configured_providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "arena_extend_strategy": "kSameAsRequested",
                        # HEURISTIC matches EXHAUSTIVE numerically (max_diff ~ 0) while cutting
                        # cold first-inference cuDNN search latency in half on RTX GPUs.
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                )
            )
        elif prov == COREML:
            configured_providers.append(coreml_provider(model_path))
        else:
            configured_providers.append(prov)
    try:
        return ort.InferenceSession(
            str(model_path), sess_options=opts, providers=configured_providers or None
        )
    except Exception as exc:
        if is_apple_silicon() and is_oom_error(exc):
            raise
        if COREML in selected:
            if is_oom_error(exc):
                raise
            # Keep MLProgram and compute-unit selection on the FP16 graph-fusion retry.
            # Let the pool handle any final CPU retry, recording the actual failure.
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            return ort.InferenceSession(str(model_path), sess_options=opts, providers=configured_providers)
        try:
            return ort.InferenceSession(
                str(model_path), sess_options=opts, providers=selected or None
            )
        except Exception as retry_exc:
            if is_apple_silicon() and is_oom_error(retry_exc):
                raise
            # Fallback for ONNX Runtime FP16 SimplifiedLayerNormFusion optimizer bug & Windows Unicode paths
            basic_opts = ort.SessionOptions()
            basic_opts.log_severity_level = 3
            basic_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            has_ext_data = (
                Path(str(model_path) + ".data").is_file()
                or Path(str(model_path) + "_data").is_file()
            )
            src_arg: Any = str(model_path) if has_ext_data else model_path.read_bytes()
            return ort.InferenceSession(
                src_arg, sess_options=basic_opts, providers=selected or None
            )


def session_active_provider(session: Any, requested: Sequence[str]) -> str:
    try:
        actual = list(session.get_providers())
        if actual:
            return str(actual[0])
    except Exception:
        pass
    return str(requested[0]) if requested else "CPUExecutionProvider"


def _close_session(entry: LoadedSession) -> None:
    sess = entry.session
    entry.session = None
    close_fn = getattr(sess, "close", None)
    if callable(close_fn):
        with contextlib.suppress(Exception):
            close_fn()
    del sess


@dataclass(slots=True)
class PoolExecutionResult:
    value: Any
    model_id: str
    provider: str
    tile_size: int
    downgraded_from: str | None = None


class ModelPool:
    """Manages ONNX session lifecycle with VRAM budget LRU, serial mode, and OOM auto-downgrade."""

    def __init__(
        self,
        *,
        vram_budget_mb: int = 5120,
        max_loaded_models: int = 3,
        keep_resident: bool = False,
        serial_mode: bool = False,
        unified_memory: bool = False,
        lightweight_vram_mb: int = 200,
        idle_unload_seconds: float = 180.0,
        session_factory: SessionFactory | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.vram_budget_mb = max(0, vram_budget_mb)
        self.max_loaded_models = max(1, max_loaded_models)
        self.keep_resident = keep_resident
        self.serial_mode = bool(serial_mode)
        self.unified_memory = unified_memory
        self.lightweight_vram_mb = max(0, int(lightweight_vram_mb))
        self.idle_unload_seconds = max(5.0, float(idle_unload_seconds))
        self._session_factory = session_factory or default_onnx_session_factory
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._dml_lock = threading.RLock()
        self._exclusive_lock = threading.RLock()
        self._sessions: OrderedDict[str, LoadedSession] = OrderedDict()
        self._aux_sessions: dict[str, tuple[Path, Any]] = {}
        self._oom_events = 0
        self._evictions = 0
        self._last_fallback_reason: str | None = None
        self._model_locks: dict[str, threading.Lock] = {}
        self._lama_dml_fallbacks: set[tuple[Path, str]] = set()
        self._nonfinite_gpu_fallbacks: set[tuple[Path, str, str]] = set()
        self._mlx_fallbacks: set[tuple[Path, str]] = set()

    def _pin_session(self, loaded: LoadedSession) -> None:
        with self._lock:
            loaded.pin_count += 1

    def _unpin_session(self, loaded: LoadedSession) -> None:
        should_close = False
        with self._lock:
            loaded.pin_count = max(0, loaded.pin_count - 1)
            loaded.last_used_at = self._clock()
            if loaded.pin_count == 0 and loaded.pending_close:
                loaded.pending_close = False
                should_close = True
        if should_close:
            _close_session(loaded)
            gc.collect()

    def _lock_for(self, model_id: str) -> threading.Lock:
        with self._lock:
            lock = self._model_locks.get(model_id)
            if lock is None:
                lock = threading.Lock()
                self._model_locks[model_id] = lock
            return lock

    def configure(
        self,
        *,
        vram_budget_mb: int,
        max_loaded_models: int,
        keep_resident: bool,
        serial_mode: bool | None = None,
    ) -> None:
        with self._lock:
            self.vram_budget_mb = max(0, vram_budget_mb)
            self.max_loaded_models = max(1, max_loaded_models)
            self.keep_resident = keep_resident
            if serial_mode is not None:
                self.serial_mode = bool(serial_mode)
            if self.serial_mode:
                self._evict_extra_heavy_locked()
            self._enforce_budget_locked(required_mb=0)

    @property
    def used_vram_mb(self) -> int:
        with self._lock:
            return sum(item.est_vram_mb for item in self._sessions.values())

    @property
    def available_vram_mb(self) -> int:
        with self._lock:
            if self.vram_budget_mb <= 0:
                return 0
            used = sum(item.est_vram_mb for item in self._sessions.values())
            return max(0, self.vram_budget_mb - used)

    def _is_heavy_vram(self, est_vram_mb: int) -> bool:
        return est_vram_mb > self.lightweight_vram_mb

    def _evict_other_heavy_locked(self, *, keep_model_id: str | None = None) -> int:
        """In strict serial mode, keep at most one heavy model resident in GPU VRAM."""
        evicted_count = 0
        for model_id, item in list(self._sessions.items()):
            if model_id == keep_model_id:
                continue
            if not self._is_heavy_vram(item.est_vram_mb):
                continue
            if item.pin_count > 0:
                continue
            removed = self._sessions.pop(model_id)
            self._close_aux_locked(model_id=model_id)
            _close_session(removed)
            self._evictions += 1
            evicted_count += 1
        if evicted_count:
            gc.collect()
        return evicted_count

    def _evict_extra_heavy_locked(self) -> int:
        """Retain only the most recently used heavy model when toggling serial mode on."""
        heavy_ids = [
            mid for mid, item in self._sessions.items() if self._is_heavy_vram(item.est_vram_mb)
        ]
        if len(heavy_ids) <= 1:
            return 0
        return self._evict_other_heavy_locked(keep_model_id=heavy_ids[-1])

    def _evict_oldest_locked(self) -> bool:
        for model_id, item in list(self._sessions.items()):
            if item.pin_count > 0:
                continue
            evicted = self._sessions.pop(model_id)
            self._close_aux_locked(model_id=model_id)
            _close_session(evicted)
            self._evictions += 1
            return True
        return False

    def _enforce_budget_locked(self, *, required_mb: int, reserve_slot: bool = False) -> None:
        target_slots = self.max_loaded_models - (1 if reserve_slot else 0)
        target_slots = max(0, target_slots)
        evicted_any = False
        while self._sessions and (
            len(self._sessions) > target_slots
            or (
                self.vram_budget_mb > 0
                and sum(s.est_vram_mb for s in self._sessions.values()) + required_mb
                > self.vram_budget_mb
            )
        ):
            if not self._evict_oldest_locked():
                break
            evicted_any = True
        if evicted_any:
            gc.collect()

    def evict_idle(self, *, force: bool = False) -> list[str]:
        """Unload sessions unused for longer than `idle_unload_seconds`."""
        now = self._clock()
        evicted_ids: list[str] = []
        with self._lock:
            if self.keep_resident and not force:
                return []
            stale = [
                model_id
                for model_id, item in self._sessions.items()
                if item.pin_count == 0 and now - item.last_used_at >= self.idle_unload_seconds
            ]
            for model_id in stale:
                item = self._sessions.pop(model_id)
                self._close_aux_locked(model_id=model_id)
                _close_session(item)
                self._evictions += 1
                evicted_ids.append(model_id)
            if evicted_ids:
                gc.collect()
        return evicted_ids

    def _close_aux_locked(self, *, model_id: str | None = None) -> None:
        prefix = f"{model_id}:" if model_id is not None else None
        for key in list(self._aux_sessions):
            if prefix is not None and not key.startswith(prefix):
                continue
            _, sess = self._aux_sessions.pop(key)
            close_fn = getattr(sess, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    def acquire_auxiliary(
        self,
        key: str,
        model_path: Path,
        *,
        providers: Sequence[str] = ("CUDAExecutionProvider", "DmlExecutionProvider", COREML, CPU),
    ) -> Any:
        """Load or reuse a lightweight companion ONNX session (e.g. SAM 2.1 decoder or gender head)."""
        with self._lock:
            cached = self._aux_sessions.get(key)
            if (
                cached is not None and cached[0] == model_path
                and (not providers or session_active_provider(cached[1], providers) in providers)
            ):
                return cached[1]
            if cached is not None:
                _, old_sess = self._aux_sessions.pop(key)
                close_fn = getattr(old_sess, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()
            sess = self._session_factory(model_path, list(dict.fromkeys(providers)))
            self._aux_sessions[key] = (model_path, sess)
            return sess

    def unload(self, model_id: str) -> bool:
        with self._lock:
            self._close_aux_locked(model_id=model_id)
            item = self._sessions.pop(model_id, None)
            if item is None:
                return False
            self._evictions += 1
            if item.pin_count > 0:
                item.pending_close = True
                return True
            _close_session(item)
            gc.collect()
            return True

    def unload_slot(self, slot: CapabilitySlot) -> int:
        """Unload all loaded sessions belonging to a specific capability slot."""
        with self._lock:
            matching = [mid for mid, item in self._sessions.items() if item.slot == slot]
            unloaded = 0
            closed_any = False
            for mid in matching:
                self._close_aux_locked(model_id=mid)
                item = self._sessions.pop(mid)
                self._evictions += 1
                unloaded += 1
                if item.pin_count > 0:
                    item.pending_close = True
                else:
                    _close_session(item)
                    closed_any = True
            if closed_any:
                gc.collect()
            return unloaded

    def unload_all(self) -> int:
        micro_unloaded = 0
        with contextlib.suppress(Exception):
            from portrait_craft.retouch.foundation_vision import unload_global_builtin_micro_suite

            micro_unloaded = unload_global_builtin_micro_suite()
        with self._lock:
            self._close_aux_locked(model_id=None)
            count = len(self._sessions)
            closed_any = micro_unloaded > 0
            for item in self._sessions.values():
                if item.pin_count > 0:
                    item.pending_close = True
                else:
                    _close_session(item)
                    closed_any = True
            self._sessions.clear()
            if count:
                self._evictions += count
            if closed_any:
                gc.collect()
            return count + micro_unloaded

    @contextlib.contextmanager
    def exclusive_vram_lease(self, reason: str = "external-heavy-model"):
        """Temporarily clear all cached GPU sessions so an external heavy runner owns 100% VRAM."""
        del reason
        with self._exclusive_lock:
            self.unload_all()
            try:
                yield
            finally:
                gc.collect()

    def acquire(
        self,
        spec: ModelSpec,
        model_path: Path,
        *,
        providers: Sequence[str] = ("CUDAExecutionProvider", "DmlExecutionProvider", COREML, CPU),
        force_provider: str | None = None,
    ) -> LoadedSession:
        """Load or reuse an inference session while enforcing serial/LRU & VRAM budget."""
        requested = [force_provider] if force_provider else list(providers)
        if self.unified_memory and force_provider is None:
            requested = list(apple_providers(spec.id, requested))
        now = self._clock()
        with self._exclusive_lock, self._lock:
            self.evict_idle()
            existing = self._sessions.get(spec.id)
            if existing is not None:
                same_path = existing.model_path == model_path
                same_provider = (
                    existing.provider == force_provider
                    if force_provider is not None
                    else (not requested or existing.provider in requested)
                )
                if same_path and same_provider:
                    existing.last_used_at = now
                    existing.use_count += 1
                    self._sessions.move_to_end(spec.id)
                    return existing
                self.unload(spec.id)

            est_mb = 0 if requested == [CPU] and not self.unified_memory else spec.est_vram_mb
            if self.serial_mode and self._is_heavy_vram(est_mb):
                self._evict_other_heavy_locked(keep_model_id=spec.id)
            self._enforce_budget_locked(required_mb=est_mb, reserve_slot=True)

            try:
                sess = self._session_factory(model_path, requested)
            except Exception as exc:
                if is_oom_error(exc):
                    self._oom_events += 1
                    self.unload_all()
                    try:
                        sess = self._session_factory(model_path, requested)
                    except Exception as retry_exc:
                        raise ModelOomError(
                            f"Model '{spec.id}' exhausted memory during session load: {retry_exc}"
                        ) from retry_exc
                else:
                    raise

            actual_provider = session_active_provider(sess, requested)
            actual_vram_mb = 0 if actual_provider == CPU and not self.unified_memory else spec.est_vram_mb
            loaded = LoadedSession(
                model_id=spec.id,
                slot=spec.slot,
                tier=spec.tier,
                est_vram_mb=actual_vram_mb,
                provider=actual_provider,
                model_path=model_path,
                session=sess,
                loaded_at=now,
                last_used_at=now,
                use_count=1,
            )
            self._sessions[spec.id] = loaded
            self._sessions.move_to_end(spec.id)
            return loaded

    def run_with_oom_guard(
        self,
        candidates: Sequence[tuple[ModelSpec, Path]],
        runner: Callable[[LoadedSession, int], Any],
        *,
        providers: Sequence[str],
        initial_tile_size: int = 768,
    ) -> PoolExecutionResult | None:
        """Execute inference with automatic cache eviction, smaller-tile retry, and tier downgrade.

        Order of recovery on OOM:
        1. Evict all other cached VRAM sessions + gc.collect()
        2. Shrink tile_size (e.g. 1024 -> 768 -> 512)
        3. Retry on CPUExecutionProvider for the same model if GPU allocation failed
        4. Downgrade through candidate chain (T3 -> T2 -> T1 -> T0)
        5. Return None cleanly so caller falls back to v3 MediaPipe/OpenCV without crashing
        """
        if not candidates:
            return None

        primary_id = candidates[0][0].id
        tile_steps = [
            t for t in (initial_tile_size, 1024, 768, 512, 384, 256) if t <= initial_tile_size
        ]
        dedup_tiles: list[int] = []
        for t in tile_steps:
            if t not in dedup_tiles:
                dedup_tiles.append(t)
        if not dedup_tiles:
            dedup_tiles = [512, 384, 256]

        for idx, (spec, model_path) in enumerate(candidates):
            model_lock = self._lock_for(spec.id)
            weight_key = (model_path, spec.sha256)
            provider_chain = apple_providers(spec.id, providers) if self.unified_memory else providers
            with self._lock:
                if weight_key in self._mlx_fallbacks:
                    provider_chain = tuple(p for p in provider_chain if p != MLX)
                if weight_key in self._lama_dml_fallbacks:
                    provider_chain = tuple(p for p in provider_chain if p != "DmlExecutionProvider")
                provider_chain = tuple(
                    p for p in provider_chain if (model_path, spec.sha256, p) not in self._nonfinite_gpu_fallbacks
                )
            provider_attempts: list[Sequence[str]] = [provider_chain] if provider_chain else []
            if (
                "CPUExecutionProvider" not in provider_chain
                or provider_chain[0] != "CPUExecutionProvider"
            ):
                provider_attempts.append(("CPUExecutionProvider",))

            candidate_tiles = dedup_tiles
            if self.unified_memory:
                if spec.preprocess.get("pipeline_style") == "da3_mono_disparity":
                    # DA3 only accepts its five discrete branches. A generic retry at
                    # 768 after 1024 would build the 728 graph twice and skip 518.
                    sizes = sorted(spec.preprocess.get("supported_sizes", (252, 364, 518, 728, 1036)), reverse=True)
                    candidate_tiles = [s for s in sizes if s <= min(spec.input_size, initial_tile_size)]
                    if not candidate_tiles:
                        candidate_tiles = [min(sizes)] if sizes else dedup_tiles
                elif spec.slot in {
                    "face_embed", "demographics", "face_parsing", "face_restore", "body_pose",
                    "interactive_seg", "culling_iq", "scene_parsing", "human_parsing", "inpaint",
                } or spec.id in {
                    "birefnet-portrait-fp16", "birefnet-hr-matting",
                    "metric3d-v2-vits-normal-fp16", "metric3d-v2-vitl-normal-fp16",
                }:
                    # The editor feeds a fixed spatial shape on these Apple routes.
                    candidate_tiles = dedup_tiles[:1]

            lama_dml_failure = False
            mlx_failure = False
            nonfinite_gpu_providers: set[str] = set()
            for attempt_providers in provider_attempts:
                force_cpu = list(attempt_providers) == ["CPUExecutionProvider"]
                needs_dml_lock = "DmlExecutionProvider" in attempt_providers
                for tile in candidate_tiles:
                    loaded = None
                    try:
                        # CPU fallback and GPU sessions compete for the same RAM on Apple Silicon.
                        serial_heavy = self.serial_mode and (
                            self.unified_memory or (not force_cpu and self._is_heavy_vram(spec.est_vram_mb))
                        )
                        if serial_heavy:
                            with contextlib.ExitStack() as stack:
                                stack.enter_context(self._exclusive_lock)
                                if needs_dml_lock:
                                    stack.enter_context(self._dml_lock)
                                stack.enter_context(model_lock)
                                loaded = self.acquire(
                                    spec,
                                    model_path,
                                    providers=attempt_providers,
                                    force_provider="CPUExecutionProvider" if force_cpu else None,
                                )
                                self._pin_session(loaded)
                                try:
                                    value = runner(loaded, tile)
                                finally:
                                    self._unpin_session(loaded)
                        else:
                            # Preserve strict global lock order (_exclusive_lock -> _dml_lock -> model_lock -> _lock)
                            # while releasing _exclusive_lock before running lightweight or non-serial inference.
                            with contextlib.ExitStack() as acquire_stack:
                                acquire_stack.enter_context(self._exclusive_lock)
                                if needs_dml_lock:
                                    acquire_stack.enter_context(self._dml_lock)
                                acquire_stack.enter_context(model_lock)
                                loaded = self.acquire(
                                    spec,
                                    model_path,
                                    providers=attempt_providers,
                                    force_provider="CPUExecutionProvider" if force_cpu else None,
                                )
                                self._pin_session(loaded)
                            try:
                                with contextlib.ExitStack() as run_stack:
                                    if needs_dml_lock:
                                        run_stack.enter_context(self._dml_lock)
                                    run_stack.enter_context(model_lock)
                                    value = runner(loaded, tile)
                            finally:
                                self._unpin_session(loaded)
                        if loaded.provider == MLX and getattr(loaded.session, "precision_fallback", None):
                            with self._lock:
                                self._last_fallback_reason = (
                                    f"{spec.id} retried on MLX in fp32 after {loaded.session.precision_fallback}"
                                )
                        if mlx_failure and loaded.provider == CPU:
                            with self._lock:
                                self._mlx_fallbacks.add(weight_key)
                        if lama_dml_failure and loaded.provider == "CPUExecutionProvider":
                            with self._lock:
                                self._lama_dml_fallbacks.add(weight_key)
                        if nonfinite_gpu_providers and loaded.provider == "CPUExecutionProvider":
                            with self._lock:
                                for bad_provider in nonfinite_gpu_providers:
                                    self._nonfinite_gpu_fallbacks.add((model_path, spec.sha256, bad_provider))
                        return PoolExecutionResult(
                            value=value,
                            model_id=spec.id,
                            provider=loaded.provider,
                            tile_size=tile,
                            downgraded_from=primary_id if idx > 0 or force_cpu else None,
                        )
                    except Exception as exc:
                        if MLX in attempt_providers:
                            mlx_failure = True
                            self.unload(spec.id)
                        if is_oom_error(exc):
                            with self._lock:
                                self._oom_events += 1
                                self._last_fallback_reason = (
                                    f"OOM on {spec.id} (tile={tile}, providers={list(attempt_providers)}): {exc}"
                                )
                                self.unload_all()
                            if self.unified_memory and isinstance(exc, ModelOomError):
                                # acquire() has already retried graph allocation after eviction.
                                # Changing an input tile cannot help a failure before the first run.
                                break
                            continue
                        with self._lock:
                            self._last_fallback_reason = f"Inference error on {spec.id}: {exc}"
                        if (
                            isinstance(exc, NonFiniteOutputError)
                            and loaded is not None
                            and loaded.provider != "CPUExecutionProvider"
                        ):
                            nonfinite_gpu_providers.add(loaded.provider)
                            with self._lock:
                                self.unload(spec.id)
                        # The fixed-shape LaMa graph can fail with E_INVALIDARG on DirectML.
                        # ORT can also fail while decoding that driver's localized error message.
                        if (
                            spec.id == "lama-inpaint-large"
                            and loaded is not None
                            and loaded.provider == "DmlExecutionProvider"
                            and (isinstance(exc, UnicodeDecodeError) or "80070057" in str(exc))
                        ):
                            lama_dml_failure = True
                        break
        return None

    def status(self) -> PoolStats:
        now = self._clock()
        with self._lock:
            self.evict_idle()
            loaded_items = [
                {
                    "model_id": item.model_id,
                    "slot": item.slot,
                    "tier": item.tier,
                    "est_vram_mb": item.est_vram_mb,
                    "provider": item.provider,
                    **(
                        {"last_tile": tile}
                        if item.provider == MLX and (tile := getattr(item.session, "last_tile", None)) else {}
                    ),
                    "use_count": item.use_count,
                    "idle_seconds": round(max(0.0, now - item.last_used_at), 1),
                }
                for item in self._sessions.values()
            ]
            return PoolStats(
                vram_budget_mb=self.vram_budget_mb,
                used_vram_mb=sum(item.est_vram_mb for item in self._sessions.values()),
                max_loaded_models=self.max_loaded_models,
                keep_resident=self.keep_resident,
                serial_mode=self.serial_mode,
                idle_unload_seconds=self.idle_unload_seconds,
                loaded_count=len(loaded_items),
                loaded_models=loaded_items,
                oom_events=self._oom_events,
                evictions=self._evictions,
                last_fallback_reason=self._last_fallback_reason,
            )


def tier_downgrade_order(start_tier: HardwareTier) -> list[HardwareTier]:
    """Return tier sequence descending from `start_tier` down to `lite` (T0)."""
    idx = TIER_ORDER.index(start_tier)
    return list(reversed(TIER_ORDER[: idx + 1]))
