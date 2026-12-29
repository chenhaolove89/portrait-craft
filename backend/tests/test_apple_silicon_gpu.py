"""Hardware-independent coverage plus an explicit, non-emulated Apple GPU test."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from portrait_craft.ai_runtime import apple_benchmark as bench
from portrait_craft.ai_runtime import coreml, hardware
from portrait_craft.ai_runtime.coreml import COREML, CPU
from portrait_craft.ai_runtime.pool import ModelPool, default_onnx_session_factory, is_oom_error
from portrait_craft.core import metal_lut
from portrait_craft.core.luts import CubeLUT, _apply_lut_cpu
from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite


def test_sidd_keeps_tone_across_tile_sizes_and_filters_real_noise():
    from portrait_craft.ai_runtime.tiled import preserve_sidd_texture, run_tiled_rgb_inference

    y, x = np.mgrid[:330, :671]
    # A low-noise fabric, a smooth skin tone and flat sensor noise in one frame.
    base = np.array([0.41, 0.29, 0.22], np.float32)
    clean = np.broadcast_to(base, (330, 671, 3)).copy()
    clean[:, :195] += (0.046 * np.cos(x[:, :195] / 1.5 + np.sin(y[:, :195] / 8)))[..., None]
    pixels = clean.copy()
    pixels[:, 429:] += np.random.default_rng(204).normal(0, 5 / 255, pixels[:, 429:].shape)
    original = pixels.copy()

    def predict(tile):
        # Emulate an over-smoothed texture with an input-context-dependent channel cast.
        sign = 1 if tile.shape[1] == 512 else -1
        prediction = np.broadcast_to(base + sign * np.array([0.035, 0.005, -0.01], np.float32), tile.shape)
        return preserve_sidd_texture(tile, prediction, 0.0)

    results = [run_tiled_rgb_inference(pixels, predict, tile_size=edge, overlap=overlap)
               for edge, overlap in ((256, 32), (512, 48))]
    np.testing.assert_array_equal(original, pixels)
    for result in results:
        assert result.dtype == np.float32
        assert np.max(np.abs(result[:, 250:370] - base)) < 1e-5
        assert np.mean(np.abs(result[:, :150] - clean[:, :150])) < 0.012
        assert np.mean(np.abs(result[:, 480:] - base)) < 0.004
    np.testing.assert_allclose(*results, atol=1 / 255, rtol=0)


def test_sidd_preserves_the_conditioned_high_noise_result():
    from portrait_craft.ai_runtime.tiled import preserve_sidd_texture

    source = np.random.default_rng(849).random((123, 179, 3), dtype=np.float32)
    clean = np.full_like(source, 0.45)
    low = preserve_sidd_texture(source, clean, 0.0)
    assert preserve_sidd_texture(source, clean, 1.0) is clean
    middle = preserve_sidd_texture(source, clean, 0.4)
    np.testing.assert_allclose(middle, clean * 0.4 + low * 0.6, atol=1e-6, rtol=0)


def test_mac_in_process_hardware_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    values = {b"hw.memsize": (16 << 30).to_bytes(8, "little"), b"machdep.cpu.brand_string": b"Apple M3 Pro\0"}

    def read(name, target, length, new, size):
        assert new is None and size == 0
        value = values.get(name)
        if value is None:
            return -1
        n = ctypes.cast(length, ctypes.POINTER(ctypes.c_size_t))
        assert n[0] >= len(value)
        ctypes.memmove(target, value, len(value))
        n[0] = len(value)
        return 0

    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.ctypes, "CDLL", lambda name: SimpleNamespace(sysctlbyname=Mock(side_effect=read)))
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected fork"))
    monkeypatch.setattr(metal_lut, "memory_info", lambda: (23000, 321, 567))
    assert hardware._default_ram_probe() == (16384, 16384)
    assert hardware._probe_apple_silicon_chip() == "Apple M3 Pro"
    values[b"hw.memsize"] = b"\x00\x01"
    assert hardware._default_ram_probe() == (0, 0)
    values.clear()
    assert hardware._default_ram_probe() == (0, 0)
    assert hardware._probe_apple_silicon_chip() is None


@pytest.mark.skipif(not coreml.is_apple_silicon(), reason="requires macOS arm64 sysctl")
def test_mac_in_process_probe_matches_host() -> None:
    import subprocess

    memory = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True)
    brand = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True)
    assert hardware._default_ram_probe()[0] == int(memory) >> 20 > 0
    assert hardware._probe_apple_silicon_chip() == brand.strip()


def test_apple_status_samples_memory_without_reconfiguring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _mac_manager(tmp_path, 16384)
    before = manager.snapshot
    monkeypatch.setattr(metal_lut, "memory_info", lambda: (5432, 1200, 1600))
    monkeypatch.setattr(metal_lut, "device_info", lambda: (5000, 4200, True))
    state = manager.acceleration_status()
    assert state["hardware"]["ram_available_mb"] == 5432
    assert state["hardware"]["gpu"]["vram_free_mb"] == 800
    assert state["hardware"]["gpu"]["vram_total_mb"] == before.gpu.vram_total_mb
    assert state["pool"]["vram_budget_mb"] == before.active_profile.vram_budget_mb
    assert manager.snapshot is before and before.ram_available_mb == 8192
    monkeypatch.setattr(metal_lut, "memory_info", lambda: (20000, 1200, 1600))
    monkeypatch.setattr(metal_lut, "device_info", lambda: (20000, 19000, False))
    state = manager.acceleration_status()
    assert state["hardware"]["ram_available_mb"] == 16384
    assert state["hardware"]["gpu"]["vram_free_mb"] == 0
    monkeypatch.setattr(metal_lut, "memory_info", lambda: None)
    monkeypatch.setattr(metal_lut, "device_info", lambda: None)
    assert manager.acceleration_status()["hardware"] == before.model_dump(mode="json")


def test_model_poll_does_not_pair_a_completed_download_with_stale_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.ai_runtime.manager import DownloadProgress

    manager = _mac_manager(tmp_path, 16384)
    key = manager.recommended_models_for_tier()["matte"]
    state = DownloadProgress(model_id=key, status="verifying")
    manager._downloads[key] = state
    original = manager.active_slot_states
    ready = False

    def installed(model_id):
        return tmp_path / "matte.onnx" if ready and model_id == key else None

    def finish_after_slot_scan(**kwargs):
        nonlocal ready
        slots = original(**kwargs)
        assert not manager._download_lock.locked()
        ready = True
        with manager._download_lock:
            manager._downloads[key] = state.model_copy(update={"status": "completed"})
        return slots

    monkeypatch.setattr(manager, "installed_path", installed)
    monkeypatch.setattr(manager, "active_slot_states", finish_after_slot_scan)

    def current():
        return next(item for item in manager.list_models_status() if item["id"] == key)

    during = current()
    assert during["download"]["status"] == "verifying"
    assert not during["installed"] and not during["active_for_slot"]
    after = current()
    assert after["download"]["status"] == "completed" and after["installed"] and after["active_for_slot"]


@pytest.mark.parametrize("route", ["/api/system/acceleration", "/models"])
def test_mac_status_keeps_event_loop_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str,
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from portrait_craft.api.app import create_app
    from portrait_craft.compute.local_provider import LocalComputeProvider
    from portrait_craft.runtime import create_container

    manager = _mac_manager(tmp_path, 16384)
    app = create_app(create_container(data_dir=tmp_path, local_compute=LocalComputeProvider(model_manager=manager)))
    entered, release = threading.Event(), threading.Event()
    status = manager.pool.status

    def busy():
        entered.set()
        assert release.wait(12)
        return status()

    with TestClient(app, client=("127.0.0.1", 50000)) as client, ThreadPoolExecutor(2) as calls:
        with monkeypatch.context() as patch:
            patch.setattr(manager.pool, "status", busy)
            patch.setattr(manager, "refresh_hardware", lambda: pytest.fail("status reconfigured the model pool"))
            try:
                pending = calls.submit(client.get, route)
                assert entered.wait(5)
                assert calls.submit(client.get, "/api/edition").result(timeout=5).status_code == 200
            finally:
                release.set()
            response = pending.result(timeout=5)
            assert response.status_code == 200
            data = response.json()
            assert data.get("acceleration", data)["hardware"]["effective_tier"] == "pro"
        changed = client.post("/api/system/acceleration", json={"tier_override": "lite"})
        assert changed.json()["hardware"]["effective_tier"] == "lite"
        assert manager.snapshot.effective_tier == "lite" and manager.pool.max_loaded_models == 1


def test_apple_shared_memory_does_not_exceed_metal_recommendation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hardware, "_probe_apple_silicon_chip", lambda: "Apple M2")
    monkeypatch.setattr(hardware, "_probe_nvidia_smi", lambda: pytest.fail("unexpected NVIDIA probe"))
    monkeypatch.setattr(metal_lut, "device_info", lambda: (5120, 128, False))
    profile = hardware.HardwareProfiler(
        ram_probe=lambda: (16384, 10240), ort_probe=lambda: (True, "1.32.0", [COREML, CPU]),
    ).profile()
    assert profile.gpu.vram_total_mb == 5120 and profile.gpu.vram_free_mb == 4992
    assert not profile.gpu.discrete and not profile.gpu.bf16_supported
    assert profile.active_profile.vram_budget_mb <= 5120
    assert profile.selected_provider == COREML


def _mac_manager(tmp_path: Path, memory: int):
    from portrait_craft.ai_runtime.manager import ModelManager

    return ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=hardware.HardwareProfiler(
            ram_probe=lambda: (memory, memory // 2),
            gpu_probe=lambda *_: hardware.GPUDeviceInfo(
                vendor="apple", backend="coreml", vram_total_mb=int(memory * 0.65),
            ),
            ort_probe=lambda: (True, "1.32.0", [COREML, CPU]),
        ),
    )


@pytest.mark.parametrize("memory,tier", [(8192, "lite"), (16384, "pro"), (24576, "pro_max"), (32768, "ultra")])
def test_apple_pool_reserves_memory_for_photos(tmp_path: Path, memory: int, tier: str) -> None:
    manager = _mac_manager(tmp_path, memory)
    assert manager.snapshot.effective_tier == tier
    assert manager.pool.unified_memory
    assert manager.pool.vram_budget_mb <= manager.snapshot.gpu.vram_total_mb
    assert manager.pool.serial_mode
    if memory < 24576:
        manager.set_runtime_config(execution_mode="resident")
        assert manager.pool.serial_mode and not manager.pool.keep_resident
        assert manager.pool.max_loaded_models == 1
    else:
        assert manager.pool.max_loaded_models <= 2


@pytest.mark.parametrize("reason", ["serial", "budget", "idle"])
def test_apple_releases_auxiliary_session_with_primary(tmp_path: Path, reason: str) -> None:
    now = [0.0]
    closed = []
    pool = ModelPool(
        unified_memory=True, serial_mode=reason == "serial", max_loaded_models=1 if reason == "budget" else 3,
        clock=lambda: now[0],
        session_factory=lambda path, providers: SimpleNamespace(
            get_providers=lambda: providers, close=lambda: closed.append(path.name),
        ),
    )
    catalog = _mac_manager(tmp_path, 16384).catalog
    sam = catalog.get("sam2-1-hiera-tiny")
    other = catalog.get("lama-inpaint-large")
    assert sam and other
    pool.acquire(sam, tmp_path / "encoder.onnx", providers=[CPU])
    assert pool.used_vram_mb == sam.est_vram_mb
    pool.acquire_auxiliary(f"{sam.id}:mask_decoder", tmp_path / "decoder.onnx", providers=[CPU])
    if reason == "idle":
        now[0] += 240
        assert pool.evict_idle() == [sam.id]
    else:
        pool.acquire(other, tmp_path / "other.onnx", providers=[COREML, CPU])
    assert sorted(closed) == ["decoder.onnx", "encoder.onnx"]


def test_all_bundled_graphs_accept_their_apple_input_shapes(tmp_path: Path) -> None:
    """Run the batch override and byte-loading path with real ORT, without claiming GPU coverage."""
    import onnxruntime as ort

    manifest = json.loads((bench.MODELS / "builtin_micro_models.json").read_text(encoding="utf-8"))
    assert manifest
    dirs = set()
    for spec in manifest.values():
        path = bench.MODELS / spec["filename"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        source, provider = coreml.micro_coreml(opts, path, cache_root=tmp_path)
        assert isinstance(source, bytes)
        dirs.add(provider[1]["ModelCacheDirectory"])
        session = ort.InferenceSession(source, sess_options=opts, providers=[CPU])
        inputs = session.get_inputs()
        feeds = bench._feeds(inputs, 64)
        if path.name == "pc_intent_router_v1.onnx":
            assert feeds["ngram_vec"].shape == (4, 1024)
        else:
            assert inputs[0].shape[0] == 1
        if "width" in inputs[0].shape:
            feeds[inputs[0].name] = feeds[inputs[0].name][:, :, :48, :]
        outputs = session.run(None, feeds)
        assert outputs and all(np.isfinite(value).all() for value in outputs), path.name
    assert len(dirs) == len(manifest)


class _Options:
    def __init__(self) -> None:
        self.dimensions: dict[str, int] = {}

    def add_free_dimension_override_by_name(self, key: str, value: int) -> None:
        self.dimensions[key] = value


class _Ort:
    SessionOptions = _Options

    def __init__(self, failure: str = "") -> None:
        self.failure = failure
        self.created: list[tuple[Any, Any]] = []
        self.calls: list[str] = []

    @staticmethod
    def get_available_providers() -> list[str]:
        return [COREML, CPU]

    def InferenceSession(self, path: str, *, providers: list[Any], sess_options: Any = None) -> Any:
        self.created.append((providers, sess_options))
        first = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        if first == COREML and self.failure == "load":
            raise RuntimeError("MLProgram conversion failed")

        def run(_outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.calls.append(first)
            if first == COREML and self.failure == "run":
                raise RuntimeError("Core ML rejected this shape")
            if first == COREML and self.failure == "nan":
                return [np.array([np.nan])]
            return [feeds["input"].copy()]

        return SimpleNamespace(run=run, get_providers=lambda: [first])


def test_apple_routes_are_specific_and_respect_forced_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from portrait_craft.ai_runtime.mlx_provider import MLX, apple_providers

    monkeypatch.delenv("PORTRAIT_CRAFT_APPLE_BACKEND", raising=False)
    assert apple_providers("sam2-1-hiera-tiny", (COREML, CPU)) == (MLX, CPU)
    assert apple_providers("sam2-1-hiera-tiny", (CPU,)) == (CPU,)
    assert apple_providers("yunet-face-detector", (COREML, CPU)) == (CPU,)
    assert apple_providers("siglip2-base-vision-fp16", (COREML, CPU)) == (MLX, CPU)
    assert apple_providers("unknown", (COREML, CPU)) == (COREML, CPU)
    monkeypatch.setenv("PORTRAIT_CRAFT_APPLE_BACKEND", "cpu")
    assert apple_providers("sam2-1-hiera-tiny", (COREML, CPU)) == (CPU,)
    monkeypatch.setenv("PORTRAIT_CRAFT_APPLE_BACKEND", "coreml")
    assert apple_providers("sam2-1-hiera-tiny", (COREML, CPU)) == (COREML, CPU)


def test_embedded_mlx_binds_the_shader_file_before_loading_a_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    from unittest.mock import Mock

    from portrait_craft.ai_runtime import mlx_provider as backend

    plugin = tmp_path / "libonnxruntime_mlx_ep.dylib"
    plugin.touch()
    shader = tmp_path / "mlx.metallib"
    shader.write_bytes(b"bad")
    native = SimpleNamespace(mlx_metal_set_metallib_path=Mock(return_value=0))
    loader = Mock(return_value=native)
    monkeypatch.setattr(backend.ctypes, "CDLL", loader)
    with pytest.raises(RuntimeError, match="Invalid bundled"):
        backend._bind_embedded_metal(plugin)
    loader.assert_not_called()
    shader.write_bytes(b"MTLB")
    try:
        assert backend._bind_embedded_metal(plugin) == backend._bind_embedded_metal(plugin)
        loader.assert_called_once_with(str(plugin.resolve().with_name("libmlxc.dylib")))
        native.mlx_metal_set_metallib_path.assert_called_once_with(os.fsencode(shader.resolve()))
    finally:
        backend._bind_embedded_metal.cache_clear()


def test_apple_mlx_is_thread_affine_and_serialized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from portrait_craft.ai_runtime import mlx_provider as backend
    from portrait_craft.ai_runtime.pool import NonFiniteOutputError

    class Detector:
        def __init__(self, *args, **kwargs):
            self.owner = threading.get_ident()

        def disable_fallback(self):
            pass

        def get_providers(self):
            return [backend.MLX, CPU]

        def get_inputs(self):
            return ["image"]

        def get_outputs(self):
            return ["scores"]

        def run(self, outputs, feeds):
            assert threading.get_ident() == self.owner
            return [feeds["image"]]

    monkeypatch.setattr(backend, "configure_mlx", lambda opts: None)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        InferenceSession=Detector, SessionOptions=SimpleNamespace,
    ))
    session = backend.AppleSession(tmp_path / "model.onnx")
    try:
        assert session.get_inputs() == ["image"] and session.get_outputs() == ["scores"]
        with ThreadPoolExecutor(max_workers=5) as clients:
            futures = [clients.submit(session.run, None, {"image": np.array([i])}) for i in range(20)]
            assert [int(fut.result()[0][0]) for fut in futures] == list(range(20))
        with pytest.raises(NonFiniteOutputError):
            session.run(None, {"image": np.array([np.nan])})
    finally:
        session.close()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.run(None, {})


@pytest.mark.parametrize("failure", ["load", "run", "nan"])
def test_mlx_retries_once_on_cpu_and_remembers_for_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    from portrait_craft.ai_runtime.mlx_provider import MLX
    from portrait_craft.ai_runtime.pool import NonFiniteOutputError

    monkeypatch.delenv("PORTRAIT_CRAFT_APPLE_BACKEND", raising=False)
    attempts = []

    def factory(path, providers):
        attempts.append(providers[0])
        if providers[0] == MLX and failure == "load":
            raise RuntimeError("No Metal device")
        return SimpleNamespace(get_providers=lambda: providers)

    def runner(loaded, tile):
        if loaded.provider == MLX:
            if failure == "nan":
                raise NonFiniteOutputError("Invalid MLX output")
            raise RuntimeError("Unsupported shape")
        return tile

    manager = _mac_manager(tmp_path, 16384)
    pool = ModelPool(unified_memory=True, serial_mode=True, session_factory=factory)
    model = manager.catalog.get("lama-inpaint-large")
    assert model
    for _ in range(2):
        result = pool.run_with_oom_guard(
            [(model, tmp_path / model.filename)], runner, providers=(COREML, CPU),
        )
        assert result and result.provider == CPU and result.model_id == model.id
        pool.unload(model.id)
    assert attempts == [MLX, CPU, CPU]
    assert pool.status().last_fallback_reason is not None


def test_missing_apple_ram_probe_does_not_default_to_pro(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hardware, "_mac_sysctl", lambda name: b"")
    monkeypatch.setattr(metal_lut, "device_info", lambda: None)
    snap = hardware.HardwareProfiler(ort_probe=lambda: (True, "1.32.0", [COREML, CPU])).profile()
    assert snap.ram_total_mb == 0 and snap.recommended_tier == "lite"


@pytest.mark.parametrize(
    ("model_id", "initial", "expected"),
    [
        ("depth-anything-v3-mono-large-q4f16", 768, [728, 518, 364, 252]),
        ("depth-anything-v3-mono-large-fp16", 1024, [728, 518, 364, 252]),
        ("lama-inpaint-large", 768, [768]),
        ("scunet-psnr-denoise", 512, [512, 384, 256]),
    ],
)
def test_unified_memory_retries_only_distinct_apple_shapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str, initial: int, expected: list[int],
) -> None:
    from portrait_craft.ai_runtime.mlx_provider import MLX

    monkeypatch.setenv("PORTRAIT_CRAFT_APPLE_BACKEND", "mlx")
    manager = _mac_manager(tmp_path, 32768)
    spec = manager.catalog.get(model_id)
    assert spec
    calls = []

    def runner(loaded, tile):
        if loaded.provider == MLX:
            calls.append(tile)
            raise MemoryError("cannot allocate")
        return tile

    pool = ModelPool(unified_memory=True, session_factory=lambda _, eps: SimpleNamespace(get_providers=lambda: eps))
    result = pool.run_with_oom_guard(
        [(spec, tmp_path / spec.filename)], runner, providers=(COREML, CPU), initial_tile_size=initial,
    )
    assert result and result.provider == CPU and calls == expected
    assert pool.status().oom_events == len(expected)


def test_apple_setup_oom_skips_repeated_shape_agnostic_loads(tmp_path: Path) -> None:
    from portrait_craft.ai_runtime.mlx_provider import MLX

    attempted = []
    model = _mac_manager(tmp_path, 16384).catalog.get("scunet-psnr-denoise")
    assert model

    def factory(path, providers):
        attempted.append(providers[0])
        if providers[0] == MLX:
            raise MemoryError("cannot allocate buffer")
        return SimpleNamespace(get_providers=lambda: providers)

    pool = ModelPool(unified_memory=True, session_factory=factory)
    result = pool.run_with_oom_guard(
        [(model, tmp_path / model.filename)], lambda *_: 1, providers=(COREML, CPU), initial_tile_size=1024,
    )
    assert result and result.provider == CPU
    assert attempted == [MLX, MLX, CPU]


def test_cache_distinguishes_replaced_weights_and_external_data(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    path.write_bytes(b"first")

    def cache() -> Path:
        return Path(coreml.coreml_provider(path, cache_root=tmp_path)[1]["ModelCacheDirectory"])

    first = cache()
    assert first.is_dir() and cache() == first
    path.write_bytes(b"replacement")
    second = cache()
    assert second != first
    Path(f"{path}.data").write_bytes(b"external")
    assert cache() not in (first, second)
    assert "ModelCacheDirectory" not in coreml.coreml_provider(path, cache_root=path)[1]


def test_exact_crop_preserves_other_sizes_and_separates_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PORTRAIT_CRAFT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PORTRAIT_CRAFT_COREML_EXACT_CROPS", "1")
    path = tmp_path / "pc_nafnet_face_sculpt_v1.onnx"
    path.write_bytes(b"test")
    ort = _Ort()
    dynamic = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(shape=[1, 7, "height", "width"])],
        run=lambda _, feeds: [feeds["input"] + 1],
    )
    wrapped = coreml.maybe_specialize_crops(ort, path, dynamic)
    for h, w, value in [(128, 256, 1), (256, 256, 0), (384, 384, 1), (256, 256, 0)]:
        crop = np.zeros((1, 7, h, w), np.float32)
        out = wrapped.run(None, {"input": crop})
        assert out[0].shape == crop.shape and np.all(out[0] == value)
    assert len(ort.created) == 1
    providers, opts = ort.created[0]
    assert opts.dimensions == {"batch": 1, "height": 256, "width": 256}
    dynamic_dir = Path(coreml.coreml_provider(path)[1]["ModelCacheDirectory"])
    assert Path(providers[0][1]["ModelCacheDirectory"]) == dynamic_dir / "256x256"
    ort.failure = "run"
    assert np.all(wrapped.run(None, {"input": crop})[0] == 1)


def test_coreml_fusion_retry_does_not_change_compute_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ort = _Ort()
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setenv("PORTRAIT_CRAFT_COREML_UNITS", "CPUAndGPU")
    monkeypatch.setattr(ort, "GraphOptimizationLevel", SimpleNamespace(ORT_ENABLE_BASIC=1), raising=False)
    original = ort.InferenceSession
    attempts = []

    def fail_first(path: str, *, providers: Any, sess_options: Any) -> Any:
        attempts.append(providers)
        if len(attempts) == 1:
            raise RuntimeError("SimplifiedLayerNormFusion")
        assert sess_options.graph_optimization_level == 1
        return original(path, providers=providers, sess_options=sess_options)

    monkeypatch.setattr(ort, "InferenceSession", fail_first)
    model = tmp_path / "vitpose.onnx"
    session = default_onnx_session_factory(model, [COREML, CPU])
    assert session.get_providers() == [COREML]
    assert attempts[0] == attempts[1] and attempts[1][0][1]["MLComputeUnits"] == "CPUAndGPU"


def test_external_image_input_dtypes_and_shape_limits() -> None:
    inputs = [
        SimpleNamespace(name="image", type="tensor(float16)", shape=["n", 3, 256, 192]),
        SimpleNamespace(name="mask", type="tensor(uint8)", shape=[1, 1, "h", "w"]),
    ]
    feeds = bench._image_feeds(inputs, 128)
    assert feeds["image"].shape == (1, 3, 256, 192) and feeds["image"].dtype == np.float16
    assert feeds["mask"].shape == (1, 1, 128, 128) and set(np.unique(feeds["mask"])) == {0, 255}
    with pytest.raises(ValueError):
        bench._image_feeds([SimpleNamespace(name="x", type="tensor(float)", shape=[1, 2, 3])], 128)
    dynamic = SimpleNamespace(name="rgb", type="tensor(float)", shape=["n", "num_channels", "h", "w"])
    assert bench._image_feeds([dynamic], 128, Path("vitpose_base_simple_fp16.onnx"))["rgb"].shape == (
        1, 3, 256, 192,
    )
    assert bench._errors([np.array([0], np.uint8)], [np.array([255], np.uint8)])["max_abs"] == 255


@pytest.mark.parametrize("failure", ["load", "run", "nan"])
def test_optional_model_fails_over_once_per_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    monkeypatch.setattr(coreml, "is_apple_silicon", lambda: True)
    ort = _Ort(failure)
    fallback = coreml.image_session(ort, tmp_path / "matting.onnx")
    for size in (32, 64):
        data = np.ones((1, 3, size, size), np.float32)
        np.testing.assert_array_equal(fallback.run(None, {"input": data})[0], data)
    assert fallback.get_providers() == [CPU]
    assert len(ort.created) == 2
    assert ort.calls == ([CPU, CPU] if failure == "load" else [COREML, CPU, CPU])
    ort.failure = ""
    assert coreml.image_session(ort, tmp_path / "other.onnx").get_providers() == [COREML]


def test_micro_model_coreml_batch_retry_and_explicit_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ort = _Ort("run")
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setenv("PORTRAIT_CRAFT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PORTRAIT_CRAFT_COREML_UNITS", "CPUAndGPU")
    name = "pc_skin_unet_v2.onnx"
    (tmp_path / name).write_bytes(b"model")
    suite = BuiltinMicroModelSuite(models_dir=tmp_path)
    sess = suite._get_session(name)
    providers, opts = ort.created[0]
    assert providers[0][0] == COREML and providers[1] == CPU
    assert providers[0][1]["MLComputeUnits"] == "CPUAndGPU"
    assert providers[0][1]["ModelFormat"] == "MLProgram"
    assert opts.dimensions == {"batch": 1}
    batch = np.ones((1, 4, 24, 40), np.float32)
    actual = suite._run_session(name, sess, {"input": batch})
    np.testing.assert_array_equal(actual[0], batch)
    assert suite.active_providers()[name] == CPU
    assert ort.calls == [COREML, CPU]
    cpu_suite = BuiltinMicroModelSuite(models_dir=tmp_path, prefer_cpu=True)
    assert cpu_suite._get_session(name).get_providers() == [CPU]
    assert ort.created[-1][1].dimensions == {}


def test_auxiliary_honours_a_cpu_retry_after_apple_session(tmp_path: Path) -> None:
    ort = _Ort()
    pool = ModelPool(session_factory=lambda p, providers: ort.InferenceSession(str(p), providers=providers))
    path = tmp_path / "decoder.onnx"
    first = pool.acquire_auxiliary("sam:decoder", path, providers=[COREML, CPU])
    second = pool.acquire_auxiliary("sam:decoder", path, providers=[CPU])
    assert first.get_providers() == [COREML] and second.get_providers() == [CPU]
    assert is_oom_error(RuntimeError("MTLCommandBufferErrorOutOfMemory"))
    assert not is_oom_error(RuntimeError("MPSGraph unsupported shape"))


def test_benchmark_distinguishes_provider_dispatch_from_device_preferences() -> None:
    events = [
        {"cat": "Node", "args": {"provider": CPU}},
        {"cat": "Node", "args": {"provider": COREML}},
        {"cat": "Session", "args": {"provider": COREML}},
        {"cat": "Node", "args": {}},
    ]
    assert bench._execution_counts(events) == {CPU: 1, COREML: 1}
    assert bench._plan_devices("CoreMLExecutionProvider registered") == {}
    log = "\n".join(
        f"Operation: conv, Device Usage: <ML{device}ComputeDevice: 0x0>, Estimated Cost: 0.5"
        for device in ("GPU", "NeuralEngine", "GPU", "CPU")
    )
    assert bench._plan_devices(log) == {"gpu": 2, "ane": 1, "cpu": 1}
    assert not bench._errors([np.ones(1)], [np.zeros(1)])["within_review_tolerance"]
    with pytest.raises(ValueError):
        bench._errors([np.array([np.inf])], [np.ones(1)])


def test_lut_check_rejects_silent_corruption_and_discards_failed_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def wrong(source: int, table: int, output: int, params: int, n: int, length: int, ms: Any) -> int:
        ctypes.memset(output, 0, 12 * length)
        return 0

    with pytest.raises(RuntimeError, match="parity"):
        metal_lut._verify_kernel(wrong)
    monkeypatch.setattr(metal_lut, "_kernel", lambda *_args: 5)
    monkeypatch.setattr(metal_lut, "_failure", None)
    monkeypatch.delenv("PORTRAIT_CRAFT_METAL_LUT", raising=False)
    sample = np.ones((7, 9, 3), np.float32)
    lut = CubeLUT(2, np.zeros((8, 3), np.float32))
    assert metal_lut.try_metal_lut(sample, lut, 0.5) is None
    assert metal_lut._failure and "status 5" in metal_lut._failure
    assert sample.min() == 1
    np.testing.assert_array_equal(_apply_lut_cpu(sample, lut, 0.5), sample * 0.5)


@pytest.mark.skipif(not coreml.is_apple_silicon(), reason="requires a real Apple Silicon GPU")
def test_apple_metal_lut_crosses_tile_boundary() -> None:
    result = bench._measure_lut(1, cpu_only=False)
    assert result["metal"]["max_abs"] <= 2e-6
