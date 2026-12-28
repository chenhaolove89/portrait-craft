from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import portrait_craft.ai_runtime as ai_runtime
from portrait_craft.ai_runtime.cache import AssetMapCache, compute_array_sha256
from portrait_craft.ai_runtime.hardware import (
    GPUDeviceInfo,
    HardwareProfiler,
    build_tier_profiles,
    recommend_tier,
)
from portrait_craft.ai_runtime.manager import (
    ModelManager,
    ModelSecurityError,
    default_models_root,
)
from portrait_craft.ai_runtime.manifest import (
    ALLOWED_DOWNLOAD_HOSTS,
    ModelCatalog,
    ModelSpec,
    load_builtin_manifest,
)
from portrait_craft.ai_runtime.pool import ModelPool, is_oom_error
from portrait_craft.ai_runtime.vision import (
    FaceParsingMaps,
    HeavyAIVisionSuite,
    _build_face_parsing_maps,
)
from portrait_craft.api.app import create_app
from portrait_craft.core.edit_settings import EditSettings, RepairStroke
from portrait_craft.retouch.adjustments import _blur_background_depth_3d, apply_adjustments
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter, texture_preserving_inpaint
from portrait_craft.retouch.manual_repair import apply_repairs
from portrait_craft.retouch.skin_sculpt import build_accessory_guards
from portrait_craft.retouch.subject import MediaPipeSubjectMasker
from portrait_craft.runtime import create_container


class _FakeIO:
    def __init__(self, name: str, shape: list[int | str], type_str: str = "tensor(float)") -> None:
        self.name = name
        self.shape = shape
        self.type = type_str


class _FakeOnnxSession:
    """In-memory mock ONNX session supporting matte / parsing / depth / inpaint contracts."""

    def __init__(self, model_path: Path, providers: list[str] | tuple[str, ...]) -> None:
        self.model_path = model_path
        self.providers = list(providers)
        self.closed = False
        stem = model_path.stem.lower()
        name = str(model_path).lower()
        self.kind = "unknown"
        if "birefnet" in name or "matte" in stem:
            self.kind = "matte"
            self._inputs = [_FakeIO("input_image", [1, 3, 256, 256], "tensor(float16)")]
        elif "depth" in name:
            self.kind = "depth"
            self._inputs = [_FakeIO("pixel_values", [1, 3, 280, 280], "tensor(float)")]
        elif "sapiens_seg" in name:
            self.kind = "sapiens_seg"
            self._inputs = [_FakeIO("pixel_values", [1, 3, 256, 192], "tensor(float16)")]
        elif "scrfd" in name:
            self.kind = "scrfd"
            self._inputs = [_FakeIO("input.1", [1, 3, 640, 640], "tensor(float)")]
        elif "vit_age_gender" in name:
            self.kind = "vit_age_gender"
            self._inputs = [_FakeIO("pixel_values", [1, 3, 224, 224], "tensor(float)")]
        elif "ade20k" in name:
            self.kind = "ade20k"
            self._inputs = [_FakeIO("pixel_values", [1, 3, 256, 256], "tensor(float)")]
        elif "bisenet" in name:
            self.kind = "parsing_bisenet"
            self._inputs = [_FakeIO("input", [1, 3, 256, 256], "tensor(float)")]
        elif "segformer" in name or "parsing" in name:
            self.kind = "parsing_segformer"
            self._inputs = [_FakeIO("pixel_values", [1, 3, 256, 256], "tensor(float)")]
        else:
            self.kind = "inpaint"
            self._inputs = [
                _FakeIO("image", [1, 3, 256, 256], "tensor(float)"),
                _FakeIO("mask", [1, 1, 256, 256], "tensor(float)"),
            ]

    def get_inputs(self) -> list[_FakeIO]:
        return self._inputs

    def get_providers(self) -> list[str]:
        return self.providers

    def run(self, _output_names: None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        if self.kind == "matte":
            tensor = next(iter(feeds.values()))
            _, _, h, w = tensor.shape
            yy, xx = np.ogrid[:h, :w]
            dist = np.sqrt(((xx - w * 0.5) / (w * 0.25)) ** 2 + ((yy - h * 0.5) / (h * 0.35)) ** 2)
            logits = np.clip((1.0 - dist) * 6.0, -8.0, 8.0).astype(np.float32)
            return [logits[None, None, ...]]

        if self.kind == "depth":
            tensor = next(iter(feeds.values()))
            _, _, h, w = tensor.shape
            # Top/near vs far: bottom-center near (high value), upper corners far (low value)
            y_grad = np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None]
            depth = np.broadcast_to(y_grad, (h, w)).copy()
            depth[int(h * 0.25) : int(h * 0.75), int(w * 0.3) : int(w * 0.7)] = 0.88
            return [depth[None, ...]]

        if self.kind == "sapiens_seg":
            tensor = next(iter(feeds.values()))
            _, _, h, w = tensor.shape
            logits = np.full((1, 28, max(16, h // 4), max(16, w // 4)), -6.0, dtype=np.float32)
            logits[0, 0, :, :] = 4.0
            return [logits]

        if self.kind == "scrfd":
            tensor = next(iter(feeds.values()))
            _, _, h, w = tensor.shape
            scores = [np.zeros(((h // s) * (w // s) * 2, 1), dtype=np.float32) for s in (8, 16, 32)]
            boxes = [np.zeros(((h // s) * (w // s) * 2, 4), dtype=np.float32) for s in (8, 16, 32)]
            kps = [np.zeros(((h // s) * (w // s) * 2, 10), dtype=np.float32) for s in (8, 16, 32)]
            return scores + boxes + kps

        if self.kind == "vit_age_gender":
            return [np.array([[28.0, 0.85]], dtype=np.float32)]

        if self.kind == "ade20k":
            tensor = next(iter(feeds.values()))
            _, _, h, w = tensor.shape
            logits = np.full((1, 150, max(16, h // 4), max(16, w // 4)), -6.0, dtype=np.float32)
            logits[0, 2, :, :] = 4.0
            return [logits]

        if self.kind in {"parsing_segformer", "parsing_bisenet"}:
            tensor = next(iter(feeds.values()))
            _, _, h, w = tensor.shape
            logits = np.full((1, 19, h, w), -6.0, dtype=np.float32)
            if self.kind == "parsing_segformer":
                skin_id, glass_id, lip_id, hair_id, earr_id, neck_id = 1, 3, 11, 13, 15, 17
            else:
                skin_id, glass_id, lip_id, hair_id, earr_id, neck_id = 1, 6, 12, 17, 9, 14
            logits[0, skin_id, :, :] = 4.0
            logits[0, hair_id, : int(h * 0.18), :] = 9.0
            logits[0, glass_id, int(h * 0.28) : int(h * 0.44), int(w * 0.25) : int(w * 0.75)] = 9.0
            logits[0, lip_id, int(h * 0.65) : int(h * 0.75), int(w * 0.38) : int(w * 0.62)] = 9.0
            logits[0, earr_id, int(h * 0.50) : int(h * 0.62), : int(w * 0.14)] = 9.0
            logits[0, neck_id, int(h * 0.78) :, int(w * 0.32) : int(w * 0.68)] = 9.0
            return [logits]

        # inpaint: fill region with uniform smooth neutral gray [0.75, 0.75, 0.75]
        img = feeds[self._inputs[0].name]
        out = np.full_like(img, 0.75, dtype=np.float32)
        return [out]

    def close(self) -> None:
        self.closed = True


def _fake_model_bytes(tag: str) -> tuple[bytes, str]:
    payload = f"ONNX-FAKE-WEIGHT-{tag}".encode()
    return payload, hashlib.sha256(payload).hexdigest()


def _test_catalog_with_fake_hashes() -> tuple[ModelCatalog, dict[str, bytes]]:
    base = load_builtin_manifest()
    specs: list[ModelSpec] = []
    blobs: dict[str, bytes] = {}
    for spec in base.models:
        data, digest = _fake_model_bytes(spec.id)
        blobs[spec.id] = data
        specs.append(
            spec.model_copy(
                update={
                    "sha256": digest,
                    "size_bytes": len(data),
                    "size_mb": round(len(data) / (1024 * 1024) + 0.01, 2),
                }
            )
        )
    return ModelCatalog(version=base.version, models=specs), blobs


# ---------------------------------------------------------------------------
# 1. Hardware Profiler & T0-T3 Auto-Tiering Tests
# ---------------------------------------------------------------------------


def test_hardware_profiler_routes_all_tiers_accurately() -> None:
    # T0: No dGPU / CPU only / 8 GB RAM
    t0_prof = HardwareProfiler(
        ram_probe=lambda: (8192, 4096),
        ort_probe=lambda: (True, "1.20.0", ["CPUExecutionProvider"]),
        gpu_probe=lambda _ram, _p: GPUDeviceInfo(name="CPU Fallback", vendor="cpu", backend="cpu"),
    ).profile()
    assert t0_prof.recommended_tier == "lite"
    assert t0_prof.active_profile.tier_code == "T0"
    assert t0_prof.active_profile.vram_budget_mb == 512

    # T1: 4 GB laptop GPU
    t1_prof = HardwareProfiler(
        ram_probe=lambda: (16384, 9000),
        ort_probe=lambda: (True, "1.20.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _ram, _p: GPUDeviceInfo(
            name="RTX 3050 Laptop",
            vendor="nvidia",
            vram_total_mb=4096,
            vram_free_mb=3600,
            discrete=True,
            fp16_supported=True,
            backend="cuda",
        ),
    ).profile()
    assert t1_prof.recommended_tier == "standard"
    assert t1_prof.active_profile.tier_code == "T1"
    assert t1_prof.active_profile.vram_budget_mb <= 3276

    # T2 (8 GB): RTX 2080 8GB target budget <= 6144 MB
    t2_2080 = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _ram, _p: GPUDeviceInfo(
            name="NVIDIA GeForce RTX 2080",
            vendor="nvidia",
            vram_total_mb=8192,
            vram_free_mb=7200,
            discrete=True,
            compute_capability="7.5",
            fp16_supported=True,
            backend="cuda",
        ),
    ).profile()
    assert t2_2080.recommended_tier == "pro"
    assert t2_2080.active_profile.tier_code == "T2"
    assert t2_2080.active_profile.vram_budget_mb <= 6144
    assert t2_2080.active_profile.keep_resident is False

    # T3 (12 GB): pro_max tier with budget up to 9728 MB
    t3_12g = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _ram, _p: GPUDeviceInfo(
            name="NVIDIA GeForce RTX 4070",
            vendor="nvidia",
            vram_total_mb=12288,
            vram_free_mb=11000,
            discrete=True,
            fp16_supported=True,
            backend="cuda",
        ),
    ).profile()
    assert t3_12g.recommended_tier == "pro_max"
    assert t3_12g.active_profile.tier_code == "T3"
    assert t3_12g.active_profile.vram_budget_mb == 9728

    # T4 (24 GB): Ultra resident mode with ultra_memory_class=24gb_plus
    t4_prof = HardwareProfiler(
        ram_probe=lambda: (65536, 48000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _ram, _p: GPUDeviceInfo(
            name="NVIDIA GeForce RTX 4090",
            vendor="nvidia",
            vram_total_mb=24576,
            vram_free_mb=22000,
            discrete=True,
            fp16_supported=True,
            backend="cuda",
        ),
    ).profile()
    assert t4_prof.recommended_tier == "ultra"
    assert t4_prof.active_profile.tier_code == "T4"
    assert t4_prof.ultra_memory_class == "24gb_plus"
    assert t4_prof.active_profile.ultra_memory_class == "24gb_plus"
    assert t4_prof.active_profile.keep_resident is True

    # Apple CoreML & AMD DirectML vendor diversity checks
    apple_gpu = GPUDeviceInfo(
        name="Apple Silicon M3 Max Unified Memory",
        vendor="apple",
        vram_total_mb=32768,
        vram_free_mb=24000,
        discrete=True,
        fp16_supported=True,
        backend="coreml",
    )
    assert recommend_tier(apple_gpu, 32768) == "ultra"

    amd_gpu = GPUDeviceInfo(
        name="AMD Radeon RX 7800 XT",
        vendor="amd",
        vram_total_mb=16384,
        vram_free_mb=14000,
        discrete=True,
        fp16_supported=True,
        backend="directml",
    )
    assert recommend_tier(amd_gpu, 32768) == "ultra"
    profiles = build_tier_profiles(amd_gpu)
    assert profiles["pro"].recommended_models["matte"] == "birefnet-portrait-fp16"


# ---------------------------------------------------------------------------
# 2. ModelPool LRU Eviction, 180s Idle Unload & OOM Circuit Breaker Tests
# ---------------------------------------------------------------------------


def test_model_pool_lru_180s_idle_and_oom_downgrade_chain(tmp_path: Path) -> None:
    now = [100.0]
    catalog = load_builtin_manifest()
    created: list[_FakeOnnxSession] = []

    def _factory(path: Path, providers: list[str] | tuple[str, ...]) -> _FakeOnnxSession:
        s = _FakeOnnxSession(path, providers)
        created.append(s)
        return s

    pool = ModelPool(
        vram_budget_mb=5750,
        max_loaded_models=2,
        keep_resident=False,
        idle_unload_seconds=180.0,
        session_factory=_factory,  # type: ignore[arg-type]
        clock=lambda: now[0],
    )

    m_matte = catalog.get("birefnet-portrait-fp16")
    m_depth = catalog.get("depth-anything-v3-mono-large-q4f16")
    m_inpaint = catalog.get("lama-inpaint-large")
    assert m_matte and m_depth and m_inpaint

    p1 = tmp_path / "birefnet-portrait.onnx"
    p2 = tmp_path / "depth-base.onnx"
    p3 = tmp_path / "lama.onnx"
    for p in (p1, p2, p3):
        p.write_bytes(b"fake")

    pool.acquire(m_matte, p1, providers=["CUDAExecutionProvider"])
    now[0] += 10.0
    pool.acquire(m_depth, p2, providers=["CUDAExecutionProvider"])
    assert pool.status().loaded_count == 2
    assert created[0].closed is False

    # Acquiring 3rd model triggers budget/slot LRU eviction of oldest (m_matte)
    now[0] += 10.0
    pool.acquire(m_inpaint, p3, providers=["CUDAExecutionProvider"])
    assert created[0].closed is True
    assert pool.status().evictions >= 1

    # Advancing clock >= 180s triggers automatic idle eviction
    now[0] += 181.0
    evicted = pool.evict_idle()
    assert set(evicted) == {m_depth.id, m_inpaint.id}
    assert pool.status().loaded_count == 0

    # OOM Circuit Breaker: primary T3 model fails CUDA OOM on all tile steps AND CPU,
    # then downgrades cleanly to secondary T1/T0 model!
    attempts: list[tuple[str, int, tuple[str, ...]]] = []

    def _oom_factory(path: Path, providers: list[str] | tuple[str, ...]) -> _FakeOnnxSession:
        return _FakeOnnxSession(path, providers)

    oom_pool = ModelPool(
        vram_budget_mb=5500,
        max_loaded_models=3,
        session_factory=_oom_factory,  # type: ignore[arg-type]
    )
    m_lite = catalog.get("birefnet-lite-fp16")
    assert m_lite
    p_lite = tmp_path / "birefnet-lite.onnx"
    p_lite.write_bytes(b"fake")

    def _runner(loaded, tile: int) -> str:
        attempts.append((loaded.model_id, tile, (loaded.provider,)))
        if loaded.model_id == m_matte.id:
            raise RuntimeError("CUDA out of memory: BFCArena failed to allocate")
        if loaded.model_id == m_lite.id and tile > 512:
            raise RuntimeError("CUDA_ERROR_OUT_OF_MEMORY at high tile")
        return f"ok:{loaded.model_id}:{tile}:{loaded.provider}"

    res = oom_pool.run_with_oom_guard(
        [(m_matte, p1), (m_lite, p_lite)],
        _runner,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        initial_tile_size=1024,
    )
    assert res is not None
    assert res.model_id == m_lite.id
    assert res.tile_size == 512
    assert res.downgraded_from == m_matte.id
    stats = oom_pool.status()
    assert stats.oom_events >= 1
    assert "OOM on" in (stats.last_fallback_reason or "")
    assert is_oom_error(RuntimeError("DML device removed 0x887A0005"))
    assert is_oom_error(RuntimeError("DmlGraphFusionHelper: 8007000E"))
    assert is_oom_error(UnicodeDecodeError("utf-8", b"8007000E \xff", 9, 10, "invalid byte"))

    # If every candidate exhausts OOM, return None cleanly (caller falls back to v3)
    res_none = oom_pool.run_with_oom_guard(
        [(m_matte, p1)],
        lambda _l, _t: (_ for _ in ()).throw(MemoryError("out of memory")),
        providers=["CUDAExecutionProvider"],
        initial_tile_size=768,
    )
    assert res_none is None


# ---------------------------------------------------------------------------
# 3. Content-Addressed AssetMapCache Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("edge", [128, 768])
def test_retrieved_photo_does_not_alias_the_source_or_cache(tmp_path: Path, edge: int) -> None:
    # 128 fits 4 MiB. 768 is intentionally disk-only.
    cache = AssetMapCache(cache_dir=tmp_path, max_memory_bytes=4 << 20)
    source = np.full((edge, edge, 3), 0.25, np.float32)
    key = cache.put("frame", "restore", "model", {"rgb": source})
    assert (key in cache._memory) == (edge == 128)
    source.fill(1.0)
    found = cache.get("frame", "restore", "model")
    assert found is not None and np.all(found["rgb"] == 0.25)
    found["rgb"].fill(0.0)
    reread = cache.get("frame", "restore", "model")
    assert reread is not None and np.all(reread["rgb"] == 0.25)


def test_asset_map_cache_sha256_memory_disk_and_traversal_guard(tmp_path: Path) -> None:
    cache = AssetMapCache(cache_dir=tmp_path / "cache", max_memory_items=2, max_disk_bytes=120_000)
    img_a = np.full((32, 32, 3), 120, dtype=np.uint8)
    img_b = img_a.copy()
    img_b[0, 0, 0] = 121
    sha_a = compute_array_sha256(img_a)
    sha_b = compute_array_sha256(img_b)
    assert sha_a != sha_b

    matte = np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape(32, 32)
    cache.put(sha_a, "matte", "birefnet-portrait-fp16", {"matte": matte})

    # Memory hit
    hit_mem = cache.get(sha_a, "matte", "birefnet-portrait-fp16")
    assert hit_mem is not None
    np.testing.assert_allclose(hit_mem["matte"], matte, atol=1e-6)
    # Different image pixel digest misses cleanly
    assert cache.get(sha_b, "matte", "birefnet-portrait-fp16") is None

    # Re-create cache object pointing to same disk dir -> hits disk .npz
    cache2 = AssetMapCache(cache_dir=tmp_path / "cache", max_memory_items=2, max_disk_bytes=120_000)
    hit_disk = cache2.get(sha_a, "matte", "birefnet-portrait-fp16")
    assert hit_disk is not None
    np.testing.assert_allclose(hit_disk["matte"], matte, atol=1e-6)

    with pytest.raises(ValueError, match="Invalid cache key digest"):
        cache._disk_path("../escape")  # noqa: SLF001


# ---------------------------------------------------------------------------
# 4. ModelCatalog & ModelManager Security / Manifest Download / SHA-256 Tests
# ---------------------------------------------------------------------------


def test_default_models_dir_outside_git_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PORTRAIT_CRAFT_MODELS_DIR", raising=False)
    repo_root = Path(inspect.getfile(ai_runtime)).resolve().parents[3]
    default_dir = default_models_root()
    assert not default_dir.is_relative_to(repo_root)


async def test_manifest_download_security_ssrf_block_and_sha256_verification(tmp_path: Path) -> None:
    catalog, blobs = _test_catalog_with_fake_hashes()
    target_id = "birefnet-lite-fp16"
    target_spec = catalog.get(target_id)
    assert target_spec is not None
    assert "huggingface.co" in ALLOWED_DOWNLOAD_HOSTS

    corrupt_mode = [False]

    def _transport_handler(request: httpx.Request) -> httpx.Response:
        req_url = str(request.url)
        if req_url == target_spec.url:
            body = bytearray(blobs[target_id])
            if corrupt_mode[0]:
                body[-1] ^= 0xFF
            return httpx.Response(200, content=bytes(body))
        for spec in catalog.models:
            if req_url == spec.url:
                return httpx.Response(200, content=blobs[spec.id])
        return httpx.Response(404)

    transport = httpx.MockTransport(_transport_handler)
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        catalog=catalog,
        profiler=HardwareProfiler(
            ram_probe=lambda: (32768, 22000),
            ort_probe=lambda: (False, None, []),
            gpu_probe=lambda _r, _p: GPUDeviceInfo(
                name="NVIDIA GeForce RTX 2080",
                vendor="nvidia",
                vram_total_mb=8192,
                vram_free_mb=7000,
                discrete=True,
                fp16_supported=True,
                backend="cuda",
            ),
        ),
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )

    # SSRF / unregistered arbitrary model IDs & path traversal must fail deterministically
    with pytest.raises(ModelSecurityError):
        await mgr.download_model("https://evil.invalid/payload.onnx")
    with pytest.raises(ModelSecurityError):
        await mgr.download_model("../escape-model")
    with pytest.raises(ValueError, match="https"):
        ModelSpec(
            id="evil-http-model",
            name="Bad HTTP",
            slot="matte",
            tier="lite",
            min_vram_gb=0.0,
            est_vram_mb=100,
            size_mb=1.0,
            size_bytes=1024,
            license="MIT",
            sha256="a" * 64,
            url="http://huggingface.co/insecure.onnx",
            filename="bad.onnx",
            input_size=256,
        )
    with pytest.raises(ValueError, match="allowlist"):
        ModelSpec(
            id="evil-ssrf-model",
            name="Bad SSRF",
            slot="matte",
            tier="lite",
            min_vram_gb=0.0,
            est_vram_mb=100,
            size_mb=1.0,
            size_bytes=1024,
            license="MIT",
            sha256="a" * 64,
            url="https://169.254.169.254/latest/meta-data/",
            filename="ssrf.onnx",
            input_size=256,
        )

    # Corrupt payload fails SHA-256 verification and cleans up partial file
    corrupt_mode[0] = True
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        await mgr.download_model(target_id)
    assert not mgr.is_installed(target_id)
    assert not mgr.resolve_model_path(target_spec).with_suffix(".onnx.part").exists()

    # Valid payload succeeds, installs into controlled user directory, verifies & deletes cleanly
    corrupt_mode[0] = False
    prog = await mgr.download_model(target_id)
    assert prog.status == "completed"
    assert prog.verified_sha256 == target_spec.sha256
    assert mgr.is_installed(target_id)
    verify = mgr.verify_model(target_id)
    assert verify["verified"] is True

    deleted = mgr.delete_model(target_id)
    assert deleted["deleted"] is True
    assert not mgr.is_installed(target_id)

    # Redirect SSRF protection: redirects to loopback/private IP or plain HTTP must be blocked
    redir_target = ["https://127.0.0.1/steal.onnx"]

    def _redir_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == target_spec.url:
            return httpx.Response(302, headers={"Location": redir_target[0]})
        return httpx.Response(200, content=blobs[target_id])

    mgr_redir = ModelManager(
        models_dir=tmp_path / "models_redir",
        cache_dir=tmp_path / "cache_redir",
        catalog=catalog,
        http_client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_redir_handler),
            follow_redirects=True,
        ),
    )
    with pytest.raises(ModelSecurityError, match="redirect blocked"):
        await mgr_redir.download_model(target_id)
    redir_target[0] = "http://huggingface.co/plain.onnx"
    with pytest.raises(ModelSecurityError, match="redirect blocked"):
        await mgr_redir.download_model(target_id)


# ---------------------------------------------------------------------------
# 5. Four Heavy AI Capability Slots + Seamless v3 Fallback Integration
# ---------------------------------------------------------------------------


def _legacy_face_parsing_overlay() -> ModelCatalog:
    payload, digest = _fake_model_bytes("segformer-b5-face-parsing-fp16")
    return ModelCatalog(
        version=2,
        models=[
            ModelSpec(
                id="segformer-b5-face-parsing-fp16",
                name="SegFormer-B5 FaceParsing (Overlay Test)",
                slot="face_parsing",
                tier="pro",
                recommended_tiers=["pro", "ultra"],
                min_vram_gb=2.0,
                est_vram_mb=900,
                size_mb=0.1,
                size_bytes=len(payload),
                license="Non-Commercial Research-Only",
                license_tier="personal_non_commercial",
                commercial_ok=False,
                sha256=digest,
                url="https://huggingface.co/example/segformer/resolve/main/segformer_b5_face.onnx",
                filename="segformer_b5_face.onnx",
                input_size=512,
                precision="fp16",
                preprocess={"label_scheme": "celeba_segformer"},
            )
        ],
    )


def _build_manager_with_fake_onnx(
    tmp_path: Path,
    install_ids: list[str],
    *,
    extra_catalog: ModelCatalog | None = None,
) -> tuple[ModelManager, ModelPool]:
    catalog, blobs = _test_catalog_with_fake_hashes()
    if extra_catalog is not None:
        catalog = catalog.merged(extra_catalog)
        for spec in extra_catalog.models:
            data, _ = _fake_model_bytes(spec.id)
            blobs[spec.id] = data
    pool = ModelPool(
        vram_budget_mb=5632,
        max_loaded_models=4,
        session_factory=lambda p, prov: _FakeOnnxSession(p, prov),  # type: ignore[arg-type]
    )
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        catalog=catalog,
        pool=pool,
        profiler=HardwareProfiler(
            ram_probe=lambda: (32768, 22000),
            ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
            gpu_probe=lambda _r, _p: GPUDeviceInfo(
                name="NVIDIA GeForce RTX 2080",
                vendor="nvidia",
                vram_total_mb=8192,
                vram_free_mb=7200,
                discrete=True,
                fp16_supported=True,
                backend="cuda",
            ),
        ),
    )
    has_noncommercial = False
    for mid in install_ids:
        spec = catalog.get(mid)
        assert spec is not None
        if not spec.commercial_ok:
            has_noncommercial = True
        path = mgr.resolve_model_path(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blobs[mid])
    if has_noncommercial:
        mgr.set_runtime_config(commercial_only=False)
    return mgr, pool


def test_auto_inpaint_keeps_small_separate_repairs_at_native_resolution() -> None:
    image = np.full((300, 240, 3), (145, 110, 97), dtype=np.uint8)
    small = np.zeros(image.shape[:2], dtype=np.uint8)
    small[80:89, 50:59] = 255
    small[180:195, 160:175] = 255
    result_ai = np.full_like(image, 120)
    modes: list[str] = []

    def inpaint_roi(_image, _mask, *, engine_mode):
        modes.append(engine_mode)
        return result_ai, "lama-inpaint-large"

    inpainter = OptionalOnnxLamaInpainter(vision_suite=SimpleNamespace(inpaint_roi=inpaint_roi))
    expected = texture_preserving_inpaint(image, small, 3)
    np.testing.assert_array_equal(inpainter.inpaint(image, small, 3), expected)
    np.testing.assert_array_equal(inpainter.inpaint(image, small, 3, engine_mode="cv"), expected)
    assert modes == []
    assert inpainter.inpaint(image, small, 3, engine_mode="ai") is result_ai

    large = small.copy()
    large[80:110, 50:82] = 255
    assert inpainter.inpaint(image, large, 3) is result_ai
    assert modes == ["ai", "auto"]


def test_lama_reuses_confirmed_cpu_fallback_after_session_eviction(tmp_path: Path) -> None:
    spec = load_builtin_manifest().get("lama-inpaint-large")
    assert spec is not None
    model_path = tmp_path / "lama.onnx"
    model_path.write_bytes(b"fake")
    attempts: list[str] = []
    providers = ("DmlExecutionProvider", "CPUExecutionProvider")
    pool = ModelPool(vram_budget_mb=5500, session_factory=_FakeOnnxSession)

    def run(loaded, _tile):
        attempts.append(loaded.provider)
        if loaded.provider == "DmlExecutionProvider":
            raise UnicodeDecodeError("utf-8", b"\xb2", 0, 1, "invalid start byte")
        return "output"

    first = pool.run_with_oom_guard([(spec, model_path)], run, providers=providers)
    assert first is not None and first.provider == "CPUExecutionProvider"
    pool.unload_all()
    second = pool.run_with_oom_guard([(spec, model_path)], run, providers=providers)
    assert second is not None and second.value == first.value
    assert attempts == ["DmlExecutionProvider", "CPUExecutionProvider", "CPUExecutionProvider"]


def test_four_heavy_ai_slots_inference_and_fallback(tmp_path: Path) -> None:
    mgr, pool = _build_manager_with_fake_onnx(
        tmp_path,
        [
            "birefnet-portrait-fp16",
            "segformer-b5-face-parsing-fp16",
            "depth-anything-v2-small-fp16",
            "lama-inpaint-large",
        ],
        extra_catalog=_legacy_face_parsing_overlay(),
    )
    suite = HeavyAIVisionSuite(mgr)
    img = np.full((128, 128, 3), 90, dtype=np.uint8)
    img[24:104, 32:96] = (180, 140, 120)

    # Slot 1: BiRefNet Matte + SubjectMasker integration + Cache hit
    masker = MediaPipeSubjectMasker(vision_suite=suite)
    matte_res = suite.predict_matte(img)
    assert matte_res is not None
    matte_arr, used_id = matte_res
    assert used_id == "birefnet-portrait-fp16"
    assert float(matte_arr[64, 64]) > 0.75
    assert float(matte_arr[2, 2]) < 0.25
    subj_matte = masker.matte(img)
    assert subj_matte.shape == (128, 128)
    # Cache prevents duplicate inference count increment on same sha256
    uses_before = pool.status().loaded_models[0]["use_count"]
    assert suite.predict_matte(img) is not None
    assert pool.status().loaded_models[0]["use_count"] == uses_before

    # Slot 2: 19-class FaceParsing (both SegFormer and BiSeNet class order mappings)
    fp_crop = np.full((80, 80, 3), 185, dtype=np.uint8)
    parsed = suite.predict_face_parsing_for_crop(fp_crop)
    assert isinstance(parsed, FaceParsingMaps)
    assert parsed.eyeglass_region[28, 40] > 0.8
    assert parsed.lips_and_brows[56, 40] > 0.8
    assert parsed.neck[70, 40] > 0.8
    # Verify skin_sculpt honors FaceParsing neck/hair/eyeglass/makeup guards
    skin_u8 = np.full((80, 80), 255, dtype=np.uint8)
    guards = build_accessory_guards(fp_crop, None, skin_u8, face_parsing=parsed)
    assert guards.makeup_protect_mask is not None
    assert float(guards.makeup_protect_mask[56, 40]) > 0.7
    assert guards.working_skin_mask[4, 4] < 40  # hair top excluded

    # BiSeNet index decoding equivalence
    raw_bis = np.full((19, 64, 64), -5.0, dtype=np.float32)
    raw_bis[6, 10:20, 10:50] = 8.0  # eye_g in BiSeNet
    raw_bis[12, 40:48, 20:44] = 8.0  # u_lip in BiSeNet
    bis_maps = _build_face_parsing_maps(
        np.zeros((64, 64, 3), dtype=np.uint8), raw_bis, scheme="celeba_bisenet", model_id="bisenet-face-parsing",
    )
    assert float(bis_maps.eyeglass_region[15, 30]) > 0.8
    assert float(bis_maps.lips_and_brows[44, 32]) > 0.8

    # Slot 3: Depth Anything V2 3D Optical Bokeh (far blurs more than focal plane + anti-bleed)
    depth_res = suite.predict_depth(img)
    assert depth_res is not None
    depth_map, depth_id = depth_res
    assert depth_id == "depth-anything-v2-small-fp16"
    # High-frequency checkerboard background + crisp subject to measure blur attenuation
    yy, xx = np.indices((128, 128))
    pattern = (((xx // 2) + (yy // 2)) % 2) * 180 + 30
    textured = np.stack([pattern, pattern, pattern], axis=-1).astype(np.uint8)
    fg_matte = np.zeros((128, 128), dtype=np.float32)
    fg_matte[36:96, 40:88] = 1.0
    depth_scene = np.linspace(0.05, 0.90, 128, dtype=np.float32)[:, None] * np.ones((1, 128), dtype=np.float32)
    depth_scene[36:96, 40:88] = 0.85
    blurred_3d = _blur_background_depth_3d(
        textured, fg_matte, depth_scene, amount=0.9, auto_focus=True, aperture=0.85,
    )
    # Far top edge should be strongly smoothed (low std) while near lower background stays sharper!
    far_std = float(np.std(blurred_3d[:16, :30].astype(np.float32)))
    near_bg_std = float(np.std(blurred_3d[102:120, :30].astype(np.float32)))
    subj_std = float(np.std(blurred_3d[44:84, 48:80].astype(np.float32)))
    assert far_std < near_bg_std * 0.75
    assert subj_std > 75.0  # subject protected

    # Ensure apply_adjustments routes depth_3d vs fallback gaussian_2d
    pil_img = apply_adjustments(
        SimpleNamespace(convert=lambda _m: textured, width=128, height=128)  # type: ignore[arg-type]
        if False
        else __import__("PIL.Image", fromlist=["Image"]).fromarray(textured),
        EditSettings(background_blur=0.8, background_blur_mode="depth_3d", depth_auto_focus=True),
        lambda _rgb: fg_matte,
        depth_map=lambda _rgb: depth_scene,
    )
    assert np.asarray(pil_img).shape == (128, 128, 3)

    # Slot 4: LaMa AI Inpainting vs CV fallback & stroke engine="ai"/"cv"
    inpainter = OptionalOnnxLamaInpainter(vision_suite=suite)
    blemished = np.full((96, 96, 3), 120, dtype=np.uint8)
    blemished[40:56, 40:56] = 15
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[42:54, 42:54] = 255
    ai_out = inpainter.inpaint(blemished, mask, 5, engine_mode="ai")
    # Fake LaMa filled center near 0.75 * 255 (~191), visibly distinct from CV neighbor (120)
    assert int(ai_out[48, 48, 0]) > 170
    blemished_f32 = blemished.astype(np.float32) / 255.0
    cv_out = apply_repairs(
        blemished_f32,
        [RepairStroke(kind="heal", points=[(0.5, 0.5)], size=0.28, feather=0.0, flow=1.0, engine="cv")],
        inpainter=inpainter,
    )
    assert abs(float(cv_out[48, 48, 0]) - (120.0 / 255.0)) < 0.08
    # Also ensure AI heal output differs from CV and stays in range (via Direct ROI inpaint above & stroke)
    ai_stroke_out = apply_repairs(
        blemished_f32,
        [RepairStroke(kind="heal", points=[(0.5, 0.5)], size=0.28, feather=0.0, flow=1.0, engine="ai")],
        inpainter=inpainter,
    )
    assert float(ai_stroke_out[48, 48, 0]) > 0.65

    # Delete all installed ONNX models -> every slot falls back gracefully to v3 without errors
    for spec in mgr.catalog.models:
        if mgr.is_installed(spec.id):
            mgr.delete_model(spec.id)
    assert suite.predict_matte(img) is None
    assert suite.predict_depth(img) is None
    assert masker.matte(img).shape == (128, 128)
    full_blemish_mask = np.zeros((96, 96), dtype=np.uint8)
    full_blemish_mask[38:58, 38:58] = 255
    v3_heal = inpainter.inpaint(blemished, full_blemish_mask, 5, engine_mode="ai")
    assert abs(int(v3_heal[48, 48, 0]) - 120) < 18


# ---------------------------------------------------------------------------
# 6. FastAPI System Acceleration & Model Center Endpoint Integration Tests
# ---------------------------------------------------------------------------


def test_api_acceleration_and_model_center_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from portrait_craft.retouch.foundation_vision import unload_global_builtin_micro_suite

    # Clear process-wide builtin micro-suite sessions that earlier tests may have loaded
    # so the idle-unload assertion below tests this endpoint in isolation.
    unload_global_builtin_micro_suite()
    monkeypatch.setenv("PORTRAIT_CRAFT_MODELS_DIR", str(tmp_path / "user_models"))
    out_dir = tmp_path / "exports"
    container = create_container(read_roots=[tmp_path], write_roots=[out_dir])
    api = create_app(container)

    # Inject small image using PIL (handles non-ASCII Windows paths cleanly) to test /api/edit/precompute
    from PIL import Image

    sample_img = tmp_path / "sample.png"
    Image.fromarray(np.full((64, 64, 3), 140, dtype=np.uint8)).save(sample_img)

    with TestClient(api, client=("127.0.0.1", 50000)) as client:
        r_acc = client.get("/api/system/acceleration")
        assert r_acc.status_code == 200
        data = r_acc.json()
        assert data["hardware"]["effective_tier"] in {"lite", "standard", "pro", "ultra"}
        assert data["runtime_config"]["model_preference"] == "quality"
        assert {
            "matte",
            "face_parsing",
            "depth",
            "inpaint",
            "relight",
            "restore",
            "face_restore",
        }.issubset(set(data["slots"]))

        # Switch tier override to lite and verify persistence across POST
        r_set = client.post(
            "/api/system/acceleration", json={"tier_override": "lite", "model_preference": "efficiency"},
        )
        assert r_set.status_code == 200
        assert r_set.json()["hardware"]["effective_tier"] == "lite"
        assert r_set.json()["runtime_config"]["model_preference"] == "efficiency"
        assert r_set.json()["slots"]["face_detector"]["target_model_id"] == "yunet-face-detector"

        r_models = client.get("/api/models")
        assert r_models.status_code == 200
        assert len(r_models.json()["models"]) >= 12

        # Unregistered model download must be rejected with 422
        r_bad = client.post("/api/models/download", json={"model_id": "https://evil.com/x.onnx"})
        assert r_bad.status_code == 422

        # Unload works cleanly even when idle
        r_unload = client.post("/api/system/acceleration/unload", json={})
        assert r_unload.status_code == 200
        assert r_unload.json()["unloaded"] == 0

        # Precompute endpoint runs cleanly on readable portrait path (even with no models installed)
        r_pre = client.post("/api/edit/precompute", json={"input_path": str(sample_img)})
        assert r_pre.status_code == 200
        assert "source_sha256" in r_pre.json()["precomputed"]


def test_default_onnx_session_factory_enforces_directml_safe_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    from portrait_craft.ai_runtime.pool import default_onnx_session_factory

    captured: dict[str, object] = {}

    class _FakeExecMode:
        ORT_SEQUENTIAL = "ORT_SEQUENTIAL"

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.enable_mem_pattern = True
            self.enable_cpu_mem_arena = True
            self.execution_mode = "DEFAULT"
            self.log_severity_level = 2

    class _CapturingSession:
        def __init__(self, path: str, *, sess_options: _FakeSessionOptions, providers: object) -> None:
            captured["path"] = path
            captured["sess_options"] = sess_options
            captured["providers"] = providers

    fake_ort = ModuleType("onnxruntime")
    fake_ort.ExecutionMode = _FakeExecMode  # type: ignore[attr-defined]
    fake_ort.SessionOptions = _FakeSessionOptions  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _CapturingSession  # type: ignore[attr-defined]
    fake_ort.get_available_providers = lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    model_file = tmp_path / "birefnet.onnx"
    model_file.write_bytes(b"fake")
    default_onnx_session_factory(model_file, ["DmlExecutionProvider", "CPUExecutionProvider"])

    opts = captured["sess_options"]
    assert isinstance(opts, _FakeSessionOptions)
    assert opts.enable_mem_pattern is False
    assert opts.enable_cpu_mem_arena is True
    assert opts.execution_mode == _FakeExecMode.ORT_SEQUENTIAL


def test_model_pool_defers_eviction_and_unload_while_inference_active(tmp_path: Path) -> None:
    import threading

    model_a = tmp_path / "birefnet_a.onnx"
    model_b = tmp_path / "depth_b.onnx"
    model_a.write_bytes(b"a")
    model_b.write_bytes(b"b")
    spec_a = ModelSpec(
        id="matte-a",
        name="Matte A",
        slot="matte",
        tier="pro",
        min_vram_gb=4.0,
        size_mb=10.0,
        size_bytes=1024,
        filename="birefnet_a.onnx",
        license="MIT",
        url="https://huggingface.co/test/a.onnx",
        sha256="a" * 64,
        est_vram_mb=2048,
        input_size=256,
    )
    spec_b = ModelSpec(
        id="depth-b",
        name="Depth B",
        slot="depth",
        tier="pro",
        min_vram_gb=4.0,
        size_mb=10.0,
        size_bytes=1024,
        filename="depth_b.onnx",
        license="MIT",
        url="https://huggingface.co/test/b.onnx",
        sha256="b" * 64,
        est_vram_mb=2048,
        input_size=256,
    )

    created_sessions: dict[str, _FakeOnnxSession] = {}

    def factory(path: Path, providers: list[str] | tuple[str, ...]) -> _FakeOnnxSession:
        sess = _FakeOnnxSession(path, providers)
        created_sessions[path.name] = sess
        return sess

    pool = ModelPool(vram_budget_mb=2500, max_loaded_models=1, session_factory=factory)
    entered_a = threading.Event()
    release_a = threading.Event()
    observed: dict[str, bool] = {}

    def run_a() -> None:
        def runner_a(loaded, _tile: int) -> str:
            entered_a.set()
            assert release_a.wait(timeout=5.0)
            observed["session_present_inside_runner"] = loaded.session is not None
            observed["session_open_inside_runner"] = bool(
                loaded.session is not None and not loaded.session.closed
            )
            return "ok-a"

        res = pool.run_with_oom_guard(
            [(spec_a, model_a)],
            runner_a,
            providers=("CPUExecutionProvider",),
        )
        assert res is not None and res.value == "ok-a"

    worker = threading.Thread(target=run_a)
    worker.start()
    assert entered_a.wait(timeout=5.0)

    # Trigger both LRU budget pressure (via model_b) and explicit unload_all while model_a is mid-inference.
    pool.acquire(spec_b, model_b, providers=("CPUExecutionProvider",))
    assert not created_sessions["birefnet_a.onnx"].closed
    pool.unload_all()
    assert not created_sessions["birefnet_a.onnx"].closed

    release_a.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert observed == {
        "session_present_inside_runner": True,
        "session_open_inside_runner": True,
    }
    assert created_sessions["birefnet_a.onnx"].closed is True


def test_apple_silicon_probe_and_coreml_session_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Apple Silicon chip identification, tier routing, and CoreML MLProgram options."""
    import sys

    import portrait_craft.ai_runtime.hardware as hw_mod
    from portrait_craft.ai_runtime.pool import default_onnx_session_factory

    monkeypatch.setattr(hw_mod, "_probe_nvidia_smi", lambda: None)
    monkeypatch.setattr(hw_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hw_mod.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hw_mod, "_probe_apple_silicon_chip", lambda: "Apple M3 Max")

    gpu = hw_mod._default_gpu_probe(36864, ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    assert gpu.vendor == "apple"
    assert gpu.backend == "coreml"
    assert "Apple M3 Max" in gpu.name
    assert recommend_tier(gpu, 36864) == "ultra"
    assert recommend_tier(gpu, 16384) == "pro"
    assert is_oom_error(RuntimeError("MPSGraph failed to allocate buffer")) is True

    captured: dict[str, object] = {}

    class _DummySessionOptions:
        enable_mem_pattern = True
        enable_cpu_mem_arena = True
        log_severity_level = 0

    def _fake_inference_session(path: str, sess_options: object, providers: object) -> SimpleNamespace:
        captured["path"] = path
        captured["providers"] = providers
        return SimpleNamespace(get_providers=lambda: ["CoreMLExecutionProvider"])

    fake_ort = SimpleNamespace(
        SessionOptions=_DummySessionOptions,
        get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        InferenceSession=_fake_inference_session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setenv("PORTRAIT_CRAFT_DATA_DIR", str(tmp_path))

    model_path = tmp_path / "dummy.onnx"
    model_path.write_bytes(b"ONNX")
    default_onnx_session_factory(model_path, ["CoreMLExecutionProvider", "CPUExecutionProvider"])

    providers_arg = captured["providers"]
    assert isinstance(providers_arg, list)
    assert isinstance(providers_arg[0], tuple)
    prov_name, prov_opts = providers_arg[0]
    assert prov_name == "CoreMLExecutionProvider"
    assert prov_opts["ModelFormat"] == "MLProgram"
    assert prov_opts["MLComputeUnits"] == "ALL"
    assert Path(prov_opts["ModelCacheDirectory"]).parent == tmp_path / "coreml_cache"
