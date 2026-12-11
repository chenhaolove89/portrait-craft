"""Tests for strict serial VRAM scheduling, stage-first batch prewarm, and multi-band BeautyGRPO fusion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)

from portrait_craft.ai_runtime.hardware import GPUDeviceInfo, HardwareProfiler
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.manifest import load_builtin_manifest
from portrait_craft.ai_runtime.orchestrator import (
    determine_batch_perception_slots,
    prewarm_batch_stage_first,
)
from portrait_craft.ai_runtime.pool import ModelPool
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.api.app import create_app
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.edit_settings import RelightSettings
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.beautygrpo import fuse_generative_portrait_guide
from portrait_craft.retouch.face import FACE_OVAL, LandmarkSkinMaskBuilder
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab
from portrait_craft.runtime import create_container


class _FakeSession:
    def __init__(self, _path: Path, providers: list[str] | tuple[str, ...]) -> None:
        self._providers = list(providers) or ["CPUExecutionProvider"]
        self.closed = False

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def close(self) -> None:
        self.closed = True


def _rtx2080_profiler() -> HardwareProfiler:
    return HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: GPUDeviceInfo(
            name="NVIDIA GeForce RTX 2080",
            vendor="nvidia",
            vram_total_mb=8192,
            vram_free_mb=7400,
            discrete=True,
            compute_capability="7.5",
            fp16_supported=True,
            bf16_supported=False,
            backend="cuda",
        ),
    )


def test_model_pool_strict_serial_evicts_heavy_keeps_lightweight_warm(tmp_path: Path) -> None:
    catalog = load_builtin_manifest()
    matte_spec = catalog.get("birefnet-portrait-fp16")
    depth_spec = catalog.get("depth-anything-v3-mono-large-q4f16")
    yunet_spec = catalog.get("yunet-face-detector")
    assert matte_spec is not None and depth_spec is not None and yunet_spec is not None

    matte_path = tmp_path / "matte.onnx"
    depth_path = tmp_path / "depth.onnx"
    yunet_path = tmp_path / "yunet.onnx"
    for path in (matte_path, depth_path, yunet_path):
        path.write_bytes(b"fake-onnx")

    pool = ModelPool(
        vram_budget_mb=6656,
        max_loaded_models=2,
        serial_mode=True,
        lightweight_vram_mb=200,
        session_factory=_FakeSession,
    )

    loaded_yunet = pool.acquire(yunet_spec, yunet_path, providers=("CUDAExecutionProvider",))
    loaded_matte = pool.acquire(matte_spec, matte_path, providers=("CUDAExecutionProvider",))
    assert pool.status().loaded_count == 2
    assert {m["model_id"] for m in pool.status().loaded_models} == {yunet_spec.id, matte_spec.id}

    # Loading a second heavy model in serial mode must evict the prior heavy model,
    # while keeping lightweight YuNet (<= 200 MB) warm.
    loaded_depth = pool.acquire(depth_spec, depth_path, providers=("CUDAExecutionProvider",))
    assert loaded_matte.session is None
    assert loaded_yunet.session is not None
    assert loaded_depth.session is not None
    assert {m["model_id"] for m in pool.status().loaded_models} == {yunet_spec.id, depth_spec.id}
    assert pool.status().serial_mode is True

    # unload_slot evicts only that slot
    assert pool.unload_slot("depth") == 1
    assert {m["model_id"] for m in pool.status().loaded_models} == {yunet_spec.id}

    # exclusive_vram_lease flushes everything (even lightweight sessions) for external FLUX subprocesses
    with pool.exclusive_vram_lease("beautygrpo"):
        assert pool.status().loaded_count == 0


def test_model_manager_rtx2080_8gb_serial_budget_and_execution_modes(tmp_path: Path) -> None:
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=_rtx2080_profiler(),
    )
    assert mgr.config.commercial_only is True
    assert mgr.config.execution_mode == "serial"
    assert mgr.pool.serial_mode is True
    assert mgr.pool.vram_budget_mb >= 6400
    assert mgr.snapshot.effective_tier == "pro"

    # Switching to auto / resident updates pool settings and persists across restart
    mgr.set_runtime_config(execution_mode="auto")
    assert mgr.pool.serial_mode is False
    assert mgr.pool.keep_resident is False

    mgr.set_runtime_config(execution_mode="resident")
    assert mgr.pool.serial_mode is False
    assert mgr.pool.keep_resident is True

    restarted = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=_rtx2080_profiler(),
    )
    assert restarted.config.execution_mode == "resident"
    assert restarted.pool.keep_resident is True


def test_stage_first_batch_orchestrator_runs_model_first_image_second(
    tmp_path: Path, monkeypatch,
) -> None:
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=_rtx2080_profiler(),
    )
    # Mark matte and depth weights installed on disk
    for mid in ("birefnet-portrait-fp16", "depth-anything-v3-small-int8"):
        spec = mgr.catalog.get(mid)
        assert spec is not None
        path = mgr.resolve_model_path(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-weight")

    vision = HeavyAIVisionSuite(mgr)
    events: list[tuple[str, str]] = []

    def fake_matte(rgb: np.ndarray, *, source_sha256: str | None = None):
        tag = f"img{int(rgb[0, 0, 0])}"
        events.append(("matte", tag))
        matte = np.full(rgb.shape[:2], 0.8, dtype=np.float32)
        mgr.map_cache.put(
            source_sha256 or "missing",
            "matte",
            "birefnet-portrait-fp16",
            {"matte": matte},
            variant=f"source-v2_{rgb.shape[0]}x{rgb.shape[1]}",
        )
        return matte, "birefnet-portrait-fp16"

    def fake_depth(rgb: np.ndarray, *, source_sha256: str | None = None):
        tag = f"img{int(rgb[0, 0, 0])}"
        events.append(("depth", tag))
        depth = np.full(rgb.shape[:2], 0.5, dtype=np.float32)
        mgr.map_cache.put(
            source_sha256 or "missing",
            "depth",
            "depth-anything-v3-small-int8",
            {"depth": depth},
            variant=f"source-v2_{rgb.shape[0]}x{rgb.shape[1]}",
        )
        return depth, "depth-anything-v3-small-int8"

    unloaded_slots: list[str] = []
    orig_unload_slot = mgr.pool.unload_slot

    def track_unload_slot(slot):
        unloaded_slots.append(slot)
        return orig_unload_slot(slot)

    monkeypatch.setattr(vision, "predict_matte", fake_matte)
    monkeypatch.setattr(vision, "predict_depth", fake_depth)
    monkeypatch.setattr(mgr.pool, "unload_slot", track_unload_slot)

    preset = get_preset("natural_portrait")
    preset = preset.model_copy(
        update={
            "adjustments": preset.adjustments.model_copy(
                update={
                    "background_blur": 0.45,
                    "relight": RelightSettings(preset="studio_left", strength=60.0),
                }
            )
        }
    )
    slots = determine_batch_perception_slots(preset)
    assert "matte" in slots and "depth" in slots and "relight" in slots

    images = {
        tmp_path / f"photo_{i}.jpg": np.full((32, 32, 3), (10 + i, 80, 120), dtype=np.uint8)
        for i in range(3)
    }
    report = prewarm_batch_stage_first(
        list(images.keys()),
        preset,
        vision,
        load_rgb=lambda p: images[p],
    )
    assert report.cancelled is False
    assert [s.slot for s in report.stages] == ["matte", "depth"]
    assert all(s.processed == 3 for s in report.stages)
    # Strict Model-First, Image-Second order: all 3 images finish matte before depth starts
    assert events == [
        ("matte", "img10"),
        ("matte", "img11"),
        ("matte", "img12"),
        ("depth", "img10"),
        ("depth", "img11"),
        ("depth", "img12"),
    ]
    assert unloaded_slots == ["matte", "depth"]
    cache_stats = mgr.map_cache.stats()
    assert cache_stats["memory_items"] == 6
    assert cache_stats["disk_items"] == 6


def _synthetic_face_landmarks() -> np.ndarray:
    landmarks = np.tile(np.array([120.0, 120.0], dtype=np.float32), (468, 1))
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    landmarks[list(FACE_OVAL), 0] = 120 + np.cos(angles) * 72
    landmarks[list(FACE_OVAL), 1] = 120 + np.sin(angles) * 86
    for connections, center, radii in (
        (FACEMESH_LEFT_EYE, (88.0, 116.0), (15.0, 6.0)),
        (FACEMESH_RIGHT_EYE, (152.0, 116.0), (15.0, 6.0)),
        (FACEMESH_LEFT_EYEBROW, (88.0, 96.0), (18.0, 4.0)),
        (FACEMESH_RIGHT_EYEBROW, (152.0, 96.0), (18.0, 4.0)),
        (FACEMESH_LIPS, (120.0, 164.0), (22.0, 8.0)),
    ):
        indices = sorted({index for edge in connections for index in edge})
        ang = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
        landmarks[indices, 0] = center[0] + np.cos(ang) * radii[0]
        landmarks[indices, 1] = center[1] + np.sin(ang) * radii[1]
    return landmarks


def test_multiband_beautygrpo_fusion_transfers_lighting_and_blemishes_while_locking_pores_and_features() -> None:
    mask = LandmarkSkinMaskBuilder().build((240, 240, 3), _synthetic_face_landmarks()).skin_mask
    rng = np.random.default_rng(42)
    pores = rng.normal(0.0, 3.6, (240, 240, 1)).astype(np.float32)
    clean_base = np.clip(np.array([196.0, 148.0, 122.0], dtype=np.float32) + pores, 0, 255).astype(np.uint8)
    clean_base[mask == 0] = (42, 46, 54)

    # Inject a low-frequency dark shadow patch (e.g. under-eye / cheek hollow) + mid-frequency red blemish
    base_lab = rgb_to_lab(clean_base)
    y, x = np.indices(mask.shape)
    low_shadow = np.exp(-((x - 86) ** 2 + (y - 134) ** 2) / 140.0).astype(np.float32)
    mid_spot = np.exp(-((x - 152) ** 2 + (y - 144) ** 2) / 18.0).astype(np.float32)
    base_lab[:, :, 0] -= 9.5 * low_shadow + 7.0 * mid_spot
    base_lab[:, :, 1] += 15.0 * mid_spot
    base_img = lab_to_rgb(base_lab)

    # Generative guide cleans both the low-frequency shadow and mid-frequency blemish,
    # blurs pores waxy (simulating diffusion), AND adds a global +12 RGB brightness/WB drift.
    waxy_clean = cv2.GaussianBlur(clean_base, (0, 0), 1.6)
    guide_img = np.clip(
        waxy_clean.astype(np.int16) + np.array([14, 11, 8], dtype=np.int16), 0, 255,
    ).astype(np.uint8)

    protection = np.zeros(mask.shape, dtype=np.float32)
    protection[146:160, 108:124] = 1.0  # protected true mole

    fused = fuse_generative_portrait_guide(
        base_img,
        base_img,
        mask,
        protection,
        face_height=172,
        strength=0.85,
        preserve_texture=0.95,
        generate=lambda _: guide_img,
    )
    assert fused is not None

    fused_lab = rgb_to_lab(fused)
    # 1) Low-frequency under-eye / cheek shadow is meaningfully lifted
    assert float(fused_lab[134, 86, 0]) > float(base_lab[134, 86, 0]) + 3.0
    # 2) Mid-frequency red blemish redness is strongly reduced
    assert float(fused_lab[144, 152, 1]) < float(base_lab[144, 152, 1]) - 5.0
    # 3) Global +12 exposure drift from generative guide is cancelled on bare forehead skin
    forehead = (y >= 56) & (y <= 78) & (x >= 96) & (x <= 144)
    assert abs(float(fused_lab[forehead, 0].mean()) - float(base_lab[forehead, 0].mean())) < 2.2
    # 4) Native ultra-high-frequency camera pores are preserved with >0.90 correlation
    base_gray = cv2.cvtColor(base_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fused_gray = cv2.cvtColor(fused, cv2.COLOR_RGB2GRAY).astype(np.float32)
    base_hf = base_gray - cv2.GaussianBlur(base_gray, (0, 0), 1.0)
    fused_hf = fused_gray - cv2.GaussianBlur(fused_gray, (0, 0), 1.0)
    corr = float(np.corrcoef(base_hf[forehead].ravel(), fused_hf[forehead].ravel())[0, 1])
    assert corr > 0.90
    # 5) Eyes, lips, background, and protected moles remain strictly byte-exact
    np.testing.assert_array_equal(fused[mask == 0], base_img[mask == 0])
    np.testing.assert_array_equal(fused[protection >= 0.55], base_img[protection >= 0.55])
    np.testing.assert_array_equal(fused[116, 88], base_img[116, 88])
    np.testing.assert_array_equal(fused[164, 120], base_img[164, 120])

    # 6) Grossly shifted / hallucinated generative guide is rejected cleanly
    displaced = np.roll(guide_img, 28, axis=1)
    assert (
        fuse_generative_portrait_guide(
            base_img,
            base_img,
            mask,
            protection,
            face_height=172,
            strength=0.85,
            generate=lambda _: displaced,
        )
        is None
    )


def test_api_system_acceleration_updates_execution_mode_and_default_quality_policy(tmp_path: Path) -> None:
    local = LocalComputeProvider(
        model_manager=ModelManager(
            models_dir=tmp_path / "models",
            cache_dir=tmp_path / "cache",
            profiler=_rtx2080_profiler(),
        )
    )
    container = create_container(
        local_compute=local,
        asset_dir=tmp_path / "luts",
        review_dir=tmp_path / "reviews",
        project_dir=tmp_path / "projects",
        jobs_db=tmp_path / "jobs.sqlite3",
        collaboration_db=tmp_path / "collaboration.sqlite3",
    )
    app = create_app(container, require_admin_token=False)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 41000)) as client:
        initial: dict[str, Any] = client.get("/api/system/acceleration").json()
        assert initial["runtime_config"]["execution_mode"] == "serial"
        assert initial["runtime_config"]["commercial_only"] is True
        assert initial["pool"]["serial_mode"] is True

        updated = client.post(
            "/api/system/acceleration",
            json={"execution_mode": "auto", "commercial_only": False},
        )
        assert updated.status_code == 200
        body = updated.json()
        assert body["runtime_config"]["execution_mode"] == "auto"
        assert body["runtime_config"]["commercial_only"] is False
        assert body["pool"]["serial_mode"] is False
