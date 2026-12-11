"""Tests for Personal Max-Quality Phase 1: T0-T6 tiers, overlay catalog, SdCppRunner, fusion guards, and APIs."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.ai_runtime.hardware import (
    GPUDeviceInfo,
    HardwareProfiler,
    build_tier_profiles,
    is_turing_or_older,
    recommend_cloud_tier,
    recommend_tier,
)
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.personal_catalog import load_personal_catalog
from portrait_craft.ai_runtime.pool import ModelPool
from portrait_craft.ai_runtime.sdcpp_runner import (
    SdCppRunner,
    build_hardware_plan,
    inspect_recipe_readiness,
)
from portrait_craft.api.app import create_app
from portrait_craft.compute.beautygrpo_preview import BeautyGRPOComparison
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.relight_fusion import (
    apply_identity_gated_blend,
    evaluate_generative_identity_gate,
    fuse_illumination_ratio_field,
)
from portrait_craft.runtime import create_container


def _rtx2080_gpu() -> GPUDeviceInfo:
    return GPUDeviceInfo(
        name="NVIDIA GeForce RTX 2080",
        vendor="nvidia",
        vram_total_mb=8192,
        vram_free_mb=7300,
        discrete=True,
        compute_capability="7.5",
        fp16_supported=True,
        bf16_supported=False,
        backend="cuda",
    )


def _rtx4070_gpu() -> GPUDeviceInfo:
    return GPUDeviceInfo(
        name="NVIDIA GeForce RTX 4070",
        vendor="nvidia",
        vram_total_mb=12288,
        vram_free_mb=11200,
        discrete=True,
        compute_capability="8.9",
        fp16_supported=True,
        bf16_supported=True,
        backend="cuda",
    )


def _rtx4090_gpu() -> GPUDeviceInfo:
    return GPUDeviceInfo(
        name="NVIDIA GeForce RTX 4090",
        vendor="nvidia",
        vram_total_mb=24576,
        vram_free_mb=22500,
        discrete=True,
        compute_capability="8.9",
        fp16_supported=True,
        bf16_supported=True,
        backend="cuda",
    )


# ---------------------------------------------------------------------------
# 1. T0-T6 Hardware & Cloud Tiering
# ---------------------------------------------------------------------------


def test_t0_to_t6_local_and_cloud_tier_routing() -> None:
    gpu_2080 = _rtx2080_gpu()
    gpu_4070 = _rtx4070_gpu()
    gpu_4090 = _rtx4090_gpu()
    gpu_4080_16g = GPUDeviceInfo(
        name="NVIDIA GeForce RTX 4080",
        vendor="nvidia",
        vram_total_mb=16384,
        vram_free_mb=15000,
        discrete=True,
        compute_capability="8.9",
        fp16_supported=True,
        bf16_supported=True,
        backend="cuda",
    )

    assert recommend_tier(gpu_2080, 32768) == "pro"
    assert recommend_tier(gpu_4070, 32768) == "pro_max"
    assert recommend_tier(gpu_4080_16g, 32768) == "ultra"
    assert recommend_tier(gpu_4090, 65536) == "ultra"

    assert is_turing_or_older(gpu_2080) is True
    assert is_turing_or_older(gpu_4070) is False

    # Ultra memory sub-class differentiates 16 GB vs 24 GB+
    p16 = build_tier_profiles(gpu_4080_16g)
    p24 = build_tier_profiles(gpu_4090)
    assert p16["ultra"].tier_code == "T4"
    assert p16["ultra"].ultra_memory_class == "16gb"
    assert p24["ultra"].ultra_memory_class == "24gb_plus"
    assert p24["ultra"].vram_budget_mb > p16["ultra"].vram_budget_mb
    assert p16["cloud_studio"].tier_code == "T5" and p16["cloud_studio"].is_cloud is True
    assert p16["cloud_flagship"].tier_code == "T6" and p16["cloud_flagship"].is_cloud is True

    # Apple Silicon 24 GB maps to pro_max
    apple_24g = GPUDeviceInfo(
        name="Apple M4 Pro",
        vendor="apple",
        vram_total_mb=24576,
        vram_free_mb=18000,
        discrete=True,
        fp16_supported=True,
        backend="coreml",
    )
    assert recommend_tier(apple_24g, 24576) == "pro_max"

    # Cloud GPU classification (Google AI Ultra Colab L4 / A100-40G / A100-80G / G4 96G / H100)
    assert recommend_cloud_tier(24576) == ("ultra", "24gb_plus")       # Colab L4 24GB
    assert recommend_cloud_tier(40960) == ("cloud_studio", None)       # Colab A100 40GB
    assert recommend_cloud_tier(49152) == ("cloud_studio", None)       # L40S / A6000 48GB
    assert recommend_cloud_tier(81920) == ("cloud_flagship", None)     # A100 / H100 80GB
    assert recommend_cloud_tier(98304) == ("cloud_flagship", None)     # Colab G4 RTX PRO 6000 96GB


# ---------------------------------------------------------------------------
# 2. Personal Overlay Catalog & 3-Tier License Classification
# ---------------------------------------------------------------------------


def test_personal_catalog_license_separation_and_matrix() -> None:
    catalog = load_personal_catalog()
    assert catalog.version == 1
    assert len(catalog.models) >= 20

    # Verify critical license separation between Qwen-Image-Edit-2511 (Apache-2.0) and Qwen-Image-2.1 (Non-Commercial)
    qwen_2511 = catalog.get("qwen-image-edit-2511-bf16-cloud")
    qwen_21 = catalog.get("qwen-image-2.1-7b-q4")
    seedvr2_7b = catalog.get("seedvr2-7b-fp16-cloud")
    depth_pro2 = catalog.get("depth-pro-2-h-plus-cloud")
    assert qwen_2511 is not None and qwen_2511.license_tier == "commercial_safe" and qwen_2511.commercial_ok is True
    assert seedvr2_7b is not None and seedvr2_7b.license_tier == "commercial_safe" and seedvr2_7b.commercial_ok is True
    assert qwen_21 is not None and qwen_21.license_tier == "personal_non_commercial" and qwen_21.commercial_ok is False
    assert depth_pro2 is not None and depth_pro2.license_tier == "personal_non_commercial" and depth_pro2.commercial_ok is False

    # Local RTX 2080 8GB Turing matrix must never assign cloud_slot or non-Turing models
    local_matrix = catalog.recommend_matrix("pro", gpu=_rtx2080_gpu())
    assert local_matrix["matte"]["model_id"] == "birefnet-v2-fp16-local"
    assert local_matrix["depth"]["model_id"] == "da3-mono-large-fp16"
    assert local_matrix["restore"]["model_id"] == "seedvr2-3b-q4"
    assert local_matrix["face_embed"]["model_id"] == "insightface-antelopev2-glintr100"
    assert all(entry["execution_target"] == "local" for entry in local_matrix.values())

    # Connecting Colab G4 96GB (cloud_flagship) unlocks 5B/33B/4K flagship models
    cloud_matrix = catalog.recommend_matrix("pro", cloud_tier="cloud_flagship", gpu=_rtx2080_gpu())
    assert cloud_matrix["matte"]["model_id"] == "birefnet-v2-4k-cloud"
    assert cloud_matrix["human_parsing"]["model_id"] == "sapiens2-seg-5b-bf16-cloud"
    assert cloud_matrix["depth"]["model_id"] == "depth-pro-2-h-plus-cloud"
    assert cloud_matrix["restore"]["model_id"] == "seedvr2-7b-fp16-cloud"
    assert cloud_matrix["generative_edit"]["model_id"] == "minimax-h3-image-33b-cloud"

    # Commercial-only filter on cloud_flagship keeps strictly Apache-2.0 / MIT cloud powerhouses
    commercial_cloud = catalog.recommend_matrix(
        "pro", cloud_tier="cloud_flagship", gpu=_rtx2080_gpu(), commercial_only=True
    )
    assert commercial_cloud["restore"]["model_id"] == "seedvr2-7b-fp16-cloud"
    assert commercial_cloud["generative_edit"]["model_id"] == "qwen-image-edit-2511-bf16-cloud"
    assert commercial_cloud["relight"]["model_id"] == "moge3-vitg-cloud"
    assert all(entry["license_tier"] == "commercial_safe" for entry in commercial_cloud.values())


# ---------------------------------------------------------------------------
# 3. Unified SdCppRunner (Turing Guard, Manifest Integrity, RGBA, Lease)
# ---------------------------------------------------------------------------


def test_sdcpp_hardware_plans_for_rtx2080_4070_4090() -> None:
    plan_2080 = build_hardware_plan(_rtx2080_gpu(), "pro", est_vram_mb=6400, size=1024)
    assert plan_2080.backend == "cuda0"
    assert plan_2080.turing_guard_active is True
    assert plan_2080.attention_arg == "auto"  # Never forces Ampere-only FA2 on RTX 2080
    assert plan_2080.params_backend == "disk"
    assert plan_2080.vae_tiling is True

    plan_4070 = build_hardware_plan(_rtx4070_gpu(), "pro_max", est_vram_mb=7200, size=1024)
    assert plan_4070.turing_guard_active is False
    assert plan_4070.attention_arg == "auto,diffusion=flash"
    assert plan_4070.params_backend == "cpu"

    plan_4090 = build_hardware_plan(_rtx4090_gpu(), "ultra", est_vram_mb=12000, size=1024)
    assert plan_4090.params_backend == "vram"
    assert plan_4090.max_vram is None


def test_sdcpp_runner_manifest_verification_and_rgba_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = load_personal_catalog()
    qwen_spec = catalog.get("qwen-image-2.1-7b-q4")
    assert qwen_spec is not None and qwen_spec.sdcpp_recipe is not None

    runtime_dir = tmp_path / "sdcpp"
    bin_dir = runtime_dir / "runtime" / "cuda"
    bin_dir.mkdir(parents=True)
    cli_name = "sd-cli.exe" if Path("x").drive else "sd-cli"
    cli_path = bin_dir / cli_name
    cli_bytes = b"fake-sd-cli-binary"
    cli_path.write_bytes(cli_bytes)
    lib_path = bin_dir / "libggml.so"
    lib_bytes = b"fake-ggml-lib"
    lib_path.write_bytes(lib_bytes)

    (bin_dir / "runtime_manifest.json").write_text(
        json.dumps({
            "files": {
                cli_name: hashlib.sha256(cli_bytes).hexdigest(),
                "libggml.so": hashlib.sha256(lib_bytes).hexdigest(),
            }
        }),
        encoding="utf-8",
    )

    weights_dir = tmp_path / "weights"
    for w in qwen_spec.sdcpp_recipe.weights:
        wp = weights_dir / w.relative_path
        wp.parent.mkdir(parents=True, exist_ok=True)
        wp.write_bytes(b"fake-gguf-weight")

    readiness = inspect_recipe_readiness(runtime_dir, weights_dir, qwen_spec)
    assert readiness.ready is True
    assert readiness.missing_weights == []
    assert readiness.supports_rgba_output is True

    runner = SdCppRunner(runtime_dir, weights_dir, gpu=_rtx2080_gpu(), tier="pro")

    # Mock subprocess.run to write an RGBA 1536x1536 output PNG
    captured_cmd: list[str] = []

    def fake_run(cmd, **_kwargs):
        captured_cmd.extend(cmd)
        out_idx = cmd.index("-o") + 1
        out_file = Path(cmd[out_idx])
        w = int(cmd[cmd.index("--width") + 1])
        h = int(cmd[cmd.index("--height") + 1])
        rgba = Image.new("RGBA", (w, h), (180, 140, 120, 200))
        rgba.save(out_file, format="PNG")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"ok", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    source = np.full((64, 48, 3), 128, dtype=np.uint8)
    result = runner.run(qwen_spec, source, size=512, steps=8)
    assert result is not None
    assert result.image.shape == (64, 48, 3)
    assert result.alpha is not None and result.alpha.shape == (64, 48)
    assert int(result.alpha[0, 0]) == 200
    assert "--vae-tiling" in captured_cmd
    assert "--attn-type" in captured_cmd and captured_cmd[captured_cmd.index("--attn-type") + 1] == "auto"

    # Lease wrapper flushes ModelPool sessions cleanly
    pool = ModelPool(vram_budget_mb=5632, max_loaded_models=2)
    guide_fn = runner.make_guide_callable(qwen_spec, pool=pool, size=512)
    guide_out = guide_fn(source)
    assert guide_out is not None and guide_out.shape == (64, 48, 3)

    # Tampering or dropping an unverified library triggers ValueError
    (bin_dir / "rogue.so").write_bytes(b"untrusted")
    with pytest.raises(ValueError, match=r"rogue\.so"):
        SdCppRunner(runtime_dir, weights_dir, gpu=_rtx2080_gpu(), tier="pro")


# ---------------------------------------------------------------------------
# 4. Fusion Guards: Low-Freq Illumination Ratio Field & ArcFace Identity Gate
# ---------------------------------------------------------------------------


def test_illumination_ratio_fusion_preserves_high_frequency_pores() -> None:
    h, w = 128, 128
    yy, xx = np.mgrid[:h, :w]
    # Synthetic skin base with strong high-frequency pore checkerboard micro-texture
    pores = ((xx + yy) % 2).astype(np.float32) * 18.0 - 9.0
    source = np.clip(145.0 + pores[..., None], 0, 255).astype(np.uint8)
    source = np.repeat(source, 3, axis=2)

    # Relit guide has NO pores (completely smooth) + studio left-to-right key light gradient
    key_light = np.linspace(195.0, 95.0, w, dtype=np.float32)[None, :, None]
    guide = np.broadcast_to(key_light, (h, w, 3)).astype(np.uint8).copy()

    fused = fuse_illumination_ratio_field(source, guide, strength=0.9, chroma_strength=0.0)
    assert fused.shape == source.shape

    # Left side must become noticeably brighter than right side (key light transferred)
    assert float(fused[:, :32, 0].mean()) > float(fused[:, -32:, 0].mean()) + 25.0

    # High-frequency pore texture correlation with source must remain very high (> 0.92)
    src_hf = source[..., 0].astype(np.float32) - np.mean(source[..., 0])
    fused_blur = np.asarray(Image.fromarray(fused[..., 0]).resize((16, 16)).resize((w, h)), dtype=np.float32)
    fused_hf = fused[..., 0].astype(np.float32) - fused_blur
    corr = float(np.corrcoef(src_hf.ravel(), fused_hf.ravel())[0, 1])
    assert corr > 0.92


def test_arcface_identity_gate_thresholds_and_blending() -> None:
    class _StubEmbedder:
        def __init__(self, target_sim: float | None) -> None:
            self.target_sim = target_sim
            self.calls = 0

        def embed(self, _img: np.ndarray, _face: AnalyzedFace):
            self.calls += 1
            if self.target_sim is None:
                return None
            if self.calls == 1:
                return np.array([1.0, 0.0], dtype=np.float32)
            s = float(self.target_sim)
            return np.array([s, np.sqrt(max(0.0, 1.0 - s * s))], dtype=np.float32)

    face = AnalyzedFace(
        landmarks=np.zeros((468, 2), dtype=np.float32),
        skin_mask=np.full((32, 32), 255, dtype=np.uint8),
        bounds=(0, 0, 32, 32),
    )
    src = np.full((32, 32, 3), 100, dtype=np.uint8)
    gen = np.full((32, 32, 3), 200, dtype=np.uint8)

    d_pass = evaluate_generative_identity_gate(src, gen, face, _StubEmbedder(0.91))  # type: ignore[arg-type]
    assert d_pass.status == "pass" and d_pass.blend_weight == 1.0
    assert int(apply_identity_gated_blend(src, gen, d_pass)[0, 0, 0]) == 200

    d_mid = evaluate_generative_identity_gate(src, gen, face, _StubEmbedder(0.785))  # type: ignore[arg-type]
    assert d_mid.status == "attenuated" and 0.45 <= d_mid.blend_weight <= 0.55
    mid_val = int(apply_identity_gated_blend(src, gen, d_mid)[0, 0, 0])
    assert 140 <= mid_val <= 160

    d_block = evaluate_generative_identity_gate(src, gen, face, _StubEmbedder(0.60))  # type: ignore[arg-type]
    assert d_block.status == "blocked" and d_block.blend_weight == 0.0
    assert np.array_equal(apply_identity_gated_blend(src, gen, d_block), src)

    d_skip = evaluate_generative_identity_gate(src, gen, face, _StubEmbedder(None))  # type: ignore[arg-type]
    assert d_skip.status == "skipped" and d_skip.blend_weight == 1.0


# ---------------------------------------------------------------------------
# 5. Unified Personal API Endpoints (Catalog, sd-cli Config & Compare)
# ---------------------------------------------------------------------------


def test_personal_catalog_and_sdcpp_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: _rtx2080_gpu(),
    )
    local = LocalComputeProvider(
        model_manager=ModelManager(models_dir=tmp_path / "models", profiler=profiler)
    )
    app = create_app(
        create_container(
            local_compute=local,
            asset_dir=tmp_path / "luts",
            review_dir=tmp_path / "reviews",
            project_dir=tmp_path / "projects",
            jobs_db=tmp_path / "jobs.sqlite3",
            collaboration_db=tmp_path / "collaboration.sqlite3",
        ),
        require_admin_token=False,
    )

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 42000)) as client:
        res = client.get("/api/models/personal/catalog")
        assert res.status_code == 200
        body = res.json()
        assert body["local_tier"] == "pro"
        assert body["local_tier_code"] == "T2"
        assert body["turing_guard_active"] is True
        assert body["license_summary"]["commercial_safe"] >= 5
        assert body["license_summary"]["personal_non_commercial"] >= 5

        # Commercial-only query returns strictly commercial_safe models
        res_comm = client.get("/api/models/personal/catalog?commercial_only=true")
        assert res_comm.status_code == 200
        assert all(m["license_tier"] == "commercial_safe" for m in res_comm.json()["models"])

        # Initially sd-cli needs_runtime
        sd_before = client.get("/api/models/personal/sdcpp").json()
        assert sd_before["state"] == "needs_runtime"
        assert sd_before["hardware_plan"]["turing_guard_active"] is True

        # Configure fake sd-cli runtime + flux3-klein weights
        rt = tmp_path / "sdcpp_rt"
        rt.mkdir()
        (rt / "sd-cli").write_bytes(b"fake-cli")
        catalog = load_personal_catalog()
        klein = catalog.get("flux3-klein-5.6b-q4")
        assert klein is not None and klein.sdcpp_recipe is not None
        wt = tmp_path / "sdcpp_wt"
        for w in klein.sdcpp_recipe.weights:
            p = wt / w.relative_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake-weight")

        put_res = client.put(
            "/api/models/personal/sdcpp",
            json={"runtime_dir": str(rt), "weights_dir": str(wt)},
        )
        assert put_res.status_code == 200
        sd_after = put_res.json()
        assert sd_after["state"] == "ready"
        klein_status = next(r for r in sd_after["recipes"] if r["recipe_id"] == "flux3-klein-5.6b-q4")
        assert klein_status["ready"] is True

        # Compare endpoint works cleanly with adult_confirmed=True
        async def fake_render(_input_path, _preset, _guide):
            before = WorkingImage.from_image(Image.new("RGB", (32, 32), (170, 120, 110)))
            after = WorkingImage.from_image(Image.new("RGB", (32, 32), (175, 124, 115)))
            return BeautyGRPOComparison(before, after, 1, True)

        monkeypatch.setattr(app.state.container.pipeline, "render_personal_beautygrpo", fake_render)
        cmp_res = client.post(
            "/api/models/personal/sdcpp/flux3-klein-5.6b-q4/compare",
            json={
                "input_path": str(tmp_path / "portrait.png"),
                "preset": "natural_portrait",
                "adult_confirmed": True,
            },
        )
        assert cmp_res.status_code == 200
        assert cmp_res.json()["applied"] is True

    # Remote IP must be blocked (403)
    with TestClient(app, base_url="http://127.0.0.1", client=("198.51.100.7", 42000)) as remote:
        assert remote.get("/api/models/personal/catalog").status_code == 403
        assert remote.get("/api/models/personal/sdcpp").status_code == 403


def test_personal_catalog_strict_license_invariant_and_qwen21_vae() -> None:
    catalog = load_personal_catalog()
    for spec in catalog.models:
        if spec.license_tier == "commercial_safe":
            assert spec.commercial_ok is True
        elif spec.license_tier == "conditional_community":
            assert spec.commercial_ok is False
            assert spec.conditional_commercial is True
        else:
            assert spec.commercial_ok is False
            assert spec.conditional_commercial is False

    qwen21 = catalog.get("qwen-image-2.1-7b-q4")
    assert qwen21 is not None and qwen21.sdcpp_recipe is not None
    vae_files = [w.relative_path for w in qwen21.sdcpp_recipe.weights if w.role == "vae"]
    assert vae_files == ["qwen-image-2.1/qwen_image_2.1_vae_bf16.safetensors"]


def test_sdcpp_seedvr2_vid_upscale_command_and_32px_alignment(tmp_path: Path) -> None:
    catalog = load_personal_catalog()
    seedvr2 = catalog.get("seedvr2-3b-q4")
    qwen21 = catalog.get("qwen-image-2.1-7b-q4")
    assert seedvr2 is not None and seedvr2.sdcpp_recipe is not None
    assert qwen21 is not None and qwen21.sdcpp_recipe is not None

    rt = tmp_path / "rt"
    rt.mkdir()
    (rt / "sd-cli").write_bytes(b"fake-cli")
    wt = tmp_path / "wt"
    for spec in (seedvr2, qwen21):
        for w in spec.sdcpp_recipe.weights:
            p = wt / w.relative_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake")

    runner = SdCppRunner(rt, wt, gpu=_rtx2080_gpu(), tier="pro")

    # SeedVR2 must emit `-M vid_upscale -i <input>` and omit sampler / cfg flags
    cmd_seed, _ = runner.build_command(
        seedvr2,
        ref_images=[tmp_path / "in.png"],
        output_path=tmp_path / "out.png",
        size=500,
    )
    assert "-M" in cmd_seed and cmd_seed[cmd_seed.index("-M") + 1] == "vid_upscale"
    assert "-i" in cmd_seed and str(tmp_path / "in.png") in cmd_seed
    assert "-r" not in cmd_seed
    assert "--cfg-scale" not in cmd_seed
    assert "--sampling-method" not in cmd_seed

    # Qwen-Image-2.1 must round non-32-multiple size (500 -> 512)
    cmd_qwen, _ = runner.build_command(
        qwen21,
        ref_images=[tmp_path / "in.png"],
        output_path=tmp_path / "out.png",
        size=500,
    )
    assert cmd_qwen[cmd_qwen.index("--width") + 1] == "512"
    assert cmd_qwen[cmd_qwen.index("--height") + 1] == "512"


def test_sdcpp_compare_dispatches_full_frame_identity_gated_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: _rtx2080_gpu(),
    )
    local = LocalComputeProvider(
        model_manager=ModelManager(models_dir=tmp_path / "models", profiler=profiler)
    )
    app = create_app(
        create_container(
            local_compute=local,
            asset_dir=tmp_path / "luts",
            review_dir=tmp_path / "reviews",
            project_dir=tmp_path / "projects",
            jobs_db=tmp_path / "jobs.sqlite3",
            collaboration_db=tmp_path / "collaboration.sqlite3",
        ),
        require_admin_token=False,
    )

    rt = tmp_path / "rt"
    rt.mkdir()
    (rt / "sd-cli").write_bytes(b"fake-cli")
    seedvr2 = load_personal_catalog().get("seedvr2-3b-q4")
    assert seedvr2 is not None and seedvr2.sdcpp_recipe is not None
    wt = tmp_path / "wt"
    for w in seedvr2.sdcpp_recipe.weights:
        p = wt / w.relative_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fake")

    photo = tmp_path / "photo.png"
    Image.new("RGB", (64, 64), (140, 120, 110)).save(photo)

    def fake_run(cmd, **_kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        Image.new("RGB", (64, 64), (155, 135, 125)).save(out_path)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"ok", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Ensure render_personal_beautygrpo is NOT called for full-frame SeedVR2 restore
    async def fail_if_called(*_args, **_kwargs):
        raise AssertionError("render_personal_beautygrpo must not be used for identity_gated_restore")

    monkeypatch.setattr(app.state.container.pipeline, "render_personal_beautygrpo", fail_if_called)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 42001)) as client:
        assert client.put(
            "/api/models/personal/sdcpp",
            json={"runtime_dir": str(rt), "weights_dir": str(wt)},
        ).status_code == 200
        res = client.post(
            "/api/models/personal/sdcpp/seedvr2-3b-q4/compare",
            json={
                "input_path": str(photo),
                "preset": "natural_portrait",
                "adult_confirmed": True,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["applied"] is True
        assert body["baseline"].startswith("data:image/png;base64,")
        assert body["evaluated"].startswith("data:image/png;base64,")
