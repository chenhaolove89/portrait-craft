"""Tests for Phase 4 unified generative workbench API (multi-ref, RGBA layer writeback, ArcFace gate),
local RTX 2080 personal_doctor, and cloud_worker self-check CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloud_worker.model_registry import (  # noqa: E402
    CloudGpuInfo,
    SlotInferenceOutput,
    classify_cloud_tier,
)
from cloud_worker.self_check import run_local_self_check  # noqa: E402
from cloud_worker.server import create_worker_app  # noqa: E402

from portrait_craft.ai_runtime.hardware import GPUDeviceInfo, HardwareProfiler  # noqa: E402
from portrait_craft.ai_runtime.manager import ModelManager  # noqa: E402
from portrait_craft.ai_runtime.personal_catalog import load_personal_catalog  # noqa: E402
from portrait_craft.ai_runtime.personal_doctor import (  # noqa: E402
    find_arcface_onnx_path,
    format_doctor_report,
    run_personal_doctor,
)
from portrait_craft.api.app import create_app  # noqa: E402
from portrait_craft.compute.cloud_provider import CloudComputeProvider  # noqa: E402
from portrait_craft.compute.local_provider import LocalComputeProvider  # noqa: E402
from portrait_craft.retouch.face import AnalyzedFace  # noqa: E402
from portrait_craft.runtime import create_container  # noqa: E402


def _rtx2080_gpu() -> GPUDeviceInfo:
    return GPUDeviceInfo(
        name="NVIDIA GeForce RTX 2080",
        vendor="nvidia",
        vram_total_mb=8192,
        vram_free_mb=7200,
        discrete=True,
        compute_capability="7.5",
        fp16_supported=True,
        bf16_supported=False,
        backend="cuda",
    )


def _make_cloud_gpu(name: str, vram_mb: int) -> CloudGpuInfo:
    tier, code, resident = classify_cloud_tier(vram_mb)
    return CloudGpuInfo(
        name=name,
        vram_total_mb=vram_mb,
        vram_free_mb=int(vram_mb * 0.9),
        cloud_tier=tier,
        tier_code=code,
        resident_mode=resident,
    )


class _StubFaceAnalyzer:
    name = "stub-face-analyzer"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        h, w = image.shape[:2]
        return [
            AnalyzedFace(
                landmarks=np.zeros((468, 2), dtype=np.float32),
                skin_mask=np.full((h, w), 255, dtype=np.uint8),
                bounds=(4, 4, w - 4, h - 4),
            )
        ]


class _StubArcFaceEmbedder:
    def __init__(self, target_sim: float) -> None:
        self.target_sim = target_sim
        self._calls = 0

    def embed(self, _img: np.ndarray, _face: AnalyzedFace) -> np.ndarray:
        self._calls += 1
        if self._calls % 2 == 1:
            return np.array([1.0, 0.0], dtype=np.float32)
        s = float(self.target_sim)
        return np.array([s, np.sqrt(max(0.0, 1.0 - s * s))], dtype=np.float32)


def _build_test_app(
    tmp_path: Path,
    *,
    cloud: CloudComputeProvider | None = None,
    face_analyzer: object | None = None,
):
    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: _rtx2080_gpu(),
    )
    local = LocalComputeProvider(
        model_manager=ModelManager(models_dir=tmp_path / "models", profiler=profiler),
        face_analyzer=face_analyzer,  # type: ignore[arg-type]
    )
    return create_app(
        create_container(
            local_compute=local,
            cloud_compute=cloud,
            asset_dir=tmp_path / "luts",
            review_dir=tmp_path / "reviews",
            project_dir=tmp_path / "projects",
            jobs_db=tmp_path / "jobs.sqlite3",
            collaboration_db=tmp_path / "collaboration.sqlite3",
        ),
        require_admin_token=False,
    )


def test_personal_gate_finds_model_center_arcface_path(tmp_path: Path) -> None:
    manager = ModelManager(models_dir=tmp_path / "models")
    manager.set_runtime_config(commercial_only=False)
    spec = manager.catalog.get("insightface-antelopev2-glintr100")
    assert spec is not None
    installed_path = manager.resolve_model_path(spec)
    installed_path.parent.mkdir(exist_ok=True)
    installed_path.touch()
    assert find_arcface_onnx_path(manager.models_dir) == installed_path


def test_generative_run_cloud_multi_ref_and_arcface_identity_gate(tmp_path: Path) -> None:
    """POST /api/models/personal/generative/run forwards multi-refs to Cloud GPU & enforces ArcFace gate."""
    captured_refs: list[int] = []

    def fake_edit(_spec, image, _mask, refs, _params):
        captured_refs.append(len(refs))
        arr = np.full((image.height, image.width, 3), 210, dtype=np.uint8)
        return SlotInferenceOutput(image=Image.fromarray(arr, mode="RGB"), output_kind="rgb")

    worker = create_worker_app(
        auth_token="phase4-token",
        gpu_info=_make_cloud_gpu("NVIDIA RTX PRO 6000 Blackwell", 98304),
        custom_runners={"generative_edit": fake_edit},
    )
    mock_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-phase4.trycloudflare.com",
    )
    cloud = CloudComputeProvider(base_url="", token="", client=mock_client)
    app = _build_test_app(tmp_path, cloud=cloud, face_analyzer=_StubFaceAnalyzer())

    src_path = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64), (100, 100, 100)).save(src_path)
    ref_paths = []
    for i in range(3):
        rp = tmp_path / f"ref_{i}.png"
        Image.new("RGB", (32, 32), (80 + i * 30, 90, 100)).save(rp)
        ref_paths.append(str(rp))

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 44001)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-phase4.trycloudflare.com", "token": "phase4-token"},
        ).status_code == 200

        # Case 1: ArcFace pass (similarity 0.92 >= 0.85)
        app.state.personal_arcface_embedder = _StubArcFaceEmbedder(0.92)
        res_pass = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(src_path),
                "backend": "auto",
                "slot": "generative_edit",
                "model_id": "minimax-h3-image-33b-cloud",
                "prompt": "studio fashion outfit swap",
                "ref_paths": ref_paths,
                "enforce_identity_gate": True,
            },
        )
        assert res_pass.status_code == 200
        body_pass = res_pass.json()
        assert body_pass["applied"] is True
        assert body_pass["backend_used"] == "cloud"
        assert body_pass["model_id"] == "minimax-h3-image-33b-cloud"
        assert body_pass["ref_count"] == 3
        assert captured_refs == [3]
        assert body_pass["identity_gate"]["status"] == "pass"
        assert body_pass["identity_gate"]["blend_weight"] == 1.0

        # Case 2: ArcFace blocked (similarity 0.58 < 0.72 -> face drift intercepted!)
        app.state.personal_arcface_embedder = _StubArcFaceEmbedder(0.58)
        res_block = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(src_path),
                "backend": "cloud",
                "slot": "generative_edit",
                "ref_paths": ref_paths[:1],
                "enforce_identity_gate": True,
                "save_rgba_layer": True,
            },
        )
        assert res_block.status_code == 200
        body_block = res_block.json()
        assert body_block["identity_gate"]["status"] == "blocked"
        assert body_block["identity_gate"]["blend_weight"] == 0.0
        assert not body_block["applied"]
        assert body_block["result_id"] is None and body_block["saved_layer_path"] is None
        assert not list(tmp_path.glob("*-layer.png"))

        incompatible = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(src_path), "backend": "cloud", "fusion_mode": "rgba_layer",
                "strength": 0, "enforce_identity_gate": True, "save_rgba_layer": True,
            },
        )
        assert incompatible.status_code == 422
        assert "透明通道" in incompatible.json()["detail"]
        assert not list(tmp_path.glob("*-layer.png"))


def test_generative_run_local_qwen21_rgba_layer_writeback_and_save_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local sd-cli Qwen-Image-2.1 preserves native RGBA alpha and atomically writes PNG layer to disk."""
    app = _build_test_app(tmp_path)

    rt = tmp_path / "sdcpp_rt"
    rt.mkdir()
    (rt / "sd-cli").write_bytes(b"fake-sd-cli")
    qwen21 = load_personal_catalog().get("qwen-image-2.1-7b-q4")
    assert qwen21 is not None and qwen21.sdcpp_recipe is not None
    wt = tmp_path / "sdcpp_wt"
    for w in qwen21.sdcpp_recipe.weights:
        wp = wt / w.relative_path
        wp.parent.mkdir(parents=True, exist_ok=True)
        wp.write_bytes(b"fake-gguf")

    out_dir = tmp_path / "layers"
    out_dir.mkdir()
    photo = tmp_path / "subject.png"
    Image.new("RGB", (64, 48), (150, 130, 120)).save(photo)

    class FakePopen:
        def __init__(self, cmd, stdout=None, **_kwargs):
            out_path = Path(cmd[cmd.index("-o") + 1])
            w = int(cmd[cmd.index("--width") + 1])
            h = int(cmd[cmd.index("--height") + 1])
            rgba = Image.new("RGBA", (w, h), (190, 160, 140, 165))
            rgba.save(out_path, format="PNG")
            if stdout is not None:
                stdout.write(b"ok")
            self.returncode = 0

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", FakePopen)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 44002)) as client:
        assert client.put(
            "/api/models/personal/sdcpp",
            json={"runtime_dir": str(rt), "weights_dir": str(wt)},
        ).status_code == 200

        res = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo),
                "backend": "sdcpp",
                "slot": "generative_edit",
                "model_id": "qwen-image-2.1-7b-q4",
                "prompt": "extract portrait with clean RGBA alpha",
                "size": 512,
                "save_rgba_layer": True,
                "output_dir": str(out_dir),
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["applied"] is True
        assert body["backend_used"] == "sdcpp"
        assert body["has_alpha"] is True
        assert body["fusion_mode"] == "rgba_layer"
        assert body["saved_layer_path"] is not None

        saved_file = Path(body["saved_layer_path"])
        assert saved_file.is_file()
        with Image.open(saved_file) as img_saved:
            assert img_saved.mode == "RGBA"
            assert img_saved.size == (64, 48)
            assert int(np.asarray(img_saved)[0, 0, 3]) == 165

        # Direct POST /generative/save-layer writeback also preserves RGBA alpha
        save_res = client.post(
            "/api/models/personal/generative/save-layer",
            json={
                "source_path": str(photo),
                "image_data_url": body["evaluated"],
                "output_dir": str(out_dir),
                "suffix": "qwen21-rgba",
            },
        )
        assert save_res.status_code == 200
        save_body = save_res.json()
        assert save_body["saved"] is True
        assert save_body["has_alpha"] is True
        assert Path(save_body["path"]).is_file()

        zero = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo), "backend": "sdcpp", "slot": "generative_edit",
                "model_id": "qwen-image-2.1-7b-q4", "size": 512, "strength": 0,
                "save_rgba_layer": True, "output_dir": str(out_dir),
            },
        )
        assert zero.status_code == 200
        with Image.open(zero.json()["saved_layer_path"]) as transparent:
            assert transparent.getchannel("A").getextrema() == (0, 0)

        mask = Image.new("L", (64, 48), 0)
        mask.paste(128, (20, 0, 40, 48))
        mask.paste(255, (40, 0, 64, 48))
        buf = BytesIO()
        mask.save(buf, format="PNG")
        masked = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo), "backend": "sdcpp", "slot": "generative_edit",
                "model_id": "qwen-image-2.1-7b-q4", "size": 512, "strength": 1,
                "fusion_mode": "none", "save_rgba_layer": True, "output_dir": str(out_dir),
                "mask_data_url": "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii"),
            },
        )
        assert masked.status_code == 200
        with Image.open(masked.json()["saved_layer_path"]) as layer, Image.open(photo) as original:
            visible = Image.alpha_composite(original.convert("RGBA"), layer)
            assert visible.getpixel((10, 10)) == (150, 130, 120, 255)
            assert visible.getpixel((30, 10))[0] == 163
            assert visible.getpixel((50, 10))[0] == 176


def test_personal_doctor_reports_rtx2080_turing_guard_weights_and_arcface(tmp_path: Path) -> None:
    """Personal doctor inspects RTX 2080 Turing guard, sd-cli weights, ArcFace ONNX, and /doctor API."""
    models_dir = tmp_path / "models"
    arcface_path = models_dir / "antelopev2" / "glintr100.onnx"
    arcface_path.parent.mkdir(parents=True, exist_ok=True)
    arcface_path.write_bytes(b"fake-arcface-onnx")

    rt = tmp_path / "sdcpp_rt"
    rt.mkdir()
    (rt / "sd-cli").write_bytes(b"fake-cli")
    wt = tmp_path / "sdcpp_wt"
    seedvr2 = load_personal_catalog().get("seedvr2-3b-q4")
    assert seedvr2 is not None and seedvr2.sdcpp_recipe is not None
    for w in seedvr2.sdcpp_recipe.weights:
        wp = wt / w.relative_path
        wp.parent.mkdir(parents=True, exist_ok=True)
        wp.write_bytes(b"fake-seedvr2")

    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: _rtx2080_gpu(),
    )
    report = run_personal_doctor(
        models_dir=models_dir,
        runtime_dir=rt,
        weights_dir=wt,
        profiler=profiler,
    )
    assert report.local_tier == "pro"
    assert report.local_tier_code == "T2"
    assert report.turing_guard_active is True
    assert report.hardware_plan.attention_arg == "auto"
    assert report.sdcpp_runtime_ready is True
    assert report.arcface.ready is True
    assert report.arcface.model_path == str(arcface_path.resolve())

    seed_rec = next(r for r in report.recipes if r.recipe_id == "seedvr2-3b-q4")
    assert seed_rec.ready is True and seed_rec.missing_count == 0
    qwen_rec = next(r for r in report.recipes if r.recipe_id == "qwen-image-2.1-7b-q4")
    assert qwen_rec.ready is False and qwen_rec.missing_count > 0

    rendered = format_doctor_report(report)
    assert "RTX 2080" in rendered
    assert "Turing 护栏" in rendered
    assert "[OK] seedvr2-3b-q4" in rendered

    # Also test GET /api/models/personal/doctor endpoint
    app = _build_test_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 44003)) as client:
        res = client.get("/api/models/personal/doctor")
        assert res.status_code == 200
        body = res.json()
        assert body["turing_guard_active"] is True
        assert body["arcface"]["ready"] is True
        assert len(body["recipes"]) >= 4


async def test_cloud_worker_self_check_local_loopback_passes_for_colab_g4() -> None:
    """cloud_worker.self_check runs GPU tiering, auth enforcement, matte, and multi-ref smoke tests."""
    gpu_g4 = _make_cloud_gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition", 98304)
    report = await run_local_self_check(gpu_info=gpu_g4, commercial_only=False)
    assert report["ok"] is True
    assert report["gpu"]["tier_code"] == "T6"
    assert report["gpu"]["resident_mode"] is True
    assert report["checks"]["health"] is True
    assert report["checks"]["auth_enforced"] is True
    assert report["checks"]["capabilities"] is True
    assert report["checks"]["matte_roundtrip"] is True
    assert report["checks"]["multi_ref_roundtrip"] is True
    assert report["unlocked_slot_count"] >= 8

    # Commercial-only mode strictly reports only commercial_safe models
    comm_report = await run_local_self_check(gpu_info=gpu_g4, commercial_only=True)
    assert comm_report["ok"] is True
    assert all(m["license_tier"] == "commercial_safe" for m in comm_report["unlocked_models"])
    # Ensure JSON-serializable for --json CLI output
    assert json.loads(json.dumps(comm_report))["ok"] is True
