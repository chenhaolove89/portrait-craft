"""Comprehensive tests for Personal Max-Quality v2 optimizations (Waves 1-3).

Covers:
  - P0-1: Unified cloud_compute_config.json single source, legacy cloud-personal.json migration,
    cooldown sync across both cloud APIs, and POST /api/models/personal/cloud/unload.
  - P0-2: cloud_worker asyncio GPU lock serialization, live /v1/unload, dual multipart + JSON
    slot protocol, dynamic Diffusers multi-ref signature routing, and CloudSlotBridge
    human_parsing (Sapiens2 28-class) wired into HeavyAIVisionSuite with AssetMapCache.
  - P1-1: Native 32px-aligned equal-area aspect buckets for sd-cli (2:3, 3:4, 16:9, square)
    and Popen cancel_event termination + /api/models/personal/generative/cancel.
  - P1-2: 3-Band CIE-LAB multiband_skin pore lock, byte-exact localized mask compositing,
    and unique non-overwriting filenames across generative/run and save-layer.
  - P2-2: Layered PSD export via photocraft-cli and graceful PNG fallback when CLI is absent.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cloud_worker.model_registry import (  # noqa: E402
    CloudGpuInfo,
    CloudSlotManager,
    CloudSlotSpec,
    SlotInferenceOutput,
)
from cloud_worker.server import create_worker_app  # noqa: E402

from portrait_craft.ai_runtime.cloud_slot_bridge import CloudSlotBridge  # noqa: E402
from portrait_craft.ai_runtime.hardware import GPUDeviceInfo, HardwareProfiler  # noqa: E402
from portrait_craft.ai_runtime.manager import ModelManager  # noqa: E402
from portrait_craft.ai_runtime.personal_catalog import load_personal_catalog  # noqa: E402
from portrait_craft.ai_runtime.sdcpp_runner import (  # noqa: E402
    SdCppRunner,
    compute_aspect_aligned_dimensions,
)
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite  # noqa: E402
from portrait_craft.api.app import create_app  # noqa: E402
from portrait_craft.compute.cloud_provider import CloudComputeProvider  # noqa: E402
from portrait_craft.compute.local_provider import LocalComputeProvider  # noqa: E402
from portrait_craft.retouch.relight_fusion import (  # noqa: E402
    apply_localized_mask_composite,
    fuse_multiband_skin_generative,
)
from portrait_craft.runtime import create_container  # noqa: E402


def _g4_gpu() -> CloudGpuInfo:
    return CloudGpuInfo(
        name="NVIDIA RTX PRO 6000 Blackwell",
        vram_total_mb=98304,
        vram_free_mb=90112,
        cloud_tier="cloud_flagship",
        tier_code="T6",
        resident_mode=True,
    )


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


def _make_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_test_deps(tmp_path: Path, *, cloud_client: httpx.AsyncClient | None = None) -> Any:
    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: _rtx2080_gpu(),
    )
    local = LocalComputeProvider(
        model_manager=ModelManager(models_dir=tmp_path / "models", profiler=profiler),
    )
    deps = create_container(
        local_compute=local,
        asset_dir=tmp_path / "luts",
        review_dir=tmp_path / "reviews",
        project_dir=tmp_path / "projects",
        jobs_db=tmp_path / "jobs.sqlite3",
        collaboration_db=tmp_path / "collaboration.sqlite3",
    )
    if cloud_client is not None:
        deps.cloud_compute._injected_client = cloud_client
    return deps


def _build_test_app(tmp_path: Path, *, cloud_client: httpx.AsyncClient | None = None) -> Any:
    deps = _build_test_deps(tmp_path, cloud_client=cloud_client)
    return create_app(deps, require_admin_token=False)


# ---------------------------------------------------------------------------
# P0-1: Unified Cloud Config Source + Migration + Cooldown Sync + Unload API
# ---------------------------------------------------------------------------


def test_legacy_cloud_personal_json_migrates_once_into_unified_config(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    legacy_path = models_dir / "cloud-personal.json"
    legacy_path.write_text(
        json.dumps({"base_url": "https://legacy-colab.trycloudflare.com", "token": "legacy-tok"}),
        encoding="utf-8",
    )

    deps = _build_test_deps(tmp_path)
    app = create_app(deps, require_admin_token=False)

    # Legacy file is migrated into unified cloud_compute_config.json and removed
    assert not legacy_path.exists()
    unified_path = models_dir / "cloud_compute_config.json"
    assert unified_path.is_file()
    saved = json.loads(unified_path.read_text(encoding="utf-8"))
    assert saved["base_url"] == "https://legacy-colab.trycloudflare.com"
    assert saved["enabled"] is True

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45001)) as client:
        sys_cfg = client.get("/api/system/cloud-compute").json()
        assert sys_cfg["configured"] is True
        assert sys_cfg["base_url"] == "https://legacy-colab.trycloudflare.com"
        assert sys_cfg["has_token"] is True

        personal_cfg = client.get("/api/models/personal/cloud?probe=false").json()
        assert personal_cfg["configured"] is True
        assert personal_cfg["base_url"] == "https://legacy-colab.trycloudflare.com"

        # Updating via /api/models/personal/cloud must never recreate cloud-personal.json
        client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://new-colab.trycloudflare.com", "token": "new-tok"},
        )
        assert not legacy_path.exists()
        assert client.get("/api/system/cloud-compute").json()["base_url"] == "https://new-colab.trycloudflare.com"

        # Updating via /api/system/cloud-compute resets cloud_bridge cooldown
        bridge = deps.local_compute.vision_suite.cloud_bridge
        assert bridge is not None
        bridge._last_failure_at = time.monotonic()
        assert bridge._in_cooldown() is True
        upd = client.put(
            "/api/system/cloud-compute",
            json={
                "enabled": True,
                "provider_kind": "custom",
                "base_url": "https://synced.trycloudflare.com",
            },
        )
        assert upd.status_code == 200
        assert bridge._in_cooldown() is False


def test_personal_cloud_unload_endpoint_evicts_worker_models(tmp_path: Path) -> None:
    def _dummy_matte(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        alpha = np.full((image.height, image.width), 65535, dtype=np.uint16)
        return SlotInferenceOutput(image=Image.fromarray(alpha), output_kind="mask16")

    worker = create_worker_app(
        auth_token="tok-unload",
        gpu_info=_g4_gpu(),
        custom_runners={"matte": _dummy_matte},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-unload.trycloudflare.com",
    )
    app = _build_test_app(tmp_path, cloud_client=async_client)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45002)) as client:
        # Connect cloud worker
        conn = client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-unload.trycloudflare.com", "token": "tok-unload"},
        )
        assert conn.status_code == 200
        assert conn.json()["status"] == "ready"

        # Load a model in worker via slot call
        photo = tmp_path / "p.png"
        Image.new("RGB", (32, 32), (120, 110, 100)).save(photo)
        prev = client.post(
            "/api/models/personal/cloud/slots/matte/preview",
            json={"input_path": str(photo)},
        )
        assert prev.status_code == 200
        assert len(worker.state.slot_manager.loaded_model_ids()) == 1

        # Unload via personal cloud unload endpoint
        unload_res = client.post("/api/models/personal/cloud/unload", json={})
        assert unload_res.status_code == 200
        body = unload_res.json()
        assert body["ok"] is True
        assert body["unloaded"] == ["birefnet-v2-4k-cloud"]
        assert body["vram_free_mb"] == 90112
        assert len(worker.state.slot_manager.loaded_model_ids()) == 0


# ---------------------------------------------------------------------------
# P0-2: Worker GPU Lock, Dual Multipart+JSON Protocol, Diffusers Signatures & Human Parsing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cloud_worker_serializes_concurrent_gpu_calls_and_supports_json_protocol() -> None:
    active = 0
    max_active = 0
    lock = threading.Lock()

    def _slow_matte(
        spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        alpha = np.full((image.height, image.width), 65535, dtype=np.uint16)
        return SlotInferenceOutput(
            image=Image.fromarray(alpha),
            output_kind="mask16",
            metadata={"model": spec.model_id},
        )

    worker = create_worker_app(
        auth_token="tok-dual",
        commercial_only=True,
        gpu_info=_g4_gpu(),
        custom_runners={"matte": _slow_matte},
    )
    img = Image.new("RGB", (24, 24), (100, 110, 120))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    png_b64 = base64.b64encode(png_bytes).decode("ascii")
    headers = {"Authorization": "Bearer tok-dual"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="http://127.0.0.1:8765",
    ) as client:
        # Fire 2 concurrent slot calls (one multipart, one JSON) + 1 health check concurrently
        r_multi, r_json, r_health = await asyncio.gather(
            client.post(
                "/v1/slots/matte",
                headers=headers,
                files={"image": ("in.png", png_bytes, "image/png")},
            ),
            client.post(
                "/v1/slots/matte",
                headers=headers,
                json={"image_b64": png_b64, "params": {"input_size": 1024}},
            ),
            client.get("/v1/health", headers=headers),
        )
        assert r_multi.status_code == 200
        assert r_multi.headers["content-type"].startswith("image/png")
        assert r_json.status_code == 200
        jbody = r_json.json()
        assert jbody["commercial_ok"] is True
        assert jbody["license_tier"] == "commercial_safe"
        assert jbody["image_b64"]
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ready"
        assert max_active == 1


def test_diffusers_dynamic_signature_routing() -> None:
    src = Image.new("RGB", (16, 16), (10, 20, 30))
    refs = [Image.new("RGB", (16, 16), (40, 50, 60))]
    mask = Image.new("L", (16, 16), 255)

    class PipeWithReferenceImages:
        def __call__(self, prompt, image, reference_images=None, mask_image=None, **_kw):
            return None

    class PipeWithImageListOnly:
        def __call__(self, prompt, image, num_inference_steps=20, guidance_scale=3.5, generator=None):
            return None

    kw1 = CloudSlotManager._build_diffusers_call_kwargs(
        PipeWithReferenceImages(),
        src,
        refs,
        mask=mask,
        prompt="p",
        steps=10,
        guidance=3.0,
        generator=None,
    )
    assert isinstance(kw1["image"], Image.Image)
    assert "reference_images" in kw1 and len(kw1["reference_images"]) == 1
    assert "mask_image" in kw1

    kw2 = CloudSlotManager._build_diffusers_call_kwargs(
        PipeWithImageListOnly(),
        src,
        refs,
        mask=mask,
        prompt="p",
        steps=10,
        guidance=3.0,
        generator=None,
    )
    assert isinstance(kw2["image"], list) and len(kw2["image"]) == 2
    assert "reference_images" not in kw2
    assert "mask_image" not in kw2


def test_vision_suite_human_parsing_cloud_offload_and_cache(tmp_path: Path) -> None:
    call_count = 0

    def _sapiens_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        nonlocal call_count
        call_count += 1
        # Construct 28-class Sapiens label map:
        # top-left: face_neck (2), top-right: hair (3), bottom-left: clothing (22), bottom-right: left hand (5)
        h, w = image.height, image.width
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[: h // 2, : w // 2] = 2
        labels[: h // 2, w // 2 :] = 3
        labels[h // 2 :, : w // 2] = 22
        labels[h // 2 :, w // 2 :] = 5
        return SlotInferenceOutput(
            image=Image.fromarray(labels, mode="L"),
            output_kind="mask16",
            metadata={"schema": "sapiens_28", "num_classes": 28},
        )

    worker = create_worker_app(
        auth_token="tok-hp",
        commercial_only=False,
        gpu_info=_g4_gpu(),
        custom_runners={"human_parsing": _sapiens_runner},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-hp.trycloudflare.com",
    )
    cloud = CloudComputeProvider(
        base_url="https://colab-hp.trycloudflare.com",
        token="tok-hp",
        client=async_client,
    )
    bridge = CloudSlotBridge(cloud)
    mgr = ModelManager(models_dir=tmp_path / "models")
    mgr.config.commercial_only = False
    suite = HeavyAIVisionSuite(mgr, cloud_bridge=bridge)

    img = np.full((64, 64, 3), 140, dtype=np.uint8)
    maps = suite.predict_human_parsing(img)
    assert maps is not None
    assert maps.model_id == "cloud:sapiens2-seg-5b-bf16-cloud"
    assert float(maps.face_neck_skin[10, 10]) == 1.0
    assert float(maps.hair[10, 50]) == 1.0
    assert float(maps.clothing[50, 10]) == 1.0
    assert float(maps.hands_skin[50, 50]) == 1.0
    assert float(maps.body_skin[50, 50]) == 1.0
    assert float(maps.person.mean()) == 1.0
    assert call_count == 1

    # Second call hits AssetMapCache with zero extra cloud round-trips
    maps_cached = suite.predict_human_parsing(img)
    assert maps_cached is not None
    assert maps_cached.model_id == "cloud:sapiens2-seg-5b-bf16-cloud"
    assert call_count == 1

    # Under commercial_only=True, conditional_community Sapiens2 is NOT dispatched
    mgr.config.commercial_only = True
    assert bridge.resolve_slot_model("human_parsing", commercial_only=True) is None


# ---------------------------------------------------------------------------
# P1-1: sd-cli Aspect Buckets & Cancellation
# ---------------------------------------------------------------------------


def test_aspect_aligned_dimensions_buckets() -> None:
    # 2:3 portrait @ 1024 -> 832x1248 (exact 32px multiple, ~1024^2 area)
    assert compute_aspect_aligned_dimensions(2000, 3000, 1024, aspect_mode="preserve") == (832, 1248)
    # 3:4 portrait @ 512 -> 448x576
    assert compute_aspect_aligned_dimensions(48, 64, 512, aspect_mode="preserve") == (448, 576)
    # 16:9 landscape @ 1024 -> 1376x768
    assert compute_aspect_aligned_dimensions(1920, 1080, 1024, aspect_mode="preserve") == (1376, 768)
    # 1:1 square @ 1024 -> 1024x1024
    assert compute_aspect_aligned_dimensions(1000, 1000, 1024, aspect_mode="preserve") == (1024, 1024)
    # Square mode always returns equal sides
    assert compute_aspect_aligned_dimensions(2000, 3000, 768, aspect_mode="square") == (768, 768)


def test_sdcpp_runner_aspect_mode_and_cancel_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    (rt / "sd-cli").write_bytes(b"fake")
    qwen_spec = load_personal_catalog().get("qwen-image-2.1-7b-q4")
    assert qwen_spec is not None and qwen_spec.sdcpp_recipe is not None
    wt = tmp_path / "wt"
    for w in qwen_spec.sdcpp_recipe.weights:
        p = wt / w.relative_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fake")

    runner = SdCppRunner(rt, wt, gpu=_rtx2080_gpu(), tier="pro")

    # 1) Non-square 2:3 portrait uses 832x1248 without square padding
    seen_dims: list[tuple[int, int]] = []

    def fake_run(cmd, **_kw):
        out_path = Path(cmd[cmd.index("-o") + 1])
        w = int(cmd[cmd.index("--width") + 1])
        h = int(cmd[cmd.index("--height") + 1])
        seen_dims.append((w, h))
        Image.new("RGBA", (w, h), (160, 140, 130, 220)).save(out_path)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"ok", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    portrait = np.full((120, 80, 3), 130, dtype=np.uint8)  # 2:3 portrait
    res = runner.run(qwen_spec, portrait, size=1024, steps=4)
    assert res is not None
    assert seen_dims == [(832, 1248)]
    assert res.width_used == 832 and res.height_used == 1248
    assert res.image.shape == (120, 80, 3)

    # 2) Cancellation terminates in-flight Popen subprocess cleanly and returns None
    terminated = False

    class HangingPopen:
        def __init__(self, _cmd, **_kw):
            self.returncode: int | None = None

        def poll(self):
            return self.returncode

        def terminate(self):
            nonlocal terminated
            terminated = True
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", HangingPopen)
    cancel_ev = threading.Event()
    threading.Timer(0.05, cancel_ev.set).start()
    cancelled_res = runner.run(qwen_spec, portrait, size=512, cancel_event=cancel_ev)
    assert cancelled_res is None
    assert terminated is True


# ---------------------------------------------------------------------------
# P1-2: 3-Band multiband_skin Pore Lock, Local Mask Composite & Unique Naming
# ---------------------------------------------------------------------------


def test_multiband_skin_preserves_high_freq_pores_and_mask_locks_black_pixels() -> None:
    rng = np.random.default_rng(7)
    h, w = 128, 128
    # Synthetic skin with strong high-frequency pore micro-texture + a dark mid-freq blemish patch
    base_tone = np.full((h, w, 3), [196, 152, 132], dtype=np.float32)
    pores = rng.normal(0.0, 6.5, size=(h, w, 1)).astype(np.float32)
    src = np.clip(base_tone + pores, 0, 255).astype(np.uint8)
    # Over-smoothed waxy AI output with zero high-frequency pores + global warm color drift
    ai_waxy = np.full((h, w, 3), [215, 165, 130], dtype=np.uint8)

    fused = fuse_multiband_skin_generative(src, ai_waxy, strength=0.85, preserve_texture=0.92)
    src_gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fused_gray = cv2.cvtColor(fused, cv2.COLOR_RGB2GRAY).astype(np.float32)
    src_hf = src_gray - cv2.GaussianBlur(src_gray, (0, 0), 1.4)
    fused_hf = fused_gray - cv2.GaussianBlur(fused_gray, (0, 0), 1.4)
    corr = float(np.corrcoef(src_hf.ravel(), fused_hf.ravel())[0, 1])
    assert corr > 0.90

    # Localized mask composite keeps every black (0) pixel 100% byte-exact
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[32:96, 32:96] = 255
    composited = apply_localized_mask_composite(src, np.full_like(src, 250), mask)
    assert np.array_equal(composited[mask == 0], src[mask == 0])
    assert float(composited[64, 64].mean()) > float(src[64, 64].mean()) + 20.0


def test_generative_run_multiband_mask_unique_naming_and_psd_export(tmp_path: Path) -> None:
    received_mask_sizes: list[tuple[int, int] | None] = []

    def _retouch_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        received_mask_sizes.append(mask.size if mask is not None else None)
        # Return strongly brightened output so mask isolation is easy to verify
        return SlotInferenceOutput(
            image=Image.new("RGB", image.size, (235, 220, 210)),
            output_kind="rgb",
        )

    worker = create_worker_app(
        auth_token="tok-v2",
        gpu_info=_g4_gpu(),
        custom_runners={"generative_retouch": _retouch_runner},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-v2.trycloudflare.com",
    )
    app = _build_test_app(tmp_path, cloud_client=async_client)

    out_dir = tmp_path / "exports"
    out_dir.mkdir()
    photo = tmp_path / "portrait.png"
    src_arr = np.full((64, 64, 3), [120, 100, 90], dtype=np.uint8)
    Image.fromarray(src_arr, mode="RGB").save(photo)

    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[16:48, 16:48] = 255
    mask_url = _make_data_url(Image.fromarray(mask_arr, mode="L"))

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45003)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-v2.trycloudflare.com", "token": "tok-v2"},
        ).status_code == 200

        # 1) generative_retouch defaults to multiband_skin + forwards mask + keeps unmasked corner byte-exact
        run1 = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo),
                "backend": "cloud",
                "slot": "generative_retouch",
                "mask_data_url": mask_url,
                "seed": 77,
                "enforce_identity_gate": False,
                "save_rgba_layer": True,
                "output_dir": str(out_dir),
            },
        )
        assert run1.status_code == 200
        b1 = run1.json()
        assert b1["applied"] is True
        assert b1["fusion_mode"] == "multiband_skin"
        assert received_mask_sizes == [(64, 64)]
        path1 = Path(b1["saved_layer_path"])
        assert path1.is_file()
        assert "-s77-layer.png" in path1.name

        # Corner pixel (0, 0) is outside mask -> byte-exact original [120, 100, 90]
        with Image.open(path1) as saved1:
            assert tuple(int(v) for v in np.asarray(saved1)[0, 0, :3]) == (120, 100, 90)

        # 2) Second run with same seed allocates unique non-overwriting file (-2)
        run2 = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo),
                "backend": "cloud",
                "slot": "generative_retouch",
                "seed": 77,
                "enforce_identity_gate": False,
                "save_rgba_layer": True,
                "output_dir": str(out_dir),
            },
        )
        assert run2.status_code == 200
        path2 = Path(run2.json()["saved_layer_path"])
        assert path2.is_file() and path2 != path1
        assert path2.name.endswith("-s77-layer-2.png")

        # 3) Cancel endpoint responds cleanly when idle
        cancel_idle = client.post("/api/models/personal/generative/cancel")
        assert cancel_idle.status_code == 200
        assert cancel_idle.json()["cancelled"] is False

        # 4) PSD export without photocraft-cli falls back gracefully to lossless PNG
        app.state.container.photocraft.discover_cli = lambda: None
        psd_fb = client.post(
            "/api/models/personal/generative/export-psd",
            json={
                "source_path": str(photo),
                "image_data_url": b1["evaluated"],
                "output_dir": str(out_dir),
                "suffix": "retouch-s77",
            },
        )
        assert psd_fb.status_code == 200
        fb_body = psd_fb.json()
        assert fb_body["exported"] is True
        assert fb_body["format"] == "png_fallback"
        assert Path(fb_body["path"]).is_file()

        # 5) PSD export with photocraft-cli assembles real layered PSD via assemble_layered_psd
        fake_cli = tmp_path / "photocraft-cli"
        fake_cli.write_bytes(b"cli")
        app.state.container.photocraft.discover_cli = lambda: fake_cli

        async def _fake_assemble(
            *,
            base_image_path: Path,
            retouched_image_path: Path,
            output_psd_path: Path,
            layer_plans: Any,
            extra_layers: Any = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            assert base_image_path.is_file()
            assert retouched_image_path.is_file()
            assert extra_layers and len(extra_layers) == 1
            output_psd_path.write_bytes(b"8BPS-MOCK-PSD")
            return {"psd_path": str(output_psd_path), "rpc_steps": 4, "placed_layers": 1}

        app.state.container.photocraft.assemble_layered_psd = _fake_assemble
        psd_ok = client.post(
            "/api/models/personal/generative/export-psd",
            json={
                "source_path": str(photo),
                "image_data_url": b1["evaluated"],
                "output_dir": str(out_dir),
                "layer_name": "FLUX.2 Retouch",
                "suffix": "retouch-s77",
            },
        )
        assert psd_ok.status_code == 200
        ok_body = psd_ok.json()
        assert ok_body["exported"] is True
        assert ok_body["format"] == "psd"
        assert ok_body["placed_layers"] == 2
        assert Path(ok_body["path"]).read_bytes() == b"8BPS-MOCK-PSD"
