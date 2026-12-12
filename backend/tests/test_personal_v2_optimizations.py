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


# ---------------------------------------------------------------------------
# Stability & Quality Audit Regressions (All 9 P0/P1 Fixes)
# ---------------------------------------------------------------------------


def test_fullres_result_id_preserves_native_resolution_and_blocks_cross_photo_mismatch(
    tmp_path: Path,
) -> None:
    def _relight_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        # Return a modest 1024px guide; local illumination ratio fusion must keep full 2400x1600!
        return SlotInferenceOutput(
            image=Image.new("RGB", (1024, 682), (220, 200, 185)),
            output_kind="rgb",
        )

    worker = create_worker_app(
        auth_token="tok-fullres",
        gpu_info=_g4_gpu(),
        custom_runners={"generative_relight": _relight_runner},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-fullres.trycloudflare.com",
    )
    app = _build_test_app(tmp_path, cloud_client=async_client)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    photo_a = tmp_path / "photo_a.png"
    photo_b = tmp_path / "photo_b.png"
    Image.new("RGB", (2400, 1600), (140, 120, 110)).save(photo_a)
    Image.new("RGB", (320, 240), (90, 95, 100)).save(photo_b)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45010)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-fullres.trycloudflare.com", "token": "tok-fullres"},
        ).status_code == 200

        run_resp = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo_a),
                "backend": "cloud",
                "slot": "generative_relight",
                "enforce_identity_gate": False,
            },
        )
        assert run_resp.status_code == 200
        body = run_resp.json()
        result_id = body["result_id"]
        assert isinstance(result_id, str) and len(result_id) >= 16

        # UI preview `evaluated` is downscaled to 1920px longest edge for fast display
        b64_part = body["evaluated"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(b64_part))) as prev_img:
            assert prev_img.size == (1920, 1280)

        # save-layer using result_id persists exact native 2400x1600 resolution (not 1920x1280!)
        save_resp = client.post(
            "/api/models/personal/generative/save-layer",
            json={
                "source_path": str(photo_a),
                "result_id": result_id,
                "image_data_url": body["evaluated"],
                "output_dir": str(out_dir),
                "suffix": "fullres",
            },
        )
        assert save_resp.status_code == 200
        saved = save_resp.json()
        assert saved["width"] == 2400 and saved["height"] == 1600
        with Image.open(saved["path"]) as disk_img:
            assert disk_img.size == (2400, 1600)

        # export-psd (PNG fallback when photocraft-cli absent) also writes exact 2400x1600
        app.state.container.photocraft.discover_cli = lambda: None
        psd_resp = client.post(
            "/api/models/personal/generative/export-psd",
            json={
                "source_path": str(photo_a),
                "result_id": result_id,
                "output_dir": str(out_dir),
                "suffix": "fullres-psd",
            },
        )
        assert psd_resp.status_code == 200
        with Image.open(psd_resp.json()["path"]) as psd_layer:
            assert psd_layer.size == (2400, 1600)

        # Cross-photo safety: passing photo_a's result_id with photo_b & no data_url must fail 422
        mismatch = client.post(
            "/api/models/personal/generative/save-layer",
            json={
                "source_path": str(photo_b),
                "result_id": result_id,
                "output_dir": str(out_dir),
            },
        )
        assert mismatch.status_code == 422

        endpoint = "/api/models/personal/generative/"
        native = {"source_path": str(photo_a), "result_id": result_id}
        downloaded = client.post(endpoint + "download-png", json=native)
        assert downloaded.status_code == 200
        assert downloaded.headers["content-type"] == "image/png"
        with Image.open(io.BytesIO(downloaded.content)) as img, Image.open(saved["path"]) as written:
            assert img.size == (2400, 1600)
            assert img.tobytes() == written.tobytes()
            assert img.info["icc_profile"] == written.info["icc_profile"]

        files_before = set(out_dir.iterdir())
        for action in ("save-layer", "export-psd"):
            legacy = {"source_path": str(photo_a), "image_data_url": body["evaluated"], "output_dir": str(out_dir)}
            assert client.post(endpoint + action, json=legacy).status_code == 422
            wrong = {**legacy, "source_path": str(photo_b), "result_id": result_id}
            assert client.post(endpoint + action, json=wrong).status_code == 422

        # Replacing a file at the same path must not merge the old layer with a new base.
        Image.new("RGB", (2400, 1600), (10, 50, 110)).save(photo_a)
        assert client.post(endpoint + "download-png", json=native).status_code == 422
        for _ in range(2):
            new_result = client.post(endpoint + "run", json={
                "input_path": str(photo_b), "backend": "cloud", "slot": "generative_relight",
                "enforce_identity_gate": False,
            })
            assert new_result.json()["applied"]
        for action in ("save-layer", "export-psd"):
            expired = client.post(endpoint + action, json={
                **native, "image_data_url": body["evaluated"], "output_dir": str(out_dir),
            })
            assert expired.status_code == 422
            assert "过期" in expired.json()["detail"]
        assert set(out_dir.iterdir()) == files_before


def test_raw_camera_files_supported_in_generative_run_and_export_psd(tmp_path: Path) -> None:
    from portrait_craft.core.precision import WorkingImage

    def _edit_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        return SlotInferenceOutput(image=Image.new("RGB", image.size, (180, 170, 160)), output_kind="rgb")

    worker = create_worker_app(
        auth_token="tok-raw",
        gpu_info=_g4_gpu(),
        custom_runners={"generative_edit": _edit_runner},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-raw.trycloudflare.com",
    )
    app = _build_test_app(tmp_path, cloud_client=async_client)

    raw_photo = tmp_path / "IMG_0001.CR3"
    raw_photo.write_bytes(b"FAKE-CR3-RAW")
    decoded_calls: list[Path] = []

    async def _fake_load_raw(source_path: Path, *, half_size: bool = False) -> WorkingImage:
        decoded_calls.append(source_path)
        return WorkingImage.from_image(Image.new("RGB", (96, 64), (110, 105, 100)))

    app.state.container.pipeline._load_source_working_srgb = _fake_load_raw
    app.state.container.photocraft.discover_cli = lambda: None

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45011)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-raw.trycloudflare.com", "token": "tok-raw"},
        ).status_code == 200

        run_resp = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(raw_photo),
                "backend": "cloud",
                "slot": "generative_edit",
                "enforce_identity_gate": False,
            },
        )
        assert run_resp.status_code == 200
        body = run_resp.json()
        assert body["applied"] is True

        psd_resp = client.post(
            "/api/models/personal/generative/export-psd",
            json={
                "source_path": str(raw_photo),
                "result_id": body["result_id"],
                "output_dir": str(tmp_path),
            },
        )
        assert psd_resp.status_code == 200
        assert len(decoded_calls) == 2


def test_arcface_identity_gate_resizes_generated_and_checks_multiple_faces(tmp_path: Path) -> None:
    from portrait_craft.retouch.face import AnalyzedFace
    from portrait_craft.retouch.relight_fusion import evaluate_generative_identity_gate

    landmarks_a = np.full((468, 2), [80.0, 80.0], dtype=np.float32)
    landmarks_b = np.full((468, 2), [180.0, 80.0], dtype=np.float32)
    mask_empty = np.zeros((256, 256), dtype=np.uint8)
    face_a = AnalyzedFace(
        bounds=(40, 40, 120, 120),
        landmarks=landmarks_a,
        skin_mask=mask_empty,
    )
    face_b = AnalyzedFace(
        bounds=(140, 40, 220, 120),
        landmarks=landmarks_b,
        skin_mask=mask_empty,
    )

    seen_shapes: list[tuple[int, int]] = []

    class ShapeCheckingEmbedder:
        def embed(self, image: np.ndarray, face: AnalyzedFace) -> np.ndarray:
            seen_shapes.append(image.shape[:2])
            assert image.shape[:2] == (256, 256), f"Expected aligned (256, 256), got {image.shape[:2]}"
            return np.array([1.0, 0.0], dtype=np.float32)

    src = np.full((256, 256, 3), 128, dtype=np.uint8)
    small_gen = np.full((64, 64, 3), 132, dtype=np.uint8)
    decision = evaluate_generative_identity_gate(src, small_gen, face_a, ShapeCheckingEmbedder())  # type: ignore[arg-type]
    assert decision.status == "pass"
    assert seen_shapes == [(256, 256), (256, 256)]

    # Multi-face worst-case check: face_a passes (1.0) while face_b drifts (0.0) -> blocked!
    def _edit_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        return SlotInferenceOutput(image=Image.new("RGB", (64, 64), (200, 190, 180)), output_kind="rgb")

    worker = create_worker_app(
        auth_token="tok-mf",
        gpu_info=_g4_gpu(),
        custom_runners={"generative_edit": _edit_runner},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-mf.trycloudflare.com",
    )
    app = _build_test_app(tmp_path, cloud_client=async_client)

    class TwoFaceEmbedder:
        def __init__(self) -> None:
            self.calls = 0

        def embed(self, image: np.ndarray, face: AnalyzedFace) -> np.ndarray:
            self.calls += 1
            is_gen = float(image.mean()) > 150.0
            if face is face_a:
                return np.array([1.0, 0.0], dtype=np.float32)
            # Second face drifted orthogonally in generated output
            return np.array([0.0, 1.0] if is_gen else [1.0, 0.0], dtype=np.float32)

    app.state.personal_arcface_embedder = TwoFaceEmbedder()
    app.state.container.local_compute.engine.face_analyzer.analyze = lambda _arr: [face_a, face_b]

    photo = tmp_path / "couple.png"
    Image.fromarray(src, mode="RGB").save(photo)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45012)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-mf.trycloudflare.com", "token": "tok-mf"},
        ).status_code == 200
        resp = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo),
                "backend": "cloud",
                "slot": "generative_edit",
                "enforce_identity_gate": True,
            },
        )
        assert resp.status_code == 200
        gate = resp.json()["identity_gate"]
        assert gate["status"] == "blocked"
        assert gate["blend_weight"] == 0.0
        assert "2 张人脸" in gate["message"]


def test_cloud_provider_upload_downscale_no_readtimeout_retry_and_error_detail() -> None:
    from portrait_craft.compute.cloud_provider import CloudComputeProvider, CloudProviderError

    uploaded_sizes: list[tuple[int, int]] = []
    uploaded_mask_sizes: list[tuple[int, int] | None] = []

    def _echo_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        uploaded_sizes.append(image.size)
        uploaded_mask_sizes.append(mask.size if mask is not None else None)
        return SlotInferenceOutput(image=Image.new("RGB", (64, 48), (120, 120, 120)), output_kind="rgb")

    worker = create_worker_app(
        auth_token="tok-up",
        gpu_info=_g4_gpu(),
        custom_runners={"generative_edit": _echo_runner},
    )

    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=worker),
            base_url="https://colab-up.trycloudflare.com",
        ) as client:
            provider = CloudComputeProvider(
                base_url="https://colab-up.trycloudflare.com",
                token="tok-up",
                client=client,
                max_retries=2,
            )
            big_img = Image.new("RGB", (3600, 2400), (100, 110, 120))
            big_mask = Image.new("L", (3600, 2400), 255)
            await provider.invoke_slot("generative_edit", big_img, mask=big_mask)
            assert uploaded_sizes == [(2048, 1365)]
            assert uploaded_mask_sizes == [(2048, 1365)]

            # 501 detail message from worker must propagate verbatim into CloudProviderError
            with pytest.raises(CloudProviderError) as exc_info:
                await provider.invoke_slot("restore", Image.new("RGB", (64, 64), (100, 100, 100)))
            assert "501" in str(exc_info.value)
            assert "专用推理插件包" in str(exc_info.value)

        # ReadTimeout must NEVER retry (prevents 3x GPU inference queue amplification)
        attempts = 0

        def _timeout_handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            raise httpx.ReadTimeout("simulated slow GPU inference", request=request)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_timeout_handler),
            base_url="https://colab-timeout.trycloudflare.com",
        ) as timeout_client:
            timeout_provider = CloudComputeProvider(
                base_url="https://colab-timeout.trycloudflare.com",
                token="tok-up",
                client=timeout_client,
                max_retries=2,
                retry_backoff_seconds=0.01,
            )
            with pytest.raises(CloudProviderError, match="timed out"):
                await timeout_provider.invoke_slot(
                    "generative_edit", Image.new("RGB", (64, 64), (100, 100, 100))
                )
            assert attempts == 1

    asyncio.run(_run())


def test_cloud_slot_bridge_isolates_cooldown_per_slot() -> None:
    from portrait_craft.ai_runtime.cloud_slot_bridge import CloudSlotBridge
    from portrait_craft.compute.cloud_provider import CloudComputeProvider

    def _matte_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        return SlotInferenceOutput(
            image=Image.fromarray(np.full((image.height, image.width), 65535, dtype=np.uint16)),
            output_kind="mask16",
        )

    worker = create_worker_app(
        auth_token="tok-cd",
        gpu_info=_g4_gpu(),
        custom_runners={"matte": _matte_runner},
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-cd.trycloudflare.com",
    )
    provider = CloudComputeProvider(
        base_url="https://colab-cd.trycloudflare.com",
        token="tok-cd",
        client=client,
        max_retries=0,
    )
    bridge = CloudSlotBridge(provider, failure_cooldown_seconds=60.0)

    # Trigger 501 failure on `restore` (no custom plugin installed)
    img_f32 = np.full((32, 32, 3), 0.5, dtype=np.float32)
    assert bridge.restore_image(img_f32) is None
    assert bridge.resolve_slot_model("restore") is None

    # Healthy `matte` slot must NOT be poisoned by `restore`'s cooldown
    matte_res = bridge.predict_matte(np.full((32, 32, 3), 128, dtype=np.uint8))
    assert matte_res is not None
    matte_arr, model_tag = matte_res
    assert matte_arr.shape == (32, 32)
    assert model_tag.startswith("cloud:birefnet")


def test_sdcpp_windows_env_preserves_cuda_path_when_unpinned(tmp_path: Path) -> None:
    from portrait_craft.ai_runtime.sdcpp_runner import _build_subprocess_env

    cli = tmp_path / "sd-cli.exe"
    cli.write_bytes(b"exe")
    base_env = {
        "SYSTEMROOT": r"C:\Windows",
        "CUDA_PATH": r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        "PATH": r"C:\Windows\System32;C:\UserTools",
    }

    # Unpinned user sd-cli.exe preserves CUDA_PATH\bin and existing PATH to avoid 0xC0000135
    unpinned = _build_subprocess_env(cli, is_windows=True, base_env=base_env)
    assert unpinned is not None
    assert str(cli.parent) in unpinned["PATH"]
    assert r"CUDA\v12.4\bin" in unpinned["PATH"]
    assert r"C:\UserTools" in unpinned["PATH"]

    # Pinned bundle with runtime_manifest.json locks PATH strictly to cli.parent + System32
    (tmp_path / "runtime_manifest.json").write_text('{"files": {}}', encoding="utf-8")
    pinned = _build_subprocess_env(cli, is_windows=True, base_env=base_env)
    assert pinned is not None
    assert r"C:\UserTools" not in pinned["PATH"]
    assert str(cli.parent) in pinned["PATH"]
    assert "System32" in pinned["PATH"]


def test_relight_filmic_highlight_rolloff_and_guarded_multiband_face_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import portrait_craft.retouch.beautygrpo as beautygrpo_mod
    from portrait_craft.retouch.face import AnalyzedFace
    from portrait_craft.retouch.relight_fusion import fuse_illumination_ratio_field

    # 1) Filmic soft-knee roll-off preserves specular highlight separation on skin instead of
    #    hard-clipping both 215 and 240 specular spots to flat 255 under 1.65x key-light boost!
    base = np.full((64, 64, 3), 155, dtype=np.uint8)
    base[30:34, 18:22] = 215  # mid-high specular pore
    base[30:34, 42:46] = 240  # brighter specular peak
    base[58:, 58:] = 255      # already pure white highlight
    bright_guide = np.full_like(base, 255)
    relit = fuse_illumination_ratio_field(base, bright_guide, strength=1.0, chroma_strength=0.0)
    assert int(relit[32, 44, 0]) > int(relit[32, 20, 0])
    assert int(relit[32, 44, 0]) < 255
    # Already pure white stays 255 without unintended dimming
    assert int(relit[60, 60, 0]) == 255

    # 2) When phase correlation returns None on a detected face, guarded fallback still smooths
    #    cheek skin inside working_skin_mask while keeping eyes & outside background byte-exact!
    rng = np.random.default_rng(19)
    h, w = 220, 220
    src = np.full((h, w, 3), [70, 90, 120], dtype=np.uint8)  # blue-gray background
    skin_mask = np.zeros((h, w), dtype=np.uint8)
    skin_mask[50:170, 50:170] = 255
    # Fill face region with skin tone + mid-frequency blemish spots
    cheek_base = np.full((120, 120, 3), [190, 148, 130], dtype=np.float32)
    cheek_noise = rng.normal(0.0, 5.0, size=(120, 120, 1)).astype(np.float32)
    src[50:170, 50:170] = np.clip(cheek_base + cheek_noise, 0, 255).astype(np.uint8)
    # Dark blemish patch on cheek
    src[110:124, 110:124] = [145, 98, 90]

    # Build a synthetic 468-landmark face + clean smooth guide
    landmarks = np.full((468, 2), [110.0, 110.0], dtype=np.float32)
    face = AnalyzedFace(
        bounds=(50, 50, 170, 170),
        landmarks=landmarks,
        skin_mask=skin_mask,
    )
    clean_guide = src.copy()
    clean_guide[50:170, 50:170] = [194, 152, 134]
    clean_guide[:30, :30] = [250, 10, 10]  # drastic background change that MUST be blocked

    monkeypatch.setattr(beautygrpo_mod, "fuse_generative_portrait_guide", lambda *a, **k: None)
    fused = fuse_multiband_skin_generative(src, clean_guide, faces=[face], strength=0.9)

    # Background pixels outside skin_mask stay 100% byte-exact
    assert np.array_equal(fused[:30, :30], src[:30, :30])
    assert np.array_equal(fused[skin_mask == 0], src[skin_mask == 0])
    # Cheek blemish inside working_skin_mask was visibly lightened toward clean_guide
    assert float(fused[116, 116].mean()) > float(src[116, 116].mean()) + 4.0


def test_cloud_worker_diffusers_kwargs_and_colab_launcher_hardening() -> None:
    from cloud_worker.model_registry import CloudSlotManager

    # 1) 1-step distilled pipe without guidance_scale must NOT receive guidance_scale
    class DistilledPipe:
        def __call__(self, prompt: str, image: Any, num_inference_steps: int = 1, width: int = 512, height: int = 512):
            return None

    kwargs = CloudSlotManager._build_diffusers_call_kwargs(
        DistilledPipe(),
        Image.new("RGB", (64, 96)),
        [],
        mask=None,
        prompt="studio light",
        steps=1,
        guidance=3.5,
        generator=None,
        width=832,
        height=1248,
    )
    assert "guidance_scale" not in kwargs
    assert kwargs["width"] == 832 and kwargs["height"] == 1248

    # 2) Aspect dims are 32px-aligned and preserve portrait orientation
    pw, ph = CloudSlotManager._aspect_dims_32(4000, 6000, 1536)
    assert pw < ph and pw % 32 == 0 and ph % 32 == 0

    # 3) colab_launcher.ipynb is valid JSON, drains cloudflared stdout pipe, and uses port 8765
    nb_path = Path(__file__).resolve().parents[2] / "cloud_worker" / "colab_launcher.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    all_src = "\n".join("".join(cell.get("source", [])) for cell in nb.get("cells", []))
    assert "_drain_tunnel_logs" in all_src
    assert "127.0.0.1:8765/v1/health" in all_src
    assert "127.0.0.1:8000" not in all_src


def test_localized_mask_inward_feather_has_no_half_step_seam_and_handles_full_mask() -> None:
    from portrait_craft.retouch.relight_fusion import apply_localized_mask_composite

    src = np.full((128, 128, 3), 40, dtype=np.uint8)
    edited = np.full((128, 128, 3), 240, dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[32:96, 32:96] = 255

    out = apply_localized_mask_composite(src, edited, mask, feather_px=4.0)

    # Every outside pixel stays 100% byte-exact
    assert np.array_equal(out[mask == 0], src[mask == 0])
    # 1px inside the binary mask transitions smoothly from 40 (no 0.5->0.0 ~140 cliff!)
    edge_px = int(out[32, 64, 0])
    assert 40 <= edge_px <= 55, f"Expected smooth inward edge near 40, got {edge_px}"
    # Deep center receives full edit
    assert int(out[64, 64, 0]) == 240

    # All-white full mask must apply cleanly (never collapse to 0 distance)
    full_mask = np.full((128, 128), 255, dtype=np.uint8)
    full_out = apply_localized_mask_composite(src, edited, full_mask, feather_px=4.0)
    assert np.array_equal(full_out, edited)


def test_relight_guided_filter_prevents_silhouette_halo_bleed() -> None:
    from portrait_craft.retouch.relight_fusion import fuse_illumination_ratio_field

    # High-contrast silhouette: left dark hair (22) vs right bright neutral backdrop (225)
    src = np.zeros((128, 128, 3), dtype=np.uint8)
    src[:, :64] = [22, 22, 22]
    src[:, 64:] = [225, 225, 225]

    # Guide lifts & warms ONLY the dark hair half while keeping backdrop untouched
    guide = src.copy()
    guide[:, :64] = [58, 48, 36]

    relit = fuse_illumination_ratio_field(src, guide, strength=1.0, chroma_strength=0.6)

    # Backdrop 2px past the silhouette edge stays free of dark/colored halo bleed
    edge_bg = relit[64, 66]
    assert np.all(np.abs(edge_bg.astype(np.int32) - 225) <= 6), f"Unexpected halo on backdrop: {edge_bg}"
    # Dark hair interior receives the warm key-light lift
    assert int(relit[64, 32, 0]) > 30


def test_multiband_skin_fallback_isolates_skin_global_shift_from_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import portrait_craft.retouch.beautygrpo as beautygrpo_mod
    from portrait_craft.retouch.face import AnalyzedFace

    h, w = 220, 220
    src = np.full((h, w, 3), [40, 40, 40], dtype=np.uint8)
    skin_mask = np.zeros((h, w), dtype=np.uint8)
    skin_mask[60:160, 60:160] = 255
    src[60:160, 60:160] = [192, 150, 132]

    # Guide leaves skin untouched but radically turns surrounding background blazing magenta
    guide = np.full((h, w, 3), [255, 20, 255], dtype=np.uint8)
    guide[60:160, 60:160] = [192, 150, 132]

    face = AnalyzedFace(
        bounds=(60, 60, 160, 160),
        landmarks=np.full((468, 2), [110.0, 110.0], dtype=np.float32),
        skin_mask=skin_mask,
    )
    monkeypatch.setattr(beautygrpo_mod, "fuse_generative_portrait_guide", lambda *a, **k: None)

    fused = fuse_multiband_skin_generative(src, guide, faces=[face], strength=0.9)
    assert np.array_equal(fused[skin_mask == 0], src[skin_mask == 0])
    # Cheek skin must NOT be tinted green/shifted by the magenta background change
    cheek_px = fused[110, 110].astype(np.int32)
    assert np.max(np.abs(cheek_px - np.array([192, 150, 132]))) <= 2, f"Skin contaminated: {cheek_px}"


def test_arcface_embedder_supports_fp16_and_nhwc_inputs_and_runs_on_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from portrait_craft.retouch.face import AnalyzedFace
    from portrait_craft.retouch.identity import OptionalOnnxArcFaceEmbedder

    fake_onnx = tmp_path / "glintr100.onnx"
    fake_onnx.write_bytes(b"fake-onnx")
    recorded_feeds: list[np.ndarray] = []
    recorded_ort_providers: list[list[str]] = []

    class FakeInput:
        name = "input_1"
        type = "tensor(float16)"
        shape = [1, 112, 112, 3]

    class FakeSessionOptions:
        log_severity_level: int = 2
        enable_mem_pattern: bool = True

    class FakeSession:
        def __init__(self, _path: str, *, sess_options: Any = None, providers: list[str] | None = None) -> None:
            assert sess_options is not None and sess_options.log_severity_level == 3
            recorded_ort_providers.append(list(providers or []))

        def get_inputs(self) -> list[FakeInput]:
            return [FakeInput()]

        def run(self, _outs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = feed["input_1"]
            recorded_feeds.append(arr)
            return [np.array([[3.0, 4.0]], dtype=np.float16)]

    fake_ort = types.SimpleNamespace(
        SessionOptions=FakeSessionOptions,
        InferenceSession=FakeSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    embedder = OptionalOnnxArcFaceEmbedder(fake_onnx, providers=["CPUExecutionProvider"])
    face = AnalyzedFace(
        bounds=(20, 20, 140, 140),
        landmarks=np.full((468, 2), [80.0, 80.0], dtype=np.float32),
        skin_mask=np.zeros((160, 160), dtype=np.uint8),
    )
    vec = embedder.embed(np.full((160, 160, 3), 128, dtype=np.uint8), face)
    assert vec is not None
    assert vec.dtype == np.float32
    assert np.allclose(vec, np.array([0.6, 0.8], dtype=np.float32), atol=1e-4)
    assert len(recorded_feeds) == 1
    assert recorded_feeds[0].dtype == np.float16
    assert recorded_feeds[0].shape == (1, 112, 112, 3)
    assert recorded_ort_providers == [["CPUExecutionProvider"]]

    embedder.close()
    assert embedder._session is None

    # Verify /api/models/personal/generative/run pins ArcFace to CPUExecutionProvider (0 MB CUDA VRAM)
    recorded_ort_providers.clear()

    def _edit_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        return SlotInferenceOutput(image=image.copy(), output_kind="rgb")

    worker = create_worker_app(
        auth_token="tok-cpu-arc",
        gpu_info=_g4_gpu(),
        custom_runners={"generative_edit": _edit_runner},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-cpu-arc.trycloudflare.com",
    )
    app = _build_test_app(tmp_path, cloud_client=async_client)
    app.state.container.local_compute.model_manager.models_dir.mkdir(parents=True, exist_ok=True)
    (app.state.container.local_compute.model_manager.models_dir / "glintr100.onnx").write_bytes(b"fake")
    app.state.container.local_compute.engine.face_analyzer.analyze = lambda _arr: [face]

    photo = tmp_path / "portrait_arc.png"
    Image.new("RGB", (160, 160), (130, 120, 115)).save(photo)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45019)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-cpu-arc.trycloudflare.com", "token": "tok-cpu-arc"},
        ).status_code == 200
        resp = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo),
                "backend": "cloud",
                "slot": "generative_edit",
                "enforce_identity_gate": True,
            },
        )
        assert resp.status_code == 200
        assert resp.json()["identity_gate"]["status"] == "pass"
        assert recorded_ort_providers == [["CPUExecutionProvider"]]


def test_cloud_worker_lbm_default_1_step_and_teardown_hooks() -> None:
    from cloud_worker.model_registry import CLOUD_SLOT_SPECS, CloudSlotManager

    specs = {s.model_id: s for s in CLOUD_SLOT_SPECS}
    assert specs["lbm-relighting-cloud"].default_steps == 1
    assert specs["lbm-relighting-cloud"].default_guidance == 1.0
    assert specs["seedvr2-7b-fp16-cloud"].default_steps == 1
    assert specs["osdface-cvpr25-cloud"].default_steps == 1

    calls: list[str] = []

    class FakeDiffusersPipe:
        def maybe_free_model_hooks(self) -> None:
            calls.append("maybe_free_model_hooks")

        def remove_all_hooks(self) -> None:
            calls.append("remove_all_hooks")

        def to(self, device: str) -> None:
            calls.append(f"pipe.to:{device}")

    class FakeInnerModel:
        def to(self, device: str) -> None:
            calls.append(f"inner.to:{device}")

    class FakeHfPipeline:
        model = FakeInnerModel()

    mgr = CloudSlotManager(gpu_info=_g4_gpu())
    mgr._loaded_models["flux2"] = (FakeDiffusersPipe(), True)
    mgr._loaded_models["depth"] = FakeHfPipeline()

    res = mgr.unload()
    assert set(res["unloaded"]) == {"flux2", "depth"}
    assert "maybe_free_model_hooks" in calls
    assert "remove_all_hooks" in calls
    assert "pipe.to:cpu" in calls
    assert "inner.to:cpu" in calls


def test_personal_doctor_warns_when_cloud_ready_under_commercial_only(tmp_path: Path) -> None:
    from portrait_craft.ai_runtime.personal_doctor import run_personal_doctor

    report_filtered = run_personal_doctor(
        models_dir=tmp_path / "models",
        runtime_dir=tmp_path / "sdcpp",
        weights_dir=tmp_path / "weights",
        cloud_configured=True,
        cloud_base_url="https://colab.trycloudflare.com",
        cloud_status="ready",
        cloud_tier_code="T6",
        cloud_gpu_name="NVIDIA RTX PRO 6000 Blackwell",
        commercial_only=True,
    )
    assert any("ALL · 扩展协议" in r for r in report_filtered.recommendations)

    report_all = run_personal_doctor(
        models_dir=tmp_path / "models",
        runtime_dir=tmp_path / "sdcpp",
        weights_dir=tmp_path / "weights",
        cloud_configured=True,
        cloud_base_url="https://colab.trycloudflare.com",
        cloud_status="ready",
        cloud_tier_code="T6",
        cloud_gpu_name="NVIDIA RTX PRO 6000 Blackwell",
        commercial_only=False,
    )
    assert not any("ALL · 扩展协议" in r for r in report_all.recommendations)


def test_cloud_worker_fp8_dtype_birefnet_unpack_exif_and_gated_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from cloud_worker.model_registry import CLOUD_SLOT_SPECS, CloudSlotManager

    # 1) MiniMax H3 distilled spec uses default_steps == 6
    specs = {s.model_id: s for s in CLOUD_SLOT_SPECS}
    assert specs["minimax-h3-image-33b-cloud"].default_steps == 6

    # 2) precision="fp8" MUST resolve to bfloat16 (or float16 on Turing), NEVER 132GB float32!
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
    )
    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        bfloat16="BF16",
        float16="FP16",
        float32="FP32",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert CloudSlotManager._resolve_torch_dtype("fp8") == "BF16"
    fake_cuda.is_bf16_supported = lambda: False
    assert CloudSlotManager._resolve_torch_dtype("fp8") == "FP16"

    # 3) _unpack_birefnet_prediction handles both list-of-tensors and single 4D tensor cleanly
    class FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.ndim = arr.ndim

        def sigmoid(self) -> FakeTensor:
            return FakeTensor(1.0 / (1.0 + np.exp(-self._arr)))

        def float(self) -> FakeTensor:
            return self

        def cpu(self) -> FakeTensor:
            return self

        def __getitem__(self, idx: int) -> FakeTensor:
            return FakeTensor(self._arr[idx])

        def numpy(self) -> np.ndarray:
            return self._arr

    single_4d = FakeTensor(np.zeros((1, 1, 8, 6), dtype=np.float32))
    out_single = CloudSlotManager._unpack_birefnet_prediction(single_4d)
    assert out_single.shape == (8, 6)
    assert np.allclose(out_single, 0.5)

    out_list = CloudSlotManager._unpack_birefnet_prediction([single_4d, FakeTensor(np.ones((1, 1, 8, 6), dtype=np.float32) * 4.0)])
    assert out_list.shape == (8, 6)
    assert float(out_list.mean()) > 0.95

    # 4) Server applies EXIF orientation on direct uploads and emits HF_TOKEN hint on gated 401/403
    seen_sizes: list[tuple[int, int]] = []

    def _size_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        seen_sizes.append(image.size)
        return SlotInferenceOutput(image=image.copy(), output_kind="rgb")

    def _gated_runner(*_args: Any) -> SlotInferenceOutput:
        raise RuntimeError("401 Client Error: Access to gated repo black-forest-labs/FLUX.2-dev denied")

    worker = create_worker_app(
        auth_token="tok-l3",
        gpu_info=_g4_gpu(),
        custom_runners={"generative_edit": _size_runner, "generative_retouch": _gated_runner},
    )
    # Create a 60x40 landscape JPEG with EXIF Orientation=6 (90° CW -> should become 40x60 portrait!)
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), (120, 140, 160)).save(buf, format="JPEG", exif=exif.tobytes())
    with TestClient(worker) as wc:
        resp_ok = wc.post(
            "/v1/slots/generative_edit",
            headers={"Authorization": "Bearer tok-l3"},
            files={"image": ("rot.jpg", buf.getvalue(), "image/jpeg")},
        )
        assert resp_ok.status_code == 200
        assert seen_sizes == [(40, 60)]

        resp_gated = wc.post(
            "/v1/slots/generative_retouch",
            headers={"Authorization": "Bearer tok-l3"},
            files={"image": ("rot.jpg", buf.getvalue(), "image/jpeg")},
        )
        assert resp_gated.status_code == 500
        assert "HF_TOKEN" in resp_gated.json()["detail"]


def test_local_mask_runs_before_arcface_and_decodes_rgba_transparent_brush_mask(tmp_path: Path) -> None:
    import base64

    from portrait_craft.api.personal_models import _decode_data_url_mask
    from portrait_craft.retouch.face import AnalyzedFace

    # 1) Transparent RGBA PNG with white brush on lower half -> upper half 0, lower half 255
    rgba_white_brush = np.zeros((160, 160, 4), dtype=np.uint8)
    rgba_white_brush[90:155, 20:140] = [255, 255, 255, 255]
    buf1 = io.BytesIO()
    Image.fromarray(rgba_white_brush, mode="RGBA").save(buf1, format="PNG")
    mask_url_white = "data:image/png;base64," + base64.b64encode(buf1.getvalue()).decode("ascii")
    dec_white = np.asarray(_decode_data_url_mask(mask_url_white), dtype=np.uint8)
    assert int(dec_white[20, 80]) == 0
    assert int(dec_white[120, 80]) == 255

    # 2) Transparent RGBA PNG with black brush stroke (0,0,0,255) on transparent (0,0,0,0)
    rgba_black_brush = np.zeros((160, 160, 4), dtype=np.uint8)
    rgba_black_brush[90:155, 20:140] = [0, 0, 0, 255]
    buf2 = io.BytesIO()
    Image.fromarray(rgba_black_brush, mode="RGBA").save(buf2, format="PNG")
    mask_url_black = "data:image/png;base64," + base64.b64encode(buf2.getvalue()).decode("ascii")
    dec_black = np.asarray(_decode_data_url_mask(mask_url_black), dtype=np.uint8)
    assert int(dec_black[20, 80]) == 0
    assert int(dec_black[120, 80]) == 255

    # 3) Dress-only mask locks the face BEFORE ArcFace runs -> zero false-positive face-drift block!
    def _edit_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        # Drastically modifies BOTH face and dress regions
        return SlotInferenceOutput(image=Image.new("RGB", image.size, (240, 60, 60)), output_kind="rgb")

    worker = create_worker_app(
        auth_token="tok-mask-arc",
        gpu_info=_g4_gpu(),
        custom_runners={"generative_edit": _edit_runner},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-mask-arc.trycloudflare.com",
    )
    app = _build_test_app(tmp_path, cloud_client=async_client)

    face = AnalyzedFace(
        bounds=(40, 10, 120, 70),
        landmarks=np.full((468, 2), [80.0, 40.0], dtype=np.float32),
        skin_mask=np.zeros((160, 160), dtype=np.uint8),
    )

    class FacePixelEmbedder:
        def embed(self, image: np.ndarray, f: AnalyzedFace) -> np.ndarray:
            x0, y0, x1, y1 = f.bounds
            crop = image[y0:y1, x0:x1]
            # Returns [1, 0] if face matches original blue-gray (~110), [0, 1] if altered red (>180)
            return np.array([0.0, 1.0] if float(crop[..., 0].mean()) > 160.0 else [1.0, 0.0], dtype=np.float32)

    app.state.personal_arcface_embedder = FacePixelEmbedder()
    app.state.container.local_compute.engine.face_analyzer.analyze = lambda _arr: [face]

    photo = tmp_path / "dress_edit.png"
    Image.new("RGB", (160, 160), (100, 110, 120)).save(photo)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45020)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-mask-arc.trycloudflare.com", "token": "tok-mask-arc"},
        ).status_code == 200
        resp = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo),
                "backend": "cloud",
                "slot": "generative_edit",
                "fusion_mode": "none",
                "strength": 1.0,
                "mask_data_url": mask_url_white,
                "enforce_identity_gate": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["applied"] is True
        assert body["identity_gate"]["status"] == "pass"
        assert body["identity_gate"]["similarity"] >= 0.99

        # Save layer and verify face stayed exact (100, 110, 120) while dress center updated to red (240, 60, 60)
        save_resp = client.post(
            "/api/models/personal/generative/save-layer",
            json={
                "source_path": str(photo),
                "result_id": body["result_id"],
                "output_dir": str(tmp_path),
            },
        )
        assert save_resp.status_code == 200
        saved_arr = np.asarray(Image.open(save_resp.json()["path"]).convert("RGB"))
        assert tuple(int(c) for c in saved_arr[40, 80]) == (100, 110, 120)
        assert tuple(int(c) for c in saved_arr[125, 80]) == (240, 60, 60)


def test_generative_run_honors_strength_fullres_alignment_and_autosave_failure_preservation(
    tmp_path: Path,
) -> None:
    def _small_runner(
        _spec: CloudSlotSpec,
        _image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        # Deliberately return half-resolution (100x60) for a 200x120 source
        return SlotInferenceOutput(image=Image.new("RGB", (100, 60), (200, 200, 200)), output_kind="rgb")

    worker = create_worker_app(
        auth_token="tok-str",
        gpu_info=_g4_gpu(),
        custom_runners={"generative_edit": _small_runner},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-str.trycloudflare.com",
    )
    app = _build_test_app(tmp_path, cloud_client=async_client)

    photo = tmp_path / "src_200.png"
    Image.new("RGB", (200, 120), (100, 100, 100)).save(photo)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45021)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-str.trycloudflare.com", "token": "tok-str"},
        ).status_code == 200
        resp = client.post(
            "/api/models/personal/generative/run",
            json={
                "input_path": str(photo),
                "backend": "cloud",
                "slot": "generative_edit",
                "fusion_mode": "none",
                "strength": 0.5,
                "enforce_identity_gate": False,
                "save_rgba_layer": True,
                "output_dir": str(tmp_path / "does-not-exist"),
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        # Completed render is preserved even though auto-save dir failed!
        assert body["applied"] is True
        assert body["result_id"] is not None
        assert body["saved_layer_path"] is None
        assert body["message"] and "自动写入图层失败" in body["message"]

        # Saving via cached result_id writes native 200x120 blended 50% -> RGB (150, 150, 150)
        save_resp = client.post(
            "/api/models/personal/generative/save-layer",
            json={
                "source_path": str(photo),
                "result_id": body["result_id"],
                "output_dir": str(tmp_path),
            },
        )
        assert save_resp.status_code == 200
        saved = save_resp.json()
        assert saved["width"] == 200 and saved["height"] == 120
        arr = np.asarray(Image.open(saved["path"]).convert("RGB"))
        assert abs(int(arr[60, 100, 0]) - 150) <= 1


def test_cloud_preview_colorizes_human_parsing_and_surfaces_psd_error_honestly(
    tmp_path: Path,
) -> None:
    import base64

    from portrait_craft.adapters.photocraft import AdapterExecutionError

    def _parsing_runner(
        _spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        labels = np.zeros((image.height, image.width), dtype=np.uint8)
        labels[10:40, 10:40] = 2   # face
        labels[40:70, 10:50] = 12  # clothing
        return SlotInferenceOutput(image=Image.fromarray(labels, mode="L"), output_kind="mask16")

    worker = create_worker_app(
        auth_token="tok-hp",
        gpu_info=_g4_gpu(),
        custom_runners={"human_parsing": _parsing_runner},
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-hp.trycloudflare.com",
    )
    app = _build_test_app(tmp_path, cloud_client=async_client)

    photo = tmp_path / "parse_src.png"
    Image.new("RGB", (80, 80), (90, 90, 90)).save(photo)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45022)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-hp.trycloudflare.com", "token": "tok-hp"},
        ).status_code == 200
        prev_resp = client.post(
            "/api/models/personal/cloud/slots/human_parsing/preview",
            json={"input_path": str(photo)},
        )
        assert prev_resp.status_code == 200
        prev_body = prev_resp.json()
        assert prev_body["fusion_mode"] == "semantic_mask"
        raw_png = base64.b64decode(prev_body["evaluated"].split(",", 1)[1])
        eval_arr = np.asarray(Image.open(io.BytesIO(raw_png)).convert("RGB"))
        # Face & clothing regions should be vividly colorized (distinct from gray 90 and NOT pitch-black 2/12!)
        assert int(eval_arr[25, 25].max()) > 100
        assert not np.array_equal(eval_arr[25, 25], eval_arr[55, 25])

        # Honest PSD fallback error when photocraft-cli IS present but fails
        app.state.container.photocraft.discover_cli = lambda: tmp_path / "fake-photocraft-cli"

        async def _fail_psd(**_kwargs: Any) -> dict[str, Any]:
            raise AdapterExecutionError("disk full during psd write")

        app.state.container.photocraft.assemble_layered_psd = _fail_psd
        psd_resp = client.post(
            "/api/models/personal/generative/export-psd",
            json={
                "source_path": str(photo),
                "image_data_url": prev_body["evaluated"],
                "output_dir": str(tmp_path),
            },
        )
        assert psd_resp.status_code == 200
        psd_body = psd_resp.json()
        assert psd_body["format"] == "png_fallback"
        assert "disk full during psd write" in psd_body["message"]
        assert "未检测到 photocraft-cli" not in psd_body["message"]


def test_cloud_slot_bridge_fast_failover_on_host_outage_and_corrupted_headers() -> None:
    from portrait_craft.ai_runtime.cloud_slot_bridge import CloudSlotBridge
    from portrait_craft.compute.cloud_provider import (
        CloudCapabilities,
        CloudComputeProvider,
        CloudSlotModelInfo,
    )

    # 1) Host-level 503 outage triggers global cooldown so second slot fails over immediately (0 requests)
    calls = 0

    def _outage_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="tunnel disconnected")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(_outage_handler),
        base_url="https://colab-down.trycloudflare.com",
    )
    provider = CloudComputeProvider(
        base_url="https://colab-down.trycloudflare.com",
        token="tok",
        client=client,
        max_retries=0,
    )
    provider._cached_capabilities = CloudCapabilities(
        slots=[
            CloudSlotModelInfo(slot="matte", model_id="m1", commercial_ok=True, license_tier="commercial_safe"),
            CloudSlotModelInfo(slot="depth", model_id="d1", commercial_ok=True, license_tier="commercial_safe"),
        ]
    )
    bridge = CloudSlotBridge(provider, failure_cooldown_seconds=60.0)
    assert bridge.predict_matte(np.full((16, 16, 3), 128, dtype=np.uint8)) is None
    assert calls == 1
    # Depth immediately short-circuits locally without hitting dead tunnel
    assert bridge.predict_depth(np.full((16, 16, 3), 128, dtype=np.uint8)) is None
    assert calls == 1

    # 2) Corrupted x-slot-metadata / x-slot-elapsed-ms headers must NOT crash image return
    png_buf = io.BytesIO()
    Image.new("RGB", (16, 16), (80, 90, 100)).save(png_buf, format="PNG")

    def _bad_header_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=png_buf.getvalue(),
            headers={
                "content-type": "image/png",
                "x-slot-model-id": "m1",
                "x-slot-output-kind": "rgb",
                "x-slot-metadata": "{truncated-json",
                "x-slot-elapsed-ms": "not-a-float",
            },
        )

    async def _check_bad_headers() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_bad_header_handler),
            base_url="https://colab-hdr.trycloudflare.com",
        ) as hdr_client:
            hdr_provider = CloudComputeProvider(
                base_url="https://colab-hdr.trycloudflare.com",
                token="tok",
                client=hdr_client,
                max_retries=0,
            )
            res = await hdr_provider.invoke_slot("generative_edit", Image.new("RGB", (16, 16)))
            assert res.image is not None
            assert res.metadata == {}
            assert res.elapsed_ms == 0.0

    asyncio.run(_check_bad_headers())


def test_sdcpp_runner_ascii_temp_fallback_and_diagnostic_error_summary(tmp_path: Path) -> None:
    import shutil

    from portrait_craft.ai_runtime.sdcpp_runner import (
        _select_ascii_safe_temp_parent,
        _summarize_sdcpp_failure,
    )

    ascii_base = (
        tmp_path
        if str(tmp_path).isascii()
        else (Path(__file__).resolve().parent / ".tmp_ascii_sdcpp_test")
    )
    ascii_cli_dir = ascii_base / "sdcpp_bin"
    ascii_cli_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Non-ASCII Chinese Windows %TEMP% falls back to ASCII cli_dir so stb_image fopen succeeds
        picked = _select_ascii_safe_temp_parent(
            ascii_cli_dir,
            is_windows=True,
            system_temp_dir=r"C:\Users\陈浩\AppData\Local\Temp",
        )
        assert picked == ascii_cli_dir
        # Pure ASCII %TEMP% returns None (uses system default)
        assert (
            _select_ascii_safe_temp_parent(
                ascii_cli_dir,
                is_windows=True,
                system_temp_dir=r"C:\Users\alice\AppData\Local\Temp",
            )
            is None
        )
    finally:
        if ascii_base != tmp_path and ascii_base.exists():
            shutil.rmtree(ascii_base, ignore_errors=True)

    # Diagnostic summary surfaces Windows 0xC0000135 missing CUDA DLL and CUDA OOM clearly
    dll_msg = _summarize_sdcpp_failure(3221225781, b"")
    assert "0xC0000135" in dll_msg and "CUDA" in dll_msg
    oom_msg = _summarize_sdcpp_failure(1, b"ggml_backend_cuda_buffer_type_alloc_buffer: out of memory")
    assert "CUDA OOM" in oom_msg
    generic_msg = _summarize_sdcpp_failure(2, b"loading...\nerror: unknown argument --bad-flag\n")
    assert "unknown argument --bad-flag" in generic_msg
