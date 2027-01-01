"""Tests for Phase 2 Cloud Slot Offload client, standalone cloud_worker server, and Colab launcher."""

from __future__ import annotations

import json
import secrets
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Ensure repo root is importable for standalone `cloud_worker` package
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloud_worker.model_registry import (  # noqa: E402
    CloudGpuInfo,
    SlotInferenceOutput,
    classify_cloud_tier,
)
from cloud_worker.server import create_worker_app  # noqa: E402

from portrait_craft.ai_runtime.manager import ModelManager  # noqa: E402
from portrait_craft.api.app import create_app  # noqa: E402
from portrait_craft.compute.cloud_provider import (  # noqa: E402
    CloudComputeProvider,
    CloudProviderError,
)
from portrait_craft.compute.local_provider import LocalComputeProvider  # noqa: E402
from portrait_craft.runtime import create_container  # noqa: E402

_WORKER_TOKEN = secrets.token_urlsafe(32)


def _make_gpu(name: str, vram_mb: int) -> CloudGpuInfo:
    tier, code, resident = classify_cloud_tier(vram_mb)
    return CloudGpuInfo(
        name=name,
        vram_total_mb=vram_mb,
        vram_free_mb=int(vram_mb * 0.92),
        cloud_tier=tier,
        tier_code=code,
        resident_mode=resident,
    )


async def test_cloud_slot_roundtrip_with_colab_g4_96gb_worker() -> None:
    """End-to-end test: CloudComputeProvider <-> cloud_worker (Colab G4 RTX PRO 6000 96GB)."""
    token = _WORKER_TOKEN
    gpu_g4 = _make_gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition", 98304)

    def fake_matte_runner(spec, image, _mask, _refs, params):
        w, h = image.size
        alpha = np.full((h, w), 65535, dtype=np.uint16)
        return SlotInferenceOutput(
            image=Image.fromarray(alpha),
            output_kind="mask16",
            metadata={"model": spec.model_id, "requested_size": params.get("input_size", 4096)},
        )

    def fake_edit_runner(spec, image, _mask, _refs, params):
        arr = np.clip(np.asarray(image.convert("RGB"), dtype=np.int16) + 12, 0, 255).astype(np.uint8)
        return SlotInferenceOutput(
            image=Image.fromarray(arr, mode="RGB"),
            output_kind="rgb",
            metadata={"prompt": params.get("prompt", "")},
        )

    worker = create_worker_app(
        auth_token=token,
        commercial_only=False,
        gpu_info=gpu_g4,
        custom_runners={"matte": fake_matte_runner, "generative_edit": fake_edit_runner},
    )

    transport = httpx.ASGITransport(app=worker)
    async with httpx.AsyncClient(transport=transport, base_url="https://colab.trycloudflare.com") as client:
        provider = CloudComputeProvider(
            base_url="https://colab.trycloudflare.com",
            token=token,
            client=client,
        )

        # 1. Capabilities discovery auto-classifies Colab G4 96GB as T6 cloud_flagship + resident
        caps = await provider.fetch_slot_capabilities(force=True)
        assert caps.cloud_tier == "cloud_flagship"
        assert caps.tier_code == "T6"
        assert caps.resident_mode is True
        slot_ids = {s.model_id for s in caps.slots}
        assert "minimax-h3-image-33b-cloud" in slot_ids
        assert "sapiens2-seg-5b-bf16-cloud" in slot_ids
        assert "birefnet-v2-4k-cloud" in slot_ids
        assert "seedvr2-7b-fp16-cloud" not in slot_ids
        assert "flux2-dev-32b-bf16-cloud" in slot_ids

        # 2. Binary multipart Slot Offload for 16-bit matte
        src = Image.new("RGB", (64, 48), (120, 100, 90))
        matte_res = await provider.invoke_slot("matte", src, params={"input_size": 4096})
        assert matte_res.model_id == "birefnet-v2-4k-cloud"
        assert matte_res.output_kind == "mask16"
        assert matte_res.image is not None and matte_res.image.size == (64, 48)
        assert matte_res.metadata["requested_size"] == 4096

        # 3. Binary Slot Offload for MiniMax H3-Image 33B flagship edit
        edit_res = await provider.invoke_slot(
            "generative_edit",
            src,
            model_id="minimax-h3-image-33b-cloud",
            params={"prompt": "studio beauty lighting"},
        )
        assert edit_res.model_id == "minimax-h3-image-33b-cloud"
        assert edit_res.image is not None and edit_res.array is not None
        assert int(edit_res.array[0, 0, 0]) == 132

        # 4. Resident mode keeps both loaded in worker
        assert worker.state.slot_manager.loaded_model_ids() == {
            "birefnet-v2-4k-cloud",
            "minimax-h3-image-33b-cloud",
        }

        # 5. Wrong Bearer token is rejected with HTTP 401
        bad_provider = CloudComputeProvider(
            base_url="https://colab.trycloudflare.com",
            token="wrong-token",
            client=client,
        )
        with pytest.raises(CloudProviderError, match="401"):
            await bad_provider.fetch_slot_capabilities(force=True)


def test_cloud_worker_vram_tiering_and_commercial_only_filter() -> None:
    # Colab A100 40GB -> T5 Cloud Studio (excludes 76GB+ MiniMax H3, includes Sapiens2-5B)
    worker_a100_40g = create_worker_app(
        auth_token=_WORKER_TOKEN,
        commercial_only=False,
        gpu_info=_make_gpu("NVIDIA A100-SXM4-40GB", 40960),
    )
    with TestClient(worker_a100_40g) as client:
        caps = client.get("/v1/capabilities", headers={"Authorization": f"Bearer {_WORKER_TOKEN}"}).json()
        assert caps["cloud_tier"] == "cloud_studio"
        assert caps["tier_code"] == "T5"
        assert caps["resident_mode"] is False
        ids = {s["model_id"] for s in caps["slots"]}
        assert "sapiens2-seg-5b-bf16-cloud" in ids
        assert "seedvr2-7b-fp16-cloud" not in ids
        assert "minimax-h3-image-33b-cloud" not in ids

    # Colab L4 24GB -> T4 Ultra (excludes 36GB+ models, includes 1B Sapiens2, ObjectClear, Depth Pro 2)
    worker_l4 = create_worker_app(
        auth_token=_WORKER_TOKEN,
        commercial_only=False,
        gpu_info=_make_gpu("NVIDIA L4", 24576),
    )
    with TestClient(worker_l4) as client:
        caps = client.get("/v1/capabilities", headers={"Authorization": f"Bearer {_WORKER_TOKEN}"}).json()
        assert caps["cloud_tier"] == "ultra"
        assert caps["tier_code"] == "T4"
        ids = {s["model_id"] for s in caps["slots"]}
        assert "sapiens2-seg-1b-bf16-cloud" in ids
        assert "objectclear-cvpr26-cloud" in ids
        assert "osdface-cvpr25-cloud" not in ids
        assert "sapiens2-seg-5b-bf16-cloud" not in ids

    # --commercial-only mode on 96GB G4 strictly serves ONLY commercial_safe (Apache-2.0 / MIT)
    worker_comm = create_worker_app(
        auth_token=_WORKER_TOKEN,
        commercial_only=True,
        gpu_info=_make_gpu("NVIDIA RTX PRO 6000 Blackwell", 98304),
    )
    with TestClient(worker_comm) as client:
        caps = client.get("/v1/capabilities", headers={"Authorization": f"Bearer {_WORKER_TOKEN}"}).json()
        assert caps["commercial_only"] is True
        assert all(s["license_tier"] == "commercial_safe" and s["commercial_ok"] for s in caps["slots"])
        ids = {s["model_id"] for s in caps["slots"]}
        assert "seedvr2-7b-fp16-cloud" not in ids
        assert "qwen-image-edit-2511-bf16-cloud" in ids
        assert "moge3-vitg-cloud" in ids
        assert "objectclear-cvpr26-cloud" not in ids
        assert "depth-pro-2-h-plus-cloud" not in ids


def test_personal_cloud_api_config_and_url_security(tmp_path: Path) -> None:
    worker = create_worker_app(
        auth_token=_WORKER_TOKEN,
        commercial_only=False,
        gpu_info=_make_gpu("NVIDIA RTX PRO 6000 Blackwell", 98304),
    )
    mock_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-demo.trycloudflare.com",
    )
    cloud = CloudComputeProvider(base_url="", token="", client=mock_client)
    local = LocalComputeProvider(model_manager=ModelManager(models_dir=tmp_path / "models"))
    app = create_app(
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

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 43000)) as client:
        # Reject insecure non-localhost HTTP
        bad = client.put(
            "/api/models/personal/cloud",
            json={"base_url": "http://remote.example.com", "token": "abc"},
        )
        assert bad.status_code == 422

        # Configure valid HTTPS Colab Tunnel URL + Token
        ok = client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-demo.trycloudflare.com", "token": _WORKER_TOKEN},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["configured"] is True
        assert body["status"] == "ready"
        assert body["has_token"] is True
        assert _WORKER_TOKEN not in json.dumps(body)  # Never leaks secret token back
        assert body["capabilities"]["cloud_tier"] == "cloud_flagship"
        assert body["capabilities"]["tier_code"] == "T6"

        # Catalog endpoint automatically reflects connected T6 cloud tier
        cat = client.get("/api/models/personal/catalog").json()
        assert cat["cloud_tier"] == "cloud_flagship"
        assert cat["recommended_matrix"]["generative_edit"]["model_id"] == "minimax-h3-image-33b-cloud"


def test_colab_launcher_notebook_is_valid_nbformat() -> None:
    nb_path = _REPO_ROOT / "cloud_worker" / "colab_launcher.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 3
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "cloud_worker.server" in joined
    assert "PORTRAIT_CRAFT_CLOUD_TOKEN" in joined
    assert "cloudflared" in joined


async def test_cloud_worker_multi_ref_upload_preserves_numeric_order() -> None:
    """Multi-reference images (ref_1..ref_10) must round-trip in exact numeric order."""
    received_ref_colors: list[int] = []

    def fake_multi_ref_edit(_spec, image, _mask, refs, _params):
        for ref in refs:
            received_ref_colors.append(int(np.asarray(ref.convert("RGB"))[0, 0, 0]))
        return SlotInferenceOutput(
            image=image.convert("RGB"),
            output_kind="rgb",
            metadata={"ref_count": len(refs)},
        )

    worker = create_worker_app(
        auth_token=_WORKER_TOKEN,
        commercial_only=False,
        gpu_info=_make_gpu("NVIDIA RTX PRO 6000 Blackwell", 98304),
        custom_runners={"generative_edit": fake_multi_ref_edit},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-ref.trycloudflare.com",
    ) as client:
        provider = CloudComputeProvider(
            base_url="https://colab-ref.trycloudflare.com",
            token=_WORKER_TOKEN,
            client=client,
        )
        src = Image.new("RGB", (32, 32), (50, 50, 50))
        extra_refs = [Image.new("RGB", (16, 16), (i * 10, 0, 0)) for i in range(1, 12)]
        res = await provider.invoke_slot(
            "generative_edit",
            src,
            model_id="qwen-image-edit-2511-bf16-cloud",
            extra_refs=extra_refs,
        )
        assert res.metadata["ref_count"] == 11
        assert received_ref_colors == [i * 10 for i in range(1, 12)]


def test_cloud_slot_bridge_wires_heavy_ai_vision_suite_with_cache_and_fallback(
    tmp_path: Path,
) -> None:
    """HeavyAIVisionSuite offloads to CloudSlotBridge, caches under cloud:<id>, and falls back on error."""
    from portrait_craft.ai_runtime.cloud_slot_bridge import CloudSlotBridge
    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite

    call_counts: dict[str, int] = {}

    def make_matte(_spec, image, _mask, _refs, _params):
        call_counts["matte"] = call_counts.get("matte", 0) + 1
        w, h = image.size
        return SlotInferenceOutput(image=Image.fromarray(np.full((h, w), 65535, dtype=np.uint16)), output_kind="mask16")

    def make_depth(_spec, image, _mask, _refs, _params):
        call_counts["depth"] = call_counts.get("depth", 0) + 1
        w, h = image.size
        grad = np.tile(np.linspace(0, 65535, w, dtype=np.uint16), (h, 1))
        return SlotInferenceOutput(image=Image.fromarray(grad), output_kind="depth16")

    def make_relight(_spec, image, _mask, _refs, _params):
        call_counts["relight"] = call_counts.get("relight", 0) + 1
        w, h = image.size
        # Encoded +Z normal: (128, 128, 255)
        return SlotInferenceOutput(image=Image.new("RGB", (w, h), (128, 128, 255)), output_kind="normal_rgb")

    def make_inpaint(_spec, image, _mask, _refs, _params):
        call_counts["inpaint"] = call_counts.get("inpaint", 0) + 1
        return SlotInferenceOutput(image=Image.new("RGB", image.size, (180, 170, 160)), output_kind="rgb")

    def make_restore(_spec, image, _mask, _refs, _params):
        call_counts["restore"] = call_counts.get("restore", 0) + 1
        return SlotInferenceOutput(image=Image.new("RGB", image.size, (200, 190, 180)), output_kind="rgb")

    def make_face_restore(_spec, image, _mask, _refs, _params):
        call_counts["face_restore"] = call_counts.get("face_restore", 0) + 1
        return SlotInferenceOutput(image=Image.new("RGB", image.size, (210, 185, 175)), output_kind="rgb")

    worker = create_worker_app(
        auth_token=_WORKER_TOKEN,
        commercial_only=False,
        gpu_info=_make_gpu("NVIDIA RTX PRO 6000 Blackwell", 98304),
        custom_runners={
            "matte": make_matte,
            "depth": make_depth,
            "relight": make_relight,
            "inpaint": make_inpaint,
            "restore": make_restore,
            "face_restore": make_face_restore,
        },
    )
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-bridge.trycloudflare.com",
    )
    provider = CloudComputeProvider(
        base_url="https://colab-bridge.trycloudflare.com",
        token=_WORKER_TOKEN,
        client=async_client,
    )
    bridge = CloudSlotBridge(provider, failure_cooldown_seconds=60.0)
    manager = ModelManager(models_dir=tmp_path / "models")
    suite = HeavyAIVisionSuite(manager, cloud_bridge=bridge)
    # Default personal mode unlocks full extended weights (`commercial_only=False`)
    assert manager.config.commercial_only is False

    # Commercial mode strictly selects commercial_safe MIT cloud model
    manager.set_runtime_config(commercial_only=True)
    default_matte = bridge.resolve_slot_model("matte", commercial_only=manager.config.commercial_only)
    assert default_matte is not None and default_matte.model_id == "birefnet-hr-matting-cloud"

    # Unlock Personal Max-Quality mode (commercial_only=False) to exercise flagship cloud models
    manager.set_runtime_config(commercial_only=False)
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    matte_res = suite.predict_matte(img, source_sha256="photo-1")
    assert matte_res is not None
    matte, matte_id = matte_res
    assert matte_id == "cloud:birefnet-v2-4k-cloud"
    assert float(matte.mean()) > 0.99

    # Second call with same source_sha256 hits AssetMapCache (no extra network call)
    matte_cached = suite.predict_matte(img, source_sha256="photo-1")
    assert matte_cached is not None and matte_cached[1] == "cloud:birefnet-v2-4k-cloud"
    assert call_counts["matte"] == 1

    # Depth, normals, inpaint, restore, face_restore all offload seamlessly
    depth_res = suite.predict_depth(img, source_sha256="photo-1")
    assert depth_res is not None and depth_res[1] == "cloud:depth-pro-2-h-plus-cloud"
    norm_res = suite.predict_surface_normals(img, source_sha256="photo-1")
    assert norm_res is not None and norm_res[1] == "cloud:sapiens2-normal-5b-bf16-cloud"
    assert float(norm_res[0][:, :, 2].mean()) > 0.95

    inpaint_res = suite.inpaint_roi(img, np.full((64, 64), 255, dtype=np.uint8))
    assert inpaint_res is not None and inpaint_res[1] == "cloud:objectclear-cvpr26-cloud"
    assert int(inpaint_res[0][0, 0, 0]) == 180

    restore_res = suite.restore_image_tiled(img.astype(np.float32) / 255.0)
    assert restore_res is not None and restore_res[1] == "cloud:seedvr2-7b-fp16-cloud"
    face_res = suite.restore_face_crop(img)
    assert face_res is not None and face_res[1] == "cloud:osdface-cvpr25-cloud"

    # commercial_only=True selects commercial_safe da3-mono-large-cloud for depth and skips non-commercial face_restore
    manager.set_runtime_config(commercial_only=True)
    comm_depth = bridge.resolve_slot_model("depth", commercial_only=True)
    assert comm_depth is not None and comm_depth.model_id == "da3-mono-large-cloud"
    assert bridge.resolve_slot_model("face_restore", commercial_only=True) is None
    assert bridge.resolve_slot_model("restore", commercial_only=True) is not None

    # Disconnecting/failing falls back cleanly to local None (no ONNX installed) without raising
    provider.configure("", "")
    assert suite.predict_depth(img, source_sha256="photo-2") is None


def test_personal_cloud_slot_preview_rejects_whole_image_generation(tmp_path: Path) -> None:
    """The cloud preview cannot bypass local removal restrictions."""
    def fake_relight(_spec, image, _mask, _refs, _params):
        w, h = image.size
        grad = np.linspace(210, 80, w, dtype=np.uint8)[None, :, None]
        rgb = np.broadcast_to(grad, (h, w, 3)).copy()
        return SlotInferenceOutput(image=Image.fromarray(rgb, mode="RGB"), output_kind="rgb")

    worker = create_worker_app(
        auth_token=_WORKER_TOKEN,
        commercial_only=False,
        gpu_info=_make_gpu("NVIDIA RTX PRO 6000 Blackwell", 98304),
        custom_runners={"generative_relight": fake_relight},
    )
    mock_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="https://colab-preview.trycloudflare.com",
    )
    cloud = CloudComputeProvider(base_url="", token="", client=mock_client)
    local = LocalComputeProvider(model_manager=ModelManager(models_dir=tmp_path / "models"))
    app = create_app(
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

    photo = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64), (145, 125, 115)).save(photo)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 43001)) as client:
        assert client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://colab-preview.trycloudflare.com", "token": _WORKER_TOKEN},
        ).status_code == 200

        res = client.post(
            "/api/models/personal/cloud/slots/generative_relight/preview",
            json={
                "input_path": str(photo),
                "strength": 0.85,
                "prompt": "warm Rembrandt key light",
            },
        )
        assert res.status_code == 422
        assert "局部消除" in res.json()["detail"]


@pytest.mark.parametrize("token", ["", "short", "replace-with-32-byte-ingest-token", "x" * 48, "0123456789abcdef" * 3, "change-me-" + "abcdefghijklmnopqrstuvwxyz"])
def test_workers_reject_unconfigured_or_weak_credentials_before_parsing(token, monkeypatch):
    from portrait_craft.api.cloud_worker import create_cloud_worker_app

    monkeypatch.setenv("PORTRAIT_CRAFT_CLOUD_TOKEN", token)
    monkeypatch.setenv("PORTRAIT_CRAFT_WORKER_TOKEN", token)
    for app in [create_worker_app(gpu_info=_make_gpu("L4", 24576)), create_cloud_worker_app()]:
        with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as client:
            assert client.get("/v1/health").status_code == 503
            assert client.get("/v1/capabilities").status_code == 503
            assert client.post("/v1/slots/matte", content=b"broken").status_code == 503
            assert client.get("/openapi.json").status_code == 503


@pytest.mark.parametrize(("args", "new", "legacy", "expected"), [
    ([], None, None, True),
    ([], None, "0", False),
    ([], None, "1", True),
    ([], "0", "1", False),
    ([], "invalid", "0", True),
    (["--commercial-only"], "0", "0", True),
    (["--no-commercial-only"], "1", "1", False),
])
def test_worker_cli_and_self_check_license_precedence(monkeypatch, args, new, legacy, expected):
    import uvicorn
    from cloud_worker import self_check, server

    for name, value in [("PORTRAIT_CRAFT_COMMERCIAL_ONLY", new), ("CLOUD_WORKER_COMMERCIAL_ONLY", legacy)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("PORTRAIT_CRAFT_CLOUD_TOKEN", _WORKER_TOKEN)
    monkeypatch.setattr(sys, "argv", ["server", *args])
    started = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: started.append(app))
    server.main()
    with TestClient(started[0]) as client:
        auth = ("Authorization", f"Bearer {_WORKER_TOKEN}")
        assert client.get("/v1/capabilities", headers=[auth, auth]).status_code == 401
        caps = client.get("/v1/capabilities", headers=[auth]).json()
        assert caps["commercial_only"] is expected
        assert all(s["slot"] not in {"restore", "face_restore"} for s in caps["slots"])
        if expected:
            assert all(s["commercial_ok"] for s in caps["slots"])
    reports = []
    monkeypatch.setattr(self_check, "_format_report", lambda report: reports.append(report) or "")
    assert self_check.main(["--local", *args]) == 0
    assert reports[0]["commercial_only"] is expected


def test_runner_by_model_id_still_obeys_license_and_vram():
    from cloud_worker.model_registry import CLOUD_SLOT_SPECS, CloudSlotManager

    spec = next(s for s in CLOUD_SLOT_SPECS if s.slot == "face_restore")
    runners = {spec.model_id: lambda *_args: None}
    gpu = _make_gpu("G4", 98304)
    assert CloudSlotManager(gpu_info=gpu, custom_runners=runners, commercial_only=False).resolve_spec(spec.slot) == spec
    assert CloudSlotManager(gpu_info=gpu, custom_runners=runners, commercial_only=True).resolve_spec(spec.slot) is None
    small = _make_gpu("small", spec.min_vram_mb - 1)
    assert CloudSlotManager(gpu_info=small, custom_runners=runners, commercial_only=False).resolve_spec(spec.slot) is None


def test_worker_self_check_dependencies_and_colab_environment():
    from cloud_worker.self_check import REQUIRED_PACKAGES

    root = _REPO_ROOT / "cloud_worker"
    requirements = (root / "requirements.txt").read_text().lower()
    for package in REQUIRED_PACKAGES:
        dist = "pillow" if package == "PIL" else package.replace("_", "-")
        assert f"{dist}>=" in requirements.replace("[standard]", "")
    notebook = json.loads((root / "colab_launcher.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "COMMERCIAL_ONLY = True" in code
    assert code.index("os.environ['PORTRAIT_CRAFT_COMMERCIAL_ONLY']") < code.index("cloud_worker.self_check")
    assert "env['PORTRAIT_CRAFT_COMMERCIAL_ONLY']" in code
    assert "CLOUD_TOKEN = {token}" not in code
