"""Tests for Phase 2 Cloud Slot Offload client, standalone cloud_worker server, and Colab launcher."""

from __future__ import annotations

import json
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
    token = "colab-ultra-secret-token-32-bytes"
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
        caps = await provider.fetch_capabilities(force=True)
        assert caps.cloud_tier == "cloud_flagship"
        assert caps.tier_code == "T6"
        assert caps.resident_mode is True
        slot_ids = {s.model_id for s in caps.slots}
        assert "minimax-h3-image-33b-cloud" in slot_ids
        assert "sapiens2-seg-5b-bf16-cloud" in slot_ids
        assert "birefnet-v2-4k-cloud" in slot_ids
        assert "seedvr2-7b-fp16-cloud" in slot_ids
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
            await bad_provider.fetch_capabilities(force=True)


def test_cloud_worker_vram_tiering_and_commercial_only_filter() -> None:
    # Colab A100 40GB -> T5 Cloud Studio (excludes 76GB+ MiniMax H3, includes Sapiens2-5B & SeedVR2-7B)
    worker_a100_40g = create_worker_app(
        auth_token="",
        commercial_only=False,
        gpu_info=_make_gpu("NVIDIA A100-SXM4-40GB", 40960),
    )
    with TestClient(worker_a100_40g) as client:
        caps = client.get("/v1/capabilities").json()
        assert caps["cloud_tier"] == "cloud_studio"
        assert caps["tier_code"] == "T5"
        assert caps["resident_mode"] is False
        ids = {s["model_id"] for s in caps["slots"]}
        assert "sapiens2-seg-5b-bf16-cloud" in ids
        assert "seedvr2-7b-fp16-cloud" in ids
        assert "minimax-h3-image-33b-cloud" not in ids

    # Colab L4 24GB -> T4 Ultra (excludes 36GB+ models, includes 1B Sapiens2, ObjectClear, OSDFace, Depth Pro 2)
    worker_l4 = create_worker_app(
        auth_token="",
        commercial_only=False,
        gpu_info=_make_gpu("NVIDIA L4", 24576),
    )
    with TestClient(worker_l4) as client:
        caps = client.get("/v1/capabilities").json()
        assert caps["cloud_tier"] == "ultra"
        assert caps["tier_code"] == "T4"
        ids = {s["model_id"] for s in caps["slots"]}
        assert "sapiens2-seg-1b-bf16-cloud" in ids
        assert "objectclear-cvpr26-cloud" in ids
        assert "osdface-cvpr25-cloud" in ids
        assert "sapiens2-seg-5b-bf16-cloud" not in ids

    # --commercial-only mode on 96GB G4 strictly serves ONLY commercial_safe (Apache-2.0 / MIT)
    worker_comm = create_worker_app(
        auth_token="",
        commercial_only=True,
        gpu_info=_make_gpu("NVIDIA RTX PRO 6000 Blackwell", 98304),
    )
    with TestClient(worker_comm) as client:
        caps = client.get("/v1/capabilities").json()
        assert caps["commercial_only"] is True
        assert all(s["license_tier"] == "commercial_safe" and s["commercial_ok"] for s in caps["slots"])
        ids = {s["model_id"] for s in caps["slots"]}
        assert "seedvr2-7b-fp16-cloud" in ids
        assert "qwen-image-edit-2511-bf16-cloud" in ids
        assert "moge3-vitg-cloud" in ids
        assert "objectclear-cvpr26-cloud" not in ids
        assert "depth-pro-2-h-plus-cloud" not in ids


def test_personal_cloud_api_config_and_url_security(tmp_path: Path) -> None:
    worker = create_worker_app(
        auth_token="my-cloud-token",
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
            json={"base_url": "https://colab-demo.trycloudflare.com", "token": "my-cloud-token"},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["configured"] is True
        assert body["status"] == "ready"
        assert body["has_token"] is True
        assert "my-cloud-token" not in json.dumps(body)  # Never leaks secret token back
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
