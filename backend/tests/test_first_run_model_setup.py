"""Tests for first-run recommended pack filtering, download cancellation, and disk space info."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from portrait_craft.ai_runtime.hardware import GPUDeviceInfo, HardwareProfiler
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.api.app import create_app
from portrait_craft.runtime import create_container


def _make_ultra_manager(tmp_path: Path) -> ModelManager:
    profiler = HardwareProfiler(
        ram_probe=lambda: (65536, 48000),
        ort_probe=lambda: (True, "1.20.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _ram, _prov: GPUDeviceInfo(
            name="NVIDIA GeForce RTX 4090",
            vendor="nvidia",
            vram_total_mb=24576,
            vram_free_mb=23000,
            discrete=True,
            compute_capability="8.9",
            fp16_supported=True,
            bf16_supported=True,
            backend="cuda",
        ),
    )
    return ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=profiler,
        strict_commercial_edition=True,
    )


def test_install_recommended_pack_excludes_heavy_sdcpp_gguf_by_default(tmp_path: Path) -> None:
    mgr = _make_ultra_manager(tmp_path)
    queued_ids: list[str] = []

    def _fake_start(model_id: str, *, force: bool = False, on_installed=None):
        queued_ids.append(model_id)
        from portrait_craft.ai_runtime.manager import DownloadProgress

        return DownloadProgress(model_id=model_id, status="queued")

    with patch.object(mgr, "start_download_task", side_effect=_fake_start):
        mgr.install_recommended_pack(tier="ultra")

    assert "birefnet-hr-matting" in queued_ids
    assert "qwen-image-edit-2511-q4km" not in queued_ids
    assert "gemma-4-26b-a4b-q4km" not in queued_ids

    queued_ids.clear()
    with patch.object(mgr, "start_download_task", side_effect=_fake_start):
        mgr.install_recommended_pack(tier="ultra", include_heavy_generative=True)

    assert "qwen-image-edit-2511-q4km" in queued_ids
    assert "gemma-4-26b-a4b-q4km" not in queued_ids


def test_acceleration_status_exposes_disk_space_info(tmp_path: Path) -> None:
    mgr = _make_ultra_manager(tmp_path)
    status = mgr.acceleration_status()
    assert isinstance(status["disk_free_bytes"], int)
    assert isinstance(status["disk_total_bytes"], int)
    assert status["disk_free_bytes"] > 0
    assert status["disk_total_bytes"] >= status["disk_free_bytes"]


def test_cancel_all_downloads_preserves_partial_bytes(tmp_path: Path) -> None:
    async def _run() -> None:
        mgr = _make_ultra_manager(tmp_path)
        spec = mgr.catalog.get("birefnet-hr-matting")
        assert spec is not None
        part_path = mgr.resolve_model_path(spec).with_suffix(".onnx.part")
        part_path.parent.mkdir(parents=True, exist_ok=True)
        part_path.write_bytes(b"0" * 4096)

        gate = asyncio.Event()

        async def _slow_download(_model_id: str, *, force: bool = False):
            await gate.wait()

        with patch.object(mgr, "download_model", side_effect=_slow_download):
            mgr.start_download_task("birefnet-hr-matting")
            await asyncio.sleep(0.02)
            cancelled = mgr.cancel_all_downloads()
            await asyncio.sleep(0.02)

        assert len(cancelled) == 1
        assert cancelled[0].model_id == "birefnet-hr-matting"
        assert cancelled[0].status == "cancelled"
        assert cancelled[0].downloaded_bytes == 4096
        assert part_path.is_file()

    asyncio.run(_run())


def test_api_cancel_and_install_recommended_routes(tmp_path: Path) -> None:
    container = create_container(
        data_dir=tmp_path / "data",
        asset_dir=tmp_path / "luts",
        review_dir=tmp_path / "reviews",
        project_dir=tmp_path / "projects",
        jobs_db=tmp_path / "jobs.sqlite3",
        edition="commercial",
        server_mode="all-in-one",
    )
    app = create_app(container, require_admin_token=False)
    client = TestClient(app, client=("127.0.0.1", 50000))
    mgr = container.local_compute.model_manager

    received: dict[str, object] = {}

    def _fake_install(tier=None, *, commercial_only=None, include_heavy_generative=False, on_installed=None):
        received["tier"] = tier
        received["include_heavy_generative"] = include_heavy_generative
        return []

    with patch.object(mgr, "install_recommended_pack", side_effect=_fake_install):
        resp = client.post(
            "/api/models/install-recommended",
            json={"tier": "ultra", "include_heavy_generative": False},
        )
    assert resp.status_code == 202
    assert received == {"tier": "ultra", "include_heavy_generative": False}

    cancel_resp = client.post("/api/models/cancel", json={})
    assert cancel_resp.status_code == 200
    body = cancel_resp.json()
    assert "cancelled" in body and "tasks" in body


def test_personal_edition_defaults_to_extended_weights(tmp_path: Path) -> None:
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
    )
    assert mgr.config.commercial_only is False
    assert mgr.catalog.get("segformer-b5-face-parsing-fp16") is not None
    assert mgr.catalog.get("codeformer-fp16") is not None
    assert mgr.catalog.get("insightface-antelopev2-glintr100") is not None
