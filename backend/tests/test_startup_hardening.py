"""Regression tests for non-blocking sidecar startup, CUDA extraction resilience, and fast /health."""

from __future__ import annotations

import asyncio
import io
import lzma
import os
import zipfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from portrait_craft import sidecar_main
from portrait_craft.ai_runtime import cuda_loader
from portrait_craft.api.app import create_app
from portrait_craft.runtime import create_container


def _make_fake_cuda_archive(archive_path: Path) -> None:
    payload = lzma.compress(b"FAKE_CUDA_DLL_PAYLOAD" * 64, format=lzma.FORMAT_XZ)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("cublas/bin/cublas64_12.dll.xz", payload)


def test_cuda_loader_defers_archive_extraction_during_startup_probe_and_recovers_from_os_replace_lock(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    archive = tmp_path / "cuda-runtime.zip"
    _make_fake_cuda_archive(archive)
    data_dir = tmp_path / "app_data"

    monkeypatch.setenv("PORTRAIT_CRAFT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("PORTRAIT_CRAFT_CUDA_ARCHIVE", str(archive))
    monkeypatch.setattr(cuda_loader, "_PRELOADED", False)
    monkeypatch.setattr(cuda_loader, "_BG_WARMUP_STARTED", False)
    monkeypatch.setattr(cuda_loader, "_DISCOVERED_DIRS", [])

    # 1. Startup probe (`extract_archive=False`) MUST NOT block extracting an uncached archive
    #    and MUST NOT permanently latch `_PRELOADED = True`.
    discovered_fast = cuda_loader.preload_nvidia_cuda_runtime(extract_archive=False)
    assert cuda_loader._PRELOADED is False
    assert not any("cuda-runtime" in d for d in discovered_fast)
    assert not (data_dir / "cuda-runtime").exists()

    # 2. Simulate Windows Defender holding a lock on staging_dir during `os.replace(staging, target)`.
    real_replace = os.replace
    real_sleep = cuda_loader.time.sleep
    monkeypatch.setattr(cuda_loader.time, "sleep", lambda _s: None)

    def _blocked_dir_replace(src: Any, dst: Any) -> None:
        if Path(src).is_dir():
            raise PermissionError("Simulated Windows Defender lock on staging dir")
        real_replace(src, dst)

    monkeypatch.setattr(cuda_loader.os, "replace", _blocked_dir_replace)

    discovered_full = cuda_loader.preload_nvidia_cuda_runtime(extract_archive=True)
    assert cuda_loader._PRELOADED is True
    assert any("cublas" in d for d in discovered_full)

    # Restore sleep/replace and verify subsequent startup probe sees the `.ready` cache immediately.
    monkeypatch.setattr(cuda_loader.time, "sleep", real_sleep)
    monkeypatch.setattr(cuda_loader.os, "replace", real_replace)
    monkeypatch.setattr(cuda_loader, "_PRELOADED", False)
    monkeypatch.setattr(cuda_loader, "_DISCOVERED_DIRS", [])

    discovered_cached = cuda_loader.preload_nvidia_cuda_runtime(extract_archive=False)
    assert cuda_loader._PRELOADED is True
    assert any("cublas" in d for d in discovered_cached)


def test_cuda_loader_skips_archive_when_no_nvidia_driver_present(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    archive = tmp_path / "cuda-runtime.zip"
    _make_fake_cuda_archive(archive)
    data_dir = tmp_path / "no_gpu_data"

    monkeypatch.setenv("PORTRAIT_CRAFT_DATA_DIR", str(data_dir))
    monkeypatch.delenv("PORTRAIT_CRAFT_CUDA_ARCHIVE", raising=False)
    monkeypatch.setattr(cuda_loader, "_candidate_cuda_archives", lambda: [archive])
    monkeypatch.setattr(cuda_loader, "_has_nvidia_gpu_driver", lambda: False)
    monkeypatch.setattr(cuda_loader, "_PRELOADED", False)
    monkeypatch.setattr(cuda_loader, "_DISCOVERED_DIRS", [])

    cuda_loader.preload_nvidia_cuda_runtime(extract_archive=True)
    assert not (data_dir / "cuda-runtime").exists()


def test_health_fast_mode_skips_cli_subprocesses_and_cloud_network_probes(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    container = create_container(
        data_dir=tmp_path / "data",
        read_roots=[tmp_path],
        write_roots=[tmp_path],
    )
    called: list[str] = []

    async def _fail_if_called(name: str) -> dict[str, Any]:
        called.append(name)
        return {"tool": name, "available": False}

    monkeypatch.setattr(container.photocraft, "doctor", lambda: _fail_if_called("photocraft"))
    monkeypatch.setattr(container.darktable, "doctor", lambda: _fail_if_called("darktable"))
    monkeypatch.setattr(container.cloud_compute, "healthcheck", lambda: _fail_if_called("cloud"))

    app = create_app(container=container, require_admin_token=False)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.get("/health?fast=1")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["tools"]["rawpy"]["tool"] == "rawpy"
        assert body["compute"]["local"]["status"] in {"ready", "unavailable"}
        assert called == []


def test_health_full_mode_bounds_hanging_cloud_probe(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    container = create_container(
        data_dir=tmp_path / "data",
        read_roots=[tmp_path],
        write_roots=[tmp_path],
    )

    async def _slow_cloud() -> dict[str, Any]:
        await asyncio.sleep(10.0)
        return {"status": "ready"}

    monkeypatch.setattr(container.cloud_compute, "healthcheck", _slow_cloud)

    orig_wait_for = asyncio.wait_for

    async def _short_wait_for(coro: Any, timeout: float | None = None) -> Any:
        return await orig_wait_for(coro, timeout=0.05)

    monkeypatch.setattr("portrait_craft.api.app.asyncio.wait_for", _short_wait_for)

    app = create_app(container=container, require_admin_token=False)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["compute"]["cloud"]["status"] == "timeout"


def test_sidecar_main_logs_fatal_boot_exception_to_stderr_and_exits_nonzero(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    buf = io.StringIO()
    monkeypatch.setattr(sidecar_main.sys, "stderr", buf)

    def _boom(**_kwargs: Any) -> Any:
        raise RuntimeError("simulated port 8765 bind failure")

    monkeypatch.setattr("portrait_craft.runtime.create_container", _boom)

    rc = sidecar_main.main(["--data-dir", str(tmp_path / "crash_data"), "--port", "18765"])
    assert rc == 1
    logged = buf.getvalue()
    assert "fatal startup error: RuntimeError: simulated port 8765 bind failure" in logged
    assert "Traceback" in logged
