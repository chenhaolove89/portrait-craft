"""Cold-process regression tests for the desktop engine's startup path."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from portrait_craft import sidecar_main


def test_sidecar_listens_and_serves_fast_health_before_loading_mediapipe(tmp_path: Path) -> None:
    # Other tests import MediaPipe at collection time. Run the real entry point
    # in a fresh interpreter, with uvicorn choosing an unused loopback port.
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        env={
            **os.environ,
            "PORTRAIT_CRAFT_DATA_DIR": str(tmp_path),
            "PORTRAIT_CRAFT_MODELS_DIR": str(tmp_path / "models"),
            "MPLCONFIGDIR": str(tmp_path / "empty-cache"),
        },
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "app wired in " in result.stderr
    assert "fast health ok" in result.stdout


def _probe_sidecar() -> None:
    import httpx
    import uvicorn

    def check_modules() -> None:
        unexpected = {"mediapipe", "matplotlib"} & {name.partition(".")[0] for name in sys.modules}
        assert not unexpected, unexpected

    startup = uvicorn.Server.startup

    async def probe(server: uvicorn.Server, sockets=None) -> None:
        check_modules()
        await startup(server, sockets=sockets)
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(trust_env=False, timeout=15) as client:
            response = await client.get(f"http://127.0.0.1:{port}/health?fast=1")
        response.raise_for_status()
        report = response.json()
        assert report["status"] == "ok"
        assert report["compute"]["local"]["mediapipe_version"]
        assert report["compute"]["local"]["status"] == "ready"
        check_modules()
        print("fast health ok")
        server.should_exit = True

    uvicorn.Server.startup = probe
    raise SystemExit(sidecar_main.main(["--data-dir", sys.argv[1], "--port", "0"]))


def test_frozen_cache_is_writable_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    os.environ.pop("MPLCONFIGDIR", None)
    os.environ.pop("MPLBACKEND", None)
    cache = tmp_path / "cache" / "matplotlib"
    sidecar_main._configure_matplotlib(tmp_path)
    assert Path(os.environ["MPLCONFIGDIR"]) == cache
    assert os.environ["MPLBACKEND"] == "Agg"
    (cache / "font-index").write_text("saved")
    del os.environ["MPLCONFIGDIR"]
    sidecar_main._configure_matplotlib(tmp_path)
    assert (Path(os.environ["MPLCONFIGDIR"]) / "font-index").read_text() == "saved"


def test_frozen_cache_respects_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "custom"))
    monkeypatch.setenv("MPLBACKEND", "svg")
    sidecar_main._configure_matplotlib(tmp_path)
    assert os.environ["MPLCONFIGDIR"] == str(tmp_path / "custom")
    assert os.environ["MPLBACKEND"] == "svg"
    assert not (tmp_path / "cache").exists()


def test_editor_contours_match_the_pinned_mediapipe() -> None:
    from mediapipe.python.solutions import face_mesh, face_mesh_connections

    from portrait_craft.retouch import face_mesh_connections as contours

    assert contours.FACEMESH_NUM_LANDMARKS == face_mesh.FACEMESH_NUM_LANDMARKS
    for name, edges in vars(contours).items():
        if name.startswith("FACEMESH_") and isinstance(edges, frozenset):
            assert edges == getattr(face_mesh_connections, name), name


if __name__ == "__main__":
    _probe_sidecar()
