"""End-to-end tests for desktop write-only wireless FTP camera receiver & admin routes."""

from __future__ import annotations

import asyncio
import ftplib
import io
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.core.ftp_tether import FtpTetherReceiver
from portrait_craft.core.projects import ProjectCreateRequest, ProjectDefaultPresets
from portrait_craft.core.security import PathGuard
from portrait_craft.runtime import create_container


def _make_jpeg_bytes(color: tuple[int, int, int] = (210, 170, 150)) -> bytes:
    img = Image.new("RGB", (64, 48), color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_ftp_receiver_upload_security_and_dedup(tmp_path: Path) -> None:
    capture_dir = tmp_path / "ftp_in"
    saved_events: list[tuple[Path, str | None]] = []

    async def on_saved(path: Path, project_id: str | None) -> None:
        saved_events.append((path, project_id))

    guard = PathGuard(read_roots=[tmp_path], write_roots=[tmp_path])
    receiver = FtpTetherReceiver(
        default_capture_dir=capture_dir,
        path_guard=guard,
        on_photo_saved=on_saved,
        max_upload_bytes=16 * 1024,
    )
    assert receiver.get_status().running is False

    status = await receiver.start(
        target_dir=capture_dir,
        project_id="proj_demo",
        port=0,
        username="pc",
        password="246810",
        bind_host="127.0.0.1",
    )
    assert status.running is True
    assert status.port > 0
    jpeg_bytes = _make_jpeg_bytes()

    def _run_ftp_client_checks(port: int) -> None:
        # 1. Wrong password rejected
        with ftplib.FTP() as bad_ftp:
            bad_ftp.connect("127.0.0.1", port, timeout=5)
            with pytest.raises(ftplib.error_perm) as exc_info:
                bad_ftp.login("pc", "wrongpw")
            assert str(exc_info.value).startswith("530")

        # 2. Valid session checks
        with ftplib.FTP() as ftp:
            ftp.connect("127.0.0.1", port, timeout=5)
            ftp.login("pc", "246810")
            ftp.set_pasv(True)

            # Virtual LIST returns empty list (no host filesystem leakage)
            lines: list[str] = []
            ftp.retrlines("LIST", lines.append)
            assert lines == []

            # Write-only blocks RETR / DELE / RMD
            for forbidden in ("RETR foo.jpg", "DELE foo.jpg", "RMD sub"):
                with pytest.raises(ftplib.error_perm) as perm_err:
                    ftp.sendcmd(forbidden)
                assert str(perm_err.value).startswith("550")

            # Traversal, hidden file, and non-image extension rejected with 553
            for bad_name in ("../escape.jpg", ".hidden.jpg", "script.sh"):
                with pytest.raises(ftplib.error_perm) as name_err:
                    ftp.storbinary(f"STOR {bad_name}", io.BytesIO(jpeg_bytes))
                assert str(name_err.value).startswith("553")

            # Cross-IP PORT bounce attack rejected with 504
            with pytest.raises(ftplib.error_perm) as bounce_err:
                ftp.sendcmd("PORT 8,8,8,8,20,21")
            assert str(bounce_err.value).startswith("504")

            # Valid PASV + STOR upload succeeds twice without overwriting the first photo
            ftp.storbinary("STOR CANON_R5_0001.JPG", io.BytesIO(jpeg_bytes))
            ftp.storbinary("STOR CANON_R5_0001.JPG", io.BytesIO(jpeg_bytes))

            # Oversized upload rejected with 552
            with pytest.raises(ftplib.error_perm) as size_err:
                ftp.storbinary("STOR HUGE.JPG", io.BytesIO(b"\xff\xd8\xff" + b"0" * 20_000))
            assert str(size_err.value).startswith("552")

            ftp.quit()

    try:
        await asyncio.to_thread(_run_ftp_client_checks, status.port)
    finally:
        stopped = await receiver.stop()
        assert stopped.running is False

    # Verify both photos saved cleanly without overwrite and no leftover .part files
    files = sorted(p.name for p in capture_dir.iterdir() if p.is_file())
    assert files == ["CANON_R5_0001.JPG", "CANON_R5_0001_1.JPG"]
    assert len(saved_events) == 2
    assert all(pid == "proj_demo" for _, pid in saved_events)

    # Verify port is released after stop
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        assert probe.connect_ex(("127.0.0.1", status.port)) != 0


def test_ftp_tether_api_routes_project_auto_ingest_and_admin_guard(tmp_path: Path) -> None:
    capture_dir = tmp_path / "wireless_captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    outside_dir = tmp_path.parent / "forbidden_outside_ftp_dir"

    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path],
        project_dir=tmp_path / "projects",
        asset_dir=tmp_path / "luts",
        preset_dir=tmp_path / "presets",
        review_dir=tmp_path / "reviews",
    )

    # Create a desktop project with V2 default portrait + scene presets so incoming FTP photos
    # automatically archive into the project AND apply real editable V2 preset stack + recipe!
    all_v2 = container.preset_library.list()
    sample_portrait = next(item for item in all_v2 if item.kind == "portrait")
    sample_scene = next(item for item in all_v2 if item.kind == "scene")
    project = asyncio.run(
        container.projects.create_project(
            ProjectCreateRequest(
                project_name="无线联机棚拍项目",
                default_presets=ProjectDefaultPresets(
                    portrait_preset_id=sample_portrait.id,
                    portrait_strength=0.85,
                    scene_preset_id=sample_scene.id,
                    scene_strength=0.9,
                    legacy_preset="film_editorial",
                ),
            ),
        ),
    )

    admin_token = "desktop-secret-admin-token-at-least-32-chars"
    app = create_app(
        container=container,
        review_admin_token=admin_token,
        require_admin_token=True,
    )
    headers = {"X-Review-Admin-Token": admin_token}

    with TestClient(app) as client:
        # Missing admin token is refused (403)
        assert client.get("/tether/ftp/status").status_code == 403
        assert client.post("/tether/ftp/start", json={}).status_code == 403

        # Unknown project returns 404
        res_404 = client.post(
            "/tether/ftp/start",
            json={"project_id": "proj_missing", "port": 0},
            headers=headers,
        )
        assert res_404.status_code == 404

        # Out-of-bounds target_dir returns 403 via PathGuard
        res_403 = client.post(
            "/tether/ftp/start",
            json={"target_dir": str(outside_dir), "port": 0},
            headers=headers,
        )
        assert res_403.status_code == 403

        # Start FTP receiver bound to project
        started = client.post(
            "/tether/ftp/start",
            json={
                "target_dir": str(capture_dir),
                "project_id": project.project_id,
                "port": 0,
                "username": "pc",
                "password": "987654",
            },
            headers=headers,
        )
        assert started.status_code == 200
        body = started.json()
        assert body["running"] is True
        assert body["port"] > 0

        # Upload a real JPEG over loopback FTP
        jpeg_bytes = _make_jpeg_bytes((195, 160, 145))
        with ftplib.FTP() as ftp:
            ftp.connect("127.0.0.1", body["port"], timeout=5)
            ftp.login("pc", "987654")
            ftp.set_pasv(True)
            ftp.storbinary("STOR NIKON_Z8_001.JPG", io.BytesIO(jpeg_bytes))
            ftp.quit()

        st_after = client.get("/tether/ftp/status", headers=headers)
        assert st_after.status_code == 200
        assert st_after.json()["received_count"] == 1
        assert st_after.json()["last_filename"] == "NIKON_Z8_001.JPG"

        # Confirm photo was automatically imported into the desktop project with its V2 default preset stack!
        ws_res = client.get(f"/projects/{project.project_id}/workspace", headers=headers)
        assert ws_res.status_code == 200
        ws_photos = ws_res.json()["photos"]
        assert len(ws_photos) == 1
        imported_photo = next(iter(ws_photos.values()))
        assert imported_photo["filename"] == "NIKON_Z8_001.JPG"
        assert imported_photo["recipe"].get("preset") == "film_editorial"
        stack = imported_photo.get("preset_stack")
        assert isinstance(stack, dict)
        assert stack["portrait"]["presetId"] == sample_portrait.id
        assert stack["portrait"]["strength"] == pytest.approx(0.85)
        assert stack["scene"]["presetId"] == sample_scene.id
        assert stack["scene"]["strength"] == pytest.approx(0.9)

        stopped = client.post("/tether/ftp/stop", headers=headers)
        assert stopped.status_code == 200
        assert stopped.json()["running"] is False
