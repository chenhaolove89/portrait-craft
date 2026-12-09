"""Tests for the remote mobile BYOC (Bring Your Own Compute) gateway."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from portrait_craft.api.app import create_app
from portrait_craft.runtime import create_container

VALID_ADMIN_TOKEN = "mobile_home_rig_secret_token_0123456789abcdef"


def _make_sample_jpeg_bytes(width: int = 320, height: int = 240) -> bytes:
    img = Image.new("RGB", (width, height), (210, 175, 150))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _build_remote_app(tmp_path: Path, *, admin_token: str | None = VALID_ADMIN_TOKEN):
    read_dir = tmp_path / "library"
    write_dir = tmp_path / "workspace"
    read_dir.mkdir(parents=True, exist_ok=True)
    write_dir.mkdir(parents=True, exist_ok=True)
    container = create_container(
        read_roots=[read_dir],
        write_roots=[write_dir],
        asset_dir=tmp_path / "luts",
        review_dir=tmp_path / "reviews",
        project_dir=tmp_path / "projects",
        jobs_db=tmp_path / "jobs.db",
    )
    app = create_app(container, review_admin_token=admin_token)
    return app, read_dir, write_dir


def test_remote_node_info_blocks_unauthenticated_lan_and_accepts_bearer_or_header(
    tmp_path: Path,
) -> None:
    app, _, _ = _build_remote_app(tmp_path)
    remote_client = TestClient(app, client=("192.168.1.88", 50000))

    denied = remote_client.get("/api/remote/node-info")
    assert denied.status_code == 403

    bearer_ok = remote_client.get(
        "/api/remote/node-info",
        headers={"Authorization": f"Bearer {VALID_ADMIN_TOKEN}"},
    )
    assert bearer_ok.status_code == 200
    body = bearer_ok.json()
    assert body["hostname"]
    assert body["version"]
    assert "gpu_name" in body
    assert "vram_total_mb" in body
    assert "effective_tier" in body
    assert body["mobile_inbox_dir"].endswith("inbox")

    header_ok = remote_client.get(
        "/api/remote/node-info",
        headers={"X-Review-Admin-Token": VALID_ADMIN_TOKEN},
    )
    assert header_ok.status_code == 200


def test_pairing_info_is_strictly_loopback_only_and_encodes_pcm1(tmp_path: Path) -> None:
    app, _, _ = _build_remote_app(tmp_path)

    # Even with a valid admin token, a non-loopback LAN client must NEVER receive pairing credentials.
    remote_client = TestClient(app, client=("192.168.1.88", 50000))
    blocked = remote_client.get(
        "/api/remote/pairing-info",
        headers={"Authorization": f"Bearer {VALID_ADMIN_TOKEN}"},
    )
    assert blocked.status_code == 403

    # Loopback client on the home workstation receives a valid PCM1 pairing code.
    local_client = TestClient(app, client=("127.0.0.1", 50000))
    ok = local_client.get("/api/remote/pairing-info")
    assert ok.status_code == 200
    payload = ok.json()
    assert payload["token_configured"] is True
    code: str = payload["pairing_code"]
    assert code.startswith("PCM1:")

    raw_b64 = code[len("PCM1:") :]
    raw_b64 += "=" * (-len(raw_b64) % 4)
    decoded = json.loads(base64.urlsafe_b64decode(raw_b64).decode("utf-8"))
    assert decoded["v"] == 1
    assert decoded["token"] == VALID_ADMIN_TOKEN
    assert isinstance(decoded["urls"], list) and len(decoded["urls"]) >= 1

    # Short or missing token must refuse to emit pairing_code.
    weak_app, _, _ = _build_remote_app(tmp_path / "weak", admin_token="short")
    weak_local = TestClient(weak_app, client=("127.0.0.1", 50000))
    weak_res = weak_local.get("/api/remote/pairing-info")
    assert weak_res.status_code == 200
    assert weak_res.json()["token_configured"] is False
    assert weak_res.json()["pairing_code"] is None


def test_mobile_upload_sanitizes_filename_and_rejects_bad_extensions(tmp_path: Path) -> None:
    app, _, write_dir = _build_remote_app(tmp_path)
    remote = TestClient(app, client=("192.168.1.88", 50000))
    headers = {"Authorization": f"Bearer {VALID_ADMIN_TOKEN}"}

    bad_ext = remote.post(
        "/api/remote/upload",
        headers=headers,
        json={"filename": "malware.exe", "data_b64": base64.b64encode(b"MZ").decode("ascii")},
    )
    assert bad_ext.status_code == 422

    jpeg_b64 = base64.b64encode(_make_sample_jpeg_bytes()).decode("ascii")
    traversal = remote.post(
        "/api/remote/upload",
        headers=headers,
        json={"filename": "../../evil/../../portrait shot.JPG", "data_b64": f"data:image/jpeg;base64,{jpeg_b64}"},
    )
    assert traversal.status_code == 200
    staged_info = traversal.json()
    staged_path = Path(staged_info["staged_path"]).resolve()
    inbox_root = (write_dir / "_mobile_remote" / "inbox").resolve()
    assert staged_path.is_relative_to(inbox_root)
    assert staged_path.is_file()
    assert ".." not in staged_path.name
    assert staged_info["is_raw"] is False


def test_mobile_end_to_end_upload_webp_preview_and_render_download(tmp_path: Path) -> None:
    app, _, _ = _build_remote_app(tmp_path)
    remote = TestClient(app, client=("192.168.1.88", 50000))
    headers = {"Authorization": f"Bearer {VALID_ADMIN_TOKEN}"}

    sample_bytes = _make_sample_jpeg_bytes(480, 360)
    upload = remote.post(
        "/api/remote/upload",
        headers=headers,
        json={
            "filename": "IMG_2026_Portrait.jpg",
            "data_b64": base64.b64encode(sample_bytes).decode("ascii"),
        },
    )
    assert upload.status_code == 200
    staged_path = upload.json()["staged_path"]

    # Request bandwidth-friendly WebP preview from the home rig.
    preview = remote.post(
        "/api/remote/preview-webp",
        headers=headers,
        json={
            "input_path": staged_path,
            "preset": "natural_family",
            "adjustments": {
                "color": {"exposure": 0.25, "contrast": 0.1},
                "vignette_amount": -15.0,
            },
            "max_edge": 360,
            "webp_quality": 80,
        },
    )
    assert preview.status_code == 200
    preview_body = preview.json()
    assert preview_body["before"].startswith("data:image/webp;base64,")
    assert preview_body["after"].startswith("data:image/webp;base64,")
    after_raw = base64.b64decode(preview_body["after"].split(",", 1)[1])
    with Image.open(BytesIO(after_raw)) as decoded_webp:
        assert decoded_webp.format == "WEBP"
        assert max(decoded_webp.size) <= 360
    assert len(preview_body["histogram_rgb"]["r"]) == 256

    # Render full-resolution export non-destructively and stream it back to mobile.
    download = remote.post(
        "/api/remote/render-download",
        headers=headers,
        json={
            "input_path": staged_path,
            "preset": "natural_family",
            "export_format": "jpg",
            "export_quality": 92,
            "create_psd": False,
            "create_proof": False,
        },
    )
    assert download.status_code == 200
    assert download.headers.get("X-Exported-Filename", "").endswith(".jpg")
    assert download.content[:2] == b"\xff\xd8"
    # Verify original uploaded file in inbox remained completely untouched.
    assert Path(staged_path).read_bytes() == sample_bytes


def test_remote_mobile_tether_start_websocket_query_token_and_stop(tmp_path: Path) -> None:
    app, read_dir, _ = _build_remote_app(tmp_path)
    watch_dir = read_dir / "zve10_hot"
    watch_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {VALID_ADMIN_TOKEN}"}

    with TestClient(app, client=("192.168.1.88", 50000)) as remote:
        started = remote.post(
            "/api/remote/tether/start",
            headers=headers,
            json={"watch_dir": str(watch_dir), "recursive": False},
        )
        assert started.status_code == 201
        session_id = started.json()["session_id"]

        try:
            # Unauthenticated remote WebSocket must be rejected with 1008.
            with pytest.raises(WebSocketDisconnect) as rejected, remote.websocket_connect(
                f"/ws/tether/{session_id}",
            ):
                pass
            assert rejected.value.code == 1008

            # Query-param admin_token allows browser/mobile WebSocket clients to subscribe.
            with remote.websocket_connect(
                f"/ws/tether/{session_id}?admin_token={VALID_ADMIN_TOKEN}",
            ) as ws:
                initial = ws.receive_json()
                assert initial["event_type"] == "session"

                # Simulate camera dropping a newly captured JPEG into the hot folder.
                (watch_dir / "DSC00001.JPG").write_bytes(_make_sample_jpeg_bytes(240, 180))

                captured_event = None
                for _ in range(5):
                    event = ws.receive_json()
                    if event.get("event_type") == "capture":
                        captured_event = event
                        break
                assert captured_event is not None
                assert captured_event["capture"]["filename"] == "DSC00001.JPG"
        finally:
            stopped = remote.delete(
                f"/api/remote/tether/sessions/{session_id}",
                headers=headers,
            )
            assert stopped.status_code == 200
            assert stopped.json()["status"] == "stopped"


def test_remote_preview_webp_supports_roi_reshape_per_face_and_repairs(tmp_path: Path) -> None:
    app, _, _ = _build_remote_app(tmp_path)
    remote = TestClient(app, client=("192.168.1.88", 50000))
    headers = {"Authorization": f"Bearer {VALID_ADMIN_TOKEN}"}

    sample_bytes = _make_sample_jpeg_bytes(640, 480)
    upload = remote.post(
        "/api/remote/upload",
        headers=headers,
        json={
            "filename": "studio_shot.jpg",
            "data_b64": base64.b64encode(sample_bytes).decode("ascii"),
        },
    )
    assert upload.status_code == 200
    staged_path = upload.json()["staged_path"]

    roi_resp = remote.post(
        "/api/remote/preview-webp",
        headers=headers,
        json={
            "input_path": staged_path,
            "preset": "studio_portrait",
            "strength_overrides": {
                "skin_smoothing": 0.42,
                "jaw_slim": 0.24,
                "allow_face_reshape": True,
            },
            "face_edits": [
                {"face_index": 0, "overrides": {"skin_smoothing": 0.5, "teeth_whitening": 0.3}},
            ],
            "adjustments": {
                "relight": {
                    "preset": "soft_fill",
                    "strength": 35,
                    "warmth": 10,
                    "shadow_lift": 15,
                    "preserve_background": 88,
                },
                "repairs": [
                    {
                        "kind": "heal",
                        "size": 0.03,
                        "feather": 0.5,
                        "flow": 0.85,
                        "points": [[0.45, 0.42], [0.47, 0.43]],
                        "engine": "auto",
                    },
                ],
            },
            "crop_rect": {"x": 0.25, "y": 0.2, "width": 0.4, "height": 0.4},
            "full_resolution_roi": True,
            "max_edge": 1024,
            "webp_quality": 85,
        },
    )
    assert roi_resp.status_code == 200
    body = roi_resp.json()
    assert body["after"].startswith("data:image/webp;base64,")
    assert body["full_resolution_roi"] is True
    assert isinstance(body["roi_box"], list) and len(body["roi_box"]) == 4
