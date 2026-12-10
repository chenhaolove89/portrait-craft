"""Real JPEG client galleries, independent responses, persistence, and access control."""

from __future__ import annotations

import hashlib
from base64 import b64decode
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.runtime import create_container

CLIENT_A = "client-a-1234567890"
CLIENT_B = "client-b-1234567890"


def _payload(source: Path, second: Path, title: str = "Summer portraits") -> dict:
    return {
        "title": title,
        "items": [
            {
                "input_path": str(source), "rating": 3,
                "recipe": {"adjustments": {"color": {"exposure": 0.5}}},
            },
            {
                "input_path": str(second), "flag": "keep",
                "recipe": {"adjustments": {"color": {"exposure": -0.5}}},
            },
        ],
    }


def _make_client(tmp_path: Path, *, token: str | None = None) -> tuple[TestClient, Path, Path]:
    sources = tmp_path / "originals"
    sources.mkdir(exist_ok=True)
    first = sources / "first.jpg"
    second = sources / "second.jpg"
    Image.new("RGB", (72, 48), (100, 100, 100)).save(first)
    Image.new("RGB", (72, 48), (120, 100, 90)).save(second)
    container = create_container(
        read_roots=[sources], write_roots=[tmp_path / "exports"],
        review_dir=tmp_path / "review-store",
    )
    return TestClient(
        create_app(container, review_admin_token=token), client=("127.0.0.1", 50000),
    ), first, second


def test_real_jpeg_previews_independent_clients_apply_revoke_and_reload(tmp_path: Path) -> None:
    client, first, second = _make_client(tmp_path)
    originals = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in [first, second]}
    reference_path = first.with_name("reference.jpg")
    Image.new("RGB", (72, 48), (35, 115, 190)).save(reference_path)
    payload = _payload(first, second)
    payload["items"][0]["recipe"]["color_match"] = {
        "reference_path": str(reference_path), "strength": 1.0, "protect_skin": False,
    }
    with client:
        created = client.post("/reviews", json=payload)
        assert created.status_code == 201, created.text
        share_url = created.json()["share_url"]
        token = share_url.rsplit("/", 1)[1]
        assert len(token) >= 40
        review_id = created.json()["review"]["review_id"]
        assert token not in (tmp_path / "review-store" / review_id / "record.json").read_text()
        gallery = client.get(f"/public/shares/{token}")
        assert gallery.status_code == 200, gallery.text
        public = gallery.json()
        assert len(public["images"]) == 2
        for forbidden in ["source_path", "recipe", "sha256", str(tmp_path)]:
            assert forbidden not in gallery.text
        for index, image in enumerate(public["images"]):
            preview = client.get(image["preview_url"])
            assert preview.status_code == 200
            assert preview.headers["content-type"] == "image/jpeg"
            assert preview.headers["cache-control"] == "no-store"
            with Image.open(BytesIO(preview.content)) as decoded:
                assert decoded.format == "JPEG"
                assert decoded.size == (image["width"], image["height"])
                actual = np.asarray(decoded, dtype=np.float32)
            reference = client.post("/edit/preview", json={
                "input_path": str([first, second][index]),
                **payload["items"][index]["recipe"],
            })
            assert reference.status_code == 200, reference.text
            with Image.open(BytesIO(b64decode(reference.json()["after"].split(",", 1)[1]))) as expected:
                # JPEG quality 89 vs 90 changes quantization, not the image recipe.
                np.testing.assert_allclose(actual, np.asarray(expected), atol=2)
        ids = [image["image_id"] for image in public["images"]]
        first_selection = {
            "client_id": CLIENT_A, "client_name": "Client A", "base_version": 0,
            "selections": [
                {"image_id": ids[0], "rating": 5, "flag": "keep", "comment": "Print this one"},
                {"image_id": ids[1], "rating": 2, "flag": "reject", "comment": "Eyes closed"},
            ],
        }
        second_selection = {
            "client_id": CLIENT_B, "client_name": "Client B", "base_version": 0,
            "selections": [{"image_id": image_id, "rating": 4, "flag": "keep"} for image_id in ids],
        }
        assert client.post(f"/public/shares/{token}/responses", json=first_selection).json()["version"] == 1
        assert client.post(f"/public/shares/{token}/responses", json=second_selection).status_code == 200
        stale = client.post(f"/public/shares/{token}/responses", json=first_selection)
        assert stale.status_code == 409
        updated = {**first_selection, "base_version": 1, "client_name": "Client A revised"}
        assert client.post(f"/public/shares/{token}/responses", json=updated).json()["version"] == 2
        own = client.get(f"/public/shares/{token}", params={"client_id": CLIENT_B}).json()
        assert own["submission"]["client_name"] == "Client B"
        assert own["submission"]["version"] == 1
        assert client.get(f"/public/shares/{token}/images/not-an-image").status_code == 404
        assert client.get("/public/shares/not-a-valid-share-token").status_code == 404

        admin = client.get(f"/reviews/{review_id}").json()
        assert len(admin["submissions"]) == 2
        assert "source_path" not in admin["images"][0]
        applied = client.post(f"/reviews/{review_id}/apply", json={"client_id": CLIENT_A})
        assert applied.status_code == 200, applied.text
        assert applied.json()["version"] == 2
        assert applied.json()["items"] == [
            {"source_path": str(first), "rating": 5, "flag": "keep", "comment": "Print this one"},
            {"source_path": str(second), "rating": 2, "flag": "reject", "comment": "Eyes closed"},
        ]

    restored_container = create_container(
        read_roots=[first.parent], write_roots=[tmp_path / "exports"],
        review_dir=tmp_path / "review-store",
    )
    with TestClient(create_app(restored_container), client=("127.0.0.1", 50000)) as restored:
        assert len(restored.get("/reviews").json()) == 1
        assert restored.get(f"/public/shares/{token}").status_code == 200
        assert restored.get(image["preview_url"]).status_code == 200
        assert restored.post(f"/reviews/{review_id}/revoke").json()["status"] == "revoked"
        assert restored.get(f"/public/shares/{token}").status_code == 410
        assert restored.get(image["preview_url"]).status_code == 410
        assert restored.post(f"/public/shares/{token}/responses", json=updated).status_code == 410
    for path, digest in originals.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_share_expiry_and_non_loopback_admin_authorization(tmp_path: Path) -> None:
    now = [datetime(2026, 12, 6, tzinfo=UTC)]
    client, first, second = _make_client(tmp_path, token="correct-admin-token")
    client.app.state.container.review_shares.clock = lambda: now[0]
    with client:
        created = client.post("/reviews", json=_payload(first, second)).json()
        token = created["share_url"].rsplit("/", 1)[1]
        review_id = created["review"]["review_id"]
        with TestClient(client.app, client=("203.0.113.20", 50000)) as remote:
            public = remote.get(f"/public/shares/{token}")
            assert public.status_code == 200
            assert remote.get(public.json()["images"][0]["preview_url"]).status_code == 200
            assert remote.get("/health").status_code == 403
            assert remote.get("/files/preview", params={"path": str(first)}).status_code == 403
            headers = {"X-Review-Admin-Token": "correct-admin-token"}
            assert remote.get("/health", headers=headers).status_code == 200
            assert remote.get(
                "/files/preview", params={"path": str(first)}, headers=headers,
            ).status_code == 200
        now[0] += timedelta(hours=169)
        assert client.get(f"/public/shares/{token}").status_code == 410
        assert client.get(f"/reviews/{review_id}").json()["status"] == "expired"
        with TestClient(client.app, client=("203.0.113.20", 50000)) as remote:
            assert remote.get("/reviews").status_code == 403
            assert remote.post(f"/reviews/{review_id}/revoke").status_code == 403
            headers = {"X-Review-Admin-Token": "wrong-token"}
            assert remote.get("/reviews", headers=headers).status_code == 403
            headers["X-Review-Admin-Token"] = "correct-admin-token"
            assert len(remote.get("/reviews", headers=headers).json()) == 1
            assert remote.post(f"/reviews/{review_id}/revoke", headers=headers).status_code == 200
        assert client.get(f"/public/shares/{token}").status_code == 410


def test_private_websockets_require_remote_admin_authorization(tmp_path: Path) -> None:
    client, _, _ = _make_client(tmp_path, token="correct-admin-token")
    with client, TestClient(client.app, client=("203.0.113.20", 50000)) as remote:
        for path in ["/ws/jobs/no-such-job", "/ws/tether/no-such-session", "/ws/agent"]:
            # Starlette raises while entering when the server rejects before accept().
            with pytest.raises(WebSocketDisconnect) as rejection, remote.websocket_connect(path):
                pass
            assert rejection.value.code == 1008
        headers = {"X-Review-Admin-Token": "correct-admin-token"}
        for path, error in [
            ("/ws/jobs/no-such-job", "Unknown job_id"),
            ("/ws/tether/no-such-session", "Unknown tether session"),
        ]:
            with remote.websocket_connect(path, headers=headers) as socket:
                assert error in socket.receive_json()["error"]


def test_share_page_is_served_from_same_origin(tmp_path: Path) -> None:
    client, first, second = _make_client(tmp_path)
    dist = tmp_path / "web-dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(
        '<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1">'
        '</head><body><div id="root"></div><script src="/assets/share.js"></script></body></html>',
        encoding="utf-8",
    )
    (dist / "assets" / "share.js").write_text("console.log('client selection');", encoding="utf-8")
    client.app.state.web_dist = dist
    with client:
        created = client.post("/reviews", json=_payload(first, second))
        share_url = created.json()["share_url"]
        page = client.get(share_url)
        assert page.status_code == 200
        assert '<div id="root"></div>' in page.text
        assert str(first.parent) not in page.text
        asset = client.get("/assets/share.js")
        assert asset.status_code == 200, asset.text
        assert client.get("/assets/luts").json() == []
        with TestClient(client.app, client=("203.0.113.20", 50000)) as remote:
            assert remote.get(share_url).status_code == 200
            assert remote.get("/assets/share.js").status_code == 200
            assert remote.get("/assets/luts").status_code == 403
        assert client.post(f"/reviews/{created.json()['review']['review_id']}/revoke").status_code == 200
        assert client.get(share_url).status_code == 410


def test_invalid_selections_do_not_create_a_submission(tmp_path: Path) -> None:
    client, first, second = _make_client(tmp_path)
    with client:
        created = client.post("/reviews", json=_payload(first, second)).json()
        token = created["share_url"].rsplit("/", 1)[1]
        images = client.get(f"/public/shares/{token}").json()["images"]
        partial = {
            "client_id": CLIENT_A, "client_name": "A", "base_version": 0,
            "selections": [{"image_id": images[0]["image_id"]}],
        }
        assert client.post(f"/public/shares/{token}/responses", json=partial).status_code == 422
        assert client.get(f"/reviews/{created['review']['review_id']}").json()["submissions"] == []
