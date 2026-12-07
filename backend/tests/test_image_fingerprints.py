"""Private local-original hashing used to match collaborative recipes."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.runtime import create_container


def test_image_fingerprints_hash_real_jpeg_bytes_and_deduplicate_paths(tmp_path: Path) -> None:
    originals = tmp_path / "originals"
    originals.mkdir()
    photo = originals / "Portrait.JPG"
    Image.new("RGB", (72, 48), (150, 100, 80)).save(photo, format="JPEG")
    container = create_container(read_roots=[originals], write_roots=[tmp_path / "exports"])
    with TestClient(
        create_app(container, review_admin_token="private-token"),
        client=("127.0.0.1", 50000),
    ) as client:
        response = client.post(
            "/images/fingerprints", json={"paths": [str(photo), str(photo)]},
        )
        assert response.status_code == 200, response.text
        assert response.json() == [{
            "source_path": str(photo.resolve()),
            "filename": photo.name,
            "source_size_bytes": photo.stat().st_size,
            "source_sha256": hashlib.sha256(photo.read_bytes()).hexdigest(),
        }]
        unsupported = originals / "notes.txt"
        unsupported.write_text("not a photo", encoding="utf-8")
        assert client.post(
            "/images/fingerprints", json={"paths": [str(unsupported)]},
        ).status_code == 422
        outside = tmp_path / "outside.jpg"
        Image.new("RGB", (8, 8)).save(outside)
        denied = client.post("/images/fingerprints", json={"paths": [str(outside)]})
        assert denied.status_code == 403
        assert client.post("/images/fingerprints", json={"paths": []}).status_code == 422
        assert client.post("/images/fingerprints", json={"paths": [str(photo)] * 2001}).status_code == 422


def test_remote_fingerprints_require_the_private_admin_token(tmp_path: Path) -> None:
    photo = tmp_path / "portrait.jpg"
    Image.new("RGB", (8, 8)).save(photo)
    app = create_app(
        create_container(read_roots=[tmp_path]), review_admin_token="private-token",
    )
    with TestClient(app, client=("203.0.113.40", 50000)) as remote:
        assert remote.post("/images/fingerprints", json={"paths": [str(photo)]}).status_code == 403
        assert remote.post(
            "/images/fingerprints", headers={"X-Review-Admin-Token": "private-token"},
            json={"paths": [str(photo)]},
        ).status_code == 200
