"""Private original-byte transfer, immutable identity, and object-store boundaries."""

from __future__ import annotations

import hashlib
import sqlite3
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_collaboration import (
    account,
    auth,
    client,
    create_account,
    image_update,
    login,
    save_image,
    shared_project,
)

from portrait_craft.api.app import create_app
from portrait_craft.core.collaboration import CollaborationStore
from portrait_craft.core.collaboration_models import (
    AccountRequest,
    ProjectCreateRequest,
    SharedImageUpdate,
)
from portrait_craft.core.original_storage import (
    LocalOriginalStore,
    OriginalTooLargeError,
    S3OriginalStore,
)
from portrait_craft.runtime import create_container


def test_original_storage_is_disabled_without_explicit_configuration(tmp_path: Path) -> None:
    container = create_container(project_dir=tmp_path / "projects")
    with TestClient(create_app(container)) as test:
        assert test.get("/collaboration/originals/status").json() == {
            "enabled": False, "max_original_bytes": 0,
        }


def original_client(tmp_path: Path, *, max_bytes: int = 1024 * 1024) -> TestClient:
    container = create_container(
        project_dir=tmp_path / "local-projects",
        collaboration_db=tmp_path / "collaboration" / "accounts.sqlite3",
        original_store=LocalOriginalStore(tmp_path / "private-objects"),
        max_original_bytes=max_bytes,
    )
    return TestClient(create_app(container), client=("203.0.113.40", 50000))


def jpeg_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (24, 24), (129, 82, 62)).save(output, format="JPEG")
    return output.getvalue()


def original_url(project_id: str, image_id: str) -> str:
    return f"/collaboration/projects/{project_id}/images/{image_id}/original"


def upload(test: TestClient, token: str, project_id: str, image_id: str, content: bytes):
    return test.put(
        original_url(project_id, image_id), headers=auth(token),
        params={"filename": "外 景.jpg"}, content=content,
    )


def test_original_upload_binding_download_and_member_permissions(tmp_path: Path) -> None:
    original = jpeg_bytes()
    digest = hashlib.sha256(original).hexdigest()
    image_id = "a" * 32
    with original_client(tmp_path) as test:
        tokens, project_id = shared_project(test)
        outsider = create_account(test, tokens["owner"], "outsider")
        outsider_token = login(test, outsider["username"])
        assert test.get("/collaboration/originals/status").json() == {
            "enabled": True, "max_original_bytes": 1024 * 1024,
        }
        missing_receipt = image_update(0.2)
        missing_receipt.update(source_sha256=digest, source_size_bytes=len(original))
        response = save_image(test, tokens, project_id, "owner", image_id, missing_receipt)
        assert response.status_code == 422, response.text
        assert upload(test, tokens["viewer"], project_id, image_id, original).status_code == 403
        assert test.put(
            original_url(project_id, image_id), params={"filename": "portrait.jpg"}, content=original,
        ).status_code == 401

        uploaded = upload(test, tokens["owner"], project_id, image_id, original)
        assert uploaded.status_code == 200, uploaded.text
        receipt = uploaded.json()
        assert receipt["source_sha256"] == digest
        assert receipt["source_size_bytes"] == len(original)
        assert receipt["original_available"] is False
        update = image_update(0.2)
        update.update(
            filename="外 景.jpg", source_sha256=digest, source_size_bytes=len(original),
            original_upload_id=receipt["upload_id"],
        )
        saved = save_image(test, tokens, project_id, "owner", image_id, update)
        assert saved.status_code == 200, saved.text
        assert saved.json()["image"]["original_available"] is True

        for username in ["owner", "editor", "viewer"]:
            downloaded = test.get(original_url(project_id, image_id), headers=auth(tokens[username]))
            assert downloaded.status_code == 200
            assert downloaded.content == original
            assert downloaded.headers["ETag"] == f'"{digest}"'
            assert "attachment" in downloaded.headers["Content-Disposition"]
            assert "%E5%A4%96%20%E6%99%AF.jpg" in downloaded.headers["Content-Disposition"]
            assert "private-objects" not in downloaded.text
            assert "originals/" not in downloaded.headers["Content-Disposition"]
        assert test.get(original_url(project_id, image_id)).status_code == 401
        assert test.get(
            original_url(project_id, image_id), headers=auth(outsider_token),
        ).status_code == 404
        objects = list((tmp_path / "private-objects").rglob("*"))
        files = [path for path in objects if path.is_file()]
        assert len(files) == 1
        assert files[0].read_bytes() == original

    with original_client(tmp_path) as restarted:
        detail = restarted.get(
            f"/collaboration/projects/{project_id}", headers=auth(tokens["viewer"]),
        ).json()
        assert detail["images"][0]["original_available"] is True
        assert restarted.get(
            original_url(project_id, image_id), headers=auth(tokens["viewer"]),
        ).content == original


def test_upload_identity_spoofing_cross_project_and_size_are_rejected(tmp_path: Path) -> None:
    original = jpeg_bytes()
    digest = hashlib.sha256(original).hexdigest()
    first_id, second_id = "b" * 32, "c" * 32
    with original_client(tmp_path, max_bytes=len(original)) as test:
        tokens, project_id = shared_project(test)
        other_project = test.post(
            "/collaboration/projects", headers=auth(tokens["owner"]), json={"name": "另一项目"},
        ).json()["project_id"]
        other_upload = upload(test, tokens["owner"], other_project, second_id, original).json()
        cross_project = image_update(0.1)
        cross_project.update(
            source_sha256=digest, source_size_bytes=len(original),
            original_upload_id=other_upload["upload_id"],
        )
        assert save_image(
            test, tokens, project_id, "owner", second_id, cross_project,
        ).status_code == 422

        uploaded = upload(test, tokens["owner"], project_id, first_id, original).json()
        assert upload(test, tokens["editor"], project_id, first_id, original).status_code == 409
        cross_user = image_update(0.1)
        cross_user.update(
            source_sha256=digest, source_size_bytes=len(original),
            original_upload_id=uploaded["upload_id"],
        )
        assert save_image(
            test, tokens, project_id, "editor", second_id, cross_user,
        ).status_code == 422
        forged = image_update(0.1)
        forged.update(
            source_sha256="f" * 64, source_size_bytes=len(original),
            original_upload_id=uploaded["upload_id"],
        )
        assert save_image(
            test, tokens, project_id, "owner", first_id, forged,
        ).status_code == 422
        assert test.put(
            original_url(project_id, second_id), headers=auth(tokens["owner"]),
            params={"filename": "../outside.jpg"}, content=original,
        ).status_code == 422
        assert not (tmp_path / "outside.jpg").exists()
        assert upload(test, tokens["owner"], project_id, second_id, original + b"x").status_code == 413
        streamed = test.put(
            original_url(project_id, second_id),
            headers={**auth(tokens["owner"]), "Content-Length": "1"},
            params={"filename": "portrait.jpg"}, content=original + b"x",
        )
        assert streamed.status_code == 413, streamed.text

        repeated = upload(test, tokens["owner"], project_id, first_id, original)
        assert repeated.status_code == 200
        assert repeated.json()["upload_id"] == uploaded["upload_id"]
        changed = upload(test, tokens["owner"], project_id, first_id, original + b"different")
        assert changed.status_code == 413
        staged = list((tmp_path / "private-objects" / "originals" / project_id / first_id).iterdir())
        assert len(staged) == 1
        assert staged[0].read_bytes() == original


def test_bound_original_cannot_be_replaced_and_upload_event_is_live(tmp_path: Path) -> None:
    original = jpeg_bytes()
    digest = hashlib.sha256(original).hexdigest()
    image_id = "d" * 32
    with original_client(tmp_path, max_bytes=len(original) + 100) as test:
        tokens, project_id = shared_project(test)
        receipt = upload(test, tokens["owner"], project_id, image_id, original).json()
        update = image_update(0.2)
        update.update(
            source_sha256=digest, source_size_bytes=len(original),
            original_upload_id=receipt["upload_id"],
        )
        assert save_image(test, tokens, project_id, "owner", image_id, update).status_code == 200
        with test.websocket_connect(f"/collaboration/ws/projects/{project_id}") as socket:
            socket.send_json({"type": "authenticate", "token": tokens["editor"], "after": 4})
            assert socket.receive_json()["type"] == "ready"
            second_image = jpeg_bytes() + b"metadata"
            second = upload(test, tokens["editor"], project_id, "e" * 32, second_image)
            assert second.status_code == 200
            second_receipt = second.json()
            other_update = image_update(0.1)
            other_update.update(
                source_sha256=second_receipt["source_sha256"],
                source_size_bytes=second_receipt["source_size_bytes"],
                original_upload_id=second_receipt["upload_id"],
            )
            assert save_image(
                test, tokens, project_id, "editor", "e" * 32, other_update,
            ).status_code == 200
            assert socket.receive_json()["type"] == "project.event"

        replacement = upload(test, tokens["owner"], project_id, image_id, original + b"metadata")
        assert replacement.status_code == 409
        assert test.get(original_url(project_id, image_id), headers=auth(tokens["owner"])).content == original
        update.update(base_revision=1, original_upload_id="f" * 32)
        assert save_image(test, tokens, project_id, "owner", image_id, update).status_code == 422
        assert (tmp_path / "private-objects" / "originals" / project_id / image_id / receipt["upload_id"]).read_bytes() == original


def test_attach_verified_original_to_existing_photo_by_bytes(tmp_path: Path) -> None:
    original = jpeg_bytes()
    existing_id = "a" * 32
    with client(tmp_path) as test:
        tokens, project_id = shared_project(test)
        payload = image_update(0.7)
        payload.update(
            source_sha256=hashlib.sha256(original).hexdigest(),
            source_size_bytes=len(original),
        )
        assert save_image(test, tokens, project_id, "owner", existing_id, payload).status_code == 200

    with original_client(tmp_path) as test:
        def attach(proposed_id: str, member: str):
            return test.put(
                original_url(project_id, proposed_id),
                params={"filename": "外 景.jpg", "match_existing": True},
                headers=auth(tokens[member]), content=original,
            )

        assert attach("b" * 32, "viewer").status_code == 403
        attached = attach("b" * 32, "editor")
        assert attached.status_code == 200, attached.text
        receipt = attached.json()
        assert receipt["image_id"] == existing_id
        assert receipt["original_available"] is True
        assert attach("c" * 32, "owner").json() == receipt
        assert test.get(original_url(project_id, existing_id), headers=auth(tokens["viewer"])).content == original
        detail = test.get(f"/collaboration/projects/{project_id}", headers=auth(tokens["owner"])).json()
        assert detail["image_count"] == 1
        assert detail["images"][0]["recipe"]["adjustments"]["color"]["exposure"] == 0.7
        files = [path for path in (tmp_path / "private-objects").rglob("*") if path.is_file()]
        assert len(files) == 1


class FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.content_types: list[str] = []

    def upload_fileobj(self, stream, bucket: str, key: str, ExtraArgs: dict) -> None:  # noqa: N803
        while chunk := stream.read(7):
            self.objects.setdefault((bucket, key), b"")
            self.objects[(bucket, key)] += chunk
        self.content_types.append(ExtraArgs["ContentType"])

    def get_object(self, *, Bucket: str, Key: str):  # noqa: N803
        return {"Body": BytesIO(self.objects[(Bucket, Key)])}

    def delete_object(self, *, Bucket: str, Key: str) -> None:  # noqa: N803
        self.objects.pop((Bucket, Key), None)


def test_s3_protocol_streams_hashes_and_deletes_without_a_cloud_claim() -> None:
    client = FakeS3Client()
    store = S3OriginalStore("private-test-bucket", prefix="craft", client=client)
    content = jpeg_bytes()
    stored = store.put("originals/project/photo/upload", BytesIO(content), max_bytes=len(content))
    assert stored.size == len(content)
    assert stored.sha256 == hashlib.sha256(content).hexdigest()
    assert client.objects[("private-test-bucket", "craft/originals/project/photo/upload")] == content
    assert client.content_types == ["application/octet-stream"]
    with store.get(stored.key) as stream:
        assert stream.read() == content
    store.delete(stored.key)
    assert client.objects == {}
    with pytest.raises(ValueError, match="HTTPS"):
        S3OriginalStore("bucket", endpoint_url="http://objects.example.com", client=client)
    for key in ["../outside", "originals/./upload", "/absolute"]:
        with pytest.raises(ValueError):
            store.put(key, BytesIO(content), max_bytes=len(content))


def test_local_storage_enforces_actual_limit_and_cleans_temporary_files(tmp_path: Path) -> None:
    store = LocalOriginalStore(tmp_path / "objects")
    with pytest.raises(OriginalTooLargeError):
        store.put("originals/project/photo/upload", BytesIO(b"123456"), max_bytes=5)
    assert list((tmp_path / "objects").rglob("*.*")) == []
    for key in ["..", "a//b", "a\\b"]:
        with pytest.raises(ValueError):
            store.get(key)


def test_version_two_database_migrates_without_losing_edits_or_events(tmp_path: Path) -> None:
    database = tmp_path / "accounts.sqlite3"
    store = CollaborationStore(database)
    session = store.bootstrap(AccountRequest(**account("owner", "Owner")))
    project = store.create_project(session.token, ProjectCreateRequest(name="旧项目"))
    original = jpeg_bytes()
    payload = image_update(0.65)
    payload.update(source_sha256=hashlib.sha256(original).hexdigest(), source_size_bytes=len(original))
    update = SharedImageUpdate.model_validate(payload)
    saved = store.save_image(session.token, project.project_id, "a" * 32, update)
    assert saved.image is not None

    with sqlite3.connect(database) as connection:
        connection.execute("ALTER TABLE shared_images RENAME TO shared_images_v3")
        connection.execute("""
            CREATE TABLE shared_images (
                project_id TEXT NOT NULL REFERENCES shared_projects(project_id) ON DELETE CASCADE,
                image_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                source_size_bytes INTEGER NOT NULL,
                recipe TEXT NOT NULL,
                rating INTEGER NOT NULL,
                flag TEXT NOT NULL CHECK (flag IN ('none', 'keep', 'reject')),
                comment TEXT NOT NULL,
                revision INTEGER NOT NULL,
                updated_by TEXT NOT NULL REFERENCES users(user_id),
                updated_at TEXT NOT NULL,
                PRIMARY KEY (project_id, image_id)
            )
        """)
        connection.execute("""
            INSERT INTO shared_images SELECT project_id, image_id, filename, source_sha256,
            source_size_bytes, recipe, rating, flag, comment, revision, updated_by, updated_at
            FROM shared_images_v3
        """)
        connection.execute("DROP TABLE shared_images_v3")
        connection.execute("DROP TABLE original_uploads")
        connection.execute("PRAGMA user_version = 2")

    migrated = CollaborationStore(database, original_store=LocalOriginalStore(tmp_path / "objects"))
    detail = migrated.project(session.token, project.project_id)
    assert detail.images[0].recipe.adjustments.color.exposure == 0.65
    assert detail.images[0].original_available is False
    assert migrated.events(session.token, project.project_id).events[-1].image == saved.image
    receipt, event = migrated.upload_original(
        session.token, project.project_id, "a" * 32, "portrait.jpg", BytesIO(original),
    )
    assert receipt.original_available is True
    assert event is not None and event.event_type == "original.uploaded"
    with migrated.download_original(session.token, project.project_id, "a" * 32).stream as stream:
        assert stream.read() == original



def test_serve_configures_private_storage_and_rejects_ambiguous_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rich.text import Text
    from typer.testing import CliRunner

    from portrait_craft.cli.main import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FORCE_COLOR", "1")
    captured = []
    monkeypatch.setattr(
        "portrait_craft.cli.main.uvicorn.run", lambda app, **_: captured.append(app),
    )
    runner = CliRunner()
    configured = runner.invoke(app, [
        "serve", "--collaboration-db", str(tmp_path / "accounts.sqlite3"),
        "--object-dir", str(tmp_path / "objects"), "--max-original-bytes", "12345",
        "--asset-dir", str(tmp_path / "luts"),
    ])
    assert configured.exit_code == 0, configured.output
    assert len(captured) == 1
    service = captured[0].state.container.collaboration
    assert isinstance(service.original_store, LocalOriginalStore)
    assert service.original_status().max_original_bytes == 12345
    conflict = runner.invoke(app, [
        "serve", "--object-dir", str(tmp_path / "objects"), "--object-s3-bucket", "bucket",
    ])
    assert conflict.exit_code != 0
    assert "not both" in Text.from_ansi(conflict.output).plain
    missing = runner.invoke(app, ["serve", "--object-dir", str(tmp_path / "objects")])
    assert missing.exit_code != 0
    assert "requires --collaboration-db" in Text.from_ansi(missing.output).plain
