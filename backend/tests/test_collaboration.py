"""Real account, membership, authorization, and session persistence boundaries."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from portrait_craft.api.app import create_app
from portrait_craft.core.collaboration import (
    AuthenticationError,
    CollaborationStore,
    LoginRateLimitError,
)
from portrait_craft.core.collaboration_models import AccountRequest
from portrait_craft.runtime import create_container

PASSWORD = "a long test password"


def account(username: str, display_name: str) -> dict:
    return {"username": username, "display_name": display_name, "password": PASSWORD}


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def client(tmp_path: Path, *, remote: bool = True) -> TestClient:
    container = create_container(
        project_dir=tmp_path / "local-projects",
        collaboration_db=tmp_path / "collaboration" / "accounts.sqlite3",
    )
    return TestClient(
        create_app(container, review_admin_token="admin-token-must-not-bypass-accounts"),
        client=("203.0.113.40" if remote else "127.0.0.1", 50000),
    )


def bootstrap(test: TestClient) -> dict:
    with TestClient(test.app, client=("127.0.0.1", 50000)) as local:
        response = local.post("/collaboration/bootstrap", json=account("Owner.Name", "摄影师甲"))
    assert response.status_code == 201, response.text
    return response.json()


def create_account(test: TestClient, owner_token: str, username: str) -> dict:
    response = test.post(
        "/collaboration/users", headers=auth(owner_token), json=account(username, username),
    )
    assert response.status_code == 201, response.text
    return response.json()


def login(test: TestClient, username: str) -> str:
    response = test.post("/collaboration/session", json={"username": username, "password": PASSWORD})
    assert response.status_code == 200, response.text
    return response.json()["token"]


def test_collaboration_is_opt_in_and_never_uses_loopback_admin_as_identity(tmp_path: Path) -> None:
    container = create_container(project_dir=tmp_path / "local-projects")
    with TestClient(create_app(container), client=("203.0.113.40", 50000)) as test:
        assert test.get("/collaboration/status").json() == {
            "enabled": False, "needs_bootstrap": False,
        }
        assert test.post("/collaboration/bootstrap", json=account("owner", "Owner")).status_code == 503
        assert test.get("/projects").status_code == 403
    with client(tmp_path) as test:
        assert test.get("/collaboration/status").json()["needs_bootstrap"] is True
        assert test.post("/collaboration/bootstrap", json=account("owner", "Owner")).status_code == 403
        assert bootstrap(test)["user"]["is_admin"] is True
        assert test.get("/collaboration/me").status_code == 401
        assert test.get(
            "/collaboration/me", headers={"X-Review-Admin-Token": "admin-token-must-not-bypass-accounts"},
        ).status_code == 401


def test_accounts_and_bearer_sessions_survive_restart_and_logout(tmp_path: Path) -> None:
    with client(tmp_path) as test:
        session = bootstrap(test)
        token = session["token"]
        assert session["user"]["username"] == "owner.name"
        assert session["user"]["is_admin"] is True
        with TestClient(test.app, client=("127.0.0.1", 50000)) as local:
            assert local.post(
                "/collaboration/bootstrap", json=account("second", "Second"),
            ).status_code == 409
        assert test.get("/collaboration/status").json()["needs_bootstrap"] is False
        assert test.get("/collaboration/me", headers=auth(token)).status_code == 200
        assert test.post(
            "/collaboration/session", json={"username": "owner.name", "password": "wrong password"},
        ).status_code == 401
        second_token = login(test, "OWNER.NAME")
        assert second_token != token
        created = test.post(
            "/collaboration/projects", headers=auth(token), json={"name": "婚礼精修"},
        )
        assert created.status_code == 201, created.text
        project_id = created.json()["project_id"]
        assert created.json()["members"][0]["role"] == "owner"
        database = tmp_path / "collaboration" / "accounts.sqlite3"
        assert token.encode("ascii") not in database.read_bytes()
        assert PASSWORD.encode("utf-8") not in database.read_bytes()
        with sqlite3.connect(database) as connection:
            assert connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 2
            assert len(connection.execute("SELECT token_sha256 FROM sessions").fetchone()[0]) == 64

    with client(tmp_path) as restarted:
        assert restarted.get("/collaboration/me", headers=auth(token)).status_code == 200
        projects = restarted.get("/collaboration/projects", headers=auth(token))
        assert projects.status_code == 200
        assert [project["project_id"] for project in projects.json()] == [project_id]
        assert restarted.delete("/collaboration/session", headers=auth(token)).status_code == 204
        assert restarted.get("/collaboration/me", headers=auth(token)).status_code == 401
        assert restarted.get("/collaboration/me", headers=auth(second_token)).status_code == 200


def test_only_project_owner_can_manage_members_and_removed_users_lose_access(tmp_path: Path) -> None:
    with client(tmp_path) as test:
        owner_token = bootstrap(test)["token"]
        editor = create_account(test, owner_token, "editor")
        viewer = create_account(test, owner_token, "viewer")
        outsider = create_account(test, owner_token, "outsider")
        editor_token = login(test, "editor")
        viewer_token = login(test, "viewer")
        outsider_token = login(test, "outsider")
        assert test.post(
            "/collaboration/users", headers=auth(editor_token), json=account("forbidden", "Forbidden"),
        ).status_code == 403
        users_response = test.get("/collaboration/users", headers=auth(owner_token))
        assert users_response.status_code == 200
        assert "password" not in users_response.text
        assert test.get("/collaboration/users", headers=auth(viewer_token)).status_code == 403

        created = test.post(
            "/collaboration/projects", headers=auth(owner_token), json={"name": "共享项目"},
        ).json()
        project_id = created["project_id"]
        assert test.get(f"/collaboration/projects/{project_id}", headers=auth(editor_token)).status_code == 404
        for username, role in [("EDITOR", "editor"), ("viewer", "viewer")]:
            response = test.post(
                f"/collaboration/projects/{project_id}/members", headers=auth(owner_token),
                json={"username": username, "role": role},
            )
            assert response.status_code == 200, response.text
        assert test.post(
            f"/collaboration/projects/{project_id}/members", headers=auth(owner_token),
            json={"username": "editor", "role": "viewer"},
        ).status_code == 409
        assert test.post(
            f"/collaboration/projects/{project_id}/members", headers=auth(editor_token),
            json={"username": "outsider", "role": "editor"},
        ).status_code == 403
        assert test.get(f"/collaboration/projects/{project_id}", headers=auth(viewer_token)).status_code == 200
        assert test.get("/collaboration/projects", headers=auth(outsider_token)).json() == []
        assert test.patch(
            f"/collaboration/projects/{project_id}/members/{viewer['user_id']}",
            headers=auth(owner_token), json={"role": "editor"},
        ).status_code == 200
        detail = test.get(f"/collaboration/projects/{project_id}", headers=auth(owner_token)).json()
        assert detail["member_count"] == 3
        assert detail["revision"] == 4
        assert {member["username"] for member in detail["members"]} == {
            "owner.name", "editor", "viewer",
        }
        assert test.delete(
            f"/collaboration/projects/{project_id}/members/{editor['user_id']}",
            headers=auth(owner_token),
        ).status_code == 200
        assert test.get(f"/collaboration/projects/{project_id}", headers=auth(editor_token)).status_code == 404
        owner_id = detail["members"][0]["user_id"]
        assert test.delete(
            f"/collaboration/projects/{project_id}/members/{owner_id}", headers=auth(owner_token),
        ).status_code == 409
        assert outsider["user_id"] != owner_id


def test_expired_sessions_and_repeated_failed_logins_are_rejected(tmp_path: Path) -> None:
    now = datetime(2026, 12, 6, tzinfo=UTC)

    def clock() -> datetime:
        return now

    store = CollaborationStore(tmp_path / "sessions.sqlite3", session_hours=1, clock=clock)
    session = store.bootstrap(AccountRequest(**account("owner", "Owner")))
    now += timedelta(hours=2)
    with pytest.raises(AuthenticationError, match="expired"):
        store.me(session.token)
    for _ in range(5):
        with pytest.raises(AuthenticationError, match="Invalid username or password"):
            store.login("owner", "incorrect", client="203.0.113.40")
    with pytest.raises(LoginRateLimitError):
        store.login("owner", PASSWORD, client="203.0.113.40")
    renewed = store.login("owner", PASSWORD, client="127.0.0.1")
    assert store.me(renewed.token).user.username == "owner"


def shared_project(test: TestClient) -> tuple[dict[str, str], str]:
    tokens = {"owner": bootstrap(test)["token"]}
    for username in ["editor", "viewer"]:
        create_account(test, tokens["owner"], username)
        tokens[username] = login(test, username)
    project = test.post(
        "/collaboration/projects", headers=auth(tokens["owner"]), json={"name": "双人精修"},
    ).json()
    project_id = project["project_id"]
    for username in ["editor", "viewer"]:
        response = test.post(
            f"/collaboration/projects/{project_id}/members", headers=auth(tokens["owner"]),
            json={"username": username, "role": username},
        )
        assert response.status_code == 200, response.text
    return tokens, project_id


def image_update(exposure: float, *, base_revision: int = 0, source: str = "1") -> dict:
    return {
        "base_revision": base_revision,
        "filename": f"portrait-{source}.jpg",
        "source_sha256": source * 64,
        "source_size_bytes": 4096,
        "recipe": {
            "preset": "natural_family",
            "adjustments": {
                "color": {"exposure": exposure},
                "local_adjustments": [{
                    "id": "face-light",
                    "strokes": [{"mode": "paint", "size": 0.1, "points": [[0.2, 0.4]]}],
                    "adjustments": {"exposure": 0.25},
                }],
            },
        },
        "rating": 4,
        "flag": "keep",
        "comment": "保留自然肤质",
    }


def save_image(
    test: TestClient, tokens: dict[str, str], project_id: str,
    user: str, image_id: str, payload: dict,
):
    return test.put(
        f"/collaboration/projects/{project_id}/images/{image_id}",
        headers=auth(tokens[user]), json=payload,
    )


def test_two_editors_update_different_photos_and_stale_same_photo_conflicts(tmp_path: Path) -> None:
    with client(tmp_path) as test:
        tokens, project_id = shared_project(test)
        first_id, second_id = "a" * 32, "b" * 32
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(
                save_image, test, tokens, project_id, "owner", first_id, image_update(0.35),
            )
            second = executor.submit(
                save_image, test, tokens, project_id, "editor", second_id,
                image_update(-0.1, source="2"),
            )
            assert first.result().status_code == 200, first.result().text
            assert second.result().status_code == 200, second.result().text
        assert first.result().json()["image"]["updated_by"]["username"] == "owner.name"
        assert second.result().json()["image"]["updated_by"]["username"] == "editor"
        assert {first.result().json()["revision"], second.result().json()["revision"]} == {4, 5}

        stale = save_image(
            test, tokens, project_id, "editor", first_id, image_update(2.5),
        )
        assert stale.status_code == 409, stale.text
        assert stale.json()["code"] == "image.conflict"
        assert stale.json()["detail"]["current_image"]["recipe"]["adjustments"]["color"]["exposure"] == 0.35
        assert stale.json()["detail"]["current_image"]["revision"] == 1
        accepted = save_image(
            test, tokens, project_id, "editor", first_id,
            image_update(0.6, base_revision=1),
        )
        assert accepted.status_code == 200, accepted.text
        assert accepted.json()["image"]["revision"] == 2
        assert accepted.json()["image"]["updated_by"]["username"] == "editor"
        forbidden = save_image(
            test, tokens, project_id, "viewer", second_id, image_update(3.0),
        )
        assert forbidden.status_code == 403, forbidden.text
        detail = test.get(f"/collaboration/projects/{project_id}", headers=auth(tokens["viewer"]))
        assert detail.status_code == 200, detail.text
        assert detail.json()["image_count"] == 2
        images = {image["image_id"]: image for image in detail.json()["images"]}
        assert images[first_id]["recipe"]["adjustments"]["color"]["exposure"] == 0.6
        assert images[second_id]["recipe"]["adjustments"]["color"]["exposure"] == -0.1
        layer = images[first_id]["recipe"]["adjustments"]["local_adjustments"][0]
        assert layer["strokes"][0]["points"] == [[0.2, 0.4]]
        assert images[first_id]["rating"] == 4
        assert images[first_id]["comment"] == "保留自然肤质"
        assert "source_path" not in detail.text
        assert tokens["owner"] not in detail.text
        events = test.get(
            f"/collaboration/projects/{project_id}/events?after=3",
            headers=auth(tokens["viewer"]),
        ).json()
        assert [event["revision"] for event in events["events"]] == [4, 5, 6]
        assert events["has_more"] is False

    with client(tmp_path) as restarted:
        detail = restarted.get(f"/collaboration/projects/{project_id}", headers=auth(tokens["editor"]))
        assert detail.status_code == 200
        assert detail.json()["images"][0]["comment"] == "保留自然肤质"
        assert detail.json()["revision"] == 6
        replay = restarted.get(
            f"/collaboration/projects/{project_id}/events?after=4",
            headers=auth(tokens["editor"]),
        ).json()
        assert [event["revision"] for event in replay["events"]] == [5, 6]


def test_websocket_delivers_live_edits_and_replays_missed_events(tmp_path: Path) -> None:
    with client(tmp_path) as test:
        tokens, project_id = shared_project(test)
        image_id = "c" * 32
        path = f"/collaboration/ws/projects/{project_id}"
        with test.websocket_connect(path) as socket:
            socket.send_json({"type": "authenticate", "token": tokens["editor"], "after": 3})
            ready = socket.receive_json()
            assert ready == {
                "type": "ready", "project_id": project_id, "revision": 3, "resync_required": False,
            }
            saved = save_image(
                test, tokens, project_id, "owner", image_id, image_update(0.45, source="3"),
            )
            assert saved.status_code == 200, saved.text
            event = socket.receive_json()
            assert event["type"] == "project.event"
            assert event["event"]["revision"] == 4
            assert event["event"]["image"]["image_id"] == image_id
            assert event["event"]["actor"]["username"] == "owner.name"
            socket.send_json({"type": "ping"})
            assert socket.receive_json() == {"type": "pong"}

        missed = save_image(
            test, tokens, project_id, "editor", image_id,
            image_update(0.7, base_revision=1, source="3"),
        )
        assert missed.status_code == 200
        with test.websocket_connect(path) as reconnected:
            reconnected.send_json({"type": "authenticate", "token": tokens["editor"], "after": 4})
            replay = reconnected.receive_json()
            assert replay["event"]["revision"] == 5
            assert replay["event"]["image"]["recipe"]["adjustments"]["color"]["exposure"] == 0.7
            assert reconnected.receive_json()["revision"] == 5
        with test.websocket_connect(path) as rejected:
            rejected.send_json({"type": "authenticate", "token": "not-a-valid-session-token"})
            error = rejected.receive_json()
            assert error["type"] == "error"
            assert error["code"] == "authentication_failed"


def test_shared_images_validate_filenames_original_identity_and_event_pages(tmp_path: Path) -> None:
    with client(tmp_path) as test:
        tokens, project_id = shared_project(test)
        image_id = "d" * 32
        update = image_update(0.2)
        update["recipe"]["color_match"] = {"reference_path": "D:/PrivateShots/reference.jpg"}
        created = save_image(test, tokens, project_id, "owner", image_id, update)
        assert created.status_code == 201 or created.status_code == 200
        payload = image_update(0.2, base_revision=1)
        payload["filename"] = "../outside.jpg"
        assert save_image(test, tokens, project_id, "owner", image_id, payload).status_code == 422
        payload = image_update(0.2, base_revision=1, source="9")
        assert save_image(test, tokens, project_id, "owner", image_id, payload).status_code == 409
        payload = image_update(0.2, base_revision=1)
        payload["recipe"]["preset"] = "not-a-real-preset"
        assert save_image(test, tokens, project_id, "owner", image_id, payload).status_code == 422
        detail = test.get(f"/collaboration/projects/{project_id}", headers=auth(tokens["owner"])).json()
        assert detail["revision"] == 4
        assert detail["image_count"] == 1
        assert detail["images"][0]["recipe"]["color_match"] is None
        first = test.get(
            f"/collaboration/projects/{project_id}/events?limit=2", headers=auth(tokens["owner"]),
        ).json()
        assert [event["revision"] for event in first["events"]] == [1, 2]
        assert first["has_more"] is True
        second = test.get(
            f"/collaboration/projects/{project_id}/events?after=2&limit=2",
            headers=auth(tokens["owner"]),
        ).json()
        assert [event["revision"] for event in second["events"]] == [3, 4]
        assert second["events"][-1]["image"]["recipe"]["color_match"] is None
        assert second["has_more"] is False
        assert second["revision"] == 4


def test_removing_member_revokes_open_socket_and_notifies_remaining_members(tmp_path: Path) -> None:
    with client(tmp_path) as test:
        tokens, project_id = shared_project(test)
        url = f"/collaboration/projects/{project_id}"
        detail = test.get(url, headers=auth(tokens["owner"])).json()
        editor = next(member for member in detail["members"] if member["role"] == "editor")
        path = f"/collaboration/ws/projects/{project_id}"
        with test.websocket_connect(path) as editor_socket, test.websocket_connect(path) as owner_socket:
            editor_socket.send_json({"type": "authenticate", "token": tokens["editor"], "after": 3})
            owner_socket.send_json({"type": "authenticate", "token": tokens["owner"], "after": 3})
            assert editor_socket.receive_json()["type"] == "ready"
            assert owner_socket.receive_json()["type"] == "ready"
            removed = test.delete(f"{url}/members/{editor['user_id']}", headers=auth(tokens["owner"]))
            assert removed.status_code == 200
            assert editor_socket.receive_json()["code"] == "authorization_expired"
            assert editor_socket.receive()["code"] == 1008
            notice = owner_socket.receive_json()["event"]
            assert (notice["event_type"], notice["revision"]) == ("member.removed", 4)
