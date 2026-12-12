"""Immutable project recipes, culling, dependency checks, and restart recovery."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.runtime import create_container

IDENTITY_CUBE = """TITLE \"Project identity\"
LUT_3D_SIZE 2
0 0 0
1 0 0
0 1 0
1 1 0
0 0 1
1 0 1
0 1 1
1 1 1
"""


def _client(tmp_path: Path) -> tuple[TestClient, Path, Path, Path]:
    originals = tmp_path / "originals"
    originals.mkdir()
    first = originals / "first.jpg"
    second = originals / "second.jpg"
    Image.new("RGB", (72, 48), (140, 100, 90)).save(first)
    Image.new("RGB", (72, 48), (100, 120, 140)).save(second)
    container = create_container(
        read_roots=[originals],
        write_roots=[tmp_path / "exports"],
        asset_dir=tmp_path / "luts",
        project_dir=tmp_path / "project-store",
    )
    client = TestClient(
        create_app(container, review_admin_token="project-test-token"),
        client=("127.0.0.1", 50000),
    )
    return client, originals, first, second


def _payload(first: Path, second: Path, *, exposure: float = 0.7, note: str = "Initial grade") -> dict:
    return {
        "project_name": "Summer project",
        "note": note,
        "input_dir": str(first.parent),
        "output_dir": str(first.parent.parent / "exports"),
        "selected_path": str(first),
        "images": [
            {
                "source_path": str(first),
                "rating": 5,
                "flag": "keep",
                "color_label": "red",
                "comment": "Keep the natural skin texture.",
                "recipe": {
                    "preset": "natural_family",
                    "adjustments": {
                        "color": {"exposure": exposure},
                        "local_adjustments": [{
                            "id": "face-light",
                            "strokes": [{
                                "mode": "paint", "size": 0.2, "feather": 0.4, "flow": 0.6,
                                "points": [[0.25, 0.25], [0.5, 0.5]],
                            }],
                            "adjustments": {"exposure": 0.35},
                        }],
                    },
                },
            },
            {
                "source_path": str(second),
                "flag": "reject",
                "color_label": "purple",
                "comment": "Eyes closed",
                "recipe": {"adjustments": {"color": {"exposure": -0.25}}},
            },
        ],
    }


def test_project_snapshots_are_immutable_and_survive_a_restart(tmp_path: Path) -> None:
    client, originals, first, second = _client(tmp_path)
    original_bytes = {path: path.read_bytes() for path in (first, second)}
    with client:
        initial = _payload(first, second)
        initial["images"][0]["edited"] = True
        initial["images"][1]["edited"] = False
        created = client.post("/projects/snapshots", json=initial)
        assert created.status_code == 201, created.text
        first_result = created.json()
        project_id = first_result["project"]["project_id"]
        version_id = first_result["snapshot"]["version_id"]
        project_path = tmp_path / "project-store" / project_id
        stored = (project_path / "versions" / f"{version_id}.json").read_bytes()
        payload = _payload(first, second, exposure=1.2, note="Second grade")
        payload["images"][0]["rating"] = 2
        revised = client.post("/projects/snapshots", json=payload)
        assert revised.status_code == 201, revised.text
        assert revised.json()["snapshot"]["version"] == 2
        assert revised.json()["snapshot"]["version_id"] != version_id
        assert (project_path / "versions" / f"{version_id}.json").read_bytes() == stored

        projects = client.get("/projects")
        assert projects.status_code == 200
        assert [version["version"] for version in projects.json()[0]["versions"]] == [2, 1]
        assert "recipe" not in projects.text
        restored = client.post(f"/projects/{project_id}/versions/{version_id}/restore")
        assert restored.status_code == 200, restored.text
        plan = restored.json()
        assert plan["can_restore"] is True
        assert plan["issues"] == []
        assert plan["snapshot"]["selected_path"] == str(first)
        assert plan["snapshot"]["images"][0]["recipe"]["adjustments"]["color"]["exposure"] == 0.7
        layer = plan["snapshot"]["images"][0]["recipe"]["adjustments"]["local_adjustments"][0]
        assert layer["strokes"][0]["points"] == [[0.25, 0.25], [0.5, 0.5]]
        assert plan["snapshot"]["images"][0]["rating"] == 5
        assert plan["snapshot"]["images"][0]["color_label"] == "red"
        assert plan["snapshot"]["images"][0]["comment"] == "Keep the natural skin texture."
        assert plan["snapshot"]["images"][1]["flag"] == "reject"
        assert plan["snapshot"]["images"][1]["color_label"] == "purple"
        assert all(check["status"] == "unchanged" for check in plan["checks"])
        assert client.post("/projects/missing/versions/missing/restore").status_code == 404
        with TestClient(client.app, client=("203.0.113.20", 50000)) as remote:
            assert remote.get("/projects").status_code == 403
            headers = {"X-Review-Admin-Token": "project-test-token"}
            assert remote.get("/projects", headers=headers).status_code == 200

    restored_container = create_container(
        read_roots=[originals],
        write_roots=[tmp_path / "exports"],
        asset_dir=tmp_path / "luts",
        project_dir=tmp_path / "project-store",
    )
    with TestClient(
        create_app(restored_container), client=("127.0.0.1", 50000),
    ) as restarted:
        assert len(restarted.get("/projects").json()) == 1
        response = restarted.post(f"/projects/{project_id}/versions/{version_id}/restore")
        assert response.status_code == 200
        assert response.json()["snapshot"]["note"] == "Initial grade"
        assert [img["edited"] for img in response.json()["snapshot"]["images"]] == [True, False]
        assert response.json()["can_restore"] is True
        assert response.json()["snapshot"]["images"][0]["color_label"] == "red"
        assert response.json()["snapshot"]["images"][1]["color_label"] == "purple"
    assert {path: path.read_bytes() for path in original_bytes} == original_bytes
    assert hashlib.sha256(first.read_bytes()).hexdigest() == plan["snapshot"]["images"][0]["source_sha256"]


def test_restore_rejects_changed_originals_and_missing_lut_assets(tmp_path: Path) -> None:
    client, _, first, second = _client(tmp_path)
    with client:
        asset = client.post("/assets/luts", json={"content": IDENTITY_CUBE, "name": "Project LUT"})
        assert asset.status_code == 201
        payload = _payload(first, second)
        payload["images"][0]["recipe"]["adjustments"]["lut"] = {
            "asset_id": asset.json()["id"], "strength": 0.8,
        }
        response = client.post("/projects/snapshots", json=payload)
        assert response.status_code == 201, response.text
        created = response.json()
        project_id = created["project"]["project_id"]
        version_id = created["snapshot"]["version_id"]
        assert client.delete(f"/assets/luts/{asset.json()['id']}").json() == {"deleted": True}
        response = client.post(f"/projects/{project_id}/versions/{version_id}/restore")
        assert response.status_code == 200, response.text
        missing_lut = response.json()
        assert missing_lut["can_restore"] is False
        assert missing_lut["checks"][0]["status"] == "missing_lut"
        assert "first.jpg" in missing_lut["issues"][0]
        assert client.post("/assets/luts", json={"content": IDENTITY_CUBE}).status_code == 201
        assert client.post(f"/projects/{project_id}/versions/{version_id}/restore").json()["can_restore"] is True

        original = first.read_bytes()
        Image.new("RGB", (72, 48), (255, 0, 0)).save(first)
        changed = client.post(f"/projects/{project_id}/versions/{version_id}/restore").json()
        assert changed["can_restore"] is False
        assert changed["checks"][0]["status"] == "changed"
        first.unlink()
        missing = client.post(f"/projects/{project_id}/versions/{version_id}/restore").json()
        assert missing["checks"][0]["status"] == "missing"
        first.write_bytes(original)
        assert client.post(f"/projects/{project_id}/versions/{version_id}/restore").json()["can_restore"] is True


def test_snapshot_validation_rejects_duplicate_unselected_and_outside_paths(tmp_path: Path) -> None:
    client, _, first, second = _client(tmp_path)
    with client:
        payload = _payload(first, second)
        payload["images"].append(payload["images"][0])
        assert client.post("/projects/snapshots", json=payload).status_code == 422
        payload = _payload(first, second)
        payload["selected_path"] = str(second)
        payload["images"] = payload["images"][:1]
        assert client.post("/projects/snapshots", json=payload).status_code == 422
        payload = _payload(first, second)
        payload["images"][0]["source_path"] = str(tmp_path / "outside.jpg")
        assert client.post("/projects/snapshots", json=payload).status_code == 403
        payload = _payload(first, second)
        payload["output_dir"] = str(tmp_path / "not-allowed")
        assert client.post("/projects/snapshots", json=payload).status_code == 403
        assert client.get("/projects").json() == []


def test_snapshot_completes_a_minimal_recipe_before_saving(tmp_path: Path) -> None:
    client, _, _, second = _client(tmp_path)
    with client:
        payload = _payload(second, second)
        payload["images"] = [{"source_path": str(second), "recipe": {}}]
        created = client.post("/projects/snapshots", json=payload)
        assert created.status_code == 201, created.text
        result = created.json()
        restored = client.post(
            f"/projects/{result['project']['project_id']}"
            f"/versions/{result['snapshot']['version_id']}/restore",
        )
        assert restored.status_code == 200, restored.text
        recipe = restored.json()["snapshot"]["images"][0]["recipe"]
        assert recipe["preset"] == "natural_family"
        assert recipe["strength_overrides"]["skin_smoothing"] == 0.22
        assert recipe["adjustments"]["color"]["exposure"] == 0
