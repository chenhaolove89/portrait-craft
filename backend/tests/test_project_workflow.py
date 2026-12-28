"""Tests for Project Hub v2 lifecycle, isolated workspaces, relink, and mobile project sync."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


def _make_jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (96, 72)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _setup(tmp_path: Path) -> tuple[TestClient, Path, Path, dict[str, str]]:
    workspace = tmp_path / "workspace"
    exports = tmp_path / "exports"
    workspace.mkdir(parents=True, exist_ok=True)
    exports.mkdir(parents=True, exist_ok=True)
    token = "project_workflow_admin_token_0123456789abcdef012"
    container = create_container(
        read_roots=[workspace, exports],
        write_roots=[exports],
        asset_dir=tmp_path / "luts",
        project_dir=tmp_path / "project-store",
        local_compute=LocalComputeProvider(body_analyzer=StaticBodyAnalyzer()),
    )
    app = create_app(container, review_admin_token=token, require_admin_token=True)
    return TestClient(app), workspace, exports, {"X-Review-Admin-Token": token}


def _ingest_phone_photo(
    client: TestClient, headers: dict[str, str], pid: str, photo_id: str, exposure: float,
) -> str:
    upload = client.post("/api/remote/upload", headers=headers, json={
        "project_id": pid,
        "filename": f"{photo_id}.jpg",
        "data_b64": base64.b64encode(_make_jpeg_bytes((160, 130, 110))).decode("ascii"),
    })
    assert upload.status_code == 200, upload.text
    result = client.post(f"/api/remote/projects/{pid}/ingest", headers=headers, json={
        "staged_path": upload.json()["staged_path"],
        "source_sha256": upload.json()["sha256"],
        "mobile_photo_id": photo_id,
        "adjustments": {"color": {"exposure": exposure}},
    })
    assert result.status_code == 200, result.text
    return result.json()["staged_path"]


def test_desktop_autosave_preserves_concurrent_phone_import_and_reopens(tmp_path: Path) -> None:
    client, _, _, headers = _setup(tmp_path)
    with client:
        pid = client.post("/projects", headers=headers, json={"project_name": "联机拍摄"}).json()["project_id"]
        url = f"/projects/{pid}/workspace"
        a = _ingest_phone_photo(client, headers, pid, "first", 0.15)
        desktop = client.get(url, headers=headers).json()
        desktop.update(import_scope="files", imported_paths=[a])
        desktop = client.put(url, headers=headers, json=desktop).json()
        b = _ingest_phone_photo(client, headers, pid, "second", 0.45)
        desktop["photos"][a]["culling"] = {"rating": 5}
        # Older desktop clients send a full snapshot without a precondition.
        saved = client.put(url, headers=headers, json=desktop)
        assert saved.status_code == 200, saved.text
        assert set(saved.json()["photos"]) == {a, b}
        assert saved.json()["imported_paths"] == [a, b]
    reopened, _, _, headers = _setup(tmp_path)
    with reopened:
        ws = reopened.get(url, headers=headers).json()
        assert ws["photos"][a]["culling"]["rating"] == 5
        assert ws["photos"][b]["recipe"]["adjustments"]["color"]["exposure"] == 0.45
        assert reopened.get(f"/projects/{pid}", headers=headers).json()["stats"]["total_images"] == 2
        # Restoring an explicit delivery list must not resurrect hidden photos.
        ws["imported_paths"] = [a]
        assert reopened.put(url, headers=headers, json=ws).json()["imported_paths"] == [a]
        ws = reopened.get(url, headers=headers).json()
        current = reopened.put(url, headers=headers, json={
            **ws, "base_revision": ws["revision"], "photos": {a: ws["photos"][a]},
        }).json()
        assert set(current["photos"]) == {a, b}
        assert current["imported_paths"] == [a]
        removed = reopened.put(url, headers=headers, json={
            **current, "base_revision": current["revision"], "removed_photo_ids": [ws["photos"][b]["photo_id"]],
        }).json()
        assert list(removed["photos"]) == [a]
        assert Path(b).is_file()


def test_workspace_precondition_protects_mobile_edits_and_repeated_upload(tmp_path: Path) -> None:
    client, _, _, headers = _setup(tmp_path)
    with client:
        pid = client.post("/projects", headers=headers, json={"project_name": "双端同步"}).json()["project_id"]
        url = f"/projects/{pid}/workspace"
        a = _ingest_phone_photo(client, headers, pid, "same", 0.15)
        desktop = client.get(url, headers=headers).json()
        desktop.update(import_scope="files", imported_paths=[a], base_revision=desktop["revision"])
        desktop = client.put(url, headers=headers, json=desktop).json()
        current = _ingest_phone_photo(client, headers, pid, "same", 0.75)
        stale = client.put(url, headers=headers, json={**desktop, "base_revision": desktop["revision"]})
        assert stale.status_code == 409
        ws = client.get(url, headers=headers).json()
        assert ws["revision"] > desktop["revision"]
        assert list(ws["photos"]) == ws["imported_paths"] == [current]
        assert ws["selected_path"] == current
        assert ws["active_recipe"]["adjustments"]["color"]["exposure"] == 0.75
        assert ws["photos"][current]["mobile_photo_id"] == "same"
        assert ws["photos"][current]["photo_id"] == desktop["photos"][a]["photo_id"]
        assert ws["photos"][current]["recipe"] == ws["active_recipe"]
        assert client.get(f"/projects/{pid}", headers=headers).json()["stats"]["total_images"] == 1
        desktop["photos"][a]["culling"] = {"rating": 5}
        old_client = client.put(url, headers=headers, json=desktop).json()
        assert list(old_client["photos"]) == [current]
        assert old_client["photos"][current]["culling"] == {"rating": 5}
        assert old_client["photos"][current]["recipe"] == ws["active_recipe"]


def test_delayed_mobile_recipe_keeps_desktop_current_and_stays_recoverable_once(tmp_path: Path) -> None:
    client, _, _, headers = _setup(tmp_path)
    with client:
        pid = client.post("/projects", headers=headers, json={"project_name": "延迟到达"}).json()["project_id"]
        url = f"/projects/{pid}/workspace"
        a = _ingest_phone_photo(client, headers, pid, "first", 0.15)
        desktop = client.get(url, headers=headers).json()
        photo = desktop["photos"][a]
        photo["updated_at"] = "2099-01-01T00:00:01Z"
        photo["recipe"]["adjustments"]["color"]["exposure"] = 0.83
        desktop.update(base_revision=desktop["revision"], selected_path="", active_recipe=None)
        saved = client.put(url, headers=headers, json=desktop).json()
        upload = client.post("/api/remote/upload", headers=headers, json={
            "project_id": pid, "filename": "retry.jpg",
            "data_b64": base64.b64encode(_make_jpeg_bytes((160, 130, 110))).decode("ascii"),
        }).json()
        assert upload["staged_path"] != a
        late = {
            "staged_path": upload["staged_path"], "source_sha256": upload["sha256"],
            "mobile_photo_id": "first", "adjustments": {"color": {"exposure": 0.45}},
            "updated_at": "2099-01-01T00:00:00Z",
        }
        for _ in range(2):
            result = client.post(f"/api/remote/projects/{pid}/ingest", headers=headers, json=late).json()
            assert result["preserved_desktop_edits"] is True
            assert result["staged_path"] == a
        current = client.get(url, headers=headers).json()
        assert current["revision"] == saved["revision"] + 1
        assert current["selected_path"] == ""
        assert current["active_recipe"] is None
        assert list(current["photos"]) == [a]
        assert current["photos"][a]["recipe"] == photo["recipe"]
        history = current["photos"][a]["history"]
        assert history["index"] == 1
        assert [item["recipe"]["adjustments"]["color"]["exposure"] for item in history["entries"]] == [0.45, 0.83]

        # Preserve redo after the photographer moved back to this grade.
        redo = {"id": "redo", "recipe": {"adjustments": {"color": {"exposure": 0.95}}}}
        history["entries"].append(redo)
        current["base_revision"] = current["revision"]
        assert client.put(url, headers=headers, json=current).status_code == 200
        late["adjustments"] = {"color": {"exposure": -0.15}}
        response = client.post(f"/api/remote/projects/{pid}/ingest", headers=headers, json=late)
        assert response.json()["preserved_desktop_edits"] is True
        history = client.get(url, headers=headers).json()["photos"][a]["history"]
        assert history["index"] == 2
        assert history["entries"][-1] == redo
        assert [e["recipe"]["adjustments"]["color"]["exposure"] for e in history["entries"]] == [
            0.45, -0.15, 0.83, 0.95,
        ]


def test_empty_project_create_multi_folder_import_isolation_and_safe_delete(tmp_path: Path) -> None:
    client, workspace, exports, headers = _setup(tmp_path)
    folder_a = workspace / "shoot_a"
    folder_b = workspace / "shoot_b"
    folder_a.mkdir()
    folder_b.mkdir()
    p1 = folder_a / "IMG_0001.jpg"
    p2 = folder_b / "IMG_0002.jpg"
    p1.write_bytes(_make_jpeg_bytes((210, 160, 140)))
    p2.write_bytes(_make_jpeg_bytes((120, 150, 210)))

    with client:
        # 1. Create empty project first (draft status)
        created_a = client.post(
            "/projects",
            headers=headers,
            json={
                "project_name": "2026-12-10 林女士外拍",
                "client_name": "林女士",
                "output_dir": str(exports / "lin_out"),
                "default_presets": {
                    "portrait_preset_id": "builtin_portrait_editorial",
                    "portrait_strength": 0.85,
                    "legacy_preset": "cool_glow_portrait",
                },
            },
        )
        assert created_a.status_code == 201, created_a.text
        proj_a = created_a.json()
        pid_a = proj_a["project_id"]
        assert proj_a["status"] == "draft"
        assert proj_a["stats"]["total_images"] == 0
        assert proj_a["has_cover_thumb"] is False

        # 2. Import two distinct folders into Project A without copying originals
        imp1 = client.post(
            f"/projects/{pid_a}/import",
            headers=headers,
            json={"folder": str(folder_a)},
        )
        assert imp1.status_code == 200, imp1.text
        assert imp1.json()["added_count"] == 1
        assert imp1.json()["project"]["status"] == "culling"
        assert imp1.json()["project"]["has_cover_thumb"] is True

        # Cover JPEG should be served
        cover = client.get(f"/projects/{pid_a}/cover", headers=headers)
        assert cover.status_code == 200
        assert cover.headers["content-type"] == "image/jpeg"
        assert len(cover.content) > 200

        imp2 = client.post(
            f"/projects/{pid_a}/import",
            headers=headers,
            json={"folder": str(folder_b)},
        )
        assert imp2.status_code == 200, imp2.text
        assert imp2.json()["added_count"] == 1
        assert imp2.json()["project"]["stats"]["total_images"] == 2

        # 3. Create Project B pointing to folder_b; verify workspaces stay 100% isolated
        created_b = client.post(
            "/projects",
            headers=headers,
            json={"project_name": "商业棚拍 B", "input_dir": str(folder_b)},
        )
        assert created_b.status_code == 201, created_b.text
        pid_b = created_b.json()["project_id"]
        assert pid_b != pid_a

        ws_a = client.get(f"/projects/{pid_a}/workspace", headers=headers).json()
        ws_b = client.get(f"/projects/{pid_b}/workspace", headers=headers).json()
        assert len(ws_a["photos"]) == 2
        assert len(ws_b["photos"]) == 1

        # Edit Project A culling & exposure, verify Project B unaffected
        ws_a["photos"][str(p2.resolve())]["culling"] = {"flag": "keep", "rating": 5}
        ws_a["photos"][str(p2.resolve())]["recipe"] = {"preset": "studio_portrait", "adjustments": {"color": {"exposure": 0.9}}}
        saved_a = client.put(f"/projects/{pid_a}/workspace", headers=headers, json=ws_a)
        assert saved_a.status_code == 200, saved_a.text

        ws_b_after = client.get(f"/projects/{pid_b}/workspace", headers=headers).json()
        assert ws_b_after["photos"][str(p2.resolve())]["culling"] == {}
        assert client.get(f"/projects/{pid_a}", headers=headers).json()["stats"]["kept_images"] == 1

        # 4. Filter/search & status update
        patched = client.patch(
            f"/projects/{pid_a}",
            headers=headers,
            json={"status": "delivered", "notes": "已发网盘"},
        )
        assert patched.status_code == 200
        assert patched.json()["status"] == "delivered"

        delivered_list = client.get("/projects?status=delivered&q=林女士", headers=headers).json()
        assert [p["project_id"] for p in delivered_list] == [pid_a]

        # 5. Delete Project A: metadata removed, originals on disk MUST remain untouched
        deleted = client.delete(f"/projects/{pid_a}", headers=headers)
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
        assert p1.is_file() and p2.is_file()
        assert client.get(f"/projects/{pid_a}", headers=headers).status_code == 404


def test_snapshot_only_project_has_stable_identity_before_first_edit(tmp_path: Path) -> None:
    client, workspace, exports, headers = _setup(tmp_path)
    photo = workspace / "original.jpg"
    photo.write_bytes(_make_jpeg_bytes((125, 100, 90)))
    with client:
        request = {
            "project_name": "快照项目", "input_dir": str(workspace), "output_dir": str(exports),
            "selected_path": str(photo), "images": [{"source_path": str(photo), "recipe": {}}],
        }
        saved = client.post("/projects/snapshots", headers=headers, json=request)
        assert saved.status_code == 201, saved.text
        pid = saved.json()["project"]["project_id"]
        url = f"/projects/{pid}/workspace"
        initial = client.get(url, headers=headers).json()
        identity = initial["photos"][str(photo)]["photo_id"]
        assert identity
        assert client.post(
            "/projects/snapshots", headers=headers, json={**request, "project_id": pid},
        ).status_code == 201
        latest = client.get(url, headers=headers).json()
        assert latest["revision"] > initial["revision"]
        assert latest["photos"][str(photo)]["photo_id"] == identity
        assert client.put(url, headers=headers, json={
            **initial, "base_revision": initial["revision"],
        }).status_code == 409
        edited = client.put(url, headers=headers, json={**latest, "base_revision": latest["revision"]})
        assert edited.status_code == 200, edited.text
        assert edited.json()["photos"][str(photo)]["photo_id"] == identity


def test_broken_workspace_is_preserved_instead_of_reopening_an_empty_editor(tmp_path: Path) -> None:
    client, _, _, headers = _setup(tmp_path)
    with client:
        created = client.post("/projects", headers=headers, json={"project_name": "损坏存档测试"})
        pid = created.json()["project_id"]
        path = tmp_path / "project-store" / pid / "workspace.json"
        assert path.is_file()
        path.write_bytes(b'{"photos":')
        result = client.get(f"/projects/{pid}/workspace", headers=headers)
        assert result.status_code == 422
        assert "workspace.json" in result.json()["detail"]
        assert path.read_bytes() == b'{"photos":'


def test_project_relink_recovers_moved_folder(tmp_path: Path) -> None:
    client, workspace, _exports, headers = _setup(tmp_path)
    old_dir = workspace / "sd_card_old"
    new_dir = workspace / "nas_archive_new"
    old_dir.mkdir()
    orig_file = old_dir / "DSC0100.jpg"
    orig_file.write_bytes(_make_jpeg_bytes((180, 140, 120)))

    with client:
        pid = client.post(
            "/projects",
            headers=headers,
            json={"project_name": "迁移测试项目", "input_dir": str(old_dir)},
        ).json()["project_id"]

        url = f"/projects/{pid}/workspace"
        ws = client.get(url, headers=headers).json()
        ws.update(import_scope="files", imported_paths=[str(orig_file.resolve())])
        assert client.put(url, headers=headers, json=ws).status_code == 200
        # Simulate moving the folder on disk
        old_dir.rename(new_dir)
        ws_offline = client.get(f"/projects/{pid}/workspace", headers=headers).json()
        assert len(ws_offline["offline_paths"]) == 1

        relinked = client.post(
            f"/projects/{pid}/relink",
            headers=headers,
            json={"old_prefix": str(old_dir), "new_dir": str(new_dir)},
        )
        assert relinked.status_code == 200, relinked.text
        assert relinked.json()["relinked_count"] == 1
        assert relinked.json()["still_missing_count"] == 0

        ws_fixed = client.get(f"/projects/{pid}/workspace", headers=headers).json()
        assert ws_fixed["offline_paths"] == []
        assert str((new_dir / "DSC0100.jpg").resolve()) in ws_fixed["photos"]
        assert ws_fixed["imported_paths"] == [str((new_dir / "DSC0100.jpg").resolve())]


def test_mobile_sync_creates_idempotent_project_ingests_edits_and_blocks_escape(tmp_path: Path) -> None:
    client, workspace, _exports, headers = _setup(tmp_path)
    outside_secret = workspace / "desktop_private.jpg"
    outside_secret.write_bytes(_make_jpeg_bytes((50, 50, 50)))

    with client:
        # 1. Phone creates project while tethered -> desktop creates matching project idempotently
        sync1 = client.post(
            "/api/remote/projects/sync",
            headers=headers,
            json={
                "mobile_project_id": "mproj_20261210_01",
                "project_name": "2026-12-10 公园日系外拍",
                "auto_preset_id": "fresh_jp",
                "backend_preset": "cool_glow_portrait",
            },
        )
        assert sync1.status_code == 200, sync1.text
        assert sync1.json()["created"] is True
        pid = sync1.json()["project"]["project_id"]
        assert sync1.json()["project"]["origin"] == "mobile_sync"

        # Repeating sync with same mobile_project_id updates in-place (zero duplicates)
        sync2 = client.post(
            "/api/remote/projects/sync",
            headers=headers,
            json={
                "mobile_project_id": "mproj_20261210_01",
                "project_name": "2026-12-10 公园日系外拍（重命名）",
                "backend_preset": "cool_glow_portrait",
            },
        )
        assert sync2.status_code == 200
        assert sync2.json()["created"] is False
        assert sync2.json()["project"]["project_id"] == pid
        assert sync2.json()["project"]["project_name"] == "2026-12-10 公园日系外拍（重命名）"

        # 2. Phone uploads photo scoped to project_id
        img_b64 = base64.b64encode(_make_jpeg_bytes((220, 185, 165))).decode("ascii")
        up = client.post(
            "/api/remote/upload",
            headers=headers,
            json={"filename": "ZV_E10_0042.jpg", "data_b64": img_b64, "project_id": pid},
        )
        assert up.status_code == 200, up.text
        staged_path = up.json()["staged_path"]
        assert pid in staged_path

        # 3. Phone ingests photo + its on-phone grading & preset into desktop project
        ingest = client.post(
            f"/api/remote/projects/{pid}/ingest",
            headers=headers,
            json={
                "staged_path": staged_path,
                "mobile_photo_id": "mphoto_42",
                "filename": "ZV_E10_0042.jpg",
                "source_sha256": up.json()["sha256"],
                "preset": "cool_glow_portrait",
                "mobile_preset_id": "fresh_jp",
                "mobile_preset_name": "日系清透",
                "strength_overrides": {"skin_smoothing": 0.42, "jaw_slim": 0.18, "allow_face_reshape": True},
                "adjustments": {"color": {"exposure": 0.45, "temperature": -0.15}},
                "face_edits": [{"face_index": 0, "overrides": {"eye_size": 0.12}}],
            },
        )
        assert ingest.status_code == 200, ingest.text
        assert ingest.json()["imported"] is True
        assert ingest.json()["project"]["stats"]["total_images"] == 1
        assert ingest.json()["project"]["has_cover_thumb"] is True

        # Verify desktop workspace faithfully restored mobile sliders + preset stack
        ws = client.get(f"/projects/{pid}/workspace", headers=headers).json()
        photo = ws["photos"][staged_path]
        assert photo["origin"] == "mobile_upload"
        assert photo["recipe"]["preset"] == "cool_glow_portrait"
        assert photo["recipe"]["strength_overrides"]["skin_smoothing"] == 0.42
        assert photo["recipe"]["strength_overrides"]["jaw_slim"] == 0.18
        assert photo["recipe"]["adjustments"]["color"]["exposure"] == 0.45
        assert photo["preset_stack"]["scene"]["name"] == "日系清透 (手机同步)"

        # 4. Security check: mobile ingest MUST reject arbitrary desktop file outside mobile inbox
        escape = client.post(
            f"/api/remote/projects/{pid}/ingest",
            headers=headers,
            json={"staged_path": str(outside_secret)},
        )
        assert escape.status_code == 403

        # 5. Remote V2 preset catalog sync -> render WebP preview -> ingest canonical V2 stack
        v2_list = client.get("/api/remote/presets/v2", headers=headers)
        assert v2_list.status_code == 200, v2_list.text
        v2_data = v2_list.json()
        assert v2_data["count"] == 74
        combo_ids = {item["id"] for item in v2_data["presets"] if item["kind"] == "combo"}
        assert "builtin:combo:xiuhe_wedding_grand" in combo_ids
        assert "builtin:combo:hk_night_flash_suite" in combo_ids

        # Render WebP preview on home rig directly via workstation V2 combo preset
        webp_resp = client.post(
            "/api/remote/preview-webp",
            headers=headers,
            json={
                "input_path": staged_path,
                "v2_combo_id": "builtin:combo:xiuhe_wedding_grand",
                "max_edge": 480,
                "webp_quality": 75,
            },
        )
        assert webp_resp.status_code == 200, webp_resp.text
        assert webp_resp.json()["after"].startswith("data:image/webp;base64,")

        # Ingest with V2 combo expands full white-box values & canonical portrait+scene stack
        v2_ingest = client.post(
            f"/api/remote/projects/{pid}/ingest",
            headers=headers,
            json={
                "staged_path": staged_path,
                "mobile_photo_id": "mphoto_42",
                "v2_combo_id": "builtin:combo:xiuhe_wedding_grand",
            },
        )
        assert v2_ingest.status_code == 200, v2_ingest.text
        ws_v2 = client.get(f"/projects/{pid}/workspace", headers=headers).json()
        photo_v2 = ws_v2["photos"][staged_path]
        assert photo_v2["preset_stack"]["portrait"]["presetId"] == "builtin:portrait:chinese_bridal_xiuhe"
        assert photo_v2["preset_stack"]["scene"]["presetId"] == "builtin:scene:wedding_xiuhe_crimson"
        assert photo_v2["recipe"]["strength_overrides"]["lipstick_shade"] == "crimson"
        assert photo_v2["recipe"]["adjustments"]["color"]["hsl"]["red"]["hue"] == -6


def test_project_collage_covers_up_to_three_slots(tmp_path: Path) -> None:
    client, workspace, _exports, headers = _setup(tmp_path)
    shoot = workspace / "collage_shoot"
    shoot.mkdir()
    p1 = shoot / "01.jpg"
    p2 = shoot / "02.jpg"
    p3 = shoot / "03.jpg"
    p4 = shoot / "04.jpg"
    p1.write_bytes(_make_jpeg_bytes((220, 170, 150)))
    p2.write_bytes(_make_jpeg_bytes((140, 175, 220)))
    p3.write_bytes(_make_jpeg_bytes((170, 210, 155)))
    p4.write_bytes(_make_jpeg_bytes((200, 150, 190)))

    with client:
        # 1 photo -> 1 cover slot
        created = client.post(
            "/projects",
            headers=headers,
            json={"project_name": "三图拼贴封面测试"},
        )
        assert created.status_code == 201
        pid = created.json()["project_id"]
        assert created.json()["cover_urls"] == []

        imp1 = client.post(
            f"/projects/{pid}/import",
            headers=headers,
            json={"paths": [str(p1)]},
        )
        assert imp1.status_code == 200
        assert len(imp1.json()["project"]["cover_urls"]) == 1
        assert client.get(f"/projects/{pid}/cover?slot=0", headers=headers).status_code == 200
        assert client.get(f"/projects/{pid}/cover?slot=1", headers=headers).status_code == 404

        # Add remaining photos -> expands automatically to 3-slot collage
        imp2 = client.post(
            f"/projects/{pid}/import",
            headers=headers,
            json={"paths": [str(p2), str(p3), str(p4)]},
        )
        assert imp2.status_code == 200
        proj = imp2.json()["project"]
        assert proj["has_cover_thumb"] is True
        assert proj["cover_url"] == f"/projects/{pid}/cover"
        assert proj["cover_urls"] == [
            f"/projects/{pid}/cover?slot=0",
            f"/projects/{pid}/cover?slot=1",
            f"/projects/{pid}/cover?slot=2",
        ]
        for slot in (0, 1, 2):
            resp = client.get(f"/projects/{pid}/cover?slot={slot}", headers=headers)
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "image/jpeg"
            assert len(resp.content) > 150
        assert client.get(f"/projects/{pid}/cover?slot=3", headers=headers).status_code == 422


def test_project_retains_cached_cover_when_replacement_cannot_render(tmp_path: Path) -> None:
    client, workspace, _exports, headers = _setup(tmp_path)
    shoot = workspace / "shoot"
    shoot.mkdir()
    original = shoot / "portrait.jpg"
    original.write_bytes(_make_jpeg_bytes((220, 170, 150)))
    broken = workspace / "broken.jpg"
    broken.write_bytes(b"Invalid image data")

    with client:
        created = client.post(
            "/projects", headers=headers, json={"project_name": "封面缓存", "input_dir": str(shoot)},
        )
        assert created.status_code == 201
        url = created.json()["cover_url"]
        before = client.get(url, headers=headers)
        assert before.status_code == 200
        original.rename(workspace / "moved.jpg")
        response = client.patch(
            f"/projects/{created.json()['project_id']}",
            headers=headers,
            json={"cover_image_path": str(broken)},
        )
        assert response.status_code == 200
        after = client.get(url, headers=headers)
        assert after.status_code == 200
        assert after.content == before.content


def test_hub_project_first_snapshot_output_dir_sync_and_child_safe_default(tmp_path: Path) -> None:
    client, workspace, exports, headers = _setup(tmp_path)
    shoot = workspace / "hub_shoot"
    shoot.mkdir()
    photo = shoot / "kid.jpg"
    photo.write_bytes(_make_jpeg_bytes((210, 175, 160)))
    alt_exports = exports / "client_final"
    alt_exports.mkdir()

    with client:
        # 1. Create a Hub project (versions=[]) with a child_safe V2 preset
        presets_resp = client.get("/presets/v2", headers=headers)
        assert presets_resp.status_code == 200
        child_v2 = next(
            (item for item in presets_resp.json().get("presets", []) if item.get("child_safe") is True and item.get("kind") == "portrait"),
            None,
        )
        create_body: dict[str, object] = {
            "project_name": "Hub首次快照测试",
            "input_dir": str(shoot),
            "output_dir": str(exports),
        }
        if child_v2 is not None:
            create_body["default_presets"] = {
                "portrait_preset_id": child_v2["id"],
                "portrait_strength": 1.0,
            }
        created = client.post("/projects", headers=headers, json=create_body)
        assert created.status_code == 201, created.text
        proj = created.json()
        pid = proj["project_id"]
        assert proj["versions"] == []

        # 2. Verify child_safe V2 default preset emits recipe.preset == "child_safe"
        ws_before = client.get(f"/projects/{pid}/workspace", headers=headers)
        assert ws_before.status_code == 200
        if child_v2 is not None:
            first_photo = next(iter(ws_before.json()["photos"].values()))
            assert first_photo["recipe"]["preset"] == "child_safe"

        # 3. PATCH output_dir must sync into workspace.json
        patched = client.patch(
            f"/projects/{pid}",
            headers=headers,
            json={"output_dir": str(alt_exports)},
        )
        assert patched.status_code == 200, patched.text
        ws_after_patch = client.get(f"/projects/{pid}/workspace", headers=headers)
        assert ws_after_patch.status_code == 200
        assert ws_after_patch.json()["output_dir"] == str(alt_exports)

        # 4. Creating the very first snapshot on a Hub-created project (existing.versions == []) must succeed with version == 1
        snap = client.post(
            "/projects/snapshots",
            headers=headers,
            json={
                "project_id": pid,
                "project_name": "Hub首次快照测试",
                "note": "首版快照",
                "input_dir": str(shoot),
                "output_dir": str(alt_exports),
                "compute_mode": "hybrid",
                "selected_path": str(photo),
                "images": [{"source_path": str(photo), "recipe": {}}],
            },
        )
        assert snap.status_code == 201, snap.text
        assert snap.json()["snapshot"]["version"] == 1


def test_mobile_resync_appends_history_and_blocks_cloud_slot_local_download(tmp_path: Path) -> None:
    client, workspace, exports, headers = _setup(tmp_path)
    img_bytes = _make_jpeg_bytes((205, 168, 150))

    with client:
        # 1. Create a desktop project, ingest mobile photo v1, simulate desktop saving history, then re-sync mobile v2
        created = client.post(
            "/projects",
            headers=headers,
            json={"project_name": "移动二次同步历史保护", "output_dir": str(exports)},
        )
        assert created.status_code == 201, created.text
        pid = created.json()["project_id"]

        b64_img = __import__("base64").b64encode(img_bytes).decode("ascii")
        upload = client.post(
            "/api/remote/upload",
            headers=headers,
            json={"filename": "phone_01.jpg", "data_b64": b64_img},
        )
        assert upload.status_code == 200, upload.text
        uploaded_staged_path = upload.json()["staged_path"]

        v1 = client.post(
            f"/api/remote/projects/{pid}/ingest",
            headers=headers,
            json={
                "staged_path": uploaded_staged_path,
                "filename": "phone_01.jpg",
                "mobile_photo_id": "mob-1",
                "preset": "natural_family",
                "adjustments": {"color": {"exposure": 0.15}},
            },
        )
        assert v1.status_code == 200, v1.text
        staged_path = v1.json()["staged_path"]

        # Simulate desktop opening & auto-saving initial 1-entry history at t1
        ws_after_v1 = client.get(f"/projects/{pid}/workspace", headers=headers).json()
        p_entry = ws_after_v1["photos"][staged_path]
        saved = client.put(
            f"/projects/{pid}/workspace",
            headers=headers,
            json={
                "input_dir": ws_after_v1["input_dir"],
                "source_dirs": ws_after_v1["source_dirs"],
                "output_dir": ws_after_v1["output_dir"],
                "compute_mode": ws_after_v1["compute_mode"],
                "selected_path": staged_path,
                "import_scope": ws_after_v1["import_scope"],
                "active_recipe": p_entry["recipe"],
                "photos": {
                    staged_path: {
                        **p_entry,
                        "history": {
                            "entries": [
                                {
                                    "id": "init_v1",
                                    "label": "手机同步初始配方",
                                    "created_at": p_entry["updated_at"],
                                    "recipe": p_entry["recipe"],
                                }
                            ],
                            "index": 0,
                            "updated_at": p_entry["updated_at"],
                        },
                    }
                },
            },
        )
        assert saved.status_code == 200, saved.text

        # Mobile pushes newer edit v2 (exposure=0.7) with future updated_at
        v2 = client.post(
            f"/api/remote/projects/{pid}/ingest",
            headers=headers,
            json={
                "staged_path": uploaded_staged_path,
                "filename": "phone_01.jpg",
                "mobile_photo_id": "mob-1",
                "preset": "natural_family",
                "adjustments": {"color": {"exposure": 0.7}},
                "updated_at": "2099-01-01T00:00:00+00:00",
            },
        )
        assert v2.status_code == 200, v2.text
        ws_after_v2 = client.get(f"/projects/{pid}/workspace", headers=headers).json()
        p2 = ws_after_v2["photos"][staged_path]
        assert p2["history"] is not None
        assert len(p2["history"]["entries"]) == 2
        assert p2["history"]["index"] == 1
        assert p2["history"]["entries"][1]["label"] == "手机同步更新"
        assert p2["history"]["entries"][1]["recipe"]["adjustments"]["color"]["exposure"] == 0.7
        assert ws_after_v2["active_recipe"]["adjustments"]["color"]["exposure"] == 0.7

        # 2. Local tier must reject downloading cloud_slot-only model weights
        dl = client.post(
            "/api/models/download",
            headers=headers,
            json={"model_id": "gemma-4-e4b-q4km"},
        )
        assert dl.status_code == 422, dl.text


def test_inspect_paths_allow_missing_loads_online_and_enforces_path_guard(tmp_path: Path) -> None:
    client, workspace, _exports, headers = _setup(tmp_path)
    online_photo = workspace / "online_01.jpg"
    online_photo.write_bytes(_make_jpeg_bytes((210, 180, 160)))
    missing_photo = workspace / "moved_02.jpg"
    outside_photo = tmp_path / "outside_secret.jpg"
    outside_photo.write_bytes(_make_jpeg_bytes((50, 50, 50)))

    with client:
        # Strict default still returns 404 when any path is missing
        strict_res = client.post(
            "/inspect/paths",
            headers=headers,
            json={"paths": [str(online_photo), str(missing_photo)], "recursive": False},
        )
        assert strict_res.status_code == 404

        # allow_missing=True skips missing files inside read_roots and loads remaining online photos
        resilient_res = client.post(
            "/inspect/paths",
            headers=headers,
            json={
                "paths": [str(online_photo), str(missing_photo)],
                "recursive": False,
                "allow_missing": True,
            },
        )
        assert resilient_res.status_code == 200, resilient_res.text
        data = resilient_res.json()
        assert data["supported_images"] == 1
        assert [img["path"] for img in data["images"]] == [str(online_photo.resolve())]

        # Security invariant: allow_missing=True MUST still reject paths outside read_roots with 403
        escape_res = client.post(
            "/inspect/paths",
            headers=headers,
            json={
                "paths": [str(online_photo), str(outside_photo)],
                "recursive": False,
                "allow_missing": True,
            },
        )
        assert escape_res.status_code == 403


def test_folder_scoped_project_switch_replaces_source_dirs(tmp_path: Path) -> None:
    client, workspace, _exports, headers = _setup(tmp_path)
    folder_a = workspace / "shoot_a"
    folder_b = workspace / "shoot_b"
    folder_a.mkdir()
    folder_b.mkdir()
    (folder_a / "a1.jpg").write_bytes(_make_jpeg_bytes((200, 175, 160)))
    (folder_b / "b1.jpg").write_bytes(_make_jpeg_bytes((185, 165, 155)))

    with client:
        created = client.post(
            "/projects",
            headers=headers,
            json={"project_name": "Folder Switch Test", "input_dir": str(folder_a)},
        )
        assert created.status_code == 201, created.text
        pid = created.json()["project_id"]

        saved = client.put(
            f"/projects/{pid}/workspace",
            headers=headers,
            json={
                "input_dir": str(folder_b),
                "source_dirs": [str(folder_b)],
                "output_dir": "",
                "compute_mode": "local",
                "selected_path": str(folder_b / "b1.jpg"),
                "import_scope": "folder",
                "imported_paths": None,
                "active_recipe": {},
                "photos": {},
            },
        )
        assert saved.status_code == 200, saved.text
        listed = client.get("/projects", headers=headers).json()
        proj = next(p for p in listed if p["project_id"] == pid)
        assert proj["input_dir"] == str(folder_b)
        assert proj["source_dirs"] == [str(folder_b)]




