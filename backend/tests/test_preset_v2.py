"""Unit and API tests for Portrait Craft Open Composable Preset v2 ecosystem (Phase 1)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.core.builtin_presets_v2 import (
    BUILTIN_COMBO_PRESETS_V2,
    BUILTIN_PORTRAIT_PRESETS_V2,
    BUILTIN_PRESETS_V2_BY_ID,
    BUILTIN_SCENE_PRESETS_V2,
)
from portrait_craft.core.luts import LutLibrary
from portrait_craft.core.preset_library import PresetV2Library
from portrait_craft.core.preset_v2 import (
    LegacyPresetItem,
    PresetPayload,
    PresetV2,
    PresetV2CreateRequest,
    PresetV2UpdateRequest,
    resolve_preset_v2_to_config,
)
from portrait_craft.runtime import create_container

SAMPLE_CUBE_2X2X2 = """TITLE "Tiny Test LUT"
LUT_3D_SIZE 2
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
"""


def test_builtin_v2_matrix_completeness_and_orthogonality() -> None:
    assert len(BUILTIN_PORTRAIT_PRESETS_V2) == 18
    assert len(BUILTIN_SCENE_PRESETS_V2) == 36
    assert len(BUILTIN_COMBO_PRESETS_V2) == 20

    for p in BUILTIN_PORTRAIT_PRESETS_V2:
        assert p.kind == "portrait"
        assert p.builtin is True
        assert all(scope.startswith("portrait.") for scope in p.scopes)
        assert "color" not in p.payload.adjustments

    for s in BUILTIN_SCENE_PRESETS_V2:
        assert s.kind == "scene"
        assert s.builtin is True
        assert all(scope.startswith("scene.") for scope in s.scopes)
        assert s.payload.strengths == {}

    for c in BUILTIN_COMBO_PRESETS_V2:
        assert c.kind == "combo"
        assert c.combo_refs is not None
        assert c.combo_refs.portrait_id in BUILTIN_PRESETS_V2_BY_ID
        assert c.combo_refs.scene_id in BUILTIN_PRESETS_V2_BY_ID
        cfg = resolve_preset_v2_to_config(c, preset_lookup=BUILTIN_PRESETS_V2_BY_ID)
        assert cfg.name == c.id

    child_portrait = BUILTIN_PRESETS_V2_BY_ID["builtin:portrait:child_safe"]
    assert child_portrait.child_safe is True
    assert child_portrait.payload.strengths["allow_face_reshape"] is False
    assert child_portrait.payload.strengths["allow_liquify"] is False
    assert child_portrait.payload.strengths["skin_smoothing"] <= 0.35


def test_preset_v2_enforces_child_safe_and_scope_orthogonality() -> None:
    with pytest.raises(ValueError, match="forbids liquify"):
        PresetV2(
            id="user:portrait:bad_child",
            kind="portrait",
            name="Unsafe Child",
            scopes=["portrait.skin", "portrait.face_reshape"],
            child_safe=True,
            payload=PresetPayload(strengths={"allow_face_reshape": True}),
        )

    with pytest.raises(ValueError, match="skin_smoothing <="):
        PresetV2(
            id="user:portrait:bad_smooth",
            kind="portrait",
            name="Heavy Child",
            scopes=["portrait.skin"],
            child_safe=True,
            payload=PresetPayload(strengths={"skin_smoothing": 0.6}),
        )

    with pytest.raises(ValueError, match="only declare portrait"):
        PresetV2(
            id="user:portrait:mixed",
            kind="portrait",
            name="Mixed",
            scopes=["portrait.skin", "scene.tone_color"],
            payload=PresetPayload(),
        )

    with pytest.raises(ValueError, match="Non-portable"):
        PresetV2(
            id="user:scene:nonportable",
            kind="scene",
            name="With Local Masks",
            scopes=["scene.tone_color"],
            payload=PresetPayload(adjustments={"local_adjustments": []}),
        )


def test_preset_library_crud_rescan_legacy_migration_and_zip_pack(tmp_path: Path) -> None:
    luts = LutLibrary(tmp_path / "luts")
    lib = PresetV2Library(tmp_path / "presets", lut_library=luts)

    # 1) Create & scope filtering (out-of-scope keys must be stripped)
    created = lib.create(
        PresetV2CreateRequest(
            kind="scene",
            name="测试日系青蓝",
            category="外景",
            tags=["日系", "测试"],
            scopes=["scene.tone_color"],
            payload=PresetPayload(
                strengths={"skin_smoothing": 0.5},  # Out of scene scope -> stripped
                adjustments={
                    "color": {"exposure": 0.25, "temperature": -0.08},
                    "vignette_amount": -20.0,  # Out of scene.tone_color -> stripped
                },
            ),
        )
    )
    assert created.id.startswith("user:scene:")
    assert created.payload.strengths == {}
    assert created.payload.adjustments["color"]["exposure"] == pytest.approx(0.25)
    assert "vignette_amount" not in created.payload.adjustments
    assert (tmp_path / "presets" / "scene" / f"{created.id.replace(':', '__')}.pcpreset").is_file()

    # 2) Update & favorite
    updated = lib.update(
        created.id,
        PresetV2UpdateRequest(name="测试日系青蓝 Pro", favorite=True),
    )
    assert updated.name == "测试日系青蓝 Pro"
    assert updated.favorite is True

    # 3) Drop-in file auto discovery via rescan()
    dropped_file = tmp_path / "presets" / "portrait" / "dropped_studio.pcpreset"
    dropped_file.write_text(
        json.dumps(
            {
                "schema": "portrait-craft.preset",
                "version": 2,
                "id": "dropped_studio_1",
                "kind": "portrait",
                "name": "外部拖入人物预设",
                "category": "导入",
                "scopes": ["portrait.skin"],
                "payload": {"strengths": {"neutral_gray": 0.42}, "adjustments": {}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    lib.rescan()
    assert lib.get("dropped_studio_1").name == "外部拖入人物预设"

    # 4) Legacy v1 localStorage auto-migration (idempotent)
    legacy_items = [
        LegacyPresetItem(
            id="old-xmp-1",
            name="LR 奶油胶片",
            category="Lightroom 导入",
            favorite=True,
            recipe={
                "preset": "natural_portrait",
                "strength_overrides": {"skin_smoothing": 0.2},
                "adjustments": {
                    "color": {"exposure": 0.3, "contrast": 0.12},
                    "local_adjustments": [{"id": "m1"}],
                },
            },
        ),
    ]
    first = lib.migrate_legacy_entries(legacy_items)
    assert first["migrated_count"] == 1
    assert first["skipped_count"] == 0
    assert first["presets"][0]["kind"] == "scene"
    second = lib.migrate_legacy_entries(legacy_items)
    assert second["migrated_count"] == 0
    assert second["skipped_count"] == 1

    # 5) Export & import `.pcpack.zip` with bundled `.cube` LUT into a fresh library
    lut_asset = luts.import_cube(SAMPLE_CUBE_2X2X2, name="Test LUT")
    lut_preset = lib.create(
        PresetV2CreateRequest(
            kind="scene",
            name="带 LUT 电影预设",
            scopes=["scene.tone_color", "scene.lut"],
            payload=PresetPayload(
                adjustments={
                    "color": {"contrast": 0.15},
                    "lut": {"asset_id": lut_asset.id, "strength": 0.75},
                }
            ),
        )
    )
    pack_bytes = lib.export_pack_zip([lut_preset.id, created.id], pack_name="studio-share")
    assert len(pack_bytes) > 100

    fresh_luts = LutLibrary(tmp_path / "fresh_luts")
    fresh_lib = PresetV2Library(tmp_path / "fresh_presets", lut_library=fresh_luts)
    imported = fresh_lib.import_pack_zip(pack_bytes)
    assert imported["imported_count"] == 2
    assert imported["imported_luts"] == 1
    assert any(asset.id == lut_asset.id for asset in fresh_luts.list())

    # 6) Reject zip path traversal
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../evil.pcpreset", "{}")
    with pytest.raises(ValueError, match="Unsafe path"):
        fresh_lib.import_pack_zip(bad_buf.getvalue())

    # 7) Delete user preset but block deleting built-in
    assert lib.delete(created.id) is True
    assert lib.delete(created.id) is False
    with pytest.raises(ValueError, match="Built-in presets cannot be deleted"):
        lib.delete("builtin:portrait:natural_raw")


def test_fastapi_preset_v2_endpoints_and_v1_compat(tmp_path: Path) -> None:
    in_dir = tmp_path / "photos"
    in_dir.mkdir()
    img_path = in_dir / "sample.jpg"
    Image.new("RGB", (240, 240), (195, 165, 150)).save(img_path, quality=92)

    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path],
        asset_dir=tmp_path / "assets" / "luts",
        preset_dir=tmp_path / "assets" / "presets",
        review_dir=tmp_path / "reviews",
        project_dir=tmp_path / "projects",
    )
    app = create_app(container)

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        # Existing v1 endpoint stays 100% compatible (16 built-ins)
        v1 = client.get("/presets")
        assert v1.status_code == 200
        assert v1.json()["count"] == 16

        # List all v2 built-ins (18 + 36 + 20 = 74)
        listed = client.get("/api/presets/v2")
        assert listed.status_code == 200
        data = listed.json()
        assert data["count"] == 74

        # Filter by kind=portrait / scene
        portraits = client.get("/api/presets/v2", params={"kind": "portrait"})
        assert portraits.status_code == 200
        assert portraits.json()["count"] == 18

        scenes = client.get("/api/presets/v2", params={"kind": "scene"})
        assert scenes.status_code == 200
        assert scenes.json()["count"] == 36

        # Create user portrait preset
        created_resp = client.post(
            "/api/presets/v2",
            json={
                "kind": "portrait",
                "name": "影楼自定义人物",
                "category": "影楼常用",
                "scopes": ["portrait.skin", "portrait.makeup"],
                "payload": {
                    "strengths": {
                        "neutral_gray": 0.44,
                        "skin_whitening": 0.36,
                        "blush": 0.16,
                    }
                },
            },
        )
        assert created_resp.status_code == 201
        created = created_resp.json()
        pid = created["id"]
        assert created["schema"] == "portrait-craft.preset"
        assert created["version"] == 2

        # Fetch single preset by id (contains ':')
        fetched = client.get(f"/api/presets/v2/{pid}")
        assert fetched.status_code == 200
        assert fetched.json()["name"] == "影楼自定义人物"

        # Update preset
        updated = client.put(
            f"/api/presets/v2/{pid}",
            json={"name": "影楼精修 V2", "favorite": True},
        )
        assert updated.status_code == 200
        assert updated.json()["favorite"] is True

        # Render real-photo thumbnails for ALL 74 built-in presets + the newly created user preset
        all_builtin_ids = list(BUILTIN_PRESETS_V2_BY_ID.keys())
        thumbs = client.post(
            "/api/presets/v2/thumbnails",
            json={
                "input_path": str(img_path),
                "preset_ids": [*all_builtin_ids, pid],
                "max_edge": 96,
            },
        )
        assert thumbs.status_code == 200
        thumb_map = thumbs.json()["thumbnails"]
        assert set(thumb_map.keys()) == {*all_builtin_ids, pid}
        assert len(thumb_map) == 75
        assert all(val.startswith("data:image/jpeg;base64,") for val in thumb_map.values())

        # Export pack & import back
        exported = client.post(
            "/api/presets/v2/export-pack",
            json={"preset_ids": [pid], "pack_name": "my-studio"},
        )
        assert exported.status_code == 200
        assert exported.headers["content-type"] == "application/zip"

        reimported = client.post(
            "/api/presets/v2/import-pack",
            content=exported.content,
            headers={"Content-Type": "application/zip"},
        )
        assert reimported.status_code == 200
        assert reimported.json()["imported_count"] == 1

        # Delete preset
        deleted = client.delete(f"/api/presets/v2/{pid}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
