"""Commercial Edition hard-isolation, FiveK provenance lock, updater routing & compliance gate tests."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from portrait_craft.ai_runtime.cloud_slot_bridge import CloudSlotBridge
from portrait_craft.ai_runtime.manager import ModelManager, ModelSecurityError
from portrait_craft.api.app import create_app
from portrait_craft.compute.cloud_provider import (
    CloudCapabilities,
    CloudComputeProvider,
    CloudSlotModelInfo,
)
from portrait_craft.core.edition import get_edition_policy, resolve_edition
from portrait_craft.core.updater import _select_recommended_asset
from portrait_craft.retouch.foundation_vision import (
    FIVEK_RESEARCH_MICRO_MODELS,
    BuiltinMicroModelSuite,
    builtin_micro_models_audit,
)
from portrait_craft.runtime import create_container


def test_edition_policy_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PORTRAIT_CRAFT_EDITION", raising=False)
    monkeypatch.delenv("PORTRAIT_CRAFT_SERVER_MODE", raising=False)
    default_policy = get_edition_policy()
    assert default_policy.edition == "personal"
    assert default_policy.commercial_only_locked is False
    assert default_policy.allow_personal_routes is True
    assert default_policy.allow_fivek_micro_models is True

    monkeypatch.setenv("PORTRAIT_CRAFT_EDITION", "commercial")
    monkeypatch.setenv("PORTRAIT_CRAFT_SERVER_MODE", "all-in-one")
    comm_policy = get_edition_policy()
    assert comm_policy.edition == "commercial"
    assert comm_policy.server_mode == "all-in-one"
    assert comm_policy.commercial_only_locked is True
    assert comm_policy.allow_personal_routes is False
    assert comm_policy.allow_personal_manifests is False
    assert comm_policy.allow_fivek_micro_models is False
    assert comm_policy.require_commercial_cloud_worker is True


def test_build_locked_edition_cannot_be_downgraded_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mod = types.ModuleType("portrait_craft._build_edition")
    fake_mod.LOCKED_EDITION = "commercial"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "portrait_craft._build_edition", fake_mod)
    monkeypatch.setenv("PORTRAIT_CRAFT_EDITION", "personal")

    edition, locked = resolve_edition()
    assert edition == "commercial"
    assert locked is True

    with pytest.raises(ValueError, match="locked to edition='commercial'"):
        resolve_edition("personal")


def test_model_manager_commercial_edition_hard_lock(tmp_path: Path) -> None:
    # Pre-seed an on-disk config trying to disable commercial_only
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "ai_runtime_config.json").write_text(
        json.dumps({"commercial_only": False, "slot_overrides": {"face_parsing": "bisenet-face-parsing"}}),
        encoding="utf-8",
    )

    mgr = ModelManager(models_dir=models_dir, strict_commercial_edition=True)
    assert mgr.strict_commercial_edition is True
    assert mgr.config.commercial_only is True
    assert mgr.config.slot_overrides == {}
    assert mgr.catalog.get("bisenet-face-parsing") is None
    assert all(spec.is_commercial_safe for spec in mgr.catalog.models)

    with pytest.raises(ModelSecurityError, match="Commercial edition locks"):
        mgr.set_runtime_config(commercial_only=False)

    with pytest.raises(ModelSecurityError, match="Commercial edition locks"):
        mgr.install_recommended_pack(commercial_only=False)

    audit = mgr.compliance_audit()
    assert audit["edition"] == "commercial"
    assert audit["commercial_only_locked"] is True
    assert audit["active_policy_compliant"] is True
    assert audit["counts_by_license_tier"]["personal_non_commercial"] == 0


def test_fivek_micro_models_blocked_and_graceful_none_fallback() -> None:
    suite = BuiltinMicroModelSuite(strict_commercial_provenance=True)
    for fname in FIVEK_RESEARCH_MICRO_MODELS:
        assert suite.is_model_blocked(fname) is True
        assert suite.has_model(fname) is False

    # Synthetic-provenance micro models are NOT blocked
    assert suite.is_model_blocked("pc_skin_unet_v2.onnx") is False
    assert suite.is_model_blocked("pc_neural_color_lut_v1.onnx") is False

    dummy_rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    dummy_mask = np.ones((64, 64), dtype=np.float32)
    dummy_mask_u8 = np.full((64, 64), 255, dtype=np.uint8)
    dummy_f32 = np.full((64, 64, 3), 0.5, dtype=np.float32)

    assert suite.predict_fivek_adaptive_3dlut(dummy_rgb) is None
    assert suite.predict_nafnet_face_sculpt(dummy_rgb, dummy_mask) is None
    assert suite.predict_nafnet_clothing_dewrinkle(dummy_rgb, dummy_mask, dummy_mask) is None
    assert suite.predict_skin_lesion_seg(dummy_rgb, dummy_mask_u8) is None
    assert suite.predict_pair_parameters(dummy_f32, dummy_f32, dummy_mask) is None
    assert suite.predict_neural_dehaze(dummy_f32) is None
    assert suite.predict_auto_upright(dummy_rgb) is None

    audit = builtin_micro_models_audit(strict_commercial_provenance=True)
    assert audit["strict_commercial_provenance"] is True
    assert audit["blocked_count"] == len(FIVEK_RESEARCH_MICRO_MODELS)
    assert audit["commercial_provenance_compliant"] is True


def test_commercial_fastapi_isolates_personal_routes_and_locks_compliance(tmp_path: Path) -> None:
    container = create_container(
        data_dir=tmp_path / "data",
        asset_dir=tmp_path / "luts",
        review_dir=tmp_path / "reviews",
        project_dir=tmp_path / "projects",
        jobs_db=tmp_path / "jobs.sqlite3",
        edition="commercial",
        server_mode="all-in-one",
    )
    app = create_app(container, require_admin_token=False)

    registered_personal = [
        getattr(r, "path", "") for r in app.routes if "/models/personal" in str(getattr(r, "path", ""))
    ]
    assert registered_personal == []

    client = TestClient(app, client=("127.0.0.1", 50000))
    ed = client.get("/api/edition")
    assert ed.status_code == 200
    assert ed.json()["edition"] == "commercial"
    assert ed.json()["server_mode"] == "all-in-one"
    assert ed.json()["policy"]["commercial_only_locked"] is True

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["edition"] == "commercial"
    assert health.json()["commercial_only_locked"] is True

    assert client.get("/api/models/personal/catalog").status_code == 404
    assert client.get("/api/models/personal/doctor").status_code == 404

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    assert "personal_beautygrpo" not in models_data
    assert all(m["commercial_ok"] and m["license_tier"] == "commercial_safe" for m in models_data["models"])

    assert client.post("/api/system/acceleration", json={"commercial_only": False}).status_code == 403
    assert client.post("/api/models/install-recommended", json={"commercial_only": False}).status_code == 403

    comp = client.get("/api/system/compliance")
    assert comp.status_code == 200
    comp_data = comp.json()
    assert comp_data["edition"] == "commercial"
    assert comp_data["commercial_only_locked"] is True
    assert comp_data["overall_commercial_compliant"] is True
    assert comp_data["builtin_micro_models"]["commercial_provenance_compliant"] is True


def test_commercial_cloud_bridge_rejects_non_commercial_worker(tmp_path: Path) -> None:
    cloud = CloudComputeProvider(config_path=tmp_path / "cloud.json")
    cloud.configure(base_url="https://gpu.example.com", token="valid-token-0123456789", enabled=True)
    bridge = CloudSlotBridge(cloud, require_commercial_only=True)

    cloud._cached_capabilities = CloudCapabilities(
        commercial_only=False,
        slots=[
            CloudSlotModelInfo(
                slot="matte",
                model_id="birefnet-hr-matting",
                license="MIT",
                license_tier="commercial_safe",
                commercial_ok=True,
            )
        ],
    )
    assert bridge.resolve_slot_model("matte") is None

    cloud._cached_capabilities = CloudCapabilities(
        commercial_only=True,
        slots=[
            CloudSlotModelInfo(
                slot="matte",
                model_id="birefnet-hr-matting",
                license="MIT",
                license_tier="commercial_safe",
                commercial_ok=True,
            ),
            CloudSlotModelInfo(
                slot="face_restore",
                model_id="osdface-cvpr25-cloud",
                license="Academic Research-Only",
                license_tier="personal_non_commercial",
                commercial_ok=False,
            ),
        ],
    )
    picked = bridge.resolve_slot_model("matte")
    assert picked is not None and picked.model_id == "birefnet-hr-matting"
    assert bridge.resolve_slot_model("face_restore") is None


def test_updater_isolates_commercial_and_personal_release_assets() -> None:
    assets = [
        {
            "name": "Portrait-Craft-Personal_0.5.0_x64-setup.exe",
            "browser_download_url": "https://github.com/org/repo/releases/download/v0.5.0/Portrait-Craft-Personal_0.5.0_x64-setup.exe",
            "size": 1200_000_000,
        },
        {
            "name": "Portrait-Craft-Commercial_0.5.0_x64-setup.exe",
            "browser_download_url": "https://github.com/org/repo/releases/download/v0.5.0/Portrait-Craft-Commercial_0.5.0_x64-setup.exe",
            "size": 45_000_000,
        },
    ]
    comm_name, _, _ = _select_recommended_asset(assets, platform_sys="win32", edition="commercial")
    pers_name, _, _ = _select_recommended_asset(assets, platform_sys="win32", edition="personal")
    assert comm_name == "Portrait-Craft-Commercial_0.5.0_x64-setup.exe"
    assert pers_name == "Portrait-Craft-Personal_0.5.0_x64-setup.exe"
