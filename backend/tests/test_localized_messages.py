"""Compatibility tests for the additive en / zh-CN / ja message contract."""

from pathlib import Path
from string import Formatter

import httpx
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import ImageFont
from pydantic import ValidationError

from portrait_craft.api import personal_models
from portrait_craft.api.app import SocialCardExportRequest, create_app
from portrait_craft.core import art_frame
from portrait_craft.core.id_photo import get_id_photo_specs_catalog
from portrait_craft.core.messages import MESSAGES, accept_language
from portrait_craft.core.models import ExportRecipe
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.updater import UpdateChecker
from portrait_craft.runtime import create_container


def test_language_preferences_and_named_parameters():
    assert accept_language(None) == accept_language("fr") == "en"
    assert accept_language("fr, ja-JP;q=0.8, zh-Hans;q=.9") == "zh-CN"
    assert accept_language("ja;q=0, en;q=bad, zh-CN;q=1.1") == "en"
    assert accept_language("ja, zh-CN, en") == "ja"
    for row in MESSAGES.values():
        assert len(row) == 3 and all(row)
        fields = [sorted(n for _, n, _, _ in Formatter().parse(s) if n) for s in row]
        assert fields[0] == fields[1] == fields[2]


def test_project_legacy_detail_and_validation(tmp_path: Path):
    app = create_app(create_container(data_dir=tmp_path), require_admin_token=False)

    @app.get("/api/remote/test-failure")
    def failure():
        try:
            raise OSError("/private/customer.jpg?token=NOT_PUBLIC")
        except OSError as exc:
            raise HTTPException(422, str(exc)) from exc

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        for lang, expected in [
            ("", "Project not found."),
            ("ja-JP", "プロジェクトが見つかりません。"),
            ("zh-CN", "未找到项目。"),
        ]:
            headers = {"Accept-Language": lang} if lang else {}
            result = client.get("/projects/0000000000000000", headers=headers)
            assert result.status_code == 404
            assert result.headers["Content-Language"] == accept_language(lang)
            assert "Accept-Language" in result.headers["Vary"]
            assert result.json() == {
                "detail": "'This local project does not exist.'",
                "code": "project.not_found", "params": {}, "message": expected,
            }
        result = client.post("/api/system/acceleration", json={"download_mirror": "NOT_PUBLIC"})
        assert result.status_code == 422
        assert result.json()["code"] == "model.mirror"
        assert result.json()["detail"][0]["loc"][-1] == "download_mirror"
        assert "NOT_PUBLIC" not in result.text
        result = client.get("/api/remote/test-failure", headers={"Accept-Language": "ja"})
        assert result.json()["code"] == "remote.failed"
        assert "NOT_PUBLIC" not in result.text and "customer.jpg" not in result.text
        assert isinstance(result.json()["detail"], str)


def test_update_errors_are_localized_without_translating_release_notes(tmp_path: Path):
    checker = UpdateChecker(current_version="0.1.0", transport=httpx.MockTransport(
        lambda req: httpx.Response(502, text="upstream-private")
    ))
    app = create_app(create_container(data_dir=tmp_path), update_checker=checker)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        for lang, word in [("en", "server"), ("ja", "サーバー"), ("zh-CN", "服务器")]:
            result = client.get("/api/system/update-check", headers={"Accept-Language": lang})
            assert result.headers["Content-Language"] == lang
            data = result.json()
            assert data["code"] == "update.http" and data["params"] == {"status": 502}
            assert data["message"] == data["error"]
            assert word in data["message"] and "upstream-private" not in result.text


def test_invalid_edit_context_does_not_echo_validation_inputs(tmp_path: Path):
    app = create_app(create_container(data_dir=tmp_path), require_admin_token=False)
    with (
        TestClient(app, client=("127.0.0.1", 50000)) as client,
        client.websocket_connect("/ws/agent", headers={"Accept-Language": "zh-CN"}) as ws,
    ):
        ws.send_json({"context": {"input_path": {"token": "NOT_PUBLIC"}}})
        error = ws.receive_json()
        assert error["event_type"] == "error"
        assert "NOT_PUBLIC" not in str(error)
        assert error["code"] == "edit.invalid_context" and error["params"] == {}
        assert error["content"] == error["message"] and "编辑" in error["content"]


def test_runtime_diagnostics_hide_private_errors_without_changing_cli(tmp_path: Path, monkeypatch):
    app = create_app(create_container(data_dir=tmp_path), require_admin_token=False)
    run = personal_models.run_personal_doctor

    def invalid_runtime(**kwargs):
        report = run(**kwargs)
        assert {"code", "params", "message"}.isdisjoint(report.model_dump())
        report.runtime_error = "NOT_PUBLIC/runtime_manifest.json"
        return report

    monkeypatch.setattr(personal_models, "run_personal_doctor", invalid_runtime)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        result = client.get("/api/models/personal/doctor", headers={"Accept-Language": "zh-CN"})
        assert result.status_code == 200 and "NOT_PUBLIC" not in result.text
        assert result.headers["Content-Language"] == "zh-CN"
        assert result.json()["code"] == "model.runtime_invalid"
        assert result.json()["message"] == result.json()["runtime_error"]


@pytest.mark.parametrize("layout", ["split_vertical", "side_by_side"])
@pytest.mark.parametrize(("locale", "expected"), [
    (None, ["修前 BEFORE", "精修 AFTER"]), ("en", ["Before", "After"]),
    ("zh-CN", ["修前", "精修"]), ("ja", ["補正前", "補正後"]),
])
def test_card_badges_and_coverage(monkeypatch, layout, locale, expected):
    labels = []
    draw = art_frame._draw_pill_badge_rgba

    def observe(overlay, text, **kwargs):
        labels.append(text)
        if locale:
            assert art_frame._covers_text(kwargs["font"], text)
        return draw(overlay, text, **kwargs)

    monkeypatch.setattr(art_frame, "_draw_pill_badge_rgba", observe)
    photo = WorkingImage(np.full((240, 320, 3), 0.5, dtype=np.float32))
    output = art_frame.build_before_after_promo(photo, photo, layout=layout, locale=locale)
    assert output.size[1] > 240
    if locale and not art_frame._promo_font(14, "".join(expected), bold=True, locale=locale):
        expected = ["Before", "After"]
    assert labels == expected
    assert np.all(photo.rgb == 0.5)


def test_missing_glyph_fallback_and_validated_recipe(monkeypatch):
    assert not art_frame._covers_text(ImageFont.load_default(), "\U0010ffff")
    monkeypatch.setattr(art_frame, "_BOLD_FONT_CANDIDATES", ())
    monkeypatch.setattr(art_frame, "_REGULAR_FONT_CANDIDATES", ())
    assert art_frame._promo_font(14, "修前精修", bold=True, locale="zh-CN") is None
    assert "locale" not in ExportRecipe().model_dump()
    assert SocialCardExportRequest(input_path="x.jpg", locale="ja").locale == "ja"
    with pytest.raises(ValidationError):
        ExportRecipe(locale="unknown")


def test_id_photo_catalog_has_translations_for_every_id():
    catalog = get_id_photo_specs_catalog()
    for item in [*catalog.specs, *catalog.sheets, *catalog.backdrops]:
        assert set(item.display_names) == {"ja", "zh-CN", "en"}
        assert item.display_names["zh-CN"] == item.name
        assert all(item.display_names.values())
