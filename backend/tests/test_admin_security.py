"""Administrator-token boundaries for reverse proxies and collaboration bootstrap."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from portrait_craft.api.app import create_app
from portrait_craft.cli.main import app as cli
from portrait_craft.runtime import create_container

ADMIN_TOKEN = "test-only-admin-secret-with-32+-characters"
ACCOUNT = {
    "username": "owner",
    "display_name": "摄影师甲",
    "password": "a long test password",
}


def test_protected_loopback_private_api_requires_a_long_admin_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = create_container(project_dir=tmp_path / "projects")
    with pytest.raises(ValueError, match="at least 32 characters"):
        create_app(container, review_admin_token="short", require_admin_token=True)

    monkeypatch.setenv("PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN", "true")
    monkeypatch.setenv("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN", ADMIN_TOKEN)
    # Simulate a public request arriving from a reverse proxy on the same machine.
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        assert client.get("/presets").status_code == 403
        assert client.get(
            "/presets", headers={"X-Review-Admin-Token": "incorrect"},
        ).status_code == 403
        assert client.get(
            "/presets", headers={"X-Review-Admin-Token": ADMIN_TOKEN},
        ).status_code == 200


def test_reverse_proxy_bootstrap_requires_independent_admin_credentials(tmp_path: Path) -> None:
    container = create_container(
        project_dir=tmp_path / "projects",
        collaboration_db=tmp_path / "collaboration" / "accounts.sqlite3",
    )
    app = create_app(container, review_admin_token=ADMIN_TOKEN, require_admin_token=True)
    with TestClient(app, client=("127.0.0.1", 50000)) as proxy:
        assert proxy.post("/collaboration/bootstrap", json=ACCOUNT).status_code == 403
        assert proxy.post(
            "/collaboration/bootstrap", json=ACCOUNT,
            headers={"X-Review-Admin-Token": "incorrect"},
        ).status_code == 403
        initialized = proxy.post(
            "/collaboration/bootstrap", json=ACCOUNT,
            headers={"X-Review-Admin-Token": ADMIN_TOKEN},
        )
        assert initialized.status_code == 201, initialized.text
        assert initialized.json()["user"]["is_admin"] is True
        repeated = proxy.post(
            "/collaboration/bootstrap", json=ACCOUNT,
            headers={"X-Review-Admin-Token": ADMIN_TOKEN},
        )
        assert repeated.status_code == 409
        assert initialized.json()["token"] not in repeated.text
        assert ADMIN_TOKEN not in repeated.text


def test_non_loopback_serve_refuses_missing_secret_before_opening_a_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN", raising=False)
    calls: list[object] = []
    monkeypatch.setattr("portrait_craft.cli.main.uvicorn.run", lambda app, **_: calls.append(app))
    runner = CliRunner()

    rejected = runner.invoke(cli, ["serve", "--host", "0.0.0.0"])
    assert rejected.exit_code != 0
    assert "at least 32 characters" in rejected.output
    assert calls == []

    monkeypatch.setenv("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN", ADMIN_TOKEN)
    accepted = runner.invoke(cli, [
        "serve", "--host", "0.0.0.0",
        "--collaboration-db", str(tmp_path / "accounts.sqlite3"),
        "--asset-dir", str(tmp_path / "luts"),
    ])
    assert accepted.exit_code == 0, accepted.output
    assert len(calls) == 1
    with TestClient(calls[0], client=("127.0.0.1", 50000)) as proxy:
        assert proxy.post("/collaboration/bootstrap", json=ACCOUNT).status_code == 403
        assert proxy.post(
            "/collaboration/bootstrap", json=ACCOUNT,
            headers={"X-Review-Admin-Token": ADMIN_TOKEN},
        ).status_code == 201


def test_localhost_serve_keeps_the_default_loopback_convenience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN", raising=False)
    calls: list[object] = []
    monkeypatch.setattr("portrait_craft.cli.main.uvicorn.run", lambda app, **_: calls.append(app))
    result = CliRunner().invoke(cli, ["serve", "--host", "localhost"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    with TestClient(calls[0], client=("127.0.0.1", 50000)) as local:
        assert local.get("/presets").status_code == 200
