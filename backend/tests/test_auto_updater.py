"""Unit and API tests for GitHub Releases automatic update checker."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from portrait_craft.api.app import create_app
from portrait_craft.core.updater import (
    UpdateChecker,
    is_newer_version,
    is_prerelease_version,
    parse_semver,
)
from portrait_craft.runtime import create_container


def test_semver_parsing_and_comparison() -> None:
    assert parse_semver("v0.1.0") == (0, 1, 0, 1, "")
    assert parse_semver("0.2") == (0, 2, 0, 1, "")
    assert parse_semver("v0.2.0-rc.1") == (0, 2, 0, 0, "rc.1")
    assert parse_semver("not-a-version") is None

    assert is_newer_version("v0.2.0", "0.1.0") is True
    assert is_newer_version("0.1.1", "0.1.0") is True
    assert is_newer_version("0.2.0", "0.2.0-rc.1") is True
    assert is_newer_version("v0.1.0", "0.1.0") is False
    assert is_newer_version("0.0.9", "0.1.0") is False
    assert is_newer_version("invalid", "0.1.0") is False


@pytest.mark.asyncio
async def test_update_checker_detects_newer_release_selects_installer_and_caches() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path.endswith("/releases/latest")
        return httpx.Response(
            200,
            json={
                "tag_name": "v0.2.0",
                "name": "Portrait Craft v0.2.0",
                "html_url": "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.2.0",
                "published_at": "2026-12-09T08:00:00Z",
                "prerelease": False,
                "body": "## Highlights\n- Built-in LibRaw\n- WebGL2 60fps darkroom preview",
                "assets": [
                    {
                        "name": "SHA256SUMS.txt",
                        "size": 512,
                        "browser_download_url": "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.2.0/SHA256SUMS.txt",
                    },
                    {
                        "name": "Portrait.Craft_0.2.0_x64_en-US.msi",
                        "size": 195_000_000,
                        "browser_download_url": "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.2.0/Portrait.Craft_0.2.0_x64_en-US.msi",
                    },
                    {
                        "name": "Portrait.Craft_0.2.0_x64-setup.exe",
                        "size": 182_000_000,
                        "browser_download_url": "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.2.0/Portrait.Craft_0.2.0_x64-setup.exe",
                    },
                ],
            },
        )

    checker = UpdateChecker(
        current_version="0.1.0",
        ttl_seconds=900.0,
        transport=httpx.MockTransport(handler),
    )

    first = await checker.check(platform_sys="win32")
    assert first.checked is True
    assert first.update_available is True
    assert first.latest_version == "0.2.0"
    assert first.recommended_asset_name == "Portrait.Craft_0.2.0_x64-setup.exe"
    assert first.recommended_asset_url is not None
    assert first.recommended_asset_url.startswith("https://")
    assert first.recommended_asset_size_bytes == 182_000_000
    assert calls == 1

    # Second non-forced check hits TTL cache
    second = await checker.check(platform_sys="win32")
    assert second.latest_version == "0.2.0"
    assert calls == 1

    # Forced check bypasses cache
    third = await checker.check(force=True, platform_sys="win32")
    assert third.update_available is True
    assert calls == 2


@pytest.mark.asyncio
async def test_update_checker_handles_no_release_404_and_offline_gracefully() -> None:
    checker_404 = UpdateChecker(
        current_version="0.1.0",
        transport=httpx.MockTransport(lambda _req: httpx.Response(404, json={"message": "Not Found"})),
    )
    res_404 = await checker_404.check()
    assert res_404.checked is True
    assert res_404.update_available is False
    assert res_404.latest_version == "0.1.0"
    assert res_404.error is None

    def raise_offline(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network unreachable")

    checker_offline = UpdateChecker(
        current_version="0.1.0",
        transport=httpx.MockTransport(raise_offline),
    )
    res_offline = await checker_offline.check()
    assert res_offline.checked is False
    assert res_offline.update_available is False
    assert res_offline.error is not None


@pytest.mark.parametrize(("current", "beta"), [("0.4.1", False), ("0.4.2b1", True)])
def test_update_api_defaults_to_installed_channel_and_respects_overrides(tmp_path, current, beta) -> None:
    def release(tag: str, prerelease: bool) -> dict:
        return {
            "tag_name": tag,
            "prerelease": prerelease,
            "assets": [
                {"name": name, "browser_download_url": f"https://example.com/{tag}/{name}"}
                for name in ("app-setup.exe", "app-arm64.dmg", "app.AppImage")
            ],
        }

    stable = release("v0.4.1", False)
    preview = release("v0.4.2-beta.2", True)

    def respond(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/latest"):
            return httpx.Response(200, json=stable)
        return httpx.Response(200, json=[preview, stable])

    checker = UpdateChecker(current_version=current, transport=httpx.MockTransport(respond))
    client = TestClient(
        create_app(create_container(data_dir=tmp_path), update_checker=checker),
        client=("127.0.0.1", 50000),
    )
    for query, expected_beta in (
        ("", beta),
        ("?force=true", beta),
        ("?include_prerelease=false", False),
        ("?include_prerelease=true", True),
        ("", beta),
    ):
        response = client.get(f"/api/system/update-check{query}")
        assert response.status_code == 200
        data = response.json()
        assert data["latest_version"] == ("0.4.2-beta.2" if expected_beta else "0.4.1")
        assert data["update_available"] is expected_beta
        assert f"/v{data['latest_version']}/" in data["recommended_asset_url"]


def test_api_system_update_check_endpoint(tmp_path) -> None:
    checker = UpdateChecker(
        current_version="0.1.0",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "tag_name": "v0.1.5",
                    "name": "v0.1.5",
                    "html_url": "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.1.5",
                    "published_at": "2026-12-09T10:00:00Z",
                    "prerelease": False,
                    "body": "Bug fixes and speedups",
                    "assets": [
                        {"name": "app-arm64.dmg", "browser_download_url": "https://example.com/app-arm64.dmg"},
                    ],
                },
            ),
        ),
    )
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    client = TestClient(
        create_app(container, update_checker=checker),
        client=("127.0.0.1", 50000),
    )

    resp = client.get("/api/system/update-check?force=true")
    assert resp.status_code == 200
    data = resp.json()
    assert data["current_version"] == "0.1.0"
    assert data["latest_version"] == "0.1.5"
    assert data["update_available"] is True
    assert data["checked"] is True


@pytest.mark.asyncio
async def test_apple_preview_only_offers_releases_with_mac_downloads() -> None:
    def release(tag: str, name: str) -> dict:
        return {
            "tag_name": tag, "prerelease": True,
            "assets": [{"name": name, "browser_download_url": f"https://example.com/{name}"}],
        }

    data = [release("v0.5.0-beta.5", "win-setup.exe"), release("mac-preview-0.4.2-beta.3", "app-arm64.dmg")]
    checker = UpdateChecker(
        current_version="0.4.2b2", transport=httpx.MockTransport(lambda _: httpx.Response(200, json=data)),
    )
    mac = await checker.check(platform_sys="darwin")
    assert mac.update_available and mac.latest_version == "0.4.2-beta.3"
    assert mac.recommended_asset_name == "app-arm64.dmg"
    win = await checker.check(platform_sys="win32")
    assert win.recommended_asset_name == "win-setup.exe"
    data.pop()
    assert not (await checker.check(force=True, platform_sys="darwin")).update_available


def test_pep440_and_numeric_prerelease_semver_comparison() -> None:
    assert parse_semver("0.5.0b1") == (0, 5, 0, 0, "beta.1")
    assert parse_semver("0.5.0rc2") == (0, 5, 0, 0, "rc.2")
    assert parse_semver("0.5.0a3") == (0, 5, 0, 0, "alpha.3")
    assert is_prerelease_version("0.5.0b1") is True
    assert is_prerelease_version("0.5.0-beta.1") is True
    assert is_prerelease_version("0.5.0") is False

    # PEP 440 beta1 equals SemVer beta.1 (never self-prompts)
    assert is_newer_version("v0.5.0-beta.1", "0.5.0b1") is False
    assert is_newer_version("v0.5.0-beta.2", "0.5.0b1") is True
    # Numeric prerelease comparison: beta.10 > beta.2, rc.1 > beta.10, stable > rc.1
    assert is_newer_version("v0.5.0-beta.10", "0.5.0-beta.2") is True
    assert is_newer_version("v0.5.0-rc.1", "0.5.0-beta.10") is True
    assert is_newer_version("v0.5.0", "0.5.0-rc.1") is True
    # Beta never downgrades to older stable
    assert is_newer_version("v0.4.0", "0.5.0b1") is False


@pytest.mark.asyncio
async def test_update_checker_auto_routes_stable_and_beta_channels() -> None:
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path.endswith("/releases/latest"):
            return httpx.Response(
                200,
                json={
                    "tag_name": "v0.4.0",
                    "name": "v0.4.0",
                    "html_url": "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.0",
                    "prerelease": False,
                    "assets": [],
                },
            )
        return httpx.Response(
            200,
            json=[
                {
                    "tag_name": "v0.5.0-beta.99",
                    "draft": True,
                    "prerelease": True,
                    "html_url": "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.5.0-beta.99",
                    "assets": [],
                },
                {
                    "tag_name": "v0.5.0-beta.10",
                    "name": "v0.5.0-beta.10",
                    "draft": False,
                    "prerelease": True,
                    "html_url": "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.5.0-beta.10",
                    "assets": [
                        {
                            "name": "Portrait.Craft_0.5.0-beta.10_x64-setup.exe",
                            "size": 1_500_000_000,
                            "browser_download_url": "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.5.0-beta.10/Portrait.Craft_0.5.0-beta.10_x64-setup.exe",
                        }
                    ],
                },
                {
                    "tag_name": "v0.5.0-beta.2",
                    "draft": False,
                    "prerelease": True,
                    "html_url": "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.5.0-beta.2",
                    "assets": [],
                },
                {
                    "tag_name": "v0.4.0",
                    "draft": False,
                    "prerelease": False,
                    "html_url": "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.0",
                    "assets": [],
                },
            ],
        )

    # 1) Stable build only queries /releases/latest and ignores beta prereleases
    stable_checker = UpdateChecker(current_version="0.4.0", transport=httpx.MockTransport(handler))
    stable_res = await stable_checker.check(platform_sys="win32")
    assert stable_res.checked is True
    assert stable_res.update_available is False
    assert stable_res.latest_version == "0.4.0"
    assert requested_paths[-1].endswith("/releases/latest")

    # 2) Beta build (PEP 440 0.5.0b2) automatically queries /releases list and finds beta.10 (skipping draft beta.99)
    beta_checker = UpdateChecker(current_version="0.5.0b2", transport=httpx.MockTransport(handler))
    beta_res = await beta_checker.check(platform_sys="win32")
    assert beta_res.checked is True
    assert beta_res.update_available is True
    assert beta_res.latest_version == "0.5.0-beta.10"
    assert beta_res.recommended_asset_name == "Portrait.Craft_0.5.0-beta.10_x64-setup.exe"
    assert requested_paths[-1].endswith("/releases")

    # 3) Beta build promotes automatically to stable v0.5.0 once released
    def stable_graduated_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "tag_name": "v0.5.0",
                    "draft": False,
                    "prerelease": False,
                    "html_url": "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.5.0",
                    "assets": [],
                },
                {
                    "tag_name": "v0.5.0-beta.10",
                    "draft": False,
                    "prerelease": True,
                    "html_url": "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.5.0-beta.10",
                    "assets": [],
                },
            ],
        )

    grad_checker = UpdateChecker(
        current_version="0.5.0b10",
        transport=httpx.MockTransport(stable_graduated_handler),
    )
    grad_res = await grad_checker.check(platform_sys="win32")
    assert grad_res.update_available is True
    assert grad_res.latest_version == "0.5.0"
