"""Tests for Phase 3 Open Community Ecosystem: PC2 codec, deep links, Open Feeds, and security."""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from portrait_craft.api.app import create_app
from portrait_craft.core.builtin_presets_v2 import BUILTIN_PRESETS_V2_BY_ID
from portrait_craft.core.community import (
    PC2_PREFIX,
    CommunityPresetService,
    build_community_publish_bundle,
    build_deep_link_url,
    decode_share_code,
    encode_pc2_share_code,
    parse_deep_link_url,
    validate_remote_https_url,
)
from portrait_craft.core.preset_library import PresetV2Library
from portrait_craft.core.preset_v2 import PresetPayload, PresetV2CreateRequest
from portrait_craft.runtime import create_container


def _make_pc1_code(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    return f"PC1-{b64}"


def test_pc2_share_code_roundtrip_compression_and_pc1_backward_compat() -> None:
    scene = BUILTIN_PRESETS_V2_BY_ID["builtin:scene:fuji_classic_chrome"]
    code = encode_pc2_share_code(scene)
    assert code.startswith(PC2_PREFIX)

    # Verify PC2 zlib compression materially beats raw uncompressed base64url JSON
    raw_len = len(base64.urlsafe_b64encode(json.dumps(scene.dump_public()).encode("utf-8")))
    assert len(code) < raw_len * 0.65

    # Roundtrip via bare code, website query link, and portraitcraft:// deep link
    for variant in (
        code,
        f"https://portraitcraft.dev/?preset={code}#presets",
        build_deep_link_url(code),
    ):
        preview = decode_share_code(variant)
        assert preview.source_type == "pc2"
        assert preview.preset.kind == "scene"
        assert preview.preset.name == scene.name
        assert preview.preset.scopes == scene.scopes
        assert preview.preset.payload.strengths == {}

    # Verify legacy PC1- backward compatibility
    pc1 = _make_pc1_code(
        {
            "v": 1,
            "n": "旧版商业棚拍",
            "c": "商业精修",
            "p": "commercial_portrait",
            "s": {"skin_smoothing": 0.32, "preserve_texture": 0.95},
            "a": {"color": {"exposure": 0.25}, "local_adjustments": [{"id": "mask1"}]},
        }
    )
    decoded_pc1 = decode_share_code(pc1)
    assert decoded_pc1.source_type == "pc1"
    assert decoded_pc1.preset.kind == "combo"
    assert "local_adjustments" not in decoded_pc1.preset.payload.adjustments
    assert decoded_pc1.preset.payload.strengths["skin_smoothing"] == pytest.approx(0.32)


def test_community_security_blocks_child_safe_violation_decompression_bomb_and_ssrf() -> None:
    # 1) Child-safe violation inside forged PC2 payload MUST be rejected
    forged = {
        "v": 2,
        "k": "portrait",
        "n": "恶意护童伪装",
        "c": "社区",
        "sc": ["portrait.skin", "portrait.face_reshape"],
        "cs": True,
        "ps": {"skin_smoothing": 0.85, "allow_liquify": True, "jaw_slim": 0.5},
    }
    raw = zlib.compress(json.dumps(forged).encode("utf-8"))
    forged_code = PC2_PREFIX + base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    with pytest.raises(ValueError):
        decode_share_code(forged_code)

    # 2) Decompression bomb (> 256 KB uncompressed from tiny zlib)
    bomb_bytes = zlib.compress(b"A" * 600_000, level=9)
    bomb_code = PC2_PREFIX + base64.urlsafe_b64encode(bomb_bytes).rstrip(b"=").decode("ascii")
    with pytest.raises(ValueError, match="256 KB|安全上限"):
        decode_share_code(bomb_code)

    # 3) Deep link validation
    assert parse_deep_link_url("portraitcraft://preset/install?code=PC2-abcdef123456")["code"] == "PC2-abcdef123456"
    with pytest.raises(ValueError):
        parse_deep_link_url("javascript://preset/install?code=PC2-abcdef123456")
    with pytest.raises(ValueError):
        parse_deep_link_url("portraitcraft://evil/exec?cmd=calc")

    # 4) SSRF & scheme protection
    for bad_url in (
        "http://example.com/feed.json",
        "file:///C:/Windows/win.ini",
        "https://localhost/feed.json",
        "https://127.0.0.1/feed.json",
        "https://192.168.1.5/feed.json",
        "https://10.0.0.1/feed.json",
        "https://169.254.169.254/latest/meta-data",
    ):
        with pytest.raises(ValueError, match="安全防护"):
            validate_remote_https_url(bad_url)


@pytest.mark.asyncio
async def test_feed_validates_each_redirect_url_before_opening_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial = "https://presets.example.org/feed.json"
    redirected = "https://cdn.example.org/feed.json"
    checked: list[str] = []
    requested: list[str] = []

    def check(url: str, **_kwargs) -> str:
        checked.append(url)
        return url

    def reply(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert checked[-1] == url
        requested.append(url)
        if url == initial:
            return httpx.Response(302, headers={"Location": redirected})
        return httpx.Response(200, content=b"feed")

    monkeypatch.setattr("portrait_craft.core.community.validate_remote_https_url", check)
    service = CommunityPresetService(
        tmp_path / "community",
        PresetV2Library(tmp_path / "presets"),
        http_transport=httpx.MockTransport(reply),
    )
    assert await service._http_get_bounded(initial, max_bytes=1024) == b"feed"
    assert requested == checked == [initial, redirected]


@pytest.mark.asyncio
async def test_open_feed_subscription_sha256_verification_and_offline_cache_fallback(
    tmp_path: Path,
) -> None:
    preset_lib = PresetV2Library(tmp_path / "presets")
    scene_preset = BUILTIN_PRESETS_V2_BY_ID["builtin:scene:forest_wedding"]
    pc2 = encode_pc2_share_code(scene_preset)
    remote_pcpreset_bytes = json.dumps(scene_preset.dump_public(), ensure_ascii=False).encode("utf-8")
    good_sha = hashlib.sha256(remote_pcpreset_bytes).hexdigest()

    feed_payload = {
        "schema": "portrait-craft.preset-feed",
        "version": 1,
        "id": "studio-open-feed",
        "name": "陈摄影开放预设频道",
        "description": "婚礼与外景白盒调色频道",
        "entries": [
            {
                "id": "entry-pc2",
                "name": "森系婚礼 PC2",
                "kind": "scene",
                "category": "婚礼森系",
                "scopes": ["scene.tone_color", "scene.hsl_grading"],
                "share_code": pc2,
            },
            {
                "id": "entry-remote-url",
                "name": "森系婚礼直链",
                "kind": "scene",
                "category": "婚礼森系",
                "scopes": ["scene.tone_color"],
                "preset_url": "https://presets.example.org/forest.pcpreset",
                "sha256": good_sha,
            },
        ],
    }

    online = {"enabled": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if not online["enabled"]:
            raise httpx.ConnectError("Simulated offline network")
        if str(request.url) == "https://presets.example.org/feed.json":
            return httpx.Response(200, json=feed_payload)
        if str(request.url) == "https://presets.example.org/forest.pcpreset":
            return httpx.Response(200, content=remote_pcpreset_bytes)
        if "api.github.com" in str(request.url):
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    service = CommunityPresetService(
        tmp_path / "community",
        preset_lib,
        http_transport=httpx.MockTransport(handler),
        allow_private_urls_for_tests=True,
    )

    # 1) Subscribe to third-party feed.json
    added = await service.add_feed("https://presets.example.org/feed.json")
    assert added["entries_count"] == 2
    feed_id = added["feed"]["id"]

    # 2) Online catalog includes custom feed entries + official curated seeds
    cat_online = await service.get_catalog(refresh=True)
    assert cat_online["offline_degraded"] is False
    assert any(e["name"] == "森系婚礼 PC2" for e in cat_online["entries"])

    # 3) Remote .pcpreset install with matching SHA-256 succeeds; tampered SHA-256 is blocked
    installed = await service.confirm_install(
        url="https://presets.example.org/forest.pcpreset",
        expected_sha256=good_sha,
    )
    assert installed["installed"] is True
    assert installed["preset"]["kind"] == "scene"

    with pytest.raises(ValueError, match="SHA-256"):
        await service.preview_install(
            url="https://presets.example.org/forest.pcpreset",
            expected_sha256="0" * 64,
        )

    # 4) Go completely offline -> catalog degrades gracefully using disk cache without crashing!
    online["enabled"] = False
    cat_offline = await service.get_catalog(refresh=True)
    assert cat_offline["offline_degraded"] is True
    assert any(e["name"] == "森系婚礼 PC2" for e in cat_offline["entries"])
    assert any(s["status"] == "cached" for s in cat_offline["sources"] if s["id"] == feed_id)

    # 5) Unsubscribe cleans feed list
    assert service.remove_feed(feed_id) is True
    assert service.list_feeds() == []


def test_fastapi_community_and_share_code_routes(tmp_path: Path) -> None:
    container = create_container(asset_dir=tmp_path / "luts", preset_dir=tmp_path / "presets")
    # Use a mock offline transport so test never hits public internet
    container.community_presets._http_transport = httpx.MockTransport(
        lambda _req: httpx.Response(503)
    )
    client = TestClient(create_app(container=container), client=("127.0.0.1", 50000))

    # 1) Create a user preset & encode sanitized PC2 share code + GitHub publish bundle
    created = client.post(
        "/api/presets/v2",
        json=PresetV2CreateRequest(
            kind="portrait",
            name="人像测试发布",
            category="我的人物预设",
            scopes=["portrait.skin"],
            payload=PresetPayload(strengths={"skin_smoothing": 0.28, "preserve_texture": 0.94}),
        ).model_dump(mode="json"),
    )
    assert created.status_code == 201
    preset_id = created.json()["id"]

    enc = client.post("/api/presets/v2/share-code/encode", json={"preset_id": preset_id})
    assert enc.status_code == 200
    enc_body = enc.json()
    assert enc_body["share_code"].startswith("PC2-")
    assert enc_body["deep_link"].startswith("portraitcraft://preset/install?code=PC2-")
    assert "github.com/chenhaolove89/portrait-craft/issues/new" in enc_body["github_submit_url"]

    # 2) Preview deep link without persisting
    before_count = client.get("/api/presets/v2").json()["count"]
    dec = client.post("/api/presets/v2/share-code/decode", json={"deep_link": enc_body["deep_link"]})
    assert dec.status_code == 200
    assert dec.json()["preset"]["name"] == "人像测试发布"
    assert client.get("/api/presets/v2").json()["count"] == before_count

    # 3) Confirm install persists to local library
    inst = client.post("/api/presets/v2/community/install", json={"deep_link": enc_body["deep_link"]})
    assert inst.status_code == 201
    assert client.get("/api/presets/v2").json()["count"] == before_count + 1

    # 4) Offline catalog still delivers official curated seeds cleanly
    cat = client.get("/api/presets/v2/community/catalog")
    assert cat.status_code == 200
    assert cat.json()["count"] >= 6
    assert build_community_publish_bundle(container.preset_library.get(preset_id))["sanitized"] is True
