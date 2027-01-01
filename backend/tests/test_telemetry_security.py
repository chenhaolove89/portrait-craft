"""Trust boundaries for the shared telemetry protocol, client, packaging and ASGI receiver."""

from __future__ import annotations

import asyncio
import json
import secrets
import socket
import sqlite3
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.telemetry import (
    TelemetryConfigUpdate,
    TelemetryService,
    _PublicTransport,
    resolve_builtin_telemetry_defaults,
)
from portrait_craft.core.telemetry_contract import (
    MAX_BATCH_BYTES,
    MAX_EVENT_BYTES,
    MAX_EVENTS,
    OFFICIAL_TELEMETRY_ENDPOINT_URL,
    PayloadTooLarge,
    decode_batch,
    encode_batch,
    validate_telemetry_endpoint_url,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import oracle_telemetry_receiver as receiver  # noqa: E402
from prepare_telemetry_defaults import prepare_telemetry_defaults  # noqa: E402

WRITE = secrets.token_urlsafe(32)
ADMIN = secrets.token_urlsafe(32)
AUTH = {"Authorization": f"Bearer {WRITE}"}
ORIGIN = OFFICIAL_TELEMETRY_ENDPOINT_URL
INGEST = "/v1/telemetry/ingest"
HEALTH = "/v1/telemetry/health"
STATS = "/v1/telemetry/stats"


def event(**overrides):
    return {
        "schema_version": 2,
        "event_type": "export_completed",
        "event_id": uuid4().hex,
        "format": "jpg",
        "bit_depth": 8,
        "manual_edits": False,
        "duration_ms": 0.1,
        "created_at": int(time.time()),
        **overrides,
    }


def receiver_client(tmp_path, **settings):
    app = receiver.create_oracle_receiver_app(
        tmp_path, ingest_token=WRITE, admin_token=ADMIN, **settings
    )
    return TestClient(app, base_url=ORIGIN, headers=AUTH)


@pytest.mark.parametrize(
    "url",
    [
        "http://collector.example.com",
        "https://8.8.8.8",
        "https://[2606:4700:4700::1111]",
        "https://127.0.0.1",
        "https://0177.0.0.1",
        "https://0x7f000001",
        "https://2130706433",
        "https://host.localhost",
        "https://metadata.google.internal",
        "https://instance.lan",
        "https://user:secret@a.example.com",
        "https://a.example.com@b.example.com",
        "https://a.example.com:80",
        "https://a.example.com?user=foo",
        "https://a.example.com/#",
        "https://a.example.com//",
        "https://a.example.com/path",
        "https://a.example.com\\@invalid",
        "https://a.example.com\n",
        "https://example..com",
        "https://a_b.example.com",
        "https://-bad.example.org",
        "https://local",
        "https://a.123",
        "https://%31%32%37.0.0.1",
        "https://" + "x" * 64 + ".com",
    ],
)
def test_release_and_client_reject_invalid_origins(url, tmp_path):
    with pytest.raises(ValueError):
        validate_telemetry_endpoint_url(url)
    with pytest.raises(ValueError):
        prepare_telemetry_defaults(tmp_path / "defaults", endpoint_url=url, api_key=WRITE)
    assert not (tmp_path / "defaults").exists()


def test_runtime_override_cannot_redirect_bundled_token(tmp_path, monkeypatch):
    monkeypatch.delenv("PORTRAIT_CRAFT_TELEMETRY_KEY", raising=False)
    path = tmp_path / "portrait_craft/core/telemetry_defaults.json"
    prepare_telemetry_defaults(path, endpoint_url=ORIGIN, api_key=WRITE)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    other = "https://collector.example.org"
    monkeypatch.setenv("PORTRAIT_CRAFT_TELEMETRY_URL", other)
    assert resolve_builtin_telemetry_defaults() == (other, "")
    with pytest.raises(ValueError):
        prepare_telemetry_defaults(path, api_key="")
    with pytest.raises(ValueError):
        prepare_telemetry_defaults(tmp_path / "bad", api_key="insecure")
    monkeypatch.setenv("PORTRAIT_CRAFT_TELEMETRY_KEY", ADMIN)
    assert resolve_builtin_telemetry_defaults() == (other, ADMIN)
    assert validate_telemetry_endpoint_url("https://Collector.example.org:443/") == other


async def test_dns_fails_closed_and_pins_public_address_with_tls_sni(monkeypatch):
    calls = []
    answers = ["93.184.216.34", "127.0.0.1"]

    async def lookup(host, port, **_kwargs):
        calls.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in answers]

    async def connect(_self, request):
        assert request.url.host == "93.184.216.34"
        assert (
            request.extensions["sni_hostname"] == request.headers["host"] == "collector.example.org"
        )
        return httpx.Response(200)

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", connect)
    async with httpx.AsyncClient(transport=_PublicTransport(trust_env=False)) as client:
        for rejected in [
            "127.0.0.1",
            "169.254.169.254",
            "::1",
            "::ffff:127.0.0.1",
            "fe80::1",
            "224.0.0.1",
        ]:
            answers[-1] = rejected
            with pytest.raises(ValueError):
                await client.get("https://collector.example.org")
        answers.clear()
        with pytest.raises(ValueError):
            await client.get("https://collector.example.org")
        answers.append("93.184.216.34")
        calls.clear()
        assert (await client.get("https://collector.example.org")).status_code == 200
        assert calls == ["collector.example.org"]


async def test_off_legacy_queue_and_redirects(tmp_path):
    calls = []

    def redirect(request):
        calls.append(request)
        return httpx.Response(307, headers={"Location": "https://attacker.example.org"})

    legacy = tmp_path / "telemetry_queue/bundle"
    legacy.mkdir(parents=True)
    (legacy / "source_ref.webp").write_bytes(b"legacy")
    (tmp_path / "telemetry_config.json").write_text(
        json.dumps(
            {
                "mode": "training_flywheel",
                "include_roi_patches": True,
                "endpoint_url": ORIGIN,
                "api_key": WRITE,
            }
        )
    )
    service = TelemetryService(tmp_path, transport=httpx.MockTransport(redirect))
    assert service.config.mode == "off"
    assert service.trigger_background_drain() is None
    with pytest.raises(ValueError):
        await service.test_connection()
    with pytest.raises(ValueError):
        await service.flush_queue()
    assert not calls
    service.update_config(TelemetryConfigUpdate(mode="anonymous_recipe"))
    assert service.get_status().queued_bundles == 0
    assert not (await service.test_connection()).ok
    preset = resolve_preset("commercial_portrait")
    for value in [float("nan"), float("inf"), -0.01, 1e20, True]:
        assert service.enqueue_export_sample(preset=preset, duration_ms=value) is None
    service.enqueue_export_sample(preset=preset)
    assert (await service.flush_queue())["failed"] == 1
    assert [str(r.url) for r in calls] == [ORIGIN + HEALTH, ORIGIN + INGEST]
    assert calls[-1].headers["content-type"] == "application/json"
    service.update_config(TelemetryConfigUpdate(endpoint_url="https://other.example.org"))
    assert not service.config.api_key
    service.clear_queue()
    assert (legacy / "source_ref.webp").read_bytes() == b"legacy"


async def test_disabling_while_throttled_stops_drain(tmp_path):
    sent = []

    async def disable(_wait):
        service.update_config(TelemetryConfigUpdate(mode="off"))

    def accept(request):
        sent.append(request)
        return httpx.Response(200)

    service = TelemetryService(
        tmp_path, transport=httpx.MockTransport(accept), sleep_fn=disable, max_uploads_per_10s=1
    )
    service.update_config(TelemetryConfigUpdate(mode="anonymous_recipe", api_key=WRITE))
    for _ in range(2):
        service.enqueue_export_sample(preset=resolve_preset("commercial_portrait"))
    await service.flush_queue()
    assert len(sent) == 1
    assert service.get_status().queued_bundles == 1


@pytest.mark.parametrize(
    "invalid",
    [
        {"extra": True},
        {"extra": {}},
        {"schema_version": 1},
        {"schema_version": 2.0},
        {"event_type": "log"},
        {"event_type": "trace\nprivate"},
        {"event_type": "a" * 300},
        {"event_id": "me@example.org"},
        {"event_id": "a" * 32},
        {"event_id": "192.0.2.1"},
        {"format": "IMG_0001.jpg"},
        {"format": r"C:\Users\name\photo.jpg"},
        {"format": "alice"},
        {"format": "Bearer " + WRITE},
        {"format": ["jpg"]},
        {"format": {}},
        {"bit_depth": True},
        {"bit_depth": 32},
        {"manual_edits": 1},
        {"duration_ms": "100"},
        {"duration_ms": True},
        {"duration_ms": -1},
        {"duration_ms": 1e300},
        {"duration_ms": 0.001},
        {"duration_ms": float("nan")},
        {"duration_ms": float("inf")},
        {"created_at": -1},
        {"created_at": int(time.time()) + 3600},
        {"created_at": int(time.time()) - 90000},
        {"created_at": True},
    ],
)
async def test_both_sides_reject_invalid_events(invalid, tmp_path):
    bad = event(**invalid)
    with pytest.raises(ValueError):
        encode_batch([bad])
    raw = json.dumps({"events": [bad]}).encode()
    response = receiver_client(tmp_path / "server").post(
        INGEST, headers={"Content-Type": "application/json"}, content=raw
    )
    assert response.status_code == 422
    assert WRITE not in response.text

    def unexpected(_request):
        pytest.fail("A corrupt queue entry reached the network")

    service = TelemetryService(tmp_path / "client", transport=httpx.MockTransport(unexpected))
    service.update_config(TelemetryConfigUpdate(mode="anonymous_recipe", api_key=WRITE))
    service.queue_dir.mkdir()
    (service.queue_dir / f"{uuid4().hex}.json").write_bytes(raw)
    assert (await service.flush_queue())["uploaded"] == 0


def test_byte_limits_count_and_json_depth(tmp_path):
    client = receiver_client(tmp_path)
    single = json.dumps(event()).encode()

    def send(data):
        return client.post(
            INGEST, content=data, headers={"Content-Type": "application/json"}
        ).status_code

    for size, status in [(MAX_EVENT_BYTES + 1, 413), (MAX_EVENT_BYTES, 200)]:
        padded = single[:-1] + b" " * (size - len(single)) + b"}"
        assert send(b'{"events":[' + padded + b"]}") == status
    valid = encode_batch([event() for _ in range(MAX_EVENTS)])
    assert send(valid.ljust(MAX_BATCH_BYTES + 1)) == 413
    assert send(valid.ljust(MAX_BATCH_BYTES)) == 200
    many = [event() for _ in range(MAX_EVENTS + 1)]
    with pytest.raises(PayloadTooLarge):
        encode_batch(many)
    assert send(json.dumps({"events": many}, separators=(",", ":")).encode()) == 413
    for malformed in [
        b"[]",
        b'{"events":[]}',
        b'{"events":[{}],"events":[]}',
        b'{"events":[{}],"more":1}',
        b"[" * 1500 + b"]" * 1500,
        b'{"events":[{"event_type":"other",' + single[1:] + b"]}",
    ]:
        with pytest.raises(ValueError):
            decode_batch(malformed)
    assert send(b"[" * 1500 + b"]" * 1500) == 422


def test_headers_replay_atomic_daily_quota_and_private_storage(tmp_path):
    client = receiver_client(tmp_path, daily_events=2)
    e1, e2 = event(), event()
    for headers, status in [
        ({"Host": "attacker.example.org"}, 400),
        ({"Origin": ORIGIN}, 400),
        ({"Content-Type": "text/plain"}, 415),
        ({"Content-Length": "-1"}, 411),
        ({"Content-Encoding": "gzip"}, 400),
        ({"Transfer-Encoding": "chunked"}, 400),
        ({"Content-Length": "1"}, 413),
        ({"Content-Length": "1024"}, 400),
    ]:
        response = client.post(INGEST, json={"events": [e1]}, headers=headers)
        assert response.status_code == status
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"
    assert client.post(INGEST + "?x=1", json={"events": [e1]}).status_code == 400
    assert client.get(HEALTH).status_code == 200
    assert client.get(HEALTH).status_code == 429  # 10 requests in a 10-second burst
    client = receiver_client(tmp_path, daily_events=2)
    assert client.post(INGEST, json={"events": [e1, e1]}).status_code == 409
    assert client.post(INGEST, json={"events": [e1]}).status_code == 200
    # Restart the app to prove replay protection and quotas persist in the database.
    client = receiver_client(tmp_path, daily_events=2)
    assert client.post(INGEST, json={"events": [e1]}).status_code == 409
    assert (
        client.post(
            INGEST, json={"events": [e2]}, headers={"X-Real-IP": "203.0.113.91"}
        ).status_code
        == 200
    )
    assert client.post(INGEST, json={"events": [event()]}).status_code == 429
    db = next(tmp_path.glob("*.sqlite3"))
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM exports").fetchone() == (2,)
    conn.close()
    assert b"203.0.113.91" not in db.read_bytes()
    assert WRITE.encode() not in db.read_bytes()


def test_missing_or_same_token_cannot_grant_admin(tmp_path):
    for weak in ["", "weak", "a" * 48]:
        app = receiver.create_oracle_receiver_app(tmp_path, admin_token=weak)
        client = TestClient(app, base_url=ORIGIN, headers={"Authorization": f"Bearer {weak}"})
        assert client.get(HEALTH).status_code == client.get(STATS).status_code == 401
        assert client.post(INGEST, json={"events": [event()]}).status_code == 401
    with pytest.raises(ValueError):
        receiver.create_oracle_receiver_app(tmp_path, admin_token=WRITE, ingest_token=WRITE)
    app = receiver.create_oracle_receiver_app(tmp_path, ingest_token=WRITE)
    client = TestClient(app, base_url=ORIGIN, headers=AUTH)
    assert client.get(STATS).status_code == 403
    assert client.get(HEALTH, headers=[("Authorization", f"Bearer {WRITE}")] * 2).status_code == 401


async def test_slow_body_missing_length_and_spoofed_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(receiver, "BODY_TIMEOUT_SECONDS", 0.05)
    app = receiver.create_oracle_receiver_app(
        tmp_path, ingest_token=WRITE, trust_proxy_headers=True, rate_limit_per_minute=2
    )

    async def slow():
        await asyncio.sleep(1)
        yield b"{}"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("203.0.113.98", 1234)),
        base_url=ORIGIN,
        headers=AUTH,
    ) as client:
        headers = {"content-length": "2", "content-type": "application/json"}
        assert (await client.post(INGEST, content=slow(), headers=headers)).status_code == 408
        missing = client.build_request("POST", INGEST, content=b"{}", headers=headers)
        del missing.headers["Content-Length"]
        assert (await client.send(missing)).status_code == 411
        forged = {
            "X-Real-IP": "203.0.113.99",
            "X-Forwarded-For": "other",
            "CF-Connecting-IP": "other",
        }
        assert (await client.get(HEALTH, headers=forged)).status_code == 429


def test_storage_budget_enforced_by_database_and_startup_refuses_weak_token(tmp_path, monkeypatch):
    monkeypatch.setenv("ORACLE_TELEMETRY_INGEST_TOKEN", WRITE)
    monkeypatch.delenv("ORACLE_TELEMETRY_ADMIN_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="strong"):
        receiver.main()
    client = receiver_client(tmp_path, max_storage_mb=1)
    db = next(tmp_path.glob("*.sqlite3"))
    # Simulate an existing database above the new budget. No writes should succeed.
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE ballast (data BLOB)")
        conn.execute("INSERT INTO ballast VALUES (zeroblob(524288))")
    conn.close()
    response = client.post(INGEST, json={"events": [event()]})
    assert response.status_code == 507
    assert response.headers["cache-control"] == "no-store"


def test_burst_budgets_expire_and_sources_are_not_persisted(monkeypatch):
    now = 0.0
    monkeypatch.setattr(receiver.time, "monotonic", lambda: now)
    limiter = receiver.RateLimiter(30, 600)
    for i in range(100):
        assert limiter.admit(f"source-{i}")
    assert not limiter.admit("source-fresh")
    assert all(isinstance(key, bytes) and len(key) == 16 for key in limiter.sources)
    now = 10.1
    assert limiter.admit("source-fresh")
    now = 70.2
    assert limiter.admit("source-0")
    assert len(limiter.sources) == len(limiter.global_queue) == 1
