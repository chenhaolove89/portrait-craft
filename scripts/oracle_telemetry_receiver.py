"""Single-process Oracle telemetry v2 receiver. See deploy/oracle-telemetry/README.md."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import shutil
import sqlite3
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect

# The installer copies just these two stdlib modules next to this script.
if (Path(__file__).parent / "portrait_craft").is_dir():
    sys.path.insert(0, str(Path(__file__).parent))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend/src"))

from portrait_craft.core.service_auth import matches_bearer, strong_token  # noqa: E402
from portrait_craft.core.telemetry_contract import (  # noqa: E402
    MAX_BATCH_BYTES,
    OFFICIAL_TELEMETRY_ENDPOINT_URL,
    PayloadTooLarge,
    decode_batch,
    validate_telemetry_endpoint_url,
)

DEFAULT_DOMAIN = OFFICIAL_TELEMETRY_ENDPOINT_URL.removeprefix("https://")
RECEIVER_VERSION = "2.0.0"
BODY_TIMEOUT_SECONDS = 5.0
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}


class RateLimiter:
    """Bound global and per-source bursts. At most one source bucket per admitted request."""

    def __init__(self, per_minute: int, global_per_minute: int) -> None:
        if not (1 <= per_minute <= 600 and 1 <= global_per_minute <= 10000):
            raise ValueError("Invalid rate limits.")
        self.per_minute = per_minute
        self.global_per_minute = global_per_minute
        self.salt = secrets.token_bytes(32)
        self.global_queue: deque[tuple[float, bytes]] = deque()
        self.sources: dict[bytes, deque[float]] = {}

    def admit(self, source: str) -> bool:
        # Runs synchronously on the one ASGI event loop, before reading the body.
        now = time.monotonic()
        while self.global_queue and self.global_queue[0][0] <= now - 60:
            _, key = self.global_queue.popleft()
            queue = self.sources[key]
            queue.popleft()
            if not queue:
                del self.sources[key]
        if len(self.global_queue) >= self.global_per_minute or (
            len(self.global_queue) >= 100 and self.global_queue[-100][0] > now - 10
        ):
            return False
        key = hashlib.blake2s(source.encode(), key=self.salt, digest_size=16).digest()
        queue = self.sources.setdefault(key, deque())
        if len(queue) >= self.per_minute or (len(queue) >= 10 and queue[-10] > now - 10):
            return False
        queue.append(now)
        self.global_queue.append((now, key))
        return True


def _source(request: Request, trust_proxy_headers: bool) -> str:
    peer = request.client.host if request.client else "unknown"
    # Only the local Caddy proxy may set this header. Never accept client-provided XFF or CF headers.
    if trust_proxy_headers and peer in {"127.0.0.1", "::1"}:
        values = request.headers.getlist("x-real-ip")
        if len(values) == 1 and "%" not in values[0]:
            with contextlib.suppress(ValueError):
                return str(ipaddress.ip_address(values[0]))
    return peer


async def _read_limited(request: Request) -> bytes:
    headers = request.headers
    if "transfer-encoding" in headers or "content-encoding" in headers:
        raise HTTPException(400, "Unsupported encoding.")
    lengths = headers.getlist("content-length")
    if len(lengths) != 1 or not re.fullmatch("[1-9][0-9]{0,9}", lengths[0]):
        raise HTTPException(411, "A single positive Content-Length is required.")
    size = int(lengths[0])
    if size > MAX_BATCH_BYTES:
        raise HTTPException(413, "Payload too large.")
    types = headers.getlist("content-type")
    if len(types) != 1 or not re.fullmatch(
        r"application/json(?:; *charset=utf-8)?", types[0], re.I
    ):
        raise HTTPException(415, "Only application/json is accepted.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > size:
            raise HTTPException(413, "Body exceeds declared length.")
        data.extend(chunk)
    if len(data) != size:
        raise HTTPException(400, "Incomplete body.")
    return bytes(data)


def create_oracle_receiver_app(
    storage_dir: Path,
    *,
    ingest_token: str = "",
    admin_token: str = "",
    domain: str = DEFAULT_DOMAIN,
    min_free_gb: int = 5,
    max_storage_mb: int = 256,
    daily_events: int = 20000,
    rate_limit_per_minute: int = 30,
    global_rate_limit: int = 600,
    trust_proxy_headers: bool = False,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> FastAPI:
    if validate_telemetry_endpoint_url("https://" + domain) != "https://" + domain:
        raise ValueError("Specify the canonical lowercase telemetry domain.")
    if (
        ingest_token
        and admin_token
        and hmac.compare_digest(ingest_token.encode(), admin_token.encode())
    ):
        raise ValueError("Ingest and admin credentials must be distinct.")
    if not (
        0 < min_free_gb <= 1024 and 1 <= max_storage_mb <= 4096 and 1 <= daily_events <= 1000000
    ):
        raise ValueError("Invalid storage limits.")
    limiter = RateLimiter(rate_limit_per_minute, global_rate_limit)
    storage_dir = Path(storage_dir).resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)
    database = storage_dir / "export_events_v2.sqlite3"
    lock = threading.Lock()
    # Reserve half the budget for SQLite rollback journal pages and headers.
    page_limit = max_storage_mb * 1024 * 1024 // (2 * 4096)
    reserve = int(min_free_gb * 1024**3)

    @contextlib.contextmanager
    def connection():
        with lock, contextlib.closing(sqlite3.connect(database, timeout=2)) as conn, conn:
            conn.execute("PRAGMA page_size=4096")
            if conn.execute(f"PRAGMA max_page_count={page_limit}").fetchone()[0] > page_limit:
                raise sqlite3.OperationalError("Storage budget exceeded.")
            yield conn

    with connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS exports (
                event_id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, received_at INTEGER NOT NULL,
                format TEXT NOT NULL, bit_depth INTEGER NOT NULL, duration_ms REAL,
                manual_edits INTEGER NOT NULL
            ) WITHOUT ROWID
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS receipt_time ON exports(received_at)")

    def prune() -> None:
        with connection() as conn:
            conn.execute(
                "DELETE FROM exports WHERE received_at < ?", (int(time.time()) - 30 * 86400,)
            )

    async def maintenance() -> None:
        while True:
            with contextlib.suppress(sqlite3.Error):
                await asyncio.to_thread(prune)
            await asyncio.sleep(3600)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        task = asyncio.create_task(maintenance())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    app = FastAPI(
        docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan, redirect_slashes=False
    )

    def writable() -> bool:
        return disk_usage_fn(storage_dir).free >= reserve + max_storage_mb * 1024 * 1024

    def append(events: list[dict[str, Any]]) -> None:
        with connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            if not writable():
                raise HTTPException(507, "Storage reserve reached.")
            today = conn.execute(
                "SELECT COUNT(*) FROM exports WHERE received_at >= ?", (now - now % 86400,)
            ).fetchone()[0]
            if today + len(events) > daily_events:
                raise HTTPException(
                    429, "Daily event quota reached.", headers={"Retry-After": "600"}
                )
            conn.executemany(
                "INSERT INTO exports VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        e["event_id"],
                        e["created_at"],
                        now,
                        e["format"],
                        e["bit_depth"],
                        e["duration_ms"],
                        e["manual_edits"],
                    )
                    for e in events
                ],
            )

    def statistics() -> dict[str, Any]:
        with connection() as conn:
            count, manual = conn.execute(
                "SELECT COUNT(*), SUM(manual_edits) FROM exports"
            ).fetchone()
        ok = writable()
        return {
            "status": "ok" if ok else "degraded_low_disk",
            "version": RECEIVER_VERSION,
            "role": "admin",
            "stored_bundles": count,
            "manual_stroke_bundles": manual or 0,
            "storage_writable": ok,
        }

    @app.middleware("http")
    async def protect(request: Request, call_next):
        if not limiter.admit(_source(request, trust_proxy_headers)):
            return JSONResponse(
                {"detail": "Rate limit exceeded."},
                429,
                headers={**SECURITY_HEADERS, "Retry-After": "60"},
            )
        if (
            request.headers.getlist("host") not in ([domain], [domain + ":443"])
            or "origin" in request.headers
            or request.url.query
        ):
            return JSONResponse({"detail": "Invalid origin."}, 400, headers=SECURITY_HEADERS)
        auth = request.headers.getlist("authorization")
        if matches_bearer(auth, ingest_token):
            request.state.role = "ingest"
        elif matches_bearer(auth, admin_token):
            request.state.role = "admin"
        else:
            return JSONResponse({"detail": "Invalid credentials."}, 401, headers=SECURITY_HEADERS)
        try:
            response = await call_next(request)
        except (sqlite3.Error, OSError):
            return JSONResponse({"detail": "Storage unavailable."}, 507, headers=SECURITY_HEADERS)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.get("/v1/telemetry/health")
    async def health(request: Request):
        if request.state.role == "ingest":
            return {"status": "ok", "version": RECEIVER_VERSION, "role": "ingest"}
        return await asyncio.to_thread(statistics)

    @app.get("/v1/telemetry/stats")
    async def stats(request: Request):
        if request.state.role != "admin":
            raise HTTPException(403, "Admin token required.")
        return await asyncio.to_thread(statistics)

    @app.post("/v1/telemetry/ingest")
    async def ingest(request: Request):
        if request.state.role != "ingest":
            raise HTTPException(403, "Write token required.")
        try:
            data = await asyncio.wait_for(_read_limited(request), BODY_TIMEOUT_SECONDS)
            events = decode_batch(data)
            await asyncio.to_thread(append, events)
        except (asyncio.TimeoutError, ClientDisconnect) as exc:  # noqa: UP041 - Ubuntu 22.04 / Python 3.10
            raise HTTPException(408, "Body timeout.") from exc
        except PayloadTooLarge as exc:
            raise HTTPException(413, "Payload too large.") from exc
        except ValueError as exc:
            raise HTTPException(422, "Invalid export event.") from exc
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "Duplicate event.") from exc
        return {"accepted": True, "count": len(events)}

    return app


def main() -> None:
    env = os.environ
    ingest = env.get("ORACLE_TELEMETRY_INGEST_TOKEN", "")
    admin = env.get("ORACLE_TELEMETRY_ADMIN_TOKEN", "")
    if not strong_token(ingest) or not strong_token(admin):
        raise SystemExit("Configure strong, separate INGEST and ADMIN credentials.")
    app = create_oracle_receiver_app(
        Path(env.get("ORACLE_TELEMETRY_STORAGE_DIR", "/data/portrait-craft-flywheel")),
        ingest_token=ingest,
        admin_token=admin,
        domain=env.get("ORACLE_TELEMETRY_DOMAIN", DEFAULT_DOMAIN),
        min_free_gb=int(env.get("ORACLE_TELEMETRY_MIN_FREE_GB", "5")),
        max_storage_mb=int(env.get("ORACLE_TELEMETRY_MAX_STORAGE_MB", "256")),
        daily_events=int(env.get("ORACLE_TELEMETRY_DAILY_EVENTS", "20000")),
        rate_limit_per_minute=int(env.get("ORACLE_TELEMETRY_RATE_LIMIT_PER_MIN", "30")),
        global_rate_limit=int(env.get("ORACLE_TELEMETRY_GLOBAL_RATE", "600")),
        trust_proxy_headers=env.get("ORACLE_TELEMETRY_TRUST_LOCAL_PROXY") == "1",
    )
    uvicorn.run(
        app,
        host="localhost",
        port=int(env.get("ORACLE_TELEMETRY_PORT", "8900")),
        access_log=False,
        proxy_headers=False,
        server_header=False,
        ws="none",
        limit_concurrency=48,
        timeout_keep_alive=5,
        h11_max_incomplete_event_size=8192,
        http="h11",
        log_level="error",
    )


if __name__ == "__main__":
    main()
