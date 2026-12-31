"""Standalone Oracle Cloud Server receiver for Portrait Craft opt-in training flywheel.

Deploy on your Oracle Cloud instance (Ubuntu / Oracle Linux ARM64 or x86_64):
    export ORACLE_TELEMETRY_INGEST_TOKEN="client-write-only-32-char-token"
    export ORACLE_TELEMETRY_ADMIN_TOKEN="admin-stats-32-char-token"
    export ORACLE_TELEMETRY_STORAGE_DIR="/data/portrait-craft-flywheel"
    uv run --with fastapi --with uvicorn --with python-multipart \
      python scripts/oracle_telemetry_receiver.py --host 127.0.0.1 --port 8900

See `deploy/oracle-telemetry/README.md` for turnkey systemd + Caddy / Cloudflare Tunnel setup.

Features:
- Split constant-time Bearer token roles:
  - `ORACLE_TELEMETRY_INGEST_TOKEN`: client write-only token (`POST /v1/telemetry/ingest` & minimal
    `GET /v1/telemetry/health` ping; cannot read inventory or disk stats)
  - `ORACLE_TELEMETRY_ADMIN_TOKEN` (or legacy `ORACLE_TELEMETRY_TOKEN`): full health & `GET /v1/telemetry/stats`
- Disk free-space circuit breaker (`ORACLE_TELEMETRY_MIN_FREE_GB`, default 5 GB) returning HTTP 507
  before the server disk can fill up
- Per-request bundle size ceiling (`ORACLE_TELEMETRY_MAX_BUNDLE_MB`, default 35 MB) and per-IP sliding
  window rate limiter (`ORACLE_TELEMETRY_RATE_LIMIT_PER_MIN`, default 60 req/min)
- Content-addressed SHA-256 source image deduplication (`sources/<sha256>.webp`) so multiple
  exports or virtual copies of the same photo never duplicate storage on your Oracle disk
- Atomic file writes + locked SQLite WAL catalog & `dataset_manifest.jsonl` index
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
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
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
)

RECEIVER_VERSION = "1.1.0"
MAX_META_JSON_BYTES = 1 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_BUNDLE_MB = 35.0
DEFAULT_MIN_FREE_GB = 5.0
DEFAULT_RATE_LIMIT_PER_MIN = 60

AuthRole = Literal["admin", "ingest"]


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Write bytes atomically via a sibling temp file so interrupted writes never corrupt stored samples."""
    tmp = target.parent / f".{target.name}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window limiter (60s window) with bounded memory."""

    def __init__(self, max_requests_per_minute: int, *, max_tracked_ips: int = 8192) -> None:
        self.max_requests = max(0, int(max_requests_per_minute))
        self.max_tracked_ips = max_tracked_ips
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, client_key: str, *, now: float | None = None) -> bool:
        if self.max_requests <= 0:
            return True
        ts = time.monotonic() if now is None else now
        cutoff = ts - 60.0
        with self._lock:
            if len(self._buckets) >= self.max_tracked_ips and client_key not in self._buckets:
                # Evict stale buckets first to keep memory strictly bounded under scans
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for k in stale:
                    self._buckets.pop(k, None)
                if len(self._buckets) >= self.max_tracked_ips:
                    oldest_key = next(iter(self._buckets))
                    self._buckets.pop(oldest_key, None)

            dq = self._buckets.setdefault(client_key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(ts)
            return True


def _extract_client_ip(request: Request, *, trust_proxy_headers: bool) -> str:
    peer = request.client.host if request.client else "unknown"
    if trust_proxy_headers and peer in {"127.0.0.1", "::1", "localhost", "testclient"}:
        cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
        if cf_ip:
            return cf_ip[:64]
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            first_hop = xff.split(",")[0].strip()
            if first_hop:
                return first_hop[:64]
    return peer


def create_oracle_receiver_app(
    storage_dir: Path,
    *,
    expected_token: str = "",
    ingest_token: str = "",
    admin_token: str = "",
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    max_bundle_bytes: int = int(DEFAULT_MAX_BUNDLE_MB * 1024 * 1024),
    rate_limit_per_minute: int = DEFAULT_RATE_LIMIT_PER_MIN,
    trust_proxy_headers: bool = True,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> FastAPI:
    storage_dir = Path(storage_dir).resolve()
    sources_dir = storage_dir / "sources"
    bundles_dir = storage_dir / "bundles"
    manifest_jsonl = storage_dir / "dataset_manifest.jsonl"
    db_path = storage_dir / "telemetry_catalog.sqlite3"
    sources_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir.mkdir(parents=True, exist_ok=True)

    # Resolve split tokens while preserving full backwards compatibility with legacy `expected_token`.
    effective_admin_token = (admin_token or expected_token).strip()
    effective_ingest_token = ingest_token.strip()
    auth_enabled = bool(effective_admin_token or effective_ingest_token)

    min_free_bytes = max(0, int(float(min_free_gb) * 1024 * 1024 * 1024))
    max_bundle_limit = max(1024 * 1024, int(max_bundle_bytes))
    rate_limiter = _SlidingWindowRateLimiter(rate_limit_per_minute)
    write_lock = threading.Lock()

    def _connect_db() -> sqlite3.Connection:
        return sqlite3.connect(db_path, timeout=15.0)

    with contextlib.closing(_connect_db()) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS samples (
                bundle_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                received_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                camera_model TEXT,
                lens_model TEXT,
                preset TEXT,
                has_manual_strokes INTEGER NOT NULL,
                patch_count INTEGER NOT NULL,
                source_rel_path TEXT,
                bundle_rel_dir TEXT NOT NULL
            )
            """
        )

    def _disk_stats() -> tuple[int, int, bool]:
        usage = disk_usage_fn(storage_dir)
        total = int(getattr(usage, "total", usage[0]))
        free = int(getattr(usage, "free", usage[2]))
        writable = min_free_bytes == 0 or free >= min_free_bytes
        return total, free, writable

    def _extract_bearer(authorization: str | None) -> str:
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        return ""

    def _resolve_role(authorization: str | None) -> AuthRole:
        if not auth_enabled:
            return "admin"
        supplied = _extract_bearer(authorization)
        if not supplied:
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer token.")
        if effective_admin_token and secrets.compare_digest(supplied, effective_admin_token):
            return "admin"
        if effective_ingest_token and secrets.compare_digest(supplied, effective_ingest_token):
            return "ingest"
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token.")

    def verify_ingest_or_admin(authorization: Annotated[str | None, Header()] = None) -> AuthRole:
        return _resolve_role(authorization)

    def verify_admin(authorization: Annotated[str | None, Header()] = None) -> AuthRole:
        role = _resolve_role(authorization)
        if role != "admin":
            raise HTTPException(status_code=403, detail="Admin token required.")
        return role

    def enforce_rate_limit(request: Request) -> None:
        client_ip = _extract_client_ip(request, trust_proxy_headers=trust_proxy_headers)
        if not rate_limiter.check(client_ip):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please retry later.",
                headers={"Retry-After": "60"},
            )

    app = FastAPI(
        title="Portrait Craft Oracle Dataset Flywheel Receiver",
        version=RECEIVER_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/v1/telemetry/health", dependencies=[Depends(enforce_rate_limit)])
    async def health(authorization: Annotated[str | None, Header()] = None) -> dict[str, Any]:
        role = _resolve_role(authorization)
        # Write-only client tokens receive minimal liveness status without leaking fleet metrics or disk info.
        if role == "ingest":
            return {
                "status": "ok",
                "version": RECEIVER_VERSION,
                "role": "ingest",
            }
        with contextlib.closing(_connect_db()) as conn, conn:
            count = int(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0])
            unique_sources = int(conn.execute("SELECT COUNT(DISTINCT source_sha256) FROM samples").fetchone()[0])
        disk_total, disk_free, writable = _disk_stats()
        return {
            "status": "ok" if writable else "degraded_low_disk",
            "version": RECEIVER_VERSION,
            "role": "admin",
            "stored_bundles": count,
            "unique_sources": unique_sources,
            "disk_free_bytes": disk_free,
            "disk_total_bytes": disk_total,
            "storage_writable": writable,
        }

    @app.get("/v1/telemetry/stats", dependencies=[Depends(enforce_rate_limit), Depends(verify_admin)])
    async def stats() -> dict[str, Any]:
        since_24h = (datetime.now(UTC) - timedelta(hours=24)).isoformat()
        with contextlib.closing(_connect_db()) as conn, conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(DISTINCT source_sha256),
                    COALESCE(SUM(has_manual_strokes), 0),
                    COALESCE(SUM(patch_count), 0),
                    MAX(received_at)
                FROM samples
                """
            ).fetchone()
            last_24h = int(
                conn.execute("SELECT COUNT(*) FROM samples WHERE received_at >= ?", (since_24h,)).fetchone()[0]
            )
            mode_rows = conn.execute("SELECT mode, COUNT(*) FROM samples GROUP BY mode").fetchall()
        disk_total, disk_free, writable = _disk_stats()
        return {
            "status": "ok" if writable else "degraded_low_disk",
            "version": RECEIVER_VERSION,
            "stored_bundles": int(row[0] or 0),
            "unique_sources": int(row[1] or 0),
            "manual_stroke_bundles": int(row[2] or 0),
            "total_roi_patches": int(row[3] or 0),
            "bundles_last_24h": last_24h,
            "last_received_at": row[4],
            "modes": {str(m): int(c) for m, c in mode_rows},
            "disk_free_bytes": disk_free,
            "disk_total_bytes": disk_total,
            "min_free_bytes": min_free_bytes,
            "storage_writable": writable,
        }

    @app.post(
        "/v1/telemetry/ingest",
        dependencies=[Depends(enforce_rate_limit), Depends(verify_ingest_or_admin)],
    )
    async def ingest(
        meta_json: Annotated[str, Form()],
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> dict[str, Any]:
        meta_bytes = meta_json.encode("utf-8")
        if len(meta_bytes) > MAX_META_JSON_BYTES:
            raise HTTPException(status_code=413, detail="meta_json exceeds 1 MB limit.")

        _, disk_free, writable = _disk_stats()
        if not writable:
            raise HTTPException(
                status_code=507,
                detail="Insufficient storage remaining on receiver disk.",
            )

        try:
            meta = json.loads(meta_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid meta_json: {exc}") from exc

        if not isinstance(meta, dict):
            raise HTTPException(status_code=422, detail="meta_json must be an object.")
        # Defense-in-depth: refuse any child_safe or anonymous_recipe pixel files even on the server side
        recipe = meta.get("recipe") if isinstance(meta.get("recipe"), dict) else {}
        is_child_safe = bool(recipe.get("child_safe")) or str(meta.get("mode") or "") == "anonymous_recipe"

        raw_id = str(meta.get("bundle_id") or "")
        safe_id = "".join(ch for ch in raw_id if ch.isalnum() or ch in {"_", "-"})[:64]
        if not safe_id:
            raise HTTPException(status_code=422, detail="Invalid bundle_id.")

        patch_name_re = re.compile(r"^patch_[0-7]_(before|after)\.png$")
        staged_files: list[tuple[str, bytes]] = []
        seen_names: set[str] = set()
        source_ref_bytes: bytes | None = None
        total_upload_bytes = len(meta_bytes)
        if files and not is_child_safe:
            for up in files[:12]:
                try:
                    fname = Path(up.filename or "").name
                    if not fname or ".." in fname or fname in seen_names:
                        continue
                    if fname != "source_ref.webp" and not patch_name_re.fullmatch(fname):
                        continue
                    buf = bytearray()
                    file_bytes = 0
                    while True:
                        chunk = await up.read(65536)
                        if not chunk:
                            break
                        file_bytes += len(chunk)
                        if file_bytes > MAX_SINGLE_FILE_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail="Uploaded artifact exceeds 25 MB limit.",
                            )
                        total_upload_bytes += len(chunk)
                        if total_upload_bytes > max_bundle_limit:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Total uploaded bundle exceeds {max_bundle_limit // (1024 * 1024)} MB limit.",
                            )
                        buf.extend(chunk)
                    payload = bytes(buf)
                    seen_names.add(fname)
                    if fname == "source_ref.webp":
                        source_ref_bytes = payload
                    staged_files.append((fname, payload))
                finally:
                    with contextlib.suppress(Exception):
                        await up.close()

        if min_free_bytes > 0 and (disk_free - total_upload_bytes) < min_free_bytes:
            raise HTTPException(
                status_code=507,
                detail="Insufficient storage remaining for incoming bundle.",
            )

        # Always derive content-addressed dedup hash from actual uploaded source_ref.webp bytes
        # rather than trusting client-supplied source_sha256.
        if source_ref_bytes is not None:
            src_sha = hashlib.sha256(source_ref_bytes).hexdigest()
        else:
            raw_client_sha = str(meta.get("source_sha256") or "").strip().lower()
            src_sha = (
                raw_client_sha
                if re.fullmatch(r"[0-9a-f]{64}", raw_client_sha)
                else hashlib.sha256(meta_bytes).hexdigest()
            )

        b_dir = bundles_dir / safe_id
        received_at = datetime.now(UTC).isoformat()
        exif = meta.get("optical_exif") if isinstance(meta.get("optical_exif"), dict) else {}

        with write_lock:
            if b_dir.exists():
                raise HTTPException(status_code=409, detail=f"Bundle '{safe_id}' already exists.")
            with contextlib.closing(_connect_db()) as conn, conn:
                if conn.execute("SELECT 1 FROM samples WHERE bundle_id = ?", (safe_id,)).fetchone() is not None:
                    raise HTTPException(status_code=409, detail=f"Bundle '{safe_id}' already exists.")

                b_dir.mkdir(parents=True, exist_ok=False)
                source_rel_path: str | None = None
                saved_patches = 0
                try:
                    for fname, payload in staged_files:
                        if fname == "source_ref.webp":
                            dedup_file = sources_dir / f"{src_sha}.webp"
                            if not dedup_file.is_file():
                                _atomic_write_bytes(dedup_file, payload)
                            source_rel_path = f"sources/{src_sha}.webp"
                        elif patch_name_re.fullmatch(fname):
                            _atomic_write_bytes(b_dir / fname, payload)
                            if fname.endswith("_after.png"):
                                saved_patches += 1

                    meta["received_at"] = received_at
                    meta["source_sha256"] = src_sha
                    meta["deduplicated_source"] = source_rel_path
                    _atomic_write_bytes(
                        b_dir / "meta.json",
                        json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"),
                    )

                    cursor = conn.execute(
                        """
                        INSERT OR IGNORE INTO samples (
                            bundle_id, created_at, received_at, mode, source_sha256,
                            camera_model, lens_model, preset, has_manual_strokes,
                            patch_count, source_rel_path, bundle_rel_dir
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            safe_id,
                            str(meta.get("created_at") or received_at),
                            received_at,
                            str(meta.get("mode") or "anonymous_recipe"),
                            src_sha,
                            exif.get("camera_model"),
                            exif.get("lens_model"),
                            recipe.get("preset"),
                            1 if meta.get("has_manual_strokes") else 0,
                            saved_patches,
                            source_rel_path,
                            f"bundles/{safe_id}",
                        ),
                    )
                    if cursor.rowcount == 0:
                        raise HTTPException(status_code=409, detail=f"Bundle '{safe_id}' already exists.")
                except Exception:
                    shutil.rmtree(b_dir, ignore_errors=True)
                    raise

            manifest_row = {
                "bundle_id": safe_id,
                "source_sha256": src_sha,
                "source_rel_path": source_rel_path,
                "bundle_rel_dir": f"bundles/{safe_id}",
                "has_manual_strokes": bool(meta.get("has_manual_strokes")),
                "patch_count": saved_patches,
                "preset": recipe.get("preset"),
                "camera_model": exif.get("camera_model"),
            }
            with manifest_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")

        return {
            "accepted": True,
            "bundle_id": safe_id,
            "deduplicated_source": source_rel_path,
            "saved_patches": saved_patches,
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Portrait Craft Oracle Telemetry & Dataset Receiver")
    parser.add_argument("--host", default=os.environ.get("ORACLE_TELEMETRY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=_env_int("ORACLE_TELEMETRY_PORT", 8900))
    parser.add_argument(
        "--storage-dir",
        default=os.environ.get("ORACLE_TELEMETRY_STORAGE_DIR", "./oracle_telemetry_data"),
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=_env_float("ORACLE_TELEMETRY_MIN_FREE_GB", DEFAULT_MIN_FREE_GB),
        help="Reject uploads with HTTP 507 when free disk drops below this threshold in GiB (0 to disable).",
    )
    parser.add_argument(
        "--max-bundle-mb",
        type=float,
        default=_env_float("ORACLE_TELEMETRY_MAX_BUNDLE_MB", DEFAULT_MAX_BUNDLE_MB),
        help="Maximum total payload size per ingest request in MiB.",
    )
    parser.add_argument(
        "--rate-limit",
        type=int,
        default=_env_int("ORACLE_TELEMETRY_RATE_LIMIT_PER_MIN", DEFAULT_RATE_LIMIT_PER_MIN),
        help="Maximum requests per minute per client IP (0 to disable).",
    )
    args = parser.parse_args()

    legacy_token = os.environ.get("ORACLE_TELEMETRY_TOKEN", "").strip()
    ingest_token = os.environ.get("ORACLE_TELEMETRY_INGEST_TOKEN", "").strip()
    admin_token = os.environ.get("ORACLE_TELEMETRY_ADMIN_TOKEN", "").strip()
    if not (legacy_token or ingest_token or admin_token):
        print(
            "[WARNING] No ORACLE_TELEMETRY_INGEST_TOKEN / ORACLE_TELEMETRY_ADMIN_TOKEN / "
            "ORACLE_TELEMETRY_TOKEN configured! Receiver is running UNAUTHENTICATED.",
            file=sys.stderr,
        )

    app = create_oracle_receiver_app(
        Path(args.storage_dir),
        expected_token=legacy_token,
        ingest_token=ingest_token,
        admin_token=admin_token,
        min_free_gb=args.min_free_gb,
        max_bundle_bytes=int(args.max_bundle_mb * 1024 * 1024),
        rate_limit_per_minute=args.rate_limit,
    )
    uvicorn.run(app, host=args.host, port=args.port, access_log=True)


if __name__ == "__main__":
    main()
