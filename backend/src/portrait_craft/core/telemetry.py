"""Opt-in export statistics. The telemetry queue never receives a source path or image."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import math
import os
import re
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.core.models import PresetConfig
from portrait_craft.core.service_auth import strong_token
from portrait_craft.core.telemetry_contract import (
    MAX_BATCH_BYTES,
    OFFICIAL_TELEMETRY_ENDPOINT_URL,
    PayloadTooLarge,
    decode_batch,
    encode_batch,
    validate_telemetry_endpoint_url,
)

TelemetryMode = Literal["off", "anonymous_recipe"]
MAX_QUEUE_BUNDLES = 100
CLIENT_MAX_UPLOADS_PER_10S = 2
CLIENT_MAX_UPLOADS_PER_60S = 8
CLIENT_10S_WINDOW_SECONDS = 10.2
CLIENT_60S_WINDOW_SECONDS = 60.5
BACKOFF_429_DEFAULT_SECONDS = 15.0
BACKOFF_429_MAX_SECONDS = 600.0
BACKOFF_507_SECONDS = 1800.0
BACKOFF_AUTH_SECONDS = 300.0
BACKOFF_TRANSIENT_BASE_SECONDS = 15.0
BACKOFF_TRANSIENT_MAX_SECONDS = 300.0


def _candidate_defaults_files() -> list[Path]:
    """Return candidate paths for build-injected `telemetry_defaults.json` across source and PyInstaller frozen builds."""
    candidates = [Path(__file__).resolve().parent / "telemetry_defaults.json"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        frozen_candidate = Path(meipass) / "portrait_craft" / "core" / "telemetry_defaults.json"
        if frozen_candidate not in candidates:
            candidates.append(frozen_candidate)
    return candidates


def _parse_retry_after_seconds(raw_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (delta-seconds or HTTP-date) into non-negative seconds."""
    if not raw_value:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    try:
        return max(0.0, float(cleaned))
    except ValueError:
        pass
    with contextlib.suppress(Exception):
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, (dt - datetime.now(UTC)).total_seconds())
    return None


def resolve_builtin_telemetry_defaults() -> tuple[str, str]:
    """Bind each injected key to its own origin, including when only the URL is overridden."""
    raw_url = os.getenv("PORTRAIT_CRAFT_TELEMETRY_URL", "")
    key = os.getenv("PORTRAIT_CRAFT_TELEMETRY_KEY", "")
    for path in _candidate_defaults_files():
        if not path.is_file():
            continue
        with contextlib.suppress(ValueError, OSError, TypeError, KeyError):
            data = json.loads(path.read_text(encoding="utf-8"))
            bundled = validate_telemetry_endpoint_url(data["endpoint_url"])
            raw_url = raw_url or bundled
            if not key and validate_telemetry_endpoint_url(raw_url) == bundled:
                key = data["api_key"]
            break
    try:
        url = validate_telemetry_endpoint_url(raw_url or OFFICIAL_TELEMETRY_ENDPOINT_URL)
    except ValueError:
        return OFFICIAL_TELEMETRY_ENDPOINT_URL, ""
    return url, key if isinstance(key, str) and strong_token(key) else ""


class _PublicTransport(httpx.AsyncHTTPTransport):
    """Connect to the checked address directly, retaining the original HTTPS hostname for TLS."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        original = request.url
        host = original.host
        infos = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        addresses = list(dict.fromkeys(ipaddress.ip_address(info[4][0]) for info in infos))
        if not addresses or any(
            not ip.is_global
            or ip.is_multicast
            or ip.is_reserved
            or isinstance(ip, ipaddress.IPv6Address)
            and (ip.ipv4_mapped or ip.sixtofour or ip.teredo or ip.scope_id)
            for ip in addresses
        ):
            raise ValueError("Non-public telemetry destination.")
        request.extensions["sni_hostname"] = host
        request.headers["Host"] = host
        try:
            for address in addresses:
                request.url = original.copy_with(host=str(address))
                try:
                    return await super().handle_async_request(request)
                except httpx.ConnectError:
                    if address == addresses[-1]:
                        raise
        finally:
            request.url = original
        raise ValueError("No telemetry destination.")


class TelemetryConfig(BaseModel):
    """Persisted user configuration for opt-in telemetry."""

    model_config = ConfigDict(extra="forbid", strict=True)

    mode: TelemetryMode = "off"
    endpoint_url: str = OFFICIAL_TELEMETRY_ENDPOINT_URL
    api_key: str = ""
    auto_upload: bool = True


class TelemetryConfigUpdate(BaseModel):
    """API update payload for telemetry preferences."""

    model_config = ConfigDict(extra="forbid", strict=True)

    mode: TelemetryMode | None = None
    endpoint_url: str | None = Field(default=None, max_length=266)
    api_key: str | None = Field(default=None, max_length=128)
    clear_api_key: bool = False
    auto_upload: bool | None = None


class TelemetryStatusResponse(BaseModel):
    """Redacted telemetry configuration and local upload queue status."""

    mode: TelemetryMode
    endpoint_url: str
    has_api_key: bool
    api_key_preview: str
    auto_upload: bool
    queued_bundles: int
    queued_bytes: int
    uploaded_total: int
    skipped_child_safe_total: int
    last_upload_at: str | None = None
    last_error: str | None = None
    backoff_remaining_seconds: int = 0


class TelemetryConnectionTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    endpoint_url: str | None = Field(default=None, max_length=266)
    api_key: str | None = Field(default=None, max_length=128)


class TelemetryConnectionTestResponse(BaseModel):
    ok: bool
    endpoint_url: str
    latency_ms: float
    server_version: str | None = None
    stored_bundles: int | None = None
    message: str


def _mask_key(raw: str) -> str:
    if not raw:
        return ""
    if len(raw) <= 8:
        return "••••••••"
    return f"{raw[:4]}••••{raw[-4:]}"


class TelemetryService:
    """Thread-safe local telemetry queue & Oracle Cloud dataset uploader."""

    def __init__(
        self,
        data_dir: Path,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        max_uploads_per_10s: int = CLIENT_MAX_UPLOADS_PER_10S,
        max_uploads_per_60s: int = CLIENT_MAX_UPLOADS_PER_60S,
        max_bundle_bytes: int = MAX_BATCH_BYTES,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.config_path = self.data_dir / "telemetry_config.json"
        self.stats_path = self.data_dir / "telemetry_stats.json"
        self.queue_dir = self.data_dir / "telemetry_queue_v2"
        self._transport = transport
        self._clock = clock
        self._sleep = sleep_fn
        self._max_uploads_per_10s = max(1, int(max_uploads_per_10s))
        self._max_uploads_per_60s = max(1, int(max_uploads_per_60s))
        self._max_bundle_bytes = min(MAX_BATCH_BYTES, max(1, max_bundle_bytes))
        self._lock = threading.Lock()
        self._uploading_bundles: set[str] = set()
        self._upload_timestamps: deque[float] = deque()
        self._backoff_until: float = 0.0
        self._consecutive_failures: int = 0
        self._flush_lock: asyncio.Lock | None = None
        self._flush_lock_loop: asyncio.AbstractEventLoop | None = None
        self._bg_drain_task: asyncio.Task[Any] | None = None
        self._config = self._load_config()
        self._stats = self._load_stats()

    def _load_config(self) -> TelemetryConfig:
        default_url, default_key = resolve_builtin_telemetry_defaults()
        if self.config_path.is_file():
            with contextlib.suppress(ValueError, OSError, TypeError, AttributeError):
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                # Retire the training mode without carrying consent across protocols.
                for retired in (
                    "max_source_edge",
                    "include_downsampled_source",
                    "include_roi_patches",
                    "strip_sensitive_exif",
                    "exclude_children",
                ):
                    raw.pop(retired, None)
                if raw.get("mode") == "training_flywheel":
                    raw["mode"] = "off"
                url = validate_telemetry_endpoint_url(raw.get("endpoint_url") or default_url)
                raw["endpoint_url"] = url
                if default_key and url == default_url:
                    raw["api_key"] = default_key
                elif not raw.get("api_key") or not strong_token(raw["api_key"]):
                    raw["api_key"] = ""
                return TelemetryConfig.model_validate(raw)
        return TelemetryConfig(endpoint_url=default_url, api_key=default_key)

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=10.0,
            follow_redirects=False,
            trust_env=False,
            headers={"Accept-Encoding": "identity"},
            transport=self._transport or _PublicTransport(trust_env=False),
        )

    def _save_config_locked(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(self._config.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.config_path)

    def _load_stats(self) -> dict[str, Any]:
        if self.stats_path.is_file():
            with contextlib.suppress(Exception):
                data = json.loads(self.stats_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        return {
            "uploaded_total": 0,
            "skipped_child_safe_total": 0,
            "last_upload_at": None,
            "last_error": None,
        }

    def _save_stats_locked(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.stats_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._stats, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.stats_path)

    def _queue_metrics(self) -> tuple[int, int, list[Path]]:
        if not self.queue_dir.is_dir():
            return 0, 0, []
        bundles = []
        total_bytes = 0
        for path in self.queue_dir.glob("*.json"):
            with contextlib.suppress(OSError):
                if path.is_file() and not path.is_symlink():
                    stat = path.stat()
                    total_bytes += stat.st_size
                    bundles.append((stat.st_mtime_ns, path))
        return len(bundles), total_bytes, [path for _, path in sorted(bundles)]

    def _backoff_remaining_locked(self, now: float) -> float:
        return max(0.0, self._backoff_until - now)

    def _compute_throttle_wait_locked(self, now: float) -> float:
        """Compute minimum wait (seconds) required to stay strictly within <= 2/10s and <= 8/60s budgets."""
        cutoff_60 = now - CLIENT_60S_WINDOW_SECONDS
        while self._upload_timestamps and self._upload_timestamps[0] <= cutoff_60:
            self._upload_timestamps.popleft()

        wait_s = 0.0
        if len(self._upload_timestamps) >= self._max_uploads_per_60s:
            idx_60 = len(self._upload_timestamps) - self._max_uploads_per_60s
            wait_s = max(wait_s, self._upload_timestamps[idx_60] + CLIENT_60S_WINDOW_SECONDS - now)

        cutoff_10 = now - CLIENT_10S_WINDOW_SECONDS
        recent_10 = [ts for ts in self._upload_timestamps if ts > cutoff_10]
        if len(recent_10) >= self._max_uploads_per_10s:
            idx_10 = len(recent_10) - self._max_uploads_per_10s
            wait_s = max(wait_s, recent_10[idx_10] + CLIENT_10S_WINDOW_SECONDS - now)

        return max(0.0, wait_s)

    def _get_async_flush_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._flush_lock is None or self._flush_lock_loop is not loop:
            self._flush_lock = asyncio.Lock()
            self._flush_lock_loop = loop
        return self._flush_lock

    @property
    def config(self) -> TelemetryConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def get_status(self) -> TelemetryStatusResponse:
        now = self._clock()
        with self._lock:
            cfg = self._config.model_copy()
            stats = dict(self._stats)
            backoff_rem = math.ceil(self._backoff_remaining_locked(now))
        q_count, q_bytes, _ = self._queue_metrics()
        return TelemetryStatusResponse(
            mode=cfg.mode,
            endpoint_url=cfg.endpoint_url,
            has_api_key=bool(cfg.api_key),
            api_key_preview=_mask_key(cfg.api_key),
            auto_upload=cfg.auto_upload,
            queued_bundles=q_count,
            queued_bytes=q_bytes,
            uploaded_total=int(stats.get("uploaded_total", 0)),
            skipped_child_safe_total=int(stats.get("skipped_child_safe_total", 0)),
            last_upload_at=stats.get("last_upload_at"),
            last_error=stats.get("last_error"),
            backoff_remaining_seconds=backoff_rem,
        )

    def update_config(self, patch: TelemetryConfigUpdate) -> TelemetryStatusResponse:
        with self._lock:
            updates: dict[str, Any] = {}
            if patch.mode is not None:
                updates["mode"] = patch.mode
            if patch.endpoint_url is not None:
                updates["endpoint_url"] = validate_telemetry_endpoint_url(patch.endpoint_url)
                if updates["endpoint_url"] != self._config.endpoint_url:
                    updates["api_key"] = ""
            if patch.clear_api_key:
                updates["api_key"] = ""
            elif patch.api_key:
                if not strong_token(patch.api_key):
                    raise ValueError("请使用高强度写入令牌。")
                updates["api_key"] = patch.api_key
            if patch.auto_upload is not None:
                updates["auto_upload"] = patch.auto_upload
            self._config = self._config.model_copy(update=updates)
            self._save_config_locked()
        return self.get_status()

    def clear_queue(self) -> TelemetryStatusResponse:
        with self._lock:
            for path in self._queue_metrics()[2]:
                path.unlink(missing_ok=True)
            self._backoff_until = 0.0
            self._consecutive_failures = 0
            self._stats["last_error"] = None
            self._save_stats_locked()
        return self.get_status()

    def enqueue_export_sample(
        self, *, preset: PresetConfig, duration_ms: float | None = None
    ) -> str | None:
        with self._lock:
            if self._config.mode == "off":
                return None
            if preset.child_safe:
                self._stats["skipped_child_safe_total"] += 1
                self._save_stats_locked()
                return None
            if duration_ms is not None and not (
                type(duration_ms) in (float, int) and 0 <= duration_ms <= 86_400_000
            ):
                return None
            event_id = uuid4().hex
            edits = preset.adjustments
            event = {
                "schema_version": 2,
                "event_type": "export_completed",
                "event_id": event_id,
                "created_at": int(time.time()),
                "format": preset.export_format,
                "bit_depth": preset.export_bit_depth,
                "duration_ms": None if duration_ms is None else round(duration_ms, 1),
                "manual_edits": bool(
                    edits.repairs or edits.dodge_burn_strokes or edits.liquify_strokes
                ),
            }
            payload = encode_batch([event])
            if len(payload) > self._max_bundle_bytes:
                return None
            self.queue_dir.mkdir(parents=True, exist_ok=True)
            count, _, existing = self._queue_metrics()
            if count >= MAX_QUEUE_BUNDLES:
                oldest = next((p for p in existing if p.name not in self._uploading_bundles), None)
                if oldest is None:
                    return None
                oldest.unlink(missing_ok=True)
            tmp = self.queue_dir / f"{event_id}.tmp"
            tmp.write_bytes(payload)
            tmp.replace(tmp.with_suffix(".json"))
            return event_id

    async def test_connection(
        self,
        *,
        endpoint_url: str | None = None,
        api_key: str | None = None,
    ) -> TelemetryConnectionTestResponse:
        cfg = self.config
        if cfg.mode == "off":
            raise ValueError("遥测已关闭。")
        target = validate_telemetry_endpoint_url(endpoint_url or cfg.endpoint_url)
        token = api_key or (cfg.api_key if target == cfg.endpoint_url else "")
        if token and not strong_token(token):
            raise ValueError("请使用高强度写入令牌。")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        t0 = time.perf_counter()
        version = None
        try:
            async with (
                asyncio.timeout(12),
                self._client() as client,
                client.stream(
                    "GET",
                    f"{target}/v1/telemetry/health",
                    headers=headers,
                ) as response,
            ):
                response.raise_for_status()
                data = bytearray()
                if response.headers.get("content-encoding", "identity") != "identity":
                    raise ValueError("Invalid health encoding.")
                async for chunk in response.aiter_bytes():
                    if len(data) + len(chunk) > 4096:
                        raise ValueError("Invalid health response.")
                    data.extend(chunk)
                body = json.loads(data)
                if body.get("status") != "ok" or body.get("role") != "ingest":
                    raise ValueError("Wrong receiver or token role.")
                if re.fullmatch(r"[0-9]{1,3}(?:[.][0-9]{1,3}){1,2}", str(body.get("version"))):
                    version = str(body["version"])
            ok = True
        except (ValueError, AttributeError, httpx.HTTPError, OSError, TimeoutError, RecursionError):
            ok = False
        return TelemetryConnectionTestResponse(
            ok=ok,
            endpoint_url=target,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            server_version=version,
            message="甲骨文遥测服务连接成功" if ok else "连接失败，请检查 HTTPS 地址和写入令牌。",
        )

    def _apply_backoff_locked(self, delay_seconds: float, message: str) -> int:
        now = self._clock()
        clamped = max(1.0, float(delay_seconds))
        self._backoff_until = max(self._backoff_until, now + clamped)
        self._stats["last_error"] = message
        return math.ceil(self._backoff_until - now)

    async def flush_queue(
        self,
        *,
        max_bundles: int = 20,
        respect_backoff: bool = True,
        max_wait_seconds: float = 12.0,
        trigger_drain_on_throttle: bool = True,
    ) -> dict[str, Any]:
        """Upload queued sanitized bundles serially with <=2/10s & <=8/60s throttling and 429/507 backoff."""
        cfg = self.config
        if cfg.mode == "off" or not strong_token(cfg.api_key):
            raise ValueError("遥测已关闭或缺少有效写入令牌。")
        target = validate_telemetry_endpoint_url(cfg.endpoint_url)
        headers: dict[str, str] = {}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        async with self._get_async_flush_lock():
            now = self._clock()
            with self._lock:
                rem = self._backoff_remaining_locked(now)
                existing_err = self._stats.get("last_error")
            if respect_backoff and rem > 0.0:
                retry_s = math.ceil(rem)
                return {
                    "uploaded": 0,
                    "failed": 0,
                    "error": existing_err
                    or f"服务端正在限流或存储保护冷却中，将在 {retry_s} 秒后重试。",
                    "deferred": True,
                    "throttled": False,
                    "retry_after_seconds": retry_s,
                    "dropped_oversized": 0,
                    "status": self.get_status().model_dump(mode="json"),
                }

            _, _, all_bundles = self._queue_metrics()
            claimed: list[Path] = []
            with self._lock:
                for b_dir in all_bundles:
                    if len(claimed) >= max_bundles:
                        break
                    if b_dir.name in self._uploading_bundles:
                        continue
                    self._uploading_bundles.add(b_dir.name)
                    claimed.append(b_dir)

            uploaded = 0
            failed = 0
            dropped_oversized = 0
            deferred = False
            throttled = False
            retry_after_seconds = 0
            last_err: str | None = None

            try:
                if claimed:
                    async with self._client() as client:
                        for path in claimed:
                            try:
                                with path.open("rb") as fp:
                                    raw = fp.read(self._max_bundle_bytes + 1)
                                if len(raw) > self._max_bundle_bytes:
                                    raise PayloadTooLarge
                                events = decode_batch(raw)
                                if len(events) != 1 or events[0]["event_id"] != path.stem:
                                    raise ValueError("Unexpected queue item.")
                                payload = encode_batch(events)
                            except FileNotFoundError:
                                continue
                            except ValueError as exc:
                                path.unlink(missing_ok=True)
                                if isinstance(exc, PayloadTooLarge):
                                    dropped_oversized += 1
                                continue

                            # Dual-window client rate limiter (<= 2/10s and <= 8/60s).
                            while True:
                                now = self._clock()
                                with self._lock:
                                    backoff_rem = self._backoff_remaining_locked(now)
                                    wait_s = self._compute_throttle_wait_locked(now)
                                if respect_backoff and backoff_rem > 0.0:
                                    deferred = True
                                    retry_after_seconds = math.ceil(backoff_rem)
                                    break
                                if wait_s <= 0.0:
                                    break
                                if wait_s > max_wait_seconds:
                                    throttled = True
                                    retry_after_seconds = math.ceil(wait_s)
                                    break
                                await self._sleep(wait_s)
                                if self.config != cfg:
                                    break

                            if deferred or throttled:
                                break

                            with self._lock:
                                if self._config != cfg or not path.is_file():
                                    break
                                self._upload_timestamps.append(self._clock())
                            try:
                                async with (
                                    asyncio.timeout(15),
                                    client.stream(
                                        "POST",
                                        f"{target}/v1/telemetry/ingest",
                                        content=payload,
                                        headers={**headers, "Content-Type": "application/json"},
                                    ) as resp,
                                ):
                                    status = resp.status_code
                                if status == 409:
                                    # A previous response was lost and the event was already committed.
                                    path.unlink(missing_ok=True)
                                    continue
                                if status == 413:
                                    path.unlink(missing_ok=True)
                                    dropped_oversized += 1
                                    continue
                                if resp.status_code == 429:
                                    failed += 1
                                    deferred = True
                                    parsed_ra = _parse_retry_after_seconds(
                                        resp.headers.get("retry-after")
                                    )
                                    with self._lock:
                                        self._consecutive_failures += 1
                                        exp_wait = BACKOFF_429_DEFAULT_SECONDS * (
                                            2 ** min(self._consecutive_failures - 1, 5)
                                        )
                                        delay = (
                                            max(parsed_ra + 1.0, 12.0)
                                            if parsed_ra is not None
                                            else exp_wait
                                        )
                                        delay = min(BACKOFF_429_MAX_SECONDS, delay)
                                        retry_after_seconds = self._apply_backoff_locked(
                                            delay,
                                            f"服务端限流保护（HTTP 429），已自动退避并在 {math.ceil(delay)} 秒后重试。",
                                        )
                                        last_err = self._stats["last_error"]
                                    break
                                if resp.status_code == 507:
                                    failed += 1
                                    deferred = True
                                    with self._lock:
                                        self._consecutive_failures += 1
                                        retry_after_seconds = self._apply_backoff_locked(
                                            BACKOFF_507_SECONDS,
                                            "服务端存储水位保护已触发（HTTP 507），已暂缓上传，30 分钟后自动重试。",
                                        )
                                        last_err = self._stats["last_error"]
                                    break
                                if resp.status_code in {401, 403}:
                                    failed += 1
                                    deferred = True
                                    with self._lock:
                                        self._consecutive_failures += 1
                                        retry_after_seconds = self._apply_backoff_locked(
                                            BACKOFF_AUTH_SECONDS,
                                            f"遥测鉴权失败（HTTP {resp.status_code}），已暂缓上传。",
                                        )
                                        last_err = self._stats["last_error"]
                                    break

                                resp.raise_for_status()
                                path.unlink(missing_ok=True)
                                uploaded += 1
                                with self._lock:
                                    self._consecutive_failures = 0
                                    self._backoff_until = 0.0
                            except (ValueError, OSError, httpx.HTTPError, TimeoutError):
                                failed += 1
                                deferred = True
                                with self._lock:
                                    self._consecutive_failures += 1
                                    delay = min(
                                        BACKOFF_TRANSIENT_MAX_SECONDS,
                                        BACKOFF_TRANSIENT_BASE_SECONDS
                                        * (2 ** min(self._consecutive_failures - 1, 4)),
                                    )
                                    last_err = "遥测服务暂不可用。"
                                    retry_after_seconds = self._apply_backoff_locked(
                                        delay, last_err
                                    )
                                break
            finally:
                with self._lock:
                    for b_dir in claimed:
                        self._uploading_bundles.discard(b_dir.name)
                    self._stats["uploaded_total"] = (
                        int(self._stats.get("uploaded_total", 0)) + uploaded
                    )
                    if uploaded > 0:
                        self._stats["last_upload_at"] = datetime.now(UTC).isoformat()
                    if uploaded > 0 and failed == 0 and not deferred:
                        self._stats["last_error"] = None
                    elif failed > 0:
                        self._stats["last_error"] = last_err
                    self._save_stats_locked()

        if throttled and trigger_drain_on_throttle:
            self.trigger_background_drain()

        return {
            "uploaded": uploaded,
            "failed": failed,
            "error": last_err,
            "deferred": deferred,
            "throttled": throttled,
            "retry_after_seconds": retry_after_seconds,
            "dropped_oversized": dropped_oversized,
            "status": self.get_status().model_dump(mode="json"),
        }

    def trigger_background_drain(self) -> asyncio.Task[Any] | None:
        """Schedule a single-flight background drainer so batch exports upload serially without hitting rate limits."""
        cfg = self.config
        if cfg.mode == "off" or not cfg.auto_upload or not cfg.api_key:
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        if self._bg_drain_task is not None and not self._bg_drain_task.done():
            return self._bg_drain_task

        async def _drain() -> None:
            with contextlib.suppress(Exception):
                while True:
                    live_cfg = self.config
                    if live_cfg.mode == "off" or not live_cfg.auto_upload or not live_cfg.api_key:
                        break
                    q_count, _, _ = self._queue_metrics()
                    if q_count <= 0:
                        break
                    res = await self.flush_queue(
                        max_bundles=10,
                        respect_backoff=True,
                        max_wait_seconds=65.0,
                        trigger_drain_on_throttle=False,
                    )
                    if res.get("deferred"):
                        # Backoff triggered (429/507/network) — exit quietly without blocking exports.
                        break
                    if (
                        int(res.get("uploaded", 0)) == 0
                        and int(res.get("dropped_oversized", 0)) == 0
                    ):
                        break

        task = loop.create_task(_drain())
        self._bg_drain_task = task

        def _clear_done(done_task: asyncio.Task[Any]) -> None:
            if self._bg_drain_task is done_task:
                self._bg_drain_task = None

        task.add_done_callback(_clear_done)
        return task
