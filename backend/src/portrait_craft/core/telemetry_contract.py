"""The telemetry v2 wire format. Shared by the sidecar, release tool and standalone receiver."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any

OFFICIAL_TELEMETRY_ENDPOINT_URL = "https://telemetry.fuckclaude.online"
MAX_EVENT_BYTES = 512
MAX_BATCH_BYTES = 4096
MAX_EVENTS = 16
MAX_AGE_SECONDS = 86400
MAX_CLOCK_SKEW = 300
_EVENT_FIELDS = frozenset(
    {
        "schema_version",
        "event_type",
        "event_id",
        "created_at",
        "format",
        "bit_depth",
        "duration_ms",
        "manual_edits",
    }
)
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_ORIGIN = re.compile(rf"https://((?:{_LABEL}\.)+[a-z]{{2,63}})(?::443)?/?", re.ASCII | re.I)
_EVENT_ID = re.compile(r"[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}")


class PayloadTooLarge(ValueError):
    pass


def validate_telemetry_endpoint_url(raw_url: str) -> str:
    """Check syntax without initiating DNS or any other I/O, even in an offline build."""
    match = _ORIGIN.fullmatch(raw_url) if isinstance(raw_url, str) and len(raw_url) <= 266 else None
    if not match:
        raise ValueError("Telemetry requires an HTTPS domain root on port 443.")
    host = match.group(1).lower()
    if (
        len(host) > 253
        or host in {"metadata.goog", "localhost.localdomain"}
        or host.endswith((".local", ".localhost", ".internal", ".lan", ".home", ".arpa", ".onion"))
    ):
        raise ValueError("A public telemetry domain is required.")
    try:
        host.encode("ascii").decode("idna")
    except UnicodeError as exc:
        raise ValueError("Invalid telemetry domain.") from exc
    return "https://" + host


def validate_event(event: Any, *, now: int | None = None) -> None:
    if type(event) is not dict or event.keys() != _EVENT_FIELDS:
        raise ValueError("Unexpected event fields.")
    duration = event["duration_ms"]
    created = event["created_at"]
    now = int(time.time()) if now is None else now
    if not (
        type(event["schema_version"]) is int
        and event["schema_version"] == 2
        and event["event_type"] == "export_completed"
        and type(event["event_id"]) is str
        and _EVENT_ID.fullmatch(event["event_id"])
        and type(created) is int
        and now - MAX_AGE_SECONDS <= created <= now + MAX_CLOCK_SKEW
        and event["format"] in ("jpg", "png", "tiff", "webp")
        and type(event["bit_depth"]) is int
        and event["bit_depth"] in (8, 16)
        and type(event["manual_edits"]) is bool
        and (
            duration is None
            or (
                type(duration) in (int, float)
                and 0 <= duration <= 86_400_000
                and math.isfinite(duration)
                and duration == round(duration, 1)
            )
        )
    ):
        raise ValueError("Invalid export event.")


def encode_batch(events: list[dict[str, Any]]) -> bytes:
    if not 1 <= len(events) <= MAX_EVENTS:
        raise PayloadTooLarge("Invalid batch size.")
    for event in events:
        validate_event(event)
    data = json.dumps({"events": events}, separators=(",", ":"), allow_nan=False).encode("ascii")
    if len(data) > MAX_BATCH_BYTES:
        raise PayloadTooLarge("Batch exceeds byte limit.")
    return data


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate field.")
    return result


def decode_batch(data: bytes) -> list[dict[str, Any]]:
    if len(data) > MAX_BATCH_BYTES:
        raise PayloadTooLarge("Batch exceeds byte limit.")
    # None of the allowed keys or values requires escapes or structural characters.
    # Scan before JSON parsing, bounding both raw per-event bytes and parser depth.
    if not data.isascii() or b"\\" in data:
        raise ValueError("Invalid encoding.")
    depth = 0
    for i, char in enumerate(data):
        if char in b"[{":
            depth += 1
            if depth > 3:
                raise ValueError("Unexpected nesting.")
            if depth == 3:
                start = i
        elif char in b"]}":
            if depth == 3 and i + 1 - start > MAX_EVENT_BYTES:
                raise PayloadTooLarge("Event exceeds byte limit.")
            depth -= 1
            if depth < 0:
                raise ValueError("Unexpected closing delimiter.")
    if depth:
        raise ValueError("Unclosed delimiter.")
    body = json.loads(data.decode("ascii"), object_pairs_hook=_unique_fields)
    if type(body) is not dict or body.keys() != {"events"} or type(body["events"]) is not list:
        raise ValueError("Invalid envelope.")
    events = body["events"]
    if not events:
        raise ValueError("Empty batch.")
    if len(events) > MAX_EVENTS:
        raise PayloadTooLarge("Too many events.")
    for event in events:
        validate_event(event)
    return events
