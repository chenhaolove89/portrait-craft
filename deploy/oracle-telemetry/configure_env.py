"""Manage a root-only systemd environment file as data, never as shell code."""

from __future__ import annotations

import http.client
import os
import re
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend/src"))
from portrait_craft.core.service_auth import strong_token  # noqa: E402
from portrait_craft.core.telemetry_contract import (  # noqa: E402
    validate_telemetry_endpoint_url,
)


def check(domain: str, port: int, ingest: str, admin: str) -> None:
    def status(token: str, path: str) -> int:
        headers = {"Host": domain}
        if token:
            headers["Authorization"] = "Bearer " + token
        conn = http.client.HTTPConnection("localhost", port, timeout=2)
        try:
            conn.request("GET", "/v1/telemetry/" + path, headers=headers)
            return conn.getresponse().status
        finally:
            conn.close()

    for _ in range(20):
        try:
            if (
                status("", "health"),
                status(ingest, "health"),
                status(ingest, "stats"),
                status(admin, "stats"),
            ) != (401, 200, 403, 200):
                raise SystemExit("Receiver authentication self-check failed.")
            print("Authentication self-check passed (401, 200, 403, 200).")
            return
        except OSError:
            time.sleep(0.5)
    raise SystemExit("Receiver did not start.")


def main(
    action: str,
    env_file: str,
    domain: str,
    mode: str,
    port: str,
    storage: str,
    reserve: str,
    rate: str,
) -> None:
    path = Path(env_file)
    if path.is_symlink():
        raise SystemExit("Refusing symlinked environment file.")
    values = {
        "DOMAIN": domain,
        "PORT": port,
        "STORAGE_DIR": storage,
        "INGEST_TOKEN": secrets.token_urlsafe(36),
        "ADMIN_TOKEN": secrets.token_urlsafe(36),
        "MIN_FREE_GB": reserve,
        "MAX_STORAGE_MB": "256",
        "DAILY_EVENTS": "20000",
        "RATE_LIMIT_PER_MIN": rate,
        "GLOBAL_RATE": "600",
        "TRUST_LOCAL_PROXY": "1" if mode == "caddy" else "0",
    }
    new = not path.exists()
    if not new:
        existing = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            key, sep, value = line.partition("=")
            key = key.removeprefix("ORACLE_TELEMETRY_")
            if (
                not sep
                or not line.startswith("ORACLE_TELEMETRY_")
                or key in existing
                or key not in values
            ):
                raise SystemExit(
                    "Review the existing environment against env.example before upgrading."
                )
            existing[key] = value
        if values.keys() != existing.keys():
            raise SystemExit(
                "Migrate the existing environment to v2 using env.example. File unchanged."
            )
        values = existing
    if (
        validate_telemetry_endpoint_url("https://" + domain) != "https://" + domain
        or domain != values["DOMAIN"]
        or values["TRUST_LOCAL_PROXY"] != ("1" if mode == "caddy" else "0")
    ):
        raise SystemExit("Review the configured domain and proxy mode.")
    for key, low, high in [
        ("PORT", 1024, 65535),
        ("MIN_FREE_GB", 1, 1024),
        ("MAX_STORAGE_MB", 1, 4096),
        ("DAILY_EVENTS", 1, 1000000),
        ("RATE_LIMIT_PER_MIN", 4, 600),
        ("GLOBAL_RATE", 4, 10000),
    ]:
        if not re.fullmatch("[1-9][0-9]{0,6}", values[key]) or not low <= int(values[key]) <= high:
            raise SystemExit("Invalid " + key)
    storage = values["STORAGE_DIR"]
    if not re.fullmatch(r"(/[a-zA-Z0-9_-][a-zA-Z0-9._-]*){2,}", storage) or Path(
        storage
    ).resolve() != Path(storage):
        raise SystemExit("Use a dedicated, absolute, non-symlinked data directory.")
    ingest, admin = values["INGEST_TOKEN"], values["ADMIN_TOKEN"]
    if not strong_token(ingest) or not strong_token(admin) or secrets.compare_digest(ingest, admin):
        raise SystemExit("Configure strong and distinct tokens.")
    if action == "check":
        if new:
            raise SystemExit("Missing environment file.")
        check(domain, int(values["PORT"]), ingest, admin)
        return
    if new:
        with open(path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as fp:
            for key, value in values.items():
                fp.write(f"ORACLE_TELEMETRY_{key}={value}\n")
    print(values["PORT"], storage)


if __name__ == "__main__":
    main(*sys.argv[1:])
