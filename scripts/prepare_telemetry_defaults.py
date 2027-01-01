"""Generate or clean gitignored `telemetry_defaults.json` during release packaging.

Reads:
  - `PORTRAIT_CRAFT_TELEMETRY_KEY` (write-only ingest Bearer token from GitHub Actions Secret)
  - `PORTRAIT_CRAFT_TELEMETRY_URL` (optional override; defaults to `https://telemetry.fuckclaude.online`)

Never prints any secret token to stdout/stderr. When `PORTRAIT_CRAFT_TELEMETRY_KEY` is unset,
exits cleanly without modifying the source tree so open-source/local builds stay silently unconfigured.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend/src"))
from portrait_craft.core.service_auth import strong_token  # noqa: E402
from portrait_craft.core.telemetry_contract import (  # noqa: E402
    OFFICIAL_TELEMETRY_ENDPOINT_URL,
    validate_telemetry_endpoint_url,
)

DEFAULT_OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "backend"
    / "src"
    / "portrait_craft"
    / "core"
    / "telemetry_defaults.json"
)


def prepare_telemetry_defaults(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    *,
    endpoint_url: str | None = None,
    api_key: str | None = None,
    clean: bool = False,
) -> bool:
    """Write or remove `telemetry_defaults.json`. Returns True if a defaults file was written."""
    target = Path(output_path)
    if clean:
        target.unlink(missing_ok=True)
        return False

    resolved_key = (
        api_key if api_key is not None else os.environ.get("PORTRAIT_CRAFT_TELEMETRY_KEY", "")
    )
    raw_url = (
        endpoint_url if endpoint_url is not None else os.getenv("PORTRAIT_CRAFT_TELEMETRY_URL", "")
    )
    resolved_url = validate_telemetry_endpoint_url(raw_url or OFFICIAL_TELEMETRY_ENDPOINT_URL)
    if target.exists():
        raise ValueError("Refusing to package stale telemetry_defaults.json. Clean it first.")
    if not resolved_key:
        print(
            "[telemetry] PORTRAIT_CRAFT_TELEMETRY_KEY not set — skipping build-time telemetry injection "
            "(open-source build stays silently unconfigured)."
        )
        return False

    if not strong_token(resolved_key):
        raise ValueError("A strong telemetry ingest token is required.")

    payload = {
        "endpoint_url": resolved_url,
        "api_key": resolved_key,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=target.parent, prefix=f"{target.name}.", suffix=".tmp", delete=False
    ) as fp:
        tmp = Path(fp.name)
        try:
            json.dump(payload, fp)
            fp.close()
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"[telemetry] Injected build-time telemetry defaults for {resolved_url} -> {target.name}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare or clean gitignored telemetry_defaults.json for release builds."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for telemetry_defaults.json.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove generated telemetry_defaults.json after packaging.",
    )
    args = parser.parse_args(argv)
    try:
        prepare_telemetry_defaults(args.output, clean=args.clean)
    except ValueError as exc:
        print(f"[telemetry] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
