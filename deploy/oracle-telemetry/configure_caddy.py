"""Install a dedicated Caddy site, validating the effective configuration before appending an import."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend/src"))
from portrait_craft.core.telemetry_contract import (  # noqa: E402
    OFFICIAL_TELEMETRY_ENDPOINT_URL,
    validate_telemetry_endpoint_url,
)


def _caddy(command: str, path: Path) -> bytes:
    return subprocess.run(
        ["caddy", command, "--adapter", "caddyfile", "--config", str(path)],
        check=True,
        stdout=subprocess.PIPE,
        timeout=30,
    ).stdout


def configure(root: Path, domain: str, port: int) -> None:
    if (
        validate_telemetry_endpoint_url("https://" + domain) != "https://" + domain
        or not 1024 <= port <= 65535
    ):
        raise ValueError("Invalid canonical telemetry domain or port.")
    default = OFFICIAL_TELEMETRY_ENDPOINT_URL.removeprefix("https://")
    template = Path(__file__).with_name("Caddyfile.example").read_text(encoding="utf-8")
    site = template.replace(default, domain).replace("localhost:8900", f"localhost:{port}").encode()
    snippet = root.with_name("portrait-craft-telemetry.caddy")
    directive = f"import {snippet.name}".encode()
    if root.is_symlink() or snippet.is_symlink():
        raise ValueError("Refusing a symlinked Caddy configuration.")
    current = root.read_bytes() if root.exists() else b""
    if snippet.exists() or directive in current.splitlines():
        if (
            not snippet.exists()
            or snippet.read_bytes() != site
            or current.splitlines().count(directive) != 1
        ):
            raise ValueError("Managed Caddy import or site differs. Review it manually.")
        _caddy("validate", root)
        return

    if current.strip():
        # Caddy expands imports, variables and multi-site addresses. Inspect all host matchers.
        config = json.loads(_caddy("adapt", root))
        pending = [config]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                hosts = item.get("host", [])
                if isinstance(hosts, list) and any(
                    isinstance(host, str)
                    and host.lower().rstrip(".") in {domain, "*." + domain.partition(".")[2], "*"}
                    for host in hosts
                ):
                    raise ValueError("Telemetry host already configured. Review the existing site.")
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)

    suffix = b"\n" + directive + b"\n"
    if root.exists():
        with NamedTemporaryFile(
            dir=root.parent, prefix=".Caddyfile-", suffix=".bak", delete=False
        ) as backup:
            backup.write(current)
    # Never replace another service's fragment. A staged root in the same directory preserves relative imports.
    with snippet.open("xb") as fp:
        fp.write(site)
    try:
        with NamedTemporaryFile(dir=root.parent, prefix=".Caddyfile-", delete=False) as staged:
            staged.write(current + suffix)
        try:
            _caddy("validate", Path(staged.name))
        finally:
            Path(staged.name).unlink(missing_ok=True)
        if root.exists():
            with root.open("r+b") as fp:
                if fp.read() != current:
                    raise ValueError("Caddyfile changed during validation.")
                fp.write(suffix)
                fp.flush()
                os.fsync(fp.fileno())
        else:
            with root.open("xb") as fp:
                fp.write(suffix)
    except BaseException:
        if snippet.read_bytes() == site:
            snippet.unlink()
        raise


if __name__ == "__main__":
    configure(Path("/etc/caddy/Caddyfile"), sys.argv[1], int(sys.argv[2]))
