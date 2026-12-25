"""Standalone deployable Portrait Craft backend server entrypoint.

Supports three deployment roles from a single codebase / Docker image:
  - `all-in-one`: Self-hosted RTX 5090 / studio LAN server (REST API + Priority Queue + Local GPU)
  - `api`:        Stateless cloud control node (REST API + S3 AssetGateway + Remote GPU workers)
  - `worker`:     Dedicated GPU inference node exposing `/v1/capabilities` & `/v1/slots/{slot}`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import uvicorn

from portrait_craft import __version__
from portrait_craft.api.app import create_app
from portrait_craft.api.cloud_worker import create_cloud_worker_app
from portrait_craft.core.asset_gateway import parse_nas_mounts_env
from portrait_craft.core.edition import Edition, ServerMode, get_edition_policy
from portrait_craft.core.licensing import LicenseEnforcer
from portrait_craft.core.original_storage import (
    LocalOriginalStore,
    OriginalStorage,
    S3OriginalStore,
)
from portrait_craft.core.security import is_loopback_host
from portrait_craft.runtime import create_container


def _build_original_storage(data_dir: Path) -> OriginalStorage:
    s3_bucket = os.getenv("PORTRAIT_CRAFT_S3_BUCKET", "").strip()
    if s3_bucket:
        return S3OriginalStore(
            bucket=s3_bucket,
            prefix=os.getenv("PORTRAIT_CRAFT_S3_PREFIX", "portrait-craft").strip(),
            region=os.getenv("PORTRAIT_CRAFT_S3_REGION", "").strip() or None,
            endpoint_url=os.getenv("PORTRAIT_CRAFT_S3_ENDPOINT_URL", "").strip() or None,
        )
    return LocalOriginalStore(data_dir / "assets" / "objects")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="portrait-craft-server",
        description="Portrait Craft standalone deployable backend (RTX 5090 LAN / Cloud SaaS).",
    )
    parser.add_argument(
        "--mode",
        choices=("all-in-one", "api", "worker"),
        default=os.getenv("PORTRAIT_CRAFT_SERVER_MODE", "all-in-one"),
        help="Deployment role (default: all-in-one)",
    )
    parser.add_argument(
        "--edition",
        choices=("commercial", "personal"),
        default=None,
        help="Target edition (commercial builds locked at build time ignore overrides)",
    )
    parser.add_argument("--host", default=os.getenv("PORTRAIT_CRAFT_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORTRAIT_CRAFT_PORT", "8765")))
    parser.add_argument(
        "--data-dir",
        default=os.getenv("PORTRAIT_CRAFT_DATA_DIR", "/data/portrait-craft"),
        help="Persistent directory for databases, uploaded assets, LUTs, and models",
    )
    parser.add_argument(
        "--nas-mount",
        action="append",
        default=[],
        help="Read-only studio NAS mount mapping `alias=/mnt/path` (repeatable)",
    )
    parser.add_argument(
        "--gpu-concurrency",
        type=int,
        default=int(os.getenv("PORTRAIT_CRAFT_GPU_CONCURRENCY", "1")),
        help="Concurrent GPU execution slots for the priority scheduler (default: 1)",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Validate edition policy, license status, storage, and routes, then exit 0",
    )
    return parser


def build_server_app(
    *,
    mode: ServerMode = "all-in-one",
    edition: Edition | None = None,
    data_dir: Path | None = None,
    nas_mounts: dict[str, Path] | None = None,
    gpu_concurrency: int = 1,
    require_admin_token: bool | None = None,
    admin_token: str | None = None,
) -> Any:
    """Build the FastAPI ASGI application for the chosen server deployment mode."""
    policy = get_edition_policy(edition, server_mode=mode)
    resolved_data = (data_dir or Path(os.getenv("PORTRAIT_CRAFT_DATA_DIR", "./.portrait-craft-server"))).resolve()
    resolved_data.mkdir(parents=True, exist_ok=True)

    if mode == "worker":
        return create_cloud_worker_app(
            worker_token=admin_token or os.getenv("PORTRAIT_CRAFT_WORKER_TOKEN"),
            commercial_only=True if policy.commercial_only_locked else None,
        )

    merged_mounts = parse_nas_mounts_env()
    if nas_mounts:
        merged_mounts.update(nas_mounts)

    storage = _build_original_storage(resolved_data)
    allow_local = mode == "all-in-one" and os.getenv("PORTRAIT_CRAFT_ALLOW_LOCAL_PATHS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    managed_read_subdirs: list[Path] = [
        resolved_data / "asset_gateway",
        resolved_data / "assets",
        resolved_data / "ftp_captures",
        resolved_data / "exports",
        *merged_mounts.values(),
    ]
    managed_write_subdirs: list[Path] = [
        resolved_data / "exports",
        resolved_data / "ftp_captures",
    ]
    env_read_raw = os.getenv("PORTRAIT_CRAFT_READ_ROOTS", "").strip()
    env_write_raw = os.getenv("PORTRAIT_CRAFT_WRITE_ROOTS", "").strip()
    if not allow_local:
        configured_read_roots: list[Path] | None = managed_read_subdirs
        configured_write_roots: list[Path] | None = managed_write_subdirs
    else:
        configured_read_roots = (
            [
                *[Path(p.strip()).expanduser().resolve(strict=False) for p in env_read_raw.replace(",", ";").split(";") if p.strip()],
                *managed_read_subdirs,
            ]
            if env_read_raw
            else None
        )
        configured_write_roots = (
            [
                *[Path(p.strip()).expanduser().resolve(strict=False) for p in env_write_raw.replace(",", ";").split(";") if p.strip()],
                *managed_write_subdirs,
            ]
            if env_write_raw
            else None
        )
    container = create_container(
        data_dir=resolved_data,
        read_roots=configured_read_roots,
        write_roots=configured_write_roots,
        asset_dir=resolved_data / "luts",
        preset_dir=resolved_data / "presets",
        review_dir=resolved_data / "reviews",
        project_dir=resolved_data / "projects",
        jobs_db=resolved_data / "jobs.sqlite3",
        collaboration_db=resolved_data / "collaboration.sqlite3",
        original_store=storage,
        nas_mounts=merged_mounts,
        allow_local_asset_paths=allow_local,
        gpu_concurrency=gpu_concurrency,
        license_enforcer=LicenseEnforcer.from_env(data_dir=resolved_data),
        edition=policy.edition,
        server_mode=mode,
    )
    return create_app(
        container=container,
        review_admin_token=admin_token,
        require_admin_token=require_admin_token,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    mode: ServerMode = args.mode
    edition: Edition | None = args.edition
    data_dir = Path(args.data_dir).expanduser().resolve(strict=False)

    cli_mounts: dict[str, Path] = {}
    for raw in args.nas_mount:
        if "=" in raw:
            alias, target = raw.split("=", 1)
            cli_mounts[alias.strip()] = Path(target.strip()).expanduser().resolve(strict=False)

    non_loopback = not is_loopback_host(args.host)
    token_env = (
        os.getenv("PORTRAIT_CRAFT_WORKER_TOKEN", "").strip()
        if mode == "worker"
        else os.getenv("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN", "").strip()
    )
    if non_loopback and not args.self_check and len(token_env) < 32:
        print(
            "Refusing to bind non-loopback host without a >=32-char auth token "
            "(set PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN or PORTRAIT_CRAFT_WORKER_TOKEN).",
            file=sys.stderr,
        )
        return 2

    app = build_server_app(
        mode=mode,
        edition=edition,
        data_dir=data_dir,
        nas_mounts=cli_mounts or None,
        gpu_concurrency=max(1, int(args.gpu_concurrency)),
        require_admin_token=False if args.self_check else (True if non_loopback else None),
        admin_token=token_env or None,
    )

    if args.self_check:
        policy = get_edition_policy(edition, server_mode=mode)
        summary: dict[str, Any] = {
            "status": "ok",
            "version": __version__,
            "edition": policy.edition,
            "locked_by_build": policy.locked_by_build,
            "server_mode": mode,
            "routes": len(app.routes),
            "data_dir": str(data_dir),
        }
        if hasattr(app.state, "container"):
            c = app.state.container
            summary["license"] = c.license_enforcer.public_status()
            summary["nas_mounts"] = c.asset_gateway.list_nas_mounts()
            summary["scheduler"] = c.gpu_scheduler.stats()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
