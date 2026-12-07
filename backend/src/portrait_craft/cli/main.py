"""Portrait Craft CLI (`portrait-craft doctor | inspect | batch | serve | mcp`)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated, Literal

import typer
import uvicorn

from portrait_craft.api.app import create_app
from portrait_craft.core.edit_settings import EditSettings
from portrait_craft.core.models import (
    BatchRequest,
    ColorMatchSettings,
    ComputeMode,
    ExportRecipe,
)
from portrait_craft.core.original_storage import LocalOriginalStore, S3OriginalStore
from portrait_craft.core.presets import get_preset, parse_export_recipe
from portrait_craft.core.security import is_loopback_host, resolve_admin_token_requirement
from portrait_craft.mcp_server.server import run_mcp_server
from portrait_craft.runtime import create_container

app = typer.Typer(
    name="portrait-craft",
    help="Non-destructive AI-assisted portrait retouching studio CLI.",
    no_args_is_help=True,
)


def _apply_detail_options(
    adjustments: EditSettings,
    *,
    flyaway_removal: bool | None,
    flyaway_strength: float | None,
    teeth_whitening: bool | None,
    teeth_strength: float | None,
    catchlight: bool | None,
    catchlight_strength: float | None,
) -> EditSettings:
    updated = adjustments.model_copy(deep=True)
    options = (
        ("flyaway_removal", flyaway_removal, flyaway_strength),
        ("teeth_whitening", teeth_whitening, teeth_strength),
        ("catchlight", catchlight, catchlight_strength),
    )
    for name, enabled, strength in options:
        changes: dict[str, float | bool] = {}
        if enabled is not None:
            changes["enabled"] = enabled
        if strength is not None:
            changes["strength"] = strength
            if enabled is None:
                changes["enabled"] = strength > 0
        current = getattr(updated.facial_details, name)
        setattr(updated.facial_details, name, current.model_copy(update=changes))
    return updated


@app.command()
def doctor() -> None:
    """Check PhotoCraft, darktable, LightCraft, and compute provider readiness."""

    async def _run() -> dict[str, object]:
        container = create_container()
        return {
            "photocraft": await container.photocraft.doctor(),
            "darktable": await container.darktable.doctor(),
            "lightcraft": await container.lightcraft.doctor(),
            "local_compute": await container.local_compute.healthcheck(),
            "cloud_compute": await container.cloud_compute.healthcheck(),
        }

    report = asyncio.run(_run())
    typer.echo(json.dumps(report, indent=2, ensure_ascii=False))


@app.command()
def inspect(
    folder: Annotated[Path, typer.Argument(help="Folder to inspect read-only")],
    recursive: Annotated[bool, typer.Option("--recursive", help="Scan subfolders")] = False,
    read_root: Annotated[
        list[Path] | None,
        typer.Option("--read-root", help="Optional allowed read root(s)"),
    ] = None,
) -> None:
    """Inspect a portrait folder read-only and print RAW/raster counts."""
    container = create_container(read_roots=read_root)
    result = asyncio.run(container.tools.inspect_folder(str(folder), recursive=recursive))
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command()
def batch(
    input_dir: Annotated[Path, typer.Argument(help="Source portrait folder (read-only)")],
    output_dir: Annotated[
        Path | None,
        typer.Argument(help="Separate destination folder (default: sibling '<input>_retouched')"),
    ] = None,
    preset: Annotated[str | None, typer.Option("--preset", help="Preset name")] = None,
    compute: Annotated[
        ComputeMode,
        typer.Option("--compute", help="Compute provider mode"),
    ] = ComputeMode.LOCAL,
    export_format: Annotated[
        str | None,
        typer.Option("--format", help="Output format: jpg, png, or tiff"),
    ] = None,
    psd: Annotated[bool | None, typer.Option("--psd/--no-psd", help="Assemble PSD via PhotoCraft")] = None,
    proof: Annotated[
        bool | None,
        typer.Option("--proof/--no-proof", help="Generate Before/After comparison proof"),
    ] = None,
    recursive: Annotated[bool, typer.Option("--recursive", help="Scan subfolders")] = False,
    read_root: Annotated[
        list[Path] | None,
        typer.Option("--read-root", help="Optional allowed read root(s)"),
    ] = None,
    write_root: Annotated[
        list[Path] | None,
        typer.Option("--write-root", help="Optional allowed write root(s)"),
    ] = None,
    recipe: Annotated[Path | None, typer.Option("--recipe", help="Saved workbench recipe JSON")] = None,
    bit_depth: Annotated[int | None, typer.Option("--bit-depth", min=8, max=16)] = None,
    tiff_compression: Annotated[str | None, typer.Option("--tiff-compression")] = None,
    quality: Annotated[int | None, typer.Option("--quality", min=1, max=100)] = None,
    max_edge: Annotated[int | None, typer.Option("--max-edge", min=160, max=12000)] = None,
    reference: Annotated[
        Path | None,
        typer.Option("--reference", help="Reference image for LAB color matching"),
    ] = None,
    match_strength: Annotated[
        float,
        typer.Option("--match-strength", min=0.0, max=1.0),
    ] = 0.75,
    histogram_match: Annotated[
        bool,
        typer.Option("--histogram-match/--no-histogram-match"),
    ] = False,
    protect_skin: Annotated[
        bool,
        typer.Option("--protect-skin/--no-protect-skin"),
    ] = True,
    asset_dir: Annotated[
        Path | None,
        typer.Option("--asset-dir", help="Managed LUT asset library (default: .portrait-craft/luts)"),
    ] = None,
    flyaway_removal: Annotated[
        bool | None,
        typer.Option("--flyaway-removal/--no-flyaway-removal", help="Toggle hairline flyaway cleanup"),
    ] = None,
    flyaway_strength: Annotated[
        float | None,
        typer.Option("--flyaway-strength", min=0.0, max=1.0),
    ] = None,
    teeth_whitening: Annotated[
        bool | None,
        typer.Option("--teeth-whitening/--no-teeth-whitening", help="Toggle visible-teeth whitening"),
    ] = None,
    teeth_strength: Annotated[
        float | None,
        typer.Option("--teeth-strength", min=0.0, max=1.0),
    ] = None,
    catchlight: Annotated[
        bool | None,
        typer.Option("--catchlight/--no-catchlight", help="Toggle existing-catchlight enhancement"),
    ] = None,
    catchlight_strength: Annotated[
        float | None,
        typer.Option("--catchlight-strength", min=0.0, max=1.0),
    ] = None,
) -> None:
    """Run a non-destructive batch retouching job from the terminal."""

    try:
        saved = parse_export_recipe(recipe.read_text(encoding="utf-8-sig")) if recipe else ExportRecipe()
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--recipe") from exc
    if bit_depth is not None and bit_depth not in {8, 16}:
        raise typer.BadParameter("PNG and TIFF bit depth must be 8 or 16.", param_hint="--bit-depth")

    async def _run() -> int:
        container = create_container(read_roots=read_root, write_roots=write_root, asset_dir=asset_dir)
        source = input_dir.expanduser().resolve(strict=False)
        destination = output_dir or source.parent / f"{source.name}_retouched"
        color_match = (
            ColorMatchSettings(
                reference_path=str(reference),
                strength=match_strength,
                histogram_match=histogram_match,
                protect_skin=protect_skin,
            )
            if reference
            else None
        )
        detail_options = (
            flyaway_removal,
            flyaway_strength,
            teeth_whitening,
            teeth_strength,
            catchlight,
            catchlight_strength,
        )
        adjustments = saved.adjustments
        if any(value is not None for value in detail_options):
            base_adjustments = adjustments or get_preset(preset or saved.preset).adjustments
            adjustments = _apply_detail_options(
                base_adjustments,
                flyaway_removal=flyaway_removal,
                flyaway_strength=flyaway_strength,
                teeth_whitening=teeth_whitening,
                teeth_strength=teeth_strength,
                catchlight=catchlight,
                catchlight_strength=catchlight_strength,
            )
        req = BatchRequest(
            input_dir=str(input_dir),
            output_dir=str(destination),
            preset=preset or saved.preset,
            strength_overrides=saved.strength_overrides,
            adjustments=adjustments,
            face_edits=saved.face_edits,
            compute_mode=compute,
            export_format=export_format.lower() if export_format else saved.export_format,
            export_bit_depth=bit_depth if bit_depth is not None else saved.export_bit_depth,
            tiff_compression=tiff_compression or saved.tiff_compression,
            export_quality=quality if quality is not None else saved.export_quality,
            export_max_edge=max_edge if max_edge is not None else saved.export_max_edge,
            create_psd=psd if psd is not None else saved.create_psd,
            create_proof=proof if proof is not None else saved.create_proof,
            color_match=color_match if reference else saved.color_match,
            recursive=recursive,
        )
        job = await container.job_manager.submit_batch(req)
        final_job = job
        async for update in container.job_manager.subscribe(job.job_id):
            final_job = update
            typer.echo(
                f"{update.status}: {update.completed_images}/{update.total_images}"
                f" ({update.succeeded_images} succeeded, {update.failed_images} failed)"
                + (f" - {update.current_file}" if update.current_file else ""),
                err=True,
            )
        typer.echo(final_job.model_dump_json(indent=2))
        return 0 if final_job.status in {"completed", "partial_failed"} else 1

    code = asyncio.run(_run())
    raise typer.Exit(code=code)


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind address")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="HTTP/WS port")] = 8765,
    read_root: Annotated[
        list[Path] | None,
        typer.Option("--read-root", help="Optional allowed read root(s)"),
    ] = None,
    write_root: Annotated[
        list[Path] | None,
        typer.Option("--write-root", help="Optional allowed write root(s)"),
    ] = None,
    asset_dir: Annotated[
        Path | None,
        typer.Option("--asset-dir", help="Managed LUT asset library (default: .portrait-craft/luts)"),
    ] = None,
    collaboration_db: Annotated[
        Path | None,
        typer.Option(
            "--collaboration-db",
            envvar="PORTRAIT_CRAFT_COLLABORATION_DB",
            help="Enable account-based sharing with this persistent SQLite database",
        ),
    ] = None,
    object_dir: Annotated[
        Path | None,
        typer.Option(
            "--object-dir", envvar="PORTRAIT_CRAFT_OBJECT_DIR",
            help="Private local directory for shared original bytes",
        ),
    ] = None,
    object_s3_bucket: Annotated[
        str | None,
        typer.Option(
            "--object-s3-bucket", envvar="PORTRAIT_CRAFT_OBJECT_S3_BUCKET",
            help="Private S3-compatible bucket for shared original bytes",
        ),
    ] = None,
    object_s3_prefix: Annotated[
        str,
        typer.Option("--object-s3-prefix", envvar="PORTRAIT_CRAFT_OBJECT_S3_PREFIX"),
    ] = "portrait-craft",
    object_s3_region: Annotated[
        str | None,
        typer.Option("--object-s3-region", envvar="PORTRAIT_CRAFT_OBJECT_S3_REGION"),
    ] = None,
    object_s3_endpoint: Annotated[
        str | None,
        typer.Option("--object-s3-endpoint", envvar="PORTRAIT_CRAFT_OBJECT_S3_ENDPOINT"),
    ] = None,
    max_original_bytes: Annotated[
        int,
        typer.Option(
            "--max-original-bytes", envvar="PORTRAIT_CRAFT_MAX_ORIGINAL_BYTES", min=1,
            help="Maximum original upload size (default: 1 GiB)",
        ),
    ] = 1024 * 1024 * 1024,
    require_admin_token: Annotated[
        bool,
        typer.Option(
            "--require-admin-token", envvar="PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN",
            help="Require the administrator token even for loopback and reverse-proxy requests",
        ),
    ] = False,
) -> None:
    """Start the FastAPI + WebSocket backend server."""
    if object_dir and object_s3_bucket:
        raise typer.BadParameter("Choose either --object-dir or --object-s3-bucket, not both.")
    if (object_dir or object_s3_bucket) and not collaboration_db:
        raise typer.BadParameter("Original storage requires --collaboration-db.")
    requested_admin_token = (
        True if not is_loopback_host(host) else (require_admin_token or None)
    )
    try:
        admin_required = resolve_admin_token_requirement(
            requested_admin_token, os.getenv("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN"),
        )
        original_store = S3OriginalStore(
            object_s3_bucket, prefix=object_s3_prefix,
            region=object_s3_region, endpoint_url=object_s3_endpoint,
        ) if object_s3_bucket else LocalOriginalStore(object_dir) if object_dir else None
        container = create_container(
            read_roots=read_root, write_roots=write_root, asset_dir=asset_dir,
            collaboration_db=collaboration_db, original_store=original_store,
            max_original_bytes=max_original_bytes,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    fastapi_app = create_app(container=container, require_admin_token=admin_required)
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command()
def mcp(
    transport: Annotated[
        Literal["stdio", "streamable-http"],
        typer.Option("--transport", help="MCP transport"),
    ] = "stdio",
    host: Annotated[str, typer.Option("--host", help="HTTP bind address")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="HTTP port")] = 8766,
    read_root: Annotated[
        list[Path] | None,
        typer.Option("--read-root", help="Optional allowed read root(s)"),
    ] = None,
    write_root: Annotated[
        list[Path] | None,
        typer.Option("--write-root", help="Optional allowed write root(s)"),
    ] = None,
) -> None:
    """Run the FastMCP server exposing Portrait Craft tools."""
    run_mcp_server(
        transport=transport,
        host=host,
        port=port,
        read_roots=read_root,
        write_roots=write_root,
    )
