"""Portrait Craft CLI (`portrait-craft doctor | inspect | batch | serve | mcp`)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated, Literal

import typer
import uvicorn
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.benchmark import BenchmarkReport, run_benchmark
from portrait_craft.core.edit_settings import EditSettings
from portrait_craft.core.models import (
    BatchRequest,
    ColorMatchSettings,
    ComputeMode,
    ExportRecipe,
    FilenameTemplate,
    WatermarkSettings,
)
from portrait_craft.core.original_storage import LocalOriginalStore, S3OriginalStore
from portrait_craft.core.precision import read_working_srgb
from portrait_craft.core.presets import get_preset, parse_export_recipe
from portrait_craft.core.security import (
    PathGuard,
    PathSecurityError,
    is_loopback_host,
    resolve_admin_token_requirement,
)
from portrait_craft.culling.ai_cull import CullStrategy
from portrait_craft.mcp_server.server import run_mcp_server
from portrait_craft.retouch.face import RGBImage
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
    outer_flyaway_removal: bool | None = None,
    outer_flyaway_strength: float | None = None,
    teeth_whitening: bool | None,
    teeth_strength: float | None,
    catchlight: bool | None,
    catchlight_strength: float | None,
) -> EditSettings:
    updated = adjustments.model_copy(deep=True)
    options = (
        ("flyaway_removal", flyaway_removal, flyaway_strength),
        ("outer_flyaway_removal", outer_flyaway_removal, outer_flyaway_strength),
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
        typer.Option("--format", help="Output format: jpg, png, tiff, or webp"),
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
    color_space: Annotated[
        Literal["srgb", "display_p3", "adobe_rgb"] | None,
        typer.Option("--color-space", help="Output ICC color space: srgb, display_p3, or adobe_rgb"),
    ] = None,
    preserve_exif: Annotated[
        bool | None,
        typer.Option("--preserve-exif/--strip-exif", help="Preserve upright-normalized source EXIF or strip metadata"),
    ] = None,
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
    outer_flyaway_removal: Annotated[
        bool | None,
        typer.Option("--outer-flyaway-removal/--no-outer-flyaway-removal", help="Toggle outer-silhouette stray hair cleanup"),
    ] = None,
    outer_flyaway_strength: Annotated[
        float | None,
        typer.Option("--outer-flyaway-strength", min=0.0, max=1.0),
    ] = None,
    session_tone_consistency: Annotated[
        bool,
        typer.Option("--session-tone-consistency/--no-session-tone-consistency", help="Align skin tone per identity across session"),
    ] = False,
    session_tone_strength: Annotated[
        float,
        typer.Option("--session-tone-strength", min=0.0, max=1.0),
    ] = 0.65,
    session_exposure_wb_sync: Annotated[
        bool,
        typer.Option("--session-exposure-wb-sync/--no-session-exposure-wb-sync", help="Harmonize exposure & white balance across session"),
    ] = False,
    session_exposure_wb_strength: Annotated[
        float,
        typer.Option("--session-exposure-wb-strength", min=0.0, max=1.0),
    ] = 0.65,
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
    watermark_text: Annotated[
        str | None,
        typer.Option("--watermark-text", help="Enable text watermark with custom copy"),
    ] = None,
    filename_pattern: Annotated[
        str | None,
        typer.Option("--filename-pattern", help="Enable batch naming pattern, e.g. {date}_{preset}_{seq:03}_{orig}"),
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
            outer_flyaway_removal,
            outer_flyaway_strength,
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
                outer_flyaway_removal=outer_flyaway_removal,
                outer_flyaway_strength=outer_flyaway_strength,
                teeth_whitening=teeth_whitening,
                teeth_strength=teeth_strength,
                catchlight=catchlight,
                catchlight_strength=catchlight_strength,
            )
        watermark = saved.watermark
        if watermark_text is not None:
            watermark = WatermarkSettings(
                **{**watermark.model_dump(), "enabled": bool(watermark_text.strip()), "kind": "text", "text": watermark_text.strip() or watermark.text}
            )
        filename_template = saved.filename_template
        if filename_pattern is not None:
            filename_template = FilenameTemplate(
                **{**filename_template.model_dump(), "enabled": bool(filename_pattern.strip()), "pattern": filename_pattern.strip() or "{orig}"}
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
            export_color_space=color_space if color_space is not None else saved.export_color_space,
            preserve_exif=preserve_exif if preserve_exif is not None else saved.preserve_exif,
            tiff_compression=tiff_compression or saved.tiff_compression,
            export_quality=quality if quality is not None else saved.export_quality,
            webp_lossless=saved.webp_lossless,
            export_max_edge=max_edge if max_edge is not None else saved.export_max_edge,
            create_psd=psd if psd is not None else saved.create_psd,
            create_proof=proof if proof is not None else saved.create_proof,
            color_match=color_match if reference else saved.color_match,
            watermark=watermark,
            filename_template=filename_template,
            art_frame=saved.art_frame,
            export_before_after=saved.export_before_after,
            before_after_layout=saved.before_after_layout,
            locale=saved.locale,
            recursive=recursive,
            session_tone_consistency=session_tone_consistency,
            session_tone_strength=session_tone_strength,
            session_exposure_wb_sync=session_exposure_wb_sync,
            session_exposure_wb_strength=session_exposure_wb_strength,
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
    jobs_db: Annotated[
        Path | None,
        typer.Option(
            "--jobs-db",
            envvar="PORTRAIT_CRAFT_JOBS_DB",
            help="Persistent SQLite database for job history & crash recovery (default: .portrait-craft/jobs.sqlite3)",
        ),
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
        resolved_jobs_db = (
            jobs_db if jobs_db is not None else (Path.cwd() / ".portrait-craft" / "jobs.sqlite3")
        )
        container = create_container(
            read_roots=read_root, write_roots=write_root, asset_dir=asset_dir,
            jobs_db=resolved_jobs_db,
            collaboration_db=collaboration_db, original_store=original_store,
            max_original_bytes=max_original_bytes,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    fastapi_app = create_app(container=container, require_admin_token=admin_required)
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command()
def benchmark(
    input_target: Annotated[Path, typer.Argument(help="Read-only file or folder to benchmark")],
    preset: Annotated[str, typer.Option("--preset", help="Built-in preset name")] = "commercial_portrait",
    compute: Annotated[ComputeMode, typer.Option("--compute", help="Compute provider mode")] = ComputeMode.LOCAL,
    recursive: Annotated[bool, typer.Option("--recursive", help="Scan subfolders")] = False,
    max_images: Annotated[int | None, typer.Option("--max-images", min=1)] = None,
    session_tone_consistency: Annotated[
        bool,
        typer.Option("--session-tone-consistency/--no-session-tone-consistency", help="Evaluate session skin consistency"),
    ] = False,
    session_tone_strength: Annotated[
        float,
        typer.Option("--session-tone-strength", min=0.0, max=1.0),
    ] = 0.65,
    json_output: Annotated[bool, typer.Option("--json", help="Print full JSON report")] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Save JSON benchmark report")] = None,
    baseline: Annotated[Path | None, typer.Option("--baseline", help="Compare against baseline JSON report")] = None,
    fail_on_regression: Annotated[
        bool,
        typer.Option("--fail-on-regression/--no-fail-on-regression", help="Exit 2 when baseline regressions are detected"),
    ] = False,
    read_root: Annotated[
        list[Path] | None,
        typer.Option("--read-root", help="Optional allowed read root(s)"),
    ] = None,
    write_root: Annotated[
        list[Path] | None,
        typer.Option("--write-root", help="Optional allowed write root(s)"),
    ] = None,
) -> None:
    """Measure quantifiable skin tone, pore retention, makeup delta, and timing metrics."""

    async def _run() -> BenchmarkReport:
        container = create_container(read_roots=read_root, write_roots=write_root)
        baseline_report: BenchmarkReport | None = None
        if baseline is not None:
            resolved_base = container.path_guard.validate_readable_path(
                baseline, must_exist=True, expect_dir=False,
            )
            baseline_report = BenchmarkReport.model_validate_json(
                resolved_base.read_text(encoding="utf-8")
            )
        report = await run_benchmark(
            container.pipeline,
            input_target,
            preset_name=preset,
            compute_mode=compute,
            recursive=recursive,
            max_images=max_images,
            session_tone_consistency=session_tone_consistency,
            session_tone_strength=session_tone_strength,
            baseline=baseline_report,
        )
        if output is not None:
            resolved_out = container.path_guard.validate_write_path(output)
            container.path_guard.assert_target_not_source(
                resolved_out,
                [Path(item.source_path) for item in report.images],
            )
            resolved_out.parent.mkdir(parents=True, exist_ok=True)
            resolved_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report

    try:
        report = asyncio.run(_run())
    except (PathSecurityError, FileNotFoundError, ValueError, OSError) as exc:
        typer.echo(f"Benchmark error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Benchmark [{report.preset}] images={report.succeeded_images}/{report.total_images} "
            f"avg_ms={report.avg_duration_ms:.1f} "
            f"pore_retention={report.avg_pore_retention_ratio} "
            f"makeup_delta={report.avg_makeup_chroma_delta}"
        )
        for item in report.images:
            if item.error:
                typer.echo(f"  - {item.filename}: ERROR {item.error}")
            else:
                typer.echo(
                    f"  - {item.filename}: faces={item.faces_detected} "
                    f"dL={item.mean_delta_l_med} dITA={item.mean_delta_ita_deg} "
                    f"pore={item.mean_pore_retention_ratio} makeup={item.mean_makeup_chroma_delta} "
                    f"({item.duration_ms:.1f}ms)"
                )
        if report.baseline_comparison is not None:
            comp = report.baseline_comparison
            typer.echo(
                f"Baseline diff vs {comp.baseline_preset}: passed={comp.passed} "
                f"pore_delta={comp.avg_pore_retention_delta} "
                f"makeup_change={comp.avg_makeup_chroma_delta_change}"
            )
            for msg in comp.regressions:
                typer.echo(f"  REGRESSION: {msg}", err=True)

    if fail_on_regression and report.baseline_comparison and not report.baseline_comparison.passed:
        raise typer.Exit(code=2)
    if report.failed_images > 0 and report.succeeded_images == 0:
        raise typer.Exit(code=1)


@app.command("beautygrpo-preview")
def beautygrpo_preview(
    source: Annotated[Path, typer.Argument(help="Local test portrait")],
    research_bundle: Annotated[
        Path,
        typer.Option("--research-bundle", help="Verified non-commercial BeautyGRPO evaluation bundle"),
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="New comparison PNG")],
    adult_face: Annotated[
        list[int] | None,
        typer.Option(
            "--adult-face",
            min=1,
            max=32,
            help="Confirmed non-senior adult face number, counted from the left. Repeat per person.",
        ),
    ] = None,
    preset: Annotated[str, typer.Option("--preset", help="Built-in retouch preset")] = "natural_portrait",
) -> None:
    """Render a local research comparison with the conventional result on the left."""
    try:
        from portrait_craft.compute.beautygrpo_preview import compare_beautygrpo
        from portrait_craft.retouch.beautygrpo_runtime import LocalBeautyGRPO
    except ModuleNotFoundError as exc:
        typer.echo("BeautyGRPO research preview is excluded in Commercial Edition.", err=True)
        raise typer.Exit(code=1) from exc
    guard = PathGuard()
    try:
        original = guard.validate_readable_path(source, must_exist=True, expect_dir=False)
        destination = guard.assert_target_not_source(output, [original])
        if destination.exists():
            raise FileExistsError(f"Comparison already exists: {destination}")
        recipe = get_preset(preset)
        adult_indices = frozenset(index - 1 for index in (adult_face or ()))
        working = read_working_srgb(original)
        runtime = None

        def generate_guide(crop: RGBImage) -> RGBImage | None:
            nonlocal runtime
            if runtime is None:
                bundle = guard.validate_read_path(research_bundle, must_exist=True, expect_dir=True)
                runtime = LocalBeautyGRPO(bundle)
            return runtime(crop)

        research_enabled = bool(adult_indices) and not recipe.child_safe
        provider = LocalComputeProvider(beautygrpo_guide=generate_guide if research_enabled else None)
        result = compare_beautygrpo(provider, working, recipe, adult_indices)
        width, height = working.size
        comparison = Image.new("RGB", (width * 2, height))
        comparison.paste(result.baseline.to_image(), (0, 0))
        comparison.paste(result.evaluated.to_image(), (width, 0))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as file:
            comparison.save(file, format="PNG")
    except (PathSecurityError, ValueError, OSError) as exc:
        typer.echo(f"BeautyGRPO preview error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"{destination} | faces={result.face_count} | beautygrpo_applied={result.applied}")


@app.command()
def mcp(
    transport: Annotated[
        Literal["stdio", "streamable-http"],
        typer.Option("--transport", help="MCP transport"),
    ] = "stdio",
    host: Annotated[str, typer.Option("--host", help="HTTP bind address")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="HTTP port")] = 8766,
    auth_token: Annotated[
        str | None,
        typer.Option(
            "--auth-token",
            envvar="PORTRAIT_CRAFT_MCP_TOKEN",
            help="Bearer token (>=32 chars; mandatory when binding streamable-http outside loopback)",
        ),
    ] = None,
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
        auth_token=auth_token,
        read_roots=read_root,
        write_roots=write_root,
    )


@app.command()
def cull(
    targets: Annotated[
        list[Path],
        typer.Argument(help="Read-only folder or image file paths to analyze"),
    ],
    apply: Annotated[
        bool,
        typer.Option("--apply/--no-apply", help="Compute keep/reject/rating decisions by strategy"),
    ] = False,
    strategy: Annotated[
        Literal[
            "best_per_burst",
            "strict",
            "balanced",
            "keep_above_score",
            "reject_blinks_and_blur",
        ],
        typer.Option("--strategy", help="Culling selection strategy"),
    ] = "best_per_burst",
    threshold: Annotated[
        float,
        typer.Option("--threshold", min=0.0, max=100.0, help="Score threshold for strict/keep_above_score"),
    ] = 75.0,
    recursive: Annotated[bool, typer.Option("--recursive", help="Scan subfolders")] = False,
    max_images: Annotated[int | None, typer.Option("--max-images", min=1)] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Print full JSON culling report")] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Save JSON culling report")] = None,
    read_root: Annotated[
        list[Path] | None,
        typer.Option("--read-root", help="Optional allowed read root(s)"),
    ] = None,
    write_root: Annotated[
        list[Path] | None,
        typer.Option("--write-root", help="Optional allowed write root(s)"),
    ] = None,
) -> None:
    """Run AI Smart Culling (eye openness, focus sharpness, burst grouping & best pick)."""
    chosen_strategy: CullStrategy = strategy

    async def _run() -> dict[str, object]:
        container = create_container(read_roots=read_root, write_roots=write_root)
        if len(targets) == 1 and targets[0].expanduser().resolve(strict=False).is_dir():
            report = await container.culling.analyze(
                folder=str(targets[0]),
                recursive=recursive,
                max_images=max_images,
            )
        else:
            report = await container.culling.analyze(
                paths=[str(p) for p in targets],
                recursive=recursive,
                max_images=max_images,
            )
        # Keep the pre-localization CLI JSON/report shape for scripts that validate exact keys.
        exclude = {
            "groups": {"__all__": {"reason_codes", "closed_eye_count", "blurry_count"}},
            "photos": {"__all__": {
                "reason_codes": True,
                "recommendation_code": True,
                "faces": {"__all__": {"reason_codes"}},
            }},
        }
        payload = report.model_dump(mode="json", exclude=exclude if json_output else None)
        if apply:
            applied = await container.culling.apply_strategy(
                analyses=report.photos,
                strategy=chosen_strategy,
                score_threshold=threshold,
            )
            payload["applied"] = applied.model_dump(mode="json")
        if output is not None:
            resolved_out = container.path_guard.validate_write_path(output)
            container.path_guard.assert_target_not_source(
                resolved_out,
                [Path(item.path) for item in report.photos],
            )
            resolved_out.parent.mkdir(parents=True, exist_ok=True)
            saved = report.model_dump(mode="json", exclude=exclude)
            if "applied" in payload:
                saved["applied"] = payload["applied"]
            resolved_out.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    try:
        payload = asyncio.run(_run())
    except (PathSecurityError, FileNotFoundError, ValueError, OSError) as exc:
        typer.echo(f"Smart culling error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    summary = payload["summary"]
    typer.echo(
        f"Smart Culling: photos={summary['total_photos']} groups={summary['burst_groups']} "
        f"keep={summary['recommended_keep']} reject={summary['recommended_reject']} "
        f"closed_eyes={summary['closed_eye_count']} blurry={summary['blurry_count']} "
        f"avg_score={summary['avg_score']} ({payload['duration_ms']:.1f}ms)"
    )
    for index, group in enumerate(payload["groups"], 1):
        best_name = Path(group["best_path"]).name
        kind = "Burst" if group["is_burst"] else "Single"
        reasons = ", ".join(code.replace("_", " ") for code in group["reason_codes"])
        typer.echo(f"  [{kind} #{index}] photos={len(group['photo_paths'])} · best={best_name} · {reasons}")
    for photo in payload["photos"]:
        typer.echo(
            f"    - {photo['filename']}: score={photo['overall_score']} "
            f"[{photo['burst_role']} -> {photo['recommended_flag']} {photo['recommended_rating']}★] "
            f"tags={', '.join(code.replace('_', ' ') for code in photo['reason_codes'])}"
        )
