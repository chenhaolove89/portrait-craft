"""Portrait Craft CLI (`portrait-craft doctor | inspect | batch | serve | mcp`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Literal

import typer
import uvicorn

from portrait_craft.api.app import create_app
from portrait_craft.core.models import BatchRequest, ComputeMode
from portrait_craft.mcp_server.server import run_mcp_server
from portrait_craft.runtime import create_container

app = typer.Typer(
    name="portrait-craft",
    help="Non-destructive AI-assisted portrait retouching studio CLI.",
    no_args_is_help=True,
)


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
    output_dir: Annotated[Path, typer.Argument(help="Separate destination output folder")],
    preset: Annotated[str, typer.Option("--preset", help="Preset name")] = "natural_family",
    compute: Annotated[
        ComputeMode,
        typer.Option("--compute", help="Compute provider mode"),
    ] = ComputeMode.LOCAL,
    export_format: Annotated[
        str,
        typer.Option("--format", help="Output format: jpg or png"),
    ] = "jpg",
    psd: Annotated[bool, typer.Option("--psd/--no-psd", help="Assemble PSD via PhotoCraft")] = True,
    proof: Annotated[
        bool,
        typer.Option("--proof/--no-proof", help="Generate Before/After comparison proof"),
    ] = True,
    recursive: Annotated[bool, typer.Option("--recursive", help="Scan subfolders")] = False,
    read_root: Annotated[
        list[Path] | None,
        typer.Option("--read-root", help="Optional allowed read root(s)"),
    ] = None,
    write_root: Annotated[
        list[Path] | None,
        typer.Option("--write-root", help="Optional allowed write root(s)"),
    ] = None,
) -> None:
    """Run a non-destructive batch retouching job from the terminal."""

    async def _run() -> int:
        container = create_container(read_roots=read_root, write_roots=write_root)
        req = BatchRequest(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            preset=preset,
            compute_mode=compute,
            export_format="png" if export_format.lower() == "png" else "jpg",
            create_psd=psd,
            create_proof=proof,
            recursive=recursive,
        )
        job = await container.job_manager.submit_batch(req)
        final_job = await container.job_manager.wait_for_job(job.job_id, timeout=300.0)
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
) -> None:
    """Start the FastAPI + WebSocket backend server."""
    container = create_container(read_roots=read_root, write_roots=write_root)
    fastapi_app = create_app(container=container)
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
