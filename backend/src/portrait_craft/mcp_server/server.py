"""FastMCP server exposing unified Portrait Craft tools over stdio or streamable-http."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from portrait_craft.agent.tools import PortraitTools
from portrait_craft.culling.ai_cull import CullStrategy
from portrait_craft.runtime import create_container


def create_mcp_server(
    tools: PortraitTools,
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
) -> FastMCP:
    """Create a FastMCP instance bound to PortraitTools and its PathGuard."""
    mcp = FastMCP(
        name="portrait-craft",
        host=host,
        port=port,
    )

    @mcp.tool()
    async def inspect_folder(folder: str, recursive: bool = False) -> dict[str, Any]:
        """Inspect a portrait folder read-only and classify RAW/raster files."""
        return await tools.inspect_folder(folder=folder, recursive=recursive)

    @mcp.tool()
    async def list_presets() -> dict[str, Any]:
        """List all built-in child-safe portrait retouching presets."""
        return await tools.list_presets()

    @mcp.tool()
    async def prepare_edit(
        input_path: str,
        instruction: str,
        recipe: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prepare a validated edit proposal for review; do not render or modify the source."""
        return await tools.prepare_edit(input_path=input_path, instruction=instruction, recipe=recipe)

    @mcp.tool()
    async def retouch_batch(
        input_dir: str,
        output_dir: str,
        preset: str = "natural_family",
        compute_mode: str = "local",
        create_psd: bool = True,
        create_proof: bool = True,
        export_format: str = "jpg",
        export_bit_depth: int = 8,
        tiff_compression: str = "none",
        recursive: bool = False,
        max_images: int | None = None,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Run a non-destructive batch retouching job to a separate output directory."""
        return await tools.retouch_batch(
            input_dir=input_dir,
            output_dir=output_dir,
            preset=preset,
            compute_mode=compute_mode,
            create_psd=create_psd,
            create_proof=create_proof,
            export_format=export_format,
            export_bit_depth=export_bit_depth,
            tiff_compression=tiff_compression,
            recursive=recursive,
            max_images=max_images,
            wait=wait,
        )

    @mcp.tool()
    async def get_job_status(job_id: str) -> dict[str, Any]:
        """Check live or final progress and outputs for a batch or single retouching job."""
        return await tools.get_job_status(job_id=job_id)

    @mcp.tool()
    async def retouch_single(
        input_path: str,
        output_dir: str,
        preset: str = "natural_family",
        compute_mode: str = "local",
        create_psd: bool = True,
        create_proof: bool = True,
        export_format: str = "jpg",
        export_bit_depth: int = 8,
        tiff_compression: str = "none",
        wait: bool = False,
    ) -> dict[str, Any]:
        """Run a non-destructive single-image retouching job to a separate output directory."""
        return await tools.retouch_single(
            input_path=input_path,
            output_dir=output_dir,
            preset=preset,
            compute_mode=compute_mode,
            create_psd=create_psd,
            create_proof=create_proof,
            export_format=export_format,
            export_bit_depth=export_bit_depth,
            tiff_compression=tiff_compression,
            wait=wait,
        )

    @mcp.tool()
    async def open_in_editor(path: str) -> dict[str, Any]:
        """Open a generated PSD or image export in the local PhotoCraft desktop editor."""
        return await tools.open_in_editor(path=path)

    @mcp.tool()
    async def smart_cull(
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        apply_recommendations: bool = False,
        strategy: CullStrategy = "best_per_burst",
        score_threshold: float = 75.0,
        max_images: int | None = None,
    ) -> dict[str, Any]:
        """Run AI Smart Culling (eye openness, eye focus, burst grouping & best-pick ranking)."""
        return await tools.smart_cull(
            folder=folder,
            paths=paths,
            recursive=recursive,
            apply_recommendations=apply_recommendations,
            strategy=strategy,
            score_threshold=score_threshold,
            max_images=max_images,
        )

    return mcp


def run_mcp_server(
    *,
    transport: Literal["stdio", "streamable-http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8766,
    read_roots: Iterable[str | Path] | None = None,
    write_roots: Iterable[str | Path] | None = None,
) -> None:
    """Create container with PathGuard roots and run the FastMCP server."""
    container = create_container(read_roots=read_roots, write_roots=write_roots)
    mcp = create_mcp_server(container.tools, host=host, port=port)
    mcp.run(transport=transport)
