"""Unified tool service shared by FastMCP and the native in-app AgentRunner."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.core.edit_intents import propose_recipe_changes
from portrait_craft.core.jobs import JobManager
from portrait_craft.core.luts import LutLibrary
from portrait_craft.core.models import (
    BatchRequest,
    ComputeMode,
    ExportRecipe,
    SingleRetouchRequest,
)
from portrait_craft.core.pipeline import (
    SUPPORTED_IMAGE_EXTENSIONS,
    inspect_directory,
    inspect_paths,
)
from portrait_craft.core.presets import list_presets as core_list_presets
from portrait_craft.core.security import PathGuard
from portrait_craft.culling.ai_cull import CullStrategy, SmartCullService


class PortraitTools:
    """Single source of truth for all Portrait Craft automation & agent tools."""

    def __init__(
        self,
        *,
        job_manager: JobManager,
        photocraft: PhotoCraftAdapter,
        path_guard: PathGuard,
        lut_library: LutLibrary | None = None,
        culling: SmartCullService | None = None,
    ) -> None:
        self.job_manager = job_manager
        self.photocraft = photocraft
        self.path_guard = path_guard
        self.lut_library = lut_library
        self.culling = culling or SmartCullService(path_guard=path_guard)

    async def inspect_folder(self, folder: str, recursive: bool = False) -> dict[str, Any]:
        """Inspect a folder read-only and return RAW/raster counts and file list."""
        resolved = self.path_guard.validate_readable_path(folder, must_exist=False)
        inspection = inspect_directory(resolved, recursive=recursive)
        return inspection.model_dump(mode="json")

    async def inspect_paths(
        self,
        paths: list[str],
        recursive: bool = False,
        allow_missing: bool = False,
    ) -> dict[str, Any]:
        """Inspect dropped files and/or folders read-only."""
        if allow_missing:
            resolved = [
                path
                for item in paths
                if (path := self.path_guard.validate_readable_path(item, must_exist=False)).exists()
            ]
        else:
            resolved = [
                self.path_guard.validate_readable_path(item, must_exist=True)
                for item in paths
            ]
        inspection = inspect_paths(resolved, recursive=recursive)
        return inspection.model_dump(mode="json")

    async def list_presets(self) -> dict[str, Any]:
        """List available non-destructive portrait retouching presets."""
        presets = [preset.model_dump(mode="json") for preset in core_list_presets()]
        return {"presets": presets, "count": len(presets)}

    async def retouch_batch(
        self,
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
        """Queue a non-destructive batch portrait retouching job."""
        request = BatchRequest(
            input_dir=input_dir,
            output_dir=output_dir,
            preset=preset,
            compute_mode=ComputeMode(compute_mode),
            create_psd=create_psd,
            create_proof=create_proof,
            export_format=export_format.lower(),
            export_bit_depth=export_bit_depth,
            tiff_compression=tiff_compression,
            recursive=recursive,
            max_images=max_images,
        )
        job = await self.job_manager.submit_batch(request)
        if wait:
            job = await self.job_manager.wait_for_job(job.job_id)
        return job.model_dump(mode="json")

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        """Fetch the live or final status snapshot for a job."""
        job = self.job_manager.get_job(job_id)
        return job.model_dump(mode="json")

    async def retouch_single(
        self,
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
        """Queue a non-destructive single-image portrait retouching job."""
        request = SingleRetouchRequest(
            input_path=input_path,
            output_dir=output_dir,
            preset=preset,
            compute_mode=ComputeMode(compute_mode),
            create_psd=create_psd,
            create_proof=create_proof,
            export_format=export_format.lower(),
            export_bit_depth=export_bit_depth,
            tiff_compression=tiff_compression,
        )
        job = await self.job_manager.submit_single(request)
        if wait:
            job = await self.job_manager.wait_for_job(job.job_id)
        return job.model_dump(mode="json")

    async def open_in_editor(self, path: str) -> dict[str, Any]:
        """Open an exported PSD or raster file in the local PhotoCraft desktop editor."""
        resolved = self.path_guard.resolve_safe(path)
        if self.path_guard.write_roots or self.path_guard.read_roots:
            allowed_roots = [*self.path_guard.write_roots, *self.path_guard.read_roots]
            if not any(
                resolved == root or resolved.is_relative_to(root)
                for root in allowed_roots
            ):
                from portrait_craft.core.security import PathSecurityError

                raise PathSecurityError(
                    f"Editor target path '{resolved}' is outside configured allowed roots."
                )
        return self.photocraft.open_in_photocraft(Path(resolved))

    async def prepare_edit(
        self,
        input_path: str,
        instruction: str,
        recipe: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prepare a bounded recipe for actual desktop preview and explicit user confirmation."""
        source = self.path_guard.validate_readable_path(input_path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        base = ExportRecipe.model_validate(recipe or {})
        autopilot_res = None
        if any(
            kw in instruction.casefold()
            for kw in ("auto", "自动调色", "智能调色", "ai 诊断", "ai诊断", "智能优化", "一键优化")
        ):
            try:
                autopilot_res = await self.job_manager.pipeline.analyze_autopilot(str(source))
            except Exception:
                autopilot_res = None
        proposal, changes = propose_recipe_changes(base, instruction, autopilot=autopilot_res)
        if proposal.adjustments and proposal.adjustments.lut and proposal.adjustments.lut.strength > 0:
            if self.lut_library is None:
                raise ValueError("No LUT asset library is configured.")
            self.lut_library.get(proposal.adjustments.lut.asset_id)
        return {
            "kind": "portrait-craft.edit-proposal",
            "version": 1,
            "id": uuid4().hex,
            "input_path": str(source),
            "recipe": proposal.model_dump(mode="json"),
            "changes": changes,
            "requires_confirmation": True,
        }

    async def smart_cull(
        self,
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        apply_recommendations: bool = False,
        strategy: CullStrategy = "best_per_burst",
        score_threshold: float = 75.0,
        max_images: int | None = None,
    ) -> dict[str, Any]:
        """Run AI Smart Culling (eye openness, focus, expression, burst grouping & best pick)."""
        report = await self.culling.analyze(
            folder=folder,
            paths=paths,
            recursive=recursive,
            max_images=max_images,
        )
        payload: dict[str, Any] = report.model_dump(mode="json")
        if apply_recommendations:
            applied = await self.culling.apply_strategy(
                analyses=report.photos,
                strategy=strategy,
                score_threshold=score_threshold,
            )
            payload["applied"] = applied.model_dump(mode="json")
        return payload

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function-calling schemas for the native agent loop."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "inspect_folder",
                    "description": "Inspect a directory read-only and inventory RAW/raster portraits.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "folder": {"type": "string"},
                            "recursive": {"type": "boolean", "default": False},
                        },
                        "required": ["folder"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_presets",
                    "description": "List available built-in child-safe portrait retouching presets.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "prepare_edit",
                    "description": (
                        "Prepare a validated, non-geometric edit proposal for the current photo. "
                        "The desktop renders the real preview; the user must explicitly apply it. "
                        "Use the supplied instruction; the current path and recipe are injected locally."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "instruction": {"type": "string", "maxLength": 500},
                            "input_path": {"type": "string"},
                            "recipe": {"type": "object"},
                        },
                        "required": ["instruction"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "retouch_batch",
                    "description": (
                        "Run a non-destructive batch retouching job from input_dir to a separate output_dir."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "input_dir": {"type": "string"},
                            "output_dir": {"type": "string"},
                            "preset": {"type": "string", "default": "natural_family"},
                            "export_format": {"type": "string", "enum": ["jpg", "png", "tiff"], "default": "jpg"},
                            "export_bit_depth": {"type": "integer", "enum": [8, 16], "default": 8},
                            "tiff_compression": {"type": "string", "enum": ["none", "lzw", "deflate"], "default": "none"},
                            "compute_mode": {
                                "type": "string",
                                "enum": ["local", "cloud", "hybrid"],
                                "default": "local",
                            },
                            "wait": {"type": "boolean", "default": False},
                        },
                        "required": ["input_dir", "output_dir"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_job_status",
                    "description": "Get progress and results for a portrait retouching job.",
                    "parameters": {
                        "type": "object",
                        "properties": {"job_id": {"type": "string"}},
                        "required": ["job_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "retouch_single",
                    "description": "Retouch a single portrait file into a separate output directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "input_path": {"type": "string"},
                            "output_dir": {"type": "string"},
                            "preset": {"type": "string", "default": "natural_family"},
                            "export_format": {"type": "string", "enum": ["jpg", "png", "tiff"], "default": "jpg"},
                            "export_bit_depth": {"type": "integer", "enum": [8, 16], "default": 8},
                            "tiff_compression": {"type": "string", "enum": ["none", "lzw", "deflate"], "default": "none"},
                            "compute_mode": {
                                "type": "string",
                                "enum": ["local", "cloud", "hybrid"],
                                "default": "local",
                            },
                            "wait": {"type": "boolean", "default": False},
                        },
                        "required": ["input_path", "output_dir"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "open_in_editor",
                    "description": "Open a finished PSD or image in the PhotoCraft desktop editor.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "smart_cull",
                    "description": (
                        "Analyze a portrait folder or image paths for eye openness, eye-targeted focus, "
                        "expression quality, burst grouping, and best-pick culling recommendations."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "folder": {"type": "string"},
                            "paths": {"type": "array", "items": {"type": "string"}},
                            "recursive": {"type": "boolean", "default": False},
                            "apply_recommendations": {"type": "boolean", "default": False},
                            "strategy": {
                                "type": "string",
                                "enum": [
                                    "best_per_burst",
                                    "strict",
                                    "balanced",
                                    "keep_above_score",
                                    "reject_blinks_and_blur",
                                ],
                                "default": "best_per_burst",
                            },
                            "score_threshold": {"type": "number", "default": 75.0},
                            "max_images": {"type": "integer"},
                        },
                    },
                },
            },
        ]

    async def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool by name using validated JSON arguments."""
        handlers = {
            "inspect_folder": self.inspect_folder,
            "list_presets": self.list_presets,
            "prepare_edit": self.prepare_edit,
            "retouch_batch": self.retouch_batch,
            "get_job_status": self.get_job_status,
            "retouch_single": self.retouch_single,
            "open_in_editor": self.open_in_editor,
            "smart_cull": self.smart_cull,
        }
        handler = handlers.get(name)
        if handler is None:
            raise ValueError(f"Unknown tool: {name}")
        return await handler(**args)
