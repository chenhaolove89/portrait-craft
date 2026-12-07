"""FastAPI REST and WebSocket server for Portrait Craft Desktop & automation."""

from __future__ import annotations

import contextlib
import json
import mimetypes
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image
from pillow_heif import is_supported as is_heif
from pydantic import BaseModel, Field

from portrait_craft import __version__
from portrait_craft.core.color import SRGB_ICC, read_srgb
from portrait_craft.core.jobs import JobNotFoundError
from portrait_craft.core.luts import MAX_CUBE_CHARACTERS, LutAsset
from portrait_craft.core.models import (
    AgentEditContext,
    BatchJobStatus,
    BatchRequest,
    EditPreviewRequest,
    ExportRecipe,
    SingleRetouchRequest,
)
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.security import PathSecurityError
from portrait_craft.runtime import AppContainer, create_container


class InspectRequest(BaseModel):
    folder: str
    recursive: bool = False


class OpenEditorRequest(BaseModel):
    path: str


class LutImportRequest(BaseModel):
    content: str = Field(max_length=MAX_CUBE_CHARACTERS)
    name: str | None = Field(default=None, max_length=100)


def _encoded_preview(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=89, icc_profile=SRGB_ICC)
    return "data:image/jpeg;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _encoded_clothing_mask(image: Image.Image | None) -> str | None:
    if image is None:
        return None
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create a FastAPI application wired to an AppContainer."""
    deps = container or create_container()
    api = FastAPI(
        title="Portrait Craft API",
        version=__version__,
        description="Non-destructive AI-assisted portrait retouching studio API",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:1420",
            "http://127.0.0.1:1420",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "tauri://localhost",
            "http://tauri.localhost",
        ],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    api.state.container = deps

    @api.get("/health")
    async def health() -> dict[str, Any]:
        photocraft_info = await deps.photocraft.doctor()
        darktable_info = await deps.darktable.doctor()
        lightcraft_info = await deps.lightcraft.doctor()
        local_compute = await deps.local_compute.healthcheck()
        cloud_compute = await deps.cloud_compute.healthcheck()
        return {
            "status": "ok",
            "version": __version__,
            "tools": {
                "photocraft": photocraft_info,
                "darktable": darktable_info,
                "lightcraft": lightcraft_info,
            },
            "compute": {
                "local": local_compute,
                "cloud": cloud_compute,
            },
            "mcp": {
                "server_name": "portrait-craft",
                "transports": ["stdio", "streamable-http"],
                "tool_count": len(deps.tools.openai_tool_schemas()),
            },
        }

    @api.get("/presets")
    async def get_presets() -> dict[str, Any]:
        return await deps.tools.list_presets()

    @api.post("/edit/preview")
    async def edit_preview(request: EditPreviewRequest) -> dict[str, Any]:
        try:
            preset = resolve_preset(
                request.preset,
                request.strength_overrides,
                adjustments=request.adjustments,
                face_edits=request.face_edits,
            )
            preview = await deps.pipeline.render_preview_details(
                request.input_path,
                preset,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        luminance = preview.after.convert("L").histogram()
        return {
            "before": _encoded_preview(preview.before),
            "after": _encoded_preview(preview.after),
            "histogram": [sum(luminance[index : index + 4]) for index in range(0, 256, 4)],
            "faces": preview.faces,
            "face_regions": [region.model_dump(mode="json") for region in preview.face_regions],
            "bodies": preview.bodies,
            "body_face_indices": preview.body_face_indices,
            "source_size": list(preview.source_size),
            "clothing_coverage": preview.clothing_coverage,
            "clothing_mask": _encoded_clothing_mask(preview.clothing_mask),
        }

    @api.post("/edit/recipe", response_model=ExportRecipe)
    async def validate_recipe(request: ExportRecipe) -> ExportRecipe:
        try:
            preset = resolve_preset(
                request.preset,
                request.strength_overrides,
                adjustments=request.adjustments,
                face_edits=request.face_edits,
                export_format=request.export_format,
                export_bit_depth=request.export_bit_depth,
                tiff_compression=request.tiff_compression,
            )
            deps.pipeline.validate_export_preset(preset)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return request.model_copy(
            update={"adjustments": preset.adjustments, "strength_overrides": preset.strengths.model_dump()},
        )

    @api.get("/assets/luts", response_model=list[LutAsset])
    async def list_luts() -> list[LutAsset]:
        return deps.lut_library.list()

    @api.post("/assets/luts", response_model=LutAsset, status_code=201)
    async def import_lut(request: LutImportRequest) -> LutAsset:
        try:
            return deps.lut_library.import_cube(request.content, request.name)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.delete("/assets/luts/{asset_id}")
    async def delete_lut(asset_id: str) -> dict[str, bool]:
        try:
            return {"deleted": deps.lut_library.delete(asset_id)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/inspect")
    async def post_inspect(payload: InspectRequest) -> dict[str, Any]:
        try:
            return await deps.tools.inspect_folder(
                folder=payload.folder,
                recursive=payload.recursive,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @api.get("/inspect")
    async def get_inspect(
        folder: str = Query(...),
        recursive: bool = Query(False),
    ) -> dict[str, Any]:
        try:
            return await deps.tools.inspect_folder(folder=folder, recursive=recursive)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @api.post("/jobs", response_model=BatchJobStatus, status_code=202)
    async def submit_job(payload: BatchRequest | SingleRetouchRequest) -> BatchJobStatus:
        try:
            if isinstance(payload, SingleRetouchRequest):
                return await deps.job_manager.submit_single(payload)
            return await deps.job_manager.submit_batch(payload)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, NotADirectoryError, IsADirectoryError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/jobs", response_model=list[BatchJobStatus])
    async def list_jobs() -> list[BatchJobStatus]:
        return deps.job_manager.list_jobs()

    @api.get("/jobs/{job_id}", response_model=BatchJobStatus)
    async def get_job(job_id: str) -> BatchJobStatus:
        try:
            return deps.job_manager.get_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/jobs/{job_id}/cancel", response_model=BatchJobStatus)
    async def cancel_job(job_id: str) -> BatchJobStatus:
        try:
            return await deps.job_manager.cancel_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/files/preview")
    def preview_file(path: str = Query(...)) -> Response:
        try:
            resolved = deps.path_guard.resolve_safe(path)
            if deps.path_guard.read_roots or deps.path_guard.write_roots:
                allowed = [*deps.path_guard.read_roots, *deps.path_guard.write_roots]
                if not any(resolved == root or resolved.is_relative_to(root) for root in allowed):
                    raise PathSecurityError(f"Preview path '{resolved}' outside allowed roots.")
            if not resolved.is_file():
                raise FileNotFoundError(f"File not found: {resolved}")
            if is_heif(resolved):
                try:
                    image = read_srgb(resolved)
                except (OSError, ValueError) as exc:
                    raise HTTPException(status_code=422, detail="Unable to decode the HEIF preview.") from exc
                image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=92, icc_profile=SRGB_ICC)
                return Response(buffer.getvalue(), media_type="image/jpeg")
            media_type, _ = mimetypes.guess_type(str(resolved))
            return FileResponse(path=Path(resolved), media_type=media_type or "application/octet-stream")
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/editor/open")
    async def open_editor(payload: OpenEditorRequest) -> dict[str, Any]:
        try:
            return await deps.tools.open_in_editor(payload.path)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.websocket("/ws/jobs/{job_id}")
    async def ws_job_updates(websocket: WebSocket, job_id: str) -> None:
        await websocket.accept()
        try:
            async for snapshot in deps.job_manager.subscribe(job_id):
                await websocket.send_json(snapshot.model_dump(mode="json"))
        except JobNotFoundError:
            await websocket.send_json({"error": f"Unknown job_id: {job_id}"})
        except WebSocketDisconnect:
            return
        finally:
            with contextlib.suppress(RuntimeError):
                await websocket.close()

    @api.websocket("/ws/agent")
    async def ws_agent(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    parsed = json.loads(raw_text)
                    if isinstance(parsed, dict):
                        message = str(parsed.get("message", ""))
                        history = parsed.get("history")
                        session_id = parsed.get("session_id")
                        raw_context = parsed.get("context")
                        try:
                            edit_context = (
                                AgentEditContext.model_validate(raw_context)
                                if isinstance(raw_context, dict) else None
                            )
                        except ValueError:
                            edit_context = None
                    else:
                        message = str(parsed)
                        history = None
                        session_id = None
                        edit_context = None
                except json.JSONDecodeError:
                    message = raw_text
                    history = None
                    session_id = None
                    edit_context = None

                async for event in deps.agent_runner.run(
                    message,
                    history=history,
                    session_id=session_id,
                    edit_context=edit_context,
                ):
                    await websocket.send_json(event.model_dump(mode="json"))
        except WebSocketDisconnect:
            return

    return api


app = create_app()
