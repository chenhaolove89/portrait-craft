"""Optional BYO Cloud GPU Worker FastAPI server (Google Cloud Run L4 / GCE GPU / Self-Hosted).

Implements the exact `/v1/*` JSON inference contract consumed by `CloudComputeProvider`:
  - GET  /v1/health         — hardware/GPU status and installed model slots
  - POST /v1/inspect-faces  — face landmark & bounding box detection
  - POST /v1/retouch        — full local GPU portrait retouching pass
  - POST /v1/color-grade    — full portrait color grading pass

Designed to run inside the user's own private Google Cloud Run GPU (NVIDIA L4 24GB, scales to
zero when idle) or GCE GPU VM. Authenticated strictly via Bearer token (`PORTRAIT_CRAFT_WORKER_TOKEN`).
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import secrets
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.models import FaceDetectionSummary, PresetConfig, SessionToneTarget

MAX_WORKER_IMAGE_BYTES = 32 * 1024 * 1024  # 32 MB decoded PNG/JPEG guardrail


class WorkerInspectRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    filename: str = Field(default="frame.png", max_length=256)
    image_b64: str = Field(min_length=16, max_length=48 * 1024 * 1024)


class WorkerRetouchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    image_b64: str = Field(min_length=16, max_length=48 * 1024 * 1024)
    preset: PresetConfig
    face_summary: FaceDetectionSummary
    session_tone_targets: list[SessionToneTarget] | None = None


class WorkerColorGradeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    image_b64: str = Field(min_length=16, max_length=48 * 1024 * 1024)
    preset: PresetConfig


def _decode_b64_rgb(payload: str) -> Image.Image:
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid base64 image payload: {exc}") from exc
    if len(raw) > MAX_WORKER_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image payload exceeds 32 MB worker limit.")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Unable to decode image: {exc}") from exc


def _encode_rgb_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def create_cloud_worker_app(
    *,
    local_compute: LocalComputeProvider | None = None,
    worker_token: str | None = None,
    allow_unauthenticated: bool = False,
) -> FastAPI:
    """Build the standalone GPU worker FastAPI app for Google Cloud Run / GCE deployment."""
    resolved_token = (
        worker_token
        if worker_token is not None
        else os.environ.get("PORTRAIT_CRAFT_WORKER_TOKEN", "").strip()
    )
    if local_compute is not None:
        provider = local_compute
    else:
        mgr = ModelManager()
        # Cloud Run L4 / A100 (>= 16 GB VRAM) can keep all models resident for low-latency bursts.
        if mgr.snapshot.gpu.vram_total_mb >= 16384:
            mgr.set_runtime_config(execution_mode="resident", commercial_only=False)
        provider = LocalComputeProvider(model_manager=mgr)

    worker = FastAPI(
        title="Portrait Craft BYO Cloud GPU Worker",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
    )

    def _verify_bearer(authorization: str | None = Header(default=None)) -> None:
        if allow_unauthenticated and not resolved_token:
            return
        if not resolved_token:
            raise HTTPException(
                status_code=503,
                detail="Worker token is not configured. Set PORTRAIT_CRAFT_WORKER_TOKEN.",
            )
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer authorization token.")
        candidate = authorization[7:].strip()
        if not secrets.compare_digest(candidate, resolved_token):
            raise HTTPException(status_code=401, detail="Invalid Bearer token.")

    @worker.get("/v1/health", dependencies=[Depends(_verify_bearer)])
    async def health() -> dict[str, Any]:
        mgr = provider.model_manager
        snap = mgr.snapshot
        slots = mgr.active_slot_states()
        return {
            "status": "ready",
            "worker": "portrait-craft-cloud-gpu",
            "gpu": snap.gpu.name,
            "backend": snap.gpu.backend,
            "vram_total_mb": snap.gpu.vram_total_mb,
            "effective_tier": snap.effective_tier,
            "execution_mode": mgr.config.execution_mode,
            "installed_slots": [slot for slot, info in slots.items() if info.get("installed")],
        }

    @worker.post("/v1/inspect-faces", dependencies=[Depends(_verify_bearer)])
    async def inspect_faces(payload: WorkerInspectRequest) -> dict[str, Any]:
        image = await asyncio.to_thread(_decode_b64_rgb, payload.image_b64)
        arr = np.asarray(image, dtype=np.uint8)
        faces = await asyncio.to_thread(provider.engine.analyze, arr)
        summary = provider.engine.summarize(faces, arr.shape, provider="cloud-gpu-worker")
        return summary.model_dump(mode="json")

    @worker.post("/v1/retouch", dependencies=[Depends(_verify_bearer)])
    async def retouch(payload: WorkerRetouchRequest) -> dict[str, Any]:
        image = await asyncio.to_thread(_decode_b64_rgb, payload.image_b64)
        out_img, layers = await provider.retouch_portrait(
            image,
            payload.preset,
            payload.face_summary,
            session_tone_targets=payload.session_tone_targets,
        )
        encoded = await asyncio.to_thread(_encode_rgb_b64, out_img)
        return {
            "image_b64": encoded,
            "layers": [layer.model_dump(mode="json") for layer in layers],
        }

    @worker.post("/v1/color-grade", dependencies=[Depends(_verify_bearer)])
    async def color_grade(payload: WorkerColorGradeRequest) -> dict[str, Any]:
        image = await asyncio.to_thread(_decode_b64_rgb, payload.image_b64)
        out_img = await provider.color_grade(image, payload.preset)
        encoded = await asyncio.to_thread(_encode_rgb_b64, out_img)
        return {"image_b64": encoded}

    return worker
