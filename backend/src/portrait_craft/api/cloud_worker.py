"""Optional BYO Cloud GPU Worker FastAPI server (Google Cloud Run L4 / GCE GPU / Self-Hosted).

Implements the shared dual-track `/v1/*` JSON inference contract consumed by `CloudComputeProvider`:
  - GET  /v1/health         — hardware/GPU status and installed model slots
  - GET  /v1/capabilities   — GPU VRAM, cloud tier (T4-24G / T5 / T6), commercial compliance & slots
  - POST /v1/slots/{slot}   — slot-level remote AI inference (matte, depth, relight, parsing, etc.)
  - POST /v1/inspect-faces  — face landmark & bounding box detection
  - POST /v1/retouch        — full local GPU portrait retouching pass
  - POST /v1/color-grade    — full portrait color grading pass

Designed to run inside the user's own private Google Cloud Run GPU (NVIDIA L4 24GB, scales to
zero when idle) or GCE GPU VM (A100 40G/80G, L40S, H100). Authenticated strictly via Bearer
token (`PORTRAIT_CRAFT_WORKER_TOKEN`) and defaults to commercial-only (`PORTRAIT_CRAFT_COMMERCIAL_ONLY=1`).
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

from portrait_craft.ai_runtime.hardware import (
    ALL_CAPABILITY_SLOTS,
    CapabilitySlot,
    recommend_cloud_tier,
)
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.models import FaceDetectionSummary, PresetConfig, SessionToneTarget

MAX_WORKER_IMAGE_BYTES = 32 * 1024 * 1024  # 32 MB decoded PNG/JPEG guardrail
CLOUD_SLOT_PROTOCOL_VERSION = "2.0"

_EXECUTED_VISION_SLOTS: tuple[CapabilitySlot, ...] = (
    "matte",
    "depth",
    "relight",
    "human_parsing",
    "scene_parsing",
    "face_detector",
    "demographics",
    "inpaint",
    "restore",
    "face_restore",
    "interactive_seg",
    "culling_iq",
)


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


class WorkerSlotRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    image_b64: str = Field(min_length=16, max_length=48 * 1024 * 1024)
    model_id: str | None = Field(default=None, max_length=128)
    mask_b64: str | None = Field(default=None, max_length=48 * 1024 * 1024)
    params: dict[str, Any] = Field(default_factory=dict)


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


def _decode_b64_mask(payload: str) -> np.ndarray:
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid base64 mask payload: {exc}") from exc
    if len(raw) > MAX_WORKER_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Mask payload exceeds 32 MB worker limit.")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("L"), dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Unable to decode mask: {exc}") from exc


def _encode_rgb_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_u8_mask_b64(mask: np.ndarray) -> str:
    arr = np.asarray(mask)
    if arr.dtype != np.uint8:
        arr = np.rint(np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_u16_depth_b64(depth: np.ndarray) -> str:
    arr = np.rint(np.clip(np.asarray(depth, dtype=np.float32), 0.0, 1.0) * 65535.0).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_normals_b64(normals: np.ndarray) -> str:
    arr = np.rint(np.clip((np.asarray(normals, dtype=np.float32) * 0.5 + 0.5), 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _resolve_commercial_only_flag(explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("PORTRAIT_CRAFT_COMMERCIAL_ONLY", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def create_cloud_worker_app(
    *,
    local_compute: LocalComputeProvider | None = None,
    worker_token: str | None = None,
    allow_unauthenticated: bool = False,
    commercial_only: bool | None = None,
) -> FastAPI:
    """Build the standalone GPU worker FastAPI app for Google Cloud Run / GCE deployment."""
    resolved_token = (
        worker_token
        if worker_token is not None
        else os.environ.get("PORTRAIT_CRAFT_WORKER_TOKEN", "").strip()
    )
    resolved_commercial_only = _resolve_commercial_only_flag(commercial_only)
    if local_compute is not None:
        provider = local_compute
        if commercial_only is not None:
            provider.model_manager.set_runtime_config(commercial_only=resolved_commercial_only)
    else:
        mgr = ModelManager()
        # Cloud Run L4 / A100 (>= 16 GB VRAM) can keep models resident while strictly preserving
        # commercial-only compliance unless explicitly opted out via PORTRAIT_CRAFT_COMMERCIAL_ONLY=0.
        if mgr.snapshot.gpu.vram_total_mb >= 16384:
            mgr.set_runtime_config(
                execution_mode="resident",
                commercial_only=resolved_commercial_only,
            )
        else:
            mgr.set_runtime_config(commercial_only=resolved_commercial_only)
        provider = LocalComputeProvider(model_manager=mgr)

    worker = FastAPI(
        title="Portrait Craft BYO Cloud GPU Worker",
        version=CLOUD_SLOT_PROTOCOL_VERSION,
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

    def _capabilities_payload() -> dict[str, Any]:
        mgr = provider.model_manager
        snap = mgr.snapshot
        slots = mgr.active_slot_states()
        strict_commercial = bool(mgr.config.commercial_only)
        remote_tier, ultra_class = (
            recommend_cloud_tier(snap.gpu.vram_total_mb)
            if snap.gpu.vram_total_mb > 0
            else (snap.effective_tier, snap.ultra_memory_class)
        )
        installed_models = []
        for spec in mgr.catalog.models:
            if not mgr.is_installed(spec.id):
                continue
            if strict_commercial and not spec.is_commercial_safe:
                continue
            installed_models.append(
                {
                    "id": spec.id,
                    "slot": spec.slot,
                    "runtime": spec.runtime,
                    "precision": spec.precision,
                    "license": spec.license,
                    "license_tier": spec.license_tier,
                    "commercial_ok": spec.is_commercial_safe,
                }
            )
        return {
            "protocol_version": CLOUD_SLOT_PROTOCOL_VERSION,
            "status": "ready",
            "worker": "portrait-craft-cloud-gpu",
            "commercial_only": strict_commercial,
            "allowed_license_tiers": (
                ["commercial_safe"]
                if strict_commercial
                else ["commercial_safe", "conditional_community", "personal_non_commercial"]
            ),
            "gpu": {
                "name": snap.gpu.name,
                "vendor": snap.gpu.vendor,
                "backend": snap.gpu.backend,
                "vram_total_mb": snap.gpu.vram_total_mb,
                "vram_free_mb": snap.gpu.vram_free_mb,
                "compute_capability": snap.gpu.compute_capability,
            },
            "effective_tier": snap.effective_tier,
            "remote_tier": remote_tier,
            "ultra_memory_class": ultra_class,
            "execution_mode": mgr.config.execution_mode,
            "supported_slots": list(_EXECUTED_VISION_SLOTS),
            "installed_slots": [slot for slot, info in slots.items() if info.get("installed")],
            "installed_models": installed_models,
            "compliance": mgr.compliance_audit(),
        }

    @worker.get("/v1/health", dependencies=[Depends(_verify_bearer)])
    async def health() -> dict[str, Any]:
        mgr = provider.model_manager
        snap = mgr.snapshot
        slots = mgr.active_slot_states()
        remote_tier, ultra_class = (
            recommend_cloud_tier(snap.gpu.vram_total_mb)
            if snap.gpu.vram_total_mb > 0
            else (snap.effective_tier, snap.ultra_memory_class)
        )
        return {
            "protocol_version": CLOUD_SLOT_PROTOCOL_VERSION,
            "status": "ready",
            "worker": "portrait-craft-cloud-gpu",
            "gpu": snap.gpu.name,
            "backend": snap.gpu.backend,
            "vram_total_mb": snap.gpu.vram_total_mb,
            "effective_tier": snap.effective_tier,
            "remote_tier": remote_tier,
            "ultra_memory_class": ultra_class,
            "execution_mode": mgr.config.execution_mode,
            "commercial_only": bool(mgr.config.commercial_only),
            "installed_slots": [slot for slot, info in slots.items() if info.get("installed")],
        }

    @worker.get("/v1/capabilities", dependencies=[Depends(_verify_bearer)])
    async def capabilities() -> dict[str, Any]:
        return _capabilities_payload()

    def _execute_slot_sync(
        slot: CapabilitySlot,
        image_rgb: np.ndarray,
        payload: WorkerSlotRequest,
    ) -> tuple[str, dict[str, Any]]:
        vision = provider.vision_suite
        params = payload.params or {}
        h, w = image_rgb.shape[:2]

        if slot == "matte":
            res = vision.predict_matte(image_rgb)
            if res is None:
                raise HTTPException(status_code=503, detail="No installed matte model on worker.")
            matte, model_id = res
            return model_id, {"matte_png_b64": _encode_u8_mask_b64(matte), "shape": [h, w]}

        if slot == "depth":
            res = vision.predict_depth(image_rgb)
            if res is None:
                raise HTTPException(status_code=503, detail="No installed depth model on worker.")
            depth, model_id = res
            return model_id, {
                "depth_png_b64": _encode_u16_depth_b64(depth),
                "bit_depth": 16,
                "shape": [h, w],
            }

        if slot == "relight":
            res = vision.predict_surface_normals(image_rgb)
            if res is None:
                raise HTTPException(status_code=503, detail="No installed relight normal model on worker.")
            normals, model_id = res
            return model_id, {
                "normals_png_b64": _encode_normals_b64(normals),
                "encoding": "rgb_u8_unit",
                "shape": [h, w],
            }

        if slot == "human_parsing":
            maps = vision.predict_human_parsing(image_rgb)
            if maps is None:
                raise HTTPException(status_code=503, detail="No installed human_parsing model on worker.")
            return maps.model_id, {
                "masks_png_b64": {
                    "clothing": _encode_u8_mask_b64(maps.clothing),
                    "body_skin": _encode_u8_mask_b64(maps.body_skin),
                    "hands_skin": _encode_u8_mask_b64(maps.hands_skin),
                    "face_neck_skin": _encode_u8_mask_b64(maps.face_neck_skin),
                    "hair": _encode_u8_mask_b64(maps.hair),
                    "footwear": _encode_u8_mask_b64(maps.footwear),
                    "person": _encode_u8_mask_b64(maps.person),
                },
                "shape": [h, w],
            }

        if slot == "scene_parsing":
            maps = vision.predict_scene_parsing(image_rgb)
            if maps is None:
                raise HTTPException(status_code=503, detail="No installed scene_parsing model on worker.")
            return maps.model_id, {
                "masks_png_b64": {
                    "sky": _encode_u8_mask_b64(maps.sky),
                    "signboard": _encode_u8_mask_b64(maps.signboard),
                    "building_structure": _encode_u8_mask_b64(maps.building_structure),
                    "vegetation": _encode_u8_mask_b64(maps.vegetation),
                    "water": _encode_u8_mask_b64(maps.water),
                    "person": _encode_u8_mask_b64(maps.person),
                },
                "shape": [h, w],
            }

        if slot == "face_detector":
            score_thresh = params.get("score_thresh")
            nms_thresh = float(params.get("nms_thresh", 0.40))
            detected = vision.detect_faces(
                image_rgb,
                score_thresh=float(score_thresh) if score_thresh is not None else None,
                nms_thresh=nms_thresh,
            )
            if detected is None:
                raise HTTPException(status_code=503, detail="No installed face_detector model on worker.")
            candidates = provider.model_manager.resolve_slot_candidates("face_detector")
            model_id = detected[0].model_id if detected else (candidates[0][0].id if candidates else "unknown")
            return model_id, {
                "faces": [
                    {
                        "bounds": list(item.bounds),
                        "score": float(item.score),
                        "keypoints_5": item.keypoints_5.tolist() if item.keypoints_5 is not None else None,
                    }
                    for item in detected
                ],
                "shape": [h, w],
            }

        if slot == "demographics":
            pred = vision.predict_face_demographics(image_rgb)
            if pred is None:
                raise HTTPException(status_code=503, detail="No installed demographics model on worker.")
            return pred.model_id, {
                "age_years": float(pred.age_years),
                "age_group": pred.age_group,
                "gender_hint": pred.gender_hint,
                "female_prob": float(pred.female_prob),
                "confidence": float(pred.confidence),
            }

        if slot == "inpaint":
            if not payload.mask_b64:
                raise HTTPException(status_code=422, detail="Slot 'inpaint' requires 'mask_b64'.")
            mask_u8 = _decode_b64_mask(payload.mask_b64)
            res = vision.inpaint_roi(image_rgb, mask_u8, engine_mode="ai")
            if res is None:
                raise HTTPException(status_code=503, detail="No installed inpaint model on worker.")
            out_rgb, model_id = res
            return model_id, {"image_b64": _encode_rgb_b64(Image.fromarray(out_rgb, mode="RGB"))}

        if slot == "restore":
            mode_raw = str(params.get("mode", "denoise"))
            mode: Any = "deblur" if mode_raw == "deblur" else "denoise"
            res = vision.restore_image_tiled(image_rgb.astype(np.float32) / 255.0, mode=mode)
            if res is None:
                raise HTTPException(status_code=503, detail="No installed restore model on worker.")
            restored_f32, model_id, tile_size = res
            out_u8 = np.rint(np.clip(restored_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
            return model_id, {
                "image_b64": _encode_rgb_b64(Image.fromarray(out_u8, mode="RGB")),
                "tile_size": int(tile_size),
            }

        if slot == "face_restore":
            fidelity_w = float(params.get("fidelity_w", 0.80))
            res = vision.restore_face_crop(image_rgb, fidelity_w=fidelity_w)
            if res is None:
                raise HTTPException(status_code=503, detail="No installed face_restore model on worker.")
            face_u8, model_id = res
            return model_id, {"image_b64": _encode_rgb_b64(Image.fromarray(face_u8, mode="RGB"))}

        if slot == "interactive_seg":
            raw_points = params.get("points") or []
            raw_labels = params.get("labels") or []
            raw_box = params.get("box")
            points = [(float(p[0]), float(p[1])) for p in raw_points if isinstance(p, (list, tuple)) and len(p) >= 2]
            labels = [int(lbl) for lbl in raw_labels]
            box = (
                (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
                if isinstance(raw_box, (list, tuple)) and len(raw_box) >= 4
                else None
            )
            if not points and box is None:
                raise HTTPException(
                    status_code=422,
                    detail="Slot 'interactive_seg' requires params.points and/or params.box.",
                )
            res = vision.predict_interactive_mask(image_rgb, points=points, labels=labels, box=box)
            if res is None:
                raise HTTPException(status_code=503, detail="No installed interactive_seg model on worker.")
            return res.model_id, {
                "mask_png_b64": _encode_u8_mask_b64(res.mask),
                "binary_mask_png_b64": _encode_u8_mask_b64(res.binary_mask),
                "iou_score": float(res.iou_score),
                "shape": [h, w],
            }

        if slot == "culling_iq":
            res = vision.predict_culling_embedding(image_rgb)
            if res is None:
                raise HTTPException(status_code=503, detail="No installed culling_iq model on worker.")
            return res.model_id, {
                "embedding": [float(v) for v in res.embedding.tolist()],
                "dim": int(res.embedding.shape[0]),
            }

        raise HTTPException(
            status_code=503,
            detail=f"Slot '{slot}' is not mounted on this commercial worker instance.",
        )

    @worker.post("/v1/slots/{slot}", dependencies=[Depends(_verify_bearer)])
    async def execute_slot(slot: str, payload: WorkerSlotRequest) -> dict[str, Any]:
        if slot not in ALL_CAPABILITY_SLOTS:
            raise HTTPException(status_code=404, detail=f"Unknown capability slot: {slot!r}")

        mgr = provider.model_manager
        strict_commercial = bool(mgr.config.commercial_only)
        typed_slot: CapabilitySlot = slot  # type: ignore[assignment]

        if payload.model_id:
            requested_spec = mgr.catalog.get(payload.model_id)
            if requested_spec is None:
                raise HTTPException(status_code=422, detail=f"Unknown model_id: {payload.model_id!r}")
            if requested_spec.slot != typed_slot:
                raise HTTPException(
                    status_code=422,
                    detail=f"Model '{payload.model_id}' belongs to slot '{requested_spec.slot}', not '{typed_slot}'.",
                )
            if strict_commercial and not requested_spec.is_commercial_safe:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        f"Commercial-only cloud worker blocked non-commercial model '{requested_spec.id}' "
                        f"({requested_spec.license}, tier={requested_spec.license_tier})."
                    ),
                )
            if not mgr.is_installed(requested_spec.id):
                raise HTTPException(
                    status_code=503,
                    detail=f"Requested model '{requested_spec.id}' is not installed on this worker.",
                )

        image = await asyncio.to_thread(_decode_b64_rgb, payload.image_b64)
        image_rgb = np.asarray(image, dtype=np.uint8)
        used_model_id, output = await asyncio.to_thread(
            _execute_slot_sync,
            typed_slot,
            image_rgb,
            payload,
        )
        used_spec = mgr.catalog.get(used_model_id)
        if strict_commercial and used_spec is not None and not used_spec.is_commercial_safe:
            raise HTTPException(
                status_code=403,
                detail=f"Commercial-only guardrail blocked output from non-commercial model '{used_model_id}'.",
            )
        return {
            "protocol_version": CLOUD_SLOT_PROTOCOL_VERSION,
            "slot": typed_slot,
            "model_id": used_model_id,
            "license": used_spec.license if used_spec is not None else "unknown",
            "license_tier": used_spec.license_tier if used_spec is not None else "commercial_safe",
            "commercial_ok": used_spec.is_commercial_safe if used_spec is not None else True,
            "commercial_only_worker": strict_commercial,
            "output": output,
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
