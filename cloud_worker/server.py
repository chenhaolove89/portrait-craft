"""FastAPI Cloud GPU Slot Worker implementing Portrait-Craft `/v1/capabilities` & `/v1/slots/{slot}`.

Security & Privacy guarantees:
  - Constant-time Bearer token verification (PORTRAIT_CRAFT_CLOUD_TOKEN).
  - Pure in-memory image processing: user photos are never written to disk.
  - Supports `--commercial-only` / `CLOUD_WORKER_COMMERCIAL_ONLY=1` so the exact same
    worker code can also power the Commercial-Safe track with 🟢 Apache-2.0 / MIT models only.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
import io
import json
import os
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from PIL import Image, ImageOps

from cloud_worker.model_registry import (
    CloudGpuInfo,
    CloudSlotManager,
    SlotRunnerFn,
    probe_cloud_gpu,
)

WORKER_VERSION = "1.1.0"


def _encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _decode_png_bytes(raw: bytes, label: str) -> Image.Image:
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            opened.load()
            transposed = ImageOps.exif_transpose(opened)
            return transposed.copy()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid {label}: {exc}") from exc


def create_worker_app(
    *,
    auth_token: str | None = None,
    commercial_only: bool | None = None,
    gpu_info: CloudGpuInfo | None = None,
    custom_runners: dict[str, SlotRunnerFn] | None = None,
) -> FastAPI:
    expected_token = (
        auth_token
        if auth_token is not None
        else os.environ.get("PORTRAIT_CRAFT_CLOUD_TOKEN", "").strip()
    )
    enforce_commercial = (
        commercial_only
        if commercial_only is not None
        else os.environ.get("CLOUD_WORKER_COMMERCIAL_ONLY", "").strip().lower() in {"1", "true", "yes"}
    )
    manager = CloudSlotManager(
        gpu_info=gpu_info or probe_cloud_gpu(),
        commercial_only=enforce_commercial,
        custom_runners=custom_runners,
    )
    gpu_lock = asyncio.Lock()

    app = FastAPI(
        title="Portrait-Craft Cloud GPU Slot Worker",
        version=WORKER_VERSION,
    )
    app.state.slot_manager = manager
    app.state.gpu_lock = gpu_lock

    def verify_bearer(request: Request) -> None:
        if not expected_token:
            return
        header = request.headers.get("authorization", "")
        if not header.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer authorization token.")
        supplied = header[len("Bearer ") :].strip()
        if not hmac.compare_digest(supplied, expected_token):
            raise HTTPException(status_code=401, detail="Invalid Bearer authorization token.")

    @app.get("/v1/health", dependencies=[Depends(verify_bearer)])
    async def health() -> dict[str, Any]:
        await asyncio.to_thread(manager.refresh_vram)
        return {
            "status": "ready",
            "worker_version": WORKER_VERSION,
            "gpu": manager.gpu.name,
            "gpu_name": manager.gpu.name,
            "vram_total_mb": manager.gpu.vram_total_mb,
            "vram_free_mb": manager.gpu.vram_free_mb,
            "cloud_tier": manager.gpu.cloud_tier,
            "tier_code": manager.gpu.tier_code,
            "commercial_only": manager.commercial_only,
        }

    @app.get("/v1/capabilities", dependencies=[Depends(verify_bearer)])
    async def capabilities() -> dict[str, Any]:
        await asyncio.to_thread(manager.refresh_vram)
        loaded = manager.loaded_model_ids()
        specs = manager.available_specs()
        return {
            "status": "ready",
            "worker_version": WORKER_VERSION,
            "gpu": {
                "name": manager.gpu.name,
                "backend": "cuda" if manager.gpu.vram_total_mb > 0 else "cpu",
                "vram_total_mb": manager.gpu.vram_total_mb,
                "vram_free_mb": manager.gpu.vram_free_mb,
            },
            "gpu_name": manager.gpu.name,
            "vram_total_mb": manager.gpu.vram_total_mb,
            "vram_free_mb": manager.gpu.vram_free_mb,
            "cloud_tier": manager.gpu.cloud_tier,
            "tier_code": manager.gpu.tier_code,
            "commercial_only": manager.commercial_only,
            "resident_mode": manager.gpu.resident_mode,
            "slots": [
                {
                    "slot": spec.slot,
                    "model_id": spec.model_id,
                    "name": spec.name,
                    "precision": spec.precision,
                    "license": spec.license,
                    "license_tier": spec.license_tier,
                    "commercial_ok": spec.commercial_ok,
                    "loaded_in_vram": spec.model_id in loaded,
                    "max_input_size": spec.max_input_size,
                }
                for spec in specs
            ],
        }

    @app.post("/v1/unload", dependencies=[Depends(verify_bearer)])
    async def unload_models(request: Request) -> Response:
        model_id: str | None = None
        raw_body = await request.body()
        if raw_body.strip():
            try:
                parsed = json.loads(raw_body)
                if isinstance(parsed, dict) and parsed.get("model_id"):
                    model_id = str(parsed["model_id"])
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"Invalid JSON body: {exc}") from exc
        async with gpu_lock:
            result = await asyncio.to_thread(manager.unload, model_id)
        return Response(
            content=json.dumps(result, ensure_ascii=False),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/v1/slots/{slot}", dependencies=[Depends(verify_bearer)])
    async def run_slot_endpoint(request: Request, slot: str) -> Response:
        content_type = (request.headers.get("content-type") or "").lower()
        is_json_request = "application/json" in content_type

        model_id: str | None = None
        in_img: Image.Image | None = None
        in_mask: Image.Image | None = None
        in_refs: list[Image.Image] = []
        params: dict[str, Any] = {}

        if is_json_request:
            try:
                body = await request.json()
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"Invalid JSON payload: {exc}") from exc
            if not isinstance(body, dict):
                raise HTTPException(status_code=422, detail="JSON body must be an object.")
            raw_model_id = body.get("model_id")
            if raw_model_id:
                model_id = str(raw_model_id)
            raw_params = body.get("params")
            if raw_params is not None:
                if not isinstance(raw_params, dict):
                    raise HTTPException(status_code=422, detail="params must be a JSON object.")
                params = raw_params
            image_b64 = body.get("image_b64")
            if not isinstance(image_b64, str) or not image_b64:
                raise HTTPException(status_code=422, detail="Missing required field: image_b64")
            try:
                in_img = _decode_png_bytes(base64.b64decode(image_b64), "image_b64")
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid base64 image_b64: {exc}") from exc
            mask_b64 = body.get("mask_b64")
            if isinstance(mask_b64, str) and mask_b64:
                try:
                    in_mask = _decode_png_bytes(base64.b64decode(mask_b64), "mask_b64")
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid base64 mask_b64: {exc}") from exc
            refs_b64 = body.get("refs_b64")
            if isinstance(refs_b64, list):
                for idx, ref_b64 in enumerate(refs_b64[:16], start=1):
                    if isinstance(ref_b64, str) and ref_b64:
                        try:
                            in_refs.append(_decode_png_bytes(base64.b64decode(ref_b64), f"refs_b64[{idx}]"))
                        except HTTPException:
                            raise
                        except Exception as exc:
                            raise HTTPException(
                                status_code=422, detail=f"Invalid base64 refs_b64[{idx}]: {exc}"
                            ) from exc
        else:
            form = await request.form()
            image_field = form.get("image")
            if image_field is None or not hasattr(image_field, "read"):
                raise HTTPException(status_code=422, detail="Missing required multipart file field: image")
            raw_img = await image_field.read()  # type: ignore[union-attr]
            in_img = _decode_png_bytes(raw_img, "image upload")

            mask_field = form.get("mask")
            if mask_field is not None and hasattr(mask_field, "read"):
                raw_mask = await mask_field.read()  # type: ignore[union-attr]
                if raw_mask:
                    in_mask = _decode_png_bytes(raw_mask, "mask upload")

            raw_model_id = form.get("model_id")
            if isinstance(raw_model_id, str) and raw_model_id.strip():
                model_id = raw_model_id.strip()

            params_json = form.get("params_json") or form.get("params")
            if isinstance(params_json, str) and params_json.strip():
                try:
                    parsed = json.loads(params_json)
                    if not isinstance(parsed, dict):
                        raise ValueError("params_json must be a JSON object")
                    params = parsed
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc

            # Extract optional multi-reference images (`ref_1`, `ref_2`, ..., or repeated `refs`)
            ref_uploads: list[tuple[str, Any]] = []
            for field_name, field_value in form.multi_items():
                if (field_name == "refs" or field_name.startswith("ref_")) and hasattr(field_value, "read"):
                    ref_uploads.append((field_name, field_value))

            def _ref_sort_key(item: tuple[str, Any]) -> tuple[int, str]:
                name = item[0]
                suffix = name.removeprefix("ref_")
                return (int(suffix), name) if suffix.isdigit() else (10_000, name)

            ref_uploads.sort(key=_ref_sort_key)
            for field_name, upload in ref_uploads[:16]:
                raw_ref = await upload.read()
                if not raw_ref:
                    continue
                in_refs.append(_decode_png_bytes(raw_ref, f"reference image '{field_name}'"))

        spec = manager.resolve_spec(slot, model_id=model_id)
        if spec is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Slot '{slot}' (model_id={model_id!r}) unavailable for current GPU VRAM "
                    f"({manager.gpu.vram_total_mb} MB) or commercial_only={manager.commercial_only}."
                ),
            )

        assert in_img is not None
        started = time.perf_counter()
        try:
            async with gpu_lock:
                output = await asyncio.to_thread(
                    manager.run_slot,
                    spec,
                    in_img,
                    mask=in_mask,
                    refs=in_refs,
                    params=params,
                )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except Exception as exc:
            manager._release_cuda_cache()
            err_msg = str(exc)
            lower = err_msg.lower()
            if "gated" in lower or "401" in lower or "403" in lower or "unauthorized" in lower:
                detail = (
                    f"Cloud slot '{slot}' ({spec.hf_repo}) 需要 HuggingFace 访问授权："
                    f"请在 Colab 第 2 个单元格填入已通过协议审批的 HF_TOKEN 后重启 Worker。（原始错误：{err_msg}）"
                )
            else:
                detail = f"Cloud slot '{slot}' inference failed: {err_msg}"
            raise HTTPException(status_code=500, detail=detail) from exc
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        if is_json_request:
            json_resp: dict[str, Any] = {
                "slot": slot,
                "model_id": spec.model_id,
                "license": spec.license,
                "license_tier": spec.license_tier,
                "commercial_ok": spec.commercial_ok,
                "output_kind": output.output_kind,
                "elapsed_ms": elapsed_ms,
                "metadata": output.metadata,
            }
            if output.image is not None:
                json_resp["image_b64"] = base64.b64encode(_encode_png(output.image)).decode("ascii")
            return Response(
                content=json.dumps(json_resp, ensure_ascii=False),
                media_type="application/json",
                headers={"Cache-Control": "no-store"},
            )

        if output.image is not None:
            return Response(
                content=_encode_png(output.image),
                media_type="image/png",
                headers={
                    "X-Slot-Model-Id": spec.model_id,
                    "X-Slot-Output-Kind": output.output_kind,
                    "X-Slot-Elapsed-Ms": str(elapsed_ms),
                    "X-Slot-Metadata": json.dumps(output.metadata, ensure_ascii=True),
                    "Cache-Control": "no-store",
                },
            )

        return Response(
            content=json.dumps(
                {
                    "slot": slot,
                    "model_id": spec.model_id,
                    "license": spec.license,
                    "license_tier": spec.license_tier,
                    "commercial_ok": spec.commercial_ok,
                    "output_kind": output.output_kind,
                    "elapsed_ms": elapsed_ms,
                    "metadata": output.metadata,
                },
                ensure_ascii=False,
            ),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    return app


app = create_worker_app()


def main() -> None:
    import uvicorn  # type: ignore[import-not-found]

    parser = argparse.ArgumentParser(description="Portrait-Craft Cloud GPU Slot Worker")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--commercial-only",
        action="store_true",
        help="Only advertise and run Apache-2.0 / MIT commercial_safe models.",
    )
    args = parser.parse_args()
    worker_app = create_worker_app(commercial_only=args.commercial_only)
    uvicorn.run(worker_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
