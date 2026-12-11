"""FastAPI Cloud GPU Slot Worker implementing Portrait-Craft `/v1/capabilities` & `/v1/slots/{slot}`.

Security & Privacy guarantees:
  - Constant-time Bearer token verification (PORTRAIT_CRAFT_CLOUD_TOKEN).
  - Pure in-memory image processing: user photos are never written to disk.
  - Supports `--commercial-only` / `CLOUD_WORKER_COMMERCIAL_ONLY=1` so the exact same
    worker code can also power the Commercial-Safe track with 🟢 Apache-2.0 / MIT models only.
"""

from __future__ import annotations

import argparse
import hmac
import io
import json
import os
import time
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from PIL import Image

from cloud_worker.model_registry import (
    CloudGpuInfo,
    CloudSlotManager,
    SlotRunnerFn,
    probe_cloud_gpu,
)

WORKER_VERSION = "1.0.0"


def _encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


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

    app = FastAPI(
        title="Portrait-Craft Cloud GPU Slot Worker",
        version=WORKER_VERSION,
    )
    app.state.slot_manager = manager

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
        return {
            "status": "ready",
            "worker_version": WORKER_VERSION,
            "gpu_name": manager.gpu.name,
            "vram_total_mb": manager.gpu.vram_total_mb,
            "cloud_tier": manager.gpu.cloud_tier,
            "tier_code": manager.gpu.tier_code,
            "commercial_only": manager.commercial_only,
        }

    @app.get("/v1/capabilities", dependencies=[Depends(verify_bearer)])
    async def capabilities() -> dict[str, Any]:
        loaded = manager.loaded_model_ids()
        specs = manager.available_specs()
        return {
            "status": "ready",
            "worker_version": WORKER_VERSION,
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

    @app.post("/v1/slots/{slot}", dependencies=[Depends(verify_bearer)])
    async def run_slot_endpoint(
        request: Request,
        slot: str,
        image: Annotated[UploadFile, File(...)],
        mask: Annotated[UploadFile | None, File()] = None,
        model_id: Annotated[str | None, Form()] = None,
        params_json: Annotated[str | None, Form()] = None,
    ) -> Response:
        spec = manager.resolve_spec(slot, model_id=model_id)
        if spec is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Slot '{slot}' (model_id={model_id!r}) unavailable for current GPU VRAM "
                    f"({manager.gpu.vram_total_mb} MB) or commercial_only={manager.commercial_only}."
                ),
            )

        raw_img = await image.read()
        try:
            with Image.open(io.BytesIO(raw_img)) as opened:
                opened.load()
                in_img = opened.copy()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid image upload: {exc}") from exc

        in_mask: Image.Image | None = None
        if mask is not None:
            raw_mask = await mask.read()
            try:
                with Image.open(io.BytesIO(raw_mask)) as opened_m:
                    opened_m.load()
                    in_mask = opened_m.copy()
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid mask upload: {exc}") from exc

        # Extract optional multi-reference images (`ref_1`, `ref_2`, ..., or repeated `refs`)
        in_refs: list[Image.Image] = []
        form = await request.form()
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
            try:
                with Image.open(io.BytesIO(raw_ref)) as opened_r:
                    opened_r.load()
                    in_refs.append(opened_r.copy())
            except Exception as exc:
                raise HTTPException(
                    status_code=422, detail=f"Invalid reference image '{field_name}': {exc}"
                ) from exc

        params: dict[str, Any] = {}
        if params_json:
            try:
                parsed = json.loads(params_json)
                if not isinstance(parsed, dict):
                    raise ValueError("params_json must be a JSON object")
                params = parsed
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        started = time.perf_counter()
        try:
            output = manager.run_slot(spec, in_img, mask=in_mask, refs=in_refs, params=params)
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Cloud slot '{slot}' inference failed: {exc}") from exc
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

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
