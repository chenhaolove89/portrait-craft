"""FastAPI routes for non-destructive burst/group-photo Open-Eye Best-Face Swap (`睁眼换脸`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.core.color import SRGB_ICC, read_srgb
from portrait_craft.core.inspect import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_RAW_EXTENSIONS
from portrait_craft.core.security import PathSecurityError
from portrait_craft.retouch.face_swap import (
    SwapRegionMode,
    select_best_donor_labels_streaming,
    swap_open_eyes_from_donors,
)

if TYPE_CHECKING:
    from portrait_craft.runtime import AppContainer


class BurstEyeSwapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_path: str = Field(min_length=1, max_length=4096)
    donor_paths: list[str] = Field(min_length=1, max_length=24)
    output_dir: str | None = Field(default=None, max_length=4096)
    target_face_indices: list[int] | None = Field(default=None, max_length=16)
    region_mode: SwapRegionMode = "eyes_only"
    allow_already_open: bool = False


class RescuedFaceItem(BaseModel):
    target_face_index: int
    donor_path: str
    donor_filename: str
    donor_face_index: int
    identity_similarity: float
    before_eye_status: str
    after_eye_status: str
    donor_sharpness: float
    region_mode: Literal["eyes_only", "full_face"]


class BurstEyeSwapResponse(BaseModel):
    rescued_count: int
    output_path: str | None = None
    rescued_faces: list[RescuedFaceItem] = Field(default_factory=list)
    skipped_reasons: list[str] = Field(default_factory=list)
    models_used: list[str] = Field(default_factory=list)
    message: str


def _decode_rgb_u8_sync(deps: AppContainer, path: Path, *, screening_max_edge: int | None = None) -> np.ndarray:
    if path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
        working = deps.raw_decoder.decode_to_working_srgb(
            path,
            half_size=(screening_max_edge is not None),
        )
        if screening_max_edge is not None:
            working = working.resized(screening_max_edge)
        return np.asarray(working.to_image(), dtype=np.uint8)
    img = read_srgb(path).convert("RGB")
    if screening_max_edge is not None and max(img.size) > screening_max_edge:
        scale = screening_max_edge / float(max(img.size))
        img = img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
            Image.Resampling.BILINEAR,
        )
    return np.asarray(img, dtype=np.uint8)


async def _decode_rgb_u8(deps: AppContainer, path: Path) -> np.ndarray:
    return await asyncio.to_thread(_decode_rgb_u8_sync, deps, path)


def _resolve_non_destructive_swap_output(
    deps: AppContainer,
    target_resolved: Path,
    explicit_output_dir: str | None,
    staging_fallback_dir: Path,
) -> Path:
    if explicit_output_dir and explicit_output_dir.strip():
        out_dir = deps.path_guard.validate_write_path(explicit_output_dir.strip())
    elif not deps.path_guard.write_roots:
        out_dir = target_resolved.parent
    else:
        try:
            out_dir = deps.path_guard.validate_write_path(target_resolved.parent)
        except PathSecurityError:
            staging_fallback_dir.mkdir(parents=True, exist_ok=True)
            out_dir = staging_fallback_dir

    base_stem = f"{target_resolved.stem}_openeyes"
    candidate = out_dir / f"{base_stem}.png"
    counter = 2
    while candidate.exists() or candidate.resolve(strict=False) == target_resolved:
        candidate = out_dir / f"{base_stem}_{counter}.png"
        counter += 1
    return candidate


def register_face_swap_routes(
    api: FastAPI,
    deps: AppContainer,
    *,
    staging_dir: Path,
) -> None:
    """Mount `/api/culling/swap-open-eyes` onto the FastAPI app."""

    @api.post("/api/culling/swap-open-eyes", response_model=BurstEyeSwapResponse)
    async def culling_swap_open_eyes(payload: BurstEyeSwapRequest) -> BurstEyeSwapResponse:
        try:
            target_res = deps.path_guard.validate_readable_path(
                payload.target_path, must_exist=True, expect_dir=False,
            )
            if target_res.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image format: {target_res.suffix}")

            donor_resolved: list[tuple[str, Path]] = []
            for raw_d in payload.donor_paths:
                d_res = deps.path_guard.validate_readable_path(
                    raw_d, must_exist=True, expect_dir=False,
                )
                if d_res == target_res:
                    continue
                if d_res.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                donor_resolved.append((raw_d, d_res))

            if not donor_resolved:
                raise ValueError("请提供至少 1 张不同于当前照片的同组连拍参考图。")

            out_path = _resolve_non_destructive_swap_output(
                deps, target_res, payload.output_dir, staging_dir,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        def _execute_two_phase_swap():
            # Phase 1: Stream donor previews one frame at a time at <=2048px (half_size for RAWs) so a 24-frame
            # 61MP RAW burst uses <150 MB RAM instead of 4.5 GB, and returns instantly if no rescue is needed!
            donor_map = dict(donor_resolved)
            if len(donor_resolved) > 2:
                target_preview = _decode_rgb_u8_sync(deps, target_res, screening_max_edge=2048)

                def _iter_donor_previews():
                    for raw_d, d_res in donor_resolved:
                        yield raw_d, _decode_rgb_u8_sync(deps, d_res, screening_max_edge=2048)

                winning_labels, pre_skipped, needed_any = select_best_donor_labels_streaming(
                    payload.target_path,
                    target_preview,
                    _iter_donor_previews(),
                    deps.local_compute.engine.face_analyzer,
                    vision_suite=deps.local_compute.vision_suite,
                    target_face_indices=payload.target_face_indices,
                    allow_already_open=payload.allow_already_open,
                )
                del target_preview
                if not needed_any or not winning_labels:
                    from portrait_craft.retouch.face_swap import BurstEyeSwapResult

                    return BurstEyeSwapResult(np.empty((0, 0, 3), dtype=np.uint8), [], pre_skipped)
                selected_donors = [(lbl, donor_map[lbl]) for lbl in winning_labels if lbl in donor_map]
            else:
                selected_donors = donor_resolved

            # Phase 2: Decode ONLY target + the 1-2 winning donor frames at 1:1 full native resolution!
            target_rgb = _decode_rgb_u8_sync(deps, target_res)
            donor_arrays = [(raw_d, _decode_rgb_u8_sync(deps, d_res)) for raw_d, d_res in selected_donors]
            return swap_open_eyes_from_donors(
                payload.target_path,
                target_rgb,
                donor_arrays,
                deps.local_compute.engine.face_analyzer,
                vision_suite=deps.local_compute.vision_suite,
                inpainter=deps.local_compute.engine.inpainter,
                target_face_indices=payload.target_face_indices,
                region_mode=payload.region_mode,
                allow_already_open=payload.allow_already_open,
            )

        result = await asyncio.to_thread(_execute_two_phase_swap)
        if not result.rescued_faces:
            msg = (
                "；".join(result.skipped_reasons)
                if result.skipped_reasons
                else "当前照片所有人物均已自然睁眼，无需换脸合成。"
            )
            return BurstEyeSwapResponse(
                rescued_count=0,
                output_path=None,
                rescued_faces=[],
                skipped_reasons=result.skipped_reasons,
                message=msg,
            )

        def _save_png() -> None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result.composite_rgb, mode="RGB").save(
                out_path, format="PNG", compress_level=3, icc_profile=SRGB_ICC,
            )

        await asyncio.to_thread(_save_png)
        items = [
            RescuedFaceItem(
                target_face_index=item.target_face_index,
                donor_path=item.donor_source,
                donor_filename=Path(item.donor_source).name,
                donor_face_index=item.donor_face_index,
                identity_similarity=item.identity_similarity,
                before_eye_status=item.before_eye_status,
                after_eye_status=item.after_eye_status,
                donor_sharpness=item.donor_sharpness,
                region_mode=item.region_mode,
            )
            for item in result.rescued_faces
        ]
        summary_names = "、".join(
            f"人物{it.target_face_index + 1}(取自 {it.donor_filename})" for it in items
        )
        return BurstEyeSwapResponse(
            rescued_count=len(items),
            output_path=str(out_path),
            rescued_faces=items,
            skipped_reasons=result.skipped_reasons,
            models_used=list(result.models_used or []),
            message=f"已无损合成 {len(items)} 位人物睁眼表情：{summary_names} → {out_path.name}",
        )
