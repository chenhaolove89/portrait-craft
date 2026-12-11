"""Local desktop access to the non-commercial BeautyGRPO research model."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from base64 import b64encode
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.models import EditRecipe
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.security import PathSecurityError
from portrait_craft.retouch.beautygrpo_runtime import LocalBeautyGRPO, windows_bundle_present
from portrait_craft.retouch.face import RGBImage
from portrait_craft.runtime import AppContainer

_PREVIEW_EDGE = 1920


class PersonalBeautyGRPOStatus(BaseModel):
    state: Literal["needs_bundle", "ready", "unsupported"]
    bundle_path: str | None = None


class PersonalBundleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bundle_path: str = Field(min_length=1, max_length=4096)


class PersonalComparisonRequest(EditRecipe):
    model_config = ConfigDict(extra="forbid")
    input_path: str = Field(min_length=1, max_length=4096)
    adult_confirmed: StrictBool


class PersonalComparisonResult(BaseModel):
    applied: bool
    message: str | None = None
    baseline: str | None = None
    evaluated: str | None = None


def _encode_comparison_image(working: WorkingImage) -> str:
    buffer = BytesIO()
    working.resized(_PREVIEW_EDGE).to_image().save(buffer, format="PNG", icc_profile=SRGB_ICC)
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def register_personal_model_routes(
    api: FastAPI,
    deps: AppContainer,
    *,
    is_local: Callable[[Request], bool],
) -> Callable[[], PersonalBeautyGRPOStatus]:
    config_path = deps.local_compute.model_manager.models_dir / "beautygrpo-personal.json"
    action_lock = asyncio.Lock()
    prefix = "/api/models/personal/beautygrpo"

    def require_local(request: Request) -> None:
        if not is_local(request):
            raise HTTPException(403, "个人自用模型仅限本机桌面端使用。")
        if sys.platform != "win32":
            raise HTTPException(422, "当前 BeautyGRPO 模型包需要 Windows 和 NVIDIA CUDA。")

    def status() -> PersonalBeautyGRPOStatus:
        if sys.platform != "win32":
            return PersonalBeautyGRPOStatus(state="unsupported")
        try:
            raw_path = json.loads(config_path.read_text(encoding="utf-8"))
            path = deps.path_guard.validate_read_path(PersonalBundleRequest.model_validate(raw_path).bundle_path)
            present = windows_bundle_present(path)
        except (ValueError, OSError):
            return PersonalBeautyGRPOStatus(state="needs_bundle")
        return PersonalBeautyGRPOStatus(state="ready" if present else "needs_bundle", bundle_path=str(path))

    def verify_and_save(bundle: Path) -> None:
        LocalBeautyGRPO(bundle)
        with TemporaryDirectory(prefix="beautygrpo-config-", dir=config_path.parent) as directory:
            temporary = Path(directory) / config_path.name
            temporary.write_text(json.dumps({"bundle_path": str(bundle)}, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, config_path)

    @api.put(prefix, response_model=PersonalBeautyGRPOStatus, dependencies=[Depends(require_local)])
    async def configure(payload: PersonalBundleRequest) -> PersonalBeautyGRPOStatus:
        if action_lock.locked():
            raise HTTPException(409, "BeautyGRPO 正在验证或处理照片。")
        async with action_lock:
            try:
                bundle = deps.path_guard.validate_read_path(payload.bundle_path, must_exist=True, expect_dir=True)
                await asyncio.to_thread(verify_and_save, bundle)
            except PathSecurityError as exc:
                raise HTTPException(403, str(exc)) from exc
            except (ValueError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
        return PersonalBeautyGRPOStatus(state="ready", bundle_path=str(bundle))

    @api.post(prefix + "/compare", response_model=PersonalComparisonResult, dependencies=[Depends(require_local)])
    async def compare(payload: PersonalComparisonRequest, response: Response) -> PersonalComparisonResult:
        response.headers["Cache-Control"] = "no-store"
        if not payload.adult_confirmed:
            raise HTTPException(422, "请确认照片为非老年成年人的单人照。")
        if action_lock.locked():
            raise HTTPException(409, "BeautyGRPO 正在验证或处理照片。")

        try:
            preset = resolve_preset(
                payload.preset, payload.strength_overrides,
                adjustments=payload.adjustments, face_edits=payload.face_edits,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if preset.child_safe or any(
            face.overrides.subject_role_override in ("child", "senior") for face in preset.face_edits
        ):
            return PersonalComparisonResult(applied=False, message="当前照片启用了儿童或老人保护。")
        selected = status()
        if selected.state != "ready" or selected.bundle_path is None:
            raise HTTPException(409, "请先接入完整的 BeautyGRPO 本地模型包。")

        bundle = Path(selected.bundle_path)
        runtime = None
        guide_failed = False

        def generate_guide(crop: RGBImage) -> RGBImage | None:
            nonlocal runtime, guide_failed
            if runtime is None:
                runtime = LocalBeautyGRPO(bundle)
            with deps.local_compute.model_manager.pool.exclusive_vram_lease("beautygrpo"):
                result = runtime(crop)
            guide_failed = result is None
            return result

        async with action_lock:
            try:
                result = await deps.pipeline.render_personal_beautygrpo(payload.input_path, preset, generate_guide)
                if result.applied:
                    baseline, evaluated = await asyncio.to_thread(
                        lambda: (_encode_comparison_image(result.baseline), _encode_comparison_image(result.evaluated)),
                    )
                    return PersonalComparisonResult(applied=True, baseline=baseline, evaluated=evaluated)
            except PathSecurityError as exc:
                raise HTTPException(403, str(exc)) from exc
            except (ValueError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
        if result.face_count != 1:
            message = f"检测到 {result.face_count} 张人脸。请选择非老年成年人的单人照。"
        elif guide_failed:
            message = "BeautyGRPO 本地推理失败，请检查 CUDA 运行环境。"
        else:
            message = "当前照片未通过年龄保护校验或人脸对齐检测，已跳过。"
        return PersonalComparisonResult(applied=False, message=message)

    return status
