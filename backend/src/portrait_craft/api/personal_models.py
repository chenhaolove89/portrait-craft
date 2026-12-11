"""Local desktop access to Personal Max-Quality models, unified sd-cli recipes, and Cloud GPU offload."""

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
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from portrait_craft.ai_runtime.hardware import HardwareTier, is_turing_or_older
from portrait_craft.ai_runtime.personal_catalog import (
    LicenseTier,
    load_personal_catalog,
)
from portrait_craft.ai_runtime.sdcpp_runner import (
    SdCppHardwarePlan,
    SdCppRecipeStatus,
    SdCppRunner,
    build_hardware_plan,
    inspect_recipe_readiness,
    resolve_sdcpp_binary,
)
from portrait_craft.compute.cloud_provider import (
    CloudCapabilities,
    CloudProviderError,
)
from portrait_craft.core.color import SRGB_ICC, read_srgb
from portrait_craft.core.models import EditRecipe
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.security import PathSecurityError
from portrait_craft.retouch.beautygrpo_runtime import LocalBeautyGRPO, windows_bundle_present
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.relight_fusion import fuse_illumination_ratio_field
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


class PersonalRecipeComparisonRequest(PersonalComparisonRequest):
    prompt: str | None = Field(default=None, max_length=1000)
    size: int | None = Field(default=None, ge=256, le=2048)
    steps: int | None = Field(default=None, ge=1, le=60)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class PersonalComparisonResult(BaseModel):
    applied: bool
    message: str | None = None
    baseline: str | None = None
    evaluated: str | None = None


class SdCppConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    runtime_dir: str = Field(min_length=1, max_length=4096)
    weights_dir: str | None = Field(default=None, max_length=4096)


class SdCppEngineStatus(BaseModel):
    state: Literal["needs_runtime", "ready"]
    runtime_dir: str | None = None
    weights_dir: str | None = None
    cli_path: str | None = None
    hardware_plan: SdCppHardwarePlan
    recipes: list[SdCppRecipeStatus] = Field(default_factory=list)


class PersonalCloudConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: str = Field(default="", max_length=2048)
    token: str | None = Field(default=None, max_length=2048)


class PersonalCloudStatus(BaseModel):
    configured: bool
    base_url: str
    has_token: bool
    status: Literal["unconfigured", "ready", "unreachable"]
    capabilities: CloudCapabilities | None = None
    error: str | None = None


class PersonalCloudPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_path: str = Field(min_length=1, max_length=4096)
    model_id: str | None = Field(default=None, max_length=96)
    prompt: str | None = Field(default=None, max_length=1000)
    strength: float = Field(default=0.85, ge=0.0, le=1.0)
    steps: int | None = Field(default=None, ge=1, le=60)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class PersonalCloudPreviewResult(BaseModel):
    applied: bool
    slot: str
    model_id: str = ""
    fusion_mode: str = "none"
    elapsed_ms: float = 0.0
    message: str | None = None
    baseline: str | None = None
    evaluated: str | None = None


def _encode_comparison_image(working: WorkingImage) -> str:
    buffer = BytesIO()
    working.resized(_PREVIEW_EDGE).to_image().save(buffer, format="PNG", icc_profile=SRGB_ICC)
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _atomic_write_json(path: Path, payload: dict[str, Any], *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"{path.stem}-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if private and os.name != "nt":
            os.chmod(temporary, 0o600)
        os.replace(temporary, path)


def register_personal_model_routes(
    api: FastAPI,
    deps: AppContainer,
    *,
    is_local: Callable[[Request], bool],
) -> Callable[[], PersonalBeautyGRPOStatus]:
    models_dir = deps.local_compute.model_manager.models_dir
    config_path = models_dir / "beautygrpo-personal.json"
    sdcpp_config_path = models_dir / "sdcpp-personal.json"
    cloud_config_path = models_dir / "cloud-personal.json"
    action_lock = asyncio.Lock()
    prefix = "/api/models/personal/beautygrpo"
    catalog = load_personal_catalog()

    # Restore saved personal cloud endpoint on startup if present (when env is not explicitly set).
    if not deps.cloud_compute.is_configured and cloud_config_path.is_file():
        try:
            saved_cloud = json.loads(cloud_config_path.read_text(encoding="utf-8"))
            if isinstance(saved_cloud, dict) and saved_cloud.get("base_url"):
                deps.cloud_compute.configure(
                    str(saved_cloud["base_url"]),
                    str(saved_cloud.get("token", "")) or None,
                )
        except (OSError, ValueError):
            pass

    def require_local_desktop(request: Request) -> None:
        if not is_local(request):
            raise HTTPException(403, "个人自用模型仅限本机桌面端使用。")

    def require_local(request: Request) -> None:
        require_local_desktop(request)
        if sys.platform != "win32":
            raise HTTPException(422, "当前 BeautyGRPO 模型包需要 Windows 和 NVIDIA CUDA。")

    def status() -> PersonalBeautyGRPOStatus:
        if sys.platform != "win32":
            return PersonalBeautyGRPOStatus(state="unsupported")
        try:
            raw_path = json.loads(config_path.read_text(encoding="utf-8"))
            path = deps.path_guard.validate_read_path(
                PersonalBundleRequest.model_validate(raw_path).bundle_path
            )
            present = windows_bundle_present(path)
        except (ValueError, OSError):
            return PersonalBeautyGRPOStatus(state="needs_bundle")
        return PersonalBeautyGRPOStatus(
            state="ready" if present else "needs_bundle",
            bundle_path=str(path),
        )

    def _load_sdcpp_dirs() -> tuple[Path | None, Path | None]:
        if sdcpp_config_path.is_file():
            try:
                raw = json.loads(sdcpp_config_path.read_text(encoding="utf-8"))
                parsed = SdCppConfigRequest.model_validate(raw)
                runtime_dir = deps.path_guard.validate_read_path(parsed.runtime_dir)
                weights_dir = (
                    deps.path_guard.validate_read_path(parsed.weights_dir)
                    if parsed.weights_dir
                    else runtime_dir
                )
                return runtime_dir, weights_dir
            except (ValueError, OSError):
                pass
        # Fall back to legacy BeautyGRPO bundle directory if configured so users don't re-enter paths.
        legacy = status()
        if legacy.bundle_path:
            p = Path(legacy.bundle_path)
            return p, p
        return None, None

    def sdcpp_status() -> SdCppEngineStatus:
        snap = deps.local_compute.model_manager.snapshot
        runtime_dir, weights_dir = _load_sdcpp_dirs()
        cli_path = resolve_sdcpp_binary(runtime_dir) if runtime_dir is not None else None
        plan = build_hardware_plan(snap.gpu, snap.effective_tier)
        recipes = [
            inspect_recipe_readiness(runtime_dir, weights_dir, spec)
            for spec in catalog.sdcpp_recipes()
        ]
        return SdCppEngineStatus(
            state="ready" if cli_path is not None else "needs_runtime",
            runtime_dir=str(runtime_dir) if runtime_dir is not None else None,
            weights_dir=str(weights_dir) if weights_dir is not None else None,
            cli_path=str(cli_path) if cli_path is not None else None,
            hardware_plan=plan,
            recipes=recipes,
        )

    def verify_and_save(bundle: Path) -> None:
        LocalBeautyGRPO(bundle)
        _atomic_write_json(config_path, {"bundle_path": str(bundle)})

    # ------------------------------------------------------------------
    # Legacy BeautyGRPO endpoints (kept 100% backward compatible)
    # ------------------------------------------------------------------

    @api.put(prefix, response_model=PersonalBeautyGRPOStatus, dependencies=[Depends(require_local)])
    async def configure(payload: PersonalBundleRequest) -> PersonalBeautyGRPOStatus:
        if action_lock.locked():
            raise HTTPException(409, "BeautyGRPO 正在验证或处理照片。")
        async with action_lock:
            try:
                bundle = deps.path_guard.validate_read_path(
                    payload.bundle_path, must_exist=True, expect_dir=True
                )
                await asyncio.to_thread(verify_and_save, bundle)
            except PathSecurityError as exc:
                raise HTTPException(403, str(exc)) from exc
            except (ValueError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
        return PersonalBeautyGRPOStatus(state="ready", bundle_path=str(bundle))

    @api.post(
        prefix + "/compare",
        response_model=PersonalComparisonResult,
        dependencies=[Depends(require_local)],
    )
    async def compare(
        payload: PersonalComparisonRequest, response: Response
    ) -> PersonalComparisonResult:
        response.headers["Cache-Control"] = "no-store"
        if not payload.adult_confirmed:
            raise HTTPException(422, "请确认照片为非老年成年人的单人照。")
        if action_lock.locked():
            raise HTTPException(409, "BeautyGRPO 正在验证或处理照片。")

        try:
            preset = resolve_preset(
                payload.preset,
                payload.strength_overrides,
                adjustments=payload.adjustments,
                face_edits=payload.face_edits,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if preset.child_safe or any(
            face.overrides.subject_role_override in ("child", "senior")
            for face in preset.face_edits
        ):
            return PersonalComparisonResult(
                applied=False, message="当前照片启用了儿童或老人保护。"
            )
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
                result = await deps.pipeline.render_personal_beautygrpo(
                    payload.input_path, preset, generate_guide
                )
                if result.applied:
                    baseline, evaluated = await asyncio.to_thread(
                        lambda: (
                            _encode_comparison_image(result.baseline),
                            _encode_comparison_image(result.evaluated),
                        ),
                    )
                    return PersonalComparisonResult(
                        applied=True, baseline=baseline, evaluated=evaluated
                    )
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

    # ------------------------------------------------------------------
    # Unified Personal Max-Quality Catalog, sd-cli GGUF & Cloud Slot APIs
    # ------------------------------------------------------------------

    @api.get(
        "/api/models/personal/catalog",
        dependencies=[Depends(require_local_desktop)],
    )
    async def get_personal_catalog(
        commercial_only: Annotated[bool, Query()] = False,
        license_tier: Annotated[LicenseTier | None, Query()] = None,
        cloud_tier: Annotated[HardwareTier | None, Query()] = None,
    ) -> dict[str, Any]:
        snap = deps.local_compute.model_manager.snapshot
        caps = deps.cloud_compute.cached_capabilities
        active_cloud_tier: HardwareTier | None = cloud_tier or (
            caps.cloud_tier if caps is not None else None
        )
        models = catalog.models
        if commercial_only:
            models = [m for m in models if m.license_tier == "commercial_safe"]
        if license_tier is not None:
            models = [m for m in models if m.license_tier == license_tier]

        return {
            "version": catalog.version,
            "local_tier": snap.effective_tier,
            "local_tier_code": snap.active_profile.tier_code,
            "local_gpu": snap.gpu.model_dump(mode="json"),
            "turing_guard_active": is_turing_or_older(snap.gpu),
            "cloud_tier": active_cloud_tier,
            "license_summary": {
                "commercial_safe": len(catalog.by_license_tier("commercial_safe")),
                "conditional_community": len(catalog.by_license_tier("conditional_community")),
                "personal_non_commercial": len(catalog.by_license_tier("personal_non_commercial")),
            },
            "recommended_matrix": catalog.recommend_matrix(
                snap.effective_tier,
                cloud_tier=active_cloud_tier,
                gpu=snap.gpu,
                commercial_only=commercial_only,
            ),
            "models": [m.model_dump(mode="json") for m in models],
        }

    @api.get(
        "/api/models/personal/sdcpp",
        response_model=SdCppEngineStatus,
        dependencies=[Depends(require_local_desktop)],
    )
    async def get_sdcpp_status() -> SdCppEngineStatus:
        return sdcpp_status()

    @api.put(
        "/api/models/personal/sdcpp",
        response_model=SdCppEngineStatus,
        dependencies=[Depends(require_local_desktop)],
    )
    async def configure_sdcpp(payload: SdCppConfigRequest) -> SdCppEngineStatus:
        if action_lock.locked():
            raise HTTPException(409, "个人生成式引擎正在验证或处理照片。")
        snap = deps.local_compute.model_manager.snapshot
        async with action_lock:
            try:
                runtime_dir = deps.path_guard.validate_read_path(
                    payload.runtime_dir, must_exist=True, expect_dir=True
                )
                weights_dir = (
                    deps.path_guard.validate_read_path(
                        payload.weights_dir, must_exist=True, expect_dir=True
                    )
                    if payload.weights_dir
                    else runtime_dir
                )
                await asyncio.to_thread(
                    SdCppRunner,
                    runtime_dir,
                    weights_dir,
                    gpu=snap.gpu,
                    tier=snap.effective_tier,
                )
                _atomic_write_json(
                    sdcpp_config_path,
                    {
                        "runtime_dir": str(runtime_dir),
                        "weights_dir": str(weights_dir),
                    },
                )
            except PathSecurityError as exc:
                raise HTTPException(403, str(exc)) from exc
            except (ValueError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
        return sdcpp_status()

    @api.post(
        "/api/models/personal/sdcpp/{recipe_id}/compare",
        response_model=PersonalComparisonResult,
        dependencies=[Depends(require_local_desktop)],
    )
    async def compare_sdcpp_recipe(
        recipe_id: str,
        payload: PersonalRecipeComparisonRequest,
        response: Response,
    ) -> PersonalComparisonResult:
        response.headers["Cache-Control"] = "no-store"
        spec = catalog.get_by_recipe_id(recipe_id) or catalog.get(recipe_id)
        if spec is None or spec.sdcpp_recipe is None:
            raise HTTPException(404, f"未找到 sd-cli 配方：{recipe_id}")
        if not payload.adult_confirmed:
            raise HTTPException(422, "请确认照片为非老年成年人的单人照。")
        if action_lock.locked():
            raise HTTPException(409, "个人生成式引擎正在验证或处理照片。")

        try:
            preset = resolve_preset(
                payload.preset,
                payload.strength_overrides,
                adjustments=payload.adjustments,
                face_edits=payload.face_edits,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if preset.child_safe or any(
            face.overrides.subject_role_override in ("child", "senior")
            for face in preset.face_edits
        ):
            return PersonalComparisonResult(
                applied=False, message="当前照片启用了儿童或老人保护。"
            )

        runtime_dir, weights_dir = _load_sdcpp_dirs()
        readiness = inspect_recipe_readiness(runtime_dir, weights_dir, spec)
        if not readiness.ready or runtime_dir is None or weights_dir is None:
            missing_hint = (
                f"（缺少权重：{', '.join(readiness.missing_weights)}）"
                if readiness.missing_weights
                else "（未配置 sd-cli 运行库）"
            )
            raise HTTPException(409, f"配方 {recipe_id} 尚未就绪{missing_hint}。")

        snap = deps.local_compute.model_manager.snapshot
        guide_failed = False

        def generate_guide(crop: RGBImage) -> RGBImage | None:
            nonlocal guide_failed
            runner = SdCppRunner(
                runtime_dir,
                weights_dir,
                gpu=snap.gpu,
                tier=snap.effective_tier,
            )
            guide_fn = runner.make_guide_callable(
                spec,
                pool=deps.local_compute.model_manager.pool,
                prompt=payload.prompt,
                size=payload.size,
                steps=payload.steps,
                seed=payload.seed,
            )
            out = guide_fn(crop)
            guide_failed = out is None
            return out

        async with action_lock:
            try:
                if spec.fusion_mode in ("identity_gated_restore", "illumination_ratio"):
                    photo_path = deps.path_guard.validate_read_path(payload.input_path, must_exist=True)
                    src_img = await asyncio.to_thread(read_srgb, photo_path)
                    src_arr = np.asarray(src_img.convert("RGB"), dtype=np.uint8)
                    gen_arr = await asyncio.to_thread(generate_guide, src_arr)
                    if gen_arr is None:
                        return PersonalComparisonResult(
                            applied=False,
                            message=f"sd-cli 配方 {recipe_id} 本地推理失败，请检查显存与权重文件。",
                        )
                    if spec.fusion_mode == "illumination_ratio":
                        fused_arr = await asyncio.to_thread(
                            fuse_illumination_ratio_field, src_arr, gen_arr
                        )
                    else:
                        fused_arr = gen_arr
                    baseline, evaluated = await asyncio.to_thread(
                        lambda: (
                            _encode_comparison_image(WorkingImage.from_image(src_img)),
                            _encode_comparison_image(
                                WorkingImage.from_image(Image.fromarray(fused_arr, mode="RGB"))
                            ),
                        )
                    )
                    return PersonalComparisonResult(
                        applied=True, baseline=baseline, evaluated=evaluated
                    )

                result = await deps.pipeline.render_personal_beautygrpo(
                    payload.input_path, preset, generate_guide
                )
                if result.applied:
                    baseline, evaluated = await asyncio.to_thread(
                        lambda: (
                            _encode_comparison_image(result.baseline),
                            _encode_comparison_image(result.evaluated),
                        ),
                    )
                    return PersonalComparisonResult(
                        applied=True, baseline=baseline, evaluated=evaluated
                    )
            except PathSecurityError as exc:
                raise HTTPException(403, str(exc)) from exc
            except (ValueError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
        if result.face_count != 1:
            message = f"检测到 {result.face_count} 张人脸。请选择非老年成年人的单人照。"
        elif guide_failed:
            message = f"sd-cli 配方 {recipe_id} 本地推理失败，请检查显存与权重文件。"
        else:
            message = "当前照片未通过年龄保护校验或人脸对齐检测，已跳过。"
        return PersonalComparisonResult(applied=False, message=message)

    @api.get(
        "/api/models/personal/cloud",
        response_model=PersonalCloudStatus,
        dependencies=[Depends(require_local_desktop)],
    )
    async def get_personal_cloud_status(
        probe: Annotated[bool, Query()] = True,
    ) -> PersonalCloudStatus:
        cloud = deps.cloud_compute
        if not cloud.is_configured:
            return PersonalCloudStatus(
                configured=False,
                base_url="",
                has_token=False,
                status="unconfigured",
            )
        if not probe:
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="ready" if cloud.cached_capabilities is not None else "unconfigured",
                capabilities=cloud.cached_capabilities,
            )
        try:
            caps = await cloud.fetch_capabilities(force=True)
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="ready",
                capabilities=caps,
            )
        except CloudProviderError as exc:
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="unreachable",
                error=str(exc),
            )

    @api.put(
        "/api/models/personal/cloud",
        response_model=PersonalCloudStatus,
        dependencies=[Depends(require_local_desktop)],
    )
    async def configure_personal_cloud(
        payload: PersonalCloudConfigRequest,
    ) -> PersonalCloudStatus:
        cloud = deps.cloud_compute
        try:
            cloud.configure(payload.base_url, payload.token)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if deps.local_compute.vision_suite.cloud_bridge is not None:
            deps.local_compute.vision_suite.cloud_bridge.reset_cooldown()

        if not cloud.is_configured:
            if cloud_config_path.is_file():
                cloud_config_path.unlink(missing_ok=True)
            return PersonalCloudStatus(
                configured=False,
                base_url="",
                has_token=False,
                status="unconfigured",
            )

        _atomic_write_json(
            cloud_config_path,
            {"base_url": cloud.base_url, "token": cloud._token},
            private=True,
        )
        try:
            caps = await cloud.fetch_capabilities(force=True)
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="ready",
                capabilities=caps,
            )
        except CloudProviderError as exc:
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="unreachable",
                error=str(exc),
            )

    @api.post(
        "/api/models/personal/cloud/slots/{slot}/preview",
        response_model=PersonalCloudPreviewResult,
        dependencies=[Depends(require_local_desktop)],
    )
    async def preview_cloud_slot(
        slot: str,
        payload: PersonalCloudPreviewRequest,
        response: Response,
    ) -> PersonalCloudPreviewResult:
        """Invoke a connected Cloud GPU slot directly and apply local lossless fusion for A/B preview."""
        response.headers["Cache-Control"] = "no-store"
        cloud = deps.cloud_compute
        if not cloud.is_configured:
            raise HTTPException(409, "请先配置并连接云端 GPU Worker 地址（如 Google AI Ultra Colab）。")

        try:
            photo_path = deps.path_guard.validate_read_path(payload.input_path, must_exist=True)
            src_img = await asyncio.to_thread(read_srgb, photo_path)
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

        params: dict[str, Any] = {"seed": payload.seed}
        if payload.prompt:
            params["prompt"] = payload.prompt
        if payload.steps is not None:
            params["steps"] = payload.steps

        try:
            slot_res = await cloud.invoke_slot(
                slot,
                src_img,
                model_id=payload.model_id,
                params=params,
            )
        except CloudProviderError as exc:
            raise HTTPException(502, f"云端槽位 {slot} 推理失败：{exc}") from exc

        if slot_res.image is None:
            return PersonalCloudPreviewResult(
                applied=False,
                slot=slot,
                model_id=slot_res.model_id,
                elapsed_ms=slot_res.elapsed_ms,
                message="云端未返回图像结果。",
            )

        src_arr = np.asarray(src_img.convert("RGB"), dtype=np.uint8)
        fusion_mode = "none"
        if slot == "generative_relight":
            fusion_mode = "illumination_ratio"
            guide_arr = np.asarray(slot_res.image.convert("RGB"), dtype=np.uint8)
            fused_arr = await asyncio.to_thread(
                fuse_illumination_ratio_field,
                src_arr,
                guide_arr,
                strength=payload.strength,
            )
            eval_img = Image.fromarray(fused_arr, mode="RGB")
        elif slot in ("matte", "depth"):
            fusion_mode = "alpha_matte" if slot == "matte" else "depth_map"
            arr = np.asarray(slot_res.image)
            if arr.ndim == 3:
                arr = arr[..., 0]
            denom = 65535.0 if arr.dtype == np.uint16 or float(arr.max()) > 255.0 else 255.0
            gray_u8 = np.clip(np.round((arr.astype(np.float32) / denom) * 255.0), 0, 255).astype(np.uint8)
            eval_img = Image.fromarray(np.repeat(gray_u8[..., None], 3, axis=2), mode="RGB")
        else:
            eval_img = slot_res.image.convert("RGB")

        baseline_b64, evaluated_b64 = await asyncio.to_thread(
            lambda: (
                _encode_comparison_image(WorkingImage.from_image(src_img)),
                _encode_comparison_image(WorkingImage.from_image(eval_img)),
            )
        )
        return PersonalCloudPreviewResult(
            applied=True,
            slot=slot,
            model_id=slot_res.model_id,
            fusion_mode=fusion_mode,
            elapsed_ms=slot_res.elapsed_ms,
            baseline=baseline_b64,
            evaluated=evaluated_b64,
        )

    return status
