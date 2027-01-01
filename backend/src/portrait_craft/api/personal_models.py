"""Local removal layers, model diagnostics, and analysis previews for the personal editor."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import sys
import time
import uuid
from base64 import b64decode, b64encode
from collections import OrderedDict
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.adapters.photocraft import AdapterExecutionError, PsdLayerArtifact
from portrait_craft.ai_runtime.hardware import HardwareTier, is_turing_or_older
from portrait_craft.ai_runtime.personal_catalog import (
    LicenseTier,
    load_personal_catalog,
)
from portrait_craft.ai_runtime.personal_doctor import (
    PersonalDoctorReport,
    run_personal_doctor,
)
from portrait_craft.ai_runtime.sdcpp_runner import (
    SdCppHardwarePlan,
    SdCppRecipeStatus,
    SdCppRunner,
    build_hardware_plan,
    inspect_recipe_readiness,
    resolve_sdcpp_binary,
)
from portrait_craft.api.messages import cloud_error, message_fields
from portrait_craft.compute.cloud_provider import (
    CloudCapabilities,
    CloudProviderError,
)
from portrait_craft.core.cleanup import (
    Removal,
    Target,
    body_outlines,
    match_face_indices,
    remove_local,
    selection_outline,
    selection_view,
)
from portrait_craft.core.color import SRGB_ICC, read_srgb
from portrait_craft.core.delivery import file_fingerprint
from portrait_craft.core.edit_settings import BrushStroke, Unit
from portrait_craft.core.inspect import SUPPORTED_RAW_EXTENSIONS
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.security import PathSecurityError
from portrait_craft.retouch.beautygrpo_runtime import LocalBeautyGRPO, windows_bundle_present
from portrait_craft.retouch.face import RGBImage
from portrait_craft.runtime import AppContainer

_PREVIEW_EDGE = 1920
_SAFE_SUFFIX_RE = re.compile(r"[^a-zA-Z0-9._-]+")


class PersonalBeautyGRPOStatus(BaseModel):
    state: Literal["needs_bundle", "ready", "unsupported"]
    bundle_path: str | None = None


class PersonalBundleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bundle_path: str = Field(min_length=1, max_length=4096)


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
    code: str | None = None
    params: dict[str, str] = Field(default_factory=dict)
    message: str | None = None


class PersonalCloudUnloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str | None = Field(default=None, max_length=96)


class PersonalCloudUnloadResult(BaseModel):
    ok: bool
    unloaded: list[str] = Field(default_factory=list)
    vram_free_mb: int = 0
    vram_total_mb: int = 0
    message: str | None = None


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


class CleanupSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_path: str = Field(min_length=1, max_length=4096)
    cleanup_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class CleanupInput(CleanupSource):
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CleanupSelection(CleanupInput):
    point: tuple[Unit, Unit] | None = None


Ring = Annotated[list[tuple[Unit, Unit]], Field(min_length=3, max_length=1024)]


class CleanupRun(CleanupInput):
    target: Target
    strokes: list[BrushStroke] = Field(default_factory=list, max_length=64)
    outline: list[Ring] = Field(default_factory=list, max_length=16)
    expand: float = Field(default=0, ge=0, le=0.03, allow_inf_nan=False)


class CleanupApply(CleanupSource):
    result_id: str = Field(min_length=8, max_length=64)


class CleanupFaceMatch(CleanupSource):
    next_cleanup_id: str | None = Field(pattern=r"^[0-9a-f]{64}$")
    face_indices: list[int] = Field(min_length=1, max_length=32)


class PersonalDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_path: str = Field(min_length=1, max_length=4096)
    result_id: str = Field(min_length=8, max_length=64)


class PersonalSaveLayerRequest(PersonalDownloadRequest):
    output_dir: str | None = Field(default=None, max_length=4096)
    suffix: str = Field(default="ai-layer", min_length=1, max_length=64)


class PersonalSaveLayerResult(BaseModel):
    saved: bool
    path: str
    width: int
    height: int
    has_alpha: bool
    size_bytes: int


class PersonalExportPsdRequest(PersonalDownloadRequest):
    output_dir: str | None = Field(default=None, max_length=4096)
    layer_name: str = Field(default="AI Generative Layer", min_length=1, max_length=120)
    blend_mode: str = Field(default="Normal", min_length=1, max_length=32)
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    suffix: str = Field(default="ai-generative", min_length=1, max_length=64)


class PersonalExportPsdResult(BaseModel):
    exported: bool
    format: Literal["psd", "png_fallback"]
    path: str
    layer_png_path: str | None = None
    placed_layers: int = 1
    size_bytes: int = 0
    message: str | None = None
    code: str | None = None
    params: dict[str, str] = Field(default_factory=dict)


class PersonalDoctorResponse(PersonalDoctorReport):
    """Keep additional API feedback separate from the doctor's CLI JSON."""

    code: str | None = Field(default=None, exclude_if=lambda value: value is None)
    params: dict[str, str] | None = Field(default=None, exclude_if=lambda value: value is None)
    message: str | None = Field(default=None, exclude_if=lambda value: value is None)


def _encode_comparison_image(working: WorkingImage) -> str:
    buffer = BytesIO()
    working.resized(_PREVIEW_EDGE).to_image().save(buffer, format="PNG", icc_profile=SRGB_ICC)
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _encode_pil_png(img: Image.Image, *, max_edge: int = _PREVIEW_EDGE) -> str:
    target = img
    if max(target.size) > max_edge:
        target = target.copy()
        target.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    target.save(buffer, format="PNG", icc_profile=SRGB_ICC)
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _decode_data_url_mask(data_url: str) -> Image.Image:
    """Decode a grayscale or transparent RGBA PNG/WebP mask into `L` mode (white=edit, black=keep)."""
    if not data_url.startswith("data:image/"):
        raise ValueError("局部掩码必须是 data:image/png;base64,... 格式。")
    comma = data_url.find(",")
    if comma < 0:
        raise ValueError("无效的 Base64 掩码数据。")
    raw = b64decode(data_url[comma + 1 :], validate=True)
    with Image.open(BytesIO(raw)) as img:
        img.load()
        if "A" in img.getbands():
            rgba = img.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.uint8)
            alpha = arr[..., 3]
            if int(alpha.min()) < 250:
                opaque = alpha > 16
                luma = (
                    0.299 * arr[..., 0].astype(np.float32)
                    + 0.587 * arr[..., 1].astype(np.float32)
                    + 0.114 * arr[..., 2].astype(np.float32)
                )
                if np.any(opaque) and float(luma[opaque].max()) > 8.0:
                    # White/colored brush strokes on transparent canvas: premultiply onto black
                    masked = np.clip(np.rint(luma * (alpha.astype(np.float32) / 255.0)), 0, 255).astype(np.uint8)
                    return Image.fromarray(masked, mode="L")
                # Dark/black strokes painted on transparent canvas: alpha itself defines the mask
                return Image.fromarray(alpha.copy(), mode="L")
        return img.convert("L")


def _colorize_human_parsing_overlay(src_arr: RGBImage, label_img: Image.Image) -> Image.Image:
    """Render a readable color-coded semantic overlay for integer human-parsing label maps (0..28)."""
    import cv2

    h, w = src_arr.shape[:2]
    labels = np.asarray(label_img)
    if labels.ndim == 3:
        labels = labels[..., 0]
    if labels.shape[:2] != (h, w):
        labels = cv2.resize(labels.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        labels = labels.astype(np.uint8)

    palette = np.zeros((256, 3), dtype=np.uint8)
    # High-contrast semantic palette for Sapiens-28 / SCHP-18 body, face, hair, and clothing classes
    for cid in range(1, 256):
        palette[cid] = (
            (cid * 67 + 45) % 210 + 40,
            (cid * 113 + 75) % 210 + 40,
            (cid * 157 + 95) % 210 + 40,
        )
    color_map = palette[labels]
    fg = labels > 0
    out = src_arr.copy()
    if np.any(fg):
        blended = src_arr[fg].astype(np.float32) * 0.45 + color_map[fg].astype(np.float32) * 0.55
        out[fg] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _allocate_unique_path(
    target_dir: Path,
    base_stem: str,
    ext: str,
    validate_write: Callable[[Path], Path],
) -> Path:
    """Allocate a non-overwriting file path validated by `path_guard`."""
    first = validate_write(target_dir / f"{base_stem}{ext}")
    if not first.exists():
        return first
    for idx in range(2, 10_000):
        candidate = validate_write(target_dir / f"{base_stem}-{idx}{ext}")
        if not candidate.exists():
            return candidate
    stamp = int(time.time() * 1000)
    return validate_write(target_dir / f"{base_stem}-{stamp}{ext}")


def _atomic_write_png(path: Path, img: Image.Image) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"{path.stem}-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        img.save(temporary, format="PNG", icc_profile=SRGB_ICC)
        size_bytes = temporary.stat().st_size
        os.replace(temporary, path)
    return size_bytes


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

    _MAX_FULLRES_CACHE = 2
    fullres_result_cache: OrderedDict[str, tuple[Path, tuple[int, str], str | None, Removal]] = OrderedDict()

    async def _candidate(source: Path, result_id: str) -> tuple[str, str | None, Removal]:
        cached = fullres_result_cache.get(result_id)
        if cached is None:
            raise ValueError("原尺寸结果已过期，请重新消除。")
        cached_src, fingerprint, parent, removal = cached
        if cached_src != source.resolve():
            raise ValueError("消除结果与当前照片不匹配。")
        fullres_result_cache.move_to_end(result_id)
        if await file_fingerprint(source) != fingerprint:
            raise ValueError("原片已变更，请重新打开照片。")
        return fingerprint[1], parent, removal

    async def _resolve_layer_image(source_path: Path, result_id: str) -> Image.Image:
        _, _, removal = await _candidate(source_path, result_id)
        return Image.fromarray(removal.pixels)

    async def _load_srgb_image(path: Path) -> Image.Image:
        """Load either a camera RAW file (via pipeline RAW decoder) or standard sRGB raster image."""
        if path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
            try:
                working = await deps.pipeline._load_source_working_srgb(path)
                return await asyncio.to_thread(working.to_image)
            except AdapterExecutionError as exc:
                raise ValueError(f"解码 RAW 照片失败：{exc}") from exc
        return await asyncio.to_thread(read_srgb, path)

    # One-time migration: fold legacy cloud-personal.json into the unified cloud_compute_config.json
    # persisted by CloudComputeProvider, then remove the legacy file so there is only one config source.
    if cloud_config_path.is_file():
        if not deps.cloud_compute.is_configured:
            try:
                saved_cloud = json.loads(cloud_config_path.read_text(encoding="utf-8"))
                if isinstance(saved_cloud, dict) and saved_cloud.get("base_url"):
                    deps.cloud_compute.configure(
                        str(saved_cloud["base_url"]),
                        str(saved_cloud.get("token", "")) or None,
                        provider_kind="custom",
                    )
            except (OSError, ValueError):
                pass
        cloud_config_path.unlink(missing_ok=True)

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

    @api.post(prefix + "/compare", dependencies=[Depends(require_local_desktop)])
    @api.post("/api/models/personal/sdcpp/{recipe_id}/compare", dependencies=[Depends(require_local_desktop)])
    async def retired_generation() -> None:
        raise HTTPException(422, "个人版仅支持局部消除，不支持生成式人脸或整图重绘。")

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

    @api.get(
        "/api/models/personal/cloud",
        response_model=PersonalCloudStatus,
        dependencies=[Depends(require_local_desktop)],
    )
    async def get_personal_cloud_status(
        request: Request,
        response: Response,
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
            caps = await cloud.fetch_slot_capabilities(force=True)
            if caps.vram_total_mb > 0:
                deps.local_compute.model_manager.refresh_hardware(
                    cloud_vram_total_mb=caps.vram_total_mb
                )
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="ready",
                capabilities=caps,
            )
        except CloudProviderError:
            cloud.clear_cached_capabilities()
            deps.local_compute.model_manager.refresh_hardware(cloud_vram_total_mb=0)
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="unreachable",
                **cloud_error(request, response),
            )

    @api.put(
        "/api/models/personal/cloud",
        response_model=PersonalCloudStatus,
        dependencies=[Depends(require_local_desktop)],
    )
    async def configure_personal_cloud(
        request: Request,
        response: Response,
        payload: PersonalCloudConfigRequest,
    ) -> PersonalCloudStatus:
        cloud = deps.cloud_compute
        cleaned_url = payload.base_url.strip()
        try:
            cloud.configure(
                cleaned_url,
                payload.token,
                enabled=bool(cleaned_url),
                clear_token=not bool(cleaned_url),
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if deps.local_compute.vision_suite.cloud_bridge is not None:
            deps.local_compute.vision_suite.cloud_bridge.reset_cooldown()
        deps.pipeline.clear_preview_cache()
        if cloud_config_path.is_file():
            cloud_config_path.unlink(missing_ok=True)

        if not cloud.is_configured:
            deps.local_compute.model_manager.refresh_hardware(cloud_vram_total_mb=0)
            return PersonalCloudStatus(
                configured=False,
                base_url="",
                has_token=False,
                status="unconfigured",
            )

        try:
            caps = await cloud.fetch_slot_capabilities(force=True)
            if caps.vram_total_mb > 0:
                deps.local_compute.model_manager.refresh_hardware(
                    cloud_vram_total_mb=caps.vram_total_mb
                )
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="ready",
                capabilities=caps,
            )
        except CloudProviderError:
            cloud.clear_cached_capabilities()
            deps.local_compute.model_manager.refresh_hardware(cloud_vram_total_mb=0)
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="unreachable",
                **cloud_error(request, response),
            )

    @api.post(
        "/api/models/personal/cloud/unload",
        response_model=PersonalCloudUnloadResult,
        dependencies=[Depends(require_local_desktop)],
    )
    async def unload_personal_cloud_models(
        payload: PersonalCloudUnloadRequest | None = None,
    ) -> PersonalCloudUnloadResult:
        """Evict loaded models from remote Cloud GPU VRAM via `POST /v1/unload`."""
        cloud = deps.cloud_compute
        if not cloud.is_configured:
            raise HTTPException(409, "尚未配置云端 GPU Worker，无需释放显存。")
        target_model = payload.model_id if payload is not None else None
        try:
            raw = await cloud.unload_models(model_id=target_model)
        except CloudProviderError as exc:
            raise HTTPException(502, f"云端显存释放失败：{exc}") from exc
        unloaded_raw = raw.get("unloaded", [])
        unloaded = [str(item) for item in unloaded_raw] if isinstance(unloaded_raw, list) else []
        vram_free_mb = int(raw.get("vram_free_mb", 0) or 0)
        vram_total_mb = int(raw.get("vram_total_mb", 0) or 0)
        return PersonalCloudUnloadResult(
            ok=bool(raw.get("ok", True)),
            unloaded=unloaded,
            vram_free_mb=vram_free_mb,
            vram_total_mb=vram_total_mb,
            message=(
                f"已释放 {len(unloaded)} 个云端驻留模型，当前剩余显存 {vram_free_mb / 1024:.1f} GB。"
                if vram_free_mb > 0
                else f"已执行云端显存释放（卸载 {len(unloaded)} 个模型）。"
            ),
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
        if slot not in {"matte", "human_parsing", "depth", "relight"} or payload.prompt:
            raise HTTPException(422, "个人版仅开放分析图预览，局部消除请使用本机 AI 消除工具。")
        response.headers["Cache-Control"] = "no-store"
        cloud = deps.cloud_compute
        if not cloud.is_configured:
            raise HTTPException(409, "请先配置并连接云端 GPU Worker 地址（如 Google AI Ultra Colab）。")

        try:
            photo_path = deps.path_guard.validate_read_path(payload.input_path, must_exist=True)
            src_img = await _load_srgb_image(photo_path)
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
        if slot == "human_parsing":
            fusion_mode = "semantic_mask"
            eval_img = await asyncio.to_thread(_colorize_human_parsing_overlay, src_arr, slot_res.image)
        elif slot == "relight":
            fusion_mode = "normal_map"
            eval_img = slot_res.image.convert("RGB")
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

    async def cleanup_source(payload: CleanupSource) -> tuple[Path, tuple[int, str], RGBImage, np.ndarray]:
        source = deps.path_guard.validate_readable_path(payload.input_path, must_exist=True, expect_dir=False)
        fingerprint = await file_fingerprint(source)
        base = await deps.pipeline._load_source_working_srgb(source)
        if payload.cleanup_id:
            base, mask = await asyncio.to_thread(
                deps.pipeline.cleanup_store.apply, base, payload.cleanup_id, fingerprint[1],
            )
        else:
            mask = np.zeros(base.rgb.shape[:2], np.uint8)
        pixels = await asyncio.to_thread(lambda: np.asarray(base.to_image()))
        return source, fingerprint, pixels, mask

    @api.post("/api/models/personal/generative/base", dependencies=[Depends(require_local_desktop)])
    async def cleanup_base(payload: CleanupSource, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            _, fingerprint, pixels, _ = await cleanup_source(payload)
            candidates = deps.local_compute.model_manager.resolve_slot_candidates("inpaint", runtime="onnx")
            return {
                "source_sha256": fingerprint[1],
                "baseline": await asyncio.to_thread(_encode_pil_png, Image.fromarray(pixels)),
                "model_id": candidates[0][0].id if candidates else None,
            }
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError, AdapterExecutionError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/api/models/personal/generative/select", dependencies=[Depends(require_local_desktop)])
    async def select_cleanup_region(payload: CleanupSelection, response: Response) -> dict[str, Any]:
        """Return editable paths, never generated pixels. A missing point requests per-person masks."""
        response.headers["Cache-Control"] = "no-store"
        if action_lock.locked():
            raise HTTPException(409, "本机正在处理照片，请稍后再试。")
        try:
            async with action_lock:
                source, fingerprint, pixels, _ = await cleanup_source(payload)
                if fingerprint[1] != payload.source_sha256:
                    raise ValueError("原片已变更，请重新打开照片。")
                view = await asyncio.to_thread(selection_view, pixels)
                if payload.point is None:
                    if not deps.local_compute.body_pose_available:
                        raise ValueError("缺少人体识别模型，可改用点选或圈选。")
                    bodies = await asyncio.to_thread(deps.local_compute.engine.analyze_bodies, view)
                    outlines = await asyncio.to_thread(body_outlines, bodies)
                    model = deps.local_compute.engine.body_analyzer.name
                else:
                    h, w = view.shape[:2]
                    x, y = payload.point
                    point = (round(x * (w - 1)), round(y * (h - 1)))
                    selected = await asyncio.to_thread(
                        deps.local_compute.vision_suite.predict_interactive_mask, view, points=[point], labels=[1],
                    )
                    if selected is None:
                        raise ValueError("点选模型不可用，请检查 SAM 2.1 或改用圈选。")
                    outline = await asyncio.to_thread(selection_outline, selected.binary_mask, point)
                    outlines = [outline] if outline else []
                    model = selected.model_id
                if await file_fingerprint(source) != fingerprint:
                    raise ValueError("识别期间原片已变更，请重新打开照片。")
                return {"model_id": model, "outlines": outlines}
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError, RuntimeError, AdapterExecutionError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/api/models/personal/generative/run", dependencies=[Depends(require_local_desktop)])
    async def run_personal_generative(payload: CleanupRun, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        if action_lock.locked():
            raise HTTPException(409, "本机正在处理照片，请稍后再试。")
        try:
            async with action_lock:
                source, fingerprint, pixels, mask = await cleanup_source(payload)
                if fingerprint[1] != payload.source_sha256:
                    raise ValueError("原片已变更，请重新打开照片。")
                removal = await asyncio.to_thread(
                    remove_local, pixels, mask, payload.strokes, payload.target,
                    deps.local_compute.engine.face_analyzer.analyze,
                    lambda crop, region: deps.local_compute.vision_suite.inpaint_roi(
                        crop, region, engine_mode="ai", local_only=True,
                    ),
                    outline=payload.outline, expand=payload.expand,
                )
                if await file_fingerprint(source) != fingerprint:
                    raise ValueError("消除期间原片已变更，请重新打开照片。")
                result_id = uuid.uuid4().hex
                fullres_result_cache[result_id] = (source.resolve(), fingerprint, payload.cleanup_id, removal)
                while len(fullres_result_cache) > _MAX_FULLRES_CACHE:
                    fullres_result_cache.popitem(last=False)
                return {
                    "result_id": result_id,
                    "model_id": removal.model,
                    "fraction": removal.fraction,
                    "evaluated": await asyncio.to_thread(_encode_pil_png, Image.fromarray(removal.pixels)),
                }
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError, RuntimeError, AdapterExecutionError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/api/models/personal/generative/remap-faces", dependencies=[Depends(require_local_desktop)])
    async def remap_cleanup_faces(payload: CleanupFaceMatch) -> list[int]:
        try:
            source = deps.path_guard.validate_readable_path(payload.input_path, must_exist=True, expect_dir=False)
            # Face indices in the inspector come from the fitted preview, not the crop or native analysis.
            before = await deps.pipeline._get_or_build_preview_entry(source, payload.cleanup_id)
            after = await deps.pipeline._get_or_build_preview_entry(source, payload.next_cleanup_id)
            return match_face_indices(before.analyzed_faces, after.analyzed_faces, payload.face_indices)
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError, RuntimeError, AdapterExecutionError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/api/models/personal/generative/apply", dependencies=[Depends(require_local_desktop)])
    async def apply_cleanup(payload: CleanupApply) -> dict[str, str]:
        try:
            source = deps.path_guard.validate_readable_path(payload.input_path, must_exist=True, expect_dir=False)
            digest, parent, removal = await _candidate(source, payload.result_id)
            if parent != payload.cleanup_id:
                raise ValueError("底图已变更，请重新消除。")
            key = await asyncio.to_thread(deps.pipeline.cleanup_store.persist, digest, removal)
            return {"cleanup_id": key}
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post(
        "/api/models/personal/generative/download-png",
        response_class=Response,
        dependencies=[Depends(require_local_desktop)],
    )
    async def download_personal_png(payload: PersonalDownloadRequest) -> Response:
        try:
            source = deps.path_guard.validate_read_path(payload.source_path, must_exist=True)
            img = await _resolve_layer_image(source, payload.result_id)

            def encode() -> bytes:
                buffer = BytesIO()
                img.save(buffer, format="PNG", icc_profile=SRGB_ICC)
                return buffer.getvalue()

            return Response(
                content=await asyncio.to_thread(encode),
                media_type="image/png",
                headers={"Cache-Control": "no-store", "Content-Disposition": "attachment"},
            )
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post(
        "/api/models/personal/generative/save-layer",
        response_model=PersonalSaveLayerResult,
        dependencies=[Depends(require_local_desktop)],
    )
    async def save_personal_generative_layer(
        payload: PersonalSaveLayerRequest,
    ) -> PersonalSaveLayerResult:
        """Atomically persist a generated full-res RGBA/RGB PNG layer with unique non-overwriting filename."""
        try:
            source = deps.path_guard.validate_read_path(payload.source_path, must_exist=True)
            if payload.output_dir:
                target_dir = deps.path_guard.validate_write_path(payload.output_dir)
                if not target_dir.is_dir():
                    raise ValueError(f"Output directory does not exist: {target_dir}")
            else:
                target_dir = source.parent
            safe_suffix = _SAFE_SUFFIX_RE.sub("-", payload.suffix).strip("-") or "ai-layer"
            out_path = _allocate_unique_path(
                target_dir,
                f"{source.stem}-{safe_suffix}",
                ".png",
                deps.path_guard.validate_write_path,
            )
            img = await _resolve_layer_image(source, payload.result_id)
            size_bytes = await asyncio.to_thread(_atomic_write_png, out_path, img)
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

        return PersonalSaveLayerResult(
            saved=True,
            path=str(out_path),
            width=img.width,
            height=img.height,
            has_alpha="A" in img.getbands(),
            size_bytes=size_bytes,
        )

    @api.post(
        "/api/models/personal/generative/export-psd",
        response_model=PersonalExportPsdResult,
        dependencies=[Depends(require_local_desktop)],
    )
    async def export_personal_generative_psd(
        request: Request,
        response: Response,
        payload: PersonalExportPsdRequest,
    ) -> PersonalExportPsdResult:
        """Assemble a non-destructive layered PSD (full-res base photo + AI layer), falling back gracefully to PNG."""
        try:
            source = deps.path_guard.validate_read_path(payload.source_path, must_exist=True)
            if payload.output_dir:
                target_dir = deps.path_guard.validate_write_path(payload.output_dir)
                if not target_dir.is_dir():
                    raise ValueError(f"Output directory does not exist: {target_dir}")
            else:
                target_dir = source.parent
            safe_suffix = _SAFE_SUFFIX_RE.sub("-", payload.suffix).strip("-") or "ai-generative"
            layer_img = await _resolve_layer_image(source, payload.result_id)
            base_img = await _load_srgb_image(source)
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

        if layer_img.size != base_img.size:
            raise HTTPException(422, "图层与原片尺寸不一致，请重新预览消除后再导出 PSD。")

        cli_path = deps.photocraft.discover_cli()
        fallback_code = "export.psd_missing" if cli_path is None else "export.psd_fallback"
        if cli_path is not None:
            try:
                psd_path = _allocate_unique_path(
                    target_dir,
                    f"{source.stem}-{safe_suffix}",
                    ".psd",
                    deps.path_guard.validate_write_path,
                )
                with TemporaryDirectory(prefix="pc-psd-", dir=target_dir) as tmp_str:
                    tmp_dir = Path(tmp_str)
                    base_tmp = tmp_dir / "base.png"
                    layer_tmp = tmp_dir / "layer.png"
                    await asyncio.to_thread(_atomic_write_png, base_tmp, base_img)
                    await asyncio.to_thread(_atomic_write_png, layer_tmp, layer_img)
                    await deps.photocraft.assemble_layered_psd(
                        base_image_path=base_tmp,
                        retouched_image_path=layer_tmp,
                        output_psd_path=psd_path,
                        layer_plans=[],
                        extra_layers=[
                            PsdLayerArtifact(
                                path=layer_tmp,
                                name=payload.layer_name.strip() or "AI Generative Layer",
                                blend_mode=payload.blend_mode,
                                opacity=payload.opacity,
                                visible=True,
                            )
                        ],
                    )
                if psd_path.is_file():
                    return PersonalExportPsdResult(
                        exported=True,
                        format="psd",
                        path=str(psd_path),
                        placed_layers=2,
                        size_bytes=psd_path.stat().st_size,
                        **message_fields(request, "export.psd_saved", response),
                    )
            except (AdapterExecutionError, OSError) as exc:
                # The CLI wraps filesystem errors in its own diagnostic. Classify
                # the cause without copying filenames or subprocess output.
                if (isinstance(exc, OSError) and exc.errno == errno.ENOSPC) or re.search(
                    r"\b(?:disk full|no space left on device|not enough space on the disk)\b", str(exc), re.I,
                ):
                    fallback_code = "export.psd_disk_full"

        try:
            fallback_png = _allocate_unique_path(
                target_dir,
                f"{source.stem}-{safe_suffix}-layer",
                ".png",
                deps.path_guard.validate_write_path,
            )
            size_bytes = await asyncio.to_thread(_atomic_write_png, fallback_png, layer_img)
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(422, f"导出图层失败：{exc}") from exc

        return PersonalExportPsdResult(
            exported=True,
            format="png_fallback",
            path=str(fallback_png),
            layer_png_path=str(fallback_png),
            placed_layers=1,
            size_bytes=size_bytes,
            **message_fields(request, fallback_code, response),
        )

    @api.get(
        "/api/models/personal/doctor",
        response_model=PersonalDoctorResponse,
        dependencies=[Depends(require_local_desktop)],
    )
    async def get_personal_doctor(
        request: Request,
        response: Response,
        verify_sha256: Annotated[bool, Query()] = False,
        probe_cloud: Annotated[bool, Query()] = False,
    ) -> PersonalDoctorResponse:
        """Run full local RTX 2080 / sd-cli weights / ArcFace / Cloud diagnostics."""
        runtime_dir, weights_dir = _load_sdcpp_dirs()
        cloud = deps.cloud_compute
        cloud_status: Literal["unconfigured", "ready", "unreachable"] = "unconfigured"
        cloud_tier_code: str | None = None
        cloud_gpu_name: str | None = None
        fields: dict[str, Any] = {}

        if cloud.is_configured:
            caps = cloud.cached_capabilities
            if probe_cloud or caps is None:
                try:
                    caps = await cloud.fetch_slot_capabilities(force=True)
                    if caps.vram_total_mb > 0:
                        deps.local_compute.model_manager.refresh_hardware(
                            cloud_vram_total_mb=caps.vram_total_mb
                        )
                except CloudProviderError:
                    cloud.clear_cached_capabilities()
                    deps.local_compute.model_manager.refresh_hardware(cloud_vram_total_mb=0)
                    caps = None
                    cloud_status = "unreachable"
                    fields = message_fields(request, "model.cloud", response)
            if caps is not None:
                cloud_status = "ready"
                cloud_tier_code = caps.tier_code
                cloud_gpu_name = caps.gpu_name

        report = await asyncio.to_thread(
            run_personal_doctor,
            models_dir=models_dir,
            runtime_dir=runtime_dir,
            weights_dir=weights_dir,
            verify_sha256=verify_sha256,
            profiler=deps.local_compute.model_manager.profiler,
            cloud_configured=cloud.is_configured,
            cloud_base_url=cloud.base_url,
            cloud_status=cloud_status,
            cloud_tier_code=cloud_tier_code,
            cloud_gpu_name=cloud_gpu_name,
            cloud_error=fields.get("message"),
            commercial_only=deps.local_compute.model_manager.config.commercial_only,
        )
        if report.runtime_error:
            runtime = message_fields(request, "model.runtime_invalid", None if fields else response)
            report.runtime_error = runtime["message"]
            fields = fields or runtime
        return PersonalDoctorResponse(**report.model_dump(), **fields)

    return status
