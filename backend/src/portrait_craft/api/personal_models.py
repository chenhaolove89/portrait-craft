"""Local desktop access to Personal Max-Quality models, unified sd-cli recipes, and Cloud GPU offload."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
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
from PIL import Image, ImageChops
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from portrait_craft.adapters.photocraft import AdapterExecutionError, PsdLayerArtifact
from portrait_craft.ai_runtime.hardware import HardwareTier, is_turing_or_older
from portrait_craft.ai_runtime.personal_catalog import (
    LicenseTier,
    PersonalModelSpec,
    load_personal_catalog,
)
from portrait_craft.ai_runtime.personal_doctor import (
    PersonalDoctorReport,
    find_arcface_onnx_path,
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
from portrait_craft.compute.cloud_provider import (
    CloudCapabilities,
    CloudProviderError,
)
from portrait_craft.core.color import SRGB_ICC, read_srgb
from portrait_craft.core.delivery import file_fingerprint
from portrait_craft.core.inspect import SUPPORTED_RAW_EXTENSIONS
from portrait_craft.core.models import EditRecipe
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.security import PathSecurityError
from portrait_craft.retouch.beautygrpo_runtime import LocalBeautyGRPO, windows_bundle_present
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.identity import OptionalOnnxArcFaceEmbedder
from portrait_craft.retouch.relight_fusion import (
    apply_identity_gated_blend,
    apply_localized_mask_composite,
    evaluate_generative_identity_gate,
    fuse_illumination_ratio_field,
    fuse_multiband_skin_generative,
)
from portrait_craft.runtime import AppContainer

_PREVIEW_EDGE = 1920
_SAFE_SUFFIX_RE = re.compile(r"[^a-zA-Z0-9._-]+")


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


class IdentityGatePayload(BaseModel):
    status: Literal["pass", "attenuated", "blocked", "skipped"]
    similarity: float | None = None
    blend_weight: float = 1.0
    pass_threshold: float = 0.85
    reject_threshold: float = 0.72
    message: str = ""


class PersonalGenerativeRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_path: str = Field(min_length=1, max_length=4096)
    backend: Literal["auto", "cloud", "sdcpp"] = "auto"
    slot: Literal[
        "generative_edit",
        "generative_relight",
        "generative_retouch",
        "restore",
        "face_restore",
    ] = "generative_edit"
    model_id: str | None = Field(default=None, max_length=96)
    prompt: str = Field(default="", max_length=1500)
    ref_paths: list[str] = Field(default_factory=list, max_length=16)
    mask_data_url: str | None = Field(default=None, max_length=24_000_000)
    fusion_mode: Literal[
        "auto",
        "none",
        "multiband_skin",
        "illumination_ratio",
        "identity_gated_restore",
        "rgba_layer",
    ] = "auto"
    strength: float = Field(default=0.85, ge=0.0, le=1.0)
    steps: int | None = Field(default=None, ge=1, le=60)
    size: int | None = Field(default=None, ge=256, le=4096)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    enforce_identity_gate: bool = True
    save_rgba_layer: bool = False
    output_dir: str | None = Field(default=None, max_length=4096)


class PersonalGenerativeRunResult(BaseModel):
    applied: bool
    backend_used: Literal["cloud", "sdcpp", "none"] = "none"
    slot: str
    model_id: str = ""
    fusion_mode: str = "none"
    has_alpha: bool = False
    ref_count: int = 0
    elapsed_ms: float = 0.0
    cancelled: bool = False
    result_id: str | None = None
    identity_gate: IdentityGatePayload | None = None
    saved_layer_path: str | None = None
    baseline: str | None = None
    evaluated: str | None = None
    message: str | None = None


class PersonalGenerativeCancelResult(BaseModel):
    cancelled: bool
    message: str


class PersonalDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_path: str = Field(min_length=1, max_length=4096)
    result_id: str = Field(min_length=8, max_length=64)


class PersonalSaveLayerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_path: str = Field(min_length=1, max_length=4096)
    image_data_url: str | None = Field(default=None, min_length=32, max_length=48_000_000)
    result_id: str | None = Field(default=None, min_length=8, max_length=64)
    output_dir: str | None = Field(default=None, max_length=4096)
    suffix: str = Field(default="ai-layer", min_length=1, max_length=64)


class PersonalSaveLayerResult(BaseModel):
    saved: bool
    path: str
    width: int
    height: int
    has_alpha: bool
    size_bytes: int


class PersonalExportPsdRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_path: str = Field(min_length=1, max_length=4096)
    image_data_url: str | None = Field(default=None, min_length=32, max_length=48_000_000)
    result_id: str | None = Field(default=None, min_length=8, max_length=64)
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


def _decode_data_url_png(data_url: str) -> Image.Image:
    if not data_url.startswith("data:image/"):
        raise ValueError("图层数据必须是 data:image/png;base64,... 格式。")
    comma = data_url.find(",")
    if comma < 0:
        raise ValueError("无效的 Base64 图像数据。")
    raw = b64decode(data_url[comma + 1 :], validate=True)
    with Image.open(BytesIO(raw)) as img:
        return img.convert("RGBA") if "A" in img.getbands() else img.convert("RGB")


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
    cloud_run_lock = asyncio.Lock()
    prefix = "/api/models/personal/beautygrpo"
    catalog = load_personal_catalog()

    _MAX_FULLRES_CACHE = 2
    fullres_result_cache: OrderedDict[str, tuple[Path, tuple[int, str], Image.Image]] = OrderedDict()

    def _cache_fullres_result(source_path: Path, fingerprint: tuple[int, str], img: Image.Image) -> str:
        result_id = uuid.uuid4().hex
        fullres_result_cache[result_id] = (source_path.resolve(), fingerprint, img)
        fullres_result_cache.move_to_end(result_id)
        while len(fullres_result_cache) > _MAX_FULLRES_CACHE:
            fullres_result_cache.popitem(last=False)
        return result_id

    async def _resolve_layer_image(
        source_path: Path,
        *,
        result_id: str | None,
        image_data_url: str | None,
    ) -> Image.Image:
        if result_id:
            cached = fullres_result_cache.get(result_id)
            if cached is None:
                raise ValueError("原尺寸结果已过期，请重新生成后再导出。")
            cached_src, fingerprint, cached_img = cached
            if cached_src != source_path.resolve():
                raise ValueError("生成结果与当前照片不匹配，请重新选择照片。")
            fullres_result_cache.move_to_end(result_id)
            if await file_fingerprint(source_path) != fingerprint:
                raise ValueError("原片已变更，请重新生成后再导出。")
            return cached_img
        if image_data_url:
            # Legacy standalone layer uploads must already be at native resolution.
            layer = await asyncio.to_thread(_decode_data_url_png, image_data_url)
            if layer.size != (await _load_srgb_image(source_path)).size:
                raise ValueError("图层尺寸与原片不一致，无法用预览图代替原尺寸结果。")
            return layer
        raise ValueError("缺少原尺寸结果，请重新生成。")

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
                    src_img = await _load_srgb_image(photo_path)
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
            caps = await cloud.fetch_slot_capabilities(force=True)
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
        except CloudProviderError as exc:
            return PersonalCloudStatus(
                configured=True,
                base_url=cloud.base_url,
                has_token=bool(cloud._token),
                status="unreachable",
                error=str(exc),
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
        """Invoke a connected Cloud GPU slot directly and apply local lossless fusion for A/B preview."""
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
        elif slot == "generative_retouch":
            fusion_mode = "multiband_skin"
            guide_arr = np.asarray(slot_res.image.convert("RGB"), dtype=np.uint8)
            fused_arr = await asyncio.to_thread(
                lambda: fuse_multiband_skin_generative(
                    src_arr,
                    guide_arr,
                    faces=deps.local_compute.engine.face_analyzer.analyze(src_arr),
                    strength=payload.strength,
                    preserve_texture=0.90,
                )
            )
            eval_img = Image.fromarray(fused_arr, mode="RGB")
        elif slot == "human_parsing":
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

    arcface_cache: dict[str, OptionalOnnxArcFaceEmbedder] = {}

    def _resolve_arcface_embedder() -> Any | None:
        injected = getattr(api.state, "personal_arcface_embedder", None)
        if injected is not None:
            return injected
        model_path = find_arcface_onnx_path(models_dir)
        if model_path is None:
            return None
        key = str(model_path)
        if key not in arcface_cache:
            # Keep tiny 112x112 ArcFace on CPU (~12 ms/face, 0 MB CUDA VRAM) so it never
            # pins a standalone CUDA ORT arena outside ModelPool.exclusive_vram_lease on 8 GB GPUs.
            arcface_cache[key] = OptionalOnnxArcFaceEmbedder(
                model_path,
                providers=["CPUExecutionProvider"],
            )
        return arcface_cache[key]

    def _apply_identity_gate_sync(
        src_arr: RGBImage,
        gen_arr: RGBImage,
    ) -> tuple[RGBImage, IdentityGatePayload]:
        embedder = _resolve_arcface_embedder()
        if embedder is None:
            return (
                gen_arr,
                IdentityGatePayload(
                    status="skipped",
                    similarity=None,
                    blend_weight=1.0,
                    message="未检测到 ArcFace 权重 (glintr100.onnx)，已跳过身份门禁校验。",
                ),
            )
        faces = deps.local_compute.engine.face_analyzer.analyze(src_arr)
        if not faces:
            return (
                gen_arr,
                IdentityGatePayload(
                    status="skipped",
                    similarity=None,
                    blend_weight=1.0,
                    message="未在原图中检测到人脸，已跳过 ArcFace 身份门禁校验。",
                ),
            )
        # Verify up to 4 largest faces and apply the worst-case (lowest similarity) decision
        # so couple/group portraits protect every subject against identity drift.
        ranked_faces = sorted(
            faces,
            key=lambda f: max(1, (f.bounds[2] - f.bounds[0]) * (f.bounds[3] - f.bounds[1])),
            reverse=True,
        )[:4]
        decisions = [
            evaluate_generative_identity_gate(src_arr, gen_arr, face, embedder)
            for face in ranked_faces
        ]
        scored = [d for d in decisions if d.similarity is not None]
        decision = min(scored, key=lambda d: float(d.similarity)) if scored else decisions[0]
        message = (
            f"{decision.message}（已校验 {len(scored)} 张人脸，取最低相似度）"
            if len(scored) > 1
            else decision.message
        )
        blended = apply_identity_gated_blend(src_arr, gen_arr, decision)
        return (
            blended,
            IdentityGatePayload(
                status=decision.status,
                similarity=decision.similarity,
                blend_weight=decision.blend_weight,
                pass_threshold=decision.pass_threshold,
                reject_threshold=decision.reject_threshold,
                message=message,
            ),
        )

    def _select_sdcpp_spec(
        slot: str,
        model_id: str | None,
        runtime_dir: Path | None,
        weights_dir: Path | None,
    ) -> PersonalModelSpec | None:
        if model_id:
            spec = catalog.get_by_recipe_id(model_id) or catalog.get(model_id)
            if spec is not None and spec.sdcpp_recipe is not None:
                return spec
            return None
        slot_specs = [s for s in catalog.sdcpp_recipes() if s.slot == slot]
        for spec in slot_specs:
            if inspect_recipe_readiness(runtime_dir, weights_dir, spec).ready:
                return spec
        return slot_specs[0] if slot_specs else None

    active_cancel_state: dict[str, Any] = {
        "event": None,
        "tasks": set(),
    }

    @api.post(
        "/api/models/personal/generative/cancel",
        response_model=PersonalGenerativeCancelResult,
        dependencies=[Depends(require_local_desktop)],
    )
    async def cancel_personal_generative() -> PersonalGenerativeCancelResult:
        """Cancel an in-flight local sd-cli subprocess or cloud generative request."""
        ev = active_cancel_state.get("event")
        tasks: set[asyncio.Task[Any]] = active_cancel_state["tasks"]
        triggered = False
        if isinstance(ev, threading.Event):
            ev.set()
            triggered = True
        for task in list(tasks):
            if not task.done():
                task.cancel()
                triggered = True
        return PersonalGenerativeCancelResult(
            cancelled=triggered,
            message="已发送中止信号，正在终止当前生成式推理。" if triggered else "当前没有正在执行的生成式推理任务。",
        )

    def _apply_multiband_skin_sync(src_arr: RGBImage, gen_arr: RGBImage, *, strength: float) -> RGBImage:
        faces = deps.local_compute.engine.face_analyzer.analyze(src_arr)
        return fuse_multiband_skin_generative(
            src_arr,
            gen_arr,
            faces=faces,
            strength=strength,
            preserve_texture=0.90,
        )

    @api.post(
        "/api/models/personal/generative/run",
        response_model=PersonalGenerativeRunResult,
        dependencies=[Depends(require_local_desktop)],
    )
    async def run_personal_generative(
        payload: PersonalGenerativeRunRequest,
        response: Response,
    ) -> PersonalGenerativeRunResult:
        """Unified workbench generative endpoint supporting Cloud GPU & local sd-cli, multi-refs, masks, multiband skin, RGBA & ArcFace gate."""
        response.headers["Cache-Control"] = "no-store"
        started = time.perf_counter()

        try:
            photo_path = deps.path_guard.validate_read_path(payload.input_path, must_exist=True)
            validated_refs = [
                deps.path_guard.validate_read_path(ref_p, must_exist=True)
                for ref_p in payload.ref_paths
            ]
            source_fingerprint = await file_fingerprint(photo_path)
            src_img = await _load_srgb_image(photo_path)
            ref_imgs = [await _load_srgb_image(rp) for rp in validated_refs]
            mask_img = (
                await asyncio.to_thread(_decode_data_url_mask, payload.mask_data_url)
                if payload.mask_data_url
                else None
            )
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

        cloud = deps.cloud_compute
        runtime_dir, weights_dir = _load_sdcpp_dirs()
        sdcpp_spec = _select_sdcpp_spec(payload.slot, payload.model_id, runtime_dir, weights_dir)
        sdcpp_ready = (
            sdcpp_spec is not None
            and runtime_dir is not None
            and weights_dir is not None
            and inspect_recipe_readiness(runtime_dir, weights_dir, sdcpp_spec).ready
        )

        # Decide execution target cleanly (cloud vs local sd-cli)
        use_cloud = False
        if payload.backend == "cloud":
            if not cloud.is_configured:
                raise HTTPException(409, "请先配置并连接云端 GPU Worker（如 Google AI Ultra Colab）。")
            use_cloud = True
        elif payload.backend == "auto" and cloud.is_configured:
            # If user explicitly picked a local-only sd-cli recipe, honor local sd-cli
            local_only_requested = bool(
                payload.model_id
                and sdcpp_spec is not None
                and sdcpp_spec.runtime == "sdcpp_gguf"
            )
            if not local_only_requested:
                caps = cloud.cached_capabilities
                if caps is None:
                    try:
                        caps = await cloud.fetch_slot_capabilities(force=True)
                    except CloudProviderError:
                        caps = None
                if caps is not None:
                    matching_cloud = [
                        s
                        for s in caps.slots
                        if s.slot == payload.slot
                        and (payload.model_id is None or s.model_id == payload.model_id)
                    ]
                    if matching_cloud:
                        use_cloud = True

        backend_used: Literal["cloud", "sdcpp", "none"] = "none"
        resolved_model_id = payload.model_id or ""
        raw_rgb: RGBImage | None = None
        raw_alpha: np.ndarray | None = None

        if use_cloud:
            if cloud_run_lock.locked():
                raise HTTPException(409, "云端生成式引擎正在处理另一张照片，请等待完成或先点击中止。")
            backend_used = "cloud"
            params: dict[str, Any] = {"seed": payload.seed}
            if payload.prompt:
                params["prompt"] = payload.prompt
            if payload.steps is not None:
                params["steps"] = payload.steps
            if payload.size is not None:
                params["input_size"] = payload.size
            async with cloud_run_lock:
                cloud_task = asyncio.create_task(
                    cloud.invoke_slot(
                        payload.slot,
                        src_img,
                        model_id=payload.model_id,
                        mask=mask_img,
                        extra_refs=ref_imgs,
                        params=params,
                    )
                )
                active_cancel_state["tasks"].add(cloud_task)
                try:
                    slot_res = await cloud_task
                except asyncio.CancelledError:
                    return PersonalGenerativeRunResult(
                        applied=False,
                        backend_used="cloud",
                        slot=payload.slot,
                        model_id=resolved_model_id,
                        ref_count=len(ref_imgs),
                        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        cancelled=True,
                        message="已中止当前云端生成式推理。",
                    )
                except CloudProviderError as exc:
                    raise HTTPException(502, f"云端生成式推理失败：{exc}") from exc
                finally:
                    active_cancel_state["tasks"].discard(cloud_task)
            resolved_model_id = slot_res.model_id
            if slot_res.image is None:
                return PersonalGenerativeRunResult(
                    applied=False,
                    backend_used="cloud",
                    slot=payload.slot,
                    model_id=resolved_model_id,
                    ref_count=len(ref_imgs),
                    elapsed_ms=slot_res.elapsed_ms,
                    message="云端未返回图像结果。",
                )
            if "A" in slot_res.image.getbands():
                rgba_img = slot_res.image.convert("RGBA")
                rgba_arr = np.asarray(rgba_img, dtype=np.uint8)
                raw_rgb = rgba_arr[..., :3].copy()
                raw_alpha = rgba_arr[..., 3].copy()
            else:
                raw_rgb = np.asarray(slot_res.image.convert("RGB"), dtype=np.uint8)
        else:
            if not sdcpp_ready or sdcpp_spec is None or runtime_dir is None or weights_dir is None:
                raise HTTPException(
                    409,
                    "当前槽位未检测到可用的云端 GPU 或已就绪的本地 sd-cli GGUF 配方。"
                    "请先在「AI 模型中心」连接云端 Colab 或配置 sd-cli 权重目录。",
                )
            if action_lock.locked():
                raise HTTPException(409, "本地个人生成式引擎正在处理另一张照片。")
            backend_used = "sdcpp"
            resolved_model_id = sdcpp_spec.id
            snap = deps.local_compute.model_manager.snapshot
            src_arr_local = np.asarray(src_img.convert("RGB"), dtype=np.uint8)
            ref_arrays = [np.asarray(r.convert("RGB"), dtype=np.uint8) for r in ref_imgs]
            cancel_ev = threading.Event()
            active_cancel_state["event"] = cancel_ev

            sdcpp_error_holder: list[str] = []

            def _exec_sdcpp() -> Any:
                runner = SdCppRunner(
                    runtime_dir,
                    weights_dir,
                    gpu=snap.gpu,
                    tier=snap.effective_tier,
                )
                with deps.local_compute.model_manager.pool.exclusive_vram_lease(
                    f"sdcpp:{sdcpp_spec.id}"
                ):
                    out = runner.run(
                        sdcpp_spec,
                        src_arr_local,
                        extra_refs=ref_arrays,
                        prompt=payload.prompt or None,
                        size=payload.size,
                        steps=payload.steps,
                        seed=payload.seed,
                        cancel_event=cancel_ev,
                    )
                    if out is None and runner.last_error:
                        sdcpp_error_holder.append(runner.last_error)
                    return out

            try:
                async with action_lock:
                    sd_res = await asyncio.to_thread(_exec_sdcpp)
            except (ValueError, OSError) as exc:
                raise HTTPException(422, f"本地 sd-cli 配方校验或启动失败：{exc}") from exc
            finally:
                if active_cancel_state.get("event") is cancel_ev:
                    active_cancel_state["event"] = None

            if sd_res is None:
                was_cancelled = cancel_ev.is_set()
                detail_hint = sdcpp_error_holder[0] if sdcpp_error_holder else ""
                return PersonalGenerativeRunResult(
                    applied=False,
                    backend_used="sdcpp",
                    slot=payload.slot,
                    model_id=resolved_model_id,
                    ref_count=len(ref_imgs),
                    elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    cancelled=was_cancelled,
                    message=(
                        "已中止当前本地 sd-cli 生成式推理。"
                        if was_cancelled
                        else (
                            f"本地 sd-cli 配方 {resolved_model_id} 推理失败：{detail_hint}"
                            if detail_hint
                            else f"本地 sd-cli 配方 {resolved_model_id} 推理失败，请检查显存与权重文件。"
                        )
                    ),
                )
            raw_rgb = sd_res.image
            raw_alpha = sd_res.alpha

        assert raw_rgb is not None
        src_arr = np.asarray(src_img.convert("RGB"), dtype=np.uint8)
        src_h, src_w = src_arr.shape[:2]
        has_alpha = raw_alpha is not None

        # Resolve effective lossless fusion mode
        eff_fusion = payload.fusion_mode
        if eff_fusion == "auto":
            if has_alpha:
                eff_fusion = "rgba_layer"
            elif payload.slot == "generative_relight":
                eff_fusion = "illumination_ratio"
            elif payload.slot == "generative_retouch":
                eff_fusion = "multiband_skin"
            elif payload.slot in ("restore", "face_restore"):
                eff_fusion = "identity_gated_restore"
            else:
                eff_fusion = "none"

        def _align_and_blend_rgb(gen_arr: RGBImage, *, blend_strength: float) -> RGBImage:
            import cv2

            aligned = (
                cv2.resize(gen_arr, (src_w, src_h), interpolation=cv2.INTER_CUBIC)
                if gen_arr.shape[:2] != (src_h, src_w)
                else gen_arr
            )
            eff = float(np.clip(blend_strength, 0.0, 1.0))
            if eff <= 0.0:
                return src_arr.copy()
            if eff >= 0.999:
                return aligned
            mixed = src_arr.astype(np.float32) * (1.0 - eff) + aligned.astype(np.float32) * eff
            return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)

        fused_rgb = raw_rgb
        if eff_fusion == "illumination_ratio":
            fused_rgb = await asyncio.to_thread(
                fuse_illumination_ratio_field,
                src_arr,
                raw_rgb,
                strength=payload.strength,
            )
        elif eff_fusion == "multiband_skin":
            fused_rgb = await asyncio.to_thread(
                _apply_multiband_skin_sync,
                src_arr,
                raw_rgb,
                strength=payload.strength,
            )
        elif eff_fusion == "rgba_layer":
            if not has_alpha:
                raise HTTPException(422, "模型未返回透明通道，请选择自动融合或支持 RGBA 的模型。")
            fused_rgb = await asyncio.to_thread(_align_and_blend_rgb, raw_rgb, blend_strength=1.0)
        else:
            # Honor full source resolution AND strength slider for `none` / `identity_gated_restore`
            fused_rgb = await asyncio.to_thread(
                _align_and_blend_rgb, raw_rgb, blend_strength=payload.strength
            )

        # Apply localized mask BEFORE ArcFace gate so masking dress/background locks the face
        # byte-exact from `src_arr` (zero false-positive face-drift blocks), while masked face
        # edits are still strictly verified & attenuated by ArcFace.
        # With transparency the mask belongs in alpha only. Applying it twice darkens soft edges.
        if mask_img is not None and not has_alpha:
            mask_u8 = np.asarray(mask_img, dtype=np.uint8)
            fused_rgb = await asyncio.to_thread(
                apply_localized_mask_composite,
                src_arr,
                fused_rgb,
                mask_u8,
            )

        alpha_img = None
        if raw_alpha is not None:
            alpha_img = Image.fromarray(raw_alpha, mode="L")
            if alpha_img.size != (src_w, src_h):
                alpha_img = alpha_img.resize((src_w, src_h), Image.Resampling.LANCZOS)
            if mask_img is not None:
                m_resized = mask_img.resize((src_w, src_h), Image.Resampling.BILINEAR)
                alpha_img = ImageChops.multiply(alpha_img, m_resized)
            if eff_fusion == "rgba_layer" and "strength" in payload.model_fields_set:
                alpha_img = alpha_img.point(lambda a: a * payload.strength)

        identity_gate: IdentityGatePayload | None = None
        if payload.enforce_identity_gate:
            # Evaluate the visible composite. Hidden RGB under transparent pixels is arbitrary.
            visible = fused_rgb
            if alpha_img is not None:
                visible = np.asarray(Image.composite(Image.fromarray(fused_rgb), src_img, alpha_img))
            gated, identity_gate = await asyncio.to_thread(_apply_identity_gate_sync, src_arr, visible)
            if identity_gate.status == "blocked":
                return PersonalGenerativeRunResult(
                    applied=False, backend_used=backend_used, slot=payload.slot,
                    model_id=resolved_model_id, fusion_mode=eff_fusion, has_alpha=has_alpha,
                    ref_count=len(ref_imgs), elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    identity_gate=identity_gate, message=identity_gate.message,
                )
            if alpha_img is None:
                fused_rgb = gated
            elif identity_gate.blend_weight < 1.0:
                alpha_img = alpha_img.point(lambda a: a * identity_gate.blend_weight)

        eval_img = Image.fromarray(fused_rgb, mode="RGB")
        if alpha_img is not None:
            eval_img.putalpha(alpha_img)

        # Keep native full-resolution output in a bounded LRU cache so save-layer & export-psd
        # write exact 4K/8K camera resolution instead of upscaling the 1920px UI preview.
        result_id = _cache_fullres_result(photo_path, source_fingerprint, eval_img)

        saved_layer_path: str | None = None
        run_notice: str | None = None
        if payload.save_rgba_layer:
            try:
                target_dir = (
                    deps.path_guard.validate_read_path(
                        payload.output_dir, must_exist=True, expect_dir=True
                    )
                    if payload.output_dir
                    else photo_path.parent
                )
                safe_tag = _SAFE_SUFFIX_RE.sub("-", resolved_model_id or payload.slot).strip("-") or "layer"
                layer_candidate = _allocate_unique_path(
                    target_dir,
                    f"{photo_path.stem}-{safe_tag}-s{payload.seed}-layer",
                    ".png",
                    deps.path_guard.validate_write_path,
                )
                await asyncio.to_thread(_atomic_write_png, layer_candidate, eval_img)
                saved_layer_path = str(layer_candidate)
            except (PathSecurityError, OSError) as exc:
                # Never discard a completed heavy render if auto-save dir is read-only/unavailable.
                run_notice = f"推理已完成并保留在缓存中，但自动写入图层失败（可手动另存或下载）：{exc}"

        baseline_b64, evaluated_b64 = await asyncio.to_thread(
            lambda: (
                _encode_comparison_image(WorkingImage.from_image(src_img)),
                _encode_pil_png(eval_img),
            )
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return PersonalGenerativeRunResult(
            applied=True,
            backend_used=backend_used,
            slot=payload.slot,
            model_id=resolved_model_id,
            fusion_mode=eff_fusion,
            has_alpha=has_alpha,
            ref_count=len(ref_imgs),
            elapsed_ms=elapsed_ms,
            result_id=result_id,
            identity_gate=identity_gate,
            saved_layer_path=saved_layer_path,
            baseline=baseline_b64,
            evaluated=evaluated_b64,
            message=run_notice,
        )

    @api.post(
        "/api/models/personal/generative/download-png",
        response_class=Response,
        dependencies=[Depends(require_local_desktop)],
    )
    async def download_personal_png(payload: PersonalDownloadRequest) -> Response:
        try:
            source = deps.path_guard.validate_read_path(payload.source_path, must_exist=True)
            img = await _resolve_layer_image(source, result_id=payload.result_id, image_data_url=None)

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
            target_dir = (
                deps.path_guard.validate_read_path(
                    payload.output_dir, must_exist=True, expect_dir=True
                )
                if payload.output_dir
                else source.parent
            )
            safe_suffix = _SAFE_SUFFIX_RE.sub("-", payload.suffix).strip("-") or "ai-layer"
            out_path = _allocate_unique_path(
                target_dir,
                f"{source.stem}-{safe_suffix}",
                ".png",
                deps.path_guard.validate_write_path,
            )
            img = await _resolve_layer_image(
                source,
                result_id=payload.result_id,
                image_data_url=payload.image_data_url,
            )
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
        payload: PersonalExportPsdRequest,
    ) -> PersonalExportPsdResult:
        """Assemble a non-destructive layered PSD (full-res base photo + AI layer), falling back gracefully to PNG."""
        try:
            source = deps.path_guard.validate_read_path(payload.source_path, must_exist=True)
            target_dir = (
                deps.path_guard.validate_read_path(
                    payload.output_dir, must_exist=True, expect_dir=True
                )
                if payload.output_dir
                else source.parent
            )
            safe_suffix = _SAFE_SUFFIX_RE.sub("-", payload.suffix).strip("-") or "ai-generative"
            layer_img = await _resolve_layer_image(
                source,
                result_id=payload.result_id,
                image_data_url=payload.image_data_url,
            )
            base_img = await _load_srgb_image(source)
        except PathSecurityError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

        if layer_img.size != base_img.size:
            raise HTTPException(422, "图层与原片尺寸不一致，请重新生成后再导出 PSD。")

        cli_path = deps.photocraft.discover_cli()
        psd_error: str | None = None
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
                        message="已导出无损分层 PSD（原图底图 + AI 生成图层）。",
                    )
                psd_error = "photocraft-cli 未生成目标 PSD 文件"
            except (AdapterExecutionError, OSError) as exc:
                psd_error = str(exc)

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
            message=(
                f"photocraft-cli 装配 PSD 失败（{psd_error}），已自动回退保存无损 PNG 图层。"
                if psd_error
                else "本机未检测到 photocraft-cli，已自动回退保存无损 PNG 图层，可直接拖入 Photoshop / PhotoCraft 叠层。"
            ),
        )

    @api.get(
        "/api/models/personal/doctor",
        response_model=PersonalDoctorReport,
        dependencies=[Depends(require_local_desktop)],
    )
    async def get_personal_doctor(
        verify_sha256: Annotated[bool, Query()] = False,
        probe_cloud: Annotated[bool, Query()] = False,
    ) -> PersonalDoctorReport:
        """Run full local RTX 2080 / sd-cli weights / ArcFace / Cloud diagnostics."""
        runtime_dir, weights_dir = _load_sdcpp_dirs()
        cloud = deps.cloud_compute
        cloud_status: Literal["unconfigured", "ready", "unreachable"] = "unconfigured"
        cloud_tier_code: str | None = None
        cloud_gpu_name: str | None = None
        cloud_error: str | None = None

        if cloud.is_configured:
            caps = cloud.cached_capabilities
            if probe_cloud or caps is None:
                try:
                    caps = await cloud.fetch_slot_capabilities(force=True)
                except CloudProviderError as exc:
                    cloud_status = "unreachable"
                    cloud_error = str(exc)
            if caps is not None and cloud_error is None:
                cloud_status = "ready"
                cloud_tier_code = caps.tier_code
                cloud_gpu_name = caps.gpu_name

        return await asyncio.to_thread(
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
            cloud_error=cloud_error,
            commercial_only=deps.local_compute.model_manager.config.commercial_only,
        )

    return status
