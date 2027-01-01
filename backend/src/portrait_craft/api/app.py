"""FastAPI REST and WebSocket server for Portrait Craft Desktop & automation."""

from __future__ import annotations

import asyncio
import contextlib
import json
import mimetypes
import os
import re
import secrets
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from pillow_heif import is_supported as is_heif
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft import __version__
from portrait_craft.ai_runtime.hardware import CapabilitySlot, HardwareTier, TierMode
from portrait_craft.ai_runtime.manager import (
    DownloadMirrorMode,
    ExecutionMode,
    ModelPreference,
    ModelSecurityError,
)
from portrait_craft.api.collaboration import register_collaboration_routes
from portrait_craft.api.face_swap_routes import register_face_swap_routes
from portrait_craft.api.messages import (
    cloud_error,
    error_response,
    http_error,
    message_fields,
    register_error_handlers,
)
from portrait_craft.api.remote_mobile import register_remote_mobile_routes
from portrait_craft.api.telemetry_routes import register_telemetry_routes
from portrait_craft.compute.cloud_provider import (
    CloudEndpointValidationError,
    CloudProviderKind,
    validate_cloud_endpoint_url,
)
from portrait_craft.core.art_frame import apply_art_frame, build_before_after_promo
from portrait_craft.core.asset_gateway import (
    AssetGatewayError,
    AssetNotFoundError,
    AssetRef,
    AssetUploadCompleteRequest,
    AssetUploadCompleteResponse,
    AssetUploadInitRequest,
    AssetUploadInitResponse,
    AssetVariant,
)
from portrait_craft.core.color import SRGB_ICC, detect_image_format
from portrait_craft.core.community import (
    build_community_publish_bundle,
    build_deep_link_url,
    encode_pc2_share_code,
)
from portrait_craft.core.delivery import file_fingerprint
from portrait_craft.core.edition import Edition, ServerMode, get_edition_policy
from portrait_craft.core.exif_meta import compute_rgb_histogram_256, extract_photo_exif_summary
from portrait_craft.core.ftp_tether import FtpTetherStartRequest, FtpTetherStatus
from portrait_craft.core.id_photo import (
    IdPhotoAutoFrameResult,
    IdPhotoExportFormat,
    IdPhotoExportResult,
    IdPhotoSpecsCatalog,
    auto_frame_for_pipeline,
    export_id_photo_bundle,
    get_id_photo_specs_catalog,
)
from portrait_craft.core.jobs import JobNotFoundError
from portrait_craft.core.luts import MAX_CUBE_CHARACTERS, CubeLUT, LutAsset
from portrait_craft.core.messages import accept_language
from portrait_craft.core.models import (
    AgentEditContext,
    AgentEvent,
    BatchJobStatus,
    BatchRequest,
    ColorMatchSettings,
    DeliveryRequest,
    DeliveryVerification,
    EditPreviewRequest,
    EditRecipe,
    ExportRecipe,
    InteractiveMaskRequest,
    InteractiveMaskResponse,
    PreviewPrefetchRequest,
    PreviewPrefetchResponse,
    PreviewSourceRequest,
    SampleLocalColorRequest,
    SampleWhiteBalanceRequest,
    SingleRetouchRequest,
    TetherRequest,
    TetherSession,
    TetherSettingsUpdate,
)
from portrait_craft.core.pipeline import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_RAW_EXTENSIONS
from portrait_craft.core.precision import WorkingImage, extract_source_exif, save_working_image
from portrait_craft.core.preset_library import MAX_PACK_ZIP_BYTES
from portrait_craft.core.preset_v2 import (
    LegacyMigrationRequest,
    PresetKind,
    PresetLutBundle,
    PresetOrigin,
    PresetPackExportRequest,
    PresetPayload,
    PresetV2CreateRequest,
    PresetV2ThumbnailsRequest,
    PresetV2UpdateRequest,
    resolve_preset_v2_to_config,
)
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.preview_cancel import PreviewDisconnected, run_native_preview
from portrait_craft.core.project_models import (
    ProjectCreateRequest,
    ProjectImportRequest,
    ProjectImportResult,
    ProjectRelinkRequest,
    ProjectRelinkResult,
    ProjectRestoreResult,
    ProjectSnapshotCreated,
    ProjectStatus,
    ProjectSummary,
    ProjectUpdateRequest,
    ProjectVersionRequest,
    ProjectWorkspaceState,
    ProjectWorkspaceUpdateRequest,
)
from portrait_craft.core.projects import ProjectNotFoundError, WorkspaceConflictError
from portrait_craft.core.review_models import (
    CLIENT_ID_PATTERN,
    ReviewAdminGallery,
    ReviewApplyRequest,
    ReviewApplyResult,
    ReviewCreated,
    ReviewCreateRequest,
    ReviewPublicGallery,
    ReviewSubmission,
    ReviewSubmitRequest,
)
from portrait_craft.core.review_shares import (
    ReviewNotFoundError,
    ReviewSubmissionConflictError,
    ReviewUnavailableError,
)
from portrait_craft.core.scheduler import PriorityLevel, QueueCancelled
from portrait_craft.core.security import (
    PathSecurityError,
    is_loopback_host,
    resolve_admin_token_requirement,
)
from portrait_craft.core.tether import TetherNotFoundError
from portrait_craft.core.updater import UpdateChecker, UpdateCheckResult
from portrait_craft.culling.ai_cull import (
    CullApplyResponse,
    CullingDecisionSnapshot,
    CullStrategy,
    PhotoCullAnalysis,
)
from portrait_craft.importers import (
    MAX_BATCH_FILES,
    SUPPORTED_EXTENSIONS,
    ImporterRegistry,
)
from portrait_craft.migration import (
    PairInferMode,
    SoftwareProfile,
    decompose_lut_to_whitebox,
    extract_lut_from_hald_image,
    generate_hald_clut_png,
    infer_presets_from_image_pair,
    load_param_map,
    parse_commercial_panel,
)
from portrait_craft.retouch.autopilot import AutoPilotResult
from portrait_craft.retouch.foundation_models import (
    get_foundation_models_status,
    install_foundation_models,
)
from portrait_craft.retouch.lens_profiles import resolve_auto_lens_profile
from portrait_craft.runtime import AppContainer, create_container


class InspectRequest(BaseModel):
    folder: str
    recursive: bool = False


class InspectPathsRequest(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=10000)
    recursive: bool = False
    allow_missing: bool = False


class OpenEditorRequest(BaseModel):
    path: str


class LutImportRequest(BaseModel):
    content: str = Field(max_length=MAX_CUBE_CHARACTERS)
    name: str | None = Field(default=None, max_length=100)


class FingerprintRequest(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=2000)


class PresetThumbnailsRequest(BaseModel):
    input_path: str = Field(min_length=1, max_length=4096)
    presets: list[str] | None = Field(default=None, max_length=32)
    max_edge: int = Field(default=180, ge=96, le=256)


class SessionIdentitiesRequest(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=500)
    similarity_threshold: float = Field(default=0.72, ge=0.2, le=0.98)


class CullAnalyzeRequest(BaseModel):
    folder: str | None = Field(default=None, max_length=4096)
    paths: list[str] | None = Field(default=None, max_length=10000)
    recursive: bool = False
    max_images: int | None = Field(default=None, ge=1, le=10000)
    async_mode: bool = False


class CullApplyRequest(BaseModel):
    analyses: list[PhotoCullAnalysis] | None = Field(default=None, max_length=2000)
    folder: str | None = Field(default=None, max_length=4096)
    paths: list[str] | None = Field(default=None, max_length=10000)
    recursive: bool = False
    strategy: CullStrategy = "best_per_burst"
    current_culling: dict[str, CullingDecisionSnapshot] | None = None
    score_threshold: float = Field(default=75.0, ge=0.0, le=100.0)
    overwrite_manual: bool = False


class SourceFingerprint(BaseModel):
    source_path: str
    filename: str
    source_size_bytes: int
    source_sha256: str


class AccelerationConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier_override: TierMode | None = None
    model_preference: ModelPreference | None = None
    execution_mode: ExecutionMode | None = None
    slot_overrides: dict[CapabilitySlot, str | None] | None = None
    clear_slot_overrides: bool = False
    download_mirror: DownloadMirrorMode | None = None
    commercial_only: bool | None = None


class ModelDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    force: bool = False


class InstallRecommendedPackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier: HardwareTier | None = None
    commercial_only: bool | None = None
    include_heavy_generative: bool = False


class CancelDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str | None = Field(default=None, min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")


class UnloadModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str | None = Field(default=None, min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")


class CloudComputeConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    provider_kind: CloudProviderKind | None = None
    base_url: str | None = Field(default=None, max_length=1024)
    token: str | None = Field(default=None, max_length=2048)
    clear_token: bool = False
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=600.0)
    fallback_to_local: bool | None = None


class CloudComputeTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str | None = Field(default=None, max_length=1024)
    token: str | None = Field(default=None, max_length=2048)
    timeout_seconds: float = Field(default=15.0, ge=3.0, le=60.0)


class PrecomputeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_path: str = Field(default="", max_length=4096)
    asset: AssetRef | None = None


class PreviewSemanticMaskRequest(EditRecipe):
    input_path: str = Field(min_length=1, max_length=4096)
    semantic_mask_key: str = Field(pattern=r"^[a-f0-9]{64}$")


class AutoPilotRequest(BaseModel):
    cleanup_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    model_config = ConfigDict(extra="forbid")

    input_path: str = Field(min_length=1, max_length=4096)


class ExportColorMatchLutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    color_match: ColorMatchSettings
    source_recipe: EditRecipe | None = None
    input_path: str | None = Field(default=None, max_length=4096)
    name: str | None = Field(default=None, max_length=100)
    save_to_library: bool = True


class IdPhotoAutoFrameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_path: str = Field(min_length=1, max_length=4096)
    spec_id: str = Field(default="one_inch", min_length=1, max_length=64)
    auto_straighten: bool = True
    backdrop_color: str | None = Field(default=None, max_length=32)


class IdPhotoExportSheetRequest(EditRecipe):
    model_config = ConfigDict(extra="forbid")

    input_path: str = Field(min_length=1, max_length=4096)
    output_dir: str = Field(min_length=1, max_length=4096)
    spec_id: str = Field(default="one_inch", min_length=1, max_length=64)
    sheet_id: str = Field(default="6_inch", min_length=1, max_length=64)
    cut_guides: bool = True
    export_format: IdPhotoExportFormat = "jpg"
    color_match: ColorMatchSettings | None = None


class ShareCodeEncodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset_id: str | None = Field(default=None, max_length=96)
    preset: PresetV2CreateRequest | None = None


class CommunityInstallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str | None = Field(default=None, max_length=65_536)
    url: str | None = Field(default=None, max_length=1024)
    deep_link: str | None = Field(default=None, max_length=65_536)
    expected_sha256: str | None = Field(default=None, max_length=64)


class CommunityFeedSubscribeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=1024)
    name: str | None = Field(default=None, max_length=80)


class LutDecomposeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    name: str | None = Field(default=None, max_length=60)
    keep_residual_lut: bool = True
    save: bool = True


class SocialCardExportRequest(ExportRecipe):
    """Preview or export a Master EXIF Art Frame or Before/After social promo card."""

    input_path: str = Field(min_length=1, max_length=4096)
    mode: Literal["art_frame", "before_after"] = "art_frame"
    output_dir: str | None = Field(default=None, max_length=4096)
    preview_only: bool = True
    preview_max_edge: int = Field(default=1200, ge=320, le=2400)


def _jpeg_preview_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92, subsampling=0, icc_profile=SRGB_ICC)
    return buffer.getvalue()


def _png_mask_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _encoded_preview(image: Image.Image) -> str:
    return "data:image/jpeg;base64," + b64encode(_jpeg_preview_bytes(image)).decode("ascii")


def _encoded_mask(image: Image.Image | None) -> str | None:
    if image is None:
        return None
    return "data:image/png;base64," + b64encode(_png_mask_bytes(image)).decode("ascii")


class _PreviewFrameStore:
    """Bounded thread-safe binary preview frame ring buffer eliminating multi-MB Base64 JSON bloat."""

    def __init__(self, max_entries: int = 96, max_sticky_entries: int = 48) -> None:
        import threading
        from collections import OrderedDict

        self._max_entries = max(8, max_entries)
        self._max_sticky_entries = max(8, max_sticky_entries)
        self._items: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._sticky_items: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._lock = threading.Lock()

    def put_bytes(self, data: bytes, media_type: str, *, sticky: bool = False) -> str:
        token = secrets.token_urlsafe(24)
        with self._lock:
            target = self._sticky_items if sticky else self._items
            cap = self._max_sticky_entries if sticky else self._max_entries
            target[token] = (data, media_type)
            target.move_to_end(token)
            while len(target) > cap:
                target.popitem(last=False)
        return f"/api/preview/frame/{token}"

    def put_data_url(self, data_url: str | None, *, sticky: bool = False) -> str | None:
        if not data_url or not data_url.startswith("data:"):
            return data_url
        try:
            from base64 import b64decode

            head, payload = data_url.split(",", 1)
            media_type = head[5:].split(";")[0] or "image/png"
            return self.put_bytes(b64decode(payload), media_type, sticky=sticky)
        except Exception:
            return data_url

    def get(self, token: str) -> tuple[bytes, str] | None:
        with self._lock:
            hit = self._sticky_items.get(token)
            if hit is not None:
                self._sticky_items.move_to_end(token)
                return hit
            hit = self._items.get(token)
            if hit is not None:
                self._items.move_to_end(token)
            return hit


def _pack_cube_lut_17_rgba_b64(lut: Any) -> str:
    """Sample any CubeLUT onto a canonical 17x17x17 RGBA8 lattice (19,652B) for WebGL2 `sampler3D`."""
    import numpy as np

    from portrait_craft.core.luts import apply_lut_float

    n = 17
    axis = np.linspace(0.0, 1.0, n, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    rgb_grid = np.stack([rr, gg, bb], axis=-1).reshape(n * n, n, 3)
    mapped = np.clip(apply_lut_float(rgb_grid, lut, strength=1.0), 0.0, 1.0)
    rgba = np.empty((n * n, n, 4), dtype=np.uint8)
    rgba[..., :3] = np.rint(mapped * 255.0).astype(np.uint8)
    rgba[..., 3] = 255
    return b64encode(np.ascontiguousarray(rgba).tobytes()).decode("ascii")


_TRUSTED_WS_EXACT_ORIGINS: frozenset[str] = frozenset({
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
})
_TRUSTED_WS_LOOPBACK_ORIGIN_RE = re.compile(
    r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$",
    re.IGNORECASE,
)


def _is_trusted_ws_origin(origin: str) -> bool:
    candidate = origin.strip()
    if not candidate:
        return False
    if candidate.lower() in _TRUSTED_WS_EXACT_ORIGINS:
        return True
    return bool(_TRUSTED_WS_LOOPBACK_ORIGIN_RE.fullmatch(candidate))


def create_app(
    container: AppContainer | None = None,
    *,
    review_admin_token: str | None = None,
    require_admin_token: bool | None = None,
    web_dist: str | Path | None = None,
    update_checker: UpdateChecker | None = None,
    edition: Edition | None = None,
    server_mode: ServerMode | None = None,
) -> FastAPI:
    """Create a FastAPI application wired to an AppContainer."""
    deps = container or create_container(edition=edition, server_mode=server_mode)
    if container is not None and (edition is not None or server_mode is not None):
        deps.edition_policy = get_edition_policy(
            edition or deps.edition_policy.edition,
            server_mode=server_mode or deps.edition_policy.server_mode,
        )
        if deps.edition_policy.commercial_only_locked:
            deps.local_compute.model_manager.enforce_commercial_edition_lock()
            if deps.local_compute.vision_suite.cloud_bridge is not None:
                deps.local_compute.vision_suite.cloud_bridge.require_commercial_only = True
    edition_policy = deps.edition_policy
    checker = update_checker or UpdateChecker(edition=edition_policy.edition)
    admin_token = review_admin_token if review_admin_token is not None else os.getenv(
        "PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN",
    )
    admin_required = resolve_admin_token_requirement(require_admin_token, admin_token)
    default_web_dist = Path(__file__).resolve().parents[4] / "apps" / "desktop" / "dist"
    frontend = Path(web_dist or os.getenv("PORTRAIT_CRAFT_WEB_DIST", default_web_dist)).resolve()

    _READONLY_LOOPBACK_MEDIA_PATHS: frozenset[str] = frozenset({
        "/files/preview",
        "/api/culling/eye-crop",
        "/culling/eye-crop",
        "/api/presets/v2/migration/hald-clut",
        "/presets/v2/migration/hald-clut",
    })
    _PROJECT_COVER_MEDIA_RE = re.compile(r"^/projects/[A-Za-z0-9_-]{1,64}/cover$")
    _SAFE_MOBILE_SEG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
    _mobile_gw_cache: dict[str, Any] = {"mtime_ns": -1, "token": ""}

    def _is_readonly_loopback_media_path(path: str) -> bool:
        return path in _READONLY_LOOPBACK_MEDIA_PATHS or bool(_PROJECT_COVER_MEDIA_RE.fullmatch(path))

    def _load_mobile_gateway_token() -> str:
        base_dir = deps.data_dir or (
            Path(os.getenv("PORTRAIT_CRAFT_DATA_DIR", "").strip())
            if os.getenv("PORTRAIT_CRAFT_DATA_DIR", "").strip()
            else None
        )
        if base_dir is None:
            return ""
        cfg_file = Path(base_dir) / "mobile-p2p-host.json"
        try:
            st = cfg_file.stat()
        except OSError:
            return ""
        if st.st_mtime_ns == _mobile_gw_cache["mtime_ns"]:
            return str(_mobile_gw_cache["token"])
        try:
            import json as _json

            doc = _json.loads(cfg_file.read_text(encoding="utf-8"))
            tok = str(doc.get("accessToken") or "").strip() if isinstance(doc, dict) else ""
        except Exception:
            tok = ""
        _mobile_gw_cache["mtime_ns"] = st.st_mtime_ns
        _mobile_gw_cache["token"] = tok if 8 <= len(tok) <= 512 else ""
        return str(_mobile_gw_cache["token"])

    def _is_mobile_gateway_allowed_target(request: Request | WebSocket) -> bool:
        path = request.url.path
        if isinstance(request, WebSocket):
            return path.startswith("/ws/tether/") and bool(_SAFE_MOBILE_SEG_RE.fullmatch(path[len("/ws/tether/") :]))
        method = request.method.upper()
        if method == "GET":
            return path in {"/health", "/api/remote/node-info", "/api/remote/presets/v2"}
        if method == "POST":
            if path in {
                "/inspect",
                "/api/remote/upload",
                "/api/remote/upload/init",
                "/api/remote/preview-webp",
                "/api/remote/render-download",
                "/api/remote/tether/start",
                "/api/remote/projects/sync",
            }:
                return True
            if path.startswith("/api/remote/upload/") and path.endswith("/complete"):
                mid = path[len("/api/remote/upload/") : -len("/complete")]
                return bool(_SAFE_MOBILE_SEG_RE.fullmatch(mid))
            if path.startswith("/api/remote/projects/") and path.endswith("/ingest"):
                mid = path[len("/api/remote/projects/") : -len("/ingest")]
                return bool(_SAFE_MOBILE_SEG_RE.fullmatch(mid))
            return False
        if method == "PUT":
            if path.startswith("/api/remote/upload/") and path.endswith("/chunk"):
                mid = path[len("/api/remote/upload/") : -len("/chunk")]
                return bool(_SAFE_MOBILE_SEG_RE.fullmatch(mid))
            return False
        if method == "DELETE":
            if path.startswith("/api/remote/tether/sessions/"):
                mid = path[len("/api/remote/tether/sessions/") :]
                return bool(_SAFE_MOBILE_SEG_RE.fullmatch(mid))
            return False
        return False

    def _has_valid_admin_token(request: Request | WebSocket) -> bool:
        supplied = request.headers.get("X-Review-Admin-Token", "").strip()
        if not supplied:
            auth_header = request.headers.get("Authorization", "").strip()
            if auth_header.lower().startswith("bearer "):
                supplied = auth_header[7:].strip()
        if not supplied and isinstance(request, WebSocket):
            supplied = request.query_params.get("admin_token", "").strip()
        if (
            not supplied
            and isinstance(request, Request)
            and request.method == "GET"
            and _is_readonly_loopback_media_path(request.url.path)
            and request.client is not None
            and is_loopback_host(request.client.host)
        ):
            supplied = request.query_params.get("admin_token", "").strip()
        if admin_token and supplied and secrets.compare_digest(supplied, admin_token):
            return True
        # Embedded Tailscale (`portrait-craft-tsnet`) sidecar gateway compatibility:
        # Permits the persisted/rotated mobile pairing token ONLY from loopback, ONLY when
        # stamped `X-Portrait-Craft-Client: mobile-p2p`, and ONLY on mobile-scoped routes.
        if (
            supplied
            and request.client is not None
            and is_loopback_host(request.client.host)
            and request.headers.get("X-Portrait-Craft-Client", "").strip().lower() == "mobile-p2p"
            and _is_mobile_gateway_allowed_target(request)
        ):
            mobile_tok = _load_mobile_gateway_token()
            if mobile_tok and secrets.compare_digest(supplied, mobile_tok):
                return True
        return False

    def authorize_review_admin(request: Request | WebSocket) -> None:
        host = request.client.host if request.client else ""
        if is_loopback_host(host) and not admin_required:
            return
        if not _has_valid_admin_token(request):
            detail = (
                "Photographer administration requires X-Review-Admin-Token."
                if admin_required else
                "Photographer administration requires loopback or X-Review-Admin-Token."
            )
            raise HTTPException(status_code=403, detail=detail)

    def is_local_personal_request(request: Request) -> bool:
        origin = request.headers.get("Origin")
        return (
            request.client is not None
            and is_loopback_host(request.client.host)
            and is_loopback_host(request.url.hostname or "")
            and request.headers.get("X-Portrait-Craft-Client", "").strip().lower() != "mobile-p2p"
            and (origin is None or _is_trusted_ws_origin(origin))
        )

    async def authorize_review_websocket(websocket: WebSocket) -> bool:
        origin = websocket.headers.get("Origin")
        # Browser cross-site WebSocket hijacking defense: untrusted Origin headers
        # are never allowed to ride loopback trust without an explicit valid admin token.
        if (
            origin is not None
            and not _is_trusted_ws_origin(origin)
            and not _has_valid_admin_token(websocket)
        ):
            await websocket.close(code=1008)
            return False
        try:
            authorize_review_admin(websocket)
        except HTTPException:
            await websocket.close(code=1008)
            return False
        return True

    @contextlib.contextmanager
    def review_errors():
        try:
            yield
        except ReviewNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ReviewUnavailableError as exc:
            raise HTTPException(status_code=410, detail=str(exc)) from exc
        except ReviewSubmissionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @contextlib.contextmanager
    def project_errors():
        try:
            yield
        except WorkspaceConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ProjectNotFoundError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await deps.tether_manager.close()
            await deps.ftp_tether.stop()

    api = FastAPI(
        title="Portrait Craft API",
        version=__version__,
        description="Non-destructive AI-assisted portrait retouching studio API",
        lifespan=lifespan,
    )

    register_error_handlers(api)

    @api.middleware("http")
    async def protect_private_api(request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)
        path = request.url.path
        public_asset = request.method == "GET" and path.startswith("/assets/") and Path(
            path,
        ).suffix.lower() in {".js", ".css", ".map", ".woff", ".woff2", ".svg", ".png", ".webp", ".jpg", ".jpeg"}
        capability_frame = request.method == "GET" and (
            path.startswith("/api/preview/frame/") or path.startswith("/preview/frame/")
        )
        loopback_health = (
            request.method == "GET"
            and path in {"/health", "/api/health", "/edition", "/api/edition"}
            and request.client is not None
            and is_loopback_host(request.client.host)
        )
        if path.startswith("/collaboration/") or path.startswith("/public/shares/") or capability_frame or loopback_health or (
            request.method == "GET" and (path.startswith("/share/") or public_asset)
        ):
            return await call_next(request)
        try:
            authorize_review_admin(request)
        except HTTPException as exc:
            return await http_error(request, exc)
        if deps.license_enforcer.enforced and path not in {
            "/health",
            "/api/health",
            "/edition",
            "/api/edition",
            "/license/status",
            "/api/license/status",
            "/system/compliance",
            "/api/system/compliance",
        }:
            lic_check = deps.license_enforcer.check()
            if not lic_check.valid:
                return error_response(
                    request, 402, f"Commercial license validation failed: {lic_check.reason}",
                    "license.expired" if lic_check.reason == "license_expired" else "license.invalid",
                    license_reason=lic_check.reason,
                )
        return await call_next(request)

    # Register CORSMiddleware LAST so Starlette runs it as the outermost middleware (LIFO):
    # - Browser/Tauri WebView2 OPTIONS preflights for X-Review-Admin-Token are answered with 200 + CORS headers
    #   before reaching protect_private_api.
    # - Any 403/500 responses from inner middleware still receive proper Access-Control-Allow-Origin headers.
    api.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:1420",
            "http://127.0.0.1:1420",
            "http://localhost:1430",
            "http://127.0.0.1:1430",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Exported-Filename", "X-Compute-Provider", "Content-Disposition"],
    )

    api.state.container = deps
    api.state.edition_policy = edition_policy
    api.state.web_dist = frontend
    preview_frames = _PreviewFrameStore(max_entries=96)
    api.state.preview_frames = preview_frames
    import threading as _threading
    from collections import OrderedDict as _OrderedDict

    _meta_cache_lock = _threading.Lock()
    _exif_cache: _OrderedDict[tuple[str, int, int], tuple[dict[str, Any], dict[str, Any]]] = _OrderedDict()
    _before_frame_cache: _OrderedDict[tuple[Any, ...], str] = _OrderedDict()
    _semantic_frame_cache: _OrderedDict[str, str] = _OrderedDict()
    personal_beautygrpo_status = None
    if edition_policy.allow_personal_routes:
        from portrait_craft.api.personal_models import register_personal_model_routes

        personal_beautygrpo_status = register_personal_model_routes(
            api, deps, is_local=is_local_personal_request,
        )
    private_headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}

    def _ensure_remote_local_paths_allowed(
        *raw_paths: str | Path | None,
        require_asset: bool = False,
    ) -> None:
        """Enforce remote asset isolation when `asset_gateway.allow_local_paths` is False."""
        gw = deps.asset_gateway
        if gw is None or gw.allow_local_paths:
            return
        if require_asset:
            raise PathSecurityError(
                "Direct local_path access is disabled in remote server mode; supply `asset` (nas_path or object_key)."
            )
        managed_roots: list[Path] = [gw.root_dir, *gw._nas_mounts.values()]
        if deps.path_guard.read_roots:
            managed_roots.extend(deps.path_guard.read_roots)
        if deps.path_guard.write_roots:
            managed_roots.extend(deps.path_guard.write_roots)
        for raw in raw_paths:
            if raw is None:
                continue
            text = str(raw).strip()
            if not text:
                continue
            resolved = deps.path_guard.resolve_safe(text)
            if not any(resolved == root or resolved.is_relative_to(root) for root in managed_roots):
                raise PathSecurityError(
                    f"Direct local path '{text}' is outside managed server directories in remote mode."
                )

    @api.post("/images/fingerprints", response_model=list[SourceFingerprint])
    async def fingerprint_images(payload: FingerprintRequest, request: Request) -> list[SourceFingerprint]:
        authorize_review_admin(request)
        semaphore = asyncio.Semaphore(4)

        async def fingerprint(raw_path: str) -> SourceFingerprint:
            async with semaphore:
                _ensure_remote_local_paths_allowed(raw_path)
                source = deps.path_guard.validate_readable_path(
                    raw_path, must_exist=True, expect_dir=False,
                )
                if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    raise ValueError(f"Unsupported image format: {source.suffix}")
                size, digest = await file_fingerprint(source)
                return SourceFingerprint(
                    source_path=str(source), filename=source.name,
                    source_size_bytes=size, source_sha256=digest,
                )

        unique = {os.path.normcase(path): path for path in payload.paths}
        with project_errors():
            return await asyncio.gather(*(fingerprint(path) for path in unique.values()))

    @api.get("/projects", response_model=list[ProjectSummary])
    async def list_projects(
        request: Request,
        status: ProjectStatus | None = None,
        q: str | None = None,
        include_archived: bool = True,
    ) -> list[ProjectSummary]:
        authorize_review_admin(request)
        return deps.projects.list(status=status, q=q, include_archived=include_archived)

    @api.post("/projects", response_model=ProjectSummary, status_code=201)
    async def create_project(
        payload: ProjectCreateRequest,
        request: Request,
    ) -> ProjectSummary:
        authorize_review_admin(request)
        with project_errors():
            return await deps.projects.create_project(payload)

    @api.get("/projects/{project_id}", response_model=ProjectSummary)
    async def get_project(project_id: str, request: Request) -> ProjectSummary:
        authorize_review_admin(request)
        with project_errors():
            return deps.projects.get(project_id)

    @api.patch("/projects/{project_id}", response_model=ProjectSummary)
    async def update_project(
        project_id: str,
        payload: ProjectUpdateRequest,
        request: Request,
    ) -> ProjectSummary:
        authorize_review_admin(request)
        with project_errors():
            return await deps.projects.update_project(project_id, payload)

    @api.delete("/projects/{project_id}")
    async def delete_project(project_id: str, request: Request) -> dict[str, Any]:
        authorize_review_admin(request)
        with project_errors():
            return await deps.projects.delete_project(project_id)

    @api.get("/projects/{project_id}/cover")
    async def get_project_cover(
        project_id: str,
        request: Request,
        slot: int = Query(default=0, ge=0, le=2),
    ) -> FileResponse:
        authorize_review_admin(request)
        with project_errors():
            cover_path = deps.projects.get_cover_path(project_id, slot=slot)
        if cover_path is None:
            raise HTTPException(status_code=404, detail="Project cover thumbnail not available.")
        return FileResponse(
            cover_path,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-cache"},
        )

    @api.get("/projects/{project_id}/workspace", response_model=ProjectWorkspaceState)
    async def get_project_workspace(project_id: str, request: Request) -> ProjectWorkspaceState:
        authorize_review_admin(request)
        with project_errors():
            return await deps.projects.get_workspace(project_id)

    @api.put("/projects/{project_id}/workspace", response_model=ProjectWorkspaceState)
    async def save_project_workspace(
        project_id: str,
        payload: ProjectWorkspaceUpdateRequest,
        request: Request,
    ) -> ProjectWorkspaceState:
        authorize_review_admin(request)
        with project_errors():
            return await deps.projects.save_workspace(project_id, payload)

    @api.post("/projects/{project_id}/import", response_model=ProjectImportResult)
    async def import_project_sources(
        project_id: str,
        payload: ProjectImportRequest,
        request: Request,
    ) -> ProjectImportResult:
        authorize_review_admin(request)
        with project_errors():
            return await deps.projects.import_sources(project_id, payload)

    @api.post("/projects/{project_id}/relink", response_model=ProjectRelinkResult)
    async def relink_project_directory(
        project_id: str,
        payload: ProjectRelinkRequest,
        request: Request,
    ) -> ProjectRelinkResult:
        authorize_review_admin(request)
        with project_errors():
            return await deps.projects.relink_directory(project_id, payload)

    @api.post("/projects/snapshots", response_model=ProjectSnapshotCreated, status_code=201)
    async def create_project_snapshot(payload: ProjectVersionRequest, request: Request) -> ProjectSnapshotCreated:
        authorize_review_admin(request)
        with project_errors():
            return await deps.projects.create(payload)

    @api.post(
        "/projects/{project_id}/versions/{version_id}/restore",
        response_model=ProjectRestoreResult,
    )
    async def restore_project_snapshot(
        project_id: str, version_id: str, request: Request,
    ) -> ProjectRestoreResult:
        authorize_review_admin(request)
        with project_errors():
            return await deps.projects.restore(project_id, version_id)

    @api.post("/reviews", response_model=ReviewCreated, status_code=201)
    async def create_review(payload: ReviewCreateRequest, request: Request) -> ReviewCreated:
        authorize_review_admin(request)
        with review_errors():
            created = await deps.review_shares.create(payload)
        created.share_url = str(request.base_url).rstrip("/") + created.share_url
        return created

    @api.get("/reviews", response_model=list[ReviewAdminGallery])
    async def list_reviews(request: Request) -> list[ReviewAdminGallery]:
        authorize_review_admin(request)
        return deps.review_shares.list()

    @api.get("/reviews/{review_id}", response_model=ReviewAdminGallery)
    async def get_review(review_id: str, request: Request) -> ReviewAdminGallery:
        authorize_review_admin(request)
        with review_errors():
            return deps.review_shares.get(review_id)

    @api.post("/reviews/{review_id}/revoke", response_model=ReviewAdminGallery)
    async def revoke_review(review_id: str, request: Request) -> ReviewAdminGallery:
        authorize_review_admin(request)
        with review_errors():
            return await deps.review_shares.revoke(review_id)

    @api.post("/reviews/{review_id}/apply", response_model=ReviewApplyResult)
    async def apply_review(
        review_id: str, request: Request, payload: ReviewApplyRequest | None = None,
    ) -> ReviewApplyResult:
        authorize_review_admin(request)
        with review_errors():
            return deps.review_shares.apply(review_id, payload.client_id if payload else None)

    @api.get("/public/shares/{token}", response_model=ReviewPublicGallery)
    async def get_public_review(
        token: str,
        client_id: str | None = Query(default=None, pattern=CLIENT_ID_PATTERN),
    ) -> ReviewPublicGallery:
        with review_errors():
            return deps.review_shares.public(token, client_id)

    @api.post("/public/shares/{token}/responses", response_model=ReviewSubmission)
    async def submit_public_review(token: str, payload: ReviewSubmitRequest) -> ReviewSubmission:
        with review_errors():
            return await deps.review_shares.submit(token, payload)

    @api.get("/public/shares/{token}/images/{image_id}")
    async def get_public_review_image(token: str, image_id: str) -> Response:
        with review_errors():
            path = deps.review_shares.preview_path(token, image_id)
        return FileResponse(path, media_type="image/jpeg", headers=private_headers)

    @api.get("/share/{token}")
    async def get_share_page(token: str) -> Response:
        with review_errors():
            deps.review_shares.public(token)
        index = Path(api.state.web_dist).resolve() / "index.html"
        if not index.is_file():
            raise HTTPException(
                status_code=503,
                detail="Build apps/desktop before opening this client-selection link.",
            )
        return FileResponse(index, media_type="text/html", headers={
            **private_headers, "Referrer-Policy": "no-referrer",
        })

    @api.get("/edition")
    @api.get("/api/edition")
    async def get_edition_info() -> dict[str, Any]:
        return {
            "edition": edition_policy.edition,
            "locked_by_build": edition_policy.locked_by_build,
            "server_mode": edition_policy.server_mode,
            "version": __version__,
            "policy": edition_policy.model_dump(mode="json"),
        }

    @api.get("/license/status")
    @api.get("/api/license/status")
    async def get_license_status() -> dict[str, Any]:
        return deps.license_enforcer.public_status()

    @api.get("/system/scheduler")
    @api.get("/api/system/scheduler")
    async def get_scheduler_status() -> dict[str, Any]:
        return deps.gpu_scheduler.stats()

    @api.get("/api/assets/mounts")
    async def list_asset_nas_mounts() -> dict[str, Any]:
        if deps.asset_gateway is None:
            return {"mounts": []}
        return {"mounts": deps.asset_gateway.list_nas_mounts()}

    @api.post("/api/assets/upload/init", response_model=AssetUploadInitResponse)
    async def init_asset_upload(payload: AssetUploadInitRequest) -> AssetUploadInitResponse:
        if deps.asset_gateway is None:
            raise HTTPException(status_code=503, detail="Asset gateway is not initialized.")
        try:
            return deps.asset_gateway.init_upload(payload)
        except AssetGatewayError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.put("/api/assets/upload/{upload_id}/chunk")
    async def upload_asset_chunk(
        upload_id: str,
        request: Request,
        chunk_index: Annotated[int, Query(ge=0)],
    ) -> dict[str, Any]:
        if deps.asset_gateway is None:
            raise HTTPException(status_code=503, detail="Asset gateway is not initialized.")
        body = await request.body()
        try:
            return deps.asset_gateway.write_chunk(upload_id, chunk_index, body)
        except AssetNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except AssetGatewayError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/assets/upload/{upload_id}/complete", response_model=AssetUploadCompleteResponse)
    async def complete_asset_upload(
        upload_id: str,
        payload: AssetUploadCompleteRequest | None = None,
    ) -> AssetUploadCompleteResponse:
        if deps.asset_gateway is None:
            raise HTTPException(status_code=503, detail="Asset gateway is not initialized.")
        try:
            return deps.asset_gateway.complete_upload(upload_id, payload)
        except AssetNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except AssetGatewayError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/api/assets/{asset_id}/meta")
    async def get_asset_meta(
        asset_id: str,
        variant: Annotated[AssetVariant, Query()] = "original",
    ) -> dict[str, Any]:
        if deps.asset_gateway is None:
            raise HTTPException(status_code=503, detail="Asset gateway is not initialized.")
        try:
            record = deps.asset_gateway.get_record(asset_id, variant)
        except AssetGatewayError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="Asset not found.")
        return record.model_dump(mode="json")

    @api.get("/health")
    @api.get("/api/health")
    async def health(fast: bool = False) -> dict[str, Any]:
        if fast:
            rawpy_info, lightcraft_info, local_compute = await asyncio.gather(
                deps.raw_decoder.doctor(),
                deps.lightcraft.doctor(),
                deps.local_compute.healthcheck(),
            )
            photocraft_info: dict[str, Any] = {
                "tool": "photocraft",
                "available": deps.photocraft.discover_cli() is not None,
                "status": "deferred",
                "version": None,
            }
            darktable_info: dict[str, Any] = {
                "tool": "darktable",
                "available": deps.darktable.discover_cli() is not None,
                "status": "deferred",
                "version": None,
            }
            cloud_compute: dict[str, Any] = {
                "provider": deps.cloud_compute.name,
                "mode": deps.cloud_compute.mode.value,
                "configured": deps.cloud_compute.is_configured,
                "enabled": deps.cloud_compute.enabled,
                "status": "deferred" if deps.cloud_compute.is_configured else "unconfigured",
            }
        else:
            async def _bounded_cloud_health() -> dict[str, Any]:
                try:
                    return await asyncio.wait_for(deps.cloud_compute.healthcheck(), timeout=2.5)
                except TimeoutError:
                    return {
                        "provider": deps.cloud_compute.name,
                        "mode": deps.cloud_compute.mode.value,
                        "configured": deps.cloud_compute.is_configured,
                        "enabled": deps.cloud_compute.enabled,
                        "status": "timeout",
                        "error": "Cloud compute healthcheck timed out",
                    }

            (
                photocraft_info,
                darktable_info,
                rawpy_info,
                lightcraft_info,
                local_compute,
                cloud_compute,
            ) = await asyncio.gather(
                deps.photocraft.doctor(),
                deps.darktable.doctor(),
                deps.raw_decoder.doctor(),
                deps.lightcraft.doctor(),
                deps.local_compute.healthcheck(),
                _bounded_cloud_health(),
            )
        return {
            "status": "ok",
            "version": __version__,
            "edition": edition_policy.edition,
            "server_mode": edition_policy.server_mode,
            "commercial_only_locked": edition_policy.commercial_only_locked,
            "tools": {
                "photocraft": photocraft_info,
                "darktable": darktable_info,
                "rawpy": rawpy_info,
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

    @api.get("/system/acceleration")
    @api.get("/api/system/acceleration")
    async def get_system_acceleration() -> dict[str, Any]:
        mgr = deps.local_compute.model_manager
        if mgr.snapshot.gpu.vendor == "apple":
            # The chip, tier and budget are fixed until settings change. A poll
            # must not reconfigure the pool or block the preview event loop.
            return await asyncio.to_thread(mgr.acceleration_status)
        mgr.refresh_hardware()
        return mgr.acceleration_status()

    @api.post("/system/acceleration")
    @api.post("/api/system/acceleration")
    async def update_system_acceleration(payload: AccelerationConfigRequest) -> dict[str, Any]:
        if edition_policy.commercial_only_locked and payload.commercial_only is False:
            raise HTTPException(
                status_code=403,
                detail="Commercial edition locks commercial_only=True; non-commercial weights cannot be unlocked.",
            )
        try:
            deps.local_compute.model_manager.set_runtime_config(
                tier_override=payload.tier_override,
                model_preference=payload.model_preference,
                execution_mode=payload.execution_mode,
                slot_overrides=payload.slot_overrides,
                clear_slot_overrides=payload.clear_slot_overrides,
                download_mirror=payload.download_mirror,
                commercial_only=payload.commercial_only,
            )
            deps.pipeline.clear_preview_cache()
            return deps.local_compute.model_manager.acceleration_status()
        except ModelSecurityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/system/acceleration/unload")
    @api.post("/api/system/acceleration/unload")
    async def unload_vram_models(payload: UnloadModelRequest | None = None) -> dict[str, Any]:
        mgr = deps.local_compute.model_manager
        if payload and payload.model_id:
            unloaded = 1 if mgr.pool.unload(payload.model_id) else 0
        else:
            unloaded = mgr.pool.unload_all()
        return {
            "unloaded": unloaded,
            "pool": mgr.pool.status().model_dump(mode="json"),
        }

    def _require_local_cloud_admin(request: Request) -> None:
        if not is_local_personal_request(request):
            raise HTTPException(
                status_code=403,
                detail="云算力节点配置与连通性探测仅限本机桌面端操作。",
            )

    @api.get("/system/cloud-compute")
    @api.get("/api/system/cloud-compute")
    async def get_cloud_compute_config(request: Request, response: Response) -> dict[str, Any]:
        _require_local_cloud_admin(request)
        response.headers["Cache-Control"] = "no-store"
        return deps.cloud_compute.public_status()

    @api.put("/system/cloud-compute")
    @api.put("/api/system/cloud-compute")
    async def update_cloud_compute_config(
        payload: CloudComputeConfigRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        _require_local_cloud_admin(request)
        response.headers["Cache-Control"] = "no-store"
        prev_url = deps.cloud_compute.base_url
        try:
            updated = deps.cloud_compute.configure(
                enabled=payload.enabled,
                provider_kind=payload.provider_kind,
                base_url=payload.base_url,
                token=payload.token,
                clear_token=payload.clear_token,
                timeout_seconds=payload.timeout_seconds,
                fallback_to_local=payload.fallback_to_local,
            )
            if deps.local_compute.vision_suite.cloud_bridge is not None:
                deps.local_compute.vision_suite.cloud_bridge.reset_cooldown()
            deps.pipeline.clear_preview_cache()
            if not deps.cloud_compute.is_configured or deps.cloud_compute.base_url != prev_url:
                deps.local_compute.model_manager.refresh_hardware(cloud_vram_total_mb=0)
            return updated
        except CloudEndpointValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/system/cloud-compute/test")
    @api.post("/api/system/cloud-compute/test")
    async def test_cloud_compute_connection(
        payload: CloudComputeTestRequest | None,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        _require_local_cloud_admin(request)
        response.headers["Cache-Control"] = "no-store"
        try:
            tested_url = (
                validate_cloud_endpoint_url(payload.base_url)
                if payload is not None and payload.base_url is not None
                else None
            )
            result = await deps.cloud_compute.test_connection(
                base_url=payload.base_url if payload else None,
                token=payload.token if payload else None,
                timeout_seconds=payload.timeout_seconds if payload else 15.0,
            )
            testing_saved = tested_url is None or tested_url == deps.cloud_compute.base_url
            if result.get("ok") and deps.cloud_compute.is_configured and testing_saved:
                remote = result.get("remote") or {}
                vram_mb = remote.get("vram_total_mb")
                if isinstance(vram_mb, int) and vram_mb > 0:
                    deps.local_compute.model_manager.refresh_hardware(cloud_vram_total_mb=vram_mb)
            return {**result, **cloud_error(request, response)} if result.get("error") else result
        except CloudEndpointValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/system/cloud-compute/capabilities")
    @api.get("/api/system/cloud-compute/capabilities")
    async def get_cloud_compute_capabilities(
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        _require_local_cloud_admin(request)
        response.headers["Cache-Control"] = "no-store"
        result = await deps.cloud_compute.fetch_capabilities()
        if result.get("ok"):
            gpu_info = (result.get("capabilities") or {}).get("gpu") or {}
            vram_mb = gpu_info.get("vram_total_mb")
            if isinstance(vram_mb, int) and vram_mb > 0:
                deps.local_compute.model_manager.refresh_hardware(cloud_vram_total_mb=vram_mb)
        return {**result, **cloud_error(request, response)} if result.get("error") else result

    @api.get("/system/compliance")
    @api.get("/api/system/compliance")
    async def get_system_compliance() -> dict[str, Any]:
        from portrait_craft.retouch.foundation_vision import builtin_micro_models_audit

        mgr = deps.local_compute.model_manager
        audit = mgr.compliance_audit()
        foundation = get_foundation_models_status(models_dir=mgr.models_dir)
        micro_audit = builtin_micro_models_audit(
            models_dir=mgr.models_dir,
            strict_commercial_provenance=not edition_policy.allow_fivek_micro_models,
        )
        return {
            "edition": edition_policy.edition,
            "locked_by_build": edition_policy.locked_by_build,
            "server_mode": edition_policy.server_mode,
            "manifest_version": mgr.catalog.version,
            "commercial_only": mgr.config.commercial_only,
            "commercial_only_locked": edition_policy.commercial_only_locked,
            "overall_commercial_compliant": bool(
                audit.get("active_policy_compliant")
                and micro_audit.get("commercial_provenance_compliant")
            ),
            "audit": audit,
            "foundation_models": foundation,
            "builtin_micro_models": micro_audit,
            "notice_file": "backend/src/portrait_craft/models/NOTICE.md",
            "third_party_licenses_file": "THIRD_PARTY_LICENSES.md",
        }

    @api.get("/system/update-check", response_model=UpdateCheckResult)
    @api.get("/api/system/update-check", response_model=UpdateCheckResult)
    async def system_update_check(
        request: Request,
        response: Response,
        force: bool = Query(default=False),
        # Omitted by the desktop client. Let UpdateChecker follow the installed
        # version's channel while still honoring an explicit stable-only check.
        include_prerelease: bool | None = Query(default=None),
    ) -> UpdateCheckResult:
        locale = accept_language(request.headers.get("accept-language"))
        response.headers["Content-Language"] = locale
        response.headers.add_vary_header("Accept-Language")
        return await checker.check(force=force, include_prerelease=include_prerelease, locale=locale)

    @api.get("/models/foundation")
    @api.get("/api/models/foundation")
    async def list_foundation_models() -> dict[str, Any]:
        return get_foundation_models_status(
            models_dir=deps.local_compute.model_manager.models_dir,
        )

    @api.post("/models/install-foundation")
    @api.post("/api/models/install-foundation")
    async def install_foundation_models_endpoint(force: bool = Query(default=False)) -> dict[str, Any]:
        try:
            result = await install_foundation_models(
                target_dir=deps.local_compute.model_manager.models_dir,
                force=force,
            )
            deps.pipeline.clear_preview_cache()
            return result
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"基础模型下载失败：{exc}") from exc

    @api.get("/models")
    @api.get("/api/models")
    def list_ai_models(request: Request) -> dict[str, Any]:
        mgr = deps.local_compute.model_manager
        response = {
            "models": mgr.list_models_status(),
            "acceleration": mgr.acceleration_status(),
        }
        if (
            edition_policy.allow_personal_routes
            and personal_beautygrpo_status is not None
            and is_local_personal_request(request)
        ):
            response["personal_beautygrpo"] = personal_beautygrpo_status().model_dump(mode="json")
        return response

    @api.post("/models/download", status_code=202)
    @api.post("/api/models/download", status_code=202)
    async def download_ai_model(payload: ModelDownloadRequest) -> dict[str, Any]:
        try:
            progress = deps.local_compute.model_manager.start_download_task(
                payload.model_id,
                force=payload.force,
                on_installed=deps.pipeline.clear_preview_cache,
            )
            return progress.model_dump(mode="json")
        except ModelSecurityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/models/install-recommended", status_code=202)
    @api.post("/api/models/install-recommended", status_code=202)
    async def install_recommended_ai_pack(
        payload: InstallRecommendedPackRequest | None = None,
    ) -> dict[str, Any]:
        if edition_policy.commercial_only_locked and payload is not None and payload.commercial_only is False:
            raise HTTPException(
                status_code=403,
                detail="Commercial edition locks commercial_only=True; cannot install non-commercial pack.",
            )
        try:
            tasks = deps.local_compute.model_manager.install_recommended_pack(
                payload.tier if payload else None,
                commercial_only=payload.commercial_only if payload else None,
                include_heavy_generative=payload.include_heavy_generative if payload else False,
                on_installed=deps.pipeline.clear_preview_cache,
            )
            return {"tasks": [item.model_dump(mode="json") for item in tasks]}
        except ModelSecurityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/models/cancel")
    @api.post("/api/models/cancel")
    async def cancel_ai_model_downloads(
        payload: CancelDownloadRequest | None = None,
    ) -> dict[str, Any]:
        mgr = deps.local_compute.model_manager
        try:
            if payload and payload.model_id:
                res = mgr.cancel_download(payload.model_id)
                tasks = [res] if res is not None else []
            else:
                tasks = mgr.cancel_all_downloads()
            return {
                "cancelled": [item.model_id for item in tasks if item.status == "cancelled"],
                "tasks": [item.model_dump(mode="json") for item in tasks],
            }
        except ModelSecurityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/models/{model_id}/verify")
    @api.post("/api/models/{model_id}/verify")
    async def verify_ai_model(model_id: str) -> dict[str, Any]:
        try:
            return deps.local_compute.model_manager.verify_model(model_id)
        except ModelSecurityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.delete("/models/{model_id}")
    @api.delete("/api/models/{model_id}")
    async def delete_ai_model(model_id: str) -> dict[str, Any]:
        try:
            res = deps.local_compute.model_manager.delete_model(model_id)
            deps.pipeline.clear_preview_cache()
            return res
        except ModelSecurityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/edit/precompute")
    @api.post("/api/edit/precompute")
    async def precompute_edit_maps(payload: PrecomputeRequest) -> dict[str, Any]:
        try:
            if payload.asset is not None and deps.asset_gateway is not None:
                source = deps.asset_gateway.resolve_to_local_path(payload.asset)
            else:
                _ensure_remote_local_paths_allowed(payload.input_path, require_asset=True)
                if payload.input_path.strip():
                    source = deps.path_guard.validate_readable_path(
                        payload.input_path, must_exist=True, expect_dir=False,
                    )
                else:
                    raise ValueError("PrecomputeRequest requires either `input_path` or `asset`.")
            async with deps.gpu_scheduler.acquire(PriorityLevel.SINGLE_RENDER, label="edit_precompute"):
                entry = await deps.pipeline._get_or_build_preview_entry(source)
                import numpy as np

                arr = np.asarray(entry.view, dtype=np.uint8)
                sha = entry.source_sha256
                summary = await asyncio.to_thread(
                    deps.local_compute.vision_suite.precompute_image_assets,
                    arr,
                    entry.analyzed_faces,
                    source_sha256=sha,
                )
            return {
                "input_path": str(source),
                "precomputed": summary,
                "pool": deps.local_compute.model_manager.pool.status().model_dump(mode="json"),
            }
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/presets")
    async def get_presets() -> dict[str, Any]:
        return await deps.tools.list_presets()

    @api.get("/presets/v2")
    @api.get("/api/presets/v2")
    async def list_presets_v2(
        kind: Annotated[PresetKind | None, Query()] = None,
        category: Annotated[str | None, Query()] = None,
        source: Annotated[str | None, Query()] = None,
        tag: Annotated[str | None, Query()] = None,
        include_builtin: Annotated[bool, Query()] = True,
    ) -> dict[str, Any]:
        items = deps.preset_library.list(
            kind=kind,
            category=category,
            source=source,
            tag=tag,
            include_builtin=include_builtin,
        )
        return {
            "count": len(items),
            "library_root": str(deps.preset_library.root),
            "presets": [item.dump_public() for item in items],
        }

    @api.post("/presets/v2", status_code=201)
    @api.post("/api/presets/v2", status_code=201)
    async def create_preset_v2(payload: PresetV2CreateRequest) -> dict[str, Any]:
        try:
            created = deps.preset_library.create(payload)
            return created.dump_public()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/presets/v2/rescan")
    @api.post("/api/presets/v2/rescan")
    async def rescan_presets_v2() -> dict[str, Any]:
        deps.preset_library.rescan()
        items = deps.preset_library.list()
        return {
            "count": len(items),
            "library_root": str(deps.preset_library.root),
            "presets": [item.dump_public() for item in items],
        }

    @api.post("/presets/v2/migrate-legacy")
    @api.post("/api/presets/v2/migrate-legacy")
    async def migrate_legacy_presets_v2(payload: LegacyMigrationRequest) -> dict[str, Any]:
        return deps.preset_library.migrate_legacy_entries(payload.entries)

    @api.post("/presets/v2/export-pack")
    @api.post("/api/presets/v2/export-pack")
    async def export_preset_pack_v2(payload: PresetPackExportRequest) -> Response:
        try:
            archive = deps.preset_library.export_pack_zip(
                payload.preset_ids,
                pack_name=payload.pack_name,
            )
            safe_name = "".join(
                ch if ch.isalnum() or ch in ("-", "_") else "_"
                for ch in payload.pack_name
            ).strip("_") or "portrait-craft-pack"
            return Response(
                content=archive,
                media_type="application/zip",
                headers={
                    "Content-Disposition": f'attachment; filename="{safe_name}.pcpack.zip"'
                },
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/presets/v2/import-pack")
    @api.post("/api/presets/v2/import-pack")
    async def import_preset_pack_v2(request: Request) -> dict[str, Any]:
        raw_body = await request.body()
        if not raw_body:
            raise HTTPException(status_code=422, detail="Preset pack archive body is empty.")
        if len(raw_body) > MAX_PACK_ZIP_BYTES:
            raise HTTPException(status_code=413, detail="Preset pack exceeds the 32 MB limit.")
        try:
            return deps.preset_library.import_pack_zip(raw_body)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/presets/v2/import/formats")
    @api.get("/api/presets/v2/import/formats")
    async def list_supported_import_formats() -> dict[str, Any]:
        return {
            "extensions": list(SUPPORTED_EXTENSIONS),
            "max_batch_files": MAX_BATCH_FILES,
            "ecosystems": [
                {"id": "lightroom", "label": "Lightroom / ACR", "extensions": [".xmp", ".lrtemplate", ".dng"]},
                {"id": "photoshop", "label": "Photoshop", "extensions": [".acv", ".amp", ".cube", ".3dl"]},
                {"id": "davinci", "label": "DaVinci Resolve", "extensions": [".cube", ".3dl", ".look", ".drx"]},
                {"id": "capture_one", "label": "Capture One", "extensions": [".costyle", ".copreset"]},
                {"id": "portrait_craft", "label": "Portrait Craft", "extensions": [".pcpreset", ".json", ".zip"]},
            ],
        }

    @api.post("/presets/v2/import")
    @api.post("/api/presets/v2/import")
    async def import_commercial_presets_v2(
        files: Annotated[list[UploadFile], File(...)],
    ) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=422, detail="请至少选择一个待导入的预设文件。")
        if len(files) > MAX_BATCH_FILES:
            raise HTTPException(
                status_code=422,
                detail=f"单次批量导入最多支持 {MAX_BATCH_FILES} 个文件，请分批拖入。",
            )
        max_total_bytes = 96_000_000
        chunk_size = 262_144
        total_read = 0
        items: list[tuple[str, bytes]] = []
        for upload in files:
            chunks: list[bytes] = []
            try:
                while True:
                    chunk = await upload.read(chunk_size)
                    if not chunk:
                        break
                    total_read += len(chunk)
                    if total_read > max_total_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail="单次批量上传总大小超出 96 MB 限制，请分批导入。",
                        )
                    chunks.append(chunk)
            finally:
                await upload.close()
            items.append((upload.filename or "unnamed", b"".join(chunks)))

        registry = ImporterRegistry(deps.preset_library, deps.lut_library)
        try:
            result = await asyncio.to_thread(registry.import_batch, items)
            return result.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/presets/v2/share-code/encode")
    @api.post("/api/presets/v2/share-code/encode")
    async def encode_preset_share_code_v2(payload: ShareCodeEncodeRequest) -> dict[str, Any]:
        try:
            if payload.preset_id:
                preset = deps.preset_library.get(payload.preset_id)
                return build_community_publish_bundle(preset)
            if payload.preset is not None:
                code = encode_pc2_share_code(payload.preset)
                return {
                    "preset_id": None,
                    "preset_name": payload.preset.name,
                    "kind": payload.preset.kind,
                    "scopes": list(payload.preset.scopes),
                    "share_code": code,
                    "code_length": len(code),
                    "deep_link": build_deep_link_url(code),
                    "sanitized": True,
                }
            raise ValueError("请提供 preset_id 或 preset 对象。")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/presets/v2/share-code/decode")
    @api.post("/api/presets/v2/share-code/decode")
    async def decode_preset_share_code_v2(payload: CommunityInstallRequest) -> dict[str, Any]:
        try:
            preview = await deps.community_presets.preview_install(
                code=payload.code,
                url=payload.url,
                deep_link=payload.deep_link,
                expected_sha256=payload.expected_sha256,
            )
            return preview.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"拉取远程预设失败：{exc}") from exc

    @api.post("/presets/v2/community/install", status_code=201)
    @api.post("/api/presets/v2/community/install", status_code=201)
    async def install_community_preset_v2(payload: CommunityInstallRequest) -> dict[str, Any]:
        try:
            return await deps.community_presets.confirm_install(
                code=payload.code,
                url=payload.url,
                deep_link=payload.deep_link,
                expected_sha256=payload.expected_sha256,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"安装远程预设失败：{exc}") from exc

    @api.get("/presets/v2/community/catalog")
    @api.get("/api/presets/v2/community/catalog")
    async def get_community_preset_catalog(
        refresh: Annotated[bool, Query()] = False,
    ) -> dict[str, Any]:
        return await deps.community_presets.get_catalog(refresh=refresh)

    @api.get("/presets/v2/community/feeds")
    @api.get("/api/presets/v2/community/feeds")
    async def list_community_feeds() -> dict[str, Any]:
        feeds = deps.community_presets.list_feeds()
        return {"count": len(feeds), "feeds": [f.model_dump(mode="json") for f in feeds]}

    @api.post("/presets/v2/community/feeds", status_code=201)
    @api.post("/api/presets/v2/community/feeds", status_code=201)
    async def subscribe_community_feed(payload: CommunityFeedSubscribeRequest) -> dict[str, Any]:
        try:
            return await deps.community_presets.add_feed(payload.url, name=payload.name)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"无法订阅该预设源：{exc}") from exc

    @api.delete("/presets/v2/community/feeds/{feed_id}")
    @api.delete("/api/presets/v2/community/feeds/{feed_id}")
    async def unsubscribe_community_feed(feed_id: str) -> dict[str, Any]:
        try:
            deleted = deps.community_presets.remove_feed(feed_id)
            if not deleted:
                raise HTTPException(status_code=404, detail="未找到对应的订阅源。")
            return {"deleted": True, "id": feed_id}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def _read_upload_bounded(upload: UploadFile, max_bytes: int, label: str) -> bytes:
        chunks: list[bytes] = []
        total = 0
        try:
            while True:
                chunk = await upload.read(262_144)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"{label}超出 {max_bytes // 1_000_000} MB 安全大小限制。",
                    )
                chunks.append(chunk)
        finally:
            await upload.close()
        return b"".join(chunks)

    @api.get("/presets/v2/migration/hald-clut")
    @api.get("/api/presets/v2/migration/hald-clut")
    async def download_hald_clut_card(
        level: Annotated[int, Query(ge=6, le=8)] = 6,
        markers: Annotated[bool, Query()] = True,
    ) -> Response:
        if level not in (6, 8):
            raise HTTPException(status_code=422, detail="Hald CLUT level 仅支持 6（216×216）或 8（512×512）。")
        png_bytes = await asyncio.to_thread(
            generate_hald_clut_png,
            level=level,  # type: ignore[arg-type]
            with_markers=markers,
        )
        filename = f"portrait-craft-hald-clut-L{level}.png"
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @api.post("/presets/v2/migration/hald-clut/extract")
    @api.post("/api/presets/v2/migration/hald-clut/extract")
    async def extract_hald_clut_preset(
        file: Annotated[UploadFile, File(...)],
        name: Annotated[str, Form()] = "色卡克隆调色",
        target_size: Annotated[int, Form()] = 33,
        decompose_whitebox: Annotated[bool, Form()] = True,
        keep_residual_lut: Annotated[bool, Form()] = True,
        save: Annotated[bool, Form()] = True,
    ) -> dict[str, Any]:
        raw_bytes = await _read_upload_bounded(file, 32_000_000, "色卡图片")
        clean_name = name.strip()[:60] or "色卡克隆调色"
        try:
            extracted = await asyncio.to_thread(
                extract_lut_from_hald_image,
                raw_bytes,
                target_size=target_size,
                title=clean_name,
            )
            decomposed = (
                await asyncio.to_thread(decompose_lut_to_whitebox, extracted.lut)
                if decompose_whitebox
                else None
            )

            lut_asset_id: str | None = None
            scopes = list(decomposed.scopes) if decomposed else ["scene.lut"]
            adjustments: dict[str, Any] = dict(decomposed.adjustments) if decomposed else {}
            lut_bundle: PresetLutBundle | None = None

            if not decompose_whitebox:
                asset = deps.lut_library.import_cube(extracted.cube_text, name=clean_name)
                lut_asset_id = asset.id
                adjustments["lut"] = {"asset_id": asset.id, "strength": 1.0}
                lut_bundle = PresetLutBundle(asset_id=asset.id, name=asset.name, strength=1.0)
            elif keep_residual_lut and decomposed is not None:
                res_asset = deps.lut_library.import_cube(
                    decomposed.residual_cube_text,
                    name=f"{clean_name} 残差",
                )
                lut_asset_id = res_asset.id
                if "scene.lut" not in scopes:
                    scopes.append("scene.lut")
                adjustments["lut"] = {"asset_id": res_asset.id, "strength": 1.0}
                lut_bundle = PresetLutBundle(asset_id=res_asset.id, name=res_asset.name, strength=1.0)

            fidelity_note = (
                f"Hald CLUT L{extracted.detected_level} 白盒拆解"
                f"（组合 ΔE2000={decomposed.combined_delta_e:.2f} / 白盒 ΔE2000={decomposed.whitebox_delta_e:.2f}）"
                if decomposed
                else f"Hald CLUT L{extracted.detected_level} 1:1 克隆（{extracted.lut.size}³ 3D LUT）"
            )
            req = PresetV2CreateRequest(
                kind="scene",
                name=clean_name,
                category="色卡克隆迁移",
                tags=["色卡克隆", "像素蛋糕迁移", "白盒拆解" if decompose_whitebox else "3D LUT"],
                description=fidelity_note + "，套用后右侧滑块可随时手工微调。",
                origin=PresetOrigin(
                    source="hald_clut",
                    fidelity_note=fidelity_note[:200],
                    source_filename=(file.filename or "hald.png")[:160],
                ),
                scopes=scopes,  # type: ignore[arg-type]
                payload=PresetPayload(strengths={}, adjustments=adjustments, lut_bundle=lut_bundle),
            )
            saved_preset = deps.preset_library.create(req).dump_public() if save else None
            return {
                "saved": save,
                "preset": saved_preset,
                "draft_preset": req.model_dump(mode="json"),
                "lut_asset_id": lut_asset_id,
                "detected_level": extracted.detected_level,
                "marker_detected": extracted.marker_detected,
                "compression_noise": extracted.compression_noise,
                "warnings": extracted.warnings,
                "decomposition": (
                    {
                        "whitebox_delta_e": decomposed.whitebox_delta_e,
                        "whitebox_r2": decomposed.whitebox_r2,
                        "combined_delta_e": decomposed.combined_delta_e,
                        "combined_r2": decomposed.combined_r2,
                        "residual_energy": decomposed.residual_energy,
                        "mapped_summary": decomposed.mapped_summary,
                    }
                    if decomposed
                    else None
                ),
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/presets/v2/migration/decompose-lut")
    @api.post("/api/presets/v2/migration/decompose-lut")
    async def decompose_existing_lut_endpoint(payload: LutDecomposeRequest) -> dict[str, Any]:
        try:
            lut = deps.lut_library.get(payload.asset_id)
            decomposed = await asyncio.to_thread(decompose_lut_to_whitebox, lut)
            clean_name = (payload.name or "").strip()[:60] or f"{lut.title or 'LUT'} · 白盒拆解"
            scopes = list(decomposed.scopes)
            adjustments = dict(decomposed.adjustments)
            lut_bundle: PresetLutBundle | None = None
            residual_asset_id: str | None = None

            if payload.keep_residual_lut:
                res_asset = deps.lut_library.import_cube(
                    decomposed.residual_cube_text,
                    name=f"{clean_name} 残差",
                )
                residual_asset_id = res_asset.id
                if "scene.lut" not in scopes:
                    scopes.append("scene.lut")
                adjustments["lut"] = {"asset_id": res_asset.id, "strength": 1.0}
                lut_bundle = PresetLutBundle(asset_id=res_asset.id, name=res_asset.name, strength=1.0)

            fidelity_note = (
                f"3D LUT 白盒拆解：白盒 ΔE2000={decomposed.whitebox_delta_e:.2f} (R²={decomposed.whitebox_r2:.3f}) · "
                f"白盒+轻残差 ΔE2000={decomposed.combined_delta_e:.2f} (R²={decomposed.combined_r2:.3f})"
            )
            req = PresetV2CreateRequest(
                kind="scene",
                name=clean_name,
                category="LUT 白盒拆解",
                tags=["白盒拆解", "可微调LUT", "场景色彩"],
                description=fidelity_note,
                origin=PresetOrigin(source="davinci_lut", fidelity_note=fidelity_note[:200]),
                scopes=scopes,  # type: ignore[arg-type]
                payload=PresetPayload(strengths={}, adjustments=adjustments, lut_bundle=lut_bundle),
            )
            saved_preset = deps.preset_library.create(req).dump_public() if payload.save else None
            return {
                "saved": payload.save,
                "preset": saved_preset,
                "draft_preset": req.model_dump(mode="json"),
                "residual_lut_asset_id": residual_asset_id,
                "decomposition": {
                    "whitebox_delta_e": decomposed.whitebox_delta_e,
                    "whitebox_r2": decomposed.whitebox_r2,
                    "combined_delta_e": decomposed.combined_delta_e,
                    "combined_r2": decomposed.combined_r2,
                    "residual_energy": decomposed.residual_energy,
                    "mapped_summary": decomposed.mapped_summary,
                },
            }
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/presets/v2/migration/pair-infer")
    @api.post("/api/presets/v2/migration/pair-infer")
    async def pair_infer_presets_endpoint(
        before: Annotated[UploadFile, File(...)],
        after: Annotated[UploadFile, File(...)],
        mode: Annotated[PairInferMode, Form()] = "both",
        child_safe: Annotated[bool, Form()] = False,
        name_prefix: Annotated[str, Form()] = "像素蛋糕反推",
        save: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        before_bytes = await _read_upload_bounded(before, 32_000_000, "原图")
        after_bytes = await _read_upload_bounded(after, 32_000_000, "成片")
        try:
            result = await asyncio.to_thread(
                infer_presets_from_image_pair,
                before_bytes,
                after_bytes,
                face_analyzer=deps.local_compute.engine.face_analyzer,
                mode=mode,
                child_safe=child_safe,
                name_prefix=name_prefix.strip() or "像素蛋糕反推",
            )
            saved_portrait = (
                deps.preset_library.create(result.portrait_request).dump_public()
                if (save and result.portrait_request is not None)
                else None
            )
            saved_scene = (
                deps.preset_library.create(result.scene_request).dump_public()
                if (save and result.scene_request is not None)
                else None
            )
            return {
                "saved": save,
                "face_detected_before": result.face_detected_before,
                "face_detected_after": result.face_detected_after,
                "portrait_preset": saved_portrait,
                "scene_preset": saved_scene,
                "portrait_draft": result.portrait_request.model_dump(mode="json") if result.portrait_request else None,
                "scene_draft": result.scene_request.model_dump(mode="json") if result.scene_request else None,
                "metrics": result.metrics,
                "warnings": result.warnings,
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/presets/v2/migration/panel-parse")
    @api.post("/api/presets/v2/migration/panel-parse")
    async def parse_commercial_panel_endpoint(
        screenshot: Annotated[UploadFile | None, File()] = None,
        recipe_text: Annotated[str, Form()] = "",
        software: Annotated[SoftwareProfile, Form()] = "pixcake",
        child_safe: Annotated[bool, Form()] = False,
        preset_name: Annotated[str, Form()] = "像素蛋糕参数迁移",
        save: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        img_bytes = (
            await _read_upload_bounded(screenshot, 20_000_000, "参数面板截图")
            if screenshot is not None
            else None
        )
        try:
            parsed = await asyncio.to_thread(
                parse_commercial_panel,
                screenshot_bytes=img_bytes,
                recipe_text=recipe_text,
                software=software,
                child_safe=child_safe,
                preset_name=preset_name,
            )
            saved_preset = (
                deps.preset_library.create(parsed.draft_preset).dump_public()
                if (save and parsed.draft_preset is not None)
                else None
            )
            return {
                **parsed.model_dump(mode="json"),
                "saved": save,
                "preset": saved_preset,
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/presets/v2/migration/param-map")
    @api.get("/api/presets/v2/migration/param-map")
    async def get_commercial_param_map() -> dict[str, Any]:
        return load_param_map()

    @api.post("/presets/v2/thumbnails")
    @api.post("/api/presets/v2/thumbnails")
    async def preset_thumbnails_v2(payload: PresetV2ThumbnailsRequest) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path)
            lookup = deps.preset_library.all_by_id()
            configs = []
            cache_tokens: list[str] = []
            for pid in payload.preset_ids:
                item = lookup.get(pid)
                if item is None:
                    raise FileNotFoundError(f"Preset '{pid}' not found.")
                configs.append(resolve_preset_v2_to_config(item, preset_lookup=lookup))
                cache_tokens.append(f"{item.id}@{item.updated_at}")
            source, thumbnails = await deps.pipeline.render_preset_configs_thumbnails(
                payload.input_path,
                configs,
                max_edge=payload.max_edge,
                cache_tokens=tuple(cache_tokens),
            )
            return {"input_path": str(source), "thumbnails": thumbnails}
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/presets/v2/{preset_id:path}")
    @api.get("/api/presets/v2/{preset_id:path}")
    async def get_preset_v2(preset_id: str) -> dict[str, Any]:
        try:
            return deps.preset_library.get(preset_id).dump_public()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.put("/presets/v2/{preset_id:path}")
    @api.put("/api/presets/v2/{preset_id:path}")
    async def update_preset_v2(
        preset_id: str,
        payload: PresetV2UpdateRequest,
    ) -> dict[str, Any]:
        try:
            return deps.preset_library.update(preset_id, payload).dump_public()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.delete("/presets/v2/{preset_id:path}")
    @api.delete("/api/presets/v2/{preset_id:path}")
    async def delete_preset_v2(preset_id: str) -> dict[str, Any]:
        try:
            deleted = deps.preset_library.delete(preset_id)
            if not deleted:
                raise HTTPException(status_code=404, detail=f"Preset '{preset_id}' not found.")
            return {"deleted": True, "id": preset_id}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/presets/thumbnails")
    @api.post("/api/presets/thumbnails")
    async def preset_thumbnails(payload: PresetThumbnailsRequest) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path)
            source, thumbnails = await deps.pipeline.render_preset_thumbnails(
                payload.input_path,
                payload.presets,
                max_edge=payload.max_edge,
            )
            return {"input_path": str(source), "thumbnails": thumbnails}
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/session/identities")
    @api.post("/api/session/identities")
    async def session_identities(payload: SessionIdentitiesRequest) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(*payload.paths)
            return await deps.pipeline.inspect_session_identities(
                payload.paths,
                similarity_threshold=payload.similarity_threshold,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/edit/semantic-mask")
    async def edit_preview_semantic_mask(request: PreviewSemanticMaskRequest) -> dict[str, str | None]:
        try:
            _ensure_remote_local_paths_allowed(request.input_path)
            preset = resolve_preset(
                request.preset, request.strength_overrides,
                adjustments=request.adjustments, face_edits=request.face_edits,
            )
            mask = await deps.pipeline.render_preview_semantic_mask(
                request.input_path, preset, request.semantic_mask_key,
            )
            return {"semantic_mask": mask}
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/preview/frame/{frame_id}")
    @api.get("/api/preview/frame/{frame_id}")
    async def get_preview_frame(frame_id: str) -> Response:
        hit = preview_frames.get(frame_id)
        if hit is None:
            raise HTTPException(status_code=404, detail="Preview frame expired or not found.")
        blob, media_type = hit
        return Response(
            content=blob,
            media_type=media_type,
            headers={
                "Cache-Control": "private, max-age=300, immutable",
                "Vary": "Origin",
                "X-Content-Type-Options": "nosniff",
            },
        )

    def _resolve_preview_input(request: PreviewSourceRequest) -> str | Path:
        if request.asset is not None and deps.asset_gateway is not None:
            resolved_input: str | Path = deps.asset_gateway.resolve_to_local_path(request.asset)
        else:
            _ensure_remote_local_paths_allowed(request.input_path, require_asset=True)
            resolved_input = request.input_path
        if request.color_match is not None and request.color_match.reference_path.strip():
            _ensure_remote_local_paths_allowed(request.color_match.reference_path)
        return resolved_input

    @api.post("/edit/sample-local-color")
    @api.post("/api/edit/sample-local-color")
    async def sample_local_color(request: SampleLocalColorRequest) -> dict[str, tuple[float, float, float]]:
        try:
            source = _resolve_preview_input(request)
            preset = resolve_preset(
                request.preset,
                request.strength_overrides,
                adjustments=request.adjustments,
                face_edits=request.face_edits,
            )
            async with deps.gpu_scheduler.acquire(PriorityLevel.INTERACTIVE_PREVIEW, label="sample_local_color"):
                rgb = await deps.pipeline.sample_local_color(
                    source, preset, request.local_mask_layer_id, request.point,
                    full_resolution_roi=request.full_resolution_roi,
                )
            return {"target_rgb": rgb}
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/edit/preview")
    @api.post("/api/edit/preview")
    async def edit_preview(
        request: EditPreviewRequest,
        connection: Request,
        include_semantic_mask: bool = True,
        include_clothing_mask: bool = False,
        delivery: Literal["inline", "url"] = "inline",
    ) -> dict[str, Any]:
        try:
            preset = resolve_preset(
                request.preset,
                request.strength_overrides,
                adjustments=request.adjustments,
                face_edits=request.face_edits,
            )
            if request.untrimmed_framing:
                preset = preset.model_copy(
                    update={
                        "adjustments": preset.adjustments.model_copy(
                            update={
                                "framing": preset.adjustments.framing.model_copy(
                                    update={"crop_box": None, "aspect_ratio": "free"}
                                )
                            }
                        )
                    }
                )
            resolved_input = _resolve_preview_input(request)
            color_luts: list[CubeLUT] = []
            color_masks: list[Image.Image] = []

            async def wait_for_disconnect() -> None:
                # FastAPI has consumed the JSON body. A viewport pan or a new
                # slider value can close this request before the GPU is free.
                while (await connection.receive())["type"] != "http.disconnect":
                    pass

            async with deps.gpu_scheduler.acquire(
                PriorityLevel.INTERACTIVE_PREVIEW, label="edit_preview", cancel_when=wait_for_disconnect,
            ):
                render = deps.pipeline.render_preview_details(
                    resolved_input,
                    preset,
                    portrait_mask=request.portrait_mask,
                    local_mask_layer_id=request.local_mask_layer_id,
                    color_match_settings=request.color_match,
                    crop_rect=request.crop_rect,
                    full_resolution_roi=request.full_resolution_roi,
                    freq_sep_view=request.freq_sep_view,
                    include_semantic_mask=include_semantic_mask,
                    include_clothing_mask=include_clothing_mask,
                    capture_color_lut=color_luts,
                    capture_color_mask=color_masks,
                )
                if request.full_resolution_roi:
                    preview = await run_native_preview(render, wait_for_disconnect)
                else:
                    preview = await render
        except QueueCancelled as exc:
            raise HTTPException(status_code=499, detail="Preview request disconnected while queued.") from exc
        except PreviewDisconnected as exc:
            raise HTTPException(status_code=499, detail="Native preview disconnected.") from exc
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        luminance = preview.after.convert("L").histogram()
        resolved_path = Path(resolved_input)
        try:
            st = resolved_path.stat()
            exif_key: tuple[str, int, int] | None = (str(resolved_path), st.st_mtime_ns, st.st_size)
        except OSError:
            exif_key = None
        exif_cached = None
        if exif_key is not None:
            with _meta_cache_lock:
                exif_cached = _exif_cache.get(exif_key)
                if exif_cached is not None:
                    _exif_cache.move_to_end(exif_key)
        if exif_cached is not None:
            exif_dict, lens_dict = exif_cached
        else:
            exif_summary = extract_photo_exif_summary(resolved_path)
            lens_profile = resolve_auto_lens_profile(exif_summary)
            exif_dict = exif_summary.model_dump(mode="json")
            lens_dict = lens_profile.model_dump(mode="json")
            if exif_key is not None:
                with _meta_cache_lock:
                    _exif_cache[exif_key] = (exif_dict, lens_dict)
                    _exif_cache.move_to_end(exif_key)
                    while len(_exif_cache) > 64:
                        _exif_cache.popitem(last=False)

        active_lut_3d_b64: str | None = None
        active_lut_asset_id: str | None = None
        if preset.adjustments.lut is not None:
            with contextlib.suppress(FileNotFoundError, ValueError, KeyError):
                lut_obj = deps.lut_library.get(preset.adjustments.lut.asset_id)
                active_lut_3d_b64 = _pack_cube_lut_17_rgba_b64(lut_obj)
                active_lut_asset_id = preset.adjustments.lut.asset_id

        active_cm_lut_b64: str | None = None
        active_cm_key: str | None = None
        if color_luts and request.color_match is not None:
            # Reuse the actual transfer at full strength. The before image
            # may be an 8-bit crop and lacks exposure and creative grading.
            active_cm_lut_b64 = _pack_cube_lut_17_rgba_b64(color_luts[-1])
            cm_req = request.color_match
            active_cm_key = (
                f"{cm_req.reference_path}|{cm_req.method}|"
                f"{int(cm_req.histogram_match)}|{int(cm_req.protect_skin)}|{int(cm_req.region_match)}"
            )

        use_url = delivery == "url"
        if use_url:
            # A RAW can be developed again without changing its EXIF or file
            # timestamp. The semantic key includes the actual decoded pixels.
            raw_revision = preview.semantic_mask_key if resolved_path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS else ""
            before_cache_key: tuple[Any, ...] | None = (
                (
                    *exif_key,
                    raw_revision,
                    preset.adjustments.cleanup_id,
                    preset.adjustments.framing.model_dump_json(),
                    bool(request.untrimmed_framing),
                )
                if exif_key is not None and raw_revision is not None
                and not request.full_resolution_roi and request.crop_rect is None
                else None
            )
            before_val = None
            if before_cache_key is not None:
                with _meta_cache_lock:
                    cached_token = _before_frame_cache.get(before_cache_key)
                    if cached_token is not None:
                        _before_frame_cache.move_to_end(before_cache_key)
                if cached_token is not None and preview_frames.get(cached_token) is not None:
                    before_val = f"/api/preview/frame/{cached_token}"
            if before_val is None:
                before_val = preview_frames.put_bytes(
                    _jpeg_preview_bytes(preview.before), "image/jpeg", sticky=True,
                )
                if before_cache_key is not None:
                    token_only = before_val.rsplit("/", 1)[-1]
                    with _meta_cache_lock:
                        _before_frame_cache[before_cache_key] = token_only
                        _before_frame_cache.move_to_end(before_cache_key)
                        while len(_before_frame_cache) > 32:
                            _before_frame_cache.popitem(last=False)
        else:
            before_val = _encoded_preview(preview.before)
        after_val = (
            preview_frames.put_bytes(_jpeg_preview_bytes(preview.after), "image/jpeg")
            if use_url
            else _encoded_preview(preview.after)
        )
        if use_url:
            sem_key = preview.semantic_mask_key
            cached_sem_token: str | None = None
            if sem_key:
                with _meta_cache_lock:
                    cached_sem_token = _semantic_frame_cache.get(sem_key)
                    if cached_sem_token is not None:
                        _semantic_frame_cache.move_to_end(sem_key)
            if preview.semantic_mask is not None:
                if cached_sem_token is not None and preview_frames.get(cached_sem_token) is not None:
                    sem_val: str | None = f"/api/preview/frame/{cached_sem_token}"
                else:
                    sem_val = preview_frames.put_data_url(preview.semantic_mask, sticky=True)
                    if sem_key and sem_val and sem_val.startswith("/api/preview/frame/"):
                        sem_tok = sem_val.rsplit("/", 1)[-1]
                        with _meta_cache_lock:
                            _semantic_frame_cache[sem_key] = sem_tok
                            _semantic_frame_cache.move_to_end(sem_key)
                            while len(_semantic_frame_cache) > 32:
                                _semantic_frame_cache.popitem(last=False)
            else:
                if cached_sem_token is not None:
                    preview_frames.get(cached_sem_token)
                sem_val = None
        else:
            sem_val = preview.semantic_mask

        def _deliver_mask(m: Image.Image | None) -> str | None:
            if m is None:
                return None
            if use_url:
                return preview_frames.put_bytes(_png_mask_bytes(m), "image/png")
            return _encoded_mask(m)

        return {
            "before": before_val,
            "after": after_val,
            "histogram": [sum(luminance[index : index + 4]) for index in range(0, 256, 4)],
            "histogram_rgb": compute_rgb_histogram_256(preview.after, preview.face_regions),
            "exif": exif_dict,
            "auto_lens_profile": lens_dict,
            "semantic_mask": sem_val,
            "semantic_mask_key": preview.semantic_mask_key,
            "faces": preview.faces,
            "face_regions": [region.model_dump(mode="json") for region in preview.face_regions],
            "face_diagnostics": [item.model_dump(mode="json") for item in preview.face_diagnostics],
            "bodies": preview.bodies,
            "body_face_indices": preview.body_face_indices,
            "source_size": list(preview.source_size),
            "framed_size": list(preview.framed_size),
            "roi_box": list(preview.roi_box) if preview.roi_box is not None else None,
            "full_resolution_roi": preview.full_resolution_roi,
            "clothing_coverage": preview.clothing_coverage,
            "clothing_mask": _deliver_mask(preview.clothing_mask),
            "portrait_mask": _deliver_mask(preview.portrait_mask),
            "portrait_mask_target": request.portrait_mask,
            "local_mask": _deliver_mask(preview.local_mask),
            "local_mask_layer_id": request.local_mask_layer_id,
            "active_lut_3d_b64": active_lut_3d_b64,
            "active_lut_asset_id": active_lut_asset_id,
            "active_color_match_lut_b64": active_cm_lut_b64,
            "active_color_match_key": active_cm_key,
            "active_color_match_mask": _deliver_mask(color_masks[-1]) if color_masks else None,
        }

    @api.post("/preview/interactive-mask", response_model=InteractiveMaskResponse)
    @api.post("/api/preview/interactive-mask", response_model=InteractiveMaskResponse)
    async def preview_interactive_mask(payload: InteractiveMaskRequest, request: Request) -> InteractiveMaskResponse:
        from portrait_craft.core.pipeline_layers import predict_interactive_mask_overlay

        try:
            _ensure_remote_local_paths_allowed(payload.input_path)
            async with deps.gpu_scheduler.acquire(PriorityLevel.INTERACTIVE_PREVIEW, label="interactive_mask"):
                if await request.is_disconnected():
                    raise HTTPException(status_code=499, detail="Interactive mask request cancelled.")
                overlay, iou_score, model_id, source_size, coverage = await predict_interactive_mask_overlay(
                    deps.pipeline,
                    payload.input_path,
                    points=payload.points,
                    labels=payload.labels,
                    box=payload.box,
                    framing=payload.framing,
                    semantic_mask_key=payload.semantic_mask_key,
                    cleanup_id=payload.cleanup_id,
                    opacity=payload.opacity,
                    invert=payload.invert,
                    feather=payload.feather,
                )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return InteractiveMaskResponse(
            mask_png=_encoded_mask(overlay) or "",
            iou_score=iou_score,
            model_id=model_id,
            source_size=source_size,
            coverage_ratio=coverage,
        )

    @api.post("/preview/prefetch", response_model=PreviewPrefetchResponse)
    @api.post("/api/preview/prefetch", response_model=PreviewPrefetchResponse)
    async def preview_prefetch(payload: PreviewPrefetchRequest) -> PreviewPrefetchResponse:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path)
            preset = (
                resolve_preset(
                    payload.preset,
                    payload.strength_overrides,
                    adjustments=payload.adjustments,
                    face_edits=payload.face_edits,
                )
                if payload.warm_stage1 and payload.preset
                else None
            )
            result = await deps.pipeline.prefetch_preview(
                payload.input_path,
                preset=preset,
                warm_stage1=payload.warm_stage1,
            )
            return PreviewPrefetchResponse.model_validate(result)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/edit/lens-profile")
    @api.post("/api/edit/lens-profile")
    async def edit_lens_profile(payload: AutoPilotRequest) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path)
            source = deps.pipeline.path_guard.validate_readable_path(
                payload.input_path, must_exist=True, expect_dir=False,
            )
            if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image format: {source.suffix}")
            exif_summary = await asyncio.to_thread(extract_photo_exif_summary, source)
            profile = resolve_auto_lens_profile(exif_summary)
            return {
                "exif": exif_summary.model_dump(mode="json"),
                "profile": profile.model_dump(mode="json"),
            }
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/edit/autopilot", response_model=AutoPilotResult)
    @api.post("/api/edit/autopilot", response_model=AutoPilotResult)
    async def edit_autopilot(payload: AutoPilotRequest) -> AutoPilotResult:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path)
            return await deps.pipeline.analyze_autopilot(payload.input_path, payload.cleanup_id)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/edit/auto-upright")
    @api.post("/api/edit/auto-upright")
    async def edit_auto_upright(payload: AutoPilotRequest) -> Any:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path)
            return await deps.pipeline.analyze_auto_upright(payload.input_path, payload.cleanup_id)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/edit/sample-white-balance")
    @api.post("/api/edit/sample-white-balance")
    async def sample_white_balance(request: SampleWhiteBalanceRequest) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(request.input_path)
            preset = resolve_preset(
                request.preset,
                request.strength_overrides,
                adjustments=request.adjustments,
                face_edits=request.face_edits,
            )
            return await deps.pipeline.sample_white_balance(
                request.input_path,
                preset,
                request.point,
                space=request.space,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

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
                export_color_space=request.export_color_space,
                preserve_exif=request.preserve_exif,
                tiff_compression=request.tiff_compression,
                export_quality=request.export_quality,
                webp_lossless=request.webp_lossless,
                watermark=request.watermark,
                filename_template=request.filename_template,
                art_frame=request.art_frame,
                export_before_after=request.export_before_after,
                before_after_layout=request.before_after_layout,
                locale=request.locale,
            )
            deps.pipeline.validate_export_preset(preset)
            validated_color_match = request.color_match
            if validated_color_match is not None and validated_color_match.reference_path.strip():
                ref_raw = validated_color_match.reference_path.strip()
                _ensure_remote_local_paths_allowed(ref_raw)
                resolved_ref = deps.pipeline.path_guard.validate_readable_path(
                    ref_raw, must_exist=False, expect_dir=False,
                )
                if not resolved_ref.is_file() or resolved_ref.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    validated_color_match = None
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return request.model_copy(
            update={
                "adjustments": preset.adjustments,
                "strength_overrides": preset.strengths.model_dump(),
                "color_match": validated_color_match,
            },
        )

    @api.post("/color-match/export-lut")
    @api.post("/api/color-match/export-lut")
    async def export_color_match_lut(payload: ExportColorMatchLutRequest) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path, payload.color_match.reference_path)
            recipe = payload.source_recipe
            source_preset = (
                resolve_preset(
                    recipe.preset, recipe.strength_overrides,
                    adjustments=recipe.adjustments, face_edits=recipe.face_edits,
                ) if recipe is not None else None
            )
            async with deps.gpu_scheduler.acquire(PriorityLevel.SINGLE_RENDER, label="color_match_lut"):
                cube_text, asset = await deps.pipeline.export_color_match_lut(
                    payload.color_match,
                    input_path=payload.input_path,
                    source_preset=source_preset,
                    name=payload.name,
                    save_to_library=payload.save_to_library,
                )
            suggested_stem = (
                (payload.name or "").strip()
                or f"ai_match_{Path(payload.color_match.reference_path).stem}"
            )
            return {
                "filename": f"{suggested_stem}.cube",
                "cube_content": cube_text,
                "asset": asset.model_dump(mode="json") if asset is not None else None,
            }
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/id-photo/specs", response_model=IdPhotoSpecsCatalog)
    @api.get("/api/id-photo/specs", response_model=IdPhotoSpecsCatalog)
    async def get_id_photo_specs() -> IdPhotoSpecsCatalog:
        return get_id_photo_specs_catalog()

    @api.post("/id-photo/auto-frame", response_model=IdPhotoAutoFrameResult)
    @api.post("/api/id-photo/auto-frame", response_model=IdPhotoAutoFrameResult)
    async def id_photo_auto_frame(payload: IdPhotoAutoFrameRequest) -> IdPhotoAutoFrameResult:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path)
            return await auto_frame_for_pipeline(
                deps.pipeline,
                payload.input_path,
                payload.spec_id,
                auto_straighten=payload.auto_straighten,
                backdrop_color=payload.backdrop_color,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/id-photo/export-sheet", response_model=IdPhotoExportResult)
    @api.post("/api/id-photo/export-sheet", response_model=IdPhotoExportResult)
    async def id_photo_export_sheet(payload: IdPhotoExportSheetRequest) -> IdPhotoExportResult:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path, payload.output_dir)
            preset = resolve_preset(
                payload.preset,
                payload.strength_overrides,
                adjustments=payload.adjustments,
                face_edits=payload.face_edits,
            )
            return await export_id_photo_bundle(
                deps.pipeline,
                input_path=payload.input_path,
                output_dir=payload.output_dir,
                preset=preset,
                color_match_settings=payload.color_match,
                spec_id=payload.spec_id,
                sheet_id=payload.sheet_id,
                cut_guides=payload.cut_guides,
                export_format=payload.export_format,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/export/social-card")
    @api.post("/api/export/social-card")
    async def export_social_card(payload: SocialCardExportRequest) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(payload.input_path, payload.output_dir)
            preset = resolve_preset(
                payload.preset,
                payload.strength_overrides,
                adjustments=payload.adjustments,
                face_edits=payload.face_edits,
                export_format=payload.export_format,
                export_bit_depth=payload.export_bit_depth,
                export_color_space=payload.export_color_space,
                preserve_exif=payload.preserve_exif,
                tiff_compression=payload.tiff_compression,
                export_quality=payload.export_quality,
                webp_lossless=payload.webp_lossless,
                export_max_edge=payload.export_max_edge,
                watermark=payload.watermark,
                filename_template=payload.filename_template,
                art_frame=payload.art_frame,
                export_before_after=payload.export_before_after,
                before_after_layout=payload.before_after_layout,
                locale=payload.locale,
            )
            deps.pipeline.validate_export_preset(preset)
            source = deps.path_guard.validate_readable_path(
                payload.input_path, must_exist=True, expect_dir=False,
            )
            exif_summary = await asyncio.to_thread(extract_photo_exif_summary, source)
            disk_export = bool(
                not payload.preview_only and payload.output_dir and payload.output_dir.strip()
            )
            if disk_export:
                # Disk export uses the full-resolution float32 pipeline so 16-bit PNG/TIFF
                # retains true >8-bit tonal precision instead of upscaling the 1440px 8-bit preview.
                before_working, after_working = await deps.pipeline.render_full_precision_pair(
                    payload.input_path,
                    preset,
                    color_match_settings=payload.color_match,
                )
            else:
                preview = await deps.pipeline.render_preview_details(
                    payload.input_path,
                    preset,
                    color_match_settings=payload.color_match,
                )
                before_working = WorkingImage.from_image(preview.before)
                after_working = WorkingImage.from_image(preview.after)

            if payload.mode == "before_after":
                card_working = await asyncio.to_thread(
                    build_before_after_promo,
                    before_working,
                    after_working,
                    layout=preset.before_after_layout,
                    locale=preset.locale,
                    exif_summary=exif_summary,
                    signature=preset.art_frame.signature,
                )
            else:
                effective_frame = preset.art_frame.model_copy(
                    update={
                        "enabled": True,
                        "style": "gallery_white" if preset.art_frame.style == "none" else preset.art_frame.style,
                    }
                )
                card_working = await asyncio.to_thread(
                    apply_art_frame,
                    after_working,
                    exif_summary,
                    effective_frame,
                )

            output_path_str: str | None = None
            has_icc = True
            if disk_export and payload.output_dir:
                _, dst_dir = deps.path_guard.ensure_non_destructive_file(
                    payload.input_path, payload.output_dir,
                )
                exports_dir = dst_dir / "exports"
                exports_dir.mkdir(parents=True, exist_ok=True)
                ext = preset.export_format.lower()
                suffix = "compare" if payload.mode == "before_after" else f"frame_{preset.art_frame.style}"
                out_path = deps.path_guard.assert_target_not_source(
                    exports_dir / f"{source.stem}_{suffix}.{ext}",
                    [source],
                )
                source_exif = extract_source_exif(source) if preset.preserve_exif else None
                await asyncio.to_thread(
                    save_working_image,
                    card_working,
                    out_path,
                    export_format=ext,
                    bit_depth=preset.export_bit_depth,
                    quality=preset.export_quality,
                    lossless=preset.webp_lossless,
                    compression=preset.tiff_compression,
                    export_color_space=preset.export_color_space,
                    exif_bytes=source_exif,
                )
                output_path_str = str(out_path)
                with Image.open(out_path) as written:
                    has_icc = bool(written.info.get("icc_profile"))

            preview_card = card_working.resized(payload.preview_max_edge).to_image()
            return {
                "preview_data_url": _encoded_preview(preview_card),
                "output_path": output_path_str,
                "width": card_working.size[0],
                "height": card_working.size[1],
                "format": preset.export_format,
                "color_space": preset.export_color_space,
                "has_icc": has_icc,
            }
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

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
            _ensure_remote_local_paths_allowed(payload.folder)
            return await deps.tools.inspect_folder(
                folder=payload.folder,
                recursive=payload.recursive,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @api.post("/inspect/paths")
    async def post_inspect_paths(payload: InspectPathsRequest) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(*payload.paths)
            return await deps.tools.inspect_paths(
                paths=payload.paths,
                recursive=payload.recursive,
                allow_missing=payload.allow_missing,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/inspect")
    async def get_inspect(
        folder: str = Query(...),
        recursive: bool = Query(False),
    ) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(folder)
            return await deps.tools.inspect_folder(folder=folder, recursive=recursive)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @api.post("/jobs", response_model=BatchJobStatus, status_code=202)
    async def submit_job(payload: BatchRequest | SingleRetouchRequest) -> BatchJobStatus:
        try:
            if isinstance(payload, SingleRetouchRequest):
                _ensure_remote_local_paths_allowed(payload.input_path, payload.output_dir)
                return await deps.job_manager.submit_single(payload)
            _ensure_remote_local_paths_allowed(
                payload.input_dir,
                payload.output_dir,
                payload.source_root_dir,
                *(payload.input_paths or ()),
            )
            return await deps.job_manager.submit_batch(payload)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, NotADirectoryError, IsADirectoryError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/deliveries", response_model=BatchJobStatus, status_code=202)
    async def submit_delivery(payload: DeliveryRequest) -> BatchJobStatus:
        try:
            _ensure_remote_local_paths_allowed(
                payload.output_dir,
                *(item.input_path for item in payload.items),
            )
            return await deps.job_manager.submit_delivery(payload)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, NotADirectoryError, IsADirectoryError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/deliveries/{job_id}/verify", response_model=DeliveryVerification)
    async def verify_delivery(job_id: str) -> DeliveryVerification:
        try:
            return await deps.job_manager.verify_delivery(job_id)
        except (JobNotFoundError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid delivery manifest: {exc}") from exc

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

    @api.post("/jobs/{job_id}/retry", response_model=BatchJobStatus, status_code=202)
    async def retry_job(job_id: str) -> BatchJobStatus:
        try:
            return await deps.job_manager.retry_failed_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/tether/sessions", response_model=TetherSession, status_code=201)
    async def start_tether(payload: TetherRequest) -> TetherSession:
        try:
            _ensure_remote_local_paths_allowed(payload.watch_dir, payload.session_dir)
            return await deps.tether_manager.start_session(payload)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/tether/sessions", response_model=list[TetherSession])
    async def list_tether_sessions() -> list[TetherSession]:
        return deps.tether_manager.list_sessions()

    @api.get("/tether/sessions/{session_id}", response_model=TetherSession)
    async def get_tether_session(session_id: str) -> TetherSession:
        try:
            return deps.tether_manager.get_session(session_id)
        except TetherNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.patch("/tether/sessions/{session_id}/settings", response_model=TetherSession)
    async def update_tether_settings(
        session_id: str,
        payload: TetherSettingsUpdate,
    ) -> TetherSession:
        try:
            return await deps.tether_manager.update_settings(session_id, payload)
        except TetherNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.delete("/tether/sessions/{session_id}", response_model=TetherSession)
    async def stop_tether_session(session_id: str) -> TetherSession:
        try:
            return await deps.tether_manager.stop_session(session_id)
        except TetherNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/tether/ftp/status", response_model=FtpTetherStatus)
    async def get_ftp_tether_status(request: Request) -> FtpTetherStatus:
        authorize_review_admin(request)
        return deps.ftp_tether.get_status()

    @api.post("/tether/ftp/start", response_model=FtpTetherStatus)
    async def start_ftp_tether(
        payload: FtpTetherStartRequest,
        request: Request,
    ) -> FtpTetherStatus:
        authorize_review_admin(request)
        try:
            resolved_target_dir = payload.target_dir
            if payload.project_id:
                proj = deps.projects.get(payload.project_id)
                if (not resolved_target_dir or not resolved_target_dir.strip()) and proj.input_dir:
                    resolved_target_dir = proj.input_dir
            _ensure_remote_local_paths_allowed(resolved_target_dir)
            return await deps.ftp_tether.start(
                target_dir=resolved_target_dir,
                project_id=payload.project_id,
                port=payload.port,
                username=payload.username,
                password=payload.password,
            )
        except ProjectNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/tether/ftp/stop", response_model=FtpTetherStatus)
    async def stop_ftp_tether(request: Request) -> FtpTetherStatus:
        authorize_review_admin(request)
        return await deps.ftp_tether.stop()

    @api.websocket("/ws/tether/{session_id}")
    async def ws_tether_updates(websocket: WebSocket, session_id: str) -> None:
        if not await authorize_review_websocket(websocket):
            return
        await websocket.accept()
        try:
            async for update in deps.tether_manager.subscribe(session_id):
                await websocket.send_json(update.model_dump(mode="json"))
        except TetherNotFoundError:
            await websocket.send_json({"error": f"Unknown tether session: {session_id}"})
        except WebSocketDisconnect:
            return
        finally:
            with contextlib.suppress(RuntimeError):
                await websocket.close()

    @api.get("/files/preview")
    async def preview_file(
        path: str = Query(...),
        max_edge: int | None = Query(default=None, ge=64, le=2400),
    ) -> Response:
        try:
            _ensure_remote_local_paths_allowed(path)
            resolved = deps.path_guard.validate_readable_path(
                path, must_exist=True, expect_dir=False,
            )
            detected_format = detect_image_format(resolved)
            if (
                max_edge is not None
                or resolved.suffix.lower() in SUPPORTED_RAW_EXTENSIONS
                or is_heif(resolved)
                or resolved.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}
                or detected_format not in {"JPEG", "PNG", "WEBP"}
            ):
                image = await deps.pipeline.source_preview(resolved, max_edge or 1800)
                buffer = BytesIO()
                high_res_view = max_edge is None or max_edge >= 1000
                image.save(
                    buffer,
                    format="JPEG",
                    quality=92 if high_res_view else 88,
                    subsampling=0 if high_res_view else 2,
                    icc_profile=SRGB_ICC,
                )
                return Response(
                    buffer.getvalue(),
                    media_type="image/jpeg",
                    headers={"Vary": "Origin"},
                )
            media_type, _ = mimetypes.guess_type(str(resolved))
            return FileResponse(
                path=Path(resolved),
                media_type=media_type or "application/octet-stream",
                headers={"Vary": "Origin"},
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Unable to decode this image preview.") from exc

    @api.post("/culling/analyze")
    @api.post("/api/culling/analyze")
    async def culling_analyze(payload: CullAnalyzeRequest) -> Response:
        if not payload.folder and not payload.paths:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'folder' or 'paths' for smart culling.",
            )
        try:
            _ensure_remote_local_paths_allowed(payload.folder, *(payload.paths or ()))
            if payload.async_mode:
                job = await deps.culling.start_job(
                    folder=payload.folder,
                    paths=payload.paths,
                    recursive=payload.recursive,
                    max_images=payload.max_images,
                )
                return JSONResponse(job.model_dump(mode="json"), status_code=202)
            report = await deps.culling.analyze(
                folder=payload.folder,
                paths=payload.paths,
                recursive=payload.recursive,
                max_images=payload.max_images,
            )
            return JSONResponse(report.model_dump(mode="json"), status_code=200)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, NotADirectoryError, IsADirectoryError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/culling/jobs/{job_id}")
    @api.get("/api/culling/jobs/{job_id}")
    async def culling_job_status(job_id: str) -> dict[str, Any]:
        try:
            return deps.culling.get_job(job_id).model_dump(mode="json")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/culling/eye-crop")
    @api.get("/api/culling/eye-crop")
    async def culling_eye_crop(
        path: str = Query(..., min_length=1, max_length=4096),
        x: float = Query(..., ge=0.0, lt=1.0),
        y: float = Query(..., ge=0.0, lt=1.0),
        w: float = Query(..., ge=0.005, le=1.0),
        h: float = Query(..., ge=0.005, le=1.0),
        max_edge: int = Query(default=360, ge=64, le=720),
        fmt: Literal["jpeg", "webp"] = Query(default="jpeg"),
    ) -> Response:
        try:
            _ensure_remote_local_paths_allowed(path)
            data = await deps.culling.render_eye_crop(
                path,
                x=x,
                y=y,
                w=w,
                h=h,
                max_edge=max_edge,
                fmt=fmt,
            )
            media = "image/webp" if fmt == "webp" else "image/jpeg"
            return Response(
                data,
                media_type=media,
                headers={
                    "Cache-Control": "private, max-age=300",
                    "Vary": "Origin",
                    "X-Content-Type-Options": "nosniff",
                },
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/culling/apply", response_model=CullApplyResponse)
    @api.post("/api/culling/apply", response_model=CullApplyResponse)
    async def culling_apply(payload: CullApplyRequest) -> CullApplyResponse:
        if not payload.analyses and not payload.folder and not payload.paths:
            raise HTTPException(
                status_code=422,
                detail="Provide 'analyses', 'folder', or 'paths' to apply culling decisions.",
            )
        try:
            _ensure_remote_local_paths_allowed(payload.folder, *(payload.paths or ()))
            return await deps.culling.apply_strategy(
                analyses=payload.analyses,
                folder=payload.folder,
                paths=payload.paths,
                recursive=payload.recursive,
                strategy=payload.strategy,
                current_culling=payload.current_culling,
                score_threshold=payload.score_threshold,
                overwrite_manual=payload.overwrite_manual,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, NotADirectoryError, IsADirectoryError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/editor/open")
    async def open_editor(payload: OpenEditorRequest) -> dict[str, Any]:
        try:
            _ensure_remote_local_paths_allowed(payload.path, require_asset=True)
            return await deps.tools.open_in_editor(payload.path)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.websocket("/ws/jobs/{job_id}")
    async def ws_job_updates(websocket: WebSocket, job_id: str) -> None:
        if not await authorize_review_websocket(websocket):
            return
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
        if not await authorize_review_websocket(websocket):
            return
        await websocket.accept()
        try:
            while True:
                raw_text = await websocket.receive_text()
                parsed: Any = None
                try:
                    parsed = json.loads(raw_text)
                    if isinstance(parsed, dict):
                        message = str(parsed.get("message", ""))
                        history = parsed.get("history")
                        session_id = parsed.get("session_id")
                    else:
                        message = str(parsed)
                        history = None
                        session_id = None
                except json.JSONDecodeError:
                    parsed = None
                    message = raw_text
                    history = None
                    session_id = None

                try:
                    context = parsed.get("context") if isinstance(parsed, dict) else None
                    edit_context = AgentEditContext.model_validate(context) if context else None
                except ValueError:
                    fields = message_fields(websocket, "edit.invalid_context")
                    error = AgentEvent(
                        event_type="error",
                        content=fields["message"],
                        session_id=session_id,
                    )
                    await websocket.send_json({**error.model_dump(mode="json"), **fields})
                    continue
                async for event in deps.agent_runner.run(
                    message,
                    history=history,
                    session_id=session_id,
                    edit_context=edit_context,
                ):
                    await websocket.send_json(event.model_dump(mode="json"))
        except WebSocketDisconnect:
            return

    register_collaboration_routes(
        api, deps.collaboration,
        bootstrap_token=admin_token if admin_required else None,
    )
    register_remote_mobile_routes(
        api,
        deps,
        authorize_admin=authorize_review_admin,
        admin_token=admin_token,
    )
    if deps.telemetry is not None:
        register_telemetry_routes(api, deps.telemetry)
    register_face_swap_routes(
        api,
        deps,
        staging_dir=deps.projects.root.parent / "eye_swaps",
    )

    # Register this after the existing /assets/luts API so it cannot shadow it.
    @api.get("/assets/{asset_path:path}")
    async def get_share_asset(asset_path: str) -> Response:
        root = (Path(api.state.web_dist) / "assets").resolve()
        asset = (root / asset_path).resolve()
        if not asset.is_relative_to(root) or not asset.is_file():
            raise HTTPException(status_code=404, detail="Asset not found.")
        return FileResponse(asset, headers={"X-Content-Type-Options": "nosniff"})

    return api


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazily instantiate the default FastAPI app only when `portrait_craft.api.app:app` is accessed.

    Avoids redundant double-container & double-GPU probing during CLI, sidecar, and test imports
    that immediately call `create_app(container=...)` with custom paths.
    """
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
