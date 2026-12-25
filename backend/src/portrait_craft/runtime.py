"""Application dependency container wiring core, compute, adapters, and agent tools."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.adapters.lightcraft import LightCraftAdapter
from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.adapters.rawpy_decoder import RawpyAdapter
from portrait_craft.agent.runner import AgentRunner
from portrait_craft.agent.tools import PortraitTools
from portrait_craft.compute.base import ComputeRegistry
from portrait_craft.compute.cloud_provider import CloudComputeProvider
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.asset_gateway import AssetGateway, parse_nas_mounts_env
from portrait_craft.core.collaboration import CollaborationStore
from portrait_craft.core.community import CommunityPresetService
from portrait_craft.core.edition import Edition, EditionPolicy, ServerMode, get_edition_policy
from portrait_craft.core.ftp_tether import FtpTetherReceiver
from portrait_craft.core.jobs import JobManager
from portrait_craft.core.licensing import LicenseEnforcer
from portrait_craft.core.luts import LutLibrary
from portrait_craft.core.original_storage import OriginalStorage
from portrait_craft.core.pipeline import RetouchPipeline
from portrait_craft.core.preset_library import PresetV2Library
from portrait_craft.core.projects import ProjectImportRequest, ProjectStore
from portrait_craft.core.review_shares import ReviewShareStore
from portrait_craft.core.scheduler import GpuPriorityScheduler
from portrait_craft.core.security import PathGuard
from portrait_craft.core.telemetry import TelemetryService
from portrait_craft.core.tether import TetherManager
from portrait_craft.culling.ai_cull import SmartCullService


@dataclass
class AppContainer:
    """Central dependency bundle shared across FastAPI, FastMCP, and CLI."""

    path_guard: PathGuard
    local_compute: LocalComputeProvider
    cloud_compute: CloudComputeProvider
    compute_registry: ComputeRegistry
    photocraft: PhotoCraftAdapter
    darktable: DarktableAdapter
    lightcraft: LightCraftAdapter
    pipeline: RetouchPipeline
    lut_library: LutLibrary
    preset_library: PresetV2Library
    community_presets: CommunityPresetService
    job_manager: JobManager
    tether_manager: TetherManager
    ftp_tether: FtpTetherReceiver
    review_shares: ReviewShareStore
    projects: ProjectStore
    culling: SmartCullService
    tools: PortraitTools
    agent_runner: AgentRunner
    telemetry: TelemetryService | None = None
    collaboration: CollaborationStore | None = None
    raw_decoder: RawpyAdapter = field(default_factory=RawpyAdapter)
    data_dir: Path | None = None
    edition_policy: EditionPolicy = field(default_factory=get_edition_policy)
    asset_gateway: AssetGateway | None = None
    gpu_scheduler: GpuPriorityScheduler = field(default_factory=GpuPriorityScheduler)
    license_enforcer: LicenseEnforcer = field(default_factory=LicenseEnforcer)


def create_container(
    *,
    data_dir: str | Path | None = None,
    read_roots: Iterable[str | Path] | None = None,
    write_roots: Iterable[str | Path] | None = None,
    photocraft: PhotoCraftAdapter | None = None,
    darktable: DarktableAdapter | None = None,
    lightcraft: LightCraftAdapter | None = None,
    raw_decoder: RawpyAdapter | None = None,
    local_compute: LocalComputeProvider | None = None,
    cloud_compute: CloudComputeProvider | None = None,
    asset_dir: str | Path | None = None,
    preset_dir: str | Path | None = None,
    review_dir: str | Path | None = None,
    project_dir: str | Path | None = None,
    jobs_db: str | Path | None = None,
    collaboration_db: str | Path | None = None,
    original_store: OriginalStorage | None = None,
    max_original_bytes: int = 1024 * 1024 * 1024,
    edition: Edition | None = None,
    server_mode: ServerMode | None = None,
    nas_mounts: dict[str, Path] | None = None,
    allow_local_asset_paths: bool = True,
    gpu_concurrency: int = 1,
    license_enforcer: LicenseEnforcer | None = None,
) -> AppContainer:
    """Build a wired Portrait Craft application container."""
    edition_policy = get_edition_policy(edition, server_mode=server_mode)
    env_data_dir = os.getenv("PORTRAIT_CRAFT_DATA_DIR", "").strip()
    default_base = (
        Path(data_dir)
        if data_dir is not None
        else (Path(env_data_dir) if env_data_dir else (Path.cwd() / ".portrait-craft"))
    )
    asset_gateway_root = default_base / "asset_gateway"
    resolved_nas_mounts = parse_nas_mounts_env()
    if nas_mounts:
        resolved_nas_mounts.update(
            {k: Path(v).expanduser().resolve(strict=False) for k, v in nas_mounts.items()}
        )
    effective_read_roots: list[str | Path] | None = None
    if read_roots is not None:
        effective_read_roots = list(read_roots)
        effective_read_roots.append(asset_gateway_root)
        if resolved_nas_mounts:
            effective_read_roots.extend(resolved_nas_mounts.values())
    elif not allow_local_asset_paths:
        effective_read_roots = [
            asset_gateway_root,
            default_base / "assets",
            default_base / "ftp_captures",
            default_base / "exports",
            *resolved_nas_mounts.values(),
        ]
    effective_write_roots: list[str | Path] | None = (
        list(write_roots) if write_roots is not None else None
    )
    if not allow_local_asset_paths and not effective_write_roots:
        effective_write_roots = [
            default_base / "exports",
            default_base / "ftp_captures",
        ]
    guard = PathGuard(read_roots=effective_read_roots, write_roots=effective_write_roots)
    asset_gateway = AssetGateway(
        asset_gateway_root,
        path_guard=guard,
        storage=original_store,
        nas_mounts=resolved_nas_mounts,
        allow_local_paths=allow_local_asset_paths,
    )
    gpu_scheduler = GpuPriorityScheduler(max_concurrent=max(1, int(gpu_concurrency)))
    resolved_license = license_enforcer or LicenseEnforcer.from_env(data_dir=default_base)
    local_provider = local_compute or LocalComputeProvider(
        strict_commercial_edition=edition_policy.commercial_only_locked,
    )
    if edition_policy.commercial_only_locked:
        local_provider.model_manager.enforce_commercial_edition_lock()
    cloud_provider = cloud_compute or CloudComputeProvider(
        config_path=local_provider.model_manager.models_dir / "cloud_compute_config.json",
    )
    if local_provider.vision_suite.cloud_bridge is None:
        from portrait_craft.ai_runtime.cloud_slot_bridge import CloudSlotBridge

        local_provider.vision_suite.cloud_bridge = CloudSlotBridge(
            cloud_provider,
            require_commercial_only=edition_policy.require_commercial_cloud_worker,
        )
    elif edition_policy.require_commercial_cloud_worker:
        local_provider.vision_suite.cloud_bridge.require_commercial_only = True
    registry = ComputeRegistry(
        local_provider=local_provider,
        cloud_provider=cloud_provider,
    )
    pc_adapter = photocraft or PhotoCraftAdapter()
    dt_adapter = darktable or DarktableAdapter()
    lc_adapter = lightcraft or LightCraftAdapter()
    raw_adapter = raw_decoder or RawpyAdapter()

    lut_library = LutLibrary(Path(asset_dir) if asset_dir else default_base / "luts")
    resolved_preset_dir = (
        Path(preset_dir)
        if preset_dir
        else (Path(asset_dir).parent / "presets" if asset_dir else default_base / "presets")
    )
    preset_library = PresetV2Library(resolved_preset_dir, lut_library=lut_library)
    community_presets = CommunityPresetService(
        resolved_preset_dir.parent / "community",
        preset_library=preset_library,
    )
    resolved_projects_root = Path(project_dir) if project_dir else default_base / "projects"
    telemetry = TelemetryService(default_base / "telemetry", vision_suite=local_provider.vision_suite)
    pipeline = RetouchPipeline(
        compute_registry=registry,
        photocraft=pc_adapter,
        darktable=dt_adapter,
        raw_decoder=raw_adapter,
        cleanup_dir=resolved_projects_root / "_cleanup",
        path_guard=guard,
        lut_library=lut_library,
    )
    job_manager = JobManager(
        pipeline=pipeline,
        path_guard=guard,
        state_db_path=Path(jobs_db) if jobs_db is not None else None,
        telemetry=telemetry,
    )
    tether_manager = TetherManager(path_guard=guard, pipeline=pipeline)
    review_shares = ReviewShareStore(
        Path(review_dir) if review_dir else default_base / "reviews",
        path_guard=guard,
        pipeline=pipeline,
    )
    projects = ProjectStore(
        resolved_projects_root,
        path_guard=guard,
        pipeline=pipeline,
        lut_library=lut_library,
        preset_library=preset_library,
    )

    async def _on_ftp_photo_saved(saved_path: Path, project_id: str | None) -> None:
        if not project_id:
            return
        await projects.import_sources(
            project_id,
            ProjectImportRequest(paths=[str(saved_path)], apply_default_presets=True),
        )

    ftp_tether = FtpTetherReceiver(
        default_capture_dir=default_base / "ftp_captures",
        path_guard=guard,
        on_photo_saved=_on_ftp_photo_saved,
    )
    culling_analyzer = (
        local_provider.engine.face_analyzer
        if local_compute is not None and local_provider.engine.face_analyzer.name != "mediapipe-facemesh-478"
        else None
    )
    culling = SmartCullService(
        path_guard=guard,
        darktable=dt_adapter,
        face_analyzer=culling_analyzer,
        vision_suite=local_provider.vision_suite,
    )
    tools = PortraitTools(
        job_manager=job_manager,
        photocraft=pc_adapter,
        path_guard=guard,
        lut_library=lut_library,
        culling=culling,
    )
    agent_runner = AgentRunner(
        tools=tools,
        model_manager=local_provider.model_manager,
    )

    return AppContainer(
        path_guard=guard,
        local_compute=local_provider,
        cloud_compute=cloud_provider,
        compute_registry=registry,
        photocraft=pc_adapter,
        darktable=dt_adapter,
        lightcraft=lc_adapter,
        pipeline=pipeline,
        lut_library=lut_library,
        preset_library=preset_library,
        community_presets=community_presets,
        job_manager=job_manager,
        tether_manager=tether_manager,
        ftp_tether=ftp_tether,
        review_shares=review_shares,
        projects=projects,
        culling=culling,
        tools=tools,
        agent_runner=agent_runner,
        telemetry=telemetry,
        collaboration=CollaborationStore(
            Path(collaboration_db), lut_library=lut_library,
            original_store=original_store, max_original_bytes=max_original_bytes,
        ) if collaboration_db else None,
        raw_decoder=raw_adapter,
        data_dir=default_base,
        edition_policy=edition_policy,
        asset_gateway=asset_gateway,
        gpu_scheduler=gpu_scheduler,
        license_enforcer=resolved_license,
    )
