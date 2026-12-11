"""Desktop heavy AI runtime: hardware profiling, VRAM LRU pool, map cache, and model center."""

from portrait_craft.ai_runtime.cache import AssetMapCache, compute_array_sha256
from portrait_craft.ai_runtime.hardware import (
    ALL_CAPABILITY_SLOTS,
    CapabilitySlot,
    GPUDeviceInfo,
    HardwareProfiler,
    HardwareSnapshot,
    HardwareTier,
    TierMode,
    TierProfile,
    build_tier_profiles,
)
from portrait_craft.ai_runtime.heavy_perception import (
    DemographicsPrediction,
    DetectedFaceBox,
    HumanParsingMaps,
    SceneParsingMaps,
)
from portrait_craft.ai_runtime.manager import (
    DownloadProgress,
    ExecutionMode,
    ModelManager,
    ModelSecurityError,
    RuntimeConfig,
)
from portrait_craft.ai_runtime.manifest import (
    ModelCatalog,
    ModelSpec,
    load_builtin_manifest,
)
from portrait_craft.ai_runtime.orchestrator import (
    SERIAL_BATCH_STAGE_ORDER,
    BatchPrewarmReport,
    BatchStageSummary,
    determine_batch_perception_slots,
    prewarm_batch_stage_first,
)
from portrait_craft.ai_runtime.pool import (
    LoadedSession,
    ModelOomError,
    ModelPool,
    PoolStats,
)
from portrait_craft.ai_runtime.tiled import (
    make_cosine_blend_window,
    run_tiled_rgb_inference,
    select_adaptive_tile_size,
)

__all__ = [
    "ALL_CAPABILITY_SLOTS",
    "AssetMapCache",
    "BatchPrewarmReport",
    "BatchStageSummary",
    "CapabilitySlot",
    "DemographicsPrediction",
    "DetectedFaceBox",
    "DownloadProgress",
    "ExecutionMode",
    "GPUDeviceInfo",
    "HardwareProfiler",
    "HardwareSnapshot",
    "HardwareTier",
    "HumanParsingMaps",
    "LoadedSession",
    "ModelCatalog",
    "ModelManager",
    "ModelOomError",
    "ModelPool",
    "ModelSecurityError",
    "ModelSpec",
    "PoolStats",
    "RuntimeConfig",
    "SERIAL_BATCH_STAGE_ORDER",
    "SceneParsingMaps",
    "TierMode",
    "TierProfile",
    "build_tier_profiles",
    "compute_array_sha256",
    "determine_batch_perception_slots",
    "load_builtin_manifest",
    "make_cosine_blend_window",
    "prewarm_batch_stage_first",
    "run_tiled_rgb_inference",
    "select_adaptive_tile_size",
]
