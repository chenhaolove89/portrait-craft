"""Desktop heavy AI runtime: hardware profiling, VRAM LRU pool, map cache, and model center."""

from portrait_craft.ai_runtime.cache import AssetMapCache, compute_array_sha256
from portrait_craft.ai_runtime.hardware import (
    CapabilitySlot,
    GPUDeviceInfo,
    HardwareProfiler,
    HardwareSnapshot,
    HardwareTier,
    TierMode,
    TierProfile,
    build_tier_profiles,
)
from portrait_craft.ai_runtime.manager import (
    DownloadProgress,
    ModelManager,
    ModelSecurityError,
    RuntimeConfig,
)
from portrait_craft.ai_runtime.manifest import (
    ModelCatalog,
    ModelSpec,
    load_builtin_manifest,
)
from portrait_craft.ai_runtime.pool import (
    LoadedSession,
    ModelOomError,
    ModelPool,
    PoolStats,
)

__all__ = [
    "AssetMapCache",
    "CapabilitySlot",
    "DownloadProgress",
    "GPUDeviceInfo",
    "HardwareProfiler",
    "HardwareSnapshot",
    "HardwareTier",
    "LoadedSession",
    "ModelCatalog",
    "ModelManager",
    "ModelOomError",
    "ModelPool",
    "ModelSecurityError",
    "ModelSpec",
    "PoolStats",
    "RuntimeConfig",
    "TierMode",
    "TierProfile",
    "build_tier_profiles",
    "compute_array_sha256",
    "load_builtin_manifest",
]
