"""Cross-platform GPU/RAM/ORT hardware profiling and T0-T6 local/cloud tier auto-routing."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

HardwareTier = Literal[
    "lite",            # T0: 无独显 / < 4 GB (< 3584 MB)
    "standard",        # T1: 4 – 6 GB (3584 – 7167 MB)
    "pro",             # T2: 8 GB (7168 – 10751 MB)
    "pro_max",         # T3: 12 GB (10752 – 14847 MB)
    "ultra",           # T4: 16 GB & 24 GB (>= 14848 MB; ultra_memory_class distinguishes 16gb vs 24gb_plus)
    "cloud_studio",    # T5: 云端 40 – 48 GB (36 – 75 GB remote GPU)
    "cloud_flagship",  # T6: 云端 80 – 141 GB+ (>= 76 GB remote GPU)
]
TierMode = Literal[
    "auto",
    "lite",
    "standard",
    "pro",
    "pro_max",
    "ultra",
    "cloud_studio",
    "cloud_flagship",
]
TierCode = Literal["T0", "T1", "T2", "T3", "T4", "T5", "T6"]
UltraMemoryClass = Literal["16gb", "24gb_plus"]

CapabilitySlot = Literal[
    "matte",
    "face_parsing",
    "human_parsing",
    "face_detector",
    "demographics",
    "scene_parsing",
    "depth",
    "inpaint",
    "relight",
    "restore",
    "face_restore",
    "face_embed",
    "body_pose",
    "interactive_seg",
    "generative_retouch",
    "generative_edit",
    "generative_relight",
    "neural_color_match",
    "culling_iq",
    "vlm_agent",
]
ALL_CAPABILITY_SLOTS: tuple[CapabilitySlot, ...] = (
    "matte",
    "face_parsing",
    "human_parsing",
    "face_detector",
    "demographics",
    "scene_parsing",
    "depth",
    "inpaint",
    "relight",
    "restore",
    "face_restore",
    "face_embed",
    "body_pose",
    "interactive_seg",
    "generative_retouch",
    "generative_edit",
    "generative_relight",
    "neural_color_match",
    "culling_iq",
    "vlm_agent",
)

LOCAL_TIER_ORDER: tuple[HardwareTier, ...] = (
    "lite",
    "standard",
    "pro",
    "pro_max",
    "ultra",
)
CLOUD_TIER_ORDER: tuple[HardwareTier, ...] = (
    "cloud_studio",
    "cloud_flagship",
)
TIER_ORDER: tuple[HardwareTier, ...] = (*LOCAL_TIER_ORDER, *CLOUD_TIER_ORDER)
TIER_CODE_MAP: dict[HardwareTier, TierCode] = {
    "lite": "T0",
    "standard": "T1",
    "pro": "T2",
    "pro_max": "T3",
    "ultra": "T4",
    "cloud_studio": "T5",
    "cloud_flagship": "T6",
}

# Shared local & cloud VRAM classification thresholds (MB), tolerant of driver-reported overhead.
LOCAL_STANDARD_MIN_MB = 3584
LOCAL_PRO_MIN_MB = 7168
LOCAL_PRO_MAX_MIN_MB = 10752
LOCAL_ULTRA_MIN_MB = 14848
ULTRA_24GB_PLUS_MIN_MB = 21504
WORKSTATION_32GB_MIN_MB = 28672
CLOUD_ULTRA_24G_MIN_MB = 20480
CLOUD_STUDIO_MIN_MB = 36864
CLOUD_FLAGSHIP_MIN_MB = 77824


class GPUDeviceInfo(BaseModel):
    """Detected primary graphics accelerator or CPU fallback."""

    name: str = "CPU Fallback"
    vendor: Literal["nvidia", "amd", "intel", "apple", "cpu", "unknown"] = "cpu"
    vram_total_mb: int = Field(default=0, ge=0)
    vram_free_mb: int = Field(default=0, ge=0)
    discrete: bool = False
    compute_capability: str | None = None
    fp16_supported: bool = False
    bf16_supported: bool = False
    backend: Literal["cuda", "directml", "coreml", "cpu"] = "cpu"


def parse_compute_capability(raw: str | None) -> tuple[int, int] | None:
    """Parse CUDA compute capability string like '7.5' or '8.9' into (major, minor)."""
    if not raw:
        return None
    parts = raw.strip().split(".")
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def is_turing_or_older(gpu: GPUDeviceInfo) -> bool:
    """Return True when NVIDIA GPU is Turing (sm_75, e.g. RTX 2080) or older without native BF16/FA2."""
    if gpu.vendor != "nvidia":
        return False
    cc = parse_compute_capability(gpu.compute_capability)
    if cc is not None:
        return cc < (8, 0)
    return not gpu.bf16_supported


def is_blackwell_or_newer(gpu: GPUDeviceInfo) -> bool:
    """Return True for NVIDIA Blackwell (sm_100/sm_120, e.g. RTX 5090 / RTX PRO 6000) requiring CUDA 12.8+."""
    if gpu.vendor != "nvidia":
        return False
    cc = parse_compute_capability(gpu.compute_capability)
    return cc is not None and cc >= (10, 0)


class TierProfile(BaseModel):
    """Execution parameters, VRAM budget, and default commercial-safe slot model IDs for a tier."""

    tier: HardwareTier
    tier_code: TierCode
    label: str
    summary: str
    vram_budget_mb: int = Field(ge=0)
    max_loaded_models: int = Field(ge=1)
    keep_resident: bool = False
    tile_size: int = Field(ge=256, le=2048)
    ultra_memory_class: UltraMemoryClass | None = None
    is_cloud: bool = False
    recommended_models: dict[CapabilitySlot, str | None]


class HardwareSnapshot(BaseModel):
    """Complete hardware probe + recommended and active tier configuration."""

    os_name: str
    arch: str
    cpu_count: int
    ram_total_mb: int
    ram_available_mb: int
    gpu: GPUDeviceInfo
    ort_available: bool
    ort_version: str | None = None
    available_providers: list[str] = Field(default_factory=list)
    selected_provider: str = "CPUExecutionProvider"
    recommended_tier: HardwareTier
    effective_tier: HardwareTier
    tier_override: TierMode = "auto"
    ultra_memory_class: UltraMemoryClass | None = None
    active_profile: TierProfile
    profiles: dict[HardwareTier, TierProfile]


def _mac_sysctl(name: bytes) -> bytes:
    """Read small, fixed hardware properties without forking the multi-threaded editor."""
    try:
        query = ctypes.CDLL(None).sysctlbyname
        query.argtypes = [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p, ctypes.c_size_t,
        ]
        query.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(256)
        size = ctypes.c_size_t(len(buf))
        if query(name, buf, ctypes.byref(size), None, 0) == 0 and 0 < size.value <= len(buf):
            return buf.raw[:size.value]
    except (OSError, AttributeError):
        pass
    return b""


def live_apple_memory(snapshot: HardwareSnapshot) -> HardwareSnapshot:
    """Sample changing counters without mutating the configured hardware or model budget."""
    from portrait_craft.core.metal_lut import device_info, memory_info

    ram, metal = memory_info(), device_info()
    available = snapshot.ram_available_mb
    gpu = snapshot.gpu
    if ram is not None:
        available = min(snapshot.ram_total_mb, ram[0])
    if metal is not None and metal[0] > 0:
        free = max(0, min(gpu.vram_total_mb, metal[0]) - metal[1])
        gpu = gpu.model_copy(update={"vram_free_mb": free})
    return snapshot.model_copy(update={"ram_available_mb": available, "gpu": gpu})


def _default_ram_probe() -> tuple[int, int]:
    """Return (total_mb, available_mb) across Windows, Linux, and macOS."""
    system = platform.system().lower()
    if system == "windows":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return (
                    int(stat.ullTotalPhys // (1024 * 1024)),
                    int(stat.ullAvailPhys // (1024 * 1024)),
                )
        except Exception:
            pass
    elif system == "linux":
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.split(":")
                    if len(parts) != 2:
                        continue
                    key = parts[0].strip()
                    nums = [tok for tok in parts[1].strip().split() if tok.isdigit()]
                    if nums:
                        info[key] = int(nums[0]) // 1024
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            if total > 0:
                return total, avail
        except OSError:
            pass
    elif system == "darwin":
        raw = _mac_sysctl(b"hw.memsize")
        # hw.memsize is a uint64_t on Apple Silicon. Never assume 16 GiB on probe failure.
        if len(raw) != 8 or (total := int.from_bytes(raw, "little") >> 20) == 0:
            return 0, 0
        from portrait_craft.core.metal_lut import memory_info

        memory = memory_info()
        return total, min(total, memory[0]) if memory is not None else int(total * 0.65)
    return 16384, 8192


def _parse_compute_cap(raw: str | None) -> tuple[bool, bool]:
    if not raw:
        return False, False
    try:
        major, minor = (int(part) for part in raw.strip().split(".")[:2])
    except ValueError:
        return False, False
    fp16 = (major > 7) or (major == 7 and minor >= 0) or (major == 6 and minor == 0)
    bf16 = major >= 8
    return fp16, bf16


def _windows_no_window_kwargs() -> dict[str, int]:
    """Prevent Windows console window flashes when console=False sidecar spawns CLI probes."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _probe_nvidia_smi() -> GPUDeviceInfo | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        res = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
            **_windows_no_window_kwargs(),
        )
    except Exception:
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None

    best: GPUDeviceInfo | None = None
    for line in res.stdout.strip().splitlines():
        cols = [col.strip() for col in line.split(",")]
        if len(cols) < 3:
            continue
        name = cols[0]
        try:
            total_mb = int(float(cols[1]))
            free_mb = int(float(cols[2]))
        except ValueError:
            continue
        cap = cols[3] if len(cols) >= 4 and cols[3] not in {"", "[N/A]"} else None
        fp16, bf16 = _parse_compute_cap(cap)
        candidate = GPUDeviceInfo(
            name=name,
            vendor="nvidia",
            vram_total_mb=max(0, total_mb),
            vram_free_mb=max(0, free_mb),
            discrete=total_mb >= 2048,
            compute_capability=cap,
            fp16_supported=fp16,
            bf16_supported=bf16,
            backend="cuda",
        )
        if best is None or candidate.vram_total_mb > best.vram_total_mb:
            best = candidate
    return best


def _probe_windows_adapter() -> GPUDeviceInfo | None:
    if platform.system().lower() != "windows":
        return None
    try:
        cmd = (
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,AdapterRAM | ConvertTo-Json -Compress"
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
            **_windows_no_window_kwargs(),
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        import json

        raw = json.loads(res.stdout)
        items = raw if isinstance(raw, list) else [raw]
        best: GPUDeviceInfo | None = None
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("Name") or "").strip()
            if not name:
                continue
            lower = name.lower()
            if "basic display" in lower or "virtual" in lower:
                continue
            ram_bytes = int(item.get("AdapterRAM") or 0)
            vram_mb = max(0, ram_bytes // (1024 * 1024))
            vendor: Literal["nvidia", "amd", "intel", "apple", "cpu", "unknown"] = "unknown"
            if "nvidia" in lower:
                vendor = "nvidia"
            elif "amd" in lower or "radeon" in lower:
                vendor = "amd"
            elif "intel" in lower:
                vendor = "intel"
            is_igpu = any(
                tag in lower for tag in ("uhd graphics", "iris", "vega", "radeon(tm) graphics")
            )
            discrete = (vendor in {"nvidia", "amd"} or "arc " in lower) and not is_igpu and vram_mb >= 3072
            candidate = GPUDeviceInfo(
                name=name,
                vendor=vendor,
                vram_total_mb=vram_mb,
                vram_free_mb=int(vram_mb * 0.8),
                discrete=discrete,
                fp16_supported=discrete,
                bf16_supported=False,
                backend="directml" if discrete or vendor in {"amd", "intel"} else "cpu",
            )
            if best is None or (candidate.discrete, candidate.vram_total_mb) > (
                best.discrete,
                best.vram_total_mb,
            ):
                best = candidate
        return best
    except Exception:
        return None


def _probe_apple_silicon_chip() -> str | None:
    """Read real Apple Silicon chip name (e.g. 'Apple M3 Pro') via sysctl on macOS."""
    if platform.system().lower() != "darwin":
        return None
    brand = _mac_sysctl(b"machdep.cpu.brand_string").partition(b"\0")[0]
    return brand.decode("utf-8", errors="replace").strip() or None


def _default_ort_probe() -> tuple[bool, str | None, list[str]]:
    try:
        from portrait_craft.ai_runtime.cuda_loader import preload_nvidia_cuda_runtime

        # Register already-extracted CUDA caches immediately, but never stall cold server boot
        # on multi-gigabyte LZMA decompression before Uvicorn opens its HTTP port.
        preload_nvidia_cuda_runtime(extract_archive=False)
        import onnxruntime as ort  # type: ignore[import-not-found]

        return True, getattr(ort, "__version__", None), list(ort.get_available_providers())
    except Exception:
        return False, None, []


def _default_gpu_probe(
    ram_total_mb: int, available_providers: list[str],
) -> GPUDeviceInfo:
    if platform.system().lower() == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        from portrait_craft.core.metal_lut import device_info

        recommended, allocated, bf16 = device_info() or (0, 0, False)
        # The GPU and decoded photo buffers share RAM. Keep the existing 65% cap even
        # if Metal reports a larger working set. This is a budget, not dedicated VRAM.
        unified_vram = max(2048, int(ram_total_mb * 0.65))
        if recommended > 0:
            unified_vram = min(unified_vram, recommended)
        has_coreml = "CoreMLExecutionProvider" in available_providers
        chip_brand = _probe_apple_silicon_chip()
        gpu_name = f"{chip_brand} Unified GPU" if chip_brand else "Apple Silicon Unified GPU"
        return GPUDeviceInfo(
            name=gpu_name,
            vendor="apple",
            vram_total_mb=unified_vram,
            vram_free_mb=max(0, unified_vram - allocated) if recommended else int(unified_vram * 0.75),
            discrete=False,
            fp16_supported=True,
            bf16_supported=bf16,
            backend="coreml" if has_coreml else "cpu",
        )

    nv = _probe_nvidia_smi()
    if nv is not None:
        if "CUDAExecutionProvider" in available_providers:
            nv.backend = "cuda"
        elif "DmlExecutionProvider" in available_providers:
            nv.backend = "directml"
        return nv

    win_gpu = _probe_windows_adapter()
    if win_gpu is not None:
        return win_gpu

    return GPUDeviceInfo(
        name=platform.processor() or "CPU Execution",
        vendor="cpu",
        vram_total_mb=0,
        vram_free_mb=0,
        discrete=False,
        fp16_supported=False,
        bf16_supported=False,
        backend="cpu",
    )


def select_execution_provider(
    gpu: GPUDeviceInfo,
    available_providers: list[str],
) -> str:
    """Pick the best ONNX Runtime provider aligned with detected hardware."""
    if not available_providers:
        if gpu.backend == "cuda":
            return "CUDAExecutionProvider"
        if gpu.backend == "directml":
            return "DmlExecutionProvider"
        if gpu.backend == "coreml":
            return "CoreMLExecutionProvider"
        return "CPUExecutionProvider"

    preferred: list[str]
    if gpu.vendor == "nvidia":
        preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    elif gpu.vendor == "apple":
        preferred = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    elif gpu.vendor in {"amd", "intel"}:
        preferred = ["DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        preferred = [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]
    for candidate in preferred:
        if candidate in available_providers:
            return candidate
    return available_providers[0]


def is_cloud_tier(tier: HardwareTier) -> bool:
    """Return True when `tier` represents a remote cloud studio/flagship GPU class."""
    return tier in ("cloud_studio", "cloud_flagship")


def resolve_ultra_memory_class(vram_total_mb: int) -> UltraMemoryClass | None:
    """Distinguish 16 GB vs 24 GB+ class GPUs within the T4 (`ultra`) tier."""
    if vram_total_mb >= ULTRA_24GB_PLUS_MIN_MB:
        return "24gb_plus"
    if vram_total_mb >= LOCAL_ULTRA_MIN_MB:
        return "16gb"
    return None


def recommend_cloud_tier(vram_total_mb: int) -> tuple[HardwareTier, UltraMemoryClass | None]:
    """Map remote cloud GPU VRAM reported by `GET /v1/capabilities` to shared T0-T6 tiers."""
    if vram_total_mb >= CLOUD_FLAGSHIP_MIN_MB:
        return "cloud_flagship", None
    if vram_total_mb >= CLOUD_STUDIO_MIN_MB:
        return "cloud_studio", None
    if vram_total_mb >= CLOUD_ULTRA_24G_MIN_MB:
        return "ultra", "24gb_plus"
    if vram_total_mb >= LOCAL_ULTRA_MIN_MB:
        return "ultra", "16gb"
    if vram_total_mb >= LOCAL_PRO_MAX_MIN_MB:
        return "pro_max", None
    if vram_total_mb >= LOCAL_PRO_MIN_MB:
        return "pro", None
    if vram_total_mb >= LOCAL_STANDARD_MIN_MB:
        return "standard", None
    return "lite", None


def recommend_tier(gpu: GPUDeviceInfo, ram_total_mb: int) -> HardwareTier:
    """Classify local hardware into T0 (lite) .. T4 (ultra) using shared dual-track thresholds."""
    if ram_total_mb > 0 and ram_total_mb < 12288 and gpu.vram_total_mb < 4096:
        return "lite"

    vram = gpu.vram_total_mb
    if gpu.vendor == "apple":
        if ram_total_mb >= 32768 and gpu.backend == "coreml":
            return "ultra"
        if ram_total_mb >= 24576 and gpu.backend == "coreml":
            return "pro_max"
        if ram_total_mb >= 16384:
            return "pro"
        if ram_total_mb >= 12288:
            return "standard"
        return "lite"

    if not gpu.discrete and vram < LOCAL_STANDARD_MIN_MB:
        return "lite"
    if vram >= LOCAL_ULTRA_MIN_MB:
        return "ultra"
    if vram >= LOCAL_PRO_MAX_MIN_MB:
        return "pro_max"
    if vram >= LOCAL_PRO_MIN_MB:
        return "pro"
    if vram >= LOCAL_STANDARD_MIN_MB:
        return "standard"
    return "lite"


def _empty_slot_map(**overrides: str | None) -> dict[CapabilitySlot, str | None]:
    base: dict[CapabilitySlot, str | None] = {slot: None for slot in ALL_CAPABILITY_SLOTS}
    for slot, model_id in overrides.items():
        base[slot] = model_id  # type: ignore[index]
    return base


def build_tier_profiles(gpu: GPUDeviceInfo) -> dict[HardwareTier, TierProfile]:
    """Build hardware-adapted T0-T6 commercial-safe profiles with dynamic VRAM budgets."""
    vram = gpu.vram_total_mb

    # T2 (8 GB, e.g. RTX 2080): ONNX pool budget <= 6144 MB (5.5-6.0 GB); sd-cli uses exclusive lease.
    if vram >= LOCAL_PRO_MIN_MB:
        pro_budget = min(6144, max(4096, int(vram * 0.75)))
    elif vram > 0:
        pro_budget = min(5632, max(4096, int(vram * 0.70)))
    else:
        pro_budget = 6144

    # T3 (12 GB, e.g. RTX 3060 12G / 4070): <= 9728 MB.
    pro_max_budget = min(9728, max(8192, int(vram * 0.80))) if vram >= LOCAL_PRO_MAX_MIN_MB else 9728

    # T4 (16 GB vs 24 GB vs 32 GB Workstation such as RTX 5090):
    ultra_class: UltraMemoryClass = "24gb_plus" if vram >= ULTRA_24GB_PLUS_MIN_MB else "16gb"
    if vram >= WORKSTATION_32GB_MIN_MB:
        # 32 GB workstation GPUs (e.g. RTX 5090 32GB): keep full commercial perception stack hot-resident.
        ultra_budget = min(29696, max(24576, int(vram * 0.88)))
        ultra_max_models = 9
    elif ultra_class == "24gb_plus":
        ultra_budget = min(21504, max(18432, int(vram * 0.88)))
        ultra_max_models = 6
    else:
        ultra_budget = min(14336, max(12288, int(vram * 0.85))) if vram >= LOCAL_ULTRA_MIN_MB else 14336
        ultra_max_models = 4

    # T5 (Cloud Studio 40-48 GB) & T6 (Cloud Flagship 80-141 GB+).
    cloud_studio_budget = (
        min(44000, max(36000, int(vram * 0.88))) if vram >= CLOUD_STUDIO_MIN_MB else 36000
    )
    cloud_flagship_budget = (
        min(135000, max(76000, int(vram * 0.90))) if vram >= CLOUD_FLAGSHIP_MIN_MB else 76000
    )

    return {
        "lite": TierProfile(
            tier="lite",
            tier_code="T0",
            label="T0 · 轻量兼容档 (Lite)",
            summary="无独显、核显或显存低于 4 GB，按需运行纯商用轻量模型。",
            vram_budget_mb=512,
            max_loaded_models=1,
            keep_resident=False,
            tile_size=512,
            recommended_models=_empty_slot_map(
                face_detector="yunet-face-detector",
                depth="depth-anything-v2-small-int8",
                inpaint="migan-inpaint-512",
            ),
        ),
        "standard": TierProfile(
            tier="standard",
            tier_code="T1",
            label="T1 · 均衡标准档 (Standard)",
            summary="4～6 GB 显存，严串行调度单个商用 ONNX 推理会话。",
            vram_budget_mb=3276,
            max_loaded_models=1,
            keep_resident=False,
            tile_size=512,
            recommended_models=_empty_slot_map(
                matte="birefnet-lite-fp16",
                human_parsing="schp-atr-18-int8",
                face_detector="yunet-face-detector",
                demographics="fairface-age-vit-int8",
                scene_parsing="upernet-convnext-tiny-ade20k",
                depth="depth-anything-v3-small-int8",
                inpaint="migan-inpaint-512",
                relight="metric3d-v2-vits-normal-fp16",
                restore="scunet-psnr-denoise",
                interactive_seg="sam2-1-hiera-tiny",
                culling_iq="siglip2-base-vision-fp16",
            ),
        ),
        "pro": TierProfile(
            tier="pro",
            tier_code="T2",
            label="T2 · 专业高画质档 (Pro · 8GB)",
            summary="8 GB 独显（如 RTX 2080/3070/4060），严串行 + 独占租约运行商用高画质栈。",
            vram_budget_mb=pro_budget,
            max_loaded_models=3,
            keep_resident=False,
            tile_size=768,
            recommended_models=_empty_slot_map(
                matte="birefnet-portrait-fp16",
                human_parsing="schp-atr-18-int8",
                face_detector="yunet-face-detector",
                demographics="fairface-age-vit-fp16",
                scene_parsing="upernet-convnext-tiny-ade20k",
                depth="depth-anything-v3-mono-large-q4f16",
                inpaint="lama-inpaint-large",
                relight="metric3d-v2-vits-normal-fp16",
                restore="scunet-psnr-denoise",
                interactive_seg="sam2-1-hiera-tiny",
                culling_iq="siglip2-base-vision-fp16",
                vlm_agent="gemma-4-e4b-q4km",
            ),
        ),
        "pro_max": TierProfile(
            tier="pro_max",
            tier_code="T3",
            label="T3 · 进阶大显存档 (Pro Max · 12GB)",
            summary="12 GB 独显（如 RTX 3060 12G / 4070），支持全精度 DA3/Metric3D/NAFNet 与轻模型驻留。",
            vram_budget_mb=pro_max_budget,
            max_loaded_models=4,
            keep_resident=False,
            tile_size=768,
            recommended_models=_empty_slot_map(
                matte="birefnet-portrait-fp16",
                human_parsing="schp-atr-18-int8",
                face_detector="yunet-face-detector",
                demographics="fairface-age-vit-fp16",
                scene_parsing="upernet-convnext-tiny-ade20k",
                depth="depth-anything-v3-mono-large-fp16",
                inpaint="lama-inpaint-large",
                relight="metric3d-v2-vitl-normal-fp16",
                restore="nafnet-sidd-width64",
                interactive_seg="sam2-1-hiera-tiny",
                culling_iq="siglip2-large-vision-fp16",
                vlm_agent="qwen3-vl-8b-q4km",
            ),
        ),
        "ultra": TierProfile(
            tier="ultra",
            tier_code="T4",
            label="T4 · 旗舰满血档 (Ultra · 16–32GB)",
            summary="16～32 GB 独显（含 RTX 5090 32GB）或云端 L4 24G，多模型热驻留并解锁 2K 抠图与商用引擎。",
            vram_budget_mb=ultra_budget,
            max_loaded_models=ultra_max_models,
            keep_resident=True,
            tile_size=1024,
            ultra_memory_class=ultra_class,
            recommended_models=_empty_slot_map(
                matte="birefnet-hr-matting",
                human_parsing="schp-atr-18-int8",
                face_detector="yunet-face-detector",
                demographics="fairface-age-vit-fp16",
                scene_parsing="upernet-convnext-tiny-ade20k",
                depth="depth-anything-v3-mono-large-fp16",
                inpaint="lama-inpaint-large",
                relight="metric3d-v2-vitl-normal-fp16",
                restore="nafnet-sidd-width64",
                interactive_seg="sam2-1-hiera-tiny",
                generative_edit="qwen-image-edit-2511-q4km",
                culling_iq="siglip2-so400m-vision-fp16",
                vlm_agent="gemma-4-26b-a4b-q4km",
            ),
        ),
        "cloud_studio": TierProfile(
            tier="cloud_studio",
            tier_code="T5",
            label="T5 · 云端影棚档 (Cloud Studio · 40–48GB)",
            summary="云端 A100 40G / L40S / A6000，全精度商用感知常驻 + SeedVR2-7B / Qwen-Edit-2511 BF16。",
            vram_budget_mb=cloud_studio_budget,
            max_loaded_models=8,
            keep_resident=True,
            tile_size=1536,
            is_cloud=True,
            recommended_models=_empty_slot_map(
                matte="birefnet-hr-matting",
                human_parsing="schp-atr-18-int8",
                face_detector="yunet-face-detector",
                demographics="fairface-age-vit-fp16",
                scene_parsing="upernet-convnext-tiny-ade20k",
                depth="depth-anything-v3-mono-large-fp16",
                inpaint="lama-inpaint-large",
                relight="metric3d-v2-vitl-normal-fp16",
                restore="seedvr2-7b-q8",
                interactive_seg="sam2-1-hiera-tiny",
                generative_edit="qwen-image-edit-2511-bf16",
                culling_iq="siglip2-so400m-vision-fp16",
                vlm_agent="gemma-4-31b-q8",
            ),
        ),
        "cloud_flagship": TierProfile(
            tier="cloud_flagship",
            tier_code="T6",
            label="T6 · 云端旗舰档 (Cloud Flagship · 80–141GB+)",
            summary="云端 G4 RTX PRO 6000 96G / A100 80G / H100 80G，零换出多模型热驻留高并发商用流水线。",
            vram_budget_mb=cloud_flagship_budget,
            max_loaded_models=12,
            keep_resident=True,
            tile_size=2048,
            is_cloud=True,
            recommended_models=_empty_slot_map(
                matte="birefnet-hr-matting",
                human_parsing="schp-atr-18-int8",
                face_detector="yunet-face-detector",
                demographics="fairface-age-vit-fp16",
                scene_parsing="upernet-convnext-tiny-ade20k",
                depth="depth-anything-v3-mono-large-fp16",
                inpaint="lama-inpaint-large",
                relight="metric3d-v2-vitl-normal-fp16",
                restore="seedvr2-7b-q8",
                interactive_seg="sam2-1-hiera-tiny",
                generative_edit="qwen-image-edit-2511-bf16",
                culling_iq="siglip2-so400m-vision-fp16",
                vlm_agent="gemma-4-31b-q8",
            ),
        ),
    }


class HardwareProfiler:
    """Detects hardware capabilities and resolves active T0-T6 profiles."""

    def __init__(
        self,
        *,
        ram_probe: Callable[[], tuple[int, int]] | None = None,
        ort_probe: Callable[[], tuple[bool, str | None, list[str]]] | None = None,
        gpu_probe: Callable[[int, list[str]], GPUDeviceInfo] | None = None,
    ) -> None:
        self._ram_probe = ram_probe or _default_ram_probe
        self._ort_probe = ort_probe or _default_ort_probe
        self._gpu_probe = gpu_probe or _default_gpu_probe

    def profile(
        self,
        *,
        tier_override: TierMode = "auto",
        cloud_vram_total_mb: int | None = None,
    ) -> HardwareSnapshot:
        ram_total_mb, ram_available_mb = self._ram_probe()
        ort_available, ort_version, providers = self._ort_probe()
        gpu = self._gpu_probe(ram_total_mb, providers)
        selected_provider = select_execution_provider(gpu, providers)
        if cloud_vram_total_mb is not None and cloud_vram_total_mb > 0:
            recommended, cloud_ultra_class = recommend_cloud_tier(cloud_vram_total_mb)
        else:
            recommended = recommend_tier(gpu, ram_total_mb)
            cloud_ultra_class = None
        effective: HardwareTier = recommended if tier_override == "auto" else tier_override
        profiles = build_tier_profiles(gpu)
        if gpu.vendor == "apple" and gpu.vram_total_mb:
            apple_tiers = {
                "lite": ("轻量兼容", 8),
                "standard": ("均衡标准", 12),
                "pro": ("专业", 16),
                "pro_max": ("专业进阶", 24),
                "ultra": ("旗舰", 32),
            }
            for tier in LOCAL_TIER_ORDER:
                profile = profiles[tier]
                title, ram_gb = apple_tiers[tier]
                profile.label = f"{profile.tier_code} · {title}档"
                profile.summary = f"建议 {ram_gb} GB 统一内存"
                profile.vram_budget_mb = min(profile.vram_budget_mb, gpu.vram_total_mb)
                if ram_total_mb < 24576:
                    profile.max_loaded_models = 1
                    profile.keep_resident = False
        ultra_class = (
            cloud_ultra_class
            if cloud_ultra_class is not None
            else (
                profiles["ultra"].ultra_memory_class
                if effective == "ultra"
                else resolve_ultra_memory_class(gpu.vram_total_mb)
            )
        )
        return HardwareSnapshot(
            os_name=platform.system(),
            arch=platform.machine(),
            cpu_count=os.cpu_count() or 1,
            ram_total_mb=ram_total_mb,
            ram_available_mb=ram_available_mb,
            gpu=gpu,
            ort_available=ort_available,
            ort_version=ort_version,
            available_providers=providers,
            selected_provider=selected_provider,
            recommended_tier=recommended,
            effective_tier=effective,
            tier_override=tier_override,
            ultra_memory_class=ultra_class,
            active_profile=profiles[effective],
            profiles=profiles,
        )
