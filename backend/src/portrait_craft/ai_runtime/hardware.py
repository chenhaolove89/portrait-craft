"""Cross-platform GPU/RAM/ORT hardware profiling and T0-T3 tier auto-routing."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

HardwareTier = Literal["lite", "standard", "pro", "ultra"]
TierMode = Literal["auto", "lite", "standard", "pro", "ultra"]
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
)

TIER_ORDER: tuple[HardwareTier, ...] = ("lite", "standard", "pro", "ultra")
TIER_CODE_MAP: dict[HardwareTier, Literal["T0", "T1", "T2", "T3"]] = {
    "lite": "T0",
    "standard": "T1",
    "pro": "T2",
    "ultra": "T3",
}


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


class TierProfile(BaseModel):
    """Execution parameters, VRAM budget, and default slot model IDs for a tier."""

    tier: HardwareTier
    tier_code: Literal["T0", "T1", "T2", "T3"]
    label: str
    summary: str
    vram_budget_mb: int = Field(ge=0)
    max_loaded_models: int = Field(ge=1)
    keep_resident: bool = False
    tile_size: int = Field(ge=256, le=2048)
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
    active_profile: TierProfile
    profiles: dict[HardwareTier, TierProfile]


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
        try:
            res = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip().isdigit():
                total = int(res.stdout.strip()) // (1024 * 1024)
                return total, max(1024, int(total * 0.65))
        except Exception:
            pass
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
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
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
    try:
        res = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        brand = res.stdout.strip()
        if res.returncode == 0 and brand:
            return brand
    except Exception:
        pass
    return None


def _default_ort_probe() -> tuple[bool, str | None, list[str]]:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        return True, getattr(ort, "__version__", None), list(ort.get_available_providers())
    except Exception:
        return False, None, []


def _default_gpu_probe(
    ram_total_mb: int, available_providers: list[str],
) -> GPUDeviceInfo:
    nv = _probe_nvidia_smi()
    if nv is not None:
        if "CUDAExecutionProvider" in available_providers:
            nv.backend = "cuda"
        elif "DmlExecutionProvider" in available_providers:
            nv.backend = "directml"
        return nv

    if platform.system().lower() == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        unified_vram = max(2048, int(ram_total_mb * 0.65))
        has_coreml = "CoreMLExecutionProvider" in available_providers
        chip_brand = _probe_apple_silicon_chip()
        gpu_name = f"{chip_brand} Unified GPU" if chip_brand else "Apple Silicon Unified GPU"
        return GPUDeviceInfo(
            name=gpu_name,
            vendor="apple",
            vram_total_mb=unified_vram,
            vram_free_mb=int(unified_vram * 0.75),
            discrete=ram_total_mb >= 16384,
            fp16_supported=True,
            bf16_supported=True,
            backend="coreml" if has_coreml else "cpu",
        )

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


def recommend_tier(gpu: GPUDeviceInfo, ram_total_mb: int) -> HardwareTier:
    """Classify hardware into T0 (lite) .. T3 (ultra) without hardcoding any single GPU."""
    if ram_total_mb > 0 and ram_total_mb < 12288 and gpu.vram_total_mb < 4096:
        return "lite"

    vram = gpu.vram_total_mb
    if gpu.vendor == "apple":
        if ram_total_mb >= 32768 and gpu.backend == "coreml":
            return "ultra"
        if ram_total_mb >= 16384:
            return "pro"
        if ram_total_mb >= 12288:
            return "standard"
        return "lite"

    if not gpu.discrete and vram < 3584:
        return "lite"
    if vram >= 15360:
        return "ultra"
    if vram >= 7680:
        return "pro"
    if vram >= 3584:
        return "standard"
    return "lite"


def build_tier_profiles(gpu: GPUDeviceInfo) -> dict[HardwareTier, TierProfile]:
    """Build hardware-adapted T0-T3 profiles including dynamic VRAM budgets."""
    vram = gpu.vram_total_mb
    # Pro tier (8-12GB): cap at <= 5632 MB (5.5 GB) for 8 GB GPUs like RTX 2080,
    # or <= 8704 MB (8.5 GB) for 10-12 GB cards.
    if vram >= 10240:
        pro_budget = 8704
    elif vram > 0:
        pro_budget = min(5632, max(4096, int(vram * 0.70)))
    else:
        pro_budget = 5632

    if vram >= 20480:
        ultra_budget = min(20480, int(vram * 0.82))
    elif vram >= 15360:
        ultra_budget = min(14336, int(vram * 0.85))
    else:
        ultra_budget = 14336

    return {
        "lite": TierProfile(
            tier="lite",
            tier_code="T0",
            label="T0 · 轻量兼容档 (Lite)",
            summary="无独显 / 核显 / < 4 GB VRAM：CPU + MediaPipe v3 底座，可选轻量 SCRFD-2.5G 人脸检出、INT8 深度、MI-GAN 修复与物理低频重打光。",
            vram_budget_mb=512,
            max_loaded_models=1,
            keep_resident=False,
            tile_size=512,
            recommended_models={
                "matte": None,
                "face_parsing": None,
                "human_parsing": None,
                "face_detector": "scrfd-2-5g-kps",
                "demographics": None,
                "scene_parsing": None,
                "depth": "depth-anything-v2-small-int8",
                "inpaint": "migan-inpaint-512",
                "relight": None,
                "restore": None,
                "face_restore": None,
            },
        ),
        "standard": TierProfile(
            tier="standard",
            tier_code="T1",
            label="T1 · 均衡标准档 (Standard)",
            summary="4 ~ 6 GB VRAM：显存上限 ≤ 3.2 GB 严格串行 LRU，11 槽位齐备（BiRefNet-lite + BiSeNet + Sapiens-INT8 + SCRFD-2.5G + ViT 年龄性别 + ADE20K-Q8 + Depth + MI-GAN + MoGe-2 + SCUNet + CodeFormer）。",
            vram_budget_mb=3276,
            max_loaded_models=1,
            keep_resident=False,
            tile_size=512,
            recommended_models={
                "matte": "birefnet-lite-fp16",
                "face_parsing": "bisenet-face-parsing",
                "human_parsing": "sapiens-seg-03b-int8",
                "face_detector": "scrfd-2-5g-kps",
                "demographics": "vit-age-gender-base",
                "scene_parsing": "segformer-b5-ade20k-q8",
                "depth": "depth-anything-v2-small-fp16",
                "inpaint": "migan-inpaint-512",
                "relight": "moge-2-vits-normal",
                "restore": "scunet-psnr-denoise",
                "face_restore": "codeformer-fp16",
            },
        ),
        "pro": TierProfile(
            tier="pro",
            tier_code="T2",
            label="T2 · 专业高画质档 (Pro)",
            summary="8 ~ 12 GB VRAM（8G 上限 ≤ 5.5 GB / 12G 上限 ≤ 8.5 GB）：全 11 槽位重型就绪（BiRefNet + SegFormer 五官 + Sapiens 28 类全身 + SCRFD-10G + ViT 年龄性别 + ADE20K 全景 + Depth + LaMa + MoGe-2 + SCUNet + CodeFormer）。",
            vram_budget_mb=pro_budget,
            max_loaded_models=4 if vram >= 10240 else 3,
            keep_resident=False,
            tile_size=768,
            recommended_models={
                "matte": "birefnet-portrait-fp16",
                "face_parsing": "segformer-b5-face-parsing-fp16",
                "human_parsing": "sapiens-seg-03b-fp16",
                "face_detector": "scrfd-10g-kps",
                "demographics": "vit-age-gender-base",
                "scene_parsing": "segformer-b5-ade20k-fp16",
                "depth": "depth-anything-v2-base-fp16",
                "inpaint": "lama-inpaint-large",
                "relight": "moge-2-vits-normal",
                "restore": "scunet-psnr-denoise",
                "face_restore": "codeformer-fp16",
            },
        ),
        "ultra": TierProfile(
            tier="ultra",
            tier_code="T3",
            label="T3 · 旗舰满血档 (Ultra)",
            summary="16 ~ 24 GB+ VRAM：核心模型常驻零切换，全 11 槽位旗舰满配（BiRefNet-HR + SegFormer-B5 + Sapiens-0.6B 全身 + SCRFD-34G + ViT 年龄性别 + ADE20K 全景 + Depth Large + LaMa + Sapiens 法线 + NAFNet-64 + CodeFormer FP32）。",
            vram_budget_mb=ultra_budget,
            max_loaded_models=6,
            keep_resident=True,
            tile_size=1024,
            recommended_models={
                "matte": "birefnet-hr-matting",
                "face_parsing": "segformer-b5-face-parsing-fp16",
                "human_parsing": "sapiens-seg-06b-fp16",
                "face_detector": "scrfd-34g-kps",
                "demographics": "vit-age-gender-base",
                "scene_parsing": "segformer-b5-ade20k-fp16",
                "depth": "depth-anything-v2-large-fp16",
                "inpaint": "lama-inpaint-large",
                "relight": "sapiens-normal-03b-fp16",
                "restore": "nafnet-sidd-width64",
                "face_restore": "codeformer-fp32",
            },
        ),
    }


class HardwareProfiler:
    """Detects hardware capabilities and resolves active T0-T3 profiles."""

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

    def profile(self, *, tier_override: TierMode = "auto") -> HardwareSnapshot:
        ram_total_mb, ram_available_mb = self._ram_probe()
        ort_available, ort_version, providers = self._ort_probe()
        gpu = self._gpu_probe(ram_total_mb, providers)
        selected_provider = select_execution_provider(gpu, providers)
        recommended = recommend_tier(gpu, ram_total_mb)
        effective: HardwareTier = recommended if tier_override == "auto" else tier_override
        profiles = build_tier_profiles(gpu)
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
            active_profile=profiles[effective],
            profiles=profiles,
        )
