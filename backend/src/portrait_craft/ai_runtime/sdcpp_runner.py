"""Unified recipe-driven `sd-cli` (stable-diffusion.cpp / GGUF) generative engine.

Generalizes the single-model BeautyGRPO subprocess adapter into a cross-platform,
manifest-driven GGUF runner supporting BeautyGRPO, FLUX.3 Image Klein, Qwen-Image-2.1
(2K + native RGBA), Qwen-Image-Edit-2511, SeedVR2 (3B/7B), and Krea 2 — with automatic
Turing (RTX 2080 sm_75) safety tuning and `ModelPool.exclusive_vram_lease` integration.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from portrait_craft.ai_runtime.apple_cli import APPLE_RUNTIME_DIRS, compatible_apple_cli
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.hardware import (
    GPUDeviceInfo,
    HardwareTier,
    is_turing_or_older,
)
from portrait_craft.ai_runtime.personal_catalog import (
    PersonalModelSpec,
    SdCppRecipeSpec,
    SdCppWeightFile,
)

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.pool import ModelPool

_LOG = logging.getLogger(__name__)
RGBImage = np.ndarray

_BINARY_NAMES = ("sd-cli.exe", "sd-cli")
_RUNTIME_SUBDIRS = (
    Path("."),
    Path("runtime/cuda"),
    Path("runtime/vulkan"),
    Path("runtime/metal"),
    Path("bin"),
)
_SHARED_LIB_SUFFIXES = frozenset({".dll", ".so", ".dylib"})


class SdCppHardwarePlan(BaseModel):
    """Hardware-adapted CLI execution strategy for `sd-cli`."""

    backend: Literal["cuda0", "vulkan", "metal", "cpu"] = "cuda0"
    params_backend: Literal["vram", "cpu", "disk"] = "disk"
    max_vram: str | None = "-0.5"
    max_ram: str | None = "3.5"
    use_mmap: bool = True
    vae_tiling: bool = True
    attention_arg: str = "auto"
    turing_guard_active: bool = False


class SdCppRecipeStatus(BaseModel):
    """Readiness inspection report for one `sd-cli` recipe."""

    model_id: str
    recipe_id: str
    name: str
    slot: str
    license: str
    license_tier: str
    commercial_ok: bool
    fusion_mode: str
    runtime_ready: bool
    weights_ready: bool
    ready: bool
    missing_weights: list[str] = Field(default_factory=list)
    default_size: int
    supports_ref_images: int
    supports_rgba_output: bool
    turing_notes: str = ""


@dataclass(slots=True)
class SdCppRunResult:
    """Output returned from a unified `sd-cli` invocation."""

    image: RGBImage
    alpha: np.ndarray | None
    recipe_id: str
    size_used: int
    command: list[str]
    width_used: int = 0
    height_used: int = 0


def compute_aspect_aligned_dimensions(
    src_width: int,
    src_height: int,
    target_size: int,
    *,
    align: int = 32,
    min_edge: int = 256,
    max_edge: int = 2048,
    aspect_mode: Literal["preserve", "square"] = "preserve",
) -> tuple[int, int]:
    """Compute equal-area 32px-aligned `(width, height)` preserving source aspect ratio.

    For `aspect_mode="preserve"`, keeps `w * h ≈ target_size^2` (e.g. 2:3 @ 1024 -> 832x1248)
    so portrait/landscape photos avoid square border-padding pixel waste and VRAM overhead.
    For `aspect_mode="square"`, returns `(S, S)` aligned to `align`.
    """
    step = max(8, int(align))
    effective_max = max(max_edge, int(round(target_size / step)) * step)

    def _snap(val: float) -> int:
        aligned = int(round(val / step)) * step
        return max(min_edge, min(effective_max, aligned))

    if aspect_mode == "square" or src_width <= 0 or src_height <= 0:
        side = _snap(float(target_size))
        return side, side

    ratio = max(0.25, min(4.0, float(src_width) / float(src_height)))
    root_ratio = math.sqrt(ratio)
    w = _snap(float(target_size) * root_ratio)
    h = _snap(float(target_size) / root_ratio)
    return w, h


def build_hardware_plan(
    gpu: GPUDeviceInfo | None,
    tier: HardwareTier,
    *,
    est_vram_mb: int = 6800,
    size: int = 1024,
) -> SdCppHardwarePlan:
    """Compute safe, fast `sd-cli` offload & attention settings for the detected GPU.

    Special care is taken for NVIDIA Turing (sm_75, e.g. RTX 2080 8 GB):
      - Keeps FP16/GGUF Q4 path without Ampere-only FlashAttention-2 assumptions.
      - Uses disk/RAM streaming offload + VAE tiling on 8 GB cards to prevent OOM.
    """
    if gpu is None:
        backend: Literal["cuda0", "vulkan", "metal", "cpu"] = "metal" if is_apple_silicon() else "cuda0"
        turing = False
        vram_mb = 8192
    else:
        if gpu.backend == "cuda" or gpu.vendor == "nvidia":
            backend = "cuda0"
        elif gpu.backend == "coreml" or gpu.vendor == "apple":
            backend = "metal"
        elif gpu.vendor in ("amd", "intel") and gpu.discrete:
            backend = "vulkan"
        else:
            backend = "cpu"
        turing = is_turing_or_older(gpu)
        vram_mb = gpu.vram_total_mb

    # FlashAttention-2 diffusion kernel requires Ampere (sm_80+); Turing uses safe auto kernel.
    attn = "auto" if (turing or backend != "cuda0") else "auto,diffusion=flash"

    if backend == "cpu" or tier in ("lite", "standard"):
        return SdCppHardwarePlan(
            backend="cpu",
            params_backend="disk",
            max_vram=None,
            max_ram="4.0",
            use_mmap=True,
            vae_tiling=True,
            attention_arg="auto",
            turing_guard_active=turing,
        )

    if backend == "metal":
        # CPU and GPU use one allocation pool. Keep space for decoded photos, the
        # editor and macOS, including when a higher tier was selected manually.
        budget = min(vram_mb or 8192, {"pro": 8192, "pro_max": 12288}.get(tier, 16384))
        return SdCppHardwarePlan(
            backend="metal", params_backend="disk",
            max_vram=f"{max(1, budget * 0.75 / 1024):.2f}",
            max_ram=f"{max(1, budget * 0.25 / 1024):.2f}",
            use_mmap=True, vae_tiling=True, attention_arg="auto",
        )

    if tier == "pro" or (0 < vram_mb < 10752):
        # 8 GB class (e.g. RTX 2080 8 GB): conservative disk/RAM streaming + VAE tiling
        return SdCppHardwarePlan(
            backend=backend,
            params_backend="disk",
            max_vram="-0.5",
            max_ram="3.5",
            use_mmap=True,
            vae_tiling=True,
            attention_arg=attn,
            turing_guard_active=turing,
        )

    if tier == "pro_max" or (10752 <= vram_mb < 14848):
        # 12 GB class (RTX 4070 / 3060 12G): RAM offload is dramatically faster than disk
        return SdCppHardwarePlan(
            backend=backend,
            params_backend="cpu",
            max_vram="-0.5",
            max_ram="8.0",
            use_mmap=True,
            vae_tiling=size >= 1536,
            attention_arg=attn,
            turing_guard_active=turing,
        )

    # 16 GB & 24 GB+ Ultra / Cloud
    if vram_mb >= 21504 and est_vram_mb <= int(vram_mb * 0.78):
        return SdCppHardwarePlan(
            backend=backend,
            params_backend="vram",
            max_vram=None,
            max_ram=None,
            use_mmap=True,
            vae_tiling=size >= 2048,
            attention_arg=attn,
            turing_guard_active=turing,
        )

    return SdCppHardwarePlan(
        backend=backend,
        params_backend="cpu",
        max_vram="-0.5",
        max_ram="12.0",
        use_mmap=True,
        vae_tiling=size >= 1536,
        attention_arg=attn,
        turing_guard_active=turing,
    )


def resolve_sdcpp_binary(runtime_root: Path) -> Path | None:
    """Locate `sd-cli` / `sd-cli.exe` strictly inside `runtime_root`."""
    try:
        root = runtime_root.resolve(strict=True)
    except OSError:
        return None
    if not root.is_dir():
        return None

    apple = is_apple_silicon()
    preferred_names = ("sd-cli",) if apple else (_BINARY_NAMES if os.name == "nt" else ("sd-cli", "sd-cli.exe"))
    for subdir in (APPLE_RUNTIME_DIRS if apple else _RUNTIME_SUBDIRS):
        base = (root / subdir).resolve()
        if not base.is_relative_to(root) or not base.is_dir():
            continue
        for binary_name in preferred_names:
            candidate = (base / binary_name).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                if apple and not compatible_apple_cli(candidate):
                    continue
                return candidate
    return None


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_runtime_directory(runtime_root: Path, cli_path: Path) -> None:
    """Verify `sd-cli` runtime integrity when a `runtime_manifest.json` lockfile is present."""
    root = runtime_root.resolve(strict=True)
    cli = cli_path.resolve(strict=True)
    if not cli.is_relative_to(root):
        raise ValueError(f"sd-cli 二进制必须位于运行库目录内：{cli_path}")

    manifest_path = cli.parent / "runtime_manifest.json"
    if not manifest_path.is_file():
        return

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("files"), dict):
        raise ValueError("runtime_manifest.json 格式无效，缺少 files 哈希表。")
    pinned: dict[str, str] = {
        str(k): str(v).strip().lower() for k, v in raw["files"].items()
    }
    allowed_lower = {name.lower() for name in pinned}

    # Reject unexpected shared libraries dropped into the runtime directory.
    for entry in cli.parent.iterdir():
        if (
            entry.is_file()
            and entry.suffix.lower() in _SHARED_LIB_SUFFIXES
            and entry.name.lower() not in allowed_lower
        ):
            raise ValueError(f"sd-cli 运行库目录含有未经校验的动态库：{entry.name}")

    for filename, expected_sha in pinned.items():
        target = (cli.parent / filename).resolve()
        if not target.is_relative_to(cli.parent) or not target.is_file():
            raise ValueError(f"缺少 runtime_manifest.json 声明的文件：{filename}")
        actual = _sha256_file(target)
        if actual != expected_sha:
            raise ValueError(f"sd-cli 运行库哈希校验失败：{filename}")


_SEEDVR_METAL_GRAPH = "seedvr2-3b-image-upscale.dgl"
_SEEDVR_METAL_SHA256 = "c176cfce7c3bbd954f16d33df1a160459c21e9efc2a6b243d2898f656781ae8d"


def _metal_seedvr_graph(cli: Path, recipe: SdCppRecipeSpec) -> Path | None:
    """The catalog GGUFs lack the conditioning tensor required by this Metal program."""
    if (
        recipe.input_mode != "vid_upscale" or len(recipe.weights) != 2
        or {w.role for w in recipe.weights} != {"diffusion_model", "vae"}
        or any(w.optional or not w.sha256 or not w.relative_path.endswith(".safetensors") for w in recipe.weights)
    ):
        return None
    path = cli.parent / _SEEDVR_METAL_GRAPH
    if not path.is_file() or path.is_symlink() or _sha256_file(path) != _SEEDVR_METAL_SHA256:
        return None
    return path


def supports_recipe(cli: Path | None, recipe: SdCppRecipeSpec) -> bool:
    if cli is None:
        return False
    if is_apple_silicon() and recipe.architecture == "seedvr2":
        return _metal_seedvr_graph(cli, recipe) is not None
    return True


def inspect_recipe_readiness(
    runtime_root: Path | None,
    weights_root: Path | None,
    spec: PersonalModelSpec,
) -> SdCppRecipeStatus:
    """Check whether `sd-cli` binary and all required GGUF weights exist for a recipe."""
    if spec.sdcpp_recipe is None:
        raise ValueError(f"Model {spec.id!r} is not an sdcpp_gguf recipe.")
    recipe = spec.sdcpp_recipe
    cli_path = resolve_sdcpp_binary(runtime_root) if runtime_root is not None else None
    runtime_ready = supports_recipe(cli_path, recipe)

    missing: list[str] = []
    resolved_weights: Path | None = None
    if weights_root is not None:
        try:
            resolved_weights = weights_root.resolve(strict=True)
        except OSError:
            resolved_weights = None

    for weight in recipe.weights:
        if weight.optional:
            continue
        if resolved_weights is None:
            missing.append(weight.relative_path)
            continue
        candidate = (resolved_weights / weight.relative_path).resolve()
        if not candidate.is_relative_to(resolved_weights) or not candidate.is_file():
            missing.append(weight.relative_path)

    weights_ready = len(missing) == 0
    return SdCppRecipeStatus(
        model_id=spec.id,
        recipe_id=recipe.recipe_id,
        name=spec.name,
        slot=spec.slot,
        license=spec.license,
        license_tier=spec.license_tier,
        commercial_ok=spec.commercial_ok,
        fusion_mode=spec.fusion_mode,
        runtime_ready=runtime_ready,
        weights_ready=weights_ready,
        ready=runtime_ready and weights_ready,
        missing_weights=missing,
        default_size=recipe.default_size,
        supports_ref_images=recipe.supports_ref_images,
        supports_rgba_output=recipe.supports_rgba_output,
        turing_notes=spec.turing_notes,
    )


def _build_subprocess_env(
    cli_path: Path,
    *,
    is_windows: bool | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str] | None:
    """Build subprocess environment for `sd-cli` safely across pinned and user-supplied Windows runtimes."""
    use_windows = (os.name == "nt") if is_windows is None else is_windows
    if not use_windows:
        return None
    env = dict(os.environ if base_env is None else base_env)
    windows_dir = Path(env.get("SYSTEMROOT", r"C:\Windows"))
    system32 = str(windows_dir / "System32")
    manifest_present = (cli_path.parent / "runtime_manifest.json").is_file()
    if manifest_present:
        # Pinned self-contained bundle with verified DLLs in cli.parent
        env["PATH"] = f"{cli_path.parent};{system32}"
        return env

    # User-supplied sd-cli.exe may dynamically link system CUDA Toolkit DLLs (cudart64/cublas64).
    path_parts: list[str] = [str(cli_path.parent)]
    cuda_path = env.get("CUDA_PATH", "").strip()
    if cuda_path:
        cuda_bin = f"{cuda_path.rstrip('\\/')}\\bin"
        if cuda_bin not in path_parts:
            path_parts.append(cuda_bin)
    existing_path = env.get("PATH", "").strip()
    if existing_path:
        path_parts.append(existing_path)
    elif system32 not in path_parts:
        path_parts.append(system32)
    env["PATH"] = ";".join(path_parts)
    return env


def _select_ascii_safe_temp_parent(
    cli_dir: Path,
    *,
    is_windows: bool | None = None,
    system_temp_dir: str | None = None,
) -> Path | None:
    """Return an ASCII-safe temp parent dir on Windows when %TEMP% has non-ASCII characters.

    `stable-diffusion.cpp` uses narrow ANSI `fopen`/`stbi_load`/`stbi_write_png` on Windows,
    which can fail to open or save images under non-ASCII Chinese user profile temp folders.
    """
    use_windows = (os.name == "nt") if is_windows is None else is_windows
    if not use_windows:
        return None
    import tempfile

    sys_tmp = system_temp_dir if system_temp_dir is not None else tempfile.gettempdir()
    if sys_tmp.isascii():
        return None
    candidates: list[Path] = []
    if str(cli_dir).isascii():
        candidates.append(cli_dir)
    public_dir = os.environ.get("PUBLIC", "").strip()
    if public_dir and public_dir.isascii():
        candidates.append(Path(public_dir) / "Temp")
    candidates.append(Path("C:/Temp"))
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if cand.is_dir():
                return cand
        except OSError:
            continue
    return None


def _summarize_sdcpp_failure(returncode: int, stdout_bytes: bytes) -> str:
    """Extract a concise, actionable failure summary from sd-cli exit code and output logs."""
    # Windows STATUS_DLL_NOT_FOUND (0xC0000135 / signed -1073741515)
    if returncode in (3221225781, -1073741515):
        return "sd-cli.exe 缺少 CUDA/C++ 运行库 DLL (0xC0000135)，请将 cudart64/cublas64 复制到 sd-cli 同目录或安装 CUDA Runtime。"
    text = stdout_bytes.decode("utf-8", errors="replace")
    lower = text.lower()
    if "out of memory" in lower or "cudaerroroutofmemory" in lower or "ggml_backend_cuda_buffer_type_alloc_buffer" in lower:
        return "本机显存不足 (CUDA OOM)：请在模型中心确认已启用 Turing 8GB 安全护栏或降低输出尺寸后重试。"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if any(k in ln.lower() for k in ("error", "fail", "invalid", "unknown argument", "exception", "cannot")):
            return f"sd-cli 退出码 {returncode}：{ln[:220]}"
    if lines:
        return f"sd-cli 退出码 {returncode}：{lines[-1][:220]}"
    return f"sd-cli 异常退出（退出码 {returncode}）"


class SdCppRunner:
    """Unified recipe-driven `sd-cli` (GGUF) executor with supply-chain & VRAM safety."""

    def __init__(
        self,
        runtime_root: Path,
        weights_root: Path | None = None,
        *,
        gpu: GPUDeviceInfo | None = None,
        tier: HardwareTier = "pro",
        verify_hashes: bool = True,
    ) -> None:
        self.runtime_root = runtime_root.resolve(strict=True)
        self.weights_root = (weights_root or runtime_root).resolve(strict=True)
        cli = resolve_sdcpp_binary(self.runtime_root)
        if cli is None:
            raise FileNotFoundError(
                f"未在目录 {self.runtime_root} 中找到 sd-cli 可执行文件。"
            )
        self.cli = cli
        self.gpu = gpu
        self.tier = tier
        self.verify_hashes = verify_hashes
        self.last_error: str | None = None
        if verify_hashes:
            verify_runtime_directory(self.runtime_root, self.cli)

        self._env: dict[str, str] | None = _build_subprocess_env(self.cli)

    def _resolve_weight(self, weight: SdCppWeightFile) -> Path | None:
        candidate = (self.weights_root / weight.relative_path).resolve()
        if not candidate.is_relative_to(self.weights_root):
            raise ValueError(f"权重路径越界：{weight.relative_path}")
        if not candidate.is_file():
            if weight.optional:
                return None
            raise FileNotFoundError(f"缺少模型权重文件：{weight.relative_path}")
        if self.verify_hashes and weight.sha256 is not None:
            actual = _sha256_file(candidate)
            if actual != weight.sha256:
                raise ValueError(f"模型权重 SHA-256 校验失败：{weight.relative_path}")
        return candidate

    def build_command(
        self,
        spec: PersonalModelSpec,
        *,
        ref_images: Sequence[Path],
        output_path: Path,
        prompt: str | None = None,
        size: int | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        seed: int = 42,
    ) -> tuple[list[str], SdCppHardwarePlan]:
        """Construct the full `sd-cli` argument vector for a declarative recipe."""
        if spec.sdcpp_recipe is None:
            raise ValueError(f"Model {spec.id!r} has no sdcpp_recipe.")
        recipe: SdCppRecipeSpec = spec.sdcpp_recipe
        raw_size = int(size or recipe.default_size)
        # Qwen-Image-2.1, FLUX, and SeedVR2 in stable-diffusion.cpp require 32px-aligned dimensions.
        fallback_size = max(256, int(round(raw_size / 32.0)) * 32)
        target_w = max(256, int(round(int(width) / 32.0)) * 32) if width is not None else fallback_size
        target_h = max(256, int(round(int(height) / 32.0)) * 32) if height is not None else fallback_size
        target_steps = int(steps or recipe.steps)
        plan = build_hardware_plan(
            self.gpu,
            self.tier,
            est_vram_mb=spec.est_vram_mb,
            size=max(target_w, target_h),
        )

        cmd: list[str] = [str(self.cli)]
        metal_seedvr = is_apple_silicon() and recipe.architecture == "seedvr2" and recipe.input_mode == "vid_upscale"
        if metal_seedvr:
            # sd.cpp removed -M vid_upscale. Override typed variables in the pinned
            # program without interpolating paths into source code or invoking a shell.
            graph = _metal_seedvr_graph(self.cli, recipe)
            if graph is None:
                raise ValueError("SeedVR2 权重或运行库与当前 Metal 超分脚本不兼容。")
            if len(ref_images) != 1:
                raise ValueError("SeedVR2 需要一张输入照片。")
            paths = {w.role: self._resolve_weight(w) for w in recipe.weights}
            cmd.extend(["-M", "dgl", "--script", str(graph)])
            for key, value in (
                ("dit_path", paths["diffusion_model"]), ("vae_path", paths["vae"]),
                ("input_path", ref_images[0]), ("output_path", output_path), ("seed", int(seed)), ("factor", 2),
            ):
                cmd.extend(["--dgl-arg", f"{key}={value}"])
        elif recipe.input_mode == "vid_upscale":
            cmd.extend(["-M", "vid_upscale"])

        role_flags: dict[str, str] = {
            "diffusion_model": "--diffusion-model",
            "vae": "--vae",
            "clip_l": "--clip_l",
            "t5xxl": "--t5xxl",
            "llm_encoder": "--llm",
            "controlnet": "--control-net",
            "upscaler": "--upscale-model",
        }

        for weight in (() if metal_seedvr else recipe.weights):
            resolved = self._resolve_weight(weight)
            if resolved is None:
                continue
            if weight.role == "lora":
                continue
            flag = role_flags.get(weight.role)
            if flag:
                cmd.extend([flag, str(resolved)])

        # Hardware & VRAM flags
        cmd.extend(["--backend", plan.backend])
        if plan.params_backend != "vram":
            cmd.extend(["--params-backend", plan.params_backend])
        if plan.max_vram is not None:
            cmd.extend(["--max-vram", plan.max_vram])
        if plan.max_ram is not None:
            cmd.extend(["--max-ram", plan.max_ram])
        if plan.use_mmap:
            cmd.append("--mmap")
        if plan.vae_tiling:
            cmd.append("--vae-tiling")
        cmd.extend(["--attn-type", plan.attention_arg])
        if metal_seedvr:
            return cmd, plan

        # LoRA directory if specified
        if recipe.lora_dir:
            lora_root = (self.weights_root / recipe.lora_dir).resolve()
            if not lora_root.is_relative_to(self.weights_root):
                raise ValueError(f"LoRA 目录越界：{recipe.lora_dir}")
            if lora_root.is_dir():
                cmd.extend(["--lora-model-dir", str(lora_root)])

        # Extra recipe-specific flags
        if recipe.extra_args:
            cmd.extend(recipe.extra_args)

        # Input image(s) according to model mode
        if recipe.input_mode in ("vid_upscale", "init_img"):
            if ref_images:
                cmd.extend(["-i", str(ref_images[0])])
        else:
            max_refs = recipe.supports_ref_images
            for ref_path in list(ref_images)[:max_refs]:
                cmd.extend(["--ref-image", str(ref_path)])

        if recipe.input_mode == "vid_upscale":
            # SeedVR2 / RelayVSR single-image upscale mode does not use CFG/sampler prompts.
            cmd.extend([
                "--seed", str(seed),
                "-o", str(output_path),
            ])
            return cmd, plan

        # Prompt + optional LoRA tag
        base_prompt = (prompt if prompt is not None else recipe.default_prompt).strip()
        if recipe.lora_tag and recipe.lora_tag not in base_prompt:
            final_prompt = f"{base_prompt} {recipe.lora_tag}".strip()
        else:
            final_prompt = base_prompt
        if final_prompt:
            cmd.extend(["-p", final_prompt])

        cmd.extend([
            "--cfg-scale", str(recipe.cfg_scale),
            "--sampling-method", recipe.sampling_method,
            "--scheduler", recipe.scheduler,
            "--steps", str(target_steps),
            "--seed", str(seed),
            "--width", str(target_w),
            "--height", str(target_h),
            "-o", str(output_path),
        ])
        if recipe.guidance is not None:
            cmd.extend(["--guidance", str(recipe.guidance)])

        return cmd, plan

    def _execute_command(
        self,
        command: list[str],
        *,
        tmp_dir: Path,
        recipe_id: str,
        timeout_seconds: int,
        cancel_event: threading.Event | None,
    ) -> tuple[int, bytes] | None:
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        if cancel_event is None:
            try:
                proc = subprocess.run(
                    command,
                    cwd=self.cli.parent,
                    env=self._env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_seconds,
                    check=False,
                    creationflags=creationflags,
                )
            except subprocess.TimeoutExpired:
                self.last_error = f"sd-cli 推理超时（>{timeout_seconds}s），可尝试降低分辨率或步数。"
                _LOG.warning("sd-cli recipe %s timed out after %ss", recipe_id, timeout_seconds)
                return None
            except OSError as exc:
                self.last_error = f"启动 sd-cli 进程失败：{exc}"
                _LOG.warning("sd-cli recipe %s failed: %s", recipe_id, exc)
                return None
            return proc.returncode, proc.stdout

        if cancel_event.is_set():
            _LOG.info("sd-cli recipe %s cancelled before launch", recipe_id)
            return None

        log_path = tmp_dir / "sdcli.log"
        deadline = time.monotonic() + max(1.0, float(timeout_seconds))
        try:
            with log_path.open("wb") as log_handle:
                proc = subprocess.Popen(
                    command,
                    cwd=self.cli.parent,
                    env=self._env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags,
                )
                while proc.poll() is None:
                    if cancel_event.is_set():
                        _LOG.info("sd-cli recipe %s cancelled by user; terminating subprocess", recipe_id)
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        return None
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.last_error = f"sd-cli 推理超时（>{timeout_seconds}s），已自动终止子进程。"
                        _LOG.warning("sd-cli recipe %s timed out after %ss", recipe_id, timeout_seconds)
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        return None
                    cancel_event.wait(min(0.15, remaining))
                returncode = int(proc.returncode or 0)
        except OSError as exc:
            self.last_error = f"启动 sd-cli 进程失败：{exc}"
            _LOG.warning("sd-cli recipe %s failed to launch: %s", recipe_id, exc)
            return None

        stdout_bytes = log_path.read_bytes() if log_path.is_file() else b""
        return returncode, stdout_bytes

    def run(
        self,
        spec: PersonalModelSpec,
        source: RGBImage,
        *,
        extra_refs: Sequence[RGBImage] = (),
        prompt: str | None = None,
        size: int | None = None,
        steps: int | None = None,
        seed: int = 42,
        timeout_seconds: int = 900,
        cancel_event: threading.Event | None = None,
    ) -> SdCppRunResult | None:
        """Execute a recipe on `source` using native 32px-aligned aspect buckets (or square pad)."""
        if spec.sdcpp_recipe is None:
            raise ValueError(f"Model {spec.id!r} has no sdcpp_recipe.")
        self.last_error = None
        recipe = spec.sdcpp_recipe
        raw_size = int(size or recipe.default_size)

        height, width = source.shape[:2]
        use_square = recipe.aspect_mode == "square"
        target_w, target_h = compute_aspect_aligned_dimensions(
            width,
            height,
            raw_size,
            aspect_mode=recipe.aspect_mode,
        )

        side = max(height, width)
        top, left = (side - height) // 2, (side - width) // 2
        temp_parent = _select_ascii_safe_temp_parent(self.cli.parent)

        with TemporaryDirectory(
            prefix=f"pc-{recipe.recipe_id}-",
            dir=str(temp_parent) if temp_parent is not None else None,
        ) as directory:
            tmp_dir = Path(directory)
            ref_paths: list[Path] = []
            primary_ref = tmp_dir / "reference_0.png"
            if use_square:
                square = cv2.copyMakeBorder(
                    source,
                    top,
                    side - height - top,
                    left,
                    side - width - left,
                    cv2.BORDER_REPLICATE,
                )
                Image.fromarray(square).resize(
                    (target_w, target_h), Image.Resampling.LANCZOS
                ).save(primary_ref)
            else:
                Image.fromarray(source).resize(
                    (target_w, target_h), Image.Resampling.LANCZOS
                ).save(primary_ref)
            ref_paths.append(primary_ref)

            for idx, extra in enumerate(extra_refs, start=1):
                extra_path = tmp_dir / f"reference_{idx}.png"
                eh, ew = extra.shape[:2]
                rw, rh = compute_aspect_aligned_dimensions(
                    ew,
                    eh,
                    raw_size,
                    aspect_mode=recipe.aspect_mode,
                )
                Image.fromarray(extra).resize(
                    (rw, rh), Image.Resampling.LANCZOS
                ).save(extra_path)
                ref_paths.append(extra_path)

            output_path = tmp_dir / "output.png"
            command, _plan = self.build_command(
                spec,
                ref_images=ref_paths,
                output_path=output_path,
                prompt=prompt,
                size=raw_size,
                width=target_w,
                height=target_h,
                steps=steps,
                seed=seed,
            )

            exec_result = self._execute_command(
                command,
                tmp_dir=tmp_dir,
                recipe_id=recipe.recipe_id,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            )
            if exec_result is None:
                return None
            returncode, stdout_bytes = exec_result

            if returncode != 0 or not output_path.is_file():
                self.last_error = _summarize_sdcpp_failure(returncode, stdout_bytes)
                _LOG.warning(
                    "sd-cli recipe %s exited with %s: %s",
                    recipe.recipe_id,
                    returncode,
                    self.last_error,
                )
                return None
            if recipe.expected_log_marker and recipe.expected_log_marker.encode() not in stdout_bytes:
                self.last_error = f"sd-cli 未触发预期权重加载标记（{recipe.expected_log_marker}），请检查 LoRA/权重匹配。"
                _LOG.warning(
                    "sd-cli recipe %s missing expected log marker %r",
                    recipe.recipe_id,
                    recipe.expected_log_marker,
                )
                return None
            for forbidden in recipe.forbidden_log_markers:
                if forbidden.encode() in stdout_bytes:
                    self.last_error = f"sd-cli 触发不兼容权重标记（{forbidden}），请核对 GGUF 与 LoRA 版本。"
                    _LOG.warning(
                        "sd-cli recipe %s triggered forbidden log marker %r",
                        recipe.recipe_id,
                        forbidden,
                    )
                    return None

            with Image.open(output_path) as raw_out:
                if "-M" in command and command[command.index("-M") + 1] == "dgl" and (
                    raw_out.size != (target_w * 2, target_h * 2)
                ):
                    self.last_error = "SeedVR2 未输出预期的两倍分辨率图像。"
                    return None
                if recipe.input_mode != "vid_upscale" and raw_out.size != (target_w, target_h):
                    self.last_error = (
                        f"sd-cli 输出尺寸异常（实际 {raw_out.size}，预期 {(target_w, target_h)}）。"
                    )
                    _LOG.warning(
                        "Unexpected sd-cli output size %s (expected %s)",
                        raw_out.size,
                        (target_w, target_h),
                    )
                    return None
                has_alpha = recipe.supports_rgba_output and "A" in raw_out.getbands()
                alpha_crop: np.ndarray | None = None
                if use_square:
                    rgb_resized = np.asarray(
                        raw_out.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
                    )
                    rgb_crop = rgb_resized[top : top + height, left : left + width].copy()
                    if has_alpha:
                        alpha_resized = np.asarray(
                            raw_out.getchannel("A").resize((side, side), Image.Resampling.LANCZOS)
                        )
                        alpha_crop = alpha_resized[top : top + height, left : left + width].copy()
                else:
                    rgb_crop = np.asarray(
                        raw_out.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                    ).copy()
                    if has_alpha:
                        alpha_crop = np.asarray(
                            raw_out.getchannel("A").resize((width, height), Image.Resampling.LANCZOS)
                        ).copy()

        return SdCppRunResult(
            image=rgb_crop,
            alpha=alpha_crop,
            recipe_id=recipe.recipe_id,
            size_used=max(target_w, target_h),
            width_used=target_w,
            height_used=target_h,
            command=command,
        )

    def make_guide_callable(
        self,
        spec: PersonalModelSpec,
        *,
        pool: ModelPool | None = None,
        prompt: str | None = None,
        size: int | None = None,
        steps: int | None = None,
        seed: int = 42,
        cancel_event: threading.Event | None = None,
    ) -> Callable[[RGBImage], RGBImage | None]:
        """Return a `BeautyGuide`-compatible callback guarded by `exclusive_vram_lease`."""
        recipe_id = spec.sdcpp_recipe.recipe_id if spec.sdcpp_recipe else spec.id

        def _invoke(source: RGBImage) -> RGBImage | None:
            if pool is not None:
                with pool.exclusive_vram_lease(f"sdcpp:{recipe_id}"):
                    res = self.run(
                        spec,
                        source,
                        prompt=prompt,
                        size=size,
                        steps=steps,
                        seed=seed,
                        cancel_event=cancel_event,
                    )
            else:
                res = self.run(
                    spec,
                    source,
                    prompt=prompt,
                    size=size,
                    steps=steps,
                    seed=seed,
                    cancel_event=cancel_event,
                )
            return res.image if res is not None else None

        return _invoke
