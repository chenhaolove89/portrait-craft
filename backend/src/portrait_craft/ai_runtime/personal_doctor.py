"""Local RTX 2080 / Personal Max-Quality runtime, GGUF weights, and ArcFace doctor utility.

Usage:
    uv run python -m portrait_craft.ai_runtime.personal_doctor
    uv run python -m portrait_craft.ai_runtime.personal_doctor --runtime-dir /path/to/sdcpp --weights-dir /path/to/weights --verify-sha256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from portrait_craft.ai_runtime.hardware import (
    HardwareProfiler,
    HardwareTier,
    is_turing_or_older,
)
from portrait_craft.ai_runtime.personal_catalog import LicenseTier, load_personal_catalog
from portrait_craft.ai_runtime.sdcpp_runner import (
    SdCppHardwarePlan,
    build_hardware_plan,
    resolve_sdcpp_binary,
    supports_recipe,
    verify_runtime_directory,
)

ARCFACE_CANDIDATE_PATHS: tuple[str, ...] = (
    "insightface-antelopev2-glintr100/glintr100.onnx",
    "glintr100.onnx",
    "antelopev2/glintr100.onnx",
    "personal/glintr100.onnx",
    "arcface_w600k_r50.onnx",
    "w600k_r50.onnx",
    "personal/w600k_r50.onnx",
)


class PersonalWeightCheck(BaseModel):
    role: str
    relative_path: str
    optional: bool = False
    exists: bool
    size_mb: float | None = None
    sha256_checked: bool = False
    sha256_ok: bool | None = None
    error: str | None = None


class PersonalRecipeCheck(BaseModel):
    recipe_id: str
    model_id: str
    name: str
    slot: str
    license: str
    license_tier: LicenseTier
    ready: bool
    missing_count: int
    supports_rgba_output: bool = False
    supports_ref_images: int = 1
    weights: list[PersonalWeightCheck] = Field(default_factory=list)


class ArcFaceCheck(BaseModel):
    ready: bool
    model_path: str | None = None
    searched_paths: list[str] = Field(default_factory=list)


class PersonalDoctorReport(BaseModel):
    gpu_name: str
    vram_total_mb: int
    compute_capability: str | None = None
    local_tier: HardwareTier
    local_tier_code: str
    turing_guard_active: bool
    hardware_plan: SdCppHardwarePlan
    sdcpp_runtime_dir: str | None = None
    sdcpp_weights_dir: str | None = None
    sdcpp_cli_path: str | None = None
    sdcpp_runtime_ready: bool = False
    runtime_manifest_present: bool = False
    runtime_manifest_ok: bool | None = None
    runtime_error: str | None = None
    arcface: ArcFaceCheck
    cloud_configured: bool = False
    cloud_base_url: str = ""
    cloud_status: Literal["unconfigured", "ready", "unreachable"] = "unconfigured"
    cloud_tier_code: str | None = None
    cloud_gpu_name: str | None = None
    cloud_error: str | None = None
    recipes: list[PersonalRecipeCheck] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


def find_arcface_onnx_path(models_dir: Path | None) -> Path | None:
    """Locate an installed ArcFace ONNX identity embedder inside `models_dir`."""
    if models_dir is None or not models_dir.is_dir():
        return None
    root = models_dir.resolve()
    for rel in ARCFACE_CANDIDATE_PATHS:
        candidate = (root / rel).resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            return candidate
    return None


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_personal_doctor(
    *,
    models_dir: Path | None = None,
    runtime_dir: Path | None = None,
    weights_dir: Path | None = None,
    verify_sha256: bool = False,
    profiler: HardwareProfiler | None = None,
    cloud_configured: bool = False,
    cloud_base_url: str = "",
    cloud_status: Literal["unconfigured", "ready", "unreachable"] = "unconfigured",
    cloud_tier_code: str | None = None,
    cloud_gpu_name: str | None = None,
    cloud_error: str | None = None,
    commercial_only: bool = False,
) -> PersonalDoctorReport:
    """Inspect local GPU/Turing guard, sd-cli runtime manifest, GGUF weights, ArcFace, and Cloud link."""
    hw = (profiler or HardwareProfiler()).profile()
    turing_guard = is_turing_or_older(hw.gpu)
    plan = build_hardware_plan(hw.gpu, hw.effective_tier)
    catalog = load_personal_catalog()

    resolved_runtime = runtime_dir
    resolved_weights = weights_dir or runtime_dir

    # Auto-load saved sdcpp-personal.json if dirs were not explicitly specified
    if resolved_runtime is None and models_dir is not None:
        cfg_file = models_dir / "sdcpp-personal.json"
        if cfg_file.is_file():
            try:
                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("runtime_dir"):
                    resolved_runtime = Path(str(raw["runtime_dir"]))
                    resolved_weights = (
                        Path(str(raw["weights_dir"]))
                        if raw.get("weights_dir")
                        else resolved_runtime
                    )
            except (OSError, ValueError):
                pass

    cli_path = resolve_sdcpp_binary(resolved_runtime) if resolved_runtime is not None else None
    manifest_present = False
    manifest_ok: bool | None = None
    runtime_error: str | None = None
    if cli_path is not None and resolved_runtime is not None:
        manifest_file = cli_path.parent / "runtime_manifest.json"
        manifest_present = manifest_file.is_file()
        try:
            verify_runtime_directory(resolved_runtime, cli_path)
            if manifest_present:
                manifest_ok = True
        except (ValueError, OSError) as exc:
            manifest_ok = False
            runtime_error = str(exc)

    runtime_ready = cli_path is not None and runtime_error is None

    # Inspect every declarative sd-cli recipe
    recipe_checks: list[PersonalRecipeCheck] = []
    weights_root_resolved: Path | None = None
    if resolved_weights is not None:
        try:
            weights_root_resolved = resolved_weights.resolve(strict=True)
        except OSError:
            weights_root_resolved = None

    for spec in catalog.sdcpp_recipes():
        recipe = spec.sdcpp_recipe
        assert recipe is not None
        weight_checks: list[PersonalWeightCheck] = []
        missing_required = 0
        sha_failed = False

        for w in recipe.weights:
            exists = False
            size_mb: float | None = None
            sha_checked = False
            sha_ok: bool | None = None
            err: str | None = None

            if weights_root_resolved is not None:
                cand = (weights_root_resolved / w.relative_path).resolve()
                if cand.is_relative_to(weights_root_resolved) and cand.is_file():
                    exists = True
                    size_mb = round(cand.stat().st_size / (1024 * 1024), 2)
                    if verify_sha256 and w.sha256 is not None:
                        sha_checked = True
                        actual = _sha256_file(cand)
                        sha_ok = actual == w.sha256
                        if not sha_ok:
                            sha_failed = True
                            err = f"SHA-256 不匹配（期望 {w.sha256[:12]}…，实际 {actual[:12]}…）"
            if not exists and not w.optional:
                missing_required += 1

            weight_checks.append(
                PersonalWeightCheck(
                    role=w.role,
                    relative_path=w.relative_path,
                    optional=w.optional,
                    exists=exists,
                    size_mb=size_mb,
                    sha256_checked=sha_checked,
                    sha256_ok=sha_ok,
                    error=err,
                )
            )

        recipe_checks.append(
            PersonalRecipeCheck(
                recipe_id=recipe.recipe_id,
                model_id=spec.id,
                name=spec.name,
                slot=spec.slot,
                license=spec.license,
                license_tier=spec.license_tier,
                ready=runtime_ready and supports_recipe(cli_path, recipe) and missing_required == 0 and not sha_failed,
                missing_count=missing_required,
                supports_rgba_output=recipe.supports_rgba_output,
                supports_ref_images=recipe.supports_ref_images,
                weights=weight_checks,
            )
        )

    arcface_path = find_arcface_onnx_path(models_dir)
    arcface_check = ArcFaceCheck(
        ready=arcface_path is not None,
        model_path=str(arcface_path) if arcface_path is not None else None,
        searched_paths=list(ARCFACE_CANDIDATE_PATHS),
    )

    recommendations: list[str] = []
    if turing_guard:
        recommendations.append(
            f"检测到 Turing/早期架构 ({hw.gpu.name}, sm_{hw.gpu.compute_capability or '75'})："
            f"已自动启用安全护栏（attn={plan.attention_arg}、params_backend={plan.params_backend}、vae_tiling={plan.vae_tiling}），"
            "避免 Ampere+ 专属 FlashAttention-2 与原生 BF16 崩溃。"
        )
    if not runtime_ready:
        recommendations.append(
            "尚未配置可用的 sd-cli 运行库：请在「AI 模型中心 -> 统一 sd-cli 配方引擎」选择包含 sd-cli / sd-cli.exe 的目录。"
        )
    elif not manifest_present:
        recommendations.append(
            "提示：sd-cli 目录未包含 runtime_manifest.json，建议生成哈希锁定文件以启用供应链完整性校验。"
        )
    if not arcface_check.ready:
        recommendations.append(
            "未检测到 ArcFace 身份嵌入模型（如 glintr100.onnx）：放入 models/antelopev2/glintr100.onnx 后可自动启用生成式防换脸身份门禁。"
        )
    if not cloud_configured:
        recommendations.append(
            "未连接 Google AI Ultra 云端 GPU：可在 Colab 运行 cloud_worker/colab_launcher.ipynb 并在桌面端填入隧道 URL，立即解锁 T5/T6 4K 抠图、Sapiens2-5B 与 MiniMax H3 33B。"
        )
    elif cloud_status == "unreachable":
        recommendations.append(
            f"已配置云端地址但当前不可达（{cloud_error or '连接超时'}）：所有重型槽位将自动降级至本机显卡，请检查 Colab 会话与 Cloudflare Tunnel。"
        )
    elif cloud_status == "ready" and commercial_only:
        recommendations.append(
            "当前全局处于「仅商用安全权重 (commercial_only=true)」模式：常规修图管线自动卸载仅调用云端 MIT/Apache-2.0 模型；"
            "如为个人自用想同时启用云端 BiRefNet-V2 4K / Sapiens2-5B / Depth Pro 2 / ObjectClear / OSDFace，请在「AI 模型中心」将授权策略切为「ALL · 扩展协议」。"
        )

    return PersonalDoctorReport(
        gpu_name=hw.gpu.name,
        vram_total_mb=hw.gpu.vram_total_mb,
        compute_capability=hw.gpu.compute_capability,
        local_tier=hw.effective_tier,
        local_tier_code=hw.active_profile.tier_code,
        turing_guard_active=turing_guard,
        hardware_plan=plan,
        sdcpp_runtime_dir=str(resolved_runtime) if resolved_runtime is not None else None,
        sdcpp_weights_dir=str(resolved_weights) if resolved_weights is not None else None,
        sdcpp_cli_path=str(cli_path) if cli_path is not None else None,
        sdcpp_runtime_ready=runtime_ready,
        runtime_manifest_present=manifest_present,
        runtime_manifest_ok=manifest_ok,
        runtime_error=runtime_error,
        arcface=arcface_check,
        cloud_configured=cloud_configured,
        cloud_base_url=cloud_base_url,
        cloud_status=cloud_status,
        cloud_tier_code=cloud_tier_code,
        cloud_gpu_name=cloud_gpu_name,
        cloud_error=cloud_error,
        recipes=recipe_checks,
        recommendations=recommendations,
    )


def format_doctor_report(report: PersonalDoctorReport) -> str:
    """Render a readable CLI report for local RTX 2080 / GGUF / ArcFace / Cloud diagnostics."""
    lines = [
        "=== Portrait Craft 个人极致画质本机环境体检 ===",
        f"本机 GPU      : {report.gpu_name} ({report.vram_total_mb} MB · CC {report.compute_capability or 'N/A'})",
        f"硬件档位      : {report.local_tier_code} ({report.local_tier})",
        f"Turing 护栏   : {'已启用' if report.turing_guard_active else '未触发'} "
        f"(backend={report.hardware_plan.backend}, attn={report.hardware_plan.attention_arg}, "
        f"params={report.hardware_plan.params_backend}, vae_tiling={report.hardware_plan.vae_tiling})",
        f"sd-cli 运行库 : {'就绪 -> ' + str(report.sdcpp_cli_path) if report.sdcpp_runtime_ready else '未就绪'}",
        f"ArcFace 门禁  : {'已就绪 -> ' + str(report.arcface.model_path) if report.arcface.ready else '未安装 (glintr100.onnx)'}",
        f"云端 GPU      : {report.cloud_status}"
        + (f" ({report.cloud_tier_code} · {report.cloud_gpu_name})" if report.cloud_gpu_name else ""),
        "",
        "--- 本地 sd-cli (GGUF) 配方权重校验 ---",
    ]
    for rec in report.recipes:
        icon = "[OK]" if rec.ready else "[MISS]"
        rgba = " [RGBA]" if rec.supports_rgba_output else ""
        lines.append(
            f"  {icon} {rec.recipe_id} ({rec.license_tier} · {rec.license}){rgba} - 缺 {rec.missing_count} 个必需权重"
        )
        for w in rec.weights:
            mark = "✓" if w.exists else ("○" if w.optional else "✗")
            size_str = f" ({w.size_mb:.1f} MB)" if w.size_mb is not None else ""
            lines.append(f"      {mark} [{w.role}] {w.relative_path}{size_str}")
            if w.error:
                lines.append(f"        ! {w.error}")

    if report.recommendations:
        lines.append("")
        lines.append("--- 优化与修复建议 ---")
        for tip in report.recommendations:
            lines.append(f"  * {tip}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Portrait Craft 个人极致画质本机 GPU / sd-cli GGUF 权重 / ArcFace 体检工具"
    )
    parser.add_argument("--models-dir", type=Path, default=None, help="Portrait Craft 本地 models 目录")
    parser.add_argument("--runtime-dir", type=Path, default=None, help="sd-cli 运行库目录")
    parser.add_argument("--weights-dir", type=Path, default=None, help="GGUF 权重根目录")
    parser.add_argument("--verify-sha256", action="store_true", help="对已声明 SHA-256 的权重执行哈希校验")
    parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 格式输出体检报告")
    args = parser.parse_args(argv)

    report = run_personal_doctor(
        models_dir=args.models_dir,
        runtime_dir=args.runtime_dir,
        weights_dir=args.weights_dir,
        verify_sha256=args.verify_sha256,
    )
    if args.as_json:
        print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
    else:
        print(format_doctor_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
