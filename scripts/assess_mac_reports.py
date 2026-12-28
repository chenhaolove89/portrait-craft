"""Check a pair of offline Mac reports against one build and both recommended model packs."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path

from portrait_craft.ai_runtime.apple_benchmark import MODELS
from portrait_craft.ai_runtime.apple_check import CPU_ALLOWED, SLOTS, summarize
from portrait_craft.ai_runtime.coreml import CPU
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.mlx_provider import _METAL_MICRO_MODELS, MLX

RAM = {"pro": 16384, "ultra": 32768}


def _read(path: Path) -> dict:
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError(f"报告过大 {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"报告格式错误 {path.name}")
    return value


def _expected(tier: str) -> dict[str, tuple[str, set[str]]]:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        manager = ModelManager(models_dir=root / "models", cache_dir=root / "cache", strict_commercial_edition=False)
        targets = manager.recommended_models_for_tier(tier)
        expected = {}
        for slot in SLOTS:
            spec = manager.catalog.get(targets[slot])
            expected[slot] = (spec.id, {w.filename for w in (spec, *spec.auxiliary_files)})
        return expected


def _fixed_crop_passed(model: dict) -> bool:
    row = model.get(f"{MLX}_fixed", {})
    return bool(
        row.get("input_shapes") == {"input": [1, 4, 512, 512]}
        and row.get("within_review_tolerance")
        and row.get("ort_kernel_calls", {}).get(MLX, 0) > 0
        and row.get("median_ms", 0) > 0
    )


def _check_resolution(tier: str, ram_mb: int, photo: dict) -> bool:
    slot = photo["slot"]
    if slot == "matte":
        edge = 2048 if tier == "ultra" else 1024
    elif slot == "depth":
        edge = 728
    elif slot == "restore":
        edge = 384 if ram_mb < 24576 else 512
        overlap = 32 if edge == 384 else 48
        # Additional invocations are possible for the dark-background retry.
        required = math.prod(math.ceil((axis - overlap) / (edge - overlap)) for axis in (4000, 6000))
        if photo["calls"] < required:
            return False
    else:
        return False
    return photo.get("input_shapes") == [[1, 3, edge, edge]]


def assess(tier: str, report: dict, builtin: dict, revision: str) -> dict:
    if report["tier"] != tier:
        raise ValueError(f"档位不一致 {tier}")
    if not 1 <= report["cycles"] <= 20:
        raise ValueError("测试轮数无效")
    summary = summarize(report)
    reasons = list(summary["limitations"])
    build = report.get("build") or {}
    if build.get("revision") != revision or build != builtin.get("build") or not builtin.get("packaged"):
        reasons.append("package_mismatch")
    if builtin.get("chip") != report["chip"] or builtin.get("unified_memory_mb") != report["ram_mb"]:
        reasons.append("hardware_mismatch")
    if report.get("sample_edge") != 768:
        reasons.append("unexpected_sample_size")
    names = {Path(m["filename"]).stem for m in _read(MODELS / "builtin_micro_models.json").values()}
    models = builtin.get("models", {})
    if (
        builtin.get("issues") != [] or set(models) != names or builtin.get("runs", 0) < 3
        or not 0 <= builtin.get("lut", {}).get("metal", {}).get("max_abs", -1) <= 2e-6
        or any(not _fixed_crop_passed(models.get(Path(name).stem, {})) for name in _METAL_MICRO_MODELS)
        or any(
            not m.get(MLX, {}).get("within_review_tolerance")
            or not m.get(MLX, {}).get("ort_kernel_calls", {}).get(MLX, 0)
            for m in models.values()
        )
    ):
        reasons.append("builtin_or_lut_issue")
    expected = _expected(tier)
    for item in report["results"]:
        slot = item["slot"]
        if slot not in expected:
            reasons.append("unknown_slot")
            continue
        model, graphs = expected[slot]
        provider = CPU if slot in CPU_ALLOWED else MLX
        if (
            item["model"] != model or item["expected"] != provider
            or {call["graph"] for call in item["calls"]} != graphs
            or any(call["provider"] != provider for call in item["calls"])
        ):
            reasons.append(f"unexpected_model_{slot}")
    for item in report.get("photo_24mp", []):
        if item["graph"] not in expected[item["slot"]][1]:
            reasons.append("unexpected_photo_model")
        if not _check_resolution(tier, report["ram_mb"], item):
            reasons.append("unexpected_photo_resolution")
    return {
        "tier": tier, "chip": report["chip"], "ram_mb": report["ram_mb"],
        "engine_sha256": build.get("engine_sha256"), "peak_mb": summary["peak_footprint_mb"],
        "at_target_memory": report["ram_mb"] == RAM[tier],
        "mlx_slots": len(summary["mlx_slots"]), "cpu_slots": summary["cpu_slots"],
        "large_photo_seconds": {i["slot"]: round(i["total_ms"] / 1000, 2) for i in report.get("photo_24mp", [])},
        "limitations": sorted(set(reasons)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for tier in RAM:
        parser.add_argument(f"--{tier}", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Full Git revision for the candidate build")
    args = parser.parse_args(argv)
    if not re.fullmatch("[a-f0-9]{40}", args.revision):
        parser.error("请提供安装包的完整 40 位 Git 提交号")
    try:
        results = []
        for tier in RAM:
            directory = getattr(args, tier)
            results.append(assess(tier, _read(directory / "models.json"), _read(directory / "builtin.json"), args.revision))
    except (OSError, AttributeError, KeyError, IndexError, ValueError, TypeError) as exc:
        print(f"报告不完整或无法读取，无法验收。{exc}", file=sys.stderr)
        return 2
    same = bool(results[0]["engine_sha256"]) and results[0]["engine_sha256"] == results[1]["engine_sha256"]
    passed = same and not any(result["limitations"] for result in results)
    print(json.dumps({
        "same_engine": same, "checks_passed": passed, "devices": results,
        "tested_at_target_memory": passed and all(device["at_target_memory"] for device in results),
    }, indent=2, ensure_ascii=False))
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
