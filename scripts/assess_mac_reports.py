"""Review one offline Mac report or verify both priority model packs against the same build."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

from portrait_craft.ai_runtime.apple_benchmark import MODELS
from portrait_craft.ai_runtime.apple_check import (
    CPU_ALLOWED,
    SLOTS,
    _required_ram,
    summarize,
)
from portrait_craft.ai_runtime.coreml import CPU
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.mlx_provider import _METAL_MICRO_MODELS, MLX

PRIORITY_TIERS = ("pro", "ultra")


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("报告中存在非有限数值")
    return number


_MAX_REPORT_BYTES = 8 * 1024 * 1024


def _parse(data: bytes, name: str) -> dict:
    value = json.loads(data.decode("utf8"), parse_float=_finite, parse_constant=_finite)
    if not isinstance(value, dict):
        raise TypeError(f"报告格式错误 {name}")
    return value


def _read(path: Path) -> dict:
    if path.stat().st_size > _MAX_REPORT_BYTES:
        raise ValueError(f"报告过大 {path.name}")
    return _parse(path.read_bytes(), path.name)


def _report_pair(path: Path) -> tuple[dict, dict]:
    if path.is_dir():
        return _read(path / "models.json"), _read(path / "builtin.json")
    # Read only the two named reports in memory. Never extract submissions or accept
    # duplicate members, large compressed archives or unexpected file types.
    if path.stat().st_size > 2 * _MAX_REPORT_BYTES + 65536:
        raise ValueError("检测报告包过大")
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != ["builtin.json", "models.json"]:
            raise ValueError("检测报告包须仅包含 builtin.json 和 models.json")

        def read_member(name: str) -> dict:
            info = archive.getinfo(name)
            if (
                info.file_size > _MAX_REPORT_BYTES or info.flag_bits & 1
                or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
            ):
                raise ValueError(f"无法读取检测报告 {name}")
            return _parse(archive.read(info), name)

        return read_member("models.json"), read_member("builtin.json")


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


def _count(value: object) -> bool:
    return type(value) is int and value > 0


def _valid_memory(reading: object) -> bool:
    # Reclaimable RAM, current footprint, lifetime peak, all measured in MiB.
    return (
        isinstance(reading, list) and len(reading) == 3
        and all(type(n) is int for n in reading)
        and reading[0] >= 0 and 0 < reading[1] <= reading[2]
    )


def _measured(row: dict, provider: str) -> bool:
    return (
        row.get("within_review_tolerance") is True
        and _count(row.get("ort_kernel_calls", {}).get(provider))
        and row.get("median_ms", 0) > 0
    )


def _parity_measured(item: dict) -> bool:
    comparison = item.get("comparison", {})
    # The summaries do not contain tensors. Check the reported errors and
    # consistency here, leaving element-wise tolerance checks to the engine.
    peak = comparison.get("max_abs", -1)
    if not (
        comparison.get("passed") is True and item.get("cpu_ms", 0) > 0
        and 0 <= comparison.get("mean_abs", -1) <= peak
        and 0 <= comparison.get("p99_abs", -1) <= peak
    ):
        return False
    slot = item["slot"]
    if slot in {"culling_iq", "face_embed"}:
        return 0.9999 <= comparison.get("cosine", 0) <= 1.00001 and peak < 0.002
    if slot in {"face_parsing", "scene_parsing", "interactive_seg"}:
        return (
            0.995 <= comparison.get("iou", 0) <= 1
            and comparison["mean_abs"] <= 0.002 and comparison["p99_abs"] <= 0.01
        )
    if slot == "relight":
        return (
            0 <= comparison.get("mean_degrees", -1) < 0.05
            and 0 <= comparison.get("p99_degrees", -1) <= 0.25
            and 0 <= comparison.get("max_degrees", -1) <= 2
        )
    if slot in {"matte", "depth"}:
        return (
            peak <= 4 / 255 and comparison["p99_abs"] <= 1 / 255 and comparison["mean_abs"] < 0.001
            and (slot == "depth" or 0 <= comparison.get("edge_mean_abs", -1) <= 1 / 255)
        )
    if slot == "restore":
        quality = item.get("quality", {})
        return (
            quality.get("passed") is True and 0 < quality.get("input_psnr_db", 0) < quality.get("output_psnr_db", 0)
            and math.isclose(quality["output_psnr_db"] - quality["input_psnr_db"], quality.get("gain_db", 0))
            and peak <= 8 / 255 and comparison["p99_abs"] <= 2 / 255 and comparison["mean_abs"] <= 0.5 / 255
        )
    return True


def _fixed_crop_passed(model: dict) -> bool:
    row = model.get(f"{MLX}_fixed", {})
    return bool(
        row.get("input_shapes") == {"input": [1, 4, 512, 512]}
        and _measured(row, MLX)
    )


def _tile_edge(ram_mb: int) -> int:
    # Validate what the installed engine actually chooses. Device eligibility is
    # a separate check, so a 7 GiB VM can verify the image but not a 16 GiB Mac.
    return 256 if ram_mb < 16384 else (384 if ram_mb < 24576 else 512)


def _check_resolution(tier: str, ram_mb: int, photo: dict) -> bool:
    slot = photo["slot"]
    if slot == "matte":
        edge = 2048 if tier == "ultra" else 1024
    elif slot == "depth":
        edge = 728
    elif slot == "restore":
        edge = _tile_edge(ram_mb)
        overlap = 48 if edge == 512 else 32
        # Additional invocations are possible for the dark-background retry.
        required = math.prod(math.ceil((axis - overlap) / (edge - overlap)) for axis in (4000, 6000))
        if photo["calls"] < required:
            return False
    else:
        return False
    return photo.get("input_shapes") == [[1, 3, edge, edge]]


def assess(tier: str, report: dict, builtin: dict, revision: str, engine_sha256: str | None = None) -> dict:
    if report["tier"] != tier:
        raise ValueError(f"档位不一致 {tier}")
    if not _count(report["cycles"]) or report["cycles"] > 20:
        raise ValueError("测试轮数无效")
    summary = summarize(report)
    reasons = list(summary["limitations"])
    build = report.get("build") or {}
    if build.get("revision") != revision or build != builtin.get("build") or not builtin.get("packaged"):
        reasons.append("package_mismatch")
    if engine_sha256 is not None and build.get("engine_sha256") != engine_sha256:
        reasons.append("unexpected_engine")
    if (
        builtin.get("chip") != report["chip"] or builtin.get("unified_memory_mb") != report["ram_mb"]
        or builtin.get("platform") != report.get("platform") or "arm64" not in report.get("platform", "")
    ):
        reasons.append("hardware_mismatch")
    measurements = [*report["results"], *report.get("photo_24mp", [])]
    unloaded = report.get("after_unload_mb")
    if not _valid_memory(unloaded) or not all(_valid_memory(i.get("memory_mb")) for i in measurements):
        reasons.append("invalid_memory_measurement")
    if report.get("sample_edge") != 768 or report.get("noise_sigma") != 0:
        reasons.append("unexpected_sample_size")
    names = {Path(m["filename"]).stem for m in _read(MODELS / "builtin_micro_models.json").values()}
    models = builtin.get("models", {})
    if (
        builtin.get("issues") != [] or set(models) != names or builtin.get("runs", 0) < 3
        or not 0 <= builtin.get("lut", {}).get("metal", {}).get("max_abs", -1) <= 2e-6
        or any(not _fixed_crop_passed(models.get(Path(name).stem, {})) for name in _METAL_MICRO_MODELS)
        or any(
            not _measured(m.get("cpu", {}), CPU) or not _measured(m.get(MLX, {}), MLX)
            for m in models.values()
        )
    ):
        reasons.append("builtin_or_lut_issue")
    expected = _expected(tier)
    tile_edge = _tile_edge(report["ram_mb"])
    precision = {"pro": "fp16", "pro_max": "block", "ultra": "block"}[tier]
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
        if slot == "restore" and any(
            call.get("tile_precision") != precision or call.get("shapes") != [[1, 3, tile_edge, tile_edge]]
            for call in item["calls"]
        ):
            reasons.append("unexpected_denoise_tile")
        if provider == MLX:
            if any(not _count((call.get("first_kernel_calls") or {}).get(MLX)) for call in item["calls"]):
                reasons.append("invalid_mlx_calls")
            if item["cycle"] == 1 and not _parity_measured(item):
                reasons.append(f"invalid_comparison_{slot}")
    for item in report.get("photo_24mp", []):
        if item["graph"] not in expected[item["slot"]][1]:
            reasons.append("unexpected_photo_model")
        if (
            not _count(item["calls"]) or not _count((item.get("first_kernel_calls") or {}).get(MLX))
            or item.get("cache_equal") is not True or item["total_ms"] <= 0 or item.get("cache_ms", -1) < 0
        ):
            reasons.append("invalid_photo_measurement")
        if item["slot"] == "restore" and item.get("tile_precision") != precision:
            reasons.append("unexpected_denoise_precision")
        if not _check_resolution(tier, report["ram_mb"], item):
            reasons.append("unexpected_photo_resolution")
    return {
        "tier": tier, "chip": report["chip"], "ram_mb": report["ram_mb"],
        "engine_sha256": build.get("engine_sha256"), "peak_mb": summary["peak_footprint_mb"],
        "at_target_memory": report["ram_mb"] == _required_ram(tier),
        "mlx_slots": len(summary["mlx_slots"]), "cpu_slots": summary["cpu_slots"],
        "large_photo_seconds": {i["slot"]: round(i["total_ms"] / 1000, 2) for i in report.get("photo_24mp", [])},
        "denoise": next((
            {k: i.get(k) for k in ("input_shapes", "tile_precision", "calls")}
            for i in report.get("photo_24mp", []) if i["slot"] == "restore"
        ), None),
        "limitations": sorted(set(reasons)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", type=Path, help="单独检查任一档位的报告目录或 ZIP，不判定两档是否一起通过")
    for tier in PRIORITY_TIERS:
        parser.add_argument(f"--{tier}", type=Path, help="检测工具生成的报告目录或 ZIP 文件")
    parser.add_argument("--revision", required=True, help="Full Git revision for the candidate build")
    parser.add_argument("--engine-sha256", help="Expected SHA-256 of the bundled backend executable")
    args = parser.parse_args(argv)
    if args.single:
        if args.pro or args.ultra:
            parser.error("--single 只接受一台设备的报告，不能同时传入 --pro 或 --ultra")
    elif not (args.pro and args.ultra):
        parser.error("两档复核需要 --pro 和 --ultra，只有一份报告时请使用 --single")
    if args.engine_sha256 is not None and not re.fullmatch("[a-f0-9]{64}", args.engine_sha256):
        parser.error("请提供安装包中引擎的完整 64 位小写 SHA-256")
    if not re.fullmatch("[a-f0-9]{40}", args.revision):
        parser.error("请提供安装包的完整 40 位 Git 提交号")
    try:
        if args.single:
            models, builtin = _report_pair(args.single)
            if models.get("tier") not in (*PRIORITY_TIERS, "pro_max"):
                raise ValueError("无法识别模型档位")
            device = assess(models["tier"], models, builtin, args.revision, args.engine_sha256)
            print(json.dumps({
                "scope": "single_device", "device_passed": not device["limitations"], "device": device,
            }, indent=2, ensure_ascii=False))
            return int(bool(device["limitations"]))
        results = []
        for tier in PRIORITY_TIERS:
            models, builtin = _report_pair(getattr(args, tier))
            results.append(assess(tier, models, builtin, args.revision, args.engine_sha256))
    except (
        OSError, AttributeError, KeyError, IndexError, ValueError, TypeError, OverflowError, RecursionError,
        zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError,
    ) as exc:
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
