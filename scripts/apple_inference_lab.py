"""Exercise target tile sizes and compare MLX execution modes without changing device detection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from portrait_craft.ai_runtime import apple_check, mlx_provider
from portrait_craft.ai_runtime.apple_benchmark import build_identity
from portrait_craft.ai_runtime.apple_metrics import compare_output
from portrait_craft.ai_runtime.coreml import CPU, is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager, RuntimeConfig
from portrait_craft.ai_runtime.mlx_provider import MLX
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.metal_lut import device_info, memory_info

LAB = Path(__file__).resolve().parents[1] / "backend/build/apple-lab"
TILES = {"pro": (384, 204), "ultra": (512, 117)}
TRIALS = ("cpu", "default-1", "eager-1", "eager-2", "default-2")
TILE_TRIALS = ("cpu", "default-1", "cache-1", "eager-1", "eager-2", "cache-2", "default-2")


def target_size(suite: HeavyAIVisionSuite, edge: int, sizes: list):
    """Request only a tile size. Keep the host memory, GPU budget and retry logic unchanged."""
    pool = suite.manager.pool
    run = pool.run_with_oom_guard

    def at_target(candidates, runner, *, providers, initial_tile_size):
        sizes.append(initial_tile_size)
        if any(spec.slot != "restore" for spec, _path in candidates):
            raise ValueError("Unexpected workload")
        return run(candidates, runner, providers=providers, initial_tile_size=edge)

    return patch.object(pool, "run_with_oom_guard", at_target)


def target_photo(suite: HeavyAIVisionSuite, tier: str, filename: str, events: list) -> dict:
    edge, required = TILES[tier]
    sizes = []
    with target_size(suite, edge, sizes):
        try:
            result = apple_check._photo_result(suite, apple_check.photo_sample(), "restore", events, filename)
        except Exception:
            # Keep sufficient context for a failed CI step, without retaining any image data.
            retry = next(((i, e["precision_fallback"]) for i, e in enumerate(events, 1) if e.get("precision_fallback")), None)
            print("Tile calls", len(events), "first precision retry", retry, flush=True)
            raise
    if len(sizes) != 1 or result["calls"] < required or result["input_shapes"] != [[1, 3, edge, edge]]:
        raise ValueError("The target workload was not executed")
    if filename in mlx_provider._DENOISE_DIMS and result.get("tile_precision") != mlx_provider.denoiser_precision(
        filename, (1, 3, edge, edge),
    ):
        raise ValueError("Unexpected denoiser precision")
    result.update(host_tile_limit=sizes[0], requested_edge=edge, grid_tiles=required)
    return result


def measure_images(
    suite: HeavyAIVisionSuite, tier: str, filename: str, events: list, trial: str, folder: Path, slot: str,
) -> list:
    """Use the same sequence of unique images in each isolated process. Keep the first call separate."""
    provider = CPU if trial == "cpu" else MLX
    size = TILES[tier][0] if slot == "restore" else (1024 if tier == "pro" else 2048)
    rows = []
    for i in range(6 if slot == "restore" else 2):
        image = apple_check.sample_image(i, 768)
        if slot == "restore":
            y, x = ((dim - size) // 2 for dim in image.shape[:2])
            image = image[y:y + size, x:x + size].copy()
        digest = hashlib.sha256(image).hexdigest()
        events.clear()
        start = time.perf_counter()
        result = apple_check.exercise(suite, image, slot, portrait=True)
        elapsed = 1000 * (time.perf_counter() - start)
        stats = suite.manager.pool.status()
        if (
            stats.oom_events or stats.last_fallback_reason or len(events) != 1
            or events[0]["provider"] != provider or events[0]["graph"] != filename
            or events[0]["shapes"] != [[1, 3, size, size]]
            or (provider == MLX and not (events[0]["first_kernel_calls"] or {}).get(MLX))
            or np.ptp(result) < 0.1 or hashlib.sha256(image).hexdigest() != digest
        ):
            raise ValueError(f"{slot} result, provider, input or memory check failed")
        reference = folder / f"{tier}-{digest}.npy"
        if provider == CPU:
            with reference.open("xb") as f:
                np.save(f, result, allow_pickle=False)
        metrics = compare_output(slot, result, np.load(reference, allow_pickle=False))
        rows.append({
            "exposure": i, "input_sha256": digest, "total_ms": round(elapsed, 2),
            "call": events[0], "comparison": metrics, "memory_mb": memory_info(),
        })
        print(tier, trial, i, round(elapsed, 2), metrics, flush=True)
    return rows


def run_trial(tier: str, task: str, trial: str, folder: Path) -> dict:
    class LabManager(ModelManager):
        _write_receipts = False

        def _load_config(self) -> RuntimeConfig:
            return RuntimeConfig(tier_override=tier, execution_mode="serial")

    manager = LabManager(models_dir=LAB / "models", cache_dir=folder / f"{tier}-{trial}", strict_commercial_edition=False)
    slot = "matte" if task == "matte" else "restore"
    spec = manager.catalog.get(manager.recommended_models_for_tier()[slot])
    if not spec or not manager.verify_model(spec.id)["verified"]:
        raise ValueError(f"Prepare {tier} {slot} in the isolated lab first")
    events = []
    manager.pool._session_factory = lambda p, eps: apple_check.ObservedSession(p, [CPU] if trial == "cpu" else eps, events)
    suite = HeavyAIVisionSuite(manager)
    report = {
        "scope": "source_experiment", "build": build_identity(), "platform": platform.platform(),
        "chip": manager.snapshot.gpu.name, "hardware_model": apple_check._hardware_model(),
        "ram_mb": manager.snapshot.ram_total_mb, "budget_mb": manager.pool.vram_budget_mb,
        "metal_device": device_info(), "tier": tier, "model": spec.id, "trial": trial, "task": task,
        "device_check_passed": False,
    }
    configure = mlx_provider.configure_mlx

    def settings(opts, **kwargs):
        configure(opts, **kwargs)
        if trial.startswith("eager-"):
            opts.add_session_config_entry("ep.mlx.enable_compile", "0")
        report["mlx_cache_bytes"] = int(opts.get_session_config_entry("ep.mlx.cache_limit_bytes"))
        report["compile_disabled"] = trial.startswith("eager-")

    trim = mlx_provider._trim_tile_cache

    def release():
        trim()
        report["cache_reset"] = True

    # Only the isolated comparison pins an allocator size. The 24 MP test
    # exercises the production choice, including its real memory readings.
    cache = nullcontext()
    if task == "throughput":
        fixed_mb = 512 if trial.startswith("cache-") else 128
        cache = patch.object(mlx_provider, "_tile_cache_mb", return_value=fixed_mb)
    with patch.object(mlx_provider, "configure_mlx", settings), patch.object(mlx_provider, "_trim_tile_cache", release), cache:
        try:
            if task == "tiles":
                report["photo"] = target_photo(suite, tier, spec.filename, events)
            else:
                size = target_size(suite, TILES[tier][0], []) if task == "throughput" else nullcontext()
                with size:
                    report["results"] = measure_images(suite, tier, spec.filename, events, trial, folder, slot)
        finally:
            manager.pool.unload_all()
    if report.get("mlx_cache_bytes") == 512 << 20 and not report.get("cache_reset"):
        raise RuntimeError("The larger MLX cache was not released")
    report["after_unload_mb"] = memory_info()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True, choices=TILES)
    parser.add_argument("--task", choices=("tiles", "matte", "throughput"), required=True)
    parser.add_argument("--trial", choices=TILE_TRIALS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not is_apple_silicon() or not device_info() or os.environ.get("PORTRAIT_CRAFT_APPLE_BACKEND", "auto") != "auto":
        parser.error("Use a native Apple Silicon host with Metal and automatic providers")
    reports = LAB / "reports/performance"
    if args.task == "throughput":
        reports = reports / "throughput"
    reports.mkdir(parents=True, exist_ok=True)
    if args.trial:
        # A unique parent-owned directory prevents reusing stale CPU references.
        folder = Path(os.environ["PC_TRIAL_DIR"]).resolve(strict=True)
        report = run_trial(args.tier, args.task, args.trial, folder)
        apple_check._write_report(reports / f"{args.tier}-{args.trial}.json", report)
        return int(not all(row["comparison"]["passed"] for row in report["results"]))
    with tempfile.TemporaryDirectory(prefix="pc-trials-") as temp:
        if args.task == "tiles":
            report = run_trial(args.tier, args.task, "tiles", Path(temp))
            apple_check._write_report(reports / f"{args.tier}-tiles.json", report)
            print(json.dumps(report, indent=2))
        else:
            for trial in (TRIALS if args.task == "matte" else TILE_TRIALS):
                subprocess.run(
                    [sys.executable, __file__, "--tier", args.tier, "--task", args.task, "--trial", trial],
                    env={**os.environ, "PC_TRIAL_DIR": temp}, timeout=2100, check=True,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
