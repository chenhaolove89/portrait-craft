"""Compare shipped ONNX graphs with CPU and measure the native Metal LUT separately."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from portrait_craft.ai_runtime.coreml import (
    COREML,
    CPU,
    coreml_provider,
    is_apple_silicon,
    micro_coreml,
)
from portrait_craft.ai_runtime.mlx_provider import MLX, configure_mlx
from portrait_craft.core.luts import CubeLUT, _apply_lut_cpu
from portrait_craft.core.metal_lut import device_info, memory_info, metal_lut, task_gpu_counter

MODELS = Path(__file__).resolve().parents[1] / "models"


def build_identity() -> dict[str, str | None]:
    """Identify the actual frozen engine without collecting local paths or host identifiers."""
    import hashlib

    from portrait_craft import __version__

    revision = os.environ.get("GITHUB_SHA", "")
    digest = None
    if getattr(sys, "frozen", False):
        engine = Path(sys.executable).resolve()
        stamp = engine.parent.parent / "Resources" / "portrait-craft-revision.txt"
        try:
            revision = stamp.read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            revision = ""
        with engine.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "version": __version__,
        "revision": revision if re.fullmatch(r"[0-9a-f]{40}", revision) else None,
        "engine_sha256": digest,
    }


def _feeds(inputs: list[Any], edge: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(610)
    dimensions = {"batch": 1, "height": edge, "width": edge}
    feeds = {}
    for item in inputs:
        if item.name == "ngram_vec":
            dimensions["batch"] = 4
        shape = tuple(dim if isinstance(dim, int) else dimensions[dim] for dim in item.shape)
        if item.type != "tensor(float)":
            raise ValueError(f"Unsupported benchmark input type {item.type}")
        feeds[item.name] = rng.uniform(-0.5, 0.5, shape).astype(np.float32)
    return feeds


def _image_feeds(inputs: list[Any], edge: int, path: Path | None = None) -> dict[str, np.ndarray]:
    """Generate repeatable NCHW tensors for standalone image models and their masks."""
    rng = np.random.default_rng(73)
    dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(uint8)": np.uint8}
    hw = (edge, edge)
    if path:
        from portrait_craft.ai_runtime.manifest import (
            load_builtin_manifest,
            load_extended_onnx_manifest,
        )

        for catalog in [load_builtin_manifest(), load_extended_onnx_manifest()]:
            for spec in catalog.models:
                if spec.filename == path.name:
                    hw = tuple(spec.preprocess.get("input_hw", hw))
    feeds = {}
    for item in inputs:
        shape = item.shape
        if len(shape) != 4 or shape[1] not in (1, 3, 4, "num_channels", "channels") or item.type not in dtypes:
            raise ValueError(f"Expected NCHW images or masks, got {item.name} {shape} {item.type}")
        if isinstance(shape[0], int) and shape[0] != 1:
            raise ValueError("Only batch-one image models are supported")
        channels = shape[1] if isinstance(shape[1], int) else 3
        height, width = [dim if isinstance(dim, int) else default for dim, default in zip(shape[2:], hw, strict=True)]
        if min(height, width) < 1 or max(height, width) > 4096:
            raise ValueError("Unsupported image dimensions")
        pixels = rng.random((1, channels, height, width), dtype=np.float32)
        if channels == 1:
            pixels = (pixels > 0.8).astype(np.float32)
        if item.type == "tensor(uint8)":
            pixels *= 255
        feeds[item.name] = pixels.astype(dtypes[item.type], copy=False)
    return feeds


def _timed(run: Callable[[], Any], repeats: int) -> tuple[Any, dict[str, float]]:
    start = time.perf_counter()
    run()
    first_ms = (time.perf_counter() - start) * 1000
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        value = run()
        times.append((time.perf_counter() - start) * 1000)
    return value, {"first_ms": first_ms, "median_ms": statistics.median(times)}


def _errors(actual: list[np.ndarray], expected: list[np.ndarray]) -> dict[str, float]:
    if not actual or len(actual) != len(expected):
        raise ValueError("Output count mismatch")
    peak = 0.0
    within_tolerance = True
    total = count = 0
    for a, b in zip(actual, expected, strict=True):
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Invalid output shape or non-finite values")
        diff = np.abs(a.astype(np.float32, copy=False) - b.astype(np.float32, copy=False))
        within_tolerance &= bool(np.allclose(a, b, rtol=1e-2, atol=2e-3))
        peak = max(peak, float(diff.max()))
        total += float(diff.sum(dtype=np.float64))
        count += diff.size
    return {"max_abs": peak, "mean_abs": total / count, "within_review_tolerance": within_tolerance}


def _execution_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    # A fused subgraph is one ORT kernel. These are dispatches, not operator percentages.
    return dict(Counter(
        event["args"]["provider"] for event in events
        if event.get("cat") == "Node" and event.get("args", {}).get("provider")
    ))


def _plan_devices(log: str) -> dict[str, int]:
    # Core ML reports preferred compute devices. The plan is not a hardware trace.
    counts: Counter[str] = Counter()
    for device in re.findall(r"Device Usage:\s*(.*?), Estimated Cost:", log):
        name = device.lower()
        if "gpu" in name:
            counts["gpu"] += 1
        elif "neuralengine" in name or "neural engine" in name:
            counts["ane"] += 1
        elif "cpu" in name:
            counts["cpu"] += 1
        else:
            counts["unknown"] += 1
    return dict(counts)


@contextmanager
def _capture_plan(path: Path):
    # NSLog writes to fd 2. Used only by the standalone, single-threaded diagnostic.
    with path.open("wb") as log:
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def _session(
    ort: Any, path: Path, units: str | None, work: Path, *,
    trace: bool = False, crop: tuple[int, int] | None = None,
) -> Any:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    providers: list[Any] = [CPU]
    source: str | bytes = str(path)
    if units == MLX:
        configure_mlx(opts)
        if crop is not None:
            opts.add_free_dimension_override_by_name("batch", 1)
            opts.add_free_dimension_override_by_name("height", crop[0])
            opts.add_free_dimension_override_by_name("width", crop[1])
        providers.insert(0, MLX)
    elif units and path.parent != MODELS:
        providers.insert(0, coreml_provider(path, units=units, profile=trace, cache_root=work / "cache"))
    elif units:
        source, provider = micro_coreml(
            opts, path, units=units, profile=trace, cache_root=work / "cache", crop=crop,
        )
        providers.insert(0, provider)
    else:
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
    if trace:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(work / "trace")
    optimization = "default"
    try:
        session = ort.InferenceSession(source, sess_options=opts, providers=providers)
    except Exception:
        # The FP16 ViTPose graph can hit ORT's SimplifiedLayerNormFusion bug.
        # Change graph optimizations only. Preserve the requested compute units.
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        optimization = "basic_retry"
        session = ort.InferenceSession(source, sess_options=opts, providers=providers)
    session.disable_fallback()
    return session, optimization


def _measure_graph(
    ort: Any, path: Path, units: str | None, edge: int, repeats: int,
    reference: list[np.ndarray] | None = None, *, fixed: bool = False,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    with tempfile.TemporaryDirectory(prefix="pc-ort-") as tmp:
        work = Path(tmp)
        start = time.perf_counter()
        crop = (edge, edge) if fixed else None
        session, optimization = _session(ort, path, units, work, crop=crop)
        load_ms = (time.perf_counter() - start) * 1000
        variable_crop = path.parent == MODELS and any(
            "height" in x.shape and "width" in x.shape for x in session.get_inputs()
        )
        inputs = session.get_inputs()
        feeds = _feeds(inputs, edge) if path.parent == MODELS else _image_feeds(inputs, edge, path)
        before = task_gpu_counter()
        result, timing = _timed(partial(session.run, None, feeds), repeats)
        after = task_gpu_counter()
        stats = device_info()
        registered = session.get_providers()
        del session
        # Profile separately to keep instrumentation out of the measured latency.
        log = work / "devices.log"
        with _capture_plan(log):
            traced, trace_optimization = _session(ort, path, units, work, trace=True, crop=crop)
            if trace_optimization != optimization or traced.get_providers() != registered:
                raise RuntimeError("Profiling and timed sessions used different providers or optimizations")
            traced.run(None, feeds)
            report = Path(traced.end_profiling())
            del traced
        counts = _execution_counts(json.loads(report.read_text(encoding="utf-8")))
        devices = _plan_devices(log.read_text(encoding="utf-8", errors="replace"))
        return {
            "load_ms": load_ms, **timing,
            "optimization": optimization,
            "variable_crop": variable_crop,
            "input_shapes": {name: list(value.shape) for name, value in feeds.items()},
            "registered": registered,
            "task_gpu_delta": None if before is None or after is None else after - before,
            "metal_allocated_mb": stats[1] if stats else None,
            "memory_mb": memory_info(),
            "ort_kernel_calls": counts,
            "plan_preferred_devices": devices,
            **_errors(result, reference if reference is not None else result),
        }, result


def _measure_lut(repeats: int, cpu_only: bool) -> dict[str, Any]:
    rng = np.random.default_rng(73)
    # Non-aligned count crosses the native buffer boundary and exercises the tail.
    source = rng.random((1025, 1027, 3), dtype=np.float32)
    lut = CubeLUT(33, rng.random((33, 33, 33, 3), dtype=np.float32), (0, 0.1, 0), (0.9, 1, 1))
    expected, cpu = _timed(lambda: _apply_lut_cpu(source, lut, 0.67), repeats)
    result: dict[str, Any] = {"cpu": cpu, "pixels": source.size // 3}
    if not cpu_only:
        (actual, gpu_ms), metal = _timed(lambda: metal_lut(source, lut, 0.67), repeats)
        result["metal"] = {
            **metal, **_errors([actual], [expected]), "last_command_buffers_ms": gpu_ms,
            "speedup": cpu["median_ms"] / metal["median_ms"],
        }
    return result


def main(argv: list[str] | None = None) -> int:
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true", help="Check the reference path on any OS")
    mode.add_argument("--mlx", action="store_true", help="Measure the Metal-backed MLX provider")
    parser.add_argument("--fixed-crops", action="store_true", help="Also measure fixed-size MLX portrait crops")
    parser.add_argument("--edge", type=int, choices=(128, 256, 384, 512), default=256)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--onnx", action="append", type=Path, help="Limit to specified local ONNX graph(s)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.fixed_crops and (not args.mlx or args.onnx):
        parser.error("Use --fixed-crops with --mlx and bundled models")
    if not 1 <= args.runs <= 100:
        parser.error("--runs must be between 1 and 100")
    if not args.cpu_only and not is_apple_silicon():
        parser.error("Apple Silicon is required")
    if not args.cpu_only and not args.mlx and COREML not in ort.get_available_providers():
        parser.error("Core ML is required")
    if args.onnx:
        paths = [p.expanduser().resolve() for p in args.onnx]
        if any(p.suffix.lower() != ".onnx" or not p.is_file() for p in paths):
            parser.error("--onnx requires an existing .onnx file")
        if len({p.stem for p in paths}) != len(paths):
            parser.error("Model basenames must be distinct")
    else:
        manifest = json.loads((MODELS / "builtin_micro_models.json").read_text(encoding="utf-8"))
        paths = [MODELS / spec["filename"] for spec in manifest.values()]
    report: dict[str, Any] = {
        "platform": platform.platform(), "ort": ort.__version__, "runs": args.runs,
        "build": build_identity(), "packaged": bool(getattr(sys, "frozen", False)),
        "cpu_only": args.cpu_only, "models": {}, "issues": [], "review": [],
    }
    if is_apple_silicon():
        from portrait_craft.ai_runtime.hardware import HardwareProfiler

        hardware = HardwareProfiler().profile()
        report.update(
            chip=hardware.gpu.name, unified_memory_mb=hardware.ram_total_mb,
            gpu_budget_mb=hardware.gpu.vram_total_mb, tier=hardware.effective_tier,
        )
    issues = report["issues"]
    for path in paths:
        name = path.stem
        row: dict[str, Any] = {}
        report["models"][name] = row
        try:
            row["cpu"], reference = _measure_graph(ort, path, None, args.edge, args.runs)
        except Exception as exc:
            issues.append(f"{name} CPU: {exc}")
            continue
        if args.cpu_only:
            continue
        modes = [(MLX, False)] if args.mlx else [("CPUAndGPU", False), ("ALL", False)]
        if row["cpu"]["variable_crop"]:
            if not args.mlx:
                modes.extend([("CPUAndGPU", True), ("ALL", True)])
            elif args.fixed_crops:
                modes.append((MLX, True))
        for units, fixed in modes:
            mode = f"{units}_fixed" if fixed else units
            try:
                probe, _ = _measure_graph(ort, path, units, args.edge, args.runs, reference, fixed=fixed)
                row[mode] = probe
                probe["speedup"] = row["cpu"]["median_ms"] / probe["median_ms"]
                provider = MLX if args.mlx else COREML
                if provider not in probe["registered"] or not probe["ort_kernel_calls"].get(provider):
                    issues.append(f"{name} {mode}: no {provider} kernel observed")
                if not probe["within_review_tolerance"]:
                    issues.append(f"{name} {mode}: review output difference vs CPU")
                if probe["speedup"] < 1:
                    report["review"].append(f"{name} {mode}: slower than CPU")
                if not args.mlx and not probe["plan_preferred_devices"].get("gpu"):
                    report["review"].append(f"{name} {mode}: no GPU preference observed")
            except Exception as exc:
                issues.append(f"{name} {mode}: {exc}")
    try:
        report["lut"] = _measure_lut(args.runs, args.cpu_only)
        if not args.cpu_only and report["lut"]["metal"]["max_abs"] > 2e-6:
            issues.append("Metal LUT failed CPU parity")
        if not args.cpu_only and report["lut"]["metal"]["last_command_buffers_ms"] <= 0:
            report["review"].append("Metal command-buffer timestamps unavailable")
    except Exception as exc:
        issues.append(f"LUT: {exc}")
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(f"{len(report['models'])} models, {len(issues)} issues, "
              f"{len(report['review'])} review entries. Report: {args.output}")
    else:
        print(payload)
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
