"""Isolated Apple Silicon ONNX measurements. No photos, weights or raw traces in the report."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from portrait_craft.ai_runtime.apple_benchmark import (
    _errors,
    _execution_counts,
    _plan_devices,
)
from portrait_craft.ai_runtime.coreml import (
    COREML,
    CPU,
    coreml_provider,
    is_apple_silicon,
)
from portrait_craft.ai_runtime.manifest import (
    ModelSpec,
    load_builtin_manifest,
    load_extended_onnx_manifest,
)
from portrait_craft.ai_runtime.mlx_provider import MLX, configure_mlx
from portrait_craft.core.metal_lut import device_info, memory_info, task_gpu_counter

LAB = Path(__file__).resolve().parents[1] / "backend/build/apple-lab"


def specs(group: str) -> list[ModelSpec]:
    catalog = load_builtin_manifest().merged(load_extended_onnx_manifest())
    selected = []
    for spec in catalog.models:
        tiers = set(spec.recommended_tiers)
        if spec.runtime != "onnx" or not tiers.intersection({"pro", "pro_max", "ultra"}):
            continue
        bucket = (
            "shared"
            if {"pro", "ultra"} <= tiers
            else "pro"
            if "pro" in tiers
            else "ultra"
            if "ultra" in tiers
            else "pro_max"
        )
        if group == bucket or group == "all":
            selected.append(spec)
    return sorted(selected, key=lambda m: m.size_bytes)


def make_feeds(
    spec: ModelSpec, inputs: list[Any], edge: int | None = None, *, portrait: bool = False
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(738)
    size = (edge or 256) if spec.slot == "restore" else spec.input_size
    if spec.slot == "depth":
        size = edge or 518
    height, width = spec.preprocess.get("input_hw", (size, size))
    feeds = {}
    for item in inputs:
        name = item.name
        if name == "point_coords":
            feeds[name] = np.array([[[512, 512], [32, 32]]], np.float32)
            continue
        if name == "point_labels":
            feeds[name] = np.array([[1, 0]], np.int64)
            continue
        if name == "w":
            feeds[name] = np.array(
                0.65, np.float64 if "double" in item.type else np.float32
            )
            continue
        if len(item.shape) != 4:
            raise ValueError(f"Unknown input {name} {item.shape}")
        shape = tuple(
            d if isinstance(d, int) else default
            for d, default in zip(item.shape, (1, 3, height, width), strict=True)
        )
        value = rng.random(shape, dtype=np.float32)
        if portrait and shape[1] == 3:
            import cv2

            sample = LAB.parents[2] / "apps/mobile/public/assets/sample-portrait.jpg"
            source = cv2.imread(str(sample))
            if source is None:
                raise ValueError("Missing project sample")
            method = cv2.INTER_AREA if source.shape[0] > shape[2] or source.shape[1] > shape[3] else cv2.INTER_CUBIC
            rgb = cv2.resize(source, (shape[3], shape[2]), interpolation=method)[:, :, ::-1]
            value = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], np.float32) / 255.0
        if shape[1] == 1:
            value[:] = 0
            value[:, :, 160:270, 180:260] = 1
        elif shape[1] == 3:
            if (
                spec.preprocess.get("range") == "raw_0_255"
                or spec.slot == "face_detector"
            ):
                value *= 255
            elif "mean" in spec.preprocess:
                value -= np.asarray(spec.preprocess["mean"], np.float32)[
                    None, :, None, None
                ]
                value /= np.asarray(spec.preprocess["std"], np.float32)[
                    None, :, None, None
                ]
            elif spec.slot in ("face_restore", "face_embed"):
                value = value * 2 - 1
        dtype = {"tensor(float16)": np.float16, "tensor(float)": np.float32}[item.type]
        feeds[name] = value.astype(dtype, copy=False)
    return feeds


def measure(
    path: Path, spec: ModelSpec, mode: str, work: Path, runs: int, edge: int | None,
    *, portrait: bool = False, compact_reference: bool = False,
) -> dict:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.enable_profiling = True
    options.profile_file_prefix = str(work / mode)
    providers: list[Any] = [CPU]
    if mode == "mlx_matte" or (mode == "cpu" and compact_reference):
        from portrait_craft.ai_runtime.apple_precision import optimize_matte

        start = time.perf_counter()
        compact = work / f"{mode}_compact.onnx"
        optimize_matte(path, compact)
        promote_ms = (time.perf_counter() - start) * 1000
        path = compact
    if mode.startswith("mlx"):
        if mode.startswith("mlx_fp32"):
            from portrait_craft.ai_runtime.apple_precision import promote_fp16

            start = time.perf_counter()
            promoted = work / "promoted.onnx"
            promote_fp16(
                path,
                promoted,
                depth_edge=(edge or 518) if spec.slot == "depth" else None,
            )
            promote_ms = (time.perf_counter() - start) * 1000
            path = promoted
        configure_mlx(options)
        if mode == "mlx_eager_fixed":
            options.add_session_config_entry("ep.mlx.enable_compile", "0")
        if mode == "mlx_basic_fixed":
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        providers.insert(0, MLX)
    elif mode != "cpu":
        units = mode.split("_")[0]
        providers.insert(
            0, coreml_provider(path, units=units, profile=True, cache_root=work / mode)
        )
    if mode.endswith("_fixed"):
        dims = json.loads((work / "shapes.json").read_text())
        for dim, value in dims.items():
            options.add_free_dimension_override_by_name(dim, value)
    start = time.perf_counter()
    try:
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=providers
        )
        opt = "basic" if mode == "mlx_basic_fixed" else "default"
    except Exception:  # noqa: BLE001 - ORT reports graph fusion errors with several exception classes
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=providers
        )
        opt = "basic"
    load_ms = 1000 * (time.perf_counter() - start)
    session.disable_fallback()
    inputs = session.get_inputs()
    feeds = make_feeds(spec, inputs, edge, portrait=portrait)
    output_names = [out.name for out in session.get_outputs()]
    dims = {
        d: actual
        for item in inputs
        for d, actual in zip(item.shape, feeds[item.name].shape, strict=True)
        if isinstance(d, str) and d
    }
    if mode == "cpu":
        (work / "shapes.json").write_text(json.dumps(dims))
    start = time.perf_counter()
    first = session.run(None, feeds)
    first_ms = (time.perf_counter() - start) * 1000
    profile = Path(session.end_profiling())
    if not all(np.isfinite(value).all() for value in first):
        raise ValueError("Non-finite first result")
    del first
    timings = []
    before = task_gpu_counter()
    for _ in range(runs):
        start = time.perf_counter()
        result = session.run(None, feeds)
        timings.append((time.perf_counter() - start) * 1000)
    after = task_gpu_counter()
    stats = device_info()
    report = {
        "registered": session.get_providers(),
        "optimization": opt,
        "input_shapes": {name: list(value.shape) for name, value in feeds.items()},
        "output_shapes": [list(value.shape) for value in result],
        "dynamic": bool(dims),
        "load_ms": load_ms,
        "first_profiled_ms": first_ms,
        "median_ms": statistics.median(timings),
        "runs_ms": timings,
        "task_gpu_delta": None if before is None or after is None else after - before,
        "metal_allocated_mb": stats[1] if stats else None,
        "memory_mb": memory_info(),
    }
    if sys.platform == "darwin":
        import resource

        report["peak_rss_mb"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        )
    if mode.startswith("mlx_fp32") or mode == "mlx_matte" or compact_reference:
        report["promote_ms"] = promote_ms
    del session
    trace = json.loads(profile.read_text())
    report["ort_kernel_calls"] = _execution_counts(trace)
    if mode.startswith("mlx"):
        from collections import Counter

        report["cpu_ops"] = dict(Counter(
            event["args"]["op_name"] for event in trace
            if event.get("cat") == "Node" and event.get("args", {}).get("provider") == CPU
            and "op_name" in event["args"]
        ).most_common(16))
    if mode == "cpu":
        for i, value in enumerate(result):
            np.save(work / f"ref{i}.npy", value, allow_pickle=False)
        reference = result
    elif (work / "ref0.npy").exists():
        reference = [
            np.load(p, mmap_mode="r")
            for p in sorted(work.glob("ref*.npy"), key=lambda p: int(p.stem[3:]))
        ]
    else:
        report["within_review_tolerance"] = None
        return report
    report.update(_errors(result, reference))
    if spec.slot == "culling_iq":
        index = next(
            (i for i, n in enumerate(output_names) if "embed" in n.lower() or "pooler" in n.lower()),
            next((i for i, t in enumerate(result) if t.ndim == 2), 0),
        )

        def embedding(x: np.ndarray) -> np.ndarray:
            vec = x[0].astype(np.float32)
            if x.ndim == 3:
                vec = vec.mean(axis=0)
            norm = np.linalg.norm(vec)
            if norm < 1e-6:
                raise ValueError("Empty visual embedding")
            return vec / norm

        a, b = embedding(result[index]), embedding(reference[index])
        report["embedding"] = {**_errors([a], [b]), "cosine": float(a @ b)}
    if spec.slot == "matte":

        def alpha(value):
            v = np.asarray(value, np.float32)
            if v.min() < 0 or v.max() > 1:
                v = 1 / (1 + np.exp(-np.clip(v, -20.0, 20.0)))
            return v

        a, b = alpha(result[0]), alpha(reference[0])
        report["alpha"] = _errors([a], [b])
        report["alpha"]["p99"] = float(np.percentile(np.abs(a - b), 99))
    if spec.slot == "relight":
        for a, b in zip(result, reference, strict=True):
            if a.ndim == 4 and a.shape[1] == 3:

                def unit(x):
                    x = x.astype(np.float32)
                    return x / np.maximum(
                        np.linalg.norm(x, axis=1, keepdims=True), 1e-8
                    )

                angles = np.degrees(
                    np.arccos(np.clip((unit(a) * unit(b)).sum(axis=1), -1, 1))
                )
                report["normal_degrees"] = {
                    "mean": float(angles.mean()),
                    "p99": float(np.percentile(angles, 99)),
                }
    return report


def sanitized(error: str) -> str:
    return re.sub(r"https?://[^\s'\"]+", "[url]", error)[-650:]


def worker(path: Path, spec: ModelSpec, work: Path, mode: str, args: Any) -> dict:
    env = os.environ.copy()
    trace_path = work / "compute.gputrace"
    if args.capture and mode.startswith("mlx"):
        env.update(
            MTL_CAPTURE_ENABLED="1",
            METAL_CAPTURE_ENABLED="1",
            RUST_LOG="onnxruntime_ep_mlx=info",
            ONNXRUNTIME_EP_MLX_GPU_CAPTURE=str(trace_path),
        )
    with (work / "worker.log").open("wb") as log:
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--model",
                    spec.id,
                    "--graph",
                    str(path),
                    "--mode",
                    mode,
                    "--work",
                    str(work),
                    "--runs",
                    str(args.runs),
                    *(["--edge", str(args.edge)] if args.edge else []),
                    *(["--portrait"] if args.portrait else []),
                    *(["--compact-reference"] if args.compact_reference else []),
                ],
                timeout=args.timeout,
                env=env,
                stdout=log,
                stderr=log,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"timeout {args.timeout}s"}
    lines = (work / "worker.log").read_text(errors="replace")
    if proc.returncode:
        return {"error": f"exit {proc.returncode}: {sanitized(lines)}"}
    row = json.loads((work / f"{mode}.json").read_text())
    if args.capture and mode.startswith("mlx"):
        # Keep the trace in the disposable per-model directory. Report counts only.
        row["metal_capture"] = {
            "completed": "Metal GPU capture STOPPED" in lines,
            "bytes": sum(
                p.stat().st_size for p in trace_path.rglob("*") if p.is_file()
            ),
        }
        if not row["metal_capture"]["completed"] or not row["metal_capture"]["bytes"]:
            row["error"] = "No confirmed Metal capture"
    row["plan_preferred_devices"] = _plan_devices(lines)
    return row


def main() -> int:
    import onnxruntime as ort
    from portrait_craft.ai_runtime.manager import ModelManager

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", choices=["shared", "pro", "pro_max", "ultra", "all"], default="all"
    )
    parser.add_argument("--model", action="append")
    parser.add_argument("--models-dir", type=Path, default=LAB / "models")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument(
        "--ep",
        choices=[
            "mlx", "mlx_fp32", "mlx_fp32_fixed", "mlx_fixed", "mlx_matte",
            "mlx_eager_fixed", "mlx_basic_fixed", "CPUAndGPU_fixed",
        ],
        default="mlx",
    )
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Capture one Metal evaluation in temporary storage",
    )
    parser.add_argument(
        "--edge", type=int, choices=(252, 256, 364, 384, 512, 518, 728, 1036)
    )
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--portrait", action="store_true", help="Use the repository sample portrait")
    parser.add_argument("--compact-reference", action="store_true", help="Compare to compacted HR graph on CPU")
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--mode")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--report-name", help="Unique basename for each measurement in a shared lab")
    args = parser.parse_args()
    if args.report_name and not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.report_name):
        parser.error("Expected a report basename without directory components")
    selection = [s for s in specs(args.group) if not args.model or s.id in args.model]
    if args.model and set(args.model) != {spec.id for spec in selection}:
        parser.error("Unknown model or model outside selected group")
    if args.capture and (len(selection) != 1 or args.cpu_only or not args.ep.startswith("mlx")):
        parser.error("Capture requires one MLX model")
    if not selection or not 1 <= args.runs <= 100:
        parser.error("Select existing model IDs and 1-100 runs")
    if args.graph:
        row = measure(
            args.graph, selection[0], args.mode, args.work, args.runs, args.edge,
            portrait=args.portrait, compact_reference=args.compact_reference,
        )
        (args.work / f"{args.mode}.json").write_text(json.dumps(row, allow_nan=False))
        return 0
    if args.compact_reference and (args.ep != "mlx_matte" or any(m.id != "birefnet-hr-matting" for m in selection)):
        parser.error("Only use compact CPU reference for the HR matting comparison")
    if not args.cpu_only and (
        not is_apple_silicon()
        or (
            args.ep == "CPUAndGPU_fixed" and COREML not in ort.get_available_providers()
        )
    ):
        parser.error("Apple Silicon and the Core ML execution provider are required")
    reports = LAB / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    manager = None
    if args.download:
        if args.models_dir.resolve() != (LAB / "models").resolve():
            parser.error("Downloads use the isolated lab directory only")
        manager = ModelManager(
            models_dir=args.models_dir, strict_commercial_edition=False
        )
        manager.set_runtime_config(download_mirror="official")
    report = {
        "platform": platform.platform(),
        "ort": ort.__version__,
        "fixture": "project-sample" if args.portrait else "seed-738",
        "compact_cpu_reference": args.compact_reference,
        "models": {},
        "device": device_info(),
        "errors": [],
    }
    if manager:
        report["memory_mb"] = manager.snapshot.ram_total_mb
        report["chip"] = manager.snapshot.gpu.name
    output = reports / f"{args.report_name or args.group}.json"

    def save() -> None:
        output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")

    for spec in selection:
        print(f"Preparing {spec.id}", flush=True)
        try:
            if manager:
                for attempt in range(3):
                    try:
                        asyncio.run(
                            asyncio.wait_for(
                                manager.download_model(spec.id), timeout=180
                            )
                        )
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2 + attempt)
            for artifact in [spec, *spec.auxiliary_files]:
                path = args.models_dir / spec.id / artifact.filename
                with path.open("rb") as stream:
                    if (
                        path.stat().st_size != artifact.size_bytes
                        or hashlib.file_digest(stream, "sha256").hexdigest()
                        != artifact.sha256
                    ):
                        raise ValueError(f"Checksum mismatch: {path.name}")
                rows = report["models"][path.stem] = {}
                with tempfile.TemporaryDirectory(dir=LAB) as tmp:
                    modes = ["cpu"] if args.cpu_only else ["cpu", args.ep]
                    for mode in modes:
                        row = rows[mode] = worker(
                            path.resolve(), spec, Path(tmp), mode, args
                        )
                        if "error" in row:
                            report["errors"].append(
                                f"{path.stem} {mode}: {row['error']}"
                            )
                        elif mode != "cpu":
                            if "median_ms" in rows["cpu"]:
                                row["speedup"] = (
                                    rows["cpu"]["median_ms"] / row["median_ms"]
                                )
                            provider = MLX if mode.startswith("mlx") else COREML
                            if not row["ort_kernel_calls"].get(provider):
                                report["errors"].append(
                                    f"{path.stem} {mode}: no {provider} kernels"
                                )
                            if not row["within_review_tolerance"]:
                                report["errors"].append(
                                    f"{path.stem} {mode}: parity review needed"
                                )
                        print(path.stem, mode, row, flush=True)
                        save()
                        if (
                            mode == "cpu"
                            and "error" in row
                            and args.ep.endswith("_fixed")
                        ):
                            break
        except Exception as exc:  # noqa: BLE001 - report each broken model independently
            error = f"{spec.id}: {type(exc).__name__} {sanitized(str(exc))}"
            report["errors"].append(error)
            print(error, flush=True)
        save()
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
