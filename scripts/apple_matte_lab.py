"""Compare BiRefNet projection layouts on Metal. Use only private working graphs and the built-in sample."""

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
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from apple_inference_lab import LAB
from portrait_craft.ai_runtime import apple_check, apple_precision
from portrait_craft.ai_runtime.apple_metrics import compare_output
from portrait_craft.ai_runtime.coreml import CPU, is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager, RuntimeConfig
from portrait_craft.ai_runtime.mlx_provider import MLX
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.metal_lut import device_info, memory_info

ORDER = ("cpu", "control-1", "shared-1", "linear16-1", "linear16-2", "shared-2", "control-2")
HEAD_ORDER = ("cpu", "control-1", "strips-1", "composed-1", "composed-2", "strips-2", "control-2")
OUT = LAB / "reports/matte-projections"
SAMPLES = ("portrait", "shadow-grain", "fit")
EDGES = {"pro": 1024, "ultra": 2048}


def _projections(graph, *, half: bool, pairs: int = 99) -> dict:
    """Match two backbone passes using the same static matrix. Never touch the attention products."""
    from onnx import TensorProto, helper

    weights = {w.name: w for w in graph.initializer if len(w.dims) == 2}
    aliases = {n.output[0]: n.input[0] for n in graph.node if n.op_type == "Identity" and n.input[0] in weights}
    uses = Counter(i for n in graph.node for i in n.input)
    static = {key: key for key in weights}
    static.update(aliases)
    matched = Counter(n.input[1] for n in graph.node if n.op_type == "MatMul" and n.input[1] in static)
    if (
        len(weights) != pairs or set(aliases.values()) != set(weights) or len(aliases) != pairs
        or any(w.data_type != TensorProto.FLOAT for w in weights.values())
        or any(uses[k] != (1 if k in aliases else 2) or matched[k] != 1 for k in static)
        or any(v.name in static for v in [*graph.input, *graph.output])
    ):
        raise ValueError("Expected paired BiRefNet projections")
    nodes = []
    converted = set()
    seen = set(static) | {o for n in graph.node for o in n.output}
    prefix = "pc_matte_mm_"
    if any(name.startswith(prefix) for name in seen):
        raise ValueError("Projection name collision")
    count = 0
    for node in graph.node:
        if node.op_type == "Identity" and node.output[0] in aliases:
            continue
        if node.op_type != "MatMul" or node.input[1] not in static:
            nodes.append(node)
            continue
        weight = static[node.input[1]]
        node.input[1] = weight
        count += 1
        if not half:
            nodes.append(node)
            continue
        # Cast each constant only once. Keep bias, normalization, softmax,
        # attention scores, residuals and the entire matte decoder in float32.
        key = prefix + weight
        if key not in converted:
            nodes.append(helper.make_node("Cast", [weight], [key], to=TensorProto.FLOAT16))
            converted.add(key)
        x, y = f"{prefix}x{count}", f"{prefix}y{count}"
        output = node.output[0]
        nodes.append(helper.make_node("Cast", [node.input[0]], [x], to=TensorProto.FLOAT16))
        node.input[:] = [x, key]
        node.output[0] = y
        nodes.extend([node, helper.make_node("Cast", [y], [output], to=TensorProto.FLOAT)])
    del graph.node[:]
    graph.node.extend(nodes)
    for i in reversed(range(len(graph.value_info))):
        if graph.value_info[i].name in aliases:
            del graph.value_info[i]
    return {"pairs": len(aliases), "projections": count, "fp16_matrices": len(converted)}


def _samples():
    yield "portrait", apple_check.sample_image(0, 768)
    dark = apple_check.sample_image(1, 960).astype(np.float32) * 0.48
    grain = np.random.default_rng(148).standard_normal(dark.shape, dtype=np.float32)
    yield "shadow-grain", np.clip(np.rint(dark[:, ::-1] + 8 * grain), 0, 255).astype(np.uint8)
    yield "fit", cv2.resize(apple_check.photo_sample(), (960, 1440), interpolation=cv2.INTER_AREA)


def _trial(tier: str, name: str, folder: Path) -> dict:
    class LabManager(ModelManager):
        _write_receipts = False

        def _load_config(self):
            return RuntimeConfig(tier_override=tier, execution_mode="serial")

    manager = LabManager(models_dir=LAB / "models", cache_dir=folder / name, strict_commercial_edition=False)
    spec = manager.catalog.get(manager.recommended_models_for_tier()["matte"])
    if not spec or not manager.verify_model(spec.id)["verified"]:
        raise ValueError("Prepare the model in the isolated lab first")
    mode = name.split("-")[0]
    events = []
    expected = CPU if mode == "cpu" else MLX
    manager.pool._session_factory = lambda p, eps: apple_check.ObservedSession(p, [CPU] if expected == CPU else eps, events)
    suite = HeavyAIVisionSuite(manager)
    report = {
        "trial": name, "tier": tier, "model": spec.id, "weight_sha256": spec.sha256, "chip": manager.snapshot.gpu.name,
        "platform": platform.platform(), "ram_mb": manager.snapshot.ram_total_mb, "metal_device": device_info(),
        "revision": os.environ.get("GITHUB_SHA"), "scope": "source_matte_experiment", "device_check_passed": False,
        "results": [], "completed": False,
    }
    original = apple_precision.optimize_matte

    def prepare(source, target):
        import onnx

        start = time.perf_counter()
        original(source, target)
        report["prepare_ms"] = round((time.perf_counter() - start) * 1000, 2)
        if mode == "control":
            return
        # The production transformer has already validated the catalog digest,
        # reduced the decoder's temporary buffers and streamed the large tensors.
        start = time.perf_counter()
        working = onnx.load(target, load_external_data=False)
        if mode in ("strips", "composed"):
            from apple_matte_head_lab import shrink_rgb

            report["layout"] = shrink_rgb(working.graph, EDGES[tier], mode)
        else:
            report["layout"] = _projections(working.graph, half=mode == "linear16")
        onnx.save_model(working, target)
        report["rewrite_ms"] = round((time.perf_counter() - start) * 1000, 2)

    output = OUT / f"{tier}-{name}.json"
    try:
        with patch.object(apple_precision, "optimize_matte", prepare):
            for label, pixels in _samples():
                before = hashlib.sha256(pixels).hexdigest()
                events.clear()
                started = time.perf_counter()
                alpha = apple_check.exercise(suite, pixels, "matte", portrait=True)
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                pool = manager.pool.status()
                if (
                    pool.oom_events or pool.last_fallback_reason or len(events) != 1
                    or hashlib.sha256(pixels).hexdigest() != before or np.ptp(alpha) < 0.1
                ):
                    raise ValueError("Unexpected matte, fallback or memory event")
                ref = folder / f"{before}.npy"
                if mode == "cpu":
                    with ref.open("xb") as stream:
                        np.save(stream, alpha, allow_pickle=False)
                control = np.load(ref, allow_pickle=False)
                comparison = compare_output("matte", alpha, control)
                edges = (control > 0.02) & (control < 0.98)
                if not np.any(edges):
                    raise ValueError("Missing portrait boundary")
                row = {
                    "sample": label, "input": before, "alpha": hashlib.sha256(np.ascontiguousarray(alpha)).hexdigest(),
                    "call": events[0], "ms": elapsed, "memory_mb": memory_info(), "comparison": comparison,
                    "edge_pixels": int(edges.sum()), "edge_p99": float(np.percentile(np.abs(alpha[edges] - control[edges]), 99)),
                }
                unchanged = folder / f"{before}-control.npy"
                if name == "control-1":
                    with unchanged.open("xb") as stream:
                        np.save(stream, alpha, allow_pickle=False)
                if mode in ("strips", "composed"):
                    baseline = np.load(unchanged, allow_pickle=False)
                    row["vs_control"] = _boundaries(alpha, baseline, edges)
                report["results"].append(row)
                apple_check._write_report(output, report)
                print(tier, name, label, elapsed, comparison, flush=True)
    finally:
        manager.pool.unload_all()
    report.update(after_unload_mb=memory_info(), completed=True)
    apple_check._write_report(output, report)
    return report


def _boundaries(alpha: np.ndarray, reference: np.ndarray, edges: np.ndarray) -> dict:
    if alpha.ndim != 2 or alpha.shape != reference.shape or edges.shape != alpha.shape or not edges.any():
        raise ValueError("Invalid matte samples")
    delta = np.abs(alpha - reference) * 255.0
    border = np.concatenate([delta[:2].ravel(), delta[-2:].ravel(), delta[:, :2].ravel(), delta[:, -2:].ravel()])
    return {
        "max_levels": float(delta.max()), "edge_p99_levels": float(np.percentile(delta[edges], 99)),
        "border_max_levels": float(border.max()), "corner_max_levels": float(delta[[0, -1]][:, [0, -1]].max()),
    }


def _compare(rows: list[dict], *, head: bool = False) -> dict:
    expected = HEAD_ORDER if head else ORDER
    if [r["trial"] for r in rows] != list(expected) or not all(r["completed"] for r in rows):
        raise ValueError("Incomplete matte comparison")
    fields = ("revision", "tier", "platform", "ram_mb", "chip", "model", "weight_sha256")
    tier = rows[0]["tier"]
    evidence = {}
    for r in rows:
        mode = r["trial"].split("-")[0]
        if any(r[k] != rows[0][k] for k in fields) or tuple(s["sample"] for s in r["results"]) != SAMPLES:
            raise ValueError("Mismatched matte trial")
        if mode in ("linear16", "shared") and r.get("layout") != {
            "pairs": 99, "projections": 198, "fp16_matrices": 99 if mode == "linear16" else 0,
        }:
            raise ValueError("Missing layout evidence")
        if mode in ("strips", "composed") and r.get("layout") != {
            "mode": mode, "edge": EDGES[tier], "conv_count": 9 if mode == "composed" else 2 * (EDGES[tier] // 256),
        }:
            raise ValueError("Unexpected head layout")
        for row, original in zip(r["results"], rows[0]["results"], strict=True):
            call = row["call"]
            if (
                row["ms"] <= 0 or not row["memory_mb"] or row["input"] != original["input"]
                or row["edge_pixels"] != original["edge_pixels"] or call["graph"] != original["call"]["graph"]
                or call["shapes"] != [[1, 3, EDGES[tier], EDGES[tier]]]
                or call["provider"] != (CPU if mode == "cpu" else MLX)
                or (mode != "cpu" and not (call["first_kernel_calls"] or {}).get(MLX))
            ):
                raise ValueError("Input, memory or provider evidence missing")
        passed = all(s["comparison"]["passed"] for s in r["results"])
        if mode in ("strips", "composed"):
            for sample in r["results"]:
                checks = sample["vs_control"]
                peak = checks["max_levels"]
                if not (0 <= checks["corner_max_levels"] <= checks["border_max_levels"] <= peak
                        and 0 <= checks["edge_p99_levels"] <= peak):
                    raise ValueError("Invalid border comparison")
                passed = passed and peak <= 1.0
        if mode in ("control", "cpu") and not passed:
            raise ValueError("Baseline differs from CPU")
        evidence[r["trial"]] = {
            "parity": passed, "first_ms": r["results"][0]["ms"], "total_ms": round(sum(s["ms"] for s in r["results"]), 2),
            "peak_mb": max([s["memory_mb"][2] for s in r["results"]] + [r["after_unload_mb"][2]]),
        }
    for group in zip(*(r["results"] for r in rows), strict=True):
        if any(group[a]["alpha"] != group[b]["alpha"] for a, b in ((1, 6), (2, 5), (3, 4))):
            raise ValueError("Repeated matte changed")
        if not head and group[1]["alpha"] != group[2]["alpha"]:
            raise ValueError("Lossless weight sharing changed the matte")
    if head:
        return {
            "measurements": evidence,
            "accepted": {
                mode: all(evidence[f"{mode}-{i}"]["parity"] for i in (1, 2)) for mode in ("strips", "composed")
            },
        }
    return {"measurements": evidence, "shared_bit_exact": True, "linear16_parity": all(
        evidence[f"linear16-{i}"]["parity"] for i in (1, 2)
    )}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True, choices=EDGES)
    parser.add_argument("--head", action="store_true", help="Compare full-resolution RGB projections")
    parser.add_argument("--trial", choices=set(ORDER + HEAD_ORDER), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not is_apple_silicon() or not device_info() or os.environ.get("PORTRAIT_CRAFT_APPLE_BACKEND", "auto") != "auto":
        parser.error("Run on an Apple Silicon Mac with the default providers")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.trial:
        _trial(args.tier, args.trial, Path(os.environ["PC_TRIAL_DIR"]).resolve(strict=True))
        return
    with tempfile.TemporaryDirectory(prefix="pc-matte-") as folder:
        rows = []
        failures = []
        for trial in (HEAD_ORDER if args.head else ORDER):
            job = subprocess.run(
                [sys.executable, __file__, "--tier", args.tier, "--trial", trial],
                env={**os.environ, "PC_TRIAL_DIR": folder}, check=False,
            )
            if job.returncode:
                if trial == "cpu":
                    job.check_returncode()
                failures.append(trial)
                continue
            rows.append(json.loads((OUT / f"{args.tier}-{trial}.json").read_text(encoding="utf8")))
        if failures:
            raise SystemExit(f"Failed matte trials {failures}")
        result = _compare(rows, head=args.head)
        apple_check._write_report(OUT / f"{args.tier}-summary.json", result)
        print(json.dumps(result, indent=2))
        if not args.head and not result["linear16_parity"]:
            print("Rejected the half precision trial. The existing CPU parity threshold was exceeded.")


if __name__ == "__main__":
    main()
