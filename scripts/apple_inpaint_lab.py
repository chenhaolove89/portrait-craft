"""Compare the shipped LaMa calls and equivalent matrix products on one Apple GPU."""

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
from apple_vision_smoke import LAB
from portrait_craft.ai_runtime import apple_benchmark, apple_check, mlx_provider
from portrait_craft.ai_runtime.apple_metrics import compare_output
from portrait_craft.ai_runtime.coreml import CPU, is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager, RuntimeConfig
from portrait_craft.ai_runtime.mlx_provider import MLX, _verify_weight
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.metal_lut import device_info, memory_info

ORDER = ("cpu", "original-1", "bound-1", "fixed-1", "matrix-1", "matrix-2", "fixed-2", "bound-2", "original-2")
INPUTS = ("cheek", "hair", "knit", "rim")
OUT = LAB / "reports/inpaint"


def _matrix_products(graph) -> int:
    """Only lower the verified two-dimensional contractions in the fixed LaMa graph."""
    products = [n for n in graph.node if n.op_type == "Einsum"]
    if len(products) != 216 or any(
        n.domain or len(n.input) != 2 or len(n.output) != 1
        or len(n.attribute) != 1 or n.attribute[0].name != "equation" or n.attribute[0].s != b"ij,jk->ik"
        for n in products
    ):
        raise ValueError("Unexpected LaMa contractions")
    for node in products:
        node.op_type = "MatMul"
        del node.attribute[:]
    return len(products)


def _prepare(source: Path, dest: Path, matrix: bool) -> int:
    import onnx

    if source.name != "lama_fp32.onnx" or dest.exists():
        raise ValueError("Use the original LaMa file and a new temporary graph")
    _verify_weight(source)
    model = onnx.load(source)
    graph = model.graph
    if len(graph.input) != 2 or len(graph.output) != 1:
        raise ValueError("Unknown input layout")
    for item, channels in zip(graph.input, (3, 1), strict=True):
        dims = item.type.tensor_type.shape.dim
        if dims[0].dim_param != "batch" or [d.dim_value for d in dims[1:]] != [channels, 512, 512]:
            raise ValueError("Unexpected input shape")
        dims[0].dim_value = 1
    for item in (*graph.value_info, *graph.output):
        for dim in item.type.tensor_type.shape.dim:
            if dim.dim_param == "batch":
                dim.dim_value = 1
    count = _matrix_products(graph) if matrix else 0
    onnx.checker.check_model(model)
    onnx.save(model, dest)
    return count


def _samples():
    # Same 512 x 512 network input as the desktop. Check a wider selection,
    # a hard image edge and a non-square patch that goes through resizing.
    full = apple_check.sample_image(0, 960)
    for idx, (name, x, y, w, h) in enumerate((
        ("cheek", 62, 92, 512, 512), ("hair", 110, 30, 512, 512),
        ("knit", 40, 470, 600, 450), ("rim", 24, 184, 512, 512),
    )):
        patch_rgb = full[y:y+h, x:x+w].copy()
        mask = np.zeros((h, w), np.uint8)
        if idx == 0:
            cv2.circle(mask, (195, 263), 22, 255, -1)
        elif idx == 1:
            cv2.line(mask, (144, 114), (340, 71), 255, 18)
        elif idx == 2:
            cv2.ellipse(mask, (290, 317), (74, 30), -10, 0, 360, 255, -1)
        else:
            cv2.rectangle(mask, (0, 120), (67, 249), 255, -1)
        yield name, patch_rgb, mask


def _run(name: str, folder: Path) -> None:
    class LabManager(ModelManager):
        def _load_config(self):
            return RuntimeConfig(tier_override="pro", execution_mode="serial")

    manager = LabManager(models_dir=LAB / "models", cache_dir=folder / name, strict_commercial_edition=False)
    spec = manager.catalog.get(manager.recommended_models_for_tier()["inpaint"])
    if (spec.id != "lama-inpaint-large" or manager.recommended_models_for_tier("ultra")["inpaint"] != spec.id
            or not manager.verify_model(spec.id)["verified"]):
        raise ValueError("Expected verified LaMa weights shared by Pro and Ultra")
    source = manager.resolve_model_path(spec)
    mode = name.split("-")[0]
    # Each trial owns a fresh process. Only the old-graph control opts out
    # of the normal session's batch binding. The original weight never changes.
    if mode == "original" and mlx_provider._FIXED_INPUTS.pop("lama_fp32.onnx", None) != {"batch": 1}:
        raise ValueError("Missing LaMa batch binding")
    provider = CPU if mode == "cpu" else MLX
    report = {
        "scope": "source_lama_comparison", "trial": name, "revision": os.environ.get("GITHUB_SHA"),
        "chip": manager.snapshot.gpu.name, "ram_mb": manager.snapshot.ram_total_mb, "platform": platform.platform(),
        "device_check_passed": False, "completed": False, "weights": spec.sha256, "products": 0,
        "prepare_ms": 0, "samples": [],
    }
    output = OUT / f"{name}.json"
    events = []
    capture_counts = apple_benchmark._execution_counts

    def capture(trace):
        report["cpu_ops"] = dict(Counter(
            row["args"].get("op_name", "?") for row in trace
            if row.get("cat") == "Node" and row.get("args", {}).get("provider") == CPU
        ))
        return capture_counts(trace)

    def factory(path, providers):
        if path != source or (provider == MLX and providers[0] != MLX):
            raise ValueError("Unexpected slot fallback")
        if mode in ("fixed", "matrix"):
            started = time.perf_counter()
            path = folder / f"{name}.onnx"
            report["products"] = _prepare(source, path, mode == "matrix")
            report["prepare_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return apple_check.ObservedSession(path, [CPU] if provider == CPU else providers, events)

    manager.pool._session_factory = factory
    suite = HeavyAIVisionSuite(manager)
    try:
        with patch.object(apple_benchmark, "_execution_counts", capture):
            for label, rgb, mask in _samples():
                before, area = hashlib.sha256(rgb).hexdigest(), hashlib.sha256(mask).hexdigest()
                events.clear()
                start = time.perf_counter()
                result = suite.inpaint_roi(rgb, mask, engine_mode="ai", local_only=True)
                elapsed = round((time.perf_counter() - start) * 1000, 2)
                state = manager.pool.status()
                if (not result or result[1] != spec.id or state.oom_events or state.last_fallback_reason
                        or len(events) != 1 or events[0]["provider"] != provider
                        or events[0]["shapes"] != [[1, 3, 512, 512], [1, 1, 512, 512]]
                        or (provider == MLX and not events[0]["first_kernel_calls"].get(MLX))):
                    raise ValueError("Unexpected inpainting path")
                fixed = result[0]
                if (fixed.shape != rgb.shape or fixed.dtype != np.uint8
                        or before != hashlib.sha256(rgb).hexdigest() or area != hashlib.sha256(mask).hexdigest()
                        or not np.array_equal(fixed[mask == 0], rgb[mask == 0]) or np.array_equal(fixed, rgb)):
                    raise ValueError("Changed input or invalid selected region")
                chosen = fixed[mask != 0]
                cpu_file, base_file = (folder / f"{label}-{k}.npy" for k in ("cpu", "baseline"))
                if name in ("cpu", "original-1"):
                    with (cpu_file if name == "cpu" else base_file).open("xb") as stream:
                        np.save(stream, chosen, allow_pickle=False)
                cpu = compare_output("inpaint", chosen, np.load(cpu_file, allow_pickle=False))
                baseline = compare_output("inpaint", chosen, np.load(base_file, allow_pickle=False)) if name != "cpu" else None
                report["samples"].append({
                    "label": label, "image": before, "mask": area, "pixels": len(chosen),
                    "output": hashlib.sha256(fixed).hexdigest(), "outside_unchanged": True,
                    "call": events[0], "total_ms": elapsed, "memory_mb": memory_info(), "cpu": cpu, "original": baseline,
                })
                apple_check._write_report(output, report)
                print(name, label, elapsed, cpu, flush=True)
    finally:
        manager.pool.unload_all()
    report.update(completed=True, after_unload_mb=memory_info())
    apple_check._write_report(output, report)


def _compare(trials):
    if [t["trial"] for t in trials] != list(ORDER):
        raise ValueError("Incomplete trial sequence")
    for t in trials:
        if (not t["completed"] or t["products"] != (216 if t["trial"].startswith("matrix") else 0)
                or any(t[key] != trials[0][key] for key in ("platform", "revision", "weights", "chip", "ram_mb"))
                or [x["label"] for x in t["samples"]] != list(INPUTS)):
            raise ValueError("Trial identity, order or inputs changed")
        for s, ref in zip(t["samples"], trials[0]["samples"], strict=True):
            if (not s["outside_unchanged"] or s["total_ms"] <= 0 or s["pixels"] < 1
                    or any(s[k] != ref[k] for k in ("mask", "image", "pixels"))):
                raise ValueError("Unequal selections")
            if t["trial"] != "cpu":
                kernels = s["call"]["first_kernel_calls"]
                if not kernels.get(MLX) or kernels.get(CPU, 0) != sum(t["cpu_ops"].values()):
                    raise ValueError("Missing or inconsistent kernel evidence")
    outcome = {}
    for i in range(1, len(ORDER) // 2 + 1):
        first, second = trials[i], trials[-i]
        pair = (first, second)
        if [x["output"] for x in first["samples"]] != [x["output"] for x in second["samples"]]:
            raise ValueError("Repeated output differs")
        outcome[first["trial"].split("-")[0]] = {
            "passed": all(x["cpu"]["passed"] and x["original"]["passed"] for t in pair for x in t["samples"]),
            "first_ms": [t["samples"][0]["total_ms"] for t in pair],
            "all_ms": [round(sum(s["total_ms"] for s in t["samples"]), 2) for t in pair],
            "peak_mb": [max(s["memory_mb"][2] for s in t["samples"]) for t in pair],
            "kernels": [t["samples"][0]["call"]["first_kernel_calls"] for t in pair],
            "max_error": max(s["cpu"]["max_abs"] for t in pair for s in t["samples"]),
        }
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", choices=ORDER)
    args = parser.parse_args()
    if not is_apple_silicon() or not device_info():
        parser.error("Requires native Apple Silicon and Metal")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.trial:
        _run(args.trial, Path(os.environ["PC_INPAINT_LAB"]))
        return
    with tempfile.TemporaryDirectory(prefix="pc-inpaint-") as folder:
        rows = []
        for name in ORDER:
            env = {**os.environ, "PC_INPAINT_LAB": folder, "PORTRAIT_CRAFT_APPLE_BACKEND": "auto"}
            subprocess.run([sys.executable, __file__, "--trial", name], check=True, env=env)
            rows.append(json.loads((OUT / f"{name}.json").read_text()))
        result = _compare(rows)
        apple_check._write_report(OUT / "summary.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
