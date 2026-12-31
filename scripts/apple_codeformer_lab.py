"""Isolated CodeFormer test. Keep the precision boundaries of the verified editor models."""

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
from portrait_craft.ai_runtime import apple_benchmark, apple_check, apple_precision
from portrait_craft.ai_runtime.apple_metrics import compare_output
from portrait_craft.ai_runtime.coreml import CPU, is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager, RuntimeConfig
from portrait_craft.ai_runtime.mlx_provider import MLX, _verify_weight
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.metal_lut import device_info, memory_info

OUT = LAB / "reports/codeformer"
MODELS = {"pro": "codeformer-fp16", "ultra": "codeformer-fp32"}
ORDER = ("cpu", "original-1", "resize-1", "lookup-1", "lookup-2", "resize-2", "original-2")
CASES = {"portrait": 0.80, "dim": 0.65, "mirror": 0.95, "noisy": 0.80}


def _double(node, initial, edge):
    """Only replace exact integer duplication, with the source spatial dimensions known."""
    from onnx import helper, numpy_helper

    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    if (node.domain or node.op_type != "Resize" or len(node.input) != 3 or len(node.output) != 1
            or attrs.get("coordinate_transformation_mode") != b"asymmetric"
            or attrs.get("mode") != b"nearest" or attrs.get("nearest_mode") != b"floor"
            or node.input[1] not in initial or node.input[2] not in initial
            or list(initial[node.input[1]].dims) != [0]
            or numpy_helper.to_array(initial[node.input[2]]).tolist() != [1, 1, 2, 2]):
        raise ValueError("Unknown upsampling rule")
    key = f"pc_codeformer_2x_{edge}"
    indices = numpy_helper.from_array(np.arange(2 * edge, dtype=np.int64) // 2, key)
    return indices, [
        helper.make_node("Gather", [node.input[0], key], [key + "_rows"], axis=2),
        helper.make_node("Gather", [key + "_rows", key], list(node.output), axis=3),
    ]


def _lookup(graph, initial):
    """Keep the softmax. Select the first maximum just like sorted TopK with K=1."""
    from onnx import TensorProto, helper, numpy_helper

    # The FP16 export leaves a dead cast on TopK's unused values. Never
    # remove it if the values are consumed by another node or exposed.
    for i, node in enumerate(graph.node):
        if node.name == "/TopK_output_cast0":
            used = {x for n in graph.node for x in n.input} | {x.name for x in graph.output}
            if (node.domain or node.op_type != "Cast" or list(node.input) != ["/TopK_output_cast_0"]
                    or len(node.output) != 1 or node.output[0] in used):
                raise ValueError("Unexpected use of TopK values")
            del graph.node[i]
            break
    begin, = (i for i, n in enumerate(graph.node) if n.name == "/TopK")
    end, = (i for i, n in enumerate(graph.node) if n.name == "/MatMul")
    segment = graph.node[begin:end + 1]
    kinds = Counter(n.op_type for n in segment)
    expected = Counter([
        "TopK", "Reshape", "Shape", "Gather", "Unsqueeze", "Concat", "ConstantOfShape",
        "Cast", "Expand", "ScatterElements", "Cast", "MatMul",
    ])
    if kinds != expected or any(n.domain for n in segment):
        raise ValueError("Unexpected codebook selection")
    first, last = segment[0], segment[-1]
    internal = {k for n in segment[:-1] for k in n.output}
    external = {k for i, n in enumerate(graph.node) if i < begin or i > end for k in n.input}
    external.update(y.name for y in graph.output)
    scatter, = (n for n in segment if n.op_type == "ScatterElements")
    reshape, = (n for n in segment if n.op_type == "Reshape")
    expand, = (n for n in segment if n.op_type == "Expand")
    base, = (n for n in segment if n.op_type == "ConstantOfShape")
    casts = {n.input[0]: n for n in segment if n.op_type == "Cast"}
    weight = "quantize.embedding.weight"
    if (internal & external or first.op_type != "TopK" or last.op_type != "MatMul"
            or {a.name: a.i for a in first.attribute} != {"axis": 2, "largest": 1, "sorted": 1}
            or numpy_helper.to_array(initial[first.input[1]]).tolist() != [1]
            or first.output[1] != reshape.input[0] or reshape.output[0] != scatter.input[1]
            or numpy_helper.to_array(initial[reshape.input[1]]).tolist() != [-1, 1]
            or {a.name: a.i for a in scatter.attribute} != {"axis": 1}
            or numpy_helper.to_array(base.attribute[0].t).tolist() != [0]
            or casts[base.output[0]].output[0] != scatter.input[0]
            or expand.output[0] != scatter.input[2] or numpy_helper.to_array(initial[expand.input[0]]).item() != 1
            or casts[scatter.output[0]].output[0] != last.input[0]
            or last.input[1] not in (weight, "InsertedPrecisionFreeCast_" + weight)
            or list(initial[weight].dims) != [1024, 256]):
        raise ValueError("Unexpected codebook links, scan order or weights")

    flat = numpy_helper.from_array(np.array([-1], np.int64), "pc_codeformer_flat")
    graph.initializer.append(flat)
    # The result of one-hot matrix multiplication is precisely the selected row.
    replace = [
        helper.make_node("ArgMax", [first.input[0]], ["pc_codeformer_index"], axis=2, keepdims=0),
        helper.make_node("Reshape", ["pc_codeformer_index", flat.name], ["pc_codeformer_rows"]),
        helper.make_node("Gather", [last.input[1], "pc_codeformer_rows"], list(last.output), axis=0),
    ]
    retained = [*graph.node[:begin], *replace, *graph.node[end + 1:]]
    del graph.node[:]
    graph.node.extend(retained)
    for i in reversed(range(len(graph.value_info))):
        if graph.value_info[i].name in internal:
            del graph.value_info[i]

    # The desktop reads the scalar dtype from the session before populating it.
    # A single float cast from the original double can be performed at that boundary.
    fidelity, = (x for x in graph.input if x.name == "w")
    cast, = (n for n in graph.node if "w" in n.input)
    if (fidelity.type.tensor_type.elem_type != TensorProto.DOUBLE or fidelity.type.tensor_type.shape.dim
            or cast.op_type != "Cast" or cast.attribute[0].i != TensorProto.FLOAT):
        raise ValueError("Unexpected fidelity input")
    fidelity.type.tensor_type.elem_type = TensorProto.FLOAT


def _prepare(source: Path, target: Path, mode: str):
    import onnx

    if (source.name not in {"codeformer_fp16.onnx", "codeformer_fp32.onnx"} or target.exists()
            or target.is_symlink() or source.resolve() == target.resolve() or mode not in {"resize", "lookup"}):
        raise ValueError("Use verified CodeFormer weights and a new working file")
    _verify_weight(source)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = source
        if source.name == "codeformer_fp16.onnx":
            path = Path(tmp) / "rounded.onnx"
            apple_precision.preserve_cpu_rounding(source, path)
        model = onnx.load(path)
    graph = model.graph
    version, = (v.version for v in model.opset_import if not v.domain)
    if (version != 11 or [x.name for x in graph.input] != ["x", "w"]
            or [y.name for y in graph.output] != ["y", "logits", "style_feat"]
            or any(k.startswith("pc_codeformer_") for n in graph.node for k in (*n.input, *n.output))):
        raise ValueError("Unknown graph interface")
    dims = graph.input[0].type.tensor_type.shape.dim
    if dims[0].dim_param != "batch" or [d.dim_value for d in dims[1:]] != [3, 512, 512]:
        raise ValueError("Unexpected face shape")
    dims[0].dim_value = 1
    initial = {x.name: x for x in graph.initializer}
    if mode == "lookup":
        _lookup(graph, initial)
    nodes = []
    sizes = {f"/blocks.{8 + 3 * i}_1/Resize": 16 << i for i in range(5)}
    for node in graph.node:
        if node.op_type != "Resize":
            nodes.append(node)
        else:
            weight, pair = _double(node, initial, sizes.pop(node.name))
            graph.initializer.append(weight)
            nodes.extend(pair)
    if sizes:
        raise ValueError("Missing fixed upsampling stage")
    del graph.node[:]
    graph.node.extend(nodes)
    with target.open("xb") as stream:
        onnx.save_model(model, stream)
    del graph, model, nodes, initial
    onnx.checker.check_model(str(target))


def _samples():
    for label, fidelity in CASES.items():
        rgb = apple_check.sample_image(0, 768, noise_sigma=7 if label == "noisy" else 0)
        h, w = rgb.shape[:2]
        crop = cv2.resize(rgb[h//10:h*6//10, w//8:w*19//24], (512, 512))
        if label == "dim":
            crop = cv2.convertScaleAbs(crop, alpha=0.72)
        elif label == "mirror":
            crop = cv2.flip(crop, 1)
        yield label, crop, fidelity


def _run(folder: Path, tier: str, trial: str) -> None:
    class Manager(ModelManager):
        _write_receipts = False

        def _load_config(self):
            return RuntimeConfig(tier_override=tier, execution_mode="serial", model_preference="quality")

    manager = Manager(models_dir=LAB / "models", cache_dir=folder / trial, strict_commercial_edition=False)
    spec = manager.catalog.get(manager.recommended_models_for_tier()["face_restore"])
    if spec.id != MODELS[tier] or not manager.verify_model(spec.id)["verified"]:
        raise ValueError("Expected the verified optional restoration model")
    path = manager.resolve_model_path(spec)
    mode = trial.split("-")[0]
    provider = CPU if mode == "cpu" else MLX
    report = {
        "scope": "codeformer_experiment", "revision": os.environ["GITHUB_SHA"], "tier": tier,
        "model": spec.id, "weights": spec.sha256, "platform": platform.platform(),
        "chip": manager.snapshot.gpu.name, "ram_mb": manager.snapshot.ram_total_mb, "trial": trial,
        "completed": False, "device_check_passed": False, "prepare_ms": 0, "cpu_ops": {}, "samples": [],
    }
    output = OUT / f"{tier}-{trial}.json"
    events, details = [], []
    counts = apple_benchmark._execution_counts

    def trace(rows):
        report["cpu_ops"] = dict(Counter(
            e["args"].get("op_name", "?") for e in rows
            if e.get("cat") == "Node" and e.get("args", {}).get("provider") == CPU
        ))
        return counts(rows)

    class Monitor(apple_check.ObservedSession):
        def run(self, outputs, feeds):
            image_input = hashlib.sha256(np.ascontiguousarray(feeds["x"])).hexdigest()
            values = super().run(outputs, feeds)
            _, scores, _ = values
            if scores.shape != (1, 256, 1024) or not all(np.isfinite(y).all() for y in values):
                raise ValueError("Invalid outputs")
            codes = scores.argmax(axis=2).astype(np.int32)
            details.append({
                "input": image_input, "fidelity": float(np.float32(feeds["w"])),
                "argmax": hashlib.sha256(codes).hexdigest(),
            })
            return values

    def factory(source, providers):
        if source != path or (provider == MLX and providers[0] != MLX):
            raise ValueError("Wrong file or unexpected fallback")
        if mode in {"resize", "lookup"}:
            started = time.perf_counter()
            target = folder / f"{trial}.onnx"
            _prepare(source, target, mode)
            report["prepare_ms"] = round((time.perf_counter() - started) * 1000, 3)
            source = target
        return Monitor(source, [CPU] if provider == CPU else providers, events)

    manager.pool._session_factory = factory
    suite = HeavyAIVisionSuite(manager)
    try:
        with patch.object(apple_benchmark, "_execution_counts", trace):
            for label, patch_rgb, w in _samples():
                events.clear()
                details.clear()
                before = hashlib.sha256(patch_rgb).hexdigest()
                start = time.perf_counter()
                result = suite.restore_face_crop(patch_rgb, fidelity_w=w)
                total = round((time.perf_counter() - start) * 1000, 3)
                state = manager.pool.status()
                if (not result or result[1] != spec.id or state.last_fallback_reason or state.oom_events
                        or before != hashlib.sha256(patch_rgb).hexdigest() or len(events) != 1 or len(details) != 1
                        or events[0]["provider"] != provider or events[0]["shapes"] != [[1, 3, 512, 512], []]
                        or details[0]["fidelity"] != float(np.float32(w))):
                    raise ValueError("Invalid restoration request")
                pixels = np.ascontiguousarray(result[0])
                if pixels.dtype != np.uint8 or pixels.shape != patch_rgb.shape or np.array_equal(pixels, patch_rgb):
                    raise ValueError("Invalid restoration result")
                refs = {}
                for kind, writer in (("cpu", "cpu"), ("original", "original-1")):
                    if kind == "original" and mode == "cpu":
                        continue
                    ref = folder / f"{label}-{kind}.npy"
                    if trial == writer:
                        with ref.open("xb") as stream:
                            np.save(stream, pixels, allow_pickle=False)
                    refs[kind] = compare_output("face_restore", pixels, np.load(ref, allow_pickle=False))
                report["samples"].append({
                    "label": label, "photo": before, "output": hashlib.sha256(pixels).hexdigest(), **details[0],
                    "memory_mb": memory_info(), "total_ms": total, "call": events[0], **refs,
                })
                apple_check._write_report(output, report)
                print(tier, trial, label, total, events[0]["first_kernel_calls"], refs, flush=True)
    finally:
        manager.pool.unload_all()
    _verify_weight(path)
    report.update(completed=True, after_unload_mb=memory_info())
    apple_check._write_report(output, report)


def _compare(rows):
    if [r["trial"] for r in rows] != list(ORDER):
        raise ValueError("Unexpected trial sequence")
    for trial in rows:
        name = trial["trial"]
        if (not trial["completed"] or trial["scope"] != "codeformer_experiment" or trial["device_check_passed"]
                or trial["model"] != MODELS[trial["tier"]] or [s["label"] for s in trial["samples"]] != list(CASES)
                or any(trial[k] != rows[0][k] for k in ("tier", "revision", "platform", "chip", "ram_mb", "weights"))):
            raise ValueError("Inconsistent model, device or inputs")
        expected = CPU if name == "cpu" else MLX
        for ref, sample in zip(rows[0]["samples"], trial["samples"], strict=True):
            call = sample["call"]
            if (sample["total_ms"] <= 0 or sample["memory_mb"][2] <= 0
                    or any(sample[k] != ref[k] for k in ("photo", "input", "fidelity"))
                    or sample["fidelity"] != float(np.float32(CASES[sample["label"]]))
                    or call["shapes"] != [[1, 3, 512, 512], []] or call["provider"] != expected):
                raise ValueError("Mismatched face input or provider")
            if expected == MLX:
                kernels = call["first_kernel_calls"]
                if (not kernels.get(MLX) or kernels.get(CPU, 0) != sum(trial["cpu_ops"].values())
                        or kernels != trial["samples"][0]["call"]["first_kernel_calls"]):
                    raise ValueError("Inconsistent kernel evidence")
    summary = {}
    for i in (1, 2, 3):
        a, b = rows[i], rows[-i]
        if (a["cpu_ops"] != b["cpu_ops"]
                or a["samples"][0]["call"]["first_kernel_calls"] != b["samples"][0]["call"]["first_kernel_calls"]
                or any(x[k] != y[k] for x, y in zip(a["samples"], b["samples"], strict=True)
                       for k in ("argmax", "output"))):
            raise ValueError("Inconsistent repeat")
        same = all(x["argmax"] == y["argmax"] for x, y in zip(a["samples"], rows[1]["samples"], strict=True))
        summary[a["trial"].split("-")[0]] = {
            "passed": same and all(s[k]["passed"] for r in (a, b) for s in r["samples"] for k in ("cpu", "original")),
            "same_argmax_as_original": same,
            "max_vs_cpu": max(s["cpu"]["max_abs"] for s in a["samples"]),
            "max_vs_original": max(s["original"]["max_abs"] for s in a["samples"]),
            "kernels": a["samples"][0]["call"]["first_kernel_calls"], "cpu_ops": a["cpu_ops"],
            "first_ms": [r["samples"][0]["total_ms"] for r in (a, b)],
            "total_ms": [round(sum(s["total_ms"] for s in r["samples"]), 3) for r in (a, b)],
            "peak_mb": [max(s["memory_mb"][2] for s in r["samples"]) for r in (a, b)],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=MODELS, required=True)
    parser.add_argument("--trial", choices=ORDER)
    args = parser.parse_args()
    if not is_apple_silicon() or not device_info() or os.getenv("GITHUB_ACTIONS") != "true":
        parser.error("Use an isolated Apple Silicon lab")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.trial:
        _run(Path(os.environ["PC_CODEFORMER_DIR"]), args.tier, args.trial)
        return
    with tempfile.TemporaryDirectory(prefix="pc-codeformer-") as folder:
        rows = []
        for trial in ORDER:
            env = {**os.environ, "PC_CODEFORMER_DIR": folder, "PORTRAIT_CRAFT_APPLE_BACKEND": "auto"}
            subprocess.run([sys.executable, __file__, "--tier", args.tier, "--trial", trial], env=env, check=True)
            rows.append(json.loads((OUT / f"{args.tier}-{trial}.json").read_text(encoding="utf8")))
        summary = _compare(rows)
        apple_check._write_report(OUT / f"{args.tier}-summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
