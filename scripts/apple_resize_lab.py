"""Compare the original and optional-input Resize forms in three approved Apple graphs."""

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

CASES = {
    "face": ("pro", "face_parsing", "segformer_b5_face_parsing_fp16.onnx"),
    "small": ("pro", "relight", "metric3d_v2_vits_fp16.onnx"),
    "large": ("ultra", "relight", "metric3d_v2_vitl_fp16.onnx"),
}
RESIZES = {"face": 4, "small": 24, "large": 44}
ORDER = ("cpu", "original-1", "optional-1", "optional-2", "original-2")
INPUTS = ("portrait", "dim", "noisy")
FACE_INPUTS = (*INPUTS, "mirror", "close")
FACE_ORDER = ("cpu", "original-1", "optional-1", "folded-1", "folded-2", "optional-2", "original-2")
COLD_FACE_ORDER = ("cpu", "folded-cold", *FACE_ORDER[1:])
OUT = LAB / "reports/resize"


def _upgrade(model, case: str) -> dict[str, int]:
    """Omit empty optional parameters. Retain the promoted weights and the editor's input dimensions."""
    import onnx

    graph = model.graph
    version, = model.opset_import
    if (case not in CASES or version.domain or version.version != (12 if case == "face" else 11)
            or any(n.domain for n in graph.node) or model.functions):
        raise ValueError("Unexpected model or opset")
    parents = {k: n for n in graph.node for k in n.output}
    initializers = {x.name: x for x in graph.initializer}
    ranks = {x.name: len(x.type.tensor_type.shape.dim) for x in (*graph.input, *graph.value_info)}
    count = Counter()
    indices = {}

    def empty(name):
        while name in parents and parents[name].op_type == "Cast":
            name = parents[name].input[0]
        tensor = initializers.get(name)
        if name in parents and parents[name].op_type == "Constant":
            tensor = next((a.t for a in parents[name].attribute if a.name == "value"), None)
        if tensor is None or list(tensor.dims) != [0] or onnx.numpy_helper.to_array(tensor).size:
            raise ValueError("Resize argument is not an empty constant")

    def check_softmax(node, axis):
        # Opset 11 flattens trailing dimensions. All audited attention scores have
        # Softmax on the last axis, where the opset 13 meaning is the same.
        rank = ranks.get(node.input[0])
        if case == "face":
            scale = parents[node.input[0]]
            scores = parents[scale.input[0]]
            if scale.op_type != "Div" or scores.op_type != "MatMul":
                raise ValueError("Unexpected attention scores")
            for key in scores.input:
                transpose = parents[key]
                if transpose.op_type != "Transpose" or not any(
                    a.name == "perm" and len(a.ints) == 4 for a in transpose.attribute
                ):
                    raise ValueError("Unexpected attention input")
            rank = 4
        if not rank or rank - 1 != axis:
            raise ValueError("Only last-axis Softmax is supported")

    for n in graph.node:
        attrs = {a.name: a for a in n.attribute}
        if n.op_type == "Resize":
            if (len(n.input) not in (3, 4) or not n.input[-1]
                    or attrs["mode"].s not in (b"linear", b"nearest", b"cubic")
                    or attrs["coordinate_transformation_mode"].s not in (b"align_corners", b"half_pixel", b"asymmetric")):
                raise ValueError("Unexpected Resize")
            for i in range(1, len(n.input) - 1):
                empty(n.input[i])
                n.input[i] = ""
            count[n.op_type] += 1
        elif n.op_type == "Softmax":
            check_softmax(n, attrs["axis"].i)
            count["Softmax"] += 1
        elif n.op_type in ("Split", "Squeeze", "Unsqueeze", "ReduceSum"):
            key = "split" if n.op_type == "Split" else "axes"
            if len(n.input) != 1 or key not in attrs or not attrs[key].ints:
                raise ValueError(f"Unexpected {n.op_type} signature")
            values = tuple(attrs[key].ints)
            if values not in indices:
                label = f"pc_axes_{len(indices)}"
                if label in initializers or label in parents:
                    raise ValueError("Duplicate initializer name")
                graph.initializer.append(onnx.numpy_helper.from_array(np.array(values, np.int64), label))
                indices[values] = label
            n.input.append(indices[values])
            n.attribute.remove(attrs[key])
            count[n.op_type] += 1
    if count["Resize"] != RESIZES[case] or not count["Softmax"]:
        raise ValueError("Unknown graph structure")
    version.version = 13
    return dict(count)


def _convert(source, target, case, *, fold=False):
    import onnx

    if source.name != CASES[case][2] or source.resolve() == target.resolve() or not target.is_file():
        raise ValueError("Expected an isolated promoted graph")
    _verify_weight(source)
    # Read the small promoted graph only. onnx.version_converter discards
    # external weight descriptors when it imports the intermediate graph.
    model = onnx.load(target, load_external_data=False)
    result = _upgrade(model, case)
    if fold:
        if case != "face":
            raise ValueError("Expected the face decoder")
        from apple_segformer_lab import fold_face_projection

        result.update(fold_face_projection(model.graph, target.parent))
    onnx.save_model(model, target)
    onnx.checker.check_model(str(target))
    return result


def _sample(label):
    index = INPUTS.index(label)
    image = apple_check.sample_image(index, 768 if index < 2 else 960, noise_sigma=7 if index == 2 else 0)
    return cv2.convertScaleAbs(image, alpha=0.68) if label == "dim" else image


def _run(case: str, trial: str, folder: Path, *, decoder=False) -> None:
    tier, slot, filename = CASES[case]

    class Manager(ModelManager):
        _write_receipts = False

        def _load_config(self):
            return RuntimeConfig(tier_override=tier, execution_mode="serial", model_preference="quality")

    manager = Manager(models_dir=LAB / "models", cache_dir=folder / trial, strict_commercial_edition=False)
    spec = manager.catalog.get(manager.recommended_models_for_tier(tier)[slot])
    if spec.filename != filename or not manager.verify_model(spec.id)["verified"]:
        raise ValueError("Expected verified original model")
    source = manager.resolve_model_path(spec)
    provider = CPU if trial == "cpu" else MLX
    change = trial.startswith(("optional", "folded"))
    raw = []
    report = {
        "scope": "decoder_experiment" if decoder else "resize_experiment",
        "case": case, "trial": trial, "revision": os.environ.get("GITHUB_SHA"),
        "model": spec.id, "weights": spec.sha256, "platform": platform.platform(), "chip": manager.snapshot.gpu.name,
        "ram_mb": manager.snapshot.ram_total_mb, "completed": False, "device_check_passed": False,
        "samples": [], "updates": {}, "cpu_ops": {}, "prepare_ms": 0.0,
    }
    events = []
    inputs = []
    output = OUT / f"{case}-{trial}.json"
    original = apple_precision.promote_fp16
    dispatches = apple_benchmark._execution_counts

    def prepare(path, target):
        start = time.perf_counter()
        original(path, target)
        if change:
            report["updates"] = _convert(path, target, case, fold=trial.startswith("folded"))
        report["prepare_ms"] = round((time.perf_counter() - start) * 1000, 3)

    def capture(trace):
        report["cpu_ops"] = dict(Counter(
            e["args"].get("op_name", "?") for e in trace
            if e.get("cat") == "Node" and e.get("args", {}).get("provider") == CPU
        ))
        return dispatches(trace)

    class Monitor(apple_check.ObservedSession):
        def run(self, outputs, feeds):
            tensor, = feeds.values()
            inputs.append(hashlib.sha256(np.ascontiguousarray(tensor)).hexdigest())
            values = super().run(outputs, feeds)
            if decoder:
                scores, = values
                raw.append(scores)
            return values

    def factory(path, requested):
        if path != source or (provider == MLX and requested[0] != MLX):
            raise ValueError("Unexpected fallback")
        return Monitor(path, [CPU] if provider == CPU else requested, events)

    manager.pool._session_factory = factory
    suite = HeavyAIVisionSuite(manager)
    try:
        with patch.object(apple_precision, "promote_fp16", prepare), patch.object(
            apple_benchmark, "_execution_counts", capture,
        ):
            if decoder:
                from apple_segformer_lab import face_measurement, parse_faces
            for label in (FACE_INPUTS if decoder else INPUTS):
                events.clear()
                inputs.clear()
                raw.clear()
                rgb = _sample(label if label in INPUTS else "portrait")
                before = hashlib.sha256(rgb).hexdigest()
                start = time.perf_counter()
                if decoder:
                    maps = parse_faces(suite, rgb, label)
                else:
                    out = apple_check.exercise(suite, rgb, slot, portrait=True)
                ms = round((time.perf_counter() - start) * 1000, 3)
                details = {}
                if decoder:
                    scores, = raw
                    out, details = face_measurement(folder, trial, label, maps, scores)
                    del scores, maps
                state = manager.pool.status()
                if (state.oom_events or state.last_fallback_reason or len(events) != 1 or len(inputs) != 1
                        or before != hashlib.sha256(rgb).hexdigest() or events[0]["provider"] != provider
                        or events[0]["graph"] != filename or not np.isfinite(out).all()):
                    raise ValueError("Unexpected provider, cache hit or changed input")
                if slot == "relight" and not np.allclose(np.linalg.norm(out, axis=2), 1, atol=0.01):
                    raise ValueError("Invalid normals")
                control, reference = (folder / f"{label}-{name}.npy" for name in ("cpu", "original"))
                if trial in ("cpu", "original-1"):
                    with (control if trial == "cpu" else reference).open("xb") as f:
                        np.save(f, out, allow_pickle=False)
                cpu = compare_output(slot, out, np.load(control, allow_pickle=False))
                standard = None
                if trial not in ("cpu", "folded-cold"):
                    standard = compare_output(slot, out, np.load(reference, allow_pickle=False))
                report["samples"].append({
                    "label": label, "image": before, "input": inputs[0], "call": events[0],
                    "output": hashlib.sha256(np.ascontiguousarray(out)).hexdigest(), "total_ms": ms,
                    "cpu": cpu, "original": standard, "memory_mb": memory_info(), **details,
                })
                print(case, trial, label, ms, events[0]["first_kernel_calls"], cpu, flush=True)
                apple_check._write_report(output, report)
    finally:
        manager.pool.unload_all()
    report.update(completed=True, after_unload_mb=memory_info())
    apple_check._write_report(output, report)


def _compare(rows, *, decoder=False, cold=False):
    order = COLD_FACE_ORDER if cold else FACE_ORDER if decoder else ORDER
    if cold and not decoder:
        raise ValueError("Cold-start measurement needs the face decoder")
    if [r["trial"] for r in rows] != list(order):
        raise ValueError("Unexpected run order")
    case = rows[0]["case"]
    _, slot, graph = CASES[case]
    side = 512 if slot == "face_parsing" else 518
    for r in rows:
        if (not r["completed"] or any(
            r[k] != rows[0][k] for k in ("case", "model", "weights", "revision", "platform", "chip", "ram_mb")
        ) or [s["label"] for s in r["samples"]] != list(FACE_INPUTS if decoder else INPUTS)):
            raise ValueError("Model, machine or samples changed")
        provider = CPU if r["trial"] == "cpu" else MLX
        expected = RESIZES[case] if r["trial"].startswith(("optional", "folded")) else 0
        if decoder:
            if case != "face" or r["scope"] != "decoder_experiment":
                raise ValueError("Wrong decoder or scope")
            metrics = ("projections", "removed_concat_channels", "branch_sums")
            expected_shape = (4, 3072, 3) if r["trial"].startswith("folded") else (0, 0, 0)
            if tuple(r["updates"].get(k, 0) for k in metrics) != expected_shape:
                raise ValueError("Unexpected decoder shape")
        if r["updates"].get("Resize", 0) != expected:
            raise ValueError("Unexpected resize path")
        for s, ref in zip(r["samples"], rows[0]["samples"], strict=True):
            c = s["call"]
            if (s["image"] != ref["image"] or s["input"] != ref["input"] or c["graph"] != graph
                    or c["provider"] != provider or c["shapes"] != [[1, 3, side, side]] or s["total_ms"] <= 0):
                raise ValueError("Input, graph or provider changed")
            if decoder:
                from apple_segformer_lab import MASKS

                required = {"cpu"} if r["trial"] in ("cpu", "folded-cold") else {"cpu", "original"}
                if (set(s["face"]) != required or any(set(v["masks"]) != set(MASKS) for v in s["face"].values())
                        or len(s["face_sha256"]) != 64):
                    raise ValueError("Missing face measurement")
            if provider == MLX:
                counts = c["first_kernel_calls"] or {}
                if decoder and expected and counts != {MLX: 1}:
                    raise ValueError("Incomplete face projection on MLX")
                if not counts.get(MLX) or counts.get(CPU, 0) != sum(r["cpu_ops"].values()):
                    raise ValueError("Missing or inconsistent dispatch proof")
            elif not s["cpu"]["passed"]:
                raise ValueError("Invalid CPU reference")
    results = {}
    if cold:
        # This trial precedes the first MLX reference. Compare all score maps,
        # classes and masks to both later folded runs by their exact digest.
        first = rows[1]
        rows = [rows[0], *rows[2:]]
        warm = next(r for r in rows if r["trial"] == "folded-1")
        if (first["updates"] != warm["updates"] or first["cpu_ops"] != warm["cpu_ops"]
                or any(a["face_sha256"] != b["face_sha256"] or a["output"] != b["output"]
                       for a, b in zip(first["samples"], warm["samples"], strict=True))):
            raise ValueError("Unstable cold decoder result")
        results["folded-cold"] = {
            "passed": all(s["cpu"]["passed"] and s["face"]["cpu"]["passed"] for s in first["samples"]),
            "calls": first["samples"][0]["call"]["first_kernel_calls"], "cpu_ops": first["cpu_ops"],
            "total_ms": round(sum(s["total_ms"] for s in first["samples"]), 3),
            "first_ms": first["samples"][0]["total_ms"],
            "peak_mb": max(s["memory_mb"][2] for s in first["samples"]),
        }
    for i in range(1, (len(rows)+1)//2):
        a, b = rows[i], rows[-i]
        if ([s["output"] for s in a["samples"]] != [s["output"] for s in b["samples"]]
                or a["cpu_ops"] != b["cpu_ops"] or a["updates"] != b["updates"]
                or (decoder and [s["face_sha256"] for s in a["samples"]] != [s["face_sha256"] for s in b["samples"]])):
            raise ValueError("Unstable output or partitioning")
        results[a["trial"].split("-")[0]] = {
            "passed": all(
                s["cpu"]["passed"] and s["original"]["passed"]
                and all(v["passed"] for v in s.get("face", {}).values()) for r in (a, b) for s in r["samples"]
            ),
            "calls": a["samples"][0]["call"]["first_kernel_calls"], "cpu_ops": a["cpu_ops"],
            "total_ms": [round(sum(s["total_ms"] for s in r["samples"]), 3) for r in (a, b)],
            "first_ms": [r["samples"][0]["total_ms"] for r in (a, b)],
            "peak_mb": [max(s["memory_mb"][2] for s in r["samples"]) for r in (a, b)],
        }
    if cold:
        results["folded-cold"]["passed"] &= results["folded"]["passed"]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--trial", choices=COLD_FACE_ORDER)
    parser.add_argument("--cold", action="store_true", help="Run folded SegFormer before all other MLX graphs")
    parser.add_argument("--decoder", action="store_true", help="Also compare the four face projections")
    args = parser.parse_args()
    if args.cold and not args.decoder:
        parser.error("Use --cold with --decoder")
    order = COLD_FACE_ORDER if args.cold else FACE_ORDER if args.decoder else ORDER
    if (args.decoder and args.case != "face") or (args.trial and args.trial not in order):
        parser.error("Use --decoder with --case face only")
    if not is_apple_silicon() or not device_info():
        parser.error("Apple Silicon and Metal required")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.trial:
        _run(args.case, args.trial, Path(os.environ["PC_RESIZE_CONTROL"]), decoder=args.decoder)
        return
    with tempfile.TemporaryDirectory(prefix="pc-scaling-") as folder:
        rows = []
        for trial in order:
            env = {**os.environ, "PC_RESIZE_CONTROL": folder, "PORTRAIT_CRAFT_APPLE_BACKEND": "auto"}
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--trial", trial], env=env, check=True)
            rows.append(json.loads((OUT / f"{args.case}-{trial}.json").read_text(encoding="utf8")))
        result = _compare(rows, decoder=args.decoder, cold=args.cold)
        apple_check._write_report(OUT / f"{args.case}-comparison.json", result)
        print(json.dumps(result, indent=2))
        if args.cold and not all(t["passed"] for t in result.values()):
            raise ValueError("Face decoder quality checks failed")


if __name__ == "__main__":
    main()
