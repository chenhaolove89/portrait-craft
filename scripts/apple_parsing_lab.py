"""Measure the editor outputs of the two CPU-routed models without changing production routing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from apple_vision_smoke import LAB
from portrait_craft.ai_runtime import apple_check, heavy_perception
from portrait_craft.ai_runtime.apple_benchmark import _errors, _execution_counts
from portrait_craft.ai_runtime.apple_metrics import compare_output
from portrait_craft.ai_runtime.coreml import CPU, is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager, RuntimeConfig
from portrait_craft.ai_runtime.mlx_provider import MLX, configure_mlx
from portrait_craft.ai_runtime.pool import default_onnx_session_factory
from portrait_craft.core.metal_lut import device_info, memory_info

SAMPLES = ("portrait", "fit", "dark", "pair", "original")
ORDER = ("cpu-1", "fixed-1", "eager-1", "eager-2", "fixed-2", "cpu-2")
GRID_ORDER = ("cpu-1", "fixed-1", "gather-1", "broadcast-1", "broadcast-2", "gather-2", "fixed-2", "cpu-2")
YUNET_ORDER = (
    "cpu-1", "gather-1", "packed-1", "diagonal-1", "composed-1",
    "composed-2", "diagonal-2", "packed-2", "gather-2", "cpu-2",
)
SCHP_ORDER = (
    "cpu-1", "cpu-centered-1", "centered-1", "eager-centered-1",
    "eager-centered-2", "centered-2", "cpu-centered-2", "cpu-2",
)
TABLE_ORDER = (
    "cpu-1", "cpu-table-centered-1", "centered-1", "table-centered-1",
    "table-centered-2", "centered-2", "cpu-table-centered-2", "cpu-2",
)
AFFINE_ORDER = (
    "cpu-1", "table-centered-1", "ordered-table-centered-1", "eager-ordered-table-centered-1",
    "eager-ordered-table-centered-2", "ordered-table-centered-2", "table-centered-2", "cpu-2",
)
DIRECT_ORDER = (
    "cpu-1", "ordered-table-centered-1", "direct-ordered-table-centered-1", "eager-direct-ordered-table-centered-1",
    "eager-direct-ordered-table-centered-2", "direct-ordered-table-centered-2", "ordered-table-centered-2", "cpu-2",
)
POOL_ORDER = (
    "cpu-1", "direct-ordered-table-centered-1", "serial-direct-ordered-table-centered-1",
    "thresholds-direct-ordered-table-centered-1", "thresholds-direct-ordered-table-centered-2",
    "serial-direct-ordered-table-centered-2", "direct-ordered-table-centered-2", "cpu-2",
)
RESIZE_ORDER = (
    "cpu-1", "serial-direct-ordered-table-centered-1", "decoder-direct-ordered-table-centered-1",
    "resizes-direct-ordered-table-centered-1", "resizes-direct-ordered-table-centered-2",
    "decoder-direct-ordered-table-centered-2", "serial-direct-ordered-table-centered-2", "cpu-2",
)
SAMPLING_ORDER = (
    "cpu-1", "resizes-direct-ordered-table-centered-1", "grid-direct-ordered-table-centered-1",
    "gridpool-direct-ordered-table-centered-1", "gridpool-direct-ordered-table-centered-2",
    "grid-direct-ordered-table-centered-2", "resizes-direct-ordered-table-centered-2", "cpu-2",
)
HEAD_ORDER = (
    "cpu-1", "metallast-direct-ordered-table-centered-1", "cpulast-direct-ordered-table-centered-1",
    "gridpool-direct-ordered-table-centered-1", "gridpool-direct-ordered-table-centered-2",
    "cpulast-direct-ordered-table-centered-2", "metallast-direct-ordered-table-centered-2", "cpu-2",
)
SAMPLING_MODES = ("grid", "gridpool", "cpulast", "metallast")
PLANES = ("person", "hair", "clothing", "face_neck_skin", "body_skin", "footwear", "hands_skin")
OUT = LAB / "reports/face-and-body"


def _samples():
    yield "portrait", apple_check.sample_image(0, 768)
    yield "fit", cv2.resize(apple_check.photo_sample(), (960, 1440), interpolation=cv2.INTER_AREA)
    yield "dark", cv2.convertScaleAbs(apple_check.sample_image(1, 768, noise_sigma=7)[:, ::-1], alpha=0.52)
    half = apple_check.sample_image(2, 512)
    yield "pair", np.concatenate([half, half[:, ::-1]], axis=1)
    yield "original", apple_check.sample_image(0, 960)


def _editor_error(slot: str, result: np.ndarray, baseline: np.ndarray) -> dict:
    if slot == "face_detector":
        if result.shape != baseline.shape:
            return {"passed": False, "count": len(result), "expected": len(baseline)}
        delta = np.abs(result - baseline)
        box = compare_output(slot, result[:, :4], baseline[:, :4])
        score, landmarks = float(delta[:, 4].max()), float(delta[:, 5:].max())
        return {
            "passed": box["passed"] and score <= 1e-4 and landmarks <= 0.01,
            "boxes": box, "count": len(result), "score_max": score, "landmark_max_px": landmarks,
        }
    masks = {k: compare_output(slot, a, b) for k, a, b in zip(PLANES, result, baseline, strict=True)}
    grouped = compare_output(slot, result[:4], baseline[:4])
    return {"passed": grouped["passed"] and all(m["passed"] for m in masks.values()),
            "editor_masks": grouped, "planes": masks}


def _double_nearest(model, mode: str) -> None:
    """Replace only YuNet's two verified nearest 2x feature maps in a temporary graph."""
    import onnx
    from onnx import helper as h
    from onnx import numpy_helper as arrays

    if mode not in ("gather", "broadcast"):
        raise ValueError("Unknown nearest variant")
    graph = model.graph
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {
        x.name: [d.dim_value for d in x.type.tensor_type.shape.dim] for x in inferred.graph.value_info
    }
    init = {x.name: x for x in graph.initializer}
    removed = set()
    nodes = []
    count = 0
    for node in graph.node:
        if node.op_type != "Resize":
            nodes.append(node)
            continue
        attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
        if (node.domain or len(node.input) != 3 or len(node.output) != 1
                or attrs.get("mode") != b"nearest" or attrs.get("nearest_mode") != b"floor"
                or attrs.get("coordinate_transformation_mode") != b"asymmetric"
                or arrays.to_array(init[node.input[1]]).size
                or not np.array_equal(arrays.to_array(init[node.input[2]]), [1, 1, 2, 2])):
            raise ValueError("Expected the verified YuNet nearest 2x operator")
        removed.update(node.input[1:])
        before, after = node.input[0], node.output[0]
        n, c, y, x = shapes[before]
        if n != 1 or min(c, y, x) < 1 or shapes[after] != [1, c, 2 * y, 2 * x]:
            raise ValueError("Expected a static 2x grid")
        tag = f"pc_grid_{count}_"
        count += 1
        if mode == "gather":
            for axis, edge in ((2, y), (3, x)):
                key = tag + str(axis)
                graph.initializer.append(arrays.from_array(np.arange(2 * edge, dtype=np.int64) // 2, key))
                nodes.append(h.make_node("Gather", [before, key], [tag] if axis == 2 else [after], axis=axis))
                before = tag
        else:
            for key, shape in (("out", [n, c, 2 * y, 2 * x]), ("expand", [n, c, y, 2, x, 2])):
                graph.initializer.append(arrays.from_array(np.array(shape, np.int64), tag + key))
            nodes += [
                h.make_node("Unsqueeze", [before], [tag + "view"], axes=[3, 5]),
                h.make_node("Expand", [tag + "view", tag + "expand"], [tag + "values"]),
                h.make_node("Reshape", [tag + "values", tag + "out"], [after]),
            ]
    if count != 2:
        raise ValueError("Expected two feature maps")
    del graph.node[:]
    graph.node.extend(nodes)
    used = {k for n in nodes for k in n.input}
    for k in removed - used:
        graph.initializer.remove(init[k])
    onnx.checker.check_model(model)


def _grid_graph(path: Path, dims: tuple[int, ...], mode: str) -> bytes:
    import onnx
    from portrait_craft.ai_runtime.mlx_provider import _verify_weight

    _verify_weight(path)
    if (path.name != "face_detection_yunet_2026may.onnx" or dims[:2] != (1, 3) or len(dims) != 4
            or any(x < 32 or x % 32 for x in dims[2:])):
        raise ValueError("Expected original YuNet model and aligned editor input")
    model = onnx.load(path)
    value, = model.graph.input
    for axis, dim in zip(value.type.tensor_type.shape.dim, dims, strict=True):
        axis.dim_value = dim
    if mode in ("packed", "diagonal", "composed"):
        from apple_yunet_lab import pack_heads

        _double_nearest(model, "gather")
        pack_heads(model, mode)
    else:
        _double_nearest(model, mode)
    return model.SerializeToString()


class _Probe:
    """Run the real editor preprocessing and decoding, recording numeric arrays only in temporary storage."""

    def __init__(self, path: Path, trial: str, folder: Path, inputs):
        self.path = path
        self.trial = trial
        self.folder = folder
        self.inputs = inputs
        self.sessions = {}
        self.calls = []
        self.outputs = []
        self.updates = {}
        self.head = None

    def get_inputs(self):
        return self.inputs

    def get_providers(self):
        return [CPU] if self.trial.startswith("cpu-") else [MLX, CPU]

    def run(self, names, feeds):
        import onnxruntime as ort

        value, = feeds.values()
        dims = value.shape
        provider = self.get_providers()[0]
        key = () if provider == CPU else dims
        first = key not in self.sessions
        start = time.perf_counter()
        if first:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.enable_profiling = True
            opts.profile_file_prefix = str(self.folder / f"trace-{len(self.sessions)}")
            if provider == MLX:
                configure_mlx(opts)
                if self.trial.startswith("eager"):
                    opts.add_session_config_entry("ep.mlx.enable_compile", "0")
                for axis, size in zip(self.inputs[0].shape, dims, strict=True):
                    if isinstance(axis, str) and axis:
                        opts.add_free_dimension_override_by_name(axis, size)
            mode = self.trial.split("-")[0]
            if "centered" in self.trial:
                from apple_schp_lab import centered_graph, schp_session

                graph, self.updates = centered_graph(
                    self.path, self.folder, dims, table_adds="table" in self.trial, direct="direct" in self.trial,
                    pooling="serial" if mode in ("serial", "decoder", "resizes", *SAMPLING_MODES) else (
                        "thresholds" if mode == "thresholds" else None
                    ),
                    cpu_resize=mode if mode in ("decoder", "resizes") else None,
                    sampling=mode if mode in SAMPLING_MODES else None,
                )
                if provider == CPU:
                    # Compare the expanded graph as written, without letting ORT fuse it again.
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                if mode == "metallast":
                    from apple_schp_head import MetalHead

                    self.head = MetalHead(self.folder / "extended.onnx")
                engine = schp_session(graph, opts, self.get_providers(), ordered="ordered" in self.trial)
            else:
                variants = {"gather", "broadcast", "packed", "diagonal", "composed"}
                graph = _grid_graph(self.path, dims, mode) if mode in variants else str(self.path)
                engine = ort.InferenceSession(graph, sess_options=opts, providers=self.get_providers())
                engine.disable_fallback()
            if engine.get_providers()[0] != provider:
                raise ValueError("Provider silently changed")
            self.sessions[key] = engine
        engine = self.sessions[key]
        if provider == MLX and tuple(engine.get_inputs()[0].shape) != dims:
            raise ValueError("Failed to bind editor input")
        loaded = time.perf_counter()

        def inference():
            result = engine.run(names, feeds)
            return self.head(result) if self.head is not None else result

        initial_dispatches = self.head.completed if self.head is not None else 0
        raw = inference()
        finished = time.perf_counter()
        kernels, cpu_ops = None, None
        if first:
            trace = Path(engine.end_profiling())
            events = json.loads(trace.read_text())
            kernels = _execution_counts(events)
            cpu_ops = dict(Counter(
                e["args"].get("op_name", "?") for e in events
                if e.get("cat") == "Node" and e.get("args", {}).get("provider") == CPU
            ))
            resize_count = {"decoder": 2, "resizes": 8}.get(self.trial.partition("-")[0])
            if resize_count is not None and cpu_ops.get("Resize") != resize_count:
                raise ValueError("The expected CPU Resize operations were not observed")
            if mode in SAMPLING_MODES and (
                cpu_ops.get("Resize", 0) != int(mode == "cpulast")
                or cpu_ops.get("QLinearAveragePool", 0) != int(mode == "grid")
            ):
                raise ValueError("Sampling nodes did not use the expected form")
            if sum(cpu_ops.values()) != kernels.get(CPU, 0):
                raise ValueError("Inconsistent CPU dispatch evidence")
            if not kernels.get(provider):
                raise ValueError("Missing measured dispatch")
        warm = []
        for _ in range(3):
            started = time.perf_counter()
            repeated = inference()
            warm.append(round((time.perf_counter() - started) * 1000, 4))
            if any(not np.array_equal(a, b) for a, b in zip(raw, repeated, strict=True)):
                raise ValueError("Inconsistent output for identical inputs")
        if self.head is not None and self.head.completed - initial_dispatches != 4:
            raise ValueError("Missing completed Metal commands")
        self.calls.append({
            "metal_head_commands": self.head.completed - initial_dispatches if self.head is not None else 0,
            "provider": provider, "kernels": kernels, "cpu_ops": cpu_ops, "shape": list(dims),
            "input": hashlib.sha256(np.ascontiguousarray(value)).hexdigest(),
            "load_ms": round((loaded - start) * 1000, 3) if first else 0,
            "run_ms": round((finished - loaded) * 1000, 3), "warm_ms": warm,
        })
        self.outputs.extend(raw)
        return raw


def _run_editor(manager, slot, providers, image):
    if slot == "face_detector":
        faces = heavy_perception.detect_faces(manager, providers, image)
        if not faces or any(face.keypoints_5 is None for face in faces):
            raise ValueError("Missing portrait or facial keypoints")
        return np.asarray([[*f.bounds, f.score, *f.keypoints_5.flat] for f in faces], np.float32)
    masks = heavy_perception.predict_human_parsing(manager, providers, image)
    if masks is None or masks.person.max() < 0.5:
        raise ValueError("No subject")
    return apple_check._mask_stack(image.shape[:2], *(getattr(masks, k) for k in PLANES))


def _trial(slot: str, trial: str, temp: Path) -> dict:
    class Manager(ModelManager):
        _write_receipts = False

        def _load_config(self):
            return RuntimeConfig(tier_override="pro", execution_mode="serial")

    folder = temp / trial
    folder.mkdir()
    manager = Manager(models_dir=LAB / "models", cache_dir=folder, strict_commercial_edition=False)
    target = manager.recommended_models_for_tier("pro")[slot]
    if not manager.verify_model(target)["verified"]:
        raise ValueError("Missing verified model")
    spec = manager.catalog.get(target)
    path = manager.resolve_model_path(spec)
    # Read the actual model metadata before binding each distinct editor input.
    inputs = default_onnx_session_factory(path, [CPU]).get_inputs()
    probe = _Probe(path, trial, folder, inputs)

    def open_probe(actual, requested):
        if actual != path or requested[0] != probe.get_providers()[0]:
            raise ValueError("Unexpected fallback or model")
        return probe

    manager.pool._session_factory = open_probe
    rows = []
    try:
        for label, image in _samples():
            before = hashlib.sha256(image).hexdigest()
            probe.calls.clear()
            probe.outputs.clear()
            result = _run_editor(manager, slot, tuple(probe.get_providers()), image)
            if not probe.calls or hashlib.sha256(image).hexdigest() != before or not np.isfinite(result).all():
                raise ValueError("Cache hit, changed fixture or invalid output")
            if slot == "face_detector" and label == "pair" and len(result) < 2:
                raise ValueError("Expected two faces")
            ref = temp / f"{label}.npz"
            if trial == ORDER[0]:
                with ref.open("xb") as fh:
                    np.savez(fh, result, *probe.outputs)
            with np.load(ref, allow_pickle=False) as saved:
                editor = _editor_error(slot, result, saved["arr_0"])
                raw = _errors(probe.outputs, [saved[key] for key in saved.files[1:]])
            rows.append({
                "label": label, "input": before, "output": hashlib.sha256(result).hexdigest(),
                "raw": raw, "editor": editor, "calls": list(probe.calls),
                "warm_ms": round(sum(statistics.median(c["warm_ms"]) for c in probe.calls), 4),
            })
        state = manager.pool.status()
        if state.oom_events or state.last_fallback_reason:
            raise ValueError("Unexpected memory or execution failure")
    finally:
        manager.pool.unload_all()
        probe.sessions.clear()
    return {"trial": trial, "slot": slot, "model": target, "weights": spec.sha256,
            "samples": rows, "updates": probe.updates,
            "metal_head": probe.head.evidence if probe.head is not None else None}


def _compare(trials, order=ORDER):
    if [r["trial"] for r in trials] != list(order):
        raise ValueError("Missing face or body trials")
    base = trials[0]
    if tuple(s["label"] for s in base["samples"]) != SAMPLES:
        raise ValueError("Missing or reordered fixture")
    counts = {}
    changes = None
    for t in trials:
        if any(t[k] != base[k] for k in ("model", "slot", "weights")):
            raise ValueError("Model changed")
        if "centered" in t["trial"]:
            if changes is None:
                changes = t.get("updates")
            if (t["slot"] != "human_parsing" or not changes or changes != t.get("updates")
                    or not all(changes.get(key, 0) > 0 for key in ("QLinearConv", "QLinearAdd"))):
                raise ValueError("Missing or inconsistent SCHP graph conversion")
        elif t.get("updates"):
            raise ValueError("Unexpected SCHP changes in control")
        expected = CPU if t["trial"].startswith("cpu-") else MLX
        variant = t["trial"].partition("-")[0]
        if variant == "metallast":
            head = t.get("metal_head")
            if not head or head["elements"] != 18 * 512 * 512 or not 0 <= head["mode"] < 16:
                raise ValueError("Missing Metal calibration")
        elif t.get("metal_head") is not None:
            raise ValueError("Unexpected Metal head")
        seen = set()
        for sample, ref in zip(t["samples"], base["samples"], strict=True):
            if sample["input"] != ref["input"] or sample["label"] != ref["label"]:
                raise ValueError("Sample changed")
            for c, prev in zip(sample["calls"], ref["calls"], strict=True):
                if (c["shape"], c["input"]) != (prev["shape"], prev["input"]) or c["provider"] != expected:
                    raise ValueError("Model input or provider changed")
                key = () if expected == CPU else tuple(c["shape"])
                if key not in seen and not (c["kernels"] or {}).get(expected):
                    raise ValueError("Dispatch proof missing")
                if c.get("metal_head_commands", 0) != (4 if variant == "metallast" else 0):
                    raise ValueError("Inconsistent Metal head execution")
                if variant == "cpulast" and key not in seen and c["cpu_ops"].get("Resize") != 1:
                    raise ValueError("Expected exactly one CPU resize after the MLX backbone")
                seen.add(key)
        if not seen:
            raise ValueError("Missing samples")
        counts[t["trial"]] = {
            "raw_pass": all(i["raw"]["within_review_tolerance"] for i in t["samples"]),
            "head_exact": t["metal_head"]["exact"] if t.get("metal_head") is not None else None,
            "editor_pass": all(i["editor"]["passed"] for i in t["samples"]),
            "warm_ms": round(sum(i["warm_ms"] for i in t["samples"]), 4),
            "opens": len(seen),
        }
    if not all(counts[key][k] for key in ("cpu-1", "cpu-2") for k in ("raw_pass", "editor_pass")):
        raise ValueError("Unstable CPU reference")
    for pair in zip(*(t["samples"] for t in trials), strict=True):
        if any(pair[i]["output"] != pair[-1-i]["output"] for i in range(len(order) // 2)):
            raise ValueError("Different editor output on repeat")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--yunet-grid", action="store_true")
    modes.add_argument("--yunet-heads", action="store_true")
    modes.add_argument("--schp-centered", action="store_true")
    modes.add_argument("--schp-tables", action="store_true")
    modes.add_argument("--schp-affine", action="store_true")
    modes.add_argument("--schp-direct", action="store_true")
    modes.add_argument("--schp-pool", action="store_true")
    modes.add_argument("--schp-resize", action="store_true")
    modes.add_argument("--schp-sampling", action="store_true")
    modes.add_argument("--schp-head", action="store_true")
    args = parser.parse_args()
    slots, order, scope = ("face_detector", "human_parsing"), ORDER, "forced_cpu_slot_comparison"
    if args.yunet_grid:
        slots, order, scope = ("face_detector",), GRID_ORDER, "yunet_grid_experiment"
    if args.yunet_heads:
        slots, order, scope = ("face_detector",), YUNET_ORDER, "yunet_heads_experiment"
    if args.schp_centered:
        slots, order, scope = ("human_parsing",), SCHP_ORDER, "schp_centered_experiment"
    if args.schp_tables:
        slots, order, scope = ("human_parsing",), TABLE_ORDER, "schp_table_experiment"
    if args.schp_affine:
        slots, order, scope = ("human_parsing",), AFFINE_ORDER, "schp_affine_experiment"
    if args.schp_direct:
        slots, order, scope = ("human_parsing",), DIRECT_ORDER, "schp_direct_experiment"
    if args.schp_pool:
        slots, order, scope = ("human_parsing",), POOL_ORDER, "schp_pool_experiment"
    if args.schp_resize:
        slots, order, scope = ("human_parsing",), RESIZE_ORDER, "schp_resize_experiment"
    if args.schp_sampling:
        slots, order, scope = ("human_parsing",), SAMPLING_ORDER, "schp_sampling_experiment"
    if args.schp_head:
        slots, order, scope = ("human_parsing",), HEAD_ORDER, "schp_metal_head_experiment"
    if not is_apple_silicon() or not device_info():
        raise RuntimeError("Use native Apple Silicon with Metal")
    OUT.mkdir(parents=True, exist_ok=True)
    hw = ModelManager(models_dir=LAB / "models").snapshot
    for slot in slots:
        report = {
            "scope": scope,
            "device_check_passed": False,
            "revision": os.environ.get("GITHUB_SHA"), "platform": platform.platform(),
            "ram_mb": hw.ram_total_mb, "chip": hw.gpu.name, "trials": [], "completed": False,
        }
        output = OUT / f"{slot}.json"
        with tempfile.TemporaryDirectory(prefix="pc-face-") as temp:
            for trial in order:
                row = _trial(slot, trial, Path(temp))
                report["trials"].append(row)
                report["memory_mb"] = memory_info()
                apple_check._write_report(output, report)
                print(slot, trial, [s["warm_ms"] for s in row["samples"]], flush=True)
        report["summary"] = _compare(report["trials"], order)
        report["completed"] = True
        apple_check._write_report(output, report)
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
