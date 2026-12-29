"""Locate changed quantization boundaries in the isolated SCHP experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
from apple_parsing_lab import LAB, OUT, _samples
from apple_schp_lab import AFFINE_FUSIONS, centered_graph, schp_session
from portrait_craft.ai_runtime import apple_check, heavy_perception
from portrait_craft.ai_runtime.apple_benchmark import _execution_counts
from portrait_craft.ai_runtime.coreml import CPU, is_apple_silicon
from portrait_craft.ai_runtime.manifest import load_builtin_manifest
from portrait_craft.ai_runtime.mlx_provider import MLX, configure_mlx
from portrait_craft.core.metal_lut import device_info


def _boundaries(model):
    """Describe activations by their original position. Do not return learned parameters."""
    import onnx

    tensors = {t.name: t.data_type for t in model.graph.initializer}
    offsets = {
        "QuantizeLinear": 2, "QLinearConv": 7, "QLinearAdd": 7,
        "QLinearLeakyRelu": 4, "QLinearConcat": 1, "QLinearAveragePool": 4,
    }
    layers = []
    for pos, node in enumerate(model.graph.node):
        if node.op_type not in offsets:
            continue
        dtype = tensors[node.input[offsets[node.op_type]]]
        if dtype not in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8):
            raise ValueError("Expected an 8-bit activation")
        layers.append((pos, node.op_type, node.output[0], dtype))
    if not layers:
        raise ValueError("No quantized layers")
    return layers


def _tap(model, layers):
    import onnx

    names = {s for n in model.graph.node for s in n.output}
    for _, _, name, dtype in layers:
        if name not in names:
            raise ValueError("Missing original activation boundary")
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, dtype, None))


def _delta(x, y):
    if x.shape != y.shape or x.dtype != y.dtype or not x.size:
        raise ValueError("Inconsistent activations")
    delta = np.abs(x.astype(np.int16) - y.astype(np.int16))
    return {"count": int(np.count_nonzero(delta)), "size": int(delta.size), "max": int(delta.max())}


def _run(path: Path, folder: Path, x: np.ndarray, provider: str, layers, mode="reference"):
    import onnx
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.enable_profiling = True
    opts.profile_file_prefix = str(folder / "probe")
    if provider == MLX:
        configure_mlx(opts)
    else:
        if mode == "reference":
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.intra_op_num_threads = 2

    model = onnx.load(path)
    _tap(model, layers)
    data = model.SerializeToString()
    del model
    engine = schp_session(data, opts, [MLX, CPU] if provider == MLX else [CPU], ordered=mode != "reference")
    del data
    inp, = engine.get_inputs()
    values = engine.run(None, {inp.name: x})
    stats = _execution_counts(json.loads(Path(engine.end_profiling()).read_text()))
    if not stats.get(provider) or len(values) != len(layers) + 1 or not np.isfinite(values[0]).all():
        raise ValueError("No execution trace or invalid activations")
    return values, stats


def probe(folder: Path, cpu_only: bool, *, sampling: bool = False) -> dict:
    import onnx
    import onnxruntime as ort

    spec = load_builtin_manifest().get("schp-atr-18-int8")
    path = LAB / "models" / spec.id / spec.filename
    image = next(_samples())[1]
    canvas = heavy_perception._letterbox_rgb(image, (512, 512))[0]
    x = heavy_perception._imagenet_nchw_from_canvas(
        canvas, np.float32, mean=spec.preprocess["mean"], std=spec.preprocess["std"],
    )
    primary = folder / "base"
    primary.mkdir()
    graph, updates = centered_graph(path, primary, x.shape, table_adds=True, direct=True, pooling="serial")
    reference = primary / "extended.onnx"
    layers = _boundaries(onnx.load(reference))
    values, trace = _run(reference, primary, x, CPU, layers)
    report = {
        "scope": "diagnostic_only", "device_check_passed": False,
        "revision": os.environ.get("GITHUB_SHA"), "platform": platform.platform(), "ort": ort.__version__,
        "weights": spec.sha256, "input": hashlib.sha256(x).hexdigest(), "changes": updates,
        "baseline": trace, "layers": len(layers), "trials": [],
    }
    modes = ("serial", "grid", "gridpool") if sampling else ("serial", "decoder", "resizes")
    if cpu_only and sampling and not any(n.op_type == "QLinearAveragePool" for n in onnx.load(reference).graph.node):
        # Some Windows CPU optimizers retain a floating-point AveragePool.
        # Keep that native graph intact. The table has a separate operator test.
        modes = ("serial", "grid")
        report["skipped"] = {"gridpool": "no_quantized_average_pool_on_host"}
    for mode in modes:
        if mode != "serial":
            other = folder / mode
            other.mkdir()
            graph, changes = centered_graph(
                path, other, x.shape, table_adds=True, direct=True, pooling="serial",
                cpu_resize=mode if not sampling else None, sampling=mode if sampling else None,
            )
            if changes != updates or _boundaries(onnx.load(other / "extended.onnx")) != layers:
                raise ValueError("Reference graph changed")
        for provider in ([CPU] if cpu_only else [CPU, MLX]):
            actual, counts = _run(Path(graph), folder, x, provider, layers, mode)
            delta = np.abs(actual[0] - values[0])
            changes = []
            for (index, kind, name, _), a, b in zip(layers, actual[1:], values[1:], strict=True):
                metric = _delta(a, b)
                if metric["count"]:
                    changes.append({"index": index, "kind": kind, "tensor": name, **metric})
            report["trials"].append({
                "table": True, "provider": provider, "calls": counts, "mode": mode,
                "disabled": list(AFFINE_FUSIONS) if mode != "reference" else [],
                "max": float(delta.max()), "mean": float(delta.mean()), "changed": changes,
            })
            print(provider, mode, len(changes), changes[:3], flush=True)
            del actual
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--sampling", action="store_true")
    args = parser.parse_args()
    if not args.cpu_only and (not is_apple_silicon() or not device_info()):
        raise RuntimeError("Native Apple Silicon required")
    with tempfile.TemporaryDirectory(prefix="pc-schp-probe-") as temp:
        result = probe(Path(temp), args.cpu_only, sampling=args.sampling)
    OUT.mkdir(exist_ok=True, parents=True)
    apple_check._write_report(OUT / ("cpu-resize.json" if args.cpu_only else "taps.json"), result)
