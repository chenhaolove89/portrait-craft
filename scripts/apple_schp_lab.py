"""Temporary SCHP graph for the Apple comparison. Never replaces an installed weight."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np


def _expand(model) -> dict[str, int]:
    """Reproduce the scale and rounding order of the CPU graph using standard ONNX.

    MLX's QLinearConv only accepts small kernels. Compute centered input and weight
    products before scaling the sum. Accumulation here is FP32, so compare every
    logit and all seven masks against CPU instead of assuming integer equivalence.
    """
    import onnx
    from onnx import helper as h
    from onnx import numpy_helper

    graph = model.graph
    arrays = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    nodes = []
    updates: Counter[str] = Counter()
    limits = {}

    def emit(op, *inputs, output=None, **attrs):
        name = f"pc_schp_{len(nodes)}"
        value = output or name
        nodes.append(h.make_node(op, list(inputs), [value], name=name, **attrs))
        return value

    def const(value):
        name = f"pc_schp_const_{len(graph.initializer)}"
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, np.float32), name))
        return name

    def scale(name):
        value = arrays[name]
        if value.dtype != np.float32 or value.ndim > 1 or not np.all(np.isfinite(value) & (value > 0)):
            raise ValueError("Invalid SCHP quantization scale")
        return value

    def zero(name):
        value = arrays[name]
        if value.dtype not in (np.uint8, np.int8) or value.size != 1:
            raise ValueError("Expected per-tensor 8-bit activation")
        return value

    def center(tensor, offset):
        x = emit("Cast", tensor, to=onnx.TensorProto.FLOAT)
        z = zero(offset)
        return emit("Sub", x, const(z)) if z.item() else x

    def requant(value, offset, output=None):
        z = zero(offset)
        if z.dtype not in limits:
            info = np.iinfo(z.dtype)
            limits[z.dtype] = (const(info.min), const(info.max))
        x = emit("Round", value)
        if z.item():
            x = emit("Add", x, const(z))
        clipped = emit("Clip", x, *limits[z.dtype])
        return emit("Cast", clipped, output=output, to=h.np_dtype_to_tensor_dtype(z.dtype))

    for node in graph.node:
        kind = node.op_type
        if kind not in ("QLinearConv", "QLinearAdd", "QLinearConcat", "QLinearLeakyRelu"):
            nodes.append(node)
            continue
        output, = node.output
        attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
        if kind == "QLinearConv":
            x, xs, xz, w, ws, wz, ys, yz, b = node.input
            if (arrays[w].dtype != np.int8 or arrays[w].ndim != 4 or np.any(arrays[wz])
                    or arrays[b].dtype != np.int32 or arrays[b].shape != (arrays[w].shape[0],)
                    or attrs.get("channels_last", 0)):
                raise ValueError("Unexpected SCHP filter layout or zero point")
            weights = emit("Cast", w, to=onnx.TensorProto.FLOAT)
            acc = emit("Conv", center(x, xz), weights, **attrs)
            acc = emit("Add", acc, const(arrays[b].reshape(1, -1, 1, 1)))
            ratio = (scale(xs) * scale(ws) / scale(ys)).reshape(1, -1, 1, 1)
            requant(emit("Mul", acc, const(ratio)), yz, output)
        elif kind == "QLinearAdd":
            x, xs, xz, y, ys, yz, zs, zz = node.input
            a = emit("Mul", center(x, xz), const(scale(xs) / scale(zs)))
            bval = emit("Mul", center(y, yz), const(scale(ys) / scale(zs)))
            requant(emit("Add", a, bval), zz, output)
        elif kind == "QLinearLeakyRelu":
            x, xs, xz, ys, yz = node.input
            scaled = emit("Mul", center(x, xz), const(scale(xs) / scale(ys)))
            requant(emit("LeakyRelu", scaled, **attrs), yz, output)
        else:
            ys, yz, *branches = node.input
            values = []
            for x, xs, xz in zip(*[iter(branches)] * 3, strict=True):
                scaled = emit("Mul", center(x, xz), const(scale(xs) / scale(ys)))
                values.append(requant(scaled, yz))
            emit("Concat", *values, output=output, **attrs)
        updates[kind] += 1
    keep = {value for node in nodes for value in node.input}
    used = [item for item in graph.initializer if item.name in keep]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.initializer[:]
    graph.initializer.extend(used)
    return dict(updates)


def centered_graph(path: Path, folder: Path, dims: tuple[int, ...]) -> tuple[str, dict[str, int]]:
    """Use ORT's portable extended CPU fusions as the reference rounding boundaries."""
    import onnx
    import onnxruntime as ort
    from portrait_craft.ai_runtime.mlx_provider import _verify_weight

    if path.name != "schp_atr_18_int8.onnx" or dims != (1, 3, 512, 512):
        raise ValueError("Expected the original SCHP INT8 model and a single 512px input")
    _verify_weight(path)
    original = folder / "extended.onnx"
    target = folder / "centered.onnx"
    if original.exists() or target.exists() or not folder.is_dir():
        raise FileExistsError("Use an isolated trial directory")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    opts.optimized_model_filepath = str(original)
    opts.log_severity_level = 3
    ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    model = onnx.load(original)
    changes = _expand(model)
    if not changes.get("QLinearConv") or not changes.get("QLinearAdd"):
        raise ValueError("The CPU reference did not use the expected quantized operations")
    onnx.checker.check_model(model)
    onnx.save(model, target)
    return str(target), changes
