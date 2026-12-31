"""Temporary SCHP graph for the Apple comparison. Never replaces an installed weight."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

# Folding a per-channel scale into a convolution rescales the integer
# weights before accumulation. Near half-integers this changes Round.
AFFINE_FUSIONS = ("ConvAddFusion", "ConvMulFusion")


def schp_session(graph, opts, providers, *, ordered: bool = False):
    import onnxruntime as ort

    engine = ort.InferenceSession(
        graph, sess_options=opts, providers=providers,
        disabled_optimizers=list(AFFINE_FUSIONS) if ordered else [],
    )
    engine.disable_fallback()
    if engine.get_providers()[0] != providers[0]:
        raise ValueError("Unexpected SCHP provider")
    return engine


def _add_table(node, arrays) -> np.ndarray:
    """Ask this CPU's ORT for all pairs of 8-bit inputs, without using an image."""
    import onnx
    import onnxruntime as ort
    from onnx import helper as h

    if node.op_type != "QLinearAdd" or len(node.input) != 8 or node.domain != "com.microsoft":
        raise ValueError("Expected QLinearAdd")
    inputs, feeds, constants = [], {}, []
    names = []
    for i, source in enumerate(node.input):
        name = f"arg_{i}"
        names.append(name)
        if i in (0, 3):
            typ = arrays[node.input[i + 2]].dtype
            if typ not in (np.int8, np.uint8):
                raise ValueError("Expected 8-bit inputs")
            vals = np.arange(256, dtype=np.int32) + np.iinfo(typ).min
            grid = vals[:, None] if i == 0 else vals[None, :]
            feeds[name] = np.broadcast_to(grid, (256, 256)).astype(typ)
            inputs.append(h.make_tensor_value_info(name, h.np_dtype_to_tensor_dtype(typ), [256, 256]))
        else:
            if arrays[source].size != 1:
                raise ValueError("Expected per-tensor add")
            constants.append(onnx.numpy_helper.from_array(arrays[source], name))
    expected = arrays[node.input[-1]].dtype
    output = h.make_tensor_value_info("y", h.np_dtype_to_tensor_dtype(expected), [256, 256])
    single = h.make_node(node.op_type, names, ["y"], domain=node.domain)
    model = h.make_model(
        h.make_graph([single], "add", inputs, [output], constants),
        opset_imports=[h.make_opsetid("", 21), h.make_opsetid(node.domain, 1)], ir_version=10,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
    table, = session.run(None, feeds)
    if table.dtype != expected or table.shape != (256, 256):
        raise ValueError("Unexpected add mapping")
    return table.reshape(-1)


def _direct_filter(weight: np.ndarray, attrs: dict) -> np.ndarray:
    """Keep the 128 original integer dot products and 16 unused outputs.

    MLX 0.32.4 picks Winograd for sufficiently large stride-one 3x3 filters
    with both channel counts divisible by 32. Use a multiple of 16 other than
    32 here so these layers use a direct convolution. Leave other MLX graphs
    and the process-wide MLX_CONV_WINOGRAD setting untouched.
    """
    if (
        weight.shape != (128, 128, 3, 3) or weight.dtype != np.int8
        or attrs.get("strides") != [1, 1] or attrs.get("dilations") != [1, 1]
        or attrs.get("pads") != [1, 1, 1, 1] or attrs.get("group", 1) != 1
    ):
        raise ValueError("Unexpected layer2 SCHP kernel")
    return np.pad(weight, [(0, 16), (0, 0), (0, 0), (0, 0)])


def _expand(model, *, table_adds: bool = False, direct: bool = False) -> dict[str, int]:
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
    targets = {f"model.layer2.{i}.conv2.weight_quantized" for i in (1, 2, 3)} if direct else set()

    def emit(op, *inputs, output=None, **attrs):
        name = f"pc_schp_{len(nodes)}"
        value = output or name
        nodes.append(h.make_node(op, list(inputs), [value], name=name, **attrs))
        return value

    def const(value, dtype=np.float32):
        name = f"pc_schp_const_{len(graph.initializer)}"
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype), name))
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
            if w in targets:
                targets.remove(w)
                filters = _direct_filter(arrays[w], attrs)
                weights = emit("Cast", const(filters, np.int8), to=onnx.TensorProto.FLOAT)
                expanded = emit("Conv", center(x, xz), weights, **attrs)
                acc = emit("Slice", expanded, const([0], np.int64), const([128], np.int64), const([1], np.int64))
            else:
                weights = emit("Cast", w, to=onnx.TensorProto.FLOAT)
                acc = emit("Conv", center(x, xz), weights, **attrs)
            acc = emit("Add", acc, const(arrays[b].reshape(1, -1, 1, 1)))
            ratio = (scale(xs) * scale(ws) / scale(ys)).reshape(1, -1, 1, 1)
            requant(emit("Mul", acc, const(ratio)), yz, output)
        elif kind == "QLinearAdd" and table_adds:
            # Gather row 256*x + y, accounting for signed activations. This
            # also handles broadcast additions in the attention branch.
            x, xs, xz, y, ys, yz, zs, zz = node.input
            for param in (xs, ys, zs):
                scale(param)
            table = _add_table(node, arrays)
            a = emit("Cast", x, to=onnx.TensorProto.INT32)
            bval = emit("Cast", y, to=onnx.TensorProto.INT32)
            index = emit("Add", emit("Mul", a, const(256, np.int32)), bval)
            bias = -(np.iinfo(zero(xz).dtype).min * 256 + np.iinfo(zero(yz).dtype).min)
            if bias:
                index = emit("Add", index, const(bias, np.int32))
            emit("Gather", const(table, zero(zz).dtype), index, output=output, axis=0)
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
    if targets:
        raise ValueError("Expected three layer2 SCHP kernels")
    keep = {value for node in nodes for value in node.input}
    used = [item for item in graph.initializer if item.name in keep]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.initializer[:]
    graph.initializer.extend(used)
    return dict(updates)


def _mean_thresholds(scale: np.ndarray, zero: np.ndarray) -> np.ndarray:
    """Find the CPU transition values for the 36-element pool before rounding.

    Sum a single nonzero element with 35 zeroes using the same reduction axes.
    Probe only the float32 neighbourhood of each possible 8-bit transition.
    """
    import onnx
    import onnxruntime as ort
    from onnx import helper as h

    if (
        scale.dtype != np.float32 or scale.size != 1 or not (np.isfinite(scale.item()) and scale.item() > 0)
        or zero.size != 1 or zero.dtype not in (np.int8, np.uint8)
    ):
        raise ValueError("Invalid mean quantization")
    low = np.iinfo(zero.dtype).min
    code = np.arange(low, low + 255)
    midpoint = ((code - zero.item() + 0.5) * scale.item() * 36).astype(np.float32)
    below = above = midpoint
    samples = [midpoint]
    for _ in range(5):
        below = np.nextafter(below, np.float32(-np.inf))
        above = np.nextafter(above, np.float32(np.inf))
        samples = [below, *samples, above]
    candidates = np.stack(samples, axis=1)
    # Use complete vectors to model the real contiguous 2048-channel reduction.
    scores = np.zeros((1, 6, 2, 6, 1, 2048), dtype=np.float32)
    scores[0, 0, :, 0] = np.resize(candidates, (2, 1, 2048))
    graph = h.make_graph(
        [h.make_node("ReduceMean", ["src", "axes"], ["mean"], keepdims=0),
         h.make_node("QuantizeLinear", ["mean", "scale", "zero"], ["out"])],
        "rounding", [h.make_tensor_value_info("src", 1, scores.shape)],
        [h.make_tensor_value_info("out", h.np_dtype_to_tensor_dtype(zero.dtype), [1, 2, 1, 2048])],
        [onnx.numpy_helper.from_array(v, k) for k, v in
         (("axes", np.array([1, 3], np.int64)), ("scale", scale), ("zero", zero))],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    settings.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    engine = ort.InferenceSession(model.SerializeToString(), sess_options=settings, providers=["CPUExecutionProvider"])
    result = engine.run(None, {"src": scores})[0].ravel()[:candidates.size].reshape(candidates.shape)
    rises = result.astype(np.int32) - code[:, None]
    if not (np.all(rises[:, 0] == 0) and np.all(rises[:, -1] == 1) and np.all(np.diff(rises, axis=1) >= 0)):
        raise ValueError("Unexpected quantization boundaries")
    return candidates[np.arange(255), rises.argmax(axis=1)]


def _mean_graph(graph, *, thresholds: bool) -> None:
    """Match the CPU accumulation order of the 6 by 6 adaptive pooling stage."""
    import onnx
    from onnx import helper as h
    from onnx import numpy_helper as nh

    parents = {o: n for n in graph.node for o in n.output}
    init = {v.name: v for v in graph.initializer}
    mean, = [n for n in graph.node if n.op_type == "ReduceMean" and n.name == "node_mean_1"]
    gather = parents[mean.input[0]]
    quant, = [n for n in graph.node if mean.output[0] in n.input]
    if (
        gather.op_type != "GatherND" or tuple(init[gather.input[1]].dims) != (6, 6, 6, 6, 2)
        or not np.array_equal(nh.to_array(init[mean.input[1]]), [1, 3])
        or not any(a.name == "keepdims" and a.i == 0 for a in mean.attribute)
        or quant.op_type != "QuantizeLinear" or quant.input[0] != mean.output[0]
    ):
        raise ValueError("Unexpected mean branch")

    nodes = []

    def emit(op, *inputs, output=None, **attrs):
        name = f"pc_reduce_{len(nodes)}"
        value = output or name
        nodes.append(h.make_node(op, list(inputs), [value], name=name, **attrs))
        return value

    def const(value, dtype=np.float32):
        name = f"pc_reduce_init_{len(graph.initializer)}"
        graph.initializer.append(nh.from_array(np.asarray(value, dtype=dtype), name))
        return name

    transposed = emit("Transpose", mean.input[0], perm=[1, 3, 0, 2, 4, 5])
    blocks = emit("Reshape", transposed, const([36, 6, 6, 1, 2048], np.int64))
    parts = [f"pc_reduce_part_{i}" for i in range(36)]
    nodes.append(h.make_node("Split", [blocks], parts, axis=0, num_outputs=36))
    total = parts[0]
    for term in parts[1:]:
        total = emit("Add", total, term)
    summed = emit("Squeeze", total, const([0], np.int64))
    if thresholds:
        scale = nh.to_array(init[quant.input[1]])
        zero = nh.to_array(init[quant.input[2]])
        transitions = _mean_thresholds(scale, zero)
        low = np.iinfo(zero.dtype).min - int(zero.item())
        base = emit("Floor", emit("Mul", summed, const(1.0 / (36 * scale.item()))))
        clipped = emit("Clip", base, const(low), const(low + 254))
        index = emit("Cast", emit("Sub", clipped, const(low)), to=onnx.TensorProto.INT32)
        boundary = emit("Gather", const(transitions), index, axis=0)
        higher = emit("Cast", emit("GreaterOrEqual", summed, boundary), to=onnx.TensorProto.FLOAT)
        rounded = emit("Add", emit("Add", clipped, higher), const(zero))
        emit("Cast", rounded, output=quant.output[0], to=h.np_dtype_to_tensor_dtype(zero.dtype))
    else:
        emit("Div", summed, const(36), output=mean.output[0])

    updated = []
    for node in graph.node:
        if node.output[0] == mean.output[0]:
            updated.extend(nodes)
        elif not thresholds or node.output[0] != quant.output[0]:
            updated.append(node)
    del graph.node[:]
    graph.node.extend(updated)


def _resize_axes(model, mode: str) -> None:
    """Send two decoder or all eight bilinear resizes to the CPU.

    In opset 21 all axes in the original order are the default. Spelling that
    out leaves the numerical contract unchanged. MLX EP currently declines
    this form, so also check the actual provider counts in the untapped graph.
    """
    import onnx

    expected = {"node_upsample_bilinear2d" + suf for suf in ("", "_1", "_2", "_3", "_4", "_7", "_8", "_9")}
    decoder = {"node_upsample_bilinear2d_4", "node_upsample_bilinear2d_9"}
    nodes = [node for node in model.graph.node if node.op_type == "Resize"]
    if (
        mode not in ("decoder", "resizes") or [o.version for o in model.opset_import if not o.domain] != [21]
        or len(nodes) != len(expected) or {n.name for n in nodes} != expected
    ):
        raise ValueError("Unexpected SCHP Resize layout")
    for node in nodes:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if (
            node.domain or "axes" in attrs or attrs.get("mode") != b"linear"
            or attrs.get("coordinate_transformation_mode") != b"align_corners"
            or len(node.input) != 4 or any(node.input[1:3]) or not node.input[3]
        ):
            raise ValueError("Expected a full-rank bilinear Resize")
    for node in nodes:
        if mode == "resizes" or node.name in decoder:
            node.attribute.append(onnx.helper.make_attribute("axes", [0, 1, 2, 3]))


def centered_graph(
    path: Path, folder: Path, dims: tuple[int, ...], *, table_adds: bool = False, direct: bool = False,
    pooling: str | None = None, cpu_resize: str | None = None, sampling: str | None = None,
) -> tuple[str, dict[str, int]]:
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
    if pooling is not None:
        if pooling not in ("serial", "thresholds") or not direct or not table_adds:
            raise ValueError("Unexpected pooling mode")
        _mean_graph(model.graph, thresholds=pooling == "thresholds")
    if cpu_resize is not None:
        if pooling not in ("serial", "thresholds"):
            raise ValueError("Missing mean control for Resize")
        _resize_axes(model, cpu_resize)
    if sampling is not None:
        if sampling not in {"grid", "gridpool", "cpulast", "metallast"} or pooling != "serial" or cpu_resize is not None:
            raise ValueError("Use the ordered pool and native axes for fixed resampling")
        from apple_schp_grid_lab import replace_sampling

        final = {"cpulast": "cpu", "metallast": "metal"}.get(sampling, "grid")
        replace_sampling(model, ordered=True, pool=sampling != "grid", final=final)
    changes = _expand(model, table_adds=table_adds, direct=direct)
    if not changes.get("QLinearConv") or not changes.get("QLinearAdd"):
        raise ValueError("The CPU reference did not use the expected quantized operations")
    onnx.checker.check_model(model)
    onnx.save(model, target)
    return str(target), changes
