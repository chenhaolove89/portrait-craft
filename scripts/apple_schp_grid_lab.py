"""Fixed-resolution SCHP resampling experiment. The editor and original weights remain unchanged."""

from __future__ import annotations

from collections import Counter

import numpy as np

# One input image, NCHW, align_corners=True. The mean path and decoder have
# different scales and channel counts despite using identical Resize nodes.
GRIDS = {
    "": (512, 1, 32), "_1": (512, 2, 32), "_2": (512, 3, 32), "_3": (512, 6, 32),
    "_4": (256, 32, 128), "_7": (256, 64, 128), "_8": (256, 32, 128), "_9": (18, 128, 512),
}


def coefficients(width: int, size: int):
    """Return each neighbor and its coefficient in the CPU's accumulation order.

    The last output coordinate points to the last input in each dimension.
    ORT 1.32 splits the coefficient across the repeated end points. Using
    1 and 0 there is mathematically equivalent but changes rounding at ties.
    """
    positions = np.arange(size, dtype=np.float32) * np.float32(width - 1) / np.float32(size - 1)
    lo = positions.astype(np.int32)
    hi = np.minimum(lo + 1, width - 1)
    below = np.where(lo == hi, np.float32(0.5), hi.astype(np.float32) - positions)
    above = np.where(lo == hi, np.float32(0.5), positions - lo.astype(np.float32))
    return lo, hi, below, above


def corners(width: int, size: int):
    lo, hi, below, above = coefficients(width, size)
    for y, b in ((lo, below), (hi, above)):
        for x, a in ((lo, below), (hi, above)):
            yield y[:, None] * width + x[None, :], b[:, None] * a[None, :]


def _pool_mapping(node, params):
    """Measure the 65,281 possible sums of one 16x16 quantized block with this CPU runtime."""
    import onnx
    import onnxruntime as ort
    from onnx import helper as h

    attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
    if (node.op_type != "QLinearAveragePool" or node.domain != "com.microsoft" or len(node.input) != 5
            or attrs.get("kernel_shape") != [16, 16] or attrs.get("strides") != [16, 16]
            or attrs.get("pads", [0] * 4) != [0] * 4 or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"
            or attrs.get("channels_last") or attrs.get("ceil_mode")):
        raise ValueError("Expected non-overlapping 16x16 average pooling")
    constants = []
    for index, key in enumerate(node.input[1:]):
        v = onnx.numpy_helper.to_array(params[key])
        if v.size != 1 or (index in (0, 2) and not (v.dtype == np.float32 and np.isfinite(v).all() and v.item() > 0)):
            raise ValueError("Expected scalar pooling parameters")
        constants.append(onnx.numpy_helper.from_array(v, f"p{index}"))
    dtype = onnx.numpy_helper.to_array(constants[1]).dtype
    if dtype not in (np.int8, np.uint8) or constants[-1].data_type != constants[1].data_type:
        raise ValueError("Expected matching 8-bit pooling tensors")
    names = ["x", *(c.name for c in constants)]
    input_info = h.make_tensor_value_info("x", constants[1].data_type, [None, 1, 16, 16])
    output_info = h.make_tensor_value_info("y", constants[1].data_type, [None, 1, 1, 1])
    op = h.make_node(node.op_type, names, ["y"], domain=node.domain, **attrs)
    model = h.make_model(
        h.make_graph([op], "block_sums", [input_info], [output_info], constants),
        opset_imports=[h.make_opsetid("", 21), h.make_opsetid(node.domain, 1)], ir_version=10,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
    # Keep the temporary calibration small. Every block for sum k contains
    # floor(k/256) and floor(k/256)+1, with exactly k%256 higher entries.
    first = np.iinfo(dtype).min
    count = 255 * 256 + 1
    table = np.empty(count, dtype=dtype)
    columns = np.arange(256, dtype=np.int32)
    for start in range(0, count, 2048):
        seq = np.arange(start, min(start + 2048, count), dtype=np.int32)[:, None]
        data = (first + seq // 256 + (columns < (seq % 256))).astype(dtype)
        y, = session.run(None, {"x": data.reshape(-1, 1, 16, 16)})
        table[start:start + len(seq)] = y.reshape(-1)
    if np.any(np.diff(table.astype(np.int16)) < 0):
        raise ValueError("Unexpected pooling order")
    return table, first


def replace_sampling(model, *, ordered: bool, pool: bool, final: str = "grid"):
    """Expand selected nodes only in the working graph created for this experiment."""
    import onnx
    from onnx import helper as h

    if not (ordered or pool) or [o.version for o in model.opset_import if not o.domain] != [21]:
        raise ValueError("Expected the static SCHP opset")
    graph = model.graph
    if final not in ("grid", "metal", "cpu") or (not ordered and final != "grid"):
        raise ValueError("Unexpected last sampling operation")
    if final != "grid":
        from apple_schp_head import SMALL, parameters

        head_input, _, _ = parameters(model)
        if final == "metal":
            graph.output[0].CopyFrom(h.make_tensor_value_info(head_input, onnx.TensorProto.FLOAT, SMALL))
    targets = {f"node_upsample_bilinear2d{k}": v for k, v in GRIDS.items()}
    params = {v.name: v for v in graph.initializer}
    used = set(params) | {v for n in graph.node for v in (*n.input, *n.output)}
    if any(name.startswith("pc_schp_grid_") for name in used):
        raise ValueError("Conflicting grid names")
    counts = Counter()
    expanded = []
    grids = {}

    def const(value):
        key = f"pc_schp_grid_const_{len(graph.initializer)}"
        graph.initializer.append(onnx.numpy_helper.from_array(np.asarray(value), key))
        return key

    def emit(op, *sources, out=None, **attrs):
        key = f"pc_schp_grid_{len(expanded)}"
        expanded.append(h.make_node(op, list(sources), [out or key], name=key, **attrs))
        return out or key

    for n in graph.node:
        if ordered and n.op_type == "Resize":
            attrs = {a.name: h.get_attribute_value(a) for a in n.attribute}
            if (n.domain or n.name not in targets or len(n.input) != 4 or any(n.input[1:3])
                    or not n.input[-1] or attrs.get("mode") != b"linear"
                    or attrs.get("coordinate_transformation_mode") != b"align_corners"
                    or attrs.get("antialias") or "axes" in attrs):
                raise ValueError("Expected align_corners interpolation")
            channels, width, size = targets.pop(n.name)
            if size == 512 and final != "grid":
                if final == "cpu":
                    n.attribute.append(h.make_attribute("axes", [0, 1, 2, 3]))
                    expanded.append(n)
                counts[final] += 1
                continue
            if (width, size) not in grids:
                grids[width, size] = [(const(idx), const(w)) for idx, w in corners(width, size)]
            flat = emit("Reshape", n.input[0], const(np.array([1, channels, width * width], np.int64)))
            current = None
            for k, (indices, weights) in enumerate(grids[width, size]):
                value = emit("Gather", flat, indices, axis=2)
                part = emit("Mul", value, weights)
                current = part if k == 0 else emit("Add", current, part, out=n.output[0] if k == 3 else None)
            counts["ordered"] += 1
        elif pool and n.op_type == "QLinearAveragePool":
            mapping, first = _pool_mapping(n, params)
            values = emit("Cast", n.input[0], to=onnx.TensorProto.FLOAT)
            avg = emit("AveragePool", values, kernel_shape=[16, 16], strides=[16, 16])
            # All sums and the division by 256 are exactly representable in FP32.
            unscaled = emit("Mul", avg, const(np.float32(256)))
            if first:
                unscaled = emit("Sub", unscaled, const(np.float32(first * 256)))
            idx = emit("Cast", unscaled, to=onnx.TensorProto.INT32)
            emit("Gather", const(mapping), idx, axis=0, out=n.output[0])
            counts["pool"] += 1
        else:
            expanded.append(n)
    if (ordered and targets) or (pool and counts["pool"] != 1):
        raise ValueError("Missing expected SCHP sampling nodes")
    # A size used only by a removed Resize no longer needs its shape subgraph.
    required = {x.name for x in graph.output}
    keep = []
    for n in reversed(expanded):
        if any(k in required for k in n.output):
            keep.append(n)
            required.update(n.input)
            required.update(n.output)
    del graph.node[:]
    graph.node.extend(reversed(keep))
    for table in (graph.initializer, graph.value_info):
        for j in reversed(range(len(table))):
            if table[j].name not in required or (
                final == "metal" and table[j].name == head_input and not isinstance(table[j], onnx.TensorProto)
            ):
                del table[j]
    return dict(counts)
