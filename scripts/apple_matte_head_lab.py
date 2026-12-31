"""Test two smaller RGB projections for the compact BiRefNet head in private graphs only."""

from __future__ import annotations

from collections import Counter

import numpy as np


def _filter(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, y: int, x: int):
    """Compose two padded correlations for one of nine output regions.

    Outside the intermediate image, padding supplies zero even when the first
    convolution has a bias. Discard those taps before summation. At a corner
    only four taps of the second layer can contribute.
    """
    positions = {-1: (1, 2), 0: (0, 1, 2), 1: (0, 1)}
    crop = {-1: slice(2, 5), 0: slice(None), 1: slice(0, 3)}
    kernel = np.zeros((1, 3, 5, 5), np.float64)
    offset = d.astype(np.float64)
    for j in positions[y]:
        for i in positions[x]:
            w = c[:, :, j, i].astype(np.float64)
            kernel[:, :, j:j + 3, i:i + 3] += np.einsum("op,pchw->ochw", w, a)
            offset += w @ b
    return kernel[:, :, crop[y], crop[x]].astype(np.float32), offset.astype(np.float32)


def shrink_rgb(graph, edge: int, mode: str, *, rows: int = 256) -> dict:
    """Restrict the experiment to the 3 → 64 → 1 linear branch after compact_matte."""
    from onnx import helper as h
    from onnx import numpy_helper as nh

    if mode not in ("strips", "composed") or rows < 3 or edge < 6:
        raise ValueError("Unknown RGB head configuration")
    variables = {name: node for node in graph.node for name in node.output}
    weights = {t.name: t for t in graph.initializer}
    use = Counter(name for node in graph.node for name in node.input)
    prefix = "pc_head_trial_"
    if any(n.startswith(prefix) for n in (*variables, *weights)):
        raise ValueError("Head name collision")
    second = variables["pc_mask_rgb"]
    first = variables[second.input[0]]
    if not first.name.endswith("/decoder/ipt_blk1/conv1/Conv") or use[first.output[0]] != 1:
        raise ValueError("Unexpected first RGB layer")
    for n in (first, second):
        attrs = {a.name: h.get_attribute_value(a) for a in n.attribute}
        if (
            n.op_type != "Conv" or n.domain or len(n.input) != 3 or len(n.output) != 1
            or attrs.get("pads") != [1, 1, 1, 1] or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"
            or attrs.get("group", 1) != 1 or attrs.get("kernel_shape", [3, 3]) != [3, 3]
            or any(attrs.get(k, [1, 1]) != [1, 1] for k in ("strides", "dilations"))
        ):
            raise ValueError("Unexpected compact RGB convolution")

    def read(name, shape):
        value = nh.to_array(weights[name])
        if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Unexpected RGB weight")
        return value

    a = read(first.input[1], (64, 3, 3, 3))
    b = read(first.input[2], (64,))
    c = read(second.input[1], (1, 64, 3, 3))
    d = read(second.input[2], (1,))
    source = first.input[0]
    nodes = []

    def emit(op, *inputs, output=None, **attrs):
        name = prefix + str(len(nodes))
        target = output or name
        nodes.append(h.make_node(op, list(inputs), [target], name=name, **attrs))
        return target

    def const(value):
        name = prefix + "v" + str(len(graph.initializer))
        data = np.asarray(value, np.int64) if isinstance(value, list) else np.ascontiguousarray(value)
        graph.initializer.append(nh.from_array(data, name))
        return name

    def crop(image, y0, y1, x0=0, x1=None):
        return emit("Slice", image, const([y0, x0]), const([y1, edge if x1 is None else x1]), const([2, 3]))

    parts = []
    if mode == "strips":
        # Two original 3x3 kernels need two extra source rows on either side.
        for top in range(0, edge, rows):
            bottom = min(edge, top + rows)
            start = max(0, top - 2)
            src = crop(source, start, min(edge, bottom + 2))
            for conv in (first, second):
                src = emit("Conv", src, *conv.input[1:], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
            parts.append(crop(src, top - start, bottom - start))
    else:
        intervals = {-1: (0, 3), 0: (0, edge), 1: (edge - 3, edge)}
        for y, (top, bottom) in intervals.items():
            columns = []
            for x, (left, right) in intervals.items():
                src = crop(source, top, bottom, left, right) if y or x else source
                filt, bias = _filter(a, b, c, d, y, x)
                pad = [int(y == 0), int(x == 0)] * 2
                columns.append(emit("Conv", src, const(filt), const(bias),
                                    kernel_shape=list(filt.shape[2:]), pads=pad))
            parts.append(emit("Concat", *columns, axis=3))
    emit("Concat", *parts, axis=2, output=second.output[0])

    updated = []
    for n in graph.node:
        if n.output[0] == second.output[0]:
            updated.extend(nodes)
        elif n.output[0] != first.output[0]:
            updated.append(n)
    del graph.node[:]
    graph.node.extend(updated)
    used = {k for node in updated for k in node.input}
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name not in used:
            del graph.initializer[i]
    for i in reversed(range(len(graph.value_info))):
        if graph.value_info[i].name == first.output[0]:
            del graph.value_info[i]
    return {"mode": mode, "edge": edge, "conv_count": sum(n.op_type == "Conv" for n in nodes)}
