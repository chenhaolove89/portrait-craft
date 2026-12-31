"""YuNet diagnostic rewrites for the Mac lab. No change to the installed face detector."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


def _compose(point, bias, depth, offset):
    """Combine pointwise and depthwise filters, including truncated bias at the frame edges."""
    if (
        point.ndim != 4 or point.shape[2:] != (1, 1) or depth.shape != (len(point), 1, 3, 3)
        or bias.shape != offset.shape or bias.shape != (len(point),)
        or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (point, bias, depth, offset))
    ):
        raise ValueError("Unexpected pointwise and depthwise filters")
    # The depthwise layer pads the pointwise result with zeros. The first
    # layer's bias therefore acts on 4, 6 or 9 pixels, not always on nine.
    weight = point * depth
    values = []
    regions = (slice(1, 3), slice(0, 3), slice(0, 2))
    for rows in regions:
        for columns in regions:
            scale = np.sum(depth[:, 0, rows, columns], axis=(1, 2), dtype=np.float64)
            values.append((scale * bias + offset).astype(np.float32))
    return weight, np.stack(values, axis=1)


def _zones(height: int, width: int) -> np.ndarray:
    if min(height, width) < 3:
        raise ValueError("Expected a feature map with an interior")
    y, x = np.ones(height, np.int32), np.ones(width, np.int32)
    x[0] = y[0] = 0
    x[-1] = y[-1] = 2
    return 3 * y[:, None] + x[None, :]


def pack_heads(model, mode: str):
    """Pack four sibling heads per scale before splitting the original outputs."""
    import onnx
    from onnx import helper as h
    from onnx import numpy_helper as nh

    if mode not in ("packed", "diagonal", "composed") or [(o.domain, o.version) for o in model.opset_import] != [("", 11)]:
        raise ValueError("Unexpected YuNet experiment")
    graph = model.graph
    sizes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in onnx.shape_inference.infer_shapes(model).graph.value_info
    }
    uses = Counter(v for n in graph.node for v in n.input)
    nodes = list(graph.node)
    convs = [n for n in nodes if n.op_type == "Conv"]
    if len(convs) != 53 or len(graph.output) != 12 or any(n.domain for n in nodes):
        raise ValueError("Expected the original YuNet heads")
    weights = {a.name: nh.to_array(a) for a in graph.initializer}
    pairs = defaultdict(list)
    skipped = set()
    for first, second in zip(convs[1::2], convs[2::2], strict=True):
        point, bias, depth, offset = (weights[x] for x in (*first.input[1:], *second.input[1:]))
        if (
            second.input[0] != first.output[0] or uses[first.output[0]] != 1
            or point.shape[2:] != (1, 1) or depth.shape != (len(point), 1, 3, 3)
            or bias.shape != (len(point),) or offset.shape != bias.shape
        ):
            raise ValueError("Unexpected YuNet convolution pair")
        for node, kernel, group, pad in ((first, 1, 1, 0), (second, 3, len(point), 1)):
            attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
            if attrs != {"kernel_shape": [kernel] * 2, "pads": [pad] * 4, "dilations": [1, 1],
                         "strides": [1, 1], "group": group}:
                raise ValueError("Unexpected YuNet stride, padding or channel count")
        pairs[first.input[0]].append((point, bias, depth, offset, second.output[0]))
        skipped.add(first.output[0])
        skipped.add(second.output[0])
    if Counter(map(len, pairs.values())) != {1: 14, 4: 3}:
        raise ValueError("Expected three four-branch feature maps")

    packed = []
    zones = {}

    def const(name, arr):
        graph.initializer.append(nh.from_array(arr, name))
        return name

    # All inputs of a packed head are the same feature map, already available
    # at the first branch. Later users still see the original four outputs.
    for node in nodes:
        if node.output[0] not in skipped:
            packed.append(node)
            continue
        source = node.input[0]
        if source not in pairs:
            continue
        group = pairs.pop(source)
        sizes_out = [len(p) for p, *_ in group]
        if len(group) > 1 and sizes_out != [1, 4, 1, 10]:
            raise ValueError("Unexpected detector head order")
        p, b, d, o = [np.concatenate(x) for x in list(zip(*group, strict=True))[:4]]
        output = [v[-1] for v in group]
        prefix = f"pc_yunet_{len(packed)}_"
        dst = output[0] if len(group) == 1 else prefix + "joined"
        if mode == "composed":
            filt, nine = _compose(p, b, d, o)
            height, width = sizes[source][-2:]
            dims = (height, width)
            if dims not in zones:
                zones[dims] = const(prefix + "region", _zones(*dims))
            packed.extend((
                h.make_node("Conv", [source, const(prefix + "filter", filt)], [prefix + "linear"],
                            kernel_shape=[3, 3], pads=[1] * 4),
                h.make_node("Gather", [const(prefix + "table", nine), zones[dims]], [prefix + "map"], axis=1),
                h.make_node("Add", [prefix + "linear", prefix + "map"], [dst]),
            ))
        else:
            channels = len(p)
            if mode == "diagonal":
                d = d * np.eye(channels, dtype=np.float32)[:, :, None, None]
                channels = 1
            packed.extend((
                h.make_node("Conv", [source, const(prefix + "point", p), const(prefix + "bias", b)],
                            [prefix + "features"], kernel_shape=[1, 1]),
                h.make_node("Conv", [prefix + "features", const(prefix + "depth", d), const(prefix + "offset", o)],
                            [dst], kernel_shape=[3, 3], pads=[1] * 4, group=channels),
            ))
        if len(group) > 1:
            packed.append(h.make_node("Split", [dst], output, axis=1, split=sizes_out))
    if pairs:
        raise ValueError("Unvisited detector inputs")
    keep = {v for n in packed for v in n.input}
    used = [t for t in graph.initializer if t.name in keep]
    del graph.node[:]
    graph.node.extend(packed)
    del graph.initializer[:]
    graph.initializer.extend(used)
    onnx.checker.check_model(model, full_check=True)
