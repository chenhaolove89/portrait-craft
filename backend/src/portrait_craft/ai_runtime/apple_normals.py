"""Keep the two verified Metric3D graphs on MLX, including feature-map resizing."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

RESIZES = {"metric3d_v2_vits_fp16.onnx": 24, "metric3d_v2_vitl_fp16.onnx": 44}


def _upgrade(model, resizes: int) -> dict[str, int]:
    """Omit empty optional parameters. Retain the promoted weights and the editor's input dimensions."""
    import onnx

    graph = model.graph
    version, = model.opset_import
    if (resizes not in (24, 44) or version.domain or version.version != 11
            or any(n.domain for n in graph.node) or model.functions):
        raise ValueError("Unexpected model or opset")
    parents = {k: n for n in graph.node for k in n.output}
    initializers = {x.name: x for x in graph.initializer}
    ranks = {x.name: len(x.type.tensor_type.shape.dim) for x in (*graph.input, *graph.value_info)}
    count = Counter()
    indices = {}

    def empty(name):
        cast = parents.get(name)
        if cast is not None and cast.op_type == "Cast":
            name = cast.input[0]
        tensor = initializers.get(name)
        if name in parents and parents[name].op_type == "Constant":
            tensor = next((a.t for a in parents[name].attribute if a.name == "value"), None)
        if tensor is None or list(tensor.dims) != [0] or onnx.numpy_helper.to_array(tensor).size:
            raise ValueError("Resize argument is not an empty constant")

    def check_softmax(node, axis):
        # Opset 11 flattens trailing dimensions. All audited attention scores have
        # Softmax on the last axis, where the opset 13 meaning is the same.
        rank = ranks.get(node.input[0])
        if not rank or rank - 1 != axis:
            raise ValueError("Only last-axis Softmax is supported")

    for n in graph.node:
        attrs = {a.name: a for a in n.attribute}
        if n.op_type == "Resize":
            if (len(n.input) not in (3, 4) or not n.input[-1]
                    or not {"mode", "coordinate_transformation_mode"} <= attrs.keys()
                    or (attrs["mode"].s, attrs["coordinate_transformation_mode"].s) not in {
                        (b"linear", b"align_corners"), (b"cubic", b"half_pixel"), (b"nearest", b"asymmetric"),
                    }):
                raise ValueError("Unexpected Resize")
            for i in range(1, len(n.input) - 1):
                empty(n.input[i])
                n.input[i] = ""
            count[n.op_type] += 1
        elif n.op_type == "Softmax":
            if "axis" not in attrs:
                raise ValueError("Expected explicit axis for Softmax")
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
    if count["Resize"] != resizes or not count["Softmax"]:
        raise ValueError("Unknown graph structure")
    version.version = 13
    return dict(count)


def consolidate_resizes(source: Path, promoted: Path) -> None:
    """Only operate on an isolated FP32 graph with its existing sidecar weights."""
    import onnx

    from portrait_craft.ai_runtime.mlx_provider import _verify_weight

    if source.name not in RESIZES or promoted.resolve() == source.resolve() or promoted.is_symlink():
        raise ValueError("Expected a private Metric3D graph")
    _verify_weight(source)
    # Do not round-trip through version_converter. It drops the external
    # weights produced by apple_precision when importing the graph.
    model = onnx.load(promoted, load_external_data=False)
    count = _upgrade(model, RESIZES[source.name])
    small = RESIZES[source.name] == 24
    expected = {
        "Resize": RESIZES[source.name], "Softmax": 14 if small else 26,
        "Unsqueeze": 67 if small else 115, "Split": 5, "Squeeze": 1, "ReduceSum": 2,
    }
    if count != expected:
        raise ValueError("Unexpected Metric3D attention or resize count")
    target = promoted.with_name("normals.onnx")
    with target.open("xb") as stream:
        onnx.save_model(model, stream)
    onnx.checker.check_model(str(target))
    target.replace(promoted)
