"""Memory-bounded projection rewrites for the two fixed-size catalog BiRefNet graphs."""

from __future__ import annotations

from typing import Any

import numpy as np


def compact_matte(graph: Any, edge: int) -> None:
    """Replace the large concatenations by equivalent sums of channel projections."""
    from onnx import helper, numpy_helper

    if edge not in (1024, 2048) or len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("Unknown matting graph")
    if [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim] != [1, 3, edge, edge]:
        raise ValueError("Unexpected matting input size")
    parents = {output: node for node in graph.node for output in node.output}
    initializers = {t.name: t for t in graph.initializer}
    nodes = []
    partials = 0
    heads = 0

    def weight(name: str, array: np.ndarray) -> str:
        if name in parents or name in initializers:
            raise ValueError("Matting constant name collision")
        graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(array), name))
        return name

    def read(name: str, shape: tuple[int, ...]) -> np.ndarray:
        value = numpy_helper.to_array(initializers[name])
        if value.shape != shape or value.dtype not in (np.float16, np.float32):
            raise ValueError("Unexpected BiRefNet parameter")
        return value.astype(np.float32, copy=False)

    def project_head(node: Any) -> None:
        # The final 1 x 1 projection is linear. Project the 192-channel feature map
        # before bilinear enlargement and fold the other 48 coefficients into the
        # preceding 3 x 3 RGB convolution. Never allocate [1, 240, 2048, 2048].
        cat = parents[node.input[0]]
        if cat.op_type != "Concat" or len(cat.input) != 2 or cat.attribute[0].i != 1:
            raise ValueError("Unknown BiRefNet head")
        resize = parents[cat.input[0]]
        if resize.op_type == "Cast":
            resize = parents[resize.input[0]]
        attrs = {a.name: helper.get_attribute_value(a) for a in resize.attribute}
        if resize.op_type != "Resize" or attrs.get("mode") != b"linear" or attrs.get(
            "coordinate_transformation_mode"
        ) != b"align_corners":
            raise ValueError("Unexpected BiRefNet resize")
        rgb = parents[cat.input[1]]
        if rgb.op_type != "Conv" or len(rgb.input) != 3:
            raise ValueError("Unexpected BiRefNet RGB branch")
        w = read(node.input[1], (1, 240, 1, 1)).reshape(-1)
        b = read(node.input[2], (1,))
        rgb_w = read(rgb.input[1], (48, 64, 3, 3))
        rgb_b = read(rgb.input[2], (48,))
        low_w = weight("pc_mask_low_w", w[:192].reshape(1, 192, 1, 1))
        high_w = weight("pc_mask_rgb_w", np.einsum("o,oijk->ijk", w[192:], rgb_w)[None])
        high_b = weight("pc_mask_rgb_b", b + w[192:] @ rgb_b)
        sizes = weight("pc_mask_sizes", np.array([1, 1, edge, edge], np.int64))
        nodes.extend([
            helper.make_node("Conv", [resize.input[0], low_w], ["pc_mask_low"], kernel_shape=[1, 1]),
            helper.make_node(
                "Resize", ["pc_mask_low", "", "", sizes], ["pc_mask_large"],
                mode="linear", coordinate_transformation_mode="align_corners",
            ),
            helper.make_node(
                "Conv", [rgb.input[0], high_w, high_b], ["pc_mask_rgb"],
                kernel_shape=[3, 3], pads=[1, 1, 1, 1],
            ),
            helper.make_node("Add", ["pc_mask_large", "pc_mask_rgb"], list(node.output)),
        ])

    def project_samples(node: Any, index: int) -> None:
        # HR uses [1,C,K,H,W] -> [1,C*K,H,W] in the deformable convolutions.
        # Group the K samples, transpose the weights to [K,C] order, and accumulate
        # the projections. The largest unsplit feature tensor was 3136 MiB.
        reshape = parents[node.input[0]]
        cat = parents[reshape.input[0]]
        count = len(cat.input)
        if reshape.op_type != "Reshape" or cat.op_type != "Concat" or cat.attribute[0].i != 2 or count not in (9, 49):
            raise ValueError("Unexpected BiRefNet sampling layout")
        samples = []
        for name in cat.input:
            expand = parents[name]
            if expand.op_type != "Unsqueeze" or len(expand.input) != 2:
                raise ValueError("Missing sample axis")
            axes = parents[expand.input[1]]
            if axes.op_type != "Constant" or numpy_helper.to_array(axes.attribute[0].t).tolist() != [2]:
                raise ValueError("Unexpected sample axis")
            samples.append(expand.input[0])
        kernel = read(node.input[1], (256, 64 * count, 1, 1)).reshape(256, 64, count)
        group = 7 if count == 49 else 3
        accumulator = ""
        for start in range(0, count, group):
            prefix = f"pc_sample_{index}_{start}"
            block = kernel[:, :, start:start + group].transpose(0, 2, 1).reshape(256, 64 * group, 1, 1)
            weights = weight(prefix + "_w", block)
            nodes.append(helper.make_node("Concat", samples[start:start + group], [prefix + "_in"], axis=1))
            nodes.append(helper.make_node("Conv", [prefix + "_in", weights], [prefix], kernel_shape=[1, 1]))
            if accumulator:
                result = node.output[0] if start + group == count else prefix + "_sum"
                nodes.append(helper.make_node("Add", [accumulator, prefix], [result]))
                accumulator = result
            else:
                accumulator = prefix

    for node in graph.node:
        if node.op_type == "Conv" and node.name.endswith("/decoder/conv_out1/conv_out1.0/Conv"):
            project_head(node)
            heads += 1
        elif (
            edge == 2048 and node.op_type == "Conv" and node.name.endswith("/atrous_conv/Conv")
            and len(node.input) == 2 and list(initializers[node.input[1]].dims) in ([256, 3136, 1, 1], [256, 576, 1, 1])
            and any(tag in node.name for tag in ("/decoder_block1/", "/decoder_block2/"))
        ):
            project_samples(node, partials)
            partials += 1
        else:
            nodes.append(node)
    if heads != 1 or partials != (4 if edge == 2048 else 0):
        raise ValueError("BiRefNet structure differs from the tested model")

    # Drop unused branches, shape calculations, weights and type annotations.
    needed = {output.name for output in graph.output}
    keep = []
    for node in reversed(nodes):
        if any(output in needed for output in node.output):
            keep.append(node)
            needed.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(keep))
    for entries in (graph.initializer, graph.value_info):
        for i in reversed(range(len(entries))):
            if entries[i].name not in needed:
                del entries[i]
