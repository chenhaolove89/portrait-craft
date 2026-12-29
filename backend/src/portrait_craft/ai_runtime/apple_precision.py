"""Adapt the precision of reviewed ONNX graphs without changing public tensor types."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np


def _compact_sidd_convolutions(model) -> None:
    """Keep residuals, normalization and gates in fp32. SIDD variance squares can exceed 1e6."""
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    initial = {w.name: w for w in graph.initializer}
    changed = set()
    nodes = []
    for n in graph.node:
        # On dark crops, the attention output, down/up projections and
        # their residual inputs can reach 311,213, beyond half's 65,504.
        # Reduce only the measured convolutions inside normalized blocks.
        if n.op_type != "Conv" or not n.name.endswith((
            "/conv1/Conv", "/conv2/Conv", "/conv4/Conv", "/conv5/Conv", "/sca/sca.1/Conv",
        )):
            nodes.append(n)
            continue
        for key in n.input[1:]:
            if key not in changed:
                values = numpy_helper.to_array(initial[key]).astype(np.float16)
                if not np.isfinite(values).all():
                    raise ValueError("Unrepresentable convolution weight")
                initial[key].CopyFrom(numpy_helper.from_array(values, key))
                changed.add(key)
        target = n.output[0]
        name = target + "_input_f16"
        nodes.append(helper.make_node("Cast", [n.input[0]], [name], to=TensorProto.FLOAT16))
        n.input[0] = name
        n.output[0] = target + "_f16"
        nodes.extend([n, helper.make_node("Cast", [n.output[0]], [target], to=TensorProto.FLOAT)])
    if not changed:
        raise ValueError("Missing NAFNet convolutions")
    del graph.node[:]
    graph.node.extend(nodes)


def prepare_denoiser(source: Path, target: Path, precision: str) -> None:
    """Create a private working graph, retaining the editor's fp32 inputs and outputs."""
    import onnx

    if target.exists() or source.resolve() == target.resolve():
        raise ValueError("A new working file is required")
    if (source.name, precision) == ("scunet_psnr.onnx", "fp16"):
        from onnxruntime.transformers.float16 import convert_float_to_float16

        model = convert_float_to_float16(onnx.load(str(source)), keep_io_types=True)
    elif (source.name, precision) == ("nafnet_sidd_width64.onnx", "block"):
        model = onnx.load(str(source))
        _compact_sidd_convolutions(model)
    else:
        raise ValueError("Unsupported denoiser precision")
    onnx.save(model, str(target))


def preserve_cpu_rounding(source: Path, target: Path) -> None:
    """Materialize the ORT reference precision boundaries before partitioning.

    CodeFormer's nearest codebook entry can change if every intermediate is
    unconditionally promoted. Preserve the original FP16 rounding points and
    let MLX compute the CPU graph's float32 operations on Metal.
    """
    import onnxruntime as ort

    if source.resolve() == target.resolve() or target.exists():
        raise ValueError("A new working file is required")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.optimized_model_filepath = str(target)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    reference = ort.InferenceSession(str(source), sess_options=opts, providers=["CPUExecutionProvider"])
    del reference
    if not target.is_file() or not target.stat().st_size:
        raise RuntimeError("Missing optimized reference graph")


def optimize_matte(source: Path, target: Path) -> None:
    sizes = {"birefnet_portrait_fp16.onnx": 1024, "birefnet_hr_matting.onnx": 2048}
    _prepare_graph(source, target, matte_edge=sizes[source.name])


def promote_fp16(source: Path, target: Path, *, depth_edge: int | None = None) -> None:
    _prepare_graph(source, target, depth_edge=depth_edge)


def _prepare_graph(
    source: Path, target: Path, *, depth_edge: int | None = None, matte_edge: int | None = None,
) -> None:
    """Write a separate working graph. Caller owns its lifetime, never modify installed weights."""
    import onnx
    from onnx import AttributeProto, TensorProto, helper, numpy_helper

    if source.resolve() == target.resolve() or target.exists():
        raise ValueError("A new working file is required")
    model = onnx.load(source, load_external_data=False)
    graph = model.graph
    if graph.sparse_initializer or model.functions or model.training_info:
        raise ValueError("Expected an inference graph with embedded dense tensors")
    if depth_edge is not None:
        _specialize_depth(graph, depth_edge)
    if matte_edge is not None:
        from portrait_craft.ai_runtime.apple_matte import compact_matte

        compact_matte(graph, matte_edge)
    converted = 0

    def promote(tensor: TensorProto, stream: BinaryIO | None = None) -> None:
        nonlocal converted
        if tensor.external_data or tensor.data_location == TensorProto.EXTERNAL:
            raise ValueError("External weights are unsupported")
        if tensor.data_type == TensorProto.FLOAT16 or (
            matte_edge == 2048 and stream is not None and tensor.data_type == TensorProto.FLOAT
            and len(tensor.raw_data) >= 65536
        ):
            values = numpy_helper.to_array(tensor).astype(np.float32, copy=False)
            if stream is not None and values.nbytes >= 65536 and tensor.HasField("raw_data"):
                # Stream each converted weight into a private sidecar. Serializing a full
                # FP32 copy in protobuf can cost several GB of temporary unified memory.
                # Page alignment also permits memory mapping on 16 KiB Apple pages.
                offset = (stream.tell() + 16383) & ~16383
                stream.seek(offset)
                stream.write(memoryview(values).cast("B"))
                onnx.external_data_helper.set_external_data(
                    tensor, location=weights.name, offset=offset, length=values.nbytes,
                )
                tensor.ClearField("raw_data")
                tensor.data_type = TensorProto.FLOAT
            else:
                tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))
            converted += 1

    weights = target.with_suffix(".weights")
    with weights.open("xb") as stream:
        for tensor in graph.initializer:
            promote(tensor, stream)
    for node in graph.node:
        for attr in node.attribute:
            if attr.type in {AttributeProto.GRAPH, AttributeProto.GRAPHS}:
                raise ValueError("Only flat ONNX graphs are supported")
            if attr.type == AttributeProto.TENSOR:
                promote(attr.t)
            if attr.type == AttributeProto.TENSORS:
                for tensor in attr.tensors:
                    promote(tensor)
            if (attr.name == "dtype" or (attr.name == "to" and node.op_type == "Cast")) and attr.i == TensorProto.FLOAT16:
                attr.i = TensorProto.FLOAT
    if not converted and matte_edge != 2048:
        raise ValueError("No FP16 tensors found")
    for vi in graph.value_info:
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT

    # Preserve ONNX input/output dtypes. This keeps CPU and Metal on identical feeds
    # and avoids changing the dtype used by the editor's preprocessing code.
    inputs = {v.name for v in graph.input if v.type.tensor_type.elem_type == TensorProto.FLOAT16}
    outputs = {v.name for v in graph.output if v.type.tensor_type.elem_type == TensorProto.FLOAT16}
    rename = {name: f"pc_fp32_{name}" for name in inputs | outputs}
    if inputs & outputs or any(name in rename.values() for n in graph.node for name in n.output):
        raise ValueError("Unsupported graph boundary names")
    for node in graph.node:
        for names in (node.input, node.output):
            for i, name in enumerate(names):
                if name in rename:
                    names[i] = rename[name]
    for name in sorted(inputs):
        graph.node.insert(0, helper.make_node("Cast", [name], [rename[name]], to=TensorProto.FLOAT))
    for name in sorted(outputs):
        graph.node.append(helper.make_node("Cast", [rename[name]], [name], to=TensorProto.FLOAT16))
    onnx.save_model(model, target)


def _specialize_depth(graph, edge: int) -> None:
    """Select a catalog DA3 branch and express its fused QKV as MLX-compatible MHA."""
    from onnx import AttributeProto, helper, numpy_helper

    if edge not in (252, 364, 518, 728, 1036):
        raise ValueError("Unsupported DA3 input size")
    initializers = {v.name: v for v in graph.initializer}
    if len(graph.input) != 1 or len(graph.output) != 1 or graph.input[0].name != "input":
        raise ValueError("Unknown DA3 boundary")
    if int(numpy_helper.to_array(initializers[f"disp::c{edge}"])) != edge:
        raise ValueError("Unexpected DA3 dispatch constant")

    dispatcher = graph
    for _ in range(5):
        condition = dispatcher.node[-1]
        if condition.op_type != "If":
            raise ValueError("Missing DA3 size selector")
        branches = {a.name: a.g for a in condition.attribute if a.type == AttributeProto.GRAPH}
        if list(condition.input) == [f"disp::is{edge}"]:
            branch = branches["then_branch"]
            break
        dispatcher = branches["else_branch"]
    else:
        raise ValueError("No DA3 branch for this size")
    shape = [d.dim_value for d in branch.output[0].type.tensor_type.shape.dim]
    if branch.name != f"branch_{edge}" or shape != [1, 1, edge, edge]:
        raise ValueError("DA3 branch output mismatch")

    nodes = []
    attention_count = 0
    for node in branch.node:
        if node.domain != "com.microsoft" or node.op_type != "Attention":
            nodes.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if len(node.input) != 3 or len(node.output) != 1 or attrs != {"num_heads": 16}:
            raise ValueError("Unexpected DA3 attention parameters")
        tokens, weights, bias = node.input
        if list(initializers[weights].dims) != [1024, 3072] or list(initializers[bias].dims) != [3072]:
            raise ValueError("DA3 requires equal query, key and value dimensions")
        prefix = f"pc_da3_{attention_count}_"
        mm, qkv = prefix + "mm", prefix + "qkv"
        split = [prefix + key for key in ("q", "k", "v")]
        nodes.extend([
            helper.make_node("MatMul", [tokens, weights], [mm]),
            helper.make_node("Add", [mm, bias], [qkv]),
            helper.make_node("Split", [qkv], split, axis=-1, num_outputs=3),
            helper.make_node("MultiHeadAttention", split, list(node.output),
                             domain="com.microsoft", num_heads=attrs["num_heads"]),
        ])
        attention_count += 1
    if attention_count != 24:
        raise ValueError("Unexpected DA3 block count")
    nodes.append(helper.make_node("Identity", [branch.output[0].name], [graph.output[0].name]))
    used = {name for n in nodes for name in n.input}
    # Copy the selected branch's constants before releasing the nested subgraphs.
    graph.initializer.extend(branch.initializer)
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name not in used:
            del graph.initializer[i]
    for v in (graph.input[0], graph.output[0]):
        for dim in v.type.tensor_type.shape.dim[-2:]:
            dim.dim_value = edge
    del graph.node[:]
    graph.node.extend(nodes)
