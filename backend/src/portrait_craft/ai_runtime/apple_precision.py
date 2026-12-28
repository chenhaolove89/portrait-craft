"""Promote reviewed FP16 ONNX graphs to FP32 without changing their public tensor types."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def promote_fp16(source: Path, target: Path) -> None:
    """Write a separate working graph. Caller owns its lifetime, never modify installed weights."""
    import onnx
    from onnx import AttributeProto, TensorProto, helper, numpy_helper

    if source.resolve() == target.resolve() or target.exists():
        raise ValueError("A new working file is required")
    model = onnx.load(source, load_external_data=False)
    graph = model.graph
    if graph.sparse_initializer or model.functions or model.training_info:
        raise ValueError("Expected an inference graph with embedded dense tensors")
    converted = 0

    def promote(tensor: TensorProto) -> None:
        nonlocal converted
        if tensor.external_data or tensor.data_location == TensorProto.EXTERNAL:
            raise ValueError("External weights are unsupported")
        if tensor.data_type == TensorProto.FLOAT16:
            values = numpy_helper.to_array(tensor).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))
            converted += 1

    for tensor in graph.initializer:
        promote(tensor)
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
    if not converted:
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
