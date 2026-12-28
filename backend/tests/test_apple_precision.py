"""Small graphs exercising Apple precision changes without downloading user models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from portrait_craft.ai_runtime import apple_precision
from portrait_craft.ai_runtime.apple_matte import compact_matte

onnx = pytest.importorskip("onnx", reason="Apple Silicon ONNX graph preparation")
ort = pytest.importorskip("onnxruntime")
helper, tensor, numpy_helper = onnx.helper, onnx.TensorProto, onnx.numpy_helper


def _model(path: Path) -> np.ndarray:
    weights = np.random.default_rng(24).normal(size=(128, 192)).astype(np.float16)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["rgb", "weights"], ["linear"]),
         helper.make_node("Cast", ["linear"], ["out"], to=tensor.FLOAT16)],
        "linear",
        [helper.make_tensor_value_info("rgb", tensor.FLOAT16, [1, 128])],
        [helper.make_tensor_value_info("out", tensor.FLOAT16, [1, 192])],
        initializer=[numpy_helper.from_array(weights, "weights")],
        value_info=[helper.make_tensor_value_info("linear", tensor.FLOAT16, [1, 192])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save_model(model, path)
    return weights


def test_streaming_promotion_preserves_boundaries_and_original_weight(tmp_path: Path) -> None:
    source, target = tmp_path / "source.onnx", tmp_path / "working.onnx"
    weights = _model(source)
    original = source.read_bytes()
    apple_precision.promote_fp16(source, target)
    assert source.read_bytes() == original
    onnx.checker.check_model(str(target))
    graph = onnx.load(target, load_external_data=False).graph
    assert graph.input[0].type.tensor_type.elem_type == tensor.FLOAT16
    assert graph.output[0].type.tensor_type.elem_type == tensor.FLOAT16
    assert graph.value_info[0].type.tensor_type.elem_type == tensor.FLOAT
    assert graph.initializer[0].data_type == tensor.FLOAT and not graph.initializer[0].raw_data
    location = {entry.key: entry.value for entry in graph.initializer[0].external_data}
    assert location["location"] == "working.weights"
    assert int(location["offset"]) % 16384 == 0 and int(location["length"]) == weights.size * 4
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(target), sess_options=opts, providers=["CPUExecutionProvider"])
    values = np.random.default_rng(25).normal(size=(1, 128)).astype(np.float16)
    actual = session.run(None, {"rgb": values})[0]
    expected = (values.astype(np.float32) @ weights.astype(np.float32)).astype(np.float16)
    assert actual.dtype == np.float16
    np.testing.assert_allclose(actual, expected, atol=0.001, rtol=0.001)


def test_promotion_never_replaces_installed_or_existing_files(tmp_path: Path) -> None:
    source = tmp_path / "primary.onnx"
    target = tmp_path / "working.onnx"
    _model(source)
    before = source.read_bytes()
    for transform in (apple_precision.promote_fp16, apple_precision.preserve_cpu_rounding):
        with pytest.raises(ValueError, match="new working"):
            transform(source, source)
        assert source.read_bytes() == before
    sidecar = target.with_suffix(".weights")
    sidecar.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        apple_precision.promote_fp16(source, target)
    assert sidecar.read_bytes() == b"existing" and not target.exists()


def test_reject_wrong_graph_or_unknown_size(tmp_path: Path) -> None:
    source = tmp_path / "primary.onnx"
    _model(source)
    graph = onnx.load(source).graph
    with pytest.raises(ValueError, match="input size"):
        compact_matte(graph, 2048)
    with pytest.raises(ValueError, match="Unsupported DA3"):
        apple_precision._specialize_depth(graph, 1024)
    with pytest.raises(ValueError, match="boundary"):
        apple_precision._specialize_depth(graph, 728)
    with pytest.raises(ValueError, match="Unknown matting"):
        compact_matte(graph, 512)
