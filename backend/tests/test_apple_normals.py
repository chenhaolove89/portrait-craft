"""Numeric and structural guardrails for Apple Metric3D preprocessing."""

import numpy as np
import pytest

from portrait_craft.ai_runtime import apple_normals


def _miniature(count, *, roi=False, axis=3):
    onnx = pytest.importorskip("onnx")
    h, tensor = onnx.helper, onnx.TensorProto
    weights = [
        onnx.numpy_helper.from_array(x, name)
        for name, x in (
            ("roi", np.array([0.5] if roi else [], np.float32)),
            ("empty", np.array([], np.float32)),
            ("scales", np.array([1, 1, 1, 1], np.float32)),
            ("target", np.array([1, 2, 6, 8], np.int64)),
        )
    ]
    steps = [
        h.make_node("Softmax", ["x"], ["scores"], axis=axis),
        h.make_node("Cast", ["roi"], ["crop"], to=tensor.FLOAT),
    ]
    previous = "scores"
    for i in range(count):
        args = ["empty", "target"] if i % 2 == 0 else ["scales"]
        key = f"step{i}"
        steps.append(h.make_node(
            "Resize", [previous, "crop", *args], [key], mode="linear", coordinate_transformation_mode="align_corners",
        ))
        previous = key
    steps.extend([
        h.make_node("Split", [previous], ["a", "b"], axis=1, split=[1, 1]),
        h.make_node("Squeeze", ["a"], ["a2"], axes=[1]),
        h.make_node("Unsqueeze", ["a2"], ["a3"], axes=[1]),
        h.make_node("Add", ["a3", "b"], ["sum"]),
        h.make_node("ReduceSum", ["sum"], ["result"], axes=[2], keepdims=1),
    ])
    graph = h.make_graph(
        steps, "example", [h.make_tensor_value_info("x", tensor.FLOAT, [1, 2, 3, 4])],
        [h.make_tensor_value_info("result", tensor.FLOAT, [1, 1, 1, 8])], weights,
        value_info=[h.make_tensor_value_info("scores", tensor.FLOAT, [1, 2, 3, 4])],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 11)], ir_version=8)


@pytest.mark.parametrize("case", [24, 44])
def test_resize_output_and_original_initializer_bytes(case):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = _miniature(case)
    original = [t.SerializeToString() for t in model.graph.initializer]

    def run():
        onnx.checker.check_model(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        session = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
        return session.run(None, {"x": np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)})[0]

    before = run()
    counts = apple_normals._upgrade(model, case)
    assert counts["Resize"] == case and model.opset_import[0].version == 13
    for node in model.graph.node:
        if node.op_type == "Resize":
            assert node.input[1] == "" and node.input[-1] in {"target", "scales"}
            if len(node.input) == 4:
                assert node.input[2] == ""
    assert [t.SerializeToString() for t in model.graph.initializer[:len(original)]] == original
    np.testing.assert_array_equal(before, run())


def test_preserve_real_crop_and_reject_different_opsets_or_softmax():
    for graph, why in (
        (_miniature(24, roi=True), "empty constant"),
        (_miniature(24, axis=2), "last-axis"),
        (_miniature(23), "structure"),
    ):
        with pytest.raises(ValueError, match=why):
            apple_normals._upgrade(graph, 24)
    with pytest.raises(ValueError, match="opset"):
        apple_normals._upgrade(_miniature(24), 4)


def test_reject_installed_weights_as_target_and_unverified_files(tmp_path):
    pytest.importorskip("onnx")
    source = tmp_path / "metric3d_v2_vits_fp16.onnx"
    source.write_bytes(b"test")
    with pytest.raises(ValueError, match="private Metric3D"):
        apple_normals.consolidate_resizes(source, source)
    with pytest.raises(ValueError, match="original model center"):
        apple_normals.consolidate_resizes(source, tmp_path / "private.onnx")
    assert source.read_bytes() == b"test"


def test_reference_implementation_uses_real_opset_11_without_hiding_rois():
    model = _miniature(24)
    model.opset_import[0].version = 12
    with pytest.raises(ValueError, match="opset"):
        apple_normals._upgrade(model, 24)
    model = _miniature(24)
    resize = next(n for n in model.graph.node if n.op_type == "Resize")
    mode = next(a for a in resize.attribute if a.name == "coordinate_transformation_mode")
    mode.s = b"tf_crop_and_resize"
    with pytest.raises(ValueError, match="Unexpected Resize"):
        apple_normals._upgrade(model, 24)
