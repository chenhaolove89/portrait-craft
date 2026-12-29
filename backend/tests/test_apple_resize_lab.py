"""Exercise static graph updates with real ONNX runtime and no network downloads."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("apple_resize_lab")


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


@pytest.mark.parametrize("case", ["small", "large"])
def test_resize_output_and_original_initializer_bytes(lab, case):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = _miniature(lab.RESIZES[case])
    original = [t.SerializeToString() for t in model.graph.initializer]

    def run():
        onnx.checker.check_model(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        session = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=[lab.CPU])
        return session.run(None, {"x": np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)})[0]

    before = run()
    counts = lab._upgrade(model, case)
    assert counts["Resize"] == lab.RESIZES[case] and model.opset_import[0].version == 13
    for node in model.graph.node:
        if node.op_type == "Resize":
            assert node.input[1] == "" and node.input[-1] in {"target", "scales"}
            if len(node.input) == 4:
                assert node.input[2] == ""
    assert [t.SerializeToString() for t in model.graph.initializer[:len(original)]] == original
    np.testing.assert_array_equal(before, run())


def test_preserve_real_crop_and_reject_different_opsets_or_softmax(lab):
    for graph, why in (
        (_miniature(24, roi=True), "empty constant"),
        (_miniature(24, axis=2), "last-axis"),
        (_miniature(23), "structure"),
    ):
        with pytest.raises(ValueError, match=why):
            lab._upgrade(graph, "small")
    with pytest.raises(ValueError, match="opset"):
        lab._upgrade(_miniature(24), "face")


def test_unequal_work_or_inconsistent_dispatch_cannot_pass(lab):
    rows = []
    for trial in lab.ORDER:
        cpu, optional = trial == "cpu", trial.startswith("optional")
        rows.append({
            "trial": trial, "completed": True, "case": "face", "revision": "abc", "platform": "test",
            "chip": "test", "ram_mb": 1024, "weights": "same", "model": "same",
            "updates": {"Resize": 4} if optional else {}, "cpu_ops": {} if optional or cpu else {"Resize": 4},
            "samples": [{
                "label": k, "image": k, "input": k, "output": k,
                "total_ms": 5.0, "memory_mb": [3, 4, 5], "cpu": {"passed": True}, "original": {"passed": True},
                "call": {
                    "graph": lab.CASES["face"][2], "provider": lab.CPU if cpu else lab.MLX,
                    "shapes": [[1, 3, 512, 512]],
                    "first_kernel_calls": None if cpu else ({lab.MLX: 1} if optional else {lab.MLX: 2, lab.CPU: 4}),
                },
            } for k in lab.INPUTS],
        })
    assert lab._compare(rows)["optional"]["passed"]
    rows[2]["samples"][0]["cpu"]["passed"] = False
    assert not lab._compare(rows)["optional"]["passed"]
    rows[2]["samples"][0]["input"] = "different"
    with pytest.raises(ValueError, match="Input"):
        lab._compare(rows)
    rows[2]["samples"][0]["input"] = lab.INPUTS[0]
    rows[2]["cpu_ops"] = {"Resize": 4}
    with pytest.raises(ValueError, match="dispatch"):
        lab._compare(rows)
    rows[2]["cpu_ops"] = {}
    rows[2]["samples"][0]["output"] = "different"
    with pytest.raises(ValueError, match="Unstable"):
        lab._compare(rows)
