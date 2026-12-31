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


def _decoder(width=8, channels=(3, 5, 7, 9)):
    onnx = pytest.importorskip("onnx")
    make = onnx.helper
    rng = np.random.default_rng(45)
    inputs, weights, branches, operations = [], [], [], []
    feeds = {}

    def values(key, *shape):
        weights.append(onnx.numpy_helper.from_array(rng.normal(size=shape).astype(np.float32) * 0.1, key))
        return key

    def node(op, name, args, **attrs):
        output = f"layer_{len(operations)}"
        operations.append(make.make_node(op, args, [output], name="/decode_head/" + name, **attrs))
        return output

    for i, c in enumerate(channels):
        side = 16 >> i
        key = f"in_{i}"
        shape = [1, side**2, c]
        inputs.append(make.make_tensor_value_info(key, onnx.TensorProto.FLOAT, shape))
        feeds[key] = rng.normal(size=shape).astype(np.float32)
        path = f"linear_c.{i}/proj/"
        suffix = f"_{i}" if i else ""
        x = node("MatMul", path+"MatMul", [key, values(key+"_weight", c, width)])
        x = node("Add", path+"Add", [values(key+"_bias", width), x])
        x = node("Transpose", "Transpose"+suffix, [x], perm=[0, 2, 1])
        dims = key+"_dims"
        weights.append(onnx.numpy_helper.from_array(np.array([1, width, side, side], np.int64), dims))
        x = node("Reshape", "Reshape"+suffix, [x, dims])
        x = node("Cast", "Resize"+suffix+"_input_cast0", [x], to=onnx.TensorProto.FLOAT)
        x = node("Resize", "Resize"+suffix, [x, "", "", "in_0_dims"],
                 mode="linear", coordinate_transformation_mode="half_pixel")
        x = node("Cast", "Resize"+suffix+"_output_cast0", [x], to=onnx.TensorProto.FLOAT)
        branches.append(x)
    x = node("Concat", "Concat_12", branches[::-1], axis=1)
    x = node("Conv", "linear_fuse/Conv", [x, values("weight", width, width * 4, 1, 1), values("bias", width)],
             group=1, pads=[0] * 4, strides=[1, 1], dilations=[1, 1], kernel_shape=[1, 1])
    x = node("Relu", "activation/Relu", [x])
    output = make.make_tensor_value_info(x, onnx.TensorProto.FLOAT, [1, width, 16, 16])
    model = make.make_model(
        make.make_graph(operations, "decoder", inputs, [output], weights),
        ir_version=8, opset_imports=[make.make_opsetid("", 13)],
    )
    return model, feeds


def test_segformer_fused_decoder_matches_all_channels_with_external_weights(lab, tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from apple_segformer_lab import fold_face_projection

    model, feeds = _decoder()
    source, target = tmp_path/"source.onnx", tmp_path/"result.onnx"
    onnx.save_model(model, str(source), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="source.weights", size_threshold=128)
    original = [f.read_bytes() for f in [source, tmp_path/"source.weights"]]
    graph = onnx.load(str(source), load_external_data=False)
    stats = fold_face_projection(graph.graph, tmp_path, width=8, channels=(3, 5, 7, 9))
    assert stats == {"projections": 4, "removed_concat_channels": 32, "branch_sums": 3}
    assert not {n.op_type for n in graph.graph.node} & {"Conv", "Concat"}
    onnx.save_model(graph, str(target))
    onnx.checker.check_model(str(target))

    def run(file):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        return ort.InferenceSession(str(file), sess_options=opts, providers=[lab.CPU]).run(None, feeds)[0]

    np.testing.assert_allclose(run(source), run(target), atol=2e-7, rtol=1e-6)
    assert [f.read_bytes() for f in [source, tmp_path/"source.weights"]] == original


def test_segformer_decoder_rejects_reordered_features_wrong_interpolation_or_convolution(lab, tmp_path):
    from apple_segformer_lab import fold_face_projection

    for change in ("order", "interpolation", "conv", "shared"):
        model, _ = _decoder()
        nodes = {n.name.removeprefix("/decode_head/"): n for n in model.graph.node}
        if change == "order":
            args = nodes["Concat_12"].input
            args[0], args[1] = args[1], args[0]
        elif change == "interpolation":
            next(a for a in nodes["Resize_1"].attribute if a.name == "mode").s = b"nearest"
        elif change == "conv":
            next(a for a in nodes["linear_fuse/Conv"].attribute if a.name == "group").i = 2
        else:
            nodes["linear_c.1/proj/Add"].input[0] = nodes["linear_c.2/proj/Add"].input[0]
        with pytest.raises(ValueError):
            fold_face_projection(model.graph, tmp_path, width=8, channels=(3, 5, 7, 9))


def test_decoder_masks_and_logits_are_individually_checked(lab):
    from apple_segformer_lab import MASKS, compare_face_output

    ref = {
        "masks": np.zeros((len(MASKS), 16, 16), np.float32),
        "classes": np.zeros((16, 16), np.uint8), "logits": np.zeros((19, 4, 4), np.float32),
    }
    assert compare_face_output(ref, ref)["passed"]
    for key in ref:
        bad = {k: v.copy() for k, v in ref.items()}
        bad[key][0] = 1
        if key == "classes":
            bad[key][1] = 1
        assert not compare_face_output(bad, ref)["passed"]


def test_cold_projection_compares_to_cpu_before_original_trial(lab, monkeypatch, tmp_path):
    import apple_segformer_lab as probe

    data = {
        "masks": np.zeros((len(probe.MASKS), 16, 16), np.float32),
        "classes": np.zeros((16, 16), np.uint8), "logits": np.zeros((19, 4, 4), np.float32),
    }
    monkeypatch.setattr(probe, "full_result", lambda *args: data)
    records = {}
    for trial in ("cpu", "folded-cold", "original-1", "folded-1"):
        _, records[trial] = probe.face_measurement(tmp_path, trial, "example", None, None)
        expected = {"cpu"} if trial in ("cpu", "folded-cold") else {"cpu", "original"}
        assert set(records[trial]["face"]) == expected
        assert all(x["passed"] for x in records[trial]["face"].values())
    assert records["folded-1"]["face_sha256"] == records["folded-cold"]["face_sha256"]


def test_apple_projection_requires_complete_repeated_measurements(lab):
    from apple_segformer_lab import MASKS

    trials = []
    for trial in lab.FACE_ORDER:
        cpu, base = trial == "cpu", trial.startswith("original")
        update = {} if cpu or base else {"Resize": 4}
        if trial.startswith("folded"):
            update.update(projections=4, removed_concat_channels=3072, branch_sums=3)
        trials.append({
            "trial": trial, "scope": "decoder_experiment", "case": "face", "model": "test",
            "revision": "test", "platform": "mac", "chip": "test", "ram_mb": 7, "weights": "test",
            "completed": True, "cpu_ops": {"Resize": 4} if base else {}, "updates": update,
            "samples": [{
                "label": k, "input": k, "image": k, "output": k, "total_ms": 2.0,
                "memory_mb": [1, 2, 3], "cpu": {"passed": True}, "original": {"passed": True},
                "face_sha256": "1" * 64, "face": {
                    key: {"passed": True, "masks": dict.fromkeys(MASKS)}
                    for key in (["cpu"] if cpu else ["cpu", "original"])
                },
                "call": {
                    "graph": lab.CASES["face"][2], "provider": lab.CPU if cpu else lab.MLX,
                    "shapes": [[1, 3, 512, 512]],
                    "first_kernel_calls": {lab.MLX: 2, lab.CPU: 4} if base else {lab.MLX: 1},
                },
            } for k in lab.FACE_INPUTS],
        })
    assert lab._compare(trials, decoder=True)["folded"]["passed"]
    import copy

    cold = copy.deepcopy(trials[3])
    cold["trial"] = "folded-cold"
    for scene in cold["samples"]:
        del scene["face"]["original"]
        scene["original"] = None
    extended = [trials[0], cold, *trials[1:]]
    summary = lab._compare(extended, decoder=True, cold=True)
    assert summary["folded-cold"]["passed"] and summary["folded-cold"]["total_ms"] == 10
    assert summary["folded-cold"]["first_ms"] == 2.0 and summary["folded-cold"]["peak_mb"] == 3
    with pytest.raises(ValueError, match="Unexpected run order"):
        lab._compare(trials, decoder=True, cold=True)
    cold["samples"][0]["face_sha256"] = "2" * 64
    with pytest.raises(ValueError, match="Unstable cold"):
        lab._compare(extended, decoder=True, cold=True)
    cold["samples"][0]["face_sha256"] = "1" * 64
    cold["samples"][0]["face"]["cpu"]["passed"] = False
    assert not lab._compare(extended, decoder=True, cold=True)["folded-cold"]["passed"]
    cold["samples"][0]["face"]["cpu"]["passed"] = True
    sample = trials[3]["samples"][2]
    sample["face"]["cpu"]["passed"] = False
    assert not lab._compare(trials, decoder=True)["folded"]["passed"]
    sample["face"]["cpu"]["passed"] = True
    sample["face_sha256"] = "2" * 64
    with pytest.raises(ValueError, match="Unstable"):
        lab._compare(trials, decoder=True)
    sample["face_sha256"] = "1" * 64
    sample["call"]["first_kernel_calls"] = {lab.MLX: 2, lab.CPU: 1}
    with pytest.raises(ValueError, match="Incomplete face"):
        lab._compare(trials, decoder=True)
    sample["call"]["first_kernel_calls"] = {lab.MLX: 1}
    del sample["face"]["cpu"]["masks"]["skin"]
    with pytest.raises(ValueError, match="Missing face"):
        lab._compare(trials, decoder=True)
