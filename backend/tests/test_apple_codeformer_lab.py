"""The optional Face Restore comparison must preserve each reference selection and scale."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("apple_codeformer_lab")


def _session(graph):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 11)], ir_version=8)
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])


def test_upsampling_replicates_corners_and_interior(lab):
    onnx = pytest.importorskip("onnx")
    h, value, tensor = onnx.helper, onnx.numpy_helper.from_array, onnx.TensorProto
    inputs = [h.make_tensor_value_info("x", tensor.FLOAT, [1, 3, 5, 5])]
    outputs = [h.make_tensor_value_info("y", tensor.FLOAT, [1, 3, 10, 10])]
    weights = [value(np.array([], np.float32), "roi"), value(np.array([1, 1, 2, 2], np.float32), "scale")]
    node = h.make_node("Resize", ["x", "roi", "scale"], ["y"], mode="nearest",
                       coordinate_transformation_mode="asymmetric", nearest_mode="floor")
    feeds = {"x": np.arange(75, dtype=np.float32).reshape(1, 3, 5, 5)}
    initial = {w.name: w for w in weights}
    indices, nodes = lab._double(node, initial, 5)
    base = _session(h.make_graph([node], "nearest", inputs, outputs, weights))
    trial = _session(h.make_graph(nodes, "doubled", inputs, outputs, [indices]))
    np.testing.assert_array_equal(base.run(None, feeds)[0], trial.run(None, feeds)[0])
    initial["scale"] = value(np.array([1, 1, 2, 3], np.float32), "scale")
    with pytest.raises(ValueError, match="upsampling"):
        lab._double(node, initial, 5)


def _graph():
    onnx = pytest.importorskip("onnx")
    h, value, t = onnx.helper, onnx.numpy_helper.from_array, onnx.TensorProto
    w = "quantize.embedding.weight"
    table = np.arange(1024 * 256, dtype=np.float32).reshape(1024, 256) / 256
    inputs = [h.make_tensor_value_info("scores", t.FLOAT, [1, 4, 1024]), h.make_tensor_value_info("w", t.DOUBLE, [])]
    outputs = [h.make_tensor_value_info("y", t.FLOAT, [4, 256]), h.make_tensor_value_info("f", t.FLOAT, [])]
    weights = [value(table, w), *(value(np.array(v, np.int64), k)
                                 for k, v in (("k", [1]), ("flat", [-1, 1]), ("axis", 0), ("dim", [1024]), ("one", 1)))]
    nodes = [
        h.make_node("Cast", ["w"], ["f"], to=t.FLOAT),
        h.make_node("TopK", ["scores", "k"], ["v", "id"], axis=2, largest=1, sorted=1, name="/TopK"),
        h.make_node("Reshape", ["id", "flat"], ["col"]),
        h.make_node("Shape", ["col"], ["s"]),
        h.make_node("Gather", ["s", "axis"], ["n"], axis=0),
        h.make_node("Unsqueeze", ["n"], ["length"], axes=[0]),
        h.make_node("Concat", ["length", "dim"], ["shape"], axis=0),
        h.make_node("ConstantOfShape", ["shape"], ["zeros"], value=value(np.array([0], np.float32))),
        h.make_node("Cast", ["zeros"], ["base"], to=t.INT64),
        h.make_node("Expand", ["one", "s"], ["ones"]),
        h.make_node("ScatterElements", ["base", "col", "ones"], ["hot"], axis=1),
        h.make_node("Cast", ["hot"], ["hot_float"], to=t.FLOAT),
        h.make_node("MatMul", ["hot_float", w], ["y"], name="/MatMul"),
    ]
    return h.make_graph(nodes, "codebook", inputs, outputs, weights)


def test_lookup_ties_and_fidelity_match_cpu(lab):
    graph = _graph()
    first = _session(graph)
    lab._lookup(graph, {w.name: w for w in graph.initializer})
    second = _session(graph)
    scores = np.zeros((1, 4, 1024), dtype=np.float32)
    scores[0, 1, 1023] = 4
    scores[0, 2, [73, 13]] = 2
    scores[0, 3, [101, 1000]] = [1.000001, 1]
    for w in (0.65, 0.8, 0.95):
        a = first.run(None, {"scores": scores, "w": np.array(w, np.float64)})
        b = second.run(None, {"scores": scores, "w": np.array(w, np.float32)})
        np.testing.assert_array_equal(a[0][:, 0], [0, 1023, 13, 101])
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


@pytest.mark.parametrize("change", ["share", "direction", "count", "scalar"])
def test_unsupported_codebook_rejected(lab, change):
    graph = _graph()
    if change == "share":
        graph.output.add().name = "id"
    elif change == "direction":
        next(a for a in graph.node[1].attribute if a.name == "largest").i = 0
    elif change == "count":
        graph.initializer[1].raw_data = np.array([2], np.int64).tobytes()
    else:
        graph.node[0].attribute[0].i = 10
    with pytest.raises(ValueError):
        lab._lookup(graph, {w.name: w for w in graph.initializer})


def test_measurement_requires_dispatch_evidence_and_repeatability(lab):
    rows = []
    for trial in lab.ORDER:
        rows.append(dict(
            scope="codeformer_experiment", revision="trial", platform="mac", chip="M", ram_mb=7168,
            device_check_passed=False, completed=True, tier="pro", model=lab.MODELS["pro"], weights="same",
            trial=trial, cpu_ops={}, samples=[
                dict(label=k, fidelity=float(np.float32(w)), memory_mb=[50, 10, 20], total_ms=5,
                     photo=k, input=k, output=k, argmax=k,
                     cpu={"passed": True, "max_abs": 1}, original={"passed": True, "max_abs": 0},
                     call=dict(shapes=[[1, 3, 512, 512], []], provider=lab.CPU if trial == "cpu" else lab.MLX,
                               first_kernel_calls={lab.MLX: 1}))
                for k, w in lab.CASES.items()
            ],
        ))
    assert lab._compare(rows)["lookup"]["total_ms"] == [20, 20]
    s = rows[3]["samples"][1]
    s["original"]["passed"] = False
    assert not lab._compare(rows)["lookup"]["passed"]
    s["original"]["passed"] = True
    s["output"] = "different"
    with pytest.raises(ValueError, match="repeat"):
        lab._compare(rows)
    s["output"] = s["label"]
    s["call"]["first_kernel_calls"] = {lab.CPU: 1}
    with pytest.raises(ValueError, match="kernel"):
        lab._compare(rows)
