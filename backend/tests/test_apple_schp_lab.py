"""Small CPU fixtures for the temporary SCHP graph used by the Mac lab."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lab(monkeypatch):
    pytest.importorskip("onnx")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_schp_lab

    return apple_schp_lab


def _chain(signed=False):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    dtype = np.int8 if signed else np.uint8
    number = onnx.TensorProto.INT8 if signed else onnx.TensorProto.UINT8
    values = {
        "xs": np.float32(0.25), "xz": dtype(-3 if signed else 124),
        "w": np.array([2, -1], np.int8).reshape(2, 1, 1, 1), "wz": np.zeros(2, np.int8),
        "ws": np.array([0.25, 0.5], np.float32), "b": np.array([3, -2], np.int32),
        "ys": np.float32(0.125), "yz": dtype(-1 if signed else 100),
    }
    ops = [
        h.make_node("QLinearConv", ["x", "xs", "xz", "w", "ws", "wz", "ys", "yz", "b"], ["v"]),
        h.make_node("QLinearAdd", ["v", "ys", "yz", "v", "ys", "yz", "xs", "xz"], ["a"],
                    domain="com.microsoft"),
        h.make_node("QLinearLeakyRelu", ["a", "xs", "xz", "ys", "yz"], ["b0"],
                    domain="com.microsoft", alpha=0.25),
        h.make_node("QLinearConcat", ["ys", "yz", "a", "xs", "xz", "b0", "ys", "yz"], ["y"],
                    domain="com.microsoft", axis=1),
    ]
    g = h.make_graph(
        ops, "small",
        [h.make_tensor_value_info("x", number, [1, 1, 16, 16])],
        [h.make_tensor_value_info("y", number, [1, 4, 16, 16])],
        [onnx.numpy_helper.from_array(np.asarray(v), name) for name, v in values.items()],
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)], ir_version=10)


@pytest.mark.parametrize("signed", [False, True])
def test_bias_rounding_saturation_and_concat(lab, signed):
    ort = pytest.importorskip("onnxruntime")
    m = _chain(signed)
    assert lab._expand(m) == {"QLinearConv": 1, "QLinearAdd": 1, "QLinearLeakyRelu": 1, "QLinearConcat": 1}
    assert not any(n.op_type.startswith("QLinear") for n in m.graph.node)
    engine = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    dtype = np.int8 if signed else np.uint8
    raw = np.arange(256).astype(dtype).reshape(1, 1, 16, 16)
    got, = engine.run(None, {"x": raw})
    xz, yz = (-3, -1) if signed else (124, 100)
    x = raw.astype(np.float32) - xz

    def quantize(y):
        limit = np.iinfo(dtype)
        return np.clip(np.rint(y) + yz, limit.min, limit.max)

    values = quantize(np.concatenate([x + 1.5, -x - 2], axis=1)) - yz
    a = np.clip(values + xz, np.iinfo(dtype).min, np.iinfo(dtype).max) - xz
    expected = np.concatenate([quantize(a * 2), quantize(np.where(a < 0, a * 0.5, a * 2))], axis=1)
    np.testing.assert_array_equal(got, expected.astype(dtype))


def test_guard_model_shape_and_weight(lab, tmp_path):
    with pytest.raises(ValueError, match="SCHP"):
        lab.centered_graph(tmp_path / "other.onnx", tmp_path, (1, 3, 512, 512))
    f = tmp_path / "schp_atr_18_int8.onnx"
    f.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="512px"):
        lab.centered_graph(f, tmp_path, (1, 3, 512, 256))
    with pytest.raises(ValueError, match="original model center"):
        lab.centered_graph(f, tmp_path, (1, 3, 512, 512))


def test_reject_bad_scale_and_nonzero_filter_offset(lab):
    import onnx

    model = _chain()
    for name, value, error in [("wz", np.ones(2, np.int8), "zero point"), ("ys", np.float32(0), "scale")]:
        broken = deepcopy(model)
        weight = next(t for t in broken.graph.initializer if t.name == name)
        weight.CopyFrom(onnx.numpy_helper.from_array(np.asarray(value), name))
        with pytest.raises(ValueError, match=error):
            lab._expand(broken)


def test_comparison_requires_repeatable_conversion_and_raw_results(lab):
    import apple_parsing_lab as parent

    changes = {"QLinearAdd": 143, "QLinearConv": 78}
    trials = []
    for tag in parent.SCHP_ORDER:
        provider = parent.CPU if tag.startswith("cpu") else parent.MLX
        trials.append({
            "trial": tag, "slot": "human_parsing", "model": "schp", "weights": "a" * 64,
            "updates": changes.copy() if "centered" in tag else {},
            "samples": [{
                "input": name, "label": name, "output": "matching", "warm_ms": 1,
                "raw": {"within_review_tolerance": True}, "editor": {"passed": True},
                "calls": [{"provider": provider, "input": "tensor", "shape": [1, 3, 512, 512],
                           "kernels": {provider: 1}}],
            } for name in parent.SAMPLES],
        })
    assert parent._compare(trials, parent.SCHP_ORDER)["centered-1"]["raw_pass"]
    broken = deepcopy(trials)
    broken[3]["updates"]["QLinearConv"] -= 1
    with pytest.raises(ValueError, match="inconsistent SCHP"):
        parent._compare(broken, parent.SCHP_ORDER)
    broken = deepcopy(trials)
    broken[0]["updates"] = changes
    with pytest.raises(ValueError, match="control"):
        parent._compare(broken, parent.SCHP_ORDER)
    broken = deepcopy(trials)
    broken[2]["samples"][2]["raw"]["within_review_tolerance"] = False
    assert not parent._compare(broken, parent.SCHP_ORDER)["centered-1"]["raw_pass"]
