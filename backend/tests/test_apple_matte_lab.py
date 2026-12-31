"""Only the isolated BiRefNet experiment may change the shared projection layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_matte_lab

    return apple_matte_lab


@pytest.mark.parametrize("half", [False, True])
def test_matte_projection_rewrite_limits_casts_to_the_paired_weight(lab, half):
    onnx = pytest.importorskip("onnx")
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    def matrix(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [2, 2])

    weight = np.array([[0.5, 2], [1, -1]], dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["weight"], ["alias"]),
            helper.make_node("MatMul", ["image", "weight"], ["upper"]),
            helper.make_node("MatMul", ["lower", "alias"], ["small"]),
            helper.make_node("MatMul", ["upper", "small"], ["alpha"]),
        ],
        "two_scales", [matrix("image"), matrix("lower")], [matrix("alpha")],
        initializer=[numpy_helper.from_array(weight, "weight")], value_info=[matrix("alias")],
    )
    info = lab._projections(graph, half=half, pairs=1)
    assert info == {"pairs": 1, "projections": 2, "fp16_matrices": int(half)}
    assert graph.node[-1].op_type == "MatMul" and list(graph.node[-1].input) == ["upper", "small"]
    assert not any(n.op_type == "Identity" for n in graph.node) and not graph.value_info
    assert sum(n.op_type == "Cast" for n in graph.node) == (5 if half else 0)
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(model.SerializeToString(), providers=[lab.CPU])
    result = session.run(None, {"image": weight.T.copy(), "lower": weight})[0]
    np.testing.assert_array_equal(result, (weight.T @ weight) @ (weight @ weight))

    with pytest.raises(ValueError, match="paired"):
        lab._projections(graph, half=half, pairs=1)


def _measurements(lab):
    rows = []
    for trial in lab.ORDER:
        mode = trial.split("-")[0]
        provider = lab.CPU if mode == "cpu" else lab.MLX
        rows.append({
            "trial": trial, "completed": True, "tier": "pro", "revision": "abc", "weight_sha256": "012",
            "model": "test", "platform": "mac", "chip": "test", "ram_mb": 7168, "after_unload_mb": [1, 2, 5],
            "layout": {"pairs": 99, "projections": 198, "fp16_matrices": 99 if mode == "linear16" else 0},
            "results": [
                {
                    "input": label, "sample": label, "alpha": "original" if mode != "linear16" else "reduced",
                    "ms": 8, "memory_mb": [1, 2, 3], "edge_pixels": 7,
                    "comparison": {"passed": True},
                    "call": {
                        "provider": provider, "first_kernel_calls": {provider: 1},
                        "graph": "test", "shapes": [[1, 3, 1024, 1024]],
                    },
                } for label in lab.SAMPLES
            ],
        })
    return rows


def test_matte_compare_reports_mixed_precision_failure_and_preserves_control(lab):
    rows = _measurements(lab)
    comparison = lab._compare(rows)
    assert comparison["shared_bit_exact"] and comparison["linear16_parity"]
    assert comparison["measurements"]["shared-1"]["peak_mb"] == 5
    rows[3]["results"][1]["comparison"]["passed"] = False
    assert not lab._compare(rows)["linear16_parity"]
    rows[1]["results"][1]["comparison"]["passed"] = False
    with pytest.raises(ValueError, match="Baseline"):
        lab._compare(rows)


def test_rgb_projection_measures_corners_edges_and_retains_control(lab):
    original = np.zeros((17, 15), np.float32)
    edges = original.astype(bool)
    edges[4:6] = True
    candidate = original.copy()
    candidate[-1, 0], candidate[1, 5], candidate[4, 2] = 0.25, 0.5, 1.0
    observed = lab._boundaries(candidate, original, edges)
    assert observed["corner_max_levels"] == 63.75
    assert observed["border_max_levels"] == 127.5
    assert observed["max_levels"] == 255 and observed["edge_p99_levels"] > 0

    rows = _measurements(lab)
    for trial, data in zip(lab.HEAD_ORDER, rows, strict=True):
        data["trial"] = trial
        mode = trial.split("-")[0]
        if mode in ("strips", "composed"):
            data["layout"] = {"mode": mode, "edge": 1024, "conv_count": 9 if mode == "composed" else 8}
            for row in data["results"]:
                row["vs_control"] = lab._boundaries(original, original, edges)
    assert all(lab._compare(rows, head=True)["accepted"].values())
    for i in (3, 4):
        rows[i]["results"][0]["vs_control"] = observed.copy()
    assert lab._compare(rows, head=True)["accepted"] == {"strips": True, "composed": False}
    rows[3]["results"][0]["vs_control"]["corner_max_levels"] = 250
    with pytest.raises(ValueError, match="border"):
        lab._compare(rows, head=True)


@pytest.mark.parametrize("case", ["order", "provider", "kernel", "pair", "changed", "unstable", "sample", "weight"])
def test_matte_compare_rejects_incomplete_or_inconsistent_measurements(lab, case):
    rows = _measurements(lab)
    ref = rows[2]["results"][1]
    if case == "order":
        rows.reverse()
    elif case == "provider":
        ref["call"]["provider"] = lab.CPU
    elif case == "kernel":
        ref["call"]["first_kernel_calls"] = {}
    elif case == "pair":
        rows[2]["layout"]["projections"] = 197
    elif case == "changed":
        ref["alpha"] = rows[5]["results"][1]["alpha"] = "other"
    elif case == "unstable":
        ref["alpha"] = "other"
    elif case == "sample":
        ref["input"] = "different"
    else:
        rows[2]["weight_sha256"] = "other"
    with pytest.raises(ValueError):
        lab._compare(rows)
