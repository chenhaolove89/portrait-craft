"""Protect LaMa mask geometry and editor comparison."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("apple_inpaint_lab")


def graph():
    return SimpleNamespace(node=[
        SimpleNamespace(op_type="Einsum", domain="", input=["x", "y"], output=["z"],
                        attribute=[SimpleNamespace(name="equation", s=b"ij,jk->ik")])
        for _ in range(216)
    ])


def test_only_the_known_rank_two_matrix_products_change(lab):
    g = graph()
    untouched = SimpleNamespace(op_type="Conv", attribute=["dummy"])
    g.node.append(untouched)
    assert lab._matrix_products(g) == 216
    assert all(node.op_type == "MatMul" and not node.attribute for node in g.node[:-1])
    assert untouched.attribute == ["dummy"] and untouched.op_type == "Conv"
    for i, j, k in ((4, 6, 9), (1, 5, 4), (5, 2, 1)):
        a = np.arange(i*j, dtype=np.float32).reshape(i, j)
        b = np.arange(j*k, dtype=np.float32).reshape(j, k)
        assert np.array_equal(a @ b, np.einsum("ij,jk->ik", a, b))


@pytest.mark.parametrize("kind", ["equation", "domain", "count"])
def test_unknown_contraction_rejects_before_changing_any_node(lab, kind):
    g = graph()
    if kind == "equation":
        g.node[-1].attribute[0].s = b"ij,ki->jk"
    if kind == "domain":
        g.node[-1].domain = "other"
    if kind == "count":
        g.node.pop()
    with pytest.raises(ValueError, match="contractions"):
        lab._matrix_products(g)
    assert all(node.op_type == "Einsum" for node in g.node)


def test_batch_binding_targets_both_inputs_of_the_original_weight(lab):
    assert lab.mlx_provider._FIXED_INPUTS["lama_fp32.onnx"] == {"batch": 1}
    assert "lama_fp32.onnx" not in lab.mlx_provider._REWRITE
    assert lab.ORDER[1:] == ("original-1", "bound-1", "fixed-1", "matrix-1",
                            "matrix-2", "fixed-2", "bound-2", "original-2")


def test_mask_cases_exercise_non_square_and_boundary(lab):
    cases = {k: (rgb, mask) for k, rgb, mask in lab._samples()}
    assert tuple(cases) == lab.INPUTS
    assert cases["rim"][1][:, 0].any() and cases["knit"][1].shape == (450, 600)
    for rgb, mask in cases.values():
        assert rgb.shape == (*mask.shape, 3) and rgb.dtype == mask.dtype == np.uint8
        assert 0 < np.count_nonzero(mask) < mask.size / 2


def test_trials_verify_dispatch_repeatability_and_selected_pixels(lab):
    trials = [{
        "trial": name, "completed": True, "products": 216 if name.startswith("matrix") else 0,
        "platform": "fixture", "revision": "sha", "weights": "same", "chip": "test", "ram_mb": 123,
        "cpu_ops": {"Einsum": 3},
        "samples": [{
            "label": k, "mask": k, "image": k, "output": k, "pixels": 98, "outside_unchanged": True,
            "total_ms": 20, "memory_mb": [1, 2, 3],
            "cpu": {"passed": True, "max_abs": 0}, "original": {"passed": True},
            "call": {"first_kernel_calls": {lab.MLX: 1, lab.CPU: 3}},
        } for k in lab.INPUTS],
    } for name in lab.ORDER]
    assert lab._compare(trials)["matrix"]["passed"]
    assert lab._compare(trials)["bound"]["passed"]
    changed = trials[lab.ORDER.index("matrix-1")]["samples"][1]
    changed["original"]["passed"] = False
    assert not lab._compare(trials)["matrix"]["passed"]
    changed["output"] = "drift"
    with pytest.raises(ValueError, match="differs"):
        lab._compare(trials)
    changed["output"] = changed["label"]
    changed["call"]["first_kernel_calls"].pop(lab.MLX)
    with pytest.raises(ValueError, match="kernel"):
        lab._compare(trials)
