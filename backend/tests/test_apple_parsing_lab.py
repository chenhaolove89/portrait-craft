"""Exercise the face/semantic-mask experiment without Apple hardware."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_parsing_lab

    return apple_parsing_lab


@pytest.mark.parametrize("col,error,passed", [(0, 1, False), (4, 0.01, False), (7, 0.02, False), (7, 0.001, True)])
def test_check_all_face_boxes_scores_and_landmarks(lab, col, error, passed):
    faces = np.ones((2, 15), np.float32)
    changed = faces.copy()
    changed[1, col] += error
    assert lab._editor_error("face_detector", changed, faces)["passed"] is passed
    assert not lab._editor_error("face_detector", changed[:1], faces)["passed"]


def test_sparse_body_mask_must_not_hide_behind_the_main_subject(lab):
    masks = np.zeros((7, 100, 100), np.float32)
    masks[:4] = 1
    changed = masks.copy()
    changed[4, 0, 0] = 1
    result = lab._editor_error("human_parsing", changed, masks)
    assert result["editor_masks"]["passed"] and not result["planes"]["body_skin"]["passed"]
    assert not result["passed"]
    with pytest.raises(ValueError):
        lab._editor_error("human_parsing", changed[:-1], masks[:-1])


@pytest.mark.parametrize("mode", ["gather", "broadcast"])
def test_grid_preserves_two_nearest_steps_and_rejects_other_modes(lab, mode):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    h, a = onnx.helper, onnx.numpy_helper
    nodes = [h.make_node("Identity", ["input"], ["features"])]
    for src, dst in (("features", "up"), ("up", "out")):
        nodes.append(h.make_node("Resize", [src, "roi", "scale"], [dst],
                                 mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor"))
    # The production graph consumes both results internally.
    nodes.append(h.make_node("Identity", ["out"], ["output"]))
    graph = h.make_graph(
        nodes, "test", [h.make_tensor_value_info("input", 1, [1, 3, 5, 11])],
        [h.make_tensor_value_info("output", 1, [1, 3, 20, 44])],
        [a.from_array(np.array([], np.float32), "roi"), a.from_array(np.array([1, 1, 2, 2], np.float32), "scale")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 11)], ir_version=9)
    wrong = deepcopy(model)
    next(v for v in wrong.graph.node[1].attribute if v.name == "nearest_mode").s = b"ceil"
    with pytest.raises(ValueError, match="nearest"):
        lab._double_nearest(wrong, mode)
    lab._double_nearest(model, mode)
    assert all(n.op_type != "Resize" for n in model.graph.node)
    session = ort.InferenceSession(model.SerializeToString(), providers=[lab.CPU])
    x = np.random.default_rng(13).normal(size=(1, 3, 5, 11)).astype(np.float32)
    got, = session.run(None, {"input": x})
    np.testing.assert_array_equal(got, np.repeat(np.repeat(x, 4, axis=2), 4, axis=3))


@pytest.mark.parametrize("channels,size", [(1, (3, 3)), (16, (11, 17)), (64, (20, 13))])
def test_composed_yunet_bias_covers_corner_edge_and_interior(lab, channels, size):
    from apple_yunet_lab import _compose, _zones

    rng = np.random.default_rng(122)
    points = rng.normal(0, 0.1, (channels, 8, 1, 1)).astype(np.float32)
    bias = rng.normal(0, 0.1, channels).astype(np.float32)
    depth = rng.normal(0, 0.2, (channels, 1, 3, 3)).astype(np.float32)
    offset = rng.normal(0, 0.1, channels).astype(np.float32)
    x = rng.normal(0, 1, (8, *size)).astype(np.float32)

    def windows(a):
        return np.lib.stride_tricks.sliding_window_view(np.pad(a, ((0, 0), (1, 1), (1, 1))), (3, 3), (1, 2))

    first = np.einsum("kc,chw->khw", points[:, :, 0, 0], x) + bias[:, None, None]
    expected = np.einsum("khwij,kij->khw", windows(first), depth[:, 0]) + offset[:, None, None]
    kernel, table = _compose(points, bias, depth, offset)
    zones = _zones(*size)
    assert set(zones.flat) == set(range(9))
    actual = np.einsum("chwij,kcij->khw", windows(x), kernel) + table[:, zones]
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="filters"):
        _compose(points, bias, depth.astype(np.float16), offset)
    with pytest.raises(ValueError, match="interior"):
        _zones(2, 17)


def test_schp_head_routes_require_mlx_and_measured_final_step(lab, tmp_path):
    rows = []
    for trial in lab.HEAD_ORDER:
        mode = trial.partition("-")[0]
        expected = lab.CPU if mode == "cpu" else lab.MLX
        probe = lab._Probe(tmp_path / "mock.onnx", trial, tmp_path, [])
        assert probe.get_providers()[0] == expected
        ops = {"Resize": 1} if mode == "cpulast" else {}
        call = {
            "provider": expected, "kernels": {expected: 1}, "cpu_ops": ops, "shape": [1, 3, 512, 512],
            "input": "a", "metal_head_commands": 4 if mode == "metallast" else 0,
        }
        rows.append({
            "trial": trial, "model": "m", "slot": "human_parsing", "weights": "a" * 64,
            "updates": {"QLinearConv": 120, "QLinearAdd": 176} if mode != "cpu" else {},
            "metal_head": {"elements": 18 * 512 * 512, "mode": 0, "exact": True} if mode == "metallast" else None,
            "samples": [{
                "label": label, "input": label, "output": "b" * 64, "warm_ms": 2,
                "raw": {"within_review_tolerance": True}, "editor": {"passed": True},
                "calls": [call.copy()],
            } for label in lab.SAMPLES],
        })
    assert lab._compare(rows, lab.HEAD_ORDER)[lab.HEAD_ORDER[1]]["head_exact"]
    for index, problem in ((1, {"metal_head_commands": 3}), (2, {"provider": lab.CPU}), (2, {"cpu_ops": {}})):
        bad = deepcopy(rows)
        bad[index]["samples"][0]["calls"][0].update(problem)
        with pytest.raises(ValueError):
            lab._compare(bad, lab.HEAD_ORDER)


def test_incomplete_or_mixed_measurements_are_rejected(lab):
    items = [{
        "trial": name, "model": "model", "slot": "face_detector", "weights": "a" * 64,
        "samples": [{
            "label": label, "input": label, "output": "f" * 64, "warm_ms": 3,
            "raw": {"within_review_tolerance": True}, "editor": {"passed": True},
            "calls": [{"provider": p, "kernels": {p: 1}, "input": "c", "shape": [1, 3, 64, 64]}],
        } for label in lab.SAMPLES],
    } for name in lab.ORDER for p in [lab.CPU if name.startswith("cpu") else lab.MLX]]
    assert all(row["editor_pass"] for row in lab._compare(items).values())
    with pytest.raises(ValueError):
        lab._compare(items[:-1])
    bad = deepcopy(items)
    bad[1]["samples"][0]["raw"]["within_review_tolerance"] = False
    checked = lab._compare(bad)["fixed-1"]
    assert checked["editor_pass"] and not checked["raw_pass"]
    for key, value in (("calls", []), ("input", "d"), ("output", "e"), ("label", "different")):
        bad = deepcopy(items)
        bad[2]["samples"][0][key] = value
        with pytest.raises(ValueError):
            lab._compare(bad)
    for key, value in (("provider", lab.CPU), ("input", "other"), ("kernels", {lab.CPU: 12}), ("shape", [1])):
        bad = deepcopy(items)
        bad[2]["samples"][0]["calls"][0][key] = value
        with pytest.raises(ValueError):
            lab._compare(bad)
