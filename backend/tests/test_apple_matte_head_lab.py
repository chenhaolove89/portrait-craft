"""Verify the scratch BiRefNet RGB head, including the actual two-pixel halo."""

from pathlib import Path

import numpy as np
import pytest


def _model(edge):
    from onnx import helper as h
    from onnx import numpy_helper as nh

    rng = np.random.default_rng(83)
    names = ("a", "b", "pc_mask_rgb_w", "pc_mask_rgb_b")
    values = [rng.normal(0, 0.07, s).astype(np.float32) for s in [(64, 3, 3, 3), (64,), (1, 64, 3, 3), (1,)]]
    nodes = [
        h.make_node("Conv", ["rgb", "a", "b"], ["mid"], name="/decoder/ipt_blk1/conv1/Conv", pads=[1] * 4),
        h.make_node("Conv", ["mid", *names[2:]], ["pc_mask_rgb"], pads=[1] * 4),
    ]
    graph = h.make_graph(
        nodes, "head", [h.make_tensor_value_info("rgb", 1, [1, 3, edge, edge])],
        [h.make_tensor_value_info("pc_mask_rgb", 1, [1, 1, edge, edge])],
        [nh.from_array(v, k) for v, k in zip(values, names, strict=True)],
    )
    return h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 17)])


@pytest.mark.parametrize("mode", ["composed", "strips"])
@pytest.mark.parametrize("edge", [6, 13, 32])
def test_all_pixels_and_boundary_rows(monkeypatch, edge, mode):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from apple_matte_head_lab import shrink_rgb

    m = _model(edge)

    def run():
        onnx.checker.check_model(m, full_check=True)
        engine = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        return [engine.run(None, {"rgb": x})[0] for x in inputs]

    shape = (1, 3, edge, edge)
    impulses = np.zeros(shape, np.float32)
    impulses[:, :, ::(edge - 1), ::(edge - 1)] = 3
    impulses[:, 1, 3:5, :] = -2
    inputs = [np.zeros(shape, np.float32), impulses, np.random.default_rng(17).normal(size=shape).astype(np.float32)]
    expected = run()
    result = shrink_rgb(m.graph, edge, mode, rows=4)
    assert result["conv_count"] == (9 if mode == "composed" else 2 * ((edge + 3) // 4))
    for before, after in zip(expected, run(), strict=True):
        np.testing.assert_allclose(before, after, rtol=0, atol=3e-6)
    with pytest.raises(ValueError, match="collision"):
        shrink_rgb(m.graph, edge, mode, rows=4)


def test_reject_nonlinear_or_reused_rgb(monkeypatch):
    onnx = pytest.importorskip("onnx")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from apple_matte_head_lab import shrink_rgb

    m = _model(6)
    m.graph.node[0].op_type = "Relu"
    with pytest.raises(ValueError, match="convolution"):
        shrink_rgb(m.graph, 6, "composed")
    m = _model(6)
    m.graph.node.append(onnx.helper.make_node("Identity", ["mid"], ["other"]))
    with pytest.raises(ValueError, match="first RGB"):
        shrink_rgb(m.graph, 6, "strips")
