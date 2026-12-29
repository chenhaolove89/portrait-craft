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


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("broadcast", [False, True])
def test_table_matches_all_65536_pairs_on_cpu(lab, signed, broadcast):
    import onnx
    import onnxruntime as ort

    h = onnx.helper
    dtype = np.dtype("int8" if signed else "uint8")
    number = h.np_dtype_to_tensor_dtype(dtype)
    low = np.iinfo(dtype).min
    x = np.arange(low, low + 256).astype(dtype)
    constants = {
        "xs": np.float32(0.17321), "xz": dtype.type(low + 9),
        "ys": np.float32(0.04628), "yz": dtype.type(low + 184),
        "zs": np.float32(0.12345), "zz": dtype.type(low + 37),
    }
    feeds = {"x": x[:, None], "y": x[None, :]}
    if not broadcast:
        feeds = {name: np.broadcast_to(a, (256, 256)).copy() for name, a in feeds.items()}
    node = h.make_node("QLinearAdd", ["x", "xs", "xz", "y", "ys", "yz", "zs", "zz"], ["z"],
                       domain="com.microsoft")
    g = h.make_graph(
        [node], "all_pairs",
        [h.make_tensor_value_info(name, number, list(a.shape)) for name, a in feeds.items()],
        [h.make_tensor_value_info("z", number, [256, 256])],
        [onnx.numpy_helper.from_array(np.asarray(a), name) for name, a in constants.items()],
    )
    model = h.make_model(g, opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)], ir_version=10)

    def run():
        onnx.checker.check_model(model)
        session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        return session.run(None, feeds)[0]

    expected = run()
    assert lab._expand(model, table_adds=True) == {"QLinearAdd": 1}
    np.testing.assert_array_equal(run(), expected)


def test_boundary_probe_compares_signed_extremes_without_wrap(lab):
    import apple_schp_probe as probe

    a = np.array([-128, 0, 36, 127], dtype=np.int8)
    assert probe._delta(a, a[::-1]) == {"size": 4, "count": 4, "max": 255}
    with pytest.raises(ValueError, match="Inconsistent"):
        probe._delta(a, a.astype(np.uint8))
    model = _chain(True)
    layers = probe._boundaries(model)
    assert [kind for _, kind, *_ in layers] == ["QLinearConv", "QLinearAdd", "QLinearLeakyRelu", "QLinearConcat"]
    lab._expand(model, table_adds=True)
    with pytest.raises(ValueError, match="Missing original"):
        probe._tap(model, [(0, "QLinearConv", "unrelated", layers[0][-1])])


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_mean_preserves_all_quantization_boundaries_and_neighbouring_values(lab, dtype):
    import onnx
    import onnxruntime as ort

    h, nh = onnx.helper, onnx.numpy_helper
    typ = h.np_dtype_to_tensor_dtype(np.dtype(dtype))
    scale = np.float32(0.00159571168)
    zero = dtype(np.iinfo(dtype).min)
    axes = np.array([1, 3], np.int64)
    indices = np.stack(np.unravel_index(np.arange(36 * 36), (36, 36)), axis=-1).reshape(6, 6, 6, 6, 2)
    data = np.zeros((36, 36, 1, 2048), np.float32)
    nodes = [
        h.make_node("GatherND", ["x", "indices"], ["windows"]),
        h.make_node("ReduceMean", ["windows", "axes"], ["mean"], keepdims=0, name="node_mean_1"),
        h.make_node("QuantizeLinear", ["mean", "scale", "z"], ["out"]),
    ]
    graph = h.make_graph(
        nodes, "pool", [h.make_tensor_value_info("x", 1, data.shape)],
        [h.make_tensor_value_info("out", typ, [6, 6, 1, 2048])],
        [nh.from_array(np.asarray(v), k) for k, v in
         (("indices", indices), ("axes", axes), ("scale", scale), ("z", zero))],
    )

    def run(variant):
        model = h.make_model(variant, opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        onnx.checker.check_model(model, full_check=True)
        engine = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        return engine.run(None, {"x": data})[0]

    boundaries = lab._mean_thresholds(np.asarray(scale), np.asarray(zero))
    data[0, 0, 0, :255] = np.nextafter(boundaries, np.float32(-np.inf))
    data[0, 0, 0, 255:510] = boundaries
    data[0, 0, 0, 510:765] = np.nextafter(boundaries, np.float32(np.inf))
    data[0, 0, 0, 765:767] = [-500, 500]
    data[1:] = np.random.default_rng(17).normal(0.2, 0.1, size=data[1:].shape)
    # The first 6x6 window has only one nonzero summand.
    data[1:6, :6] = 0
    expected = run(graph)
    lower = np.arange(255) + int(zero)
    np.testing.assert_array_equal(expected[0, 0, 0, :255], lower)
    np.testing.assert_array_equal(expected[0, 0, 0, 255:510], lower + 1)
    for thresholds in (False, True):
        variant = deepcopy(graph)
        lab._mean_graph(variant, thresholds=thresholds)
        np.testing.assert_array_equal(run(variant), expected)


@pytest.mark.parametrize("mode, expected", [("decoder", {"_4", "_9"}), ("resizes", None)])
def test_schp_resize_axes_match_original_bilinear_outputs(lab, mode, expected):
    import onnx
    import onnxruntime as ort

    h, nh = onnx.helper, onnx.numpy_helper
    suffixes = ("", "_1", "_2", "_3", "_4", "_7", "_8", "_9")
    graph = h.make_graph(
        [h.make_node("Resize", ["data", "", "", "size"], ["out" + s], name="node_upsample_bilinear2d" + s,
                     mode="linear", coordinate_transformation_mode="align_corners") for s in suffixes],
        "bilinear", [h.make_tensor_value_info("data", 1, [1, 3, 17, 32])],
        [h.make_tensor_value_info("out" + s, 1, [1, 3, 64, 128]) for s in suffixes],
        [nh.from_array(np.array([1, 3, 64, 128], np.int64), "size")],
    )
    original = h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    transformed = deepcopy(original)
    lab._resize_axes(transformed, mode)
    changed = {s for s, node in zip(suffixes, transformed.graph.node, strict=True)
               if any(a.name == "axes" and list(a.ints) == [0, 1, 2, 3] for a in node.attribute)}
    assert changed == (expected or set(suffixes))
    data = np.random.default_rng(222).standard_normal((1, 3, 17, 32), dtype=np.float32)

    def run(model):
        onnx.checker.check_model(model, full_check=True)
        engine = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        return engine.run(None, {"data": data})

    np.testing.assert_array_equal(run(original), run(transformed))
    with pytest.raises(ValueError, match="full-rank"):
        lab._resize_axes(transformed, mode)
    for fault in ("opset", "name", "inputs", "nearest"):
        bad = deepcopy(original)
        if fault == "opset":
            bad.opset_import[0].version = 16
        elif fault == "name":
            bad.graph.node[1].name = bad.graph.node[2].name
        elif fault == "inputs":
            bad.graph.node[1].input[1] = "extra"
        else:
            next(a for a in bad.graph.node[1].attribute if a.name == "mode").s = b"nearest"
        with pytest.raises(ValueError, match="Resize"):
            lab._resize_axes(bad, mode)


def _sampling_model():
    import onnx
    from apple_schp_grid_lab import GRIDS

    h = onnx.helper
    inputs, outputs, sizes, nodes = [], [], [], []
    for s, (channels, edge, size) in GRIDS.items():
        inputs.append(h.make_tensor_value_info(f"x{s}", 1, [1, channels, edge, edge]))
        outputs.append(h.make_tensor_value_info(f"y{s}", 1, [1, channels, size, size]))
        sizes.append(onnx.numpy_helper.from_array(np.array([1, channels, size, size], np.int64), f"size{s}"))
        nodes.append(h.make_node(
            "Resize", [f"x{s}", "", "", f"size{s}"], [f"y{s}"], name="node_upsample_bilinear2d" + s,
            mode="linear", coordinate_transformation_mode="align_corners",
        ))
    return h.make_model(
        h.make_graph(nodes, "sampling", inputs, outputs, sizes),
        opset_imports=[h.make_opsetid("", 21)], ir_version=10,
    )


def _cpu_sampling(model, feeds):
    import onnx
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    onnx.checker.check_model(model)
    runtime = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
    return runtime.run(None, feeds)


def test_align_corners_sampling_matches_all_schp_scales(lab):
    from apple_schp_grid_lab import GRIDS, corners, replace_sampling

    original = _sampling_model()
    replacement = deepcopy(original)
    rng = np.random.default_rng(342)
    inputs = {
        f"x{s}": rng.uniform(-2, 2, (1, channels, edge, edge)).astype(np.float32)
        for s, (channels, edge, size) in GRIDS.items()
    }
    assert replace_sampling(replacement, ordered=True, pool=False) == {"ordered": 8}
    assert not any(n.op_type == "Resize" for n in replacement.graph.node)
    for _, edge, size in GRIDS.values():
        grid = list(corners(edge, size))
        assert all(w.dtype == np.float32 and w[-1, -1] == 0.25 and idx[-1, -1] == edge**2-1 for idx, w in grid)
        np.testing.assert_allclose(sum(w for idx, w in grid), 1, atol=2e-7)
    raw, resized = _cpu_sampling(original, inputs), _cpu_sampling(replacement, inputs)
    for left, right in zip(raw, resized, strict=True):
        # A fused multiply-add in a platform's optimized CPU kernel can round once.
        np.testing.assert_allclose(left, right, atol=5e-7, rtol=0)
    with pytest.raises(ValueError, match="Conflicting"):
        replace_sampling(replacement, ordered=True, pool=False)


@pytest.mark.parametrize("zero", (np.int8(-77), np.uint8(51)))
def test_schp_final_quantization_matches_cpu_on_both_sides_of_all_boundaries(lab, zero):
    from apple_schp_head import _oracle, table

    scale = np.asarray(0.11626504, dtype=np.float32)
    zp = np.asarray(zero)
    cut, levels = table(scale, zp)
    assert cut.shape == (255,) and levels.shape == (256,)
    assert np.all(np.diff(cut) > 0)
    values = np.concatenate((
        np.nextafter(cut, np.float32(-np.inf)), cut, np.nextafter(cut, np.float32(np.inf)),
        levels, np.random.default_rng(491).uniform(-20, 35, 3075).astype(np.float32),
    ))
    cpu, _ = _oracle(scale, zp, interpolate=False).run(None, {"input": values})
    np.testing.assert_array_equal(cpu, levels[np.searchsorted(cut, values, side="right")])


def test_schp_separates_only_the_expected_final_layer(lab):
    import onnx
    from apple_schp_grid_lab import replace_sampling
    from apple_schp_head import FULL, SMALL, parameters

    h = onnx.helper
    m = _sampling_model()
    del m.graph.output[:]
    m.graph.output.append(h.make_tensor_value_info("logits", 1, FULL))
    m.graph.initializer.extend([
        onnx.numpy_helper.from_array(np.asarray(value), key)
        for value, key in [(np.float32(0.1), "s"), (np.int8(-77), "z")]
    ])
    m.graph.node.extend([
        h.make_node("QuantizeLinear", ["y_9", "s", "z"], ["q"]),
        h.make_node("DequantizeLinear", ["q", "s", "z"], ["logits"]),
    ])
    src, scale, zp = parameters(m)
    assert src == "x_9" and zp.item() == -77 and scale.item() == np.float32(0.1)
    for mode in ("metal", "cpu"):
        model = deepcopy(m)
        assert replace_sampling(model, ordered=True, pool=False, final=mode) == {"ordered": 7, mode: 1}
        assert sum(n.op_type == "Resize" for n in model.graph.node) == int(mode == "cpu")
        onnx.checker.check_model(model)
        expected = SMALL if mode == "metal" else FULL
        assert tuple(d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim) == expected
    m.graph.node[-1].input[-1] = "wrong"
    with pytest.raises(ValueError, match="layout"):
        replace_sampling(m, ordered=True, pool=False, final="metal")


def test_schp_metal_input_validation_is_strict(lab):
    from apple_schp_head import SMALL, MetalHead

    head = object.__new__(MetalHead)
    blank = np.zeros(SMALL, np.float32)
    for arr, mode in ((blank.T, 1), (blank, 3), (blank.astype(np.float64), 2), (blank[:, :, :, ::-1], 4)):
        with pytest.raises(ValueError, match="input"):
            head.run(arr, mode)


def test_schp_grid_only_for_exact_sampling_contract(lab):
    from apple_schp_grid_lab import replace_sampling

    for fault in ("nearest", "names", "removed", "axes", "opset"):
        model = _sampling_model()
        if fault == "nearest":
            next(a for a in model.graph.node[0].attribute if a.name == "mode").s = b"nearest"
        elif fault == "names":
            model.graph.node[3].name = model.graph.node[4].name
        elif fault == "removed":
            del model.graph.node[-1]
        elif fault == "axes":
            lab._resize_axes(model, "decoder")
        else:
            model.opset_import[0].version = 18
        with pytest.raises(ValueError):
            replace_sampling(model, ordered=True, pool=False)


def _sampling_pool(dtype, scale1, scale2):
    import onnx

    h = onnx.helper
    params = (np.float32(scale1), dtype(np.iinfo(dtype).min+5), np.float32(scale2), dtype(np.iinfo(dtype).min+7))
    weights = [onnx.numpy_helper.from_array(np.asarray(x), f"c{i}") for i, x in enumerate(params)]
    node = h.make_node(
        "QLinearAveragePool", ["x", *(v.name for v in weights)], ["y"], domain="com.microsoft",
        count_include_pad=1, strides=[16, 16], kernel_shape=[16, 16], pads=[0]*4, channels_last=0,
    )
    kind = h.np_dtype_to_tensor_dtype(np.dtype(dtype))
    return h.make_model(
        h.make_graph([node], "pool", [h.make_tensor_value_info("x", kind, [1, 64, 32, 32])],
                     [h.make_tensor_value_info("y", kind, [1, 64, 2, 2])], weights),
        opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)], ir_version=10,
    )


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_schp_pool_mapping_handles_mixed_values_and_extremes(lab, dtype):
    from apple_schp_grid_lab import replace_sampling

    source = _sampling_pool(dtype, 0.01123, 0.0129)
    target = deepcopy(source)
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
    x = np.random.default_rng(122).integers(low, high+1, (1, 64, 32, 32), dtype=dtype)
    x[:, 0, :, :16], x[:, 0, :, 16:] = low, high
    assert replace_sampling(target, ordered=False, pool=True) == {"pool": 1}
    assert not any(n.op_type == "QLinearAveragePool" for n in target.graph.node)
    np.testing.assert_array_equal(_cpu_sampling(source, {"x": x}), _cpu_sampling(target, {"x": x}))
    next(a for a in source.graph.node[0].attribute if a.name == "strides").ints[1] = 1
    with pytest.raises(ValueError, match="average pooling"):
        replace_sampling(source, ordered=False, pool=True)


def test_direct_transform_keeps_original_channels_and_requires_known_filters(lab):
    rng = np.random.default_rng(7)
    w = rng.integers(-127, 128, (128, 128, 3, 3), dtype=np.int8)
    attrs = {"strides": [1, 1], "dilations": [1, 1], "pads": [1] * 4}
    filters = lab._direct_filter(w, attrs)
    assert filters.shape == (144, 128, 3, 3)
    np.testing.assert_array_equal(filters[:128], w)
    assert not filters[128:].any() and not np.shares_memory(filters, w)
    for change in ({"group": 2}, {"strides": [2, 2]}, {"pads": [0] * 4}, {"dilations": [2, 2]}):
        with pytest.raises(ValueError, match="layer2"):
            lab._direct_filter(w, {**attrs, **change})
    with pytest.raises(ValueError, match="layer2"):
        lab._direct_filter(w.astype(np.float32), attrs)
    with pytest.raises(ValueError, match="three layer2"):
        lab._expand(_chain(), direct=True)


def test_ordered_convolution_retains_rounding_boundaries(lab, tmp_path):
    import onnx
    import onnxruntime as ort

    model = _chain(False)
    lab._expand(model, table_adds=True)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    path = tmp_path / "optimized.onnx"
    options.optimized_model_filepath = str(path)
    cpu = ["CPUExecutionProvider"]
    guarded = lab.schp_session(model.SerializeToString(), options, cpu, ordered=True)
    nodes = onnx.load(path).graph.node
    start = next(i for i, n in enumerate(nodes) if n.op_type == "Conv")
    assert [n.op_type for n in nodes[start:start + 4]] == ["Conv", "Add", "Mul", "Round"]
    plain = ort.SessionOptions()
    plain.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    reference = ort.InferenceSession(model.SerializeToString(), sess_options=plain, providers=cpu)
    inputs = {"x": np.arange(256, dtype=np.uint8).reshape(1, 1, 16, 16)}
    np.testing.assert_array_equal(guarded.run(None, inputs)[0], reference.run(None, inputs)[0])
