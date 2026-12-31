"""Standalone Metal head for the final 128 -> 512 SCHP interpolation. Lab use only."""

from __future__ import annotations

import ctypes
import time
from pathlib import Path

import numpy as np
from apple_schp_grid_lab import coefficients

SMALL = (1, 18, 128, 128)
FULL = (1, 18, 512, 512)
MODES = tuple(i for i in range(16) if i & 3 != 3)


def parameters(model):
    """Recognize the specific final Resize, QuantizeLinear, DequantizeLinear sequence."""
    import onnx

    graph = model.graph
    end, = graph.output
    by_output = {key: node for node in graph.node for key in node.output}
    dequant = by_output[end.name]
    quant = by_output[dequant.input[0]]
    resize = by_output[quant.input[0]]
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in resize.attribute}
    if (
        [resize.op_type, quant.op_type, dequant.op_type] != ["Resize", "QuantizeLinear", "DequantizeLinear"]
        or resize.name != "node_upsample_bilinear2d_9" or len(resize.input) != 4 or any(resize.input[1:3])
        or attrs.get("mode") != b"linear" or attrs.get("coordinate_transformation_mode") != b"align_corners"
        or "axes" in attrs or attrs.get("antialias")
        or quant.input[1:] != dequant.input[1:] or len(quant.input) != 3
        or any(n.domain for n in (resize, quant, dequant))
    ):
        raise ValueError("Unexpected SCHP output layout")
    weights = {x.name: x for x in graph.initializer}
    scale, zero = (onnx.numpy_helper.to_array(weights[name]) for name in quant.input[1:])
    if (
        scale.size != 1 or scale.dtype != np.float32 or not np.isfinite(scale.item()) or scale.item() <= 0
        or zero.size != 1 or zero.dtype not in (np.int8, np.uint8)
    ):
        raise ValueError("Expected scalar INT8 or UINT8 quantization")
    return resize.input[0], scale, zero


def _oracle(scale, zero, *, interpolate):
    import onnx
    import onnxruntime as ort
    from onnx import helper as h

    values = {"scale": scale, "zero": zero}
    channels = h.np_dtype_to_tensor_dtype(zero.dtype)
    nodes, outputs = [], []
    if interpolate:
        shape = SMALL
        values["dims"] = np.array(FULL, np.int64)
        nodes.append(h.make_node("Resize", ["input", "", "", "dims"], ["resized"],
                                 mode="linear", coordinate_transformation_mode="align_corners"))
        outputs.append(h.make_tensor_value_info("resized", 1, FULL))
    else:
        shape = [None]
    nodes.extend([
        h.make_node("QuantizeLinear", ["resized" if interpolate else "input", "scale", "zero"], ["q"]),
        h.make_node("DequantizeLinear", ["q", "scale", "zero"], ["value"]),
    ])
    outputs.append(h.make_tensor_value_info("value", 1, FULL if interpolate else shape))
    if not interpolate:
        outputs.append(h.make_tensor_value_info("q", channels, shape))
    graph = h.make_graph(nodes, "oracle", [h.make_tensor_value_info("input", 1, shape)], outputs,
                         [onnx.numpy_helper.from_array(v, k) for k, v in values.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])


def table(scale, zero):
    """Obtain all transitions and decoded values without collecting any image-dependent data."""
    cpu = _oracle(scale, zero, interpolate=False)
    codes = np.iinfo(zero.dtype).min + np.arange(256)
    levels = ((codes - zero.item()) * scale.item()).astype(np.float32)
    decoded, measured = cpu.run(None, {"input": levels})
    if not np.array_equal(measured, codes):
        raise ValueError("Inconsistent output codebook")
    left = right = ((codes[:-1] + 0.5 - zero.item()) * scale.item()).astype(np.float32)
    probes = [left]
    for _ in range(4):
        left, right = np.nextafter(left, np.float32(-np.inf)), np.nextafter(right, np.float32(np.inf))
        probes = [left, *probes, right]
    samples = np.stack(probes, axis=1)
    padded = np.resize(samples, 4096)
    actual = cpu.run(["q"], {"input": padded})[0][:samples.size].reshape(samples.shape)
    if not (np.array_equal(actual[:, 0], codes[:-1]) and np.array_equal(actual[:, -1], codes[1:])
            and np.all(np.diff(actual.astype(np.int16), axis=1) >= 0)):
        raise ValueError("Inconsistent rounding boundaries")
    cut = samples[np.arange(255), (actual == codes[1:, None]).argmax(axis=1)]
    return np.ascontiguousarray(cut), np.ascontiguousarray(decoded)


def calibration(run, scale, zero):
    """Choose a multiplication order on random features, then validate on independent 8-bit codes."""
    oracle = _oracle(scale, zero, interpolate=True)
    rng = np.random.default_rng(519)
    x = rng.uniform(-5, 14, SMALL).astype(np.float32)
    expected, _ = oracle.run(None, {"input": x})
    errors = {mode: int(np.count_nonzero(run(x, mode | 16) != expected)) for mode in MODES}
    mode = min(errors, key=errors.get)
    levels = (np.arange(256) + np.iinfo(zero.dtype).min - zero.item()).astype(np.float32) * scale.item()
    x = rng.choice(levels, size=SMALL).astype(np.float32)
    raw, expected = oracle.run(None, {"input": x})
    direct = run(x, mode | 16)
    actual = run(x, mode)
    if actual.shape != FULL or actual.dtype != np.float32 or not np.isfinite(actual).all():
        raise ValueError("Incorrect Metal output")
    mismatches = int(np.count_nonzero(actual != expected))
    raw_diff = int(np.count_nonzero(direct != raw))
    return {"mode": mode, "calibration_mismatches": errors, "validation_raw_mismatches": raw_diff,
            "validation_logit_mismatches": mismatches, "elements": int(actual.size),
            "exact": not (mismatches or errors[mode] or raw_diff)}


class MetalHead:
    def __init__(self, original: Path):
        import onnx

        start = time.perf_counter()
        _, scale, zero = parameters(onnx.load(original))
        self.axis = np.ascontiguousarray(np.stack(coefficients(128, 512), axis=1), dtype=np.float32)
        self.cut, self.levels = table(scale, zero)
        lib = Path(__file__).resolve().parents[1] / "backend/build/apple-lab/libSchpHead.dylib"
        self.dispatch = ctypes.CDLL(str(lib.resolve(strict=True))).pc_test_schp
        floats = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
        self.dispatch.argtypes = [floats] * 5 + [ctypes.c_uint32]
        self.dispatch.restype = ctypes.c_int
        self.completed = 0
        self.evidence = calibration(self.run, scale, zero)
        self.evidence["setup_ms"] = round((time.perf_counter() - start) * 1000, 3)
        self.completed = 0

    def run(self, x, mode):
        if x.shape != SMALL or x.dtype != np.float32 or not x.flags.c_contiguous or mode not in range(32) or (mode & 15) not in MODES:
            raise ValueError("Invalid Metal head input")
        out = np.empty(FULL, np.float32)
        status = self.dispatch(x, out, self.axis, self.cut, self.levels, mode)
        if status:
            raise RuntimeError(f"Metal head dispatch failed with status {status}")
        self.completed += 1
        return out

    def __call__(self, outputs):
        small, = outputs
        return [self.run(small, self.evidence["mode"])]
