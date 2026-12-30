"""Checks for full-image and native target tile evidence."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_target_export_lab

    return apple_target_export_lab


@pytest.mark.parametrize("tier,edge,total,overlap", [
    ("pro", 256, 486, 32), ("pro", 384, 204, 32), ("ultra", 256, 486, 32), ("ultra", 512, 117, 48),
])
def test_complete_tile_trace(lab, tier, edge, total, overlap):
    graph, precision = {
        "pro": ("scunet_psnr.onnx", "fp16"), "ultra": ("nafnet_sidd_width64.onnx", "block")
    }[tier]
    event = {
        "graph": graph, "tile_precision": precision, "shapes": [[1, 3, edge, edge]],
        "first_kernel_calls": {lab.MLX: 1}, "provider": lab.MLX, "elapsed_ms": 2.4, "precision_fallback": None,
    }
    trace = [event] * total
    correct = lab._trace(trace, tier, edge, lab.NATIVE)
    assert correct["calls"] == correct["grid"] == total and correct["overlap"] == overlap
    if tier == "ultra":
        assert lab._trace(trace + [event], tier, edge, lab.NATIVE)["calls"] == total + 1
    with pytest.raises(ValueError):
        lab._trace(trace[:-1], tier, edge, lab.NATIVE)
    for fault in ({"shapes": [[1, 3, 128, 128]]}, {"first_kernel_calls": {}}, {"provider": "CPUExecutionProvider"},
                  {"tile_precision": "fp32"}, {"precision_fallback": "yes"}, {"graph": "other.onnx"}):
        with pytest.raises(ValueError):
            lab._trace([*trace[:-1], {**event, **fault}], tier, edge, lab.NATIVE)


def test_full_resolution_delta_checks_overlap_and_strip_boundaries(lab):
    rgb = np.full((720, 640, 3), 73, np.uint8)
    original = Image.fromarray(rgb.copy())
    assert lab._compare_pixels(original, original, 384)["passed"]
    rgb[249:264, 354:369, 2] += 10
    changes = lab._compare_pixels(original, Image.fromarray(rgb), 384)
    assert changes["p99"] == 0 and changes["max"] == 10
    assert changes["blend_mae"] > 0 and changes["interior_mae"] == 0
    assert changes["peak_15px_mean"] == 10 and changes["peak_xy"] == [361, 256] and not changes["passed"]
    with pytest.raises(ValueError):
        lab._compare_pixels(original, original.convert("L"), 384)
    with pytest.raises(ValueError):
        lab._compare_pixels(original, original.crop((0, 0, 640, 639)), 384)


@pytest.mark.parametrize("point", [[255, 256], [0, 0], [430, 618]])
def test_saved_pair_preserves_native_pixels_at_fixed_and_border_coordinates(lab, tmp_path, point):
    a = np.zeros((619, 431, 3), np.uint8)
    b = a.copy()
    x, y = point
    b[max(0, y - 7):y + 8, max(0, x - 7):x + 8, 0] = 17
    output = tmp_path / "pair.png"
    peak = lab._save_pair(Image.fromarray(a), Image.fromarray(b), point, output)
    assert peak == 17
    with Image.open(output) as image:
        pair = np.asarray(image)
        assert image.size == (640, 320) and not pair[:, :320].any()
        assert np.count_nonzero(pair[:, 320:]) == np.count_nonzero(b)
    with pytest.raises(ValueError):
        lab._save_pair(Image.fromarray(a), Image.fromarray(b), [431, 0], output)


def test_grid_metrics_match_direct_comparison(lab):
    rng = np.random.default_rng(5)
    a = rng.integers(5, 250, size=(1050, 900, 3), dtype=np.uint8)
    b = (a.astype(int) + rng.integers(-2, 3, size=a.shape)).astype(np.uint8)
    delta = lab.cv2.absdiff(a, b)
    changes = lab._compare_pixels(Image.fromarray(a), Image.fromarray(b), 512)
    assert changes["mae"] == pytest.approx(float(np.mean(delta)))
    assert changes["p99"] == np.percentile(delta, 99)
    assert changes["peak_15px_mean"] == lab.cv2.blur(delta.astype(np.float32), (15, 15)).max()


@pytest.mark.parametrize("edge", [256, 512])
def test_sidd_source_comparison_pairs_predictions_and_keeps_high_noise_path(lab, edge):
    import apple_sidd_pairs as experiment

    original = np.full((576, 540, 3), 127, np.uint8)
    calls = []

    def predict(tile):
        calls.append(tile.shape)
        return tile + np.array([0.02, 0, -0.01], np.float32)

    old, new, mix = experiment._paired(original, edge, predict)
    assert mix == 0 and np.all(original == 127)
    np.testing.assert_allclose(new, original.astype(np.float32) / 255, atol=1e-6)
    xs, ys, _ = lab._grid(540, 576, edge)
    assert calls == [(edge, edge, 3)] * (len(xs) * len(ys))
    result = experiment._metrics(original, original, old, new, 0)
    assert not result["identical"] and result["current"]["mae"] < result["previous"]["mae"]
    assert experiment._delta(old, new)["peak_15px_mean"] > 4
    noisy = experiment.sample_image(0, 768, noise_sigma=28)
    old, new, mix = experiment._paired(noisy, edge, predict)
    assert mix == 1 and np.array_equal(old, new)
    with pytest.raises(ValueError, match="High-noise"):
        experiment._metrics(noisy, experiment.sample_image(0, 768), old, new * 0, 28)


def test_pair_checks_memory_source_hardware_and_trial_identity(lab):
    measurement = {"seconds": 1, "faces": 1, "oom": 0, "fallback": None, "memory_mb": [1, 2, 3]}
    first = {
        "platform": "mac", "chip": "M1", "ram_mb": 7168, "budget_mb": 4321, "product_revision": "abc",
        "workflow_revision": "ef", "models": {}, "foundation": {}, "source_sha256": "s", "tier": "pro",
        "completed": True, "scope": "source_target_export", "device_check_passed": False, "packaged": False,
        "trial": "automatic", "edge": 256,
        "steps": {name: {**measurement, "denoise": None if name == "exposure" else {"edge": 256}}
                  for name in ("preview", "exposure", "export")},
    }
    second = deepcopy(first)
    second.update(edge=384, trial="target")
    for stage in ("preview", "export"):
        second["steps"][stage]["denoise"]["edge"] = 384
    lab._pair(first, second, "pro")
    for field in ("ram_mb", "budget_mb", "product_revision", "models", "source_sha256", "edge", "trial"):
        with pytest.raises(ValueError):
            lab._pair(first, {**second, field: None}, "pro")
    for field in ("device_check_passed", "packaged"):
        with pytest.raises(ValueError):
            lab._pair(first, {**second, field: True}, "pro")
    second["steps"]["export"]["denoise"]["edge"] = 256
    with pytest.raises(ValueError):
        lab._pair(first, second, "pro")
