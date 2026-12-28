"""The on-device acceptance check must not silently accept a CPU-only or virtual run."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from portrait_craft.ai_runtime import apple_check, mlx_provider
from portrait_craft.ai_runtime.coreml import CPU
from portrait_craft.ai_runtime.mlx_provider import MLX


def _report() -> dict:
    return {
        "ram_mb": 16384, "chip": "Apple M2 Unified GPU", "cpu_only": False,
        "tier": "pro", "cycles": 2, "fixture": "portrait", "compare_cpu": True,
        "results": [
            {
                "slot": slot, "cycle": i, "expected": MLX, "comparison": {"passed": True}, "memory_mb": [5000, 1300, 5000], "oom": 0, "last_fallback": None,
                "calls": [{"graph": slot, "provider": MLX, "first_kernel_calls": {MLX: 1}}],
            }
            for slot in apple_check.SLOTS for i in (1, 2)
        ],
        "after_unload_mb": [9200, 400, 5000], "errors": [],
    }


def test_device_report_distinguishes_hardware_and_scope() -> None:
    report = _report()
    assert apple_check.summarize(report)["device_check_passed"]
    report["tier"] = "ultra"
    assert apple_check.summarize(report)["limitations"] == ["below_target_memory"]
    report["ram_mb"] = 32768
    assert apple_check.summarize(report)["device_check_passed"]
    report.update(chip="Apple M1 (Virtual) Unified GPU", ram_mb=7168)
    failures = apple_check.summarize(report)["limitations"]
    assert "physical_m_series_unconfirmed" in failures and "below_target_memory" in failures
    report.update(chip="Apple M3", ram_mb=32768, cpu_only=True)
    assert "cpu_reference" in apple_check.summarize(report)["limitations"]
    report["cpu_only"] = False
    report["results"].pop()
    assert "incomplete_slot_coverage" in apple_check.summarize(report)["limitations"]


def test_device_report_catches_registration_without_dispatch_and_fallback() -> None:
    report = _report()
    for item in report["results"]:
        item["calls"][0]["first_kernel_calls"] = {CPU: 1}
    report["results"][0]["last_fallback"] = "CPU retry"
    report["results"][-1]["oom"] = 1
    found = apple_check.summarize(report)
    assert not found["device_check_passed"]
    assert "no_mlx_execution" in found["limitations"]
    assert "inference_error_or_fallback" in found["limitations"]


def test_check_rejects_an_output_next_to_weights_and_preserves_settings(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    saved = models / "ai_runtime_config.json"
    saved.write_text('{"tier_override": "lite"}')
    args = ["--models-dir", str(models), "--cpu-only", "--slot", "face_detector", "--output"]
    with pytest.raises(SystemExit):
        apple_check.main([*args, str(saved)])
    out = tmp_path / "report.json"
    assert apple_check.main([*args, str(out)]) == 1
    assert json.loads(out.read_text())["errors"]
    assert list(models.iterdir()) == [saved]
    assert saved.read_text() == '{"tier_override": "lite"}'


def test_samples_vary_without_user_images() -> None:
    a = apple_check.sample_image(0, 768)
    b = apple_check.sample_image(1, 768)
    assert max(a.shape) == 768 and a.shape == b.shape and a.shape[2] == 3
    assert a.dtype == np.uint8 and a.flags.c_contiguous and not np.array_equal(a, b)


def test_diagnostic_rejects_mlx_registration_without_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Fake:
        def __init__(self, path, sess_options, providers):
            self.profile = Path(sess_options.profile_file_prefix).with_suffix(".json")

        def disable_fallback(self):
            pass

        def get_providers(self):
            return [MLX, CPU]

        def get_inputs(self):
            return ["input"]

        def get_outputs(self):
            return ["output"]

        def run(self, outputs, feeds):
            return [feeds["input"]]

        def end_profiling(self):
            self.profile.write_text(json.dumps([{"cat": "Node", "args": {"provider": CPU}}]))
            return str(self.profile)

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        InferenceSession=Fake, SessionOptions=SimpleNamespace,
    ))
    monkeypatch.setattr(mlx_provider, "configure_mlx", lambda opts: None)
    session = mlx_provider.AppleSession(tmp_path / "model.onnx", profile=True)
    try:
        path = session._session.profile
        with pytest.raises(RuntimeError, match="no MLX kernel"):
            session.run(None, {"input": np.ones(1)})
    finally:
        session.close()
    assert not path.exists()


def test_replaced_weight_is_not_rewritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    path = tmp_path / "codeformer_fp16.onnx"
    path.write_bytes(b"catalog")
    expected = (7, hashlib.sha256(b"catalog").hexdigest())
    monkeypatch.setattr(mlx_provider, "_catalog_weights", lambda: {path.name: expected})
    mlx_provider._verify_weight(path)
    update = tmp_path / "replacement"
    update.write_bytes(b"unknown")
    update.replace(path)
    with pytest.raises(ValueError, match="original"):
        mlx_provider._verify_weight(path)


@pytest.mark.parametrize("slot", ["matte", "depth", "relight", "face_restore", "interactive_seg", "culling_iq"])
def test_output_tolerances_reject_broken_results(slot: str) -> None:
    value = np.array([0.0, 0.6, 0.8], np.float32)
    assert apple_check.compare_output(slot, value.copy(), value)["passed"]
    assert not apple_check.compare_output(slot, -value, value)["passed"]
    with pytest.raises(ValueError):
        apple_check.compare_output(slot, value * np.nan, value)


@pytest.mark.parametrize(
    ("name", "dims"),
    [("scunet_psnr.onnx", ["unk__0", "unk__1", "unk__2", "unk__3"]),
     ("nafnet_sidd_width64.onnx", ["batch", 3, "width", "height"])],
)
def test_apple_tile_binding_preserves_real_dimensions(
    name: str, dims: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[tuple[int, ...]] = []

    class Options:
        def __init__(self):
            self.sizes = {}

        def add_free_dimension_override_by_name(self, key, value):
            self.sizes[key] = value

    class Fake:
        def __init__(self, path, sess_options, providers):
            self.shape = tuple(sess_options.sizes.get(v, v) for v in dims)
            opened.append(self.shape)

        def disable_fallback(self):
            pass

        def get_providers(self):
            return [MLX, CPU]

        def get_inputs(self):
            return [SimpleNamespace(shape=self.shape)]

        def run(self, outputs, feeds):
            assert feeds["input"].shape == self.shape
            return [feeds["input"].copy()]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Fake, SessionOptions=Options))
    monkeypatch.setattr(mlx_provider, "configure_mlx", lambda opts: None)
    monkeypatch.setattr(mlx_provider, "_verify_weight", lambda p: None)
    session = mlx_provider.AppleSession(tmp_path / name)
    try:
        for h, w in [(256, 256), (256, 256), (192, 128), (256, 256)]:
            image = np.zeros((1, 3, h, w), dtype=np.float32)
            assert session.get_inputs()[0].shape == dims
            assert session.run(None, {"input": image})[0].shape == image.shape
        assert opened == [(1, 3, 256, 256), (1, 3, 192, 128), (1, 3, 256, 256)]
    finally:
        session.close()
