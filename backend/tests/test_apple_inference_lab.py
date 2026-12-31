"""The targeted lab changes an inference argument only, never the reported hardware."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from portrait_craft.ai_runtime import apple_check
from portrait_craft.ai_runtime.coreml import CPU
from portrait_craft.ai_runtime.mlx_provider import MLX


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_inference_lab

    return apple_inference_lab


@pytest.mark.parametrize(("tier", "edge", "blocks"), [("pro", 384, 204), ("ultra", 512, 117)])
def test_lab_target_tiles_preserve_the_host_and_restore_defaults(monkeypatch, lab, tier, edge, blocks):
    seen = []

    def run(candidates, runner, *, providers, initial_tile_size):
        seen.append((providers, initial_tile_size))

    pool = SimpleNamespace(run_with_oom_guard=run, vram_budget_mb=4600)
    manager = SimpleNamespace(pool=pool, snapshot=SimpleNamespace(ram_total_mb=7168))
    suite = SimpleNamespace(manager=manager)

    filename, precision = ("scunet_psnr.onnx", "fp16") if tier == "pro" else ("nafnet_sidd_width64.onnx", "block")

    def photo(wrapper, image, slot, events, name):
        assert wrapper is suite and slot == "restore"
        pool.run_with_oom_guard([(SimpleNamespace(slot=slot), "path")], None, providers=[MLX, CPU], initial_tile_size=256)
        assert pool.vram_budget_mb == 4600 and manager.snapshot.ram_total_mb == 7168
        return {"input_shapes": [[1, 3, edge, edge]], "calls": blocks, "tile_precision": precision}

    monkeypatch.setattr(apple_check, "photo_sample", lambda: None)
    monkeypatch.setattr(apple_check, "_photo_result", photo)
    report = lab.target_photo(suite, tier, filename, [])
    assert report["host_tile_limit"] == 256 and seen == [([MLX, CPU], edge)]
    assert pool.run_with_oom_guard is run
    precision = "fp32"
    with pytest.raises(ValueError, match="denoiser precision"):
        lab.target_photo(suite, tier, filename, [])
    monkeypatch.setattr(apple_check, "_photo_result", lambda *args: {"input_shapes": [[1, 3, 256, 256]], "calls": 486})
    with pytest.raises(ValueError, match="target workload"):
        lab.target_photo(suite, tier, "test.onnx", [])
    assert pool.run_with_oom_guard is run


@pytest.mark.parametrize("tier", ["pro", "ultra"])
@pytest.mark.parametrize("slot", ["matte", "restore"])
def test_lab_matches_cpu_inputs_and_requires_kernel_evidence(lab, tier, slot, tmp_path, monkeypatch):
    stats = SimpleNamespace(oom_events=0, last_fallback_reason=None)
    suite = SimpleNamespace(manager=SimpleNamespace(pool=SimpleNamespace(status=lambda: stats)))
    events = []
    provider = CPU
    kernels = {}
    edge = lab.TILES[tier][0] if slot == "restore" else (1024 if tier == "pro" else 2048)
    expected = slot

    def exercise(s, image, slot, *, portrait):
        assert s is suite and slot == expected and portrait
        if slot == "restore":
            assert image.shape == (edge, edge, 3)
        events.append({"graph": "test", "provider": provider, "shapes": [[1, 3, edge, edge]], "first_kernel_calls": kernels})
        return image[:, :, 0].astype(np.float32) / 255

    monkeypatch.setattr(apple_check, "exercise", exercise)
    first = lab.measure_images(suite, tier, "test", events, "cpu", tmp_path, slot)
    assert len({row["input_sha256"] for row in first}) == (6 if slot == "restore" else 2)
    provider = MLX
    with pytest.raises(ValueError, match="provider"):
        lab.measure_images(suite, tier, "test", events, "default-1", tmp_path, slot)
    kernels = {MLX: 1}
    second = lab.measure_images(suite, tier, "test", events, "eager-1", tmp_path, slot)
    assert all(row["comparison"]["passed"] for row in second)
    assert [row["input_sha256"] for row in first] == [row["input_sha256"] for row in second]
    stats.oom_events = 1
    with pytest.raises(ValueError, match="memory"):
        lab.measure_images(suite, tier, "test", events, "eager-2", tmp_path, slot)
