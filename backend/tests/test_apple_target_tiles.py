"""The packaged tile experiment is separate from normal device acceptance."""

from types import SimpleNamespace

import pytest

from portrait_craft.ai_runtime import apple_check as check
from portrait_craft.ai_runtime.coreml import CPU
from portrait_craft.ai_runtime.mlx_provider import MLX
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite


@pytest.mark.parametrize("tier,edge,graph,precision,count", [
    ("pro", 384, "scunet_psnr.onnx", "fp16", 6),
    ("pro_max", 512, "nafnet_sidd_width64.onnx", "block", 4),
    ("ultra", 512, "nafnet_sidd_width64.onnx", "block", 4),
])
def test_larger_tile_preserves_real_memory_and_requires_every_call(tier, edge, graph, precision, count):
    manager = SimpleNamespace(snapshot=SimpleNamespace(ram_total_mb=7168))
    normal = HeavyAIVisionSuite(manager)
    lab = check._TargetTileSuite(manager, tier)
    assert normal._apple_restore_limit(manager.snapshot.ram_total_mb) == 256
    assert lab._apple_restore_limit(manager.snapshot.ram_total_mb) == edge
    assert normal._apple_restore_limit(check._required_ram(tier)) == edge
    assert manager.snapshot.ram_total_mb == 7168
    event = {
        "graph": graph, "provider": MLX, "tile_precision": precision,
        "first_kernel_calls": {MLX: 1}, "shapes": [[1, 3, edge, edge]],
    }
    batch = [event] * count
    check._check_target_tiles(tier, batch)
    with pytest.raises(ValueError):
        check._check_target_tiles(tier, batch[:-1])
    for bad in (
        {"graph": "other.onnx"}, {"provider": CPU}, {"tile_precision": "fp32"},
        {"precision_fallback": "retry"}, {"shapes": [[1, 3, 256, 256]]}, {"first_kernel_calls": {CPU: 1}},
    ):
        with pytest.raises(ValueError):
            check._check_target_tiles(tier, [*batch[:-1], {**event, **bad}])


@pytest.mark.parametrize("tier,edge,graph,precision,count", [
    ("pro", 384, "scunet_psnr.onnx", "fp16", 204),
    ("pro_max", 512, "nafnet_sidd_width64.onnx", "block", 117),
    ("ultra", 512, "nafnet_sidd_width64.onnx", "block", 117),
])
def test_target_photo_checks_route_grid_cache_and_local_color(tier, edge, graph, precision, count):
    row = {
        "slot": "restore", "graph": graph, "provider": MLX, "tile_precision": precision, "calls": count,
        "shape": [6000, 4000, 3], "input_shapes": [[1, 3, edge, edge]], "first_kernel_calls": {MLX: 1},
        "total_ms": 125000.5, "cache_equal": True, "cache_ms": 450.0, "memory_mb": (3400, 2010, 5678),
        "worst_patch_mae": 0.04, "worst_channel_mae_15px": 0.06,
    }
    check._check_target_photo(tier, row)
    maximum = count if tier == "pro" else count * 2
    check._check_target_photo(tier, {**row, "calls": maximum, "memory_mb": list(row["memory_mb"])})
    for bad in (
        {"slot": "depth"}, {"graph": "other.onnx"}, {"provider": CPU}, {"tile_precision": "fp32"},
        {"precision_fallback": "retry"}, {"input_shapes": [[1, 3, 256, 256]]}, {"shape": [4000, 6000, 3]},
        {"first_kernel_calls": {CPU: 1}}, {"first_kernel_calls": {MLX: True}}, {"first_kernel_calls": {MLX: 2}},
        {"calls": count - 1}, {"calls": maximum + 1}, {"calls": float(count)}, {"calls": str(count)},
        {"cache_equal": False}, {"cache_equal": "True"}, {"cache_ms": float("inf")}, {"total_ms": 0},
        {"memory_mb": None}, {"memory_mb": [100, 200, 100]}, {"memory_mb": [100, 200]},
        {"worst_patch_mae": 0.041}, {"worst_channel_mae_15px": 0.061}, {"worst_patch_mae": float("nan")},
        {"worst_channel_mae_15px": False}, {"worst_patch_mae": -0.001},
    ):
        with pytest.raises(ValueError, match="24 MP"):
            check._check_target_photo(tier, {**row, **bad})


@pytest.mark.parametrize("other", [
    ["--device-check"], ["--slot", "restore"], ["--large-photo"], ["--noise-sigma", "20"],
    ["--save-samples"], ["--cpu-only"], ["--cycles", "1"], ["--edge", "512"],
])
def test_target_tile_diagnostic_cannot_masquerade_as_another_check(tmp_path, other, capsys):
    with pytest.raises(SystemExit) as error:
        check.main(["--target-tiles", "--output", str(tmp_path / "trial.json"), *other])
    assert error.value.code == 2
    assert "Use --target-tiles separately" in capsys.readouterr().err
    assert not (tmp_path / "trial.json").exists()
