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
