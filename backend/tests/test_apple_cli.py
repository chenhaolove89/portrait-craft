"""Apple Silicon discovery, hardware plans and the opt-in Metal runtime."""

from __future__ import annotations

import platform
import struct
from pathlib import Path

import pytest

from portrait_craft.ai_runtime import apple_cli, llamacpp_runner, sdcpp_runner
from portrait_craft.ai_runtime.hardware import GPUDeviceInfo


def _mach(minimum: int = 14, *, cpu: int = 0x0100000C) -> bytes:
    header = struct.pack("<8I", 0xFEEDFACF, cpu, 0, 2, 1, 24, 0, 0)
    return header + struct.pack("<6I", 0x32, 24, 1, minimum << 16, 0, 0)


def test_apple_tools_only_select_compatible_executables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "mac_ver", lambda: ("14.6.2", (), "arm64"))
    monkeypatch.setattr(sdcpp_runner, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(llamacpp_runner, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(llamacpp_runner.shutil, "which", lambda _: None)
    monkeypatch.delenv("PORTRAIT_CRAFT_LLAMACPP_BIN", raising=False)
    metal = tmp_path / "runtime/metal"
    cuda = tmp_path / "runtime/cuda"
    metal.mkdir(parents=True)
    cuda.mkdir()
    for name in ("sd-cli", "llama-server"):
        (cuda / f"{name}.exe").write_bytes(b"MZ")
        (tmp_path / f"{name}.exe").write_bytes(b"MZ")
        (metal / name).write_bytes(_mach(26))
        (metal / name).chmod(0o755)
        (tmp_path / name).write_bytes(_mach(cpu=0x01000007))
        (tmp_path / name).chmod(0o755)
    assert sdcpp_runner.resolve_sdcpp_binary(tmp_path) is None
    assert llamacpp_runner.discover_llama_server_binary(tmp_path) is None
    (metal / "sd-cli").write_bytes(_mach())
    universal_header = struct.pack(">7I", 0xCAFEBABE, 1, 0x0100000C, 0, 28, len(_mach()), 0)
    (metal / "llama-server").write_bytes(universal_header + _mach())
    assert sdcpp_runner.resolve_sdcpp_binary(tmp_path) == metal / "sd-cli"
    assert llamacpp_runner.discover_llama_server_binary(tmp_path) == metal / "llama-server"
    (metal / "sd-cli").write_bytes(_mach()[:24])
    assert not apple_cli.compatible_apple_cli(metal / "sd-cli")


def test_seedvr_metal_uses_the_pinned_program_and_original_windows_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    from portrait_craft.ai_runtime.personal_catalog import load_personal_catalog

    monkeypatch.setattr(sdcpp_runner, "is_apple_silicon", lambda: True)
    metal = tmp_path / "runtime/metal"
    metal.mkdir(parents=True)
    cli = metal / "sd-cli"
    cli.write_bytes(_mach())
    monkeypatch.setattr(sdcpp_runner, "resolve_sdcpp_binary", lambda *_: cli)
    spec = load_personal_catalog().get("seedvr2-3b-q4")
    assert spec and spec.sdcpp_recipe
    for weight in spec.sdcpp_recipe.weights:
        path = tmp_path / weight.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"weight")
    graph = metal / sdcpp_runner._SEEDVR_METAL_GRAPH
    graph.write_bytes(b"unrecognized graph")
    assert not sdcpp_runner.inspect_recipe_readiness(tmp_path, tmp_path, spec).ready
    runner = sdcpp_runner.SdCppRunner(tmp_path)
    options = {"ref_images": [tmp_path / "照片 one=x.png"], "output_path": tmp_path / "重建.png"}
    with pytest.raises(ValueError, match="SeedVR2"):
        runner.build_command(spec, **options)
    monkeypatch.setattr(sdcpp_runner, "_SEEDVR_METAL_SHA256", hashlib.sha256(b"graph").hexdigest())
    graph.write_bytes(b"graph")
    # The old Windows GGUF still cannot satisfy the program with a valid CLI and graph.
    state = sdcpp_runner.inspect_recipe_readiness(tmp_path, tmp_path, spec)
    assert state.weights_ready and not state.runtime_ready and not state.ready
    with pytest.raises(ValueError, match="SeedVR2"):
        runner.build_command(spec, **options)
    lab = spec.model_copy(deep=True)
    assert lab.sdcpp_recipe
    for weight in lab.sdcpp_recipe.weights:
        weight.relative_path = f"seedvr2/{weight.role}.safetensors"
        weight.sha256 = hashlib.sha256(b"sample").hexdigest()
        (tmp_path / weight.relative_path).write_bytes(b"sample")
    cmd, plan = runner.build_command(lab, **options)
    assert plan.backend == "metal" and cmd[1:5] == ["-M", "dgl", "--script", str(graph)]
    assert f"input_path={options['ref_images'][0]}" in cmd and "factor=2" in cmd
    assert "--params-backend" in cmd and "--max-ram" in cmd and "--vae-tiling" in cmd
    assert "--diffusion-model" not in cmd and "vid_upscale" not in cmd
    monkeypatch.setattr(sdcpp_runner, "is_apple_silicon", lambda: False)
    assert sdcpp_runner.inspect_recipe_readiness(tmp_path, tmp_path, spec).ready
    old, _ = runner.build_command(spec, **options)
    assert old[1:3] == ["-M", "vid_upscale"] and "--diffusion-model" in old and "--dgl-arg" not in old


def test_apple_ignores_incompatible_installed_seedvr_gguf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from portrait_craft.ai_runtime.hardware import HardwareProfiler
    from portrait_craft.ai_runtime.manager import ModelManager

    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        gpu_probe=lambda *_: GPUDeviceInfo(vendor="apple", backend="coreml", vram_total_mb=20000),
        ort_probe=lambda: (True, "1.32.0", ["CoreMLExecutionProvider", "CPUExecutionProvider"]),
    )
    manager = ModelManager(models_dir=tmp_path / "models", cache_dir=tmp_path / "cache", profiler=profiler)
    model = "seedvr2-3b-q4km"
    monkeypatch.setattr(manager, "installed_path", lambda mid: tmp_path / mid if mid == model else None)
    assert manager.is_installed(model)
    assert not manager.resolve_slot_candidates("restore", runtime="sdcpp_gguf")
    assert manager.active_slot_states()["restore"]["active_model_id"] is None


@pytest.mark.parametrize(("tier", "mb"), [("pro", 10649), ("ultra", 21299), ("ultra", 8192)])
def test_metal_budget_leaves_room_for_editor(tier: str, mb: int) -> None:
    plan = sdcpp_runner.build_hardware_plan(
        GPUDeviceInfo(vendor="apple", backend="coreml", vram_total_mb=mb), tier,
    )
    assert plan.backend == "metal" and plan.vae_tiling and plan.use_mmap
    assert plan.params_backend == "disk" and plan.attention_arg == "auto"
    assert (float(plan.max_ram) + float(plan.max_vram)) * 1024 <= mb + 10
