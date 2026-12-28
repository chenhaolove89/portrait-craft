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


@pytest.mark.parametrize(("tier", "mb"), [("pro", 10649), ("ultra", 21299), ("ultra", 8192)])
def test_metal_budget_leaves_room_for_editor(tier: str, mb: int) -> None:
    plan = sdcpp_runner.build_hardware_plan(
        GPUDeviceInfo(vendor="apple", backend="coreml", vram_total_mb=mb), tier,
    )
    assert plan.backend == "metal" and plan.vae_tiling and plan.use_mmap
    assert plan.params_backend == "disk" and plan.attention_arg == "auto"
    assert (float(plan.max_ram) + float(plan.max_vram)) * 1024 <= mb + 10
