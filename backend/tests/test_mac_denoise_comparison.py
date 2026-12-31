"""A full-resolution comparison must identify both engines and all four executions."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def photo_lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import compare_mac_denoise

    return compare_mac_denoise


@pytest.mark.parametrize("case", ["pro-384", "ultra-256", "ultra-512", "ultra-512-small-cache"])
def test_full_photo_comparison_controls(photo_lab, case):
    tier, edge, grid, cache = photo_lab.CASES[case]
    rows = []
    for trial in ("a1", "b1", "b2", "a2"):
        row = {
            "trial": trial, "model": tier, "input_sha256": "1" * 64, "chip": "Apple M1 (Virtual)",
            "ram_mb": 7168, "platform": "macOS-15.8.3-arm64", "hardware_model": "VirtualMac2,1",
            "build": {"revision": trial[0] * 40}, "tier": tier, "device_check_passed": False,
            "mlx_cache_bytes": cache << 20, "cache_reset": cache == 512, "output_sha256": trial[0] * 64,
            "photo": {
                "calls": grid + 2, "first_kernel_calls": {"MLXExecutionProvider": 1}, "input_shapes": [[1, 3, edge, edge]],
                "total_ms": 1000, "cache_equal": True,
            },
        }
        if trial.startswith("b"):
            row["photo"]["tile_precision"] = "fp16" if tier == "pro" else "block"
        rows.append(row)

    def validate(group):
        photo_lab._validate(group, case, "a" * 40, "b" * 40)

    validate(rows)
    for bad_order in (rows[:3], rows[::-1], [rows[i] for i in (0, 3, 1, 2)]):
        with pytest.raises(ValueError):
            validate(bad_order)
    with pytest.raises(ValueError):
        photo_lab._validate(rows, case, "a" * 40, "a" * 40)
    mutations = [
        ("build", {"revision": "a" * 40}), ("mlx_cache_bytes", 0), ("model", "other"),
        ("input_sha256", "0" * 64), ("output_sha256", "c" * 64), ("ram_mb", 32768), ("device_check_passed", True),
        ("photo.tile_precision", "fp32"), ("photo.calls", grid), ("photo.first_kernel_calls", {}),
        ("photo.input_shapes", [[1, 3, 128, 128]]), ("photo.cache_equal", False), ("photo.total_ms", 0),
    ]
    if cache == 512:
        mutations.append(("cache_reset", False))
    for field, value in mutations:
        corrupt = deepcopy(rows)
        target = corrupt[1]["photo"] if field.startswith("photo.") else corrupt[1]
        target[field.split(".")[-1]] = value
        with pytest.raises(ValueError):
            validate(corrupt)
