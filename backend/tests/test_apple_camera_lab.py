"""Verify camera-format test fixtures and rejection of malformed deliveries."""

from pathlib import Path

import numpy as np
import pytest
import tifffile


@pytest.fixture
def camera(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_camera_lab

    return apple_camera_lab


@pytest.mark.parametrize("index", (0, 1, 2))
def test_camera_to_p3_roundtrip(camera, index, tmp_path):
    from portrait_craft.core.precision import save_working_image

    path = tmp_path / list(camera.CASES)[index]
    row, expected = camera._fixture(path, edge=960)
    assert row["size"] == [720, 960] and expected.shape == (960, 720, 3)
    assert row["bits"] == (10, 16, 12)[index] and row["decoded_levels"] > 256
    if index == 2:
        source = camera.RawpyAdapter().decode_to_working_srgb(path)
    else:
        source = camera.read_working_srgb(path)
    target = tmp_path / "result.tiff"
    save_working_image(source, target, export_format="tiff", compression="deflate",
                       bit_depth=16, export_color_space="display_p3")
    data, rgb = camera._inspect_tiff(target, row["size"], expected)
    assert data["passed"] and data["decoded_levels"] > 256
    assert data["littlecms_error"]["mae"] < 1 and data["preview_error"]["mae"] < 0.1
    assert rgb.shape == expected.shape
    assert camera._sha(path) == row["file_sha256"]
    if index == 0:
        rejected, _ = camera._inspect_tiff(target, row["size"], 255 - expected)
        assert not rejected["passed"]


@pytest.mark.parametrize("fault", ("precision", "profile", "orientation", "size", "quantization"))
def test_delivery_requires_color_orientation_depth_and_native_pixels(camera, tmp_path, fault):
    path = tmp_path / "wrong.tiff"
    profile = camera.DISPLAY_P3_ICC
    data = np.arange(256 * 256 * 3, dtype=np.uint16).reshape(256, 256, 3)
    if fault == "precision":
        data = data.astype(np.uint8)
    if fault == "quantization":
        data = (data // 257) * 257
    tags = [(34675, "B", len(profile), profile, False)] if fault != "profile" else []
    if fault == "orientation":
        tags.append((274, "H", 1, 6, False))
    tifffile.imwrite(path, data, photometric="rgb", compression="deflate", metadata=None, extratags=tags)
    with pytest.raises(ValueError):
        camera._inspect_tiff(path, [256 if fault != "size" else 255, 256], np.zeros(data.shape, np.uint8))


def test_dng_rejects_a_partial_bayer_cell(camera, tmp_path):
    with pytest.raises(ValueError, match="even Bayer"):
        camera._write_dng(tmp_path / "incomplete.dng", np.zeros((255, 512, 3), np.uint8))
