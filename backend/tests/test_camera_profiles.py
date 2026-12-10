"""Tests for brand-calibrated linear RAW camera color profiles and rawpy integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from portrait_craft.adapters.camera_profiles import (
    CAMERA_PROFILES,
    apply_camera_color_profile_linear,
    detect_camera_brand,
    list_camera_color_profiles,
    resolve_camera_color_profile,
)
from portrait_craft.adapters.rawpy_decoder import (
    RawpyAdapter,
    linear_prophoto_to_working_srgb,
)


def test_all_camera_profile_matrices_preserve_neutral_gray() -> None:
    """Every 3x3 brand calibration matrix MUST sum to 1.0 per row and keep R==G==B achromatic."""
    assert len(CAMERA_PROFILES) >= 6
    ramp = np.linspace(0.0, 1.25, 64, dtype=np.float32)
    gray_img = np.stack([ramp, ramp, ramp], axis=-1)[None, :, :]  # (1, 64, 3)

    for pid, profile in CAMERA_PROFILES.items():
        mat = np.asarray(profile.color_matrix, dtype=np.float64)
        assert mat.shape == (3, 3), f"{pid} matrix shape invalid"
        row_sums = mat.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(3), atol=1e-6, err_msg=f"{pid} row sums != 1.0")

        out = apply_camera_color_profile_linear(gray_img, profile)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0
        # Exact achromatic preservation on neutral grays
        np.testing.assert_allclose(out[..., 0], out[..., 1], atol=1e-5, err_msg=f"{pid} R!=G on gray")
        np.testing.assert_allclose(out[..., 1], out[..., 2], atol=1e-5, err_msg=f"{pid} G!=B on gray")
        # Strictly non-decreasing monotonic tone response
        diffs = np.diff(out[0, :, 0])
        assert float(diffs.min()) >= -1e-6, f"{pid} tone curve non-monotonic"


@pytest.mark.parametrize(
    ("make", "model", "filename", "expected_brand", "expected_profile"),
    [
        ("SONY", "ILCE-7M4", "DSC0001.ARW", "sony", "sony_portrait"),
        (None, None, "DSC0102.arw", "sony", "sony_portrait"),
        ("Canon", "Canon EOS R5", "IMG_001.CR3", "canon", "canon_portrait"),
        ("NIKON CORPORATION", "NIKON Z 8", "DSC_9001.NEF", "nikon", "nikon_portrait"),
        ("FUJIFILM", "X-T5", "DSCF0123.RAF", "fujifilm", "fujifilm_portrait"),
        ("Panasonic", "DC-S5M2", "P10001.RW2", "panasonic", "panasonic_leica_portrait"),
        ("Leica Camera AG", "LEICA Q3", "L10001.DNG", "panasonic", "panasonic_leica_portrait"),
        ("UnknownBrand", "DemoCam", "SAMPLE.DNG", "generic", "generic_portrait"),
    ],
)
def test_detect_and_resolve_camera_profiles(
    make: str | None,
    model: str | None,
    filename: str,
    expected_brand: str,
    expected_profile: str,
) -> None:
    raw_path = Path(filename)
    assert detect_camera_brand(make=make, model=model, raw_path=raw_path) == expected_brand
    prof = resolve_camera_color_profile("auto", make=make, model=model, raw_path=raw_path)
    assert prof is not None
    assert prof.profile_id == expected_profile


def test_profile_modes_linear_neutral_and_standard() -> None:
    assert resolve_camera_color_profile("linear_neutral", make="SONY", model="ILCE-7RM5") is None
    std = resolve_camera_color_profile("camera_standard", make="SONY", model="ILCE-7RM5")
    assert std is not None
    assert std.profile_id == "camera_standard"
    assert "sony_portrait" in list_camera_color_profiles()
    assert "canon_portrait" in list_camera_color_profiles()


def test_sony_profile_tames_libraw_yellow_green_skin_cast() -> None:
    """Sony profile should reduce green-to-red ratio on LibRaw greenish skin samples."""
    # Simulated linear sRGB skin patch with slight LibRaw greenish cast
    skin = np.full((32, 32, 3), [0.34, 0.25, 0.16], dtype=np.float32)
    neutral_out = apply_camera_color_profile_linear(skin, None)
    sony_out = apply_camera_color_profile_linear(skin, CAMERA_PROFILES["sony_portrait"])

    neutral_rg = float(neutral_out[0, 0, 0] / neutral_out[0, 0, 1])
    sony_rg = float(sony_out[0, 0, 0] / sony_out[0, 0, 1])
    assert sony_rg > neutral_rg
    # Midtone exposure lift should brighten slightly vs flat linear without clipping
    assert float(sony_out.mean()) > float(neutral_out.mean())
    assert float(sony_out.max()) < 0.95


def test_highlight_headroom_protection_on_high_key_raw() -> None:
    """High-key bright scenes must auto-attenuate base EV lift and roll highlights smoothly."""
    bright = np.full((32, 32, 3), [0.90, 0.86, 0.82], dtype=np.float32)
    out = apply_camera_color_profile_linear(bright, CAMERA_PROFILES["canon_portrait"])
    assert float(out.max()) < 1.0
    # Highlight desaturation keeps bright speculars from turning overly saturated orange
    in_chroma = float(bright[0, 0, 0] - bright[0, 0, 2])
    out_chroma = float(out[0, 0, 0] - out[0, 0, 2])
    assert out_chroma <= in_chroma + 0.03


def test_linear_prophoto_to_working_srgb_accepts_camera_profile() -> None:
    lin = np.full((16, 16, 3), [0.28, 0.21, 0.14], dtype=np.float32)
    plain = linear_prophoto_to_working_srgb(lin)
    styled = linear_prophoto_to_working_srgb(lin, camera_profile=CAMERA_PROFILES["fujifilm_portrait"])
    assert styled.rgb.shape == plain.rgb.shape
    assert styled.rgb.dtype == np.float32
    assert float(np.abs(styled.rgb - plain.rgb).mean()) > 0.01


def test_rawpy_adapter_decode_applies_brand_profile_and_doctor_reports_profiles(tmp_path: Path) -> None:
    raw_file = tmp_path / "PORTRAIT_TEST.ARW"
    raw_file.write_bytes(b"FAKE_ARW_HEADER")

    fake_16bit = np.full((24, 24, 3), [22000, 17500, 12000], dtype=np.uint16)

    class _FakeRawCtx:
        def __enter__(self) -> _FakeRawCtx:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

        def postprocess(self, **_kwargs: object) -> np.ndarray:
            return fake_16bit

    fake_rawpy = SimpleNamespace(
        __version__="0.24.0",
        libraw_version=(0, 21, 2),
        ColorSpace=SimpleNamespace(ProPhoto=4),
        HighlightMode=SimpleNamespace(Clip=0, Ignore=1, Blend=2, ReconstructDefault=5),
        imread=lambda _fh: _FakeRawCtx(),
    )

    adapter = RawpyAdapter()
    with patch("portrait_craft.adapters.rawpy_decoder._import_rawpy", return_value=fake_rawpy):
        auto_img = adapter.decode_to_working_srgb(raw_file, camera_profile="auto")
        neutral_img = adapter.decode_to_working_srgb(raw_file, camera_profile="linear_neutral")

        assert auto_img.rgb.shape == (24, 24, 3)
        assert float(np.abs(auto_img.rgb - neutral_img.rgb).mean()) > 0.01

        import asyncio

        info = asyncio.run(adapter.doctor())
        assert info["available"] is True
        assert "sony_portrait" in info["camera_profiles"]
