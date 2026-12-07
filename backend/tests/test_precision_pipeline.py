"""High-depth working-image, export codec, and RAW pipeline regression tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings
from portrait_craft.core.models import ComputeMode, FaceDetectionSummary, RetouchStrengths
from portrait_craft.core.precision import (
    WorkingImage,
    read_working_srgb,
    save_working_image,
)
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.adjustments import apply_adjustments_float
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


class _NoFaces(FaceAnalyzer):
    name = "high-depth-no-faces"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return []


class _SyntheticRawDeveloper:
    async def develop_to_tiff(self, raw_path: Path, output_tiff_path: Path, **kwargs: object) -> Path:
        assert raw_path.suffix == ".arw"
        pixels = np.arange(29 * 37 * 3, dtype=np.uint32).reshape(29, 37, 3)
        pixels = (pixels * 257 + np.arange(29 * 37 * 3, dtype=np.uint32).reshape(29, 37, 3) % 257)
        tifffile.imwrite(
            output_tiff_path,
            pixels.astype(np.uint16),
            photometric="rgb",
            metadata=None,
            extratags=[(34675, "B", len(SRGB_ICC), SRGB_ICC, False)],
        )
        return output_tiff_path


def _provider() -> LocalComputeProvider:
    return LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer())


def test_sixteen_bit_tiff_and_png_round_trip_with_icc(tmp_path: Path) -> None:
    pixels = np.arange(29 * 37 * 3, dtype=np.uint32).reshape(29, 37, 3)
    pixels = (pixels * 257 + np.arange(29 * 37 * 3, dtype=np.uint32).reshape(29, 37, 3) % 257)
    expected = pixels.astype(np.uint16)
    source = tmp_path / "working.tiff"
    tifffile.imwrite(
        source, expected, photometric="rgb", metadata=None,
        extratags=[(34675, "B", len(SRGB_ICC), SRGB_ICC, False)],
    )

    working = read_working_srgb(source)
    np.testing.assert_array_equal(np.rint(working.rgb * 65535), expected)

    exported = tmp_path / "working.png"
    save_working_image(working, exported, export_format="png", bit_depth=16)
    actual = cv2.imdecode(np.fromfile(exported, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert actual.dtype == np.uint16
    np.testing.assert_array_equal(cv2.cvtColor(actual, cv2.COLOR_BGR2RGB), expected)
    with Image.open(exported) as image:
        assert image.info["icc_profile"] == SRGB_ICC


def test_float_adjustments_do_not_collapse_to_eight_bit_levels() -> None:
    pixels = np.arange(16 * 16 * 3, dtype=np.uint16).reshape(16, 16, 3) * 257 + 37
    image = WorkingImage(pixels.astype(np.float32) / 65535)
    adjusted = apply_adjustments_float(
        image.rgb,
        EditSettings(color=ColorAdjustments(exposure=0.12)),
        lambda rgb: np.ones(rgb.shape[:2], dtype=np.float32),
    )
    quantized = np.rint(adjusted * 65535).astype(np.uint16)
    assert adjusted.dtype == np.float32
    assert np.count_nonzero(quantized % 257) > 256


async def test_raw_to_sixteen_bit_tiff_preserves_unchanged_samples(tmp_path: Path) -> None:
    source = tmp_path / "source.arw"
    source.write_bytes(b"synthetic raw placeholder; decoder is explicitly stubbed")
    original = source.read_bytes()
    output = tmp_path / "output"
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[output],
        darktable=_SyntheticRawDeveloper(),
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=_provider(),
    )
    preset = get_preset("child_safe").model_copy(
        update={
            "strengths": RetouchStrengths(
                skin_smoothing=0, blemish_removal=0, under_eye_cleanup=0,
                dodge_burn=0, warmth_shift=0, highlight_recovery=0, shadow_lift=0,
            ),
            "export_format": "tiff",
            "export_bit_depth": 16,
            "tiff_compression": "deflate",
            "create_psd": False,
            "create_proof": False,
        }
    )

    result = await container.pipeline.process_image(source, output, preset, ComputeMode.LOCAL)

    assert result.status == "succeeded"
    assert result.output_export_path.endswith(".tiff")
    exported = Path(result.output_export_path)
    actual = tifffile.imread(exported)
    expected = tifffile.imread(Path(result.intermediate_tiff_path))
    assert actual.dtype == np.uint16
    np.testing.assert_array_equal(actual, expected)
    with tifffile.TiffFile(exported) as tiff:
        assert tiff.pages[0].tags[34675].value == SRGB_ICC
        assert tiff.pages[0].compression.value in {8, 32946}
    assert source.read_bytes() == original


def test_local_float_grade_and_precision_retouch_api(tmp_path: Path) -> None:
    provider = _provider()
    pixels = np.arange(12 * 12 * 3, dtype=np.uint16).reshape(12, 12, 3) * 257 + 91
    image = WorkingImage(pixels.astype(np.float32) / 65535)
    preset = get_preset("natural_family")
    retouched, _ = provider.retouch_precision(image, preset, FaceDetectionSummary())
    graded = provider.color_grade_precision(retouched, preset)
    assert graded.rgb.dtype == np.float32
    assert np.count_nonzero(np.rint(graded.rgb * 65535).astype(np.uint16) % 257) > 100


def test_float_and_legacy_adjustments_stay_visually_equivalent() -> None:
    from portrait_craft.core.edit_settings import DetailAdjustments
    from portrait_craft.retouch.adjustments import apply_adjustments

    pixels = (np.arange(47 * 31 * 3).reshape(31, 47, 3) * 19 % 256).astype(np.uint8)
    image = Image.fromarray(pixels)
    settings = EditSettings(
        color=ColorAdjustments(
            exposure=0.12,
            saturation=0.1,
            hsl={"blue": {"hue": 8, "saturation": 0.1}},
        ),
        detail=DetailAdjustments(clarity=0.1, sharpening=0.08),
    )
    def matte(rgb: np.ndarray) -> np.ndarray:
        return np.zeros(rgb.shape[:2], dtype=np.float32)
    legacy = np.asarray(apply_adjustments(image, settings, matte), dtype=np.float32)
    floating = np.rint(apply_adjustments_float(pixels.astype(np.float32) / 255, settings, matte) * 255)
    # Legacy Lab->RGB and HSL stages each quantize once; floating-point keeps
    # those fractions until delivery, so differences are bounded 8-bit levels.
    assert float(np.mean(np.abs(legacy - floating))) < 0.5
    assert float(np.max(np.abs(legacy - floating))) <= 2.0


def test_float_vivid_grade_matches_legacy_eight_bit_look() -> None:
    from portrait_craft.retouch.look import apply_vivid_grade, apply_vivid_grade_float

    pixels = (np.arange(37 * 29 * 3).reshape(29, 37, 3) * 23 % 256).astype(np.uint8)
    matte = np.linspace(0, 1, 29 * 37, dtype=np.float32).reshape(29, 37)
    legacy = apply_vivid_grade(pixels, matte).astype(np.float32)
    floating = np.rint(apply_vivid_grade_float(pixels.astype(np.float32) / 255, matte) * 255)
    assert float(np.mean(np.abs(legacy - floating))) < 0.15
    assert float(np.max(np.abs(legacy - floating))) <= 2.0


def test_all_tiff_compressions_are_available(tmp_path: Path) -> None:
    image = WorkingImage(
        (np.arange(16 * 16 * 3, dtype=np.uint16).reshape(16, 16, 3) * 257).astype(np.float32) / 65535
    )
    for compression, expected_tag in (("none", 1), ("lzw", 5), ("deflate", 32946)):
        output = tmp_path / f"{compression}.tiff"
        save_working_image(image, output, export_format="tiff", bit_depth=16, compression=compression)
        with tifffile.TiffFile(output) as tiff:
            assert tiff.pages[0].compression.value in ({expected_tag, 8} if compression == "deflate" else {expected_tag})
        np.testing.assert_array_equal(tifffile.imread(output), np.rint(image.rgb * 65535))
