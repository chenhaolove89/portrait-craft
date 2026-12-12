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


def test_jpeg_high_quality_export_uses_444_no_chroma_subsampling(tmp_path: Path) -> None:
    pixels = np.zeros((32, 32, 3), dtype=np.float32)
    pixels[:, :16, 0] = 0.85
    pixels[:, 16:, 2] = 0.78
    output = tmp_path / "hq_444.jpg"
    save_working_image(WorkingImage(pixels), output, export_format="jpg", bit_depth=8, quality=95)

    data = output.read_bytes()
    pos = 2
    sampling: list[tuple[int, int, int]] = []
    while pos < len(data) - 1 and data[pos] == 0xFF:
        marker = data[pos + 1]
        pos += 2
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        length = int.from_bytes(data[pos : pos + 2], "big")
        if marker in (0xC0, 0xC2):
            count = data[pos + 7]
            for c in range(count):
                off = pos + 8 + c * 3
                sampling.append((data[off], data[off + 1] >> 4, data[off + 1] & 0xF))
            break
        pos += length
    assert sampling == [(1, 1, 1), (2, 1, 1), (3, 1, 1)]


def test_before_after_promo_preserves_16bit_precision() -> None:
    from portrait_craft.core.art_frame import build_before_after_promo

    ramp = np.linspace(0.2, 0.8, 512, dtype=np.float32)[None, :, None]
    before_arr = np.repeat(np.repeat(ramp, 240, axis=0), 3, axis=2)
    after_arr = np.clip(before_arr + 0.05, 0.0, 1.0)
    for layout in ("split_vertical", "side_by_side"):
        promo = build_before_after_promo(
            WorkingImage(before_arr),
            WorkingImage(after_arr),
            layout=layout,
        )
        u16 = np.rint(promo.rgb * 65535.0).astype(np.uint16)
        # Mid-band row avoids badges/footer and must preserve >256 distinct 16-bit steps
        mid_row = u16[120, :, 0]
        assert len(np.unique(mid_row)) > 300


def test_ten_bit_heic_loads_above_eight_bit_precision(tmp_path: Path) -> None:
    import pillow_heif

    ramp = np.linspace(0, 65535, 512, dtype=np.float32)[None, :, None]
    arr16 = np.rint(np.repeat(np.repeat(ramp, 32, axis=0), 3, axis=2)).astype(np.uint16)
    heic_path = tmp_path / "sample_10bit.heic"
    hf = pillow_heif.from_bytes(mode="RGB;16", size=(512, 32), data=arr16.tobytes())
    hf.save(heic_path, quality=-1)

    loaded = read_working_srgb(heic_path)
    u16 = np.rint(loaded.rgb * 65535.0).astype(np.uint16)
    assert len(np.unique(u16[16, :, 0])) > 300


def test_grain_is_scale_consistent_between_preview_and_4k_export() -> None:
    from portrait_craft.core.edit_settings import DetailAdjustments

    base_1440 = np.full((960, 1440, 3), 0.5, dtype=np.float32)
    base_3200 = np.full((2133, 3200, 3), 0.5, dtype=np.float32)
    settings = EditSettings(detail=DetailAdjustments(grain=0.4))

    def zero_matte(rgb: np.ndarray) -> np.ndarray:
        return np.zeros(rgb.shape[:2], dtype=np.float32)

    prev = apply_adjustments_float(base_1440, settings, zero_matte)
    full = apply_adjustments_float(base_3200, settings, zero_matte)
    full_down = np.asarray(
        Image.fromarray(np.rint(full * 255.0).astype(np.uint8)).resize((1440, 960), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    # After downsampling full-res export back to preview size, grain energy must stay close
    # instead of vanishing into sub-pixel noise.
    prev_std = float(np.std(prev[:, :, 0] - 0.5))
    down_std = float(np.std(full_down[:, :, 0] - 0.5))
    assert down_std > prev_std * 0.70


def test_raw_dng_extracts_normalized_exif_bytes_for_export(tmp_path: Path) -> None:
    from portrait_craft.core.precision import extract_source_exif

    dng = tmp_path / "portrait_raw.dng"
    tifffile.imwrite(
        dng,
        np.zeros((16, 16, 3), dtype=np.uint16),
        photometric="rgb",
        extratags=[(271, "s", 4, "SONY", False), (272, "s", 8, "ILCE-7M4", False)],
    )
    exif_bytes = extract_source_exif(dng)
    assert exif_bytes is not None
    parsed = Image.Exif()
    parsed.load(exif_bytes)
    assert parsed.get(271) == "SONY"
    assert parsed.get(272) == "ILCE-7M4"
    assert parsed.get(274) == 1


def test_color_match_preserves_sixteen_bit_gradients_without_banding() -> None:
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.core.pipeline_color_match import apply_color_match_to_working
    from portrait_craft.retouch.color_match import prepare_color_match

    # Build a smooth rich teal-to-gold gradient reference image
    t = np.linspace(0.0, 1.0, 64, dtype=np.float32)[:, None, None]
    ref_f = (1.0 - t) * np.array([22.0, 58.0, 86.0], dtype=np.float32) + t * np.array([238.0, 184.0, 126.0], dtype=np.float32)
    ref_arr = np.rint(np.repeat(ref_f, 64, axis=1)).astype(np.uint8)
    ref_img = Image.fromarray(ref_arr, mode="RGB")

    # Smooth 1024-level 16-bit tonal ramp
    ramp = np.linspace(0.08, 0.92, 1024, dtype=np.float32)[None, :, None]
    working = WorkingImage(np.repeat(np.repeat(ramp, 32, axis=0), 3, axis=2))

    for method in ("reinhard", "lut_3d"):
        prepared = prepare_color_match(
            ref_img,
            ColorMatchSettings(reference_path="ref.png", method=method, strength=0.85, protect_skin=False),
        )
        matched = apply_color_match_to_working(working, prepared)
        u16_row = np.rint(matched.rgb[16, :, 0] * 65535.0).astype(np.uint16)
        # Must preserve true >8-bit smoothness (>900 distinct 16-bit levels) with no 8-bit staircase spikes.
        assert len(np.unique(u16_row)) > 900
        diffs = np.diff(matched.rgb[16, :, 0])
        assert float(np.max(np.abs(diffs))) < 0.0035


def test_rgb_lab_float_roundtrip_preserves_full_16bit_precision() -> None:
    from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float

    ramp = np.linspace(0.0, 1.0, 4096, dtype=np.float32)[None, :, None]
    rgb = np.repeat(ramp, 3, axis=2)
    back = lab_to_rgb_float(rgb_to_lab_float(rgb))
    u16 = np.rint(np.clip(back[0, :, 0], 0.0, 1.0) * 65535.0).astype(np.uint16)
    # Must preserve all 4096/4096 distinct levels (OpenCV COLOR_RGB2LAB collapsed to 513).
    assert len(np.unique(u16)) == 4096
    assert float(np.max(np.abs(back - rgb))) < 5e-5


def test_relight_preserves_untouched_white_backdrops_and_16bit_shadows() -> None:
    from portrait_craft.core.edit_settings import RelightSettings
    from portrait_craft.retouch.relight import apply_low_frequency_relight

    # Background (matte=0) holds a pure white strip and a smooth 16-bit dark shadow ramp [0.0, 0.15].
    h, w = 64, 512
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:32, :, :] = 1.0  # Pure white studio backdrop
    ramp = np.linspace(0.0, 0.15, w, dtype=np.float32)[None, :, None]
    arr[32:, :, :] = np.repeat(np.repeat(ramp, 32, axis=0), 3, axis=2)

    matte = np.zeros((h, w), dtype=np.float32)
    matte[16:48, 224:288] = 1.0  # Centered subject only
    settings = RelightSettings(preset="studio_left", strength=75.0, preserve_background=100.0)
    out = apply_low_frequency_relight(arr, settings, subject_matte=matte)

    # Pure white background outside subject must stay 1.0 (not dimmed to 248/255!)
    assert float(np.min(out[:24, :120])) > 0.999
    # Dark shadow ramp outside subject must not suffer 6.4/255 LUT crush and must keep full 16-bit steps
    shadow_err = float(np.max(np.abs(out[48:, :120] - arr[48:, :120]))) * 255.0
    assert shadow_err < 0.05
    u16_shadow = np.rint(out[56, :120, 0] * 65535.0).astype(np.uint16)
    assert len(np.unique(u16_shadow)) == 120


def test_project_cover_thumbnail_applies_exif_orientation_and_embeds_icc(tmp_path: Path) -> None:
    from PIL import ExifTags

    from portrait_craft.core.projects import _generate_cover_thumbnail

    src = tmp_path / "portrait_orient6.jpg"
    cover = tmp_path / "cover.jpg"
    ex = Image.Exif()
    ex[ExifTags.Base.Orientation] = 6
    Image.new("RGB", (80, 40), (180, 120, 90)).save(src, format="JPEG", quality=95, exif=ex.tobytes())

    assert _generate_cover_thumbnail(src, cover)
    with Image.open(cover) as saved:
        # Orientation 6 rotates 80x40 -> 40x80 upright portrait
        assert saved.size == (40, 80)
        assert bool(saved.info.get("icc_profile"))
