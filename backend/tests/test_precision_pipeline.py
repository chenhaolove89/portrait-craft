"""High-depth working-image, export codec, and RAW pipeline regression tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings
from portrait_craft.core.models import ComputeMode, FaceDetectionSummary, RetouchStrengths
from portrait_craft.core.precision import (
    WorkingImage,
    analysis_rgb8,
    read_working_srgb,
    save_working_image,
)
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.adjustments import apply_adjustments_float, apply_vignette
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


def test_float_composite_keeps_sub_byte_residuals_across_strip_boundaries() -> None:
    rng = np.random.default_rng(1742)
    h, w = 679, 809
    # Non-contiguous input and changes on both sides of a strip boundary.
    frame = WorkingImage(rng.random((h, w, 3), dtype=np.float32)[:, ::-1])
    original = frame.rgb.copy()
    pixels = np.rint(original * 255).astype(np.uint8)
    before = frame.to_image()
    np.testing.assert_array_equal(np.asarray(before), pixels)
    modified = pixels.copy()
    modified[623:659, 101:478] = 255 - modified[623:659, 101:478]
    after = Image.fromarray(modified).convert("RGBA")
    a = pixels.astype(np.float32) / 255.0
    b = modified.astype(np.float32) / 255.0
    expected = np.clip(original + (b - a), 0.0, 1.0)
    np.testing.assert_array_equal(WorkingImage.from_image(after).rgb, b)
    result = frame.apply_8bit_edit(before, after)
    np.testing.assert_array_equal(result.rgb, expected)
    np.testing.assert_array_equal(frame.rgb, original)
    assert not np.shares_memory(frame.rgb, result.rgb)


def test_strip_export_preserves_16bit_profile_values_and_png_metadata(tmp_path: Path) -> None:
    from portrait_craft.core.precision import _srgb_to_adobe_rgb, _srgb_to_display_p3

    rng = np.random.default_rng(6833)
    raw = rng.random((725, 751, 3), dtype=np.float32)
    raw[0] = (0.0, 0.5, 1.0)
    image = WorkingImage(raw.copy())
    exif = Image.Exif()
    exif[315] = "Studio"
    for space, convert in (
        ("srgb", lambda x: x), ("display_p3", _srgb_to_display_p3), ("adobe_rgb", _srgb_to_adobe_rgb),
    ):
        path = tmp_path / f"{space}.png"
        save_working_image(
            image, path, export_format="png", bit_depth=16,
            export_color_space=space, exif_bytes=exif.tobytes(),
        )
        expected = np.rint(np.clip(convert(raw), 0, 1) * 65535).astype(np.uint16)
        decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(decoded[..., ::-1], expected)
        with Image.open(path) as png:
            assert png.info["icc_profile"]
            assert png.getexif()[315] == "Studio"
        np.testing.assert_array_equal(image.rgb, raw)


def test_analysis_pixels_match_rounding_in_strided_crops_and_are_reused() -> None:
    src = np.random.default_rng(29).random((541, 2132, 3), dtype=np.float32)[:, ::2]
    # Exercise ties to even and the boundary between two quantization strips.
    src[479:481, :256] = np.clip((np.arange(256, dtype=np.float32)[:, None] + 0.5) / 255, 0, 1)
    orig = src.copy()
    expected = np.rint(src * 255).astype(np.uint8)
    np.testing.assert_array_equal(analysis_rgb8(src), expected)
    assert analysis_rgb8(expected) is expected
    seen = []

    def mask(rgb):
        seen.append(rgb)
        return np.ones(rgb.shape[:2], dtype=np.float32)

    subject = ColorAdjustments(exposure=0.1)
    adjusted = apply_adjustments_float(
        src, EditSettings(subject=subject, clothing=subject), mask, clothing_matte=mask,
    )
    assert len(seen) == 2 and seen[0] is seen[1]
    np.testing.assert_array_equal(seen[0], expected)
    np.testing.assert_array_equal(src, orig)
    assert adjusted.dtype == np.float32 and not np.shares_memory(src, adjusted)


@pytest.mark.parametrize("amount", [-75.0, 65.0])
@pytest.mark.parametrize("floating", [False, True])
def test_vignette_preserves_framed_coordinates_across_strips(amount: float, floating: bool) -> None:
    rng = np.random.default_rng(178)
    src = rng.random((391, 574, 3), dtype=np.float32)[:, ::2]
    if not floating:
        src = np.rint(src * 255).astype(np.uint8)
    src.setflags(write=False)
    assert apply_vignette(src, EditSettings()) is src
    settings = EditSettings(vignette_amount=amount, vignette_midpoint=39, vignette_feather=77)
    full = apply_vignette(src, settings)
    assert full.dtype == src.dtype and not np.shares_memory(full, src)
    assert (full[:10, :10].mean() - src[:10, :10].mean()) * amount > 0
    np.testing.assert_allclose(full[195, 143], src[195, 143], atol=1e-7)
    # Offset the horizontal strips so the same output rows are in different blocks.
    for x, y, right, bottom in ((3, 43, 247, 361), (13, 127, 189, 130), (93, 254, 287, 391)):
        crop = apply_vignette(
            src[y:bottom, x:right], settings, full_size=(287, 391), origin=(x, y),
        )
        np.testing.assert_array_equal(crop, full[y:bottom, x:right])


def test_active_float_adjustment_owns_pixels_even_when_no_matte_available() -> None:
    src = np.full((5, 7, 3), 0.375, np.float32)
    src.setflags(write=False)
    assert apply_adjustments_float(src, EditSettings(), lambda _: None) is src
    settings = EditSettings(clothing=ColorAdjustments(exposure=0.07))
    result = apply_adjustments_float(src, settings, lambda _: None, clothing_matte=lambda _: None)
    np.testing.assert_array_equal(result, src)
    result[0, 0] = 0
    np.testing.assert_array_equal(src, 0.375)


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


def test_jpeg_buffer_retry_keeps_chroma_metadata_and_propagates_disk_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from PIL.JpegImagePlugin import get_sampling

    image = WorkingImage(np.full((64, 67, 3), (0.45, 0.23, 0.12), np.float32))
    exif = Image.Exif()
    exif[315] = "Studio"
    original_save = Image.Image.save
    calls = []

    def bounded_encoder(pixels, path, **kwargs):
        calls.append(kwargs)
        if kwargs["optimize"]:
            raise OSError("broken data stream when writing image file")
        return original_save(pixels, path, **kwargs)

    monkeypatch.setattr(Image.Image, "save", bounded_encoder)
    path = tmp_path / "portrait.jpg"
    save_working_image(image, path, export_format="jpg", quality=91, exif_bytes=exif.tobytes())
    assert len(calls) == 2
    assert calls[0]["optimize"] and calls[1] == {**calls[0], "optimize": False}
    with Image.open(path) as result:
        assert get_sampling(result) == 0
        assert result.getexif()[315] == "Studio"
        assert result.info["icc_profile"] == SRGB_ICC

    def full_disk(*args, **kwargs):
        calls.append(kwargs)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Image.Image, "save", full_disk)
    with pytest.raises(OSError, match="No space"):
        save_working_image(image, path, export_format="jpg", quality=91)
    assert len(calls) == 3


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


@pytest.mark.parametrize("method,split", [
    ("reinhard", False), ("lut_3d", False), ("reinhard", True), ("lut_3d", True), ("neural_lut", True),
])
async def test_native_zoom_uses_unquantized_whole_frame_color_statistics(
    tmp_path: Path, method: str, split: bool,
) -> None:
    from portrait_craft.core.models import ColorMatchSettings, PreviewCropRect

    x, y = np.meshgrid(np.linspace(0, 1, 523), np.linspace(0, 1, 337))
    rgb = np.stack((0.18 + 0.48 * x + 0.081 * y, 0.17 + 0.43 * x + 0.10 * y, 0.172 + 0.47 * x + 0.106 * y), axis=2)
    # A smooth surface near the middle of the distribution reveals quantization steps.
    rgb[84:168, 173:346] = [0.50107, 0.52137, 0.49870]
    source = tmp_path / "original.tiff"
    tifffile.imwrite(
        source, np.rint(rgb * 65535).astype(np.uint16), photometric="rgb", metadata=None,
        extratags=[(34675, "B", len(SRGB_ICC), SRGB_ICC, False)],
    )
    reference = tmp_path / "example.png"
    look = np.stack((0.18 + 0.57 * x + 0.092 * y, 0.14 + 0.44 * x + 0.06 * y, 0.14 + 0.63 * x + 0.09 * y), axis=2)
    Image.fromarray(np.rint(look * 255).astype(np.uint8)).save(reference)
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    preset.strengths = RetouchStrengths(
        skin_smoothing=0, blemish_removal=0, under_eye_cleanup=0, dodge_burn=0,
        warmth_shift=0, highlight_recovery=0, shadow_lift=0,
    )
    preset.adjustments.color = ColorAdjustments(temperature=0.053, exposure=0.13, shadows=0.06)
    match = ColorMatchSettings(
        reference_path=str(reference), method=method, strength=0.0 if split else 0.86,
        tone_strength=0.72 if split else None, color_strength=0.0 if split else None,
        protect_skin=False, histogram_match=True,
    )
    _, master = await pipeline.render_full_precision_pair(source, preset, color_match_settings=match)
    expected = np.asarray(master.to_image())
    rect = PreviewCropRect(x=0.18, y=0.11, width=0.59, height=0.68)
    for warm in (False, True):
        if warm:
            preview = await pipeline.render_preview_details(
                str(source), preset, color_match_settings=match, include_semantic_mask=False,
            )
            np.testing.assert_array_equal(np.asarray(preview.after), expected)
        detail = await pipeline.render_preview_details(
            str(source), preset, color_match_settings=match, crop_rect=rect,
            full_resolution_roi=True, include_semantic_mask=False,
        )
        assert detail.full_resolution_roi
        left, top, width, height = detail.roi_box
        np.testing.assert_array_equal(np.asarray(detail.after), expected[top:top + height, left:left + width])


def test_grade_sample_cache_is_small_owned_and_lru_bounded(tmp_path: Path) -> None:
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    image = WorkingImage(np.full((1009, 1035, 3), 0.31415, dtype=np.float32))
    source = tmp_path / "source.png"
    Image.new("RGB", (11, 23)).save(source)
    version = pipeline._image_cache_key(source, None)
    for i in range(4):
        sample = pipeline._cache_color_match_sample(source, (version, str(i)), image)
        assert max(sample.shape) <= 1024 and sample.dtype == np.float32
        assert not sample.flags.writeable and not np.shares_memory(sample, image.rgb)
        assert sum(v.nbytes for v in pipeline._fit_graded_cache.values()) <= 32 * 1024**2
    assert (version, "0") not in pipeline._fit_graded_cache
    assert (version, "3") in pipeline._fit_graded_cache
    pipeline.clear_preview_cache()
    assert not pipeline._fit_graded_cache


@pytest.mark.asyncio
async def test_capture_geometry_does_not_retain_a_float_master_except_for_the_clothing_preview(
    tmp_path: Path,
) -> None:
    from portrait_craft.core.edit_settings import ManualLiquifyStroke

    provider = _provider()
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    preset.adjustments.liquify_strokes = [
        ManualLiquifyStroke(points=[(0.39, 0.50), (0.59, 0.50)], radius=0.26, strength=0.9),
    ]
    h, w = 203, 337
    source = np.random.default_rng(2270).random((h, w, 3), dtype=np.float32)

    async def render(capture: bool):
        geometry: dict = {}
        result, _ = await pipeline._render_precision(
            provider, WorkingImage(source.copy()), preset, FaceDetectionSummary(),
            analyzed_faces=[], analyzed_bodies=[], capture_geom_outputs=geometry,
            precomputed_subject_matte=np.zeros((h, w), np.float32), capture_clothing_source=capture,
        )
        return result.rgb, geometry

    export, geometry = await render(False)
    preview, inspector = await render(True)
    np.testing.assert_array_equal(preview, export)
    assert "warped_retouched" not in geometry
    assert inspector["warped_retouched"].rgb.shape == source.shape
    assert float(np.abs(inspector["warped_retouched"].rgb - source).max()) > 0.1


@pytest.mark.parametrize("with_warp", [False, True])
def test_matching_a_full_frame_reuses_masks_and_does_not_create_an_unused_pil_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_warp: bool,
) -> None:
    from portrait_craft.core.edit_settings import ManualLiquifyStroke
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.retouch.color_match import prepare_color_match

    provider = _provider()
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    if with_warp:
        preset.adjustments.liquify_strokes = [ManualLiquifyStroke(points=[(0.3, 0.4), (0.4, 0.4)])]
    rng = np.random.default_rng(7339)
    shape = 78, 221, 3
    base = WorkingImage(rng.random(shape, dtype=np.float32))
    graded = WorkingImage(base.rgb * np.float32(0.72))
    matte = np.zeros(shape[:2], dtype=np.float32)
    matte[:53] = 1.0
    matte.setflags(write=False)
    calls = []

    def measure(pixels):
        calls.append(pixels)
        return matte

    def unexpected(*args, **kwargs):
        pytest.fail("No unused full-size 8-bit PIL image or empty face mask should be allocated")

    monkeypatch.setattr(WorkingImage, "to_image", unexpected)
    monkeypatch.setattr(provider, "skin_mask", unexpected)
    monkeypatch.setattr(provider.subject_masker, "matte", measure)
    match = prepare_color_match(
        Image.fromarray(rng.integers(0, 255, shape, dtype=np.uint8)),
        ColorMatchSettings(reference_path="sample.jpg", protect_skin=True, region_match=True, histogram_match=True),
        reference_subject=matte,
    )
    expected = match.apply_float(graded.rgb, subject_mask=matte)
    for geometry in ({"subject_matte": matte}, {}):
        output = pipeline._match_full_frame(
            match, graded, base, preset, FaceDetectionSummary(), [], geometry,
        )
        np.testing.assert_array_equal(output.rgb, expected)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], analysis_rgb8(graded.rgb if with_warp else base.rgb))


@pytest.mark.parametrize("width,height", [(1917, 1139), (134, 1987), (1571, 1)])
def test_native_meter_and_fit_use_the_same_area_grid_for_textured_subjects(width: int, height: int) -> None:
    from portrait_craft.core.preview_cache import _PREVIEW_MAX_EDGE
    from portrait_craft.retouch.color_match import color_match_sample

    rgb = np.random.default_rng(421197).random((height, width, 3), dtype=np.float32)
    # Non-contiguous, read-only data at finer than one eight-bit step.
    rgb[:height // 2] = rgb[:height // 2] / 1024.0 + 0.375
    rgb = rgb[:, ::-1]
    rgb.setflags(write=False)
    fit = WorkingImage(rgb).resized(_PREVIEW_MAX_EDGE)
    expected = color_match_sample(fit.rgb)
    native = color_match_sample(rgb)
    assert native.shape == expected.shape
    np.testing.assert_allclose(native, expected, atol=1.0 / 65535.0, rtol=0.0)


def test_working_image_normalizes_a_read_only_cache_entry_without_writing_through() -> None:
    source = np.array([[
        [0.10037, 0.50122, 0.96782], [np.nan, np.inf, -np.inf], [-0.01, 1.01, 0.56789],
    ]], dtype=np.float32)
    previous = source.copy()
    source.setflags(write=False)
    work = WorkingImage(source)
    assert work.rgb.flags.writeable and not np.shares_memory(work.rgb, source)
    np.testing.assert_array_equal(work.rgb[0, 0], source[0, 0])
    np.testing.assert_array_equal(work.rgb[0, 1], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(work.rgb[0, 2], np.float32([0.0, 1.0, 0.56789]))
    np.testing.assert_array_equal(source, previous)
    writable = previous.copy()
    assert WorkingImage(writable).rgb is writable


@pytest.mark.asyncio
@pytest.mark.parametrize("extension", [".tiff", ".png"])
@pytest.mark.parametrize("histogram", [False, True])
async def test_reference_file_keeps_sub_byte_colour_in_a_self_match(
    tmp_path: Path, extension: str, histogram: bool,
) -> None:
    from portrait_craft.core.models import ColorMatchSettings

    source = tmp_path / ("pale-fabric" + extension)
    # A woven gradient with distinct 16-bit tones inside one eight-bit bin.
    y, x = np.indices((67, 137), dtype=np.uint16)
    ramp = 16 + (x + 3 * y) % 198
    rgb = np.stack([34048 + ramp, 31488 + ramp, 30208 + ramp], axis=-1)
    if extension == ".tiff":
        tifffile.imwrite(
            source, rgb, photometric="rgb", metadata=None,
            extratags=[(34675, "B", len(SRGB_ICC), SRGB_ICC, False), (274, "H", 1, 6, False)],
        )
    else:
        ok, encoded = cv2.imencode(".png", rgb[:, :, ::-1])
        assert ok
        source.write_bytes(encoded.tobytes())
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    ref = await pipeline.resolve_color_match(
        ColorMatchSettings(reference_path=str(source), strength=1, protect_skin=False, histogram_match=histogram),
    )
    assert ref is not None
    original = read_working_srgb(source).rgb
    assert len(np.unique(original[:, :, 0])) > 150
    matched = ref.apply_float(original)
    np.testing.assert_allclose(matched, original, rtol=0, atol=1.0 / 65535.0)


@pytest.mark.asyncio
async def test_reference_mask_uses_the_exact_colour_meter_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.core import pipeline_color_match
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.retouch.color_match import color_match_sample

    src = tmp_path / "reference.png"
    native = np.random.default_rng(3321).integers(0, 65536, (891, 1901, 3), dtype=np.uint16)
    ok, encoded = cv2.imencode(".png", native[:, :, ::-1])
    assert ok
    src.write_bytes(encoded.tobytes())
    expected = color_match_sample(native.astype(np.float32) / 65535)
    provider = _provider()
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    calls = []

    prepare = pipeline_color_match.prepare_color_match

    def inspect_reference(reference, settings, **kwargs):
        # Check the entire 16-bit sampling grid before it is reduced to the
        # neural descriptor. A cached reference need not retain the grid.
        np.testing.assert_allclose(reference, expected, rtol=0.0, atol=1.0 / 65535.0)
        return prepare(reference, settings, **kwargs)

    monkeypatch.setattr(pipeline_color_match, "prepare_color_match", inspect_reference)

    def matte(pixels):
        np.testing.assert_array_equal(pixels, analysis_rgb8(expected))
        calls.append(pixels.shape)
        return (pixels[..., 0] > 130).astype(np.float32)

    monkeypatch.setattr(provider.subject_masker, "matte", matte)
    for method in ("reinhard", "lut_3d", "neural_lut"):
        options = ColorMatchSettings(reference_path=str(src), method=method, region_match=True)
        first = await pipeline.resolve_color_match(options)
        second = await pipeline.resolve_color_match(options.model_copy(update={"strength": 0.4}))
        assert first is not None and second is not None
        assert first.transform is second.transform and second.settings.strength == 0.4
        if method == "neural_lut":
            from portrait_craft.retouch.color_match import _lut_histogram_sample

            bank = first.transform._ref
            spatial = cv2.resize(expected, (256, 256), interpolation=cv2.INTER_AREA)
            np.testing.assert_allclose(bank.spatial, spatial, rtol=0.0, atol=1.0 / 65535.0)
            np.testing.assert_allclose(bank.colors, _lut_histogram_sample(expected, 16384), rtol=0.0, atol=1.0 / 65535.0)
    assert calls == [expected.shape] * 3


class _SidecarDeveloper:
    def __init__(self) -> None:
        self.values: list[int] = []

    async def develop_to_tiff(self, source: Path, target: Path, *, xmp_path: Path | None) -> Path:
        value = 70 if xmp_path is None else int(xmp_path.read_text(encoding="utf-8"))
        self.values.append(value)
        pixels = np.full((72, 98, 3), value * 257, dtype=np.uint16)
        tifffile.imwrite(target, pixels, photometric="rgb", metadata=None)
        return target


@pytest.mark.asyncio
async def test_reference_reloads_the_active_raw_development_after_xmp_changes(tmp_path: Path) -> None:
    import os

    from portrait_craft.core.models import ColorMatchSettings

    provider = _provider()
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    developer = _SidecarDeveloper()
    pipeline.darktable = developer
    src = tmp_path / "sample.arw"
    src.write_bytes(b"raw stand-in")
    short, full = src.with_suffix(".xmp"), src.with_suffix(".arw.xmp")
    options = ColorMatchSettings(reference_path=str(src), strength=1.0, protect_skin=False)

    async def check(value: int) -> None:
        match = await pipeline.resolve_color_match(options)
        again = await pipeline.resolve_color_match(options)
        assert match is not None and again is not None and match.transform is again.transform
        result = match.apply(Image.new("RGB", (83, 59), (92, 92, 92)))
        np.testing.assert_array_equal(np.asarray(result), value)

    await check(70)
    short.write_text("136", encoding="utf-8")
    await check(136)
    full.write_text("172", encoding="utf-8")
    await check(172)
    # A same-size rewrite is common when changing a slider.
    stamp = full.stat().st_mtime_ns + 5_000_000_000
    full.write_text("154", encoding="utf-8")
    os.utime(full, ns=(stamp, stamp))
    await check(154)
    full.rename(tmp_path / "inactive.xmp")
    await check(136)
    short.rename(tmp_path / "retired.xmp")
    await check(70)
    assert developer.values[:4] == [70, 136, 172, 154]


@pytest.mark.asyncio
async def test_raw_preview_and_thumbnails_follow_the_same_sidecar_as_the_reference(tmp_path: Path) -> None:
    from portrait_craft.core.thumbnail_cache import DiskThumbnailCache

    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    pipeline.darktable = _SidecarDeveloper()
    pipeline._disk_thumb_cache = DiskThumbnailCache(cache_dir=tmp_path / "thumbs")
    source = tmp_path / "dress.arw"
    source.write_bytes(b"raw stand-in")
    for n, value in enumerate((70, 98, 157)):
        if n:
            source.with_suffix(".xmp").write_text(str(value), encoding="utf-8")
        thumb = await pipeline.source_preview(source, max_edge=180)
        preview = await pipeline._get_or_build_preview_entry(source)
        full = await pipeline._get_or_build_fullres_entry(source)
        for img in (thumb, preview.view, full.view):
            np.testing.assert_array_equal(np.asarray(img), value)


@pytest.mark.parametrize("color_space", ["adobe_rgb", "display_p3"])
@pytest.mark.parametrize("kind", ["png", "tiff"])
def test_wide_gamut_reference_is_metered_in_strips_on_the_working_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, color_space: str, kind: str,
) -> None:
    from portrait_craft.core import precision
    from portrait_craft.retouch.color_match import color_match_sample

    source = tmp_path / f"样片-{color_space}.{kind}"
    rng = np.random.default_rng(3676)
    rgb = rng.uniform(0.20, 0.80, (661, 1599, 3)).astype(np.float32)
    save_working_image(
        WorkingImage(rgb), source, export_format=kind, bit_depth=16, export_color_space=color_space,
    )
    decoded = read_working_srgb(source)
    np.testing.assert_allclose(decoded.rgb, rgb, rtol=0, atol=0.0004)
    name = f"_{color_space}_to_srgb"
    convert = getattr(precision, name)
    bands = []

    def trace(band):
        bands.append(band.shape[0] * band.shape[1])
        return convert(band)

    monkeypatch.setattr(precision, name, trace)
    raster = precision.read_srgb_pixels(source)
    assert not bands
    sample = color_match_sample(raster)
    assert len(bands) >= 3 and max(bands) <= 265000
    expected = color_match_sample(decoded.rgb)
    np.testing.assert_allclose(sample, expected, rtol=0, atol=1 / 65535)


def test_separate_plane_tiff_orientation_and_monochrome_reference(tmp_path: Path) -> None:
    rgb = np.random.default_rng(41).integers(0, 65536, (3, 61, 91), dtype=np.uint16)
    path = tmp_path / "planar.tif"
    tifffile.imwrite(
        path, rgb, planarconfig="separate", photometric="rgb", metadata=None, extratags=[(274, "H", 1, 6, False)],
    )
    pixels = read_working_srgb(path).rgb
    np.testing.assert_array_equal(np.rint(pixels * 65535), np.rot90(np.moveaxis(rgb, 0, 2), -1))
    mono = tmp_path / "negative.tif"
    tifffile.imwrite(mono, rgb[1], photometric="miniswhite", metadata=None)
    grey = read_working_srgb(mono).rgb
    np.testing.assert_array_equal(np.rint(grey * 65535), np.repeat((65535 - rgb[1])[..., None], 3, axis=2))


@pytest.mark.parametrize("kind", ["jpg", "cmyk", "palette"])
def test_colour_managed_byte_references_remain_compatible_with_the_photo_reader(
    tmp_path: Path, kind: str,
) -> None:
    from portrait_craft.core.color import read_srgb
    from portrait_craft.core.precision import DISPLAY_P3_ICC

    path = tmp_path / ("studio.jpg" if kind == "jpg" else "studio.tif")
    data = np.random.default_rng(441).integers(0, 256, (73, 53, 3), dtype=np.uint8)
    image = Image.fromarray(data)
    if kind == "jpg":
        exif = Image.Exif()
        exif[274] = 8
        image.save(path, quality=97, icc_profile=DISPLAY_P3_ICC, exif=exif.tobytes())
    elif kind == "cmyk":
        image.convert("CMYK").save(path)
    else:
        image.quantize(64).save(path)
    np.testing.assert_array_equal(np.asarray(read_working_srgb(path).to_image()), np.asarray(read_srgb(path)))


@pytest.mark.asyncio
@pytest.mark.parametrize("strength", [0.0, 0.02, 0.74])
async def test_saved_lut_uses_the_native_source_and_the_requested_strength(
    tmp_path: Path, strength: float,
) -> None:
    from portrait_craft.core.luts import apply_lut_float, parse_cube
    from portrait_craft.core.models import ColorMatchSettings

    source, reference = tmp_path / "base.tif", tmp_path / "sample.tif"
    rng = np.random.default_rng(1208)
    raw = rng.integers(18000, 49000, (93, 65, 3), dtype=np.uint16)
    tifffile.imwrite(source, raw, photometric="rgb", metadata=None)
    tifffile.imwrite(reference, raw[..., ::-1] + 6501, photometric="rgb", metadata=None)
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    options = ColorMatchSettings(
        method="lut_3d", reference_path=str(reference), strength=strength, protect_skin=False,
    )
    text, asset = await pipeline.export_color_match_lut(options, input_path=str(source), save_to_library=False)
    assert asset is None
    rgb = read_working_srgb(source).rgb
    match = await pipeline.resolve_color_match(options, allow_zero_strength=True)
    assert match is not None
    np.testing.assert_allclose(
        apply_lut_float(rgb, parse_cube(text)), match.apply_float(rgb), rtol=0, atol=2e-6,
    )


@pytest.mark.asyncio
async def test_concurrent_raw_references_share_one_decode_and_respect_cache_clear(tmp_path: Path) -> None:
    import asyncio

    from portrait_craft.core.models import ColorMatchSettings

    source = tmp_path / "shared.arw"
    source.write_bytes(b"raw stand-in")
    options = ColorMatchSettings(method="lut_3d", reference_path=str(source))
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline

    class SlowDeveloper(_SidecarDeveloper):
        async def develop_to_tiff(self, source: Path, target: Path, *, xmp_path: Path | None) -> Path:
            await asyncio.sleep(0)
            return await super().develop_to_tiff(source, target, xmp_path=xmp_path)

    developer = SlowDeveloper()
    pipeline.darktable = developer
    matches = await asyncio.gather(*(
        pipeline.resolve_color_match(options.model_copy(update={"strength": n / 10})) for n in range(1, 6)
    ))
    assert developer.values == [70]
    assert [match.settings.strength for match in matches] == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert all(match.transform is matches[0].transform for match in matches)
    pipeline.clear_preview_cache()
    again = await pipeline.resolve_color_match(options)
    assert again is not None and again.transform is not matches[0].transform
    assert developer.values == [70, 70]


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", ["reference", "preview", "full", "prefetch", "thumbnail", "presets"])
async def test_changing_sidecar_during_development_cannot_poison_the_original_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer: str,
) -> None:
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.core.thumbnail_cache import DiskThumbnailCache

    source, sidecar = tmp_path / "portrait.arw", tmp_path / "portrait.arw.xmp"
    source.write_bytes(b"raw stand-in")
    options = ColorMatchSettings(reference_path=str(source), strength=1.0, protect_skin=False)
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    pipeline._disk_thumb_cache = DiskThumbnailCache(cache_dir=tmp_path / "thumbs")
    developer = _SidecarDeveloper()
    pipeline.darktable = developer
    stage = pipeline._stage_raw_decode

    async def sidecar_appears_before_read(path, folder):
        if not developer.values:
            sidecar.write_text("148", encoding="utf-8")
        return await stage(path, folder)

    async def load():
        if consumer == "reference":
            match = await pipeline.resolve_color_match(options)
            assert match is not None
            return match.apply(Image.new("RGB", (80, 73), (92, 92, 92)))
        if consumer == "full":
            return (await pipeline._get_or_build_fullres_entry(source)).view
        if consumer == "prefetch":
            await pipeline.prefetch_preview(str(source))
            return None
        if consumer == "thumbnail":
            return await pipeline.source_preview(source, max_edge=160)
        if consumer == "presets":
            return (await pipeline.render_preset_configs_thumbnails(str(source), [get_preset("child_safe")]))[1]
        return (await pipeline._get_or_build_preview_entry(source)).view

    monkeypatch.setattr(pipeline, "_stage_raw_decode", sidecar_appears_before_read)
    await load()
    assert developer.values == [148]
    sidecar.rename(tmp_path / "unused.xmp")
    image = await load()
    assert developer.values == [148, 70]
    if consumer == "prefetch":
        image = (await pipeline._get_or_build_preview_entry(source)).view
    if consumer != "presets":
        np.testing.assert_array_equal(np.asarray(image), 70)
    else:
        assert image
    await load()
    assert developer.values == [148, 70]


def test_raw_before_frame_url_tracks_the_developed_pixels_after_an_xmp_change(tmp_path: Path) -> None:
    from io import BytesIO

    from fastapi.testclient import TestClient

    from portrait_craft.api.app import create_app

    source = tmp_path / "studio.arw"
    source.write_bytes(b"raw stand-in")
    container = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    )
    container.pipeline.darktable = _SidecarDeveloper()
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        def before(expected: int) -> str:
            preview = client.post(
                "/edit/preview?delivery=url&include_semantic_mask=false",
                json={"input_path": str(source), "preset": "natural_family"},
            )
            assert preview.status_code == 200, preview.text[:250]
            url = preview.json()["before"]
            frame = client.get(url)
            assert frame.status_code == 200
            with Image.open(BytesIO(frame.content)) as image:
                np.testing.assert_array_equal(np.asarray(image), expected)
            return url

        old = before(70)
        assert before(70) == old
        xmp = source.with_suffix(".arw.xmp")
        xmp.write_text("167", encoding="utf-8")
        changed = before(167)
        assert old != changed and before(167) == changed
        xmp.rename(tmp_path / "previous.xmp")
        before(70)


@pytest.mark.parametrize("method", ["reinhard", "lut_3d", "neural_lut"])
def test_lut_endpoint_keeps_the_selected_method_and_pre_match_exposure(
    tmp_path: Path, method: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from portrait_craft.api.app import create_app
    from portrait_craft.core.luts import parse_cube
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.retouch.color_match import prepare_color_match

    source = tmp_path / "photo.tif"
    reference = tmp_path / "grade.tif"
    rgb = np.random.default_rng(42).integers(13500, 35800, (93, 157, 3), dtype=np.uint16)
    tifffile.imwrite(source, rgb, photometric="rgb", metadata=None)
    tifffile.imwrite(reference, rgb[..., ::-1] + 9601, photometric="rgb", metadata=None)
    container = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    )
    settings = ColorMatchSettings(
        method=method, reference_path=str(reference), strength=0.65, protect_skin=False, histogram_match=True,
    )
    recipe = {"preset": "child_safe", "adjustments": {"color": {"exposure": 0.8, "temperature": -0.19}}}
    payload = {"input_path": str(source), "color_match": settings.model_dump(mode="json")}
    pipeline = container.pipeline
    measurements = []
    capture = pipeline._cache_color_match_sample

    def observe(*args, **kwargs):
        result = capture(*args, **kwargs)
        measurements.append(result)
        return result

    monkeypatch.setattr(pipeline, "_cache_color_match_sample", observe)
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        preview = client.post(
            "/edit/preview?delivery=url&include_semantic_mask=false", json={**payload, **recipe},
        )
        assert preview.status_code == 200, preview.text[:250]
        assert len(measurements) == 1
        graded = measurements[0]
        assert abs(float(graded.mean()) - float(read_working_srgb(source).rgb.mean())) > 0.02
        prepared = prepare_color_match(read_working_srgb(reference).rgb, settings)
        stats = prepared.estimate_source_stats(graded, None)
        axis = np.linspace(0, 1, 17, dtype=np.float32)
        b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
        grid = np.stack([r, g, b], axis=-1).reshape(17 * 17, 17, 3)
        expected = prepared.apply_float(grid, source_stats=stats).reshape(17, 17, 17, 3)

        def exported(params):
            response = client.post("/api/color-match/export-lut", json={**params, "save_to_library": False})
            assert response.status_code == 200, response.text[:250]
            return parse_cube(response.json()["cube_content"]).table

        np.testing.assert_allclose(exported({**payload, "source_recipe": recipe}), expected, atol=2e-6, rtol=0)
        assert len(measurements) == 1
        assert np.max(np.abs(exported(payload) - expected)) > 0.01
        pipeline.clear_preview_cache()
        np.testing.assert_allclose(exported({**payload, "source_recipe": recipe}), expected, atol=2e-6, rtol=0)
        assert len(measurements) == 2
        missing = client.post(
            "/api/color-match/export-lut", json={"color_match": payload["color_match"], "source_recipe": recipe},
        )
        assert missing.status_code == 422


@pytest.mark.parametrize("amount", [70.0, -70.0])
async def test_saved_match_after_dehaze_is_independent_of_preview_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, amount: float,
) -> None:
    from portrait_craft.core.luts import parse_cube
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    source, ref = tmp_path / "fog.png", tmp_path / "studio.png"
    x, y = np.meshgrid(np.linspace(0, 1, 177), np.linspace(0, 1, 119))
    rgb = np.stack([0.22 + 0.47 * x, 0.20 + 0.40 * x + 0.065 * y, 0.28 + 0.43 * x], axis=2)
    Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(source)
    Image.fromarray(np.rint(rgb[..., ::-1] ** 0.8 * 255).astype(np.uint8)).save(ref)
    provider = _provider()
    monkeypatch.setattr(provider, "depth_map", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(get_builtin_micro_suite(), "predict_neural_dehaze", lambda *_: None)
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    settings = ColorMatchSettings(method="lut_3d", reference_path=str(ref), protect_skin=False)
    preset = get_preset("child_safe").model_copy(deep=True)
    preset.adjustments.color = ColorAdjustments(exposure=1.25, temperature=-0.16)
    preset.adjustments.dehaze = amount

    async def export():
        cube, _ = await pipeline.export_color_match_lut(
            settings, input_path=str(source), source_preset=preset, save_to_library=False,
        )
        return parse_cube(cube).table

    await pipeline.render_preview_details(
        str(source), preset, color_match_settings=settings, include_semantic_mask=False,
    )
    reference = await export()
    pipeline.clear_preview_cache()
    cold = await export()
    np.testing.assert_array_equal(cold, reference)


@pytest.mark.parametrize("method", ["reinhard", "lut_3d", "neural_lut"])
def test_preview_strength_lut_uses_the_graded_frame_even_at_native_zoom(tmp_path: Path, method: str) -> None:
    from base64 import b64decode

    from fastapi.testclient import TestClient

    from portrait_craft.api.app import create_app
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.retouch.color_match import prepare_color_match

    source, ref = tmp_path / "full.png", tmp_path / "look.png"
    x, y = np.meshgrid(np.linspace(0, 1, 359), np.linspace(0, 1, 253))
    rgb = np.stack([0.2 + 0.47 * x, 0.16 + 0.27 * x + 0.13 * y, 0.18 + 0.32 * x], axis=2)
    Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(source)
    Image.fromarray(np.rint(rgb[..., ::-1] ** 0.8 * 255).astype(np.uint8)).save(ref)
    container = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    )
    settings = ColorMatchSettings(reference_path=str(ref), method=method, protect_skin=False, strength=0.65)
    recipe = {"preset": "child_safe", "adjustments": {"color": {"exposure": 1.0, "temperature": -0.19}}}
    payload = {"input_path": str(source), "color_match": settings.model_dump(mode="json"), **recipe}
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        def preview(**patch):
            response = client.post(
                "/edit/preview?delivery=url&include_semantic_mask=false", json={**payload, **patch},
            )
            assert response.status_code == 200, response.text[:180]
            return response.json()

        full = preview()
        graded = next(iter(container.pipeline._fit_graded_cache.values()))
        match = prepare_color_match(
            read_working_srgb(ref).rgb, settings.model_copy(update={"strength": 1.0}),
        )
        axis = np.linspace(0, 1, 17, dtype=np.float32)
        b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
        grid = np.stack([r, g, b], axis=-1).reshape(17 * 17, 17, 3)
        expected = match.apply_float(grid, source_stats=match.estimate_source_stats(graded, None))
        table = np.frombuffer(b64decode(full["active_color_match_lut_b64"]), dtype=np.uint8).reshape(289, 17, 4)
        np.testing.assert_array_equal(table[..., :3], np.rint(expected * 255).astype(np.uint8))
        assert np.all(table[..., 3] == 255)
        detail = preview(
            full_resolution_roi=True, crop_rect={"x": 0.06, "y": 0.18, "width": 0.49, "height": 0.58},
        )
        assert detail["full_resolution_roi"]
        assert detail["active_color_match_lut_b64"] == full["active_color_match_lut_b64"]
        assert detail["active_color_match_key"] == full["active_color_match_key"]


@pytest.mark.parametrize("extra", [
    {"region_match": True}, {"tone_strength": 0.0}, {"color_strength": 0.58},
])
def test_preview_omits_a_single_strength_cube_for_regional_or_split_edits(tmp_path: Path, extra: dict) -> None:
    from fastapi.testclient import TestClient

    from portrait_craft.api.app import create_app

    source, ref = tmp_path / "photo.png", tmp_path / "target.png"
    src = np.full((129, 191, 3), [65, 90, 108], dtype=np.uint8)
    src[:, 97:] = [120, 87, 68]
    Image.fromarray(src).save(source)
    Image.fromarray(src[:, ::-1]).save(ref)
    container = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    )
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        response = client.post(
            "/edit/preview?delivery=url&include_semantic_mask=false",
            json={
                "input_path": str(source), "preset": "child_safe",
                "color_match": {"reference_path": str(ref), "method": "lut_3d", **extra},
            },
        )
        assert response.status_code == 200
        assert response.json()["active_color_match_key"] is None
        assert response.json()["active_color_match_lut_b64"] is None


@pytest.mark.asyncio
async def test_split_match_reuses_reference_stats_and_round_trips_through_the_lut_library(tmp_path: Path) -> None:
    from portrait_craft.core.luts import apply_lut_float, parse_cube
    from portrait_craft.core.models import ColorMatchSettings

    source, reference = tmp_path / "before.tif", tmp_path / "look.tif"
    rng = np.random.default_rng(653)
    pixels = rng.integers(9500, 37800, (93, 147, 3), dtype=np.uint16)
    tifffile.imwrite(source, pixels, photometric="rgb", metadata=None)
    tifffile.imwrite(reference, pixels[..., ::-1] + 9291, photometric="rgb", metadata=None)
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    options = ColorMatchSettings(
        reference_path=str(reference), method="lut_3d", strength=0, protect_skin=False,
        tone_strength=0.85, color_strength=0,
    )
    linked = await pipeline.resolve_color_match(options.model_copy(update={
        "strength": 0.65, "tone_strength": None, "color_strength": None,
    }))
    split = await pipeline.resolve_color_match(options)
    assert linked is not None and split is not None and linked.transform is split.transform
    assert split.settings.channel_strengths == (0.85, 0)
    off = options.model_copy(update={"strength": 1.0, "tone_strength": 0.0})
    assert await pipeline.resolve_color_match(off) is None
    text, asset = await pipeline.export_color_match_lut(options, input_path=str(source), save_to_library=True)
    assert asset is not None and asset.size == 33
    rgb = read_working_srgb(source).rgb
    expected = split.apply_float(rgb)
    assert float(np.abs(expected - rgb).mean()) > 0.025
    np.testing.assert_allclose(apply_lut_float(rgb, parse_cube(text)), expected, rtol=0, atol=2e-6)
    recovered = pipeline.lut_library.get(asset.id)
    np.testing.assert_allclose(apply_lut_float(rgb, recovered), expected, rtol=0, atol=2e-6)


def test_body_protection_rejects_hair_cloth_and_a_large_uncertain_reflection() -> None:
    from portrait_craft.core.pipeline_color_match import _color_match_body_alpha
    from portrait_craft.retouch.clothing import SemanticMatte

    h, w = 117, 238
    rgb = np.full((h, w, 3), [164, 117, 80], dtype=np.uint8)
    rgb[20:63, 18:62] = [71, 58, 53]
    rgb[78:109, 8:47] = [218, 204, 198]
    skin = np.zeros((h, w), dtype=np.float32)
    hands = np.zeros_like(skin)
    hands[20:63, 18:62] = 1.0
    skin[78:109, 8:47] = 0.98
    skin[9:110, 79:149] = 0.52
    skin[30:38, 90:98] = 0.96
    skin[10:110, 161:232] = 1.0
    hair = np.zeros_like(skin)
    hair[:52, 150:] = 1
    cloth = np.zeros_like(skin)
    cloth[52:79, 150:] = 0.95
    person = np.ones_like(skin)
    person[79:, 150:] = 0
    for mask in (skin, hands, hair, cloth, person):
        mask.setflags(write=False)
    matte = SemanticMatte(cloth, person, 0.14, body_skin=skin, hands_skin=hands, hair=hair)
    alpha = _color_match_body_alpha(rgb, matte)
    assert alpha is not None and alpha.dtype == np.uint8
    assert alpha[45, 30] == alpha[95, 21] == 255
    assert np.max(alpha[:, 75:]) == 0
    assert _color_match_body_alpha(rgb, SemanticMatte(cloth, person, 0.14)) is None


def test_accessory_probabilities_are_opt_in_and_independent_of_clothes() -> None:
    from portrait_craft.retouch.clothing import refine_semantic_matte

    image = np.full((80, 96, 3), 123, dtype=np.uint8)
    confidence = np.zeros((6, 80, 96), dtype=np.float32)
    confidence[0] = 1
    confidence[0, 17:49, 5:34] = 0.14
    confidence[5, 17:49, 5:34] = 0.86
    labels = confidence.argmax(axis=0).astype(np.uint8)
    standard = refine_semantic_matte(image, confidence, labels, output_size=(192, 160), include_body_skin=True)
    extra = refine_semantic_matte(
        image, confidence, labels, output_size=(192, 160), include_body_skin=True, include_accessories=True,
    )
    assert standard.accessories is None and extra.accessories is not None
    assert extra.accessories.shape == (160, 192)
    assert extra.accessories[60, 28] == pytest.approx(0.86, abs=0.002)
    assert extra.accessories[60, 174] == 0
    assert not np.any(extra.clothing)
    for key in ("person", "hair", "clothing", "face_skin", "body_skin"):
        np.testing.assert_array_equal(getattr(standard, key), getattr(extra, key))


@pytest.mark.parametrize("group", [False, True])
def test_background_accessories_follow_liquify_crop_and_subject_corrections(
    monkeypatch: pytest.MonkeyPatch, group: bool,
) -> None:
    from threading import RLock
    from types import SimpleNamespace

    from portrait_craft.core.pipeline_color_match import protected_color_match_skin
    from portrait_craft.retouch.clothing import MediaPipeClothingSegmenter, SemanticMatte
    from portrait_craft.retouch.liquify import DisplacementPatch

    h, w = 337, 733
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[90:137, 88:128, 0] = 1  # hair
    rgb[93:136, 128:141, 1] = 1  # attached pin
    rgb[93:136, 542:581, 0] = 1  # bystander outside the detected heads
    rgb[93:136, 581:596, 1] = 1
    rgb[229:244, 70:83, 1] = 1  # same colour on a detached sign
    rgb[235:294, 312:414, 2] = 1  # body across the tile overlap
    body = WorkingImage(rgb)
    entry = SimpleNamespace(lock=RLock(), perception_cache={})
    face_mask = np.zeros((h, w), dtype=np.uint8)
    face_mask[130:155, 204:226] = 255
    faces = [AnalyzedFace(np.zeros((478, 2), dtype=np.float32), face_mask, (185, 101, 238, 164))]
    if group:
        faces *= 3
    segmenter = MediaPipeClothingSegmenter(model_path=Path(__file__))
    requests = []

    def matte(image, *, include_body_skin, local_only, include_accessories=False):
        assert include_body_skin and local_only
        requests.append(include_accessories)
        hair, pin, skin = np.moveaxis(image.astype(np.float32) / 255.0, -1, 0)
        return SemanticMatte(
            np.zeros_like(pin), np.ones_like(pin), 0, body_skin=skin, hair=hair,
            accessories=pin if include_accessories else None,
        )

    monkeypatch.setattr(segmenter, "matte", matte)
    subject = np.full((h, w), 0.37, dtype=np.float32)
    subject[113:120, 200:205] = 0
    subject.setflags(write=False)
    shape = (121, 140)
    patch = DisplacementPatch(
        (172, 76, 312, 197), np.full(shape, -70.25, dtype=np.float32),
        np.zeros(shape, dtype=np.float32), np.ones(shape, dtype=np.float32),
    )
    prior = protected_color_match_skin(body, faces, segmenter, patch, entry=entry)
    full = protected_color_match_skin(body, faces, segmenter, patch, entry=entry, background_subject=subject)
    assert prior[107, 201] == 0 and full[107, 201] == 1
    assert full[117, 201] == 0  # the user has marked this part as background
    assert full[107, 587] == full[234, 73] == 0
    assert full[145, 209] == full[265, 366] == 1
    assert np.all(full >= prior)
    for box in ((80, 55, 440, 246), (181, 92, 309, 207), (204, 99, 205, 100), (312, 114, 650, 297)):
        x, y, right, bottom = box
        view = np.s_[y:bottom, x:right]
        patch_mask = protected_color_match_skin(
            body, faces, segmenter, patch, region=box, entry=entry, background_subject=subject[view],
        )
        np.testing.assert_array_equal(patch_mask, full[view])
    repeat = protected_color_match_skin(body, faces, segmenter, patch, entry=entry)
    np.testing.assert_array_equal(repeat, prior)
    count = 2 if group else 1
    assert requests == [False] * count + [True] * count
    assert all(not layer.flags.writeable for layer in entry.perception_cache.values())


@pytest.mark.parametrize("method", ["reinhard", "lut_3d", "neural_lut"])
def test_only_protected_background_matching_supplements_hair_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str,
) -> None:
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.retouch.clothing import MediaPipeClothingSegmenter, SemanticMatte
    from portrait_craft.retouch.color_match import prepare_color_match

    h, w = 157, 268
    base = WorkingImage(np.random.default_rng(3821).uniform(0.14, 0.62, (h, w, 3)).astype(np.float32))
    labels = np.zeros((h, w), dtype=np.float32)
    labels[:, :104] = 1
    labels[61:97, 104:133] = 0.36
    labels.setflags(write=False)
    blank = np.zeros((h, w), dtype=np.uint8)
    faces = [AnalyzedFace(np.zeros((478, 2), dtype=np.float32), blank, (63, 68, 121, 132))]
    provider = _provider()
    seg = MediaPipeClothingSegmenter(model_path=Path(__file__))
    requests = []

    def masks(image, *, include_body_skin, local_only, include_accessories=False):
        requests.append(include_accessories)
        hair = np.zeros_like(labels)
        hair[58:109, 62:104] = 1
        weights = np.zeros_like(labels)
        weights[61:97, 104:117] = 0.8
        weights[61:97, 218:231] = 0.8
        return SemanticMatte(
            np.zeros_like(labels), np.full_like(labels, 0.85), 0, hair=hair,
            accessories=weights if include_accessories else None,
        )

    monkeypatch.setattr(seg, "matte", masks)
    monkeypatch.setattr(provider, "clothing_segmenter", seg)
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline

    def render(area, protect):
        settings = ColorMatchSettings(
            reference_path="ref.png", method=method, match_area=area, protect_skin=protect, strength=1.0,
        )
        prepared = prepare_color_match(base.rgb + 0.2, settings, reference_subject=labels)
        return pipeline._match_full_frame(
            prepared, base, base, get_preset("child_safe"), FaceDetectionSummary(faces_detected=1),
            faces, {"subject_matte": labels},
        ).rgb

    free = render("background", False)
    assert not requests
    guarded = render("background", True)
    region = np.s_[68:89, 104:108]
    assert np.mean(np.abs(free[region] - base.rgb[region])) > 0.01
    np.testing.assert_array_equal(guarded[region], base.rgb[region])
    assert np.mean(np.abs(guarded[68:89, 218:231] - base.rgb[68:89, 218:231])) > 0.01
    for area in ("subject", "all"):
        render(area, True)
    assert requests == [True, False, False]



def test_background_hair_guard_respects_frame_origin_and_missing_optional_class() -> None:
    from types import SimpleNamespace

    from portrait_craft.core.pipeline_color_match import (
        _blend_head_accessories,
        _hair_accessory_alpha,
    )

    assert _hair_accessory_alpha(SimpleNamespace(hair=None)) is None
    layers = np.zeros((32, 400, 2), dtype=np.uint8)
    layers[:, :, 0] = 37
    layers[:, :, 1] = 255
    subject = np.ones((32, 400), dtype=np.float32)
    x = np.arange(8200, 8600, dtype=np.float32) + 0.5
    y = np.arange(224, 256, dtype=np.float32) + 0.5
    mask = np.zeros((1, 1), dtype=np.uint8)
    faces = [
        AnalyzedFace(np.empty((0, 2), dtype=np.float32), mask, box)
        for box in ((8240, 226, 8340, 336), (8460, 225, 8560, 330))
    ]
    full = _blend_head_accessories(layers, subject, faces, x, y)
    assert full[10, 91] == full[10, 310] == 255
    assert full[10, 202] == 37
    assert np.any((full > 37) & (full < 255))
    tile = _blend_head_accessories(layers[6:17, 130:382], subject[6:17, 130:382], faces[::-1], x[130:382], y[6:17])
    np.testing.assert_array_equal(tile, full[6:17, 130:382])


def test_local_protection_is_cached_and_follows_liquify_on_arbitrary_crops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from threading import RLock
    from types import SimpleNamespace

    from portrait_craft.core.pipeline_color_match import protected_color_match_skin
    from portrait_craft.retouch.clothing import MediaPipeClothingSegmenter, SemanticMatte
    from portrait_craft.retouch.liquify import DisplacementPatch

    height, width = 685, 1531
    pixels = np.full((height, width, 3), 0.34, dtype=np.float32)
    base = WorkingImage(pixels)
    face = np.zeros((height, width), dtype=np.uint8)
    face[60:147, 710:817] = 255
    face.setflags(write=False)
    faces = [AnalyzedFace(np.zeros((478, 2), dtype=np.float32), face, (710, 60, 817, 147))]
    entry = SimpleNamespace(lock=RLock(), perception_cache={})
    seg = MediaPipeClothingSegmenter(model_path=Path(__file__))
    calls = []

    def matte(image, *, include_body_skin, local_only):
        assert local_only and include_body_skin and image.dtype == np.uint8
        h, w = image.shape[:2]
        assert max(h, w) == 1024
        calls.append((h, w))
        mask = np.zeros((h, w), dtype=np.float32)
        mask[130:198, 80:147] = 1
        return SemanticMatte(np.zeros_like(mask), np.ones_like(mask), 0, body_skin=mask)

    monkeypatch.setattr(seg, "matte", matte)
    shape = 134, 217
    dx = np.full(shape, -96.125, dtype=np.float32)
    dy = np.full(shape, 9.25, dtype=np.float32)
    active = np.ones(shape, dtype=np.float32)
    active[:37] = 0
    warp = DisplacementPatch((113, 190, 330, 324), dx, dy, active)
    unwarped = protected_color_match_skin(base, faces, seg, entry=entry)
    master = protected_color_match_skin(base, faces, seg, warp, entry=entry)
    assert master[80, 732] == 1.0
    assert master[257, 257] == unwarped[257, 174] == 1.0
    assert master[257, 174] == unwarped[257, 257] == 0.0
    np.testing.assert_array_equal(master[:227], unwarped[:227])
    for box in [(0, 41, 211, 680), (147, 190, 385, 513), (159, 240, 160, 241), (688, 42, 1194, 500)]:
        x, y, end_x, end_y = box
        crop = protected_color_match_skin(base, faces, seg, warp, entry=entry, region=box)
        np.testing.assert_array_equal(crop, master[y:end_y, x:end_x])
    assert len(calls) == 1
    assert not next(iter(entry.perception_cache.values())).flags.writeable


def test_skin_protection_runs_only_when_requested_and_survives_unavailable_body_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.retouch.clothing import MediaPipeClothingSegmenter
    from portrait_craft.retouch.color_match import prepare_color_match

    provider = _provider()
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    rng = np.random.default_rng(907)
    src = WorkingImage(rng.random((113, 171, 3), dtype=np.float32) * 0.6)
    mask = np.zeros(src.rgb.shape[:2], np.uint8)
    mask[34:81, 77:116] = 255
    faces = [AnalyzedFace(np.zeros((478, 2), dtype=np.float32), mask, (77, 34, 116, 81))]
    seg = MediaPipeClothingSegmenter(model_path=Path(__file__))
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("Unreadable model")

    monkeypatch.setattr(seg, "matte", fail)
    monkeypatch.setattr(provider, "clothing_segmenter", seg)
    settings = ColorMatchSettings(reference_path="model.png", strength=1.0, protect_skin=False)
    grade = prepare_color_match(src.rgb + 0.2, settings)
    preset = get_preset("child_safe")
    args = (src, src, preset, FaceDetectionSummary(faces_detected=1), faces, {})
    free = pipeline._match_full_frame(grade, *args).rgb
    assert np.max(np.abs(free[34:81, 77:116] - src.rgb[34:81, 77:116])) > 0.02
    assert not calls
    guard = prepare_color_match(src.rgb + 0.2, settings.model_copy(update={"protect_skin": True}))
    protected = pipeline._match_full_frame(guard, *args).rgb
    assert calls == [{"include_body_skin": True, "local_only": True}]
    np.testing.assert_array_equal(protected[34:81, 77:116], src.rgb[34:81, 77:116])
    expected = guard.apply_float(src.rgb, skin_mask=mask.astype(np.float32) / 255.0)
    np.testing.assert_array_equal(protected, expected)


def test_drag_guard_follows_framing_and_only_ships_with_a_global_lut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from base64 import b64decode
    from io import BytesIO

    from fastapi.testclient import TestClient

    from portrait_craft.api.app import create_app
    from portrait_craft.core.edit_settings import Framing
    from portrait_craft.core.framing import Frame
    from portrait_craft.core.models import ColorMatchSettings
    from portrait_craft.retouch.clothing import MediaPipeClothingSegmenter
    from portrait_craft.retouch.color_match import prepare_color_match

    h, w = 413, 737
    source, ref = tmp_path / "source.png", tmp_path / "reference.png"
    pixels = np.random.default_rng(976).integers(25, 195, (h, w, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(source)
    Image.fromarray(pixels + 47).save(ref)
    provider = _provider()
    container = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    )
    pipeline = container.pipeline
    matte = np.zeros((h, w), np.uint8)
    matte[107:219, 338:502] = 255
    matte[277:326, 75:139] = 147
    faces = [AnalyzedFace(np.zeros((478, 2), dtype=np.float32), matte, (338, 107, 502, 219))]
    entry = pipeline._build_fit_entry(read_working_srgb(source))
    entry.analyzed_faces = faces
    entry.face_summary = FaceDetectionSummary(faces_detected=1)

    async def load(*args, **kwargs):
        return entry

    async def unedited(provider, base, *args, **kwargs):
        return base, []

    monkeypatch.setattr(pipeline, "_get_or_build_preview_entry", load)
    monkeypatch.setattr(pipeline, "_render_precision", unedited)
    monkeypatch.setattr(provider, "clothing_segmenter", MediaPipeClothingSegmenter(model_path=tmp_path / "absent"))
    settings = ColorMatchSettings(reference_path=str(ref), method="reinhard", protect_skin=True, strength=0.62)
    frame = Framing(rotation=90, flip_horizontal=True, crop_box=[0.12, 0.06, 0.88, 0.91])
    payload = {
        "input_path": str(source), "preset": "child_safe",
        "adjustments": {"framing": frame.model_dump(mode="json")},
    }
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        def request(**values):
            cfg = {**settings.model_dump(mode="json"), **values}
            result = client.post(
                "/edit/preview?delivery=url&include_semantic_mask=false",
                json={**payload, "color_match": cfg},
            )
            assert result.status_code == 200, result.text[:200]
            return result.json()

        response = request()
        assert response["local_mask"] is None
        image = client.get(response["active_color_match_mask"])
        assert image.status_code == 200 and image.headers["content-type"].startswith("image/png")
        expected = Frame.create((w, h), frame).apply(Image.fromarray(matte))
        expected.thumbnail((512, 512), Image.Resampling.BILINEAR)
        with Image.open(BytesIO(image.content)) as decoded:
            assert decoded.mode == "L" and max(decoded.size) == 512
            np.testing.assert_array_equal(np.asarray(decoded), np.asarray(expected))
        table = np.frombuffer(b64decode(response["active_color_match_lut_b64"]), dtype=np.uint8).reshape(-1, 17, 4)
        axis = np.linspace(0, 1, 17, dtype=np.float32)
        b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
        grid = np.stack([r, g, b], axis=-1).reshape(-1, 17, 3)
        match = prepare_color_match(read_working_srgb(ref).rgb, settings.model_copy(update={"strength": 1.0}))
        cube = match.apply_float(
            grid, source_stats=match.estimate_source_stats(entry.before.rgb, None),
            skin_mask=np.zeros(grid.shape[:2], dtype=np.float32),
        )
        np.testing.assert_array_equal(table[..., :3], np.rint(cube * 255).astype(np.uint8))
        assert request(protect_skin=False)["active_color_match_mask"] is None
        split = request(tone_strength=0.14, color_strength=0.32)
        assert split["active_color_match_lut_b64"] is None and split["active_color_match_mask"] is None


@pytest.mark.parametrize("method", ["lut_3d", "neural_lut"])
async def test_native_clone_patches_share_the_whole_frame_match(
    tmp_path: Path, method: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.core.edit_settings import RepairStroke
    from portrait_craft.core.models import ColorMatchSettings, PreviewCropRect
    from portrait_craft.retouch import color_match

    source, reference = tmp_path / "input.png", tmp_path / "grade.png"
    x, y = np.meshgrid(np.linspace(0, 1, 521), np.linspace(0, 1, 321))
    rgb = np.stack((0.12 + 0.61 * x, 0.17 + 0.34 * y, 0.27 + 0.28 * (1 - x)), axis=2)
    Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(source)
    Image.fromarray(np.rint(rgb[..., ::-1] ** 0.85 * 255).astype(np.uint8)).save(reference)
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    preset.adjustments.repairs = [
        RepairStroke(kind="clone", source=(0.08, 0.3), points=[(0.76, 0.30)], size=0.09, feather=0.0),
        RepairStroke(kind="clone", source=(0.23, 0.7), points=[(0.83, 0.70)], size=0.09, feather=0.0),
    ]
    settings = ColorMatchSettings(
        reference_path=str(reference), method=method, protect_skin=False, strength=0.6,
        histogram_match=True, tone_strength=0.38, color_strength=0.82,
    )
    _, full = await pipeline.render_full_precision_pair(source, preset, color_match_settings=settings)
    expected = np.asarray(full.to_image())
    calls: list[str] = []
    tiles: list[tuple[int, ...]] = []
    matcher = (color_match.SemanticLut3DColorMatchTransform if method == "lut_3d"
               else color_match.NeuralLut3DColorMatchTransform)
    build = matcher.build_cube_lut
    apply = color_match.ColorMatchLuts.apply_float

    def observe_build(self, *args, **kwargs):
        calls.append(kwargs.get("region", "global"))
        return build(self, *args, **kwargs)

    def observe_tile(self, pixels, **kwargs):
        tiles.append(pixels.shape)
        return apply(self, pixels, **kwargs)

    monkeypatch.setattr(matcher, "build_cube_lut", observe_build)
    monkeypatch.setattr(color_match.ColorMatchLuts, "apply_float", observe_tile)
    detail = await pipeline.render_preview_details(
        str(source), preset, color_match_settings=settings, include_semantic_mask=False,
        full_resolution_roi=True, crop_rect=PreviewCropRect(x=0.71, y=0.18, width=0.2, height=0.64),
    )
    assert detail.full_resolution_roi and detail.roi_box
    assert len(tiles) == 3 and calls == ["global"]
    left, top, width, height = detail.roi_box
    np.testing.assert_array_equal(np.asarray(detail.after), expected[top:top + height, left:left + width])
    assert abs(int(expected[96, 395, 0]) - int(expected[96, 380, 0])) > 25


def test_jaw_transition_only_joins_adjacent_skin_without_crossing_other_classes() -> None:
    from portrait_craft.core.pipeline_color_match import _color_match_body_alpha
    from portrait_craft.retouch.clothing import SemanticMatte

    # A six-pixel gap represents an ambiguous label boundary in the small
    # segmenter's output. Both skin regions are reliable on either side.
    image = np.full((160, 440, 3), (98, 76, 58), dtype=np.uint8)
    neck = np.zeros(image.shape[:2], dtype=np.float32)
    chin = np.zeros_like(neck)
    hair = np.zeros_like(neck)
    jacket = np.zeros_like(neck)
    person = np.ones_like(neck)
    for x in (10, 95, 180, 265, 350):
        chin[34:71, x:x + 70] = 0.94
        neck[77:128, x:x + 70] = 0.99
    hair[69:79, 95:165] = 0.83
    jacket[69:79, 180:250] = 0.75
    person[69:79, 265:335] = 0.06
    # Isolated high confidence on two fingers must not fill the gap between them.
    chin[34:71, 350:420] = 0
    neck[34:71, 350:420] = 1
    for channel in (neck, chin, hair, jacket, person):
        channel.setflags(write=False)
    matte = SemanticMatte(jacket, person, 0.01, body_skin=neck, face_skin=chin, hair=hair)
    alpha = _color_match_body_alpha(image, matte)
    assert alpha is not None
    assert np.min(alpha[65:85, 40:50]) == 255
    assert np.max(alpha[73:75, [130, 215, 300, 385]]) == 0
    assert np.max(alpha[73:75, [88, 173, 258, 343]]) == 0


def test_distant_skin_candidates_do_not_protect_the_space_between_them() -> None:
    from portrait_craft.core.pipeline_color_match import _color_match_body_alpha
    from portrait_craft.retouch.clothing import SemanticMatte

    rgb = np.full((72, 112, 3), (211, 164, 103), dtype=np.uint8)
    face = np.zeros(rgb.shape[:2], dtype=np.float32)
    hands = np.zeros_like(face)
    face[6:27, 42:77] = 0.97
    hands[43:65, 34:65] = 0.95
    matte = SemanticMatte(np.zeros_like(face), np.ones_like(face), 0.0, body_skin=hands, face_skin=face)
    alpha = _color_match_body_alpha(rgb, matte)
    assert alpha is not None and int(alpha[12, 52]) == int(alpha[56, 44]) == 255
    assert not np.any(alpha[31:40])


@pytest.mark.parametrize("method", ["reinhard", "lut_3d", "neural_lut"])
@pytest.mark.parametrize("area", ["background", "subject"])
async def test_selected_match_area_agrees_across_fit_native_and_png(
    tmp_path: Path, method: str, area: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.core.models import ColorMatchSettings, PreviewCropRect

    source, ref = tmp_path / "source.tiff", tmp_path / "reference.png"
    x, y = np.meshgrid(np.linspace(0, 1, 389), np.linspace(0, 1, 245))
    rgb = np.stack([0.12 + 0.43 * x, 0.23 + 0.41 * y, 0.23 + 0.27 * (1 - y * x)], axis=2)
    tifffile.imwrite(
        source, np.rint(rgb * 65535).astype(np.uint16), photometric="rgb", metadata=None,
        extratags=[(34675, "B", len(SRGB_ICC), SRGB_ICC, False)],
    )
    Image.fromarray(np.rint((rgb + [0.17, 0.09, -0.07]) * 255).astype(np.uint8)).save(ref)

    def matte(pixels, **kwargs):
        alpha = np.zeros(pixels.shape[:2], dtype=np.float32)
        alpha[:, :alpha.shape[1] // 2] = 1
        return alpha

    provider = _provider()
    monkeypatch.setattr(provider.subject_masker, "matte", matte)
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True, update={
        "create_psd": False, "create_proof": False, "export_format": "png", "export_bit_depth": 16,
    })
    preset.adjustments.color = ColorAdjustments(exposure=0.11, temperature=-0.08)
    settings = ColorMatchSettings(
        reference_path=str(ref), method=method, match_area=area, region_match=True, histogram_match=True,
        protect_skin=False, tone_strength=0.52, color_strength=0.88,
    )
    _, plain = await pipeline.render_full_precision_pair(source, preset)
    _, result = await pipeline.render_full_precision_pair(source, preset, color_match_settings=settings)
    locked = matte(plain.rgb) == int(area == "background")
    np.testing.assert_array_equal(result.rgb[locked], plain.rgb[locked])
    assert np.mean(np.abs(result.rgb[~locked] - plain.rgb[~locked])) > 0.005
    expected = np.asarray(result.to_image())
    for rect in (None, PreviewCropRect(x=0.71, y=0.07, width=0.21, height=0.7),
                 PreviewCropRect(x=0.08, y=0.29, width=0.17, height=0.46)):
        luts = []
        detail = await pipeline.render_preview_details(
            str(source), preset, color_match_settings=settings, include_semantic_mask=False,
            full_resolution_roi=rect is not None, crop_rect=rect, capture_color_lut=luts,
        )
        assert not luts
        if rect is None:
            np.testing.assert_array_equal(np.asarray(detail.after), expected)
        else:
            assert detail.full_resolution_roi and detail.roi_box
            left, top, width, height = detail.roi_box
            np.testing.assert_array_equal(np.asarray(detail.after), expected[top:top + height, left:left + width])

    match = await pipeline.resolve_color_match(settings)
    output = await pipeline.process_image(source, tmp_path / "delivery", preset, ComputeMode.LOCAL, match)
    assert output.output_export_path
    saved = read_working_srgb(Path(output.output_export_path)).rgb
    np.testing.assert_allclose(saved, result.rgb, atol=1 / 65535, rtol=0)


def test_match_area_lut_export_rejects_local_edits_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from portrait_craft.api.app import create_app

    container = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    )

    async def unexpected(*args, **kwargs):
        pytest.fail("Unsupported local LUT requests must not decode or segment any photos")

    monkeypatch.setattr(container.pipeline, "resolve_color_match", unexpected)
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        for area in ("subject", "background"):
            response = client.post(
                "/api/color-match/export-lut",
                json={
                    "color_match": {"reference_path": str(tmp_path / "ref.tiff"), "match_area": area},
                    "input_path": str(tmp_path / "source.tiff"), "save_to_library": True,
                },
            )
            assert response.status_code == 422
            assert "局部追色" in response.json()["detail"]


def test_match_area_liquify_displacement_is_independent_of_crop_origin() -> None:
    from portrait_craft.core.edit_settings import BrushStroke, ManualLiquifyStroke
    from portrait_craft.retouch.liquify import (
        build_manual_liquify_displacement,
        compose_inverse_displacements,
    )

    size = (697, 523)
    moves = [
        ManualLiquifyStroke(points=[(0.21, 0.53), (0.36, 0.56)], radius=0.18, strength=0.87),
        ManualLiquifyStroke(points=[(0.41, 0.38), (0.31, 0.47), (0.23, 0.63)], radius=0.127, strength=0.81),
        ManualLiquifyStroke(mode="reconstruct", points=[(0.28, 0.39), (0.37, 0.48)], radius=0.091),
    ]
    freeze = [BrushStroke(points=[(0.32, 0.38), (0.29, 0.58)], size=0.038, flow=0.92)]
    patch = build_manual_liquify_displacement(size, moves, freeze)
    assert patch is not None
    x, y, right, bottom = patch.bounds
    w, h = size
    fields = np.zeros((h, w, 3), dtype=np.float32)
    fields[y:bottom, x:right] = np.stack([patch.dx, patch.dy, patch.affected], axis=-1)
    rng = np.random.default_rng(792)
    first = rng.uniform(-2, 2, (h, w)).astype(np.float32)
    dx, dy = compose_inverse_displacements(first, -first, fields[..., 0], fields[..., 1])
    for bounds in ((4, 17, 602, 492), (23, 42, 596, 493), (101, 177, 283, 282)):
        sub = build_manual_liquify_displacement(size, moves, freeze, roi_bounds=bounds)
        assert sub is not None
        a, b, c, d = bounds
        box = np.s_[b:d, a:c]
        np.testing.assert_array_equal(np.stack([sub.dx, sub.dy, sub.affected], axis=-1), fields[box])
        # Compare the interior where both the whole image and patch include all interpolation taps.
        tx, ty = compose_inverse_displacements(first[box], -first[box], sub.dx, sub.dy)
        check = np.s_[48:-48, 48:-48]
        np.testing.assert_array_equal(tx[check], dx[box][check])
        np.testing.assert_array_equal(ty[check], dy[box][check])


@pytest.mark.parametrize("auto_light", [False, True])
async def test_match_area_follows_liquify_and_never_reuses_an_exposure_dependent_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, auto_light: bool,
) -> None:
    from portrait_craft.core.edit_settings import ManualLiquifyStroke
    from portrait_craft.core.models import ColorMatchSettings, PreviewCropRect

    source, reference = tmp_path / "photo.png", tmp_path / "sample.png"
    x, y = np.meshgrid(np.linspace(0, 1, 389), np.linspace(0, 1, 245))
    rgb = np.stack([0.12 + 0.43 * x, 0.23 + 0.41 * y, 0.23 + 0.27 * (1 - y * x)], axis=2)
    Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(source)
    Image.fromarray(np.rint((rgb + [0.19, 0.13, -0.11]) * 255).astype(np.uint8)).save(reference)
    provider = _provider()
    calls = []

    def matte(pixels, **kwargs):
        calls.append(pixels.copy())
        return (pixels[..., 0] < 86).astype(np.float32)

    monkeypatch.setattr(provider.subject_masker, "matte", matte)
    pipeline = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    match = ColorMatchSettings(
        reference_path=str(reference), method="lut_3d", match_area="background", histogram_match=True,
        protect_skin=False, tone_strength=0.56, color_strength=0.93,
    )
    preset = get_preset("child_safe").model_copy(deep=True)
    if not auto_light:
        preset.strengths.shadow_lift = preset.strengths.highlight_recovery = preset.strengths.warmth_shift = 0
    preset.adjustments.liquify_strokes = [
        ManualLiquifyStroke(points=[(0.41, 0.53), (0.56, 0.56)], radius=0.26, strength=0.87),
    ]
    await pipeline.resolve_color_match(match)
    calls.clear()
    cropped = PreviewCropRect(x=0.27, y=0.35, width=0.46, height=0.42)
    for gain in (0.84, -0.85, 0.0):
        preset.adjustments.color = ColorAdjustments(exposure=gain, temperature=gain * 0.28)
        _, frame = await pipeline.render_full_precision_pair(source, preset, color_match_settings=match)
        expected = analysis_rgb8(frame.rgb)
        for rect in (None, cropped):
            preview = await pipeline.render_preview_details(
                str(source), preset, color_match_settings=match, include_semantic_mask=False,
                full_resolution_roi=rect is not None, crop_rect=rect,
            )
            if rect is None:
                np.testing.assert_array_equal(np.asarray(preview.after), expected)
            else:
                assert preview.full_resolution_roi and preview.roi_box
                a, b, w, h = preview.roi_box
                np.testing.assert_array_equal(np.asarray(preview.after), expected[b:b + h, a:a + w])
    # One export per exposure, one fit, one native. No stale keys after the first edit.
    assert len(calls) == 5
    assert np.max(np.abs(calls[0].astype(int) - np.rint(rgb * 255))) >= 8
    for pixels in calls[1:]:
        np.testing.assert_array_equal(pixels, calls[0])

    # Restoration changes the ungraded input to the warp. Vary just that
    # stage while reusing the previous exposure, geometry and reference.
    def restore(pixels, settings, **kwargs):
        return pixels * (1.0 - 0.004 * settings.strength), "controlled"

    monkeypatch.setattr("portrait_craft.core.pipeline.apply_ai_restore", restore)
    monkeypatch.setattr("portrait_craft.core.pipeline_roi.apply_ai_restore", restore)
    preset.adjustments.restore.mode = "denoise"
    for strength in (31.0, 68.0, 0.0):
        preset.adjustments.restore.strength = strength
        _, frame = await pipeline.render_full_precision_pair(source, preset, color_match_settings=match)
        result = analysis_rgb8(frame.rgb)
        fit = await pipeline.render_preview_details(
            str(source), preset, color_match_settings=match, include_semantic_mask=False,
        )
        np.testing.assert_array_equal(np.asarray(fit.after), result)
        native = await pipeline.render_preview_details(
            str(source), preset, color_match_settings=match, include_semantic_mask=False,
            full_resolution_roi=True, crop_rect=cropped,
        )
        assert native.roi_box
        a, b, w, h = native.roi_box
        np.testing.assert_array_equal(np.asarray(native.after), result[b:b + h, a:a + w])
    assert len({int(frame.sum()) for frame in calls}) == 3


async def test_flyaway_restore_and_liquify_use_the_same_matte_for_preview_roi_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.core import pipeline, pipeline_roi
    from portrait_craft.core.edit_settings import (
        LocalAdjustment,
        LocalToneAdjustments,
        ManualLiquifyStroke,
    )
    from portrait_craft.core.models import PreviewCropRect
    from portrait_craft.retouch.liquify import (
        apply_displacement_single_remap,
        build_manual_liquify_displacement,
    )

    h, w = 169, 257
    y, x = np.ogrid[:h, :w]
    pixels = np.zeros((h, w, 3), np.uint8)
    pixels[..., 0] = 92 + x * 0.22 + 73 * ((x > 116) & (x < 139))
    pixels[..., 1] = 108 + y * 0.43
    pixels[..., 2] = 132
    path = tmp_path / "portrait.png"
    Image.fromarray(pixels).save(path)
    calls = []

    def subject(rgb, **_kwargs):
        calls.append(rgb.copy())
        return np.clip((rgb[..., 0].astype(np.float32) - 70) / 100, 0, 1)

    def restore(rgb, settings, **_kwargs):
        return rgb * (1.0 - 0.004 * settings.strength), "test"

    provider = _provider()
    monkeypatch.setattr(provider.subject_masker, "matte", subject)
    monkeypatch.setattr(pipeline, "apply_ai_restore", restore)
    monkeypatch.setattr(pipeline_roi, "apply_ai_restore", restore)
    pipe = create_container(
        data_dir=tmp_path / "work", read_roots=[tmp_path], write_roots=[tmp_path],
        local_compute=provider,
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    preset.strengths.shadow_lift = preset.strengths.highlight_recovery = preset.strengths.warmth_shift = 0
    stroke = ManualLiquifyStroke(points=[(0.47, 0.34), (0.66, 0.36)], radius=0.27, strength=0.96)
    patch = build_manual_liquify_displacement((w, h), [stroke], [])
    layer = LocalAdjustment(
        id="subject", mask_type="subject", feather=0.0,
        adjustments=LocalToneAdjustments(exposure=0.74),
    )
    settings = EditSettings(liquify_strokes=[stroke], local_adjustments=[layer])
    preset.adjustments = settings
    settings.restore.mode = "denoise"
    settings.facial_details.outer_flyaway_removal.enabled = True
    settings.facial_details.outer_flyaway_removal.strength = 0.3
    settings.background.exposure = 0.83
    rect = PreviewCropRect(x=0.29, y=0.21, width=0.46, height=0.51)
    keys = []
    for strength, exposure in ((0, 0.0), (30, 0.21), (70, -0.26), (70, 0.23), (0, 0.0)):
        settings.restore.strength = strength
        settings.color.exposure = exposure
        clean = analysis_rgb8(restore(pixels.astype(np.float32) / 255, settings.restore)[0])
        aligned = apply_displacement_single_remap(
            clean, patch.dx, patch.dy, patch.affected, bounds=patch.bounds,
        )
        calls.clear()
        _, master = await pipe.render_full_precision_pair(path, preset)
        assert any(np.array_equal(call, aligned) for call in calls)
        expected = analysis_rgb8(master.rgb)
        fit = await pipe.render_preview_details(str(path), preset, include_semantic_mask=False)
        keys.append(fit.semantic_mask_key)
        np.testing.assert_array_equal(np.asarray(fit.after), expected)
        detail = await pipe.render_preview_details(
            str(path), preset, include_semantic_mask=False, full_resolution_roi=True, crop_rect=rect,
        )
        assert detail.full_resolution_roi
        left, top, width, height = detail.roi_box
        np.testing.assert_array_equal(np.asarray(detail.after), expected[top:top + height, left:left + width])
    assert len(set(keys[:3])) == 3
    assert keys[0] == keys[-1] and keys[2] == keys[3]
    pipe.clear_preview_cache()


async def test_deferred_subject_mask_requires_the_displayed_geometry_after_prefetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.core.edit_settings import ManualLiquifyStroke

    source, neighbor = tmp_path / "first.png", tmp_path / "second.png"
    rgb = np.full((139, 205, 3), (48, 93, 168), np.uint8)
    rgb[36:87, 83:112] = (210, 57, 86)
    Image.fromarray(rgb).save(source)
    Image.fromarray(rgb[:, ::-1]).save(neighbor)
    provider = _provider()
    monkeypatch.setattr(provider.subject_masker, "matte", lambda pixels, **kw: (pixels[..., 0] > 160).astype(np.float32))
    pipe = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path],
        local_compute=provider,
    ).pipeline
    pipe._preview_cache_size = 1
    preset = get_preset("child_safe").model_copy(deep=True)
    preset.adjustments.liquify_strokes = [
        ManualLiquifyStroke(points=[(0.44, 0.41), (0.64, 0.45)], radius=0.29, strength=0.98),
    ]
    first = await pipe.render_preview_details(str(source), preset, include_semantic_mask=False)
    key = first.semantic_mask_key
    assert key
    expected = await pipe.render_preview_semantic_mask(str(source), preset, key)
    assert expected
    for path in (neighbor, source):
        warm = await pipe.prefetch_preview(str(path))
        assert warm["warmed"] and not warm["cached"]
    # An identical source hash alone cannot locate the displaced silhouette.
    delayed = await pipe.render_preview_semantic_mask(str(source), preset, key)
    refresh = await pipe.render_preview_details(str(source), preset)
    assert refresh.semantic_mask_key == key
    assert delayed is None
    assert refresh.semantic_mask == expected
    assert await pipe.render_preview_semantic_mask(str(source), preset, key) == expected
    await pipe.render_preview_details(str(source), get_preset("child_safe"), include_semantic_mask=False)
    assert await pipe.render_preview_semantic_mask(str(source), preset, key) is None


@pytest.mark.parametrize("invalidate", ["source", "eviction", "geometry", "refresh"])
async def test_deferred_mask_rechecks_fit_preview_after_computation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalidate: str,
) -> None:
    from dataclasses import replace

    from portrait_craft.core import pipeline

    source = tmp_path / "portrait.png"
    Image.new("RGB", (153, 119), (63, 122, 176)).save(source)
    pipe = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path],
        local_compute=_provider(),
    ).pipeline
    preset = get_preset("child_safe")
    preview = await pipe.render_preview_details(str(source), preset, include_semantic_mask=False)
    key = preview.semantic_mask_key
    assert key
    build = pipeline.build_packed_semantic_mask_b64
    results = []

    def invalidate_during_build(entry, *args, **kwargs):
        packed = build(entry, *args, **kwargs)
        results.append(packed)
        if invalidate == "source":
            Image.new("RGB", (181, 103), (112, 122, 176)).save(source)
        elif invalidate == "eviction":
            with pipe._preview_cache_lock:
                pipe._preview_cache.popitem()
        else:
            with entry.lock:
                current = entry.semantic_geometry
                assert current is not None
                updated = current.key if invalidate == "refresh" else ("new-pose",)
                entry.semantic_geometry = replace(current, key=updated)
        return packed

    monkeypatch.setattr(pipeline, "build_packed_semantic_mask_b64", invalidate_during_build)
    response = await pipe.render_preview_semantic_mask(str(source), preset, key)
    assert len(results) == 1 and results[0]
    assert response == (results[0] if invalidate == "refresh" else None)
    assert not pipe._semantic_mask_builds


async def test_prefetch_drops_a_source_replaced_while_analyzing_faces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "editing.png"
    Image.new("RGB", (153, 119), (40, 100, 170)).save(source)
    pipe = create_container(
        data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path],
        local_compute=_provider(),
    ).pipeline
    build = pipe._build_fit_entry
    runs = []

    def save_during_analysis(decoded):
        entry = build(decoded)
        runs.append(entry.native_size)
        if len(runs) == 1:
            Image.new("RGB", (167, 127), (207, 112, 18)).save(source)
        return entry

    monkeypatch.setattr(pipe, "_build_fit_entry", save_during_analysis)
    old = await pipe.prefetch_preview(str(source))
    assert old["cancelled"] and not old["warmed"] and not pipe._preview_cache
    new = await pipe.prefetch_preview(str(source))
    assert new["warmed"] and not new["cancelled"]
    entry = await pipe._get_or_build_preview_entry(source)
    assert runs == [(153, 119), (167, 127)] and entry.native_size == runs[-1]


async def test_color_pick_in_the_loupe_keeps_single_pixel_detail_without_caching_click_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.core.edit_settings import (
        Framing,
        LocalAdjustment,
        LocalToneAdjustments,
        RangeMaskSettings,
    )
    from portrait_craft.core.models import PreviewCropRect
    from portrait_craft.retouch import local_masks

    h, w = 597, 2127
    pixels = np.full((h, w, 3), [27, 59, 128], dtype=np.uint8)
    x, y = 1084, 300
    pixels[:, x] = [239, 48, 51]
    path = tmp_path / "stripe.png"
    Image.fromarray(pixels).save(path)
    pipe = create_container(
        data_dir=tmp_path / "work", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    target = LocalAdjustment(
        id="chosen", invert=True, range_mask=RangeMaskSettings(mode="color", tolerance=6),
        adjustments=LocalToneAdjustments(exposure=-1.3),
    )
    preset.adjustments = EditSettings(
        framing=Framing(rotation=90, flip_horizontal=True),
        local_adjustments=[
            LocalAdjustment(id="prior", invert=True, adjustments=LocalToneAdjustments(hue_shift=17)),
            target,
            LocalAdjustment(id="later", invert=True, adjustments=LocalToneAdjustments(saturation=-0.8)),
        ],
    )
    # Clockwise rotation followed by a horizontal flip transposes the grid.
    point = (y / (h - 1), x / (w - 1))
    rect = PreviewCropRect(x=0.4, y=0.48, width=0.2, height=0.06)
    records = []
    rasterize = local_masks.rasterize_local_mask

    def record(layer, *args, **kwargs):
        mask = rasterize(layer, *args, **kwargs)
        if layer.id == target.id:
            ox, oy = kwargs["origin"]
            records.append((kwargs["source_rgb"][y - oy, x - ox].copy(), mask[y - oy, x - ox]))
        return mask

    monkeypatch.setattr(local_masks, "rasterize_local_mask", record)
    await pipe.render_preview_details(str(path), preset, crop_rect=rect, full_resolution_roi=True)
    entry = await pipe._get_or_build_fullres_entry(path)
    initial_tiles = list(entry.retouch_roi_cache)
    assert initial_tiles
    fit = await pipe.sample_local_color(path, preset, target.id, point)
    native = await pipe.sample_local_color(path, preset, target.id, point, full_resolution_roi=True)
    assert len(records) == 1
    np.testing.assert_allclose(native, records[0][0], atol=2e-6)
    assert np.max(np.abs(np.array(fit) - native)) > 0.1
    for corner in ((0.0, 0.0), (1.0, 1.0)):
        sampled = await pipe.sample_local_color(path, preset, target.id, corner, full_resolution_roi=True)
        assert all(0 <= channel <= 1 for channel in sampled)
    assert list(entry.retouch_roi_cache) == initial_tiles
    target.range_mask.target_rgb = native
    tile = await pipe.render_preview_details(
        str(path), preset, crop_rect=rect, full_resolution_roi=True, local_mask_layer_id=target.id,
    )
    assert len(records) == 2 and records[1][1] == 1.0
    assert tile.roi_box and tile.local_mask and tile.local_mask.size == tile.after.size
    left, top, _, _ = tile.roi_box
    alpha = np.asarray(tile.local_mask.getchannel("A"))
    assert alpha[x - top, y - left] == 143
    assert alpha[x - top - 1, y - left] == alpha[x - top + 1, y - left] == 0


@pytest.mark.parametrize("native", [False, True])
async def test_color_pick_prepares_only_layers_before_the_selected_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: bool,
) -> None:
    from portrait_craft.core import pipeline, pipeline_roi
    from portrait_craft.core.edit_settings import (
        LocalAdjustment,
        LocalToneAdjustments,
        RangeMaskSettings,
    )

    path = tmp_path / "layers.png"
    Image.new("RGB", (257, 199), (153, 84, 37)).save(path)
    calls = []

    def subject(pixels, **kwargs):
        calls.append("subject")
        return np.ones(pixels.shape[:2], dtype=np.float32)

    def meter(pixels):
        calls.append("airlight")
        return (0.8, 0.85, 0.9)

    provider = _provider()
    monkeypatch.setattr(provider.subject_masker, "matte", subject)
    monkeypatch.setattr(pipeline, "estimate_atmospheric_light", meter)
    monkeypatch.setattr(pipeline_roi, "estimate_atmospheric_light", meter)
    pipe = create_container(
        data_dir=tmp_path / "state", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    preset.strengths.shadow_lift = preset.strengths.highlight_recovery = preset.strengths.warmth_shift = 0
    target = LocalAdjustment(
        id="target", mask_type="subject", range_mask=RangeMaskSettings(mode="color"),
        adjustments=LocalToneAdjustments(dehaze=0.7, exposure=0.8),
    )
    extra = LocalAdjustment(
        id="extra", mask_type="subject", adjustments=LocalToneAdjustments(dehaze=0.5, hue_shift=-71),
    )
    preset.adjustments = EditSettings(local_adjustments=[target, extra])
    original = preset.model_dump_json()
    first = await pipe.sample_local_color(path, preset, target.id, (0.5, 0.5), full_resolution_roi=native)
    assert not calls
    assert original == preset.model_dump_json()
    preset.adjustments.local_adjustments.reverse()
    second = await pipe.sample_local_color(path, preset, target.id, (0.5, 0.5), full_resolution_roi=native)
    assert sorted(calls) == ["airlight", "subject"]
    assert np.max(np.abs(np.array(first) - second)) > 0.1


@pytest.mark.parametrize("warped", [False, True])
async def test_native_local_mask_stays_on_the_visible_tile_during_clone_sampling(
    tmp_path: Path, warped: bool,
) -> None:
    from portrait_craft.core.edit_settings import (
        Framing,
        LocalAdjustment,
        LocalToneAdjustments,
        RadialGradientMask,
        RepairStroke,
    )
    from portrait_craft.core.framing import Frame
    from portrait_craft.core.models import PreviewCropRect

    w, h = 673, 407
    path = tmp_path / "clone.png"
    image = np.full((h, w, 3), [67, 95, 127], dtype=np.uint8)
    image[:, :150] = [221, 177, 105]
    Image.fromarray(image).save(path)
    pipe = create_container(
        data_dir=tmp_path / "work", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    framing = Framing(
        rotation=270, flip_vertical=True, aspect_ratio="free", crop_box=[0.04, 0.08, 0.95, 0.97],
        lens_distortion=12 if warped else 0, perspective_horizontal=-8 if warped else 0,
    )
    target = LocalAdjustment(
        id="chosen", mask_type="radial_gradient", feather=0.81,
        radial_gradient=RadialGradientMask(center=(0.73, 0.49), radii=(0.12, 0.16), feather=0.19),
        adjustments=LocalToneAdjustments(exposure=0.3),
    )
    preset.adjustments = EditSettings(
        framing=framing, local_adjustments=[target],
        repairs=[RepairStroke(kind="clone", source=(0.08, 0.42), points=[(0.74, 0.49)], size=0.075)],
    )
    frame = Frame.create((w, h), framing)
    fx, fy = frame.source_to_framed(w * 0.74, h * 0.49)
    fw, fh = frame.framed_size
    rect = PreviewCropRect(x=fx / fw - 0.07, y=fy / fh - 0.07, width=0.14, height=0.14)
    whole = await pipe.render_preview_details(str(path), preset, local_mask_layer_id=target.id)
    no_mask = await pipe.render_preview_details(str(path), preset, full_resolution_roi=True, crop_rect=rect)
    tile = await pipe.render_preview_details(
        str(path), preset, full_resolution_roi=True, crop_rect=rect, local_mask_layer_id=target.id,
    )
    assert no_mask.local_mask is None and tile.local_mask and tile.roi_box and whole.local_mask
    np.testing.assert_array_equal(np.asarray(tile.after), np.asarray(no_mask.after))
    x, y, tw, th = tile.roi_box
    assert tile.local_mask.size == tile.after.size == (tw, th)
    desired = np.asarray(whole.local_mask.getchannel("A"))[y:y + th, x:x + tw]
    actual = np.asarray(tile.local_mask.getchannel("A"))
    assert desired.max() == 143 and desired.min() == 0
    np.testing.assert_allclose(actual, desired, atol=1)


async def test_native_mask_shows_feathered_edges_before_any_local_adjustment(tmp_path: Path) -> None:
    from portrait_craft.core.edit_settings import (
        LocalAdjustment,
        LocalMaskModifier,
        RadialGradientMask,
    )
    from portrait_craft.core.models import PreviewCropRect

    w, h = 700, 500
    path = tmp_path / "neutral.png"
    Image.new("RGB", (w, h), (92, 130, 167)).save(path)
    pipe = create_container(
        data_dir=tmp_path / "work", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=_provider(),
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    layer = LocalAdjustment(
        id="mask", invert=True, modifiers=[
            LocalMaskModifier(
                op="add", kind="radial_gradient", feather=1.0,
                radial_gradient=RadialGradientMask(center=(0.5, 0.5), radii=(0.18, 0.17), feather=0),
            ),
        ],
    )
    preset.adjustments = EditSettings(local_adjustments=[layer])
    whole = await pipe.render_preview_details(str(path), preset, local_mask_layer_id=layer.id)
    tile = await pipe.render_preview_details(
        str(path), preset, local_mask_layer_id=layer.id, full_resolution_roi=True,
        crop_rect=PreviewCropRect(x=0.39, y=0.40, width=0.22, height=0.2),
    )
    assert tile.roi_box and tile.local_mask and whole.local_mask
    x, y, tw, th = tile.roi_box
    desired = np.asarray(whole.local_mask)[y:y + th, x:x + tw]
    assert np.ptp(desired[:, 0, 3]) > 20
    np.testing.assert_array_equal(np.asarray(tile.local_mask), desired)


async def test_native_neutral_clothing_mask_reuses_scene_coordinates_while_panning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.core.edit_settings import LocalAdjustment
    from portrait_craft.core.models import PreviewCropRect
    from portrait_craft.retouch.clothing import MediaPipeClothingSegmenter, SemanticMatte

    w, h = 630, 361
    path = tmp_path / "jacket.png"
    Image.new("RGB", (w, h), (91, 75, 63)).save(path)
    provider = _provider()
    segmenter = MediaPipeClothingSegmenter(model_path=Path(__file__))
    recorded = []
    cloth = np.zeros((h, w), dtype=np.float32)
    cloth[73:263, 341:492] = 1
    cloth[117:138, 374:406] = 0
    cloth.setflags(write=False)

    def matte(pixels, **kwargs):
        recorded.append(pixels.shape)
        return SemanticMatte(cloth, np.ones_like(cloth), 0.1, body_skin=np.zeros_like(cloth))

    monkeypatch.setattr(segmenter, "matte", matte)
    monkeypatch.setattr(provider, "clothing_segmenter", segmenter)
    monkeypatch.setattr(provider.subject_masker, "matte", lambda pixels, **kw: np.ones(pixels.shape[:2], np.float32))
    pipe = create_container(
        data_dir=tmp_path / "work", read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider,
    ).pipeline
    preset = get_preset("child_safe").model_copy(deep=True)
    preset.strengths.body_skin_tone = 0
    layer = LocalAdjustment(id="jacket", mask_type="clothing")
    preset.adjustments = EditSettings(local_adjustments=[layer])
    for left in (0.46, 0.56):
        crop = PreviewCropRect(x=left, y=0.21, width=0.24, height=0.39)
        tile = await pipe.render_preview_details(
            str(path), preset, full_resolution_roi=True, crop_rect=crop, local_mask_layer_id=layer.id,
        )
        assert tile.roi_box and tile.local_mask
        x, y, tw, th = tile.roi_box
        desired = cloth[y:y + th, x:x + tw] * 143
        np.testing.assert_array_equal(np.asarray(tile.local_mask.getchannel("A")), desired)
    assert recorded == [(h, w, 3)]
