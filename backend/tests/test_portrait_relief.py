"""Portrait tone should remove local unevenness without flattening facial relief."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from portrait_craft.compute.local_provider import LocalComputeProvider, grade_portrait_precision
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import resolve_preset
from portrait_craft.retouch import foundation_vision
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.skin_layers import apply_neutral_gray, render_neutral_gray_psd_canvas
from portrait_craft.retouch.skin_sculpt import sculpt_skin_bands
from portrait_craft.retouch.tonal_math import rgb_to_lab


@pytest.mark.parametrize("neural", [False, True])
def test_neutral_gray_distinguishes_round_patches_from_directional_shading(
    monkeypatch: pytest.MonkeyPatch, neural: bool,
) -> None:
    class Model:
        def predict_nafnet_face_sculpt(self, rgb, weights, normals):
            if not neural:
                return None
            return np.full_like(weights, 0.53), None

    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", Model)
    y, x = np.mgrid[-128:128, -128:128].astype(np.float32) / 256
    skin = np.where(x**2 + y**2 < 0.46**2, 255, 0).astype(np.uint8)
    skin[95:102, 55:90] = 0

    def center_shift(radius_x: float, radius_y: float, amplitude: float) -> float:
        shape = amplitude * np.exp(-((x / radius_x) ** 2 + (y / radius_y) ** 2))
        src = (0.54 + 0.12 * x - 0.08 * y + shape)[..., None] + np.array(
            [0.14, 0, -0.09], dtype=np.float32,
        )
        result = apply_neutral_gray(src, skin, 1.0)
        np.testing.assert_array_equal(result[skin == 0], src[skin == 0])
        np.testing.assert_allclose(
            result[..., 0] - result[..., 1], src[..., 0] - src[..., 1], atol=1e-7,
        )
        return float(result[128, 128, 1] - src[128, 128, 1])

    patch = center_shift(0.046, 0.046, -0.085)
    assert patch > 0.027
    assert 0.0 < center_shift(0.17, 0.046, -0.085) < patch * 0.48
    assert abs(center_shift(0.17, 0.14, -0.085)) < 0.011
    assert abs(center_shift(0.037, 0.18, 0.10)) < 0.014
    assert abs(center_shift(0.18, 0.17, 0.10)) < 0.009


def test_neutral_gray_resists_an_opposing_sculpt_shadow_only_on_compact_patches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Model:
        def predict_nafnet_face_sculpt(self, rgb, weights, normals):
            return np.full_like(weights, 0.45), None

    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", Model)
    y, x = np.mgrid[-128:128, -128:128].astype(np.float32)
    skin = np.full(x.shape, 255, np.uint8)

    def lift(width: float) -> float:
        value = 0.71 - 0.13 * np.exp(-((x / width) ** 2 + (y / 12) ** 2))
        rgb = np.repeat(value[..., None], 3, axis=2)
        correction = apply_neutral_gray(rgb, skin, 0.85) - rgb
        return float(correction[120:136, 120:136, 0].mean())

    assert lift(12) > 0.018
    assert abs(lift(70)) < 0.010


def test_neutral_gray_psd_encodes_the_same_shading_decisions() -> None:
    y, x = np.mgrid[-100:100, -100:100].astype(np.float32)
    light = 0.52 - 0.082 * np.exp(-(x**2 + y**2) / 150.0)
    rgb = np.repeat(light[..., None], 3, axis=2)
    mask = np.where(x**2 + y**2 < 85**2, 255, 0).astype(np.uint8)
    strength = 0.76
    canvas = render_neutral_gray_psd_canvas(rgb, [((0, 0, 200, 200), mask, strength)])
    assert canvas is not None
    layer = canvas[..., 0].astype(np.float32) / 255
    response = np.where(layer > 0.5, np.sqrt(light) - light, light * (1 - light))
    simulated = light + 2 * (layer - 0.5) * response
    rendered = apply_neutral_gray(rgb, mask, strength)
    np.testing.assert_allclose(rendered[..., 1], simulated, atol=0.0011)
    assert canvas[100, 100, 0] > 138
    np.testing.assert_array_equal(apply_neutral_gray(rgb, mask, 0.0), rgb)


def test_skin_highlight_curve_preserves_chroma_and_rolls_off_monotonically() -> None:
    provider = LocalComputeProvider()
    preset = resolve_preset("natural_portrait", {
        "shadow_lift": 0.0, "warmth_shift": 0.0, "highlight_recovery": 1.0,
    })
    gray = np.linspace(0, 1, 2048, dtype=np.float32)
    image = np.broadcast_to(gray[None, :, None], (3, gray.size, 3)).copy()
    image[1, :4] = ((0.92, 0.66, 0.52), (0.99, 0.85, 0.78), (1.0, 0.86, 0.77), (1, 0, 0))
    skin = np.ones_like(image[..., 0])
    skin[2] = 0.0
    output = provider.color_grade_precision(WorkingImage(image.copy()), preset, skin_matte=skin)
    assert np.min(np.diff(output.rgb[0, :, 0])) > 0
    assert 0.86 < output.rgb[0, -1, 0] < 0.91
    np.testing.assert_array_equal(output.rgb[1, 0], image[1, 0])
    assert output.rgb[1, 1, 0] < 0.97
    np.testing.assert_allclose(np.diff(output.rgb[1, :4], axis=-1), np.diff(image[1, :4], axis=-1), atol=1e-7)
    np.testing.assert_array_equal(output.rgb[2], image[2])


@pytest.mark.parametrize("warmth", [-0.08, 0.07, 0.35])
def test_grade_does_not_clip_a_warm_channel_after_local_shadow_lift(warmth: float) -> None:
    preset = resolve_preset("natural_portrait", {"warmth_shift": warmth, "shadow_lift": 0.32})
    rgb = np.full((2, 256, 3), (0.95, 0.55, 0.39), np.float32)
    rgb[..., 0] = np.linspace(0.88, 1.0, 256, dtype=np.float32)
    before = rgb.copy()
    skin = np.ones((2, 256), np.float32)
    skin[1, :] = 0
    graded = LocalComputeProvider().color_grade_precision(
        WorkingImage(rgb), preset, subject_matte=skin, skin_matte=skin,
    ).rgb
    assert 0.95 < graded[0, -1, 0] < 0.998
    assert np.min(np.diff(graded[0, :, 0])) > 0
    np.testing.assert_array_equal(rgb, before)
    np.testing.assert_array_equal(graded[1], before[1])
    # At the boundary of the display gamut some chroma must be traded
    # for headroom. Hue and local brightness variation should stay intact.
    red_green = before[0, :, 0] - before[0, :, 1] + 0.045 * warmth
    red_blue = before[0, :, 0] - before[0, :, 2] + 0.11 * warmth
    after_rg = graded[0, :, 0] - graded[0, :, 1]
    after_rb = graded[0, :, 0] - graded[0, :, 2]
    np.testing.assert_allclose(after_rg / after_rb, red_green / red_blue, atol=3e-7)
    np.testing.assert_array_less(red_blue * 0.89, after_rb)
    unrolled = preset.model_copy(deep=True)
    unrolled.strengths.highlight_recovery = 0.0
    reference = LocalComputeProvider().color_grade_precision(
        WorkingImage(rgb), unrolled, subject_matte=skin, skin_matte=skin,
    ).rgb
    valid = reference[0, :, 0] < 0.9999
    weights = np.array([0.2126, 0.7152, 0.0722])
    np.testing.assert_allclose(graded[0, valid] @ weights, reference[0, valid] @ weights, atol=1e-7)


@pytest.mark.parametrize("highlight", [0.0, 0.28])
def test_each_face_uses_its_own_shadow_reference_even_in_a_tiny_crop(highlight: float) -> None:
    provider = LocalComputeProvider()
    preset = resolve_preset("natural_portrait", {
        "shadow_lift": 0.5, "warmth_shift": 0.0, "highlight_recovery": highlight,
    })
    source = np.full((423, 312, 3), 0.37, np.float32)
    faces = []
    for x, level in ((32, 0.34), (180, 0.72)):
        mask = np.zeros(source.shape[:2], np.uint8)
        mask[21:401, x:x + 96] = 255
        source[mask > 0] = level
        source[179:220, x + 40:x + 60] = 0.50
        source[187:202, x + 44:x + 48] = 0
        faces.append(AnalyzedFace(
            np.zeros((478, 2), np.float32), mask, (x, 21, x + 96, 401),
        ))
    before = WorkingImage(source.copy())
    subject = np.ones_like(source[..., 0])
    full = grade_portrait_precision(
        provider, before, preset, source=before, faces=faces, subject_matte=subject,
    )
    assert full.rgb[185, 84, 0] > full.rgb[185, 232, 0] + 0.025
    np.testing.assert_array_equal(full.rgb[192, 77], 0.0)
    for left, top, w, h in ((79, 184, 3, 3), (190, 170, 91, 213), (30, 65, 215, 352)):
        box = np.s_[top:top + h, left:left + w]
        patch = grade_portrait_precision(
            provider, WorkingImage(source[box].copy()), preset, source=before,
            faces=faces, subject_matte=subject[box], origin=(left, top),
        )
        np.testing.assert_array_equal(patch.rgb, full.rgb[box])
    np.testing.assert_array_equal(before.rgb, source)


def test_meter_before_geometry_and_relight_the_corresponding_warped_region() -> None:
    provider = LocalComputeProvider()
    preset = resolve_preset("natural_portrait", {
        "shadow_lift": 0.6, "warmth_shift": 0.0, "highlight_recovery": 0.0,
    })
    rgb = np.full((100, 300, 3), 0.81, np.float32)
    rgb[:, :100] = 0.36
    src = WorkingImage(rgb)
    image = WorkingImage(np.full_like(rgb, 0.55))
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[10:90, 10:90] = 255
    points = np.zeros((478, 2), np.float32)
    face = AnalyzedFace(points, mask, (10, 10, 90, 90))
    moved = AnalyzedFace(points, np.roll(mask, 200, axis=1), (210, 10, 290, 90))
    subject = np.ones_like(mask, np.float32)

    original = grade_portrait_precision(
        provider, image, preset, source=src, faces=[face], subject_matte=subject,
    )
    shifted = grade_portrait_precision(
        provider, image, preset, source=src, faces=[moved], subject_matte=subject, source_faces=[face],
    )
    np.testing.assert_array_equal(shifted.rgb[:, 200:], original.rgb[:, :100])
    assert shifted.rgb[30, 240, 0] > shifted.rgb[30, 40, 0]


def test_shadow_metering_keeps_local_midtone_detail_and_does_not_spread_to_clothes() -> None:
    provider = LocalComputeProvider()
    preset = resolve_preset("natural_portrait", {
        "shadow_lift": 0.45, "warmth_shift": 0.0, "highlight_recovery": 0.0,
    })
    rgb = np.full((132, 200, 3), 0.52, np.float32)
    rgb[:, 1::2] += 0.012
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[12:120, 32:144] = 255
    face = AnalyzedFace(np.zeros((478, 2), np.float32), mask, (32, 12, 144, 120))
    image = WorkingImage(rgb)
    subject = np.ones_like(mask, np.float32)
    normal = provider.color_grade_precision(image, preset, subject_matte=subject)
    guided = grade_portrait_precision(
        provider, image, preset, source=image, faces=[face], subject_matte=subject,
    )
    assert guided.rgb[40, 81, 1] - guided.rgb[40, 80, 1] > 0.011
    assert guided.rgb[40, 80, 1] > 0.54
    np.testing.assert_array_equal(guided.rgb[mask == 0], normal.rgb[mask == 0])


@pytest.mark.parametrize("size", [210, 420])
def test_high_texture_setting_spares_clean_relief_but_keeps_crease_and_patch_correction(size: int) -> None:
    y, x = np.mgrid[:size, :size].astype(np.float32) / size
    relief = 8.0 * np.cos(2 * np.pi * x / 0.068) * np.sin(2 * np.pi * y / 0.095)
    image = np.rint(relief[..., None] + np.array([189, 138, 110], np.float32)).astype(np.uint8)
    mask = np.where((x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.46**2, 255, 0).astype(np.uint8)
    spot = (round(0.66 * size), round(0.53 * size))
    line_y = round(size * 0.64)
    cv2.circle(image, spot, round(0.025 * size), (181, 107, 94), -1)
    cv2.line(
        image, (round(0.37 * size), line_y), (round(0.62 * size), line_y),
        (127, 83, 68), max(1, round(size * 0.006)),
    )
    clean = (x > 0.21) & (x < 0.79) & (y > 0.24) & (y < 0.44)
    before = rgb_to_lab(image)[..., 0]
    retained = []
    for texture in (0.72, 0.88, 0.95):
        result = sculpt_skin_bands(
            image, mask, face_width=size * 0.89, smooth_mid_strength=0.34,
            wrinkle_strength=0.5, preserve_texture=texture,
        )
        light = rgb_to_lab(result)[..., 0]
        retained.append(float(light[clean].std() / before[clean].std()))
        assert light[line_y, size // 2] > before[line_y, size // 2] + 7
        assert light[spot[1], spot[0]] > before[spot[1], spot[0]] + 0.45
        np.testing.assert_array_equal(result[mask == 0], image[mask == 0])
    assert retained[0] < retained[1] < retained[2]
    assert 0.96 < retained[2] <= 1.0
