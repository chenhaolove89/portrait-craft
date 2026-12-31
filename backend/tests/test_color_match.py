"""Synthetic numerical tests for replaceable reference-image color matching."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from portrait_craft.core.models import ColorMatchSettings
from portrait_craft.retouch.color_match import prepare_color_match
from portrait_craft.retouch.tonal_math import rgb_to_lab


def _solid(color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (48, 32), color)


def _settings(reference: str = "reference.jpg", **updates: object) -> ColorMatchSettings:
    values: dict[str, object] = {
        "reference_path": reference,
        "strength": 1.0,
        "protect_skin": False,
    }
    values.update(updates)
    return ColorMatchSettings.model_validate(values)


def test_reinhard_transfer_strength_and_zero_noop() -> None:
    target = _solid((70, 110, 150))
    reference = _solid((190, 120, 80))

    matched = prepare_color_match(reference, _settings()).apply(target)
    np.testing.assert_allclose(np.asarray(matched), np.asarray(reference), atol=2)

    unchanged = prepare_color_match(reference, _settings(strength=0.0)).apply(target)
    np.testing.assert_array_equal(np.asarray(unchanged), np.asarray(target))

    partial = prepare_color_match(reference, _settings(strength=0.5)).apply(target)
    assert not np.array_equal(np.asarray(partial), np.asarray(target))
    assert not np.array_equal(np.asarray(partial), np.asarray(matched))


def test_skin_mask_preserves_protected_pixels() -> None:
    target = _solid((70, 110, 150))
    reference = _solid((190, 120, 80))
    skin_mask = np.zeros((target.height, target.width), dtype=np.float32)
    skin_mask[8:24, 12:36] = 1.0

    matched = prepare_color_match(reference, _settings(protect_skin=True)).apply(
        target,
        skin_mask=skin_mask,
    )
    pixels = np.asarray(matched)
    np.testing.assert_array_equal(pixels[8:24, 12:36], np.asarray(target)[8:24, 12:36])
    np.testing.assert_allclose(pixels[0, 0], np.asarray(reference)[0, 0], atol=2)


def test_optional_histogram_matching_aligns_lab_quantiles() -> None:
    ramp = np.linspace(0.0, 1.0, 64, dtype=np.float32)[None, :, None]
    target_array = np.concatenate(
        (
            20 + 180 * ramp,
            40 + 100 * ramp,
            220 - 140 * ramp,
        ),
        axis=2,
    )
    target_array = np.repeat(target_array, 64, axis=0).astype(np.uint8)
    reference_ramp = ramp**2
    reference_array = np.concatenate(
        (
            30 + 120 * reference_ramp,
            150 - 80 * reference_ramp,
            60 + 160 * reference_ramp,
        ),
        axis=2,
    )
    reference_array = np.repeat(reference_array, 64, axis=0).astype(np.uint8)
    target = Image.fromarray(target_array)
    reference = Image.fromarray(reference_array)

    matched = prepare_color_match(reference, _settings(histogram_match=True)).apply(target)
    reinhard = prepare_color_match(reference, _settings(histogram_match=False)).apply(target)
    assert not np.array_equal(np.asarray(matched), np.asarray(reinhard))

    quantiles = np.linspace(0.0, 1.0, 17)
    matched_lab = rgb_to_lab(np.asarray(matched)).reshape(-1, 3)
    reference_lab = rgb_to_lab(np.asarray(reference)).reshape(-1, 3)
    matched_quantiles = np.quantile(matched_lab, quantiles, axis=0)
    reference_quantiles = np.quantile(reference_lab, quantiles, axis=0)
    assert np.mean(np.abs(matched_quantiles - reference_quantiles)) < 8.0


def test_strength_and_mask_validation() -> None:
    target = _solid((70, 110, 150))
    reference = _solid((190, 120, 80))
    prepared = prepare_color_match(reference, _settings())

    try:
        prepared.transform.apply(target, strength=1.1)
        raise AssertionError("Expected strength validation to fail")
    except ValueError as exc:
        assert "between 0 and 1" in str(exc)

    try:
        prepared.transform.apply(
            target,
            strength=1.0,
            skin_mask=np.zeros((2, 2), dtype=np.float32),
        )
        raise AssertionError("Expected mask dimension validation to fail")
    except ValueError as exc:
        assert "dimensions" in str(exc)


def test_regional_histogram_uses_both_masks_and_preserves_the_face_in_crops() -> None:
    h, w = 383, 231
    ref = np.empty((h, w, 3), np.uint8)
    ref[:, :105] = (205, 144, 94)
    ref[:, 105:] = (74, 131, 184)
    ref_subject = np.zeros((h, w), np.float32)
    ref_subject[:, :105] = 1.0
    # The subject is on the opposite side in the target. Feather through the middle.
    subject = np.tile(np.clip((np.arange(w, dtype=np.float32) - 90) / 40, 0, 1), (h, 1))
    target = np.full((h, w, 3), [0.668, 0.54, 0.476], dtype=np.float32)
    skin = np.zeros_like(subject)
    skin[222:271, 168:202] = 1.0
    prepared = prepare_color_match(
        Image.fromarray(ref), _settings(histogram_match=True, region_match=True, protect_skin=True),
        reference_subject=ref_subject,
    )
    stats = prepared.transform.estimate_source_stats(target, subject_mask=subject)
    assert stats.use_regions
    result = prepared.apply_float(target, subject_mask=subject, skin_mask=skin, source_stats=stats)
    np.testing.assert_allclose(result[20, 190] * 255, ref[10, 0], atol=0.01)
    np.testing.assert_allclose(result[20, 10] * 255, ref[10, -1], atol=0.01)
    assert float(np.abs(np.diff(result[20], axis=0)).max()) < 0.03
    np.testing.assert_array_equal(result[skin == 1.0], target[skin == 1.0])
    for rect in (np.s_[231:301, 63:213], np.s_[45:312, 178:231], np.s_[50:93, 1:79]):
        cropped = prepared.apply_float(
            target[rect], skin_mask=skin[rect], subject_mask=subject[rect], source_stats=stats,
        )
        np.testing.assert_allclose(cropped, result[rect], atol=1e-5)


def test_regional_histogram_uses_global_fallback_if_either_matte_is_too_small() -> None:
    rng = np.random.default_rng(628)
    src = rng.random((72, 149, 3), dtype=np.float32)
    ref = Image.fromarray(rng.integers(0, 256, src.shape, dtype=np.uint8))
    empty = np.zeros(src.shape[:2], dtype=np.float32)
    empty[4:11, 1:10] = 1.0
    valid = rng.random(empty.shape, dtype=np.float32)
    expected = prepare_color_match(ref, _settings(histogram_match=True)).apply_float(src)
    for a, b in ((valid, empty), (empty, valid), (None, valid), (valid, None)):
        matched = prepare_color_match(
            ref, _settings(region_match=True, histogram_match=True), reference_subject=a,
        )
        np.testing.assert_array_equal(matched.apply_float(src, subject_mask=b), expected)


def test_histogram_does_not_expand_a_flat_wall_or_sub_byte_noise_across_the_tonal_range() -> None:
    ramp = np.linspace(35, 225, 256, dtype=np.uint8)
    ref = Image.fromarray(np.broadcast_to(ramp[None, :, None], (31, 256, 3)))
    match = prepare_color_match(ref, _settings(histogram_match=True))
    wall = np.full((67, 531, 3), 0.5, np.float32)
    flat = match.apply_float(wall)
    np.testing.assert_allclose(flat * 255, 130, atol=1.0)
    wall += np.linspace(-1 / 1024, 1 / 1024, 531, dtype=np.float32)[None, :, None]
    graded = match.apply_float(wall)
    assert 0.1 < float(np.ptp(graded) * 255) < 2.0
    assert float(np.diff(graded[30, :, 0]).min()) >= -1e-5
    assert np.unique(np.rint(graded[30, :, 0] * 65535)).size > 200


def test_lab_measurement_never_writes_to_the_working_image() -> None:
    from portrait_craft.retouch.tonal_math import rgb_to_lab_float

    values = np.random.default_rng(16).uniform(-0.1, 1.1, (268, 183, 3)).astype(np.float32)
    original = values.copy()
    expected = rgb_to_lab_float(values.clip(0, 1))
    np.testing.assert_array_equal(rgb_to_lab_float(values), expected)
    np.testing.assert_array_equal(values, original)
    values.setflags(write=False)
    np.testing.assert_array_equal(rgb_to_lab_float(values), expected)


@pytest.mark.parametrize("regional", [False, True])
def test_neural_lut_without_predictors_uses_the_same_source_as_the_semantic_lut(
    monkeypatch: pytest.MonkeyPatch, regional: bool,
) -> None:
    from portrait_craft.retouch import foundation_vision

    models = SimpleNamespace(
        predict_neural_color_lut=lambda *_: None, predict_fivek_adaptive_3dlut=lambda *_: None,
    )
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: models)
    rng = np.random.default_rng(752)
    src = rng.random((303, 143, 3), dtype=np.float32) * 0.45
    src[101:] += 0.31
    src.setflags(write=False)
    ref = Image.fromarray(rng.integers(32, 239, src.shape, dtype=np.uint8))
    person = np.tile(np.linspace(0, 1, src.shape[1], dtype=np.float32), (len(src), 1))
    skin = rng.random(src.shape[:2], dtype=np.float32)
    results = []
    for method in ("lut_3d", "neural_lut"):
        settings = _settings(method=method, protect_skin=True, strength=0.82, region_match=regional)
        match = prepare_color_match(ref, settings, reference_subject=person)
        stats = match.transform.estimate_source_stats(src, subject_mask=person if regional else None)
        full = match.apply_float(src, skin_mask=skin, subject_mask=person, source_stats=stats)
        assert full.dtype == np.float32 and not np.shares_memory(full, src)
        roi = np.s_[43:273, 77:119]
        crop = match.apply_float(src[roi], subject_mask=person[roi], skin_mask=skin[roi], source_stats=stats)
        np.testing.assert_array_equal(crop, full[roi])
        results.append(full)
    np.testing.assert_allclose(results[0], results[1], atol=1e-5)


def test_regional_match_does_not_recolor_a_face_like_a_new_bright_object() -> None:
    # The composition changes slightly. A red prop in the reference now
    # occupies the high colour percentiles formerly occupied by skin.
    ramp = np.linspace(0.0, 1.0, 120, dtype=np.float32)
    target = np.empty((132, 120, 3), dtype=np.uint8)
    target[:90] = np.stack([18 + 30 * ramp, 38 + 49 * ramp, 97 + 72 * ramp], axis=1)
    target[90:100] = np.stack([155 + 57 * ramp, 108 + 38 * ramp, 82 + 53 * ramp], axis=1)
    target[100:] = (17, 17, 17)
    ref = target.copy()
    ref[99:105] = (254, 143, 27)
    subject = np.zeros(target.shape[:2], dtype=np.float32)
    subject[:100] = 1.0
    ref_matte = subject.copy()
    ref_matte[:105] = 1.0
    prepared = prepare_color_match(
        Image.fromarray(ref), _settings(histogram_match=True, region_match=True),
        reference_subject=ref_matte,
    )
    result = prepared.apply_float(target.astype(np.float32) / 255, subject_mask=subject)
    # Even the unmasked part of a cheek keeps its original colour.
    change = np.abs(result[90:99] * 255 - target[90:99])
    assert float(np.percentile(change, 99)) < 10.0
    assert float(np.max(change)) < 15.0


def test_large_regional_lut_is_composited_in_bands_without_changing_the_blend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import color_match

    rng = np.random.default_rng(203)
    src = rng.random((385, 619, 3), dtype=np.float32)[:, ::-1]
    src.setflags(write=False)
    ref = Image.fromarray(rng.integers(0, 256, src.shape, dtype=np.uint8))
    skin = rng.random(src.shape[:2], dtype=np.float32)
    subject = np.tile(np.linspace(0, 1, src.shape[1], dtype=np.float32), (len(src), 1))
    match = prepare_color_match(
        ref, _settings(method="lut_3d", strength=0.63, region_match=True, protect_skin=True),
        reference_subject=subject,
    )
    stats = match.transform.estimate_source_stats(src, subject_mask=subject)
    assert stats.use_regions
    apply = color_match.apply_lut_float
    fg = apply(src, match.transform.build_cube_lut(stats, region="fg"))
    bg = apply(src, match.transform.build_cube_lut(stats, region="bg"))
    weight = color_match._subject_weight(
        src, subject, stats.color_evidence, rgb=True,
    )[..., None]
    expected = fg * weight + bg * (1.0 - weight)
    alpha = np.float32(0.63) * (1.0 - skin)
    expected = np.clip(src + (expected - src) * alpha[..., None], 0, 1)
    strips = []

    def track(tile, lut, strength=1.0):
        strips.append(len(tile))
        return apply(tile, lut, strength)

    monkeypatch.setattr(color_match, "apply_lut_float", track)
    result = match.apply_float(src, skin_mask=skin, subject_mask=subject, source_stats=stats)
    np.testing.assert_array_equal(result, expected)
    assert max(strips) <= 128 and sum(strips) == len(src) * 2


@pytest.mark.parametrize("histogram", [False, True])
def test_matching_a_large_image_to_itself_preserves_native_detail(histogram: bool) -> None:
    from portrait_craft.retouch.color_match import color_match_sample

    # Area sampling removes fine specular and shadow details from the meter.
    # A curve clamped to sample extrema would destroy them even in a self-match.
    rng = np.random.default_rng(545)
    native = rng.integers(0, 256, size=(629, 1765, 3), dtype=np.uint8)
    native[250:400, :290] = [192, 69, 125]
    native[40:190, 109:420] = [14, 19, 77]
    native[::27, ::13] = [254, 255, 255]
    src = native.astype(np.float32) / 255
    src.setflags(write=False)
    ref = Image.fromarray(native)
    sample = color_match_sample(src)
    assert max(sample.shape) == 1024
    np.testing.assert_array_equal(sample, color_match_sample(ref))
    prepared = prepare_color_match(ref, _settings(histogram_match=histogram))
    matched = prepared.apply_float(src)
    np.testing.assert_array_equal(np.rint(matched * 255).astype(np.uint8), native)
    assert float(np.max(np.abs(matched - src))) < 1e-4


@pytest.mark.parametrize("histogram", [False, True])
def test_identity_transfer_preserves_float_crops_but_not_swapped_regions(histogram: bool) -> None:
    source = np.random.default_rng(74).random((64, 96, 3), dtype=np.float32)
    source[:, :48] *= 0.35
    source[:, 48:] = 0.5 + 0.5 * source[:, 48:]
    source.setflags(write=False)
    subject = np.zeros(source.shape[:2], dtype=np.float32)
    subject[:, :48] = 1
    match = prepare_color_match(
        source, _settings(histogram_match=histogram, region_match=True), reference_subject=subject,
    )
    crop = source[5:37, 3:21]
    same = match.apply_float(crop, source_stats=match.estimate_source_stats(source, None))
    np.testing.assert_array_equal(same, crop)
    assert not np.shares_memory(same, source)
    # Same whole-frame distribution, different foreground and background.
    swapped = match.apply_float(source, subject_mask=1.0 - subject)
    assert swapped[:, :48].mean() > source[:, :48].mean() + 0.15


def test_large_shift_compresses_chroma_before_clipping_lightness() -> None:
    from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float

    rng = np.random.default_rng(1183)
    lab = rng.uniform([0.3, -89, -78], [99.7, 88, 90], (267, 203, 3)).astype(np.float32)
    lab.setflags(write=False)
    knee = np.full(lab.shape[:2], 0.12, dtype=np.float32)
    normal = lab_to_rgb_float(lab)
    compressed = lab_to_rgb_float(lab, chroma_knee=knee)
    assert float(np.abs(rgb_to_lab_float(normal)[..., 0] - lab[..., 0]).mean()) > 1
    np.testing.assert_allclose(rgb_to_lab_float(compressed)[..., 0], lab[..., 0], atol=6e-4)
    assert compressed.dtype == np.float32
    greys = np.zeros_like(lab)
    greys[..., 0] = lab[..., 0]
    np.testing.assert_allclose(lab_to_rgb_float(greys, chroma_knee=knee), lab_to_rgb_float(greys), atol=1e-6)


@pytest.mark.parametrize("histogram", [False, True])
def test_protect_skin_limits_extreme_out_of_mask_casts_without_disabling_the_grade(histogram: bool) -> None:
    from portrait_craft.retouch.tonal_math import rgb_to_lab_float

    src = np.full((323, 149, 3), [36, 67, 139], dtype=np.uint8)
    src[:114] = [31, 26, 58]
    src[230:269] = [57, 117, 193]
    src[123:141, 15:118] = [197, 130, 95]
    src[273:294, 110:] = [103, 65, 50]
    ref = src.copy()
    ref[114:] = [205, 198, 189]
    ref[230:269] = [252, 240, 227]
    ref[:114] = [34, 52, 79]
    face = np.zeros(src.shape[:2], dtype=np.float32)
    face[123:141, 15:83] = 1
    subject = np.zeros_like(face)
    subject[114:] = 1.0
    rgb = src.astype(np.float32) / 255.0

    def grade(protect: bool):
        cfg = _settings(region_match=True, protect_skin=protect, histogram_match=histogram, strength=0.75)
        prepared = prepare_color_match(Image.fromarray(ref), cfg, reference_subject=subject)
        return prepared, prepared.apply_float(rgb, skin_mask=face, subject_mask=subject)

    prepared, guarded = grade(True)
    _, unguarded = grade(False)
    np.testing.assert_array_equal(guarded[face == 1], rgb[face == 1])
    diff = np.linalg.norm(rgb_to_lab_float(guarded) - rgb_to_lab_float(rgb), axis=2)
    no_guard = np.linalg.norm(rgb_to_lab_float(unguarded) - rgb_to_lab_float(rgb), axis=2)
    for row, col in ((131, 97), (285, 128)):
        assert diff[row, col] < 9.0
        assert diff[row, col] < no_guard[row, col] * 0.5
    assert diff[164, 49] > 12.0
    # The hand crop does not contain any skin mask pixels. It still uses
    # the whole-frame contrast, exactly as it would on an export.
    region = np.s_[263:299, 104:135]
    crop = prepared.apply_float(
        rgb[region], skin_mask=face[region], subject_mask=subject[region],
        source_stats=prepared.estimate_source_stats(rgb, subject),
    )
    np.testing.assert_allclose(crop, guarded[region], atol=1e-5)


@pytest.mark.parametrize("width, height, tilt", [
    (253, 338, 0.20), (873, 1209, -0.55), (1436, 921, 0.65),
])
def test_color_match_feathers_the_whole_face_with_fixed_crop_coordinates(
    width: int, height: int, tilt: float,
) -> None:
    from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, color_match_skin_mask

    # The smoothing matte has cut-outs for the eyes, brows and lips. They
    # should not become disconnected patches of the reference image colour.
    lm = np.zeros((478, 2), dtype=np.float32)
    angle = np.arange(len(FACE_OVAL)) * (2.0 * np.pi / len(FACE_OVAL))
    center = np.array([width * 0.45, height * 0.47])
    oval = np.stack((np.sin(angle) * width * 0.32, -np.cos(angle) * height * 0.4), axis=1)
    rotation = np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]])
    lm[list(FACE_OVAL)] = oval @ rotation.T + center
    matte = np.zeros((height, width), np.uint8)
    cy, cx = int(center[1]), int(center[0])
    matte[cy + 1:cy + 15, cx + 5:cx + 12] = 255
    matte.setflags(write=False)
    lm.setflags(write=False)
    original = lm.copy()
    face = AnalyzedFace(lm, matte, (0, 0, width, height))
    full = color_match_skin_mask([face])
    np.testing.assert_array_equal(lm, original)
    assert full[cy, cx] >= 0.90 and full[cy + 3, cx + 6] == 1.0
    assert full[0, -1] < 0.05
    assert int(np.count_nonzero((full > 0.01) & (full < 0.99))) > width
    for x, y, right, bottom in (
        (0, 0, cx + 17, cy + 18), (cx // 2, cy // 3, width - 7, height - 35),
        (width - 44, height - 10, width, height), (cx, cy, cx + 1, cy + 1),
    ):
        crop = color_match_skin_mask([face], (x, y, right, bottom))
        np.testing.assert_array_equal(crop, full[y:bottom, x:right])


@pytest.mark.parametrize("histogram", [False, True])
def test_regional_match_uses_colour_to_remove_a_halo_without_widening_the_mask(histogram: bool) -> None:
    # A brightened jacket and a darkened wall have an independently known edge.
    # A coarse person matte makes a 50-pixel transition around that edge.
    width, height = 240, 293
    subject = np.tile(np.clip((145 - np.arange(width, dtype=np.float32)) / 50, 0, 1), (height, 1))
    matte = np.float32(subject > 0.5)
    pixels = np.full((height, width, 3), (47, 91, 170), dtype=np.uint8)
    pixels[:, 120:] = (93, 54, 157)
    ref = np.full_like(pixels, (86, 149, 216))
    ref[:, 120:] = (55, 40, 117)
    prepared = prepare_color_match(
        Image.fromarray(ref), _settings(region_match=True, histogram_match=histogram),
        reference_subject=matte,
    )
    subject.setflags(write=False)
    rgb = pixels.astype(np.float32) / 255
    stats = prepared.estimate_source_stats(rgb, subject)
    soft = prepared.apply_float(rgb, subject_mask=subject, source_stats=stats)
    hard = prepared.apply_float(rgb, subject_mask=matte, source_stats=stats)
    np.testing.assert_array_equal(soft[(subject == 0) | (subject == 1)], hard[(subject == 0) | (subject == 1)])
    # The two sides remain distinct. The edge still has a soft transition.
    assert 0.05 < float(abs(soft[30, 119] - hard[30, 119]).max() * 255) < 10
    assert 0.05 < float(abs(soft[30, 120] - hard[30, 120]).max() * 255) < 10
    assert float(abs(soft[:, 109] - hard[:, 109]).max() * 255) < 2.5
    assert float(abs(soft[:, 130] - hard[:, 130]).max() * 255) < 2.5
    for rect in (np.s_[33:262, 100:162], np.s_[270:277, 122:124], np.s_[234:235, 115:116]):
        crop = prepared.apply_float(rgb[rect], subject_mask=subject[rect], source_stats=stats)
        np.testing.assert_allclose(crop, soft[rect], atol=1e-5)


def test_soft_boundaries_stay_soft_when_subject_and_background_share_colours() -> None:
    from portrait_craft.retouch.color_match import _color_evidence, _subject_weight
    from portrait_craft.retouch.tonal_math import rgb_to_lab_float

    rng = np.random.default_rng(31944)
    sample = rng.random((96, 138, 3), dtype=np.float32)
    lab = rgb_to_lab_float(np.tile(sample, (2, 1, 1)))
    labels = np.zeros(lab.shape[:2], dtype=np.float32)
    labels[:96] = 1.0
    weights = rng.random(labels.shape, dtype=np.float32)
    weights.setflags(write=False)
    evidence = _color_evidence(lab, labels)
    np.testing.assert_allclose(_subject_weight(lab, weights, evidence), weights, atol=1e-6)
    labels[:] = 0.5
    assert _color_evidence(lab, labels) is None
    np.testing.assert_array_equal(_subject_weight(lab, weights, None), weights)


def test_regional_colour_distinguishes_white_cloth_from_an_achromatic_wall() -> None:
    from portrait_craft.retouch.color_match import _color_evidence, _subject_weight

    # Foreground and background have identical chroma, different lightness.
    # The coarse segmentation is not accurate enough at the sleeve.
    width, height = 256, 80
    lab = np.zeros((height, width, 3), dtype=np.float32)
    lab[:, :128, 0] = 93.0
    lab[:, 128:, 0] = 59.0
    matte = np.tile(np.clip((158.0 - np.arange(width, dtype=np.float32)) / 60, 0, 1), (height, 1))
    matte.setflags(write=False)
    lab.setflags(write=False)
    evidence = _color_evidence(lab, matte)
    refined = _subject_weight(lab, matte, evidence)
    # Edges can be adjusted without turning the separation into a hard cut.
    assert 0.88 < float(refined[40, 127]) < 1.0
    assert 0.0 < float(refined[40, 128]) < 0.12
    np.testing.assert_array_equal(refined[matte == 0], 0.0)
    np.testing.assert_array_equal(refined[matte == 1], 1.0)
    for x in (126, 128, 145):
        box = np.s_[3:4, x:x + 1]
        np.testing.assert_allclose(_subject_weight(lab[box], matte[box], evidence), refined[box], atol=1e-6)


@pytest.mark.parametrize("foreground,background", [
    ((237, 236, 238), (30, 124, 151)),
    ((94, 60, 32), (70, 132, 211)),
    ((47, 91, 170), (93, 54, 157)),
])
def test_semitransparent_colour_ramps_keep_their_intermediate_weights(
    foreground: tuple[int, int, int], background: tuple[int, int, int],
) -> None:
    from portrait_craft.retouch.color_match import _color_evidence, _subject_weight
    from portrait_craft.retouch.tonal_math import rgb_to_lab_float

    alpha = np.tile(np.clip(np.linspace(-1.0, 2.0, 301, dtype=np.float32), 0, 1), (36, 1))
    rgb = np.float32(background) + alpha[..., None] * (np.float32(foreground) - np.float32(background))
    lab = rgb_to_lab_float(rgb / 255.0)
    new = _subject_weight(lab, alpha, _color_evidence(lab, alpha))
    # A transparent fabric or defocused contour has genuine mixed colours.
    # No opaque pixels support a replacement in the middle of the ramp.
    central = (alpha >= 0.34) & (alpha <= 0.66)
    assert float(np.max(np.abs(new[central] - alpha[central]))) < 0.045
    assert float(np.max(np.abs(np.diff(new[0])))) < 0.07
    assert float(np.min(np.diff(new[0]))) >= -1e-5


@pytest.mark.parametrize("method", ["lut_3d", "neural_lut"])
def test_lut_modes_respect_full_face_protection_and_the_same_edge_in_a_tiny_crop(
    method: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import foundation_vision

    def predict(source, reference):
        axis = np.linspace(0, 1, 17, dtype=np.float32)
        b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
        delta = reference.mean(axis=(0, 1)) - source.mean(axis=(0, 1))
        return np.clip(np.stack([r, g, b], axis=-1) + delta, 0, 1)

    models = SimpleNamespace(predict_neural_color_lut=predict, predict_fivek_adaptive_3dlut=lambda *_: None)
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: models)
    h, w = 155, 240
    matte = np.tile(np.clip((145 - np.arange(w, dtype=np.float32)) / 50, 0, 1), (h, 1))
    hard = (matte > 0.5).astype(np.float32)
    rgb = np.full((h, w, 3), [47, 91, 170], dtype=np.float32)
    rgb[:, 120:] = [93, 54, 157]
    rgb /= 255
    ref = np.full((h, w, 3), [86, 149, 216], dtype=np.uint8)
    ref[:, 120:] = [55, 40, 117]
    protected = np.zeros((h, w), dtype=np.float32)
    protected[18:81, 5:100] = 1
    protected[21:77, 100] = 0.5
    rgb.setflags(write=False)
    matte.setflags(write=False)
    protected.setflags(write=False)
    cfg = _settings(method=method, region_match=True, protect_skin=True)
    match = prepare_color_match(Image.fromarray(ref), cfg, reference_subject=hard)
    stats = match.estimate_source_stats(rgb, matte)
    assert stats is not None and stats.use_regions
    locked = match.apply_float(rgb, subject_mask=matte, skin_mask=protected, source_stats=stats)
    loose = match.apply_float(rgb, subject_mask=matte, source_stats=stats)
    ideal = match.apply_float(rgb, subject_mask=hard, source_stats=stats)
    np.testing.assert_array_equal(locked[protected == 1], rgb[protected == 1])
    np.testing.assert_allclose(locked, rgb + (loose - rgb) * (1 - protected[..., None]), atol=1e-7)
    assert float(np.max(np.abs(locked[:, 178] - rgb[:, 178]))) > 0.04
    assert float(np.max(np.abs(locked[100, 109] - ideal[100, 109]))) < 2.5 / 255
    assert float(np.max(np.abs(locked[100, 130] - ideal[100, 130]))) < 2.5 / 255
    for box in (np.s_[29:67, 57:173], np.s_[135:136, 118:121]):
        patch = match.apply_float(
            rgb[box], subject_mask=matte[box], skin_mask=protected[box], source_stats=stats,
        )
        np.testing.assert_allclose(patch, locked[box], rtol=0, atol=1e-6)
    free = prepare_color_match(
        Image.fromarray(ref), cfg.model_copy(update={"protect_skin": False}), reference_subject=hard,
    )
    tinted = free.apply_float(rgb, subject_mask=matte, skin_mask=protected)
    assert float(np.mean(np.abs(tinted[protected == 1] - rgb[protected == 1]))) > 0.02


@pytest.mark.parametrize("histogram", [False, True])
def test_semantic_lut_preserves_the_ends_of_its_own_flat_and_two_tone_source(histogram: bool) -> None:
    source = np.full((57, 113, 3), [47, 91, 170], dtype=np.float32)
    source[:, 57:] = [93, 54, 157]
    source /= 255
    fabric = np.linspace(0.45, 0.453, 113, dtype=np.float32)
    weave = np.tile(fabric[None, :, None], (57, 1, 3))
    for pixels in (source, weave):
        match = prepare_color_match(pixels, _settings(method="lut_3d", histogram_match=histogram))
        np.testing.assert_allclose(match.apply_float(pixels), pixels, atol=1 / 65535, rtol=0)


@pytest.mark.parametrize("strength", [0, 0.02, 0.42, 0.8, 1])
def test_baked_cube_uses_the_same_strength_as_the_mapped_image(strength: float) -> None:
    from portrait_craft.core.luts import apply_lut_float, parse_cube
    from portrait_craft.retouch.color_match import export_color_match_cube

    rng = np.random.default_rng(1503)
    source = rng.random((81, 93, 3), dtype=np.float32)
    reference = np.sqrt(source) * np.array([1, 0.83, 0.41], dtype=np.float32)
    match = prepare_color_match(reference, _settings(method="lut_3d", strength=strength, protect_skin=True))
    text = export_color_match_cube(match, source_image=source)
    baked = apply_lut_float(source, parse_cube(text))
    np.testing.assert_allclose(baked, match.apply_float(source), rtol=0, atol=2e-6)
    if not strength:
        np.testing.assert_allclose(baked, source, rtol=0, atol=2e-6)


@pytest.mark.parametrize("predictor", ["neural", "fivek"])
def test_neural_histogram_refines_a_predicted_lut_and_is_baked_once(
    monkeypatch: pytest.MonkeyPatch, predictor: str,
) -> None:
    from portrait_craft.core.luts import apply_lut_float, parse_cube
    from portrait_craft.retouch import foundation_vision
    from portrait_craft.retouch.color_match import export_color_match_cube
    from portrait_craft.retouch.tonal_math import rgb_to_lab_float

    def identity(size):
        axis = np.linspace(0, 1, size, dtype=np.float32)
        b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
        return np.stack([r, g, b], axis=-1)

    models = SimpleNamespace(
        predict_neural_color_lut=lambda *_: identity(17) if predictor == "neural" else None,
        predict_fivek_adaptive_3dlut=lambda *_: (None, identity(33)) if predictor == "fivek" else None,
    )
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: models)
    strip = np.linspace(0.13, 0.8, 163, dtype=np.float32)
    rgb = np.tile(strip[None, :, None], (48, 1, 3))
    ref = (rgb ** 0.71) * np.array([1.0, 0.97, 0.94], dtype=np.float32)
    cfg = _settings(method="neural_lut", strength=0.80)
    off = prepare_color_match(ref, cfg).apply_float(rgb)
    np.testing.assert_allclose(off, rgb, atol=2e-6, rtol=0)
    match = prepare_color_match(ref, cfg.model_copy(update={"histogram_match": True}))
    result = match.apply_float(rgb)

    def distance(values):
        return np.mean(np.abs(rgb_to_lab_float(values) - rgb_to_lab_float(ref)), axis=(0, 1))

    assert distance(result)[0] < 0.65 * distance(off)[0]
    assert distance(result)[2] < 0.72 * distance(off)[2]
    assert float(np.diff(rgb_to_lab_float(result)[..., 0], axis=1).min()) > 0
    cube = parse_cube(export_color_match_cube(match, source_image=rgb))
    np.testing.assert_allclose(apply_lut_float(rgb, cube), result, atol=2e-6, rtol=0)


def test_neural_histogram_respects_both_regions_and_full_image_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import foundation_vision

    axis = np.linspace(0, 1, 17, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    table = np.stack([r, g, b], axis=-1)
    table.setflags(write=False)
    models = SimpleNamespace(predict_neural_color_lut=lambda *_: table, predict_fivek_adaptive_3dlut=lambda *_: None)
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: models)
    strip = np.linspace(0.20, 0.77, 93, dtype=np.float32)
    rgb = np.tile(strip[None, :, None], (83, 2, 3))
    subject = np.zeros(rgb.shape[:2], dtype=np.float32)
    subject[:, :93] = 1
    lock = np.zeros_like(subject)
    lock[15:60, 30:75] = 1
    reference = rgb + ((2 * subject - 1) * 0.12)[..., None]
    cfg = _settings(method="neural_lut", histogram_match=True, region_match=True, protect_skin=True)
    match = prepare_color_match(reference, cfg, reference_subject=subject)
    stats = match.estimate_source_stats(rgb, subject)
    assert stats is not None and stats.use_regions
    result = match.apply_float(rgb, subject_mask=subject, skin_mask=lock, source_stats=stats)
    np.testing.assert_array_equal(result[lock == 1], rgb[lock == 1])
    assert np.mean(result[:15, :93] - rgb[:15, :93]) > 0.045
    assert np.mean(result[:, 93:] - rgb[:, 93:]) < -0.045
    box = np.s_[24:73, 54:148]
    cropped = match.apply_float(rgb[box], subject_mask=subject[box], skin_mask=lock[box], source_stats=stats)
    np.testing.assert_allclose(cropped, result[box], atol=1e-6, rtol=0)


@pytest.mark.parametrize("histogram", [False, True])
def test_semantic_match_applies_one_common_cast_but_keeps_split_toning(histogram: bool) -> None:
    from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float

    x, y = np.meshgrid(np.linspace(22, 77, 193), np.linspace(-12, 12, 117))
    scene = np.stack((x, y, 4.0 - y * 0.5), axis=-1).astype(np.float32)
    src = lab_to_rgb_float(scene)
    scene = rgb_to_lab_float(src)
    cfg = _settings(method="lut_3d", histogram_match=histogram)
    shift = np.array([0, -4, 7], dtype=np.float32)
    match = prepare_color_match(lab_to_rgb_float(scene + shift), cfg)
    result = rgb_to_lab_float(match.apply_float(src))
    assert np.mean(np.linalg.norm(result - (scene + shift), axis=2)) < 0.9

    # A grey fabric with cool shadows and warm highlights has almost no common cast.
    grey = scene.copy()
    grey[..., 1:] = 0
    rgb = lab_to_rgb_float(grey)
    look = grey.copy()
    look[..., 2] = (grey[..., 0] - 50) * 0.27
    split = prepare_color_match(lab_to_rgb_float(look), cfg)
    b = rgb_to_lab_float(split.apply_float(rgb))[..., 2]
    assert np.mean(b[:, :25]) < -1.5
    assert np.mean(b[:, -25:]) > 1.5


@pytest.mark.parametrize("field", ["tone_strength", "color_strength"])
def test_match_axes_keep_explicit_zero_and_inherit_only_when_missing(field: str) -> None:
    from pydantic import ValidationError

    settings = _settings(strength=0.41, **{field: 0.0})
    restored = ColorMatchSettings.model_validate_json(settings.model_dump_json())
    assert restored.channel_strengths == ((0, 0.41) if field == "tone_strength" else (0.41, 0))
    assert restored.effective_strength == 0.41
    for value in (-0.01, 1.01, np.nan, np.inf):
        with pytest.raises(ValidationError):
            _settings(**{field: value})


@pytest.mark.parametrize("method", ["lut_3d", "reinhard", "neural_lut"])
def test_independent_match_axes_preserve_the_other_channel_and_legacy_results(method: str) -> None:
    from portrait_craft.core.luts import apply_lut_float, parse_cube
    from portrait_craft.retouch.color_match import export_color_match_cube
    from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float

    x, y = np.meshgrid(np.linspace(0, 1, 129, dtype=np.float32), np.linspace(0, 1, 82, dtype=np.float32))
    src = np.stack([0.22 + 0.41 * x, 0.18 + 0.39 * x + 0.06 * y, 0.23 + 0.38 * x], axis=-1)
    src.setflags(write=False)
    lab = rgb_to_lab_float(src)
    reference = lab_to_rgb_float(lab + np.array([7.0, -4.0, 6.0], dtype=np.float32))

    def match(tone=None, color=None, strength=0.0):
        return prepare_color_match(reference, _settings(
            method=method, strength=strength, tone_strength=tone, color_strength=color, histogram_match=True,
        ))

    np.testing.assert_array_equal(match(0.0, 0.0, 0.7).apply_float(src), src)
    np.testing.assert_array_equal(match(0.68, 0.68).apply_float(src), match(strength=0.68).apply_float(src))
    tone_only = rgb_to_lab_float(match(1.0, 0.0).apply_float(src)) - lab
    color_only = rgb_to_lab_float(match(0.0, 1.0).apply_float(src)) - lab
    assert np.abs(tone_only[..., 1:]).max() < 0.065
    assert np.abs(color_only[..., 0]).max() < 0.03
    assert np.mean(np.abs(tone_only[..., 0])) > 1
    assert np.mean(np.abs(color_only[..., 1:])) > 1

    separated = match(0.15, 0.88)
    image = Image.fromarray(np.rint(src * 255).astype(np.uint8))
    expected = separated.apply_float(np.asarray(image, dtype=np.float32) / 255)
    np.testing.assert_array_equal(np.asarray(separated.apply(image)), np.rint(expected * 255).astype(np.uint8))
    cube = parse_cube(export_color_match_cube(separated, source_image=src))
    assert cube.size == 33
    if method != "reinhard":
        np.testing.assert_allclose(apply_lut_float(src, cube), separated.apply_float(src), atol=2e-6, rtol=0)


@pytest.mark.parametrize("method", ["reinhard", "lut_3d"])
def test_tone_only_lift_keeps_deep_blue_cloth_and_tiny_crops_consistent(method: str) -> None:
    from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float

    x = np.linspace(0.0, 1.0, 701, dtype=np.float32)
    src = np.stack([0.03 + x * 0.45, 0.05 + x * 0.43, 0.85 + x * 0.15], axis=-1)
    src = np.tile(src[None, :, :], (17, 1, 1))
    original = rgb_to_lab_float(src)
    reference = lab_to_rgb_float(original + np.array([21, -6, 4], dtype=np.float32))
    match = prepare_color_match(reference, _settings(method=method, strength=0, tone_strength=1, color_strength=0))
    stats = match.estimate_source_stats(src, None)
    output = match.apply_float(src, source_stats=stats)
    delta = rgb_to_lab_float(output) - original
    assert np.linalg.norm(delta[..., 1:], axis=-1).max() < 0.90
    assert np.mean(delta[..., 0]) > 1.0
    for area in (np.s_[:, 310:311], np.s_[1:2, 527:528], np.s_[1:, 700:124:-3]):
        patch = match.apply_float(src[area], source_stats=stats)
        np.testing.assert_allclose(patch, output[area], rtol=0, atol=1 / 65535)


@pytest.mark.parametrize("method", ["reinhard", "lut_3d", "neural_lut"])
def test_split_match_strengths_keep_full_protection_and_regional_statistics(method: str) -> None:
    rng = np.random.default_rng(12013)
    rgb = 0.21 + 0.42 * rng.random((91, 169, 3), dtype=np.float32)
    mask = np.zeros(rgb.shape[:2], dtype=np.float32)
    mask[:, :87] = 1
    lock = np.zeros_like(mask)
    lock[9:55, 40:69] = 1
    reference = rgb + (2 * mask - 1)[..., None] * np.array([0.10, 0.065, -0.025], dtype=np.float32)
    settings = _settings(
        method=method, histogram_match=True, region_match=True, protect_skin=True,
        strength=0, tone_strength=0.87, color_strength=0.32,
    )
    match = prepare_color_match(reference, settings, reference_subject=mask)
    stats = match.estimate_source_stats(rgb, mask)
    assert stats is not None and stats.use_regions
    output = match.apply_float(rgb, subject_mask=mask, skin_mask=lock, source_stats=stats)
    np.testing.assert_array_equal(output[lock == 1], rgb[lock == 1])
    assert np.mean(output[:, :32, 0] - rgb[:, :32, 0]) > 0.005
    assert np.mean(output[:, -32:, 0] - rgb[:, -32:, 0]) < -0.005
    box = np.s_[10:87, 57:121]
    crop = match.apply_float(rgb[box], skin_mask=lock[box], subject_mask=mask[box], source_stats=stats)
    np.testing.assert_allclose(crop, output[box], rtol=0, atol=1 / 65535)


@pytest.mark.parametrize("shift", [(17, -8, -13), (-16, 6, 13)])
def test_mixed_classic_tone_stays_continuous_through_the_srgb_boundary(
    shift: tuple[int, int, int],
) -> None:
    from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float

    # A nearly clipped aqua highlight and the folds of a blue garment used
    # to jump abruptly all the way to white or black within a single pixel.
    swatches = np.array([
        [0.05, 0.12, 0.95], [0.92, 0.12, 0.08], [0.14, 0.93, 0.86],
        [0.96, 0.98, 0.99], [0.60, 0.60, 0.60], [0.04, 0.06, 0.13],
    ], dtype=np.float32)[:, None, :]
    axis = np.linspace(0.0001, 0.9999, 2407, dtype=np.float32).reshape(1, -1, 1)
    source = np.concatenate([swatches * axis, swatches * (1 - axis) + axis])
    reference = lab_to_rgb_float(rgb_to_lab_float(source) + np.asarray(shift, dtype=np.float32))
    match = prepare_color_match(reference, _settings(tone_strength=0.89, color_strength=0.22))
    result = match.apply_float(source)
    assert float(np.max(np.abs(np.diff(result, axis=1)))) * 255 < 2.0
    assert float(np.mean(np.abs(result - source))) > 0.015


@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize("histogram", [False, True])
def test_neural_samples_repeating_fabric_without_locking_to_one_column(
    monkeypatch: pytest.MonkeyPatch, regional: bool, histogram: bool,
) -> None:
    import cv2

    from portrait_craft.retouch import foundation_vision

    rgb = np.empty((512, 512, 3), dtype=np.float32)
    rgb[:, ::2] = [0.10, 0.33, 0.78]
    rgb[:, 1::2] = [0.94, 0.77, 0.33]
    rgb[256:] *= 0.67
    ref = np.roll(rgb, 1, axis=1)
    region = None
    if regional:
        region = np.zeros(rgb.shape[:2], dtype=np.float32)
        region[:256] = 1.0
    inputs = []
    spatial = []

    def infer(source, reference):
        for sample in (source, reference):
            assert sample.size <= 16384 * 3
            assert sample.dtype == np.float32
            assert 0.495 < float(np.mean(sample[..., 0] > 0.5)) < 0.505
        inputs.append((source, reference))
        axis = np.linspace(0, 1, 17, dtype=np.float32)
        b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
        return np.stack([r, g, b], axis=-1)

    def adaptive(image):
        spatial.append(cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA))
        return None

    models = SimpleNamespace(predict_neural_color_lut=infer, predict_fivek_adaptive_3dlut=adaptive)
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: models)
    options = _settings(method="neural_lut", region_match=regional, histogram_match=histogram)
    match = prepare_color_match(ref, options, reference_subject=region)
    ref[:] = 0.0  # Cache entries must own their inputs.
    stats = match.estimate_source_stats(rgb, region)
    result = match.apply_float(rgb, subject_mask=region, source_stats=stats)
    assert len(inputs) == (2 if regional else 1)
    if regional:
        assert not spatial
    else:
        assert len(spatial) == 2
        np.testing.assert_array_equal(spatial[0], cv2.resize(np.roll(rgb, 1, axis=1), (256, 256), interpolation=cv2.INTER_AREA))
    np.testing.assert_allclose(result, rgb, atol=1e-5)


def test_neural_reference_retains_only_bounded_samples_and_exact_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import foundation_vision

    models = SimpleNamespace(
        predict_neural_color_lut=lambda *_: None, predict_fivek_adaptive_3dlut=lambda *_: None,
    )
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: models)
    rng = np.random.default_rng(591)
    image = rng.random((513, 777, 3), dtype=np.float32)
    matte = np.float32(image[..., 1] > 0.48)
    reference = image * 0.63 + 0.15
    settings = _settings(method="neural_lut", histogram_match=True, region_match=True)
    neural = prepare_color_match(reference, settings, reference_subject=matte)
    classic = prepare_color_match(reference, settings.model_copy(update={"method": "lut_3d"}), reference_subject=matte)
    cached = [neural.transform._ref, neural.transform._ref_fg, neural.transform._ref_bg]
    total = 0
    for bank in cached:
        for data in (bank.colors, bank.spatial, bank.quantiles):
            if data is None:
                continue
            assert not data.flags.writeable
            while isinstance(data.base, np.ndarray):
                data = data.base
            total += data.nbytes
    assert total <= 1536 * 1024
    expected = classic.apply_float(image, subject_mask=matte)
    actual = neural.apply_float(image, subject_mask=matte)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_neural_extreme_table_keeps_monotone_shadow_and_highlight_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import foundation_vision

    axis = np.linspace(0, 1, 17, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    clipped = np.clip(np.stack([r, g, b], axis=-1) * 2.0 - 0.5, 0, 1)
    clipped.setflags(write=False)
    models = SimpleNamespace(
        predict_neural_color_lut=lambda *_: clipped,
        predict_fivek_adaptive_3dlut=lambda *_: None,
    )
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: models)
    strip = np.linspace(0, 1, 811, dtype=np.float32).reshape(1, -1, 1)
    tints = np.array([[1, 1, 1], [0.21, 0.32, 0.88], [0.93, 0.44, 0.17]], dtype=np.float32)[:, None, :]
    colors = np.concatenate([strip * tints, 1 - (1 - strip) * tints], axis=0)
    match = prepare_color_match(_solid((236, 220, 215)), _settings(method="neural_lut"))
    graded = match.apply_float(colors)
    assert float(np.min(np.diff(graded, axis=1))) > 0.0
    assert graded[0, 0].max() == 0 and graded[0, -1].min() == 1
    assert abs(float(graded[0, 405, 0]) - 0.5) < 1e-6
    assert float(graded[0, 606, 0] - colors[0, 606, 0]) > 0.10


@pytest.mark.parametrize("histogram", [True, False])
def test_neural_ignores_a_texture_phase_shift_but_preserves_a_subtle_cast(
    monkeypatch: pytest.MonkeyPatch, histogram: bool,
) -> None:
    from portrait_craft.retouch import foundation_vision

    axis = np.linspace(0, 1, 33, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    base = np.stack([r, g, b], axis=-1)

    def adaptive(image):
        # A spatial predictor with a strong response to the first column.
        offset = np.float32(0.25 if image[0, 0, 0] >= 0.5 else -0.25)
        return None, np.clip(base + offset, 0.0, 1.0)

    models = SimpleNamespace(
        predict_neural_color_lut=lambda *_: None,
        predict_fivek_adaptive_3dlut=adaptive,
    )
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: models)
    src = np.tile(np.array([[0.28, 0.22, 0.67], [0.68, 0.69, 0.41]], np.float32), (256, 128, 1))
    cfg = _settings(method="neural_lut", histogram_match=histogram)
    shifted = np.roll(src, 1, axis=1)
    same = prepare_color_match(shifted, cfg).apply_float(src)
    np.testing.assert_allclose(same, src, atol=1e-6, rtol=0)
    tint = np.array([1.0, 0.3, -0.7], dtype=np.float32) / 255
    tinted = prepare_color_match(shifted + tint, cfg).apply_float(src)
    np.testing.assert_allclose(tinted, src + tint, atol=0.002, rtol=0)


@pytest.mark.parametrize("method", ["lut_3d", "neural_lut"])
@pytest.mark.parametrize("regional", [False, True])
def test_native_match_keeps_immutable_tables_and_accepts_per_tile_masks(
    method: str, regional: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from portrait_craft.retouch import color_match, foundation_vision

    class Offline:
        @staticmethod
        def predict_neural_color_lut(*args):
            return None

        @staticmethod
        def predict_fivek_adaptive_3dlut(*args):
            return None

    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", Offline)
    rng = np.random.default_rng(9021)
    rgb = rng.uniform(0.2, 0.76, (73, 157, 3)).astype(np.float32)
    matte = np.zeros(rgb.shape[:2], dtype=np.float32)
    matte[:, :68] = 1
    matte[:, 68:85] = np.linspace(1, 0, 17)
    ref = rgb + (2 * matte - 1)[..., None] * np.array([0.14, 0.1, -0.035], dtype=np.float32)
    guard = np.zeros_like(matte)
    guard[9:58, 39:98] = 1
    settings = _settings(
        method=method, histogram_match=True, protect_skin=True, region_match=regional,
        tone_strength=0.24, color_strength=0.82,
    )
    grade = prepare_color_match(ref, settings, reference_subject=matte)
    expected = grade.apply_float(rgb, subject_mask=matte, skin_mask=guard)
    subject = matte if regional else None
    tiles = grade.prepare_tiles(rgb, subject)
    assert isinstance(tiles, color_match.ColorMatchLuts)
    assert not tiles.primary.table.flags.writeable
    if regional:
        assert tiles.background is not None and not tiles.background.table.flags.writeable
        assert tiles.color_evidence is not None and not tiles.color_evidence.flags.writeable
        with pytest.raises(ValueError, match="subject mask"):
            tiles.apply_float(rgb, skin_mask=guard, subject_mask=None)
    else:
        assert tiles.background is None and tiles.color_evidence is None

    def compare(box):
        out = tiles.apply_float(
            rgb[box], skin_mask=guard[box], subject_mask=matte[box] if regional else None,
        )
        np.testing.assert_array_equal(out, expected[box])

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(compare, [np.s_[1:63, 5:56], np.s_[9:, 63:89], np.s_[:36, 99:]]))
    with pytest.raises(ValueError, match="Skin mask"):
        tiles.apply_float(rgb, skin_mask=guard[:3], subject_mask=subject)
    with pytest.raises(ValueError, match="Subject mask"):
        tiles.apply_float(rgb, skin_mask=guard, subject_mask=matte[:, :3])
    if regional:
        fallback = grade.prepare_tiles(rgb, np.zeros_like(matte))
        assert isinstance(fallback, color_match.ColorMatchLuts)
        assert fallback.background is None and fallback.color_evidence is None


@pytest.mark.parametrize("method", ["reinhard", "lut_3d", "neural_lut"])
@pytest.mark.parametrize("with_reference_matte", [False, True])
def test_match_area_is_not_lost_with_global_fallback_or_an_empty_native_tile(
    method: str, with_reference_matte: bool,
) -> None:
    from portrait_craft.retouch.color_match import ColorMatchLuts, export_color_match_cube

    rng = np.random.default_rng(621)
    src = rng.uniform(0.15, 0.67, (68, 131, 3)).astype(np.float32)
    ref = src + np.array([0.16, 0.09, -0.06], dtype=np.float32)
    person = np.zeros(src.shape[:2], dtype=np.float32)
    person[:, :64] = 1
    person[:, 60:70] = np.linspace(1, 0, 10)
    skin = np.zeros_like(person)
    skin[16:32, 12:34] = 1
    person.setflags(write=False)
    skin.setflags(write=False)
    before = src.copy()
    config = _settings(
        method=method, histogram_match=True, protect_skin=True, region_match=True,
        strength=0, tone_strength=0.72, color_strength=0.95,
    )
    all_pixels = prepare_color_match(ref, config, reference_subject=person if with_reference_matte else None)
    full = all_pixels.apply_float(src, skin_mask=skin, subject_mask=person)
    for area in ("subject", "background"):
        local = prepare_color_match(
            ref, config.model_copy(update={"match_area": area}),
            reference_subject=person if with_reference_matte else None,
        )
        stats = local.estimate_source_stats(src, person)
        assert stats is not None and stats.has_subject and stats.use_regions == with_reference_matte
        out = local.apply_float(src, skin_mask=skin, subject_mask=person, source_stats=stats)
        inside = person == int(area == "subject")
        outside = person == int(area != "subject")
        np.testing.assert_array_equal(out[outside], src[outside])
        np.testing.assert_array_equal(out[skin == 1], src[skin == 1])
        np.testing.assert_array_equal(out[inside], full[inside])
        assert np.mean(np.abs(out[inside] - src[inside])) > 0.01
        tiles = local.prepare_tiles(src, person)
        for box in (np.s_[6:33, 3:19], np.s_[2:58, 89:122], np.s_[24:61, 45:87]):
            if isinstance(tiles, ColorMatchLuts):
                part = tiles.apply_float(src[box], skin_mask=skin[box], subject_mask=person[box])
            else:
                part = local.apply_float(src[box], skin_mask=skin[box], subject_mask=person[box], source_stats=tiles)
            np.testing.assert_array_equal(part, out[box])
        with pytest.raises(ValueError, match="局部追色"):
            export_color_match_cube(local, source_image=src)
    np.testing.assert_array_equal(src, before)


@pytest.mark.parametrize("method", ["reinhard", "lut_3d", "neural_lut"])
def test_match_area_does_not_invert_a_missing_uncertain_or_invalid_subject(method: str) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _settings(match_area="unknown")
    rng = np.random.default_rng(6190)
    src = rng.uniform(0.15, 0.68, (41, 78, 3)).astype(np.float32)
    person = np.zeros(src.shape[:2], dtype=np.float32)
    person[:, :44] = 1
    invalid = person.copy()
    invalid[3, 9] = np.nan
    speck = np.zeros_like(person)
    speck[3, 9] = 1
    target = Image.fromarray(np.rint(255 * src).astype(np.uint8))
    for area in ("subject", "background"):
        config = _settings(method=method, match_area=area)
        assert config.uses_regions
        selected = prepare_color_match(src + 0.14, config, reference_subject=person)
        for mask in (None, np.zeros_like(person), np.full_like(person, 0.31), speck, invalid):
            np.testing.assert_array_equal(selected.apply_float(src, subject_mask=mask), src)
        edited = np.asarray(selected.apply(target, subject_mask=person))
        outside = person == int(area == "background")
        np.testing.assert_array_equal(edited[outside], np.asarray(target)[outside])
        assert np.max(np.abs(edited[~outside].astype(int) - np.asarray(target)[~outside])) > 5


@pytest.mark.parametrize("method", ["reinhard", "lut_3d", "neural_lut"])
@pytest.mark.parametrize("histogram", [False, True])
@pytest.mark.parametrize("area", ["subject", "background"])
def test_local_match_feathers_only_the_requested_reference_region(
    method: str, histogram: bool, area: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import foundation_vision
    from portrait_craft.retouch.color_match import ColorMatchLuts

    if method == "neural_lut":
        axis = np.linspace(0, 1, 17, dtype=np.float32)
        b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
        grid = np.stack([r, g, b], axis=-1)

        def predict(values, sample):
            delta = sample.reshape(-1, 3).mean(axis=0) - values.reshape(-1, 3).mean(axis=0)
            return np.clip(grid + delta, 0.0, 1.0)

        suite = SimpleNamespace(predict_neural_color_lut=predict, predict_fivek_adaptive_3dlut=lambda _: None)
        monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: suite)

    # A soft edge of shared colours, with opposite casts on the *other*
    # part of the reference. Only that unselected part changes between runs.
    ramp = np.linspace(0.24, 0.71, 57, dtype=np.float32)
    source = np.broadcast_to(ramp[:, None, None], (57, 101, 3)).copy()
    matte = np.zeros(source.shape[:2], dtype=np.float32)
    matte[:, :40] = 1
    matte[:, 40:61] = np.linspace(1, 0, 21)
    reference_matte = (matte >= 0.5).astype(np.float32)
    excluded = reference_matte == (0 if area == "subject" else 1)
    protect = np.zeros_like(matte)
    protect[15:27, 43:58] = 1
    settings = _settings(
        method=method, match_area=area, histogram_match=histogram, protect_skin=True,
        tone_strength=0.65 if histogram else None, color_strength=0.86 if histogram else None,
    )
    samples = []
    for sign in (-1, 1):
        reference = source + np.array([0.095, 0.025, -0.06], dtype=np.float32)
        reference[excluded] = source[excluded] + sign * np.array([0.18, 0.09, -0.11], dtype=np.float32)
        match = prepare_color_match(reference, settings, reference_subject=reference_matte)
        stats = match.estimate_source_stats(source, matte)
        assert stats is not None and stats.use_regions
        result = match.apply_float(source, skin_mask=protect, subject_mask=matte, source_stats=stats)
        np.testing.assert_array_equal(result[protect == 1], source[protect == 1])
        unchanged = matte == (0 if area == "subject" else 1)
        np.testing.assert_array_equal(result[unchanged], source[unchanged])
        assert np.max(np.abs(result[:, 50] - source[:, 50])) > 0.006
        part = np.s_[4:49, 41:60]
        transfer = match.prepare_tiles(source, matte)
        if isinstance(transfer, ColorMatchLuts):
            assert transfer.background is None and transfer.color_evidence is not None
            cropped = transfer.apply_float(source[part], skin_mask=protect[part], subject_mask=matte[part])
        else:
            cropped = match.apply_float(
                source[part], skin_mask=protect[part], subject_mask=matte[part], source_stats=transfer,
            )
        np.testing.assert_array_equal(cropped, result[part])
        samples.append(result)
    np.testing.assert_array_equal(*samples)


def test_neural_background_meter_uses_only_background_and_is_bounded() -> None:
    from portrait_craft.retouch.color_match import _background_meter

    source = np.random.default_rng(3041).uniform(0.13, 0.91, (547, 831, 3)).astype(np.float32)
    background = np.zeros(source.shape[:2], dtype=bool)
    background[:, :470] = True
    measured = _background_meter(source, background)
    assert measured is not None and not measured.flags.writeable
    assert measured.base is None and measured.nbytes <= 30 * 1024
    assert np.any(measured < 0) and np.any(measured > 0)
    source[~background] = 1 - source[~background]
    np.testing.assert_array_equal(_background_meter(source, background), measured)
    assert _background_meter(source[:16], background[:16]) is None


def test_neural_background_meter_rejects_missing_features_and_unrelated_light() -> None:
    from portrait_craft.retouch.color_match import _match_background_lightness

    axis = np.linspace(0, 1, 17, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1)
    guess = grid ** 1.34
    guess.setflags(write=False)
    ramp = np.tile(np.linspace(0.18, 0.92, 48, dtype=np.float32)[None, :, None], (48, 1, 3))
    random = np.random.default_rng(177).uniform(0.15, 0.93, ramp.shape).astype(np.float32)
    sparse = np.full_like(ramp, -1.0)
    sparse[:2] = ramp[:2]
    for other in (None, sparse, random, 1 - ramp, np.full_like(ramp, 0.48)):
        assert _match_background_lightness(guess, grid, ramp, other) is guess
    assert _match_background_lightness(grid, grid, ramp, ramp * 0.93) is grid


def test_neural_meter_recovers_uneven_light_without_repainting_the_subject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import foundation_vision
    from portrait_craft.retouch.tonal_math import rgb_to_lab_float

    axis = np.linspace(0, 1, 17, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1)
    # This predictor darkens everything. The desired adjustment is strong
    # in shadows but small on the bright backdrop.
    predictor = grid ** 1.42
    predictor.setflags(write=False)
    suite = SimpleNamespace(
        predict_neural_color_lut=lambda *_: predictor, predict_fivek_adaptive_3dlut=lambda _: None,
    )
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: suite)
    strip = np.linspace(0.08, 0.94, 144, dtype=np.float32)
    source = np.broadcast_to(strip[:, None, None], (144, 198, 3)).copy()
    matte = np.zeros(source.shape[:2], dtype=np.float32)
    matte[:, :67] = 1
    reference = source - 0.14 * np.sin(np.pi * source) * (1.0 - source)
    reference[:, :67] = 0.63
    settings = _settings(method="neural_lut", match_area="background")
    match = prepare_color_match(reference, settings, reference_subject=matte)
    graded = match.apply_float(source, subject_mask=matte)
    np.testing.assert_array_equal(graded[:, :67], source[:, :67])
    measured = rgb_to_lab_float(graded)[..., 0]
    desired = rgb_to_lab_float(reference)[..., 0]
    origin = rgb_to_lab_float(source)[..., 0]
    assert np.all(np.diff(measured[:, -1]) > 0)
    assert np.mean(abs(measured[:, -1] - desired[:, -1])) < np.mean(abs(origin[:, -1] - desired[:, -1]))
    assert np.mean(abs(measured[-30:, -1] - desired[-30:, -1])) < 2.0
    tiles = match.prepare_tiles(source, matte)
    cut = np.s_[71:121, 53:115]
    np.testing.assert_array_equal(
        tiles.apply_float(source[cut], subject_mask=matte[cut], skin_mask=None), graded[cut],
    )


@pytest.mark.parametrize("histogram", [False, True])
def test_neural_meter_separates_sky_from_neutral_wall_at_similar_brightness(
    monkeypatch: pytest.MonkeyPatch, histogram: bool,
) -> None:
    from dataclasses import replace

    from portrait_craft.core.luts import apply_lut_float
    from portrait_craft.retouch import foundation_vision
    from portrait_craft.retouch.color_match import NeuralLutSourceStats
    from portrait_craft.retouch.tonal_math import rgb_to_lab_float

    axis = np.linspace(0, 1, 17, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1)
    predictor = grid ** 1.22
    predictor.setflags(write=False)
    suite = SimpleNamespace(
        predict_neural_color_lut=lambda *_: predictor, predict_fivek_adaptive_3dlut=lambda _: None,
    )
    # Pale blue and neutral surfaces overlap in lightness. Only the sky
    # needs a strong change in saturation and brightness.
    ramp = np.linspace(0.1, 0.93, 192, dtype=np.float32)
    source = np.broadcast_to(ramp[:, None, None], (192, 256, 3)).copy()
    surface = np.s_[:, 64:160]
    sky = np.s_[:, 160:]
    source[sky] *= np.array([0.77, 0.94, 1.0], dtype=np.float32)
    matte = np.zeros(source.shape[:2], dtype=np.float32)
    matte[:, :64] = 1.0
    reference = source ** 1.18
    reference[sky] = source[sky] ** 1.26 * np.array([0.41, 0.78, 0.92], dtype=np.float32)
    reference[:, :64] = 0.72
    settings = _settings(method="neural_lut", match_area="background", protect_skin=True, histogram_match=histogram)
    monkeypatch.setattr(foundation_vision, "get_builtin_micro_suite", lambda: suite)
    match = prepare_color_match(reference, settings, reference_subject=matte)
    stats = match.estimate_source_stats(source, matte)
    assert isinstance(stats, NeuralLutSourceStats) and stats.background_meter is not None

    def paint(measurement):
        return match.apply_float(source, subject_mask=matte, source_stats=measurement)

    result = paint(stats)
    baseline = paint(replace(stats, background_meter=None))
    np.testing.assert_array_equal(result[:, :64], source[:, :64])
    # A reference with reversed illumination should leave the unpaired
    # prediction intact, even with the same palette and number of samples.
    reversed_sample = stats.background_meter[::-1]
    np.testing.assert_array_equal(paint(replace(stats, background_meter=reversed_sample)), baseline)
    goal = rgb_to_lab_float(reference)
    actual = rgb_to_lab_float(result)
    prior = rgb_to_lab_float(baseline)
    error = np.linalg.norm(actual - goal, axis=-1)
    old_error = np.linalg.norm(prior - goal, axis=-1)
    assert error[sky].mean() < 0.8 * old_error[sky].mean()
    assert error[surface].mean() < np.linalg.norm(rgb_to_lab_float(source)[surface] - goal[surface], axis=-1).mean()
    assert np.min(np.diff(actual[:, 64:, 0], axis=0)) > 0

    # Check colours outside the sample as well. A yellow-to-white ramp
    # changes only blue, so even a slight tone reversal can leave a band.
    tints = np.array([[0, 0, 1], [0.04, 0.12, 1], [0.7, 0.8, 1], [1, 0.5, 0.2]], dtype=np.float32)
    strip = tints[:, None] * np.linspace(0, 1, 256, dtype=np.float32)[None, :, None]
    colors = np.concatenate((strip, 1 - strip[:, ::-1]))
    lut = match.transform.build_cube_lut(stats, region="bg", protect_skin=True)
    lightness = rgb_to_lab_float(apply_lut_float(colors, lut))[..., 0]
    assert np.min(np.diff(lightness, axis=1)) >= -1e-4
    part = np.s_[31:133, 35:228]
    tiles = match.prepare_tiles(source, matte)
    np.testing.assert_array_equal(
        tiles.apply_float(source[part], subject_mask=matte[part], skin_mask=None), result[part],
    )


def test_neural_meter_keeps_ordered_lightness_on_saturated_cube_edges() -> None:
    from portrait_craft.retouch.color_match import _preserve_lattice_contrast
    from portrait_craft.retouch.tonal_math import rgb_to_lab_float

    axis = np.linspace(0, 1, 17, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1)
    # A predictor that reacts to blue by dimming the other channels.
    grey = 0.27 + 0.33 * g + 0.16 * r - 0.14 * b
    guess = np.repeat(grey[..., None], 3, axis=-1)
    guess.setflags(write=False)
    adjusted = _preserve_lattice_contrast(guess, grid)
    assert adjusted.shape == grid.shape and adjusted.dtype == np.float32
    assert np.isfinite(adjusted).all() and adjusted.min() >= 0 and adjusted.max() <= 1
    lightness = rgb_to_lab_float(adjusted.reshape(-1, 17, 3))[..., 0].reshape(17, 17, 17)
    for i in range(3):
        assert np.min(np.diff(lightness, axis=i)) >= -1e-4
    np.testing.assert_allclose(_preserve_lattice_contrast(grid, grid), grid, atol=2e-5)


def test_match_area_lab_conversion_agrees_at_strip_edges_and_single_pixels() -> None:
    from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float

    rng = np.random.default_rng(952)
    pixels = rng.random((259, 571, 3), dtype=np.float32)
    pixels[:, 0] = (0.0, 0.04045, 1.0)
    pixels.setflags(write=False)
    lab = rgb_to_lab_float(pixels)
    result = lab_to_rgb_float(lab)
    for box in (np.s_[1:2, :1], np.s_[24:201, 3:19], np.s_[128:147, 88:119],
                np.s_[114:239, 87:211], np.s_[33:, 19:], np.s_[7:15, 21:29]):
        part = rgb_to_lab_float(pixels[box])
        np.testing.assert_array_equal(part, lab[box])
        np.testing.assert_array_equal(lab_to_rgb_float(part), result[box])


def test_match_area_does_not_fall_back_to_unrestricted_custom_transform() -> None:
    from portrait_craft.retouch.color_match import PreparedColorMatch

    custom = SimpleNamespace(apply=lambda *a, **k: pytest.fail("Refusing to grade the entire image"))
    for options in ({"match_area": "background"}, {"tone_strength": 0.1}):
        selected = PreparedColorMatch(_settings(**options), custom)
        with pytest.raises(ValueError, match="matcher"):
            selected.apply(_solid((91, 49, 71)))
