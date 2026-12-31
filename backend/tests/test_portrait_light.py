"""Control and sample contracts for portrait auto exposure and group fill."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from portrait_craft.core.edit_settings import ColorAdjustments
from portrait_craft.retouch.adjustments import (
    _adjust_color,
    _adjust_tone,
    solve_white_balance_for_patch,
)
from portrait_craft.retouch.autopilot import compute_autopilot
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.lighting import _interior_fill_mask, apply_local_lighting
from portrait_craft.retouch.portrait_light import FaceLighting, meter_portrait_light
from portrait_craft.retouch.tonal_math import lab_to_rgb, lab_to_rgb_float, rgb_to_lab_float


def _group(*colors, backdrop=32):
    height, width = 200, 160 * len(colors) + 120
    lab = np.full((height, width, 3), (backdrop, 0, 0), np.float32)
    faces = []
    for idx, color in enumerate(colors):
        x = 100 + idx * 160
        mask = np.zeros((height, width), np.uint8)
        mask[60:150, x:x+80] = 255
        lab[mask > 0] = color
        faces.append(AnalyzedFace(np.zeros((478, 2), np.float32), mask, (x, 60, x + 80, 150)))
    return lab_to_rgb(lab), faces


def test_portrait_fill_requires_similar_skin_and_a_consistent_light_gap() -> None:
    image, faces = _group((66, 12, 15), (74, 13, 14))
    a, b = meter_portrait_light(image, faces)
    assert a.target_l is not None and 69 < a.target_l < 74 and 4 < a.fill <= 5.2
    assert b == FaceLighting()
    assert meter_portrait_light(image, faces[::-1]) == [b, a]
    assert meter_portrait_light(image, faces, excluded=frozenset({1})) == [FaceLighting()] * 2
    image[60:150, 100:127] = (108, 84, 72)
    image[60:150, 153:180] = (225, 190, 162)
    assert meter_portrait_light(image, faces) == [FaceLighting()] * 2


@pytest.mark.parametrize(
    "other", [(44, 12, 15), (65, 21, 22), (54, 9, 18), (73, 12, 14), (88, 10, 15)],
)
def test_portrait_fill_does_not_normalize_distinct_complexions_or_outliers(other) -> None:
    image, faces = _group(other, (74, 12, 14))
    assert meter_portrait_light(image, faces) == [FaceLighting()] * 2
    image, faces = _group((65, 12, 15), (65, 12, 15), (84, 12, 15))
    assert meter_portrait_light(image, faces) == [FaceLighting()] * 3


def test_portrait_fill_needs_real_backlight_and_recoverable_skin() -> None:
    image, faces = _group((43, 16, 12))
    image[151:] = 254  # A white dress.
    image[:28, 30:63] = 255  # A small light.
    assert meter_portrait_light(image, faces) == [FaceLighting()]
    image[:60] = 218
    assert 4.5 < meter_portrait_light(image, faces)[0].fill <= 6.2
    image[60:130] = 10
    assert meter_portrait_light(image, faces) == [FaceLighting()]
    image[60:150] = 100
    faces[0].bounds = (-80, -40, -20, -15)
    assert meter_portrait_light(image, faces) == [FaceLighting()]
    faces[0].bounds = (100, 60, 180, 150)
    faces[0].skin_mask[:] = 0
    assert meter_portrait_light(image, faces) == [FaceLighting()]


@pytest.mark.parametrize("size", [240, 960])
def test_portrait_fill_keeps_a_gradual_hairline_taper(size: int) -> None:
    mask = np.full((size, size), 255, np.uint8)
    ramp = size // 12
    mask[:ramp] = np.rint(np.linspace(0, 255, ramp))[:, None]
    result = _interior_fill_mask(mask)
    np.testing.assert_array_equal(result[ramp // 3:], mask[ramp // 3:])
    assert np.all(result <= mask)


def test_local_fill_has_soft_inward_edges_and_respects_the_zero_control() -> None:
    rgb, faces = _group((60, 17, 19))
    face = faces[0]
    mask = face.skin_mask
    mask[73:132, 120:124] = 0
    rgb[110, 137] = 0
    rgb[110, 138] = 251
    rgb[110, 139] = [253, 128, 110]
    before = rgb.copy()

    def render(amount, lift):
        return apply_local_lighting(
            rgb, face.landmarks, mask, under_eye_strength=0, face_light_strength=lift,
            background_luma=0, portrait_fill=amount,
        )

    np.testing.assert_array_equal(render(6.2, 0.0), rgb)
    np.testing.assert_array_equal(render(0.0, 0.25), rgb)
    edited = render(6.2, 0.25)
    np.testing.assert_array_equal(rgb, before)
    np.testing.assert_array_equal(edited[mask == 0], rgb[mask == 0])
    np.testing.assert_array_equal(edited[110, 137:139], rgb[110, 137:139])
    diff = edited.astype(int) - rgb
    assert 0 < diff[102, 124, 0] < diff[102, 129, 0] < 17
    np.testing.assert_array_equal(diff[102, 129], diff[102, 129, 0])
    assert abs(int(diff[110, 139, 0])) <= 2
    assert diff[102, 129, 0] < int(render(6.2, 1.0)[102, 129, 0]) - int(rgb[102, 129, 0])


@pytest.mark.parametrize("side", [200, 860])
def test_fill_does_not_flatten_fine_shading_in_bright_skin(side: int) -> None:
    y, x = np.indices((side, side))
    pores = 5 * np.cos(x * 1.4) * np.cos(y * 1.9)
    rgb = np.rint(np.array([224, 191, 171]) + pores[..., None]).astype(np.uint8)
    mask = np.full(rgb.shape[:2], 255, np.uint8)
    image = apply_local_lighting(
        rgb, np.zeros((478, 2), np.float32), mask, under_eye_strength=0,
        face_light_strength=0.5, background_luma=0, portrait_fill=5.2,
    )
    region = np.s_[side // 4:side * 3 // 4, side // 4:side * 3 // 4, 1]
    original = rgb[region].astype(np.float32)
    output = image[region].astype(np.float32)
    assert 4 < np.mean(output - original) < 12
    assert 0.95 < output.std() / original.std() < 1.04
    assert np.corrcoef(output.ravel(), original.ravel())[0, 1] > 0.97


def test_fill_keeps_mark_contrast_without_a_dark_halo_or_mask_leak() -> None:
    rgb = np.full((240, 240, 3), (175, 131, 113), np.uint8)
    cv2.circle(rgb, (105, 115), 4, (107, 71, 61), -1)
    support = np.full(rgb.shape[:2], 255, np.uint8)
    support[90:145, 136:140] = 0
    skin = support.copy()
    cv2.circle(skin, (105, 115), 6, 0, -1)
    edited = apply_local_lighting(
        rgb, np.zeros((478, 2), np.float32), skin, under_eye_strength=0,
        face_light_strength=0.28, background_luma=0, portrait_fill=5.5, fill_skin_mask=support,
    )
    delta = edited.astype(int) - rgb
    assert delta[115, 95, 0] > 4
    assert np.ptp(delta[115, 90:120, 0]) <= 1
    np.testing.assert_array_equal(edited[support == 0], rgb[support == 0])


def test_overrides_and_child_mode_disable_new_lighting_per_face() -> None:
    from PIL import Image

    from portrait_craft.core.edit_settings import EditSettings
    from portrait_craft.core.models import FaceEdit, FaceRetouchOverrides, RetouchStrengths
    from portrait_craft.core.presets import resolve_preset
    from portrait_craft.retouch.engine import LocalRetouchEngine
    from portrait_craft.retouch.face import FACE_OVAL

    rgb, faces = _group((65, 13, 15), (73, 13, 15))
    for face in faces:
        cx, cy = face.bounds[0] + 40, 105
        face.landmarks[:] = (cx, cy)
        theta = np.linspace(0, 2 * np.pi, len(FACE_OVAL), endpoint=False)
        face.landmarks[list(FACE_OVAL)] += np.column_stack((40 * np.cos(theta), 45 * np.sin(theta)))
    preset = resolve_preset("natural_portrait")
    preset.adjustments = EditSettings()
    values = {key: 0.0 for key, field in RetouchStrengths.model_fields.items() if field.annotation is float}
    values.update(shadow_lift=0.2, preserve_texture=0.95)
    preset.strengths = RetouchStrengths.model_validate(values)
    engine = LocalRetouchEngine()
    summary = engine.summarize(faces, rgb.shape, provider="test", bodies=[])
    cache, perception = {}, {}

    def render():
        return np.asarray(engine.retouch(
            Image.fromarray(rgb), preset, summary, faces=faces, bodies=[], background_luma_override=0.0,
            face_crop_cache=cache, perception_cache=perception,
        ).image)

    first = render()
    assert first[98, 139, 0] > rgb[98, 139, 0]
    np.testing.assert_array_equal(first[faces[1].skin_mask > 0], rgb[faces[1].skin_mask > 0])
    for override in (FaceRetouchOverrides(dodge_burn=0.0), FaceRetouchOverrides(subject_role_override="child")):
        preset.face_edits = [FaceEdit(face_index=0, overrides=override)]
        np.testing.assert_array_equal(render(), rgb)
    preset.face_edits = []
    np.testing.assert_array_equal(render(), first)
    preset.child_safe = True
    np.testing.assert_array_equal(render(), rgb)


def _metered_samples(
    light: float, backdrop: float, *, other_width: int = 0, chroma=(13.0, 16.0),
    cast=(0.0, 0.0), reverse=False,
):
    """Render fixed skin and background samples through the actual darkroom controls."""
    lab = np.full((80, 150, 3), (backdrop, *cast), np.float32)
    faces = []

    def add(x, width, color):
        mask = np.zeros(lab.shape[:2], np.uint8)
        mask[18:60, x:x + width] = 255
        lab[mask > 0] = color
        faces.append(AnalyzedFace(np.zeros((478, 2), np.float32), mask, (x, 18, x + width, 60)))

    add(24, 39, (light, *chroma))
    if other_width:
        add(94, other_width, (73, 11, 12))
    rgb = lab_to_rgb_float(lab)
    result = compute_autopilot(rgb, faces[::-1] if reverse else faces)
    settings = ColorAdjustments(**result.model_dump(
        include={"exposure", "contrast", "shadows", "highlights", "blacks", "whites", "tint", "temperature"},
    ))
    strip = rgb[40:41, [42, 110, 0]]
    return result, rgb_to_lab_float(_adjust_color(strip, settings))[0]


@pytest.mark.parametrize("backdrop", [12, 52, 95])
def test_scene_diagnosis_does_not_create_steps_in_portrait_exposure(
    monkeypatch: pytest.MonkeyPatch, backdrop: int,
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    for center in (47.0, 54.0, 77.5):
        results = [_metered_samples(center + d, backdrop) for d in (-0.25, 0, 0.25)]
        samples = np.stack([r[1] for r in results])
        assert np.min(np.diff(samples[:, 0, 0])) >= -0.025
        assert np.max(np.abs(np.diff(samples[..., 0], axis=0))) < 0.55
        if center == 77.5:
            assert results[0][0].scene_kind != "overexposed"
            assert results[-1][0].scene_kind == "overexposed"


def test_dual_portrait_does_not_switch_subjects_when_area_order_flips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    samples = []
    for width in (38, 39, 40):
        args = dict(other_width=width, chroma=(17, 21))
        result, lab = _metered_samples(46, 54, **args)
        assert result == _metered_samples(46, 54, reverse=True, **args)[0]
        assert result.faces_detected == 2 and lab[1, 0] - lab[0, 0] > 18
        samples.append(lab)
    assert np.max(np.linalg.norm(np.diff(samples, axis=0), axis=2)) < 0.25


@pytest.mark.parametrize("cast", [(0.0, 0.0), (2.0, 7.0)])
def test_white_balance_does_not_use_skin_as_a_gray_card_when_a_wall_clips(
    monkeypatch: pytest.MonkeyPatch, cast: tuple[float, float],
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    results = [_metered_samples(62, wall, cast=cast) for wall in (93.8, 94, 94.2, 96, 99)]
    face = np.stack([lab[0] for _, lab in results])
    assert np.max(np.linalg.norm(np.diff(face[:3], axis=0), axis=1)) < 0.65
    assert abs(results[-1][0].temperature) < 0.025
    assert abs(results[-1][0].tint) < 0.025


@pytest.mark.parametrize("chroma", [(10, 10), (12, 19), (18, 14), (22, 21)])
@pytest.mark.parametrize("backdrop", [42, 75, 100])
def test_neutral_or_clipped_backdrop_preserves_complexion(
    monkeypatch: pytest.MonkeyPatch, backdrop: int, chroma: tuple[int, int],
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    result, lab = _metered_samples(57, backdrop, chroma=chroma)
    assert abs(result.temperature) < 0.025
    assert abs(result.tint) < 0.03
    np.testing.assert_allclose(lab[0, 1:], chroma, atol=0.4)


@pytest.mark.parametrize("cast", [(0, 15), (0, -13), (-11, 0), (10, -6)])
def test_shared_cast_is_reduced_on_skin_and_background(
    monkeypatch: pytest.MonkeyPatch, cast: tuple[int, int],
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    chroma = np.array([14, 16])
    _, lab = _metered_samples(54, 58, chroma=tuple(chroma + cast), cast=cast)
    for residual in (lab[0, 1:] - chroma, lab[-1, 1:]):
        assert np.linalg.norm(residual) < 0.8 * np.linalg.norm(cast)
        assert np.dot(residual, cast) >= -0.01


@pytest.mark.parametrize("cast", [(-13, 7), (13, -7)])
def test_strong_green_or_magenta_cast_is_corrected_on_both_skin_and_set(
    monkeypatch: pytest.MonkeyPatch, cast: tuple[int, int],
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    target = np.array([14, 16])
    result, lab = _metered_samples(57, 58, chroma=tuple(target + cast), cast=cast)
    assert 0.55 < abs(result.tint) <= 0.8
    assert result.tint * cast[0] < 0
    for residual in (lab[0, 1:] - target, lab[-1, 1:]):
        assert np.linalg.norm(residual) < 0.60 * np.linalg.norm(cast)
        assert np.dot(residual, cast) >= 0


@pytest.mark.parametrize("chroma,wall", [
    ((27, 9), (0, 0)), ((1, 23), (0, 0)),  # Skin alone
    ((27, 9), (-13, 7)), ((1, 23), (13, -7)),  # Opposite cast
    ((27, 26), (13, 10)), ((19, 19), (23, -18)),  # Warm skin or coloured set
])
def test_tint_stays_conservative_without_independent_cast_evidence(
    monkeypatch: pytest.MonkeyPatch, chroma: tuple[int, int], wall: tuple[int, int],
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    result, _ = _metered_samples(57, 58, chroma=chroma, cast=wall)
    assert abs(result.tint) <= 0.4


def test_empty_skin_masks_cannot_unlock_extra_tint_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    lab = np.full((80, 150, 3), (58, -13, 7), np.float32)
    lab[18:60, 24:63] = (57, 1, 23)
    rgb = lab_to_rgb_float(lab)
    mask = np.zeros(lab.shape[:2], np.uint8)
    face = AnalyzedFace(np.zeros((478, 2), np.float32), mask, (24, 18, 63, 60))
    before = rgb.copy()
    assert abs(compute_autopilot(rgb, [face]).tint) <= 0.4
    assert abs(compute_autopilot(rgb, []).tint) <= 0.4
    mask[18:60, 24:63] = 255
    assert compute_autopilot(rgb, [face]).tint > 0.55
    np.testing.assert_array_equal(rgb, before)


@pytest.mark.parametrize("cast", [(-22, 25), (26, -18), (12, 26)])
def test_colourful_wall_alone_does_not_tint_the_face(
    monkeypatch: pytest.MonkeyPatch, cast: tuple[int, int],
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    _, lab = _metered_samples(56, 56, chroma=(14, 16), cast=cast)
    np.testing.assert_allclose(lab[0, 1:], [14, 16], atol=0.6)


@pytest.mark.parametrize("channel,threshold", [(0, 7.5), (0, 18.5), (1, 11), (1, 20.5)])
def test_skin_anchor_is_continuous_under_a_small_color_shift(
    monkeypatch: pytest.MonkeyPatch, channel: int, threshold: float,
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    samples = []
    for delta in (-0.1, 0, 0.1):
        chroma = [13, 16]
        chroma[channel] = threshold + delta
        samples.append(_metered_samples(62, 54, chroma=chroma)[1])
    assert np.max(np.linalg.norm(np.diff(samples, axis=0), axis=2)) < 0.20


@pytest.mark.parametrize("backdrop", [80, 97])
def test_autopilot_keeps_a_white_studio_bright_without_dimming_the_subject(
    monkeypatch: pytest.MonkeyPatch, backdrop: int,
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    rgb, faces = _group((59, 14, 16), backdrop=backdrop)
    src = rgb.astype(np.float32) / 255.0
    result = compute_autopilot(src, faces)
    assert result.scene_kind == "balanced"
    assert 0 <= result.exposure < 0.25 and result.highlights < 0
    adjusted = _adjust_color(src, ColorAdjustments(**result.model_dump(
        include={"exposure", "contrast", "shadows", "highlights", "blacks", "whites", "tint", "temperature"},
    )))
    light = rgb_to_lab_float(adjusted)[..., 0]
    assert 58.5 < light[90, 140] < 65
    assert light[0, 0] > backdrop - 8
    assert compute_autopilot(src, []).scene_kind == "overexposed"


def test_backlit_auto_uses_exposure_and_keeps_contrast_instead_of_flattening_shadows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    rgb, faces = _group((43, 18, 17), backdrop=77)
    rgb[96:, :100] = 17
    rgb[96:, 180:] = 38
    src = rgb.astype(np.float32) / 255.0
    matte = (faces[0].skin_mask > 0).astype(np.float32)
    result = compute_autopilot(src, faces, subject_matte=matte)
    assert result.scene_kind == "backlit"
    assert 0 < result.shadows < 0.3
    settings = ColorAdjustments(**result.model_dump(
        include={"exposure", "contrast", "shadows", "highlights", "blacks", "whites"},
    ))
    ramp = np.array([0, 30, 40, 50, 60, 70, 80, 90, 100], np.float32)
    tone = _adjust_tone(ramp, settings)
    assert np.min(np.diff(tone)) > 0.1 and tone[0] == 0.0
    assert tone[3] - tone[2] > 7.0 and 46.0 < tone[2] < 60.0


def test_mixed_backlight_keeps_dark_frames_and_hair_without_crushing_skin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    # A dark jacket and a light backdrop, with a warm key light falling
    # on just one side of the face. Bright accents have usable headroom.
    rgb, faces = _group((41, 18, 17), backdrop=83)
    rgb[94:, :91] = 6
    rgb[94:, 190:] = 6
    rgb[:54, :94] = 80
    rgb[65:82, 115:148] = (243, 194, 142)
    src = rgb.astype(np.float32) / 255.0
    matte = np.zeros(rgb.shape[:2], dtype=np.float32)
    matte[54:] = 1
    result = compute_autopilot(src, faces, subject_matte=matte)
    assert result.scene_kind == "backlit"
    settings = ColorAdjustments(**result.model_dump(
        include={"exposure", "contrast", "shadows", "highlights", "blacks", "whites"},
    ))
    ramp = np.array([0, 4, 8, 16, 22, 32, 41, 49, 68, 87, 97], np.float32)
    out = _adjust_tone(ramp, settings)
    assert out[0] == 0 and np.all(np.diff(out) > 0.5)
    assert 16 < out[3] < 24
    assert 50 < out[6] < 58
    assert out[6] - out[3] > 30
    assert out[-1] < 99.5


def test_negative_shadows_keep_hair_and_rim_tones_in_order() -> None:
    ramp = np.linspace(0, 100, 4096, dtype=np.float32)
    above = _adjust_tone(ramp, ColorAdjustments())
    for cut in (0.1, 0.2, 0.25, 0.30, 0.45, 0.7, 1.0):
        out = _adjust_tone(ramp, ColorAdjustments(shadows=-cut))
        assert out[0] == 0.0
        assert np.min(np.diff(out)) > 0.003
        assert np.all(out <= above + 1e-5)
        np.testing.assert_array_equal(out[ramp > 70], above[ramp > 70])
        above = out


@pytest.mark.parametrize("direction", [-1, 1])
def test_white_balance_does_not_colour_recovered_whites(direction: int) -> None:
    # Overexposed backdrop, nearly neutral shoulder of the dress and warm skin.
    src = lab_to_rgb_float(np.array([[[100, 0, 0], [98.8, 0, 0], [62, 20, 16]]], np.float32))
    settings = ColorAdjustments(
        exposure=0.12, highlights=-0.36, temperature=direction * 0.14, tint=direction * 0.40,
    )
    out = rgb_to_lab_float(_adjust_color(src, settings))[0]
    assert 85 < out[0, 0] < 99.8
    assert np.linalg.norm(out[0, 1:]) < 0.01
    assert np.linalg.norm(out[1, 1:]) < 0.25
    expected = np.array([20, 16]) + direction * np.array([4.35, 2.8])
    np.testing.assert_allclose(out[2, 1:], expected, atol=0.01)


def test_bright_neutral_card_can_still_be_corrected_by_the_picker() -> None:
    patch = lab_to_rgb_float(np.full((5, 7, 3), (97.5, 0.9, 1.5), np.float32))
    settings = ColorAdjustments(highlights=-0.18)
    temp, tint = solve_white_balance_for_patch(patch, settings)
    result = _adjust_color(patch, settings.model_copy(update={"temperature": temp, "tint": tint}))
    assert np.max(np.abs(rgb_to_lab_float(result)[..., 1:])) < 0.01


def test_balanced_highlight_ramp_is_smooth_in_both_precisions_and_across_strips() -> None:
    light = np.linspace(85, 100, 513, dtype=np.float32)
    ramp = np.zeros((light.size, 3, 3), dtype=np.float32)
    ramp[..., 0] = light[:, None]
    settings = ColorAdjustments(temperature=-0.22, tint=-0.36, highlights=-0.25)
    src = lab_to_rgb_float(ramp)
    edited = _adjust_color(src, settings)
    lab = rgb_to_lab_float(edited)[:, 1]
    assert np.all(np.diff(lab[:, 0]) > 0)
    assert np.max(np.abs(np.diff(lab[:, 1:], axis=0))) < 0.05
    assert np.max(np.abs(lab[-1, 1:])) < 0.01
    byte = _adjust_color(np.rint(src * 255).astype(np.uint8), settings)
    assert np.ptp(byte[-1]) == 0
    np.testing.assert_allclose(byte, np.rint(edited * 255), atol=2)


def test_autopilot_checks_skin_channel_headroom_even_with_a_dark_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("portrait_craft.retouch.autopilot.get_builtin_micro_suite", lambda: None)
    rgb, faces = _group((54, 18, 15), backdrop=45)
    rgb[62:85, 110:153] = [255, 167, 118]
    result = compute_autopilot(rgb.astype(np.float32) / 255, faces)
    assert result.exposure > 0.0 and result.highlights < -0.1


def test_exposure_lift_preserves_highlights_when_there_is_recovery_room() -> None:
    settings = ColorAdjustments(exposure=1.0, contrast=0.06, highlights=-0.36, whites=-0.1)
    ramp = np.linspace(80, 100, 1001, dtype=np.float32)
    recovered = _adjust_tone(ramp, settings)
    assert np.all(np.diff(recovered) > 0)
    assert recovered[0] + 2.0 < recovered[-1] < 100
    hard = _adjust_tone(ramp, ColorAdjustments(exposure=1.0))
    np.testing.assert_allclose(hard, 100, atol=0.001)
    neutral = _adjust_tone(ramp, ColorAdjustments())
    np.testing.assert_allclose(neutral, ramp, atol=0.0001)


def test_highlight_compression_respects_neutral_axis_and_warm_skin_detail() -> None:
    gray = np.linspace(60, 100, 1000, dtype=np.float32)
    lab = np.zeros((2, gray.size, 3), np.float32)
    lab[..., 0] = gray
    lab[1, :, 1:] = [24, 19]
    base = lab_to_rgb_float(lab)
    rolled = lab_to_rgb_float(lab, highlight_rolloff=1.0)
    np.testing.assert_allclose(rolled[0], base[0], atol=2e-6)
    np.testing.assert_array_equal(rolled[1, :80], base[1, :80])
    assert (base[1, :, 0] >= 0.99999).mean() > 0.3
    assert np.all(rolled[1, :800, 0] < 0.99999)
    assert np.min(np.diff(rolled[1, :800, 0])) > 0
    assert np.min(np.diff(rgb_to_lab_float(rolled)[1, :, 0])) > 0
    assert np.all(rolled[1, :, 0] > rolled[1, :, 1])
    assert np.all(rolled[1, :, 1] > rolled[1, :, 2])
    assert np.isfinite(rolled).all() and rolled.min() >= 0 and rolled.max() <= 1
    np.testing.assert_array_equal(
        lab_to_rgb(lab, highlight_rolloff=1.0), np.rint(rolled * 255).astype(np.uint8),
    )
