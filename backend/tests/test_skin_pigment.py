"""Identity marks and light pigment have independent, local controls."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from portrait_craft.retouch.skin import remove_blemishes
from portrait_craft.retouch.skin_spots import repair_skin_spots


def _dark_scene(scale: float = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, x = np.mgrid[:140, :240]
    lab = np.empty((140, 240, 3), dtype=np.uint8)
    lab[:] = (178, 144, 142)
    lab[:, :, 0] = np.rint(162 + x / 10 + 1.5 * np.sin(y * 1.6) * np.sin(x * 1.2))
    cv2.circle(lab, (65, 70), 5, (116, 146, 142), -1)
    cv2.circle(lab, (135, 70), 5, (124, 146, 142), -1)
    cv2.circle(lab, (195, 70), 5, (127, 146, 142), -1)
    cv2.line(lab, (23, 30), (110, 40), (65, 143, 141), 2)
    cv2.circle(lab, (90, 118), 5, (142, 157, 144), -1)
    skin = np.full(lab.shape[:2], 255, np.uint8)
    skin[55:87, 126:145] = 0
    makeup = np.zeros_like(skin, np.float32)
    makeup[55:87, 180:210] = 1.0
    return tuple(
        cv2.resize(array, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for array in (cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), skin, makeup)
    )


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_mole_only_edit_is_local_proportional_and_repeatable(scale: float) -> None:
    image, skin, makeup = _dark_scene(scale)
    original = image.copy()
    zero = np.zeros_like(makeup)
    answers = []
    x, y = round(65 * scale), round(70 * scale)
    for amount in (0.0, 0.01, 0.25, 0.50, 0.75, 1.0, 1.0):
        output, guard, count = repair_skin_spots(
            image, skin, makeup, zero, face_height=round(scale * 600),
            strength=0, preserve_marks=amount == 0, mole_strength=amount,
        )
        assert guard is not None and guard[y, x]
        assert count == int(amount > 0)
        np.testing.assert_array_equal(output[guard == 0], image[guard == 0])
        np.testing.assert_array_equal(output[:, round(scale * 100):], image[:, round(scale * 100):])
        np.testing.assert_array_equal(output[:round(scale * 45)], image[:round(scale * 45)])
        np.testing.assert_array_equal(output[round(scale * 95):], image[round(scale * 95):])
        answers.append(output)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(answers[0], original)
    np.testing.assert_array_equal(answers[-1], answers[-2])
    assert answers[-1][y, x, 1] > int(image[y, x, 1]) + 32
    for amount, output in zip((0.01, 0.25, 0.50, 0.75), answers[1:5], strict=True):
        expected = original * (1.0 - amount) + answers[-1] * amount
        np.testing.assert_allclose(output, expected, atol=1.0)


@pytest.mark.parametrize("height", [270, 300, 360, 600, 1200])
def test_retained_and_removed_marks_agree_after_area_downsampling(height: int) -> None:
    # A medium-depth mark alongside a light freckle, a red spot and a dark pore.
    y, x = np.mgrid[:320, :640]
    lab = np.full((320, 640, 3), (176, 144, 142), np.uint8)
    for index, depth in enumerate((36, 22, 36, 64)):
        sigma = 0.58 if index == 3 else 2.75
        d2 = (x / 2 - (40 + 70 * index)) ** 2 + (y / 2 - 80) ** 2
        weight = np.exp(-d2 / (2 * sigma**2))
        lab[..., 0] = np.rint(lab[..., 0] - depth * weight)
        if index == 2:
            lab[..., 1] = np.rint(lab[..., 1] + 11 * weight)
    scale = height / 1200
    image = cv2.resize(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = np.full(image.shape[:2], 255, np.uint8)
    zero = np.zeros_like(mask, np.float32)
    for amount in (0.0, 0.5, 1.0):
        corrected, guard, count = repair_skin_spots(
            image, mask, zero, zero, face_height=height, strength=0,
            preserve_marks=amount == 0, mole_strength=amount,
        )
        assert guard is not None and guard[round(160 * scale), round(80 * scale)]
        assert count == int(amount > 0)
        assert not np.any(guard[:, round(128 * scale):])
        np.testing.assert_array_equal(corrected[guard == 0], image[guard == 0])
        if amount == 0:
            np.testing.assert_array_equal(corrected, image)
        else:
            assert np.max(cv2.absdiff(corrected, image)) > 20 * amount


@pytest.mark.parametrize("child", [True, False])
def test_small_dark_mole_fallback_tracks_strength_without_touching_lines(child: bool) -> None:
    image = np.full((280, 250, 3), (214, 174, 152), np.uint8)
    mask = np.full(image.shape[:2], 255, np.uint8)
    cv2.circle(image, (75, 80), 2, (30, 25, 22), -1)
    cv2.line(image, (50, 140), (60, 140), (30, 25, 22), 1)
    levels = []
    for strength in (0.0, 0.01, 0.5, 1.0):
        result = remove_blemishes(image, mask, strength=0, mole_removal=strength, child_safe=child)
        np.testing.assert_array_equal(result.image[110:], image[110:])
        levels.append(int(result.image[80, 75, 1]))
    if child:
        assert levels == [25] * 4
    else:
        assert levels[3] > 138
        assert abs(levels[0] - levels[1]) <= 2
        assert abs(levels[2] * 2 - levels[0] - levels[3]) <= 1


def test_engine_mole_slider_respects_face_edits_protection_and_child_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    from portrait_craft.core.edit_settings import BrushStroke, EditSettings
    from portrait_craft.core.models import FaceEdit, FaceRetouchOverrides, RetouchStrengths
    from portrait_craft.core.presets import resolve_preset
    from portrait_craft.retouch import engine as retouch
    from portrait_craft.retouch.demographics import FaceDemographics
    from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace

    photo = np.full((310, 650, 3), (211, 165, 145), np.uint8)
    faces = []
    for cx in (166, 484):
        mask = np.zeros(photo.shape[:2], np.uint8)
        cv2.ellipse(mask, (cx, 155), (108, 128), 0, 0, 360, 255, -1)
        cv2.circle(photo, (cx - 51, 157), 2, (156, 115, 99), -1)
        points = np.full((478, 2), (cx, 155), np.float32)
        theta = np.linspace(0, 2 * np.pi, len(FACE_OVAL), endpoint=False)
        points[list(FACE_OVAL)] += np.column_stack((108 * np.cos(theta), 128 * np.sin(theta)))
        faces.append(AnalyzedFace(points, mask, (cx - 108, 27, cx + 108, 283)))
    preset = resolve_preset("natural_portrait")
    preset.adjustments = EditSettings()
    values = {k: 0.0 for k, field in RetouchStrengths.model_fields.items() if field.annotation is float}
    values.update(preserve_texture=0.95, auto_subject_adaptation=False)
    preset.strengths = RetouchStrengths.model_validate(values)
    engine = retouch.LocalRetouchEngine()
    summary = engine.summarize(faces, photo.shape, provider="test", bodies=[])
    cache, crops = {}, {}

    def render():
        return np.asarray(engine.retouch(
            Image.fromarray(photo), preset, summary, faces=faces, bodies=[],
            perception_cache=cache, face_crop_cache=crops,
        ).image)

    base = render()
    edit = FaceRetouchOverrides(mole_removal=1.0)
    preset.face_edits = [FaceEdit(face_index=0, overrides=edit)]
    reference = []
    limiter = retouch.limit_skin_shadow_artifacts

    def capture_reference(source, edited, width):
        reference.append(source.copy())
        return limiter(source, edited, width)

    monkeypatch.setattr(retouch, "limit_skin_shadow_artifacts", capture_reference)
    requested = render()
    x0, y0, _, _ = retouch.face_crop_bounds(faces[0], photo.shape)
    np.testing.assert_array_equal(reference[0][157 - y0, 115 - x0], requested[157, 115])
    assert requested[157, 115, 1] > int(base[157, 115, 1]) + 25
    np.testing.assert_array_equal(requested[:, 325:], base[:, 325:])
    np.testing.assert_array_equal(render(), requested)
    preset.adjustments.mask_corrections.protect = [
        BrushStroke(size=0.10, feather=0, flow=1, points=[(115 / 650, 157 / 310)]),
    ]
    np.testing.assert_array_equal(render(), base)
    preset.adjustments.mask_corrections.protect = []
    preset.child_safe = True
    np.testing.assert_array_equal(render(), base)
    preset.child_safe = False
    preset.face_edits[0].overrides.subject_role_override = "child"
    np.testing.assert_array_equal(render(), base)
    preset.face_edits[0].overrides.subject_role_override = "auto"
    monkeypatch.setattr(
        retouch, "estimate_face_demographics",
        lambda *_args, **_kwargs: FaceDemographics(age_group="child"),
    )
    preset.strengths.auto_subject_adaptation = True
    np.testing.assert_array_equal(render(), base)
    preset.strengths.auto_subject_adaptation = False
    np.testing.assert_array_equal(render(), requested)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_freckle_pass_rejects_hairs_red_marks_pores_and_protected_pixels(
    scale: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch.skin import get_builtin_micro_suite

    micro = get_builtin_micro_suite()
    monkeypatch.setattr(micro, "predict_skin_unet", lambda *_: None)
    monkeypatch.setattr(micro, "predict_skin_lesion_seg", lambda *_: None)
    yy, xx = np.mgrid[:600, :380]
    lab = np.full((600, 380, 3), (182, 140, 144), np.uint8)
    lab[:, :, 0] = np.rint(175 + xx / 65 + 6 * np.sin(yy * 2) * np.sin(xx * 1.7))
    # Neutral spot under foundation and a warm brown one. The same colour
    # occurs in a line, on a protected area, and underneath makeup.
    cv2.circle(lab, (70, 210), 3, (157, 140, 144), -1)
    brown = (155, 142, 151)
    cv2.circle(lab, (125, 210), 3, brown, -1)
    cv2.line(lab, (55, 300), (95, 302), brown, 2)
    cv2.circle(lab, (70, 390), 3, (146, 152, 142), -1)
    cv2.circle(lab, (220, 220), 3, brown, -1)
    cv2.circle(lab, (270, 255), 3, brown, -1)
    skin = np.full(lab.shape[:2], 255, np.uint8)
    pigment_skin = skin.copy()
    pigment_skin[180:250, 200:240] = 0
    makeup = np.zeros_like(skin, np.float32)
    makeup[230:310, 250:310] = 0.65
    image, mask, allowed, cosmetics = (
        cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for a in (cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), skin, pigment_skin, makeup)
    )
    result = remove_blemishes(
        image, mask, strength=0, child_safe=False, freckle_reduction=1,
        pigment_skin_mask=allowed, makeup_protect_map=cosmetics,
    )
    assert result.candidate_count == 2
    for x in (70, 125):
        point = (round(210 * scale), round(x * scale))
        assert result.candidate_mask[point] and result.image[point][1] > int(image[point][1]) + 4
    np.testing.assert_array_equal(result.image[round(260 * scale):], image[round(260 * scale):])
    np.testing.assert_array_equal(result.image[:, round(150 * scale):], image[:, round(150 * scale):])


def test_freckle_prediction_cannot_override_mole_sticker_or_eye_protection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch.foundation_vision import SkinLesionSegMaps
    from portrait_craft.retouch.skin import get_builtin_micro_suite

    micro = get_builtin_micro_suite()
    monkeypatch.setattr(micro, "predict_skin_unet", lambda *_: None)
    image = np.full((450, 310, 3), (214, 174, 152), np.uint8)
    skin = np.full(image.shape[:2], 255, np.uint8)
    pigment_skin = skin.copy()
    pigment_skin[:, 230:] = 0
    seg = SkinLesionSegMaps(*(np.zeros_like(skin, np.float32) for _ in range(5)))
    for x in (75, 140, 195, 255):
        cv2.circle(image, (x, 235), 3, (186, 142, 108), -1)
        cv2.circle(seg.freckle_pigment, (x, 235), 4, 0.9, -1)
    # The freckle detector accepts the surrounding spot. Its soft edge
    # must not paint back into either excluded pixel.
    seg.decal_sequin[235, 77] = 0.9
    seg.mole_nevus[235, 73] = 0.46
    seg.mole_nevus[:, 110:160] = 0.7
    seg.decal_sequin[:, 165:215] = 0.85
    monkeypatch.setattr(micro, "predict_skin_lesion_seg", lambda *_: seg)
    result = remove_blemishes(
        image, skin, strength=0, child_safe=False, freckle_reduction=1.0, pigment_skin_mask=pigment_skin,
    )
    assert result.candidate_count == 1
    assert result.candidate_mask[235, 75] == 255
    np.testing.assert_array_equal(result.image[235, [73, 77]], image[235, [73, 77]])
    assert result.image[235, 75, 1] > int(image[235, 75, 1]) + 4
    np.testing.assert_array_equal(result.image[:, 95:], image[:, 95:])


@pytest.mark.parametrize("skin_l", [85, 180])
def test_pigment_context_is_relative_to_skin_tone(skin_l: int) -> None:
    lab = np.full((300, 320, 3), (skin_l, 141, 142), np.uint8)
    lab[90:190, 205:295] = (round(skin_l * 0.43), 136, 135)
    for x in (105, 250):
        cv2.circle(lab, (x, 130), 2, (12, 130, 130), -1)
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    result = remove_blemishes(
        image, np.full(image.shape[:2], 255, np.uint8), strength=0, mole_removal=1, child_safe=False,
    )
    assert result.candidate_count == 1
    assert result.candidate_mask[130, 105]
    assert int(result.image[130, 105, 1]) > int(image[130, 105, 1]) + 25
    np.testing.assert_array_equal(result.image[:, 200:], image[:, 200:])


def test_mark_under_side_light_keeps_the_light_gradient() -> None:
    x = np.arange(145, dtype=np.float32) - 72
    base = np.full((130, 145, 3), (185, 146, 128), np.float32)
    expected = np.clip(base + np.clip(x * 2.25, -45, 45)[None, :, None], 0, 255).astype(np.uint8)
    image = expected.copy()
    cv2.circle(image, (72, 60), 7, (107, 75, 70), -1)
    mask = np.full(image.shape[:2], 255, np.uint8)
    zero = np.zeros_like(mask, np.float32)
    fixed, marks, n = repair_skin_spots(
        image, mask, zero, zero, face_height=600, strength=0, preserve_marks=False, mole_strength=1,
    )
    assert n == 1 and marks is not None
    np.testing.assert_array_equal(fixed[marks == 0], image[marks == 0])
    residual = fixed.astype(np.int16) - expected
    assert np.mean(np.abs(residual[marks != 0])) < 4
    assert int(fixed[60, 77, 1]) > int(fixed[60, 67, 1]) + 12


def test_bright_rim_correction_stays_local_and_respects_glitter_and_protection() -> None:
    from portrait_craft.retouch.skin_spots import _match_mark_lighting

    mask = np.zeros((97, 97), np.uint8)
    cv2.circle(mask, (48, 48), 9, 255, -1)
    patch = np.full((*mask.shape, 3), (186, 148, 126), np.uint8)
    cv2.circle(patch, (57, 48), 5, (204, 166, 144), -1)
    cv2.circle(patch, (34, 48), 1, (204, 166, 144), -1)
    patch[50, 58] = (255, 253, 236)
    filled = patch.copy()
    patch[mask != 0] = (106, 75, 66)
    donor = mask == 0
    donor[46:48, 58:61] = False
    adjusted, selected = _match_mark_lighting(patch, filled, mask, donor, 4)
    assert selected[48, 58]
    assert int(adjusted[48, 58, 0]) < int(filled[48, 58, 0]) - 5
    np.testing.assert_array_equal(adjusted[50, 58], filled[50, 58])
    np.testing.assert_array_equal(adjusted[46:48, 58:61], filled[46:48, 58:61])
    np.testing.assert_array_equal(adjusted[:, :36], filled[:, :36])
    np.testing.assert_array_equal(adjusted[~selected], filled[~selected])
