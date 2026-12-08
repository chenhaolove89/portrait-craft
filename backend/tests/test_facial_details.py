"""Synthetic coverage for conservative hairline, teeth, and iris detail edits."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LEFT_IRIS,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
    FACEMESH_RIGHT_IRIS,
)
from PIL import Image

from portrait_craft.cli.main import _apply_detail_options
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.edit_settings import BrushStroke, FacialDetailModule
from portrait_craft.core.models import FaceDetectionSummary, FaceEdit, FaceRetouchOverrides
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset, list_presets
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import FACE_OVAL, LandmarkSkinMaskBuilder
from portrait_craft.retouch.facial_details import (
    HAIRLINE,
    LEFT_IRIS_CENTER,
    MOUTH_INNER,
    RIGHT_IRIS_CENTER,
    enhance_catchlights,
    remove_flyaways,
    remove_outer_flyaways,
    whiten_teeth,
)


def _ellipse(
    landmarks: np.ndarray,
    indices: list[int] | tuple[int, ...],
    center: tuple[float, float],
    radii: tuple[float, float],
) -> None:
    angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
    landmarks[indices, 0] = center[0] + np.cos(angles) * radii[0]
    landmarks[indices, 1] = center[1] + np.sin(angles) * radii[1]


def _landmarks(*, closed_mouth: bool = False) -> np.ndarray:
    landmarks = np.tile(np.array([120.0, 120.0], dtype=np.float32), (478, 1))
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    landmarks[list(FACE_OVAL), 0] = 120 + np.cos(angles) * 72
    landmarks[list(FACE_OVAL), 1] = 120 + np.sin(angles) * 86
    for connections, center in (
        (FACEMESH_RIGHT_EYE, (88.0, 116.0)),
        (FACEMESH_LEFT_EYE, (152.0, 116.0)),
    ):
        indices = sorted({index for edge in connections for index in edge})
        _ellipse(landmarks, indices, center, (15.0, 6.0))
    for connections, center in (
        (FACEMESH_RIGHT_EYEBROW, (88.0, 96.0)),
        (FACEMESH_LEFT_EYEBROW, (152.0, 96.0)),
    ):
        indices = sorted({index for edge in connections for index in edge})
        _ellipse(landmarks, indices, center, (18.0, 4.0))
    # Use canonical MediaPipe 478-point iris indices directly so swapped module
    # constants cannot silently pass through a mirrored fixture.
    for connections, center, center_index in (
        (FACEMESH_RIGHT_IRIS, (88.0, 116.0), 468),
        (FACEMESH_LEFT_IRIS, (152.0, 116.0), 473),
    ):
        indices = sorted({index for edge in connections for index in edge} - {center_index})
        _ellipse(landmarks, indices, center, (4.0, 4.0))
        landmarks[center_index] = center
    lip_indices = sorted({index for edge in FACEMESH_LIPS for index in edge})
    _ellipse(landmarks, lip_indices, (120.0, 164.0), (22.0, 9.0))
    _ellipse(
        landmarks,
        MOUTH_INNER,
        (120.0, 164.0),
        (17.0, 0.35 if closed_mouth else 5.5),
    )
    landmarks[61] = (98, 164)
    landmarks[291] = (142, 164)
    return landmarks


def _portrait(*, flyaway: bool, teeth: bool) -> np.ndarray:
    landmarks = _landmarks()
    image = np.full((240, 240, 3), (42, 31, 26), dtype=np.uint8)
    oval = np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)
    cv2.fillPoly(image, [oval], (198, 148, 118))
    cv2.ellipse(image, (120, 164), (22, 9), 0, 0, 360, (150, 65, 75), -1)
    cv2.ellipse(image, (120, 164), (17, 5), 0, 0, 360, (42, 24, 29), -1)
    if teeth:
        cv2.rectangle(image, (108, 159), (132, 163), (190, 176, 135), -1)
    for center in ((88, 116), (152, 116)):
        cv2.circle(image, center, 5, (55, 48, 40), -1)
        cv2.circle(image, (center[0] - 1, center[1] - 1), 1, (250, 250, 250), -1)
    if flyaway:
        cv2.line(image, (119, 35), (124, 59), (45, 30, 25), 1, cv2.LINE_AA)
    return image


def test_flyaway_cleanup_removes_thin_ridge_without_touching_hair_silhouette() -> None:
    image = _portrait(flyaway=True, teeth=False)
    landmarks = _landmarks()
    oval = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(oval, [np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)], 255)

    result = remove_flyaways(image, landmarks, enabled=True, strength=0.8)

    assert result.candidates >= 1
    assert np.any(result.mask[34:48, 112:130] > 0)
    assert np.any(result.image[34:48, 112:130] != image[34:48, 112:130])
    np.testing.assert_array_equal(result.image[oval == 0], image[oval == 0])


def test_flyaway_cleanup_no_candidate_or_disable_is_pixel_identical() -> None:
    landmarks = _landmarks()
    without_flyaway = _portrait(flyaway=False, teeth=False)
    no_candidate = remove_flyaways(without_flyaway, landmarks, enabled=True, strength=0.8)
    np.testing.assert_array_equal(no_candidate.image, without_flyaway)
    assert no_candidate.candidates == 0

    with_flyaway = _portrait(flyaway=True, teeth=False)
    disabled = remove_flyaways(with_flyaway, landmarks, enabled=False, strength=1.0)
    np.testing.assert_array_equal(disabled.image, with_flyaway)
    assert not np.any(disabled.mask)


def test_flyaway_cleanup_follows_hairline_contour_and_leaves_forehead_chord_untouched() -> None:
    assert HAIRLINE == (162, 21, 54, 103, 67, 109, 10, 338, 297, 332)
    image = _portrait(flyaway=True, teeth=False)
    # Draw an elongated dark forehead mark along the old 162->10 chord.
    cv2.line(image, (74, 66), (102, 46), (45, 30, 25), 1, cv2.LINE_AA)
    landmarks = _landmarks()

    result = remove_flyaways(image, landmarks, enabled=True, strength=0.8)

    assert result.candidates >= 1
    assert np.any(result.mask[34:48, 112:130] > 0)
    chord_region = (slice(45, 68), slice(72, 104))
    assert not np.any(result.mask[chord_region])
    np.testing.assert_array_equal(result.image[chord_region], image[chord_region])


def test_flyaway_cleanup_does_not_smear_dark_bangs_onto_forehead_skin() -> None:
    image = _portrait(flyaway=False, teeth=False)
    landmarks = _landmarks()
    # Dark bang cluster at top hairline plus an attached thin wisp dipping onto bright skin.
    cv2.rectangle(image, (108, 34), (132, 40), (35, 25, 22), -1)
    cv2.line(image, (120, 38), (123, 56), (40, 28, 24), 1, cv2.LINE_AA)

    result = remove_flyaways(image, landmarks, enabled=True, strength=0.8)

    assert np.all(result.image >= image)


def test_teeth_whitening_lifts_and_deyellows_only_visible_teeth() -> None:
    image = _portrait(flyaway=False, teeth=True)
    landmarks = _landmarks()
    before = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    result = whiten_teeth(image, landmarks, enabled=True, strength=0.6)

    assert result.candidates == 1
    tooth = (slice(159, 164), slice(108, 133))
    after = cv2.cvtColor(result.image, cv2.COLOR_RGB2HSV)
    assert float(after[tooth][:, :, 2].mean()) > float(before[tooth][:, :, 2].mean())
    assert float(after[tooth][:, :, 1].mean()) < float(before[tooth][:, :, 1].mean())
    assert int(after[tooth][:, :, 2].max()) <= 238
    np.testing.assert_array_equal(result.image[164, 120], image[164, 120])
    np.testing.assert_array_equal(result.image[169, 120], image[169, 120])
    np.testing.assert_array_equal(result.image[145, 88], image[145, 88])


def test_teeth_whitening_preserves_existing_highlights_above_238() -> None:
    image = _portrait(flyaway=False, teeth=True)
    cv2.rectangle(image, (116, 159), (124, 163), (250, 250, 250), -1)
    landmarks = _landmarks()

    result = whiten_teeth(image, landmarks, enabled=True, strength=0.8)

    assert result.candidates == 1
    after = cv2.cvtColor(result.image, cv2.COLOR_RGB2HSV)
    np.testing.assert_array_equal(after[160:163, 117:123, 2], 250)
    assert int(after[160:163, 109:114, 2].max()) <= 238
    assert float(after[160:163, 109:114, 2].mean()) > 190.0


def test_closed_or_toothless_mouth_and_disabled_whitening_do_not_change_pixels() -> None:
    closed_image = _portrait(flyaway=False, teeth=False)
    closed = whiten_teeth(closed_image, _landmarks(closed_mouth=True), enabled=True, strength=1.0)
    np.testing.assert_array_equal(closed.image, closed_image)
    assert closed.candidates == 0

    toothless = whiten_teeth(closed_image, _landmarks(), enabled=True, strength=1.0)
    np.testing.assert_array_equal(toothless.image, closed_image)
    assert toothless.candidates == 0

    tooth_image = _portrait(flyaway=False, teeth=True)
    disabled = whiten_teeth(tooth_image, _landmarks(), enabled=False, strength=1.0)
    np.testing.assert_array_equal(disabled.image, tooth_image)


def test_pink_lip_color_and_tiny_neutral_highlight_are_not_teeth() -> None:
    pink_lip = _portrait(flyaway=False, teeth=False)
    cv2.rectangle(pink_lip, (108, 159), (132, 163), (179, 147, 175), -1)
    lip_result = whiten_teeth(pink_lip, _landmarks(), enabled=True, strength=1.0)
    np.testing.assert_array_equal(lip_result.image, pink_lip)
    assert lip_result.candidates == 0

    tiny_highlight = _portrait(flyaway=False, teeth=False)
    cv2.rectangle(tiny_highlight, (117, 160), (120, 162), (205, 200, 202), -1)
    tiny_result = whiten_teeth(tiny_highlight, _landmarks(), enabled=True, strength=1.0)
    np.testing.assert_array_equal(tiny_result.image, tiny_highlight)
    assert tiny_result.candidates == 0


def test_catchlight_enhancement_is_local_and_preserves_existing_highlight() -> None:
    image = _portrait(flyaway=False, teeth=False)
    landmarks = _landmarks()

    result = enhance_catchlights(image, landmarks, enabled=True, strength=0.65)

    assert result.candidates == 2
    assert np.any(result.mask[110:122, 82:94] > 0)
    assert np.any(result.image[110:122, 82:94] != image[110:122, 82:94])
    assert result.image[115, 87, 0] >= image[115, 87, 0]
    np.testing.assert_array_equal(result.image[result.mask == 0], image[result.mask == 0])
    np.testing.assert_array_equal(result.image[164, 120], image[164, 120])


def test_catchlight_can_be_disabled_completely() -> None:
    image = _portrait(flyaway=False, teeth=False)
    result = enhance_catchlights(image, _landmarks(), enabled=False, strength=1.0)
    np.testing.assert_array_equal(result.image, image)
    assert result.candidates == 0


def test_catchlight_uses_matching_iris_centers_and_does_not_brighten_sclera() -> None:
    assert LEFT_IRIS_CENTER == 473
    assert RIGHT_IRIS_CENTER == 468
    landmarks = _landmarks()
    image = _portrait(flyaway=False, teeth=False)
    for eye_connections in (FACEMESH_RIGHT_EYE, FACEMESH_LEFT_EYE):
        eye_indices = sorted({index for edge in eye_connections for index in edge})
        hull = cv2.convexHull(np.rint(landmarks[eye_indices]).astype(np.int32))
        cv2.fillConvexPoly(image, hull, (215, 215, 215))
    for center in ((88, 116), (152, 116)):
        cv2.circle(image, center, 5, (55, 48, 40), -1)
        cv2.circle(image, (center[0] - 1, center[1] - 1), 1, (250, 250, 250), -1)

    result = enhance_catchlights(image, landmarks, enabled=True, strength=0.8)

    assert result.candidates == 2
    assert np.any(result.mask[112:121, 84:93] > 0)
    assert np.any(result.mask[112:121, 148:157] > 0)
    # Medial sclera inside each eye hull and the inter-eye region must stay untouched.
    right_medial_sclera = (slice(114, 119), slice(95, 103))
    left_medial_sclera = (slice(114, 119), slice(137, 145))
    inter_eye = (slice(110, 123), slice(95, 145))
    assert not np.any(result.mask[right_medial_sclera])
    assert not np.any(result.mask[left_medial_sclera])
    np.testing.assert_array_equal(result.image[right_medial_sclera], image[right_medial_sclera])
    np.testing.assert_array_equal(result.image[left_medial_sclera], image[left_medial_sclera])
    np.testing.assert_array_equal(result.image[inter_eye], image[inter_eye])


@pytest.mark.parametrize("preset_name", [preset.name for preset in list_presets()])
def test_presets_keep_detail_pack_conservative(preset_name: str) -> None:
    preset = get_preset(preset_name)
    details = preset.adjustments.facial_details
    assert details.flyaway_removal.strength <= 0.18
    assert details.teeth_whitening.enabled is False
    assert details.teeth_whitening.strength <= 0.16
    if preset.name == "commercial_portrait":
        assert details.catchlight.enabled is True
        assert 0.20 <= details.catchlight.strength <= 0.55
    else:
        assert details.catchlight.enabled is False
        assert details.catchlight.strength <= 0.12


def test_cli_detail_options_are_independent_and_preserve_unspecified_values() -> None:
    original = get_preset("child_safe").adjustments
    updated = _apply_detail_options(
        original,
        flyaway_removal=False,
        flyaway_strength=None,
        teeth_whitening=True,
        teeth_strength=0.24,
        catchlight=None,
        catchlight_strength=None,
    )

    assert updated.facial_details.flyaway_removal.enabled is False
    assert updated.facial_details.teeth_whitening.enabled is True
    assert updated.facial_details.teeth_whitening.strength == 0.24
    assert updated.facial_details.catchlight == original.facial_details.catchlight
    assert original.facial_details.flyaway_removal.enabled is True


def test_detail_whitening_replaces_global_strength_and_respects_person_override() -> None:
    source = WorkingImage.from_image(Image.fromarray(_portrait(flyaway=False, teeth=True)))
    source.rgb[0, 0] += 1 / 65535
    width, height = source.size
    normalized = _landmarks() / np.array([width - 1, height - 1], dtype=np.float32)
    faces = FaceDetectionSummary(faces_detected=1, landmark_points=[normalized.tolist()])
    provider = LocalComputeProvider()
    preset = get_preset("natural_family").model_copy(deep=True)
    preset.adjustments.facial_details.teeth_whitening = FacialDetailModule(enabled=True, strength=0.24)

    reference, layers = provider.retouch_precision(source, preset, faces)
    assert next(layer for layer in layers if layer.name == "Natural Teeth Whitening").visible
    np.testing.assert_array_equal(reference.rgb[0, 0], source.rgb[0, 0])

    preset.strengths.teeth_whitening = 0.8
    combined, _ = provider.retouch_precision(source, preset, faces)
    np.testing.assert_array_equal(combined.rgb, reference.rgb)

    preset.face_edits = [FaceEdit(face_index=0, overrides=FaceRetouchOverrides(teeth_whitening=0))]
    opted_out, layers = provider.retouch_precision(source, preset, faces)
    assert not next(layer for layer in layers if layer.name == "Natural Teeth Whitening").visible
    preset.adjustments.facial_details.teeth_whitening.enabled = False
    disabled, _ = provider.retouch_precision(source, preset, faces)
    np.testing.assert_array_equal(opted_out.rgb, disabled.rgb)


def test_manual_erase_suppresses_flyaway_repair() -> None:
    image = _portrait(flyaway=True, teeth=False)
    landmarks = _landmarks()
    detected = remove_flyaways(image, landmarks, enabled=True, strength=0.5)
    assert detected.candidates > 0
    erased = remove_flyaways(
        image, landmarks, enabled=True, strength=0.5, edit_mask=np.zeros_like,
    )
    assert not np.any(erased.mask)
    np.testing.assert_array_equal(erased.image, image)


def test_skin_correction_reaches_the_mask_used_by_the_engine() -> None:
    image = _portrait(flyaway=False, teeth=False)
    face = LandmarkSkinMaskBuilder().build(image.shape, _landmarks())
    engine = LocalRetouchEngine()
    preset = get_preset("natural_family").model_copy(deep=True)
    before = np.zeros(image.shape[:2], dtype=np.uint8)
    engine.retouch(
        Image.fromarray(image), preset, FaceDetectionSummary(faces_detected=1),
        faces=[face], mask_preview=("skin", before),
    )
    assert before[127, 120] > 0
    preset.adjustments.mask_corrections.skin = [BrushStroke(
        mode="erase", points=[(120 / 239, 127 / 239)], size=0.12, feather=0, flow=1,
    )]
    corrected = np.zeros_like(before)
    engine.retouch(
        Image.fromarray(image), preset, FaceDetectionSummary(faces_detected=1),
        faces=[face], mask_preview=("skin", corrected),
    )
    assert corrected[127, 120] == 0
    np.testing.assert_array_equal(corrected[:90], before[:90])


def test_outer_flyaway_cleanup_clears_stray_strands_without_halos_or_architecture_damage() -> None:
    landmarks = _landmarks()
    landmarks[:, 0] += 60.0
    landmarks[:, 1] += 70.0
    face = LandmarkSkinMaskBuilder().build((360, 360, 3), landmarks)

    # Bright neutral sky/wall background; dense dark hair crown inside subject matte.
    image = np.full((360, 360, 3), (228, 230, 234), dtype=np.uint8)
    subject_matte = np.zeros((360, 360), dtype=np.float32)
    cv2.ellipse(subject_matte, (180, 175), (78, 95), 0, 0, 360, 1.0, -1)
    cv2.ellipse(image, (180, 145), (76, 62), 0, 0, 360, (36, 28, 24), -1)
    oval = np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)
    cv2.fillPoly(image, [oval], (200, 152, 126))

    # 1) Isolated thin dark stray hairs drifting into the bright outer silhouette band.
    cv2.line(image, (175, 76), (171, 56), (40, 32, 28), 1, cv2.LINE_AA)
    cv2.line(image, (258, 150), (275, 146), (42, 34, 30), 1, cv2.LINE_AA)

    # 2) Bright colorful hair clip accessory near hair crown (must stay untouched).
    cv2.rectangle(image, (226, 98), (242, 108), (236, 90, 130), -1)

    # 3) Rigid straight architectural line spanning across the top ROI border (must stay untouched).
    cv2.line(image, (0, 22), (359, 22), (65, 70, 80), 1)

    result = remove_outer_flyaways(
        image,
        [face],
        subject_matte,
        enabled=True,
        strength=0.85,
        child_safe=False,
    )

    assert result.candidates >= 2
    # Stray strands cleaned cleanly toward background brightness with zero dark-hair halo.
    assert float(result.image[58:70, 170:176].mean()) > float(image[58:70, 170:176].mean()) + 6.0
    assert np.all(result.image[58:70, 170:176] >= image[58:70, 170:176])
    assert float(result.image[145:151, 261:273].mean()) > float(image[145:151, 261:273].mean()) + 6.0
    # Dense hair core, hair clip, and rigid architectural line remain pixel-identical.
    np.testing.assert_array_equal(result.image[120:145, 160:200], image[120:145, 160:200])
    np.testing.assert_array_equal(result.image[98:108, 226:242], image[98:108, 226:242])
    np.testing.assert_array_equal(result.image[21:24, :120], image[21:24, :120])

    # Child-safe mode stays strictly more conservative than adult mode.
    child_res = remove_outer_flyaways(
        image,
        [face],
        subject_matte,
        enabled=True,
        strength=0.85,
        child_safe=True,
    )
    assert float(np.mean(np.abs(child_res.image.astype(float) - image.astype(float)))) < float(
        np.mean(np.abs(result.image.astype(float) - image.astype(float)))
    )
