"""Synthetic coverage for conservative hairline, teeth, and iris detail edits."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_IRIS,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_IRIS,
)

from portrait_craft.cli.main import _apply_detail_options
from portrait_craft.core.presets import get_preset, list_presets
from portrait_craft.retouch.face import FACE_OVAL
from portrait_craft.retouch.facial_details import (
    LEFT_IRIS_CENTER,
    MOUTH_INNER,
    RIGHT_IRIS_CENTER,
    enhance_catchlights,
    remove_flyaways,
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
        (FACEMESH_LEFT_EYE, (88.0, 116.0)),
        (FACEMESH_RIGHT_EYE, (152.0, 116.0)),
    ):
        indices = sorted({index for edge in connections for index in edge})
        _ellipse(landmarks, indices, center, (15.0, 6.0))
    for connections, center, center_index in (
        (FACEMESH_LEFT_IRIS, (88.0, 116.0), LEFT_IRIS_CENTER),
        (FACEMESH_RIGHT_IRIS, (152.0, 116.0), RIGHT_IRIS_CENTER),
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


@pytest.mark.parametrize("preset_name", [preset.name for preset in list_presets()])
def test_presets_keep_detail_pack_conservative(preset_name: str) -> None:
    details = get_preset(preset_name).adjustments.facial_details
    assert details.flyaway_removal.strength <= 0.18
    assert details.teeth_whitening.enabled is False
    assert details.teeth_whitening.strength <= 0.16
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
