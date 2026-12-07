"""Tests for multi-band wrinkle sculpting, accessory guards, and preview/export scale parity."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from PIL import Image

from portrait_craft.core.edit_intents import propose_recipe_changes
from portrait_craft.core.models import ExportRecipe, FaceDetectionSummary
from portrait_craft.core.presets import get_preset, resolve_preset
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import FACE_OVAL, LandmarkSkinMaskBuilder
from portrait_craft.retouch.portrait_specials import (
    LEFT_LOWER_LID,
    LEFT_NASOLABIAL,
    RIGHT_LOWER_LID,
    RIGHT_NASOLABIAL,
    reduce_eye_bags,
    soften_nasolabial_folds,
)
from portrait_craft.retouch.skin_sculpt import build_accessory_guards, sculpt_skin_bands


def _ellipse_points(
    landmarks: np.ndarray,
    indices: list[int] | tuple[int, ...],
    center: tuple[float, float],
    radii: tuple[float, float],
) -> None:
    angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
    landmarks[indices, 0] = center[0] + np.cos(angles) * radii[0]
    landmarks[indices, 1] = center[1] + np.sin(angles) * radii[1]


def _portrait_landmarks(size: int = 400) -> np.ndarray:
    s = size / 400.0
    landmarks = np.tile(np.array([200.0 * s, 200.0 * s], dtype=np.float32), (478, 1))
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    landmarks[list(FACE_OVAL), 0] = (200.0 + np.cos(angles) * 124.0) * s
    landmarks[list(FACE_OVAL), 1] = (200.0 + np.sin(angles) * 148.0) * s
    for connections, center in (
        (FACEMESH_RIGHT_EYE, (146.0 * s, 174.0 * s)),
        (FACEMESH_LEFT_EYE, (254.0 * s, 174.0 * s)),
    ):
        indices = sorted({i for edge in connections for i in edge})
        _ellipse_points(landmarks, indices, center, (25.0 * s, 10.0 * s))
    for connections, center in (
        (FACEMESH_RIGHT_EYEBROW, (146.0 * s, 144.0 * s)),
        (FACEMESH_LEFT_EYEBROW, (254.0 * s, 144.0 * s)),
    ):
        indices = sorted({i for edge in connections for i in edge})
        _ellipse_points(landmarks, indices, center, (30.0 * s, 6.0 * s))
    lip_indices = sorted({i for edge in FACEMESH_LIPS for i in edge})
    _ellipse_points(landmarks, lip_indices, (200.0 * s, 268.0 * s), (38.0 * s, 12.0 * s))

    for lid_indices, cx in ((RIGHT_LOWER_LID, 146.0), (LEFT_LOWER_LID, 254.0)):
        xs = np.linspace((cx - 24.0) * s, (cx + 24.0) * s, len(lid_indices))
        ys = (184.0 + 3.0 * np.sin(np.linspace(0, np.pi, len(lid_indices)))) * s
        landmarks[list(lid_indices), 0] = xs
        landmarks[list(lid_indices), 1] = ys

    landmarks[list(RIGHT_NASOLABIAL)] = (
        np.array([[178, 224], [169, 236], [160, 250], [154, 265], [152, 282]], dtype=np.float32) * s
    )
    landmarks[list(LEFT_NASOLABIAL)] = (
        np.array([[222, 224], [231, 236], [240, 250], [246, 265], [248, 282]], dtype=np.float32) * s
    )
    return landmarks


def _textured_face_image(size: int = 400, *, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    landmarks = _portrait_landmarks(size)
    base = np.full((size, size, 3), (206.0, 160.0, 134.0), dtype=np.float32)
    # Natural isotropic micro-pore texture.
    base += rng.normal(0.0, 3.8, base.shape).astype(np.float32)
    return np.rint(np.clip(base, 0, 255)).astype(np.uint8), landmarks


def test_asymmetric_wrinkle_sculpting_clears_creases_and_preserves_pores_and_moles() -> None:
    image, landmarks = _textured_face_image(400)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)

    # Paint under-eye fine horizontal creases (below left eye), outer smile bracket, and a dark compact mole.
    cv2.line(image, (226, 200), (282, 200), (148, 110, 92), 2)
    cv2.line(image, (228, 207), (284, 207), (150, 112, 94), 2)
    cv2.ellipse(image, (254, 272), (16, 26), 12, -55, 55, (142, 102, 86), 4)
    cv2.circle(image, (118, 224), 3, (22, 16, 14), -1)

    guards = build_accessory_guards(image, landmarks, face.skin_mask)
    step1 = reduce_eye_bags(
        image, landmarks, guards.working_skin_mask,
        strength=0.90, fine_wrinkle_strength=0.92, anatomy_protect_map=guards.anatomy_protect_mask,
    )
    edited = soften_nasolabial_folds(
        step1, landmarks, guards.working_skin_mask,
        strength=0.90, smile_line_strength=0.90, anatomy_protect_map=guards.anatomy_protect_mask,
    )

    # Under-eye crease and outer laugh-bracket shadow are strongly lifted toward cheek brightness.
    assert float(edited[200, 254].mean()) > float(image[200, 254].mean()) + 18.0
    assert float(edited[272, 269].mean()) > float(image[272, 269].mean()) + 18.0
    # Compact dark mole stays intact.
    np.testing.assert_allclose(edited[224, 118], image[224, 118], atol=4)

    # Clean forehead micro-pore texture remains intact rather than collapsing to plastic.
    forehead_orig = image[88:118, 160:240].astype(np.float32)
    forehead_edit = edited[88:118, 160:240].astype(np.float32)
    high_orig = forehead_orig - cv2.GaussianBlur(forehead_orig, (0, 0), 1.0)
    high_edit = forehead_edit - cv2.GaussianBlur(forehead_edit, (0, 0), 1.0)
    assert float(np.std(high_edit)) >= float(np.std(high_orig)) * 0.85


def test_sticker_and_eyeglass_guards_protect_accessories_while_clearing_adjacent_creases() -> None:
    image, landmarks = _textured_face_image(480)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)

    # Draw a bright hard-edged white star-like sticker under the left eye (centered at 305, 258)
    # and a fine horizontal smile crease just 6px ABOVE it (y=244..245).
    star_pts = np.array(
        [[305, 250], [308, 256], [314, 257], [309, 261], [311, 268], [305, 264], [299, 268], [301, 261], [296, 257], [302, 256]],
        dtype=np.int32,
    )
    cv2.fillPoly(image, [star_pts], (252, 252, 252))
    cv2.line(image, (274, 241), (336, 241), (138, 102, 86), 2)

    # Draw dark eyeglass frame around the right eye (175, 209) with a glossy medium-dark bridge arc
    # and inner tear-trough shadow inside the lens.
    cv2.ellipse(image, (175, 209), (44, 34), 0, 0, 360, (14, 12, 12), 5)
    cv2.ellipse(image, (175, 209), (44, 34), 0, -25, 25, (92, 90, 90), 5)
    cv2.ellipse(image, (175, 230), (20, 4), 0, 0, 360, (142, 108, 96), -1)

    guards = build_accessory_guards(image, landmarks, face.skin_mask)
    assert int(np.count_nonzero(guards.sticker_mask[250:268, 296:315] > 180)) > 40
    assert int(np.count_nonzero(guards.eyeglass_frame_mask > 180)) > 150
    # Specular glossy bridge arc connected to the dark frame stays excluded from edits.
    assert guards.working_skin_mask[209, 219] < 80
    # Inner lens under-eye skin MUST remain inside working_skin_mask (not excluded with the frame).
    assert guards.working_skin_mask[230, 175] > 200
    # Wrinkle line just above the sticker MUST remain editable inside working_skin_mask.
    assert guards.working_skin_mask[241, 305] > 200

    edited = reduce_eye_bags(
        image, landmarks, guards.working_skin_mask,
        strength=0.90, fine_wrinkle_strength=0.92,
        eyeglass_shadow_mask=guards.eyeglass_shadow_mask,
        anatomy_protect_map=guards.anatomy_protect_mask,
    )
    # Sticker center remains crisp white untouched; dark & glossy frame stays intact; adjacent wrinkle & inner lens lift.
    np.testing.assert_allclose(edited[259, 305], image[259, 305], atol=2)
    assert float(edited[175, 175].mean()) < 22.0
    np.testing.assert_allclose(edited[209, 219], image[209, 219], atol=4)
    assert float(edited[241, 305].mean()) > float(image[241, 305].mean()) + 15.0
    assert float(edited[230, 175].mean()) > float(image[230, 175].mean()) + 12.0

    # No-glasses face never triggers false eyeglass frame exclusions.
    clean_img, clean_lm = _textured_face_image(480)
    clean_face = LandmarkSkinMaskBuilder().build(clean_img.shape, clean_lm)
    clean_guards = build_accessory_guards(clean_img, clean_lm, clean_face.skin_mask)
    assert int(np.count_nonzero(clean_guards.eyeglass_frame_mask > 20)) == 0


def test_preview_and_full_resolution_maintain_consistent_wrinkle_suppression() -> None:
    full_img, full_lm = _textured_face_image(640, seed=77)
    cv2.line(full_img, (360, 322), (452, 322), (144, 106, 90), 4)
    cv2.ellipse(full_img, (406, 434), (24, 38), 12, -55, 55, (144, 106, 90), 6)
    full_face = LandmarkSkinMaskBuilder().build(full_img.shape, full_lm)

    small_img = cv2.resize(full_img, (160, 160), interpolation=cv2.INTER_AREA)
    small_lm = full_lm * 0.25
    small_face = LandmarkSkinMaskBuilder().build(small_img.shape, small_lm)

    full_edited = sculpt_skin_bands(
        full_img, full_face.skin_mask, face_width=396.0,
        smooth_mid_strength=0.60, wrinkle_strength=0.90, preserve_texture=0.95,
    )
    small_edited = sculpt_skin_bands(
        small_img, small_face.skin_mask, face_width=99.0,
        smooth_mid_strength=0.60, wrinkle_strength=0.90, preserve_texture=0.95,
    )

    downsampled_full = cv2.resize(full_edited, (160, 160), interpolation=cv2.INTER_AREA)
    # Check both resolutions achieve comparable lifting at the crease and close overall cheek tonal alignment.
    small_orig_l = float(small_img[80, 101].mean())
    small_lift = float(small_edited[80, 101].mean()) - small_orig_l
    full_lift = float(downsampled_full[80, 101].mean()) - small_orig_l
    assert small_lift > 10.0 and full_lift > 10.0
    assert abs(small_lift - full_lift) < 12.0
    cheek_mae = float(np.mean(np.abs(
        downsampled_full[50:110, 50:110].astype(np.float32)
        - small_edited[50:110, 50:110].astype(np.float32)
    )))
    assert cheek_mae < 6.0


def test_commercial_vs_natural_vs_child_safe_preset_gradient_and_safety() -> None:
    image, landmarks = _textured_face_image(400, seed=99)
    cv2.line(image, (226, 200), (282, 200), (146, 108, 92), 3)
    cv2.ellipse(image, (254, 272), (16, 26), 12, -55, 55, (144, 106, 90), 4)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    summary = FaceDetectionSummary(faces_detected=1)
    engine = LocalRetouchEngine()

    deltas: dict[str, float] = {}
    for pname in ("child_safe", "natural_portrait", "studio_portrait", "commercial_portrait"):
        preset = get_preset(pname)
        out = np.asarray(engine.retouch(Image.fromarray(image), preset, summary, faces=[face]).image)
        deltas[pname] = float(out[200, 254].mean()) - float(image[200, 254].mean())

    assert deltas["commercial_portrait"] > deltas["studio_portrait"] > deltas["natural_portrait"] > deltas["child_safe"]
    assert deltas["commercial_portrait"] > 12.0
    assert deltas["child_safe"] < 6.0

    with pytest.raises(ValueError, match="fine_wrinkle_removal"):
        resolve_preset("child_safe", {"fine_wrinkle_removal": 0.9})
    with pytest.raises(ValueError, match="smile_line_sculpt"):
        resolve_preset("natural_portrait", {"smile_line_sculpt": 0.9})


def test_edit_intents_recognize_fine_wrinkles_and_smile_bracket_sculpting() -> None:
    recipe = ExportRecipe(preset="natural_portrait")
    proposal, changes = propose_recipe_changes(recipe, "去除眼下细纹和嘴角括号笑纹")
    assert proposal.strength_overrides["fine_wrinkle_removal"] >= 0.42
    assert proposal.strength_overrides["smile_line_sculpt"] >= 0.42
    assert len(changes) >= 2
