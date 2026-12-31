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
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.retouch.skin import smooth_skin
from portrait_craft.retouch.skin_sculpt import (
    build_accessory_guards,
    detect_dimple_mask,
    sculpt_skin_bands,
)
from portrait_craft.retouch.skin_tone import (
    apply_adaptive_skin_tone,
    compute_ita_metrics,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep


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
    engine = LocalRetouchEngine(body_analyzer=StaticBodyAnalyzer())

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
        resolve_preset("child_safe", {"smile_line_sculpt": 0.9})
    assert resolve_preset("natural_portrait", {"smile_line_sculpt": 0.9}).strengths.smile_line_sculpt == 0.9


def test_edit_intents_recognize_fine_wrinkles_and_smile_bracket_sculpting() -> None:
    recipe = ExportRecipe(preset="natural_portrait")
    proposal, changes = propose_recipe_changes(recipe, "去除眼下细纹和嘴角括号笑纹，美白肤色并去黄气")
    assert proposal.strength_overrides["fine_wrinkle_removal"] >= 0.42
    assert proposal.strength_overrides["smile_line_sculpt"] >= 0.42
    assert proposal.strength_overrides["skin_whitening"] >= 0.20
    assert proposal.strength_overrides["skin_tone_unify"] >= 0.45
    assert len(changes) >= 4


def test_upper_eyelid_creases_and_expanded_eye_corners_stay_untouched() -> None:
    image, landmarks = _textured_face_image(480, seed=108)
    s = 480.0 / 400.0
    # Populate realistic upper-orbit & eyelid arcs so double-eyelid fan exclusion activates.
    right_orbit = (226, 247, 30, 29, 27, 28, 56, 190)
    right_ulid = (33, 246, 161, 160, 159, 158, 157, 173, 133)
    left_orbit = (446, 467, 260, 259, 257, 258, 286, 414)
    left_ulid = (263, 466, 388, 387, 386, 385, 384, 398, 362)
    for orbit, ulid, cx in ((right_orbit, right_ulid, 146.0), (left_orbit, left_ulid, 254.0)):
        xs_o = np.linspace((cx - 26.0) * s, (cx + 26.0) * s, len(orbit))
        ys_o = (160.0 - 9.0 * np.sin(np.linspace(0, np.pi, len(orbit)))) * s
        landmarks[list(orbit), 0] = xs_o
        landmarks[list(orbit), 1] = ys_o
        xs_u = np.linspace((cx - 25.0) * s, (cx + 25.0) * s, len(ulid))
        ys_u = (172.0 - 6.0 * np.sin(np.linspace(0, np.pi, len(ulid)))) * s
        landmarks[list(ulid), 0] = xs_u
        landmarks[list(ulid), 1] = ys_u

    # Paint crisp double-eyelid creases (~12px above eye center), dark eye corners, and an under-eye wrinkle below aegyo-sal.
    crease_y = int(round(156.0 * s))
    corner_y = int(round(174.0 * s))
    inner_x = int(round(174.0 * s))
    wrinkle_y = int(round(199.0 * s))
    cv2.line(image, (150, crease_y), (200, crease_y), (118, 86, 74), 2)
    cv2.circle(image, (inner_x, corner_y), 3, (124, 88, 76), -1)
    cv2.line(image, (148, wrinkle_y), (204, wrinkle_y), (144, 108, 92), 3)

    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    summary = FaceDetectionSummary(faces_detected=1)
    engine = LocalRetouchEngine(body_analyzer=StaticBodyAnalyzer())
    preset = get_preset("commercial_portrait")
    edited = np.asarray(engine.retouch(Image.fromarray(image), preset, summary, faces=[face]).image)

    # Double-eyelid crease & inner eye corner remain intact while lower under-eye wrinkle is lifted cleanly.
    np.testing.assert_allclose(edited[crease_y, 175], image[crease_y, 175], atol=10)
    np.testing.assert_allclose(edited[corner_y, inner_x], image[corner_y, inner_x], atol=8)
    assert float(edited[wrinkle_y, 175].mean()) > float(image[wrinkle_y, 175].mean()) + 10.0


def test_frame_edges_never_bleed_or_spawn_shadow_blotch_islands() -> None:
    image, landmarks = _textured_face_image(480, seed=123)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)

    # Draw thick dark frame rim + mild inner-lens soft skin shadow adjacent to nose pad (L~48, chroma~14).
    cv2.ellipse(image, (305, 209), (44, 34), 0, 0, 360, (12, 10, 10), 6)
    cv2.ellipse(image, (271, 224), (5, 8), 0, 0, 360, (144, 112, 100), -1)

    guards = build_accessory_guards(image, landmarks, face.skin_mask)
    # Soft inner-lens nose-pad skin shadow must NOT be swallowed as a frame blotch island.
    assert guards.eyeglass_frame_mask[224, 271] < 80
    assert guards.working_skin_mask[224, 271] > 180

    edited = smooth_skin(
        image,
        guards.working_skin_mask,
        strength=0.68,
        preserve_texture=0.95,
        face_width=260.0,
        wrinkle_strength=0.94,
        eyeglass_shadow_mask=guards.eyeglass_shadow_mask,
        anatomy_protect_map=guards.anatomy_protect_mask,
    )
    # Skin directly inside the dark rim never turns darker/gray from frame bleeding.
    assert float(edited[209, 286].mean()) >= float(image[209, 286].mean()) - 4.0

    # Eyeglass shadow smoothing scales proportionally down at tiny smoothing strengths (no 45% floor jump).
    tiny_smooth = smooth_skin(
        image,
        guards.working_skin_mask,
        strength=0.04,
        preserve_texture=0.95,
        face_width=260.0,
        wrinkle_strength=0.0,
        eyeglass_shadow_mask=guards.eyeglass_shadow_mask,
        anatomy_protect_map=guards.anatomy_protect_mask,
    )
    assert abs(float(tiny_smooth[224, 271].mean()) - float(image[224, 271].mean())) < 3.0


def test_smile_line_sculpt_zero_nasolabial_keeps_primary_fold_intact() -> None:
    image, landmarks = _textured_face_image(480, seed=131)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    # Paint dark upper primary nasolabial crease and outer mouth smile bracket.
    p_upper = landmarks[list(RIGHT_NASOLABIAL)][:2]
    cv2.line(image, tuple(np.rint(p_upper[0]).astype(int)), tuple(np.rint(p_upper[1]).astype(int)), (134, 96, 82), 3)
    lip_pts = landmarks[sorted({i for edge in FACEMESH_LIPS for i in edge})]
    left_corner = lip_pts[int(np.argmin(lip_pts[:, 0]))]
    cx = int(round(float(left_corner[0] - 28.0)))
    cy = int(round(float(left_corner[1] + 6.0)))
    cv2.circle(image, (cx, cy), 4, (134, 96, 82), -1)

    edited = soften_nasolabial_folds(
        image,
        landmarks,
        face.skin_mask,
        strength=0.0,
        smile_line_strength=0.90,
    )
    px, py = int(round(float(p_upper[0][0]))), int(round(float(p_upper[0][1])))
    assert abs(float(edited[py, px].mean()) - float(image[py, px].mean())) < 3.5
    assert float(edited[cy, cx].mean()) > float(image[cy, cx].mean()) + 8.0


def test_low_strength_edits_scale_eyeglass_shadow_and_texture_proportionally() -> None:
    image, landmarks = _textured_face_image(480, seed=149)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)

    cv2.ellipse(image, (175, 209), (44, 34), 0, 0, 360, (14, 12, 12), 5)
    cv2.ellipse(image, (175, 230), (20, 4), 0, 0, 360, (142, 108, 96), -1)
    guards = build_accessory_guards(image, landmarks, face.skin_mask)

    tiny_eye = reduce_eye_bags(
        image,
        landmarks,
        guards.working_skin_mask,
        strength=0.02,
        fine_wrinkle_strength=0.0,
        eyeglass_shadow_mask=guards.eyeglass_shadow_mask,
        anatomy_protect_map=guards.anatomy_protect_mask,
    )
    assert abs(float(tiny_eye[230, 175].mean()) - float(image[230, 175].mean())) < 3.0

    low_smooth = sculpt_skin_bands(
        image,
        guards.working_skin_mask,
        face_width=260.0,
        smooth_mid_strength=0.01,
        wrinkle_strength=0.0,
        preserve_texture=0.72,
    )
    fore_orig = image[88:124, 160:240].astype(np.float32)
    fore_edit = low_smooth[88:124, 160:240].astype(np.float32)
    high_orig = fore_orig - cv2.GaussianBlur(fore_orig, (0, 0), 1.0)
    high_edit = fore_edit - cv2.GaussianBlur(fore_edit, (0, 0), 1.0)
    assert float(np.std(high_edit)) >= float(np.std(high_orig)) * 0.92


def test_tone_unification_lifts_mild_dips_and_preserves_deep_shadows() -> None:
    image = np.full((220, 220, 3), (185, 135, 118), np.uint8)
    image[:, 55:64] = (169, 119, 102)
    image[:, 145:154] = (110, 75, 64)
    skin = np.full(image.shape[:2], 255, np.uint8)
    edited = apply_adaptive_skin_tone(image, None, skin, whitening_strength=0.0, unify_strength=1.0)
    delta_l = rgb_to_lab(edited)[:, :, 0] - rgb_to_lab(image)[:, :, 0]
    assert delta_l[110, 59] > 0.5
    assert abs(delta_l[110, 149]) < 0.5


def test_ita_adaptive_whitening_protects_fair_and_deep_while_brightening_warm_medium() -> None:
    def make_lab_face(l_val: float, a_val: float, b_val: float) -> tuple[np.ndarray, np.ndarray]:
        img, lm = _textured_face_image(400, seed=171)
        rng = np.random.default_rng(172)
        lab_patch = np.zeros((400, 400, 3), dtype=np.float32)
        lab_patch[:, :, 0] = l_val + rng.normal(0.0, 1.4, (400, 400)).astype(np.float32)
        lab_patch[:, :, 1] = a_val + rng.normal(0.0, 0.5, (400, 400)).astype(np.float32)
        lab_patch[:, :, 2] = b_val + rng.normal(0.0, 0.5, (400, 400)).astype(np.float32)
        return lab_to_rgb(lab_patch), lm

    fair_img, fair_lm = make_lab_face(78.0, 11.0, 11.0)     # ITA ~ 68.6 deg (already fair)
    warm_img, warm_lm = make_lab_face(63.0, 11.0, 18.0)     # ITA ~ 35.8 deg (medium warm-yellow)
    deep_img, deep_lm = make_lab_face(42.0, 10.0, 17.0)     # ITA < 22 deg (deep tone)

    results = {}
    for label, img, lm in (("fair", fair_img, fair_lm), ("warm", warm_img, warm_lm), ("deep", deep_img, deep_lm)):
        face = LandmarkSkinMaskBuilder().build(img.shape, lm)
        before_m = compute_ita_metrics(rgb_to_lab(img), face.skin_mask)
        edited = apply_adaptive_skin_tone(
            img, lm, face.skin_mask, whitening_strength=0.80, unify_strength=0.40,
        )
        after_m = compute_ita_metrics(rgb_to_lab(edited), face.skin_mask)
        results[label] = (
            before_m,
            after_m,
            after_m.l_med - before_m.l_med,
            after_m.b_med - before_m.b_med,
        )

    assert results["fair"][0].ita_deg >= 55.0
    assert 0.05 < results["fair"][2] <= 1.2
    assert 26.0 <= results["warm"][0].ita_deg < 55.0
    assert 2.5 <= results["warm"][2] <= 5.5
    assert results["warm"][2] >= results["fair"][2] * 2.5
    assert results["warm"][3] < -0.5
    assert results["deep"][0].ita_deg < 22.0
    assert results["deep"][2] <= 1.5
    assert results["deep"][2] < results["warm"][2] * 0.45


def test_dimple_curvature_preserves_cheek_dimples_while_clearing_linear_smile_brackets() -> None:
    image, landmarks = _textured_face_image(480, seed=205)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    # Place a soft 2D isotropic bowl dimple on viewer-right cheek (~0.15 * face_width outside right mouth corner)
    # and a narrow 1D laugh-bracket crease on the viewer-left cheek near the mouth corner.
    s = 480.0 / 400.0
    dimple_cx, dimple_cy = int(round(288.0 * s)), int(round(256.0 * s))
    lab = rgb_to_lab(image)
    yy, xx = np.mgrid[0:480, 0:480].astype(np.float32)
    dist2 = ((xx - dimple_cx) ** 2 + (yy - dimple_cy) ** 2) / (9.0**2)
    bowl = 13.0 * np.exp(-0.5 * dist2)
    lab[:, :, 0] = np.clip(lab[:, :, 0] - bowl, 0.0, 100.0)
    image = lab_to_rgb(lab)

    bracket_pt = (int(round(135.0 * s)), int(round(268.0 * s)))
    cv2.ellipse(
        image,
        (int(round(152.0 * s)), int(round(270.0 * s))),
        (int(round(17.0 * s)), int(round(28.0 * s))),
        180.0,
        -50.0,
        50.0,
        (146, 108, 90),
        3,
    )

    guards = build_accessory_guards(image, landmarks, face.skin_mask)
    assert guards.dimple_protect_mask is not None
    assert float(guards.dimple_protect_mask[dimple_cy, dimple_cx]) >= 0.65
    assert float(guards.dimple_protect_mask[bracket_pt[1], bracket_pt[0]]) <= 0.25

    edited = soften_nasolabial_folds(
        image,
        landmarks,
        guards.working_skin_mask,
        strength=0.76,
        smile_line_strength=0.86,
        anatomy_protect_map=guards.anatomy_protect_mask,
        dimple_protect_map=guards.dimple_protect_mask,
    )
    bg_l = float(np.mean(rgb_to_lab(image)[dimple_cy - 30 : dimple_cy - 20, dimple_cx - 5 : dimple_cx + 5, 0]))
    orig_dimple_dip = bg_l - float(rgb_to_lab(image)[dimple_cy, dimple_cx, 0])
    after_dimple_dip = bg_l - float(rgb_to_lab(edited)[dimple_cy, dimple_cx, 0])
    assert after_dimple_dip / max(orig_dimple_dip, 1e-4) >= 0.75

    bg_bracket = float(rgb_to_lab(image)[bracket_pt[1], bracket_pt[0] - 18, 0])
    orig_bracket_dip = bg_bracket - float(rgb_to_lab(image)[bracket_pt[1], bracket_pt[0], 0])
    after_bracket_dip = bg_bracket - float(rgb_to_lab(edited)[bracket_pt[1], bracket_pt[0], 0])
    assert 1.0 - (after_bracket_dip / max(orig_bracket_dip, 1e-4)) >= 0.70

    # Also verify standalone detect_dimple_mask API matches guard mask behavior.
    clean_w = guards.working_skin_mask.astype(np.float32) / 255.0
    direct = detect_dimple_mask(rgb_to_lab(image)[:, :, 0], landmarks, clean_w, 298.0)
    assert float(direct[dimple_cy, dimple_cx]) >= 0.65


@pytest.mark.parametrize("scale", [1, 3])
def test_nostril_falloff_preserves_dark_core_without_a_hard_polygon_on_shaded_skin(scale: int) -> None:
    from portrait_craft.retouch.skin_guards import _nostril_protection

    light = np.full((128 * scale, 192 * scale), 40.0, np.float32)
    zone = np.zeros_like(light, dtype=np.uint8)
    zone[24 * scale:104 * scale, 24 * scale:168 * scale] = 255
    cv2.circle(light, (66 * scale, 64 * scale), 15 * scale, 11.0, -1)
    light[:, 130 * scale:134 * scale] = 45.0
    keep = _nostril_protection(light, zone, skin_l_med=67.0, face_width=400 * scale)
    assert keep.dtype == np.float32 and 0 <= keep.min() <= keep.max() <= 1
    assert keep[64 * scale, 66 * scale] > 0.99
    assert keep[64 * scale, 110 * scale] < 0.2
    assert keep[64 * scale, 0] == 0
    # A shadow crossing the hull must not inherit a sharp edge at either scale.
    assert np.abs(np.diff(keep[:, 110 * scale])).max() * scale < 0.04
    assert not _nostril_protection(light, zone, skin_l_med=14.0, face_width=400 * scale).any()
    assert not _nostril_protection(light, np.zeros_like(zone), skin_l_med=66.0, face_width=400 * scale).any()


def test_eyeshadow_blush_and_nose_highlight_survive_commercial_retouch() -> None:
    image, landmarks = _textured_face_image(480, seed=219)
    # Paint warm coral lower-eyelid eyeshadow near outer left eye corner, rose cheek blush, and 3D nose bridge glow.
    s = 480.0 / 400.0
    lab = rgb_to_lab(image)
    yy, xx = np.mgrid[0:480, 0:480].astype(np.float32)

    es_cx, es_cy = 276.0 * s, 192.0 * s
    es_w = np.exp(-0.5 * (((xx - es_cx) / (15.0 * s)) ** 2 + ((yy - es_cy) / (7.0 * s)) ** 2))
    lab[:, :, 1] += es_w * 7.5
    lab[:, :, 2] += es_w * 4.5

    blush_cx, blush_cy = 274.0 * s, 218.0 * s
    blush_w = np.exp(-0.5 * (((xx - blush_cx) / (26.0 * s)) ** 2 + ((yy - blush_cy) / (16.0 * s)) ** 2))
    lab[:, :, 1] += blush_w * 6.5

    landmarks[6] = (200.0 * s, 174.0 * s)
    landmarks[197] = (200.0 * s, 190.0 * s)
    landmarks[195] = (200.0 * s, 206.0 * s)
    landmarks[5] = (200.0 * s, 218.0 * s)
    landmarks[4] = (200.0 * s, 228.0 * s)
    landmarks[1] = (200.0 * s, 236.0 * s)
    bridge_w = smoothstep(10.0 * s - np.abs(xx - 200.0 * s), 0.0, 10.0 * s) * smoothstep(
        35.0 * s - np.abs(yy - 205.0 * s), 0.0, 25.0 * s
    )
    lab[:, :, 0] = np.clip(lab[:, :, 0] + bridge_w * 11.0, 0.0, 100.0)
    image = lab_to_rgb(lab)

    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    summary = FaceDetectionSummary(faces_detected=1)
    engine = LocalRetouchEngine(body_analyzer=StaticBodyAnalyzer())
    edited = np.asarray(
        engine.retouch(Image.fromarray(image), get_preset("commercial_portrait"), summary, faces=[face]).image
    )

    lab_before = rgb_to_lab(image)
    lab_after = rgb_to_lab(edited)
    es_iy, es_ix = int(round(es_cy)), int(round(es_cx))
    bl_iy, bl_ix = int(round(blush_cy)), int(round(blush_cx))
    br_iy, br_ix = int(round(206.0 * s)), int(round(200.0 * s))

    assert float(lab_after[es_iy, es_ix, 1]) >= float(lab_before[es_iy, es_ix, 1]) - 0.6
    assert float(lab_after[bl_iy, bl_ix, 1]) >= float(lab_before[bl_iy, bl_ix, 1]) - 0.6
    assert float(lab_after[br_iy, br_ix, 0]) - float(lab_after[br_iy, br_ix - int(round(20 * s)), 0]) >= 4.0


def test_studio_and_commercial_preserve_high_healthy_cheek_pore_texture() -> None:
    image, landmarks = _textured_face_image(480, seed=251)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    summary = FaceDetectionSummary(faces_detected=1)
    engine = LocalRetouchEngine(body_analyzer=StaticBodyAnalyzer())

    def cheek_hf_std(arr: np.ndarray) -> float:
        l_ch = rgb_to_lab(arr)[:, :, 0]
        hf = l_ch - cv2.GaussianBlur(l_ch, (0, 0), 1.5)
        return float(np.std(hf[240:300, 145:195]))

    orig_std = cheek_hf_std(image)
    studio_out = np.asarray(engine.retouch(Image.fromarray(image), get_preset("studio_portrait"), summary, faces=[face]).image)
    comm_out = np.asarray(engine.retouch(Image.fromarray(image), get_preset("commercial_portrait"), summary, faces=[face]).image)

    assert cheek_hf_std(studio_out) / orig_std >= 0.88
    assert cheek_hf_std(comm_out) / orig_std >= 0.80


def test_vivid_grade_protects_shaded_white_signage_while_deepening_blue_sky() -> None:
    from portrait_craft.retouch.look import apply_vivid_grade

    image = np.zeros((120, 240, 3), dtype=np.uint8)
    # Left third: shaded cool-white storefront sign illuminated by sky bounce (L*~80, b*~-8, low chroma)
    image[:, :80] = (186, 198, 212)
    # Middle third: bright pastel blue sky
    image[:, 80:160] = (165, 218, 248)
    # Right third: already deep saturated clear blue sky
    image[:, 160:] = (70, 145, 230)
    subject = np.zeros((120, 240), dtype=np.float32)

    graded = apply_vivid_grade(image, subject)
    lab_before = rgb_to_lab(image)
    lab_after = rgb_to_lab(graded)

    # 1) Shaded white sign must NOT turn blue or muddy gray
    sign_dl = float(lab_after[60, 40, 0] - lab_before[60, 40, 0])
    sign_db = float(lab_after[60, 40, 2] - lab_before[60, 40, 2])
    assert abs(sign_db) < 1.5
    assert sign_dl > -3.0

    # 2) Pastel blue sky deepens cleanly into richer sky blue
    assert float(graded[60, 120].mean()) < float(image[60, 120].mean()) - 25.0
    assert float(lab_after[60, 120, 2]) < float(lab_before[60, 120, 2]) - 5.0

    # 3) Already-saturated sky rolls off smoothly instead of clipping into painted green-teal
    deep_da = float(lab_after[60, 200, 1] - lab_before[60, 200, 1])
    assert deep_da > -2.5


def test_makeup_brow_tail_and_bipolar_aegyo_sal_survive_commercial_and_vivid_presets() -> None:
    image, landmarks = _textured_face_image(480, seed=311)
    s = 480.0 / 400.0
    lab = rgb_to_lab(image)

    # 1) Draw an elongated makeup eyebrow tail extending ~10px past outer FACEMESH_LEFT_EYEBROW endpoint
    left_brow_idx = sorted({i for edge in FACEMESH_LEFT_EYEBROW for i in edge})
    brow_pts = landmarks[left_brow_idx]
    outer_brow = brow_pts[int(np.argmax(brow_pts[:, 0]))]
    tail_start = (int(round(float(outer_brow[0]))), int(round(float(outer_brow[1]))))
    tail_end = (int(round(float(outer_brow[0] + 13.0 * s))), int(round(float(outer_brow[1] + 4.0 * s))))
    tail_mid_x = (tail_start[0] + tail_end[0]) // 2 + 2
    tail_mid_y = (tail_start[1] + tail_end[1]) // 2 + 1
    cv2.line(image, tail_start, tail_end, (72, 54, 46), 3, cv2.LINE_AA)

    # 2) Paint realistic makeup aegyo-sal under left eye: bright pearl cushion (+8.5 L*) + drawn lower shadow arc (-10.5 L*)
    #    plus a genuine deeper under-eye crease below the aegyo-sal (at ~0.30 * eye_span below lower lid).
    lab = rgb_to_lab(image)
    lid_pts = landmarks[list(LEFT_LOWER_LID)]
    lid_sorted = lid_pts[np.argsort(lid_pts[:, 0])]
    eye_pts = landmarks[sorted({i for edge in FACEMESH_LEFT_EYE for i in edge})]
    eye_span = float(np.linalg.norm(eye_pts.max(axis=0) - eye_pts.min(axis=0)))

    cush_mask = np.zeros((480, 480), dtype=np.uint8)
    shad_mask = np.zeros((480, 480), dtype=np.uint8)
    wrink_mask = np.zeros((480, 480), dtype=np.uint8)
    cush_pts = lid_sorted + np.array([[0.0, eye_span * 0.085]], dtype=np.float32)
    shad_pts = lid_sorted + np.array([[0.0, eye_span * 0.165]], dtype=np.float32)
    wrink_pts = lid_sorted + np.array([[0.0, eye_span * 0.34]], dtype=np.float32)
    cv2.polylines(cush_mask, [np.rint(cush_pts).astype(np.int32)], False, 255, max(3, round(eye_span * 0.09)), cv2.LINE_AA)
    cv2.polylines(shad_mask, [np.rint(shad_pts).astype(np.int32)], False, 255, max(2, round(eye_span * 0.06)), cv2.LINE_AA)
    cv2.polylines(wrink_mask, [np.rint(wrink_pts).astype(np.int32)], False, 255, 3, cv2.LINE_AA)

    cush_soft = cv2.GaussianBlur(cush_mask, (0, 0), 1.2).astype(np.float32) / 255.0
    shad_soft = cv2.GaussianBlur(shad_mask, (0, 0), 1.0).astype(np.float32) / 255.0
    wrink_soft = cv2.GaussianBlur(wrink_mask, (0, 0), 0.9).astype(np.float32) / 255.0
    lab[:, :, 0] = np.clip(lab[:, :, 0] + cush_soft * 9.0 - shad_soft * 11.0 - wrink_soft * 15.0, 0.0, 100.0)
    image = lab_to_rgb(lab)

    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    summary = FaceDetectionSummary(faces_detected=1)
    engine = LocalRetouchEngine(body_analyzer=StaticBodyAnalyzer())

    cush_cy = int(round(float(np.median(cush_pts[:, 1]))))
    shad_cy = int(round(float(np.median(shad_pts[:, 1]))))
    wrink_cy = int(round(float(np.median(wrink_pts[:, 1]))))
    eye_cx = int(round(float(np.median(lid_sorted[:, 0]))))

    lab_orig = rgb_to_lab(image)
    orig_tail_contrast = float(lab_orig[tail_mid_y - 12, tail_mid_x, 0] - lab_orig[tail_mid_y, tail_mid_x, 0])
    orig_aegyo_relief = float(lab_orig[cush_cy, eye_cx, 0] - lab_orig[shad_cy, eye_cx, 0])

    for preset_name in ("commercial_portrait", "vivid_portrait"):
        edited = np.asarray(
            engine.retouch(Image.fromarray(image), get_preset(preset_name), summary, faces=[face]).image
        )
        lab_edit = rgb_to_lab(edited)
        after_tail_contrast = float(lab_edit[tail_mid_y - 12, tail_mid_x, 0] - lab_edit[tail_mid_y, tail_mid_x, 0])
        after_aegyo_relief = float(lab_edit[cush_cy, eye_cx, 0] - lab_edit[shad_cy, eye_cx, 0])

        assert after_tail_contrast / max(orig_tail_contrast, 1e-4) >= 0.85, f"{preset_name} ate brow tail"
        assert after_aegyo_relief / max(orig_aegyo_relief, 1e-4) >= 0.75, f"{preset_name} ate aegyo-sal"
        if preset_name == "commercial_portrait":
            assert float(lab_edit[wrink_cy, eye_cx, 0]) > float(lab_orig[wrink_cy, eye_cx, 0]) + 4.0


def test_commercial_portrait_eliminates_perioral_shadow_ring_around_lips() -> None:
    image, landmarks = _textured_face_image(480, seed=409)
    s = 480.0 / 400.0
    lip_indices = sorted({i for edge in FACEMESH_LIPS for i in edge})
    lip_hull = cv2.convexHull(np.rint(landmarks[lip_indices]).astype(np.int32))
    lip_mask = np.zeros((480, 480), dtype=np.uint8)
    cv2.fillConvexPoly(lip_mask, lip_hull, 255)

    # Paint a vivid red lipstick interior and a typical shaded perioral ring (5..14px outside lips,
    # ~14 L* darker & +2.2 a* warmer than cheek skin) that previously got misclassified as vermilion.
    outer_ring = cv2.dilate(lip_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)))
    inner_keep = cv2.dilate(lip_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    perioral_ring = (outer_ring > 0) & (inner_keep == 0)

    lab = rgb_to_lab(image)
    lab[:, :, 0] = np.where(perioral_ring, np.clip(lab[:, :, 0] - 13.5, 0.0, 100.0), lab[:, :, 0])
    lab[:, :, 1] = np.where(perioral_ring, lab[:, :, 1] + 2.2, lab[:, :, 1])
    lab[:, :, 0] = np.where(lip_mask > 0, 52.0, lab[:, :, 0])
    lab[:, :, 1] = np.where(lip_mask > 0, 34.0, lab[:, :, 1])
    lab[:, :, 2] = np.where(lip_mask > 0, 18.0, lab[:, :, 2])
    image = lab_to_rgb(lab)

    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    guards = build_accessory_guards(image, landmarks, face.skin_mask)

    # Sample right below lower lip and outside right mouth corner inside the perioral ring.
    below_lip_y, below_lip_x = int(round(287.0 * s)), int(round(200.0 * s))
    assert guards.tone_skin_mask[below_lip_y, below_lip_x] > 200, "Perioral skin was carved out of tone_skin_mask"

    summary = FaceDetectionSummary(faces_detected=1)
    engine = LocalRetouchEngine(body_analyzer=StaticBodyAnalyzer())
    edited = np.asarray(
        engine.retouch(Image.fromarray(image), get_preset("commercial_portrait"), summary, faces=[face]).image
    )
    lab_before = rgb_to_lab(image)
    lab_after = rgb_to_lab(edited)
    # Perioral shaded skin must lift cleanly instead of staying dark as a ring around the lips.
    perioral_lift = float(lab_after[below_lip_y, below_lip_x, 0] - lab_before[below_lip_y, below_lip_x, 0])
    assert perioral_lift > 4.0
    # True red lipstick interior keeps its rich red chroma untouched by whitening washout.
    lip_cy, lip_cx = int(round(268.0 * s)), int(round(200.0 * s))
    assert float(lab_after[lip_cy, lip_cx, 1]) >= float(lab_before[lip_cy, lip_cx, 1]) - 1.5


def test_subject_matte_and_cool_glow_produce_zero_bright_halo_on_beige_wall() -> None:
    from portrait_craft.ai_runtime.vision import _edge_refine_matte
    from portrait_craft.retouch.look import apply_vivid_grade

    # Exact warm beige textured studio wall from real capture (RGB 190,190,180 -> L* 76.7, a* -1.8, b* +5.0)
    image = np.full((240, 320, 3), (190, 190, 180), dtype=np.uint8)
    # Draw crisp portrait arm/shoulder on the left half (x < 160)
    image[:, :160] = (208, 166, 146)

    # Simulate an upsampled BiRefNet/MediaPipe matte with soft outer mist bleeding 18px into the beige wall
    raw_matte = np.zeros((240, 320), dtype=np.float32)
    raw_matte[:, :160] = 1.0
    blur_matte = cv2.GaussianBlur(raw_matte, (0, 0), 9.0)
    refined = _edge_refine_matte(image, blur_matte)

    # Outer wall 8..20px away from the crisp arm edge must have negligible matte bleed (< 0.05)
    assert float(refined[120, 168:185].mean()) < 0.05

    graded = apply_vivid_grade(image, refined)
    lab_graded = rgb_to_lab(graded)
    near_arm_wall_l = float(lab_graded[120, 166:182, 0].mean())
    far_wall_l = float(lab_graded[120, 240:300, 0].mean())
    assert abs(near_arm_wall_l - far_wall_l) < 1.5
