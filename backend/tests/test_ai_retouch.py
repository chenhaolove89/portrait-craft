"""Synthetic-image tests for local face masks and conservative retouch stages."""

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

from portrait_craft.core.models import (
    FaceDetectionSummary,
    FaceEdit,
    FaceRetouchOverrides,
    RetouchStrengths,
)
from portrait_craft.core.pipeline import build_facial_detail_proof
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch import engine as engine_module
from portrait_craft.retouch.beautygrpo import repair_residual_blemishes
from portrait_craft.retouch.demographics import FaceDemographics
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import FACE_OVAL, LandmarkSkinMaskBuilder, MediaPipeFaceAnalyzer
from portrait_craft.retouch.features import apply_facial_features
from portrait_craft.retouch.geometry import apply_face_reshape
from portrait_craft.retouch.lighting import apply_local_lighting
from portrait_craft.retouch.look import apply_vivid_face_light, apply_vivid_grade, vivid_skin_mask
from portrait_craft.retouch.skin import remove_blemishes, smooth_skin
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab


def _feature_points(
    landmarks: np.ndarray,
    connections: set[tuple[int, int]],
    *,
    center: tuple[float, float],
    radii: tuple[float, float],
) -> None:
    indices = sorted({index for edge in connections for index in edge})
    angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
    landmarks[indices, 0] = center[0] + np.cos(angles) * radii[0]
    landmarks[indices, 1] = center[1] + np.sin(angles) * radii[1]


def _synthetic_landmarks() -> np.ndarray:
    landmarks = np.tile(np.array([120.0, 120.0], dtype=np.float32), (468, 1))
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    landmarks[list(FACE_OVAL), 0] = 120 + np.cos(angles) * 72
    landmarks[list(FACE_OVAL), 1] = 120 + np.sin(angles) * 86
    for connections, center in (
        (FACEMESH_LEFT_EYE, (88.0, 116.0)),
        (FACEMESH_RIGHT_EYE, (152.0, 116.0)),
    ):
        _feature_points(landmarks, connections, center=center, radii=(15.0, 6.0))
    for connections, center in (
        (FACEMESH_LEFT_EYEBROW, (88.0, 96.0)),
        (FACEMESH_RIGHT_EYEBROW, (152.0, 96.0)),
    ):
        _feature_points(landmarks, connections, center=center, radii=(18.0, 4.0))
    _feature_points(landmarks, FACEMESH_LIPS, center=(120.0, 164.0), radii=(22.0, 8.0))
    return landmarks


def _skin_mask() -> np.ndarray:
    return LandmarkSkinMaskBuilder().build((240, 240, 3), _synthetic_landmarks()).skin_mask


def test_skin_mask_excludes_features_hairline_and_background() -> None:
    mask = _skin_mask()

    assert mask.shape == (240, 240)
    assert mask[140, 80] > 220
    assert mask[140, 160] > 220
    assert mask[34, 120] == 0
    assert mask[116, 88] == 0
    assert mask[116, 152] == 0
    assert mask[96, 88] == 0
    assert mask[96, 152] == 0
    assert mask[164, 120] == 0
    assert mask[120, 10] == 0


@pytest.mark.parametrize("offset", [(201.5, 113.5), (-85.5, -42.5), (537.5, 314.5)])
def test_local_skin_mask_matches_full_canvas_at_subpixel_positions(offset: tuple[float, float]) -> None:
    shape = (480, 640, 3)
    points = _synthetic_landmarks() + np.asarray(offset, dtype=np.float32)
    # These two unused interior points lie outside the valid face hull. They expand
    # the raster workspace to the full canvas without changing any feature polygon.
    full_canvas = points.copy()
    full_canvas[[1, 4]] = [(639, 0), (0, 479)]
    builder = LandmarkSkinMaskBuilder()
    expected = builder.build(shape, full_canvas)
    actual = builder.build(shape, points)
    assert actual.bounds == expected.bounds
    np.testing.assert_array_equal(actual.skin_mask, expected.skin_mask)


@pytest.mark.parametrize("color", [(202, 151, 123), (108, 72, 53)])
def test_beautygrpo_transfers_local_contrast_without_copying_generated_pixels(color) -> None:
    mask = _skin_mask()
    rng = np.random.default_rng(16)
    texture = rng.integers(-4, 5, (240, 240, 1))
    clean = np.clip(np.asarray(color) + texture, 0, 255).astype(np.uint8)
    clean[mask == 0] //= 2
    lab = rgb_to_lab(clean)
    y, x = np.indices(mask.shape)
    spots = [(78, 143), (100, 148), (154, 142), (171, 152)]
    for cx, cy in spots:
        spot = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 22.0)
        lab[:, :, 0] -= 8.0 * spot
        lab[:, :, 1] += 18.0 * spot
    source = lab_to_rgb(lab)
    protected = np.zeros(mask.shape, dtype=np.float32)
    protected[144:160, 162:180] = 1.0
    blush = np.zeros(mask.shape, dtype=np.float32)
    blush[132:157, 65:111] = 0.75
    # The guide changes the overall exposure as a generative model may do.
    guide = np.clip(clean.astype(np.int16) + 10, 0, 255).astype(np.uint8)

    repaired = repair_residual_blemishes(
        source, source, mask, protected,
        face_height=172, strength=0.8, generate=lambda _: guide, blush=blush,
    )
    assert repaired is not None
    repaired_lab = rgb_to_lab(repaired)
    for px, py in spots[:3]:
        assert repaired_lab[py, px, 1] < lab[py, px, 1] - 4.0
    np.testing.assert_array_equal(repaired[mask == 0], source[mask == 0])
    np.testing.assert_array_equal(repaired[protected > 0], source[protected > 0])
    np.testing.assert_array_equal(repaired[92:130], source[92:130])
    np.testing.assert_array_equal(repaired[135, 70], source[135, 70])

    displaced = np.roll(guide, 30, axis=1)
    assert repair_residual_blemishes(
        source, source, mask, protected,
        face_height=172, strength=0.8, generate=lambda _: displaced, blush=blush,
    ) is None


@pytest.mark.parametrize(
    ("preset_name", "role", "confirmed", "overlap", "inferred", "expected_calls"),
    [
        ("natural_portrait", None, False, False, None, 0),
        ("natural_portrait", "child", True, False, None, 0),
        ("natural_portrait", "senior", True, False, None, 0),
        ("child_safe", None, True, False, None, 0),
        ("natural_portrait", None, True, True, None, 0),
        ("natural_portrait", "female", True, False, FaceDemographics(age_group="child"), 0),
        ("natural_portrait", None, True, False, FaceDemographics(age_group="senior"), 0),
        ("natural_portrait", None, True, False, FaceDemographics(estimated_years=16.0), 0),
        ("natural_portrait", None, True, False, None, 1),
    ],
)
def test_beautygrpo_requires_adult_confirmation_and_an_isolated_unprotected_face(
    monkeypatch, preset_name, role, confirmed, overlap, inferred, expected_calls,
) -> None:
    calls = []

    def guide(image):
        calls.append(image)
        return None

    def route_only(source, base, skin_mask, protection, *, face_height, strength, generate, blush):
        return generate(source)

    monkeypatch.setattr(engine_module, "repair_residual_blemishes", route_only)
    rgb = np.full((240, 240, 3), (190, 133, 100), dtype=np.uint8)
    builder = LandmarkSkinMaskBuilder()
    landmarks = _synthetic_landmarks()
    faces = [builder.build(rgb.shape, landmarks)]
    if overlap:
        faces.append(builder.build(rgb.shape, landmarks + np.array([43.0, 0.0], dtype=np.float32)))
    preset = get_preset(preset_name)
    if role:
        preset = preset.model_copy(update={
            "face_edits": [FaceEdit(face_index=0, overrides=FaceRetouchOverrides(subject_role_override=role))]
        })
    summary = FaceDetectionSummary(faces_detected=len(faces))
    engine = LocalRetouchEngine(beautygrpo_guide=guide)
    if inferred is not None:
        class FixtureClassifier:
            name = "fixture-demographics"

            def classify(self, image, face):
                return inferred

        engine.attribute_classifier = FixtureClassifier()
    conventional = engine.retouch(Image.fromarray(rgb), preset, summary, faces=faces)
    evaluated = engine.retouch(
        Image.fromarray(rgb), preset, summary, faces=faces,
        research_adult_faces=frozenset({0}) if confirmed else frozenset(),
    )
    assert len(calls) == expected_calls
    np.testing.assert_array_equal(np.asarray(evaluated.image), np.asarray(conventional.image))


def test_blemish_cleanup_detects_small_spot_and_preserves_dark_mole() -> None:
    image = np.full((240, 240, 3), (198, 148, 118), dtype=np.uint8)
    cv2.circle(image, (82, 145), 2, (145, 95, 75), -1)
    cv2.circle(image, (157, 143), 2, (12, 9, 8), -1)
    mask = _skin_mask()

    result = remove_blemishes(image, mask, strength=0.8, child_safe=False)

    assert result.candidate_count >= 1
    assert result.candidate_mask[145, 82] == 255
    assert result.candidate_mask[143, 157] == 0
    assert np.any(result.image[145, 82] != image[145, 82])
    np.testing.assert_array_equal(result.image[143, 157], image[143, 157])


@pytest.mark.parametrize("height", [499, 500, 501])
def test_blemish_area_scales_without_losing_small_moles(height: int) -> None:
    image = np.full((height, 100, 3), (195, 150, 128), np.uint8)
    skin = np.full(image.shape[:2], 255, np.uint8)
    image[90:93, 30:33] = (165, 120, 99)
    image[90:92, 35] = (20, 13, 10)
    image[200, 30] = (165, 120, 99)
    for remove_moles in (0.0, 1.0):
        result = remove_blemishes(image, skin, strength=0.65, child_safe=False, mole_removal=remove_moles)
        assert result.candidate_count == 1
        assert np.all(result.candidate_mask[90:93, 30:33] == 255)
        assert np.all(result.protected_mole_mask[90:92, 35] == 255)
        assert result.image[91, 31, 0] > image[91, 31, 0]
        np.testing.assert_array_equal(result.image[90:92, 35], image[90:92, 35])
        np.testing.assert_array_equal(result.image[200, 30], image[200, 30])


@pytest.mark.parametrize("strength", [0.01, 0.48, 0.88, 1.0])
def test_acne_without_neural_models_preserves_warm_pigment(monkeypatch: pytest.MonkeyPatch, strength: float) -> None:
    from portrait_craft.retouch.skin import get_builtin_micro_suite

    micro = get_builtin_micro_suite()
    monkeypatch.setattr(micro, "predict_skin_unet", lambda *_: None)
    monkeypatch.setattr(micro, "predict_skin_lesion_seg", lambda *_: None)
    image = np.full((240, 240, 3), (214, 174, 152), dtype=np.uint8)
    cv2.circle(image, (82, 145), 2, (195, 118, 112), -1)
    cv2.circle(image, (95, 132), 2, (186, 142, 108), -1)
    mask = _skin_mask()
    assert mask[145, 82] > 220 and mask[132, 95] > 220
    result = remove_blemishes(image, mask, strength=strength, child_safe=False)
    assert result.candidate_mask[145, 82] and np.any(result.image[145, 82] != image[145, 82])
    assert not result.candidate_mask[132, 95]
    np.testing.assert_array_equal(result.image[130:135, 93:98], image[130:135, 93:98])


def test_blemish_cleanup_can_be_disabled_completely() -> None:
    image = np.full((240, 240, 3), (198, 148, 118), dtype=np.uint8)
    cv2.circle(image, (82, 145), 2, (122, 78, 64), -1)

    result = remove_blemishes(image, _skin_mask(), strength=0.0, child_safe=True)

    assert result.candidate_count == 0
    assert not np.any(result.candidate_mask)
    np.testing.assert_array_equal(result.image, image)


def test_freckle_edit_keeps_unselected_skin_and_background_byte_exact() -> None:
    image = np.full((240, 240, 3), (214, 174, 152), dtype=np.uint8)
    cv2.circle(image, (95, 132), 2, (186, 142, 108), -1)
    mask = _skin_mask()

    result = remove_blemishes(image, mask, strength=0.0, child_safe=False, freckle_reduction=0.9)

    assert result.candidate_mask[132, 95] > 0
    assert np.any(result.image[132, 95] != image[132, 95])
    np.testing.assert_array_equal(result.image[mask == 0], image[mask == 0])
    np.testing.assert_array_equal(result.image[148:163, 142:156], image[148:163, 142:156])


@pytest.mark.parametrize(('size', 'skin_lab'), [(128, (170, 142, 152)), (560, (103, 140, 144))])
def test_local_redness_can_be_reduced_on_soft_skin_without_erasing_makeup(
    size: int, skin_lab: tuple[int, int, int],
) -> None:
    lab = np.full((size, size, 3), skin_lab, dtype=np.uint8)
    x = size // 5
    y = size // 2
    radius = max(3, size // 55)
    red = (skin_lab[0], skin_lab[1] + 14, skin_lab[2])
    cv2.circle(lab, (x, y), radius, red, -1)
    cv2.circle(lab, (3 * x, y), radius, (skin_lab[0] - 8, red[1], red[2]), -1)
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    skin = np.zeros(lab.shape[:2], dtype=np.uint8)
    skin[8:-8, 8:-8] = 255
    skin[:, :2 * x] = np.minimum(skin[:, :2 * x], 205)
    makeup = np.zeros(lab.shape[:2], dtype=np.float32)
    cv2.circle(makeup, (3 * x, y), radius * 2, 1.0, -1)

    result = remove_blemishes(image, skin, strength=1.0, child_safe=False, makeup_protect_map=makeup)

    before_a = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[y, x, 1]
    after_a = cv2.cvtColor(result.image, cv2.COLOR_RGB2LAB)[y, x, 1]
    assert int(before_a) - int(after_a) >= 4
    assert result.candidate_mask[y, x] == 255
    np.testing.assert_array_equal(result.image[makeup > 0], image[makeup > 0])
    np.testing.assert_array_equal(result.image[skin == 0], image[skin == 0])


def test_guided_smoothing_retains_high_frequency_texture_and_outside_pixels() -> None:
    rng = np.random.default_rng(53)
    base = np.full((240, 240, 3), (198, 148, 118), dtype=np.float32)
    base += rng.normal(0, 5.0, base.shape).astype(np.float32)
    base[130:170, 65:110] -= 8.0
    image = np.rint(np.clip(base, 0, 255)).astype(np.uint8)
    mask = _skin_mask()

    output = smooth_skin(image, mask, strength=0.35, preserve_texture=0.95)

    outside = mask == 0
    np.testing.assert_array_equal(output[outside], image[outside])
    core = cv2.erode(mask, np.ones((11, 11), dtype=np.uint8)) == 255
    original_float = image.astype(np.float32)
    output_float = output.astype(np.float32)
    original_high = original_float - cv2.GaussianBlur(original_float, (0, 0), 1.0)
    output_high = output_float - cv2.GaussianBlur(output_float, (0, 0), 1.0)
    original_texture = float(np.mean(np.abs(original_high[core])))
    output_texture = float(np.mean(np.abs(output_high[core])))
    assert output_texture >= original_texture * 0.80
    assert float(np.mean(np.abs(output_float[core] - original_float[core]))) > 0.1


def test_facial_detail_proof_uses_unscaled_matching_crops() -> None:
    rng = np.random.default_rng(100)
    before_array = rng.integers(0, 255, (240, 240, 3), dtype=np.uint8)
    before = Image.fromarray(before_array, mode="RGB")
    after = Image.fromarray(255 - before_array, mode="RGB")
    summary = FaceDetectionSummary(
        faces_detected=2,
        subject_regions=[
            {"x": 48, "y": 34, "width": 144, "height": 172},
            {"x": 175, "y": 122, "width": 36, "height": 46},
        ],
    )

    proof = build_facial_detail_proof(before, after, summary)

    assert proof is not None
    expected = np.asarray(before.crop((27, 13, 213, 227)))
    expected_second = np.asarray(before.crop((167, 114, 219, 176)))
    pixels = np.asarray(proof)
    first_height, column_width = expected.shape[:2]
    np.testing.assert_array_equal(pixels[:first_height, :column_width], expected)
    np.testing.assert_array_equal(pixels[:first_height, column_width + 4 :], 255 - expected)
    np.testing.assert_array_equal(
        pixels[first_height + 4 :, : expected_second.shape[1]],
        expected_second,
    )
    assert proof.size == (column_width * 2 + 4, first_height + 4 + expected_second.shape[0])


def test_mediapipe_face_mesh_loads_bundled_models_locally() -> None:
    analyzer = MediaPipeFaceAnalyzer(max_faces=1, detection_max_side=64)
    try:
        assert analyzer.analyze(np.zeros((64, 64, 3), dtype=np.uint8)) == []
    finally:
        analyzer.close()


def test_face_mesh_retry_maps_tiles_to_source_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(600)[:, None] // 4
    image[:, :, 1] = np.arange(800)[None, :] // 4
    source_points = _synthetic_landmarks() + np.array([280, 180], dtype=np.float32)

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        if tile.shape == image.shape:
            return []
        top, left = tile[0, 0, :2].astype(int) * 4
        return [source_points - np.array([left, top], dtype=np.float32)]

    analyzer = MediaPipeFaceAnalyzer(detection_max_side=512)
    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)

    faces = analyzer.analyze(image)

    assert len(faces) == 1
    np.testing.assert_allclose(faces[0].landmarks, source_points, atol=1e-4)


def test_face_mesh_tiling_keeps_full_frame_face_and_recovers_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(600)[:, None] // 4
    image[:, :, 1] = np.arange(800)[None, :] // 4
    first = _synthetic_landmarks() + np.array([280, 180], dtype=np.float32)
    second = _synthetic_landmarks() + np.array([400, 300], dtype=np.float32)

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        if tile.shape == image.shape:
            return [first]
        top, left = tile[0, 0, :2].astype(int) * 4
        offset = np.array([left, top], dtype=np.float32)
        return [first - offset, second - offset]

    analyzer = MediaPipeFaceAnalyzer(detection_max_side=512)
    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)

    faces = analyzer.analyze(image)

    assert len(faces) == 2
    np.testing.assert_allclose(faces[0].landmarks, first, atol=1e-4)
    np.testing.assert_allclose(faces[1].landmarks, second, atol=1e-4)


def test_face_mesh_tiling_drops_nested_fragment_but_keeps_distinct_small_face(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(600)[:, None] // 4
    image[:, :, 1] = np.arange(800)[None, :] // 4
    centered = _synthetic_landmarks() - 120.0
    full_face = centered * 3.0 + np.array([400, 310], dtype=np.float32)
    fragment = centered * 1.3
    fragment += full_face[33] - fragment[33]
    distinct_small_face = centered * 0.45 + np.array([360, 185], dtype=np.float32)

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        if tile.shape == image.shape:
            return [full_face]
        if tile[0, 0, :2].any():
            return []
        return [fragment, distinct_small_face]

    analyzer = MediaPipeFaceAnalyzer(detection_max_side=512)
    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)

    faces = analyzer.analyze(image)

    assert len(faces) == 2
    np.testing.assert_allclose(faces[0].landmarks, full_face)
    np.testing.assert_allclose(faces[1].landmarks, distinct_small_face)


def test_under_eye_lift_stays_inside_skin_mask() -> None:
    image = np.full((240, 240, 3), 110, dtype=np.uint8)
    skin_mask = _skin_mask()

    result = apply_local_lighting(
        image,
        _synthetic_landmarks(),
        skin_mask,
        under_eye_strength=1.0,
        face_light_strength=0.0,
        background_luma=0.5,
    )

    np.testing.assert_array_equal(result[skin_mask == 0], image[skin_mask == 0])
    assert np.any(result[skin_mask > 0] > image[skin_mask > 0])


def test_vivid_grade_deepens_cool_background_without_tinting_the_foreground() -> None:
    image = np.full((96, 128, 3), (170, 223, 249), dtype=np.uint8)
    subject = np.zeros(image.shape[:2], dtype=np.float32)
    subject[:, :64] = 1.0

    graded = apply_vivid_grade(image, subject)

    np.testing.assert_allclose(graded[:, :64], image[:, :64], atol=1)
    assert float(graded[:, 64:].mean()) < float(image[:, 64:].mean()) - 25.0
    r, _, b = graded[48, 96].astype(int)
    assert b - r > int(image[48, 96, 2]) - int(image[48, 96, 0])


def test_vivid_face_light_lifts_a_darker_face_more() -> None:
    landmarks = _synthetic_landmarks()
    mask = _skin_mask()
    strengths = get_preset("vivid_portrait").strengths
    selection = mask > 230
    lifts = []
    for color in ((153, 114, 94), (220, 181, 158)):
        source = np.full((240, 240, 3), color, dtype=np.uint8)
        guarded = vivid_skin_mask(source, mask, landmarks)
        edited = apply_vivid_face_light(source, landmarks, guarded, strengths)
        before_luma = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.float32)
        after_luma = cv2.cvtColor(edited, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lifts.append(float(np.median((after_luma - before_luma)[selection])))
        np.testing.assert_array_equal(edited[116, 88], source[116, 88])

    assert lifts[0] > lifts[1] + 3.0


def _mouth_feature_image() -> np.ndarray:
    image = np.full((240, 240, 3), (160, 120, 100), dtype=np.uint8)
    landmarks = _synthetic_landmarks()
    lip_indices = sorted({point for edge in FACEMESH_LIPS for point in edge})
    lip_hull = cv2.convexHull(np.rint(landmarks[lip_indices]).astype(np.int32))
    cv2.fillConvexPoly(image, lip_hull, (150, 70, 65))
    cv2.ellipse(image, (120, 164), (14, 4), 0, 0, 360, (175, 165, 140), -1)
    return image


def test_eye_white_brightening_protects_iris_and_runs_in_engine() -> None:
    image = np.full((240, 240, 3), (160, 120, 100), dtype=np.uint8)
    landmarks = _synthetic_landmarks()
    indices = sorted({point for edge in FACEMESH_LEFT_EYE for point in edge})
    eye_hull = cv2.convexHull(np.rint(landmarks[indices]).astype(np.int32))
    cv2.fillConvexPoly(image, eye_hull, (185, 180, 170))
    cv2.circle(image, (88, 116), 3, (45, 50, 55), -1)
    strengths = RetouchStrengths(eye_white=1.0)

    edited = apply_facial_features(image, landmarks, strengths)

    assert float(np.mean(edited[116, 78])) > float(np.mean(image[116, 78])) + 2
    np.testing.assert_array_equal(edited[116, 88], image[116, 88])
    np.testing.assert_array_equal(edited[40, 40], image[40, 40])

    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    preset = get_preset("natural_family")
    preset = preset.model_copy(
        update={
            "strengths": preset.strengths.model_copy(
                update={
                    "skin_smoothing": 0.0,
                    "blemish_removal": 0.0,
                    "under_eye_cleanup": 0.0,
                    "dodge_burn": 0.0,
                    "shadow_lift": 0.0,
                    "eye_white": 1.0,
                }
            )
        }
    )
    result = LocalRetouchEngine().retouch(
        Image.fromarray(image),
        preset,
        FaceDetectionSummary(faces_detected=1),
        faces=[face],
    )
    feature_layer = next(layer for layer in result.layers if layer.kind == "facial_features")
    assert feature_layer.visible is True
    assert np.any(np.asarray(result.image)[116, 78] != image[116, 78])


def test_teeth_whitening_stays_inside_inner_mouth() -> None:
    image = _mouth_feature_image()
    landmarks = _synthetic_landmarks()

    edited = apply_facial_features(image, landmarks, RetouchStrengths(teeth_whitening=1.0))

    assert float(np.mean(edited[164, 120])) > float(np.mean(image[164, 120])) + 8
    np.testing.assert_array_equal(edited[157, 120], image[157, 120])
    np.testing.assert_array_equal(edited[40, 40], image[40, 40])


def test_lip_color_enhances_lips_without_recoloring_teeth() -> None:
    image = _mouth_feature_image()
    landmarks = _synthetic_landmarks()

    edited = apply_facial_features(image, landmarks, RetouchStrengths(lip_color=1.0))

    assert int(edited[157, 120, 0]) > int(image[157, 120, 0]) + 3
    np.testing.assert_array_equal(edited[164, 120], image[164, 120])
    np.testing.assert_array_equal(edited[40, 40], image[40, 40])


def test_eyebrow_detail_is_limited_to_dark_brow_region() -> None:
    image = np.full((240, 240, 3), (160, 120, 100), dtype=np.uint8)
    landmarks = _synthetic_landmarks()
    indices = sorted({point for edge in FACEMESH_LEFT_EYEBROW for point in edge})
    brow_hull = cv2.convexHull(np.rint(landmarks[indices]).astype(np.int32))
    cv2.fillConvexPoly(image, brow_hull, (70, 50, 40))

    edited = apply_facial_features(image, landmarks, RetouchStrengths(eyebrow_detail=1.0))

    assert np.any(edited[90:102, 75:102] != image[90:102, 75:102])
    np.testing.assert_array_equal(edited[40, 40], image[40, 40])


def test_eye_geometry_enlarges_features_and_requires_permission() -> None:
    image = np.full((240, 240, 3), (160, 120, 100), dtype=np.uint8)
    landmarks = _synthetic_landmarks()
    cv2.ellipse(image, (88, 116), (10, 4), 0, 0, 360, (240, 238, 232), -1)
    before_width = cv2.boundingRect((image[:, :, 0] > 220).astype(np.uint8))[2]

    disabled = apply_face_reshape(image, landmarks, RetouchStrengths(eye_size=1.0))
    np.testing.assert_array_equal(disabled, image)

    edited = apply_face_reshape(
        image,
        landmarks,
        RetouchStrengths(eye_size=1.0, allow_face_reshape=True),
    )
    after_width = cv2.boundingRect((edited[:, :, 0] > 220).astype(np.uint8))[2]
    assert after_width > before_width
    np.testing.assert_array_equal(edited[40, 40], image[40, 40])


def test_nose_geometry_can_reduce_nose_width() -> None:
    image = np.full((240, 240, 3), (160, 120, 100), dtype=np.uint8)
    landmarks = _synthetic_landmarks()
    landmarks[1] = (120, 140)
    landmarks[2] = (120, 154)
    landmarks[98] = (108, 149)
    landmarks[327] = (132, 149)
    cv2.rectangle(image, (108, 145), (132, 151), (40, 40, 40), -1)
    before_count = np.count_nonzero(image[149, :, 0] < 80)

    edited = apply_face_reshape(
        image,
        landmarks,
        RetouchStrengths(nose_width=-1.0, allow_face_reshape=True),
    )
    after_count = np.count_nonzero(edited[149, :, 0] < 80)
    assert 0 < after_count < before_count


def test_mouth_geometry_can_increase_mouth_width() -> None:
    image = np.full((240, 240, 3), (160, 120, 100), dtype=np.uint8)
    landmarks = _synthetic_landmarks()
    lip_indices = sorted({point for edge in FACEMESH_LIPS for point in edge})
    lip_hull = cv2.convexHull(np.rint(landmarks[lip_indices]).astype(np.int32))
    cv2.fillConvexPoly(image, lip_hull, (150, 70, 65))

    def red_width(pixels: np.ndarray) -> int:
        row = pixels[164].astype(int)
        return int(np.count_nonzero((row[:, 0] > 120) & (row[:, 0] - row[:, 1] > 60)))

    edited = apply_face_reshape(
        image,
        landmarks,
        RetouchStrengths(mouth_width=1.0, allow_face_reshape=True),
    )
    assert red_width(edited) > red_width(image)


def test_jaw_slimming_narrows_lower_face_without_touching_forehead() -> None:
    image = np.zeros((240, 240, 3), dtype=np.uint8)
    landmarks = _synthetic_landmarks()
    oval = np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)
    cv2.fillPoly(image, [oval], (255, 255, 255))
    before_width = np.count_nonzero(image[180, :, 0] > 200)

    edited = apply_face_reshape(
        image,
        landmarks,
        RetouchStrengths(jaw_slim=1.0, allow_face_reshape=True),
    )
    after_width = np.count_nonzero(edited[180, :, 0] > 200)
    assert 0 < after_width < before_width
    np.testing.assert_array_equal(edited[60], image[60])


def test_vivid_face_light_stays_smooth_across_cool_forehead_and_faint_brows() -> None:
    landmarks = _synthetic_landmarks()
    mask = _skin_mask()
    strengths = get_preset("vivid_portrait").strengths
    source = np.full((240, 240, 3), (146, 125, 130), dtype=np.uint8)
    # Simulate cooler shade skin near the right brow and dark bangs along the upper forehead.
    source[78:106, 70:115] = (127, 110, 118)
    source[34:54, 72:168] = (38, 30, 28)

    guarded = vivid_skin_mask(source, mask, landmarks)
    edited = apply_vivid_face_light(source, landmarks, guarded, strengths)

    before_luma = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.float32)
    after_luma = cv2.cvtColor(edited, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Cool brow-area skin must lift smoothly alongside the neighboring glabella without a blotch step.
    brow_lift = float(np.mean(after_luma[88:102, 85:105] - before_luma[88:102, 85:105]))
    glabella_lift = float(np.mean(after_luma[88:102, 116:124] - before_luma[88:102, 116:124]))
    assert brow_lift > 6.0
    assert abs(glabella_lift - brow_lift) < 4.0
    # Dark bangs and eye centers must remain protected from washout or tinting.
    np.testing.assert_allclose(edited[34:50, 80:160], source[34:50, 80:160], atol=2)
    np.testing.assert_array_equal(edited[116, 88], source[116, 88])
    np.testing.assert_array_equal(edited[116, 152], source[116, 152])
