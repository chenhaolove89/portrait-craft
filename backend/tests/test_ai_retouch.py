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

from portrait_craft.core.models import FaceDetectionSummary
from portrait_craft.core.pipeline import build_facial_detail_proof
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.face import FACE_OVAL, LandmarkSkinMaskBuilder, MediaPipeFaceAnalyzer
from portrait_craft.retouch.lighting import apply_local_lighting
from portrait_craft.retouch.look import apply_vivid_face_light, apply_vivid_grade, vivid_skin_mask
from portrait_craft.retouch.skin import remove_blemishes, smooth_skin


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


def test_blemish_cleanup_can_be_disabled_completely() -> None:
    image = np.full((240, 240, 3), (198, 148, 118), dtype=np.uint8)
    cv2.circle(image, (82, 145), 2, (122, 78, 64), -1)

    result = remove_blemishes(image, _skin_mask(), strength=0.0, child_safe=True)

    assert result.candidate_count == 0
    assert not np.any(result.candidate_mask)
    np.testing.assert_array_equal(result.image, image)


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
