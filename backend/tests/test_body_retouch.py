"""Pose-driven body editing tests with measured silhouettes and protected pixels."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from portrait_craft.core.models import FaceRetouchOverrides, RetouchStrengths
from portrait_craft.retouch.body import (
    apply_body_geometry,
    apply_body_retouch,
    apply_body_skin,
    build_body_skin_mask,
)
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer, MediaPipeFaceAnalyzer
from portrait_craft.retouch.pose import (
    POSE_MODEL_PATH,
    BodyPose,
    MediaPipeBodyAnalyzer,
    associate_bodies_to_faces,
)


def _pose(offset_x: float = 0.0, canvas_width: int = 320) -> BodyPose:
    points = np.tile(np.array([160.0, 300.0, 1.0], dtype=np.float32), (33, 1))
    joints = {
        0: (160, 65),
        7: (145, 65),
        8: (175, 65),
        11: (130, 130),
        12: (190, 130),
        13: (105, 220),
        14: (215, 220),
        15: (95, 315),
        16: (225, 315),
        23: (135, 280),
        24: (185, 280),
        25: (125, 410),
        26: (195, 410),
        27: (120, 550),
        28: (200, 550),
        29: (118, 562),
        30: (202, 562),
        31: (115, 565),
        32: (205, 565),
    }
    for index, (x, y) in joints.items():
        points[index] = (x + offset_x, y, 1.0)
    matte = np.zeros((640, canvas_width, 3), dtype=np.uint8)
    segmentation = np.zeros((640, canvas_width), dtype=np.float32)
    offset = round(offset_x)
    cv2.circle(matte, (160 + offset, 65), 30, (255, 255, 255), -1)
    cv2.rectangle(matte, (145 + offset, 90), (175 + offset, 145), (255, 255, 255), -1)
    torso = np.array([
        [120 + offset, 120],
        [200 + offset, 120],
        [195 + offset, 280],
        [125 + offset, 280],
    ], dtype=np.int32)
    cv2.fillPoly(matte, [torso], (255, 255, 255))
    for chain in ((11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28)):
        for start, end in zip(chain, chain[1:], strict=False):
            cv2.line(
                matte,
                tuple(np.rint(points[start, :2]).astype(int)),
                tuple(np.rint(points[end, :2]).astype(int)),
                (255, 255, 255),
                24,
            )
    segmentation[:] = matte[:, :, 0].astype(np.float32) / 255.0
    return BodyPose(points, segmentation, (70 + offset, 20, 250 + offset, 580))


def _strengths(**updates: float | bool) -> RetouchStrengths:
    defaults: dict[str, float | bool] = {
        "skin_smoothing": 0.0,
        "blemish_removal": 0.0,
        "under_eye_cleanup": 0.0,
        "dodge_burn": 0.0,
        "warmth_shift": 0.0,
        "shadow_lift": 0.0,
        "highlight_recovery": 0.0,
        "allow_body_reshape": True,
    }
    return RetouchStrengths(**(defaults | updates))


def _width(image: np.ndarray, y: int, columns: slice = slice(None)) -> int:
    return int(np.count_nonzero(image[y, columns, 0] > 200))


@pytest.mark.parametrize(
    ("field", "value", "row", "grows"),
    [
        ("head_scale", -1.0, 60, False),
        ("shoulder_width", 1.0, 125, True),
        ("waist_slim", 1.0, 220, False),
        ("hip_width", 1.0, 275, True),
        ("leg_slim", 1.0, 470, False),
    ],
)
def test_body_geometry_direction_and_bounded_background(
    field: str,
    value: float,
    row: int,
    grows: bool,
) -> None:
    source = (_pose().segmentation * 255).astype(np.uint8)
    image = cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
    edited = apply_body_geometry(image, _pose(), _strengths(**{field: value}))
    columns = slice(115, 205) if field in {"waist_slim", "hip_width"} else slice(None)
    after = _width(edited, row, columns)
    before = _width(image, row, columns)
    assert after > 0
    assert after > before if grows else after < before
    np.testing.assert_array_equal(edited[:15], image[:15])
    np.testing.assert_array_equal(edited[600:], image[600:])


def test_arm_slimming_narrows_both_arms_without_changing_head() -> None:
    source = (_pose().segmentation * 255).astype(np.uint8)
    image = cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
    edited = apply_body_geometry(image, _pose(), _strengths(arm_slim=1.0))
    for columns in (slice(90, 125), slice(195, 230)):
        before = np.count_nonzero(image[150:230, columns, 0] > 200)
        after = np.count_nonzero(edited[150:230, columns, 0] > 200)
        assert 0 < after < before
    np.testing.assert_array_equal(edited[:85], image[:85])


def test_leg_length_moves_knee_up_while_preserving_head_and_ankle() -> None:
    image = np.zeros((640, 320, 3), dtype=np.uint8)
    pose = _pose()
    image[:] = (20, 30, 40)
    mask = pose.segmentation > 0.5
    image[mask] = (220, 220, 220)
    cv2.circle(image, (125, 410), 6, (255, 0, 0), -1)
    edited = apply_body_geometry(image, pose, _strengths(leg_length=1.0))
    y, x = np.where((edited[:, :, 0] > 180) & (edited[:, :, 1] < 60))
    assert len(y) > 0
    assert float(np.mean(y)) < 405
    np.testing.assert_array_equal(edited[550], image[550])
    np.testing.assert_array_equal(edited[:100], image[:100])


def test_leg_length_skips_unreliable_horizontal_pose() -> None:
    image = cv2.cvtColor((_pose().segmentation * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    pose = _pose()
    pose.landmarks[27] = (20, 290, 1.0)
    pose.landmarks[28] = (300, 290, 1.0)
    edited = apply_body_geometry(image, pose, _strengths(leg_length=1.0))
    np.testing.assert_array_equal(edited, image)


def test_body_geometry_requires_explicit_permission_and_pose_matte() -> None:
    image = cv2.cvtColor((_pose().segmentation * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    strengths = _strengths(waist_slim=1.0, allow_body_reshape=False)
    np.testing.assert_array_equal(apply_body_geometry(image, _pose(), strengths), image)
    pose = _pose()
    pose.segmentation = None
    strengths.allow_body_reshape = True
    np.testing.assert_array_equal(apply_body_geometry(image, pose, strengths), image)


def test_body_skin_is_limb_and_chroma_gated() -> None:
    rng = np.random.default_rng(501)
    image = np.full((640, 320, 3), (30, 70, 110), dtype=np.uint8)
    image[135:220, 112:125] = (196, 146, 117)
    image[135:220, 112:125] = np.clip(
        image[135:220, 112:125].astype(float) + rng.normal(0, 12, (85, 13, 3)),
        0,
        255,
    ).astype(np.uint8)
    mask = build_body_skin_mask(image, _pose())
    assert mask[170, 117] > 100
    assert mask[170, 170] == 0
    edited, changed = apply_body_skin(image, _pose(), _strengths(body_skin_smoothing=0.8))
    assert changed
    assert float(np.std(edited[140:210, 114:123].astype(float))) < float(
        np.std(image[140:210, 114:123].astype(float))
    )
    np.testing.assert_array_equal(edited[mask == 0], image[mask == 0])


def test_body_skin_requires_anatomical_matte() -> None:
    image = np.full((640, 320, 3), (196, 146, 117), dtype=np.uint8)
    pose = _pose()
    pose.segmentation = None
    assert not np.any(build_body_skin_mask(image, pose))


def test_body_overrides_are_independent_per_matched_face() -> None:
    rng = np.random.default_rng(502)
    image = np.full((640, 640, 3), (30, 70, 110), dtype=np.uint8)
    left = _pose(-100, 640)
    right = _pose(100, 640)
    skin_patch = np.clip(
        np.full((640, 640, 3), (196.0, 146.0, 117.0), dtype=np.float32) + rng.normal(0.0, 10.0, (640, 640, 3)),
        0,
        255,
    ).astype(np.uint8)
    image[left.segmentation > 0.5] = skin_patch[left.segmentation > 0.5]
    image[right.segmentation > 0.5] = skin_patch[right.segmentation > 0.5]
    left_mask = build_body_skin_mask(image, left)
    right_mask = build_body_skin_mask(image, right)
    result = apply_body_retouch(
        image,
        [left, right],
        {0: 0, 1: 1},
        [],
        _strengths(body_skin_smoothing=0.8, allow_body_reshape=False),
        {1: FaceRetouchOverrides(body_skin_smoothing=0.0)},
        geometry_allowed=True,
    )
    assert result.skin_poses == 1
    assert np.any(result.image[left_mask > 220] != image[left_mask > 220])
    np.testing.assert_array_equal(result.image[right_mask > 0], image[right_mask > 0])


def test_body_face_association_is_left_to_right_and_pose_points_stay_internal() -> None:
    left, right = _pose(-100), _pose(100)
    faces = []
    for pose in (right, left):
        nose = pose.landmarks[0, :2]
        landmarks = np.tile(nose, (468, 1)).astype(np.float32)
        mask = np.zeros(pose.segmentation.shape, dtype=np.uint8)
        x, y = np.rint(nose).astype(int)
        mask[y - 15 : y + 15, x - 15 : x + 15] = 255
        faces.append(AnalyzedFace(landmarks, mask, (x - 20, y - 20, x + 20, y + 20)))
    engine = LocalRetouchEngine()
    summary = engine.summarize(faces, (640, 320, 3), provider="test", bodies=[right, left])
    assert summary.bodies_detected == 2
    assert summary.body_face_indices == [0, 1]
    assert len(summary.body_landmark_points) == 2
    assert len(summary.body_landmark_points[0]) == 33
    assert len(summary.body_landmark_points[0][0]) == 3
    serialized = summary.model_dump()
    assert "body_landmark_points" not in serialized
    assert "landmark_points" not in serialized
    assert associate_bodies_to_faces([left, right], list(reversed(faces))) == {0: 0, 1: 1}


def test_child_safe_execution_never_applies_body_geometry() -> None:
    pose = _pose()
    image = np.full((640, 320, 3), (30, 70, 110), dtype=np.uint8)
    image[pose.segmentation > 0.5] = (196, 146, 117)
    strengths = _strengths(body_skin_smoothing=0.8, waist_slim=1.0)
    expected, changed = apply_body_skin(image, pose, strengths)
    assert changed
    result = apply_body_retouch(
        image,
        [pose],
        {},
        [],
        strengths,
        {},
        geometry_allowed=False,
    )
    assert result.skin_poses == 1
    assert result.reshaped_poses == 0
    np.testing.assert_array_equal(result.image, expected)


@pytest.mark.skipif(
    not POSE_MODEL_PATH.is_file(),
    reason="Optional MediaPipe Pose Landmarker binary is not downloaded locally.",
)
def test_mediapipe_body_model_loads_after_legacy_face_graph() -> None:
    face_analyzer = MediaPipeFaceAnalyzer(max_faces=1, detection_max_side=64)
    analyzer = MediaPipeBodyAnalyzer(max_poses=2, detection_max_side=64)
    try:
        blank = np.zeros((64, 64, 3), dtype=np.uint8)
        assert face_analyzer.analyze(blank) == []
        assert analyzer.analyze(blank) == []
    finally:
        analyzer.close()
        face_analyzer.close()


async def test_missing_pose_model_does_not_disable_non_body_retouching(tmp_path: Path) -> None:
    from portrait_craft.compute.local_provider import LocalComputeProvider

    class _NoFaces(FaceAnalyzer):
        name = "missing-pose-no-faces"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return []

    missing_model = tmp_path / "missing-pose.task"
    provider = LocalComputeProvider(
        face_analyzer=_NoFaces(),
        body_analyzer=MediaPipeBodyAnalyzer(model_path=missing_model),
    )
    health = await provider.healthcheck()
    assert health["status"] == "ready"
    assert health["body_pose_model"] is False
    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    summary = provider.inspect_image(Image.fromarray(blank))
    assert summary.bodies_detected == 0
    preset = get_preset_for_body_test().model_copy(
        update={"strengths": _strengths(body_skin_smoothing=0.5)}
    )
    with pytest.raises(FileNotFoundError, match="Body pose model is missing"):
        await provider.retouch_portrait(Image.fromarray(blank), preset, summary)


def get_preset_for_body_test():
    from portrait_craft.core.presets import get_preset

    return get_preset("natural_family")
