"""Pose-driven body editing tests with measured silhouettes and protected pixels."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from portrait_craft.core.models import FaceEdit, FaceRetouchOverrides, RetouchStrengths
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.body import (
    apply_body_geometry,
    apply_body_retouch,
    apply_body_skin,
    apply_underarm_cleanup,
    build_body_skin_mask,
)
from portrait_craft.retouch.clothing import apply_clothing_dewrinkle
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import (
    FACE_OVAL,
    AnalyzedFace,
    FaceAnalyzer,
    LandmarkSkinMaskBuilder,
    MediaPipeFaceAnalyzer,
)
from portrait_craft.retouch.pose import (
    POSE_MODEL_PATH,
    BodyAnalyzer,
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


def test_underarm_cleanup_softens_dark_shadow_without_touching_background_lines_or_garment() -> None:
    pose = _pose(offset_x=0.0, canvas_width=320)
    # Raise left arm like a selfie pose.
    pose.landmarks[13] = (88.0, 108.0, 1.0)
    pose.landmarks[15] = (72.0, 72.0, 1.0)
    pose.segmentation[90:155, 80:135] = 1.0

    image = np.full((640, 320, 3), (220, 224, 230), dtype=np.uint8)
    # Crisp vertical door-frame line right next to the underarm silhouette (background).
    cv2.line(image, (72, 20), (72, 300), (45, 50, 60), 2)
    # Healthy skin on shoulder/upper arm & torso skin near underarm.
    image[pose.segmentation > 0.5] = (202, 152, 126)
    # Deep dark underarm shadow pocket around shoulder-armpit crease.
    cv2.ellipse(image, (118, 145), (14, 18), 15, 0, 360, (112, 82, 70), -1)
    # Black vest / garment collar covering chest right next to armpit.
    clothing_matte = np.zeros((640, 320), dtype=np.float32)
    clothing_matte[135:260, 128:198] = 1.0
    image[135:260, 128:198] = (26, 26, 30)

    edited, changed = apply_underarm_cleanup(
        image,
        pose,
        strength=0.85,
        clothing_matte=clothing_matte,
    )
    assert changed is True
    # Underarm shadow lifted and evened toward surrounding skin.
    assert float(edited[140:152, 112:123].mean()) > float(image[140:152, 112:123].mean()) + 8.0
    # Background straight line & black vest pixels remain 100% untouched.
    np.testing.assert_array_equal(edited[20:300, 70:76], image[20:300, 70:76])
    np.testing.assert_array_equal(edited[145:220, 138:190], image[145:220, 138:190])


def test_clothing_dewrinkle_softens_creases_and_preserves_sharp_prints_and_buttons() -> None:
    image = np.full((320, 420, 3), (120, 130, 145), dtype=np.uint8)
    clothing_matte = np.zeros((320, 420), dtype=np.float32)

    # Left white shirt with soft mid-frequency creases and a sharp black hand-drawn heart print.
    clothing_matte[40:280, 30:195] = 1.0
    image[40:280, 30:195] = (232, 232, 230)
    xx = np.arange(30, 195, dtype=np.float32)[None, :]
    crease = (14.0 * np.sin((xx - 30.0) * 0.16)).astype(np.float32)
    shirt_l = np.clip(232.0 + crease, 180, 250)
    image[55:260, 30:195] = np.repeat(shirt_l[:, :, None], 3, axis=2).astype(np.uint8)
    # Sharp black drawn heart outline inside white shirt.
    heart_pts = np.array([[95, 135], [112, 120], [128, 135], [112, 162]], dtype=np.int32)
    heart_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.polylines(heart_mask, [heart_pts], True, 255, 3)
    cv2.polylines(image, [heart_pts], True, (22, 22, 25), 3)

    # Right black vest with subtle creases and a vivid orange button.
    clothing_matte[40:280, 225:390] = 1.0
    image[40:280, 225:390] = (34, 34, 38)
    vest_x = np.arange(225, 390, dtype=np.float32)[None, :]
    vest_crease = np.clip(38.0 + 10.0 * np.sin((vest_x - 225.0) * 0.18), 18, 62)
    image[55:260, 225:390] = np.repeat(vest_crease[:, :, None], 3, axis=2).astype(np.uint8)
    button_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.circle(button_mask, (305, 150), 9, 255, -1)
    cv2.circle(image, (305, 150), 9, (242, 125, 35), -1)

    edited = apply_clothing_dewrinkle(image, clothing_matte, strength=0.85)

    # Mid-frequency crease variance on plain shirt area drops cleanly.
    plain_shirt = (slice(190, 240), slice(45, 175))
    assert float(np.std(edited[plain_shirt].astype(float))) < float(
        np.std(image[plain_shirt].astype(float))
    ) * 0.78
    # Crisp black heart print & vivid orange button stay 100% sharp and unblurred.
    np.testing.assert_array_equal(edited[heart_mask > 0], image[heart_mask > 0])
    np.testing.assert_array_equal(edited[button_mask > 0], image[button_mask > 0])
    # Adjacent white shirt around the black heart has no dark halo bleed.
    halo_ring = (cv2.dilate(heart_mask, np.ones((9, 9), np.uint8)) > 0) & (
        cv2.dilate(heart_mask, np.ones((3, 3), np.uint8)) == 0
    )
    assert abs(float(edited[halo_ring].mean()) - float(image[halo_ring].mean())) < 4.5
    # Background remains untouched.
    np.testing.assert_array_equal(edited[:35], image[:35])


def test_presets_configure_underarm_and_clothing_dewrinkle_safely() -> None:
    commercial = get_preset("commercial_portrait")
    assert commercial.strengths.underarm_cleanup > 0.0
    assert commercial.strengths.clothing_dewrinkle > 0.0
    assert commercial.adjustments.facial_details.outer_flyaway_removal.enabled is True
    for conservative_name in ("natural_portrait", "child_safe"):
        preset = get_preset(conservative_name)
        assert preset.strengths.underarm_cleanup == 0.0
        assert preset.strengths.clothing_dewrinkle == 0.0


def test_engine_resolves_bodies_for_per_face_clothing_dewrinkle_when_body_skin_disabled() -> None:
    image = np.full((340, 520, 3), (45, 55, 70), dtype=np.uint8)
    left_pose = _pose(-20, 520)  # centered near x=140
    right_pose = _pose(220, 520)  # centered near x=380
    # Restrict segmentations/creases cleanly within 340px canvas height.
    left_pose.segmentation = np.zeros((340, 520), dtype=np.float32)
    right_pose.segmentation = np.zeros((340, 520), dtype=np.float32)
    left_pose.segmentation[35:320, 60:220] = 1.0
    right_pose.segmentation[35:320, 300:460] = 1.0

    clothing_matte = np.zeros((340, 520), dtype=np.float32)
    clothing_matte[125:290, 95:185] = 1.0
    clothing_matte[125:290, 335:425] = 1.0
    xx = np.arange(520, dtype=np.float32)[None, :]
    shirt_l = np.clip(226.0 + 14.0 * np.sin(xx * 0.16), 175, 250)
    shirt_rgb = np.repeat(shirt_l[:, :, None], 3, axis=2)
    shirt_full = np.broadcast_to(shirt_rgb, image.shape).astype(np.uint8)
    image[clothing_matte > 0.5] = shirt_full[clothing_matte > 0.5]

    def _make_face(cx: float, cy: float) -> AnalyzedFace:
        lm = np.tile(np.array([cx, cy], dtype=np.float32), (478, 1))
        angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
        lm[list(FACE_OVAL), 0] = cx + np.cos(angles) * 28.0
        lm[list(FACE_OVAL), 1] = cy + np.sin(angles) * 34.0
        return LandmarkSkinMaskBuilder().build(image.shape, lm)

    face_l = _make_face(140.0, 65.0)
    face_r = _make_face(380.0, 65.0)

    class _MockFace(FaceAnalyzer):
        name = "mock-face"

        def analyze(self, img: np.ndarray) -> list[AnalyzedFace]:
            return [face_l, face_r]

    class _MockBody(BodyAnalyzer):
        name = "mock-body"

        def analyze(self, img: np.ndarray) -> list[BodyPose]:
            return [left_pose, right_pose]

    preset = get_preset("natural_portrait").model_copy(
        update={
            "strengths": _strengths(clothing_dewrinkle=0.0, allow_body_reshape=False),
            "face_edits": [
                FaceEdit(face_index=0, overrides=FaceRetouchOverrides(clothing_dewrinkle=0.88)),
            ],
        }
    )
    engine = LocalRetouchEngine(face_analyzer=_MockFace(), body_analyzer=_MockBody())
    summary = engine.summarize([face_l, face_r], image.shape, provider="test")
    result = engine.retouch(
        Image.fromarray(image),
        preset,
        summary,
        faces=[face_l, face_r],
        bodies=None,
        clothing_matte=clothing_matte,
    )
    edited = np.asarray(result.image)

    left_patch = (slice(150, 260), slice(105, 175))
    right_patch = (slice(150, 260), slice(345, 415))
    assert float(np.std(edited[left_patch].astype(float))) < float(
        np.std(image[left_patch].astype(float))
    ) * 0.85
    np.testing.assert_array_equal(edited[right_patch], image[right_patch])


async def test_preview_keeps_pre_retouch_clothing_mask_separate_from_post_warp_mask(
    tmp_path: Path,
) -> None:
    from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings
    from portrait_craft.retouch.clothing import SemanticMatte
    from portrait_craft.runtime import create_container

    img_dir = tmp_path / "in"
    img_dir.mkdir()
    canvas = np.full((640, 320, 3), (40, 48, 60), dtype=np.uint8)
    xx = np.arange(100, 220, dtype=np.float32)[None, :]
    garment_l = np.clip(210.0 + 14.0 * np.sin((xx - 100.0) * 0.2), 170, 248)
    canvas[130:275, 100:220] = np.repeat(garment_l[:, :, None], 3, axis=2).astype(np.uint8)
    photo = img_dir / "dress.png"
    Image.fromarray(canvas).save(photo)

    calls: list[np.ndarray] = []

    class _StubClothingSegmenter:
        available = True

        def matte(self, array: np.ndarray, *, include_body_skin: bool = False) -> SemanticMatte:
            calls.append(array.copy())
            mask = np.zeros(array.shape[:2], dtype=np.float32)
            mask[130:275, 100:220] = 1.0
            return SemanticMatte(
                clothing=mask,
                person=mask,
                clothing_coverage=0.25,
                body_skin=np.zeros_like(mask) if include_body_skin else None,
            )

    class _MockFace(FaceAnalyzer):
        name = "mock-warp-face"

        def analyze(self, img: np.ndarray) -> list[AnalyzedFace]:
            return []

    class _MockBody(BodyAnalyzer):
        name = "mock-warp-body"

        def analyze(self, img: np.ndarray) -> list[BodyPose]:
            return [_pose(0, 320)]

    container = create_container(read_roots=[img_dir])
    container.local_compute.engine.face_analyzer = _MockFace()
    container.local_compute.engine.body_analyzer = _MockBody()
    container.local_compute.clothing_segmenter = _StubClothingSegmenter()

    preset = get_preset("commercial_portrait").model_copy(
        update={
            "strengths": _strengths(
                clothing_dewrinkle=0.5,
                waist_slim=0.85,
                allow_body_reshape=True,
            ),
            "adjustments": EditSettings(clothing=ColorAdjustments(exposure=0.35)),
        }
    )
    await container.pipeline.render_preview_details(str(photo), preset)
    # 1st call: pre-retouch unwarped source matte; 2nd call: post-warp adjustment matte.
    assert len(calls) == 2
    assert not np.array_equal(calls[0], calls[1])
    entry = await container.pipeline._get_or_build_preview_entry(photo)
    assert entry.pre_clothing_matte is not None
    assert entry.clothing_matte is not None
    assert entry.pre_clothing_matte is not entry.clothing_matte


async def test_fullres_roi_preview_uses_unwarped_pre_retouch_mattes(
    tmp_path: Path,
) -> None:
    from portrait_craft.core.edit_settings import (
        ColorAdjustments,
        EditSettings,
        FacialDetailModule,
        FacialDetailSettings,
    )
    from portrait_craft.core.models import PreviewCropRect
    from portrait_craft.retouch.clothing import SemanticMatte
    from portrait_craft.runtime import create_container

    img_dir = tmp_path / "in"
    img_dir.mkdir()
    canvas = np.full((640, 320, 3), (40, 48, 60), dtype=np.uint8)
    xx = np.arange(100, 220, dtype=np.float32)[None, :]
    garment_l = np.clip(210.0 + 14.0 * np.sin((xx - 100.0) * 0.2), 170, 248)
    canvas[130:275, 100:220] = np.repeat(garment_l[:, :, None], 3, axis=2).astype(np.uint8)
    photo = img_dir / "dress_roi.png"
    Image.fromarray(canvas).save(photo)

    subject_calls: list[np.ndarray] = []
    clothing_calls: list[np.ndarray] = []

    class _StubSubjectMasker:
        available = True

        def matte(self, array: np.ndarray) -> np.ndarray:
            subject_calls.append(array.copy())
            mask = np.zeros(array.shape[:2], dtype=np.float32)
            mask[40:560, 80:240] = 1.0
            return mask

    class _StubClothingSegmenter:
        available = True

        def matte(self, array: np.ndarray, *, include_body_skin: bool = False) -> SemanticMatte:
            clothing_calls.append(array.copy())
            mask = np.zeros(array.shape[:2], dtype=np.float32)
            mask[130:275, 100:220] = 1.0
            return SemanticMatte(
                clothing=mask,
                person=mask,
                clothing_coverage=0.25,
                body_skin=np.zeros_like(mask) if include_body_skin else None,
            )

    class _MockFace(FaceAnalyzer):
        name = "mock-roi-warp-face"

        def analyze(self, img: np.ndarray) -> list[AnalyzedFace]:
            return []

    class _MockBody(BodyAnalyzer):
        name = "mock-roi-warp-body"

        def analyze(self, img: np.ndarray) -> list[BodyPose]:
            return [_pose(0, 320)]

    container = create_container(read_roots=[img_dir])
    container.local_compute.engine.face_analyzer = _MockFace()
    container.local_compute.engine.body_analyzer = _MockBody()
    container.local_compute.subject_masker = _StubSubjectMasker()
    container.local_compute.clothing_segmenter = _StubClothingSegmenter()

    preset = get_preset("commercial_portrait").model_copy(
        update={
            "look": "vivid",
            "strengths": _strengths(
                clothing_dewrinkle=0.5,
                underarm_cleanup=0.5,
                waist_slim=0.85,
                allow_body_reshape=True,
            ),
            "adjustments": EditSettings(
                clothing=ColorAdjustments(exposure=0.35),
                facial_details=FacialDetailSettings(
                    flyaway_removal=FacialDetailModule(enabled=True, strength=0.6),
                    outer_flyaway_removal=FacialDetailModule(enabled=True, strength=0.8),
                ),
            ),
        }
    )
    await container.pipeline.render_preview_details(
        str(photo),
        preset,
        crop_rect=PreviewCropRect(x=0.1, y=0.1, width=0.8, height=0.8),
        full_resolution_roi=True,
    )
    # 1st call on each: unwarped source matte for retouching; 2nd call: post-warp matte for grading/adjustments.
    assert len(subject_calls) == 2
    assert len(clothing_calls) == 2
    np.testing.assert_array_equal(subject_calls[0], canvas)
    np.testing.assert_array_equal(clothing_calls[0], canvas)
    assert not np.array_equal(subject_calls[0], subject_calls[1])
    assert not np.array_equal(clothing_calls[0], clothing_calls[1])

    entry = await container.pipeline._get_or_build_fullres_entry(photo)
    assert entry.pre_subject_matte is not None
    assert entry.subject_matte is not None
    assert entry.pre_subject_matte is not entry.subject_matte
    assert entry.pre_clothing_matte is not None
    assert entry.clothing_matte is not None
    assert entry.pre_clothing_matte is not entry.clothing_matte

    second_preset = preset.model_copy(
        update={
            "strengths": _strengths(
                clothing_dewrinkle=0.5,
                underarm_cleanup=0.5,
                waist_slim=0.45,
                allow_body_reshape=True,
            ),
        }
    )
    await container.pipeline.render_preview_details(
        str(photo),
        second_preset,
        crop_rect=PreviewCropRect(x=0.1, y=0.1, width=0.8, height=0.8),
        full_resolution_roi=True,
    )
    # Changing geometry strength reuses cached pre_* source mattes while recomputing post-warp mattes.
    assert len(subject_calls) == 3
    assert len(clothing_calls) == 3
    assert not np.array_equal(subject_calls[1], subject_calls[2])
    assert not np.array_equal(clothing_calls[1], clothing_calls[2])


async def test_export_and_engine_run_clothing_cleanup_before_body_geometry_without_skin_layers(
    tmp_path: Path,
) -> None:
    from portrait_craft.core.models import ComputeMode
    from portrait_craft.retouch.clothing import SemanticMatte
    from portrait_craft.runtime import create_container

    img_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    img_dir.mkdir()
    canvas = np.full((640, 320, 3), (40, 48, 60), dtype=np.uint8)
    xx = np.arange(105, 215, dtype=np.float32)[None, :]
    garment_l = np.clip(210.0 + 16.0 * np.sin((xx - 105.0) * 0.22), 165, 248)
    canvas[135:275, 105:215] = np.repeat(garment_l[:, :, None], 3, axis=2).astype(np.uint8)
    photo = img_dir / "slim_dewrinkle.png"
    Image.fromarray(canvas).save(photo)

    clothing_matte = np.zeros((640, 320), dtype=np.float32)
    clothing_matte[135:275, 105:215] = 1.0
    pose = _pose(0, 320)

    class _StubClothingSegmenter:
        available = True

        def matte(self, array: np.ndarray, *, include_body_skin: bool = False) -> SemanticMatte:
            return SemanticMatte(
                clothing=clothing_matte.copy(),
                person=clothing_matte.copy(),
                clothing_coverage=0.25,
                body_skin=np.zeros_like(clothing_matte) if include_body_skin else None,
            )

    class _MockFace(FaceAnalyzer):
        name = "mock-dewrinkle-face"

        def analyze(self, img: np.ndarray) -> list[AnalyzedFace]:
            return []

    class _MockBody(BodyAnalyzer):
        name = "mock-dewrinkle-body"

        def analyze(self, img: np.ndarray) -> list[BodyPose]:
            return [pose]

    from portrait_craft.core.edit_settings import EditSettings

    preset = get_preset("commercial_portrait").model_copy(
        update={
            "look": "natural",
            "child_safe": False,
            "export_format": "png",
            "strengths": _strengths(
                neutral_gray=0.0,
                body_skin_tone=0.0,
                body_skin_smoothing=0.0,
                body_skin_evenness=0.0,
                underarm_cleanup=0.0,
                clothing_dewrinkle=0.82,
                waist_slim=0.95,
                allow_body_reshape=True,
            ),
            "adjustments": EditSettings(),
        }
    )

    # Expected: dewrinkle strictly on unwarped garment + unwarped matte, then body geometry warp.
    step_dewrinkled = apply_clothing_dewrinkle(canvas.copy(), clothing_matte, 0.82)
    expected_after = apply_body_geometry(step_dewrinkled, pose, preset.strengths)

    # Anti-regression control (old wrong order): body geometry warp first, then dewrinkle with unwarped mask.
    wrong_warped_first = apply_body_geometry(canvas.copy(), pose, preset.strengths)
    wrong_order_after = apply_clothing_dewrinkle(wrong_warped_first, clothing_matte, 0.82)
    assert not np.array_equal(expected_after, wrong_order_after)

    engine = LocalRetouchEngine(face_analyzer=_MockFace(), body_analyzer=_MockBody())
    summary = engine.summarize([], canvas.shape, provider="test", bodies=[pose])
    direct_result = engine.retouch(
        Image.fromarray(canvas),
        preset,
        summary,
        faces=[],
        bodies=[pose],
        apply_geometry=True,
        clothing_matte=clothing_matte,
    )
    np.testing.assert_array_equal(np.asarray(direct_result.image), expected_after)

    container = create_container(read_roots=[img_dir], write_roots=[out_dir])
    container.local_compute.engine.face_analyzer = _MockFace()
    container.local_compute.engine.body_analyzer = _MockBody()
    container.local_compute.clothing_segmenter = _StubClothingSegmenter()
    export_res = await container.pipeline.process_image(
        photo,
        out_dir,
        preset.model_copy(update={"create_psd": False, "create_proof": False}),
        ComputeMode.LOCAL,
    )
    exported = np.asarray(Image.open(export_res.output_export_path))
    # Native float32 geometry remap avoids 8-bit quantization; differs from uint8 reference by at most 1 LSB.
    np.testing.assert_allclose(exported.astype(np.int16), expected_after.astype(np.int16), atol=1)
    err_expected = float(np.mean(np.abs(exported.astype(np.float32) - expected_after.astype(np.float32))))
    err_wrong = float(np.mean(np.abs(exported.astype(np.float32) - wrong_order_after.astype(np.float32))))
    assert err_expected < 0.002
    assert err_wrong > err_expected * 20.0
