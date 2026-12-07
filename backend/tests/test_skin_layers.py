"""Check float skin-layer results, masks, and per-person color references."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.models import (
    FaceEdit,
    FaceRetouchOverrides,
    PresetConfig,
    RetouchStrengths,
)
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.clothing import SemanticMatte, refine_semantic_matte
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import BodyPose, StaticBodyAnalyzer
from portrait_craft.retouch.skin_layers import apply_neutral_gray


def test_neutral_gray_reduces_midtone_patch_without_smoothing_texture() -> None:
    yy, xx = np.mgrid[-128:128, -128:128].astype(np.float32)
    microtexture = ((xx % 2) * 2 - 1) * 0.006
    patch = -0.085 * np.exp(-(xx**2 + yy**2) / 320)
    light = 0.53 + 0.0004 * yy + patch + microtexture
    rgb = light[..., None] + np.array([0.13, 0.02, -0.09], dtype=np.float32)
    skin = np.where((xx / 102) ** 2 + (yy / 118) ** 2 < 1, 255, 0).astype(np.uint8)
    skin[73:86, 95:160] = 0
    before = rgb.copy()

    rendered = apply_neutral_gray(rgb, skin, strength=1.0)
    assert rendered[128, 128, 1] > rgb[128, 128, 1] + 0.010
    assert np.array_equal(rendered[skin == 0], before[skin == 0])
    assert np.array_equal(rgb, before)
    np.testing.assert_allclose(
        rendered[:, :, 0] - rendered[:, :, 1], rgb[:, :, 0] - rgb[:, :, 1], atol=1e-7,
    )
    fine_before = rgb[133, 129, 1] - rgb[133, 128, 1]
    fine_after = rendered[133, 129, 1] - rendered[133, 128, 1]
    assert abs(fine_after / fine_before - 1.0) < 0.07


def test_exposed_skin_matte_keeps_clothing_hair_and_low_confidence_unselected() -> None:
    labels = np.zeros((32, 40), dtype=np.uint8)
    labels[:, 8:16] = 2
    labels[:, 16:24] = 4
    labels[:, 24:32] = 1
    labels[:, 32:] = 2
    probabilities = np.eye(6, dtype=np.float32)[labels].transpose(2, 0, 1).copy()
    probabilities[2, :, 32:] = 0.44
    source = np.full((32, 40, 3), 140, dtype=np.uint8)
    masks = refine_semantic_matte(source, probabilities, labels,
                                 output_size=(120, 96), include_body_skin=True)

    assert masks.body_skin is not None
    assert np.all(masks.body_skin[12:-12, 31:42] > 0.9)
    assert not np.any(masks.body_skin[:, :24])
    assert not np.any(masks.body_skin[:, 48:])
    assert np.any(masks.clothing[:, 49:70] >= 0.35)


class _Faces(FaceAnalyzer):
    name = "skin-layer-fixture"

    def __init__(self, faces: list[AnalyzedFace]) -> None:
        self.faces = faces

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return self.faces


class _BodySkin:
    available = True

    def __init__(self, mask: np.ndarray) -> None:
        self.mask = mask

    def matte(self, image: np.ndarray, *, include_body_skin: bool = False) -> SemanticMatte:
        assert include_body_skin
        assert image.shape[:2] == self.mask.shape
        return SemanticMatte(np.zeros_like(self.mask), np.ones_like(self.mask), 0.0, self.mask)


def test_precision_provider_matches_each_body_to_its_own_face_and_honors_local_zero() -> None:
    shape = (200, 320)
    channels = np.broadcast_to(np.array([0.44, 0.50, 0.50], dtype=np.float32), (*shape, 3)).copy()
    faces, poses = [], []
    skin = np.zeros(shape, dtype=np.float32)
    for index, center in enumerate((80, 240)):
        roi = np.s_[20:56, center - 17:center + 18]
        exposed = np.s_[75:165, center - 30:center - 12]
        face_mask = np.zeros(shape, dtype=np.uint8)
        face_mask[roi] = 255
        person = np.zeros(shape, dtype=np.float32)
        person[14:185, center - 48:center + 49] = 1
        landmarks = np.broadcast_to(np.array([center, 36], dtype=np.float32), (468, 2)).copy()
        pose_points = np.broadcast_to(np.array([center, 36, 1], dtype=np.float32), (33, 3)).copy()
        pose_points[11, 0] -= 29
        pose_points[12, 0] += 29
        faces.append(AnalyzedFace(landmarks, face_mask, (center - 17, 20, center + 18, 56)))
        poses.append(BodyPose(pose_points, person, (center - 48, 14, center + 49, 185)))
        channels[roi][..., 1:] = (0.58, 0.46) if index == 0 else (0.52, 0.51)
        channels[exposed][..., 1:] = (0.52, 0.48) if index == 0 else (0.60, 0.46)
        skin[exposed] = 1
    rgb = cv2.cvtColor(channels, cv2.COLOR_YCrCb2RGB)
    image = WorkingImage(rgb)
    provider = LocalComputeProvider(
        face_analyzer=_Faces(faces), body_analyzer=StaticBodyAnalyzer(poses),
        clothing_segmenter=_BodySkin(skin),
    )
    preset = PresetConfig(
        name="test", display_name="Test", description="", strengths=RetouchStrengths(
            skin_smoothing=0, blemish_removal=0, under_eye_cleanup=0, dodge_burn=0,
            warmth_shift=0, shadow_lift=0, highlight_recovery=0, body_skin_tone=0.9,
        ),
    )
    summary = provider.inspect_image(Image.fromarray(np.rint(rgb * 255).astype(np.uint8)))
    after, layers = provider.retouch_precision(image, preset, summary)
    layer = next(layer for layer in layers if layer.kind == "body_skin_tone")
    assert layer.visible and "2 person(s)" in layer.notes
    converted = cv2.cvtColor(after.rgb, cv2.COLOR_RGB2YCrCb)

    assert converted[105, 56, 1] > channels[105, 56, 1] + 0.022
    assert converted[105, 216, 1] < channels[105, 216, 1] - 0.022
    original_luma = cv2.cvtColor(image.rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    np.testing.assert_allclose(converted[:, :, 0], original_luma, atol=2e-6)
    assert np.array_equal(after.rgb[skin == 0], image.rgb[skin == 0])
    assert np.any(np.abs(after.rgb[skin > 0] * 255 - np.rint(after.rgb[skin > 0] * 255)) > 1e-3)

    local_zero = preset.model_copy(update={
        "face_edits": [FaceEdit(face_index=1, overrides=FaceRetouchOverrides(body_skin_tone=0))],
    })
    one_person, _ = provider.retouch_precision(image, local_zero, summary)
    np.testing.assert_array_equal(one_person.rgb[:, 160:], image.rgb[:, 160:])
    np.testing.assert_array_equal(one_person.rgb[:, :160], after.rgb[:, :160])


def test_match_body_skin_tones_scales_native_poses_override_above_1024px() -> None:
    full_h, full_w = 1152, 1408
    channels = np.broadcast_to(np.array([0.46, 0.50, 0.50], dtype=np.float32), (full_h, full_w, 3)).copy()
    face_mask = np.zeros((full_h, full_w), dtype=np.uint8)
    face_mask[160:320, 620:780] = 255
    channels[160:320, 620:780, 1:] = (0.58, 0.45)
    # Exposed shoulder/arm below the face inside the bottom-right ROI crop
    channels[560:920, 600:860, 1:] = (0.51, 0.50)

    landmarks = np.broadcast_to(np.array([700.0, 240.0], dtype=np.float32), (468, 2)).copy()
    face = AnalyzedFace(landmarks=landmarks, skin_mask=face_mask, bounds=(620, 160, 780, 320))
    pose_points = np.broadcast_to(np.array([700.0, 240.0, 1.0], dtype=np.float32), (33, 3)).copy()
    pose_points[11, :2] = (540.0, 420.0)
    pose_points[12, :2] = (860.0, 420.0)
    pose_matte = np.zeros((full_h, full_w), dtype=np.float32)
    pose_matte[120:1040, 460:960] = 1.0
    native_pose = BodyPose(landmarks=pose_points, segmentation=pose_matte, bounds=(460, 120, 960, 1040))

    # Small semantic matte matching _bounded_size((1152, 1408, 3), 1024) -> (1024, 838)
    small_h, small_w = 838, 1024
    small_skin = np.zeros((small_h, small_w), dtype=np.float32)
    sy0, sy1 = round(560 * small_h / full_h), round(920 * small_h / full_h)
    sx0, sx1 = round(600 * small_w / full_w), round(860 * small_w / full_w)
    small_skin[sy0:sy1, sx0:sx1] = 1.0

    rgb = cv2.cvtColor(channels, cv2.COLOR_YCrCb2RGB)
    source_u8 = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    provider = LocalComputeProvider(
        face_analyzer=_Faces([face]),
        body_analyzer=StaticBodyAnalyzer([]),
        clothing_segmenter=_BodySkin(small_skin),
    )
    preset = PresetConfig(
        name="test-body-scale",
        display_name="Test Body Scale",
        description="",
        strengths=RetouchStrengths(
            skin_smoothing=0,
            blemish_removal=0,
            under_eye_cleanup=0,
            dodge_burn=0,
            warmth_shift=0,
            shadow_lift=0,
            highlight_recovery=0,
            body_skin_tone=0.9,
        ),
    )
    summary = provider.inspect_image(Image.fromarray(source_u8))
    roi_box = (520, 500, 940, 980)
    roi_rendered, layers = provider.retouch_precision(
        WorkingImage(rgb),
        preset,
        summary,
        faces=[face],
        roi_bounds=roi_box,
        source_view=Image.fromarray(source_u8),
        bodies=[native_pose],
        body_skin_override=small_skin,
    )
    layer = next(item for item in layers if item.kind == "body_skin_tone")
    assert layer.visible and "1 person(s)" in layer.notes
    assert roi_rendered.rgb.shape[:2] == (roi_box[3] - roi_box[1], roi_box[2] - roi_box[0])
    # Exposed arm pixel inside ROI shifted toward warmer face Cr chroma without mutating cached pose
    roi_ycrcb = cv2.cvtColor(roi_rendered.rgb, cv2.COLOR_RGB2YCrCb)
    assert roi_ycrcb[700 - 500, 720 - 520, 1] > channels[700, 720, 1] + 0.015
    assert native_pose.segmentation is not None and native_pose.segmentation.shape == (full_h, full_w)
    assert float(native_pose.landmarks[0, 0]) == 700.0

