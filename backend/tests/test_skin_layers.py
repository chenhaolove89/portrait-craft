"""Check float skin-layer results, masks, and per-person color references."""

from __future__ import annotations

from collections import OrderedDict
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.models import (
    FaceEdit,
    FaceRetouchOverrides,
    PresetConfig,
    RetouchStrengths,
)
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch import skin_layers
from portrait_craft.retouch.clothing import SemanticMatte, refine_semantic_matte
from portrait_craft.retouch.engine import CachedFaceCrop
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import BodyPose, StaticBodyAnalyzer
from portrait_craft.retouch.skin_layers import apply_neutral_gray


def test_native_gray_cache_reuses_only_identical_layer_inputs_and_reblends_strength() -> None:
    rng = np.random.default_rng(777)
    rgb = rng.random((48, 61, 3), dtype=np.float32)
    skin = np.full(rgb.shape[:2], 255, np.uint8)
    normals = rng.random(rgb.shape, dtype=np.float32)
    cache = OrderedDict()
    weak = apply_neutral_gray(rgb, skin, 0.2, normals=normals)
    strong = apply_neutral_gray(rgb, skin, 0.8, normals=normals)
    assert not np.array_equal(weak, strong)
    with patch.object(skin_layers, "_without_directional_light", wraps=skin_layers._without_directional_light) as fit:
        def render() -> np.ndarray:
            return apply_neutral_gray(rgb, skin, 0.8, normals=normals, layer_cache=cache)

        first = apply_neutral_gray(rgb, skin, 0.2, normals=normals, layer_cache=cache)
        np.testing.assert_array_equal(first, weak)
        np.testing.assert_array_equal(render(), strong)
        assert fit.call_count == 1
        rgb[5, 15] *= 0.5
        render()
        skin[:10] = 0
        render()
        normals[11, 12] *= 0.1
        render()
        normals = None
        final = render()
        assert fit.call_count == 5
        assert len(cache) == 4
        np.testing.assert_array_equal(render(), final)
        assert fit.call_count == 5
    np.testing.assert_array_equal(final, apply_neutral_gray(rgb, skin, 0.8))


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


def test_neutral_gray_preserves_smooth_side_light_at_the_face_boundary() -> None:
    yy, xx = np.mgrid[:260, :260].astype(np.float32) / 259.0
    light = 0.26 + 0.36 * xx + 0.16 * yy
    rgb = light[..., None] + np.array([0.10, 0.02, -0.032], dtype=np.float32)
    mask = np.zeros(light.shape, dtype=np.uint8)
    cv2.ellipse(mask, (126, 134), (92, 107), 12, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 3.0)

    output = apply_neutral_gray(rgb, mask, strength=1.0)

    np.testing.assert_allclose(output, rgb, atol=1e-4)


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


def test_native_gray_roi_reuses_read_only_rgb_without_full_frame_conversions() -> None:
    provider = LocalComputeProvider(face_analyzer=_Faces([]), body_analyzer=StaticBodyAnalyzer())
    working = WorkingImage(np.random.default_rng(23).random((92, 195, 3), dtype=np.float32))
    view = working.to_image()
    rgb = np.asarray(view)
    assert not rgb.flags.writeable
    preset = PresetConfig(
        name="roi_gray", display_name="ROI", description="",
        strengths=RetouchStrengths(neutral_gray=0.5, body_skin_tone=0),
    )
    summary = provider.inspect_image(view)
    box = (40, 10, 95, 78)
    original_bytes = Image.Image.tobytes

    def crop_bytes(image: Image.Image, *args, **kwargs) -> bytes:
        assert image.size != view.size
        return original_bytes(image, *args, **kwargs)

    with patch.object(Image.Image, "tobytes", crop_bytes):
        roi, _ = provider.retouch_precision(
            working, preset, summary, faces=[], bodies=[], source_view=view,
            source_u8=rgb, roi_bounds=box,
        )
    np.testing.assert_array_equal(roi.rgb, working.rgb[10:78, 40:95])
    np.testing.assert_array_equal(rgb, np.asarray(view))
    with pytest.raises(ValueError, match="Cached RGB view"):
        provider.retouch_precision(working, preset, summary, source_view=view, source_u8=rgb[:-1])


def test_body_skin_tone_roi_offscreen_face_matches_full_retouch() -> None:
    full_h, full_w = 512, 320
    channels = np.broadcast_to(np.array([0.42, 0.50, 0.50], dtype=np.float32), (full_h, full_w, 3)).copy()
    # Warm darker face skin in upper half, completely above the lower-half body ROI
    face_mask = np.zeros((full_h, full_w), dtype=np.uint8)
    face_mask[48:168, 96:224] = 255
    channels[48:168, 96:224] = (0.44, 0.57, 0.45)
    # Dark exposed body skin exclusively in the lower half (y >= 320)
    skin = np.zeros((full_h, full_w), dtype=np.float32)
    skin[320:480, 90:230] = 1.0
    channels[320:480, 90:230] = (0.38, 0.52, 0.49)

    landmarks = np.broadcast_to(np.array([160.0, 108.0], dtype=np.float32), (468, 2)).copy()
    landmarks[33] = (130.0, 92.0)
    landmarks[263] = (190.0, 92.0)
    landmarks[1] = (160.0, 112.0)
    landmarks[10] = (160.0, 56.0)
    landmarks[152] = (160.0, 164.0)
    face = AnalyzedFace(landmarks=landmarks, skin_mask=face_mask, bounds=(96, 48, 224, 168))

    pose_points = np.broadcast_to(np.array([160.0, 112.0, 1.0], dtype=np.float32), (33, 3)).copy()
    pose_points[11, :2] = (96.0, 260.0)
    pose_points[12, :2] = (224.0, 260.0)
    pose_matte = np.zeros((full_h, full_w), dtype=np.float32)
    pose_matte[40:496, 60:260] = 1.0
    pose = BodyPose(landmarks=pose_points, segmentation=pose_matte, bounds=(60, 40, 260, 496))

    rgb = cv2.cvtColor(channels, cv2.COLOR_YCrCb2RGB)
    source_u8 = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    source_img = Image.fromarray(source_u8)
    provider = LocalComputeProvider(
        face_analyzer=_Faces([face]),
        body_analyzer=StaticBodyAnalyzer([pose]),
        clothing_segmenter=_BodySkin(skin),
    )
    summary = provider.inspect_image(source_img)

    preset = PresetConfig(
        name="commercial_offscreen_ref",
        display_name="Commercial Offscreen Ref",
        description="",
        child_safe=False,
        strengths=RetouchStrengths(
            skin_smoothing=0.0,
            blemish_removal=0.0,
            under_eye_cleanup=0.0,
            dodge_burn=0.35,
            warmth_shift=0.0,
            shadow_lift=0.0,
            highlight_recovery=0.0,
            skin_whitening=0.85,
            skin_tone_unify=0.45,
            neutral_gray=0.35,
            body_skin_tone=0.90,
        ),
    )

    full_rendered, _ = provider.retouch_precision(
        WorkingImage(rgb),
        preset,
        summary,
        faces=[face],
        source_view=source_img,
        bodies=[pose],
        body_skin_override=skin,
    )

    body_only_roi = (60, 300, 260, 500)
    face_crop_cache: dict[tuple[object, ...], CachedFaceCrop] = {}
    roi_rendered, roi_layers = provider.retouch_precision(
        WorkingImage(rgb),
        preset,
        summary,
        faces=[face],
        roi_bounds=body_only_roi,
        source_view=source_img,
        face_crop_cache=face_crop_cache,
        bodies=[pose],
        body_skin_override=skin,
    )
    tone_layer = next(item for item in roi_layers if item.kind == "body_skin_tone")
    assert tone_layer.visible and "1 person(s)" in tone_layer.notes
    assert len(face_crop_cache) == 1

    full_patch = full_rendered.rgb[300:500, 60:260]
    np.testing.assert_allclose(roi_rendered.rgb, full_patch, atol=0.008)

    # Confirm whitening affected the body result (not matching unwhitened raw face pixels)
    unwhitened_preset = preset.model_copy(
        update={
            "strengths": preset.strengths.model_copy(
                update={"skin_whitening": 0.0, "skin_tone_unify": 0.0, "neutral_gray": 0.0, "dodge_burn": 0.0},
            ),
        },
    )
    unwhitened_roi, _ = provider.retouch_precision(
        WorkingImage(rgb),
        unwhitened_preset,
        summary,
        faces=[face],
        roi_bounds=body_only_roi,
        source_view=source_img,
        bodies=[pose],
        body_skin_override=skin,
    )
    assert np.mean(roi_rendered.rgb[40:140, 50:150]) > np.mean(unwhitened_roi.rgb[40:140, 50:150]) + 0.005

    # Repeated offscreen ROI pan reuses populated face_crop_cache and stays identical
    roi_cached, _ = provider.retouch_precision(
        WorkingImage(rgb),
        preset,
        summary,
        faces=[face],
        roi_bounds=body_only_roi,
        source_view=source_img,
        source_u8=source_u8,
        face_crop_cache=face_crop_cache,
        bodies=[pose],
        body_skin_override=skin,
    )
    np.testing.assert_array_equal(roi_cached.rgb, roi_rendered.rgb)


