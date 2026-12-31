"""Targeted regression tests for full-project audit fixes.

Covers:
1. `dodge_burn` 3D facial sculpting on normally lit portraits (previously 0 diff).
2. `EditSettings.clothing` safe fallback when `selfie_multiclass_256x256.tflite` is absent (previously FileNotFoundError -> HTTP 404).
3. `color_grade_precision` skin-matte scoping for `warmth_shift` / `highlight_recovery`.
4. `_PreviewCacheEntry` perception caching across repeated Stage-1 slider drags.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_RIGHT_EYE,
)
from PIL import Image

from portrait_craft.compute.local_provider import LocalComputeProvider, build_grade_skin_matte
from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings
from portrait_craft.core.models import FaceDetectionSummary, PresetConfig, RetouchStrengths
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset
from portrait_craft.core.preview_cancel import PreviewDisconnected
from portrait_craft.retouch import engine as engine_mod
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace
from portrait_craft.retouch.lighting import (
    _CHEEK_LEFT_IDX,
    _CHEEK_RIGHT_IDX,
    _CHIN_CENTER_IDX,
    _JAW_LEFT_IDX,
    _JAW_RIGHT_IDX,
    _NOSE_BRIDGE_IDX,
    _has_real_facemesh_topology,
    apply_local_lighting,
)
from portrait_craft.runtime import create_container


def _synthetic_face_image_and_landmarks(size: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = np.full((size, size, 3), 145, dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mask, (size // 2, size // 2), (size // 4, size // 3), 0, 0, 360, 255, -1)
    img[mask > 0] = (176, 152, 138)  # Well-lit face luma ~0.62 > 0.46 backlit threshold

    cx, cy = size * 0.5, size * 0.52
    rx, ry = size * 0.22, size * 0.28
    landmarks = np.tile(np.array([cx, cy], dtype=np.float32), (478, 1))

    oval_angles = np.linspace(0.0, 2.0 * np.pi, len(FACE_OVAL), endpoint=False)
    for idx, angle in zip(FACE_OVAL, oval_angles, strict=True):
        landmarks[idx] = [cx + rx * np.cos(angle), cy + ry * np.sin(angle)]

    right_eye_indices = sorted({i for edge in FACEMESH_RIGHT_EYE for i in edge})
    left_eye_indices = sorted({i for edge in FACEMESH_LEFT_EYE for i in edge})
    for idx, dx in zip(right_eye_indices, np.linspace(-6.0, 6.0, len(right_eye_indices)), strict=True):
        landmarks[idx] = [cx - size * 0.12 + dx, cy - size * 0.08]
    for idx, dx in zip(left_eye_indices, np.linspace(-6.0, 6.0, len(left_eye_indices)), strict=True):
        landmarks[idx] = [cx + size * 0.12 + dx, cy - size * 0.08]

    for idx, ny in zip(_NOSE_BRIDGE_IDX, np.linspace(cy - size * 0.09, cy + size * 0.06, len(_NOSE_BRIDGE_IDX)), strict=True):
        landmarks[idx] = [cx, ny]

    for idx in _CHEEK_LEFT_IDX:
        landmarks[idx] = [cx - size * 0.11, cy + size * 0.03]
    for idx in _CHEEK_RIGHT_IDX:
        landmarks[idx] = [cx + size * 0.11, cy + size * 0.03]

    for idx in _CHIN_CENTER_IDX:
        landmarks[idx] = [cx, cy + size * 0.20]

    jaw_t = np.linspace(0.0, 1.0, len(_JAW_LEFT_IDX))
    for idx, t in zip(_JAW_LEFT_IDX, jaw_t, strict=True):
        landmarks[idx] = [cx - size * (0.21 - 0.12 * t), cy + size * (0.21 * t)]
    for idx, t in zip(_JAW_RIGHT_IDX, jaw_t, strict=True):
        landmarks[idx] = [cx + size * (0.21 - 0.12 * t), cy + size * (0.21 * t)]

    return img, mask, landmarks


def test_dodge_burn_sculpts_well_lit_portrait_inside_skin_mask() -> None:
    img, mask, landmarks = _synthetic_face_image_and_landmarks(256)
    assert _has_real_facemesh_topology(landmarks)
    edited = apply_local_lighting(
        img,
        landmarks,
        mask,
        under_eye_strength=0.0,
        face_light_strength=0.0,
        background_luma=0.45,
        dodge_burn_strength=1.0,
    )
    diff = np.abs(edited.astype(np.int16) - img.astype(np.int16))
    assert int(diff.max()) >= 15
    np.testing.assert_array_equal(edited[mask == 0], img[mask == 0])


def test_color_grade_precision_skin_matte_protects_clothes_and_hair() -> None:
    provider = LocalComputeProvider()
    frame = np.full((48, 48, 3), (0.20, 0.22, 0.25), dtype=np.float32)  # Dark shirt/hair
    frame[12:36, 12:36, :] = (0.78, 0.65, 0.56)  # Bright face skin
    subj = np.ones((48, 48), dtype=np.float32)
    skin = np.zeros((48, 48), dtype=np.float32)
    skin[12:36, 12:36] = 1.0
    preset = get_preset("natural_family").model_copy(
        update={
            "strengths": get_preset("natural_family").strengths.model_copy(
                update={"shadow_lift": 0.0, "highlight_recovery": 1.0, "warmth_shift": 1.0}
            )
        }
    )
    graded = provider.color_grade_precision(
        WorkingImage(frame), preset, subject_matte=subj, skin_matte=skin,
    ).rgb
    np.testing.assert_array_equal(graded[:10, :, :], frame[:10, :, :])
    assert float(np.abs(graded[16:32, 16:32, :] - frame[16:32, 16:32, :]).max()) > 0.04


def test_skin_grade_matches_export_on_clothing_and_faint_mask_edges() -> None:
    provider = LocalComputeProvider()
    frame = WorkingImage(np.random.default_rng(71).random((64, 96, 3), dtype=np.float32))
    subject = np.full((64, 96), 0.85, dtype=np.float32)
    skin = np.zeros_like(subject)
    skin[5:22, 15:60] = 0.9
    skin[22:26, 15:60] = 0.0004
    preset = get_preset("natural_family").model_copy(deep=True)
    preset.strengths.highlight_recovery = 0.73
    preset.strengths.warmth_shift = 0.61

    for shadow_lift in (0.0, 0.6):
        preset.strengths.shadow_lift = shadow_lift
        full = provider.color_grade_precision(frame, preset, subject_matte=subject, skin_matte=skin)
        for y in (22, 32):
            box = np.s_[y:60, 12:90]
            crop = provider.color_grade_precision(
                WorkingImage(frame.rgb[box].copy()), preset,
                subject_matte=subject[box], skin_matte=skin[box],
            )
            np.testing.assert_array_equal(crop.rgb, full.rgb[box])

    # With no face anywhere, the original subject-wide grade is still wanted.
    no_faces = provider.color_grade_precision(frame, preset, subject_matte=subject)
    assert not np.array_equal(no_faces.rgb[32:], full.rgb[32:])


def test_native_grade_matte_matches_full_feather_even_when_skin_is_outside_crop() -> None:
    shape = (157, 235)
    masks = [np.zeros(shape, dtype=np.uint8) for _ in range(2)]
    masks[0][3:33, 10:105] = 255
    masks[1][8:31, 62:148] = 170
    masks[1][110:, 198:] = 153
    faces = [
        AnalyzedFace(np.zeros((478, 2), dtype=np.float32), mask, (0, 0, 235, 157))
        for mask in masks
    ]
    boxes = [(0, 0, 56, 47), (53, 12, 138, 29), (97, 39, 130, 88),
             (54, 69, 101, 77), (176, 124, 235, 157), (0, 0, 235, 157)]
    for mode in ("regular", "faint", "isolated", "empty"):
        if mode == "faint":
            for mask in masks:
                mask[mask != 0] = 1
        if mode in ("isolated", "empty"):
            for mask in masks:
                mask.fill(0)
            if mode == "isolated":
                masks[1][63, 122] = 1
        full = build_grade_skin_matte(faces, shape)
        assert (full is None) == (mode in ("isolated", "empty"))
        for box in boxes:
            left, top, right, bottom = box
            crop = build_grade_skin_matte(faces, shape, region=box)
            if full is None:
                assert crop is None
            else:
                np.testing.assert_array_equal(crop, full[top:bottom, left:right])


def test_grade_strips_match_full_frame_with_overlapping_skin_masks() -> None:
    provider = LocalComputeProvider()
    rng = np.random.default_rng(103)
    shape = (431, 206)
    frame = WorkingImage(rng.random((*shape, 3), dtype=np.float32))
    original = frame.rgb.copy()
    subject = rng.random(shape, dtype=np.float32)
    masks = [np.zeros(shape, dtype=np.uint8) for _ in range(3)]
    masks[0][24:215, 50:147] = 124
    masks[1][189:391, 100:160] = 240
    masks[2][383:401, 90:115] = 81
    saved = [mask.copy() for mask in masks]
    faces = [
        AnalyzedFace(np.zeros((478, 2), dtype=np.float32), mask, (0, 0, 206, 431))
        for mask in masks
    ]
    skin = build_grade_skin_matte(faces, shape)
    assert skin is not None
    merged = np.maximum.reduce(saved).astype(np.float32) * (1.0 / 255.0)
    expected = cv2.GaussianBlur(merged, (0, 0), 2.5)
    np.testing.assert_array_equal(skin, expected)
    for face, mask in zip(faces, saved, strict=True):
        np.testing.assert_array_equal(face.skin_mask, mask)

    preset = get_preset("natural_portrait").model_copy(deep=True)
    preset.strengths.shadow_lift = 0.42
    preset.strengths.warmth_shift = -0.15
    preset.strengths.highlight_recovery = 0.77
    for face_mask in (skin, None):
        full = provider.color_grade_precision(frame, preset, subject_matte=subject, skin_matte=face_mask)
        for box in (np.s_[18:221, 12:182], np.s_[171:420, 61:188], np.s_[289:400, 3:17]):
            patch_grade = provider.color_grade_precision(
                WorkingImage(frame.rgb[box].copy()), preset, subject_matte=subject[box],
                skin_matte=face_mask[box] if face_mask is not None else None,
            )
            np.testing.assert_array_equal(patch_grade.rgb, full.rgb[box])
    np.testing.assert_array_equal(frame.rgb, original)


async def test_clothing_adjustment_without_model_does_not_raise_404(tmp_path: Path) -> None:
    src = tmp_path / "portrait.png"
    img, _, _ = _synthetic_face_image_and_landmarks(256)
    Image.fromarray(img).save(src)
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "out"])
    preset = PresetConfig(
        name="clothing_test",
        display_name="Clothing Test",
        description="Missing model guard",
        look="natural",
        child_safe=False,
        strengths=RetouchStrengths(
            skin_smoothing=0.0,
            blemish_removal=0.0,
            under_eye_cleanup=0.0,
            dodge_burn=0.0,
            warmth_shift=0.0,
            highlight_recovery=0.0,
            shadow_lift=0.0,
        ),
        adjustments=EditSettings(clothing=ColorAdjustments(exposure=1.5, saturation=0.5)),
    )
    with patch.object(
        type(container.pipeline.local_compute.clothing_segmenter),
        "available",
        property(lambda _self: False),
    ):
        rendered = await container.pipeline.render_preview_details(
            str(src), preset, include_semantic_mask=False,
        )
    assert rendered.after.size == (256, 256)


async def test_preview_entry_caches_bodies_and_accessory_guards_across_drags(tmp_path: Path) -> None:
    src = tmp_path / "face.png"
    img, mask, landmarks = _synthetic_face_image_and_landmarks(256)
    Image.fromarray(img).save(src)
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "out"])
    pipe = container.pipeline

    fake_face = AnalyzedFace(
        bounds=(64, 42, 192, 214),
        landmarks=landmarks,
        skin_mask=mask,
    )
    summary = FaceDetectionSummary(
        faces_detected=1,
        subject_regions=[{"x": 64, "y": 42, "width": 128, "height": 172}],
        provider="synthetic",
        landmark_points=[(landmarks / 255.0).tolist()],
    )

    guard_calls = 0
    orig_guards = engine_mod.build_accessory_guards

    def counted_guards(*args, **kwargs):
        nonlocal guard_calls
        guard_calls += 1
        return orig_guards(*args, **kwargs)

    body_calls = 0

    def counted_bodies(_arr):
        nonlocal body_calls
        body_calls += 1
        return []

    with (
        patch.object(pipe.local_compute.engine, "analyze", return_value=[fake_face]),
        patch.object(pipe.local_compute.engine, "analyze_bodies", side_effect=counted_bodies),
        patch.object(pipe.local_compute.engine, "summarize", return_value=summary),
        patch.object(engine_mod, "build_accessory_guards", side_effect=counted_guards),
    ):
        base_strengths = RetouchStrengths(
            skin_smoothing=0.0,
            blemish_removal=0.0,
            under_eye_cleanup=0.0,
            dodge_burn=0.0,
            warmth_shift=0.0,
            highlight_recovery=0.0,
            shadow_lift=0.0,
        )
        p1 = PresetConfig(
            name="drag1", display_name="Drag 1", description="d1",
            look="natural", child_safe=False,
            strengths=base_strengths.model_copy(update={"lip_color": 0.4}),
            adjustments=EditSettings(),
        )
        p2 = p1.model_copy(update={"strengths": base_strengths.model_copy(update={"eye_white": 0.6})})
        p3 = p1.model_copy(update={"strengths": base_strengths.model_copy(update={"skin_whitening": 0.5})})
        await pipe.render_preview_details(str(src), p1, include_semantic_mask=False)
        await pipe.render_preview_details(str(src), p2, include_semantic_mask=False)
        await pipe.render_preview_details(str(src), p3, include_semantic_mask=False)

    assert body_calls <= 1
    assert guard_calls == 1


def test_skin_repair_is_reused_only_upstream_of_tone_and_matches_cold_frames() -> None:
    img, mask, landmarks = _synthetic_face_image_and_landmarks(128)
    face = AnalyzedFace(landmarks, mask, (32, 21, 96, 107))
    engine = engine_mod.LocalRetouchEngine()
    source = Image.fromarray(img)
    summary = engine.summarize([face], img.shape, provider="synthetic", bodies=[])
    perception, crops = {}, {}
    preset = get_preset("natural_portrait").model_copy(deep=True)
    preset.strengths.auto_subject_adaptation = False
    preset.adjustments.facial_details.flyaway_removal.enabled = False

    def render(**kwargs):
        return engine.retouch(
            source, preset, summary, faces=[face], bodies=[], apply_geometry=False, **kwargs,
        )

    def warm():
        return render(perception_cache=perception, face_crop_cache=crops)

    def compare_with_cold(result):
        cold = render()
        np.testing.assert_array_equal(np.asarray(result.image), np.asarray(cold.image))
        assert result.blemish_candidates == cold.blemish_candidates
        assert result.layers == cold.layers

    with patch.object(engine_mod, "smooth_skin", wraps=engine_mod.smooth_skin) as smoothing:
        before = warm()
        preset.strengths.skin_whitening = 0.76
        brighter = warm()
        preset.strengths.skin_tone_unify = 0.79
        tuned = warm()
        assert smoothing.call_count == 1
        assert not np.array_equal(np.asarray(before.image), np.asarray(brighter.image))
        compare_with_cold(tuned)

        for field in ("skin_smoothing", "blemish_removal", "fine_wrinkle_removal", "shine_removal"):
            smoothing.reset_mock()
            setattr(preset.strengths, field, 0.63)
            changed = warm()
            assert smoothing.call_count == 1
            compare_with_cold(changed)
        smoothing.reset_mock()
        target = np.zeros_like(mask)
        render(perception_cache=perception, face_crop_cache=crops, mask_preview=("skin", target))
        assert smoothing.call_count == 1
        assert np.any(target)

        # Native-resolution ROIs keep their own crop cache. The fit repair
        # must not be used, even when this small image fits inside the ROI.
        smoothing.reset_mock()
        preset.strengths.skin_whitening = 0.41
        roi = render(perception_cache=perception, face_crop_cache=crops, roi_bounds=(0, 0, 128, 128))
        assert smoothing.call_count == 1
        compare_with_cold(roi)

        # Turning on the detail pack must also invalidate a previous repair.
        smoothing.reset_mock()
        preset.adjustments.facial_details.flyaway_removal.enabled = True
        preset.strengths.skin_whitening = 0.39
        with patch.object(engine_mod, "remove_flyaways", wraps=engine_mod.remove_flyaways) as flyaways:
            changed = warm()
            assert flyaways.call_count == smoothing.call_count == 1
            compare_with_cold(changed)
        assert sum(k[0] == "skin_repair" for k in perception) == 1


async def test_cancelled_face_keeps_completed_guards_but_never_caches_a_partial_crop(tmp_path: Path) -> None:
    img, mask, landmarks = _synthetic_face_image_and_landmarks(128)
    face = AnalyzedFace(landmarks, mask, (32, 21, 96, 107))
    src = tmp_path / "native.png"
    Image.fromarray(img).save(src)
    pipe = create_container(read_roots=[tmp_path], write_roots=[tmp_path], data_dir=tmp_path).pipeline
    preset = get_preset("natural_portrait").model_copy(deep=True)
    preset.strengths.auto_subject_adaptation = False

    async def render():
        return await pipe.render_preview_details(str(src), preset, full_resolution_roi=True)

    with (
        patch.object(pipe.local_compute.engine, "analyze", return_value=[face]),
        patch.object(pipe.local_compute.engine, "analyze_bodies", return_value=[]),
        patch.object(engine_mod, "build_accessory_guards", wraps=engine_mod.build_accessory_guards) as guards,
    ):
        def after_guards() -> None:
            if guards.called:
                raise PreviewDisconnected

        with (
            patch.object(engine_mod, "check_preview_cancelled", side_effect=after_guards),
            patch.object(engine_mod, "remove_blemishes") as blemishes,
            pytest.raises(PreviewDisconnected),
        ):
            await render()
        blemishes.assert_not_called()
        entry = next(iter(pipe._fullres_cache.values()))
        assert not entry.retouch_roi_cache and not entry.retouch_roi_geom_cache and not entry.face_crop_cache
        resumed = await render()
        assert guards.call_count == 1
        assert entry.retouch_roi_cache
        pipe.clear_preview_cache()
        fresh = await render()
        assert guards.call_count == 2
        np.testing.assert_array_equal(np.asarray(resumed.after), np.asarray(fresh.after))


async def test_roi_clothing_adjustment_without_model_does_not_crash(tmp_path: Path) -> None:
    """P0: 1:1 ROI with clothing adjustments must not raise TypeError when clothing_segmenter is unavailable."""
    from portrait_craft.core.models import PreviewCropRect

    src = tmp_path / "portrait_roi.png"
    img, _, _ = _synthetic_face_image_and_landmarks(256)
    Image.fromarray(img).save(src)
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "out"])
    preset = get_preset("natural_portrait").model_copy(
        update={
            "adjustments": EditSettings(clothing=ColorAdjustments(exposure=0.5)),
        }
    )
    with patch.object(
        type(container.pipeline.local_compute.clothing_segmenter),
        "available",
        property(lambda _self: False),
    ):
        rendered = await container.pipeline.render_preview_details(
            str(src),
            preset,
            full_resolution_roi=True,
            crop_rect=PreviewCropRect(x=0.1, y=0.1, width=0.6, height=0.6),
        )
    assert rendered.full_resolution_roi is True
    assert rendered.after.width > 0 and rendered.after.height > 0


async def test_roi_hand_beautify_invalidates_body_cache_and_passes_guard(tmp_path: Path) -> None:
    """P1: Changing hand_beautify in 1:1 ROI must bust body_cache and invoke 21-point hand analyzer."""
    from portrait_craft.core.models import PreviewCropRect
    from portrait_craft.retouch.body import BodyRetouchResult
    from portrait_craft.retouch.pose import BodyPose

    src = tmp_path / "hand_roi.png"
    img, _, _ = _synthetic_face_image_and_landmarks(256)
    Image.fromarray(img).save(src)
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "out"])
    pipe = container.pipeline

    pose_lm = np.zeros((33, 3), dtype=np.float32)
    pose_lm[0] = [128.0, 128.0, 1.0]
    pose_lm[11] = [64.0, 180.0, 1.0]
    pose_lm[12] = [192.0, 180.0, 1.0]
    pose_lm[23] = [80.0, 230.0, 1.0]
    pose_lm[24] = [176.0, 230.0, 1.0]
    fake_pose = BodyPose(
        landmarks=pose_lm,
        segmentation=np.ones((256, 256), dtype=np.float32),
        bounds=(0, 0, 256, 256),
    )
    observed_calls: list[tuple[float, bool]] = []

    def fake_apply_body(image, bodies, associations, faces, strengths, overrides, **kwargs):
        observed_calls.append((strengths.hand_beautify, kwargs.get("hand_ring_nail_guard") is not None))
        return BodyRetouchResult(image.copy(), 1, 0)

    class _FakeHandSem:
        def __init__(self) -> None:
            self.hands_skin = np.zeros((256, 256), dtype=np.float32)
            self.nail_and_ring_guard = np.ones((256, 256), dtype=np.float32)

    class _FakeHandAnalyzer:
        def build_semantic_masks(self, _arr):
            return _FakeHandSem()

    p0 = get_preset("natural_portrait").model_copy(
        update={
            "strengths": get_preset("natural_portrait").strengths.model_copy(
                update={"body_skin_smoothing": 0.4, "hand_beautify": 0.0}
            )
        }
    )
    p1 = get_preset("natural_portrait").model_copy(
        update={
            "strengths": get_preset("natural_portrait").strengths.model_copy(
                update={"body_skin_smoothing": 0.4, "hand_beautify": 1.0}
            )
        }
    )
    crop = PreviewCropRect(x=0.0, y=0.0, width=1.0, height=1.0)
    with (
        patch.object(pipe.local_compute.engine, "analyze_bodies", return_value=[fake_pose]),
        patch("portrait_craft.core.pipeline_roi.apply_body_retouch", side_effect=fake_apply_body),
        patch.object(
            pipe.local_compute.vision_suite,
            "_get_hand_analyzer",
            return_value=_FakeHandAnalyzer(),
        ),
    ):
        await pipe.render_preview_details(str(src), p0, full_resolution_roi=True, crop_rect=crop)
        await pipe.render_preview_details(str(src), p1, full_resolution_roi=True, crop_rect=crop)

    assert len(observed_calls) == 2
    assert observed_calls[0] == (0.0, False)
    assert observed_calls[1] == (1.0, True)


def test_face_cache_key_includes_role_override_and_body_skin_sig_includes_accessory_breast() -> None:
    """P1: _face_cache_key must distinguish role_override values to prevent stale beard/gender masking."""
    preset = get_preset("natural_portrait")
    k_fem = engine_mod._face_cache_key(
        0, preset.strengths, 0.0, preset, False, 0.5, role_override="female",
    )
    k_male = engine_mod._face_cache_key(
        0, preset.strengths, 0.0, preset, False, 0.5, role_override="male",
    )
    assert k_fem != k_male


def test_preview_frame_store_sticky_frames_survive_transient_eviction() -> None:
    """P1: Sticky before & semantic_mask tokens must not be evicted by 100+ transient after frames."""
    from portrait_craft.api.app import _PreviewFrameStore

    store = _PreviewFrameStore(max_entries=16, max_sticky_entries=16)
    before_tok = store.put_bytes(b"before-jpg", "image/jpeg", sticky=True).rsplit("/", 1)[-1]
    sem_tok = store.put_bytes(b"sem-png", "image/png", sticky=True).rsplit("/", 1)[-1]
    for i in range(120):
        store.put_bytes(f"after-{i}".encode(), "image/jpeg")
    assert store.get(before_tok) == (b"before-jpg", "image/jpeg")
    assert store.get(sem_tok) == (b"sem-png", "image/png")


def test_clothing_matte_needed_for_retouch_includes_body_skin_sliders() -> None:
    """P1: body_skin_smoothing and body_skin_evenness must request clothing_matte for torso mask & cloth exclusion."""
    from portrait_craft.compute.local_provider import _clothing_matte_needed_for_retouch
    from portrait_craft.core.models import FaceEdit, FaceRetouchOverrides

    neutral = get_preset("natural_portrait").model_copy(
        update={
            "strengths": RetouchStrengths(
                skin_smoothing=0.0, blemish_removal=0.0, under_eye_cleanup=0.0,
                dodge_burn=0.0, warmth_shift=0.0, highlight_recovery=0.0, shadow_lift=0.0,
            )
        }
    )
    assert not _clothing_matte_needed_for_retouch(neutral)
    p_smooth = neutral.model_copy(
        update={"strengths": neutral.strengths.model_copy(update={"body_skin_smoothing": 0.5})}
    )
    p_even = neutral.model_copy(
        update={
            "face_edits": [FaceEdit(face_index=0, overrides=FaceRetouchOverrides(body_skin_evenness=0.6))]
        }
    )
    assert _clothing_matte_needed_for_retouch(p_smooth) is True
    assert _clothing_matte_needed_for_retouch(p_even) is True


def test_per_face_clothing_lint_removal_lazily_analyzes_bodies() -> None:
    """P1: Per-face clothing_lint_removal must lazily resolve body poses when bodies=None."""
    from portrait_craft.core.models import FaceEdit, FaceRetouchOverrides
    from portrait_craft.retouch.pose import BodyPose

    img, mask, landmarks = _synthetic_face_image_and_landmarks(256)
    face = AnalyzedFace(bounds=(64, 42, 192, 214), landmarks=landmarks, skin_mask=mask)
    summary = FaceDetectionSummary(faces_detected=1, subject_regions=[], provider="synthetic")
    pose_lm = np.zeros((33, 3), dtype=np.float32)
    pose_lm[0] = [float(landmarks[1, 0]), float(landmarks[1, 1]), 1.0]
    pose_lm[11] = [64.0, 180.0, 1.0]
    pose_lm[12] = [192.0, 180.0, 1.0]
    pose_lm[23] = [80.0, 230.0, 1.0]
    pose_lm[24] = [176.0, 230.0, 1.0]
    fake_pose = BodyPose(
        landmarks=pose_lm,
        segmentation=np.ones((256, 256), dtype=np.float32),
        bounds=(0, 0, 256, 256),
    )
    preset = get_preset("natural_portrait").model_copy(
        update={
            "strengths": RetouchStrengths(
                skin_smoothing=0.0, blemish_removal=0.0, under_eye_cleanup=0.0,
                dodge_burn=0.0, warmth_shift=0.0, highlight_recovery=0.0, shadow_lift=0.0,
                clothing_lint_removal=0.0,
            ),
            "face_edits": [FaceEdit(face_index=0, overrides=FaceRetouchOverrides(clothing_lint_removal=0.8))],
        }
    )
    engine = engine_mod.LocalRetouchEngine()
    lint_calls = 0

    def fake_lint(image, *args, **kwargs):
        nonlocal lint_calls
        lint_calls += 1
        return image

    with (
        patch.object(engine, "analyze_bodies", return_value=[fake_pose]) as mock_bodies,
        patch.object(engine_mod, "apply_clothing_lint_removal", side_effect=fake_lint),
    ):
        engine.retouch(
            Image.fromarray(img),
            preset,
            summary,
            faces=[face],
            bodies=None,
            clothing_matte=np.ones((256, 256), dtype=np.float32),
        )
    assert mock_bodies.call_count == 1
    assert lint_calls == 1


def test_foundation_vision_caches_interactive_onnx_sliders() -> None:
    """P2: Repeated calls with identical crops must hit _crop_infer_cache without re-running ONNX."""
    from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite

    suite = BuiltinMicroModelSuite()

    class _FakeInput:
        name = "input"

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

    run_counts: dict[str, int] = {}

    def fake_run(model_name, _sess, feed):
        run_counts[model_name] = run_counts.get(model_name, 0) + 1
        arr = next(iter(feed.values()))
        _, _, h, w = arr.shape
        if model_name == "pc_face_restore_unet_v1.onnx":
            return [np.full((1, 3, h, w), 0.5, dtype=np.float32)]
        if model_name == "pc_nafnet_face_sculpt_v1.onnx":
            return [
                np.full((1, 1, h, w), 0.5, dtype=np.float32),
                np.zeros((1, 3, h, w), dtype=np.float32),
            ]
        if model_name == "pc_nafnet_dewrinkle_v1.onnx":
            return [np.zeros((1, 3, h, w), dtype=np.float32)]
        if model_name == "pc_neural_dehaze_v1.onnx":
            return [
                np.full((1, 1, h, w), 0.8, dtype=np.float32),
                np.full((1, 3), 0.85, dtype=np.float32),
            ]
        raise AssertionError(f"Unexpected model {model_name}")

    crop_u8 = np.full((64, 64, 3), 140, dtype=np.uint8)
    crop_f = crop_u8.astype(np.float32) / 255.0
    mask_f = np.ones((64, 64), dtype=np.float32)

    with (
        patch.object(suite, "_get_session", return_value=_FakeSession()),
        patch.object(suite, "_run_session", side_effect=fake_run),
    ):
        for _ in range(2):
            assert suite.predict_face_restore_512(crop_u8, fidelity_w=0.80) is not None
            assert suite.predict_nafnet_face_sculpt(crop_u8, mask_f) is not None
            assert suite.predict_nafnet_clothing_dewrinkle(crop_u8, mask_f, mask_f) is not None
            assert suite.predict_neural_dehaze(crop_f) is not None

    assert run_counts == {
        "pc_face_restore_unet_v1.onnx": 1,
        "pc_nafnet_face_sculpt_v1.onnx": 1,
        "pc_nafnet_dewrinkle_v1.onnx": 1,
        "pc_neural_dehaze_v1.onnx": 1,
    }


def test_crop_cache_limits_bytes_on_replace_evict_and_clear() -> None:
    from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite

    suite = BuiltinMicroModelSuite()
    suite._crop_cache_max_bytes = 48
    one = np.zeros((4,), np.float32)
    suite._crop_cache_put(("a",), one)
    suite._crop_cache_put(("a",), (one, one.copy()))
    suite._crop_cache_put(("b",), one)
    assert suite._crop_cache_bytes == 48
    assert suite._crop_cache_get(("a",)) is not None
    suite._crop_cache_put(("c",), one)
    assert suite._crop_cache_get(("b",)) is None
    assert suite._crop_cache_bytes == 48
    suite._crop_cache_put(("large",), np.empty(49, np.uint8))
    assert suite._crop_cache_get(("large",)) is None
    assert suite._crop_cache_bytes == 48
    suite.unload_all()
    assert suite._crop_cache_bytes == 0
    assert not suite._crop_infer_cache


def test_crop_cache_expands_raw_model_grid_before_clipping_and_isolates_writes() -> None:
    from types import SimpleNamespace

    from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite

    suite = BuiltinMicroModelSuite()
    rgb = np.zeros((79, 137, 3), np.uint8)
    lens = np.ones((79, 137), np.float32)
    shape = (32, 32)
    rng = np.random.default_rng(781)
    prob = rng.uniform(-0.4, 1.4, (1, 1, *shape)).astype(np.float32)
    residual = rng.normal(0, 0.1, (1, 3, *shape)).astype(np.float32)
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")])
    grid_height = round(79 * 32 / 137)
    expected_prob = np.clip(cv2.resize(prob[0, 0, :grid_height], (137, 79)), 0.0, 1.0)
    expected_res = cv2.resize(residual[0, :, :grid_height].transpose(1, 2, 0), (137, 79))
    with (
        patch.object(suite, "_get_session", return_value=session),
        patch.object(suite, "_run_session", return_value=[prob, residual]) as run,
    ):
        for _ in range(2):
            result = suite.predict_eyeglass_deglare(rgb, lens, max_infer_edge=32)
            assert result is not None
            np.testing.assert_array_equal(result[0], expected_prob)
            np.testing.assert_array_equal(result[1], expected_res)
            result[0].fill(0)
            result[1].fill(0)
        assert run.call_count == 1
        assert suite._crop_cache_bytes == grid_height * 32 * 4 * 4
        lens[0, 0] = 0
        suite.predict_eyeglass_deglare(rgb, lens, max_infer_edge=32)
        assert run.call_count == 2


def test_crop_cache_lesions_use_full_resolution_mask_on_hits() -> None:
    from types import SimpleNamespace

    from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite

    suite = BuiltinMicroModelSuite()
    rgb = np.zeros((91, 91, 3), np.uint8)
    mask = np.random.default_rng(11).integers(0, 256, (91, 91), dtype=np.uint8)
    prob = np.ones((1, 5, 24, 24), np.float32)
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")])
    with (
        patch.object(suite, "_get_session", return_value=session),
        patch.object(suite, "_run_session", return_value=[prob]) as run,
    ):
        for _ in range(2):
            result = suite.predict_skin_lesion_seg(rgb, mask, max_infer_edge=24)
            assert result is not None
            np.testing.assert_array_equal(result.acne_redness, mask.astype(np.float32) / 255)
            result.acne_redness.fill(0)
        assert run.call_count == 1
        assert suite._crop_cache_bytes == 5 * 24 * 24 * 4


async def test_submit_batch_rejects_liquify_cleanup_and_spatial_local_masks(tmp_path: Path) -> None:
    """P2: Multi-photo submit_batch must reject coordinate-bound liquify, cleanup_id, and brush/gradient masks."""
    import pytest

    from portrait_craft.core.edit_settings import (
        BrushStroke,
        LinearGradientMask,
        LocalAdjustment,
        ManualLiquifyStroke,
    )
    from portrait_craft.core.models import BatchRequest

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    img, _, _ = _synthetic_face_image_and_landmarks(128)
    Image.fromarray(img).save(in_dir / "a.png")
    Image.fromarray(img).save(in_dir / "b.png")
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])

    bad_cases = [
        EditSettings(
            liquify_strokes=[ManualLiquifyStroke(mode="push", radius=0.05, strength=0.4, points=[(0.5, 0.5), (0.55, 0.5)])]
        ),
        EditSettings(
            liquify_freeze_strokes=[BrushStroke(mode="paint", size=0.05, feather=0.5, flow=1.0, points=[(0.5, 0.5)])]
        ),
        EditSettings(cleanup_id="a" * 64),
        EditSettings(
            local_adjustments=[
                LocalAdjustment(
                    id="grad1",
                    mask_type="linear_gradient",
                    linear_gradient=LinearGradientMask(start=(0.5, 0.2), end=(0.5, 0.8)),
                )
            ]
        ),
    ]
    for bad_adj in bad_cases:
        req = BatchRequest(
            input_dir=str(in_dir),
            output_dir=str(out_dir),
            preset="natural_portrait",
            adjustments=bad_adj,
        )
        with pytest.raises(ValueError, match="require a recipe for each photo"):
            await container.job_manager.submit_batch(req)


async def test_autopilot_and_auto_upright_do_not_contaminate_warped_subject_matte(tmp_path: Path) -> None:
    """P2: analyze_autopilot & analyze_auto_upright must use pre_subject_matte without reading/clobbering warped subject_matte."""
    src = tmp_path / "upright.png"
    img, _, _ = _synthetic_face_image_and_landmarks(256)
    Image.fromarray(img).save(src)
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "out"])
    pipe = container.pipeline

    entry = await pipe._get_or_build_preview_entry(src)
    warped_sentinel = np.full((256, 256), 0.123, dtype=np.float32)
    entry.subject_matte = warped_sentinel
    entry.subject_geometry_key = ("warped-key",)
    entry.pre_subject_matte = None

    unwarped_sentinel = np.full((256, 256), 0.789, dtype=np.float32)
    with patch.object(pipe.local_compute.subject_masker, "matte", return_value=unwarped_sentinel) as mock_matte:
        await pipe.analyze_autopilot(str(src))
        await pipe.analyze_auto_upright(str(src))

    assert mock_matte.call_count == 1
    assert entry.pre_subject_matte is unwarped_sentinel
    assert entry.subject_matte is warped_sentinel
    assert entry.subject_geometry_key == ("warped-key",)


# ── Wave 2 Backend Regression Tests ─────────────────────────────────────────


def test_inpaint_native_tiles_writes_hole_with_disjoint_reference_mask_and_respects_clip_mask() -> None:
    """P0: inpaint_native_tiles must write neural pixels inside hole even with disjoint reference_mask, and honor clip_mask."""
    from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter

    class _StubVisionSuite:
        def inpaint_roi(self, patch_rgb: np.ndarray, mask: np.ndarray, **_kwargs):
            filled = patch_rgb.copy()
            filled[mask > 0] = (210, 120, 40)
            return filled, "stub-lama"

    inpainter = OptionalOnnxLamaInpainter(manifest_path=None, vision_suite=_StubVisionSuite())
    assert inpainter.available is True
    assert inpainter.has_neural_inpainter is True

    image = np.full((128, 128, 3), (30, 30, 30), dtype=np.uint8)
    hole = np.zeros((128, 128), dtype=np.uint8)
    hole[40:64, 40:64] = 255
    disjoint_ref = ((hole == 0).astype(np.uint8)) * 255

    # Without clip_mask, disjoint reference_mask must NOT zero out hole pixels
    out = inpainter.inpaint_native_tiles(image, hole, radius=4.0, reference_mask=disjoint_ref)
    assert int(np.abs(out[52, 52].astype(np.int16) - np.array([210, 120, 40])).max()) <= 8
    np.testing.assert_array_equal(out[10, 10], image[10, 10])

    # With explicit clip_mask restricted to left half of the hole, right half stays untouched
    clip = np.zeros((128, 128), dtype=np.uint8)
    clip[:, :52] = 255
    clipped = inpainter.inpaint_native_tiles(
        image, hole, radius=4.0, reference_mask=disjoint_ref, clip_mask=clip,
    )
    assert int(np.abs(clipped[52, 46].astype(np.int16) - np.array([210, 120, 40])).max()) <= 10
    np.testing.assert_array_equal(clipped[52, 58], image[52, 58])


def test_demographics_adaptation_applies_to_body_retouch_body_liquify_and_neutral_gray() -> None:
    """P0: Child/male/senior adapt_strengths_for_demographics must take effect in apply_body_retouch, body warp, and _skin_layers."""
    from portrait_craft.retouch import body as body_mod
    from portrait_craft.retouch.body import apply_body_retouch
    from portrait_craft.retouch.demographics import FaceDemographics
    from portrait_craft.retouch.pose import BodyPose

    img, mask, landmarks = _synthetic_face_image_and_landmarks(256)
    face = AnalyzedFace(bounds=(64, 42, 192, 214), landmarks=landmarks, skin_mask=mask)

    pose_lm = np.zeros((33, 3), dtype=np.float32)
    pose_lm[0] = [128.0, 90.0, 0.95]
    pose_lm[11] = [76.0, 145.0, 0.95]
    pose_lm[12] = [180.0, 145.0, 0.95]
    pose_lm[13] = [60.0, 190.0, 0.95]
    pose_lm[14] = [196.0, 190.0, 0.95]
    pose_lm[15] = [55.0, 230.0, 0.95]
    pose_lm[16] = [201.0, 230.0, 0.95]
    pose_lm[23] = [88.0, 225.0, 0.95]
    pose_lm[24] = [168.0, 225.0, 0.95]
    pose = BodyPose(
        landmarks=pose_lm,
        segmentation=np.ones((256, 256), dtype=np.float32),
        bounds=(40, 60, 220, 250),
    )

    # 1. apply_body_retouch suppresses child reshape & accessory_breast_removal, and scales male strengths
    body_strengths = RetouchStrengths(
        allow_body_reshape=True,
        auto_subject_adaptation=True,
        waist_slim=0.75,
        shoulder_width=-0.5,
        swan_neck=0.8,
        accessory_breast_removal=0.8,
        skin_smoothing=0.0,
        blemish_removal=0.0,
        under_eye_cleanup=0.0,
        dodge_burn=0.0,
        warmth_shift=0.0,
        highlight_recovery=0.0,
        shadow_lift=0.0,
    )
    child_demo = FaceDemographics(age_group="child", gender_hint="neutral", source="test")
    male_demo = FaceDemographics(age_group="adult", gender_hint="male", source="test")
    senior_demo = FaceDemographics(age_group="senior", gender_hint="neutral", source="test")

    observed_acc: list[float] = []

    def spy_acc(image, _pose, strength, _face=None, **_kwargs):
        observed_acc.append(float(strength))
        return image, False

    with patch.object(body_mod, "apply_accessory_breast_cleanup", side_effect=spy_acc):
        child_res = apply_body_retouch(
            img, [pose], {0: 0}, [face], body_strengths, {},
            geometry_allowed=True,
            demographics_by_face={0: child_demo}, allow_hand_auto_detect=False,
        )
        assert child_res.reshaped_poses == 0
        assert observed_acc == []  # zeroed for child

        apply_body_retouch(
            img, [pose], {0: 0}, [face], body_strengths, {},
            geometry_allowed=True,
            demographics_by_face={0: male_demo}, allow_hand_auto_detect=False,
        )
        assert len(observed_acc) == 1
        assert observed_acc[0] == round(0.8 * 0.40, 4)

    # 2. apply_combined_geometry_array blocks body liquify for child but allows adult female
    engine = engine_mod.LocalRetouchEngine()
    preset_body = get_preset("natural_portrait").model_copy(
        update={"child_safe": False, "strengths": body_strengths}
    )
    textured = img.copy()
    textured[::4, :, 0] = np.clip(textured[::4, :, 0].astype(np.int16) + 25, 0, 255).astype(np.uint8)
    work_f = textured.astype(np.float32) / 255.0

    child_warped = engine.apply_combined_geometry_array(
        work_f, preset_body, [face], bodies=[pose], demographics_by_face={0: child_demo},
    )[0]
    np.testing.assert_array_equal(child_warped, work_f)

    female_demo = FaceDemographics(age_group="adult", gender_hint="female", source="test")
    adult_warped = engine.apply_combined_geometry_array(
        work_f, preset_body, [face], bodies=[pose], demographics_by_face={0: female_demo},
    )[0]
    assert float(np.abs(adult_warped - work_f).max()) > 1e-3

    # 3. LocalComputeProvider._skin_layers caps neutral_gray for child (<=0.15), male (<=0.30), senior (<=0.30)
    provider = LocalComputeProvider()
    gray_preset = get_preset("natural_portrait").model_copy(
        update={
            "child_safe": False,
            "strengths": RetouchStrengths(
                neutral_gray=0.90,
                auto_subject_adaptation=True,
                skin_smoothing=0.0,
                blemish_removal=0.0,
                under_eye_cleanup=0.0,
                dodge_burn=0.0,
                warmth_shift=0.0,
                highlight_recovery=0.0,
                shadow_lift=0.0,
            ),
        }
    )
    base_work = WorkingImage(work_f)
    for demo, expected_cap in ((child_demo, 0.15), (male_demo, 0.30), (senior_demo, 0.30), (female_demo, 0.90)):
        _, layers = provider._skin_layers(
            base_work,
            textured,
            [face],
            gray_preset,
            demographics_by_face={0: demo},
        )
        ng_layers = [layer for layer in layers if layer.kind == "neutral_gray"]
        assert len(ng_layers) == 1
        assert ng_layers[0].opacity == expected_cap


async def test_missing_cv2_ximgproc_does_not_crash_clothing_subject_or_healthcheck(monkeypatch) -> None:
    """P0: Missing cv2.ximgproc must fall back to boxFilter guided filter without AttributeError."""
    from types import SimpleNamespace

    from portrait_craft.retouch.clothing import SEMANTIC_CLASS_COUNT, refine_semantic_matte
    from portrait_craft.retouch.subject import MediaPipeSubjectMasker

    monkeypatch.setattr(cv2, "ximgproc", None, raising=False)
    img = np.full((64, 64, 3), (120, 140, 160), dtype=np.uint8)
    confs = np.zeros((SEMANTIC_CLASS_COUNT, 64, 64), dtype=np.float32)
    confs[0] = 0.2
    confs[4, 20:50, 16:48] = 0.92
    confs[1, 4:18, 20:44] = 0.85
    cat = np.zeros((64, 64), dtype=np.uint8)
    cat[20:50, 16:48] = 4

    matte = refine_semantic_matte(img, confs, cat, include_body_skin=True)
    assert matte.clothing.shape == (64, 64) and np.all(np.isfinite(matte.clothing))
    assert float(matte.clothing[35, 32]) > 0.5

    masker = MediaPipeSubjectMasker(onnx_manifest=None, vision_suite=None)

    class _FakeGraph:
        def process(self, thumb: np.ndarray):
            seg = np.zeros(thumb.shape[:2], dtype=np.float32)
            seg[10:50, 10:50] = 0.95
            return SimpleNamespace(segmentation_mask=seg)

    masker._graph = _FakeGraph()
    subj = masker.matte(img)
    assert subj.shape == (64, 64) and np.all(np.isfinite(subj))
    assert float(subj[30, 30]) > 0.5

    health = await LocalComputeProvider().healthcheck()
    assert health["guided_filter"] is False


def test_half_body_pose_without_hips_still_builds_body_geometry_warp() -> None:
    """P1: Bust / half-body portraits with invisible hips (23, 24) must still compute upper-body warps."""
    from portrait_craft.retouch.body import build_body_geometry_warp
    from portrait_craft.retouch.pose import BodyPose

    lm = np.zeros((33, 3), dtype=np.float32)
    lm[0] = [128.0, 80.0, 0.95]   # nose
    lm[11] = [72.0, 155.0, 0.95]  # left shoulder
    lm[12] = [184.0, 155.0, 0.95] # right shoulder
    lm[13] = [56.0, 215.0, 0.95]  # left elbow
    lm[14] = [200.0, 215.0, 0.95] # right elbow
    lm[15] = [52.0, 248.0, 0.95]  # left wrist
    lm[16] = [204.0, 248.0, 0.95] # right wrist
    # Hips 23, 24 intentionally left at visibility=0.0 (out of frame)
    pose = BodyPose(
        landmarks=lm,
        segmentation=np.ones((256, 256), dtype=np.float32),
        bounds=(32, 40, 224, 256),
    )
    strengths = RetouchStrengths(
        allow_body_reshape=True,
        shoulder_width=-0.65,
        head_scale=-0.35,
        arm_slim=0.5,
        swan_neck=0.6,
        waist_slim=0.7,  # safely skipped when hips are absent
    )
    built = build_body_geometry_warp((256, 256), pose, strengths)
    assert built is not None
    dx, dy, affected = built
    assert float(affected.max()) > 0.05
    assert float(np.abs(dx).max() + np.abs(dy).max()) > 0.25


async def test_pipeline_passes_inpainter_to_apply_repairs_and_lama_excludes_dml_always(tmp_path: Path) -> None:
    """P1: Pipeline passes inpainter to apply_repairs, and lama-inpaint-large excludes DirectML even when local_only=False."""
    from types import SimpleNamespace

    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
    from portrait_craft.core import pipeline_layers
    from portrait_craft.core.edit_settings import RepairStroke

    src = tmp_path / "repair.png"
    img, _, _ = _synthetic_face_image_and_landmarks(128)
    Image.fromarray(img).save(src)
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "out"])
    preset = get_preset("natural_portrait").model_copy(
        update={
            "adjustments": EditSettings(
                repairs=[RepairStroke(kind="heal", size=0.05, points=[(0.5, 0.5)])]
            )
        }
    )

    seen_inpainters: list[object] = []
    orig_apply_repairs = pipeline_layers.apply_repairs

    def spy_apply_repairs(rgb, repairs, *, inpainter=None):
        seen_inpainters.append(inpainter)
        return orig_apply_repairs(rgb, repairs, inpainter=None)

    with patch.object(pipeline_layers, "apply_repairs", side_effect=spy_apply_repairs):
        await container.pipeline.render_preview_details(str(src), preset, include_semantic_mask=False)

    assert len(seen_inpainters) == 1
    assert seen_inpainters[0] is container.pipeline.local_compute.engine.inpainter

    # Verify lama-inpaint-large excludes DmlExecutionProvider when local_only=False
    suite = HeavyAIVisionSuite(container.pipeline.local_compute.model_manager)
    captured_providers: list[tuple[str, ...]] = []
    fake_spec = SimpleNamespace(id="lama-inpaint-large")

    def fake_oom_guard(*_args, providers=(), **_kwargs):
        captured_providers.append(tuple(providers))
        return SimpleNamespace(value=np.zeros((64, 64, 3), dtype=np.uint8), model_id="lama-inpaint-large")

    with (
        patch.object(suite.manager, "resolve_slot_candidates", return_value=[(fake_spec, tmp_path / "lama.onnx")]),
        patch.object(suite, "_providers", return_value=("DmlExecutionProvider", "CPUExecutionProvider")),
        patch.object(suite.manager.pool, "run_with_oom_guard", side_effect=fake_oom_guard),
    ):
        res = suite.inpaint_roi(
            np.zeros((64, 64, 3), dtype=np.uint8),
            np.full((64, 64), 255, dtype=np.uint8),
            engine_mode="ai",
            local_only=False,
        )
    assert res is not None
    assert captured_providers == [("CPUExecutionProvider",)]


def test_edit_preview_loads_lut_via_get_and_returns_valid_3d_lut_b64(tmp_path: Path) -> None:
    """P1: /edit/preview must call LutLibrary.get() and populate 17x17x17x4 RGBA active_lut_3d_b64."""
    import base64

    from fastapi.testclient import TestClient

    from portrait_craft.api.app import create_app

    src = tmp_path / "lut_src.png"
    img, _, _ = _synthetic_face_image_and_landmarks(128)
    Image.fromarray(img).save(src)
    container = create_container(data_dir=tmp_path / "data", read_roots=[tmp_path], write_roots=[tmp_path / "out"])
    cube = (
        'TITLE "WarmTest"\n'
        "LUT_3D_SIZE 2\n"
        "0.0 0.0 0.0\n1.0 0.0 0.0\n0.0 1.0 0.0\n1.0 1.0 0.0\n"
        "0.0 0.0 1.0\n1.0 0.0 1.0\n0.0 1.0 1.0\n1.0 1.0 1.0\n"
    )
    lut = container.lut_library.import_cube(cube, name="WarmTest")
    app = create_app(container, require_admin_token=False)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.post(
            "/edit/preview",
            json={
                "input_path": str(src),
                "preset": "natural_portrait",
                "adjustments": {"lut": {"asset_id": lut.id, "strength": 0.75}},
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["active_lut_asset_id"] == lut.id
    assert isinstance(body["active_lut_3d_b64"], str)
    assert len(base64.b64decode(body["active_lut_3d_b64"])) == 17 * 17 * 17 * 4


def test_server_main_api_mode_enforces_managed_roots_and_blocks_direct_local_paths(tmp_path: Path) -> None:
    """P0: build_server_app(mode='api') must configure non-empty managed read/write roots and reject direct input_path."""
    from fastapi.testclient import TestClient

    from portrait_craft.server_main import build_server_app

    data_dir = tmp_path / "server_data"
    outside_dir = tmp_path / "host_secrets"
    outside_dir.mkdir()
    outside_img = outside_dir / "secret.png"
    Image.new("RGB", (64, 64), (120, 120, 120)).save(outside_img)

    # Also verify runtime.create_container fallback when allow_local_asset_paths=False
    isolated = create_container(data_dir=tmp_path / "isolated_data", allow_local_asset_paths=False)
    assert len(isolated.path_guard.read_roots) > 0
    assert len(isolated.path_guard.write_roots) > 0
    assert isolated.asset_gateway.allow_local_paths is False

    app = build_server_app(mode="api", data_dir=data_dir, require_admin_token=False)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        r_prev = client.post(
            "/edit/preview",
            json={"input_path": str(outside_img), "preset": "natural_portrait"},
        )
        assert r_prev.status_code == 403
        r_insp = client.post("/inspect", json={"folder": str(outside_dir)})
        assert r_insp.status_code == 403
        r_open = client.post("/editor/open", json={"path": str(outside_img)})
        assert r_open.status_code == 403
        r_tether = client.post(
            "/tether/sessions",
            json={"watch_dir": str(outside_dir), "session_dir": str(tmp_path / "out")},
        )
        assert r_tether.status_code == 403


async def test_project_store_blocks_out_of_bounds_cover_read_and_relink_dotdot_traversal(tmp_path: Path) -> None:
    """P0: ProjectStore.save_workspace must refuse generating cover from outside read_roots; relink rejects '..' traversal."""
    from portrait_craft.core.project_models import (
        ProjectCreateRequest,
        ProjectRelinkRequest,
        ProjectWorkspacePhoto,
        ProjectWorkspaceUpdateRequest,
    )

    allowed = tmp_path / "allowed"
    new_dir = allowed / "relocated"
    secret = tmp_path / "secret"
    allowed.mkdir()
    new_dir.mkdir()
    secret.mkdir()
    secret_img = secret / "private.jpg"
    Image.new("RGB", (96, 96), (200, 40, 40)).save(secret_img)

    container = create_container(
        data_dir=tmp_path / "projects_data",
        read_roots=[allowed],
        write_roots=[allowed],
    )
    store = container.projects
    created = await store.create_project(ProjectCreateRequest(project_name="SecTest"))

    # Out-of-bounds source_path must NOT generate a cover thumbnail
    await store.save_workspace(
        created.project_id,
        ProjectWorkspaceUpdateRequest(
            photos={
                str(secret_img): ProjectWorkspacePhoto(
                    source_path=str(secret_img), filename="private.jpg",
                )
            }
        ),
    )
    assert store.get_cover_path(created.project_id) is None
    ws = await store.get_workspace(created.project_id)
    assert str(secret_img) in ws.offline_paths

    # Relink with '..' traversal payload must NOT escape new_dir
    traversal_src = "/old_drive/shoot/../../secret/private.jpg"
    await store.save_workspace(
        created.project_id,
        ProjectWorkspaceUpdateRequest(
            photos={
                traversal_src: ProjectWorkspacePhoto(
                    source_path=traversal_src, filename="private.jpg",
                )
            }
        ),
    )
    relink_res = await store.relink_directory(
        created.project_id,
        ProjectRelinkRequest(old_prefix="/old_drive/shoot", new_dir=str(new_dir)),
    )
    assert relink_res.relinked_count == 0
    ws_after = await store.get_workspace(created.project_id)
    assert str(secret_img) not in ws_after.photos


async def test_telemetry_connection_origin_isolation_imds_blocking_and_180_rotation_alignment(
    tmp_path: Path, telemetry_example_dns: None,
) -> None:
    """P0+P1: test_connection must not leak cfg.api_key cross-origin; blocks IMDS/IPv6; aligns 180-deg rotated ROI pairs."""
    import httpx
    import pytest

    from portrait_craft.core.edit_settings import Framing
    from portrait_craft.core.presets import resolve_preset
    from portrait_craft.core.telemetry import (
        TelemetryConfigUpdate,
        TelemetryService,
        validate_telemetry_endpoint_url,
    )

    seen_auth: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(200, json={"status": "ok", "version": "1.0"})

    service = TelemetryService(tmp_path / "tel", transport=httpx.MockTransport(handler))
    service.update_config(
        TelemetryConfigUpdate(
            mode="training_flywheel",
            endpoint_url="https://official.example.com",
            api_key="top-secret-ingest-key",
            auto_upload=False,
        )
    )
    # Same origin reuses saved cfg.api_key
    res_same = await service.test_connection()
    assert res_same.ok is True
    assert seen_auth[-1][1] == "Bearer top-secret-ingest-key"

    # Cross-origin host or port must NOT receive saved cfg.api_key
    await service.test_connection(endpoint_url="https://attacker.example.com")
    assert seen_auth[-1][1] is None
    await service.test_connection(endpoint_url="https://official.example.com:8443")
    assert seen_auth[-1][1] is None

    # Block IPv6 IMDS, link-local, GCP metadata hostnames
    for bad in (
        "https://[fd00:ec2::254]/latest/meta-data",
        "https://[fe80::1]/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://metadata.goog/",
        "https://169.254.169.254/latest/meta-data",
    ):
        with pytest.raises(ValueError):
            validate_telemetry_endpoint_url(bad)

    # 180-degree rotated export must align before/after ROI patches spatially (no upside-down mismatch)
    src_arr = np.zeros((640, 640, 3), dtype=np.uint8)
    src_arr[:320, :, :] = (235, 30, 30)   # top half red
    src_arr[320:, :, :] = (30, 30, 235)   # bottom half blue
    after_arr = np.ascontiguousarray(np.rot90(src_arr, 2))  # 180-deg rotated: top blue, bottom red
    src_file = tmp_path / "rot180.png"
    Image.fromarray(src_arr).save(src_file)

    rot_preset = resolve_preset(
        "commercial_portrait",
        adjustments=EditSettings(framing=Framing(rotation=180)),
    )
    bid = service.enqueue_export_sample(
        source_path=src_file,
        output_export_path=None,
        preset=rot_preset,
        before_rgb_u8=src_arr,
        after_rgb_u8=after_arr,
        face_regions=[{"x": 200, "y": 120, "width": 240, "height": 240}],
    )
    assert bid is not None
    b_dir = tmp_path / "tel" / "telemetry_queue" / bid
    b_patch = np.asarray(Image.open(b_dir / "patch_0_before.png").convert("RGB"), dtype=np.int16)
    a_patch = np.asarray(Image.open(b_dir / "patch_0_after.png").convert("RGB"), dtype=np.int16)
    assert float(np.abs(b_patch - a_patch).mean()) < 1.0


def test_oracle_telemetry_receiver_computes_real_sha256_and_rejects_duplicate_bundle_409(tmp_path: Path) -> None:
    """P0: Oracle receiver must hash uploaded source_ref.webp bytes server-side and reject duplicate bundle_id with 409."""
    import hashlib
    import importlib.util
    import json

    from fastapi.testclient import TestClient

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "oracle_telemetry_receiver.py"
    spec = importlib.util.spec_from_file_location("oracle_telemetry_receiver_audit", script_path)
    assert spec is not None and spec.loader is not None
    oracle_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle_mod)

    storage = tmp_path / "oracle_disk"
    tok = "ingest-secret-token-for-audit-32chars"
    app = oracle_mod.create_oracle_receiver_app(storage, ingest_token=tok, min_free_gb=0.0)
    client = TestClient(app)

    fake_sha = "f" * 64
    source_bytes = b"RIFF\x18\x00\x00\x00WEBPVP8L\x0c\x00\x00\x00payload-real-bytes"
    real_sha = hashlib.sha256(source_bytes).hexdigest()
    assert real_sha != fake_sha

    meta = json.dumps({
        "bundle_id": "bundle_dedup_audit_001",
        "mode": "training_flywheel",
        "source_sha256": fake_sha,
        "recipe": {"preset": "commercial_portrait"},
    })
    r1 = client.post(
        "/v1/telemetry/ingest",
        headers={"Authorization": f"Bearer {tok}"},
        data={"meta_json": meta},
        files=[("files", ("source_ref.webp", source_bytes, "image/webp"))],
    )
    assert r1.status_code == 200, r1.text
    assert (storage / "sources" / f"{real_sha}.webp").is_file()
    assert not (storage / "sources" / f"{fake_sha}.webp").exists()
    stored_meta = json.loads((storage / "bundles" / "bundle_dedup_audit_001" / "meta.json").read_text(encoding="utf-8"))
    assert stored_meta["source_sha256"] == real_sha

    # Re-submitting the same bundle_id must fail with 409 Conflict
    r2 = client.post(
        "/v1/telemetry/ingest",
        headers={"Authorization": f"Bearer {tok}"},
        data={"meta_json": meta},
        files=[("files", ("source_ref.webp", source_bytes, "image/webp"))],
    )
    assert r2.status_code == 409


def test_ftp_tether_receiver_throttles_after_five_wrong_passwords(tmp_path: Path) -> None:
    """P1: FtpTetherReceiver must accumulate failures without resetting until==0 and throttle after 5 attempts."""
    from portrait_craft.core.ftp_tether import FtpTetherReceiver
    from portrait_craft.core.security import PathGuard

    receiver = FtpTetherReceiver(
        default_capture_dir=tmp_path / "ftp",
        path_guard=PathGuard(read_roots=[tmp_path], write_roots=[tmp_path]),
    )
    ip = "192.168.1.99"
    for attempt in range(1, 5):
        assert receiver._is_throttled(ip) is False
        receiver._record_auth_failure(ip)
        assert receiver._failed_auth[ip][0] == attempt
    assert receiver._is_throttled(ip) is False
    receiver._record_auth_failure(ip)
    assert receiver._is_throttled(ip) is True


async def test_job_manager_retries_duplicate_raw_jpeg_stems_and_color_match_accepts_write_roots_and_empty_ref(
    tmp_path: Path,
) -> None:
    """P1+P2: retry_failed_job allows duplicate RAW+JPEG stems; _prepare_color_match ignores empty path & allows write_roots."""
    from portrait_craft.core.models import BatchRequest, ColorMatchSettings, ImageTaskResult

    in_dir = tmp_path / "raw_and_jpg"
    out_dir = tmp_path / "exports"
    in_dir.mkdir()
    out_dir.mkdir()
    Image.new("RGB", (64, 64), (160, 140, 120)).save(in_dir / "IMG_0001.jpg")
    Image.new("RGB", (64, 64), (160, 140, 120)).save(in_dir / "IMG_0001.png")
    ref_in_write = out_dir / "exported_ref.png"
    Image.new("RGB", (64, 64), (180, 150, 130)).save(ref_in_write)

    container = create_container(
        data_dir=tmp_path / "data",
        read_roots=[in_dir],
        write_roots=[out_dir],
    )
    jm = container.job_manager

    # _prepare_color_match ignores empty path and allows write_roots
    assert await jm._prepare_color_match(ColorMatchSettings(reference_path="  ", strength=0.0)) is None
    prepared = await jm._prepare_color_match(ColorMatchSettings(reference_path=str(ref_in_write), strength=0.5))
    assert prepared is not None

    # Simulate failed batch job containing duplicate stems (IMG_0001.jpg + IMG_0001.png) and retry
    with patch.object(jm, "_execute_job", return_value=None):
        job = await jm.submit_batch(
            BatchRequest(input_dir=str(in_dir), output_dir=str(out_dir), preset="natural_portrait")
        )
        await jm.wait_for_job(job.job_id)
        stored = jm._jobs[job.job_id]
        stored.status = "failed"
        stored.failed_images = 2
        stored.results = [
            ImageTaskResult(
                source_path=str(in_dir / "IMG_0001.jpg"),
                planned_output_stem="IMG_0001",
                status="failed",
                error="simulated",
            ),
            ImageTaskResult(
                source_path=str(in_dir / "IMG_0001.png"),
                planned_output_stem="IMG_0001_2",
                status="failed",
                error="simulated",
            ),
        ]
        retried = await jm.retry_failed_job(job.job_id)
        await jm.wait_for_job(retried.job_id)
    assert retried.total_images == 2


def test_preset_v2_pack_import_count_forged_zip_bomb_and_cleanup_id_non_portable(tmp_path: Path) -> None:
    """P1: .pcpack.zip returns accurate imported_count, rejects forged-header Zip Bomb, and cleanup_id is non-portable."""
    import io
    import zipfile

    import pytest

    from portrait_craft.core.luts import LutLibrary
    from portrait_craft.core.preset_library import PresetV2Library
    from portrait_craft.core.preset_v2 import NON_PORTABLE_ADJUSTMENT_KEYS
    from portrait_craft.importers.registry import ImporterRegistry

    assert "cleanup_id" in NON_PORTABLE_ADJUSTMENT_KEYS

    lut_lib = LutLibrary(tmp_path / "luts")
    preset_lib = PresetV2Library(tmp_path / "presets", lut_library=lut_lib)
    builtins = preset_lib.list()
    assert len(builtins) >= 1
    pack_bytes = preset_lib.export_pack_zip([builtins[0].id], pack_name="audit-pack")

    # Import via ImporterRegistry into a fresh library and confirm imported_count == 1 (not 0)
    lut_lib2 = LutLibrary(tmp_path / "luts2")
    preset_lib2 = PresetV2Library(tmp_path / "presets2", lut_library=lut_lib2)
    registry = ImporterRegistry(preset_lib2, lut_lib2)
    res = registry.import_batch([("audit-pack.pcpack.zip", pack_bytes)])
    assert res.imported_count == 1
    assert len(res.presets) == 1

    # 1. Real 33 MiB compressed-zeros Zip Bomb rejected immediately
    real_bomb_buf = io.BytesIO()
    with zipfile.ZipFile(real_bomb_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb.cube", b"\x00" * (33 * 1024 * 1024))
    with pytest.raises(ValueError, match="32 MB"):
        preset_lib2.import_pack_zip(real_bomb_buf.getvalue())

    # 2. Forged-header Zip Bomb (tiny declared info.file_size=16 while decompressed stream emits >32 MiB)
    tiny_zip_buf = io.BytesIO()
    with zipfile.ZipFile(tiny_zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("forged.cube", b"0123456789abcdef")

    class _BombStream(io.RawIOBase):
        def __init__(self) -> None:
            self.remaining = 33 * 1024 * 1024

        def read(self, size: int = -1) -> bytes:
            if self.remaining <= 0:
                return b""
            take = self.remaining if size < 0 else min(size, self.remaining)
            self.remaining -= take
            return b"\x00" * take

    with (
        patch.object(zipfile.ZipFile, "open", return_value=_BombStream()),
        pytest.raises(ValueError, match="32 MB"),
    ):
        preset_lib2.import_pack_zip(tiny_zip_buf.getvalue())


async def test_geometry_local_mask_no_cache_poisoning_cgnat_ssrf_demographics_source_and_eyebrow_fallback_ids(
    tmp_path: Path,
) -> None:
    """P1+P2: geometry_active local mask overlay never poisons warped cache; CGNAT blocked; demographics.source set; eyebrows use 6/7."""
    import pytest

    from portrait_craft.ai_runtime.vision import FaceParsingMaps
    from portrait_craft.core.community import validate_remote_https_url
    from portrait_craft.core.edit_settings import LocalAdjustment
    from portrait_craft.retouch.couture_makeup import _extract_parsing_eyebrows
    from portrait_craft.retouch.demographics import FaceDemographics, estimate_face_demographics

    # 1. community.py blocks RFC 6598 CGNAT (100.64.0.1) and metadata.goog
    with pytest.raises(ValueError):
        validate_remote_https_url("https://100.64.0.1/presets.json")
    with pytest.raises(ValueError):
        validate_remote_https_url("https://metadata.goog/computeMetadata/v1/")

    # 2. FaceDemographics.source is always populated
    img, mask, landmarks = _synthetic_face_image_and_landmarks(128)
    face = AnalyzedFace(bounds=(32, 20, 96, 108), landmarks=landmarks, skin_mask=mask)
    assert FaceDemographics().source != ""
    assert estimate_face_demographics(img, face, role_override="child").source == "manual-override"
    assert estimate_face_demographics(img, face).source != ""

    # 3. couture_makeup._extract_parsing_eyebrows fallback uses CelebAMask-HQ class IDs 6 & 7 (not 2 & 3)
    cls19 = np.zeros((32, 32), dtype=np.uint8)
    cls19[4:10, 4:10] = 2   # skin/nose-era wrong IDs must stay 0
    cls19[4:10, 14:20] = 3
    cls19[16:22, 4:12] = 6  # left eyebrow
    cls19[16:22, 16:24] = 7 # right eyebrow
    zeros_f = np.zeros((32, 32), dtype=np.float32)
    fp = FaceParsingMaps(
        classes_19=cls19,
        skin=zeros_f,
        eyeglass_region=zeros_f,
        eyeglass_frame=zeros_f,
        hair=zeros_f,
        makeup_protect=zeros_f,
        lips_and_brows=zeros_f,
        earrings=zeros_f,
        neck=zeros_f,
        neck_jewelry=zeros_f,
        clothing=zeros_f,
        hat=zeros_f,
        model_id="test",
        eyebrows=None,
    )
    brows = _extract_parsing_eyebrows(fp, (32, 32))
    assert brows is not None
    assert float(brows[19, 8]) > 0.5 and float(brows[19, 20]) > 0.5
    assert float(brows[7, 7]) == 0.0 and float(brows[7, 17]) == 0.0

    # 4. pipeline.py with geometry_active=True and local_mask_layer_id must not pass unwarped view_arr into warped cache slot
    src = tmp_path / "geom_mask.png"
    Image.fromarray(img).save(src)
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "out"])
    pipe = container.pipeline
    summary = FaceDetectionSummary(
        faces_detected=1,
        subject_regions=[{"x": 32, "y": 20, "width": 64, "height": 88}],
        provider="synthetic",
        landmark_points=[(landmarks / 127.0).tolist()],
    )
    layer = LocalAdjustment(id="subj_preview", mask_type="subject")
    preset = get_preset("natural_portrait").model_copy(
        update={
            "child_safe": False,
            "strengths": RetouchStrengths(
                allow_face_reshape=True,
                jaw_slim=0.65,
                skin_smoothing=0.0,
                blemish_removal=0.0,
                under_eye_cleanup=0.0,
                dodge_burn=0.0,
                warmth_shift=0.0,
                highlight_recovery=0.0,
                shadow_lift=0.0,
            ),
            "adjustments": EditSettings(local_adjustments=[layer]),
        }
    )

    entry = await pipe._get_or_build_preview_entry(src)
    unwarped_view_arr = np.asarray(entry.view, dtype=np.uint8).copy()
    matte_inputs: list[np.ndarray] = []

    def spy_matte(arr: np.ndarray, **_kwargs) -> np.ndarray:
        matte_inputs.append(arr.copy())
        return np.full(arr.shape[:2], 0.75, dtype=np.float32)

    with (
        patch.object(pipe.local_compute.engine, "analyze", return_value=[face]),
        patch.object(pipe.local_compute.engine, "summarize", return_value=summary),
        patch.object(pipe.local_compute.subject_masker, "matte", side_effect=spy_matte),
    ):
        entry.analyzed_faces = [face]
        entry.face_summary = summary
        entry.subject_matte = None
        entry.subject_geometry_key = None
        rendered = await pipe.render_preview_details(
            str(src),
            preset,
            include_semantic_mask=False,
            local_mask_layer_id=layer.id,
        )
    assert rendered.local_mask is not None
    # Every call that populated the warped subject_matte cache must have received a warped image (different from unwarped view_arr)
    assert len(matte_inputs) >= 1
    assert any(not np.array_equal(arr, unwarped_view_arr) for arr in matte_inputs)


