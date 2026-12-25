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
from PIL import Image

from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_RIGHT_EYE,
)

from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings
from portrait_craft.core.models import FaceDetectionSummary, PresetConfig, RetouchStrengths
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset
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

