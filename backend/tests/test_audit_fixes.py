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
