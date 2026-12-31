"""Pixel-level tests for deterministic, independent per-person retouch settings."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.models import FaceEdit, FaceRetouchOverrides, PresetConfig
from portrait_craft.core.presets import get_preset, resolve_preset
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


def _faces(shape: tuple[int, ...]) -> list[AnalyzedFace]:
    faces = []
    for bounds in ((30, 35, 150, 205), (330, 35, 450, 205)):
        x0, y0, x1, y1 = bounds
        mask = np.zeros(shape[:2], dtype=np.uint8)
        mask[y0 + 8 : y1 - 8, x0 + 8 : x1 - 8] = 255
        mask = cv2.GaussianBlur(mask, (0, 0), 1.2)
        center = np.array([(x0 + x1) / 2, (y0 + y1) / 2], dtype=np.float32)
        landmarks = np.tile(center, (468, 1))
        faces.append(AnalyzedFace(landmarks=landmarks, skin_mask=mask, bounds=bounds))
    return faces


def _preset(*, face_edits: list[FaceEdit] | None = None, **strength_updates: float) -> PresetConfig:
    base = get_preset("natural_family")
    strengths = base.strengths.model_copy(
        update={
            "skin_smoothing": 0.0,
            "neutral_gray": 0.0,
            "skin_whitening": 0.0,
            "skin_tone_unify": 0.0,
            "body_skin_tone": 0.0,
            "jaw_slim": 0.0,
            "allow_face_reshape": False,
            "blemish_removal": 0.0,
            "shine_removal": 0.0,
            "eye_bag_removal": 0.0,
            "nasolabial_fold": 0.0,
            "fine_wrinkle_removal": 0.0,
            "smile_line_sculpt": 0.0,
            "under_eye_cleanup": 0.0,
            "dodge_burn": 0.0,
            "warmth_shift": 0.0,
            "highlight_recovery": 0.0,
            "shadow_lift": 0.0,
            "preserve_texture": 0.95,
            **strength_updates,
        }
    )
    return base.model_copy(update={"strengths": strengths, "face_edits": face_edits or []})


def _source() -> np.ndarray:
    return np.random.default_rng(93).integers(85, 165, (240, 480, 3), dtype=np.uint8)


class _TwoFaceAnalyzer(FaceAnalyzer):
    name = "two-synthetic-faces"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        left, right = _faces(image.shape)
        return [right, left]


def test_per_face_smoothing_changes_only_the_selected_person() -> None:
    source = _source()
    left, right = _faces(source.shape)
    engine = LocalRetouchEngine()
    summary = engine.summarize([right, left], source.shape, provider="synthetic")
    preset = _preset(
        face_edits=[FaceEdit(face_index=0, overrides=FaceRetouchOverrides(skin_smoothing=0.35))],
    )

    result = engine.retouch(Image.fromarray(source), preset, summary, faces=[right, left])
    output = np.asarray(result.image)

    assert summary.subject_regions[0]["x"] == 30
    assert np.any(output[left.skin_mask > 0] != source[left.skin_mask > 0])
    np.testing.assert_array_equal(output[right.skin_mask > 0], source[right.skin_mask > 0])
    skin_layer = next(layer for layer in result.layers if layer.kind == "retouch_skin")
    assert skin_layer.visible is True
    assert skin_layer.opacity > 0


@pytest.mark.parametrize("copy_pixels", [False, True])
def test_shared_face_inputs_cover_each_intersection_once(copy_pixels: bool) -> None:
    from portrait_craft.retouch.engine import _shared_face_inputs

    image = _source()
    before = image.copy()
    # Includes a fully coincident pair, a disjoint crop, and an excluded ROI.
    boxes = [(10, 5, 180, 160), (0, 0, 0, 0), (58, 23, 305, 155), (133, 8, 223, 185),
             (133, 8, 223, 185), (300, 30, 330, 170), (365, 15, 430, 150)]
    shared = _shared_face_inputs(image, boxes, copy_pixels=copy_pixels)
    if copy_pixels:
        image.fill(0)
    coverage = np.zeros(image.shape[:2], np.uint8)
    samples = {}
    for (x0, y0, x1, y1), tiles in zip(boxes, shared, strict=True):
        region = coverage[y0:y1, x0:x1]
        seen = np.zeros_like(region)
        for area, pixels in tiles:
            seen[area] += 1
            np.testing.assert_array_equal(pixels, before[y0:y1, x0:x1][area])
            assert np.shares_memory(image, pixels) != copy_pixels
            samples[id(pixels)] = pixels
        np.testing.assert_array_equal(seen, region > 0)
        region += 1
    assert sum(a.nbytes for a in samples.values()) == np.count_nonzero(coverage > 1) * 3


@pytest.mark.parametrize("subjects", [2, 3])
def test_overlapping_faces_use_independent_inputs_and_keep_edited_margins(
    subjects: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import engine as engine_module

    image = _source()
    # The first detail lies in every following crop's margin.
    boxes = [(50, 45, 190, 195), (182, 45, 322, 195), (193, 67, 333, 217)][:subjects]
    faces = []
    for x0, y0, x1, y1 in boxes:
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[y0 + 14 : y1 - 14, x0 + 14 : x1 - 14] = 255
        center = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)
        faces.append(AnalyzedFace(np.tile(center, (468, 1)), mask, (x0, y0, x1, y1)))

    visited = []
    expected = image.copy()

    def feature(crop: np.ndarray, landmarks: np.ndarray, strengths: object) -> np.ndarray:
        i = len(visited)
        left, top, right, bottom = engine_module.face_crop_bounds(faces[i], image.shape)
        # A crop-level model must see the same source pixels regardless of preceding edits.
        np.testing.assert_array_equal(crop, image[top:bottom, left:right])
        visited.append(i)
        x, y = ((173, 94), (240, 105), (280, 152))[i]
        out = crop.copy()
        out[y - top : y - top + 4, x - left : x - left + 4] = 230 - 10 * i
        expected[y : y + 4, x : x + 4] = 230 - 10 * i
        return out

    monkeypatch.setattr(engine_module, "apply_facial_features", feature)
    engine = LocalRetouchEngine()
    summary = engine.summarize(faces, image.shape, provider="synthetic")
    result = engine.retouch(Image.fromarray(image), _preset(), summary, faces=faces[::-1])
    assert visited == list(range(subjects))
    np.testing.assert_array_equal(np.asarray(result.image), expected)


def test_per_face_zero_light_disables_local_light_for_that_person_only() -> None:
    source = _source() // 2
    left, right = _faces(source.shape)
    engine = LocalRetouchEngine()
    summary = engine.summarize([right, left], source.shape, provider="synthetic")
    preset = _preset(
        dodge_burn=0.9,
        shadow_lift=0.4,
        face_edits=[FaceEdit(face_index=1, overrides=FaceRetouchOverrides(dodge_burn=0.0))],
    )

    result = engine.retouch(Image.fromarray(source), preset, summary, faces=[right, left])
    output = np.asarray(result.image)

    left_delta = output[left.skin_mask > 0].astype(float) - source[left.skin_mask > 0]
    assert float(np.mean(left_delta)) > 0.1
    np.testing.assert_array_equal(output[right.skin_mask > 0], source[right.skin_mask > 0])


def test_face_edit_validation_preserves_child_safety_and_unique_indices() -> None:
    unsafe = FaceEdit(face_index=0, overrides=FaceRetouchOverrides(skin_smoothing=0.8))
    with pytest.raises(ValueError, match="per-face skin_smoothing"):
        resolve_preset("child_safe", face_edits=[unsafe])

    duplicate = FaceEdit(face_index=0, overrides=FaceRetouchOverrides(dodge_burn=0.3))
    with pytest.raises(ValueError, match="only one local override"):
        resolve_preset("natural_family", face_edits=[duplicate, duplicate])


async def test_preview_regions_keep_left_to_right_identity(tmp_path: Path) -> None:
    source = _source()
    source_path = tmp_path / "two-people.png"
    Image.fromarray(source).save(source_path)
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path / "exports"],
        local_compute=LocalComputeProvider(
            face_analyzer=_TwoFaceAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        ),
    )
    preset = _preset(
        face_edits=[FaceEdit(face_index=0, overrides=FaceRetouchOverrides(skin_smoothing=0.35))],
    )

    before, after, count, regions = await container.pipeline.render_preview(str(source_path), preset)
    before_pixels = np.asarray(before)
    after_pixels = np.asarray(after)
    left, right = _faces(source.shape)

    assert count == 2
    details = await container.pipeline.render_preview_details(str(source_path), preset)
    assert details.bodies == 0
    assert details.body_face_indices == []
    assert [region.face_index for region in regions] == [0, 1]
    assert regions[0].x < regions[1].x
    assert all(0 <= region.x <= 1 and 0 <= region.width <= 1 for region in regions)
    assert np.any(after_pixels[left.skin_mask > 0] != before_pixels[left.skin_mask > 0])
    np.testing.assert_array_equal(
        after_pixels[right.skin_mask > 0],
        before_pixels[right.skin_mask > 0],
    )
