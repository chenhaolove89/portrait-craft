"""Tests for P0/P1/P2 retouch upgrades: specials, texture inpaint, cache, region match, PSD."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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

from portrait_craft.adapters.photocraft import PhotoCraftAdapter, PsdLayerArtifact
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.edit_intents import propose_recipe_changes
from portrait_craft.core.edit_settings import DodgeBurnStroke, ManualLiquifyStroke
from portrait_craft.core.models import (
    ColorMatchSettings,
    ExportRecipe,
    FaceEdit,
    FaceRetouchOverrides,
    LayerPlan,
    RetouchStrengths,
)
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.color_match import prepare_color_match
from portrait_craft.retouch.dodge_burn import (
    apply_manual_dodge_burn,
    merge_manual_offset_into_psd_gray,
)
from portrait_craft.retouch.face import (
    FACE_OVAL,
    AnalyzedFace,
    FaceAnalyzer,
    LandmarkSkinMaskBuilder,
)
from portrait_craft.retouch.inpaint import texture_preserving_inpaint
from portrait_craft.retouch.lighting import _polyline_field, apply_local_lighting
from portrait_craft.retouch.liquify import warp_mask_by_displacement
from portrait_craft.retouch.portrait_specials import (
    LEFT_LOWER_LID,
    LEFT_NASOLABIAL,
    RIGHT_LOWER_LID,
    RIGHT_NASOLABIAL,
    limit_skin_shadow_artifacts,
    reduce_eye_bags,
    remove_facial_shine,
    soften_nasolabial_folds,
)
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


def _feature_ellipse(
    landmarks: np.ndarray,
    indices: list[int] | tuple[int, ...],
    center: tuple[float, float],
    radii: tuple[float, float],
) -> None:
    angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
    landmarks[indices, 0] = center[0] + np.cos(angles) * radii[0]
    landmarks[indices, 1] = center[1] + np.sin(angles) * radii[1]


def _rich_landmarks(roll_deg: float = 0.0) -> np.ndarray:
    landmarks = np.tile(np.array([150.0, 150.0], dtype=np.float32), (478, 1))
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    landmarks[list(FACE_OVAL), 0] = 150 + np.cos(angles) * 86
    landmarks[list(FACE_OVAL), 1] = 150 + np.sin(angles) * 104
    for connections, center in (
        (FACEMESH_RIGHT_EYE, (112.0, 134.0)),
        (FACEMESH_LEFT_EYE, (188.0, 134.0)),
    ):
        indices = sorted({i for edge in connections for i in edge})
        _feature_ellipse(landmarks, indices, center, (18.0, 7.0))
    for connections, center in (
        (FACEMESH_RIGHT_EYEBROW, (112.0, 112.0)),
        (FACEMESH_LEFT_EYEBROW, (188.0, 112.0)),
    ):
        indices = sorted({i for edge in connections for i in edge})
        _feature_ellipse(landmarks, indices, center, (21.0, 4.0))
    lip_indices = sorted({i for edge in FACEMESH_LIPS for i in edge})
    _feature_ellipse(landmarks, lip_indices, (150.0, 198.0), (26.0, 9.0))

    # Populate canonical lower eyelids and nasolabial fold arcs cleanly.
    for lid_indices, cx in ((RIGHT_LOWER_LID, 112.0), (LEFT_LOWER_LID, 188.0)):
        xs = np.linspace(cx - 18.0, cx + 18.0, len(lid_indices))
        ys = 141.0 + 2.0 * np.sin(np.linspace(0, np.pi, len(lid_indices)))
        landmarks[list(lid_indices), 0] = xs
        landmarks[list(lid_indices), 1] = ys

    landmarks[list(RIGHT_NASOLABIAL)] = np.array(
        [[134, 173], [128, 180], [123, 189], [119, 198], [118, 208]], dtype=np.float32
    )
    landmarks[list(LEFT_NASOLABIAL)] = np.array(
        [[166, 173], [172, 180], [177, 189], [181, 198], [182, 208]], dtype=np.float32
    )

    if roll_deg != 0.0:
        rad = np.deg2rad(roll_deg)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype=np.float32)
        center = np.array([150.0, 150.0], dtype=np.float32)
        landmarks = (landmarks - center) @ rot.T + center
    return landmarks


def test_shine_removal_attenuates_specular_hotspot_and_preserves_outside_and_texture() -> None:
    rng = np.random.default_rng(7)
    landmarks = _rich_landmarks()
    face = LandmarkSkinMaskBuilder().build((300, 300, 3), landmarks)
    base = np.full((300, 300, 3), (186.0, 138.0, 112.0), dtype=np.float32)
    base += rng.normal(0.0, 3.0, base.shape).astype(np.float32)
    # Add a glossy desaturated oil highlight on the forehead.
    yy, xx = np.mgrid[0:300, 0:300].astype(np.float32)
    glare = np.exp(-((xx - 150.0) ** 2 + (yy - 90.0) ** 2) / (2 * 10.0**2))
    base = base * (1.0 - glare[..., None] * 0.78) + np.array([248.0, 244.0, 240.0]) * (
        glare[..., None] * 0.78
    )
    image = np.rint(np.clip(base, 0, 255)).astype(np.uint8)

    edited = remove_facial_shine(image, face.skin_mask, landmarks, strength=0.85)

    assert float(edited[90, 150].mean()) < float(image[90, 150].mean()) - 8.0
    source_l = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[:, :, 0]
    edited_l = cv2.cvtColor(edited.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[:, :, 0]
    assert float((source_l - edited_l).max()) <= 10.0
    # Restores warm skin chroma on the shiny peak rather than turning it gray.
    assert (int(edited[90, 150, 0]) - int(edited[90, 150, 2])) > (
        int(image[90, 150, 0]) - int(image[90, 150, 2])
    )
    np.testing.assert_array_equal(edited[face.skin_mask == 0], image[face.skin_mask == 0])


def test_stacked_skin_edits_do_not_outline_a_protected_dark_crease() -> None:
    source = np.full((100, 160, 3), 165, dtype=np.uint8)
    source[:, 80:82] = 125
    edited = source.copy()
    edited[:, 25:80] += 40
    edited[:, 82:140] += 40

    result = limit_skin_shadow_artifacts(source, edited, face_width=160.0)

    assert int(result[50, 79, 0]) - int(result[50, 80, 0]) <= 50
    np.testing.assert_array_equal(result[:, 80:82], source[:, 80:82])
    np.testing.assert_array_equal(result[:, 50], edited[:, 50])
    np.testing.assert_array_equal(result[:, :18], source[:, :18])


def test_eye_bag_reduction_lifts_tear_trough_and_neutralizes_dark_circle_chroma() -> None:
    landmarks = _rich_landmarks()
    face = LandmarkSkinMaskBuilder().build((300, 300, 3), landmarks)
    image = np.full((300, 300, 3), (194, 146, 120), dtype=np.uint8)
    # Paint dark bluish-purple tear troughs below both eyes.
    for cx in (112, 188):
        cv2.ellipse(image, (cx, 151), (15, 4), 0, 0, 360, (132, 102, 106), -1)

    edited = reduce_eye_bags(image, landmarks, face.skin_mask, strength=0.85)

    for cx in (112, 188):
        assert float(edited[151, cx].mean()) > float(image[151, cx].mean()) + 6.0
        # Warmth (R - B) recovers toward surrounding cheek skin.
        assert (int(edited[151, cx, 0]) - int(edited[151, cx, 2])) > (
            int(image[151, cx, 0]) - int(image[151, cx, 2])
        )
    # Eye interiors and outside skin remain untouched.
    np.testing.assert_array_equal(edited[134, 112], image[134, 112])
    np.testing.assert_array_equal(edited[face.skin_mask == 0], image[face.skin_mask == 0])


def test_nasolabial_fold_softening_lifts_creases_without_touching_lips() -> None:
    landmarks = _rich_landmarks()
    face = LandmarkSkinMaskBuilder().build((300, 300, 3), landmarks)
    image = np.full((300, 300, 3), (196, 148, 122), dtype=np.uint8)
    lip_hull = cv2.convexHull(
        np.rint(landmarks[sorted({i for e in FACEMESH_LIPS for i in e})]).astype(np.int32)
    )
    cv2.fillConvexPoly(image, lip_hull, (165, 72, 74))
    cv2.polylines(image, [np.rint(landmarks[list(RIGHT_NASOLABIAL)]).astype(np.int32)], False, (132, 92, 78), 3)
    cv2.polylines(image, [np.rint(landmarks[list(LEFT_NASOLABIAL)]).astype(np.int32)], False, (132, 92, 78), 3)

    edited = soften_nasolabial_folds(image, landmarks, face.skin_mask, strength=0.85)

    assert float(edited[189, 123].mean()) > float(image[189, 123].mean()) + 5.0
    assert float(edited[189, 177].mean()) > float(image[189, 177].mean()) + 5.0
    np.testing.assert_array_equal(edited[198, 150], image[198, 150])
    np.testing.assert_array_equal(edited[face.skin_mask == 0], image[face.skin_mask == 0])


def test_dodge_burn_stroke_rows_match_full_blur_at_boundaries() -> None:
    shape = (251, 317)
    for points in (
        [(110, 122), (114, 143), (112, 155)],
        [(-12, 1), (70, 5), (86, 22)],
        [(281, 234), (293, 256)],
        [(40, -50), (56, -38)],
    ):
        for sigma in (0.8, 5.9, 14.4, 26.5):
            pts = np.asarray(points, dtype=np.float32)
            canvas = np.zeros(shape, dtype=np.float32)
            cv2.polylines(
                canvas, [np.rint(pts).astype(np.int32)], False, 1.0,
                max(1, round(sigma * 0.6)), lineType=cv2.LINE_AA,
            )
            expected = cv2.GaussianBlur(canvas, (0, 0), sigma)
            if expected.max() > 1e-5:
                expected /= expected.max()
            np.testing.assert_array_equal(_polyline_field(shape, pts, sigma), expected)


def test_under_eye_lighting_follows_head_roll_angle() -> None:
    landmarks = _rich_landmarks(roll_deg=25.0)
    face = LandmarkSkinMaskBuilder().build((300, 300, 3), landmarks)
    image = np.full((300, 300, 3), 115, dtype=np.uint8)

    edited = apply_local_lighting(
        image,
        landmarks,
        face.skin_mask,
        under_eye_strength=1.0,
        face_light_strength=0.0,
        background_luma=0.5,
    )
    # Rotated eye centers shifted along roll; both under-eye regions lift inside skin mask.
    diff = edited.astype(np.int16) - image.astype(np.int16)
    assert np.count_nonzero(diff[:, :, 0] > 3) > 80
    np.testing.assert_array_equal(edited[face.skin_mask == 0], image[face.skin_mask == 0])


def test_texture_preserving_inpaint_keeps_grain_on_textured_skin_and_clean_on_flat() -> None:
    flat = np.full((80, 80, 3), (180, 140, 120), dtype=np.uint8)
    cv2.circle(flat, (40, 40), 4, (90, 50, 40), -1)
    mask = np.zeros((80, 80), dtype=np.uint8)
    cv2.circle(mask, (40, 40), 5, 255, -1)
    flat_healed = texture_preserving_inpaint(flat, mask, 5.0)
    assert np.allclose(flat_healed[40, 40], (180, 140, 120), atol=4)

    rng = np.random.default_rng(19)
    textured = np.clip(
        flat.astype(np.float32) + rng.normal(0.0, 5.5, flat.shape), 0, 255
    ).astype(np.uint8)
    cv2.circle(textured, (40, 40), 4, (85, 45, 38), -1)
    textured_healed = texture_preserving_inpaint(textured, mask, 5.0)
    hole = mask > 0
    # Reconstructed hole retains micro-texture variance instead of collapsing to zero.
    assert float(np.std(textured_healed[hole, 0])) > 1.2
    assert float(textured_healed[40, 40, 0]) > 145.0


def test_engine_and_provider_run_specials_before_float32_neutral_gray() -> None:
    landmarks = _rich_landmarks()
    face = LandmarkSkinMaskBuilder().build((300, 300, 3), landmarks)
    image_u8 = np.full((300, 300, 3), (186, 140, 118), dtype=np.uint8)
    cv2.circle(image_u8, (150, 90), 8, (248, 246, 242), -1)
    cv2.ellipse(image_u8, (112, 151), (14, 4), 0, 0, 360, (128, 98, 102), -1)

    class _SingleFace(FaceAnalyzer):
        name = "single-face"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face]

    provider = LocalComputeProvider(face_analyzer=_SingleFace(), body_analyzer=StaticBodyAnalyzer())
    preset = get_preset("studio_portrait").model_copy(
        update={
            "strengths": RetouchStrengths(
                blemish_removal=0.5,
                shine_removal=0.8,
                eye_bag_removal=0.8,
                nasolabial_fold=0.6,
                neutral_gray=0.7,
                skin_smoothing=0.0,
                under_eye_cleanup=0.0,
                dodge_burn=0.0,
                shadow_lift=0.0,
                highlight_recovery=0.0,
                warmth_shift=0.0,
            ),
            "face_edits": [FaceEdit(face_index=0, overrides=FaceRetouchOverrides(shine_removal=0.9))],
        }
    )
    working = WorkingImage.from_image(Image.fromarray(image_u8))
    summary = provider.inspect_image(Image.fromarray(image_u8))
    gray_capture: list[np.ndarray] = []
    rendered, layers = provider.retouch_precision(
        working, preset, summary, capture_gray_canvas=gray_capture,
    )
    kinds = [layer.kind for layer in layers]
    assert "retouch_specials" in kinds
    assert "neutral_gray" in kinds
    # Neutral gray layer appears after blemish + specials in the ordered stack.
    assert kinds.index("retouch_blemish") < kinds.index("retouch_specials") < kinds.index("neutral_gray")
    assert len(gray_capture) == 1
    assert gray_capture[0].shape == image_u8.shape
    assert rendered.rgb.dtype == np.float32


def test_neutral_gray_aligns_with_unwarped_masks_before_face_reshape() -> None:
    landmarks = _rich_landmarks()
    face = LandmarkSkinMaskBuilder().build((300, 300, 3), landmarks)
    # Paint a blotchy skin patch on the cheek and distinct iris pixels inside the right eye.
    image_u8 = np.full((300, 300, 3), (188, 142, 118), dtype=np.uint8)
    cv2.circle(image_u8, (150, 172), 20, (140, 102, 84), -1)
    cv2.circle(image_u8, (112, 134), 6, (40, 70, 160), -1)

    class _SingleFace(FaceAnalyzer):
        name = "single-face"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face]

    provider = LocalComputeProvider(face_analyzer=_SingleFace(), body_analyzer=StaticBodyAnalyzer())
    base_preset = get_preset("studio_portrait").model_copy(
        update={
            "strengths": RetouchStrengths(
                blemish_removal=0.0,
                skin_smoothing=0.0,
                under_eye_cleanup=0.0,
                dodge_burn=0.0,
                shadow_lift=0.0,
                highlight_recovery=0.0,
                warmth_shift=0.0,
                neutral_gray=0.0,
                allow_face_reshape=True,
                eye_size=0.9,
            ),
        }
    )
    gray_and_reshape = base_preset.model_copy(
        update={"strengths": base_preset.strengths.model_copy(update={"neutral_gray": 0.85})}
    )

    working = WorkingImage.from_image(Image.fromarray(image_u8))
    summary = provider.inspect_image(Image.fromarray(image_u8))
    only_reshape, _ = provider.retouch_precision(working, base_preset, summary)
    both, layers = provider.retouch_precision(working, gray_and_reshape, summary)

    reshape_layer = next(layer for layer in layers if layer.kind == "face_reshape")
    assert reshape_layer.visible is True
    assert reshape_layer.opacity == pytest.approx(0.9)

    # Enlarged eye interior must keep identical warped pixel values because neutral gray
    # ran against exact pre-warp feature exclusions before applying eye_size warp.
    eye_region = both.rgb[129:140, 107:118]
    expected_eye_region = only_reshape.rgb[129:140, 107:118]
    np.testing.assert_allclose(eye_region, expected_eye_region, atol=5e-4)

    # Cheek blotch outside the eyes is lifted by neutral gray.
    assert float(both.rgb[172, 150].mean()) > float(only_reshape.rgb[172, 150].mean()) + 0.02


def test_exported_gray_follows_liquify_before_manual_dodge_and_burn() -> None:
    face = LandmarkSkinMaskBuilder().build((300, 300, 3), _rich_landmarks())
    pixels = np.full((300, 300, 3), (188, 142, 118), dtype=np.uint8)
    cv2.circle(pixels, (146, 172), 12, (142, 99, 80), -1)
    image = WorkingImage.from_image(Image.fromarray(pixels))
    original = image.rgb.copy()
    provider = LocalComputeProvider(body_analyzer=StaticBodyAnalyzer())
    summary = provider.engine.summarize([face], pixels.shape, provider="test", bodies=[])
    preset = get_preset("studio_portrait").model_copy(deep=True)
    preset.strengths = RetouchStrengths(
        blemish_removal=0, skin_smoothing=0, under_eye_cleanup=0, dodge_burn=0,
        shadow_lift=0, highlight_recovery=0, warmth_shift=0, neutral_gray=0.9,
    )

    def capture(geometry=None):
        canvas = []
        out, _ = provider.retouch_precision(
            image, preset, summary, faces=[face], bodies=[],
            capture_gray_canvas=canvas, capture_geometry_outputs=geometry,
        )
        assert len(canvas) == 1
        np.testing.assert_array_equal(image.rgb, original)
        return out.rgb, canvas[0]

    _, before = capture()
    preset.adjustments.liquify_strokes = [
        ManualLiquifyStroke(points=[(0.45, 0.57), (0.57, 0.57)], radius=0.19, strength=0.9),
    ]
    geometry = {}
    moved, gray = capture(geometry)
    expected = warp_mask_by_displacement(before[..., 0], geometry["displacement_patch"])
    assert np.count_nonzero(expected != before[..., 0]) > 50
    np.testing.assert_array_equal(gray, np.repeat(expected[..., None], 3, axis=2))

    # The manual stroke is already in output coordinates. Apply it only once,
    # even when no other caller has requested the displacement field.
    strokes = [DodgeBurnStroke(points=[(0.51, 0.56)], radius=0.06, flow=0.7)]
    preset.adjustments.dodge_burn_strokes = strokes
    painted, combined = capture()
    target, offset = apply_manual_dodge_burn(moved, strokes)
    assert offset is not None
    np.testing.assert_array_equal(painted, target)
    np.testing.assert_array_equal(combined, merge_manual_offset_into_psd_gray(gray, offset))
    without_psd, _ = provider.retouch_precision(image, preset, summary, faces=[face], bodies=[])
    np.testing.assert_array_equal(without_psd.rgb, painted)


async def test_preview_cache_reuses_decoded_analysis_and_invalidates_on_change(tmp_path: Path) -> None:
    calls = 0

    class _CountingFaceAnalyzer(FaceAnalyzer):
        name = "counting-analyzer"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            nonlocal calls
            calls += 1
            return []

    source = tmp_path / "sample.png"
    Image.new("RGB", (160, 120), (140, 120, 110)).save(source)
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path / "out"],
        local_compute=LocalComputeProvider(
            face_analyzer=_CountingFaceAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        ),
    )
    preset = get_preset("natural_family")
    await container.pipeline.render_preview_details(str(source), preset)
    await container.pipeline.render_preview_details(str(source), preset)
    assert calls == 1

    # Rewriting file with a different size invalidates the cache.
    Image.new("RGB", (200, 150), (160, 120, 100)).save(source)
    await container.pipeline.render_preview_details(str(source), preset)
    assert calls == 2


async def test_depth_and_subject_inference_use_unedited_pixels_in_preview_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.ai_runtime.cache import compute_array_sha256
    from portrait_craft.core.edit_settings import EditSettings

    image = np.full((120, 160, 3), (140, 120, 110), dtype=np.uint8)
    source = tmp_path / "portrait.png"
    Image.fromarray(image).save(source)
    source_hash = compute_array_sha256(image)
    calls: list[str] = []

    class _Subject:
        def matte(self, pixels: np.ndarray, *, source_sha256: str | None = None) -> np.ndarray:
            np.testing.assert_array_equal(pixels, image)
            assert source_sha256 is None or source_sha256 == source_hash
            calls.append("matte")
            return np.full(pixels.shape[:2], 0.5, dtype=np.float32)

    def depth_map(pixels: np.ndarray, *, source_sha256: str | None = None) -> np.ndarray:
        np.testing.assert_array_equal(pixels, image)
        assert source_sha256 is None or source_sha256 == source_hash
        calls.append("depth")
        return np.full(pixels.shape[:2], 0.5, dtype=np.float32)

    local = LocalComputeProvider(body_analyzer=StaticBodyAnalyzer())
    local.subject_masker = _Subject()  # type: ignore[assignment]
    monkeypatch.setattr(local, "depth_map", depth_map)
    monkeypatch.setattr(
        local, "color_grade_precision",
        lambda view, _preset: WorkingImage(np.clip(view.rgb + 0.2, 0.0, 1.0)),
    )
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path], local_compute=local)
    preset = get_preset("natural_family").model_copy(
        update={"adjustments": EditSettings(background_blur=0.4, background_blur_mode="depth_3d")},
    )
    preview = await container.pipeline.render_preview_details(str(source), preset, include_semantic_mask=False)
    _before, exported = await container.pipeline.render_full_precision_pair(source, preset)
    assert calls == ["matte", "depth", "matte", "depth"]
    np.testing.assert_array_equal(np.asarray(preview.after), np.asarray(exported.to_image()))


async def test_preview_cache_invalidates_semantic_mattes_when_geometry_changes(
    tmp_path: Path,
) -> None:
    subject_calls = 0
    clothing_calls = 0

    class _NoFace(FaceAnalyzer):
        name = "no-face"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return []

    class _CountingSubject:
        backend_name = "counting-subject"

        def matte(self, image: np.ndarray) -> np.ndarray:
            nonlocal subject_calls
            subject_calls += 1
            return np.ones(image.shape[:2], dtype=np.float32)

    class _CountingClothing:
        available = True

        def matte(self, image: np.ndarray, *, include_body_skin: bool = False) -> Any:
            del include_body_skin
            from portrait_craft.retouch.clothing import SemanticMatte

            nonlocal clothing_calls
            clothing_calls += 1
            shape = image.shape[:2]
            return SemanticMatte(
                clothing=np.ones(shape, dtype=np.float32),
                person=np.ones(shape, dtype=np.float32),
                clothing_coverage=1.0,
            )

    source = tmp_path / "portrait.png"
    Image.new("RGB", (120, 90), (140, 120, 110)).save(source)
    local = LocalComputeProvider(
        face_analyzer=_NoFace(),
        body_analyzer=StaticBodyAnalyzer(),
        clothing_segmenter=_CountingClothing(),  # type: ignore[arg-type]
    )
    local.subject_masker = _CountingSubject()  # type: ignore[assignment]
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path / "out"],
        local_compute=local,
    )

    from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings

    base_preset = get_preset("studio_portrait").model_copy(
        update={
            "adjustments": EditSettings(
                subject=ColorAdjustments(exposure=0.1),
                clothing=ColorAdjustments(exposure=0.1),
            ),
        }
    )
    await container.pipeline.render_preview_details(str(source), base_preset)
    # Non-geometry color tweaks should reuse cached mattes.
    color_tweaked = base_preset.model_copy(
        update={
            "adjustments": EditSettings(
                subject=ColorAdjustments(exposure=0.25),
                clothing=ColorAdjustments(exposure=0.2),
            ),
        }
    )
    await container.pipeline.render_preview_details(str(source), color_tweaked)
    assert subject_calls == 1
    assert clothing_calls == 1

    # Enabling body geometry invalidates cached subject and clothing mattes.
    warped = color_tweaked.model_copy(
        update={
            "strengths": color_tweaked.strengths.model_copy(
                update={"allow_body_reshape": True, "waist_slim": 0.45},
            ),
        }
    )
    await container.pipeline.render_preview_details(str(source), warped)
    assert subject_calls == 2
    assert clothing_calls == 2


def test_region_aware_color_match_transfers_subject_and_background_separately() -> None:
    ref = np.zeros((120, 120, 3), dtype=np.uint8)
    ref[:, :60] = (210, 150, 120)  # warm foreground
    ref[:, 60:] = (45, 75, 130)  # cool blue background
    ref_subj = np.zeros((120, 120), dtype=np.float32)
    ref_subj[:, :60] = 1.0

    target = np.zeros((120, 120, 3), dtype=np.uint8)
    target[:, :60] = (140, 135, 130)
    target[:, 60:] = (150, 145, 130)

    settings = ColorMatchSettings(
        reference_path="ref.jpg",
        strength=1.0,
        protect_skin=False,
        region_match=True,
    )
    prepared = prepare_color_match(Image.fromarray(ref), settings, reference_subject=ref_subj)
    matched = np.asarray(prepared.apply(Image.fromarray(target), subject_mask=ref_subj))
    # Left half shifts warm (R > B), right half shifts cool (B > R).
    assert int(matched[60, 30, 0]) > int(matched[60, 30, 2]) + 30
    assert int(matched[60, 90, 2]) > int(matched[60, 90, 0]) + 30


async def test_photocraft_multilayer_psd_places_stage_artifacts_and_sets_blend_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cli = tmp_path / "photocraft-cli.exe"
    fake_cli.write_text("stub")
    adapter = PhotoCraftAdapter(cli_path=fake_cli)

    work = tmp_path / "work"
    work.mkdir()
    base = work / "base.png"
    retouch = work / "retouch.png"
    gray = work / "gray.png"
    final = work / "final.png"
    for p in (base, retouch, gray, final):
        p.write_bytes(b"png")
    out_psd = tmp_path / "out" / "layered.psd"

    captured_requests: list[dict[str, Any]] = []

    async def fake_serve_rpc(requests: Any, **kwargs: Any) -> list[dict[str, Any]]:
        captured_requests.extend(requests)
        out_psd.parent.mkdir(parents=True, exist_ok=True)
        out_psd.write_bytes(b"8BPS-layered")
        return [{"id": r["id"], "ok": True, "result": {}} for r in requests]

    monkeypatch.setattr(adapter, "serve_rpc", fake_serve_rpc)

    res = await adapter.assemble_layered_psd(
        base_image_path=base,
        retouched_image_path=final,
        output_psd_path=out_psd,
        layer_plans=[LayerPlan(name="Neutral Gray", kind="neutral_gray")],
        extra_layers=[
            PsdLayerArtifact(path=retouch, name="Portrait Retouch & Skin"),
            PsdLayerArtifact(
                path=gray,
                name="Neutral Gray Dodge & Burn",
                blend_mode="SoftLight",
                opacity=0.85,
                visible=False,
            ),
            PsdLayerArtifact(path=final, name="Color Grade & Final"),
        ],
    )
    assert res["placed_layers"] == 3
    methods = [r["method"] for r in captured_requests]
    assert methods.count("doc.place") == 3
    prop_calls = [r for r in captured_requests if r["method"] == "engine.execute"]
    assert len(prop_calls) == 1
    assert prop_calls[0]["params"]["command"] == "layer.setProps"
    assert prop_calls[0]["params"]["params"] == {
        "blend": "SoftLight",
        "opacity": 0.85,
        "visible": False,
    }


def test_edit_intents_support_shine_eye_bags_nasolabial_and_neutral_gray() -> None:
    recipe = ExportRecipe(preset="natural_family")
    proposal, changes = propose_recipe_changes(recipe, "帮我祛油光、淡化眼袋和法令纹，再加一点中性灰匀肤")
    assert proposal.strength_overrides["shine_removal"] > 0
    assert proposal.strength_overrides["eye_bag_removal"] > 0
    assert proposal.strength_overrides["nasolabial_fold"] > 0
    assert proposal.strength_overrides["neutral_gray"] > 0
    assert len(changes) >= 4
    # Confirm JSON serializable cleanly.
    json.dumps(proposal.model_dump(mode="json"))
