"""Protection travels with a subject across the AI grade, crop and detail passes."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from portrait_craft.compute.local_provider import (
    LocalComputeProvider,
    build_grade_skin_matte,
    grade_portrait_precision,
)
from portrait_craft.core import proofs
from portrait_craft.core.edit_settings import BrushStroke, ColorAdjustments
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import resolve_preset
from portrait_craft.retouch.adjustments import _adjust_color
from portrait_craft.retouch.brush import render_protect_mask
from portrait_craft.retouch.face import AnalyzedFace, color_match_skin_mask
from portrait_craft.retouch.liquify import (
    DisplacementPatch,
    aligned_protect_region,
    warp_mask_by_displacement,
)


@pytest.mark.parametrize("count", [1, 2, 12])
def test_color_match_merges_read_only_face_masks_in_full_and_cropped_views(count: int) -> None:
    rng = np.random.default_rng(762)
    points = np.zeros((478, 2), dtype=np.float32)
    masks = rng.integers(0, 256, (count, 109, 286), dtype=np.uint8)[:, :, ::2]
    masks[:, 0, 0] = 0
    masks[-1, -1, -1] = 255
    masks.setflags(write=False)
    faces = [AnalyzedFace(points, m, (0, 0, 143, 109)) for m in masks]
    expected = np.maximum.reduce(masks).astype(np.float32) / 255.0
    merged = color_match_skin_mask(faces)
    assert merged.dtype == np.float32 and merged.flags.writeable
    np.testing.assert_array_equal(merged, expected)
    for box in ((0, 0, 1, 1), (21, 57, 99, 86), (132, 99, 143, 109)):
        x0, y0, x1, y1 = box
        crop = color_match_skin_mask(faces, region=box)
        assert crop.base is None and not np.shares_memory(crop, masks)
        np.testing.assert_array_equal(crop, expected[y0:y1, x0:x1])


@pytest.mark.parametrize("peak", [0, 1, 10, 11, 255])
def test_crop_matte_keeps_full_frame_skin_decision_and_feather(peak: int) -> None:
    shape = (331, 461)
    points = np.zeros((478, 2), dtype=np.float32)
    first = np.zeros(shape, dtype=np.uint8)
    second = np.zeros_like(first)
    first[2, 5] = peak
    second[170, 219] = peak
    faces = [AnalyzedFace(points, m, (0, 0, 461, 331)) for m in (first, second)]
    for wide in (False, True):
        if wide:
            first[115:200, 222:260] = peak
            second[151:294, 256:271] = peak
        merged = np.maximum(first, second).astype(np.float32) * np.float32(1.0 / 255.0)
        full = np.clip(cv2.GaussianBlur(merged, (0, 0), 2.5), 0.0, 1.0)
        if float(full.max()) > 0.001:
            np.testing.assert_array_equal(build_grade_skin_matte(faces, shape), full)
        for box in ((0, 0, 11, 21), (210, 160, 214, 170), (195, 156, 299, 215), (400, 320, 461, 331)):
            a, b, c, d = box
            mask = build_grade_skin_matte(faces, shape, region=box)
            if float(full.max()) <= 0.001:
                assert mask is None
                continue
            assert mask is not None
            np.testing.assert_array_equal(mask, full[b:d, a:c])
            if peak >= 11:
                backing = mask if mask.base is None else mask.base
                assert backing.size <= (d - b + 20) * (c - a + 20)


@pytest.mark.parametrize("width", [49, 192, 235, 1047])
def test_crop_skin_matte_matches_export_at_irregular_row_ends(width: int) -> None:
    rng = np.random.default_rng(645)
    shape = (67, width)
    points = np.zeros((478, 2), dtype=np.float32)
    masks = rng.integers(0, 256, (2, *shape), dtype=np.uint8)[:, :, ::-1]
    masks.setflags(write=False)
    faces = [AnalyzedFace(points, m, (0, 0, width, shape[0])) for m in masks]
    merged = np.maximum.reduce(masks).astype(np.float32) * np.float32(1.0 / 255.0)
    full = cv2.GaussianBlur(merged, (0, 0), 2.5)
    for left, right in ((width - 1, width), (width - 29, width), (13, width - 1), (11, 16)):
        crop = build_grade_skin_matte(faces, shape, region=(left, 17, right, 60))
        assert crop is not None
        np.testing.assert_array_equal(crop, full[17:60, left:right])
        # Retaining a narrow tile should not retain a full-width blur buffer.
        backing = crop if crop.base is None else crop.base
        assert backing.size <= (right - left + 20) * (43 + 20)


@pytest.mark.parametrize("neutral", [0, 0.4])
def test_preset_proof_grades_the_moved_face_and_protects_the_moved_stroke(
    monkeypatch: pytest.MonkeyPatch, neutral: float,
) -> None:
    h, w = 96, 144
    pre = resolve_preset("natural_portrait", {
        "neutral_gray": neutral, "warmth_shift": 0.8, "shadow_lift": 0.0, "highlight_recovery": 0.0,
    })
    stroke = BrushStroke(points=[(0.25, 0.5)], size=0.15, flow=1, feather=0)
    pre.adjustments.mask_corrections.protect = [stroke]
    src = WorkingImage(np.full((h, w, 3), 0.5, np.float32))
    sk = np.zeros((h, w), np.uint8)
    sk[10:86, 9:65] = 255
    lm = np.zeros((478, 2), np.float32)
    face = AnalyzedFace(lm, sk, (9, 10, 65, 86))
    moved = AnalyzedFace(lm, np.roll(sk, 72, axis=1), (81, 10, 137, 86))
    dx = np.full((h, w), -72.0, np.float32)
    patch = DisplacementPatch((0, 0, w, h), dx, np.zeros_like(dx), np.ones_like(dx))
    subject = moved.skin_mask.astype(np.float32) / 255.0

    def retouch(image, _cfg, _summary, *, capture_geometry_outputs, **_kwargs):
        capture_geometry_outputs.update(
            warped_faces=[moved], warped_subject_matte=subject, displacement_patch=patch,
        )
        return image, []

    def inspect_adjustments(image, _settings, get_subject, *, faces, source_faces, displacement, **_kwargs):
        assert faces[0] is moved and source_faces[0].bounds == face.bounds
        assert displacement is patch and get_subject(None) is subject
        np.testing.assert_array_equal(image[48, 108], 0.5)
        np.testing.assert_array_equal(image[48, 52], 0.5)
        assert image[48, 124, 0] > 0.54
        return image

    monkeypatch.setattr(proofs, "apply_adjustments_float", inspect_adjustments)
    provider = SimpleNamespace(
        name="stub", body_pose_available=False, clothing_segmenter=SimpleNamespace(available=False),
        engine=SimpleNamespace(summarize=lambda *_args, **_kwargs: None), retouch_precision=retouch,
        color_grade_precision=LocalComputeProvider().color_grade_precision,
    )
    result = proofs.render_preset_thumbnail_batch(
        local_compute=provider, thumb_working=src, ref_size=src.size, ref_faces=[face],
        ref_subject=np.roll(subject, -72, axis=1), presets_to_render=[pre], lut_resolver=lambda _preset: None,
    )
    assert result[pre.name].startswith("data:image/jpeg;base64,")
    np.testing.assert_array_equal(src.rgb, 0.5)


def _strokes() -> list[BrushStroke]:
    return [
        BrushStroke(points=[(0.15, 0.37), (0.39, 0.5)], size=0.13, pressures=[0.2, 0.72], flow=0.86),
        BrushStroke(points=[(0.29, 0.5)], size=0.12, feather=0.15, flow=1),
        BrushStroke(points=[(0.355, 0.49)], mode="erase", size=0.045, feather=0.4, flow=0.72),
        BrushStroke(points=[(0.0, 0.05)], size=0.18, feather=0.6, flow=0.95),
    ]


def _warp() -> DisplacementPatch:
    shift = np.full((190, 280), -29.375, np.float32)
    affected = np.ones_like(shift)
    affected[72:79, 83:85] = 0
    return DisplacementPatch((-2, 10, 278, 200), shift, np.full_like(shift, 1.5625), affected)


@pytest.mark.parametrize("patch", [None, _warp()])
def test_protected_grade_tracks_geometry_and_flow_in_tiny_crops(patch: DisplacementPatch | None) -> None:
    h, w = 229, 371
    preset = resolve_preset("natural_portrait", {
        "warmth_shift": 0.26, "highlight_recovery": 0.6, "shadow_lift": 0.7,
    })
    image = np.full((h, w, 3), (0.42, 0.30, 0.22), np.float32)
    image[:65] = (0.9996, 0.893, 0.813)
    before = WorkingImage(image.copy())
    # A previous edit already observed protection and must not be faded twice.
    retouched = WorkingImage(image * np.float32(0.982))
    subject = np.ones((h, w), np.float32)
    face = AnalyzedFace(np.zeros((478, 2), np.float32), np.full((h, w), 255, np.uint8), (0, 0, w, h))
    provider = LocalComputeProvider()

    def render(x0=0, y0=0, x1=w, y1=h):
        area = np.s_[y0:y1, x0:x1]
        return grade_portrait_precision(
            provider, WorkingImage(retouched.rgb[area].copy()), preset, source=before,
            faces=[face], subject_matte=subject[area], origin=(x0, y0), displacement=patch,
        ).rgb

    plain = render()
    strokes = _strokes()
    preset.adjustments.mask_corrections.protect = strokes
    alpha = render_protect_mask(strokes, (w, h), (h, w))
    if patch is not None:
        alpha = warp_mask_by_displacement(alpha, patch)
    expected = plain * (1 - alpha[..., None]) + retouched.rgb * alpha[..., None]
    result = render()
    assert np.max(np.abs(plain - expected)) > 0.05
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result[alpha == 1], retouched.rgb[alpha == 1])
    np.testing.assert_array_equal(before.rgb, image)
    for x0, y0, x1, y1 in [(0, 0, 30, 42), (135, 111, 140, 120), (84, 67, 260, 133), (305, 80, 310, 210)]:
        np.testing.assert_array_equal(render(x0, y0, x1, y1), result[y0:y1, x0:x1])
    manually_graded = _adjust_color(result.copy(), ColorAdjustments(exposure=0.4))
    assert np.mean(manually_graded[alpha == 1] - result[alpha == 1]) > 0.01


def test_protect_comes_from_outside_crop_and_allocation_is_bounded() -> None:
    size = 6000, 4000
    stroke = BrushStroke(points=[(0.5, 0.5)], size=0.01, flow=1, feather=0)
    dx = np.full((64, 150), -72.0, np.float32)
    patch = DisplacementPatch((2980, 1970, 3130, 2034), dx, np.zeros_like(dx), np.ones_like(dx))
    crop = (3066, 1995, 3079, 2005)
    assert aligned_protect_region([stroke], size, crop, None) is None
    moved = aligned_protect_region([stroke], size, crop, patch)
    assert moved is not None and moved[0] == (0, 0, 13, 10)
    np.testing.assert_array_equal(moved[1], 1.0)
    full = aligned_protect_region([stroke], size, (0, 0, *size), patch)
    assert full is not None and full[1].size < 220**2
    assert aligned_protect_region([stroke, stroke.model_copy(update={"mode": "erase"})], size, crop, patch) is None


def test_warped_protection_matches_full_canvas_on_random_masks() -> None:
    rng = np.random.default_rng(728)
    size = (245, 175)
    for _ in range(15):
        strokes = [
            BrushStroke(points=[tuple(rng.random(2))], size=float(rng.uniform(0.02, 0.25)), flow=0.85),
            BrushStroke(points=[tuple(rng.random(2))], size=0.07, mode="erase", flow=1),
        ]
        dx, dy = rng.uniform(-16, 16, (2, 130, 220)).astype(np.float32)
        patch = DisplacementPatch((22, 22, 242, 152), dx, dy, (rng.random(dx.shape) > 0.1).astype(np.float32))
        source = render_protect_mask(strokes, size, size[::-1])
        reference = warp_mask_by_displacement(source, patch)
        for x, y, end_x, end_y in ((0, 0, *size), (22, 29, 131, 156), (113, 9, 244, 155)):
            box = (x, y, end_x, end_y)
            result = aligned_protect_region(strokes, size, box, patch)
            local = np.zeros((end_y - y, end_x - x), np.float32)
            if result is not None:
                (a, b, c, d), mask = result
                local[b:d, a:c] = mask
            np.testing.assert_array_equal(local, reference[y:end_y, x:end_x])
