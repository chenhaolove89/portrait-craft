"""Local source-space brush rasterization, erasing, and precision tests."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from portrait_craft.core.edit_settings import (
    BrushStroke,
    EditSettings,
    Framing,
    LocalAdjustment,
    LocalToneAdjustments,
)
from portrait_craft.core.framing import Frame
from portrait_craft.retouch.adjustments import apply_adjustments, apply_adjustments_float
from portrait_craft.retouch.local_masks import rasterize_local_mask


def _layer(strokes: list[BrushStroke], exposure: float = 1) -> LocalAdjustment:
    return LocalAdjustment(
        id="local-1",
        adjustments=LocalToneAdjustments(exposure=exposure),
        strokes=strokes,
    )


def _never_segment(_: np.ndarray) -> np.ndarray:
    raise AssertionError("Local brush edits must not trigger subject segmentation")


def test_local_brush_changes_only_painted_pixels() -> None:
    source = Image.new("RGB", (120, 80), (100, 110, 120))
    stroke = BrushStroke(size=0.25, feather=0, flow=1, points=[(0.5, 0.5), (0.7, 0.5)])
    settings = EditSettings(local_adjustments=[_layer([stroke])])
    output = np.asarray(apply_adjustments(source, settings, _never_segment))
    assert np.all(output[40, 65] > np.array([130, 140, 150]))
    np.testing.assert_array_equal(output[0, 0], np.array([100, 110, 120]))
    np.testing.assert_array_equal(output[79, 119], np.array([100, 110, 120]))


def test_eraser_restores_only_its_own_layer() -> None:
    stroke = BrushStroke(size=0.3, feather=0, flow=1, points=[(0.5, 0.5)])
    eraser = stroke.model_copy(update={"mode": "erase"})
    source = np.full((80, 120, 3), 100, dtype=np.uint8)
    erased = apply_adjustments(
        Image.fromarray(source), EditSettings(local_adjustments=[_layer([stroke, eraser])]), _never_segment,
    )
    np.testing.assert_array_equal(np.asarray(erased)[40, 60], source[40, 60])

    first = LocalAdjustment(id="first", adjustments=LocalToneAdjustments(exposure=1), strokes=[stroke])
    second = LocalAdjustment(id="second", adjustments=LocalToneAdjustments(exposure=-1), strokes=[eraser])
    separated = apply_adjustments(
        Image.fromarray(source), EditSettings(local_adjustments=[first, second]), _never_segment,
    )
    assert np.all(np.asarray(separated)[40, 60] > 125)


def test_mask_has_feather_flow_opacity_and_bounded_validation() -> None:
    soft = _layer([BrushStroke(size=0.25, feather=0.8, flow=0.4, points=[(0.5, 0.5)])])
    soft.opacity = 0.5
    hard = _layer([BrushStroke(size=0.25, feather=0, flow=1, points=[(0.5, 0.5)])])
    soft_mask = rasterize_local_mask(soft, (120, 80))
    hard_mask = rasterize_local_mask(hard, (120, 80))
    assert soft_mask.dtype == np.float32
    assert 0 < soft_mask.max() < 0.2
    assert 0 < soft_mask.sum() < hard_mask.sum()
    assert hard_mask[40, 60] > 0.95

    with pytest.raises(ValidationError):
        BrushStroke(points=[(1.1, 0.5)])
    with pytest.raises(ValidationError):
        BrushStroke(points=[(float("nan"), 0.5)])
    with pytest.raises(ValidationError, match="unique id"):
        EditSettings(local_adjustments=[_layer([]), _layer([])])


def test_source_space_brush_follows_rotation_flip_and_center_crop() -> None:
    source = Image.new("RGB", (120, 80), (80, 90, 100))
    stroke = BrushStroke(size=0.1, feather=0, flow=1, points=[(0.375, 1 / 6)])
    settings = EditSettings(local_adjustments=[_layer([stroke])])
    adjusted = apply_adjustments(source, settings, _never_segment)
    frame = Frame.create(source.size, Framing(rotation=90, flip_horizontal=True, aspect_ratio="4:5"))
    assert (frame.oriented_size, frame.box) == ((80, 120), (0, 10, 80, 110))
    output = np.asarray(frame.apply(adjusted))
    # Source pixel (45, 13) rotates to (66, 45), flips to (13, 45), then crops to (13, 35).
    assert np.all(output[35, 13] > np.array([110, 120, 130]))
    np.testing.assert_array_equal(output[0, 0], np.array([80, 90, 100]))
    np.testing.assert_array_equal(output[-1, -1], np.array([80, 90, 100]))


def test_local_float_editing_preserves_source_precision_and_untouched_samples() -> None:
    pixels = np.arange(80 * 120 * 3, dtype=np.uint32).reshape(80, 120, 3)
    source = (pixels % 65536).astype(np.float32) / 65535
    stroke = BrushStroke(size=0.25, feather=0.3, flow=0.8, points=[(0.5, 0.5)])
    output = apply_adjustments_float(
        source, EditSettings(local_adjustments=[_layer([stroke], exposure=0.25)]), _never_segment,
    )
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output[0, 0], source[0, 0])
    assert np.count_nonzero(np.rint(output * 65535).astype(np.uint16) % 257) > 1000


def test_roi_local_mask_preserves_large_feathered_strokes_across_crop_boundary() -> None:
    width, height = 1200, 900
    strokes = [
        BrushStroke(size=0.35, feather=1.0, flow=0.75, points=[(0.2, 0.25), (0.8, 0.75)]),
        BrushStroke(size=0.18, feather=0.9, flow=0.5, mode="erase", points=[(0.45, 0.45), (0.65, 0.55)]),
    ]
    layer = _layer(strokes, exposure=0.45)
    full_mask = rasterize_local_mask(layer, (width, height))

    origin = (480, 360)
    crop_size = (240, 240)
    roi_mask = rasterize_local_mask(layer, (width, height), crop_size=crop_size, origin=origin)
    expected_mask = full_mask[origin[1]:origin[1] + crop_size[1], origin[0]:origin[0] + crop_size[0]]
    np.testing.assert_allclose(roi_mask, expected_mask, atol=1e-6)

    rng = np.random.default_rng(7)
    full_img = rng.uniform(0.15, 0.75, size=(height, width, 3)).astype(np.float32)
    roi_img = full_img[origin[1]:origin[1] + crop_size[1], origin[0]:origin[0] + crop_size[0]].copy()
    settings = EditSettings(local_adjustments=[layer])

    full_out = apply_adjustments_float(full_img, settings, _never_segment)
    roi_out = apply_adjustments_float(
        roi_img, settings, _never_segment, reference_size=(width, height), origin=origin,
    )
    expected_out = full_out[origin[1]:origin[1] + crop_size[1], origin[0]:origin[0] + crop_size[0]]
    np.testing.assert_allclose(roi_out, expected_out, atol=1e-6)
