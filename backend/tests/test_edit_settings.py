"""Functional coverage for workbench color masks and crop coordinates."""

from __future__ import annotations

import numpy as np
from PIL import Image

from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings, Framing, HueBand
from portrait_craft.core.framing import Frame
from portrait_craft.retouch.adjustments import apply_adjustments


def test_subject_and_background_exposure_go_in_opposite_directions() -> None:
    source = Image.new("RGB", (120, 80), (155, 140, 123))
    matte = np.zeros((80, 120), dtype=np.float32)
    matte[:, :60] = 1.0
    settings = EditSettings(
        subject=ColorAdjustments(exposure=0.75),
        background=ColorAdjustments(exposure=-0.75),
    )
    output = np.asarray(apply_adjustments(source, settings, lambda _: matte))
    assert output[:, :60].mean() > 162
    assert output[:, 60:].mean() < 119


def test_hsl_adjusts_selected_hue_and_neutral_recipe_keeps_original() -> None:
    image = np.full((24, 40, 3), (55, 119, 228), dtype=np.uint8)
    image[:, 20:] = (179, 54, 46)
    source = Image.fromarray(image)
    def never_used(_: np.ndarray) -> np.ndarray:
        raise AssertionError("A global edit should not run subject segmentation")

    assert apply_adjustments(source, EditSettings(), never_used) is source
    settings = EditSettings(color=ColorAdjustments(hsl={"blue": HueBand(hue=19, saturation=-0.3)}))
    output = np.asarray(apply_adjustments(source, settings, never_used))
    assert np.abs(output[:, :20].astype(int) - image[:, :20]).mean() > 9
    np.testing.assert_allclose(output[:, 20:], image[:, 20:], atol=1)


def test_rotation_crop_and_face_coordinates_share_the_same_canvas() -> None:
    transform = Frame.create((800, 600), Framing(rotation=90, aspect_ratio="1:1"))
    assert transform.apply(Image.new("RGB", (800, 600))).size == (600, 600)
    assert transform.regions([
        {"x": 300, "y": 100, "width": 200, "height": 100},
        {"x": 0, "y": 20, "width": 50, "height": 50},
    ]) == [{"x": 400, "y": 200, "width": 100, "height": 200}]
