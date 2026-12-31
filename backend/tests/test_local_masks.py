"""Local source-space brush rasterization, erasing, and precision tests."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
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
    RangeMaskSettings,
)
from portrait_craft.core.framing import Frame
from portrait_craft.retouch.adjustments import apply_adjustments, apply_adjustments_float
from portrait_craft.retouch.engine import warp_analyzed_faces
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.liquify import (
    DisplacementPatch,
    apply_displacement_single_remap,
    warp_mask_by_displacement,
)
from portrait_craft.retouch.local_masks import LocalMaskPreview, rasterize_local_mask
from portrait_craft.retouch.semantic_masks import SemanticMaskContext


def _layer(strokes: list[BrushStroke], exposure: float = 1) -> LocalAdjustment:
    return LocalAdjustment(
        id="local-1",
        adjustments=LocalToneAdjustments(exposure=exposure),
        strokes=strokes,
    )


def _never_segment(_: np.ndarray) -> np.ndarray:
    raise AssertionError("Local brush edits must not trigger subject segmentation")


def test_inverse_remapping_uses_the_same_sampling_phase_at_any_roi_origin() -> None:
    # An offset on the boundary between two OpenCV interpolation bins.
    pixels = np.random.default_rng(9182).random((400, 48, 3), dtype=np.float32)
    dx = np.zeros((340, 48), dtype=np.float32)
    dy = np.full_like(dx, -3.6093597)
    affected = np.ones_like(dx)
    full = apply_displacement_single_remap(pixels, dx, dy, affected, bounds=(0, 27, 48, 367))
    window = apply_displacement_single_remap(pixels[27:367], dx, dy, affected)
    np.testing.assert_array_equal(full[37:357], window[10:-10])


@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_remap_strips_read_across_seams_and_clip_mask_bounds(dtype) -> None:
    rng = np.random.default_rng(81929)
    h, w = 589, 223
    rgb = rng.random((h, w, 3), dtype=np.float32)
    if dtype == np.uint8:
        rgb = np.rint(rgb * 255).astype(dtype)
    rgb.setflags(write=False)
    # Translate in both directions across many strip boundaries. The patch
    # extends outside the canvas on two sides, with an inactive central band.
    x, y = np.meshgrid(np.arange(-5, w), np.arange(h + 7))
    dx = (x % 11 - 5).astype(np.float32) * 1.25
    dy = (y % 17 - 8).astype(np.float32) * 2.375
    active = (np.abs(y - 270) > 50).astype(np.float32)
    patch = DisplacementPatch((-5, 0, w, h + 7), dx, dy, active)
    region = np.s_[:h, 5:]
    mx = (x + dx)[region].astype(np.float32)
    my = (y + dy)[region].astype(np.float32)
    keep = active[region] == 0
    expected = cv2.remap(rgb, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    expected[keep] = rgb[keep]
    output = apply_displacement_single_remap(rgb, dx, dy, active, bounds=patch.bounds)
    np.testing.assert_array_equal(output, expected)
    expected_mask = cv2.remap(rgb[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    expected_mask[keep] = rgb[..., 0][keep]
    np.testing.assert_array_equal(warp_mask_by_displacement(rgb[..., 0], patch), expected_mask)


def test_face_semantics_warp_once_before_roi_slicing_and_preserve_metadata() -> None:
    shape = (48, 64)
    channel = np.zeros(shape, np.float32)
    channel[14:19, 19:27] = 1
    patch = DisplacementPatch(
        bounds=(8, 6, 48, 36), dx=np.full((30, 40), -5, np.float32),
        dy=np.full((30, 40), 3, np.float32), affected=np.ones((30, 40), np.float32),
    )
    source = AnalyzedFace(
        landmarks=np.array([[20, 15], [60, 40]], np.float32),
        skin_mask=(channel * 255).astype(np.uint8), bounds=(19, 14, 27, 19), blendshapes={"smile": 0.5},
    )
    face = warp_analyzed_faces([source], patch)[0]
    assert face.bounds == (24, 11, 32, 16)
    assert face.blendshapes == source.blendshapes
    np.testing.assert_array_equal(face.landmarks, [[25, 12], [60, 40]])
    np.testing.assert_array_equal(source.landmarks, [[20, 15], [60, 40]])
    parsing = SimpleNamespace(skin=channel, lips=channel, eyes=channel, eyebrows=channel)
    ctx = SemanticMaskContext(
        full_size=(64, 48), origin=(15, 8), crop_size=(27, 16), faces=[source],
        face_displacement=patch, parsed_by_face={0: ((0, 0, 64, 48), parsing)},
    )
    expected = warp_mask_by_displacement(channel, patch)
    for kind in ("face_skin", "lips", "eyes", "eyebrows"):
        np.testing.assert_array_equal(ctx.get_full(kind), expected)
        np.testing.assert_array_equal(ctx.get_crop(kind), expected[8:24, 15:42])
    fallback = SemanticMaskContext(full_size=(64, 48), faces=[source], face_displacement=patch)
    np.testing.assert_array_equal(fallback.get_full("face_skin"), expected)


@pytest.mark.parametrize("visible", [True, False])
def test_preview_uses_layer_input_for_luminance_even_when_hidden(visible: bool) -> None:
    pixels = np.broadcast_to(np.linspace(0, 1, 128, dtype=np.float32)[None, :, None], (40, 128, 3)).copy()
    subject = np.ones(pixels.shape[:2], np.float32)
    first = LocalAdjustment(id="first", mask_type="subject", adjustments=LocalToneAdjustments(exposure=0.5))
    target = LocalAdjustment(
        id="target", visible=visible, mask_type="subject", adjustments=LocalToneAdjustments(exposure=1),
        range_mask=RangeMaskSettings(mode="luminance", min_luma=20, max_luma=60, smoothness=5),
    )
    last = first.model_copy(update={"id": "last"})
    before = apply_adjustments_float(pixels, EditSettings(local_adjustments=[first]), lambda _: subject)
    expected = rasterize_local_mask(target, (128, 40), subject_matte=subject, source_rgb=before)
    capture = LocalMaskPreview("target")
    settings = EditSettings(local_adjustments=[first, target, last])
    rendered = apply_adjustments_float(pixels, settings, lambda _: subject, local_preview=capture)
    np.testing.assert_array_equal(capture.mask, expected)
    np.testing.assert_array_equal(rendered, apply_adjustments_float(pixels, settings, lambda _: subject))
    assert np.any(expected != rasterize_local_mask(target, (128, 40), subject_matte=subject, source_rgb=rendered))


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


@pytest.mark.parametrize("width", [9, 513, 515, 517])
def test_semantic_masks_retain_the_source_grid_near_proxy_rounding(width: int) -> None:
    height = 37
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :] = (80, 140, 210)
    rgb[15:, width // 2:] = (127, 95, 54)
    ctx = SemanticMaskContext(full_size=(width, height), full_source_u8=rgb)
    sky = ctx.get_full("sky")
    point, _, _ = ctx.predict_interactive_full([(0.75, 0.66)], [1], None)
    box, _, _ = ctx.predict_interactive_full([], [], [0.5, 0.3, 0.95, 0.87])
    for mask in (sky, point, box):
        assert mask.shape == (height, width)
        assert np.isfinite(mask).all()
        assert 0.0 <= float(mask.min()) <= float(mask.max()) <= 1.0


def test_sky_feather_preserves_subject_and_manual_paint_without_mutating_cache() -> None:
    h, w = 201, 287
    subject = np.zeros((h, w), dtype=np.float32)
    subject[:, w // 2:] = 1
    subject[:, w // 2 - 1] = 0.8
    sky = np.ones_like(subject)
    scene = SimpleNamespace(sky=sky)
    ctx = SemanticMaskContext(
        full_size=(w, h), full_source_u8=np.zeros((h, w, 3), np.uint8),
        subject_matte_full=subject,
        vision_suite=SimpleNamespace(predict_scene_parsing=lambda *_args, **_kwargs: scene),
    )
    layer = LocalAdjustment(id="sky", mask_type="sky", feather=1.0)
    full = rasterize_local_mask(layer, (w, h), semantic_ctx=ctx)
    assert full[h // 2, 20] > 0.99
    assert np.all(full <= 1 - subject + 1e-6)
    origin = (117, 84)
    window = rasterize_local_mask(layer, (w, h), semantic_ctx=ctx, origin=origin, crop_size=(79, 51))
    np.testing.assert_allclose(window, full[84:135, 117:196], atol=1e-6)
    layer.strokes = [BrushStroke(size=0.1, feather=0.0, flow=1, points=[(0.6, 0.5)])]
    hand = rasterize_local_mask(layer, (w, h), semantic_ctx=ctx)
    assert hand[h // 2, int(w * 0.6)] > 0.99
    assert not ctx.get_full("sky")[:, w // 2:].any()
    layer.strokes = []
    layer.invert = True
    np.testing.assert_allclose(rasterize_local_mask(layer, (w, h), semantic_ctx=ctx), 1 - full)
    assert sky.min() == 1


def test_interactive_mask_cache_retains_precise_prompts_metadata_and_byte_limit(monkeypatch) -> None:
    from portrait_craft.retouch import semantic_masks

    h, w = 41, 79
    calls = []

    def predict(rgb, *, points, labels, box, source_sha256):
        calls.append((points, labels, box, source_sha256))
        mask = np.full((h, w), 0.7 if points[0][0] > (w - 1) / 2 else 0.3, np.float32)
        return SimpleNamespace(mask=mask, model_id="test-seg", iou_score=0.87)

    ctx = SemanticMaskContext(
        full_size=(w, h), full_source_u8=np.zeros((h, w, 3), np.uint8),
        vision_suite=SimpleNamespace(predict_interactive_mask=predict),
    )
    monkeypatch.setattr(semantic_masks, "_INTERACTIVE_CACHE_BYTES", 2 * w * h * 4, raising=False)

    def point(x):
        return ctx.predict_interactive_full([(x, 0.5)], [1], None)

    a = point(0.49996)
    b = point(0.50004)
    assert a[0].mean() < 0.4 < b[0].mean()
    repeated = point(0.49996)
    assert repeated[1:] == ("test-seg", 0.87)
    np.testing.assert_array_equal(a[0], repeated[0])
    assert len(calls) == 2
    point(0.6)
    point(0.49996)
    assert len(calls) == 3
    point(0.50004)
    assert len(calls) == 4

    monkeypatch.setattr(semantic_masks, "_INTERACTIVE_CACHE_BYTES", w * h * 4 - 1)
    point(0.9)
    point(0.9)
    assert len(calls) == 6


def test_interactive_mask_feather_uses_only_local_neighbours_and_owns_its_pixels(monkeypatch) -> None:
    from portrait_craft.retouch.local_masks import resolve_local_feather_sigma

    h, w = 307, 519
    fg = np.random.default_rng(43).random((h, w), dtype=np.float32)
    fg.flags.writeable = False
    pred = SimpleNamespace(mask=fg, model_id="test-seg", iou_score=0.73)
    ctx = SemanticMaskContext(
        full_size=(w, h), full_source_u8=np.zeros((h, w, 3), np.uint8),
        vision_suite=SimpleNamespace(predict_interactive_mask=lambda *_args, **_kw: pred),
    )
    layer = LocalAdjustment(
        id="region", mask_type="interactive_ai", feather=0.82,
        interactive_prompt={"points": [(0.4, 0.6)], "labels": [1]},
    )
    sigma = resolve_local_feather_sigma(layer.feather, (w, h))
    expected = cv2.GaussianBlur(fg, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
    sizes = []
    gaussian = cv2.GaussianBlur

    def observe(pixels, *args, **kwargs):
        sizes.append(pixels.shape)
        return gaussian(pixels, *args, **kwargs)

    monkeypatch.setattr(cv2, "GaussianBlur", observe)
    for x, y in [(0, 0), (137, 126), (w - 79, h - 45)]:
        crop = rasterize_local_mask(layer, (w, h), semantic_ctx=ctx, origin=(x, y), crop_size=(79, 45))
        np.testing.assert_allclose(crop, expected[y:y + 45, x:x + 79], atol=1e-6)
    assert sizes and all(rows < 100 and cols < 140 for rows, cols in sizes)
    layer.feather = 0
    layer.invert = True
    layer.opacity = 0.37
    layer.strokes = [BrushStroke(size=0.13, feather=0, flow=1, points=[(0.5, 0.5)])]
    changed = rasterize_local_mask(layer, (w, h), semantic_ctx=ctx)
    assert not np.shares_memory(changed, fg)
    assert changed[h // 2, w // 2] < 1e-5
    layer.strokes = []
    layer.invert = False
    layer.opacity = 1
    np.testing.assert_array_equal(rasterize_local_mask(layer, (w, h), semantic_ctx=ctx), fg)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_tiled_local_texture_matches_full_layer_across_both_seams(dtype, monkeypatch) -> None:
    from portrait_craft.retouch import local_masks

    h, w = 429, 1603
    rng = np.random.default_rng(29)
    pixels = rng.random((h, w, 3), dtype=np.float32)
    if dtype == np.uint8:
        pixels = np.rint(pixels * 255).astype(dtype)
    pixels.flags.writeable = False
    air = (0.87, 0.77, 0.75)
    stroke = BrushStroke(size=0.18, flow=0.93, feather=0.65, points=[(1536 / (w - 1), 384 / (h - 1))])
    layer = _layer([stroke], exposure=0.51)
    layer.adjustments = LocalToneAdjustments(
        exposure=0.38, clarity=-0.4, sharpness=0.62, dehaze=0.74, hue_shift=-13.2,
    )
    layer.opacity = 0.84
    alpha = rasterize_local_mask(layer, (w, h))[:, :, None]
    assert np.all(alpha[383:386, 1535:1538] > 0.4)
    adjust = local_masks._apply_local_tone_and_texture
    target = adjust(pixels, layer.adjustments, reference_size=(w, h), atmospheric_light=air)
    expected = target * alpha + pixels * (1 - alpha)
    if dtype == np.uint8:
        expected = np.rint(expected).astype(dtype)
    shapes = []

    def observe(image, *args, **kwargs):
        shapes.append(image.shape)
        return adjust(image, *args, **kwargs)

    monkeypatch.setattr(local_masks, "_apply_local_tone_and_texture", observe)
    actual = local_masks.apply_local_adjustments(pixels, [layer], atmospheric_light=air)
    assert shapes and all(rows < 220 and cols < 240 for rows, cols, _ in shapes)
    np.testing.assert_array_equal(actual[alpha[:, :, 0] == 0], pixels[alpha[:, :, 0] == 0])
    if dtype == np.uint8:
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


def test_interactive_box_accepts_exact_minimum_at_nonzero_origins() -> None:
    from portrait_craft.core.edit_settings import InteractiveMaskPrompt

    box = [0.1, 0.1, 0.105, 0.105]
    assert InteractiveMaskPrompt(box=box).box == box
    for bad in ([0.1, 0.1, 0.104999, 0.105], [0.1, 0.2, 0.105, 0.1]):
        with pytest.raises(ValidationError):
            InteractiveMaskPrompt(box=bad)


@pytest.mark.parametrize(("kind", "visible", "preview", "needs_sky"), [
    ("eyes", True, False, False),
    ("sky", False, False, False),
    ("sky", True, False, True),
    ("sky", False, True, True),
    ("modifier", True, False, True),
])
def test_background_cooling_reuses_only_requested_sky_channel(kind, visible, preview, needs_sky) -> None:
    from portrait_craft.core.edit_settings import LocalMaskModifier

    h, w = 89, 131
    rgb = np.full((h, w, 3), 0.45, dtype=np.float32)
    labels = []

    class Scene:
        signboard = np.zeros((h, w), np.float32)

        @property
        def sky(self):
            labels.append("sky")
            return np.ones((h, w), np.float32)

    def predict(_rgb, **_kwargs):
        labels.append("scene")
        return Scene()

    layer = LocalAdjustment(
        id="target", mask_type="brush" if kind == "modifier" else kind, visible=visible,
        modifiers=[LocalMaskModifier(kind="sky", op="add")] if kind == "modifier" else [],
        adjustments=LocalToneAdjustments(exposure=0.18),
    )
    settings = EditSettings(local_adjustments=[layer])
    settings.background.temperature = -0.3
    view = LocalMaskPreview(layer.id) if preview else None
    apply_adjustments_float(
        rgb, settings, lambda _: np.zeros((h, w), np.float32),
        vision_suite=SimpleNamespace(predict_scene_parsing=predict), local_preview=view,
    )
    assert labels == (["scene", "sky"] if needs_sky else ["scene"])
    if view is not None:
        assert view.mask is not None and view.mask.mean() > 0.99


@pytest.mark.parametrize("floating", [False, True])
def test_cooling_a_backdrop_preserves_the_other_controls_on_a_display(floating: bool) -> None:
    h, w = 245, 121
    rgb = np.full((h, w, 3), (198, 201, 207), dtype=np.uint8)
    sign = np.zeros((h, w), dtype=np.float32)
    sign[59:222, 10:51] = 1
    prior = sign.copy()
    vision = SimpleNamespace(predict_scene_parsing=lambda *a, **k: SimpleNamespace(signboard=sign))

    def grade(temperature: float, *, protect: bool = True) -> np.ndarray:
        controls = EditSettings()
        controls.background.temperature = temperature
        controls.background.exposure = -0.63
        controls.background.tint = 0.16
        controls.background.contrast = 0.12
        controls.background.saturation = 0.23
        suite = vision if protect else None

        def matte(_):
            return np.zeros((h, w), np.float32)

        if floating:
            return apply_adjustments_float(rgb.astype(np.float32) / 255, controls, matte, vision_suite=suite)
        img = apply_adjustments(Image.fromarray(rgb), controls, matte, vision_suite=suite)
        return np.asarray(img).astype(np.float32) / 255

    protected = grade(-0.55)
    normal = grade(-0.55, protect=False)
    keep = grade(0.0)
    np.testing.assert_array_equal(protected[sign == 1], keep[sign == 1])
    np.testing.assert_array_equal(protected[sign == 0], normal[sign == 0])
    assert np.abs(keep - normal).mean() > 0.025
    # Crossing the model threshold must not switch off the exposure slider.
    assert float(np.abs(grade(-0.021) - grade(-0.019)).max()) < 2 / 255
    np.testing.assert_array_equal(grade(0.45), grade(0.45, protect=False))
    np.testing.assert_array_equal(sign, prior)


@pytest.mark.parametrize("color", [(229, 231, 232), (243, 207, 169), (93, 155, 215)])
def test_fallback_sky_leaves_studio_backdrops_and_overhead_signs_alone(color) -> None:
    h, w = 312, 419
    source = np.full((h, w, 3), color, np.uint8)
    subject = np.zeros((h, w), np.float32)
    cv2.ellipse(subject, (217, 185), (72, 131), 0, 0, 360, 1.0, -1)
    source[subject > 0.9] = (28, 24, 23)
    source[0:39, 42:96] = (165, 185, 211)
    ctx = SemanticMaskContext(full_size=(w, h), full_source_u8=source, subject_matte_full=subject)
    sky = ctx.get_full("sky")
    assert float(sky[:120].mean()) < 0.02
    assert not np.any(sky[subject > 0.99])


@pytest.mark.parametrize("color", [(97, 166, 236), (204, 205, 204), (170, 173, 176), (243, 193, 142)])
def test_fallback_sky_preserves_openings_below_wires_and_respects_the_skyline(color) -> None:
    h, w = 332, 461
    source = np.full((h, w, 3), color, np.uint8)
    source[136:] = (51, 79, 54)
    cv2.line(source, (0, 34), (w - 1, 44), (24, 24, 23), 1)
    subject = np.zeros((h, w), np.float32)
    subject[78:184, 198:259] = 1.0
    sky = SemanticMaskContext(
        full_size=(w, h), full_source_u8=source, subject_matte_full=subject,
    ).get_full("sky")
    assert float(sky[8:23, 10:162].mean()) > 0.43
    assert float(sky[61:98, 10:162].mean()) > 0.43
    assert float(sky[34, 7]) < 0.24
    assert float(sky[153:].max()) < 0.01
    assert not np.any(sky[subject > 0.99])


def test_fallback_sky_does_not_cross_a_dark_roof_onto_reflective_glass() -> None:
    h, w = 319, 480
    source = np.full((h, w, 3), (107, 168, 223), np.uint8)
    source[100:117, 289:] = (30, 35, 47)
    source[117:224, 289:] = (102, 167, 223)
    source[159:, :289] = (24, 30, 25)
    source[224:] = (24, 30, 25)
    sky = SemanticMaskContext(full_size=(w, h), full_source_u8=source).get_full("sky")
    assert float(sky[15:78, 367:432].mean()) > 0.85
    assert float(sky[133:185, 367:432].mean()) < 0.02


def test_fallback_sky_recovers_blue_openings_under_leaves_but_not_a_matching_sign() -> None:
    h, w = 344, 508
    source = np.full((h, w, 3), (50, 62, 47), np.uint8)
    source[:146] = (112, 173, 230)
    source[:71, :118] = (172, 189, 220)
    source[:155, 118:135] = (23, 31, 25)
    source[:71, 8:117:11] = (169, 31, 41)
    source[:48, 354:] = (52, 93, 43)
    source[:48:4, 354:] = (96, 137, 81)
    sky = SemanticMaskContext(full_size=(w, h), full_source_u8=source).get_full("sky")
    assert float(sky[58:78, 400:474].mean()) > 0.5
    assert float(sky[:54, 4:98].mean()) < 0.06


def _fallback_prompt(source, points=(), labels=(), box=None):
    h, w = source.shape[:2]
    context = SemanticMaskContext(full_size=(w, h), full_source_u8=source)
    mask, model, _ = context.predict_interactive_full(points, labels, box)
    assert model == "v3-edge-guided-interactive"
    assert mask.shape == (h, w) and mask.dtype == np.float32
    assert 0.0 <= mask.min() <= mask.max() <= 1.0
    return mask


@pytest.mark.parametrize("width,height", [(1397, 803), (803, 1397)])
def test_interactive_fallback_keeps_small_hollow_objects_and_exact_bounds(width, height) -> None:
    rgb = np.full((height, width, 3), (48, 63, 79), np.uint8)
    x, y = width // 3, height // 2
    cv2.circle(rgb, (x, y), 7, (209, 178, 72), 3)
    cv2.circle(rgb, (x + 20, y), 6, (209, 178, 72), -1)
    rgb.setflags(write=False)
    sx, sy = width - 1, height - 1
    click = ((x + 7) / sx, y / sy)
    other = ((x + 20) / sx, y / sy)
    box = ((x - 11) / sx, (y - 11) / sy, (x + 11) / sx, (y + 11) / sy)
    masks = [
        _fallback_prompt(rgb, [click], [1]),
        _fallback_prompt(rgb, box=box),
        _fallback_prompt(rgb, [click, other], [1, 0], box),
    ]
    for mask in masks:
        assert mask[y, x] < 0.1
        assert min(mask[y, x - 7], mask[y, x + 7], mask[y + 7, x]) > 0.8
        assert mask[y, x + 20] < 0.01
        assert np.count_nonzero(mask > 0.5) < 320
    # Prompts on another subject outside the box cannot become a click on
    # the edge of the analysis crop.
    outside = _fallback_prompt(rgb, [(0.95, 0.9), other], [1, 0], box)
    assert np.array_equal(outside, masks[1])


def test_interactive_fallback_minimum_box_keeps_a_fine_pin_at_the_frame_edge() -> None:
    h, w = 1201, 1601
    source = np.full((h, w, 3), (81, 71, 64), np.uint8)
    source[h - 6:h - 1, :4] = (174, 206, 229)
    box = (0.0, 0.995, 0.005, 1.0)
    mask = _fallback_prompt(source, box=box)
    assert mask[h - 4, 1] > 0.85
    assert not mask[:h - 9].any() and not mask[:, 10:].any()


def test_interactive_fallback_additions_do_not_drop_small_details_or_merge_neighbours() -> None:
    h, w = 717, 1105
    rgb = np.full((h, w, 3), (49, 51, 58), np.uint8)
    for x, y in [(0, 0), (379, 426), (397, 426), (416, 426)]:
        cv2.circle(rgb, (x, y), 5, (197, 48, 91), -1)
    rgb[90:395, 724:954] = (96, 141, 192)
    rgb.setflags(write=False)
    points = [(0.0, 0.0), (379 / (w - 1), 426 / (h - 1)), (0.75, 0.31)]
    minus = (397 / (w - 1), 426 / (h - 1))
    chosen = _fallback_prompt(rgb, points, [1] * 3)
    for xy in points:
        part = _fallback_prompt(rgb, [xy], [1])
        assert np.all(chosen[part > 0.9] > 0.85)
        assert np.array_equal(part, _fallback_prompt(rgb, [xy, xy], [1, 1]))
    assert np.array_equal(chosen, _fallback_prompt(rgb, points[::-1], [1] * 3))
    corrected = _fallback_prompt(rgb, [*points, minus], [1, 1, 1, 0])
    assert min(corrected[0, 0], corrected[426, 379], corrected[180, 792]) > 0.92
    assert corrected[426, 397] < 0.01 and corrected[426, 416] < 0.01
    assert not _fallback_prompt(rgb, [minus], [0]).any()


def test_interactive_fallback_preserves_nearby_same_colour_but_disconnected_subject() -> None:
    rgb = np.full((300, 400, 3), (68, 93, 116), np.uint8)
    rgb[54:247, 60:199] = (183, 82, 51)
    rgb[68:280, 203:294] = (183, 82, 51)
    source = rgb.copy()
    plus, minus = (0.477, 0.52), (0.53, 0.52)
    original = _fallback_prompt(rgb, [plus], [1])
    excluded = _fallback_prompt(rgb, [plus, minus], [1, 0])
    assert excluded[131:200, 175:197].mean() > 0.95
    assert excluded[115:180, 211:275].mean() < 0.01
    assert (np.abs(excluded - original) > 0.05).mean() < 0.005
    assert np.array_equal(rgb, source)


def test_interactive_fallback_respects_subtraction_within_a_single_object() -> None:
    rgb = np.full((288, 357, 3), (47, 76, 103), np.uint8)
    rgb[46:262, 63:298] = (208, 178, 163)
    mask = _fallback_prompt(rgb, [(0.29, 0.48), (0.71, 0.48)], [1, 0])
    assert mask[139, 103] > 0.92 and mask[139, 254] < 0.05


@pytest.mark.parametrize("horizontal", [False, True])
def test_interactive_fallback_follows_printed_accessories_without_extending_over_the_handle(horizontal) -> None:
    h, w = 487, 372
    rgb = np.full((h, w, 3), (74, 55, 47), np.uint8)
    rgb[52:376, 146:179] = (219, 146, 106)
    rgb[376:449, 146:179] = (32, 30, 28)
    for y in range(88, 369, 56):
        rgb[y - 5:y + 6, 149:176] = (235, 207, 64)
    rgb[400:440, 124:200] = (185, 131, 101)
    click = (162 / (w - 1), 200 / (h - 1))
    box = (0.35, 0.08, 0.53, 0.84)
    if horizontal:
        rgb = rgb.transpose(1, 0, 2).copy()
        click = click[::-1]
        box = (box[1], box[0], box[3], box[2])
    for m in (_fallback_prompt(rgb, [click], [1]), _fallback_prompt(rgb, box=box)):
        mask = m.T if horizontal else m
        assert mask[79:354, 155:170].mean() > 0.85
        assert mask[404:438, 151:175].mean() < 0.01
        assert mask[100:300, 183:204].mean() < 0.02


def test_interactive_fallback_native_edges_track_the_displayed_fit_grid() -> None:
    from portrait_craft.core.edit_settings import PREVIEW_MAX_EDGE

    h, w = 1265, 1853
    rgb = np.full((h, w, 3), (69, 55, 70), np.uint8)
    corners = np.array([[910, 118], [988, 118], [1163, 1176], [1085, 1176]], np.int32)
    cv2.fillConvexPoly(rgb, corners, (217, 139, 110))
    for j in range(215, 1150, 113):
        x = round(949 + (j - 118) * (175 / 1058))
        rgb[j - 13:j + 14, x - 34:x + 34] = (172, 144, 59)
    size = PREVIEW_MAX_EDGE, round(h * PREVIEW_MAX_EDGE / w)
    view = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    point = (0.56, 0.53)
    native = _fallback_prompt(rgb, [point], [1])
    shown = _fallback_prompt(view, [point], [1])
    reduced = cv2.resize(native, size, interpolation=cv2.INTER_AREA)
    assert np.count_nonzero(shown > 0.5) > 32000
    assert float(np.abs(reduced - shown).mean()) < 0.0005
    assert float(np.abs(reduced - shown).max()) < 0.12


def test_interactive_fallback_dense_subtractions_keep_every_positive_anchor() -> None:
    w, h = 415, 377
    img = np.full((h, w, 3), (45, 51, 64), np.uint8)
    img[53:317, 111:316] = (201, 186, 138)
    rows = np.arange(83, 299, 7)
    plus = [(185 / (w - 1), y / (h - 1)) for y in rows]
    minus = [(215 / (w - 1), y / (h - 1)) for y in rows]
    mask = _fallback_prompt(img, [*plus, *minus], [1] * len(rows) + [0] * len(rows))
    assert mask[rows, 185].min() > 0.96
    assert mask[rows, 215].max() < 0.04
    assert mask[90:287, 166:181].mean() > 0.95
    assert np.array_equal(
        mask, _fallback_prompt(img, [*minus, *plus], [0] * len(rows) + [1] * len(rows)),
    )


def test_interactive_fallback_separates_white_fabric_from_a_backdrop_across_a_shadow() -> None:
    h, w = 379, 427
    y, x = np.mgrid[:h, :w]
    img = np.stack((48 + y // 3, 42 + x // 3, 62 + (x + y) // 5), axis=-1).astype(np.uint8)
    img[52:340, 95:217] = (225, 223, 220)
    img[38:352, 237:405] = (224, 222, 218)
    img[153:169, 217:237] = (145, 143, 139)
    img[74:158, 103:155] = (210, 207, 203)
    mask = _fallback_prompt(img, [(0.45, 0.496)], [1])
    assert mask[85:143, 117:149].mean() > 0.85
    assert mask[99:246, 245:307].mean() < 0.03


def test_interactive_fallback_keeps_stripes_on_the_same_piece_of_fabric() -> None:
    h, w = 481, 319
    y, x = np.mgrid[:h, :w]
    cloth = ((x - 132) / 66) ** 2 + ((y - 242) / 154) ** 2 < 1.0
    rgb = np.full((h, w, 3), (62, 97, 141), np.uint8)
    pattern = 32 * np.sin(x * 0.17 + y * 0.011)
    rgb[cloth] = np.array([201, 91, 55]) + pattern[cloth, None]
    mask = _fallback_prompt(rgb, [(0.39, 0.52)], [1])
    assert (mask[cloth] > 0.5).mean() > 0.92
    assert mask[~cloth].mean() < 0.01


def test_interactive_fallback_does_not_turn_a_button_into_its_ribbon() -> None:
    h, w = 333, 449
    rgb = np.full((h, w, 3), (49, 58, 77), np.uint8)
    rgb[30:292, 185:222] = (211, 154, 88)
    cv2.circle(rgb, (204, 140), 11, (79, 47, 126), -1)
    point = (204 / (w - 1), 140 / (h - 1))
    mask = _fallback_prompt(rgb, [point], [1])
    assert mask[136:145, 199:210].mean() > 0.95
    assert mask[42:124, 186:220].mean() < 0.01
    assert 320 < np.count_nonzero(mask > 0.5) < 430


def test_interactive_fallback_preserves_an_opening_on_a_split_backdrop() -> None:
    h, w = 314, 419
    rgb = np.full((h, w, 3), (56, 68, 95), np.uint8)
    rgb[:, 225:] = (180, 116, 76)
    rgb[177:, :189] = (179, 193, 204)
    target = np.zeros((h, w), np.uint8)
    cv2.ellipse(target, (202, 154), (79, 54), -18, 0, 360, 1, thickness=14)
    rgb[target > 0] = (201, 177, 98)
    box = (0.236, 0.238, 0.732, 0.75)
    for mask in (
        _fallback_prompt(rgb, box=box),
        _fallback_prompt(rgb, [((202 + 75) / (w - 1), (154 - 24) / (h - 1))], [1]),
    ):
        assert mask[130:170, 179:231].mean() < 0.01
        assert mask[target > 0].mean() > 0.86
        assert mask[target == 0].mean() < 0.01


def test_interactive_fallback_can_box_a_bent_printed_strap() -> None:
    h, w = 436, 327
    y, x = np.mgrid[:h, :w]
    rgb = np.full((h, w, 3), (107, 74, 64), np.uint8)
    rgb[:, 169:] = (161, 112, 90)
    rgb[231:] = (65, 57, 51)
    strip = (np.abs(x - 155 - 11 * np.sin(y * 0.035)) < 13) & (y > 52) & (y < 370)
    rgb[strip] = (212, 151, 106)
    rgb[strip & (y % 48 < 7) & (x % 8 < 6)] = (212, 203, 49)
    box = (0.351, 0.084, 0.613, 0.895)
    mask = _fallback_prompt(rgb, box=box)
    assert mask[strip].mean() > 0.77
    assert mask[~strip].mean() < 0.015


def test_interactive_fallback_boxes_a_white_dress_without_the_neckline_or_sofa() -> None:
    h, w = 359, 423
    yy, xx = np.mgrid[:h, :w]
    rgb = np.full((h, w, 3), (73, 83, 101), np.uint8)
    rgb[:, 70:348] = (227, 186, 158)
    fabric = (xx > 136) & (xx < 292) & (yy > 92 + 28 * np.cos((xx - 216) / 45)) & (yy < 319)
    rgb[fabric] = (233, 231, 222)
    rgb[214:285, 163:207] = (173, 171, 162)
    rgb[210:358, :108] = (227, 225, 215)
    mask = _fallback_prompt(rgb, box=(0.185, 0.183, 0.774, 0.93))
    assert mask[fabric].mean() > 0.91
    assert mask[82:106, 195:232].mean() < 0.02
    assert mask[202:264, 301:316].mean() < 0.02
    assert mask[231:296, 86:99].mean() < 0.01


def test_interactive_fallback_keeps_a_paper_sign_off_the_hand_holding_it() -> None:
    h, w = 323, 411
    y, x = np.mgrid[:h, :w]
    rgb = np.stack((40 + y // 2, 48 + x // 4, 36 + (x + y) // 5), axis=-1).astype(np.uint8)
    rgb[111:278, 45:118] = (231, 187, 156)
    rgb[90:237, 118:336] = (248, 225, 173)
    rgb[187:237, 118:240] = (229, 190, 146)
    rgb[112:167:16, 146:305] = (98, 63, 59)
    for mask in (
        _fallback_prompt(rgb, [(0.64, 0.54)], [1]),
        _fallback_prompt(rgb, box=(0.15, 0.223, 0.84, 0.82)),
    ):
        assert mask[122:166, 138:321].mean() > 0.86
        assert mask[200:221, 159:217].mean() > 0.77
        assert mask[151:207, 78:106].mean() < 0.20


def test_interactive_fallback_keeps_the_hole_in_a_reflective_bangle() -> None:
    h, w = 322, 369
    yy, xx = np.mgrid[:h, :w]
    x, y = (xx - 184) / 61, (yy - 161) / 53
    radius = np.hypot(x, y)
    rgb = np.full((h, w, 3), (53, 65, 89), np.uint8)
    rgb[x + 0.31 * y < -0.75] = (198, 161, 125)
    rgb[y - 0.29 * x > 0.73] = (218, 199, 187)
    rim = (radius < 1.0) & (radius > 0.79)
    value = 24 * np.cos(np.arctan2(y, x) * 3) + 38 * np.exp(-18 * x**2)
    rgb[rim] = (137, 98, 70) + value[rim, None]
    mask = _fallback_prompt(cv2.GaussianBlur(rgb, (3, 3), 0.8), box=(0.28, 0.274, 0.72, 0.726))
    assert mask[rim].mean() > 0.77
    assert mask[radius < 0.68].mean() < 0.01
    assert mask[radius > 1.12].mean() < 0.01


def test_interactive_fallback_keeps_a_coloured_inlay_inside_a_pin() -> None:
    h, w = 299, 377
    rgb = np.full((h, w, 3), (51, 63, 84), np.uint8)
    rgb[94:253, 72:149] = (212, 170, 114)
    cv2.circle(rgb, (188, 149), 59, (227, 180, 87), -1)
    cv2.circle(rgb, (188, 149), 40, (105, 81, 158), -1)
    mask = _fallback_prompt(rgb, box=(0.291, 0.232, 0.709, 0.768))
    assert mask[124:176, 170:205].mean() > 0.9
    assert mask[141:158, 232:242].mean() > 0.85
    assert mask[184:217, 115:125].mean() < 0.04


def test_interactive_fallback_selects_one_of_two_tilted_printed_straps() -> None:
    h, w = 397, 422
    y, x = np.mgrid[:h, :w]
    u = (x - 192) * 0.80 + (y - 201) * 0.60
    v = (y - 201) * 0.80 - (x - 192) * 0.60
    target = (np.abs(u) < 19) & (np.abs(v) < 107)
    second = (np.abs(u - 53) < 19) & (np.abs(v) < 96)
    rgb = np.full((h, w, 3), (51, 63, 84), np.uint8)
    rgb[:, :128] = (188, 147, 119)
    rgb[y - 0.47 * x > 139] = (208, 193, 173)
    rgb[target | second] = (188, 131, 71)
    rgb[target & (np.abs((v % 23) - 11) < 4) & (np.abs(u) < 15)] = (208, 57, 102)
    mask = _fallback_prompt(rgb, box=(0.21, 0.205, 0.702, 0.81))
    assert mask[target].mean() > 0.83
    assert mask[second].mean() < 0.05


def test_interactive_fallback_does_not_include_patterned_fabric_around_a_coloured_pin() -> None:
    h, w = 337, 449
    y, x = np.mgrid[:h, :w]
    x -= 236
    y -= 181
    texture = 16 * np.sin(0.42 * x + 0.055 * y) + 11 * np.sin(0.23 * y - 0.31 * x)
    rgb = (np.array([112, 84, 68]) + texture[..., None]).astype(np.uint8)
    pin = x * x + y * y <= 17**2
    rgb[pin] = (76, 146, 178)
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.7)
    mask = _fallback_prompt(rgb, box=(209 / 448, 154 / 336, 263 / 448, 208 / 336))
    assert mask[pin].mean() > 0.90
    assert np.count_nonzero((mask > 0.5) & ~pin) < 120


def test_interactive_fallback_does_not_cut_folds_matching_a_distant_backdrop() -> None:
    h, w = 349, 445
    y, x = np.mgrid[:h, :w]
    rgb = np.full((h, w, 3), (52, 63, 89), np.uint8)
    rgb[:, :88] = (191, 154, 116)
    cloth = (np.abs(x - 223) < 72) & (np.abs(y - 183) < 106)
    light = 28 * np.cos((x - 223) * 0.42 + (y - 183) * 0.025)
    rgb[cloth] = np.array([219, 184, 140]) + light[cloth, None]
    mask = _fallback_prompt(rgb, [(223 / (w - 1), 183 / (h - 1))], [1])
    assert (mask[cloth] > 0.5).mean() > 0.87
    assert mask[:, :88].mean() < 0.01


@pytest.mark.parametrize("height", [339, 341])
def test_interactive_fallback_restores_the_source_shape_just_above_the_analysis_limit(height) -> None:
    rgb = np.full((height, 516, 3), (65, 76, 88), np.uint8)
    rgb[75:269, 125:351] = (210, 74, 103)
    box = (0.18, 0.15, 0.72, 0.84)
    for points, bounds in (([(0.45, 0.61)], None), ([], box), ([(0.45, 0.61)], box)):
        mask = _fallback_prompt(rgb, points, [1] * len(points), bounds)
        assert mask[99:246, 147:336].mean() > 0.9
        assert mask[99:246, 40:88].max() < 0.01


@pytest.mark.parametrize("left", [0, 111])
def test_interactive_fallback_keeps_bright_print_on_a_sign_clipped_by_the_photo(left) -> None:
    y, x = np.mgrid[:323, :427]
    rgb = np.full((323, 427, 3), (47, 65, 83), np.uint8)
    rgb[y + x * 0.2 > 204] = (131, 110, 84)
    rgb[:, 351:] = (234, 241, 246)
    sign = (x >= left) & (x < 331) & (y >= 72) & (y < 251)
    letters = sign & (x < 309) & ((x - left) % 29 < 18) & (np.abs(y - 160) < 52) & (y % 29 < 24)
    rgb[sign] = (196, 37, 65)
    rgb[letters] = (234, 241, 246)
    mask = _fallback_prompt(rgb, box=(max(0, left - 22) / 426, 0.15, 0.87, 0.85))
    assert mask[letters].mean() > 0.93
    assert mask[sign & ~letters].mean() > 0.93
    assert mask[:, 355:].mean() < 0.02


def test_interactive_fallback_keeps_both_parts_of_a_seat_without_the_forearm() -> None:
    y, x = np.mgrid[:367, :455]
    rgb = np.full((367, 455, 3), (53, 67, 84), np.uint8)
    rgb[y + 0.20 * x > 222] = (112, 96, 87)
    chair = (x > 129) & (x < 325) & (y > 53) & (y < 314)
    arm = np.abs(y - 184 - 0.37 * (x - 227)) < 48
    rgb[chair] = (207, 107, 58)
    rgb[arm] = (222, 149, 110)
    mask = _fallback_prompt(rgb, box=(0.24, 0.086, 0.76, 0.92))
    assert mask[chair & ~arm & (y < 175)].mean() > 0.87
    assert mask[chair & ~arm & (y > 190)].mean() > 0.87
    assert mask[arm & chair].mean() < 0.07


def test_interactive_fallback_stops_a_colour_click_at_a_less_saturated_material() -> None:
    y, x = np.mgrid[:317, :411]
    rgb = np.stack((53 + y // 2, 69 + x // 3, 84 + (x + y) // 6), axis=-1).astype(np.uint8)
    rgb[57:259, 84:203] = (200, 100, 48)
    rgb[57:259, 203:328] = (212, 130, 83)
    mask = _fallback_prompt(rgb, [(0.39, 0.51)], [1])
    assert mask[71:235, 115:193].mean() > 0.94
    assert mask[86:231, 213:254].mean() < 0.1


def test_interactive_fallback_recovers_a_button_with_stitching_on_textured_cloth() -> None:
    y, x = np.mgrid[-160:161, -192:193]
    radius = np.hypot(x, y)
    texture = 10 * np.sin(x * 0.4 + 0.33 * y) + 8 * np.cos(0.24 * x - 0.43 * y)
    rgb = (np.array([54, 63, 84]) + texture[..., None]).astype(np.uint8)
    rgb[x + 0.36 * y < -31] = (200, 153, 137)
    rgb[y - 0.20 * x > 30] = (115, 85, 56)
    rgb[radius < 46] = (132, 98, 67)
    rgb[radius < 32] = (144, 116, 86)
    rgb[np.hypot(np.abs(x) - 8, y) < 3] = (63, 52, 44)
    mask = _fallback_prompt(cv2.GaussianBlur(rgb, (3, 3), 0.8), box=(0.35, 0.32, 0.65, 0.68))
    assert mask[radius < 29].mean() > 0.91
    assert mask[(radius > 35) & (radius < 43)].mean() > 0.84
    assert mask[(radius > 49) & (radius < 56)].mean() < 0.08


def test_interactive_fallback_preserves_the_centre_of_a_solid_stud_on_skin() -> None:
    y, x = np.mgrid[-156:157, -198:199]
    radius = np.hypot(x, y)
    rgb = np.full((313, 397, 3), (184, 135, 115), np.uint8)
    rgb[x + 0.3 * y > 37] = (69, 118, 132)
    rgb[radius < 51] = (187, 67, 89)
    rgb[radius < 35] = (137, 48, 70)
    mask = _fallback_prompt(cv2.GaussianBlur(rgb, (3, 3), 0.8), box=(0.33, 0.283, 0.67, 0.717))
    assert mask[radius < 28].mean() > 0.9
    assert mask[(radius > 39) & (radius < 47)].mean() > 0.87
    assert mask[(radius > 55) & (radius < 64)].mean() < 0.04


def test_interactive_fallback_does_not_smooth_the_gaps_between_petals() -> None:
    y, x = np.mgrid[-148:149, -183:184]
    angle = np.arctan2(y, x)
    petals = np.hypot(x, y) < 38 + 8 * np.cos(angle * 7)
    rgb = np.full((297, 367, 3), (68, 77, 95), np.uint8)
    rgb[x + y < -37] = (211, 156, 136)
    rgb[petals] = (202, 72, 124)
    box = (0.35, 0.32, 0.65, 0.68)
    mask = _fallback_prompt(cv2.GaussianBlur(rgb, (3, 3), 0.88), box=box)
    gaps = (np.hypot(x, y) < 41) & ~petals
    assert mask[petals].mean() > 0.87
    assert mask[gaps].mean() < 0.17


@pytest.mark.parametrize("cutout", [False, True])
def test_interactive_fallback_separates_pale_metal_from_a_similar_backdrop(cutout: bool) -> None:
    y, x = np.mgrid[-152:153, -180:181]
    u, v = (x + 0.19 * y) / 61, (y - 0.19 * x) / 54
    metal = np.hypot(u, v) < 1
    if cutout:
        metal &= np.hypot(u + 0.49, v - 0.12) > 0.85
    rgb = np.full((305, 361, 3), (194, 148, 122), np.uint8)
    rgb[x + y * 0.35 < -39] = (176, 139, 116)
    rgb[y - x * 0.11 > 37] = (211, 184, 168)
    shine = 8 * np.sin(u * 4 + v) + 18 * np.cos(np.arctan2(v, u) * 2)
    rgb[metal] = (203, 174, 147) + shine[metal, None]
    rgb = cv2.GaussianBlur(rgb, (5, 5), 0.79)
    left, top, width, height = cv2.boundingRect(metal.astype(np.uint8))
    box = (
        (left - 18) / 360, (top - 18) / 304,
        (left + width + 18) / 360, (top + height + 18) / 304,
    )
    mask = _fallback_prompt(rgb, box=box)
    assert mask[metal].mean() > 0.79
    assert np.count_nonzero((mask >= 0.5) & ~metal) < metal.sum() * 0.17


def test_interactive_fallback_recovers_a_small_coloured_shape_across_split_fabric() -> None:
    y, x = np.mgrid[-145:146, -175:176]
    u, v = x / 60, y / 54
    piece = (u * u + v * v - 0.72) ** 3 + u * u * v ** 3 < 0
    rgb = np.full((291, 351, 3), (46, 72, 89), np.uint8)
    rgb[x + y * 0.39 < -36] = (176, 139, 116)
    rgb[y - x * 0.08 > 39] = (112, 87, 57)
    rgb[x + y > 36] = (74, 108, 126)
    rgb[piece] = (127, 101, 77) + (18 * np.cos(np.arctan2(v, u) * 2))[piece, None]
    mask = _fallback_prompt(cv2.GaussianBlur(rgb, (5, 5), 0.85), box=(0.29, 0.24, 0.71, 0.77))
    assert mask[piece].mean() > 0.86
    assert np.count_nonzero((mask >= 0.5) & ~piece) < piece.sum() * 0.1


def test_box_click_retains_print_but_obeys_exclusion_and_neighbouring_objects() -> None:
    y, x = np.mgrid[:315, :433]
    sign = (x >= 89) & (x < 345) & (y > 67) & (y < 253)
    rgb = np.full((315, 433, 3), (37, 55, 91), np.uint8)
    rgb[x + 0.23 * y > 285] = (127, 95, 75)
    rgb[sign] = (183, 41, 65)
    print_area = sign & (abs(x - 219) < 96) & (abs(y - 155) < 55) & (x % 35 < 21)
    rgb[print_area] = (229, 236, 241)
    rgb[96:208, 358:381] = (183, 41, 65)
    positive = (119 / 432, 160 / 314)
    negative = (185 / 432, 160 / 314)
    box = (0.12, 0.13, 0.91, 0.90)
    mask = _fallback_prompt(rgb, [positive], [1], box)
    assert mask[print_area].mean() > 0.90
    assert mask[sign & ~print_area].mean() > 0.90
    assert mask[96:208, 358:381].mean() < 0.02
    excluded = _fallback_prompt(rgb, [positive, negative], [1, 0], box)
    assert excluded[160, 119] > 0.90 and excluded[160, 185] < 0.08


def test_click_inside_box_selects_only_the_indicated_piece_even_with_matching_paint() -> None:
    rgb = np.full((312, 437, 3), (64, 81, 96), np.uint8)
    rgb[55:256, 65:203] = (205, 78, 83)
    rgb[55:256, 232:369] = (205, 78, 83)
    box = (0.08, 0.09, 0.92, 0.9)
    a, b = (0.31, 0.44), (0.63, 0.59)
    one = _fallback_prompt(rgb, [a], [1], box)
    both = _fallback_prompt(rgb, [a, b], [1, 1], box)
    for mask in (one, both):
        assert mask[62:250, 71:197].mean() > 0.97
        assert mask[63:249, 210:224].mean() < 0.03
    assert one[63:249, 241:361].mean() < 0.03
    assert both[63:249, 241:361].mean() > 0.97
    assert np.array_equal(both, _fallback_prompt(rgb, [b, a], [1, 1], box))


def test_box_click_on_a_thin_clasp_does_not_promote_the_blurred_fringe() -> None:
    h, w = 627, 871
    y, x = np.mgrid[:h, :w]
    x, y = x - 389, y - 340
    clasp = (abs(y - 0.77 * x) < 2.4) & (abs(x) <= 13)
    source = np.empty((h, w, 3), np.float32)
    source[:] = (112, 84, 68)
    source += (7 * np.sin(y / 28 + x / 46) + 8 * np.sin(x / 87 - y / 35))[..., None]
    source[clasp] = (39, 191, 218)
    rgb = np.rint(cv2.GaussianBlur(source, (3, 3), 0.76)).astype(np.uint8)
    mask = _fallback_prompt(rgb, [(389 / 870, 340 / 626)], [1], (369 / 870, 320 / 626, 409 / 870, 360 / 626))
    assert np.count_nonzero((mask >= 0.5) & ~clasp) < 0.1 * clasp.sum()
    assert mask[clasp].mean() > 0.8


def test_box_click_protects_a_knitted_patch_when_there_is_a_similar_backdrop() -> None:
    y, x = np.mgrid[:361, :401]
    r = ((x - 207) / 78) ** 2 + ((y - 191) / 78) ** 2
    fabric = r < 1.0
    rgb = np.full((361, 401, 3), (55, 64, 83), np.uint8)
    rgb[x - y * 0.08 < 169] = (162, 139, 117)
    rgb[x + 0.25 * y > 212] = (220, 203, 188)
    rgb[y < 178 - x * 0.16] = (124, 78, 91)
    bright = 14 * np.sin(0.2 * x - y * 0.08) * np.cos(0.25 * y) + 12 * np.cos(0.12 * y)
    rgb[fabric] = (213, 209, 202) + bright[fabric, None]
    box = (0.25, 0.22, 0.78, 0.85)
    mask = _fallback_prompt(rgb, [(207 / 400, 191 / 360)], [1], box)
    assert mask[fabric].mean() > 0.91
    assert np.count_nonzero((mask >= 0.5) & ~fabric) < 0.08 * fabric.sum()


@pytest.mark.parametrize("op", ["add", "subtract", "intersect"])
@pytest.mark.parametrize("invert", [False, True])
def test_striped_mask_modifiers_match_whole_gradients_and_preserve_shared_mattes(op, invert) -> None:
    from portrait_craft.core.edit_settings import (
        LinearGradientMask,
        LocalMaskModifier,
        RadialGradientMask,
    )
    from portrait_craft.retouch.local_masks import _linear_gradient_mask, _radial_gradient_mask

    size = (539, 403)
    linear = LinearGradientMask(start=(0.15, 0.92), end=(0.69, 0.07))
    radial = RadialGradientMask(center=(0.52, 0.36), radii=(0.39, 0.46), angle=-32.3, feather=0.71)
    subject = np.random.default_rng(661).uniform(-0.05, 1.05, size[::-1]).astype(np.float32)
    saved = subject.copy()
    subject.setflags(write=False)
    layer = LocalAdjustment(
        id="composite",
        mask_type="radial_gradient",
        radial_gradient=radial,
        modifiers=[
            LocalMaskModifier(kind="linear_gradient", op=op, invert=invert, linear_gradient=linear),
            LocalMaskModifier(kind="background", op="subtract", invert=True),
            LocalMaskModifier(kind="radial_gradient", op="add", radial_gradient=radial),
            LocalMaskModifier(kind="subject", op="intersect"),
        ],
        opacity=0.87,
    )
    ring = _radial_gradient_mask(radial, size, size, (0, 0))
    fade = _linear_gradient_mask(linear, size, size, (0, 0))
    if invert:
        fade = 1.0 - fade
    if op == "add":
        expected = ring + (1.0 - ring) * fade
    elif op == "subtract":
        expected = ring * (1.0 - fade)
    else:
        expected = ring * fade
    inverse = 1.0 - np.clip(1.0 - subject, 0.0, 1.0)
    expected *= 1.0 - inverse
    expected += (1.0 - expected) * ring
    expected *= np.clip(subject, 0.0, 1.0)
    expected *= np.float32(0.87)

    full = rasterize_local_mask(layer, size, subject_matte=subject)
    cut = np.s_[63:389, 17:528]
    roi = rasterize_local_mask(
        layer, size, crop_size=(511, 326), origin=(17, 63), subject_matte=subject[cut],
    )
    assert np.array_equal(full, expected)
    assert np.array_equal(roi, expected[cut])
    assert np.array_equal(subject, saved)
    assert not np.shares_memory(full, subject)


def test_gradient_rasterization_limits_work_rows_for_base_and_modifiers(monkeypatch) -> None:
    from portrait_craft.core.edit_settings import LocalMaskModifier
    from portrait_craft.retouch import local_masks

    draw = local_masks._radial_gradient_mask
    calls = []

    def record(rad, size, target_size, origin):
        calls.append((target_size, origin))
        return draw(rad, size, target_size, origin)

    monkeypatch.setattr(local_masks, "_radial_gradient_mask", record)
    layer = LocalAdjustment(
        id="stack", mask_type="radial_gradient",
        modifiers=[LocalMaskModifier(kind="radial_gradient", op="intersect")],
    )
    mask = rasterize_local_mask(layer, (5701, 3877), crop_size=(1187, 631), origin=(1823, 1491))
    assert mask.shape == (631, 1187) and np.any(mask)
    assert sum(dims[1] for dims, _ in calls) == 2 * 631
    assert max(dims[1] for dims, _ in calls) <= 128
    assert all(dims[0] == 1187 and x == 1823 and 1491 <= y < 2122 for dims, (x, y) in calls)


def test_box_click_preserves_a_closed_object_when_a_similar_colour_crosses_the_box_edge() -> None:
    h, w = 429, 495
    y, x = np.mgrid[:h, :w].astype(np.float32)
    u, v = (x - 289) / 214, (y - 177) / 294
    panel = (np.abs(u) < 0.5) & (np.abs(v) < 0.5)
    diagonal = v - 0.37 * u - 0.035
    occluder = (u > 0.01) & (np.abs(diagonal) < 0.15)
    image = np.full((h, w, 3), (25, 37, 61), np.float32)
    image[y + x * 0.08 >= 177] = (65, 54, 50)
    image[(x / 71 + y / 123) % 1 > 0.72] = (141, 132, 136)
    shade = 9 * np.cos(5.3 * u) + 7 * np.sin(6 * v)
    image[panel] = (211, 114, 55) + shade[panel, None]
    image[occluder] = (218, 148, 105) + 18 * np.cos(11 * diagonal[occluder, None])
    rgb = cv2.GaussianBlur(image.astype(np.uint8), (3, 3), 0.63)
    mask = _fallback_prompt(rgb, [(0.53, 0.27)], [1], (0.32, 0.02, 0.85, 0.81))
    assert mask[occluder & panel].mean() < 0.10
    assert mask[panel & ~occluder].mean() > 0.83


def test_box_click_distinguishes_a_large_inner_print_from_its_backing() -> None:
    y, x = np.mgrid[:383, :473]
    u = (x - 236) / 102.0
    v = (y - 191) / 88.0
    panel = (abs(u) < 1) & (abs(v) < 1)
    ink = (abs(u) < 0.86) & (abs(v) < 0.81) & ((abs(u) > 0.42) | (v > 0.44))
    rgb = np.full((383, 473, 3), (44, 64, 87), np.uint8)
    rgb[x + 0.23 * y > 257] = (139, 101, 73)
    rgb[panel] = (187, 39, 75)
    rgb[ink] = (229, 238, 248)
    box = (0.244, 0.208, 0.756, 0.792)
    body, mark = (0.5, 114 / 382), (0.5, 246 / 382)
    detail = _fallback_prompt(rgb, [mark], [1], box)
    whole = _fallback_prompt(rgb, [body], [1], box)
    excluded = _fallback_prompt(rgb, [body, mark], [1, 0], box)
    assert detail[ink].mean() > 0.95 and detail[panel & ~ink].mean() < 0.04
    assert whole[panel].mean() > 0.95 and whole[~panel].mean() < 0.02
    assert excluded[ink].mean() < 0.04 and excluded[panel & ~ink].mean() > 0.95


@pytest.mark.parametrize("visible", [True, False])
def test_color_pick_samples_the_layer_input_and_skips_later_masks(visible, monkeypatch) -> None:
    from portrait_craft.retouch import local_masks

    source = np.full((43, 65, 3), [0.15792, 0.54123, 0.68454], dtype=np.float32)
    earlier = LocalAdjustment(
        id="earlier", mask_type="background", adjustments=LocalToneAdjustments(hue_shift=65),
    )
    target = LocalAdjustment(
        id="target", visible=visible, mask_type="background", adjustments=LocalToneAdjustments(exposure=-1.7),
        range_mask=RangeMaskSettings(mode="color", tolerance=7),
    )
    later = earlier.model_copy(update={"id": "later"})
    layers = [earlier, target, later]
    expected = local_masks.apply_local_adjustments(source, [earlier])
    assert not np.array_equal(expected, source)
    capture = LocalMaskPreview("target", sample_at=(27, 13))
    calls = []
    rasterize = local_masks.rasterize_local_mask

    def record(layer, *args, **kwargs):
        calls.append(layer.id)
        return rasterize(layer, *args, **kwargs)

    monkeypatch.setattr(local_masks, "rasterize_local_mask", record)
    local_masks.apply_local_adjustments(source, layers, preview=capture)
    assert calls == ["earlier"]
    assert capture.mask is None and capture.sample_rgb is not None
    np.testing.assert_array_equal(capture.sample_rgb, expected[13, 27])

    target.range_mask.target_rgb = capture.sample_rgb
    current = LocalMaskPreview("target")
    rendered = local_masks.apply_local_adjustments(source, layers, preview=current)
    assert calls == ["earlier", "earlier", "target", "later"]
    assert current.mask is not None and current.mask[13, 27] == 1
    assert not np.array_equal(rendered, expected)


def test_color_pick_in_a_cropped_byte_buffer_respects_origin_and_bounds() -> None:
    from portrait_craft.retouch.local_masks import apply_local_adjustments

    source = np.arange(20 * 48 * 3, dtype=np.uint8).reshape(20, 48, 3)
    crop = source[8:16, 12:23]
    layer = LocalAdjustment(id="target", range_mask=RangeMaskSettings(mode="color"))
    for point in [(12, 8), (22, 15), (20, 11), (11, 10), (23, 10), (14, 7), (14, 16)]:
        x, y = point
        capture = LocalMaskPreview("target", sample_at=point)
        assert apply_local_adjustments(
            crop, [layer], full_size=(48, 20), origin=(12, 8), preview=capture,
        ) is crop
        if 12 <= x < 23 and 8 <= y < 16:
            np.testing.assert_array_equal(capture.sample_rgb, source[y, x] / 255.0)
        else:
            assert capture.sample_rgb is None


def test_point_on_shaded_yellow_material_keeps_the_bright_center() -> None:
    h, w = 280, 401
    y, x = np.mgrid[:h, :w].astype(np.float32)
    lab = np.stack((24 + 26 * y / h, 39 * x / w - 19, -32 + 26 * y / h), axis=-1)
    label = (x > 118) & (x < 253) & (y > 75) & (y < 196)
    shade = np.clip((y - 113) / 53, 0.0, 1.0)
    lab[label, 0] = 93 - 12 * shade[label]
    lab[label, 1] = -1 + 12 * shade[label]
    lab[label, 2] = 27
    # A neighboring warm surface and the cool background must stay outside.
    lab[75:196, 253:282] = (72, 23, 24)
    pixels = np.rint(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255).astype(np.uint8)
    ctx = SemanticMaskContext(full_size=(w, h), full_source_u8=pixels)
    mask, _, _ = ctx.predict_interactive_full([(182 / (w - 1), 172 / (h - 1))], [1], None)
    assert mask[88:110, 154:215].mean() > 0.7
    assert mask[163:183, 145:225].mean() > 0.94
    assert mask[86:181, 259:278].mean() < 0.05
    assert mask[16:66].mean() < 0.02


def test_color_pick_uses_the_entire_pixel_under_the_pointer_after_rotation() -> None:
    from portrait_craft.core.edit_settings import Framing
    from portrait_craft.core.framing import Frame

    w, h = 257, 199
    frame = Frame.create((w, h), Framing(rotation=90))
    # At 200% both screen samples of a one-pixel stripe have the same colour.
    for x, y in [(0, 0), (12, 228), (180, 37), (h - 1, w - 1)]:
        for dx in (0.0, 0.25, 0.75, 0.999):
            for dy in (0.0, 0.25, 0.75, 0.999):
                point = ((x + dx) / h, (y + dy) / w)
                assert LocalMaskPreview.for_color("target", point, frame).sample_at == (y, h - 1 - x)
    assert LocalMaskPreview.for_color("target", (1.0, 1.0), frame).sample_at == (w - 1, 0)


@pytest.mark.parametrize("crossing", [True, False])
@pytest.mark.parametrize("tone", [(183, 122, 180), (191, 140, 184)])
def test_interactive_box_distinguishes_a_crossing_strap_from_print(tone, crossing: bool) -> None:
    h, w = 332, 413
    y, x = np.mgrid[:h, :w]
    fabric = ((x - 206) / 108) ** 4 + ((y - 166) / 109) ** 4 < 1
    d = y - 166 - 0.37 * (x - 206)
    band = abs(d) < 32
    if not crossing:
        band &= fabric
    rgb = np.full((h, w, 3), (58, 59, 61), dtype=np.uint8)
    rgb[y + 0.08 * x < 172] = (42, 62, 91)
    rgb[fabric] = (173, 107, 175)
    rgb[84:107, 168:195] = (158, 92, 160)  # A shadow entirely inside the upper piece.
    rgb[band] = tone
    rgb = cv2.GaussianBlur(rgb, (5, 5), 0.82)
    first, second = (0.57, 0.30), (0.43, 0.70)
    box = (0.19, 0.12, 0.81, 0.88)
    sides = (fabric & (d <= -32), fabric & (d >= 32))
    area = band & fabric
    full = _fallback_prompt(rgb, box=box)
    assert min(full[side].mean() for side in sides) > 0.94
    assert full[~fabric].mean() < 0.01
    if not crossing:
        assert full[area].mean() > 0.94
        return
    assert full[area].mean() < 0.09

    for bounds in (None, box):
        single = _fallback_prompt(rgb, [first], [1], bounds)
        assert single[sides[0]].mean() > 0.93
        assert single[90:101, 173:190].mean() > 0.84
        assert single[sides[1]].mean() < 0.02
        assert single[area].mean() < 0.06
        both = _fallback_prompt(rgb, [first, second], [1, 1], bounds)
        assert min(both[side].mean() for side in sides) > 0.93
        assert both[area].mean() < 0.09
        assert np.array_equal(both, _fallback_prompt(rgb, [second, first], [1, 1], bounds))
        strap = _fallback_prompt(rgb, [(0.5, 0.5)], [1], bounds)
        assert strap[area].mean() > 0.94
        assert max(strap[side].mean() for side in sides) < 0.05
    minus = _fallback_prompt(rgb, [first, (0.5, 0.5)], [1, 0], box)
    assert minus[sides[0]].mean() > 0.93
    assert minus[area].mean() < 0.06


@pytest.mark.parametrize("scale", [1, 3])
@pytest.mark.parametrize("paper, ink", [((212, 45, 58), (228, 236, 247)), ((240, 214, 163), (72, 55, 53))])
def test_box_click_on_print_keeps_other_letters_but_not_paper_or_another_object(scale, paper, ink) -> None:
    height, width = 347, 503
    source = np.full((height, width, 3), (54, 79, 98), dtype=np.uint8)
    source[74:274, 84:418] = paper
    painted = np.zeros((height, width), np.uint8)
    cv2.putText(painted, "STUDIO", (107, 197), cv2.FONT_HERSHEY_SIMPLEX, 2.43, 1, 7)
    source[painted > 0] = ink
    source[110:218, 432:455] = ink
    _, ids, parts, _ = cv2.connectedComponentsWithStats(painted)
    letters = sorted(range(1, len(parts)), key=lambda k: parts[k, 0])
    assert len(letters) == 6
    distance = cv2.distanceTransform(painted, cv2.DIST_L2, 5)

    def click(index):
        y, x = np.unravel_index(np.argmax(distance * (ids == letters[index])), painted.shape)
        return (x * scale + scale // 2) / (width * scale - 1), (y * scale + scale // 2) / (height * scale - 1)

    rgb = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    box = (0.12, 0.14, 0.93, 0.86)
    first, other, removed = click(0), click(5), click(3)
    for points, labels in (([first], [1]), ([other, first], [1, 1]), ([first, removed], [1, 0])):
        mask = _fallback_prompt(rgb, points, labels, box)
        small = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)
        for k in letters:
            mean = small[ids == k].mean()
            if k == letters[3] and 0 in labels:
                assert mean < 0.05
            else:
                assert mean > 0.89
        assert small[ids == 0].mean() < 0.005
        assert small[110:218, 432:455].max() < 0.05
    if scale > 1:
        # At this scale adjacent source pixels can share one analysis pixel.
        # The two clicks should still distinguish a letter from its backing.
        cx, cy = (round(q * (n - 1)) for q, n in zip(removed, rgb.shape[1::-1], strict=True))
        while np.array_equal(rgb[cy + 1, cx], ink):
            cy += 1
        assert np.array_equal(rgb[cy + 1, cx], paper)
        edge = (cx / (rgb.shape[1] - 1), cy / (rgb.shape[0] - 1))
        backing = (edge[0], (cy + 1) / (rgb.shape[0] - 1))
        glyphs = _fallback_prompt(rgb, [edge], [1], box)
        assert glyphs[cy, cx] > 0.9 and glyphs[cy + 1, cx] < 0.05
        assert glyphs[109 * scale, 198 * scale] < 0.05
        page = _fallback_prompt(rgb, [backing], [1], box)
        assert page[cy + 1, cx] > 0.95
        assert page[85 * scale:255 * scale, 100 * scale:397 * scale].mean() > 0.93
        minus = _fallback_prompt(rgb, [first, edge], [1, 0], box)
        assert minus[cy, cx] < 0.05
        kept = cv2.resize(minus, (width, height), interpolation=cv2.INTER_AREA)
        assert kept[ids == letters[3]].mean() < 0.05
        assert kept[ids == letters[5]].mean() > 0.9
    for clicks in ([(0.38, 0.3)], [(0.38, 0.3), first]):
        whole = _fallback_prompt(rgb, clicks, [1] * len(clicks), box)
        assert whole[88 * scale:260 * scale, 99 * scale:400 * scale].mean() > 0.95
        assert whole[230 * scale:260 * scale, 375 * scale:400 * scale].mean() > 0.95
        assert whole[110 * scale:218 * scale, 436 * scale:453 * scale].mean() < 0.05


def test_box_click_does_not_group_a_row_of_separate_buttons() -> None:
    img = np.full((320, 477, 3), (64, 81, 96), dtype=np.uint8)
    img[60:263, 51:426] = (63, 102, 161)
    locations = [(86, 157, 19), (158, 165, 22), (238, 161, 27), (316, 159, 23), (377, 163, 17)]
    for x, y, radius in locations:
        cv2.circle(img, (x, y), radius, (229, 230, 232), -1)
        for dx in (-5, 5):
            cv2.circle(img, (x + dx, y), 2, (63, 102, 161), -1)
    mask = _fallback_prompt(img, [(238 / 476, 170 / 319)], [1], (0.06, 0.09, 0.94, 0.91))
    assert mask[170, 238] > 0.95
    for x, y, _ in locations:
        if x != 238:
            assert mask[y + 7, x] < 0.03
