"""Comprehensive tests for Route G (Stage 1):
- G1: Interactive 3D dual-source virtual studio relight & pore preservation (r >= 0.995)
- G2: 8-class AI semantic local masks 2.0 + scale-normalized local texture operators (MAE <= 1/255)
- G3: Per-point Wacom stylus pressure across all manual brush engines & cache invalidation
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from portrait_craft.ai_runtime.vision import FaceParsingMaps
from portrait_craft.core.edit_settings import (
    BrushStroke,
    DodgeBurnStroke,
    EditSettings,
    FreqSepHighStroke,
    FreqSepLowStroke,
    FrequencySeparationSettings,
    LinearGradientMask,
    LocalAdjustment,
    LocalMaskModifier,
    LocalToneAdjustments,
    RelightSettings,
    VirtualLightSource,
)
from portrait_craft.core.models import PresetConfig, RetouchStrengths
from portrait_craft.core.preview_cache import _roi_halo_pixels, build_stage1_retouch_signature
from portrait_craft.retouch.adjustments import apply_adjustments_float
from portrait_craft.retouch.clothing import SemanticMatte
from portrait_craft.retouch.dodge_burn import compute_manual_dodge_burn_offset
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.freq_sep import apply_frequency_separation
from portrait_craft.retouch.local_masks import (
    apply_local_adjustments,
    estimate_local_masks_roi_halo,
    rasterize_local_mask,
    resolve_local_spatial_sigmas,
)
from portrait_craft.retouch.relight import (
    apply_low_frequency_relight,
    measure_high_freq_preservation,
    preset_virtual_lights,
)
from portrait_craft.retouch.semantic_masks import (
    SEMANTIC_LOCAL_MASK_TYPES,
    SemanticMaskContext,
)


def _make_textured_portrait(w: int = 384, h: int = 384) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic portrait with fine skin micro-pores, spherical face normals & sky band."""
    rng = np.random.default_rng(20261209)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w * 0.5) / (w * 0.28)
    yn = (yy - h * 0.52) / (h * 0.30)
    r2 = xn * xn + yn * yn
    inside = r2 < 1.0

    # Background: blue sky top + warm wall bottom
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    sky_grad = np.clip(1.0 - yy / (h * 0.48), 0.0, 1.0)
    rgb[..., 0] = 0.42 + 0.12 * (1.0 - sky_grad)
    rgb[..., 1] = 0.58 + 0.14 * sky_grad
    rgb[..., 2] = 0.72 + 0.20 * sky_grad
    lower = yy > h * 0.46
    rgb[lower] = np.array([0.46, 0.43, 0.40], dtype=np.float32)

    # Spherical portrait head with fine micro-pore texture
    nz = np.sqrt(np.maximum(0.05, 1.0 - np.clip(r2, 0.0, 0.95)))
    base_skin = np.stack(
        [
            0.66 + 0.12 * nz,
            0.50 + 0.10 * nz,
            0.42 + 0.08 * nz,
        ],
        axis=-1,
    )
    pores = rng.normal(0.0, 0.024, size=(h, w, 1)).astype(np.float32)
    skin_tex = np.clip(base_skin + pores, 0.04, 0.96)
    subject = np.clip(1.0 - np.maximum(0.0, (np.sqrt(r2) - 0.92) / 0.08), 0.0, 1.0).astype(
        np.float32
    )
    rgb = rgb * (1.0 - subject[..., None]) + skin_tex * subject[..., None]

    # Smooth 3D surface normals (+Z points toward camera matching relight.py convention)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 0] = np.where(inside, xn * 0.85, 0.0)
    normals[..., 1] = np.where(inside, yn * 0.85, 0.0)
    normals[..., 2] = np.where(inside, nz, 1.0)
    norm_len = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norm_len, 1e-5)
    return rgb, subject, normals


def _make_mock_face_and_parsing(w: int, h: int) -> tuple[AnalyzedFace, FaceParsingMaps]:
    """Build a synthetic AnalyzedFace and matching SegFormer 19-class FaceParsingMaps."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    face_skin = ((xx - w * 0.5) ** 2 + (yy - h * 0.50) ** 2 < (w * 0.18) ** 2).astype(np.float32)
    hair = (((xx - w * 0.5) ** 2 / (w * 0.22) ** 2 + (yy - h * 0.30) ** 2 / (h * 0.14) ** 2) < 1.0).astype(
        np.float32
    )
    lips = (((xx - w * 0.5) ** 2 / (w * 0.06) ** 2 + (yy - h * 0.60) ** 2 / (h * 0.025) ** 2) < 1.0).astype(
        np.float32
    )
    left_eye = ((xx - w * 0.43) ** 2 + (yy - h * 0.47) ** 2 < (w * 0.028) ** 2).astype(np.float32)
    right_eye = ((xx - w * 0.57) ** 2 + (yy - h * 0.47) ** 2 < (w * 0.028) ** 2).astype(np.float32)
    eyes = np.maximum(left_eye, right_eye)
    brows = (
        ((np.abs(xx - w * 0.43) < w * 0.04) | (np.abs(xx - w * 0.57) < w * 0.04))
        & (np.abs(yy - h * 0.42) < h * 0.015)
    ).astype(np.float32)
    zeros = np.zeros((h, w), dtype=np.float32)
    parsing = FaceParsingMaps(
        classes_19=np.zeros((h, w), dtype=np.uint8),
        skin=face_skin,
        eyeglass_region=zeros,
        eyeglass_frame=zeros,
        hair=hair,
        makeup_protect=zeros,
        lips_and_brows=np.maximum(lips, brows),
        earrings=zeros,
        neck=zeros,
        neck_jewelry=zeros,
        clothing=zeros,
        hat=zeros,
        model_id="mock-segformer",
        eyes=eyes,
        lips=lips,
        eyebrows=brows,
    )
    landmarks = np.zeros((468, 2), dtype=np.float32)
    landmarks[:, 0] = w * 0.5
    landmarks[:, 1] = h * 0.5
    face = AnalyzedFace(
        landmarks=landmarks,
        skin_mask=np.rint(face_skin * 255).astype(np.uint8),
        bounds=(int(w * 0.3), int(h * 0.28), int(w * 0.7), int(h * 0.72)),
    )
    return face, parsing


# ---------------------------------------------------------------------------
# G1: Interactive 3D Dual-Source Relight Tests
# ---------------------------------------------------------------------------


def test_g1_dual_3d_relight_directionality_gel_and_pore_preservation() -> None:
    rgb, subject, normals = _make_textured_portrait(384, 384)

    # Left key light + right cyan rim light
    left_key = RelightSettings(
        preset="custom",
        strength=90.0,
        preserve_background=90.0,
        key_light=VirtualLightSource(
            enabled=True, x=0.10, y=0.28, z=0.55, intensity=80.0,
            cone_angle=60.0, falloff=40.0, warmth=25.0, color_hex="#FFAA5A",
        ),
        rim_light=VirtualLightSource(
            enabled=True, x=0.92, y=0.25, z=0.32, intensity=55.0,
            cone_angle=55.0, falloff=45.0, color_hex="#68B8FF",
        ),
    )
    right_key = RelightSettings(
        preset="custom",
        strength=90.0,
        preserve_background=90.0,
        key_light=VirtualLightSource(
            enabled=True, x=0.90, y=0.28, z=0.55, intensity=80.0,
            cone_angle=60.0, falloff=40.0, warmth=25.0, color_hex="#FFAA5A",
        ),
        rim_light=VirtualLightSource(enabled=False, intensity=0.0),
    )

    out_left = apply_low_frequency_relight(
        rgb, left_key, subject_matte=subject, surface_normals=normals,
    )
    out_right = apply_low_frequency_relight(
        rgb, right_key, subject_matte=subject, surface_normals=normals,
    )
    assert out_left.dtype == np.float32 and out_right.dtype == np.float32

    # Verify directional response: left cheek brighter under left key than right key
    left_cheek = slice(160, 220), slice(125, 165)
    right_cheek = slice(160, 220), slice(220, 260)
    luma_left_on_left = float(out_left[left_cheek].mean())
    luma_right_on_left = float(out_right[left_cheek].mean())
    luma_right_on_right = float(out_right[right_cheek].mean())
    assert luma_left_on_left > luma_right_on_left + 0.015
    assert luma_right_on_right > float(out_right[left_cheek].mean()) + 0.015

    # Hard fidelity gate: high-frequency skin pores must preserve r >= 0.995
    rgb_u8 = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_u8 = np.rint(np.clip(out_left, 0.0, 1.0) * 255.0).astype(np.uint8)
    metrics = measure_high_freq_preservation(rgb_u8, out_u8, mask=subject)
    pore_r = metrics["hf_correlation"]
    assert pore_r >= 0.995, f"Expected pore correlation >= 0.995, got {pore_r:.5f}"

    # No highlight clipping / NaN
    assert np.all(np.isfinite(out_left))
    assert float(out_left.max()) <= 1.0
    assert float(out_left.min()) >= 0.0


def test_g1_relight_backward_compat_and_custom_default_strength() -> None:
    # Classic preset seeds valid key + rim lights
    key, rim = preset_virtual_lights("warm_sunset")
    assert key.enabled and key.intensity > 0
    assert rim.enabled

    # Custom preset without explicit strength defaults to 100 when active light exists
    s_default = RelightSettings(
        preset="custom",
        key_light=VirtualLightSource(enabled=True, intensity=70.0),
    )
    assert s_default.strength == 100.0

    # Explicit strength=0 must remain muted (no-op)
    s_muted = RelightSettings(
        preset="custom",
        strength=0.0,
        key_light=VirtualLightSource(enabled=True, intensity=70.0),
    )
    assert s_muted.strength == 0.0
    rgb, subject, normals = _make_textured_portrait(128, 128)
    out = apply_low_frequency_relight(
        rgb, s_muted, subject_matte=subject, surface_normals=normals,
    )
    np.testing.assert_array_equal(out, rgb)


# ---------------------------------------------------------------------------
# G2: 8-Class AI Semantic Local Masks 2.0 + Scale-Normalized Texture Operators
# ---------------------------------------------------------------------------


def test_g2_all_8_semantic_masks_and_boolean_modifiers() -> None:
    w, h = 256, 256
    rgb, subject, _ = _make_textured_portrait(w, h)
    face, parsing = _make_mock_face_and_parsing(w, h)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    body_skin = ((np.abs(xx - w * 0.5) < w * 0.14) & (yy > h * 0.72) & (yy < h * 0.85)).astype(np.float32)
    clothing = ((np.abs(xx - w * 0.5) < w * 0.24) & (yy >= h * 0.82)).astype(np.float32)
    sem_matte = SemanticMatte(
        clothing=clothing,
        person=subject,
        clothing_coverage=float(clothing.mean()),
        body_skin=body_skin,
        hair=parsing.hair,
        face_skin=parsing.skin,
    )
    depth = np.clip(1.0 - yy / float(h), 0.0, 1.0).astype(np.float32)
    depth[subject > 0.3] = 0.85
    depth[yy < h * 0.40] = 0.08  # Far sky band at top

    ctx = SemanticMaskContext(
        full_size=(w, h),
        full_source_u8=np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8),
        faces=[face],
        subject_matte_full=subject,
        clothing_matte_full=sem_matte,
        depth_map_full=depth,
        parsed_by_face={0: ((0, 0, w, h), parsing)},
    )

    assert len(SEMANTIC_LOCAL_MASK_TYPES) == 8
    for mask_kind in SEMANTIC_LOCAL_MASK_TYPES:
        m = ctx.get_full(mask_kind)
        assert m.shape == (h, w)
        assert m.dtype == np.float32
        assert float(m.max()) > 0.5, f"Semantic mask '{mask_kind}' unexpectedly empty"

    # Composite boolean: face_skin SUBTRACT top linear gradient + feather + invert round-trip
    base_layer = LocalAdjustment(
        id="sem-face",
        mask_type="face_skin",
        feather=0.15,
        modifiers=[
            LocalMaskModifier(
                op="subtract",
                kind="linear_gradient",
                linear_gradient=LinearGradientMask(start=(0.5, 0.35), end=(0.5, 0.55)),
            )
        ],
        adjustments=LocalToneAdjustments(clarity=0.25, whites=0.15, blacks=-0.10),
    )
    m_base = rasterize_local_mask(base_layer, (w, h), semantic_ctx=ctx)
    assert m_base.shape == (h, w)
    # Upper half of face subtracted, lower cheek preserved
    assert float(m_base[int(h * 0.58), int(w * 0.50)]) > float(m_base[int(h * 0.36), int(w * 0.50)]) + 0.3


def test_g2_local_spatial_operators_scale_normalized_and_roi_export_mae_under_1_255() -> None:
    """Hard gate: clarity, sharpness, dehaze & hue_shift must keep 1:1 ROI vs full export MAE <= 1.0/255."""
    w, h = 768, 512
    rgb, subject, _ = _make_textured_portrait(w, h)
    # Add rich high-frequency details and sky haze across the frame
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pattern = 0.05 * np.sin(xx * 0.35) * np.cos(yy * 0.35)
    rgb = np.clip(rgb + pattern[..., None], 0.03, 0.97).astype(np.float32)

    # Check scale normalization across resolutions
    s_small = resolve_local_spatial_sigmas((768, 512))
    s_large = resolve_local_spatial_sigmas((3072, 2048))
    assert s_large["clarity_sigma"] > s_small["clarity_sigma"]
    assert s_large["sharpness_sigma"] > s_small["sharpness_sigma"]
    assert s_large["dehaze_sigma"] > s_small["dehaze_sigma"]

    layer = LocalAdjustment(
        id="local-tex",
        mask_type="subject",
        feather=0.12,
        adjustments=LocalToneAdjustments(
            exposure=0.20,
            whites=0.18,
            blacks=-0.12,
            hue_shift=14.0,
            clarity=0.45,
            sharpness=0.50,
            dehaze=0.35,
        ),
    )
    settings = EditSettings(local_adjustments=[layer])
    preset = PresetConfig(
        name="test",
        display_name="Test",
        description="Test preset",
        strengths=RetouchStrengths(),
        adjustments=settings,
    )

    # Estimate global atmospheric light (cached once on full image in real pipeline)
    from portrait_craft.retouch.adjustments import estimate_atmospheric_light

    airlight = estimate_atmospheric_light(rgb)
    full_out = apply_local_adjustments(
        rgb,
        [layer],
        full_size=(w, h),
        subject_matte=subject,
        atmospheric_light=airlight,
    )
    # Verify operators actually produced meaningful visual enhancement
    assert float(np.mean(np.abs(full_out - rgb))) > 0.01

    # Simulate 1:1 ROI extraction with pipeline's computed halo
    halo = _roi_halo_pixels(preset, (w, h))
    assert halo >= estimate_local_masks_roi_halo([layer], (w, h)) > 0

    rx0, ry0, rx1, ry1 = 220, 120, 520, 380
    cx0, cy0 = max(0, rx0 - halo), max(0, ry0 - halo)
    cx1, cy1 = min(w, rx1 + halo), min(h, ry1 + halo)

    roi_out = apply_local_adjustments(
        rgb[cy0:cy1, cx0:cx1],
        [layer],
        full_size=(w, h),
        origin=(cx0, cy0),
        subject_matte=subject[cy0:cy1, cx0:cx1],
        atmospheric_light=airlight,
    )
    roi_inner = roi_out[ry0 - cy0 : ry1 - cy0, rx0 - cx0 : rx1 - cx0]
    full_inner = full_out[ry0:ry1, rx0:rx1]

    mae_255 = float(np.mean(np.abs(roi_inner - full_inner)) * 255.0)
    max_err_255 = float(np.max(np.abs(roi_inner - full_inner)) * 255.0)
    assert mae_255 <= 1.0, f"ROI vs full export MAE too high: {mae_255:.4f}/255 (max {max_err_255:.4f}/255)"


# ---------------------------------------------------------------------------
# G3: Wacom Stylus Per-Point Pressure & Cache Signature Tests
# ---------------------------------------------------------------------------


def test_g3_pressure_brush_ramps_opacity_and_validates_length() -> None:
    w, h = 240, 120
    pts = [(0.15, 0.5), (0.50, 0.5), (0.85, 0.5)]
    pressures = [0.20, 0.55, 1.0]

    # Validation rejects mismatched lengths
    with pytest.raises(ValidationError):
        BrushStroke(size=0.14, feather=0.2, flow=1.0, points=pts, pressures=[0.2, 1.0])
    with pytest.raises(ValidationError):
        DodgeBurnStroke(points=pts, pressures=[0.5])

    # Local mask brush with rising stylus pressure: right end substantially denser than left end
    layer = LocalAdjustment(
        id="pen-local",
        strokes=[BrushStroke(size=0.18, feather=0.15, flow=1.0, points=pts, pressures=pressures)],
        adjustments=LocalToneAdjustments(exposure=1.0),
    )
    mask = rasterize_local_mask(layer, (w, h))
    left_val = float(mask[60, int(0.15 * (w - 1))])
    mid_val = float(mask[60, int(0.50 * (w - 1))])
    right_val = float(mask[60, int(0.85 * (w - 1))])
    assert 0.10 < left_val < mid_val < right_val <= 1.0
    assert right_val - left_val > 0.55

    # Dodge & Burn pressure response
    luma = np.full((h, w), 0.5, dtype=np.float32)
    db_stroke = DodgeBurnStroke(
        mode="dodge", radius=0.09, feather=0.2, flow=0.8, range="midtones",
        points=pts, pressures=pressures,
    )
    offset = compute_manual_dodge_burn_offset(luma, [db_stroke], full_size=(w, h))
    assert float(offset[60, int(0.85 * (w - 1))]) > float(offset[60, int(0.15 * (w - 1))]) * 2.5

    # Frequency separation low & high strokes accept per-point pressures cleanly
    rgb = np.full((h, w, 3), 0.55, dtype=np.float32)
    fs_settings = FrequencySeparationSettings(
        low_strokes=[
            FreqSepLowStroke(
                mode="mixer_smooth", radius=0.08, feather=0.3, flow=0.7,
                points=pts, pressures=pressures,
            )
        ],
        high_strokes=[
            FreqSepHighStroke(
                mode="high_heal", radius=0.05, feather=0.3, flow=0.9,
                points=pts, pressures=pressures,
            )
        ],
    )
    res = apply_frequency_separation(rgb, fs_settings)
    assert res.applied and res.image.shape == rgb.shape

    # Stage 1 cache signature must invalidate when stroke pressures change
    p1 = PresetConfig(
        name="p1",
        display_name="P1",
        description="P1",
        strengths=RetouchStrengths(),
        adjustments=EditSettings(dodge_burn_strokes=[db_stroke]),
    )
    p2 = PresetConfig(
        name="p1",
        display_name="P1",
        description="P1",
        strengths=RetouchStrengths(),
        adjustments=EditSettings(
            dodge_burn_strokes=[db_stroke.model_copy(update={"pressures": [0.9, 0.9, 0.9]})]
        ),
    )
    assert build_stage1_retouch_signature(p1) != build_stage1_retouch_signature(p2)


def test_g3_constant_pressure_none_keeps_zero_regression_parity() -> None:
    source = Image.new("RGB", (160, 120), (110, 115, 120))
    s_none = BrushStroke(size=0.2, feather=0.3, flow=0.8, points=[(0.3, 0.5), (0.7, 0.5)])
    s_ones = BrushStroke(
        size=0.2, feather=0.3, flow=0.8, points=[(0.3, 0.5), (0.7, 0.5)], pressures=[1.0, 1.0],
    )
    out_none = apply_adjustments_float(
        np.asarray(source, dtype=np.float32) / 255.0,
        EditSettings(local_adjustments=[LocalAdjustment(id="a", strokes=[s_none], adjustments=LocalToneAdjustments(exposure=0.8))]),
        lambda _: np.zeros((120, 160), dtype=np.float32),
    )
    out_ones = apply_adjustments_float(
        np.asarray(source, dtype=np.float32) / 255.0,
        EditSettings(local_adjustments=[LocalAdjustment(id="a", strokes=[s_ones], adjustments=LocalToneAdjustments(exposure=0.8))]),
        lambda _: np.zeros((120, 160), dtype=np.float32),
    )
    np.testing.assert_allclose(out_none, out_ones, atol=1e-6)


@pytest.mark.parametrize(("w", "h", "mode"), [
    (413, 271, "direct_flash"), (751, 497, "top_rim"), (1567, 1031, "softbox_key"),
])
def test_relight_roi_matches_full_across_depth_edges_and_small_windows(w, h, mode) -> None:
    rgb, subject, normals = _make_textured_portrait(w, h)
    rgb[:, w // 2:] *= 0.48
    depth = (0.12 + subject * 0.72).astype(np.float32)
    light = RelightSettings(
        preset=mode, strength=96, shadow_lift=25, warmth=27,
        preserve_background=95, shadow_contrast=90,
    )
    preset = PresetConfig(
        name="test", display_name="Test", description="Test",
        strengths=RetouchStrengths(), adjustments=EditSettings(relight=light),
    )
    halo = _roi_halo_pixels(preset, (w, h))

    def render(area, origin):
        return apply_low_frequency_relight(
            rgb[area], light, subject_matte=subject[area],
            depth_map=depth[area] if mode != "top_rim" else None,
            surface_normals=normals[area] if mode == "softbox_key" else None,
            reference_size=(w, h), origin=origin,
            face_boxes=[(int(w * 0.22), int(h * 0.22), int(w * 0.78), int(h * 0.82))],
        )

    full = render(np.s_[:, :], (0, 0))
    assert np.max(np.abs(full - rgb)) > 0.01
    for cx, cy in ((0.22, 0.46), (0.5, 0.51), (0.61, 0.24), (0.97, 0.88)):
        x, y = int(w * cx), int(h * cy)
        left, top = max(0, x - halo), max(0, y - halo)
        right, bottom = min(w, x + 13 + halo), min(h, y + 15 + halo)
        region = render(np.s_[top:bottom, left:right], (left, top))
        inner = region[y - top:y - top + 15, x - left:x - left + 13]
        expected = full[y:y + 15, x:x + 13]
        delta = np.abs(np.rint(inner * 255) - np.rint(expected * 255))
        assert delta.max() <= 1, (mode, x, y, delta.max())


def test_chained_local_texture_keeps_its_sampling_phase_at_arbitrary_roi_origins() -> None:
    from portrait_craft.retouch.adjustments import estimate_atmospheric_light

    h, w = 603, 919
    pixels = np.random.default_rng(41).uniform(0.08, 0.89, size=(h, w, 3)).astype(np.float32)
    air = estimate_atmospheric_light(pixels)
    layers = [
        LocalAdjustment(
            id=f"stack-{i}", mask_type="brush", invert=True, opacity=0.81,
            adjustments=LocalToneAdjustments(
                exposure=0.12, dehaze=amount, clarity=0.63, sharpness=0.52,
            ),
        )
        for i, amount in enumerate((0.67, -0.73, 0.57))
    ]
    halo = estimate_local_masks_roi_halo(layers, (w, h))
    full = apply_local_adjustments(pixels, layers, atmospheric_light=air)
    assert np.mean(np.abs(full - pixels)) > 0.005
    for x, y in [(197, 132), (509, 367)]:
        crop = pixels[y - halo:y + 37 + halo, x - halo:x + 55 + halo]
        view = apply_local_adjustments(
            crop, layers, full_size=(w, h), origin=(x - halo, y - halo), atmospheric_light=air,
        )
        actual = view[halo:halo + 37, halo:halo + 55]
        expected = full[y:y + 37, x:x + 55]
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
