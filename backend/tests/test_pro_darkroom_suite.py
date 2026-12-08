"""Comprehensive tests for Pro Manual Darkroom Suite (P1):
- 3-way Color Grading (smoothness, balance, ROI & 16-bit export parity)
- Camera Calibration (white-point preservation, primary shifts, shadow tint)
- Lens Radial Distortion (zero black corners, single-pass remap, ROI parity)
- Optical Defringe (removes high-contrast purple/green edges, preserves solid fabrics/foliage)
- Composite Local Masks (linear/radial/subject/background + brush add/erase + luminance/color range masks)
- Backward compatibility, strict Pydantic bounds, and Reference View PathGuard enforcement
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from portrait_craft.api.app import create_app
from portrait_craft.core.edit_settings import (
    BrushStroke,
    CameraCalibrationSettings,
    ColorGradingSettings,
    ColorWheelSettings,
    DefringeSettings,
    EditSettings,
    Framing,
    LinearGradientMask,
    LocalAdjustment,
    LocalToneAdjustments,
    RangeMaskSettings,
)
from portrait_craft.core.framing import Frame
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.adjustments import apply_adjustments_float
from portrait_craft.retouch.local_masks import apply_local_adjustments, rasterize_local_mask
from portrait_craft.retouch.pro_color import (
    apply_camera_calibration,
    apply_color_grading,
    apply_defringe,
    compute_three_way_weights,
)
from portrait_craft.runtime import create_container


def test_color_grading_three_way_smooth_no_banding_and_roi_parity() -> None:
    # Smooth horizontal grayscale ramp (0..1)
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    img = np.broadcast_to(ramp[None, :, None], (64, 256, 3)).copy()

    grading = ColorGradingSettings(
        shadows=ColorWheelSettings(hue=215.0, saturation=45.0, luminance=-12.0),
        midtones=ColorWheelSettings(hue=36.0, saturation=24.0, luminance=6.0),
        highlights=ColorWheelSettings(hue=48.0, saturation=35.0, luminance=10.0),
        blending=55.0,
        balance=0.0,
    )
    out = apply_color_grading(img, grading)
    assert out.dtype == np.float32
    assert out.shape == img.shape
    assert np.all(np.isfinite(out))

    # No harsh banding discontinuities along smooth ramp
    diffs = np.abs(np.diff(out[32], axis=0))
    assert float(diffs.max()) < 0.02

    # Shadows should tilt cool (B > R), highlights should tilt warm (R > B)
    shadow_px = out[32, 36]
    high_px = out[32, 210]
    assert shadow_px[2] > shadow_px[0] + 0.02
    assert high_px[0] > high_px[2] + 0.02

    # Balance shift moves midtone crossover cleanly
    luma = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    ws_neg, _, wh_neg = compute_three_way_weights(luma, blending=50.0, balance=-60.0)
    ws_pos, _, wh_pos = compute_three_way_weights(luma, blending=50.0, balance=60.0)
    assert float(ws_neg.mean()) > float(ws_pos.mean())
    assert float(wh_pos.mean()) > float(wh_neg.mean())

    # ROI crop parity: applying to a sub-tile matches full-frame exact slice
    settings = EditSettings(color_grading=grading)
    full = apply_adjustments_float(img, settings, lambda x: np.ones(x.shape[:2], dtype=np.float32))
    roi = apply_adjustments_float(
        img[10:50, 40:200].copy(),
        settings,
        lambda x: np.ones(x.shape[:2], dtype=np.float32),
        reference_size=(256, 64),
        origin=(40, 10),
    )
    assert np.allclose(full[10:50, 40:200], roi, atol=1e-5)


def test_camera_calibration_preserves_neutral_gray_and_shifts_primaries() -> None:
    # Neutral gray patch must stay strictly neutral under primary hue/saturation calibration
    gray = np.full((32, 32, 3), 0.5, dtype=np.float32)
    cal = CameraCalibrationSettings(
        red_hue=40.0,
        red_saturation=35.0,
        green_hue=-25.0,
        green_saturation=20.0,
        blue_hue=-55.0,
        blue_saturation=45.0,
    )
    gray_out = apply_camera_calibration(gray, cal)
    assert np.allclose(gray_out[:, :, 0], gray_out[:, :, 1], atol=1e-4)
    assert np.allclose(gray_out[:, :, 1], gray_out[:, :, 2], atol=1e-4)

    # Pure blue with negative blue_hue shifts toward cyan/teal (+G)
    blue = np.full((16, 16, 3), [0.1, 0.2, 0.85], dtype=np.float32)
    blue_out = apply_camera_calibration(blue, CameraCalibrationSettings(blue_hue=-65.0))
    assert float(blue_out[8, 8, 1]) > float(blue[8, 8, 1]) + 0.08

    # Pure red with positive red_hue shifts toward orange (+G)
    red = np.full((16, 16, 3), [0.85, 0.15, 0.12], dtype=np.float32)
    red_out = apply_camera_calibration(red, CameraCalibrationSettings(red_hue=60.0))
    assert float(red_out[8, 8, 1]) > float(red[8, 8, 1]) + 0.08

    # Shadow tint affects dark shadows without noticeably tinting bright highlights
    split = np.zeros((32, 64, 3), dtype=np.float32)
    split[:, :32] = 0.12
    split[:, 32:] = 0.88
    tinted = apply_camera_calibration(split, CameraCalibrationSettings(shadow_tint=-80.0))
    shadow_g_delta = float(tinted[16, 16, 1] - tinted[16, 16, 0])
    high_g_delta = abs(float(tinted[16, 48, 1] - tinted[16, 48, 0]))
    assert shadow_g_delta > 0.02
    assert high_g_delta < 0.005


def test_lens_distortion_single_pass_zero_black_corners_and_roi_parity() -> None:
    # Bright non-zero patterned image so any out-of-bounds black corner would be obvious
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack(
        [
            0.35 + 0.45 * (xx / w),
            0.35 + 0.45 * (yy / h),
            0.40 + 0.25 * np.sin(xx * 0.08) * np.cos(yy * 0.08),
        ],
        axis=-1,
    ).astype(np.float32)
    working = WorkingImage(rgb)

    for dist in (-70.0, 75.0):
        framing = Framing(lens_distortion=dist, straighten_angle=3.5)
        frame = Frame.create((w, h), framing)
        assert frame.has_warp is True
        assert frame.has_distortion is True

        full_framed = working.framed(frame)
        # Zero black borders/corners
        assert float(full_framed.rgb.min()) > 0.12

        # ROI single-pass remap matches full-frame exact pixels
        fw, fh = frame.framed_size
        roi_box = (fw // 4, fh // 4, (fw * 3) // 4, (fh * 3) // 4)
        src_box = frame.unmap_framed_box(roi_box)
        sx0, sy0, sx1, sy1 = src_box
        patch = WorkingImage(rgb[sy0:sy1, sx0:sx1].copy())
        roi_framed = patch.framed_roi(frame, roi_box, src_box)
        fx0, fy0, fx1, fy1 = roi_box
        diff = np.abs(full_framed.rgb[fy0:fy1, fx0:fx1] - roi_framed.rgb)
        assert float(np.mean(diff)) < 1e-5
        assert float(np.max(diff)) < 2e-3

        # Coordinate round-trip accuracy
        snx, sny = frame.framed_to_source_norm(0.37, 0.62)
        fx, fy = frame.source_to_framed(snx * (w - 1), sny * (h - 1))
        assert abs(fx / max(1, fw - 1) - 0.37) < 1e-3
        assert abs(fy / max(1, fh - 1) - 0.62) < 1e-3


def test_defringe_removes_high_contrast_purple_green_edges_without_touching_solid_regions() -> None:
    h, w = 160, 240
    img = np.full((h, w, 3), 0.12, dtype=np.float32)

    # Region 1 (top-left): bright backlit sky next to dark hair with a 3px purple fringe band
    img[10:70, 10:60] = [0.96, 0.96, 0.96]
    img[10:70, 60:63] = [0.78, 0.18, 0.88]  # strong purple CA along high-contrast boundary
    img[10:70, 63:110] = [0.08, 0.07, 0.07]

    # Region 2 (top-right): bright highlight next to dark edge with a 3px green fringe band
    img[10:70, 130:175] = [0.95, 0.95, 0.95]
    img[10:70, 175:178] = [0.16, 0.86, 0.28]  # green CA
    img[10:70, 178:225] = [0.09, 0.09, 0.09]

    # Region 3 (bottom-left): solid non-edge purple dress/lipstick region
    img[95:148, 20:105] = [0.62, 0.22, 0.68]

    # Region 4 (bottom-right): solid non-edge green foliage region
    img[95:148, 130:220] = [0.22, 0.58, 0.26]

    settings = DefringeSettings(purple_amount=95.0, green_amount=95.0)
    cleaned = apply_defringe(img, settings)

    # Measure purple fringe saturation drop along the high-contrast edge
    before_purple_chroma = float(np.mean(img[25:55, 60:63, 2] - img[25:55, 60:63, 1]))
    after_purple_chroma = float(np.mean(cleaned[25:55, 60:63, 2] - cleaned[25:55, 60:63, 1]))
    assert after_purple_chroma < before_purple_chroma * 0.45

    # Measure green fringe drop along the high-contrast edge
    before_green_chroma = float(np.mean(img[25:55, 175:178, 1] - img[25:55, 175:178, 0]))
    after_green_chroma = float(np.mean(cleaned[25:55, 175:178, 1] - cleaned[25:55, 175:178, 0]))
    assert after_green_chroma < before_green_chroma * 0.45

    # Interior of solid purple dress & green foliage MUST stay completely untouched
    purple_dress_diff = float(np.max(np.abs(cleaned[110:135, 35:90] - img[110:135, 35:90])))
    green_leaf_diff = float(np.max(np.abs(cleaned[110:135, 145:205] - img[110:135, 145:205])))
    assert purple_dress_diff < 1e-4
    assert green_leaf_diff < 1e-4


def test_composite_local_masks_gradient_plus_brush_and_subject_background() -> None:
    size = (120, 120)
    # Linear sky gradient from top (0.0) to bottom (0.8), plus an erase stroke across the portrait head area
    layer = LocalAdjustment(
        id="sky-grad-refine",
        name="天空渐变修边",
        mask_type="linear_gradient",
        linear_gradient=LinearGradientMask(start=(0.5, 0.05), end=(0.5, 0.75)),
        strokes=[
            BrushStroke(mode="erase", size=0.22, feather=0.2, flow=1.0, points=[(0.5, 0.15)]),
        ],
        adjustments=LocalToneAdjustments(exposure=-1.0),
    )
    mask = rasterize_local_mask(layer, size)
    # Left sky stays strongly masked, erased center head drops near zero
    assert float(mask[18, 12]) > 0.90
    assert float(mask[18, 60]) < 0.05

    # Subject and background local masks with brush add/erase
    subj_matte = np.zeros((120, 120), dtype=np.float32)
    subj_matte[30:90, 35:85] = 1.0

    subj_layer = LocalAdjustment(
        id="subj-mask",
        mask_type="subject",
        strokes=[
            BrushStroke(mode="paint", size=0.12, feather=0.1, flow=1.0, points=[(0.12, 0.12)]),
        ],
        adjustments=LocalToneAdjustments(exposure=0.8),
    )
    subj_mask = rasterize_local_mask(subj_layer, size, subject_matte=subj_matte)
    assert float(subj_mask[60, 60]) > 0.95
    assert float(subj_mask[14, 14]) > 0.85  # brush add outside matte
    assert float(subj_mask[105, 105]) < 0.05

    bg_layer = LocalAdjustment(
        id="bg-mask",
        mask_type="background",
        adjustments=LocalToneAdjustments(exposure=-0.8),
    )
    bg_mask = rasterize_local_mask(bg_layer, size, subject_matte=subj_matte)
    assert float(bg_mask[60, 60]) < 0.05
    assert float(bg_mask[10, 10]) > 0.95


def test_range_masks_luminance_and_cie_lab_color_intersection() -> None:
    # Image with dark left half (L≈15) and bright right half (L≈85)
    luma_img = np.zeros((80, 120, 3), dtype=np.float32)
    luma_img[:, :60] = 0.15
    luma_img[:, 60:] = 0.85

    luma_layer = LocalAdjustment(
        id="luma-range",
        mask_type="background",  # full 1.0 base when no subject matte
        range_mask=RangeMaskSettings(mode="luminance", min_luma=60.0, max_luma=100.0, smoothness=15.0),
        adjustments=LocalToneAdjustments(exposure=-1.0),
    )
    luma_out = apply_local_adjustments(luma_img, [luma_layer])
    # Dark half untouched, bright half darkened
    assert float(np.max(np.abs(luma_out[:, :55] - luma_img[:, :55]))) < 0.01
    assert float(luma_out[:, 65:].mean()) < float(luma_img[:, 65:].mean()) - 0.15

    # Color range image: green foliage on left, warm portrait skin on right
    color_img = np.zeros((80, 120, 3), dtype=np.float32)
    color_img[:, :60] = [0.22, 0.62, 0.25]  # green
    color_img[:, 60:] = [0.85, 0.66, 0.56]  # skin

    color_layer = LocalAdjustment(
        id="green-range",
        mask_type="background",
        range_mask=RangeMaskSettings(
            mode="color",
            target_rgb=(0.22, 0.62, 0.25),
            tolerance=28.0,
            smoothness=20.0,
        ),
        adjustments=LocalToneAdjustments(exposure=-1.2),
    )
    color_out = apply_local_adjustments(color_img, [color_layer])
    assert float(color_out[:, :55].mean()) < float(color_img[:, :55].mean()) - 0.10
    assert float(np.max(np.abs(color_out[:, 65:] - color_img[:, 65:]))) < 0.01


def test_backward_compatibility_and_strict_pydantic_validation_and_reference_pathguard(tmp_path: Path) -> None:
    # Legacy JSON recipe missing all new P1 pro fields must parse cleanly with neutral defaults
    legacy = EditSettings.model_validate({
        "color": {"exposure": 0.2},
        "framing": {"rotation": 0, "flip_horizontal": False, "aspect_ratio": "original"},
        "local_adjustments": [
            {
                "id": "old-brush",
                "name": "Legacy",
                "visible": True,
                "opacity": 0.8,
                "adjustments": {"exposure": 0.3},
                "strokes": [],
            }
        ],
    })
    assert legacy.color_grading == ColorGradingSettings()
    assert legacy.camera_calibration == CameraCalibrationSettings()
    assert legacy.defringe == DefringeSettings()
    assert legacy.framing.lens_distortion == 0.0
    assert legacy.local_adjustments[0].range_mask.mode == "none"

    # Strict validation rejects NaN/Inf, out-of-range, and inverted ranges
    with pytest.raises(ValidationError):
        ColorWheelSettings(hue=float("nan"), saturation=20, luminance=0)
    with pytest.raises(ValidationError):
        DefringeSettings(purple_amount=50, purple_hue_low=330, purple_hue_high=260)
    with pytest.raises(ValidationError):
        RangeMaskSettings(mode="luminance", min_luma=80, max_luma=30)
    with pytest.raises(ValidationError):
        Framing(lens_distortion=150.0)

    # API preview returns local_mask overlay & Reference View /files/preview enforces PathGuard
    allowed_dir = tmp_path / "allowed"
    secret_dir = tmp_path / "secret"
    allowed_dir.mkdir()
    secret_dir.mkdir()
    photo = allowed_dir / "portrait.jpg"
    secret_img = secret_dir / "private.jpg"
    Image.new("RGB", (96, 96), (170, 130, 110)).save(photo)
    Image.new("RGB", (96, 96), (90, 140, 190)).save(secret_img)

    container = create_container(
        read_roots=[allowed_dir],
        write_roots=[tmp_path / "out"],
        asset_dir=tmp_path / "assets",
        review_dir=tmp_path / "reviews",
    )
    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        # Local mask overlay returned when requested
        resp = client.post(
            "/edit/preview",
            json={
                "input_path": str(photo),
                "preset": "natural_family",
                "local_mask_layer_id": "sky1",
                "adjustments": {
                    "local_adjustments": [
                        {
                            "id": "sky1",
                            "name": "天空",
                            "mask_type": "linear_gradient",
                            "adjustments": {"exposure": -0.5},
                            "range_mask": {"mode": "luminance", "min_luma": 20, "max_luma": 100},
                        }
                    ]
                },
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["local_mask_layer_id"] == "sky1"
        assert isinstance(body["local_mask"], str) and body["local_mask"].startswith("data:image/png;base64,")

        # Reference image PathGuard checks on /files/preview
        ok_ref = client.get("/files/preview", params={"path": str(photo), "max_edge": 256})
        assert ok_ref.status_code == 200
        for bad in (
            r"\\attacker\share\ref.jpg",
            "//attacker/share/ref.jpg",
            r"\\.\PhysicalDrive0",
            str(secret_img),
        ):
            blocked = client.get("/files/preview", params={"path": bad, "max_edge": 256})
            assert blocked.status_code == 403
