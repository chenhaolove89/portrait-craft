"""Comprehensive P0 Manual Tooling tests: Framing, Manual Liquify + Freeze, Gradients + Invert, Curves/Dehaze/Vignette/WB."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from portrait_craft.api.app import create_app
from portrait_craft.core.edit_settings import (
    BrushStroke,
    ColorAdjustments,
    EditSettings,
    Framing,
    LinearGradientMask,
    LocalAdjustment,
    LocalToneAdjustments,
    ManualLiquifyStroke,
    RadialGradientMask,
)
from portrait_craft.core.framing import Frame
from portrait_craft.core.models import EditRecipe, PreviewCropRect
from portrait_craft.core.presets import get_preset, parse_export_recipe
from portrait_craft.retouch.adjustments import apply_adjustments, apply_vignette
from portrait_craft.retouch.local_masks import rasterize_local_mask
from portrait_craft.runtime import create_container


def _zero_matte(arr: np.ndarray) -> np.ndarray:
    return np.zeros(arr.shape[:2], dtype=np.float32)


def _textured_portrait_scene(width: int = 360, height: int = 240) -> Image.Image:
    """Create a deterministic high-frequency synthetic test photo without uniform black edges."""
    yy, xx = np.mgrid[0:height, 0:width]
    r = np.clip(95 + 110 * (xx / width) + 22 * np.sin(xx * 0.21) * np.cos(yy * 0.19), 20, 240)
    g = np.clip(85 + 95 * (yy / height) + 20 * np.cos(xx * 0.17), 20, 240)
    b = np.clip(110 + 70 * ((width - xx) / width) + 18 * np.sin(yy * 0.23), 20, 240)
    grid = (((xx // 16) + (yy // 16)) % 2) * 28 - 14
    arr = np.stack([r + grid, g + grid, b + grid], axis=-1).clip(12, 245).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_framing_homography_straighten_perspective_flips_free_crop_zero_black_borders() -> None:
    src = _textured_portrait_scene(360, 240)
    framing = Framing(
        rotation=90,
        flip_horizontal=True,
        flip_vertical=True,
        straighten_angle=11.5,
        perspective_horizontal=32.0,
        perspective_vertical=-28.0,
        aspect_ratio="4:5",
        crop_box=[0.08, 0.1, 0.9, 0.92],
    )
    frame = Frame.create(src.size, framing)
    framed = frame.apply(src)
    arr = np.asarray(framed)
    assert arr.min() >= 10
    w, h = framed.size
    assert abs(w / h - 0.8) < 0.02

    # ROI transform must match full framed slice within bicubic subpixel tolerance
    roi_box = (w // 4, h // 5, (w * 3) // 4, (h * 4) // 5)
    src_patch_box = frame.unmap_framed_box(roi_box)
    roi_img = frame.apply_to_roi(src.crop(src_patch_box), roi_box, src_patch_box)
    full_crop = framed.crop(roi_box)
    mae = float(np.mean(np.abs(np.asarray(roi_img, dtype=np.float32) - np.asarray(full_crop, dtype=np.float32))))
    assert mae < 1.0

    # Roundtrip source <-> framed point mapping
    sx, sy = frame.framed_to_source_norm(0.37, 0.64)
    fx, fy = frame.source_to_framed(sx * (src.size[0] - 1), sy * (src.size[1] - 1))
    assert abs(fx / max(1, w - 1) - 0.37) < 0.02
    assert abs(fy / max(1, h - 1) - 0.64) < 0.02


@pytest.mark.asyncio
async def test_framing_roi_and_untrimmed_preview_parity(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    src_path = in_dir / "scene.png"
    _textured_portrait_scene(400, 300).save(src_path)

    container = create_container(read_roots=[in_dir], write_roots=[out_dir])
    preset = get_preset("natural_portrait").model_copy(deep=True)
    preset.adjustments.framing = Framing(
        rotation=0,
        flip_vertical=True,
        straighten_angle=-8.5,
        perspective_horizontal=-25.0,
        perspective_vertical=20.0,
        aspect_ratio="free",
        crop_box=[0.18, 0.15, 0.82, 0.85],
    )

    with TestClient(create_app(container=container), client=("127.0.0.1", 50000)) as client:
        base_payload = {
            "input_path": str(src_path),
            "preset": preset.name,
            "strength_overrides": preset.strengths.model_dump(mode="json"),
            "adjustments": preset.adjustments.model_dump(mode="json"),
            "face_edits": [],
        }
        untrimmed_resp = client.post("/edit/preview", json={**base_payload, "untrimmed_framing": True})
        trimmed_resp = client.post("/edit/preview", json={**base_payload, "untrimmed_framing": False})
        assert untrimmed_resp.status_code == 200
        assert trimmed_resp.status_code == 200
        untrimmed = untrimmed_resp.json()
        trimmed = trimmed_resp.json()
        assert untrimmed["framed_size"][0] > trimmed["framed_size"][0]
        assert untrimmed["framed_size"][1] > trimmed["framed_size"][1]

    roi = await container.pipeline.render_preview_details(
        str(src_path),
        preset,
        crop_rect=PreviewCropRect(x=0.2, y=0.2, width=0.5, height=0.5),
        full_resolution_roi=True,
    )
    trimmed_full = await container.pipeline.render_preview_details(str(src_path), preset)
    assert roi.full_resolution_roi is True
    assert roi.roi_box is not None
    rx, ry, rw, rh = roi.roi_box
    full_img = trimmed_full.after.crop((rx, ry, rx + rw, ry + rh))
    roi_img = roi.after.resize(full_img.size, Image.Resampling.BILINEAR)
    mae = float(np.mean(np.abs(np.asarray(full_img, dtype=np.float32) - np.asarray(roi_img, dtype=np.float32))))
    assert mae < 3.0


@pytest.mark.asyncio
async def test_manual_liquify_push_freeze_reconstruct_and_roi_parity(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    src_path = in_dir / "stripe.png"
    arr = np.full((220, 220, 3), 180, dtype=np.uint8)
    arr[:, 106:114] = 25
    Image.fromarray(arr).save(src_path)

    container = create_container(read_roots=[in_dir], write_roots=[out_dir])
    push_stroke = ManualLiquifyStroke(
        mode="push",
        radius=0.14,
        strength=0.95,
        points=[(0.5, 0.45), (0.64, 0.45)],
    )

    # 1) Pure push moves center dark bar toward the right at y~0.45
    pushed_preset = get_preset("natural_portrait").model_copy(deep=True)
    pushed_preset.adjustments.liquify_strokes = [push_stroke]
    res_push = await container.pipeline.render_preview_details(str(src_path), pushed_preset)
    push_arr = np.asarray(res_push.after)
    orig_col_brightness = float(push_arr[95:105, 110].mean())
    shifted_right_brightness = float(push_arr[95:105, 132].mean())
    assert orig_col_brightness > shifted_right_brightness + 30.0

    # 2) Freeze stroke protects center bar from push displacement
    frozen_preset = pushed_preset.model_copy(deep=True)
    frozen_preset.adjustments.liquify_freeze_strokes = [
        BrushStroke(mode="paint", size=0.32, feather=0.2, flow=1.0, points=[(0.52, 0.45), (0.66, 0.45)]),
    ]
    res_frozen = await container.pipeline.render_preview_details(str(src_path), frozen_preset)
    frozen_arr = np.asarray(res_frozen.after)
    assert float(frozen_arr[95:105, 110].mean()) < 70.0
    assert float(frozen_arr[95:105, 132].mean()) > 150.0

    # 3) Reconstruct brush partially restores displaced area
    reconstruct_preset = pushed_preset.model_copy(deep=True)
    reconstruct_preset.adjustments.liquify_strokes.append(
        ManualLiquifyStroke(
            mode="reconstruct", radius=0.16, strength=1.0, points=[(0.52, 0.45), (0.64, 0.45)],
        ),
    )
    res_recon = await container.pipeline.render_preview_details(str(src_path), reconstruct_preset)
    recon_arr = np.asarray(res_recon.after)
    diff_push = float(np.mean(np.abs(push_arr[85:115, 90:155].astype(float) - arr[85:115, 90:155])))
    diff_recon = float(np.mean(np.abs(recon_arr[85:115, 90:155].astype(float) - arr[85:115, 90:155])))
    assert diff_recon < diff_push * 0.6

    # 4) 100% ROI preview matches full-frame pushed preview in overlapping slice
    roi = await container.pipeline.render_preview_details(
        str(src_path),
        pushed_preset,
        crop_rect=PreviewCropRect(x=0.35, y=0.25, width=0.4, height=0.45),
        full_resolution_roi=True,
    )
    assert roi.roi_box is not None
    rx, ry, rw, rh = roi.roi_box
    full_crop = push_arr[ry:ry + rh, rx:rx + rw].astype(np.float32)
    roi_arr = np.asarray(roi.after).astype(np.float32)
    assert float(np.mean(np.abs(full_crop - roi_arr))) < 3.5


def test_local_linear_radial_gradients_and_invert_masks() -> None:
    src = Image.new("RGB", (120, 120), (120, 120, 120))

    # Linear top-to-bottom brightening
    lin_layer = LocalAdjustment(
        id="lin",
        name="Sky darken inverse test",
        mask_type="linear_gradient",
        invert=False,
        adjustments=LocalToneAdjustments(exposure=1.5),
        linear_gradient=LinearGradientMask(start=(0.5, 0.15), end=(0.5, 0.85)),
    )
    out_lin = np.asarray(apply_adjustments(src, EditSettings(local_adjustments=[lin_layer]), _zero_matte))
    assert out_lin[10, 60].mean() > out_lin[110, 60].mean() + 60
    assert out_lin[110, 60].mean() < 126

    lin_inv = lin_layer.model_copy(update={"invert": True})
    out_lin_inv = np.asarray(apply_adjustments(src, EditSettings(local_adjustments=[lin_inv]), _zero_matte))
    assert out_lin_inv[110, 60].mean() > out_lin_inv[10, 60].mean() + 60
    assert out_lin_inv[10, 60].mean() < 126

    # Radial spotlight + invert
    rad_layer = LocalAdjustment(
        id="rad",
        name="Radial spot",
        mask_type="radial_gradient",
        invert=False,
        adjustments=LocalToneAdjustments(exposure=1.5),
        radial_gradient=RadialGradientMask(center=(0.5, 0.5), radii=(0.22, 0.3), angle=30.0, feather=0.4),
    )
    out_rad = np.asarray(apply_adjustments(src, EditSettings(local_adjustments=[rad_layer]), _zero_matte))
    assert out_rad[60, 60].mean() > out_rad[5, 5].mean() + 60
    assert out_rad[5, 5].mean() < 126

    rad_inv = rad_layer.model_copy(update={"invert": True})
    out_rad_inv = np.asarray(apply_adjustments(src, EditSettings(local_adjustments=[rad_inv]), _zero_matte))
    assert out_rad_inv[5, 5].mean() > out_rad_inv[60, 60].mean() + 60
    assert out_rad_inv[60, 60].mean() < 126

    # Rasterize brush mask with invert=True flips untouched corners to active
    brush_inv = LocalAdjustment(
        id="brush_inv",
        mask_type="brush",
        invert=True,
        strokes=[BrushStroke(mode="paint", size=0.12, feather=0.3, flow=1.0, points=[(0.5, 0.5)])],
    )
    matte = rasterize_local_mask(brush_inv, (100, 100))
    assert matte[5, 5] > 0.95
    assert matte[50, 50] < 0.05


def test_rgb_curves_pchip_dehaze_and_post_crop_vignette() -> None:
    arr = np.full((120, 120, 3), 140, dtype=np.uint8)
    src = Image.fromarray(arr)

    # 1) Channel RGB PCHIP curve: boost red midtone selectively
    s_curve = EditSettings(color=ColorAdjustments(curve_red=(0, 0.25, 0.85, 0.95, 1)))
    out_curve = np.asarray(apply_adjustments(src, s_curve, _zero_matte))
    assert int(out_curve[60, 60, 0]) > int(out_curve[60, 60, 1]) + 40
    assert abs(int(out_curve[60, 60, 1]) - 140) <= 1

    # 2) Post-crop vignette centered inside cropped coordinates with ROI parity
    work_rgb = np.full((160, 160, 3), 0.72, dtype=np.float32)
    vig_settings = EditSettings(vignette_amount=-75.0, vignette_midpoint=45.0, vignette_feather=55.0)
    vig_full = apply_vignette(work_rgb, vig_settings)
    vig_roi = apply_vignette(
        work_rgb[40:120, 40:120],
        vig_settings,
        full_size=(160, 160),
        origin=(40, 40),
    )
    np.testing.assert_allclose(vig_full[40:120, 40:120], vig_roi, atol=1e-5)
    assert vig_full[80, 80].mean() > vig_full[2, 2].mean() + 0.15

    # 3) Dehaze enhances haze-compressed dynamic range safely
    yy, xx = np.mgrid[0:100, 0:100]
    hazy = np.stack([
        135 + 25 * np.sin(xx * 0.12),
        142 + 25 * np.cos(yy * 0.12),
        150 + 20 * np.sin((xx + yy) * 0.08),
    ], axis=-1).clip(0, 255).astype(np.uint8)
    dehazed = np.asarray(apply_adjustments(Image.fromarray(hazy), EditSettings(dehaze=65.0), _zero_matte))
    assert float(dehazed.std()) > float(hazy.std()) * 1.12


def test_white_balance_eyedropper_endpoint_neutralizes_color_cast(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    photo = in_dir / "wb_cast.png"
    Image.new("RGB", (120, 120), (118, 152, 184)).save(photo)

    container = create_container(read_roots=[in_dir], write_roots=[out_dir])
    preset = get_preset("natural_portrait")

    with TestClient(create_app(container=container), client=("127.0.0.1", 50000)) as client:
        resp = client.post(
            "/edit/sample-white-balance",
            json={
                "input_path": str(photo),
                "preset": preset.name,
                "strength_overrides": preset.strengths.model_dump(mode="json"),
                "adjustments": EditSettings().model_dump(mode="json"),
                "face_edits": [],
                "point": [0.5, 0.5],
                "space": "framed",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
    assert data["temperature"] > 0.15
    assert data["tint"] > 0.1

    calibrated = EditSettings(
        color=ColorAdjustments(temperature=data["temperature"], tint=data["tint"]),
    )
    corrected = np.asarray(apply_adjustments(Image.open(photo), calibrated, _zero_matte))[60, 60].astype(float)
    spread = float(corrected.max() - corrected.min())
    assert spread < 18.0


def test_backward_compatibility_and_dos_validation_bounds(tmp_path: Path) -> None:
    legacy_payload = {
        "preset": "natural_portrait",
        "strength_overrides": get_preset("natural_portrait").strengths.model_dump(mode="json"),
        "adjustments": {
            "color": {
                "exposure": 0.25, "contrast": 0.1, "highlights": 0, "shadows": 0,
                "whites": 0, "blacks": 0, "temperature": 0, "tint": 0,
                "vibrance": 0, "saturation": 0, "black_point": 0, "white_point": 1,
                "gamma": 1, "curve": [0, 0.25, 0.5, 0.75, 1], "hsl": {},
            },
            "subject": {"exposure": 0, "curve": [0, 0.25, 0.5, 0.75, 1], "hsl": {}},
            "background": {"exposure": 0, "curve": [0, 0.25, 0.5, 0.75, 1], "hsl": {}},
            "detail": {"clarity": 0, "sharpening": 0, "noise_reduction": 0, "grain": 0},
            "framing": {"rotation": 90, "flip_horizontal": True, "aspect_ratio": "1:1"},
            "local_adjustments": [
                {
                    "id": "legacy_brush",
                    "name": "Legacy",
                    "visible": True,
                    "opacity": 0.8,
                    "adjustments": {"exposure": 0.3},
                    "strokes": [],
                },
            ],
        },
        "export_format": "jpg",
        "export_quality": 95,
        "create_psd": False,
        "create_proof": False,
    }
    parsed = EditRecipe.model_validate(legacy_payload)
    assert parsed.adjustments.framing.flip_vertical is False
    assert parsed.adjustments.framing.straighten_angle == 0.0
    assert parsed.adjustments.dehaze == 0.0
    assert parsed.adjustments.vignette_amount == 0.0
    assert parsed.adjustments.color.curve_red == (0, 0.25, 0.5, 0.75, 1)
    assert parsed.adjustments.local_adjustments[0].mask_type == "brush"
    assert parsed.adjustments.local_adjustments[0].invert is False

    recipe_file = tmp_path / "legacy_recipe.json"
    recipe_file.write_text(json.dumps(legacy_payload), encoding="utf-8")
    cli_recipe = parse_export_recipe(recipe_file.read_text(encoding="utf-8"))
    assert cli_recipe.adjustments.liquify_strokes == []
    assert cli_recipe.adjustments.color.curve_blue == (0, 0.25, 0.5, 0.75, 1)

    with pytest.raises(ValidationError):
        Framing(straighten_angle=46.0)
    with pytest.raises(ValidationError):
        Framing(crop_box=[0.4, 0.4, 0.405, 0.8])
    with pytest.raises(ValidationError):
        ManualLiquifyStroke(mode="push", radius=0.9, strength=0.5, points=[(0.5, 0.5)])
    with pytest.raises(ValidationError):
        ManualLiquifyStroke(mode="push", radius=0.05, strength=0.5, points=[(0.5, 0.5)] * 257)
    with pytest.raises(ValidationError):
        EditSettings(vignette_amount=120.0)
    with pytest.raises(ValidationError):
        EditSettings(dehaze=float("nan"))
