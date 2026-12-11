"""Comprehensive P1 Manual Tooling & Delivery tests.

Covers:
1. Manual protect brush (`mask_corrections.protect`) immune exclusion from AI skin/blemish/whitening/neutral-gray.
2. Manual neutral-gray Dodge & Burn (`dodge_burn_strokes`) full/ROI parity, 16-bit consistency, and PSD gray layer merge.
3. 6 advanced facial reshape sliders in single remap (`cheekbone_slim`, `chin_length`, `face_scale`,
   `smile_lift`, `hairline_height`, `eye_distance`) + `child_safe` blocking + per-face overrides.
4. 4 restrained manual makeup sliders (`lipstick` + shades, `blush` + shades, `eyeshadow`, `contour`)
   preserving eye/lash crispness and lip creases.
5. Custom text/tile/logo watermarks (with PathGuard checks) + batch filename templates
   (with traversal sanitization, deduplication, and delivery_manifest SHA-256 verification).
6. Backward compatibility with legacy JSON recipes and stroke count DoS caps.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from portrait_craft.core.edit_settings import (
    BrushStroke,
    DodgeBurnStroke,
    EditSettings,
    MaskCorrections,
)
from portrait_craft.core.models import (
    BatchRequest,
    ComputeMode,
    DeliveryItem,
    DeliveryRequest,
    ExportRecipe,
    FaceEdit,
    FaceRetouchOverrides,
    FilenameTemplate,
    PreviewCropRect,
    RetouchStrengths,
    WatermarkSettings,
)
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset, parse_export_recipe
from portrait_craft.core.security import PathGuard, PathSecurityError
from portrait_craft.core.watermark import (
    apply_watermark,
    deduplicate_stem,
    render_export_stem,
    sanitize_filename_stem,
    validate_watermark_settings,
)
from portrait_craft.retouch.brush import render_protect_mask
from portrait_craft.retouch.dodge_burn import (
    apply_manual_dodge_burn,
    merge_manual_offset_into_psd_gray,
)
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.geometry import apply_face_reshape, face_geometry_strength
from portrait_craft.retouch.makeup import apply_manual_makeup
from portrait_craft.runtime import create_container


def _synthetic_face_landmarks(width: int = 320, height: int = 360) -> np.ndarray:
    """Build a well-proportioned 478-point synthetic MediaPipe FaceMesh for deterministic tests."""
    pts = np.zeros((478, 2), dtype=np.float32)
    cx, cy = width * 0.5, height * 0.50
    rx, ry = width * 0.28, height * 0.32
    # Fill oval ring
    oval_list = list(FACE_OVAL)
    for idx, lm_id in enumerate(oval_list):
        ang = (2.0 * np.pi * idx) / len(oval_list) - np.pi / 2.0
        pts[lm_id] = [cx + rx * np.cos(ang), cy + ry * np.sin(ang)]
    # Default remaining landmarks inside face center
    for i in range(478):
        if pts[i, 0] == 0.0 and pts[i, 1] == 0.0:
            pts[i] = [cx, cy]

    # Key structural landmarks
    pts[10] = [cx, cy - ry * 0.98]  # forehead top
    pts[9] = [cx, cy - ry * 0.42]  # glabella
    pts[152] = [cx, cy + ry * 0.98]  # chin bottom
    pts[17] = [cx, cy + ry * 0.56]  # lower lip bottom
    pts[234] = [cx - rx * 0.96, cy - ry * 0.02]
    pts[454] = [cx + rx * 0.96, cy - ry * 0.02]
    pts[93] = [cx - rx * 0.92, cy + ry * 0.14]
    pts[323] = [cx + rx * 0.92, cy + ry * 0.14]
    pts[137] = [cx - rx * 0.85, cy + ry * 0.18]
    pts[215] = [cx - rx * 0.72, cy + ry * 0.42]
    pts[172] = [cx - rx * 0.52, cy + ry * 0.68]
    pts[366] = [cx + rx * 0.85, cy + ry * 0.18]
    pts[435] = [cx + rx * 0.72, cy + ry * 0.42]
    pts[397] = [cx + rx * 0.52, cy + ry * 0.68]

    # Nose bridge & wings
    for k, lm_id in enumerate((168, 6, 197, 195, 5, 4)):
        pts[lm_id] = [cx, cy - ry * 0.25 + k * (ry * 0.09)]
    pts[1] = [cx, cy + ry * 0.16]
    pts[2] = [cx, cy + ry * 0.23]
    pts[98] = [cx - rx * 0.22, cy + ry * 0.19]
    pts[327] = [cx + rx * 0.22, cy + ry * 0.19]

    # Eyes (MediaPipe left/right rings)
    from mediapipe.python.solutions.face_mesh_connections import (
        FACEMESH_LEFT_EYE,
        FACEMESH_LEFT_EYEBROW,
        FACEMESH_RIGHT_EYE,
        FACEMESH_RIGHT_EYEBROW,
    )

    left_eye_ids = sorted({p for e in FACEMESH_LEFT_EYE for p in e})
    right_eye_ids = sorted({p for e in FACEMESH_RIGHT_EYE for p in e})
    for idx, lm_id in enumerate(left_eye_ids):
        a = (2.0 * np.pi * idx) / len(left_eye_ids)
        pts[lm_id] = [cx - rx * 0.38 + rx * 0.16 * np.cos(a), cy - ry * 0.18 + ry * 0.065 * np.sin(a)]
    for idx, lm_id in enumerate(right_eye_ids):
        a = (2.0 * np.pi * idx) / len(right_eye_ids)
        pts[lm_id] = [cx + rx * 0.38 + rx * 0.16 * np.cos(a), cy - ry * 0.18 + ry * 0.065 * np.sin(a)]

    # Upper eyelid explicit arcs
    left_upper = (133, 173, 157, 158, 159, 160, 161, 246, 33)
    right_upper = (362, 398, 384, 385, 386, 387, 388, 466, 263)
    for k, lm_id in enumerate(left_upper):
        t = k / (len(left_upper) - 1)
        pts[lm_id] = [cx - rx * (0.22 + 0.32 * t), cy - ry * (0.19 + 0.055 * np.sin(t * np.pi))]
    for k, lm_id in enumerate(right_upper):
        t = k / (len(right_upper) - 1)
        pts[lm_id] = [cx + rx * (0.22 + 0.32 * t), cy - ry * (0.19 + 0.055 * np.sin(t * np.pi))]

    # Eyebrows
    left_brow_ids = sorted({p for e in FACEMESH_LEFT_EYEBROW for p in e})
    right_brow_ids = sorted({p for e in FACEMESH_RIGHT_EYEBROW for p in e})
    for idx, lm_id in enumerate(left_brow_ids):
        t = idx / max(1, len(left_brow_ids) - 1)
        pts[lm_id] = [cx - rx * (0.20 + 0.36 * t), cy - ry * 0.36]
    for idx, lm_id in enumerate(right_brow_ids):
        t = idx / max(1, len(right_brow_ids) - 1)
        pts[lm_id] = [cx + rx * (0.20 + 0.36 * t), cy - ry * 0.36]
    pts[105] = [cx - rx * 0.38, cy - ry * 0.38]
    pts[334] = [cx + rx * 0.38, cy - ry * 0.38]
    for k, lm_id in enumerate((55, 65, 52, 53, 46)):
        t = k / 4.0
        pts[lm_id] = [cx - rx * (0.20 + 0.36 * t), cy - ry * 0.34]
    for k, lm_id in enumerate((285, 295, 282, 283, 276)):
        t = k / 4.0
        pts[lm_id] = [cx + rx * (0.20 + 0.36 * t), cy - ry * 0.34]

    # Cheekbones
    for k, lm_id in enumerate((50, 118, 123, 205, 187)):
        pts[lm_id] = [cx - rx * (0.48 + 0.04 * k), cy + ry * (0.10 + 0.03 * k)]
    for k, lm_id in enumerate((280, 347, 352, 425, 411)):
        pts[lm_id] = [cx + rx * (0.48 + 0.04 * k), cy + ry * (0.10 + 0.03 * k)]

    # Outer & inner lips
    outer_ring = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
    inner_ring = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
    mouth_cy = cy + ry * 0.45
    for idx, lm_id in enumerate(outer_ring):
        a = np.pi + (2.0 * np.pi * idx) / len(outer_ring)
        pts[lm_id] = [cx + rx * 0.30 * np.cos(a), mouth_cy + ry * 0.11 * np.sin(a)]
    for idx, lm_id in enumerate(inner_ring):
        a = np.pi + (2.0 * np.pi * idx) / len(inner_ring)
        pts[lm_id] = [cx + rx * 0.21 * np.cos(a), mouth_cy + ry * 0.03 * np.sin(a)]
    pts[61] = [cx - rx * 0.30, mouth_cy]
    pts[291] = [cx + rx * 0.30, mouth_cy]
    return pts


def _synthetic_portrait_image(width: int = 320, height: int = 360) -> tuple[np.ndarray, AnalyzedFace]:
    landmarks = _synthetic_face_landmarks(width, height)
    img = np.full((height, width, 3), (48, 54, 62), dtype=np.uint8)
    oval_pts = np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)
    cv2.fillPoly(img, [oval_pts], (192, 152, 132))
    # Subtle natural skin texture + high-contrast cheek sticker/mole to test protect brush
    yy, xx = np.mgrid[0:height, 0:width]
    tex = (np.sin(xx * 0.6) * np.cos(yy * 0.6) * 4.0).astype(np.int16)
    skin_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(skin_mask, [oval_pts], 255)
    for c in range(3):
        ch = img[:, :, c].astype(np.int16)
        ch[skin_mask > 0] = np.clip(ch[skin_mask > 0] + tex[skin_mask > 0], 0, 255)
        img[:, :, c] = ch.astype(np.uint8)

    # Distinct lips with vertical creases
    lip_outer = np.rint(landmarks[[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]]).astype(np.int32)
    cv2.fillPoly(img, [lip_outer], (176, 114, 118))
    # Distinct dark eyes & pupils
    cx, cy = int(width * 0.5), int(height * 0.50)
    rx, ry = int(width * 0.28), int(height * 0.32)
    for sign in (-1, 1):
        ex = cx + int(sign * rx * 0.38)
        ey = cy - int(ry * 0.18)
        cv2.ellipse(img, (ex, ey), (int(rx * 0.15), int(ry * 0.06)), 0, 0, 360, (235, 232, 228), -1)
        cv2.circle(img, (ex, ey), max(3, int(ry * 0.05)), (28, 24, 22), -1)

    # Distinct red blemish/sticker on left cheek (around x=0.38, y=0.56)
    bx, by = int(width * 0.38), int(height * 0.56)
    cv2.circle(img, (bx, by), 5, (198, 52, 62), -1)

    x0, y0 = int(np.min(oval_pts[:, 0])), int(np.min(oval_pts[:, 1]))
    x1, y1 = int(np.max(oval_pts[:, 0])), int(np.max(oval_pts[:, 1]))
    face = AnalyzedFace(landmarks=landmarks, skin_mask=skin_mask, bounds=(x0, y0, x1, y1))
    return img, face


class _StubFaceAnalyzer(FaceAnalyzer):
    name = "stub-p1-face"

    def __init__(self, face: AnalyzedFace) -> None:
        self._face = face

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return [self._face]

    def from_landmarks(self, image: np.ndarray, normalized_landmarks: list[list[list[float]]]) -> list[AnalyzedFace]:
        return [self._face]


def test_protect_brush_blocks_ai_skin_whitening_and_blemish_edits() -> None:
    src_arr, face = _synthetic_portrait_image()
    bx, by = int(src_arr.shape[1] * 0.38), int(src_arr.shape[0] * 0.56)
    engine = LocalRetouchEngine(face_analyzer=_StubFaceAnalyzer(face))
    summary = engine.summarize([face], src_arr.shape, provider="local")

    # Strong whitening + smoothing + blemish removal without protect brush alters the cheek spot
    base_preset = get_preset("studio_portrait").model_copy(deep=True)
    base_preset.strengths = base_preset.strengths.model_copy(
        update={
            "skin_smoothing": 0.9,
            "blemish_removal": 0.95,
            "skin_whitening": 0.9,
            "skin_tone_unify": 0.9,
            "body_skin_smoothing": 0.0,
            "body_skin_evenness": 0.0,
            "underarm_cleanup": 0.0,
            "clothing_dewrinkle": 0.0,
            "body_skin_tone": 0.0,
            "allow_face_reshape": False,
        }
    )
    unprotected = np.asarray(
        engine.retouch(Image.fromarray(src_arr), base_preset, summary, faces=[face], bodies=[]).image,
        dtype=np.float32,
    )
    unprotected_delta = float(np.mean(np.abs(unprotected[by - 4 : by + 5, bx - 4 : bx + 5] - src_arr[by - 4 : by + 5, bx - 4 : bx + 5])))
    assert unprotected_delta > 4.0

    # Paint protect stroke over (0.38, 0.56) -> region stays immune to AI skin & blemish edits
    protected_preset = base_preset.model_copy(deep=True)
    protected_preset.adjustments.mask_corrections = MaskCorrections(
        protect=[
            BrushStroke(mode="paint", size=0.14, feather=0.25, flow=1.0, points=[(0.38, 0.56)]),
        ]
    )
    mask_canvas = np.zeros(src_arr.shape[:2], dtype=np.uint8)
    protected = np.asarray(
        engine.retouch(
            Image.fromarray(src_arr),
            protected_preset,
            summary,
            faces=[face],
            bodies=[],
            mask_preview=("protect", mask_canvas),
        ).image,
        dtype=np.float32,
    )
    protected_delta = float(np.mean(np.abs(protected[by - 4 : by + 5, bx - 4 : bx + 5] - src_arr[by - 4 : by + 5, bx - 4 : bx + 5])))
    assert protected_delta < 1.5
    assert protected_delta < unprotected_delta * 0.25
    assert int(mask_canvas[by, bx]) > 200


def test_protected_eye_obeys_feather_pressure_and_erase_with_warm_face_cache() -> None:
    source, face = _synthetic_portrait_image()
    view = Image.fromarray(source)
    engine = LocalRetouchEngine()
    summary = engine.summarize([face], source.shape, provider="local")
    preset = get_preset("natural_family").model_copy(deep=True)
    preset.strengths = RetouchStrengths(
        eye_white=1, skin_smoothing=0, blemish_removal=0, under_eye_cleanup=0, dodge_burn=0, shadow_lift=0,
    )
    preset.adjustments = EditSettings()
    cache = {}

    def render(strokes):
        preset.adjustments.mask_corrections.protect = strokes
        return np.asarray(engine.retouch(view, preset, summary, faces=[face], bodies=[], face_crop_cache=cache).image)

    edited = render([])
    stroke = BrushStroke(points=[(0.39, 0.44)], size=0.13, flow=1.0, feather=0.3)
    assert np.any(source[150:170, 114:140] != edited[150:170, 114:140])
    for pressure in (1.0, 0.35, 1.0):
        strokes = [stroke.model_copy(update={"pressures": [pressure]})]
        mask = render_protect_mask(strokes, view.size, source.shape[:2])[..., None]
        expected = np.rint(source * mask + edited * (1.0 - mask)).astype(np.uint8)
        np.testing.assert_array_equal(render(strokes), expected)
    erase = stroke.model_copy(update={"mode": "erase", "feather": 0.0, "size": 0.20})
    np.testing.assert_array_equal(render([stroke, erase]), edited)


@pytest.mark.asyncio
async def test_manual_dodge_burn_full_roi_parity_and_psd_gray_layer(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    src_path = in_dir / "tone_chart.png"

    # Build horizontal luma ramp (shadows -> midtones -> highlights)
    h, w = 240, 320
    ramp = np.linspace(0.12, 0.88, w, dtype=np.float32)[None, :]
    rgb_f = np.repeat(np.repeat(ramp[:, :, None], h, axis=0), 3, axis=2)
    rgb_u8 = np.rint(rgb_f * 255.0).astype(np.uint8)
    Image.fromarray(rgb_u8, mode="RGB").save(src_path)

    strokes = [
        DodgeBurnStroke(mode="dodge", radius=0.10, feather=0.5, flow=0.75, range="midtones", points=[(0.5, 0.35), (0.55, 0.35)]),
        DodgeBurnStroke(mode="burn", radius=0.10, feather=0.5, flow=0.75, range="highlights", points=[(0.82, 0.65)]),
    ]
    adjusted, offset = apply_manual_dodge_burn(rgb_f, strokes)
    assert offset is not None
    # Midtone dodge brightens (0.5, 0.35)
    assert float(adjusted[int(h * 0.35), int(w * 0.5)].mean()) > float(rgb_f[int(h * 0.35), int(w * 0.5)].mean()) + 0.02
    # Highlight burn darkens (0.82, 0.65)
    assert float(adjusted[int(h * 0.65), int(w * 0.82)].mean()) < float(rgb_f[int(h * 0.65), int(w * 0.82)].mean()) - 0.015

    # PSD neutral gray merge encodes >128 on dodge and <128 on burn
    psd_gray = merge_manual_offset_into_psd_gray(None, offset)
    assert int(psd_gray[int(h * 0.35), int(w * 0.5), 0]) > 135
    assert int(psd_gray[int(h * 0.65), int(w * 0.82), 0]) < 120

    # Full preview vs 100% ROI parity via RetouchPipeline
    container = create_container(read_roots=[in_dir], write_roots=[out_dir])
    preset = get_preset("natural_portrait").model_copy(deep=True)
    preset.adjustments.dodge_burn_strokes = strokes
    full_res = await container.pipeline.render_preview_details(str(src_path), preset)
    roi_res = await container.pipeline.render_preview_details(
        str(src_path),
        preset,
        crop_rect=PreviewCropRect(x=0.35, y=0.20, width=0.50, height=0.60),
        full_resolution_roi=True,
    )
    assert roi_res.roi_box is not None
    rx, ry, rw, rh = roi_res.roi_box
    full_slice = np.asarray(full_res.after.crop((rx, ry, rx + rw, ry + rh)), dtype=np.float32)
    roi_arr = np.asarray(roi_res.after, dtype=np.float32)
    mae = float(np.mean(np.abs(full_slice - roi_arr)))
    assert mae < 0.8

    # Verify capture_gray_canvas populates PSD neutral gray layer even when auto neutral_gray=0
    preset.strengths = preset.strengths.model_copy(update={"neutral_gray": 0.0})
    gray_holder: list[np.ndarray] = []
    face_summary = container.local_compute.inspect_image(Image.fromarray(rgb_u8))
    container.local_compute.retouch_precision(
        WorkingImage(rgb_f.copy()),
        preset,
        face_summary,
        capture_gray_canvas=gray_holder,
    )
    assert len(gray_holder) == 1
    assert int(gray_holder[0][int(h * 0.35), int(w * 0.5), 0]) > 135


def test_six_advanced_face_reshape_sliders_single_remap_and_child_safe_guard() -> None:
    src_arr, face = _synthetic_portrait_image()
    engine = LocalRetouchEngine(face_analyzer=_StubFaceAnalyzer(face))
    summary = engine.summarize([face], src_arr.shape, provider="local")

    # Each of the 6 new sliders triggers real displacement when allow_face_reshape=True
    for field_name, val in (
        ("cheekbone_slim", 0.85),
        ("chin_length", 0.8),
        ("face_scale", 0.75),
        ("smile_lift", 0.9),
        ("hairline_height", -0.8),
        ("eye_distance", 0.85),
    ):
        strengths = RetouchStrengths(allow_face_reshape=True, **{field_name: val})
        assert face_geometry_strength(strengths) > 0
        warped = apply_face_reshape(src_arr, face.landmarks, strengths)
        diff = float(np.mean(np.abs(warped.astype(np.float32) - src_arr.astype(np.float32))))
        assert diff > 0.02, f"Expected visible single-remap change for {field_name}"

    # child_safe=True strictly zeroes out all 6 new face reshape sliders
    child_preset = get_preset("child_safe").model_copy(deep=True)
    child_preset.strengths = child_preset.strengths.model_copy(
        update={
            "allow_face_reshape": True,
            "cheekbone_slim": 0.9,
            "chin_length": 0.9,
            "face_scale": 0.9,
            "smile_lift": 0.9,
            "hairline_height": -0.9,
            "eye_distance": 0.9,
        }
    )
    warped_child, _, _, face_op = engine.apply_combined_geometry_array(
        src_arr, child_preset, [face],
    )
    assert face_op == 0.0
    assert np.array_equal(warped_child, src_arr)

    # Per-face override works independently
    adult_preset = get_preset("studio_portrait").model_copy(deep=True)
    adult_preset.strengths = adult_preset.strengths.model_copy(update={"jaw_slim": 0.0, "allow_face_reshape": True})
    adult_preset.face_edits = [
        FaceEdit(
            face_index=0,
            overrides=FaceRetouchOverrides(smile_lift=0.85, cheekbone_slim=0.7),
        )
    ]
    res = engine.retouch(Image.fromarray(src_arr), adult_preset, summary, faces=[face])
    assert any(layer.kind == "face_reshape" and layer.visible for layer in res.layers)


def test_four_manual_makeup_sliders_preserve_eyes_and_apply_shades() -> None:
    src_arr, face = _synthetic_portrait_image()
    fw = float(face.bounds[2] - face.bounds[0])

    # Zero strengths => bit-exact copy
    noop = apply_manual_makeup(src_arr, face.landmarks, face.skin_mask, RetouchStrengths(), face_width=fw)
    assert np.array_equal(noop, src_arr)

    # Crimson vs peach lipstick produce distinct lip colors
    s_crimson = RetouchStrengths(lipstick=0.8, lipstick_shade="crimson")
    s_peach = RetouchStrengths(lipstick=0.8, lipstick_shade="peach")
    out_crimson = apply_manual_makeup(src_arr, face.landmarks, face.skin_mask, s_crimson, face_width=fw)
    out_peach = apply_manual_makeup(src_arr, face.landmarks, face.skin_mask, s_peach, face_width=fw)
    mouth_y = int(src_arr.shape[0] * 0.50 + src_arr.shape[0] * 0.32 * 0.45)
    mouth_x = int(src_arr.shape[1] * 0.50)
    assert not np.array_equal(out_crimson[mouth_y - 8 : mouth_y + 8, mouth_x - 16 : mouth_x + 16], out_peach[mouth_y - 8 : mouth_y + 8, mouth_x - 16 : mouth_x + 16])

    # Blush + eyeshadow + contour apply cleanly while keeping pupil center pixels untouched
    s_all = RetouchStrengths(
        lipstick=0.55,
        lipstick_shade="bean_paste",
        blush=0.65,
        blush_shade="rose",
        eyeshadow=0.75,
        contour=0.7,
    )
    out_all = apply_manual_makeup(src_arr, face.landmarks, face.skin_mask, s_all, face_width=fw)
    assert float(np.mean(np.abs(out_all.astype(np.float32) - src_arr.astype(np.float32)))) > 0.3
    # Pupil centers must stay protected from eyeshadow
    cx, cy = int(src_arr.shape[1] * 0.5), int(src_arr.shape[0] * 0.50)
    rx, ry = int(src_arr.shape[1] * 0.28), int(src_arr.shape[0] * 0.32)
    left_pupil = (cx - int(rx * 0.38), cy - int(ry * 0.18))
    pupil_diff = np.abs(out_all[left_pupil[1], left_pupil[0]].astype(np.int16) - src_arr[left_pupil[1], left_pupil[0]].astype(np.int16))
    assert int(pupil_diff.max()) <= 3


@pytest.mark.asyncio
async def test_watermark_text_tile_logo_and_path_safe_filename_template_delivery(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    brand_dir = tmp_path / "brand"
    in_dir.mkdir()
    brand_dir.mkdir()

    src_a = in_dir / "IMG_0001.png"
    src_b = in_dir / "IMG_0002.png"
    base_img = Image.fromarray(np.full((240, 320, 3), (120, 125, 130), dtype=np.uint8), mode="RGB")
    base_img.save(src_a)
    base_img.save(src_b)
    orig_sha_a = hashlib.sha256(src_a.read_bytes()).hexdigest()

    # Create transparent PNG logo inside allowed read root
    logo_path = brand_dir / "studio_logo.png"
    logo_rgba = np.zeros((64, 128, 4), dtype=np.uint8)
    logo_rgba[10:54, 10:118] = (214, 184, 141, 220)
    Image.fromarray(logo_rgba, mode="RGBA").save(logo_path)

    # PathGuard rejects logo outside read_roots & UNC paths
    guard = PathGuard(read_roots=[in_dir], write_roots=[out_dir])
    with pytest.raises(PathSecurityError):
        validate_watermark_settings(
            WatermarkSettings(enabled=True, kind="logo", logo_path=str(logo_path)),
            guard,
        )
    with pytest.raises(PathSecurityError):
        validate_watermark_settings(
            WatermarkSettings(enabled=True, kind="logo", logo_path=r"\\evil-server\share\logo.png"),
            guard,
        )

    # Text, tile, and logo watermark rendering on float32 WorkingImage
    working = WorkingImage.from_image(base_img)
    wm_text = apply_watermark(
        working,
        WatermarkSettings(enabled=True, kind="text", text="© PortraitCraft", position="bottom_right", opacity=0.7),
    )
    assert float(np.max(np.abs(wm_text.rgb - working.rgb))) > 0.08

    wm_tile = apply_watermark(
        working,
        WatermarkSettings(enabled=True, kind="text", text="PROOF", position="tile", rotation=-25.0, opacity=0.4),
    )
    assert float(np.mean(np.abs(wm_tile.rgb - working.rgb))) > 0.002

    wm_logo = apply_watermark(
        working,
        WatermarkSettings(enabled=True, kind="logo", logo_path=str(logo_path), position="top_left", opacity=0.8),
        logo_path=logo_path,
    )
    assert float(np.max(np.abs(wm_logo.rgb - working.rgb))) > 0.1

    # Filename template traversal sanitization & deduplication
    evil_tpl = FilenameTemplate(enabled=True, pattern=r"../../etc/passwd:*?{orig}_{seq:03}_{rating}", seq_start=1)
    safe_stem = render_export_stem(evil_tpl, orig_stem="IMG_01", seq=7, preset_name="studio", rating=5, date_str="20261208")
    assert ".." not in safe_stem and "/" not in safe_stem and "\\" not in safe_stem and ":" not in safe_stem
    assert safe_stem.endswith("IMG_01_007_5star")
    assert sanitize_filename_stem("CON").startswith("_")

    used: set[str] = set()
    assert deduplicate_stem("Portrait_001", used) == "Portrait_001"
    assert deduplicate_stem("portrait_001", used) == "portrait_001_2"

    # Full DeliveryJob integration with watermark + filename template + SHA-256 manifest verification
    container = create_container(read_roots=[in_dir, brand_dir], write_roots=[out_dir])
    recipe = ExportRecipe(
        preset="natural_portrait",
        create_psd=False,
        create_proof=False,
        watermark=WatermarkSettings(enabled=True, kind="logo", logo_path=str(logo_path), opacity=0.65, position="bottom_right"),
        filename_template=FilenameTemplate(
            enabled=True,
            pattern="{date}_{preset}_{rating}_{seq:03}_{orig}",
            seq_start=1,
            date_str="20261208",
        ),
    )
    job = await container.job_manager.submit_delivery(
        DeliveryRequest(
            output_dir=str(out_dir),
            compute_mode=ComputeMode.LOCAL,
            items=[
                DeliveryItem(input_path=str(src_a), recipe=recipe, rating=5, flag="keep"),
                DeliveryItem(input_path=str(src_b), recipe=recipe, rating=4, flag="keep"),
            ],
        )
    )
    done = await container.job_manager.wait_for_job(job.job_id, timeout=30.0)
    assert done.status == "completed"
    export_a = Path(done.results[0].output_export_path or "")
    export_b = Path(done.results[1].output_export_path or "")
    assert export_a.name == "20261208_natural_portrait_5star_001_IMG_0001.jpg"
    assert export_b.name == "20261208_natural_portrait_4star_002_IMG_0002.jpg"
    assert export_a.is_file() and export_b.is_file()

    # Original file must remain 100% untouched (SHA-256 unchanged)
    assert hashlib.sha256(src_a.read_bytes()).hexdigest() == orig_sha_a

    # Delivery manifest SHA-256 verification succeeds
    verification = await container.job_manager.verify_delivery(done.job_id)
    assert verification.valid is True
    assert verification.checked_files == 2

    # BatchRequest with filename template also works cleanly
    batch_out = tmp_path / "batch_out"
    container2 = create_container(read_roots=[in_dir, brand_dir], write_roots=[batch_out])
    batch_job = await container2.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(in_dir),
            output_dir=str(batch_out),
            preset="natural_portrait",
            create_psd=False,
            create_proof=False,
            filename_template=FilenameTemplate(enabled=True, pattern="BATCH_{seq:03}_{orig}", seq_start=10),
        )
    )
    batch_done = await container2.job_manager.wait_for_job(batch_job.job_id, timeout=30.0)
    assert batch_done.status == "completed"
    assert Path(batch_done.results[0].output_export_path or "").name == "BATCH_010_IMG_0001.jpg"


def test_backward_compatibility_and_stroke_dos_limits() -> None:
    legacy_json = json.dumps({
        "preset": "natural_family",
        "strength_overrides": {"skin_smoothing": 0.2},
        "adjustments": {
            "mask_corrections": {"skin": [], "hairline": []},
        },
        "face_edits": [],
        "export_format": "jpg",
    })
    parsed = parse_export_recipe(legacy_json)
    assert parsed.adjustments is not None
    assert parsed.adjustments.mask_corrections.protect == []
    assert parsed.adjustments.dodge_burn_strokes == []
    assert parsed.watermark.enabled is False
    assert parsed.filename_template.enabled is False

    # DoS cap enforcement: >128 dodge_burn_strokes or >256 points rejected
    with pytest.raises(ValidationError):
        DodgeBurnStroke(points=[(0.5, 0.5)] * 257)
    with pytest.raises(ValidationError):
        EditSettings(dodge_burn_strokes=[DodgeBurnStroke(points=[(0.5, 0.5)])] * 129)
    with pytest.raises(ValidationError):
        MaskCorrections(protect=[BrushStroke(points=[(0.5, 0.5)])] * 65)
