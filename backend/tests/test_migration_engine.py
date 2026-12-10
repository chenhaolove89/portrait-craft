"""Phase 4 Migration Engine tests: Hald CLUT ΔE2000 < 1.0, LUT decomposition, pair inference & panel map."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    ColorGradingSettings,
    ColorWheelSettings,
    HueBand,
)
from portrait_craft.core.luts import CubeLUT, apply_lut_float, serialize_cube
from portrait_craft.core.presets import CHILD_SAFE_MAX_SKIN_SMOOTHING, CHILD_SAFE_MAX_WHITENING
from portrait_craft.migration import (
    COLORCHECKER_24_SRGB,
    ciede2000_srgb,
    decompose_lut_to_whitebox,
    extract_lut_from_hald_image,
    generate_hald_clut_array,
    generate_hald_clut_png,
    infer_presets_from_image_pair,
    load_param_map,
    parse_commercial_panel,
)
from portrait_craft.retouch.adjustments import _adjust_color
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pro_color import apply_color_grading
from portrait_craft.runtime import create_container


def _apply_known_film_grade(rgb_float: np.ndarray) -> np.ndarray:
    """Deterministic known commercial-like color transform for Hald CLUT & LUT ground truth."""
    color = ColorAdjustments(
        exposure=0.22,
        contrast=0.18,
        highlights=-0.28,
        shadows=0.2,
        temperature=0.16,
        tint=0.05,
        saturation=-0.08,
        vibrance=0.14,
        curve=(0.03, 0.24, 0.52, 0.77, 0.97),
        hsl={
            "orange": HueBand(hue=4.0, saturation=-0.12, lightness=0.12),
            "green": HueBand(hue=-22.0, saturation=-0.35, lightness=-0.1),
        },
    )
    grading = ColorGradingSettings(
        shadows=ColorWheelSettings(hue=205.0, saturation=14.0, luminance=0.0),
        highlights=ColorWheelSettings(hue=42.0, saturation=12.0, luminance=0.0),
    )
    out = _adjust_color(rgb_float.astype(np.float32), color)
    out = apply_color_grading(out, grading)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _encode_png(rgb_u8: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _encode_jpg(rgb_u8: np.ndarray, quality: int = 92) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# =============================================================================
# 1. Hald CLUT Roundtrip DoD: mean CIEDE2000 < 1.0 on 24-patch ColorChecker
# =============================================================================


@pytest.mark.parametrize("level, with_markers", [(6, True), (8, True), (6, False)])
def test_hald_clut_roundtrip_achieves_delta_e_under_1_on_24_colorchecker(
    level: int, with_markers: bool
) -> None:
    card_u8 = generate_hald_clut_array(level=level, with_markers=with_markers)  # type: ignore[arg-type]
    graded_f = _apply_known_film_grade(card_u8.astype(np.float32) / 255.0)
    graded_u8 = np.rint(graded_f * 255.0).astype(np.uint8)

    extracted = extract_lut_from_hald_image(_encode_png(graded_u8), target_size=33, title="Known Film")
    assert extracted.detected_level == level
    assert extracted.marker_detected is with_markers
    assert extracted.lut.size == 33

    # Evaluate exact CIEDE2000 across all 24 ColorChecker patches
    patches_img = COLORCHECKER_24_SRGB.reshape(1, 24, 3)
    expected = _apply_known_film_grade(patches_img)
    actual = apply_lut_float(patches_img, extracted.lut, strength=1.0)
    de = ciede2000_srgb(expected, actual)
    mean_de = float(np.mean(de))
    max_de = float(np.max(de))
    assert mean_de < 1.0, f"Expected mean CIEDE2000 < 1.0, got {mean_de:.3f} (max={max_de:.3f})"


def test_hald_clut_handles_jpeg_compression_and_rejects_cropped_aspect() -> None:
    card_u8 = generate_hald_clut_array(level=6, with_markers=True)
    graded_u8 = np.rint(_apply_known_film_grade(card_u8.astype(np.float32) / 255.0) * 255.0).astype(np.uint8)
    # Simulate external app exporting high-quality JPEG (Q=95, 4:4:4) and lossy 4:2:0 JPEG (Q=88)
    buf_hq = BytesIO()
    Image.fromarray(graded_u8, mode="RGB").save(buf_hq, format="JPEG", quality=95, subsampling=0)
    extracted_hq = extract_lut_from_hald_image(buf_hq.getvalue(), target_size=33)
    patches_img = COLORCHECKER_24_SRGB.reshape(1, 24, 3)
    mean_de_hq = float(
        np.mean(ciede2000_srgb(_apply_known_film_grade(patches_img), apply_lut_float(patches_img, extracted_hq.lut)))
    )
    assert mean_de_hq < 1.0

    extracted_420 = extract_lut_from_hald_image(_encode_jpg(graded_u8, quality=88), target_size=33)
    assert extracted_420.warnings  # Detects 4:2:0 JPEG compression jitter and advises lossless PNG
    mean_de_420 = float(
        np.mean(ciede2000_srgb(_apply_known_film_grade(patches_img), apply_lut_float(patches_img, extracted_420.lut)))
    )
    assert mean_de_420 < 4.0

    # Cropped non-square image must raise friendly Chinese error
    cropped = graded_u8[:180, :, :]
    with pytest.raises(ValueError, match="宽高比|裁剪"):
        extract_lut_from_hald_image(_encode_png(cropped))


# =============================================================================
# 2. LUT White-Box Decomposition DoD: editable white-box + residual accuracy
# =============================================================================


def test_lut_whitebox_decomposition_preserves_look_without_residual_and_excels_with_residual() -> None:
    # Build a ground-truth 33³ LUT from our known film grade
    size = 17
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1).reshape(size, size * size, 3)
    mapped = _apply_known_film_grade(grid).reshape(size, size, size, 3)
    mapped.setflags(write=False)
    target_lut = CubeLUT(size=size, table=mapped, title="Warm Film Target")

    result = decompose_lut_to_whitebox(target_lut, residual_size=17)

    # White-box sliders alone must capture the core tone, warmth, and HSL trends
    color_out = result.adjustments["color"]
    assert color_out["temperature"] > 0.05  # Warm direction recovered
    assert color_out["exposure"] > 0.05     # Bright lift recovered
    assert "green" in color_out.get("hsl", {})  # Green foliage shift recovered
    assert result.whitebox_r2 > 0.90
    assert result.whitebox_delta_e < 4.5

    # Combined (white-box + lightweight residual LUT) achieves much tighter fidelity
    assert result.combined_r2 > 0.98
    assert result.combined_delta_e < result.whitebox_delta_e
    assert result.combined_delta_e < 1.5


# =============================================================================
# 3. Before/After Pair Inference DoD: skin smoothing, whitening, geometry & child-safe
# =============================================================================


class _SyntheticFaceAnalyzer(FaceAnalyzer):
    """Deterministic synthetic 468-point landmark analyzer for reproducible regression tests."""

    name = "synthetic-pair-test"

    def __init__(self, jaw_shrink: float = 0.0) -> None:
        self._jaw_shrink = jaw_shrink
        self._call = 0

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        self._call += 1
        h, w = image.shape[:2]
        pts = np.zeros((468, 2), dtype=np.float32)
        # Fill generic face center defaults
        pts[:, 0] = w * 0.5
        pts[:, 1] = h * 0.5
        # Eyes
        pts[33] = [w * 0.34, h * 0.42]
        pts[263] = [w * 0.66, h * 0.42]
        pts[159] = [w * 0.38, h * 0.40]
        pts[145] = [w * 0.38, h * 0.44]
        pts[386] = [w * 0.62, h * 0.40]
        pts[374] = [w * 0.62, h * 0.44]
        # Jaw (shrink on 2nd call = after image)
        shrink = self._jaw_shrink if self._call >= 2 else 0.0
        pts[172] = [w * (0.30 + shrink * 0.05), h * 0.68]
        pts[397] = [w * (0.70 - shrink * 0.05), h * 0.68]
        pts[234] = [w * 0.28, h * 0.52]
        pts[454] = [w * 0.72, h * 0.52]
        pts[129] = [w * 0.45, h * 0.55]
        pts[358] = [w * 0.55, h * 0.55]
        pts[61] = [w * 0.42, h * 0.66]
        pts[291] = [w * 0.58, h * 0.66]
        pts[13] = [w * 0.50, h * 0.65]
        pts[14] = [w * 0.50, h * 0.68]

        skin_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(skin_mask, (w // 2, h // 2), (w // 4, h // 3), 0, 0, 360, 255, -1)
        return [AnalyzedFace(landmarks=pts, skin_mask=skin_mask, bounds=(w // 4, h // 6, 3 * w // 4, 5 * h // 6))]


def test_pair_inference_recovers_smoothing_whitening_jaw_slim_and_respects_child_safe() -> None:
    rng = np.random.default_rng(42)
    h, w = 256, 256
    # Build synthetic portrait: neutral gray backdrop + textured warm skin center
    before = np.full((h, w, 3), (90, 96, 108), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (w // 4, h // 3), 0, 0, 360, 255, -1)
    skin_texture = rng.normal(0.0, 14.0, size=(h, w, 1))
    skin_base = np.clip(np.array([185, 138, 114], dtype=np.float32) + skin_texture, 0, 255).astype(np.uint8)
    before[mask > 0] = skin_base[mask > 0]

    # Build "after" image: smooth skin + whiten skin + warm up scene slightly
    after = before.copy().astype(np.float32)
    smoothed = cv2.GaussianBlur(before, (9, 9), 2.8).astype(np.float32)
    # Apply smoothing + whitening inside skin mask
    m_f = (mask > 0)[..., None]
    after = np.where(m_f, np.clip(smoothed + np.array([18.0, 20.0, 18.0]), 0, 255), after)
    after_u8 = after.astype(np.uint8)

    # 1) Adult portrait inference: detects smoothing, whitening, and jaw slimming
    res = infer_presets_from_image_pair(
        _encode_png(before),
        _encode_png(after_u8),
        face_analyzer=_SyntheticFaceAnalyzer(jaw_shrink=0.8),
        mode="both",
        child_safe=False,
    )
    assert res.portrait_request is not None
    assert res.scene_request is not None
    p_s = res.portrait_request.payload.strengths
    assert float(p_s["skin_smoothing"]) > 0.25
    assert float(p_s["skin_whitening"]) > 0.20
    assert float(p_s["jaw_slim"]) > 0.15
    assert p_s["allow_face_reshape"] is True

    # 2) Child-safe mode strictly blocks reshape and clamps smoothing/whitening
    res_child = infer_presets_from_image_pair(
        _encode_png(before),
        _encode_png(after_u8),
        face_analyzer=_SyntheticFaceAnalyzer(jaw_shrink=0.8),
        mode="portrait",
        child_safe=True,
    )
    assert res_child.portrait_request is not None
    c_s = res_child.portrait_request.payload.strengths
    assert c_s["allow_liquify"] is False
    assert c_s["allow_face_reshape"] is False
    assert "jaw_slim" not in c_s
    assert float(c_s["skin_smoothing"]) <= CHILD_SAFE_MAX_SKIN_SMOOTHING
    assert float(c_s["skin_whitening"]) <= CHILD_SAFE_MAX_WHITENING


# =============================================================================
# 4. Panel Mapping & Open JSON Calibration Table + FastAPI Integration
# =============================================================================


def test_panel_mapping_reads_open_json_calibrates_values_and_enforces_child_safe() -> None:
    param_map = load_param_map()
    assert param_map["schema"] == "portrait-craft.commercial-param-map"
    assert len(param_map["rules"]) >= 30

    sample_text = """
    中性灰磨皮 55
    磨皮 80
    肤色美白 75
    祛黑眼圈 50
    祛法令纹 40
    瘦脸 45
    衣服祛褶 60
    未知自定义滑块 30
    """
    parsed = parse_commercial_panel(recipe_text=sample_text, software="pixcake", child_safe=False)
    assert len(parsed.mapped_rows) == 7
    assert len(parsed.unmatched_items) == 1
    assert parsed.draft_preset is not None
    assert parsed.draft_preset.kind == "portrait"
    assert float(parsed.draft_preset.payload.strengths["neutral_gray"]) > 0.35
    assert float(parsed.draft_preset.payload.strengths["jaw_slim"]) > 0.20
    assert float(parsed.draft_preset.payload.strengths["clothing_dewrinkle"]) > 0.40

    # Child-safe enforcement on panel mapping
    parsed_child = parse_commercial_panel(recipe_text=sample_text, software="pixcake", child_safe=True)
    assert parsed_child.draft_preset is not None
    cs = parsed_child.draft_preset.payload.strengths
    assert cs["allow_face_reshape"] is False
    assert "jaw_slim" not in cs
    assert float(cs["skin_smoothing"]) <= CHILD_SAFE_MAX_SKIN_SMOOTHING
    assert float(cs["skin_whitening"]) <= CHILD_SAFE_MAX_WHITENING
    assert any(row.child_safe_clamped for row in parsed_child.mapped_rows)


def test_fastapi_migration_endpoints_end_to_end(tmp_path: Path) -> None:
    container = create_container(asset_dir=tmp_path / "luts", preset_dir=tmp_path / "presets")
    client = TestClient(create_app(container=container), client=("127.0.0.1", 50000))

    # 1) Download standard Hald CLUT PNG card
    dl = client.get("/api/presets/v2/migration/hald-clut?level=6&markers=true")
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "image/png"
    assert dl.content == generate_hald_clut_png(level=6, with_markers=True)

    # 2) Grade card & extract + white-box decompose via API
    card_img = np.asarray(Image.open(BytesIO(dl.content)).convert("RGB"), dtype=np.float32) / 255.0
    graded_png = _encode_png(np.rint(_apply_known_film_grade(card_img) * 255.0).astype(np.uint8))

    ext = client.post(
        "/api/presets/v2/migration/hald-clut/extract",
        files={"file": ("graded_hald.png", graded_png, "image/png")},
        data={
            "name": "像素蛋糕暖胶片克隆",
            "decompose_whitebox": "true",
            "keep_residual_lut": "true",
            "save": "true",
        },
    )
    assert ext.status_code == 200, ext.text
    ext_body = ext.json()
    assert ext_body["saved"] is True
    assert ext_body["preset"]["kind"] == "scene"
    assert ext_body["decomposition"]["combined_delta_e"] < 1.5
    assert ext_body["lut_asset_id"] is not None

    # 3) Decompose an existing LUT asset
    raw_lut = CubeLUT(
        size=17,
        table=np.ascontiguousarray(
            _apply_known_film_grade(
                np.stack(
                    np.meshgrid(
                        np.linspace(0, 1, 17, dtype=np.float32),
                        np.linspace(0, 1, 17, dtype=np.float32),
                        np.linspace(0, 1, 17, dtype=np.float32),
                        indexing="ij",
                    )[::-1],
                    axis=-1,
                ).reshape(17, 289, 3)
            ).reshape(17, 17, 17, 3)
        ),
        title="Existing Cube",
    )
    existing_asset = container.lut_library.import_cube(serialize_cube(raw_lut), name="Existing Cube")
    dec = client.post(
        "/api/presets/v2/migration/decompose-lut",
        json={"asset_id": existing_asset.id, "keep_residual_lut": True, "save": True},
    )
    assert dec.status_code == 200, dec.text
    assert dec.json()["decomposition"]["whitebox_r2"] > 0.90

    # 4) Panel parse + param map discovery
    pm = client.get("/api/presets/v2/migration/param-map")
    assert pm.status_code == 200
    assert len(pm.json()["rules"]) >= 30

    pp = client.post(
        "/api/presets/v2/migration/panel-parse",
        data={
            "recipe_text": "中性灰磨皮 50\n肤色美白 45\n祛眼袋 35",
            "software": "pixcake",
            "preset_name": "像素蛋糕商业底妆",
            "save": "true",
        },
    )
    assert pp.status_code == 200, pp.text
    assert pp.json()["saved"] is True
    assert pp.json()["preset"]["kind"] == "portrait"
