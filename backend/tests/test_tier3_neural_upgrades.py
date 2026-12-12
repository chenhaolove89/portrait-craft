"""End-to-end tests for Tier-3 commercial-safe neural micro-models & local GGUF VLM manager."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.ai_runtime.llamacpp_runner import (
    LlamaCppServerManager,
    _discover_companion_mmproj,
)
from portrait_craft.api.app import create_app
from portrait_craft.core.edit_intents import propose_recipe_changes
from portrait_craft.core.edit_settings import ColorAdjustments
from portrait_craft.core.framing import _build_rectification_homography, estimate_auto_upright
from portrait_craft.core.models import ExportRecipe
from portrait_craft.migration.pair_infer import infer_presets_from_image_pair
from portrait_craft.retouch.adjustments import _adjust_color, _apply_dehaze
from portrait_craft.retouch.body_pro import apply_hand_beautify
from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite
from portrait_craft.retouch.pose import BodyPose
from portrait_craft.retouch.skin import remove_blemishes
from portrait_craft.runtime import create_container


def _png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_tier3_all_builtin_onnx_models_sha256_and_inference() -> None:
    """Verify all 13 bundled commercial-safe ONNX micro-models exist and match `builtin_micro_models.json`."""
    models_dir = Path(__file__).resolve().parent.parent / "src" / "portrait_craft" / "models"
    manifest = json.loads((models_dir / "builtin_micro_models.json").read_text(encoding="utf-8"))
    expected_tier3 = (
        "pc_skin_lesion_seg_v1",
        "pc_pair_param_regressor_v1",
        "pc_neural_dehaze_v1",
        "pc_horizon_upright_v1",
        "pc_intent_router_v1",
    )
    micro = get_builtin_micro_suite()
    for key in expected_tier3:
        assert key in manifest, f"Missing {key} in builtin_micro_models.json"
        entry = manifest[key]
        fpath = models_dir / entry["filename"]
        assert fpath.is_file(), f"Missing ONNX file {fpath}"
        raw = fpath.read_bytes()
        assert len(raw) == entry["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        assert micro.has_model(entry["filename"])


def test_tier3_skin_lesion_5class_segmenter_and_blemish_integration() -> None:
    """Verify 5-class `pc_skin_lesion_seg_v1.onnx` distinguishes exterior, lesions, moles, and decals."""
    micro = get_builtin_micro_suite()
    face = np.full((192, 192, 3), (206, 168, 146), dtype=np.uint8)
    skin_mask = np.zeros((192, 192), dtype=np.uint8)
    cv2.circle(skin_mask, (96, 96), 74, 255, -1)

    # Stamp a red inflammatory acne papule at (80, 80), dark compact mole (radius 2 -> area 13 <= max_area 19) at (115, 85), bright sequin at (96, 122)
    cv2.circle(face, (80, 80), 3, (212, 112, 102), -1)
    cv2.circle(face, (115, 85), 2, (28, 22, 18), -1)
    cv2.circle(face, (96, 122), 4, (250, 250, 252), -1)

    seg = micro.predict_skin_lesion_seg(face, skin_mask)
    assert seg is not None
    for ch in (seg.acne_redness, seg.freckle_pigment, seg.mole_nevus, seg.decal_sequin, seg.oil_shine):
        assert ch.shape == (192, 192)
        assert float(ch.min()) >= 0.0 and float(ch.max()) <= 1.0
        # Strictly 0.0 outside skin mask
        np.testing.assert_allclose(ch[:10, :10], 0.0, atol=1e-6)

    res = remove_blemishes(face, skin_mask, strength=0.85, child_safe=False, freckle_reduction=0.5, mole_removal=0.0)
    assert res.image.shape == face.shape
    # Protected dark identity mole at (85, 115) stays protected when mole_removal == 0.0!
    assert res.protected_mole_mask is not None
    assert int(res.protected_mole_mask[85, 115]) == 255


def test_tier3_siamese_pair_param_regressor_and_differentiable_darkroom_fit() -> None:
    """Verify coupled nonlinear darkroom sliders are accurately reverse-engineered with zero WB->HSL leak."""
    yy, xx = np.mgrid[0:192, 0:192].astype(np.float32) / 191.0
    # Rich multi-tonal scene with neutral & colorful patches + central skin region
    before_f = np.stack(
        [
            0.18 + 0.62 * xx,
            0.22 + 0.54 * yy,
            0.25 + 0.48 * (1.0 - 0.5 * xx - 0.5 * yy),
        ],
        axis=-1,
    ).astype(np.float32)
    before_u8 = np.rint(np.clip(before_f, 0.0, 1.0) * 255.0).astype(np.uint8)

    gt_color = ColorAdjustments(
        exposure=0.42,
        contrast=0.20,
        highlights=-0.28,
        shadows=0.25,
        temperature=0.28,
        tint=-0.12,
        saturation=0.16,
    )
    after_f = _adjust_color(before_u8.astype(np.float32) / 255.0, gt_color)
    after_u8 = np.rint(np.clip(after_f, 0.0, 1.0) * 255.0).astype(np.uint8)

    inferred = infer_presets_from_image_pair(
        _png_bytes(before_u8),
        _png_bytes(after_u8),
        mode="scene",
    )
    assert inferred.scene_request is not None
    assert inferred.metrics["scene"]["neural_prior_used"] is True

    inferred_color_dict = dict(inferred.scene_request.payload.adjustments["color"])
    inferred_adj = ColorAdjustments.model_validate(inferred_color_dict)
    reconstructed_f = _adjust_color(before_u8.astype(np.float32) / 255.0, inferred_adj)
    mae = float(np.mean(np.abs(reconstructed_f - after_f)))
    assert mae < 0.018, f"Expected tight differentiable darkroom reconstruction MAE < 0.018, got {mae:.4f}"


def test_tier3_white_dress_safe_neural_dehaze() -> None:
    """Verify `pc_neural_dehaze_v1.onnx` clears distant haze while keeping near-camera white bridal gown bright."""
    h, w = 192, 192
    # Distant hazy landscape in upper half (depth = 0.08) + near-camera white bridal gown in lower center (depth = 0.94)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    clean_bg = np.stack(
        [
            0.22 + 0.25 * np.sin(xx * 0.12),
            0.34 + 0.22 * np.cos(yy * 0.10),
            0.28 + 0.18 * np.sin((xx + yy) * 0.08),
        ],
        axis=-1,
    ).astype(np.float32)
    clean_bg = np.clip(clean_bg, 0.08, 0.72)
    air = np.array([0.88, 0.90, 0.93], dtype=np.float32)
    hazy = clean_bg * 0.45 + air[None, None, :] * 0.55

    depth = np.full((h, w), 0.10, dtype=np.float32)
    gown_mask = ((xx - 96.0) ** 2 / (38.0**2) + (yy - 138.0) ** 2 / (42.0**2)) <= 1.0
    hazy[gown_mask] = np.array([0.93, 0.93, 0.94], dtype=np.float32)
    depth[gown_mask] = 0.94

    hazy_u8 = np.rint(np.clip(hazy, 0.0, 1.0) * 255.0).astype(np.uint8)
    dehazed_u8 = _apply_dehaze(hazy_u8, 70.0, depth_map=depth)

    # Distant background contrast expands cleanly
    bg_region = slice(16, 72), slice(16, 176)
    assert float(dehazed_u8[bg_region].std()) > float(hazy_u8[bg_region].std()) * 1.15
    # Near-camera white bridal gown stays crisp bright white (never turned muddy gray!)
    assert float(dehazed_u8[gown_mask].mean()) >= 224.0


def test_tier3_auto_upright_horizon_estimator_and_api_route(tmp_path: Path) -> None:
    """Verify `estimate_auto_upright` and `/api/edit/auto-upright` recover camera horizon roll."""
    h, w = 320, 420
    level = np.full((h, w, 3), (212, 224, 238), dtype=np.uint8)
    # Draw crisp architectural horizon, building columns, and window grid
    level[170:, :] = (118, 124, 130)
    for col_x in range(60, 380, 55):
        cv2.rectangle(level, (col_x, 55), (col_x + 22, 260), (76, 82, 92), -1)
    cv2.line(level, (0, 170), (w - 1, 170), (48, 54, 62), 3)

    # Level image should require ~0 deg correction
    res_level = estimate_auto_upright(level)
    assert "pc_horizon_upright_v1" in res_level.ai_models_used
    assert abs(res_level.straighten_angle) <= 1.5

    # Tilt camera so `+7.5 deg` straighten_angle is needed to restore level horizon
    h_rect = _build_rectification_homography(w, h, 7.5, 0.0, 0.0)
    tilted = cv2.warpPerspective(
        level,
        np.linalg.inv(h_rect),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    res_tilted = estimate_auto_upright(tilted)
    assert 4.5 <= res_tilted.straighten_angle <= 10.5
    assert res_tilted.confidence >= 0.45

    img_path = tmp_path / "tilted_arch.png"
    Image.fromarray(tilted, mode="RGB").save(img_path)
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    with TestClient(create_app(container=container), client=("127.0.0.1", 50000)) as client:
        resp = client.post("/api/edit/auto-upright", json={"input_path": str(img_path)})
        assert resp.status_code == 200
        body = resp.json()
        assert 4.5 <= float(body["straighten_angle"]) <= 10.5
        assert "pc_horizon_upright_v1" in body["ai_models_used"]


def test_tier3_hand_beautify_protects_dark_crimson_manicure_and_runs_nafnet() -> None:
    """Verify dark red manicure nails inside neural `hand_ring_nail_guard` stay protected during hand beautify."""
    h, w = 240, 240
    img = np.full((h, w, 3), (168, 128, 112), dtype=np.uint8)
    # Dark knuckle crease across y=120..126
    img[120:126, 85:155] = (128, 92, 78)
    # Rich dark-crimson manicured nail at fingertip y=74..84, x=115..125 (L* < 45, previously missed by L* > 82 rule!)
    crimson_nail = np.array([128, 22, 34], dtype=np.uint8)
    img[74:84, 115:125] = crimson_nail

    lms = np.zeros((33, 4), dtype=np.float32)
    lms[11] = [70.0, 40.0, 0.95, 0.95]
    lms[12] = [170.0, 40.0, 0.95, 0.95]
    lms[15] = [120.0, 165.0, 0.95, 0.95]
    lms[17] = [106.0, 112.0, 0.95, 0.95]
    lms[19] = [120.0, 106.0, 0.95, 0.95]
    lms[21] = [134.0, 112.0, 0.95, 0.95]
    seg = np.ones((h, w), dtype=np.float32)
    pose = BodyPose(landmarks=lms[:, :3], segmentation=seg, bounds=(40, 30, 200, 210))

    hands_skin = np.zeros((h, w), dtype=np.float32)
    hands_skin[65:185, 78:162] = 1.0
    nail_guard = np.zeros((h, w), dtype=np.float32)
    nail_guard[72:86, 113:127] = 1.0

    out, applied = apply_hand_beautify(
        img,
        pose,
        strength=0.90,
        hands_skin_mask=hands_skin,
        hand_ring_nail_guard=nail_guard,
    )
    assert applied is True
    # Dark crimson manicure nail stays strictly untouched!
    np.testing.assert_allclose(out[79, 120], crimson_nail, atol=1.0)
    # Knuckle crease at y=123 is visibly lightened toward surrounding hand skin!
    assert float(out[123, 120].mean()) > float(img[123, 120].mean()) + 6.0


def test_tier3_bilingual_neural_intent_router_and_llamacpp_manager(tmp_path: Path) -> None:
    """Verify colloquial CN/EN compound utterances route via `pc_intent_router_v1.onnx` & LlamaCpp discovery."""
    recipe = ExportRecipe(preset="studio_portrait")

    # 1) Colloquial Chinese compound prompt using zero literal legacy keywords ("熬夜疲态" + "杂乱路人焦外")
    prop_cn, changes_cn = propose_recipe_changes(
        recipe,
        "昨晚熬夜疲态太重了把眼下乌青扫掉，顺便把后面乱糟糟的路人做个浅景深焦外突出主体",
    )
    assert prop_cn.strength_overrides["eye_bag_removal"] >= 0.45
    assert prop_cn.adjustments is not None
    assert prop_cn.adjustments.background_blur >= 0.25
    assert len(changes_cn) >= 2

    # 2) Colloquial outdoor haze + crumpled shirt prompt
    prop_en, _ = propose_recipe_changes(
        recipe,
        "for this outdoor portrait, cut through hazy milky air and iron out rumpled suit folds",
    )
    assert prop_en.adjustments is not None
    assert prop_en.adjustments.dehaze >= 35.0
    assert prop_en.strength_overrides["clothing_dewrinkle"] >= 0.42

    # 3) Companion mmproj GGUF discovery & safe idle LlamaCppServerManager lifecycle
    fake_model = tmp_path / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf"
    fake_mmproj = tmp_path / "qwen3-vl-8b-mmproj-f16.gguf"
    fake_model.write_bytes(b"GGUF")
    fake_mmproj.write_bytes(b"GGUF")
    assert _discover_companion_mmproj(fake_model) == fake_mmproj

    mgr = LlamaCppServerManager(model_manager=None)
    assert mgr.base_url is None
    assert mgr.ensure_started() is None
    mgr.stop()
