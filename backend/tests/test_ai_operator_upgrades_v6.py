"""End-to-end verification of Phase A–F AI model upgrades, compliance, 16-bit precision & 1:1 ROI parity."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.agent.runner import AgentRunner
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.vision import CullingEmbeddingResult, HeavyAIVisionSuite
from portrait_craft.api.app import create_app
from portrait_craft.core.edit_intents import propose_recipe_changes
from portrait_craft.core.edit_settings import (
    BackdropSettings,
    EditSettings,
    InteractiveMaskPrompt,
    LocalAdjustment,
    LocalToneAdjustments,
    RestoreSettings,
)
from portrait_craft.core.models import ColorMatchSettings, ExportRecipe, RetouchStrengths
from portrait_craft.core.pipeline_color_match import apply_color_match_to_working
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import resolve_preset
from portrait_craft.culling.grouping import _build_visual_signature, _same_burst_pair
from portrait_craft.culling.scoring import analyze_photo_array
from portrait_craft.retouch.adjustments import _apply_dehaze, _blur_background_depth_3d
from portrait_craft.retouch.autopilot import compute_autopilot
from portrait_craft.retouch.backdrop import apply_backdrop_refinement
from portrait_craft.retouch.body import render_background_locked_warp
from portrait_craft.retouch.color_match import export_color_match_cube, prepare_color_match
from portrait_craft.retouch.commercial_specials import remove_eyeglass_glare
from portrait_craft.retouch.face import (
    FACE_OVAL,
    AnalyzedFace,
    FaceAnalyzer,
    extract_head_euler_degrees,
)
from portrait_craft.retouch.facial_details import remove_outer_flyaways
from portrait_craft.retouch.foundation_models import get_foundation_models_status
from portrait_craft.retouch.foundation_vision import (
    BuiltinMicroModelSuite,
    MediaPipeHairSegmenter,
    MediaPipeHandAnalyzer,
)
from portrait_craft.retouch.geometry import accumulate_face_reshape_displacement
from portrait_craft.retouch.restore import apply_face_restore
from portrait_craft.retouch.skin import remove_blemishes, smooth_skin
from portrait_craft.runtime import create_container


def _make_synthetic_face(h: int = 256, w: int = 256) -> tuple[np.ndarray, AnalyzedFace]:
    img = np.full((h, w, 3), (205, 198, 192), dtype=np.uint8)
    cx, cy = w * 0.5, h * 0.52
    rx, ry = w * 0.24, h * 0.30
    # Default all points compactly near nose center so brow/lip/eye subsets don't span the whole oval
    lm = np.tile(np.array([[cx, cy]], dtype=np.float32), (478, 1))
    for idx, oval_id in enumerate(FACE_OVAL):
        ang = -math.pi * 0.5 + (2.0 * math.pi * idx / len(FACE_OVAL))
        lm[oval_id] = [cx + math.cos(ang) * rx, cy + math.sin(ang) * ry]

    from portrait_craft.retouch.geometry import (
        LEFT_BROW_POINTS,
        LEFT_EYE_POINTS,
        LIP_POINTS,
        NOSE_BRIDGE_POINTS,
        NOSE_SHIELD_POINTS,
        RIGHT_BROW_POINTS,
        RIGHT_EYE_POINTS,
    )

    for idx, pid in enumerate(RIGHT_EYE_POINTS):
        a = 2.0 * math.pi * idx / max(1, len(RIGHT_EYE_POINTS))
        lm[pid] = [cx - rx * 0.34 + math.cos(a) * rx * 0.12, cy - ry * 0.18 + math.sin(a) * ry * 0.05]
    for idx, pid in enumerate(LEFT_EYE_POINTS):
        a = 2.0 * math.pi * idx / max(1, len(LEFT_EYE_POINTS))
        lm[pid] = [cx + rx * 0.34 + math.cos(a) * rx * 0.12, cy - ry * 0.18 + math.sin(a) * ry * 0.05]
    for idx, pid in enumerate(RIGHT_BROW_POINTS):
        t = idx / max(1, len(RIGHT_BROW_POINTS) - 1)
        lm[pid] = [cx - rx * (0.50 - 0.30 * t), cy - ry * 0.32]
    for idx, pid in enumerate(LEFT_BROW_POINTS):
        t = idx / max(1, len(LEFT_BROW_POINTS) - 1)
        lm[pid] = [cx + rx * (0.20 + 0.30 * t), cy - ry * 0.32]
    for idx, pid in enumerate(LIP_POINTS):
        a = 2.0 * math.pi * idx / max(1, len(LIP_POINTS))
        lm[pid] = [cx + math.cos(a) * rx * 0.25, cy + ry * 0.38 + math.sin(a) * ry * 0.08]
    for pid in (*NOSE_SHIELD_POINTS, *NOSE_BRIDGE_POINTS):
        lm[pid] = [cx, cy + ry * 0.02]

    # Canonical 5-point eyes, nose, mouth corners
    lm[33] = [cx - rx * 0.45, cy - ry * 0.18]
    lm[133] = [cx - rx * 0.22, cy - ry * 0.18]
    lm[159] = [cx - rx * 0.34, cy - ry * 0.23]
    lm[145] = [cx - rx * 0.34, cy - ry * 0.13]
    lm[362] = [cx + rx * 0.22, cy - ry * 0.18]
    lm[263] = [cx + rx * 0.45, cy - ry * 0.18]
    lm[386] = [cx + rx * 0.34, cy - ry * 0.23]
    lm[374] = [cx + rx * 0.34, cy - ry * 0.13]
    lm[168] = [cx, cy - ry * 0.15]
    lm[1] = [cx, cy + ry * 0.08]
    lm[2] = [cx, cy + ry * 0.14]
    lm[98] = [cx - rx * 0.14, cy + ry * 0.12]
    lm[327] = [cx + rx * 0.14, cy + ry * 0.12]
    lm[61] = [cx - rx * 0.26, cy + ry * 0.38]
    lm[291] = [cx + rx * 0.26, cy + ry * 0.38]
    lm[152] = [cx, cy + ry]

    skin_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(skin_mask, (round(cx), round(cy)), (round(rx), round(ry)), 0, 0, 360, 255, -1)
    img[skin_mask > 0] = (212, 174, 152)
    hair_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(hair_mask, (round(cx), round(cy - ry * 0.85)), (round(rx * 1.15), round(ry * 0.55)), 0, 0, 360, 255, -1)
    img[hair_mask > 0] = (34, 28, 24)
    skin_mask[hair_mask > 0] = 0

    bounds = (round(cx - rx), round(cy - ry), round(cx + rx), round(cy + ry))
    face = AnalyzedFace(landmarks=lm, skin_mask=skin_mask, bounds=bounds)
    return img, face


class _StaticFaceAnalyzer(FaceAnalyzer):
    name = "static-v6"

    def __init__(self, faces: list[AnalyzedFace]) -> None:
        self._faces = faces

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return self._faces


def test_foundation_and_builtin_micro_models_and_dual_track_compliance(tmp_path: Path) -> None:
    status = get_foundation_models_status()
    filenames = {item["filename"] for item in status["models"]}
    assert {
        "pose_landmarker_full.task",
        "selfie_multiclass_256x256.tflite",
        "face_landmarker.task",
        "hand_landmarker.task",
        "hair_segmenter.tflite",
    }.issubset(filenames)

    micro = BuiltinMicroModelSuite()
    for fname in (
        "pc_skin_unet_v2.onnx",
        "pc_neural_color_lut_v1.onnx",
        "pc_eyeglass_deglare_v1.onnx",
        "pc_portrait_iqa_v1.onnx",
        "pc_face_restore_unet_v1.onnx",
    ):
        assert micro.has_model(fname), f"Missing built-in micro-model: {fname}"

    img, face = _make_synthetic_face(192, 192)
    hair_seg = MediaPipeHairSegmenter()
    hand_an = MediaPipeHandAnalyzer()
    if hair_seg.available:
        hair_matte = hair_seg.predict_hair_matte(img)
        assert hair_matte is not None and hair_matte.shape == (192, 192)
    _ = hand_an.available

    mgr = ModelManager(models_dir=tmp_path / "models", cache_dir=tmp_path / "cache")
    # Personal edition defaults to full extended weights unlocked (`commercial_only=False`).
    assert mgr.config.commercial_only is False
    for ext_id in (
        "sface-int8-face-embed",
        "insightface-antelopev2-glintr100",
        "realesr-general-x4v3",
        "rtmpose-m-wholebody",
    ):
        assert mgr.catalog.get(ext_id) is not None

    # Switching to strict commercial mode strips non-commercial extended weights.
    mgr.set_runtime_config(commercial_only=True)
    audit = mgr.compliance_audit()
    assert audit["catalog_commercial_compliant"] is True
    assert audit["violations"] == []
    assert mgr.catalog.get("realesr-general-x4v3") is None
    assert mgr.catalog.get("insightface-antelopev2-glintr100") is None

    # Re-enabling extended track restores those weights immediately.
    mgr.set_runtime_config(commercial_only=False)
    for ext_id in (
        "sface-int8-face-embed",
        "insightface-antelopev2-glintr100",
        "realesr-general-x4v3",
        "rtmpose-m-wholebody",
    ):
        assert mgr.catalog.get(ext_id) is not None

    # Synthesize commercial-safe FaceParsingMaps from MediaPipeHairSegmenter + 478 FaceMesh
    mgr.set_runtime_config(commercial_only=True)
    suite = HeavyAIVisionSuite(mgr)
    if not suite._get_hair_segmenter().available:
        # CI checkout without downloaded `.tflite`: stub hair probability map to verify synthesis topology
        suite._get_hair_segmenter().predict_hair_matte = lambda _im: np.zeros((192, 192), dtype=np.float32)  # type: ignore[method-assign]
    parsed = suite.synthesize_foundation_face_parsing(img, face.landmarks, face.skin_mask)
    assert parsed is not None
    assert parsed.model_id == "mediapipe-hair+facemesh-478"
    assert parsed.hair.shape == (192, 192)
    assert parsed.lips is not None and parsed.eyes is not None


def test_culling_blendshapes_3d_pose_iqa_and_siglip2_burst_grouping() -> None:
    img, base_face = _make_synthetic_face(192, 192)
    yaw_rad = math.radians(18.0)
    pose_mat = np.eye(4, dtype=np.float32)
    pose_mat[0, 0] = math.cos(yaw_rad)
    pose_mat[0, 2] = math.sin(yaw_rad)
    pose_mat[2, 0] = -math.sin(yaw_rad)
    pose_mat[2, 2] = math.cos(yaw_rad)
    euler = extract_head_euler_degrees(pose_mat)
    assert euler is not None and abs(euler[0] - 18.0) < 0.5

    closed_face = AnalyzedFace(
        landmarks=base_face.landmarks,
        skin_mask=base_face.skin_mask,
        bounds=base_face.bounds,
        blendshapes={"eyeBlinkLeft": 0.85, "eyeBlinkRight": 0.82, "mouthSmileLeft": 0.1, "mouthSmileRight": 0.1},
        pose_matrix=pose_mat,
    )
    smiling_face = AnalyzedFace(
        landmarks=base_face.landmarks,
        skin_mask=base_face.skin_mask,
        bounds=base_face.bounds,
        blendshapes={"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.04, "mouthSmileLeft": 0.82, "mouthSmileRight": 0.84},
        pose_matrix=pose_mat,
    )

    class _FakeSiglipSuite:
        def predict_culling_embedding(self, _rgb: np.ndarray) -> CullingEmbeddingResult:
            vec = np.ones(64, dtype=np.float32) / 8.0
            return CullingEmbeddingResult(embedding=vec, model_id="siglip2-base-patch16-224")

    res_closed, sig_a = analyze_photo_array(
        "a.jpg",
        img,
        _StaticFaceAnalyzer([closed_face]),
        captured_at=datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC),
        vision_suite=_FakeSiglipSuite(),  # type: ignore[arg-type]
    )
    res_open, sig_b = analyze_photo_array(
        "b.jpg",
        np.clip(img.astype(np.int16) + 25, 0, 255).astype(np.uint8),
        _StaticFaceAnalyzer([smiling_face]),
        captured_at=datetime(2026, 5, 1, 12, 0, 3, tzinfo=UTC),
        vision_suite=_FakeSiglipSuite(),  # type: ignore[arg-type]
    )
    assert res_closed.blendshapes_active is True
    assert res_closed.has_closed_eye is True
    assert res_open.has_closed_eye is False
    assert res_open.expression_score > res_closed.expression_score
    assert res_open.aesthetic_score > 0.0
    assert res_open.embedding_model == "siglip2-base-patch16-224"
    assert _same_burst_pair(sig_a, sig_b) is True

    orth_vec = np.zeros(64, dtype=np.float32)
    orth_vec[0] = 1.0
    neg_vec = -sig_a.embedding  # type: ignore[operator]
    sig_diff = _build_visual_signature(
        img[::-1],
        [],
        captured_at=datetime(2026, 5, 1, 12, 5, 0, tzinfo=UTC),
        path="c.jpg",
        semantic_embedding=neg_vec,
        embedding_model="siglip2-base-patch16-224",
    )
    assert _same_burst_pair(sig_a, sig_diff) is False


async def test_interactive_ai_mask_api_and_roi_parity(tmp_path: Path) -> None:
    canvas = np.full((240, 320, 3), (45, 75, 120), dtype=np.uint8)
    # Distinct bright coral object in center-right
    canvas[70:170, 140:250] = (232, 96, 72)
    photo = tmp_path / "bouquet.png"
    Image.fromarray(canvas, mode="RGB").save(photo)

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.post(
            "/api/preview/interactive-mask",
            json={
                "input_path": str(photo),
                "points": [[0.60, 0.50], [0.12, 0.15]],
                "labels": [1, 0],
                "box": [0.40, 0.25, 0.82, 0.75],
                "feather": 0.05,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mask_png"].startswith("data:image/png;base64,")
        assert body["coverage_ratio"] > 0.05

    # Verify 1:1 ROI vs Full Export parity (MAE <= 1.0 / 255) for interactive_ai local adjustment!
    preset = resolve_preset(
        "natural_family",
        adjustments=EditSettings(
            local_adjustments=[
                LocalAdjustment(
                    id="sam_layer_1",
                    name="AI 点选花束",
                    mask_type="interactive_ai",
                    feather=0.04,
                    interactive_prompt=InteractiveMaskPrompt(
                        points=[(0.60, 0.50)],
                        labels=[1],
                        box=[0.40, 0.25, 0.82, 0.75],
                    ),
                    adjustments=LocalToneAdjustments(exposure=0.55, saturation=0.25),
                )
            ]
        ),
    )
    full_render = await container.pipeline.render_preview_details(str(photo), preset)
    full_arr = np.asarray(full_render.after.convert("RGB"), dtype=np.float32) / 255.0

    from portrait_craft.core.models import PreviewCropRect

    roi_render = await container.pipeline.render_preview_details(
        str(photo),
        preset,
        crop_rect=PreviewCropRect(x=0.35, y=0.20, width=0.50, height=0.60),
        full_resolution_roi=True,
    )
    assert roi_render.roi_box is not None
    rx, ry, rw, rh = roi_render.roi_box
    roi_arr = np.asarray(roi_render.after.convert("RGB"), dtype=np.float32) / 255.0
    mae = float(np.mean(np.abs(full_arr[ry : ry + rh, rx : rx + rw] - roi_arr)))
    assert mae <= 1.0 / 255.0


def test_neural_color_lut_16bit_precision_skin_unet_deglare_and_face_restore() -> None:
    # 1) Neural 3D Color LUT (`neural_lut`): 16-bit gradient smoothness + .cube export
    t = np.linspace(0.0, 1.0, 64, dtype=np.float32)[:, None, None]
    ref_f = (1.0 - t) * np.array([24.0, 60.0, 92.0], dtype=np.float32) + t * np.array([240.0, 186, 124], dtype=np.float32)
    ref_img = Image.fromarray(np.rint(np.repeat(ref_f, 64, axis=1)).astype(np.uint8), mode="RGB")

    ramp = np.linspace(0.08, 0.92, 1024, dtype=np.float32)[None, :, None]
    working = WorkingImage(np.repeat(np.repeat(ramp, 16, axis=0), 3, axis=2))
    prepared = prepare_color_match(
        ref_img,
        ColorMatchSettings(reference_path="ref.png", method="neural_lut", strength=0.85, protect_skin=False),
    )
    matched = apply_color_match_to_working(working, prepared)
    u16_row = np.rint(matched.rgb[8, :, 0] * 65535.0).astype(np.uint16)
    assert len(np.unique(u16_row)) > 850
    cube_str = export_color_match_cube(prepared, title="Neural Match Test")
    assert "LUT_3D_SIZE 17" in cube_str

    # 2) Skin UNet v2 (`pc_skin_unet_v2.onnx`): removes red pimple while protecting dark mole & pores
    img, face = _make_synthetic_face(256, 256)
    cv2.circle(img, (116, 150), 2, (165, 82, 78), -1)   # red acne blemish
    cv2.circle(img, (142, 156), 2, (14, 10, 8), -1)     # dark beauty mole
    blem_res = remove_blemishes(img, face.skin_mask, strength=0.8, child_safe=False, mole_removal=0.0)
    assert blem_res.protected_mole_mask is not None
    assert blem_res.protected_mole_mask[156, 142] == 255
    smoothed = smooth_skin(blem_res.image, face.skin_mask, strength=0.5, preserve_texture=0.90)
    assert smoothed.shape == img.shape

    # 3) Eyeglass Deglare UNet (`pc_eyeglass_deglare_v1.onnx`) & Face Restore UNet (`pc_face_restore_unet_v1.onnx`)
    glare_img = img.copy()
    eyeglass_shad = np.zeros(img.shape[:2], dtype=np.float32)
    cv2.circle(eyeglass_shad, (107, 119), 18, 0.85, -1)
    cv2.circle(glare_img, (107, 119), 7, (175, 240, 212), -1)
    deglared = remove_eyeglass_glare(
        glare_img,
        face.landmarks,
        face.skin_mask,
        strength=0.85,
        eyeglass_shadow_mask=eyeglass_shad,
    )
    assert deglared.shape == glare_img.shape
    assert float(deglared[119, 107, 1]) < float(glare_img[119, 107, 1])

    restored_face, _ = apply_face_restore(
        img.astype(np.float32) / 255.0,
        RestoreSettings(face_restore_enabled=True, face_restore_strength=65.0, face_restore_fidelity=0.78),
        [face],
    )
    assert restored_face.shape == img.shape


async def test_phase_b_e_f_autopilot_agent_inpaint_3d_yaw_dehaze_and_disc_bokeh(tmp_path: Path) -> None:
    img, face = _make_synthetic_face(256, 256)
    # AutoPilot with BuiltinMicroModelSuite aesthetic_score
    ap = compute_autopilot(img.astype(np.float32) / 255.0, [face])
    assert ap.aesthetic_score is not None and 0.0 <= ap.aesthetic_score <= 100.0
    assert "pc_portrait_iqa_v1" in ap.ai_models_used

    # New AI edit intents + local loopback VLM graceful fallback when port is closed
    proposal, changes = propose_recipe_changes(
        ExportRecipe(),
        "去眼镜反光，AI降噪，人脸清晰，柔光补光，智能优化",
        autopilot=ap,
    )
    assert proposal.strength_overrides["eyeglass_glare_removal"] >= 0.65
    assert proposal.adjustments is not None
    assert proposal.adjustments.restore.mode == "denoise"
    assert proposal.adjustments.restore.face_restore_enabled is True
    assert proposal.adjustments.relight.preset == "soft_fill"
    assert len(changes) == 5

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    loopback_runner = AgentRunner(container.tools, base_url="http://127.0.0.1:1/v1")
    assert loopback_runner.is_loopback_vlm is True
    assert loopback_runner.has_remote_llm is True
    events = [ev async for ev in loopback_runner.run("list presets")]
    assert events[-1].event_type == "done"

    # Neural inpainter spy routing for body disocclusion, outer flyaways & studio backdrop edge extend
    calls: list[str] = []

    class _SpyInpainter:
        available = True

        def __init__(self, tag: str) -> None:
            self.tag = tag

        def inpaint(self, src: np.ndarray, mask: np.ndarray, radius: float, *, reference_mask: Any = None) -> np.ndarray:
            del radius, reference_mask
            calls.append(self.tag)
            return cv2.inpaint(src, mask, 3, cv2.INPAINT_TELEA)

    dx = np.full((256, 256), 6.0, dtype=np.float32)
    dy = np.zeros((256, 256), dtype=np.float32)
    aff = (face.skin_mask > 0).astype(np.float32)
    matte = (face.skin_mask > 0).astype(np.float32)
    _ = render_background_locked_warp(img, dx, dy, aff, matte, inpainter=_SpyInpainter("body_disocc"))
    assert "body_disocc" in calls

    fly_img = img.copy()
    cv2.line(fly_img, (48, 42), (40, 22), (25, 20, 18), 1)
    _ = remove_outer_flyaways(
        fly_img, [face], matte, enabled=True, strength=0.8, inpainter=_SpyInpainter("outer_flyaway")
    )

    studio_img = np.full((256, 256, 3), 0.82, dtype=np.float32)
    studio_img[:, :10, :] = 0.08  # dark studio stand clutter at border
    _ = apply_backdrop_refinement(
        studio_img,
        matte,
        BackdropSettings(edge_extend=0.8),
        inpainter=_SpyInpainter("backdrop_edge"),
    )
    assert "backdrop_edge" in calls

    # 3D pose_matrix yaw attenuation in geometry.py
    strengths = RetouchStrengths(allow_face_reshape=True, jaw_slim=0.8, cheekbone_slim=0.8)
    dx_front = np.zeros((256, 256), dtype=np.float32)
    dy_front = np.zeros((256, 256), dtype=np.float32)
    aff_front = np.zeros((256, 256), dtype=np.float32)
    accumulate_face_reshape_displacement(dx_front, dy_front, aff_front, face.landmarks, strengths)

    yaw_30 = math.radians(30.0)
    pmat_30 = np.eye(4, dtype=np.float32)
    pmat_30[0, 0], pmat_30[0, 2] = math.cos(yaw_30), math.sin(yaw_30)
    pmat_30[2, 0], pmat_30[2, 2] = -math.sin(yaw_30), math.cos(yaw_30)
    dx_yaw = np.zeros((256, 256), dtype=np.float32)
    dy_yaw = np.zeros((256, 256), dtype=np.float32)
    aff_yaw = np.zeros((256, 256), dtype=np.float32)
    accumulate_face_reshape_displacement(dx_yaw, dy_yaw, aff_yaw, face.landmarks, strengths, pose_matrix=pmat_30)
    assert float(np.abs(dx_yaw[:, :128]).mean()) < float(np.abs(dx_front[:, :128]).mean())

    # Depth-coupled physical dehaze & linear-light circular disc bokeh
    hazy = np.full((128, 128, 3), 0.72, dtype=np.float32)
    hazy[32:96, 32:96] = 0.48
    depth = np.zeros((128, 128), dtype=np.float32)
    depth[32:96, 32:96] = 0.95  # near subject
    dehazed = _apply_dehaze(hazy, 65.0, depth_map=depth)
    assert dehazed.shape == hazy.shape and np.all(np.isfinite(dehazed))

    bokeh_src = np.full((128, 128, 3), 0.12, dtype=np.float32)
    bokeh_src[20, 20] = 1.0  # bright background fairy light point source
    bokeh_matte = np.zeros((128, 128), dtype=np.float32)
    bokeh_matte[56:96, 56:96] = 1.0
    bokeh_out = _blur_background_depth_3d(bokeh_src, bokeh_matte, bokeh_matte, 0.75)
    assert bokeh_out.shape == bokeh_src.shape
    # Point highlight spreads into a bright circular disc around (20, 20) while subject stays untouched
    assert float(bokeh_out[20, 23, 0]) > 0.13
    np.testing.assert_allclose(bokeh_out[64:88, 64:88], bokeh_src[64:88, 64:88], atol=1e-6)


def test_cuda_preloader_micro_vram_unload_data_dir_isolation_and_binary_preview(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from base64 import b64decode

    from portrait_craft.ai_runtime.cuda_loader import preload_nvidia_cuda_runtime
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    discovered = preload_nvidia_cuda_runtime()
    assert isinstance(discovered, list)

    # Global micro-suite sessions are reclaimed automatically when ModelPool.unload_all() runs
    suite = get_builtin_micro_suite()
    sample = np.full((64, 64, 3), 120, dtype=np.uint8)
    assert suite.predict_portrait_iqa(sample) is not None
    assert len(suite.active_providers()) >= 1

    data_root = tmp_path / "isolated_user_data"
    monkeypatch.setenv("PORTRAIT_CRAFT_DATA_DIR", str(data_root))
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    # Verify ProjectStore & ReviewShareStore strictly honor PORTRAIT_CRAFT_DATA_DIR (no CWD pollution!)
    assert container.projects.root.is_relative_to(data_root)
    assert container.review_shares.root.is_relative_to(data_root)
    # Multi-core culling analyzer pool enabled by default
    assert container.culling._cull_workers >= 2

    # ModelPool.unload_all() must also release global BuiltinMicroModelSuite GPU sessions
    unloaded = container.local_compute.model_manager.pool.unload_all()
    assert unloaded >= 1
    assert suite.active_providers() == {}

    # Binary preview delivery (?delivery=url) + 17x17x17 3D LUT lattice for WebGL2 sampler3D
    src_img = tmp_path / "src.png"
    ref_img = tmp_path / "ref.png"
    Image.fromarray(sample, mode="RGB").save(src_img)
    Image.fromarray(np.full((64, 64, 3), (40, 95, 160), dtype=np.uint8), mode="RGB").save(ref_img)

    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.post(
            "/edit/preview?delivery=url",
            json={
                "input_path": str(src_img),
                "preset": "natural_family",
                "color_match": {
                    "reference_path": str(ref_img),
                    "method": "neural_lut",
                    "strength": 0.75,
                    "protect_skin": True,
                    "histogram_match": False,
                },
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["after"].startswith("/api/preview/frame/")
        assert payload["before"].startswith("/api/preview/frame/")
        assert payload["active_color_match_lut_b64"] is not None
        raw_lut = b64decode(payload["active_color_match_lut_b64"])
        assert len(raw_lut) == 17 * 17 * 17 * 4

        frame_resp = client.get(payload["after"])
        assert frame_resp.status_code == 200
        assert frame_resp.headers["content-type"] == "image/jpeg"
        assert frame_resp.content[:2] == b"\xff\xd8"


def test_interactive_preview_uses_displayed_geometry_opacity_and_gpu_queue(tmp_path: Path, monkeypatch) -> None:
    import base64
    import io
    from types import SimpleNamespace

    def alpha(uri):
        with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
            return np.asarray(image.getchannel("A"))

    h, w = 183, 271
    pixels = np.full((h, w, 3), (61, 104, 154), dtype=np.uint8)
    pixels[61:111, 97:151] = (224, 92, 120)
    photo = tmp_path / "target.png"
    other = tmp_path / "other.png"
    Image.fromarray(pixels).save(photo)
    Image.fromarray(pixels[:, ::-1]).save(other)
    container = create_container(data_dir=tmp_path / "work", read_roots=[tmp_path], write_roots=[tmp_path])
    calls = []

    def predict(rgb, *, points, labels, box, source_sha256):
        calls.append((rgb.copy(), container.gpu_scheduler.stats()["active_count"]))
        selected = (rgb[:, :, 0] > 140).astype(np.float32)
        return SimpleNamespace(mask=selected, model_id="test-seg", iou_score=0.83)

    monkeypatch.setattr(container.pipeline.local_compute.vision_suite, "predict_interactive_mask", predict)
    frame = {"rotation": 90, "flip_horizontal": True}
    stroke = {"points": [[0.42, 0.47], [0.63, 0.47]], "radius": 0.31, "strength": 0.98}
    url = "/api/preview/interactive-mask"
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        for prompt, invert in [
            ({"points": [[0.52, 0.45], [0.21, 0.1]], "labels": [1, 0]}, False),
            ({"points": [], "labels": [], "box": [0.38, 0.25, 0.71, 0.81]}, True),
        ]:
            mask_args = {"opacity": 0.45, "feather": 0.64, "invert": invert}
            layer = {
                "id": "selection", "mask_type": "interactive_ai", "interactive_prompt": prompt,
                "adjustments": {"exposure": 0.47}, **mask_args,
            }
            request = {
                "input_path": str(photo), "preset": "child_safe", "local_mask_layer_id": "selection",
                "adjustments": {"framing": frame, "liquify_strokes": [stroke], "local_adjustments": [layer]},
            }
            edit = client.post("/edit/preview?include_semantic_mask=false", json=request)
            assert edit.status_code == 200
            full = edit.json()
            token = full["semantic_mask_key"]
            assert token and calls
            rendered = calls[-1][0]
            assert np.any(rendered != pixels)
            payload = {
                "input_path": str(photo), "semantic_mask_key": token, "framing": frame,
                **prompt, **mask_args,
            }
            before = len(calls)
            response = client.post(url, json=payload)
            assert response.status_code == 200
            assert len(calls) == before + 1 and calls[-1][1] == 1
            assert container.gpu_scheduler.stats()["active_count"] == 0
            np.testing.assert_array_equal(calls[-1][0], rendered)
            result = response.json()
            assert result["model_id"] == "test-seg" and result["iou_score"] == 0.83
            quick = alpha(result["mask_png"])
            assert 0 == quick.min() < quick.max() <= 65
            np.testing.assert_array_equal(quick, alpha(full["local_mask"]))
        before = len(calls)
        for patch in (
            {"input_path": str(other)}, {"framing": {}}, {"semantic_mask_key": "0" * 64},
            {"opacity": 1.1}, {"cleanup_id": "bad"},
        ):
            assert client.post(url, json={**payload, **patch}).status_code == 422
        container.pipeline.clear_preview_cache()
        assert client.post(url, json=payload).status_code == 422
        assert len(calls) == before
        legacy = client.post(url, json={"input_path": str(photo), **prompt})
        assert legacy.status_code == 200
        np.testing.assert_array_equal(calls[-1][0], pixels)


def test_interactive_preview_rechecks_displayed_geometry_after_prediction(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    photo = tmp_path / "current.png"
    Image.new("RGB", (161, 107), (36, 60, 84)).save(photo)
    container = create_container(data_dir=tmp_path / "work", read_roots=[tmp_path], write_roots=[tmp_path])
    pipeline = container.pipeline
    url = "/api/preview/interactive-mask"
    request = {"input_path": str(photo), "preset": "child_safe"}
    calls = []

    def predict(rgb, *, points, labels, box, source_sha256):
        # Invalidate the displayed fit preview while inference has the old pixels.
        calls.append(change)
        if change == "clear":
            pipeline.clear_preview_cache()
        elif change == "save":
            Image.new("RGB", (179, 131), (204, 91, 50)).save(photo)
        elif change == "evict":
            with pipeline._preview_cache_lock:
                pipeline._preview_cache.popitem()
        else:
            with entry.lock:
                geometry = entry.semantic_geometry
                assert geometry is not None
                key = geometry.key if change == "refresh" else ("new-pose",)
                entry.semantic_geometry = replace(geometry, key=key)
        return SimpleNamespace(mask=np.ones(rgb.shape[:2], np.float32), model_id="test-seg", iou_score=0.9)

    monkeypatch.setattr(pipeline.local_compute.vision_suite, "predict_interactive_mask", predict)
    statuses = {}
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        for change in ("refresh", "geometry", "clear", "evict", "save"):
            pipeline.clear_preview_cache()
            preview = client.post("/edit/preview?include_semantic_mask=false", json=request)
            assert preview.status_code == 200
            token = preview.json()["semantic_mask_key"]
            assert token
            with pipeline._preview_cache_lock:
                entry, = pipeline._preview_cache.values()
            result = client.post(url, json={
                "input_path": str(photo), "semantic_mask_key": token,
                "points": [[0.5, 0.4]], "labels": [1],
            })
            assert container.gpu_scheduler.stats()["active_count"] == 0
            statuses[change] = result.status_code
            assert ("mask_png" in result.json()) == (result.status_code == 200)
    assert calls == list(statuses)
    assert statuses == {"refresh": 200, "geometry": 422, "clear": 422, "evict": 422, "save": 422}


def test_sample_local_color_matches_mask_input_after_framing_and_liquify(tmp_path: Path, monkeypatch) -> None:
    from portrait_craft.core.framing import Frame
    from portrait_craft.retouch import local_masks

    h, w = 181, 251
    y, x = np.indices((h, w))
    pixels = np.stack([x * 3 % 223, (y + 50) % 243, (x + y) % 199], axis=-1).astype(np.uint8)
    photo = tmp_path / "range.png"
    Image.fromarray(pixels).save(photo)
    container = create_container(data_dir=tmp_path / "state", read_roots=[tmp_path], write_roots=[tmp_path])
    stroke = {"points": [[0.5, 0.5]], "size": 0.5, "feather": 0, "flow": 1}
    layer = {"mask_type": "brush", "invert": True}
    target = {
        **layer, "id": "target",
        "range_mask": {"mode": "color", "tolerance": 3},
        "adjustments": {"hue_shift": 80},
    }
    settings = {
        "framing": {"rotation": 90, "flip_horizontal": True, "aspect_ratio": "free", "crop_box": [0.1, 0.2, 0.9, 0.7]},
        "liquify_strokes": [{"points": [[0.35, 0.51], [0.57, 0.52]], "radius": 0.33, "strength": 0.95}],
        "color": {"exposure": 0.19},
        "local_adjustments": [
            {"id": "prior", "strokes": [stroke], "adjustments": {"hue_shift": 53}},
            target,
            {**layer, "id": "later", "adjustments": {"saturation": -0.94}},
        ],
    }
    payload = {"input_path": str(photo), "preset": "child_safe", "local_mask_layer_id": "target", "adjustments": settings}
    frame = Frame.create((w, h), EditSettings.model_validate(settings).framing)
    ids = Image.fromarray(np.arange(w * h, dtype=np.int32).reshape(h, w))
    indices = np.asarray(frame.apply(ids))
    point = [0.47, 0.59]
    iy = round(point[1] * (indices.shape[0] - 1))
    ix = round(point[0] * (indices.shape[1] - 1))
    sy, sx = divmod(int(indices[iy, ix]), w)
    assert (sx, sy) != (round(point[0] * (w - 1)), round(point[1] * (h - 1)))
    calls = []
    rasterize = local_masks.rasterize_local_mask

    def record(layer, *args, **kwargs):
        weight = rasterize(layer, *args, **kwargs)
        calls.append((layer.id, kwargs["source_rgb"][sy, sx].copy(), float(weight[sy, sx])))
        return weight

    monkeypatch.setattr(local_masks, "rasterize_local_mask", record)
    preview = "/edit/preview?include_semantic_mask=false"
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        assert client.post(preview, json=payload).status_code == 200
        assert [row[0] for row in calls] == ["prior", "target", "later"]
        expected = calls[1][1]
        assert np.max(np.abs(expected - calls[0][1])) > 0.02
        calls.clear()
        response = client.post("/edit/sample-local-color", json={**payload, "point": point})
        assert response.status_code == 200
        assert set(response.json()) == {"target_rgb"}
        picked = response.json()["target_rgb"]
        np.testing.assert_array_equal(picked, expected)
        assert [row[0] for row in calls] == ["prior"]
        target["range_mask"]["target_rgb"] = picked
        calls.clear()
        assert client.post(preview, json=payload).status_code == 200
        assert calls[1][2] == 1
        assert np.max(np.abs(calls[2][1] - expected)) > 0.02
        container.pipeline.clear_preview_cache()
        again = client.post("/api/edit/sample-local-color", json={**payload, "point": point})
        assert again.status_code == 200 and again.json() == response.json()
        for patch in [
            {"local_mask_layer_id": "missing"}, {"local_mask_layer_id": "later"},
            {"local_mask_layer_id": ""}, {"point": [-0.1, 0]}, {"point": [1, 1.1]}, {"point": [1]},
            {"input_path": ""}, {"adjustments": {"local_adjustments": [target, target]}},
        ]:
            assert client.post("/edit/sample-local-color", json={**payload, "point": point, **patch}).status_code == 422


def test_sample_local_color_resolves_assets_and_uses_interactive_scheduler(tmp_path: Path, monkeypatch) -> None:
    photo = tmp_path / "range.png"
    Image.new("RGB", (64, 53)).save(photo)
    container = create_container(
        data_dir=tmp_path / "state", read_roots=[tmp_path], write_roots=[tmp_path],
        allow_local_asset_paths=False, nas_mounts={"studio": tmp_path},
    )
    calls = []

    async def sample(source, preset, layer_id, point, **kwargs):
        calls.append((source, layer_id, point, container.gpu_scheduler.stats()["active_count"]))
        return (0.0012, 0.12345, 1.0)

    monkeypatch.setattr(container.pipeline, "sample_local_color", sample)
    route = "/edit/sample-local-color"
    data = {"point": [0.0, 1.0], "local_mask_layer_id": "layer"}
    asset = {"kind": "nas_path", "nas_mount": "studio", "rel_path": photo.name, "variant": "proxy_2k"}
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        assert client.post(route, json={**data, "input_path": str(photo)}).status_code == 403
        assert client.post(route, json={**data, "asset": {"kind": "local_path", "path": str(photo)}}).status_code == 403
        assert client.post(route, json={**data, "asset": {**asset, "rel_path": "unknown.png"}}).status_code == 404
        match = {"reference_path": str(tmp_path.parent / "outside.png")}
        assert client.post(route, json={**data, "asset": asset, "color_match": match}).status_code == 403
        assert not calls
        result = client.post(route, json={**data, "asset": asset})
        assert result.status_code == 200 and result.json() == {"target_rgb": [0.0012, 0.12345, 1.0]}
        assert calls == [(photo.resolve(), "layer", (0.0, 1.0), 1)]
