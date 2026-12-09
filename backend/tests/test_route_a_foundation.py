"""Comprehensive tests for Route A foundation upgrades (M3-A1, M3-A2, M3-A3):
- A1: Pre-retouch high-ISO restore order, post-liquify mask synchronization, CodeFormer occlusion shield
- A2: Large-group capacity (>=16 faces / >=12 poses), AI demographics adaptation (child/male+stubble/senior)
      with strict manual-override precedence
- A3: Background-locked layered body geometry (zero bent railings), deep-skin generalization (shine/blush/group),
      and colored/gold/clear eyeglass frame detection
"""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)

from portrait_craft.ai_runtime.vision import FaceParsingMaps, _build_face_parsing_maps
from portrait_craft.core.edit_settings import RestoreSettings
from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.body import apply_body_geometry
from portrait_craft.retouch.demographics import (
    adapt_strengths_for_demographics,
    estimate_face_demographics,
)
from portrait_craft.retouch.engine import warp_analyzed_faces
from portrait_craft.retouch.face import (
    FACE_OVAL,
    AnalyzedFace,
    LandmarkSkinMaskBuilder,
    MediaPipeFaceAnalyzer,
)
from portrait_craft.retouch.liquify import DisplacementPatch, warp_mask_by_displacement
from portrait_craft.retouch.makeup import apply_manual_makeup
from portrait_craft.retouch.portrait_specials import remove_facial_shine
from portrait_craft.retouch.pose import BodyPose, MediaPipeBodyAnalyzer
from portrait_craft.retouch.restore import apply_face_restore
from portrait_craft.retouch.skin_tone import SkinToneMetrics, compute_group_skin_tone_target
from portrait_craft.retouch.tonal_math import rgb_to_lab


def _make_face(
    size: int = 380,
    *,
    skin_rgb: tuple[int, int, int] = (205, 162, 140),
    child_proportions: bool = False,
    stubble: bool = False,
    oil_spot_rgb: tuple[int, int, int] | None = None,
    seed: int = 401,
) -> tuple[np.ndarray, AnalyzedFace]:
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size, 3), (210, 214, 218), dtype=np.float32)
    cx, cy = size // 2, int(size * 0.52)
    rx = int(size * (0.25 if child_proportions else 0.22))
    ry = int(size * (0.24 if child_proportions else 0.28))
    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, skin_rgb, -1)

    landmarks = np.full((478, 2), (float(cx), float(cy)), dtype=np.float32)
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    for idx, angle in zip(FACE_OVAL, angles, strict=True):
        landmarks[idx] = (cx + np.cos(angle) * rx, cy + np.sin(angle) * ry)

    face_top = cy - ry
    face_bot = cy + ry
    face_h = float(face_bot - face_top)
    landmarks[10] = (cx, float(face_top))
    landmarks[152] = (cx, float(face_bot))
    landmarks[234] = (cx - rx, float(cy))
    landmarks[454] = (cx + rx, float(cy))
    landmarks[172] = (cx - rx * (0.76 if child_proportions else 0.89), cy + ry * 0.45)
    landmarks[397] = (cx + rx * (0.76 if child_proportions else 0.89), cy + ry * 0.45)

    if child_proportions:
        landmarks[6] = (cx, face_top + face_h * 0.48)
        landmarks[1] = (cx, face_top + face_h * 0.65)
        landmarks[2] = (cx, face_top + face_h * 0.74)  # short nose & short lower third (0.26)
        eye_rx, eye_ry = 24.0, 11.0
        eye_y = int(face_top + face_h * 0.46)
    else:
        landmarks[6] = (cx, face_top + face_h * 0.34)
        landmarks[1] = (cx, face_top + face_h * 0.56)
        landmarks[2] = (cx, face_top + face_h * 0.65)
        eye_rx, eye_ry = 15.0, 7.0
        eye_y = int(face_top + face_h * 0.38)
    landmarks[4] = landmarks[1]
    landmarks[0] = (cx, landmarks[2, 1] + face_h * 0.08)
    landmarks[17] = (cx, landmarks[2, 1] + face_h * 0.16)
    landmarks[98] = (cx - rx * 0.14, landmarks[2, 1])
    landmarks[327] = (cx + rx * 0.14, landmarks[2, 1])
    for idx in (50, 118, 123, 205, 187):
        landmarks[idx] = (cx - rx * 0.48, cy + ry * 0.05)
    for idx in (280, 347, 352, 425, 411):
        landmarks[idx] = (cx + rx * 0.48, cy + ry * 0.05)

    left_ex, right_ex = cx - int(rx * 0.42), cx + int(rx * 0.42)
    for conn, ex in ((FACEMESH_RIGHT_EYE, left_ex), (FACEMESH_LEFT_EYE, right_ex)):
        pts = sorted({i for e in conn for i in e})
        e_ang = np.linspace(0, 2 * np.pi, len(pts), endpoint=False)
        for i, a in zip(pts, e_ang, strict=True):
            landmarks[i] = (ex + np.cos(a) * eye_rx, eye_y + np.sin(a) * eye_ry)
        cv2.ellipse(canvas, (ex, eye_y), (int(eye_rx), int(eye_ry)), 0, 0, 360, (36, 28, 26), -1)

    brow_gap = int(face_h * (0.11 if child_proportions else 0.08))
    for conn, bx in ((FACEMESH_RIGHT_EYEBROW, left_ex), (FACEMESH_LEFT_EYEBROW, right_ex)):
        pts = sorted({i for e in conn for i in e})
        b_ang = np.linspace(0, np.pi, len(pts))
        for i, a in zip(pts, b_ang, strict=True):
            landmarks[i] = (bx + np.cos(a) * 20.0, eye_y - brow_gap - np.sin(a) * 4.0)

    lip_cy = int(landmarks[2, 1] + face_h * 0.12)
    lip_pts = sorted({i for e in FACEMESH_LIPS for i in e})
    l_ang = np.linspace(0, 2 * np.pi, len(lip_pts), endpoint=False)
    for i, a in zip(lip_pts, l_ang, strict=True):
        landmarks[i] = (cx + np.cos(a) * 24.0, lip_cy + np.sin(a) * 8.0)
    landmarks[61] = (cx - 24.0, float(lip_cy))
    landmarks[291] = (cx + 24.0, float(lip_cy))
    lip_color = (min(255, skin_rgb[0] + 4), max(0, skin_rgb[1] - 18), max(0, skin_rgb[2] - 12))
    cv2.ellipse(canvas, (cx, lip_cy), (24, 8), 0, 0, 360, lip_color, -1)

    if stubble:
        # Realistic dark textured beard/mustache bristle zone on chin & upper lip
        beard_pts = np.rint(
            landmarks[[172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 291, 17, 61]]
        ).astype(np.int32)
        bmask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillConvexPoly(bmask, cv2.convexHull(beard_pts), 255)
        cv2.ellipse(bmask, (cx, lip_cy), (28, 11), 0, 0, 360, 0, -1)
        bristle = rng.normal(-78.0, 24.0, (size, size, 1)).astype(np.float32)
        canvas[bmask > 0] = np.clip(canvas[bmask > 0] + bristle[bmask > 0], 18.0, 255.0)

    if oil_spot_rgb is not None:
        # Forehead greasy specular hotspot
        spot_y = int(face_top + face_h * 0.22)
        cv2.circle(canvas, (cx, spot_y), 14, oil_spot_rgb, -1)
        # Soft feather transition
        blur_patch = cv2.GaussianBlur(canvas, (0, 0), 3.0)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        w_spot = np.exp(-((xx - cx) ** 2 + (yy - spot_y) ** 2) / (2 * 14.0**2))
        canvas = canvas * (1.0 - 0.5 * w_spot[:, :, None]) + blur_patch * (0.5 * w_spot[:, :, None])

    noise = rng.normal(0.0, 1.4, (size, size, 1)).astype(np.float32)
    image = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    return image, face


# ---- M3-A1 Tests ----


def test_face_restore_occlusion_shield_protects_eyeglass_frame_and_hair() -> None:
    image, face = _make_face(360, seed=410)
    h, w = image.shape[:2]
    # Add crisp high-contrast eyeglass rim across mid-face and dark bangs on upper forehead
    eyeglass_frame = np.zeros((h, w), dtype=np.float32)
    hair_map = np.zeros((h, w), dtype=np.float32)
    cx, cy = 180, int(360 * 0.52)
    eyeglass_frame[cy - 22 : cy - 16, cx - 55 : cx + 55] = 1.0
    hair_map[cy - 85 : cy - 55, cx - 60 : cx + 60] = 1.0
    image[eyeglass_frame > 0.5] = (20, 22, 24)
    image[hair_map > 0.5] = (32, 24, 22)

    z = np.zeros((h, w), dtype=np.float32)
    parsing = FaceParsingMaps(
        classes_19=np.zeros((h, w), dtype=np.uint8),
        skin=(face.skin_mask > 0).astype(np.float32),
        eyeglass_region=eyeglass_frame.copy(),
        eyeglass_frame=eyeglass_frame,
        hair=hair_map,
        makeup_protect=z,
        lips_and_brows=z,
        earrings=z,
        neck=z,
        neck_jewelry=z,
        clothing=z,
        hat=z,
        model_id="test-stub",
    )
    settings = RestoreSettings(face_restore_enabled=True, face_restore_strength=90.0, face_restore_fidelity=0.70)

    out_unprotected, _ = apply_face_restore(image, settings, [face], parsed_by_face=None)
    out_protected, _ = apply_face_restore(
        image, settings, [face], parsed_by_face={0: ((0, 0, w, h), parsing)}
    )
    # Protected pixels on eyeglass rim & bangs stay far closer to untouched original
    rim_sel = eyeglass_frame > 0.5
    diff_unprot = float(np.abs(out_unprotected[rim_sel].astype(np.float32) - image[rim_sel].astype(np.float32)).mean())
    diff_prot = float(np.abs(out_protected[rim_sel].astype(np.float32) - image[rim_sel].astype(np.float32)).mean())
    assert diff_prot <= diff_unprot * 0.35 + 0.5


def test_displacement_mask_sync_warps_faces_and_subject_matte() -> None:
    _, face = _make_face(200, seed=411)
    matte = np.zeros((200, 200), dtype=np.float32)
    matte[60:140, 70:130] = 1.0
    # Shift everything right by +10 px (inverse dx = -10)
    dx = np.full((200, 200), -10.0, dtype=np.float32)
    dy = np.zeros((200, 200), dtype=np.float32)
    aff = np.ones((200, 200), dtype=np.float32)
    patch = DisplacementPatch(bounds=(0, 0, 200, 200), dx=dx, dy=dy, affected=aff)

    warped_matte = warp_mask_by_displacement(matte, patch)
    assert warped_matte.dtype == np.float32
    assert float(warped_matte.min()) >= 0.0 and float(warped_matte.max()) <= 1.0
    assert float(warped_matte[100, 135]) > 0.9  # shifted from x=125 to x=135
    assert float(warped_matte[100, 72]) < 0.1   # vacated left strip

    warped_faces = warp_analyzed_faces([face], patch)
    orig_xs = np.where(face.skin_mask > 128)[1]
    warp_xs = np.where(warped_faces[0].skin_mask > 128)[1]
    assert float(warp_xs.mean()) - float(orig_xs.mean()) > 9.0
    assert warped_faces[0].bounds[0] >= face.bounds[0] + 6


# ---- M3-A2 Tests ----


def test_large_group_capacity_raised_beyond_five() -> None:
    assert MediaPipeFaceAnalyzer().max_faces >= 16
    assert MediaPipeBodyAnalyzer().max_poses >= 12


def test_demographics_protects_child_and_male_stubble_while_honoring_manual_overrides() -> None:
    child_img, child_face = _make_face(360, child_proportions=True, seed=420)
    male_img, male_face = _make_face(360, child_proportions=False, stubble=True, seed=421)

    child_demo = estimate_face_demographics(child_img, child_face)
    assert child_demo.age_group == "child"
    assert not child_demo.has_facial_hair

    male_demo = estimate_face_demographics(male_img, male_face)
    assert male_demo.age_group == "adult"
    assert male_demo.gender_hint == "male"
    assert male_demo.has_facial_hair
    assert male_demo.facial_hair_mask is not None and float(male_demo.facial_hair_mask.max()) > 0.3

    commercial = RetouchStrengths(
        skin_smoothing=0.42,
        skin_whitening=0.52,
        lipstick=0.45,
        blush=0.25,
        aegyo_sal=0.22,
        jaw_slim=0.35,
        allow_face_reshape=True,
        auto_subject_adaptation=True,
    )
    # Child adaptation blocks makeup & reshape and caps smoothing
    child_adapted = adapt_strengths_for_demographics(commercial, child_demo)
    assert child_adapted.lipstick == 0.0
    assert child_adapted.blush == 0.0
    assert child_adapted.aegyo_sal == 0.0
    assert child_adapted.allow_face_reshape is False
    assert child_adapted.skin_smoothing <= 0.20

    # Male adaptation strips feminine makeup & tones down slimming, BUT respects explicit user overrides
    male_adapted = adapt_strengths_for_demographics(
        commercial, male_demo, explicit_override_keys={"jaw_slim"}
    )
    assert male_adapted.lipstick == 0.0
    assert male_adapted.blush == 0.0
    assert male_adapted.aegyo_sal == 0.0
    assert male_adapted.jaw_slim == 0.35  # explicit override untouched!
    assert male_adapted.skin_smoothing <= 0.24

    # Disabled toggle is strict no-op
    off = commercial.model_copy(update={"auto_subject_adaptation": False})
    assert adapt_strengths_for_demographics(off, child_demo) == off


# ---- M3-A3 Tests ----


def test_body_waist_slim_locks_straight_background_railing_without_bending() -> None:
    h, w = 480, 320
    image = np.full((h, w, 3), (45, 58, 72), dtype=np.uint8)
    # Paint crisp straight vertical architectural railings close to left & right of waist (x=104..107 and x=212..215)
    image[:, 104:108] = (235, 228, 210)
    image[:, 212:216] = (235, 228, 210)

    # Person torso strictly between x=122..198 (gap of ~14px to railings — well inside old 0.12*shoulder apron!)
    seg = np.zeros((h, w), dtype=np.float32)
    cv2.rectangle(seg, (122, 100), (198, 340), 1.0, -1)
    cv2.circle(seg, (160, 70), 26, 1.0, -1)
    image[seg > 0.5] = (188, 128, 118)

    landmarks = np.zeros((33, 3), dtype=np.float32)
    landmarks[0] = (160, 70, 1.0)
    landmarks[11] = (122, 120, 1.0)
    landmarks[12] = (198, 120, 1.0)
    landmarks[23] = (128, 260, 1.0)
    landmarks[24] = (192, 260, 1.0)
    pose = BodyPose(landmarks=landmarks, segmentation=seg, bounds=(122, 44, 198, 340))

    edited = apply_body_geometry(
        image, pose, RetouchStrengths(waist_slim=1.0, allow_body_reshape=True)
    )
    # Waist actually slimmed inside torso row y=210
    before_waist_px = int(np.count_nonzero(image[210, 118:202, 0] > 150))
    after_waist_px = int(np.count_nonzero(edited[210, 118:202, 0] > 150))
    assert 0 < after_waist_px < before_waist_px - 4

    # Straight background railings outside subject remained 100% locked with ZERO bending!
    np.testing.assert_array_equal(edited[:, 104:108], image[:, 104:108])
    np.testing.assert_array_equal(edited[:, 212:216], image[:, 212:216])


def test_deep_skin_shine_blush_and_multi_ethnic_group_protection() -> None:
    # Deep brown skin (L* ~ 34) with greasy specular oil highlight (L* ~ 60) on forehead
    deep_img, deep_face = _make_face(
        360, skin_rgb=(98, 66, 52), oil_spot_rgb=(172, 148, 138), seed=430
    )
    fw = float(deep_face.bounds[2] - deep_face.bounds[0])
    cx = 180
    spot_y = int(deep_face.bounds[1] + (deep_face.bounds[3] - deep_face.bounds[1]) * 0.22)

    matte_out = remove_facial_shine(
        deep_img, deep_face.skin_mask, deep_face.landmarks, strength=0.85
    )
    lab_in = rgb_to_lab(deep_img)
    lab_out = rgb_to_lab(matte_out)
    before_peak = float(lab_in[spot_y - 4 : spot_y + 5, cx - 4 : cx + 5, 0].mean())
    after_peak = float(lab_out[spot_y - 4 : spot_y + 5, cx - 4 : cx + 5, 0].mean())
    assert after_peak < before_peak - 3.0

    # Blush remains visibly active on deep brown skin (not killed by fair-skin luma floor)
    blush_out = apply_manual_makeup(
        deep_img,
        deep_face.landmarks,
        deep_face.skin_mask,
        RetouchStrengths(blush=0.85, blush_shade="rose"),
        face_width=fw,
    )
    lab_blush = rgb_to_lab(blush_out)
    # Check cheek apple region directly (blush covers cheeks, not whole forehead/chin)
    cy = int(360 * 0.52)
    cheek_patch = (slice(cy - 10, cy + 20), slice(cx - 55, cx - 25))
    assert float(lab_blush[cheek_patch][:, :, 1].mean()) > float(lab_in[cheek_patch][:, :, 1].mean()) + 1.2

    # Multi-ethnic diverse group portrait must NOT compute a collaborative target that whitewashes deep skin
    fair = SkinToneMetrics(l_med=76.0, a_med=11.0, b_med=12.0, ita_deg=65.0)
    deep = SkinToneMetrics(l_med=48.0, a_med=14.0, b_med=19.0, ita_deg=-6.0)
    tan = SkinToneMetrics(l_med=61.0, a_med=13.0, b_med=18.0, ita_deg=31.0)
    assert compute_group_skin_tone_target([fair, deep]) is None
    assert compute_group_skin_tone_target([fair, tan]) is None
    # Same-complexion backlit pair still gets collaborative fill
    backlit_fair = SkinToneMetrics(l_med=67.0, a_med=12.0, b_med=15.0, ita_deg=48.5)
    target = compute_group_skin_tone_target([fair, backlit_fair])
    assert target is not None and 70.0 <= target <= 77.2


def test_colored_gold_eyeglass_frame_detected_by_face_parsing() -> None:
    size = 256
    crop = np.full((size, size, 3), (206, 168, 148), dtype=np.uint8)
    # Draw slender bright gold-metallic rim around eye lens box (high yellow chroma, NOT black!)
    cv2.rectangle(crop, (56, 86), (118, 138), (236, 196, 54), 3)
    cv2.rectangle(crop, (138, 86), (200, 138), (236, 196, 54), 3)
    cv2.line(crop, (118, 108), (138, 108), (236, 196, 54), 3)

    # Synthetic 19-class celeba_segformer logits: class 1=skin everywhere, class 3=eye_g inside & along lens boxes
    logits = np.full((19, 64, 64), -6.0, dtype=np.float32)
    logits[1, :, :] = 4.0  # skin
    # Map [56..118, 86..138] & [138..200, 86..138] -> /4 in 64x64 logits
    logits[3, 21:35, 14:30] = 6.0  # eye_g left lens
    logits[3, 21:35, 34:50] = 6.0  # eye_g right lens
    logits[3, 26:29, 29:35] = 6.0  # bridge

    parsed = _build_face_parsing_maps(crop, logits, scheme="celeba_segformer", model_id="test-segformer")
    # Bright gold rim must be detected along the lens boundary!
    gold_rim_prob = float(parsed.eyeglass_frame[85:89, 70:105].max())
    assert gold_rim_prob > 0.35
    # Interior skin inside lens must remain unmasked
    lens_interior_prob = float(parsed.eyeglass_frame[105:120, 75:100].max())
    assert lens_interior_prob < 0.08
