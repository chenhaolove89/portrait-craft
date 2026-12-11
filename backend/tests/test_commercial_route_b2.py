"""Unit tests for Route B-2 commercial capabilities:
1) AI hair-part scalp filling & silky hair shine (with hairpin clip protection & zero no-op)
2) Crown hair volume lift in geometry.py (locking forehead & eyebrows)
3) Studio backdrop cleanup (cleans studio scuffs/creases while sparing complex outdoor architecture)
4) Precision background replacement (solid & studio_gradient) with foreground color decontamination & ROI parity
"""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
)

from portrait_craft.ai_runtime.vision import FaceParsingMaps
from portrait_craft.core.edit_settings import BackdropSettings, EditSettings
from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.adjustments import apply_adjustments_float
from portrait_craft.retouch.backdrop import apply_backdrop_refinement
from portrait_craft.retouch.face import FACE_OVAL, LandmarkSkinMaskBuilder
from portrait_craft.retouch.geometry import apply_face_reshape
from portrait_craft.retouch.hair import refine_hair
from portrait_craft.retouch.tonal_math import rgb_to_lab


def _portrait_with_crown(size: int = 440, seed: int = 201) -> tuple[np.ndarray, np.ndarray, FaceParsingMaps]:
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size, 3), (220, 224, 228), dtype=np.float32)
    cx, cy = size // 2, int(size * 0.54)
    rx, ry = int(size * 0.22), int(size * 0.26)

    # Dark chestnut hair mass covering upper crown and sides
    hair_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(hair_mask, (cx, cy - int(ry * 0.28)), (int(rx * 1.24), int(ry * 1.18)), 0, 0, 360, 255, -1)
    canvas[hair_mask > 0] = (54, 40, 34)
    # Natural glossy angel-ring highlight band across mid crown hair
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    ring = np.exp(-((yy - (cy - ry * 0.95)) ** 2) / (2 * 9.0**2)) * (hair_mask > 0)
    canvas += (ring * 34.0)[:, :, None]

    # Exposed pale skin scalp part slit right down center of top crown
    part_y0, part_y1 = cy - int(ry * 1.32), cy - int(ry * 0.88)
    cv2.rectangle(canvas, (cx - 4, part_y0), (cx + 4, part_y1), (210, 170, 150), -1)

    # Crisp white decorative hairpin clip on side of hair (must remain bright and untouched)
    clip_x, clip_y = cx - int(rx * 0.88), cy - int(ry * 0.65)
    cv2.rectangle(canvas, (clip_x - 8, clip_y - 4), (clip_x + 8, clip_y + 4), (245, 245, 248), -1)

    # Face oval
    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, (214, 170, 148), -1)
    noise = rng.normal(0.0, 2.0, (size, size, 1)).astype(np.float32)
    image = np.clip(canvas + noise, 0, 255).astype(np.uint8)

    landmarks = np.full((478, 2), (float(cx), float(cy)), dtype=np.float32)
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    for idx, angle in zip(FACE_OVAL, angles, strict=True):
        landmarks[idx] = (cx + np.cos(angle) * rx, cy + np.sin(angle) * ry)

    for conn, ex, ey in (
        (FACEMESH_RIGHT_EYE, cx - int(rx * 0.42), cy - int(ry * 0.14)),
        (FACEMESH_LEFT_EYE, cx + int(rx * 0.42), cy - int(ry * 0.14)),
    ):
        pts = sorted({i for e in conn for i in e})
        e_ang = np.linspace(0, 2 * np.pi, len(pts), endpoint=False)
        for i, a in zip(pts, e_ang, strict=True):
            landmarks[i] = (ex + np.cos(a) * 16.0, ey + np.sin(a) * 7.0)
        cv2.ellipse(image, (ex, ey), (16, 7), 0, 0, 360, (44, 34, 30), -1)

    lip_pts = sorted({i for e in FACEMESH_LIPS for i in e})
    l_ang = np.linspace(0, 2 * np.pi, len(lip_pts), endpoint=False)
    for i, a in zip(lip_pts, l_ang, strict=True):
        landmarks[i] = (cx + np.cos(a) * 24.0, cy + int(ry * 0.42) + np.sin(a) * 9.0)

    z = np.zeros((size, size), dtype=np.float32)
    hair_prob = (hair_mask > 0).astype(np.float32)
    face_oval = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(face_oval, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    hair_prob[face_oval > 0] = 0.0
    parsing = FaceParsingMaps(
        classes_19=np.zeros((size, size), dtype=np.uint8),
        skin=(face_oval > 0).astype(np.float32),
        eyeglass_region=z.copy(),
        eyeglass_frame=z.copy(),
        hair=hair_prob,
        makeup_protect=z.copy(),
        lips_and_brows=z.copy(),
        earrings=z.copy(),
        neck=z.copy(),
        neck_jewelry=z.copy(),
        clothing=z.copy(),
        hat=z.copy(),
        model_id="test-stub",
    )
    return image, landmarks, parsing


def test_hair_part_fill_and_shine_refine_crown_while_protecting_hairpins() -> None:
    image, landmarks, parsing = _portrait_with_crown(440, seed=205)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    cx, cy = 220, int(440 * 0.54)
    rx, ry = int(440 * 0.22), int(440 * 0.26)
    part_y = cy - int(ry * 1.12)
    clip_x, clip_y = cx - int(rx * 0.88), cy - int(ry * 0.65)

    # Zero slider is strict no-op
    np.testing.assert_array_equal(
        refine_hair(image, landmarks, face.skin_mask, part_fill_strength=0.0, shine_strength=0.0, face_parsing=parsing),
        image,
    )

    filled = refine_hair(
        image, landmarks, face.skin_mask, part_fill_strength=0.85, shine_strength=0.55, face_parsing=parsing,
    )
    lab_in = rgb_to_lab(image)
    lab_out = rgb_to_lab(filled)

    # Bright pale scalp part slit must darken substantially toward surrounding chestnut hair
    assert float(lab_out[part_y, cx, 0]) < float(lab_in[part_y, cx, 0]) - 12.0
    # Bright decorative hairpin clip must remain bright and intact
    assert float(lab_out[clip_y, clip_x, 0]) > 92.0


def test_hair_part_fill_never_darkens_exposed_upper_forehead_above_face_oval() -> None:
    """Regression: commercial_portrait hair_part_fill must never cast a dark hairline halo on parted foreheads."""
    h, w = 520, 520
    img = np.full((h, w, 3), (225, 228, 232), dtype=np.uint8)
    cx, cy, rx, ry = 260, 290, 96, 122
    cv2.ellipse(img, (cx, cy - 24), (rx + 42, ry + 54), 0, 0, 360, (22, 20, 20), -1)

    # Exposed parted upper forehead extending naturally above MediaPipe FACE_OVAL landmark 10
    forehead_poly = np.array([
        [cx - 72, cy - ry + 24],
        [cx - 48, cy - ry - 8],
        [cx - 12, cy - ry - 26],
        [cx,      cy - ry - 34],
        [cx + 12, cy - ry - 26],
        [cx + 48, cy - ry - 8],
        [cx + 72, cy - ry + 24],
    ], dtype=np.int32)
    skin_layer = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(skin_layer, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    cv2.fillPoly(skin_layer, [forehead_poly], 255)
    alpha = cv2.GaussianBlur(skin_layer.astype(np.float32) / 255.0, (0, 0), 2.2)[..., None]
    skin_rgb = np.full((h, w, 3), (228, 194, 176), dtype=np.float32)
    img = np.clip(img.astype(np.float32) * (1.0 - alpha) + skin_rgb * alpha, 0, 255).astype(np.uint8)

    # Also add a real narrow enclosed scalp parting slit high on the crown (must still be fillable)
    slit_y0, slit_y1 = cy - ry - 58, cy - ry - 44
    cv2.rectangle(img, (cx - 3, slit_y0), (cx + 3, slit_y1), (212, 176, 158), -1)

    lm = np.zeros((468, 2), dtype=np.float32)
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    for idx, angle in zip(FACE_OVAL, angles, strict=True):
        lm[idx] = (cx + np.cos(angle) * rx, cy + np.sin(angle) * ry)
    lm[10] = (cx, cy - ry)
    lm[152] = (cx, cy + ry)
    lm[234] = (cx - rx, cy)
    lm[454] = (cx + rx, cy)
    face = LandmarkSkinMaskBuilder().build(img.shape, lm)

    out = refine_hair(
        img,
        lm,
        face.skin_mask,
        part_fill_strength=0.65,
        shine_strength=0.20,
        face_parsing=None,
    )
    lab_in = rgb_to_lab(img)
    lab_out = rgb_to_lab(out)
    diff_l = lab_out[:, :, 0] - lab_in[:, :, 0]

    oval_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(oval_u8, [np.rint(lm[list(FACE_OVAL)]).astype(np.int32)], 255)
    upper_fh = (alpha[:, :, 0] > 0.72) & (oval_u8 == 0)
    assert int(np.count_nonzero(upper_fh)) > 500
    assert float(diff_l[upper_fh].min()) > -1.5
    assert abs(float(diff_l[upper_fh].mean())) < 0.3
    # Meanwhile, the real narrow enclosed crown parting slit is still darkened cleanly
    slit_cy = (slit_y0 + slit_y1) // 2
    assert float(lab_out[slit_cy, cx, 0]) < float(lab_in[slit_cy, cx, 0]) - 8.0


def test_hair_volume_lifts_crown_without_distorting_eyes_or_forehead() -> None:
    image, landmarks, _ = _portrait_with_crown(440, seed=209)
    # Mark forehead/eye region and crown border clearly
    warped = apply_face_reshape(
        image,
        landmarks,
        RetouchStrengths(allow_face_reshape=True, hair_volume=0.8),
    )
    # Eyes region must remain untouched
    eye_y = int(round(float(landmarks[33, 1])))
    np.testing.assert_array_equal(warped[eye_y - 10 : eye_y + 10, 120:320], image[eye_y - 10 : eye_y + 10, 120:320])
    # Top crown edge must show upward volume expansion (darker hair moved up into former background)
    top_y = int(round(float(landmarks[10, 1]))) - 60
    assert float(warped[top_y - 25 : top_y, 180:260].mean()) < float(image[top_y - 25 : top_y, 180:260].mean()) - 1.5


def test_studio_backdrop_cleanup_removes_scuffs_while_sparing_complex_outdoor_scenes() -> None:
    h, w = 260, 260
    # 1) Smooth studio gray backdrop with visible dark floor scuff blotch
    studio = np.full((h, w, 3), 0.78, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    scuff = np.exp(-((xx - 55.0) ** 2 + (yy - 180.0) ** 2) / (2 * 10.0**2))
    studio -= (scuff * 0.14)[:, :, None]
    matte = np.zeros((h, w), dtype=np.float32)
    cv2.circle(matte, (170, 130), 48, 1.0, -1)

    cleaned = apply_backdrop_refinement(studio, matte, BackdropSettings(cleanup_strength=0.9))
    # Scuff patch must be substantially evened out while subject center stays bit-exact untouched
    assert float(np.std(cleaned[155:205, 30:80])) < float(np.std(studio[155:205, 30:80])) * 0.50
    np.testing.assert_allclose(cleaned[110:150, 150:190], studio[110:150, 150:190], atol=1e-4)

    # 2) High-contrast checkerboard outdoor architecture must be spared by uniformity gate
    outdoor = np.full((h, w, 3), 0.25, dtype=np.float32)
    for r in range(0, h, 16):
        for c in range(0, w, 16):
            if ((r // 16) + (c // 16)) % 2 == 0:
                outdoor[r : r + 16, c : c + 16] = 0.85
    out_cleaned = apply_backdrop_refinement(outdoor, matte, BackdropSettings(cleanup_strength=0.9))
    assert float(np.mean(np.abs(out_cleaned - outdoor))) < 0.02


def test_backdrop_replacement_decontaminates_green_fringe_and_matches_roi() -> None:
    h, w = 240, 240
    # Simulate green-screen portrait: dark brown subject (0.28, 0.20, 0.16) over green bg (0.10, 0.85, 0.20)
    fg = np.array([0.28, 0.20, 0.16], dtype=np.float32)
    bg_green = np.array([0.10, 0.85, 0.20], dtype=np.float32)
    matte = np.zeros((h, w), dtype=np.float32)
    cv2.circle(matte, (120, 120), 56, 1.0, -1)
    matte = cv2.GaussianBlur(matte, (0, 0), 3.5)
    composite = fg[None, None, :] * matte[:, :, None] + bg_green[None, None, :] * (1.0 - matte[:, :, None])

    settings_no_dec = BackdropSettings(
        replace_mode="solid", replace_color="#E8E4DF", decontaminate_edges=0.0, edge_match_strength=0.0,
    )
    settings_dec = BackdropSettings(
        replace_mode="solid", replace_color="#E8E4DF", decontaminate_edges=0.95, edge_match_strength=0.0,
    )
    out_raw = apply_backdrop_refinement(composite, matte, settings_no_dec)
    out_dec = apply_backdrop_refinement(composite, matte, settings_dec)

    # Along semi-transparent fringe (0.25 < alpha < 0.70), green excess (G - R) must drop sharply
    fringe = (matte > 0.25) & (matte < 0.70)
    green_excess_raw = float(np.mean(out_raw[fringe, 1] - out_raw[fringe, 0]))
    green_excess_dec = float(np.mean(out_dec[fringe, 1] - out_dec[fringe, 0]))
    assert green_excess_dec < green_excess_raw - 0.05

    # Studio gradient replacement via apply_adjustments_float preserves exact ROI parity
    grad_settings = EditSettings(
        backdrop=BackdropSettings(replace_mode="studio_gradient", replace_color="#D8DCE2", gradient_edge_darken=0.5),
    )

    def _matte_fn(img: np.ndarray) -> np.ndarray:
        return matte if img.shape[:2] == (h, w) else matte[60:180, 60:180]

    full_out = apply_adjustments_float(composite, grad_settings, _matte_fn)
    roi_out = apply_adjustments_float(
        composite[60:180, 60:180],
        grad_settings,
        _matte_fn,
        reference_size=(w, h),
        origin=(60, 60),
    )
    # Interior of ROI matches full-frame studio gradient seamlessly
    assert float(np.max(np.abs(roi_out[16:-16, 16:-16] - full_out[76:164, 76:164]))) < 0.015
