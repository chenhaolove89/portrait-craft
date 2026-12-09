"""Route F tests: studio backdrop edge extension, white-hair/root touchup, lip-flake repair & hand beautify."""

from __future__ import annotations

import cv2
import numpy as np

from portrait_craft.core.edit_settings import BackdropSettings
from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.backdrop import apply_backdrop_refinement
from portrait_craft.retouch.body import apply_body_retouch
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace
from portrait_craft.retouch.hair import refine_hair
from portrait_craft.retouch.makeup import _INNER_LIP_RING, _OUTER_LIP_RING, apply_manual_makeup
from portrait_craft.retouch.pose import BodyPose
from portrait_craft.retouch.tonal_math import rgb_to_lab


def _make_synthetic_face(h: int, w: int, cx: float, cy: float, fw: float = 160.0) -> AnalyzedFace:
    """Create a realistic 478-point AnalyzedFace with oval, forehead, and outer/inner lip rings."""
    lm = np.full((478, 2), [cx, cy], dtype=np.float32)

    # Distribute FACE_OVAL evenly around an ellipse
    oval_ids = list(FACE_OVAL)
    rx, ry = fw * 0.50, fw * 0.62
    for idx, pt_id in enumerate(oval_ids):
        theta = -0.5 * np.pi + 2.0 * np.pi * (idx / len(oval_ids))
        lm[pt_id] = [cx + np.cos(theta) * rx, cy + np.sin(theta) * ry]
    # Key landmarks for face_axes & crown band
    lm[10] = [cx, cy - ry]          # forehead top
    lm[152] = [cx, cy + ry]         # chin bottom
    lm[234] = [cx - rx, cy]         # left cheek
    lm[454] = [cx + rx, cy]         # right cheek
    lm[33] = [cx - fw * 0.25, cy - fw * 0.12]
    lm[263] = [cx + fw * 0.25, cy - fw * 0.12]
    lm[4] = [cx, cy + fw * 0.05]

    # Outer and inner lip rings centered below nose
    lip_cx, lip_cy = cx, cy + fw * 0.30
    lip_rx, lip_ry = fw * 0.24, fw * 0.11
    outer_ids = list(_OUTER_LIP_RING)
    for idx, pt_id in enumerate(outer_ids):
        theta = np.pi + 2.0 * np.pi * (idx / len(outer_ids))
        lm[pt_id] = [lip_cx + np.cos(theta) * lip_rx, lip_cy + np.sin(theta) * lip_ry]
    inner_ids = list(_INNER_LIP_RING)
    for idx, pt_id in enumerate(inner_ids):
        theta = np.pi + 2.0 * np.pi * (idx / len(inner_ids))
        lm[pt_id] = [lip_cx + np.cos(theta) * (lip_rx * 0.45), lip_cy + np.sin(theta) * (lip_ry * 0.16)]

    skin_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(skin_mask, (round(cx), round(cy)), (round(rx), round(ry)), 0, 0, 360, 255, -1)
    bounds = (
        max(0, round(cx - rx)),
        max(0, round(cy - ry)),
        min(w, round(cx + rx)),
        min(h, round(cy + ry)),
    )
    return AnalyzedFace(landmarks=lm, skin_mask=skin_mask, bounds=bounds)


def test_backdrop_edge_extend_fills_corner_clutter_preserving_light_gradient_and_subject() -> None:
    h, w = 240, 320
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    # Studio warm-gray backdrop with real directional left-to-right light gradient
    grad = xx / float(w - 1)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 0.62 + 0.14 * grad
    img[:, :, 1] = 0.60 + 0.14 * grad
    img[:, :, 2] = 0.58 + 0.13 * grad

    # Peripheral studio clutter: black backdrop edge gap at top-left & dark stand leg at bottom-right
    img[0:32, 0:46] = (0.08, 0.08, 0.09)
    img[205:240, 272:320] = (0.12, 0.10, 0.10)

    # Center portrait subject silhouette (must remain 100% untouched)
    alpha = np.zeros((h, w), dtype=np.float32)
    subj_mask = (((xx - w * 0.5) / 52.0) ** 2 + ((yy - h * 0.55) / 80.0) ** 2) <= 1.0
    alpha[subj_mask] = 1.0
    img[subj_mask] = (0.82, 0.64, 0.54)

    out = apply_backdrop_refinement(
        img,
        alpha,
        BackdropSettings(edge_extend=0.92),
    )

    # 1) Subject pixels stay bit-exact
    np.testing.assert_allclose(out[subj_mask], img[subj_mask], atol=1e-6)

    # 2) Corner black clutter is lifted cleanly toward the local studio backdrop gradient
    tl_before = float(img[6:22, 6:28].mean())
    tl_after = float(out[6:22, 6:28].mean())
    br_before = float(img[214:234, 282:312].mean())
    br_after = float(out[214:234, 282:312].mean())
    assert tl_after > tl_before + 0.35
    assert br_after > br_before + 0.40
    # 3) Original left-to-right lighting gradient is preserved (right corner stays brighter than left corner!)
    assert br_after > tl_after + 0.04


def test_hair_white_hair_darken_and_dyed_root_touchup() -> None:
    h, w = 360, 320
    cx, cy, fw = 160.0, 210.0, 150.0
    face = _make_synthetic_face(h, w, cx, cy, fw=fw)

    # --- Part A: White/silver strands embedded inside dark black hair ---
    img_white = np.full((h, w, 3), (230, 232, 235), dtype=np.uint8)
    # Dark hair mass covering crown & sides around head
    cv2.ellipse(img_white, (round(cx), round(cy - 28)), (118, 128), 0, 0, 360, (36, 33, 31), -1)
    # Face skin
    img_white[face.skin_mask > 0] = (218, 178, 154)
    # Paint 3 narrow silver/white hairs (2px wide) across upper dark hair cleanly above forehead (y=117)
    strand_mask = np.zeros((h, w), dtype=bool)
    for y_pos in (88, 98, 108):
        cv2.line(img_white, (112, y_pos), (208, y_pos - 4), (218, 218, 220), 2)
        cv2.line(strand_mask.view(np.uint8), (112, y_pos), (208, y_pos - 4), 1, 2)

    out_white = refine_hair(
        img_white,
        face.landmarks,
        face.skin_mask,
        white_hair_darken_strength=0.9,
    )
    lab_before = rgb_to_lab(img_white)
    lab_after = rgb_to_lab(out_white)
    assert float(lab_after[:, :, 0][strand_mask].mean()) < float(lab_before[:, :, 0][strand_mask].mean()) - 12.0
    # Face oval skin remains untouched
    np.testing.assert_array_equal(out_white[face.skin_mask > 200], img_white[face.skin_mask > 200])

    # --- Part B: Dyed chestnut-brown hair with dark achromatic regrowth at crown roots ---
    img_root = np.full((h, w, 3), (232, 232, 232), dtype=np.uint8)
    # Main dyed warm chestnut hair
    cv2.ellipse(img_root, (round(cx), round(cy - 26)), (120, 130), 0, 0, 360, (132, 82, 52), -1)
    # Dark neutral black regrowth band right at crown above forehead (y=88..116)
    root_region = np.zeros((h, w), dtype=bool)
    root_region[92:114, 132:188] = True
    img_root[root_region] = (34, 33, 33)
    img_root[face.skin_mask > 0] = (218, 178, 154)

    out_root = refine_hair(
        img_root,
        face.landmarks,
        face.skin_mask,
        root_touchup_strength=0.9,
    )
    r_lab_before = rgb_to_lab(img_root)
    r_lab_after = rgb_to_lab(out_root)
    chroma_before = float(np.hypot(r_lab_before[:, :, 1][root_region], r_lab_before[:, :, 2][root_region]).mean())
    chroma_after = float(np.hypot(r_lab_after[:, :, 1][root_region], r_lab_after[:, :, 2][root_region]).mean())
    assert chroma_after > chroma_before + 6.0
    assert float(r_lab_after[:, :, 0][root_region].mean()) > float(r_lab_before[:, :, 0][root_region].mean()) + 4.0


def test_lip_wrinkle_smooth_heals_vertical_creases_and_dry_flakes_preserving_border() -> None:
    h, w = 320, 320
    face = _make_synthetic_face(h, w, 160.0, 150.0, fw=180.0)
    img = np.full((h, w, 3), (218, 176, 152), dtype=np.uint8)

    # Fill healthy rosy lip body
    outer_pts = np.rint(face.landmarks[list(_OUTER_LIP_RING)]).astype(np.int32)
    cv2.fillPoly(img, [outer_pts], (188, 96, 102))

    # Draw deep vertical dark lip creases & pale dry whitish flakes inside the lower lip belly
    lip_cx, lip_cy = 160, round(150.0 + 180.0 * 0.30)
    crease_mask = np.zeros((h, w), dtype=bool)
    for dx in (-16, -6, 6, 16):
        cv2.line(img, (lip_cx + dx, lip_cy - 10), (lip_cx + dx, lip_cy + 12), (96, 46, 52), 2)
        cv2.line(crease_mask.view(np.uint8), (lip_cx + dx, lip_cy - 10), (lip_cx + dx, lip_cy + 12), 1, 2)
    flake_mask = np.zeros((h, w), dtype=bool)
    cv2.circle(img, (lip_cx - 10, lip_cy + 5), 3, (206, 194, 194), -1)
    cv2.circle(flake_mask.view(np.uint8), (lip_cx - 10, lip_cy + 5), 3, 1, -1)

    out = apply_manual_makeup(
        img,
        face.landmarks,
        face.skin_mask,
        RetouchStrengths(lip_wrinkle_smooth=0.9),
        face_width=180.0,
    )
    lab_b = rgb_to_lab(img)
    lab_a = rgb_to_lab(out)
    # Dark creases brighten significantly
    assert float(lab_a[:, :, 0][crease_mask].mean()) > float(lab_b[:, :, 0][crease_mask].mean()) + 4.0
    # Desaturated pale flake regains healthy rosy lip redness (a*)
    assert float(lab_a[:, :, 1][flake_mask].mean()) > float(lab_b[:, :, 1][flake_mask].mean()) + 5.0
    # Cheek skin far outside lip border stays bit-exact
    np.testing.assert_array_equal(out[60:90, 90:130], img[60:90, 90:130])


def test_hand_beautify_softens_knuckles_and_aligns_hand_tone_to_face_sparing_face_and_ring() -> None:
    h, w = 360, 320
    face = _make_synthetic_face(h, w, 160.0, 110.0, fw=120.0)
    img = np.full((h, w, 3), (230, 232, 235), dtype=np.uint8)
    # Bright fair warm face skin
    img[face.skin_mask > 0] = (226, 188, 164)

    # Darker, redder hand resting near bottom-left with dark knuckle creases + bright metallic ring
    hand_mask = np.zeros((h, w), dtype=bool)
    cv2.ellipse(hand_mask.view(np.uint8), (110, 250), (36, 48), 0, 0, 360, 1, -1)
    img[hand_mask] = (176, 122, 108)
    knuckle_mask = np.zeros((h, w), dtype=bool)
    for ky in (232, 246, 260):
        cv2.line(img, (86, ky), (134, ky), (124, 78, 70), 2)
        cv2.line(knuckle_mask.view(np.uint8), (86, ky), (134, ky), 1, 2)
    # Bright diamond/metallic ring on finger
    ring_mask = np.zeros((h, w), dtype=bool)
    cv2.circle(img, (112, 222), 5, (252, 252, 254), -1)
    cv2.circle(ring_mask.view(np.uint8), (112, 222), 4, 1, -1)

    # Synthetic 33-point BodyPose with shoulders and visible left wrist/fingers over the hand
    pose_lm = np.zeros((33, 3), dtype=np.float32)
    pose_lm[11] = [105.0, 210.0, 0.95]
    pose_lm[12] = [215.0, 210.0, 0.95]
    pose_lm[15] = [110.0, 285.0, 0.95]  # left wrist
    pose_lm[17] = [94.0, 244.0, 0.90]   # pinky
    pose_lm[19] = [110.0, 238.0, 0.90]  # index
    pose_lm[21] = [126.0, 252.0, 0.90]  # thumb
    seg = np.zeros((h, w), dtype=np.float32)
    seg[face.skin_mask > 0] = 1.0
    seg[hand_mask] = 1.0
    pose = BodyPose(landmarks=pose_lm, segmentation=seg, bounds=(60, 40, 240, 320))

    res = apply_body_retouch(
        img,
        [pose],
        {0: 0},
        [face],
        RetouchStrengths(hand_beautify=0.88),
        {},
        geometry_allowed=False,
        skin_allowed=True,
    )
    assert res.skin_poses == 1

    lab_b = rgb_to_lab(img)
    lab_a = rgb_to_lab(res.image)
    plain_hand = hand_mask & (~knuckle_mask) & (~ring_mask)
    # Hand skin brightens toward fair face tone & redness (a*) calms down
    assert float(lab_a[:, :, 0][plain_hand].mean()) > float(lab_b[:, :, 0][plain_hand].mean()) + 2.5
    assert float(lab_a[:, :, 1][plain_hand].mean()) < float(lab_b[:, :, 1][plain_hand].mean()) - 1.0
    # Dark knuckle creases lift noticeably
    assert float(lab_a[:, :, 0][knuckle_mask].mean()) > float(lab_b[:, :, 0][knuckle_mask].mean()) + 4.0
    # Face pixels stay bit-exact untouched
    np.testing.assert_array_equal(res.image[face.skin_mask > 200], img[face.skin_mask > 200])
    # Bright diamond ring stays bright & crisp
    assert float(res.image[ring_mask].mean()) > 230.0
