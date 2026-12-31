"""Route B tests: commercial body sculpt, background-locked height, symmetry, oral/eye & 3-way blemish."""

from __future__ import annotations

import math

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LEFT_IRIS,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
    FACEMESH_RIGHT_IRIS,
)

from portrait_craft.core.edit_settings import CatchlightStyle
from portrait_craft.core.models import RetouchStrengths
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.body import apply_body_retouch
from portrait_craft.retouch.engine import LocalRetouchEngine, face_geometry_bounds
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace
from portrait_craft.retouch.face_symmetry import compute_3d_yaw_near_far_boost
from portrait_craft.retouch.facial_details import enhance_catchlights
from portrait_craft.retouch.geometry import accumulate_face_reshape_displacement
from portrait_craft.retouch.oral_and_eyes import refine_oral_details, remove_eye_redness
from portrait_craft.retouch.pose import BodyPose
from portrait_craft.retouch.skin import remove_blemishes
from portrait_craft.retouch.tonal_math import rgb_to_lab

_MOUTH_INNER: tuple[int, ...] = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
)


def _place_ellipse_ring(
    landmarks: np.ndarray,
    indices: list[int],
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    tilt_rad: float = 0.0,
) -> None:
    c, s = math.cos(tilt_rad), math.sin(tilt_rad)
    for idx_i, pt_idx in enumerate(indices):
        ang = 2.0 * math.pi * idx_i / max(1, len(indices))
        lx = math.cos(ang) * rx
        ly = math.sin(ang) * ry
        landmarks[pt_idx] = [cx + lx * c - ly * s, cy + lx * s + ly * c]


def _make_detailed_face_landmarks(
    h: int,
    w: int,
    *,
    tilt_deg: float = 0.0,
    right_eye_scale: float = 1.0,
    left_brow_lift: float = 0.0,
    mouth_open: bool = True,
) -> tuple[np.ndarray, AnalyzedFace]:
    cx, cy = w * 0.5, h * 0.50
    rx, ry = w * 0.24, h * 0.28
    tilt = math.radians(tilt_deg)
    c, s = math.cos(tilt), math.sin(tilt)

    def _rot(dx: float, dy: float) -> list[float]:
        return [cx + dx * c - dy * s, cy + dx * s + dy * c]

    landmarks = np.tile(np.array([[cx, cy]], dtype=np.float32), (478, 1))
    _place_ellipse_ring(landmarks, list(FACE_OVAL), cx, cy, rx, ry, tilt)
    landmarks[10] = _rot(0.0, -ry)
    landmarks[152] = _rot(0.0, ry)
    landmarks[234] = _rot(-rx, 0.0)
    landmarks[454] = _rot(rx, 0.0)
    landmarks[168] = _rot(0.0, -ry * 0.25)
    landmarks[1] = _rot(0.0, ry * 0.12)
    landmarks[2] = _rot(0.0, ry * 0.20)
    landmarks[98] = _rot(-rx * 0.16, ry * 0.18)
    landmarks[327] = _rot(rx * 0.16, ry * 0.18)

    # Eyes (image-left = FACEMESH_RIGHT_EYE + 468, image-right = FACEMESH_LEFT_EYE + 473)
    l_eye_c = _rot(-rx * 0.38, -ry * 0.18)
    r_eye_c = _rot(rx * 0.38, -ry * 0.18)
    ew = rx * 0.24
    eh = ry * 0.10
    _place_ellipse_ring(
        landmarks, sorted({i for e in FACEMESH_RIGHT_EYE for i in e}),
        l_eye_c[0], l_eye_c[1], ew, eh, tilt,
    )
    _place_ellipse_ring(
        landmarks, sorted({i for e in FACEMESH_LEFT_EYE for i in e}),
        r_eye_c[0], r_eye_c[1], ew * right_eye_scale, eh * right_eye_scale, tilt,
    )
    landmarks[468] = l_eye_c
    landmarks[473] = r_eye_c
    _place_ellipse_ring(
        landmarks, sorted({i for e in FACEMESH_RIGHT_IRIS for i in e}),
        l_eye_c[0], l_eye_c[1], eh * 0.72, eh * 0.72, tilt,
    )
    _place_ellipse_ring(
        landmarks, sorted({i for e in FACEMESH_LEFT_IRIS for i in e}),
        r_eye_c[0], r_eye_c[1], eh * 0.72 * right_eye_scale, eh * 0.72 * right_eye_scale, tilt,
    )

    # Eyebrows
    l_brow_c = _rot(-rx * 0.38, -ry * 0.38 - left_brow_lift)
    r_brow_c = _rot(rx * 0.38, -ry * 0.38)
    _place_ellipse_ring(
        landmarks, sorted({i for e in FACEMESH_RIGHT_EYEBROW for i in e}),
        l_brow_c[0], l_brow_c[1], ew * 1.15, eh * 0.35, tilt,
    )
    _place_ellipse_ring(
        landmarks, sorted({i for e in FACEMESH_LEFT_EYEBROW for i in e}),
        r_brow_c[0], r_brow_c[1], ew * 1.15, eh * 0.35, tilt,
    )

    # Mouth (outer lips & inner mouth ring)
    m_c = _rot(0.0, ry * 0.44)
    mw = rx * 0.44
    mh_outer = ry * (0.20 if mouth_open else 0.08)
    mh_inner = ry * (0.14 if mouth_open else 0.008)
    _place_ellipse_ring(
        landmarks, sorted({i for e in FACEMESH_LIPS for i in e}),
        m_c[0], m_c[1], mw, mh_outer, tilt,
    )
    _place_ellipse_ring(
        landmarks, list(_MOUTH_INNER),
        m_c[0], m_c[1], mw * 0.82, mh_inner, tilt,
    )
    landmarks[61] = _rot(-mw, ry * 0.44)
    landmarks[291] = _rot(mw, ry * 0.44)
    landmarks[17] = _rot(0.0, ry * 0.44 + mh_outer)

    oval_pts = np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)
    skin_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(skin_mask, cv2.convexHull(oval_pts), 255)
    bx, by, bw, bh = cv2.boundingRect(oval_pts)
    face = AnalyzedFace(landmarks=landmarks, skin_mask=skin_mask, bounds=(bx, by, bx + bw, by + bh))
    return landmarks, face


# ---------------------------------------------------------------------------
# 1. Three-way skin blemish classification (acne vs freckles vs protected moles)
# ---------------------------------------------------------------------------


def test_three_way_blemish_freckle_and_mole_classification() -> None:
    h, w = 260, 220
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    # Uniform warm skin canvas with subtle high-frequency pore texture
    pore = 2.0 * np.sin(xx * 1.4) * np.cos(yy * 1.4)
    canvas = np.stack(
        [
            np.full((h, w), 214.0, dtype=np.float32) + pore,
            np.full((h, w), 174.0, dtype=np.float32) + pore * 0.8,
            np.full((h, w), 152.0, dtype=np.float32) + pore * 0.6,
        ],
        axis=-1,
    )
    skin_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(skin_mask, (w // 2, h // 2), (76, 98), 0, 0, 360, 255, -1)

    # A) Reddish inflammatory acne spot (medium darkness, strong red delta)
    acne_pt = (92, 118)
    cv2.circle(canvas, acne_pt, 2, (195.0, 118.0, 112.0), -1)

    # B) Compact, round, very dark high-contrast true mole
    mole_pt = (132, 142)
    cv2.circle(canvas, mole_pt, 2, (28.0, 22.0, 20.0), -1)

    # C) Small warm-brown freckle cluster (mild darkness, warm yellow-brown shift)
    freckle_pts = [(84, 146), (98, 152), (112, 148), (124, 122)]
    for fx, fy in freckle_pts:
        cv2.circle(canvas, (fx, fy), 2, (186.0, 142.0, 108.0), -1)

    img = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    orig_lab = rgb_to_lab(img)

    # Mode 1: Acne removal ON, mole_removal OFF -> acne cleaned, true mole strictly preserved!
    res_acne = remove_blemishes(img, skin_mask, strength=0.88, child_safe=False, freckle_reduction=0.0, mole_removal=0.0)
    acne_lab = rgb_to_lab(res_acne.image)
    # Redness at acne center drops noticeably
    assert float(acne_lab[acne_pt[1], acne_pt[0], 1]) < float(orig_lab[acne_pt[1], acne_pt[0], 1]) - 4.0
    # True mole center luminance stays strictly protected
    assert abs(float(acne_lab[mole_pt[1], mole_pt[0], 0]) - float(orig_lab[mole_pt[1], mole_pt[0], 0])) < 3.0
    for fx, fy in freckle_pts:
        disk = (xx - fx) ** 2 + (yy - fy) ** 2 <= 4
        np.testing.assert_array_equal(res_acne.image[disk], img[disk])
        assert not np.any(res_acne.candidate_mask[disk])

    # Mode 2: Explicit mole_removal ON (adult) -> true mole is repaired cleanly
    res_mole = remove_blemishes(img, skin_mask, strength=0.0, child_safe=False, freckle_reduction=0.0, mole_removal=0.92)
    mole_lab = rgb_to_lab(res_mole.image)
    assert float(mole_lab[mole_pt[1], mole_pt[0], 0]) > float(orig_lab[mole_pt[1], mole_pt[0], 0]) + 25.0

    # Mode 3: Freckle reduction ON, mole_removal OFF -> freckles lifted while mole remains protected
    res_freck = remove_blemishes(img, skin_mask, strength=0.0, child_safe=False, freckle_reduction=0.88, mole_removal=0.0)
    freck_lab = rgb_to_lab(res_freck.image)
    orig_f_l = float(np.mean([orig_lab[fy, fx, 0] for fx, fy in freckle_pts]))
    new_f_l = float(np.mean([freck_lab[fy, fx, 0] for fx, fy in freckle_pts]))
    assert new_f_l > orig_f_l + 3.0
    assert abs(float(freck_lab[mole_pt[1], mole_pt[0], 0]) - float(orig_lab[mole_pt[1], mole_pt[0], 0])) < 3.0


# ---------------------------------------------------------------------------
# 2. Eye redness removal, 6 catchlight styles & oral care (gaps + gummy smile)
# ---------------------------------------------------------------------------


def test_eye_redness_multi_catchlight_and_oral_retouch() -> None:
    h, w = 320, 320
    landmarks, _ = _make_detailed_face_landmarks(h, w, mouth_open=True)
    img = np.full((h, w, 3), [212, 174, 152], dtype=np.uint8)

    # Paint realistic sclera, dark iris, red bloodshot vein in sclera, and pink inner caruncle
    for eye_conns, iris_c_idx, iris_conns in (
        (FACEMESH_RIGHT_EYE, 468, FACEMESH_RIGHT_IRIS),
        (FACEMESH_LEFT_EYE, 473, FACEMESH_LEFT_IRIS),
    ):
        e_pts = np.rint(landmarks[sorted({i for e in eye_conns for i in e})]).astype(np.int32)
        cv2.fillConvexPoly(img, cv2.convexHull(e_pts), (228, 224, 222))
        ic = landmarks[iris_c_idx]
        ir = int(round(float(np.median(np.linalg.norm(landmarks[sorted({i for e in iris_conns for i in e})] - ic, axis=1)))))
        # Outer sclera bloodshot red streak
        ex0, ey0, ew, eh = cv2.boundingRect(e_pts)
        vein_x = ex0 + int(ew * 0.22) if ic[0] < w * 0.5 else ex0 + int(ew * 0.78)
        cv2.line(img, (vein_x - 3, int(ic[1])), (vein_x + 3, int(ic[1])), (226, 138, 138), 2)
        # Dark iris
        cv2.circle(img, (int(round(ic[0])), int(round(ic[1]))), max(3, ir), (48, 36, 30), -1)

    # Paint open mouth: pink upper gums + bright teeth row with narrow dark gap in center
    inner_pts = np.rint(landmarks[list(_MOUTH_INNER)]).astype(np.int32)
    cv2.fillConvexPoly(img, cv2.convexHull(inner_pts), (168, 72, 82))  # pink gingiva / cavity
    mx, my, mw, mh = cv2.boundingRect(inner_pts)
    tooth_y0 = my + int(mh * 0.38)
    tooth_y1 = my + int(mh * 0.88)
    # Left tooth block & right tooth block separated by a 2px dark gap
    gap_x = mx + mw // 2
    img[tooth_y0:tooth_y1, mx + 4 : gap_x - 1] = [232, 226, 214]
    img[tooth_y0:tooth_y1, gap_x + 2 : mx + mw - 4] = [232, 226, 214]
    img[tooth_y0:tooth_y1, gap_x - 1 : gap_x + 2] = [38, 30, 30]  # dark dental gap

    # A) Eye redness removal reduces red vein a* cleanly while leaving iris dark
    red_fixed = remove_eye_redness(img, landmarks, strength=0.90)
    r_eye_pts = np.rint(landmarks[sorted({i for e in FACEMESH_RIGHT_EYE for i in e})]).astype(np.int32)
    ex0, _, ew, _ = cv2.boundingRect(r_eye_pts)
    ic_r = landmarks[468]
    vx = ex0 + int(ew * 0.22)
    vy = int(ic_r[1])
    orig_vein_a = float(rgb_to_lab(img)[vy, vx, 1])
    fixed_vein_a = float(rgb_to_lab(red_fixed)[vy, vx, 1])
    assert fixed_vein_a < orig_vein_a - 5.0
    # Iris center remains untouched
    np.testing.assert_array_equal(red_fixed[int(ic_r[1]), int(ic_r[0])], img[int(ic_r[1]), int(ic_r[0])])

    # B) All 6 catchlight styles render validly and produce distinct optical distributions
    styles: tuple[CatchlightStyle, ...] = ("natural", "crescent", "octabox", "ring", "window", "dual_dot")
    renders: dict[str, np.ndarray] = {}
    for st in styles:
        res = enhance_catchlights(img, landmarks, enabled=True, strength=0.85, style=st)
        assert res.candidates == 2
        # Corner background outside eyes is bit-exact untouched
        np.testing.assert_array_equal(res.image[:16, :16], img[:16, :16])
        renders[st] = res.image
    assert not np.array_equal(renders["ring"], renders["crescent"])
    assert not np.array_equal(renders["octabox"], renders["dual_dot"])
    assert not np.array_equal(renders["window"], renders["natural"])

    # C) Oral refinement bridges dark gap & softens gummy smile
    oral_fixed = refine_oral_details(img, landmarks, teeth_neatness=0.88, gummy_smile_reduce=0.85)
    gap_y = (tooth_y0 + tooth_y1) // 2
    orig_gap_l = float(rgb_to_lab(img)[gap_y, gap_x, 0])
    new_gap_l = float(rgb_to_lab(oral_fixed)[gap_y, gap_x, 0])
    assert new_gap_l > orig_gap_l + 15.0

    gum_y = my + int(mh * 0.16)
    orig_gum_a = float(rgb_to_lab(img)[gum_y, gap_x, 1])
    new_gum_a = float(rgb_to_lab(oral_fixed)[gum_y, gap_x, 1])
    assert new_gum_a < orig_gum_a - 2.0

    # D) Closed mouth stays bit-exact untouched
    closed_lm, _ = _make_detailed_face_landmarks(h, w, mouth_open=False)
    closed_out = refine_oral_details(img, closed_lm, teeth_neatness=1.0, gummy_smile_reduce=1.0)
    np.testing.assert_array_equal(closed_out, img)


# ---------------------------------------------------------------------------
# 3. Facial symmetry, head-tilt zero-seam straightening & 3D yaw boost
# ---------------------------------------------------------------------------


def test_jaw_warp_matches_export_across_roi_widths_and_neighboring_faces() -> None:
    engine = LocalRetouchEngine()
    h, w = 400, 480
    pixels = np.random.default_rng(392).random((h, 2 * w, 3), dtype=np.float32)
    _, face = _make_detailed_face_landmarks(h, w, tilt_deg=7.5)
    x0, y0, x1, y1 = face.bounds
    neighbor = AnalyzedFace(
        landmarks=face.landmarks + np.array([w, 0], dtype=np.float32),
        skin_mask=np.pad(face.skin_mask, ((0, 0), (w, 0))),
        bounds=(x0 + w, y0, x1 + w, y1),
    )
    face = AnalyzedFace(
        landmarks=face.landmarks, skin_mask=np.pad(face.skin_mask, ((0, 0), (0, w))), bounds=face.bounds,
    )
    preset = get_preset("natural_portrait").model_copy(update={
        "strengths": RetouchStrengths(allow_face_reshape=True, jaw_slim=0.95, face_scale=0.5, eye_size=0.65),
    })
    single = engine.apply_combined_geometry_array(pixels, preset, [face])[0]
    group = engine.apply_combined_geometry_array(pixels, preset, [face, neighbor])[0]
    assert not np.array_equal(single[:, :w], pixels[:, :w])
    for left in (0, 11):
        roi = engine.apply_combined_geometry_array(
            pixels[:, left:w], preset, [face, neighbor],
            roi_bounds=(left, 0, w, h), image_origin=(left, 0), full_size=(2 * w, h),
        )[0]
        np.testing.assert_array_equal(roi, single[:, left:w])
        np.testing.assert_array_equal(roi, group[:, left:w])


def test_face_symmetry_head_tilt_and_3d_yaw_boost() -> None:
    # 3D yaw boost: frontal -> (1.0, 1.0); 3/4 profile -> near side boosted, far side unchanged
    assert compute_3d_yaw_near_far_boost(1.0, 1.0, 0.96, 0.94) == (1.0, 1.0)
    bl, br = compute_3d_yaw_near_far_boost(1.0, 0.0, 0.98, 0.45)
    assert bl > 1.05 and br == 1.0

    h, w = 280, 280
    landmarks, face = _make_detailed_face_landmarks(
        h, w, tilt_deg=7.5, right_eye_scale=0.74, left_brow_lift=8.0,
    )
    bx0, by0, bx1, by1 = face_geometry_bounds(face, (h, w))
    bh, bw = by1 - by0, bx1 - bx0

    for field_name in ("eye_symmetry", "brow_symmetry", "head_tilt_correct"):
        dx = np.zeros((bh, bw), dtype=np.float32)
        dy = np.zeros((bh, bw), dtype=np.float32)
        aff = np.zeros((bh, bw), dtype=np.float32)
        strengths = RetouchStrengths(allow_face_reshape=True, **{field_name: 0.85})
        accumulate_face_reshape_displacement(dx, dy, aff, landmarks, strengths, offset=(bx0, by0))
        assert float(np.hypot(dx, dy).max()) > 0.3, f"{field_name} produced zero displacement"
        if field_name == "head_tilt_correct":
            # Crop border must remain strictly zero for zero-seam ROI compositing
            assert float(np.abs(dx[0, :]).max()) < 1e-4
            assert float(np.abs(dx[-1, :]).max()) < 1e-4
            assert float(np.abs(dy[:, 0]).max()) < 1e-4
            assert float(np.abs(dy[:, -1]).max()) < 1e-4


# ---------------------------------------------------------------------------
# 4. Commercial body sculpt & background-locked full-body height
# ---------------------------------------------------------------------------


def test_commercial_body_sculpt_and_background_locked_height() -> None:
    h, w = 360, 240
    # Background with crisp vertical architectural stripes (must NEVER bend!)
    img = np.full((h, w, 3), [215, 222, 232], dtype=np.uint8)
    for col in range(10, w, 18):
        img[:, col : col + 3] = [68, 76, 92]

    # Build clean synthetic full-body silhouette + segmentation matte in center
    seg = np.zeros((h, w), dtype=np.float32)
    # Head, neck, torso & legs silhouette
    cv2.circle(seg, (120, 62), 20, 1.0, -1)  # head
    cv2.rectangle(seg, (112, 80), (128, 102), 1.0, -1)  # neck
    cv2.rectangle(seg, (88, 102), (152, 198), 1.0, -1)  # torso
    cv2.rectangle(seg, (92, 198), (114, 326), 1.0, -1)  # left leg
    cv2.rectangle(seg, (126, 198), (148, 326), 1.0, -1)  # right leg
    # Paint warm skin/clothing texture on person
    person_bool = seg > 0.5
    img[person_bool] = [208, 168, 146]
    # Add anterior-axillary shadow crease for accessory breast cleanup
    cv2.ellipse(img, (95, 118), (6, 4), 0, 0, 360, (148, 112, 98), -1)

    lm = np.zeros((33, 3), dtype=np.float32)
    lm[0] = [120, 64, 0.95]   # nose
    lm[11] = [90, 102, 0.95]  # left shoulder (slightly higher)
    lm[12] = [150, 110, 0.95] # right shoulder (slightly lower -> triggers shoulder_balance)
    lm[13] = [78, 152, 0.95]  # left elbow
    lm[14] = [162, 158, 0.95] # right elbow
    lm[23] = [98, 198, 0.95]  # left hip
    lm[24] = [142, 198, 0.95] # right hip
    lm[25] = [102, 260, 0.95] # left knee
    lm[26] = [138, 260, 0.95] # right knee
    lm[27] = [102, 322, 0.95] # left ankle
    lm[28] = [138, 322, 0.95] # right ankle
    pose = BodyPose(landmarks=lm, segmentation=seg, bounds=(72, 40, 168, 330))

    strengths = RetouchStrengths(
        allow_body_reshape=True,
        swan_neck=0.75,
        trapezius_slim=0.75,
        accessory_breast_removal=0.75,
        shoulder_balance=0.85,
        full_body_height=0.85,
    )
    res = apply_body_retouch(
        img,
        [pose],
        {},
        [],
        strengths,
        {},
        geometry_allowed=True,
        skin_allowed=True,
    )
    assert res.reshaped_poses == 1
    assert res.skin_poses == 1
    # Subject pixels were visibly sculpted/elongated
    assert not np.array_equal(res.image[person_bool], img[person_bool])

    # Pure background pixels outside the person matte remain 100% bit-exact stationary (zero bending!)
    pure_bg = cv2.dilate((seg > 0.05).astype(np.uint8), np.ones((25, 25), dtype=np.uint8)) == 0
    assert int(np.count_nonzero(pure_bg)) > 10000
    np.testing.assert_array_equal(res.image[pure_bg], img[pure_bg])
