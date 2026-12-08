"""Commercial portrait v5 PixCake-parity regression tests.

Covers all four surgical upgrades:
1. Smooth face contour (golden oval/V-line curve smoothing) + child-safe zero-warp lock & background safety.
2. Perioral laugh-bracket / marionette clearing with tight 2..5mm smile-pocket protection.
3. Creamy mid-frequency skin polish with healthy skin HF_std strictly <= 100% (no reverse noise amplification).
4. Multi-face collaborative brightening lifting dimmer subjects without washing out already-bright faces.
5. Hydrated lip luster preserving native high-frequency lip texture without darkening.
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
from PIL import Image

from portrait_craft.core.models import FaceDetectionSummary, RetouchStrengths
from portrait_craft.core.presets import get_preset, resolve_preset
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import FACE_OVAL, LandmarkSkinMaskBuilder
from portrait_craft.retouch.features import apply_facial_features
from portrait_craft.retouch.geometry import (
    NOSE_SHIELD_POINTS,
    accumulate_face_reshape_displacement,
    apply_face_reshape,
)
from portrait_craft.retouch.portrait_specials import (
    LEFT_LOWER_LID,
    LEFT_NASOLABIAL,
    RIGHT_LOWER_LID,
    RIGHT_NASOLABIAL,
    soften_nasolabial_folds,
)
from portrait_craft.retouch.pose import BodyPose
from portrait_craft.retouch.skin_sculpt import build_accessory_guards
from portrait_craft.retouch.skin_tone import (
    SkinToneMetrics,
    adaptive_whitening_gains,
    compute_group_skin_tone_target,
    compute_ita_metrics,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab


def _ellipse_points(
    landmarks: np.ndarray,
    indices: list[int] | tuple[int, ...],
    center: tuple[float, float],
    radii: tuple[float, float],
) -> None:
    angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
    landmarks[indices, 0] = center[0] + np.cos(angles) * radii[0]
    landmarks[indices, 1] = center[1] + np.sin(angles) * radii[1]


def _textured_face_image(size: int = 400, *, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = size / 400.0
    landmarks = np.tile(np.array([200.0 * s, 200.0 * s], dtype=np.float32), (478, 1))
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    landmarks[list(FACE_OVAL), 0] = (200.0 + np.cos(angles) * 124.0) * s
    landmarks[list(FACE_OVAL), 1] = (200.0 + np.sin(angles) * 148.0) * s
    for connections, center in (
        (FACEMESH_RIGHT_EYE, (146.0 * s, 174.0 * s)),
        (FACEMESH_LEFT_EYE, (254.0 * s, 174.0 * s)),
    ):
        indices = sorted({i for edge in connections for i in edge})
        _ellipse_points(landmarks, indices, center, (25.0 * s, 10.0 * s))
    for connections, center in (
        (FACEMESH_RIGHT_EYEBROW, (146.0 * s, 144.0 * s)),
        (FACEMESH_LEFT_EYEBROW, (254.0 * s, 144.0 * s)),
    ):
        indices = sorted({i for edge in connections for i in edge})
        _ellipse_points(landmarks, indices, center, (30.0 * s, 6.0 * s))
    lip_indices = sorted({i for edge in FACEMESH_LIPS for i in edge})
    _ellipse_points(landmarks, lip_indices, (200.0 * s, 268.0 * s), (38.0 * s, 12.0 * s))
    for lid_indices, cx in ((RIGHT_LOWER_LID, 146.0), (LEFT_LOWER_LID, 254.0)):
        xs = np.linspace((cx - 24.0) * s, (cx + 24.0) * s, len(lid_indices))
        ys = (184.0 + 3.0 * np.sin(np.linspace(0, np.pi, len(lid_indices)))) * s
        landmarks[list(lid_indices), 0] = xs
        landmarks[list(lid_indices), 1] = ys
    landmarks[list(RIGHT_NASOLABIAL)] = (
        np.array([[178, 224], [169, 236], [160, 250], [154, 265], [152, 282]], dtype=np.float32) * s
    )
    landmarks[list(LEFT_NASOLABIAL)] = (
        np.array([[222, 224], [231, 236], [240, 250], [246, 265], [248, 282]], dtype=np.float32) * s
    )
    base = np.full((size, size, 3), (206.0, 160.0, 134.0), dtype=np.float32)
    fine = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (0, 0), 0.7)
    pores = (fine - cv2.GaussianBlur(fine, (0, 0), 1.8)) * 9.0
    base += pores[:, :, None]
    image = np.rint(np.clip(base, 0.0, 255.0)).astype(np.uint8)
    for connections in (FACEMESH_RIGHT_EYE, FACEMESH_LEFT_EYE):
        hull = cv2.convexHull(np.rint(landmarks[sorted({i for e in connections for i in e})]).astype(np.int32))
        cv2.fillConvexPoly(image, hull, (34, 28, 26))
    lip_hull = cv2.convexHull(np.rint(landmarks[lip_indices]).astype(np.int32))
    cv2.fillConvexPoly(image, lip_hull, (176, 98, 92))
    return image, landmarks


class _NoBodyAnalyzer:
    name = "static-empty-body"

    def analyze(self, image: np.ndarray) -> list[BodyPose]:
        return []


def test_smooth_face_contour_flattens_bulges_preserves_background_and_respects_child_safe() -> None:
    _, landmarks = _textured_face_image(480, seed=301)
    # Shift face to center of a 640x480 frame so background vertical railings sit cleanly outside hair falloff.
    landmarks = landmarks.copy()
    landmarks[:, 0] += 80.0
    railing_x_left = 36
    railing_x_right = 604

    # Paint solid silhouette mask of the face oval on a clean test canvas to measure pure geometric narrowing.
    sil = np.zeros((480, 640, 3), dtype=np.uint8)
    oval_pts = np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)
    cv2.fillPoly(sil, [oval_pts], (255, 255, 255))
    sil[:, railing_x_left - 2 : railing_x_left + 3] = (200, 200, 200)
    sil[:, railing_x_right - 2 : railing_x_right + 3] = (200, 200, 200)

    # Measure width at zygoma (y~235), jaw (y~325), and forehead (y~115)
    zyg_before = int(np.count_nonzero(sil[235, 140:500, 0] > 200))
    jaw_before = int(np.count_nonzero(sil[325, 140:500, 0] > 200))

    warped = apply_face_reshape(
        sil,
        landmarks,
        RetouchStrengths(smooth_face_contour=0.85, allow_face_reshape=True),
    )
    zyg_after = int(np.count_nonzero(warped[235, 140:500, 0] > 200))
    jaw_after = int(np.count_nonzero(warped[325, 140:500, 0] > 200))

    assert 0 < zyg_after < zyg_before
    assert 0 < jaw_after < jaw_before
    # Forehead & distant vertical background railings must remain bit-exact untouched.
    np.testing.assert_array_equal(warped[115], sil[115])
    np.testing.assert_array_equal(warped[:, railing_x_left - 2 : railing_x_left + 3], sil[:, railing_x_left - 2 : railing_x_left + 3])
    np.testing.assert_array_equal(warped[:, railing_x_right - 2 : railing_x_right + 3], sil[:, railing_x_right - 2 : railing_x_right + 3])

    # Child-safe preset strictly zeroes smooth_face_contour and produces zero geometric warp.
    resolved_child = resolve_preset("child_safe", {"smooth_face_contour": 0.9})
    assert resolved_child.strengths.smooth_face_contour == 0.0
    assert resolved_child.strengths.allow_face_reshape is False
    child_warped = apply_face_reshape(sil, landmarks, resolved_child.strengths)
    np.testing.assert_array_equal(child_warped, sil)


def test_perioral_bracket_clearing_preserves_tight_mouth_corner_smile_pocket() -> None:
    image, landmarks = _textured_face_image(480, seed=317)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)

    lip_pts = landmarks[sorted({i for edge in FACEMESH_LIPS for i in edge})]
    right_corner = lip_pts[int(np.argmax(lip_pts[:, 0]))]
    face_w = float(landmarks[list(FACE_OVAL), 0].max() - landmarks[list(FACE_OVAL), 0].min())

    # 1) Paint tight 2..5mm youthful smile pocket hugging right mouth corner (~0.015 * fw outward)
    pocket_x = int(round(float(right_corner[0] + face_w * 0.015)))
    pocket_y = int(round(float(right_corner[1] - face_w * 0.004)))
    cv2.circle(image, (pocket_x, pocket_y), 3, (124, 88, 76), -1)

    # 2) Paint outer 6..24mm grayish laugh-bracket & marionette crease (~0.095 * fw outward)
    outer_x = int(round(float(right_corner[0] + face_w * 0.095)))
    outer_y = int(round(float(right_corner[1] + face_w * 0.035)))
    cv2.ellipse(
        image,
        (outer_x - 10, outer_y),
        (14, 24),
        0.0,
        -48.0,
        48.0,
        (134, 98, 86),
        4,
    )

    guards = build_accessory_guards(image, landmarks, face.skin_mask)
    edited = soften_nasolabial_folds(
        image,
        landmarks,
        guards.working_skin_mask,
        strength=0.78,
        smile_line_strength=0.88,
        anatomy_protect_map=guards.anatomy_protect_mask,
        dimple_protect_map=guards.dimple_protect_mask,
    )

    lab_before = rgb_to_lab(image)
    lab_after = rgb_to_lab(edited)
    ref_l = float(np.median(lab_before[outer_y - 34 : outer_y - 22, outer_x - 6 : outer_x + 6, 0]))

    outer_dip_before = ref_l - float(lab_before[outer_y, outer_x + 4, 0])
    outer_dip_after = ref_l - float(lab_after[outer_y, outer_x + 4, 0])
    outer_cleared_ratio = 1.0 - (outer_dip_after / max(outer_dip_before, 1e-4))

    pocket_dip_before = ref_l - float(lab_before[pocket_y, pocket_x, 0])
    pocket_dip_after = ref_l - float(lab_after[pocket_y, pocket_x, 0])
    pocket_retained_ratio = pocket_dip_after / max(pocket_dip_before, 1e-4)

    assert outer_cleared_ratio >= 0.72
    assert pocket_retained_ratio >= 0.65


def test_commercial_portrait_healthy_skin_hf_std_converges_without_reverse_noise_amplification() -> None:
    image, landmarks = _textured_face_image(480, seed=331)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    summary = FaceDetectionSummary(faces_detected=1)
    engine = LocalRetouchEngine(body_analyzer=_NoBodyAnalyzer())

    def healthy_hf_std(arr: np.ndarray) -> float:
        l_ch = rgb_to_lab(arr)[:, :, 0]
        hf = l_ch - cv2.GaussianBlur(l_ch, (0, 0), 1.5)
        # Healthy upper-mid cheek & forehead regions free of landmarks/wrinkles
        patch = np.concatenate([hf[115:155, 190:290].ravel(), hf[240:295, 145:195].ravel()])
        return float(np.std(patch))

    orig_std = healthy_hf_std(image)
    comm_out = np.asarray(
        engine.retouch(Image.fromarray(image), get_preset("commercial_portrait"), summary, faces=[face]).image
    )
    ratio = healthy_hf_std(comm_out) / max(orig_std, 1e-5)
    # Must preserve fine natural micro-pores (>= 0.78) AND strictly never amplify noise (> 1.00).
    assert 0.78 <= ratio <= 1.00


def test_multiface_collaborative_brightening_lifts_dimmer_face_and_respects_child_safe() -> None:
    # Unit test on group target & collaborative gain math
    dim_face = SkinToneMetrics(l_med=68.5, a_med=11.0, b_med=12.2, ita_deg=56.6)
    bright_face = SkinToneMetrics(l_med=76.0, a_med=12.5, b_med=11.6, ita_deg=65.9)
    group_ref = compute_group_skin_tone_target([dim_face, bright_face])
    assert group_ref is not None
    assert 73.0 <= group_ref <= 77.2

    _, solo_lift, _, _ = adaptive_whitening_gains(dim_face, 0.78)
    _, coop_lift, _, _ = adaptive_whitening_gains(
        dim_face, 0.78, group_target_l=group_ref, unify_strength=0.86,
    )
    assert coop_lift > solo_lift + 1.0

    # Already-bright face must stay restrained (no washout) while preserving healthy rosy vitality.
    _, bright_lift, bright_da, _ = adaptive_whitening_gains(
        bright_face, 0.78, group_target_l=group_ref, unify_strength=0.86,
    )
    assert 0.05 < bright_lift <= 0.45
    assert bright_da > 0.5

    # End-to-end two-face canvas in LocalRetouchEngine
    img_l, lm_l = _textured_face_image(360, seed=401)
    img_r, lm_r = _textured_face_image(360, seed=402)
    lab_l = rgb_to_lab(img_l)
    lab_l[:, :, 0] = np.clip(lab_l[:, :, 0] - 8.0, 0.0, 100.0)
    img_l = lab_to_rgb(lab_l)
    lab_r = rgb_to_lab(img_r)
    lab_r[:, :, 0] = np.clip(lab_r[:, :, 0] + 4.0, 0.0, 100.0)
    img_r = lab_to_rgb(lab_r)

    canvas = np.concatenate([img_l, img_r], axis=1)
    lm_r_shifted = lm_r.copy()
    lm_r_shifted[:, 0] += 360.0
    builder = LandmarkSkinMaskBuilder()
    face_l = builder.build(canvas.shape, lm_l)
    face_r = builder.build(canvas.shape, lm_r_shifted)

    engine = LocalRetouchEngine(body_analyzer=_NoBodyAnalyzer())
    summary = FaceDetectionSummary(faces_detected=2)

    comm_preset = get_preset("commercial_portrait").model_copy(
        update={"strengths": get_preset("commercial_portrait").strengths.model_copy(update={"allow_face_reshape": False})}
    )
    out_group = np.asarray(
        engine.retouch(Image.fromarray(canvas), comm_preset, summary, faces=[face_l, face_r]).image
    )
    out_solo = np.asarray(
        engine.retouch(Image.fromarray(img_l), comm_preset, FaceDetectionSummary(faces_detected=1), faces=[builder.build(img_l.shape, lm_l)]).image
    )
    out_child = np.asarray(
        engine.retouch(Image.fromarray(canvas), get_preset("natural_family"), summary, faces=[face_l, face_r]).image
    )

    l_before = compute_ita_metrics(rgb_to_lab(img_l), builder.build(img_l.shape, lm_l).skin_mask).l_med
    l_group = compute_ita_metrics(rgb_to_lab(out_group[:, :360]), builder.build(img_l.shape, lm_l).skin_mask).l_med
    l_solo = compute_ita_metrics(rgb_to_lab(out_solo), builder.build(img_l.shape, lm_l).skin_mask).l_med
    l_child = compute_ita_metrics(rgb_to_lab(out_child[:, :360]), builder.build(img_l.shape, lm_l).skin_mask).l_med

    assert l_group > l_solo + 0.6
    assert (l_group - l_before) > (l_child - l_before) + 1.5


def test_hydrated_lip_color_preserves_lip_texture_without_darkening() -> None:
    image, landmarks = _textured_face_image(400, seed=509)
    lip_pts = landmarks[sorted({i for edge in FACEMESH_LIPS for i in edge})]
    lip_hull = cv2.convexHull(np.rint(lip_pts).astype(np.int32))
    lip_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(lip_mask, lip_hull, 255)
    # Give lips realistic reddish tone + vertical fine lip creases
    lab = rgb_to_lab(image)
    yy, xx = np.mgrid[0:400, 0:400].astype(np.float32)
    lip_creases = 2.2 * np.sin(xx * 1.4)
    lip_core = lip_mask > 127
    lab[:, :, 0] = np.where(lip_core, np.clip(55.0 + lip_creases, 0.0, 100.0), lab[:, :, 0])
    lab[:, :, 1] = np.where(lip_core, 22.0, lab[:, :, 1])
    lab[:, :, 2] = np.where(lip_core, 12.0, lab[:, :, 2])
    source = lab_to_rgb(lab)

    edited = apply_facial_features(source, landmarks, RetouchStrengths(lip_color=0.40))
    lab_before = rgb_to_lab(source)
    lab_after = rgb_to_lab(edited)

    # Lips should become rosier and slightly more luminous (not darkened)
    assert float(np.median(lab_after[:, :, 1][lip_core])) > float(np.median(lab_before[:, :, 1][lip_core])) + 1.0
    assert float(np.median(lab_after[:, :, 0][lip_core])) >= float(np.median(lab_before[:, :, 0][lip_core]))

    # High-frequency lip crease texture remains virtually 100% intact
    hf_before = lab_before[:, :, 0] - cv2.GaussianBlur(lab_before[:, :, 0], (0, 0), 1.4)
    hf_after = lab_after[:, :, 0] - cv2.GaussianBlur(lab_after[:, :, 0], (0, 0), 1.4)
    corr = float(np.corrcoef(hf_before[lip_core], hf_after[lip_core])[0, 1])
    assert corr >= 0.96


def _turned_profile_landmarks(
    size: int = 480,
    *,
    turn_direction: str = "left",
) -> np.ndarray:
    """Construct realistic 3/4-turned (left or right yaw ~35 deg) MediaPipe 478 landmarks.

    The away-facing side has narrow FACE_OVAL width (side_ratio <= 0.45), foreshortened far eye
    sitting right against FACE_OVAL, far brow/nose close to the far edge, and an interior far cheek
    protruding slightly beyond the self-occluded FACE_OVAL ring.
    """
    s = size / 480.0
    cx = 240.0 * s
    cy = 240.0 * s
    sign = -1.0 if turn_direction == "left" else 1.0  # -1 => turned left (left side is away-facing)
    landmarks = np.tile(np.array([cx, cy], dtype=np.float32), (478, 1))

    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    # Asymmetric FACE_OVAL: far side compressed to ~38% of near side width (3/4 yaw ~35 deg).
    near_rx = 148.0 * s
    far_rx = 52.0 * s
    rx = np.where(cos_a * sign > 0.0, far_rx, near_rx)
    nose_x = cx + sign * 38.0 * s
    landmarks[list(FACE_OVAL), 0] = nose_x + cos_a * rx
    landmarks[list(FACE_OVAL), 1] = cy + sin_a * 168.0 * s

    # Far eye sits close to the far FACE_OVAL edge and is foreshortened; near eye is full width.
    far_eye_x = nose_x + sign * 42.0 * s
    near_eye_x = nose_x - sign * 62.0 * s
    eye_y = 202.0 * s
    brow_y = 172.0 * s
    if turn_direction == "left":
        right_eye_cfg = ((far_eye_x, eye_y), (22.0 * s, 10.0 * s))    # image-left = far eye
        left_eye_cfg = ((near_eye_x, eye_y), (32.0 * s, 12.0 * s))    # image-right = near eye
        right_brow_cfg = ((far_eye_x, brow_y), (26.0 * s, 6.0 * s))
        left_brow_cfg = ((near_eye_x, brow_y), (36.0 * s, 7.0 * s))
    else:
        right_eye_cfg = ((near_eye_x, eye_y), (32.0 * s, 12.0 * s))
        left_eye_cfg = ((far_eye_x, eye_y), (22.0 * s, 10.0 * s))
        right_brow_cfg = ((near_eye_x, brow_y), (36.0 * s, 7.0 * s))
        left_brow_cfg = ((far_eye_x, brow_y), (26.0 * s, 6.0 * s))

    for connections, (center, radii) in (
        (FACEMESH_RIGHT_EYE, right_eye_cfg),
        (FACEMESH_LEFT_EYE, left_eye_cfg),
        (FACEMESH_RIGHT_EYEBROW, right_brow_cfg),
        (FACEMESH_LEFT_EYEBROW, left_brow_cfg),
    ):
        indices = sorted({i for edge in connections for i in edge})
        _ellipse_points(landmarks, indices, center, radii)

    # Realistic 3D nose bridge & tip shifted toward the turn direction
    nose_bridge_pts = np.linspace(
        np.array([nose_x - sign * 2.0 * s, 198.0 * s], dtype=np.float32),
        np.array([nose_x + sign * 14.0 * s, 268.0 * s], dtype=np.float32),
        7,
    )
    for idx, pt in zip((168, 6, 197, 195, 5, 4, 1), nose_bridge_pts, strict=True):
        landmarks[idx] = pt
    landmarks[2] = np.array([nose_x + sign * 8.0 * s, 280.0 * s], dtype=np.float32)
    for idx, dx_off in (
        (129, -18.0), (49, -15.0), (102, -13.0), (64, -10.0), (98, -11.0), (97, -5.0),
        (326, 5.0), (327, 11.0), (294, 10.0), (331, 13.0), (279, 15.0), (358, 18.0),
    ):
        landmarks[idx] = np.array([nose_x + sign * 6.0 * s + dx_off * s, 274.0 * s], dtype=np.float32)

    # Lips & explicit mouth corners (61 = image-left, 291 = image-right)
    lip_indices = sorted({i for edge in FACEMESH_LIPS for i in edge})
    _ellipse_points(landmarks, lip_indices, (nose_x - sign * 8.0 * s, 326.0 * s), (36.0 * s, 12.0 * s))
    landmarks[61] = np.array([nose_x - sign * 8.0 * s - 36.0 * s, 326.0 * s], dtype=np.float32)
    landmarks[291] = np.array([nose_x - sign * 8.0 * s + 36.0 * s, 326.0 * s], dtype=np.float32)
    landmarks[17] = np.array([nose_x - sign * 8.0 * s, 338.0 * s], dtype=np.float32)
    landmarks[152] = np.array([nose_x - sign * 10.0 * s, cy + 168.0 * s], dtype=np.float32)
    landmarks[10] = np.array([nose_x, cy - 168.0 * s], dtype=np.float32)

    # Protruding far-side cheek points (self-occluding FACE_OVAL in 3/4 view)
    far_cheek_indices = (116, 123, 147, 187, 207) if turn_direction == "left" else (345, 352, 376, 411, 427)
    for k, idx in enumerate(far_cheek_indices):
        landmarks[idx] = np.array(
            [nose_x + sign * (far_rx + 18.0 * s), (238.0 + k * 22.0) * s],
            dtype=np.float32,
        )
    return landmarks


def test_yaw_profile_far_side_and_facial_feature_shield_have_zero_distortion() -> None:
    """3/4 turned faces (left & right) must exhibit < 0.05px warp across far eye/brow/lash/temple/nose
    while preserving near-side contour refinement and full frontal slimming parity.
    """
    strengths_all = RetouchStrengths(
        smooth_face_contour=0.85,
        cheekbone_slim=0.65,
        jaw_slim=0.75,
        face_scale=0.45,
        chin_length=0.35,
        smile_lift=0.55,
        allow_face_reshape=True,
    )

    for direction in ("left", "right"):
        lm = _turned_profile_landmarks(480, turn_direction=direction)
        dx = np.zeros((480, 480), dtype=np.float32)
        dy = np.zeros((480, 480), dtype=np.float32)
        aff = np.zeros((480, 480), dtype=np.float32)
        accumulate_face_reshape_displacement(dx, dy, aff, lm, strengths_all)

        def max_disp_at(
            pts: np.ndarray,
            dx_map: np.ndarray = dx,
            dy_map: np.ndarray = dy,
        ) -> float:
            xy = np.rint(pts).astype(np.int32)
            xs = np.clip(xy[:, 0], 0, 479)
            ys = np.clip(xy[:, 1], 0, 479)
            return float(np.max(np.maximum(np.abs(dx_map[ys, xs]), np.abs(dy_map[ys, xs]))))

        far_eye_idx = sorted({p for e in (FACEMESH_RIGHT_EYE if direction == "left" else FACEMESH_LEFT_EYE) for p in e})
        far_brow_idx = sorted({p for e in (FACEMESH_RIGHT_EYEBROW if direction == "left" else FACEMESH_LEFT_EYEBROW) for p in e})
        far_eye_pts = lm[far_eye_idx]
        # Sample expanded false-eyelash safety zone outward from far outer eye corner
        out_sign = -1.0 if direction == "left" else 1.0
        far_lash_pts = far_eye_pts + np.array([out_sign * 10.0, -3.0], dtype=np.float32)
        # Far temple above outer brow/eye line
        far_temple_x = float(np.min(far_brow_idx and lm[far_brow_idx, 0]) if direction == "left" else np.max(lm[far_brow_idx, 0]))
        far_temple_pts = np.array(
            [[far_temple_x + out_sign * 6.0, 155.0], [far_temple_x + out_sign * 4.0, 175.0]],
            dtype=np.float32,
        )
        nose_pts = lm[list(NOSE_SHIELD_POINTS)]

        # Strict < 0.05px zero-distortion invariant on far eye, lashes, brow, temple, and nose!
        assert max_disp_at(far_eye_pts) < 0.05, f"{direction} far eye warped"
        assert max_disp_at(far_lash_pts) < 0.05, f"{direction} far lash warped"
        assert max_disp_at(lm[far_brow_idx]) < 0.05, f"{direction} far brow warped"
        assert max_disp_at(far_temple_pts) < 0.05, f"{direction} far temple warped"
        assert max_disp_at(nose_pts) < 0.05, f"{direction} nose warped"

        # Near-side lower cheek/jaw contour (opposite side of turn) still receives smooth inward refinement.
        oval = lm[list(FACE_OVAL)]
        nose_x = float(lm[1, 0])
        near_jaw = oval[((oval[:, 0] - nose_x) * (-out_sign) > 80.0) & (oval[:, 1] > 270.0) & (oval[:, 1] < 380.0)]
        assert len(near_jaw) >= 2
        assert max_disp_at(near_jaw) > 2.0, f"{direction} near jaw lost contour refinement"

        # Far-side mouth corner smile_lift scales down cleanly vs near-side corner.
        dx_s = np.zeros((480, 480), dtype=np.float32)
        dy_s = np.zeros((480, 480), dtype=np.float32)
        aff_s = np.zeros((480, 480), dtype=np.float32)
        accumulate_face_reshape_displacement(
            dx_s, dy_s, aff_s, lm, RetouchStrengths(smile_lift=0.8, allow_face_reshape=True)
        )
        far_corner = lm[61] if direction == "left" else lm[291]
        near_corner = lm[291] if direction == "left" else lm[61]
        far_c_mag = float(np.hypot(dx_s[int(far_corner[1]), int(far_corner[0])], dy_s[int(far_corner[1]), int(far_corner[0])]))
        near_c_mag = float(np.hypot(dx_s[int(near_corner[1]), int(near_corner[0])], dy_s[int(near_corner[1]), int(near_corner[0])]))
        assert near_c_mag > 1.5
        assert far_c_mag < near_c_mag * 0.35

        # Skin mask builder must include protruding far-side cheek skin (no harsh vertical FACE_OVAL cut).
        face_mask = LandmarkSkinMaskBuilder().build((480, 480, 3), lm).skin_mask
        cheek_idx = 147 if direction == "left" else 376
        cx_i, cy_i = int(round(float(lm[cheek_idx, 0]))), int(round(float(lm[cheek_idx, 1])))
        assert int(face_mask[cy_i, cx_i]) >= 128

    # Frontal face must retain full symmetric jaw/zygoma slimming while shielding eyes/brows/nose.
    _, frontal_lm = _textured_face_image(480, seed=607)
    dx_f = np.zeros((480, 480), dtype=np.float32)
    dy_f = np.zeros((480, 480), dtype=np.float32)
    aff_f = np.zeros((480, 480), dtype=np.float32)
    accumulate_face_reshape_displacement(
        dx_f,
        dy_f,
        aff_f,
        frontal_lm,
        RetouchStrengths(smooth_face_contour=0.7, cheekbone_slim=0.4, jaw_slim=0.5, allow_face_reshape=True),
    )
    eye_l = frontal_lm[sorted({p for e in FACEMESH_RIGHT_EYE for p in e})]
    eye_r = frontal_lm[sorted({p for e in FACEMESH_LEFT_EYE for p in e})]
    for pts in (eye_l, eye_r):
        xy = np.rint(pts).astype(np.int32)
        assert float(np.max(np.maximum(np.abs(dx_f[xy[:, 1], xy[:, 0]]), np.abs(dy_f[xy[:, 1], xy[:, 0]])))) < 0.05
    # Both left and right frontal jaw contours refine symmetrically.
    oval_f = frontal_lm[list(FACE_OVAL)]
    jaw_l_f = oval_f[(oval_f[:, 0] < 160.0) & (oval_f[:, 1] > 270.0) & (oval_f[:, 1] < 360.0)]
    jaw_r_f = oval_f[(oval_f[:, 0] > 320.0) & (oval_f[:, 1] > 270.0) & (oval_f[:, 1] < 360.0)]
    l_peak = float(np.max(np.abs(dx_f[np.rint(jaw_l_f[:, 1]).astype(int), np.rint(jaw_l_f[:, 0]).astype(int)])))
    r_peak = float(np.max(np.abs(dx_f[np.rint(jaw_r_f[:, 1]).astype(int), np.rint(jaw_r_f[:, 0]).astype(int)])))
    assert l_peak > 3.0 and r_peak > 3.0
    assert abs(l_peak - r_peak) / max(l_peak, r_peak) < 0.15
