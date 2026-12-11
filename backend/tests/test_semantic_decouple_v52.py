"""Regression tests for v5.2 AI perception / tonal-parameter decoupling.

Locks down the four root causes behind chalky mask-like skin and patchy lens/forehead cutouts:
1. SegFormer eyeglass_frame extraction must isolate ONLY slender physical rims, never shaded lens skin.
2. Dual-track masks (`tone_skin_mask` vs `working_skin_mask`) must recover full forehead up to hairline
   and upper eyelids for continuous toning while still shielding double-eyelid creases during smoothing,
   and strictly isolating adjacent neighbors in tight group shots.
3. Per-face SegFormer neck masks must survive overlapping group MediaPipe Pose segmentations so
   every subject's neck stays color-matched to their own face.
4. Skin toning & smoothing must preserve 3D facial depth contrast (`L_std`) and warm peach hue without
   chalky over-desaturation.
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

from portrait_craft.ai_runtime.vision import _SEGFORMER_IDS, _build_face_parsing_maps
from portrait_craft.core.edit_settings import BrushStroke
from portrait_craft.core.models import FaceDetectionSummary
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.clothing import SemanticMatte
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, LandmarkSkinMaskBuilder
from portrait_craft.retouch.portrait_specials import (
    LEFT_LOWER_LID,
    LEFT_NASOLABIAL,
    RIGHT_LOWER_LID,
    RIGHT_NASOLABIAL,
)
from portrait_craft.retouch.pose import BodyPose, StaticBodyAnalyzer
from portrait_craft.retouch.skin_layers import match_body_skin_tones
from portrait_craft.retouch.skin_sculpt import build_accessory_guards
from portrait_craft.retouch.skin_tone import (
    SkinToneMetrics,
    adaptive_whitening_gains,
    apply_adaptive_skin_tone,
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


class _EmptyBodySkinSegmenter:
    available = True

    def matte(self, image: np.ndarray, *, include_body_skin: bool = False) -> SemanticMatte:
        del include_body_skin
        zeros = np.zeros(image.shape[:2], dtype=np.float32)
        return SemanticMatte(zeros, np.ones_like(zeros), 0.0, zeros)


def test_segformer_eyeglass_frame_keeps_shaded_lens_skin_intact() -> None:
    h, w = 256, 256
    # Bright sunlit cheek (~L=75) with a large shaded side-lit lens interior (much darker than cheek median)
    crop = np.full((h, w, 3), (212, 174, 154), dtype=np.uint8)

    # Shaded right-lens interior skin (~42 gray levels darker than cheek median — old dark_rim killed 73% of it!)
    cv2.ellipse(crop, (168, 128), (44, 34), 0, 0, 360, (152, 118, 102), -1)
    # Deep edge shadow hugging the outer rim inside the lens (L_u8 ~ 69, must NOT become a jagged frame blob!)
    cv2.ellipse(crop, (196, 134), (13, 18), 0, 0, 360, (74, 62, 58), -1)
    # Slender opaque black eyeglass rim around the shaded lens
    cv2.ellipse(crop, (168, 128), (44, 34), 0, 0, 360, (16, 14, 14), 5)
    # Eyeball inside the lens
    cv2.ellipse(crop, (168, 116), (14, 7), 0, 0, 360, (36, 28, 26), -1)

    logits = np.full((19, 128, 128), -6.0, dtype=np.float32)
    logits[_SEGFORMER_IDS["skin"]] = 6.0
    eg_mask = np.zeros((128, 128), dtype=np.uint8)
    cv2.ellipse(eg_mask, (84, 64), (24, 19), 0, 0, 360, 255, -1)
    logits[_SEGFORMER_IDS["eye_g"], eg_mask > 0] = 9.0
    logits[_SEGFORMER_IDS["skin"], eg_mask > 0] = -2.0
    eye_mask = np.zeros((128, 128), dtype=np.uint8)
    cv2.ellipse(eye_mask, (84, 58), (7, 4), 0, 0, 360, 255, -1)
    logits[_SEGFORMER_IDS["l_eye"], eye_mask > 0] = 11.0

    parsed = _build_face_parsing_maps(
        crop, logits, scheme="celeba_segformer", model_id="segformer-b5-face-parsing-fp16",
    )

    # Physical slender black rim MUST be flagged as eyeglass_frame
    assert float(parsed.eyeglass_frame[162, 168]) > 0.50
    assert float(parsed.eyeglass_frame[128, 212]) > 0.50
    # Broad shaded skin AND deep rim-adjacent lens shadow MUST NOT be misclassified as eyeglass_frame
    shaded_patch = parsed.eyeglass_frame[132:152, 148:192]
    assert float(np.median(shaded_patch)) < 0.10
    assert float(np.mean(shaded_patch < 0.25)) >= 0.90
    edge_shadow_patch = parsed.eyeglass_frame[124:146, 186:202]
    assert float(np.median(edge_shadow_patch)) < 0.10
    assert float(np.mean(edge_shadow_patch < 0.25)) >= 0.90


def test_dual_track_masks_recover_full_forehead_upper_eyelid_and_isolate_neighbor() -> None:
    image, landmarks = _textured_face_image(480, seed=611)
    s = 480.0 / 400.0
    # Add upper-orbit & upper-eyelid landmarks so upper_lid_fan activates cleanly
    right_orbit = (226, 247, 30, 29, 27, 28, 56, 190)
    right_ulid = (33, 246, 161, 160, 159, 158, 157, 173, 133)
    left_orbit = (446, 467, 260, 259, 257, 258, 286, 414)
    left_ulid = (263, 466, 388, 387, 386, 385, 384, 398, 362)
    for orbit, ulid, cx in ((right_orbit, right_ulid, 146.0), (left_orbit, left_ulid, 254.0)):
        landmarks[list(orbit), 0] = np.linspace((cx - 25.0) * s, (cx + 25.0) * s, len(orbit))
        landmarks[list(orbit), 1] = (160.0 - 8.0 * np.sin(np.linspace(0, np.pi, len(orbit)))) * s
        landmarks[list(ulid), 0] = np.linspace((cx - 24.0) * s, (cx + 24.0) * s, len(ulid))
        landmarks[list(ulid), 1] = (172.0 - 5.0 * np.sin(np.linspace(0, np.pi, len(ulid)))) * s

    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    oy0 = int(np.min(landmarks[list(FACE_OVAL), 1]))  # top of MediaPipe oval (~62)
    # Build synthetic SegFormer parsing covering:
    # - full forehead extending 28px ABOVE MediaPipe FACE_OVAL top (y=34..oy0+20)
    # - hair barrier separating a touching neighbor's face on the far right (x=425..475)
    logits = np.full((19, 120, 120), -6.0, dtype=np.float32)
    logits[_SEGFORMER_IDS["background"]] = 4.0
    # Subject skin including high forehead up to y_small=8 (y=32 in 480px)
    skin_small = np.zeros((120, 120), dtype=np.uint8)
    cv2.ellipse(skin_small, (60, 56), (34, 48), 0, 0, 360, 255, -1)
    logits[_SEGFORMER_IDS["skin"], skin_small > 0] = 9.0
    # Hair curtain between x_small=96..106 and a separate neighbor face at x_small=108..119
    logits[_SEGFORMER_IDS["hair"], :, 96:107] = 10.0
    logits[_SEGFORMER_IDS["skin"], 25:95, 108:120] = 9.0
    # Hair above forehead (y_small=0..7)
    logits[_SEGFORMER_IDS["hair"], :7, :] = 10.0

    parsed = _build_face_parsing_maps(
        image, logits, scheme="celeba_segformer", model_id="segformer-b5-face-parsing-fp16",
    )
    guards = build_accessory_guards(image, landmarks, face.skin_mask, face_parsing=parsed)
    assert guards.tone_skin_mask is not None

    # 1) High forehead ABOVE MediaPipe's hairline cutoff MUST be recovered in tone_skin_mask
    high_forehead_y = max(40, oy0 - 16)
    assert face.skin_mask[high_forehead_y, 240] < 20  # MediaPipe missed it
    assert guards.tone_skin_mask[high_forehead_y, 240] > 180  # SegFormer recovered it!
    # Hair above forehead stays strictly excluded
    assert guards.tone_skin_mask[10, 240] < 30

    # 2) Upper eyelid skin stays continuous in tone_skin_mask (no cutout hole) while shielded in working_skin_mask
    eyelid_y = int(round(158.0 * s))
    eyelid_x = int(round(146.0 * s))
    assert guards.tone_skin_mask[eyelid_y, eyelid_x] > 180
    assert guards.working_skin_mask[eyelid_y, eyelid_x] < 60

    # 3) Touching neighbor face separated by hair MUST remain 0% touched
    assert guards.tone_skin_mask[240, 455] < 20
    assert guards.working_skin_mask[240, 455] < 20


def test_per_face_neck_masks_survive_overlapping_group_poses() -> None:
    h, w = 240, 360
    # Two closely standing people whose MediaPipe body pose mattes overlap across Person 1's neck
    channels = np.broadcast_to(np.array([0.46, 0.50, 0.50], dtype=np.float32), (h, w, 3)).copy()
    faces: list[AnalyzedFace] = []
    poses: list[BodyPose] = []
    per_face_necks: dict[int, tuple[tuple[int, int, int, int], np.ndarray]] = {}

    for idx, cx in enumerate((110, 220)):
        fmask = np.zeros((h, w), dtype=np.uint8)
        fmask[25:85, cx - 25 : cx + 25] = 255
        # Bright rosy retouched face vs darker yellower neck
        channels[25:85, cx - 25 : cx + 25] = (0.74, 0.57, 0.45)
        channels[90:155, cx - 22 : cx + 22] = (0.56, 0.53, 0.49)

        lm = np.broadcast_to(np.array([float(cx), 55.0], dtype=np.float32), (468, 2)).copy()
        faces.append(AnalyzedFace(landmarks=lm, skin_mask=fmask, bounds=(cx - 25, 25, cx + 25, 85)))

        pose_pts = np.broadcast_to(np.array([float(cx), 60.0, 1.0], dtype=np.float32), (33, 3)).copy()
        pose_pts[11, 0] -= 30
        pose_pts[12, 0] += 30
        # Pose 0's foreground segmentation spans BOTH people (reproducing real group-photo overlap!)
        seg = np.zeros((h, w), dtype=np.float32)
        if idx == 0:
            seg[20:230, 50:300] = 1.0
        else:
            seg[20:230, 165:310] = 1.0
        poses.append(BodyPose(landmarks=pose_pts, segmentation=seg, bounds=(50 if idx == 0 else 165, 20, 310, 230)))

        # Per-face SegFormer neck mask strictly owned by each face
        neck_crop = np.zeros((160, 100), dtype=np.float32)
        neck_crop[70:135, 28:72] = 1.0
        per_face_necks[idx] = ((cx - 50, 20, cx + 50, 180), neck_crop)

    rgb = cv2.cvtColor(channels, cv2.COLOR_YCrCb2RGB)
    source_u8 = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    out = rgb.copy()

    matched = match_body_skin_tones(
        out,
        source_u8,
        faces,
        [0.88, 0.88],
        StaticBodyAnalyzer(poses),
        _EmptyBodySkinSegmenter(),  # type: ignore[arg-type]
        poses_override=poses,
        per_face_neck_masks=per_face_necks,
    )
    assert matched == 2

    y_before = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    y_after = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    # BOTH Person 0 and Person 1 (whose pose was overlapped by Pose 0!) must lift smoothly toward their face!
    assert float(np.median(y_after[105:140, 95:125])) > float(np.median(y_before[105:140, 95:125])) + 0.045
    assert float(np.median(y_after[105:140, 205:235])) > float(np.median(y_before[105:140, 205:235])) + 0.045

    # Blocking one neck patch leaves the other subject's correction intact.
    stroke = BrushStroke(points=[(110 / (w - 1), 120 / (h - 1))], size=0.1, flow=1.0, feather=0.0)
    guarded = rgb.copy()
    match_body_skin_tones(
        guarded, source_u8, faces, [0.88, 0.88], StaticBodyAnalyzer(poses), _EmptyBodySkinSegmenter(),
        poses_override=poses, per_face_neck_masks=per_face_necks, protect_strokes=[stroke],
    )
    np.testing.assert_array_equal(guarded[117:124, 107:114], rgb[117:124, 107:114])
    np.testing.assert_array_equal(guarded[:, 200:240], out[:, 200:240])


def test_skin_tone_preserves_3d_depth_contrast_and_warm_peach_hue() -> None:
    image, landmarks = _textured_face_image(400, seed=701)
    # Sculpt realistic 3D facial lighting gradient (bright cheek center, natural shading along jaw/temples)
    yy, xx = np.mgrid[0:400, 0:400].astype(np.float32)
    radial = np.sqrt(((xx - 200.0) / 110.0) ** 2 + ((yy - 190.0) / 130.0) ** 2)
    lab = rgb_to_lab(image)
    lab[:, :, 0] = np.clip(77.0 - 15.0 * np.clip(radial, 0.0, 1.2) ** 1.6, 20.0, 92.0)
    lab[:, :, 1] = 12.2
    lab[:, :, 2] = 11.6  # already low-yellow fair skin — must NOT be pushed colder/chalky

    source = lab_to_rgb(lab)
    face = LandmarkSkinMaskBuilder().build(source.shape, landmarks)
    core = face.skin_mask > 180

    # Unit check: adaptive_whitening_gains must NOT pull b* downward when skin is already cool/fair (b* <= 12.0)
    fair_metrics = SkinToneMetrics(l_med=75.2, a_med=12.4, b_med=11.5, ita_deg=65.5)
    _, lift, da, db = adaptive_whitening_gains(fair_metrics, 0.78)
    assert lift <= 0.35
    assert db >= 0.0
    assert da >= 0.4

    # End-to-end check: 3D luminance standard deviation stays >= 78% of original (never flattened into white mask)
    toned = apply_adaptive_skin_tone(
        source, landmarks, face.skin_mask, whitening_strength=0.65, unify_strength=0.65,
    )
    lab_before = rgb_to_lab(source)
    lab_after = rgb_to_lab(toned)
    std_before = float(np.std(lab_before[:, :, 0][core]))
    std_after = float(np.std(lab_after[:, :, 0][core]))
    assert std_after >= std_before * 0.82
    # Warm peach hue preserved (b* must not drop colder on already low-yellow fair skin)
    assert float(np.median(lab_after[:, :, 2][core])) >= float(np.median(lab_before[:, :, 2][core])) - 0.25

    # Full commercial_portrait engine pass preserves >= 78% of 3D luminance std
    engine = LocalRetouchEngine(body_analyzer=StaticBodyAnalyzer())
    preset = get_preset("commercial_portrait").model_copy(
        update={"strengths": get_preset("commercial_portrait").strengths.model_copy(update={"allow_face_reshape": False})}
    )
    out = np.asarray(
        engine.retouch(Image.fromarray(source), preset, FaceDetectionSummary(faces_detected=1), faces=[face]).image
    )
    lab_out = rgb_to_lab(out)
    assert float(np.std(lab_out[:, :, 0][core])) >= std_before * 0.78


def test_shadow_lift_anchors_pure_blacks_while_softening_shaded_skin() -> None:
    from portrait_craft.compute.local_provider import LocalComputeProvider
    from portrait_craft.core.edit_settings import ColorAdjustments
    from portrait_craft.core.precision import WorkingImage
    from portrait_craft.retouch.adjustments import _adjust_tone

    # 1) ColorAdjustments.shadows keeps pure black (L=0) anchored while lifting shaded skin (L=35)
    ramp = np.array([0.0, 1.0, 28.0, 42.0, 75.0, 95.0], dtype=np.float32)
    lifted = _adjust_tone(ramp, ColorAdjustments(shadows=0.25))
    assert float(lifted[0]) < 0.25
    assert float(lifted[1]) < 1.35
    assert float(lifted[2] - ramp[2]) > 4.0
    assert float(lifted[3] - ramp[3]) > 2.5

    # 2) LocalComputeProvider.color_grade_precision keeps black hair/pupils pure while lifting shaded skin
    provider = LocalComputeProvider()
    swatch = np.zeros((32, 32, 3), dtype=np.float32)
    swatch[16:, :, :] = np.array([0.36, 0.28, 0.24], dtype=np.float32)
    preset = get_preset("commercial_portrait").model_copy(
        update={
            "strengths": get_preset("commercial_portrait").strengths.model_copy(
                update={"shadow_lift": 0.30, "highlight_recovery": 0.0, "warmth_shift": 0.0}
            )
        }
    )
    graded = provider.color_grade_precision(WorkingImage(swatch), preset).rgb
    assert float(graded[:16].max()) < 0.005
    assert float(graded[16:].mean() - swatch[16:].mean()) > 0.025

    # 3) When an AI subject_matte is provided, portrait shadow_lift/highlight_recovery/warmth_shift
    #    apply strictly to the foreground subject and leave background pixels 100% bit-exact untouched.
    frame = np.zeros((32, 32, 3), dtype=np.float32)
    frame[:, :16, :] = np.array([0.82, 0.86, 0.92], dtype=np.float32)  # bright sky background
    frame[:, 16:, :] = np.array([0.36, 0.28, 0.24], dtype=np.float32)  # shaded foreground portrait
    matte = np.zeros((32, 32), dtype=np.float32)
    matte[:, 16:] = 1.0
    portrait_preset = get_preset("commercial_portrait").model_copy(
        update={
            "strengths": get_preset("commercial_portrait").strengths.model_copy(
                update={"shadow_lift": 0.35, "highlight_recovery": 0.35, "warmth_shift": 0.12}
            )
        }
    )
    masked_graded = provider.color_grade_precision(
        WorkingImage(frame), portrait_preset, subject_matte=matte,
    ).rgb
    np.testing.assert_array_equal(masked_graded[:, :16, :], frame[:, :16, :])
    assert float(masked_graded[:, 16:, :].mean() - frame[:, 16:, :].mean()) > 0.02


def test_optical_catchlight_boosts_specular_and_crescent_without_fogging_pupil() -> None:
    from portrait_craft.retouch.facial_details import enhance_catchlights

    image, landmarks = _textured_face_image(400, seed=811)
    # Place 478 iris landmarks on both eyes with dark pupil core, medium brown iris, and small catchlight
    for c_idx, ring_start, (cx, cy) in ((468, 469, (146, 174)), (473, 474, (254, 174))):
        landmarks[c_idx] = (float(cx), float(cy))
        for k, (dx, dy) in enumerate(((10, 0), (0, -10), (-10, 0), (0, 10))):
            landmarks[ring_start + k] = (float(cx + dx), float(cy + dy))
        cv2.circle(image, (cx, cy), 10, (72, 52, 42), -1)  # brown iris
        cv2.circle(image, (cx, cy), 3, (18, 16, 15), -1)   # dark pupil core
        cv2.circle(image, (cx - 4, cy - 3), 2, (165, 162, 158), -1)  # subdued catchlight

    res = enhance_catchlights(image, landmarks, enabled=True, strength=0.55)
    assert res.candidates == 2
    lab_before = rgb_to_lab(image)
    lab_after = rgb_to_lab(res.image)
    # Catchlight pixel must get significantly brighter
    assert float(lab_after[171, 142, 0]) > float(lab_before[171, 142, 0]) + 8.0
    # Lower crescent mid-iris must brighten for glass-like translucency
    assert float(lab_after[180, 146, 0]) > float(lab_before[180, 146, 0]) + 1.5
    # Dark pupil center must NOT be fogged lighter than original (anti-cataract)
    assert float(lab_after[174, 146, 0]) <= float(lab_before[174, 146, 0]) + 0.5


def test_nose_tip_bleached_oil_shine_is_removed_while_natural_bridge_survives() -> None:
    from portrait_craft.retouch.portrait_specials import remove_facial_shine

    image, landmarks = _textured_face_image(400, seed=812)
    landmarks[6] = (200.0, 168.0)
    landmarks[197] = (200.0, 184.0)
    landmarks[195] = (200.0, 198.0)
    landmarks[5] = (200.0, 210.0)
    landmarks[4] = (200.0, 222.0)  # nose tip
    landmarks[1] = (200.0, 230.0)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)

    # Paint a bleached desaturated white oil glare blob directly on the nose tip (landmark 4)
    yy, xx = np.mgrid[0:400, 0:400].astype(np.float32)
    blob = np.exp(-((xx - 200.0) ** 2 + (yy - 222.0) ** 2) / (2 * 9.0**2))
    noisy = image.astype(np.float32)
    noisy = noisy * (1.0 - blob[..., None] * 0.82) + np.array([248.0, 246.0, 244.0]) * (blob[..., None] * 0.82)
    shiny = np.rint(np.clip(noisy, 0, 255)).astype(np.uint8)

    cleaned = remove_facial_shine(shiny, face.skin_mask, landmarks, strength=0.72)
    lab_in = rgb_to_lab(shiny)
    lab_out = rgb_to_lab(cleaned)
    # Bleached oil hotspot on nose tip must lose glare luminance AND recover warm skin chroma
    assert float(lab_out[222, 200, 0]) < float(lab_in[222, 200, 0]) - 5.0
    c_in = float(np.hypot(lab_in[222, 200, 1], lab_in[222, 200, 2]))
    c_out = float(np.hypot(lab_out[222, 200, 1], lab_out[222, 200, 2]))
    assert c_out > c_in + 3.5


def test_rigid_protect_mask_freezes_eyeglass_rim_during_eye_enlargement() -> None:
    from portrait_craft.core.models import RetouchStrengths
    from portrait_craft.retouch.geometry import accumulate_face_reshape_displacement

    _, landmarks = _textured_face_image(400, seed=813)
    dx = np.zeros((400, 400), dtype=np.float32)
    dy = np.zeros((400, 400), dtype=np.float32)
    aff = np.zeros((400, 400), dtype=np.float32)
    rigid = np.zeros((400, 400), dtype=np.float32)
    rigid[156:162, 120:172] = 1.0  # rigid eyeglass top rim directly above right eye
    accumulate_face_reshape_displacement(
        dx, dy, aff, landmarks,
        RetouchStrengths(eye_size=0.4, allow_face_reshape=True),
        rigid_protect_mask=rigid,
    )
    # Zero displacement on rigid rim, nonzero natural eye enlargement inside eye aperture
    assert float(np.max(np.abs(dx[156:162, 120:172]))) < 1e-5
    assert float(np.max(np.abs(dy[156:162, 120:172]))) < 1e-5
    assert float(np.max(np.abs(dy[166:182, 134:158]))) > 0.3


def test_luminous_lab_blush_and_yaw_aware_3d_contour_preserve_brightness_and_frames() -> None:
    from portrait_craft.core.models import RetouchStrengths
    from portrait_craft.retouch.makeup import apply_manual_makeup

    image, landmarks = _textured_face_image(400, seed=821)
    # Place cheek, nose-bridge, glabella, chin & jaw landmarks cleanly
    landmarks[234] = (76.0, 200.0)
    landmarks[454] = (324.0, 200.0)
    landmarks[9] = (200.0, 146.0)
    landmarks[168] = (200.0, 166.0)
    landmarks[6] = (200.0, 178.0)
    landmarks[197] = (200.0, 192.0)
    landmarks[195] = (200.0, 206.0)
    landmarks[5] = (200.0, 218.0)
    landmarks[4] = (200.0, 228.0)
    landmarks[152] = (200.0, 344.0)
    for idx, pt in zip((50, 118, 123, 205, 187), ((136, 212), (144, 204), (124, 214), (154, 224), (132, 232)), strict=True):
        landmarks[idx] = pt
    for idx, pt in zip((280, 347, 352, 425, 411), ((264, 212), (256, 204), (276, 214), (246, 224), (268, 232)), strict=True):
        landmarks[idx] = pt
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)

    blushed = apply_manual_makeup(
        image, landmarks, face.skin_mask, RetouchStrengths(blush=0.5, blush_shade="peach"), face_width=248.0
    )
    lab_in = rgb_to_lab(image)
    lab_bl = rgb_to_lab(blushed)
    # Translucent cream peach blush enriches cheek warmth (+a*) without muddying luminance (dL > -1.0)
    assert float(lab_bl[214, 140, 1]) > float(lab_in[214, 140, 1]) + 1.0
    assert float(lab_bl[214, 140, 0]) >= float(lab_in[214, 140, 0]) - 1.0

    contoured = apply_manual_makeup(
        image, landmarks, face.skin_mask, RetouchStrengths(contour=0.6), face_width=248.0
    )
    lab_ct = rgb_to_lab(contoured)
    # Nose bridge lifts while nose sides gently sculpt darker for 3D ridge definition
    assert float(lab_ct[194, 200, 0]) > float(lab_in[194, 200, 0]) + 0.8
    assert float(lab_ct[194, 186, 0]) < float(lab_in[194, 186, 0]) - 0.5


def test_sticker_detector_rejects_smooth_nose_oil_hotspot_while_guarding_crisp_sequin() -> None:
    from portrait_craft.retouch.skin_sculpt import _detect_sticker_mask

    image, landmarks = _textured_face_image(400, seed=825)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    yy, xx = np.mgrid[0:400, 0:400].astype(np.float32)
    # Smooth Gaussian oil glare hotspot on nose tip (must NOT be misclassified as sticker)
    glare = np.exp(-((xx - 200.0) ** 2 + (yy - 220.0) ** 2) / (2 * 10.0**2))
    arr = image.astype(np.float32)
    arr = arr * (1.0 - glare[..., None] * 0.85) + np.array([250.0, 248.0, 246.0]) * (glare[..., None] * 0.85)
    out_img = np.rint(np.clip(arr, 0, 255)).astype(np.uint8)
    # Crisp physical white sequin sticker on cheek (MUST be protected)
    cv2.circle(out_img, (132, 210), 6, (250, 250, 252), -1)

    st = _detect_sticker_mask(out_img, rgb_to_lab(out_img), face.skin_mask, 248.0)
    assert int(st[220, 200]) == 0
    assert int(st[210, 132]) > 200


def test_multiface_backlit_convergence_closes_gap_while_protecting_deep_skin() -> None:
    from portrait_craft.retouch.skin_tone import compute_group_skin_tone_target

    backlit = SkinToneMetrics(l_med=69.5, a_med=10.8, b_med=12.1, ita_deg=58.2)
    bright = SkinToneMetrics(l_med=76.7, a_med=12.0, b_med=11.4, ita_deg=66.9)
    deep = SkinToneMetrics(l_med=42.0, a_med=14.0, b_med=18.0, ita_deg=-24.0)

    target = compute_group_skin_tone_target([backlit, bright])
    assert target is not None
    _, solo_lift, _, _ = adaptive_whitening_gains(backlit, 0.50, unify_strength=0.68)
    _, coop_lift, _, _ = adaptive_whitening_gains(backlit, 0.50, group_target_l=target, unify_strength=0.68)
    # Backlit group member gets meaningful collaborative lift toward the bright partner
    assert coop_lift >= solo_lift + 1.5
    # Deep skin tones (ITA < 20) remain authentically protected even when grouped with bright faces
    _, deep_lift, _, _ = adaptive_whitening_gains(deep, 0.50, group_target_l=target, unify_strength=0.68)
    assert deep_lift < 1.2


def test_skin_aware_detail_sharpening_protects_skin_while_sharpening_features_and_matches_roi() -> None:
    from portrait_craft.core.edit_settings import DetailAdjustments, EditSettings
    from portrait_craft.retouch.adjustments import apply_adjustments_float

    image, landmarks = _textured_face_image(360, seed=901)
    # Add fine realistic micro-pores on the cheek and crisp dark lashes/pupil lines around eye
    rng = np.random.default_rng(901)
    micro = rng.normal(0.0, 4.0, (360, 360)).astype(np.float32)
    arr = np.clip(image.astype(np.float32) + micro[:, :, None], 0.0, 255.0).astype(np.uint8)
    # Place clear eye/lash stripe outside skin_mask (left eye center ~ (136, 154))
    cv2.line(arr, (118, 152), (154, 152), (24, 18, 18), 2)
    cv2.circle(arr, (136, 155), 7, (30, 22, 20), -1)

    face = LandmarkSkinMaskBuilder().build(arr.shape, landmarks)
    # Verify eye region is excluded from skin_mask while cheek is inside skin_mask
    assert int(face.skin_mask[154, 136]) < 40
    assert int(face.skin_mask[215, 135]) > 200

    src_f = arr.astype(np.float32) / 255.0
    settings = EditSettings(detail=DetailAdjustments(sharpening=0.60))

    def zero_matte(x: np.ndarray) -> np.ndarray:
        return np.ones(x.shape[:2], dtype=np.float32)

    unprotected = apply_adjustments_float(src_f, settings, zero_matte, faces=None)
    protected = apply_adjustments_float(src_f, settings, zero_matte, faces=[face])

    # Neutral slider remains exact no-op
    neutral = apply_adjustments_float(src_f, EditSettings(), zero_matte, faces=[face])
    assert neutral is src_f

    cheek_diff_unprot = float(np.mean(np.abs(unprotected[200:235, 120:155] - src_f[200:235, 120:155])))
    cheek_diff_prot = float(np.mean(np.abs(protected[200:235, 120:155] - src_f[200:235, 120:155])))
    eye_diff_unprot = float(np.mean(np.abs(unprotected[146:164, 120:154] - src_f[146:164, 120:154])))
    eye_diff_prot = float(np.mean(np.abs(protected[146:164, 120:154] - src_f[146:164, 120:154])))

    # Cheek skin sharpening is strongly suppressed (>= 60% reduction) while eyes retain >= 90% sharpness
    assert cheek_diff_unprot > 0.002
    assert cheek_diff_prot < cheek_diff_unprot * 0.40
    assert eye_diff_prot >= eye_diff_unprot * 0.90

    # ROI crop with origin matches full-frame center interior seamlessly
    ox, oy, rw, rh = 80, 100, 180, 180
    roi_out = apply_adjustments_float(
        src_f[oy : oy + rh, ox : ox + rw],
        settings,
        zero_matte,
        faces=[face],
        reference_size=(360, 360),
        origin=(ox, oy),
    )
    interior_err = float(
        np.max(np.abs(roi_out[12:-12, 12:-12] - protected[oy + 12 : oy + rh - 12, ox + 12 : ox + rw - 12]))
    )
    assert interior_err < 1e-4


def test_catchlight_highlight_ceiling_prevents_clipped_white() -> None:
    from portrait_craft.retouch.facial_details import enhance_catchlights

    image, landmarks = _textured_face_image(400, seed=905)
    # Place 478 iris landmarks with an already bright native catchlight inside left iris
    eye_cx, eye_cy = 146, 174
    landmarks[468] = (float(eye_cx), float(eye_cy))
    for k, (dx, dy) in enumerate(((10, 0), (0, -10), (-10, 0), (0, 10))):
        landmarks[469 + k] = (float(eye_cx + dx), float(eye_cy + dy))
    cv2.circle(image, (eye_cx, eye_cy), 10, (48, 36, 32), -1)
    cv2.circle(image, (eye_cx - 3, eye_cy - 3), 3, (220, 218, 215), -1)

    res = enhance_catchlights(image, landmarks, enabled=True, strength=1.0)
    lab = rgb_to_lab(res.image)
    iris_patch = lab[eye_cy - 10 : eye_cy + 11, eye_cx - 10 : eye_cx + 11, 0]
    assert float(np.max(iris_patch)) <= 92.8
    assert res.candidates >= 1
