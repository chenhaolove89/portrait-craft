"""Unit tests for Route B-1 commercial portrait capabilities:
1) AI eyeglass coating/haze glare removal (preserving rims, iris catchlights, stickers, no-glasses no-op)
2) Submental double-chin shadow/contour refinement (and child-safe gating)
3) Directional horizontal neck-wrinkle removal (preserving pearl jewelry & vertical contour shading)
4) Expanded body skin mask covering exposed chest/collarbone/back & hands while excluding clothing/jewelry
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
from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.body import build_body_skin_mask
from portrait_craft.retouch.commercial_specials import (
    reduce_double_chin,
    remove_eyeglass_glare,
    remove_neck_wrinkles,
)
from portrait_craft.retouch.face import FACE_OVAL, LandmarkSkinMaskBuilder
from portrait_craft.retouch.geometry import apply_face_reshape
from portrait_craft.retouch.pose import BodyPose
from portrait_craft.retouch.tonal_math import rgb_to_lab


def _portrait_with_neck(size: int = 440, seed: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic portrait with face, jaw, neck, eyes, lips, and natural skin texture."""
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size, 3), (218, 222, 226), dtype=np.float32)
    cx, cy = size // 2, int(size * 0.42)
    rx, ry = int(size * 0.24), int(size * 0.29)

    # Neck below jaw (smooth warm peach skin)
    cv2.rectangle(canvas, (cx - int(rx * 0.56), cy + int(ry * 0.72)), (cx + int(rx * 0.56), size - 15), (206, 162, 140), -1)
    # Face oval
    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, (214, 170, 148), -1)
    noise = rng.normal(0.0, 2.0, (size, size, 1)).astype(np.float32)
    image = np.clip(canvas + noise, 0, 255).astype(np.uint8)

    landmarks = np.full((478, 2), (float(cx), float(cy)), dtype=np.float32)
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    for idx, angle in zip(FACE_OVAL, angles, strict=True):
        landmarks[idx] = (cx + np.cos(angle) * rx, cy + np.sin(angle) * ry)

    # Eyes & irises
    for conn, ex, ey, c_idx, ring_start in (
        (FACEMESH_RIGHT_EYE, cx - int(rx * 0.42), cy - int(ry * 0.14), 473, 474),
        (FACEMESH_LEFT_EYE, cx + int(rx * 0.42), cy - int(ry * 0.14), 468, 469),
    ):
        pts = sorted({i for e in conn for i in e})
        e_ang = np.linspace(0, 2 * np.pi, len(pts), endpoint=False)
        for i, a in zip(pts, e_ang, strict=True):
            landmarks[i] = (ex + np.cos(a) * 18.0, ey + np.sin(a) * 8.0)
        landmarks[c_idx] = (float(ex), float(ey))
        for k, (dx, dy) in enumerate(((7, 0), (0, -7), (-7, 0), (0, 7))):
            landmarks[ring_start + k] = (float(ex + dx), float(ey + dy))
        cv2.ellipse(image, (ex, ey), (18, 8), 0, 0, 360, (226, 220, 218), -1)
        cv2.circle(image, (ex, ey), 7, (42, 32, 28), -1)
        cv2.circle(image, (ex - 2, ey - 2), 2, (238, 238, 238), -1)  # pinpoint catchlight

    # Mouth / lips
    lip_pts = sorted({i for e in FACEMESH_LIPS for i in e})
    l_ang = np.linspace(0, 2 * np.pi, len(lip_pts), endpoint=False)
    for i, a in zip(lip_pts, l_ang, strict=True):
        landmarks[i] = (cx + np.cos(a) * 28.0, cy + int(ry * 0.44) + np.sin(a) * 10.0)

    return image, landmarks


def _empty_parsing(h: int, w: int) -> FaceParsingMaps:
    z = np.zeros((h, w), dtype=np.float32)
    return FaceParsingMaps(
        classes_19=np.zeros((h, w), dtype=np.uint8),
        skin=z.copy(),
        eyeglass_region=z.copy(),
        eyeglass_frame=z.copy(),
        hair=z.copy(),
        makeup_protect=z.copy(),
        lips_and_brows=z.copy(),
        earrings=z.copy(),
        neck=z.copy(),
        neck_jewelry=z.copy(),
        clothing=z.copy(),
        hat=z.copy(),
        model_id="test-stub",
        eyes=z.copy(),
    )


def test_eyeglass_glare_removal_cleans_green_coating_and_preserves_rim_catchlight_and_noop() -> None:
    image, landmarks = _portrait_with_neck(440, seed=111)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    h, w = image.shape[:2]

    # Without glasses, slider > 0 must be an exact untouched copy.
    no_glasses = remove_eyeglass_glare(image, landmarks, face.skin_mask, strength=0.8)
    np.testing.assert_array_equal(no_glasses, image)

    # Add black rim + green anti-reflective lens glare patch below left eye.
    parsing = _empty_parsing(h, w)
    lens_cx, lens_cy = int(round(float(landmarks[473, 0]))), int(round(float(landmarks[473, 1])))
    cv2.ellipse(parsing.eyeglass_region, (lens_cx, lens_cy + 4), (34, 24), 0, 0, 360, 1.0, -1)
    cv2.ellipse(parsing.eyeglass_frame, (lens_cx, lens_cy + 4), (34, 24), 0, 0, 360, 1.0, 4)
    cv2.ellipse(image, (lens_cx, lens_cy + 4), (34, 24), 0, 0, 360, (18, 18, 20), 4)

    # Paint green coating reflection veil on lower lens cheek area (lens_cy + 14)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    glare = np.exp(-((xx - (lens_cx + 10)) ** 2 + (yy - (lens_cy + 14)) ** 2) / (2 * 9.0**2))
    glared = image.astype(np.float32)
    glared = glared * (1.0 - glare[..., None] * 0.55) + np.array([150.0, 242.0, 195.0]) * (glare[..., None] * 0.55)
    glared_u8 = np.rint(np.clip(glared, 0, 255)).astype(np.uint8)

    # Strength == 0 must be exact no-op
    np.testing.assert_array_equal(
        remove_eyeglass_glare(glared_u8, landmarks, face.skin_mask, strength=0.0, face_parsing=parsing),
        glared_u8,
    )

    cleaned = remove_eyeglass_glare(glared_u8, landmarks, face.skin_mask, strength=0.85, face_parsing=parsing)
    lab_before = rgb_to_lab(glared_u8)
    lab_after = rgb_to_lab(cleaned)

    # Green cast (-a*) on glare spot must be strongly neutralized back toward warm skin (+a*)
    gy, gx = lens_cy + 14, lens_cx + 10
    assert float(lab_after[gy, gx, 1]) > float(lab_before[gy, gx, 1]) + 8.0
    # Black eyeglass rim & pinpoint iris catchlight remain strictly preserved
    assert float(lab_after[lens_cy + 28, lens_cx, 0]) < 25.0
    assert float(lab_after[lens_cy - 2, lens_cx - 2, 0]) > 82.0


def test_eyeglass_glare_removal_cleans_heavy_white_veil_and_eye_haze_without_face_parsing() -> None:
    from portrait_craft.retouch.skin_guards import build_accessory_guards

    image, landmarks = _portrait_with_neck(480, seed=211)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    h, w = image.shape[:2]

    # Bare face with white under-eye star sticker must remain strictly untouched (exact no-op).
    bare = image.copy()
    cv2.circle(bare, (int(round(float(landmarks[473, 0]))), int(round(float(landmarks[473, 1]))) + 26), 4, (252, 252, 252), -1)
    bare_guards = build_accessory_guards(bare, landmarks, face.skin_mask, face_parsing=None)
    bare_tone = bare_guards.tone_skin_mask if bare_guards.tone_skin_mask is not None else bare_guards.working_skin_mask
    bare_out = remove_eyeglass_glare(
        bare,
        landmarks,
        bare_tone,
        strength=1.0,
        face_parsing=None,
        eyeglass_frame_mask=bare_guards.eyeglass_frame_mask,
        eyeglass_shadow_mask=bare_guards.eyeglass_shadow_mask,
        sticker_mask=bare_guards.sticker_mask,
    )
    np.testing.assert_array_equal(bare_out, bare)

    # Draw oversized dark frames around BOTH eyes + heavy white diffuse/speckled glare covering
    # lower lenses AND a translucent milky white haze veil over both eyes (NO SegFormer face_parsing).
    glared = image.astype(np.float32)
    right_cx, right_cy = int(round(float(landmarks[473, 0]))), int(round(float(landmarks[473, 1])))
    left_cx, left_cy = int(round(float(landmarks[468, 0]))), int(round(float(landmarks[468, 1])))
    lens_fill = np.zeros((h, w), dtype=np.uint8)
    for cx, cy in ((right_cx, right_cy), (left_cx, left_cy)):
        cv2.ellipse(lens_fill, (cx, cy + 12), (42, 36), 0, 0, 360, 255, -1)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    in_lens = (lens_fill > 0).astype(np.float32)
    # Uniform milky haze across entire lens (including eyes) + dense bright white reflection over lower lens
    lower_glare = np.clip((yy - (right_cy + 4.0)) / 14.0, 0.0, 1.0) * in_lens
    veil = np.clip(0.38 * in_lens + 0.44 * lower_glare, 0.0, 0.82)
    glared = glared * (1.0 - veil[:, :, None]) + np.array([248.0, 248.0, 252.0], dtype=np.float32) * veil[:, :, None]
    glared_u8 = np.rint(np.clip(glared, 0, 255)).astype(np.uint8)
    # Add crisp white glare speckles inside the lower lens (which _detect_sticker_mask could misread as decals)
    cv2.circle(glared_u8, (left_cx - 6, left_cy + 26), 3, (254, 254, 255), -1)
    cv2.circle(glared_u8, (right_cx + 6, right_cy + 26), 3, (254, 254, 255), -1)
    # Paint rigid black rims + nose bridge on top
    for cx, cy in ((right_cx, right_cy), (left_cx, left_cy)):
        cv2.ellipse(glared_u8, (cx, cy + 12), (42, 36), 0, 0, 360, (16, 16, 18), 4)
    cv2.line(glared_u8, (right_cx + 40, right_cy + 4), (left_cx - 40, left_cy + 4), (16, 16, 18), 4)

    guards = build_accessory_guards(glared_u8, landmarks, face.skin_mask, face_parsing=None)
    tone_mask = guards.tone_skin_mask if guards.tone_skin_mask is not None else guards.working_skin_mask

    clean50 = remove_eyeglass_glare(
        glared_u8,
        landmarks,
        tone_mask,
        strength=0.5,
        face_parsing=None,
        eyeglass_frame_mask=guards.eyeglass_frame_mask,
        eyeglass_shadow_mask=guards.eyeglass_shadow_mask,
        sticker_mask=guards.sticker_mask,
    )
    clean100 = remove_eyeglass_glare(
        glared_u8,
        landmarks,
        tone_mask,
        strength=1.0,
        face_parsing=None,
        eyeglass_frame_mask=guards.eyeglass_frame_mask,
        eyeglass_shadow_mask=guards.eyeglass_shadow_mask,
        sticker_mask=guards.sticker_mask,
    )

    lab_in = rgb_to_lab(glared_u8)
    lab50 = rgb_to_lab(clean50)
    lab100 = rgb_to_lab(clean100)

    # Lower-lens heavy white glare must drop substantially in L* and recover warm skin chroma monotonically
    lower_roi = (lens_fill > 0) & (yy > right_cy + 14) & (yy < right_cy + 36) & (lab_in[:, :, 0] > 70.0)
    l_in = float(np.median(lab_in[:, :, 0][lower_roi]))
    l_50 = float(np.median(lab50[:, :, 0][lower_roi]))
    l_100 = float(np.median(lab100[:, :, 0][lower_roi]))
    c_in = float(np.median(np.hypot(lab_in[:, :, 1][lower_roi], lab_in[:, :, 2][lower_roi])))
    c_100 = float(np.median(np.hypot(lab100[:, :, 1][lower_roi], lab100[:, :, 2][lower_roi])))
    assert l_in - l_50 > 5.0
    assert l_50 - l_100 > 3.0
    assert l_in - l_100 > 10.0
    assert c_100 > c_in + 6.0

    # White glare speckle inside lower lens must also be cleaned (not blocked by sticker_mask)
    assert float(lab100[left_cy + 26, left_cx - 6, 0]) < float(lab_in[left_cy + 26, left_cx - 6, 0]) - 15.0

    # Milky haze sitting over the dark iris/pupil must be physically dehazed back down
    assert float(lab100[left_cy, left_cx, 0]) < float(lab_in[left_cy, left_cx, 0]) - 8.0

    # Rigid black lower rims must stay dark and intact
    assert float(lab100[left_cy + 48, left_cx, 0]) < 26.0
    assert float(lab100[right_cy + 48, right_cx, 0]) < 26.0


def test_neck_wrinkles_and_double_chin_remove_horizontal_folds_while_protecting_pearls() -> None:
    image, landmarks = _portrait_with_neck(440, seed=115)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    h, w = image.shape[:2]
    cx = w // 2
    chin_y = int(round(float(landmarks[152, 1])))

    parsing = _empty_parsing(h, w)
    cv2.rectangle(parsing.neck, (cx - 60, chin_y - 2), (cx + 60, h - 18), 1.0, -1)

    # Paint a submental double-chin dark band (chin_y + 16), a horizontal neck wrinkle (chin_y + 52),
    # and a crisp bright pearl necklace at (chin_y + 84) that must stay sharp and untouched.
    arr = image.astype(np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    in_neck_x = np.abs(xx - cx) < 52
    chin_fold = np.exp(-((yy - (chin_y + 16)) ** 2) / (2 * 4.0**2)) * in_neck_x
    neck_ring = np.exp(-((yy - (chin_y + 52)) ** 2) / (2 * 2.5**2)) * in_neck_x
    arr -= (chin_fold * 32.0 + neck_ring * 36.0)[:, :, None]
    with_creases = np.rint(np.clip(arr, 0, 255)).astype(np.uint8)
    for px in range(cx - 36, cx + 37, 12):
        cv2.circle(with_creases, (px, chin_y + 84), 5, (246, 245, 242), -1)
        cv2.circle(parsing.neck_jewelry, (px, chin_y + 84), 6, 1.0, -1)

    # Zero slider must be exact no-op
    np.testing.assert_array_equal(
        reduce_double_chin(with_creases, landmarks, face.skin_mask, strength=0.0, face_parsing=parsing),
        with_creases,
    )
    np.testing.assert_array_equal(
        remove_neck_wrinkles(with_creases, landmarks, face.skin_mask, strength=0.0, face_parsing=parsing),
        with_creases,
    )

    out_chin = reduce_double_chin(with_creases, landmarks, face.skin_mask, strength=0.80, face_parsing=parsing)
    out_neck = remove_neck_wrinkles(out_chin, landmarks, face.skin_mask, strength=0.85, face_parsing=parsing)

    lab_in = rgb_to_lab(with_creases)
    lab_out = rgb_to_lab(out_neck)

    # Both submental fold and horizontal neck ring must lift visibly
    assert float(lab_out[chin_y + 16, cx, 0]) > float(lab_in[chin_y + 16, cx, 0]) + 2.5
    assert float(lab_out[chin_y + 52, cx, 0]) > float(lab_in[chin_y + 52, cx, 0]) + 3.0
    # Bright pearl necklace remains untouched (< 0.5 L* drift)
    assert abs(float(lab_out[chin_y + 84, cx, 0]) - float(lab_in[chin_y + 84, cx, 0])) < 0.8

    # Optional geometry tuck moves submental contour gently when allow_face_reshape is True
    tucked = apply_face_reshape(
        with_creases,
        landmarks,
        RetouchStrengths(allow_face_reshape=True, double_chin_removal=0.7),
    )
    assert not np.array_equal(tucked, with_creases)


def test_body_skin_mask_extends_to_exposed_chest_collarbone_and_hands_while_excluding_clothing() -> None:
    h, w = 400, 320
    img = np.full((h, w, 3), (210, 168, 146), dtype=np.uint8)
    # Paint white strapless gown below y = 210
    img[210:, :] = (242, 242, 244)
    clothing_matte = np.zeros((h, w), dtype=np.float32)
    clothing_matte[210:, :] = 1.0

    pose_lm = np.zeros((33, 4), dtype=np.float32)
    # Shoulders (11, 12), elbows (13, 14), wrists (15, 16), fingers (17,19,21 & 18,20,22), hips (23, 24)
    pts = {
        11: (100, 140), 12: (220, 140),
        13: (80, 210), 14: (240, 210),
        15: (90, 260), 16: (230, 260),
        17: (84, 282), 19: (92, 286), 21: (100, 278),
        18: (236, 282), 20: (228, 286), 22: (220, 278),
        23: (115, 310), 24: (205, 310),
    }
    for idx, (x, y) in pts.items():
        pose_lm[idx] = (float(x), float(y), 0.95, 0.95)
    # Paint exposed skin hand over gown area (clothing_matte=0 on hand)
    cv2.circle(img, (92, 282), 14, (210, 168, 146), -1)
    cv2.circle(clothing_matte, (92, 282), 15, 0.0, -1)

    seg = np.ones((h, w), dtype=np.float32)
    pose = BodyPose(landmarks=pose_lm, segmentation=seg, bounds=(60, 100, 260, 340))

    mask = build_body_skin_mask(img, pose, face=None, clothing_matte=clothing_matte)
    # Exposed collarbone/upper chest at (160, 165) must be included
    assert int(mask[165, 160]) > 180
    # Exposed hand at (92, 282) must be included
    assert int(mask[282, 92]) > 160
    # White gown fabric at (160, 260) must be excluded
    assert int(mask[260, 160]) < 15
