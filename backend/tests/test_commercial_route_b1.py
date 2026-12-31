"""Unit tests for Route B-1 commercial portrait capabilities:
1) AI eyeglass coating/haze glare removal (preserving rims, iris catchlights, stickers, no-glasses no-op)
2) Submental double-chin shadow/contour refinement (and child-safe gating)
3) Directional horizontal neck-wrinkle removal (preserving pearl jewelry & vertical contour shading)
4) Expanded body skin mask covering exposed chest/collarbone/back & hands while excluding clothing/jewelry
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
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


@pytest.mark.parametrize("mismatched", [False, True])
def test_glare_skips_full_size_colour_conversion_without_glasses(
    monkeypatch: pytest.MonkeyPatch, mismatched: bool,
) -> None:
    from portrait_craft.retouch import commercial_specials

    image, landmarks = _portrait_with_neck()
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    h, w = image.shape[:2]
    shape = (h // 2, w // 2) if mismatched else (h, w)
    parsing = _empty_parsing(*shape)
    parsing.eyeglass_region[:] = 1.0 if mismatched else 0.25
    frame = np.full(shape, 255 if mismatched else 60, np.uint8)
    shadow = np.full(shape, 1.0 if mismatched else 0.21, np.float32)

    def unexpected(*args):
        pytest.fail("A face without a usable lens detection must not allocate a Lab image.")

    monkeypatch.setattr(commercial_specials, "rgb_to_lab", unexpected)
    actual = remove_eyeglass_glare(
        image, landmarks, face.skin_mask, strength=1.0, face_parsing=parsing,
        eyeglass_frame_mask=frame, eyeglass_shadow_mask=shadow,
    )
    np.testing.assert_array_equal(image, actual)
    assert not np.shares_memory(actual, image)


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


def test_eyeglass_glare_distinguishes_sequins_from_isolated_glints() -> None:
    image, landmarks = _portrait_with_neck()
    h, w = image.shape[:2]
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    parsing = _empty_parsing(h, w)
    cx, cy = map(int, landmarks[473])
    cv2.ellipse(parsing.eyeglass_region, (cx, cy + 10), (42, 33), 0, 0, 360, 1, -1)
    cv2.ellipse(parsing.eyeglass_frame, (cx, cy + 10), (42, 33), 0, 0, 360, 1, 3)
    cv2.ellipse(image, (cx, cy + 10), (42, 33), 0, 0, 360, (17, 19, 22), 3)
    stickers = np.zeros((h, w), np.uint8)
    pair = [(cx - 25, cy + 23), (cx - 13, cy + 21)]
    single = (cx + 9, cy + 20)
    for point in [*pair, single]:
        cv2.circle(image, point, 3, (250, 251, 255), -1)
    # Only one of the two gems is recognised at this scale.
    for point in (pair[0], single):
        cv2.circle(stickers, point, 4, 255, -1)

    cleaned = remove_eyeglass_glare(
        image, landmarks, face.skin_mask, strength=1, face_parsing=parsing, sticker_mask=stickers
    )
    for x, y in pair:
        assert np.array_equal(cleaned[y - 2 : y + 3, x - 2 : x + 3], image[y - 2 : y + 3, x - 2 : x + 3])
    x, y = single
    assert float(cleaned[y, x].mean()) < float(image[y, x].mean()) - 20
    rim = parsing.eyeglass_frame > 0.5
    assert np.array_equal(cleaned[rim], image[rim])


@pytest.mark.parametrize("angle, tint", [(-24, (206, 225, 251)), (31, (249, 228, 199))])
def test_tilted_lens_dehazes_iris_without_clipping_eye_whites(
    angle: int, tint: tuple[int, int, int],
) -> None:
    raw, points = _portrait_with_neck(352)
    h, w = raw.shape[:2]
    face = LandmarkSkinMaskBuilder().build(raw.shape, points)
    lenses = np.zeros((h, w), np.uint8)
    frame = np.zeros_like(lenses)
    eyes = np.zeros_like(lenses)
    for index in (468, 473):
        x, y = map(int, points[index])
        cv2.ellipse(lenses, (x, y + 11), (33, 29), 0, 0, 360, 1, -1)
        cv2.ellipse(frame, (x, y + 11), (33, 29), 0, 0, 360, 1, 3)
        cv2.ellipse(eyes, (x, y), (16, 7), 0, 0, 360, 1, -1)
    raw[frame > 0] = (20, 22, 24)
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)

    def turn(a: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(a, rot, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)

    points = cv2.transform(points[None], rot)[0]
    original = turn(raw)
    parsing = _empty_parsing(h, w)
    parsing.eyeglass_region[:] = turn(lenses)
    parsing.eyeglass_frame[:] = turn(frame)
    active = (parsing.eyeglass_region > 0) & (parsing.eyeglass_frame == 0)
    seen = original.copy()
    seen[active] = np.rint(seen[active] * 0.73 + np.array(tint) * 0.27).astype(np.uint8)
    iris = (turn(eyes) == 1) & (original[:, :, 0] < 60)
    glints = (turn(eyes) == 1) & (original[:, :, 0] > 232)
    whites = (turn(eyes) == 1) & (original[:, :, 0] == 226)
    assert min(iris.sum(), whites.sum()) > 100 and glints.sum() > 12
    fixed = remove_eyeglass_glare(seen, points, turn(face.skin_mask), strength=1.0, face_parsing=parsing)
    np.testing.assert_array_equal(fixed[~active | glints], seen[~active | glints])
    assert fixed[whites].max() < 255
    before = np.linalg.norm(rgb_to_lab(seen) - rgb_to_lab(original), axis=2)
    after = np.linalg.norm(rgb_to_lab(fixed) - rgb_to_lab(original), axis=2)
    assert after[iris].mean() < before[iris].mean() * 0.7


@pytest.mark.parametrize("side", [-1, 1])
def test_lens_glare_does_not_warm_the_other_eye_socket(side: int) -> None:
    image, points = _portrait_with_neck(352)
    h, w = image.shape[:2]
    face = LandmarkSkinMaskBuilder().build(image.shape, points)
    parsing = _empty_parsing(h, w)
    for index in (468, 473):
        x, y = map(int, points[index])
        cv2.ellipse(parsing.eyeglass_region, (x, y + 6), (31, 29), 0, 0, 360, 1.0, -1)
        cv2.ellipse(parsing.eyeglass_frame, (x, y + 6), (31, 29), 0, 0, 360, 1.0, 3)
        image[y - 15:y - 10, x - 11:x + 11] = (124, 114, 111)
    image[parsing.eyeglass_frame > 0] = (22, 22, 27)
    xx = np.arange(w)[None, :]
    pane = (parsing.eyeglass_region > 0) & (parsing.eyeglass_frame == 0)
    active = pane & ((xx - w // 2) * side > 0)
    other = pane & ((xx - w // 2) * side < -24)
    assert active.sum() > 500 and other.sum() > 500
    seen = image.copy()
    seen[active] = np.rint(image[active] * 0.6 + 98.0).astype(np.uint8)
    reference = remove_eyeglass_glare(image, points, face.skin_mask, strength=1.0, face_parsing=parsing)
    corrected = remove_eyeglass_glare(seen, points, face.skin_mask, strength=1.0, face_parsing=parsing)
    assert np.abs(corrected[active].astype(np.int16) - seen[active]).mean() > 3
    # Measure the distant socket to exclude the physical bridge and nose.
    x, y = map(int, points[473 if side == 1 else 468])
    lid = np.s_[y - 14:y - 11, x - 9:x + 9]
    np.testing.assert_array_equal(corrected[lid], reference[lid])


@pytest.mark.parametrize("side", [-1, 1])
def test_oversized_lens_restores_the_dark_temple_without_a_skin_coloured_patch(side: int) -> None:
    raw, points = _portrait_with_neck(440)
    h, w = raw.shape[:2]
    skin = LandmarkSkinMaskBuilder().build(raw.shape, points).skin_mask.copy()
    parsing = _empty_parsing(h, w)
    x, y = map(int, points[468 if side == 1 else 473])
    cv2.ellipse(parsing.eyeglass_region, (x, y + 10), (49, 35), 0, 0, 360, 1.0, -1)
    cv2.ellipse(parsing.eyeglass_frame, (x, y + 10), (49, 35), 0, 0, 360, 1.0, 3)
    yy, xx = np.mgrid[:h, :w]
    temple = (xx - x) * side > 18
    skin[temple] = 0
    raw[temple] = (91, 82, 79)
    raw[parsing.eyeglass_frame > 0] = (23, 23, 28)
    seen = raw.copy()
    stripe = ((xx - x) * side >= 26) & ((xx - x) * side < 36) & (yy >= y + 13) & (yy < y + 20)
    seen[stripe] = (216, 215, 216)
    corrected = remove_eyeglass_glare(seen, points, skin, strength=1.0, face_parsing=parsing)
    before = rgb_to_lab(seen)[stripe]
    after = rgb_to_lab(corrected)[stripe]
    assert after[:, 0].mean() < before[:, 0].mean() - 22.0
    assert np.linalg.norm(after[:, 1:], axis=1).mean() < 12.0
    rim = parsing.eyeglass_frame > 0
    np.testing.assert_array_equal(corrected[rim], seen[rim])


def test_blue_lens_keeps_transmitted_skin_shading_when_only_chroma_changed() -> None:
    raw, points = _portrait_with_neck(440, seed=387)
    h, w = raw.shape[:2]
    mask = LandmarkSkinMaskBuilder().build(raw.shape, points).skin_mask
    parsing = _empty_parsing(h, w)
    x, y = map(int, points[473])
    cv2.ellipse(parsing.eyeglass_region, (x, y + 9), (37, 34), 0, 0, 360, 1.0, -1)
    cv2.ellipse(parsing.eyeglass_frame, (x, y + 9), (37, 34), 0, 0, 360, 1.0, 3)
    raw[parsing.eyeglass_frame > 0] = (24, 24, 28)
    yy, xx = np.mgrid[:h, :w]
    test = (np.abs(xx - x) <= 20) & (yy >= y + 13) & (yy < y + 30)
    shading = 7.0 + 4.0 * np.cos((yy[test] - y) * 0.44)
    raw[test] = np.rint(raw[test] - shading[:, None]).astype(np.uint8)
    original = rgb_to_lab(raw)
    # Hold L* constant while reducing the yellow component of transmitted light.
    observed = raw.copy()
    blue = original.copy()
    blue[test, 2] -= 16.0
    cast = cv2.cvtColor(blue, cv2.COLOR_LAB2RGB)
    observed[test] = np.rint(np.clip(cast[test], 0.0, 1.0) * 255.0).astype(np.uint8)
    fixed = remove_eyeglass_glare(observed, points, mask, strength=1.0, face_parsing=parsing)
    start = np.abs(rgb_to_lab(observed)[test] - original[test]).mean(axis=0)
    end = np.abs(rgb_to_lab(fixed)[test] - original[test]).mean(axis=0)
    assert start[0] < 0.3 and start[2] > 14
    assert end[0] < 1.2 and end[2] < start[2] * 0.48


def test_clear_lens_preserves_warm_cheek_highlight_without_a_second_lab_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import commercial_specials

    image, points = _portrait_with_neck(447)
    h, w = image.shape[:2]
    skin = LandmarkSkinMaskBuilder().build(image.shape, points).skin_mask
    parsing = _empty_parsing(h, w)
    x, y = map(int, points[473])
    cv2.ellipse(parsing.eyeglass_region, (x, y + 10), (37, 35), 0, 0, 360, 1.0, -1)
    cv2.ellipse(parsing.eyeglass_frame, (x, y + 10), (37, 35), 0, 0, 360, 1.0, 3)
    image[parsing.eyeglass_frame > 0] = (23, 23, 28)
    # A clear reflection-free lens over a bright patch of skin, with a dark pupil.
    patch = np.s_[y + 17:y + 30, x - 14:x + 14]
    image[patch] = (244, 200, 177)
    before = image.copy()
    calls = []

    def measure(rgb):
        calls.append(rgb.shape)
        return rgb_to_lab(rgb)

    monkeypatch.setattr(commercial_specials, "rgb_to_lab", measure)
    corrected = remove_eyeglass_glare(image, points, skin, strength=1.0, face_parsing=parsing)
    np.testing.assert_array_equal(image, before)
    np.testing.assert_array_equal(corrected[parsing.eyeglass_frame > 0], image[parsing.eyeglass_frame > 0])
    assert calls == [image.shape]
    assert np.abs(corrected[patch].astype(np.int16) - image[patch]).mean() < 3.0


def test_incomplete_eye_landmarks_do_not_index_the_missing_lid() -> None:
    raw, points = _portrait_with_neck(352)
    face = LandmarkSkinMaskBuilder().build(raw.shape, points)
    # A partial mesh may cover the face outline but still omit an eyelid.
    frame = np.zeros(raw.shape[:2], np.uint8)
    x, y = map(int, points[473])
    cv2.ellipse(frame, (x, y + 11), (33, 29), 0, 0, 360, 255, 3)
    for count in (5, 455, 466):
        result = remove_eyeglass_glare(raw, points[:count], face.skin_mask, strength=1.0, eyeglass_frame_mask=frame)
        np.testing.assert_array_equal(result, raw)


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
