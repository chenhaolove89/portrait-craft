"""Unit & integration tests for Route B-3 commercial capabilities:
1) Session-wide global exposure & white-balance harmonization (session_balance + JobManager batch wiring)
2) Pluggable deep face identity embedder boundary (FaceEmbedder / OptionalOnnxArcFaceEmbedder) +
   yaw/glasses-tolerant zero-weight identity descriptors
3) Commercial makeup upgrades: aegyo-sal (with eye keepout & child_safe guard) and
   lipstick finishes (satin / matte / gloss)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from PIL import Image

from portrait_craft.core.models import BatchRequest, RetouchStrengths
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, LandmarkSkinMaskBuilder
from portrait_craft.retouch.identity import (
    OptionalOnnxArcFaceEmbedder,
    align_face_112,
    cluster_session_identities,
    cosine_similarity,
    extract_face_identity,
    extract_photo_identities,
)
from portrait_craft.retouch.makeup import (
    _LEFT_LOWER_LID,
    _OUTER_LIP_RING,
    _RIGHT_LOWER_LID,
    apply_manual_makeup,
)
from portrait_craft.retouch.session_balance import (
    FrameBalanceDelta,
    FrameBalanceStats,
    analyze_frame_exposure_wb,
    apply_balance_delta_to_preset,
    compute_session_exposure_wb_deltas,
)
from portrait_craft.runtime import create_container


def _synthetic_portrait(
    size: int = 380,
    *,
    luma_scale: float = 1.0,
    wb_shift: tuple[float, float, float] = (1.0, 1.0, 1.0),
    glasses: bool = False,
    yaw_compress_right: float = 1.0,
    seed: int = 301,
) -> tuple[np.ndarray, AnalyzedFace]:
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size, 3), (205, 206, 208), dtype=np.float32)
    cx, cy = size // 2, int(size * 0.52)
    rx, ry = int(size * 0.23), int(size * 0.28)
    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, (206, 166, 146), -1)

    landmarks = np.full((478, 2), (float(cx), float(cy)), dtype=np.float32)
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    for idx, angle in zip(FACE_OVAL, angles, strict=True):
        dx = np.cos(angle) * rx
        if dx > 0:
            dx *= yaw_compress_right
        landmarks[idx] = (cx + dx, cy + np.sin(angle) * ry)

    # Key canonical anchors
    landmarks[10] = (cx, cy - ry)
    landmarks[6] = (cx, cy - ry * 0.26)
    landmarks[1] = (cx, cy + ry * 0.04)
    landmarks[2] = (cx, cy + ry * 0.14)
    landmarks[4] = (cx, cy + ry * 0.05)
    landmarks[0] = (cx, cy + ry * 0.30)
    landmarks[152] = (cx, cy + ry)
    landmarks[234] = (cx - rx, cy)
    landmarks[454] = (cx + rx * yaw_compress_right, cy)
    landmarks[129] = (cx - rx * 0.16, cy + ry * 0.12)
    landmarks[358] = (cx + rx * 0.16 * yaw_compress_right, cy + ry * 0.12)
    landmarks[98] = (cx - rx * 0.12, cy + ry * 0.14)
    landmarks[327] = (cx + rx * 0.12 * yaw_compress_right, cy + ry * 0.14)
    landmarks[172] = (cx - rx * 0.78, cy + ry * 0.45)
    landmarks[397] = (cx + rx * 0.78 * yaw_compress_right, cy + ry * 0.45)
    landmarks[54] = (cx - rx * 0.74, cy - ry * 0.62)
    landmarks[284] = (cx + rx * 0.74 * yaw_compress_right, cy - ry * 0.62)

    # Eyes + explicit lower lid arcs (MediaPipe RIGHT_EYE = viewer-left, LEFT_EYE = viewer-right)
    left_ex, left_ey = cx - int(rx * 0.42), cy - int(ry * 0.14)
    right_ex, right_ey = cx + int(rx * 0.42 * yaw_compress_right), cy - int(ry * 0.14)
    for conn, ex, ey, lower_arc in (
        (FACEMESH_RIGHT_EYE, left_ex, left_ey, _LEFT_LOWER_LID),
        (FACEMESH_LEFT_EYE, right_ex, right_ey, _RIGHT_LOWER_LID),
    ):
        pts = sorted({i for e in conn for i in e})
        e_ang = np.linspace(0, 2 * np.pi, len(pts), endpoint=False)
        for i, a in zip(pts, e_ang, strict=True):
            landmarks[i] = (ex + np.cos(a) * 16.0, ey + np.sin(a) * 7.0)
        # Ensure lower lid arc follows actual lower ellipse arc cleanly from inner to outer
        for k, idx in enumerate(lower_arc):
            t = k / max(1, len(lower_arc) - 1)
            lx = ex + (16.0 - 32.0 * t) if ex < cx else ex + (-16.0 + 32.0 * t)
            ly = ey + 7.0 * np.sin(np.pi * t)
            landmarks[idx] = (lx, ly)
        cv2.ellipse(canvas, (ex, ey), (16, 7), 0, 0, 360, (38, 30, 28), -1)

    for conn, bx, by in (
        (FACEMESH_RIGHT_EYEBROW, left_ex, left_ey - 18),
        (FACEMESH_LEFT_EYEBROW, right_ex, right_ey - 18),
    ):
        pts = sorted({i for e in conn for i in e})
        b_ang = np.linspace(0, np.pi, len(pts))
        for i, a in zip(pts, b_ang, strict=True):
            landmarks[i] = (bx + np.cos(a) * 20.0, by - np.sin(a) * 5.0)

    # Lips with realistic highlight gradient for satin/matte/gloss testing
    lip_cy = cy + int(ry * 0.42)
    lip_pts = sorted({i for e in FACEMESH_LIPS for i in e})
    l_ang = np.linspace(0, 2 * np.pi, len(lip_pts), endpoint=False)
    for i, a in zip(lip_pts, l_ang, strict=True):
        landmarks[i] = (cx + np.cos(a) * 28.0, lip_cy + np.sin(a) * 11.0)
    for k, idx in enumerate(_OUTER_LIP_RING):
        a = -np.pi + 2 * np.pi * k / len(_OUTER_LIP_RING)
        landmarks[idx] = (cx + np.cos(a) * 28.0, lip_cy + np.sin(a) * 11.0)
    landmarks[61] = (cx - 28.0, float(lip_cy))
    landmarks[291] = (cx + 28.0, float(lip_cy))
    cv2.ellipse(canvas, (cx, lip_cy), (28, 11), 0, 0, 360, (176, 102, 104), -1)
    # Add natural lip-belly specular highlight
    cv2.ellipse(canvas, (cx, lip_cy + 2), (12, 4), 0, 0, 360, (212, 154, 156), -1)

    if glasses:
        cv2.rectangle(canvas, (left_ex - 26, left_ey - 16), (left_ex + 24, left_ey + 18), (24, 24, 26), 3)
        cv2.rectangle(canvas, (right_ex - 24, right_ey - 16), (right_ex + 26, right_ey + 18), (24, 24, 26), 3)
        cv2.line(canvas, (left_ex + 24, left_ey - 4), (right_ex - 24, right_ey - 4), (24, 24, 26), 3)

    noise = rng.normal(0.0, 1.5, (size, size, 1)).astype(np.float32)
    canvas = (canvas + noise) * float(luma_scale)
    canvas[:, :, 0] *= wb_shift[0]
    canvas[:, :, 1] *= wb_shift[1]
    canvas[:, :, 2] *= wb_shift[2]
    image = np.clip(canvas, 0, 255).astype(np.uint8)
    face = LandmarkSkinMaskBuilder().build(image.shape, landmarks)
    return image, face


@pytest.mark.parametrize("edge", [85, 230])
@pytest.mark.parametrize("shape", [(192, 288), (972, 648)])
def test_session_wb_keeps_skin_out_of_sparse_neutral_samples(edge: int, shape: tuple[int, int]) -> None:
    h, w = shape
    photo = np.full((h, w, 3), (25, 66, 170), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = edge
    mask[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 255
    photo[mask > 0] = (195, 160, 139)
    face = AnalyzedFace(np.zeros((478, 2), np.float32), mask, (w // 4, h // 4, 3 * w // 4, 3 * h // 4))
    measured = analyze_frame_exposure_wb("close", photo, [face])
    assert measured.has_face and not measured.has_neutral
    anchor = FrameBalanceStats("card", measured.effective_ev + 0.7, 3.0, -6.0, True)
    deltas = compute_session_exposure_wb_deltas([anchor, measured], anchor_index=0, strength=1)
    assert deltas["card"] == FrameBalanceDelta(0, 0, 0)
    assert deltas["close"] == FrameBalanceDelta(0.7, 0, 0)

    photo[: h // 8] = (189, 190, 188)
    with_card = analyze_frame_exposure_wb("close", photo, [face])
    assert with_card.has_neutral and abs(with_card.neutral_b) < 2
    balanced = compute_session_exposure_wb_deltas([anchor, with_card], anchor_index=0)
    assert balanced["close"].delta_temperature < -0.1


def test_session_wb_missing_neutral_does_not_vote_or_anchor() -> None:
    valid = [FrameBalanceStats("a", -2, 1, 5, True), FrameBalanceStats("b", -2, 3, 9, True)]
    missing = FrameBalanceStats("missing", -3, 0, 0, True, has_neutral=False)
    expected = compute_session_exposure_wb_deltas(valid)
    combined = compute_session_exposure_wb_deltas([missing, *valid])
    assert all(combined[k] == v for k, v in expected.items())
    assert combined["missing"] == FrameBalanceDelta(0.65, 0, 0)
    anchored = compute_session_exposure_wb_deltas([missing, *valid], anchor_index=0)
    assert anchored["missing"] == FrameBalanceDelta(0, 0, 0)
    assert anchored["a"] == anchored["b"] == FrameBalanceDelta(-0.65, 0, 0)
    # A grey card is a valid observation, unlike the missing one above.
    grey = FrameBalanceStats("grey", -3, 0, 0, True)
    assert compute_session_exposure_wb_deltas([grey, *valid], anchor_index=0)["a"].delta_temperature < 0


def test_session_wb_does_not_force_unmetered_faces_into_one_of_two_light_setups() -> None:
    from portrait_craft.retouch.session_balance import session_lighting_groups

    warm = [FrameBalanceStats(f"warm{i}", -3, 4, 12, True) for i in range(2)]
    cool = [FrameBalanceStats(f"cool{i}", -1, 1, -4, True) for i in range(2)]
    unknown = [FrameBalanceStats(f"other{i}", -2.5, 0, 0, True, has_neutral=False) for i in range(2)]
    frames = warm + unknown + cool
    labels = session_lighting_groups(frames)
    assert labels == session_lighting_groups(frames[::-1])
    assert labels["warm0"] == labels["warm1"] != labels["cool0"] == labels["cool1"]
    assert len(set(labels.values())) == 4
    assert set(compute_session_exposure_wb_deltas(frames).values()) == {FrameBalanceDelta(0, 0, 0)}


@pytest.mark.parametrize("drift", [-13.0, -2.0, 2.0, 13.0])
def test_session_temperature_only_never_adds_a_magenta_or_green_cast(drift: float) -> None:
    from portrait_craft.core.edit_settings import ColorAdjustments
    from portrait_craft.retouch.adjustments import _adjust_color
    from portrait_craft.retouch.tonal_math import rgb_to_lab_float

    target = FrameBalanceStats("card", -2, 0.4, 0, True)
    photo = FrameBalanceStats("frame", -2, 0.4, drift, True)
    move = compute_session_exposure_wb_deltas([target, photo], anchor_index=0)["frame"]
    assert move.delta_temperature * drift < 0 and abs(move.delta_temperature) <= 0.28
    assert 10 * move.delta_tint + 2.5 * move.delta_temperature == pytest.approx(0, abs=0.001)
    patch = np.full((28, 40, 3), (0.72, 0.55, 0.43), np.float32)
    settings = ColorAdjustments(temperature=move.delta_temperature, tint=move.delta_tint)
    shift = rgb_to_lab_float(_adjust_color(patch, settings)) - rgb_to_lab_float(patch)
    assert np.max(abs(shift[..., 1])) < 0.01
    assert np.median(shift[..., 2]) == pytest.approx(20 * move.delta_temperature, abs=0.01)


@pytest.mark.parametrize("anchor_index", [None, 0])
def test_session_balance_respects_faces_when_only_the_background_changes(anchor_index: int | None) -> None:
    photo, face = _synthetic_portrait(320)
    shots = []
    for grey in (59, 141, 231):
        frame = photo.copy()
        frame[face.skin_mask == 0] = grey
        shots.append(analyze_frame_exposure_wb(str(grey), frame, [face]))
    assert shots[2].effective_ev - shots[0].effective_ev > 0.9
    assert all(item.skin_ev is not None for item in shots)
    aligned = compute_session_exposure_wb_deltas(shots, strength=0.9, anchor_index=anchor_index)
    assert all(move.delta_exposure == 0 for move in aligned.values())


def test_session_balance_only_limits_exposure_when_skin_readings_are_reliable() -> None:
    reference = FrameBalanceStats("ref", -2, 0, 0, True, skin_ev=-1.25)
    darker = FrameBalanceStats("dark", -3, 0, 0, True, skin_ev=-1.50)
    brighter = FrameBalanceStats("bright", -3, 0, 0, True, skin_ev=-1.0)
    no_face = FrameBalanceStats("other", -3, 0, 0, False)
    moves = compute_session_exposure_wb_deltas([reference, darker, brighter, no_face], strength=0.8, anchor_index=0)
    assert moves["dark"].delta_exposure == 0.2
    assert moves["bright"].delta_exposure == 0
    assert moves["other"].delta_exposure == 0.8
    assert moves["ref"].delta_exposure == 0


@pytest.mark.parametrize("size,level", [(4, 176), (62, 24), (62, 250)])
def test_session_balance_ignores_tiny_clipped_or_unlit_skin_samples(size: int, level: int) -> None:
    frame = np.full((196, 288, 3), 133, dtype=np.uint8)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    frame[:size, :size] = level
    mask[:size, :size] = 255
    face = AnalyzedFace(np.zeros((478, 2), np.float32), mask, (0, 0, size, size))
    stats = analyze_frame_exposure_wb("edge", frame, [face])
    assert stats.skin_ev is None


def test_session_ambient_samples_exclude_faces_and_do_not_retain_images() -> None:
    from portrait_craft.retouch.session_balance import _ambient_samples, _ambient_shift

    light = np.linspace(30, 81, 96, dtype=np.float32)
    lab = np.empty((96, 144, 3), dtype=np.float32)
    lab[..., 0] = light[:, None]
    lab[..., 1:] = (4.0, -3.0)
    neutral = np.ones(lab.shape[:2], dtype=bool)
    neutral[:, :62] = False
    snapshot = lab.copy()
    a = _ambient_samples(lab, neutral, neutral)
    assert type(a) is bytes and len(a) <= 1024
    np.testing.assert_array_equal(lab, snapshot)
    lab[~neutral] = (93.0, 26.0, 21.0)
    assert _ambient_samples(lab, neutral, neutral) == a
    lab[neutral] += np.array([10.0, 1.25, -3.0], dtype=np.float32)
    b = _ambient_samples(lab, neutral, neutral)
    assert _ambient_shift(a, b) == (1.25, -3)
    assert _ambient_shift(a, _ambient_samples(lab[::-1], neutral, neutral)) is None
    lab[::2, :, 1] += 14
    lab[48:, :, 1] += 10
    assert _ambient_shift(a, _ambient_samples(lab, neutral, neutral)) is None
    assert not _ambient_samples(lab[:20], neutral[:20], neutral[:20])
    assert not _ambient_samples(lab, np.zeros_like(neutral), neutral)
    assert _ambient_shift(b"", a) is None


def test_session_pairs_scene_only_and_portrait_meters_without_fake_skin() -> None:
    from portrait_craft.retouch.session_balance import _ambient_samples, _ambient_shift

    lab = np.zeros((160, 224, 3), np.float32)
    lab[..., 0] = np.linspace(31, 81, 160)[:, None]
    skin = np.zeros(lab.shape[:2], dtype=bool)
    skin[55:92, 75:134] = True
    valid = ~skin
    empty = np.zeros_like(skin)
    scene = _ambient_samples(lab, valid, valid)
    assert scene == _ambient_samples(lab, valid, valid, empty)
    portrait = _ambient_samples(lab, valid, valid, skin)
    assert len(scene) < len(portrait) <= 1024 and portrait.startswith(scene)
    lab[..., 1:] = (1.25, -3.0)
    lab[skin] = (64, 10, 12)
    shifted = _ambient_samples(lab, valid, valid, skin)
    assert _ambient_shift(scene, shifted) == (1.25, -3)
    assert _ambient_shift(shifted, scene) == (-1.25, 3)
    assert _ambient_shift(scene, portrait) == (0, 0)
    for malformed in (scene[:-1], scene + b"0", portrait[:-1], portrait + b"0"):
        assert _ambient_shift(shifted, malformed) is None
        assert _ambient_shift(malformed, scene) is None


def test_session_measures_drift_at_shared_points_without_forcing_one_frame_as_anchor() -> None:
    from portrait_craft.retouch.session_balance import _ambient_samples

    def frame(key: str, ev: float, offset: float, metered: float) -> FrameBalanceStats:
        lab = np.zeros((80, 80, 3), dtype=np.float32)
        lab[..., 0] = np.linspace(24, 77, 80, dtype=np.float32) + 10 * ev
        lab[..., 2] = offset
        valid = np.ones(lab.shape[:2], dtype=bool)
        ambient = _ambient_samples(lab, valid, valid)
        return FrameBalanceStats(key, ev, 0, metered, True, ambient=ambient)

    # The two images include different amounts of bright grey and beige.
    # The common samples differ by just two Lab b* units.
    pair = [frame("left", -1.0, 2, 8), frame("right", -0.5, 0, 1)]
    d = compute_session_exposure_wb_deltas(pair, strength=1)
    assert d == compute_session_exposure_wb_deltas(pair[::-1], strength=1)
    assert d["left"].delta_temperature == -0.05
    assert d["right"].delta_temperature == 0.05
    anchored = compute_session_exposure_wb_deltas(pair, strength=1, anchor_index=1)
    assert anchored["right"] == FrameBalanceDelta(0, 0, 0)
    assert anchored["left"].delta_temperature == -0.1


def test_session_wb_incomplete_scene_matches_do_not_tint_the_steady_pair() -> None:
    from portrait_craft.retouch.session_balance import _ambient_samples

    lab = np.zeros((96, 96, 3), dtype=np.float32)
    lab[..., 0] = np.linspace(27, 81, 96, dtype=np.float32)
    valid = np.ones(lab.shape[:2], dtype=bool)
    steady = _ambient_samples(lab, valid, valid)
    lab[..., 2] = 4
    warm = _ambient_samples(lab, valid, valid)
    for steady_ev, missing_ev, warm_ev in [
        (-1.0, -0.9, -1.1), (-1.1, -1.0, -0.95), (-1.0, -1.0, -1.1), (-1.0, -0.9, -0.95),
    ]:
        shots = [
            FrameBalanceStats("baseline", steady_ev, 0, 0, True, ambient=steady),
            FrameBalanceStats("different-crop", missing_ev, 0, 0, True),
            FrameBalanceStats("warm", warm_ev, 0, 8, True, ambient=warm),
        ]
        moves = compute_session_exposure_wb_deltas(shots, strength=1)
        assert moves == compute_session_exposure_wb_deltas(shots[::-1], strength=1)
        assert moves["baseline"].delta_temperature == moves["different-crop"].delta_temperature == 0
        assert moves["warm"].delta_temperature == -0.2
        chosen = compute_session_exposure_wb_deltas(shots, strength=1, anchor_index=2)
        assert chosen["warm"].delta_temperature == 0
        assert chosen["baseline"].delta_temperature == 0.2


def test_session_drift_across_camera_shift_rejects_changed_background() -> None:
    from portrait_craft.retouch.session_balance import _ambient_samples, _ambient_shift

    x, y = np.meshgrid(np.arange(240), np.arange(160))
    lab = np.zeros((160, 240, 3), np.float32)
    lab[..., 0] = 40 + 0.18 * y + np.where(x % 10 < 5, -12, 12)
    lab[..., 1] = np.where(x % 10 < 5, -6, 8)
    lab[..., 2] = np.where(x % 10 < 5, -4, 4)
    mask = np.ones((160, 240), dtype=bool)
    ref = _ambient_samples(lab, mask, mask)
    moved = np.roll(lab, 5, axis=1) + np.array([8, -1.0, 2.0], np.float32)
    assert _ambient_shift(ref, _ambient_samples(moved, mask, mask)) == (-1.0, 2.0)
    assert _ambient_shift(ref, _ambient_samples(moved[::-1], mask, mask)) is None
    moved[:, :120, 1] += 11
    assert _ambient_shift(ref, _ambient_samples(moved, mask, mask)) is None


@pytest.mark.parametrize("change", ["background", "face", "both", "relocated"])
@pytest.mark.parametrize("background", ["gradient", "seamless"])
def test_session_wb_checks_shared_illumination_in_repeated_portraits(change: str, background: str) -> None:
    from portrait_craft.retouch.tonal_math import lab_to_rgb

    lab = np.zeros((180, 220, 3), np.float32)
    lab[..., 0] = np.linspace(32, 82, lab.shape[0])[:, None] if background == "gradient" else 68.0
    first = np.zeros(lab.shape[:2], np.uint8)
    first[53:130, 30:84] = 255
    second = np.roll(first, 86, axis=1) if change == "relocated" else first

    def meter(key: str, skin: np.ndarray, wall: float, face: float) -> FrameBalanceStats:
        shot = lab.copy()
        shot[..., 2] = wall
        shot[skin > 0] = (58.0, 12.0, 14.0 + face)
        x, y, w, h = cv2.boundingRect(skin)
        bounds = x, y, x + w, y + h
        detail = AnalyzedFace(np.zeros((478, 2), np.float32), skin, bounds)
        return analyze_frame_exposure_wb(key, lab_to_rgb(shot), [detail])

    ref = meter("ref", first, 0, 0)
    altered = meter("altered", second, 0 if change == "face" else 4, 3 if change in {"face", "both"} else 0)
    assert len(ref.ambient) <= 1024 and ref.has_neutral and altered.has_neutral
    d = compute_session_exposure_wb_deltas([ref, altered], strength=1, anchor_index=0)
    assert d["ref"] == FrameBalanceDelta(0, 0, 0)
    if change in {"background", "face"}:
        assert d["altered"].delta_temperature == d["altered"].delta_tint == 0
    else:
        assert d["altered"].delta_temperature < -0.1


@pytest.mark.parametrize("scene", ["blank_sky", "moving_edge", "different", "unchanged"])
def test_shared_light_ignores_featureless_regions_and_small_camera_motion(scene: str) -> None:
    from portrait_craft.retouch.session_balance import _ambient_samples, _ambient_shift

    h, w = 200, 300
    lab = np.zeros((h, w, 3), np.float32)
    lab[..., 0] = np.linspace(35, 68, w, dtype=np.float32)
    if scene == "blank_sky":
        lab[:90, :, 0] = 100
    skin = np.zeros((h, w), bool)
    skin[111:158, 94:157] = True
    lab[skin] = [63, 14, 13]

    def meter(image: np.ndarray) -> bytes:
        valid = ~skin & (image[..., 0] < 95)
        return _ambient_samples(image, valid, ~skin, skin)

    other = lab.copy()
    if scene != "unchanged":
        other[..., 0] = np.minimum(other[..., 0] + 6, 100)
    other[skin] = [69, 15, 16]
    if scene == "moving_edge":
        other[:20, :, 0] = 25
    if scene == "different":
        other[~skin, 0] = lab[:, ::-1][~skin, 0]
    result = _ambient_shift(meter(lab), meter(other))
    if scene in {"moving_edge", "blank_sky"}:
        assert result == (1.0, 3.0)
    else:
        assert result is None or result == (0.0, 0.0)


def test_session_pairs_use_the_same_cutoffs_if_highlights_change_size() -> None:
    # A lightly coloured wall is valid for comparing two frames, while
    # the absolute white estimate should prefer the brighter grey card.
    from portrait_craft.retouch.tonal_math import lab_to_rgb

    lab = np.zeros((160, 224, 3), np.float32)
    lab[..., 0] = np.linspace(31, 81, lab.shape[0])[:, None]
    lab[..., 2] = 27
    lab[:, :14, 2] = 0
    frame = lab_to_rgb(lab)
    stat = analyze_frame_exposure_wb("studio", frame)
    assert stat.has_neutral and abs(stat.neutral_b) < 1.0
    assert len(stat.ambient) == 944
    assert np.count_nonzero(np.frombuffer(stat.ambient, dtype=np.int8, count=768).reshape(-1, 3)[:, 0]) >= 240
    lab[:, 14:, 2] -= 3
    other = analyze_frame_exposure_wb("other", lab_to_rgb(lab))
    move = compute_session_exposure_wb_deltas([stat, other], strength=1, anchor_index=0)["other"]
    assert move.delta_temperature == pytest.approx(0.15, abs=0.02)


@pytest.mark.parametrize("cast", [-4.0, 0.0, 4.0])
def test_session_bright_skin_does_not_mistake_channel_clipping_for_a_cast(cast: float) -> None:
    from portrait_craft.retouch.tonal_math import lab_to_rgb

    scene = np.zeros((160, 240, 3), np.float32)
    scene[..., 0] = np.linspace(28, 67, 160)[:, None]
    mask = np.zeros(scene.shape[:2], np.uint8)
    mask[46:119, 91:152] = 255
    face = AnalyzedFace(np.zeros((478, 2), np.float32), mask, (91, 46, 152, 119))
    scene[mask > 0] = (70, 19, 18)
    before = lab_to_rgb(scene)
    scene[..., 0] += 15
    scene[..., 2] += cast
    after = lab_to_rgb(scene)
    assert np.max(before[mask > 0]) < 252 <= np.max(after[mask > 0])
    ref = analyze_frame_exposure_wb("neutral", before, [face])
    high = analyze_frame_exposure_wb("high", after, [face])
    assert high.skin_ev is not None and high.has_neutral
    for frames, index in [([ref, high], 0), ([high, ref], 1)]:
        adjusted = compute_session_exposure_wb_deltas(frames, strength=0.65, anchor_index=index)
        assert adjusted["neutral"] == FrameBalanceDelta(0, 0, 0)
        move = adjusted["high"]
        assert move.delta_exposure < -0.2
        assert move.delta_temperature == pytest.approx(-cast * 0.65 / 20, abs=0.015)
        assert move.delta_tint + move.delta_temperature * 0.25 == pytest.approx(0, abs=0.01)


def test_session_clipped_highlights_are_not_ambient_white_references() -> None:
    photo = np.full((80, 120, 3), (255, 244, 226), dtype=np.uint8)
    clipped = analyze_frame_exposure_wb("clipped", photo)
    assert not clipped.has_neutral and not clipped.ambient
    photo[:, :8] = 150
    valid = analyze_frame_exposure_wb("card", photo)
    assert valid.has_neutral and abs(valid.neutral_b) < 0.1


@pytest.mark.parametrize(
    ("highlight", "complexion", "direction"),
    [((217, 243, 255), (166, 152, 145), 1), ((255, 242, 216), (194, 152, 115), -1)],
)
def test_clipped_background_never_uses_facial_features_as_a_grey_card(
    highlight: tuple[int, int, int], complexion: tuple[int, int, int], direction: int,
) -> None:
    mask = np.zeros((160, 200), np.uint8)
    mask[30:130, 66:135] = 255
    mask[55:65, 75:125] = 0
    detail = AnalyzedFace(np.zeros((478, 2), np.float32), mask, (66, 30, 135, 130))

    def read(name: str, wall: tuple[int, int, int], face: tuple[int, int, int]) -> FrameBalanceStats:
        photo = np.full((*mask.shape, 3), wall, np.uint8)
        photo[mask > 0] = face
        photo[55:65, 75:125] = (219, 195, 190)
        return analyze_frame_exposure_wb(name, photo, [detail])

    base = (180, 152, 132)
    ref = read("ref", (179, 179, 179), base)
    steady = read("steady", highlight, base)
    moved = read("moved", highlight, complexion)
    assert ref.has_neutral and not steady.has_neutral and not moved.has_neutral
    assert not moved.ambient and not steady.ambient
    paired = compute_session_exposure_wb_deltas([ref, steady, moved], strength=1)
    for key in ("ref", "steady"):
        assert paired[key].delta_temperature == paired[key].delta_tint == 0
    assert 0.05 < direction * paired["moved"].delta_temperature <= 0.225
    assert abs(paired["moved"].delta_tint + 0.25 * paired["moved"].delta_temperature) < 0.0001
    anchored = compute_session_exposure_wb_deltas([ref, steady, moved], strength=1, anchor_index=2)
    assert all(z.delta_temperature == z.delta_tint == 0 for z in anchored.values())
    blown = read("blown", (255, 255, 232), complexion)
    assert not blown.has_neutral
    assert compute_session_exposure_wb_deltas([ref, blown])["blown"].delta_temperature == 0


def test_mixed_lighting_preserves_each_look_and_only_corrects_within_it() -> None:
    warm = [FrameBalanceStats(f"warm{i}", -3.1, 4.0, 10.0, True) for i in range(2)]
    cool = [FrameBalanceStats(f"cool{i}", -1.9, -1.0, -3.0, True) for i in range(2)]
    frames = [warm[0], cool[0], warm[1], cool[1]]
    zero = FrameBalanceDelta(0, 0, 0)
    assert compute_session_exposure_wb_deltas(frames) == {f.photo_id: zero for f in frames}
    warm.append(FrameBalanceStats("warm2", -2.9, 5.0, 11.0, True))
    cool.append(FrameBalanceStats("cool2", -2.1, -2.0, -4.0, True))
    expected = compute_session_exposure_wb_deltas(warm) | compute_session_exposure_wb_deltas(cool)
    assert expected["warm2"].delta_exposure < 0 < expected["cool2"].delta_exposure
    assert compute_session_exposure_wb_deltas(list(reversed(warm + cool))) == expected
    anchored = compute_session_exposure_wb_deltas(warm + cool, anchor_index=2)
    assert anchored == compute_session_exposure_wb_deltas(warm, anchor_index=2) | compute_session_exposure_wb_deltas(cool)


def test_exposure_jitter_and_one_color_outlier_still_share_one_reference() -> None:
    frames = [FrameBalanceStats(str(i), ev, 0, 0, True) for i, ev in enumerate((-3, -3, -1, -1))]
    deltas = compute_session_exposure_wb_deltas(frames)
    assert deltas["0"].delta_exposure > 0 > deltas["2"].delta_exposure
    frames.append(FrameBalanceStats("outlier", -4, 2, 15, True))
    assert compute_session_exposure_wb_deltas(frames)["outlier"].delta_exposure > 0


def test_session_exposure_wb_balance_converges_and_zero_is_noop() -> None:
    dark_warm, face_a = _synthetic_portrait(luma_scale=0.68, wb_shift=(1.10, 1.0, 0.88), seed=310)
    mid_ref, face_b = _synthetic_portrait(luma_scale=1.00, wb_shift=(1.00, 1.0, 1.00), seed=311)
    bright_cool, face_c = _synthetic_portrait(luma_scale=1.18, wb_shift=(0.90, 1.0, 1.12), seed=312)

    stats = [
        analyze_frame_exposure_wb("dark_warm", dark_warm, [face_a]),
        analyze_frame_exposure_wb("mid_ref", mid_ref, [face_b]),
        analyze_frame_exposure_wb("bright_cool", bright_cool, [face_c]),
    ]
    assert stats[0].effective_ev < stats[1].effective_ev < stats[2].effective_ev
    assert stats[0].neutral_b > stats[1].neutral_b > stats[2].neutral_b

    # Strength 0 and single-frame are strict no-ops
    assert compute_session_exposure_wb_deltas(stats, strength=0.0) == {}
    assert compute_session_exposure_wb_deltas(stats[:1], strength=0.7) == {}

    deltas = compute_session_exposure_wb_deltas(stats, strength=0.75)
    assert deltas["dark_warm"].delta_exposure > 0.20
    assert deltas["bright_cool"].delta_exposure < -0.10
    assert abs(deltas["mid_ref"].delta_exposure) < 0.05
    # Warm frame gets cooler negative temp delta; cool frame gets warmer positive temp delta
    assert deltas["dark_warm"].delta_temperature < -0.05
    assert deltas["bright_cool"].delta_temperature > 0.05

    base_preset = get_preset("natural_portrait")
    assert apply_balance_delta_to_preset(base_preset, None) is base_preset
    adjusted = apply_balance_delta_to_preset(base_preset, deltas["dark_warm"])
    assert adjusted.adjustments.color.exposure > base_preset.adjustments.color.exposure
    assert adjusted.adjustments.color.temperature < base_preset.adjustments.color.temperature


@pytest.mark.asyncio
async def test_batch_job_session_exposure_wb_sync_reduces_luma_spread(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_off = tmp_path / "out_off"
    out_on = tmp_path / "out_on"
    src_dir.mkdir()

    imgs = {
        "frame_dark.png": _synthetic_portrait(240, luma_scale=0.65, wb_shift=(1.08, 1.0, 0.90), seed=321)[0],
        "frame_mid.png": _synthetic_portrait(240, luma_scale=0.95, wb_shift=(1.00, 1.0, 1.00), seed=322)[0],
        "frame_bright.png": _synthetic_portrait(240, luma_scale=1.18, wb_shift=(0.92, 1.0, 1.08), seed=323)[0],
    }
    for name, arr in imgs.items():
        Image.fromarray(arr).save(src_dir / name)

    container = create_container(
        read_roots=[src_dir],
        write_roots=[out_off, out_on],
    )
    manager = container.job_manager

    job_off = await manager.submit_batch(
        BatchRequest(
            input_dir=str(src_dir),
            output_dir=str(out_off),
            preset="natural_family",
            create_psd=False,
            create_proof=False,
            session_exposure_wb_sync=False,
        )
    )
    res_off = await manager.wait_for_job(job_off.job_id, timeout=60.0)
    assert res_off.status == "completed"

    job_on = await manager.submit_batch(
        BatchRequest(
            input_dir=str(src_dir),
            output_dir=str(out_on),
            preset="natural_family",
            create_psd=False,
            create_proof=False,
            session_exposure_wb_sync=True,
            session_exposure_wb_strength=0.80,
        )
    )
    res_on = await manager.wait_for_job(job_on.job_id, timeout=60.0)
    assert res_on.status == "completed"

    def _luma_std(job_res) -> float:
        means = []
        for item in job_res.results:
            assert item.output_export_path is not None
            arr = np.asarray(Image.open(item.output_export_path).convert("RGB"), dtype=np.float32)
            means.append(float(arr.mean()))
        return float(np.std(means))

    assert _luma_std(res_on) < _luma_std(res_off) * 0.72


class _StubFaceEmbedder:
    """Deterministic stub proving pluggable deep FaceEmbedder boundary takes priority when provided."""

    def __init__(self, vectors_by_mean_bucket: dict[bool, np.ndarray]) -> None:
        self._vectors = vectors_by_mean_bucket

    @property
    def name(self) -> str:
        return "stub-arcface"

    def embed(self, image: np.ndarray, face: AnalyzedFace) -> np.ndarray | None:
        aligned = align_face_112(image, face)
        assert aligned is not None and aligned.shape == (112, 112, 3)
        return self._vectors[float(image.mean()) > 160.0].copy()


def test_identity_pluggable_embedder_and_yaw_glasses_robustness() -> None:
    img_front, face_front = _synthetic_portrait(360, glasses=False, yaw_compress_right=1.0, seed=330)
    img_glasses, face_glasses = _synthetic_portrait(360, glasses=True, yaw_compress_right=0.68, seed=331)

    aligned = align_face_112(img_front, face_front)
    assert aligned is not None and aligned.shape == (112, 112, 3) and aligned.dtype == np.uint8

    # Missing ONNX file returns None cleanly and falls back to zero-weight descriptors
    absent = OptionalOnnxArcFaceEmbedder(model_path=None)
    assert absent.embed(img_front, face_front) is None

    feat_front = extract_face_identity(img_front, face_front, 0, embedder=absent)
    feat_glasses = extract_face_identity(img_glasses, face_glasses, 0, embedder=absent)
    sim = cosine_similarity(feat_front.embedding, feat_glasses.embedding)
    assert sim > 0.68

    # Pluggable deep FaceEmbedder cleanly separates two distinct identities across exposure changes
    vec_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vec_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    stub = _StubFaceEmbedder({True: vec_a, False: vec_b})
    bright_img, bright_face = _synthetic_portrait(360, luma_scale=1.05, seed=332)
    dark_img, dark_face = _synthetic_portrait(360, luma_scale=0.55, seed=333)
    p1 = extract_photo_identities("p1", bright_img, [bright_face], embedder=stub)
    p2 = extract_photo_identities("p2", dark_img, [dark_face], embedder=stub)
    clustered = cluster_session_identities([p1, p2], similarity_threshold=0.70)
    assert len(clustered.clusters) == 2


def test_aegyo_sal_and_lipstick_finishes_behave_accurately() -> None:
    image, face = _synthetic_portrait(380, seed=340)
    fw = float(face.bounds[2] - face.bounds[0])
    cx, cy = 190, int(380 * 0.52)
    rx, ry = int(380 * 0.23), int(380 * 0.28)
    left_ex, left_ey = cx - int(rx * 0.42), cy - int(ry * 0.14)
    lip_cy = cy + int(ry * 0.42)

    # Zero sliders must be bit-exact no-op
    zero_s = RetouchStrengths(lipstick=0.0, blush=0.0, eyeshadow=0.0, aegyo_sal=0.0, contour=0.0)
    np.testing.assert_array_equal(
        apply_manual_makeup(image, face.landmarks, face.skin_mask, zero_s, face_width=fw),
        image,
    )

    # child_safe strictly suppresses aegyo_sal
    aegyo_s = RetouchStrengths(aegyo_sal=0.75)
    np.testing.assert_array_equal(
        apply_manual_makeup(image, face.landmarks, face.skin_mask, aegyo_s, face_width=fw, child_safe=True),
        image,
    )

    # Adult aegyo_sal lifts lower-lid cushion while keeping dark pupil/eyeball untouched
    aegyo_out = apply_manual_makeup(image, face.landmarks, face.skin_mask, aegyo_s, face_width=fw, child_safe=False)
    cushion_y = left_ey + int(round(fw * 0.036)) + 5
    before_cushion = float(image[cushion_y - 2 : cushion_y + 3, left_ex - 6 : left_ex + 7].mean())
    after_cushion = float(aegyo_out[cushion_y - 2 : cushion_y + 3, left_ex - 6 : left_ex + 7].mean())
    assert after_cushion > before_cushion + 1.5

    eye_diff = np.abs(aegyo_out[left_ey - 3 : left_ey + 4, left_ex - 6 : left_ex + 7].astype(np.float32) - image[left_ey - 3 : left_ey + 4, left_ex - 6 : left_ex + 7].astype(np.float32)).mean()
    assert eye_diff < 0.8

    # Lipstick finishes: matte suppresses lip specular peak; gloss boosts lip-belly specular above satin
    matte = apply_manual_makeup(
        image, face.landmarks, face.skin_mask,
        RetouchStrengths(lipstick=0.80, lipstick_shade="crimson", lipstick_finish="matte"),
        face_width=fw,
    )
    satin = apply_manual_makeup(
        image, face.landmarks, face.skin_mask,
        RetouchStrengths(lipstick=0.80, lipstick_shade="crimson", lipstick_finish="satin"),
        face_width=fw,
    )
    gloss = apply_manual_makeup(
        image, face.landmarks, face.skin_mask,
        RetouchStrengths(lipstick=0.80, lipstick_shade="crimson", lipstick_finish="gloss"),
        face_width=fw,
    )
    belly_slice = (slice(lip_cy - 1, lip_cy + 5), slice(cx - 10, cx + 10))
    matte_peak = float(np.percentile(matte[belly_slice], 92))
    satin_peak = float(np.percentile(satin[belly_slice], 92))
    gloss_peak = float(np.percentile(gloss[belly_slice], 92))
    assert matte_peak < satin_peak - 3.0
    assert gloss_peak > satin_peak + 3.0
