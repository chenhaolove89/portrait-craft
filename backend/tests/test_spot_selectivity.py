"""Regression tests for selective skin corrections and overlapping hand detections."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from portrait_craft.retouch.face import FACE_OVAL, MediaPipeFaceAnalyzer
from portrait_craft.retouch.skin_spots import repair_skin_spots


def _scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lab = np.full((200, 320, 3), (180, 144, 142), np.uint8)
    # Red dot on the feathered edge, with a hair above and a darker mark nearby.
    cv2.circle(lab, (60, 52), 5, (161, 148, 142), -1)
    cv2.line(lab, (23, 35), (100, 39), (136, 150, 142), 2)
    cv2.circle(lab, (140, 65), 6, (132, 146, 143), -1)
    # A pair of shallow light and dark lobes in cheek blush.
    cv2.circle(lab, (82, 138), 3, (199, 144, 142), -1)
    cv2.circle(lab, (82, 144), 3, (162, 144, 142), -1)
    # The same pattern under eye makeup must not be repaired.
    lab[110:170, 160:220] = lab[110:170, 52:112]
    skin = np.full(lab.shape[:2], 255, np.uint8)
    skin[:80, :115] = 64
    makeup = np.zeros_like(skin, np.float32)
    makeup[100:175, 45:225] = 1
    blush = makeup.copy()
    blush[:, 140:] = 0
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), skin, makeup, blush


@pytest.mark.parametrize("scale", [0.5, 1, 2])
def test_spot_repair_keeps_makeup_hair_and_dark_features(scale: float) -> None:
    image, skin, makeup, blush = (
        cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for a in _scene()
    )
    before = image.copy()
    result, guard, count = repair_skin_spots(
        image,
        skin,
        makeup,
        blush,
        face_height=int(600 * scale),
        strength=0.48,
        preserve_marks=True,
    )

    def sample(a: np.ndarray, x: int, y: int) -> int:
        return int(a[round(y * scale), round(x * scale), 1])

    assert count == 2
    assert guard is not None and guard[round(65 * scale), round(140 * scale)]
    assert sample(result, 60, 52) > sample(before, 60, 52) + 6
    assert sample(result, 82, 138) < sample(before, 82, 138) - 4
    assert sample(result, 82, 144) > sample(before, 82, 144) + 4
    np.testing.assert_array_equal(result[:, round(110 * scale) :], before[:, round(110 * scale) :])
    np.testing.assert_array_equal(result[: round(40 * scale)], before[: round(40 * scale)])
    np.testing.assert_array_equal(image, before)


def test_red_spot_slider_tracks_strength_without_reversing_a_warm_pigment_mark() -> None:
    lab = np.full((145, 260, 3), (180, 144, 142), np.uint8)
    cv2.circle(lab, (60, 65), 5, (162, 149, 142), -1)
    cv2.circle(lab, (182, 65), 5, (162, 147, 147), -1)
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    mask = np.full(lab.shape[:2], 255, np.uint8)
    zero = np.zeros_like(mask, np.float32)
    lifts = []
    for strength in (0.0, 0.25, 0.48, 0.75, 1.0):
        result, _, _ = repair_skin_spots(
            image, mask, zero, zero, face_height=600, strength=strength, preserve_marks=True,
        )
        np.testing.assert_array_equal(result[:, 135:], image[:, 135:])
        lifts.append(int(result[65, 60, 1]) - int(image[65, 60, 1]))
    assert lifts[0] == 0 and lifts == sorted(lifts)
    assert lifts[2] >= 0.74 * lifts[-1] > 0
    assert lifts[-1] <= int(image[0, 0, 1]) - int(image[65, 60, 1]) + 1


@pytest.mark.parametrize("sigma", [0.9, 1.44, 2.2])
def test_grain_strips_match_one_noise_field_across_borders(sigma: float) -> None:
    from portrait_craft.retouch.inpaint import _masked_grain, _ring_contrast

    rng = np.random.default_rng(639)
    image = rng.integers(0, 255, (519, 301, 3), dtype=np.uint8)
    area = np.zeros(image.shape[:2], np.uint8)
    area[:109, 2:178] = 255
    area[192:298, 48:121] = 255
    area[504:, 100:] = 255
    luminance = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)
    high = luminance - cv2.GaussianBlur(luminance, (0, 0), sigma)
    expected = float(np.std(high[area != 0]))
    noise = np.random.default_rng(704).standard_normal(area.shape, dtype=np.float32)
    fine = cv2.GaussianBlur(noise, (0, 0), max(0.55, sigma * 0.45))
    coarse = cv2.GaussianBlur(fine, (0, 0), sigma * 1.45)
    for rows in (64, 103, 128, 512, 700):
        assert _ring_contrast(image, area, sigma, rows) == expected
        grain = _masked_grain(area, sigma, np.random.default_rng(704), rows)
        np.testing.assert_array_equal(grain, (fine - coarse)[area != 0])


def test_manual_protection_zero_strength_and_small_faces_are_respected() -> None:
    image, skin, makeup, blush = _scene()
    for height, strength in ((600, 0.0), (108, 1.0)):
        edited, _, count = repair_skin_spots(
            image,
            skin,
            makeup,
            blush,
            face_height=height,
            strength=strength,
            preserve_marks=True,
        )
        assert count == 0
        np.testing.assert_array_equal(edited, image)

    skin[:, :110] = 0
    edited, guard, count = repair_skin_spots(
        image,
        skin,
        makeup,
        blush,
        face_height=600,
        strength=1,
        preserve_marks=False,
    )
    assert guard is None
    assert count == 0
    np.testing.assert_array_equal(edited, image)


def test_redness_and_bright_glitter_are_not_blurred_under_blush() -> None:
    image, skin, makeup, blush = _scene()
    image[:] = (216, 158, 144)
    cv2.circle(image, (80, 140), 6, (181, 125, 101), -1)
    cv2.circle(image, (110, 135), 2, (255, 248, 249), -1)
    corrected, _, count = repair_skin_spots(
        image,
        skin,
        makeup,
        blush,
        face_height=600,
        strength=1.0,
        preserve_marks=True,
    )
    assert count == 0
    np.testing.assert_array_equal(corrected, image)


def _mesh(x: int, y: int) -> np.ndarray:
    points = np.full((478, 2), (x + 40, y + 40), np.float32)
    angle = np.linspace(0, 2 * np.pi, len(FACE_OVAL), endpoint=False)
    points[list(FACE_OVAL)] += np.column_stack((40 * np.cos(angle), 40 * np.sin(angle)))
    return points


@pytest.mark.parametrize("confirmed,expected", [(True, 2), (False, 1)])
def test_only_hand_overlapping_tile_candidates_need_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    confirmed: bool,
    expected: int,
) -> None:
    image = np.zeros((600, 800, 3), np.uint8)
    joints = np.array([(x, y, 0) for x in range(55, 121, 11) for y in (60, 90, 120)], np.float32)
    hand = SimpleNamespace(landmarks=joints)
    hands = SimpleNamespace(analyze=lambda _: [hand])
    analyzer = MediaPipeFaceAnalyzer(
        detection_max_side=512,
        vision_suite=SimpleNamespace(_get_hand_analyzer=lambda: hands),
    )
    full = _mesh(500, 300)
    tile_face = _mesh(50, 50)
    calls = 0

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        nonlocal calls
        if tile.shape[:2] == (270, 360):
            return [tile_face] if np.shares_memory(tile[0, 0], image[0, 0]) else []
        calls += 1
        return [_mesh(37, 37)] if confirmed else [_mesh(105, 105)]

    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)
    faces = analyzer._detect_from_tiles(image, [full])
    assert calls == 1 and len(faces) == expected
    np.testing.assert_array_equal(faces[0], full)
    if confirmed:
        np.testing.assert_array_equal(faces[1], tile_face)


def test_full_face_and_small_neighbor_survive_without_hand_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An outstretched finger crosses a real face. The rest of the hand is outside.
    image = np.zeros((600, 800, 3), np.uint8)
    joints = np.full((21, 3), 360, np.float32)
    joints[:2, :2] = [(70, 70), (85, 87)]
    hand = SimpleNamespace(landmarks=joints)
    hands = SimpleNamespace(analyze=lambda _: [hand])
    analyzer = MediaPipeFaceAnalyzer(vision_suite=SimpleNamespace(_get_hand_analyzer=lambda: hands))

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        assert tile.shape[:2] == (270, 360)
        return [_mesh(50, 50)] if np.shares_memory(tile[0, 0], image[0, 0]) else []

    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)
    assert len(analyzer._detect_from_tiles(image, [_mesh(315, 310)])) == 2


@pytest.mark.parametrize("probe", ["face", "unstable", "missing"])
def test_small_photo_recovers_only_confirmed_neighbours(
    monkeypatch: pytest.MonkeyPatch, probe: str,
) -> None:
    image = np.zeros((600, 800, 3), np.uint8)
    analyzer = MediaPipeFaceAnalyzer(vision_suite=SimpleNamespace(detect_faces=lambda _: []))
    primary = _mesh(440, 210)
    neighbour = _mesh(50, 50)
    hints = [(440, 210, 521, 291), (50, 50, 131, 131)]
    monkeypatch.setattr(analyzer, "_compact_face_boxes", lambda _: hints)
    calls = []

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        if tile is image:
            return [primary]
        if tile.shape[:2] == (270, 360):
            return [neighbour] if np.shares_memory(tile[0, 0], image[0, 0]) else []
        calls.append(tile.shape)
        if probe == "missing":
            return []
        # A printed shape can have a stable outline but drifting eyes, nose and mouth.
        points = _mesh(37, 37)
        if probe == "unstable":
            points[[33, 263, 1, 61, 291], 0] += 18
        return [points]

    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)
    result = analyzer.analyze(image)
    assert len(calls) == 1
    assert len(result) == (2 if probe == "face" else 1)
    np.testing.assert_array_equal(result[0].landmarks, primary)
    if probe == "face":
        np.testing.assert_array_equal(result[1].landmarks, neighbour)


@pytest.mark.parametrize("supported", [False, True])
def test_small_photo_rechecks_suspect_prop_before_excluding_it(
    monkeypatch: pytest.MonkeyPatch, supported: bool,
) -> None:
    image = np.zeros((600, 800, 3), np.uint8)
    analyzer = MediaPipeFaceAnalyzer()
    primary, other = _mesh(430, 150), _mesh(120, 320)
    monkeypatch.setattr(analyzer, "_compact_face_boxes", lambda _: [(430, 150, 511, 231)])
    calls = []

    def confirm(frame, box, points, *, extent=0.95):
        assert frame is image and box[:2] == (120, 320) and points is other
        calls.append(extent)
        return supported and extent > 1

    monkeypatch.setattr(analyzer, "_confirm_tile_face", confirm)
    monkeypatch.setattr(analyzer, "_detect_landmarks", lambda _: [])
    result = analyzer._recover_small_faces(image, [primary, other])
    assert len(calls) == (3 if supported else 2) and calls[0] < calls[1]
    assert result[0] is primary and len(result) == (2 if supported else 1)
    if supported:
        assert result[1] is other


def test_small_photo_empty_screen_keeps_primary_faces_and_skips_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyzer = MediaPipeFaceAnalyzer()
    monkeypatch.setattr(analyzer, "_compact_face_boxes", lambda _: [])
    monkeypatch.setattr(analyzer, "_detect_landmarks", lambda _: pytest.fail("redundant tile pass"))
    image = np.zeros((480, 640, 3), np.uint8)
    faces = [_mesh(100, 120), _mesh(340, 130)]
    for n in (0, 1, 2):
        initial = faces[:n]
        assert analyzer._recover_small_faces(image, initial) is initial


def test_small_photo_limits_scans_when_subject_or_frame_is_already_sufficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyzer = MediaPipeFaceAnalyzer(max_faces=2)
    monkeypatch.setattr(analyzer, "_compact_face_boxes", lambda _: pytest.fail("unneeded graph"))
    image = np.zeros((480, 640, 3), np.uint8)
    pair = [_mesh(100, 120), _mesh(340, 130)]
    close_up = [_mesh(30, 15) * 4]
    assert analyzer._recover_small_faces(image, pair) is pair
    assert analyzer._recover_small_faces(image, close_up) is close_up
    assert not analyzer._recover_small_faces(image[:100], [])


def test_small_photo_preserves_the_large_frame_path(monkeypatch: pytest.MonkeyPatch) -> None:
    analyzer = MediaPipeFaceAnalyzer(detection_max_side=512)
    image = np.zeros((448, 513, 3), np.uint8)
    calls = []

    def detect(tile):
        calls.append(tile.shape)
        return []

    monkeypatch.setattr(analyzer, "_compact_face_boxes", lambda _: pytest.fail("small frame only"))
    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)
    assert not analyzer.analyze(image)
    assert calls == [image.shape] + [(202, 231, 3)] * 9


def test_small_photo_graph_is_reused_and_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    from portrait_craft.retouch import face

    analyzer = MediaPipeFaceAnalyzer()
    events = []
    box = SimpleNamespace(xmin=0.25, ymin=0.5, width=0.125, height=0.25)
    hit = SimpleNamespace(location_data=SimpleNamespace(relative_bounding_box=box))

    def process(frame):
        assert frame.flags.c_contiguous and frame.dtype == np.uint8
        events.append("frame")
        return SimpleNamespace(detections=[hit])

    def load(*args, **kwargs):
        events.append("open")
        return SimpleNamespace(process=process, close=lambda: events.append("close"))

    monkeypatch.setattr(face, "load_solution", load)
    image = np.zeros((400, 640, 3), np.uint8)
    assert analyzer._compact_face_boxes(image[:, ::2]) == [(80, 200, 120, 300)]
    assert analyzer._compact_face_boxes(image) == [(160, 200, 240, 300)]
    analyzer.close()
    analyzer.close()
    assert events == ["open", "frame", "frame", "close"]


def test_small_photo_missing_optional_graph_falls_back_to_verified_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.retouch import face

    analyzer = MediaPipeFaceAnalyzer()
    image = np.zeros((480, 640, 3), np.uint8)
    attempts = []
    expected = _mesh(50, 50)

    def unavailable(*args, **kwargs):
        attempts.append(1)
        raise FileNotFoundError("full-range graph is absent")

    def detect(tile):
        if tile is image:
            return []
        if tile.shape[:2] == (216, 288):
            return [expected] if np.shares_memory(tile[0, 0], image[0, 0]) else []
        return [_mesh(37, 37)]

    monkeypatch.setattr(face, "load_solution", unavailable)
    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)
    for _ in range(2):
        (recovered,) = analyzer.analyze(image)
        np.testing.assert_array_equal(recovered.landmarks, expected)
    assert len(attempts) == 1


@pytest.mark.parametrize("repeatable", [True, False])
def test_small_photo_rechecks_a_shape_missing_from_the_wide_detector(
    monkeypatch: pytest.MonkeyPatch, repeatable: bool,
) -> None:
    image = np.zeros((600, 800, 3), np.uint8)
    analyzer = MediaPipeFaceAnalyzer()
    primary = _mesh(375, 210)
    neighbour = _mesh(50, 50)
    monkeypatch.setattr(analyzer, "_compact_face_boxes", lambda _: [(375, 210, 456, 291)])

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        if tile.shape[:2] == (270, 360):
            return [neighbour] if np.shares_memory(tile[0, 0], image[0, 0]) else []
        if tile.shape[0] < 170:
            return [_mesh(37, 37)]
        return [neighbour] if repeatable else []

    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)
    result = analyzer._recover_small_faces(image, [primary])
    assert len(result) == (2 if repeatable else 1)
    assert result[0] is primary


def test_small_photo_wider_tiles_recover_a_group_member_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.zeros((600, 800, 3), np.uint8)
    analyzer = MediaPipeFaceAnalyzer(max_faces=4)
    faces = [_mesh(250, 140), _mesh(450, 150), _mesh(290, 350)]
    boxes = [(250, 140, 331, 221), (450, 150, 531, 231), (290, 350, 371, 431), (50, 50, 131, 131)]
    monkeypatch.setattr(analyzer, "_compact_face_boxes", lambda _: boxes)

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        if tile.shape[:2] == (270, 360):
            return []
        if tile.shape[:2] == (330, 440):
            return [_mesh(50, 50)] if np.shares_memory(tile[0, 0], image[0, 0]) else []
        return [_mesh(37, 37)]

    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)
    found = analyzer._recover_small_faces(image, faces)
    assert len(found) == 4 and len(faces) == 3
    assert all(p is q for p, q in zip(found[:3], faces, strict=True))
    np.testing.assert_array_equal(found[-1], _mesh(50, 50))


@pytest.mark.parametrize("confirmed", [True, False])
def test_small_photo_keeps_close_up_and_checks_the_far_corner_twice(
    monkeypatch: pytest.MonkeyPatch, confirmed: bool,
) -> None:
    analyzer = MediaPipeFaceAnalyzer(max_faces=2)
    image = np.random.default_rng(501).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    portrait = _mesh(40, 20) * 5
    distant = _mesh(632, 438)
    initial = [portrait]
    seen = []

    def origin(tile: np.ndarray) -> tuple[int, int]:
        offset = tile.ctypes.data - image.ctypes.data
        y, byte_x = divmod(offset, image.strides[0])
        return byte_x // image.strides[1], y

    def propose(tile: np.ndarray) -> list[tuple[int, int, int, int]]:
        x, y = origin(tile)
        if not x or not y:
            return []
        # Overlapping local detections must result in at most one new face.
        return [(632 - x, 438 - y, 713 - x, 519 - y)] * 2

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        x, y = origin(tile)
        seen.append(tile.shape[0])
        pts = distant - np.array([x, y], np.float32)
        if tile.shape[0] > 170 and not confirmed:
            pts[[33, 263, 1, 61, 291], 0] += 19
        return [pts]

    monkeypatch.setattr(analyzer, "_compact_face_boxes", propose)
    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)
    result = analyzer._recover_small_faces(image, initial)
    assert len(set(seen)) == 2
    assert len(initial) == 1 and result[0] is portrait
    if confirmed:
        assert len(result) == 2 and len(seen) == 2
        np.testing.assert_allclose(result[1], distant, atol=1e-4)
    else:
        assert len(result) == 1


def test_small_photo_rejects_a_neighbouring_mesh_inside_a_new_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyzer = MediaPipeFaceAnalyzer()
    image = np.random.default_rng(502).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    original = [_mesh(60, 102), _mesh(324, 192), _mesh(563, 150)]
    monkeypatch.setattr(analyzer, "_compact_face_boxes", lambda _: [(100, 50, 181, 131)])
    monkeypatch.setattr(analyzer, "_detect_landmarks", lambda _: [_mesh(110, 105)])
    monkeypatch.setattr(analyzer, "_confirm_tile_face", lambda *a, **kw: pytest.fail("wrong subject"))
    assert analyzer._scan_group_gaps(image, original) is original


@pytest.mark.parametrize("probe", ["clip", "face", "drift"])
def test_small_photo_verifies_a_companion_at_the_hairline_in_both_directions(
    monkeypatch: pytest.MonkeyPatch, probe: str,
) -> None:
    analyzer = MediaPipeFaceAnalyzer(max_faces=3)
    image = np.random.default_rng(80).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    portrait = _mesh(40, 36) * 5
    small = _mesh(361, 85)
    anchors = [33, 263, 1, 61, 291]
    small[anchors] = [(372, 110), (430, 110), (402, 125), (380, 142), (422, 142)]
    last_crop = None
    predictions = []

    def origin(tile: np.ndarray) -> tuple[int, int]:
        y, x = divmod(tile.ctypes.data - image.ctypes.data, image.strides[0])
        return x // image.strides[1], y

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        nonlocal last_crop
        if np.shares_memory(tile, image):
            last_crop = tile
            return [small - np.array(origin(tile), np.float32)]
        assert last_crop is not None
        np.testing.assert_array_equal(tile, last_crop[:, ::-1])
        if probe == "clip":
            predictions.append(None)
            return []
        points = small - np.array(origin(last_crop), np.float32)
        points[anchors] = points[[263, 33, 1, 291, 61]]
        points[:, 0] = tile.shape[1] - 1 - points[:, 0]
        if probe == "drift":
            points[anchors, 0] += 16
        predictions.append((points, points.copy()))
        return [points]

    def propose(tile: np.ndarray) -> list[tuple[int, int, int, int]]:
        u, v = origin(tile)
        if u <= 361 and v <= 85 and u + tile.shape[1] >= 442 and v + tile.shape[0] >= 166:
            return [(361 - u, 85 - v, 442 - u, 166 - v)]
        return []

    monkeypatch.setattr(analyzer, "_compact_face_boxes", propose)
    monkeypatch.setattr(analyzer, "_detect_landmarks", detect)
    initial = [portrait]
    result = analyzer._recover_small_faces(image, initial)
    assert len(predictions) == 1
    assert result[0] is portrait and len(initial) == 1
    if probe == "face":
        assert len(result) == 2
        np.testing.assert_allclose(result[1], small, atol=1e-4)
    else:
        assert len(result) == 1
    if predictions[0] is not None:
        np.testing.assert_array_equal(*predictions[0])


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("middle", [False, True])
def test_small_photo_side_views_stay_square_on_wide_and_tall_photos(
    monkeypatch: pytest.MonkeyPatch, vertical: bool, middle: bool,
) -> None:
    h, w = (900, 600) if vertical else (600, 900)
    image = np.random.default_rng(580).integers(0, 255, (h, w, 3), dtype=np.uint8)
    portrait = _mesh((w - 400) // 10, (h - 400) // 10) * 5
    # Test the middle where the corner views cannot see a whole face,
    # as well as a companion near the far corner in the rectangular view.
    offset = 260 if middle else 410
    x, y = (offset, 786) if vertical else (786, offset)
    distant = _mesh(x, y)
    analyzer = MediaPipeFaceAnalyzer(max_faces=2)

    def origin(tile: np.ndarray) -> np.ndarray:
        top, offset = divmod(tile.ctypes.data - image.ctypes.data, image.strides[0])
        return np.array((offset // image.strides[1], top), np.float32)

    def propose(tile: np.ndarray) -> list[tuple[float, float, float, float]]:
        left, top = origin(tile)
        height, width = tile.shape[:2]
        if (width == height) != middle:
            return []
        if not (left < x < x + 81 < left + width and top < y < y + 81 < top + height):
            return []
        return [(x - left, y - top, x - left + 81, y - top + 81)]

    monkeypatch.setattr(analyzer, "_compact_face_boxes", propose)
    monkeypatch.setattr(analyzer, "_detect_landmarks", lambda crop: [distant - origin(crop)])
    result = analyzer._recover_small_faces(image, [portrait])
    assert result[0] is portrait and len(result) == 2
    np.testing.assert_allclose(result[1], distant, atol=1e-4)


def test_isolated_dark_mark_requires_surrounding_skin() -> None:
    image, skin, makeup, blush = _scene()
    skin[55:77, 149:154] = 0
    _, guard, _ = repair_skin_spots(
        image,
        skin,
        makeup,
        blush,
        face_height=600,
        strength=0.8,
        preserve_marks=True,
    )
    assert guard is None or not guard[65, 140]


def test_eye_makeup_protection_does_not_depend_on_pigment_sliders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    from portrait_craft.core.edit_settings import EditSettings
    from portrait_craft.core.presets import resolve_preset
    from portrait_craft.retouch import engine as retouch
    from portrait_craft.retouch.face import AnalyzedFace

    lab = np.full((320, 320, 3), (180, 144, 142), np.uint8)
    for point in ((93, 125), (225, 125), (140, 217)):
        cv2.circle(lab, point, 3, (161, 149, 142), -1)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    image = Image.fromarray(rgb)
    skin = np.full(rgb.shape[:2], 255, np.uint8)
    mesh = (_mesh(120, 120) - 160) * 3.75 + 160
    face = AnalyzedFace(mesh, skin, (10, 10, 310, 310))
    engine = retouch.LocalRetouchEngine()
    summary = engine.summarize([face], rgb.shape, provider="test", bodies=[])
    preset = resolve_preset("natural_portrait")
    preset.adjustments = EditSettings()
    guards = retouch.build_accessory_guards
    detect = retouch.detect_makeup_and_contour_mask
    repaired = []

    def accessories(*args, **kwargs):
        result = guards(*args, **kwargs)
        result.working_skin_mask[:] = 255
        result.anatomy_protect_mask.fill(0)
        result.eyeglass_frame_mask.fill(0)
        result.eyeglass_shadow_mask.fill(0)
        result.sticker_mask.fill(0)
        result.makeup_protect_mask = np.zeros_like(skin, dtype=np.float32)
        result.makeup_protect_mask[107:142, 207:242] = 0.8
        return result

    def makeup(*args, **kwargs):
        result = detect(*args, **kwargs)
        result.eyeshadow_mask = np.zeros(skin.shape, dtype=np.float32)
        result.eyeshadow_mask[107:142, 75:110] = 0.24
        result.makeup_mask = result.eyeshadow_mask.copy()
        result.blush_mask = np.zeros_like(result.eyeshadow_mask)
        return result

    def inspect(image, mask, *args, **kwargs):
        result = repair_skin_spots(image, mask, *args, **kwargs)
        repaired.append(result[0].copy())
        return result

    monkeypatch.setattr(retouch, "build_accessory_guards", accessories)
    monkeypatch.setattr(retouch, "detect_makeup_and_contour_mask", makeup)
    monkeypatch.setattr(retouch, "repair_skin_spots", inspect)
    perception, crops = {}, {}
    for freckles, moles in ((0, 0), (0.01, 0), (0, 0.01), (1, 1)):
        preset.strengths.freckle_reduction = freckles
        preset.strengths.mole_removal = moles
        engine.retouch(
            image, preset, summary, faces=[face], bodies=[],
            perception_cache=perception, face_crop_cache=crops,
        )
    assert len(repaired) == 4
    for result in repaired:
        np.testing.assert_array_equal(result[:160], rgb[:160])
        assert result[217, 140, 1] > int(rgb[217, 140, 1]) + 5
        np.testing.assert_array_equal(result, repaired[0])


def test_mark_guard_survives_tone_cache_and_respects_mole_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    from portrait_craft.core.presets import get_preset
    from portrait_craft.retouch import engine as retouch
    from portrait_craft.retouch.face import LandmarkSkinMaskBuilder

    rgb = np.full((240, 240, 3), (206, 166, 151), np.uint8)
    mesh = _mesh(80, 80)
    mesh = (mesh - 120) * 2.25 + 120
    face = LandmarkSkinMaskBuilder().build(rgb.shape, mesh)
    engine = retouch.LocalRetouchEngine()
    summary = engine.summarize([face], rgb.shape, provider="test", bodies=[])
    preset = get_preset("natural_portrait").model_copy(deep=True)
    photo = Image.fromarray(rgb)
    perception, crops = {}, {}
    seen = []

    def detect(image, skin, makeup, blush, **kwargs):
        seen.append(kwargs["preserve_marks"])
        guard = np.zeros_like(skin)
        guard[148:151, 94:97] = 255
        return image, guard if kwargs["preserve_marks"] else None, 0

    monkeypatch.setattr(retouch, "repair_skin_spots", detect)

    def render():
        return engine.retouch(
            photo,
            preset,
            summary,
            faces=[face],
            bodies=[],
            perception_cache=perception,
            face_crop_cache=crops,
        )

    first = render()
    preset.strengths.skin_tone_unify = 0.62
    changed = render()
    cached = render()
    for result in (first, changed, cached):
        assert result.working_mask_by_face[0][149, 95] == 0
    assert seen == [True]
    preset.strengths.mole_removal = 0.8
    requested = render()
    assert seen == [True, False]
    assert requested.working_mask_by_face[0][149, 95] > 0
    preset.child_safe = True
    render()
    assert seen == [True, False]
