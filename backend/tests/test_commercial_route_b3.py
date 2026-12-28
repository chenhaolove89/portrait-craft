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
