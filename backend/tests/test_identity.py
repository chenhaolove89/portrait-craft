"""Tests for local identity embeddings, swapped-position matching, and session tone consistency."""

from __future__ import annotations

import os
from types import SimpleNamespace
from weakref import WeakValueDictionary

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

from portrait_craft.core.models import (
    BatchRequest,
    ComputeMode,
    DeliveryItem,
    DeliveryRequest,
    ExportRecipe,
    FaceEdit,
    FaceRetouchOverrides,
    SessionToneTarget,
)
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.face import (
    FACE_OVAL,
    AnalyzedFace,
    FaceAnalyzer,
    LandmarkSkinMaskBuilder,
)
from portrait_craft.retouch.identity import (
    apply_session_tone_consistency,
    build_session_tone_targets,
    cluster_session_identities,
    extract_photo_identities,
    remap_face_edits_by_identity,
)
from portrait_craft.retouch.skin_tone import compute_ita_metrics
from portrait_craft.retouch.tonal_math import rgb_to_lab
from portrait_craft.runtime import create_container


def _ellipse(
    landmarks: np.ndarray,
    indices: list[int] | tuple[int, ...],
    center: tuple[float, float],
    radii: tuple[float, float],
) -> None:
    angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
    landmarks[indices, 0] = center[0] + np.cos(angles) * radii[0]
    landmarks[indices, 1] = center[1] + np.sin(angles) * radii[1]


def _make_person_landmarks(
    cx: float,
    cy: float,
    *,
    variant: str,
) -> np.ndarray:
    lm = np.tile(np.array([cx, cy], dtype=np.float32), (478, 1))
    if variant == "narrow_a":
        rx, ry = 56.0, 84.0
        eye_dx, eye_y, eye_r = 25.0, cy - 12.0, (10.0, 4.5)
        brow_y = cy - 26.0
        mouth_y, mouth_w, mouth_h = cy + 36.0, 16.0, 5.5
        nose_w, nose_len = 11.0, 24.0
    else:
        rx, ry = 76.0, 74.0
        eye_dx, eye_y, eye_r = 31.0, cy - 10.0, (14.0, 6.5)
        brow_y = cy - 28.0
        mouth_y, mouth_w, mouth_h = cy + 32.0, 25.0, 9.0
        nose_w, nose_len = 18.0, 17.0

    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    lm[list(FACE_OVAL), 0] = cx + np.cos(angles) * rx
    lm[list(FACE_OVAL), 1] = cy + np.sin(angles) * ry

    for conn, center in (
        (FACEMESH_RIGHT_EYE, (cx - eye_dx, eye_y)),
        (FACEMESH_LEFT_EYE, (cx + eye_dx, eye_y)),
    ):
        _ellipse(lm, sorted({i for e in conn for i in e}), center, eye_r)
    for conn, center in (
        (FACEMESH_RIGHT_EYEBROW, (cx - eye_dx, brow_y)),
        (FACEMESH_LEFT_EYEBROW, (cx + eye_dx, brow_y)),
    ):
        _ellipse(lm, sorted({i for e in conn for i in e}), center, (eye_r[0] + 3.0, 3.0))

    lip_idx = sorted({i for e in FACEMESH_LIPS for i in e})
    _ellipse(lm, lip_idx, (cx, mouth_y), (mouth_w, mouth_h))
    lm[61] = (cx - mouth_w, mouth_y)
    lm[291] = (cx + mouth_w, mouth_y)
    lm[6] = (cx, eye_y)
    lm[1] = (cx, eye_y + nose_len)
    lm[2] = (cx, eye_y + nose_len + 4.0)
    lm[0] = (cx, mouth_y - mouth_h)
    lm[129] = (cx - nose_w, eye_y + nose_len)
    lm[358] = (cx + nose_w, eye_y + nose_len)
    lm[98] = (cx - nose_w * 0.7, eye_y + nose_len + 2.0)
    lm[327] = (cx + nose_w * 0.7, eye_y + nose_len + 2.0)
    lm[234] = (cx - rx, cy)
    lm[454] = (cx + rx, cy)
    lm[172] = (cx - rx * (0.72 if variant == "narrow_a" else 0.90), cy + ry * 0.45)
    lm[397] = (cx + rx * (0.72 if variant == "narrow_a" else 0.90), cy + ry * 0.45)
    lm[54] = (cx - rx * 0.80, cy - ry * 0.60)
    lm[284] = (cx + rx * 0.80, cy - ry * 0.60)
    lm[10] = (cx, cy - ry)
    lm[152] = (cx, cy + ry)
    return lm


def _draw_person(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    *,
    variant: str,
    exposure_scale: float = 1.0,
) -> AnalyzedFace:
    lm = _make_person_landmarks(cx, cy, variant=variant)
    skin_rgb = np.array(
        (214, 174, 152) if variant == "narrow_a" else (174, 126, 98),
        dtype=np.float32,
    ) * exposure_scale
    skin_color = tuple(int(np.clip(c, 0, 255)) for c in skin_rgb)
    oval = np.rint(lm[list(FACE_OVAL)]).astype(np.int32)
    cv2.fillPoly(canvas, [oval], skin_color)

    brow_color = (34, 24, 20) if variant == "narrow_a" else (72, 48, 36)
    for idx_group in (FACEMESH_RIGHT_EYEBROW, FACEMESH_LEFT_EYEBROW):
        pts = np.rint(lm[sorted({i for e in idx_group for i in e})]).astype(np.int32)
        cv2.fillConvexPoly(canvas, cv2.convexHull(pts), brow_color)
    for idx_group in (FACEMESH_RIGHT_EYE, FACEMESH_LEFT_EYE):
        pts = np.rint(lm[sorted({i for e in idx_group for i in e})]).astype(np.int32)
        cv2.fillConvexPoly(canvas, cv2.convexHull(pts), (38, 34, 30))

    lip_color = (182, 74, 88) if variant == "narrow_a" else (142, 82, 76)
    lip_pts = np.rint(lm[sorted({i for e in FACEMESH_LIPS for i in e})]).astype(np.int32)
    cv2.fillConvexPoly(canvas, cv2.convexHull(lip_pts), lip_color)
    return LandmarkSkinMaskBuilder().build(canvas.shape, lm)


async def test_identity_request_releases_decoded_previews_during_analysis(tmp_path, monkeypatch) -> None:
    pipeline = create_container(read_roots=[tmp_path], write_roots=[tmp_path]).pipeline
    live = WeakValueDictionary()
    peak = 0
    paths = [tmp_path / f"photo-{i}.png" for i in range(64)]
    for path in paths:
        path.touch()

    async def preview(path):
        nonlocal peak
        view = Image.new("RGB", (64, 48))
        live[path] = view
        peak = max(peak, len(live))
        return SimpleNamespace(view=view, analyzed_faces=[], face_summary=SimpleNamespace(subject_regions=[]))

    monkeypatch.setattr(pipeline, "_get_or_build_preview_entry", preview)
    result = await pipeline.inspect_session_identities([str(p) for p in paths])
    assert [p["input_path"] for p in result["photos"]] == [str(p) for p in paths]
    # Worker threads may transiently hold a few completed calls while the event loop resumes.
    assert peak < 8


def test_cross_photo_identity_clustering_and_swapped_position_face_edit_remapping() -> None:
    photo1 = np.full((320, 480, 3), (45, 52, 64), dtype=np.uint8)
    face1_a = _draw_person(photo1, 130.0, 160.0, variant="narrow_a", exposure_scale=1.0)
    face1_b = _draw_person(photo1, 350.0, 160.0, variant="round_b", exposure_scale=1.0)

    # Photo 2 swaps left-right positions and introduces slight exposure shift.
    photo2 = np.full((320, 480, 3), (52, 58, 70), dtype=np.uint8)
    face2_b = _draw_person(photo2, 130.0, 160.0, variant="round_b", exposure_scale=0.92)
    face2_a = _draw_person(photo2, 350.0, 160.0, variant="narrow_a", exposure_scale=0.92)

    id1 = extract_photo_identities("photo1", photo1, [face1_a, face1_b])
    id2 = extract_photo_identities("photo2", photo2, [face2_b, face2_a])
    clustered = cluster_session_identities([id1, id2])

    assert len(clustered.clusters) == 2
    p1_assign = clustered.assignments["photo1"]
    p2_assign = clustered.assignments["photo2"]
    # Photo 1: face_index 0 is person A, face_index 1 is person B.
    # Photo 2 swapped positions: face_index 0 must match person B, face_index 1 must match person A.
    assert p2_assign[0].person_id == p1_assign[1].person_id
    assert p2_assign[1].person_id == p1_assign[0].person_id

    source_edits = [
        FaceEdit(face_index=0, overrides=FaceRetouchOverrides(skin_whitening=0.82, jaw_slim=0.4)),
        FaceEdit(face_index=1, overrides=FaceRetouchOverrides(skin_whitening=0.22)),
    ]
    remapped = remap_face_edits_by_identity(p1_assign, source_edits, p2_assign)
    assert [e.face_index for e in remapped] == [0, 1]
    assert remapped[0].overrides.skin_whitening == 0.22
    assert remapped[1].overrides.skin_whitening == 0.82
    assert remapped[1].overrides.jaw_slim == 0.4


def test_session_tone_consistency_reduces_skin_tone_drift_across_backlit_and_normal_shots() -> None:
    photo_bright = np.full((260, 260, 3), (38, 42, 48), dtype=np.uint8)
    face_bright = _draw_person(photo_bright, 130.0, 130.0, variant="narrow_a", exposure_scale=1.08)

    photo_dark = np.full((260, 260, 3), (38, 42, 48), dtype=np.uint8)
    face_dark = _draw_person(photo_dark, 130.0, 130.0, variant="narrow_a", exposure_scale=0.76)

    id_b = extract_photo_identities("bright.jpg", photo_bright, [face_bright])
    id_d = extract_photo_identities("dark.jpg", photo_dark, [face_dark])
    clustered = cluster_session_identities([id_b, id_d])
    targets = build_session_tone_targets(clustered, strength=0.9, min_occurrences=2)

    assert "bright.jpg" in targets and "dark.jpg" in targets
    target_d = targets["dark.jpg"][0]
    target_b = targets["bright.jpg"][0]

    before_l_gap = abs(
        compute_ita_metrics(rgb_to_lab(photo_bright), face_bright.skin_mask).l_med
        - compute_ita_metrics(rgb_to_lab(photo_dark), face_dark.skin_mask).l_med
    )

    aligned_dark = apply_session_tone_consistency(photo_dark, face_dark.skin_mask, target_d)
    aligned_bright = apply_session_tone_consistency(photo_bright, face_bright.skin_mask, target_b)

    after_l_gap = abs(
        compute_ita_metrics(rgb_to_lab(aligned_bright), face_bright.skin_mask).l_med
        - compute_ita_metrics(rgb_to_lab(aligned_dark), face_dark.skin_mask).l_med
    )
    assert after_l_gap < before_l_gap * 0.65
    # Background pixels stay untouched.
    np.testing.assert_array_equal(aligned_dark[:15, :15], photo_dark[:15, :15])


async def test_batch_job_applies_session_tone_consistency_end_to_end(tmp_path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    img1 = np.full((260, 260, 3), (35, 45, 55), dtype=np.uint8)
    face1 = _draw_person(img1, 130.0, 130.0, variant="narrow_a", exposure_scale=1.06)
    img2 = np.full((260, 260, 3), (35, 45, 55), dtype=np.uint8)
    face2 = _draw_person(img2, 130.0, 130.0, variant="narrow_a", exposure_scale=0.78)
    Image.fromarray(img1).save(src_dir / "a.png")
    Image.fromarray(img2).save(src_dir / "b.png")

    class _MockFaceAnalyzer(FaceAnalyzer):
        name = "mock-identity"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face1 if float(image[130, 130, 0]) > 195 else face2]

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    container.local_compute.engine.face_analyzer = _MockFaceAnalyzer()

    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(src_dir),
            output_dir=str(out_dir),
            preset="natural_portrait",
            create_psd=False,
            create_proof=False,
            session_tone_consistency=True,
            session_tone_strength=0.85,
        )
    )
    finished = await container.job_manager.wait_for_job(job.job_id)
    assert finished.status == "completed"
    out_a = np.asarray(Image.open(finished.results[0].output_export_path))
    out_b = np.asarray(Image.open(finished.results[1].output_export_path))

    # Session tone consistency pulls the darker shot closer to the brighter shot than raw difference.
    raw_gap = abs(
        compute_ita_metrics(rgb_to_lab(img1), face1.skin_mask).l_med
        - compute_ita_metrics(rgb_to_lab(img2), face2.skin_mask).l_med
    )
    out_gap = abs(
        compute_ita_metrics(rgb_to_lab(out_a), face1.skin_mask).l_med
        - compute_ita_metrics(rgb_to_lab(out_b), face2.skin_mask).l_med
    )
    assert out_gap < raw_gap * 0.75


async def test_delivery_job_shares_session_tone_targets_across_chunk_boundary(tmp_path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    img_bright = np.full((260, 260, 3), (35, 45, 55), dtype=np.uint8)
    face_bright = _draw_person(img_bright, 130.0, 130.0, variant="narrow_a", exposure_scale=1.08)
    img_dark = np.full((260, 260, 3), (35, 45, 55), dtype=np.uint8)
    face_dark = _draw_person(img_dark, 130.0, 130.0, variant="narrow_a", exposure_scale=0.76)

    path_a = src_dir / "a.png"
    path_b = src_dir / "b.png"
    Image.fromarray(img_bright).save(path_a)
    Image.fromarray(img_dark).save(path_b)

    class _MockFaceAnalyzer(FaceAnalyzer):
        name = "mock-chunk-delivery"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face_bright if float(image[130, 130, 0]) > 195 else face_dark]

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    container.local_compute.engine.face_analyzer = _MockFaceAnalyzer()

    recipe = ExportRecipe(preset="natural_portrait", create_psd=False, create_proof=False)
    # Submit a trailing 1-item chunk containing only photo B while referencing the full 2-photo session.
    job = await container.job_manager.submit_delivery(
        DeliveryRequest(
            output_dir=str(out_dir),
            items=[DeliveryItem(input_path=str(path_b), recipe=recipe)],
            session_tone_consistency=True,
            session_tone_strength=0.9,
            session_source_paths=[str(path_a), str(path_b)],
            session_whitening_strength=0.0,
        )
    )
    finished = await container.job_manager.wait_for_job(job.job_id)
    assert finished.status == "completed"
    out_b = np.asarray(Image.open(finished.results[0].output_export_path))

    before_l = compute_ita_metrics(rgb_to_lab(img_dark), face_dark.skin_mask).l_med
    bright_l = compute_ita_metrics(rgb_to_lab(img_bright), face_bright.skin_mask).l_med
    after_l = compute_ita_metrics(rgb_to_lab(out_b), face_dark.skin_mask).l_med
    assert abs(after_l - bright_l) < abs(before_l - bright_l) * 0.78

    # Mutate path_a on disk (even darker than before) and verify session-tone cache invalidates.
    out_dir_2 = out_dir / "updated"
    img_darker_a = np.full((260, 260, 3), (35, 45, 55), dtype=np.uint8)
    face_darker_a = _draw_person(img_darker_a, 130.0, 130.0, variant="narrow_a", exposure_scale=0.62)
    Image.fromarray(img_darker_a).save(path_a)
    st = path_a.stat()
    os.utime(path_a, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))

    orig_analyze = container.local_compute.engine.face_analyzer

    class _UpdatedAnalyzer(FaceAnalyzer):
        name = "mock-updated"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            if float(image[130, 130, 0]) < 150:
                return [face_darker_a]
            return orig_analyze.analyze(image)

    container.local_compute.engine.face_analyzer = _UpdatedAnalyzer()
    job_2 = await container.job_manager.submit_delivery(
        DeliveryRequest(
            output_dir=str(out_dir_2),
            items=[DeliveryItem(input_path=str(path_b), recipe=recipe)],
            session_tone_consistency=True,
            session_tone_strength=0.9,
            session_source_paths=[str(path_a), str(path_b)],
            session_whitening_strength=0.0,
        )
    )
    finished_2 = await container.job_manager.wait_for_job(job_2.job_id)
    assert finished_2.status == "completed"
    out_b_updated = np.asarray(Image.open(finished_2.results[0].output_export_path))
    after_l_updated = compute_ita_metrics(rgb_to_lab(out_b_updated), face_dark.skin_mask).l_med
    # Previously path_a pulled dark B brighter (after_l > before_l); now darker path_a pulls B darker.
    assert after_l_updated < after_l - 2.0


@pytest.mark.parametrize("sync_wb", [False, True])
async def test_mixed_session_export_and_single_item_delivery_match_separate_lighting_groups(tmp_path, sync_wb) -> None:
    src = tmp_path / "mixed"
    src.mkdir()
    paths = []
    for index, (background, scale) in enumerate([
        ((160, 142, 120), 0.77), ((179, 191, 209), 1.06),
        ((166, 148, 126), 0.83), ((173, 185, 203), 1.00),
    ]):
        image = np.full((260, 260, 3), background, dtype=np.uint8)
        face = _draw_person(image, 130, 130, variant="narrow_a", exposure_scale=scale)
        path = src / f"{index}.png"
        Image.fromarray(image).save(path)
        paths.append(str(path))

    class _FixedLandmarks(FaceAnalyzer):
        name = "same-subject"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face]

    container = create_container(read_roots=[src], write_roots=[tmp_path])
    container.local_compute.engine.face_analyzer = _FixedLandmarks()
    manager = container.job_manager
    recipe = dict(preset="natural_portrait", export_format="png", export_bit_depth=16,
                  create_psd=False, create_proof=False)
    session = dict(session_tone_consistency=True, session_exposure_wb_sync=sync_wb)

    async def pixels(job):
        done = await manager.wait_for_job(job.job_id, timeout=60.0)
        assert done.status == "completed"
        result = {}
        for item in done.results:
            arr = cv2.imdecode(np.fromfile(item.output_export_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            assert arr.dtype == np.uint16
            result[item.source_path] = arr
        return result

    async def batch(name, subset):
        return await pixels(await manager.submit_batch(BatchRequest(
            input_paths=subset, output_dir=str(tmp_path / name), **recipe, **session,
        )))

    mixed = await batch("all", paths)
    separate = await batch("warm", paths[::2]) | await batch("cool", paths[1::2])
    assert set(mixed) == set(separate) == set(paths)
    for path in paths:
        np.testing.assert_array_equal(mixed[path], separate[path])

    # Reverse the full session to force an independent analysis for a one-photo delivery chunk.
    chunk = await pixels(await manager.submit_delivery(DeliveryRequest(
        items=[DeliveryItem(input_path=paths[2], recipe=ExportRecipe(**recipe))],
        output_dir=str(tmp_path / "chunk"), session_source_paths=paths[::-1], **session,
    )))
    np.testing.assert_array_equal(chunk[paths[2]], separate[paths[2]])


async def test_process_image_remaps_session_tone_targets_when_export_finds_extra_left_face(
    tmp_path,
) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Export finds two people left (x~0.23) & right (x~0.73), while preview target was face_index=0 at right (x~0.73).
    img = np.full((320, 480, 3), (38, 44, 52), dtype=np.uint8)
    left_face = _draw_person(img, 110.0, 160.0, variant="narrow_a", exposure_scale=0.80)
    right_face = _draw_person(img, 350.0, 160.0, variant="round_b", exposure_scale=0.72)
    src_path = src_dir / "group.png"
    Image.fromarray(img).save(src_path)

    class _DualFaceAnalyzer(FaceAnalyzer):
        name = "dual-export-mock"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [left_face, right_face]

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    container.local_compute.engine.face_analyzer = _DualFaceAnalyzer()

    # Target belongs spatially to the right face (norm_cx ~ 0.729) despite having preview face_index=0.
    stale_indexed_target = SessionToneTarget(
        person_id="person_a",
        face_index=0,
        target_l_med=82.0,
        target_a_med=10.0,
        target_b_med=14.0,
        target_ita_deg=66.0,
        strength=0.95,
        norm_cx=350.0 / 480.0,
        norm_cy=160.0 / 320.0,
    )
    preset = get_preset("natural_portrait").model_copy(
        update={
            "create_psd": False,
            "create_proof": False,
            "strengths": get_preset("natural_portrait").strengths.model_copy(
                update={
                    "skin_smoothing": 0.0,
                    "blemish_removal": 0.0,
                    "under_eye_cleanup": 0.0,
                    "dodge_burn": 0.0,
                    "warmth_shift": 0.0,
                    "shadow_lift": 0.0,
                    "highlight_recovery": 0.0,
                    "body_skin_tone": 0.0,
                }
            ),
        }
    )
    res_base = await container.pipeline.process_image(
        src_path,
        out_dir / "base",
        preset,
        ComputeMode.LOCAL,
        session_tone_targets=None,
    )
    res_mapped = await container.pipeline.process_image(
        src_path,
        out_dir / "mapped",
        preset,
        ComputeMode.LOCAL,
        session_tone_targets=[stale_indexed_target],
    )
    exported_base = np.asarray(Image.open(res_base.output_export_path))
    exported_mapped = np.asarray(Image.open(res_mapped.output_export_path))

    lab_base = rgb_to_lab(exported_base)
    lab_mapped = rgb_to_lab(exported_mapped)
    left_base = compute_ita_metrics(lab_base, left_face.skin_mask).l_med
    left_mapped = compute_ita_metrics(lab_mapped, left_face.skin_mask).l_med
    right_base = compute_ita_metrics(lab_base, right_face.skin_mask).l_med
    right_mapped = compute_ita_metrics(lab_mapped, right_face.skin_mask).l_med

    assert right_mapped > right_base + 3.0
    assert abs(left_mapped - left_base) < 0.25


async def test_hybrid_batch_preserves_session_tone_targets(tmp_path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    img_bright = np.full((260, 260, 3), (35, 45, 55), dtype=np.uint8)
    face_bright = _draw_person(img_bright, 130.0, 130.0, variant="narrow_a", exposure_scale=1.06)
    img_dark = np.full((260, 260, 3), (35, 45, 55), dtype=np.uint8)
    face_dark = _draw_person(img_dark, 130.0, 130.0, variant="narrow_a", exposure_scale=0.76)
    Image.fromarray(img_bright).save(src_dir / "a.png")
    Image.fromarray(img_dark).save(src_dir / "b.png")

    class _MockFaceAnalyzer(FaceAnalyzer):
        name = "mock-hybrid-identity"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face_bright if float(image[130, 130, 0]) > 195 else face_dark]

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    container.local_compute.engine.face_analyzer = _MockFaceAnalyzer()

    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(src_dir),
            output_dir=str(out_dir),
            preset="natural_portrait",
            compute_mode=ComputeMode.HYBRID,
            create_psd=False,
            create_proof=False,
            session_tone_consistency=True,
            session_tone_strength=0.88,
        )
    )
    finished = await container.job_manager.wait_for_job(job.job_id)
    assert finished.status == "completed"
    out_a = np.asarray(Image.open(finished.results[0].output_export_path))
    out_b = np.asarray(Image.open(finished.results[1].output_export_path))

    raw_gap = abs(
        compute_ita_metrics(rgb_to_lab(img_bright), face_bright.skin_mask).l_med
        - compute_ita_metrics(rgb_to_lab(img_dark), face_dark.skin_mask).l_med
    )
    out_gap = abs(
        compute_ita_metrics(rgb_to_lab(out_a), face_bright.skin_mask).l_med
        - compute_ita_metrics(rgb_to_lab(out_b), face_dark.skin_mask).l_med
    )
    assert out_gap < raw_gap * 0.75


def test_rectangular_assignment_matches_optimal_and_scales_to_large_session() -> None:
    import itertools
    import time

    from portrait_craft.retouch.identity import (
        FaceIdentityFeature,
        SessionPhotoFaces,
        _max_weight_one_to_one_assignment,
    )
    from portrait_craft.retouch.skin_tone import SkinToneMetrics

    def _brute_best_gain(scores: np.ndarray, min_score: float) -> float:
        n_rows, n_cols = scores.shape
        best = 0.0
        for row_subset in range(1, 1 << n_rows):
            rows = [r for r in range(n_rows) if row_subset & (1 << r)]
            if len(rows) > n_cols:
                continue
            for cols in itertools.permutations(range(n_cols), len(rows)):
                gain = 0.0
                valid = True
                for r, c in zip(rows, cols, strict=True):
                    if float(scores[r, c]) < min_score:
                        valid = False
                        break
                    gain += float(scores[r, c]) - min_score + 0.05
                if valid and gain > best:
                    best = gain
        return best

    rng = np.random.default_rng(2026)
    min_score = 0.72
    for shape in ((1, 1), (1, 8), (4, 1), (3, 6), (5, 3), (4, 5)):
        for trial in range(12):
            if trial == 0:
                mat = np.full(shape, min_score - 0.1, dtype=np.float32)
            else:
                mat = rng.uniform(0.45, 0.99, size=shape).astype(np.float32)
            matches = _max_weight_one_to_one_assignment(mat, min_score)
            used_rows = [r for r, _, _ in matches]
            used_cols = [c for _, c, _ in matches]
            assert len(used_rows) == len(set(used_rows))
            assert len(used_cols) == len(set(used_cols))
            for r, c, score in matches:
                assert score >= min_score
                assert abs(score - float(mat[r, c])) < 1e-6
            gain = sum(score - min_score + 0.05 for _, _, score in matches)
            assert abs(gain - _brute_best_gain(mat, min_score)) < 1e-5

    # Regression for large sessions: 400 distinct accumulated clusters with 1-3 faces per photo.
    num_unique = 400
    wide_dim = 512
    basis, _ = np.linalg.qr(np.random.default_rng(99).normal(size=(wide_dim, num_unique)))
    embeddings = basis.T.astype(np.float32)
    dummy_metrics = SkinToneMetrics(l_med=66.0, a_med=9.0, b_med=16.0, ita_deg=45.0)
    photos = [
        SessionPhotoFaces(
            photo_id=f"p_{idx:03d}",
            faces=[
                FaceIdentityFeature(
                    face_index=0,
                    embedding=embeddings[idx],
                    skin_metrics=dummy_metrics,
                    box=(10, 10, 60, 60),
                    norm_center=(0.5, 0.5),
                )
            ],
        )
        for idx in range(num_unique)
    ]
    # Add a swapped group photo referencing two earlier people plus one brand new person.
    new_vec = np.zeros(wide_dim, dtype=np.float32)
    new_vec[-1] = 1.0
    photos.append(
        SessionPhotoFaces(
            photo_id="reunion_group",
            faces=[
                FaceIdentityFeature(0, embeddings[350], dummy_metrics, (10, 10, 50, 50), (0.2, 0.5)),
                FaceIdentityFeature(1, embeddings[12], dummy_metrics, (80, 10, 120, 50), (0.5, 0.5)),
                FaceIdentityFeature(2, new_vec, dummy_metrics, (150, 10, 190, 50), (0.8, 0.5)),
            ],
        )
    )

    started = time.perf_counter()
    res = cluster_session_identities(photos, similarity_threshold=0.72)
    elapsed = time.perf_counter() - started

    assert elapsed < 2.0, f"Large session clustering regressed to {elapsed:.2f}s"
    assert len(res.clusters) == num_unique + 1
    reunion = res.assignments["reunion_group"]
    assert reunion[0].person_id == res.assignments["p_350"][0].person_id
    assert reunion[1].person_id == res.assignments["p_012"][0].person_id
    assert reunion[2].person_id not in {
        res.assignments[f"p_{idx:03d}"][0].person_id for idx in range(num_unique)
    }
