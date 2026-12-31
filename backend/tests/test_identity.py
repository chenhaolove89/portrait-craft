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
    remap_session_tone_targets,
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


@pytest.mark.parametrize("modes", [("main", None), (None, None), ("main", "second"), ("main", "small")])
def test_session_handles_mixed_embeddings_and_incomplete_landmarks(modes: tuple[str | None, ...]) -> None:
    from portrait_craft.retouch.identity import VisionSuiteFaceEmbedder, align_face_112

    # Equal coordinates from different models must not be mistaken for a match.
    def collect(photo_id: str, swap: bool):
        picture = np.full((320, 480, 3), (45, 52, 64), dtype=np.uint8)
        people = ["narrow_a", "round_b"]
        if swap:
            people.reverse()
        faces = [_draw_person(picture, 130.0 + 220.0 * i, 160.0, variant=p) for i, p in enumerate(people)]
        if modes == (None, None):
            partial = faces[int(swap)]
            partial.landmarks = partial.landmarks[:466 if swap else 455]
            aligned = align_face_112(picture, partial)
            assert aligned is not None and aligned.shape == (112, 112, 3)

        first = faces[int(swap)]

        def embed(image, face):
            model = modes[0] if face is first else modes[1]
            if model is None:
                return None
            vector = np.zeros(128 if model == "small" else 512, np.float32)
            vector[0] = 1.0
            return vector, model

        embedder = VisionSuiteFaceEmbedder(SimpleNamespace(embed_face=embed))
        return extract_photo_identities(photo_id, picture, faces, embedder=embedder)

    clustered = cluster_session_identities([collect("first", False), collect("second", True)])
    left, right = clustered.assignments["first"]
    assert left.person_id != right.person_id
    swapped = clustered.assignments["second"]
    assert [f.person_id for f in swapped] == [right.person_id, left.person_id]
    remapped = remap_face_edits_by_identity(
        [left, right], [FaceEdit(face_index=0, overrides=FaceRetouchOverrides(skin_whitening=0.68))], swapped,
    )
    assert [edit.face_index for edit in remapped] == [1]
    targets = build_session_tone_targets(clustered)
    assert all(len(targets[key]) == 2 for key in ("first", "second"))


def test_incompatible_embedding_does_not_receive_another_persons_tone_or_edits() -> None:
    picture = np.full((320, 320, 3), (45, 52, 64), dtype=np.uint8)
    face = _draw_person(picture, 160.0, 160.0, variant="narrow_a")
    local = extract_photo_identities("local", picture, [face])
    # Deliberately return a deep vector identical to the local descriptor.
    provider = SimpleNamespace(name="other-model", embed=lambda *_: local.faces[0].embedding.copy())
    middle = extract_photo_identities("other", picture, [face], embedder=provider)
    repeated = extract_photo_identities("repeat", picture, [face])
    cluster = cluster_session_identities([local, middle, repeated])
    assert cluster.assignments["local"][0].person_id == cluster.assignments["repeat"][0].person_id
    assert cluster.assignments["other"][0].person_id != cluster.assignments["local"][0].person_id
    assert not build_session_tone_targets(cluster).get("other")
    edits = [FaceEdit(face_index=0, overrides=FaceRetouchOverrides(jaw_slim=0.35))]
    assert not remap_face_edits_by_identity(cluster.assignments["local"], edits, cluster.assignments["other"])


@pytest.mark.parametrize("landmarks", [True, False])
def test_local_matching_rejects_a_missing_person_and_recovers_after_mirroring(landmarks: bool) -> None:
    def frame(key: str, variant: str, mirror: bool = False):
        pic = np.full((261, 261, 3), (38, 42, 48), dtype=np.uint8)
        person = _draw_person(pic, 130.0, 130.0, variant=variant)
        # Off-centre shading is reversed in the second exposure.
        pic[:, :110] = (pic[:, :110] * 0.65).astype(np.uint8)
        if not landmarks:
            person.landmarks = person.landmarks[:0]
        if mirror:
            pic = cv2.convertScaleAbs(cv2.flip(pic, 1), alpha=0.79)
        return extract_photo_identities(key, pic, [person])

    first = frame("first", "narrow_a")
    stranger = frame("other", "round_b")
    repeat = frame("repeat", "narrow_a", mirror=True)
    person = first.faces[0]
    assert person.local_signature is not None and person.local_signature.nbytes <= 1024
    result = cluster_session_identities([first, stranger, repeat])
    assert len(result.clusters) == 2
    items = result.assignments
    assert items["first"][0].person_id == items["repeat"][0].person_id != items["other"][0].person_id
    edits = [FaceEdit(face_index=0, overrides=FaceRetouchOverrides(skin_whitening=0.63))]
    assert not remap_face_edits_by_identity(items["first"], edits, items["other"])
    assert remap_face_edits_by_identity(items["first"], edits, items["repeat"]) == edits
    assert set(build_session_tone_targets(result)) == {"first", "repeat"}


def test_local_matching_skips_blank_faces_without_changing_model_scores() -> None:
    pic = np.full((260, 260, 3), 176, dtype=np.uint8)
    face = _draw_person(pic, 130.0, 130.0, variant="narrow_a")
    pic.fill(176)
    local = [extract_photo_identities(key, pic, [face]) for key in ("a", "b")]
    assert len(cluster_session_identities(local, similarity_threshold=0.2).clusters) == 2
    # The local fallback must not alter third party embeddings or their explicit threshold.
    model = SimpleNamespace(name="fixed", embed=lambda *_: np.array([1, 0], np.float32))
    first = extract_photo_identities("a", pic, [face], embedder=model)
    model.embed = lambda *_: np.array([0.8, 0.6], np.float32)
    second = extract_photo_identities("b", pic, [face], embedder=model)
    assert first.faces[0].local_signature is None
    assert cluster_session_identities([first, second]).assignments["b"][0].similarity == 0.8
    assert len(cluster_session_identities([first, second], similarity_threshold=0.85).clusters) == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_local_matching_does_not_break_ties_by_face_order(reverse: bool) -> None:
    pic = np.full((260, 260, 3), 52, dtype=np.uint8)
    face = _draw_person(pic, 130.0, 130.0, variant="round_b")
    one = extract_photo_identities("solo", pic, [face])
    pair = extract_photo_identities("both", pic, [face, face])
    result = cluster_session_identities([one, pair] if reverse else [pair, one])
    assert len(result.clusters) == 3
    assert not build_session_tone_targets(result)


def test_local_matching_finds_late_references_without_retaining_images() -> None:
    from dataclasses import replace

    from portrait_craft.retouch.identity import SessionPhotoFaces

    pic = np.full((260, 260, 3), 52, dtype=np.uint8)
    face = _draw_person(pic, 130.0, 130.0, variant="round_b")
    template = extract_photo_identities("ref", pic, [face]).faces[0]
    signature = template.local_signature
    assert signature is not None and not np.shares_memory(pic, signature)
    rng = np.random.default_rng(42)
    # Identical coarse features keep all candidates active across the block boundary.
    refs = []
    for i in range(520):
        pattern = rng.standard_normal(signature.shape, dtype=np.float32)
        pattern /= np.linalg.norm(pattern, axis=(-2, -1), keepdims=True)
        refs.append(replace(template, face_index=i, local_signature=pattern.astype(signature.dtype)))
    selected = [replace(refs[i], face_index=j) for j, i in enumerate([518, 0, 512])]
    result = cluster_session_identities([SessionPhotoFaces("first", refs), SessionPhotoFaces("last", selected)])
    source = result.assignments["first"]
    assert [a.person_id for a in result.assignments["last"]] == [source[i].person_id for i in (518, 0, 512)]


def test_local_matching_samples_all_feathered_skin_without_converting_the_whole_frame(monkeypatch) -> None:
    from portrait_craft.retouch import identity

    pic = np.random.default_rng(11).integers(20, 210, size=(419, 733, 3), dtype=np.uint8)
    face = _draw_person(pic, 256.0, 188.0, variant="narrow_a")
    face.skin_mask[148:235, 130:190] = 196  # Outside the landmark box
    face.skin_mask[50:60, 200:214] = 28
    reference = identity.extract_face_identity(pic, face, lab_image=rgb_to_lab(pic))
    converted = []

    def measure(crop):
        converted.append(crop.shape[:2])
        return rgb_to_lab(crop)

    monkeypatch.setattr(identity, "rgb_to_lab", measure)
    sample = extract_photo_identities("portrait", pic, [face]).faces[0]
    assert converted and all(h * w < pic.shape[0] * pic.shape[1] // 4 for h, w in converted)
    assert sample.skin_metrics == reference.skin_metrics
    np.testing.assert_array_equal(sample.embedding, reference.embedding)
    np.testing.assert_array_equal(sample.local_signature, reference.local_signature)


def test_empty_face_crop_never_samples_the_opposite_image_edge() -> None:
    from portrait_craft.retouch.identity import align_face_112

    picture = np.full((80, 120, 3), (45, 52, 64), dtype=np.uint8)
    invalid = AnalyzedFace(
        landmarks=np.zeros((0, 2), dtype=np.float32),
        skin_mask=np.zeros(picture.shape[:2], dtype=np.uint8),
        bounds=(-60, 10, -8, 50),
    )
    assert align_face_112(picture, invalid) is None
    first = extract_photo_identities("first", picture, [invalid])
    last = extract_photo_identities("last", picture, [invalid])
    assert not np.any(first.faces[0].embedding)
    assert len(cluster_session_identities([first, last], similarity_threshold=0.0).clusters) == 2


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


def _tone_point(idx: int, x: float | None, y: float | None) -> SessionToneTarget:
    return SessionToneTarget(
        person_id=f"id_{idx}", face_index=idx, target_l_med=72.0, target_a_med=10.0,
        target_b_med=13.0, target_ita_deg=58.0, norm_cx=x, norm_cy=y,
    )


@pytest.mark.parametrize("x,y", [(0.32, 0.5), (0.5, 0.33), (0.57, 0.56)])
def test_missing_session_face_does_not_retarget_a_nearby_person(x: float, y: float) -> None:
    # All these centers are within the global search radius of the remaining
    # face, but none lies inside it. Index zero used to select the bystander.
    regions = [{"x": 450, "y": 215, "width": 100, "height": 70}]
    missing = _tone_point(0, x, y)
    present = _tone_point(1, 0.49, 0.51)
    assert remap_session_tone_targets([missing], regions, (1000, 500)) == []
    aligned = remap_session_tone_targets([missing, present], regions, (1000, 500))
    assert aligned == [present.model_copy(update={"face_index": 0})]
    assert present.face_index == 1


def test_session_remap_preserves_known_faces_after_reordering_and_an_omission() -> None:
    faces = [_tone_point(i, x, 0.5) for i, x in enumerate((0.32, 0.5, 0.68))]
    regions = [{"x": x, "y": 210, "width": 92, "height": 96} for x in (625, 283)]
    mapped = remap_session_tone_targets(faces, regions, (1000, 500))
    assert mapped is not None
    assert [(t.face_index, t.person_id) for t in mapped] == [(0, "id_2"), (1, "id_0")]


def test_session_remap_skips_ambiguous_or_incomplete_spatial_matches() -> None:
    regions = [{"x": x, "y": 200, "width": 100, "height": 100} for x in (420, 480)]
    center = _tone_point(0, 0.5, 0.5)
    for order in (regions, regions[::-1]):
        assert remap_session_tone_targets([center], order, (1000, 500)) == []
        assert remap_session_tone_targets([_tone_point(0, 0.5, None)], order, (1000, 500)) == []
    clash = [_tone_point(i, x, 0.5) for i, x in enumerate((0.45, 0.49))]
    assert remap_session_tone_targets(clash, regions[:1], (1000, 500)) == []
    assert remap_session_tone_targets([center], [{}], (1000, 500)) == []
    legacy = _tone_point(1, None, None)
    assert remap_session_tone_targets([legacy], regions, (1000, 500)) == [legacy]


def test_session_remap_still_respects_the_distance_limit_on_large_faces() -> None:
    regions = [{"x": 100, "y": 100, "width": 800, "height": 300}]
    far = _tone_point(0, 0.8, 0.5)
    exact = _tone_point(0, 0.5, 0.5)
    assert remap_session_tone_targets([far], regions, (1000, 500)) == []
    assert remap_session_tone_targets([exact], regions, (1000, 500), max_center_distance=0) == [exact]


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
