"""Tests for the quantifiable portrait benchmark module and CLI command."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from portrait_craft.cli.main import app as cli_app
from portrait_craft.core.benchmark import (
    BenchmarkReport,
    ImageBenchmarkResult,
    _aligned_reference_crop,
    _compute_face_benchmark_metrics,
    compare_with_baseline,
    run_benchmark,
)
from portrait_craft.core.models import ComputeMode
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.engine import warp_analyzed_faces
from portrait_craft.retouch.face import (
    FACE_OVAL,
    AnalyzedFace,
    FaceAnalyzer,
    LandmarkSkinMaskBuilder,
)
from portrait_craft.retouch.liquify import DisplacementPatch, apply_displacement_single_remap
from portrait_craft.runtime import create_container


def _sample_landmarks(cx: float = 150.0, cy: float = 150.0) -> np.ndarray:
    lm = np.tile(np.array([cx, cy], dtype=np.float32), (478, 1))
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    lm[list(FACE_OVAL), 0] = cx + np.cos(angles) * 60.0
    lm[list(FACE_OVAL), 1] = cy + np.sin(angles) * 80.0
    lm[33] = (cx - 26.0, cy - 12.0)
    lm[263] = (cx + 26.0, cy - 12.0)
    lm[61] = (cx - 18.0, cy + 34.0)
    lm[291] = (cx + 18.0, cy + 34.0)
    return lm


def _textured_portrait() -> tuple[np.ndarray, AnalyzedFace]:
    rng = np.random.default_rng(707)
    lm = _sample_landmarks(150.0, 150.0)
    image = np.full((300, 300, 3), (60, 68, 82), dtype=np.float32)
    oval = np.rint(lm[list(FACE_OVAL)]).astype(np.int32)
    poly_mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [oval], 255)
    skin_patch = np.full((300, 300, 3), (195.0, 150.0, 128.0), dtype=np.float32)
    skin_patch += rng.normal(0.0, 4.5, (300, 300, 3)).astype(np.float32)
    image[poly_mask > 0] = skin_patch[poly_mask > 0]
    u8 = np.rint(np.clip(image, 0, 255)).astype(np.uint8)
    face = LandmarkSkinMaskBuilder().build(u8.shape, lm)
    return u8, face


@pytest.mark.parametrize("box", [(86, 20, 232, 217), (0, 34, 192, 184), (253, 249, 300, 300)])
def test_benchmark_samples_across_face_crop_boundaries_with_renderer_interpolation(box) -> None:
    rng = np.random.default_rng(7782)
    rgb = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    rect = (0, 9, 241, 256)
    shape = (247, 241)
    dx, dy = (rng.uniform(-22, 22, shape).astype(np.float32) for _ in range(2))
    mask = (rng.random(shape) > 0.3).astype(np.float32)
    patch = DisplacementPatch(rect, dx, dy, mask)
    full = apply_displacement_single_remap(rgb, dx, dy, mask, bounds=rect)
    left, top, right, bottom = box
    sampled = _aligned_reference_crop(rgb, box, patch)
    np.testing.assert_array_equal(sampled, full[top:bottom, left:right])
    np.testing.assert_array_equal(_aligned_reference_crop(rgb, box, None), rgb[top:bottom, left:right])


def test_benchmark_distinguishes_relocated_texture_from_same_energy_noise() -> None:
    source, face = _textured_portrait()
    shape = source.shape[:2]
    dx = np.full(shape, -23.5, np.float32)
    dy = np.full(shape, 9.25, np.float32)
    mask = np.ones(shape, np.float32)
    patch = DisplacementPatch((0, 0, 300, 300), dx, dy, mask)
    moved = apply_displacement_single_remap(source, dx, dy, mask)
    warped = warp_analyzed_faces([face], patch)
    same, = _compute_face_benchmark_metrics(
        source, moved, [face], displacement=patch, warped_faces=warped,
    )
    assert same.pore_retention_ratio == 1.0
    assert same.pore_correlation == 1.0
    assert same.delta_l_med == same.delta_ita_deg == same.makeup_chroma_delta == 0
    with pytest.raises(ValueError, match="warped face masks"):
        _compute_face_benchmark_metrics(source, moved, [face], displacement=patch)

    rng = np.random.default_rng(19)
    scrambled = source.copy()
    samples = face.skin_mask > 160
    scrambled[samples] = rng.permutation(scrambled[samples])
    shuffled, = _compute_face_benchmark_metrics(source, scrambled, [face])
    assert 0.9 < shuffled.pore_retention_ratio < 1.1
    assert shuffled.pore_correlation is not None and abs(shuffled.pore_correlation) < 0.1


async def test_benchmark_consumes_geometry_from_the_measured_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, face = _textured_portrait()
    path = tmp_path / "geometry.png"
    Image.fromarray(source).save(path)
    container = create_container(read_roots=[tmp_path])
    monkeypatch.setattr(container.local_compute.engine, "analyze", lambda image: [face])
    shape = source.shape[:2]
    dx = np.full(shape, -28, np.float32)
    dy = np.full(shape, 13, np.float32)
    mask = np.ones(shape, np.float32)
    patch = DisplacementPatch((0, 0, 300, 300), dx, dy, mask)

    async def render(*args, capture_geom_outputs, **kwargs):
        capture_geom_outputs["warped_faces"] = warp_analyzed_faces([face], patch)
        capture_geom_outputs["displacement_patch"] = patch
        shifted = apply_displacement_single_remap(source, dx, dy, mask)
        return WorkingImage(shifted.astype(np.float32) / 255.0), []

    monkeypatch.setattr(container.pipeline, "_render_precision", render)
    report = await run_benchmark(container.pipeline, path)
    image = report.images[0]
    assert image.error is None and image.geometry_aligned
    assert image.mean_pore_retention_ratio == 1.0
    assert image.faces[0].pore_correlation == 1.0
    assert image.mean_makeup_chroma_delta == 0.0


async def test_run_benchmark_and_baseline_regression_detection(tmp_path: Path) -> None:
    src_dir = tmp_path / "bench_in"
    src_dir.mkdir()
    img_arr, face = _textured_portrait()
    photo = src_dir / "sample.png"
    Image.fromarray(img_arr).save(photo)
    original_bytes = photo.read_bytes()

    class _MockFace(FaceAnalyzer):
        name = "bench-mock"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face]

    container = create_container(read_roots=[src_dir])
    container.local_compute.engine.face_analyzer = _MockFace()

    report = await run_benchmark(container.pipeline, src_dir, preset_name="natural_portrait")
    assert report.total_images == 1
    assert report.succeeded_images == 1
    assert report.avg_pore_retention_ratio is not None
    assert 0.5 <= report.avg_pore_retention_ratio <= 1.2
    assert report.images[0].faces_detected == 1
    assert report.images[0].duration_ms >= 0.0
    assert photo.read_bytes() == original_bytes

    same_diff = compare_with_baseline(report, report)
    assert same_diff.passed is True
    assert same_diff.regressions == []

    # Simulate a severe pore retention regression in current vs baseline.
    regressed = report.model_copy(
        update={
            "avg_pore_retention_ratio": max(0.0, (report.avg_pore_retention_ratio or 0.9) - 0.18),
        }
    )
    diff = compare_with_baseline(regressed, report)
    assert diff.passed is False
    assert any("pore retention" in msg.lower() for msg in diff.regressions)


def test_benchmark_cli_outputs_json_and_enforces_baseline_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_dir = tmp_path / "cli_in"
    out_dir = tmp_path / "cli_out"
    src_dir.mkdir()
    out_dir.mkdir()
    img_arr, face = _textured_portrait()
    photo = src_dir / "portrait.jpg"
    Image.fromarray(img_arr).save(photo, quality=95)

    class _MockFace(FaceAnalyzer):
        name = "bench-cli-mock"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face]

    def _patched_container(*, read_roots=None, write_roots=None):
        container = create_container(read_roots=read_roots, write_roots=write_roots)
        container.local_compute.engine.face_analyzer = _MockFace()
        return container

    monkeypatch.setattr("portrait_craft.cli.main.create_container", _patched_container)

    runner = CliRunner()
    report_path = out_dir / "baseline.json"
    res = runner.invoke(
        cli_app,
        [
            "benchmark",
            str(photo),
            "--preset",
            "natural_portrait",
            "--json",
            "--output",
            str(report_path),
            "--read-root",
            str(src_dir),
            "--write-root",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    parsed = BenchmarkReport.model_validate(json.loads(res.stdout))
    assert parsed.total_images == 1
    assert report_path.is_file()

    # Artificially raise the baseline's pore retention so the real run triggers regression exit code 2.
    strict_baseline = report_path.with_name("strict_baseline.json")
    strict_data = json.loads(report_path.read_text(encoding="utf-8"))
    strict_data["avg_pore_retention_ratio"] = 1.9
    strict_baseline.write_text(json.dumps(strict_data), encoding="utf-8")

    fail_res = runner.invoke(
        cli_app,
        [
            "benchmark",
            str(photo),
            "--preset",
            "natural_portrait",
            "--baseline",
            str(strict_baseline),
            "--fail-on-regression",
            "--read-root",
            str(src_dir),
            "--read-root",
            str(out_dir),
        ],
    )
    assert fail_res.exit_code == 2


async def test_benchmark_preserves_before_identity_assignments_without_reclustering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_dir = tmp_path / "pair"
    src_dir.mkdir()
    img1, face1 = _textured_portrait()
    img2 = np.clip(img1.astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
    p1 = src_dir / "p1.png"
    p2 = src_dir / "p2.png"
    Image.fromarray(img1).save(p1)
    Image.fromarray(img2).save(p2)

    class _MockFace(FaceAnalyzer):
        name = "bench-pair-mock"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face1]

    container = create_container(read_roots=[src_dir])
    container.local_compute.engine.face_analyzer = _MockFace()

    def _forbidden_recluster(*args, **kwargs):
        raise AssertionError("run_benchmark should reuse before identity assignments instead of reclustering after edits")

    # Verify cluster_session_identities is called only once (for before faces, not twice for before + after).
    import portrait_craft.core.benchmark as bench_mod

    orig_cluster = bench_mod.cluster_session_identities
    calls = 0

    def _counted_cluster(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            _forbidden_recluster()
        return orig_cluster(*args, **kwargs)

    monkeypatch.setattr(bench_mod, "cluster_session_identities", _counted_cluster)

    report = await run_benchmark(
        container.pipeline,
        src_dir,
        preset_name="natural_portrait",
        session_tone_consistency=True,
    )
    assert report.session_consistency is not None
    assert len(report.session_consistency.persons) == 1
    assert report.session_consistency.persons[0].occurrences == 2
    assert calls == 1


def test_compare_with_baseline_handles_duplicate_filenames_across_subfolders() -> None:
    baseline = BenchmarkReport(
        preset="commercial_portrait",
        compute_mode=ComputeMode.LOCAL,
        total_images=2,
        succeeded_images=2,
        failed_images=0,
        total_duration_ms=200.0,
        avg_duration_ms=100.0,
        avg_pore_retention_ratio=0.92,
        avg_makeup_chroma_delta=0.8,
        images=[
            ImageBenchmarkResult(
                source_path="/shoot/session-a/portrait.jpg",
                filename="portrait.jpg",
                relative_path="session-a/portrait.jpg",
                faces_detected=1,
                mean_pore_retention_ratio=0.92,
            ),
            ImageBenchmarkResult(
                source_path="/shoot/session-b/portrait.jpg",
                filename="portrait.jpg",
                relative_path="session-b/portrait.jpg",
                faces_detected=2,
                mean_pore_retention_ratio=0.92,
            ),
        ],
    )
    assert compare_with_baseline(baseline, baseline).passed is True

    regressed = baseline.model_copy(
        update={
            "images": [
                baseline.images[0],
                baseline.images[1].model_copy(update={"faces_detected": 1}),
            ]
        }
    )
    diff = compare_with_baseline(regressed, baseline)
    assert diff.passed is False
    assert any("session-b/portrait.jpg" in msg for msg in diff.regressions)
