"""Quantifiable local commercial portrait retouching benchmark & regression harness."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import FACEMESH_LIPS
from pydantic import BaseModel, Field

from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.models import ComputeMode, PresetConfig, SessionToneTarget
from portrait_craft.core.pipeline import (
    SUPPORTED_IMAGE_EXTENSIONS,
    RetouchPipeline,
    inspect_directory,
)
from portrait_craft.core.precision import read_working_srgb
from portrait_craft.core.presets import resolve_preset
from portrait_craft.retouch.engine import face_crop_bounds
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.identity import (
    SessionIdentityResult,
    SessionPhotoFaces,
    build_session_tone_targets,
    cluster_session_identities,
    extract_photo_identities,
    remap_session_tone_targets,
)
from portrait_craft.retouch.liquify import DisplacementPatch, apply_displacement_single_remap
from portrait_craft.retouch.session_balance import (
    analyze_frame_exposure_wb,
    session_lighting_groups,
)
from portrait_craft.retouch.skin_sculpt import build_accessory_guards, effective_face_width
from portrait_craft.retouch.skin_tone import compute_ita_metrics, detect_makeup_and_contour_mask
from portrait_craft.retouch.tonal_math import rgb_to_lab

_LIP_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_LIPS for i in edge}))


class FaceBenchmarkMetrics(BaseModel):
    """Objective skin-tone, pore retention, and makeup fidelity metrics for one face."""

    face_index: int = Field(ge=0)
    l_med_before: float
    l_med_after: float
    delta_l_med: float
    ita_deg_before: float
    ita_deg_after: float
    delta_ita_deg: float
    pore_retention_ratio: float = Field(ge=0.0)
    pore_correlation: float | None = Field(default=None, ge=-1.0, le=1.0)
    makeup_chroma_delta: float = Field(ge=0.0)


class ImageBenchmarkResult(BaseModel):
    """Per-image benchmark output."""

    source_path: str
    filename: str
    relative_path: str | None = None
    width: int = 0
    height: int = 0
    faces_detected: int = 0
    geometry_aligned: bool = False
    duration_ms: float = 0.0
    faces: list[FaceBenchmarkMetrics] = Field(default_factory=list)
    mean_pore_retention_ratio: float | None = None
    mean_delta_l_med: float | None = None
    mean_delta_ita_deg: float | None = None
    mean_makeup_chroma_delta: float | None = None
    error: str | None = None


class PersonConsistencyMetrics(BaseModel):
    """Cross-photo skin tone stability for one clustered person across >= 2 images."""

    person_id: str
    person_label: str
    occurrences: int
    l_med_before_std: float
    l_med_after_std: float
    ita_deg_before_std: float
    ita_deg_after_std: float
    mean_l_med_after: float
    mean_ita_deg_after: float


class SessionConsistencySummary(BaseModel):
    """Session-wide identity clustering and cross-photo skin consistency statistics."""

    clusters_count: int
    persons: list[PersonConsistencyMetrics] = Field(default_factory=list)


class BaselineComparison(BaseModel):
    """Diff against a saved baseline BenchmarkReport to detect quality or speed regressions."""

    baseline_preset: str
    avg_pore_retention_delta: float | None = None
    avg_makeup_chroma_delta_change: float | None = None
    avg_duration_ms_delta: float | None = None
    regressions: list[str] = Field(default_factory=list)
    passed: bool = True


class BenchmarkReport(BaseModel):
    """Serializable benchmark report produced by `portrait-craft benchmark`."""

    schema_version: Literal[1] = 1
    preset: str
    compute_mode: ComputeMode = ComputeMode.LOCAL
    session_tone_consistency: bool = False
    total_images: int = 0
    succeeded_images: int = 0
    failed_images: int = 0
    total_duration_ms: float = 0.0
    avg_duration_ms: float = 0.0
    avg_pore_retention_ratio: float | None = None
    avg_makeup_chroma_delta: float | None = None
    images: list[ImageBenchmarkResult] = Field(default_factory=list)
    session_consistency: SessionConsistencySummary | None = None
    baseline_comparison: BaselineComparison | None = None


def _aligned_reference_crop(
    image: RGBImage,
    bounds: tuple[int, int, int, int],
    patch: DisplacementPatch | None,
) -> RGBImage:
    """Sample the source in output coordinates using the renderer's inverse map."""
    left, top, right, bottom = bounds
    crop = image[top:bottom, left:right]
    if patch is None:
        return crop
    px, py, pr, pb = patch.bounds
    x0, y0, x1, y1 = max(left, px), max(top, py), min(right, pr), min(bottom, pb)
    if x0 >= x1 or y0 >= y1:
        return crop
    roi = np.s_[y0 - py:y1 - py, x0 - px:x1 - px]
    affected = patch.affected[roi]
    if not np.any(affected > 1e-4):
        return crop

    # Include source pixels displaced across the crop boundary and the
    # cubic filter footprint. No full-frame colour copy or coordinate grid.
    dx, dy = patch.dx[roi], patch.dy[roi]
    pad = math.ceil(max(float(np.max(np.abs(dx))), float(np.max(np.abs(dy))))) + 4
    ox, oy = max(0, x0 - pad), max(0, y0 - pad)
    window = image[oy:y1 + pad, ox:x1 + pad]
    aligned = apply_displacement_single_remap(
        window, dx, dy, affected,
        bounds=(x0 - ox, y0 - oy, x1 - ox, y1 - oy),
    )
    output = crop.copy()
    output[y0 - top:y1 - top, x0 - left:x1 - left] = aligned[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    return output


def _compute_face_benchmark_metrics(
    before_arr: RGBImage,
    after_arr: RGBImage,
    faces: list[AnalyzedFace],
    *,
    displacement: DisplacementPatch | None = None,
    warped_faces: list[AnalyzedFace] | None = None,
) -> list[FaceBenchmarkMetrics]:
    results: list[FaceBenchmarkMetrics] = []
    if displacement is not None and (warped_faces is None or len(warped_faces) != len(faces)):
        raise ValueError("Geometry benchmark requires matching source and warped face masks.")
    # Identity indices follow the source order even if a warp crosses two centres.
    order = sorted(range(len(faces)), key=lambda i: faces[i].bounds[0] + faces[i].bounds[2])
    for face_index, original_index in enumerate(order):
        face = (warped_faces if displacement is not None and warped_faces is not None else faces)[original_index]
        cx0, cy0, cx1, cy1 = face_crop_bounds(face, before_arr.shape)
        if cx1 - cx0 < 16 or cy1 - cy0 < 16:
            continue
        b_crop = _aligned_reference_crop(before_arr, (cx0, cy0, cx1, cy1), displacement)
        a_crop = after_arr[cy0:cy1, cx0:cx1]
        local_lm = face.landmarks - np.array([cx0, cy0], dtype=np.float32)
        raw_mask = face.skin_mask[cy0:cy1, cx0:cx1]
        guards = build_accessory_guards(b_crop, local_lm, raw_mask)
        working_mask = guards.working_skin_mask
        face_width = effective_face_width(local_lm, working_mask)

        lab_before = rgb_to_lab(b_crop)
        lab_after = rgb_to_lab(a_crop)
        m_before = compute_ita_metrics(lab_before, working_mask)
        m_after = compute_ita_metrics(lab_after, working_mask)

        # Healthy core skin for micro-pore high-frequency retention measurement.
        erode_r = max(1, round(face_width * 0.015))
        ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
        core_eroded = cv2.erode((working_mask > 155).astype(np.uint8) * 255, ek) > 0
        healthy = (
            core_eroded
            & (guards.anatomy_protect_mask < 0.25)
            & (guards.eyeglass_frame_mask < 30)
            & (lab_before[:, :, 0] > 20.0)
            & (lab_before[:, :, 0] < 92.0)
        )
        if int(np.count_nonzero(healthy)) < 24:
            healthy = working_mask > 120

        sigma_pore = max(0.75, face_width * 0.0045)
        sigma_outer = max(2.0, face_width * 0.014)
        l_b = lab_before[:, :, 0]
        l_a = lab_after[:, :, 0]
        pore_b = cv2.GaussianBlur(l_b, (0, 0), sigma_pore) - cv2.GaussianBlur(l_b, (0, 0), sigma_outer)
        pore_a = cv2.GaussianBlur(l_a, (0, 0), sigma_pore) - cv2.GaussianBlur(l_a, (0, 0), sigma_outer)
        pore_ratio = 1.0
        correlation = None
        if int(np.count_nonzero(healthy)) >= 16:
            original, edited = pore_b[healthy], pore_a[healthy]
            std_b, std_a = float(np.std(original)), float(np.std(edited))
            if std_b >= 0.22:
                pore_ratio = float(np.clip(std_a / std_b, 0.0, 2.0))
                # Energy can rise with noise or sharpening. Measure whether
                # detail remains in the same places as the original texture.
                if std_a > 1e-6:
                    original -= original.mean()
                    edited -= edited.mean()
                    covariance = float(np.mean(original * edited, dtype=np.float64))
                    correlation = round(float(np.clip(covariance / (std_a * std_b), -1.0, 1.0)), 4)

        makeup_guard = detect_makeup_and_contour_mask(lab_before, local_lm, working_mask, face_width)
        makeup_zone = makeup_guard.makeup_mask > 0.25
        if int(np.count_nonzero(makeup_zone)) < 24 and len(local_lm) >= max(_LIP_INDICES) + 1:
            lip_mask = np.zeros(b_crop.shape[:2], dtype=np.uint8)
            hull = cv2.convexHull(np.rint(local_lm[list(_LIP_INDICES)]).astype(np.int32))
            cv2.fillConvexPoly(lip_mask, hull, 255)
            makeup_zone = lip_mask > 0

        if int(np.count_nonzero(makeup_zone)) >= 12:
            da = float(np.mean(lab_after[:, :, 1][makeup_zone]) - np.mean(lab_before[:, :, 1][makeup_zone]))
            db = float(np.mean(lab_after[:, :, 2][makeup_zone]) - np.mean(lab_before[:, :, 2][makeup_zone]))
            makeup_delta = float(math.hypot(da, db))
        else:
            makeup_delta = 0.0

        results.append(
            FaceBenchmarkMetrics(
                face_index=face_index,
                l_med_before=round(m_before.l_med, 2),
                l_med_after=round(m_after.l_med, 2),
                delta_l_med=round(m_after.l_med - m_before.l_med, 2),
                ita_deg_before=round(m_before.ita_deg, 2),
                ita_deg_after=round(m_after.ita_deg, 2),
                delta_ita_deg=round(m_after.ita_deg - m_before.ita_deg, 2),
                pore_retention_ratio=round(pore_ratio, 4),
                pore_correlation=correlation,
                makeup_chroma_delta=round(makeup_delta, 3),
            )
        )
    return results


def compare_with_baseline(
    current: BenchmarkReport,
    baseline: BenchmarkReport,
    *,
    max_pore_drop: float = 0.05,
    max_makeup_drift: float = 1.5,
) -> BaselineComparison:
    """Compare a benchmark run against a reference baseline report and flag regressions."""
    regressions: list[str] = []

    pore_delta = (
        round(current.avg_pore_retention_ratio - baseline.avg_pore_retention_ratio, 4)
        if current.avg_pore_retention_ratio is not None and baseline.avg_pore_retention_ratio is not None
        else None
    )
    if pore_delta is not None and pore_delta < -max_pore_drop:
        regressions.append(
            f"Average pore retention dropped by {abs(pore_delta):.4f} "
            f"(from {baseline.avg_pore_retention_ratio:.4f} to {current.avg_pore_retention_ratio:.4f})."
        )

    makeup_change = (
        round(current.avg_makeup_chroma_delta - baseline.avg_makeup_chroma_delta, 3)
        if current.avg_makeup_chroma_delta is not None and baseline.avg_makeup_chroma_delta is not None
        else None
    )
    if makeup_change is not None and makeup_change > max_makeup_drift:
        regressions.append(
            f"Average makeup chroma delta increased by {makeup_change:.3f} "
            f"(from {baseline.avg_makeup_chroma_delta:.3f} to {current.avg_makeup_chroma_delta:.3f})."
        )

    def _image_match_keys(images: list[ImageBenchmarkResult]) -> dict[int, str]:
        if all(item.relative_path for item in images):
            return {idx: str(item.relative_path) for idx, item in enumerate(images)}
        if not images:
            return {}
        try:
            parents = [str(Path(item.source_path).parent) for item in images]
            common = os.path.commonpath(parents)
        except ValueError:
            common = ""
        keys: dict[int, str] = {}
        for idx, item in enumerate(images):
            if item.relative_path:
                keys[idx] = item.relative_path
            elif common:
                try:
                    keys[idx] = Path(item.source_path).relative_to(common).as_posix()
                except ValueError:
                    keys[idx] = item.source_path
            else:
                keys[idx] = item.source_path
        return keys

    base_keys = _image_match_keys(baseline.images)
    baseline_by_key = {base_keys[idx]: item for idx, item in enumerate(baseline.images)}
    cur_keys = _image_match_keys(current.images)
    for idx, item in enumerate(current.images):
        match_key = cur_keys[idx]
        label = item.relative_path or match_key or item.filename
        ref = baseline_by_key.get(match_key)
        if ref is None:
            continue
        if item.error is not None and ref.error is None:
            regressions.append(f"{label}: processing failed ({item.error}).")
            continue
        if item.faces_detected < ref.faces_detected:
            regressions.append(
                f"{label}: detected faces dropped from {ref.faces_detected} to {item.faces_detected}."
            )
        if (
            item.mean_pore_retention_ratio is not None
            and ref.mean_pore_retention_ratio is not None
            and (ref.mean_pore_retention_ratio - item.mean_pore_retention_ratio) > max_pore_drop
        ):
            regressions.append(
                f"{label}: pore retention dropped from {ref.mean_pore_retention_ratio:.4f} "
                f"to {item.mean_pore_retention_ratio:.4f}."
            )

    dur_delta = round(current.avg_duration_ms - baseline.avg_duration_ms, 2)
    return BaselineComparison(
        baseline_preset=baseline.preset,
        avg_pore_retention_delta=pore_delta,
        avg_makeup_chroma_delta_change=makeup_change,
        avg_duration_ms_delta=dur_delta,
        regressions=regressions,
        passed=len(regressions) == 0,
    )


def _resolve_benchmark_inputs(
    pipeline: RetouchPipeline,
    input_target: str | Path,
    *,
    recursive: bool = False,
    max_images: int | None = None,
) -> list[Path]:
    resolved = pipeline.path_guard.validate_readable_path(input_target, must_exist=True)
    if resolved.is_file():
        if resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {resolved.suffix}")
        return [resolved]
    inspection = inspect_directory(resolved, recursive=recursive)
    paths = [Path(item.path) for item in inspection.images]
    if max_images is not None:
        paths = paths[:max_images]
    return paths


async def run_benchmark(
    pipeline: RetouchPipeline,
    input_target: str | Path,
    *,
    preset_name: str = "commercial_portrait",
    preset_override: PresetConfig | None = None,
    compute_mode: ComputeMode = ComputeMode.LOCAL,
    recursive: bool = False,
    max_images: int | None = None,
    session_tone_consistency: bool = False,
    session_tone_strength: float = 0.65,
    baseline: BenchmarkReport | None = None,
) -> BenchmarkReport:
    """Run non-destructive objective benchmark over a file or folder of portraits."""
    preset = preset_override or resolve_preset(preset_name)
    pipeline.validate_export_preset(preset)
    resolved_root = pipeline.path_guard.validate_readable_path(input_target, must_exist=True)
    input_root = resolved_root if resolved_root.is_dir() else None
    image_paths = _resolve_benchmark_inputs(
        pipeline,
        resolved_root,
        recursive=recursive,
        max_images=max_images,
    )
    provider = pipeline.compute_registry.get(compute_mode)

    session_targets: dict[str, list[SessionToneTarget]] = {}
    before_photo_identities: list[SessionPhotoFaces] = []
    before_photo_dims: dict[str, tuple[int, int]] = {}
    clustered_before: SessionIdentityResult | None = None
    if len(image_paths) >= 2:
        from portrait_craft.retouch.identity import VisionSuiteFaceEmbedder

        embedder = VisionSuiteFaceEmbedder(pipeline.local_compute.vision_suite)
        frame_stats = []
        for path in image_paths:
            try:
                entry = await pipeline._get_or_build_preview_entry(path)
                arr = np.asarray(entry.view, dtype=np.uint8)
                before_photo_dims[str(path)] = (arr.shape[1], arr.shape[0])
                if session_tone_consistency and len(image_paths) >= 4:
                    frame_stats.append(analyze_frame_exposure_wb(str(path), arr, entry.analyzed_faces))
                before_photo_identities.append(
                    extract_photo_identities(str(path), arr, entry.analyzed_faces, embedder=embedder)
                )
            except Exception:
                continue
        if session_tone_consistency and len(before_photo_identities) >= 2:
            clustered_before = cluster_session_identities(before_photo_identities)
            eff_whiten = (
                min(0.25, preset.strengths.skin_whitening)
                if preset.child_safe
                else preset.strengths.skin_whitening
            )
            session_targets = build_session_tone_targets(
                clustered_before,
                strength=session_tone_strength,
                min_occurrences=2,
                whitening_strength=eff_whiten,
                lighting_groups=session_lighting_groups(frame_stats),
            )

    results: list[ImageBenchmarkResult] = []
    bench_faces_by_photo: dict[
        str, tuple[tuple[int, int], list[tuple[int, int, int, int]], list[FaceBenchmarkMetrics]]
    ] = {}
    total_ms = 0.0

    for path in image_paths:
        started = time.perf_counter()
        try:
            with TemporaryDirectory(prefix="portrait-craft-bench-") as tmp_dir:
                working_path, _ = await pipeline._stage_raw_decode(path, Path(tmp_dir))
                base_image = read_working_srgb(working_path)
            dimensions = base_image.size
            before_arr = np.asarray(base_image.to_image(), dtype=np.uint8)
            bodies = None
            if isinstance(provider, LocalComputeProvider):
                analyzed_faces = provider.engine.analyze(before_arr)
                bodies = (
                    provider.engine.analyze_bodies(before_arr)
                    if provider.body_pose_available
                    else []
                )
                face_summary = provider.engine.summarize(
                    analyzed_faces,
                    before_arr.shape,
                    provider=provider.name,
                    bodies=bodies,
                )
            else:
                face_summary = await provider.inspect_faces(path)
                analyzed_faces = pipeline.local_compute.engine.restore_faces(before_arr, face_summary)

            aligned_targets = remap_session_tone_targets(
                session_targets.get(str(path)),
                face_summary.subject_regions,
                base_image.size,
            )
            geometry: dict[str, Any] = {}
            rendered_working, _ = await pipeline._render_precision(
                provider,
                base_image,
                preset,
                face_summary,
                analyzed_faces=analyzed_faces,
                analyzed_bodies=bodies,
                session_tone_targets=aligned_targets,
                capture_geom_outputs=geometry,
            )
            displacement = geometry.get("displacement_patch")
            warped_faces = geometry.get("warped_faces")
            geometry.clear()
            del base_image, bodies
            after_arr = np.asarray(rendered_working.to_image(), dtype=np.uint8)
            del rendered_working
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            face_metrics = _compute_face_benchmark_metrics(
                before_arr, after_arr, analyzed_faces,
                displacement=displacement, warped_faces=warped_faces,
            )
            geometry_aligned = displacement is not None
            del before_arr, after_arr, displacement, warped_faces
            if len(image_paths) >= 2 and analyzed_faces and face_metrics:
                # Session matching needs only coordinates. A retained full-size
                # skin mask per person would grow with the entire photo folder.
                boxes = sorted(
                    (face.bounds for face in analyzed_faces),
                    key=lambda box: box[0] + box[2],
                )
                bench_faces_by_photo[str(path)] = (
                    dimensions, [boxes[m.face_index] for m in face_metrics], face_metrics,
                )
            del analyzed_faces

            mean_pore = (
                round(sum(f.pore_retention_ratio for f in face_metrics) / len(face_metrics), 4)
                if face_metrics
                else None
            )
            mean_dl = (
                round(sum(f.delta_l_med for f in face_metrics) / len(face_metrics), 2)
                if face_metrics
                else None
            )
            mean_dita = (
                round(sum(f.delta_ita_deg for f in face_metrics) / len(face_metrics), 2)
                if face_metrics
                else None
            )
            mean_makeup = (
                round(sum(f.makeup_chroma_delta for f in face_metrics) / len(face_metrics), 3)
                if face_metrics
                else None
            )
            rel_path = (
                path.relative_to(input_root).as_posix() if input_root is not None else path.name
            )
            results.append(
                ImageBenchmarkResult(
                    source_path=str(path),
                    filename=path.name,
                    relative_path=rel_path,
                    width=dimensions[0],
                    height=dimensions[1],
                    geometry_aligned=geometry_aligned,
                    faces_detected=face_summary.faces_detected,
                    duration_ms=elapsed_ms,
                    faces=face_metrics,
                    mean_pore_retention_ratio=mean_pore,
                    mean_delta_l_med=mean_dl,
                    mean_delta_ita_deg=mean_dita,
                    mean_makeup_chroma_delta=mean_makeup,
                )
            )
            total_ms += elapsed_ms
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            total_ms += elapsed_ms
            rel_path = (
                path.relative_to(input_root).as_posix() if input_root is not None else path.name
            )
            results.append(
                ImageBenchmarkResult(
                    source_path=str(path),
                    filename=path.name,
                    relative_path=rel_path,
                    duration_ms=elapsed_ms,
                    error=str(exc),
                )
            )

    succeeded = [r for r in results if r.error is None]
    failed = [r for r in results if r.error is not None]
    pore_vals = [r.mean_pore_retention_ratio for r in succeeded if r.mean_pore_retention_ratio is not None]
    makeup_vals = [r.mean_makeup_chroma_delta for r in succeeded if r.mean_makeup_chroma_delta is not None]

    session_summary: SessionConsistencySummary | None = None
    if len(before_photo_identities) >= 2:
        clustered_before = clustered_before or cluster_session_identities(before_photo_identities)
        before_feats_by_photo = {
            photo.photo_id: {face.face_index: face for face in photo.faces}
            for photo in before_photo_identities
        }
        before_by_pid: dict[str, list[tuple[float, float]]] = {}
        after_by_pid: dict[str, list[tuple[float, float]]] = {}
        for photo_id, items in clustered_before.assignments.items():
            bench_entry = bench_faces_by_photo.get(photo_id)
            if bench_entry is None:
                continue
            (aw, ah), ordered_boxes, metric_list = bench_entry
            (bw, bh) = before_photo_dims.get(photo_id, (aw, ah))
            before_feat_map = before_feats_by_photo.get(photo_id, {})

            # Pair each before identity item cleanly to its physical post-edit face metric in the same photo.
            used_after: set[int] = set()
            for item in items:
                matched_idx: int | None = None
                if (
                    len(items) == len(metric_list)
                    and 0 <= item.face_index < len(metric_list)
                    and metric_list[item.face_index].face_index == item.face_index
                ):
                    matched_idx = item.face_index
                elif before_feat := before_feat_map.get(item.face_index):
                    bx0, by0, bx1, by1 = before_feat.box
                    bcx = ((bx0 + bx1) * 0.5) / max(1, bw)
                    bcy = ((by0 + by1) * 0.5) / max(1, bh)
                    best_dist = 0.25
                    for a_idx, box in enumerate(ordered_boxes):
                        if a_idx in used_after or a_idx >= len(metric_list):
                            continue
                        ax0, ay0, ax1, ay1 = box
                        acx = ((ax0 + ax1) * 0.5) / max(1, aw)
                        acy = ((ay0 + ay1) * 0.5) / max(1, ah)
                        dist = math.hypot(acx - bcx, acy - bcy)
                        if dist <= best_dist:
                            best_dist = dist
                            matched_idx = a_idx
                if matched_idx is None or matched_idx in used_after:
                    continue
                used_after.add(matched_idx)
                m = metric_list[matched_idx]
                before_by_pid.setdefault(item.person_id, []).append(
                    (m.l_med_before, m.ita_deg_before)
                )
                after_by_pid.setdefault(item.person_id, []).append(
                    (m.l_med_after, m.ita_deg_after)
                )
        person_metrics: list[PersonConsistencyMetrics] = []
        for cluster in clustered_before.clusters:
            if cluster.occurrences < 2:
                continue
            b_vals = before_by_pid.get(cluster.person_id, [])
            a_vals = after_by_pid.get(cluster.person_id, [])
            if len(b_vals) < 2 or len(a_vals) < 2:
                continue
            b_l = [v[0] for v in b_vals]
            b_ita = [v[1] for v in b_vals]
            a_l = [v[0] for v in a_vals]
            a_ita = [v[1] for v in a_vals]
            person_metrics.append(
                PersonConsistencyMetrics(
                    person_id=cluster.person_id,
                    person_label=cluster.person_label,
                    occurrences=len(a_vals),
                    l_med_before_std=round(float(np.std(b_l)), 3),
                    l_med_after_std=round(float(np.std(a_l)), 3),
                    ita_deg_before_std=round(float(np.std(b_ita)), 3),
                    ita_deg_after_std=round(float(np.std(a_ita)), 3),
                    mean_l_med_after=round(float(np.mean(a_l)), 2),
                    mean_ita_deg_after=round(float(np.mean(a_ita)), 2),
                )
            )
        session_summary = SessionConsistencySummary(
            clusters_count=len(clustered_before.clusters),
            persons=person_metrics,
        )

    report = BenchmarkReport(
        preset=preset.name,
        compute_mode=compute_mode,
        session_tone_consistency=session_tone_consistency,
        total_images=len(results),
        succeeded_images=len(succeeded),
        failed_images=len(failed),
        total_duration_ms=round(total_ms, 2),
        avg_duration_ms=round(total_ms / max(1, len(results)), 2),
        avg_pore_retention_ratio=round(sum(pore_vals) / len(pore_vals), 4) if pore_vals else None,
        avg_makeup_chroma_delta=round(sum(makeup_vals) / len(makeup_vals), 3) if makeup_vals else None,
        images=results,
        session_consistency=session_summary,
    )
    if baseline is not None:
        report.baseline_comparison = compare_with_baseline(report, baseline)
    return report
