"""Asynchronous batch job manager with per-image fault isolation and WS broadcasts."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sqlite3
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from portrait_craft.ai_runtime.orchestrator import (
    determine_batch_perception_slots,
    prewarm_batch_stage_first,
)
from portrait_craft.core.delivery import (
    PreparedDeliveryItem,
    file_fingerprint,
    manifest_progress,
    record_manifest_item,
    recover_delivery_manifest,
    result_files,
    verify_manifest,
    write_manifest,
)
from portrait_craft.core.models import (
    BatchJobStatus,
    BatchRequest,
    ColorMatchSettings,
    ComputeMode,
    DeliveryManifest,
    DeliveryManifestItem,
    DeliveryRequest,
    DeliveryVerification,
    ImageTaskResult,
    PresetConfig,
    SessionToneTarget,
    SingleRetouchRequest,
)
from portrait_craft.core.pipeline import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_RAW_EXTENSIONS,
    RetouchPipeline,
    inspect_directory,
)
from portrait_craft.core.precision import read_working_srgb
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.security import PathGuard
from portrait_craft.core.watermark import deduplicate_stem, render_export_stem
from portrait_craft.retouch.color_match import PreparedColorMatch
from portrait_craft.retouch.identity import (
    VisionSuiteFaceEmbedder,
    build_session_tone_targets,
    cluster_session_identities,
    extract_photo_identities,
)
from portrait_craft.retouch.session_balance import (
    FrameBalanceDelta,
    analyze_frame_exposure_wb,
    apply_balance_delta_to_preset,
    compute_session_exposure_wb_deltas,
)

TERMINAL_JOB_STATUSES = frozenset({"completed", "partial_failed", "failed", "cancelled"})
PROGRESS_INTERVAL_SECONDS = 0.1
logger = logging.getLogger(__name__)


class JobNotFoundError(KeyError):
    """Raised when querying an unknown job ID."""


def _resolve_batch_concurrency(explicit: int | None) -> int:
    if explicit is not None:
        return max(1, min(8, int(explicit)))
    raw = (os.environ.get("PORTRAIT_CRAFT_BATCH_WORKERS") or "").strip()
    if raw.isdigit():
        return max(1, min(8, int(raw)))
    cpu_count = os.cpu_count() or 4
    cpu_target = max(1, min(4, max(2, cpu_count // 2)))
    try:
        from portrait_craft.ai_runtime.hardware import _default_ram_probe

        _total_mb, avail_mb = _default_ram_probe()
        # Reserve ~3.2 GB available RAM budget per concurrent full-resolution worker
        ram_cap = max(1, avail_mb // 3200)
        return max(1, min(cpu_target, ram_cap))
    except Exception:
        return cpu_target


def _resolve_heavy_high_mp_concurrency() -> int:
    """Cap simultaneous >=28MB RAW / 16-bit full-res exports to prevent 50MP-100MP RAM swap thrashing."""
    try:
        from portrait_craft.ai_runtime.hardware import _default_ram_probe

        _total_mb, avail_mb = _default_ram_probe()
        return max(1, min(3, avail_mb // 4200))
    except Exception:
        return 1


class JobManager:
    """Manages queued/running retouching jobs and live status subscribers."""

    def __init__(
        self,
        pipeline: RetouchPipeline,
        path_guard: PathGuard,
        *,
        state_db_path: Path | None = None,
        max_concurrency: int | None = None,
        telemetry: object | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.path_guard = path_guard
        self.telemetry = telemetry
        self._workers = asyncio.Semaphore(_resolve_batch_concurrency(max_concurrency))
        self._heavy_frame_workers = asyncio.Semaphore(_resolve_heavy_high_mp_concurrency())
        self._state_db_path = Path(state_db_path) if state_db_path is not None else None
        self._jobs: dict[str, BatchJobStatus] = {}
        # Immutable retry payloads may contain hundreds of independent edit recipes.
        self._requests: dict[str, tuple[str, str]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancelled: set[str] = set()
        self._subscribers: dict[str, set[asyncio.Queue[None]]] = {}
        self._active_outputs: set[str] = set()
        self._session_tone_cache: dict[
            tuple[tuple[str, ...], float, float], dict[str, list[SessionToneTarget]]
        ] = {}
        self._session_balance_cache: dict[
            tuple[tuple[tuple[str, int, int], ...], float], dict[str, FrameBalanceDelta]
        ] = {}
        if self._state_db_path is not None:
            self._init_state_db()
            self._load_persisted_jobs()

    def _init_state_db(self) -> None:
        assert self._state_db_path is not None
        self._state_db_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(self._state_db_path)) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_snapshots (
                    job_id TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    status_json TEXT NOT NULL,
                    request_kind TEXT,
                    request_json TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_item_updates (
                    job_id TEXT NOT NULL,
                    item_index INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    PRIMARY KEY (job_id, item_index)
                ) WITHOUT ROWID
                """
            )
            conn.commit()

    def _load_persisted_jobs(self) -> None:
        assert self._state_db_path is not None
        try:
            with contextlib.closing(sqlite3.connect(self._state_db_path)) as conn:
                # One read transaction keeps checkpoints and their deltas consistent.
                conn.execute("BEGIN")
                rows = conn.execute(
                    "SELECT job_id, status_json, request_kind, request_json FROM job_snapshots "
                    "ORDER BY updated_at DESC LIMIT 200"
                )
                for job_id, status_json, req_kind, req_json in rows:
                    try:
                        job = BatchJobStatus.model_validate_json(status_json)
                    except ValueError:
                        continue
                    if job.status not in TERMINAL_JOB_STATUSES:
                        self._restore_interrupted_job(conn, job)
                    self._jobs[job_id] = job
                    if req_kind and req_json:
                        self._requests[job_id] = (req_kind, req_json)
        except sqlite3.Error:
            logger.exception("Could not load saved jobs")

    @staticmethod
    def _restore_interrupted_job(conn: sqlite3.Connection, job: BatchJobStatus) -> None:
        for index, updated_at, result_json in conn.execute(
            "SELECT item_index, updated_at, result_json FROM job_item_updates WHERE job_id = ?",
            (job.job_id,),
        ):
            try:
                result = ImageTaskResult.model_validate_json(result_json)
                timestamp = datetime.fromisoformat(updated_at)
            except ValueError:
                continue
            if 0 <= index < len(job.results) and result.source_path == job.results[index].source_path:
                job.results[index] = result
                job.updated_at = max(job.updated_at, timestamp)
        for item in job.results:
            if item.status in {"pending", "running"}:
                item.status = "failed"
                item.error = item.error or "Interrupted before completion; retry available."
        job.failed_images = sum(item.status == "failed" for item in job.results)
        job.succeeded_images = sum(item.status == "succeeded" for item in job.results)
        job.completed_images = job.succeeded_images + job.failed_images
        job.status = "partial_failed" if job.succeeded_images else "failed"
        job.current_file = None
        job.error = job.error or "Interrupted before completion; retry available."

    def _persist_result(self, job_id: str, index: int, updated_at: str, result_json: str) -> None:
        assert self._state_db_path is not None
        with contextlib.closing(sqlite3.connect(self._state_db_path)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO job_item_updates "
                "(job_id, item_index, updated_at, result_json) VALUES (?, ?, ?, ?)",
                (job_id, index, updated_at, result_json),
            )
            conn.commit()

    async def _notify_result(self, job: BatchJobStatus, index: int) -> None:
        if self._state_db_path is not None:
            try:
                await asyncio.to_thread(
                    self._persist_result, job.job_id, index, job.updated_at.isoformat(),
                    job.results[index].model_dump_json(),
                )
            except sqlite3.Error:
                logger.exception("Could not save result %d for job %s", index, job.job_id)
        self._notify(job, persist=False)

    def _persist_job(self, job: BatchJobStatus) -> None:
        if self._state_db_path is None:
            return
        snapshot = (job.updated_at.isoformat(), job.model_dump_json(), job.job_id)
        try:
            with contextlib.closing(sqlite3.connect(self._state_db_path)) as conn:
                updated = conn.execute(
                    "UPDATE job_snapshots SET updated_at = ?, status_json = ? WHERE job_id = ?",
                    snapshot,
                )
                if not updated.rowcount:
                    conn.execute(
                        "INSERT INTO job_snapshots "
                        "(updated_at, status_json, job_id, request_kind, request_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (*snapshot, *self._requests.get(job.job_id, (None, None))),
                    )
                if job.status in TERMINAL_JOB_STATUSES:
                    conn.execute("DELETE FROM job_item_updates WHERE job_id = ?", (job.job_id,))
                conn.commit()
        except sqlite3.Error:
            logger.exception("Could not save job %s", job.job_id)

    def list_jobs(self) -> list[BatchJobStatus]:
        return [
            job.model_copy(deep=True)
            for job in sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        ]

    def get_job(self, job_id: str) -> BatchJobStatus:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"Unknown job_id: {job_id}")
        return job.model_copy(deep=True)

    async def _prepare_color_match(
        self,
        settings: ColorMatchSettings | None,
    ) -> PreparedColorMatch | None:
        if settings is None or not settings.reference_path.strip():
            return None
        return await self.pipeline.resolve_color_match(
            settings,
            include_write_roots=True,
            allow_zero_strength=True,
        )

    def _validate_explicit_image_paths(
        self,
        raw_paths: list[str],
        output_dir_raw: str,
        *,
        allow_duplicate_stems: bool = False,
        source_root: Path | None = None,
    ) -> tuple[list[Path], Path]:
        """Validate explicit input paths, formats, and colliding output stems."""
        sources: list[Path] = []
        destinations: set[str] = set()
        resolved_out: Path | None = None
        for raw_path in raw_paths:
            source, output_dir = self.path_guard.ensure_non_destructive_file(raw_path, output_dir_raw)
            if resolved_out is None:
                resolved_out = output_dir
            if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image format: {source.suffix}")
            if source_root is not None:
                if not source.is_relative_to(source_root):
                    raise ValueError(
                        f"Source file '{source}' is outside source_root_dir '{source_root}'."
                    )
                rel_dir = source.parent.relative_to(source_root).as_posix().casefold()
                dest_key = f"{rel_dir}/{source.stem.casefold()}"
            else:
                dest_key = source.stem.casefold()
            if not allow_duplicate_stems and dest_key in destinations:
                raise ValueError(
                    f"Duplicate output filename stem '{source.stem}'. "
                    "Choose files with unique names to prevent overwriting exports and proofs."
                )
            destinations.add(dest_key)
            sources.append(source)
        assert resolved_out is not None
        return sources, resolved_out

    def _validate_session_source_paths(self, raw_paths: list[str] | None) -> list[Path] | None:
        if raw_paths is None:
            return None
        seen_session: set[Path] = set()
        resolved_session: list[Path] = []
        for raw in raw_paths:
            validated = self.path_guard.validate_readable_path(
                raw, must_exist=True, expect_dir=False
            )
            if validated.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image format: {validated.suffix}")
            if validated not in seen_session:
                seen_session.add(validated)
                resolved_session.append(validated)
        return resolved_session if len(resolved_session) >= 2 else None

    async def submit_batch(
        self, request: BatchRequest, *, preferred_stems: list[str | None] | None = None,
    ) -> BatchJobStatus:
        preset = resolve_preset(
            request.preset,
            request.strength_overrides,
            adjustments=request.adjustments,
            face_edits=request.face_edits,
            export_format=request.export_format,
            export_bit_depth=request.export_bit_depth,
            export_color_space=request.export_color_space,
            preserve_exif=request.preserve_exif,
            tiff_compression=request.tiff_compression,
            export_quality=request.export_quality,
            webp_lossless=request.webp_lossless,
            export_max_edge=request.export_max_edge,
            create_psd=request.create_psd,
            create_proof=request.create_proof,
            watermark=request.watermark,
            filename_template=request.filename_template,
            art_frame=request.art_frame,
            export_before_after=request.export_before_after,
            before_after_layout=request.before_after_layout,
        )
        self.pipeline.validate_export_preset(preset)

        if request.input_paths is not None:
            src_dir: Path | None = None
            if request.source_root_dir and request.source_root_dir.strip():
                src_dir, _ = self.path_guard.ensure_non_destructive_batch(
                    request.source_root_dir,
                    request.output_dir,
                )
            image_paths, dst_dir = self._validate_explicit_image_paths(
                request.input_paths,
                request.output_dir,
                allow_duplicate_stems=preset.filename_template.enabled or preferred_stems is not None,
                source_root=src_dir,
            )
            input_target = f"{len(image_paths)} explicitly imported photos"
        else:
            src_dir, dst_dir = self.path_guard.ensure_non_destructive_batch(
                request.input_dir,
                request.output_dir,
            )
            inspection = inspect_directory(src_dir, recursive=request.recursive)
            image_paths = [Path(item.path) for item in inspection.images]
            input_target = str(src_dir)

        input_seq_offsets = request.input_seq_offsets
        if request.max_images is not None:
            image_paths = image_paths[: request.max_images]
            if input_seq_offsets is not None:
                input_seq_offsets = input_seq_offsets[: request.max_images]
            if preferred_stems is not None:
                preferred_stems = preferred_stems[: request.max_images]
        edits = preset.adjustments
        has_spatial_local_mask = any(
            layer.mask_type in {"brush", "linear_gradient", "radial_gradient", "interactive_ai"}
            or bool(layer.strokes)
            or layer.interactive_prompt is not None
            or any(
                mod.kind in {"linear_gradient", "radial_gradient", "interactive_ai"}
                or mod.interactive_prompt is not None
                for mod in layer.modifiers
            )
            for layer in edits.local_adjustments
        )
        if len(image_paths) > 1 and (
            edits.cleanup_id
            or edits.repairs
            or edits.mask_corrections.skin
            or edits.mask_corrections.hairline
            or edits.mask_corrections.protect
            or edits.dodge_burn_strokes
            or edits.frequency_separation.low_strokes
            or edits.frequency_separation.high_strokes
            or edits.liquify_strokes
            or edits.liquify_freeze_strokes
            or has_spatial_local_mask
        ):
            raise ValueError(
                "Individual repairs, cleanup, liquify, dodge/burn, frequency separation, "
                "mask corrections, and coordinate-bound local masks require a recipe for each photo."
            )
        color_match = await self._prepare_color_match(request.color_match)
        session_sources = self._validate_session_source_paths(request.session_source_paths)

        return self._enqueue(
            kind="batch",
            input_target=input_target,
            output_dir=dst_dir,
            image_paths=image_paths,
            preset=preset,
            request=request,
            color_match=color_match,
            source_root=src_dir,
            session_tone_consistency=request.session_tone_consistency,
            session_tone_strength=request.session_tone_strength,
            session_exposure_wb_sync=request.session_exposure_wb_sync,
            session_exposure_wb_strength=request.session_exposure_wb_strength,
            session_sources=session_sources,
            input_seq_offsets=input_seq_offsets,
            preferred_stems=preferred_stems,
        )

    async def submit_delivery(
        self, request: DeliveryRequest, *, preferred_stems: list[str | None] | None = None,
    ) -> BatchJobStatus:
        any_template_enabled = any(
            item.recipe.filename_template.enabled for item in request.items
        )
        sources, output_dir = self._validate_explicit_image_paths(
            [item.input_path for item in request.items],
            request.output_dir,
            allow_duplicate_stems=any_template_enabled or preferred_stems is not None,
        )
        prepared: list[PreparedDeliveryItem] = []
        for source, item in zip(sources, request.items, strict=True):
            recipe = item.recipe
            preset = resolve_preset(
                recipe.preset,
                recipe.strength_overrides,
                adjustments=recipe.adjustments,
                face_edits=recipe.face_edits,
                export_format=recipe.export_format,
                export_bit_depth=recipe.export_bit_depth,
                export_color_space=recipe.export_color_space,
                preserve_exif=recipe.preserve_exif,
                tiff_compression=recipe.tiff_compression,
                export_quality=recipe.export_quality,
                webp_lossless=recipe.webp_lossless,
                export_max_edge=recipe.export_max_edge,
                create_psd=recipe.create_psd,
                create_proof=recipe.create_proof,
                watermark=recipe.watermark,
                filename_template=recipe.filename_template,
                art_frame=recipe.art_frame,
                export_before_after=recipe.export_before_after,
                before_after_layout=recipe.before_after_layout,
            )
            # Resolve missing assets and incompatible depth settings before starting a job.
            self.pipeline.validate_export_preset(preset)
            await self._prepare_color_match(recipe.color_match)
            prepared.append(PreparedDeliveryItem(source, preset, item))

        session_sources = self._validate_session_source_paths(request.session_source_paths)

        return self._enqueue(
            kind="selection",
            input_target=f"{len(prepared)} explicitly selected photos",
            output_dir=output_dir,
            image_paths=[item.source_path for item in prepared],
            preset=resolve_preset("natural_family").model_copy(
                update={"name": "Per-image recipes"},
            ),
            request=request,
            color_match=None,
            source_root=None,
            delivery=prepared,
            session_tone_consistency=request.session_tone_consistency,
            session_tone_strength=request.session_tone_strength,
            session_exposure_wb_sync=request.session_exposure_wb_sync,
            session_exposure_wb_strength=request.session_exposure_wb_strength,
            session_sources=session_sources,
            session_whitening_override=request.session_whitening_strength,
            preferred_stems=preferred_stems,
        )

    async def verify_delivery(self, job_id: str) -> DeliveryVerification:
        job = self.get_job(job_id)
        if job.kind != "selection" or not job.delivery_manifest_path:
            raise ValueError("This job has no delivery manifest.")
        return await verify_manifest(Path(job.delivery_manifest_path), self.path_guard)

    async def submit_single(
        self, request: SingleRetouchRequest, *, preferred_stem: str | None = None,
    ) -> BatchJobStatus:
        src_file, dst_dir = self.path_guard.ensure_non_destructive_file(
            request.input_path,
            request.output_dir,
        )
        preset = resolve_preset(
            request.preset,
            request.strength_overrides,
            adjustments=request.adjustments,
            face_edits=request.face_edits,
            export_format=request.export_format,
            export_bit_depth=request.export_bit_depth,
            export_color_space=request.export_color_space,
            preserve_exif=request.preserve_exif,
            tiff_compression=request.tiff_compression,
            export_quality=request.export_quality,
            webp_lossless=request.webp_lossless,
            export_max_edge=request.export_max_edge,
            create_psd=request.create_psd,
            create_proof=request.create_proof,
            watermark=request.watermark,
            filename_template=request.filename_template,
            art_frame=request.art_frame,
            export_before_after=request.export_before_after,
            before_after_layout=request.before_after_layout,
        )
        self.pipeline.validate_export_preset(preset)
        color_match = await self._prepare_color_match(request.color_match)
        return self._enqueue(
            kind="single",
            input_target=str(src_file),
            output_dir=dst_dir,
            image_paths=[src_file],
            preset=preset,
            request=request,
            color_match=color_match,
            source_root=None,
            preferred_stems=[preferred_stem],
        )

    def _plan_outputs(
        self,
        entries: list[tuple[Path, PresetConfig, str]],
        source_keys: frozenset[str],
    ) -> tuple[list[tuple[Path, str]], set[str]]:
        """Choose free artifact names before the task can yield to another submission."""
        planned: list[tuple[Path, str]] = []
        reserved: set[str] = set()
        used_stems: dict[Path, set[str]] = {}
        next_suffixes: dict[Path, dict[str, int]] = {}
        for directory, preset, stem in entries:
            used = used_stems.setdefault(directory, set())
            suffixes = next_suffixes.setdefault(directory, {})
            while True:
                candidate = deduplicate_stem(stem, used, suffixes)
                ext = preset.export_format.lower()
                targets = [directory / "exports" / f"{candidate}.{ext}"]
                if preset.export_before_after:
                    targets.append(directory / "exports" / f"{candidate}_compare.{ext}")
                if preset.create_proof:
                    targets.extend((
                        directory / "proofs" / f"{candidate}_proof.jpg",
                        directory / "proofs" / f"{candidate}_face_100.jpg",
                    ))
                if preset.create_psd:
                    targets.append(directory / "psd" / f"{candidate}.psd")
                resolved = [
                    self.path_guard.assert_target_not_source(path, (), resolved_source_keys=source_keys)
                    for path in targets
                ]
                keys = {str(path).casefold() for path in resolved}
                if (
                    len(keys) == len(targets)
                    and keys.isdisjoint(reserved)
                    and keys.isdisjoint(self._active_outputs)
                    and not any(path.exists() for path in resolved)
                    and not any(path.is_symlink() for path in targets)
                ):
                    reserved.update(keys)
                    planned.append((directory, candidate))
                    break
        return planned, reserved

    def _enqueue(
        self,
        *,
        kind: str,
        input_target: str,
        output_dir: Path,
        image_paths: list[Path],
        preset: PresetConfig,
        request: BatchRequest | SingleRetouchRequest | DeliveryRequest,
        color_match: PreparedColorMatch | None = None,
        source_root: Path | None = None,
        delivery: list[PreparedDeliveryItem] | None = None,
        session_tone_consistency: bool = False,
        session_tone_strength: float = 0.65,
        session_exposure_wb_sync: bool = False,
        session_exposure_wb_strength: float = 0.65,
        session_sources: list[Path] | None = None,
        session_whitening_override: float | None = None,
        input_seq_offsets: list[int] | None = None,
        preferred_stems: list[str | None] | None = None,
    ) -> BatchJobStatus:
        entries: list[tuple[Path, PresetConfig, str]] = []
        for index, source in enumerate(image_paths):
            item = delivery[index] if delivery is not None else None
            item_preset = item.preset if item is not None else preset
            tpl = item_preset.filename_template
            offset = (
                input_seq_offsets[index]
                if input_seq_offsets is not None and index < len(input_seq_offsets)
                else index
            )
            if item is not None and item.request.seq_offset is not None:
                offset = item.request.seq_offset
            directory = output_dir
            if source_root is not None:
                directory /= source.parent.relative_to(source_root)
            stem = preferred_stems[index] if preferred_stems is not None else None
            if stem is None:
                stem = source.stem
                if tpl.enabled:
                    stem = render_export_stem(
                        tpl, orig_stem=stem, seq=tpl.seq_start + offset,
                        preset_name=item_preset.name, rating=item.request.rating if item else 0,
                    )
            entries.append((directory, item_preset, stem))
        source_keys = self.path_guard.resolve_source_keys(image_paths)
        planned, reserved = self._plan_outputs(entries, source_keys)

        job_id = uuid4().hex[:12]
        now = datetime.now(UTC)
        job = BatchJobStatus(
            job_id=job_id,
            kind=kind,
            status="queued",
            preset=preset.name,
            compute_mode=request.compute_mode,
            color_match=color_match.settings if color_match else None,
            input_target=input_target,
            output_dir=str(output_dir),
            total_images=len(image_paths),
            results=[
                ImageTaskResult(source_path=str(path), planned_output_stem=stem)
                for path, (_, stem) in zip(image_paths, planned, strict=True)
            ],
            created_at=now,
            updated_at=now,
        )
        self._jobs[job_id] = job
        self._requests[job_id] = (kind, request.model_dump_json())
        self._prune_inactive_jobs()
        self._persist_job(job)

        async def run() -> None:
            try:
                if delivery is not None:
                    await self._execute_delivery_job(
                        job_id, delivery, output_dir, request.compute_mode, planned, source_keys,
                        session_tone_consistency=session_tone_consistency,
                        session_tone_strength=session_tone_strength,
                        session_exposure_wb_sync=session_exposure_wb_sync,
                        session_exposure_wb_strength=session_exposure_wb_strength,
                        session_sources=session_sources,
                        session_whitening_override=session_whitening_override,
                    )
                else:
                    await self._execute_job(
                        job_id, image_paths, output_dir, preset, request.compute_mode,
                        color_match, planned, source_keys,
                        session_tone_consistency=session_tone_consistency,
                        session_tone_strength=session_tone_strength,
                        session_exposure_wb_sync=session_exposure_wb_sync,
                        session_exposure_wb_strength=session_exposure_wb_strength,
                        session_sources=session_sources,
                    )
            except Exception as exc:
                logger.exception("Job %s aborted", job_id)
                job.error = str(exc) or type(exc).__name__
                for result in job.results:
                    if result.status in {"pending", "running"}:
                        result.status = "failed"
                        result.error = job.error
                job.failed_images = sum(result.status == "failed" for result in job.results)
                job.completed_images = job.succeeded_images + job.failed_images
                job.status = "failed"
                job.current_file = None
                job.updated_at = datetime.now(UTC)
                self._notify(job)
            finally:
                self._active_outputs.difference_update(reserved)
                self._tasks.pop(job_id, None)
                self._cancelled.discard(job_id)
                self._prune_inactive_jobs()

        self._active_outputs.update(reserved)
        task = asyncio.create_task(run(), name=f"portrait-craft-job-{job_id}")
        self._tasks[job_id] = task
        return job.model_copy(deep=True)

    def _prune_inactive_jobs(self, *, max_inactive: int = 200) -> None:
        """Keep active/subscribed jobs and at most `max_inactive` most recent terminal jobs in memory."""
        inactive_ids = [
            jid
            for jid, j in self._jobs.items()
            if j.status in TERMINAL_JOB_STATUSES
            and jid not in self._tasks
            and jid not in self._subscribers
        ]
        if len(inactive_ids) <= max_inactive:
            return
        inactive_ids.sort(key=lambda jid: (self._jobs[jid].updated_at, self._jobs[jid].created_at))
        for stale_id in inactive_ids[: len(inactive_ids) - max_inactive]:
            self._jobs.pop(stale_id, None)
            self._requests.pop(stale_id, None)
            self._cancelled.discard(stale_id)

    async def _compute_session_tone_targets(
        self,
        image_paths: list[Path],
        *,
        whitening_strength: float,
        strength: float,
        job_id: str | None = None,
    ) -> dict[str, list[SessionToneTarget]]:
        if len(image_paths) < 2 or strength <= 0.0:
            return {}
        if job_id is not None and job_id in self._cancelled:
            return {}

        def _path_version(path: Path) -> tuple[str, int, int]:
            try:
                st = path.stat()
                return (str(path), st.st_mtime_ns, st.st_size)
            except OSError:
                return (str(path), -1, -1)

        cache_key = (
            tuple(sorted(_path_version(path) for path in image_paths)),
            round(float(whitening_strength), 4),
            round(float(strength), 4),
        )
        cached = self._session_tone_cache.get(cache_key)
        if cached is not None:
            return cached
        embedder = VisionSuiteFaceEmbedder(self.pipeline.local_compute.vision_suite)
        photo_faces = []
        for path in image_paths:
            if job_id is not None and job_id in self._cancelled:
                return {}
            try:
                entry = await self.pipeline._get_or_build_preview_entry(path)
                arr = np.asarray(entry.view, dtype=np.uint8)
                photo_faces.append(extract_photo_identities(str(path), arr, entry.analyzed_faces, embedder=embedder))
            except Exception:
                continue
        if job_id is not None and job_id in self._cancelled:
            return {}
        if len(photo_faces) < 2:
            return {}
        clustered = cluster_session_identities(photo_faces)
        computed = build_session_tone_targets(
            clustered,
            strength=strength,
            min_occurrences=2,
            whitening_strength=whitening_strength,
        )
        if len(self._session_tone_cache) >= 16:
            self._session_tone_cache.pop(next(iter(self._session_tone_cache)))
        self._session_tone_cache[cache_key] = computed
        return computed

    async def _compute_session_balance_deltas(
        self,
        image_paths: list[Path],
        *,
        strength: float,
        job_id: str | None = None,
    ) -> dict[str, FrameBalanceDelta]:
        if len(image_paths) < 2 or strength <= 0.0:
            return {}
        if job_id is not None and job_id in self._cancelled:
            return {}

        def _path_version(path: Path) -> tuple[str, int, int]:
            try:
                st = path.stat()
                return (str(path), st.st_mtime_ns, st.st_size)
            except OSError:
                return (str(path), -1, -1)

        cache_key = (
            tuple(sorted(_path_version(path) for path in image_paths)),
            round(float(strength), 4),
        )
        cached = self._session_balance_cache.get(cache_key)
        if cached is not None:
            return cached

        frame_stats = []
        for path in image_paths:
            if job_id is not None and job_id in self._cancelled:
                return {}
            try:
                entry = await self.pipeline._get_or_build_preview_entry(path)
                arr = np.asarray(entry.view, dtype=np.uint8)
                frame_stats.append(
                    analyze_frame_exposure_wb(str(path), arr, entry.analyzed_faces)
                )
            except Exception:
                continue
        if job_id is not None and job_id in self._cancelled:
            return {}
        if len(frame_stats) < 2:
            return {}
        computed = compute_session_exposure_wb_deltas(frame_stats, strength=strength)
        if len(self._session_balance_cache) >= 16:
            self._session_balance_cache.pop(next(iter(self._session_balance_cache)))
        self._session_balance_cache[cache_key] = computed
        return computed

    async def cancel_job(self, job_id: str) -> BatchJobStatus:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"Unknown job_id: {job_id}")
        if job.status not in TERMINAL_JOB_STATUSES:
            self._cancelled.add(job_id)
            if job.status == "queued":
                job.status = "cancelled"
                job.updated_at = datetime.now(UTC)
                task = self._tasks.get(job_id)
                if task is not None:
                    await asyncio.shield(task)
                self._notify(job)
        return job.model_copy(deep=True)

    async def retry_failed_job(self, job_id: str) -> BatchJobStatus:
        """Retry incomplete images in a new job, or finish a pending manifest in place."""
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"Unknown job_id: {job_id}")
        if job.status not in TERMINAL_JOB_STATUSES:
            raise ValueError("Cannot retry a job that is still running.")
        failed_entries = [
            (idx, item.source_path)
            for idx, item in enumerate(job.results)
            if item.status != "succeeded"
        ]
        req_entry = self._requests.get(job_id)
        if not failed_entries:
            if (
                job.kind == "selection" and job.status in {"failed", "partial_failed"}
                and job.delivery_manifest_path and req_entry
            ):
                await recover_delivery_manifest(
                    job, DeliveryRequest.model_validate_json(req_entry[1]), self.path_guard,
                )
                job.status = "completed"
                job.error = None
                job.updated_at = datetime.now(UTC)
                self._notify(job)
                return job.model_copy(deep=True)
            raise ValueError("This job has no failed or incomplete images to retry.")
        retry_stems = [job.results[idx].planned_output_stem for idx, _ in failed_entries]
        if req_entry is None:
            raise ValueError("Original request parameters are unavailable for retry.")
        req_kind, req_data = req_entry
        if req_kind == "selection":
            original = DeliveryRequest.model_validate_json(req_data)
            retry_items = []
            if len(job.results) == len(original.items):
                for idx, _ in failed_entries:
                    orig_item = original.items[idx]
                    eff_offset = orig_item.seq_offset if orig_item.seq_offset is not None else idx
                    retry_items.append(orig_item.model_copy(update={"seq_offset": eff_offset}))
            else:
                failed_set = {path for _, path in failed_entries}
                for orig_idx, orig_item in enumerate(original.items):
                    if orig_item.input_path in failed_set:
                        eff_offset = (
                            orig_item.seq_offset if orig_item.seq_offset is not None else orig_idx
                        )
                        retry_items.append(orig_item.model_copy(update={"seq_offset": eff_offset}))
            if not retry_items:
                raise ValueError("No matching failed delivery items found to retry.")
            delivery_updates: dict[str, object] = {"items": retry_items}
            if (
                (original.session_tone_consistency or original.session_exposure_wb_sync)
                and not original.session_source_paths
                and len(original.items) >= 2
            ):
                delivery_updates["session_source_paths"] = [
                    orig_item.input_path for orig_item in original.items
                ]
                if (
                    original.session_tone_consistency
                    and original.session_whitening_strength is None
                ):
                    whitening_values: list[float] = []
                    for orig_item in original.items:
                        resolved_item_preset = resolve_preset(
                            orig_item.recipe.preset,
                            orig_item.recipe.strength_overrides,
                        )
                        raw_w = resolved_item_preset.strengths.skin_whitening
                        whitening_values.append(
                            min(0.25, raw_w) if resolved_item_preset.child_safe else raw_w
                        )
                    delivery_updates["session_whitening_strength"] = round(
                        sum(whitening_values) / max(1, len(whitening_values)), 4
                    )
            return await self.submit_delivery(
                original.model_copy(update=delivery_updates),
                preferred_stems=retry_stems if len(job.results) == len(original.items) else None,
            )
        if req_kind == "single":
            original_single = SingleRetouchRequest.model_validate_json(req_data)
            return await self.submit_single(original_single, preferred_stem=retry_stems[0])
        original_batch = BatchRequest.model_validate_json(req_data)
        retry_paths = [path for _, path in failed_entries]
        retry_offsets = [
            (
                original_batch.input_seq_offsets[idx]
                if original_batch.input_seq_offsets is not None
                and idx < len(original_batch.input_seq_offsets)
                else idx
            )
            for idx, _ in failed_entries
        ]
        orig_root = original_batch.source_root_dir or (
            original_batch.input_dir
            if original_batch.input_paths is None and original_batch.input_dir.strip()
            else None
        )
        batch_session_sources = original_batch.session_source_paths
        if (
            (original_batch.session_tone_consistency or original_batch.session_exposure_wb_sync)
            and not batch_session_sources
            and len(job.results) >= 2
        ):
            batch_session_sources = [item.source_path for item in job.results]
        return await self.submit_batch(
            original_batch.model_copy(
                update={
                    "input_dir": "",
                    "input_paths": retry_paths,
                    "source_root_dir": orig_root,
                    "input_seq_offsets": retry_offsets,
                    "session_source_paths": batch_session_sources,
                }
            ),
            preferred_stems=retry_stems,
        )

    async def wait_for_job(self, job_id: str, *, timeout: float = 30.0) -> BatchJobStatus:
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        return self.get_job(job_id)

    async def subscribe(self, job_id: str) -> AsyncIterator[BatchJobStatus]:
        """Yield current snapshot and live updates until the job reaches a terminal state."""
        current = self.get_job(job_id)
        queue: asyncio.Queue[None] = asyncio.Queue(maxsize=1)
        self._subscribers.setdefault(job_id, set()).add(queue)
        try:
            yield current
            if current.status in TERMINAL_JOB_STATUSES:
                return
            last_emitted = time.monotonic()
            while True:
                await queue.get()
                if self._jobs[job_id].status not in TERMINAL_JOB_STATUSES:
                    remaining = PROGRESS_INTERVAL_SECONDS - (time.monotonic() - last_emitted)
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                    if not queue.empty():
                        queue.get_nowait()
                update = self.get_job(job_id)
                last_emitted = time.monotonic()
                yield update
                if update.status in TERMINAL_JOB_STATUSES:
                    return
        finally:
            subs = self._subscribers.get(job_id)
            if subs is not None:
                subs.discard(queue)
                if not subs:
                    self._subscribers.pop(job_id, None)

    def _notify(self, job: BatchJobStatus, *, persist: bool = True) -> None:
        if persist:
            self._persist_job(job)
        for queue in list(self._subscribers.get(job.job_id, ())):
            if not queue.full():
                queue.put_nowait(None)

    async def _execute_delivery_job(
        self,
        job_id: str,
        items: list[PreparedDeliveryItem],
        output_dir: Path,
        compute_mode,
        planned: list[tuple[Path, str]],
        source_keys: frozenset[str],
        *,
        session_tone_consistency: bool = False,
        session_tone_strength: float = 0.65,
        session_exposure_wb_sync: bool = False,
        session_exposure_wb_strength: float = 0.65,
        session_sources: list[Path] | None = None,
        session_whitening_override: float | None = None,
    ) -> None:
        job = self._jobs[job_id]
        if job_id in self._cancelled:
            return
        sources = [item.source_path for item in items]
        manifest_path = output_dir / f"delivery-{job_id}.manifest.json"
        job.delivery_manifest_path = str(manifest_path)
        job.status = "running"
        job.updated_at = datetime.now(UTC)
        manifest = DeliveryManifest(
            job_id=job_id,
            status=job.status,
            created_at=job.created_at,
            updated_at=job.updated_at,
            items=[
                DeliveryManifestItem(
                    source_path=str(item.source_path),
                    rating=item.request.rating,
                    flag=item.request.flag,
                    recipe=item.request.recipe,
                )
                for item in items
            ],
        )

        await write_manifest(manifest_path, manifest, sources, self.path_guard)
        self._notify(job)
        save_lock = asyncio.Lock()
        session_targets: dict[str, list[SessionToneTarget]] = {}
        target_sources = session_sources if session_sources and len(session_sources) >= 2 else sources
        if session_tone_consistency and len(target_sources) >= 2:
            avg_whiten = (
                session_whitening_override
                if session_whitening_override is not None
                else sum(
                    min(0.25, item.preset.strengths.skin_whitening)
                    if item.preset.child_safe
                    else item.preset.strengths.skin_whitening
                    for item in items
                )
                / max(1, len(items))
            )
            session_targets = await self._compute_session_tone_targets(
                target_sources,
                whitening_strength=avg_whiten,
                strength=session_tone_strength,
                job_id=job_id,
            )
        session_balance_deltas: dict[str, FrameBalanceDelta] = {}
        if session_exposure_wb_sync and len(target_sources) >= 2 and job_id not in self._cancelled:
            session_balance_deltas = await self._compute_session_balance_deltas(
                target_sources,
                strength=session_exposure_wb_strength,
                job_id=job_id,
            )

        if len(items) >= 2:
            union_slots = sorted(
                {
                    slot
                    for item in items
                    for slot in determine_batch_perception_slots(
                        item.preset,
                        color_match=item.request.recipe.color_match,
                    )
                }
            )
            if union_slots:
                await self._maybe_prewarm_serial_batch(
                    job_id,
                    sources,
                    items[0].preset,
                    compute_mode,
                    slots_override=union_slots,
                )

        async def _process_delivery_item(index: int, item: PreparedDeliveryItem, resolved_stem: str) -> None:
            async with self._workers:
                if job_id in self._cancelled:
                    return
                job.current_file = str(item.source_path)
                job.results[index].status = "running"
                manifest.items[index].status = "running"
                job.updated_at = datetime.now(UTC)
                self._notify(job, persist=False)
                try:
                    size, original_digest = await file_fingerprint(item.source_path)
                    manifest.items[index].source_size_bytes = size
                    manifest.items[index].source_sha256 = original_digest
                    color_match = await self._prepare_color_match(item.request.recipe.color_match)
                    effective_preset = apply_balance_delta_to_preset(
                        item.preset,
                        session_balance_deltas.get(str(item.source_path)),
                    )
                    is_heavy_frame = size >= 28 * 1024 * 1024 or effective_preset.export_bit_depth == 16
                    if is_heavy_frame:
                        async with self._heavy_frame_workers:
                            result = await self.pipeline.process_image(
                                source_path=item.source_path,
                                output_dir=output_dir,
                                preset=effective_preset,
                                compute_mode=compute_mode,
                                color_match=color_match,
                                session_tone_targets=session_targets.get(str(item.source_path)),
                                output_stem_override=resolved_stem,
                                protected_source_keys=source_keys,
                            )
                        import gc

                        gc.collect()
                    else:
                        result = await self.pipeline.process_image(
                            source_path=item.source_path,
                            output_dir=output_dir,
                            preset=effective_preset,
                            compute_mode=compute_mode,
                            color_match=color_match,
                            session_tone_targets=session_targets.get(str(item.source_path)),
                            output_stem_override=resolved_stem,
                            protected_source_keys=source_keys,
                        )
                    if await file_fingerprint(item.source_path) != (size, original_digest):
                        raise ValueError("Source changed during delivery; its outputs are not certified.")
                    if not result.output_export_path:
                        raise ValueError("The export pipeline returned no deliverable image.")
                    manifest.items[index].outputs = await result_files(
                        result, output_dir, sources, self.path_guard, source_keys=source_keys,
                    )
                    manifest.items[index].status = "succeeded"
                    result.planned_output_stem = resolved_stem
                    job.results[index] = result
                    job.succeeded_images += 1
                    self._schedule_telemetry_capture(item.source_path, result, effective_preset)
                except Exception as exc:
                    message = str(exc)
                    job.results[index] = ImageTaskResult(
                        source_path=str(item.source_path), status="failed", error=message,
                        planned_output_stem=resolved_stem,
                    )
                    manifest.items[index].status = "failed"
                    manifest.items[index].error = message
                    manifest.items[index].outputs = []
                    job.failed_images += 1
                finally:
                    job.completed_images += 1
                    job.updated_at = datetime.now(UTC)
                    async with save_lock:
                        await asyncio.to_thread(
                            record_manifest_item, progress, index, manifest.items[index],
                        )
                    await self._notify_result(job, index)

        with manifest_progress(manifest_path, sources, self.path_guard, source_keys) as progress:
            outcomes = await asyncio.gather(
                *(
                    _process_delivery_item(index, item, planned[index][1])
                    for index, item in enumerate(items)
                ),
                return_exceptions=True,
            )
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome

            job.current_file = None
            if job_id in self._cancelled:
                manifest.status = "cancelled"
            elif job.failed_images == 0:
                manifest.status = "completed"
            elif job.succeeded_images > 0:
                manifest.status = "partial_failed"
            else:
                manifest.status = "failed"
                job.error = "All images in the delivery failed."
            job.updated_at = datetime.now(UTC)
            manifest.updated_at = job.updated_at
            await write_manifest(manifest_path, manifest, sources, self.path_guard)
        job.status = manifest.status
        self._notify(job)

    async def _maybe_prewarm_serial_batch(
        self,
        job_id: str,
        image_paths: list[Path],
        preset: PresetConfig,
        compute_mode,
        *,
        color_match: PreparedColorMatch | None = None,
        slots_override: list | None = None,
    ) -> None:
        """Run stage-first serial perception pre-warming on local 8 GB+ GPUs before per-image export."""
        if len(image_paths) < 2 or compute_mode == ComputeMode.CLOUD or job_id in self._cancelled:
            return
        local_compute = getattr(self.pipeline, "local_compute", None)
        if local_compute is None:
            return
        model_manager = getattr(local_compute, "model_manager", None)
        vision_suite = getattr(local_compute, "vision_suite", None)
        if model_manager is None or vision_suite is None:
            return
        if model_manager.config.execution_mode != "serial":
            return

        can_in_memory = getattr(self.pipeline, "_can_decode_raw_in_memory", None)
        prewarm_paths = [
            path
            for path in image_paths
            if path.suffix.lower() not in SUPPORTED_RAW_EXTENSIONS
            or (callable(can_in_memory) and can_in_memory(path))
        ]
        if len(prewarm_paths) < 2:
            return

        def _load_rgb(path: Path) -> np.ndarray:
            if path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
                working = self.pipeline.raw_decoder.decode_to_working_srgb(path, half_size=False)
            else:
                working = read_working_srgb(path)
            return np.asarray(working.to_image(), dtype=np.uint8)

        try:
            report = await asyncio.to_thread(
                prewarm_batch_stage_first,
                prewarm_paths,
                preset,
                vision_suite,
                _load_rgb,
                color_match=color_match.settings if color_match is not None else None,
                slots_override=slots_override,
                cancel_check=lambda: job_id in self._cancelled,
            )
            if report.stages:
                summary = ", ".join(
                    f"{stage.slot}:{stage.model_id}({stage.processed}/{report.images_total})"
                    for stage in report.stages
                )
                logger.info("Serial stage-first batch prewarm completed for job %s: %s", job_id, summary)
        except Exception as exc:
            logger.warning("Serial stage-first batch prewarm skipped for job %s: %s", job_id, exc)

    def _schedule_telemetry_capture(
        self,
        source_path: Path,
        result: ImageTaskResult,
        preset: PresetConfig,
    ) -> None:
        """Asynchronously record opt-in sanitized telemetry/flywheel sample without slowing exports."""
        tel = self.telemetry
        if tel is None:
            return
        cfg = getattr(tel, "config", None)
        if cfg is None or getattr(cfg, "mode", "off") == "off":
            return

        async def _capture() -> None:
            with contextlib.suppress(Exception):
                out_p = Path(result.output_export_path) if result.output_export_path else None
                face_regs = (
                    list(result.face_summary.subject_regions)
                    if result.face_summary is not None
                    else None
                )
                await asyncio.to_thread(
                    tel.enqueue_export_sample,  # type: ignore[attr-defined]
                    source_path=source_path,
                    output_export_path=out_p,
                    preset=preset,
                    face_regions=face_regs,
                    duration_ms=result.duration_ms,
                )
                live_cfg = getattr(tel, "config", cfg)
                if getattr(live_cfg, "auto_upload", False) and getattr(live_cfg, "endpoint_url", ""):
                    drain = getattr(tel, "trigger_background_drain", None)
                    if callable(drain):
                        drain()
                    else:
                        await tel.flush_queue(max_bundles=3)  # type: ignore[attr-defined]

        task = asyncio.create_task(_capture())
        self._bg_telemetry_tasks = getattr(self, "_bg_telemetry_tasks", set())
        self._bg_telemetry_tasks.add(task)
        task.add_done_callback(self._bg_telemetry_tasks.discard)

    async def _execute_job(
        self,
        job_id: str,
        image_paths: list[Path],
        output_dir: Path,
        preset: PresetConfig,
        compute_mode,
        color_match: PreparedColorMatch | None,
        planned: list[tuple[Path, str]],
        source_keys: frozenset[str],
        *,
        session_tone_consistency: bool = False,
        session_tone_strength: float = 0.65,
        session_exposure_wb_sync: bool = False,
        session_exposure_wb_strength: float = 0.65,
        session_sources: list[Path] | None = None,
    ) -> None:
        job = self._jobs[job_id]
        if job_id in self._cancelled:
            return
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            job.status = "failed"
            job.error = f"Unable to initialize output directory: {exc}"
            job.current_file = None
            job.updated_at = datetime.now(UTC)
            self._notify(job)
            return
        job.status = "running"
        job.updated_at = datetime.now(UTC)
        self._notify(job)

        target_sources = (
            session_sources if session_sources and len(session_sources) >= 2 else image_paths
        )
        session_targets: dict[str, list[SessionToneTarget]] = {}
        if session_tone_consistency and len(target_sources) >= 2:
            eff_whiten = (
                min(0.25, preset.strengths.skin_whitening)
                if preset.child_safe
                else preset.strengths.skin_whitening
            )
            session_targets = await self._compute_session_tone_targets(
                target_sources,
                whitening_strength=eff_whiten,
                strength=session_tone_strength,
                job_id=job_id,
            )
        session_balance_deltas: dict[str, FrameBalanceDelta] = {}
        if session_exposure_wb_sync and len(target_sources) >= 2 and job_id not in self._cancelled:
            session_balance_deltas = await self._compute_session_balance_deltas(
                target_sources,
                strength=session_exposure_wb_strength,
                job_id=job_id,
            )

        await self._maybe_prewarm_serial_batch(
            job_id,
            image_paths,
            preset,
            compute_mode,
            color_match=color_match,
        )

        async def _process_batch_item(
            idx: int,
            img_path: Path,
            item_output_dir: Path,
            resolved_stem: str,
        ) -> None:
            async with self._workers:
                if job_id in self._cancelled:
                    return
                job.current_file = str(img_path)
                job.results[idx].status = "running"
                job.updated_at = datetime.now(UTC)
                self._notify(job, persist=False)
                try:
                    effective_preset = apply_balance_delta_to_preset(
                        preset,
                        session_balance_deltas.get(str(img_path)),
                    )
                    try:
                        src_bytes = img_path.stat().st_size
                    except OSError:
                        src_bytes = 0
                    is_heavy_batch_frame = src_bytes >= 28 * 1024 * 1024 or effective_preset.export_bit_depth == 16
                    if is_heavy_batch_frame:
                        async with self._heavy_frame_workers:
                            result = await self.pipeline.process_image(
                                source_path=img_path,
                                output_dir=item_output_dir,
                                preset=effective_preset,
                                compute_mode=compute_mode,
                                color_match=color_match,
                                session_tone_targets=session_targets.get(str(img_path)),
                                output_stem_override=resolved_stem,
                                protected_source_keys=source_keys,
                            )
                        import gc

                        gc.collect()
                    else:
                        result = await self.pipeline.process_image(
                            source_path=img_path,
                            output_dir=item_output_dir,
                            preset=effective_preset,
                            compute_mode=compute_mode,
                            color_match=color_match,
                            session_tone_targets=session_targets.get(str(img_path)),
                            output_stem_override=resolved_stem,
                            protected_source_keys=source_keys,
                        )
                    result.planned_output_stem = resolved_stem
                    job.results[idx] = result
                    job.succeeded_images += 1
                    self._schedule_telemetry_capture(img_path, result, effective_preset)
                except Exception as exc:
                    # Per-image fault isolation: keep processing remaining images.
                    job.results[idx] = ImageTaskResult(
                        source_path=str(img_path),
                        status="failed",
                        error=str(exc),
                        planned_output_stem=resolved_stem,
                    )
                    job.failed_images += 1
                finally:
                    job.completed_images += 1
                    job.updated_at = datetime.now(UTC)
                    await self._notify_result(job, idx)

        outcomes = await asyncio.gather(
            *(
                _process_batch_item(idx, img_path, *planned[idx])
                for idx, img_path in enumerate(image_paths)
            ),
            return_exceptions=True,
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome

        job.current_file = None
        if job_id in self._cancelled:
            job.status = "cancelled"
        elif job.total_images == 0 or job.failed_images == 0:
            job.status = "completed"
        elif job.succeeded_images > 0:
            job.status = "partial_failed"
        else:
            job.status = "failed"
            job.error = "All images in the job failed."

        job.updated_at = datetime.now(UTC)
        self._notify(job)
