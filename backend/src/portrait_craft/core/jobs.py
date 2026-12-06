"""Asynchronous batch job manager with per-image fault isolation and WS broadcasts."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from portrait_craft.core.models import (
    BatchJobStatus,
    BatchRequest,
    ImageTaskResult,
    PresetConfig,
    SingleRetouchRequest,
)
from portrait_craft.core.pipeline import RetouchPipeline, inspect_directory
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.security import PathGuard

TERMINAL_JOB_STATUSES = frozenset({"completed", "partial_failed", "failed", "cancelled"})


class JobNotFoundError(KeyError):
    """Raised when querying an unknown job ID."""


class JobManager:
    """Manages queued/running retouching jobs and live status subscribers."""

    def __init__(self, pipeline: RetouchPipeline, path_guard: PathGuard) -> None:
        self.pipeline = pipeline
        self.path_guard = path_guard
        self._jobs: dict[str, BatchJobStatus] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancelled: set[str] = set()
        self._subscribers: dict[str, set[asyncio.Queue[BatchJobStatus]]] = {}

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

    async def submit_batch(self, request: BatchRequest) -> BatchJobStatus:
        src_dir, dst_dir = self.path_guard.ensure_non_destructive_batch(
            request.input_dir,
            request.output_dir,
        )
        preset = resolve_preset(
            request.preset,
            request.strength_overrides,
            adjustments=request.adjustments,
            export_format=request.export_format,
            export_quality=request.export_quality,
            export_max_edge=request.export_max_edge,
            create_psd=request.create_psd,
            create_proof=request.create_proof,
        )

        inspection = inspect_directory(src_dir, recursive=request.recursive)
        image_paths = [Path(item.path) for item in inspection.images]
        if request.max_images is not None:
            image_paths = image_paths[: request.max_images]

        return self._enqueue(
            kind="batch",
            input_target=str(src_dir),
            output_dir=dst_dir,
            image_paths=image_paths,
            preset=preset,
            request=request,
        )

    async def submit_single(self, request: SingleRetouchRequest) -> BatchJobStatus:
        src_file, dst_dir = self.path_guard.ensure_non_destructive_file(
            request.input_path,
            request.output_dir,
        )
        preset = resolve_preset(
            request.preset,
            request.strength_overrides,
            adjustments=request.adjustments,
            export_format=request.export_format,
            export_quality=request.export_quality,
            export_max_edge=request.export_max_edge,
            create_psd=request.create_psd,
            create_proof=request.create_proof,
        )
        return self._enqueue(
            kind="single",
            input_target=str(src_file),
            output_dir=dst_dir,
            image_paths=[src_file],
            preset=preset,
            request=request,
        )

    def _enqueue(
        self,
        *,
        kind: str,
        input_target: str,
        output_dir: Path,
        image_paths: list[Path],
        preset: PresetConfig,
        request: BatchRequest | SingleRetouchRequest,
    ) -> BatchJobStatus:
        job_id = uuid4().hex[:12]
        now = datetime.now(UTC)
        job = BatchJobStatus(
            job_id=job_id,
            kind="single" if kind == "single" else "batch",
            status="queued",
            preset=preset.name,
            compute_mode=request.compute_mode,
            input_target=input_target,
            output_dir=str(output_dir),
            total_images=len(image_paths),
            results=[ImageTaskResult(source_path=str(path)) for path in image_paths],
            created_at=now,
            updated_at=now,
        )
        self._jobs[job_id] = job
        task = asyncio.create_task(
            self._execute_job(job_id, image_paths, output_dir, preset, request.compute_mode),
            name=f"portrait-craft-job-{job_id}",
        )
        self._tasks[job_id] = task
        return job.model_copy(deep=True)

    async def cancel_job(self, job_id: str) -> BatchJobStatus:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"Unknown job_id: {job_id}")
        if job.status not in TERMINAL_JOB_STATUSES:
            self._cancelled.add(job_id)
            if job.status == "queued":
                job.status = "cancelled"
                job.updated_at = datetime.now(UTC)
                self._notify(job)
        return job.model_copy(deep=True)

    async def wait_for_job(self, job_id: str, *, timeout: float = 30.0) -> BatchJobStatus:
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        return self.get_job(job_id)

    async def subscribe(self, job_id: str) -> AsyncIterator[BatchJobStatus]:
        """Yield current snapshot and live updates until the job reaches a terminal state."""
        current = self.get_job(job_id)
        queue: asyncio.Queue[BatchJobStatus] = asyncio.Queue()
        self._subscribers.setdefault(job_id, set()).add(queue)
        try:
            yield current
            if current.status in TERMINAL_JOB_STATUSES:
                return
            while True:
                update = await queue.get()
                yield update
                if update.status in TERMINAL_JOB_STATUSES:
                    return
        finally:
            subs = self._subscribers.get(job_id)
            if subs is not None:
                subs.discard(queue)

    def _notify(self, job: BatchJobStatus) -> None:
        snapshot = job.model_copy(deep=True)
        for queue in list(self._subscribers.get(job.job_id, ())):
            queue.put_nowait(snapshot)

    async def _execute_job(
        self,
        job_id: str,
        image_paths: list[Path],
        output_dir: Path,
        preset: PresetConfig,
        compute_mode,
    ) -> None:
        job = self._jobs[job_id]
        output_dir.mkdir(parents=True, exist_ok=True)
        job.status = "running"
        job.updated_at = datetime.now(UTC)
        self._notify(job)

        for idx, img_path in enumerate(image_paths):
            if job_id in self._cancelled:
                job.status = "cancelled"
                job.current_file = None
                job.updated_at = datetime.now(UTC)
                self._notify(job)
                return

            job.current_file = str(img_path)
            job.results[idx].status = "running"
            job.updated_at = datetime.now(UTC)
            self._notify(job)

            try:
                result = await self.pipeline.process_image(
                    source_path=img_path,
                    output_dir=output_dir,
                    preset=preset,
                    compute_mode=compute_mode,
                )
                job.results[idx] = result
                job.succeeded_images += 1
            except Exception as exc:
                # Per-image fault isolation: keep processing remaining images.
                job.results[idx] = ImageTaskResult(
                    source_path=str(img_path),
                    status="failed",
                    error=str(exc),
                )
                job.failed_images += 1
            finally:
                job.completed_images += 1
                job.updated_at = datetime.now(UTC)
                self._notify(job)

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
