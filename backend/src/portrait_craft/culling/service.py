"""Thread-safe SmartCullService with file-stat caching, eye loupe streaming, and async jobs."""

from __future__ import annotations

import asyncio
import contextlib
import os
import queue
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.core.color import ensure_heif_registered
from portrait_craft.core.security import PathGuard
from portrait_craft.culling.grouping import (
    compute_apply_decisions,
    group_and_rank_photos,
)
from portrait_craft.culling.models import (
    _MAX_CROP_SOURCE_CACHE_BYTES,
    _MAX_CROP_SOURCE_CACHE_ITEMS,
    _MAX_CROP_SOURCE_CACHE_PIXELS,
    _SUPPORTED_IMAGE,
    _SUPPORTED_RAW,
    CullAnalyzeJobStatus,
    CullAnalyzeReport,
    CullApplyResponse,
    CullingDecisionSnapshot,
    CullReportSummary,
    CullStrategy,
    PhotoCullAnalysis,
    _cull_attr,
    _natural_sort_key,
    _VisualSignature,
)
from portrait_craft.culling.raw_reader import (
    _crop_native_raster_region,
    _decode_native_source_for_crop,
    _decode_source_for_culling,
    _enforce_raster_pixel_budget,
    _finalize_crop_bytes,
    _map_display_norm_box_to_raw_pixels,
)
from portrait_craft.culling.scoring import analyze_photo_array
from portrait_craft.retouch.face import FaceAnalyzer


class SmartCullService:
    """Thread-safe smart culling engine with file-stat caching, eye loupe cropper, and async jobs."""

    def __init__(
        self,
        *,
        path_guard: PathGuard,
        darktable: DarktableAdapter | None = None,
        face_analyzer: FaceAnalyzer | None = None,
        vision_suite: Any = None,
    ) -> None:
        self.path_guard = path_guard
        self.darktable = darktable
        self._injected_analyzer = face_analyzer
        self.vision_suite = vision_suite
        cpu_cores = os.cpu_count() or 4
        self._cull_workers = 1 if face_analyzer is not None else max(2, min(4, cpu_cores // 2))
        self._analyzer_lock = threading.Lock()
        self._analyzer_pool: queue.LifoQueue[FaceAnalyzer] = queue.LifoQueue()
        self._created_analyzers: list[FaceAnalyzer] = []
        self._cache_lock = threading.Lock()
        self._crop_decode_locks: dict[int, asyncio.Lock] = {}
        self._jobs_lock = threading.Lock()
        self._analysis_cache: OrderedDict[tuple[str, int, int], tuple[PhotoCullAnalysis, _VisualSignature]] = (
            OrderedDict()
        )
        self._crop_source_cache: OrderedDict[tuple[str, int, int], Image.Image] = OrderedDict()
        self._crop_source_cache_bytes = 0
        self._eye_crop_cache: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._jobs: dict[str, CullAnalyzeJobStatus] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()

    def _get_crop_decode_lock(self) -> asyncio.Lock:
        loop_id = id(asyncio.get_running_loop())
        with self._cache_lock:
            lock = self._crop_decode_locks.get(loop_id)
            if lock is None:
                lock = asyncio.Lock()
                self._crop_decode_locks[loop_id] = lock
                if len(self._crop_decode_locks) > 16:
                    oldest_key = next(iter(self._crop_decode_locks))
                    if oldest_key != loop_id:
                        self._crop_decode_locks.pop(oldest_key, None)
            return lock

    @contextlib.contextmanager
    def _lease_face_analyzer(self):
        """Lease a thread- dedicated FaceAnalyzer from the bounded multi-core pool."""
        if self._injected_analyzer is not None:
            with self._analyzer_lock:
                yield self._injected_analyzer
            return

        analyzer: FaceAnalyzer | None = None
        with contextlib.suppress(queue.Empty):
            analyzer = self._analyzer_pool.get_nowait()
        if analyzer is None:
            from portrait_craft.retouch.face import MediaPipeFaceAnalyzer

            analyzer = MediaPipeFaceAnalyzer(
                max_faces=8,
                detection_max_side=1600,
                min_detection_confidence=0.45,
                refine_landmarks=True,
                vision_suite=self.vision_suite,
            )
            with self._analyzer_lock:
                self._created_analyzers.append(analyzer)
        try:
            yield analyzer
        finally:
            self._analyzer_pool.put(analyzer)

    def _collect_targets(
        self,
        *,
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        max_images: int | None = None,
    ) -> tuple[str, list[tuple[str, Path]]]:
        collected: list[tuple[str, Path]] = []
        seen: set[str] = set()
        target_label = ""

        def _add_file(display_path: Path) -> None:
            if display_path.suffix.lower() not in _SUPPORTED_IMAGE:
                return
            validated = self.path_guard.validate_readable_path(
                display_path, must_exist=True, expect_dir=False
            )
            if validated.suffix.lower() not in _SUPPORTED_IMAGE:
                raise ValueError(f"Unsupported image format: {validated.suffix}")
            display_str = str(display_path)
            key = os.path.normcase(display_str)
            if key not in seen:
                seen.add(key)
                collected.append((display_str, validated))

        def _scan_dir(display_root: Path, validated_root: Path) -> None:
            stack = [display_root]
            visited_dirs: set[Path] = {validated_root}
            discovered: list[Path] = []
            while stack:
                current = stack.pop()
                for entry in current.iterdir():
                    if entry.is_dir():
                        if recursive:
                            safe_sub = self.path_guard.validate_readable_path(
                                entry, must_exist=True, expect_dir=True
                            )
                            if safe_sub not in visited_dirs:
                                visited_dirs.add(safe_sub)
                                stack.append(entry)
                    elif entry.is_file():
                        discovered.append(entry)
            for item in sorted(discovered, key=lambda p: _natural_sort_key(p.name)):
                _add_file(item)

        if folder:
            resolved_dir = self.path_guard.validate_readable_path(
                folder, must_exist=True, expect_dir=True
            )
            display_dir = Path(folder)
            target_label = str(display_dir)
            _scan_dir(display_dir, resolved_dir)

        if paths:
            for raw in paths:
                resolved = self.path_guard.validate_readable_path(raw, must_exist=True)
                display_raw = Path(raw)
                if not target_label:
                    target_label = str(display_raw if resolved.is_dir() else display_raw.parent)
                if resolved.is_dir():
                    _scan_dir(display_raw, resolved)
                else:
                    if resolved.suffix.lower() not in _SUPPORTED_IMAGE:
                        raise ValueError(f"Unsupported image format: {resolved.suffix}")
                    _add_file(display_raw)

        if not collected:
            raise ValueError("No supported portrait image files found for smart culling.")
        if max_images is not None and max_images > 0:
            collected = collected[:max_images]
        return target_label, collected

    async def _analyze_single_path(
        self,
        display_path: str,
        resolved: Path,
    ) -> tuple[PhotoCullAnalysis, _VisualSignature]:
        stat = resolved.stat()
        cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
        with self._cache_lock:
            cached = self._analysis_cache.get(cache_key)
            if cached is not None:
                self._analysis_cache.move_to_end(cache_key)
                analysis, sig = cached
                return analysis.model_copy(
                    update={
                        "path": display_path,
                        "filename": Path(display_path).name,
                        "cached": True,
                    }
                ), sig

        rgb, captured_at = await _decode_source_for_culling(resolved, darktable=self.darktable)

        def _run_analysis() -> tuple[PhotoCullAnalysis, _VisualSignature]:
            with self._lease_face_analyzer() as analyzer:
                return analyze_photo_array(
                    display_path,
                    rgb,
                    analyzer,
                    captured_at=captured_at,
                    is_raw=resolved.suffix.lower() in _SUPPORTED_RAW,
                    cached=False,
                    vision_suite=self.vision_suite,
                )

        analysis, sig = await asyncio.to_thread(_run_analysis)
        with self._cache_lock:
            self._analysis_cache[cache_key] = (analysis, sig)
            self._analysis_cache.move_to_end(cache_key)
            while len(self._analysis_cache) > 512:
                self._analysis_cache.popitem(last=False)
        return analysis, sig

    async def analyze(
        self,
        *,
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        max_images: int | None = None,
        progress_cb: Any = None,
    ) -> CullAnalyzeReport:
        t0 = time.perf_counter()
        target_label, files = await asyncio.to_thread(
            self._collect_targets,
            folder=folder,
            paths=paths,
            recursive=recursive,
            max_images=max_images,
        )

        total = len(files)
        sem = asyncio.Semaphore(self._cull_workers)
        ordered_results: list[tuple[PhotoCullAnalysis, _VisualSignature] | None] = [None] * total
        completed_count = 0
        progress_lock = threading.Lock()

        if progress_cb is not None and total > 0:
            progress_cb(0, total, Path(files[0][0]).name)

        async def _worker(idx: int, disp_p: str, res_p: Path) -> None:
            nonlocal completed_count
            async with sem:
                res_item = await self._analyze_single_path(disp_p, res_p)
                ordered_results[idx] = res_item
                if progress_cb is not None:
                    with progress_lock:
                        completed_count += 1
                        done_now = completed_count
                    progress_cb(done_now, total, Path(disp_p).name)

        await asyncio.gather(
            *(_worker(i, dp, rp) for i, (dp, rp) in enumerate(files))
        )
        analyses: list[PhotoCullAnalysis] = []
        signatures: dict[str, _VisualSignature] = {}
        for item in ordered_results:
            assert item is not None
            analysis, sig = item
            analyses.append(analysis)
            signatures[analysis.path] = sig

        ranked_photos, groups = await asyncio.to_thread(
            group_and_rank_photos, analyses, signatures
        )
        summary = CullReportSummary(
            total_photos=len(ranked_photos),
            burst_groups=len(groups),
            recommended_keep=sum(1 for p in ranked_photos if p.recommended_flag == "keep"),
            recommended_reject=sum(1 for p in ranked_photos if p.recommended_flag == "reject"),
            closed_eye_count=sum(1 for p in ranked_photos if p.has_closed_eye),
            blurry_count=sum(1 for p in ranked_photos if p.has_blurry_eye),
            avg_score=round(
                sum(p.overall_score for p in ranked_photos) / max(1, len(ranked_photos)),
                1,
            ),
        )
        if progress_cb is not None:
            progress_cb(total, total, None)
        return CullAnalyzeReport(
            target=target_label,
            photos=ranked_photos,
            groups=groups,
            summary=summary,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    async def start_job(
        self,
        *,
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        max_images: int | None = None,
    ) -> CullAnalyzeJobStatus:
        _, files = await asyncio.to_thread(
            self._collect_targets,
            folder=folder,
            paths=paths,
            recursive=recursive,
            max_images=max_images,
        )
        job_id = uuid4().hex[:16]
        status = CullAnalyzeJobStatus(
            job_id=job_id,
            status="queued",
            completed=0,
            total=len(files),
            current_file=Path(files[0][0]).name if files else None,
        )
        with self._jobs_lock:
            self._jobs[job_id] = status
            if len(self._jobs) > 32:
                oldest = next(iter(self._jobs))
                if oldest != job_id:
                    self._jobs.pop(oldest, None)

        async def _runner() -> None:
            def _on_progress(completed: int, total: int, current_file: str | None) -> None:
                with self._jobs_lock:
                    cur = self._jobs.get(job_id)
                    if cur is not None:
                        self._jobs[job_id] = cur.model_copy(
                            update={
                                "status": "running",
                                "completed": completed,
                                "total": total,
                                "current_file": current_file,
                            }
                        )

            try:
                report = await self.analyze(
                    folder=folder,
                    paths=paths,
                    recursive=recursive,
                    max_images=max_images,
                    progress_cb=_on_progress,
                )
                with self._jobs_lock:
                    self._jobs[job_id] = CullAnalyzeJobStatus(
                        job_id=job_id,
                        status="completed",
                        completed=len(files),
                        total=len(files),
                        current_file=None,
                        report=report,
                    )
            except Exception as exc:  # pragma: no cover - defensive background guard
                with self._jobs_lock:
                    cur = self._jobs.get(job_id)
                    self._jobs[job_id] = CullAnalyzeJobStatus(
                        job_id=job_id,
                        status="failed",
                        completed=cur.completed if cur else 0,
                        total=len(files),
                        error=str(exc),
                    )

        task = asyncio.create_task(_runner())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return status

    def get_job(self, job_id: str) -> CullAnalyzeJobStatus:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise FileNotFoundError(f"Unknown culling job: {job_id}")
        return job

    async def render_eye_crop(
        self,
        raw_path: str,
        *,
        x: float,
        y: float,
        w: float,
        h: float,
        max_edge: int = 360,
        fmt: Literal["jpeg", "webp"] = "jpeg",
    ) -> bytes:
        """Render a native-pixel eye loupe crop safely with LRU caching."""
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.005 <= w <= 1.0 and 0.005 <= h <= 1.0):
            raise ValueError("Invalid normalized eye crop coordinates.")
        if not 64 <= max_edge <= 720:
            raise ValueError("eye-crop max_edge must be between 64 and 720 pixels.")

        resolved = self.path_guard.validate_readable_path(
            raw_path, must_exist=True, expect_dir=False
        )
        if resolved.suffix.lower() not in _SUPPORTED_IMAGE:
            raise ValueError(f"Unsupported image format: {resolved.suffix}")

        stat = resolved.stat()
        crop_key = (
            str(resolved),
            stat.st_mtime_ns,
            stat.st_size,
            round(x, 4),
            round(y, 4),
            round(w, 4),
            round(h, 4),
            max_edge,
            fmt,
        )
        with self._cache_lock:
            hit = self._eye_crop_cache.get(crop_key)
            if hit is not None:
                self._eye_crop_cache.move_to_end(crop_key)
                return hit

        def _crop_and_encode_pil(img: Image.Image) -> bytes:
            img_w, img_h = img.size
            px0, py0, px1, py1 = _map_display_norm_box_to_raw_pixels(
                img_w, img_h, 1, x, y, w, h
            )
            return _finalize_crop_bytes(img.crop((px0, py0, px1, py1)), max_edge, fmt)

        def _store_crop_source(img: Image.Image) -> None:
            est_bytes = img.size[0] * img.size[1] * 3
            if est_bytes > _MAX_CROP_SOURCE_CACHE_BYTES:
                return
            with self._cache_lock:
                prev = self._crop_source_cache.pop(src_key, None)
                if prev is not None:
                    self._crop_source_cache_bytes -= prev.size[0] * prev.size[1] * 3
                self._crop_source_cache[src_key] = img
                self._crop_source_cache_bytes += est_bytes
                self._crop_source_cache.move_to_end(src_key)
                while (
                    len(self._crop_source_cache) > _MAX_CROP_SOURCE_CACHE_ITEMS
                    or self._crop_source_cache_bytes > _MAX_CROP_SOURCE_CACHE_BYTES
                ):
                    _, evicted = self._crop_source_cache.popitem(last=False)
                    self._crop_source_cache_bytes = max(
                        0, self._crop_source_cache_bytes - evicted.size[0] * evicted.size[1] * 3
                    )

        src_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
        with self._cache_lock:
            source_img = self._crop_source_cache.get(src_key)
            if source_img is not None:
                self._crop_source_cache.move_to_end(src_key)

        if source_img is not None:
            encoded = await asyncio.to_thread(_crop_and_encode_pil, source_img)
        else:
            # Serialize miss decoding (prevent N concurrent requests from decoding N huge rasters)
            async with self._get_crop_decode_lock():
                with self._cache_lock:
                    source_img = self._crop_source_cache.get(src_key)
                    if source_img is not None:
                        self._crop_source_cache.move_to_end(src_key)

                if source_img is not None:
                    encoded = await asyncio.to_thread(_crop_and_encode_pil, source_img)
                elif resolved.suffix.lower() in _SUPPORTED_RAW:
                    native_img = await _cull_attr("_decode_native_source_for_crop", _decode_native_source_for_crop)(
                        resolved, darktable=self.darktable
                    )
                    if native_img.size[0] * native_img.size[1] <= _cull_attr("_MAX_CROP_SOURCE_CACHE_PIXELS", _MAX_CROP_SOURCE_CACHE_PIXELS):
                        _store_crop_source(native_img)
                    encoded = await asyncio.to_thread(_crop_and_encode_pil, native_img)
                else:
                    probe_pixels: int | None = None
                    ensure_heif_registered()
                    with contextlib.suppress(OSError, UnidentifiedImageError), Image.open(resolved) as probe:
                        pw, ph = probe.size
                        _enforce_raster_pixel_budget(pw, ph, (probe.format or "").upper())
                        probe_pixels = pw * ph

                    if probe_pixels is not None and probe_pixels <= _cull_attr("_MAX_CROP_SOURCE_CACHE_PIXELS", _MAX_CROP_SOURCE_CACHE_PIXELS):
                        native_img = await _cull_attr("_decode_native_source_for_crop", _decode_native_source_for_crop)(
                            resolved, darktable=self.darktable
                        )
                        _store_crop_source(native_img)
                        encoded = await asyncio.to_thread(_crop_and_encode_pil, native_img)
                    else:
                        def _direct_crop() -> bytes:
                            region = _crop_native_raster_region(resolved, x, y, w, h)
                            return _finalize_crop_bytes(region, max_edge, fmt)

                        encoded = await asyncio.to_thread(_direct_crop)

        with self._cache_lock:
            self._eye_crop_cache[crop_key] = encoded
            self._eye_crop_cache.move_to_end(crop_key)
            while len(self._eye_crop_cache) > 256:
                self._eye_crop_cache.popitem(last=False)
        return encoded

    async def apply_strategy(
        self,
        *,
        analyses: list[PhotoCullAnalysis] | None = None,
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        strategy: CullStrategy = "best_per_burst",
        current_culling: dict[str, CullingDecisionSnapshot] | None = None,
        score_threshold: float = 75.0,
        overwrite_manual: bool = False,
    ) -> CullApplyResponse:
        if analyses:
            # Re-validate every path supplied by caller against PathGuard off the event loop
            def _validate_analyses() -> list[PhotoCullAnalysis]:
                validated: list[PhotoCullAnalysis] = []
                for item in analyses:
                    self.path_guard.validate_readable_path(
                        item.path, must_exist=True, expect_dir=False
                    )
                    validated.append(item)
                return validated

            target_analyses = await asyncio.to_thread(_validate_analyses)
        else:
            report = await self.analyze(folder=folder, paths=paths, recursive=recursive)
            target_analyses = report.photos

        return await asyncio.to_thread(
            compute_apply_decisions,
            target_analyses,
            strategy=strategy,
            current_culling=current_culling,
            score_threshold=score_threshold,
            overwrite_manual=overwrite_manual,
        )

    def clear_caches(self) -> None:
        with self._cache_lock:
            self._analysis_cache.clear()
            self._crop_source_cache.clear()
            self._eye_crop_cache.clear()


