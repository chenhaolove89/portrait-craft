"""End-to-end synthetic batch job tests including per-image fault isolation."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.color import SRGB_ICC, read_srgb
from portrait_craft.core.models import BatchRequest, ColorMatchSettings, ComputeMode
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


class _BatchSyntheticFaceAnalyzer(FaceAnalyzer):
    name = "batch-synthetic-face-analyzer"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[20:100, 45:115] = 255
        landmarks = np.tile(np.array([80.0, 60.0], dtype=np.float32), (468, 1))
        return [AnalyzedFace(landmarks=landmarks, skin_mask=mask, bounds=(45, 20, 115, 100))]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_portrait(path: Path, color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (160, 120), (45, 55, 70))
    for y in range(20, 100):
        for x in range(45, 115):
            img.putpixel((x, y), color)
    img.save(path, format="JPEG", quality=92)


@pytest.mark.parametrize("cancel_at", ["group", "balance", None])
async def test_session_balance_yields_to_cancellation_and_never_caches_a_cancelled_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cancel_at: str | None,
) -> None:
    import threading
    from types import SimpleNamespace

    from portrait_craft.core import jobs

    loop = asyncio.get_running_loop()
    owner = threading.get_ident()
    manager = create_container(read_roots=[tmp_path], write_roots=[tmp_path]).job_manager
    files = [tmp_path / "first.jpg", tmp_path / "second.jpg"]
    calls: list[str] = []

    async def preview(path: Path) -> SimpleNamespace:
        value = 104 if path == files[0] else 164
        return SimpleNamespace(view=np.full((64, 64, 3), value, np.uint8), analyzed_faces=[])

    def watch(stage: str, function):
        def solve(*args, **kwargs):
            assert threading.get_ident() != owner
            calls.append(stage)
            if stage == cancel_at:
                # Queue cancellation from the worker before it posts its result.
                loop.call_soon_threadsafe(manager._cancelled.add, "test-session")
            return function(*args, **kwargs)

        return solve

    monkeypatch.setattr(manager.pipeline, "_get_or_build_preview_entry", preview)
    monkeypatch.setattr(jobs, "session_lighting_groups", watch("group", jobs.session_lighting_groups))
    solver = watch("balance", jobs.compute_session_exposure_wb_deltas)
    monkeypatch.setattr(jobs, "compute_session_exposure_wb_deltas", solver)

    async def calculate():
        return await manager._compute_session_adjustments(
            files, whitening_strength=0, tone_strength=0, balance_strength=0.65, job_id="test-session",
        )

    targets, deltas = await calculate()
    assert not targets
    if cancel_at is not None:
        assert calls == (["group"] if cancel_at == "group" else ["group", "balance"])
        assert not deltas and not manager._session_adjustment_cache
    else:
        assert deltas[str(files[0])].delta_exposure > 0 > deltas[str(files[1])].delta_exposure
        assert await calculate() == (targets, deltas)
        assert calls == ["group", "balance"]
        assert len(manager._session_adjustment_cache) == 1


@pytest.mark.parametrize("interruption", [None, "owner", "waiting", "partial", "error"])
async def test_session_overlap_shares_only_a_complete_measurement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, interruption: str | None,
) -> None:
    from types import SimpleNamespace

    from portrait_craft.core import jobs
    from portrait_craft.core.models import BatchJobStatus

    manager = create_container(read_roots=[tmp_path], write_roots=[tmp_path]).job_manager
    files = [tmp_path / name for name in ("one.jpg", "two.jpg", "three.jpg")]
    for path in files:
        path.write_bytes(b"original")
    for name in ("owner", "waiting"):
        manager._jobs[name] = BatchJobStatus(
            job_id=name, status="running", preset="child_safe", compute_mode=ComputeMode.LOCAL,
            input_target="selection", output_dir=str(tmp_path),
        )
    entered, waiting, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    reads: list[Path] = []

    async def preview(path: Path) -> SimpleNamespace:
        reads.append(path)
        if len(reads) == 1:
            entered.set()
            await release.wait()
            if interruption == "partial":
                raise OSError("temporary read error")
        value = 95 + 31 * files.index(path)
        return SimpleNamespace(view=np.full((64, 64, 3), value, np.uint8), analyzed_faces=[])

    wait = manager._session_ready.wait

    async def mark_waiting() -> bool:
        waiting.set()
        return await wait()

    solve = jobs.session_lighting_groups
    attempts = 0

    def group_once(stats):
        nonlocal attempts
        attempts += 1
        if interruption == "error" and attempts == 1:
            raise ValueError("grouping failed")
        return solve(stats)

    monkeypatch.setattr(manager._session_ready, "wait", mark_waiting)
    monkeypatch.setattr(manager.pipeline, "_get_or_build_preview_entry", preview)
    monkeypatch.setattr(jobs, "session_lighting_groups", group_once)

    async def calculate(name: str, strength: float = 0.65):
        return await manager._compute_session_adjustments(
            files, whitening_strength=0, tone_strength=0, balance_strength=strength, job_id=name,
        )

    async with asyncio.timeout(10):
        owner = asyncio.create_task(calculate("owner"))
        await entered.wait()
        follow = asyncio.create_task(calculate("waiting"))
        try:
            await waiting.wait()
            assert reads == files[:1]
            if interruption in {"owner", "waiting"}:
                await manager.cancel_job(interruption)
            if interruption == "waiting":
                assert await follow == ({}, {})
                assert not owner.done()
        finally:
            release.set()
        if interruption == "error":
            with pytest.raises(ValueError, match="grouping failed"):
                await owner
        else:
            first = await owner
            if interruption == "owner":
                assert first == ({}, {})
            if interruption == "partial":
                assert set(first[1]) == {str(path) for path in files[1:]}
        completed = await owner if interruption == "waiting" else await follow
        if interruption is None:
            assert completed == await owner
        assert set(completed[1]) == {str(path) for path in files}
        assert not manager._measuring_sessions
        assert len(manager._session_adjustment_cache) == 1
        assert await calculate("cached") == completed
        expected = {"partial": files, "owner": files[:1], "error": files}.get(interruption, [])
        assert reads == expected + files

        # Different adjustments and a source replacement both require fresh measurements.
        assert await calculate("strength", 0.2) != completed
        files[0].write_bytes(b"new file")
        assert await calculate("changed") == completed
        assert reads == expected + files * 3


async def test_overlapping_submissions_validate_off_loop_and_reserve_distinct_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from portrait_craft.core import jobs
    from portrait_craft.core.models import DeliveryItem, DeliveryRequest, ExportRecipe

    folder = tmp_path / "camera"
    folder.mkdir()
    src = folder / "frame.jpg"
    other = tmp_path / "other.jpg"
    for path in (src, other):
        _write_synthetic_portrait(path, (160, 135, 115))
    output = tmp_path / "delivery"
    container = create_container(read_roots=[tmp_path], write_roots=[output])
    manager = jobs.JobManager(container.pipeline, container.path_guard, max_concurrency=1)
    owner = threading.get_ident()
    work: list[str] = []

    def check(target, name: str) -> None:
        original = getattr(target, name)

        def observe(*args, **kwargs):
            assert threading.get_ident() != owner
            work.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(target, name, observe)

    check(jobs, "inspect_directory")
    check(manager, "_validate_explicit_image_paths")
    check(manager, "_validate_session_source_paths")
    check(manager, "_plan_outputs")
    recipe = dict(preset="natural_portrait", create_psd=False, create_proof=False, export_format="png")
    files = [str(src), str(other)]
    selection = DeliveryRequest(
        items=[DeliveryItem(input_path=str(src), recipe=ExportRecipe(**recipe))],
        output_dir=str(output), session_source_paths=files,
    )
    await manager._workers.acquire()
    try:
        submitted = await asyncio.gather(
            manager.submit_batch(BatchRequest(input_paths=files[:1], output_dir=str(output), **recipe)),
            manager.submit_batch(BatchRequest(input_dir=str(folder), output_dir=str(output), **recipe)),
            manager.submit_delivery(selection),
        )
        assert {job.results[0].planned_output_stem for job in submitted} == {"frame", "frame_2", "frame_3"}
        assert work.count("_validate_explicit_image_paths") == 2
        assert work.count("inspect_directory") == work.count("_validate_session_source_paths") == 1
        assert work.count("_plan_outputs") == 3
        for job in submitted:
            await manager.cancel_job(job.job_id)
    finally:
        manager._workers.release()
    for job in submitted:
        stopped = await manager.wait_for_job(job.job_id)
        assert stopped.status == "cancelled" and stopped.completed_images == 0
    assert not manager._active_outputs and not list(output.rglob("*.png"))


async def test_large_batch_waits_with_bounded_workers_and_cancels_before_a_slot_is_free(
    tmp_path: Path,
) -> None:
    from portrait_craft.core.jobs import JobManager
    from portrait_craft.core.models import BatchJobStatus

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    manager = JobManager(container.pipeline, container.path_guard, max_concurrency=2)
    for name in ("busy", "queued"):
        manager._jobs[name] = BatchJobStatus(
            job_id=name, status="running", preset="child_safe", compute_mode=ComputeMode.LOCAL,
            input_target="batch", output_dir=str(tmp_path),
        )
    finished: list[int] = []
    busy, release = asyncio.Event(), asyncio.Event()

    async def export(index: int) -> None:
        if index == 1:
            busy.set()
        await release.wait()
        finished.append(index)

    async with asyncio.timeout(10):
        first = asyncio.create_task(manager._dispatch_images("busy", 20, export))
        await busy.wait()
        second = asyncio.create_task(manager._dispatch_images("queued", 10_000, export))
        try:
            while len(manager._waiting_workers.get("queued", ())) < 2:
                await asyncio.sleep(0)
            assert len(manager._waiting_workers["queued"]) == 2
            await manager.cancel_job("queued")
            await second
            assert not first.done() and not finished
            await manager.cancel_job("busy")
            assert not first.done()
        finally:
            release.set()
        await first
        assert sorted(finished) == [0, 1]
        assert not manager._waiting_workers

        # Both slots are available to the next batch. A worker can drain
        # multiple entries and each original index is used exactly once.
        finished.clear()
        await manager._dispatch_images("next", 257, export)
        assert sorted(finished) == list(range(257)) and not manager._waiting_workers


@pytest.mark.parametrize(("external", "override"), [(True, None), (False, None), (True, 0.0), (True, 0.12)])
async def test_retry_preserves_mixed_whitening_across_delivery_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, external: bool, override: float | None,
) -> None:
    from portrait_craft.core.jobs import JobManager
    from portrait_craft.core.models import (
        DeliveryItem,
        DeliveryRequest,
        ExportRecipe,
        ImageTaskResult,
    )

    sources = tmp_path / "photos"
    sources.mkdir()
    out = tmp_path / "out"
    db = tmp_path / "jobs.db"
    paths = [sources / f"{i}.png" for i in range(3)]
    for i, path in enumerate(paths):
        Image.new("RGB", (12, 12), (122, 100, 80 + i)).save(path)
    container = create_container(read_roots=[sources], write_roots=[out], jobs_db=db)
    seen = []
    failed = False

    async def measure(self, image_paths, *, whitening_strength, **kwargs):
        seen.append((image_paths, whitening_strength))
        return {}, {}

    async def export(*, source_path, output_dir, output_stem_override, **kwargs):
        nonlocal failed
        if source_path == paths[1] and not failed:
            failed = True
            raise OSError("interrupted export")
        dest = output_dir / "exports" / f"{output_stem_override}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source_path.read_bytes())
        return ImageTaskResult(
            source_path=str(source_path), status="succeeded", output_export_path=str(dest),
        )

    async def skip_prewarm(*args, **kwargs):
        pass

    monkeypatch.setattr(JobManager, "_compute_session_adjustments", measure)
    monkeypatch.setattr(JobManager, "_maybe_prewarm_serial_batch", skip_prewarm)
    monkeypatch.setattr(container.pipeline, "process_image", export)
    items = [
        DeliveryItem(input_path=str(path), recipe=ExportRecipe(
            preset="natural_portrait", strength_overrides={"skin_whitening": value},
            export_format="png", create_psd=False, create_proof=False,
        ))
        for path, value in zip(paths[:2], (0.1, 0.5), strict=True)
    ]
    request = DeliveryRequest(
        items=items, output_dir=str(out), session_tone_consistency=True, session_whitening_strength=override,
        session_source_paths=[str(p) for p in paths] if external else None,
    )
    original = await container.job_manager.submit_delivery(request)
    done = await container.job_manager.wait_for_job(original.job_id)
    assert done.status == "partial_failed"
    restarted = JobManager(container.pipeline, container.path_guard, state_db_path=db)
    retry = await restarted.retry_failed_job(original.job_id)
    complete = await restarted.wait_for_job(retry.job_id)
    assert complete.status == "completed" and complete.total_images == 1
    assert (await restarted.verify_delivery(retry.job_id)).valid
    expected = (paths if external else paths[:2], 0.3 if override is None else override)
    assert seen == [expected, expected]


@pytest.mark.parametrize("cancel_first", [False, True])
async def test_large_frame_concurrency_tracks_memory_between_decodes(
    monkeypatch: pytest.MonkeyPatch, cancel_first: bool,
) -> None:
    import threading
    from types import SimpleNamespace

    from portrait_craft.core import jobs

    loop = asyncio.get_running_loop()
    checked, entered = asyncio.Event(), asyncio.Event()
    capacity = 3
    calls: list[int] = []
    main_thread = threading.get_ident()

    def probe() -> int:
        calls.append(threading.get_ident())
        if len(calls) > 1:
            loop.call_soon_threadsafe(checked.set)
        return capacity

    monkeypatch.setattr(jobs, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(jobs, "_resolve_heavy_high_mp_concurrency", probe)
    slots = jobs._HeavyFrameSlots()
    capacity = 1
    order: list[int] = []

    async def enter(index: int) -> None:
        async with slots:
            order.append(index)
            entered.set()

    async with asyncio.timeout(10):
        async with slots:
            assert len(calls) == 1
            second = asyncio.create_task(enter(2))
            await checked.wait()
            assert not entered.is_set()
            third = asyncio.create_task(enter(3))
            if cancel_first:
                checked.clear()
                second.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await second
                await checked.wait()
            assert not order
        if not cancel_first:
            await second
        await third
        assert order == ([3] if cancel_first else [2, 3])

        # Memory has recovered. Allow overlap up to the startup budget again.
        capacity = 3
        async with slots, slots, slots:
            blocked = asyncio.create_task(enter(4))
            await asyncio.sleep(0)
            assert not blocked.done()
        await blocked
        assert order[-1] == 4
        assert calls[0] == main_thread and all(t != main_thread for t in calls[1:])


async def test_large_frame_release_during_probe_cannot_strand_the_next_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from types import SimpleNamespace

    from portrait_craft.core import jobs

    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    monkeypatch.setattr(jobs, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(jobs, "_resolve_heavy_high_mp_concurrency", lambda: 2)
    slots = jobs._HeavyFrameSlots()

    def probe() -> int:
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=10)
        return 1

    async def run() -> None:
        async with slots:
            assert release.is_set()

    monkeypatch.setattr(jobs, "_resolve_heavy_high_mp_concurrency", probe)
    async with asyncio.timeout(10):
        try:
            async with slots:
                worker = asyncio.create_task(run())
                await started.wait()
                assert not worker.done()
        finally:
            release.set()
        await worker


@pytest.mark.parametrize("phase", ["meter", "prewarm"])
@pytest.mark.parametrize("cancel", ["blocked", "active", "external"])
async def test_batch_preparation_shares_large_frame_budget_and_releases_partial_reservations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, cancel: str,
) -> None:
    import threading
    from types import SimpleNamespace

    from portrait_craft.core import jobs

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    pipeline = container.pipeline
    manager = jobs.JobManager(pipeline, container.path_guard, max_concurrency=1)
    preset = jobs.resolve_preset("natural_portrait")
    paths = [tmp_path / "one.jpg", tmp_path / "two.jpg"]
    job_id = "batch"
    manager._jobs[job_id] = jobs.BatchJobStatus(
        job_id=job_id, status="running", preset=preset.name, compute_mode=ComputeMode.LOCAL,
        input_target="photos", output_dir=str(tmp_path),
    )
    frame = asyncio.BoundedSemaphore(1)
    manager._heavy_frame_workers = frame
    await frame.acquire()
    trying, started, resume = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    calls: list[str] = []
    acquire = frame.acquire

    async def attempt():
        trying.set()
        return await acquire()

    async def preview(path: Path) -> SimpleNamespace:
        calls.append("meter")
        started.set()
        await resume.wait()
        return SimpleNamespace(view=np.zeros((32, 32, 3), np.uint8), analyzed_faces=[])

    def prewarm(*args, **kwargs):
        calls.append("prewarm")
        loop.call_soon_threadsafe(started.set)
        if release.wait(timeout=10) and kwargs["cancel_check"]():
            calls.append("stopped")
        return SimpleNamespace(stages=[])

    monkeypatch.setattr(frame, "acquire", attempt)
    monkeypatch.setattr(pipeline, "_get_or_build_preview_entry", preview)
    monkeypatch.setattr(pipeline.local_compute, "model_manager", SimpleNamespace(
        config=SimpleNamespace(execution_mode="serial"),
    ))
    monkeypatch.setattr(jobs, "prewarm_batch_stage_first", prewarm)

    async def prepare():
        if phase == "prewarm":
            await manager._maybe_prewarm_serial_batch(job_id, paths, preset, ComputeMode.LOCAL)
        else:
            await manager._compute_session_adjustments(
                paths, balance_strength=0.65, tone_strength=0.0, whitening_strength=0.0, job_id=job_id,
            )

    async with asyncio.timeout(15):
        task = asyncio.create_task(prepare())
        try:
            await trying.wait()
            assert manager._workers.locked() and not calls
            if cancel == "external":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif cancel == "blocked":
                await manager.cancel_job(job_id)
                await task
                assert not calls and frame.locked()
            else:
                frame.release()
                await started.wait()
                await manager.cancel_job(job_id)
                assert not task.done() and frame.locked()
        finally:
            resume.set()
            release.set()
            if cancel != "active":
                frame.release()
        if cancel == "active":
            await task
            assert calls == (["meter"] if phase == "meter" else ["prewarm", "stopped"])
        assert not manager._workers.locked() and not frame.locked()
        assert not manager._waiting_workers and not manager._serial_prewarms.locked()
        assert not manager._measuring_sessions and not manager._session_adjustment_cache


async def test_serial_prewarm_quantizes_raw_and_photo_without_a_full_pillow_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from portrait_craft.ai_runtime.cache import compute_array_sha256
    from portrait_craft.core import jobs
    from portrait_craft.core.precision import WorkingImage

    photo, raw = tmp_path / "preview.jpg", tmp_path / "camera.arw"
    # Exercise fractional levels in addition to values that round-trip through JPEG.
    pixels = np.random.default_rng(57).random((165, 357, 3), dtype=np.float32)
    sources = {photo: WorkingImage(pixels[:, ::2]), raw: WorkingImage(pixels[:, 1::2])}
    expected = [compute_array_sha256(np.asarray(im.to_image())) for im in sources.values()]
    calls = []
    observed = []

    def raw_image(path: Path, *, half_size: bool) -> WorkingImage:
        calls.append((path, half_size))
        return sources[path]

    def prewarm(paths, preset, suite, load, **kwargs):
        for path in paths:
            rgb = load(path)
            assert rgb.dtype == np.uint8 and rgb.flags.c_contiguous
            observed.append(compute_array_sha256(rgb))
        return SimpleNamespace(stages=[])

    def unexpected(image):
        pytest.fail("Prewarming must quantize the working buffer directly.")

    monkeypatch.setattr(WorkingImage, "to_image", unexpected)
    monkeypatch.setattr(jobs, "read_working_srgb", sources.__getitem__)
    monkeypatch.setattr(jobs, "prewarm_batch_stage_first", prewarm)
    serial = SimpleNamespace(config=SimpleNamespace(execution_mode="serial"))
    pipeline = SimpleNamespace(
        local_compute=SimpleNamespace(model_manager=serial, vision_suite=SimpleNamespace()),
        raw_decoder=SimpleNamespace(decode_to_working_srgb=raw_image),
        _can_decode_raw_in_memory=lambda path: path == raw,
    )
    manager = jobs.JobManager(pipeline, None, max_concurrency=1)
    await manager._maybe_prewarm_serial_batch(
        "prewarm", [photo, raw], jobs.resolve_preset("natural_portrait"), ComputeMode.LOCAL,
    )
    assert calls == [(raw, False)]
    assert observed == expected


async def test_serial_prewarm_does_not_overlap_model_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from types import SimpleNamespace

    from portrait_craft.core import jobs

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    manager = jobs.JobManager(container.pipeline, container.path_guard, max_concurrency=3)
    manager._heavy_frame_workers = asyncio.BoundedSemaphore(3)
    monkeypatch.setattr(manager.pipeline.local_compute, "model_manager", SimpleNamespace(
        config=SimpleNamespace(execution_mode="serial"),
    ))
    calls: list[str] = []
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def prewarm(paths, *args, **kwargs):
        calls.append(paths[0].stem)
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=10)
        return SimpleNamespace(stages=[])

    monkeypatch.setattr(jobs, "prewarm_batch_stage_first", prewarm)
    preset = jobs.resolve_preset("natural_portrait")

    async def prepare(key: str) -> None:
        manager._jobs[key] = jobs.BatchJobStatus(
            job_id=key, status="running", preset=preset.name, compute_mode=ComputeMode.LOCAL,
            input_target="photos", output_dir=str(tmp_path),
        )
        paths = [tmp_path / f"{key}.jpg", tmp_path / "other.jpg"]
        await manager._maybe_prewarm_serial_batch(key, paths, preset, ComputeMode.LOCAL)

    async with asyncio.timeout(15):
        owner = asyncio.create_task(prepare("first"))
        try:
            await started.wait()
            waiter = asyncio.create_task(prepare("second"))
            await asyncio.sleep(0)
            assert waiter in manager._waiting_workers.get("second", ())
            await manager.cancel_job("second")
            await waiter
            assert calls == ["first"] and not owner.done()
        finally:
            release.set()
        await owner
        await prepare("third")
        assert calls == ["first", "third"]
        assert not manager._waiting_workers


def test_large_source_checks_dimensions_even_for_small_files_without_decoding_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import JpegImagePlugin

    from portrait_craft.core.jobs import _large_source

    large = tmp_path / "compressed.jpg"
    small = tmp_path / "small.jpg"
    Image.new("L", (3000, 4000), 120).save(large)
    Image.new("L", (400, 300), 120).save(small)
    assert large.stat().st_size < 1024 * 1024

    def no_decode(*args, **kwargs):
        pytest.fail("Reading the frame dimensions must not decode the image.")

    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "load", no_decode)
    assert _large_source(large)
    assert _large_source(large, large.stat().st_size)
    assert not _large_source(small)
    assert _large_source(small, 28 * 1024 * 1024)
    assert _large_source(tmp_path / "missing.jpg")
    raw = tmp_path / "preview.ARW"
    raw.write_bytes(small.read_bytes())
    assert _large_source(raw)


@pytest.mark.parametrize("mode", ["batch", "selection", "fingerprint", "large_batch", "large_selection"])
async def test_cancel_before_large_frame_render_keeps_it_pending_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    import json
    import threading

    from portrait_craft.core import jobs
    from portrait_craft.core.models import (
        DeliveryItem,
        DeliveryRequest,
        ExportRecipe,
        ImageTaskResult,
    )

    src = tmp_path / "in" / "frame.png"
    src.parent.mkdir()
    high_res = mode.startswith("large_")
    if high_res:
        Image.new("L", (4000, 3000), 128).save(src)
        assert src.stat().st_size < 1024 * 1024
    else:
        Image.new("RGB", (24, 24), (90, 110, 125)).save(src)
    output = tmp_path / "out"
    manager = create_container(read_roots=[tmp_path], write_roots=[output]).job_manager
    started, resume = asyncio.Event(), asyncio.Event()
    slots = asyncio.Semaphore(0)
    saved: list[Path] = []
    fingerprint = jobs.file_fingerprint
    reserve = slots.acquire
    on_loop = threading.get_ident()
    classify = jobs._large_source

    def check_header(*args):
        assert threading.get_ident() != on_loop
        return classify(*args)

    monkeypatch.setattr(jobs, "_large_source", check_header)

    async def check_file(path):
        started.set()
        await resume.wait()
        return await fingerprint(path)

    async def reserve_frame():
        started.set()
        return await reserve()

    async def export(*, source_path, output_dir, output_stem_override, **kwargs):
        dest = output_dir / "exports" / f"{output_stem_override}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source_path.read_bytes())
        saved.append(dest)
        return ImageTaskResult(
            source_path=str(source_path), status="succeeded", output_export_path=str(dest),
        )

    monkeypatch.setattr(manager.pipeline, "process_image", export)
    if mode == "fingerprint":
        monkeypatch.setattr(jobs, "file_fingerprint", check_file)
    else:
        monkeypatch.setattr(manager, "_heavy_frame_workers", slots)
        monkeypatch.setattr(slots, "acquire", reserve_frame)

    recipe = ExportRecipe(
        preset="natural_portrait", export_format="png",
        export_bit_depth=8 if high_res or mode == "fingerprint" else 16,
        create_psd=False, create_proof=False,
    )
    async with asyncio.timeout(15):
        if mode.endswith("batch"):
            pending = await manager.submit_batch(
                BatchRequest(input_paths=[str(src)], output_dir=str(output), **recipe.model_dump()),
            )
        else:
            pending = await manager.submit_delivery(DeliveryRequest(
                items=[DeliveryItem(input_path=str(src), recipe=recipe)], output_dir=str(output),
            ))
        await started.wait()
        await manager.cancel_job(pending.job_id)
        resume.set()
        stopped = await manager.wait_for_job(pending.job_id)
        assert stopped.status == "cancelled" and stopped.results[0].status == "pending"
        assert stopped.completed_images == stopped.failed_images == stopped.succeeded_images == 0
        assert not saved and not manager._active_outputs and not manager._waiting_workers
        if not mode.endswith("batch"):
            manifest = json.loads(Path(stopped.delivery_manifest_path).read_text(encoding="utf-8"))
            assert manifest["status"] == "cancelled" and manifest["items"][0]["status"] == "pending"
            assert not list(output.glob("*.progress.jsonl"))

        slots.release()
        retry = await manager.retry_failed_job(pending.job_id)
        result = await manager.wait_for_job(retry.job_id)
        assert result.status == "completed" and result.succeeded_images == 1
        assert saved == [output / "exports" / "frame.png"]
        if not mode.endswith("batch"):
            assert (await manager.verify_delivery(retry.job_id)).valid


async def test_same_stem_raw_decodes_use_separate_intermediates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SyntheticRawDeveloper:
        async def develop_to_tiff(self, source: Path, target: Path, *, xmp_path: Path | None) -> Path:
            color = (160, 100, 70) if source.parent.name == "card-a" else (110, 150, 180)
            Image.new("RGB", (16, 16), color).save(target)
            return target

    pipeline = create_container().pipeline
    monkeypatch.setattr(pipeline, "darktable", SyntheticRawDeveloper())
    first, second = await asyncio.gather(
        pipeline._stage_raw_decode(tmp_path / "card-a" / "frame.arw", tmp_path),
        pipeline._stage_raw_decode(tmp_path / "card-b" / "frame.arw", tmp_path),
    )
    assert first[0] != second[0]
    with Image.open(first[0]) as red, Image.open(second[0]) as blue:
        assert red.getpixel((0, 0)) == (160, 100, 70)
        assert blue.getpixel((0, 0)) == (110, 150, 180)


async def test_end_to_end_synthetic_batch_and_fault_isolation(tmp_path: Path) -> None:
    input_dir = tmp_path / "originals"
    output_dir = tmp_path / "retouched"
    input_dir.mkdir()

    img1 = input_dir / "IMG_001.jpg"
    img2 = input_dir / "IMG_002.jpg"
    corrupt = input_dir / "IMG_003_corrupt.jpg"

    _write_synthetic_portrait(img1, (215, 165, 138))
    _write_synthetic_portrait(img2, (200, 150, 125))
    corrupt.write_bytes(b"not-a-valid-jpeg-file")

    before_hashes = {
        img1: _sha256(img1),
        img2: _sha256(img2),
        corrupt: _sha256(corrupt),
    }

    # Point PhotoCraftAdapter at a missing path so PSD creation skips cleanly without external GUI deps
    container = create_container(
        read_roots=[input_dir],
        write_roots=[output_dir],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing-photocraft.exe"),
        local_compute=LocalComputeProvider(
            face_analyzer=_BatchSyntheticFaceAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        ),
    )

    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            preset="child_safe",
            compute_mode=ComputeMode.LOCAL,
            create_psd=True,
            create_proof=True,
        )
    )

    observed_statuses: list[str] = []
    async for snap in container.job_manager.subscribe(job.job_id):
        observed_statuses.append(snap.status)

    final_job = container.job_manager.get_job(job.job_id)
    assert final_job.status == "partial_failed"
    assert final_job.total_images == 3
    assert final_job.completed_images == 3
    assert final_job.succeeded_images == 2
    assert final_job.failed_images == 1
    assert "partial_failed" in observed_statuses

    succeeded = [r for r in final_job.results if r.status == "succeeded"]
    failed = [r for r in final_job.results if r.status == "failed"]
    assert len(succeeded) == 2
    assert len(failed) == 1
    assert failed[0].source_path.endswith("IMG_003_corrupt.jpg")
    assert failed[0].error

    for item in succeeded:
        assert item.output_export_path is not None
        assert Path(item.output_export_path).exists()
        assert item.output_proof_path is not None
        assert Path(item.output_proof_path).exists()
        assert item.output_detail_proof_path is not None
        assert Path(item.output_detail_proof_path).exists()
        assert len(item.layers) >= 4
        for path in (item.output_export_path, item.output_proof_path, item.output_detail_proof_path):
            with Image.open(path) as output:
                assert output.info["icc_profile"] == SRGB_ICC

    # Originals must remain byte-for-byte untouched
    for original, expected_hash in before_hashes.items():
        assert _sha256(original) == expected_hash


def test_read_srgb_converts_dcf_adobe_rgb_and_applies_exif_orientation(tmp_path: Path) -> None:
    source = tmp_path / "adobe_rgb.jpg"
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 8
    exif[ExifTags.IFD.Exif] = {
        0xA001: 65535,
        ExifTags.IFD.Interop: {1: "R03"},
    }
    Image.new("RGB", (16, 8), (180, 120, 70)).save(source, quality=100, exif=exif)

    image = read_srgb(source)

    assert image.size == (8, 16)
    np.testing.assert_allclose(image.getpixel((4, 8)), (199, 121, 65), atol=1)


async def test_recursive_batch_reuses_reference_and_preserves_subfolders(tmp_path: Path) -> None:
    input_dir = tmp_path / "originals"
    nested_dir = input_dir / "nested"
    output_dir = tmp_path / "matched"
    nested_dir.mkdir(parents=True)
    root_image = input_dir / "same.jpg"
    nested_image = nested_dir / "same.jpg"
    reference = tmp_path / "reference.jpg"
    _write_synthetic_portrait(root_image, (210, 160, 130))
    _write_synthetic_portrait(nested_image, (190, 145, 120))
    Image.new("RGB", (160, 120), (95, 125, 175)).save(reference, format="JPEG")
    originals = [root_image, nested_image, reference]
    before_hashes = {path: _sha256(path) for path in originals}

    container = create_container(
        read_roots=[tmp_path],
        write_roots=[output_dir],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing-photocraft.exe"),
        local_compute=LocalComputeProvider(
            face_analyzer=_BatchSyntheticFaceAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        ),
    )
    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            preset="child_safe",
            recursive=True,
            create_psd=False,
            create_proof=True,
            color_match=ColorMatchSettings(
                reference_path=str(reference),
                strength=0.8,
                histogram_match=True,
                protect_skin=True,
            ),
        )
    )
    async for _ in container.job_manager.subscribe(job.job_id):
        pass

    final_job = container.job_manager.get_job(job.job_id)
    assert final_job.status == "completed"
    assert final_job.color_match is not None
    assert final_job.color_match.reference_path == str(reference)
    assert {Path(item.output_export_path or "") for item in final_job.results} == {
        output_dir / "exports" / "same.jpg",
        output_dir / "nested" / "exports" / "same.jpg",
    }
    for item in final_job.results:
        assert item.status == "succeeded"
        assert item.color_match_method == "reinhard"
        assert any(layer.name == "Reference Color Match" for layer in item.layers)
        assert item.output_proof_path is not None
        assert Path(item.output_proof_path).is_file()
    for original, expected_hash in before_hashes.items():
        assert _sha256(original) == expected_hash


async def test_output_initialization_failure_publishes_terminal_status(tmp_path: Path) -> None:
    input_dir = tmp_path / "originals"
    input_dir.mkdir()
    _write_synthetic_portrait(input_dir / "portrait.jpg", (210, 160, 130))
    output_dir = tmp_path / "destination-is-a-file"
    output_dir.write_text("not a directory", encoding="utf-8")
    container = create_container(read_roots=[input_dir], write_roots=[tmp_path])

    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            preset="child_safe",
        )
    )

    async def collect_updates() -> list[str]:
        return [snapshot.status async for snapshot in container.job_manager.subscribe(job.job_id)]

    observed_statuses = await asyncio.wait_for(collect_updates(), timeout=2.0)
    final_job = container.job_manager.get_job(job.job_id)
    assert observed_statuses[-1] == "failed"
    assert final_job.status == "failed"
    assert final_job.error is not None
    assert "Unable to initialize output directory" in final_job.error
    assert final_job.completed_images == 0


async def test_submit_batch_preserves_explicit_input_paths_above_delivery_limit(tmp_path: Path) -> None:
    folder_a = tmp_path / "folder_a"
    folder_b = tmp_path / "folder_b"
    out_dir = tmp_path / "out"
    folder_a.mkdir()
    folder_b.mkdir()

    # Include an unimported sibling inside folder_a that must NOT be exported.
    ignored = folder_a / "unimported_sibling.jpg"
    ignored.write_bytes(b"placeholder")

    imported_paths: list[str] = []
    for idx in range(520):
        target_dir = folder_a if idx < 510 else folder_b
        file_path = target_dir / f"img_{idx:04d}.jpg"
        file_path.write_bytes(b"placeholder")
        imported_paths.append(str(file_path))

    container = create_container(read_roots=[tmp_path], write_roots=[out_dir])
    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_paths=imported_paths,
            output_dir=str(out_dir),
            preset="child_safe",
        )
    )
    assert job.kind == "batch"
    assert job.total_images == 520
    assert [item.source_path for item in job.results] == [str(Path(p).resolve()) for p in imported_paths]
    assert str(ignored.resolve()) not in {item.source_path for item in job.results}
    await container.job_manager.cancel_job(job.job_id)
