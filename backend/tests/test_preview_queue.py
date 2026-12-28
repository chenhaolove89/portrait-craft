"""Disconnected previews leave the queue or stop at a safe native-stage boundary."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from portrait_craft.api.app import create_app
from portrait_craft.core.preview_cancel import (
    PreviewDisconnected,
    check_preview_cancelled,
    run_native_preview,
)
from portrait_craft.core.scheduler import GpuPriorityScheduler, PriorityLevel, QueueCancelled
from portrait_craft.runtime import create_container


async def _queued(scheduler: GpuPriorityScheduler, count: int) -> None:
    async with asyncio.timeout(5):
        while scheduler.stats()["queued_total"] != count:
            await asyncio.sleep(0)


def _preview_request(tmp_path: Path, native: bool) -> tuple[dict, asyncio.Queue]:
    body = json.dumps({
        "input_path": str(tmp_path / "preview.png"),
        "preset": "natural_portrait",
        "full_resolution_roi": native,
    }).encode()
    events = asyncio.Queue()
    events.put_nowait({"type": "http.request", "body": body, "more_body": False})
    scope = {
        "type": "http", "method": "POST", "path": "/api/edit/preview",
        "query_string": b"", "http_version": "1.1", "scheme": "http",
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 80),
        "headers": [(b"content-type", b"application/json")],
    }
    return scope, events


@pytest.mark.parametrize("native", [False, True])
async def test_disconnected_previews_leave_the_queue_before_render(tmp_path: Path, native: bool) -> None:
    deps = create_container(data_dir=tmp_path, read_roots=[tmp_path], write_roots=[tmp_path])
    api = create_app(deps)
    render = AsyncMock()
    deps.pipeline.render_preview_details = render
    scope, events = _preview_request(tmp_path, native)
    async with deps.gpu_scheduler.acquire(PriorityLevel.BATCH_EXPORT):
        queued = asyncio.create_task(api(scope, events.get, AsyncMock()))
        try:
            await _queued(deps.gpu_scheduler, 1)
            events.put_nowait({"type": "http.disconnect"})
            await asyncio.wait_for(queued, 5)
            assert deps.gpu_scheduler.stats()["queued_total"] == 0
            assert deps.gpu_scheduler.stats()["active_count"] == 1
        finally:
            queued.cancel()
            await asyncio.gather(queued, return_exceptions=True)
    render.assert_not_awaited()
    assert deps.gpu_scheduler.stats()["active_count"] == 0


@pytest.mark.parametrize("queued_first", [False, True])
async def test_active_native_preview_observes_disconnect_after_admission(tmp_path: Path, queued_first: bool) -> None:
    deps = create_container(data_dir=tmp_path, read_roots=[tmp_path], write_roots=[tmp_path])
    api = create_app(deps)
    scope, events = _preview_request(tmp_path, native=True)
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def render(*args, **kwargs):
        started.set()
        try:
            async with asyncio.timeout(5):
                while True:
                    await asyncio.to_thread(check_preview_cancelled)
        except PreviewDisconnected:
            stopped.set()
            raise

    deps.pipeline.render_preview_details = render
    send = AsyncMock()
    if queued_first:
        async with deps.gpu_scheduler.acquire(PriorityLevel.BATCH_EXPORT):
            task = asyncio.create_task(api(scope, events.get, send))
            await _queued(deps.gpu_scheduler, 1)
    else:
        task = asyncio.create_task(api(scope, events.get, send))
    await asyncio.wait_for(started.wait(), 5)
    events.put_nowait({"type": "http.disconnect"})
    await asyncio.wait_for(task, 10)
    assert stopped.is_set()
    assert send.await_args_list[0].args[0]["status"] == 499
    assert deps.gpu_scheduler.stats()["active_count"] == deps.gpu_scheduler.stats()["queued_total"] == 0


async def test_queue_cancellation_at_grant_returns_slot_to_next_waiter() -> None:
    scheduler = GpuPriorityScheduler(max_concurrent=1)
    disconnect = asyncio.get_running_loop().create_future()
    admitted = []

    async def render(name: str) -> None:
        cancel = (lambda: disconnect) if name == "closed" else None
        async with scheduler.acquire(PriorityLevel.INTERACTIVE_PREVIEW, cancel_when=cancel):
            admitted.append(name)

    async with scheduler.acquire():
        closed = asyncio.create_task(render("closed"))
        await _queued(scheduler, 1)
        live = asyncio.create_task(render("live"))
        await _queued(scheduler, 2)
        # Let the grant and disconnect arrive in the very same event-loop turn.
        disconnect.set_result(None)
    with pytest.raises(QueueCancelled):
        await asyncio.wait_for(closed, 5)
    await asyncio.wait_for(live, 5)
    assert admitted == ["live"]
    assert scheduler.stats()["active_count"] == scheduler.stats()["queued_total"] == 0


async def test_disconnect_watcher_only_runs_while_waiting_and_stops_on_admission() -> None:
    scheduler = GpuPriorityScheduler()
    watching = asyncio.Event()
    stopped = asyncio.Event()

    async def watch() -> None:
        watching.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def render() -> None:
        async with scheduler.acquire(cancel_when=watch):
            assert stopped.is_set()
            assert scheduler.stats()["active_count"] == 1

    async with scheduler.acquire(cancel_when=watch):
        assert not watching.is_set()
        task = asyncio.create_task(render())
        await asyncio.wait_for(watching.wait(), 5)
    await asyncio.wait_for(task, 5)
    assert scheduler.stats()["active_count"] == 0


@pytest.mark.parametrize("cancel_count", [0, 1, 3])
async def test_native_disconnect_drains_worker_before_releasing_slot(cancel_count: int) -> None:
    scheduler = GpuPriorityScheduler()
    started = asyncio.Event()
    disconnected = asyncio.Event()
    stopping = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def render() -> None:
        started.set()
        try:
            while not release.is_set():
                await asyncio.to_thread(check_preview_cancelled)
        except PreviewDisconnected:
            stopping.set()
            await release.wait()
            finished.set()
            raise

    async def request() -> None:
        async with scheduler.acquire():
            await run_native_preview(render(), disconnected.wait)

    task = asyncio.create_task(request())
    try:
        await asyncio.wait_for(started.wait(), 5)
        disconnected.set()
        await asyncio.wait_for(stopping.wait(), 5)
        for _ in range(cancel_count):
            task.cancel()
            await asyncio.sleep(0)
        # The flag is private to that request, even on a reused pool thread.
        await asyncio.to_thread(check_preview_cancelled)
        assert not task.done()
        assert scheduler.stats()["active_count"] == 1
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 5)
    with pytest.raises(asyncio.CancelledError if cancel_count else PreviewDisconnected):
        await task
    assert finished.is_set()
    assert scheduler.stats()["active_count"] == 0


async def test_completed_native_preview_returns_result_and_propagates_errors() -> None:
    stopped = asyncio.Event()

    async def watch() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def render(*, fail: bool = False) -> str:
        await asyncio.to_thread(check_preview_cancelled)
        if fail:
            raise ValueError("failed stage")
        return "preview"

    assert await run_native_preview(render(), watch) == "preview"
    assert stopped.is_set()
    stopped.clear()
    with pytest.raises(ValueError, match="failed stage"):
        await run_native_preview(render(fail=True), watch)
    assert stopped.is_set()
