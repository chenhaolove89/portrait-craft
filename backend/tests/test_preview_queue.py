"""Only pending previews should be dropped when a viewport disconnects."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from portrait_craft.api.app import create_app
from portrait_craft.core.scheduler import GpuPriorityScheduler, PriorityLevel, QueueCancelled
from portrait_craft.runtime import create_container


async def _queued(scheduler: GpuPriorityScheduler, count: int) -> None:
    async with asyncio.timeout(5):
        while scheduler.stats()["queued_total"] != count:
            await asyncio.sleep(0)


@pytest.mark.parametrize("native", [False, True])
async def test_disconnected_previews_leave_the_queue_before_render(tmp_path: Path, native: bool) -> None:
    deps = create_container(data_dir=tmp_path, read_roots=[tmp_path], write_roots=[tmp_path])
    api = create_app(deps)
    render = AsyncMock()
    deps.pipeline.render_preview_details = render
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
