"""Cooperative cancellation for one native preview, including its to_thread work."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from contextvars import ContextVar
from threading import Event
from typing import Any

# asyncio.to_thread copies the calling context. Never store this flag on a
# pipeline, a cached photo or a model that other previews and exports share.
_stop: ContextVar[Event | None] = ContextVar("native_preview_stop", default=None)


class PreviewDisconnected(Exception):
    """The client left during a native preview."""


def check_preview_cancelled() -> None:
    """Stop between complete stages, never in the middle of updating a cache."""
    stop = _stop.get()
    if stop is not None and stop.is_set():
        raise PreviewDisconnected


async def run_native_preview[T](
    render: Coroutine[Any, Any, T],
    wait_for_disconnect: Callable[[], Awaitable[None]],
) -> T:
    stop = Event()
    token = _stop.set(stop)
    try:
        worker = asyncio.create_task(render)
    finally:
        _stop.reset(token)
    watcher = asyncio.ensure_future(wait_for_disconnect())
    try:
        done, _ = await asyncio.wait((worker, watcher), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            watcher.result()
            raise PreviewDisconnected
        return worker.result()
    finally:
        # Cancelling the asyncio task would abandon its still-running native
        # thread. Drain it before the caller releases the scheduler slot.
        stop.set()
        watcher.cancel()
        drain = asyncio.gather(worker, watcher, return_exceptions=True)
        # More than one cancellation can reach the handler during cleanup.
        # Each one cancels its shield, so keep the drain protected until done.
        interrupted: asyncio.CancelledError | None = None
        while not drain.done():
            try:
                await asyncio.shield(drain)
            except asyncio.CancelledError as exc:
                interrupted = exc
        if interrupted is not None:
            raise interrupted
