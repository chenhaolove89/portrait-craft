"""Preemptive GPU priority scheduler for shared RTX 5090 workstations & cloud nodes.

Guarantees that interactive retouching previews (P0) always jump ahead of background
batch exports (P2) when multiple retouchers share one RTX 5090 or GPU worker.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, TypeVar

T = TypeVar("T")


class QueueCancelled(Exception):
    """The caller no longer needs a slot that it was waiting for."""


async def _wait_for_slot(
    slot: asyncio.Future[None],
    cancel_when: Callable[[], Awaitable[None]],
) -> None:
    watcher = asyncio.ensure_future(cancel_when())
    try:
        done, _ = await asyncio.wait((slot, watcher), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            watcher.result()
            raise QueueCancelled
        await slot
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


class PriorityLevel(IntEnum):
    """Lower numeric value executes sooner."""

    INTERACTIVE_PREVIEW = 0  # P0: /edit/preview, 100% ROI, interactive mask
    SINGLE_RENDER = 10       # P1: /edit/precompute, autopilot, single render download
    BATCH_EXPORT = 20        # P2: /jobs, /deliveries, bulk culling


@dataclass(slots=True)
class _Waiter:
    priority: int
    seq: int
    label: str
    enqueued_at: float
    future: asyncio.Future[None]


class GpuPriorityScheduler:
    """Async priority-ordered concurrency gate with FIFO tie-breaking and live telemetry."""

    def __init__(self, *, max_concurrent: int = 1) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self._max_concurrent = int(max_concurrent)
        self._active = 0
        self._active_by_priority: dict[int, int] = {}
        self._waiters: list[tuple[int, int, _Waiter]] = []
        self._seq_gen = itertools.count()
        self._completed_total = 0
        self._p0_preemptions = 0

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    def _release_one(self, priority: int) -> None:
        self._active = max(0, self._active - 1)
        prev = self._active_by_priority.get(priority, 0)
        if prev <= 1:
            self._active_by_priority.pop(priority, None)
        else:
            self._active_by_priority[priority] = prev - 1
        self._completed_total += 1
        self._dispatch_next()

    def _dispatch_next(self) -> None:
        while self._active < self._max_concurrent and self._waiters:
            _prio, _seq, waiter = heapq.heappop(self._waiters)
            if waiter.future.done():
                continue
            self._active += 1
            self._active_by_priority[waiter.priority] = (
                self._active_by_priority.get(waiter.priority, 0) + 1
            )
            waiter.future.set_result(None)

    @asynccontextmanager
    async def acquire(
        self,
        priority: PriorityLevel = PriorityLevel.SINGLE_RENDER,
        *,
        label: str = "",
        cancel_when: Callable[[], Awaitable[None]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Acquire a priority slot. Only watch for cancellation while queued, never during compute."""
        prio_val = int(priority)
        enqueued_at = time.monotonic()
        if self._active < self._max_concurrent and not self._waiters:
            self._active += 1
            self._active_by_priority[prio_val] = self._active_by_priority.get(prio_val, 0) + 1
            wait_ms = 0.0
        else:
            if prio_val == int(PriorityLevel.INTERACTIVE_PREVIEW) and any(
                w_prio > prio_val for w_prio, _, _ in self._waiters
            ):
                self._p0_preemptions += 1
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[None] = loop.create_future()
            seq = next(self._seq_gen)
            waiter = _Waiter(
                priority=prio_val,
                seq=seq,
                label=label,
                enqueued_at=enqueued_at,
                future=fut,
            )
            heapq.heappush(self._waiters, (prio_val, seq, waiter))
            try:
                if cancel_when is None:
                    await fut
                else:
                    await _wait_for_slot(fut, cancel_when)
            except BaseException:
                if not fut.done():
                    fut.cancel()
                elif not fut.cancelled():
                    # Slot was granted right as cancellation landed; immediately hand it back.
                    self._release_one(prio_val)
                raise
            wait_ms = (time.monotonic() - enqueued_at) * 1000.0

        try:
            yield {"priority": prio_val, "label": label, "wait_ms": round(wait_ms, 2)}
        finally:
            self._release_one(prio_val)

    async def run(
        self,
        priority: PriorityLevel,
        fn: Callable[..., Awaitable[T]],
        *args: Any,
        label: str = "",
        **kwargs: Any,
    ) -> T:
        async with self.acquire(priority, label=label):
            return await fn(*args, **kwargs)

    def stats(self) -> dict[str, Any]:
        queued_counts = {"p0_preview": 0, "p1_single": 0, "p2_batch": 0}
        for prio, _, waiter in self._waiters:
            if waiter.future.done():
                continue
            if prio <= int(PriorityLevel.INTERACTIVE_PREVIEW):
                queued_counts["p0_preview"] += 1
            elif prio <= int(PriorityLevel.SINGLE_RENDER):
                queued_counts["p1_single"] += 1
            else:
                queued_counts["p2_batch"] += 1
        return {
            "max_concurrent": self._max_concurrent,
            "active_count": self._active,
            "queued_total": sum(queued_counts.values()),
            "queued_by_priority": queued_counts,
            "completed_total": self._completed_total,
            "p0_preemptions": self._p0_preemptions,
        }
