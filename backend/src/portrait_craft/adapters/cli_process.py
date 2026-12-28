"""Lifetime management for short-lived image processing tools."""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
from collections.abc import Sequence


async def run_cli(
    args: Sequence[str], *, timeout: float, payload: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    process = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.PIPE if payload is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        async with asyncio.timeout(timeout):
            stdout, stderr = await process.communicate(input=payload)
    except (TimeoutError, asyncio.CancelledError):
        # Cancelling communicate() alone leaves the child writing into the
        # output directory. Drain both pipes before releasing staged files.
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        await process.communicate()
        raise
    assert process.returncode is not None
    return subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
