"""Trace image processing in the preview workers. Reports contain symbol names only."""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import os
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import apple_preview_profile as preview
from portrait_craft.ai_runtime.apple_check import _write_report
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.core.metal_lut import device_info

OUT = preview.OUT.with_name("editor-trace")


def symbol(code):
    if isinstance(code, str):
        return re.sub("0x[a-f0-9]+", "address", code)[:130].replace("/", "_").replace(chr(92), "_")
    parts = Path(code.co_filename).parts
    path = ".".join(parts[parts.index("portrait_craft") + 1:]) if "portrait_craft" in parts else parts[-1]
    return f"{path}.{code.co_qualname}@{code.co_firstlineno}"


def trace(original, rows, *args, **kwargs):
    prof = cProfile.Profile()
    start = time.perf_counter()
    result = prof.runcall(original, *args, **kwargs)
    elapsed = time.perf_counter() - start
    if elapsed > 0.04:
        table = {}
        for stat in prof.getstats():
            if stat.totaltime < 0.01:
                continue
            key = symbol(stat.code)
            table[key] = {
                "own_ms": round(stat.inlinetime * 1000, 3), "total_ms": round(stat.totaltime * 1000, 3),
                "calls": stat.callcount,
                "subcalls": sorted(
                    [[round(c.totaltime * 1000, 2), c.callcount, symbol(c.code)]
                     for c in stat.calls or [] if c.totaltime > 0.05], reverse=True,
                )[:8],
            }
        rows.append({"name": getattr(original, "__name__", "partial"),
                     "seconds": round(elapsed, 3), "methods": table})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--trial", choices=("cpu-1", "auto-1"), required=True)
    args = parser.parse_args()
    if not is_apple_silicon() or not device_info():
        parser.error("Run on Apple Silicon with Metal")
    mode = args.trial.split("-")[0]
    os.environ["PORTRAIT_CRAFT_APPLE_BACKEND"] = mode
    os.environ["PORTRAIT_CRAFT_METAL_LUT"] = "0" if mode == "cpu" else "1"
    measure = preview._record
    offload = asyncio.to_thread
    stages = iter(preview.STAGES)
    data = {"scope": "editor_worker_profile", "trial": args.trial, "revision": os.environ.get("GITHUB_SHA"),
            "steps": {}, "completed": False}
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / (args.trial + "-trace.json")

    @contextmanager
    def record(events):
        stage = next(stages)
        rows = data["steps"][stage] = []

        async def measured(function, *args, **kwargs):
            return await offload(trace, function, rows, *args, **kwargs)

        with measure(events), patch.object(asyncio, "to_thread", measured):
            yield
        _write_report(output, data)

    with (
        tempfile.TemporaryDirectory(prefix="pc-editor-") as temp,
        patch.object(preview, "_record", record),
        patch.object(preview, "OUT", OUT),
    ):
        preview._run("pro", args.trial, args.recipe, args.reference, Path(temp))
    if not all(any(w["name"] == "_compute_roi_sync" for w in data["steps"][s]) for s in ("nose", "knit")):
        raise ValueError("Native view was not profiled")
    data["completed"] = True
    _write_report(output, data)


if __name__ == "__main__":
    sys.exit(main())
