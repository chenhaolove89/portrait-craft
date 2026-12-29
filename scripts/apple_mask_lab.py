"""ABBA on an Apple runner. Compare every intermediate mask and the six editor frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import apple_preview_profile as preview
import cv2
import numpy as np
from portrait_craft.ai_runtime.apple_check import _write_report
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.core.metal_lut import device_info
from portrait_craft.retouch import mask_ops

OUT = preview.OUT.with_name("editor-masks")
ORDER = ("auto-control-1", "auto-local-1", "auto-local-2", "auto-control-2")


def _border(outside, candidates, radius):
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return candidates & (cv2.dilate(outside.astype(np.uint8), kernel) != 0)


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _observe(name, fn, rows):
    def call(*args):
        begin = time.perf_counter()
        value = fn(*args)
        ms = (time.perf_counter() - begin) * 1000
        digest = hashlib.sha256(np.ascontiguousarray(value)).hexdigest()
        rows.append({
            "op": name, "shape": list(value.shape), "dtype": str(value.dtype), "sha256": digest, "ms": round(ms, 4),
        })
        return value

    return call


def _run(tier: str, trial: str, recipe_path: Path, reference: Path):
    monitor = preview._record
    by_stage = {}
    stages = iter(preview.STAGES)
    control = "control" in trial

    @contextmanager
    def measure(events):
        rows = by_stage[next(stages)] = []
        filters = {
            "touches_border": _border if control else mask_ops.touches_border,
            "blur": _blur if control else mask_ops.blur,
            "dilate": cv2.dilate if control else mask_ops.dilate,
        }
        with (
            monitor(events),
            patch.multiple(mask_ops, **{op: _observe(op, fn, rows) for op, fn in filters.items()}),
        ):
            yield

    with (
        tempfile.TemporaryDirectory(prefix="pc-masks-") as tmp,
        patch.object(preview, "ORDER", ORDER),
        patch.object(preview, "OUT", OUT),
        patch.object(preview, "_record", measure),
    ):
        preview._run(tier, trial, recipe_path, reference, Path(tmp))
    target = OUT / f"{tier}-{trial}.json"
    report = json.loads(target.read_text(encoding="utf8"))
    for step in report["steps"]:
        step["masks"] = by_stage[step["stage"]]
    report["scope"] = "editor_mask_experiment"
    _write_report(target, report)


def _compare(rows: list[dict]) -> dict:
    with patch.object(preview, "ORDER", ORDER):
        requests = preview._compare(rows)
    result = {}
    for group in zip(*(x["steps"] for x in rows), strict=True):
        stage = group[0]["stage"]
        if len({s["decoded_rgb_sha256"] for s in group}) != 1:
            raise ValueError(f"Different edited frame: {stage}")
        sequences = [[{k: v for k, v in m.items() if k != "ms"} for m in s["masks"]] for s in group]
        if not all(arr == sequences[0] for arr in sequences):
            raise ValueError(f"Intermediate mask changed: {stage}")
        ops = sorted({m["op"] for m in group[0]["masks"]})
        if stage == "nose" and ops != ["blur", "dilate", "touches_border"]:
            raise ValueError("Missing measured boundary operation")
        result[stage] = {
            "requests_ms": requests[stage],
            "operations_ms": {
                op: [sum(m["ms"] for m in s["masks"] if m["op"] == op) for s in group] for op in ops
            },
            "peak_mb": [s["footprint_mb"][2] for s in group],
            "masks": len(sequences[0]),
            "exact": True,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--tier", choices=("pro", "ultra"), required=True)
    parser.add_argument("--trial", choices=ORDER)
    args = parser.parse_args()
    if not is_apple_silicon() or not device_info():
        parser.error("Requires native Apple Silicon and Metal")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.trial:
        _run(args.tier, args.trial, args.recipe, Path(os.environ["PC_REFERENCE"]))
        return
    with tempfile.TemporaryDirectory(prefix="pc-mask-reference-") as folder:
        rows = []
        for trial in ORDER:
            env = {**os.environ, "PC_REFERENCE": folder, "PORTRAIT_CRAFT_APPLE_BACKEND": "auto",
                   "PORTRAIT_CRAFT_METAL_LUT": "1"}
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--trial", trial], check=True, env=env)
            rows.append(json.loads((OUT / f"{args.tier}-{trial}.json").read_text(encoding="utf8")))
        _write_report(OUT / f"{args.tier}-comparison.json", _compare(rows))


if __name__ == "__main__":
    main()
