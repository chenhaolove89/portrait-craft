"""Run the same 24 MP photo in two clean source checkouts on one Apple Silicon host.

Run A, B, B, A in fresh processes. Use the same catalog weights, tile edge and
allocator cap throughout a comparison. Only write numerical results to CI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

LAB = Path(__file__).resolve().parents[1] / "backend/build/apple-lab"
# Tier, edge, grid count, fixed MLX free-buffer budget. No change to reported hardware.
CASES = {
    "ultra-256": ("ultra", 256, 486, 128),
    "ultra-512": ("ultra", 512, 117, 512),
    "pro-384": ("pro", 384, 204, 512),
    "ultra-512-small-cache": ("ultra", 512, 117, 128),
}
ORDER = ("a1", "b1", "b2", "a2")


def _git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def _measurement(source: Path, trial: str, case: str, work: Path) -> dict:
    # Each worker must import its own code, not a module left on the driver's path.
    code = source / "backend/src"
    sys.path[:0] = [str(code), str(source / "scripts")]
    import apple_inference_lab as lab
    from portrait_craft.ai_runtime import apple_check, mlx_provider, vision

    if any(not Path(m.__file__).resolve().is_relative_to(code) for m in (apple_check, mlx_provider, vision)):
        raise ValueError("Wrong engine source")
    if Path(lab.__file__).resolve() != source / "scripts/apple_inference_lab.py":
        raise ValueError("Wrong measurement source")
    if not lab.is_apple_silicon() or not lab.device_info() or os.getenv("PORTRAIT_CRAFT_APPLE_BACKEND", "auto") != "auto":
        raise ValueError("Expected Apple Silicon and the automatic provider")
    _git(source, "diff", "--exit-code", "--quiet", "HEAD", "--", "backend/src", "scripts", "apps/mobile/public/assets")
    revision = _git(source, "rev-parse", "HEAD")
    tier, edge, grid, cache = CASES[case]
    timings = []
    target = lab.target_photo
    evaluate = apple_check.exercise
    extra = {}

    def record(suite, selected, filename, events):
        cached = []

        def exercise(model, image, slot, *, portrait):
            value = evaluate(model, image, slot, portrait=portrait)
            if events:
                extra["input_sha256"] = hashlib.sha256(image).hexdigest()
                for item in events:
                    if item["shapes"] != [[1, 3, edge, edge]] or item.get("precision_fallback"):
                        raise ValueError("Unexpected tile or fallback")
                    timings.append(item["elapsed_ms"])
            else:
                cached.append(value)
            return value

        with patch.object(apple_check, "exercise", exercise):
            result = target(suite, selected, filename, events)
        # The existing photograph check has already verified the cache hit byte for byte.
        # Save the cached array outside the timed sections and never upload it.
        saved, = cached
        if saved.shape != (6000, 4000, 3) or saved.dtype != np.float32 or len(timings) != result["calls"]:
            raise ValueError("Incomplete photo, cache check or inference trace")
        np.save(work / f"{trial}.npy", saved, allow_pickle=False)
        extra["output_sha256"] = hashlib.sha256(np.ascontiguousarray(saved)).hexdigest()
        return result

    with (
        patch.object(lab, "LAB", LAB),
        patch.dict(lab.TILES, {tier: (edge, grid)}),
        patch.object(lab, "target_photo", record),
        patch.object(mlx_provider, "_tile_cache_mb", return_value=cache),
    ):
        report = lab.run_trial(tier, "tiles", trial, work)
    report["build"]["workflow_revision"] = report["build"]["revision"]
    report["build"]["revision"] = revision
    report.update(
        **extra, scope="source_photo_comparison", first_ms=timings[0],
        warm_median_ms=statistics.median(timings[1:]),
        warm_p95_ms=round(float(np.percentile(timings[1:], 95)), 2), inference_ms=round(sum(timings), 2),
    )
    return report


def _validate(rows: list[dict], case: str, a: str, b: str) -> None:
    tier, edge, grid, cache = CASES[case]
    if a == b or tuple(r["trial"] for r in rows) != ORDER:
        raise ValueError("Expected two distinct revisions in ABBA order")
    for row in rows:
        if any(row[k] != rows[0][k] for k in ("model", "input_sha256", "chip", "ram_mb", "platform", "hardware_model")):
            raise ValueError("Inconsistent model, photo or device")
        candidate = row["trial"].startswith("b")
        photo = row["photo"]
        if (
            row["build"]["revision"] != (b if candidate else a) or row["tier"] != tier or row["device_check_passed"]
            or row["mlx_cache_bytes"] != cache << 20 or (cache == 512 and not row.get("cache_reset"))
            or not photo["cache_equal"] or photo["input_shapes"] != [[1, 3, edge, edge]]
            or photo["calls"] < grid or photo["calls"] != rows[0]["photo"]["calls"]
            or not photo["first_kernel_calls"].get("MLXExecutionProvider") or photo["total_ms"] <= 0
        ):
            raise ValueError("Inconsistent build, tile, cache or Metal execution")
        # The reference revision predates tile precision metadata.
        expected = ("block" if tier == "ultra" else "fp16") if candidate else "fp32"
        if photo.get("tile_precision", "fp32") != expected:
            raise ValueError("Wrong precision for this revision")
    for left, right in ((0, 3), (1, 2)):
        if rows[left]["output_sha256"] != rows[right]["output_sha256"]:
            raise ValueError("Repeated run of same revision produced different pixels")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--trial", choices=ORDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    a, b = (p.resolve(strict=True) for p in (args.baseline, args.candidate))
    output = LAB / "reports/photos" / args.case
    if args.trial:
        raw = _measurement(a if args.trial.startswith("a") else b, args.trial, args.case, Path(os.environ["PC_PHOTO_DIR"]))
        (output / f"{args.trial}.json").write_text(json.dumps(raw, indent=2, allow_nan=False), encoding="utf8")
        print(json.dumps(raw, indent=2))
        return

    from portrait_craft.ai_runtime.apple_metrics import compare_output

    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="pc-full-photo-") as directory:
        work = Path(directory)
        rows = []
        for name in ORDER:
            subprocess.run(
                [sys.executable, __file__, "--case", args.case, "--baseline", a, "--candidate", b, "--trial", name],
                env={**os.environ, "PC_PHOTO_DIR": directory}, check=True, timeout=3000,
            )
            rows.append(json.loads((output / f"{name}.json").read_text(encoding="utf8")))
        _validate(rows, args.case, _git(a, "rev-parse", "HEAD"), _git(b, "rev-parse", "HEAD"))
        reference, candidate = (np.load(work / f"{t}.npy", mmap_mode="r", allow_pickle=False) for t in ("a1", "b1"))
        metrics = compare_output("restore", candidate, reference)
        print("24 MP full-image comparison:", metrics)
        del reference, candidate
        (output / "comparison.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8")
        if not metrics["passed"]:
            raise SystemExit("Inspect the full-resolution differences before using these results")


if __name__ == "__main__":
    main()
