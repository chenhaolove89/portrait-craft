"""Measure fit-to-native matte sharing and check the real 24 MP export on one Apple host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import apple_preview_profile as profile
import cv2
import numpy as np
from apple_export_lab import _rgb_sha, _sha
from PIL import Image
from portrait_craft.ai_runtime.apple_check import _write_report
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.mlx_provider import AppleSession
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.metal_lut import device_info, memory_info

ORDER = ("auto-original-1", "auto-reuse-1", "auto-reuse-2", "auto-original-2")
OUT = profile.OUT.with_name("matte-reuse")


@contextmanager
def _measure_views(timings):
    """Inclusive times of nested operations. These must not be added together."""
    from portrait_craft.ai_runtime import vision
    from portrait_craft.compute.local_provider import LocalComputeProvider
    from portrait_craft.core import pipeline_roi
    from portrait_craft.retouch.engine import LocalRetouchEngine

    active = None
    previous = profile._record

    @contextmanager
    def stage(events):
        nonlocal active
        active = {}
        timings.append(active)
        try:
            with previous(events):
                yield
        finally:
            active = None

    def wrap(fn, name):
        def measured(*args, **kwargs):
            record = active
            if record is None:
                return fn(*args, **kwargs)
            start = time.perf_counter()
            value = fn(*args, **kwargs)
            row = {"ms": round((time.perf_counter() - start) * 1000, 3)}
            if name == "_build_face_parsing_maps":
                row["shape"] = list(args[0].shape[:2])
                row["peak_mb"] = memory_info()[2]
                row["masks"] = {
                    key.name: hashlib.sha256(np.ascontiguousarray(getattr(value, key.name))).hexdigest()
                    for key in fields(value) if isinstance(getattr(value, key.name), np.ndarray)
                }
            record.setdefault(name, []).append(row)
            return value

        return measured

    with ExitStack() as stack:
        stack.enter_context(patch.object(profile, "_record", stage))
        for owner, name in (
            (LocalComputeProvider, "retouch_precision"),
            (LocalComputeProvider, "_skin_layers"),
            (LocalRetouchEngine, "retouch"),
            (HeavyAIVisionSuite, "predict_face_parsing_for_crop"),
            (vision, "_build_face_parsing_maps"),
            (pipeline_roi, "build_grade_skin_matte"),
        ):
            stack.enter_context(patch.object(owner, name, wrap(getattr(owner, name), name)))
        yield


def _export(client, folder, recipe, report):
    source, target = folder / "input", folder / "result"
    source.mkdir()
    target.mkdir()
    photo = source / "人像.jpg"
    shutil.copyfile(folder / photo.name, photo)
    start = time.monotonic()
    job = client.post("/jobs", json={
        "input_dir": str(source), "output_dir": str(target), "create_psd": False, "create_proof": False,
        "export_format": "jpg", "export_quality": 95, **recipe,
    }).raise_for_status().json()
    while time.monotonic() - start < 2400:
        status = client.get("/jobs/" + job["job_id"]).raise_for_status().json()
        if status["status"] == "completed":
            break
        if status["status"] in {"cancelled", "failed", "partial_failed"}:
            raise ValueError("Export job failed")
        time.sleep(1)
    else:
        raise TimeoutError("Export did not complete")
    duration = round(time.monotonic() - start, 3)
    result, = status["results"]
    path = Path(result["output_export_path"]).resolve(strict=True)
    if not path.is_relative_to(target.resolve()) or result["warnings"] or _sha(photo) != report["inputs"][0]:
        raise ValueError("Invalid file or export warning")
    pool = client.get("/system/acceleration").raise_for_status().json()["pool"]
    if pool["oom_events"] or pool["last_fallback_reason"]:
        raise ValueError("Unexpected fallback or OOM on export")
    with Image.open(path) as frame:
        if frame.format != "JPEG" or frame.size != (4000, 6000):
            raise ValueError("Invalid 24 MP export")
        digest = _rgb_sha(frame)
        smaller = frame.convert("RGB").resize((960, 1440), Image.Resampling.LANCZOS)
    return {"decoded_rgb_sha256": digest, "seconds": duration, "size": [4000, 6000],
            "peak_mb": memory_info()[2], "bytes": path.stat().st_size}, smaller


def _run(tier, trial, recipe, reference):
    sequence = profile._sequence
    run = AppleSession.run
    predict = HeavyAIVisionSuite.predict_matte
    check = profile._check_frame
    reuse = "reuse" in trial
    records = []
    frames = {}
    tensors = []
    prior = None

    def inference(session, names, feeds):
        if session._path.name.startswith("birefnet"):
            tensor, = feeds.values()
            tensors.append(hashlib.sha256(np.ascontiguousarray(tensor)).hexdigest())
        return run(session, names, feeds)

    def capture(suite, image, **kwargs):
        nonlocal prior
        start = len(tensors)
        result = predict(suite, image, **kwargs)
        mask, model = result
        row = {
            "shape": list(mask.shape), "model": model, "native_input": kwargs.get("matte_source") is not None,
            "inputs": tensors[start:], "output": hashlib.sha256(np.ascontiguousarray(mask)).hexdigest(),
        }
        if mask.shape == (1440, 960):
            prior = mask.copy()
        if mask.shape == (6000, 4000) and prior is not None:
            target = cv2.resize(mask, (960, 1440), interpolation=cv2.INTER_AREA)
            delta = np.abs(prior - target)
            boundary = (target > 0.02) & (target < 0.98)
            row.update(fit_mae=float(delta.mean()), fit_p99=float(np.percentile(delta, 99)),
                       edge_mae=float(delta[boundary].mean()), boundary=int(boundary.sum()))
        records.append(row)
        return result

    def frame(response, stage, image):
        check(response, stage, image)
        if stage == "exposure":
            frames[stage] = image.copy()

    def execute(client, folder, config, report, output, reference):
        report.update(scope="native_matte_reuse", masks=records)
        timings = []
        with _measure_views(timings):
            sequence(client, folder, config, report, output, reference)
        report["timings"] = dict(zip(profile.STAGES, timings, strict=True))
        report["export"], smaller = _export(client, folder, config, report)
        delta = np.abs(np.asarray(smaller, np.float32) - np.asarray(frames["exposure"], np.float32))
        report["export"].update(fit_mae=float(delta.mean()), fit_p99=float(np.percentile(delta, 99)))
        _write_report(output, report)
        if trial.endswith("-1"):
            frames["exposure"].save(OUT / f"{tier}-{trial}-fit.png")
            if not reuse:
                smaller.save(OUT / f"{tier}-export.png")

    with (
        tempfile.TemporaryDirectory(prefix="pc-native-") as tmp,
        patch.object(profile, "ORDER", ORDER), patch.object(profile, "OUT", OUT),
        patch.object(profile, "_sequence", execute), patch.object(profile, "_check_frame", frame),
        patch.object(AppleSession, "run", inference), patch.object(HeavyAIVisionSuite, "predict_matte", capture),
        nullcontext() if reuse else patch("portrait_craft.core.pipeline.make_source", return_value=None),
        nullcontext() if reuse else patch("portrait_craft.compute.local_provider.is_apple_silicon", return_value=False),
        nullcontext() if reuse else patch("portrait_craft.ai_runtime.vision.is_apple_silicon", return_value=False),
    ):
        profile._run(tier, trial, recipe, reference, Path(tmp))


def _compare(rows):
    with patch.object(profile, "ORDER", ORDER):
        requests = profile._compare(rows)
    for idx in (2, 3, 4):
        if len({r["steps"][idx]["decoded_rgb_sha256"] for r in rows}) != 1:
            raise ValueError("Native or unrelated frame changed")
    if any("timings" in r for r in rows):
        if not all("timings" in r for r in rows):
            raise ValueError("Incomplete timing data")
        faces = [r["timings"]["nose"]["_build_face_parsing_maps"] for r in rows]
        if any(len(group) != 1 or len(group[0]["masks"]) != 16 for group in faces):
            raise ValueError("Missing original-size face masks")
        first = faces[0][0]
        if (np.prod(first["shape"]) < 1024 * 1024 or any(
            row[0]["shape"] != first["shape"] or row[0]["masks"] != first["masks"] for row in faces
        )):
            raise ValueError("Full-resolution face masks changed")
        if any(bool(r["timings"]["knit"].get("_build_face_parsing_maps")) == ("reuse" in r["trial"]) for r in rows):
            raise ValueError("Unexpected face reconstruction while panning")
    if len({r["export"]["decoded_rgb_sha256"] for r in rows}) != 1:
        raise ValueError("Native export changed")
    masks = []
    for row in rows:
        fit = next(m for m in row["masks"] if m["shape"] == [1440, 960])
        native = next(m for m in row["masks"] if m["shape"] == [6000, 4000])
        reuse = "reuse" in row["trial"]
        if (fit["native_input"] != reuse or len(fit["inputs"]) != 1
                or len(native["inputs"]) != int(not reuse) or native["boundary"] <= 0
                or any(m["model"] != row["models"]["matte"] for m in row["masks"])):
            raise ValueError("Unexpected native model route")
        masks.append(native)
        if (fit if reuse else native)["inputs"] != masks[0]["inputs"]:
            raise ValueError("The MLX tensor does not match the original-size reference")
    if len({x["output"] for x in masks}) != 1:
        raise ValueError("Full-resolution mask changed")
    return {
        "requests_ms": requests, "export_seconds": [r["export"]["seconds"] for r in rows],
        "peak_mb": [r["export"]["peak_mb"] for r in rows],
        "view_mae": [r["export"]["fit_mae"] for r in rows],
        "view_p99": [r["export"]["fit_p99"] for r in rows],
        "mask_mae": [m["fit_mae"] for m in masks], "edge_mae": [m["edge_mae"] for m in masks],
        "native_mask": masks[0]["output"], "export": rows[0]["export"]["decoded_rgb_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=["pro", "ultra"], required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--trial", choices=ORDER)
    args = parser.parse_args()
    if not is_apple_silicon() or not device_info():
        parser.error("Apple Silicon and Metal required")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.trial:
        _run(args.tier, args.trial, args.recipe, Path(os.environ["PC_REFERENCE"]))
        return
    with tempfile.TemporaryDirectory(prefix="pc-native-reference-") as folder:
        rows = []
        for trial in ORDER:
            env = {**os.environ, "PC_REFERENCE": folder, "PORTRAIT_CRAFT_APPLE_BACKEND": "auto",
                   "PORTRAIT_CRAFT_METAL_LUT": "1"}
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--trial", trial], check=True, env=env)
            rows.append(json.loads((OUT / f"{args.tier}-{trial}.json").read_text(encoding="utf8")))
        _write_report(OUT / f"{args.tier}-comparison.json", _compare(rows))


if __name__ == "__main__":
    main()
