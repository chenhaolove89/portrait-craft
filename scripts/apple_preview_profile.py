"""Time the editor's default preview on one Mac, using only the project JPEG and isolated caches."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from apple_export_lab import _TEST_SESSION, LAB, _sha, _starter_recipe
from PIL import Image
from portrait_craft.ai_runtime.apple_check import SLOTS, _write_report, photo_sample
from portrait_craft.ai_runtime.coreml import CPU, is_apple_silicon
from portrait_craft.ai_runtime.mlx_provider import MLX, AppleSession
from portrait_craft.core.metal_lut import device_info, memory_info
from portrait_craft.retouch.foundation_models import FOUNDATION_MODELS

ORDER = ("cpu-1", "auto-1", "auto-2", "cpu-2")
STAGES = ("preview", "exposure", "nose", "knit", "switch", "return")
ZOOMS = {"nose": (0.35, 0.35, 1275, 1950), "knit": (0.78, 0.76, 2995, 4410)}
OUT = LAB / "reports/preview-profile"


def _foundation_hashes(client) -> dict[str, str]:
    """Verify the files resolved by this engine, including resources inside a running onefile app."""
    entries = client.get("/models/foundation").raise_for_status().json()["models"]
    expected = {spec.filename: spec for spec in FOUNDATION_MODELS}
    if len(entries) != len(expected) or {entry["filename"] for entry in entries} != expected.keys():
        raise ValueError("Unexpected foundation model inventory")
    hashes = {}
    for entry in entries:
        spec = expected[entry["filename"]]
        if not entry["installed"] or not entry["local_path"]:
            raise ValueError(f"Missing foundation model: {spec.filename}")
        file = Path(entry["local_path"])
        if file.name != spec.filename or not file.is_file() or file.stat().st_size != spec.size_bytes:
            raise ValueError(f"Unexpected foundation file: {spec.filename}")
        hashes[spec.filename] = _sha(file)
        if hashes[spec.filename] != spec.sha256:
            raise ValueError(f"Unexpected foundation weights: {spec.filename}")
    return hashes


@contextmanager
def _record(events: list):
    """Measure non-overlapping ORT methods, not kernel time. Discard inputs and full paths."""
    import onnxruntime as ort
    from portrait_craft.ai_runtime import apple_precision

    local = threading.local()
    create, run = ort.InferenceSession.__init__, ort.InferenceSession.run
    load, prepare = AppleSession._load, apple_precision._prepare_graph

    def append(start, model, action, provider):
        events.append({"model": model, "action": action, "provider": provider,
                       "ms": round((time.perf_counter() - start) * 1000, 3)})

    def loading(session, path, *args, **kwargs):
        # MLX builds its private working graph and ORT session on this same worker.
        local.name = path.name
        try:
            return load(session, path, *args, **kwargs)
        finally:
            del local.name

    def preparing(source, *args, **kwargs):
        start = time.perf_counter()
        result = prepare(source, *args, **kwargs)
        append(start, source.name, "prepare", MLX)
        return result

    def creating(session, path_or_bytes, *args, **kwargs):
        name = Path(path_or_bytes).name if isinstance(path_or_bytes, (str, Path)) else "embedded"
        start = time.perf_counter()
        create(session, path_or_bytes, *args, **kwargs)
        session._pc_probe_name = getattr(local, "name", name)
        append(start, session._pc_probe_name, "open", session.get_providers()[0])

    def running(session, *args, **kwargs):
        start = time.perf_counter()
        values = run(session, *args, **kwargs)
        append(start, getattr(session, "_pc_probe_name", "resident"), "run", session.get_providers()[0])
        return values

    with (
        patch.object(AppleSession, "_load", loading),
        patch.object(apple_precision, "_prepare_graph", preparing),
        patch.object(ort.InferenceSession, "__init__", creating),
        patch.object(ort.InferenceSession, "run", running),
    ):
        yield


def _check_frame(response: dict, stage: str, frame: Image.Image) -> None:
    second = stage == "switch"
    expected = (720, 960) if second else (960, 1440)
    box = None
    if stage in ZOOMS:
        expected = (750, 900)
        box = [*ZOOMS[stage][2:], *expected]
    if (
        response["source_size"] != ([720, 960] if second else [4000, 6000])
        or response["full_resolution_roi"] is not (box is not None) or response["roi_box"] != box
        or response["faces"] < 1 or frame.size != expected or np.ptp(np.asarray(frame)) < 64
    ):
        raise ValueError(f"Incorrect {stage} output")


def _sequence(client, folder: Path, recipe: dict, report: dict, output: Path, reference: Path) -> None:
    first = folder / "人像.jpg"
    Image.fromarray(photo_sample()).save(first, quality=95, subsampling=0)
    second = folder / "另一张.jpg"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "apps/mobile/public/assets/sample-portrait.jpg", second)
    report["inputs"] = [_sha(first), _sha(second)]
    for stage in STAGES:
        recipe["adjustments"]["color"]["exposure"] = 0.0 if stage == "preview" else 0.25
        payload = {**recipe, "input_path": str(second if stage == "switch" else first)}
        if stage in ZOOMS:
            x, y, *_ = ZOOMS[stage]
            payload.update(full_resolution_roi=True, crop_rect={"x": x, "y": y, "width": 0.125, "height": 0.10})
        route = "/edit/preview?delivery=url" + ("&include_semantic_mask=false" if stage == "exposure" else "")
        calls = []
        with _record(calls):
            start = time.perf_counter()
            response = client.post(route, json=payload)
            elapsed = round((time.perf_counter() - start) * 1000, 3)
        response.raise_for_status()
        body = response.json()
        if not body["after"].startswith("/api/preview/frame/"):
            raise ValueError("Missing frame URL")
        frame = client.get(body["after"])
        frame.raise_for_status()
        with Image.open(io.BytesIO(frame.content)) as image:
            rgb = image.convert("RGB")
        _check_frame(body, stage, rgb)
        pool = client.get("/system/acceleration").json()["pool"]
        if pool["oom_events"] or pool["last_fallback_reason"]:
            raise ValueError("Unexpected fallback or OOM")
        original = reference / f"{stage}.png"
        if report["trial"] == ORDER[0]:
            with original.open("xb") as stream:
                rgb.save(stream, format="PNG")
        with Image.open(original) as control:
            delta = np.abs(np.asarray(control, np.float32) - np.asarray(rgb, np.float32))
        row = {
            "stage": stage, "ms": elapsed, "calls": calls, "footprint_mb": memory_info(),
            "decoded_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "cpu_mae": float(delta.mean()), "cpu_p99": float(np.percentile(delta, 99)),
            "cpu_max": float(delta.max()), "mean_rgb": float(np.asarray(rgb).mean()),
        }
        report["steps"].append(row)
        _write_report(output, report)
        print(report["tier"], report["trial"], stage, elapsed, "ms", len(calls), "ORT events", flush=True)
    if report["inputs"] != [_sha(first), _sha(second)]:
        raise ValueError("Source image changed")


def _check_trial(row: dict) -> None:
    steps = row["steps"]
    if [s["stage"] for s in steps] != list(STAGES) or any(s["ms"] <= 0 for s in steps):
        raise ValueError("Incomplete profile")
    if steps[1]["mean_rgb"] - steps[0]["mean_rgb"] < 1 or steps[1]["decoded_rgb_sha256"] != steps[-1]["decoded_rgb_sha256"]:
        raise ValueError("Exposure not applied or changed on return")
    expected = CPU if row["trial"].startswith("cpu") else MLX
    matte = row["matte"]
    reuse = row["trial"].startswith("auto-reuse-")
    if reuse and any(c["model"] == matte for c in steps[2]["calls"]):
        raise ValueError("Native view did not reuse the prediction")
    for stage in ([steps[0], steps[4]] if reuse else [steps[0], steps[2], steps[4]]):
        if not any(c["action"] == "run" and c["model"] == matte and c["provider"] == expected for c in stage["calls"]):
            raise ValueError(f"Missing {expected} matte call at {stage['stage']}")
    if expected == CPU and any(c["provider"] != CPU for s in steps for c in s["calls"]):
        raise ValueError("Unexpected provider in CPU control")
    if any(s["cpu_mae"] > 5 for s in steps):
        raise ValueError("Preview differs from the CPU control")


def _run(tier: str, trial: str, recipe_path: Path, reference: Path, folder: Path) -> None:
    from fastapi.testclient import TestClient
    from portrait_craft.ai_runtime.manager import ModelManager
    from portrait_craft.api.app import create_app
    from portrait_craft.compute.local_provider import LocalComputeProvider
    from portrait_craft.runtime import create_container

    models = folder / "models"
    models.mkdir()
    for f in (LAB / "models").glob("*/*.onnx"):
        dest = models / f.parent.name / f.name
        dest.parent.mkdir(exist_ok=True)
        try:
            os.link(f, dest)
        except OSError:
            shutil.copyfile(f, dest)
    manager = ModelManager(models_dir=models, cache_dir=folder / "cache", strict_commercial_edition=False)
    local = LocalComputeProvider(model_manager=manager, strict_commercial_edition=False)
    bundle = create_container(
        data_dir=folder / "app", read_roots=[folder], write_roots=[folder], local_compute=local,
        edition="personal", server_mode="all-in-one",
    )
    report = {
        "scope": "source_preview", "trial": trial, "tier": tier, "platform": platform.platform(),
        "revision": os.environ.get("GITHUB_SHA"), "recipe_sha256": _sha(recipe_path), "steps": [], "completed": False,
    }
    output = OUT / f"{tier}-{trial}.json"
    app = create_app(bundle, review_admin_token=_TEST_SESSION, require_admin_token=True)
    with TestClient(app, headers={"X-Review-Admin-Token": _TEST_SESSION}, client=("127.0.0.1", 50000)) as client:
        state = client.post("/system/acceleration", json={
            "tier_override": tier, "execution_mode": "serial", "model_preference": "quality",
        })
        state.raise_for_status()
        config = state.json()
        targets = manager.recommended_models_for_tier()
        if config["hardware"]["effective_tier"] != tier or any(
            not manager.verify_model(targets[s])["verified"] or config["slots"][s]["active_model_id"] != targets[s]
            for s in SLOTS
        ):
            raise ValueError("Missing or incorrect model pack")
        report.update(
            chip=config["hardware"]["gpu"]["name"], ram_mb=config["hardware"]["ram_total_mb"],
            models={s: targets[s] for s in SLOTS}, matte=manager.catalog.get(targets["matte"]).filename,
            foundation=_foundation_hashes(client),
        )
        _sequence(client, folder, _starter_recipe(recipe_path), report, output, reference)
        _check_trial(report)
    report["completed"] = True
    _write_report(output, report)


def _compare(rows: list) -> dict:
    if [r["trial"] for r in rows] != list(ORDER) or not all(r["completed"] for r in rows):
        raise ValueError("Expected four complete profiles in CPU, auto, auto, CPU order")
    for r in rows:
        if any(r[k] != rows[0][k] for k in (
            "tier", "platform", "revision", "recipe_sha256", "chip", "ram_mb", "models", "inputs", "foundation",
        )):
            raise ValueError("Different hardware, weights, recipe or input")
        _check_trial(r)
    out = {}
    for group in zip(*(r["steps"] for r in rows), strict=True):
        if any(group[i]["decoded_rgb_sha256"] != group[j]["decoded_rgb_sha256"] for i, j in [(0, 3), (1, 2)]):
            raise ValueError("Output changed between equal trials")
        out[group[0]["stage"]] = [s["ms"] for s in group]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True, choices=("pro", "ultra"))
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--trial", choices=ORDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not is_apple_silicon() or not device_info():
        parser.error("Use a native Apple Silicon host with Metal")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.trial:
        with tempfile.TemporaryDirectory(prefix="pc-editor-") as tmp:
            _run(args.tier, args.trial, args.recipe, Path(os.environ["PC_REFERENCE"]), Path(tmp))
        return
    with tempfile.TemporaryDirectory(prefix="pc-compare-") as temp:
        rows = []
        for trial in ORDER:
            mode = trial.split("-")[0]
            env = {**os.environ, "PC_REFERENCE": temp, "PORTRAIT_CRAFT_APPLE_BACKEND": mode,
                   "PORTRAIT_CRAFT_METAL_LUT": "0" if mode == "cpu" else "1"}
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--trial", trial], check=True, env=env)
            rows.append(json.loads((OUT / f"{args.tier}-{trial}.json").read_text(encoding="utf8")))
        _write_report(OUT / f"{args.tier}-comparison.json", _compare(rows))


if __name__ == "__main__":
    main()
