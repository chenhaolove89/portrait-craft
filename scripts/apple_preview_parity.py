"""Compare a copied DMG engine and the same source tree over identical preview HTTP requests."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import socket
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import httpx
import numpy as np
from apple_export_lab import _TEST_SESSION, LAB, _sha, _starter_recipe, launched, run
from apple_preview_profile import STAGES, ZOOMS, _check_frame
from PIL import Image
from portrait_craft.ai_runtime.apple_check import SLOTS, _write_report, photo_sample
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager

OUT = LAB / "reports/sidecars"


def _fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _frame(client, route: str) -> np.ndarray:
    if not route.startswith("/api/preview/frame/"):
        raise ValueError("Unexpected frame")
    response = client.get(route)
    response.raise_for_status()
    with Image.open(io.BytesIO(response.content)) as frame:
        return np.asarray(frame.convert("RGB"))


def _difference(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("Expected equal RGB frames")
    delta = np.abs(a.astype(np.float32) - b)
    p99, p999 = np.percentile(delta, [99, 99.9])
    mask = np.any(delta > 0, axis=2)
    return {
        "mae": float(delta.mean(dtype=np.float64)), "p99": float(p99), "p999": float(p999),
        "max": float(delta.max()), "max_15px_mean": float(cv2.blur(delta, (15, 15)).max()),
        "fraction_pixels_changed": float(mask.mean()), "fraction_channels_over_3": float((delta > 3).mean()),
    }


def _maps(folder: Path) -> dict:
    """Fingerprint array payloads without reading or identifying any user files."""
    result = {}
    for entry in sorted((folder / "cache/maps").glob("*.npz")):
        with zipfile.ZipFile(entry) as z:
            result[entry.stem] = {i.filename: [i.CRC, i.file_size] for i in z.infolist()}
    return result


def _render(client: httpx.Client, source: Path, other: Path, recipe: dict, mode: str, folder: Path, result: dict):
    for stage in STAGES:
        payload = {**recipe, "input_path": str(other if stage == "switch" else source)}
        payload["adjustments"]["color"]["exposure"] = 0.0 if stage == "preview" else 0.25
        if stage in ZOOMS:
            x, y, *_ = ZOOMS[stage]
            payload.update(full_resolution_roi=True, crop_rect={"x": x, "y": y, "width": 0.125, "height": 0.10})
        route = "/edit/preview?delivery=url" + ("&include_semantic_mask=false" if stage == "exposure" else "")
        response = client.post(route, json=payload)
        response.raise_for_status()
        body = response.json()
        pre = _frame(client, body["before"])
        after = _frame(client, body["after"])
        _check_frame(body, stage, Image.fromarray(after))
        pool = client.get("/system/acceleration").raise_for_status().json()["pool"]
        if pool["oom_events"] or pool["last_fallback_reason"]:
            raise ValueError("Unexpected OOM or fallback")
        result["stages"][stage] = {
            "before": hashlib.sha256(pre).hexdigest(), "after": hashlib.sha256(after).hexdigest(),
            "faces": body["faces"], "bodies": body["bodies"], "regions": _fingerprint(body["face_regions"]),
            "diagnostics": _fingerprint(body["face_diagnostics"]), "histogram": _fingerprint(body["histogram_rgb"]),
        }
        Image.fromarray(after).save(folder / f"{mode}-{stage}.png")
        print(mode, stage, result["stages"][stage]["after"], flush=True)
    if result["stages"]["return"]["after"] != result["stages"]["exposure"]["after"]:
        raise ValueError("Edited preview changed on return")


def _trial(work: Path, engine: Path, mode: str, tier: str, recipe: Path, frames: Path) -> dict:
    models = work / "models"
    models.mkdir()
    for src in (LAB / "models").glob("*/*.onnx"):
        dst = models / src.parent.name / src.name
        dst.parent.mkdir(exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
    source, other = work / "样片.jpg", work / "切换 编辑.jpg"
    Image.fromarray(photo_sample()).save(source, quality=95, subsampling=0)
    shutil.copyfile(LAB.parents[2] / "apps/mobile/public/assets/sample-portrait.jpg", other)
    data = work / "data"
    entry = [engine] if mode == "bundle" else [Path(sys.executable), "-m", "portrait_craft.sidecar_main"]
    env = {
        **os.environ, "PORTRAIT_CRAFT_MODELS_DIR": str(models), "PORTRAIT_CRAFT_DATA_DIR": str(data),
        "PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN": "1", "PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN": _TEST_SESSION,
        "PORTRAIT_CRAFT_APPLE_BACKEND": "auto", "PORTRAIT_CRAFT_METAL_LUT": "1",
    }
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    result = {"sources": [_sha(source), _sha(other)], "stages": {}}
    with (
        launched([*entry, "--port", str(port), "--data-dir", data], port, work / "local.log",
                 env=env, show_log=False) as health,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"X-Review-Admin-Token": _TEST_SESSION},
                     timeout=1450, trust_env=False) as client,
    ):
        local = health["compute"]["local"]
        result["runtime"] = {k: local[k] for k in (
            "mediapipe_version", "opencv_version", "guided_filter", "face_landmarks", "body_pose_model",
            "subject_segmentation", "clothing_segmentation",
        )}
        result["foundation"] = {item["filename"]: item["installed"] for item in
                                client.get("/models/foundation").raise_for_status().json()["models"]}
        state = client.post("/system/acceleration", json={
            "tier_override": tier, "execution_mode": "serial", "model_preference": "quality",
        }).raise_for_status().json()
        result["models"] = {slot: state["slots"][slot]["active_model_id"] for slot in SLOTS}
        result["chip"] = state["hardware"]["gpu"]["name"]
        result["ram_mb"] = state["hardware"]["ram_total_mb"]
        _render(client, source, other, _starter_recipe(recipe), mode, frames, result)
    if result["sources"] != [_sha(source), _sha(other)]:
        raise ValueError("Editor changed the input")
    result["cache"] = _maps(work)
    return result


def _assess(bundle: dict, source: dict, frames: Path, tier: str) -> dict:
    if any(bundle[k] != source[k] for k in ("models", "sources", "chip", "ram_mb")):
        raise ValueError("Inputs, model pack or hardware changed")
    controls = {k: bundle[k] == source[k] for k in ("foundation", "runtime", "cache")}
    if not bundle["cache"] or not source["cache"]:
        raise ValueError("Missing operation cache")
    checks = {}
    for stage in STAGES:
        left, right = bundle["stages"][stage], source["stages"][stage]
        if left["before"] != right["before"] or left["faces"] != right["faces"]:
            raise ValueError("Different source frame or face count")
        with Image.open(frames / f"bundle-{stage}.png") as a, Image.open(frames / f"source-{stage}.png") as b:
            first, second = np.asarray(a), np.asarray(b)
            if hashlib.sha256(first).hexdigest() != left["after"] or hashlib.sha256(second).hexdigest() != right["after"]:
                raise ValueError("Frame digest changed")
            diff = _difference(first, second)
            if diff["max"] and stage in ("exposure", "nose", "knit"):
                Image.fromarray(np.concatenate([first, second], axis=1)).save(OUT / f"{tier}-{stage}.png")
        checks[stage] = {"equal": {k: left[k] == right[k] for k in left}, "difference": diff}
    return {"controls": controls, "stages": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--tier", choices=("pro", "ultra"), required=True)
    args = parser.parse_args()
    if not is_apple_silicon():
        parser.error("Requires Apple Silicon")
    contents = args.app.resolve(strict=True) / "Contents"
    engine = contents / "MacOS/portrait-craft-backend"
    run("codesign", "--verify", "--deep", "--strict", args.app)
    if (
        _sha(engine) != args.engine_sha256
        or (contents / "Resources/portrait-craft-revision.txt").read_text().strip() != args.revision
    ):
        raise ValueError("Candidate identity mismatch")
    report = {
        "scope": "preview_sidecars", "revision": args.revision, "engine_sha256": args.engine_sha256,
        "recipe_sha256": _sha(args.recipe), "tier": args.tier, "platform": platform.platform(),
        "completed": False, "tested_at_target_memory": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / f"{args.tier}.json"
    with tempfile.TemporaryDirectory(prefix="pc-sidecars-") as tmp:
        frames = Path(tmp)
        manager = ModelManager(models_dir=LAB / "models", cache_dir=frames / "cache", strict_commercial_edition=False)
        targets = manager.recommended_models_for_tier(args.tier)
        expected = {slot: targets[slot] for slot in SLOTS}
        if not all(manager.verify_model(k)["verified"] for k in expected.values()):
            raise ValueError("Incomplete model pack")
        for mode in ("bundle", "source"):
            with tempfile.TemporaryDirectory(prefix="pc-instance-") as work:
                result = _trial(Path(work), engine, mode, args.tier, args.recipe, frames)
                if result["models"] != expected:
                    raise ValueError("Unexpected active models")
                report[mode] = result
                _write_report(output, report)
        report["checks"] = _assess(report["bundle"], report["source"], frames, args.tier)
        report["completed"] = True
        _write_report(output, report)
    print(json.dumps(report["checks"], indent=2))
    if not all(report["checks"]["controls"][k] for k in ("runtime", "foundation")):
        raise SystemExit("Different imaging libraries or bundled foundation assets")
    if any(s["difference"]["mae"] > 5 for s in report["checks"]["stages"].values()):
        raise SystemExit("Preview exceeds the editor tolerance")


if __name__ == "__main__":
    main()
