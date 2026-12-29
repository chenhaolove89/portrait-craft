"""Verify the desktop's URL preview and full-resolution export using an existing Mac candidate."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from portrait_craft.ai_runtime.apple_check import _write_report, photo_sample
from portrait_craft.ai_runtime.mlx_provider import MLX
from verify_mac_preview import launched, request, run

LAB = Path(__file__).resolve().parents[1] / "backend/build/apple-lab"


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _cache_shapes(folder: Path, fingerprints: list | None = None) -> dict[str, list]:
    """Inspect the header only, not another copy of the 275 MiB restored image."""
    shapes = {"matte": [], "restored_rgb": []}
    for entry in sorted(folder.glob("*.npz")):
        with zipfile.ZipFile(entry) as archive:
            for key, found in shapes.items():
                if key + ".npy" not in archive.namelist():
                    continue
                with archive.open(key + ".npy") as item:
                    fmt = np.lib.format
                    version = fmt.read_magic(item)
                    if version != (1, 0):
                        raise ValueError("Unknown cache format")
                    shape, _, dtype = fmt.read_array_header_1_0(item)
                    if dtype != np.float32:
                        raise ValueError("Unexpected map precision")
                    found.append(list(shape))
                    if fingerprints is not None:
                        # A cache hit can touch mtime. A rewrite replaces the inode.
                        fingerprints.append((entry.name, entry.stat().st_ino, archive.getinfo(key + ".npy").CRC))
    return shapes


def _frame(port: int, route: str) -> Image.Image:
    if not route.startswith("/api/preview/frame/"):
        raise ValueError("Expected a preview frame from the desktop API")
    with urlopen(f"http://127.0.0.1:{port}{route}", timeout=90) as response, Image.open(io.BytesIO(response.read())) as frame:
        return frame.convert("RGB")


def _inspect_pool(port: int, tier: str) -> dict:
    state = request(port, "/system/acceleration", timeout=600)
    pool = state["pool"]
    if state["hardware"]["effective_tier"] != tier or pool["oom_events"] or pool["last_fallback_reason"]:
        raise ValueError("Incorrect tier, memory event or unintended fallback")
    return {
        "providers": {m["model_id"]: m["provider"] for m in pool["loaded_models"]},
        "oom": pool["oom_events"], "fallback": pool["last_fallback_reason"],
    }


def _preview(port: int, route: str, payload: dict, webkit: Path | None) -> dict:
    if webkit is None:
        return request(port, route, payload, timeout=1500)
    proc = subprocess.run(
        [webkit], input=json.dumps({"port": port, "route": route, "payload": payload}),
        stdout=subprocess.PIPE, text=True, check=True, timeout=1500,
    )
    response = json.loads(proc.stdout)
    stats = response["webkit"]
    if stats["page"] != "tauri://localhost/" or not 0 < stats["milliseconds"] <= 1_500_000:
        raise ValueError("Invalid WebKit preview measurement")
    return response


def exercise(
    port: int, work: Path, output: Path, report: dict, sample: np.ndarray, *, webkit: Path | None = None,
) -> None:
    tier = report["tier"]
    source = work / "人像 原片"
    source.mkdir()
    image = source / "样片.png"
    export = work / "交付 输出"
    h, w = sample.shape[:2]
    Image.fromarray(sample).save(image)
    original = _sha(image)
    del sample
    state = request(port, "/system/acceleration", {"tier_override": tier, "execution_mode": "serial", "model_preference": "quality"})
    report.update(
        chip=state["hardware"]["gpu"]["name"], ram_mb=state["hardware"]["ram_total_mb"],
        source_size=[w, h], source_sha256=original, steps=[],
        selected={k: state["slots"][k]["active_model_id"] for k in ("matte", "restore")},
    )
    if report["selected"] != (
        {"matte": "birefnet-portrait-fp16", "restore": "scunet-psnr-denoise"} if tier == "pro" else
        {"matte": "birefnet-hr-matting", "restore": "nafnet-sidd-width64"}
    ):
        raise ValueError("The expected models are not active")
    _write_report(output, report)
    cache = work / "cache/maps"
    previews = []
    previous_maps = None
    for exposure in (0.0, 0.25):
        recipe = {
            "preset": "vivid_portrait",
            "adjustments": {
                "color": {"exposure": exposure},
                "restore": {"mode": "denoise", "strength": 70, "detail_preserve": 40},
            },
        }
        route = "/edit/preview?delivery=url" + ("&include_semantic_mask=false" if previews else "")
        started = time.monotonic()
        response = _preview(port, route, {"input_path": str(image), **recipe}, webkit)
        after = _frame(port, response["after"])
        if response["source_size"] != [w, h] or response["faces"] < 1:
            raise ValueError("Preview lost native size or face detection")
        if not previews and _frame(port, response["before"]).size != after.size:
            raise ValueError("Unexpected preview dimensions")
        fingerprints = []
        maps = _cache_shapes(cache, fingerprints)
        if previous_maps is not None and fingerprints != previous_maps:
            raise ValueError("Exposure replaced the cached maps")
        previous_maps = fingerprints
        if webkit is not None and response["webkit"]["sizes"] != [list(after.size)] * 2:
            raise ValueError("WebKit decoded different frame dimensions")
        step = {
            "name": "exposure" if previews else "preview", "seconds": round(time.monotonic() - started, 3),
            "size": list(after.size), "faces": response["faces"], "maps": maps,
            "webkit": response.get("webkit"),
            **_inspect_pool(port, tier),
        }
        previews.append(after)
        report["steps"].append(step)
        _write_report(output, report)
        print(step, flush=True)
    if float(np.mean(previews[1])) - float(np.mean(previews[0])) < 1.0:
        raise ValueError("The exposure update was not visible")
    started = time.monotonic()
    job = request(port, "/jobs", {
        "input_dir": str(source), "output_dir": str(export), "create_psd": False, "create_proof": False,
        "export_format": "jpg", "export_quality": 95, **recipe,
    })
    # The small virtual host can keep only one session. A snapshot after
    # export may show only the CPU clothing model that ran last.
    observed = {}
    last_check = None
    while time.monotonic() - started < 3600:
        status = request(port, "/jobs/" + job["job_id"], timeout=600)
        if status["status"] == "completed":
            break
        if status["status"] in {"failed", "partial_failed", "cancelled"}:
            raise RuntimeError(f"Export failed with status {status['status']}")
        if last_check is None or time.monotonic() - last_check >= 8:
            running = _inspect_pool(port, tier)
            observed.update(running["providers"])
            last_check = time.monotonic()
        time.sleep(2)
    else:
        raise TimeoutError("Full-resolution export exceeded one hour")
    elapsed = round(time.monotonic() - started, 3)
    result, = status["results"]
    path = Path(result["output_export_path"]).resolve(strict=True)
    if not path.is_relative_to(export.resolve()) or original != _sha(image):
        raise ValueError("Unexpected output path or modified original")
    with Image.open(path) as frame:
        if frame.size != (w, h) or frame.format != "JPEG":
            raise ValueError("Export did not preserve native JPEG dimensions")
        smaller = frame.convert("RGB").resize(after.size, Image.Resampling.LANCZOS)
    delta = np.abs(np.asarray(smaller, np.float32) - np.asarray(after, np.float32))
    step = {
        "name": "export", "seconds": elapsed, "size": [w, h], "source_unchanged": True,
        "warning_count": len(result["warnings"]), "bytes": path.stat().st_size, "sha256": _sha(path),
        "observed_during_export": observed,
        "preview_mae": float(delta.mean()), "preview_p99": float(np.percentile(delta, 99)),
        "maps": _cache_shapes(cache), **_inspect_pool(port, tier),
    }
    report["steps"].append(step)
    _write_report(output, report)
    print(step, flush=True)
    after.save(output.with_name(tier + "-preview.png"))
    smaller.save(output.with_name(tier + "-export.png"))
    for phase in report["steps"]:
        width, height = phase["size"]
        if [height, width] not in phase["maps"]["matte"] or [height, width, 3] not in phase["maps"]["restored_rgb"]:
            raise ValueError(f"Missing full-sized restoration or matte cache at {phase['name']}")
    if report["steps"][0]["maps"] != report["steps"][1]["maps"]:
        raise ValueError("Exposure changed the cached maps")
    if step["preview_mae"] > 5 or step["warning_count"]:
        raise ValueError("Review export warnings or preview difference")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("pro", "ultra"), required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--webkit", type=Path, help="Compiled apple_webview_preview.swift probe")
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("Run on Apple Silicon")
    contents = args.app.resolve(strict=True) / "Contents"
    engine = contents / "MacOS/portrait-craft-backend"
    run("codesign", "--verify", "--deep", "--strict", args.app)
    revision = (contents / "Resources/portrait-craft-revision.txt").read_text().strip()
    if _sha(engine) != args.engine_sha256 or revision != args.revision:
        raise ValueError("Unexpected candidate engine")
    output = LAB / "reports/export" / f"{args.tier}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "revision": revision, "engine_sha256": args.engine_sha256, "platform": platform.platform(),
        "tier": args.tier, "completed": False,
    }
    with tempfile.TemporaryDirectory(prefix="pc-export-") as tmp:
        work = Path(tmp)
        models = work / "models"
        for source in (LAB / "models").glob("*/*.onnx"):
            target = models / source.parent.name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        env = {**os.environ, "PORTRAIT_CRAFT_MODELS_DIR": str(models), "PORTRAIT_CRAFT_DATA_DIR": str(work / "data")}
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with launched([engine, "--port", str(port), "--data-dir", work / "data"], port, work / "engine.log", env=env):
            exercise(port, work, output, report, photo_sample(), webkit=args.webkit)
    observed = report["steps"][-1]["observed_during_export"]
    if any(observed.get(model) != MLX for model in report["selected"].values()):
        raise ValueError("Did not observe both selected MLX models during full-resolution export")
    report["completed"] = True
    _write_report(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
