"""Compare 24 MP editor exports using the VM's actual tile policy and each tier's target edge.

This is a source experiment. It does not change the detected GPU, memory, pool
budget, fallback policy or the DMG. Only the requested tile cap changes.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from apple_export_lab import (
    _TEST_SESSION,
    LAB,
    _cache_shapes,
    _knit_check,
    _native_details,
    _rgb_sha,
    _sha,
)
from apple_preview_parity import _frame
from apple_preview_profile import _foundation_hashes
from PIL import Image
from portrait_craft.ai_runtime.apple_check import (
    SLOTS,
    ObservedSession,
    _TargetTileSuite,
    _write_report,
    photo_sample,
)
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.mlx_provider import MLX
from portrait_craft.ai_runtime.tiled import _axis_starts, select_adaptive_tile_size
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.metal_lut import memory_info

OUT = LAB / "reports/target-export"
NATIVE = (4000, 6000)
ORDER = ("automatic", "target")


def _grid(width: int, height: int, edge: int) -> tuple[list[int], list[int], int]:
    actual, overlap = select_adaptive_tile_size(0, edge)
    if actual != edge:
        raise ValueError("Unexpected adaptive tile edge")
    return _axis_starts(width, edge, overlap), _axis_starts(height, edge, overlap), overlap


def _trace(events: list, tier: str, edge: int, size: tuple[int, int]) -> dict:
    graph, precision = {
        "pro": ("scunet_psnr.onnx", "fp16"), "ultra": ("nafnet_sidd_width64.onnx", "block"),
    }[tier]
    xs, ys, overlap = _grid(*size, edge)
    grid = len(xs) * len(ys)
    if not (grid <= len(events) <= grid * (1 if tier == "pro" else 2)) or any(
        event["graph"] != graph or event["provider"] != MLX or event["shapes"] != [[1, 3, edge, edge]]
        or event["tile_precision"] != precision or event["precision_fallback"] or event["elapsed_ms"] <= 0
        or event["first_kernel_calls"] != {MLX: 1} for event in events
    ):
        raise ValueError("Missing or unexpected MLX tile, precision, graph or fallback")
    return {
        "edge": edge, "grid": grid, "overlap": overlap, "calls": len(events), "precision": precision,
        "first_kernel_calls": events[0]["first_kernel_calls"], "graph": graph,
        "inference_ms": round(sum(v["elapsed_ms"] for v in events), 2),
    }


def _blend_bands(length: int, starts: list[int], edge: int, overlap: int) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    for pos in starts[1:]:
        mask[pos:pos + overlap] = True
    for pos in starts[:-1]:
        mask[pos + edge - overlap:pos + edge] = True
    return mask


def _compare_pixels(control: Image.Image, target: Image.Image, edge: int) -> dict:
    """Measure all decoded channels, blend regions and the worst 15 px neighbourhood in strips."""
    if control.size != target.size or control.mode != "RGB" or target.mode != "RGB":
        raise ValueError("Expected identical frame dimensions and RGB")
    width, height = control.size
    xs, ys, overlap = _grid(width, height, edge)
    seam_x = _blend_bands(width, xs, edge, overlap)
    seam_y = _blend_bands(height, ys, edge, overlap)
    counts = np.zeros(256, np.int64)
    band_sum = band_n = 0
    worst, point = 0.0, [0, 0]
    for top in range(0, height, 256):
        lo, hi = max(0, top - 7), min(height, top + 256)
        region = (0, lo, width, min(height, hi + 7))
        a, b = (np.asarray(image.crop(region)) for image in (control, target))
        delta = cv2.absdiff(a, b)
        main = slice(top - lo, hi - lo)
        part = delta[main]
        counts += np.bincount(part.reshape(-1), minlength=256)
        band = seam_y[top:hi, None] | seam_x[None, :]
        band_n += int(band.sum()) * 3
        band_sum += int(part[band].sum())
        mean = cv2.blur(delta.astype(np.float32), (15, 15))[main]
        peak = float(mean.max())
        if peak > worst:
            y, x, _ = np.unravel_index(mean.argmax(), mean.shape)
            worst, point = peak, [int(x), int(y) + top]
    if counts.sum() != width * height * 3 or not 0 < band_n < counts.sum():
        raise ValueError("Incomplete tile band or RGB measurements")
    total = int(counts @ np.arange(256))
    mae = total / int(counts.sum())
    p99 = int(np.searchsorted(np.cumsum(counts), np.ceil(counts.sum() * 0.99)))
    return {
        "mae": mae, "blend_mae": band_sum / band_n, "interior_mae": (total - band_sum) / (int(counts.sum()) - band_n),
        "p99": p99, "max": int(np.flatnonzero(counts)[-1]), "peak_15px_mean": worst, "peak_xy": point,
        "passed": mae <= 1 and band_sum / band_n <= 1 and p99 <= 5 and worst <= 8,
    }


def _inspect(client, tier: str) -> dict:
    state = client.get("/system/acceleration").raise_for_status().json()
    pool = state["pool"]
    if (state["hardware"]["effective_tier"] != tier or pool["oom_events"] or pool["last_fallback_reason"]
            or not pool["serial_mode"]):
        raise ValueError("Unexpected tier, allocation issue, concurrency or fallback")
    return {"memory_mb": memory_info(), "oom": pool["oom_events"], "fallback": pool["last_fallback_reason"]}


def _render(client, work: Path, row: dict, events: list, output: Path, saved: Path):
    source, destination = work / "人像 原片", work / "交付 输出"
    source.mkdir()
    path = source / "样片.png"
    Image.fromarray(photo_sample()).save(path)
    row["source_sha256"] = _sha(path)
    steps = row["steps"] = {}
    tier, edge = row["tier"], row["edge"]
    luminance = []
    for name, exposure in (("preview", 0.0), ("exposure", 0.25)):
        recipe = {
            "preset": "vivid_portrait",
            "adjustments": {
                "color": {"exposure": exposure},
                "restore": {"mode": "denoise", "strength": 70, "detail_preserve": 40},
            },
        }
        events.clear()
        query = "/edit/preview?delivery=url" + ("&include_semantic_mask=false" if exposure else "")
        started = time.monotonic()
        body = client.post(query, json={"input_path": str(path), **recipe}).raise_for_status().json()
        after = Image.fromarray(_frame(client, body["after"]))
        seconds = round(time.monotonic() - started, 3)
        if (body["source_size"] != list(NATIVE) or after.size != (960, 1440) or body["faces"] < 1
                or (exposure and events)):
            raise ValueError("Unexpected preview, missing face or exposure recomputed denoising")
        luminance.append(float(np.mean(after)))
        steps[name] = {
            "seconds": seconds, "decoded_rgb_sha256": _rgb_sha(after), "faces": body["faces"],
            "denoise": None if exposure else _trace(events, tier, edge, after.size), **_inspect(client, tier),
        }
        _write_report(output, row)
    if luminance[1] - luminance[0] < 1:
        raise ValueError("Expected an exposure change")
    after.save(output.with_name(output.stem + "-preview.png"))
    events.clear()
    started = time.monotonic()
    job = client.post("/jobs", json={
        "input_dir": str(source), "output_dir": str(destination), "create_psd": False, "create_proof": False,
        "export_format": "jpg", "export_quality": 95, **recipe,
    }).raise_for_status().json()
    while time.monotonic() - started < 3600:
        status = client.get("/jobs/" + job["job_id"]).raise_for_status().json()
        if status["status"] == "completed":
            break
        if status["status"] not in ("queued", "running"):
            raise ValueError("Export failed")
        time.sleep(2)
    else:
        raise TimeoutError("Export exceeded one hour")
    elapsed = round(time.monotonic() - started, 3)
    item, = status["results"]
    result = Path(item["output_export_path"]).resolve(strict=True)
    if (not result.is_relative_to(destination.resolve()) or Path(item["source_path"]).resolve() != path.resolve()
            or item["status"] != "succeeded" or item["warnings"] or _sha(path) != row["source_sha256"]):
        raise ValueError("Unexpected delivery, warning or edited original")
    maps = _cache_shapes(work / "cache/maps")
    if [6000, 4000, 3] not in maps["restored_rgb"] or [6000, 4000] not in maps["matte"]:
        raise ValueError("Expected native restoration and matte maps")
    with Image.open(result) as frame:
        if frame.size != NATIVE or frame.mode != "RGB" or frame.format != "JPEG":
            raise ValueError("Expected a 4000 x 6000 JPEG")
        _native_details(frame, output, output.stem)
        small = frame.resize(after.size, Image.Resampling.LANCZOS)
        small.save(output.with_name(output.stem + "-export.png"))
        color = _knit_check(after, small)
        mae = float(cv2.absdiff(np.asarray(after), np.asarray(small)).mean())
        steps["export"] = {
            "seconds": elapsed, "decoded_rgb_sha256": _rgb_sha(frame), "size": list(frame.size),
            "denoise": _trace(events, tier, edge, frame.size), "maps": maps,
            "preview_mae": mae, "knit": color, "unchanged_source": True, **_inspect(client, tier),
        }
    _write_report(output, row)
    if not all(r["passed"] for r in color.values()) or mae > 5:
        raise ValueError("Inspect dark clothing or preview changes")
    shutil.copyfile(result, saved)


def _trial(tier: str, mode: str, folder: Path, saved: Path):
    from fastapi.testclient import TestClient
    from portrait_craft.ai_runtime.manager import ModelManager
    from portrait_craft.api.app import create_app
    from portrait_craft.compute.local_provider import LocalComputeProvider
    from portrait_craft.runtime import create_container

    models = folder / "models"
    for src in (LAB / "models").glob("*/*.onnx"):
        dst = models / src.parent.name / src.name
        dst.parent.mkdir(exist_ok=True, parents=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
    manager = ModelManager(models_dir=models, cache_dir=folder / "cache", strict_commercial_edition=False)
    original_factory = manager.pool._session_factory
    events = []

    def record(path, providers):
        if path.name in {"scunet_psnr.onnx", "nafnet_sidd_width64.onnx"}:
            return ObservedSession(path, providers, events)
        return original_factory(path, providers)

    manager.pool._session_factory = record
    local = LocalComputeProvider(model_manager=manager, strict_commercial_edition=False)
    bundle = create_container(
        data_dir=folder / "app", read_roots=[folder], write_roots=[folder], local_compute=local,
        edition="personal", server_mode="all-in-one",
    )
    output = OUT / f"{tier}-{mode}.json"
    app = create_app(bundle, review_admin_token=_TEST_SESSION, require_admin_token=True)
    edge = _TargetTileSuite._target_edge(tier) if mode == "target" else 256
    override = patch.object(HeavyAIVisionSuite, "_apple_restore_limit", return_value=edge)
    with (
        override if mode == "target" else nullcontext(),
        TestClient(app, headers={"X-Review-Admin-Token": _TEST_SESSION}, client=("127.0.0.1", 50000)) as client,
    ):
        config = client.post("/system/acceleration", json={
            "tier_override": tier, "execution_mode": "serial", "model_preference": "quality",
        }).raise_for_status().json()
        targets = manager.recommended_models_for_tier()
        if config["hardware"]["effective_tier"] != tier or any(
            not manager.verify_model(targets[s])["verified"] or config["slots"][s]["active_model_id"] != targets[s]
            for s in SLOTS
        ):
            raise ValueError("Incomplete or incorrect model pack")
        row = {
            "scope": "source_target_export", "completed": False, "packaged": False, "device_check_passed": False,
            "platform": platform.platform(), "tier": tier, "trial": mode, "edge": edge,
            "product_revision": os.environ["PREVIEW_REV"], "workflow_revision": os.environ["GITHUB_SHA"],
            "chip": config["hardware"]["gpu"]["name"], "ram_mb": config["hardware"]["ram_total_mb"],
            "budget_mb": config["pool"]["vram_budget_mb"], "models": {s: targets[s] for s in SLOTS},
            "foundation": _foundation_hashes(client),
        }
        _write_report(output, row)
        if row["ram_mb"] >= 16384 or row["ram_mb"] != manager.snapshot.ram_total_mb:
            raise ValueError("This comparison needs a smaller runner with the 256 px automatic policy")
        _render(client, folder, row, events, output, saved)
    row["completed"] = True
    _write_report(output, row)


def _pair(a: dict, b: dict, tier: str):
    if any(a[k] != b[k] for k in (
        "platform", "chip", "ram_mb", "budget_mb", "product_revision", "workflow_revision",
        "models", "source_sha256", "foundation",
    )):
        raise ValueError("Changed input, build, model or host")
    for row, mode, edge in zip((a, b), ORDER, (256, _TargetTileSuite._target_edge(tier)), strict=True):
        if (row["trial"] != mode or row["tier"] != tier or not row["completed"] or row["packaged"]
                or row["device_check_passed"] or row["edge"] != edge or row["scope"] != "source_target_export"):
            raise ValueError("Expected source measurements for both tile policies")
        steps = row["steps"]
        for name in ("preview", "exposure", "export"):
            step = steps[name]
            if step["oom"] or step["fallback"] or step["seconds"] <= 0 or not step["memory_mb"]:
                raise ValueError("Missing measurement, allocation issue or fallback")
            if name == "exposure":
                if step["denoise"] is not None:
                    raise ValueError("Exposure cache miss")
            elif step["denoise"]["edge"] != edge:
                raise ValueError("Wrong tile edge")
            if name != "export" and a["steps"][name]["faces"] != b["steps"][name]["faces"]:
                raise ValueError("Face count changed")


def _save_pair(left: Image.Image, right: Image.Image, point: list[int], path: Path) -> float:
    """Retain a native crop pair and independently measure the specified channel error."""
    px, py = point
    if left.size != right.size or min(left.size) < 320 or not (0 <= px < left.width and 0 <= py < left.height):
        raise ValueError("Expected a common crop in both images")
    x, y = max(0, min(px - 160, left.width - 320)), max(0, min(py - 160, left.height - 320))
    a, b = (np.asarray(f.crop((x, y, x + 320, y + 320))) for f in (left, right))
    Image.fromarray(np.concatenate((a, b), axis=1)).save(path)
    means = cv2.blur(cv2.absdiff(a, b).astype(np.float32), (15, 15))
    return float(means[py - y, px - x].max())


def _compare(tier: str, work: Path):
    a, b = (json.loads((OUT / f"{tier}-{mode}.json").read_text()) for mode in ORDER)
    _pair(a, b, tier)
    checks = {}
    for stage in ("exposure", "export"):
        files = [work / f"{mode}.jpg" if stage == "export" else OUT / f"{tier}-{mode}-preview.png" for mode in ORDER]
        with Image.open(files[0]) as left, Image.open(files[1]) as right:
            if any(_rgb_sha(img) != row["steps"][stage]["decoded_rgb_sha256"]
                   for img, row in ((left, a), (right, b))):
                raise ValueError("Changed comparison image")
            checks[stage] = _compare_pixels(left, right, b["edge"])
            if stage == "export":
                peak = _save_pair(left, right, checks[stage]["peak_xy"], OUT / f"{tier}-peak.png")
                if abs(peak - checks[stage]["peak_15px_mean"]) > 1e-4:
                    raise ValueError("Peak region and full-image channel measurements differ")
                if tier == "ultra":
                    # Retain the same field of view as the rejected pre-fix export.
                    old_peak = [2561, 1207]
                    checks[stage]["previous_peak_xy"] = old_peak
                    checks[stage]["previous_peak_15px_mean"] = _save_pair(
                        left, right, old_peak, OUT / "ultra-hairline.png",
                    )
    _write_report(OUT / f"{tier}-comparison.json", checks)
    print(tier, checks, flush=True)
    if not all(v["passed"] for v in checks.values()):
        raise ValueError("Inspect the change in decoded pixels before distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("pro", "ultra"), required=True)
    parser.add_argument("--trial", choices=ORDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not is_apple_silicon() or os.environ.get("PORTRAIT_CRAFT_APPLE_BACKEND", "auto") != "auto":
        parser.error("Use automatic acceleration on a native Apple Silicon runner")
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="pc-export-grid-") as directory:
        work = Path(directory)
        if args.trial:
            _trial(args.tier, args.trial, work, Path(os.environ["PC_GRID_WORK"]) / (args.trial + ".jpg"))
            return
        for mode in ORDER:
            subprocess.run([sys.executable, __file__, "--tier", args.tier, "--trial", mode], check=True,
                           env={**os.environ, "PC_GRID_WORK": directory}, timeout=4600)
        _compare(args.tier, work)


if __name__ == "__main__":
    main()
