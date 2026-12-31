"""Verify the desktop's URL preview and full-resolution export using an existing Mac candidate."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import plistlib
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from portrait_craft.ai_runtime.apple_check import (
    SLOTS,
    _write_report,
    photo_sample,
    sample_image,
)
from portrait_craft.ai_runtime.cache import AssetMapCache, compute_array_sha256
from portrait_craft.ai_runtime.matte_source import MODEL_SIDES, grid_key, valid_grid
from portrait_craft.ai_runtime.mlx_provider import MLX
from verify_mac_preview import exercise_desktop, launched, run
from verify_mac_preview import request as engine_request

LAB = Path(__file__).resolve().parents[1] / "backend/build/apple-lab"


# A synthetic, process-local session for the isolated sidecar only. Mirror the
# desktop's authenticated requests without touching a running user's session.
_TEST_SESSION = secrets.token_hex(32)


def request(port, route, payload=None, *, timeout=90):
    return engine_request(port, route, payload, timeout=timeout, headers={"X-Review-Admin-Token": _TEST_SESSION})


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


# Fixed coordinates in the 960 × 1440 preview of photo_sample(), after +0.25 EV.
# A single global MAE passed even when the neutral knit had orange squares.
_DETAIL_BOXES = {
    "nose": (330, 513, 470, 637),
    "knit_right": (770, 1093, 910, 1217),
    "knit_lower": (660, 1203, 800, 1327),
}


def _knit_check(preview: Image.Image, exported: Image.Image) -> dict:
    if preview.size != (960, 1440) or exported.size != preview.size:
        raise ValueError("The reference crop requires the 960 × 1440 project portrait")
    regions = {}
    for name, box in _DETAIL_BOXES.items():
        if not name.startswith("knit_"):
            continue
        before, after = (np.asarray(img.crop(box), dtype=np.float32) for img in (preview, exported))
        rb_pre = before[..., 0] - before[..., 2]
        rb_post = after[..., 0] - after[..., 2]
        drift = np.abs(rb_post - rb_pre)
        # Clean reference: 2 / 3 levels at p99 / p99.9. Damaged export:
        # 14–20 / 25–36. Also guard against a shared red cast in both images.
        p99, p999 = np.percentile(drift, [99, 99.9])
        red = max(np.percentile(rb_pre, 99), np.percentile(rb_post, 99))
        regions[name] = {
            "box": list(box), "rb_delta_p99": float(p99), "rb_delta_p999": float(p999),
            "rb_delta_peak": float(drift.max()), "red_cast_p99": float(red),
            "passed": bool(p99 <= 8 and p999 <= 16 and red <= 8),
        }
    return regions


def _rgb_sha(image: Image.Image) -> str:
    """Compare decoded pixels across systems independently of JPEG metadata."""
    digest = hashlib.sha256()
    for y in range(0, image.height, 128):
        band = image.crop((0, y, image.width, min(y + 128, image.height)))
        digest.update(band.convert("RGB").tobytes())
    return digest.hexdigest()


def _followup_batch(port: int, work: Path, tier: str, recipe: dict) -> dict:
    """Keep the 24 MP editor process alive and submit two distinct, uncached inputs."""
    source, export = work / "连续 原片", work / "连续 输出"
    source.mkdir()
    inputs = {}
    for i, (edge, noise) in enumerate(((768, 12), (1024, 0)), 1):
        path = source / f"样片 {i}.png"
        image = Image.fromarray(sample_image(i, edge, noise_sigma=noise))
        image.save(path)
        inputs[path.resolve()] = (image.size, _sha(path))
    started = time.monotonic()
    job = request(port, "/jobs", {
        "input_dir": str(source), "output_dir": str(export), "create_psd": False, "create_proof": False,
        "export_format": "jpg", "export_quality": 95, **recipe,
    })
    while time.monotonic() - started < 2100:
        state = request(port, "/jobs/" + job["job_id"], timeout=600)
        if state["status"] == "completed":
            break
        if state["status"] not in {"queued", "running"}:
            raise RuntimeError(f"Follow-up batch stopped with status {state['status']}")
        time.sleep(2)
    else:
        raise TimeoutError("Follow-up batch took over 35 minutes")
    elapsed = round(time.monotonic() - started, 3)
    if state["succeeded_images"] != 2 or len(state["results"]) != 2:
        raise ValueError("Incomplete follow-up batch")
    rows = []
    seen = set()
    maps = _cache_shapes(work / "cache/maps")
    for result in state["results"]:
        original = Path(result["source_path"]).resolve(strict=True)
        path = Path(result["output_export_path"]).resolve(strict=True)
        if original not in inputs or not path.is_relative_to(export.resolve()) or path in seen:
            raise ValueError("Unexpected source or export path")
        size, checksum = inputs.pop(original)
        seen.add(path)
        if result["status"] != "succeeded" or result["warnings"] or _sha(original) != checksum:
            raise ValueError("Follow-up warning, error or source change")
        width, height = size
        if [height, width] not in maps["matte"] or [height, width, 3] not in maps["restored_rgb"]:
            raise ValueError("Missing full-sized cache after batch")
        with Image.open(path) as frame:
            low, high = frame.convert("L").getextrema()
            if frame.size != size or frame.format != "JPEG" or high - low < 64:
                raise ValueError("Unexpected follow-up JPEG")
            rows.append({
                "size": list(size), "source_sha256": checksum, "decoded_rgb_sha256": _rgb_sha(frame),
                "bytes": path.stat().st_size, "duration_ms": result.get("duration_ms"),
            })
    return {"images": sorted(rows, key=lambda r: r["size"]), "seconds": elapsed,
            "sources_unchanged": True, "warning_count": 0, **_inspect_pool(port, tier)}


def _native_details(image: Image.Image, output: Path, tier: str) -> None:
    """Retain native crops for visual review without uploading a full-size JPEG."""
    if image.size != (4000, 6000):
        raise ValueError("Expected the 24 MP project portrait")
    for name, box in _DETAIL_BOXES.items():
        crop = tuple(round(edge * 4000 / 960) for edge in box)
        image.crop(crop).save(output.with_name(f"{tier}-native-{name}.png"))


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
        "denoise": {m["model_id"]: m["last_tile"] for m in pool["loaded_models"] if m.get("last_tile")},
        "oom": pool["oom_events"], "fallback": pool["last_fallback_reason"],
    }


def _verify_export_tiles(report: dict, samples: list[dict]) -> dict:
    """Summarize completed calls observed during the job, independently of registration."""
    edge = 256 if report["ram_mb"] < 16384 else (384 if report["ram_mb"] < 24576 else 512)
    expected = {"pro": "fp16", "ultra": "block"}[report["tier"]]
    if not samples or any(
        tile.get("shape") != [1, 3, edge, edge] or tile.get("precision") != expected
        or type(tile.get("calls")) is not int or tile["calls"] <= 0
        for tile in samples
    ):
        raise ValueError("Missing completed MLX denoising tiles or unexpected precision")
    # A poll can miss the last tiles when another model replaces the denoiser.
    # This is evidence of execution, not a count of the full image grid.
    calls = max(tile["calls"] for tile in samples)
    if calls < 2:
        raise ValueError("Did not observe a multi-tile MLX export")
    return {"edge": edge, "precision": expected, "max_observed_calls": calls, "observations": len(samples)}


def _preview(port: int, route: str, payload: dict, webkit: Path | None) -> dict:
    if webkit is None:
        return request(port, route, payload, timeout=1500)
    proc = subprocess.run(
        [webkit], input=json.dumps({
            "port": port, "route": route, "payload": payload, "sessionHeader": _TEST_SESSION,
        }),
        stdout=subprocess.PIPE, text=True, check=True, timeout=1500,
    )
    response = json.loads(proc.stdout)
    stats = response["webkit"]
    if stats["page"] != "tauri://localhost/" or not 0 < stats["milliseconds"] <= 1_500_000:
        raise ValueError("Invalid WebKit preview measurement")
    return response


def _alpha_snapshot(cache: Path, key: str, side: int) -> dict:
    path = cache / f"{key}.npz"
    if not path.is_file():
        raise ValueError("Missing native MLX alpha for the selected model and original pixels")
    with np.load(path, allow_pickle=False) as data:
        grid = valid_grid(data, side)
        if grid is None or grid.min() == grid.max():
            raise ValueError("Invalid native MLX alpha")
        return {"key": key, "inode": path.stat().st_ino, "shape": list(grid.shape),
                "sha256": hashlib.sha256(np.ascontiguousarray(grid)).hexdigest()}


def _observe_matte(observed: dict, providers: dict, model: str) -> None:
    if model in providers and providers[model] != MLX:
        raise ValueError("Unexpected matte provider")
    observed.update(providers)


def _preview_with_matte(
    port: int, route: str, payload: dict, webkit: Path | None, *, cache: Path,
    tier: str, model: str, original: str, size: list[int],
) -> tuple[dict, dict]:
    """Connect inference to this photo, even if the session is evicted before the response."""
    w, h = size
    side = MODEL_SIDES[model]
    shared = max(w, h) > side
    alpha = AssetMapCache.make_key(original, "matte", model, grid_key(h, w))
    native = AssetMapCache.make_key(original, "matte", model, f"source-v2_{h}x{w}")
    if any((cache / f"{key}.npz").exists() for key in (alpha, native)):
        raise ValueError("Expected a fresh matte for this photo")
    observed = {}
    polls = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(_preview, port, route, payload, webkit)
        while not wait([pending], timeout=1.5).done:
            started = time.monotonic()
            _observe_matte(observed, _inspect_pool(port, tier)["providers"], model)
            polls.append(round(time.monotonic() - started, 5))
        response = pending.result()
    _observe_matte(observed, _inspect_pool(port, tier)["providers"], model)
    # Only predict_matte's MLX path writes this key, using the original image
    # digest. The grid is stronger evidence than a loaded session alone.
    snapshot = _alpha_snapshot(cache, alpha, side) if shared else None
    if not shared and (model not in observed or (cache / f"{alpha}.npz").exists()):
        raise ValueError("Missing direct MLX matte inference for a non-shared input")
    return response, {
        "model": model, "preview_provider": observed.get(model), "alpha": snapshot, "polls_s": polls,
        "native_matte_key": native, "original_size": size,
    }


def _verify_matte(cache: Path, evidence: dict, phase: str) -> None:
    """A memory hit may leave mtime unchanged. Rewriting a disk entry changes its inode."""
    model = evidence["model"]
    w, h = evidence["original_size"]
    side = MODEL_SIDES[model]
    if max(w, h) > side:
        snapshot = evidence["alpha"]
        if not snapshot or _alpha_snapshot(cache, snapshot["key"], side) != snapshot:
            raise ValueError("Native MLX alpha changed after preview")
        evidence[f"alpha_unchanged_after_{phase}"] = True
    elif evidence["preview_provider"] != MLX or evidence["alpha"] is not None:
        raise ValueError("Missing direct MLX matte evidence")
    if phase == "export":
        target = cache / (evidence["native_matte_key"] + ".npz")
        if not target.is_file():
            raise ValueError("Missing native matte for this photo and model")
        with zipfile.ZipFile(target) as archive, archive.open("matte.npy") as item:
            if np.lib.format.read_magic(item) != (1, 0):
                raise ValueError("Unexpected native matte format")
            shape, _, dtype = np.lib.format.read_array_header_1_0(item)
            if shape != (h, w) or dtype != np.float32:
                raise ValueError("Incorrect native matte dimensions or precision")
            evidence["native_matte_verified"] = True


def _starter_recipe(path: Path) -> dict:
    """Use the editor's new-workspace recipe, without enabling expensive optional restoration."""
    recipe = json.loads(path.read_text(encoding="utf8"))
    edits = recipe["adjustments"]
    if (
        set(recipe) != {"preset", "strength_overrides", "adjustments", "face_edits"}
        or recipe["preset"] != "natural_family" or not recipe["strength_overrides"] or recipe["face_edits"]
        or edits["restore"]["mode"] != "off" or edits["restore"]["strength"] != 0
        or edits["restore"]["face_restore_enabled"] or edits["color"]["exposure"] != 0
    ):
        raise ValueError("Expected the initial desktop preset with restoration off")
    return recipe


def _check_zoom(response: dict, crop: dict, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Allow the editor's padded 1:1 view but require all requested native pixels."""
    x, y, w, h = response.get("roi_box") or (0, 0, 0, 0)
    if (
        response.get("full_resolution_roi") is not True
        or response["source_size"] != [4000, 6000] or response["framed_size"] != [4000, 6000]
        or any(type(i) is not int for i in (x, y, w, h)) or size != (w, h)
        or response["webkit"]["sizes"] != [[w, h]] * 2
        or not 0 <= x <= crop["x"] * 4000 < round((crop["x"] + crop["width"]) * 4000) <= x + w <= 4000
        or not 0 <= y <= crop["y"] * 6000 < round((crop["y"] + crop["height"]) * 6000) <= y + h <= 6000
    ):
        raise ValueError("Incorrect native preview region")
    return x, y, x + w, y + h


def _navigate(
    port: int, work: Path, image: Path, recipe: dict, after: Image.Image, webkit: Path,
    output: Path, report: dict,
) -> dict:
    """Use two 1:1 positions, a different JPEG and the original again in the same process."""
    tier = report["tier"]
    regions = {}
    steps = report["navigation"] = []
    route = "/edit/preview?delivery=url"
    second = work / "切换 编辑.jpg"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "apps/mobile/public/assets/sample-portrait.jpg", second)
    original = _sha(second)
    for name, path, origin in (
        ("nose", image, (0.35, 0.35)), ("knit", image, (0.78, 0.76)),
        ("switch", second, None), ("return", image, None),
    ):
        payload = {**recipe, "input_path": str(path)}
        if origin:
            crop = {"x": origin[0], "y": origin[1], "width": 0.125, "height": 0.10}
            payload.update(full_resolution_roi=True, crop_rect=crop)
        response = _preview(port, route, payload, webkit)
        view = _frame(port, response["after"])
        if response["faces"] < 1 or response["webkit"]["sizes"] != [list(view.size)] * 2:
            raise ValueError(f"Missing face or mismatched frames at {name}")
        step = {
            "name": name, "size": list(view.size), "source_size": response["source_size"],
            "decoded_rgb_sha256": _rgb_sha(view), "milliseconds": response["webkit"]["milliseconds"],
            **_inspect_pool(port, tier),
        }
        if origin:
            box = _check_zoom(response, crop, view.size)
            step["box"] = list(box)
            regions[name] = (view, box)
            view.save(output.with_name(f"{tier}-zoom-{name}.png"))
        else:
            expected = [720, 960] if name == "switch" else [4000, 6000]
            if response["source_size"] != expected or response["full_resolution_roi"] or response["roi_box"] is not None:
                raise ValueError(f"Incorrect active photo at {name}")
            if name == "switch":
                if view.size != (720, 960) or _sha(second) != original:
                    raise ValueError("Second JPEG changed or has incorrect preview size")
                step["source_sha256"] = original
            elif view.size != after.size or _rgb_sha(after) != step["decoded_rgb_sha256"]:
                raise ValueError("Returning to the original photo changed its preview")
        steps.append(step)
        _write_report(output, report)
        print(step, flush=True)
    return regions


def _zoom_deltas(frame: Image.Image, regions: dict, output: Path, tier: str) -> dict:
    results = {}
    for name, (view, box) in regions.items():
        native = frame.crop(box).convert("RGB")
        native.save(output.with_name(f"{tier}-export-{name}.png"))
        delta = np.abs(np.asarray(view, np.float32) - np.asarray(native, np.float32))
        results[name] = {
            "mae": float(delta.mean()), "p99": float(np.percentile(delta, 99)),
            "max": float(delta.max()), "decoded_rgb_sha256": _rgb_sha(native),
        }
    return results


def exercise(
    port: int, work: Path, output: Path, report: dict, sample: np.ndarray, *, webkit: Path | None = None,
    project_portrait: bool = False, starter: dict | None = None,
) -> None:
    tier = report["tier"]
    source = work / "人像 原片"
    source.mkdir()
    if starter and (not project_portrait or webkit is None):
        raise ValueError("The default editor check requires WebKit and the 24 MP sample")
    image = source / ("样片.jpg" if starter else "样片.png")
    export = work / "交付 输出"
    h, w = sample.shape[:2]
    Image.fromarray(sample).save(image, **({"quality": 95, "subsampling": 0} if starter else {}))
    original = _sha(image)
    if project_portrait:
        with Image.open(image) as decoded_input:
            original_rgb = compute_array_sha256(np.asarray(decoded_input.convert("RGB")))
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
        recipe = deepcopy(starter) if starter else {
            "preset": "vivid_portrait",
            "adjustments": {
                "color": {"exposure": exposure},
                "restore": {"mode": "denoise", "strength": 70, "detail_preserve": 40},
            },
        }
        if starter:
            recipe["adjustments"]["color"]["exposure"] = exposure
        route = "/edit/preview?delivery=url" + ("&include_semantic_mask=false" if previews else "")
        started = time.monotonic()
        payload = {"input_path": str(image), **recipe}
        if project_portrait and not previews:
            response, report["matte_evidence"] = _preview_with_matte(
                port, route, payload, webkit, cache=cache, tier=tier, model=report["selected"]["matte"],
                original=original_rgb, size=[w, h],
            )
        else:
            response = _preview(port, route, payload, webkit)
            if project_portrait:
                _verify_matte(cache, report["matte_evidence"], "exposure")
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
            "webkit": response.get("webkit"), "decoded_rgb_sha256": _rgb_sha(after),
            **_inspect_pool(port, tier),
        }
        previews.append(after)
        report["steps"].append(step)
        _write_report(output, report)
        print(step, flush=True)
    if float(np.mean(previews[1])) - float(np.mean(previews[0])) < 1.0:
        raise ValueError("The exposure update was not visible")
    regions = _navigate(port, work, image, recipe, after, webkit, output, report) if starter else {}
    started = time.monotonic()
    job = request(port, "/jobs", {
        "input_dir": str(source), "output_dir": str(export), "create_psd": False, "create_proof": False,
        "export_format": "jpg", "export_quality": 95, **recipe,
    })
    # The small virtual host can keep only one session. A snapshot after
    # export may show only the CPU clothing model that ran last.
    observed = {}
    tiles = []
    last_check = None
    while time.monotonic() - started < 3600:
        status = request(port, "/jobs/" + job["job_id"], timeout=600)
        if status["status"] == "completed":
            break
        if status["status"] in {"failed", "partial_failed", "cancelled"}:
            raise RuntimeError(f"Export failed with status {status['status']}")
        if last_check is None or time.monotonic() - last_check >= 8:
            running = _inspect_pool(port, tier)
            _observe_matte(observed, running["providers"], report["selected"]["matte"])
            if tile := running["denoise"].get(report["selected"]["restore"]):
                tiles.append(tile)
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
        decoded = _rgb_sha(frame)
        if starter:
            report["zoom_vs_export"] = _zoom_deltas(frame, regions, output, tier)
        elif project_portrait:
            _native_details(frame, output, tier)
        smaller = frame.convert("RGB").resize(after.size, Image.Resampling.LANCZOS)
    delta = np.abs(np.asarray(smaller, np.float32) - np.asarray(after, np.float32))
    step = {
        "name": "export", "seconds": elapsed, "size": [w, h], "source_unchanged": True,
        "warning_count": len(result["warnings"]), "bytes": path.stat().st_size, "sha256": _sha(path),
        "observed_during_export": observed, "decoded_rgb_sha256": decoded,
        "preview_mae": float(delta.mean()), "preview_p99": float(np.percentile(delta, 99)),
        "maps": _cache_shapes(cache), **_inspect_pool(port, tier),
    }
    if project_portrait:
        _verify_matte(cache, report["matte_evidence"], "export")
        step["knit"] = _knit_check(after, smaller)
        if not starter:
            step["denoise_export"] = _verify_export_tiles(report, tiles)
    report["steps"].append(step)
    _write_report(output, report)
    print(step, flush=True)
    after.save(output.with_name(tier + "-preview.png"))
    smaller.save(output.with_name(tier + "-export.png"))
    for phase in report["steps"]:
        width, height = phase["size"]
        if starter and phase["maps"]["restored_rgb"]:
            raise ValueError("Unexpected restoration with default settings")
        if [height, width] not in phase["maps"]["matte"] or (
            not starter and [height, width, 3] not in phase["maps"]["restored_rgb"]
        ):
            raise ValueError(f"Missing full-sized restoration or matte cache at {phase['name']}")
    if report["steps"][0]["maps"] != report["steps"][1]["maps"]:
        raise ValueError("Exposure changed the cached maps")
    if project_portrait and not all(region["passed"] for region in step["knit"].values()):
        raise ValueError("Inspect the project sample for local color artifacts in dark knitwear")
    if step["preview_mae"] > 5 or step["warning_count"]:
        raise ValueError("Review export warnings or preview difference")
    if starter:
        if any(v["mae"] > 5 for v in report["zoom_vs_export"].values()):
            raise ValueError("Review the 1:1 image against the native export")
    elif project_portrait:
        report["followup_batch"] = _followup_batch(port, work, tier, recipe)
        _write_report(output, report)


def _install_pack(port: int, tier: str, models: Path, previous: dict[str, str]) -> dict:
    """Exercise the same asynchronous install, progress and verify endpoints as first run."""
    request(port, "/api/system/acceleration", {
        "tier_override": tier, "model_preference": "quality", "execution_mode": "serial",
    })
    state = request(port, "/api/models")
    acceleration = state["acceleration"]
    if Path(acceleration["models_dir"]).resolve() != models.resolve() or acceleration["hardware"]["effective_tier"] != tier:
        raise ValueError("Unexpected model destination or hardware tier")
    selected = [m for m in state["models"] if m["runtime"] == "onnx" and m["slot"] in SLOTS and m["recommended_for_current_tier"]]
    expected = {m["id"]: m["sha256"] for m in selected}
    files = sum(1 + len(m["auxiliary_files"]) for m in selected)
    if len(selected) != len(expected) or {m["slot"] for m in selected} != set(SLOTS) or len(expected) != 14 or files != 16:
        raise ValueError("Unexpected recommendation or auxiliary file count")
    reuse = set(expected) & set(previous)
    if {m["id"] for m in selected if m["installed"]} != reuse or any(expected[k] != previous[k] for k in reuse):
        raise ValueError("Previously installed models did not match")
    if previous and not 0 < len(reuse) < len(expected):
        raise ValueError("Expected a partial model pack upgrade")
    started = time.monotonic()
    attempts = []
    for attempt in range(3):
        tasks = request(port, "/api/models/install-recommended", {"tier": tier, "include_heavy_generative": False})["tasks"]
        if len(tasks) != len(expected) or {t["model_id"] for t in tasks} != set(expected):
            raise ValueError("Model center queued unexpected models")
        completed = {t["model_id"]: t["verified_sha256"] for t in tasks if t["status"] == "completed"}
        if any(expected[k] != v for k, v in completed.items()) or not reuse.issubset(completed):
            raise ValueError("Existing weights requested again or had an incorrect checksum")
        if attempt == 0 and set(completed) != reuse:
            raise ValueError("Expected a fresh download of all missing models")
        pending = set(expected) - set(completed)
        while time.monotonic() - started < 1200:
            listing = request(port, "/api/models")["models"]
            current = {m["id"]: m for m in listing if m["id"] in expected}
            if set(current) != set(expected):
                raise ValueError("Models disappeared while installing")
            downloads = {k: current[k]["download"] for k in pending}
            if any(d is None or d["status"] == "cancelled" for d in downloads.values()):
                raise ValueError("Download unexpectedly cancelled or missing")
            if all(d["status"] in {"completed", "failed"} for d in downloads.values()):
                break
            time.sleep(2)
        else:
            raise TimeoutError(f"Timed out installing {tier}")
        failed = sorted(k for k, d in downloads.items() if d["status"] == "failed")
        attempts.append({"requested": len(pending), "failed": failed})
        print(tier, attempts[-1], flush=True)
        if not failed:
            break
        if attempt < 2:
            time.sleep(3 * (attempt + 1))
    else:
        raise RuntimeError(f"Model Center download failed for {failed}")
    elapsed = round(time.monotonic() - started, 2)
    if any(d["verified_sha256"] != expected[k] or d["downloaded_bytes"] != d["total_bytes"] for k, d in downloads.items()):
        raise ValueError("Incorrect download checksum or size")
    for key, item in current.items():
        if not item["installed"] or not item["active_for_slot"] or not item["recommended_for_current_tier"]:
            raise ValueError(f"Model was not activated: {key}")
        verification = request(port, f"/api/models/{key}/verify", {})
        aux = verification.get("auxiliary_files", [])
        if (
            not verification["verified"] or verification["actual_sha256"] != expected[key]
            or len(aux) != len(item["auxiliary_files"]) or not all(a["verified"] for a in aux)
        ):
            raise ValueError(f"Model verification failed for {key}")
    return {
        "tier": tier, "attempts": attempts, "seconds": elapsed, "files": files,
        "models": expected, "reused": sorted(reuse), "verified": True,
        "new_bytes": sum(m["disk_bytes"] for key, m in current.items() if key not in reuse),
    }


def _install_both(port: int, output: Path, report: dict, models: Path) -> None:
    report["packs"] = []
    previous = {}
    for tier in ("pro", "ultra"):
        pack = _install_pack(port, tier, models, previous)
        previous = pack["models"]
        report["packs"].append(pack)
        _write_report(output, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--tier", choices=("pro", "ultra"))
    command.add_argument("--install", action="store_true", help="Use the frozen engine to download both tiers into a fresh lab")
    parser.add_argument("--starter", type=Path, help="Compiled default desktop recipe for the 1:1 and switching check")
    parser.add_argument("--desktop", action="store_true", help="Also check the packaged app and WebKit IPC after export")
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
    if args.starter and (args.install or not args.webkit):
        parser.error("--starter requires --tier and --webkit")
    output = LAB / ("reports/starter" if args.starter else "reports/export") / f"{args.tier or 'install'}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "revision": revision, "engine_sha256": args.engine_sha256, "platform": platform.platform(),
        "tier": args.tier, "completed": False,
    }
    with tempfile.TemporaryDirectory(prefix="pc-export-") as tmp:
        work = Path(tmp)
        models = (LAB if args.install else work) / "models"
        models.mkdir(parents=True, exist_ok=False)
        sources = [] if args.install else (LAB / "models").glob("*/*.onnx")
        for source in sources:
            target = models / source.parent.name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        env = {
            **os.environ, "PORTRAIT_CRAFT_MODELS_DIR": str(models), "PORTRAIT_CRAFT_DATA_DIR": str(work / "data"),
            "PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN": "1", "PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN": _TEST_SESSION,
        }
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with launched(
            [engine, "--port", str(port), "--data-dir", work / "data"], port, work / "engine.log",
            env=env, show_log=False,
        ) as health:
            if args.install:
                _install_both(port, output, report, models)
                report["completed"] = True
                _write_report(output, report)
                return
            starter = _starter_recipe(args.starter) if args.starter else None
            if starter:
                report.update(recipe_sha256=_sha(args.starter), preset=starter["preset"], denoise=False)
            exercise(port, work, output, report, photo_sample(), webkit=args.webkit, project_portrait=True, starter=starter)
        if args.desktop:
            plist = plistlib.loads((contents / "Info.plist").read_bytes())
            desktop = contents / "MacOS" / plist["CFBundleExecutable"]
            desktop_env = {**os.environ, "PORTRAIT_CRAFT_MODELS_DIR": str(models), "PORTRAIT_CRAFT_PREVIEW_SMOKE": "1"}
            exercise_desktop(desktop, work, health["version"], env=desktop_env)
            report["desktop"] = {"ipc": True, "version": health["version"]}
    observed = report["steps"][-1]["observed_during_export"]
    if args.starter:
        if report["selected"]["restore"] in observed:
            raise ValueError("Unexpected denoiser during default export")
    elif observed.get(report["selected"]["restore"]) != MLX:
        raise ValueError("Did not observe the selected MLX denoiser during full-resolution export")
    report["completed"] = True
    _write_report(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
