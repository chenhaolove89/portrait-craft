"""Run HEIC, CFA DNG, rotated TIFF and 16-bit Display P3 batch checks on a copied Preview app."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import cv2
import httpx
import numpy as np
import pillow_heif
import tifffile
from apple_export_lab import (
    _TEST_SESSION,
    LAB,
    _alpha_snapshot,
    _cache_shapes,
    _frame,
    _inspect_pool,
    _observe_matte,
    _preview_with_matte,
    _sha,
    _starter_recipe,
    _verify_matte,
    launched,
    request,
    run,
)
from apple_preview_parity import _difference
from apple_preview_profile import _foundation_hashes
from PIL import Image, ImageCms
from portrait_craft.adapters.rawpy_decoder import RawpyAdapter
from portrait_craft.ai_runtime.apple_check import SLOTS, _write_report, sample_image
from portrait_craft.ai_runtime.cache import AssetMapCache, compute_array_sha256
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.matte_source import MODEL_SIDES, grid_key
from portrait_craft.core.precision import DISPLAY_P3_ICC, _srgb_to_display_p3, read_working_srgb

OUT = LAB / "reports/camera"
EXPORT = {"create_psd": False, "create_proof": False, "export_format": "tiff",
          "export_bit_depth": 16, "export_color_space": "display_p3", "tiff_compression": "deflate"}


def _write_dng(path: Path, rgb: np.ndarray) -> None:
    """Encode the project image as a synthetic linear 12-bit RGGB mosaic in an uncompressed 16-bit DNG."""
    height, width, _ = rgb.shape
    if height % 2 or width % 2:
        raise ValueError("Use an even Bayer fixture")
    srgb = np.arange(256, dtype=np.float32) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    lut = np.rint(linear * 4095).astype(np.uint16)
    mosaic = np.empty((height, width), np.uint16)
    for y, x, c in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)):
        mosaic[y::2, x::2] = lut[rgb[y::2, x::2, c]]
    # D65 XYZ to linear sRGB. No vendor-specific camera profile.
    matrix = (3240454, -1537139, -498531, -969266, 1876011, 41556, 55643, -204026, 1057225)
    tags = [
        (271, "s", 0, "Portrait Craft", False),
        (272, "s", 0, "Synthetic RGGB", False),
        (274, "H", 1, 1, False),
        (33421, "H", 2, (2, 2), False),
        (33422, "B", 4, (0, 1, 1, 2), False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50708, "s", 0, "Portrait Craft Synthetic RGGB", False),
        (50714, "H", 1, 0, False),
        (50717, "I", 1, 4095, False),
        (50721, "2i", 9, tuple(i for v in matrix for i in (v, 1000000)), False),
        (50728, "2I", 3, (1, 1, 1, 1, 1, 1), False),
        (50778, "H", 1, 21, False),
    ]
    tifffile.imwrite(path, mosaic, photometric="cfa", metadata=None, extratags=tags)


def _write_heic(path: Path, rgb: np.ndarray) -> None:
    h, w = rgb.shape[:2]
    encoded = np.empty_like(rgb, dtype=np.uint16)
    for top in range(0, h, 128):
        section = rgb[top:top + 128].astype(np.float32) / 255
        encoded[top:top + 128] = np.rint(_srgb_to_display_p3(section) * 65535).astype(np.uint16)
    image = pillow_heif.from_bytes(mode="RGB;16", size=(w, h), data=encoded.tobytes())
    image.save(path, quality=94, icc_profile=DISPLAY_P3_ICC, chroma=444)


def _write_tiff(path: Path, rgb: np.ndarray) -> None:
    # Store a landscape sensor buffer with the camera's orientation tag 6.
    smoothed = cv2.GaussianBlur(rgb.astype(np.uint16) * 257, (3, 3), 0.55)
    rotated = np.ascontiguousarray(np.rot90(smoothed))
    tifffile.imwrite(path, rotated, metadata=None, photometric="rgb", extratags=[(274, "H", 1, 6, False)])


CASES = {
    "01 手机 广色域.heic": ("heic", _write_heic, 4032),
    "02 旋转 输入.tif": ("tiff", _write_tiff, 2048),
    "03 模拟 拜耳.dng": ("dng", _write_dng, 2688),
}


def _fixture(path: Path, *, edge: int | None = None) -> tuple[dict, np.ndarray]:
    kind, write, large = CASES[path.name]
    rgb = sample_image(0, edge or large)
    h, w = rgb.shape[:2]
    write(path, rgb)
    item = {"kind": kind, "size": [w, h], "file_sha256": _sha(path), "source_rgb": hashlib.sha256(rgb).hexdigest()}
    if kind == "heic":
        heif = pillow_heif.open_heif(path, convert_hdr_to_8bit=False)
        if heif.info["bit_depth"] != 10 or heif.info.get("icc_profile") != DISPLAY_P3_ICC or heif.size != (w, h):
            raise ValueError("Wrong HEIC depth, profile or dimensions")
        item.update(bits=10, profile="Display P3")
    else:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            if page.bitspersample != 16:
                raise ValueError("Invalid sensor or TIFF storage")
            if kind == "tiff":
                if page.shape != (w, h, 3) or page.tags[274].value != 6:
                    raise ValueError("Expected orientation 6 in landscape storage")
                item.update(bits=16, orientation=6)
            else:
                if page.shape != (h, w) or int(page.photometric) != 32803 or page.tags[50717].value != 4095:
                    raise ValueError("Expected a 12-bit CFA mosaic")
                item.update(bits=12, storage_bits=16, cfa="RGGB")
    image = RawpyAdapter().decode_to_working_srgb(path) if kind == "dng" else read_working_srgb(path)
    if image.size != (w, h) or not np.isfinite(image.rgb).all():
        raise ValueError("Could not read the synthetic camera fixture")
    green = np.rint(image.rgb[::4, ::4, 1] * 65535).astype(np.uint16)
    item["decoded_levels"] = int(np.unique(green).size)
    original = np.asarray(image.to_image())
    item["decoded_rgb_sha256"] = compute_array_sha256(original)
    item["source_mae"] = float(np.mean(cv2.absdiff(original, rgb)))
    if item["source_mae"] > 5 or item["decoded_levels"] <= 256:
        raise ValueError("Camera fixture lost orientation, dynamic range or color")
    return item, np.asarray(image.resized(1440).to_image())


def _inspect_tiff(path: Path, size: list[int], preview: np.ndarray) -> tuple[dict, np.ndarray]:
    with tifffile.TiffFile(path) as tif:
        page, = tif.pages
        if (
            page.shape != (size[1], size[0], 3) or page.dtype != np.uint16 or page.bitspersample != 16
            or page.tags.valueof(274, 1) != 1 or page.tags.valueof(34675) != DISPLAY_P3_ICC
            or int(page.compression) not in (8, 32946)
        ):
            raise ValueError("Expected a correctly oriented 16-bit Display P3 deflate TIFF")
        pixels = page.asarray()
    levels = int(np.unique(pixels[::4, ::4, 1]).size)
    if levels <= 256:
        raise ValueError("16-bit container with no additional color levels")
    digest = hashlib.sha256(np.ascontiguousarray(pixels, dtype="<u2")).hexdigest()
    del pixels
    fitted = np.asarray(read_working_srgb(path).resized(1440).to_image())
    # Use a second CMS to verify the ICC tag and displayed colors independently.
    with Image.open(path) as encoded:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(encoded.info["icc_profile"]))
        if "display p3" not in ImageCms.getProfileDescription(profile).lower():
            raise ValueError("Invalid P3 profile")
        encoded.thumbnail((preview.shape[1], preview.shape[0]), Image.Resampling.LANCZOS)
        cms = ImageCms.profileToProfile(encoded.convert("RGB"), profile, ImageCms.createProfile("sRGB"), outputMode="RGB")
    diff = _difference(preview, fitted)
    cms_diff = _difference(preview, np.asarray(cms))
    return {
        "bits": 16, "profile": "Display P3", "decoded_levels": levels, "bytes": path.stat().st_size,
        "rgb16_sha256": digest, "preview_error": diff, "littlecms_error": cms_diff,
        "passed": max(diff["mae"], cms_diff["mae"]) <= 5,
    }, fitted


def _process_snapshot(table: str, parent: int, engine: Path) -> dict[int, dict]:
    """Limit measurements to this invocation and its PyInstaller child, if any."""
    candidates = {}
    for line in table.splitlines():
        fields = line.split(maxsplit=4)
        if len(fields) != 5 or fields[4] != str(engine):
            continue
        pid, ppid, rss = map(int, fields[:3])
        candidates[pid] = (ppid, {"rss_mib": rss // 1024, "cpu_pct": float(fields[3])})
    own = {pid for pid, (ppid, _) in candidates.items() if ppid == parent}
    return {pid: stats for pid, (ppid, stats) in candidates.items() if pid in own or ppid in own}


def _stack_counts(text: str) -> dict:
    """Only emit counts of known components from the call graph, never raw stack data."""
    calls = text.partition("Call graph:")[2].split("Total number in stack")[0].split("Binary Images:")[0].lower()
    return {key: calls.count(key) for key in (
        "libraw", "rawpy", "libomp", "libheif", "opencv", "mlx", "metal", "mtlcommand",
        "onnxruntime", "accelerate", "semaphore_wait", "psynch", "ulock_wait", "pyeval", "kevent",
        "libdispatch", "libsystem_malloc", "libsystem_kernel", "libsystem_pthread", "dyld", "wait_for",
        "fork_exec", "pythread", "_framework_bindings", "mediapipe", "cv2.", "cvtcolor", "multiarray",
        "vimage", "cblas", "tflite", "objc_msgsend", "pthread_mutex", "pthread_cond", "sched_yield",
        "openblas", "blas_thread", "pthread_atfork", "pthread_join", "gemm", "gemv",
    )}


def _top_sites(sample: str) -> list[list]:
    """Keep counts at named native sites in the test engine. Exclude paths, addresses and unknown images."""
    top = sample.partition("Sort by top of stack")[2].partition("Binary Images:")[0]
    known = re.compile(
        r"(?:Python|libsystem_\w+|libc\+\+|libdispatch|dyld|Metal\w*|AGX\w*|Accelerate|"
        r"Core\w+|Foundation|libobjc|libswift\w+|libBLAS|libLAPACK|vImage|libpng\w*|"
        r"libopenblas(?:64_)?|libscipy_openblas(?:64_)?|vecLib|"
        r"libraw\w*|_rawpy|cv2|_framework_bindings|_multiarray_umath|_imaging\w*|"
        r"onnxruntime\w*|libonnxruntime\w*|libmlx\w*|libPortraitCraftMetal)(?:[.-][\w.+-]+)?"
    )
    items = []
    for row in top.splitlines():
        match = re.fullmatch(r"\s*(.{1,300}?)\s+\(in ([\w.+-]+)\)\s+(\d+)\s*", row)
        if not match or not known.fullmatch(match[2]):
            continue
        name = match[1].split("(", 1)[0].strip()
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_:.]{0,120}", name):
            items.append([match[2], name, int(match[3])])
    return items[:24]


def _progress(work: Path, engine: Path, capture: bool, alpha: str | None) -> dict:
    cache = work / "cache/maps"
    log = (work / "engine.log").read_bytes()
    # ps comm is the executable, not the command line. Never send a request
    # to the server from this observer (including in the unpolled control).
    table = subprocess.check_output(
        ["/bin/ps", "-ww", "-Ao", "pid=,ppid=,rss=,%cpu=,comm="], text=True, timeout=5, errors="replace",
    )
    owned = _process_snapshot(table, os.getpid(), engine)
    if owned and capture:
        pid = max(owned, key=lambda p: owned[p]["rss_mib"])
        sample = work / "sample.txt"
        try:
            subprocess.run(["/usr/bin/sample", str(pid), "1", "5", "-file", str(sample)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            contents = sample.read_text(errors="replace")
            owned[pid]["frames"] = _stack_counts(contents)
            owned[pid]["sites"] = _top_sites(contents)
        except (subprocess.SubprocessError, OSError):
            owned[pid]["sample_unavailable"] = True
        finally:
            sample.unlink(missing_ok=True)
    return {
        "processes": list(owned.values()), "maps": sum(1 for _ in cache.glob("*.npz")),
        "alpha_present": (cache / f"{alpha}.npz").is_file() if alpha else None,
        "preview_responses": log.count(b"/edit/preview"), "state_responses": log.count(b"/system/acceleration"),
    }


@contextmanager
def _watch(work: Path, engine: Path, stage: str, alpha: str | None = None):
    if platform.system() != "Darwin" or os.environ.get("GITHUB_ACTIONS") != "true":
        yield
        return
    done = threading.Event()

    def observe():
        started = time.monotonic()
        count = 0
        while not done.wait(60):
            count += 1
            try:
                stats = _progress(work, engine, count in (3, 4, 10), alpha)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                stats = {"unavailable": type(exc).__name__}
            print(stage, "elapsed", round(time.monotonic() - started), stats, flush=True)

    thread = threading.Thread(target=observe, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def _previews(port: int, work: Path, engine: Path, tier: str, recipe: dict, report: dict,
              path: Path, fixtures: dict, *, poll: bool) -> dict:
    run_data = report if poll else report["control"]
    frames = {}
    measurements = run_data["photos"] = {}
    cache = work / "cache/maps"
    if any(cache.glob("*.npz")):
        raise ValueError("Expected a fresh process and empty camera cache")
    model = run_data["models"]["matte"]
    mode = "observed" if poll else "control"
    for original, (metadata, expected) in fixtures.items():
        item = metadata.copy()
        key = item["kind"]
        measurements[key] = item
        if _sha(original) != item["file_sha256"]:
            raise ValueError("Camera input changed before preview")
        _write_report(path, report)
        w, h = item["size"]
        digest = item["decoded_rgb_sha256"]
        alpha = AssetMapCache.make_key(digest, "matte", model, grid_key(h, w))
        started = time.monotonic()
        route = "/edit/preview?delivery=url"
        payload = {"input_path": str(original), **recipe}
        print(tier, mode, key, "starting", flush=True)
        with _watch(work, engine, f"{tier} {mode} {key}", alpha):
            if poll:
                response, item["matte_evidence"] = _preview_with_matte(
                    port, route, payload, None, cache=cache, tier=tier, model=model, original=digest, size=item["size"],
                )
            else:
                response = request(port, route, payload, timeout=1500)
            before = np.asarray(_frame(port, response["before"]))
            after = np.asarray(_frame(port, response["after"]))
        elapsed = time.monotonic() - started
        item.update(
            preview_s=round(elapsed, 3), before_error=_difference(expected, before), faces=response["faces"],
            before_sha256=hashlib.sha256(before).hexdigest(), preview_sha256=hashlib.sha256(after).hexdigest(),
            edit_mae=_difference(before, after)["mae"], preview_pool=_inspect_pool(port, tier),
        )
        _write_report(path, report)
        if (response["source_size"] != item["size"] or item["faces"] < 1 or item["before_error"]["mae"] > 3
                or item["edit_mae"] < 1.0 or _sha(original) != item["file_sha256"]):
            raise ValueError(f"Preview failed for {key}")
        print(tier, mode, key, "preview", round(elapsed, 2), item["before_error"]["mae"], flush=True)
        if poll:
            frames[original.resolve()] = (key, before, after)
    return frames


def _verify_control(report: dict):
    control = report["control"]
    if (not control["completed"] or control["concurrent_polling"] is not False
            or any(control[k] != report[k] for k in ("models", "rawpy", "foundation", "chip", "ram_mb"))):
        raise ValueError("Mismatched camera runtime")
    for photos in (report["photos"], control["photos"]):
        if list(photos) != [entry[0] for entry in CASES.values()]:
            raise ValueError("Incomplete or reordered camera previews")
    for key, item in report["photos"].items():
        other = control["photos"][key]
        polls = item["matte_evidence"]["polls_s"]
        if not polls or not all(0 <= t <= item["preview_s"] for t in polls) or "matte_evidence" in other:
            raise ValueError(f"Missing or unexpected concurrent polling for {key}")
        if any(item[field] != other[field] for field in (
            "size", "file_sha256", "decoded_rgb_sha256", "faces", "before_sha256", "preview_sha256",
        )):
            raise ValueError(f"Mismatched control pixels or input for {key}")


def _export(port: int, work: Path, source: Path, tier: str, recipe: dict, report: dict, path: Path, frames: dict):
    destination = work / "导出 交付"
    cache = work / "cache/maps"
    model = report["models"]["matte"]
    measurements = report["photos"]
    started = time.monotonic()
    job = request(port, "/jobs", {"input_dir": str(source), "output_dir": str(destination), **recipe, **EXPORT})
    observed = {}
    while time.monotonic() - started < 4500:
        status = request(port, "/jobs/" + job["job_id"], timeout=600)
        if status["status"] == "completed":
            break
        if status["status"] not in {"queued", "running"}:
            raise RuntimeError(f"Mixed export ended with status {status['status']}")
        _observe_matte(observed, _inspect_pool(port, tier)["providers"], model)
        time.sleep(4)
    else:
        raise TimeoutError("Mixed export took over 75 minutes")
    report.update(batch_s=round(time.monotonic() - started, 2), observed=observed, final=_inspect_pool(port, tier))
    if len(status["results"]) != len(CASES) or status["succeeded_images"] != len(CASES):
        raise ValueError("Incomplete batch")
    report["maps"] = _cache_shapes(work / "cache/maps")
    seen = set()
    for row in status["results"]:
        original = Path(row["source_path"]).resolve(strict=True)
        key, before, after = frames.pop(original)
        item = measurements[key]
        target = Path(row["output_export_path"]).resolve(strict=True)
        if (not target.is_relative_to(destination.resolve()) or target in seen or _sha(original) != item["file_sha256"]
                or row["status"] != "succeeded" or row["warnings"]):
            raise ValueError(f"Unexpected export, changed input or warning for {key}")
        seen.add(target)
        _verify_matte(cache, item["matte_evidence"], "export")
        details, rendered = _inspect_tiff(target, item["size"], after)
        item.update(export=details, export_ms=row.get("duration_ms"), source_unchanged=True, warnings=0)
        _write_report(path, report)
        image = Image.fromarray(np.concatenate((before, after, rendered), axis=1))
        image.thumbnail((1260, 560), Image.Resampling.LANCZOS)
        image.save(path.with_name(f"{tier}-{key}.png"))
        if item["size"][::-1] not in report["maps"]["matte"] or not details["passed"]:
            raise ValueError(f"Review the native matte and exported color for {key}")
    if report["maps"]["restored_rgb"]:
        raise ValueError("Unexpected denoising in the camera batch")


# Extra, cold files per round. Keep height divisible by eight for the simulated Bayer sensor.
ALBUM_EDGES = ((3072, 2304, 3200), (3360, 2560, 2880))


def _check_catalog(info: dict, tier: str, expected: dict) -> dict:
    """Check what the model center actually shows, including each slot's loaded selection."""
    state = info["acceleration"]
    settings, pool = state["runtime_config"], state["pool"]
    if (state["hardware"]["effective_tier"] != tier or settings["tier_override"] != tier
            or settings["model_preference"] != "quality" or settings["execution_mode"] != "serial"
            or pool["oom_events"] or pool["last_fallback_reason"]):
        raise ValueError("Tier, memory or provider changed while switching photos")
    active = [m for m in info["models"] if m["slot"] in SLOTS and m["active_for_slot"]]
    if (set(expected) != set(SLOTS) or len(active) != len(SLOTS)
            or {m["slot"]: m["id"] for m in active} != expected
            or any(not m["installed"] or not m["recommended_for_current_tier"] for m in active)
            or any(state["slots"][k]["active_model_id"] != key for k, key in expected.items())):
        raise ValueError("Model center lost an installed model or reported the wrong active model")
    return {m["model_id"]: m["provider"] for m in pool["loaded_models"]}


def _album(port: int, work: Path, engine: Path, tier: str, recipe: dict, report: dict, path: Path, fixtures: dict):
    """Stay in the exporting process. Vary the source dimensions, edit, then revisit the first three files."""
    cache = work / "cache/maps"
    expected = report["models"]
    model = expected["matte"]
    side = MODEL_SIDES[model]
    alternate = deepcopy(recipe)
    alternate["adjustments"]["color"]["exposure"] = -0.25
    out = report["album"] = {"new": [], "reopened": {}, "interval_s": 0.7, "completed": False}
    route = "/edit/preview?delivery=url"
    seen = {row["decoded_rgb_sha256"] for row in report["photos"].values()}
    with ThreadPoolExecutor(max_workers=1) as worker:
        for i, edges in enumerate(ALBUM_EDGES):
            album = work / f"切换 {i + 1}"
            album.mkdir()
            for name, edge in zip(CASES, edges, strict=True):
                source = album / name
                row, preview = _fixture(source, edge=edge)
                digest, (w, h) = row["decoded_rgb_sha256"], row["size"]
                alpha = AssetMapCache.make_key(digest, "matte", model, grid_key(h, w))
                if digest in seen or max(h, w) <= side or (cache / f"{alpha}.npz").exists():
                    raise ValueError("Expected another previously unseen photo")
                seen.add(digest)
                out["new"].append(row)
                _write_report(path, report)
                print(tier, "album", row["kind"], edge, flush=True)
                payload = {"input_path": str(source), **recipe}
                polls = row["model_center_s"] = []
                providers = {}
                start = time.monotonic()
                with _watch(work, engine, f"{tier} album {edge}", alpha):
                    pending = worker.submit(request, port, route, payload, timeout=1500)
                    # Same non-overlapping interval used by the desktop during downloads.
                    while not wait([pending], timeout=out["interval_s"]).done:
                        t = time.monotonic()
                        info = request(port, "/api/models", timeout=600)
                        polls.append(round(time.monotonic() - t, 5))
                        _observe_matte(providers, _check_catalog(info, tier, expected), model)
                    body = pending.result()
                before, after = (np.asarray(_frame(port, body[k])) for k in ("before", "after"))
                row.update(preview_s=round(time.monotonic() - start, 3), faces=body["faces"],
                           before_error=_difference(preview, before), edit_mae=_difference(before, after)["mae"],
                           before_sha256=hashlib.sha256(before).hexdigest(), preview_sha256=hashlib.sha256(after).hexdigest(),
                           matte_provider=providers.get(model), alpha=_alpha_snapshot(cache, alpha, side))
                if (not polls or body["source_size"] != row["size"] or row["faces"] < 1
                        or row["before_error"]["mae"] > 3 or row["edit_mae"] < 1):
                    raise ValueError("Incorrect photo or missing concurrent model center checks")
                start = time.monotonic()
                changed = request(port, route, {"input_path": str(source), **alternate}, timeout=1500)
                a, b = (np.asarray(_frame(port, changed[k])) for k in ("before", "after"))
                row.update(adjust_s=round(time.monotonic() - start, 3), adjusted_sha256=hashlib.sha256(b).hexdigest(),
                           exposure_drop=float(after.mean() - b.mean()))
                if (not np.array_equal(a, before) or row["exposure_drop"] <= 1 or _sha(source) != row["file_sha256"]
                        or changed["source_size"] != row["size"] or _alpha_snapshot(cache, alpha, side) != row["alpha"]):
                    raise ValueError("Changing exposure changed the input or alpha, or showed a stale image")
                _write_report(path, report)
    for original, (photo, _) in fixtures.items():
        key = photo["kind"]
        initial = report["photos"][key]
        start = time.monotonic()
        response = request(port, route, {"input_path": str(original), **recipe}, timeout=1500)
        before, after = (np.asarray(_frame(port, response[k])) for k in ("before", "after"))
        row = out["reopened"][key] = {
            "seconds": round(time.monotonic() - start, 3),
            "before_sha256": hashlib.sha256(before).hexdigest(), "preview_sha256": hashlib.sha256(after).hexdigest(),
            "file_sha256": _sha(original),
        }
        if response["source_size"] != photo["size"] or any(row[k] != initial[k] for k in row if k.endswith("_sha256")):
            raise ValueError("The reopened image differs from the initial preview")
        _write_report(path, report)
    _check_catalog(request(port, "/api/models", timeout=600), tier, expected)
    out["completed"] = True
    _write_report(path, report)


def _session(engine: Path, work: Path, source: Path, tier: str, recipe: dict, report: dict,
             output: Path, fixtures: dict, expected: dict, *, poll: bool):
    current = report if poll else report["control"]
    models = work / "models"
    for src in (LAB / "models").glob("*/*.onnx"):
        dst = models / src.parent.name / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
    env = {
        **os.environ, "PORTRAIT_CRAFT_MODELS_DIR": str(models), "PORTRAIT_CRAFT_DATA_DIR": str(work / "data"),
        "PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN": "1", "PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN": _TEST_SESSION,
        "PORTRAIT_CRAFT_APPLE_BACKEND": "auto", "PORTRAIT_CRAFT_METAL_LUT": "1",
    }
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with (
        launched([engine, "--port", str(port), "--data-dir", work / "data"], port, work / "engine.log",
                 env=env, show_log=False) as health,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"X-Review-Admin-Token": _TEST_SESSION},
                     timeout=180, trust_env=False) as client,
    ):
        current["foundation"] = _foundation_hashes(client)
        current["rawpy"] = health["tools"]["rawpy"]["version"]
        state = request(port, "/system/acceleration", {
            "tier_override": tier, "execution_mode": "serial", "model_preference": "quality",
        })
        current.update(models={s: state["slots"][s]["active_model_id"] for s in SLOTS},
                       chip=state["hardware"]["gpu"]["name"], ram_mb=state["hardware"]["ram_total_mb"])
        if current["models"] != expected or not current["rawpy"]:
            raise ValueError("Unexpected active models or missing LibRaw")
        frames = _previews(port, work, engine, tier, recipe, report, output, fixtures, poll=poll)
        if poll:
            with _watch(work, engine, f"{tier} export"):
                _export(port, work, source, tier, recipe, report, output, frames)
            if report["check_album"]:
                _album(port, work, engine, tier, recipe, report, output, fixtures)
        else:
            current["completed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--album", action="store_true", help="Continue switching photos under model center polling")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--tier", choices=("pro", "ultra"), required=True)
    args = parser.parse_args()
    if not is_apple_silicon():
        parser.error("Run on Apple Silicon")
    contents = args.app.resolve(strict=True) / "Contents"
    engine = contents / "MacOS/portrait-craft-backend"
    run("codesign", "--verify", "--deep", "--strict", args.app)
    if (_sha(engine) != args.engine_sha256
            or (contents / "Resources/portrait-craft-revision.txt").read_text().strip() != args.revision):
        raise ValueError("Candidate identity mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / f"{args.tier}.json"
    report = {
        "scope": "synthetic_camera_batch", "revision": args.revision, "engine_sha256": args.engine_sha256,
        "recipe_sha256": _sha(args.recipe), "tier": args.tier, "platform": platform.platform(), "exposure": 0.25,
        "completed": False, "tested_at_target_memory": False, "check_album": args.album,
    }
    recipe = _starter_recipe(args.recipe)
    recipe["adjustments"]["color"]["exposure"] = report["exposure"]
    with tempfile.TemporaryDirectory(prefix="pc-camera-") as tmp:
        work = Path(tmp)
        manager = ModelManager(models_dir=LAB / "models", cache_dir=work / "control", strict_commercial_edition=False)
        targets = manager.recommended_models_for_tier(args.tier)
        expected = {slot: targets[slot] for slot in SLOTS}
        if not all(manager.verify_model(key)["verified"] for key in expected.values()):
            raise ValueError("Incomplete pack")
        source = work / "照片 原片"
        source.mkdir()
        fixtures = {source / name: _fixture(source / name) for name in CASES}
        report["control"] = {"completed": False, "concurrent_polling": False}
        errors = []
        for poll in (True, False):
            current = report if poll else report["control"]
            try:
                _session(engine, work / ("observed" if poll else "control-preview"), source, args.tier,
                         recipe, report, output, fixtures, expected, poll=poll)
            except Exception as exc:
                current["error_type"] = type(exc).__name__
                errors.append(exc)
            _write_report(output, report)
        if errors:
            raise ExceptionGroup("Camera verification failed", errors)
        _verify_control(report)
        report["completed"] = True
        _write_report(output, report)


if __name__ == "__main__":
    main()
