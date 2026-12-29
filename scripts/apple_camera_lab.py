"""Run HEIC, CFA DNG, rotated TIFF and 16-bit Display P3 batch checks on a copied Preview app."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import platform
import shutil
import socket
import tempfile
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pillow_heif
import tifffile
from apple_export_lab import (
    _TEST_SESSION,
    LAB,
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
from portrait_craft.ai_runtime.cache import compute_array_sha256
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager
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


def _batch(port: int, work: Path, tier: str, recipe: dict, report: dict, path: Path):
    source, destination = work / "照片 原片", work / "导出 交付"
    source.mkdir()
    frames = {}
    measurements = report["photos"] = {}
    cache = work / "cache/maps"
    model = report["models"]["matte"]
    for name in CASES:
        original = source / name
        item, expected = _fixture(original)
        key = item["kind"]
        measurements[key] = item
        _write_report(path, report)
        started = time.monotonic()
        response, item["matte_evidence"] = _preview_with_matte(
            port, "/edit/preview?delivery=url", {"input_path": str(original), **recipe}, None,
            cache=cache, tier=tier, model=model, original=item["decoded_rgb_sha256"], size=item["size"],
        )
        before = np.asarray(_frame(port, response["before"]))
        after = np.asarray(_frame(port, response["after"]))
        elapsed = time.monotonic() - started
        item.update(
            preview_s=round(elapsed, 3), before_error=_difference(expected, before), faces=response["faces"],
            preview_sha256=hashlib.sha256(after).hexdigest(), edit_mae=_difference(before, after)["mae"],
            preview_pool=_inspect_pool(port, tier),
        )
        _write_report(path, report)
        if (response["source_size"] != item["size"] or item["faces"] < 1 or item["before_error"]["mae"] > 3
                or item["edit_mae"] < 1.0 or _sha(original) != item["file_sha256"]):
            raise ValueError(f"Preview failed for {key}")
        print(tier, key, "preview", round(elapsed, 2), item["before_error"]["mae"], flush=True)
        frames[original.resolve()] = (key, before, after)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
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
        "completed": False, "tested_at_target_memory": False,
    }
    recipe = _starter_recipe(args.recipe)
    recipe["adjustments"]["color"]["exposure"] = report["exposure"]
    with tempfile.TemporaryDirectory(prefix="pc-camera-") as tmp:
        work = Path(tmp)
        models = work / "models"
        manager = ModelManager(models_dir=LAB / "models", cache_dir=work / "control", strict_commercial_edition=False)
        targets = manager.recommended_models_for_tier(args.tier)
        expected = {slot: targets[slot] for slot in SLOTS}
        if not all(manager.verify_model(key)["verified"] for key in expected.values()):
            raise ValueError("Incomplete pack")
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
            report["foundation"] = _foundation_hashes(client)
            report["rawpy"] = health["tools"]["rawpy"]["version"]
            state = request(port, "/system/acceleration", {
                "tier_override": args.tier, "execution_mode": "serial", "model_preference": "quality",
            })
            report.update(models={s: state["slots"][s]["active_model_id"] for s in SLOTS},
                          chip=state["hardware"]["gpu"]["name"], ram_mb=state["hardware"]["ram_total_mb"])
            if report["models"] != expected or not report["rawpy"]:
                raise ValueError("Unexpected active models or missing LibRaw")
            _batch(port, work, args.tier, recipe, report, output)
        report["completed"] = True
        _write_report(output, report)


if __name__ == "__main__":
    main()
