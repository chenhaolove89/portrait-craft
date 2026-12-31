"""Check workbench slider effects on the same decoded portrait and exported PNGs."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import numpy as np
from apple_export_lab import _frame, _inspect_pool, _rgb_sha, _sha, request
from PIL import Image, ImageDraw
from portrait_craft.ai_runtime.apple_check import _write_report, sample_image

CONTROLS = {"denoise": 40, "skin": 40, "color": 65}


def marked_portrait(file: Path) -> None:
    """Use a noisy copy and add a small bright distraction away from the face."""
    image = Image.fromarray(sample_image(0, 960, noise_sigma=7))
    ImageDraw.Draw(image).ellipse((49, 33, 71, 55), fill=(250, 242, 215))
    image.save(file, quality=96, subsampling=0)


def scenario(work: Path) -> Path:
    parent = Path(__file__).parent
    base = (parent / "apple_workbench_lab.js").read_text(encoding="utf-8")
    exercise = (parent / "apple_slider_lab.js").read_text(encoding="utf-8")
    js = work / "sliders.js"
    js.write_text(f"(trial) => ({base})(trial, ({exercise}))", encoding="utf-8")
    return js


def _states() -> dict:
    base = [None, None, None, False]
    states = {"baseline": base}
    for index, (item, initial) in enumerate(CONTROLS.items()):
        for suffix, amount in (("default", initial), ("0", 0), ("100", 100), ("reset", initial), ("off", None)):
            state = base.copy()
            state[index] = amount
            states[f"{item}-{suffix}"] = state
    return {**states, "applied": [None, None, None, True], "cleared": base}


def _setting(payload: dict) -> list:
    adj = payload["adjustments"]
    restore = adj["restore"]
    layer = adj.get("cleanup_id")
    if restore["mode"] not in {"denoise", "off"} or (layer and not re.fullmatch(r"[0-9a-f]{64}", layer)):
        raise ValueError("Unexpected restoration mode or cleanup layer")
    return [restore["strength"] if restore["mode"] == "denoise" else None,
            adj.get("ai_skin"), (adj.get("ai_color") or {}).get("strength"), bool(layer)]


def _check_interactions(stats: dict, frames: dict) -> None:
    expected = _states()
    expected_shots = [f"{name}-{v}" for name in CONTROLS for v in (0, 100)]
    if (
        stats["shots"] != expected_shots + ["brush-small", "brush-large", "expanded", "removed", "applied", "cleared"]
        or set(stats["displayed"]) != set(expected) or set(frames) != set(expected)
    ):
        raise ValueError("Incomplete slider sequence")
    for name, values in expected.items():
        shown = stats["displayed"][name]
        payload = frames[name]["payload"]
        if (
            shown["values"] != values or _setting(payload) != values or payload.get("full_resolution_roi") is not False
            or (shown["width"], shown["height"]) != (720, 960)
            or not re.fullmatch(r"/api/preview/frame/[a-zA-Z0-9_-]+", frames[name]["route"])
        ):
            raise ValueError(f"Wrong or stale preview for {name}")
    masks = stats["masks"]
    expected_drags = {name: int(name.split("-")[-1]) for name in expected_shots}
    expected_drags.update({
        "brush-small": masks["smallSize"], "paint-small": None, "brush-large": masks["largeSize"],
        "paint-large": None, "expand": 30, "contract": 0, "expand-again": 30,
    })
    if [d["name"] for d in stats["drags"]] != list(expected_drags):
        raise ValueError("Missing pointer gestures")
    for d in stats["drags"]:
        target = expected_drags[d["name"]]
        if d["down"] != 1 or d["up"] != 1 or d["moves"] < 1 or (
            target is not None and (
                len(set(d["inputs"])) < 2 or d["inputs"][-1] != target or d["value"] != target
            )
        ):
            raise ValueError("Missing trusted input or pointer events")
    if (
        not 0.2 <= masks["smallSize"] < masks["largeSize"] <= 20
        or not 0 < masks["small"] == masks["afterResize"] < masks["large"] < masks["expanded"]
        or masks["expanded"] != masks["repeated"] or masks["contracted"] != masks["large"]
        or not 0 < masks["percent"] <= 10
        or abs(masks["percent"] - masks["expanded"] * 100 / (720 * 960)) > .3
        or masks["model"] != "lama-inpaint-large"
    ):
        raise ValueError("Inconsistent brush, undo, expansion or inpaint mask")


def _export(port: int, original: Path, folder: Path, payload: dict) -> Image.Image:
    recipe = {k: payload[k] for k in ("preset", "adjustments", "strength_overrides", "face_edits") if k in payload}
    recipe.update(create_psd=False, create_proof=False, export_format="png")
    job = request(port, "/deliveries", {
        "output_dir": str(folder), "compute_mode": "local", "items": [{"input_path": str(original), "recipe": recipe}],
    })
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        state = request(port, "/jobs/" + job["job_id"], timeout=600)
        if state["status"] == "completed":
            break
        if state["status"] not in {"queued", "running"}:
            raise ValueError("Slider export failed")
        time.sleep(.5)
    else:
        raise TimeoutError("Slider export did not finish")
    checked = request(port, "/deliveries/" + job["job_id"] + "/verify")
    row, = state["results"]
    manifest = Path(state["delivery_manifest_path"]).resolve(strict=True)
    if (
        state["succeeded_images"] != 1 or row["status"] != "succeeded" or row["warnings"]
        or Path(row["source_path"]).resolve() != original.resolve() or not manifest.is_relative_to(folder.resolve())
        or not checked["valid"] or checked["issues"] or checked["checked_files"] != 1
    ):
        raise ValueError("Incomplete or unverified delivery")
    item, = json.loads(manifest.read_text(encoding="utf-8"))["items"]
    file, = item["outputs"]
    path = (manifest.parent / file["relative_path"]).resolve(strict=True)
    if (
        file["kind"] != "export" or not path.is_relative_to(folder.resolve()) or _sha(path) != file["sha256"]
        or _setting(item["recipe"]) != _setting(payload)
    ):
        raise ValueError("Wrong export path, settings or checksum")
    with Image.open(path) as image:
        if image.size != (720, 960) or image.format != "PNG":
            raise ValueError("Wrong delivery dimensions or format")
        return image.convert("RGB")


def _delta(a: np.ndarray, b: np.ndarray) -> dict:
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {"mae": round(float(diff.mean()), 6), "pixels": int((diff.max(axis=2) > 0).sum()),
            "peak": int(diff.max())}


def _as_preview(image: Image.Image) -> np.ndarray:
    """Run the exported pixels through the product's actual preview encoder."""
    from portrait_craft.api.app import _jpeg_preview_bytes

    with Image.open(io.BytesIO(_jpeg_preview_bytes(image))) as encoded:
        return np.asarray(encoded.convert("RGB"))


def _effects(images: dict) -> dict:
    """Require local removal of a known bright spot as well as nontrivial changes."""
    origin = images["baseline"]
    result = {}
    for name in CONTROLS:
        low, high = (images[f"{name}-{v}"] for v in (0, 100))
        result[name] = {"off_vs_zero": _delta(origin, low), "zero_vs_full": _delta(low, high)}
    region = np.s_[37:51, 53:67]
    result["cleanup"] = {
        "before": round(float(origin[region].mean()), 3),
        "after": round(float(images["applied"][region].mean()), 3),
        "difference": _delta(images["applied"], origin),
    }
    return result


def _check_effects(effects: dict) -> None:
    for name in CONTROLS:
        change = effects[name]["zero_vs_full"]
        if effects[name]["off_vs_zero"]["mae"] > .02 or change["pixels"] < 400 or change["peak"] < 2:
            raise ValueError(f"Inspect the {name} slider at 0 and 100 percent")
    spot = effects["cleanup"]
    if spot["before"] - spot["after"] < 60:
        raise ValueError("The cleanup did not remove the test spot")


def verify_sliders(port: int, source: Path, work: Path, frames: dict, report: dict, output: Path) -> None:
    stats = report["ui"]["sliders"]
    _check_interactions(stats, frames)
    for name in stats["shots"]:
        with Image.open(output.parent / f"{name}.png") as image:
            if image.size not in ((1440, 900), (2880, 1800)) or np.asarray(image.convert("RGB")).std() < 8:
                raise ValueError("Missing or blank slider snapshot")

    results = report["sliders"] = {"preview": {}, "exports": {}, "matched": {}, "completed": False}
    previews, exports = {}, {}
    # Read every displayed frame before another export can evict an entry.
    for name in _states():
        image = _frame(port, frames[name]["route"])
        if image.size != (720, 960) or np.asarray(image).std() < 20:
            raise ValueError(f"Wrong preview for {name}")
        previews[name] = np.asarray(image)
        results["preview"][name] = _rgb_sha(image)
    for key in CONTROLS:
        for a, b in [(key + "-default", key + "-reset"), ("baseline", key + "-off")]:
            results["matched"][b] = _delta(previews[a], previews[b])
    results["matched"]["cleared"] = _delta(previews["baseline"], previews["cleared"])
    results["preview_effects"] = _effects(previews)
    _write_report(output, report)

    names = ["baseline"] + [f"{key}-{n}" for key in CONTROLS for n in (0, 100)] + ["applied"]
    for name in names:
        print(report["tier"], "export", name, flush=True)
        frame = _export(port, source, work / "deliveries" / name, frames[name]["payload"])
        exports[name] = np.asarray(frame)
        frame.save(output.parent / f"export-{name}.png")
        results["exports"][name] = {
            "rgb": _rgb_sha(frame), "verified": True, "vs_preview": _delta(exports[name], previews[name]),
            "encoded_vs_preview": _delta(_as_preview(frame), previews[name]),
        }
        _write_report(output, report)
    results["export_effects"] = _effects(exports)
    results["pool"] = _inspect_pool(port, report["tier"])
    results["original_unchanged"] = _sha(source) == report["fixtures"][0]
    _write_report(output, report)
    if (
        not results["original_unchanged"] or any(row["mae"] > .02 for row in results["matched"].values())
        # JPEG compression alone can exceed 5 on deliberately noisy input.
        # Keep the raw error above, and require every pixel to match after identical encoding.
        or any(row["encoded_vs_preview"]["pixels"] for row in results["exports"].values())
    ):
        raise ValueError("Inspect the original, slider resets or export fidelity")
    for key in ("preview_effects", "export_effects"):
        _check_effects(results[key])
    results["completed"] = True
    _write_report(output, report)
