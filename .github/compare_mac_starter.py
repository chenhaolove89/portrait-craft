"""Cross-check the seven default-edit frames from the same DMG on both systems."""

import argparse
import json
import re
from pathlib import Path

from compare_mac_exports import _latest, _preview_data

STEPS = ("preview", "exposure", "export")
NAVIGATION = ("nose", "knit", "switch", "return")
FRAMES = ("preview", "exposure", *NAVIGATION, "export")
SIZES = ([960, 1440], [960, 1440], [750, 900], [750, 900], [720, 960], [960, 1440], [4000, 6000])


def frames(data: dict, tier: str, installation: dict) -> tuple[dict, dict]:
    if (
        data["completed"] is not True or data["tier"] != tier or data["preset"] != "natural_family"
        or data["denoise"] is not False or data["source_size"] != [4000, 6000]
        or any(data[k] != installation[k] for k in ("revision", "engine_sha256", "platform"))
        or tuple(row["name"] for row in data["steps"]) != STEPS
        or tuple(row["name"] for row in data["navigation"]) != NAVIGATION
    ):
        raise ValueError("Invalid default edit, engine or system")
    rows = {r["name"]: r for r in (*data["steps"], *data["navigation"])}
    export = rows["export"]
    if not export["source_unchanged"] or export["warning_count"] or export["maps"]["restored_rgb"]:
        raise ValueError("Unexpected export or denoising")
    inputs = {k: data[k] for k in ("source_sha256", "recipe_sha256", "selected")}
    inputs["switch"] = rows["switch"]["source_sha256"]
    inputs["alpha"] = _preview_data(data)["alpha"]
    if not all(re.fullmatch("[0-9a-f]{64}", inputs[k]) for k in ("source_sha256", "recipe_sha256", "switch")):
        raise ValueError("Missing source or recipe digest")
    for name in ("nose", "knit"):
        inputs[name] = rows[name]["box"]
    pixels = {}
    for name, size in zip(FRAMES, SIZES, strict=True):
        row = rows[name]
        digest = row["decoded_rgb_sha256"]
        if (
            row["size"] != size or not re.fullmatch("[0-9a-f]{64}", digest)
            or row["oom"] or row["fallback"] or row["denoise"]
        ):
            raise ValueError(f"Invalid {name} frame")
        pixels[name] = digest
    if pixels["preview"] == pixels["exposure"] or pixels["return"] != pixels["exposure"]:
        raise ValueError("Exposure missing or returning to a different image")
    return inputs, pixels


def compare(folder: Path, exports: dict) -> dict:
    if exports["all_pixels_equal"] is not True or len(exports["attempts"]) != 2:
        raise ValueError("Finish the two-system export comparison first")
    results = {}
    editors = [(spec, _latest(folder, spec)) for spec in ("", "-current")]
    if {d["install"]["platform"]: d["attempt"] for _, d in editors} != exports["attempts"]:
        raise ValueError("Expected the same two editor attempts")
    for tier in ("pro", "ultra"):
        both = []
        for suffix, editor in editors:
            install, attempt = editor["install"], editor["attempt"]
            if not install["completed"] or any(install[k] != exports[k] for k in ("revision", "engine_sha256")):
                raise ValueError("Unexpected editor installation")
            report = folder / f"starter-{tier}{suffix}-{attempt}" / f"{tier}.json"
            both.append(frames(json.loads(report.read_text(encoding="utf8")), tier, install))
        (left_inputs, left), (right_inputs, right) = both
        if left_inputs != right_inputs:
            raise ValueError("Different sources, recipes, regions or model selections")
        results[tier] = {name: left[name] == right[name] for name in FRAMES}
    return {
        "revision": exports["revision"], "engine_sha256": exports["engine_sha256"],
        "attempts": exports["attempts"], "frames": results,
        "all_pixels_equal": all(all(row.values()) for row in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("export_check", type=Path)
    args = parser.parse_args()
    result = compare(args.folder, json.loads(args.export_check.read_text(encoding="utf8")))
    print(json.dumps(result, indent=2))
    if not result["all_pixels_equal"]:
        raise SystemExit("Default edit frames differ across systems. Inspect them before distribution.")
