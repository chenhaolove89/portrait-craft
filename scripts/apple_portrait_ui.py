"""Compare live portrait controls before a render with the package's final frames."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from apple_export_lab import _frame, _rgb_sha
from apple_slider_lab import _delta
from PIL import Image
from portrait_craft.ai_runtime.apple_check import _write_report

DRAGS = ("white-low", "white-high", "smooth-low", "smooth-high", "auto-low")
SHOTS = ("portrait-base", *DRAGS[:4], "white-final", "white-auto")


def live_scenario(work: Path) -> Path:
    parent = Path(__file__).parent
    base = (parent / "apple_workbench_lab.js").read_text(encoding="utf-8")
    exercise = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
    js = work / "portrait.js"
    js.write_text(f"(trial) => ({base})(trial, ({exercise}))", encoding="utf-8")
    return js


def _check_gestures(live: dict) -> None:
    if (live["blocked"] or [s["name"] for s in live["shots"]] != list(SHOTS)
            or [g["name"] for g in live["gestures"]] != list(DRAGS)):
        raise ValueError("Missing interaction or unexpected blocking overlay")
    for g, value in zip(live["gestures"], [0, 1, 0, 1, 0], strict=True):
        samples = g["inputs"]
        if (g["moves"] < 1 or g["pointerdown"] > g["pointerup"] or len({v for v, _ in samples}) < 2
                or samples[-1][0] != value):
            raise ValueError("Missing trusted slider events")
    shots = live["shots"]
    if (not shots[0]["on"] or not shots[-1]["on"] or any(s["on"] for s in shots[1:-1])
            or any(s["requests"] for s in shots[:5]) or shots[5]["requests"] != 1):
        raise ValueError("Unexpected traffic during manual adjustments")
    requests = [r for r in live["requests"] if r["path"] == "preview"]
    expected = [[1, live["initial"][1]], [0, live["initial"][1]]]
    if (len(requests) < 2 or any(r["status"] != 200 for r in (requests[0], requests[-1]))
            or [requests[0]["values"], requests[-1]["values"]] != expected):
        raise ValueError("Missing manual or automatic render")
    for name, values in zip((SHOTS[0], *SHOTS[-2:]), [live["initial"], *expected], strict=True):
        frame = live["frames"][name]
        if values != frame["values"] or frame["size"] != [720, 960]:
            raise ValueError("Expected the rendered frame for the selected intensity")


def _screens(folder: Path, live: dict) -> dict:
    areas = {}
    for shot in live["shots"]:
        name = shot["name"]
        with Image.open(folder / f"{name}.png") as image:
            if image.size not in ((1440, 900), (2880, 1800)):
                raise ValueError("Unexpected viewport size")
            scale = image.width / 1440
            x, y, w, h = shot["box"]
            # Avoid adjacent UI and status overlays near the edges.
            if w < 200 or h < 300 or x < 0 or y < 0 or x + w > 1440 or y + h > 900:
                raise ValueError("Photo outside viewport")
            box = [round(v * scale) for v in (x + 24, y + 50, x + w - 24, y + h - 50)]
            areas[name] = np.asarray(image.crop(box).convert("RGB"))
        if areas[name].std() < 8:
            raise ValueError("Empty image area")
    results = {
        k: _delta(areas[a], areas[b]) for k, a, b in (
            ("live_white", "white-low", "white-high"), ("live_smooth", "smooth-low", "smooth-high"),
            ("final_white", "white-auto", "white-final"), ("low_to_final", "white-low", "white-auto"),
            ("high_to_final", "white-high", "white-final"),
        )
    }
    if results["final_white"]["pixels"] < 500:
        raise ValueError("Whitening did not change the displayed final render")
    return results


def verify_live(port: int, folder: Path, live: dict, frames: dict, report: dict, output: Path) -> None:
    _check_gestures(live)
    results = _screens(folder, live)
    active = [shot["active"] for shot in live["shots"][1:5]]
    observed = all(active) and all(results[key]["pixels"] > 500 for key in ("live_white", "live_smooth"))
    if set(frames) != {SHOTS[0], *SHOTS[-2:]}:
        raise ValueError("Missing final previews")
    pixels = {}
    for name, route in frames.items():
        if not re.fullmatch(r"/api/preview/frame/[a-zA-Z0-9_-]+", route):
            raise ValueError("Invalid preview route")
        image = _frame(port, route)
        if image.size != (720, 960):
            raise ValueError("Unexpected dimensions")
        pixels[name] = _rgb_sha(image)
    if len(set(pixels.values())) != 3 or pixels["portrait-base"] != report["rgb"]:
        raise ValueError("Final strength change used an incorrect frame")
    # Virtual hosts can lack WebGL. Keep this separate from success of HTTP rendering.
    report["portrait"] = {"screens": results, "webgl_observed": observed, "final_rgb": pixels}
    _write_report(output, report)
    print(report["tier"], "visible WebGL", observed, "screen changes", results, flush=True)
