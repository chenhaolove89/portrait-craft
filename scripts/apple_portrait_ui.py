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
CONTROLS = ("gray", "texture", "warmth", "highlight", "shadow", "unify", "white", "smooth")


def live_scenario(work: Path) -> Path:
    parent = Path(__file__).parent
    base = (parent / "apple_workbench_lab.js").read_text(encoding="utf-8")
    observe = (parent / "apple_portrait_canvas.js").read_text(encoding="utf-8")
    exercise = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
    js = work / "portrait.js"
    js.write_text(f"(trial) => ({base})(trial, ({observe})(({exercise})))", encoding="utf-8")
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
    if (len(requests) != 2 or len(live["requests"]) != 2 or shots[-1]["requests"] != 2
            or any(r["status"] != 200 for r in requests) or [r["values"] for r in requests] != expected):
        raise ValueError("Expected exactly one manual and one automatic render")
    drag = live["gestures"][-1]
    held = drag["held"]
    if (drag["from"] != 1 or held["requests"] != 1 or held["box"] != shots[-2]["box"]
            or not requests[0]["end"] <= drag["pointerdown"] <= drag["inputs"][0][1]
            <= drag["inputs"][-1][1] <= held["ms"] - 500
            or not held["ms"] <= held["end"] <= drag["pointerup"] <= requests[1]["ms"]
            <= requests[1]["end"] <= shots[-1]["ms"]):
        raise ValueError("Automatic render must wait for release, even after pausing on a value")
    for name, values in zip((SHOTS[0], *SHOTS[-2:]), [live["initial"], *expected], strict=True):
        frame = live["frames"][name]
        if values != frame["values"] or frame["size"] != [720, 960]:
            raise ValueError("Expected the rendered frame for the selected intensity")


def _photo(path: Path, box: list[float]) -> np.ndarray:
    with Image.open(path) as image:
        if image.size not in ((1440, 900), (2880, 1800)):
            raise ValueError("Unexpected viewport size")
        scale = image.width / 1440
        x, y, w, h = box
        # Avoid adjacent UI and status overlays near the edges.
        if w < 200 or h < 300 or x < 0 or y < 0 or x + w > 1440 or y + h > 900:
            raise ValueError("Photo outside viewport")
        crop = [round(v * scale) for v in (x + 24, y + 50, x + w - 24, y + h - 50)]
        area = np.asarray(image.crop(crop).convert("RGB"))
    if area.std() < 8:
        raise ValueError("Empty image area")
    return area


def _held_controls(folder: Path, live: dict) -> dict:
    """Measure each pair while the mouse button is down and the engine frame is unchanged."""
    gestures = live["extra"] + live["gestures"][:4]
    expected = [f"{k}-{edge}" for k in CONTROLS for edge in ("low", "high")]
    if [g["name"] for g in gestures] != expected:
        raise ValueError("Missing held controls")
    measured = {}
    for key, lo, hi in zip(CONTROLS, gestures[::2], gestures[1::2], strict=True):
        lower = {"texture": .72, "warmth": -1}.get(key, 0)
        for g, goal in ((lo, lower), (hi, 1)):
            held, events = g["held"], g["inputs"]
            if (g["moves"] < 1 or len({x for x, _ in events}) < 2 or events[-1][0] != goal
                    or not g["pointerdown"] <= events[0][1] <= events[-1][1] <= held["ms"] <= held["end"]
                    <= g["pointerup"] <= live["requests"][0]["ms"]
                    or held["requests"] or held["box"] != live["shots"][0]["box"]):
                raise ValueError("Snapshot did not capture a stable held slider")
        a, b = (_photo(folder / (g["name"] + "-held.png"), g["held"]["box"]) for g in (lo, hi))
        change = _delta(a, b)
        active = lo["held"]["active"] and hi["held"]["active"]
        measured[key] = {"webgl": active, "changed": change, "observed": active and change["pixels"] > 500}
    return measured


def _screens(folder: Path, live: dict) -> dict:
    areas = {s["name"]: _photo(folder / (s["name"] + ".png"), s["box"]) for s in live["shots"]}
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


def _repeat(folder: Path, live: dict) -> dict:
    """After two engine renders, can the next manual drag still update this window?"""
    gesture, = live["repeat"]
    held, samples = gesture["held"], gesture["inputs"]
    if (gesture["name"] != "repeat-high" or gesture["from"] != 0 or gesture["moves"] < 1
            or len({x for x, _ in samples}) < 2 or samples[-1][0] != 1
            or not live["shots"][-1]["ms"] <= gesture["pointerdown"] <= samples[0][1] <= samples[-1][1]
            <= held["ms"] <= held["end"] <= gesture["pointerup"]
            or held["box"] != live["shots"][-1]["box"] or held["requests"] != len(live["requests"])):
        raise ValueError("Expected one more manual drag without a new engine frame")
    change = _delta(_photo(folder / "white-auto.png", held["box"]),
                    _photo(folder / "repeat-high-held.png", held["box"]))
    return {"webgl": held["active"], "changed": change, "observed": held["active"] and change["pixels"] > 500}


def verify_live(port: int, folder: Path, live: dict, frames: dict, report: dict, output: Path) -> None:
    _check_gestures(live)
    results = _screens(folder, live)
    active = [shot["active"] for shot in live["shots"][1:5]]
    held = _held_controls(folder, live)
    auto = live["gestures"][-1]["held"]
    photo = _photo(folder / "auto-low-held.png", auto["box"])
    results["auto_held"] = _delta(_photo(folder / "white-final.png", auto["box"]), photo)
    results["auto_to_final"] = _delta(photo, _photo(folder / "white-auto.png", auto["box"]))
    observed = (all(active) and auto["active"] and all(v["observed"] for v in held.values())
                and all(results[key]["pixels"] > 500 for key in ("live_white", "live_smooth", "auto_held")))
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
    report["portrait"] = {"screens": results, "held": held, "webgl_observed": observed, "final_rgb": pixels}
    report["portrait"]["repeat"] = _repeat(folder, live)
    trace = report["ui"]["canvasTrace"]
    print(report["tier"], "WebGL contexts", trace["contexts"], "observer errors", trace["observerErrors"],
          "repeat", report["portrait"]["repeat"], flush=True)
    _write_report(output, report)
    print(report["tier"], "held controls", {k: v["observed"] for k, v in held.items()}, flush=True)
    print(report["tier"], "visible WebGL", observed, "screen changes", results, flush=True)
    if not observed or not report["portrait"]["repeat"]["observed"]:
        raise ValueError("Could not verify all held WebGL controls before and after engine renders")
