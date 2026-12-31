"""Separate cached portrait analysis, model inference and final rendering on a single photograph."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import socket
import sys
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
from apple_export_lab import (
    _TEST_SESSION,
    LAB,
    _rgb_sha,
    _sha,
    _starter_recipe,
    launched,
)
from apple_preview_profile import _foundation_hashes, _record
from apple_slider_lab import marked_portrait
from PIL import Image
from portrait_craft.ai_runtime.apple_check import (
    SLOTS,
    _write_report,
    photo_sample,
    sample_image,
)
from portrait_craft.ai_runtime.cache import AssetMapCache
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.pipeline import RetouchPipeline
from portrait_craft.retouch.clothing import MediaPipeClothingSegmenter
from portrait_craft.retouch.engine import LocalRetouchEngine

# Each request starts from the initial workspace preset. Only the named
# intensity changes, except for an explicit mix with restoration enabled.
BASIC = (
    ("open", None, 0), ("white-0", "skin_whitening", 0), ("white-50", "skin_whitening", .5),
    ("white-100", "skin_whitening", 1), ("white-back", "skin_whitening", .5),
    ("smooth-0", "skin_smoothing", 0), ("smooth-70", "skin_smoothing", .7),
    ("gray-65", "neutral_gray", .65), ("back", None, 0), ("exposure", "exposure", .25),
)
EXTRA = (
    ("only-white-0", "only", 0), ("only-white-50", "only", .5), ("only-white-100", "only", 1),
    ("unify-80", "skin_tone_unify", .8), ("face-60", "face", .6),
    ("ai-skin-40", "ai_skin", 40), ("ai-skin-80", "ai_skin", 80),
    ("denoise-40", "denoise", 40), ("denoise-80", "denoise", 80),
    ("denoise-and-white", "mix", .65), ("denoise-back", "denoise", 40), ("off", None, 0),
)
# Append new points so the original 22 + 10 frames remain directly comparable.
GRADE = (
    ("cool", "warmth_shift", -.65), ("warm", "warmth_shift", .85),
    ("light-0", "highlight_recovery", 0), ("light-85", "highlight_recovery", .85),
)


# Keep the timed comparison focused on warm controls. The full runs above
# already cover costly denoise, UI, and per-face combinations.
PAIRED = (
    BASIC[:2] + (("white-28", "skin_whitening", .28), BASIC[2], ("white-73", "skin_whitening", .73))
    + BASIC[3:] + GRADE + EXTRA[:4]
)


def _plan(large: bool, paired: bool = False) -> tuple:
    if paired:
        if large:
            raise ValueError("Paired measurements use the 720 x 960 fixture")
        return PAIRED
    return BASIC + (() if large else EXTRA) + GRADE


def _settings(initial: dict, field: str | None, value: float) -> dict:
    request = deepcopy(initial)
    adj = request["adjustments"]
    if field == "exposure":
        adj["color"]["exposure"] = value
    elif field == "only":
        strengths = request["strength_overrides"]
        for key, amount in strengths.items():
            if key != "preserve_texture" and type(amount) in (int, float):
                strengths[key] = 0
        strengths["skin_whitening"] = value
        adj["facial_details"]["flyaway_removal"]["enabled"] = False
    elif field == "face":
        request["face_edits"] = [{"face_index": 0, "overrides": {"skin_whitening": value}}]
    elif field == "ai_skin":
        adj["ai_skin"] = value
    elif field in ("denoise", "mix"):
        adj["restore"].update(mode="denoise", strength=value if field == "denoise" else 80)
        if field == "mix":
            request["strength_overrides"]["skin_whitening"] = value
    elif field:
        request["strength_overrides"][field] = value
    return request


@contextmanager
def _trace(row: dict):
    """Time successful methods, including their callees. Never add nested times together."""
    row.update(calls=[], stages={}, maps=[], inpaint=[])

    def timed(method, name):
        @wraps(method)
        def wrapper(*args, **kwargs):
            if name == "inpaint_roi":
                image = args[1] if len(args) > 1 else kwargs["patch_rgb"]
                mask = args[2] if len(args) > 2 else kwargs["mask"]
                caller = sys._getframe(2).f_code.co_name
                row["inpaint"].append({
                    "caller": caller, "shape": list(image.shape), "mode": kwargs.get("engine_mode", "auto"),
                    "image": hashlib.sha256(np.ascontiguousarray(image)).hexdigest(),
                    "mask": hashlib.sha256(np.ascontiguousarray(mask > 0)).hexdigest(),
                })
            start = time.perf_counter()
            value = method(*args, **kwargs)
            elapsed = round((time.perf_counter() - start) * 1000, 3)
            if name == "get":
                slot = args[2] if len(args) > 2 else kwargs["slot"]
                row["maps"].append({"slot": slot, "hit": value is not None, "ms": elapsed})
            else:
                row["stages"].setdefault(name, []).append(elapsed)
            return value

        return wrapper

    with ExitStack() as stack:
        stack.enter_context(_record(row["calls"]))
        for cls, names in (
            (AssetMapCache, ("get",)),
            (RetouchPipeline, ("_build_fit_entry",)),
            (LocalRetouchEngine, ("analyze", "analyze_bodies", "retouch")),
            (MediaPipeClothingSegmenter, ("matte",)),
            (LocalComputeProvider, ("retouch_precision", "_skin_layers", "color_grade_precision")),
            (HeavyAIVisionSuite, ("detect_faces", "predict_face_parsing_for_crop", "predict_human_parsing",
                                  "predict_face_demographics", "predict_matte", "restore_image_tiled", "inpaint_roi")),
        ):
            for name in names:
                stack.enter_context(patch.object(cls, name, timed(getattr(cls, name), name)))
        yield


def _validate_reuse(steps: dict[str, dict]) -> None:
    # Prove a real cold inpaint, then cache hits on three distinct new values.
    cold = steps["open"]
    if not any(c["action"] == "run" and c["model"] == "lama_fp32.onnx" for c in cold["calls"]):
        raise ValueError("Missing initial LaMa inference")
    for name in ("white-0", "white-50", "white-100"):
        row = steps[name]
        hits = [m["hit"] for m in row["maps"] if m["slot"] == "inpaint"]
        if (not hits or not all(hits) or row["stages"].get("analyze")
                or any(c["model"] == "lama_fp32.onnx" for c in row["calls"])):
            raise ValueError(f"Face analysis or LaMa not reused at {name}")
    for name in ("only-white-50", "only-white-100", "white-back", "exposure", *(s[0] for s in GRADE)):
        if name in steps and steps[name]["calls"]:
            raise ValueError(f"Unnecessary model calls at {name}")
    for name, _, _ in GRADE:
        stages = steps[name]["stages"]
        if not stages.get("color_grade_precision") or stages.get("retouch_precision"):
            raise ValueError(f"Expected only grading at {name}")


def _validate(rows: list[dict], large: bool, traced: bool, *, paired: bool = False) -> None:
    plan = _plan(large, paired)
    if [r["step"] for r in rows] != [name for name, _, _ in plan]:
        raise ValueError("Incomplete portrait adjustments")
    by_name = {r["step"]: r for r in rows}
    if any(r["ms"] <= 0 or r["faces"] < 1 for r in rows):
        raise ValueError("Missing preview or face")
    if traced:
        cold = rows[0]
        if not cold["stages"].get("analyze") or not any(c["action"] == "run" for c in cold["calls"]):
            raise ValueError("No initial analysis or inference events")
        if any(not {"calls", "stages", "maps"} <= r.keys() for r in rows):
            raise ValueError("Trace data missing")
        _validate_reuse(by_name)
    for a, b in (("white-50", "white-back"), ("open", "back"), ("open", "off"), ("denoise-40", "denoise-back")):
        if b in by_name and by_name[a]["rgb"] != by_name[b]["rgb"]:
            raise ValueError(f"Changed image on returning to {a}")
    for a, b in (("white-0", "white-50"), ("white-50", "white-100"), ("smooth-0", "smooth-70"),
                 ("only-white-0", "only-white-100"), ("open", "exposure"),
                 ("cool", "warm"), ("light-0", "light-85"),
                 ("denoise-40", "denoise-80"), ("denoise-80", "denoise-and-white")):
        if b in by_name and by_name[a]["rgb"] == by_name[b]["rgb"]:
            raise ValueError(f"No effect on adjusting {b}")


def _group_adjustments(client, folder: Path, initial: dict, *, traced: bool) -> dict:
    """Exercise the darker and brighter faces separately, then restore the first frame."""
    left = sample_image(0, 900)
    right = np.clip(np.rint(left[:, ::-1].astype(np.float32) * 1.15), 0, 255).astype(np.uint8)
    source = folder / "双人.png"
    Image.fromarray(np.concatenate((left, right), axis=1)).save(source)
    result = {"fixture": _sha(source), "steps": []}
    targets: list[int] = []
    for name in ("start", "all", "left", "right", "back"):
        payload = {**_settings(initial, "only", .14), "input_path": str(source)}
        if name == "all":
            payload["strength_overrides"]["skin_tone_unify"] = 1
        elif name in ("left", "right"):
            face_index = targets[0 if name == "left" else 1]
            payload["face_edits"] = [{"face_index": face_index, "overrides": {"skin_tone_unify": 1}}]
        row = {"step": name}
        with _trace(row) if traced else nullcontext():
            start = time.perf_counter()
            route = "/edit/preview?delivery=url" + ("" if name == "start" else "&include_semantic_mask=false")
            response = client.post(route, json=payload)
            row["ms"] = round((time.perf_counter() - start) * 1000, 3)
        view = response.raise_for_status().json()
        faces = sorted(view["face_diagnostics"], key=lambda face: face["box"]["x"])
        if view["source_size"] != [1350, 900] or view["faces"] != 2 or len(faces) != 2:
            raise ValueError("Expected both faces on the project fixture")
        identifiers = [f["face_index"] for f in faces]
        if not targets:
            targets = identifiers
        if targets != identifiers or len(set(targets)) != 2 or not faces[0]["box"]["x"] < .5 < faces[1]["box"]["x"]:
            raise ValueError("Unstable face mapping")
        row["group_lift"] = [f.get("whitening_group_lift") for f in faces]
        if (not row["group_lift"][0] or min(row["group_lift"][0]) <= 0
                or any(f.get("child_safe") or len(f["whitening_curve"]) != 4 for f in faces)):
            raise ValueError("Missing sampled response for the eligible darker face")
        with Image.open(io.BytesIO(client.get(view["after"]).raise_for_status().content)) as frame:
            if frame.size != (1350, 900):
                raise ValueError("Unexpected two-face preview size")
            row["halves"] = [_rgb_sha(frame.crop((x, 0, x + 675, 900))) for x in (0, 675)]
        result["steps"].append(row)
    _validate_group(result, traced)
    return result


def _validate_group(report: dict, traced: bool) -> None:
    rows = report["steps"]
    if [row["step"] for row in rows] != ["start", "all", "left", "right", "back"]:
        raise ValueError("Incomplete two-face comparison")
    if traced and (not rows[0]["stages"].get("analyze") or any(
        r["calls"] or r["stages"].get("analyze") for r in rows[1:]
    )):
        raise ValueError("Expected one analysis and no further model calls for isolated skin controls")
    base, both, left, right, back = (r["halves"] for r in rows)
    if (base != back or base[0] == both[0] or base[1] == both[1]
            or left != [both[0], base[1]] or right != [base[0], both[1]]):
        raise ValueError("One face changed the other or was not adjusted")


def _sequence(client, file: Path, initial: dict, report: dict, output: Path, *, traced: bool) -> None:
    large = report["large"]
    rows = report["steps"] = []
    frame_size = (960, 1440) if large else (720, 960)
    paired = report["scope"] == "paired_portrait_reuse"
    for name, field, amount in _plan(large, paired):
        payload = {**_settings(initial, field, amount), "input_path": str(file)}
        row = {"step": name}
        route = "/edit/preview?delivery=url" + ("" if name == "open" else "&include_semantic_mask=false")
        with _trace(row) if traced else nullcontext():
            start = time.perf_counter()
            response = client.post(route, json=payload)
            row["ms"] = round((time.perf_counter() - start) * 1000, 3)
        view = response.raise_for_status().json()
        if (not view["after"].startswith("/api/preview/frame/") or view["full_resolution_roi"]
                or view["source_size"] != ([4000, 6000] if large else [720, 960])):
            raise ValueError("Not a fit preview of the requested portrait")
        bits = client.get(view["after"]).raise_for_status().content
        with Image.open(io.BytesIO(bits)) as frame:
            image = frame.convert("RGB")
        if image.size != frame_size or np.ptp(np.asarray(image)) < 64:
            raise ValueError("Unexpected portrait frame")
        box = (330, 380, 610, 652) if large else (221, 228, 481, 497)
        row.update(rgb=_rgb_sha(image), face_mean=round(float(np.asarray(image.crop(box)).mean()), 4),
                   mask_key=view.get("semantic_mask_key"), faces=view["faces"])
        if name in ("white-0", "white-50", "white-100") and not traced and not paired:
            image.save(output.with_name(output.stem + "-" + name + ".png"))
        rows.append(row)
        _write_report(output, report)
        log = dict(Counter((event["action"], event["model"]) for event in row.get("calls", [])))
        print(report["tier"], "source" if traced else "package", name, row["ms"], log, flush=True)
    if not large and not paired:
        report["group"] = _group_adjustments(client, file.parent, initial, traced=traced)
    pool = client.get("/system/acceleration").raise_for_status().json()["pool"]
    report.update(oom=pool["oom_events"], fallback=pool["last_fallback_reason"])
    if report["oom"] or report["fallback"] or _sha(file) != report["fixture"]:
        raise ValueError("Runtime fallback, OOM or changed source")
    _validate(rows, large, traced, paired=paired)
    report["completed"] = True
    _write_report(output, report)


@contextmanager
def _client(work: Path, manager: ModelManager, engine: Path | None):
    headers = {"X-Review-Admin-Token": _TEST_SESSION}
    data = work / "data"
    if engine is None:
        from fastapi.testclient import TestClient
        from portrait_craft.api.app import create_app
        from portrait_craft.runtime import create_container

        local = LocalComputeProvider(model_manager=manager, strict_commercial_edition=False)
        bundle = create_container(data_dir=data, read_roots=[work], write_roots=[work],
                                  local_compute=local, edition="personal", server_mode="all-in-one")
        local.vision_suite.cloud_bridge = None
        app = create_app(bundle, review_admin_token=_TEST_SESSION, require_admin_token=True)
        with TestClient(app, headers=headers, client=("127.0.0.1", 50000)) as client:
            yield client
        return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN": "1", "PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN": _TEST_SESSION}
    with (
        launched([engine, "--port", str(port), "--data-dir", data], port, work / "sidecar.log", env=env, show_log=False),
        httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=headers, timeout=1200, trust_env=False) as client,
    ):
        yield client


def _run(
    folder: Path, recipe: Path, tier: str, output: Path, *,
    engine: Path | None = None, large: bool = False, paired_product: str | None = None,
):
    models = folder / "models"
    manager = ModelManager(models_dir=models, cache_dir=folder / "cache", strict_commercial_edition=False)
    expected = manager.recommended_models_for_tier(tier)
    if any(not manager.verify_model(expected[slot])["verified"] for slot in SLOTS):
        raise ValueError("Incomplete or invalid model pack")
    file = folder / "人像.jpg"
    if large:
        Image.fromarray(photo_sample()).save(file, quality=95, subsampling=0)
    else:
        marked_portrait(file)
    report = {
        "scope": "paired_portrait_reuse" if paired_product else "fit_portrait_reuse",
        "revision": os.getenv("GITHUB_SHA"), "product": paired_product or os.getenv("PREVIEW_REV"),
        "engine": _sha(engine) if engine else None, "tier": tier, "large": large, "fixture": _sha(file),
        "recipe": _sha(recipe), "physical_device_verified": False, "platform": platform.platform(),
        "completed": False,
    }
    with _client(folder, manager, engine) as client:
        config = client.post("/system/acceleration", json={
            "tier_override": tier, "execution_mode": "serial", "model_preference": "quality",
        }).raise_for_status().json()
        if (config["hardware"]["effective_tier"] != tier
                or any(config["slots"][s]["active_model_id"] != expected[s] for s in SLOTS)):
            raise ValueError("Model selection mismatch")
        report.update(models={s: expected[s] for s in SLOTS}, foundation=_foundation_hashes(client),
                      chip=config["hardware"]["gpu"]["name"], ram_mb=config["hardware"]["ram_total_mb"])
        _sequence(client, file, _starter_recipe(recipe), report, output, traced=engine is None)


def _compare(a: dict, b: dict) -> None:
    if not a["completed"] or not b["completed"] or a["engine"] or not b["engine"]:
        raise ValueError("Expected complete source and package reports")
    for key in ("tier", "large", "product", "revision", "fixture", "recipe", "foundation", "models", "chip", "ram_mb"):
        if a[key] != b[key]:
            raise ValueError(f"Mismatched {key}")
    _validate(a["steps"], a["large"], True)
    _validate(b["steps"], b["large"], False)
    if not a["large"]:
        _validate_group(a["group"], True)
        _validate_group(b["group"], False)
        if a["group"]["fixture"] != b["group"]["fixture"] or any(
            src["halves"] != pkg["halves"] or src["group_lift"] != pkg["group_lift"]
            for src, pkg in zip(a["group"]["steps"], b["group"]["steps"], strict=True)
        ):
            raise ValueError("Two-face results differ between source and package")
    for src, pkg in zip(a["steps"], b["steps"], strict=True):
        if src["rgb"] != pkg["rgb"] or src["faces"] != pkg["faces"]:
            raise ValueError(f"Source and package differ at {src['step']}")


def _compare_paired(reports: list[dict], before: tuple[str, str], after: tuple[str, str]) -> None:
    """Check interleaved cold starts before interpreting the warm request times."""
    if (len(reports) != 4 or before[0] == after[0] or before[1] == after[1]
            or [(r["product"], r["engine"]) for r in reports] != [before, after, after, before]):
        raise ValueError("Expected two distinct verified packages, in A B B A order")
    for run in reports:
        if (not run["completed"] or run["oom"] or run["fallback"] or run["scope"] != "paired_portrait_reuse"
                or any(run[k] != reports[0][k] for k in (
                    "tier", "revision", "fixture", "recipe", "foundation", "models", "platform", "chip", "ram_mb",
                ))):
            raise ValueError("Different paired workloads or invalid execution")
        _validate(run["steps"], run["large"], False, paired=True)
        for ref, row in zip(reports[0]["steps"], run["steps"], strict=True):
            if ref["rgb"] != row["rgb"] or ref["faces"] != row["faces"]:
                raise ValueError(f"Different paired output for {row['step']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("pro", "ultra"), required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--packaged", action="store_true")
    parser.add_argument("--pair-leg", type=int, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    if not is_apple_silicon() or os.getenv("GITHUB_ACTIONS") != "true":
        parser.error("Use an isolated Apple Silicon runner")
    engine = Path(os.environ["PREVIEW_ENGINE"]) if args.packaged else None
    if engine and _sha(engine) != os.environ["ENGINE_SHA"]:
        raise ValueError("Different engine")
    if args.pair_leg and (not engine or args.large):
        parser.error("Paired comparison requires --packaged without --large")
    output = LAB / "reports/retouch"
    output.mkdir(parents=True, exist_ok=True)
    label = ("24mp" if args.large else "fit") + ("-packaged" if engine else "-source")
    with tempfile.TemporaryDirectory(prefix="pc-adjust-") as tmp:
        work = Path(tmp).resolve()
        models = work / "models"
        for src in (LAB / "models").glob("*/*.onnx"):
            dest = models / src.parent.name / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dest)
        os.environ.update(PORTRAIT_CRAFT_MODELS_DIR=str(models), PORTRAIT_CRAFT_DATA_DIR=str(work / "data"),
                          PORTRAIT_CRAFT_APPLE_BACKEND="auto", PORTRAIT_CRAFT_METAL_LUT="1")
        target = output / f"{args.tier}-{label}.json"
        if args.pair_leg:
            target = output / f"{args.tier}-pair-{args.pair_leg}.json"
            _run(work, args.recipe, args.tier, target, engine=engine, paired_product=os.environ["PREVIEW_REV"])
            if args.pair_leg == 4:
                runs = [json.loads((output / f"{args.tier}-pair-{i}.json").read_text(encoding="utf8"))
                        for i in range(1, 5)]
                _compare_paired(runs, (os.environ["PREVIOUS_REV"], os.environ["PREVIOUS_SHA"]),
                                (os.environ["CANDIDATE_REV"], os.environ["CANDIDATE_SHA"]))
            return
        _run(work, args.recipe, args.tier, target, engine=engine, large=args.large)
        if engine:
            source = target.with_name(target.name.replace("-packaged.", "-source."))
            _compare(json.loads(source.read_text(encoding="utf8")), json.loads(target.read_text(encoding="utf8")))


if __name__ == "__main__":
    main()
