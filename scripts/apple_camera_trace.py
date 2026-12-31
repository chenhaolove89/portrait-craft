"""Observe Python-side progress in the source engine during the three camera previews."""

from __future__ import annotations

import argparse
import faulthandler
import os
import platform
import re
import socket
import sys
import tempfile
from pathlib import Path

import httpx
from apple_camera_lab import (
    _TEST_SESSION,
    CASES,
    LAB,
    SLOTS,
    ModelManager,
    _fixture,
    _foundation_hashes,
    _previews,
    _sha,
    _starter_recipe,
    _verify_control,
    _write_report,
    is_apple_silicon,
    launched,
    request,
)


def _source(argv):
    from portrait_craft.sidecar_main import main

    with Path(os.environ["PC_CALLS"]).open("wb") as fh:
        # The parent collects function names only after this process exits.
        faulthandler.dump_traceback_later(15, file=fh, repeat=True)
        try:
            return main(argv)
        finally:
            faulthandler.cancel_dump_traceback_later()


def _calls(text):
    """Only retain project or standard-library function identifiers. No files or stack contents."""
    checkpoints = []
    for sample in text.split("Timeout (")[1:]:
        entries = []
        for stack in re.split(r"(?:Thread|Current thread) 0x[0-9a-fA-F]+", sample)[1:]:
            calls = []
            for match in re.finditer(r'File "([^"]+)", line (\d+) in ([a-zA-Z_][\w.]{0,100})', stack):
                path, line, name = match.groups()
                file = Path(path).name
                if not re.fullmatch(r"[a-z_]{1,64}\.py", file):
                    continue
                if "/portrait_craft/" in path or file in {
                    "threading.py", "subprocess.py", "selectors.py", "onnxruntime_inference_collection.py",
                    "base_events.py", "_base.py", "queue.py", "thread.py", "ssl.py",
                }:
                    calls.append(f"{file[:-3]}.{name}@{line}")
            if calls and ("portrait_craft/" in stack or "onnxruntime_inference_collection.py" in stack):
                entries.append(calls[:14])
        checkpoints.append(entries)
    return checkpoints


def _measure(work, tier, mode, fixtures, expected, recipe, report, output):
    work.mkdir()
    models = work / "models"
    for src in (LAB / "models").glob("*/*.onnx"):
        dst = models / src.parent.name / src.name
        dst.parent.mkdir(exist_ok=True, parents=True)
        os.link(src, dst)
    log = work / "stacks.txt"
    env = {
        **os.environ, "PC_CALLS": str(log), "PORTRAIT_CRAFT_MODELS_DIR": str(models),
        "PORTRAIT_CRAFT_DATA_DIR": str(work / "data"), "PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN": "1",
        "PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN": _TEST_SESSION, "PORTRAIT_CRAFT_APPLE_BACKEND": "auto",
        "PORTRAIT_CRAFT_METAL_LUT": "1",
    }
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    current = report if mode == "observed" else report["control"]
    engine = Path(sys.executable).resolve()
    try:
        with (
            launched([sys.executable, __file__, "--source", "--port", str(port), "--data-dir", work / "data"],
                     port, work / "engine.log", env=env, show_log=False) as health,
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
                raise ValueError("Unexpected model selection or missing RAW decoder")
            _previews(port, work, engine, tier, recipe, report, output, fixtures, poll=mode == "observed")
            current["previews_done"] = True
    finally:
        if log.is_file():
            current["stacks"] = _calls(log.read_text(errors="replace"))
            log.unlink()
            _write_report(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--tier", choices=("pro", "ultra"), required=True)
    args = parser.parse_args()
    if not is_apple_silicon() or os.environ.get("GITHUB_ACTIONS") != "true":
        parser.error("Use an isolated Apple Silicon runner")
    out = LAB / "reports/camera-source"
    out.mkdir(parents=True, exist_ok=True)
    output = out / f"{args.tier}.json"
    report = {
        "scope": "source_camera_previews", "product_revision": os.environ["PREVIEW_REV"],
        "revision": os.environ["GITHUB_SHA"], "packaged": False, "physical_device_verified": False,
        "recipe_sha256": _sha(args.recipe), "tier": args.tier, "platform": platform.platform(),
        "exposure": 0.25, "completed": False, "control": {"concurrent_polling": False, "completed": False},
    }
    recipe = _starter_recipe(args.recipe)
    recipe["adjustments"]["color"]["exposure"] = report["exposure"]
    with tempfile.TemporaryDirectory(prefix="pc-source-camera-") as temp:
        work = Path(temp)
        manager = ModelManager(models_dir=LAB / "models", cache_dir=work / "control", strict_commercial_edition=False)
        targets = manager.recommended_models_for_tier(args.tier)
        expected = {slot: targets[slot] for slot in SLOTS}
        if not all(manager.verify_model(key)["verified"] for key in expected.values()):
            raise ValueError("Incomplete pack")
        source = work / "照片 原片"
        source.mkdir()
        fixtures = {source / name: _fixture(source / name) for name in CASES}
        failures = []
        for mode in ("observed", "unpolled"):
            current = report if mode == "observed" else report["control"]
            try:
                _measure(work / mode, args.tier, mode, fixtures, expected, recipe, report, output)
                if mode == "unpolled":
                    current["completed"] = True
            except Exception as exc:
                current["error_type"] = type(exc).__name__
                failures.append(exc)
            _write_report(output, report)
        if failures:
            raise ExceptionGroup("Camera diagnostic failed", failures)
        _verify_control(report)
        report["completed"] = True
        _write_report(output, report)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--source"] and os.environ.get("GITHUB_ACTIONS") == "true":
        sys.exit(_source(sys.argv[2:]))
    main()
