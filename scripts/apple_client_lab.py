"""Exercise the desktop TypeScript client in WebKit with a verified Mac bundle and project photos."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import cv2
import httpx
import numpy as np
from apple_export_lab import (
    _TEST_SESSION,
    LAB,
    _frame,
    _inspect_pool,
    _rgb_sha,
    _sha,
    launched,
    request,
    run,
)
from apple_preview_profile import _foundation_hashes
from PIL import Image
from portrait_craft.ai_runtime.apple_check import SLOTS, _write_report, sample_image
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.mlx_provider import MLX

OUT = LAB / "reports/client"
SEQUENCE = [(0, 0), (0, 0.25), (1, 0), (0, 0.25)]


def _fixtures(work: Path) -> list[Path]:
    folder = work / "智能选片 样片"
    folder.mkdir()
    image = sample_image(0, 960)
    frames = (
        ("01 原图.jpg", image),
        ("02 暗部.jpg", cv2.convertScaleAbs(image[:, ::-1], alpha=0.68)),
        ("03 虚焦.jpg", cv2.GaussianBlur(image, (21, 21), 5.0)),
    )
    paths = []
    for name, rgb in frames:
        file = folder / name
        Image.fromarray(rgb).save(file, quality=94)
        paths.append(file)
    return paths


def _check_selection(first: dict, repeat: dict) -> None:
    for cached, data in ((False, first), (True, repeat)):
        progress = data["steps"]
        photos = data["photos"]
        if (
            not progress or progress[-1] != 3 or progress[0] < 0 or progress != sorted(set(progress))
            or data["ms"] < 0 or [p["index"] for p in photos] != [0, 1, 2]
            or any(p["cached"] is not cached or p["size"] != [720, 960] or not 0 <= p["score"] <= 100 for p in photos)
            or photos[0]["faces"] != 1 or photos[1]["faces"] != 1
            or any(g["best"] not in g["indices"] for g in data["groups"])
            or sorted(i for g in data["groups"] for i in g["indices"]) != [0, 1, 2]
        ):
            raise ValueError("Incorrect progress, input, grouping or culling cache")
    if first["groups"] != repeat["groups"] or [
        {**p, "cached": True} for p in first["photos"]
    ] != repeat["photos"]:
        raise ValueError("Culling decisions changed on repeat")


def _check_views(views: list[dict]) -> None:
    if [(v["index"], v["exposure"]) for v in views] != SEQUENCE:
        raise ValueError("Incorrect editor sequence")
    for item in views:
        if (
            item["source"] != [720, 960] or item["faces"] != 1 or item["ms"] <= 0
            or item["size"] != item["source"] or item["before"] == item["after"]
        ):
            raise ValueError("Unexpected preview metadata")
    first, brighter, other, back = views
    if (
        first["before"] != brighter["before"] or other["before"] == first["before"]
        or brighter["mean"] <= first["mean"] + 1
        or (brighter["before"], brighter["after"]) != (back["before"], back["after"])
    ):
        raise ValueError("Exposure, switch or return produced an unexpected frame")


def _embedding_hashes(work: Path) -> list[str]:
    hashes = []
    for path in sorted((work / "cache/maps").glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if data.files != ["embedding"]:
                continue
            vector = data["embedding"]
            if vector.ndim != 1 or not np.isfinite(vector).all() or abs(np.linalg.norm(vector) - 1) > 0.01:
                raise ValueError("Invalid culling vector")
            hashes.append(hashlib.sha256(vector.tobytes()).hexdigest())
    return sorted(hashes)


def _client(exe: Path, port: int, work: Path, report: dict, output: Path) -> None:
    tier = report["tier"]
    photos = _fixtures(work)
    args = {"port": port, "tier": tier, "key": _TEST_SESSION, "inputs": [str(f) for f in photos]}
    report["fixtures"] = [_sha(f) for f in photos]
    _write_report(output, report)
    result = subprocess.run(
        [exe], input=json.dumps(args).encode(), stdout=subprocess.PIPE, check=True, timeout=3000,
    )
    raw = json.loads(result.stdout)
    if raw["tier"] != tier or raw["version"] != report["version"]:
        raise ValueError("Client used a different engine")
    views = []
    for v in raw.pop("views"):
        images = []
        for frame in v.pop("frames"):
            image = _frame(port, frame["route"])
            if list(image.size) != frame["size"]:
                raise ValueError("WebKit and PIL disagree on dimensions")
            images.append(image)
        before, after = images
        views.append({
            **v, "before": _rgb_sha(before), "after": _rgb_sha(after),
            "mean": float(np.asarray(after).mean()), "size": list(after.size),
        })
    state = request(port, "/system/acceleration")
    report.update(
        **raw, views=views, final=_inspect_pool(port, tier), embeddings=_embedding_hashes(work),
        chip=state["hardware"]["gpu"]["name"], ram_mb=state["hardware"]["ram_total_mb"],
    )
    _write_report(output, report)
    pack = raw["catalog"]
    expected = report["models"]
    if (
        pack["installed"] != len(expected) or not pack["ready"] or pack["recommended"] != expected
        or pack["bytes"] != report["expected_bytes"] or pack["files"] != 16
        or any(expected[s] != state["slots"][s]["active_model_id"] for s in SLOTS)
    ):
        raise ValueError("Client and package model sets do not match")
    _check_selection(raw["first"], raw["warmed"])
    _check_views(views)
    if raw["afterCulling"].get(expected["culling_iq"]) != MLX or len(set(report["embeddings"])) < 3:
        raise ValueError("Missing measured SigLIP session or distinct embedding caches")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--tier", choices=("pro", "ultra"), required=True)
    args = parser.parse_args()
    if not is_apple_silicon() or os.getenv("GITHUB_ACTIONS") != "true":
        parser.error("Use the Apple Silicon lab")
    contents = args.app.resolve(strict=True) / "Contents"
    engine = contents / "MacOS/portrait-craft-backend"
    run("codesign", "--verify", "--deep", "--strict", args.app)
    if (_sha(engine) != args.engine_sha256
            or (contents / "Resources/portrait-craft-revision.txt").read_text().strip() != args.revision):
        raise ValueError("Candidate identity mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / f"{args.tier}.json"
    report = {
        "scope": "webkit_desktop_client", "revision": args.revision, "engine_sha256": args.engine_sha256,
        "scenario_revision": os.environ["GITHUB_SHA"], "tier": args.tier, "platform": platform.platform(),
        "completed": False, "tested_at_target_memory": False,
    }
    with tempfile.TemporaryDirectory(prefix="pc-client-") as tmp:
        work = Path(tmp).resolve()
        models = work / "models"
        manager = ModelManager(models_dir=LAB / "models", cache_dir=work / "control", strict_commercial_edition=False)
        targets = manager.recommended_models_for_tier(args.tier)
        report["models"] = {s: targets[s] for s in SLOTS}
        expected_bytes = 0
        for key in report["models"].values():
            if not manager.verify_model(key)["verified"]:
                raise ValueError("Missing verified model")
            spec = manager.catalog.get(key)
            for weight in (spec, *spec.auxiliary_files):
                source = (LAB / "models" / key / weight.filename)
                if source.stat().st_size != weight.size_bytes:
                    raise ValueError("Invalid weight file size")
                dest = models / key / weight.filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source, dest)
                except OSError:
                    shutil.copyfile(source, dest)
                expected_bytes += weight.size_bytes
        report["expected_bytes"] = expected_bytes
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
            report["version"] = health["version"]
            _client(args.client, port, work, report, output)
        report["completed"] = True
        _write_report(output, report)


if __name__ == "__main__":
    main()
