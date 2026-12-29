"""Drive a rebuilt desktop workbench against the verified Mac package on a clean runner."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import tempfile
from pathlib import Path

import httpx
import numpy as np
from apple_client_lab import _fixtures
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
from portrait_craft.ai_runtime.apple_check import SLOTS, _write_report
from portrait_craft.ai_runtime.coreml import is_apple_silicon

SITE = LAB.parents[2] / "apps/desktop/dist"
OUT = LAB / "reports/workbench"
SIZES = {"pro": 2789457019, "ultra": 5365910441}
TIERS = {"pro": ("T0", "T2", 14), "ultra": ("T2", "T4", 5)}


def _check_ui(ui: dict, tier: str) -> None:
    previous, code, count = TIERS[tier]
    required = ["settings", "ready", "gallery", "preview"]
    if tier == "pro":
        required.insert(0, "first")
    if (
        not ui["completed"] or ui["errors"] or ui["tier"] != tier or ui["snapshots"] != required
        or ui["steps"][-1]["name"] != "done"
        or not ui["initial"].startswith(previous) or not ui["selected"].startswith(code)
        or not ui["cta"].startswith(f"一键下载 {code} 推荐包 ({count} ·")
        or ui["profiles"] != [f"建议 {gb} GB 统一内存" for gb in (8, 12, 16, 24, 32)]
        or ui["execution"] != "严格串行" or ui["rows"] != 14 or "全部 14 项" not in ui["ready"]
        or ui["imported"] != 3 or ui["size"] != [720, 960]
        or min(ui["download_ms"], ui["preview_ms"]) <= 0
    ):
        raise ValueError("The production workbench did not reach the expected state")


def _catalog(port: int, tier: str, previous: dict) -> dict:
    info = request(port, "/api/models")
    accel = info["acceleration"]
    config = accel["runtime_config"]
    if (
        Path(accel["models_dir"]).resolve() != (LAB / "models").resolve()
        or accel["hardware"]["effective_tier"] != tier or config["tier_override"] != tier
        or config["model_preference"] != "quality" or config["execution_mode"] != "serial"
    ):
        raise ValueError("Unexpected model center settings")
    targets = [m for m in info["models"]
               if m["runtime"] == "onnx" and m["slot"] in SLOTS and m["recommended_for_current_tier"]]
    models = {m["slot"]: m["id"] for m in targets}
    digests = {m["id"]: m["sha256"] for m in targets}
    files = sum(1 + len(m["auxiliary_files"]) for m in targets)
    reused = sorted(set(digests) & set(previous))
    size = sum(m["disk_bytes"] for m in targets)
    if (
        set(models) != set(SLOTS) or len(targets) != 14 or len(digests) != 14 or files != 16
        or size != SIZES[tier] or len(reused) != 14 - TIERS[tier][2]
        or any(previous[k] != digests[k] for k in reused)
    ):
        raise ValueError("Weights disagree with the recommended pack")
    for m in targets:
        key = m["id"]
        if not m["installed"] or not m["active_for_slot"] or accel["slots"][m["slot"]]["active_model_id"] != key:
            raise ValueError("Model was downloaded but not selected")
        verification = request(port, f"/api/models/{key}/verify", {})
        aux = verification.get("auxiliary_files", [])
        if (
            not verification["verified"] or verification["actual_sha256"] != digests[key]
            or len(aux) != len(m["auxiliary_files"]) or not all(a["verified"] for a in aux)
        ):
            raise ValueError("Model verification failed")
    return {"models": models, "digests": digests, "files": files, "bytes": size, "reused": reused}


def _render(exe: Path, work: Path, port: int, report: dict, output: Path) -> None:
    tier = report["tier"]
    folder = output.parent
    photos = _fixtures(work)
    args = {"port": port, "tier": tier, "key": _TEST_SESSION, "photos": [str(f) for f in photos]}
    report["fixtures"] = [_sha(f) for f in photos]
    _write_report(output, report)
    scenario = Path(__file__).with_suffix(".js")
    process = subprocess.run(
        [exe, SITE, scenario, folder], input=json.dumps(args).encode(), stdout=subprocess.PIPE,
        check=True, timeout=2850,
    )
    ui = json.loads(process.stdout)
    route = ui.pop("route", "")
    report["ui"] = ui
    _write_report(output, report)
    print(tier, "last step", ui["steps"][-1]["name"] if ui["steps"] else "boot", "errors", ui["errors"])
    _check_ui(ui, tier)
    for shot in ui["snapshots"]:
        with Image.open(folder / f"{shot}.png") as image:
            if image.size not in ((1440, 900), (2880, 1800)) or np.asarray(image.convert("RGB")).std() < 8:
                raise ValueError("Blank or incorrectly sized workbench snapshot")
    image = _frame(port, route)
    if list(image.size) != ui["size"] or np.asarray(image).std() < 20:
        raise ValueError("Incorrect preview frame")
    report["rgb"] = _rgb_sha(image)
    report["pool"] = _inspect_pool(port, tier)
    if report["fixtures"] != [_sha(f) for f in photos]:
        raise ValueError("Source image changed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--engine-sha256", required=True)
    args = parser.parse_args()
    if not is_apple_silicon() or os.getenv("GITHUB_ACTIONS") != "true":
        parser.error("Use an isolated Apple Silicon lab")
    contents = args.app.resolve(strict=True) / "Contents"
    engine = contents / "MacOS/portrait-craft-backend"
    run("codesign", "--verify", "--deep", "--strict", args.app)
    if (_sha(engine) != args.engine_sha256
            or (contents / "Resources/portrait-craft-revision.txt").read_text().strip() != args.revision):
        raise ValueError("Candidate identity mismatch")
    models = LAB / "models"
    if models.exists() and any(models.iterdir()):
        raise ValueError("Expected an empty model directory on a fresh runner")
    with tempfile.TemporaryDirectory(prefix="PC-Workbench-", dir="/tmp") as tmp:
        root = Path(tmp).resolve()
        data = root / "app"
        env = {
            **os.environ, "PORTRAIT_CRAFT_MODELS_DIR": str(models), "PORTRAIT_CRAFT_DATA_DIR": str(data),
            "PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN": "1", "PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN": _TEST_SESSION,
            "PORTRAIT_CRAFT_APPLE_BACKEND": "auto", "PORTRAIT_CRAFT_METAL_LUT": "1",
        }
        previous = {}
        for tier in TIERS:
            folder = OUT / tier
            folder.mkdir(parents=True)
            work = root / tier
            work.mkdir()
            output = folder / f"{tier}.json"
            report = {
                "scope": "webkit_production_workbench", "revision": args.revision,
                "engine_sha256": args.engine_sha256, "scenario_revision": os.environ["GITHUB_SHA"],
                "platform": platform.platform(), "tier": tier, "completed": False, "tested_at_target_memory": False,
                "dist_index_sha256": _sha(SITE / "index.html"),
            }
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            with (
                launched([engine, "--port", str(port), "--data-dir", data], port, work / "engine.log",
                         env=env, show_log=False) as health,
                httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"X-Review-Admin-Token": _TEST_SESSION},
                             timeout=180, trust_env=False) as client,
            ):
                report["version"] = health["version"]
                report["foundation"] = _foundation_hashes(client)
                hw = request(port, "/system/acceleration")["hardware"]
                report.update(chip=hw["gpu"]["name"], ram_mb=hw["ram_total_mb"])
                _render(args.client, work, port, report, output)
                report["catalog"] = _catalog(port, tier, previous)
                previous = report["catalog"]["digests"]
            report["completed"] = True
            _write_report(output, report)


if __name__ == "__main__":
    main()
