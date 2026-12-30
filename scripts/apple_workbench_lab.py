"""Drive a rebuilt desktop workbench against the verified Mac package on a clean runner."""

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
from apple_portrait_ui import live_scenario, verify_live
from apple_preview_profile import _foundation_hashes
from apple_slider_lab import marked_portrait, verify_sliders
from apple_slider_lab import scenario as slider_scenario
from PIL import Image
from portrait_craft.ai_runtime.apple_check import SLOTS, _write_report, photo_sample
from portrait_craft.ai_runtime.coreml import is_apple_silicon

SITE = LAB.parents[2] / "apps/desktop/dist"
OUT = LAB / "reports/workbench"
SIZES = {"pro": 2789457019, "ultra": 5365910441}
TIERS = {"pro": ("T0", "T2", 14), "ultra": ("T2", "T4", 5)}


def _check_ui(ui: dict, tier: str, *, large: bool = False) -> None:
    previous, code, count = TIERS[tier]
    required = ["settings", "ready", "gallery", "source", "preview"]
    if tier == "pro":
        required.insert(0, "first")
    if (
        not ui["completed"] or ui["errors"] or ui["tier"] != tier or ui["snapshots"] != required
        or ui["steps"][-1]["name"] != "done"
        or not ui["initial"].startswith(previous) or not ui["selected"].startswith(code)
        or not ui["cta"].startswith(f"一键下载 {code} 推荐包 ({count} ·")
        or ui["before_pack"] != f"推荐模型已安装 {14 - count} / 14"
        or ui["profiles"] != [f"建议 {gb} GB 统一内存" for gb in (8, 12, 16, 24, 32)]
        or ui["execution"] != "严格串行" or ui["rows"] != 14 or "全部 14 项" not in ui["ready"]
        or ui["imported"] != 3 or ui["size"] != ([960, 1440] if large else [720, 960])
        or ui.get("source_size") != ([800, 1200] if large else [720, 960])
        or not 0 < ui.get("source_ms", 0) < ui["preview_ms"]
        or (large and (ui.get("original_size") != [4000, 6000] or ui.get("faces", 0) < 1))
        or ui["download_ms"] <= 0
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


def _project_photos(work: Path, large: bool) -> list[Path]:
    photos = _fixtures(work)
    if large:
        # Match the exact 24 MP source in the packaged editor's starter check.
        Image.fromarray(photo_sample()).save(photos[0], quality=95, subsampling=0)
    return photos


def _render(
    exe: Path, work: Path, port: int, report: dict, output: Path, *, large: bool = False,
    sliders: bool = False, live: bool = False,
) -> dict:
    tier = report["tier"]
    folder = output.parent
    photos = _project_photos(work, large)
    if sliders or live:
        marked_portrait(photos[0])
    args = {"port": port, "tier": tier, "key": _TEST_SESSION, "photos": [str(f) for f in photos]}
    report["fixtures"] = [_sha(f) for f in photos]
    _write_report(output, report)
    scenario = slider_scenario(work) if sliders else Path(__file__).with_suffix(".js")
    if live:
        scenario = live_scenario(work)
    process = subprocess.run(
        [exe, SITE, scenario, folder], input=json.dumps(args).encode(), stdout=subprocess.PIPE,
        check=True, timeout=3600 if sliders or live else 2850,
    )
    ui = json.loads(process.stdout)
    route = ui.pop("route", "")
    payload = ui.pop("payload", None)
    frames = ui.pop("slider_frames", {})
    live_frames = ui.pop("live_frames", {})
    report["ui"] = ui
    _write_report(output, report)
    print(tier, "last step", ui["steps"][-1]["name"] if ui["steps"] else "boot", "errors", ui["errors"])
    _check_ui(ui, tier, large=large)
    for shot in ui["snapshots"]:
        with Image.open(folder / f"{shot}.png") as image:
            if image.size not in ((1440, 900), (2880, 1800)) or np.asarray(image.convert("RGB")).std() < 8:
                raise ValueError("Blank or incorrectly sized workbench snapshot")
    image = _frame(port, route)
    if list(image.size) != ui["size"] or np.asarray(image).std() < 20:
        raise ValueError("Incorrect preview frame")
    if not isinstance(payload, dict) or payload.get("full_resolution_roi") is not False:
        raise ValueError("Missing full-frame editor payload")
    if large:
        if payload["adjustments"]["restore"]["mode"] != "off" or payload["adjustments"]["color"]["exposure"] != 0:
            raise ValueError("Unexpected initial editor recipe")
        normalized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        report["request_sha256"] = hashlib.sha256(normalized).hexdigest()
        report["preset"] = payload["preset"]
    image.save(folder / "frame.png")
    report["rgb"] = _rgb_sha(image)
    report["pool"] = _inspect_pool(port, tier)
    if sliders:
        if frames["baseline"]["route"] != route:
            raise ValueError("The AI panel switched to a different preview")
        verify_sliders(port, photos[0], work, frames, report, output)
    if live:
        verify_live(port, folder, ui["live"], live_frames, report, output)
    if report["fixtures"] != [_sha(f) for f in photos]:
        raise ValueError("Source image changed")
    return payload


def _select_cache(entries: dict, group: str) -> set[str]:
    face = {k for k, members in entries.items() if "logits_small.npy" in members}
    if not face:
        raise ValueError("No Pro face parsing cache")
    return {
        "cold": set(), "face-only": face, "except-face": set(entries) - face, "all": set(entries),
    }[group]


def _replay(root: Path, engine: Path, env: dict, report: dict, payload: dict, output: Path) -> None:
    """Reopen the same Ultra photo with different subsets of the actual Pro maps."""
    from apple_preview_parity import _difference, _maps

    saved = root / "saved-pro"
    entries = _maps(saved)
    source = root / "ultra/智能选片 样片/01 原图.jpg"
    if _sha(source) != report["fixtures"][0] or report["tier"] != "ultra":
        raise ValueError("Missing fixture for Ultra cache comparison")
    with Image.open(output.parent / "frame.png") as im:
        displayed = np.asarray(im.convert("RGB"))
    if _rgb_sha(Image.fromarray(displayed)) != report["rgb"]:
        raise ValueError("Displayed WebKit frame changed")
    report["pro_cache"] = entries
    report["replay"] = {}
    def use_verified_weights(source, destination):
        if str(source).endswith(".onnx"):
            try:
                return os.link(source, destination)
            except OSError:
                pass
        return shutil.copyfile(source, destination)

    cold = None
    for group in ("cold", "face-only", "except-face", "all"):
        work = root / group
        models = work / "models"
        # Same original weights and configuration for every isolated sidecar.
        shutil.copytree(LAB / "models", models, copy_function=use_verified_weights)
        maps = work / "cache/maps"
        maps.mkdir(parents=True)
        for key in _select_cache(entries, group):
            shutil.copyfile(saved / "cache/maps" / (key + ".npz"), maps / (key + ".npz"))
        seed = _maps(work)
        data = work / "data"
        clean = {**env, "PORTRAIT_CRAFT_MODELS_DIR": str(models), "PORTRAIT_CRAFT_DATA_DIR": str(data)}
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with launched([engine, "--port", str(port), "--data-dir", data], port, work / "engine.log",
                      env=clean, show_log=False):
            reply = request(port, "/edit/preview?delivery=url", {**payload, "input_path": str(source)}, timeout=1300)
            frame = _frame(port, reply["after"])
            pool = _inspect_pool(port, "ultra")
        rgb = np.asarray(frame)
        if cold is None:
            cold = rgb
        frame.save(output.parent / f"{group}.png")
        result = {
            "seed": sorted(seed), "final": _maps(work), "rgb": _rgb_sha(frame),
            "faces": reply["faces"], "pool": pool, "vs_cold": _difference(rgb, cold),
            "vs_screen_frame": _difference(rgb, displayed),
        }
        print(group, result["rgb"], result["vs_cold"], flush=True)
        report["replay"][group] = result
        _write_report(output, report)
    if any(replayed["rgb"] != report["rgb"] for replayed in report["replay"].values()):
        raise ValueError("Pro cache changed the rendered Ultra frame")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--large-photo", action="store_true", help="Open the same 24 MP JPEG as the zoom and export test")
    mode.add_argument("--sliders", action="store_true", help="Exercise AI controls and export the displayed recipes")
    mode.add_argument("--live", action="store_true", help="Check manual and auto refresh for whitening and smoothing")
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--engine-sha256", required=True)
    args = parser.parse_args()
    scope = "webkit_workbench_24mp" if args.large_photo else "webkit_production_workbench"
    if args.sliders:
        scope = "webkit_ai_sliders"
    if args.live:
        scope = "webkit_retouch_live"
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
                "scope": scope,
                "revision": args.revision,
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
                payload = _render(
                    args.client, work, port, report, output, large=args.large_photo, sliders=args.sliders, live=args.live,
                )
                report["catalog"] = _catalog(port, tier, previous)
                previous = report["catalog"]["digests"]
            if not (args.large_photo or args.sliders or args.live):
                if tier == "pro":
                    shutil.copytree(LAB / "cache/maps", root / "saved-pro/cache/maps")
                else:
                    _replay(root, engine, env, report, payload, output)
            report["completed"] = True
            _write_report(output, report)


if __name__ == "__main__":
    main()
