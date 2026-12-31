"""Run the packaged model-center acceptance path using an isolated lab directory."""

from __future__ import annotations

import argparse
import asyncio
import re
import subprocess
import sys
from pathlib import Path

from portrait_craft.ai_runtime.apple_check import AVAILABLE_CHECKS, SLOTS
from portrait_craft.ai_runtime.apple_check import main as check
from portrait_craft.ai_runtime.manager import ModelManager

LAB = Path(__file__).resolve().parents[1] / "backend/build/apple-lab"


async def prepare(tier: str, slots: list[str]) -> None:
    manager = ModelManager(models_dir=LAB / "models", strict_commercial_edition=False)
    manager.set_runtime_config(tier_override=tier, download_mirror="official")
    targets = manager.recommended_models_for_tier()
    for slot in slots:
        target = targets.get(slot)
        if not target or manager.catalog.get(target).runtime != "onnx":
            raise ValueError(f"Missing ONNX target for {slot}")
        print(f"Checking {target}", flush=True)
        if not manager.verify_model(target)["verified"]:
            for attempt in range(3):
                try:
                    await asyncio.wait_for(manager.download_model(target), timeout=240)
                    break
                except Exception:  # noqa: BLE001 - retry downloads without printing signed URLs
                    if attempt == 2:
                        raise RuntimeError(f"Download failed for {target}") from None
                    await asyncio.sleep(attempt + 2)
        if not manager.verify_model(target)["verified"]:
            raise ValueError(f"Unverified model bundle: {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=["pro", "pro_max", "ultra"], default="pro")
    parser.add_argument("--slot", action="append", choices=AVAILABLE_CHECKS)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--require-mlx", action="store_true")
    parser.add_argument("--portrait", action="store_true")
    parser.add_argument("--compare-cpu", action="store_true")
    parser.add_argument("--denoise-control", action="store_true")
    parser.add_argument("--large-photo", action="store_true")
    parser.add_argument("--edge", type=int, default=768)
    parser.add_argument("--noise-sigma", type=int, default=0)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--report-name", help="Unique basename for each measurement in a shared lab")
    parser.add_argument("--engine", type=Path, help="Use an already verified preview engine instead of the source runtime")
    args = parser.parse_args()
    if args.report_name and not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.report_name):
        parser.error("Expected a report basename without directory components")
    basename = args.report_name or f"pipeline-{args.tier}"
    slots = args.slot or list(SLOTS)
    if args.download:
        asyncio.run(prepare(args.tier, slots))
    if args.prepare_only:
        if not args.download:
            parser.error("--prepare-only requires --download")
        return 0
    params = [
        "--models-dir",
        str(LAB / "models"),
        "--tier",
        args.tier,
        "--output",
        str(LAB / "reports" / f"{basename}.json"),
        "--cycles",
        str(args.cycles),
        "--noise-sigma",
        str(args.noise_sigma),
    ]
    if args.cpu_only:
        params.append("--cpu-only")
    if args.portrait:
        params.extend(["--portrait", "--edge", str(args.edge)])
    if args.large_photo:
        params.append("--large-photo")
    if args.denoise_control:
        params.append("--denoise-control")
    if args.compare_cpu:
        params.append("--compare-cpu")
    if args.require_mlx:
        params.append("--require-mlx")
    # Preserve the distinction between the full pack and a requested subset.
    for slot in args.slot or ():
        params.extend(["--slot", slot])
    if args.engine is not None:
        return subprocess.run([args.engine, "--apple-model-check", *params], check=False).returncode
    return check(params)


if __name__ == "__main__":
    sys.exit(main())
