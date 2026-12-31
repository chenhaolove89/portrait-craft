"""Isolated Apple Silicon denoiser precision trial. Never change installed weights or app defaults."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from apple_inference_lab import LAB, TILES
from portrait_craft.ai_runtime.apple_benchmark import _execution_counts, build_identity
from portrait_craft.ai_runtime.apple_check import (
    _write_report,
    photo_sample,
    sample_image,
)
from portrait_craft.ai_runtime.apple_metrics import compare_output
from portrait_craft.ai_runtime.apple_precision import prepare_denoiser
from portrait_craft.ai_runtime.coreml import CPU, is_apple_silicon
from portrait_craft.ai_runtime.mlx_provider import (
    _DENOISE_DIMS,
    MLX,
    _verify_weight,
    configure_mlx,
)
from portrait_craft.ai_runtime.tiled import (
    nafnet_noise_mix,
    preserve_scunet_texture,
    run_nafnet_tile,
)
from portrait_craft.core.metal_lut import memory_info

NAMES = {"pro": "scunet_psnr.onnx", "ultra": "nafnet_sidd_width64.onnx"}
TRIALS = {
    "pro": ("cpu", "fp32-a", "fp16-a", "fp16-b", "fp32-b"),
    "ultra": ("cpu", "fp32-a", "block-a", "block-b", "fp32-b"),
}


def samples(edge: int) -> dict[str, np.ndarray]:
    """Repeat the target crops in exactly the same order, including difficult dark regions."""
    tiles = {}
    for index, sigma in enumerate((0, 0, 0, 12, 28)):
        picture = sample_image(index, 768, noise_sigma=sigma)
        y, x = ((length - edge) // 2 for length in picture.shape[:2])
        tiles[f"portrait-{index}-sigma-{sigma}"] = picture[y:y + edge, x:x + edge].copy()
    photo = photo_sample()
    for x, y in ((2784, 5104), (3248, 4640), (3248, 5104)):
        tiles[f"knit-{x}-{y}"] = photo[y:y + edge, x:x + edge].copy()
    # At 512 these two crops reach six-digit activations in the unconditioned SIDD upsampler.
    for x, y in ((464, 1856), (464, 4176)):
        tiles[f"shadow-{x}-{y}"] = photo[y:y + edge, x:x + edge].copy()
    # Include backlit faces, pale backgrounds and clipped shadows in the precision guard.
    center = tiles["portrait-0-sigma-0"].astype(np.float32)
    grain = np.random.default_rng(324).standard_normal(center.shape, dtype=np.float32)
    for label, exposure, bias, sigma in (
        ("shadow", 0.25, -4, 5), ("highlight", 1.6, 12, 4), ("dark-noisy", 0.5, 0, 36),
    ):
        tiles[label] = np.clip(np.rint(center * exposure + bias + grain * sigma), 0, 255).astype(np.uint8)
    return tiles


def _cast(source: Path, directory: Path, mode: str) -> Path:
    _verify_weight(source)
    target = directory / "working.onnx"
    prepare_denoiser(source, target, mode)
    return target


def trial(tier: str, name: str, work: Path, edge: int) -> dict:
    filename = NAMES[tier]
    original, = (LAB / "models").glob(f"*/{filename}")
    _verify_weight(original)
    images = samples(edge)
    provider = CPU if name == "cpu" else MLX
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    options.enable_profiling = True
    options.profile_file_prefix = str(work / name)
    for key, value in zip(_DENOISE_DIMS[filename], (1, 3, edge, edge), strict=True):
        if isinstance(key, str):
            options.add_free_dimension_override_by_name(key, value)
    cache = 512 if edge == TILES[tier][0] else 128
    if provider == MLX:
        configure_mlx(options, cache_mb=cache)
    with tempfile.TemporaryDirectory(dir=work) as temp:
        started = time.perf_counter()
        mode = name.split("-")[0]
        path = original if mode in {"cpu", "fp32"} else _cast(original, Path(temp), mode)
        gc.collect()
        prepared = time.perf_counter()
        session = ort.InferenceSession(str(path), sess_options=options, providers=[MLX, CPU] if provider == MLX else [CPU])
        session.disable_fallback()
        loaded = time.perf_counter()
        if session.get_providers()[0] != provider or session.get_inputs()[0].shape != [1, 3, edge, edge]:
            raise ValueError("Provider or model input shape mismatch")
        rows = []
        report = {
            "build": build_identity(), "platform": platform.platform(), "scope": "source_precision_trial",
            "name": name, "tier": tier, "model": filename, "edge": edge, "provider": provider,
            "cache_mb": cache if provider == MLX else None, "device_check_passed": False,
            "prepare_ms": round((prepared - started) * 1000, 2), "load_ms": round((loaded - prepared) * 1000, 2),
            "results": rows,
        }
        calls = 0

        def predict(tile):
            nonlocal calls
            calls += 1
            tensor = np.ascontiguousarray(tile.transpose(2, 0, 1)[None])
            output = session.run(None, {"input": tensor})[0]
            if output.shape != tensor.shape or not np.isfinite(output).all():
                raise ValueError("Invalid denoiser output")
            return output[0].transpose(1, 2, 0)

        for label, rgb in images.items():
            calls = 0
            digest = hashlib.sha256(rgb).hexdigest()
            ref = work / f"{tier}-{digest}.npy"
            data = rgb.astype(np.float32) / 255
            t0 = time.perf_counter()
            if tier == "pro":
                result = preserve_scunet_texture(data, predict(data))
            else:
                result = run_nafnet_tile(data, predict, nafnet_noise_mix(data))
            result = np.clip(result, 0, 1)
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            if not rows:
                trace = Path(session.end_profiling())
                counts = _execution_counts(json.loads(trace.read_text()))
                if not counts.get(provider):
                    raise ValueError("Missing profiled kernel execution")
                report["first_kernel_calls"] = counts
            if provider == CPU:
                with ref.open("xb") as stream:
                    np.save(stream, result, allow_pickle=False)
            metrics = compare_output("restore", result, np.load(ref, allow_pickle=False))
            rows.append({
                "label": label, "input_sha256": digest, "elapsed_ms": elapsed, "calls": calls,
                "comparison": metrics, "memory_mb": memory_info(),
            })
            print(tier, name, label, elapsed, metrics, flush=True)
        session = None
    report["parity"] = all(row["comparison"]["passed"] for row in rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True, choices=NAMES)
    parser.add_argument("--edge", type=int, choices=(256, 384, 512))
    parser.add_argument("--trial", choices=set().union(*TRIALS.values()))
    args = parser.parse_args()
    if not is_apple_silicon():
        parser.error("Requires Apple Silicon")
    if args.trial:
        if not args.edge or args.trial not in TRIALS[args.tier]:
            parser.error("Expected a matching tier and input size")
        report = trial(args.tier, args.trial, Path(os.environ["PC_TRIAL_DIR"]), args.edge)
        _write_report(LAB / "reports/precision" / f"{args.tier}-{args.edge}-{args.trial}.json", report)
        return
    # Lower tiers on larger Macs and manual overrides use the third size.
    other = 512 if args.tier == "pro" else 384
    failed = []
    for edge in ([args.edge] if args.edge else [other, TILES[args.tier][0], 256]):
        with tempfile.TemporaryDirectory(prefix="pc-precision-") as temp:
            for name in TRIALS[args.tier]:
                result = subprocess.run(
                    [sys.executable, __file__, "--tier", args.tier, "--trial", name, "--edge", str(edge)],
                    env={**os.environ, "PC_TRIAL_DIR": temp}, check=False, timeout=1200,
                )
                if result.returncode:
                    if name == "cpu" or name.startswith("fp32"):
                        result.check_returncode()
                    # Explicitly reject failing experimental paths. Still measure the other precision choices.
                    failed.append((edge, name))
                    path = LAB / "reports/precision" / f"{args.tier}-{edge}-{name}.json"
                    _write_report(path, {
                        "build": build_identity(), "scope": "source_precision_trial", "name": name, "tier": args.tier,
                        "edge": edge, "parity": False, "exit": result.returncode, "device_check_passed": False,
                    })
                else:
                    path = LAB / "reports/precision" / f"{args.tier}-{edge}-{name}.json"
                    if not json.loads(path.read_text(encoding="utf8"))["parity"]:
                        failed.append((edge, name))
    if failed:
        raise SystemExit(f"Precision comparison failed for {args.tier}: {failed}")


if __name__ == "__main__":
    main()
