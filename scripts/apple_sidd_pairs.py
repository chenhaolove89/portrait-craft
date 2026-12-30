"""Paired SIDD texture checks on the project portrait, using each MLX prediction only once."""

from __future__ import annotations

import hashlib
import os
import platform
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from apple_target_export_lab import LAB, OUT, _grid, _trace
from portrait_craft.ai_runtime.apple_check import ObservedSession, _write_report, sample_image
from portrait_craft.ai_runtime.apple_metrics import denoise_quality
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.manifest import load_builtin_manifest
from portrait_craft.ai_runtime.mlx_provider import MLX
from portrait_craft.ai_runtime.tiled import (
    nafnet_noise_mix,
    preserve_sidd_texture,
    run_nafnet_tile,
    run_tiled_rgb_inference,
)

SIGMAS = (0, 4, 8, 12, 16, 28)


def _paired(image, edge, predict):
    """Reconstruct both results from identical predictions and the original tile order."""
    source = image.astype(np.float32) / 255
    mix = nafnet_noise_mix(source)
    xs, ys, overlap = _grid(source.shape[1], source.shape[0], edge)
    saved = deque()

    def previous(tile):
        value = run_nafnet_tile(tile, predict, mix)
        saved.append((hashlib.sha256(tile).digest(), value))
        return np.clip(value, 0, 1)

    def current(tile):
        key, value = saved.popleft()
        if hashlib.sha256(tile).digest() != key:
            raise ValueError("Unpaired tile")
        return np.clip(preserve_sidd_texture(tile, value, mix), 0, 1)

    before = run_tiled_rgb_inference(source, previous, tile_size=edge, overlap=overlap)
    if len(saved) != len(xs) * len(ys):
        raise ValueError("Missing tiles")
    after = run_tiled_rgb_inference(source, current, tile_size=edge, overlap=overlap)
    if saved or (mix == 1 and not np.array_equal(before, after)):
        raise ValueError("Changed high-noise path or missed a prediction")
    return before, after, mix


def _metrics(noisy, clean, old, new, sigma):
    result = {"identical": np.array_equal(old, new)}
    for key, rgb in (("previous", old), ("current", new)):
        metric = denoise_quality(noisy, rgb, clean)
        result[key] = {
            "psnr_db": metric["output_psnr_db"],
            "mae": float(np.mean(np.abs(rgb * 255 - clean))),
        }
        if sigma:
            result[key]["gain_db"] = metric["gain_db"]
    if sigma >= 16 and (not result["identical"] or result["current"]["gain_db"] < 3):
        raise ValueError("High-noise control failed")
    return result


def _delta(left, right):
    diff = cv2.absdiff(left, right) * 255
    return {"mae": float(diff.mean()), "p99": float(np.percentile(diff, 99)),
            "peak_15px_mean": float(cv2.blur(diff, (15, 15)).max())}


def _measure(model: Path, path: Path, report: dict):
    clean = sample_image(0, 768)
    frames = {}
    for edge in (256, 512):
        events = []
        session = ObservedSession(model, (MLX,), events)

        def predict(tile, session=session):
            tensor = np.ascontiguousarray(tile.transpose(2, 0, 1)[None, ...])
            return session.run(None, {"input": tensor})[0][0].transpose(1, 2, 0)

        try:
            for sigma in SIGMAS:
                events.clear()
                image = sample_image(0, 768, noise_sigma=sigma) if sigma else clean
                before = hashlib.sha256(image).hexdigest()
                old, new, mix = _paired(image, edge, predict)
                if hashlib.sha256(image).hexdigest() != before:
                    raise ValueError("Changed input")
                trace = _trace(events, "ultra", edge, (576, 768))
                record = report["samples"].setdefault(str(sigma), {"input": before, "mix": mix, "results": {}})
                if record["input"] != before or record["mix"] != mix:
                    raise ValueError("Changed fixture or noise estimate")
                record["results"][str(edge)] = {**_metrics(image, clean, old, new, sigma), "trace": trace}
                if edge == 256:
                    frames[sigma] = old, new
                else:
                    first_old, first_new = frames.pop(sigma)
                    record["cross_size"] = {"previous": _delta(first_old, old), "current": _delta(first_new, new)}
                print(edge, sigma, mix, trace["calls"], flush=True)
                _write_report(path, report)
        finally:
            session.close()


def main():
    if not is_apple_silicon() or os.environ.get("GITHUB_ACTIONS") != "true":
        raise ValueError("Requires an isolated Apple Silicon runner")
    spec = load_builtin_manifest().get("nafnet-sidd-width64")
    model = LAB / "models" / spec.id / spec.filename
    with model.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != spec.sha256:
            raise ValueError("Wrong SIDD weights")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "paired-sidd.json"
    report = {
        "scope": "paired_sidd_source", "packaged": False, "physical_device_verified": False, "complete": False,
        "platform": platform.platform(), "revision": os.environ["GITHUB_SHA"],
        "product_revision": os.environ["PREVIEW_REV"], "weight_sha256": spec.sha256, "samples": {},
    }
    _measure(model, path, report)
    report["complete"] = True
    _write_report(path, report)


if __name__ == "__main__":
    main()
