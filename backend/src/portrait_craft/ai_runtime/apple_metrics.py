"""Functional comparisons for the arrays returned to the editor by the local vision suite."""

from __future__ import annotations

import numpy as np


def denoise_quality(noisy: np.ndarray, restored: np.ndarray, clean: np.ndarray) -> dict:
    """The same error on CPU and MLX can still be a broken image. Use a clean reference."""
    if noisy.shape != restored.shape or noisy.shape != clean.shape:
        raise ValueError("Image size mismatch")
    if not np.isfinite(restored).all() or restored.min() < 0.0 or restored.max() > 1.0:
        raise ValueError("Invalid restored RGB")

    def psnr(array: np.ndarray) -> float:
        mse = float(np.mean(np.square(array - reference), dtype=np.float64))
        return -10.0 * float(np.log10(max(mse, 1e-12)))

    reference = clean.astype(np.float32) / 255
    before = psnr(noisy.astype(np.float32) / 255)
    after = psnr(restored)
    return {
        "input_psnr_db": before, "output_psnr_db": after,
        "gain_db": after - before, "passed": after - before >= 3.0,
    }


def compare_output(slot: str, actual: np.ndarray, expected: np.ndarray) -> dict:
    """Separate display-space errors from raw ONNX tensor differences in the per-graph probe."""
    if actual.shape != expected.shape or not actual.size:
        raise ValueError("Output shape mismatch")
    a, b = actual.astype(np.float32, copy=False), expected.astype(np.float32, copy=False)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite comparison")
    delta = np.abs(a - b)
    peak, p99, mean = float(delta.max()), float(np.percentile(delta, 99)), float(delta.mean(dtype=np.float64))
    metrics = {"max_abs": peak, "p99_abs": p99, "mean_abs": mean}
    if slot in {"culling_iq", "face_embed"}:
        similarity = float(a.ravel() @ b.ravel() / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))
        metrics["cosine"] = similarity
        passed = similarity >= 0.9999 and peak < 0.002
    elif slot == "relight":
        dot = np.sum(a * b, axis=-1)
        norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        angles = np.degrees(np.arccos(np.clip(dot / np.maximum(norms, 1e-8), -1, 1)))
        metrics["p99_degrees"] = float(np.percentile(angles, 99))
        metrics["max_degrees"] = float(angles.max())
        metrics["mean_degrees"] = float(angles.mean())
        passed = metrics["p99_degrees"] <= 0.25 and metrics["max_degrees"] <= 2 and metrics["mean_degrees"] < 0.05
    elif slot in {"matte", "depth"}:
        # 99% of output within one 8-bit level, no large local excursions.
        passed = mean < 0.001 and p99 <= 1 / 255 and peak <= 4 / 255
        if slot == "matte":
            edge = (b > 0.02) & (b < 0.98)
            if np.any(edge):
                metrics["edge_mean_abs"] = float(delta[edge].mean())
                passed &= metrics["edge_mean_abs"] <= 1 / 255
    elif slot in {"human_parsing", "scene_parsing", "interactive_seg", "face_parsing"}:
        intersection = int(np.sum((a > 0.5) & (b > 0.5)))
        union = int(np.sum((a > 0.5) | (b > 0.5)))
        metrics["iou"] = intersection / union if union else 1.0
        passed = metrics["iou"] >= 0.995 and mean <= 0.002 and p99 <= 0.01
    elif slot in {"inpaint", "face_restore", "restore"}:
        scale = 255.0 if expected.dtype == np.uint8 else 1.0
        passed = mean <= 0.5 * scale / 255 and p99 <= 2 * scale / 255 and peak <= 8 * scale / 255
    elif slot == "demographics":
        passed = delta[0] <= 0.1 and np.all(delta[1:] <= 0.002)
    elif slot == "face_detector":
        passed = peak == 0
    else:
        passed = bool(np.allclose(a, b, rtol=1e-2, atol=2e-3))
    return {**metrics, "passed": bool(passed)}
