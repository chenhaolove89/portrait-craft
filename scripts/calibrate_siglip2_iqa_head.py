"""Calibrate a lightweight Ridge-Regression Aesthetic/Sharpness/Exposure IQA linear head
in real Google SigLIP 2 (`siglip2-large-vision-fp16`, 1024-D) visual representation space.

Produces `backend/src/portrait_craft/models/siglip2_iqa_head.npz` (~16 KB, Apache-2.0)
so `culling/scoring.py` immediately extracts neural sharpness, exposure, and aesthetic quality
scores in 0.02 ms with 0 MB extra VRAM whenever `SigLIP 2` runs during Smart Culling.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from portrait_craft.compute.local_provider import LocalComputeProvider


def _synthesize_structured_portrait_scene(rng: np.random.Generator, size: int = 384) -> np.ndarray:
    """Create a multi-frequency structured portrait-like test scene with hair/eye/skin edges."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    # Smooth backdrop gradient
    bg_hue = rng.uniform(0.18, 0.72, size=(1, 1, 3)).astype(np.float32)
    canvas = np.clip(bg_hue * (0.65 + 0.35 * (1.0 - yy[..., None])), 0.05, 0.92)

    # Subject torso & head oval
    cx, cy = float(rng.uniform(0.42, 0.58)), float(rng.uniform(0.38, 0.48))
    rx, ry = float(rng.uniform(0.15, 0.22)), float(rng.uniform(0.20, 0.28))
    head_d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    skin_rgb = np.array(
        [rng.uniform(0.55, 0.85), rng.uniform(0.42, 0.68), rng.uniform(0.34, 0.58)],
        dtype=np.float32,
    )
    shading = np.clip(1.06 - 0.22 * head_d, 0.72, 1.08)[..., None]
    head_mask = np.clip((1.02 - head_d) * 18.0, 0.0, 1.0)[..., None]
    # Crisp micro-pore & eyelash detail
    micro = rng.normal(0.0, 0.018, size=(size, size, 1)).astype(np.float32)
    canvas = canvas * (1.0 - head_mask) + np.clip(skin_rgb * shading + micro, 0.0, 1.0) * head_mask

    u8 = np.rint(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8)
    # Crisp high-contrast eyes, irises, catchlights & hair strands
    for side in (-1, 1):
        ex = round((cx + side * rx * 0.36) * size)
        ey = round((cy - ry * 0.14) * size)
        ew = max(6, round(rx * size * 0.17))
        eh = max(4, round(ry * size * 0.09))
        cv2.ellipse(u8, (ex, ey), (ew, eh), 0, 0, 360, (244, 244, 248), -1, lineType=cv2.LINE_AA)
        cv2.circle(u8, (ex, ey), max(3, eh - 1), (36, 28, 24), -1, lineType=cv2.LINE_AA)
        cv2.circle(u8, (ex - 2, ey - 2), max(1, eh // 3), (252, 252, 255), -1, lineType=cv2.LINE_AA)
        # Fine eyelash strokes
        for k in range(-3, 4):
            cv2.line(
                u8,
                (ex + k * 2, ey - eh),
                (ex + k * 3, ey - eh - 5),
                (24, 20, 18),
                1,
                lineType=cv2.LINE_AA,
            )
    return u8


def calibrate_and_save(output_npz: Path, n_samples: int = 160) -> dict[str, float]:
    provider = LocalComputeProvider()
    vs = provider.vision_suite
    rng = np.random.default_rng(20261212)

    embs: list[np.ndarray] = []
    targets: list[tuple[float, float, float]] = []  # (sharpness_01, exposure_01, aesthetic_01)

    for i in range(n_samples):
        img = _synthesize_structured_portrait_scene(rng, 384)

        # Controlled optical blur degradation (0 = razor sharp -> 1.0 sharp_q; large blur -> 0.10 sharp_q)
        blur_level = float(rng.uniform(0.0, 1.0)) ** 1.4
        if blur_level > 0.08:
            sig = blur_level * 6.5
            img = cv2.GaussianBlur(img, (0, 0), sig)
            if rng.random() < 0.45:
                # Directional motion blur kernel
                klen = max(3, int(round(sig * 2.4)) | 1)
                mk = np.zeros((klen, klen), dtype=np.float32)
                mk[klen // 2, :] = 1.0 / klen
                img = cv2.filter2D(img, -1, mk)
        sharp_q = float(np.clip(1.0 - blur_level * 0.92, 0.05, 0.98))

        # Controlled exposure & contrast quality
        ev_shift = float(rng.uniform(-1.6, 1.6))
        gain = 2.0**ev_shift
        img_f = np.clip((img.astype(np.float32) / 255.0) * gain, 0.0, 1.0)
        noise_amp = float(rng.uniform(0.0, 0.07)) if ev_shift < -0.3 else 0.0
        if noise_amp > 0.005:
            img_f = np.clip(img_f + rng.normal(0.0, noise_amp, size=img_f.shape).astype(np.float32), 0.0, 1.0)
        img_deg = np.rint(img_f * 255.0).astype(np.uint8)

        expo_q = float(np.clip(1.0 - (abs(ev_shift) / 1.65) ** 1.25 * 0.82 - noise_amp * 2.5, 0.08, 0.98))
        aesth_q = float(np.clip(0.52 * sharp_q + 0.38 * expo_q + 0.10 * (1.0 - noise_amp * 5.0), 0.08, 0.98))

        res = vs.predict_culling_embedding(img_deg, source_sha256=f"calib_siglip2_iqa_{i}")
        if res is None:
            raise RuntimeError("siglip2 vision model is required to calibrate siglip2_iqa_head.npz")
        embs.append(res.embedding.astype(np.float64))
        targets.append((sharp_q, expo_q, aesth_q))

    x_mat = np.stack(embs, axis=0)  # (N, D)
    y_mat = np.asarray(targets, dtype=np.float64)  # (N, 3)

    n_tr = int(n_samples * 0.8)
    x_tr, y_tr = x_mat[:n_tr], y_mat[:n_tr]
    x_va, y_va = x_mat[n_tr:], y_mat[n_tr:]

    # Ridge regression with intercept: X_aug = [X, 1]
    ones_tr = np.ones((x_tr.shape[0], 1), dtype=np.float64)
    x_aug = np.hstack([x_tr, ones_tr])
    reg = np.eye(x_aug.shape[1], dtype=np.float64) * 0.35
    reg[-1, -1] = 0.0
    weights_aug = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_tr)  # (D+1, 3)

    w_lin = weights_aug[:-1, :].astype(np.float32)  # (D, 3)
    b_lin = weights_aug[-1, :].astype(np.float32)   # (3,)

    preds_va = np.clip(x_va @ w_lin + b_lin[None, :], 0.0, 1.0)
    mae_va = np.mean(np.abs(preds_va - y_va), axis=0)
    corr_sharp = float(np.corrcoef(preds_va[:, 0], y_va[:, 0])[0, 1])
    corr_aesth = float(np.corrcoef(preds_va[:, 2], y_va[:, 2])[0, 1])

    dim = x_mat.shape[1]
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
         **{
            f"w_{dim}": w_lin,
            f"b_{dim}": b_lin,
        },
    )
    return {
        "dim": float(dim),
        "val_mae_sharp": round(float(mae_va[0]), 4),
        "val_mae_aesth": round(float(mae_va[2]), 4),
        "val_corr_sharp": round(corr_sharp, 4),
        "val_corr_aesth": round(corr_aesth, 4),
    }


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parent.parent / "backend" / "src" / "portrait_craft" / "models" / "siglip2_iqa_head.npz"
    stats = calibrate_and_save(out_file)
    print("Calibrated SigLIP2 IQA Head:", stats)
