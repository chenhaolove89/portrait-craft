"""Evaluate the best checkpoint and write native-pixel comparisons locally."""

import argparse
import csv
import hashlib
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw

from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.presets import BUILTIN_PRESETS
from portrait_craft.retouch.skin import remove_blemishes, smooth_skin
from portrait_craft.skin_training.data import Pairs, blemishes, load_face, read_png, tensor
from portrait_craft.skin_training.model import SkinUNet, objective
from portrait_craft.skin_training.train import photo_average
from portrait_craft.skin_training.workspace import private_dir, write_json


def training_tint(dataset):
    # A deliberately weak baseline for global color/exposure changes in the targets.
    by_photo = []
    for group in dataset.train_photos.values():
        means = []
        for row in group:
            base, final, mask = dataset.get(row)
            means.append(((final - base) * mask).sum((1, 2)) / mask.sum())
        by_photo.append(torch.stack(means).mean(0))
    return torch.stack(by_photo).mean(0).numpy()


def v1_skin(source, mask):
    preset = BUILTIN_PRESETS["natural_family"]
    clean = remove_blemishes(
        source, mask, strength=preset.strengths.blemish_removal, child_safe=preset.child_safe
    )
    return smooth_skin(
        clean.image,
        mask,
        strength=preset.strengths.skin_smoothing,
        preserve_texture=preset.strengths.preserve_texture,
    )


def apply_native(source, mask, residual):
    adjust = (mask.astype(np.float32) / 255)[:, :, None] * residual * 255
    return np.rint(np.clip(source.astype(np.float32) + adjust, 0, 255)).astype(np.uint8)


def restore_native(source, mask, raw_residual, native_to_aligned):
    # Map only the learned RGB offset; the original camera pixels never pass through a warp.
    h, w = mask.shape
    projected = cv2.warpAffine(
        raw_residual,
        np.float32(native_to_aligned),
        (w, h),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    return apply_native(source, mask, projected)


def metrics(output, final, source, mask):
    pred, target, weights = (tensor(a).unsqueeze(0) for a in (output, final, mask))
    scores = {k: v.item() for k, v in objective(pred, target, weights).items()}

    def chroma(image):
        return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[:, :, 1:]

    # Remove the average a*/b* shift so a uniform tint earns no local matching credit.
    w = mask.astype(np.float32) / max(float(mask.sum(dtype=np.float64)), 1)
    ab_error = chroma(output) - chroma(final)
    ab_error -= (w[:, :, None] * ab_error).sum((0, 1))
    scores["centered_chroma_mae"] = float((w * np.abs(ab_error).mean(2)).sum())

    def texture(image):
        luma = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2GRAY)
        return float((w * np.abs(luma - cv2.GaussianBlur(luma, (0, 0), 1.2))).sum())

    scores["texture_vs_base"] = texture(output) / max(1e-8, texture(source))
    diff = np.abs(output.astype(np.int16) - source)
    scores["outside_max_8bit"] = int(diff[mask == 0].max(initial=0))
    return scores


def panel(path, frames):
    h, w = frames[0][1].shape[:2]
    canvas = Image.new("RGB", (w * len(frames), h + 28), (25, 25, 25))
    drawing = ImageDraw.Draw(canvas)
    for i, (name, image) in enumerate(frames):
        drawing.text((w * i + 8, 6), name, fill="white")
        canvas.paste(Image.fromarray(image), (w * i, 28))
    canvas.save(path, icc_profile=SRGB_ICC)


def synthetic_challenge(dataset, row, model):
    """Measure recovery at known marks and collateral edits on untouched held-out skin."""
    _, clean, mask = load_face(dataset.path / row["id"])
    seed = hashlib.sha256(f"held-out-marks/{row['id']}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    weights = tensor(mask).unsqueeze(0)
    trials = []
    for _ in range(4):
        dirty = blemishes(clean, mask, rng)
        change = np.abs(dirty.astype(np.int16) - clean).max(axis=2)
        marked = change >= 4
        untouched = (change == 0) & (mask > 235)
        if not marked.any() or not untouched.any():
            raise ValueError("Synthetic challenge needs both altered and untouched skin")
        prediction = model(tensor(dirty).unsqueeze(0), weights)[0].permute(1, 2, 0)
        net = np.rint(prediction.numpy() * 255).astype(np.uint8)
        scores = {}
        for name, result in (("input", dirty), ("v1_skin", v1_skin(dirty, mask)), ("unet", net)):
            error = np.abs(result.astype(np.int16) - clean).mean(axis=2)
            scores[f"{name}_marked_mae_8bit"] = float(error[marked].mean())
            scores[f"{name}_untouched_mae_8bit"] = float(error[untouched].mean())
        trials.append(scores)
    return {key: float(np.mean([trial[key] for trial in trials])) for key in trials[0]}


def learning_curve(history, path):
    with history.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for key, name in (
        ("train_window", "Training window (augmented)"),
        ("val_loss", "Validation (clean, photo average)"),
    ):
        points = [(int(r["step"]), float(r[key])) for r in rows if r[key]]
        if points:
            x, y = zip(*points, strict=True)
            ax.plot(x, y, marker="o", markersize=3, label=name)
    ax.set(xlabel="Optimizer step", ylabel="Masked objective")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=150)


@torch.inference_mode()
def evaluate(dataset: Pairs, run: Path):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["dataset_sha256"] != dataset.fingerprint:
        raise ValueError("Checkpoint belongs to another dataset or split")
    model = SkinUNet(checkpoint["width"]).eval()
    model.load_state_dict(checkpoint["weights"])
    tint = training_tint(dataset)
    dest = run / "evaluation"
    if dest.exists():
        raise FileExistsError(f"Evaluation already exists: {dest}")
    rows = []
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        output = Path(tmp) / "evaluation"
        proofs = output / "proofs"
        proofs.mkdir(parents=True)
        for row in dataset.val:
            folder = dataset.path / row["id"]
            base, _, mask = dataset.get(row)
            raw = model.residual(base.unsqueeze(0), mask.unsqueeze(0))[0].permute(1, 2, 0).numpy()
            src, final, skin = (
                read_png(folder / f"native_{n}.png") for n in ("base", "final", "mask")
            )
            net = restore_native(src, skin, raw, row["native_to_aligned"])
            v1 = v1_skin(src, skin)
            variants = {
                "base": src,
                "v1_skin": v1,
                "train_tint": apply_native(src, skin, tint),
                "unet": net,
            }
            scores = {k: metrics(image, final, src, skin) for k, image in variants.items()}
            proof = f"proofs/{row['id']}.png"
            panel(
                output / proof,
                [
                    ("Base", src),
                    ("v1 skin", v1),
                    ("Residual U-Net", net),
                    ("Retouched target", final),
                ],
            )
            rows.append(
                {
                    "photo": row["photo"],
                    "id": row["id"],
                    "proof": proof,
                    "native_face_roi_wh": [src.shape[1], src.shape[0]],
                    "scores": scores,
                    "synthetic_challenge": synthetic_challenge(dataset, row, model),
                }
            )
        macro = {
            name: photo_average([(row["photo"], row["scores"][name]) for row in rows])
            for name in rows[0]["scores"]
        }
        report = {
            "best_step": checkpoint["step"],
            "dataset_sha256": dataset.fingerprint,
            "train_tint_rgb": tint.tolist(),
            "photo_macro": macro,
            "synthetic_challenge_photo_macro": photo_average(
                [(row["photo"], row["synthetic_challenge"]) for row in rows]
            ),
            "faces": rows,
        }
        write_json(output / "metrics.json", report)
        learning_curve(run / "history.csv", output / "loss.png")
        output.rename(dest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="pairs")
    parser.add_argument("--run", default="smoke")
    args = parser.parse_args()
    report = evaluate(Pairs(private_dir("datasets", args.dataset)), private_dir("runs", args.run))
    print(report["photo_macro"])


if __name__ == "__main__":
    main()
