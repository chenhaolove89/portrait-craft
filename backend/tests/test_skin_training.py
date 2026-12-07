"""Synthetic-only tests for the optional PyTorch experiment."""

import argparse
import csv
import json

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from portrait_craft.skin_training.data import Pairs, blemishes  # noqa: E402
from portrait_craft.skin_training.evaluate import evaluate, restore_native  # noqa: E402
from portrait_craft.skin_training.model import SkinUNet, objective  # noqa: E402
from portrait_craft.skin_training.prepare import save_png  # noqa: E402
from portrait_craft.skin_training.train import photo_average, train  # noqa: E402
from portrait_craft.skin_training.workspace import write_json  # noqa: E402


def test_red_marks_and_color_patches_are_seeded_and_skin_only():
    clean = np.full((128, 128, 3), 110, np.uint8)
    mask = np.zeros(clean.shape[:2], np.uint8)
    mask[20:100, 25:105] = 255
    dirty = blemishes(clean, mask, np.random.default_rng(59))
    assert np.array_equal(dirty, blemishes(clean, mask, np.random.default_rng(59)))
    assert np.array_equal(dirty[mask == 0], clean[mask == 0])
    diff = dirty.astype(int) - clean
    assert diff[:, :, 0].max() > 5 and diff[:, :, 2].max() > 5


def test_residual_strength_and_all_three_losses_protect_excluded_pixels():
    torch.set_num_threads(2)
    src = torch.rand(1, 3, 32, 32) * 0.5
    mask = torch.zeros(1, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1
    model = SkinUNet(4)
    assert torch.equal(model(src, mask), src)
    with torch.no_grad():
        model.head.bias.fill_(0.4)
    assert torch.equal(model(src, mask, alpha=0), src)
    out = model(src, mask)
    assert torch.equal(out * (1 - mask), src * (1 - mask))
    assert torch.allclose(model(src, mask, alpha=0.5), 0.5 * (src + out))
    target = src + (1 - mask) * 0.4
    stats = objective(src, target, mask)
    assert stats["loss"].item() == pytest.approx(0, abs=1e-6)
    assert objective(out, target, mask)["loss"] > 0
    assert objective(out, target, torch.zeros_like(mask))["loss"].item() == 0


def test_native_projection_preserves_camera_detail_and_direction():
    src = np.random.default_rng(5).integers(20, 150, (10, 15, 3), np.uint8)
    mask = np.full(src.shape[:2], 255, np.uint8)
    mask[2, 3] = 0
    residual = np.zeros((20, 30, 3), np.float32)
    residual[4, 6] = residual[6, 8] = 0.10
    result = restore_native(src, mask, residual, [[2, 0, 0], [0, 2, 0]])
    changed = np.any(result != src, axis=2)
    assert changed.sum() == 1 and changed[3, 4]


def test_balanced_reduction_and_split_guard(tmp_path):
    entries = [("a", {"mae": 1}), ("a", {"mae": 1}), ("b", {"mae": 0})]
    assert photo_average(entries) == {"mae": 0.5}
    write_json(
        tmp_path / "manifest.json",
        {
            "schema": 1,
            "size": 512,
            "samples": [
                {"id": "a", "photo": "p", "split": "train"},
                {"id": "b", "photo": "p", "split": "val"},
            ],
        },
    )
    with pytest.raises(ValueError, match="both splits"):
        Pairs(tmp_path)


def test_cpu_smoke_creates_bound_checkpoint_and_native_proof(tmp_path):
    rng = np.random.default_rng(42)
    rows = []
    for split in ("train", "val"):
        path = tmp_path / split
        path.mkdir()
        src = rng.integers(40, 160, (512, 512, 3), np.uint8)
        mask = np.zeros(src.shape[:2], np.uint8)
        mask[32:-32, 32:-32] = 255
        final = src + 6
        for name, pixels in (
            ("base", src.astype(np.uint16) * 257),
            ("final", final),
            ("mask", mask),
        ):
            save_png(path / f"{name}.png", pixels)
            if split == "val":
                save_png(path / f"native_{name}.png", src if name == "base" else pixels)
        rows.append(
            {
                "id": split,
                "photo": split,
                "split": split,
                "native_to_aligned": [[1, 0, 0], [0, 1, 0]],
            }
        )
    write_json(tmp_path / "manifest.json", {"schema": 1, "size": 512, "samples": rows})
    dataset = Pairs(tmp_path)
    dest = tmp_path / "run"
    args = argparse.Namespace(
        steps=2,
        batch_size=1,
        width=4,
        log_every=1,
        lr=0.001,
        synthetic_probability=0,
        device="cpu",
        seed=59,
    )
    summary = train(dataset, dest, args)
    with (dest / "history.csv").open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    assert summary["best_step"] > 0
    assert float(history[-1]["val_loss"]) < float(history[0]["val_loss"])
    report = evaluate(dataset, dest)
    challenge = report["synthetic_challenge_photo_macro"]
    assert challenge["input_untouched_mae_8bit"] == 0
    assert challenge["input_marked_mae_8bit"] > 0
    assert set(report["photo_macro"]) == {"base", "v1_skin", "train_tint", "unet"}
    with Image.open(dest / "evaluation" / report["faces"][0]["proof"]) as proof:
        assert proof.size == (512 * 4, 512 + 28)
    assert (dest / "evaluation" / "loss.png").is_file()
    assert (
        json.loads((dest / "evaluation" / "metrics.json").read_text())["dataset_sha256"]
        == dataset.fingerprint
    )
    dataset.fingerprint = "different"
    with pytest.raises(ValueError, match="another dataset"):
        evaluate(dataset, dest)
