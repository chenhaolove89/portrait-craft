"""Train an offline residual baseline and select a checkpoint on clean held-out photos."""

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from portrait_craft.skin_training.data import Pairs
from portrait_craft.skin_training.model import SkinUNet, objective
from portrait_craft.skin_training.workspace import private_dir, write_json


def move(parts, device):
    return tuple(x.to(device, memory_format=torch.channels_last) for x in parts)


def photo_average(entries):
    groups = defaultdict(list)
    for photo, values in entries:
        groups[photo].append(values)
    keys = next(iter(groups.values()))[0].keys()
    return {
        key: float(np.mean([np.mean([r[key] for r in rows]) for rows in groups.values()]))
        for key in keys
    }


@torch.no_grad()
def validation(model, dataset, device):
    model.eval()
    rows = []
    for row in dataset.val:
        base, final, mask = move((t.unsqueeze(0) for t in dataset.get(row)), device)
        metrics = objective(model(base, mask), final, mask)
        rows.append((row["photo"], {k: v.item() for k, v in metrics.items()}))
    return photo_average(rows)


def train(dataset: Pairs, dest: Path, args):
    if (
        min(args.steps, args.batch_size, args.width, args.log_every) < 1
        or args.lr <= 0
        or not 0 <= args.synthetic_probability <= 1
    ):
        raise ValueError("Invalid training configuration")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Use a matching PyTorch wheel, or select --device cpu."
        )
    amp = device.type == "cuda"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = SkinUNet(args.width).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128)
    dest.mkdir(parents=True, exist_ok=False)
    config = dict(
        vars(args),
        amp=amp,
        torch_version=str(torch.__version__),
        device_name=torch.cuda.get_device_name(device) if amp else "CPU",
        cuda_version=torch.version.cuda,
        parameters=sum(p.numel() for p in model.parameters()),
        dataset_sha256=dataset.fingerprint,
    )
    write_json(dest / "config.json", config)
    best = float("inf")
    best_step = 0
    start = time.perf_counter()
    if amp:
        torch.cuda.reset_peak_memory_stats(device)
    with (dest / "history.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "step",
                "train_window",
                "val_loss",
                "val_l1",
                "val_ssim",
                "val_gradient",
                "seconds",
            ],
        )
        writer.writeheader()
        recent = []
        for step in range(args.steps + 1):
            if step:
                model.train()
                base, target, mask = move(
                    dataset.batch(rng, args.batch_size, args.synthetic_probability), device
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    pred = model(base, mask)
                loss = objective(pred, target, mask)["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                recent.append(loss.detach().item())
            if step % args.log_every and step != args.steps:
                continue
            val = validation(model, dataset, device)
            if not np.isfinite(list(val.values())).all():
                raise FloatingPointError("Non-finite validation metric")
            entry = {
                "step": step,
                "train_window": float(np.mean(recent)) if recent else "",
                **{f"val_{k}": v for k, v in val.items()},
                "seconds": round(time.perf_counter() - start, 2),
            }
            writer.writerow(entry)
            stream.flush()
            recent.clear()
            print(entry, flush=True)
            if val["loss"] < best:
                best, best_step = val["loss"], step
                checkpoint = {
                    "weights": model.state_dict(),
                    "width": args.width,
                    "step": step,
                    "dataset_sha256": dataset.fingerprint,
                }
                torch.save(checkpoint, dest / "best.tmp")
                (dest / "best.tmp").replace(dest / "best.pt")
    summary = {
        "steps": args.steps,
        "best_step": best_step,
        "best_val_loss": best,
        "seconds": round(time.perf_counter() - start, 2),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if amp else 0,
    }
    write_json(dest / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="pairs")
    parser.add_argument("--run", default="smoke")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--synthetic-probability", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=59)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    train(Pairs(private_dir("datasets", args.dataset)), private_dir("runs", args.run), args)


if __name__ == "__main__":
    main()
