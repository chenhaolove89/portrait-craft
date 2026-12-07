"""Local paired crops and skin-only synthetic corruption."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from portrait_craft.skin_training.workspace import file_hash


def read_png(path: Path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Corrupt sample: {path}")
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


@lru_cache(maxsize=32)
def load_face(path: Path):
    return tuple(read_png(path / f"{name}.png") for name in ("base", "final", "mask"))


def tensor(image: np.ndarray) -> torch.Tensor:
    divisor = 65535 if image.dtype == np.uint16 else 255
    if image.ndim == 2:
        image = image[:, :, None]
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().div_(divisor)


def blemishes(clean: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add a small red mark and a broad color patch to a clean target."""
    h, w = mask.shape
    out = clean.astype(np.float32)
    ys, xs = np.nonzero(mask > 235)
    if not len(xs):
        return clean.copy()
    for radius, color in ((rng.uniform(2, 6), [22, -9, -6]), (rng.uniform(9, 25), [-6, -10, 12])):
        i = rng.integers(len(xs))
        x, y = xs[i], ys[i]
        extent = int(np.ceil(3 * radius))
        left, top = max(0, x - extent), max(0, y - extent)
        right, bottom = min(w, x + extent + 1), min(h, y + extent + 1)
        yy, xx = np.ogrid[top:bottom, left:right]
        opacity = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * radius**2))
        opacity *= mask[top:bottom, left:right] / 255
        out[top:bottom, left:right] += (
            opacity[:, :, None] * np.float32(color) * rng.uniform(0.6, 1.4)
        )
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


class Pairs:
    def __init__(self, path: Path):
        self.path = path
        manifest = path / "manifest.json"
        self.fingerprint = file_hash(manifest)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("schema") != 1 or data.get("size") != 512:
            raise ValueError("Unsupported dataset schema or alignment size")
        self.samples = data["samples"]
        self.train_photos = {}
        self.val = []
        splits = {}
        for row in self.samples:
            group, split = row["photo"], row["split"]
            if split != splits.setdefault(group, split):
                raise ValueError(f"Photo appears in both splits: {group}")
            if split == "train":
                self.train_photos.setdefault(group, []).append(row)
            elif split == "val":
                self.val.append(row)
            else:
                raise ValueError(f"Unknown split: {split}")
        if not self.train_photos or not self.val:
            raise ValueError("Training and validation both require at least one usable face")

    def get(self, row, rng=None, synthetic_probability=0):
        base, final, mask = load_face(self.path / row["id"])
        if rng is not None:
            if rng.random() < synthetic_probability:
                base = blemishes(final, mask, rng)
            if rng.random() < 0.5:
                base, final, mask = (a[:, ::-1] for a in (base, final, mask))
        return tensor(base), tensor(final), tensor(mask)

    def batch(self, rng, count, probability):
        groups = list(self.train_photos.values())
        faces = []
        for _ in range(count):
            group = groups[rng.integers(len(groups))]
            faces.append(self.get(group[rng.integers(len(group))], rng, probability))
        return tuple(torch.stack(part) for part in zip(*faces, strict=True))
