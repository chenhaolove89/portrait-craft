"""Share a native BiRefNet input between fit and original-size views on Apple Silicon."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.ai_runtime.cache import compute_array_sha256
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.mlx_provider import MLX, apple_providers

MODEL_SIDES = {"birefnet-portrait-fp16": 1024, "birefnet-hr-matting": 2048}


@dataclass(frozen=True, slots=True)
class MatteSource:
    model_id: str
    digest: str
    height: int
    width: int
    pixels: NDArray[np.uint8]


def can_share(snapshot: Any, model_id: str) -> bool:
    """Never allocate or read the shared grid for CPU and Core ML requests."""
    return (
        model_id in MODEL_SIDES and is_apple_silicon()
        and getattr(getattr(snapshot, "gpu", None), "vendor", None) == "apple"
        and apple_providers(model_id, (snapshot.selected_provider,))[0] == MLX
    )


def make_source(manager: Any, rgb: NDArray[np.float32]) -> MatteSource | None:
    """Resize exactly the 8-bit original that will be used at 1:1. Retain at most 12 MiB."""
    if not is_apple_silicon() or manager is None:
        return None
    candidates = manager.resolve_slot_candidates("matte")
    if not candidates:
        return None
    spec = candidates[0][0]
    side = MODEL_SIDES.get(spec.id)
    h, w = rgb.shape[:2]
    if side is None or spec.input_size != side or max(h, w) <= side or not can_share(manager.snapshot, spec.id):
        return None
    try:
        # Keep the same rounding as WorkingImage.to_image without a second
        # full-size floating point buffer or a PIL copy at source resolution.
        original = np.empty(rgb.shape, np.uint8)
        stripe = max(1, 262144 // w)
        for y in range(0, h, stripe):
            region = slice(y, y + stripe)
            original[region] = np.rint(rgb[region] * 255).astype(np.uint8)
        pixels = cv2.resize(original, (side, side), interpolation=cv2.INTER_AREA)
        pixels.flags.writeable = False
        return MatteSource(spec.id, compute_array_sha256(original), h, w, pixels)
    except (MemoryError, cv2.error):
        return None


def grid_key(height: int, width: int) -> str:
    return f"native-alpha-v1_{height}x{width}"


def valid_grid(values: dict | None, side: int) -> NDArray[np.float32] | None:
    raw = values.get("alpha") if values else None
    if (
        raw is not None and raw.shape == (side, side) and raw.dtype == np.float32
        and np.isfinite(raw).all() and raw.min() >= 0 and raw.max() <= 1
    ):
        return raw
    return None
