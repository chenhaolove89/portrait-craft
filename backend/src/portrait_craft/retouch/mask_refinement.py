"""Edge-aware refinement shared by sky and interactive selections."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage

FloatMask = NDArray[np.float32]


def _guided_refine(guide_u8: RGBImage, mask: FloatMask, *, radius_scale: float = 1 / 220) -> FloatMask:
    h, w = mask.shape[:2]
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        guide = cv2.cvtColor(guide_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        r = max(2, min(12, round(min(h, w) * radius_scale)))
        refined = cv2.ximgproc.guidedFilter(guide, mask.astype(np.float32), r, 1e-3)
        return np.clip(refined, 0.0, 1.0).astype(np.float32)
    return np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2), 0.0, 1.0).astype(np.float32)
