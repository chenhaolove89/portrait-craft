"""Use a generated reference to correct residual blemish contrast on original skin."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import Mask, RGBImage
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

type BeautyGuide = Callable[[RGBImage], RGBImage | None]
type FloatImage = NDArray[np.float32]


def _skin_contrast(lab: FloatImage, skin: FloatImage, face_height: int) -> FloatImage:
    weighted = lab * skin[..., None]

    def local_mean(sigma: float) -> FloatImage:
        support = cv2.GaussianBlur(skin, (0, 0), sigma)
        return cv2.GaussianBlur(weighted, (0, 0), sigma) / np.maximum(support[..., None], 1e-4)

    # Work at the size of a skin mark so high-resolution pores and compression
    # noise do not accumulate into a large fabricated blemish region.
    return local_mean(max(0.75, face_height * 0.007)) - local_mean(max(3.0, face_height * 0.046))


def _residual_blemishes(
    contrast: FloatImage,
    safe: NDArray[np.bool_],
    face_height: int,
    blush: FloatImage | None,
) -> Mask | None:
    light, red, yellow = cv2.split(contrast)
    red_dominant = red > 1.25 + 0.85 * np.maximum(yellow, 0.0)
    core = safe & red_dominant & (red >= 3.2) & ((light < -0.75) | (red >= 5.2))
    if blush is not None:
        # A cheek color wash can cover a blemish. Inside suspected blush,
        # accept only a concentrated red mark with independent dark relief.
        core &= (blush < 0.28) | ((red >= 4.8) & (light <= -1.6))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        core.astype(np.uint8), connectivity=8,
    )
    selected = np.zeros(core.shape, dtype=np.uint8)
    min_area = max(3, round((face_height * 0.004) ** 2))
    max_span = max(8, round(face_height * 0.17))
    accepted = 0
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area < min_area or max(width, height) > min(max_span, 3 * min(width, height)):
            continue
        region = np.s_[y : y + height, x : x + width]
        selected[region][labels[region] == label] = 255
        accepted += 1
    area = np.count_nonzero(selected)
    usable = np.count_nonzero(safe)
    if accepted < 2 or not max(10, usable * 0.004) <= area <= usable * 0.12:
        return None
    return selected


def _aligned_guide(source: RGBImage, guide: RGBImage) -> RGBImage | None:
    if guide.shape != source.shape or guide.dtype != np.uint8:
        return None
    height, width = source.shape[:2]
    scale = min(1.0, 512.0 / max(height, width))
    small = (max(2, round(width * scale)), max(2, round(height * scale)))

    def detail(image: RGBImage) -> FloatImage:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, small, interpolation=cv2.INTER_AREA).astype(np.float32)
        return gray - cv2.GaussianBlur(gray, (0, 0), 2.0)

    window = cv2.createHanningWindow(small, cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(detail(source), detail(guide), window)
    if (
        not np.isfinite((dx, dy, response)).all()
        or response < 0.16
        or np.hypot(dx, dy) > max(1.5, 0.022 * min(small))
    ):
        return None
    return cv2.warpAffine(
        guide,
        np.array([[1.0, 0.0, dx / scale], [0.0, 1.0, dy / scale]], dtype=np.float32),
        (width, height),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def repair_residual_blemishes(
    source: RGBImage,
    base: RGBImage,
    skin_mask: Mask,
    protection: FloatImage,
    *,
    face_height: int,
    strength: float,
    generate: BeautyGuide,
    blush: FloatImage | None = None,
) -> RGBImage | None:
    """Reduce only persistent red blemishes supported by a registered reference."""
    if strength <= 0.0 or face_height < 72 or min(base.shape[:2]) < 72:
        return None
    pad = max(1, min(12, round(face_height * 0.009)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    lab = rgb_to_lab(base)
    eligible_skin = (skin_mask >= 215) & (protection < 0.28)

    def select_regions(
        skin: NDArray[np.bool_], blush_guard: FloatImage | None,
    ) -> tuple[Mask | None, FloatImage, FloatImage]:
        safe = cv2.erode(
            skin.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0,
        ).astype(bool)
        weights = safe.astype(np.float32)
        if np.count_nonzero(safe) < 128:
            return None, weights, lab
        contrast = _skin_contrast(lab, weights, face_height)
        return _residual_blemishes(contrast, safe, face_height, blush_guard), weights, contrast

    blemishes, weights, contrast = select_regions(eligible_skin, blush)
    if blemishes is None and blush is not None and np.any(blush >= 0.28):
        # A broad blush wash can also skew the color reference of nearby
        # bare cheek skin. Retry with the wash excluded from that reference.
        blemishes, weights, contrast = select_regions(eligible_skin & (blush < 0.28), None)
    if blemishes is None:
        return None

    guide = generate(source)
    if guide is None:
        return None
    aligned = _aligned_guide(source, guide)
    if aligned is None:
        return None
    guide_contrast = _skin_contrast(rgb_to_lab(aligned), weights, face_height)
    light, red, _ = cv2.split(contrast)
    guide_light, guide_red, _ = cv2.split(guide_contrast)
    # Compare each result to its own nearby skin. Broad color changes and
    # generated skin texture are never transferred to the original.
    red_reduction = np.minimum(
        np.maximum(red - 0.7, 0.0), np.clip(red - guide_red - 0.45, 0.0, 12.0),
    )
    light_recovery = np.minimum(
        np.maximum(-light, 0.0) * 0.5, np.clip(guide_light - light, 0.0, 4.0),
    )
    # Taper into the weaker red edge of each detected mark, inside the same
    # safe skin region. The surrounding skin is never used as a blend target.
    feather = cv2.GaussianBlur(
        cv2.dilate(blemishes, kernel).astype(np.float32) / 255.0,
        (0, 0),
        max(0.75, face_height * 0.004),
    )
    alpha = (
        feather
        * weights
        * smoothstep(red, 0.7, 3.2)
        * smoothstep(red_reduction, 0.2, 1.6)
        * min(1.0, strength * 1.35)
    )
    affected = alpha > 1e-3
    if not np.any(affected):
        return None
    original = lab[affected, None]
    adjusted = original.copy()
    adjusted[:, 0, 0] += light_recovery[affected] * alpha[affected]
    adjusted[:, 0, 1] -= red_reduction[affected] * alpha[affected]
    delta = lab_to_rgb(adjusted).astype(np.int16) - lab_to_rgb(original).astype(np.int16)
    if not np.any(delta):
        return None
    result = base.copy()
    result[affected] = np.clip(base[affected].astype(np.int16) + delta[:, 0], 0, 255)
    return result
