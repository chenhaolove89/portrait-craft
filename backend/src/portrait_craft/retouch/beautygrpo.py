"""Frequency-separated generative portrait fusion and residual blemish contrast repair."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import Mask, RGBImage
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

type BeautyGuide = Callable[[RGBImage], RGBImage | None]
type FloatImage = NDArray[np.float32]


def _masked_gaussian(lab: FloatImage, support: FloatImage, sigma: float) -> FloatImage:
    """Normalized Gaussian blur over `support` so out-of-skin pixels cannot bleed across masks."""
    weighted = lab * support[..., None]
    denom = cv2.GaussianBlur(support, (0, 0), sigma)
    return cv2.GaussianBlur(weighted, (0, 0), sigma) / np.maximum(denom[..., None], 1e-4)


def _skin_contrast(lab: FloatImage, skin: FloatImage, face_height: int) -> FloatImage:
    # Work at the size of a skin mark so high-resolution pores and compression
    # noise do not accumulate into a large fabricated blemish region.
    return _masked_gaussian(lab, skin, max(0.75, face_height * 0.007)) - _masked_gaussian(
        lab, skin, max(3.0, face_height * 0.046),
    )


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


def fuse_generative_portrait_guide(
    source: RGBImage,
    base: RGBImage,
    skin_mask: Mask,
    protection: FloatImage,
    *,
    face_height: int,
    strength: float,
    generate: BeautyGuide,
    preserve_texture: float = 0.90,
    blush: FloatImage | None = None,
) -> RGBImage | None:
    """Transfer multi-band AI skin/lighting refinement while locking identity and native pores.

    Decomposes both the conventional retouch `base` and the aligned generative `guide` into three
    CIE-LAB spatial bands inside the semantic skin support:
      1. Low frequency (tonal sculpture, under-eye shadows, patchy glare): mean-centered so global
         exposure or white-balance drift from the diffusion model is completely cancelled.
      2. Mid frequency (blemishes, acne, fine creases, uneven redness): transferred directly with
         conservative per-channel bounds.
      3. Ultra-high frequency (native camera pores and micro-grain): anchored to `base` according
         to `preserve_texture` so 4K/8K portraits never turn waxy.
    Protected features (eyes, brows, lips, teeth, hair, glasses, jewelry, moles, background) stay
    strictly byte-exact.
    """
    eff_strength = float(np.clip(strength, 0.0, 1.0))
    if eff_strength <= 0.0 or face_height < 72 or min(base.shape[:2]) < 72:
        return None

    skin_u8 = skin_mask
    prot = np.clip(protection.astype(np.float32), 0.0, 1.0)
    hard_allow = (skin_u8 > 0) & (prot < 0.55)
    core_skin = (skin_u8 >= 190) & (prot < 0.35)
    if int(np.count_nonzero(core_skin)) < 128:
        return None

    pad = max(1, min(10, round(face_height * 0.007)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    eroded = cv2.erode(
        core_skin.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    if int(np.count_nonzero(eroded)) < 96:
        eroded = core_skin.astype(np.uint8)

    feather_sigma = max(0.85, face_height * 0.0055)
    soft_skin = cv2.GaussianBlur(eroded.astype(np.float32), (0, 0), feather_sigma)
    shield = 1.0 - smoothstep(prot, 0.12, 0.52)
    alpha = (soft_skin * shield * (skin_u8.astype(np.float32) / 255.0)).astype(np.float32)
    alpha[~hard_allow] = 0.0
    if int(np.count_nonzero(alpha > 0.15)) < 96:
        return None

    guide = generate(source)
    if guide is None:
        return None
    aligned = _aligned_guide(source, guide)
    if aligned is None:
        return None

    base_lab = rgb_to_lab(base)
    guide_lab = rgb_to_lab(aligned)

    support = np.clip(alpha, 0.0, 1.0)
    sigma_pore = max(0.85, face_height * 0.0042)
    sigma_low = max(4.2, face_height * 0.036)

    base_mid_low = _masked_gaussian(base_lab, support, sigma_pore)
    guide_mid_low = _masked_gaussian(guide_lab, support, sigma_pore)
    base_low = _masked_gaussian(base_lab, support, sigma_low)
    guide_low = _masked_gaussian(guide_lab, support, sigma_low)

    base_mid = base_mid_low - base_low
    guide_mid = guide_mid_low - guide_low
    base_high = base_lab - base_mid_low
    guide_high = guide_lab - guide_mid_low

    # Cancel global skin exposure / white-balance offset introduced by generative decoding.
    mean_weights = support
    if blush is not None:
        blush_f = np.clip(blush.astype(np.float32), 0.0, 1.0)
        bare_weights = support * (1.0 - 0.8 * smoothstep(blush_f, 0.25, 0.72))
        if float(bare_weights.sum()) >= 64.0:
            mean_weights = bare_weights
    else:
        blush_f = None

    weight_sum = max(float(mean_weights.sum()), 1e-4)
    raw_low_diff = guide_low - base_low
    global_shift = np.sum(raw_low_diff * mean_weights[..., None], axis=(0, 1)) / weight_sum
    local_low_delta = raw_low_diff - global_shift[None, None, :]
    local_low_delta[..., 0] = np.clip(local_low_delta[..., 0], -9.5, 11.5)
    local_low_delta[..., 1] = np.clip(local_low_delta[..., 1], -7.5, 7.5)
    local_low_delta[..., 2] = np.clip(local_low_delta[..., 2], -7.5, 7.5)

    mid_delta = guide_mid - base_mid
    mid_delta[..., 0] = np.clip(mid_delta[..., 0], -12.0, 14.0)
    mid_delta[..., 1] = np.clip(mid_delta[..., 1], -14.0, 10.0)
    mid_delta[..., 2] = np.clip(mid_delta[..., 2], -10.0, 10.0)

    tex_keep = float(np.clip(preserve_texture, 0.72, 1.0))
    high_transfer = (1.0 - tex_keep) * 0.35
    high_delta = np.clip((guide_high - base_high) * high_transfer, -3.0, 3.0)

    low_weight = min(0.78, eff_strength * 0.75)
    mid_weight = min(0.92, eff_strength * 0.95)
    total_delta = low_weight * local_low_delta + mid_weight * mid_delta + eff_strength * high_delta

    if blush_f is not None:
        # Preserve intentional cheek blush while still letting dark-red spot repairs pass through.
        blush_guard = 1.0 - 0.78 * smoothstep(blush_f, 0.25, 0.72)
        spot_override = smoothstep(-mid_delta[..., 1], 2.2, 5.5) * smoothstep(-base_mid[..., 0], 0.8, 2.6)
        chroma_gate = np.maximum(blush_guard, spot_override).astype(np.float32)
        total_delta[..., 1] *= chroma_gate
        total_delta[..., 2] *= chroma_gate

    affected = alpha > 1e-3
    if not np.any(affected):
        return None
    original = base_lab[affected, None]
    adjusted = original + (total_delta[affected] * alpha[affected, None])[:, None, :]
    adjusted[:, 0, 0] = np.clip(adjusted[:, 0, 0], 0.0, 100.0)
    delta_rgb = lab_to_rgb(adjusted).astype(np.int16) - lab_to_rgb(original).astype(np.int16)
    if not np.any(delta_rgb):
        return None
    result = base.copy()
    result[affected] = np.clip(base[affected].astype(np.int16) + delta_rgb[:, 0], 0, 255).astype(np.uint8)
    return result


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
