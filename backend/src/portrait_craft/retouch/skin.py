"""Conservative blemish cleanup and texture-preserving guided skin smoothing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from portrait_craft.retouch.face import Mask, RGBImage
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter, texture_preserving_inpaint


@dataclass(slots=True)
class BlemishResult:
    image: RGBImage
    candidate_mask: Mask
    candidate_count: int


def _odd_kernel(value: int, *, minimum: int = 3, maximum: int = 15) -> int:
    value = max(minimum, min(maximum, value))
    return value if value % 2 else value + 1


def remove_blemishes(
    image: RGBImage,
    skin_mask: Mask,
    *,
    strength: float,
    child_safe: bool,
    inpainter: OptionalOnnxLamaInpainter | None = None,
) -> BlemishResult:
    """Inpaint only small, moderate-contrast color outliers inside eroded skin."""
    empty = np.zeros(image.shape[:2], dtype=np.uint8)
    if strength <= 0 or not np.any(skin_mask):
        return BlemishResult(image=image.copy(), candidate_mask=empty, candidate_count=0)

    x, y, w, h = cv2.boundingRect(skin_mask)
    face_height = max(h, 1)
    erosion_radius = max(1, min(9, round(face_height * 0.006)))
    erosion = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (erosion_radius * 2 + 1, erosion_radius * 2 + 1),
    )
    core = cv2.erode(skin_mask, erosion) > 220
    if not np.any(core):
        return BlemishResult(image=image.copy(), candidate_mask=empty, candidate_count=0)

    max_radius = max(2.0 if child_safe else 2.5, face_height * (0.005 if child_safe else 0.008))
    median_kernel = _odd_kernel(round(max_radius * 2 + 1), minimum=5, maximum=25)
    local = cv2.medianBlur(image, median_kernel)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    local_lab = cv2.cvtColor(local, cv2.COLOR_RGB2LAB).astype(np.float32)
    dark_delta = local_lab[:, :, 0] - lab[:, :, 0]
    red_delta = lab[:, :, 1] - local_lab[:, :, 1]
    color_distance = np.linalg.norm(lab - local_lab, axis=2)

    core_darkness = dark_delta[core]
    median_darkness = float(np.median(core_darkness))
    mad = float(np.median(np.abs(core_darkness - median_darkness)))
    threshold = max(7.0 + (2.5 if child_safe else 0.0), 3.0 * max(1.0, mad))
    threshold -= min(2.0, strength * 2.0)
    candidates = (
        core
        & (color_distance > threshold * 0.8)
        & ((dark_delta > threshold) | ((red_delta > threshold * 0.7) & (dark_delta > 1.5)))
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates.astype(np.uint8),
        connectivity=8,
    )
    max_area = max(6, int(np.pi * max_radius**2))
    min_area = 2 if face_height < 500 else 3
    skin_l_median = float(np.median(lab[:, :, 0][core]))
    # Adapt the dark-mole floor for deep skin tones while still protecting dark moles on lighter skin.
    mole_floor = min(28.0, max(12.0, skin_l_median * 0.24))
    contrast_scale = float(np.clip(skin_l_median / 150.0, 0.72, 1.15))
    contrast_limit = (48.0 if child_safe else 68.0) * contrast_scale
    accepted: list[tuple[float, int]] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not min_area <= area <= max_area:
            continue
        component = labels == label
        darkest = float(np.min(lab[:, :, 0][component]))
        local_light = float(np.median(local_lab[:, :, 0][component]))
        contrast = local_light - darkest
        if darkest < mole_floor or contrast > contrast_limit:
            continue
        accepted.append((contrast, label))

    limit = 32 if child_safe else 64
    accepted.sort(key=lambda item: item[0])
    selected = accepted[-limit:]
    candidate_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for _, label in selected:
        candidate_mask[labels == label] = 255
    if not selected:
        return BlemishResult(image=image.copy(), candidate_mask=empty, candidate_count=0)

    inpaint_radius = max(2.0, min(9.0, float(round(face_height * 0.0045))))
    inpaint_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inpaint_mask = cv2.dilate(candidate_mask, inpaint_kernel)
    inpaint_mask[skin_mask == 0] = 0
    if inpainter is not None:
        cleaned = inpainter.inpaint(image, inpaint_mask, inpaint_radius, reference_mask=skin_mask)
    else:
        cleaned = texture_preserving_inpaint(
            image, inpaint_mask, inpaint_radius, reference_mask=skin_mask,
        )

    blend = cv2.GaussianBlur(inpaint_mask, (0, 0), 0.65).astype(np.float32) / 255.0
    blend *= skin_mask.astype(np.float32) / 255.0
    blend *= 0.30 + strength * 0.70
    output = image.astype(np.float32)
    output = output * (1.0 - blend[:, :, None]) + cleaned.astype(np.float32) * blend[:, :, None]
    return BlemishResult(
        image=np.rint(np.clip(output, 0, 255)).astype(np.uint8),
        candidate_mask=candidate_mask,
        candidate_count=len(selected),
    )


def smooth_skin(
    image: RGBImage,
    skin_mask: Mask,
    *,
    strength: float,
    preserve_texture: float,
) -> RGBImage:
    """Edge-guided frequency separation with a fixed minimum fine-texture retention."""
    if strength <= 0 or not np.any(skin_mask):
        return image.copy()
    if not hasattr(cv2.ximgproc, "guidedFilter"):
        raise RuntimeError("opencv-contrib-python with ximgproc.guidedFilter is required")

    x, y, w, h = cv2.boundingRect(skin_mask)
    radius = max(2, round(h * 0.025))
    normalized = image.astype(np.float32) / 255.0
    low_frequency = np.empty_like(normalized)
    for channel in range(3):
        low_frequency[:, :, channel] = cv2.ximgproc.guidedFilter(
            normalized,
            normalized[:, :, channel],
            radius,
            0.0008,
        )

    high_frequency = normalized - low_frequency
    even_low_frequency = cv2.GaussianBlur(
        low_frequency,
        (0, 0),
        max(1.0, radius * 3.0),
    )
    texture_keep = max(0.85, min(1.0, preserve_texture))
    target = even_low_frequency + high_frequency * texture_keep
    smoothing_weight = min(0.60, strength * 0.70)
    adjusted = normalized * (1.0 - smoothing_weight) + target * smoothing_weight

    alpha = skin_mask.astype(np.float32) / 255.0
    adjusted = normalized * (1.0 - alpha[:, :, None]) + adjusted * alpha[:, :, None]
    output = image.copy()
    changed = skin_mask > 0
    output[changed] = np.rint(np.clip(adjusted[changed] * 255.0, 0, 255)).astype(np.uint8)
    return output
