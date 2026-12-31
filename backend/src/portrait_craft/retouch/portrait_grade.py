"""Skin-specific light response for the final, display-referred portrait grade."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.precision import FloatRGB
from portrait_craft.retouch.face import AnalyzedFace, Mask

FloatMask = NDArray[np.float32]


def display_luma(rgb: FloatRGB) -> FloatMask:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


@dataclass(frozen=True, slots=True)
class FaceShadowReference:
    """Median lighting of one face with a view of its mask in render coordinates."""

    level: float
    left: int
    top: int
    mask: Mask


def face_shadow_references(
    source: FloatRGB,
    faces: Sequence[AnalyzedFace],
    box: tuple[int, int, int, int],
    *,
    source_faces: Sequence[AnalyzedFace] | None = None,
) -> list[FaceShadowReference]:
    """Always meter the whole face, even for a zoomed crop or a tiny WB sample."""
    left, top, right, bottom = box
    references = []
    if source_faces is None or len(source_faces) != len(faces):
        source_faces = faces
    for face, original in zip(faces, source_faces, strict=True):
        mask = face.skin_mask
        if mask.shape != source.shape[:2]:
            continue
        x, y, w, h = cv2.boundingRect(mask)
        x0, y0 = max(left, x), max(top, y)
        x1, y1 = min(right, x + w), min(bottom, y + h)
        if x0 >= x1 or y0 >= y1:
            continue
        # Measure on the original mask, then apply to the corresponding
        # output mask. Reshaping can move skin over a dark eye or background.
        meter = original.skin_mask
        if meter.shape != source.shape[:2]:
            continue
        if meter is not mask:
            x, y, w, h = cv2.boundingRect(meter)
        step = max(1, (max(w, h) + 127) // 128)
        sample = np.s_[y:y + h:step, x:x + w:step]
        values = display_luma(source[sample])[meter[sample] > 180]
        values = values[(values > 0.08) & (values < 0.96)]
        if values.size < 32:
            continue
        references.append(FaceShadowReference(
            float(np.median(values)), x0 - left, y0 - top, mask[y0:y1, x0:x1],
        ))
    return references


def guide_shadow_response(
    luma: FloatMask, references: Sequence[FaceShadowReference], row: int,
) -> None:
    """Modify only the shadow curve's input. Never blend source texture back in."""
    # Accumulate overlaps before applying a single bounded shift. Keep the
    # accumulators at strip size and skip strips that contain no faces.
    levels: FloatMask | None = None
    weights: FloatMask | None = None
    for ref in references:
        y0 = max(row, ref.top)
        y1 = min(row + luma.shape[0], ref.top + ref.mask.shape[0])
        if y0 >= y1:
            continue
        if levels is None or weights is None:
            levels = np.zeros_like(luma)
            weights = np.zeros_like(luma)
        dest = np.s_[y0 - row:y1 - row, ref.left:ref.left + ref.mask.shape[1]]
        alpha = ref.mask[y0 - ref.top:y1 - ref.top].astype(np.float32) * (1.0 / 255.0)
        levels[dest] += ref.level * alpha
        weights[dest] += alpha
    if levels is None or weights is None:
        return
    # Small variations see almost the same lift as their surroundings.
    # Large differences (deep shadows and glints) keep their own exposure.
    offset = levels / np.maximum(weights, 1e-5) - luma
    luma += np.minimum(weights, 1.0) * (0.82 * offset / (1.0 + np.abs(offset) / 0.16))


def recover_skin_highlights(strip: FloatRGB, strength: float) -> None:
    """Roll off bright skin and protect the hue of near-saturated channels."""
    # Normal warm skin can have a bright red channel at moderate luminance.
    # Independent channel curves desaturate that skin and flatten its texture.
    over = np.maximum(display_luma(strip) - 0.76, 0.0)
    knee = np.minimum(over, 0.14)
    loss = (knee * knee / 0.28 + (over - knee)) * 0.64
    # A single warm channel can clip even at moderate lightness. Reserve
    # the neutral offset for true highlights. At the gamut boundary, reduce
    # chroma toward the same luminance so skin texture is not darkened.
    floor = np.minimum(np.minimum(strip[..., 0], strip[..., 1]), strip[..., 2])
    loss = np.minimum(loss * strength, np.maximum(floor, 0.0))
    strip -= loss[..., None]
    peak = np.maximum(np.maximum(strip[..., 0], strip[..., 1]), strip[..., 2])
    excess = np.maximum(peak - 0.97, 0.0)
    if not np.any(excess):
        return
    shoulder = excess / np.sqrt(1.0 + (4.0 * strength / 0.03**2) * excess * excess)
    trim = np.minimum(excess - shoulder, np.maximum(floor - loss, 0.0))
    # Near neutral, take part of the trim from brightness to keep grey
    # highlights neutral and prevent channel order reversal.
    span = np.maximum(peak - display_luma(strip), np.maximum(0.10, trim))
    mix = trim / span
    for channel in range(3):
        tone = strip[..., channel]
        tone += (peak - tone) * mix - trim