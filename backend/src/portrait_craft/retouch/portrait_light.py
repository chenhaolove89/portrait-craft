"""Conservative per-face fill estimates from visible skin and surrounding light."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.skin_tone import (
    SkinToneMetrics,
    _scalar_smoothstep,
    compute_group_skin_tone_target,
    compute_ita_metrics,
)
from portrait_craft.retouch.tonal_math import rgb_to_lab


@dataclass(frozen=True, slots=True)
class FaceLighting:
    """Optional whitening reference and maximum extra fill in display lightness units."""

    target_l: float | None = None
    fill: float = 0.0


@dataclass(frozen=True, slots=True)
class _Reading:
    tone: SkinToneMetrics
    lower: float
    upper: float


def _read_skin(image: RGBImage, face: AnalyzedFace) -> _Reading | None:
    # Sample the whole face at a bounded cost, including off-screen subjects
    # when the renderer was asked for a zoomed crop.
    x0, y0, x1, y1 = face.bounds
    if (
        face.skin_mask.shape != image.shape[:2]
        or min(image.shape[1], x1) - max(x0, 0) < 12
        or min(image.shape[0], y1) - max(y0, 0) < 12
    ):
        return None
    left, top, w, h = cv2.boundingRect(face.skin_mask)
    if min(w, h) < 12:
        return None
    step = max(1, (max(w, h) + 159) // 160)
    region = np.s_[top:top + h:step, left:left + w:step]
    mask = face.skin_mask[region]
    lab = rgb_to_lab(image[region])
    light = lab[..., 0]
    core = light[mask > 155]
    clean = core[(core > 22) & (core < 91)]
    # Reject silhouettes and severely clipped faces. A few valid edge
    # samples are not evidence of a recoverable skin exposure.
    if clean.size < 48 or clean.size < 0.55 * core.size:
        return None
    low, high = np.percentile(clean, (30, 80))
    return _Reading(compute_ita_metrics(lab, mask), float(low), float(high))


def _group_light(readings: Sequence[_Reading | None]) -> list[FaceLighting]:
    result = [FaceLighting() for _ in readings]
    # Neither a dark complexion nor a near-white key light is a neutral
    # exposure reference for other people.
    eligible = [
        r for r in readings
        if r is not None and 46 <= r.tone.l_med <= 83 and r.tone.ita_deg >= 20
    ]
    if len(eligible) >= 3:
        # An isolated, very bright face should not set the exposure for a group.
        median = float(np.median([r.tone.l_med for r in eligible]))
        eligible = [r for r in eligible if abs(r.tone.l_med - median) <= 11.0]
    target = compute_group_skin_tone_target([r.tone for r in eligible])
    if target is None:
        return result
    # A shadow on just one side changes the shape of a face's luminance
    # distribution. A difference in overall illumination translates it.
    upper, middle, lower = np.percentile(
        [(r.upper, r.tone.l_med, r.lower) for r in eligible], 85, axis=0,
    )
    a_ref, b_ref = np.median(
        [(r.tone.a_med, r.tone.b_med) for r in eligible if r.tone.l_med >= middle], axis=0,
    )
    for index, reading in enumerate(readings):
        if reading is None or reading not in eligible:
            continue
        tone = reading.tone
        gap = min(float(middle), target) - tone.l_med
        if gap < 1.2:
            continue
        high_gap = float(upper) - reading.upper
        low_gap = float(lower) - reading.lower
        chroma_gap = math.hypot(tone.a_med - a_ref, tone.b_med - b_ref)
        agreement = (
            (1.0 - _scalar_smoothstep(abs(low_gap - high_gap), 3.0, 9.0))
            * (1.0 - _scalar_smoothstep(chroma_gap, 2.5, 7.0))
            * (1.0 - _scalar_smoothstep(float(middle) - tone.l_med, 10.0, 18.0))
            * _scalar_smoothstep(tone.ita_deg, 20.0, 34.0)
        )
        common = max(0.0, min(gap, low_gap, high_gap))
        confidence = agreement * _scalar_smoothstep(common, 1.0, 5.0)
        if confidence * gap <= 1.2:
            continue
        # Preserve light on already bright cheeks and leave room for the
        # independent whitening control. Never darken the brighter subject.
        room = 1.0 - _scalar_smoothstep(reading.upper, 74.0, 82.0)
        fill = min(5.2, common * 0.78) * confidence * room
        result[index] = FaceLighting(tone.l_med + gap * confidence, fill)
    return result


def meter_portrait_light(
    image: RGBImage,
    faces: Sequence[AnalyzedFace],
    *,
    excluded: frozenset[int] = frozenset(),
) -> list[FaceLighting]:
    """Use the original scene for stable, exposure-only fill, with no full-frame float maps."""
    readings = [
        None if idx in excluded else _read_skin(image, face)
        for idx, face in enumerate(faces)
    ]
    result = _group_light(readings)
    if not any(r is not None and r.tone.l_med < 60 for r in readings):
        return result

    height, width = image.shape[:2]
    scale = min(1.0, 320.0 / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    thumbnail = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    light = rgb_to_lab(thumbnail)[..., 0]
    available = np.ones(light.shape, dtype=bool)
    boxes = [
        tuple(max(0, min(bound, round(p * scale))) for p, bound in zip(face.bounds, size * 2, strict=True))
        for face in faces
    ]
    for left, top, right, bottom in boxes:
        available[top:bottom, left:right] = False
    for index, reading in enumerate(readings):
        if reading is None or reading.tone.l_med >= 60.0:
            continue
        # Look behind and beside the head. Bright foreground dresses, lamps
        # and tiny highlights must not trigger full-face backlight correction.
        left, top, right, bottom = boxes[index]
        w, h = right - left, bottom - top
        if min(w, h) < 6:
            continue
        area = np.s_[max(0, top - h):top + h // 2, max(0, left - w):right + w]
        around = light[area][available[area]]
        if around.size < 64:
            continue
        background = float(np.percentile(around, 60))
        level = reading.tone.l_med
        backlight = (
            _scalar_smoothstep(background, 58.0, 73.0)
            * _scalar_smoothstep(background - level, 13.0, 28.0)
            * _scalar_smoothstep(60.0 - level, 0.0, 15.0)
        )
        if backlight > 0.02:
            prior = result[index]
            result[index] = FaceLighting(prior.target_l, max(prior.fill, 6.2 * backlight))
    return result
