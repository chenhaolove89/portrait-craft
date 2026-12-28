"""Session-wide global exposure & white-balance consistency across multi-photo shoots (Route B-3).

Eliminates flash recycle luminance jitter and mixed-lighting color-temperature drift across a
wedding / studio batch without flattening deliberate creative grades or overriding skin hues.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import ColorAdjustments
from portrait_craft.core.models import PresetConfig
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.tonal_math import rgb_to_lab


@dataclass(frozen=True, slots=True)
class FrameBalanceStats:
    """Robust per-frame exposure (log2 luma) and neutral white-balance chromaticity summary."""

    photo_id: str
    effective_ev: float
    neutral_a: float
    neutral_b: float
    has_face: bool


@dataclass(frozen=True, slots=True)
class FrameBalanceDelta:
    """Bounded additive ColorAdjustments deltas to harmonize one photo with its session."""

    delta_exposure: float
    delta_temperature: float
    delta_tint: float


def _linear_luma(rgb_u8: RGBImage) -> NDArray[np.float32]:
    arr = rgb_u8.astype(np.float32) * np.float32(1.0 / 255.0)
    lin = np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4)).astype(np.float32)
    return (0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]).astype(np.float32)


def analyze_frame_exposure_wb(
    photo_id: str,
    image: RGBImage,
    faces: Sequence[AnalyzedFace] | None = None,
) -> FrameBalanceStats:
    """Measure exposure EV and near-neutral ambient white-balance drift for one frame."""
    h, w = image.shape[:2]
    max_side = max(h, w)
    scale = 1.0
    if max_side > 512:
        scale = 512.0 / float(max_side)
        small = cv2.resize(
            image,
            (max(16, round(w * scale)), max(16, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = image

    sh, sw = small.shape[:2]
    luma = _linear_luma(small)
    mid_valid = (luma > 0.015) & (luma < 0.92)
    global_luma = float(np.median(luma[mid_valid])) if int(np.count_nonzero(mid_valid)) >= 32 else float(np.median(luma))
    global_luma = max(0.012, min(0.92, global_luma))

    skin_luma: float | None = None
    skin_mask_small = np.zeros((sh, sw), dtype=bool)
    if faces:
        for face in faces:
            if face.skin_mask.shape[:2] == (sh, sw):
                m = face.skin_mask > 160
            else:
                m = cv2.resize(face.skin_mask, (sw, sh), interpolation=cv2.INTER_AREA) > 160
            skin_mask_small |= m
        if int(np.count_nonzero(skin_mask_small)) >= 24:
            skin_vals = luma[skin_mask_small]
            skin_luma = max(0.015, min(0.92, float(np.median(skin_vals))))

    # Anchor exposure on subject skin (55%) + global midtones (45%) when faces exist.
    eff_luma = 0.55 * skin_luma + 0.45 * global_luma if skin_luma is not None else global_luma
    effective_ev = float(math.log2(max(eff_luma, 1e-4)))

    # Estimate ambient white-balance drift from low-chroma near-neutral pixels (gowns, walls, sky, shadows)
    # while explicitly excluding facial skin and dead-white saturated blowouts.
    lab = rgb_to_lab(small)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(a_ch, b_ch)
    min_px = max(48, int(sh * sw * 0.03))
    not_clipped = np.max(small, axis=2) < 252
    neutral_cand = (l_ch >= 20.0) & (l_ch <= 97.5) & (chroma <= 24.0) & (~skin_mask_small) & not_clipped
    if int(np.count_nonzero(neutral_cand)) < min_px:
        not_dead_white = np.min(small, axis=2) < 250
        neutral_cand = (l_ch >= 16.0) & (l_ch <= 98.5) & (chroma <= 30.0) & (~skin_mask_small) & not_dead_white
    if int(np.count_nonzero(neutral_cand)) < 24:
        neutral_cand = (l_ch >= 16.0) & (l_ch <= 98.5) & (chroma <= 30.0)
    if int(np.count_nonzero(neutral_cand)) >= 16:
        # Prefer brighter near-neutral highlights (white dresses, studio walls) when present.
        hi_neutral = neutral_cand & (l_ch >= 50.0) & (chroma <= 20.0)
        use_mask = hi_neutral if int(np.count_nonzero(hi_neutral)) >= 32 else neutral_cand
        neutral_a = float(np.median(a_ch[use_mask]))
        neutral_b = float(np.median(b_ch[use_mask]))
    else:
        neutral_a = 0.0
        neutral_b = 0.0

    return FrameBalanceStats(
        photo_id=photo_id,
        effective_ev=round(effective_ev, 4),
        neutral_a=round(neutral_a, 3),
        neutral_b=round(neutral_b, 3),
        has_face=skin_luma is not None,
    )


def session_lighting_groups(stats: Sequence[FrameBalanceStats]) -> dict[str, int]:
    """Separate repeated lighting conditions, independent of selection or file order.

    A gap in exposure alone can be flash jitter. Require a gap on a neutral Lab
    axis with nearby supporting frames on both sides, plus an exposure change
    unless the color gap itself is large. A lone outlier stays in the session.
    """
    if len(stats) < 4:
        return {}
    pending = [list(stats)]
    groups: dict[str, int] = {}
    group_id = 0
    while pending:
        frames = pending.pop()
        best_gap = 0.0
        split = None
        for axis in ("neutral_b", "neutral_a"):
            ordered = sorted(frames, key=lambda f: getattr(f, axis))
            values = [getattr(f, axis) for f in ordered]
            for i in range(2, len(ordered) - 1):
                gap = values[i] - values[i - 1]
                if gap < 8.0 or gap <= best_gap:
                    continue
                if max(values[i - 1] - values[i - 2], values[i + 1] - values[i]) > gap / 2:
                    continue
                if gap < 12.0:
                    left_ev = float(np.median([f.effective_ev for f in ordered[:i]]))
                    right_ev = float(np.median([f.effective_ev for f in ordered[i:]]))
                    if abs(left_ev - right_ev) < 0.65:
                        continue
                best_gap = gap
                split = ordered[:i], ordered[i:]
        if split is not None:
            pending.extend(split)
        else:
            groups.update((f.photo_id, group_id) for f in frames)
            group_id += 1
    return groups


def compute_session_exposure_wb_deltas(
    stats: Sequence[FrameBalanceStats],
    *,
    strength: float = 0.65,
    anchor_index: int | None = None,
    lighting_groups: Mapping[str, int] | None = None,
) -> dict[str, FrameBalanceDelta]:
    """Balance each lighting group independently. An anchor only controls its own group."""
    s = float(np.clip(strength, 0.0, 1.0))
    if len(stats) < 2 or s <= 0.0:
        return {}

    if lighting_groups is None:
        lighting_groups = session_lighting_groups(stats)
    grouped: dict[int, list[FrameBalanceStats]] = {}
    for item in stats:
        grouped.setdefault(lighting_groups.get(item.photo_id, 0), []).append(item)
    anchor = stats[anchor_index] if anchor_index is not None and 0 <= anchor_index < len(stats) else None
    deltas = {}
    for group in grouped.values():
        deltas.update(_balance_group(group, s, anchor if anchor in group else None))
    return deltas


def _balance_group(
    stats: Sequence[FrameBalanceStats], s: float, anchor: FrameBalanceStats | None,
) -> dict[str, FrameBalanceDelta]:
    if anchor is not None:
        target_ev = anchor.effective_ev
        target_a = anchor.neutral_a
        target_b = anchor.neutral_b
    else:
        target_ev = float(np.median([item.effective_ev for item in stats]))
        target_a = float(np.median([item.neutral_a for item in stats]))
        target_b = float(np.median([item.neutral_b for item in stats]))

    deltas: dict[str, FrameBalanceDelta] = {}
    for item in stats:
        raw_ev = (target_ev - item.effective_ev) * s
        # Ignore sub-noticeable micro-jitter (< 0.03 EV) so already consistent frames stay untouched.
        d_ev = 0.0 if abs(raw_ev) < 0.03 else float(np.clip(raw_ev, -0.85, 0.85))

        # Match adjustments.py Lab color mapping: yellow += 20 * temperature, red += 10 * tint + 2.5 * temperature.
        raw_db = (target_b - item.neutral_b) * s
        raw_da = (target_a - item.neutral_a) * s
        d_temp = 0.0 if abs(raw_db) < 0.45 else float(np.clip(raw_db / 20.0, -0.28, 0.28))
        d_tint_raw = (raw_da - 2.5 * d_temp) / 10.0
        d_tint = 0.0 if abs(raw_da) < 0.45 else float(np.clip(d_tint_raw, -0.18, 0.18))

        deltas[item.photo_id] = FrameBalanceDelta(
            delta_exposure=round(d_ev, 4),
            delta_temperature=round(d_temp, 4),
            delta_tint=round(d_tint, 4),
        )
    return deltas


def apply_balance_delta_to_preset(
    preset: PresetConfig,
    delta: FrameBalanceDelta | None,
) -> PresetConfig:
    """Overlay bounded session exposure & WB deltas non-destructively onto a preset's ColorAdjustments."""
    if delta is None or (
        abs(delta.delta_exposure) < 1e-4
        and abs(delta.delta_temperature) < 1e-4
        and abs(delta.delta_tint) < 1e-4
    ):
        return preset
    base_color: ColorAdjustments = preset.adjustments.color
    updated_color = base_color.model_copy(
        update={
            "exposure": round(float(np.clip(base_color.exposure + delta.delta_exposure, -4.0, 4.0)), 4),
            "temperature": round(float(np.clip(base_color.temperature + delta.delta_temperature, -1.0, 1.0)), 4),
            "tint": round(float(np.clip(base_color.tint + delta.delta_tint, -1.0, 1.0)), 4),
        }
    )
    updated_adj = preset.adjustments.model_copy(update={"color": updated_color})
    return preset.model_copy(update={"adjustments": updated_adj})
