"""Session-wide global exposure & white-balance consistency across multi-photo shoots (Route B-3).

Eliminates flash recycle luminance jitter and mixed-lighting color-temperature drift across a
wedding / studio batch without flattening deliberate creative grades or overriding skin hues.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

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
    has_neutral: bool = True
    skin_ev: float | None = None
    ambient: bytes = field(default=b"", repr=False)
    skin_b: float | None = None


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


def _temperature_bound(image: RGBImage, lab: NDArray[np.float32], background: NDArray[np.bool_]) -> float:
    """A single clipped channel can bound a cast, but cannot identify a white point."""
    # Require a broad highlight with both surviving channels describing
    # the same warm/cool ordering. Never estimate tint from this.
    red, green, blue = cv2.split(image)
    high = (green >= 180) & (green <= 246) & background & (np.abs(lab[..., 2]) <= 18)
    support = max(48, int(image.shape[0] * image.shape[1] * 0.15))
    for bright, low, sign in ((blue, red, -1), (red, blue, 1)):
        mask = high & (bright >= 252) & (green >= low.astype(np.int16) + 8)
        if np.count_nonzero(mask) >= support:
            value = float(np.median(lab[..., 2][mask]))
            if value * sign >= 3:
                return value
    return 0.0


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
    skin_exclusion = np.zeros_like(skin_mask_small)
    if faces:
        for face in faces:
            mask = face.skin_mask
            if mask.shape[:2] != (sh, sw):
                mask = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA)
            skin_mask_small |= mask > 160
            # Skin is useful for exposure, but even the feathered edges of
            # cheeks and foreheads can bias a sparse white-balance sample.
            # A retouch matte has holes for eyes, brows and lips. When
            # bright walls clip those holes can be the only "neutrals".
            outline = (mask > 32).astype(np.uint8)
            contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, width, height = cv2.boundingRect(contour)
                # Include the forehead where the skin retouch fades out.
                top = max(0, y - math.ceil(0.06 * height))
                skin_exclusion[top : y + height, x : x + width] = True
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
    neutral_cand = (l_ch >= 20.0) & (l_ch <= 97.5) & (chroma <= 24.0) & (~skin_exclusion) & not_clipped
    if int(np.count_nonzero(neutral_cand)) < min_px:
        neutral_cand = (l_ch >= 16.0) & (l_ch <= 98.5) & (chroma <= 30.0) & (~skin_exclusion) & not_clipped
    # On a tight portrait with a coloured backdrop there may be no useful
    # white reference. A missing observation must not count as a grey one.
    min_support = max(24, int(sh * sw * 0.002))
    has_neutral = int(np.count_nonzero(neutral_cand)) >= min_support
    if has_neutral:
        # Prefer brighter near-neutral highlights (white dresses, studio walls) when present.
        hi_neutral = neutral_cand & (l_ch >= 50.0) & (chroma <= 20.0)
        use_mask = hi_neutral if int(np.count_nonzero(hi_neutral)) >= min_support else neutral_cand
        neutral_a = float(np.median(a_ch[use_mask]))
        neutral_b = float(np.median(b_ch[use_mask]))
    else:
        neutral_a = 0.0
        neutral_b = 0.0

    # Keep the original joint meter for exposure. Where there is a large
    # enough, well-exposed skin sample, retain that independent reading too.
    skin_ev = None
    if (
        skin_luma is not None
        and 0.03 < skin_luma < 0.83
        and np.count_nonzero(skin_mask_small) >= max(64, sh * sw * 0.001)
    ):
        skin_ev = round(math.log2(skin_luma), 4)

    skin_b = float(np.median(b_ch[skin_mask_small])) if skin_ev is not None else None
    if not has_neutral and skin_b is not None:
        neutral_b = _temperature_bound(small, lab, ~skin_exclusion)

    return FrameBalanceStats(
        photo_id=photo_id,
        effective_ev=round(effective_ev, 4),
        neutral_a=round(neutral_a, 3),
        neutral_b=round(neutral_b, 3),
        has_face=skin_luma is not None,
        has_neutral=has_neutral,
        skin_ev=skin_ev,
        skin_b=skin_b,
        # Keep the same cutoffs across the burst. The stricter threshold
        # for one frame depends on the amount of neutral background.
        ambient=(
            _ambient_samples(
                lab,
                (l_ch > 15.0) & (l_ch < 96.0) & (chroma < 30.0) & (~skin_exclusion) & not_clipped,
                ~skin_exclusion,
                skin_mask_small if skin_ev is not None else None,
                not_clipped,
            )
            if has_neutral
            else b""
        ),
    )


# Compact per-shot measurements only. The source buffers can be freed
# immediately, including in a session with thousands of images.
_SCENE = np.dtype([
    ("points", np.int8, (16, 16, 3)),
    ("layout", np.uint8, (10, 10)),
    ("quantiles", np.int16, (2, 19)),
])
_AMBIENT = np.dtype(_SCENE.descr + [
    ("coverage", np.uint8, (7, 7)),
    ("skin", np.int16, (3, 3)),
    ("clipped", np.bool_),
])


def _ambient_samples(
    lab: NDArray[np.float32],
    neutral: NDArray[np.bool_],
    non_skin: NDArray[np.bool_],
    skin: NDArray[np.bool_] | None = None,
    not_clipped: NDArray[np.bool_] | None = None,
) -> bytes:
    """Record sparse Lab and a coarse layout for comparing similar compositions."""
    h, w = neutral.shape
    if min(h, w) < 48 or np.count_nonzero(neutral) < h * w * 0.01:
        return b""
    # Frames without a reliable complexion need no skin measurements.
    if skin is not None and not skin.any():
        skin = None
    meter = np.zeros((), dtype=_SCENE if skin is None else _AMBIENT)
    # Zero L* marks an unusable point. Chroma is bounded to +/-30 and
    # stored in quarter Lab units to resolve small changes of colour.
    side = meter["points"].shape[0]
    centres = (np.arange(side) + 0.5) / side
    grid = np.ix_((centres * h).astype(np.intp), (centres * w).astype(np.intp))
    sample = lab[grid]
    sample[~neutral[grid]] = 0
    sample[..., 1:] *= 4.0
    meter["points"] = np.rint(sample)

    # For small camera movements compare the *distribution* of colour
    # outside skin. Its quantiles must agree on a shift across both frames.
    mask = non_skin.astype(np.uint8)
    size = meter["layout"].shape
    coverage = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    light = cv2.resize(lab[..., 0] * mask, size, interpolation=cv2.INTER_AREA)
    light /= np.maximum(coverage, 0.01)
    light[coverage < 0.22] = 0.0
    meter["layout"] = np.rint(light)
    for channel in (1, 2):
        hist = cv2.calcHist([lab], [channel], mask, [1024], [-128.0, 128.0]).ravel()
        ranks = np.arange(1, 20) * (hist.sum() / 20.0)
        meter["quantiles"][channel - 1] = np.searchsorted(hist.cumsum(), ranks)
    if skin is not None:
        # Use location and colour ranges only to verify a common change
        # of light. No skin pixel enters the neutral readings above.
        meter["coverage"] = np.rint(255 * cv2.resize(
            skin.astype(np.float32), meter["coverage"].shape, interpolation=cv2.INTER_AREA,
        ))
        meter["skin"] = np.rint(8 * np.percentile(lab[skin], [20, 50, 80], axis=0))
        if not_clipped is not None:
            meter["clipped"] = np.count_nonzero(skin & ~not_clipped) * 5 >= np.count_nonzero(skin)
    return meter.tobytes()


def _same_scene(x: NDArray, y: NDArray, threshold: float) -> bool:
    if len(x) < 24 or min(x.std(), y.std()) < 4.0:
        return False
    return bool(np.corrcoef(x, y)[0, 1] >= threshold)


def _background_shift(a: np.void, b: np.void) -> tuple[float, float] | None:
    x, y = a["points"], b["points"]
    valid = (x[..., 0] > 0) & (y[..., 0] > 0)
    if _same_scene(x[..., 0][valid], y[..., 0][valid], 0.88):
        shift = (y[valid, 1:].astype(np.float32) - x[valid, 1:]) * 0.25
        correction = np.median(shift, axis=0)
        if np.percentile(np.linalg.norm(shift - correction, axis=1), 75) <= 2.5:
            return float(correction[0]), float(correction[1])

    # Coarser positions are less selective. Require a closer match and
    # reject changes confined to only part of the colour distribution.
    x, y = a["layout"], b["layout"]
    valid = (x > 0) & (y > 0)
    if not _same_scene(x[valid], y[valid], 0.92):
        return None
    difference = (b["quantiles"] - a["quantiles"]) * 0.25
    center = np.median(difference, axis=1)
    # A change confined to one chroma axis must not be hidden by
    # pooling it with the other, stable channel.
    if np.any(np.percentile(np.abs(difference - center[:, None]), 75, axis=1) > 1.25):
        return None
    return float(center[0]), float(center[1])


def _ambient_shift(source: bytes, reference: bytes) -> tuple[float, float] | None:
    """Check the same light change against the subject in near-duplicate frames."""
    shapes = (_SCENE.itemsize, _AMBIENT.itemsize)
    if len(source) not in shapes or len(reference) not in shapes:
        return None
    # If either shot lacks skin evidence, compare only their shared scene data.
    if len(source) == _SCENE.itemsize or len(reference) == _SCENE.itemsize:
        a, b = (np.frombuffer(data, dtype=_SCENE, count=1)[0] for data in (source, reference))
        return _background_shift(a, b)
    a, b = (np.frombuffer(data, dtype=_AMBIENT)[0] for data in (source, reference))
    shift = _background_shift(a, b)
    x, y = a["coverage"], b["coverage"]
    area = x.sum() + y.sum()
    if not area or 2.0 * np.minimum(x, y).sum() < 0.75 * area:
        return shift
    changes = (b["skin"] - a["skin"]) / 8.0
    observed = np.median(changes, axis=0)
    if np.median(np.linalg.norm(changes - observed, axis=1)) > 2.0:
        return shift

    # A coloured wall or wardrobe change must not tint an unchanged face.
    cast = observed[1:]
    magnitude = np.linalg.norm(cast)
    if magnitude < 0.65:
        # Seamless paper has no spatial contrast to match. A coincident,
        # unchanged complexion still rules out an ambient cast on the face.
        return 0.0, 0.0
    x, y = a["layout"], b["layout"]
    valid = (x > 0) & (y > 0)
    x, y = x[valid], y[valid]
    if len(x) < 24:
        return shift
    # A handheld frame can move a high-contrast edge by part of a cell.
    # Only discount those cells when the rest of the scene still agrees.
    light = y.astype(np.float32) - x
    if not _same_scene(x, y, 0.90):
        stable = np.abs(light - np.median(light)) < 8.0
        if np.mean(stable) < 0.8 or not _same_scene(x[stable], y[stable], 0.94):
            return shift
        x, y, light = x[stable], y[stable], light[stable]
    # Never infer WB from one complexion. Require an independent change
    # outside skin, either a common exposure shift (which scales Lab
    # chroma in a camera file) or a matching direction of ambient colour.
    # A large region of clipped sky or black fabric does not vote for
    # or against the exposure change measured in the midtones.
    midtones = (x >= 12) & (x <= 90) & (y >= 12) & (y <= 90)
    if np.count_nonzero(midtones) >= max(24, 0.35 * len(light)):
        light = light[midtones]
    same_light = abs(observed[0]) >= 2 and np.mean(light * np.sign(observed[0]) >= 1.0) >= 0.65
    # A clipped face loses chroma as exposure rises. Once clipping can
    # reach the upper quintile, a lightness change alone cannot justify
    # adding magenta or warmth. Use the independent neutral measurement.
    if (a["clipped"] or b["clipped"]) and same_light and shift is not None:
        return shift if math.hypot(*shift) >= 0.7 else (0.0, 0.0)
    same_cast = (
        shift is not None and math.hypot(*shift) >= 0.7
        and np.dot(shift, cast) > 0.25 * math.hypot(*shift) * magnitude
        and np.linalg.norm(cast - shift) <= 4.5
    )
    if (same_light or same_cast) and magnitude <= 6.0:
        return float(cast[0]), float(cast[1])
    return shift


def _session_casts(
    frames: Sequence[FrameBalanceStats], anchor: FrameBalanceStats | None, target_ev: float,
) -> dict[str, tuple[float, float]]:
    """A flash can change which pixels pass neutral selection without changing their colour."""
    measured = [f for f in frames if f.has_neutral]
    if not measured or (anchor is not None and not anchor.has_neutral):
        return {}
    a = anchor.neutral_a if anchor else float(np.median([f.neutral_a for f in measured]))
    b = anchor.neutral_b if anchor else float(np.median([f.neutral_b for f in measured]))
    casts = {f.photo_id: (a - f.neutral_a, b - f.neutral_b) for f in measured}
    # A clipped blue or red channel only gives the direction and a
    # minimum cast. It cannot set the session white point or tint. Require
    # corroboration on the subject and limit any correction to the smaller
    # change. An unchanged face therefore stays unchanged against a new wall.
    references = [anchor] if anchor is not None else measured
    skin = [f.skin_b for f in references if f.skin_b is not None]
    if skin and len(skin) * 2 >= len(references):
        target = float(np.median(skin))
        for f in frames:
            if f.has_neutral or f.skin_b is None or not f.neutral_b:
                continue
            delta = b - f.neutral_b
            subject = target - f.skin_b
            if f.neutral_b * delta < 0 and subject * delta > 0:
                casts[f.photo_id] = (0.0, math.copysign(min(abs(delta), abs(subject), 4.5), delta))
    comparable = [f for f in measured if f.ambient]
    if len(comparable) < 2 or (anchor is not None and not anchor.ambient):
        return casts
    reference = anchor or min(comparable, key=lambda f: (abs(f.effective_ev - target_ev), f.photo_id))
    paired = {}
    for frame in comparable:
        shift = _ambient_shift(frame.ambient, reference.ambient)
        if shift is not None:
            paired[frame.photo_id] = shift
    if len(paired) >= 2 and (anchor is not None or len(paired) * 2 > len(measured)):
        # Without an explicit anchor centre the measured differences on
        # the session median so the reference doesn't dictate the grade.
        da, db = 0.0, 0.0
        if anchor is None:
            # Include the readings from reframed photos when locating the
            # centre. Dropping one can shift an otherwise neutral majority.
            votes = [
                paired.get(f.photo_id, (reference.neutral_a - f.neutral_a, reference.neutral_b - f.neutral_b))
                for f in measured
            ]
            da, db = np.median(votes, axis=0)
        casts.update((key, (x - da, y - db)) for key, (x, y) in paired.items())
    return casts


def session_lighting_groups(stats: Sequence[FrameBalanceStats]) -> dict[str, int]:
    """Separate repeated lighting conditions, independent of selection or file order.

    A gap in exposure alone can be flash jitter. Require a gap on a neutral Lab
    axis with nearby supporting frames on both sides, plus an exposure change
    unless the color gap itself is large. A lone outlier stays in the session.
    """
    measured = [frame for frame in stats if frame.has_neutral]
    if len(measured) < 4:
        return {}
    pending = [measured]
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
    # In a single setup, exposure and face tone can still be aligned. In
    # mixed lighting, don't pin an unmetered face to an arbitrary colour.
    for photo_id in sorted(frame.photo_id for frame in stats if not frame.has_neutral):
        if group_id == 1:
            groups[photo_id] = 0
        else:
            groups[photo_id] = group_id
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
    target_ev = anchor.effective_ev if anchor is not None else float(np.median([item.effective_ev for item in stats]))
    reference_frames = [anchor] if anchor is not None else stats
    skin = [item.skin_ev for item in reference_frames if item.skin_ev is not None]
    target_skin = float(np.median(skin)) if len(skin) >= (1 if anchor is not None else 2) else None
    casts = _session_casts(stats, anchor, target_ev)

    deltas: dict[str, FrameBalanceDelta] = {}
    for item in stats:
        raw_ev = (target_ev - item.effective_ev) * s
        if item.skin_ev is not None and target_skin is not None:
            # A bright window or a change in framing can move the scene
            # meter even if the face is already lit correctly. The skin
            # reading can reduce the adjustment, never add or reverse it.
            allowance = (target_skin - item.skin_ev) * s
            if raw_ev * allowance <= 0.0:
                raw_ev = 0.0
            elif abs(allowance) < abs(raw_ev):
                raw_ev = allowance
        # Ignore sub-noticeable micro-jitter (< 0.03 EV) so already consistent frames stay untouched.
        d_ev = 0.0 if abs(raw_ev) < 0.03 else float(np.clip(raw_ev, -0.85, 0.85))

        # Match adjustments.py Lab color mapping: yellow += 20 * temperature, red += 10 * tint + 2.5 * temperature.
        a, b = casts.get(item.photo_id, (0.0, 0.0))
        raw_db = b * s
        raw_da = a * s
        d_temp = 0.0 if abs(raw_db) < 0.45 else float(np.clip(raw_db / 20.0, -0.28, 0.28))
        # Temperature also changes a*. Cancel that component even when
        # there was no measurable green/magenta drift in the first place.
        desired_a = raw_da if abs(raw_da) >= 0.45 else 0.0
        d_tint = float(np.clip((desired_a - 2.5 * d_temp) / 10.0, -0.18, 0.18))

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
