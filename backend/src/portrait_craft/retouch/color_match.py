"""Replaceable reference-image color matching with an engineered LAB baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.luts import CubeLUT, apply_lut_float, lut_strip_rows, serialize_cube
from portrait_craft.core.models import ColorMatchArea, ColorMatchSettings
from portrait_craft.core.precision import DecodedRGB
from portrait_craft.retouch.tonal_math import (
    lab_to_rgb_float,
    rgb_to_lab_float,
    smoothstep,
)

_SampleSource = Image.Image | DecodedRGB | NDArray[np.float32]
_MAX_STATISTICS_EDGE = 1024
_QUANTILES = np.linspace(0.0, 1.0, 257, dtype=np.float32)
_LUT_3D_DEFAULT_SIZE = 17
_HUE_SECTOR_COUNT = 8
_HUE_SECTOR_CENTERS = np.linspace(0.0, 2.0 * np.pi, _HUE_SECTOR_COUNT, endpoint=False, dtype=np.float32)


def _unit_rgb(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    """Borrow an in-range source. Matching operations treat it as read-only."""
    src = np.asarray(rgb, dtype=np.float32)
    if src.size and (src.min() < 0.0 or src.max() > 1.0):
        return np.clip(src, 0.0, 1.0)
    return src


def _sample_strip(
    rgb: _SampleSource, top: int, bottom: int,
) -> NDArray[np.float32]:
    if isinstance(rgb, DecodedRGB):
        return rgb.rows(top, bottom)
    if not isinstance(rgb, Image.Image):
        return _unit_rgb(rgb[top:bottom])
    image = rgb if top == 0 and bottom == rgb.height else rgb.crop((0, top, rgb.width, bottom))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.divide(np.asarray(image), np.float32(255), dtype=np.float32)


def _fit_sample(
    rgb: _SampleSource, width: int, height: int, edge: int,
) -> NDArray[np.float32]:
    """Area downsample using global pixel boundaries and a bounded strip of source RGB."""
    scale = edge / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    dest = np.empty((h, w, 3), dtype=np.float32)
    # Interpolating each strip independently changes the sampling phase. Keep
    # fractional coverage of the first and last source row of each output row.
    boundaries = np.linspace(0.0, height, h + 1)
    low = np.floor(boundaries[:-1]).astype(int)
    high = np.ceil(boundaries[1:]).astype(int)
    # Match INTER_AREA in WorkingImage.resized. Its resampler discards
    # partial pixel overlaps <= 1e-3. Including them here puts a thin line
    # into the native meter that is absent at fit zoom on odd-size images.
    trim_top = boundaries[:-1] - low
    trim_bottom = high - boundaries[1:]
    trim_top[trim_top >= 0.999] = 1.0
    trim_bottom[trim_bottom >= 0.999] = 1.0
    # Converting a wide-gamut raster creates extra temporary RGB planes.
    budget = 256 * 1024 if isinstance(rgb, DecodedRGB) and rgb.convert is not None else 1024 * 1024
    rows = max(1, (budget * h) // (width * height))
    for top in range(0, h, rows):
        bottom = min(h, top + rows)
        y0, y1 = int(low[top]), int(high[bottom - 1])
        source = _sample_strip(rgb, y0, y1)
        horizontal = cv2.resize(source, (w, y1 - y0), interpolation=cv2.INTER_AREA)
        for row in range(top, bottom):
            start, end = low[row], high[row]
            group = horizontal[start - y0:end - y0]
            value = dest[row]
            np.sum(group, axis=0, out=value)
            value -= group[0] * np.float32(trim_top[row])
            value -= group[-1] * np.float32(trim_bottom[row])
    dest *= np.float32(h / height)
    return np.clip(dest, 0.0, 1.0, out=dest)


def color_match_sample(rgb: _SampleSource) -> NDArray[np.float32]:
    """Meter native images, fit previews and references on the same sampling grid."""
    from portrait_craft.core.preview_cache import _PREVIEW_MAX_EDGE

    w, h = (rgb.shape[1], rgb.shape[0]) if isinstance(rgb, np.ndarray) else rgb.size
    if max(w, h) > _PREVIEW_MAX_EDGE:
        fitted = _fit_sample(rgb, w, h, _PREVIEW_MAX_EDGE)
        h, w = fitted.shape[:2]
    else:
        fitted = _sample_strip(rgb, 0, h)
    if max(w, h) <= _MAX_STATISTICS_EDGE:
        return fitted.copy()
    scale = _MAX_STATISTICS_EDGE / float(max(w, h))
    dims = max(1, round(w * scale)), max(1, round(h * scale))
    sample = cv2.resize(fitted, dims, interpolation=cv2.INTER_AREA)
    return np.clip(sample, 0.0, 1.0, out=sample)


def _lab_moments(lab: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Measure flat fields in double precision without promoting the whole frame."""
    mean, std = cv2.meanStdDev(lab.reshape(-1, 1, 3))
    return mean.ravel().astype(np.float32), std.ravel().astype(np.float32)


def _color_evidence(
    lab: NDArray[np.float32], subject: NDArray[np.float32],
) -> NDArray[np.float32] | None:
    """Use the full frame to distinguish soft edges from foreground and background colours."""
    fg = (subject > 0.91).astype(np.uint8)
    bg = (subject < 0.09).astype(np.uint8)
    n_fg, n_bg = cv2.countNonZero(fg), cv2.countNonZero(bg)
    if min(n_fg, n_bg) < 64:
        return None

    def histogram(mask: NDArray[np.uint8]) -> NDArray[np.float32]:
        # Four Lab units per bin. L* separates e.g. white fabric from a grey wall.
        return cv2.calcHist([lab], [2, 1, 0], mask, [64, 64, 26], [-128, 128, -128, 128, 0, 104])

    def smooth(hist: NDArray[np.float32], chroma: float, light: float) -> NDArray[np.float32]:
        # Blur the two chroma axes, then the contiguous L* axis in each cell.
        ab = cv2.GaussianBlur(hist, (0, 0), chroma)
        return cv2.GaussianBlur(ab.reshape(-1, 26), (0, 1), light).reshape(hist.shape)

    person, backdrop = histogram(fg), histogram(bg)
    # Normalise separately so a large backdrop cannot overwhelm a small face.
    positive = smooth(person / np.float32(n_fg), 0.65, 0.85)
    negative = smooth(backdrop / np.float32(n_bg), 0.65, 0.85)
    evidence = (positive - negative) / (positive + negative + 4e-6)

    # Transitional shades often belong to semitransparent hair, a veil or
    # a defocused edge. Trust the original matte if those shades rarely
    # appear in the unambiguous foreground or background.
    known = smooth(person + backdrop, 0.55, 0.55)
    mixed = smooth(histogram(1 - fg - bg), 0.55, 0.55)
    support = known / np.maximum(known + mixed, 0.75)
    return evidence * smoothstep(support, 0.0, 0.4)


def _has_subject(mask: NDArray[np.float32] | None) -> bool:
    """Check the entire frame once. Even an all-background tile can belong to a portrait."""
    if mask is None or not mask.size:
        return False
    h, w = mask.shape
    # Ignore isolated outliers. The full float matte is already available,
    # so never allocate another native-sized plane just to test coverage.
    if not np.isfinite(mask.min()) or not np.isfinite(mask.max()):
        return False
    edge = max(h, w)
    if edge > 256:
        dims = (max(1, round(w * 256 / edge)), max(1, round(h * 256 / edge)))
        mask = cv2.resize(mask, dims, interpolation=cv2.INTER_AREA)
    return bool(np.count_nonzero(mask >= 0.55) >= min(16, max(1, mask.size // 256)))


def _restrict_match(
    alpha: NDArray[np.float32], area: ColorMatchArea, has_subject: bool,
    person: NDArray[np.float32] | None, subject: NDArray[np.float32] | None,
) -> None:
    """Limit the grade, even if only global source or reference statistics are usable."""
    if area == "all":
        return
    if not has_subject or subject is None:
        # Inverting a missing or empty subject would repaint the entire photo.
        alpha.fill(0)
        return
    weight = person if person is not None else np.clip(subject, 0.0, 1.0)
    alpha *= weight if area == "subject" else 1.0 - weight


def _subject_weight(
    pixels: NDArray[np.float32], subject: NDArray[np.float32], evidence: NDArray[np.float32] | None,
    *, rgb: bool = False,
) -> NDArray[np.float32]:
    """Steer soft weights toward the side supported by the source colour."""
    alpha = np.clip(subject, 0.0, 1.0)
    if evidence is None:
        return alpha
    active = (alpha > 0.0) & (alpha < 1.0)
    if not np.any(active):
        return alpha
    # Trilinear interpolation at bin centres. Independent of tile size, even
    # when the preview contains a single pixel of the transition.
    coords = pixels[active]
    if rgb:
        coords = rgb_to_lab_float(coords.reshape(1, -1, 3))[0]
    coords *= 0.25
    coords += np.float32([-0.5, 31.5, 31.5])
    np.clip(coords, 0.0, np.float32([25, 63, 63]), out=coords)
    indices = coords.astype(np.int32)
    np.minimum(indices, np.int32([24, 62, 62]), out=indices)
    coords -= indices
    z, x, y = indices.T
    dz, dx, dy = coords.T

    def at_lightness(row: NDArray[np.int32], col: NDArray[np.int32]) -> NDArray[np.float32]:
        start = evidence[row, col, z]
        return start + (evidence[row, col, z + 1] - start) * dz

    lower = at_lightness(y, x) * (1.0 - dx) + at_lightness(y, x + 1) * dx
    upper = at_lightness(y + 1, x) * (1.0 - dx) + at_lightness(y + 1, x + 1) * dx
    confidence = lower + (upper - lower) * dy
    # Blend toward t^4 or 1-(1-t)^4. Both preserve the endpoints and are
    # monotone at a fixed colour. Shared colours keep the original feather.
    t = alpha[active]
    edge = np.where(confidence > 0.0, 1.0 - t, t)
    alpha[active] = t + confidence * t * (1.0 - t) * (1.0 + edge + edge * edge)
    return alpha


def _channel_quantiles(lab: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.quantile(lab.reshape(-1, 3), _QUANTILES, axis=0).astype(np.float32)


@dataclass(frozen=True, slots=True)
class _HistogramCurve:
    """A single-valued, monotone mapping for each Lab channel."""

    channels: tuple[tuple[NDArray[np.float32], NDArray[np.float32]], ...]

    @classmethod
    def fit(
        cls, source: NDArray[np.float32], target: NDArray[np.float32], *, regional: bool = False,
    ) -> _HistogramCurve:
        x = source.astype(np.float64)
        if regional:
            # A small matte difference can place a face highlight at the
            # same percentile as a lamp. Limit outlying shifts relative to
            # the median colour change of the region, preserving monotonicity.
            shift = target - x
            median = np.median(shift, axis=0)
            residual = shift - median
            spread = np.maximum(3.0 * np.median(np.abs(residual), axis=0), (2.0, 1.5, 1.5))
            target = x + median + residual / (1.0 + np.abs(residual) / spread)
            np.clip(target[:, 0], 0.0, 100.0, out=target[:, 0])

        # Work outwards from the median. Repeated source values must map to
        # one colour, even on a flat background. Bound the local slope so
        # tiny differences from sensor noise or rounding cannot become steps.
        mid = len(source) // 2
        limit = 3.0 * (x - x[mid])
        offset = target - limit
        offset[mid:] = np.minimum.accumulate(offset[mid:], axis=0)
        offset[mid::-1] = np.maximum.accumulate(offset[mid::-1], axis=0)
        values = (limit + offset).astype(np.float32)
        channels = []
        for axis, y in zip(source.T, values.T, strict=True):
            keep = np.r_[True, axis[1:] > axis[:-1]]
            channels.append((axis[keep], y[keep]))
        return cls(tuple(channels))

    def apply(self, lab: NDArray[np.float32]) -> NDArray[np.float32]:
        matched = np.empty_like(lab)
        for i, (x, y) in enumerate(self.channels):
            # A small sample misses specular highlights and the darkest fine
            # details. Continue the end correction, not a constant end colour.
            channel = lab[..., i]
            matched[..., i] = channel + np.interp(channel, x, y - x)
        return matched


class ColorMatchTransform(ABC):
    """Prepared reference transform; a learned AdaInt LUT can implement this boundary."""

    @abstractmethod
    def apply(
        self,
        target: Image.Image,
        *,
        strength: float,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
    ) -> Image.Image:
        """Apply the prepared reference look without changing the target dimensions."""


class ColorMatcher(ABC):
    """Reference preparation boundary shared by engineered and future learned matchers."""

    @abstractmethod
    def prepare(self, reference: Image.Image | NDArray[np.float32]) -> ColorMatchTransform:
        """Analyze or fit one reference image for reuse across a batch."""


@dataclass(slots=True)
class ReinhardSourceStats:
    """Whole-frame LAB statistics so ROI color matching matches full-image exports."""

    source_mean: NDArray[np.float32]
    source_std: NDArray[np.float32]
    source_quantiles: NDArray[np.float32] | None
    scale: NDArray[np.float32]
    use_regions: bool
    fg_src_mean: NDArray[np.float32] | None = None
    bg_src_mean: NDArray[np.float32] | None = None
    fg_scale: NDArray[np.float32] | None = None
    bg_scale: NDArray[np.float32] | None = None
    fg_curve: _HistogramCurve | None = None
    bg_curve: _HistogramCurve | None = None
    color_evidence: NDArray[np.float32] | None = None
    has_subject: bool = False


def _limit_portrait_shift(
    lab: NDArray[np.float32], shift: NDArray[np.float32],
    person: NDArray[np.float32] | None, amount: float,
) -> None:
    """Keep dissimilar clothes or backdrops from becoming the subject's illuminant."""
    light, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    # A face matte deliberately excludes eyes, lips, ears, neck and hands.
    # A soft prior on ungraded skin colours covers those with no local metering.
    warm = smoothstep(a, -8.0, 5.0) * (1.0 - smoothstep(a, 30.0, 51.0))
    warm *= smoothstep(b, -6.0, 5.0) * (1.0 - smoothstep(b, 34.0, 55.0))
    warm *= smoothstep(a + b, 2.5, 14.0)
    if person is not None:
        warm *= smoothstep(person, 0.05, 0.76)
    for i in range(3):
        delta = shift[..., i]
        if i == 0:
            # A boost near white and a reduction near black have less room.
            space = np.where(delta > 0.0, 100.0 - light, light)
            radius = np.minimum(27.0 - 21.5 * warm, np.maximum(0.8 * space, 1e-3))
        else:
            radius = 23.0 - 19.0 * warm
        ratio = delta / radius
        ratio *= ratio
        scale = np.sqrt(np.sqrt(1.0 + ratio * ratio))
        delta *= 1.0 - amount + amount / scale


def _classic_rgb(
    lab: NDArray[np.float32], shift: NDArray[np.float32], scene: float,
) -> NDArray[np.float32]:
    # A vanishing edit must not compress colours already in the image.
    distance2 = np.einsum("ijk,ijk->ij", shift, shift)
    knee = smoothstep(distance2, 0.0, 64.0) * (0.14 * scene)
    shift += lab
    return lab_to_rgb_float(shift, chroma_knee=knee)


class ReinhardColorMatchTransform(ColorMatchTransform):
    """Per-channel LAB Reinhard transfer with optional quantile histogram matching."""

    def __init__(
        self,
        reference: Image.Image | NDArray[np.float32],
        *,
        histogram_match: bool,
        reference_subject: NDArray[np.float32] | None = None,
    ) -> None:
        ref_sample = color_match_sample(reference)
        reference_lab = rgb_to_lab_float(ref_sample)
        self._reference_mean, self._reference_std = _lab_moments(reference_lab)
        self._reference_quantiles = _channel_quantiles(reference_lab) if histogram_match else None
        self._histogram_match = histogram_match
        self._ref_fg_stats: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
        self._ref_bg_stats: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
        self._ref_fg_quantiles: NDArray[np.float32] | None = None
        self._ref_bg_quantiles: NDArray[np.float32] | None = None
        if reference_subject is not None:
            resized = cv2.resize(
                reference_subject, (ref_sample.shape[1], ref_sample.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            fg = resized >= 0.55
            bg = resized <= 0.35
            if int(np.count_nonzero(fg)) >= 64 and int(np.count_nonzero(bg)) >= 64:
                fg_lab, bg_lab = reference_lab[fg], reference_lab[bg]
                self._ref_fg_stats = _lab_moments(fg_lab)
                self._ref_bg_stats = _lab_moments(bg_lab)
                if histogram_match:
                    self._ref_fg_quantiles = _channel_quantiles(fg_lab)
                    self._ref_bg_quantiles = _channel_quantiles(bg_lab)

    def estimate_source_stats(
        self,
        target: Image.Image | NDArray[np.float32],
        *,
        subject_mask: NDArray[np.float32] | None = None,
    ) -> ReinhardSourceStats:
        sample_lab = rgb_to_lab_float(color_match_sample(target))
        sample_h, sample_w = sample_lab.shape[:2]
        source_mean, source_std = _lab_moments(sample_lab)
        source_quantiles = _channel_quantiles(sample_lab) if self._histogram_match else None
        scale = np.clip(
            self._reference_std / np.maximum(source_std, 1e-3),
            0.5,
            2.0,
        )
        use_regions = (
            subject_mask is not None
            and self._ref_fg_stats is not None
            and self._ref_bg_stats is not None
        )
        fg_src_mean = bg_src_mean = fg_scale = bg_scale = None
        fg_curve = bg_curve = None
        evidence = None
        if use_regions and subject_mask is not None and self._ref_fg_stats and self._ref_bg_stats:
            small_subj = cv2.resize(
                subject_mask, (sample_w, sample_h),
                interpolation=cv2.INTER_AREA,
            )
            fg = small_subj >= 0.55
            bg = small_subj <= 0.35
            if int(np.count_nonzero(fg)) >= 64 and int(np.count_nonzero(bg)) >= 64:
                fg_lab, bg_lab = sample_lab[fg], sample_lab[bg]
                evidence = _color_evidence(sample_lab, small_subj)
                if self._ref_fg_quantiles is not None and self._ref_bg_quantiles is not None:
                    fg_curve = _HistogramCurve.fit(
                        _channel_quantiles(fg_lab), self._ref_fg_quantiles, regional=True,
                    )
                    bg_curve = _HistogramCurve.fit(
                        _channel_quantiles(bg_lab), self._ref_bg_quantiles, regional=True,
                    )
                else:
                    fg_src_mean, fg_std = _lab_moments(fg_lab)
                    bg_src_mean, bg_std = _lab_moments(bg_lab)
                    fg_scale = np.clip(self._ref_fg_stats[1] / np.maximum(fg_std, 1e-3), 0.55, 1.85)
                    bg_scale = np.clip(self._ref_bg_stats[1] / np.maximum(bg_std, 1e-3), 0.5, 2.0)
            else:
                use_regions = False
        return ReinhardSourceStats(
            source_mean=source_mean,
            source_std=source_std,
            source_quantiles=source_quantiles,
            scale=scale,
            use_regions=use_regions,
            fg_src_mean=fg_src_mean,
            bg_src_mean=bg_src_mean,
            fg_scale=fg_scale,
            bg_scale=bg_scale,
            fg_curve=fg_curve,
            bg_curve=bg_curve,
            color_evidence=evidence,
            has_subject=_has_subject(subject_mask),
        )

    def apply_float(
        self,
        rgb: NDArray[np.float32],
        *,
        strength: float,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: ReinhardSourceStats | None = None,
        tone_strength: float | None = None,
        match_area: ColorMatchArea = "all",
    ) -> NDArray[np.float32]:
        tone = strength if tone_strength is None else tone_strength
        if not (0.0 <= strength <= 1.0 and 0.0 <= tone <= 1.0):
            raise ValueError("Color match strength must be between 0 and 1.")
        source = _unit_rgb(rgb)
        if tone == strength == 0.0:
            return source.copy()
        if skin_mask is not None and skin_mask.shape != source.shape[:2]:
            raise ValueError("Skin mask dimensions must match the target image.")
        if subject_mask is not None and subject_mask.shape != source.shape[:2]:
            raise ValueError("Subject mask dimensions must match the target image.")

        stats = source_stats or self.estimate_source_stats(source, subject_mask=subject_mask)
        if match_area != "all" and (not stats.has_subject or subject_mask is None):
            return source.copy()
        source_mean = stats.source_mean
        source_quantiles = stats.source_quantiles
        scale = stats.scale
        use_regions = stats.use_regions and subject_mask is not None
        if not use_regions:
            # An identity transfer must preserve native RGB, including detail
            # absent from the metering grid. A Lab round trip alone can move
            # saturated pixels by several 16-bit levels on different CPUs.
            if source_quantiles is not None and self._reference_quantiles is not None:
                identity = np.array_equal(source_quantiles, self._reference_quantiles)
            else:
                identity = np.array_equal(source_mean, self._reference_mean) and np.array_equal(
                    stats.source_std, self._reference_std,
                )
            if identity:
                return source.copy()
        fg_src_mean = stats.fg_src_mean
        bg_src_mean = stats.bg_src_mean
        fg_scale = stats.fg_scale
        bg_scale = stats.bg_scale
        global_curve = (
            _HistogramCurve.fit(source_quantiles, self._reference_quantiles)
            if source_quantiles is not None and self._reference_quantiles is not None and not use_regions else None
        )
        # Use the full frame for this decision, including on a crop with no
        # detected face pixels. Flat colour swatches have no portrait contrast.
        scene = float(smoothstep(stats.source_std[:1], 2.0, 9.0)[0])

        output = np.empty_like(source, dtype=np.float32)
        rows = max(1, min(256, 524288 // max(1, source.shape[1])))
        for top in range(0, source.shape[0], rows):
            bottom = min(top + rows, source.shape[0])
            tile = source[top:bottom]
            lab = rgb_to_lab_float(tile)
            person = None
            if use_regions and subject_mask is not None:
                person = _subject_weight(lab, subject_mask[top:bottom], stats.color_evidence)
            if global_curve is not None:
                matched = global_curve.apply(lab)
            elif person is not None and stats.fg_curve and stats.bg_curve:
                # In a local edit, the matte already feathers the selected
                # transfer below. Mixing in the other curve here would tint
                # the edge with a reference region the user did not select.
                if match_area == "subject":
                    matched = stats.fg_curve.apply(lab)
                elif match_area == "background":
                    matched = stats.bg_curve.apply(lab)
                else:
                    subj_w = person[..., None]
                    matched = stats.fg_curve.apply(lab) * subj_w + stats.bg_curve.apply(lab) * (1.0 - subj_w)
            elif (
                person is not None
                and self._ref_fg_stats is not None
                and self._ref_bg_stats is not None
                and fg_src_mean is not None
                and bg_src_mean is not None
                and fg_scale is not None
                and bg_scale is not None
            ):
                if match_area == "subject":
                    matched = (lab - fg_src_mean) * fg_scale + self._ref_fg_stats[0]
                elif match_area == "background":
                    matched = (lab - bg_src_mean) * bg_scale + self._ref_bg_stats[0]
                else:
                    fg_matched = (lab - fg_src_mean) * fg_scale + self._ref_fg_stats[0]
                    bg_matched = (lab - bg_src_mean) * bg_scale + self._ref_bg_stats[0]
                    subj_w = person[..., None]
                    matched = fg_matched * subj_w + bg_matched * (1.0 - subj_w)
            else:
                matched = (lab - source_mean) * scale + self._reference_mean

            alpha = np.full(lab.shape[:2], strength if tone == strength else 1.0, dtype=np.float32)
            if skin_mask is not None:
                protection = np.clip(skin_mask[top:bottom], 0.0, 1.0)
                alpha *= 1.0 - protection
            _restrict_match(
                alpha, match_area, stats.has_subject, person,
                subject_mask[top:bottom] if subject_mask is not None else None,
            )
            matched -= lab
            if skin_mask is not None and scene > 0.0:
                _limit_portrait_shift(lab, matched, person, scene)
            matched *= alpha[..., None]
            if tone > strength:
                # The colour-only baseline can itself leave sRGB. Use the
                # displayable linked result as the start of the tone change
                # to avoid a discontinuity at the boundary of the gamut.
                light = lab[..., 0] + matched[..., 0] * tone
                if strength > 0.0:
                    matched *= strength
                    lab = rgb_to_lab_float(_classic_rgb(lab, matched, scene))
                origin = lab[..., 0].copy()
                np.clip(light, 0, 100, out=lab[..., 0])
                transformed = lab_to_rgb_float(lab, lightness_origin=origin)
            else:
                if tone != strength:
                    matched[..., 0] *= tone
                    matched[..., 1:] *= strength
                transformed = _classic_rgb(lab, matched, scene)
            unchanged = alpha == 0.0
            if np.any(unchanged):
                transformed[unchanged] = tile[unchanged]
            output[top:bottom] = transformed
        return output

    def apply(
        self,
        target: Image.Image,
        *,
        strength: float,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: ReinhardSourceStats | None = None,
    ) -> Image.Image:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Color match strength must be between 0 and 1.")
        source = np.asarray(target.convert("RGB"), dtype=np.uint8)
        if strength == 0.0:
            return Image.fromarray(source.copy())
        stats = source_stats or self.estimate_source_stats(target, subject_mask=subject_mask)
        out_float = self.apply_float(
            source.astype(np.float32) / 255.0,
            strength=strength,
            skin_mask=skin_mask,
            subject_mask=subject_mask,
            source_stats=stats,
        )
        return Image.fromarray(np.rint(np.clip(out_float, 0.0, 1.0) * 255.0).astype(np.uint8))


class ReinhardColorMatcher(ColorMatcher):
    """Engineered matcher; no training weights or network inference are required."""

    def __init__(
        self,
        *,
        histogram_match: bool = False,
        reference_subject: NDArray[np.float32] | None = None,
    ) -> None:
        self.histogram_match = histogram_match
        self.reference_subject = reference_subject

    def prepare(self, reference: Image.Image | NDArray[np.float32]) -> ReinhardColorMatchTransform:
        return ReinhardColorMatchTransform(
            reference,
            histogram_match=self.histogram_match,
            reference_subject=self.reference_subject,
        )


@dataclass(slots=True)
class _ToneColorSignature:
    """Compact semantic tonal, 3-band split-toning, and 8-sector hue/chroma signature."""

    l_quantiles: NDArray[np.float32]
    l_mean: float
    l_std: float
    band_ab: NDArray[np.float32]  # shape (3, 2): shadow, midtone, highlight (a*, b*)
    band_weight: NDArray[np.float32]  # shape (3,)
    sector_hue_offset: NDArray[np.float32]  # shape (8,) radians
    sector_chroma: NDArray[np.float32]  # shape (8,)
    sector_weight: NDArray[np.float32]  # shape (8,)
    global_chroma: float
    ab_quantiles: NDArray[np.float32] | None = None


@dataclass(slots=True)
class Lut3DSourceStats:
    """Whole-frame semantic signature so 1:1 ROI 3D LUT rendering matches full exports."""

    global_sig: _ToneColorSignature
    use_regions: bool = False
    fg_sig: _ToneColorSignature | None = None
    bg_sig: _ToneColorSignature | None = None
    color_evidence: NDArray[np.float32] | None = None
    has_subject: bool = False


def _wrap_pi(angle: NDArray[np.float32]) -> NDArray[np.float32]:
    return ((angle + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32)


def _tone_band_weights(
    l_vals: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    w_sh = (1.0 - smoothstep(l_vals, 20.0, 46.0)).astype(np.float32)
    w_hi = smoothstep(l_vals, 54.0, 82.0).astype(np.float32)
    w_mid = np.clip(1.0 - w_sh - w_hi, 0.0, 1.0).astype(np.float32)
    return w_sh, w_mid, w_hi


def _extract_signature(
    lab: NDArray[np.float32],
    mask: NDArray[np.bool_] | None = None,
) -> _ToneColorSignature:
    pixels = lab[mask] if mask is not None else lab.reshape(-1, 3)
    if pixels.shape[0] < 16:
        pixels = lab.reshape(-1, 3)

    l_vals = pixels[:, 0].astype(np.float32)
    a_vals = pixels[:, 1].astype(np.float32)
    b_vals = pixels[:, 2].astype(np.float32)
    n_pix = float(max(1, pixels.shape[0]))

    l_quantiles = np.quantile(l_vals, _QUANTILES).astype(np.float32)
    l_mean = float(np.mean(l_vals))
    l_std = float(np.std(l_vals))
    global_ab = np.array([float(np.mean(a_vals)), float(np.mean(b_vals))], dtype=np.float32)

    w_sh, w_mid, w_hi = _tone_band_weights(l_vals)
    band_ab = np.zeros((3, 2), dtype=np.float32)
    band_weight = np.zeros(3, dtype=np.float32)
    for idx, w in enumerate((w_sh, w_mid, w_hi)):
        w_sum = float(np.sum(w))
        if w_sum >= 8.0:
            band_ab[idx, 0] = float(np.sum(w * a_vals) / w_sum)
            band_ab[idx, 1] = float(np.sum(w * b_vals) / w_sum)
            band_weight[idx] = float(np.clip(w_sum / (n_pix * 0.08), 0.0, 1.0))
        else:
            band_ab[idx] = global_ab
            band_weight[idx] = 0.0

    chroma = np.hypot(a_vals, b_vals).astype(np.float32)
    hue = np.mod(np.arctan2(b_vals, a_vals), 2.0 * np.pi).astype(np.float32)
    colorful = chroma >= 4.0
    global_chroma = float(np.median(chroma[colorful])) if int(np.count_nonzero(colorful)) >= 16 else float(np.mean(chroma))

    sector_hue_offset = np.zeros(_HUE_SECTOR_COUNT, dtype=np.float32)
    sector_chroma = np.full(_HUE_SECTOR_COUNT, max(10.0, global_chroma), dtype=np.float32)
    sector_weight = np.zeros(_HUE_SECTOR_COUNT, dtype=np.float32)

    if int(np.count_nonzero(colorful)) >= 16:
        c_hue = hue[colorful]
        c_chr = chroma[colorful]
        chr_gate = np.clip((c_chr - 3.0) / 14.0, 0.0, 1.0)
        half_width = np.float32(np.pi / 4.0)
        for idx, center in enumerate(_HUE_SECTOR_CENTERS):
            diff = _wrap_pi(c_hue - center)
            sw = np.clip(1.0 - np.abs(diff) / half_width, 0.0, 1.0) * chr_gate
            sw_sum = float(np.sum(sw))
            if sw_sum >= 4.0:
                mean_sin = float(np.sum(sw * np.sin(diff)) / sw_sum)
                mean_cos = float(np.sum(sw * np.cos(diff)) / sw_sum)
                sector_hue_offset[idx] = float(np.arctan2(mean_sin, mean_cos))
                sector_chroma[idx] = float(np.sum(sw * c_chr) / sw_sum)
                sector_weight[idx] = float(np.clip(sw_sum / (n_pix * 0.015), 0.0, 1.0))

    return _ToneColorSignature(
        l_quantiles=l_quantiles,
        l_mean=l_mean,
        l_std=l_std,
        band_ab=band_ab,
        band_weight=band_weight,
        sector_hue_offset=sector_hue_offset,
        sector_chroma=sector_chroma,
        sector_weight=sector_weight,
        global_chroma=max(8.0, global_chroma),
        ab_quantiles=_channel_quantiles(_lut_histogram_sample(pixels))[:, 1:],
    )


def _shared_cast(
    source: _ToneColorSignature, reference: _ToneColorSignature,
) -> tuple[NDArray[np.float32], float, float]:
    """Detect a common colour cast without treating different clothes as a new illuminant."""
    if source.ab_quantiles is None or reference.ab_quantiles is None:
        return np.zeros(2, dtype=np.float32), 0.0, 0.0
    delta = reference.ab_quantiles[32:225:8] - source.ab_quantiles[32:225:8]
    offset = np.median(delta, axis=0)
    # A coherent cast translates both central distributions. A change of
    # palette, saturation or split toning also changes their shape.
    spread = float(np.mean((delta - offset) ** 2))
    size = float(np.dot(offset, offset))
    # A neutral garment can have a very small median change even when
    # the shadows and highlights move in opposite directions. A translation
    # should account for most of the change before overriding those bands.
    coherence = size / (size + 4.0 * spread + 0.25)
    return offset, coherence / (1.0 + spread / 4.0 + (size / 256.0) ** 2), coherence


def _neutral_reference_signature() -> _ToneColorSignature:
    """Canonical neutral sRGB distribution used when exporting a standalone reference LUT."""
    return _ToneColorSignature(
        l_quantiles=np.linspace(0.0, 100.0, len(_QUANTILES), dtype=np.float32),
        l_mean=50.0,
        l_std=26.0,
        band_ab=np.zeros((3, 2), dtype=np.float32),
        band_weight=np.ones(3, dtype=np.float32),
        sector_hue_offset=np.zeros(_HUE_SECTOR_COUNT, dtype=np.float32),
        sector_chroma=np.full(_HUE_SECTOR_COUNT, 28.0, dtype=np.float32),
        sector_weight=np.ones(_HUE_SECTOR_COUNT, dtype=np.float32),
        global_chroma=28.0,
    )


def _split_lut_channels(lut: CubeLUT, tone: float, color: float) -> CubeLUT:
    """Mix lightness and chroma on a finer grid, shared by rendering and .cube export."""
    # Subdivide the source cells exactly. A dark gradient then has twice as
    # many samples without changing the learned/semantic transfer itself.
    n = min(33, 2 * lut.size - 1)
    axis = np.linspace(0.0, 1.0, n, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    base = np.stack([r, g, b], axis=-1).reshape(n * n, n, 3)
    delta = apply_lut_float(base, lut) - base
    # Take each component from its linked-slider result so that linking
    # two equal settings does not introduce a second change of contrast.
    light = rgb_to_lab_float(base + delta * tone)[..., 0]
    values = rgb_to_lab_float(base + delta * color)
    origin = values[..., 0].copy() if tone > color else None
    knee = None if origin is not None else smoothstep(np.abs(values[..., 0] - light), 0.0, 6.0) * 0.10
    values[..., 0] = light
    table = lab_to_rgb_float(values, chroma_knee=knee, lightness_origin=origin).reshape(n, n, n, 3)
    table.setflags(write=False)
    return CubeLUT(size=n, table=table, title=lut.title)


@dataclass(frozen=True, slots=True)
class ColorMatchLuts:
    """Immutable tables for one graded source. Every tile supplies its own masks."""

    primary: CubeLUT
    background: CubeLUT | None
    strength: float
    color_evidence: NDArray[np.float32] | None
    match_area: ColorMatchArea
    has_subject: bool

    def apply_float(
        self,
        source: NDArray[np.float32],
        *,
        skin_mask: NDArray[np.float32] | None,
        subject_mask: NDArray[np.float32] | None,
    ) -> NDArray[np.float32]:
        """Map and blend each strip without holding two full-size LUT results."""
        source = _unit_rgb(source)
        if skin_mask is not None and skin_mask.shape != source.shape[:2]:
            raise ValueError("Skin mask dimensions must match the target image.")
        if subject_mask is not None and subject_mask.shape != source.shape[:2]:
            raise ValueError("Subject mask dimensions must match the target image.")
        if self.match_area != "all" and (not self.has_subject or subject_mask is None):
            return source.copy()
        if self.background is not None and subject_mask is None:
            raise ValueError("Regional color match requires a subject mask for every tile.")
        output = np.empty_like(source)
        rows = lut_strip_rows(source.shape[1])
        for top in range(0, source.shape[0], rows):
            band = slice(top, top + rows)
            tile = source[band]
            mapped = apply_lut_float(tile, self.primary)
            person = None
            if subject_mask is not None and (self.background is not None or self.color_evidence is not None):
                person = _subject_weight(tile, subject_mask[band], self.color_evidence, rgb=True)
            if self.background is not None and person is not None:
                weight = person[..., None]
                mapped = mapped * weight + apply_lut_float(tile, self.background) * (1.0 - weight)
            alpha = np.full(tile.shape[:2], self.strength, dtype=np.float32)
            if skin_mask is not None:
                alpha *= 1.0 - np.clip(skin_mask[band], 0.0, 1.0)
            _restrict_match(
                alpha, self.match_area, self.has_subject, person,
                subject_mask[band] if subject_mask is not None else None,
            )
            np.clip(tile + (mapped - tile) * alpha[..., None], 0.0, 1.0, out=output[band])
        return output


def _prepare_luts(
    transform: SemanticLut3DColorMatchTransform | NeuralLut3DColorMatchTransform,
    stats: Lut3DSourceStats | NeuralLutSourceStats,
    *,
    strength: float,
    tone: float,
    protect_skin: bool,
    regional: bool,
    match_area: ColorMatchArea,
    capture_lut: list[CubeLUT] | None = None,
) -> ColorMatchLuts:
    """Fit colour and tone once, even when cloning from many separate source patches."""
    def build(region: Literal["global", "fg", "bg"]) -> CubeLUT:
        if isinstance(transform, SemanticLut3DColorMatchTransform):
            assert isinstance(stats, Lut3DSourceStats)
            return transform.build_cube_lut(stats, protect_skin=protect_skin, region=region)
        assert isinstance(stats, NeuralLutSourceStats)
        return transform.build_cube_lut(stats, protect_skin=protect_skin, region=region)

    if regional and stats.use_regions:
        # Apply only the requested transfer under a soft matte. In an
        # all-frame edit both LUTs contribute to the transition.
        if match_area == "all":
            primary, background = build("fg"), build("bg")
        else:
            primary = build("fg" if match_area == "subject" else "bg")
            background = None
    else:
        primary, background = build("global"), None
        if capture_lut is not None and match_area == "all":
            capture_lut[:] = [primary]
    if tone != strength:
        primary = _split_lut_channels(primary, tone, strength)
        if background is not None:
            background = _split_lut_channels(background, tone, strength)
        strength = 1.0
    evidence = stats.color_evidence if regional and stats.use_regions else None
    if evidence is not None:
        evidence = evidence.view()
        evidence.setflags(write=False)
    return ColorMatchLuts(primary, background, strength, evidence, match_area, stats.has_subject)


class SemanticLut3DColorMatchTransform(ColorMatchTransform):
    """Semantic 3D LUT color transfer with 3-band split-toning, 8-sector hue mapping & skin-safe lattice."""

    def __init__(
        self,
        reference: Image.Image | NDArray[np.float32],
        *,
        histogram_match: bool = False,
        reference_subject: NDArray[np.float32] | None = None,
        lut_size: int = _LUT_3D_DEFAULT_SIZE,
    ) -> None:
        ref_sample = color_match_sample(reference)
        ref_lab = rgb_to_lab_float(ref_sample)
        self._histogram_match = histogram_match
        self._lut_size = int(np.clip(lut_size, 9, 33))
        self._ref_sig = _extract_signature(ref_lab)
        self._ref_fg_sig: _ToneColorSignature | None = None
        self._ref_bg_sig: _ToneColorSignature | None = None
        if reference_subject is not None:
            resized = cv2.resize(
                reference_subject,
                (ref_sample.shape[1], ref_sample.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            fg = resized >= 0.55
            bg = resized <= 0.35
            if int(np.count_nonzero(fg)) >= 64 and int(np.count_nonzero(bg)) >= 64:
                self._ref_fg_sig = _extract_signature(ref_lab, fg)
                self._ref_bg_sig = _extract_signature(ref_lab, bg)

    def estimate_source_stats(
        self,
        target: Image.Image | NDArray[np.float32],
        *,
        subject_mask: NDArray[np.float32] | None = None,
    ) -> Lut3DSourceStats:
        sample_lab = rgb_to_lab_float(color_match_sample(target))
        sample_h, sample_w = sample_lab.shape[:2]
        global_sig = _extract_signature(sample_lab)
        use_regions = (
            subject_mask is not None
            and self._ref_fg_sig is not None
            and self._ref_bg_sig is not None
        )
        fg_sig = bg_sig = None
        evidence = None
        if use_regions and subject_mask is not None:
            small_subj = cv2.resize(
                subject_mask,
                (sample_w, sample_h),
                interpolation=cv2.INTER_AREA,
            )
            fg = small_subj >= 0.55
            bg = small_subj <= 0.35
            if int(np.count_nonzero(fg)) >= 64 and int(np.count_nonzero(bg)) >= 64:
                fg_sig = _extract_signature(sample_lab, fg)
                bg_sig = _extract_signature(sample_lab, bg)
                evidence = _color_evidence(sample_lab, small_subj)
            else:
                use_regions = False
        return Lut3DSourceStats(
            global_sig=global_sig,
            use_regions=use_regions,
            fg_sig=fg_sig,
            bg_sig=bg_sig,
            color_evidence=evidence,
            has_subject=_has_subject(subject_mask),
        )

    def build_cube_lut(
        self,
        source_stats: Lut3DSourceStats | None = None,
        *,
        protect_skin: bool = True,
        strength: float = 1.0,
        region: Literal["global", "fg", "bg"] = "global",
        size: int | None = None,
        title: str | None = None,
    ) -> CubeLUT:
        """Synthesize a red-fastest 3D CubeLUT encoding tone curve, split-toning, 8-sector hue & skin guard."""
        n = int(np.clip(size if size is not None else self._lut_size, 9, 33))
        blend_strength = float(np.clip(strength, 0.0, 1.0))

        if region == "fg" and self._ref_fg_sig is not None:
            ref_sig = self._ref_fg_sig
            src_sig = (
                source_stats.fg_sig
                if source_stats is not None and source_stats.fg_sig is not None
                else _neutral_reference_signature()
            )
        elif region == "bg" and self._ref_bg_sig is not None:
            ref_sig = self._ref_bg_sig
            src_sig = (
                source_stats.bg_sig
                if source_stats is not None and source_stats.bg_sig is not None
                else _neutral_reference_signature()
            )
        else:
            ref_sig = self._ref_sig
            src_sig = source_stats.global_sig if source_stats is not None else _neutral_reference_signature()

        # Construct red-fastest 3D grid: index = b * n^2 + g * n + r
        axis = np.linspace(0.0, 1.0, n, dtype=np.float32)
        bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
        rgb_grid = np.stack([rr, gg, bb], axis=-1).reshape(n * n, n, 3)
        lab_grid = rgb_to_lab_float(rgb_grid)

        l_orig = lab_grid[:, :, 0]
        a_orig = lab_grid[:, :, 1]
        b_orig = lab_grid[:, :, 2]

        # 1. Smooth tonal curve mapping (monotonic quantile curve + bounded contrast scaling)
        l_scale = float(np.clip(max(ref_sig.l_std, 6.0) / max(src_sig.l_std, 6.0), 0.70, 1.35))
        l_linear = np.clip((l_orig - src_sig.l_mean) * l_scale + ref_sig.l_mean, 0.0, 100.0)
        if source_stats is not None:
            # Lattice nodes straddle the sample extrema even for a self-match.
            # Extrapolate the correction, keeping the slope bounded at flat tones.
            curve = _HistogramCurve.fit(src_sig.l_quantiles[:, None], ref_sig.l_quantiles[:, None])
            x, y = curve.channels[0]
            l_quantile = l_orig + np.interp(l_orig, x, y - x).astype(np.float32)
            q_weight = 0.72 if self._histogram_match else 0.42
            l_mapped = l_orig + ((l_quantile * q_weight + l_linear * (1.0 - q_weight)) - l_orig) * 0.85
        else:
            # Standalone style LUT from reference alone: gentle tonal lift/contrast toward reference curve
            l_quantile = np.interp(l_orig, src_sig.l_quantiles, ref_sig.l_quantiles).astype(np.float32)
            l_mapped = l_orig + (l_quantile - l_orig) * (0.55 if self._histogram_match else 0.35)
        # Preserve extreme black/white anchors smoothly
        anchor_env = smoothstep(l_orig, 1.0, 8.0) * (1.0 - smoothstep(l_orig, 92.0, 99.0))
        l_target = np.clip(l_orig + (l_mapped - l_orig) * (0.35 + 0.65 * anchor_env), 0.0, 100.0)

        # 2. 8-sector hue rotation & chroma transfer
        chroma_orig = np.hypot(a_orig, b_orig).astype(np.float32)
        hue_orig = np.mod(np.arctan2(b_orig, a_orig), 2.0 * np.pi).astype(np.float32)
        global_chroma_ratio = float(np.clip(ref_sig.global_chroma / max(src_sig.global_chroma, 8.0), 0.65, 1.45))

        half_width = np.float32(np.pi / 4.0)
        delta_hue = np.zeros_like(hue_orig, dtype=np.float32)
        chroma_ratio = np.zeros_like(chroma_orig, dtype=np.float32)
        weight_acc = np.zeros_like(chroma_orig, dtype=np.float32)

        for idx, center in enumerate(_HUE_SECTOR_CENTERS):
            dist = np.abs(_wrap_pi(hue_orig - center))
            sw = np.clip(1.0 - dist / half_width, 0.0, 1.0).astype(np.float32)
            ref_conf = float(ref_sig.sector_weight[idx])
            src_conf = float(src_sig.sector_weight[idx])
            pair_conf = ref_conf * (0.4 + 0.6 * src_conf)
            sec_dh = float(np.clip(ref_sig.sector_hue_offset[idx] - src_sig.sector_hue_offset[idx], -0.35, 0.35))
            sec_cr = float(np.clip((ref_sig.sector_chroma[idx] + 8.0) / (src_sig.sector_chroma[idx] + 8.0), 0.58, 1.60))
            eff_dh = sec_dh * pair_conf
            eff_cr = 1.0 + (sec_cr - 1.0) * pair_conf + (global_chroma_ratio - 1.0) * (1.0 - pair_conf) * 0.45
            delta_hue += sw * eff_dh
            chroma_ratio += sw * eff_cr
            weight_acc += sw

        norm_w = np.maximum(weight_acc, 1e-5)
        delta_hue = delta_hue / norm_w
        chroma_ratio = chroma_ratio / norm_w

        # Gate hue/chroma remap by pixel chromaticity so neutral grays stay clean
        # If most colours moved by the same offset, add it once in the
        # tone bands instead of rotating and resaturating the same hues too.
        cast, common, coherence = _shared_cast(src_sig, ref_sig)
        color_gate = smoothstep(chroma_orig, 3.0, 14.0) * (1.0 - common)
        hue_new = hue_orig + delta_hue * color_gate
        chroma_new = chroma_orig * (1.0 + (chroma_ratio - 1.0) * color_gate)
        a_hc = chroma_new * np.cos(hue_new)
        b_hc = chroma_new * np.sin(hue_new)

        # 3. 3-band Split-Toning (shadow / midtone / highlight chromaticity shift)
        w_sh, w_mid, w_hi = _tone_band_weights(l_orig)
        band_delta = np.zeros((3, 2), dtype=np.float32)
        for idx in range(3):
            conf = float(ref_sig.band_weight[idx]) * (0.5 + 0.5 * float(src_sig.band_weight[idx]))
            raw_shift = (ref_sig.band_ab[idx] - src_sig.band_ab[idx]) * conf
            band_delta[idx] = np.clip(raw_shift, -26.0, 26.0)
        band_delta += (cast - band_delta) * common

        split_env = smoothstep(l_orig, 2.0, 14.0) * (1.0 - smoothstep(l_orig, 88.0, 99.0))
        split_a = (w_sh * band_delta[0, 0] + w_mid * band_delta[1, 0] + w_hi * band_delta[2, 0]) * split_env
        split_b = (w_sh * band_delta[0, 1] + w_mid * band_delta[1, 1] + w_hi * band_delta[2, 1]) * split_env

        a_target = a_hc + split_a
        b_target = b_hc + split_b

        if self._histogram_match and src_sig.ab_quantiles is not None and ref_sig.ab_quantiles is not None:
            src_q = np.column_stack((src_sig.l_quantiles, src_sig.ab_quantiles))
            ref_q = np.column_stack((ref_sig.l_quantiles, ref_sig.ab_quantiles))
            matched = _HistogramCurve.fit(src_q, ref_q, regional=True).apply(lab_grid)
            weight = split_env * (0.58 * coherence)
            a_target += np.clip(matched[..., 1] - a_target, -16.0, 16.0) * weight
            b_target += np.clip(matched[..., 2] - b_target, -16.0, 16.0) * weight

        # 4. In-lattice skin-tone ellipsoid anchoring so exported .cube protects portraits standalone
        if protect_skin:
            d_ell = (
                ((l_orig - 62.0) / 34.0) ** 2
                + ((a_orig - 13.5) / 14.0) ** 2
                + ((b_orig - 17.5) / 16.0) ** 2
            )
            hue_deg = np.degrees(hue_orig)
            hue_skin = smoothstep(hue_deg, 12.0, 26.0) * (1.0 - smoothstep(hue_deg, 72.0, 88.0))
            chr_skin = smoothstep(chroma_orig, 4.0, 10.0) * (1.0 - smoothstep(chroma_orig, 38.0, 52.0))
            skin_guard = np.exp(-0.7 * d_ell).astype(np.float32) * hue_skin * chr_skin
            a_target = a_orig + (a_target - a_orig) * (1.0 - 0.72 * skin_guard)
            b_target = b_orig + (b_target - b_orig) * (1.0 - 0.72 * skin_guard)
            l_target = l_orig + (l_target - l_orig) * (1.0 - 0.42 * skin_guard)

        # The renderer mixes the mapped and original sRGB values. Baking the
        # same blend into each lattice vertex preserves it under interpolation.
        out_lab = np.stack([l_target, a_target, b_target], axis=-1).astype(np.float32)
        out_rgb = lab_to_rgb_float(out_lab)
        if blend_strength < 1.0:
            out_rgb = rgb_grid + (out_rgb - rgb_grid) * blend_strength
        table = out_rgb.reshape(n, n, n, 3)
        table.setflags(write=False)
        return CubeLUT(
            size=n,
            table=table,
            domain_min=(0.0, 0.0, 0.0),
            domain_max=(1.0, 1.0, 1.0),
            title=title or "Portrait Craft 3D Match",
        )

    def apply_float(
        self,
        rgb: NDArray[np.float32],
        *,
        strength: float,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: Lut3DSourceStats | None = None,
        protect_skin: bool = True,
        capture_lut: list[CubeLUT] | None = None,
        tone_strength: float | None = None,
        match_area: ColorMatchArea = "all",
    ) -> NDArray[np.float32]:
        tone = strength if tone_strength is None else tone_strength
        if not (0.0 <= strength <= 1.0 and 0.0 <= tone <= 1.0):
            raise ValueError("Color match strength must be between 0 and 1.")
        if strength == tone == 0.0:
            return _unit_rgb(rgb).copy()
        stats = source_stats or self.estimate_source_stats(rgb, subject_mask=subject_mask)
        fitted = _prepare_luts(
            self, stats, strength=strength, tone=tone, protect_skin=protect_skin,
            regional=subject_mask is not None, match_area=match_area, capture_lut=capture_lut,
        )
        return fitted.apply_float(rgb, skin_mask=skin_mask, subject_mask=subject_mask)

    def apply(
        self,
        target: Image.Image,
        *,
        strength: float,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: Lut3DSourceStats | None = None,
        protect_skin: bool = True,
    ) -> Image.Image:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Color match strength must be between 0 and 1.")
        source_u8 = np.asarray(target.convert("RGB"), dtype=np.uint8)
        if strength == 0.0:
            return Image.fromarray(source_u8.copy())
        stats = source_stats or self.estimate_source_stats(target, subject_mask=subject_mask)
        blended = self.apply_float(
            source_u8.astype(np.float32) / 255.0,
            strength=strength,
            skin_mask=skin_mask,
            subject_mask=subject_mask,
            source_stats=stats,
            protect_skin=protect_skin,
        )
        out_u8 = np.rint(blended * 255.0).astype(np.uint8)
        return Image.fromarray(out_u8)


class SemanticLut3DColorMatcher(ColorMatcher):
    """Engineered 3D LUT semantic color matcher requiring no external weights."""

    def __init__(
        self,
        *,
        histogram_match: bool = False,
        reference_subject: NDArray[np.float32] | None = None,
        lut_size: int = _LUT_3D_DEFAULT_SIZE,
    ) -> None:
        self.histogram_match = histogram_match
        self.reference_subject = reference_subject
        self.lut_size = lut_size

    def prepare(self, reference: Image.Image | NDArray[np.float32]) -> SemanticLut3DColorMatchTransform:
        return SemanticLut3DColorMatchTransform(
            reference,
            histogram_match=self.histogram_match,
            reference_subject=self.reference_subject,
            lut_size=self.lut_size,
        )


@dataclass(slots=True)
class NeuralLutSourceStats:
    """Whole-frame normalized RGB sample so 1:1 ROI neural 3D LUT matches full exports bit-for-bit."""

    source_sample_01: NDArray[np.float32]
    use_regions: bool = False
    fg_sample_01: NDArray[np.float32] | None = None
    bg_sample_01: NDArray[np.float32] | None = None
    color_evidence: NDArray[np.float32] | None = None
    has_subject: bool = False
    background_meter: NDArray[np.float32] | None = None


def _background_meter(
    sample: NDArray[np.float32], background: NDArray[np.bool_],
) -> NDArray[np.float32] | None:
    """Keep a small, read-only set of colour samples for similar compositions."""
    h, w = background.shape
    side = 48
    if min(h, w) < side:
        return None
    centres = (np.arange(side) + 0.5) / side
    grid = np.ix_((centres * h).astype(np.intp), (centres * w).astype(np.intp))
    pixels = sample[grid]
    pixels[~background[grid]] = -1.0
    pixels.setflags(write=False)
    return pixels


def _recover_background_contrast(
    table: NDArray[np.float32], identity: NDArray[np.float32],
    source: NDArray[np.float32], target: NDArray[np.float32],
    prediction: NDArray[np.float32], similarity: float, weight: float,
) -> NDArray[np.float32]:
    """Meter lightness separately when saturated colours prevent a per-channel fit."""
    light = source[:, 0]
    bins = np.array_split(light.argsort(), 10)
    centres = np.array([np.median(light[i]) for i in bins])
    if np.ptp(centres) < 14.0:
        return table
    shift = np.array([np.median(target[i, 0] - light[i]) for i in bins])
    knots = np.linspace(0, 100, 21)
    delta = np.interp(knots, centres, shift)
    delta = np.convolve(np.pad(delta, 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")
    # Bound the slope from both ends. A large change in the relative
    # brightness of sky and ground must not invert local contrast.
    trend = delta + 0.73 * knots
    upper = np.maximum.accumulate(trend)
    lower = np.minimum.accumulate(trend[::-1])[::-1]
    delta = 0.5 * (upper + lower) - 0.73 * knots
    delta = np.minimum.accumulate(delta - 0.76 * knots) + 0.76 * knots
    error = np.abs(target[:, 0] - light - np.interp(light, knots, delta))
    spread = float(np.percentile(error, 75))
    residual = target - prediction
    benefit = float(np.mean(np.clip(np.abs(residual[:, 0]) - error, -10, 10)))
    if spread >= 10 or benefit <= 0.45:
        return table
    confidence = min(1.0, (similarity - 0.75) / 0.12, (10 - spread) / 2, (benefit - 0.45) / 0.65)
    amount = 0.90 * weight * confidence
    shape = (-1, len(table), 3)
    before = rgb_to_lab_float(identity.reshape(shape))[..., 0]
    lab = rgb_to_lab_float(table.reshape(shape))
    desired = before + np.interp(before, knots, delta)
    desired = np.clip(desired, 0.25 * before, 100.0 - 0.25 * (100.0 - before))
    lab[..., 0] += (desired - lab[..., 0]) * amount
    # Model only the remaining colour shift, with overlapping tone bands.
    tint = np.array([np.median(residual[i, 1:], axis=0) for i in bins])
    weights = np.exp(-0.5 * ((knots[:, None] - centres) / 10.0) ** 2)
    curve = (weights @ np.clip(tint, -15, 15)) / weights.sum(axis=1, keepdims=True)
    for channel, values in enumerate(curve.T, start=1):
        lab[..., channel] += amount * np.interp(before, knots, values)
    adjusted = lab_to_rgb_float(lab, chroma_knee=np.full_like(before, 0.1 * weight))
    return adjusted.reshape(table.shape)


def _smooth_lattice_lightness(
    table: NDArray[np.float32], identity: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Feather tone shifts over neighbouring LUT nodes without blurring the photo."""
    n = len(table)
    base = rgb_to_lab_float(identity.reshape(-1, n, 3))[..., 0]
    lab = rgb_to_lab_float(table.reshape(-1, n, 3))
    change = (lab[..., 0] - base).reshape(n, n, n)
    kernel = cv2.getGaussianKernel(7, 1.0, cv2.CV_32F).T
    for axis in range(3):
        rows = np.moveaxis(change, axis, -1).reshape(-1, n)
        rows = cv2.filter2D(rows, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        change = np.moveaxis(rows.reshape(n, n, n), -1, axis)
    lab[..., 0] = base + change.reshape(-1, n)
    return lab_to_rgb_float(lab).reshape(table.shape)


def _preserve_lattice_contrast(
    table: NDArray[np.float32], identity: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Keep changes in brightness ordered, including yellow-to-white gradients."""
    n = len(table)
    lab = rgb_to_lab_float(table.reshape(-1, n, 3))
    # Reserve part of the original slope. Bound the remaining lightness
    # from both directions rather than pushing the entire sky darker.
    baseline = 0.22 * rgb_to_lab_float(identity.reshape(-1, n, 3))[..., 0]
    upper = lower = (lab[..., 0] - baseline).reshape(n, n, n)
    for axis in range(3):
        upper = np.maximum.accumulate(upper, axis=axis)
        reverse = np.minimum.accumulate(np.flip(lower, axis), axis=axis)
        lower = np.flip(reverse, axis)
    lab[..., 0] = baseline + (0.5 * (upper + lower)).reshape(-1, n)
    return lab_to_rgb_float(lab).reshape(table.shape)


def _separate_background_colors(
    table: NDArray[np.float32], identity: NDArray[np.float32],
    sample: NDArray[np.float32], source: NDArray[np.float32], target: NDArray[np.float32],
    similarity: float,
) -> NDArray[np.float32]:
    """Separate similarly bright colours, e.g. pale blue sky and concrete."""
    if len(source) < 384 or similarity < 0.80:
        return table
    n = len(table)

    def residual(lut: NDArray[np.float32]) -> NDArray[np.float32]:
        pixels = apply_lut_float(sample, CubeLUT(size=n, table=lut))
        return target - rgb_to_lab_float(pixels)[0]

    error = residual(table)
    scale = float(np.mean(np.minimum(np.linalg.norm(error, axis=1), 10.0)))
    if scale <= 1.0:
        return table
    grid = rgb_to_lab_float(identity.reshape(-1, n, 3)).reshape(-1, 3)
    correction = np.zeros_like(grid)
    # Leave out a quarter of the paired samples. Fit two chroma coefficients
    # for each output component in four overlapping lightness bands.
    indices = np.arange(len(source))
    check = (indices + indices // 48) % 4 == 0
    for level in (12.5, 37.5, 62.5, 87.5):
        selected = (np.abs(source[:, 0] - level) < 25.0) & ~check
        colors = source[selected, 1:]
        if len(colors) < 80:
            continue
        centre = np.median(colors, axis=0)
        terms = 12.0 * np.tanh((colors - centre) / 12.0)
        bias = terms.mean(axis=0)
        terms -= bias
        delta = np.clip(error[selected], -12.0, 12.0)
        offset = delta.mean(axis=0)
        delta -= offset
        gram = terms.T @ terms + np.eye(2, dtype=np.float32) * (3.0 * len(colors))
        fit = np.linalg.solve(gram, terms.T @ delta)
        offsets = (12.0 * np.tanh((grid[:, 1:] - centre) / 12.0) - bias) @ fit
        offsets += offset
        weight = np.maximum(0.0, 1.0 - np.abs(np.clip(grid[:, 0], 12.5, 87.5) - level) / 25.0)
        correction += weight[:, None] * (12.0 * np.tanh(offsets / 12.0))
    correction[:, 0] *= 0.72
    lab = rgb_to_lab_float(table.reshape(-1, n, 3))
    adjusted = lab_to_rgb_float(lab + correction.reshape(lab.shape)).reshape(table.shape)
    prior = np.linalg.norm(error[check], axis=1)
    trial = np.linalg.norm(residual(adjusted)[check], axis=1)
    gain = float(np.mean(np.clip(prior - trial, -6.0, 6.0)))
    if gain <= 0.12:
        return table
    amount = 0.92 * min(1.0, (gain - 0.12) / 0.45, (similarity - 0.80) / 0.08, scale - 1.0)
    return table + (adjusted - table) * np.float32(amount)


def _match_background_lightness(
    table: NDArray[np.float32], identity: NDArray[np.float32],
    source: NDArray[np.float32] | None, reference: NDArray[np.float32] | None,
) -> NDArray[np.float32]:
    """Correct a large tone error only when the same backdrop can be measured."""
    if source is None or reference is None:
        return table
    common = (source[..., 0] >= 0.0) & (reference[..., 0] >= 0.0)
    if np.count_nonzero(common) < 128 or np.max(np.abs(table - identity)) < 1e-4:
        return table
    sample = source[common].reshape(1, -1, 3)
    observed = rgb_to_lab_float(sample)[0]
    x = observed[:, 0]
    target = rgb_to_lab_float(reference[common].reshape(1, -1, 3))[0]
    y = target[:, 0]
    if min(np.std(x), np.std(y)) < 4.0:
        return table
    similarity = float(np.corrcoef(x, y)[0, 1])
    if similarity <= 0.75:
        return table
    # Nearby frames can show the same background in different proportions.
    # Compare points in the same image coordinates. Use robust medians over
    # broad intervals so small movements or specular highlights do not lead.
    raw = sample[0]
    paired = reference[common]
    knots = np.linspace(0, 1, len(table))
    candidate = np.empty_like(table)
    for channel in range(3):
        values = raw[:, channel]
        bins = np.array_split(np.argsort(values), 12)
        centres = np.array([np.median(values[i]) for i in bins])
        if np.ptp(centres) < 0.08:
            return table
        offset = paired[:, channel] - values
        shifts = np.array([np.median(offset[i]) for i in bins])
        curve = np.interp(knots, centres, shifts)
        curve = np.convolve(np.pad(curve, 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")
        # Keep a positive slope and some local contrast even at the ends.
        steps = np.clip(np.diff(knots + curve), 0.34 / (len(knots) - 1), 1.85 / (len(knots) - 1))
        ramp = np.r_[0.0, np.cumsum(steps)]
        ramp += np.median(knots + curve - ramp)
        ramp = np.clip(ramp, 0.24 * knots, 1 - 0.24 * (1 - knots))
        candidate[..., channel] = np.interp(identity[..., channel], knots, ramp)

    def mapped(data: NDArray[np.float32]) -> NDArray[np.float32]:
        rgb = apply_lut_float(sample, CubeLUT(size=len(table), table=data))
        return rgb_to_lab_float(rgb)[0]

    prediction = mapped(table)
    trial = np.linalg.norm(mapped(candidate) - target, axis=1)
    spread = float(np.percentile(trial, 75))
    if spread > 9.5:
        weight = min(1.0, (spread - 9.5) / 3.5)
        table = _recover_background_contrast(table, identity, observed, target, prediction, similarity, weight)
    if spread < 13.0:
        error = np.linalg.norm(prediction - target, axis=1)
        gain = float(np.mean(np.clip(error - trial, -12.0, 12.0)))
        if gain > 0.45:
            confidence = min(1.0, (similarity - 0.75) / 0.16, (13.0 - spread) / 3.5, (gain - 0.45) / 1.8)
            amount = 0.96 * confidence * confidence * (3.0 - 2.0 * confidence)
            table = table + (candidate - table) * np.float32(amount)
    return _separate_background_colors(table, identity, sample, observed, target, similarity)


def _apply_in_lattice_skin_guard(table_17: NDArray[np.float32]) -> NDArray[np.float32]:
    """Anchor human skin ellipsoid inside a (N, N, N, 3) RGB LUT lattice."""
    n = table_17.shape[0]
    axis = np.linspace(0.0, 1.0, n, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    id_grid = np.stack([rr, gg, bb], axis=-1).reshape(n * n, n, 3)
    id_lab = rgb_to_lab_float(id_grid)
    out_lab = rgb_to_lab_float(table_17.reshape(n * n, n, 3))

    l_orig, a_orig, b_orig = id_lab[:, :, 0], id_lab[:, :, 1], id_lab[:, :, 2]
    chroma_orig = np.hypot(a_orig, b_orig).astype(np.float32)
    hue_deg = np.degrees(np.mod(np.arctan2(b_orig, a_orig), 2.0 * np.pi))
    d_ell = (
        ((l_orig - 62.0) / 34.0) ** 2
        + ((a_orig - 13.5) / 14.0) ** 2
        + ((b_orig - 17.5) / 16.0) ** 2
    )
    hue_skin = smoothstep(hue_deg, 12.0, 26.0) * (1.0 - smoothstep(hue_deg, 72.0, 88.0))
    chr_skin = smoothstep(chroma_orig, 4.0, 10.0) * (1.0 - smoothstep(chroma_orig, 38.0, 52.0))
    skin_guard = np.exp(-0.7 * d_ell).astype(np.float32) * hue_skin * chr_skin

    guarded_lab = np.stack(
        [
            l_orig + (out_lab[:, :, 0] - l_orig) * (1.0 - 0.42 * skin_guard),
            a_orig + (out_lab[:, :, 1] - a_orig) * (1.0 - 0.72 * skin_guard),
            b_orig + (out_lab[:, :, 2] - b_orig) * (1.0 - 0.72 * skin_guard),
        ],
        axis=-1,
    ).astype(np.float32)
    return np.clip(lab_to_rgb_float(guarded_lab), 0.0, 1.0).reshape(n, n, n, 3).astype(np.float32)


def _lut_histogram_sample(
    rgb: NDArray[np.float32], budget: int = 32768,
) -> NDArray[np.float32]:
    """Take a bounded sample, including packed, single-column regional pixels."""
    pixels = rgb.reshape(-1, 3)
    if len(pixels) > budget:
        # One point per interval. Vary the offset to avoid sampling just one
        # phase of repeating fabric or the same few columns in a gradient.
        # Use a golden-ratio step rounded to an odd integer. With these
        # power-of-two budgets every sub-pixel phase occurs exactly once.
        i = np.arange(budget)
        step = round(budget * 0.61803398875) | 1
        position = (i + (i * step % budget) / budget) * (len(pixels) / budget)
        pixels = pixels[position.astype(np.intp)]
    return pixels.reshape(1, -1, 3)


def _refine_lut_histogram(
    table: NDArray[np.float32], source: NDArray[np.float32], desired: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Correct the residual distribution after inference, once per colour table."""
    lut = CubeLUT(size=table.shape[0], table=table)
    predicted = apply_lut_float(_lut_histogram_sample(source), lut)
    observed = _channel_quantiles(rgb_to_lab_float(predicted))
    if np.max(np.abs(observed - desired)) < 1e-3:
        return table
    curve = _HistogramCurve.fit(observed, desired, regional=True)
    lab = rgb_to_lab_float(table.reshape(-1, lut.size, 3))
    shift = curve.apply(lab) - lab
    # A different scene can have a very different background or wardrobe.
    # Preserve the predictor's palette while limiting any one channel's pull.
    radius = np.array([23.0, 14.0, 14.0], dtype=np.float32)
    shift *= np.float32(0.75) / np.sqrt(1.0 + (shift / radius) ** 2)
    light = lab[..., 0]
    headroom = np.where(shift[..., 0] > 0, 100.0 - light, light)
    shift[..., 0] *= np.minimum(1.0, 0.8 * headroom / np.maximum(np.abs(shift[..., 0]), 1e-5))
    knee = np.minimum(0.14, np.max(np.abs(shift), axis=-1) * 0.03)
    refined = lab_to_rgb_float(lab + shift, chroma_knee=knee)
    return refined.reshape(table.shape)


@dataclass(frozen=True, slots=True)
class _Palette:
    """Spatially independent evidence for a requested change in tone and chroma."""

    mean: NDArray[np.float32]
    deviation: NDArray[np.float32]
    quantiles: NDArray[np.float32]

    @classmethod
    def measure(cls, pixels: NDArray[np.float32]) -> _Palette:
        values = cv2.cvtColor(pixels, cv2.COLOR_RGB2YCrCb)
        np.clip(values, 0, 1, out=values)
        mean, deviation = cv2.meanStdDev(values)
        levels = (np.arange(128) + 0.5) * (values.shape[0] * values.shape[1] / 128)
        quantiles = []
        for channel in range(3):
            hist = cv2.calcHist([values], [channel], None, [1024], [0.0, 1.00001])
            quantiles.append(np.searchsorted(hist.cumsum(), levels))
        return cls(
            mean.ravel().astype(np.float32), deviation.ravel().astype(np.float32),
            np.column_stack(quantiles).astype(np.float32) / 1024,
        )

    def stabilize(
        self, source: _Palette, identity: NDArray[np.float32], predicted: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        # A one-pixel shift of woven fabric can change the spatial predictor
        # without changing the palette. Prefer a small measured change of
        # brightness/contrast/tint when it also explains the channel quantiles.
        difference = self.quantiles - source.quantiles
        distance = float(np.max(np.mean(np.abs(difference), axis=0)))
        if distance >= 0.11:
            return predicted
        gain = (self.deviation - source.deviation) / np.maximum(source.deviation, 0.04)
        gain = np.clip(gain, -0.20, 0.20)
        shift = self.mean - source.mean
        measured = (source.quantiles - source.mean) * gain + shift
        error = float(np.max(np.mean(np.abs(difference - measured), axis=0)))
        amount = max((distance - 0.03) / 0.08, (error - 0.002) / 0.018, 0.0)
        if amount >= 1.0:
            return predicted
        amount *= amount * (3.0 - 2.0 * amount)
        grid = cv2.cvtColor(identity.reshape(-1, 17, 3), cv2.COLOR_RGB2YCrCb)
        delta = (grid - source.mean) * gain + shift
        delta[..., 1:] += 0.5
        adjusted = cv2.cvtColor(delta, cv2.COLOR_YCrCb2RGB).reshape(identity.shape)
        matched = np.clip(identity + adjusted, 0.0, 1.0)
        # A predictor that requests no change must stay neutral. Fade to the
        # measured result only as the predicted adjustment becomes significant.
        peak = float(np.max(np.abs(predicted - identity)))
        weight = (1.0 - amount) * min(1.0, peak / max(distance, 1e-4))
        return predicted + (matched - predicted) * np.float32(weight)


@dataclass(frozen=True, slots=True)
class _NeuralReference:
    """Only keep the inputs the two predictors and residual curve will read."""

    colors: NDArray[np.float32]
    spatial: NDArray[np.float32] | None
    palette: _Palette
    quantiles: NDArray[np.float32] | None

    @classmethod
    def prepare(cls, rgb: NDArray[np.float32], histogram_match: bool) -> _NeuralReference:
        # The descriptor is order-independent. The FiveK predictor needs
        # the actual image layout, never packed regional pixels.
        colors = _lut_histogram_sample(rgb, 16384)
        spatial = (
            cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
            if min(rgb.shape[:2]) >= 16 else None
        )
        quantiles = (
            _channel_quantiles(rgb_to_lab_float(_lut_histogram_sample(rgb)))
            if histogram_match else None
        )
        for data in (colors, spatial, quantiles):
            if data is not None:
                data.setflags(write=False)
        return cls(colors, spatial, _Palette.measure(rgb), quantiles)


class NeuralLut3DColorMatchTransform(ColorMatchTransform):
    """Neural 17x17x17 3D Color LUT predictor (`pc_neural_color_lut_v1.onnx`) with semantic LUT fallback."""

    def __init__(
        self,
        reference: Image.Image | NDArray[np.float32],
        *,
        histogram_match: bool = False,
        reference_subject: NDArray[np.float32] | None = None,
    ) -> None:
        sample = color_match_sample(reference)
        self._ref = _NeuralReference.prepare(sample, histogram_match)
        self._ref_fg: _NeuralReference | None = None
        self._ref_bg: _NeuralReference | None = None
        self._background_meter: NDArray[np.float32] | None = None
        if reference_subject is not None:
            resized = cv2.resize(
                reference_subject,
                (sample.shape[1], sample.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            fg = resized >= 0.55
            bg = resized <= 0.35
            if int(np.count_nonzero(fg)) >= 64 and int(np.count_nonzero(bg)) >= 64:
                self._ref_fg = _NeuralReference.prepare(sample[fg].reshape(-1, 1, 3), histogram_match)
                self._ref_bg = _NeuralReference.prepare(sample[bg].reshape(-1, 1, 3), histogram_match)
                self._background_meter = _background_meter(sample, bg)
        self._fallback = SemanticLut3DColorMatchTransform(
            sample,
            histogram_match=histogram_match,
            reference_subject=reference_subject,
        )

    def estimate_source_stats(
        self,
        target: Image.Image | NDArray[np.float32],
        *,
        subject_mask: NDArray[np.float32] | None = None,
    ) -> NeuralLutSourceStats:
        src_01 = color_match_sample(target)
        sample_h, sample_w = src_01.shape[:2]
        use_regions = (
            subject_mask is not None
            and self._ref_fg is not None
            and self._ref_bg is not None
        )
        fg_01 = bg_01 = None
        background_meter = None
        evidence = None
        if use_regions and subject_mask is not None:
            small_subj = cv2.resize(
                subject_mask,
                (sample_w, sample_h),
                interpolation=cv2.INTER_AREA,
            )
            fg = small_subj >= 0.55
            bg = small_subj <= 0.35
            if int(np.count_nonzero(fg)) >= 64 and int(np.count_nonzero(bg)) >= 64:
                fg_01 = src_01[fg].reshape(-1, 1, 3)
                bg_01 = src_01[bg].reshape(-1, 1, 3)
                background_meter = _background_meter(src_01, bg)
                evidence = _color_evidence(rgb_to_lab_float(src_01), small_subj)
            else:
                use_regions = False
        return NeuralLutSourceStats(
            source_sample_01=src_01,
            use_regions=use_regions,
            fg_sample_01=fg_01,
            bg_sample_01=bg_01,
            background_meter=background_meter,
            color_evidence=evidence,
            has_subject=_has_subject(subject_mask),
        )

    def build_cube_lut(
        self,
        source_stats: NeuralLutSourceStats | None = None,
        *,
        protect_skin: bool = True,
        strength: float = 1.0,
        region: Literal["global", "fg", "bg"] = "global",
        title: str | None = None,
    ) -> CubeLUT:
        from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

        axis = np.linspace(0.0, 1.0, 17, dtype=np.float32)
        bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
        identity_17 = np.stack([rr, gg, bb], axis=-1).astype(np.float32)

        if region == "fg" and self._ref_fg is not None and source_stats is not None and source_stats.fg_sample_01 is not None:
            ref_in, src_in = self._ref_fg, source_stats.fg_sample_01
        elif region == "bg" and self._ref_bg is not None and source_stats is not None and source_stats.bg_sample_01 is not None:
            ref_in, src_in = self._ref_bg, source_stats.bg_sample_01
        else:
            ref_in = self._ref
            src_in = source_stats.source_sample_01 if source_stats is not None else identity_17.reshape(-1, 17, 3)

        micro = get_builtin_micro_suite()
        table = micro.predict_neural_color_lut(_lut_histogram_sample(src_in, 16384), ref_in.colors)
        # Fuse official Apache-2.0 MIT-Adobe FiveK Expert-C 33^3 3D LUT manifold difference when available!
        if ref_in.spatial is not None:
            fk_ref = micro.predict_fivek_adaptive_3dlut(ref_in.spatial)
            fk_src = (
                micro.predict_fivek_adaptive_3dlut(src_in)
                if (src_in.ndim == 3 and src_in.shape[0] >= 16 and src_in.shape[1] >= 16)
                else None
            )
            if fk_ref is not None:
                # Subsample 33^3 -> 17^3 lattice (every 2nd grid point: 0, 2, ..., 32)
                fk_ref_17 = fk_ref[1][::2, ::2, ::2, :]
                fk_base_17 = fk_src[1][::2, ::2, ::2, :] if fk_src is not None else identity_17
                fk_transfer_17 = np.clip(identity_17 + (fk_ref_17 - fk_base_17), 0.0, 1.0).astype(np.float32)
                table = (
                    np.clip(0.65 * table + 0.35 * fk_transfer_17, 0.0, 1.0).astype(np.float32)
                    if table is not None
                    else fk_transfer_17
                )
        if table is None:
            # Keep the actual source exposure and colours when optional
            # predictors are unavailable. A neutral LUT is only for exports
            # built from a reference alone.
            fallback_stats = None
            if source_stats is not None:
                samples = src_in.reshape(1, -1, 3) if src_in.shape[1] == 1 else src_in
                signature = _extract_signature(rgb_to_lab_float(samples))
                fallback_stats = Lut3DSourceStats(
                    global_sig=signature,
                    fg_sig=signature if region == "fg" else None,
                    bg_sig=signature if region == "bg" else None,
                )
            return self._fallback.build_cube_lut(
                fallback_stats,
                protect_skin=protect_skin,
                strength=strength,
                region=region,
                size=17,
                title=title or "Portrait Craft Neural 3D LUT",
            )
        smooth_background = 0.0
        if ref_in.quantiles is not None and source_stats is not None:
            table = _refine_lut_histogram(table, src_in, ref_in.quantiles)
        if source_stats is not None:
            table = ref_in.palette.stabilize(_Palette.measure(src_in), identity_17, table)
            if region == "bg":
                prior = table
                table = _match_background_lightness(
                    table, identity_17, source_stats.background_meter, self._background_meter,
                )
                if table is not prior:
                    # Fade the smoothing in for strong shifts. Subtle channel
                    # curves already preserve contrast without this step.
                    smooth_background = min(
                        1.0,
                        float(np.max(np.abs(table - prior))) / 0.08,
                        (float(np.max(np.abs(table - identity_17))) - 0.16) / 0.12,
                    )
        if protect_skin:
            table = _apply_in_lattice_skin_guard(table)
        if smooth_background > 0.0:
            softened = _smooth_lattice_lightness(table, identity_17)
            table = table + (softened - table) * np.float32(smooth_background)
        if source_stats is not None:
            # Recover detail where a clipped predictor made consecutive
            # lattice nodes identical. Both bounds are increasing functions
            # of the same input channel, including coloured shadows.
            low = np.minimum(0.84 * identity_17, 0.045 + 0.035 * identity_17)
            headroom = 1.0 - identity_17
            high = 1.0 - np.minimum(0.63 * headroom, 0.030 + 0.035 * headroom)
            table = np.clip(table, low, high)
            if smooth_background > 0.0:
                ordered = _preserve_lattice_contrast(table, identity_17)
                table = np.clip(table + (ordered - table) * np.float32(smooth_background), low, high)
        blend = float(np.clip(strength, 0.0, 1.0))
        if blend < 1.0:
            table = np.clip(identity_17 + (table - identity_17) * blend, 0.0, 1.0).astype(np.float32)
        table = np.ascontiguousarray(table, dtype=np.float32)
        table.setflags(write=False)
        return CubeLUT(
            size=17,
            table=table,
            domain_min=(0.0, 0.0, 0.0),
            domain_max=(1.0, 1.0, 1.0),
            title=title or "Portrait Craft Neural 3D LUT",
        )

    def apply_float(
        self,
        rgb: NDArray[np.float32],
        *,
        strength: float,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: NeuralLutSourceStats | None = None,
        protect_skin: bool = True,
        capture_lut: list[CubeLUT] | None = None,
        tone_strength: float | None = None,
        match_area: ColorMatchArea = "all",
    ) -> NDArray[np.float32]:
        tone = strength if tone_strength is None else tone_strength
        if not (0.0 <= strength <= 1.0 and 0.0 <= tone <= 1.0):
            raise ValueError("Color match strength must be between 0 and 1.")
        if strength == tone == 0.0:
            return _unit_rgb(rgb).copy()
        stats = source_stats or self.estimate_source_stats(rgb, subject_mask=subject_mask)
        fitted = _prepare_luts(
            self, stats, strength=strength, tone=tone, protect_skin=protect_skin,
            regional=subject_mask is not None, match_area=match_area, capture_lut=capture_lut,
        )
        return fitted.apply_float(rgb, skin_mask=skin_mask, subject_mask=subject_mask)

    def apply(
        self,
        target: Image.Image,
        *,
        strength: float,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: NeuralLutSourceStats | None = None,
        protect_skin: bool = True,
    ) -> Image.Image:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Color match strength must be between 0 and 1.")
        source_u8 = np.asarray(target.convert("RGB"), dtype=np.uint8)
        if strength == 0.0:
            return Image.fromarray(source_u8.copy())
        stats = source_stats or self.estimate_source_stats(target, subject_mask=subject_mask)
        blended = self.apply_float(
            source_u8.astype(np.float32) / 255.0,
            strength=strength,
            skin_mask=skin_mask,
            subject_mask=subject_mask,
            source_stats=stats,
            protect_skin=protect_skin,
        )
        return Image.fromarray(np.rint(blended * 255.0).astype(np.uint8))


class NeuralLut3DColorMatcher(ColorMatcher):
    """Learned Neural 3D Color LUT matcher backed by `pc_neural_color_lut_v1.onnx`."""

    def __init__(
        self,
        *,
        histogram_match: bool = False,
        reference_subject: NDArray[np.float32] | None = None,
    ) -> None:
        self.histogram_match = histogram_match
        self.reference_subject = reference_subject

    def prepare(self, reference: Image.Image | NDArray[np.float32]) -> NeuralLut3DColorMatchTransform:
        return NeuralLut3DColorMatchTransform(
            reference,
            histogram_match=self.histogram_match,
            reference_subject=self.reference_subject,
        )


@dataclass(slots=True)
class PreparedColorMatch:
    """A validated request and its reusable reference-specific transform."""

    settings: ColorMatchSettings
    transform: ColorMatchTransform
    preview_lut: list[CubeLUT] | None = None

    def estimate_source_stats(
        self, sample: NDArray[np.float32], subject_mask: NDArray[np.float32] | None,
    ) -> ReinhardSourceStats | Lut3DSourceStats | NeuralLutSourceStats | None:
        """Meter the complete graded frame before any native crop is applied."""
        if isinstance(
            self.transform,
            (ReinhardColorMatchTransform, SemanticLut3DColorMatchTransform, NeuralLut3DColorMatchTransform),
        ):
            return self.transform.estimate_source_stats(
                sample, subject_mask=subject_mask if self.settings.uses_regions else None,
            )
        return None

    def prepare_tiles(
        self, sample: NDArray[np.float32], subject_mask: NDArray[np.float32] | None,
    ) -> ColorMatchLuts | ReinhardSourceStats | None:
        """Keep only the fitted transfer across native crop, clone and detail renders."""
        stats = self.estimate_source_stats(sample, subject_mask)
        if stats is None or isinstance(stats, ReinhardSourceStats):
            return stats
        assert isinstance(self.transform, (SemanticLut3DColorMatchTransform, NeuralLut3DColorMatchTransform))
        tone, color = self.settings.channel_strengths
        return _prepare_luts(
            self.transform, stats, strength=color, tone=tone, protect_skin=self.settings.protect_skin,
            regional=self.settings.uses_regions and subject_mask is not None,
            match_area=self.settings.match_area, capture_lut=self.preview_lut,
        )

    def apply_float(
        self,
        rgb: NDArray[np.float32],
        *,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: ReinhardSourceStats | Lut3DSourceStats | NeuralLutSourceStats | None = None,
    ) -> NDArray[np.float32] | None:
        """Apply directly in native float32 sRGB when supported, preserving 16-bit precision."""
        tone, color = self.settings.channel_strengths
        skin = skin_mask if self.settings.protect_skin else None
        subj = subject_mask if self.settings.uses_regions else None
        if isinstance(self.transform, SemanticLut3DColorMatchTransform):
            return self.transform.apply_float(
                rgb,
                strength=color,
                tone_strength=tone,
                match_area=self.settings.match_area,
                skin_mask=skin,
                subject_mask=subj,
                source_stats=source_stats if isinstance(source_stats, Lut3DSourceStats) else None,
                protect_skin=self.settings.protect_skin,
                capture_lut=self.preview_lut,
            )
        if isinstance(self.transform, NeuralLut3DColorMatchTransform):
            return self.transform.apply_float(
                rgb,
                strength=color,
                tone_strength=tone,
                match_area=self.settings.match_area,
                skin_mask=skin,
                subject_mask=subj,
                source_stats=source_stats if isinstance(source_stats, NeuralLutSourceStats) else None,
                protect_skin=self.settings.protect_skin,
                capture_lut=self.preview_lut,
            )
        if isinstance(self.transform, ReinhardColorMatchTransform):
            if (
                self.preview_lut is not None and not self.preview_lut and self.settings.match_area == "all"
                and isinstance(source_stats, ReinhardSourceStats)
            ):
                # A classic transfer has no native lattice. Sample the curve
                # with the same floating-point statistics as this frame.
                n = _LUT_3D_DEFAULT_SIZE
                axis = np.linspace(0, 1, n, dtype=np.float32)
                b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
                grid = np.stack([r, g, b], axis=-1).reshape(n * n, n, 3)
                # Use the same portrait limits as this frame. Spatial
                # protection is applied once by the shader, outside the cube.
                empty = np.zeros(grid.shape[:2], dtype=np.float32) if skin is not None else None
                table = self.transform.apply_float(
                    grid, strength=1.0, source_stats=source_stats, skin_mask=empty,
                )
                self.preview_lut.append(CubeLUT(size=n, table=table.reshape(n, n, n, 3)))
            return self.transform.apply_float(
                rgb,
                strength=color,
                tone_strength=tone,
                match_area=self.settings.match_area,
                skin_mask=skin,
                subject_mask=subj,
                source_stats=source_stats if isinstance(source_stats, ReinhardSourceStats) else None,
            )
        return None

    def apply(
        self,
        target: Image.Image,
        *,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: ReinhardSourceStats | Lut3DSourceStats | NeuralLutSourceStats | None = None,
    ) -> Image.Image:
        tone, color = self.settings.channel_strengths
        if tone != color or self.settings.match_area != "all":
            pixels = np.asarray(target.convert("RGB"), dtype=np.float32) / 255.0
            result = self.apply_float(
                pixels, skin_mask=skin_mask, subject_mask=subject_mask, source_stats=source_stats,
            )
            if result is None:
                raise ValueError("This matcher cannot apply separate strengths or a local mask.")
            return Image.fromarray(np.rint(result * 255).astype(np.uint8))
        kwargs: dict[str, object] = {
            "strength": color,
            "skin_mask": skin_mask if self.settings.protect_skin else None,
            "subject_mask": subject_mask if self.settings.uses_regions else None,
        }
        if isinstance(self.transform, SemanticLut3DColorMatchTransform):
            kwargs["protect_skin"] = self.settings.protect_skin
            if isinstance(source_stats, Lut3DSourceStats):
                kwargs["source_stats"] = source_stats
        elif isinstance(self.transform, NeuralLut3DColorMatchTransform):
            kwargs["protect_skin"] = self.settings.protect_skin
            if isinstance(source_stats, NeuralLutSourceStats):
                kwargs["source_stats"] = source_stats
        elif isinstance(self.transform, ReinhardColorMatchTransform) and isinstance(
            source_stats, ReinhardSourceStats
        ):
            kwargs["source_stats"] = source_stats
        return self.transform.apply(target, **kwargs)


def export_color_match_cube(
    prepared: PreparedColorMatch,
    *,
    source_image: Image.Image | NDArray[np.float32] | None = None,
    title: str | None = None,
    lut_size: int = _LUT_3D_DEFAULT_SIZE,
) -> str:
    """Export a prepared color-match look as a standard .cube string."""
    if prepared.settings.match_area != "all":
        raise ValueError("局部追色依赖照片蒙版，无法导出为全局 LUT。")
    tone, color = prepared.settings.channel_strengths
    amount = color if tone == color else 1.0
    if isinstance(prepared.transform, NeuralLut3DColorMatchTransform):
        n_stats = (
            prepared.transform.estimate_source_stats(source_image)
            if source_image is not None
            else None
        )
        lut = prepared.transform.build_cube_lut(
            n_stats,
            protect_skin=prepared.settings.protect_skin,
            strength=amount,
            title=title,
        )
        return serialize_cube(lut if tone == color else _split_lut_channels(lut, tone, color))

    if isinstance(prepared.transform, SemanticLut3DColorMatchTransform):
        source_stats = (
            prepared.transform.estimate_source_stats(source_image)
            if source_image is not None
            else None
        )
        lut = prepared.transform.build_cube_lut(
            source_stats,
            protect_skin=prepared.settings.protect_skin,
            strength=amount,
            size=lut_size,
            title=title,
        )
        return serialize_cube(lut if tone == color else _split_lut_channels(lut, tone, color))

    # A standard cube has no spatial masks. Use global source statistics
    # and keep the colour-based skin guard for the standalone transform.
    n = int(np.clip(lut_size if tone == color else 2 * lut_size - 1, 9, 33))
    axis = np.linspace(0.0, 1.0, n, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    rgb_grid = np.stack([rr, gg, bb], axis=-1).reshape(n * n, n, 3)
    if isinstance(prepared.transform, ReinhardColorMatchTransform):
        stats = prepared.transform.estimate_source_stats(
            source_image if source_image is not None else rgb_grid,
        )
        mapped_arr = prepared.transform.apply_float(
            rgb_grid, strength=color, tone_strength=tone, source_stats=stats,
        ).reshape(n, n, n, 3)
        if prepared.settings.protect_skin and prepared.settings.effective_strength > 0:
            mapped_arr = _apply_in_lattice_skin_guard(mapped_arr)
    else:
        grid_img = Image.fromarray(np.rint(rgb_grid * 255.0).astype(np.uint8), mode="RGB")
        mapped_img = prepared.apply(grid_img)
        mapped_arr = (np.asarray(mapped_img, dtype=np.float32) / 255.0).reshape(n, n, n, 3)
    mapped_arr.setflags(write=False)
    lut = CubeLUT(size=n, table=mapped_arr, title=title or "Portrait Craft Color Match")
    return serialize_cube(lut)


def prepare_color_match(
    reference: Image.Image | NDArray[np.float32],
    settings: ColorMatchSettings,
    *,
    matcher: ColorMatcher | None = None,
    reference_subject: NDArray[np.float32] | None = None,
) -> PreparedColorMatch:
    """Prepare the selected algorithm while keeping pipeline code algorithm-agnostic."""
    if settings.method == "reinhard":
        selected: ColorMatcher = matcher or ReinhardColorMatcher(
            histogram_match=settings.histogram_match,
            reference_subject=reference_subject if settings.uses_regions else None,
        )
    elif settings.method == "lut_3d":
        selected = matcher or SemanticLut3DColorMatcher(
            histogram_match=settings.histogram_match,
            reference_subject=reference_subject if settings.uses_regions else None,
        )
    elif settings.method == "neural_lut":
        selected = matcher or NeuralLut3DColorMatcher(
            histogram_match=settings.histogram_match,
            reference_subject=reference_subject if settings.uses_regions else None,
        )
    else:
        raise ValueError(f"Unsupported color match method: {settings.method}")
    return PreparedColorMatch(settings=settings, transform=selected.prepare(reference))
