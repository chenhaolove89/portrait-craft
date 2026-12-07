"""Replaceable reference-image color matching with an engineered LAB baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.models import ColorMatchSettings
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab

_MAX_STATISTICS_EDGE = 1024
_QUANTILES = np.linspace(0.0, 1.0, 257, dtype=np.float32)


def _statistics_sample(image: Image.Image) -> Image.Image:
    sample = image.convert("RGB")
    sample.thumbnail((_MAX_STATISTICS_EDGE, _MAX_STATISTICS_EDGE), Image.Resampling.BILINEAR)
    return sample


def _channel_quantiles(lab: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.quantile(lab.reshape(-1, 3), _QUANTILES, axis=0).astype(np.float32)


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
    def prepare(self, reference: Image.Image) -> ColorMatchTransform:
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


class ReinhardColorMatchTransform(ColorMatchTransform):
    """Per-channel LAB Reinhard transfer with optional quantile histogram matching."""

    def __init__(
        self,
        reference: Image.Image,
        *,
        histogram_match: bool,
        reference_subject: NDArray[np.float32] | None = None,
    ) -> None:
        ref_sample = np.asarray(_statistics_sample(reference), dtype=np.uint8)
        reference_lab = rgb_to_lab(ref_sample)
        self._reference_mean = reference_lab.mean(axis=(0, 1))
        self._reference_std = reference_lab.std(axis=(0, 1))
        self._reference_quantiles = _channel_quantiles(reference_lab)
        self._histogram_match = histogram_match
        self._ref_fg_stats: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
        self._ref_bg_stats: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
        if reference_subject is not None:
            import cv2

            resized = cv2.resize(
                reference_subject, (ref_sample.shape[1], ref_sample.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            fg = resized >= 0.55
            bg = resized <= 0.35
            if int(np.count_nonzero(fg)) >= 64 and int(np.count_nonzero(bg)) >= 64:
                self._ref_fg_stats = (reference_lab[fg].mean(axis=0), reference_lab[fg].std(axis=0))
                self._ref_bg_stats = (reference_lab[bg].mean(axis=0), reference_lab[bg].std(axis=0))

    def estimate_source_stats(
        self,
        target: Image.Image,
        *,
        subject_mask: NDArray[np.float32] | None = None,
    ) -> ReinhardSourceStats:
        sample_rgb = np.asarray(_statistics_sample(target), dtype=np.uint8)
        sample_lab = rgb_to_lab(sample_rgb)
        source_mean = sample_lab.mean(axis=(0, 1))
        source_std = sample_lab.std(axis=(0, 1))
        source_quantiles = _channel_quantiles(sample_lab) if self._histogram_match else None
        scale = np.clip(
            self._reference_std / np.maximum(source_std, 1e-3),
            0.5,
            2.0,
        )
        use_regions = (
            subject_mask is not None
            and not self._histogram_match
            and self._ref_fg_stats is not None
            and self._ref_bg_stats is not None
        )
        fg_src_mean = bg_src_mean = fg_scale = bg_scale = None
        if use_regions and subject_mask is not None and self._ref_fg_stats and self._ref_bg_stats:
            import cv2

            small_subj = cv2.resize(
                subject_mask, (sample_rgb.shape[1], sample_rgb.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            fg = small_subj >= 0.55
            bg = small_subj <= 0.35
            if int(np.count_nonzero(fg)) >= 64 and int(np.count_nonzero(bg)) >= 64:
                fg_src_mean = sample_lab[fg].mean(axis=0)
                fg_src_std = sample_lab[fg].std(axis=0)
                bg_src_mean = sample_lab[bg].mean(axis=0)
                bg_src_std = sample_lab[bg].std(axis=0)
                fg_scale = np.clip(self._ref_fg_stats[1] / np.maximum(fg_src_std, 1e-3), 0.55, 1.85)
                bg_scale = np.clip(self._ref_bg_stats[1] / np.maximum(bg_src_std, 1e-3), 0.5, 2.0)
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
        )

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
        if skin_mask is not None and skin_mask.shape != source.shape[:2]:
            raise ValueError("Skin mask dimensions must match the target image.")
        if subject_mask is not None and subject_mask.shape != source.shape[:2]:
            raise ValueError("Subject mask dimensions must match the target image.")

        stats = source_stats or self.estimate_source_stats(target, subject_mask=subject_mask)
        source_mean = stats.source_mean
        source_quantiles = stats.source_quantiles
        scale = stats.scale
        use_regions = stats.use_regions and subject_mask is not None
        fg_src_mean = stats.fg_src_mean
        bg_src_mean = stats.bg_src_mean
        fg_scale = stats.fg_scale
        bg_scale = stats.bg_scale

        output = np.empty_like(source)
        for top in range(0, source.shape[0], 256):
            bottom = min(top + 256, source.shape[0])
            tile = source[top:bottom]
            lab = rgb_to_lab(tile)
            if source_quantiles is not None:
                matched = np.empty_like(lab)
                for channel in range(3):
                    matched[:, :, channel] = np.interp(
                        lab[:, :, channel],
                        source_quantiles[:, channel],
                        self._reference_quantiles[:, channel],
                    )
            elif (
                use_regions
                and subject_mask is not None
                and self._ref_fg_stats is not None
                and self._ref_bg_stats is not None
                and fg_src_mean is not None
                and bg_src_mean is not None
                and fg_scale is not None
                and bg_scale is not None
            ):
                fg_matched = (lab - fg_src_mean) * fg_scale + self._ref_fg_stats[0]
                bg_matched = (lab - bg_src_mean) * bg_scale + self._ref_bg_stats[0]
                subj_w = np.clip(subject_mask[top:bottom], 0.0, 1.0)[:, :, None]
                matched = fg_matched * subj_w + bg_matched * (1.0 - subj_w)
            else:
                matched = (lab - source_mean) * scale + self._reference_mean

            alpha = np.full(lab.shape[:2], strength, dtype=np.float32)
            if skin_mask is not None:
                protection = np.clip(skin_mask[top:bottom], 0.0, 1.0)
                alpha *= 1.0 - protection
            blended = lab + (matched - lab) * alpha[:, :, None]
            transformed = lab_to_rgb(blended)
            unchanged = alpha == 0.0
            transformed[unchanged] = tile[unchanged]
            output[top:bottom] = transformed
        return Image.fromarray(output)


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

    def prepare(self, reference: Image.Image) -> ReinhardColorMatchTransform:
        return ReinhardColorMatchTransform(
            reference,
            histogram_match=self.histogram_match,
            reference_subject=self.reference_subject,
        )


@dataclass(slots=True)
class PreparedColorMatch:
    """A validated request and its reusable reference-specific transform."""

    settings: ColorMatchSettings
    transform: ColorMatchTransform

    def apply(
        self,
        target: Image.Image,
        *,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: ReinhardSourceStats | None = None,
    ) -> Image.Image:
        kwargs: dict[str, object] = {
            "strength": self.settings.strength,
            "skin_mask": skin_mask if self.settings.protect_skin else None,
            "subject_mask": subject_mask if self.settings.region_match else None,
        }
        if isinstance(self.transform, ReinhardColorMatchTransform) and source_stats is not None:
            kwargs["source_stats"] = source_stats
        return self.transform.apply(target, **kwargs)


def prepare_color_match(
    reference: Image.Image,
    settings: ColorMatchSettings,
    *,
    matcher: ColorMatcher | None = None,
    reference_subject: NDArray[np.float32] | None = None,
) -> PreparedColorMatch:
    """Prepare the selected algorithm while keeping pipeline code algorithm-agnostic."""
    if settings.method != "reinhard":
        raise ValueError(f"Unsupported color match method: {settings.method}")
    selected = matcher or ReinhardColorMatcher(
        histogram_match=settings.histogram_match,
        reference_subject=reference_subject if settings.region_match else None,
    )
    return PreparedColorMatch(settings=settings, transform=selected.prepare(reference))
