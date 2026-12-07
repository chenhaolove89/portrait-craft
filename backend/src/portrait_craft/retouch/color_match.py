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
    ) -> Image.Image:
        """Apply the prepared reference look without changing the target dimensions."""


class ColorMatcher(ABC):
    """Reference preparation boundary shared by engineered and future learned matchers."""

    @abstractmethod
    def prepare(self, reference: Image.Image) -> ColorMatchTransform:
        """Analyze or fit one reference image for reuse across a batch."""


class ReinhardColorMatchTransform(ColorMatchTransform):
    """Per-channel LAB Reinhard transfer with optional quantile histogram matching."""

    def __init__(self, reference: Image.Image, *, histogram_match: bool) -> None:
        reference_lab = rgb_to_lab(np.asarray(_statistics_sample(reference), dtype=np.uint8))
        self._reference_mean = reference_lab.mean(axis=(0, 1))
        self._reference_std = reference_lab.std(axis=(0, 1))
        self._reference_quantiles = _channel_quantiles(reference_lab)
        self._histogram_match = histogram_match

    def apply(
        self,
        target: Image.Image,
        *,
        strength: float,
        skin_mask: NDArray[np.float32] | None = None,
    ) -> Image.Image:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Color match strength must be between 0 and 1.")
        source = np.asarray(target.convert("RGB"), dtype=np.uint8)
        if strength == 0.0:
            return Image.fromarray(source.copy())
        if skin_mask is not None and skin_mask.shape != source.shape[:2]:
            raise ValueError("Skin mask dimensions must match the target image.")

        sample_lab = rgb_to_lab(np.asarray(_statistics_sample(target), dtype=np.uint8))
        source_mean = sample_lab.mean(axis=(0, 1))
        source_std = sample_lab.std(axis=(0, 1))
        source_quantiles = _channel_quantiles(sample_lab) if self._histogram_match else None
        scale = np.clip(
            self._reference_std / np.maximum(source_std, 1e-3),
            0.5,
            2.0,
        )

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

    def __init__(self, *, histogram_match: bool = False) -> None:
        self.histogram_match = histogram_match

    def prepare(self, reference: Image.Image) -> ReinhardColorMatchTransform:
        return ReinhardColorMatchTransform(reference, histogram_match=self.histogram_match)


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
    ) -> Image.Image:
        return self.transform.apply(
            target,
            strength=self.settings.strength,
            skin_mask=skin_mask if self.settings.protect_skin else None,
        )


def prepare_color_match(
    reference: Image.Image,
    settings: ColorMatchSettings,
    *,
    matcher: ColorMatcher | None = None,
) -> PreparedColorMatch:
    """Prepare the selected algorithm while keeping pipeline code algorithm-agnostic."""
    if settings.method != "reinhard":
        raise ValueError(f"Unsupported color match method: {settings.method}")
    selected = matcher or ReinhardColorMatcher(histogram_match=settings.histogram_match)
    return PreparedColorMatch(settings=settings, transform=selected.prepare(reference))
