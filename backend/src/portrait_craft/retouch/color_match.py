"""Replaceable reference-image color matching with an engineered LAB baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.luts import CubeLUT, apply_lut_float, serialize_cube
from portrait_craft.core.models import ColorMatchSettings
from portrait_craft.retouch.tonal_math import (
    lab_to_rgb_float,
    rgb_to_lab,
    rgb_to_lab_float,
    smoothstep,
)

_MAX_STATISTICS_EDGE = 1024
_QUANTILES = np.linspace(0.0, 1.0, 257, dtype=np.float32)
_LUT_3D_DEFAULT_SIZE = 17
_HUE_SECTOR_COUNT = 8
_HUE_SECTOR_CENTERS = np.linspace(0.0, 2.0 * np.pi, _HUE_SECTOR_COUNT, endpoint=False, dtype=np.float32)


def _statistics_sample(image: Image.Image) -> Image.Image:
    sample = image.convert("RGB")
    sample.thumbnail((_MAX_STATISTICS_EDGE, _MAX_STATISTICS_EDGE), Image.Resampling.BILINEAR)
    return sample


def _statistics_sample_float(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    clipped = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    if longest <= _MAX_STATISTICS_EDGE:
        return clipped
    import cv2

    scale = _MAX_STATISTICS_EDGE / float(longest)
    sw = max(1, round(w * scale))
    sh = max(1, round(h * scale))
    return np.clip(cv2.resize(clipped, (sw, sh), interpolation=cv2.INTER_AREA), 0.0, 1.0).astype(np.float32)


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
        target: Image.Image | NDArray[np.float32],
        *,
        subject_mask: NDArray[np.float32] | None = None,
    ) -> ReinhardSourceStats:
        if isinstance(target, np.ndarray):
            sample_rgb_f = _statistics_sample_float(target)
            sample_h, sample_w = sample_rgb_f.shape[:2]
            sample_lab = rgb_to_lab_float(sample_rgb_f)
        else:
            sample_rgb = np.asarray(_statistics_sample(target), dtype=np.uint8)
            sample_h, sample_w = sample_rgb.shape[:2]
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
                subject_mask, (sample_w, sample_h),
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

    def apply_float(
        self,
        rgb: NDArray[np.float32],
        *,
        strength: float,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: ReinhardSourceStats | None = None,
    ) -> NDArray[np.float32]:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Color match strength must be between 0 and 1.")
        source = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        if strength == 0.0:
            return source.copy()
        if skin_mask is not None and skin_mask.shape != source.shape[:2]:
            raise ValueError("Skin mask dimensions must match the target image.")
        if subject_mask is not None and subject_mask.shape != source.shape[:2]:
            raise ValueError("Subject mask dimensions must match the target image.")

        stats = source_stats or self.estimate_source_stats(source, subject_mask=subject_mask)
        source_mean = stats.source_mean
        source_quantiles = stats.source_quantiles
        scale = stats.scale
        use_regions = stats.use_regions and subject_mask is not None
        fg_src_mean = stats.fg_src_mean
        bg_src_mean = stats.bg_src_mean
        fg_scale = stats.fg_scale
        bg_scale = stats.bg_scale

        output = np.empty_like(source, dtype=np.float32)
        for top in range(0, source.shape[0], 256):
            bottom = min(top + 256, source.shape[0])
            tile = source[top:bottom]
            lab = rgb_to_lab_float(tile)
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
            transformed = np.clip(lab_to_rgb_float(blended), 0.0, 1.0).astype(np.float32)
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

    def prepare(self, reference: Image.Image) -> ReinhardColorMatchTransform:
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


@dataclass(slots=True)
class Lut3DSourceStats:
    """Whole-frame semantic signature so 1:1 ROI 3D LUT rendering matches full exports."""

    global_sig: _ToneColorSignature
    use_regions: bool = False
    fg_sig: _ToneColorSignature | None = None
    bg_sig: _ToneColorSignature | None = None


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
    )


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


class SemanticLut3DColorMatchTransform(ColorMatchTransform):
    """Semantic 3D LUT color transfer with 3-band split-toning, 8-sector hue mapping & skin-safe lattice."""

    def __init__(
        self,
        reference: Image.Image,
        *,
        histogram_match: bool = False,
        reference_subject: NDArray[np.float32] | None = None,
        lut_size: int = _LUT_3D_DEFAULT_SIZE,
    ) -> None:
        ref_sample = np.asarray(_statistics_sample(reference), dtype=np.uint8)
        ref_lab = rgb_to_lab(ref_sample)
        self._histogram_match = histogram_match
        self._lut_size = int(np.clip(lut_size, 9, 33))
        self._ref_sig = _extract_signature(ref_lab)
        self._ref_fg_sig: _ToneColorSignature | None = None
        self._ref_bg_sig: _ToneColorSignature | None = None
        if reference_subject is not None:
            import cv2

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
        if isinstance(target, np.ndarray):
            sample_rgb_f = _statistics_sample_float(target)
            sample_h, sample_w = sample_rgb_f.shape[:2]
            sample_lab = rgb_to_lab_float(sample_rgb_f)
        else:
            sample_rgb = np.asarray(_statistics_sample(target), dtype=np.uint8)
            sample_h, sample_w = sample_rgb.shape[:2]
            sample_lab = rgb_to_lab(sample_rgb)
        global_sig = _extract_signature(sample_lab)
        use_regions = (
            subject_mask is not None
            and self._ref_fg_sig is not None
            and self._ref_bg_sig is not None
        )
        fg_sig = bg_sig = None
        if use_regions and subject_mask is not None:
            import cv2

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
            else:
                use_regions = False
        return Lut3DSourceStats(
            global_sig=global_sig,
            use_regions=use_regions,
            fg_sig=fg_sig,
            bg_sig=bg_sig,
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
        l_scale = float(np.clip(ref_sig.l_std / max(src_sig.l_std, 6.0), 0.70, 1.35))
        l_linear = np.clip((l_orig - src_sig.l_mean) * l_scale + ref_sig.l_mean, 0.0, 100.0)
        if source_stats is not None:
            l_quantile = np.interp(l_orig, src_sig.l_quantiles, ref_sig.l_quantiles).astype(np.float32)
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
        color_gate = smoothstep(chroma_orig, 3.0, 14.0)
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

        split_env = smoothstep(l_orig, 2.0, 14.0) * (1.0 - smoothstep(l_orig, 88.0, 99.0))
        split_a = (w_sh * band_delta[0, 0] + w_mid * band_delta[1, 0] + w_hi * band_delta[2, 0]) * split_env
        split_b = (w_sh * band_delta[0, 1] + w_mid * band_delta[1, 1] + w_hi * band_delta[2, 1]) * split_env

        a_target = a_hc + split_a
        b_target = b_hc + split_b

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

        # Blend strength in Lab space and convert back to sRGB lattice
        out_lab = np.stack(
            [
                l_orig + (l_target - l_orig) * blend_strength,
                a_orig + (a_target - a_orig) * blend_strength,
                b_orig + (b_target - b_orig) * blend_strength,
            ],
            axis=-1,
        ).astype(np.float32)
        out_rgb = np.clip(lab_to_rgb_float(out_lab), 0.0, 1.0).astype(np.float32)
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
    ) -> NDArray[np.float32]:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Color match strength must be between 0 and 1.")
        src_float = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        if strength == 0.0:
            return src_float.copy()
        if skin_mask is not None and skin_mask.shape != src_float.shape[:2]:
            raise ValueError("Skin mask dimensions must match the target image.")
        if subject_mask is not None and subject_mask.shape != src_float.shape[:2]:
            raise ValueError("Subject mask dimensions must match the target image.")

        stats = source_stats or self.estimate_source_stats(src_float, subject_mask=subject_mask)
        if stats.use_regions and subject_mask is not None:
            fg_lut = self.build_cube_lut(stats, protect_skin=protect_skin, strength=1.0, region="fg")
            bg_lut = self.build_cube_lut(stats, protect_skin=protect_skin, strength=1.0, region="bg")
            fg_mapped = apply_lut_float(src_float, fg_lut, strength=1.0)
            bg_mapped = apply_lut_float(src_float, bg_lut, strength=1.0)
            subj_w = np.clip(subject_mask, 0.0, 1.0)[:, :, None]
            mapped = fg_mapped * subj_w + bg_mapped * (1.0 - subj_w)
        else:
            global_lut = self.build_cube_lut(stats, protect_skin=protect_skin, strength=1.0, region="global")
            mapped = apply_lut_float(src_float, global_lut, strength=1.0)

        alpha = np.full(src_float.shape[:2], strength, dtype=np.float32)
        if skin_mask is not None:
            alpha *= 1.0 - 0.65 * np.clip(skin_mask, 0.0, 1.0)
        return np.clip(src_float + (mapped - src_float) * alpha[:, :, None], 0.0, 1.0).astype(np.float32)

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

    def prepare(self, reference: Image.Image) -> SemanticLut3DColorMatchTransform:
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


class NeuralLut3DColorMatchTransform(ColorMatchTransform):
    """Neural 17x17x17 3D Color LUT predictor (`pc_neural_color_lut_v1.onnx`) with semantic LUT fallback."""

    def __init__(
        self,
        reference: Image.Image,
        *,
        histogram_match: bool = False,
        reference_subject: NDArray[np.float32] | None = None,
    ) -> None:
        ref_u8 = np.asarray(_statistics_sample(reference), dtype=np.uint8)
        self._ref_sample_01 = (ref_u8.astype(np.float32) / 255.0).astype(np.float32)
        self._histogram_match = histogram_match
        self._ref_fg_01: NDArray[np.float32] | None = None
        self._ref_bg_01: NDArray[np.float32] | None = None
        if reference_subject is not None:
            import cv2

            resized = cv2.resize(
                reference_subject,
                (ref_u8.shape[1], ref_u8.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            fg = resized >= 0.55
            bg = resized <= 0.35
            if int(np.count_nonzero(fg)) >= 64 and int(np.count_nonzero(bg)) >= 64:
                self._ref_fg_01 = self._ref_sample_01[fg].reshape(-1, 1, 3)
                self._ref_bg_01 = self._ref_sample_01[bg].reshape(-1, 1, 3)
        self._fallback = SemanticLut3DColorMatchTransform(
            reference,
            histogram_match=histogram_match,
            reference_subject=reference_subject,
        )

    def estimate_source_stats(
        self,
        target: Image.Image | NDArray[np.float32],
        *,
        subject_mask: NDArray[np.float32] | None = None,
    ) -> NeuralLutSourceStats:
        if isinstance(target, np.ndarray):
            src_01 = _statistics_sample_float(target)
        else:
            src_u8 = np.asarray(_statistics_sample(target), dtype=np.uint8)
            src_01 = (src_u8.astype(np.float32) / 255.0).astype(np.float32)
        sample_h, sample_w = src_01.shape[:2]
        use_regions = (
            subject_mask is not None
            and self._ref_fg_01 is not None
            and self._ref_bg_01 is not None
        )
        fg_01 = bg_01 = None
        if use_regions and subject_mask is not None:
            import cv2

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
            else:
                use_regions = False
        return NeuralLutSourceStats(
            source_sample_01=src_01,
            use_regions=use_regions,
            fg_sample_01=fg_01,
            bg_sample_01=bg_01,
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

        if region == "fg" and self._ref_fg_01 is not None and source_stats is not None and source_stats.fg_sample_01 is not None:
            ref_in, src_in = self._ref_fg_01, source_stats.fg_sample_01
        elif region == "bg" and self._ref_bg_01 is not None and source_stats is not None and source_stats.bg_sample_01 is not None:
            ref_in, src_in = self._ref_bg_01, source_stats.bg_sample_01
        else:
            ref_in = self._ref_sample_01
            src_in = source_stats.source_sample_01 if source_stats is not None else identity_17.reshape(-1, 17, 3)

        micro = get_builtin_micro_suite()
        table = micro.predict_neural_color_lut(src_in, ref_in)
        # Fuse official Apache-2.0 MIT-Adobe FiveK Expert-C 33^3 3D LUT manifold difference when available!
        if ref_in.ndim == 3 and ref_in.shape[0] >= 16 and ref_in.shape[1] >= 16:
            fk_ref = micro.predict_fivek_adaptive_3dlut(ref_in)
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
            return self._fallback.build_cube_lut(
                None,
                protect_skin=protect_skin,
                strength=strength,
                region=region,
                size=17,
                title=title or "Portrait Craft Neural 3D LUT",
            )
        if protect_skin:
            table = _apply_in_lattice_skin_guard(table)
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
    ) -> NDArray[np.float32]:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Color match strength must be between 0 and 1.")
        src_float = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        if strength == 0.0:
            return src_float.copy()
        if skin_mask is not None and skin_mask.shape != src_float.shape[:2]:
            raise ValueError("Skin mask dimensions must match the target image.")
        if subject_mask is not None and subject_mask.shape != src_float.shape[:2]:
            raise ValueError("Subject mask dimensions must match the target image.")

        stats = source_stats or self.estimate_source_stats(src_float, subject_mask=subject_mask)
        if stats.use_regions and subject_mask is not None:
            fg_lut = self.build_cube_lut(stats, protect_skin=protect_skin, strength=1.0, region="fg")
            bg_lut = self.build_cube_lut(stats, protect_skin=protect_skin, strength=1.0, region="bg")
            fg_mapped = apply_lut_float(src_float, fg_lut, strength=1.0)
            bg_mapped = apply_lut_float(src_float, bg_lut, strength=1.0)
            subj_w = np.clip(subject_mask, 0.0, 1.0)[:, :, None]
            mapped = fg_mapped * subj_w + bg_mapped * (1.0 - subj_w)
        else:
            global_lut = self.build_cube_lut(stats, protect_skin=protect_skin, strength=1.0, region="global")
            mapped = apply_lut_float(src_float, global_lut, strength=1.0)

        alpha = np.full(src_float.shape[:2], strength, dtype=np.float32)
        if skin_mask is not None:
            alpha *= 1.0 - 0.65 * np.clip(skin_mask, 0.0, 1.0)
        return np.clip(src_float + (mapped - src_float) * alpha[:, :, None], 0.0, 1.0).astype(np.float32)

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

    def prepare(self, reference: Image.Image) -> NeuralLut3DColorMatchTransform:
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

    def apply_float(
        self,
        rgb: NDArray[np.float32],
        *,
        skin_mask: NDArray[np.float32] | None = None,
        subject_mask: NDArray[np.float32] | None = None,
        source_stats: ReinhardSourceStats | Lut3DSourceStats | NeuralLutSourceStats | None = None,
    ) -> NDArray[np.float32] | None:
        """Apply directly in native float32 sRGB when supported, preserving 16-bit precision."""
        skin = skin_mask if self.settings.protect_skin else None
        subj = subject_mask if self.settings.region_match else None
        if isinstance(self.transform, SemanticLut3DColorMatchTransform):
            return self.transform.apply_float(
                rgb,
                strength=self.settings.strength,
                skin_mask=skin,
                subject_mask=subj,
                source_stats=source_stats if isinstance(source_stats, Lut3DSourceStats) else None,
                protect_skin=self.settings.protect_skin,
            )
        if isinstance(self.transform, NeuralLut3DColorMatchTransform):
            return self.transform.apply_float(
                rgb,
                strength=self.settings.strength,
                skin_mask=skin,
                subject_mask=subj,
                source_stats=source_stats if isinstance(source_stats, NeuralLutSourceStats) else None,
                protect_skin=self.settings.protect_skin,
            )
        if isinstance(self.transform, ReinhardColorMatchTransform):
            return self.transform.apply_float(
                rgb,
                strength=self.settings.strength,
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
        kwargs: dict[str, object] = {
            "strength": self.settings.strength,
            "skin_mask": skin_mask if self.settings.protect_skin else None,
            "subject_mask": subject_mask if self.settings.region_match else None,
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
    source_image: Image.Image | None = None,
    title: str | None = None,
    lut_size: int = _LUT_3D_DEFAULT_SIZE,
) -> str:
    """Export a prepared color-match look as a standard .cube string."""
    if isinstance(prepared.transform, NeuralLut3DColorMatchTransform):
        n_stats = (
            prepared.transform.estimate_source_stats(source_image)
            if source_image is not None
            else None
        )
        lut = prepared.transform.build_cube_lut(
            n_stats,
            protect_skin=prepared.settings.protect_skin,
            strength=max(0.05, prepared.settings.strength),
            title=title,
        )
        return serialize_cube(lut)

    if isinstance(prepared.transform, SemanticLut3DColorMatchTransform):
        source_stats = (
            prepared.transform.estimate_source_stats(source_image)
            if source_image is not None
            else None
        )
        lut = prepared.transform.build_cube_lut(
            source_stats,
            protect_skin=prepared.settings.protect_skin,
            strength=max(0.05, prepared.settings.strength),
            size=lut_size,
            title=title,
        )
        return serialize_cube(lut)

    # Fallback: sample arbitrary ColorMatchTransform over a 17x17x17 lattice strip
    n = int(np.clip(lut_size, 9, 33))
    axis = np.linspace(0.0, 1.0, n, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    rgb_grid = np.stack([rr, gg, bb], axis=-1).reshape(n * n, n, 3)
    grid_img = Image.fromarray(np.rint(rgb_grid * 255.0).astype(np.uint8), mode="RGB")
    mapped_img = prepared.apply(grid_img)
    mapped_arr = (np.asarray(mapped_img, dtype=np.float32) / 255.0).reshape(n, n, n, 3)
    mapped_arr.setflags(write=False)
    lut = CubeLUT(size=n, table=mapped_arr, title=title or "Portrait Craft Color Match")
    return serialize_cube(lut)


def prepare_color_match(
    reference: Image.Image,
    settings: ColorMatchSettings,
    *,
    matcher: ColorMatcher | None = None,
    reference_subject: NDArray[np.float32] | None = None,
) -> PreparedColorMatch:
    """Prepare the selected algorithm while keeping pipeline code algorithm-agnostic."""
    if settings.method == "reinhard":
        selected: ColorMatcher = matcher or ReinhardColorMatcher(
            histogram_match=settings.histogram_match,
            reference_subject=reference_subject if settings.region_match else None,
        )
    elif settings.method == "lut_3d":
        selected = matcher or SemanticLut3DColorMatcher(
            histogram_match=settings.histogram_match,
            reference_subject=reference_subject if settings.region_match else None,
        )
    elif settings.method == "neural_lut":
        selected = matcher or NeuralLut3DColorMatcher(
            histogram_match=settings.histogram_match,
            reference_subject=reference_subject if settings.region_match else None,
        )
    else:
        raise ValueError(f"Unsupported color match method: {settings.method}")
    return PreparedColorMatch(settings=settings, transform=selected.prepare(reference))
