"""Adaptive tiled inference engine with Hann/Cosine overlap feathering and OOM tile scaling."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray

FloatRGB = NDArray[np.float32]


def preserve_scunet_texture(source: FloatRGB, denoised: FloatRGB) -> FloatRGB:
    """Limit SCUNet when it mistakes coherent texture for stronger sensor noise."""
    if source.shape != denoised.shape or denoised.min() < -0.5 or denoised.max() > 1.5:
        raise ValueError("Invalid SCUNet unit RGB output")
    return _limit_texture_change(source, denoised)


def preserve_sidd_texture(source: FloatRGB, denoised: FloatRGB, mix: float) -> FloatRGB:
    """Keep local tone stable when NAFNet sees different context in 256 and 512 px tiles."""
    if mix >= 1.0:
        # The high-noise path already restores tone from its median-filtered input.
        return denoised
    # Correct smooth channel shifts, keeping the model's genuine high-frequency
    # denoising. Limit coherent texture loss before compositing at tile borders.
    stable = denoised + cv2.GaussianBlur(source - denoised, (0, 0), 3.5, borderType=cv2.BORDER_REFLECT101)
    limited = _limit_texture_change(source, stable)
    return limited if mix <= 0.0 else cv2.addWeighted(denoised, mix, limited, 1.0 - mix, 0)


def _limit_texture_change(source: FloatRGB, denoised: FloatRGB) -> FloatRGB:
    """Estimate local noise power from diagonal Haar detail, sharing the gain across RGB.

    The 2x2 kernel has unit noise gain and cancels horizontal and vertical gradients.
    A small floor allows mild corrections on smooth or enlarged photos.
    """
    def local_power(values: FloatRGB) -> FloatRGB:
        power = np.mean(values * values, axis=2)
        return cv2.boxFilter(power, -1, (15, 15), borderType=cv2.BORDER_REFLECT_101)

    kernel = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=np.float32)
    detail = cv2.filter2D(source, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    limit = (2.0 / 255.0) ** 2 + (1.28 ** 2) * local_power(detail)
    delta = source - denoised
    power = local_power(delta)
    if np.all(power <= limit):
        return denoised
    amount = np.sqrt(np.minimum(1.0, limit / np.maximum(power, 1e-10)))
    return denoised + delta * (1.0 - amount[..., None])


def nafnet_noise_mix(image: FloatRGB) -> float:
    """Robust noise estimate from diagonal Haar coefficients, shared by all tiles.

    SIDD targets sensor noise. Independent, high-amplitude RGB noise can produce
    finite but wildly out-of-range responses. Sample adjacent 2x2 blocks without
    downsampling the photo or allocating another full-size buffer.
    """
    h, w = image.shape[:2]
    if min(h, w) < 2:
        return 0.0
    sy, sx = max(2, (h + 191) // 192), max(2, (w + 191) // 192)
    detail = (
        image[:-1:sy, :-1:sx] + image[1::sy, 1::sx]
        - image[1::sy, :-1:sx] - image[:-1:sy, 1::sx]
    )
    # The unnormalized HH filter has noise gain 2. MAD = 0.67449 sigma.
    detail -= np.median(detail, axis=(0, 1))
    sigma = float(np.max(np.median(np.abs(detail), axis=(0, 1)))) * (255.0 / 1.34898)
    # Full-strength protection before the observed instability at sigma 16.
    return min(1.0, max(0.0, (sigma - 8.0) / 6.0))


def check_nafnet_tile(prediction: FloatRGB, model_input: FloatRGB, mix: float) -> FloatRGB:
    """Reject corrupted unit-range predictions before clipping, blending or caching."""
    if (
        prediction.shape != model_input.shape or not np.isfinite(prediction).all()
        or prediction.min() < -0.5 or prediction.max() > 1.5
    ):
        raise ValueError("Invalid NAFNet SIDD unit RGB output")
    delta = model_input - prediction
    absolute = np.abs(delta)
    if float(np.mean(absolute)) > 0.18 or float(np.max(np.abs(delta.mean(axis=(0, 1))))) > 0.08:
        raise ValueError("Excessive NAFNet SIDD color or intensity shift")
    # In dark textured regions, opposing color spikes can cancel in the global
    # mean and still create orange patches. Check each channel locally. Allow
    # larger corrections as measured sensor noise increases. The caller retries
    # an unstable block on the same device with an invertible intensity shift.
    limit = 0.06 + 0.12 * mix
    if float(absolute.max()) > limit and float(cv2.blur(absolute, (15, 15)).max()) > limit:
        raise ValueError("Excessive local NAFNet SIDD color change")
    if mix > 0.0:
        # Preserve the low-frequency color of the conditioned input. The model
        # still supplies fine detail, including on dark, heavily clipped photos.
        return prediction + mix * cv2.GaussianBlur(delta, (0, 0), 3.5, borderType=cv2.BORDER_REFLECT101)
    return prediction


def _reduce_sidd_chroma(rgb: FloatRGB, mix: float) -> FloatRGB:
    """Use the denoised luminance as a guide only for high-noise photographs."""
    if mix <= 0.0:
        return rgb

    def mean(values: FloatRGB) -> FloatRGB:
        return cv2.boxFilter(values, -1, (11, 11), borderType=cv2.BORDER_REFLECT101)

    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    avg = mean(y)
    avg_rgb = mean(rgb)
    variance = np.maximum(mean(y * y) - avg * avg, 0)
    covariance = mean(rgb * y[..., None]) - avg[..., None] * avg_rgb
    slope = covariance / (variance[..., None] + 0.001)
    guided = mean(slope) * y[..., None] + mean(avg_rgb - slope * avg[..., None])
    # Restore the original luminance exactly and limit color bleeding at
    # saturated boundaries that have little or no luminance contrast.
    delta = guided - rgb
    delta -= cv2.cvtColor(delta, cv2.COLOR_RGB2GRAY)[..., None]
    weight = mix / (1.0 + np.sum(delta * delta, axis=2, keepdims=True) / (0.03 ** 2))
    return rgb + weight * delta


def run_nafnet_tile(work: FloatRGB, predict: Callable[[FloatRGB], FloatRGB], mix: float) -> FloatRGB:
    """Keep SIDD in a stable intensity range, including uniform dark backgrounds."""
    if mix > 0.0:
        work = cv2.addWeighted(work, 1.0 - mix, cv2.medianBlur(work, 3), mix, 0)
    if work.max() >= 0.30:
        prediction = predict(work)
        try:
            result = check_nafnet_tile(prediction, work, mix)
        except ValueError:
            # Some dark blocks also contain one bright feature. Retry only that
            # block on the same provider. Runtime and allocation errors propagate.
            pass
        else:
            return _reduce_sidd_chroma(result, mix)

    # Near-flat values around 0.05–0.12 caused large finite responses in this
    # specific model. Remap [0, 1] into [0.32, 1] without clipping, then invert.
    # Preserve the low-frequency tone across adjacent tiles with differing ranges.
    shifted = predict(0.32 + 0.68 * work)
    result = check_nafnet_tile((shifted - 0.32) / 0.68, work, 1.0)
    return _reduce_sidd_chroma(result, mix)


def select_adaptive_tile_size(
    available_vram_mb: int,
    requested_tile_size: int = 768,
    *,
    min_tile: int = 256,
    max_tile: int = 1024,
) -> tuple[int, int]:
    """Choose `(tile_size, overlap)` adaptively based on remaining VRAM budget.

    Guarantees safe tile sizing for 4-6 GB (512px), 8-12 GB (512-768px), and 16+ GB (1024px)
    cards while never exceeding `requested_tile_size` (which shrinks on OOM retries).
    """
    if available_vram_mb <= 0 or available_vram_mb < 3000:
        cap = 512
    elif available_vram_mb < 7000:
        cap = 768
    else:
        cap = 1024

    tile = max(min_tile, min(max_tile, requested_tile_size, cap))
    # Align tile size to 64px for compatibility with multi-scale U-Net / Swin architectures
    tile = max(min_tile, (tile // 64) * 64)
    overlap = 64 if tile >= 768 else (48 if tile >= 512 else 32)
    overlap = min(overlap, tile // 4)
    return tile, overlap


def _axis_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    stride = max(1, tile - overlap)
    starts = list(range(0, length - tile, stride))
    last = length - tile
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def make_cosine_blend_window(
    height: int,
    width: int,
    overlap: int,
    *,
    has_top: bool,
    has_bottom: bool,
    has_left: bool,
    has_right: bool,
) -> NDArray[np.float32]:
    """Build a 2D raised-cosine feather window that stays 1.0 on outer image borders."""
    wy = np.ones(height, dtype=np.float32)
    wx = np.ones(width, dtype=np.float32)

    if overlap > 1:
        ramp_h = min(overlap, height // 2)
        ramp_w = min(overlap, width // 2)
        if ramp_h > 1:
            t_y = np.linspace(0.0, np.pi, ramp_h, dtype=np.float32)
            up_y = 0.5 * (1.0 - np.cos(t_y))
            # Avoid exact 0 so normalized weights remain well-conditioned everywhere
            up_y = np.maximum(up_y, 1e-3)
            if has_top:
                wy[:ramp_h] *= up_y
            if has_bottom:
                wy[height - ramp_h :] *= up_y[::-1]
        if ramp_w > 1:
            t_x = np.linspace(0.0, np.pi, ramp_w, dtype=np.float32)
            up_x = 0.5 * (1.0 - np.cos(t_x))
            up_x = np.maximum(up_x, 1e-3)
            if has_left:
                wx[:ramp_w] *= up_x
            if has_right:
                wx[width - ramp_w :] *= up_x[::-1]

    return np.outer(wy, wx).astype(np.float32)


def run_tiled_rgb_inference(
    image_float_rgb: FloatRGB,
    tile_fn: Callable[[FloatRGB], FloatRGB],
    *,
    tile_size: int = 512,
    overlap: int = 48,
    align_multiple: int = 16,
) -> FloatRGB:
    """Run arbitrary-resolution RGB [0, 1] inference in overlapping cosine-feathered tiles.

    Each tile is reflect-padded to a multiple of `align_multiple` when required by the model,
    cropped back to its valid region, and blended seamlessly with raised-cosine weights so
    tile seams and boundary darkening cannot occur.
    """
    if image_float_rgb.ndim != 3 or image_float_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {image_float_rgb.shape}")

    h, w = image_float_rgb.shape[:2]
    eff_tile = max(64, int(tile_size))
    eff_overlap = max(0, min(int(overlap), eff_tile // 3))
    align = max(1, int(align_multiple))

    ys = _axis_starts(h, eff_tile, eff_overlap)
    xs = _axis_starts(w, eff_tile, eff_overlap)

    accum = np.zeros((h, w, 3), dtype=np.float32)
    weight_sum = np.zeros((h, w, 1), dtype=np.float32)

    for yi, y0 in enumerate(ys):
        y1 = min(h, y0 + eff_tile)
        th = y1 - y0
        for xi, x0 in enumerate(xs):
            x1 = min(w, x0 + eff_tile)
            tw = x1 - x0
            patch = np.ascontiguousarray(image_float_rgb[y0:y1, x0:x1], dtype=np.float32)

            pad_h = (align - (th % align)) % align
            pad_w = (align - (tw % align)) % align
            if pad_h > 0 or pad_w > 0:
                padded = cv2.copyMakeBorder(
                    patch, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_REFLECT_101
                )
            else:
                padded = patch

            pred = np.asarray(tile_fn(padded), dtype=np.float32)
            if pred.shape[:2] != padded.shape[:2]:
                pred = cv2.resize(
                    pred,
                    (padded.shape[1], padded.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            pred_valid = pred[:th, :tw]

            window = make_cosine_blend_window(
                th,
                tw,
                eff_overlap,
                has_top=yi > 0,
                has_bottom=yi < len(ys) - 1,
                has_left=xi > 0,
                has_right=xi < len(xs) - 1,
            )[..., None]

            accum[y0:y1, x0:x1] += pred_valid * window
            weight_sum[y0:y1, x0:x1] += window

    # Both buffers are local and contiguous. Reuse them instead of allocating two
    # more full-size float RGB photos at the point of maximum memory pressure.
    np.maximum(weight_sum, 1e-6, out=weight_sum)
    np.divide(accum, weight_sum, out=accum)
    return np.clip(accum, 0.0, 1.0, out=accum)
