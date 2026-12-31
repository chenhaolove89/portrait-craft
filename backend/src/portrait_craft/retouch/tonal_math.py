"""Color-space conversion and feathered tonal weights."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage

# Exact IEC 61966-2-1 sRGB <-> CIE Lab (D65) matrices matching OpenCV's D65 primaries
# without OpenCV COLOR_RGB2LAB's internal 512-entry (9-bit) LUT quantization.
_RGB_TO_XYZ_D65_NORM = np.array(
    [
        [0.412453 / 0.950456, 0.357580 / 0.950456, 0.180423 / 0.950456],
        [0.212671, 0.715160, 0.072169],
        [0.019334 / 1.088754, 0.119193 / 1.088754, 0.950227 / 1.088754],
    ],
    dtype=np.float32,
)
_XYZ_D65_NORM_TO_RGB = np.linalg.inv(_RGB_TO_XYZ_D65_NORM.astype(np.float64)).astype(np.float32)
_F_TO_LAB_MAT = np.array(
    [
        [0.0, 116.0, 0.0, -16.0],
        [500.0, -500.0, 0.0, 0.0],
        [0.0, 200.0, -200.0, 0.0],
    ],
    dtype=np.float32,
)
_LAB_TO_F_MAT = np.array(
    [
        [1.0 / 116.0, 1.0 / 500.0, 0.0, 16.0 / 116.0],
        [1.0 / 116.0, 0.0, 0.0, 16.0 / 116.0],
        [1.0 / 116.0, 0.0, -1.0 / 200.0, 16.0 / 116.0],
    ],
    dtype=np.float32,
)
_LAB_DELTA = np.float32(6.0 / 29.0)
_LAB_EPS = np.float32((6.0 / 29.0) ** 3)
_LAB_KAPPA_FWD = np.float32(1.0 / (3.0 * (6.0 / 29.0) ** 2))
_LAB_KAPPA_INV = np.float32(3.0 * (6.0 / 29.0) ** 2)
_LAB_OFFSET = np.float32(4.0 / 29.0)
_SRGB_TO_LIN_THRESH = np.float32(0.04045)
_LIN_TO_SRGB_THRESH = np.float32(0.04045 / 12.92)
_LAB_TILE_ROWS = 128


def smoothstep(values: NDArray[np.float32], lower: float, upper: float) -> NDArray[np.float32]:
    arr = np.asarray(values, dtype=np.float32)
    inv = np.float32(1.0 / (upper - lower))
    w = np.subtract(arr, np.float32(lower))
    w *= inv
    np.clip(w, np.float32(0.0), np.float32(1.0), out=w)
    poly = np.multiply(w, np.float32(-2.0))
    poly += np.float32(3.0)
    w *= w
    w *= poly
    return w


def rgb_to_lab(image: RGBImage) -> NDArray[np.float32]:
    return rgb_to_lab_float(image.astype(np.float32) * np.float32(1.0 / 255.0))


def lab_to_rgb(image: NDArray[np.float32], *, highlight_rolloff: float = 0.0) -> RGBImage:
    out = lab_to_rgb_float(image, highlight_rolloff=highlight_rolloff)
    out *= np.float32(255.0)
    np.rint(out, out=out)
    return out.astype(np.uint8)


def _transform_triplets(
    tile: NDArray[np.float32], matrix: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Use the same matrix rounding at the ends of strips and native crops."""
    # OpenCV switches from SIMD to scalar operations for the last few
    # pixels. Recompute just the tail with trailing padding, without copying
    # an entire image or changing OpenCV's process-wide optimisation flags.
    values = np.ascontiguousarray(tile)
    pixels = values.reshape(-1, 3)
    count = min(len(pixels), 64)
    padded = np.zeros((1, 128, 3), dtype=np.float32)
    padded[0, :count] = pixels[-count:]
    tail = cv2.transform(padded, matrix)[0, :count]
    if count == len(pixels):
        return tail.reshape(tile.shape)
    result = cv2.transform(values, matrix)
    result.reshape(-1, 3)[-count:] = tail
    return result


def rgb_to_lab_float(image: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert float32 sRGB [0, 1] to exact CIE Lab (D65) preserving full 16-bit precision."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return np.empty_like(image, dtype=np.float32)
    out = np.empty((h, w, 3), dtype=np.float32)
    for y0 in range(0, h, _LAB_TILE_ROWS):
        y1 = min(h, y0 + _LAB_TILE_ROWS)
        # ascontiguousarray may share a caller's full-precision source.
        c = np.clip(np.asarray(image[y0:y1], dtype=np.float32), np.float32(0.0), np.float32(1.0))
        lin = cv2.pow((c + np.float32(0.055)) * np.float32(1.0 / 1.055), 2.4)
        low = c <= _SRGB_TO_LIN_THRESH
        if np.any(low):
            lin[low] = c[low] * np.float32(1.0 / 12.92)
        xyz = _transform_triplets(lin, _RGB_TO_XYZ_D65_NORM)
        np.maximum(xyz, np.float32(0.0), out=xyz)
        f = cv2.pow(xyz, 1.0 / 3.0)
        low_x = xyz <= _LAB_EPS
        if np.any(low_x):
            f[low_x] = xyz[low_x] * _LAB_KAPPA_FWD + _LAB_OFFSET
        out[y0:y1] = _transform_triplets(f, _F_TO_LAB_MAT)
    return out


def _compress_highlights(
    linear: NDArray[np.float32], luminance: NDArray[np.float32], strength: float,
) -> None:
    """Roll off out-of-gamut colours after an exposure lift, keeping the neutral axis."""
    peak = np.maximum(np.maximum(linear[..., 0], linear[..., 1]), linear[..., 2])
    # Start below the display boundary, but never touch an in-gamut grey.
    span = np.clip((1.0 - luminance) * 0.65, 0.0, 0.18)
    excess = np.maximum(peak - (1.0 - span), 0.0)
    if not np.any(excess):
        return
    compressed = excess * span / np.sqrt(span * span + excess * excess + 1e-12)
    loss = (excess - compressed) * np.float32(strength)
    # Split the correction between reducing brightness and reducing chroma.
    # Both operations retain the hue of the linear RGB difference vector.
    white = 0.5 * loss / np.maximum(peak - luminance, 1e-6)
    scale = 1.0 - white - 0.5 * loss / np.maximum(peak, 1e-6)
    linear *= scale[..., None]
    linear += (white * luminance)[..., None]


def _compress_chroma(
    linear: NDArray[np.float32], luminance: NDArray[np.float32], knee: NDArray[np.float32],
) -> None:
    """Fit RGB around the equal-luminance grey before individual channels clip."""
    y = np.clip(luminance, 0.0, 1.0)
    low = np.minimum(np.minimum(linear[..., 0], linear[..., 1]), linear[..., 2])
    high = np.maximum(np.maximum(linear[..., 0], linear[..., 1]), linear[..., 2])
    # Fraction of the distance to the first RGB cube boundary along this hue.
    pressure = np.maximum((y - low) / np.maximum(y, 1e-7), (high - y) / np.maximum(1.0 - y, 1e-7))
    over = np.maximum(pressure - (1.0 - knee), 0.0)
    if not np.any(over):
        return
    loss = over * over / np.maximum(over + knee, 1e-7)
    loss /= np.maximum(pressure, 1e-7)
    linear *= (1.0 - loss)[..., None]
    linear += (loss * y)[..., None]


def _linear_lab_tile(tile: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    f = _transform_triplets(tile, _LAB_TO_F_MAT)
    xyz = f * f * f
    low_f = f <= _LAB_DELTA
    if np.any(low_f):
        xyz[low_f] = (f[low_f] - _LAB_OFFSET) * _LAB_KAPPA_INV
    return _transform_triplets(xyz, _XYZ_D65_NORM_TO_RGB), xyz[..., 1]


def _in_gamut(linear: NDArray[np.float32]) -> NDArray[np.bool_]:
    # Leave a small tolerance for rounding in the inverse D65 transform.
    return cv2.inRange(linear, (-2e-6,) * 3, (1.000002,) * 3) != 0


def _fit_lightness(
    lab: NDArray[np.float32], original: NDArray[np.float32],
    linear: NDArray[np.float32], y: NDArray[np.float32],
) -> None:
    """Move L* toward the requested tone while preserving existing a* and b*."""
    outside = ~_in_gamut(linear)
    if not np.any(outside):
        return
    # The origin is the lightness of an already displayable colour.
    # Search only the saturated samples and keep the nearest valid L*.
    # A second branch based on the inverse-transform roundoff here would
    # cause adjacent colours to switch abruptly from blue to black.
    trial = lab[outside].reshape(1, -1, 3)
    end = trial[..., 0].copy()
    start = original[outside].reshape(1, -1)
    for _ in range(15):
        mid = (start + end) * 0.5
        trial[..., 0] = mid
        inside = _in_gamut(_linear_lab_tile(trial)[0])
        start = np.where(inside, mid, start)
        end = np.where(inside, end, mid)
    trial[..., 0] = start
    fitted, light = _linear_lab_tile(trial)
    linear[outside] = fitted[0]
    y[outside] = light[0]


def lab_to_rgb_float(
    image: NDArray[np.float32], *, highlight_rolloff: float = 0.0,
    chroma_knee: NDArray[np.float32] | None = None,
    lightness_origin: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Convert float32 CIE Lab (D65) to exact sRGB [0, 1] preserving full 16-bit precision."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return np.empty_like(image, dtype=np.float32)
    out = np.empty((h, w, 3), dtype=np.float32)
    for y0 in range(0, h, _LAB_TILE_ROWS):
        y1 = min(h, y0 + _LAB_TILE_ROWS)
        tile = np.ascontiguousarray(image[y0:y1], dtype=np.float32)
        lin, light = _linear_lab_tile(tile)
        if lightness_origin is not None:
            _fit_lightness(tile, lightness_origin[y0:y1], lin, light)
        if highlight_rolloff > 0:
            _compress_highlights(lin, light, highlight_rolloff)
        if chroma_knee is not None:
            _compress_chroma(lin, light, chroma_knee[y0:y1])
        np.clip(lin, np.float32(0.0), np.float32(1.0), out=lin)
        srgb = cv2.pow(lin, 1.0 / 2.4)
        srgb *= np.float32(1.055)
        srgb -= np.float32(0.055)
        low_l = lin <= _LIN_TO_SRGB_THRESH
        if np.any(low_l):
            srgb[low_l] = lin[low_l] * np.float32(12.92)
        np.clip(srgb, np.float32(0.0), np.float32(1.0), out=srgb)
        out[y0:y1] = srgb
    return out
