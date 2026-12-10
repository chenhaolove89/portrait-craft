"""Vectorized CIEDE2000 color difference and standard 24-patch ColorChecker benchmark."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

# Standard X-Rite / Macbeth 24-patch ColorChecker sRGB reference values in [0, 1]
COLORCHECKER_24_SRGB: NDArray[np.float32] = np.asarray(
    [
        [115, 82, 68],     # 1 Dark Skin
        [194, 150, 130],   # 2 Light Skin
        [98, 122, 157],    # 3 Blue Sky
        [87, 108, 67],     # 4 Foliage
        [133, 128, 177],   # 5 Blue Flower
        [103, 189, 170],   # 6 Bluish Green
        [214, 126, 44],    # 7 Orange
        [80, 91, 166],     # 8 Purplish Blue
        [193, 90, 99],     # 9 Moderate Red
        [94, 60, 108],     # 10 Purple
        [157, 188, 64],    # 11 Yellow Green
        [224, 163, 46],    # 12 Orange Yellow
        [56, 61, 150],     # 13 Blue
        [70, 148, 73],     # 14 Green
        [175, 54, 60],     # 15 Red
        [231, 199, 31],    # 16 Yellow
        [187, 86, 149],    # 17 Magenta
        [8, 133, 161],     # 18 Cyan
        [243, 243, 242],   # 19 White
        [200, 200, 200],   # 20 Neutral 8
        [160, 160, 160],   # 21 Neutral 6.5
        [122, 122, 121],   # 22 Neutral 5
        [85, 85, 85],      # 23 Neutral 3.5
        [52, 52, 52],      # 24 Black
    ],
    dtype=np.float32,
) / np.float32(255.0)


def srgb_to_lab_array(rgb: NDArray[np.float32]) -> NDArray[np.float64]:
    """Convert an (..., 3) float32 sRGB array in [0, 1] into CIE L*a*b* (float64)."""
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    orig_shape = arr.shape
    flat = arr.reshape(1, -1, 3)
    lab = cv2.cvtColor(flat, cv2.COLOR_RGB2LAB).reshape(orig_shape)
    return lab.astype(np.float64)


def ciede2000_lab(lab1: NDArray[np.float64], lab2: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact vectorized CIEDE2000 (Sharma, Wu, Dalal 2005) color difference."""
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))

    a1_p = (1.0 + g) * a1
    a2_p = (1.0 + g) * a2
    c1_p = np.hypot(a1_p, b1)
    c2_p = np.hypot(a2_p, b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0
    h1_p = np.where((c1_p < 1e-12), 0.0, h1_p)
    h2_p = np.where((c2_p < 1e-12), 0.0, h2_p)

    delta_l_p = l2 - l1
    delta_c_p = c2_p - c1_p

    dh = h2_p - h1_p
    prod_zero = (c1_p * c2_p) < 1e-12
    delta_h_p = np.where(
        prod_zero,
        0.0,
        np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0)),
    )
    delta_H_p = 2.0 * np.sqrt(np.maximum(0.0, c1_p * c2_p)) * np.sin(np.radians(0.5 * delta_h_p))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1_p + c2_p)

    h_sum = h1_p + h2_p
    h_diff_abs = np.abs(h1_p - h2_p)
    h_bar_p = np.where(
        prod_zero,
        h_sum,
        np.where(
            h_diff_abs <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    delta_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))
    l_minus_50_sq = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_minus_50_sq) / np.sqrt(20.0 + l_minus_50_sq)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -np.sin(np.radians(2.0 * delta_theta)) * r_c

    term_l = delta_l_p / s_l
    term_c = delta_c_p / s_c
    term_h = delta_H_p / s_h
    de2 = term_l**2 + term_c**2 + term_h**2 + r_t * term_c * term_h
    return np.sqrt(np.maximum(0.0, de2))


def ciede2000_srgb(rgb1: NDArray[np.float32], rgb2: NDArray[np.float32]) -> NDArray[np.float64]:
    """Compute CIEDE2000 between two sRGB float32 arrays in [0, 1]."""
    return ciede2000_lab(srgb_to_lab_array(rgb1), srgb_to_lab_array(rgb2))


def r2_score_rgb(target: NDArray[np.float32], predicted: NDArray[np.float32]) -> float:
    """Compute coefficient of determination R^2 across RGB samples."""
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    y_hat = np.asarray(predicted, dtype=np.float64).reshape(-1)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    if ss_tot <= 1e-12:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return float(max(-1.0, min(1.0, 1.0 - ss_res / ss_tot)))
