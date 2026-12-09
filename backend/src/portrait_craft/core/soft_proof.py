"""ICC Soft Proofing & Out-of-Gamut fluorescent warning utilities.

Provides exact linear-RGB 3x3 chromaticity transforms between Display P3,
Adobe RGB (1998), and sRGB so soft proofing and gamut-clipping warnings match
between backend export verification and the desktop viewport.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.precision import (
    _DISPLAY_P3_TO_SRGB_MAT,
    _SRGB_TO_ADOBE_RGB_MAT,
    _SRGB_TO_DISPLAY_P3_MAT,
    _linear_to_srgb,
    _srgb_to_linear,
)

SoftProofTarget = Literal["srgb", "display_p3", "adobe_rgb"]
FloatRGB = NDArray[np.float32]

# Exact inverse of _SRGB_TO_ADOBE_RGB_MAT (D65 linear Adobe RGB -> linear sRGB).
_ADOBE_RGB_TO_SRGB_MAT = np.array(
    [
        [1.398355, -0.398355, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -0.042929, 1.042929],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True, slots=True)
class SoftProofEvaluation:
    """Soft-proofed RGB result and out-of-gamut statistics."""

    proofed_rgb: FloatRGB
    gamut_mask: NDArray[np.bool_]
    out_of_gamut_pixels: int
    total_pixels: int
    out_of_gamut_pct: float


def _to_linear(rgb: FloatRGB, space: SoftProofTarget) -> FloatRGB:
    arr = np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)
    if space == "adobe_rgb":
        return np.power(arr, 563.0 / 256.0).astype(np.float32)
    return _srgb_to_linear(arr).astype(np.float32)


def _from_linear(linear: FloatRGB, space: SoftProofTarget) -> FloatRGB:
    clipped = np.clip(linear, 0.0, 1.0)
    if space == "adobe_rgb":
        return np.power(clipped, 256.0 / 563.0).astype(np.float32)
    return _linear_to_srgb(clipped).astype(np.float32)


def _linear_matrix(source_space: SoftProofTarget, target_space: SoftProofTarget) -> NDArray[np.float32]:
    if source_space == target_space:
        return np.eye(3, dtype=np.float32)
    to_srgb = {
        "srgb": np.eye(3, dtype=np.float32),
        "display_p3": _DISPLAY_P3_TO_SRGB_MAT,
        "adobe_rgb": _ADOBE_RGB_TO_SRGB_MAT,
    }[source_space]
    from_srgb = {
        "srgb": np.eye(3, dtype=np.float32),
        "display_p3": _SRGB_TO_DISPLAY_P3_MAT,
        "adobe_rgb": _SRGB_TO_ADOBE_RGB_MAT,
    }[target_space]
    return (from_srgb @ to_srgb).astype(np.float32)


def evaluate_soft_proof(
    rgb: FloatRGB,
    *,
    target_space: SoftProofTarget = "srgb",
    source_space: SoftProofTarget = "display_p3",
    gamut_tolerance: float = 0.008,
    srgb_boundary_warning: bool = True,
) -> SoftProofEvaluation:
    """Simulate rendering `rgb` from `source_space` into `target_space` and flag out-of-gamut pixels.

    When `source_space` is wider than `target_space` (e.g. Display P3 -> sRGB), any pixel
    whose converted linear channels fall outside `[0, 1]` beyond `gamut_tolerance` is
    flagged as out-of-gamut and clamped during proof simulation.

    When both `source_space` and `target_space` are `srgb` and `srgb_boundary_warning=True`,
    pixels sitting right against the sRGB gamut hull (extremely high chromatic saturation
    near channel clipping such as vivid crimson lips or neon signage) are flagged as
    gamut-limit warnings so photographers proofing on an sRGB preview immediately spot
    colors likely to clip or lose gradation in web/print delivery.
    """
    src = np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)
    linear_src = _to_linear(src, source_space)

    if source_space != target_space:
        fwd = _linear_matrix(source_space, target_space)
        inv = _linear_matrix(target_space, source_space)
        target_linear = np.tensordot(linear_src, fwd.T, axes=1)
        out_mask = (
            (target_linear < -gamut_tolerance).any(axis=-1)
            | (target_linear > 1.0 + gamut_tolerance).any(axis=-1)
        )
        clamped_target = np.clip(target_linear, 0.0, 1.0)
        # Map back into source/display linear space to visualize gamut compression.
        proof_linear = np.clip(np.tensordot(clamped_target, inv.T, axes=1), 0.0, 1.0)
        proofed_rgb = _from_linear(proof_linear, source_space)
    else:
        proofed_rgb = src.copy()
        if target_space == "srgb" and srgb_boundary_warning:
            cmax = src.max(axis=-1)
            cmin = src.min(axis=-1)
            chroma = cmax - cmin
            sat = np.where(cmax > 1e-4, chroma / np.maximum(cmax, 1e-4), 0.0)
            # Flag vivid colors pinned on the sRGB gamut boundary (very high chroma & saturation).
            out_mask = (chroma >= 0.72) & (sat >= 0.84) & (cmax >= 0.78)
        else:
            out_mask = np.zeros(src.shape[:2], dtype=np.bool_)

    total = int(out_mask.size)
    oog_count = int(out_mask.sum())
    pct = round((oog_count / total) * 100.0, 3) if total > 0 else 0.0
    return SoftProofEvaluation(
        proofed_rgb=proofed_rgb.astype(np.float32),
        gamut_mask=out_mask,
        out_of_gamut_pixels=oog_count,
        total_pixels=total,
        out_of_gamut_pct=pct,
    )


def render_soft_proof_overlay(
    rgb: FloatRGB,
    *,
    target_space: SoftProofTarget = "srgb",
    source_space: SoftProofTarget = "display_p3",
    warn_gamut: bool = True,
    warning_color: tuple[float, float, float] = (0.04, 0.96, 0.84),
    warning_alpha: float = 0.72,
) -> tuple[FloatRGB, SoftProofEvaluation]:
    """Produce a soft-proofed image optionally blended with fluorescent out-of-gamut overlay."""
    evaluation = evaluate_soft_proof(
        rgb,
        target_space=target_space,
        source_space=source_space,
    )
    out = evaluation.proofed_rgb.copy()
    if warn_gamut and evaluation.out_of_gamut_pixels > 0:
        color = np.asarray(warning_color, dtype=np.float32).reshape(1, 1, 3)
        alpha = float(np.clip(warning_alpha, 0.0, 1.0))
        mask_f = evaluation.gamut_mask[:, :, None].astype(np.float32) * alpha
        out = out * (1.0 - mask_f) + color * mask_f
    return np.clip(out, 0.0, 1.0).astype(np.float32), evaluation
