"""Camera-specific linear RAW color science profiles (matrix calibration + filmic base curve).

Eliminates the flat/muddy/greenish "LibRaw default linear" look on first open by applying
brand-calibrated, neutral-gray-preserving 3x3 linear matrices and C1-continuous luminance-ratio
filmic tone curves modeled after Adobe Camera Portrait / vendor picture styles:
- Sony Alpha / ZV (.ARW): neutralizes LibRaw yellow-green skin cast, clean rosy highlights
- Canon EOS (.CR2 / .CR3): warm luminous portrait skin & smooth shoulder roll-off
- Nikon Z / D (.NEF / .NRW): cleans shadow olive-yellow cast, crisp micro-contrast
- Fujifilm X / GFX (.RAF): Pro Neg Hi / Classic Portrait soft highlight compression & refined blues
- Panasonic Lumix / Leica / OM / Generic: balanced commercial studio portrait baseline.

Every calibration matrix is strictly row-normalized to sum to 1.0000 so achromatic grays
(R == G == B) remain 100% invariant with zero white-balance shift.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

CameraProfileMode = Literal["auto", "dcp_body", "camera_portrait", "camera_standard", "linear_neutral"]


@dataclass(frozen=True, slots=True)
class SensorDcpEntry:
    """Dual-illuminant (D65 6500K & StdA 2856K) row-normalized sensor calibration entry."""

    sensor_id: str
    display_name: str
    brand: str
    tokens: tuple[str, ...]
    d65_matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    stda_matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]


@dataclass(frozen=True, slots=True)
class CameraColorProfile:
    """Physically constrained linear-space camera color & base-curve specification."""

    profile_id: str
    display_name: str
    brand: str
    # 3x3 linear sRGB calibration matrix; every row MUST sum to 1.0 (white-point invariant).
    color_matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    # Gentle exposure lift (in stops) compensating LibRaw's conservative no_auto_bright headroom.
    base_exposure_ev: float
    # Filmic toe depth (0..0.15) for clean commercial blacks without crushing shadow detail.
    toe_strength: float
    # Filmic S-curve contrast strength (0..0.30) around linear mid-gray 0.18.
    mid_contrast: float
    # Shoulder threshold (linear) above which highlights roll off smoothly toward 1.0.
    shoulder_threshold: float
    # Gentle highlight desaturation (0..0.35) preventing orange/yellow highlight clipping on skin.
    highlight_desat: float
    # Subtle linear vibrance lift (0..0.15) with skin-hue protection.
    vibrance_lift: float


# All matrices below have exact row sums == 1.0000 to preserve neutral gray & camera WB.
CAMERA_PROFILES: dict[str, CameraColorProfile] = {
    "sony_portrait": CameraColorProfile(
        profile_id="sony_portrait",
        display_name="Sony Alpha Portrait",
        brand="sony",
        # Counter LibRaw Sony yellow-green skin bias: lift warm-red clarity, tame green-into-red bleed.
        color_matrix=(
            (1.045, -0.055, 0.010),
            (-0.018, 1.012, 0.006),
            (-0.008, -0.022, 1.030),
        ),
        base_exposure_ev=0.22,
        toe_strength=0.032,
        mid_contrast=0.14,
        shoulder_threshold=0.78,
        highlight_desat=0.22,
        vibrance_lift=0.075,
    ),
    "canon_portrait": CameraColorProfile(
        profile_id="canon_portrait",
        display_name="Canon EOS Portrait",
        brand="canon",
        # Signature luminous rose-peach skin separation and clean cyan-sky blues.
        color_matrix=(
            (1.038, -0.044, 0.006),
            (-0.012, 1.006, 0.006),
            (0.004, -0.020, 1.016),
        ),
        base_exposure_ev=0.20,
        toe_strength=0.028,
        mid_contrast=0.13,
        shoulder_threshold=0.77,
        highlight_desat=0.24,
        vibrance_lift=0.070,
    ),
    "nikon_portrait": CameraColorProfile(
        profile_id="nikon_portrait",
        display_name="Nikon Z Portrait",
        brand="nikon",
        # Clean Nikon olive-yellow midtones into crisp amber-neutral skin with clear shadows.
        color_matrix=(
            (1.035, -0.042, 0.007),
            (-0.014, 1.008, 0.006),
            (-0.006, -0.018, 1.024),
        ),
        base_exposure_ev=0.21,
        toe_strength=0.034,
        mid_contrast=0.15,
        shoulder_threshold=0.78,
        highlight_desat=0.20,
        vibrance_lift=0.065,
    ),
    "fujifilm_portrait": CameraColorProfile(
        profile_id="fujifilm_portrait",
        display_name="Fujifilm Pro Portrait",
        brand="fujifilm",
        # Soft Pro Neg Hi skin roll-off with refined classic blue-teal shadows.
        color_matrix=(
            (1.028, -0.034, 0.006),
            (-0.008, 1.004, 0.004),
            (-0.012, 0.004, 1.008),
        ),
        base_exposure_ev=0.18,
        toe_strength=0.026,
        mid_contrast=0.12,
        shoulder_threshold=0.76,
        highlight_desat=0.26,
        vibrance_lift=0.060,
    ),
    "panasonic_leica_portrait": CameraColorProfile(
        profile_id="panasonic_leica_portrait",
        display_name="Lumix / Leica Portrait",
        brand="panasonic",
        color_matrix=(
            (1.032, -0.038, 0.006),
            (-0.010, 1.006, 0.004),
            (-0.005, -0.015, 1.020),
        ),
        base_exposure_ev=0.19,
        toe_strength=0.030,
        mid_contrast=0.14,
        shoulder_threshold=0.78,
        highlight_desat=0.21,
        vibrance_lift=0.065,
    ),
    "generic_portrait": CameraColorProfile(
        profile_id="generic_portrait",
        display_name="Portrait Craft Standard Portrait",
        brand="generic",
        color_matrix=(
            (1.025, -0.030, 0.005),
            (-0.008, 1.005, 0.003),
            (-0.004, -0.012, 1.016),
        ),
        base_exposure_ev=0.18,
        toe_strength=0.028,
        mid_contrast=0.13,
        shoulder_threshold=0.78,
        highlight_desat=0.20,
        vibrance_lift=0.060,
    ),
    "camera_standard": CameraColorProfile(
        profile_id="camera_standard",
        display_name="Camera Standard Balanced",
        brand="generic",
        color_matrix=(
            (1.012, -0.014, 0.002),
            (-0.004, 1.003, 0.001),
            (-0.002, -0.006, 1.008),
        ),
        base_exposure_ev=0.14,
        toe_strength=0.022,
        mid_contrast=0.10,
        shoulder_threshold=0.80,
        highlight_desat=0.14,
        vibrance_lift=0.035,
    ),
}

_EXT_TO_BRAND: dict[str, str] = {
    ".arw": "sony",
    ".srf": "sony",
    ".sr2": "sony",
    ".cr2": "canon",
    ".cr3": "canon",
    ".crw": "canon",
    ".nef": "nikon",
    ".nrw": "nikon",
    ".raf": "fujifilm",
    ".rw2": "panasonic",
    ".rwl": "panasonic",
    ".orf": "panasonic",
}

_BRAND_TO_PROFILE_ID: dict[str, str] = {
    "sony": "sony_portrait",
    "canon": "canon_portrait",
    "nikon": "nikon_portrait",
    "fujifilm": "fujifilm_portrait",
    "panasonic": "panasonic_leica_portrait",
    "leica": "panasonic_leica_portrait",
    "olympus": "panasonic_leica_portrait",
    "om": "panasonic_leica_portrait",
    "hasselblad": "hasselblad_medium_format",
}

CAMERA_PROFILES["hasselblad_medium_format"] = CameraColorProfile(
    profile_id="hasselblad_medium_format",
    display_name="Hasselblad HNCS Medium Format",
    brand="hasselblad",
    color_matrix=(
        (1.030, -0.036, 0.006),
        (-0.009, 1.005, 0.004),
        (-0.006, -0.012, 1.018),
    ),
    base_exposure_ev=0.17,
    toe_strength=0.024,
    mid_contrast=0.12,
    shoulder_threshold=0.75,
    highlight_desat=0.25,
    vibrance_lift=0.055,
)

_EXT_TO_BRAND[".3fr"] = "hasselblad"
_EXT_TO_BRAND[".fff"] = "hasselblad"

# Body-specific dual-illuminant DCP sensor calibration database (D65 6500K & StdA 2856K).
# Every row in both d65_matrix and stda_matrix sums strictly to 1.0000 (white-point invariant).
SENSOR_DCP_CATALOG: tuple[SensorDcpEntry, ...] = (
    # Sony Alpha Full-Frame & APS-C
    SensorDcpEntry("sony_ilce_7m4", "Sony Alpha 7 IV (DCP Dual)", "sony", ("ilce-7m4", "a7 iv", "a7m4"),
                   ((1.048, -0.058, 0.010), (-0.019, 1.013, 0.006), (-0.008, -0.024, 1.032)),
                   ((1.032, -0.044, 0.012), (-0.014, 1.008, 0.006), (-0.012, -0.028, 1.040))),
    SensorDcpEntry("sony_ilce_7rm5", "Sony Alpha 7R V (DCP Dual)", "sony", ("ilce-7rm5", "a7r v", "a7rv"),
                   ((1.044, -0.053, 0.009), (-0.016, 1.011, 0.005), (-0.007, -0.021, 1.028)),
                   ((1.030, -0.041, 0.011), (-0.012, 1.007, 0.005), (-0.010, -0.026, 1.036))),
    SensorDcpEntry("sony_ilce_7rm4", "Sony Alpha 7R IV (DCP Dual)", "sony", ("ilce-7rm4", "a7r iv"),
                   ((1.046, -0.056, 0.010), (-0.018, 1.012, 0.006), (-0.009, -0.022, 1.031)),
                   ((1.031, -0.043, 0.012), (-0.013, 1.008, 0.005), (-0.011, -0.027, 1.038))),
    SensorDcpEntry("sony_ilce_7m3", "Sony Alpha 7 III (DCP Dual)", "sony", ("ilce-7m3", "a7 iii", "a7m3"),
                   ((1.052, -0.062, 0.010), (-0.022, 1.015, 0.007), (-0.010, -0.025, 1.035)),
                   ((1.036, -0.048, 0.012), (-0.016, 1.010, 0.006), (-0.013, -0.030, 1.043))),
    SensorDcpEntry("sony_ilce_7c2", "Sony Alpha 7C II / 7CR (DCP Dual)", "sony", ("ilce-7cm2", "ilce-7cr", "a7c ii"),
                   ((1.045, -0.054, 0.009), (-0.017, 1.011, 0.006), (-0.008, -0.022, 1.030)),
                   ((1.031, -0.042, 0.011), (-0.013, 1.007, 0.006), (-0.011, -0.027, 1.038))),
    SensorDcpEntry("sony_ilce_1", "Sony Alpha 1 / A9 III (DCP Dual)", "sony", ("ilce-1", "ilce-9m3"),
                   ((1.042, -0.050, 0.008), (-0.015, 1.010, 0.005), (-0.006, -0.020, 1.026)),
                   ((1.028, -0.038, 0.010), (-0.011, 1.006, 0.005), (-0.009, -0.025, 1.034))),
    SensorDcpEntry("sony_ilce_6700", "Sony A6700 / ZV-E10 II (DCP Dual)", "sony", ("ilce-6700", "zv-e10m2", "zv-e10"),
                   ((1.046, -0.055, 0.009), (-0.018, 1.012, 0.006), (-0.008, -0.022, 1.030)),
                   ((1.032, -0.043, 0.011), (-0.014, 1.008, 0.006), (-0.011, -0.027, 1.038))),
    # Canon EOS R & 5D Series
    SensorDcpEntry("canon_eos_r5", "Canon EOS R5 / R5 Mark II (DCP Dual)", "canon", ("eos r5", "eos r5m2"),
                   ((1.040, -0.046, 0.006), (-0.013, 1.007, 0.006), (0.004, -0.021, 1.017)),
                   ((1.026, -0.034, 0.008), (-0.009, 1.004, 0.005), (0.002, -0.025, 1.023))),
    SensorDcpEntry("canon_eos_r6", "Canon EOS R6 / R6 Mark II (DCP Dual)", "canon", ("eos r6", "eos r6m2"),
                   ((1.038, -0.044, 0.006), (-0.012, 1.006, 0.006), (0.004, -0.020, 1.016)),
                   ((1.025, -0.033, 0.008), (-0.008, 1.003, 0.005), (0.002, -0.024, 1.022))),
    SensorDcpEntry("canon_eos_r8", "Canon EOS R8 / R3 / R1 (DCP Dual)", "canon", ("eos r8", "eos r3", "eos r1"),
                   ((1.037, -0.043, 0.006), (-0.011, 1.006, 0.005), (0.004, -0.019, 1.015)),
                   ((1.024, -0.032, 0.008), (-0.008, 1.003, 0.005), (0.002, -0.023, 1.021))),
    SensorDcpEntry("canon_eos_5d4", "Canon EOS 5D Mark IV (DCP Dual)", "canon", ("5d mark iv", "5d4"),
                   ((1.042, -0.048, 0.006), (-0.014, 1.008, 0.006), (0.005, -0.022, 1.017)),
                   ((1.028, -0.036, 0.008), (-0.010, 1.005, 0.005), (0.003, -0.026, 1.023))),
    # Nikon Z & D Series
    SensorDcpEntry("nikon_z8_z9", "Nikon Z 8 / Z 9 (DCP Dual)", "nikon", ("nikon z 8", "nikon z 9", "z8", "z9"),
                   ((1.036, -0.043, 0.007), (-0.014, 1.008, 0.006), (-0.006, -0.019, 1.025)),
                   ((1.024, -0.033, 0.009), (-0.010, 1.005, 0.005), (-0.009, -0.023, 1.032))),
    SensorDcpEntry("nikon_z6_z7", "Nikon Z 6III / Z 6II / Z 7II / Zf (DCP Dual)", "nikon", ("nikon z 6", "nikon z 7", "nikon z f", "z 6iii", "z 6ii", "z 7ii", "z6iii", "z6ii", "z7ii", "z6", "z7", "zf"),
                   ((1.035, -0.042, 0.007), (-0.013, 1.008, 0.005), (-0.006, -0.018, 1.024)),
                   ((1.023, -0.032, 0.009), (-0.009, 1.005, 0.004), (-0.008, -0.022, 1.030))),
    SensorDcpEntry("nikon_d850", "Nikon D850 / D780 (DCP Dual)", "nikon", ("d850", "d780"),
                   ((1.038, -0.045, 0.007), (-0.015, 1.009, 0.006), (-0.007, -0.019, 1.026)),
                   ((1.025, -0.034, 0.009), (-0.011, 1.006, 0.005), (-0.009, -0.024, 1.033))),
    # Fujifilm GFX Medium Format & X-Trans V
    SensorDcpEntry("fujifilm_gfx100", "Fujifilm GFX 100 II / 100S / 50S II (DCP Dual)", "fujifilm", ("gfx100", "gfx100s", "gfx 100", "gfx 100s", "gfx 50s", "gfx50s"),
                   ((1.031, -0.037, 0.006), (-0.009, 1.005, 0.004), (-0.011, 0.003, 1.008)),
                   ((1.020, -0.028, 0.008), (-0.006, 1.003, 0.003), (-0.014, 0.001, 1.013))),
    SensorDcpEntry("fujifilm_xtrans5", "Fujifilm X-T5 / X-H2 / X100VI (DCP Dual)", "fujifilm", ("x-t5", "x-h2", "x100vi", "x-s20"),
                   ((1.028, -0.034, 0.006), (-0.008, 1.004, 0.004), (-0.012, 0.004, 1.008)),
                   ((1.018, -0.026, 0.008), (-0.005, 1.002, 0.003), (-0.015, 0.002, 1.013))),
    # Hasselblad / Leica / Lumix
    SensorDcpEntry("hasselblad_x2d", "Hasselblad X2D 100C / 907X (HNCS DCP Dual)", "hasselblad", ("x2d", "x1d", "907x"),
                   ((1.030, -0.036, 0.006), (-0.009, 1.005, 0.004), (-0.006, -0.012, 1.018)),
                   ((1.020, -0.028, 0.008), (-0.006, 1.003, 0.003), (-0.008, -0.016, 1.024))),
    SensorDcpEntry("leica_q3_sl3", "Leica Q3 / SL3 / M11 (DCP Dual)", "panasonic", ("leica q3", "leica sl", "leica m11"),
                   ((1.033, -0.039, 0.006), (-0.011, 1.007, 0.004), (-0.005, -0.016, 1.021)),
                   ((1.022, -0.030, 0.008), (-0.008, 1.005, 0.003), (-0.007, -0.020, 1.027))),
    SensorDcpEntry("lumix_s5m2", "Panasonic Lumix S5 II / S9 (DCP Dual)", "panasonic", ("dc-s5m2", "dc-s9", "s5 ii"),
                   ((1.032, -0.038, 0.006), (-0.010, 1.006, 0.004), (-0.005, -0.015, 1.020)),
                   ((1.021, -0.029, 0.008), (-0.007, 1.004, 0.003), (-0.007, -0.019, 1.026))),
)


def _sensor_token_matches(tok: str, combined: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", combined))


def match_sensor_dcp_entry(make: str | None = None, model: str | None = None) -> SensorDcpEntry | None:
    """Match an exact camera body from SENSOR_DCP_CATALOG using EXIF Make & Model."""
    combined = f"{make or ''} {model or ''}".strip().lower()
    if not combined:
        return None
    for entry in SENSOR_DCP_CATALOG:
        if any(_sensor_token_matches(tok, combined) for tok in entry.tokens):
            return entry
    return None


def interpolate_dual_illuminant_matrix(
    entry: SensorDcpEntry,
    wb_tungsten_weight: float = 0.0,
) -> NDArray[np.float32]:
    """Interpolate between D65 (0.0) and StdA 2856K (1.0) sensor matrices while preserving row-sum == 1."""
    t = float(np.clip(wb_tungsten_weight, 0.0, 1.0))
    m_d65 = np.asarray(entry.d65_matrix, dtype=np.float64)
    m_stda = np.asarray(entry.stda_matrix, dtype=np.float64)
    blended = (1.0 - t) * m_d65 + t * m_stda
    row_sums = blended.sum(axis=1, keepdims=True)
    blended = blended / np.where(np.abs(row_sums) < 1e-8, 1.0, row_sums)
    return blended.astype(np.float32)


def reconstruct_clipped_highlights_linear(
    linear_rgb: NDArray[np.float32],
    *,
    clip_threshold: float = 0.92,
    luminance_weights: tuple[float, float, float] = (0.2126, 0.7152, 0.0722),
) -> NDArray[np.float32]:
    """2-EV linear highlight chromaticity & structure reconstruction for partially clipped RAW channels.

    Eliminates magenta/banana-yellow channel-clipping casts on overexposed wedding dresses, veils & skies
    by propagating unclipped neighbor chromaticity and high-frequency luminance detail from unclipped channels,
    while keeping neutral grays (R == G == B) 100% invariant.
    """
    arr = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        return arr

    max_c = np.max(arr, axis=-1)
    min_c = np.min(arr, axis=-1)
    # Neutral grays (max_c - min_c < 1e-4) or unclipped frames return immediately untouched
    partial_mask = (max_c >= clip_threshold) & (min_c < clip_threshold * 0.95) & ((max_c - min_c) > 1e-3)
    if not np.any(partial_mask):
        return arr

    h, w = arr.shape[:2]
    # Clean unclipped highlight reference band [0.45 * clip .. 0.96 * clip]
    ref_weight = (
        np.clip((max_c - clip_threshold * 0.42) / max(1e-4, clip_threshold * 0.25), 0.0, 1.0)
        * (1.0 - np.clip((max_c - clip_threshold * 0.88) / max(1e-4, clip_threshold * 0.12), 0.0, 1.0))
    ).astype(np.float32)

    if float(ref_weight.max()) < 1e-3:
        return arr

    # Propagate local unclipped chromaticity cheaply at 1/4 scale
    sw, sh = max(4, w // 4), max(4, h // 4)
    small_rgb = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA) if (h >= 16 and w >= 16) else arr
    small_w = cv2.resize(ref_weight, (sw, sh), interpolation=cv2.INTER_AREA) if (h >= 16 and w >= 16) else ref_weight
    sig = max(2.5, min(sw, sh) * 0.06)
    num = cv2.GaussianBlur(small_rgb * small_w[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(small_w, (0, 0), sig)[..., None]
    ref_local = num / np.maximum(den, 1e-4)
    if (sh, sw) != (h, w):
        ref_local = cv2.resize(ref_local, (w, h), interpolation=cv2.INTER_LINEAR)
        den_full = cv2.resize(den[..., 0], (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        den_full = den[..., 0]

    # Estimate true unclipped luminance envelope from whichever channel(s) did NOT saturate
    wr, wg, wb = luminance_weights
    ref_luma = np.maximum(
        wr * ref_local[..., 0] + wg * ref_local[..., 1] + wb * ref_local[..., 2],
        1e-4,
    )
    chroma_ratios = np.clip(ref_local / ref_luma[..., None], 0.35, 2.4)

    # Use minimum (least-saturated) channel ratio to infer true unclipped energy (up to +2.2 EV = ~4.5x)
    min_idx = np.argmin(arr, axis=-1)
    rows_idx, cols_idx = np.indices((h, w))
    min_ref_ratio = np.maximum(chroma_ratios[rows_idx, cols_idx, min_idx], 0.25)
    inferred_luma = np.minimum(min_c / min_ref_ratio, 4.5)
    cur_luma = wr * arr[..., 0] + wg * arr[..., 1] + wb * arr[..., 2]
    target_luma = np.maximum(cur_luma, inferred_luma)
    reconstructed = chroma_ratios * target_luma[..., None]

    # Smooth blend weight over partially clipped pixels with valid neighborhood support
    clip_prog = np.clip((max_c - clip_threshold) / max(1e-4, 1.0 - clip_threshold + 0.08), 0.0, 1.0)
    unclipped_prog = np.clip((clip_threshold * 0.96 - min_c) / max(1e-4, clip_threshold * 0.28), 0.0, 1.0)
    sup_prog = np.clip(den_full * 8.0, 0.0, 1.0)
    blend = (clip_prog * unclipped_prog * sup_prog)[..., None].astype(np.float32)
    return (arr * (1.0 - blend) + np.maximum(arr, reconstructed) * blend).astype(np.float32)


def detect_camera_brand(
    make: str | None = None,
    model: str | None = None,
    raw_path: Path | None = None,
) -> str:
    """Identify canonical camera brand from EXIF Make/Model or RAW file extension."""
    combined = f"{make or ''} {model or ''}".strip().lower()
    if any(tok in combined for tok in ("sony", "ilce", "ilme", "zv-e", "zv-1", "dsc-rx")):
        return "sony"
    if any(tok in combined for tok in ("canon", "eos")):
        return "canon"
    if any(tok in combined for tok in ("nikon", "nikkor")):
        return "nikon"
    if any(tok in combined for tok in ("fuji", "fujifilm", "gfx", "x-t", "x-h", "x-s", "x100")):
        return "fujifilm"
    if any(tok in combined for tok in ("hasselblad", "x2d", "x1d", "907x", "cfv")):
        return "hasselblad"
    if any(tok in combined for tok in ("panasonic", "lumix", "leica", "olympus", "om digital", "om system")):
        return "panasonic"
    if raw_path is not None:
        ext_brand = _EXT_TO_BRAND.get(raw_path.suffix.lower())
        if ext_brand:
            return ext_brand
    return "generic"


def resolve_camera_color_profile(
    mode: CameraProfileMode = "auto",
    *,
    make: str | None = None,
    model: str | None = None,
    raw_path: Path | None = None,
) -> CameraColorProfile | None:
    """Resolve the active CameraColorProfile, or None for pure linear_neutral passthrough."""
    if mode == "linear_neutral":
        return None
    if mode == "camera_standard":
        return CAMERA_PROFILES["camera_standard"]
    brand = detect_camera_brand(make=make, model=model, raw_path=raw_path)
    profile_id = _BRAND_TO_PROFILE_ID.get(brand, "generic_portrait")
    return CAMERA_PROFILES[profile_id]


def list_camera_color_profiles() -> list[str]:
    """Return sorted built-in camera color profile IDs for diagnostics/doctor."""
    return sorted(CAMERA_PROFILES.keys())


def apply_camera_color_profile_linear(
    linear_srgb: NDArray[np.float32],
    profile: CameraColorProfile | None,
    *,
    sensor_dcp: SensorDcpEntry | None = None,
    wb_tungsten_weight: float = 0.0,
) -> NDArray[np.float32]:
    """Apply brand 3x3 calibration + exposure-aware filmic base curve in linear sRGB space.

    Guarantees:
    - Exact achromatic neutrality (R == G == B input produces R == G == B output)
    - Smooth monotonic tone response in [0.0, 1.0] with soft highlight shoulder roll-off
    - Subtle highlight desaturation and skin-protected vibrance for studio-ready RAW first impressions.
    """
    arr = np.maximum(np.asarray(linear_srgb, dtype=np.float32), 0.0)
    if profile is None:
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    # 1. Row-normalized 3x3 linear matrix calibration (body-specific dual-illuminant DCP if matched, else brand).
    if sensor_dcp is not None:
        mat = interpolate_dual_illuminant_matrix(sensor_dcp, wb_tungsten_weight)
    else:
        mat = np.asarray(profile.color_matrix, dtype=np.float32)
    calibrated = np.tensordot(arr, mat.T, axes=1)
    calibrated = np.maximum(calibrated, 0.0)

    # 1b. AgX-inspired symmetric cross-channel inset (exact row-sums == 1.0000 -> neutral grays 100% invariant!)
    # Prevents per-channel hue skew ("notorious six" yellow/magenta clipping) in bright highlights.
    inset_a = np.float32(0.035)
    inset_mat = np.array(
        [
            [1.0 - 2.0 * inset_a, inset_a, inset_a],
            [inset_a, 1.0 - 2.0 * inset_a, inset_a],
            [inset_a, inset_a, 1.0 - 2.0 * inset_a],
        ],
        dtype=np.float32,
    )
    calibrated = np.maximum(np.tensordot(calibrated, inset_mat.T, axes=1), 0.0)

    # 2. Headroom-aware gentle base exposure lift (auto-attenuates on already bright/high-key RAWs).
    luma = (
        0.2126 * calibrated[..., 0]
        + 0.7152 * calibrated[..., 1]
        + 0.0722 * calibrated[..., 2]
    ).astype(np.float32)
    # Sample highlight 98th percentile cheaply via stride to avoid blowing bright backlit RAWs.
    stride_y = max(1, luma.shape[0] // 256)
    stride_x = max(1, luma.shape[1] // 256)
    sample_luma = luma[::stride_y, ::stride_x]
    p98 = float(np.percentile(sample_luma, 98.0)) if sample_luma.size else 0.5
    p50 = float(np.percentile(sample_luma, 50.0)) if sample_luma.size else 0.18
    # Only apply full base exposure lift when highlights have headroom and midtones are not already bright.
    headroom_scale = float(np.clip((0.92 - p98) / 0.35, 0.25, 1.0))
    midtone_scale = float(np.clip((0.42 - p50) / 0.22, 0.20, 1.0))
    effective_ev = profile.base_exposure_ev * min(headroom_scale, midtone_scale)
    if effective_ev > 1e-4:
        gain = float(2.0 ** effective_ev)
        calibrated = calibrated * gain
        luma = luma * gain

    # 3. Luminance-preserving Filmic Base Curve (clean toe + midtone contrast + soft shoulder).
    # Evaluated on luma, then applied as a ratio so hue stays rock-solid across skin highlights.
    x = np.maximum(luma, 0.0)
    # Subtle filmic toe deepening very dark values cleanly without clipping.
    toe = profile.toe_strength
    if toe > 1e-5:
        x_toe = x * (x + 0.025 * (1.0 - toe)) / (x + 0.025 + 1e-6)
        x = (1.0 - toe * 2.0) * x + (toe * 2.0) * x_toe

    # Filmic mid-contrast around linear mid-gray 0.18 using smooth log-power pivot.
    c = profile.mid_contrast
    if c > 1e-5:
        pivot = 0.18
        # Blend linear with pivoted power curve; strictly monotonic for all x >= 0.
        pow_curve = pivot * np.power(np.maximum(x / pivot, 0.0), 1.0 + c)
        x = (1.0 - 0.65) * x + 0.65 * pow_curve

    # C1-continuous soft highlight shoulder roll-off into [0, 1].
    t = float(np.clip(profile.shoulder_threshold, 0.60, 0.95))
    headroom = 1.0 - t
    excess = np.maximum(x - t, 0.0)
    mapped_luma = np.where(x > t, t + headroom * (excess / (excess + headroom)), x).astype(np.float32)

    ratio = np.where(luma > 1e-5, mapped_luma / (luma + 1e-6), 1.0).astype(np.float32)
    shaped = calibrated * ratio[..., None]

    # 4. Gentle highlight desaturation (avoids unnatural orange/yellow cast on sunlit forehead/veil).
    if profile.highlight_desat > 1e-5:
        hi_mask = np.clip((mapped_luma - t) / max(headroom, 1e-4), 0.0, 1.0)
        desat_w = (hi_mask * hi_mask * profile.highlight_desat)[..., None]
        shaped = shaped * (1.0 - desat_w) + mapped_luma[..., None] * desat_w

    # 5. Subtle skin-protected vibrance lift (boosts muted ambient colors while keeping skin natural).
    if profile.vibrance_lift > 1e-5:
        max_c = np.max(shaped, axis=-1)
        min_c = np.min(shaped, axis=-1)
        chroma = np.clip(max_c - min_c, 0.0, 1.0)
        # Protect warm skin hues (R > G > B) so faces don't turn oversaturated orange.
        skin_w = (
            np.clip((shaped[..., 0] - shaped[..., 2]) * 4.0, 0.0, 1.0)
            * np.clip((shaped[..., 0] - shaped[..., 1]) * 5.0, 0.0, 1.0)
        )
        vib = profile.vibrance_lift * (1.0 - chroma * 0.85) * (1.0 - skin_w * 0.65)
        shaped = mapped_luma[..., None] + (shaped - mapped_luma[..., None]) * (1.0 + vib[..., None])

    return np.clip(shaped, 0.0, 1.0).astype(np.float32)
