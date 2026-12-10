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

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

CameraProfileMode = Literal["auto", "camera_portrait", "camera_standard", "linear_neutral"]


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
}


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

    # 1. Row-normalized 3x3 linear matrix calibration (preserves neutral gray & WB exactly).
    mat = np.asarray(profile.color_matrix, dtype=np.float32)
    calibrated = np.tensordot(arr, mat.T, axes=1)
    calibrated = np.maximum(calibrated, 0.0)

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
