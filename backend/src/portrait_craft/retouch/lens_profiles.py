"""EXIF-driven optical lens calibration profiles for mainstream portrait primes and zooms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from portrait_craft.core.exif_meta import PhotoExifSummary


class LensProfileMatch(BaseModel):
    """Recommended radial distortion, optical vignetting, and CA defringe compensation."""

    model_config = ConfigDict(extra="forbid")

    matched: bool = False
    profile_name: str = ""
    match_kind: Literal["exact", "focal_heuristic", "none"] = "none"
    lens_distortion: float = 0.0
    vignette_amount: float = 0.0
    vignette_midpoint: float = 55.0
    vignette_feather: float = 70.0
    purple_defringe: float = 0.0
    green_defringe: float = 0.0


@dataclass(frozen=True, slots=True)
class _LensProfileEntry:
    name: str
    tokens: tuple[str, ...]
    distortion: float
    wide_open_vignette: float
    wide_open_purple_ca: float
    wide_open_green_ca: float
    base_aperture: float


_PORTRAIT_LENS_CATALOG: tuple[_LensProfileEntry, ...] = (
    # Sony FE
    _LensProfileEntry("Sony FE 24mm F1.4 GM", ("24mm", "1.4", "gm"), 12.0, 28.0, 22.0, 10.0, 1.4),
    _LensProfileEntry("Sony FE 35mm F1.4 GM", ("35mm", "1.4", "gm"), 6.0, 26.0, 18.0, 8.0, 1.4),
    _LensProfileEntry("Sony FE 35mm F1.8", ("fe", "35mm", "1.8"), 7.0, 22.0, 20.0, 10.0, 1.8),
    _LensProfileEntry("Sony FE 50mm F1.2 GM", ("50mm", "1.2", "gm"), 2.0, 30.0, 22.0, 10.0, 1.2),
    _LensProfileEntry("Sony FE 50mm F1.4 GM", ("50mm", "1.4", "gm"), 2.0, 25.0, 18.0, 8.0, 1.4),
    _LensProfileEntry("Sony FE 50mm F1.8", ("fe", "50mm", "1.8"), 3.0, 22.0, 26.0, 12.0, 1.8),
    _LensProfileEntry("Sony FE 85mm F1.4 GM II", ("85mm", "1.4", "gm ii"), -4.0, 24.0, 16.0, 8.0, 1.4),
    _LensProfileEntry("Sony FE 85mm F1.4 GM", ("85mm", "1.4", "gm"), -5.0, 26.0, 28.0, 14.0, 1.4),
    _LensProfileEntry("Sony FE 85mm F1.8", ("fe", "85mm", "1.8"), -4.0, 20.0, 24.0, 12.0, 1.8),
    _LensProfileEntry("Sony FE 135mm F1.8 GM", ("135mm", "1.8", "gm"), -3.0, 20.0, 12.0, 6.0, 1.8),
    _LensProfileEntry("Sony FE 24-70mm F2.8 GM II", ("24-70", "2.8", "gm ii"), 4.0, 18.0, 14.0, 6.0, 2.8),
    _LensProfileEntry("Sony FE 24-70mm F2.8 GM", ("24-70", "2.8", "gm"), 6.0, 20.0, 18.0, 8.0, 2.8),
    _LensProfileEntry("Sony FE 70-200mm F2.8 GM", ("70-200", "2.8", "gm"), -5.0, 16.0, 12.0, 6.0, 2.8),
    # Canon RF / EF
    _LensProfileEntry("Canon RF 35mm F1.8 Macro IS", ("rf", "35mm", "1.8"), 10.0, 24.0, 20.0, 10.0, 1.8),
    _LensProfileEntry("Canon RF 50mm F1.2L USM", ("rf", "50mm", "1.2"), 2.0, 32.0, 24.0, 12.0, 1.2),
    _LensProfileEntry("Canon RF 50mm F1.8 STM", ("rf", "50mm", "1.8"), 4.0, 24.0, 22.0, 10.0, 1.8),
    _LensProfileEntry("Canon RF 85mm F1.2L USM", ("rf", "85mm", "1.2"), -4.0, 28.0, 20.0, 10.0, 1.2),
    _LensProfileEntry("Canon RF 85mm F2 Macro IS", ("rf", "85mm", "f2"), -4.0, 20.0, 22.0, 10.0, 2.0),
    _LensProfileEntry("Canon EF 85mm F1.4L IS", ("ef", "85mm", "1.4"), -4.0, 26.0, 26.0, 12.0, 1.4),
    _LensProfileEntry("Canon RF 28-70mm F2L USM", ("28-70", "f2"), 4.0, 26.0, 18.0, 8.0, 2.0),
    _LensProfileEntry("Canon RF 24-70mm F2.8L IS", ("rf", "24-70", "2.8"), 6.0, 20.0, 15.0, 7.0, 2.8),
    _LensProfileEntry("Canon RF 70-200mm F2.8L IS", ("rf", "70-200", "2.8"), -5.0, 18.0, 12.0, 6.0, 2.8),
    # Nikon Z / AF-S
    _LensProfileEntry("NIKKOR Z 35mm F1.8 S", ("z", "35mm", "1.8"), 5.0, 22.0, 14.0, 6.0, 1.8),
    _LensProfileEntry("NIKKOR Z 50mm F1.2 S", ("z", "50mm", "1.2"), 1.0, 28.0, 18.0, 8.0, 1.2),
    _LensProfileEntry("NIKKOR Z 50mm F1.8 S", ("z", "50mm", "1.8"), 2.0, 20.0, 14.0, 6.0, 1.8),
    _LensProfileEntry("NIKKOR Z 85mm F1.2 S", ("z", "85mm", "1.2"), -4.0, 26.0, 18.0, 8.0, 1.2),
    _LensProfileEntry("NIKKOR Z 85mm F1.8 S", ("z", "85mm", "1.8"), -3.0, 20.0, 14.0, 6.0, 1.8),
    _LensProfileEntry("NIKKOR Z 24-70mm F2.8 S", ("z", "24-70", "2.8"), 5.0, 18.0, 14.0, 6.0, 2.8),
    # Sigma Art
    _LensProfileEntry("Sigma 35mm F1.4 DG Art", ("35mm", "1.4", "art"), 7.0, 26.0, 24.0, 12.0, 1.4),
    _LensProfileEntry("Sigma 50mm F1.4 DG Art", ("50mm", "1.4", "art"), 2.0, 24.0, 20.0, 10.0, 1.4),
    _LensProfileEntry("Sigma 85mm F1.4 DG DN Art", ("85mm", "1.4", "art"), -5.0, 24.0, 20.0, 10.0, 1.4),
    _LensProfileEntry("Sigma 24-70mm F2.8 DG DN Art", ("24-70", "2.8", "art"), 6.0, 22.0, 18.0, 8.0, 2.8),
    # Fujifilm XF
    _LensProfileEntry("Fujifilm XF 23mm F1.4", ("xf", "23mm", "1.4"), 8.0, 24.0, 20.0, 10.0, 1.4),
    _LensProfileEntry("Fujifilm XF 33mm F1.4", ("xf", "33mm", "1.4"), 3.0, 22.0, 16.0, 8.0, 1.4),
    _LensProfileEntry("Fujifilm XF 35mm F1.4", ("xf", "35mm", "1.4"), 4.0, 24.0, 24.0, 12.0, 1.4),
    _LensProfileEntry("Fujifilm XF 56mm F1.2", ("xf", "56mm", "1.2"), -4.0, 26.0, 26.0, 12.0, 1.2),
    _LensProfileEntry("Fujifilm XF 90mm F2", ("xf", "90mm", "f2"), -3.0, 16.0, 12.0, 6.0, 2.0),
    # Tamron
    _LensProfileEntry("Tamron 28-75mm F2.8 Di III", ("28-75", "2.8"), 7.0, 22.0, 18.0, 8.0, 2.8),
    _LensProfileEntry("Tamron 35-150mm F2-2.8 Di III", ("35-150", "2-2.8"), 3.0, 22.0, 18.0, 8.0, 2.0),
)


def _aperture_falloff_scale(aperture_f: float | None, base_aperture: float) -> float:
    """Scale optical vignetting and axial CA compensation down as the lens is stopped down."""
    if aperture_f is None or aperture_f <= 0:
        return 0.78
    if aperture_f <= base_aperture * 1.15:
        return 1.0
    if aperture_f <= 2.2:
        return 0.85
    if aperture_f <= 3.2:
        return 0.65
    if aperture_f <= 4.5:
        return 0.42
    if aperture_f <= 6.3:
        return 0.25
    return 0.12


def _zoom_adjusted_distortion(entry: _LensProfileEntry, focal_mm: float | None) -> float:
    """Adjust distortion sign across wide-to-tele zoom range when EXIF focal length is known."""
    if focal_mm is None or "-" not in entry.name:
        return entry.distortion
    if focal_mm <= 30.0:
        return max(entry.distortion, 10.0)
    if focal_mm <= 45.0:
        return 4.0
    if focal_mm <= 65.0:
        return -1.0
    return min(entry.distortion, -5.0)


def resolve_auto_lens_profile(exif: PhotoExifSummary) -> LensProfileMatch:
    """Resolve an exact portrait lens profile or physical focal/aperture optical fallback from EXIF."""
    lens_norm = (exif.lens_model or "").lower().replace("f/", "f")
    if lens_norm:
        for entry in _PORTRAIT_LENS_CATALOG:
            if all(tok in lens_norm for tok in entry.tokens):
                scale = _aperture_falloff_scale(exif.aperture_f, entry.base_aperture)
                dist = _zoom_adjusted_distortion(entry, exif.focal_length_mm)
                return LensProfileMatch(
                    matched=True,
                    profile_name=entry.name,
                    match_kind="exact",
                    lens_distortion=round(dist, 1),
                    vignette_amount=round(min(45.0, entry.wide_open_vignette * scale), 1),
                    vignette_midpoint=55.0,
                    vignette_feather=72.0,
                    purple_defringe=round(min(55.0, entry.wide_open_purple_ca * scale), 1),
                    green_defringe=round(min(35.0, entry.wide_open_green_ca * scale), 1),
                )

    eff_focal = float(exif.focal_length_35mm) if exif.focal_length_35mm else exif.focal_length_mm
    if eff_focal is not None and eff_focal > 0:
        if eff_focal < 26.0:
            dist = 13.0
            base_vig = 26.0
        elif eff_focal < 33.0:
            dist = 9.0
            base_vig = 24.0
        elif eff_focal <= 45.0:
            dist = 4.0
            base_vig = 22.0
        elif eff_focal <= 65.0:
            dist = 1.0
            base_vig = 20.0
        elif eff_focal <= 105.0:
            dist = -4.0
            base_vig = 22.0
        else:
            dist = -5.0
            base_vig = 18.0

        scale = _aperture_falloff_scale(exif.aperture_f, 1.8)
        f_tag = f" f/{exif.aperture_f:g}" if exif.aperture_f else ""
        label_base = exif.lens_model or f"通用光学模型 {round(eff_focal)}mm{f_tag}"
        return LensProfileMatch(
            matched=True,
            profile_name=label_base,
            match_kind="focal_heuristic",
            lens_distortion=round(dist, 1),
            vignette_amount=round(min(45.0, base_vig * scale), 1),
            vignette_midpoint=55.0,
            vignette_feather=72.0,
            purple_defringe=round(min(55.0, 20.0 * scale), 1),
            green_defringe=round(min(35.0, 10.0 * scale), 1),
        )

    return LensProfileMatch(matched=False, profile_name="", match_kind="none")
