"""EXIF shooting metadata extraction and 256-bin RGB/skin darkroom histogram analysis."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
from PIL import ExifTags, Image
from pydantic import BaseModel, ConfigDict

from portrait_craft.core.color import ensure_heif_registered
from portrait_craft.core.inspect import SUPPORTED_RAW_EXTENSIONS
from portrait_craft.core.models import PreviewFaceRegion


class PhotoExifSummary(BaseModel):
    """Structured camera, lens, and exposure metadata for the darkroom HUD and auto lens calibration."""

    model_config = ConfigDict(extra="forbid")

    camera_make: str | None = None
    camera_model: str | None = None
    lens_model: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm: int | None = None
    aperture_f: float | None = None
    shutter_display: str | None = None
    iso: int | None = None
    captured_at: str | None = None
    display_line: str = ""


class RgbHistogram256(BaseModel):
    """256-level R/G/B/L histogram with highlight/shadow clipping ratios and portrait skin-tone anchor."""

    model_config = ConfigDict(extra="forbid")

    r: list[int]
    g: list[int]
    b: list[int]
    l: list[int]  # noqa: E741
    highlight_clip_pct: float = 0.0
    shadow_clip_pct: float = 0.0
    skin_luma_pct: float | None = None
    skin_hue_deg: float | None = None


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = value.decode("utf-8", errors="ignore") if isinstance(value, bytes) else str(value)
    cleaned = text.replace("\x00", "").strip()
    return cleaned or None


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, tuple) and len(value) == 2:
        num, den = _to_float(value[0]), _to_float(value[1])
        if num is not None and den is not None and abs(den) > 1e-9:
            v = num / den
            return v if math.isfinite(v) else None
        return None
    # PIL IFDRational exposes numerator / denominator or float()
    with contextlib.suppress(Exception):
        v = float(value)
        if math.isfinite(v):
            return v
    return None


def _to_int(value: Any) -> int | None:
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    fval = _to_float(value)
    if fval is None or fval <= 0:
        return None
    return round(fval)


def _format_shutter(seconds: float | None) -> str | None:
    if seconds is None or seconds <= 0:
        return None
    if seconds < 1.0:
        inv = 1.0 / seconds
        if inv >= 1.95:
            return f"1/{round(inv)}s"
    if seconds >= 10.0:
        return f"{round(seconds)}s"
    return f"{seconds:.1f}s".replace(".0s", "s")


def _format_focal(mm: float) -> str:
    if abs(mm - round(mm)) < 0.05:
        return f"{round(mm)}mm"
    return f"{mm:.1f}mm"


def _compose_display_line(
    *,
    camera_make: str | None,
    camera_model: str | None,
    lens_model: str | None,
    focal_length_mm: float | None,
    aperture_f: float | None,
    shutter_display: str | None,
    iso: int | None,
) -> str:
    parts: list[str] = []
    if camera_make and camera_model:
        make_clean = camera_make.strip()
        model_clean = camera_model.strip()
        if model_clean.lower().startswith(make_clean.lower()):
            parts.append(model_clean)
        else:
            # Avoid noisy suffixes like "CORPORATION" / "INC."
            short_make = make_clean.split()[0]
            if model_clean.lower().startswith(short_make.lower()):
                parts.append(model_clean)
            else:
                parts.append(f"{short_make} {model_clean}")
    elif camera_model:
        parts.append(camera_model)
    elif camera_make:
        parts.append(camera_make)

    if lens_model:
        parts.append(lens_model)
    if focal_length_mm is not None and focal_length_mm > 0:
        parts.append(_format_focal(focal_length_mm))
    if aperture_f is not None and aperture_f > 0:
        f_str = f"{aperture_f:.1f}".rstrip("0").rstrip(".")
        parts.append(f"f/{f_str}")
    if shutter_display:
        parts.append(shutter_display)
    if iso is not None and iso > 0:
        parts.append(f"ISO {iso}")
    return " · ".join(parts)


def _summary_from_pil_exif(exif_obj: Any) -> PhotoExifSummary:
    if not exif_obj:
        return PhotoExifSummary()
    ifd: dict[int, Any] = {}
    with contextlib.suppress(Exception):
        ifd = dict(exif_obj.get_ifd(ExifTags.IFD.Exif))

    make = _clean_text(exif_obj.get(271))
    model = _clean_text(exif_obj.get(272))
    lens_make = _clean_text(ifd.get(42035))
    lens_model = _clean_text(ifd.get(42036))
    if lens_make and lens_model and not lens_model.lower().startswith(lens_make.split()[0].lower()):
        lens_model = f"{lens_make.split()[0]} {lens_model}"

    focal_mm = _to_float(ifd.get(37386))
    focal_mm = round(focal_mm, 1) if focal_mm is not None and focal_mm > 0 else None

    focal_35 = _to_int(ifd.get(41989))
    aperture = _to_float(ifd.get(33437))
    aperture = round(aperture, 2) if aperture is not None and aperture > 0 else None

    shutter = _format_shutter(_to_float(ifd.get(33434)))
    iso = _to_int(ifd.get(34855)) or _to_int(ifd.get(34864))
    captured_at = _clean_text(ifd.get(36867) or exif_obj.get(306))

    return PhotoExifSummary(
        camera_make=make,
        camera_model=model,
        lens_model=lens_model,
        focal_length_mm=focal_mm,
        focal_length_35mm=focal_35,
        aperture_f=aperture,
        shutter_display=shutter,
        iso=iso,
        captured_at=captured_at,
        display_line=_compose_display_line(
            camera_make=make,
            camera_model=model,
            lens_model=lens_model,
            focal_length_mm=focal_mm,
            aperture_f=aperture,
            shutter_display=shutter,
            iso=iso,
        ),
    )


def _summary_from_tiff_raw(path: Path) -> PhotoExifSummary:
    make: str | None = None
    model: str | None = None
    lens_make: str | None = None
    lens_model: str | None = None
    focal_mm: float | None = None
    focal_35: int | None = None
    aperture: float | None = None
    shutter: str | None = None
    iso: int | None = None
    captured_at: str | None = None

    with contextlib.suppress(Exception), tifffile.TiffFile(path) as tif:
        if tif.pages:
            page0 = tif.pages[0]
            make_tag = page0.tags.get("Make")
            model_tag = page0.tags.get("Model")
            dt_tag = page0.tags.get("DateTime")
            make = _clean_text(make_tag.value) if make_tag is not None else None
            model = _clean_text(model_tag.value) if model_tag is not None else None
            captured_at = _clean_text(dt_tag.value) if dt_tag is not None else None

            exif_tag = page0.tags.get("ExifTag")
            if exif_tag is not None and isinstance(exif_tag.value, dict):
                ed = exif_tag.value
                lens_make = _clean_text(ed.get("LensMake"))
                lens_model = _clean_text(ed.get("LensModel"))
                if lens_make and lens_model and not lens_model.lower().startswith(lens_make.split()[0].lower()):
                    lens_model = f"{lens_make.split()[0]} {lens_model}"
                f_val = _to_float(ed.get("FocalLength"))
                focal_mm = round(f_val, 1) if (f_val is not None and f_val > 0) else None
                focal_35 = _to_int(ed.get("FocalLengthIn35mmFilm"))
                ap_val = _to_float(ed.get("FNumber"))
                aperture = round(ap_val, 2) if (ap_val is not None and ap_val > 0) else None
                shutter = _format_shutter(_to_float(ed.get("ExposureTime")))
                iso = _to_int(ed.get("ISOSpeedRatings")) or _to_int(ed.get("PhotographicSensitivity"))
                captured_at = _clean_text(ed.get("DateTimeOriginal")) or captured_at

    summary = PhotoExifSummary(
        camera_make=make,
        camera_model=model,
        lens_model=lens_model,
        focal_length_mm=focal_mm,
        focal_length_35mm=focal_35,
        aperture_f=aperture,
        shutter_display=shutter,
        iso=iso,
        captured_at=captured_at,
        display_line=_compose_display_line(
            camera_make=make,
            camera_model=model,
            lens_model=lens_model,
            focal_length_mm=focal_mm,
            aperture_f=aperture,
            shutter_display=shutter,
            iso=iso,
        ),
    )
    if summary.display_line:
        return summary

    # Fallback: read EXIF from first embedded JPEG block in non-TIFF RAW containers (e.g. CR3/RAF)
    with contextlib.suppress(Exception), path.open("rb") as fh:
        head = fh.read(2 * 1024 * 1024)
        soi = head.find(b"\xff\xd8\xff")
        if soi >= 0:
            eoi = head.find(b"\xff\xd9", soi + 2048)
            if eoi > soi:
                with Image.open(BytesIO(head[soi : eoi + 2])) as embedded:
                    return _summary_from_pil_exif(embedded.getexif())
    return PhotoExifSummary()


@lru_cache(maxsize=256)
def _extract_cached(path_str: str, mtime_ns: int, size_bytes: int) -> PhotoExifSummary:
    del mtime_ns, size_bytes
    path = Path(path_str)
    if path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
        return _summary_from_tiff_raw(path)
    ensure_heif_registered()
    with contextlib.suppress(Exception), Image.open(path) as img:
        return _summary_from_pil_exif(img.getexif())
    return PhotoExifSummary()


def extract_photo_exif_summary(path: Path) -> PhotoExifSummary:
    """Safely extract and LRU-cache camera/lens/exposure EXIF metadata for raster and RAW photos."""
    try:
        resolved = Path(path).resolve(strict=False)
        stat = resolved.stat()
    except OSError:
        return PhotoExifSummary()
    return _extract_cached(str(resolved), stat.st_mtime_ns, stat.st_size)


def compute_rgb_histogram_256(
    image: Image.Image,
    face_regions: Sequence[PreviewFaceRegion] | None = None,
) -> dict[str, Any]:
    """Compute fast 256-bin R/G/B/L histogram, clipping ratios, and portrait skin-tone anchor."""
    rgb = image.convert("RGB")
    raw_hist = rgb.histogram()
    r_hist = [int(v) for v in raw_hist[0:256]]
    g_hist = [int(v) for v in raw_hist[256:512]]
    b_hist = [int(v) for v in raw_hist[512:768]]
    l_hist = [int(v) for v in rgb.convert("L").histogram()[:256]]

    arr = np.asarray(rgb, dtype=np.uint8)
    total_px = max(1, arr.shape[0] * arr.shape[1])
    hl_clip = int(np.count_nonzero(np.max(arr, axis=2) >= 254))
    sh_clip = int(np.count_nonzero(np.max(arr, axis=2) <= 2))
    highlight_clip_pct = round(100.0 * hl_clip / total_px, 2)
    shadow_clip_pct = round(100.0 * sh_clip / total_px, 2)

    skin_luma_pct: float | None = None
    skin_hue_deg: float | None = None
    if face_regions:
        primary = max(face_regions, key=lambda r: r.width * r.height)
        h, w = arr.shape[:2]
        cx = (primary.x + 0.5 * primary.width) * w
        cy = (primary.y + 0.5 * primary.height) * h
        half_w = max(2.0, primary.width * w * 0.26)
        half_h = max(2.0, primary.height * h * 0.26)
        x0 = max(0, int(round(cx - half_w)))
        x1 = min(w, int(round(cx + half_w)))
        y0 = max(0, int(round(cy - half_h)))
        y1 = min(h, int(round(cy + half_h)))
        if x1 > x0 and y1 > y0:
            patch = arr[y0:y1, x0:x1]
            # Rec.709 perceptual luma percentage [0..100]
            luma_patch = (
                0.2126 * patch[:, :, 0].astype(np.float32)
                + 0.7152 * patch[:, :, 1].astype(np.float32)
                + 0.0722 * patch[:, :, 2].astype(np.float32)
            )
            skin_luma_pct = round(float(np.median(luma_patch)) / 255.0 * 100.0, 1)

            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            sat_mask = hsv[:, :, 1] >= 18
            if np.any(sat_mask):
                hues_deg = hsv[:, :, 0][sat_mask].astype(np.float32) * 2.0
                rad = np.deg2rad(hues_deg)
                mean_angle = math.degrees(math.atan2(float(np.mean(np.sin(rad))), float(np.mean(np.cos(rad)))))
                skin_hue_deg = round((mean_angle + 360.0) % 360.0, 1)

    return RgbHistogram256(
        r=r_hist,
        g=g_hist,
        b=b_hist,
        l=l_hist,
        highlight_clip_pct=highlight_clip_pct,
        shadow_clip_pct=shadow_clip_pct,
        skin_luma_pct=skin_luma_pct,
        skin_hue_deg=skin_hue_deg,
    ).model_dump(mode="json")
