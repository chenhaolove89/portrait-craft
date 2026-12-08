"""Read camera images in sRGB for retouching, proofs, and exports."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageOps, UnidentifiedImageError
from pillow_heif import is_supported as is_heif
from pillow_heif import open_heif, register_heif_opener

_SRGB_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
SRGB_ICC = _SRGB_PROFILE.tobytes()
_ADOBE_RGB_LINEAR = (np.arange(256, dtype=np.float32) / 255.0) ** (563 / 256)
_HEIF_REGISTERED = False


def ensure_heif_registered() -> None:
    """Register the pillow-heif opener once so Image.open handles HEIC regardless of extension."""
    global _HEIF_REGISTERED
    if not _HEIF_REGISTERED:
        register_heif_opener(thumbnails=False, decode_threads=3)
        _HEIF_REGISTERED = True


ensure_heif_registered()


def detect_image_format(path: Path) -> str | None:
    """Inspect magic bytes / container headers instead of trusting the filename suffix."""
    ensure_heif_registered()
    try:
        with Image.open(path) as opened:
            if opened.format:
                return opened.format.upper()
    except (UnidentifiedImageError, OSError):
        pass
    if is_heif(path):
        return "HEIF"
    return None


_MAX_CV_FALLBACK_BYTES = 64 * 1024 * 1024


def _open_with_fallback(path: Path, *, max_fallback_bytes: int = _MAX_CV_FALLBACK_BYTES) -> Image.Image:
    ensure_heif_registered()
    try:
        with Image.open(path) as opened:
            opened.load()
            return opened.copy()
    except (UnidentifiedImageError, OSError) as exc:
        file_size = path.stat().st_size
        if file_size > max_fallback_bytes:
            raise ValueError(
                f"Malformed image {path.name} ({file_size:,} bytes) exceeds safe fallback limit ({max_fallback_bytes:,} bytes)."
            ) from exc
        if is_heif(path):
            return open_heif(path).to_pillow()
        with path.open("rb") as fh:
            payload = fh.read(max_fallback_bytes + 1)
        if len(payload) > max_fallback_bytes:
            raise ValueError(
                f"Malformed image {path.name} exceeds safe fallback limit ({max_fallback_bytes:,} bytes)."
            ) from exc
        raw = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise
        return Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), mode="RGB")


def _adobe_rgb_to_srgb(image: Image.Image) -> Image.Image:
    # Linear Adobe RGB (1998) to linear sRGB, using their shared D65 white point.
    rgb = _ADOBE_RGB_LINEAR[np.asarray(image)]
    red, green, blue = rgb.transpose(2, 0, 1)
    red += 0.398283 * (red - green)
    blue += 0.042938 * (blue - green)
    np.clip(rgb, 0.0, 1.0, out=rgb)

    encoded = np.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * np.power(rgb, 1 / 2.4) - 0.055,
    )
    return Image.fromarray(np.rint(encoded * 255).astype(np.uint8))


def _convert_opened_to_srgb(opened: Image.Image) -> Image.Image:
    icc = opened.info.get("icc_profile")
    interop_r03 = False
    if not icc:
        try:
            interop = opened.getexif().get_ifd(ExifTags.IFD.Interop)
            interop_r03 = interop.get(1) == "R03"
        except Exception:
            pass
    image = ImageOps.exif_transpose(opened)
    if icc:
        try:
            source_profile = ImageCms.ImageCmsProfile(BytesIO(icc))
            source = (
                image
                if image.mode in {"RGB", "RGBA", "CMYK", "LAB", "L"}
                else image.convert("RGB")
            )
            return ImageCms.profileToProfile(
                source,
                source_profile,
                _SRGB_PROFILE,
                outputMode="RGB",
            )
        except (ImageCms.PyCMSError, OSError):
            return image.convert("RGB")

    rgb = image.convert("RGB")
    if interop_r03:
        return _adobe_rgb_to_srgb(rgb)
    return rgb


def read_srgb(path: Path) -> Image.Image:
    """Apply the embedded profile, or the Adobe RGB encoding declared by DCF R03."""
    return _convert_opened_to_srgb(_open_with_fallback(path))


def read_srgb_thumbnail(path: Path, max_edge: int) -> Image.Image | None:
    """Decode an 8-bit JPEG/MPO sRGB thumbnail quickly via DCT draft scaling, or None otherwise."""
    ensure_heif_registered()
    if max_edge <= 1200 and path.suffix.lower() in {".jpg", ".jpeg"}:
        try:
            with Image.open(path) as opened:
                if (opened.format or "").upper() in {"JPEG", "MPO"}:
                    opened.draft("RGB", (max_edge * 2, max_edge * 2))
                    opened.load()
                    return _convert_opened_to_srgb(opened.copy())
        except Exception:
            pass
    return None
