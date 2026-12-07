"""Read camera images in sRGB for retouching, proofs, and exports."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageOps
from pillow_heif import register_heif_opener

_SRGB_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
SRGB_ICC = _SRGB_PROFILE.tobytes()
_ADOBE_RGB_LINEAR = (np.arange(256, dtype=np.float32) / 255.0) ** (563 / 256)
register_heif_opener(thumbnails=False, decode_threads=3)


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


def read_srgb(path: Path) -> Image.Image:
    """Apply the embedded profile, or the Adobe RGB encoding declared by DCF R03."""
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        if icc := image.info.get("icc_profile"):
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

        rgb = image.convert("RGB")
        if image.getexif().get_ifd(ExifTags.IFD.Interop).get(1) == "R03":
            return _adobe_rgb_to_srgb(rgb)
        return rgb
