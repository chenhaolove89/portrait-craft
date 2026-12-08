"""High-precision sRGB working images and professional 8/16-bit exports.

ML face/body analysis uses 8-bit views. Its local edits are composited onto the
unquantized source; global color/detail operations run in float32 sRGB.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import ExifTags, Image, ImageCms, UnidentifiedImageError

from portrait_craft.core.color import SRGB_ICC, ensure_heif_registered, read_srgb
from portrait_craft.core.framing import Frame

FloatRGB = NDArray[np.float32]


def _orient(array: NDArray[np.generic], orientation: int) -> NDArray[np.generic]:
    if orientation == 2:
        return np.fliplr(array)
    if orientation == 3:
        return np.rot90(array, 2)
    if orientation == 4:
        return np.flipud(array)
    if orientation == 5:
        return np.transpose(array, (1, 0, 2))
    if orientation == 6:
        return np.rot90(array, -1)
    if orientation == 7:
        return np.rot90(np.transpose(array, (1, 0, 2)), 2)
    if orientation == 8:
        return np.rot90(array)
    return array


def _srgb_to_linear(rgb: FloatRGB) -> FloatRGB:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(rgb: FloatRGB) -> FloatRGB:
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)


def _adobe_rgb_to_srgb(rgb: FloatRGB) -> FloatRGB:
    linear = np.clip(rgb, 0, 1) ** (563 / 256)
    red, green, blue = linear.transpose(2, 0, 1)
    red = red + 0.398283 * (red - green)
    blue = blue + 0.042938 * (blue - green)
    return _linear_to_srgb(np.clip(np.stack((red, green, blue), axis=-1), 0, 1)).astype(
        np.float32
    )


def _profile_name(icc: bytes) -> str:
    return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(icc))).casefold()


@dataclass(slots=True)
class WorkingImage:
    """Source dimensions with display-referred, floating-point sRGB values."""

    rgb: FloatRGB

    def __post_init__(self) -> None:
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.float32:
            raise ValueError("WorkingImage requires an H x W x 3 float32 RGB array.")
        np.clip(self.rgb, 0, 1, out=self.rgb)

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.shape[1], self.rgb.shape[0]

    @classmethod
    def from_image(cls, image: Image.Image) -> WorkingImage:
        return cls(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)

    def to_image(self) -> Image.Image:
        """Create an 8-bit view for ML analysis, proofs, PSD compatibility, or JPEG."""
        return Image.fromarray(np.rint(self.rgb * 255).astype(np.uint8), mode="RGB")

    def resized(self, max_edge: int | None = None) -> WorkingImage:
        if not max_edge or max(self.size) <= max_edge:
            return self
        scale = max_edge / max(self.size)
        dimensions = tuple(max(1, round(side * scale)) for side in self.size)
        return WorkingImage(cv2.resize(self.rgb, dimensions, interpolation=cv2.INTER_AREA))

    def apply_8bit_edit(self, before: Image.Image, after: Image.Image) -> WorkingImage:
        """Preserve source sub-8-bit levels outside and between localized ML corrections."""
        if before.size != self.size or after.size != self.size:
            raise ValueError("ML edit views must match the working-image dimensions.")
        original = np.asarray(before.convert("RGB"), dtype=np.float32) / 255.0
        edited = np.asarray(after.convert("RGB"), dtype=np.float32) / 255.0
        return WorkingImage(self.rgb + (edited - original))

    def framed(self, frame: Frame) -> WorkingImage:
        array = self.rgb
        if frame.settings.rotation:
            array = np.rot90(array, -frame.settings.rotation // 90)
        if frame.settings.flip_horizontal:
            array = np.fliplr(array)
        if frame.settings.flip_vertical:
            array = np.flipud(array)
        if not frame.has_warp:
            left, top, right, bottom = frame.box
            return WorkingImage(np.ascontiguousarray(array[top:bottom, left:right]))
        warped = cv2.warpPerspective(
            np.ascontiguousarray(array),
            frame.inv_homography,
            frame.framed_size_wh,
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return WorkingImage(np.ascontiguousarray(np.clip(warped, 0.0, 1.0).astype(np.float32)))

    def framed_oriented_only(self, frame: Frame) -> WorkingImage:
        """Apply rotation and horizontal/vertical flip without cropping or warp (for pre-cropped ROIs)."""
        array = self.rgb
        if frame.settings.rotation:
            array = np.rot90(array, -frame.settings.rotation // 90)
        if frame.settings.flip_horizontal:
            array = np.fliplr(array)
        if frame.settings.flip_vertical:
            array = np.flipud(array)
        return WorkingImage(np.ascontiguousarray(array))

    def framed_roi(
        self,
        frame: Frame,
        framed_box: tuple[int, int, int, int],
        source_patch_box: tuple[int, int, int, int],
    ) -> WorkingImage:
        """Apply orientation and exact ROI sub-homography to a pre-cropped float32 patch."""
        oriented = self.framed_oriented_only(frame)
        if not frame.has_warp:
            return oriented
        ox0_act, oy0_act, _, _ = frame._oriented_box_from_source(source_patch_box)
        fx0, fy0, fx1, fy1 = framed_box
        t_src = np.array([[1.0, 0.0, -float(ox0_act)], [0.0, 1.0, -float(oy0_act)], [0.0, 0.0, 1.0]])
        t_dst = np.array([[1.0, 0.0, float(fx0)], [0.0, 1.0, float(fy0)], [0.0, 0.0, 1.0]])
        m_roi_f2o = t_src @ frame.inv_homography @ t_dst
        warped = cv2.warpPerspective(
            oriented.rgb,
            m_roi_f2o,
            (max(1, fx1 - fx0), max(1, fy1 - fy0)),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return WorkingImage(np.ascontiguousarray(np.clip(warped, 0.0, 1.0).astype(np.float32)))


def read_working_srgb(path: Path) -> WorkingImage:
    """Decode 8/16-bit raster data without discarding valid source precision."""
    ensure_heif_registered()
    try:
        with Image.open(path) as opened:
            icc = opened.info.get("icc_profile")
            exif = opened.getexif()
            orientation = exif.get(ExifTags.Base.Orientation, 1)
            interop_adobe = exif.get_ifd(ExifTags.IFD.Interop).get(1) == "R03"
            opened_format = (opened.format or "").upper()
    except (UnidentifiedImageError, OSError):
        return WorkingImage.from_image(read_srgb(path))

    precision_16 = opened_format in {"TIFF", "PNG"}
    # Pillow's RGB CMS transforms are 8-bit; retain them for already 8-bit input,
    # but do not silently quantize 16-bit input during profile conversion.
    if not precision_16:
        return WorkingImage.from_image(read_srgb(path))

    if opened_format == "TIFF":
        array = tifffile.imread(path)
    else:
        array = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if array is None:
            return WorkingImage.from_image(read_srgb(path))
        if array.ndim == 3:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB if array.shape[2] == 3 else cv2.COLOR_BGRA2RGBA)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in {3, 4}:
        raise ValueError(f"Expected RGB working data, got shape {array.shape}: {path}")
    array = _orient(array[:, :, :3], orientation)
    if array.dtype == np.uint8 and icc:
        return WorkingImage.from_image(read_srgb(path))
    if array.dtype == np.uint16:
        rgb = array.astype(np.float32) / 65535.0
    elif array.dtype == np.uint8:
        rgb = array.astype(np.float32) / 255.0
    else:
        raise ValueError(f"Only 8/16-bit integer RGB working files are supported: {path}")

    if icc:
        try:
            profile_name = _profile_name(icc)
        except (ImageCms.PyCMSError, OSError):
            profile_name = ""
        if profile_name and "srgb" not in profile_name and "iec 61966" not in profile_name:
            if "adobe rgb" in profile_name:
                rgb = _adobe_rgb_to_srgb(rgb)
            else:
                raise ValueError(
                    "High-depth input needs an sRGB or Adobe RGB matrix profile; "
                    f"unsupported ICC profile in {path.name}."
                )
    elif interop_adobe:
        rgb = _adobe_rgb_to_srgb(rgb)
    return WorkingImage(np.ascontiguousarray(rgb))


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def _png_with_icc(encoded: bytes, icc: bytes) -> bytes:
    if encoded[:8] != b"\x89PNG\r\n\x1a\n" or encoded[12:16] != b"IHDR":
        raise ValueError("Invalid encoded PNG.")
    profile = zlib.compress(icc, level=6)
    chunk = _png_chunk(b"iCCP", b"sRGB\x00\x00" + profile)
    return encoded[:33] + chunk + encoded[33:]


def save_working_image(
    image: WorkingImage,
    path: Path,
    *,
    export_format: str,
    bit_depth: int = 8,
    quality: int = 95,
    compression: str = "none",
) -> None:
    """Write a delivery image, including its sRGB profile and real sample depth."""
    if export_format == "jpg":
        if bit_depth != 8:
            raise ValueError("JPEG supports only 8-bit export; select 16-bit PNG or TIFF instead.")
        image.to_image().save(path, format="JPEG", quality=quality, icc_profile=SRGB_ICC)
        return
    if bit_depth not in {8, 16}:
        raise ValueError("PNG and TIFF export support 8 or 16 bits per channel.")
    dtype = np.uint16 if bit_depth == 16 else np.uint8
    maximum = 65535 if bit_depth == 16 else 255
    pixels = np.rint(image.rgb * maximum).astype(dtype)
    if export_format == "png":
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError(f"Could not encode PNG export: {path}")
        path.write_bytes(_png_with_icc(encoded.tobytes(), SRGB_ICC))
        return
    if export_format == "tiff":
        if compression not in {"none", "lzw", "deflate"}:
            raise ValueError("TIFF compression must be none, lzw, or deflate.")
        tifffile.imwrite(
            path,
            pixels,
            photometric="rgb",
            compression=None if compression == "none" else compression,
            metadata=None,
            software="Portrait Craft",
            extratags=[(34675, "B", len(SRGB_ICC), SRGB_ICC, False)],
        )
        return
    raise ValueError(f"Unsupported export format: {export_format}")
