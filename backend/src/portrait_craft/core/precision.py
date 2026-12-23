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
from typing import Any

import cv2
import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import ExifTags, Image, ImageCms, UnidentifiedImageError

from portrait_craft.core.color import SRGB_ICC, ensure_heif_registered, read_srgb
from portrait_craft.core.framing import Frame

FloatRGB = NDArray[np.float32]

# Linear RGB conversion matrices (3x3, row-major RGB -> RGB, D65 working white point)
_DISPLAY_P3_TO_SRGB_MAT = np.array(
    [
        [1.2249401, -0.2249402, 0.0],
        [-0.0420569, 1.0420571, 0.0],
        [-0.0196376, -0.0786360, 1.0982736],
    ],
    dtype=np.float32,
)
_SRGB_TO_DISPLAY_P3_MAT = np.array(
    [
        [0.8224620, 0.1775380, 0.0],
        [0.0331942, 0.9668058, 0.0],
        [0.0170826, 0.0723974, 0.9105200],
    ],
    dtype=np.float32,
)
_SRGB_TO_ADOBE_RGB_MAT = np.array(
    [
        [0.7151460, 0.2848540, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0411660, 0.9588340],
    ],
    dtype=np.float32,
)
# ProPhoto RGB (D50) -> linear sRGB (D65 via Bradford chromatic adaptation)
_PROPHOTO_TO_SRGB_MAT = np.array(
    [
        [2.034368, -0.727634, -0.306734],
        [-0.228813, 1.231750, -0.002937],
        [-0.008565, -0.153269, 1.161834],
    ],
    dtype=np.float32,
)


def _icc_s15fixed16(value: float) -> int:
    return int(round(value * 65536.0))


def _icc_xyz_tag(x: float, y: float, z: float) -> bytes:
    return b"XYZ \x00\x00\x00\x00" + struct.pack(">iii", _icc_s15fixed16(x), _icc_s15fixed16(y), _icc_s15fixed16(z))


def _icc_desc_tag(text: str) -> bytes:
    ascii_bytes = text.encode("ascii", errors="replace") + b"\x00"
    return b"desc\x00\x00\x00\x00" + struct.pack(">I", len(ascii_bytes)) + ascii_bytes + b"\x00" * 12


def _icc_text_tag(text: str) -> bytes:
    return b"text\x00\x00\x00\x00" + text.encode("ascii", errors="replace") + b"\x00"


def _icc_gamma_curv_tag(gamma: float) -> bytes:
    return b"curv\x00\x00\x00\x00" + struct.pack(">IH", 1, int(round(gamma * 256.0)))


def _icc_srgb_trc_curv_tag() -> bytes:
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    ys = np.where(xs <= 0.04045, xs / 12.92, ((xs + 0.055) / 1.055) ** 2.4)
    vals = np.rint(np.clip(ys, 0.0, 1.0) * 65535.0).astype(np.uint16)
    return b"curv\x00\x00\x00\x00" + struct.pack(">I", len(vals)) + vals.astype(">u2").tobytes()


def _build_rgb_icc_profile(
    description: str,
    r_xyz: tuple[float, float, float],
    g_xyz: tuple[float, float, float],
    b_xyz: tuple[float, float, float],
    trc_tag: bytes,
) -> bytes:
    """Construct a valid ICC v2.4 RGB display matrix profile readable by LittleCMS / Pillow / Photoshop."""
    # D50 PCS illuminant & D65 media white point (Bradford-adapted standard)
    tags: list[tuple[bytes, bytes]] = [
        (b"desc", _icc_desc_tag(description)),
        (b"cprt", _icc_text_tag("Portrait Craft Open ICC Profile")),
        (b"wtpt", _icc_xyz_tag(0.95045, 1.00000, 1.08905)),
        (b"rXYZ", _icc_xyz_tag(*r_xyz)),
        (b"gXYZ", _icc_xyz_tag(*g_xyz)),
        (b"bXYZ", _icc_xyz_tag(*b_xyz)),
        (b"rTRC", trc_tag),
        (b"gTRC", trc_tag),
        (b"bTRC", trc_tag),
    ]
    header_size = 128
    table_size = 4 + 12 * len(tags)
    offset = header_size + table_size
    if offset % 4:
        offset += 4 - (offset % 4)

    tag_records: list[bytes] = []
    tag_blobs: list[bytes] = []
    # Deduplicate identical TRC tags to keep profile compact and canonical
    seen_payloads: dict[bytes, tuple[int, int]] = {}
    for sig, payload in tags:
        if payload in seen_payloads:
            pos, sz = seen_payloads[payload]
            tag_records.append(struct.pack(">4sII", sig, pos, sz))
            continue
        padded = payload + (b"\x00" * ((4 - len(payload) % 4) % 4))
        seen_payloads[payload] = (offset, len(payload))
        tag_records.append(struct.pack(">4sII", sig, offset, len(payload)))
        tag_blobs.append(padded)
        offset += len(padded)

    total_size = offset
    header = bytearray(header_size)
    struct.pack_into(">I", header, 0, total_size)
    header[4:8] = b"PCft"
    header[8:12] = b"\x02\x40\x00\x00"  # ICC v2.4
    header[12:16] = b"mntr"
    header[16:20] = b"RGB "
    header[20:24] = b"XYZ "
    struct.pack_into(">6H", header, 24, 2026, 1, 1, 0, 0, 0)
    header[36:40] = b"acsp"
    header[40:44] = b"APPL"
    struct.pack_into(
        ">iii",
        header,
        68,
        _icc_s15fixed16(0.96420),
        _icc_s15fixed16(1.00000),
        _icc_s15fixed16(0.82491),
    )
    body = struct.pack(">I", len(tags)) + b"".join(tag_records)
    pad_between = b"\x00" * ((4 - len(body) % 4) % 4)
    return bytes(header) + body + pad_between + b"".join(tag_blobs)


# Standard D50-adapted Display P3 and Adobe RGB (1998) ICC profiles
DISPLAY_P3_ICC = _build_rgb_icc_profile(
    "Display P3",
    r_xyz=(0.51512, 0.24120, -0.00105),
    g_xyz=(0.29198, 0.69225, 0.04189),
    b_xyz=(0.15710, 0.06657, 0.78407),
    trc_tag=_icc_srgb_trc_curv_tag(),
)
ADOBE_RGB_ICC = _build_rgb_icc_profile(
    "Adobe RGB (1998)",
    r_xyz=(0.60974, 0.31111, 0.01947),
    g_xyz=(0.20528, 0.62567, 0.06087),
    b_xyz=(0.14919, 0.06322, 0.74457),
    trc_tag=_icc_gamma_curv_tag(563.0 / 256.0),
)

_EXPORT_COLOR_PROFILES: dict[str, tuple[str, bytes]] = {
    "srgb": ("sRGB", SRGB_ICC),
    "display_p3": ("Display P3", DISPLAY_P3_ICC),
    "adobe_rgb": ("Adobe RGB (1998)", ADOBE_RGB_ICC),
}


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


def _display_p3_to_srgb(rgb: FloatRGB) -> FloatRGB:
    linear = _srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    converted = np.tensordot(linear, _DISPLAY_P3_TO_SRGB_MAT.T, axes=1)
    return _linear_to_srgb(np.clip(converted, 0.0, 1.0)).astype(np.float32)


def _prophoto_rgb_to_srgb(rgb: FloatRGB) -> FloatRGB:
    arr = np.clip(rgb, 0.0, 1.0)
    linear = np.where(arr < 16.0 / 512.0, arr / 16.0, np.power(arr, 1.8)).astype(np.float32)
    converted = np.tensordot(linear, _PROPHOTO_TO_SRGB_MAT.T, axes=1)
    return _linear_to_srgb(np.clip(converted, 0.0, 1.0)).astype(np.float32)


def _srgb_to_display_p3(rgb: FloatRGB) -> FloatRGB:
    linear = _srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    converted = np.tensordot(linear, _SRGB_TO_DISPLAY_P3_MAT.T, axes=1)
    return _linear_to_srgb(np.clip(converted, 0.0, 1.0)).astype(np.float32)


def _srgb_to_adobe_rgb(rgb: FloatRGB) -> FloatRGB:
    linear = _srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    converted = np.clip(np.tensordot(linear, _SRGB_TO_ADOBE_RGB_MAT.T, axes=1), 0.0, 1.0)
    return np.power(converted, 256.0 / 563.0).astype(np.float32)


def extract_source_exif(path: Path) -> bytes | None:
    """Extract source EXIF metadata bytes with Orientation normalized to 1 (pixels already upright).

    Supports raster formats (JPEG/PNG/TIFF/HEIC) as well as camera RAW files (.arw/.cr3/.nef/.dng/.raf)
    via embedded RAW thumbnail EXIF or TIFF-header metadata synthesis so RAW exports keep full EXIF.
    """
    ensure_heif_registered()
    try:
        with Image.open(path) as opened:
            exif = opened.getexif()
            if exif:
                # Output pixels are already physically oriented upright; reset Orientation to 1 to prevent double-rotation.
                exif[ExifTags.Base.Orientation] = 1
                exif[ExifTags.Base.Software] = "Portrait Craft"
                raw = exif.tobytes()
                if raw:
                    return raw
    except Exception:
        pass

    # Fallback 1: Camera RAW files often embed a full-EXIF JPEG thumbnail readable by rawpy.
    if path.suffix.lower() in {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw"}:
        try:
            import rawpy

            with path.open("rb") as fh, rawpy.imread(fh) as raw_img:
                thumb = raw_img.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG and thumb.data:
                    with Image.open(BytesIO(thumb.data)) as thumb_im:
                        exif = thumb_im.getexif()
                        if exif:
                            exif[ExifTags.Base.Orientation] = 1
                            exif[ExifTags.Base.Software] = "Portrait Craft"
                            raw = exif.tobytes()
                            if raw:
                                return raw
        except Exception:
            pass

        # Fallback 2: Synthesize clean standard EXIF bytes from TIFF/RAW summary tags (Make/Model/Date/Lens/Exposure).
        try:
            from portrait_craft.core.exif_meta import extract_photo_exif_summary

            summary = extract_photo_exif_summary(path)
            if any((
                summary.camera_make,
                summary.camera_model,
                summary.lens_model,
                summary.captured_at,
                summary.focal_length_mm,
                summary.aperture_f,
                summary.iso,
            )):
                exif = Image.Exif()
                exif[ExifTags.Base.Orientation] = 1
                exif[ExifTags.Base.Software] = "Portrait Craft"
                if summary.camera_make:
                    exif[271] = summary.camera_make
                if summary.camera_model:
                    exif[272] = summary.camera_model
                if summary.captured_at:
                    exif[306] = summary.captured_at
                raw = exif.tobytes()
                if raw:
                    return raw
        except Exception:
            pass

    return None


def _profile_name(icc: bytes) -> str:
    return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(icc))).casefold()


@dataclass(slots=True)
class WorkingImage:
    """Source dimensions with display-referred, floating-point sRGB values."""

    rgb: FloatRGB

    def __post_init__(self) -> None:
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.float32:
            raise ValueError("WorkingImage requires an H x W x 3 float32 RGB array.")
        if not np.all(np.isfinite(self.rgb)):
            np.nan_to_num(self.rgb, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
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
        fw, fh = frame.framed_size_wh
        warped = frame._remap_array(np.ascontiguousarray(array), (0, 0, fw, fh))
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
        """Apply orientation and exact ROI single-pass inverse remap to a pre-cropped float32 patch."""
        oriented = self.framed_oriented_only(frame)
        if not frame.has_warp:
            return oriented
        ox0_act, oy0_act, _, _ = frame._oriented_box_from_source(source_patch_box)
        warped = frame._remap_array(oriented.rgb, framed_box, oriented_offset=(ox0_act, oy0_act))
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
    is_heif_input = opened_format in {"HEIF", "HEIC"} or path.suffix.lower() in {".heic", ".heif"}

    if is_heif_input:
        try:
            from pillow_heif import open_heif

            heif_file = open_heif(path, convert_hdr_to_8bit=False)
            heif_depth = int(heif_file.info.get("bit_depth", 8) or 8)
            if heif_depth > 8:
                heif_arr = np.asarray(heif_file)
                if heif_arr.ndim == 3 and heif_arr.shape[2] >= 3 and heif_arr.dtype == np.uint16:
                    mode_str = str(getattr(heif_file, "mode", ""))
                    if ";10" in mode_str:
                        denom = 1023.0
                    elif ";12" in mode_str:
                        denom = 4095.0
                    else:
                        denom = 65535.0
                    rgb = np.clip(heif_arr[:, :, :3].astype(np.float32) / denom, 0.0, 1.0)
                    heif_icc = heif_file.info.get("icc_profile") or icc
                    if heif_icc:
                        try:
                            profile_name = _profile_name(heif_icc)
                        except (ImageCms.PyCMSError, OSError):
                            profile_name = ""
                        if profile_name and "srgb" not in profile_name and "iec 61966" not in profile_name:
                            if "adobe rgb" in profile_name:
                                rgb = _adobe_rgb_to_srgb(rgb)
                            elif "display p3" in profile_name or "dci-p3" in profile_name or "p3" in profile_name:
                                rgb = _display_p3_to_srgb(rgb)
                            elif "prophoto" in profile_name or "romm" in profile_name:
                                rgb = _prophoto_rgb_to_srgb(rgb)
                    return WorkingImage(np.ascontiguousarray(rgb))
        except Exception:
            pass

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
            elif "display p3" in profile_name or "dci-p3" in profile_name or "p3" in profile_name:
                rgb = _display_p3_to_srgb(rgb)
            elif "prophoto" in profile_name or "romm" in profile_name:
                rgb = _prophoto_rgb_to_srgb(rgb)
            else:
                raise ValueError(
                    "High-depth input needs an sRGB, Display P3, Adobe RGB, or ProPhoto RGB profile; "
                    f"unsupported ICC profile in {path.name}."
                )
    elif interop_adobe:
        rgb = _adobe_rgb_to_srgb(rgb)
    return WorkingImage(np.ascontiguousarray(rgb))


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def _png_with_metadata(
    encoded: bytes,
    icc: bytes,
    *,
    profile_name: str = "sRGB",
    exif_bytes: bytes | None = None,
) -> bytes:
    if encoded[:8] != b"\x89PNG\r\n\x1a\n" or encoded[12:16] != b"IHDR":
        raise ValueError("Invalid encoded PNG.")
    profile = zlib.compress(icc, level=6)
    name_bytes = profile_name.encode("latin-1", errors="ignore")[:79] or b"ICC"
    chunks = [_png_chunk(b"iCCP", name_bytes + b"\x00\x00" + profile)]
    if exif_bytes:
        # PNG eXIf chunk carries raw TIFF header bytes (strip optional JPEG APP1 'Exif\0\0' prefix)
        tiff_exif = exif_bytes[6:] if exif_bytes.startswith(b"Exif\x00\x00") else exif_bytes
        if tiff_exif[:2] in (b"II", b"MM"):
            chunks.append(_png_chunk(b"eXIf", tiff_exif))
    return encoded[:33] + b"".join(chunks) + encoded[33:]


def _tiff_exif_extratags(exif_bytes: bytes | None) -> list[tuple[int, int | str, int, Any, bool]]:
    """Extract standard descriptive TIFF tags (Make, Model, DateTime, Artist, Copyright) from EXIF."""
    if not exif_bytes:
        return []
    try:
        exif = Image.Exif()
        exif.load(exif_bytes)
    except Exception:
        return []
    # Map standard TIFF baseline string tags preserved cleanly by tifffile
    tag_ids = (271, 272, 306, 315, 33432)  # Make, Model, DateTime, Artist, Copyright
    extras: list[tuple[int, int | str, int, Any, bool]] = []
    for tag_id in tag_ids:
        val = exif.get(tag_id)
        if isinstance(val, str) and val.strip():
            encoded = val.strip().encode("ascii", errors="ignore")
            if encoded:
                extras.append((tag_id, "s", len(encoded), encoded.decode("ascii"), False))
    return extras


def save_working_image(
    image: WorkingImage,
    path: Path,
    *,
    export_format: str,
    bit_depth: int = 8,
    quality: int = 95,
    lossless: bool = False,
    compression: str = "none",
    export_color_space: str = "srgb",
    exif_bytes: bytes | None = None,
) -> None:
    """Write a delivery image with target ICC profile (sRGB/Display P3/Adobe RGB), bit depth & EXIF."""
    if export_color_space not in _EXPORT_COLOR_PROFILES:
        raise ValueError(f"Unsupported export color space: {export_color_space}")
    profile_name, icc_bytes = _EXPORT_COLOR_PROFILES[export_color_space]
    if export_color_space == "display_p3":
        export_rgb = _srgb_to_display_p3(image.rgb)
    elif export_color_space == "adobe_rgb":
        export_rgb = _srgb_to_adobe_rgb(image.rgb)
    else:
        export_rgb = image.rgb

    if export_format == "jpg":
        if bit_depth != 8:
            raise ValueError("JPEG supports only 8-bit export; select 16-bit PNG or TIFF instead.")
        out_img = Image.fromarray(np.rint(np.clip(export_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        # Preserve full 4:4:4 chroma resolution for commercial portrait quality >= 90
        # so lip edges, makeup, hair strands, and skin transitions never suffer 4:2:0 chroma smear.
        subsampling = 0 if quality >= 90 else (1 if quality >= 80 else 2)
        save_kwargs: dict[str, Any] = {
            "format": "JPEG",
            "quality": quality,
            "subsampling": subsampling,
            "optimize": True,
            "icc_profile": icc_bytes,
        }
        if exif_bytes:
            save_kwargs["exif"] = exif_bytes
        out_img.save(path, **save_kwargs)
        return
    if export_format == "webp":
        if bit_depth != 8:
            raise ValueError("WebP supports only 8-bit export; select 16-bit PNG or TIFF instead.")
        out_img = Image.fromarray(np.rint(np.clip(export_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        webp_kwargs: dict[str, Any] = {
            "format": "WEBP",
            "quality": int(quality),
            "lossless": bool(lossless),
            "method": 6 if (lossless or quality >= 95) else 4,
            "icc_profile": icc_bytes,
        }
        if exif_bytes:
            webp_kwargs["exif"] = exif_bytes
        out_img.save(path, **webp_kwargs)
        return
    if bit_depth not in {8, 16}:
        raise ValueError("PNG and TIFF export support 8 or 16 bits per channel.")
    dtype = np.uint16 if bit_depth == 16 else np.uint8
    maximum = 65535 if bit_depth == 16 else 255
    pixels = np.rint(np.clip(export_rgb, 0.0, 1.0) * maximum).astype(dtype)
    if export_format == "png":
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError(f"Could not encode PNG export: {path}")
        path.write_bytes(
            _png_with_metadata(
                encoded.tobytes(),
                icc_bytes,
                profile_name=profile_name,
                exif_bytes=exif_bytes,
            )
        )
        return
    if export_format == "tiff":
        if compression not in {"none", "lzw", "deflate"}:
            raise ValueError("TIFF compression must be none, lzw, or deflate.")
        extratags: list[tuple[int, int | str, int, Any, bool]] = [
            (34675, "B", len(icc_bytes), icc_bytes, False),
            *_tiff_exif_extratags(exif_bytes),
        ]
        tifffile.imwrite(
            path,
            pixels,
            photometric="rgb",
            compression=None if compression == "none" else compression,
            metadata=None,
            software="Portrait Craft",
            extratags=extratags,
        )
        return
    raise ValueError(f"Unsupported export format: {export_format}")
