"""EXIF parsing, bounded RAW/raster decoding, and native 100% eye-loupe cropping."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import math
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np
import tifffile
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.adapters.rawpy_decoder import RawpyAdapter
from portrait_craft.core.color import (
    SRGB_ICC,
    _adobe_rgb_to_srgb,
    _convert_opened_to_srgb,
    _open_with_fallback,
    ensure_heif_registered,
)
from portrait_craft.core.precision import read_working_srgb
from portrait_craft.culling.models import (
    _EXIF_DT_FMT,
    _MAX_CULL_WORK_EDGE,
    _MAX_EYE_CROP_DECODE_EDGE,
    _MAX_LOSSLESS_SOURCE_PIXELS,
    _MAX_RASTER_FALLBACK_BYTES,
    _MAX_RASTER_FILE_BYTES,
    _MAX_RAW_FILE_BYTES,
    _MAX_RAW_PREVIEW_BYTES,
    _MAX_SOURCE_IMAGE_PIXELS,
    _ORIENTATION_TO_TRANSPOSE,
    _RAW_SCAN_CHUNK_BYTES,
    _SUPPORTED_RAW,
    _clamp01,
    _cull_attr,
)
from portrait_craft.retouch.face import RGBImage


def _parse_exif_datetime(raw: Any, subsec: Any = None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip().rstrip("\x00")
    if not text:
        return None
    try:
        dt = datetime.strptime(text[:19], _EXIF_DT_FMT)
    except ValueError:
        return None
    if subsec is not None:
        digits = "".join(ch for ch in str(subsec) if ch.isdigit())[:6]
        if digits:
            dt = dt.replace(microsecond=int(digits.ljust(6, "0")))
    return dt


def _orient_array(array: RGBImage, orientation: int) -> RGBImage:
    if orientation == 2:
        return np.ascontiguousarray(np.fliplr(array))
    if orientation == 3:
        return np.ascontiguousarray(np.rot90(array, 2))
    if orientation == 4:
        return np.ascontiguousarray(np.flipud(array))
    if orientation == 5:
        return np.ascontiguousarray(np.transpose(array, (1, 0, 2)))
    if orientation == 6:
        return np.ascontiguousarray(np.rot90(array, -1))
    if orientation == 7:
        return np.ascontiguousarray(np.rot90(np.transpose(array, (1, 0, 2)), 2))
    if orientation == 8:
        return np.ascontiguousarray(np.rot90(array))
    return array


def _decode_embedded_jpeg_bytes(
    jpeg_bytes: bytes,
    *,
    captured: datetime | None,
    orientation: int,
) -> tuple[Image.Image, datetime | None]:
    with Image.open(BytesIO(jpeg_bytes)) as preview:
        pw, ph = preview.size
        if pw * ph > _cull_attr("_MAX_SOURCE_IMAGE_PIXELS", _MAX_SOURCE_IMAGE_PIXELS):
            raise ValueError(
                f"Embedded preview ({pw}x{ph}) exceeds safe culling pixel limit ({_cull_attr("_MAX_SOURCE_IMAGE_PIXELS", _MAX_SOURCE_IMAGE_PIXELS):,} px)."
            )
        preview.load()
        if captured is None:
            ex = preview.getexif()
            ifd = ex.get_ifd(ExifTags.IFD.Exif)
            captured = _parse_exif_datetime(
                ifd.get(36867) or ex.get(306),
                ifd.get(37521),
            )
        img_rgb = ImageOps.exif_transpose(preview).convert("RGB")
        if preview.getexif().get(274, 1) == 1 and orientation != 1:
            arr = _orient_array(np.asarray(img_rgb, dtype=np.uint8), orientation)
            img_rgb = Image.fromarray(arr, mode="RGB")
        return img_rgb, captured


def _scan_bounded_raw_jpeg_preview(
    raw_path: Path,
    *,
    captured: datetime | None = None,
    orientation: int = 1,
) -> tuple[Image.Image | None, datetime | None]:
    """Stream RAW file in fixed chunks to find the largest bounded embedded JPEG."""
    best_cand: bytes | None = None
    best_area = 0
    buf = bytearray()
    attempts = 0
    max_attempts = 32

    def _consume_ready_candidates(*, final: bool) -> None:
        nonlocal best_cand, best_area, attempts
        while attempts < max_attempts:
            start = buf.find(b"\xff\xd8\xff")
            if start < 0:
                if final:
                    buf.clear()
                elif len(buf) > 3:
                    del buf[:-3]
                return
            if start > 0:
                del buf[:start]
            if len(buf) < 25000:
                if final:
                    buf.clear()
                return
            end = buf.find(b"\xff\xd9", 25000)
            if end < 0:
                if len(buf) > _cull_attr("_MAX_RAW_PREVIEW_BYTES", _MAX_RAW_PREVIEW_BYTES):
                    # Skip unbounded or malformed SOI header so scan memory stays strictly capped
                    attempts += 1
                    del buf[:3]
                    continue
                if final:
                    attempts += 1
                    del buf[:3]
                    continue
                return
            attempts += 1
            cand_len = end + 2
            if cand_len <= _cull_attr("_MAX_RAW_PREVIEW_BYTES", _MAX_RAW_PREVIEW_BYTES):
                cand = bytes(buf[:cand_len])
                try:
                    with Image.open(BytesIO(cand)) as cand_im:
                        cand_im.load()
                        w, h = cand_im.size
                        if w * h <= _cull_attr("_MAX_SOURCE_IMAGE_PIXELS", _MAX_SOURCE_IMAGE_PIXELS) and w * h > best_area:
                            best_area = w * h
                            best_cand = cand
                except Exception:
                    pass
            del buf[:3]

    with raw_path.open("rb") as fh:
        while attempts < max_attempts:
            chunk = fh.read(_cull_attr("_RAW_SCAN_CHUNK_BYTES", _RAW_SCAN_CHUNK_BYTES))
            if not chunk:
                break
            buf.extend(chunk)
            _consume_ready_candidates(final=False)
        _consume_ready_candidates(final=True)

    if best_cand is not None:
        return _decode_embedded_jpeg_bytes(
            best_cand, captured=captured, orientation=orientation
        )
    return None, captured


def _extract_raw_preview_and_exif(
    raw_path: Path,
) -> tuple[Image.Image | None, datetime | None]:
    """Read-only bounded extraction of embedded JPEG preview and EXIF capture timestamp from RAW."""
    file_size = raw_path.stat().st_size
    if file_size > _cull_attr("_MAX_RAW_FILE_BYTES", _MAX_RAW_FILE_BYTES):
        raise ValueError(
            f"RAW file {raw_path.name} ({file_size:,} bytes) exceeds safe culling size budget ({_cull_attr("_MAX_RAW_FILE_BYTES", _MAX_RAW_FILE_BYTES):,} bytes)."
        )

    captured: datetime | None = None
    orientation = 1

    tiff_jpeg_bytes: bytes | None = None
    with contextlib.suppress(Exception), tifffile.TiffFile(raw_path) as tif:
        best_offset: int | None = None
        best_length = 0
        for page_index, page in enumerate(tif.pages):
            if page_index == 0:
                ori_tag = page.tags.get("Orientation")
                if ori_tag is not None and isinstance(ori_tag.value, int):
                    orientation = ori_tag.value
                dt_tag = page.tags.get("DateTime")
                if dt_tag is not None:
                    captured = _parse_exif_datetime(dt_tag.value) or captured
                exif_tag = page.tags.get("ExifTag")
                if exif_tag is not None and isinstance(exif_tag.value, dict):
                    captured = (
                        _parse_exif_datetime(
                            exif_tag.value.get("DateTimeOriginal"),
                            exif_tag.value.get("SubSecTimeOriginal"),
                        )
                        or _parse_exif_datetime(exif_tag.value.get("DateTimeDigitized"))
                        or captured
                    )
            off_tag = page.tags.get("JPEGInterchangeFormat") or page.tags.get("JpgFromRawStart")
            len_tag = page.tags.get("JPEGInterchangeFormatLength") or page.tags.get(
                "JpgFromRawLength"
            )
            if off_tag is not None and len_tag is not None:
                off_val = int(off_tag.value[0] if isinstance(off_tag.value, tuple) else off_tag.value)
                len_val = int(len_tag.value[0] if isinstance(len_tag.value, tuple) else len_tag.value)
                if (
                    1024 < len_val <= _cull_attr("_MAX_RAW_PREVIEW_BYTES", _MAX_RAW_PREVIEW_BYTES)
                    and 0 <= off_val <= file_size - len_val
                    and len_val > best_length
                ):
                    best_offset = off_val
                    best_length = len_val
        if best_offset is not None and best_length > 1024:
            with raw_path.open("rb") as fh:
                fh.seek(best_offset)
                tiff_jpeg_bytes = fh.read(best_length)

    if tiff_jpeg_bytes is not None:
        return _decode_embedded_jpeg_bytes(
            tiff_jpeg_bytes, captured=captured, orientation=orientation
        )

    # Streamed fallback for non-TIFF RAW containers (e.g. CR3/RAF/ORF) without whole-file read_bytes()
    with contextlib.suppress(OSError):
        return _scan_bounded_raw_jpeg_preview(
            raw_path, captured=captured, orientation=orientation
        )

    return None, captured


def _read_raster_exif_timestamp(path: Path) -> datetime | None:
    ensure_heif_registered()
    with contextlib.suppress(Exception), Image.open(path) as im:
        ex = im.getexif()
        ifd = ex.get_ifd(ExifTags.IFD.Exif)
        return _parse_exif_datetime(
            ifd.get(36867) or ifd.get(36868) or ex.get(306),
            ifd.get(37521) or ifd.get(37520),
        )
    return None


def _resize_pil_max_edge(im: Image.Image, max_edge: int) -> Image.Image:
    w, h = im.size
    if max(w, h) <= max_edge:
        return im
    resized = im.copy()
    resized.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return resized


def _is_high_bit_depth_raster(path: Path, opened: Image.Image) -> bool:
    """Detect >8-bit raster files (e.g. 16-bit grayscale/RGB PNG/TIFF) before lossy 8-bit conversion."""
    if opened.mode in {"I", "I;16", "I;16L", "I;16B", "I;16N", "F"}:
        return True
    fmt = (opened.format or "").upper()
    if fmt == "PNG":
        with contextlib.suppress(OSError), path.open("rb") as fh:
            hdr = fh.read(26)
            if len(hdr) >= 26 and hdr[:8] == b"\x89PNG\r\n\x1a\n":
                return hdr[24] > 8
    elif fmt == "TIFF":
        with contextlib.suppress(Exception), tifffile.TiffFile(path) as tif:
            if tif.pages:
                page0 = tif.pages[0]
                page_dtype = getattr(page0, "dtype", None)
                if getattr(page0, "bitspersample", 8) > 8 or getattr(page_dtype, "itemsize", 1) > 1:
                    return True
    return False


def _enforce_raster_pixel_budget(pw: int, ph: int, fmt: str) -> None:
    pixels = pw * ph
    limit = _cull_attr("_MAX_SOURCE_IMAGE_PIXELS", _MAX_SOURCE_IMAGE_PIXELS) if fmt in {"JPEG", "MPO"} else _cull_attr("_MAX_LOSSLESS_SOURCE_PIXELS", _MAX_LOSSLESS_SOURCE_PIXELS)
    if pixels > limit:
        raise ValueError(
            f"Image dimensions ({pw}x{ph}) exceed safe culling pixel limit ({limit:,} px)."
        )


def _bounded_open_raster_fallback(path: Path) -> Image.Image:
    file_size = path.stat().st_size
    if file_size > _cull_attr("_MAX_RASTER_FALLBACK_BYTES", _MAX_RASTER_FALLBACK_BYTES):
        raise ValueError(
            f"Malformed raster {path.name} ({file_size:,} bytes) exceeds safe culling size budget ({_cull_attr("_MAX_RASTER_FALLBACK_BYTES", _MAX_RASTER_FALLBACK_BYTES):,} bytes)."
        )
    return _open_with_fallback(path, max_fallback_bytes=_cull_attr("_MAX_RASTER_FALLBACK_BYTES", _MAX_RASTER_FALLBACK_BYTES))


def _read_bounded_raster_rgb(path: Path, *, max_edge: int = _MAX_CULL_WORK_EDGE) -> Image.Image:
    """Decode raster images within strict file-size, pixel, bit-depth, and resolution budgets."""
    ensure_heif_registered()
    file_size = path.stat().st_size
    if file_size > _MAX_RASTER_FILE_BYTES:
        raise ValueError(
            f"Raster file {path.name} ({file_size:,} bytes) exceeds safe culling size budget ({_MAX_RASTER_FILE_BYTES:,} bytes)."
        )
    try:
        with Image.open(path) as probe:
            pw, ph = probe.size
            fmt = (probe.format or "").upper()
            _enforce_raster_pixel_budget(pw, ph, fmt)
            if _is_high_bit_depth_raster(path, probe):
                working = read_working_srgb(path)
                if max(pw, ph) > max_edge:
                    working = working.resized(max_edge)
                return working.to_image()
            if fmt in {"JPEG", "MPO"} and max(pw, ph) > max_edge:
                probe.draft("RGB", (max_edge, max_edge))
                probe.load()
                converted = _convert_opened_to_srgb(probe.copy())
                return _resize_pil_max_edge(converted, max_edge)
            icc = probe.info.get("icc_profile")
            exif_bytes = probe.info.get("exif")
            if max(pw, ph) > max_edge:
                probe.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            else:
                probe.load()
            opened = probe.copy()
            if icc:
                opened.info["icc_profile"] = icc
            if exif_bytes:
                opened.info["exif"] = exif_bytes
    except Image.DecompressionBombError as exc:
        raise ValueError("Image pixel dimensions exceed safe decompression budget.") from exc
    except (OSError, UnidentifiedImageError):
        opened = _bounded_open_raster_fallback(path)

    ow, oh = opened.size
    _enforce_raster_pixel_budget(ow, oh, (opened.format or "").upper())
    if _is_high_bit_depth_raster(path, opened):
        working = read_working_srgb(path)
        if max(ow, oh) > max_edge:
            working = working.resized(max_edge)
        return working.to_image()
    if max(ow, oh) > max_edge:
        icc = opened.info.get("icc_profile")
        exif_bytes = opened.info.get("exif")
        opened.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        if icc:
            opened.info["icc_profile"] = icc
        if exif_bytes:
            opened.info["exif"] = exif_bytes
    return _resize_pil_max_edge(_convert_opened_to_srgb(opened), max_edge)


async def _decode_raw_bounded_pil(
    path: Path,
    *,
    darktable: DarktableAdapter | None = None,
    max_edge: int,
) -> tuple[Image.Image, datetime | None]:
    """Decode RAW preview/development off the event loop within a bounded max edge."""
    preview, captured = await asyncio.to_thread(_cull_attr("_extract_raw_preview_and_exif", _extract_raw_preview_and_exif), path)
    if preview is not None and max(preview.size) >= 640:
        resized = await asyncio.to_thread(_resize_pil_max_edge, preview, max_edge)
        return resized, captured
    if darktable is not None and darktable.discover_cli() is not None:
        with TemporaryDirectory(prefix="portrait-craft-cull-raw-") as tmpdir:
            out_tif = Path(tmpdir) / f"{path.stem}.tif"
            developed = await darktable.develop_to_tiff(path, out_tif)
            img = await asyncio.to_thread(_read_bounded_raster_rgb, developed, max_edge=max_edge)
            return img, captured
    raw_decoder = RawpyAdapter()
    if raw_decoder.is_available():
        with contextlib.suppress(Exception):
            working = await asyncio.to_thread(
                raw_decoder.decode_to_working_srgb,
                path,
                half_size=max_edge <= 1600,
            )
            return working.resized(max_edge).to_image(), captured
    if preview is not None:
        resized = await asyncio.to_thread(_resize_pil_max_edge, preview, max_edge)
        return resized, captured
    raise ValueError(f"Unable to decode RAW preview for {path.name}")


async def _decode_source_for_culling(
    path: Path,
    *,
    darktable: DarktableAdapter | None = None,
    max_edge: int = _MAX_CULL_WORK_EDGE,
) -> tuple[RGBImage, datetime | None]:
    """Decode any supported image (JPEG/PNG/HEIC/RAW) read-only into bounded-res RGB."""
    ext = path.suffix.lower()
    if ext in _SUPPORTED_RAW:
        img, captured = await _decode_raw_bounded_pil(
            path, darktable=darktable, max_edge=max_edge
        )
        arr = await asyncio.to_thread(np.asarray, img, dtype=np.uint8)
        return arr, captured

    captured = await asyncio.to_thread(_read_raster_exif_timestamp, path)
    img = await asyncio.to_thread(_read_bounded_raster_rgb, path, max_edge=max_edge)
    arr = await asyncio.to_thread(np.asarray, img, dtype=np.uint8)
    return arr, captured



def _map_display_norm_box_to_raw_pixels(
    raw_w: int,
    raw_h: int,
    orientation: int,
    x: float,
    y: float,
    w: float,
    h: float,
) -> tuple[int, int, int, int]:
    """Map display-oriented normalized box [x, y, w, h] into un-transposed pixel bounds."""
    dx0 = _clamp01(x)
    dy0 = _clamp01(y)
    dx1 = _clamp01(x + w)
    dy1 = _clamp01(y + h)

    if orientation == 2:
        rx0, ry0, rx1, ry1 = 1.0 - dx1, dy0, 1.0 - dx0, dy1
    elif orientation == 3:
        rx0, ry0, rx1, ry1 = 1.0 - dx1, 1.0 - dy1, 1.0 - dx0, 1.0 - dy0
    elif orientation == 4:
        rx0, ry0, rx1, ry1 = dx0, 1.0 - dy1, dx1, 1.0 - dy0
    elif orientation == 5:
        rx0, ry0, rx1, ry1 = dy0, dx0, dy1, dx1
    elif orientation == 6:
        rx0, ry0, rx1, ry1 = dy0, 1.0 - dx1, dy1, 1.0 - dx0
    elif orientation == 7:
        rx0, ry0, rx1, ry1 = 1.0 - dy1, 1.0 - dx1, 1.0 - dy0, 1.0 - dx0
    elif orientation == 8:
        rx0, ry0, rx1, ry1 = 1.0 - dy1, dx0, 1.0 - dy0, dx1
    else:
        rx0, ry0, rx1, ry1 = dx0, dy0, dx1, dy1

    px0 = max(0, min(raw_w - 2, int(math.floor(rx0 * raw_w))))
    py0 = max(0, min(raw_h - 2, int(math.floor(ry0 * raw_h))))
    px1 = max(px0 + 2, min(raw_w, int(math.ceil(rx1 * raw_w))))
    py1 = max(py0 + 2, min(raw_h, int(math.ceil(ry1 * raw_h))))
    return px0, py0, px1, py1


def _crop_native_raster_region(
    path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
) -> Image.Image:
    """Crop a bounded-resolution ROI before full-frame color conversion or output scaling."""
    ensure_heif_registered()
    file_size = path.stat().st_size
    if file_size > _MAX_RASTER_FILE_BYTES:
        raise ValueError(
            f"Raster file {path.name} ({file_size:,} bytes) exceeds safe culling size budget ({_MAX_RASTER_FILE_BYTES:,} bytes)."
        )

    def _crop_opened(opened: Image.Image) -> Image.Image:
        raw_w, raw_h = opened.size
        fmt = (opened.format or "").upper()
        _enforce_raster_pixel_budget(raw_w, raw_h, fmt)
        if _is_high_bit_depth_raster(path, opened):
            working = read_working_srgb(path)
            if max(raw_w, raw_h) > _MAX_EYE_CROP_DECODE_EDGE:
                working = working.resized(_MAX_EYE_CROP_DECODE_EDGE)
            rgb_img = working.to_image()
            rw, rh = rgb_img.size
            px0, py0, px1, py1 = _map_display_norm_box_to_raw_pixels(rw, rh, 1, x, y, w, h)
            return rgb_img.crop((px0, py0, px1, py1))

        if fmt in {"JPEG", "MPO"} and max(raw_w, raw_h) > _MAX_EYE_CROP_DECODE_EDGE:
            opened.draft("RGB", (_MAX_EYE_CROP_DECODE_EDGE, _MAX_EYE_CROP_DECODE_EDGE))
            opened.load()
            raw_w, raw_h = opened.size

        exif = opened.getexif()
        orientation = int(exif.get(274, 1) or 1)
        icc = opened.info.get("icc_profile")
        interop_r03 = False
        if not icc:
            with contextlib.suppress(Exception):
                interop_r03 = exif.get_ifd(ExifTags.IFD.Interop).get(1) == "R03"
        px0, py0, px1, py1 = _map_display_norm_box_to_raw_pixels(
            raw_w, raw_h, orientation, x, y, w, h
        )
        region = opened.crop((px0, py0, px1, py1))
        transpose_method = _ORIENTATION_TO_TRANSPOSE.get(orientation)
        if transpose_method is not None:
            region = region.transpose(transpose_method)
        region.info.pop("exif", None)
        if icc:
            region.info["icc_profile"] = icc
            return _convert_opened_to_srgb(region)
        rgb_crop = region.convert("RGB")
        if interop_r03:
            return _adobe_rgb_to_srgb(rgb_crop)
        return rgb_crop

    try:
        with Image.open(path) as probe:
            return _crop_opened(probe)
    except Image.DecompressionBombError as exc:
        raise ValueError("Image pixel dimensions exceed safe decompression budget.") from exc
    except (OSError, UnidentifiedImageError):
        fallback = _bounded_open_raster_fallback(path)
        return _crop_opened(fallback)


def _finalize_crop_bytes(cropped: Image.Image, max_edge: int, fmt: Literal["jpeg", "webp"]) -> bytes:
    cw, ch = cropped.size
    if max(cw, ch) > max_edge:
        scale = max_edge / float(max(cw, ch))
        cropped = cropped.resize(
            (max(1, round(cw * scale)), max(1, round(ch * scale))),
            Image.Resampling.LANCZOS,
        )
    buf = BytesIO()
    if fmt == "webp":
        cropped.save(buf, format="WEBP", quality=92, icc_profile=SRGB_ICC)
    else:
        cropped.save(buf, format="JPEG", quality=92, icc_profile=SRGB_ICC)
    return buf.getvalue()


async def _decode_native_source_for_crop(
    path: Path,
    *,
    darktable: DarktableAdapter | None = None,
) -> Image.Image:
    """Decode bounded high-res source PIL image within safe pixel/depth budgets for loupe cropping."""
    ext = path.suffix.lower()
    if ext in _SUPPORTED_RAW:
        img, _ = await _decode_raw_bounded_pil(
            path, darktable=darktable, max_edge=_MAX_EYE_CROP_DECODE_EDGE
        )
        return img

    return await asyncio.to_thread(
        _read_bounded_raster_rgb, path, max_edge=_MAX_EYE_CROP_DECODE_EDGE
    )



def hash_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest read-only."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
