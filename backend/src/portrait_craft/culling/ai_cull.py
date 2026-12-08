"""Commercial-grade local AI Smart Culling engine (zero extra non-commercial weights)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal
from uuid import uuid4

import cv2
import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.core.color import (
    SRGB_ICC,
    _adobe_rgb_to_srgb,
    _convert_opened_to_srgb,
    _open_with_fallback,
    ensure_heif_registered,
)
from portrait_craft.core.precision import read_working_srgb
from portrait_craft.core.security import PathGuard
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, FaceAnalyzer, Landmarks, RGBImage

EyeStatus = Literal["open", "squint", "closed"]
FocusStatus = Literal["sharp", "soft", "blurry"]
BurstRole = Literal["recommended_best", "backup", "reject_candidate"]
CullStrategy = Literal[
    "best_per_burst",
    "strict",
    "balanced",
    "keep_above_score",
    "reject_blinks_and_blur",
]

_SUPPORTED_RAW = frozenset({".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf", ".rw2"})
_SUPPORTED_RASTER = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif"})
_SUPPORTED_IMAGE = _SUPPORTED_RAW | _SUPPORTED_RASTER

_EXIF_DT_FMT = "%Y:%m:%d %H:%M:%S"
_NATURAL_NUM_RE = re.compile(r"(\d+)")

# Bounded resolution / memory budgets for commercial high-megapixel & multi-face photos
_MAX_SOURCE_IMAGE_PIXELS = 160_000_000
_MAX_LOSSLESS_SOURCE_PIXELS = 50_000_000
_MAX_RASTER_FILE_BYTES = 192 * 1024 * 1024
_MAX_RASTER_FALLBACK_BYTES = 64 * 1024 * 1024
_MAX_RAW_FILE_BYTES = 256 * 1024 * 1024
_MAX_RAW_PREVIEW_BYTES = 32 * 1024 * 1024
_RAW_SCAN_CHUNK_BYTES = 1024 * 1024
_MAX_CULL_WORK_EDGE = 3840
_MAX_EYE_CROP_DECODE_EDGE = 6144
_CULL_DETECTION_MAX_EDGE = 1600
_CULL_TINY_FACE_MAX_EDGE = 2400
_ROI_SHARPNESS_MAX_EDGE = 480
_CENTER_FALLBACK_MAX_EDGE = 960
_MAX_CROP_SOURCE_CACHE_ITEMS = 4
_MAX_CROP_SOURCE_CACHE_PIXELS = 25_000_000
_MAX_CROP_SOURCE_CACHE_BYTES = 96 * 1024 * 1024

_ORIENTATION_TO_TRANSPOSE: dict[int, Image.Transpose] = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}

# MediaPipe 468/478 landmark indices for EAR, gaze, pose, and mouth expressions
_RIGHT_EYE_6 = (33, 133, 160, 144, 158, 153)
_LEFT_EYE_6 = (362, 263, 385, 380, 387, 373)
_RIGHT_EYE_RING = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_LEFT_EYE_RING = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
_RIGHT_IRIS = (469, 470, 471, 472)
_LEFT_IRIS = (474, 475, 476, 477)

from pydantic import BaseModel, Field  # noqa: E402


class FaceCullMetrics(BaseModel):
    """Per-face culling diagnostics using local MediaPipe 478 landmarks."""

    face_index: int
    label: str
    face_box: list[float] = Field(min_length=4, max_length=4)
    eye_crop_box: list[float] = Field(min_length=4, max_length=4)
    left_eye_box: list[float] = Field(min_length=4, max_length=4)
    right_eye_box: list[float] = Field(min_length=4, max_length=4)
    ear_left: float
    ear_right: float
    ear_effective: float
    eye_status: EyeStatus
    pupil_contrast: float
    eye_sharpness: float
    focus_status: FocusStatus
    smile_score: float
    mouth_open_ratio: float
    awkward_mouth: bool
    gaze_score: float
    overexposed_ratio: float
    underexposed_ratio: float
    edge_clipped: bool
    yaw_deg: float
    pitch_deg: float
    face_score: float
    issues: list[str] = Field(default_factory=list)


class PhotoCullAnalysis(BaseModel):
    """Structured AI Smart Culling score and burst placement for one photo."""

    path: str
    filename: str
    is_raw: bool = False
    width: int = 0
    height: int = 0
    captured_at: str | None = None
    overall_score: float
    eye_open_score: float
    focus_score: float
    expression_score: float
    exposure_composition_score: float
    face_count: int
    closed_eye_faces: list[int] = Field(default_factory=list)
    blurry_eye_faces: list[int] = Field(default_factory=list)
    awkward_mouth_faces: list[int] = Field(default_factory=list)
    has_closed_eye: bool = False
    has_blurry_eye: bool = False
    has_awkward_mouth: bool = False
    manual_best: bool = False
    burst_group_id: str = "group_1"
    burst_rank: int = 1
    burst_role: BurstRole = "recommended_best"
    recommended_flag: Literal["keep", "reject", "none"] = "keep"
    recommended_rating: int = Field(default=4, ge=0, le=5)
    recommendation_reason: str = ""
    tags: list[str] = Field(default_factory=list)
    faces: list[FaceCullMetrics] = Field(default_factory=list)
    cached: bool = False
    duration_ms: float = 0.0


class BurstGroup(BaseModel):
    """Time- and similarity-clustered burst sequence with recommended champion."""

    group_id: str
    label: str
    photo_paths: list[str]
    best_path: str
    backup_paths: list[str] = Field(default_factory=list)
    reject_paths: list[str] = Field(default_factory=list)
    reason: str
    avg_score: float
    is_burst: bool


class CullReportSummary(BaseModel):
    total_photos: int
    burst_groups: int
    recommended_keep: int
    recommended_reject: int
    closed_eye_count: int
    blurry_count: int
    avg_score: float


class CullAnalyzeReport(BaseModel):
    target: str
    photos: list[PhotoCullAnalysis]
    groups: list[BurstGroup]
    summary: CullReportSummary
    duration_ms: float


class CullingDecisionSnapshot(BaseModel):
    flag: Literal["none", "keep", "reject"] = "none"
    rating: int = Field(default=0, ge=0, le=5)


class CullApplyResponse(BaseModel):
    strategy: str
    updated: dict[str, CullingDecisionSnapshot]
    previous_snapshot: dict[str, CullingDecisionSnapshot]
    applied_count: int
    kept_count: int
    rejected_count: int


class CullAnalyzeJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    completed: int
    total: int
    current_file: str | None = None
    error: str | None = None
    report: CullAnalyzeReport | None = None


@dataclass(slots=True)
class _VisualSignature:
    dhash: int
    phash: int
    hist: NDArray[np.float32]
    face_centers: list[tuple[float, float]]
    captured_ts: float | None
    mtime_ns: int
    filename: str


def _natural_sort_key(name: str) -> tuple[Any, ...]:
    parts = _NATURAL_NUM_RE.split(name.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _clamp100(value: float) -> float:
    return round(max(0.0, min(100.0, float(value))), 1)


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
        if pw * ph > _MAX_SOURCE_IMAGE_PIXELS:
            raise ValueError(
                f"Embedded preview ({pw}x{ph}) exceeds safe culling pixel limit ({_MAX_SOURCE_IMAGE_PIXELS:,} px)."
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
                if len(buf) > _MAX_RAW_PREVIEW_BYTES:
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
            if cand_len <= _MAX_RAW_PREVIEW_BYTES:
                cand = bytes(buf[:cand_len])
                try:
                    with Image.open(BytesIO(cand)) as cand_im:
                        cand_im.load()
                        w, h = cand_im.size
                        if w * h <= _MAX_SOURCE_IMAGE_PIXELS and w * h > best_area:
                            best_area = w * h
                            best_cand = cand
                except Exception:
                    pass
            del buf[:3]

    with raw_path.open("rb") as fh:
        while attempts < max_attempts:
            chunk = fh.read(_RAW_SCAN_CHUNK_BYTES)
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
    if file_size > _MAX_RAW_FILE_BYTES:
        raise ValueError(
            f"RAW file {raw_path.name} ({file_size:,} bytes) exceeds safe culling size budget ({_MAX_RAW_FILE_BYTES:,} bytes)."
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
                    1024 < len_val <= _MAX_RAW_PREVIEW_BYTES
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
    limit = _MAX_SOURCE_IMAGE_PIXELS if fmt in {"JPEG", "MPO"} else _MAX_LOSSLESS_SOURCE_PIXELS
    if pixels > limit:
        raise ValueError(
            f"Image dimensions ({pw}x{ph}) exceed safe culling pixel limit ({limit:,} px)."
        )


def _bounded_open_raster_fallback(path: Path) -> Image.Image:
    file_size = path.stat().st_size
    if file_size > _MAX_RASTER_FALLBACK_BYTES:
        raise ValueError(
            f"Malformed raster {path.name} ({file_size:,} bytes) exceeds safe culling size budget ({_MAX_RASTER_FALLBACK_BYTES:,} bytes)."
        )
    return _open_with_fallback(path, max_fallback_bytes=_MAX_RASTER_FALLBACK_BYTES)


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
    preview, captured = await asyncio.to_thread(_extract_raw_preview_and_exif, path)
    if preview is not None and max(preview.size) >= 640:
        resized = await asyncio.to_thread(_resize_pil_max_edge, preview, max_edge)
        return resized, captured
    if darktable is not None and darktable.discover_cli() is not None:
        with TemporaryDirectory(prefix="portrait-craft-cull-raw-") as tmpdir:
            out_tif = Path(tmpdir) / f"{path.stem}.tif"
            developed = await darktable.develop_to_tiff(path, out_tif)
            img = await asyncio.to_thread(_read_bounded_raster_rgb, developed, max_edge=max_edge)
            return img, captured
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


def _estimate_head_pose(landmarks: Landmarks) -> tuple[float, float]:
    """Estimate approximate yaw & pitch degrees from 2D FaceMesh landmarks."""
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]
    nose_tip = landmarks[1]
    glabella = landmarks[6]
    chin = landmarks[152]

    cheek_span = max(4.0, float(np.linalg.norm(right_cheek - left_cheek)))
    mid_cheek_x = 0.5 * float(left_cheek[0] + right_cheek[0])
    yaw_ratio = max(-1.0, min(1.0, (float(nose_tip[0]) - mid_cheek_x) / (0.5 * cheek_span)))
    # 2D nose protrusion exaggerates lateral ratio; scale to match real 3D yaw angle (~0..55 deg)
    yaw_deg = math.degrees(math.asin(yaw_ratio * 0.72))

    face_h = max(4.0, float(chin[1] - glabella[1]))
    nose_rel_y = (float(nose_tip[1]) - float(glabella[1])) / face_h
    # Neutral frontal face has nose tip ~0.44 of glabella-chin span
    pitch_deg = max(-45.0, min(45.0, (nose_rel_y - 0.44) * 95.0))
    return round(yaw_deg, 1), round(pitch_deg, 1)


def _eye_ear_6pt(landmarks: Landmarks, indices: tuple[int, int, int, int, int, int]) -> float:
    p0, p3, p1, p5, p2, p4 = (landmarks[idx] for idx in indices)
    horiz = max(1e-3, float(np.linalg.norm(p0 - p3)))
    v1 = float(np.linalg.norm(p1 - p5))
    v2 = float(np.linalg.norm(p2 - p4))
    # Include center lid landmarks for 468+ stability when available
    return (v1 + v2) / (2.0 * horiz)


def _eye_bbox_norm(
    landmarks: Landmarks,
    indices: tuple[int, ...],
    width: int,
    height: int,
    *,
    pad_x_ratio: float = 0.35,
    pad_y_ratio: float = 0.85,
) -> tuple[float, float, float, float]:
    pts = landmarks[list(indices)]
    x0, y0 = np.min(pts, axis=0)
    x1, y1 = np.max(pts, axis=0)
    ew = max(4.0, float(x1 - x0))
    eh = max(3.0, float(y1 - y0))
    cx = 0.5 * float(x0 + x1)
    cy = 0.5 * float(y0 + y1)
    box_w = max(ew * (1.0 + 2.0 * pad_x_ratio), eh * 1.8)
    box_h = max(eh * (1.0 + 2.0 * pad_y_ratio), ew * 0.65)
    nx0 = _clamp01((cx - 0.5 * box_w) / max(1, width))
    ny0 = _clamp01((cy - 0.5 * box_h) / max(1, height))
    nx1 = _clamp01((cx + 0.5 * box_w) / max(1, width))
    ny1 = _clamp01((cy + 0.5 * box_h) / max(1, height))
    return (nx0, ny0, max(0.005, nx1 - nx0), max(0.005, ny1 - ny0))


def _combined_eyes_crop_box(
    left_box: tuple[float, float, float, float],
    right_box: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x0 = min(left_box[0], right_box[0])
    y0 = min(left_box[1], right_box[1])
    x1 = max(left_box[0] + left_box[2], right_box[0] + right_box[2])
    y1 = max(left_box[1] + left_box[3], right_box[1] + right_box[3])
    w = max(0.02, x1 - x0)
    h = max(0.015, y1 - y0)
    pad_x = w * 0.10
    pad_y = max(h * 0.28, w * 0.08)
    cx0 = _clamp01(x0 - pad_x)
    cy0 = _clamp01(y0 - pad_y)
    cx1 = _clamp01(x1 + pad_x)
    cy1 = _clamp01(y1 + pad_y)
    return (round(cx0, 5), round(cy0, 5), round(max(0.02, cx1 - cx0), 5), round(max(0.015, cy1 - cy0), 5))


def _extract_roi_gray_f32(
    rgb: RGBImage,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    max_edge: int = _ROI_SHARPNESS_MAX_EDGE,
) -> NDArray[np.float32]:
    """Convert only a bounded local ROI crop to float32 luma (avoids full-frame allocation)."""
    h, w = rgb.shape[:2]
    cx0 = max(0, min(w, x0))
    cy0 = max(0, min(h, y0))
    cx1 = max(cx0, min(w, x1))
    cy1 = max(cy0, min(h, y1))
    roi = rgb[cy0:cy1, cx0:cx1]
    rh, rw = roi.shape[:2]
    if rh <= 0 or rw <= 0:
        return np.empty((0, 0), dtype=np.float32)
    max_dim = max(rh, rw)
    if max_dim > max_edge:
        scale = max_edge / float(max_dim)
        roi = cv2.resize(
            roi,
            (max(1, round(rw * scale)), max(1, round(rh * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _compute_pupil_contrast(
    rgb: RGBImage,
    landmarks: Landmarks,
    indices: tuple[int, ...],
) -> float:
    h, w = rgb.shape[:2]
    pts = landmarks[list(indices)]
    x0 = max(0, int(math.floor(float(np.min(pts[:, 0])))))
    x1 = min(w, int(math.ceil(float(np.max(pts[:, 0])))) + 1)
    y0 = max(0, int(math.floor(float(np.min(pts[:, 1])))))
    y1 = min(h, int(math.ceil(float(np.max(pts[:, 1])))) + 1)
    if x1 - x0 < 5 or y1 - y0 < 3:
        return 0.0
    # Expand vertically to compare pupil/eyelid contrast inside socket vs nearby lid skin
    pad_y = max(2, (x1 - x0) // 4)
    sy0 = max(0, y0 - pad_y)
    sy1 = min(h, y1 + pad_y)
    socket = _extract_roi_gray_f32(rgb, x0, sy0, x1, sy1, max_edge=_ROI_SHARPNESS_MAX_EDGE)
    sh, sw = socket.shape[:2]
    if sh <= 0 or sw <= 0 or socket.size < 12:
        return 0.0
    span_y = max(1, sy1 - sy0)
    ry0 = max(0, min(sh - 1, int(math.floor((y0 - sy0) * sh / span_y))))
    ry1 = max(ry0 + 1, min(sh, int(math.ceil((y1 - sy0) * sh / span_y))))
    patch = socket[ry0:ry1, :]
    if patch.size < 6:
        return 0.0
    p10 = float(np.percentile(patch, 12))
    p90 = float(np.percentile(socket, 88))
    mean_l = float(np.mean(socket))
    contrast = (p90 - p10) / max(24.0, mean_l + 22.0)
    return _clamp01(contrast / 0.85)


def _patch_sharpness_score(patch_gray: NDArray[np.float32]) -> float:
    """Compute brightness- and scale-normalized Tenengrad + Laplacian eye sharpness (0..100)."""
    ph, pw = patch_gray.shape[:2]
    if ph < 8 or pw < 10:
        return 0.0

    # Normalize patch scale horizontally to ~96px so 6MP/24MP/phone photos share a unified metric
    target_w = 96
    scale = target_w / float(pw)
    target_h = max(12, min(220, int(round(ph * scale))))
    if abs(scale - 1.0) > 0.08:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        norm_patch = cv2.resize(patch_gray, (target_w, target_h), interpolation=interp)
    else:
        norm_patch = patch_gray

    # Light Gaussian suppression against high-ISO sensor grain false sharpness
    denoised = cv2.GaussianBlur(norm_patch, (0, 0), 0.65)
    mean_luma = float(np.mean(denoised))
    norm_denom = max(22.0, mean_luma + 18.0)

    gx = cv2.Sobel(denoised, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(denoised, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    grad_energy = np.sqrt(gx * gx + gy * gy) / norm_denom
    top_k = max(12, grad_energy.size // 7)
    tenengrad = float(np.mean(np.partition(grad_energy.ravel(), -top_k)[-top_k:]))

    lap = np.abs(cv2.Laplacian(denoised, cv2.CV_32F, ksize=3)) / norm_denom
    lap_top = float(np.mean(np.partition(lap.ravel(), -top_k)[-top_k:]))

    combined = 0.65 * tenengrad + 0.35 * lap_top
    # Calibrated smooth curve separating crisp eye focus (72..97), soft (42..68), and blur (5..38)
    score = 100.0 * (1.0 - math.exp(-combined * 4.5))
    if combined < 0.065:
        score *= combined / 0.065
    return _clamp100(score)


def _compute_eye_sharpness_from_boxes(
    rgb: RGBImage,
    left_box: tuple[float, float, float, float],
    right_box: tuple[float, float, float, float],
    yaw_deg: float,
) -> float:
    h, w = rgb.shape[:2]

    def crop(box: tuple[float, float, float, float]) -> NDArray[np.float32]:
        x0 = max(0, int(math.floor(box[0] * w)))
        y0 = max(0, int(math.floor(box[1] * h)))
        x1 = min(w, int(math.ceil((box[0] + box[2]) * w)))
        y1 = min(h, int(math.ceil((box[1] + box[3]) * h)))
        return _extract_roi_gray_f32(rgb, x0, y0, x1, y1, max_edge=_ROI_SHARPNESS_MAX_EDGE)

    s_left = _patch_sharpness_score(crop(left_box))
    s_right = _patch_sharpness_score(crop(right_box))
    # For turned profile shots, the near-camera eye carries true focus more than the foreshortened eye
    if abs(yaw_deg) >= 24.0:
        return round(0.75 * max(s_left, s_right) + 0.25 * min(s_left, s_right), 1)
    return round(0.60 * max(s_left, s_right) + 0.40 * min(s_left, s_right), 1)


def _compute_center_subject_sharpness_and_luma(rgb: RGBImage) -> tuple[float, float]:
    """Bounded fallback sharpness and mean luma on central subject region when no faces exist."""
    h, w = rgb.shape[:2]
    y0, y1 = int(h * 0.22), int(h * 0.78)
    x0, x1 = int(w * 0.22), int(w * 0.78)
    roi = _extract_roi_gray_f32(rgb, x0, y0, x1, y1, max_edge=_CENTER_FALLBACK_MAX_EDGE)
    if roi.size < 64:
        return 50.0, 128.0
    mean_luma = float(np.mean(roi))
    # Divide into 3x3 blocks and take top-3 sharpest blocks (ignores bokeh corners)
    blocks: list[float] = []
    bh, bw = max(16, roi.shape[0] // 3), max(16, roi.shape[1] // 3)
    for r in range(3):
        for c in range(3):
            patch = roi[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            if patch.shape[0] >= 12 and patch.shape[1] >= 12:
                blocks.append(_patch_sharpness_score(patch))
    if not blocks:
        return _patch_sharpness_score(roi), mean_luma
    blocks.sort(reverse=True)
    top = blocks[: max(1, min(3, len(blocks)))]
    return round(float(sum(top) / len(top)), 1), mean_luma


def _compute_expression_and_gaze(
    landmarks: Landmarks,
    yaw_deg: float,
    eye_status: EyeStatus,
) -> tuple[float, float, bool, float]:
    """Compute smile_score, mouth_open_ratio, awkward_mouth, and gaze_score."""
    left_corner = landmarks[61]
    right_corner = landmarks[291]
    upper_inner = landmarks[13]
    lower_inner = landmarks[14]
    left_inner = landmarks[78]
    right_inner = landmarks[308]

    mouth_w = max(4.0, float(np.linalg.norm(right_corner - left_corner)))
    inner_w = max(3.0, float(np.linalg.norm(right_inner - left_inner)))
    inner_h = float(np.linalg.norm(upper_inner - lower_inner))
    cheek_w = max(mouth_w * 1.4, float(np.linalg.norm(landmarks[454] - landmarks[234])))
    face_h = max(mouth_w * 1.4, float(np.linalg.norm(landmarks[152] - landmarks[6])))

    mouth_open_ratio = round(inner_h / max(1.0, mouth_w), 3)
    inner_open_face = inner_h / face_h

    # Corner lift relative to mid-lip center (negative Y is higher on image)
    mid_lip_y = 0.5 * float(upper_inner[1] + lower_inner[1])
    avg_corner_y = 0.5 * float(left_corner[1] + right_corner[1])
    corner_lift = (mid_lip_y - avg_corner_y) / mouth_w
    width_ratio = mouth_w / cheek_w

    # Natural neutral mouth width_ratio ~ 0.34..0.38, corner_lift ~ 0.00; smile lifts & widens
    smile_raw = (
        50.0
        + (corner_lift - 0.015) * 320.0
        + (width_ratio - 0.37) * 180.0
    )
    smile_score = _clamp100(smile_raw)

    # Detect mid-speech / awkward open mouth: tall opening without wide symmetric smile
    aspect_open = inner_h / inner_w
    awkward_mouth = bool(
        (aspect_open > 0.27 or inner_open_face > 0.068)
        and (smile_score < 58.0 or aspect_open > 0.42)
    )

    # Gaze score using MediaPipe 478 iris centers when available
    gaze_score = 78.0
    if len(landmarks) >= 478 and eye_status != "closed":
        r_iris = np.mean(landmarks[list(_RIGHT_IRIS)], axis=0)
        l_iris = np.mean(landmarks[list(_LEFT_IRIS)], axis=0)

        def _iris_center_offset(
            iris_pt: NDArray[np.float32],
            outer_pt: NDArray[np.float32],
            inner_pt: NDArray[np.float32],
        ) -> float:
            axis = inner_pt - outer_pt
            length = max(2.0, float(np.linalg.norm(axis)))
            unit = axis / length
            proj = float(np.dot(iris_pt - outer_pt, unit)) / length
            return abs(proj - 0.5)

        r_off = _iris_center_offset(r_iris, landmarks[33], landmarks[133])
        l_off = _iris_center_offset(l_iris, landmarks[362], landmarks[263])
        mean_off = 0.5 * (r_off + l_off)
        yaw_penalty = max(0.0, abs(yaw_deg) - 14.0) * 0.85
        gaze_score = _clamp100(100.0 - mean_off * 185.0 - yaw_penalty)
    elif eye_status == "closed":
        gaze_score = 20.0
    else:
        gaze_score = _clamp100(92.0 - max(0.0, abs(yaw_deg) - 12.0) * 1.4)

    return smile_score, mouth_open_ratio, awkward_mouth, gaze_score


def _compute_face_exposure_and_clipping_from_det(
    det_rgb: RGBImage,
    det_face: AnalyzedFace,
) -> tuple[float, float, bool]:
    dh, dw = det_rgb.shape[:2]
    x0 = max(0, min(dw, det_face.bounds[0]))
    y0 = max(0, min(dh, det_face.bounds[1]))
    x1 = max(x0, min(dw, det_face.bounds[2]))
    y1 = max(y0, min(dh, det_face.bounds[3]))
    face_rgb = det_rgb[y0:y1, x0:x1]
    skin_patch = det_face.skin_mask[y0:y1, x0:x1]
    if skin_patch.shape[:2] == face_rgb.shape[:2] and face_rgb.size > 0:
        skin_mask = skin_patch > 96
        pixels = face_rgb[skin_mask] if np.any(skin_mask) else face_rgb.reshape(-1, 3)
    elif face_rgb.size > 0:
        pixels = face_rgb.reshape(-1, 3)
    else:
        return 0.0, 0.0, False

    if pixels.size == 0:
        return 0.0, 0.0, False

    max_ch = np.max(pixels, axis=1)
    luma = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
    over_ratio = float(np.mean((max_ch >= 251) | (luma >= 245)))
    under_ratio = float(np.mean(luma <= 26))

    oval = det_face.landmarks[list(FACE_OVAL)]
    margin = max(2.0, min(dw, dh) * 0.008)
    edge_clipped = bool(
        float(np.min(oval[:, 0])) <= margin
        or float(np.min(oval[:, 1])) <= margin
        or float(np.max(oval[:, 0])) >= dw - 1 - margin
        or float(np.max(oval[:, 1])) >= dh - 1 - margin
    )
    return round(over_ratio, 3), round(under_ratio, 3), edge_clipped


def _resize_rgb_max_edge(rgb: RGBImage, max_edge: int) -> RGBImage:
    h, w = rgb.shape[:2]
    max_side = max(h, w)
    if max_side <= max_edge:
        return rgb
    scale = max_edge / float(max_side)
    return cv2.resize(
        rgb,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def analyze_photo_array(
    path: str,
    rgb: RGBImage,
    face_analyzer: FaceAnalyzer,
    *,
    captured_at: datetime | None = None,
    is_raw: bool = False,
    cached: bool = False,
) -> tuple[PhotoCullAnalysis, _VisualSignature]:
    """Analyze one decoded image using bounded detection views and local eye ROIs."""
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]

    # Always run 478-landmark detection on bounded downsampled views (<=1600px, retry <=2400px)
    # Never resize per-face skin masks back to full native (w, h) or allocate full-frame float32 gray.
    det_img = _resize_rgb_max_edge(rgb, _CULL_DETECTION_MAX_EDGE)
    det_faces = face_analyzer.analyze(det_img)
    need_retry = (
        max(h, w) > _CULL_DETECTION_MAX_EDGE
        and (
            not det_faces
            or max((f.bounds[2] - f.bounds[0]) / float(max(1, det_img.shape[1])) for f in det_faces) < 0.11
        )
    )
    if need_retry:
        retry_img = _resize_rgb_max_edge(rgb, _CULL_TINY_FACE_MAX_EDGE)
        retry_faces = face_analyzer.analyze(retry_img)
        if retry_faces or not det_faces:
            det_img = retry_img
            det_faces = retry_faces

    dh, dw = det_img.shape[:2]
    inv = np.array([w / float(max(1, dw)), h / float(max(1, dh))], dtype=np.float32)

    prepared_faces: list[tuple[Landmarks, tuple[int, int, int, int], AnalyzedFace]] = []
    for f in det_faces:
        lm_native = f.landmarks * inv
        bx0 = max(0, int(round(f.bounds[0] * inv[0])))
        by0 = max(0, int(round(f.bounds[1] * inv[1])))
        bx1 = min(w, int(round(f.bounds[2] * inv[0])))
        by1 = min(h, int(round(f.bounds[3] * inv[1])))
        prepared_faces.append((lm_native, (bx0, by0, bx1, by1), f))

    # Sort faces left-to-right (and largest first if nearly aligned) for deterministic labeling
    prepared_faces.sort(
        key=lambda item: (round((item[1][0] + item[1][2]) * 0.5 / max(1, w), 2), -(item[1][2] - item[1][0]))
    )

    face_metrics: list[FaceCullMetrics] = []
    closed_faces: list[int] = []
    blurry_faces: list[int] = []
    awkward_faces: list[int] = []

    for idx, (lm, face_bounds, det_face) in enumerate(prepared_faces):
        yaw_deg, pitch_deg = _estimate_head_pose(lm)
        cos_yaw = max(0.55, math.cos(math.radians(min(55.0, abs(yaw_deg)))))

        ear_right_raw = _eye_ear_6pt(lm, _RIGHT_EYE_6)
        ear_left_raw = _eye_ear_6pt(lm, _LEFT_EYE_6)

        # Horizontal foreshortening inflates raw EAR on turned faces; downward pitch reduces it slightly
        pitch_comp = 1.0 + max(-0.18, min(0.18, pitch_deg * 0.004))
        ear_right = round(ear_right_raw * (0.65 + 0.35 * cos_yaw) * pitch_comp, 3)
        ear_left = round(ear_left_raw * (0.65 + 0.35 * cos_yaw) * pitch_comp, 3)

        if abs(yaw_deg) >= 26.0:
            # Side profile: rely primarily on the near-camera eye (higher width / visibility)
            ear_effective = round(max(ear_right, ear_left) * 0.8 + min(ear_right, ear_left) * 0.2, 3)
        else:
            ear_effective = round(0.5 * (ear_right + ear_left), 3)

        c_right = _compute_pupil_contrast(rgb, lm, _RIGHT_EYE_RING)
        c_left = _compute_pupil_contrast(rgb, lm, _LEFT_EYE_RING)
        pupil_contrast = round(0.5 * (c_right + c_left), 3)

        left_box = _eye_bbox_norm(lm, _LEFT_EYE_RING, w, h)
        right_box = _eye_bbox_norm(lm, _RIGHT_EYE_RING, w, h)
        eye_crop_box = _combined_eyes_crop_box(left_box, right_box)

        eye_sharpness = _compute_eye_sharpness_from_boxes(rgb, left_box, right_box, yaw_deg)
        if eye_sharpness >= 58.0:
            focus_status: FocusStatus = "sharp"
        elif eye_sharpness >= 36.0:
            focus_status = "soft"
        else:
            focus_status = "blurry"

        # Precompute smile before finalizing squint vs closed
        smile_score, mouth_open_ratio, awkward_mouth, _ = _compute_expression_and_gaze(
            lm, yaw_deg, "open"
        )

        # Single-eye wink/blink on frontal faces also flags closed
        min_eye = min(ear_right, ear_left)
        single_eye_blink = abs(yaw_deg) < 25.0 and min_eye < 0.135
        if ear_effective < 0.165 or (ear_effective < 0.190 and pupil_contrast < 0.18) or single_eye_blink:
            eye_status: EyeStatus = "closed"
        elif ear_effective < 0.225 and (smile_score >= 52.0 or pupil_contrast >= 0.25):
            eye_status = "squint"
        else:
            eye_status = "open"

        _, _, _, gaze_score = _compute_expression_and_gaze(lm, yaw_deg, eye_status)
        over_ratio, under_ratio, edge_clipped = _compute_face_exposure_and_clipping_from_det(
            det_img, det_face
        )

        # Face sub-scores
        if eye_status == "open":
            eye_open_comp = _clamp100(86.0 + min(14.0, (ear_effective - 0.22) * 95.0))
        elif eye_status == "squint":
            eye_open_comp = _clamp100(68.0 + (pupil_contrast - 0.2) * 25.0)
        else:
            eye_open_comp = _clamp100(max(2.0, ear_effective * 75.0))

        expr_comp = _clamp100(0.55 * max(40.0, smile_score) + 0.45 * gaze_score - (32.0 if awkward_mouth else 0.0))
        expo_comp = _clamp100(
            96.0
            - over_ratio * 110.0
            - under_ratio * 85.0
            - (18.0 if edge_clipped else 0.0)
        )

        face_score = (
            0.38 * eye_open_comp
            + 0.32 * eye_sharpness
            + 0.18 * expr_comp
            + 0.12 * expo_comp
        )
        if eye_status == "closed":
            face_score = min(face_score, 44.0)
        elif focus_status == "blurry":
            face_score = min(face_score, 49.0)
        face_score = _clamp100(face_score)

        issues: list[str] = []
        if eye_status == "closed":
            issues.append("闭眼")
            closed_faces.append(idx)
        elif eye_status == "squint":
            issues.append("微笑眯眼")
        if focus_status == "blurry":
            issues.append("眼部跑焦")
            blurry_faces.append(idx)
        elif focus_status == "soft":
            issues.append("轻微柔焦")
        if awkward_mouth:
            issues.append("张嘴抓拍")
            awkward_faces.append(idx)
        if over_ratio > 0.12:
            issues.append("面部过曝")
        if under_ratio > 0.25:
            issues.append("面部欠曝")
        if edge_clipped:
            issues.append("构图截断")

        fx0, fy0, fx1, fy1 = face_bounds
        face_box = [
            round(_clamp01(fx0 / max(1, w)), 5),
            round(_clamp01(fy0 / max(1, h)), 5),
            round(_clamp01((fx1 - fx0) / max(1, w)), 5),
            round(_clamp01((fy1 - fy0) / max(1, h)), 5),
        ]
        face_metrics.append(
            FaceCullMetrics(
                face_index=idx,
                label=f"人物 {idx + 1}",
                face_box=face_box,
                eye_crop_box=list(eye_crop_box),
                left_eye_box=[round(v, 5) for v in left_box],
                right_eye_box=[round(v, 5) for v in right_box],
                ear_left=ear_left,
                ear_right=ear_right,
                ear_effective=ear_effective,
                eye_status=eye_status,
                pupil_contrast=pupil_contrast,
                eye_sharpness=eye_sharpness,
                focus_status=focus_status,
                smile_score=smile_score,
                mouth_open_ratio=mouth_open_ratio,
                awkward_mouth=awkward_mouth,
                gaze_score=gaze_score,
                overexposed_ratio=over_ratio,
                underexposed_ratio=under_ratio,
                edge_clipped=edge_clipped,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                face_score=face_score,
                issues=issues,
            )
        )

    # Aggregate photo-level scores (group portrait rule: primary subjects' worst eye/focus pulls down photo)
    if face_metrics:
        max_face_w = max(fm.face_box[2] for fm in face_metrics)
        primary_indices = {
            fm.face_index
            for fm in face_metrics
            if fm.face_box[2] >= max_face_w * 0.45
        }
        primary_faces = [fm for fm in face_metrics if fm.face_index in primary_indices]
        closed_faces = [idx for idx in closed_faces if idx in primary_indices]
        blurry_faces = [idx for idx in blurry_faces if idx in primary_indices]
        awkward_faces = [idx for idx in awkward_faces if idx in primary_indices]

        eye_vals = [
            88.0 + min(12.0, (fm.ear_effective - 0.22) * 90.0)
            if fm.eye_status == "open"
            else (70.0 if fm.eye_status == "squint" else 8.0)
            for fm in primary_faces
        ]
        eye_open_score = _clamp100(0.72 * min(eye_vals) + 0.28 * (sum(eye_vals) / len(eye_vals)))
        focus_vals = [fm.eye_sharpness for fm in primary_faces]
        focus_score = _clamp100(0.62 * min(focus_vals) + 0.38 * (sum(focus_vals) / len(focus_vals)))

        expr_vals = [
            0.55 * max(40.0, fm.smile_score)
            + 0.45 * fm.gaze_score
            - (32.0 if fm.awkward_mouth else 0.0)
            for fm in primary_faces
        ]
        expression_score = _clamp100(0.55 * min(expr_vals) + 0.45 * (sum(expr_vals) / len(expr_vals)))

        expo_vals = [
            96.0
            - fm.overexposed_ratio * 110.0
            - fm.underexposed_ratio * 85.0
            - (18.0 if fm.edge_clipped else 0.0)
            for fm in primary_faces
        ]
        exposure_comp_score = _clamp100(sum(expo_vals) / len(expo_vals))
    else:
        focus_score, luma = _compute_center_subject_sharpness_and_luma(rgb)
        eye_open_score = 72.0
        expression_score = 68.0
        exposure_comp_score = _clamp100(92.0 - abs(luma - 128.0) * 0.35)

    overall = (
        0.38 * eye_open_score
        + 0.32 * focus_score
        + 0.18 * expression_score
        + 0.12 * exposure_comp_score
    )
    if closed_faces:
        overall = min(overall, 48.0)
    if blurry_faces:
        overall = min(overall, 52.0)
    if not face_metrics and focus_score < 36.0:
        overall = min(overall, 50.0)
    overall_score = _clamp100(overall)

    has_closed = len(closed_faces) > 0
    has_blurry = len(blurry_faces) > 0 or (not face_metrics and focus_score < 36.0)
    has_awkward = len(awkward_faces) > 0

    tags: list[str] = []
    if closed_faces:
        tags.extend(f"人物{i + 1}闭眼" for i in closed_faces[:2])
    if blurry_faces:
        tags.extend(f"人物{i + 1}跑焦" for i in blurry_faces[:2])
    elif not face_metrics and focus_score < 36.0:
        tags.append("主体跑焦")
    if awkward_faces:
        tags.append("张嘴抓拍")
    if not has_closed and face_metrics:
        if any(fm.eye_status == "squint" for fm in primary_faces):
            tags.append("微笑眯眼")
        else:
            tags.append("全员睁眼" if len(primary_faces) > 1 else "眼部睁开")
    if not has_blurry and focus_score >= 68.0:
        tags.append("眼部锐利" if face_metrics else "主体清晰")
    if face_metrics and max(fm.smile_score for fm in primary_faces) >= 62.0 and not has_awkward:
        tags.append("自然微笑")
    if face_metrics and any(fm.overexposed_ratio > 0.12 for fm in primary_faces):
        tags.append("面部过曝")
    if face_metrics and any(fm.edge_clipped for fm in primary_faces):
        tags.append("边缘截断")
    if not face_metrics:
        tags.append("无人脸回退")

    sig = _build_visual_signature(
        rgb,
        face_metrics,
        captured_at=captured_at,
        path=path,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    analysis = PhotoCullAnalysis(
        path=path,
        filename=Path(path).name,
        is_raw=is_raw,
        width=w,
        height=h,
        captured_at=captured_at.isoformat() if captured_at else None,
        overall_score=overall_score,
        eye_open_score=eye_open_score,
        focus_score=focus_score,
        expression_score=expression_score,
        exposure_composition_score=exposure_comp_score,
        face_count=len(face_metrics),
        closed_eye_faces=closed_faces,
        blurry_eye_faces=blurry_faces,
        awkward_mouth_faces=awkward_faces,
        has_closed_eye=has_closed,
        has_blurry_eye=has_blurry,
        has_awkward_mouth=has_awkward,
        tags=tags[:5],
        faces=face_metrics,
        cached=cached,
        duration_ms=elapsed_ms,
    )
    return analysis, sig


def _build_visual_signature(
    rgb: RGBImage,
    faces: list[FaceCullMetrics],
    *,
    captured_at: datetime | None,
    path: str,
) -> _VisualSignature:
    gray_small = cv2.cvtColor(
        cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2GRAY,
    )
    # 64-bit dHash from 9x8 thumbnail
    dhash_img = cv2.resize(gray_small, (9, 8), interpolation=cv2.INTER_AREA)
    dhash_bits = (dhash_img[:, 1:] > dhash_img[:, :-1]).ravel()
    dhash = 0
    for bit in dhash_bits:
        dhash = (dhash << 1) | int(bool(bit))

    # 64-bit DCT pHash from top-left 8x8 low frequencies (excluding DC)
    dct = cv2.dct(gray_small.astype(np.float32))
    low = dct[:8, :8].ravel()
    median = float(np.median(low[1:]))
    phash = 0
    for val in low:
        phash = (phash << 1) | int(float(val) > median)

    # 16x16 HS color histogram
    hsv_small = cv2.cvtColor(
        cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2HSV,
    )
    hist = cv2.calcHist([hsv_small], [0, 1], None, [16, 16], [0, 180, 0, 256]).astype(np.float32)
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)

    centers = [
        (fm.face_box[0] + 0.5 * fm.face_box[2], fm.face_box[1] + 0.5 * fm.face_box[3])
        for fm in faces
    ]
    mtime_ns = 0
    with contextlib.suppress(OSError):
        mtime_ns = Path(path).stat().st_mtime_ns

    return _VisualSignature(
        dhash=dhash,
        phash=phash,
        hist=hist.ravel(),
        face_centers=centers,
        captured_ts=captured_at.timestamp() if captured_at else None,
        mtime_ns=mtime_ns,
        filename=Path(path).name,
    )


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _hist_similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    # Histogram intersection in [0, 1]
    return float(np.sum(np.minimum(a, b)))


def _face_layout_close(
    centers_a: list[tuple[float, float]],
    centers_b: list[tuple[float, float]],
) -> bool:
    if not centers_a or len(centers_a) != len(centers_b):
        return False
    dists = [math.hypot(ax - bx, ay - by) for (ax, ay), (bx, by) in zip(centers_a, centers_b, strict=True)]
    return max(dists) < 0.22


def _same_burst_pair(sig_a: _VisualSignature, sig_b: _VisualSignature) -> bool:
    d_dist = _hamming(sig_a.dhash, sig_b.dhash)
    p_dist = _hamming(sig_a.phash, sig_b.phash)
    h_sim = _hist_similarity(sig_a.hist, sig_b.hist)
    face_match = _face_layout_close(sig_a.face_centers, sig_b.face_centers)

    if sig_a.captured_ts is not None and sig_b.captured_ts is not None:
        dt = abs(sig_b.captured_ts - sig_a.captured_ts)
        if dt <= 4.5 and (h_sim >= 0.62 or d_dist <= 22 or face_match):
            return True
        return bool(dt <= 14.0 and ((h_sim >= 0.72 and d_dist <= 20) or (face_match and h_sim >= 0.66)))

    # No EXIF timestamps (e.g. WeChat / stripped JPEGs): rely on multi-cue visual similarity
    same_face_count = len(sig_a.face_centers) == len(sig_b.face_centers)
    if d_dist <= 18 and h_sim >= 0.70:
        return True
    if p_dist <= 14 and h_sim >= 0.74:
        return True
    if same_face_count and len(sig_a.face_centers) > 0 and h_sim >= 0.65 and (d_dist <= 24 or p_dist <= 22):
        return True
    return bool(face_match and h_sim >= 0.62 and d_dist <= 24)


def _rating_for_score(score: float, *, role: BurstRole) -> int:
    if role == "reject_candidate":
        return 1 if score < 40.0 else 2
    if score >= 82.0:
        return 5
    if score >= 68.0:
        return 4
    if score >= 52.0:
        return 3
    return 2


def group_and_rank_photos(
    analyses: list[PhotoCullAnalysis],
    signatures: dict[str, _VisualSignature],
) -> tuple[list[PhotoCullAnalysis], list[BurstGroup]]:
    """Cluster analyzed photos into burst sequences and rank winners inside each burst."""
    if not analyses:
        return [], []

    ordered = sorted(
        analyses,
        key=lambda item: (
            0 if item.captured_at else 1,
            item.captured_at or "",
            _natural_sort_key(item.filename),
            item.path,
        ),
    )

    clusters: list[list[PhotoCullAnalysis]] = []
    for photo in ordered:
        sig = signatures.get(photo.path)
        if not clusters or sig is None:
            clusters.append([photo])
            continue
        last_group = clusters[-1]
        # Compare with both the previous frame and the anchor frame of current burst
        anchor_sig = signatures.get(last_group[0].path)
        prev_sig = signatures.get(last_group[-1].path)
        matches_prev = prev_sig is not None and _same_burst_pair(prev_sig, sig)
        matches_anchor = anchor_sig is not None and _same_burst_pair(anchor_sig, sig)
        if matches_prev or matches_anchor:
            last_group.append(photo)
        else:
            clusters.append([photo])

    updated_by_path: dict[str, PhotoCullAnalysis] = {}
    groups: list[BurstGroup] = []

    for g_idx, members in enumerate(clusters, start=1):
        group_id = f"burst_{g_idx}"
        is_burst = len(members) > 1
        label = f"连拍组 #{g_idx}" if is_burst else f"单拍 #{g_idx}"

        ranked = sorted(
            members,
            key=lambda p: (
                0 if p.has_closed_eye else 1,
                0 if p.has_blurry_eye else 1,
                0 if p.has_awkward_mouth else 1,
                p.overall_score,
                p.focus_score,
            ),
            reverse=True,
        )
        best = ranked[0]
        closed_peers = sum(1 for p in members if p.has_closed_eye)
        blurry_peers = sum(1 for p in members if p.has_blurry_eye)

        if is_burst:
            if not best.has_closed_eye and closed_peers == len(members) - 1 and best.face_count > 0:
                best_reason = f"组内 {len(members)} 张中唯一全员睁眼且眼部合焦最锐（锐度 {best.focus_score:.0f}）"
            elif not best.has_closed_eye and not best.has_blurry_eye:
                best_reason = f"连拍 {len(members)} 张中综合最佳（眼部锐度 {best.focus_score:.0f} · 总分 {best.overall_score:.0f}）"
            else:
                best_reason = f"组内 {len(members)} 张中相对最优，但仍存在 {', '.join(best.tags[:2])}"
        else:
            if not best.has_closed_eye and not best.has_blurry_eye:
                best_reason = f"单拍人像 · 全员睁眼且合焦清晰（总分 {best.overall_score:.0f}）"
            else:
                best_reason = f"单拍存在缺陷：{', '.join(best.tags[:2]) or '需人工复核'}"

        backup_paths: list[str] = []
        reject_paths: list[str] = []

        for rank_idx, item in enumerate(ranked, start=1):
            if rank_idx == 1 and not item.has_closed_eye and not item.has_blurry_eye:
                role: BurstRole = "recommended_best"
                rec_flag: Literal["keep", "reject", "none"] = "keep"
                reason = best_reason
            elif item.has_closed_eye or item.has_blurry_eye or item.overall_score < 52.0:
                role = "reject_candidate"
                rec_flag = "reject"
                reject_paths.append(item.path)
                if item.has_closed_eye:
                    names = "、".join(f"人物{i + 1}" for i in item.closed_eye_faces)
                    reason = f"检测到闭眼（{names}），建议弃片"
                elif item.has_blurry_eye:
                    reason = f"眼部跑焦失焦（锐度 {item.focus_score:.0f}），建议弃片"
                else:
                    reason = f"综合表现较弱（{item.overall_score:.0f} 分），建议弃片"
            elif item.has_awkward_mouth or (best.overall_score - item.overall_score > 16.0 and is_burst):
                role = "reject_candidate"
                rec_flag = "reject"
                reject_paths.append(item.path)
                reason = "非自然张嘴抓拍，综合低于组内冠军" if item.has_awkward_mouth else f"组内第 {rank_idx} 名，明显逊于同组冠军"
            else:
                role = "backup"
                rec_flag = "none"
                backup_paths.append(item.path)
                reason = f"组内优质备选（第 {rank_idx} 名 · 总分 {item.overall_score:.0f}）"

            rec_rating = _rating_for_score(item.overall_score, role=role)
            updated_by_path[item.path] = item.model_copy(
                update={
                    "burst_group_id": group_id,
                    "burst_rank": rank_idx,
                    "burst_role": role,
                    "recommended_flag": rec_flag,
                    "recommended_rating": rec_rating,
                    "recommendation_reason": reason,
                }
            )

        avg_group_score = round(sum(p.overall_score for p in members) / len(members), 1)
        group_reason = best_reason
        if is_burst and (closed_peers or blurry_peers):
            parts = []
            if closed_peers:
                parts.append(f"{closed_peers} 张闭眼")
            if blurry_peers:
                parts.append(f"{blurry_peers} 张跑焦")
            group_reason = f"{best_reason}；组内检出 {'、'.join(parts)}"

        groups.append(
            BurstGroup(
                group_id=group_id,
                label=label,
                photo_paths=[p.path for p in members],
                best_path=best.path,
                backup_paths=backup_paths,
                reject_paths=reject_paths,
                reason=group_reason,
                avg_score=avg_group_score,
                is_burst=is_burst,
            )
        )

    final_photos = [updated_by_path[p.path] for p in ordered]
    return final_photos, groups


def compute_apply_decisions(
    analyses: list[PhotoCullAnalysis],
    *,
    strategy: CullStrategy = "best_per_burst",
    current_culling: dict[str, CullingDecisionSnapshot] | None = None,
    score_threshold: float = 75.0,
    overwrite_manual: bool = False,
) -> CullApplyResponse:
    """Map AI analysis to keep/reject flags and 1-5 star ratings with full undo snapshot."""
    existing = current_culling or {}
    updated: dict[str, CullingDecisionSnapshot] = {}
    previous_snapshot: dict[str, CullingDecisionSnapshot] = {}
    kept = 0
    rejected = 0

    for item in analyses:
        prev = existing.get(item.path, CullingDecisionSnapshot())
        if not overwrite_manual and (prev.flag != "none" or prev.rating > 0):
            continue

        new_flag: Literal["none", "keep", "reject"] = "none"
        new_rating = item.recommended_rating

        if item.manual_best:
            # Unconditionally honor photographer's explicit "set as group champion" choice
            new_flag = "keep"
            new_rating = max(4, item.recommended_rating)
        elif strategy == "best_per_burst":
            if item.burst_role == "recommended_best" and not item.has_closed_eye:
                new_flag = "keep"
            elif item.burst_role == "reject_candidate":
                new_flag = "reject"
            else:
                new_flag = "none"
        elif strategy == "strict":
            if (
                item.burst_role == "recommended_best"
                and not item.has_closed_eye
                and not item.has_blurry_eye
                and item.overall_score >= max(72.0, score_threshold)
            ):
                new_flag = "keep"
            else:
                new_flag = "reject"
        elif strategy == "balanced":
            if (
                (item.burst_role == "recommended_best" and not item.has_closed_eye)
                or (item.burst_role == "backup" and item.overall_score >= 72.0)
            ):
                new_flag = "keep"
            elif item.burst_role == "reject_candidate":
                new_flag = "reject"
            else:
                new_flag = "none"
        elif strategy == "keep_above_score":
            if item.overall_score >= score_threshold and not item.has_closed_eye and not item.has_blurry_eye:
                new_flag = "keep"
            elif item.has_closed_eye or item.has_blurry_eye or item.overall_score < 50.0:
                new_flag = "reject"
        elif strategy == "reject_blinks_and_blur":
            if item.has_closed_eye or item.has_blurry_eye:
                new_flag = "reject"
            elif item.burst_role == "recommended_best":
                new_flag = "keep"
            else:
                new_flag = prev.flag
                new_rating = prev.rating

        previous_snapshot[item.path] = prev
        updated[item.path] = CullingDecisionSnapshot(flag=new_flag, rating=new_rating)
        if new_flag == "keep":
            kept += 1
        elif new_flag == "reject":
            rejected += 1

    return CullApplyResponse(
        strategy=strategy,
        updated=updated,
        previous_snapshot=previous_snapshot,
        applied_count=len(updated),
        kept_count=kept,
        rejected_count=rejected,
    )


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


class SmartCullService:
    """Thread-safe smart culling engine with file-stat caching, eye loupe cropper, and async jobs."""

    def __init__(
        self,
        *,
        path_guard: PathGuard,
        darktable: DarktableAdapter | None = None,
        face_analyzer: FaceAnalyzer | None = None,
    ) -> None:
        self.path_guard = path_guard
        self.darktable = darktable
        self._injected_analyzer = face_analyzer
        self._analyzer_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._crop_decode_locks: dict[int, asyncio.Lock] = {}
        self._jobs_lock = threading.Lock()
        self._analysis_cache: OrderedDict[tuple[str, int, int], tuple[PhotoCullAnalysis, _VisualSignature]] = (
            OrderedDict()
        )
        self._crop_source_cache: OrderedDict[tuple[str, int, int], Image.Image] = OrderedDict()
        self._crop_source_cache_bytes = 0
        self._eye_crop_cache: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._jobs: dict[str, CullAnalyzeJobStatus] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()

    def _get_crop_decode_lock(self) -> asyncio.Lock:
        loop_id = id(asyncio.get_running_loop())
        with self._cache_lock:
            lock = self._crop_decode_locks.get(loop_id)
            if lock is None:
                lock = asyncio.Lock()
                self._crop_decode_locks[loop_id] = lock
                if len(self._crop_decode_locks) > 16:
                    oldest_key = next(iter(self._crop_decode_locks))
                    if oldest_key != loop_id:
                        self._crop_decode_locks.pop(oldest_key, None)
            return lock

    def _get_face_analyzer(self) -> FaceAnalyzer:
        if self._injected_analyzer is not None:
            return self._injected_analyzer
        from portrait_craft.retouch.face import MediaPipeFaceAnalyzer

        self._injected_analyzer = MediaPipeFaceAnalyzer(
            max_faces=8,
            detection_max_side=1600,
            min_detection_confidence=0.45,
            refine_landmarks=True,
        )
        return self._injected_analyzer

    def _collect_targets(
        self,
        *,
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        max_images: int | None = None,
    ) -> tuple[str, list[tuple[str, Path]]]:
        collected: list[tuple[str, Path]] = []
        seen: set[str] = set()
        target_label = ""

        def _add_file(display_path: Path) -> None:
            if display_path.suffix.lower() not in _SUPPORTED_IMAGE:
                return
            validated = self.path_guard.validate_readable_path(
                display_path, must_exist=True, expect_dir=False
            )
            if validated.suffix.lower() not in _SUPPORTED_IMAGE:
                raise ValueError(f"Unsupported image format: {validated.suffix}")
            display_str = str(display_path)
            key = os.path.normcase(display_str)
            if key not in seen:
                seen.add(key)
                collected.append((display_str, validated))

        def _scan_dir(display_root: Path, validated_root: Path) -> None:
            stack = [display_root]
            visited_dirs: set[Path] = {validated_root}
            discovered: list[Path] = []
            while stack:
                current = stack.pop()
                for entry in current.iterdir():
                    if entry.is_dir():
                        if recursive:
                            safe_sub = self.path_guard.validate_readable_path(
                                entry, must_exist=True, expect_dir=True
                            )
                            if safe_sub not in visited_dirs:
                                visited_dirs.add(safe_sub)
                                stack.append(entry)
                    elif entry.is_file():
                        discovered.append(entry)
            for item in sorted(discovered, key=lambda p: _natural_sort_key(p.name)):
                _add_file(item)

        if folder:
            resolved_dir = self.path_guard.validate_readable_path(
                folder, must_exist=True, expect_dir=True
            )
            display_dir = Path(folder)
            target_label = str(display_dir)
            _scan_dir(display_dir, resolved_dir)

        if paths:
            for raw in paths:
                resolved = self.path_guard.validate_readable_path(raw, must_exist=True)
                display_raw = Path(raw)
                if not target_label:
                    target_label = str(display_raw if resolved.is_dir() else display_raw.parent)
                if resolved.is_dir():
                    _scan_dir(display_raw, resolved)
                else:
                    if resolved.suffix.lower() not in _SUPPORTED_IMAGE:
                        raise ValueError(f"Unsupported image format: {resolved.suffix}")
                    _add_file(display_raw)

        if not collected:
            raise ValueError("No supported portrait image files found for smart culling.")
        if max_images is not None and max_images > 0:
            collected = collected[:max_images]
        return target_label, collected

    async def _analyze_single_path(
        self,
        display_path: str,
        resolved: Path,
    ) -> tuple[PhotoCullAnalysis, _VisualSignature]:
        stat = resolved.stat()
        cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
        with self._cache_lock:
            cached = self._analysis_cache.get(cache_key)
            if cached is not None:
                self._analysis_cache.move_to_end(cache_key)
                analysis, sig = cached
                return analysis.model_copy(
                    update={
                        "path": display_path,
                        "filename": Path(display_path).name,
                        "cached": True,
                    }
                ), sig

        rgb, captured_at = await _decode_source_for_culling(resolved, darktable=self.darktable)

        def _run_analysis() -> tuple[PhotoCullAnalysis, _VisualSignature]:
            with self._analyzer_lock:
                analyzer = self._get_face_analyzer()
                return analyze_photo_array(
                    display_path,
                    rgb,
                    analyzer,
                    captured_at=captured_at,
                    is_raw=resolved.suffix.lower() in _SUPPORTED_RAW,
                    cached=False,
                )

        analysis, sig = await asyncio.to_thread(_run_analysis)
        with self._cache_lock:
            self._analysis_cache[cache_key] = (analysis, sig)
            self._analysis_cache.move_to_end(cache_key)
            while len(self._analysis_cache) > 512:
                self._analysis_cache.popitem(last=False)
        return analysis, sig

    async def analyze(
        self,
        *,
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        max_images: int | None = None,
        progress_cb: Any = None,
    ) -> CullAnalyzeReport:
        t0 = time.perf_counter()
        target_label, files = await asyncio.to_thread(
            self._collect_targets,
            folder=folder,
            paths=paths,
            recursive=recursive,
            max_images=max_images,
        )

        analyses: list[PhotoCullAnalysis] = []
        signatures: dict[str, _VisualSignature] = {}
        total = len(files)
        for index, (display_path, resolved_path) in enumerate(files):
            if progress_cb is not None:
                progress_cb(index, total, Path(display_path).name)
            analysis, sig = await self._analyze_single_path(display_path, resolved_path)
            analyses.append(analysis)
            signatures[analysis.path] = sig

        ranked_photos, groups = await asyncio.to_thread(
            group_and_rank_photos, analyses, signatures
        )
        summary = CullReportSummary(
            total_photos=len(ranked_photos),
            burst_groups=len(groups),
            recommended_keep=sum(1 for p in ranked_photos if p.recommended_flag == "keep"),
            recommended_reject=sum(1 for p in ranked_photos if p.recommended_flag == "reject"),
            closed_eye_count=sum(1 for p in ranked_photos if p.has_closed_eye),
            blurry_count=sum(1 for p in ranked_photos if p.has_blurry_eye),
            avg_score=round(
                sum(p.overall_score for p in ranked_photos) / max(1, len(ranked_photos)),
                1,
            ),
        )
        if progress_cb is not None:
            progress_cb(total, total, None)
        return CullAnalyzeReport(
            target=target_label,
            photos=ranked_photos,
            groups=groups,
            summary=summary,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    async def start_job(
        self,
        *,
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        max_images: int | None = None,
    ) -> CullAnalyzeJobStatus:
        _, files = await asyncio.to_thread(
            self._collect_targets,
            folder=folder,
            paths=paths,
            recursive=recursive,
            max_images=max_images,
        )
        job_id = uuid4().hex[:16]
        status = CullAnalyzeJobStatus(
            job_id=job_id,
            status="queued",
            completed=0,
            total=len(files),
            current_file=Path(files[0][0]).name if files else None,
        )
        with self._jobs_lock:
            self._jobs[job_id] = status
            if len(self._jobs) > 32:
                oldest = next(iter(self._jobs))
                if oldest != job_id:
                    self._jobs.pop(oldest, None)

        async def _runner() -> None:
            def _on_progress(completed: int, total: int, current_file: str | None) -> None:
                with self._jobs_lock:
                    cur = self._jobs.get(job_id)
                    if cur is not None:
                        self._jobs[job_id] = cur.model_copy(
                            update={
                                "status": "running",
                                "completed": completed,
                                "total": total,
                                "current_file": current_file,
                            }
                        )

            try:
                report = await self.analyze(
                    folder=folder,
                    paths=paths,
                    recursive=recursive,
                    max_images=max_images,
                    progress_cb=_on_progress,
                )
                with self._jobs_lock:
                    self._jobs[job_id] = CullAnalyzeJobStatus(
                        job_id=job_id,
                        status="completed",
                        completed=len(files),
                        total=len(files),
                        current_file=None,
                        report=report,
                    )
            except Exception as exc:  # pragma: no cover - defensive background guard
                with self._jobs_lock:
                    cur = self._jobs.get(job_id)
                    self._jobs[job_id] = CullAnalyzeJobStatus(
                        job_id=job_id,
                        status="failed",
                        completed=cur.completed if cur else 0,
                        total=len(files),
                        error=str(exc),
                    )

        task = asyncio.create_task(_runner())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return status

    def get_job(self, job_id: str) -> CullAnalyzeJobStatus:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise FileNotFoundError(f"Unknown culling job: {job_id}")
        return job

    async def render_eye_crop(
        self,
        raw_path: str,
        *,
        x: float,
        y: float,
        w: float,
        h: float,
        max_edge: int = 360,
        fmt: Literal["jpeg", "webp"] = "jpeg",
    ) -> bytes:
        """Render a native-pixel eye loupe crop safely with LRU caching."""
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.005 <= w <= 1.0 and 0.005 <= h <= 1.0):
            raise ValueError("Invalid normalized eye crop coordinates.")
        if not 64 <= max_edge <= 720:
            raise ValueError("eye-crop max_edge must be between 64 and 720 pixels.")

        resolved = self.path_guard.validate_readable_path(
            raw_path, must_exist=True, expect_dir=False
        )
        if resolved.suffix.lower() not in _SUPPORTED_IMAGE:
            raise ValueError(f"Unsupported image format: {resolved.suffix}")

        stat = resolved.stat()
        crop_key = (
            str(resolved),
            stat.st_mtime_ns,
            stat.st_size,
            round(x, 4),
            round(y, 4),
            round(w, 4),
            round(h, 4),
            max_edge,
            fmt,
        )
        with self._cache_lock:
            hit = self._eye_crop_cache.get(crop_key)
            if hit is not None:
                self._eye_crop_cache.move_to_end(crop_key)
                return hit

        def _crop_and_encode_pil(img: Image.Image) -> bytes:
            img_w, img_h = img.size
            px0, py0, px1, py1 = _map_display_norm_box_to_raw_pixels(
                img_w, img_h, 1, x, y, w, h
            )
            return _finalize_crop_bytes(img.crop((px0, py0, px1, py1)), max_edge, fmt)

        def _store_crop_source(img: Image.Image) -> None:
            est_bytes = img.size[0] * img.size[1] * 3
            if est_bytes > _MAX_CROP_SOURCE_CACHE_BYTES:
                return
            with self._cache_lock:
                prev = self._crop_source_cache.pop(src_key, None)
                if prev is not None:
                    self._crop_source_cache_bytes -= prev.size[0] * prev.size[1] * 3
                self._crop_source_cache[src_key] = img
                self._crop_source_cache_bytes += est_bytes
                self._crop_source_cache.move_to_end(src_key)
                while (
                    len(self._crop_source_cache) > _MAX_CROP_SOURCE_CACHE_ITEMS
                    or self._crop_source_cache_bytes > _MAX_CROP_SOURCE_CACHE_BYTES
                ):
                    _, evicted = self._crop_source_cache.popitem(last=False)
                    self._crop_source_cache_bytes = max(
                        0, self._crop_source_cache_bytes - evicted.size[0] * evicted.size[1] * 3
                    )

        src_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
        with self._cache_lock:
            source_img = self._crop_source_cache.get(src_key)
            if source_img is not None:
                self._crop_source_cache.move_to_end(src_key)

        if source_img is not None:
            encoded = await asyncio.to_thread(_crop_and_encode_pil, source_img)
        else:
            # Serialize miss decoding (prevent N concurrent requests from decoding N huge rasters)
            async with self._get_crop_decode_lock():
                with self._cache_lock:
                    source_img = self._crop_source_cache.get(src_key)
                    if source_img is not None:
                        self._crop_source_cache.move_to_end(src_key)

                if source_img is not None:
                    encoded = await asyncio.to_thread(_crop_and_encode_pil, source_img)
                elif resolved.suffix.lower() in _SUPPORTED_RAW:
                    native_img = await _decode_native_source_for_crop(
                        resolved, darktable=self.darktable
                    )
                    if native_img.size[0] * native_img.size[1] <= _MAX_CROP_SOURCE_CACHE_PIXELS:
                        _store_crop_source(native_img)
                    encoded = await asyncio.to_thread(_crop_and_encode_pil, native_img)
                else:
                    probe_pixels: int | None = None
                    ensure_heif_registered()
                    with contextlib.suppress(OSError, UnidentifiedImageError), Image.open(resolved) as probe:
                        pw, ph = probe.size
                        _enforce_raster_pixel_budget(pw, ph, (probe.format or "").upper())
                        probe_pixels = pw * ph

                    if probe_pixels is not None and probe_pixels <= _MAX_CROP_SOURCE_CACHE_PIXELS:
                        native_img = await _decode_native_source_for_crop(
                            resolved, darktable=self.darktable
                        )
                        _store_crop_source(native_img)
                        encoded = await asyncio.to_thread(_crop_and_encode_pil, native_img)
                    else:
                        def _direct_crop() -> bytes:
                            region = _crop_native_raster_region(resolved, x, y, w, h)
                            return _finalize_crop_bytes(region, max_edge, fmt)

                        encoded = await asyncio.to_thread(_direct_crop)

        with self._cache_lock:
            self._eye_crop_cache[crop_key] = encoded
            self._eye_crop_cache.move_to_end(crop_key)
            while len(self._eye_crop_cache) > 256:
                self._eye_crop_cache.popitem(last=False)
        return encoded

    async def apply_strategy(
        self,
        *,
        analyses: list[PhotoCullAnalysis] | None = None,
        folder: str | None = None,
        paths: list[str] | None = None,
        recursive: bool = False,
        strategy: CullStrategy = "best_per_burst",
        current_culling: dict[str, CullingDecisionSnapshot] | None = None,
        score_threshold: float = 75.0,
        overwrite_manual: bool = False,
    ) -> CullApplyResponse:
        if analyses:
            # Re-validate every path supplied by caller against PathGuard off the event loop
            def _validate_analyses() -> list[PhotoCullAnalysis]:
                validated: list[PhotoCullAnalysis] = []
                for item in analyses:
                    self.path_guard.validate_readable_path(
                        item.path, must_exist=True, expect_dir=False
                    )
                    validated.append(item)
                return validated

            target_analyses = await asyncio.to_thread(_validate_analyses)
        else:
            report = await self.analyze(folder=folder, paths=paths, recursive=recursive)
            target_analyses = report.photos

        return await asyncio.to_thread(
            compute_apply_decisions,
            target_analyses,
            strategy=strategy,
            current_culling=current_culling,
            score_threshold=score_threshold,
            overwrite_manual=overwrite_manual,
        )

    def clear_caches(self) -> None:
        with self._cache_lock:
            self._analysis_cache.clear()
            self._crop_source_cache.clear()
            self._eye_crop_cache.clear()


def hash_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest read-only."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
