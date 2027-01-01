"""Data models, scoring constants, and runtime facade helpers for AI Smart Culling."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, Field


def _cull_attr(name: str, default: Any) -> Any:
    """Resolve runtime constants/hooks via the ai_cull facade so monkeypatches stay effective."""
    facade = sys.modules.get("portrait_craft.culling.ai_cull")
    return getattr(facade, name, default) if facade is not None else default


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
    reason_codes: list[str] = Field(default_factory=list)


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
    aesthetic_score: float = 0.0
    embedding_model: str | None = None
    blendshapes_active: bool = False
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
    recommendation_code: str = ""
    reason_codes: list[str] = Field(default_factory=list)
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
    reason_codes: list[str] = Field(default_factory=list)
    closed_eye_count: int = 0
    blurry_count: int = 0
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
    embedding: NDArray[np.float32] | None = None
    embedding_model: str | None = None


def _natural_sort_key(name: str) -> tuple[Any, ...]:
    parts = _NATURAL_NUM_RE.split(name.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _clamp100(value: float) -> float:
    return round(max(0.0, min(100.0, float(value))), 1)


