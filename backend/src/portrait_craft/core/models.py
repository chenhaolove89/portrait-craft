"""Pydantic v2 domain models for Portrait Craft."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from portrait_craft.core.edit_settings import EditSettings


class ComputeMode(StrEnum):
    """Execution backend selection for compute-intensive stages."""

    LOCAL = "local"
    CLOUD = "cloud"
    HYBRID = "hybrid"


class RetouchStrengths(BaseModel):
    """Normalized non-destructive retouching parameters."""

    skin_smoothing: float = Field(default=0.22, ge=0.0, le=1.0)
    blemish_removal: float = Field(default=0.45, ge=0.0, le=1.0)
    under_eye_cleanup: float = Field(default=0.22, ge=0.0, le=1.0)
    dodge_burn: float = Field(default=0.20, ge=0.0, le=1.0)
    warmth_shift: float = Field(default=0.08, ge=-1.0, le=1.0)
    highlight_recovery: float = Field(default=0.30, ge=0.0, le=1.0)
    shadow_lift: float = Field(default=0.20, ge=0.0, le=1.0)
    preserve_texture: float = Field(default=0.88, ge=0.0, le=1.0)
    allow_liquify: bool = Field(default=False)
    allow_face_reshape: bool = Field(default=False)


class PresetConfig(BaseModel):
    """Named portrait retouching preset configuration."""

    name: str
    display_name: str
    description: str
    strengths: RetouchStrengths
    look: Literal["natural", "vivid"] = "natural"
    adjustments: EditSettings = Field(default_factory=EditSettings)
    child_safe: bool = True
    export_format: Literal["jpg", "png"] = "jpg"
    export_quality: int = Field(default=95, ge=1, le=100)
    export_max_edge: int | None = Field(default=None, ge=160, le=12000)
    create_psd: bool = True
    create_proof: bool = True
    recommended_compute: ComputeMode = ComputeMode.LOCAL


class LayerPlan(BaseModel):
    """Planned layer inside the layered PSD handoff document."""

    name: str
    kind: Literal[
        "base",
        "raw_developed",
        "retouch_blemish",
        "retouch_skin",
        "retouch_detail",
        "dodge_burn",
        "color_grade",
    ]
    blend_mode: str = "Normal"
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    visible: bool = True
    notes: str = ""


class EditRecipe(BaseModel):
    """Portable editing parameters used by the desktop and command line."""

    preset: str = "natural_family"
    strength_overrides: dict[str, float | bool] = Field(default_factory=dict)
    adjustments: EditSettings | None = None


class EditPreviewRequest(EditRecipe):
    input_path: str


class ColorMatchSettings(BaseModel):
    """Reference-image color transfer settings shared by CLI, API, and desktop."""

    reference_path: str
    strength: float = Field(default=0.75, ge=0.0, le=1.0)
    histogram_match: bool = False
    protect_skin: bool = True
    method: Literal["reinhard"] = "reinhard"


class ExportRecipe(EditRecipe):
    export_format: Literal["jpg", "png"] = "jpg"
    export_quality: int = Field(default=95, ge=1, le=100)
    export_max_edge: int | None = Field(default=None, ge=160, le=12000)
    create_psd: bool = True
    create_proof: bool = True
    color_match: ColorMatchSettings | None = None


class BatchRequest(ExportRecipe):
    """Request to run a non-destructive batch portrait retouching job."""

    input_dir: str
    output_dir: str
    compute_mode: ComputeMode = ComputeMode.LOCAL
    recursive: bool = False
    max_images: int | None = Field(default=None, ge=1)


class SingleRetouchRequest(ExportRecipe):
    """Request to retouch a single portrait image non-destructively."""

    input_path: str
    output_dir: str
    compute_mode: ComputeMode = ComputeMode.LOCAL


class ImageFileInfo(BaseModel):
    """Inventory metadata for a discovered image file."""

    filename: str
    path: str
    extension: str
    size_bytes: int
    is_raw: bool
    has_companion_raw: bool = False


class FolderInspection(BaseModel):
    """Read-only folder inventory summary returned by inspect_folder."""

    folder: str
    exists: bool
    total_files: int = 0
    supported_images: int = 0
    raw_count: int = 0
    raster_count: int = 0
    images: list[ImageFileInfo] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FaceDetectionSummary(BaseModel):
    """Structured face/region analysis returned by a compute provider."""

    faces_detected: int = 0
    subject_regions: list[dict[str, int]] = Field(default_factory=list)
    provider: str = "local"
    notes: str = ""
    landmark_points: list[list[list[float]]] = Field(default_factory=list, exclude=True)


class ImageTaskResult(BaseModel):
    """Per-image execution outcome within a batch or single-image job."""

    source_path: str
    status: Literal["pending", "running", "succeeded", "failed"] = "pending"
    output_export_path: str | None = None
    output_psd_path: str | None = None
    output_proof_path: str | None = None
    output_detail_proof_path: str | None = None
    intermediate_tiff_path: str | None = None
    compute_provider: str | None = None
    color_match_method: str | None = None
    layers: list[LayerPlan] = Field(default_factory=list)
    face_summary: FaceDetectionSummary | None = None
    warnings: list[str] = Field(default_factory=list)
    duration_ms: float | None = None
    error: str | None = None


class BatchJobStatus(BaseModel):
    """Live state snapshot for an asynchronous batch or single-image job."""

    job_id: str
    kind: Literal["batch", "single"] = "batch"
    status: Literal[
        "queued",
        "running",
        "completed",
        "partial_failed",
        "failed",
        "cancelled",
    ] = "queued"
    preset: str
    compute_mode: ComputeMode
    color_match: ColorMatchSettings | None = None
    input_target: str
    output_dir: str
    total_images: int = 0
    completed_images: int = 0
    succeeded_images: int = 0
    failed_images: int = 0
    current_file: str | None = None
    results: list[ImageTaskResult] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentEvent(BaseModel):
    """Streaming event emitted by the native in-app AI agent."""

    event_type: Literal["assistant_delta", "tool_call", "tool_result", "done", "error"]
    content: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: Any | None = None
    session_id: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
