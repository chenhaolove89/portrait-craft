"""Durable project library, isolated project workspaces, snapshots & mobile sync models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.core.models import ComputeMode, ExportRecipe

PROJECT_ID_PATTERN = r"^[a-f0-9]{16}$"
VERSION_ID_PATTERN = r"^[a-f0-9]{16}$"
CullFlag = Literal["none", "keep", "reject"]
CullColorLabel = Literal["none", "red", "yellow", "green", "blue", "purple"]
ProjectStatus = Literal["draft", "culling", "retouching", "delivered", "archived"]
ProjectOrigin = Literal["desktop", "mobile_sync", "migrated_legacy"]
ProjectPhotoOrigin = Literal["local_folder", "local_file", "mobile_upload", "tether"]


class ProjectDefaultPresets(BaseModel):
    """Optional default V2 portrait/scene presets applied to newly imported project photos."""

    model_config = ConfigDict(extra="ignore")

    portrait_preset_id: str | None = Field(default=None, max_length=96)
    portrait_strength: float = Field(default=1.0, ge=0.0, le=1.5)
    scene_preset_id: str | None = Field(default=None, max_length=96)
    scene_strength: float = Field(default=1.0, ge=0.0, le=1.5)
    legacy_preset: str | None = Field(default=None, max_length=96)


class ProjectStats(BaseModel):
    """Lightweight summary counters displayed on Project Hub cards."""

    total_images: int = Field(default=0, ge=0)
    kept_images: int = Field(default=0, ge=0)
    rejected_images: int = Field(default=0, ge=0)
    edited_images: int = Field(default=0, ge=0)


class ProjectImageRequest(BaseModel):
    """The current recipe and culling decision supplied by the desktop."""

    source_path: str = Field(min_length=1, max_length=4096)
    edited: bool | None = None
    recipe: ExportRecipe = Field(default_factory=ExportRecipe)
    rating: int = Field(default=0, ge=0, le=5)
    flag: CullFlag = "none"
    color_label: CullColorLabel = "none"
    comment: str = Field(default="", max_length=2000)


class ProjectImage(ProjectImageRequest):
    """A stored image state with its original's integrity fingerprint."""

    filename: str = Field(min_length=1, max_length=255)
    source_size_bytes: int = Field(ge=0)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ProjectVersionRequest(BaseModel):
    project_id: str | None = Field(default=None, pattern=PROJECT_ID_PATTERN)
    project_name: str = Field(default="", max_length=120)
    note: str = Field(default="", max_length=500)
    input_dir: str = Field(min_length=1, max_length=4096)
    output_dir: str = Field(min_length=1, max_length=4096)
    compute_mode: ComputeMode = ComputeMode.LOCAL
    selected_path: str = Field(default="", max_length=4096)
    images: list[ProjectImageRequest] = Field(min_length=1, max_length=2000)


class ProjectVersionSummary(BaseModel):
    version_id: str = Field(pattern=VERSION_ID_PATTERN)
    version: int = Field(ge=1)
    note: str = Field(max_length=500)
    created_at: datetime
    image_count: int = Field(ge=1)


class ProjectVersion(BaseModel):
    """An immutable snapshot; undo history and camera originals are not copied."""

    schema_version: Literal[1] = 1
    version_id: str = Field(pattern=VERSION_ID_PATTERN)
    project_id: str = Field(pattern=PROJECT_ID_PATTERN)
    version: int = Field(ge=1)
    project_name: str = Field(min_length=1, max_length=120)
    note: str = Field(default="", max_length=500)
    created_at: datetime
    input_dir: str
    output_dir: str
    compute_mode: ComputeMode
    selected_path: str = ""
    images: list[ProjectImage] = Field(min_length=1, max_length=2000)

    def summary(self) -> ProjectVersionSummary:
        return ProjectVersionSummary(
            version_id=self.version_id,
            version=self.version,
            note=self.note,
            created_at=self.created_at,
            image_count=len(self.images),
        )


class ProjectRecord(BaseModel):
    """Small reloadable project index; heavy histories remain in workspace/version files."""

    schema_version: Literal[1, 2] = 2
    project_id: str = Field(pattern=PROJECT_ID_PATTERN)
    project_name: str = Field(min_length=1, max_length=120)
    client_name: str = Field(default="", max_length=120)
    notes: str = Field(default="", max_length=2000)
    status: ProjectStatus = "draft"
    origin: ProjectOrigin = "desktop"
    mobile_project_id: str | None = Field(default=None, max_length=128)
    input_dir: str = Field(default="", max_length=4096)
    source_dirs: list[str] = Field(default_factory=list)
    output_dir: str = Field(default="", max_length=4096)
    default_presets: ProjectDefaultPresets = Field(default_factory=ProjectDefaultPresets)
    cover_image_path: str = Field(default="", max_length=4096)
    cover_image_paths: list[str] = Field(default_factory=list)
    has_cover_thumb: bool = False
    cover_thumb_count: int = Field(default=0, ge=0, le=3)
    stats: ProjectStats = Field(default_factory=ProjectStats)
    created_at: datetime
    updated_at: datetime
    last_opened_at: datetime | None = None
    versions: list[ProjectVersionSummary] = Field(default_factory=list)


class ProjectSummary(BaseModel):
    """Lightweight project hub card payload (never embeds image recipes or brush strokes)."""

    project_id: str
    project_name: str
    client_name: str = ""
    notes: str = ""
    status: ProjectStatus = "draft"
    origin: ProjectOrigin = "desktop"
    mobile_project_id: str | None = None
    input_dir: str = ""
    source_dirs: list[str] = Field(default_factory=list)
    output_dir: str = ""
    default_presets: ProjectDefaultPresets = Field(default_factory=ProjectDefaultPresets)
    has_cover_thumb: bool = False
    cover_url: str | None = None
    cover_urls: list[str] = Field(default_factory=list)
    stats: ProjectStats = Field(default_factory=ProjectStats)
    created_at: datetime
    updated_at: datetime
    last_opened_at: datetime | None = None
    versions: list[ProjectVersionSummary] = Field(default_factory=list)


class ProjectCreateRequest(BaseModel):
    """Create a new logical project (empty or pre-populated with an optional folder)."""

    model_config = ConfigDict(extra="forbid")

    project_name: str = Field(min_length=1, max_length=120)
    client_name: str = Field(default="", max_length=120)
    notes: str = Field(default="", max_length=2000)
    status: ProjectStatus | None = None
    origin: ProjectOrigin = "desktop"
    input_dir: str = Field(default="", max_length=4096)
    output_dir: str = Field(default="", max_length=4096)
    default_presets: ProjectDefaultPresets = Field(default_factory=ProjectDefaultPresets)
    recursive: bool = False


class ProjectUpdateRequest(BaseModel):
    """Update editable metadata on an existing project."""

    model_config = ConfigDict(extra="forbid")

    project_name: str | None = Field(default=None, min_length=1, max_length=120)
    client_name: str | None = Field(default=None, max_length=120)
    notes: str | None = Field(default=None, max_length=2000)
    status: ProjectStatus | None = None
    output_dir: str | None = Field(default=None, max_length=4096)
    default_presets: ProjectDefaultPresets | None = None
    cover_image_path: str | None = Field(default=None, max_length=4096)
    mark_opened: bool = False


class ProjectWorkspacePhoto(BaseModel):
    """Per-photo isolated state inside a project's workspace.json."""

    model_config = ConfigDict(extra="ignore")

    photo_id: str | None = Field(default=None, max_length=64)
    source_path: str = Field(min_length=1, max_length=4096)
    filename: str = Field(default="", max_length=255)
    origin: ProjectPhotoOrigin = "local_folder"
    mobile_photo_id: str | None = Field(default=None, max_length=128)
    source_sha256: str | None = Field(default=None, max_length=64)
    recipe: dict[str, Any] = Field(default_factory=dict)
    edited: bool | None = None
    preset_stack: dict[str, Any] | None = None
    culling: dict[str, Any] = Field(default_factory=dict)
    history: dict[str, Any] | None = None
    mobile_synced_at: datetime | None = None
    updated_at: datetime | None = None


class ProjectWorkspaceState(BaseModel):
    """Full isolated workspace payload loaded when entering a project on desktop."""

    schema_version: Literal[1] = 1
    revision: int = Field(default=0, ge=0)
    project_id: str = Field(pattern=PROJECT_ID_PATTERN)
    input_dir: str = Field(default="", max_length=4096)
    source_dirs: list[str] = Field(default_factory=list)
    output_dir: str = Field(default="", max_length=4096)
    compute_mode: ComputeMode = ComputeMode.LOCAL
    selected_path: str = Field(default="", max_length=4096)
    import_scope: Literal["folder", "files", "mixed"] = "folder"
    imported_paths: list[str] | None = None
    active_recipe: dict[str, Any] | None = None
    photos: dict[str, ProjectWorkspacePhoto] = Field(default_factory=dict)
    last_sync: dict[str, Any] | None = None
    offline_paths: list[str] = Field(default_factory=list)
    updated_at: datetime


class ProjectWorkspaceUpdateRequest(BaseModel):
    """Desktop autosave payload for persisting a project's active workspace."""

    model_config = ConfigDict(extra="ignore")

    base_revision: int | None = Field(default=None, ge=0)
    removed_photo_ids: set[str] = Field(default_factory=set)
    input_dir: str = Field(default="", max_length=4096)
    source_dirs: list[str] = Field(default_factory=list)
    output_dir: str = Field(default="", max_length=4096)
    compute_mode: ComputeMode = ComputeMode.LOCAL
    selected_path: str = Field(default="", max_length=4096)
    import_scope: Literal["folder", "files", "mixed"] = "folder"
    imported_paths: list[str] | None = None
    active_recipe: dict[str, Any] | None = None
    photos: dict[str, ProjectWorkspacePhoto] = Field(default_factory=dict)
    last_sync: dict[str, Any] | None = None


class ProjectImportRequest(BaseModel):
    """Append one folder and/or explicit photo paths into a project without copying originals."""

    model_config = ConfigDict(extra="forbid")

    folder: str | None = Field(default=None, max_length=4096)
    paths: list[str] = Field(default_factory=list, max_length=2000)
    recursive: bool = False
    apply_default_presets: bool = True


class ProjectImportResult(BaseModel):
    project: ProjectSummary
    added_count: int
    skipped_count: int
    added_paths: list[str] = Field(default_factory=list)


class ProjectRelinkRequest(BaseModel):
    """Relocate project source paths after moving a folder or changing external drive letter."""

    model_config = ConfigDict(extra="forbid")

    old_prefix: str = Field(min_length=1, max_length=4096)
    new_dir: str = Field(min_length=1, max_length=4096)


class ProjectRelinkResult(BaseModel):
    project: ProjectSummary
    relinked_count: int
    still_missing_count: int
    offline_paths: list[str] = Field(default_factory=list)


class ProjectSnapshotCreated(BaseModel):
    project: ProjectSummary
    snapshot: ProjectVersionSummary


class ProjectImageCheck(BaseModel):
    source_path: str
    status: Literal["unchanged", "missing", "changed", "unavailable", "missing_lut"]
    detail: str = ""


class ProjectRestoreResult(BaseModel):
    """A read-only restore plan; it does not alter originals or the desktop workspace."""

    project: ProjectSummary
    snapshot: ProjectVersion
    checks: list[ProjectImageCheck]
    can_restore: bool
    issues: list[str]


class MobileProjectSyncRequest(BaseModel):
    """Idempotent mobile -> desktop project creation/update payload."""

    model_config = ConfigDict(extra="forbid")

    mobile_project_id: str = Field(min_length=1, max_length=128)
    project_name: str = Field(min_length=1, max_length=120)
    client_name: str = Field(default="", max_length=120)
    notes: str = Field(default="", max_length=2000)
    auto_preset_id: str | None = Field(default=None, max_length=96)
    backend_preset: str | None = Field(default=None, max_length=96)


class MobileProjectSyncResult(BaseModel):
    project: ProjectSummary
    created: bool


class MobileProjectIngestRequest(BaseModel):
    """Ingest a staged mobile upload + its on-phone grading & preset state into a desktop project."""

    model_config = ConfigDict(extra="forbid")

    staged_path: str = Field(min_length=1, max_length=4096)
    mobile_photo_id: str | None = Field(default=None, max_length=128)
    filename: str | None = Field(default=None, max_length=255)
    source_sha256: str | None = Field(default=None, max_length=64)
    # Optional pre-mapped backend edit payload (same structure as MobileWebpPreviewRequest)
    preset: str = Field(default="natural_family", max_length=96)
    mobile_preset_id: str | None = Field(default=None, max_length=96)
    mobile_preset_name: str | None = Field(default=None, max_length=96)
    v2_portrait_id: str | None = Field(default=None, max_length=96)
    v2_scene_id: str | None = Field(default=None, max_length=96)
    v2_combo_id: str | None = Field(default=None, max_length=96)
    strength_overrides: dict[str, Any] = Field(default_factory=dict)
    adjustments: dict[str, Any] = Field(default_factory=dict)
    face_edits: list[dict[str, Any]] = Field(default_factory=list)
    color_match: dict[str, Any] | None = None
    culling: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime | None = None


class MobileProjectIngestResult(BaseModel):
    project: ProjectSummary
    staged_path: str
    imported: bool
    preserved_desktop_edits: bool = False
