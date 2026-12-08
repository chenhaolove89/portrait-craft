"""Private, immutable project versions and separately checked restore results."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from portrait_craft.core.models import ComputeMode, ExportRecipe

PROJECT_ID_PATTERN = r"^[a-f0-9]{16}$"
VERSION_ID_PATTERN = r"^[a-f0-9]{16}$"
CullFlag = Literal["none", "keep", "reject"]
CullColorLabel = Literal["none", "red", "yellow", "green", "blue", "purple"]


class ProjectImageRequest(BaseModel):
    """The current recipe and culling decision supplied by the desktop."""

    source_path: str = Field(min_length=1, max_length=4096)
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
    """Small reloadable index; large brush payloads remain in immutable version files."""

    schema_version: Literal[1] = 1
    project_id: str = Field(pattern=PROJECT_ID_PATTERN)
    project_name: str = Field(min_length=1, max_length=120)
    input_dir: str
    created_at: datetime
    updated_at: datetime
    versions: list[ProjectVersionSummary] = Field(default_factory=list)


class ProjectSummary(BaseModel):
    project_id: str
    project_name: str
    input_dir: str
    created_at: datetime
    updated_at: datetime
    versions: list[ProjectVersionSummary]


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
