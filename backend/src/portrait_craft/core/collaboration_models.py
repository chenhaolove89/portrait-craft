"""Authenticated collaboration contracts; credentials and tokens never appear in responses."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field

from portrait_craft.core.models import ExportRecipe

ProjectRole = Literal["owner", "editor", "viewer"]
MemberRole = Literal["editor", "viewer"]


def _without_local_color_reference(recipe: ExportRecipe) -> ExportRecipe:
    if recipe.color_match is None:
        return recipe
    return recipe.model_copy(update={"color_match": None})


SharedRecipe = Annotated[ExportRecipe, AfterValidator(_without_local_color_reference)]


class AccountRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    display_name: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=12, max_length=128, repr=False)


class LoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=1, max_length=128, repr=False)


class CollaborationUser(BaseModel):
    user_id: str
    username: str
    display_name: str
    is_admin: bool


class CollaborationSession(BaseModel):
    user: CollaborationUser
    token: str
    expires_at: datetime


class CollaborationIdentity(BaseModel):
    user: CollaborationUser
    expires_at: datetime


class CollaborationStatus(BaseModel):
    enabled: bool
    needs_bootstrap: bool


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class MemberRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    role: MemberRole = "editor"


class MemberUpdateRequest(BaseModel):
    role: MemberRole


class ProjectMember(BaseModel):
    user_id: str
    username: str
    display_name: str
    role: ProjectRole
    joined_at: datetime


class SharedProjectSummary(BaseModel):
    project_id: str
    name: str
    role: ProjectRole
    revision: int
    member_count: int
    image_count: int
    created_at: datetime
    updated_at: datetime


class SharedImageUpdate(BaseModel):
    base_revision: int = Field(ge=0)
    filename: str = Field(min_length=1, max_length=255)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_size_bytes: int = Field(ge=0)
    recipe: SharedRecipe = Field(default_factory=ExportRecipe)
    rating: int = Field(default=0, ge=0, le=5)
    flag: Literal["none", "keep", "reject"] = "none"
    comment: str = Field(default="", max_length=2000)
    original_upload_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class SharedImage(BaseModel):
    image_id: str
    filename: str
    source_sha256: str
    source_size_bytes: int
    original_available: bool = False
    recipe: SharedRecipe
    rating: int
    flag: Literal["none", "keep", "reject"]
    comment: str
    revision: int
    updated_by: CollaborationUser
    updated_at: datetime


class OriginalUploadReceipt(BaseModel):
    upload_id: str
    image_id: str
    filename: str
    source_sha256: str
    source_size_bytes: int
    original_available: bool


class OriginalStorageStatus(BaseModel):
    enabled: bool
    max_original_bytes: int = 0


class ProjectEvent(BaseModel):
    revision: int
    event_type: str
    actor: CollaborationUser
    created_at: datetime
    image: SharedImage | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ProjectEventPage(BaseModel):
    events: list[ProjectEvent]
    revision: int
    has_more: bool


class SharedProjectDetail(SharedProjectSummary):
    members: list[ProjectMember]
    images: list[SharedImage] = Field(default_factory=list)
