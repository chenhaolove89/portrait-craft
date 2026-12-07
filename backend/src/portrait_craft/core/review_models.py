"""Private review records and deliberately separate public selection contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from portrait_craft.core.models import ExportRecipe

CullFlag = Literal["none", "keep", "reject"]
CLIENT_ID_PATTERN = r"^[A-Za-z0-9_-]{16,64}$"


class ReviewCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    expires_in_hours: int = Field(default=168, ge=1, le=720)
    items: list[ReviewCreateItem] = Field(min_length=1, max_length=500)


class ReviewCreateItem(BaseModel):
    input_path: str = Field(min_length=1, max_length=4096)
    recipe: ExportRecipe = Field(default_factory=ExportRecipe)
    rating: int = Field(default=0, ge=0, le=5)
    flag: CullFlag = "none"


class ReviewImage(BaseModel):
    image_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    filename: str
    source_path: str
    recipe: ExportRecipe
    photographer_rating: int = Field(ge=0, le=5)
    photographer_flag: CullFlag
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ReviewSelection(BaseModel):
    image_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    rating: int = Field(default=0, ge=0, le=5)
    flag: CullFlag = "none"
    comment: str = Field(default="", max_length=2000)


class ReviewSubmission(BaseModel):
    client_id: str = Field(pattern=CLIENT_ID_PATTERN)
    client_name: str = Field(min_length=1, max_length=80)
    version: int = Field(default=1, ge=1)
    submitted_at: datetime
    selections: list[ReviewSelection] = Field(min_length=1, max_length=500)


class ReviewSubmitRequest(BaseModel):
    client_id: str = Field(pattern=CLIENT_ID_PATTERN)
    client_name: str = Field(min_length=1, max_length=80)
    base_version: int = Field(default=0, ge=0)
    selections: list[ReviewSelection] = Field(min_length=1, max_length=500)


class ReviewRecord(BaseModel):
    """Stored only on the photographer's machine; never return this publicly."""

    schema_version: Literal[1] = 1
    review_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    title: str
    created_at: datetime
    expires_at: datetime
    revoked_at: datetime | None = None
    images: list[ReviewImage]
    submissions: list[ReviewSubmission] = Field(default_factory=list)


class ReviewPublicImage(BaseModel):
    image_id: str
    filename: str
    photographer_rating: int
    photographer_flag: CullFlag
    width: int
    height: int
    preview_url: str


class ReviewPublicGallery(BaseModel):
    title: str
    expires_at: datetime
    images: list[ReviewPublicImage]
    submission: ReviewSubmission | None = None


class ReviewAdminImage(BaseModel):
    image_id: str
    filename: str
    photographer_rating: int
    photographer_flag: CullFlag
    width: int
    height: int


class ReviewAdminGallery(BaseModel):
    review_id: str
    title: str
    status: Literal["active", "expired", "revoked"]
    created_at: datetime
    expires_at: datetime
    images: list[ReviewAdminImage]
    submissions: list[ReviewSubmission]


class ReviewCreated(BaseModel):
    review: ReviewAdminGallery
    share_url: str


class ReviewApplyRequest(BaseModel):
    client_id: str | None = Field(default=None, pattern=CLIENT_ID_PATTERN)


class ReviewApplyItem(BaseModel):
    source_path: str
    rating: int = Field(ge=0, le=5)
    flag: CullFlag
    comment: str = Field(max_length=2000)


class ReviewApplyResult(BaseModel):
    review_id: str
    client_id: str
    client_name: str
    version: int
    items: list[ReviewApplyItem]


ReviewCreateRequest.model_rebuild()
