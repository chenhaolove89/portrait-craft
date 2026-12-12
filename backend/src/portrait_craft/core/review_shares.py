"""Durable, token-protected client selection galleries with independent submissions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import shutil
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.delivery import file_fingerprint
from portrait_craft.core.pipeline import SUPPORTED_IMAGE_EXTENSIONS, RetouchPipeline
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.review_models import (
    ReviewAdminGallery,
    ReviewAdminImage,
    ReviewApplyItem,
    ReviewApplyResult,
    ReviewCreated,
    ReviewCreateRequest,
    ReviewImage,
    ReviewPublicGallery,
    ReviewPublicImage,
    ReviewRecord,
    ReviewSelection,
    ReviewSubmission,
    ReviewSubmitRequest,
)
from portrait_craft.core.security import PathGuard


class ReviewNotFoundError(KeyError):
    """No gallery exists for this identifier or public token."""


class ReviewUnavailableError(PermissionError):
    """A gallery has expired or has been revoked by the photographer."""


class ReviewSubmissionConflictError(RuntimeError):
    """A different tab has submitted a newer version of this client's choices."""


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class ReviewShareStore:
    """Keep private originals and recipes on the photographer's machine.

    Only immutable, resized JPEGs and a separate public response schema are exposed.
    A public token is stored as a SHA-256 digest, not as reusable plaintext.
    """

    def __init__(
        self,
        root: Path,
        *,
        path_guard: PathGuard,
        pipeline: RetouchPipeline,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = root.resolve(strict=False)
        self.path_guard = path_guard
        self.pipeline = pipeline
        self.clock = clock or (lambda: datetime.now(UTC))
        self._records: dict[str, ReviewRecord] = {}
        self._token_index: dict[str, str] = {}
        self._lock = asyncio.Lock()
        self.root.mkdir(parents=True, exist_ok=True)
        for path in sorted(self.root.glob("*/record.json")):
            try:
                record = ReviewRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except (ValueError, OSError, json.JSONDecodeError):
                # A damaged share cannot be served; other clients' galleries still work.
                continue
            if record.review_id != path.parent.name or record.token_sha256 in self._token_index:
                continue
            self._records[record.review_id] = record
            self._token_index[record.token_sha256] = record.review_id

    def _get(self, review_id: str) -> ReviewRecord:
        record = self._records.get(review_id)
        if record is None:
            raise ReviewNotFoundError("This selection gallery does not exist.")
        return record

    def _get_public(self, token: str) -> ReviewRecord:
        review_id = self._token_index.get(_digest(token)) if 20 <= len(token) <= 128 else None
        if review_id is None:
            raise ReviewNotFoundError("This selection link is not valid.")
        record = self._get(review_id)
        if record.revoked_at is not None:
            raise ReviewUnavailableError("The photographer has closed this selection link.")
        if self.clock() >= record.expires_at:
            raise ReviewUnavailableError("This selection link has expired.")
        return record

    def _admin_view(self, record: ReviewRecord) -> ReviewAdminGallery:
        status = "revoked" if record.revoked_at else (
            "expired" if self.clock() >= record.expires_at else "active"
        )
        return ReviewAdminGallery(
            review_id=record.review_id,
            title=record.title,
            status=status,
            created_at=record.created_at,
            expires_at=record.expires_at,
            images=[
                ReviewAdminImage(
                    image_id=image.image_id,
                    filename=image.filename,
                    photographer_rating=image.photographer_rating,
                    photographer_flag=image.photographer_flag,
                    width=image.width,
                    height=image.height,
                )
                for image in record.images
            ],
            submissions=sorted(record.submissions, key=lambda item: item.submitted_at, reverse=True),
        )

    def list(self) -> list[ReviewAdminGallery]:
        return [
            self._admin_view(record)
            for record in sorted(self._records.values(), key=lambda item: item.created_at, reverse=True)
        ]

    def get(self, review_id: str) -> ReviewAdminGallery:
        return self._admin_view(self._get(review_id))

    async def create(self, request: ReviewCreateRequest) -> ReviewCreated:
        now = self.clock()
        review_id = uuid4().hex[:16]
        token = secrets.token_urlsafe(32)
        staging = self.root / f".building-{review_id}"
        final = self.root / review_id
        if staging.exists() or final.exists():
            raise FileExistsError("A new selection gallery identifier already exists.")
        images_dir = staging / "images"
        images_dir.mkdir(parents=True)
        images: list[ReviewImage] = []
        try:
            for item in request.items:
                source = self.path_guard.validate_readable_path(
                    item.input_path, must_exist=True, expect_dir=False,
                )
                if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    raise ValueError(f"Unsupported image format: {source.suffix}")
                recipe = item.recipe
                preset = resolve_preset(
                    recipe.preset,
                    recipe.strength_overrides,
                    adjustments=recipe.adjustments,
                    face_edits=recipe.face_edits,
                )
                self.pipeline.validate_export_preset(preset)
                _, source_digest = await file_fingerprint(source)
                image_id = uuid4().hex[:16]
                preview = await self.pipeline.render_preview_details(
                    str(source), preset, color_match_settings=recipe.color_match,
                )
                if (await file_fingerprint(source))[1] != source_digest:
                    raise ValueError(f"The source changed while preparing {source.name}; try again.")
                target = images_dir / f"{image_id}.jpg"
                preview.after.convert("RGB").save(
                    target, format="JPEG", quality=90, subsampling=0, optimize=True, icc_profile=SRGB_ICC,
                )
                images.append(ReviewImage(
                    image_id=image_id,
                    filename=source.name,
                    source_path=str(source),
                    recipe=recipe,
                    photographer_rating=item.rating,
                    photographer_flag=item.flag,
                    width=preview.after.width,
                    height=preview.after.height,
                    source_sha256=source_digest,
                ))
            record = ReviewRecord(
                review_id=review_id,
                token_sha256=_digest(token),
                title=request.title.strip(),
                created_at=now,
                expires_at=now + timedelta(hours=request.expires_in_hours),
                images=images,
            )
            if not record.title:
                raise ValueError("Give this selection gallery a title.")
            _write_json(staging / "record.json", record.model_dump(mode="json"))
            staging.replace(final)
        except Exception:
            # Only remove the incomplete directory created by this method.
            shutil.rmtree(staging, ignore_errors=True)
            raise
        self._records[review_id] = record
        self._token_index[record.token_sha256] = review_id
        return ReviewCreated(review=self._admin_view(record), share_url=f"/share/{token}")

    def public(self, token: str, client_id: str | None = None) -> ReviewPublicGallery:
        record = self._get_public(token)
        submission = next(
            (item for item in record.submissions if item.client_id == client_id), None,
        )
        return ReviewPublicGallery(
            title=record.title,
            expires_at=record.expires_at,
            images=[
                ReviewPublicImage(
                    image_id=image.image_id,
                    filename=image.filename,
                    photographer_rating=image.photographer_rating,
                    photographer_flag=image.photographer_flag,
                    width=image.width,
                    height=image.height,
                    preview_url=f"/public/shares/{token}/images/{image.image_id}",
                )
                for image in record.images
            ],
            submission=submission,
        )

    def preview_path(self, token: str, image_id: str) -> Path:
        record = self._get_public(token)
        if not any(image.image_id == image_id for image in record.images):
            raise ReviewNotFoundError("This photo is not part of the selection gallery.")
        path = self.root / record.review_id / "images" / f"{image_id}.jpg"
        if not path.is_file():
            raise ReviewNotFoundError("This selection preview is no longer available.")
        return path

    async def submit(self, token: str, request: ReviewSubmitRequest) -> ReviewSubmission:
        async with self._lock:
            record = self._get_public(token)
            supplied = {selection.image_id: selection for selection in request.selections}
            expected = {image.image_id for image in record.images}
            if len(request.selections) != len(supplied) or set(supplied) != expected:
                raise ValueError("Include exactly one selection for every photo in this gallery.")
            existing = next(
                (item for item in record.submissions if item.client_id == request.client_id), None,
            )
            version = existing.version if existing else 0
            if request.base_version != version:
                raise ReviewSubmissionConflictError(
                    f"This client already submitted version {version}. "
                    "Refresh before replacing those choices."
                )
            submission = ReviewSubmission(
                client_id=request.client_id,
                client_name=request.client_name.strip(),
                version=version + 1,
                submitted_at=self.clock(),
                selections=[
                    ReviewSelection(
                        image_id=image.image_id,
                        rating=supplied[image.image_id].rating,
                        flag=supplied[image.image_id].flag,
                        comment=supplied[image.image_id].comment.strip(),
                    )
                    for image in record.images
                ],
            )
            record.submissions = [
                item for item in record.submissions if item.client_id != request.client_id
            ]
            record.submissions.append(submission)
            _write_json(
                self.root / record.review_id / "record.json", record.model_dump(mode="json"),
            )
            return submission.model_copy(deep=True)

    async def revoke(self, review_id: str) -> ReviewAdminGallery:
        async with self._lock:
            record = self._get(review_id)
            if record.revoked_at is None:
                record.revoked_at = self.clock()
                _write_json(
                    self.root / record.review_id / "record.json", record.model_dump(mode="json"),
                )
            return self._admin_view(record)

    def apply(self, review_id: str, client_id: str | None = None) -> ReviewApplyResult:
        record = self._get(review_id)
        if client_id is not None:
            submission = next(
                (item for item in record.submissions if item.client_id == client_id), None,
            )
        else:
            submission = max(record.submissions, key=lambda item: item.submitted_at, default=None)
        if submission is None:
            raise ReviewNotFoundError("This client has not submitted any choices yet.")
        selected = {item.image_id: item for item in submission.selections}
        return ReviewApplyResult(
            review_id=review_id,
            client_id=submission.client_id,
            client_name=submission.client_name,
            version=submission.version,
            items=[
                ReviewApplyItem(
                    source_path=image.source_path,
                    rating=selected[image.image_id].rating,
                    flag=selected[image.image_id].flag,
                    comment=selected[image.image_id].comment,
                )
                for image in record.images
            ],
        )
