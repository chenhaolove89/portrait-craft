"""Durable project snapshots with non-destructive, integrity-checked restoration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from portrait_craft.core.delivery import file_fingerprint
from portrait_craft.core.luts import LutLibrary
from portrait_craft.core.models import ExportRecipe
from portrait_craft.core.pipeline import SUPPORTED_IMAGE_EXTENSIONS, RetouchPipeline
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.project_models import (
    ProjectImage,
    ProjectImageCheck,
    ProjectImageRequest,
    ProjectRecord,
    ProjectRestoreResult,
    ProjectSnapshotCreated,
    ProjectSummary,
    ProjectVersion,
    ProjectVersionRequest,
)
from portrait_craft.core.security import PathGuard, PathSecurityError

_ID = re.compile(r"[a-f0-9]{16}")


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class ProjectNotFoundError(KeyError):
    """The project or version is not present in the local project library."""


class ProjectLutMissingError(ValueError):
    """A snapshot depends on a LUT that is not installed in this asset library."""


class ProjectStore:
    """Store immutable versions and a small index separately for efficient reloads."""

    def __init__(
        self,
        root: Path,
        *,
        path_guard: PathGuard,
        pipeline: RetouchPipeline,
        lut_library: LutLibrary,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = root.resolve(strict=False)
        self.path_guard = path_guard
        self.pipeline = pipeline
        self.lut_library = lut_library
        self.clock = clock or (lambda: datetime.now(UTC))
        self._projects: dict[str, ProjectRecord] = {}
        self._lock = asyncio.Lock()
        self.root.mkdir(parents=True, exist_ok=True)
        for path in sorted(self.root.glob("*/project.json")):
            try:
                record = ProjectRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                # One damaged index must not hide the other local projects.
                continue
            if record.project_id != path.parent.name or record.project_id in self._projects:
                continue
            versions = sorted(record.versions, key=lambda version: version.version)
            if len({version.version for version in versions}) != len(versions):
                continue
            self._projects[record.project_id] = record.model_copy(
                update={"versions": versions},
            )

    @staticmethod
    def _summary(record: ProjectRecord) -> ProjectSummary:
        return ProjectSummary(
            project_id=record.project_id,
            project_name=record.project_name,
            input_dir=record.input_dir,
            created_at=record.created_at,
            updated_at=record.updated_at,
            versions=sorted(record.versions, key=lambda version: version.version, reverse=True),
        )

    def list(self) -> list[ProjectSummary]:
        return [
            self._summary(record)
            for record in sorted(
                self._projects.values(), key=lambda record: record.updated_at, reverse=True,
            )
        ]

    def _record(self, project_id: str) -> ProjectRecord:
        if not _ID.fullmatch(project_id) or project_id not in self._projects:
            raise ProjectNotFoundError("This local project does not exist.")
        return self._projects[project_id]

    def version(self, project_id: str, version_id: str) -> ProjectVersion:
        record = self._record(project_id)
        if not _ID.fullmatch(version_id) or not any(
            summary.version_id == version_id for summary in record.versions
        ):
            raise ProjectNotFoundError("This project version does not exist.")
        path = self.root / project_id / "versions" / f"{version_id}.json"
        try:
            version = ProjectVersion.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ProjectNotFoundError("This project version is missing from disk.") from exc
        if version.project_id != project_id or version.version_id != version_id:
            raise ValueError("Project version identity does not match its storage location.")
        return version

    def _validate_recipe(self, image: ProjectImageRequest) -> ExportRecipe:
        recipe = image.recipe
        preset = resolve_preset(
            recipe.preset,
            recipe.strength_overrides,
            adjustments=recipe.adjustments,
            face_edits=recipe.face_edits,
        )
        if preset.adjustments.lut and preset.adjustments.lut.strength > 0:
            try:
                self.lut_library.get(preset.adjustments.lut.asset_id)
            except FileNotFoundError as exc:
                raise ProjectLutMissingError(str(exc)) from exc
        self.pipeline.validate_export_preset(preset)
        return recipe.model_copy(update={
            "preset": preset.name,
            "strength_overrides": preset.strengths.model_dump(),
            "adjustments": preset.adjustments,
            "face_edits": preset.face_edits,
        })

    async def create(self, request: ProjectVersionRequest) -> ProjectSnapshotCreated:
        input_dir, output_dir = self.path_guard.ensure_non_destructive_batch(
            request.input_dir, request.output_dir,
        )
        project_id = hashlib.sha256(os.path.normcase(str(input_dir)).encode("utf-8")).hexdigest()[:16]
        project_name = request.project_name.strip() or input_dir.name or "Portrait project"
        note = request.note.strip()
        images: list[ProjectImage] = []
        sources: set[str] = set()
        for item in request.images:
            source = self.path_guard.validate_readable_path(
                item.source_path, must_exist=True, expect_dir=False,
            )
            if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported project image format: {source.suffix}")
            key = os.path.normcase(str(source))
            if key in sources:
                raise ValueError(f"Duplicate project image: {source}")
            sources.add(key)
            recipe = self._validate_recipe(item)
            size, digest = await file_fingerprint(source)
            images.append(ProjectImage(
                source_path=str(source),
                recipe=recipe,
                rating=item.rating,
                flag=item.flag,
                color_label=item.color_label,
                comment=item.comment.strip(),
                filename=source.name,
                source_size_bytes=size,
                source_sha256=digest,
            ))
        selected = self.path_guard.validate_readable_path(request.selected_path) if request.selected_path else None
        if selected is not None and os.path.normcase(str(selected)) not in sources:
            raise ValueError("The selected image must belong to this project snapshot.")

        async with self._lock:
            existing = self._projects.get(project_id)
            if existing and existing.input_dir != str(input_dir):
                raise ValueError("The project path changed; create a new project instead.")
            now = self.clock()
            version = ProjectVersion(
                version_id=uuid4().hex[:16],
                project_id=project_id,
                version=(existing.versions[-1].version + 1) if existing else 1,
                project_name=project_name,
                note=note,
                created_at=now,
                input_dir=str(input_dir),
                output_dir=str(output_dir),
                compute_mode=request.compute_mode,
                selected_path=str(selected) if selected else "",
                images=images,
            )
            record = existing.model_copy(deep=True) if existing else ProjectRecord(
                project_id=project_id,
                project_name=project_name,
                input_dir=str(input_dir),
                created_at=now,
                updated_at=now,
            )
            record.project_name = project_name
            record.updated_at = now
            record.versions = [*record.versions, version.summary()]
            directory = self.root / project_id
            version_path = directory / "versions" / f"{version.version_id}.json"
            if directory.exists() and existing is None:
                raise FileExistsError("An unindexed project directory requires manual inspection.")
            version_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                _write_json(version_path, version.model_dump(mode="json"))
                _write_json(directory / "project.json", record.model_dump(mode="json"))
            except Exception:
                version_path.unlink(missing_ok=True)
                raise
            self._projects[project_id] = record
            return ProjectSnapshotCreated(project=self._summary(record), snapshot=version.summary())

    async def restore(self, project_id: str, version_id: str) -> ProjectRestoreResult:
        version = self.version(project_id, version_id)
        record = self._record(project_id)
        checks: list[ProjectImageCheck] = []
        issues: list[str] = []
        try:
            self.path_guard.ensure_non_destructive_batch(version.input_dir, version.output_dir)
        except (PathSecurityError, FileNotFoundError, OSError) as exc:
            issues.append(str(exc))
        for image in version.images:
            status: str = "unchanged"
            detail = ""
            try:
                source = self.path_guard.validate_readable_path(
                    image.source_path, must_exist=True, expect_dir=False,
                )
                _, digest = await file_fingerprint(source)
                if digest != image.source_sha256:
                    status = "changed"
                    detail = "The original's SHA-256 differs from this snapshot."
                else:
                    self._validate_recipe(image)
            except ProjectLutMissingError as exc:
                status = "missing_lut"
                detail = str(exc)
            except FileNotFoundError as exc:
                status = "missing"
                detail = str(exc)
            except (PathSecurityError, IsADirectoryError, OSError) as exc:
                status = "unavailable"
                detail = str(exc)
            if status != "unchanged":
                message = f"{image.filename}: {detail or status}"
                issues.append(message)
            checks.append(ProjectImageCheck(
                source_path=image.source_path, status=status, detail=detail,
            ))
        return ProjectRestoreResult(
            project=self._summary(record),
            snapshot=version,
            checks=checks,
            can_restore=not issues,
            issues=issues,
        )
