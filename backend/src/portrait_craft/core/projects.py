"""Durable project library, isolated per-project workspaces, immutable snapshots & mobile sync."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

from PIL import Image

from portrait_craft.core.delivery import file_fingerprint
from portrait_craft.core.luts import LutLibrary
from portrait_craft.core.models import ComputeMode, EditSettings, ExportRecipe, FaceEdit
from portrait_craft.core.pipeline import SUPPORTED_IMAGE_EXTENSIONS, RetouchPipeline
from portrait_craft.core.preset_v2 import PresetV2, resolve_preset_v2_slots_to_config
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.project_models import (
    MobileProjectIngestRequest,
    MobileProjectIngestResult,
    MobileProjectSyncRequest,
    MobileProjectSyncResult,
    ProjectCreateRequest,
    ProjectDefaultPresets,
    ProjectImage,
    ProjectImageCheck,
    ProjectImageRequest,
    ProjectImportRequest,
    ProjectImportResult,
    ProjectRecord,
    ProjectRelinkRequest,
    ProjectRelinkResult,
    ProjectRestoreResult,
    ProjectSnapshotCreated,
    ProjectStats,
    ProjectStatus,
    ProjectSummary,
    ProjectUpdateRequest,
    ProjectVersion,
    ProjectVersionRequest,
    ProjectWorkspacePhoto,
    ProjectWorkspaceState,
    ProjectWorkspaceUpdateRequest,
)
from portrait_craft.core.security import PathGuard, PathSecurityError

_ID = re.compile(r"[a-f0-9]{16}")
MAX_COLLAGE_COVERS = 3


def _cover_filename(slot: int) -> str:
    return "cover.jpg" if slot == 0 else f"cover_{slot}.jpg"


def _pick_collage_candidates(
    sources: list[str | Path],
    *,
    preferred_first: str = "",
    limit: int = MAX_COLLAGE_COVERS,
    path_guard: PathGuard | None = None,
) -> list[Path]:
    """Select up to `limit` distinct existing image paths with wide spread across the shoot."""
    deduped: list[Path] = []
    seen: set[str] = set()

    def _resolve_valid_candidate(raw_text: str) -> Path | None:
        if not raw_text:
            return None
        if path_guard is not None:
            try:
                cand = path_guard.validate_read_path(
                    raw_text,
                    must_exist=True,
                    expect_dir=False,
                    include_write_roots=True,
                )
            except (PathSecurityError, FileNotFoundError, IsADirectoryError, NotADirectoryError, OSError):
                return None
            return cand if cand.is_file() else None
        cand = Path(raw_text)
        return cand if cand.is_file() else None

    preferred_path: Path | None = None
    if preferred_first.strip():
        cand = _resolve_valid_candidate(preferred_first.strip())
        if cand is not None:
            preferred_path = cand
            seen.add(_norm_key(str(cand)))

    for raw in sources:
        text = str(raw).strip()
        if not text:
            continue
        cand = _resolve_valid_candidate(text)
        if cand is None:
            continue
        key = _norm_key(str(cand))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cand)

    picked: list[Path] = []
    if preferred_path is not None:
        picked.append(preferred_path)

    remaining = max(0, limit - len(picked))
    if remaining <= 0 or not deduped:
        return picked[:limit]

    if len(deduped) <= remaining:
        picked.extend(deduped)
        return picked[:limit]

    # Sample evenly across the shoot so the 3-photo collage shows variety instead of burst duplicates.
    if len(deduped) >= remaining * 2:
        step_indices = [int(i * (len(deduped) - 1) / max(1, remaining - 1)) for i in range(remaining)]
        used_idx: set[int] = set()
        for idx in step_indices:
            if idx not in used_idx:
                used_idx.add(idx)
                picked.append(deduped[idx])
        for idx, item in enumerate(deduped):
            if len(picked) >= limit:
                break
            if idx not in used_idx:
                used_idx.add(idx)
                picked.append(item)
    else:
        picked.extend(deduped[:remaining])
    return picked[:limit]


def _generate_collage_thumbnails(project_dir: Path, candidates: list[Path]) -> list[str]:
    """Render up to 3 compact JPEG thumbnails (cover.jpg, cover_1.jpg, cover_2.jpg)."""
    generated: list[str] = []
    for src in candidates:
        if len(generated) >= MAX_COLLAGE_COVERS:
            break
        slot = len(generated)
        max_edge = 640 if slot == 0 else 440
        target = project_dir / _cover_filename(slot)
        if _generate_cover_thumbnail(src, target, max_edge=max_edge):
            generated.append(str(src))
    if generated:
        for stale_slot in range(len(generated), MAX_COLLAGE_COVERS):
            stale = project_dir / _cover_filename(stale_slot)
            stale.unlink(missing_ok=True)
    return generated


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _norm_key(path_text: str) -> str:
    return os.path.normcase(str(Path(path_text).resolve(strict=False)))


def _dedup_paths(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        trimmed = raw.strip()
        if not trimmed:
            continue
        key = _norm_key(trimmed)
        if key not in seen:
            seen.add(key)
            out.append(trimmed)
    return out


def _remap_workspace_path(ws: ProjectWorkspaceState, old: str, new: str) -> None:
    ws.photos.pop(old, None)
    if ws.selected_path == old:
        ws.selected_path = new
    if ws.imported_paths is not None:
        ws.imported_paths = list(dict.fromkeys(new if p == old else p for p in ws.imported_paths))


def _reconcile_workspace_photos(
    current: ProjectWorkspaceState, ws: ProjectWorkspaceState, request: ProjectWorkspaceUpdateRequest,
) -> None:
    """Keep library membership distinct from an explicit snapshot's delivery list."""
    legacy = request.base_revision is None
    known = {p.photo_id: path for path, p in ws.photos.items() if p.photo_id}
    phone = {p.mobile_photo_id: path for path, p in ws.photos.items() if p.mobile_photo_id}
    visible = set(current.imported_paths or current.photos)
    added: list[str] = []
    for path, existing in current.photos.items():
        if existing.photo_id and existing.photo_id in request.removed_photo_ids:
            ws.photos.pop(path, None)
            if ws.imported_paths is not None:
                ws.imported_paths = [p for p in ws.imported_paths if p != path]
            if ws.selected_path == path:
                ws.selected_path = ""
                ws.active_recipe = None
            continue
        previous = known.get(existing.photo_id) or phone.get(existing.mobile_photo_id)
        if previous and previous != path and previous in ws.photos:
            draft = ws.photos[previous]
            _remap_workspace_path(ws, previous, path)
            ws.photos[path] = draft.model_copy(update={"source_path": path, "filename": existing.filename})
        incoming = ws.photos.get(path)
        if incoming is None:
            # Legacy clients replace local folder contents, but cannot know about an
            # upload that landed while their autosave was waiting. New clients delete by ID.
            if legacy and existing.origin != "mobile_upload":
                continue
            ws.photos[path] = existing
            if path in visible:
                added.append(path)
        elif legacy and existing.mobile_synced_at and incoming.mobile_synced_at != existing.mobile_synced_at:
            ws.photos[path] = existing.model_copy(update={"culling": {**existing.culling, **incoming.culling}})
            if ws.selected_path == path:
                ws.active_recipe = existing.recipe
        else:
            incoming.photo_id = existing.photo_id
    if not added:
        return
    if ws.imported_paths is not None:
        ws.imported_paths = list(dict.fromkeys([*ws.imported_paths, *added]))
    ws.source_dirs = _dedup_paths([*ws.source_dirs, *current.source_dirs])
    if not ws.input_dir:
        ws.input_dir = current.input_dir
    if ws.import_scope == "folder" and current.import_scope != "folder":
        ws.import_scope = current.import_scope
    if not ws.selected_path and current.selected_path in added:
        ws.selected_path = current.selected_path
        ws.active_recipe = current.active_recipe


def _keep_delayed_mobile_edit(
    photo: ProjectWorkspacePhoto, recipe: dict[str, Any], stack: dict[str, Any] | None, edited_at: datetime,
) -> bool:
    """Retain an older phone edit immediately before the active desktop edit, preserving redo."""
    history = photo.history or {}
    raw_entries = history.get("entries")
    entries = list(raw_entries) if isinstance(raw_entries, list) else []
    if (photo.recipe == recipe and photo.preset_stack == stack) or any(
        isinstance(item, dict) and item.get("recipe") == recipe and item.get("preset_stack") == stack
        for item in entries
    ):
        return False

    index = history.get("index", len(entries) - 1)
    active = entries[index] if isinstance(index, int) and 0 <= index < len(entries) else None
    desktop_time = (photo.updated_at or edited_at).isoformat()
    if (
        not isinstance(active, dict) or active.get("recipe") != photo.recipe
        or active.get("preset_stack") != photo.preset_stack
    ):
        index = len(entries)
        entries.append({
            "id": f"desktop_{uuid4().hex}", "label": "桌面配方", "created_at": desktop_time,
            "recipe": photo.recipe, "preset_stack": photo.preset_stack, "virtual_copy_id": "master",
        })
    entries.insert(index, {
        "id": f"mobile_{uuid4().hex}", "label": "手机同步配方", "created_at": edited_at.isoformat(),
        "recipe": recipe, "preset_stack": stack, "virtual_copy_id": "master",
    })
    photo.history = {**history, "entries": entries, "index": index + 1, "updated_at": desktop_time}
    return True


def _compute_stats(photos: dict[str, ProjectWorkspacePhoto]) -> ProjectStats:
    kept = 0
    rejected = 0
    edited = 0
    for item in photos.values():
        flag = str(item.culling.get("flag", "none")) if isinstance(item.culling, dict) else "none"
        if flag == "keep":
            kept += 1
        elif flag == "reject":
            rejected += 1
        has_history = bool(
            isinstance(item.history, dict) and int(item.history.get("index", 0) or 0) > 0,
        )
        has_stack = bool(
            isinstance(item.preset_stack, dict)
            and (item.preset_stack.get("portrait") or item.preset_stack.get("scene")),
        )
        has_recipe = bool(item.recipe and (item.recipe.get("strength_overrides") or item.recipe.get("adjustments")))
        if item.edited is True or (item.edited is None and (has_history or has_stack or has_recipe)):
            edited += 1
    return ProjectStats(
        total_images=len(photos),
        kept_images=kept,
        rejected_images=rejected,
        edited_images=edited,
    )


def _build_default_desktop_recipe_from_preset(
    preset_name: str = "natural_family",
    strength_overrides: dict[str, Any] | None = None,
    adjustments: dict[str, Any] | None = None,
    face_edits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve mobile/default edit fields into a complete validated desktop WorkbenchRecipe dict."""
    validated_adjustments = (
        EditSettings.model_validate(adjustments) if adjustments else None
    )
    validated_face_edits = (
        [FaceEdit.model_validate(item) for item in face_edits] if face_edits else None
    )
    resolved = resolve_preset(
        preset_name or "natural_family",
        strength_overrides or {},
        adjustments=validated_adjustments,
        face_edits=validated_face_edits,
    )
    export_recipe = ExportRecipe(
        preset=resolved.name,
        strength_overrides=resolved.strengths.model_dump(mode="json"),
        adjustments=resolved.adjustments,
        face_edits=resolved.face_edits,
    )
    return export_recipe.model_dump(mode="json")


def _preset_v2_to_stack_slot(item: PresetV2) -> dict[str, Any]:
    """Build a canonical desktop PresetStackState slot from a real PresetV2."""
    return {
        "presetId": item.id,
        "name": item.name,
        "kind": "portrait" if item.kind == "portrait" else "scene",
        "scopes": list(item.scopes),
        "strength": item.default_strength,
        "enabled": True,
        "childSafe": item.child_safe,
        "baseline": {
            "strengths": dict(item.payload.strengths),
            "adjustments": dict(item.payload.adjustments),
        },
        "manualDelta": {},
        "modified": False,
    }


def _resolve_project_default_recipe_and_stack(
    defaults: ProjectDefaultPresets,
    preset_lookup: dict[str, PresetV2] | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Resolve a project's default V2 (portrait/scene) or legacy preset into recipe + preset_stack."""
    if preset_lookup and (defaults.portrait_preset_id or defaults.scene_preset_id):
        v2_resolved = resolve_preset_v2_slots_to_config(
            preset_lookup,
            portrait_id=defaults.portrait_preset_id,
            scene_id=defaults.scene_preset_id,
        )
        if v2_resolved is not None:
            v2_cfg, portrait_item, scene_item = v2_resolved
            recipe = ExportRecipe(
                preset="child_safe" if v2_cfg.child_safe else (defaults.legacy_preset or "natural_family"),
                strength_overrides=v2_cfg.strengths.model_dump(mode="json"),
                adjustments=v2_cfg.adjustments,
            ).model_dump(mode="json")
            stack: dict[str, Any] = {"schemaVersion": 2}
            if portrait_item is not None:
                slot = _preset_v2_to_stack_slot(portrait_item)
                slot["strength"] = defaults.portrait_strength
                stack["portrait"] = slot
            if scene_item is not None:
                slot = _preset_v2_to_stack_slot(scene_item)
                slot["strength"] = defaults.scene_strength
                stack["scene"] = slot
            return recipe, stack
    if defaults.legacy_preset:
        return _build_default_desktop_recipe_from_preset(defaults.legacy_preset), None
    return {}, None


def _build_mobile_preset_stack_hint(
    req: MobileProjectIngestRequest,
    desktop_recipe: dict[str, Any],
    *,
    portrait_preset: PresetV2 | None = None,
    scene_preset: PresetV2 | None = None,
) -> dict[str, Any] | None:
    """Attach a transparent non-destructive PresetStackState slot when phone applied a preset."""
    if portrait_preset is not None or scene_preset is not None:
        return {
            "portrait": _preset_v2_to_stack_slot(portrait_preset) if portrait_preset is not None else None,
            "scene": _preset_v2_to_stack_slot(scene_preset) if scene_preset is not None else None,
        }
    preset_id = (req.mobile_preset_id or "").strip()
    if not preset_id:
        return None
    label = (req.mobile_preset_name or preset_id).strip()[:60]
    return {
        "portrait": None,
        "scene": {
            "presetId": f"mobile:{preset_id}"[:96],
            "name": f"{label} (手机同步)"[:60],
            "kind": "scene",
            "scopes": ["scene.tone_color", "scene.hsl_grading", "scene.lighting_backdrop"],
            "strength": 1.0,
            "enabled": True,
            "childSafe": req.preset == "child_safe",
            "baseline": {
                "strengths": desktop_recipe.get("strength_overrides", {}),
                "adjustments": desktop_recipe.get("adjustments", {}),
            },
            "manualDelta": {},
            "modified": False,
        },
    }


def _generate_cover_thumbnail(source_path: Path, cover_path: Path, *, max_edge: int = 640) -> bool:
    """Render an EXIF-oriented, sRGB-managed JPEG cover thumbnail; returns False for undecodable files."""
    if not source_path.is_file():
        return False
    cover_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cover_path.with_name(f".cover.{uuid4().hex}.tmp.jpg")
    try:
        from portrait_craft.core.color import (
            SRGB_ICC,
            _convert_opened_to_srgb,
            ensure_heif_registered,
        )

        ensure_heif_registered()
        try:
            with Image.open(source_path) as img:
                rgb = _convert_opened_to_srgb(img)
                rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                rgb.save(tmp, format="JPEG", quality=85, optimize=True, icc_profile=SRGB_ICC)
        except Exception:
            # Fallback for camera RAW files using binary handle (safe on non-ASCII Windows paths).
            import io

            import rawpy

            with source_path.open("rb") as fh, rawpy.imread(fh) as raw:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    with Image.open(io.BytesIO(thumb.data)) as img:
                        rgb = _convert_opened_to_srgb(img)
                        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                        rgb.save(tmp, format="JPEG", quality=85, optimize=True, icc_profile=SRGB_ICC)
                else:
                    rgb = Image.fromarray(thumb.data).convert("RGB")
                    rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                    rgb.save(tmp, format="JPEG", quality=85, optimize=True, icc_profile=SRGB_ICC)
        tmp.replace(cover_path)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


class ProjectNotFoundError(KeyError):
    """The project or version is not present in the local project library."""


class WorkspaceConflictError(Exception):
    """A desktop draft was based on an older revision of this workspace."""


class ProjectLutMissingError(ValueError):
    """A snapshot depends on a LUT that is not installed in this asset library."""


class ProjectStore:
    """Store project metadata, isolated editable workspaces, covers, and immutable snapshots."""

    def __init__(
        self,
        root: Path,
        *,
        path_guard: PathGuard,
        pipeline: RetouchPipeline,
        lut_library: LutLibrary,
        preset_library: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = root.resolve(strict=False)
        self.path_guard = path_guard
        self.pipeline = pipeline
        self.lut_library = lut_library
        self.preset_library = preset_library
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
            # Seamless v1 -> v2 upgrade in memory without mutating disk until next save.
            source_dirs = list(record.source_dirs)
            if record.input_dir and not source_dirs:
                source_dirs = [record.input_dir]
            status = record.status
            if record.schema_version == 1 and versions and status == "draft":
                status = "retouching"
            stats = record.stats
            if record.schema_version == 1 and stats.total_images == 0 and versions:
                stats = ProjectStats(total_images=versions[-1].image_count)
            cover_count = 0
            for slot in range(MAX_COLLAGE_COVERS):
                if (path.parent / _cover_filename(slot)).is_file():
                    cover_count += 1
                else:
                    break
            has_cover = cover_count > 0
            self._projects[record.project_id] = record.model_copy(
                update={
                    "versions": versions,
                    "source_dirs": source_dirs,
                    "status": status,
                    "stats": stats,
                    "has_cover_thumb": has_cover,
                    "cover_thumb_count": cover_count,
                },
            )

    @staticmethod
    def _summary(record: ProjectRecord) -> ProjectSummary:
        cover_count = record.cover_thumb_count or (1 if record.has_cover_thumb else 0)
        cover_urls = [
            f"/projects/{record.project_id}/cover?slot={slot}"
            for slot in range(cover_count)
        ]
        return ProjectSummary(
            project_id=record.project_id,
            project_name=record.project_name,
            client_name=record.client_name,
            notes=record.notes,
            status=record.status,
            origin=record.origin,
            mobile_project_id=record.mobile_project_id,
            input_dir=record.input_dir,
            source_dirs=list(record.source_dirs),
            output_dir=record.output_dir,
            default_presets=record.default_presets,
            has_cover_thumb=cover_count > 0,
            cover_url=(
                f"/projects/{record.project_id}/cover"
                if cover_count > 0
                else None
            ),
            cover_urls=cover_urls,
            stats=record.stats,
            created_at=record.created_at,
            updated_at=record.updated_at,
            last_opened_at=record.last_opened_at,
            versions=sorted(record.versions, key=lambda version: version.version, reverse=True),
        )

    def _project_dir(self, project_id: str) -> Path:
        return self.root / project_id

    def _workspace_path(self, project_id: str) -> Path:
        return self._project_dir(project_id) / "workspace.json"

    def _cover_path(self, project_id: str, slot: int = 0) -> Path:
        return self._project_dir(project_id) / _cover_filename(slot)

    async def _ensure_collage_covers(
        self,
        record: ProjectRecord,
        candidate_paths: list[str | Path],
        *,
        force: bool = False,
        preferred_first: str = "",
    ) -> None:
        if not force and record.cover_thumb_count >= MAX_COLLAGE_COVERS:
            return
        chosen = _pick_collage_candidates(
            candidate_paths,
            preferred_first=preferred_first or record.cover_image_path,
            limit=MAX_COLLAGE_COVERS,
            path_guard=self.path_guard,
        )
        if not chosen:
            return
        if not force and len(chosen) <= record.cover_thumb_count:
            return
        generated = await asyncio.to_thread(
            _generate_collage_thumbnails,
            self._project_dir(record.project_id),
            chosen,
        )
        if generated:
            record.cover_image_paths = generated
            record.cover_image_path = generated[0]
            record.cover_thumb_count = len(generated)
            record.has_cover_thumb = True

    def _record(self, project_id: str) -> ProjectRecord:
        if not _ID.fullmatch(project_id) or project_id not in self._projects:
            raise ProjectNotFoundError("This local project does not exist.")
        return self._projects[project_id]

    def _persist_record(self, record: ProjectRecord) -> None:
        directory = self._project_dir(record.project_id)
        directory.mkdir(parents=True, exist_ok=True)
        _write_json(directory / "project.json", record.model_dump(mode="json"))
        self._projects[record.project_id] = record

    def list(
        self,
        *,
        status: ProjectStatus | None = None,
        q: str | None = None,
        include_archived: bool = True,
    ) -> list[ProjectSummary]:
        needle = (q or "").strip().lower()
        items: list[ProjectRecord] = []
        for record in self._projects.values():
            if not include_archived and record.status == "archived":
                continue
            if status is not None and record.status != status:
                continue
            if needle:
                haystack = f"{record.project_name} {record.client_name} {record.notes} {record.input_dir}".lower()
                if needle not in haystack:
                    continue
            items.append(record)
        items.sort(key=lambda r: (r.last_opened_at or r.updated_at, r.updated_at), reverse=True)
        return [self._summary(record) for record in items]

    def get(self, project_id: str) -> ProjectSummary:
        return self._summary(self._record(project_id))

    def get_cover_path(self, project_id: str, slot: int = 0) -> Path | None:
        record = self._record(project_id)
        if slot < 0 or slot >= MAX_COLLAGE_COVERS:
            return None
        cover = self._cover_path(record.project_id, slot)
        return cover if cover.is_file() else None

    def _scan_dir_images(self, folder: Path, *, recursive: bool = False) -> list[Path]:
        iterator = folder.rglob("*") if recursive else folder.iterdir()
        found: list[Path] = []
        for entry in sorted(iterator):
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                found.append(entry.resolve(strict=False))
        return found

    def _load_workspace_unlocked(self, record: ProjectRecord) -> ProjectWorkspaceState:
        ws_path = self._workspace_path(record.project_id)
        if ws_path.is_file():
            try:
                ws = ProjectWorkspaceState.model_validate_json(ws_path.read_text(encoding="utf-8"))
                if ws.project_id != record.project_id:
                    raise ValueError("Workspace belongs to another project.")
                # A legacy workspace must return the same identity even before its first save.
                for path, photo in ws.photos.items():
                    if not photo.photo_id:
                        photo.photo_id = uuid5(NAMESPACE_URL, f"{ws.project_id}/{path}").hex
                return ws
            except (OSError, ValueError) as exc:
                raise ValueError("无法读取当前项目工作区，已保留原存档。请检查 workspace.json。") from exc
        # Seed from latest immutable snapshot if this was an older v1 project.
        photos: dict[str, ProjectWorkspacePhoto] = {}
        selected_path = ""
        output_dir = record.output_dir
        compute_mode = ComputeMode.LOCAL
        if record.versions:
            try:
                latest_ver = self.version(record.project_id, record.versions[-1].version_id)
                selected_path = latest_ver.selected_path
                output_dir = latest_ver.output_dir
                compute_mode = latest_ver.compute_mode
                for img in latest_ver.images:
                    photos[img.source_path] = ProjectWorkspacePhoto(
                        photo_id=uuid5(NAMESPACE_URL, f"{record.project_id}/{img.source_path}").hex,
                        source_path=img.source_path,
                        filename=img.filename,
                        origin="local_folder",
                        source_sha256=img.source_sha256,
                        recipe=img.recipe.model_dump(mode="json"),
                        edited=img.edited,
                        culling={
                            "rating": img.rating,
                            "flag": img.flag,
                            "color_label": img.color_label,
                            "comment": img.comment,
                        },
                        updated_at=latest_ver.created_at,
                    )
            except (ProjectNotFoundError, ValueError):
                pass
        return ProjectWorkspaceState(
            project_id=record.project_id,
            revision=record.versions[-1].version if record.versions else 0,
            input_dir=record.input_dir,
            source_dirs=list(record.source_dirs),
            output_dir=output_dir,
            compute_mode=compute_mode,
            selected_path=selected_path,
            import_scope="files" if photos else "folder",
            imported_paths=list(photos) or None,
            photos=photos,
            updated_at=record.updated_at,
        )

    def _save_workspace_unlocked(self, ws: ProjectWorkspaceState) -> None:
        ws_path = self._workspace_path(ws.project_id)
        ws.revision += 1
        for photo in ws.photos.values():
            if not photo.photo_id:
                photo.photo_id = uuid4().hex
        _write_json(ws_path, ws.model_dump(mode="json"))

    def _compute_offline_paths(self, photos: dict[str, ProjectWorkspacePhoto]) -> list[str]:
        offline: list[str] = []
        for item in photos.values():
            try:
                p = self.path_guard.validate_read_path(
                    item.source_path,
                    must_exist=True,
                    expect_dir=False,
                    include_write_roots=True,
                )
                if not p.is_file():
                    offline.append(item.source_path)
            except (PathSecurityError, FileNotFoundError, IsADirectoryError, NotADirectoryError, OSError):
                offline.append(item.source_path)
        return offline

    async def create_project(self, request: ProjectCreateRequest) -> ProjectSummary:
        name = request.project_name.strip()
        if not name:
            raise ValueError("Project name cannot be empty.")

        validated_input_dir = ""
        source_dirs: list[str] = []
        initial_files: list[Path] = []
        if request.input_dir.strip():
            in_dir = self.path_guard.validate_readable_path(
                request.input_dir.strip(), must_exist=True, expect_dir=True,
            )
            validated_input_dir = str(in_dir)
            source_dirs = [validated_input_dir]
            initial_files = await asyncio.to_thread(
                self._scan_dir_images, in_dir, recursive=request.recursive,
            )

        validated_output_dir = ""
        if request.output_dir.strip():
            out_dir = self.path_guard.validate_write_path(request.output_dir.strip())
            if validated_input_dir:
                self.path_guard.ensure_non_destructive_batch(validated_input_dir, out_dir)
            validated_output_dir = str(out_dir)

        async with self._lock:
            now = self.clock()
            project_id = uuid4().hex[:16]
            while project_id in self._projects or self._project_dir(project_id).exists():
                project_id = uuid4().hex[:16]

            photos: dict[str, ProjectWorkspacePhoto] = {}
            preset_lookup = (
                self.preset_library.all_by_id()
                if self.preset_library is not None and hasattr(self.preset_library, "all_by_id")
                else None
            )
            default_recipe, default_stack = _resolve_project_default_recipe_and_stack(
                request.default_presets,
                preset_lookup,
            )
            for file_path in initial_files:
                photos[str(file_path)] = ProjectWorkspacePhoto(
                    source_path=str(file_path),
                    filename=file_path.name,
                    origin="local_folder",
                    recipe=dict(default_recipe),
                    preset_stack=dict(default_stack) if default_stack is not None else None,
                    updated_at=now,
                )

            status: ProjectStatus = request.status or ("culling" if photos else "draft")

            ws = ProjectWorkspaceState(
                project_id=project_id,
                input_dir=validated_input_dir,
                source_dirs=source_dirs,
                output_dir=validated_output_dir,
                selected_path=str(initial_files[0]) if initial_files else "",
                import_scope="folder",
                photos=photos,
                updated_at=now,
            )
            record = ProjectRecord(
                schema_version=2,
                project_id=project_id,
                project_name=name,
                client_name=request.client_name.strip(),
                notes=request.notes.strip(),
                status=status,
                origin=request.origin,
                input_dir=validated_input_dir,
                source_dirs=source_dirs,
                output_dir=validated_output_dir,
                default_presets=request.default_presets,
                stats=_compute_stats(photos),
                created_at=now,
                updated_at=now,
                last_opened_at=now,
            )
            if initial_files:
                await self._ensure_collage_covers(record, list(initial_files), force=True)
            self._save_workspace_unlocked(ws)
            self._persist_record(record)
            return self._summary(record)

    async def update_project(self, project_id: str, request: ProjectUpdateRequest) -> ProjectSummary:
        async with self._lock:
            record = self._record(project_id).model_copy(deep=True)
            now = self.clock()
            if request.project_name is not None:
                clean = request.project_name.strip()
                if not clean:
                    raise ValueError("Project name cannot be empty.")
                record.project_name = clean
            if request.client_name is not None:
                record.client_name = request.client_name.strip()
            if request.notes is not None:
                record.notes = request.notes.strip()
            if request.status is not None:
                record.status = request.status
            if request.output_dir is not None:
                trimmed = request.output_dir.strip()
                if trimmed:
                    out_dir = self.path_guard.validate_write_path(trimmed)
                    if record.input_dir:
                        self.path_guard.ensure_non_destructive_batch(record.input_dir, out_dir)
                    record.output_dir = str(out_dir)
                else:
                    record.output_dir = ""
                ws = self._load_workspace_unlocked(record)
                ws.output_dir = record.output_dir
                ws.updated_at = now
                self._save_workspace_unlocked(ws)
            if request.default_presets is not None:
                record.default_presets = request.default_presets
            if request.cover_image_path is not None:
                cpath = request.cover_image_path.strip()
                if cpath:
                    src = self.path_guard.validate_readable_path(cpath, must_exist=True, expect_dir=False)
                    ws = self._load_workspace_unlocked(record)
                    pool: list[str | Path] = [
                        *record.cover_image_paths,
                        *(p.source_path for p in ws.photos.values()),
                    ]
                    await self._ensure_collage_covers(
                        record,
                        pool,
                        force=True,
                        preferred_first=str(src),
                    )
            if request.mark_opened:
                record.last_opened_at = now
            record.updated_at = now
            self._persist_record(record)
            return self._summary(record)

    async def delete_project(self, project_id: str) -> dict[str, Any]:
        """Remove project metadata and workspace JSON ONLY; never delete original photos."""
        async with self._lock:
            record = self._record(project_id)
            directory = self._project_dir(record.project_id)
            self._projects.pop(record.project_id, None)
            if directory.exists():
                await asyncio.to_thread(shutil.rmtree, directory, True)
            return {"deleted": True, "project_id": record.project_id}

    async def get_workspace(self, project_id: str) -> ProjectWorkspaceState:
        async with self._lock:
            record = self._record(project_id)
            ws = self._load_workspace_unlocked(record)
            offline = await asyncio.to_thread(self._compute_offline_paths, ws.photos)
            return ws.model_copy(update={"offline_paths": offline})

    async def save_workspace(
        self,
        project_id: str,
        payload: ProjectWorkspaceUpdateRequest,
    ) -> ProjectWorkspaceState:
        async with self._lock:
            record = self._record(project_id).model_copy(deep=True)
            current = self._load_workspace_unlocked(record)
            if payload.base_revision is not None and payload.base_revision != current.revision:
                raise WorkspaceConflictError("项目已更新，请合并最新记录后重试。")
            now = self.clock()

            source_dirs = _dedup_paths(
                ([payload.input_dir] if payload.input_dir.strip() else []) + list(payload.source_dirs),
            )
            ws = ProjectWorkspaceState(
                project_id=project_id,
                revision=current.revision,
                input_dir=payload.input_dir.strip(),
                source_dirs=source_dirs,
                output_dir=payload.output_dir.strip(),
                compute_mode=payload.compute_mode,
                selected_path=payload.selected_path.strip(),
                import_scope=payload.import_scope,
                imported_paths=payload.imported_paths,
                active_recipe=payload.active_recipe,
                photos=payload.photos,
                last_sync=payload.last_sync,
                updated_at=now,
            )
            _reconcile_workspace_photos(current, ws, payload)
            self._save_workspace_unlocked(ws)

            record.input_dir = ws.input_dir or record.input_dir
            if ws.import_scope == "folder" and ws.input_dir:
                record.source_dirs = [ws.input_dir]
            elif ws.source_dirs:
                record.source_dirs = _dedup_paths([*record.source_dirs, *ws.source_dirs])
            record.output_dir = ws.output_dir
            record.stats = _compute_stats(ws.photos)
            if record.status == "draft" and record.stats.total_images > 0:
                record.status = "culling"
            if ws.photos and record.cover_thumb_count < MAX_COLLAGE_COVERS:
                await self._ensure_collage_covers(
                    record,
                    [p.source_path for p in ws.photos.values()],
                )
            record.updated_at = now
            record.last_opened_at = now
            self._persist_record(record)
            offline = await asyncio.to_thread(self._compute_offline_paths, ws.photos)
            return ws.model_copy(update={"offline_paths": offline})

    async def import_sources(
        self,
        project_id: str,
        request: ProjectImportRequest,
    ) -> ProjectImportResult:
        discovered: list[tuple[Path, str]] = []
        new_dirs: list[str] = []

        if request.folder and request.folder.strip():
            folder = self.path_guard.validate_readable_path(
                request.folder.strip(), must_exist=True, expect_dir=True,
            )
            new_dirs.append(str(folder))
            scanned = await asyncio.to_thread(
                self._scan_dir_images, folder, recursive=request.recursive,
            )
            discovered.extend((p, "local_folder") for p in scanned)

        for raw_path in request.paths:
            if not raw_path.strip():
                continue
            src = self.path_guard.validate_readable_path(
                raw_path.strip(), must_exist=True, expect_dir=False,
            )
            if src.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            discovered.append((src, "local_file"))
            new_dirs.append(str(src.parent))

        async with self._lock:
            record = self._record(project_id).model_copy(deep=True)
            ws = self._load_workspace_unlocked(record)
            now = self.clock()
            existing_keys = {_norm_key(p) for p in ws.photos}
            added_paths: list[str] = []
            skipped = 0

            preset_lookup = (
                self.preset_library.all_by_id()
                if self.preset_library is not None and hasattr(self.preset_library, "all_by_id")
                else None
            )
            default_recipe, default_stack = (
                _resolve_project_default_recipe_and_stack(record.default_presets, preset_lookup)
                if request.apply_default_presets
                else ({}, None)
            )

            for file_path, origin in discovered:
                key = _norm_key(str(file_path))
                if key in existing_keys:
                    skipped += 1
                    continue
                existing_keys.add(key)
                path_str = str(file_path)
                ws.photos[path_str] = ProjectWorkspacePhoto(
                    source_path=path_str,
                    filename=file_path.name,
                    origin="local_folder" if origin == "local_folder" else "local_file",
                    recipe=dict(default_recipe),
                    preset_stack=dict(default_stack) if default_stack is not None else None,
                    updated_at=now,
                )
                added_paths.append(path_str)

            all_dirs = _dedup_paths([*ws.source_dirs, *new_dirs])
            ws.source_dirs = all_dirs
            if not ws.input_dir and all_dirs:
                ws.input_dir = all_dirs[0]
            if len(all_dirs) > 1:
                ws.import_scope = "mixed"
            elif request.paths and not request.folder:
                ws.import_scope = "files"
            if not ws.selected_path and added_paths:
                ws.selected_path = added_paths[0]
            if ws.imported_paths is not None:
                ws.imported_paths = list(dict.fromkeys([*ws.imported_paths, *added_paths]))
            ws.updated_at = now
            self._save_workspace_unlocked(ws)

            record.source_dirs = all_dirs
            record.input_dir = ws.input_dir
            record.stats = _compute_stats(ws.photos)
            if record.status == "draft" and record.stats.total_images > 0:
                record.status = "culling"
            if ws.photos and record.cover_thumb_count < MAX_COLLAGE_COVERS:
                await self._ensure_collage_covers(
                    record,
                    [p.source_path for p in ws.photos.values()],
                )
            record.updated_at = now
            self._persist_record(record)
            return ProjectImportResult(
                project=self._summary(record),
                added_count=len(added_paths),
                skipped_count=skipped,
                added_paths=added_paths,
            )

    async def relink_directory(
        self,
        project_id: str,
        request: ProjectRelinkRequest,
    ) -> ProjectRelinkResult:
        new_root = self.path_guard.validate_readable_path(
            request.new_dir.strip(), must_exist=True, expect_dir=True,
        )
        new_root_resolved = new_root.resolve(strict=False)
        old_prefix_norm = os.path.normcase(str(Path(request.old_prefix.strip()).resolve(strict=False)))
        old_prefix_raw = os.path.normcase(request.old_prefix.strip().rstrip("/\\"))

        def remap_path(original: str) -> str | None:
            orig_trimmed = original.strip()
            if not orig_trimmed:
                return None
            orig_resolved_str = str(Path(orig_trimmed).resolve(strict=False))
            orig_norm = os.path.normcase(orig_resolved_str)
            orig_raw = os.path.normcase(orig_trimmed)
            rel_tail: str | None = None
            for pref in (old_prefix_norm, old_prefix_raw):
                if orig_norm == pref or orig_raw == pref:
                    return str(new_root_resolved)
                sep_pref = pref + os.sep
                if orig_norm.startswith(sep_pref):
                    rel_tail = orig_resolved_str[len(sep_pref):]
                    break
                alt_sep = pref + "/"
                if orig_raw.startswith(alt_sep):
                    rel_tail = orig_trimmed[len(alt_sep):]
                    break
                win_sep = pref + "\\"
                if orig_raw.startswith(win_sep):
                    rel_tail = orig_trimmed[len(win_sep):]
                    break
            if rel_tail is None:
                return None
            rel_parts = [part for part in rel_tail.replace("\\", "/").split("/") if part and part != "."]
            if any(part == ".." for part in rel_parts):
                return None
            candidate = (new_root_resolved / Path(*rel_parts)).resolve(strict=False)
            if not candidate.is_relative_to(new_root_resolved):
                return None
            try:
                validated = self.path_guard.validate_read_path(
                    candidate,
                    must_exist=False,
                    include_write_roots=True,
                )
            except PathSecurityError:
                return None
            if not validated.is_relative_to(new_root_resolved):
                return None
            return str(validated)

        async with self._lock:
            record = self._record(project_id).model_copy(deep=True)
            ws = self._load_workspace_unlocked(record)
            now = self.clock()

            new_photos: dict[str, ProjectWorkspacePhoto] = {}
            relinked = 0
            for key_path, item in ws.photos.items():
                mapped = remap_path(item.source_path)
                if mapped and Path(mapped).is_file():
                    updated_item = item.model_copy(update={"source_path": mapped, "updated_at": now})
                    new_photos[mapped] = updated_item
                    relinked += 1
                else:
                    new_photos[key_path] = item

            ws.photos = new_photos
            if ws.imported_paths is not None:
                ws.imported_paths = [
                    mapped if (mapped := remap_path(path)) and mapped in new_photos else path
                    for path in ws.imported_paths
                ]
            if ws.input_dir:
                mapped_in = remap_path(ws.input_dir)
                if mapped_in:
                    ws.input_dir = mapped_in
            ws.source_dirs = _dedup_paths(
                [remap_path(d) or d for d in ws.source_dirs] + [str(new_root)],
            )
            if ws.selected_path:
                mapped_sel = remap_path(ws.selected_path)
                if mapped_sel and mapped_sel in new_photos:
                    ws.selected_path = mapped_sel
            ws.updated_at = now
            self._save_workspace_unlocked(ws)

            record.input_dir = ws.input_dir or str(new_root)
            record.source_dirs = ws.source_dirs
            record.stats = _compute_stats(ws.photos)
            record.updated_at = now
            self._persist_record(record)

            offline = await asyncio.to_thread(self._compute_offline_paths, ws.photos)
            return ProjectRelinkResult(
                project=self._summary(record),
                relinked_count=relinked,
                still_missing_count=len(offline),
                offline_paths=offline,
            )

    async def sync_mobile_project(self, request: MobileProjectSyncRequest) -> MobileProjectSyncResult:
        """Idempotently create or update the desktop project paired with a mobile shoot project."""
        mobile_id = request.mobile_project_id.strip()
        clean_name = request.project_name.strip()
        if not mobile_id or not clean_name:
            raise ValueError("mobile_project_id and project_name are required.")

        async with self._lock:
            now = self.clock()
            existing = next(
                (r for r in self._projects.values() if r.mobile_project_id == mobile_id),
                None,
            )
            if existing is not None:
                record = existing.model_copy(deep=True)
                record.project_name = clean_name
                if request.client_name.strip():
                    record.client_name = request.client_name.strip()
                if request.notes.strip():
                    record.notes = request.notes.strip()
                if request.backend_preset:
                    record.default_presets.legacy_preset = request.backend_preset.strip()
                record.updated_at = now
                self._persist_record(record)
                return MobileProjectSyncResult(project=self._summary(record), created=False)

            project_id = uuid4().hex[:16]
            while project_id in self._projects or self._project_dir(project_id).exists():
                project_id = uuid4().hex[:16]

            defaults = ProjectDefaultPresets(
                legacy_preset=(request.backend_preset or "").strip() or None,
            )
            ws = ProjectWorkspaceState(
                project_id=project_id,
                import_scope="files",
                updated_at=now,
            )
            record = ProjectRecord(
                schema_version=2,
                project_id=project_id,
                project_name=clean_name,
                client_name=request.client_name.strip(),
                notes=request.notes.strip(),
                status="draft",
                origin="mobile_sync",
                mobile_project_id=mobile_id,
                default_presets=defaults,
                created_at=now,
                updated_at=now,
            )
            self._save_workspace_unlocked(ws)
            self._persist_record(record)
            return MobileProjectSyncResult(project=self._summary(record), created=True)

    async def ingest_mobile_photo(
        self,
        project_id: str,
        request: MobileProjectIngestRequest,
        *,
        inbox_root: Path,
        preset_lookup: dict[str, PresetV2] | None = None,
    ) -> MobileProjectIngestResult:
        """Induct a phone-uploaded photo inside `_mobile_remote/inbox` into a desktop project
        along with all on-phone color grading, retouching sliders, and preset metadata.
        """
        staged = self.path_guard.validate_readable_path(
            request.staged_path.strip(), must_exist=True, expect_dir=False,
        )
        resolved_inbox = inbox_root.resolve(strict=False)
        try:
            staged.relative_to(resolved_inbox)
        except ValueError as exc:
            raise PathSecurityError(
                "Mobile project ingest only accepts files staged inside the workstation mobile inbox.",
            ) from exc

        if staged.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported mobile project image format: {staged.suffix}")

        v2_resolved = (
            resolve_preset_v2_slots_to_config(
                preset_lookup,
                portrait_id=request.v2_portrait_id,
                scene_id=request.v2_scene_id,
                combo_id=request.v2_combo_id,
            )
            if preset_lookup
            and (request.v2_portrait_id or request.v2_scene_id or request.v2_combo_id)
            else None
        )
        if v2_resolved is not None:
            v2_cfg, portrait_item, scene_item = v2_resolved
            validated_face_edits = (
                [FaceEdit.model_validate(item) for item in request.face_edits]
                if request.face_edits
                else []
            )
            desktop_recipe = ExportRecipe(
                preset=request.preset or "natural_family",
                strength_overrides=v2_cfg.strengths.model_dump(mode="json"),
                adjustments=v2_cfg.adjustments,
                face_edits=validated_face_edits,
            ).model_dump(mode="json")
            preset_stack = _build_mobile_preset_stack_hint(
                request,
                desktop_recipe,
                portrait_preset=portrait_item,
                scene_preset=scene_item,
            )
        else:
            desktop_recipe = _build_default_desktop_recipe_from_preset(
                request.preset,
                request.strength_overrides,
                request.adjustments,
                request.face_edits,
            )
            preset_stack = _build_mobile_preset_stack_hint(request, desktop_recipe)
        if request.color_match:
            desktop_recipe["color_match"] = request.color_match

        async with self._lock:
            record = self._record(project_id).model_copy(deep=True)
            ws = self._load_workspace_unlocked(record)
            now = self.clock()
            staged_str = str(staged)
            staged_dir = str(staged.parent)

            existing_photo = ws.photos.get(staged_str)
            if existing_photo is None and request.mobile_photo_id:
                existing_photo = next(
                    (p for p in ws.photos.values() if p.mobile_photo_id == request.mobile_photo_id),
                    None,
                )

            preserved_desktop = False
            if (
                existing_photo is not None
                and existing_photo.updated_at is not None
                and request.updated_at is not None
                and existing_photo.mobile_synced_at is not None
                and existing_photo.updated_at > existing_photo.mobile_synced_at
                and request.updated_at <= existing_photo.updated_at
            ):
                # Desktop photographer already refined this photo after the phone's timestamp.
                preserved_desktop = True
                photo_entry = existing_photo
                if not _keep_delayed_mobile_edit(photo_entry, desktop_recipe, preset_stack, request.updated_at):
                    return MobileProjectIngestResult(
                        project=self._summary(record), staged_path=photo_entry.source_path,
                        imported=False, preserved_desktop_edits=True,
                    )
            else:
                updated_history: dict[str, Any] | None = None
                if existing_photo and isinstance(existing_photo.history, dict):
                    raw_entries = existing_photo.history.get("entries")
                    if isinstance(raw_entries, list) and raw_entries:
                        entries_copy = list(raw_entries)
                        new_entry: dict[str, Any] = {
                            "id": f"mobile_sync_{len(entries_copy)}_{int(now.timestamp())}",
                            "label": "手机同步更新",
                            "created_at": now.isoformat(),
                            "recipe": desktop_recipe,
                            "virtual_copy_id": "master",
                        }
                        if preset_stack is not None:
                            new_entry["preset_stack"] = preset_stack
                        entries_copy.append(new_entry)
                        updated_history = {
                            **existing_photo.history,
                            "entries": entries_copy,
                            "index": len(entries_copy) - 1,
                            "updated_at": now.isoformat(),
                        }
                    else:
                        updated_history = existing_photo.history
                photo_entry = ProjectWorkspacePhoto(
                    photo_id=existing_photo.photo_id if existing_photo else None,
                    source_path=staged_str,
                    filename=(request.filename or staged.name).strip() or staged.name,
                    origin="mobile_upload",
                    mobile_photo_id=request.mobile_photo_id or (existing_photo.mobile_photo_id if existing_photo else None),
                    source_sha256=request.source_sha256,
                    recipe=desktop_recipe,
                    preset_stack=preset_stack,
                    culling=dict(request.culling) if request.culling else (
                        dict(existing_photo.culling) if existing_photo else {}
                    ),
                    history=updated_history,
                    mobile_synced_at=now,
                    updated_at=now,
                )
                if existing_photo and existing_photo.source_path != staged_str:
                    # A retry can stage the same phone photo under a fresh filename.
                    _remap_workspace_path(ws, existing_photo.source_path, staged_str)
                ws.photos[staged_str] = photo_entry
                if ws.selected_path == staged_str:
                    ws.active_recipe = desktop_recipe

                ws.source_dirs = _dedup_paths([*ws.source_dirs, staged_dir])
                if not ws.input_dir:
                    ws.input_dir = staged_dir
                    ws.import_scope = "files"
                elif ws.import_scope == "folder" and _norm_key(ws.input_dir) != _norm_key(staged_dir):
                    ws.import_scope = "mixed"
                if not ws.selected_path:
                    ws.selected_path = staged_str
                    ws.active_recipe = photo_entry.recipe
                if ws.imported_paths is not None and existing_photo is None:
                    ws.imported_paths.append(staged_str)
            ws.updated_at = now
            self._save_workspace_unlocked(ws)

            record.source_dirs = ws.source_dirs
            record.input_dir = ws.input_dir
            record.stats = _compute_stats(ws.photos)
            if record.status == "draft" and record.stats.total_images > 0:
                record.status = "retouching"
            if ws.photos and record.cover_thumb_count < MAX_COLLAGE_COVERS:
                await self._ensure_collage_covers(
                    record,
                    [p.source_path for p in ws.photos.values()],
                )
            record.updated_at = now
            self._persist_record(record)
            return MobileProjectIngestResult(
                project=self._summary(record),
                staged_path=photo_entry.source_path,
                imported=existing_photo is None,
                preserved_desktop_edits=preserved_desktop,
            )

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
        project_id = (
            request.project_id
            if request.project_id
            else hashlib.sha256(os.path.normcase(str(input_dir)).encode("utf-8")).hexdigest()[:16]
        )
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
            if recipe.adjustments and recipe.adjustments.cleanup_id:
                await asyncio.to_thread(self.pipeline.cleanup_store.verify, recipe.adjustments.cleanup_id, digest)
            images.append(ProjectImage(
                source_path=str(source),
                recipe=recipe,
                edited=item.edited,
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
            if (
                existing
                and not request.project_id
                and existing.input_dir
                and existing.input_dir != str(input_dir)
            ):
                raise ValueError("The project path changed; create a new project instead.")
            if request.project_id and existing is None:
                raise ProjectNotFoundError("Target project for snapshot does not exist.")
            now = self.clock()
            version = ProjectVersion(
                version_id=uuid4().hex[:16],
                project_id=project_id,
                version=(existing.versions[-1].version + 1) if (existing and existing.versions) else 1,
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
                schema_version=2,
                project_id=project_id,
                project_name=project_name,
                status="retouching",
                input_dir=str(input_dir),
                source_dirs=[str(input_dir)],
                output_dir=str(output_dir),
                stats=ProjectStats(total_images=len(images)),
                created_at=now,
                updated_at=now,
            )
            record.project_name = project_name
            if not record.input_dir:
                record.input_dir = str(input_dir)
            record.source_dirs = _dedup_paths([*record.source_dirs, str(input_dir)])
            record.output_dir = str(output_dir)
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
                    if image.recipe.adjustments and image.recipe.adjustments.cleanup_id:
                        await asyncio.to_thread(self.pipeline.cleanup_store.verify, image.recipe.adjustments.cleanup_id, digest)
            except ProjectLutMissingError as exc:
                status = "missing_lut"
                detail = str(exc)
            except FileNotFoundError as exc:
                status = "missing"
                detail = str(exc)
            except (PathSecurityError, IsADirectoryError, OSError, ValueError) as exc:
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
