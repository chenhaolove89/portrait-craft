"""Locally managed open directory library for Portrait Craft Preset v2 (.pcpreset / .pcpack.zip)."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from portrait_craft.core.builtin_presets_v2 import (
    BUILTIN_PRESETS_V2,
    BUILTIN_PRESETS_V2_BY_ID,
)
from portrait_craft.core.luts import LutLibrary
from portrait_craft.core.preset_v2 import (
    NON_PORTABLE_ADJUSTMENT_KEYS,
    PORTRAIT_SCOPES,
    SCENE_SCOPES,
    LegacyPresetItem,
    PresetKind,
    PresetOrigin,
    PresetPayload,
    PresetV2,
    PresetV2CreateRequest,
    PresetV2UpdateRequest,
    detect_non_neutral_scopes,
    filter_payload_by_scopes,
    sanitize_preset_id,
)

MAX_PRESET_FILE_BYTES = 512_000
MAX_PACK_ZIP_BYTES = 32_000_000
MAX_PACK_ENTRIES = 128
KIND_DIRS: tuple[PresetKind, ...] = ("portrait", "scene", "combo", "modifier")


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _safe_filename_stem(preset_id: str) -> str:
    """Map preset id (which may contain ':') to a portable cross-platform filename stem."""
    return preset_id.replace(":", "__")


class PresetV2Library:
    """Open filesystem-backed library for `.pcpreset` files + built-in v2 presets."""

    def __init__(self, root: Path, *, lut_library: LutLibrary | None = None) -> None:
        self.root = Path(root)
        self.lut_library = lut_library
        self._lock = threading.RLock()
        self._user_cache: dict[str, tuple[Path, PresetV2]] | None = None

    def ensure_dirs(self) -> Path:
        with self._lock:
            for kind in KIND_DIRS:
                (self.root / kind).mkdir(parents=True, exist_ok=True)
            return self.root

    def _write_atomic(self, target: Path, payload: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.parent / f".{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as stream:
                stream.write(payload)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    def _target_path(self, kind: PresetKind, preset_id: str) -> Path:
        stem = _safe_filename_stem(preset_id)
        candidate = (self.root / kind / f"{stem}.pcpreset").resolve()
        expected_parent = (self.root / kind).resolve()
        if candidate.parent != expected_parent:
            raise ValueError("Preset path escaped managed library directory.")
        return candidate

    def rescan(self) -> dict[str, tuple[Path, PresetV2]]:
        """Rescan the open preset directory on disk and rebuild the in-memory index."""
        loaded: dict[str, tuple[Path, PresetV2]] = {}
        with self._lock:
            if self.root.is_dir():
                for kind in KIND_DIRS:
                    subdir = self.root / kind
                    if not subdir.is_dir():
                        continue
                    for path in sorted(subdir.iterdir()):
                        if not path.is_file():
                            continue
                        if path.suffix.lower() not in {".pcpreset", ".json"}:
                            continue
                        try:
                            if path.stat().st_size > MAX_PRESET_FILE_BYTES:
                                continue
                            raw = json.loads(path.read_text(encoding="utf-8-sig"))
                            if not isinstance(raw, dict):
                                continue
                            if raw.get("schema") != "portrait-craft.preset" or raw.get("version") != 2:
                                continue
                            preset = PresetV2.model_validate(raw)
                            if preset.id in BUILTIN_PRESETS_V2_BY_ID:
                                continue
                            preset = preset.model_copy(update={"builtin": False})
                            loaded[preset.id] = (path, preset)
                        except (OSError, ValueError):
                            continue
            self._user_cache = loaded
            return dict(loaded)

    def _get_user_map(self) -> dict[str, tuple[Path, PresetV2]]:
        with self._lock:
            if self._user_cache is None:
                return self.rescan()
            return dict(self._user_cache)

    def list(
        self,
        *,
        kind: PresetKind | None = None,
        category: str | None = None,
        source: str | None = None,
        tag: str | None = None,
        include_builtin: bool = True,
    ) -> list[PresetV2]:
        """List built-in + local user v2 presets with optional filtering."""
        items: list[PresetV2] = []
        if include_builtin:
            items.extend(p.model_copy(deep=True) for p in BUILTIN_PRESETS_V2)
        user_entries = [entry[1].model_copy(deep=True) for entry in self._get_user_map().values()]
        user_entries.sort(
            key=lambda p: (not p.favorite, p.updated_at, p.name.casefold()),
            reverse=False,
        )
        # Keep favorites first and newest first among user presets
        user_entries.sort(key=lambda p: p.updated_at, reverse=True)
        user_entries.sort(key=lambda p: not p.favorite)
        items.extend(user_entries)

        if kind is not None:
            items = [p for p in items if p.kind == kind]
        if category is not None and category.strip():
            cat_lower = category.strip().casefold()
            items = [p for p in items if p.category.casefold() == cat_lower]
        if source is not None and source.strip():
            src_lower = source.strip().casefold()
            items = [p for p in items if p.origin.source.casefold() == src_lower]
        if tag is not None and tag.strip():
            tag_lower = tag.strip().casefold()
            items = [p for p in items if any(t.casefold() == tag_lower for t in p.tags)]
        return items

    def all_by_id(self) -> dict[str, PresetV2]:
        result: dict[str, PresetV2] = {
            preset.id: preset.model_copy(deep=True) for preset in BUILTIN_PRESETS_V2
        }
        for preset_id, (_, preset) in self._get_user_map().items():
            result[preset_id] = preset.model_copy(deep=True)
        return result

    def get(self, preset_id: str) -> PresetV2:
        if preset_id in BUILTIN_PRESETS_V2_BY_ID:
            return BUILTIN_PRESETS_V2_BY_ID[preset_id].model_copy(deep=True)
        user_map = self._get_user_map()
        if preset_id not in user_map:
            raise FileNotFoundError(f"Preset '{preset_id}' not found.")
        return user_map[preset_id][1].model_copy(deep=True)

    def create(self, request: PresetV2CreateRequest) -> PresetV2:
        now = _utc_now_iso()
        preset_id = (
            sanitize_preset_id(request.id)
            if request.id and request.id.strip()
            else f"user:{request.kind}:{uuid.uuid4().hex[:12]}"
        )
        if preset_id in BUILTIN_PRESETS_V2_BY_ID or preset_id.startswith("builtin:"):
            raise ValueError("Cannot overwrite or create a preset with a reserved 'builtin:' id.")

        filtered_payload = filter_payload_by_scopes(request.payload, request.scopes)
        preset = PresetV2(
            id=preset_id,
            kind=request.kind,
            name=request.name.strip(),
            category=request.category.strip() or "自定义",
            tags=request.tags,
            description=request.description.strip(),
            builtin=False,
            favorite=request.favorite,
            swatch=request.swatch,
            author=request.author,
            origin=request.origin,
            scopes=request.scopes,
            default_strength=request.default_strength,
            child_safe=request.child_safe,
            look=request.look,
            role_profiles=request.role_profiles,
            payload=filtered_payload,
            combo_refs=request.combo_refs,
            thumbnail=request.thumbnail,
            created_at=now,
            updated_at=now,
        )
        self._save_user_preset(preset)
        return preset.model_copy(deep=True)

    def _save_user_preset(self, preset: PresetV2) -> Path:
        serialized = json.dumps(preset.dump_public(), ensure_ascii=False, indent=2).encode("utf-8")
        if len(serialized) > MAX_PRESET_FILE_BYTES:
            raise ValueError("Serialized preset exceeds 512 KB size limit.")
        with self._lock:
            self.ensure_dirs()
            target = self._target_path(preset.kind, preset.id)
            if self._user_cache is None:
                self.rescan()
            assert self._user_cache is not None
            # Remove old path if preset existed under another filename
            existing = self._user_cache.get(preset.id)
            if existing is not None and existing[0] != target:
                existing[0].unlink(missing_ok=True)
            self._write_atomic(target, serialized)
            self._user_cache[preset.id] = (target, preset.model_copy(deep=True))
            return target

    def update(self, preset_id: str, request: PresetV2UpdateRequest) -> PresetV2:
        if preset_id in BUILTIN_PRESETS_V2_BY_ID:
            raise ValueError("Built-in presets are read-only; duplicate it to customize.")
        with self._lock:
            existing = self.get(preset_id)
            updates: dict[str, Any] = {"updated_at": _utc_now_iso()}
            for field_name in (
                "name",
                "category",
                "tags",
                "description",
                "favorite",
                "scopes",
                "default_strength",
                "child_safe",
                "role_profiles",
                "combo_refs",
                "thumbnail",
            ):
                val = getattr(request, field_name)
                if val is not None:
                    updates[field_name] = val.strip() if isinstance(val, str) else val
            next_scopes = updates.get("scopes", existing.scopes)
            next_payload = request.payload if request.payload is not None else existing.payload
            updates["payload"] = filter_payload_by_scopes(next_payload, next_scopes)
            updated = PresetV2.model_validate({**existing.dump_public(), **updates})
            self._save_user_preset(updated)
            return updated.model_copy(deep=True)

    def delete(self, preset_id: str) -> bool:
        if preset_id in BUILTIN_PRESETS_V2_BY_ID:
            raise ValueError("Built-in presets cannot be deleted.")
        with self._lock:
            if self._user_cache is None:
                self.rescan()
            assert self._user_cache is not None
            entry = self._user_cache.pop(preset_id, None)
            if entry is None:
                return False
            entry[0].unlink(missing_ok=True)
            return True

    def migrate_legacy_entries(self, entries: list[LegacyPresetItem]) -> dict[str, Any]:
        """Idempotently migrate v1 browser localStorage presets into local `.pcpreset` files."""
        migrated: list[PresetV2] = []
        skipped = 0
        errors: list[str] = []
        existing_ids = set(self._get_user_map().keys())

        portrait_scope_set = set(PORTRAIT_SCOPES)
        scene_scope_set = set(SCENE_SCOPES)

        for entry in entries:
            try:
                recipe = entry.recipe if isinstance(entry.recipe, dict) else {}
                raw_strengths = recipe.get("strength_overrides")
                if not isinstance(raw_strengths, dict):
                    raw_strengths = recipe.get("strengths") if isinstance(recipe.get("strengths"), dict) else {}
                raw_adjustments = recipe.get("adjustments")
                if not isinstance(raw_adjustments, dict):
                    raw_adjustments = {}

                # Strip single-photo non-portable keys before validation
                clean_adjustments = {
                    k: v
                    for k, v in raw_adjustments.items()
                    if k not in NON_PORTABLE_ADJUSTMENT_KEYS
                }

                # Deterministic id so repeated migration calls are idempotent
                fingerprint_source = entry.id or f"{entry.name}:{json.dumps(raw_strengths, sort_keys=True)}"
                digest = hashlib.sha256(fingerprint_source.encode("utf-8")).hexdigest()[:12]
                preset_id = f"legacy_{digest}"
                if preset_id in existing_ids:
                    skipped += 1
                    continue

                scopes = detect_non_neutral_scopes(raw_strengths, clean_adjustments)
                has_portrait = any(s in portrait_scope_set for s in scopes)
                has_scene = any(s in scene_scope_set for s in scopes)

                if entry.category == "Lightroom 导入" and has_scene:
                    kind: PresetKind = "scene"
                    scopes = [s for s in scopes if s in scene_scope_set]
                elif has_portrait and has_scene:
                    kind = "combo"
                elif has_scene:
                    kind = "scene"
                else:
                    kind = "portrait"

                child_safe = str(recipe.get("preset", "")).strip() == "child_safe"
                payload = filter_payload_by_scopes(
                    PresetPayload(strengths=raw_strengths, adjustments=clean_adjustments),
                    scopes,
                )
                now = _utc_now_iso()
                preset = PresetV2(
                    id=preset_id,
                    kind=kind,
                    name=entry.name.strip()[:60] or "旧版预设",
                    category=(entry.category or "旧版迁移").strip()[:40] or "旧版迁移",
                    tags=["旧版迁移"],
                    description="从旧版浏览器本地预设库自动无感迁移。",
                    builtin=False,
                    favorite=entry.favorite,
                    origin=PresetOrigin(
                        source="legacy_v1",
                        imported_at=now,
                        fidelity_note="已自动剥离单图画笔蒙版并转换为开放 v2 格式",
                    ),
                    scopes=scopes,
                    child_safe=child_safe,
                    payload=payload,
                    thumbnail=entry.thumbnail if isinstance(entry.thumbnail, str) else None,
                    created_at=entry.created_at or now,
                    updated_at=entry.updated_at or now,
                )
                self._save_user_preset(preset)
                existing_ids.add(preset_id)
                migrated.append(preset)
            except Exception as exc:
                errors.append(f"{entry.name}: {exc}")

        return {
            "migrated_count": len(migrated),
            "skipped_count": skipped,
            "errors": errors,
            "presets": [p.dump_public() for p in migrated],
        }

    def export_pack_zip(self, preset_ids: list[str], *, pack_name: str = "portrait-craft-pack") -> bytes:
        """Bundle selected v2 presets and any referenced local `.cube` LUTs into a `.pcpack.zip`."""
        selected = [self.get(pid) for pid in preset_ids]
        buffer = io.BytesIO()
        embedded_luts: set[str] = set()
        manifest_presets: list[dict[str, Any]] = []

        with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for preset in selected:
                exported = preset.model_copy(deep=True)
                exported.builtin = False

                # Detect any LUT reference either in payload.adjustments.lut or payload.lut_bundle
                lut_ref = exported.payload.adjustments.get("lut")
                asset_id = (
                    lut_ref.get("asset_id")
                    if isinstance(lut_ref, dict) and isinstance(lut_ref.get("asset_id"), str)
                    else (exported.payload.lut_bundle.asset_id if exported.payload.lut_bundle else None)
                )
                if asset_id and self.lut_library is not None:
                    cube_path = self.lut_library.root / f"{asset_id}.cube"
                    if cube_path.is_file():
                        rel_cube = f"luts/{asset_id}.cube"
                        if asset_id not in embedded_luts:
                            zf.writestr(rel_cube, cube_path.read_bytes())
                            embedded_luts.add(asset_id)
                        strength = (
                            float(lut_ref.get("strength", 1.0))
                            if isinstance(lut_ref, dict)
                            else 1.0
                        )
                        lut_name = exported.name
                        for asset in self.lut_library.list():
                            if asset.id == asset_id:
                                lut_name = asset.name
                                break
                        from portrait_craft.core.preset_v2 import PresetLutBundle

                        exported.payload = exported.payload.model_copy(
                            update={
                                "lut_bundle": PresetLutBundle(
                                    asset_id=asset_id,
                                    name=lut_name[:100],
                                    strength=max(0.0, min(1.0, strength)),
                                    embedded_cube_relpath=rel_cube,
                                )
                            }
                        )

                rel_preset = f"presets/{exported.kind}/{_safe_filename_stem(exported.id)}.pcpreset"
                zf.writestr(
                    rel_preset,
                    json.dumps(exported.dump_public(), ensure_ascii=False, indent=2),
                )
                manifest_presets.append(
                    {
                        "id": exported.id,
                        "name": exported.name,
                        "kind": exported.kind,
                        "path": rel_preset,
                    }
                )

            manifest = {
                "schema": "portrait-craft.preset-pack",
                "version": 2,
                "name": pack_name,
                "created_at": _utc_now_iso(),
                "presets": manifest_presets,
                "luts": sorted(f"luts/{aid}.cube" for aid in embedded_luts),
            }
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

        return buffer.getvalue()

    @staticmethod
    def _read_pack_member_bounded(
        zf: zipfile.ZipFile,
        info: zipfile.ZipInfo,
        *,
        max_entry_bytes: int,
        remaining_total: int,
    ) -> tuple[bytes | None, int]:
        """Stream-decompress a zip member while counting actual bytes to defeat forged Zip headers.

        Returns `(payload_bytes, actual_bytes_read)` where `payload_bytes` is `None` only when
        the single-entry limit was exceeded before hitting `remaining_total`.
        Raises `ValueError` immediately if total uncompressed bytes exceed the archive safety limit.
        """
        chunks: list[bytes] = []
        entry_read = 0
        chunk_size = 65_536
        with zf.open(info, "r") as stream:
            while True:
                chunk = stream.read(chunk_size)
                if not chunk:
                    break
                entry_read += len(chunk)
                if entry_read > remaining_total:
                    raise ValueError("Uncompressed preset pack exceeds the 32 MB safety limit.")
                if entry_read > max_entry_bytes:
                    return None, entry_read
                chunks.append(chunk)
        return b"".join(chunks), entry_read

    def import_pack_zip(self, zip_bytes: bytes) -> dict[str, Any]:
        """Safely unpack a `.pcpack.zip`, importing bundled `.cube` LUTs and `.pcpreset` entries."""
        if len(zip_bytes) > MAX_PACK_ZIP_BYTES:
            raise ValueError("Preset pack archive exceeds the 32 MB limit.")

        imported_presets: list[PresetV2] = []
        imported_luts = 0
        errors: list[str] = []

        with zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_PACK_ENTRIES:
                raise ValueError(f"Preset pack exceeds maximum entry count ({MAX_PACK_ENTRIES}).")

            total_uncompressed = 0
            declared_uncompressed = 0
            cube_entries: list[tuple[str, bytes]] = []
            preset_entries: list[tuple[str, bytes]] = []

            for info in infos:
                if info.is_dir():
                    continue
                normalized = info.filename.replace("\\", "/")
                if normalized.startswith("/") or "\x00" in normalized or ".." in normalized.split("/"):
                    raise ValueError(f"Unsafe path in preset pack: {info.filename}")
                declared_uncompressed += max(0, int(info.file_size))
                if declared_uncompressed > MAX_PACK_ZIP_BYTES:
                    raise ValueError("Uncompressed preset pack exceeds the 32 MB safety limit.")

                remaining = MAX_PACK_ZIP_BYTES - total_uncompressed
                if remaining <= 0:
                    raise ValueError("Uncompressed preset pack exceeds the 32 MB safety limit.")

                lower = normalized.lower()
                if lower.endswith(".cube") and self.lut_library is not None:
                    raw_cube, actual_read = self._read_pack_member_bounded(
                        zf,
                        info,
                        max_entry_bytes=MAX_PACK_ZIP_BYTES,
                        remaining_total=remaining,
                    )
                    total_uncompressed += actual_read
                    if raw_cube is not None:
                        cube_entries.append((normalized, raw_cube))
                elif lower.endswith(".pcpreset") or (
                    lower.endswith(".json") and not lower.endswith("manifest.json")
                ):
                    if info.file_size > MAX_PRESET_FILE_BYTES:
                        errors.append(f"{normalized}: 超出单个预设 512 KB 限制")
                        continue
                    raw_json, actual_read = self._read_pack_member_bounded(
                        zf,
                        info,
                        max_entry_bytes=MAX_PRESET_FILE_BYTES,
                        remaining_total=remaining,
                    )
                    total_uncompressed += actual_read
                    if raw_json is None:
                        errors.append(f"{normalized}: 超出单个预设 512 KB 限制")
                        continue
                    preset_entries.append((normalized, raw_json))

            # Import bundled LUTs first so presets referencing them resolve cleanly
            for name, raw_cube in cube_entries:
                try:
                    assert self.lut_library is not None
                    self.lut_library.import_cube(
                        raw_cube.decode("utf-8-sig"),
                        name=Path(name).stem[:100] or "Pack LUT",
                    )
                    imported_luts += 1
                except Exception as exc:
                    errors.append(f"{name}: {exc}")

            existing_ids = set(self._get_user_map().keys()) | set(BUILTIN_PRESETS_V2_BY_ID.keys())
            for name, raw_json in preset_entries:
                try:
                    data = json.loads(raw_json.decode("utf-8-sig"))
                    if not isinstance(data, dict) or data.get("schema") != "portrait-craft.preset":
                        continue
                    candidate = PresetV2.model_validate(data)
                    filtered_payload = filter_payload_by_scopes(candidate.payload, candidate.scopes)
                    new_id = candidate.id
                    if new_id in existing_ids or new_id.startswith("builtin:"):
                        new_id = f"user:{candidate.kind}:{uuid.uuid4().hex[:12]}"
                    now = _utc_now_iso()
                    saved = candidate.model_copy(
                        update={
                            "id": new_id,
                            "builtin": False,
                            "payload": filtered_payload,
                            "updated_at": now,
                        }
                    )
                    self._save_user_preset(saved)
                    existing_ids.add(new_id)
                    imported_presets.append(saved)
                except Exception as exc:
                    errors.append(f"{name}: {exc}")

        return {
            "imported_count": len(imported_presets),
            "imported_luts": imported_luts,
            "errors": errors,
            "presets": [p.dump_public() for p in imported_presets],
        }
