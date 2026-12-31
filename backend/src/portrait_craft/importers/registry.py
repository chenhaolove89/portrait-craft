"""Unified commercial preset importer registry with sniffing, Zip Bomb guards, and reporting."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

from portrait_craft.core.luts import LutLibrary
from portrait_craft.core.preset_library import MAX_PACK_ZIP_BYTES, PresetV2Library
from portrait_craft.core.preset_v2 import (
    LegacyPresetItem,
    PresetLutBundle,
    PresetOrigin,
    PresetV2,
    PresetV2CreateRequest,
)
from portrait_craft.importers._utils import safe_source_filename, utc_now_iso
from portrait_craft.importers.capture_one import parse_capture_one_bytes
from portrait_craft.importers.davinci import parse_drx_bytes
from portrait_craft.importers.lightroom import (
    MAX_DNG_BYTES,
    parse_dng_bytes,
    parse_lrtemplate_bytes,
    parse_xmp_bytes,
)
from portrait_craft.importers.lut_formats import (
    parse_3dl_as_preset,
    parse_cube_as_preset,
    parse_look_as_preset,
)
from portrait_craft.importers.photoshop import parse_acv_bytes, parse_amp_bytes
from portrait_craft.importers.types import (
    BatchImportResult,
    ImportedPresetCandidate,
    ImportFieldDiagnostic,
    ImportFileError,
    ImportReport,
    build_fidelity_summary,
)

MAX_BATCH_FILES = 128
MAX_ZIP_ENTRIES = 128
MAX_ZIP_UNCOMPRESSED_BYTES = 64_000_000
MAX_SINGLE_NON_DNG_BYTES = 16_000_000
_ZIP_READ_CHUNK = 65_536

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".xmp",
    ".lrtemplate",
    ".dng",
    ".acv",
    ".amp",
    ".cube",
    ".3dl",
    ".look",
    ".costyle",
    ".copreset",
    ".drx",
    ".pcpreset",
    ".json",
    ".zip",
)


def _is_ignored_entry(path_str: str) -> bool:
    norm = path_str.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return True
    if any(p == "__MACOSX" for p in parts):
        return True
    name = parts[-1]
    return name.startswith("._") or name in {".DS_Store", "Thumbs.db", "desktop.ini"}


def _validate_zip_member_name(name: str) -> str:
    norm = name.replace("\\", "/")
    if norm.startswith("/") or ":" in norm or ".." in Path(norm).parts:
        raise ValueError(f"压缩包包含非法路径（已拦截路径穿越）：{name}")
    return norm


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_entry_bytes: int,
    remaining_total: int,
) -> bytes:
    """Stream-read a zip entry to defeat forged header sizes (Zip Bomb protection)."""
    limit = min(max_entry_bytes, remaining_total)
    chunks: list[bytes] = []
    total = 0
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(_ZIP_READ_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(
                    f"压缩包解压体积超出安全上限（单包最多 {MAX_ZIP_UNCOMPRESSED_BYTES // 1_000_000} MB），已中止以防 Zip Bomb。"
                )
            chunks.append(chunk)
    return b"".join(chunks)


def sniff_format(filename: str, data: bytes) -> str | None:
    """Detect commercial preset format from filename extension and file header magic bytes."""
    lower = filename.strip().lower()
    head = data[:4096]

    # 1) Magic bytes first for ZIP & TIFF/DNG
    if lower.endswith(".zip") or head.startswith(b"PK\x03\x04"):
        return "zip"
    if lower.endswith(".dng"):
        return "lightroom_dng"
    if lower.endswith(".acv"):
        return "photoshop_acv"
    if lower.endswith(".amp"):
        return "photoshop_amp"
    if lower.endswith(".xmp"):
        return "lightroom_xmp"
    if lower.endswith(".lrtemplate"):
        return "lightroom_lrtemplate"
    if lower.endswith(".cube"):
        return "lut_cube"
    if lower.endswith(".3dl"):
        return "lut_3dl"
    if lower.endswith(".look"):
        return "lut_look"
    if lower.endswith(".costyle"):
        return "capture_one_costyle"
    if lower.endswith(".copreset"):
        return "capture_one_copreset"
    if lower.endswith(".drx"):
        return "davinci_drx"
    if lower.endswith(".pcpreset"):
        return "portrait_craft_v2"

    # 2) Content sniffing for `.json` or extensionless files
    if head.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")):
        return "lightroom_dng"

    try:
        head_text = head.decode("utf-8-sig", errors="ignore").lstrip()
    except Exception:
        head_text = ""

    if lower.endswith(".json") or head_text.startswith("{"):
        if '"portrait-craft.preset"' in head_text or "'portrait-craft.preset'" in head_text:
            return "portrait_craft_v2"
        if '"portrait-craft.preset-library"' in head_text or '"recipe"' in head_text or '"presets"' in head_text:
            return "portrait_craft_v1"
        if lower.endswith(".json"):
            return "portrait_craft_v1"

    head_lower = head_text.lower()
    if "<x:xmpmeta" in head_lower or "camera-raw-settings" in head_lower:
        return "lightroom_xmp"
    if "<look" in head_lower and "<lut" in head_lower:
        return "lut_look"
    if "<sl" in head_lower and "<e " in head_lower:
        return "capture_one_costyle"
    if "<drx" in head_lower or "<resolve" in head_lower or "<corrector" in head_lower:
        return "davinci_drx"
    if "lut_3d_size" in head_lower or "lut_1d_size" in head_lower:
        return "lut_cube"
    if head_text.startswith("s = {") or "internalName =" in head_text:
        return "lightroom_lrtemplate"

    return None


class ImporterRegistry:
    """Orchestrates format sniffing, parsing, LUT registration, and PresetV2 persistence."""

    def __init__(
        self,
        preset_library: PresetV2Library,
        lut_library: LutLibrary | None = None,
    ) -> None:
        self.preset_library = preset_library
        self.lut_library = lut_library or preset_library.lut_library

    def _persist_candidate(
        self,
        candidate: ImportedPresetCandidate,
        filename: str,
    ) -> tuple[PresetV2, ImportReport, int]:
        luts_added = 0
        lut_asset_id: str | None = None
        req = candidate.request

        if candidate.lut_cube_text is not None:
            if self.lut_library is None:
                raise ValueError("当前实例未配置 LUT 资产库，无法导入 3D LUT 预设。")
            asset = self.lut_library.import_cube(
                candidate.lut_cube_text,
                name=candidate.lut_name or req.name,
            )
            lut_asset_id = asset.id
            luts_added = 1
            adjustments = dict(req.payload.adjustments)
            adjustments["lut"] = {
                "asset_id": asset.id,
                "strength": candidate.lut_strength,
            }
            req = req.model_copy(
                update={
                    "payload": req.payload.model_copy(
                        update={
                            "adjustments": adjustments,
                            "lut_bundle": PresetLutBundle(
                                asset_id=asset.id,
                                name=asset.name,
                                strength=candidate.lut_strength,
                            ),
                        }
                    )
                }
            )

        created = self.preset_library.create(req)

        mapped_fields = [
            d.target_field or d.source_key for d in candidate.diagnostics if d.status == "mapped"
        ]
        approx_fields = [
            d.target_field or d.source_key for d in candidate.diagnostics if d.status == "approximate"
        ]
        skipped_fields = [d.source_key for d in candidate.diagnostics if d.status == "skipped"]

        report = ImportReport(
            filename=filename,
            detected_format=candidate.detected_format,
            preset_id=created.id,
            preset_name=created.name,
            kind=created.kind,
            mapped_count=len(mapped_fields),
            approximate_count=len(approx_fields),
            skipped_count=len(skipped_fields),
            mapped_fields=mapped_fields,
            approximate_fields=approx_fields,
            skipped_fields=skipped_fields,
            warnings=list(candidate.warnings),
            fidelity_summary=build_fidelity_summary(
                len(mapped_fields),
                len(approx_fields),
                len(skipped_fields),
                has_lut=lut_asset_id is not None,
            ),
            lut_asset_id=lut_asset_id,
            diagnostics=list(candidate.diagnostics),
        )
        return created, report, luts_added

    def _import_native_pcpreset(
        self,
        filename: str,
        data: bytes,
    ) -> tuple[PresetV2, ImportReport]:
        try:
            raw = json.loads(data.decode("utf-8-sig"))
        except Exception as exc:
            raise ValueError(f".pcpreset JSON 格式无效：{exc}") from exc
        if not isinstance(raw, dict) or raw.get("schema") != "portrait-craft.preset":
            raise ValueError("不是有效的 Portrait Craft Preset v2 (.pcpreset) 文件。")
        parsed = PresetV2.model_validate(raw)
        req = PresetV2CreateRequest(
            kind=parsed.kind,
            name=parsed.name,
            category=parsed.category,
            tags=parsed.tags,
            description=parsed.description,
            favorite=parsed.favorite,
            author=parsed.author,
            origin=PresetOrigin(
                source=parsed.origin.source,
                imported_at=utc_now_iso(),
                fidelity_note=parsed.origin.fidelity_note or "原生 .pcpreset 100% 无损导入",
                source_filename=safe_source_filename(filename),
            ),
            scopes=parsed.scopes,
            default_strength=parsed.default_strength,
            child_safe=parsed.child_safe,
            look=parsed.look,
            role_profiles=parsed.role_profiles,
            payload=parsed.payload,
            combo_refs=parsed.combo_refs,
            thumbnail=parsed.thumbnail,
        )
        created = self.preset_library.create(req)
        diags = [
            ImportFieldDiagnostic(source_key=scope, target_field=scope, status="mapped")
            for scope in created.scopes
        ]
        report = ImportReport(
            filename=filename,
            detected_format="portrait_craft_v2",
            preset_id=created.id,
            preset_name=created.name,
            kind=created.kind,
            mapped_count=len(created.scopes),
            mapped_fields=list(created.scopes),
            fidelity_summary=f"原生开放预设无损导入（{len(created.scopes)} 个板块）",
            lut_asset_id=created.payload.lut_bundle.asset_id if created.payload.lut_bundle else None,
            diagnostics=diags,
        )
        return created, report

    def _import_legacy_json(
        self,
        filename: str,
        data: bytes,
    ) -> tuple[list[PresetV2], list[ImportReport]]:
        try:
            raw = json.loads(data.decode("utf-8-sig"))
        except Exception as exc:
            raise ValueError(f"JSON 文件语法无效：{exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("JSON 预设文件必须是对象结构。")

        raw_entries: list[dict[str, Any]] = []
        if isinstance(raw.get("presets"), list):
            raw_entries = [item for item in raw["presets"] if isinstance(item, dict)]
        elif isinstance(raw.get("recipe"), dict):
            raw_entries = [raw]
        else:
            raise ValueError("未在 JSON 文件中识别到 Portrait Craft v1 或 v2 预设结构。")

        items: list[LegacyPresetItem] = []
        for idx, entry in enumerate(raw_entries):
            items.append(
                LegacyPresetItem(
                    id=str(entry.get("id") or f"import-{Path(filename).stem}-{idx}"),
                    name=str(entry.get("name") or Path(filename).stem or "导入预设")[:60],
                    category=str(entry.get("category") or "旧版导入")[:40],
                    favorite=bool(entry.get("favorite", False)),
                    recipe=entry.get("recipe") if isinstance(entry.get("recipe"), dict) else {},
                    thumbnail=entry.get("thumbnail") if isinstance(entry.get("thumbnail"), str) else None,
                    created_at=entry.get("created_at") if isinstance(entry.get("created_at"), str) else None,
                    updated_at=entry.get("updated_at") if isinstance(entry.get("updated_at"), str) else None,
                )
            )

        res = self.preset_library.migrate_legacy_entries(items)
        presets: list[PresetV2] = []
        reports: list[ImportReport] = []
        for item_dict in res.get("presets", []):
            p = PresetV2.model_validate(item_dict)
            presets.append(p)
            reports.append(
                ImportReport(
                    filename=filename,
                    detected_format="portrait_craft_v1",
                    preset_id=p.id,
                    preset_name=p.name,
                    kind=p.kind,
                    mapped_count=len(p.scopes),
                    mapped_fields=list(p.scopes),
                    fidelity_summary=f"旧版 v1 配方已转换为开放 v2 格式（{len(p.scopes)} 个板块）",
                )
            )
        if not presets and res.get("skipped_count", 0) > 0:
            reports.append(
                ImportReport(
                    filename=filename,
                    detected_format="portrait_craft_v1",
                    warnings=["该旧版预设已存在于本地预设库中，已跳过重复导入。"],
                    fidelity_summary="已跳过重复旧版预设",
                )
            )
        elif not presets and res.get("errors"):
            raise ValueError(str(res["errors"][0]))
        return presets, reports

    def _import_single_leaf(
        self,
        filename: str,
        data: bytes,
    ) -> tuple[list[PresetV2], list[ImportReport], int]:
        fmt = sniff_format(filename, data)
        if fmt is None:
            raise ValueError(
                "暂不支持该文件格式。支持：.xmp / .lrtemplate / .dng / .acv / .amp / "
                ".cube / .3dl / .look / .costyle / .copreset / .drx / .pcpreset / .zip。"
            )

        max_size = MAX_DNG_BYTES if fmt == "lightroom_dng" else MAX_SINGLE_NON_DNG_BYTES
        if len(data) > max_size:
            raise ValueError(f"文件超出体积安全限制（上限 {max_size // 1_000_000} MB）。")

        if fmt == "portrait_craft_v2":
            created, report = self._import_native_pcpreset(filename, data)
            return [created], [report], 0

        if fmt == "portrait_craft_v1":
            presets, reports = self._import_legacy_json(filename, data)
            return presets, reports, 0

        if fmt == "lightroom_xmp":
            cand = parse_xmp_bytes(data, filename=filename)
        elif fmt == "lightroom_lrtemplate":
            cand = parse_lrtemplate_bytes(data, filename=filename)
        elif fmt == "lightroom_dng":
            cand = parse_dng_bytes(data, filename=filename)
        elif fmt == "photoshop_acv":
            cand = parse_acv_bytes(data, filename=filename)
        elif fmt == "photoshop_amp":
            cand = parse_amp_bytes(data, filename=filename)
        elif fmt == "lut_cube":
            cand = parse_cube_as_preset(data, filename=filename)
        elif fmt == "lut_3dl":
            cand = parse_3dl_as_preset(data, filename=filename)
        elif fmt == "lut_look":
            cand = parse_look_as_preset(data, filename=filename)
        elif fmt in {"capture_one_costyle", "capture_one_copreset"}:
            cand = parse_capture_one_bytes(data, filename=filename)
        elif fmt == "davinci_drx":
            cand = parse_drx_bytes(data, filename=filename)
        else:
            raise ValueError(f"未注册的导入格式：{fmt}")

        created, report, luts_added = self._persist_candidate(cand, filename)
        return [created], [report], luts_added

    def _import_zip_archive(
        self,
        archive_name: str,
        archive_bytes: bytes,
    ) -> BatchImportResult:
        if len(archive_bytes) > MAX_PACK_ZIP_BYTES:
            raise ValueError(f"压缩包超过 {MAX_PACK_ZIP_BYTES // 1_000_000} MB 限制。")

        result = BatchImportResult()
        try:
            zf = zipfile.ZipFile(io.BytesIO(archive_bytes), "r")
        except zipfile.BadZipFile as exc:
            raise ValueError("ZIP 压缩包已损坏或格式无效。") from exc

        with zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if len(infos) > MAX_ZIP_ENTRIES:
                raise ValueError(f"压缩包内文件数超过安全上限（最多 {MAX_ZIP_ENTRIES} 个）。")

            # Check if this is a native `.pcpack.zip` with manifest.json
            member_names = {info.filename.replace("\\", "/") for info in infos}
            if "manifest.json" in member_names:
                try:
                    manifest_info = zf.getinfo("manifest.json")
                    manifest_bytes = _read_zip_member_bounded(
                        zf,
                        manifest_info,
                        max_entry_bytes=256_000,
                        remaining_total=256_000,
                    )
                    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
                    if isinstance(manifest, dict) and manifest.get("schema") == "portrait-craft.preset-pack":
                        pack_res = self.preset_library.import_pack_zip(archive_bytes)
                        result.imported_count = int(pack_res.get("imported_count", 0))
                        result.imported_luts = int(pack_res.get("imported_luts", 0))
                        result.presets = list(pack_res.get("presets", []))
                        for item_dict in result.presets:
                            result.reports.append(
                                ImportReport(
                                    filename=f"{archive_name}::{item_dict.get('name', 'preset')}",
                                    detected_format="preset_pack_zip",
                                    preset_id=item_dict.get("id"),
                                    preset_name=item_dict.get("name"),
                                    kind=item_dict.get("kind"),
                                    mapped_count=len(item_dict.get("scopes", [])),
                                    mapped_fields=list(item_dict.get("scopes", [])),
                                    fidelity_summary="原生 .pcpack.zip 预设包无损导入",
                                )
                            )
                        for err in pack_res.get("errors", []):
                            result.errors.append(ImportFileError(filename=archive_name, error=str(err)))
                        result.failed_count = len(result.errors)
                        return result
                except (KeyError, ValueError, json.JSONDecodeError):
                    pass

            # Generic commercial preset ZIP archive: unpack safely & sniff every member
            total_uncompressed = 0
            for info in infos:
                try:
                    safe_rel = _validate_zip_member_name(info.filename)
                except ValueError as exc:
                    result.errors.append(ImportFileError(filename=info.filename, error=str(exc)))
                    result.failed_count += 1
                    continue

                if _is_ignored_entry(safe_rel):
                    continue

                if safe_rel.lower().endswith(".zip"):
                    result.errors.append(
                        ImportFileError(
                            filename=safe_rel,
                            error="出于安全防护（防止嵌套 Zip Bomb），请先解压内层 ZIP 后再导入。",
                        )
                    )
                    result.failed_count += 1
                    continue

                remaining = MAX_ZIP_UNCOMPRESSED_BYTES - total_uncompressed
                if remaining <= 0:
                    result.errors.append(
                        ImportFileError(
                            filename=safe_rel,
                            error="压缩包累计解压体积已达 64 MB 安全上限，后续条目已跳过。",
                        )
                    )
                    result.failed_count += 1
                    break

                try:
                    entry_limit = (
                        MAX_DNG_BYTES if safe_rel.lower().endswith(".dng") else MAX_SINGLE_NON_DNG_BYTES
                    )
                    entry_bytes = _read_zip_member_bounded(
                        zf,
                        info,
                        max_entry_bytes=entry_limit,
                        remaining_total=remaining,
                    )
                    total_uncompressed += len(entry_bytes)
                except ValueError as exc:
                    result.errors.append(ImportFileError(filename=safe_rel, error=str(exc)))
                    result.failed_count += 1
                    continue

                # Skip non-preset files quietly inside mixed archives (e.g. README.txt, preview.jpg)
                if sniff_format(safe_rel, entry_bytes) is None:
                    ext = Path(safe_rel).suffix.lower()
                    if ext in {".txt", ".md", ".pdf", ".jpg", ".jpeg", ".png", ".webp", ".url", ".html", ""}:
                        continue

                try:
                    presets, reports, luts_added = self._import_single_leaf(safe_rel, entry_bytes)
                    for preset in presets:
                        result.presets.append(preset.dump_public())
                    result.reports.extend(reports)
                    result.imported_count += len(presets)
                    result.imported_luts += luts_added
                except Exception as exc:
                    result.errors.append(ImportFileError(filename=safe_rel, error=str(exc)))
                    result.failed_count += 1

        return result

    def import_batch(
        self,
        items: list[tuple[str, bytes]],
    ) -> BatchImportResult:
        """Import a batch of uploaded files (single, multi-file, folder, or ZIP archives)."""
        if not items:
            raise ValueError("未收到任何待导入的预设文件。")
        if len(items) > MAX_BATCH_FILES:
            raise ValueError(f"单次批量导入最多支持 {MAX_BATCH_FILES} 个文件，请分批拖入。")

        aggregate = BatchImportResult()

        for filename, data in items:
            clean_name = filename.replace("\\", "/").strip() or "unnamed"
            if _is_ignored_entry(clean_name):
                continue

            try:
                fmt = sniff_format(clean_name, data)
                if fmt == "zip":
                    sub = self._import_zip_archive(clean_name, data)
                    aggregate.imported_count += sub.imported_count
                    aggregate.imported_luts += sub.imported_luts
                    aggregate.failed_count += sub.failed_count
                    aggregate.presets.extend(sub.presets)
                    aggregate.reports.extend(sub.reports)
                    aggregate.errors.extend(sub.errors)
                    continue

                presets, reports, luts_added = self._import_single_leaf(clean_name, data)
                for preset in presets:
                    aggregate.presets.append(preset.dump_public())
                aggregate.reports.extend(reports)
                aggregate.imported_count += len(presets)
                aggregate.imported_luts += luts_added
            except Exception as exc:
                aggregate.errors.append(ImportFileError(filename=clean_name, error=str(exc)))
                aggregate.failed_count += 1

        return aggregate
