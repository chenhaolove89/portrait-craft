"""Shared models and diagnostic report schemas for commercial preset importers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.core.preset_v2 import PresetKind, PresetV2CreateRequest

FieldMapStatus = Literal["mapped", "approximate", "skipped"]


class ImportFieldDiagnostic(BaseModel):
    """Per-field translation note recorded while importing a commercial preset."""

    model_config = ConfigDict(extra="forbid")

    source_key: str = Field(min_length=1, max_length=120)
    target_field: str | None = Field(default=None, max_length=120)
    status: FieldMapStatus
    note: str | None = Field(default=None, max_length=240)


class ImportReport(BaseModel):
    """Structured diagnostic summary presented to users after importing a preset."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    detected_format: str
    preset_id: str | None = None
    preset_name: str | None = None
    kind: PresetKind | None = None
    mapped_count: int = 0
    approximate_count: int = 0
    skipped_count: int = 0
    mapped_fields: list[str] = Field(default_factory=list)
    approximate_fields: list[str] = Field(default_factory=list)
    skipped_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    fidelity_summary: str = ""
    lut_asset_id: str | None = None
    diagnostics: list[ImportFieldDiagnostic] = Field(default_factory=list)


class ImportFileError(BaseModel):
    """Friendly Chinese error record for an item that failed to import."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    error: str


class BatchImportResult(BaseModel):
    """Unified batch import response returned by `/api/presets/v2/import`."""

    model_config = ConfigDict(extra="forbid")

    imported_count: int = 0
    imported_luts: int = 0
    failed_count: int = 0
    presets: list[dict[str, Any]] = Field(default_factory=list)
    reports: list[ImportReport] = Field(default_factory=list)
    errors: list[ImportFileError] = Field(default_factory=list)


@dataclass
class ImportedPresetCandidate:
    """Intermediate parsed commercial preset prior to LUT + library persistence."""

    request: PresetV2CreateRequest
    detected_format: str
    diagnostics: list[ImportFieldDiagnostic] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    lut_cube_text: str | None = None
    lut_name: str | None = None
    lut_strength: float = 1.0


def build_fidelity_summary(
    mapped_count: int,
    approximate_count: int,
    skipped_count: int,
    *,
    has_lut: bool = False,
) -> str:
    """Format a concise Chinese summary describing mapping fidelity."""
    parts: list[str] = []
    if has_lut and mapped_count == 0:
        parts.append("已封装 3D LUT（场景槽位可调强度且支持叠加右侧滑块）")
    elif mapped_count > 0:
        parts.append(f"已映射 {mapped_count} 项真实滑块参数")
    if approximate_count > 0:
        parts.append(f"{approximate_count} 项近似转换")
    if skipped_count > 0:
        parts.append(f"{skipped_count} 项源软件专属参数已跳过")
    if not parts:
        return "已按白盒格式导入"
    return " · ".join(parts)
