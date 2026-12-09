"""Portable, verifiable manifests for explicitly selected per-image exports."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from portrait_craft.core.models import (
    DeliveryFile,
    DeliveryItem,
    DeliveryManifest,
    DeliveryVerification,
    ImageTaskResult,
    PresetConfig,
)
from portrait_craft.core.security import PathGuard


@dataclass(frozen=True, slots=True)
class PreparedDeliveryItem:
    source_path: Path
    preset: PresetConfig
    request: DeliveryItem


async def file_fingerprint(path: Path) -> tuple[int, str]:
    """Hash files off the event loop rather than loading an entire TIFF into RAM."""

    def read() -> tuple[int, str]:
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
        return size, digest.hexdigest()

    return await asyncio.to_thread(read)


async def delivered_file(
    output_dir: Path,
    path: Path,
    kind: Literal["export", "psd", "proof", "face_proof", "social_compare"],
    sources: list[Path],
    path_guard: PathGuard,
) -> DeliveryFile:
    target = path_guard.assert_target_not_source(path, sources)
    relative_path = target.relative_to(output_dir).as_posix()
    size, digest = await file_fingerprint(target)
    return DeliveryFile(
        kind=kind, relative_path=relative_path, size_bytes=size, sha256=digest,
    )


async def result_files(
    result: ImageTaskResult,
    output_dir: Path,
    sources: list[Path],
    path_guard: PathGuard,
) -> list[DeliveryFile]:
    candidates = (
        ("export", result.output_export_path),
        ("psd", result.output_psd_path),
        ("proof", result.output_proof_path),
        ("face_proof", result.output_detail_proof_path),
        ("social_compare", result.output_before_after_path),
    )
    return [
        await delivered_file(output_dir, Path(value), kind, sources, path_guard)
        for kind, value in candidates
        if value
    ]


async def write_manifest(
    path: Path,
    manifest: DeliveryManifest,
    sources: list[Path],
    path_guard: PathGuard,
) -> None:
    target = path_guard.assert_target_not_source(path, sources)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    await asyncio.to_thread(temporary.replace, target)


async def verify_manifest(path: Path, path_guard: PathGuard) -> DeliveryVerification:
    """Re-read actual delivered bytes; the original camera folder may be offline."""

    target = path_guard.validate_write_path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Delivery manifest not found: {target}")
    manifest = DeliveryManifest.model_validate(json.loads(target.read_text(encoding="utf-8")))
    issues: list[str] = []
    checked = 0
    if manifest.status != "completed":
        issues.append(f"Delivery job status is {manifest.status}, not completed.")
    for item in manifest.items:
        if item.status != "succeeded":
            issues.append(f"{Path(item.source_path).name}: {item.error or item.status}")
            continue
        if not item.outputs:
            issues.append(f"{Path(item.source_path).name}: no delivered files are listed.")
        for record in item.outputs:
            candidate = (target.parent / record.relative_path).resolve(strict=False)
            if not candidate.is_relative_to(target.parent):
                issues.append(f"{record.relative_path}: path leaves the delivery directory.")
                continue
            if not candidate.is_file():
                issues.append(f"{record.relative_path}: file is missing.")
                continue
            size, digest = await file_fingerprint(candidate)
            checked += 1
            if size != record.size_bytes:
                issues.append(f"{record.relative_path}: size changed.")
            if digest != record.sha256:
                issues.append(f"{record.relative_path}: SHA-256 mismatch.")
    return DeliveryVerification(
        job_id=manifest.job_id,
        manifest_path=str(target),
        valid=not issues,
        checked_files=checked,
        issues=issues,
    )
