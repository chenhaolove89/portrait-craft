"""Portable, verifiable manifests for explicitly selected per-image exports."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

from portrait_craft.core.models import (
    DeliveryFile,
    DeliveryItem,
    DeliveryManifest,
    DeliveryManifestItem,
    DeliveryVerification,
    ImageTaskResult,
    PresetConfig,
)
from portrait_craft.core.security import PathGuard

logger = logging.getLogger(__name__)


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
    *,
    source_keys: frozenset[str] | None = None,
) -> DeliveryFile:
    target = path_guard.assert_target_not_source(path, sources, resolved_source_keys=source_keys)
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
    *,
    source_keys: frozenset[str] | None = None,
) -> list[DeliveryFile]:
    candidates = (
        ("export", result.output_export_path),
        ("psd", result.output_psd_path),
        ("proof", result.output_proof_path),
        ("face_proof", result.output_detail_proof_path),
        ("social_compare", result.output_before_after_path),
    )
    return [
        await delivered_file(
            output_dir, Path(value), kind, sources, path_guard, source_keys=source_keys,
        )
        for kind, value in candidates
        if value
    ]


async def write_manifest(
    path: Path,
    manifest: DeliveryManifest,
    sources: list[Path],
    path_guard: PathGuard,
) -> None:
    def publish() -> None:
        target = path_guard.assert_target_not_source(path, sources)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete_on_close=False,
        ) as temporary:
            temporary.write(manifest.model_dump_json(indent=2).encode("utf-8"))
            temporary.close()
            Path(temporary.name).replace(target)

    await asyncio.to_thread(publish)


def _progress_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.progress.jsonl")


@contextlib.contextmanager
def manifest_progress(
    path: Path, sources: list[Path], path_guard: PathGuard, source_keys: frozenset[str],
) -> Iterator[BinaryIO]:
    """Keep fingerprints recoverable until the portable terminal manifest is published."""
    progress = path_guard.assert_target_not_source(
        _progress_path(path), sources, resolved_source_keys=source_keys,
    )
    with progress.open("xb") as stream:
        yield stream
    # On an interruption or a failed final write, keep the journal for verification.
    try:
        progress.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove completed delivery journal %s", progress)


def record_manifest_item(stream: BinaryIO, index: int, item: DeliveryManifestItem) -> None:
    # The immutable recipe, rating and flag already live in the initial manifest.
    data = item.model_dump(mode="json", exclude={"recipe", "rating", "flag"})
    data["index"] = index
    stream.write((json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    stream.flush()


def _read_manifest(target: Path, path_guard: PathGuard) -> DeliveryManifest:
    manifest = DeliveryManifest.model_validate_json(target.read_bytes())
    if manifest.status != "running":
        return manifest
    # An interrupted delivery is never certified. Verify only files for which a
    # complete progress record survived, even if the last line was cut short.
    progress = path_guard.validate_write_path(_progress_path(target))
    with contextlib.suppress(FileNotFoundError), progress.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            try:
                data = json.loads(line)
                index = data["index"]
                if not isinstance(index, int) or not 0 <= index < len(manifest.items):
                    continue
                base = manifest.items[index]
                if data["source_path"] != base.source_path:
                    continue
                manifest.items[index] = DeliveryManifestItem.model_validate({
                    **data, "recipe": base.recipe, "rating": base.rating, "flag": base.flag,
                })
            except (KeyError, TypeError, ValueError):
                continue
    return manifest


async def verify_manifest(path: Path, path_guard: PathGuard) -> DeliveryVerification:
    """Re-read actual delivered bytes; the original camera folder may be offline."""

    target = path_guard.validate_write_path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Delivery manifest not found: {target}")
    manifest = await asyncio.to_thread(_read_manifest, target, path_guard)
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
