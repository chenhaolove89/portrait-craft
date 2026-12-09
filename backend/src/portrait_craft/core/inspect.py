"""Read-only folder and explicit-path portrait asset inspection."""

from __future__ import annotations

from pathlib import Path

from portrait_craft.core.models import FolderInspection, ImageFileInfo

SUPPORTED_RAW_EXTENSIONS: frozenset[str] = frozenset(
    {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf", ".rw2"}
)
SUPPORTED_RASTER_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif"}
)
SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = (
    SUPPORTED_RAW_EXTENSIONS | SUPPORTED_RASTER_EXTENSIONS
)


def inspect_directory(folder: Path, *, recursive: bool = False) -> FolderInspection:
    """Scan a directory read-only and classify RAW vs raster portrait assets."""
    if not folder.exists():
        return FolderInspection(
            folder=str(folder),
            exists=False,
            warnings=[f"Folder does not exist: {folder}"],
        )
    if not folder.is_dir():
        return FolderInspection(
            folder=str(folder),
            exists=False,
            warnings=[f"Path is not a directory: {folder}"],
        )

    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = sorted((p for p in iterator if p.is_file()), key=lambda p: p.name.lower())

    raw_stems = {
        (p.parent, p.stem.lower())
        for p in files
        if p.suffix.lower() in SUPPORTED_RAW_EXTENSIONS
    }

    images: list[ImageFileInfo] = []
    raw_count = 0
    raster_count = 0

    for item in files:
        ext = item.suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        is_raw = ext in SUPPORTED_RAW_EXTENSIONS
        if is_raw:
            raw_count += 1
        else:
            raster_count += 1
        images.append(
            ImageFileInfo(
                filename=item.name,
                path=str(item),
                extension=ext,
                size_bytes=item.stat().st_size,
                is_raw=is_raw,
                has_companion_raw=(not is_raw) and ((item.parent, item.stem.lower()) in raw_stems),
            )
        )

    warnings: list[str] = []
    if not images:
        warnings.append("No supported RAW or raster portrait files found.")

    return FolderInspection(
        folder=str(folder),
        exists=True,
        total_files=len(files),
        supported_images=len(images),
        raw_count=raw_count,
        raster_count=raster_count,
        images=images,
        warnings=warnings,
    )


def inspect_paths(paths: list[Path], *, recursive: bool = False) -> FolderInspection:
    """Inspect a mixed list of dropped files and folders read-only."""
    seen: dict[str, ImageFileInfo] = {}
    raw_stems: set[tuple[Path, str]] = set()
    first_dir: Path | None = None
    total_files = 0
    warnings: list[str] = []

    for item in paths:
        if item.is_dir():
            if first_dir is None:
                first_dir = item
            sub = inspect_directory(item, recursive=recursive)
            total_files += sub.total_files
            for info in sub.images:
                seen.setdefault(info.path, info)
        elif item.is_file():
            if first_dir is None:
                first_dir = item.parent
            total_files += 1
            ext = item.suffix.lower()
            if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                warnings.append(f"Skipped unsupported file: {item.name}")
                continue
            if ext in SUPPORTED_RAW_EXTENSIONS:
                raw_stems.add((item.parent, item.stem.lower()))
            seen.setdefault(
                str(item),
                ImageFileInfo(
                    filename=item.name,
                    path=str(item),
                    extension=ext,
                    size_bytes=item.stat().st_size,
                    is_raw=ext in SUPPORTED_RAW_EXTENSIONS,
                    has_companion_raw=False,
                ),
            )

    images = sorted(seen.values(), key=lambda img: img.filename.lower())
    if raw_stems:
        images = [
            img.model_copy(
                update={
                    "has_companion_raw": (not img.is_raw)
                    and ((Path(img.path).parent, Path(img.path).stem.lower()) in raw_stems)
                }
            )
            for img in images
        ]
    raw_count = sum(1 for img in images if img.is_raw)
    raster_count = len(images) - raw_count
    if not images:
        warnings.append("No supported RAW or raster portrait files found.")
    return FolderInspection(
        folder=str(first_dir or (paths[0].parent if paths else "")),
        exists=bool(paths),
        total_files=total_files,
        supported_images=len(images),
        raw_count=raw_count,
        raster_count=raster_count,
        images=images,
        warnings=warnings,
    )


