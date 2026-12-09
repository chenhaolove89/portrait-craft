"""Persistent disk LRU thumbnail cache and fast RAW embedded-JPEG preview extractor."""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from portrait_craft.core.color import SRGB_ICC, read_srgb_thumbnail
from portrait_craft.core.precision import read_working_srgb
from portrait_craft.culling.raw_reader import _extract_raw_preview_and_exif


def default_thumbnail_cache_dir() -> Path:
    """Resolve a writable per-user thumbnail cache directory outside source folders."""
    override = (os.environ.get("PORTRAIT_CRAFT_THUMB_CACHE_DIR") or "").strip()
    if override:
        return Path(override).expanduser().resolve(strict=False)
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return (Path(local_app_data) / "PortraitCraft" / "cache" / "thumbnails").resolve(strict=False)
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return (Path(xdg_cache) / "PortraitCraft" / "thumbnails").resolve(strict=False)
    return (Path.home() / ".cache" / "PortraitCraft" / "thumbnails").resolve(strict=False)


def _resize_pil_area(image: Image.Image, max_edge: int) -> Image.Image:
    rgb = image.convert("RGB")
    if max(rgb.size) <= max_edge:
        return rgb
    scale = max_edge / float(max(rgb.size))
    dims = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
    arr = cv2.resize(np.asarray(rgb, dtype=np.uint8), dims, interpolation=cv2.INTER_AREA)
    return Image.fromarray(arr, mode="RGB")


def extract_fast_raw_thumbnail(source: Path, max_edge: int) -> Image.Image | None:
    """Extract embedded RAW JPEG preview in milliseconds when resolution suffices for thumbnails."""
    if max_edge > 1600:
        return None
    try:
        embedded, _ = _extract_raw_preview_and_exif(source)
    except Exception:
        return None
    if embedded is None:
        return None
    if max(embedded.size) < min(max_edge, 640):
        return None
    return _resize_pil_area(embedded, max_edge)


def decode_raster_thumbnail(source: Path, max_edge: int) -> Image.Image:
    """Fast-decode raster thumbnail using libjpeg draft scaling when available."""
    fast_img = read_srgb_thumbnail(source, max_edge)
    if fast_img is not None:
        return _resize_pil_area(fast_img, max_edge)
    return read_working_srgb(source).resized(max_edge).to_image()


class DiskThumbnailCache:
    """Thread-safe persistent JPEG thumbnail cache keyed by (path, mtime_ns, size, max_edge)."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        max_entries: int = 1200,
        max_cached_edge: int = 1200,
    ) -> None:
        self.cache_dir = (
            Path(cache_dir).expanduser().resolve(strict=False)
            if cache_dir is not None
            else default_thumbnail_cache_dir()
        )
        self.max_entries = max(16, int(max_entries))
        self.max_cached_edge = max(64, int(max_cached_edge))
        self._lock = threading.Lock()
        self._writes_since_prune = 0

    def _entry_path(self, source: Path, mtime_ns: int, size_bytes: int, max_edge: int) -> Path:
        raw_key = f"v1|{source.resolve(strict=False)}|{mtime_ns}|{size_bytes}|{max_edge}"
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.jpg"

    def get(
        self,
        source: Path,
        mtime_ns: int,
        size_bytes: int,
        max_edge: int,
    ) -> Image.Image | None:
        if max_edge > self.max_cached_edge:
            return None
        path = self._entry_path(source, mtime_ns, size_bytes, max_edge)
        if not path.is_file():
            return None
        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
            with contextlib.suppress(OSError):
                os.utime(path, None)
            return rgb
        except OSError:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            return None

    def put(
        self,
        source: Path,
        mtime_ns: int,
        size_bytes: int,
        max_edge: int,
        image: Image.Image,
    ) -> None:
        if max_edge > self.max_cached_edge:
            return
        target = self._entry_path(source, mtime_ns, size_bytes, max_edge)
        with self._lock:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                staged = self.cache_dir / f".{target.stem}.{uuid.uuid4().hex[:8]}.tmp"
                try:
                    image.convert("RGB").save(
                        staged,
                        format="JPEG",
                        quality=86,
                        icc_profile=SRGB_ICC,
                    )
                    staged.replace(target)
                finally:
                    staged.unlink(missing_ok=True)
                self._writes_since_prune += 1
                if self._writes_since_prune >= 32 or self.max_entries < 64:
                    self._writes_since_prune = 0
                    self._prune_unlocked()
            except OSError:
                return

    def _prune_unlocked(self) -> None:
        try:
            entries = [p for p in self.cache_dir.iterdir() if p.is_file() and p.suffix == ".jpg"]
        except OSError:
            return
        if len(entries) <= self.max_entries:
            return
        with_mtime: list[tuple[float, Path]] = []
        for item in entries:
            try:
                with_mtime.append((item.stat().st_mtime, item))
            except OSError:
                continue
        with_mtime.sort(key=lambda pair: pair[0])
        target_keep = max(1, int(self.max_entries * 0.8))
        remove_count = max(0, len(with_mtime) - target_keep)
        for _, victim in with_mtime[:remove_count]:
            with contextlib.suppress(OSError):
                victim.unlink(missing_ok=True)
