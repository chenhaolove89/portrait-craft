"""Content-addressed disk + LRU memory cache for heavy AI intermediate maps."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import tempfile
import threading
import zipfile
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def new_preview_cache() -> AssetMapCache:
    """Private to one decoded photo and resolution. Never write face patches to disk."""
    return AssetMapCache(max_memory_items=24, max_memory_bytes=8 * 1024**2)


# Vision suites are shared between previews, export jobs and manual repairs.
# Bind scratch results only for the synchronous render, never on that shared suite.
preview_maps: ContextVar[AssetMapCache | None] = ContextVar("preview_maps", default=None)


@contextlib.contextmanager
def use_preview_maps(cache: AssetMapCache | None) -> Iterator[None]:
    token = preview_maps.set(cache)
    try:
        yield
    finally:
        preview_maps.reset(token)


def compute_array_sha256(image: NDArray[Any]) -> str:
    """Compute a deterministic content digest for an image array including shape and dtype."""
    hasher = hashlib.sha256()
    hasher.update(f"{image.shape}:{image.dtype.str}".encode("ascii"))
    hasher.update(np.ascontiguousarray(image).view(np.uint8))
    return hasher.hexdigest()


def pack_preview_crop(source: NDArray[Any], result: NDArray[Any]) -> dict[str, NDArray[Any]]:
    """Losslessly pack sparse pixel changes to fit multi-face previews in the LRU."""
    if source.shape == result.shape and source.dtype == result.dtype == np.uint8 and source.nbytes >= 128 * 1024:
        delta = np.bitwise_xor(source, result, order="C")
        packed = zlib.compress(delta, level=1)
        if len(packed) < result.nbytes:
            return {"delta": np.frombuffer(packed, dtype=np.uint8)}
    return {"pixels": result}


def unpack_preview_crop(source: NDArray[Any], entry: dict[str, NDArray[Any]]) -> NDArray[Any]:
    if "delta" in entry:
        delta = np.frombuffer(zlib.decompress(entry["delta"]), dtype=np.uint8).reshape(source.shape)
        return np.bitwise_xor(source, delta)
    return entry["pixels"]


def cached_preview_filter[**P, T: NDArray[Any]](
    operation: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs,
) -> T:
    """Reuse a crop filter only when its exact input, controls and guards match."""
    cache = preview_maps.get()
    source = args[0] if args else None
    name = getattr(operation, "__qualname__", None) or getattr(operation, "__name__", None)
    if (
        cache is None or not isinstance(source, np.ndarray) or source.ndim < 2
        or not isinstance(name, str) or "<lambda>" in name
        or source.shape[0] * source.shape[1] * 4 >= cache.max_memory_bytes // 2
    ):
        return operation(*args, **kwargs)

    controls: list[object] = []
    values = (*args, *kwargs.values())
    # Never let an object-valued control match via a truncated repr.
    if any(v is not None and not isinstance(v, (np.ndarray, np.number, bool, int, float)) for v in values):
        return operation(*args, **kwargs)
    try:
        for value in values:
            if isinstance(value, np.ndarray):
                controls.append(compute_array_sha256(value))
            elif isinstance(value, np.number):
                controls.append((value.dtype.str, value.tobytes()))
            else:
                controls.append(value)
        variant = repr((tuple(kwargs), controls[1:]))
        key = str(controls[0]), "skin", f"{getattr(operation, '__module__', '')}.{name}"
        hit = cache.get(*key, variant)
        if hit is not None:
            return cast(T, unpack_preview_crop(source, hit))
    except MemoryError:
        return operation(*args, **kwargs)

    result = operation(*args, **kwargs)
    with contextlib.suppress(MemoryError):
        packed = pack_preview_crop(source, result)
        if sum(item.nbytes for item in packed.values()) <= cache.max_memory_bytes // 4:
            cache.put(*key, packed, variant)
    return result


class AssetMapCache:
    """Bounded LRU memory + content-addressed compressed disk cache for AI maps.

    Stores reusable high-res assets (alpha mattes, 19-class face parsing maps,
    continuous 3D depth maps) keyed by `(source_sha256, slot, model_id, variant)`.
    Filenames on disk use only SHA-256 hex digests to prevent path traversal.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        max_memory_items: int = 24,
        max_memory_bytes: int = 256 * 1024 * 1024,
        max_disk_bytes: int = 1024 * 1024 * 1024,
    ) -> None:
        self.cache_dir = cache_dir
        self.max_memory_items = max(1, max_memory_items)
        self.max_memory_bytes = max(4 * 1024 * 1024, max_memory_bytes)
        self.max_disk_bytes = max(0, max_disk_bytes)
        self._lock = threading.Lock()
        self._memory: OrderedDict[str, tuple[int, dict[str, NDArray[Any]]]] = OrderedDict()
        self._memory_bytes = 0
        self._hits = 0
        self._misses = 0

    @staticmethod
    def make_key(
        source_sha256: str,
        slot: str,
        model_id: str,
        variant: str = "default",
    ) -> str:
        raw = f"{source_sha256}|{slot}|{model_id}|{variant}".encode()
        return hashlib.sha256(raw).hexdigest()

    def _disk_path(self, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        if not _HEX64_RE.match(key):
            raise ValueError(f"Invalid cache key digest: {key!r}")
        maps_dir = (self.cache_dir / "maps").resolve()
        candidate = (maps_dir / f"{key}.npz").resolve()
        if not candidate.is_relative_to(maps_dir):
            raise ValueError("Resolved cache path escapes cache directory.")
        return candidate

    def get(
        self,
        source_sha256: str,
        slot: str,
        model_id: str,
        variant: str = "default",
        *,
        memory_only: bool = False,
    ) -> dict[str, NDArray[Any]] | None:
        key = self.make_key(source_sha256, slot, model_id, variant)
        with self._lock:
            entry = self._memory.get(key)
            if entry is not None:
                self._memory.move_to_end(key)
                self._hits += 1
                return {k: v.copy() for k, v in entry[1].items()}

        disk_path = None if memory_only else self._disk_path(key)
        if disk_path is not None and disk_path.is_file():
            try:
                with np.load(disk_path, allow_pickle=False) as loaded:
                    # NPZ already returns standalone ndarrays. Only make a second array
                    # when the object stays resident and a caller could mutate it.
                    arrays = {name: loaded[name] for name in loaded.files}
                if arrays:
                    self._touch_disk_mtime(disk_path)
                    retained = self._insert_memory(key, arrays)
                    with self._lock:
                        self._hits += 1
                    return {k: v.copy() for k, v in arrays.items()} if retained else arrays
                with contextlib.suppress(OSError):
                    disk_path.unlink(missing_ok=True)
            except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error):
                # Self-heal corrupted or partially written .npz cache entries.
                with contextlib.suppress(OSError):
                    disk_path.unlink(missing_ok=True)

        with self._lock:
            self._misses += 1
        return None

    def put(
        self,
        source_sha256: str,
        slot: str,
        model_id: str,
        arrays: dict[str, NDArray[Any]],
        variant: str = "default",
        *,
        memory_only: bool = False,
    ) -> str:
        """Use a distinct variant for memory-only intermediate results."""
        if not arrays:
            raise ValueError("Cannot cache an empty array dictionary.")
        key = self.make_key(source_sha256, slot, model_id, variant)
        contiguous = {name: np.ascontiguousarray(arr) for name, arr in arrays.items()}
        # Do not allocate a second full-size photo just to discard it above the
        # memory budget. The synchronous disk writer borrows the caller's data.
        self._insert_memory(key, contiguous, snapshot=True)
        disk_path = self._disk_path(key)
        if not memory_only and disk_path is not None and self.max_disk_bytes > 0:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=disk_path.parent,
                    prefix=f".{key}.",
                    suffix=".tmp.npz",
                    delete=False,
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    np.savez(tmp_file, **contiguous)
                    tmp_file.flush()
                os.replace(tmp_path, disk_path)
                tmp_path = None
                self._prune_disk_cache(disk_path.parent)
            except OSError:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
        return key

    def _insert_memory(self, key: str, arrays: dict[str, NDArray[Any]], *, snapshot: bool = False) -> bool:
        size_bytes = sum(int(arr.nbytes) for arr in arrays.values())
        with self._lock:
            if key in self._memory:
                old_size, _ = self._memory.pop(key)
                self._memory_bytes = max(0, self._memory_bytes - old_size)
            if size_bytes > self.max_memory_bytes:
                return False
            while (
                len(self._memory) >= self.max_memory_items
                or self._memory_bytes + size_bytes > self.max_memory_bytes
            ):
                _, (evicted_size, _) = self._memory.popitem(last=False)
                self._memory_bytes = max(0, self._memory_bytes - evicted_size)
            if snapshot:
                arrays = {name: arr.copy() for name, arr in arrays.items()}
            self._memory[key] = (size_bytes, arrays)
            self._memory_bytes += size_bytes
            return True

    @staticmethod
    def _touch_disk_mtime(path: Path) -> None:
        with contextlib.suppress(OSError):
            os.utime(path, None)

    def _prune_disk_cache(self, maps_dir: Path) -> None:
        if self.max_disk_bytes <= 0 or not maps_dir.is_dir():
            return
        files: list[tuple[float, int, Path]] = []
        total = 0
        for item in maps_dir.iterdir():
            if item.is_file() and item.suffix == ".npz" and not item.name.startswith("."):
                try:
                    stat = item.stat()
                except OSError:
                    continue
                total += stat.st_size
                files.append((stat.st_mtime, stat.st_size, item))
        if total <= self.max_disk_bytes:
            return
        files.sort(key=lambda entry: entry[0])
        for _, size, path in files:
            if total <= self.max_disk_bytes:
                break
            try:
                path.unlink(missing_ok=True)
                total -= size
            except OSError:
                continue

    def clear(self, *, include_disk: bool = False) -> None:
        with self._lock:
            self._memory.clear()
            self._memory_bytes = 0
        if include_disk and self.cache_dir is not None:
            maps_dir = self.cache_dir / "maps"
            if maps_dir.is_dir():
                for item in maps_dir.iterdir():
                    if item.is_file() and item.suffix == ".npz":
                        item.unlink(missing_ok=True)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            mem_items = len(self._memory)
            mem_bytes = self._memory_bytes
            hits = self._hits
            misses = self._misses
        disk_items = 0
        disk_bytes = 0
        if self.cache_dir is not None:
            maps_dir = self.cache_dir / "maps"
            if maps_dir.is_dir():
                for item in maps_dir.iterdir():
                    # Writers atomically replace temporary files and prune old maps
                    # while the model centre is polling. Count only committed maps.
                    if item.suffix != ".npz" or item.name.startswith("."):
                        continue
                    try:
                        if not item.is_file():
                            continue
                        size = item.stat().st_size
                    except FileNotFoundError:
                        continue
                    disk_items += 1
                    disk_bytes += size
        return {
            "memory_items": mem_items,
            "memory_mb": round(mem_bytes / (1024 * 1024), 2),
            "disk_items": disk_items,
            "disk_mb": round(disk_bytes / (1024 * 1024), 2),
            "hits": hits,
            "misses": misses,
        }
