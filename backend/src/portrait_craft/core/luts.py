"""Validated, locally managed 3D .cube assets and tiled trilinear rendering."""

from __future__ import annotations

import hashlib
import re
import sys
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

MAX_CUBE_CHARACTERS = 8_000_000
_ASSET_ID = re.compile(r"[0-9a-f]{64}")
_RGB = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class CubeLUT:
    size: int
    table: NDArray[np.float32]
    domain_min: _RGB = (0.0, 0.0, 0.0)
    domain_max: _RGB = (1.0, 1.0, 1.0)
    title: str | None = None


class LutAsset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[0-9a-f]{64}$")
    name: str = Field(min_length=1, max_length=100)
    size: int = Field(ge=2, le=64)
    title: str | None = Field(default=None, max_length=100)
    domain_min: _RGB
    domain_max: _RGB
    created_at: str


def _vector(parts: list[str], keyword: str) -> _RGB:
    if len(parts) != 3:
        raise ValueError(f"{keyword} requires exactly three finite numbers.")
    try:
        values = tuple(float(value) for value in parts)
    except ValueError as exc:
        raise ValueError(f"{keyword} requires exactly three finite numbers.") from exc
    if not all(np.isfinite(values)):
        raise ValueError(f"{keyword} requires exactly three finite numbers.")
    return (values[0], values[1], values[2])


def _eval_1d_shaper(
    coords: NDArray[np.float32],
    shaper: NDArray[np.float32],
    in_min: _RGB,
    in_max: _RGB,
) -> NDArray[np.float32]:
    """Evaluate a per-channel 1D shaper table via piecewise-linear interpolation."""
    size_1d = shaper.shape[0]
    low = np.asarray(in_min, dtype=np.float32)
    span = np.asarray(in_max, dtype=np.float32) - low
    norm = np.clip((coords - low) / span, 0.0, 1.0) * (size_1d - 1)
    idx0 = np.floor(norm).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, size_1d - 1)
    frac = (norm - idx0).astype(np.float32)
    out = np.empty_like(coords, dtype=np.float32)
    for ch in range(3):
        v0 = shaper[idx0[..., ch], ch]
        v1 = shaper[idx1[..., ch], ch]
        out[..., ch] = v0 * (1.0 - frac[..., ch]) + v1 * frac[..., ch]
    return out


def _bake_1d_into_3d(
    shaper: NDArray[np.float32],
    lut3d: CubeLUT,
    shaper_min: _RGB,
    shaper_max: _RGB,
) -> CubeLUT:
    """Bake a 1D pre-shaper into a regular 3D red-fastest CubeLUT grid."""
    size = lut3d.size
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # Red changes fastest => table index [b, g, r, c]
    b_grid, g_grid, r_grid = np.meshgrid(axis, axis, axis, indexing="ij")
    in_min = np.asarray(shaper_min, dtype=np.float32)
    in_max = np.asarray(shaper_max, dtype=np.float32)
    unit_rgb = np.stack([r_grid, g_grid, b_grid], axis=-1)
    domain_rgb = in_min + unit_rgb * (in_max - in_min)
    shaped = _eval_1d_shaper(domain_rgb, shaper, shaper_min, shaper_max)
    # Apply the 3D LUT over the shaped samples (treat shaped as H x W x 3)
    flat_shaped = shaped.reshape(size, size * size, 3)
    mapped = apply_lut_float(flat_shaped, lut3d, strength=1.0).reshape(size, size, size, 3)
    mapped = np.ascontiguousarray(mapped, dtype=np.float32)
    mapped.setflags(write=False)
    return CubeLUT(size, mapped, shaper_min, shaper_max, lut3d.title)


def _bake_1d_only_to_3d(
    shaper: NDArray[np.float32],
    in_min: _RGB,
    in_max: _RGB,
    title: str | None,
    *,
    target_size: int = 33,
) -> CubeLUT:
    """Convert a pure 1D LUT into a standard 3D red-fastest CubeLUT."""
    axis = np.linspace(0.0, 1.0, target_size, dtype=np.float32)
    b_grid, g_grid, r_grid = np.meshgrid(axis, axis, axis, indexing="ij")
    low = np.asarray(in_min, dtype=np.float32)
    high = np.asarray(in_max, dtype=np.float32)
    domain_rgb = low + np.stack([r_grid, g_grid, b_grid], axis=-1) * (high - low)
    mapped = np.clip(_eval_1d_shaper(domain_rgb, shaper, in_min, in_max), 0.0, 1.0)
    mapped = np.ascontiguousarray(mapped, dtype=np.float32)
    mapped.setflags(write=False)
    return CubeLUT(target_size, mapped, in_min, in_max, title)


def parse_cube(content: str, *, allow_1d_only: bool = False) -> CubeLUT:
    """Parse red-fastest 3D (and 1D+3D combined) .cube data, with explicit input-domain mapping."""
    if len(content) > MAX_CUBE_CHARACTERS:
        raise ValueError("LUT files must not exceed 8 MB of UTF-8 text.")
    size_3d: int | None = None
    size_1d: int | None = None
    domain_min = (0.0, 0.0, 0.0)
    domain_max = (1.0, 1.0, 1.0)
    domain_seen: set[str] = set()
    input_range_3d: tuple[_RGB, _RGB] | None = None
    input_range_1d: tuple[_RGB, _RGB] | None = None
    title: str | None = None
    rows: list[list[float]] = []
    for number, original in enumerate(content.lstrip("\ufeff").splitlines(), start=1):
        line = original.partition("#")[0].strip()
        if not line:
            continue
        keyword, _, arguments = line.partition(" ")
        parts = arguments.split()
        if keyword == "TITLE":
            title = arguments.strip().strip('"').strip()[:100] or None
        elif keyword == "LUT_3D_SIZE":
            if size_3d is not None or len(parts) != 1:
                raise ValueError(f"Invalid or duplicate LUT_3D_SIZE on line {number}.")
            try:
                size_3d = int(parts[0])
            except ValueError as exc:
                raise ValueError("LUT_3D_SIZE must be an integer.") from exc
            if not 2 <= size_3d <= 64:
                raise ValueError("Only 3D LUT sizes between 2 and 64 are supported.")
        elif keyword == "LUT_1D_SIZE":
            if size_1d is not None or len(parts) != 1:
                raise ValueError(f"Invalid or duplicate LUT_1D_SIZE on line {number}.")
            try:
                size_1d = int(parts[0])
            except ValueError as exc:
                raise ValueError("LUT_1D_SIZE must be an integer.") from exc
            if not 2 <= size_1d <= 65536:
                raise ValueError("Only 1D LUT sizes between 2 and 65536 are supported.")
        elif keyword in {"DOMAIN_MIN", "DOMAIN_MAX", "LUT_3D_INPUT_RANGE"}:
            if (
                input_range_3d is not None
                or keyword in domain_seen
                or (keyword == "LUT_3D_INPUT_RANGE" and domain_seen)
            ):
                raise ValueError("Specify the LUT input domain only once.")
            if keyword == "LUT_3D_INPUT_RANGE":
                if len(parts) == 2:
                    lo, hi = float(parts[0]), float(parts[1])
                    if not (np.isfinite(lo) and np.isfinite(hi)):
                        raise ValueError("LUT_3D_INPUT_RANGE requires finite numbers.")
                    domain_min = (lo, lo, lo)
                    domain_max = (hi, hi, hi)
                elif len(parts) == 6:
                    domain_min = _vector(parts[:3], keyword)
                    domain_max = _vector(parts[3:], keyword)
                else:
                    raise ValueError("LUT_3D_INPUT_RANGE requires two or six finite numbers.")
                input_range_3d = (domain_min, domain_max)
            elif keyword == "DOMAIN_MIN":
                domain_seen.add(keyword)
                domain_min = _vector(parts, keyword)
            else:
                domain_seen.add(keyword)
                domain_max = _vector(parts, keyword)
        elif keyword == "LUT_1D_INPUT_RANGE":
            if input_range_1d is not None:
                raise ValueError("Specify LUT_1D_INPUT_RANGE only once.")
            if len(parts) == 2:
                try:
                    lo, hi = float(parts[0]), float(parts[1])
                except ValueError as exc:
                    raise ValueError("LUT_1D_INPUT_RANGE requires finite numbers.") from exc
                if not (np.isfinite(lo) and np.isfinite(hi)):
                    raise ValueError("LUT_1D_INPUT_RANGE requires finite numbers.")
                input_range_1d = ((lo, lo, lo), (hi, hi, hi))
            elif len(parts) == 6:
                input_range_1d = (_vector(parts[:3], keyword), _vector(parts[3:], keyword))
            else:
                raise ValueError("LUT_1D_INPUT_RANGE requires two or six finite numbers.")
        elif len(parts) == 2 or keyword[0].isdigit() or keyword[0] in {"+", "-", "."}:
            row = _vector([keyword, *parts], f"LUT data on line {number}")
            rows.append(list(row))
        else:
            raise ValueError(f"Unsupported .cube directive '{keyword}' on line {number}.")

    if any(high <= low for low, high in zip(domain_min, domain_max, strict=True)):
        raise ValueError("Every LUT input-domain maximum must exceed its minimum.")

    if size_3d is None:
        if size_1d is not None:
            if not allow_1d_only:
                raise ValueError("Only 3D .cube LUTs are supported; 1D LUTs cannot be imported.")
            if len(rows) != size_1d:
                raise ValueError(f"Expected {size_1d} 1D LUT data rows, found {len(rows)}.")
            shaper_min, shaper_max = input_range_1d or (domain_min, domain_max)
            if any(high <= low for low, high in zip(shaper_min, shaper_max, strict=True)):
                raise ValueError("Every 1D LUT input-domain maximum must exceed its minimum.")
            shaper = np.asarray(rows, dtype=np.float32)
            return _bake_1d_only_to_3d(shaper, shaper_min, shaper_max, title)
        raise ValueError("The .cube file has no LUT_3D_SIZE directive.")

    if size_1d is not None:
        expected = size_1d + size_3d**3
        if len(rows) != expected:
            raise ValueError(
                f"Expected {expected} LUT data rows ({size_1d} 1D + {size_3d**3} 3D), found {len(rows)}."
            )
        shaper = np.asarray(rows[:size_1d], dtype=np.float32)
        table_3d = np.asarray(rows[size_1d:], dtype=np.float32).reshape(size_3d, size_3d, size_3d, 3)
        table_3d.setflags(write=False)
        dmin_3d, dmax_3d = input_range_3d or (domain_min, domain_max)
        dmin_1d, dmax_1d = input_range_1d or (domain_min, domain_max)
        if any(high <= low for low, high in zip(dmin_1d, dmax_1d, strict=True)):
            raise ValueError("Every 1D LUT input-domain maximum must exceed its minimum.")
        base_3d = CubeLUT(size_3d, table_3d, dmin_3d, dmax_3d, title)
        return _bake_1d_into_3d(shaper, base_3d, dmin_1d, dmax_1d)

    if len(rows) != size_3d**3:
        raise ValueError(f"Expected {size_3d**3} LUT data rows, found {len(rows)}.")
    table = np.asarray(rows, dtype=np.float32).reshape(size_3d, size_3d, size_3d, 3)
    table.setflags(write=False)
    return CubeLUT(size_3d, table, domain_min, domain_max, title)


def serialize_cube(lut: CubeLUT) -> str:
    """Serialize a CubeLUT into red-fastest standard Adobe .cube UTF-8 text."""
    if not 2 <= lut.size <= 64:
        raise ValueError("Only 3D LUT sizes between 2 and 64 can be serialized.")
    flat = np.asarray(lut.table, dtype=np.float32).reshape(-1, 3)
    if flat.shape != (lut.size**3, 3):
        raise ValueError(f"Expected {lut.size**3} LUT entries, got {flat.shape[0]}.")
    if not np.all(np.isfinite(flat)):
        raise ValueError("LUT table contains non-finite values.")

    lines: list[str] = ["# Generated by Portrait Craft 3D Semantic Color Match"]
    if lut.title:
        clean_title = " ".join(lut.title.replace('"', "'").splitlines()).strip()[:100]
        if clean_title:
            lines.append(f'TITLE "{clean_title}"')
    lines.append(f"LUT_3D_SIZE {lut.size}")
    dmin = lut.domain_min
    dmax = lut.domain_max
    lines.append(f"DOMAIN_MIN {dmin[0]:.6f} {dmin[1]:.6f} {dmin[2]:.6f}")
    lines.append(f"DOMAIN_MAX {dmax[0]:.6f} {dmax[1]:.6f} {dmax[2]:.6f}")
    clamped = np.clip(flat, 0.0, 1.0)
    lines.extend(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}" for row in clamped)
    return "\n".join(lines) + "\n"


def lut_strip_rows(width: int) -> int:
    """Bound interpolation buffers for both panorama and normal aspect ratios."""
    return max(1, min(128, 196_608 // max(1, width)))


def apply_lut_float(
    rgb: NDArray[np.float32], lut: CubeLUT, strength: float = 1.0,
) -> NDArray[np.float32]:
    """Apply a tiled trilinear LUT in sRGB, blending against exact source samples."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("LUT input must be a finite height × width × RGB float array.")
    if not 0 <= strength <= 1 or not np.isfinite(strength):
        raise ValueError("LUT strength must be between zero and one.")
    if sys.platform == "darwin" and strength > 0 and rgb.shape[0] * rgb.shape[1] >= 256 * 256:
        from portrait_craft.core.metal_lut import try_metal_lut

        # The kernel blends against the input itself. Validate in strips and
        # reuse normalized RGB without allocating another full-size image.
        rows = lut_strip_rows(rgb.shape[1])
        clip = rgb.dtype != np.float32 or not rgb.flags.c_contiguous
        for top in range(0, rgb.shape[0], rows):
            band = rgb[top : top + rows]
            if not np.isfinite(band).all():
                raise ValueError("LUT input must be a finite height × width × RGB float array.")
            clip = clip or band.min() < 0 or band.max() > 1
        source = np.clip(rgb, 0, 1, out=np.empty(rgb.shape, dtype=np.float32)) if clip else rgb
        accelerated = try_metal_lut(source, lut, strength)
        if accelerated is not None:
            return accelerated
        del source
    return _apply_lut_cpu(rgb, lut, strength)


def _apply_lut_cpu(
    rgb: NDArray[np.float32], lut: CubeLUT, strength: float,
) -> NDArray[np.float32]:
    output = np.empty_like(rgb, dtype=np.float32)
    low = np.asarray(lut.domain_min, dtype=np.float32)
    scale = (lut.size - 1) / (np.asarray(lut.domain_max, dtype=np.float32) - low)
    table = lut.table.reshape(-1, 3)
    rows = lut_strip_rows(rgb.shape[1])
    for top in range(0, rgb.shape[0], rows):
        band = slice(top, top + rows)
        if not np.isfinite(rgb[band]).all():
            raise ValueError("LUT input must be a finite height × width × RGB float array.")
        tile = output[band]
        np.clip(rgb[band].astype(np.float32, copy=False), 0, 1, out=tile)
        if strength == 0:
            continue
        coordinates = np.clip((tile - low) * scale, 0, lut.size - 1)
        lower = coordinates.astype(np.int32)
        fraction = coordinates - lower.astype(np.float32)
        upper = np.minimum(lower + 1, lut.size - 1)
        r, g, b = lower.transpose(2, 0, 1)
        ri, gi, bi = upper.transpose(2, 0, 1)
        fr, fg, fb = fraction.transpose(2, 0, 1)[..., None]
        # Adobe .cube serialization is r + N*g + N*N*b: red changes fastest.
        base = r + lut.size * g + lut.size * lut.size * b
        red_offset = ri - r
        green_offset = (gi - g) * lut.size
        blue_offset = (bi - b) * lut.size * lut.size
        # Interpolate two opposite planes sequentially instead of retaining
        # all eight corners and the intermediate colours at once.
        c0 = _lut_plane(table, base, green_offset, blue_offset, fg, fb)
        c1 = _lut_plane(table, base + red_offset, green_offset, blue_offset, fg, fb)
        mapped = np.clip(c0 * (1 - fr) + c1 * fr, 0, 1)
        tile[:] = tile + (mapped - tile) * strength
    return output


def _lut_plane(
    table: NDArray[np.float32],
    start: NDArray[np.int32],
    green: NDArray[np.int32],
    blue: NDArray[np.int32],
    fg: NDArray[np.float32],
    fb: NDArray[np.float32],
) -> NDArray[np.float32]:
    lower = table[start] * (1 - fb) + table[start + blue] * fb
    upper = table[start + green] * (1 - fb) + table[start + green + blue] * fb
    return lower * (1 - fg) + upper * fg


class LutLibrary:
    """Hash-addressed .cube files under one managed root; no request paths are followed."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._cache: OrderedDict[str, CubeLUT] = OrderedDict()
        self._lock = threading.RLock()

    @staticmethod
    def _validate_id(asset_id: str) -> None:
        if not _ASSET_ID.fullmatch(asset_id):
            raise ValueError("A LUT asset id must be a lowercase SHA-256 digest.")

    def _path(self, asset_id: str, suffix: str) -> Path:
        self._validate_id(asset_id)
        return self.root / f"{asset_id}.{suffix}"

    def _write_atomic(self, target: Path, payload: bytes) -> None:
        temporary = self.root / f".{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as stream:
                stream.write(payload)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    def import_cube(self, content: str, name: str | None = None) -> LutAsset:
        lut = parse_cube(content)
        payload = content.encode("utf-8")
        if len(payload) > MAX_CUBE_CHARACTERS:
            raise ValueError("LUT files must not exceed 8 MB of UTF-8 text.")
        asset_id = hashlib.sha256(payload).hexdigest()
        asset = LutAsset(
            id=asset_id,
            name=(name or "").strip()[:100] or lut.title or "Untitled LUT",
            size=lut.size,
            title=lut.title,
            domain_min=lut.domain_min,
            domain_max=lut.domain_max,
            created_at=datetime.now(UTC).isoformat(),
        )
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            cube_path = self._path(asset_id, "cube")
            if cube_path.exists() and cube_path.read_bytes() != payload:
                raise ValueError("The stored LUT no longer matches its content digest.")
            if not cube_path.exists():
                self._write_atomic(cube_path, payload)
            self._write_atomic(
                self._path(asset_id, "json"),
                asset.model_dump_json(indent=2).encode("utf-8"),
            )
            self._cache[asset_id] = lut
        return asset

    def list(self) -> list[LutAsset]:
        if not self.root.is_dir():
            return []
        assets: list[LutAsset] = []
        for metadata_path in self.root.glob("*.json"):
            if not _ASSET_ID.fullmatch(metadata_path.stem):
                continue
            try:
                asset = LutAsset.model_validate_json(metadata_path.read_text(encoding="utf-8"))
                if asset.id != metadata_path.stem or not self._path(asset.id, "cube").is_file():
                    continue
                assets.append(asset)
            except (OSError, ValueError):
                continue
        return sorted(assets, key=lambda asset: (asset.name.casefold(), asset.id))

    def get(self, asset_id: str) -> CubeLUT:
        path = self._path(asset_id, "cube")
        with self._lock:
            cached = self._cache.get(asset_id)
            if cached is not None:
                self._cache.move_to_end(asset_id)
                return cached
            if not path.is_file():
                raise FileNotFoundError("The selected LUT is not installed in this asset library.")
            if path.stat().st_size > MAX_CUBE_CHARACTERS:
                raise ValueError("The stored LUT exceeds the 8 MB limit.")
            lut = parse_cube(path.read_text(encoding="utf-8-sig"))
            self._cache[asset_id] = lut
            while len(self._cache) > 4:
                self._cache.popitem(last=False)
            return lut

    def delete(self, asset_id: str) -> bool:
        path = self._path(asset_id, "cube")
        with self._lock:
            existed = path.is_file()
            path.unlink(missing_ok=True)
            self._path(asset_id, "json").unlink(missing_ok=True)
            self._cache.pop(asset_id, None)
            return existed
