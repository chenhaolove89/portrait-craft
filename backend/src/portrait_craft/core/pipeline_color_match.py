"""Color-match resolution, reference LUT export, and working-image transfer helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.color import read_srgb
from portrait_craft.core.inspect import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_RAW_EXTENSIONS
from portrait_craft.core.luts import LutAsset
from portrait_craft.core.models import ColorMatchSettings, LayerPlan
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.security import PathSecurityError, is_network_or_device_path
from portrait_craft.retouch.color_match import (
    Lut3DSourceStats,
    NeuralLutSourceStats,
    PreparedColorMatch,
    ReinhardSourceStats,
    export_color_match_cube,
    prepare_color_match,
)

if TYPE_CHECKING:
    from portrait_craft.core.pipeline import RetouchPipeline


async def resolve_color_match_reference(
    pipeline: RetouchPipeline,
    settings: ColorMatchSettings | None,
    *,
    include_write_roots: bool = True,
    allow_zero_strength: bool = False,
) -> PreparedColorMatch | None:
    """Resolve and decode raster or RAW color-match references using shared path security."""
    if settings is None:
        return None
    raw_ref = settings.reference_path.strip()
    if raw_ref and is_network_or_device_path(raw_ref):
        raise PathSecurityError(
            "Network, UNC, and device paths are not permitted for color-match references."
        )
    if not raw_ref:
        if allow_zero_strength:
            pipeline.path_guard.validate_read_path(
                settings.reference_path,
                must_exist=True,
                expect_dir=False,
                include_write_roots=include_write_roots,
            )
        return None
    if settings.strength <= 0 and not allow_zero_strength:
        return None
    ref_source = pipeline.path_guard.validate_read_path(
        raw_ref,
        must_exist=True,
        expect_dir=False,
        include_write_roots=include_write_roots,
    )
    if ref_source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported reference image format: {ref_source.suffix}")
    normalized = settings.model_copy(update={"reference_path": str(ref_source)})
    stat = ref_source.stat()
    cache_key = (
        str(ref_source),
        stat.st_mtime_ns,
        stat.st_size,
        normalized.method,
        normalized.histogram_match,
        normalized.region_match,
    )
    with pipeline._preview_cache_lock:
        cached = pipeline._color_match_cache.get(cache_key)
        if cached is not None:
            pipeline._color_match_cache.move_to_end(cache_key)
            return PreparedColorMatch(settings=normalized, transform=cached)

    if ref_source.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
        with TemporaryDirectory(prefix="portrait-craft-ref-") as directory:
            working_path, _ = await pipeline._stage_raw_decode(ref_source, Path(directory))
            reference = read_srgb(working_path)
    else:
        reference = read_srgb(ref_source)
    ref_subject = None
    if normalized.region_match:
        ref_sample = reference.copy()
        ref_sample.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
        ref_subject = pipeline.local_compute.subject_masker.matte(np.asarray(ref_sample, dtype=np.uint8))
    prepared = prepare_color_match(reference, normalized, reference_subject=ref_subject)
    with pipeline._preview_cache_lock:
        pipeline._color_match_cache[cache_key] = prepared.transform
        pipeline._color_match_cache.move_to_end(cache_key)
        while len(pipeline._color_match_cache) > 4:
            pipeline._color_match_cache.popitem(last=False)
    return prepared


async def export_color_match_lut_asset(
    pipeline: RetouchPipeline,
    settings: ColorMatchSettings,
    *,
    input_path: str | None = None,
    name: str | None = None,
    save_to_library: bool = True,
) -> tuple[str, LutAsset | None]:
    """Generate a .cube 3D LUT from reference color match and optionally store in LutLibrary."""
    export_method = "neural_lut" if settings.method == "neural_lut" else "lut_3d"
    forced = settings.model_copy(update={"method": export_method, "strength": max(0.05, settings.strength)})
    prepared = await pipeline.resolve_color_match(
        forced,
        include_write_roots=True,
        allow_zero_strength=True,
    )
    if prepared is None:
        raise ValueError("A valid color-match reference image is required to export a .cube LUT.")
    source_view: Image.Image | None = None
    if input_path and input_path.strip():
        src = pipeline.path_guard.validate_readable_path(
            input_path.strip(),
            must_exist=True,
            expect_dir=False,
        )
        source_view = (await pipeline._get_or_build_preview_entry(src)).view
    title = (name or "").strip() or f"AI Match - {Path(prepared.settings.reference_path).stem}"
    cube_text = await asyncio.to_thread(
        export_color_match_cube,
        prepared,
        source_image=source_view,
        title=title,
    )
    asset = (
        pipeline.lut_library.import_cube(cube_text, title)
        if (save_to_library and pipeline.lut_library is not None)
        else None
    )
    return cube_text, asset


def apply_color_match_to_working(
    working: WorkingImage,
    color_match: PreparedColorMatch,
    *,
    base_view: Image.Image | None = None,
    skin_mask: NDArray[np.float32] | None = None,
    subject_mask: NDArray[np.float32] | None = None,
    source_stats: ReinhardSourceStats | Lut3DSourceStats | NeuralLutSourceStats | None = None,
) -> WorkingImage:
    """Apply a prepared color-match transform in native float32 precision when supported."""
    matched_float = color_match.apply_float(
        working.rgb,
        skin_mask=skin_mask,
        subject_mask=subject_mask,
        source_stats=source_stats,
    )
    if matched_float is not None:
        return WorkingImage(matched_float)
    view = base_view if base_view is not None else working.to_image()
    if source_stats is not None:
        matched_view = color_match.apply(
            view,
            skin_mask=skin_mask,
            subject_mask=subject_mask,
            source_stats=source_stats,
        )
    else:
        matched_view = color_match.apply(
            view,
            skin_mask=skin_mask,
            subject_mask=subject_mask,
        )
    return working.apply_8bit_edit(view, matched_view)


def build_color_match_layer_plan(color_match: PreparedColorMatch) -> LayerPlan:
    """Create a descriptive layer plan entry for a reference color-match pass."""
    return LayerPlan(
        name="Reference Color Match",
        kind="color_grade",
        opacity=color_match.settings.strength,
        notes=(
            f"{color_match.settings.method} LAB transfer"
            + (" (region-aware)" if color_match.settings.region_match else "")
            + f" from {color_match.settings.reference_path}"
        ),
    )
