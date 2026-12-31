"""Color-match resolution, reference LUT export, and working-image transfer helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.inspect import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_RAW_EXTENSIONS
from portrait_craft.core.luts import LutAsset
from portrait_craft.core.models import ColorMatchSettings, LayerPlan, PresetConfig
from portrait_craft.core.precision import WorkingImage, analysis_rgb8, read_srgb_pixels
from portrait_craft.core.presets import mix_ai_adjustments
from portrait_craft.core.security import PathSecurityError, is_network_or_device_path
from portrait_craft.retouch.clothing import (
    ClothingSegmenter,
    MediaPipeClothingSegmenter,
    SemanticMatte,
)
from portrait_craft.retouch.color_match import (
    ColorMatchTransform,
    Lut3DSourceStats,
    NeuralLutSourceStats,
    PreparedColorMatch,
    ReinhardSourceStats,
    color_match_sample,
    export_color_match_cube,
    prepare_color_match,
)
from portrait_craft.retouch.face import AnalyzedFace, color_match_skin_mask
from portrait_craft.retouch.tonal_math import smoothstep

if TYPE_CHECKING:
    from portrait_craft.core.pipeline import RetouchPipeline
    from portrait_craft.core.preview_cache import _FullResCacheEntry, _PreviewCacheEntry
    from portrait_craft.retouch.liquify import DisplacementPatch


ColorMatchCacheKey = tuple[str, int, int, str, bool, bool]


def _join_face_and_body(confidence: NDArray[np.float32], matte: SemanticMatte) -> None:
    """Fill only short gaps between a face and an adjacent exposed-skin region."""
    if matte.face_skin is None or matte.body_skin is None:
        return
    # At the jaw, two competing labels can both fall below their cutoffs.
    # Closing the entire portrait would also bridge fingers, veils and sleeves.
    radius = max(1, round(max(confidence.shape) * 0.023))
    window = (2 * radius + 1,) * 2
    face = smoothstep(matte.face_skin, 0.27, 0.53)
    body = smoothstep(matte.body_skin, 0.24, 0.74)
    support = np.minimum(cv2.blur(face, window), cv2.blur(body, window))
    x, y, width, height = cv2.boundingRect((support > 0.02).astype(np.uint8))
    if not width or not height:
        return
    # Work in a small box with enough halo for dilation followed by erosion.
    pad = 2 * radius
    zone = np.s_[max(0, y - pad):y + height + pad, max(0, x - pad):x + width + pad]
    skin = np.maximum(face[zone], body[zone])

    def bridge(kernel: NDArray[np.uint8]) -> NDArray[np.float32]:
        # Both labels have to occur along the same line. An isotropic close
        # can connect the gap between two people standing side by side.
        ends = np.minimum(cv2.dilate(face[zone], kernel), cv2.dilate(body[zone], kernel))
        return np.minimum(ends, cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel))

    line = np.ones((1, 2 * radius + 1), dtype=np.uint8)
    joined = np.maximum(bridge(line), bridge(line.T))
    joined *= smoothstep(support[zone], 0.02, 0.14)
    other = np.maximum(matte.clothing[zone], 1.0 - matte.person[zone])
    if matte.hair is not None:
        np.maximum(other, matte.hair[zone], out=other)
    joined *= 1.0 - smoothstep(other, 0.28, 0.51)
    np.maximum(confidence[zone], joined, out=confidence[zone])


def _color_match_body_alpha(
    rgb: NDArray[np.uint8], matte: SemanticMatte,
) -> NDArray[np.uint8] | None:
    """Select exposed skin on a small, ungraded grid, independently of skin tone."""
    from portrait_craft.retouch.clothing import _guided_filter_safe

    confidence = np.zeros(rgb.shape[:2], dtype=np.float32)
    for part in (matte.body_skin, matte.hands_skin, matte.face_skin):
        if part is not None:
            np.maximum(confidence, part, out=confidence)
    _join_face_and_body(confidence, matte)
    if matte.hair is not None:
        confidence *= 1.0 - smoothstep(matte.hair, 0.25, 0.78)
    confidence *= smoothstep(matte.person, 0.30, 0.76)
    confidence *= 1.0 - smoothstep(matte.clothing, 0.20, 0.74)

    # A warm reflection can give a large, isolated response with no solid
    # interior. Require a high-confidence core in each connected region.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((confidence > 0.24).astype(np.uint8))
    if count == 1:
        return None
    area = stats[:, cv2.CC_STAT_AREA]
    core = np.bincount(labels[confidence > 0.80], minlength=count)
    support = (core >= max(4, confidence.size // 80000)) & (core >= 0.24 * area)
    support[0] = False
    if not support.any():
        return None
    confidence *= support[labels]
    del labels
    # Feather in the source image, preserving the transition at sleeves.
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    radius = max(1, round(max(rgb.shape[:2]) / 340))
    alpha = _guided_filter_safe(guide, smoothstep(confidence, 0.17, 0.80), radius, 0.002)
    return np.rint(255.0 * np.clip(alpha, 0, 1)).astype(np.uint8)


def _hair_accessory_alpha(matte: SemanticMatte) -> NDArray[np.uint8] | None:
    """Find accessories attached to hair, independently of clothing and skin."""
    accessory, hair = getattr(matte, "accessories", None), matte.hair
    if accessory is None or hair is None or not np.any(accessory > 0.25):
        return None
    # Near a bright pin the silhouette can be as ambiguous as the colour
    # of the sky. Require independent hair and accessory support nearby.
    # A sign or a reflection elsewhere in the picture is not a headpiece.
    radius = max(2, round(max(accessory.shape) * 0.018))
    kernel = np.ones((2 * radius + 1,) * 2, dtype=np.uint8)
    attached = smoothstep(cv2.dilate(hair, kernel), 0.25, 0.60)
    attached *= smoothstep(cv2.dilate(accessory, kernel), 0.25, 0.45)
    attached *= smoothstep(matte.person, 0.18, 0.38)
    attached *= smoothstep(accessory, 0.12, 0.29)
    if not np.any(attached):
        return None
    return np.rint(attached * 255.0).astype(np.uint8)


def _color_match_body_map(
    source: WorkingImage, segmenter: ClothingSegmenter, *, group: bool, guard_accessories: bool = False,
) -> NDArray[np.uint8] | None:
    """Measure skin and optional headwear on a small local sample of the ungraded image."""
    from portrait_craft.core.preview_cache import _invoke_clothing_matte

    if isinstance(segmenter, MediaPipeClothingSegmenter):
        if not segmenter.model_path.is_file():
            return None
    elif not segmenter.available:
        return None

    def extract(rgb: NDArray[np.uint8]) -> NDArray[np.uint8] | None:
        if isinstance(segmenter, MediaPipeClothingSegmenter):
            if guard_accessories:
                matte = segmenter.matte(rgb, include_body_skin=True, local_only=True, include_accessories=True)
            else:
                matte = segmenter.matte(rgb, include_body_skin=True, local_only=True)
        else:
            matte = _invoke_clothing_matte(segmenter, rgb, include_body_skin=True)
        skin = _color_match_body_alpha(rgb, matte)
        if not guard_accessories:
            return skin
        detail = _hair_accessory_alpha(matte)
        if skin is None and detail is None:
            return None
        # Keep the two signals separate. A definitive background stroke
        # must override the accessory guess even after a geometric edit.
        layers = np.zeros((*rgb.shape[:2], 2), dtype=np.uint8)
        if skin is not None:
            layers[..., 0] = skin
        if detail is not None:
            layers[..., 1] = detail
        return layers

    small = analysis_rgb8(color_match_sample(source.rgb))
    height, width = small.shape[:2]
    try:
        if not group or width < max(height, 640):
            return extract(small)
        # In group portraits small hands disappear at the model's fixed
        # input size. Two overlapping tiles give them more sampling area.
        extent = round(0.60 * width)
        left = extract(np.ascontiguousarray(small[:, :extent]))
        right = extract(np.ascontiguousarray(small[:, -extent:]))
    except (OSError, RuntimeError, ValueError, cv2.error):
        # A missing or corrupt optional model must never disable face protection.
        return None
    if left is None and right is None:
        return None
    shape = (height, width, 2) if guard_accessories else (height, width)
    result = np.zeros(shape, dtype=np.uint8)
    if left is not None:
        result[:, :extent] = left
    if right is not None:
        result[:, -extent:] = right
    start = width - extent
    ramp = np.linspace(0.0, 1.0, extent - start, dtype=np.float32)
    if guard_accessories:
        ramp = ramp[:, None]
    a = left[:, start:] if left is not None else 0
    b = right[:, :extent - start] if right is not None else 0
    result[:, start:extent] = np.rint(a * (1.0 - ramp) + b * ramp).astype(np.uint8)
    return result


def _blend_head_accessories(
    layer: NDArray[np.uint8], subject: NDArray[np.float32], faces: list[AnalyzedFace],
    x: NDArray[np.float32], y: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Limit the extra guard to the hairline of a detected face after warping."""
    skin = layer[..., 0].astype(np.float32)
    # Headwear can share its semantic class with placards, lights and
    # spectators' belongings. Only evaluate the sparse, ambiguous pixels.
    rows, cols = np.nonzero(layer[..., 1])
    if not len(rows):
        return skin
    px, py = x[cols], y[rows]
    distance = np.ones_like(px)
    for face in faces:
        left, top, right, bottom = face.bounds
        height = bottom - top
        if height <= 0 or right <= left:
            continue
        # Centre the falloff above the eyes. Allow some width for a profile.
        dx = (px - (left + right) * 0.5) / max(right - left, height * 0.64)
        dy = (py - top) / height - 0.14
        np.minimum(distance, dx * dx + dy * dy, out=distance)
    weight = 1.0 - smoothstep(distance, 0.52 ** 2, 0.71 ** 2)
    weight *= smoothstep(subject[rows, cols], 0.08, 0.32)
    weight *= layer[rows, cols, 1]
    skin[rows, cols] = np.maximum(skin[rows, cols], weight)
    return skin


def _merge_color_match_body(
    dest: NDArray[np.float32], alpha: NDArray[np.uint8], full_size: tuple[int, int],
    origin: tuple[int, int], displacement: DisplacementPatch | None,
    background_subject: NDArray[np.float32] | None, faces: list[AnalyzedFace],
) -> None:
    """Project the small map directly into a warped frame or any crop on the same grid."""
    w, h = full_size
    x0, y0 = origin
    x1, y1 = x0 + dest.shape[1], y0 + dest.shape[0]
    scale_x, scale_y = np.float32(alpha.shape[1] / w), np.float32(alpha.shape[0] / h)
    # Keep coordinate scratch arrays bounded, even for a panoramic master.
    rows = max(1, 262144 // min(dest.shape[1], 8192))
    for left in range(x0, x1, 8192):
        right = min(left + 8192, x1)
        x = np.arange(left, right, dtype=np.float32) + 0.5
        for top in range(y0, y1, rows):
            bottom = min(top + rows, y1)
            y = np.arange(top, bottom, dtype=np.float32) + 0.5
            mx, my = np.meshgrid(x, y)
            if displacement is not None:
                px, py, pr, pb = displacement.bounds
                start_x, end_x = max(px, left), min(pr, right)
                start_y, end_y = max(py, top), min(pb, bottom)
                if start_x < end_x and start_y < end_y:
                    local = np.s_[start_y - top:end_y - top, start_x - left:end_x - left]
                    patch = np.s_[start_y - py:end_y - py, start_x - px:end_x - px]
                    active = displacement.affected[patch] > 1e-4
                    np.add(mx[local], displacement.dx[patch], out=mx[local], where=active)
                    np.add(my[local], displacement.dy[patch], out=my[local], where=active)
            mx *= scale_x
            mx -= 0.5
            my *= scale_y
            my -= 0.5
            band = cv2.remap(alpha, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            box = np.s_[top - y0:bottom - y0, left - x0:right - x0]
            target = dest[box]
            if background_subject is not None:
                band = _blend_head_accessories(band, background_subject[box], faces, x, y)
            np.maximum(target, np.divide(band, np.float32(255)), out=target)


def protected_color_match_skin(
    source: WorkingImage, faces: list[AnalyzedFace], segmenter: ClothingSegmenter,
    displacement: DisplacementPatch | None = None, *,
    region: tuple[int, int, int, int] | None = None,
    entry: _PreviewCacheEntry | _FullResCacheEntry | None = None,
    background_subject: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Protect faces and skin, plus hair details for background-only matching."""
    group = len(faces) >= 3
    guard_accessories = background_subject is not None
    if entry is None:
        body = _color_match_body_map(source, segmenter, group=group, guard_accessories=guard_accessories)
    else:
        key = ("color_match_body", group, guard_accessories)
        with entry.lock:
            if key not in entry.perception_cache:
                body = _color_match_body_map(source, segmenter, group=group, guard_accessories=guard_accessories)
                if body is not None:
                    body.setflags(write=False)
                entry.perception_cache[key] = body
            body = entry.perception_cache[key]
    merged = color_match_skin_mask(faces, region)
    if body is not None:
        origin = (0, 0) if region is None else (region[0], region[1])
        _merge_color_match_body(merged, body, source.size, origin, displacement, background_subject, faces)
    return merged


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
    if settings.effective_strength <= 0 and not allow_zero_strength:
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
    cache_key: ColorMatchCacheKey = (
        *pipeline._image_cache_key(ref_source, None),
        normalized.method,
        normalized.histogram_match,
        normalized.uses_regions,
    )
    with pipeline._preview_cache_lock:
        cached = pipeline._color_match_cache.get(cache_key)
        if cached is not None:
            pipeline._color_match_cache.move_to_end(cache_key)
            return PreparedColorMatch(settings=normalized, transform=cached)
        epoch = pipeline._cache_epoch
        task = pipeline._share_preview_build(
            pipeline._reference_builds, cache_key,
            lambda: _load_reference(pipeline, ref_source, normalized, cache_key, epoch),
        )
    return PreparedColorMatch(settings=normalized, transform=await asyncio.shield(task))


def _read_reference(path: Path) -> NDArray[np.float32]:
    return color_match_sample(read_srgb_pixels(path))


async def _load_reference(
    pipeline: RetouchPipeline, path: Path, settings: ColorMatchSettings,
    key: ColorMatchCacheKey, epoch: int,
) -> ColorMatchTransform:
    # Concurrent requests share the transform, never the per-photo strength
    # or protection flags. Limit large reference decodes to one at a time.
    async with pipeline._reference_decode_lock:
        if pipeline._can_decode_raw_in_memory(path):
            working = await pipeline._load_source_working_srgb(path)
            reference = await asyncio.to_thread(color_match_sample, working.rgb)
            del working
        elif path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
            with TemporaryDirectory(prefix="portrait-craft-ref-") as directory:
                working_path, _ = await pipeline._stage_raw_decode(path, Path(directory))
                reference = await asyncio.to_thread(_read_reference, working_path)
        else:
            reference = await asyncio.to_thread(_read_reference, path)

        def prepare() -> ColorMatchTransform:
            ref_subject = None
            if settings.uses_regions:
                # Segment the exact metering grid. Only inference needs an 8-bit view.
                ref_subject = pipeline.local_compute.subject_masker.matte(analysis_rgb8(reference))
            return prepare_color_match(reference, settings, reference_subject=ref_subject).transform

        transform = await asyncio.to_thread(prepare)
        if pipeline._is_current_source(path, key[:3]):
            with pipeline._preview_cache_lock:
                if pipeline._cache_epoch == epoch:
                    pipeline._color_match_cache[key] = transform
                    pipeline._color_match_cache.move_to_end(key)
                    while len(pipeline._color_match_cache) > 4:
                        pipeline._color_match_cache.popitem(last=False)
        return transform


async def export_color_match_lut_asset(
    pipeline: RetouchPipeline,
    settings: ColorMatchSettings,
    *,
    input_path: str | None = None,
    source_preset: PresetConfig | None = None,
    name: str | None = None,
    save_to_library: bool = True,
) -> tuple[str, LutAsset | None]:
    """Generate a .cube 3D LUT from reference color match and optionally store in LutLibrary."""
    if settings.match_area != "all":
        raise ValueError("局部追色依赖照片蒙版，无法导出为全局 LUT。")
    if source_preset is not None and not (input_path and input_path.strip()):
        raise ValueError("A source recipe requires an input photo.")
    prepared = await pipeline.resolve_color_match(
        settings,
        include_write_roots=True,
        allow_zero_strength=True,
    )
    if prepared is None:
        raise ValueError("A valid color-match reference image is required to export a .cube LUT.")
    source_view: NDArray[np.float32] | None = None
    if input_path and input_path.strip():
        src = pipeline.path_guard.validate_readable_path(
            input_path.strip(),
            must_exist=True,
            expect_dir=False,
        )
        if src.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported source image format: {src.suffix}")
        if source_preset is None:
            source_view = (await pipeline._get_or_build_preview_entry(src)).before.rgb
        else:
            # The creative LUT, exposure and manual adjustments preceding
            # colour match are the input to it, not part of the saved look.
            preset = mix_ai_adjustments(source_preset)
            key = pipeline._color_sample_key(src, preset)
            source_view = await pipeline._whole_color_sample(src, preset, key)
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
        opacity=color_match.settings.effective_strength,
        notes=(
            f"{color_match.settings.method} LAB transfer"
            + (" (region-aware)" if color_match.settings.uses_regions else "")
            + (f" ({color_match.settings.match_area})" if color_match.settings.match_area != "all" else "")
            + f" from {color_match.settings.reference_path}"
        ),
    )
