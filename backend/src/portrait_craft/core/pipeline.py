"""Non-destructive portrait retouching pipeline and folder inspection."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
import threading
import time
from base64 import b64encode
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.adapters.photocraft import PhotoCraftAdapter, PsdLayerArtifact
from portrait_craft.ai_runtime.cache import compute_array_sha256
from portrait_craft.compute.base import (
    ComputeProvider,
    ComputeRegistry,
    HybridComputeProvider,
)
from portrait_craft.compute.local_provider import (
    LocalComputeProvider,
    _clothing_dewrinkle_requested,
    _outer_flyaway_requested,
    _underarm_cleanup_requested,
)
from portrait_craft.core.color import SRGB_ICC, read_srgb, read_srgb_thumbnail
from portrait_craft.core.edit_settings import ColorAdjustments, FreqSepSoloView, PortraitMask
from portrait_craft.core.framing import Frame
from portrait_craft.core.luts import CubeLUT, LutLibrary
from portrait_craft.core.models import (
    ColorMatchSettings,
    ComputeMode,
    FaceDetectionSummary,
    FaceDiagnostic,
    FolderInspection,
    ImageFileInfo,
    ImageTaskResult,
    LayerPlan,
    PresetConfig,
    PreviewCropRect,
    PreviewFaceRegion,
    SessionToneTarget,
)
from portrait_craft.core.precision import (
    WorkingImage,
    extract_source_exif,
    read_working_srgb,
    save_working_image,
)
from portrait_craft.core.presets import get_preset
from portrait_craft.core.presets import list_presets as core_list_presets
from portrait_craft.core.security import PathGuard, PathSecurityError, is_network_or_device_path
from portrait_craft.core.watermark import apply_watermark, validate_watermark_settings
from portrait_craft.retouch.adjustments import (
    apply_adjustments,
    apply_adjustments_float,
    apply_vignette,
    estimate_atmospheric_light,
    solve_white_balance_for_patch,
)
from portrait_craft.retouch.body import (
    BodyRetouchResult,
    apply_body_retouch,
    body_processing_requested,
)
from portrait_craft.retouch.clothing import SemanticMatte
from portrait_craft.retouch.color_match import (
    ColorMatchTransform,
    PreparedColorMatch,
    ReinhardColorMatchTransform,
    ReinhardSourceStats,
    prepare_color_match,
)
from portrait_craft.retouch.engine import MaskPreview, face_crop_bounds
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.freq_sep import (
    FrequencySeparationResult,
    apply_frequency_separation,
    apply_high_freq_strokes,
    apply_low_freq_strokes,
    estimate_freq_sep_roi_halo,
    freq_sep_has_strokes,
    resolve_split_radius_px,
    split_frequency_layers,
)
from portrait_craft.retouch.geometry import face_geometry_strength
from portrait_craft.retouch.identity import (
    cluster_session_identities,
    extract_photo_identities,
    remap_session_tone_targets,
)
from portrait_craft.retouch.lighting import estimate_background_luma
from portrait_craft.retouch.liquify import estimate_liquify_roi_halo
from portrait_craft.retouch.local_masks import (
    layer_has_active_mask,
    local_layers_need_subject_matte,
    rasterize_local_mask,
)
from portrait_craft.retouch.manual_repair import apply_repairs
from portrait_craft.retouch.pose import BodyPose, associate_bodies_to_faces
from portrait_craft.retouch.pro_color import defringe_is_active
from portrait_craft.retouch.relight import relight_is_active
from portrait_craft.retouch.restore import (
    apply_ai_restore,
    face_restore_is_active,
    restore_is_active,
)
from portrait_craft.retouch.skin_tone import (
    SkinToneMetrics,
    adaptive_whitening_gains,
    classify_ita_tier,
    compute_ita_metrics,
)
from portrait_craft.retouch.tonal_math import rgb_to_lab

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


def build_before_after_proof(before: Image.Image, after: Image.Image) -> Image.Image:
    """Compose a side-by-side Before | After comparison image."""
    before_rgb = before.convert("RGB")
    after_rgb = after.convert("RGB")

    max_side = 1200
    target_h = min(before_rgb.height, max_side)
    if target_h <= 0:
        target_h = 1
    scale = target_h / max(1, before_rgb.height)
    target_w = max(1, int(round(before_rgb.width * scale)))

    left = before_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
    right = after_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

    divider = 4
    canvas = Image.new("RGB", (target_w * 2 + divider, target_h), (24, 26, 30))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (target_w + divider, 0))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([target_w, 0, target_w + divider - 1, target_h], fill=(220, 224, 230))
    return canvas


def build_facial_detail_proof(
    before: Image.Image,
    after: Image.Image,
    face_summary: FaceDetectionSummary,
) -> Image.Image | None:
    """Make one row per detected face, with both sides at native resolution."""
    boxes = []
    for region in face_summary.subject_regions:
        width = max(1, region.get("width", 1))
        height = max(1, region.get("height", 1))
        x, y = region.get("x", 0), region.get("y", 0)
        padding = max(8, round(max(width, height) * 0.12))
        left, top = max(0, x - padding), max(0, y - padding)
        right = min(before.width, x + width + padding)
        bottom = min(before.height, y + height + padding)
        if right > left and bottom > top:
            boxes.append((left, top, right, bottom))
    if not boxes:
        return None

    divider = 4
    column_width = max(right - left for left, _, right, _ in boxes)
    total_height = sum(bottom - top for _, top, _, bottom in boxes)
    total_height += divider * (len(boxes) - 1)
    canvas = Image.new("RGB", (column_width * 2 + divider, total_height), (24, 26, 30))
    row_y = 0
    for box in boxes:
        canvas.paste(before.crop(box), (0, row_y))
        canvas.paste(after.crop(box), (column_width + divider, row_y))
        row_y += box[3] - box[1] + divider
    return canvas


def _local_layers(preset: PresetConfig) -> list[LayerPlan]:
    plans: list[LayerPlan] = []
    for layer in preset.adjustments.local_adjustments:
        if not layer_has_active_mask(layer):
            continue
        inv_tag = " (inverted)" if layer.invert else ""
        stroke_tag = f" + {len(layer.strokes)} brush refine strokes" if layer.strokes else ""
        range_tag = (
            f" · {layer.range_mask.mode} range mask"
            if layer.range_mask.mode != "none"
            else ""
        )
        if layer.mask_type == "linear_gradient":
            notes = f"Source-space linear gradient mask{stroke_tag}{range_tag}{inv_tag}"
        elif layer.mask_type == "radial_gradient":
            notes = f"Source-space radial gradient mask{stroke_tag}{range_tag}{inv_tag}"
        elif layer.mask_type == "subject":
            notes = f"BiRefNet/subject matte local mask{stroke_tag}{range_tag}{inv_tag}"
        elif layer.mask_type == "background":
            notes = f"Background matte local mask{stroke_tag}{range_tag}{inv_tag}"
        else:
            notes = f"{len(layer.strokes)} source-space brush strokes with feather and flow{range_tag}{inv_tag}"
        plans.append(
            LayerPlan(
                name=layer.name,
                kind="local_adjustment",
                opacity=layer.opacity,
                notes=notes,
            )
        )
    return plans


def _semantic_layers(preset: PresetConfig) -> list[LayerPlan]:
    layers: list[LayerPlan] = []
    if preset.adjustments.clothing != ColorAdjustments():
        layers.append(LayerPlan(
            name="Clothing Tone & Color",
            kind="clothing_color",
            notes="MediaPipe clothes-class confidence matte; accessories excluded",
        ))
    if preset.adjustments.lut is not None and preset.adjustments.lut.strength > 0:
        layers.append(LayerPlan(
            name="Creative 3D LUT",
            kind="creative_lut",
            opacity=preset.adjustments.lut.strength,
            notes="Locally managed .cube asset with tiled trilinear sRGB interpolation",
        ))
    if preset.adjustments.background_blur > 0:
        blur_notes = (
            "Depth-guided 3D progressive optical bokeh with foreground occlusion protection"
            if preset.adjustments.background_blur_mode == "depth_3d"
            else "Overlapping-tile Gaussian blur outside the protected person matte"
        )
        layers.append(LayerPlan(
            name="Protected Background Blur",
            kind="background_blur",
            opacity=preset.adjustments.background_blur,
            notes=blur_notes,
        ))
    if relight_is_active(preset.adjustments.relight):
        rl = preset.adjustments.relight
        layers.append(LayerPlan(
            name=f"Low-Frequency Relight ({rl.preset})",
            kind="relight",
            opacity=round(max(rl.strength, rl.shadow_lift) / 100.0, 2),
            notes="Low-frequency illumination ratio & gentle warmth field; 100% native high-freq detail preserved",
        ))
    if restore_is_active(preset.adjustments.restore):
        rs = preset.adjustments.restore
        layers.append(LayerPlan(
            name="AI Tiled Deblur" if rs.mode == "deblur" else "AI Tiled High-ISO Denoise",
            kind="restore",
            opacity=round(rs.strength / 100.0, 2),
            notes="Adaptive cosine-feathered tiled restoration with micro-texture preservation",
        ))
    if face_restore_is_active(preset.adjustments.restore):
        rs = preset.adjustments.restore
        layers.append(LayerPlan(
            name="CodeFormer Face Rescue",
            kind="face_restore",
            opacity=round(rs.face_restore_strength / 100.0, 2),
            notes=f"5-point aligned on-demand face rescue (fidelity w={rs.face_restore_fidelity:.2f})",
        ))
    return layers


def _framed_clothing_mask(matte: NDArray[np.float32], frame: Frame) -> Image.Image:
    return frame.apply(Image.fromarray(np.rint(matte * 255).astype(np.uint8)))


def _clothing_preview_mask(matte: NDArray[np.float32], frame: Frame) -> Image.Image:
    alpha = _framed_clothing_mask(matte, frame).point(lambda value: round(value * 0.6))
    overlay = Image.new("RGBA", alpha.size, (35, 201, 152, 0))
    overlay.putalpha(alpha)
    return overlay


def _portrait_preview_mask(mask: MaskPreview, frame: Frame) -> Image.Image:
    target, pixels = mask
    alpha = frame.apply(Image.fromarray(pixels)).point(lambda value: round(value * 0.6))
    if target == "protect":
        color = (72, 212, 138)
    elif target == "skin":
        color = (240, 161, 92)
    else:
        color = (87, 190, 245)
    overlay = Image.new("RGBA", alpha.size, color)
    overlay.putalpha(alpha)
    return overlay


def _local_preview_mask(mask: NDArray[np.float32], frame: Frame) -> Image.Image:
    u8 = np.rint(np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha = frame.apply(Image.fromarray(u8)).point(lambda value: round(value * 0.56))
    overlay = Image.new("RGBA", alpha.size, (238, 108, 92))
    overlay.putalpha(alpha)
    return overlay


def _clothing_coverage(matte: NDArray[np.float32], frame: Frame) -> float:
    mask = _framed_clothing_mask(matte, frame)
    histogram = mask.histogram()
    return sum(histogram[89:]) / (mask.width * mask.height)


_PREVIEW_MAX_EDGE = 1440
_ROI_MAX_EDGE = 2200


@dataclass(slots=True)
class PreviewRender:
    before: Image.Image
    after: Image.Image
    faces: int
    face_regions: list[PreviewFaceRegion]
    bodies: int
    body_face_indices: list[int | None]
    source_size: tuple[int, int]
    framed_size: tuple[int, int] = (0, 0)
    roi_box: tuple[int, int, int, int] | None = None
    full_resolution_roi: bool = False
    face_diagnostics: list[FaceDiagnostic] = field(default_factory=list)
    clothing_coverage: float | None = None
    clothing_mask: Image.Image | None = None
    portrait_mask: Image.Image | None = None
    local_mask: Image.Image | None = None


@dataclass(slots=True)
class _PreviewCacheEntry:
    """Cached 1440px decode + face/body inspection + lazy semantic mattes for snappy editing."""

    before: WorkingImage
    view: Image.Image
    native_size: tuple[int, int]
    face_summary: FaceDetectionSummary
    analyzed_faces: list[AnalyzedFace]
    base_face_metrics: list[SkinToneMetrics]
    subject_matte: NDArray[np.float32] | None = None
    subject_geometry_key: tuple[Any, ...] | None = None
    clothing_matte: SemanticMatte | None = None
    clothing_geometry_key: tuple[Any, ...] | None = None
    pre_subject_matte: NDArray[np.float32] | None = None
    pre_clothing_matte: SemanticMatte | None = None
    depth_map: NDArray[np.float32] | None = None
    depth_geometry_key: tuple[Any, ...] | None = None
    surface_normals: NDArray[np.float32] | None = None
    surface_normals_geometry_key: tuple[Any, ...] | None = None
    source_sha256: str | None = None
    atmospheric_light: tuple[float, float, float] | None = None


@dataclass(slots=True)
class _FullResCacheEntry:
    """Cached native-resolution decode, landmarks, body poses & face-crop LRU for 1:1/2:1 ROI."""

    before: WorkingImage
    view: Image.Image
    source_u8: RGBImage
    face_summary: FaceDetectionSummary
    analyzed_faces: list[AnalyzedFace]
    bodies: list[BodyPose]
    background_luma: float
    base_face_metrics: list[SkinToneMetrics]
    face_crop_cache: OrderedDict[tuple[object, ...], RGBImage] = field(default_factory=OrderedDict)
    body_cache: OrderedDict[tuple[object, ...], BodyRetouchResult] = field(default_factory=OrderedDict)
    retouch_roi_cache: OrderedDict[tuple[object, ...], WorkingImage] = field(default_factory=OrderedDict)
    retouch_roi_geom_cache: OrderedDict[tuple[object, ...], dict[str, Any]] = field(default_factory=OrderedDict)
    subject_matte: NDArray[np.float32] | None = None
    subject_geometry_key: tuple[Any, ...] | None = None
    clothing_matte: SemanticMatte | None = None
    clothing_geometry_key: tuple[Any, ...] | None = None
    pre_subject_matte: NDArray[np.float32] | None = None
    pre_clothing_matte: SemanticMatte | None = None
    depth_map: NDArray[np.float32] | None = None
    depth_geometry_key: tuple[Any, ...] | None = None
    surface_normals: NDArray[np.float32] | None = None
    surface_normals_geometry_key: tuple[Any, ...] | None = None
    source_sha256: str | None = None
    body_skin_small: NDArray[np.float32] | None = None
    atmospheric_light: tuple[float, float, float] | None = None


def _compute_face_metrics(array: RGBImage, faces: list[AnalyzedFace]) -> list[SkinToneMetrics]:
    metrics: list[SkinToneMetrics] = []
    for face in faces:
        cx0, cy0, cx1, cy1 = face_crop_bounds(face, array.shape)
        if cx1 <= cx0 or cy1 <= cy0:
            metrics.append(SkinToneMetrics(l_med=65.0, a_med=10.0, b_med=15.0, ita_deg=45.0))
            continue
        lab = rgb_to_lab(array[cy0:cy1, cx0:cx1])
        metrics.append(compute_ita_metrics(lab, face.skin_mask[cy0:cy1, cx0:cx1]))
    return metrics


def _build_face_diagnostics(
    regions: list[PreviewFaceRegion],
    base_metrics: list[SkinToneMetrics],
    preset: PresetConfig,
) -> list[FaceDiagnostic]:
    overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
    diagnostics: list[FaceDiagnostic] = []
    for region in regions:
        idx = region.face_index
        if idx >= len(base_metrics):
            continue
        metrics = base_metrics[idx]
        local = overrides.get(idx)
        raw_white = local.skin_whitening if (local is not None and local.skin_whitening is not None) else preset.strengths.skin_whitening
        eff_white = min(0.25, raw_white) if preset.child_safe else raw_white
        gain_factor, _, _, _ = adaptive_whitening_gains(metrics, eff_white if eff_white > 0 else 0.5)
        tier, hint = classify_ita_tier(metrics, child_safe=preset.child_safe)
        diagnostics.append(
            FaceDiagnostic(
                face_index=idx,
                box=region,
                l_med=round(metrics.l_med, 1),
                ita_deg=round(metrics.ita_deg, 1),
                skin_tone_tier=tier,  # type: ignore[arg-type]
                whitening_hint=hint,
                effective_whitening_gain=round(gain_factor if eff_white > 0 else gain_factor, 2),
            )
        )
    return diagnostics


def _fit_axis_with_padding(
    req0: int,
    req1: int,
    axis_limit: int,
    default_pad: int,
    max_total: int,
) -> tuple[int, int]:
    """Expand a requested axis span by up to default_pad on each side without clipping req0..req1."""
    span = max(1, req1 - req0)
    if span >= max_total:
        return req0, req1
    pad_budget = min(default_pad * 2, max_total - span)
    left_pad = min(req0, pad_budget // 2)
    right_pad = min(axis_limit - req1, pad_budget - left_pad)
    extra_left = min(req0 - left_pad, pad_budget - left_pad - right_pad)
    return req0 - left_pad - extra_left, req1 + right_pad


def _resolve_framed_roi(
    framed_size: tuple[int, int],
    crop_rect: PreviewCropRect | None,
) -> tuple[int, int, int, int]:
    """Compute a padded native-pixel rectangle inside framed space without clipping requested bounds."""
    fw, fh = framed_size
    if crop_rect is None:
        rw = min(fw, 1440)
        rh = min(fh, 1080)
        x0 = max(0, (fw - rw) // 2)
        y0 = max(0, (fh - rh) // 2)
        return x0, y0, x0 + rw, y0 + rh

    req_w = max(16.0, crop_rect.width * fw)
    req_h = max(16.0, crop_rect.height * fh)
    req_x = max(0.0, min(fw - 1.0, crop_rect.x * fw))
    req_y = max(0.0, min(fh - 1.0, crop_rect.y * fh))

    req_x0 = max(0, int(math.floor(req_x)))
    req_y0 = max(0, int(math.floor(req_y)))
    req_x1 = min(fw, int(math.ceil(req_x + req_w)))
    req_y1 = min(fh, int(math.ceil(req_y + req_h)))
    if req_x1 <= req_x0:
        req_x1 = min(fw, req_x0 + 1)
    if req_y1 <= req_y0:
        req_y1 = min(fh, req_y0 + 1)

    pad_x = int(math.ceil(min(280.0, max(48.0, req_w * 0.25))))
    pad_y = int(math.ceil(min(280.0, max(48.0, req_h * 0.25))))
    fx0, fx1 = _fit_axis_with_padding(req_x0, req_x1, fw, pad_x, _ROI_MAX_EDGE)
    fy0, fy1 = _fit_axis_with_padding(req_y0, req_y1, fh, pad_y, _ROI_MAX_EDGE)
    return fx0, fy0, fx1, fy1


def _roi_halo_pixels(
    preset: PresetConfig,
    source_size: tuple[int, int],
    *,
    freq_sep_view: FreqSepSoloView = "composite",
) -> int:
    w, h = source_size
    halo = 0
    if preset.adjustments.background_blur > 0:
        scale = 0.018 if preset.adjustments.background_blur_mode == "depth_3d" else 0.015
        sigma = min(80.0, max(1.2, min(w, h) * scale * preset.adjustments.background_blur))
        halo = max(halo, int(math.ceil(sigma * 3.5)) + 12)
    backdrop = preset.adjustments.backdrop
    if backdrop.replace_mode != "none":
        bg_sigma = max(4.0, min(32.0, min(w, h) * 0.016))
        halo = max(halo, int(math.ceil(bg_sigma * 3.0)) + 16)
    if backdrop.cleanup_strength > 1e-4:
        broad_sig = max(12.0, min(96.0, min(w, h) * 0.055))
        halo = max(halo, int(math.ceil(broad_sig * 2.5)) + 16)
    detail = preset.adjustments.detail
    if detail.clarity != 0:
        radius = max(2.0, min(w, h) * 0.004)
        halo = max(halo, int(math.ceil(radius * 3.5)) + 8)
    if detail.sharpening > 0 or detail.noise_reduction > 0:
        halo = max(halo, 16)
    if defringe_is_active(preset.adjustments.defringe):
        halo = max(halo, 16)
    if abs(preset.adjustments.dehaze) > 1e-4:
        halo = max(halo, min(80, max(24, int(math.ceil(min(w, h) * 0.02)))))
    if preset.adjustments.liquify_strokes:
        halo = max(halo, estimate_liquify_roi_halo(preset.adjustments.liquify_strokes, source_size))
    fs_halo = estimate_freq_sep_roi_halo(
        preset.adjustments.frequency_separation,
        source_size,
        solo_view=freq_sep_view,
    )
    if fs_halo > 0:
        halo = max(halo, fs_halo)
    return min(480, halo)


def _geometry_is_active(preset: PresetConfig) -> bool:
    if preset.adjustments.liquify_strokes:
        return True
    if preset.child_safe:
        return False
    strengths_list = [
        preset.strengths,
        *(
            preset.strengths.model_copy(update=edit.overrides.strength_updates())
            for edit in preset.face_edits
        ),
    ]
    for s in strengths_list:
        if s.allow_face_reshape and face_geometry_strength(s) > 0:
            return True
        if s.allow_body_reshape and (
            s.head_scale != 0
            or s.shoulder_width != 0
            or s.waist_slim != 0
            or s.arm_slim != 0
            or s.hip_width != 0
            or s.leg_slim != 0
            or s.leg_length != 0
        ):
            return True
    return False


def _geometry_signature(preset: PresetConfig) -> tuple[Any, ...]:
    """Build a comparable key for retouch parameters that warp the subject silhouette."""
    s = preset.strengths
    face_warps = tuple(
        (
            edit.face_index,
            edit.overrides.eye_size,
            edit.overrides.nose_width,
            edit.overrides.mouth_width,
            edit.overrides.jaw_slim,
            edit.overrides.cheekbone_slim,
            edit.overrides.smooth_face_contour,
            edit.overrides.chin_length,
            edit.overrides.face_scale,
            edit.overrides.smile_lift,
            edit.overrides.hairline_height,
            edit.overrides.hair_volume,
            edit.overrides.double_chin_removal,
            edit.overrides.eye_distance,
            edit.overrides.head_scale,
            edit.overrides.shoulder_width,
            edit.overrides.waist_slim,
            edit.overrides.arm_slim,
            edit.overrides.hip_width,
            edit.overrides.leg_slim,
            edit.overrides.leg_length,
            edit.overrides.subject_role_override,
        )
        for edit in preset.face_edits
    )
    manual_liquify = tuple(
        (st.mode, st.radius, st.strength, tuple(st.points))
        for st in preset.adjustments.liquify_strokes
    )
    manual_freeze = tuple(
        (st.mode, st.size, st.feather, st.flow, tuple(st.points))
        for st in preset.adjustments.liquify_freeze_strokes
    )
    return (
        preset.child_safe,
        s.allow_liquify,
        s.allow_face_reshape,
        s.allow_body_reshape,
        s.auto_subject_adaptation,
        s.eye_size,
        s.nose_width,
        s.mouth_width,
        s.jaw_slim,
        s.cheekbone_slim,
        s.smooth_face_contour,
        s.chin_length,
        s.face_scale,
        s.smile_lift,
        s.hairline_height,
        s.hair_volume,
        s.double_chin_removal,
        s.eye_distance,
        s.head_scale,
        s.shoulder_width,
        s.waist_slim,
        s.arm_slim,
        s.hip_width,
        s.leg_slim,
        s.leg_length,
        face_warps,
        manual_liquify,
        manual_freeze,
    )


def _invoke_subject_matte(
    masker: Any,
    image: RGBImage,
    *,
    source_sha256: str | None = None,
) -> NDArray[np.float32]:
    """Pass `source_sha256` only when the injected masker accepts that keyword argument."""
    if source_sha256 is not None:
        with contextlib.suppress(TypeError, ValueError):
            params = inspect.signature(masker.matte).parameters
            if "source_sha256" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                return masker.matte(image, source_sha256=source_sha256)
    return masker.matte(image)


class RetouchPipeline:
    """Executes non-destructive staged retouching from RAW/raster through PSD/export."""

    def __init__(
        self,
        *,
        compute_registry: ComputeRegistry,
        photocraft: PhotoCraftAdapter,
        darktable: DarktableAdapter,
        path_guard: PathGuard,
        lut_library: LutLibrary | None = None,
        preview_cache_size: int = 12,
    ) -> None:
        self.compute_registry = compute_registry
        self.photocraft = photocraft
        self.darktable = darktable
        self.path_guard = path_guard
        self.lut_library = lut_library
        local = compute_registry.local_provider
        self.local_compute = local if isinstance(local, LocalComputeProvider) else LocalComputeProvider()
        self._preview_cache_size = max(0, preview_cache_size)
        self._preview_cache: OrderedDict[tuple[str, int, int], _PreviewCacheEntry] = OrderedDict()
        self._fullres_cache: OrderedDict[tuple[str, int, int], _FullResCacheEntry] = OrderedDict()
        self._color_match_cache: OrderedDict[tuple[str, int, int, bool, bool], ColorMatchTransform] = OrderedDict()
        self._fit_graded_cache: OrderedDict[tuple[str, str], Image.Image] = OrderedDict()
        self._preset_thumb_cache: OrderedDict[tuple[Any, ...], dict[str, str]] = OrderedDict()
        self._source_thumb_cache: OrderedDict[tuple[str, int, int, int], Image.Image] = OrderedDict()
        self._preview_cache_lock = threading.Lock()
        self._precompute_tasks: dict[str, asyncio.Task[Any]] = {}

    def clear_preview_cache(self) -> None:
        with self._preview_cache_lock:
            self._preview_cache.clear()
            self._fullres_cache.clear()
            self._color_match_cache.clear()
            self._fit_graded_cache.clear()
            self._preset_thumb_cache.clear()
            self._source_thumb_cache.clear()

    def _schedule_precompute(
        self,
        cache_key_str: str,
        image: RGBImage,
        faces: list[AnalyzedFace],
        source_sha256: str,
    ) -> None:
        mgr = self.local_compute.model_manager
        has_any_model = any(
            mgr.resolve_slot_candidates(slot)
            for slot in ("matte", "face_parsing", "depth")
        )
        if not has_any_model:
            return
        existing = self._precompute_tasks.get(cache_key_str)
        if existing is not None and not existing.done():
            return

        async def _run() -> None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    self.local_compute.vision_suite.precompute_image_assets,
                    image,
                    faces,
                    source_sha256=source_sha256,
                )

        with contextlib.suppress(RuntimeError):
            self._precompute_tasks[cache_key_str] = asyncio.create_task(_run())

    async def _get_or_build_preview_entry(self, source: Path) -> _PreviewCacheEntry:
        stat = source.stat()
        key = (str(source), stat.st_mtime_ns, stat.st_size)
        if self._preview_cache_size > 0:
            with self._preview_cache_lock:
                cached = self._preview_cache.get(key)
                if cached is not None:
                    self._preview_cache.move_to_end(key)
                    return cached

        with TemporaryDirectory(prefix="portrait-craft-preview-") as directory:
            working_path, _ = await self._stage_raw_decode(source, Path(directory))
            decoded = read_working_srgb(working_path)
            native_size = decoded.size
            before = decoded.resized(_PREVIEW_MAX_EDGE)
        view = before.to_image()
        array = np.asarray(view, dtype=np.uint8)
        analyzed_faces = self.local_compute.engine.analyze(array)
        bodies = (
            self.local_compute.engine.analyze_bodies(array)
            if self.local_compute.body_pose_available
            else []
        )
        face_summary = self.local_compute.engine.summarize(
            analyzed_faces,
            array.shape,
            provider=self.local_compute.name,
            bodies=bodies,
        )
        base_face_metrics = _compute_face_metrics(array, analyzed_faces)
        array_sha = compute_array_sha256(array)
        entry = _PreviewCacheEntry(
            before=before,
            view=view,
            native_size=native_size,
            face_summary=face_summary,
            analyzed_faces=analyzed_faces,
            base_face_metrics=base_face_metrics,
            source_sha256=array_sha,
        )
        self._schedule_precompute(f"preview:{source}:{stat.st_mtime_ns}", array, analyzed_faces, array_sha)
        if self._preview_cache_size > 0:
            with self._preview_cache_lock:
                self._preview_cache[key] = entry
                self._preview_cache.move_to_end(key)
                while len(self._preview_cache) > self._preview_cache_size:
                    self._preview_cache.popitem(last=False)
        return entry

    async def _get_or_build_fullres_entry(self, source: Path) -> _FullResCacheEntry:
        stat = source.stat()
        key = (str(source), stat.st_mtime_ns, stat.st_size)
        with self._preview_cache_lock:
            cached = self._fullres_cache.get(key)
            if cached is not None:
                self._fullres_cache.move_to_end(key)
                return cached

        with TemporaryDirectory(prefix="portrait-craft-fullres-") as directory:
            working_path, _ = await self._stage_raw_decode(source, Path(directory))
            before = read_working_srgb(working_path)
        view = before.to_image()
        array = np.asarray(view, dtype=np.uint8)
        analyzed_faces = self.local_compute.engine.analyze(array)
        bodies = (
            self.local_compute.engine.analyze_bodies(array)
            if self.local_compute.body_pose_available
            else []
        )
        face_summary = self.local_compute.engine.summarize(
            analyzed_faces,
            array.shape,
            provider=self.local_compute.name,
            bodies=bodies,
        )
        bg_luma = estimate_background_luma(array) if analyzed_faces else 0.0
        base_face_metrics = _compute_face_metrics(array, analyzed_faces)
        array_sha = compute_array_sha256(array)
        entry = _FullResCacheEntry(
            before=before,
            view=view,
            source_u8=array,
            face_summary=face_summary,
            analyzed_faces=analyzed_faces,
            bodies=bodies,
            background_luma=bg_luma,
            base_face_metrics=base_face_metrics,
            source_sha256=array_sha,
        )
        with self._preview_cache_lock:
            self._fullres_cache[key] = entry
            self._fullres_cache.move_to_end(key)
            while len(self._fullres_cache) > 3:
                self._fullres_cache.popitem(last=False)
        return entry

    async def resolve_color_match(
        self,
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
                self.path_guard.validate_read_path(
                    settings.reference_path,
                    must_exist=True,
                    expect_dir=False,
                    include_write_roots=include_write_roots,
                )
            return None
        if settings.strength <= 0 and not allow_zero_strength:
            return None
        ref_source = self.path_guard.validate_read_path(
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
            normalized.histogram_match,
            normalized.region_match,
        )
        with self._preview_cache_lock:
            cached = self._color_match_cache.get(cache_key)
            if cached is not None:
                self._color_match_cache.move_to_end(cache_key)
                return PreparedColorMatch(settings=normalized, transform=cached)

        if ref_source.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
            with TemporaryDirectory(prefix="portrait-craft-ref-") as directory:
                working_path, _ = await self._stage_raw_decode(ref_source, Path(directory))
                reference = read_srgb(working_path)
        else:
            reference = read_srgb(ref_source)
        ref_subject = None
        if normalized.region_match:
            ref_sample = reference.copy()
            ref_sample.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
            ref_subject = self.local_compute.subject_masker.matte(np.asarray(ref_sample, dtype=np.uint8))
        prepared = prepare_color_match(reference, normalized, reference_subject=ref_subject)
        with self._preview_cache_lock:
            self._color_match_cache[cache_key] = prepared.transform
            self._color_match_cache.move_to_end(cache_key)
            while len(self._color_match_cache) > 4:
                self._color_match_cache.popitem(last=False)
        return prepared

    async def _resolve_color_match(
        self,
        settings: ColorMatchSettings | None,
    ) -> PreparedColorMatch | None:
        return await self.resolve_color_match(
            settings, include_write_roots=True, allow_zero_strength=False,
        )

    def _selected_lut(self, preset: PresetConfig) -> CubeLUT | None:
        settings = preset.adjustments.lut
        if settings is None or settings.strength == 0:
            return None
        if self.lut_library is None:
            raise ValueError("No LUT asset library is configured for this pipeline.")
        try:
            return self.lut_library.get(settings.asset_id)
        except FileNotFoundError as exc:
            raise ValueError("The selected LUT is not installed; import it or choose None.") from exc

    def validate_export_preset(self, preset: PresetConfig) -> None:
        """Validate local LUT assets, watermark logo path, and depth/format compatibility."""
        self._selected_lut(preset)
        validate_watermark_settings(preset.watermark, self.path_guard)
        if preset.export_format == "jpg" and preset.export_bit_depth != 8:
            raise ValueError("JPEG supports only 8-bit export; select 16-bit PNG or TIFF instead.")

    def _clothing_matte(
        self,
        preset: PresetConfig,
        results: list[SemanticMatte] | None = None,
    ) -> Callable[[RGBImage], NDArray[np.float32]] | None:
        if preset.adjustments.clothing == ColorAdjustments():
            return None

        def matte(image: RGBImage) -> NDArray[np.float32]:
            semantic = self.local_compute.clothing_segmenter.matte(image)
            if results is not None:
                results.append(semantic)
            return semantic.clothing

        return matte

    async def source_preview(self, path: str | Path, max_edge: int = 1800) -> Image.Image:
        """Decode a source and resize it without retouching or face analysis."""
        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        if not 64 <= max_edge <= 2400:
            raise ValueError("Preview long edge must be between 64 and 2400 pixels.")

        stat = source.stat()
        cache_key = (str(source), stat.st_mtime_ns, stat.st_size, max_edge)
        with self._preview_cache_lock:
            cached = self._source_thumb_cache.get(cache_key)
            if cached is not None:
                self._source_thumb_cache.move_to_end(cache_key)
                return cached

        if source.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
            with TemporaryDirectory(prefix="portrait-craft-source-preview-") as directory:
                working_path, _ = await self._stage_raw_decode(source, Path(directory))
                result = await asyncio.to_thread(
                    lambda: read_working_srgb(working_path).resized(max_edge).to_image()
                )
        else:
            def _decode_raster_thumb() -> Image.Image:
                fast_img = read_srgb_thumbnail(source, max_edge)
                if fast_img is not None:
                    if max(fast_img.size) <= max_edge:
                        return fast_img
                    scale = max_edge / max(fast_img.size)
                    dims = tuple(max(1, round(side * scale)) for side in fast_img.size)
                    arr = cv2.resize(
                        np.asarray(fast_img, dtype=np.uint8), dims, interpolation=cv2.INTER_AREA
                    )
                    return Image.fromarray(arr, mode="RGB")
                return read_working_srgb(source).resized(max_edge).to_image()

            result = await asyncio.to_thread(_decode_raster_thumb)

        if max_edge <= 1200:
            with self._preview_cache_lock:
                self._source_thumb_cache[cache_key] = result
                self._source_thumb_cache.move_to_end(cache_key)
                while len(self._source_thumb_cache) > 128:
                    self._source_thumb_cache.popitem(last=False)
        return result

    async def render_preview(
        self,
        path: str,
        preset: PresetConfig,
    ) -> tuple[Image.Image, Image.Image, int, list[PreviewFaceRegion]]:
        preview = await self.render_preview_details(path, preset)
        return preview.before, preview.after, preview.faces, preview.face_regions

    async def render_preview_details(
        self,
        path: str,
        preset: PresetConfig,
        *,
        portrait_mask: PortraitMask | None = None,
        local_mask_layer_id: str | None = None,
        color_match_settings: ColorMatchSettings | None = None,
        crop_rect: PreviewCropRect | None = None,
        full_resolution_roi: bool = False,
        freq_sep_view: FreqSepSoloView = "composite",
    ) -> PreviewRender:
        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        prepared_color_match = await self._resolve_color_match(color_match_settings)
        if full_resolution_roi:
            return await self._render_fullres_roi_preview(
                source,
                preset,
                portrait_mask=portrait_mask,
                color_match=prepared_color_match,
                crop_rect=crop_rect,
                freq_sep_view=freq_sep_view,
            )

        entry = await self._get_or_build_preview_entry(source)
        before = WorkingImage(entry.before.rgb.copy())
        view = entry.view
        faces = entry.face_summary
        clothing_results = [] if preset.adjustments.clothing != ColorAdjustments() else None
        mask_preview = (
            (portrait_mask, np.zeros((view.height, view.width), dtype=np.uint8))
            if portrait_mask else None
        )

        geometry_key = _geometry_signature(preset)

        def cached_subject_matte(image: RGBImage) -> NDArray[np.float32]:
            if (
                entry.subject_matte is None
                or entry.subject_matte.shape != image.shape[:2]
                or entry.subject_geometry_key != geometry_key
            ):
                sha = entry.source_sha256 if not _geometry_is_active(preset) else None
                entry.subject_matte = _invoke_subject_matte(
                    self.local_compute.subject_masker, image, source_sha256=sha,
                )
                entry.subject_geometry_key = geometry_key
            return entry.subject_matte

        def cached_depth_map(image: RGBImage) -> NDArray[np.float32] | None:
            if (
                entry.depth_map is None
                or entry.depth_map.shape != image.shape[:2]
                or entry.depth_geometry_key != geometry_key
            ):
                sha = entry.source_sha256 if not _geometry_is_active(preset) else None
                entry.depth_map = self.local_compute.depth_map(image, source_sha256=sha)
                entry.depth_geometry_key = geometry_key
            return entry.depth_map

        def cached_surface_normals(image: RGBImage) -> NDArray[np.float32] | None:
            if (
                entry.surface_normals is None
                or entry.surface_normals.shape[:2] != image.shape[:2]
                or entry.surface_normals_geometry_key != geometry_key
            ):
                sha = entry.source_sha256 if not _geometry_is_active(preset) else None
                entry.surface_normals = self.local_compute.surface_normals(image, source_sha256=sha)
                entry.surface_normals_geometry_key = geometry_key
            return entry.surface_normals

        def cached_clothing_matte(image: RGBImage) -> NDArray[np.float32]:
            if (
                entry.clothing_matte is None
                or entry.clothing_matte.clothing.shape != image.shape[:2]
                or entry.clothing_geometry_key != geometry_key
            ):
                entry.clothing_matte = self.local_compute.clothing_segmenter.matte(image)
                entry.clothing_geometry_key = geometry_key
            if clothing_results is not None:
                clothing_results.append(entry.clothing_matte)
            return entry.clothing_matte.clothing

        view_arr = np.asarray(view, dtype=np.uint8)
        if _outer_flyaway_requested(preset):
            if entry.pre_subject_matte is None or entry.pre_subject_matte.shape != view_arr.shape[:2]:
                entry.pre_subject_matte = self.local_compute.subject_masker.matte(view_arr)
            pre_subject = entry.pre_subject_matte
        else:
            pre_subject = None
        need_clothing_for_retouch = (
            (_clothing_dewrinkle_requested(preset) or _underarm_cleanup_requested(preset))
            and self.local_compute.clothing_segmenter.available
        )
        if need_clothing_for_retouch:
            if (
                entry.pre_clothing_matte is None
                or entry.pre_clothing_matte.clothing.shape != view_arr.shape[:2]
            ):
                entry.pre_clothing_matte = self.local_compute.clothing_segmenter.matte(view_arr)
            pre_clothing = entry.pre_clothing_matte.clothing
        else:
            pre_clothing = None

        if abs(preset.adjustments.dehaze) > 1e-4 and entry.atmospheric_light is None:
            entry.atmospheric_light = estimate_atmospheric_light(before.rgb)

        edited, _ = await self._render_precision(
            self.local_compute,
            before,
            preset,
            faces,
            clothing_results,
            mask_preview,
            analyzed_faces=entry.analyzed_faces,
            subject_matte_fn=cached_subject_matte,
            clothing_matte_fn=cached_clothing_matte if clothing_results is not None else None,
            depth_map_fn=cached_depth_map,
            surface_normals_fn=cached_surface_normals,
            source_sha256=entry.source_sha256 if not _geometry_is_active(preset) else None,
            precomputed_subject_matte=pre_subject,
            precomputed_clothing_matte=pre_clothing,
            atmospheric_light=entry.atmospheric_light,
            apply_post_crop_vignette=False,
        )
        stat = source.stat()
        preset_sig = preset.model_dump_json()
        pre_cm_key = (f"{source}:{stat.st_mtime_ns}:{stat.st_size}", preset_sig)
        edited_pre_cm_view = edited.to_image()
        with self._preview_cache_lock:
            self._fit_graded_cache[pre_cm_key] = edited_pre_cm_view
            self._fit_graded_cache.move_to_end(pre_cm_key)
            while len(self._fit_graded_cache) > 6:
                self._fit_graded_cache.popitem(last=False)

        if prepared_color_match is not None and prepared_color_match.settings.strength > 0:
            skin_mask = None
            subject_mask = None
            if prepared_color_match.settings.protect_skin and entry.analyzed_faces:
                skin_mask = (
                    np.maximum.reduce([face.skin_mask for face in entry.analyzed_faces]).astype(np.float32)
                    / 255.0
                )
            if prepared_color_match.settings.region_match:
                subject_mask = cached_subject_matte(np.asarray(view, dtype=np.uint8))
            matched_view = prepared_color_match.apply(
                edited_pre_cm_view,
                skin_mask=skin_mask,
                subject_mask=subject_mask,
            )
            edited = edited.apply_8bit_edit(edited_pre_cm_view, matched_view)
        edited = WorkingImage(
            apply_repairs(
                edited.rgb,
                preset.adjustments.repairs,
                inpainter=self.local_compute.inpainter,
            )
        )
        if freq_sep_has_strokes(preset.adjustments.frequency_separation) or freq_sep_view != "composite":
            fs_fit = apply_frequency_separation(
                edited.rgb,
                preset.adjustments.frequency_separation,
                solo_view=freq_sep_view,
                full_size=before.size,
                origin=(0, 0),
            )
            edited = WorkingImage(fs_fit.image)
        frame = Frame.create(before.size, preset.adjustments.framing)
        native_frame = Frame.create(entry.native_size, preset.adjustments.framing)
        framed_before = frame.apply(view)
        regions: list[PreviewFaceRegion] = []
        for face_index, region in enumerate(faces.subject_regions):
            for framed in frame.regions([region]):
                regions.append(
                    PreviewFaceRegion(
                        face_index=face_index,
                        x=framed["x"] / framed_before.width,
                        y=framed["y"] / framed_before.height,
                        width=framed["width"] / framed_before.width,
                        height=framed["height"] / framed_before.height,
                    )
                )
        diagnostics = _build_face_diagnostics(regions, entry.base_face_metrics, preset)
        framed_after = edited.framed(frame)
        if freq_sep_view == "composite" and abs(preset.adjustments.vignette_amount) > 1e-4:
            framed_after = WorkingImage(
                apply_vignette(
                    framed_after.rgb,
                    preset.adjustments,
                    full_size=framed_after.size,
                    origin=(0, 0),
                )
            )
        local_mask_overlay: Image.Image | None = None
        if local_mask_layer_id:
            target_layer = next(
                (item for item in preset.adjustments.local_adjustments if item.id == local_mask_layer_id),
                None,
            )
            if target_layer is not None:
                layer_subj = (
                    cached_subject_matte(view_arr)
                    if local_layers_need_subject_matte([target_layer], preview_layer_id=target_layer.id)
                    else None
                )
                raw_local_mask = rasterize_local_mask(
                    target_layer,
                    before.size,
                    subject_matte=layer_subj,
                    source_rgb=edited.rgb,
                )
                local_mask_overlay = _local_preview_mask(raw_local_mask, frame)

        return PreviewRender(
            before=framed_before,
            after=framed_after.to_image(),
            faces=faces.faces_detected,
            face_regions=regions,
            bodies=faces.bodies_detected,
            body_face_indices=faces.body_face_indices,
            source_size=entry.native_size,
            framed_size=native_frame.framed_size,
            roi_box=None,
            full_resolution_roi=False,
            face_diagnostics=diagnostics,
            portrait_mask=_portrait_preview_mask(mask_preview, frame) if mask_preview else None,
            local_mask=local_mask_overlay,
            clothing_coverage=(
                _clothing_coverage(clothing_results[-1].clothing, frame)
                if clothing_results else None
            ),
            clothing_mask=(
                _clothing_preview_mask(clothing_results[-1].clothing, frame)
                if clothing_results else None
            ),
        )

    async def _render_fullres_roi_preview(
        self,
        source: Path,
        preset: PresetConfig,
        *,
        portrait_mask: PortraitMask | None = None,
        color_match: PreparedColorMatch | None = None,
        crop_rect: PreviewCropRect | None = None,
        freq_sep_view: FreqSepSoloView = "composite",
    ) -> PreviewRender:
        entry = await self._get_or_build_fullres_entry(source)
        native_size = entry.before.size
        frame = Frame.create(native_size, preset.adjustments.framing)
        framed_size = frame.framed_size
        fx0, fy0, fx1, fy1 = _resolve_framed_roi(framed_size, crop_rect)
        roi_box = (fx0, fy0, fx1 - fx0, fy1 - fy0)

        sx0, sy0, sx1, sy1 = frame.unmap_framed_box((fx0, fy0, fx1, fy1))
        halo = _roi_halo_pixels(preset, native_size, freq_sep_view=freq_sep_view)
        w, h = native_size
        cx0 = max(0, sx0 - halo)
        cy0 = max(0, sy0 - halo)
        cx1 = min(w, sx1 + halo)
        cy1 = min(h, sy1 + halo)
        comp_box = (cx0, cy0, cx1, cy1)

        clothing_results: list[SemanticMatte] | None = (
            [] if preset.adjustments.clothing != ColorAdjustments() else None
        )
        geometry_key = _geometry_signature(preset)
        geometry_active = _geometry_is_active(preset)
        reshaped_full_cache: list[RGBImage] = []

        def _segmentation_source_full() -> RGBImage:
            if not geometry_active:
                return entry.source_u8
            if not reshaped_full_cache:
                warped_image, _, _, _ = self.local_compute.engine.apply_geometry_pass(
                    entry.view,
                    preset,
                    entry.face_summary,
                    faces=entry.analyzed_faces,
                    bodies=entry.bodies,
                )
                reshaped_full_cache.append(np.asarray(warped_image, dtype=np.uint8))
            return reshaped_full_cache[0]

        def cached_pre_subject_matte_full() -> NDArray[np.float32]:
            if entry.pre_subject_matte is None or entry.pre_subject_matte.shape != (h, w):
                entry.pre_subject_matte = self.local_compute.subject_masker.matte(entry.source_u8)
            return entry.pre_subject_matte

        def cached_pre_clothing_matte_full() -> SemanticMatte:
            if (
                entry.pre_clothing_matte is None
                or entry.pre_clothing_matte.clothing.shape != (h, w)
            ):
                entry.pre_clothing_matte = self.local_compute.clothing_segmenter.matte(entry.source_u8)
            return entry.pre_clothing_matte

        def cached_subject_matte_full() -> NDArray[np.float32]:
            if (
                entry.subject_matte is None
                or entry.subject_matte.shape != (h, w)
                or entry.subject_geometry_key != geometry_key
            ):
                if (
                    not geometry_active
                    and entry.pre_subject_matte is not None
                    and entry.pre_subject_matte.shape == (h, w)
                ):
                    entry.subject_matte = entry.pre_subject_matte
                else:
                    sha = entry.source_sha256 if not geometry_active else None
                    entry.subject_matte = _invoke_subject_matte(
                        self.local_compute.subject_masker,
                        _segmentation_source_full(),
                        source_sha256=sha,
                    )
                entry.subject_geometry_key = geometry_key
            return entry.subject_matte

        def cached_depth_map_full() -> NDArray[np.float32] | None:
            if (
                entry.depth_map is None
                or entry.depth_map.shape != (h, w)
                or entry.depth_geometry_key != geometry_key
            ):
                sha = entry.source_sha256 if not geometry_active else None
                entry.depth_map = self.local_compute.depth_map(
                    _segmentation_source_full(), source_sha256=sha,
                )
                entry.depth_geometry_key = geometry_key
            return entry.depth_map

        def cached_surface_normals_full() -> NDArray[np.float32] | None:
            if (
                entry.surface_normals is None
                or entry.surface_normals.shape[:2] != (h, w)
                or entry.surface_normals_geometry_key != geometry_key
            ):
                sha = entry.source_sha256 if not geometry_active else None
                entry.surface_normals = self.local_compute.surface_normals(
                    _segmentation_source_full(), source_sha256=sha,
                )
                entry.surface_normals_geometry_key = geometry_key
            return entry.surface_normals

        def cached_clothing_matte_full() -> SemanticMatte:
            if (
                entry.clothing_matte is None
                or entry.clothing_matte.clothing.shape != (h, w)
                or entry.clothing_geometry_key != geometry_key
            ):
                if (
                    not geometry_active
                    and entry.pre_clothing_matte is not None
                    and entry.pre_clothing_matte.clothing.shape == (h, w)
                ):
                    entry.clothing_matte = entry.pre_clothing_matte
                else:
                    entry.clothing_matte = self.local_compute.clothing_segmenter.matte(_segmentation_source_full())
                entry.clothing_geometry_key = geometry_key
            if clothing_results is not None:
                clothing_results.append(entry.clothing_matte)
            return entry.clothing_matte

        body_tone_needed = preset.strengths.body_skin_tone > 0 or any(
            (e.overrides.body_skin_tone or 0) > 0 for e in preset.face_edits
        )
        if body_tone_needed and entry.body_skin_small is None and self.local_compute.clothing_segmenter.available:
            import cv2

            small_w = max(1, round(w * min(1.0, 1024 / max(w, h))))
            small_h = max(1, round(h * min(1.0, 1024 / max(w, h))))
            thumb = cv2.resize(entry.source_u8, (small_w, small_h), interpolation=cv2.INTER_AREA)
            entry.body_skin_small = self.local_compute.clothing_segmenter.matte(
                thumb, include_body_skin=True,
            ).body_skin

        overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
        local_strengths = [
            preset.strengths.model_copy(update=local.strength_updates())
            for local in overrides.values()
        ]
        body_requested = body_processing_requested(preset.strengths) or any(
            body_processing_requested(strengths) for strengths in local_strengths
        )
        body_geom_requested = (not preset.child_safe) and any(
            s.allow_body_reshape
            and (
                s.head_scale
                or s.shoulder_width
                or s.waist_slim
                or s.arm_slim
                or s.hip_width
                or s.leg_slim
                or s.leg_length
            )
            for s in [preset.strengths, *local_strengths]
        )
        body_result_override: BodyRetouchResult | None = None
        if body_requested and not body_geom_requested:
            body_sig = (
                preset.strengths.body_skin_smoothing,
                preset.strengths.body_skin_evenness,
                preset.strengths.underarm_cleanup,
                preset.strengths.clothing_dewrinkle,
                preset.strengths.preserve_texture,
                preset.strengths.allow_body_reshape,
                preset.strengths.head_scale,
                preset.strengths.shoulder_width,
                preset.strengths.waist_slim,
                preset.strengths.arm_slim,
                preset.strengths.hip_width,
                preset.strengths.leg_slim,
                preset.strengths.leg_length,
                tuple(
                    (
                        e.face_index,
                        e.overrides.body_skin_smoothing,
                        e.overrides.body_skin_evenness,
                        e.overrides.underarm_cleanup,
                        e.overrides.clothing_dewrinkle,
                        e.overrides.preserve_texture,
                        e.overrides.head_scale,
                        e.overrides.shoulder_width,
                        e.overrides.waist_slim,
                        e.overrides.arm_slim,
                        e.overrides.hip_width,
                        e.overrides.leg_slim,
                        e.overrides.leg_length,
                    )
                    for e in preset.face_edits
                ),
            )
            body_result_override = entry.body_cache.get(body_sig)
            if body_result_override is not None:
                entry.body_cache.move_to_end(body_sig)
            else:
                associations = associate_bodies_to_faces(entry.bodies, entry.analyzed_faces)
                cloth_for_body = (
                    cached_pre_clothing_matte_full().clothing
                    if _underarm_cleanup_requested(preset) and self.local_compute.clothing_segmenter.available
                    else None
                )
                body_result_override = apply_body_retouch(
                    entry.source_u8,
                    entry.bodies,
                    associations,
                    entry.analyzed_faces,
                    preset.strengths,
                    overrides,
                    geometry_allowed=False,
                    clothing_matte=cloth_for_body,
                )
                entry.body_cache[body_sig] = body_result_override
                while len(entry.body_cache) > 2:
                    entry.body_cache.popitem(last=False)

        retouch_sig = (
            preset.look,
            preset.child_safe,
            preset.strengths.model_dump_json(),
            tuple((e.face_index, e.overrides.model_dump_json()) for e in preset.face_edits),
            preset.adjustments.facial_details.model_dump_json(),
            preset.adjustments.mask_corrections.model_dump_json(),
            tuple(
                (st.mode, st.radius, st.feather, st.flow, st.range, tuple(st.points))
                for st in preset.adjustments.dodge_burn_strokes
            ),
            tuple((st.mode, st.radius, st.strength, tuple(st.points)) for st in preset.adjustments.liquify_strokes),
            tuple((st.mode, st.size, st.feather, st.flow, tuple(st.points)) for st in preset.adjustments.liquify_freeze_strokes),
        )
        lut = self._selected_lut(preset)
        if abs(preset.adjustments.dehaze) > 1e-4 and entry.atmospheric_light is None:
            entry.atmospheric_light = estimate_atmospheric_light(entry.before.rgb)
        airlight = entry.atmospheric_light
        source_stats: ReinhardSourceStats | None = None
        if (
            color_match is not None
            and color_match.settings.strength > 0
            and isinstance(color_match.transform, ReinhardColorMatchTransform)
        ):
            # Estimate whole-image statistics from the full-frame graded Fit view when cached,
            # or generate a quick thumbnail grade so ROI color matching aligns with export.
            stat = source.stat()
            pre_cm_key = (f"{source}:{stat.st_mtime_ns}:{stat.st_size}", preset.model_dump_json())
            with self._preview_cache_lock:
                whole_view = self._fit_graded_cache.get(pre_cm_key)
            if whole_view is None:
                fit_entry = await self._get_or_build_preview_entry(source)
                fit_edited, _ = await self._render_precision(
                    self.local_compute,
                    WorkingImage(fit_entry.before.rgb.copy()),
                    preset,
                    fit_entry.face_summary,
                    analyzed_faces=fit_entry.analyzed_faces,
                    atmospheric_light=airlight,
                    apply_post_crop_vignette=False,
                )
                whole_view = fit_edited.to_image()
                with self._preview_cache_lock:
                    self._fit_graded_cache[pre_cm_key] = whole_view
                    self._fit_graded_cache.move_to_end(pre_cm_key)
                    while len(self._fit_graded_cache) > 6:
                        self._fit_graded_cache.popitem(last=False)
            small_subj = None
            if color_match.settings.region_match:
                import cv2

                full_subj = cached_subject_matte_full()
                small_subj = cv2.resize(
                    full_subj, whole_view.size, interpolation=cv2.INTER_AREA,
                )
            source_stats = color_match.transform.estimate_source_stats(
                whole_view, subject_mask=small_subj,
            )

        def _render_adjusted_box(box: tuple[int, int, int, int], *, use_cache: bool) -> NDArray[np.float32]:
            bx0, by0, bx1, by1 = box
            box_cache_key = (box, retouch_sig)
            box_retouched = entry.retouch_roi_cache.get(box_cache_key) if use_cache else None
            geom_meta: dict[str, Any] = {}
            if box_retouched is not None:
                entry.retouch_roi_cache.move_to_end(box_cache_key)
                cached_geom = entry.retouch_roi_geom_cache.get(box_cache_key)
                if cached_geom is not None:
                    entry.retouch_roi_geom_cache.move_to_end(box_cache_key)
                    geom_meta = cached_geom
            else:
                full_subject_for_roi = (
                    cached_pre_subject_matte_full() if _outer_flyaway_requested(preset) else None
                )
                full_clothing_for_roi = (
                    cached_pre_clothing_matte_full().clothing
                    if (_clothing_dewrinkle_requested(preset) or _underarm_cleanup_requested(preset))
                    and self.local_compute.clothing_segmenter.available
                    else None
                )
                box_retouched, _ = self.local_compute.retouch_precision(
                    entry.before,
                    preset,
                    entry.face_summary,
                    faces=entry.analyzed_faces,
                    roi_bounds=box,
                    source_view=entry.view,
                    background_luma_override=entry.background_luma,
                    face_crop_cache=entry.face_crop_cache,
                    bodies=entry.bodies,
                    body_skin_override=entry.body_skin_small,
                    body_result_override=body_result_override,
                    subject_matte=full_subject_for_roi,
                    clothing_matte=full_clothing_for_roi,
                    capture_geometry_outputs=geom_meta,
                )
                if use_cache:
                    entry.retouch_roi_cache[box_cache_key] = box_retouched
                    entry.retouch_roi_geom_cache[box_cache_key] = geom_meta
                    while len(entry.retouch_roi_cache) > 4:
                        evicted_key, _ = entry.retouch_roi_cache.popitem(last=False)
                        entry.retouch_roi_geom_cache.pop(evicted_key, None)
                    while len(entry.retouch_roi_geom_cache) > 4:
                        entry.retouch_roi_geom_cache.popitem(last=False)

            roi_faces = geom_meta.get("warped_faces") or entry.analyzed_faces
            roi_parsed = geom_meta.get("parsed_by_face")

            if preset.look == "vivid":
                from portrait_craft.retouch.look import apply_vivid_grade_float

                graded_box = WorkingImage(
                    apply_vivid_grade_float(
                        box_retouched.rgb, cached_subject_matte_full()[by0:by1, bx0:bx1],
                    ),
                )
            else:
                graded_box = self.local_compute.color_grade_precision(box_retouched, preset)

            box_adjusted = WorkingImage(
                apply_adjustments_float(
                    graded_box.rgb,
                    preset.adjustments,
                    lambda _img: cached_subject_matte_full()[by0:by1, bx0:bx1],
                    clothing_matte=(
                        (lambda _img: cached_clothing_matte_full().clothing[by0:by1, bx0:bx1])
                        if clothing_results is not None else None
                    ),
                    depth_map=(
                        lambda _img: (
                            d[by0:by1, bx0:bx1]
                            if (d := cached_depth_map_full()) is not None
                            else None
                        )
                    ),
                    surface_normals=(
                        lambda _img: (
                            n[by0:by1, bx0:bx1]
                            if (n := cached_surface_normals_full()) is not None
                            else None
                        )
                    ),
                    vision_suite=self.local_compute.vision_suite,
                    faces=roi_faces,
                    full_source_u8=_segmentation_source_full(),
                    lut=lut,
                    reference_size=native_size,
                    origin=(bx0, by0),
                    atmospheric_light=airlight,
                    apply_post_crop_vignette=False,
                    parsed_by_face=roi_parsed,
                )
            )
            if color_match is not None and color_match.settings.strength > 0:
                skin_mask_box = None
                subject_mask_box = None
                if color_match.settings.protect_skin and roi_faces:
                    skin_mask_box = (
                        np.maximum.reduce(
                            [face.skin_mask[by0:by1, bx0:bx1] for face in roi_faces],
                        ).astype(np.float32)
                        / 255.0
                    )
                if color_match.settings.region_match:
                    subject_mask_box = cached_subject_matte_full()[by0:by1, bx0:bx1]
                adj_view = box_adjusted.to_image()
                matched_view = color_match.apply(
                    adj_view,
                    skin_mask=skin_mask_box,
                    subject_mask=subject_mask_box,
                    source_stats=source_stats,
                )
                box_adjusted = box_adjusted.apply_8bit_edit(adj_view, matched_view)
            return box_adjusted.rgb

        sample_cache: dict[tuple[tuple[int, int, int, int], int], NDArray[np.float32]] = {}

        def _sample_clone_region(src_box: tuple[int, int, int, int], stroke_index: int) -> NDArray[np.float32]:
            cache_key = (src_box, stroke_index)
            cached = sample_cache.get(cache_key)
            if cached is not None:
                return cached
            sx_a, sy_a, sx_b, sy_b = src_box
            pad = max(32, halo)
            ex0, ey0 = max(0, sx_a - pad), max(0, sy_a - pad)
            ex1, ey1 = min(w, sx_b + pad), min(h, sy_b + pad)
            patch_rgb = _render_adjusted_box((ex0, ey0, ex1, ey1), use_cache=False)
            prior_repairs = preset.adjustments.repairs[:stroke_index]
            if prior_repairs:
                patch_rgb = apply_repairs(
                    patch_rgb,
                    prior_repairs,
                    inpainter=self.local_compute.inpainter,
                    full_size=native_size,
                    origin=(ex0, ey0),
                    sample_provider=lambda sub_box, sub_idx: _sample_clone_region(sub_box, sub_idx),
                )
            result = np.ascontiguousarray(patch_rgb[sy_a - ey0:sy_b - ey0, sx_a - ex0:sx_b - ex0])
            sample_cache[cache_key] = result
            return result

        adjusted_rgb = _render_adjusted_box(comp_box, use_cache=True)
        while len(entry.face_crop_cache) > 24:
            entry.face_crop_cache.popitem(last=False)

        adjusted = WorkingImage(
            apply_repairs(
                adjusted_rgb,
                preset.adjustments.repairs,
                inpainter=self.local_compute.inpainter,
                full_size=native_size,
                origin=(cx0, cy0),
                sample_provider=_sample_clone_region,
            )
        )

        fs_settings = preset.adjustments.frequency_separation
        if freq_sep_has_strokes(fs_settings) or freq_sep_view != "composite":
            fs_radius_px = resolve_split_radius_px(fs_settings, native_size)
            fs_split_pad = max(32, int(math.ceil(fs_radius_px * 3.5)) + 20)
            fs_low_cache: dict[tuple[tuple[int, int, int, int], int], NDArray[np.float32]] = {}
            fs_high_cache: dict[tuple[tuple[int, int, int, int], int], NDArray[np.float32]] = {}

            def _render_repaired_box(req_box: tuple[int, int, int, int]) -> NDArray[np.float32]:
                rx0, ry0, rx1, ry1 = req_box
                box_rgb = _render_adjusted_box(req_box, use_cache=False)
                if preset.adjustments.repairs:
                    box_rgb = apply_repairs(
                        box_rgb,
                        preset.adjustments.repairs,
                        inpainter=self.local_compute.inpainter,
                        full_size=native_size,
                        origin=(rx0, ry0),
                        sample_provider=_sample_clone_region,
                    )
                return box_rgb

            def _sample_fs_low(src_box: tuple[int, int, int, int], stroke_index: int) -> NDArray[np.float32]:
                cache_key = (src_box, stroke_index)
                cached = fs_low_cache.get(cache_key)
                if cached is not None:
                    return cached
                ax0, ay0, ax1, ay1 = src_box
                pad = max(fs_split_pad, halo)
                ex0, ey0 = max(0, ax0 - pad), max(0, ay0 - pad)
                ex1, ey1 = min(w, ax1 + pad), min(h, ay1 + pad)
                repaired_patch = _render_repaired_box((ex0, ey0, ex1, ey1))
                low_patch, _ = split_frequency_layers(repaired_patch, fs_radius_px, method=fs_settings.method)
                prior_low = fs_settings.low_strokes[:stroke_index]
                if prior_low:
                    low_patch = apply_low_freq_strokes(
                        low_patch,
                        prior_low,
                        full_size=native_size,
                        origin=(ex0, ey0),
                        low_provider=lambda sub_box, sub_idx: _sample_fs_low(sub_box, sub_idx),
                    )
                res = np.ascontiguousarray(low_patch[ay0 - ey0 : ay1 - ey0, ax0 - ex0 : ax1 - ex0])
                fs_low_cache[cache_key] = res
                return res

            def _sample_fs_high(src_box: tuple[int, int, int, int], stroke_index: int) -> NDArray[np.float32]:
                cache_key = (src_box, stroke_index)
                cached = fs_high_cache.get(cache_key)
                if cached is not None:
                    return cached
                ax0, ay0, ax1, ay1 = src_box
                pad = max(fs_split_pad, halo)
                ex0, ey0 = max(0, ax0 - pad), max(0, ay0 - pad)
                ex1, ey1 = min(w, ax1 + pad), min(h, ay1 + pad)
                repaired_patch = _render_repaired_box((ex0, ey0, ex1, ey1))
                _, high_patch = split_frequency_layers(repaired_patch, fs_radius_px, method=fs_settings.method)
                prior_high = fs_settings.high_strokes[:stroke_index]
                if prior_high:
                    high_patch = apply_high_freq_strokes(
                        high_patch,
                        prior_high,
                        full_size=native_size,
                        origin=(ex0, ey0),
                        high_provider=lambda sub_box, sub_idx: _sample_fs_high(sub_box, sub_idx),
                    )
                res = np.ascontiguousarray(high_patch[ay0 - ey0 : ay1 - ey0, ax0 - ex0 : ax1 - ex0])
                fs_high_cache[cache_key] = res
                return res

            fs_roi = apply_frequency_separation(
                adjusted.rgb,
                fs_settings,
                solo_view=freq_sep_view,
                full_size=native_size,
                origin=(cx0, cy0),
                low_provider=_sample_fs_low,
                high_provider=_sample_fs_high,
            )
            adjusted = WorkingImage(fs_roi.image)

        inner_after = WorkingImage(
            np.ascontiguousarray(adjusted.rgb[sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0]),
        )
        inner_before = WorkingImage(np.ascontiguousarray(entry.before.rgb[sy0:sy1, sx0:sx1]))
        framed_after = inner_after.framed_roi(frame, (fx0, fy0, fx1, fy1), (sx0, sy0, sx1, sy1))
        if freq_sep_view == "composite" and abs(preset.adjustments.vignette_amount) > 1e-4:
            framed_after = WorkingImage(
                apply_vignette(
                    framed_after.rgb,
                    preset.adjustments,
                    full_size=framed_size,
                    origin=(fx0, fy0),
                )
            )
        framed_after_img = framed_after.to_image()
        framed_before_img = inner_before.framed_roi(
            frame, (fx0, fy0, fx1, fy1), (sx0, sy0, sx1, sy1),
        ).to_image()

        regions: list[PreviewFaceRegion] = []
        fw, fh = framed_size
        for face_index, region in enumerate(entry.face_summary.subject_regions):
            for framed in frame.regions([region]):
                regions.append(
                    PreviewFaceRegion(
                        face_index=face_index,
                        x=framed["x"] / fw,
                        y=framed["y"] / fh,
                        width=framed["width"] / fw,
                        height=framed["height"] / fh,
                    )
                )
        diagnostics = _build_face_diagnostics(regions, entry.base_face_metrics, preset)
        return PreviewRender(
            before=framed_before_img,
            after=framed_after_img,
            faces=entry.face_summary.faces_detected,
            face_regions=regions,
            bodies=entry.face_summary.bodies_detected,
            body_face_indices=entry.face_summary.body_face_indices,
            source_size=native_size,
            framed_size=framed_size,
            roi_box=roi_box,
            full_resolution_roi=True,
            face_diagnostics=diagnostics,
            portrait_mask=None,
            clothing_coverage=(
                _clothing_coverage(clothing_results[-1].clothing, frame)
                if clothing_results else None
            ),
            clothing_mask=None,
        )

    async def _render(
        self,
        provider: ComputeProvider,
        base: Image.Image,
        preset: PresetConfig,
        faces: FaceDetectionSummary,
        clothing_results: list[SemanticMatte] | None = None,
    ) -> tuple[Image.Image, list[LayerPlan]]:
        retouched, layers = await provider.retouch_portrait(base, preset, faces)
        graded = await provider.color_grade(retouched, preset)
        lut = self._selected_lut(preset)
        adjusted = apply_adjustments(
            graded,
            preset.adjustments,
            self.local_compute.subject_masker.matte,
            clothing_matte=self._clothing_matte(preset, clothing_results),
            depth_map=self.local_compute.depth_map,
            surface_normals=self.local_compute.surface_normals,
            vision_suite=self.local_compute.vision_suite,
            faces=self.local_compute.engine.restore_faces(
                np.asarray(graded.convert("RGB"), dtype=np.uint8), faces,
            )
            if (
                relight_is_active(preset.adjustments.relight)
                or face_restore_is_active(preset.adjustments.restore)
                or preset.adjustments.detail.sharpening > 0
                or preset.adjustments.detail.clarity > 0
            )
            else None,
            lut=lut,
        )
        if adjusted is not graded:
            layers = [
                *layers,
                LayerPlan(
                    name="Tone, Color & Detail",
                    kind="color_grade",
                    notes="Global and masked color adjustments with image detail controls",
                ),
            ]
        if abs(preset.adjustments.vignette_amount) > 1e-4:
            layers = [
                *layers,
                LayerPlan(
                    name="Post-Crop Vignette",
                    kind="color_grade",
                    opacity=round(abs(preset.adjustments.vignette_amount) / 100.0, 2),
                    notes=(
                        f"amount={preset.adjustments.vignette_amount:g}, "
                        f"midpoint={preset.adjustments.vignette_midpoint:g}, "
                        f"feather={preset.adjustments.vignette_feather:g}"
                    ),
                ),
            ]
        return adjusted, [*layers, *_semantic_layers(preset), *_local_layers(preset)]

    async def _render_precision(
        self,
        provider: ComputeProvider,
        base: WorkingImage,
        preset: PresetConfig,
        faces: FaceDetectionSummary,
        clothing_results: list[SemanticMatte] | None = None,
        mask_preview: MaskPreview | None = None,
        *,
        analyzed_faces: list[AnalyzedFace] | None = None,
        analyzed_bodies: list[Any] | None = None,
        subject_matte_fn: Callable[[RGBImage], NDArray[np.float32]] | None = None,
        clothing_matte_fn: Callable[[RGBImage], NDArray[np.float32]] | None = None,
        depth_map_fn: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
        surface_normals_fn: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
        source_sha256: str | None = None,
        capture_retouch_stage: list[WorkingImage] | None = None,
        capture_gray_canvas: list[RGBImage] | None = None,
        precomputed_subject_matte: NDArray[np.float32] | None = None,
        precomputed_clothing_matte: NDArray[np.float32] | None = None,
        session_tone_targets: Sequence[SessionToneTarget] | None = None,
        atmospheric_light: tuple[float, float, float] | None = None,
        apply_post_crop_vignette: bool = True,
    ) -> tuple[WorkingImage, list[LayerPlan]]:
        clothing_matte = clothing_matte_fn or self._clothing_matte(preset, clothing_results)
        raw_subject_matte = subject_matte_fn or self.local_compute.subject_masker.matte
        cached_matte_holder: list[NDArray[np.float32]] = (
            [precomputed_subject_matte] if precomputed_subject_matte is not None else []
        )

        def subject_matte(arr: RGBImage) -> NDArray[np.float32]:
            if cached_matte_holder and cached_matte_holder[0].shape == arr.shape[:2]:
                return cached_matte_holder[0]
            computed = raw_subject_matte(arr)
            cached_matte_holder[:] = [computed]
            return computed

        depth_map = depth_map_fn or self.local_compute.depth_map
        surface_normals = surface_normals_fn or self.local_compute.surface_normals
        lut = self._selected_lut(preset)
        effective_provider = (
            provider.local
            if isinstance(provider, HybridComputeProvider) and provider.is_local_fallback
            else provider
        )
        if isinstance(effective_provider, LocalComputeProvider):
            def _run_local_precision() -> tuple[WorkingImage, list[LayerPlan], bool]:
                # Run high-ISO tiled denoise/deblur BEFORE portrait skin/blemish retouching
                # so sensor grain never triggers false blemish detections or pollutes wrinkle maps.
                working_base = base
                pre_restored = False
                if restore_is_active(preset.adjustments.restore):
                    restored_rgb, _ = apply_ai_restore(
                        base.rgb,
                        preset.adjustments.restore,
                        vision_suite=effective_provider.vision_suite,
                        source_sha256=source_sha256,
                    )
                    working_base = WorkingImage(np.ascontiguousarray(restored_rgb, dtype=np.float32))
                    pre_restored = True

                resolved_precomputed_matte = precomputed_subject_matte
                outer_cfg = preset.adjustments.facial_details.outer_flyaway_removal
                if resolved_precomputed_matte is None and outer_cfg.enabled and outer_cfg.strength > 0:
                    resolved_precomputed_matte = subject_matte(np.asarray(working_base.to_image(), dtype=np.uint8))

                geom_outputs: dict[str, Any] = {}
                retouched, layers_local = effective_provider.retouch_precision(
                    working_base,
                    preset,
                    faces,
                    faces=analyzed_faces,
                    bodies=analyzed_bodies,
                    mask_preview=mask_preview,
                    capture_gray_canvas=capture_gray_canvas,
                    subject_matte=resolved_precomputed_matte,
                    clothing_matte=precomputed_clothing_matte,
                    session_tone_targets=session_tone_targets,
                    capture_geometry_outputs=geom_outputs,
                )
                if "warped_subject_matte" in geom_outputs:
                    cached_matte_holder[:] = [geom_outputs["warped_subject_matte"]]
                elif "displacement_patch" in geom_outputs and cached_matte_holder:
                    from portrait_craft.retouch.liquify import warp_mask_by_displacement

                    cached_matte_holder[:] = [
                        warp_mask_by_displacement(cached_matte_holder[0], geom_outputs["displacement_patch"])
                    ]

                if capture_retouch_stage is not None:
                    capture_retouch_stage.append(retouched)
                if preset.look == "vivid" and subject_matte_fn is not None:
                    from portrait_craft.retouch.look import apply_vivid_grade_float

                    pixels = retouched.to_image()
                    matte = subject_matte(np.asarray(pixels, dtype=np.uint8))
                    graded = WorkingImage(apply_vivid_grade_float(retouched.rgb, matte))
                else:
                    graded = effective_provider.color_grade_precision(retouched, preset)
                resolved_faces = geom_outputs.get("warped_faces", analyzed_faces)
                if resolved_faces is None and (
                    relight_is_active(preset.adjustments.relight)
                    or face_restore_is_active(preset.adjustments.restore)
                    or preset.adjustments.detail.sharpening > 0
                    or preset.adjustments.detail.clarity > 0
                ):
                    resolved_faces = effective_provider.engine.restore_faces(
                        np.asarray(working_base.to_image(), dtype=np.uint8), faces,
                    )
                adjusted_local = WorkingImage(
                    apply_adjustments_float(
                        graded.rgb,
                        preset.adjustments,
                        subject_matte,
                        clothing_matte=clothing_matte,
                        depth_map=depth_map,
                        surface_normals=surface_normals,
                        vision_suite=effective_provider.vision_suite,
                        faces=resolved_faces,
                        source_sha256=source_sha256,
                        lut=lut,
                        atmospheric_light=atmospheric_light,
                        apply_post_crop_vignette=apply_post_crop_vignette,
                        skip_restore=pre_restored,
                        parsed_by_face=geom_outputs.get("parsed_by_face"),
                    )
                )
                return adjusted_local, layers_local, (adjusted_local.rgb is not graded.rgb) or pre_restored

            adjusted, layers, adjustments_changed = await asyncio.to_thread(_run_local_precision)
        else:
            # Existing external providers consume 8-bit views. Retain every source
            # level unaffected by their returned edits rather than upconverting a
            # fully quantized 8-bit result and calling it a high-depth master.
            view = base.to_image()
            if session_tone_targets is not None:
                retouched, layers = await effective_provider.retouch_portrait(
                    view,
                    preset,
                    faces,
                    session_tone_targets=session_tone_targets,
                )
            else:
                retouched, layers = await effective_provider.retouch_portrait(view, preset, faces)
            if capture_retouch_stage is not None:
                capture_retouch_stage.append(base.apply_8bit_edit(view, retouched))
            graded_view = await effective_provider.color_grade(retouched, preset)
            resolved_faces = analyzed_faces
            if resolved_faces is None and (
                relight_is_active(preset.adjustments.relight)
                or face_restore_is_active(preset.adjustments.restore)
                or preset.adjustments.detail.sharpening > 0
                or preset.adjustments.detail.clarity > 0
            ):
                resolved_faces = self.local_compute.engine.restore_faces(
                    np.asarray(view, dtype=np.uint8), faces,
                )
            adjusted_view = apply_adjustments(
                graded_view,
                preset.adjustments,
                subject_matte,
                clothing_matte=clothing_matte,
                depth_map=depth_map,
                surface_normals=surface_normals,
                vision_suite=self.local_compute.vision_suite,
                faces=resolved_faces,
                source_sha256=source_sha256,
                lut=lut,
                atmospheric_light=atmospheric_light,
                apply_post_crop_vignette=apply_post_crop_vignette,
            )
            adjusted = base.apply_8bit_edit(view, adjusted_view)
            adjustments_changed = adjusted_view is not graded_view
        if adjustments_changed:
            layers = [
                *layers,
                LayerPlan(
                    name="Tone, Color & Detail",
                    kind="color_grade",
                    notes="Floating-point global and masked color/detail adjustments",
                ),
            ]
        if abs(preset.adjustments.vignette_amount) > 1e-4:
            layers = [
                *layers,
                LayerPlan(
                    name="Post-Crop Vignette",
                    kind="color_grade",
                    opacity=round(abs(preset.adjustments.vignette_amount) / 100.0, 2),
                    notes=(
                        f"amount={preset.adjustments.vignette_amount:g}, "
                        f"midpoint={preset.adjustments.vignette_midpoint:g}, "
                        f"feather={preset.adjustments.vignette_feather:g}"
                    ),
                ),
            ]
        return adjusted, [*layers, *_semantic_layers(preset), *_local_layers(preset)]

    async def sample_white_balance(
        self,
        path: str,
        preset: PresetConfig,
        point: tuple[float, float],
        *,
        space: Literal["source", "framed"] = "source",
    ) -> dict[str, Any]:
        """Sample a small patch at `point` and solve neutral (temperature, tint) offsets."""
        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        entry = await self._get_or_build_preview_entry(source)
        if space == "framed":
            frame = Frame.create(entry.before.size, preset.adjustments.framing)
            nx, ny = frame.framed_to_source_norm(point[0], point[1])
        else:
            nx = max(0.0, min(1.0, float(point[0])))
            ny = max(0.0, min(1.0, float(point[1])))

        w, h = entry.before.size
        px = round(nx * max(1, w - 1))
        py = round(ny * max(1, h - 1))
        radius = max(2, min(12, round(min(w, h) * 0.005)))
        x0, x1 = max(0, px - radius), min(w, px + radius + 1)
        y0, y1 = max(0, py - radius), min(h, py + radius + 1)

        if preset.look == "vivid":
            from portrait_craft.retouch.look import apply_vivid_grade_float

            matte = self.local_compute.subject_masker.matte(np.asarray(entry.view, dtype=np.uint8))
            graded_patch = apply_vivid_grade_float(
                entry.before.rgb[y0:y1, x0:x1], matte[y0:y1, x0:x1],
            )
        else:
            patch_img = WorkingImage(entry.before.rgb[y0:y1, x0:x1].copy())
            graded_patch = self.local_compute.color_grade_precision(patch_img, preset).rgb

        temp, tint = solve_white_balance_for_patch(graded_patch, preset.adjustments.color)
        med = np.median(graded_patch.reshape(-1, 3), axis=0)
        return {
            "temperature": temp,
            "tint": tint,
            "source_point": [round(nx, 4), round(ny, 4)],
            "sample_rgb": [round(float(v), 4) for v in med],
        }

    async def render_preset_thumbnails(
        self,
        path: str,
        preset_names: list[str] | None = None,
        *,
        max_edge: int = 180,
    ) -> tuple[Path, dict[str, str]]:
        """Render small real-photo preset previews with shared face/segmentation analysis & LRU caching."""
        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        if not 96 <= max_edge <= 256:
            raise ValueError("Preset thumbnail max_edge must be between 96 and 256 pixels.")

        target_names = preset_names if preset_names else [p.name for p in core_list_presets()]
        presets_to_render = [get_preset(name) for name in target_names]

        stat = source.stat()
        cache_key = (str(source), stat.st_mtime_ns, stat.st_size, max_edge, tuple(target_names))
        with self._preview_cache_lock:
            cached = self._preset_thumb_cache.get(cache_key)
            if cached is not None:
                self._preset_thumb_cache.move_to_end(cache_key)
                return source, dict(cached)

        # Reuse cached 1440px preview when available; otherwise decode once at compact size.
        preview_key = (str(source), stat.st_mtime_ns, stat.st_size)
        with self._preview_cache_lock:
            cached_preview = self._preview_cache.get(preview_key)
        if cached_preview is not None:
            thumb_working = cached_preview.before.resized(max_edge)
            ref_size = cached_preview.before.size
            ref_faces = cached_preview.analyzed_faces
            ref_subject = cached_preview.subject_matte
        else:
            with TemporaryDirectory(prefix="portrait-craft-preset-thumb-") as directory:
                working_path, _ = await self._stage_raw_decode(source, Path(directory))
                decoded = read_working_srgb(working_path)
            det_working = decoded.resized(512)
            det_arr = np.asarray(det_working.to_image(), dtype=np.uint8)
            ref_size = det_working.size
            ref_faces = self.local_compute.engine.analyze(det_arr)
            ref_subject = None
            thumb_working = decoded.resized(max_edge)

        tw, th = thumb_working.size
        thumb_view = thumb_working.to_image()
        thumb_arr = np.asarray(thumb_view, dtype=np.uint8)
        sx = tw / max(1, ref_size[0])
        sy = th / max(1, ref_size[1])

        scaled_faces: list[AnalyzedFace] = []
        for face in ref_faces:
            fx0, fy0, fx1, fy1 = face.bounds
            scaled_mask = cv2.resize(face.skin_mask, (tw, th), interpolation=cv2.INTER_AREA)
            scaled_faces.append(
                AnalyzedFace(
                    landmarks=face.landmarks * np.array([sx, sy], dtype=np.float32),
                    skin_mask=scaled_mask,
                    bounds=(
                        max(0, min(tw - 1, round(fx0 * sx))),
                        max(0, min(th - 1, round(fy0 * sy))),
                        max(1, min(tw, round(fx1 * sx))),
                        max(1, min(th, round(fy1 * sy))),
                    ),
                )
            )

        thumb_bodies = (
            self.local_compute.engine.analyze_bodies(thumb_arr)
            if self.local_compute.body_pose_available
            else []
        )
        face_summary = self.local_compute.engine.summarize(
            scaled_faces, thumb_arr.shape, provider=self.local_compute.name, bodies=thumb_bodies,
        )
        if ref_subject is not None:
            thumb_subject = cv2.resize(ref_subject, (tw, th), interpolation=cv2.INTER_AREA)
        else:
            thumb_subject = self.local_compute.subject_masker.matte(thumb_arr)
        thumb_clothing = (
            self.local_compute.clothing_segmenter.matte(thumb_arr, include_body_skin=True)
            if self.local_compute.clothing_segmenter.available
            else None
        )

        def _render_all() -> dict[str, str]:
            out: dict[str, str] = {}
            bg_luma = estimate_background_luma(thumb_arr) if scaled_faces else 0.0
            for preset_cfg in presets_to_render:
                # Render without geometry warps for fast thumbnail generation while faithfully keeping tone, whitening & look.
                if preset_cfg.strengths.neutral_gray or preset_cfg.strengths.body_skin_tone:
                    rendered, _ = self.local_compute.retouch_precision(
                        WorkingImage(thumb_working.rgb.copy()),
                        preset_cfg,
                        face_summary,
                        faces=scaled_faces,
                        source_view=thumb_view,
                        background_luma_override=bg_luma,
                        bodies=thumb_bodies,
                        body_skin_override=thumb_clothing.body_skin if thumb_clothing else None,
                        subject_matte=thumb_subject,
                        clothing_matte=thumb_clothing.clothing if thumb_clothing else None,
                    )
                else:
                    eng_res = self.local_compute.engine.retouch(
                        thumb_view,
                        preset_cfg,
                        face_summary,
                        faces=scaled_faces,
                        bodies=thumb_bodies,
                        background_luma_override=bg_luma,
                        subject_matte=thumb_subject,
                        clothing_matte=thumb_clothing.clothing if thumb_clothing else None,
                    )
                    rendered = WorkingImage(thumb_working.rgb.copy()).apply_8bit_edit(thumb_view, eng_res.image)
                if preset_cfg.look == "vivid":
                    from portrait_craft.retouch.look import apply_vivid_grade_float

                    graded = WorkingImage(apply_vivid_grade_float(rendered.rgb, thumb_subject))
                else:
                    graded = self.local_compute.color_grade_precision(rendered, preset_cfg)
                adjusted = WorkingImage(
                    apply_adjustments_float(
                        graded.rgb,
                        preset_cfg.adjustments,
                        lambda _img: thumb_subject,
                        clothing_matte=(
                            (lambda _img: thumb_clothing.clothing)
                            if thumb_clothing is not None
                            else None
                        ),
                        faces=scaled_faces,
                        lut=self._selected_lut(preset_cfg),
                    )
                )
                buf = BytesIO()
                adjusted.to_image().save(buf, format="JPEG", quality=82, icc_profile=SRGB_ICC)
                out[preset_cfg.name] = "data:image/jpeg;base64," + b64encode(buf.getvalue()).decode("ascii")
            return out

        import asyncio

        thumbnails = await asyncio.to_thread(_render_all)
        with self._preview_cache_lock:
            self._preset_thumb_cache[cache_key] = thumbnails
            self._preset_thumb_cache.move_to_end(cache_key)
            while len(self._preset_thumb_cache) > 16:
                self._preset_thumb_cache.popitem(last=False)
        return source, thumbnails

    async def inspect_session_identities(
        self,
        paths: list[str],
        *,
        similarity_threshold: float = 0.72,
    ) -> dict[str, Any]:
        """Cluster faces across a list of local portrait paths without mutating originals."""
        resolved_pairs: list[tuple[str, Path]] = []
        for raw in paths:
            resolved = self.path_guard.validate_readable_path(raw, must_exist=True, expect_dir=False)
            if resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image format: {resolved.suffix}")
            resolved_pairs.append((raw, resolved))

        photo_inputs = []
        photo_regions: dict[str, list[PreviewFaceRegion]] = {}
        for _raw, resolved in resolved_pairs:
            entry = await self._get_or_build_preview_entry(resolved)
            arr = np.asarray(entry.view, dtype=np.uint8)
            vw, vh = entry.view.size
            photo_inputs.append(extract_photo_identities(str(resolved), arr, entry.analyzed_faces))
            regions: list[PreviewFaceRegion] = []
            for face_index, region in enumerate(entry.face_summary.subject_regions):
                regions.append(
                    PreviewFaceRegion(
                        face_index=face_index,
                        x=region["x"] / max(1, vw),
                        y=region["y"] / max(1, vh),
                        width=region["width"] / max(1, vw),
                        height=region["height"] / max(1, vh),
                    )
                )
            photo_regions[str(resolved)] = regions

        clustered = cluster_session_identities(photo_inputs, similarity_threshold=similarity_threshold)
        photos_payload: list[dict[str, Any]] = []
        for raw, resolved in resolved_pairs:
            key = str(resolved)
            regions = photo_regions.get(key, [])
            items = clustered.assignments.get(key, [])
            faces_payload = []
            for item in items:
                box = regions[item.face_index].model_dump(mode="json") if item.face_index < len(regions) else None
                faces_payload.append(
                    {
                        "face_index": item.face_index,
                        "person_id": item.person_id,
                        "person_label": item.person_label,
                        "similarity": item.similarity,
                        "l_med": round(item.skin_metrics.l_med, 2),
                        "ita_deg": round(item.skin_metrics.ita_deg, 2),
                        "box": box,
                    }
                )
            photos_payload.append({"input_path": raw, "path": key, "faces": faces_payload})

        clusters_payload = [
            {
                "person_id": c.person_id,
                "person_label": c.person_label,
                "occurrences": c.occurrences,
                "target_l_med": c.target_l_med,
                "target_a_med": c.target_a_med,
                "target_b_med": c.target_b_med,
                "target_ita_deg": c.target_ita_deg,
            }
            for c in clustered.clusters
        ]
        return {"photos": photos_payload, "clusters": clusters_payload}

    async def process_image(
        self,
        source_path: Path,
        output_dir: Path,
        preset: PresetConfig,
        compute_mode: ComputeMode,
        color_match: PreparedColorMatch | None = None,
        *,
        session_tone_targets: Sequence[SessionToneTarget] | None = None,
        output_stem_override: str | None = None,
    ) -> ImageTaskResult:
        """Process one portrait image safely without altering the original file."""
        started = time.perf_counter()
        provider = self.compute_registry.get(compute_mode)
        corrections = preset.adjustments.mask_corrections
        if not isinstance(provider, LocalComputeProvider) and (
            corrections.skin or corrections.hairline or corrections.protect
        ):
            raise ValueError("Portrait mask corrections require Local compute.")
        validated_logo = validate_watermark_settings(preset.watermark, self.path_guard)
        warnings: list[str] = []

        work_dir = output_dir / "_work"
        exports_dir = output_dir / "exports"
        psd_dir = output_dir / "psd"
        proofs_dir = output_dir / "proofs"
        for directory in (work_dir, exports_dir):
            directory.mkdir(parents=True, exist_ok=True)

        # Stage 1: RAW decode (when applicable)
        working_path, intermediate_tiff = await self._stage_raw_decode(source_path, work_dir)

        # Stage 2: Load working pixels once and reuse analyzed faces across inspection + retouch
        base_image = read_working_srgb(working_path)
        effective_provider = (
            provider.local
            if isinstance(provider, HybridComputeProvider) and provider.is_local_fallback
            else provider
        )
        analyzed_faces: list[AnalyzedFace] | None = None
        analyzed_bodies: list[Any] | None = None
        if isinstance(effective_provider, LocalComputeProvider):
            def _inspect_local() -> tuple[list[AnalyzedFace], list[Any], FaceDetectionSummary]:
                base_u8 = np.asarray(base_image.to_image(), dtype=np.uint8)
                f_list = effective_provider.engine.analyze(base_u8)
                b_list = (
                    effective_provider.engine.analyze_bodies(base_u8)
                    if effective_provider.body_pose_available
                    else []
                )
                summary = effective_provider.engine.summarize(
                    f_list,
                    base_u8.shape,
                    provider=effective_provider.name,
                    bodies=b_list,
                )
                return f_list, b_list, summary

            analyzed_faces, analyzed_bodies, face_summary = await asyncio.to_thread(_inspect_local)
        else:
            face_summary = await self._stage_face_inspect(provider, working_path)
        if face_summary.faces_detected == 0:
            warnings.append("No face detected; skin, facial detail, and local lighting stages skipped")

        # Stage 3 & 4: Retouch + Color Grade via selected ComputeProvider

        clothing_results = [] if preset.adjustments.clothing != ColorAdjustments() else None
        retouch_stage_holder: list[WorkingImage] = []
        gray_canvas_holder: list[RGBImage] = []
        want_psd = preset.create_psd and self.photocraft.discover_cli() is not None
        aligned_session_targets = remap_session_tone_targets(
            session_tone_targets,
            face_summary.subject_regions,
            base_image.size,
        )
        export_airlight = (
            estimate_atmospheric_light(base_image.rgb)
            if abs(preset.adjustments.dehaze) > 1e-4
            else None
        )
        graded_image, layers = await self._render_precision(
            provider,
            base_image,
            preset,
            face_summary,
            clothing_results,
            analyzed_faces=analyzed_faces,
            analyzed_bodies=analyzed_bodies,
            capture_retouch_stage=retouch_stage_holder if want_psd else None,
            capture_gray_canvas=gray_canvas_holder if want_psd else None,
            session_tone_targets=aligned_session_targets,
            atmospheric_light=export_airlight,
            apply_post_crop_vignette=False,
        )
        for layer in layers:
            if layer.kind == "body_skin_tone" and not layer.visible:
                warnings.append(f"Body skin tone match skipped: {layer.notes}")
        if color_match is not None and color_match.settings.strength > 0:
            skin_mask = None
            subject_mask = None
            base_view = base_image.to_image()
            if color_match.settings.protect_skin:
                skin_mask = self.local_compute.skin_mask(base_view, face_summary)
                if face_summary.faces_detected == 0:
                    warnings.append("No face detected; reference color match applied without skin protection")
            if color_match.settings.region_match:
                subject_mask = self.local_compute.subject_masker.matte(
                    np.asarray(base_view, dtype=np.uint8)
                )
            graded_view = graded_image.to_image()
            matched_view = color_match.apply(
                graded_view,
                skin_mask=skin_mask,
                subject_mask=subject_mask,
            )
            graded_image = graded_image.apply_8bit_edit(graded_view, matched_view)
            layers.append(
                LayerPlan(
                    name="Reference Color Match",
                    kind="color_grade",
                    opacity=color_match.settings.strength,
                    notes=(
                        f"{color_match.settings.method} LAB transfer"
                        + (" (region-aware)" if color_match.settings.region_match else "")
                        + f" from {color_match.settings.reference_path}"
                    ),
                )
            )
        if preset.adjustments.repairs:
            graded_image = WorkingImage(
                apply_repairs(
                    graded_image.rgb,
                    preset.adjustments.repairs,
                    inpainter=self.local_compute.inpainter,
                )
            )
            layers.append(LayerPlan(
                name="Manual Healing & Clone",
                kind="retouch_detail",
                notes=f"{len(preset.adjustments.repairs)} source-space repair strokes",
            ))
        freq_sep_result: FrequencySeparationResult | None = None
        fs_settings = preset.adjustments.frequency_separation
        if freq_sep_has_strokes(fs_settings):
            freq_sep_result = apply_frequency_separation(
                graded_image.rgb,
                fs_settings,
                solo_view="composite",
                full_size=base_image.size,
                origin=(0, 0),
            )
            graded_image = WorkingImage(freq_sep_result.image)
            layers.append(
                LayerPlan(
                    name="Frequency Separation - Low (光影层)",
                    kind="frequency_separation",
                    blend_mode="Normal",
                    opacity=1.0,
                    visible=True,
                    notes=(
                        f"{fs_settings.method} split (r={resolve_split_radius_px(fs_settings, base_image.size):.1f}px), "
                        f"{len(fs_settings.low_strokes)} low-frequency strokes"
                    ),
                )
            )
            layers.append(
                LayerPlan(
                    name="Frequency Separation - High (纹理层)",
                    kind="frequency_separation",
                    blend_mode="Linear Light",
                    opacity=1.0,
                    visible=True,
                    notes=(
                        f"50%-gray Linear Light texture layer, "
                        f"{len(fs_settings.high_strokes)} high-frequency strokes"
                    ),
                )
            )
        frame = Frame.create(base_image.size, preset.adjustments.framing)
        if clothing_results is not None and (
            not clothing_results
            or _clothing_coverage(clothing_results[-1].clothing, frame) < 0.001
        ):
            warnings.append("No reliable clothing region detected; clothing adjustments may have no visible effect")
        framed_export = graded_image.framed(frame)
        if abs(preset.adjustments.vignette_amount) > 1e-4:
            framed_export = WorkingImage(
                apply_vignette(
                    framed_export.rgb,
                    preset.adjustments,
                    full_size=framed_export.size,
                    origin=(0, 0),
                )
            )
        export_image = framed_export.resized(preset.export_max_edge)
        if preset.watermark.enabled:
            export_image = apply_watermark(
                export_image,
                preset.watermark,
                logo_path=validated_logo,
            )

        # Stage 5: Export, Before/After Proof, and PhotoCraft Layered PSD assembly
        stem = output_stem_override or source_path.stem
        ext = preset.export_format.lower()
        if ext == "jpg" and preset.export_bit_depth != 8:
            raise ValueError("JPEG supports only 8-bit export; select 16-bit PNG or TIFF instead.")
        export_path = self.path_guard.assert_target_not_source(
            exports_dir / f"{stem}.{ext}",
            [source_path],
        )
        source_exif = extract_source_exif(source_path) if preset.preserve_exif else None
        save_working_image(
            export_image,
            export_path,
            export_format=ext,
            bit_depth=preset.export_bit_depth,
            quality=preset.export_quality,
            compression=preset.tiff_compression,
            export_color_space=preset.export_color_space,
            exif_bytes=source_exif,
        )

        proof_path: Path | None = None
        detail_proof_path: Path | None = None
        if preset.create_proof:
            proofs_dir.mkdir(parents=True, exist_ok=True)
            proof_path = self.path_guard.assert_target_not_source(
                proofs_dir / f"{stem}_proof.jpg",
                [source_path],
            )
            framed_before = base_image.framed(frame).to_image()
            framed_export_view = framed_export.to_image()
            proof_img = build_before_after_proof(framed_before, framed_export_view)
            proof_img.save(proof_path, format="JPEG", quality=92, icc_profile=SRGB_ICC)

            proof_summary = face_summary.model_copy(
                update={"subject_regions": frame.regions(face_summary.subject_regions)},
            )
            detail_proof = build_facial_detail_proof(framed_before, framed_export_view, proof_summary)
            if detail_proof is not None:
                detail_proof_path = self.path_guard.assert_target_not_source(
                    proofs_dir / f"{stem}_face_100.jpg",
                    [source_path],
                )
                detail_proof.save(detail_proof_path, format="JPEG", quality=95, icc_profile=SRGB_ICC)
            else:
                warnings.append("No detected face inside the export framing; skipped 100% facial comparison")

        psd_path: Path | None = None
        if preset.create_psd:
            psd_dir.mkdir(parents=True, exist_ok=True)
            candidate_psd = self.path_guard.assert_target_not_source(
                psd_dir / f"{stem}.psd",
                [source_path],
            )
            if self.photocraft.discover_cli() is not None:
                base_png = work_dir / f"{stem}_base.png"
                retouch_png = work_dir / f"{stem}_retouch.png"
                base_image.framed(frame).to_image().save(base_png, format="PNG", icc_profile=SRGB_ICC)
                framed_export.to_image().save(retouch_png, format="PNG", icc_profile=SRGB_ICC)
                stage_artifacts: list[PsdLayerArtifact] = []
                retouch_framed_img: Image.Image | None = None
                final_framed_img = framed_export.to_image()
                if retouch_stage_holder:
                    retouch_stage_png = work_dir / f"{stem}_retouch_stage.png"
                    retouch_framed_img = retouch_stage_holder[0].framed(frame).to_image()
                    retouch_framed_img.save(
                        retouch_stage_png, format="PNG", icc_profile=SRGB_ICC,
                    )
                    stage_artifacts.append(
                        PsdLayerArtifact(
                            path=retouch_stage_png,
                            name="Portrait Retouch & Skin",
                            blend_mode="Normal",
                            opacity=1.0,
                            visible=True,
                        )
                    )
                if freq_sep_result is not None:
                    fs_low_png = work_dir / f"{stem}_freq_sep_low.png"
                    fs_high_png = work_dir / f"{stem}_freq_sep_high.png"
                    frame.apply(Image.fromarray(freq_sep_result.psd_low_u8(), mode="RGB")).save(
                        fs_low_png, format="PNG", icc_profile=SRGB_ICC,
                    )
                    frame.apply(Image.fromarray(freq_sep_result.psd_high_u8(), mode="RGB")).save(
                        fs_high_png, format="PNG", icc_profile=SRGB_ICC,
                    )
                    stage_artifacts.append(
                        PsdLayerArtifact(
                            path=fs_low_png,
                            name="Frequency Separation - Low (光影层)",
                            blend_mode="Normal",
                            opacity=1.0,
                            visible=True,
                        )
                    )
                    stage_artifacts.append(
                        PsdLayerArtifact(
                            path=fs_high_png,
                            name="Frequency Separation - High (纹理层)",
                            blend_mode="LinearLight",
                            opacity=1.0,
                            visible=True,
                        )
                    )
                    # Low + High LinearLight already composes the exact final finish; keep a hidden
                    # flattened snapshot on top instead of an opaque layer that blocks editing underneath.
                    stage_artifacts.append(
                        PsdLayerArtifact(
                            path=retouch_png,
                            name=f"Final Reference Snapshot ({preset.display_name})",
                            blend_mode="Normal",
                            opacity=1.0,
                            visible=False,
                        )
                    )
                else:
                    grade_changed = (
                        retouch_framed_img is None
                        or not np.array_equal(
                            np.asarray(retouch_framed_img, dtype=np.uint8),
                            np.asarray(final_framed_img, dtype=np.uint8),
                        )
                    )
                    if grade_changed:
                        stage_artifacts.append(
                            PsdLayerArtifact(
                                path=retouch_png,
                                name=f"Color Grade & Final ({preset.display_name})",
                                blend_mode="Normal",
                                opacity=1.0,
                                visible=True,
                            )
                        )
                # Place the non-destructive Neutral Gray Soft Light layer AT THE VERY TOP so
                # retouchers can toggle/paint dodge & burn in Photoshop without an opaque layer hiding it.
                if gray_canvas_holder:
                    gray_png = work_dir / f"{stem}_neutral_gray.png"
                    frame.apply(Image.fromarray(gray_canvas_holder[0], mode="RGB")).save(
                        gray_png, format="PNG", icc_profile=SRGB_ICC,
                    )
                    stage_artifacts.append(
                        PsdLayerArtifact(
                            path=gray_png,
                            name="Neutral Gray Dodge & Burn (Soft Light)",
                            blend_mode="SoftLight",
                            opacity=1.0,
                            visible=False,
                        )
                    )
                temp_pngs: list[Path] = [base_png, retouch_png]
                for artifact in stage_artifacts:
                    if artifact.path not in temp_pngs:
                        temp_pngs.append(artifact.path)
                try:
                    await self.photocraft.assemble_layered_psd(
                        base_image_path=base_png,
                        retouched_image_path=retouch_png,
                        output_psd_path=candidate_psd,
                        layer_plans=layers,
                        extra_layers=stage_artifacts,
                    )
                    psd_path = candidate_psd
                finally:
                    for tmp_png in temp_pngs:
                        with contextlib.suppress(OSError):
                            tmp_png.unlink(missing_ok=True)
            else:
                warnings.append("photocraft-cli not found; skipped layered PSD assembly")

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return ImageTaskResult(
            source_path=str(source_path),
            status="succeeded",
            output_export_path=str(export_path),
            output_psd_path=str(psd_path) if psd_path else None,
            output_proof_path=str(proof_path) if proof_path else None,
            output_detail_proof_path=str(detail_proof_path) if detail_proof_path else None,
            intermediate_tiff_path=str(intermediate_tiff) if intermediate_tiff else None,
            compute_provider=provider.name,
            color_match_method=color_match.settings.method if color_match else None,
            layers=layers,
            face_summary=face_summary,
            warnings=warnings,
            duration_ms=elapsed_ms,
        )

    async def _stage_raw_decode(
        self,
        source_path: Path,
        work_dir: Path,
    ) -> tuple[Path, Path | None]:
        if source_path.suffix.lower() not in SUPPORTED_RAW_EXTENSIONS:
            return source_path, None

        xmp_candidate = source_path.with_suffix(f"{source_path.suffix}.xmp")
        if not xmp_candidate.exists():
            alt_xmp = source_path.with_suffix(".xmp")
            xmp_candidate = alt_xmp if alt_xmp.exists() else None
        else:
            xmp_candidate = xmp_candidate

        target_tiff = work_dir / f"{source_path.stem}_raw.tif"
        developed = await self.darktable.develop_to_tiff(
            source_path,
            target_tiff,
            xmp_path=xmp_candidate,
        )
        return developed, developed

    async def _stage_face_inspect(
        self,
        provider: ComputeProvider,
        working_path: Path,
    ) -> FaceDetectionSummary:
        return await provider.inspect_faces(working_path)
