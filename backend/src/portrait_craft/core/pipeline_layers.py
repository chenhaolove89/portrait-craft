"""Local layer assembly, post-grade manual edits, framing regions, and session identity sync."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from portrait_craft.core.edit_settings import FreqSepSoloView
from portrait_craft.core.framing import Frame
from portrait_craft.core.inspect import SUPPORTED_IMAGE_EXTENSIONS
from portrait_craft.core.models import LayerPlan, PresetConfig, PreviewFaceRegion
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.preview_cache import (
    build_session_identities_response,
    extract_session_photo,
)
from portrait_craft.core.proofs import _local_layers, _local_preview_mask, _semantic_layers
from portrait_craft.retouch.freq_sep import (
    FrequencySeparationResult,
    apply_frequency_separation,
    freq_sep_has_strokes,
    resolve_split_radius_px,
)
from portrait_craft.retouch.manual_repair import apply_repairs
from portrait_craft.retouch.semantic_masks import SemanticMaskContext

if TYPE_CHECKING:
    from portrait_craft.core.pipeline import RetouchPipeline


def build_framed_face_regions(
    subject_regions: Sequence[dict[str, int]],
    frame: Frame,
    framed_size: tuple[int, int],
) -> list[PreviewFaceRegion]:
    """Project source-space face regions into normalized framed coordinates."""
    fw, fh = max(1, framed_size[0]), max(1, framed_size[1])
    regions: list[PreviewFaceRegion] = []
    for face_index, region in enumerate(subject_regions):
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
    return regions


def append_adjustment_layer_plans(
    layers: list[LayerPlan],
    preset: PresetConfig,
    *,
    adjustments_changed: bool,
    detail_notes: str,
) -> list[LayerPlan]:
    """Append darkroom adjustment, post-crop vignette, semantic, and local layer plans."""
    result = list(layers)
    if adjustments_changed:
        result.append(
            LayerPlan(
                name="Tone, Color & Detail",
                kind="color_grade",
                notes=detail_notes,
            )
        )
    if abs(preset.adjustments.vignette_amount) > 1e-4:
        result.append(
            LayerPlan(
                name="Post-Crop Vignette",
                kind="color_grade",
                opacity=round(abs(preset.adjustments.vignette_amount) / 100.0, 2),
                notes=(
                    f"amount={preset.adjustments.vignette_amount:g}, "
                    f"midpoint={preset.adjustments.vignette_midpoint:g}, "
                    f"feather={preset.adjustments.vignette_feather:g}"
                ),
            )
        )
    return [*result, *_semantic_layers(preset), *_local_layers(preset)]


def apply_post_grade_manual_edits(
    edited: WorkingImage,
    preset: PresetConfig,
    *,
    full_size: tuple[int, int],
    freq_sep_view: FreqSepSoloView = "composite",
    record_layers: bool = False,
    inpainter: Any = None,
) -> tuple[WorkingImage, FrequencySeparationResult | None, list[LayerPlan]]:
    """Apply source-space manual healing/clone and frequency separation after grading."""
    extra_layers: list[LayerPlan] = []
    if record_layers and preset.adjustments.cleanup_id:
        extra_layers.append(LayerPlan(
            name="AI Local Cleanup", kind="retouch_detail", notes="Source-bound masked removal before grading",
        ))
    if preset.adjustments.repairs:
        edited = WorkingImage(
            apply_repairs(
                edited.rgb,
                preset.adjustments.repairs,
                inpainter=inpainter,
            )
        )
        if record_layers:
            extra_layers.append(
                LayerPlan(
                    name="Manual Healing & Clone",
                    kind="retouch_detail",
                    notes=f"{len(preset.adjustments.repairs)} source-space repair strokes",
                )
            )

    freq_sep_result: FrequencySeparationResult | None = None
    fs_settings = preset.adjustments.frequency_separation
    if freq_sep_has_strokes(fs_settings) or freq_sep_view != "composite":
        freq_sep_result = apply_frequency_separation(
            edited.rgb,
            fs_settings,
            solo_view=freq_sep_view,
            full_size=full_size,
            origin=(0, 0),
        )
        edited = WorkingImage(freq_sep_result.image)
        if record_layers and freq_sep_has_strokes(fs_settings):
            extra_layers.append(
                LayerPlan(
                    name="Frequency Separation - Low (光影层)",
                    kind="frequency_separation",
                    blend_mode="Normal",
                    opacity=1.0,
                    visible=True,
                    notes=(
                        f"{fs_settings.method} split (r={resolve_split_radius_px(fs_settings, full_size):.1f}px), "
                        f"{len(fs_settings.low_strokes)} low-frequency strokes"
                    ),
                )
            )
            extra_layers.append(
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
    return edited, freq_sep_result, extra_layers


async def predict_interactive_mask_overlay(
    pipeline: RetouchPipeline,
    input_path: str,
    *,
    points: Sequence[tuple[float, float]],
    labels: Sequence[int],
    box: Sequence[float] | None,
    framing: Any = None,
    invert: bool = False,
    feather: float = 0.0,
    semantic_mask_key: str | None = None,
    cleanup_id: str | None = None,
    opacity: float = 1.0,
) -> tuple[Image.Image, float, str, tuple[int, int], float]:
    """Run SAM 2.1 (`interactive_seg`) or edge-guided interactive mask prediction for instant UI preview."""
    from portrait_craft.core.edit_settings import Framing
    from portrait_craft.retouch.local_masks import resolve_local_feather_sigma, sample_mask_window

    resolved = pipeline.path_guard.validate_readable_path(
        input_path,
        must_exist=True,
        expect_dir=False,
    )
    if resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {resolved.suffix}")

    current_frame = framing if isinstance(framing, Framing) else Framing()
    geometry = None
    if semantic_mask_key is None:
        entry = await pipeline._get_or_build_preview_entry(resolved, cleanup_id)
    else:
        # A point belongs to the displayed fit preview. Never reinterpret it
        # on the unwarped original or on a later edit after a cache miss.
        preview = pipeline._cached_mask_preview(resolved, cleanup_id, current_frame, semantic_mask_key)
        if preview is None:
            raise ValueError("Interactive mask preview has expired.")
        entry, geometry = preview
    restored = geometry.restored_source if geometry is not None else None
    view_arr = restored if restored is not None else np.asarray(entry.view, dtype=np.uint8)
    canvas_size = entry.view.size
    ctx = SemanticMaskContext(
        full_size=canvas_size,
        origin=(0, 0),
        full_source_u8=view_arr,
        face_displacement=geometry.displacement if geometry is not None else None,
        vision_suite=pipeline.local_compute.vision_suite,
        source_sha256=entry.source_sha256 if restored is None else None,
    )
    mask, model_id, iou_score = await asyncio.to_thread(ctx.predict_interactive_full, points, labels, box)
    # The source, cache epoch or liquify strokes can change during inference.
    # A tone-only edit with the same geometry remains valid.
    if semantic_mask_key is not None:
        current = pipeline._cached_mask_preview(resolved, cleanup_id, current_frame, semantic_mask_key)
        if current is None or current[0] is not entry:
            raise ValueError("Interactive mask preview has changed.")
    work = sample_mask_window(mask, canvas_size, (0, 0), resolve_local_feather_sigma(feather, canvas_size))
    if invert:
        np.subtract(1.0, work, out=work)
    work *= np.float32(opacity)
    np.clip(work, 0.0, 1.0, out=work)
    coverage = round(float((work >= 0.35).mean()), 4) if work.size > 0 else 0.0
    frame = Frame.create(canvas_size, current_frame)
    overlay = _local_preview_mask(work, frame)
    return overlay, round(float(np.clip(iou_score, 0.0, 1.0)), 4), model_id, entry.native_size, coverage


async def inspect_session_identities_for_paths(
    pipeline: RetouchPipeline,
    paths: list[str],
    *,
    similarity_threshold: float = 0.72,
) -> dict[str, Any]:
    """Cluster faces across a list of local portrait paths without mutating originals."""
    resolved_paths = []
    for raw in paths:
        resolved = pipeline.path_guard.validate_readable_path(
            raw,
            must_exist=True,
            expect_dir=False,
        )
        if resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {resolved.suffix}")
        resolved_paths.append((raw, resolved))

    from portrait_craft.retouch.identity import VisionSuiteFaceEmbedder

    embedder = VisionSuiteFaceEmbedder(pipeline.local_compute.vision_suite)
    photos = []
    for raw, resolved in resolved_paths:
        entry = await pipeline._get_or_build_preview_entry(resolved)
        photos.append(await asyncio.to_thread(extract_session_photo, raw, str(resolved), entry, embedder))
        del entry
    return await asyncio.to_thread(
        build_session_identities_response, photos, similarity_threshold=similarity_threshold,
    )
