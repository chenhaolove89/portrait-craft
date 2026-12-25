"""Local layer assembly, post-grade manual edits, framing regions, and session identity sync."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.edit_settings import FreqSepSoloView
from portrait_craft.core.framing import Frame
from portrait_craft.core.inspect import SUPPORTED_IMAGE_EXTENSIONS
from portrait_craft.core.models import LayerPlan, PresetConfig, PreviewFaceRegion
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.preview_cache import (
    _PreviewCacheEntry,
    build_session_identities_response,
)
from portrait_craft.core.proofs import _local_layers, _local_preview_mask, _semantic_layers
from portrait_craft.retouch.clothing import SemanticMatte
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.freq_sep import (
    FrequencySeparationResult,
    apply_frequency_separation,
    freq_sep_has_strokes,
    resolve_split_radius_px,
)
from portrait_craft.retouch.local_masks import (
    local_layers_need_semantic_context,
    local_layers_need_subject_matte,
    rasterize_local_mask,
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


def render_local_mask_preview_overlay(
    preset: PresetConfig,
    local_mask_layer_id: str | None,
    *,
    canvas_size: tuple[int, int],
    frame: Frame,
    edited_rgb: NDArray[np.float32],
    view_arr: RGBImage,
    subject_matte_fn: Callable[[RGBImage], NDArray[np.float32]],
    semantic_matte_fn: Callable[[RGBImage], SemanticMatte | None] | None = None,
    depth_map_fn: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    faces: Sequence[AnalyzedFace] | None = None,
    vision_suite: Any = None,
    source_sha256: str | None = None,
    subject_matte_override: NDArray[np.float32] | None = None,
) -> Image.Image | None:
    """Rasterize and frame a single local-adjustment mask overlay for canvas inspection."""
    if not local_mask_layer_id:
        return None
    target_layer = next(
        (item for item in preset.adjustments.local_adjustments if item.id == local_mask_layer_id),
        None,
    )
    if target_layer is None:
        return None
    needs_subj = local_layers_need_subject_matte([target_layer], preview_layer_id=target_layer.id)
    if needs_subj:
        if (
            subject_matte_override is not None
            and subject_matte_override.shape == (canvas_size[1], canvas_size[0])
        ):
            layer_subj: NDArray[np.float32] | None = subject_matte_override
        else:
            layer_subj = subject_matte_fn(view_arr)
    else:
        layer_subj = None
    semantic_ctx: SemanticMaskContext | None = None
    if local_layers_need_semantic_context([target_layer], preview_layer_id=target_layer.id):
        semantic_ctx = SemanticMaskContext(
            full_size=canvas_size,
            origin=(0, 0),
            full_source_u8=view_arr,
            subject_matte_full=layer_subj,
            subject_matte_crop=layer_subj,
            clothing_matte_fn=semantic_matte_fn,
            depth_map_fn=depth_map_fn,
            faces=faces,
            vision_suite=vision_suite,
            source_sha256=source_sha256,
        )
    raw_local_mask = rasterize_local_mask(
        target_layer,
        canvas_size,
        subject_matte=layer_subj,
        source_rgb=edited_rgb,
        semantic_ctx=semantic_ctx,
    )
    return _local_preview_mask(raw_local_mask, frame)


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
) -> tuple[Image.Image, float, str, tuple[int, int], float]:
    """Run SAM 2.1 (`interactive_seg`) or edge-guided interactive mask prediction for instant UI preview."""
    import cv2

    from portrait_craft.core.edit_settings import Framing
    from portrait_craft.retouch.local_masks import resolve_local_feather_sigma

    resolved = pipeline.path_guard.validate_readable_path(
        input_path,
        must_exist=True,
        expect_dir=False,
    )
    if resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {resolved.suffix}")

    entry = await pipeline._get_or_build_preview_entry(resolved)
    view_arr = np.asarray(entry.view, dtype=np.uint8)
    canvas_size = entry.view.size
    ctx = SemanticMaskContext(
        full_size=canvas_size,
        origin=(0, 0),
        full_source_u8=view_arr,
        faces=entry.analyzed_faces,
        vision_suite=pipeline.local_compute.vision_suite,
        source_sha256=entry.source_sha256,
    )
    mask, model_id, iou_score = ctx.predict_interactive_full(points, labels, box)
    work = mask.copy()
    if feather > 1e-4:
        sigma = resolve_local_feather_sigma(feather, canvas_size)
        if sigma > 0.25:
            work = cv2.GaussianBlur(work, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
    if invert:
        work = 1.0 - work
    work = np.clip(work, 0.0, 1.0).astype(np.float32)
    coverage = round(float((work >= 0.35).mean()), 4) if work.size > 0 else 0.0
    frame = Frame.create(canvas_size, framing if isinstance(framing, Framing) else Framing())
    overlay = _local_preview_mask(work, frame)
    return overlay, round(float(np.clip(iou_score, 0.0, 1.0)), 4), model_id, entry.native_size, coverage


async def inspect_session_identities_for_paths(
    pipeline: RetouchPipeline,
    paths: list[str],
    *,
    similarity_threshold: float = 0.72,
) -> dict[str, Any]:
    """Cluster faces across a list of local portrait paths without mutating originals."""
    resolved_entries: list[tuple[str, str, _PreviewCacheEntry]] = []
    for raw in paths:
        resolved = pipeline.path_guard.validate_readable_path(
            raw,
            must_exist=True,
            expect_dir=False,
        )
        if resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {resolved.suffix}")
        entry = await pipeline._get_or_build_preview_entry(resolved)
        resolved_entries.append((raw, str(resolved), entry))
    from portrait_craft.retouch.identity import VisionSuiteFaceEmbedder

    embedder = VisionSuiteFaceEmbedder(pipeline.local_compute.vision_suite)
    return build_session_identities_response(
        resolved_entries,
        similarity_threshold=similarity_threshold,
        embedder=embedder,
    )
