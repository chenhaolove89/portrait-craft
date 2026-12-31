"""Full-resolution 1:1 / 2:1 ROI preview rendering with halo & cross-tile sampling."""

from __future__ import annotations

import asyncio
import inspect
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from portrait_craft.ai_runtime.cache import compute_array_sha256
from portrait_craft.compute.local_provider import (
    _body_skin_requested,
    _clothing_matte_needed_for_retouch,
    _outer_flyaway_requested,
    _underarm_cleanup_requested,
    grade_portrait_precision,
)
from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    FreqSepSoloView,
    PortraitMask,
    RestoreSettings,
)
from portrait_craft.core.framing import Frame
from portrait_craft.core.models import (
    BODY_GEOMETRY_FIELDS,
    PresetConfig,
    PreviewCropRect,
    has_active_body_geometry,
)
from portrait_craft.core.pipeline_color_match import (
    apply_color_match_to_working,
    protected_color_match_skin,
)
from portrait_craft.core.pipeline_layers import build_framed_face_regions
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.preview_cache import (
    PreviewRender,
    _build_face_diagnostics,
    _FullResCacheEntry,
    _geometry_is_active,
    _geometry_signature,
    _invoke_clothing_matte,
    _invoke_subject_matte,
    _resolve_framed_roi,
    _roi_halo_pixels,
)
from portrait_craft.core.preview_cancel import check_preview_cancelled
from portrait_craft.core.proofs import _clothing_coverage, _local_preview_mask
from portrait_craft.retouch.adjustments import (
    apply_adjustments_float,
    apply_vignette,
    estimate_atmospheric_light,
)
from portrait_craft.retouch.body import (
    BodyRetouchResult,
    apply_body_retouch,
    body_processing_requested,
)
from portrait_craft.retouch.clothing import SemanticMatte
from portrait_craft.retouch.color_match import (
    ColorMatchLuts,
    NeuralLut3DColorMatchTransform,
    PreparedColorMatch,
    ReinhardColorMatchTransform,
    ReinhardSourceStats,
    SemanticLut3DColorMatchTransform,
)
from portrait_craft.retouch.demographics import FaceDemographics, estimate_face_demographics
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.freq_sep import (
    apply_frequency_separation,
    apply_high_freq_strokes,
    apply_low_freq_strokes,
    freq_sep_has_strokes,
    resolve_split_radius_px,
    split_frequency_layers,
)
from portrait_craft.retouch.lighting import estimate_background_luma
from portrait_craft.retouch.local_masks import (
    LocalMaskPreview,
    local_layers_need_dehaze,
    local_layers_need_semantic_context,
    local_layers_need_subject_matte,
)
from portrait_craft.retouch.manual_repair import apply_repairs
from portrait_craft.retouch.pose import associate_bodies_to_faces
from portrait_craft.retouch.restore import apply_ai_restore, restore_is_active

if TYPE_CHECKING:
    from portrait_craft.core.pipeline import RetouchPipeline


async def _get_restored_fullres_entry(
    pipeline: RetouchPipeline, source: _FullResCacheEntry, settings: RestoreSettings,
) -> _FullResCacheEntry:
    key = (settings.mode, settings.strength, settings.detail_preserve)

    def build() -> _FullResCacheEntry:
        rgb, _ = apply_ai_restore(source.before.rgb, settings, vision_suite=pipeline.local_compute.vision_suite)
        working = WorkingImage(rgb)
        view = working.to_image()
        array = np.asarray(view, dtype=np.uint8)
        # Detection stays on the original as in export. Pixel-dependent caches start empty.
        return _FullResCacheEntry(
            before=working,
            view=view,
            source_u8=array,
            face_summary=source.face_summary,
            analyzed_faces=source.analyzed_faces,
            bodies=source.bodies,
            background_luma=estimate_background_luma(array) if source.analyzed_faces else 0.0,
            base_face_metrics=source.base_face_metrics,
            source_sha256=compute_array_sha256(array),
        )

    async with source.restore_lock:
        if source.restored and source.restored[0] == key:
            return source.restored[1]
        restored = await asyncio.to_thread(build)
        with pipeline._preview_cache_lock:
            source.restored = (key, restored)
            pipeline._trim_fullres_cache()
        return restored


async def render_fullres_roi_preview(
    pipeline: RetouchPipeline,
    source: Path,
    preset: PresetConfig,
    *,
    portrait_mask: PortraitMask | None = None,
    color_match: PreparedColorMatch | None = None,
    crop_rect: PreviewCropRect | None = None,
    freq_sep_view: FreqSepSoloView = "composite",
    local_mask_layer_id: str | None = None,
    color_pick: tuple[str, tuple[float, float]] | None = None,
) -> PreviewRender | tuple[float, float, float]:
    """Render a padded native-resolution ROI matching full-image export semantics."""
    del portrait_mask  # Full-res ROI currently focuses on pixel-accurate loupe inspection.
    pre_cm_key = pipeline._color_sample_key(source, preset) if color_match is not None else None
    original = await pipeline._get_or_build_fullres_entry(source, preset.adjustments.cleanup_id)
    # Other requests may be waiting on the same build. Let it complete before
    # abandoning the work specific to this viewport.
    check_preview_cancelled()
    pre_restored = restore_is_active(preset.adjustments.restore)
    entry = (
        await _get_restored_fullres_entry(pipeline, original, preset.adjustments.restore)
        if pre_restored else original
    )

    need_airlight = (
        abs(preset.adjustments.dehaze) > 1e-4
        or local_layers_need_dehaze(preset.adjustments.local_adjustments)
    )
    if need_airlight:
        def _ensure_airlight() -> tuple[float, float, float]:
            with original.lock:
                if original.atmospheric_light is None:
                    original.atmospheric_light = estimate_atmospheric_light(original.before.rgb)
                return original.atmospheric_light

        airlight: tuple[float, float, float] | None = await asyncio.to_thread(_ensure_airlight)
    else:
        with original.lock:
            airlight = original.atmospheric_light

    need_whole_view_cm = (
        color_match is not None
        and color_match.settings.effective_strength > 0
        and isinstance(
            color_match.transform,
            (ReinhardColorMatchTransform, SemanticLut3DColorMatchTransform, NeuralLut3DColorMatchTransform),
        )
    )
    whole_view: NDArray[np.float32] | None = None
    if need_whole_view_cm and pre_cm_key is not None:
        whole_view = await pipeline._whole_color_sample(source, preset, pre_cm_key)

    def _compute_roi_sync() -> PreviewRender | tuple[float, float, float]:
        with original.lock, entry.lock:
            check_preview_cancelled()
            native_size = entry.before.size
            frame = Frame.create(native_size, preset.adjustments.framing)
            framed_size = frame.framed_size
            halo = _roi_halo_pixels(
                preset, native_size, freq_sep_view=freq_sep_view, local_mask_layer_id=local_mask_layer_id,
            )
            preview = LocalMaskPreview(local_mask_layer_id) if local_mask_layer_id else None
            if color_pick is not None:
                # Use the same native pipeline and filter margin as the loupe.
                # Do not retain a new cached retouch tile for every click.
                preview = LocalMaskPreview.for_color(*color_pick, frame)
                assert preview.sample_at is not None
                sx0, sy0 = preview.sample_at
                sx1, sy1 = sx0 + 1, sy0 + 1
                halo = max(48, halo)
            else:
                fx0, fy0, fx1, fy1 = _resolve_framed_roi(framed_size, crop_rect)
                roi_box = (fx0, fy0, fx1 - fx0, fy1 - fy0)
                sx0, sy0, sx1, sy1 = frame.unmap_framed_box((fx0, fy0, fx1, fy1))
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
            map_entry = entry if geometry_active else original
            map_source_sha = None if geometry_active else original.source_sha256
            reshaped_full_cache: list[RGBImage] = []

            def _segmentation_source_full() -> RGBImage:
                if not geometry_active:
                    return original.source_u8
                if not reshaped_full_cache:
                    warped_image, _, _, _ = pipeline.local_compute.engine.apply_geometry_pass(
                        entry.view,
                        preset,
                        entry.face_summary,
                        faces=entry.analyzed_faces,
                        bodies=entry.bodies,
                    )
                    reshaped_full_cache.append(np.asarray(warped_image, dtype=np.uint8))
                return reshaped_full_cache[0]

            def cached_pre_subject_matte_full() -> NDArray[np.float32]:
                if map_entry.pre_subject_matte is None or map_entry.pre_subject_matte.shape != (h, w):
                    map_entry.pre_subject_matte = _invoke_subject_matte(
                        pipeline.local_compute.subject_masker,
                        map_entry.source_u8,
                        source_sha256=map_entry.source_sha256,
                    )
                return map_entry.pre_subject_matte

            def cached_pre_clothing_matte_full() -> SemanticMatte:
                if (
                    entry.pre_clothing_matte is None
                    or entry.pre_clothing_matte.clothing.shape != (h, w)
                ):
                    entry.pre_clothing_matte = _invoke_clothing_matte(
                        pipeline.local_compute.clothing_segmenter,
                        entry.source_u8,
                        include_body_skin=False,
                        source_sha256=entry.source_sha256,
                    )
                return entry.pre_clothing_matte

            def cached_subject_matte_full() -> NDArray[np.float32]:
                if (
                    map_entry.subject_matte is None
                    or map_entry.subject_matte.shape != (h, w)
                    or map_entry.subject_geometry_key != geometry_key
                ):
                    if (
                        not geometry_active
                        and map_entry.pre_subject_matte is not None
                        and map_entry.pre_subject_matte.shape == (h, w)
                    ):
                        map_entry.subject_matte = map_entry.pre_subject_matte
                    else:
                        map_entry.subject_matte = _invoke_subject_matte(
                            pipeline.local_compute.subject_masker,
                            _segmentation_source_full(),
                            source_sha256=map_source_sha,
                        )
                    map_entry.subject_geometry_key = geometry_key
                return map_entry.subject_matte

            def cached_depth_map_full() -> NDArray[np.float32] | None:
                if (
                    map_entry.depth_map is None
                    or map_entry.depth_map.shape != (h, w)
                    or map_entry.depth_geometry_key != geometry_key
                ):
                    map_entry.depth_map = pipeline.local_compute.depth_map(
                        _segmentation_source_full(),
                        source_sha256=map_source_sha,
                    )
                    map_entry.depth_geometry_key = geometry_key
                return map_entry.depth_map

            def cached_surface_normals_full() -> NDArray[np.float32] | None:
                if (
                    map_entry.surface_normals is None
                    or map_entry.surface_normals.shape[:2] != (h, w)
                    or map_entry.surface_normals_geometry_key != geometry_key
                ):
                    map_entry.surface_normals = pipeline.local_compute.surface_normals(
                        _segmentation_source_full(),
                        source_sha256=map_source_sha,
                    )
                    map_entry.surface_normals_geometry_key = geometry_key
                return map_entry.surface_normals

            def cached_clothing_matte_full(*, include_body_skin: bool = False) -> SemanticMatte:
                if (
                    map_entry.clothing_matte is None
                    or map_entry.clothing_matte.clothing.shape != (h, w)
                    or map_entry.clothing_geometry_key != geometry_key
                    or (include_body_skin and map_entry.clothing_matte.body_skin is None)
                ):
                    if (
                        not geometry_active
                        and map_entry.pre_clothing_matte is not None
                        and map_entry.pre_clothing_matte.clothing.shape == (h, w)
                        and (not include_body_skin or map_entry.pre_clothing_matte.body_skin is not None)
                    ):
                        map_entry.clothing_matte = map_entry.pre_clothing_matte
                    elif not pipeline.local_compute.clothing_segmenter.available:
                        empty_mask = np.zeros((h, w), dtype=np.float32)
                        map_entry.clothing_matte = SemanticMatte(
                            clothing=empty_mask,
                            person=empty_mask.copy(),
                            clothing_coverage=0.0,
                            body_skin=empty_mask.copy() if include_body_skin else None,
                        )
                    else:
                        map_entry.clothing_matte = _invoke_clothing_matte(
                            pipeline.local_compute.clothing_segmenter,
                            _segmentation_source_full(),
                            include_body_skin=include_body_skin,
                            source_sha256=map_source_sha,
                        )
                    map_entry.clothing_geometry_key = geometry_key
                if clothing_results is not None:
                    clothing_results.append(map_entry.clothing_matte)
                return map_entry.clothing_matte

            def cached_semantic_matte_full(_img: RGBImage) -> SemanticMatte | None:
                if not pipeline.local_compute.clothing_segmenter.available:
                    return None
                return cached_clothing_matte_full(include_body_skin=True)

            body_tone_needed = preset.strengths.body_skin_tone > 0 or any(
                (e.overrides.body_skin_tone or 0) > 0 for e in preset.face_edits
            )
            if (
                body_tone_needed
                and entry.body_skin_small is None
                and pipeline.local_compute.clothing_segmenter.available
            ):
                import cv2

                small_w = max(1, round(w * min(1.0, 1024 / max(w, h))))
                small_h = max(1, round(h * min(1.0, 1024 / max(w, h))))
                thumb = cv2.resize(entry.source_u8, (small_w, small_h), interpolation=cv2.INTER_AREA)
                entry.body_skin_small = _invoke_clothing_matte(
                    pipeline.local_compute.clothing_segmenter,
                    thumb,
                    include_body_skin=True,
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
                has_active_body_geometry(s) for s in [preset.strengths, *local_strengths]
            )
            body_result_override: BodyRetouchResult | None = None
            if body_requested and not body_geom_requested:
                body_sig = (
                    preset.child_safe,
                    preset.strengths.auto_subject_adaptation,
                    preset.strengths.body_skin_smoothing,
                    preset.strengths.body_skin_evenness,
                    preset.strengths.hand_beautify,
                    preset.strengths.underarm_cleanup,
                    preset.strengths.accessory_breast_removal,
                    preset.strengths.clothing_dewrinkle,
                    preset.strengths.preserve_texture,
                    preset.strengths.allow_body_reshape,
                    tuple(getattr(preset.strengths, field) for field in BODY_GEOMETRY_FIELDS),
                    tuple(
                        (
                            e.face_index,
                            e.overrides.auto_subject_adaptation,
                            e.overrides.subject_role_override,
                            e.overrides.body_skin_smoothing,
                            e.overrides.body_skin_evenness,
                            e.overrides.hand_beautify,
                            e.overrides.underarm_cleanup,
                            e.overrides.accessory_breast_removal,
                            e.overrides.clothing_dewrinkle,
                            e.overrides.preserve_texture,
                            tuple(getattr(e.overrides, field) for field in BODY_GEOMETRY_FIELDS),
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
                        if (_underarm_cleanup_requested(preset) or _body_skin_requested(preset))
                        and pipeline.local_compute.clothing_segmenter.available
                        else None
                    )
                    if pipeline.local_compute.vision_suite is not None:
                        if ("human_parsing",) in entry.perception_cache:
                            human_maps = entry.perception_cache[("human_parsing",)]
                        else:
                            human_maps = pipeline.local_compute.vision_suite.predict_human_parsing(entry.source_u8)
                            entry.perception_cache[("human_parsing",)] = human_maps
                    else:
                        human_maps = None
                    hand_beautify_req = preset.strengths.hand_beautify > 0 or any(
                        s.hand_beautify > 0 for s in local_strengths
                    )
                    hand_analyzed = bool(hand_beautify_req and pipeline.local_compute.vision_suite is not None)
                    if hand_analyzed:
                        if ("hand_sem",) in entry.perception_cache:
                            hand_sem = entry.perception_cache[("hand_sem",)]
                        else:
                            hand_sem = pipeline.local_compute.vision_suite._get_hand_analyzer().build_semantic_masks(
                                entry.source_u8
                            )
                            entry.perception_cache[("hand_sem",)] = hand_sem
                    else:
                        hand_sem = None
                    eff_hands_mask = human_maps.hands_skin if human_maps is not None else None
                    if hand_sem is not None and hand_sem.hands_skin.shape == entry.source_u8.shape[:2]:
                        eff_hands_mask = (
                            np.maximum(eff_hands_mask, hand_sem.hands_skin).astype(np.float32)
                            if eff_hands_mask is not None
                            else hand_sem.hands_skin
                        )
                    demographics_by_face: dict[int, FaceDemographics] = {}
                    for face_index, face in enumerate(entry.analyzed_faces):
                        local_ov = overrides.get(face_index)
                        role_override = local_ov.subject_role_override if local_ov is not None else None
                        eff_auto_adapt = (
                            local_ov.auto_subject_adaptation
                            if local_ov is not None and local_ov.auto_subject_adaptation is not None
                            else preset.strengths.auto_subject_adaptation
                        )
                        if eff_auto_adapt or (role_override is not None and role_override != "auto"):
                            demo_key = ("demo", face_index, role_override)
                            if demo_key in entry.perception_cache:
                                face_demo = entry.perception_cache[demo_key]
                            else:
                                face_demo = estimate_face_demographics(
                                    entry.source_u8,
                                    face,
                                    classifier=pipeline.local_compute.engine.attribute_classifier,
                                    role_override=role_override,
                                )
                                entry.perception_cache[demo_key] = face_demo
                            demographics_by_face[face_index] = face_demo

                    body_kwargs: dict[str, Any] = {
                        "geometry_allowed": False,
                        "skin_allowed": True,
                        "clothing_matte": cloth_for_body,
                        "body_skin_mask": human_maps.body_skin if human_maps is not None else None,
                        "hands_skin_mask": eff_hands_mask,
                        "hand_ring_nail_guard": hand_sem.nail_and_ring_guard if hand_sem is not None else None,
                    }
                    body_params = inspect.signature(apply_body_retouch).parameters
                    if "demographics_by_face" in body_params:
                        body_kwargs["demographics_by_face"] = demographics_by_face or None
                    if "allow_hand_auto_detect" in body_params:
                        body_kwargs["allow_hand_auto_detect"] = not hand_analyzed
                    body_result_override = apply_body_retouch(
                        entry.source_u8,
                        entry.bodies,
                        associations,
                        entry.analyzed_faces,
                        preset.strengths,
                        overrides,
                        **body_kwargs,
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
                    (
                        st.mode,
                        st.radius,
                        st.feather,
                        st.flow,
                        st.range,
                        tuple(st.points),
                        tuple(st.pressures) if st.pressures is not None else None,
                    )
                    for st in preset.adjustments.dodge_burn_strokes
                ),
                tuple(
                    (st.mode, st.radius, st.strength, tuple(st.points))
                    for st in preset.adjustments.liquify_strokes
                ),
                tuple(
                    (
                        st.mode,
                        st.size,
                        st.feather,
                        st.flow,
                        tuple(st.points),
                        tuple(st.pressures) if st.pressures is not None else None,
                    )
                    for st in preset.adjustments.liquify_freeze_strokes
                ),
            )
            lut = pipeline._selected_lut(preset)
            transfer: ColorMatchLuts | ReinhardSourceStats | None = None
            if need_whole_view_cm and whole_view is not None and color_match is not None:
                # The matcher resizes the matte to its statistics grid once.
                transfer = color_match.prepare_tiles(
                    whole_view,
                    subject_mask=cached_subject_matte_full() if color_match.settings.uses_regions else None,
                )

            def _render_adjusted_box(
                box: tuple[int, int, int, int],
                *,
                use_cache: bool,
                local_preview: LocalMaskPreview | None = None,
            ) -> NDArray[np.float32]:
                check_preview_cancelled()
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
                        if _clothing_matte_needed_for_retouch(preset)
                        and pipeline.local_compute.clothing_segmenter.available
                        else None
                    )
                    box_retouched, _ = pipeline.local_compute.retouch_precision(
                        entry.before,
                        preset,
                        entry.face_summary,
                        faces=entry.analyzed_faces,
                        roi_bounds=box,
                        source_view=entry.view,
                        source_u8=entry.source_u8,
                        gray_layer_cache=entry.gray_layer_cache,
                        background_luma_override=entry.background_luma,
                        face_crop_cache=entry.face_crop_cache,
                        bodies=entry.bodies,
                        body_skin_override=entry.body_skin_small,
                        body_result_override=body_result_override,
                        subject_matte=full_subject_for_roi,
                        clothing_matte=full_clothing_for_roi,
                        capture_geometry_outputs=geom_meta,
                        capture_warped_subject=False,
                        perception_cache=entry.perception_cache,
                    )
                    if use_cache:
                        entry.retouch_roi_cache[box_cache_key] = box_retouched
                        entry.retouch_roi_geom_cache[box_cache_key] = geom_meta
                        while len(entry.retouch_roi_cache) > 4:
                            evicted_key, _ = entry.retouch_roi_cache.popitem(last=False)
                            entry.retouch_roi_geom_cache.pop(evicted_key, None)
                        while len(entry.retouch_roi_geom_cache) > 4:
                            entry.retouch_roi_geom_cache.popitem(last=False)

                check_preview_cancelled()
                roi_faces = geom_meta.get("warped_faces") or entry.analyzed_faces
                roi_parsed = geom_meta.get("parsed_by_face")

                if preset.look == "vivid":
                    from portrait_craft.retouch.look import apply_vivid_grade_float

                    graded_box = WorkingImage(
                        apply_vivid_grade_float(
                            box_retouched.rgb,
                            cached_subject_matte_full()[by0:by1, bx0:bx1],
                        ),
                    )
                else:
                    needs_portrait_grade = (
                        preset.strengths.shadow_lift > 0
                        or preset.strengths.highlight_recovery > 0
                        or preset.strengths.warmth_shift != 0
                    )
                    roi_matte = (
                        cached_subject_matte_full()[by0:by1, bx0:bx1]
                        if needs_portrait_grade
                        else None
                    )
                    graded_box = grade_portrait_precision(
                        pipeline.local_compute, box_retouched, preset, source=original.before,
                        faces=roi_faces, subject_matte=roi_matte, origin=(bx0, by0),
                        source_faces=geom_meta.get("source_faces", entry.analyzed_faces),
                        displacement=geom_meta.get("displacement_patch"),
                    )

                check_preview_cancelled()
                preview_id = local_preview.layer_id if local_preview is not None else None
                local_needs_sem = local_layers_need_semantic_context(
                    preset.adjustments.local_adjustments, preview_layer_id=preview_id,
                )
                local_needs_subj = local_layers_need_subject_matte(
                    preset.adjustments.local_adjustments, preview_layer_id=preview_id,
                )
                bokeh_needs_full_focal = (
                    preset.adjustments.background_blur > 0
                    and preset.adjustments.background_blur_mode == "depth_3d"
                    and preset.adjustments.depth_auto_focus
                )
                backdrop_needs_full_subject = preset.adjustments.backdrop.edge_extend > 1e-4
                box_adjusted = WorkingImage(
                    apply_adjustments_float(
                        graded_box.rgb,
                        preset.adjustments,
                        lambda _img: cached_subject_matte_full()[by0:by1, bx0:bx1],
                        clothing_matte=(
                            (lambda _img: cached_clothing_matte_full().clothing[by0:by1, bx0:bx1])
                            if clothing_results is not None
                            else None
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
                        vision_suite=pipeline.local_compute.vision_suite,
                        faces=roi_faces,
                        local_preview=local_preview,
                        # Original-space face parsing and restoration use the same
                        # pre-geometry source as full export, even for a cropped ROI.
                        full_source_u8=entry.source_u8,
                        scene_source_fn=_segmentation_source_full,
                        source_faces=entry.analyzed_faces,
                        displacement=geom_meta.get("displacement_patch"),
                        source_sha256=entry.source_sha256 if not geometry_active else None,
                        lut=lut,
                        reference_size=native_size,
                        origin=(bx0, by0),
                        atmospheric_light=airlight,
                        apply_post_crop_vignette=False,
                        skip_restore=pre_restored,
                        parsed_by_face=roi_parsed,
                        semantic_matte_fn=cached_semantic_matte_full if local_needs_sem else None,
                        subject_matte_full=(
                            cached_subject_matte_full()
                            if (
                                (local_needs_sem and local_needs_subj)
                                or bokeh_needs_full_focal
                                or backdrop_needs_full_subject
                            )
                            else None
                        ),
                        depth_map_full_fn=(
                            (lambda _img: cached_depth_map_full())
                            if (local_needs_sem or bokeh_needs_full_focal)
                            else None
                        ),
                    )
                )
                if color_match is not None and color_match.settings.effective_strength > 0:
                    skin_mask_box = None
                    subject_mask_box = None
                    if color_match.settings.uses_regions:
                        subject_mask_box = cached_subject_matte_full()[by0:by1, bx0:bx1]
                    if color_match.settings.protect_skin and roi_faces:
                        skin_mask_box = protected_color_match_skin(
                            original.before, roi_faces, pipeline.local_compute.clothing_segmenter,
                            geom_meta.get("displacement_patch"), region=box, entry=original,
                            background_subject=subject_mask_box if color_match.settings.match_area == "background" else None,
                        )
                    if isinstance(transfer, ColorMatchLuts):
                        pixels = transfer.apply_float(
                            box_adjusted.rgb,
                            skin_mask=skin_mask_box,
                            subject_mask=subject_mask_box,
                        )
                        return WorkingImage(pixels).rgb
                    box_adjusted = apply_color_match_to_working(
                        box_adjusted,
                        color_match,
                        skin_mask=skin_mask_box,
                        subject_mask=subject_mask_box,
                        source_stats=transfer,
                    )
                return box_adjusted.rgb

            repair_inpainter = pipeline.local_compute.engine.inpainter
            sample_cache: dict[tuple[tuple[int, int, int, int], int], NDArray[np.float32]] = {}

            def _sample_clone_region(
                src_box: tuple[int, int, int, int],
                stroke_index: int,
            ) -> NDArray[np.float32]:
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
                        inpainter=repair_inpainter,
                        full_size=native_size,
                        origin=(ex0, ey0),
                        sample_provider=lambda sub_box, sub_idx: _sample_clone_region(sub_box, sub_idx),
                    )
                result = np.ascontiguousarray(patch_rgb[sy_a - ey0 : sy_b - ey0, sx_a - ex0 : sx_b - ex0])
                sample_cache[cache_key] = result
                return result

            # Only the visible tile owns the preview. Clone and frequency-separation
            # source patches can be elsewhere in the image, with a different shape.
            adjusted_rgb = _render_adjusted_box(comp_box, use_cache=color_pick is None, local_preview=preview)
            while len(entry.face_crop_cache) > 24:
                entry.face_crop_cache.popitem(last=False)
            if color_pick is not None:
                assert preview is not None
                return preview.require_sample()

            local_overlay = None
            if preview is not None and preview.mask is not None:
                local_overlay = _local_preview_mask(
                    preview.mask[sy0 - cy0 : sy1 - cy0, sx0 - cx0 : sx1 - cx0],
                    frame,
                    framed_box=(fx0, fy0, fx1, fy1),
                    source_box=(sx0, sy0, sx1, sy1),
                )
                preview.mask = None

            adjusted = WorkingImage(
                apply_repairs(
                    adjusted_rgb,
                    preset.adjustments.repairs,
                    inpainter=repair_inpainter,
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
                            inpainter=repair_inpainter,
                            full_size=native_size,
                            origin=(rx0, ry0),
                            sample_provider=_sample_clone_region,
                        )
                    return box_rgb

                def _sample_fs_low(
                    src_box: tuple[int, int, int, int],
                    stroke_index: int,
                ) -> NDArray[np.float32]:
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

                def _sample_fs_high(
                    src_box: tuple[int, int, int, int],
                    stroke_index: int,
                ) -> NDArray[np.float32]:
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
                np.ascontiguousarray(adjusted.rgb[sy0 - cy0 : sy1 - cy0, sx0 - cx0 : sx1 - cx0]),
            )
            inner_before = (
                WorkingImage.from_image(original.original_view.crop((sx0, sy0, sx1, sy1)))
                if original.original_view is not None
                else WorkingImage(np.ascontiguousarray(original.before.rgb[sy0:sy1, sx0:sx1]))
            )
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
                frame,
                (fx0, fy0, fx1, fy1),
                (sx0, sy0, sx1, sy1),
            ).to_image()

            regions = build_framed_face_regions(entry.face_summary.subject_regions, frame, framed_size)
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
                local_mask=local_overlay,
                clothing_coverage=(
                    _clothing_coverage(clothing_results[-1].clothing, frame)
                    if clothing_results
                    else None
                ),
                clothing_mask=None,
            )

    return await asyncio.to_thread(_compute_roi_sync)
