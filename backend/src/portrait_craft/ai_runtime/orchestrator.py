"""Stage-first serial multi-model batch orchestrator for bounded local VRAM."""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from portrait_craft.ai_runtime.cache import compute_array_sha256
from portrait_craft.ai_runtime.hardware import CapabilitySlot
from portrait_craft.core.edit_settings import ColorAdjustments
from portrait_craft.core.models import ColorMatchSettings, PresetConfig

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
    from portrait_craft.retouch.face import RGBImage

_LOG = logging.getLogger(__name__)
_DEFAULT_COLOR = ColorAdjustments()

# Ordered stage sequence for full-frame perception slots (heavy models run one slot at a time).
SERIAL_BATCH_STAGE_ORDER: tuple[CapabilitySlot, ...] = (
    "matte",
    "human_parsing",
    "depth",
    "relight",
    "scene_parsing",
)


@dataclass(slots=True)
class BatchStageSummary:
    slot: CapabilitySlot
    model_id: str
    processed: int
    skipped_errors: int = 0


@dataclass(slots=True)
class BatchPrewarmReport:
    stages: list[BatchStageSummary] = field(default_factory=list)
    images_total: int = 0
    cancelled: bool = False


def determine_batch_perception_slots(
    preset: PresetConfig,
    *,
    color_match: ColorMatchSettings | None = None,
) -> tuple[CapabilitySlot, ...]:
    """Identify which full-frame heavy AI perception slots are needed by a batch preset."""
    from portrait_craft.retouch.body import body_processing_requested
    from portrait_craft.retouch.local_masks import local_layers_need_semantic_context
    from portrait_craft.retouch.relight import relight_is_active

    adj = preset.adjustments
    strengths = preset.strengths
    local_strengths = [
        strengths.model_copy(update=edit.overrides.strength_updates())
        for edit in preset.face_edits
    ]
    all_strengths = [strengths, *local_strengths]

    needs_relight = relight_is_active(adj.relight)
    needs_local_semantic = local_layers_need_semantic_context(adj.local_adjustments)
    needs_backdrop = (
        adj.backdrop.replace_mode != "none"
        or adj.backdrop.cleanup_strength > 0.0
        or adj.backdrop.edge_extend > 0.0
    )
    needs_bokeh = adj.background_blur > 0.0
    needs_subject_or_bg = (
        preset.look == "vivid"
        or needs_bokeh
        or needs_relight
        or needs_backdrop
        or needs_local_semantic
        or adj.subject != _DEFAULT_COLOR
        or adj.background != _DEFAULT_COLOR
        or bool(
            adj.facial_details.outer_flyaway_removal.enabled
            and adj.facial_details.outer_flyaway_removal.strength > 0
        )
        or bool(color_match is not None and color_match.region_match)
    )
    needs_body_or_clothing = (
        any(body_processing_requested(s) for s in all_strengths)
        or any(s.clothing_dewrinkle > 0 or s.clothing_lint_removal > 0 for s in all_strengths)
        or adj.clothing != _DEFAULT_COLOR
        or needs_local_semantic
    )
    needs_depth = (
        (needs_bokeh and adj.background_blur_mode == "depth_3d")
        or needs_relight
        or needs_local_semantic
    )
    needs_scene = needs_local_semantic

    selected: list[CapabilitySlot] = []
    if needs_subject_or_bg:
        selected.append("matte")
    if needs_body_or_clothing:
        selected.append("human_parsing")
    if needs_depth:
        selected.append("depth")
    if needs_relight:
        selected.append("relight")
    if needs_scene:
        selected.append("scene_parsing")
    return tuple(selected)


def _run_slot_for_image(
    vision_suite: HeavyAIVisionSuite,
    slot: CapabilitySlot,
    rgb: RGBImage,
    *,
    source_sha256: str,
) -> str | None:
    if slot == "matte":
        res = vision_suite.predict_matte(rgb, source_sha256=source_sha256)
        return res[1] if res is not None else None
    if slot == "human_parsing":
        res_hp = vision_suite.predict_human_parsing(rgb, source_sha256=source_sha256)
        return res_hp.model_id if res_hp is not None else None
    if slot == "depth":
        res_d = vision_suite.predict_depth(rgb, source_sha256=source_sha256)
        return res_d[1] if res_d is not None else None
    if slot == "relight":
        res_n = vision_suite.predict_surface_normals(rgb, source_sha256=source_sha256)
        return res_n[1] if res_n is not None else None
    if slot == "scene_parsing":
        res_s = vision_suite.predict_scene_parsing(rgb, source_sha256=source_sha256)
        return res_s.model_id if res_s is not None else None
    return None


def prewarm_batch_stage_first(
    image_paths: Sequence[Path],
    preset: PresetConfig,
    vision_suite: HeavyAIVisionSuite,
    load_rgb: Callable[[Path], RGBImage],
    *,
    color_match: ColorMatchSettings | None = None,
    slots_override: Sequence[CapabilitySlot] | None = None,
    max_ram_cache_mb: int = 384,
    cancel_check: Callable[[], bool] | None = None,
) -> BatchPrewarmReport:
    """Run installed heavy perception models stage-by-stage across a batch, unloading after each stage.

    Stage-first batching keeps peak GPU VRAM bounded to a single heavy model (safe on 8 GB GPUs
    such as RTX 2080) while amortizing ONNX session load overhead across the entire batch.
    Results are persisted into `vision_suite.manager.map_cache` keyed by image SHA-256 so the
    subsequent per-image retouch/export pass hits cache cleanly without reloading models.
    """
    report = BatchPrewarmReport(images_total=len(image_paths))
    if len(image_paths) < 2:
        return report

    requested_slots = (
        tuple(s for s in SERIAL_BATCH_STAGE_ORDER if s in slots_override)
        if slots_override is not None
        else determine_batch_perception_slots(preset, color_match=color_match)
    )
    active_slots: list[tuple[CapabilitySlot, str]] = []
    for slot in requested_slots:
        candidates = vision_suite.manager.resolve_slot_candidates(slot)
        if candidates:
            active_slots.append((slot, candidates[0][0].id))

    if not active_slots:
        return report

    # Optional bounded uint8 RGB cache avoids re-decoding RAWs when multiple stages run on small batches.
    ram_budget_bytes = max(0, max_ram_cache_mb) * 1024 * 1024
    rgb_cache: dict[Path, tuple[RGBImage, str]] = {}
    cached_bytes = 0

    def _get_image_and_sha(path: Path) -> tuple[RGBImage, str]:
        nonlocal cached_bytes
        cached = rgb_cache.get(path)
        if cached is not None:
            return cached
        rgb = np.ascontiguousarray(load_rgb(path), dtype=np.uint8)
        sha = compute_array_sha256(rgb)
        if len(active_slots) >= 2 and cached_bytes + rgb.nbytes <= ram_budget_bytes:
            rgb_cache[path] = (rgb, sha)
            cached_bytes += rgb.nbytes
        return rgb, sha

    pool = vision_suite.manager.pool
    try:
        for slot, target_model_id in active_slots:
            if cancel_check is not None and cancel_check():
                report.cancelled = True
                break
            processed = 0
            skipped_errors = 0
            actual_model_id = target_model_id
            try:
                for path in image_paths:
                    if cancel_check is not None and cancel_check():
                        report.cancelled = True
                        break
                    try:
                        rgb, sha = _get_image_and_sha(path)
                        used_id = _run_slot_for_image(
                            vision_suite,
                            slot,
                            rgb,
                            source_sha256=sha,
                        )
                        if used_id is not None:
                            actual_model_id = used_id
                            processed += 1
                    except Exception as exc:
                        skipped_errors += 1
                        _LOG.warning(
                            "Stage-first prewarm failed for slot=%s photo=%s: %s",
                            slot,
                            path.name,
                            exc,
                        )
            finally:
                # Immediately evict this stage's heavy session before loading the next stage's model.
                pool.unload_slot(slot)
                if pool.serial_mode:
                    pool.unload_all()
            report.stages.append(
                BatchStageSummary(
                    slot=slot,
                    model_id=actual_model_id,
                    processed=processed,
                    skipped_errors=skipped_errors,
                )
            )
            if report.cancelled:
                break
    finally:
        rgb_cache.clear()
        gc.collect()
    return report
