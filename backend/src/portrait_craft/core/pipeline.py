"""Non-destructive portrait retouching pipeline orchestration."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Coroutine, Sequence
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from portrait_craft.retouch.beautygrpo import BeautyGuide
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.adapters.rawpy_decoder import RawpyAdapter
from portrait_craft.ai_runtime.cache import compute_array_sha256, use_preview_maps
from portrait_craft.ai_runtime.matte_source import make_source
from portrait_craft.compute.base import (
    ComputeProvider,
    ComputeRegistry,
    HybridComputeProvider,
)

try:
    from portrait_craft.compute.beautygrpo_preview import BeautyGRPOComparison, compare_beautygrpo
except ModuleNotFoundError:
    BeautyGRPOComparison = Any  # type: ignore[misc, assignment]
    compare_beautygrpo = None  # type: ignore[assignment]
from portrait_craft.compute.local_provider import (
    LocalComputeProvider,
    _clothing_matte_needed_for_retouch,
    _outer_flyaway_requested,
    build_grade_skin_matte,
    needs_grade_subject,
)
from portrait_craft.core.art_frame import apply_art_frame, build_before_after_promo
from portrait_craft.core.cleanup import CleanupStore
from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.delivery import file_fingerprint
from portrait_craft.core.edit_settings import ColorAdjustments, FreqSepSoloView, PortraitMask
from portrait_craft.core.exif_meta import extract_photo_exif_summary
from portrait_craft.core.framing import Frame
from portrait_craft.core.inspect import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_RASTER_EXTENSIONS,
    SUPPORTED_RAW_EXTENSIONS,
    inspect_directory,
    inspect_paths,
)
from portrait_craft.core.luts import CubeLUT, LutAsset, LutLibrary
from portrait_craft.core.models import (
    ColorMatchSettings,
    ComputeMode,
    FaceDetectionSummary,
    ImageTaskResult,
    LayerPlan,
    PresetConfig,
    PreviewCropRect,
    PreviewFaceRegion,
    SessionToneTarget,
)
from portrait_craft.core.pipeline_color_match import (
    apply_color_match_to_working,
    build_color_match_layer_plan,
    export_color_match_lut_asset,
    resolve_color_match_reference,
)
from portrait_craft.core.pipeline_layers import (
    append_adjustment_layer_plans,
    apply_post_grade_manual_edits,
    build_framed_face_regions,
    inspect_session_identities_for_paths,
)
from portrait_craft.core.pipeline_roi import render_fullres_roi_preview
from portrait_craft.core.precision import (
    WorkingImage,
    extract_source_exif,
    read_working_srgb,
    save_working_image,
)
from portrait_craft.core.presets import get_preset, mix_ai_adjustments
from portrait_craft.core.presets import list_presets as core_list_presets
from portrait_craft.core.preview_cache import (
    _PREVIEW_MAX_EDGE,
    _ROI_MAX_EDGE,
    PreviewRender,
    _build_face_diagnostics,
    _compute_face_metrics,
    _FullResCacheEntry,
    _geometry_is_active,
    _geometry_signature,
    _invoke_clothing_matte,
    _invoke_subject_matte,
    _PreviewCacheEntry,
    _resolve_framed_roi,
    _roi_halo_pixels,
    build_packed_semantic_mask_b64,
    build_stage1_retouch_signature,
    preview_semantic_mask_key,
)
from portrait_craft.core.proofs import (
    _clothing_coverage,
    _clothing_preview_mask,
    _local_preview_mask,
    _portrait_preview_mask,
    build_before_after_proof,
    build_facial_detail_proof,
    render_preset_thumbnail_batch,
)
from portrait_craft.core.psd_handoff import assemble_export_psd
from portrait_craft.core.security import PathGuard
from portrait_craft.core.thumbnail_cache import (
    DiskThumbnailCache,
    decode_raster_thumbnail,
    extract_fast_raw_thumbnail,
)
from portrait_craft.core.watermark import apply_watermark, validate_watermark_settings
from portrait_craft.retouch.adjustments import (
    apply_adjustments,
    apply_adjustments_float,
    apply_vignette,
    estimate_atmospheric_light,
    solve_white_balance_for_patch,
)
from portrait_craft.retouch.autopilot import AutoPilotResult, compute_autopilot
from portrait_craft.retouch.clothing import SemanticMatte
from portrait_craft.retouch.color_match import ColorMatchTransform, PreparedColorMatch
from portrait_craft.retouch.engine import MaskPreview
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.identity import remap_session_tone_targets
from portrait_craft.retouch.lighting import estimate_background_luma
from portrait_craft.retouch.local_masks import (
    LocalMaskPreview,
    local_layers_need_dehaze,
    local_layers_need_semantic_context,
)
from portrait_craft.retouch.relight import relight_is_active
from portrait_craft.retouch.restore import (
    apply_ai_restore,
    face_restore_is_active,
    restore_is_active,
)

__all__ = [
    "PreviewRender",
    "RetouchPipeline",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "SUPPORTED_RASTER_EXTENSIONS",
    "SUPPORTED_RAW_EXTENSIONS",
    "_PREVIEW_MAX_EDGE",
    "_ROI_MAX_EDGE",
    "_geometry_is_active",
    "_geometry_signature",
    "_resolve_framed_roi",
    "_roi_halo_pixels",
    "build_before_after_proof",
    "build_facial_detail_proof",
    "build_stage1_retouch_signature",
    "inspect_directory",
    "inspect_paths",
]


class RetouchPipeline:
    """Executes non-destructive staged retouching from RAW/raster through PSD/export."""

    def __init__(
        self,
        *,
        compute_registry: ComputeRegistry,
        photocraft: PhotoCraftAdapter,
        darktable: DarktableAdapter,
        path_guard: PathGuard,
        raw_decoder: RawpyAdapter | None = None,
        lut_library: LutLibrary | None = None,
        preview_cache_size: int = 12,
        cleanup_dir: Path | None = None,
    ) -> None:
        self.cleanup_store = CleanupStore(cleanup_dir or Path(".portrait-craft/projects/_cleanup"))
        self.compute_registry = compute_registry
        self.photocraft = photocraft
        self.darktable = darktable
        self.raw_decoder = raw_decoder or RawpyAdapter()
        self.path_guard = path_guard
        self.lut_library = lut_library
        local = compute_registry.local_provider
        self.local_compute = local if isinstance(local, LocalComputeProvider) else LocalComputeProvider()
        self._preview_cache_size = max(0, preview_cache_size)
        self._preview_cache: OrderedDict[tuple[str, int, int], _PreviewCacheEntry] = OrderedDict()
        self._fullres_cache: OrderedDict[tuple[str, int, int], _FullResCacheEntry] = OrderedDict()
        self._preview_builds: dict[tuple[str, int, int], asyncio.Task[_PreviewCacheEntry]] = {}
        self._fullres_builds: dict[tuple[str, int, int], asyncio.Task[_FullResCacheEntry]] = {}
        self._cache_epoch = 0
        self._color_match_cache: OrderedDict[tuple[str, int, int, str, bool, bool], ColorMatchTransform] = OrderedDict()
        self._fit_graded_cache: OrderedDict[tuple[str, str], Image.Image] = OrderedDict()
        self._preset_thumb_cache: OrderedDict[tuple[Any, ...], dict[str, str]] = OrderedDict()
        self._source_thumb_cache: OrderedDict[tuple[str, int, int, int], Image.Image] = OrderedDict()
        self._disk_thumb_cache = DiskThumbnailCache()
        self._preview_cache_lock = threading.Lock()
        self._semantic_mask_builds: dict[str, asyncio.Task[str | None]] = {}
        self._foreground_generation = 0
        self._prefetch_lock = asyncio.Lock()

    def _can_decode_raw_in_memory(self, source_path: Path) -> bool:
        if source_path.suffix.lower() not in SUPPORTED_RAW_EXTENSIONS:
            return False
        if "_stage_raw_decode" in self.__dict__ or type(self)._stage_raw_decode is not RetouchPipeline._stage_raw_decode:
            return False
        if not isinstance(self.darktable, DarktableAdapter) or not isinstance(self.raw_decoder, RawpyAdapter):
            return False
        if not self.raw_decoder.is_available():
            return False
        return not (
            source_path.with_suffix(f"{source_path.suffix}.xmp").exists()
            or source_path.with_suffix(".xmp").exists()
        )

    async def _load_source_working_srgb(
        self,
        source_path: Path,
        *,
        half_size: bool = False,
    ) -> WorkingImage:
        if source_path.suffix.lower() not in SUPPORTED_RAW_EXTENSIONS:
            return await asyncio.to_thread(read_working_srgb, source_path)
        if self._can_decode_raw_in_memory(source_path):
            return await asyncio.to_thread(
                partial(self.raw_decoder.decode_to_working_srgb, source_path, half_size=half_size)
            )
        with TemporaryDirectory(prefix="portrait-craft-raw-") as directory:
            working_path, _ = await self._stage_raw_decode(source_path, Path(directory))
            return await asyncio.to_thread(read_working_srgb, working_path)

    async def render_personal_beautygrpo(
        self, input_path: str, preset: PresetConfig, guide: BeautyGuide,
    ) -> BeautyGRPOComparison:
        if compare_beautygrpo is None:
            raise RuntimeError("Personal BeautyGRPO preview is excluded in Commercial Edition.")
        source = self.path_guard.validate_readable_path(input_path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"不支持的照片格式 {source.suffix}")
        working = await self._load_source_working_srgb(source)
        pool = self.local_compute.model_manager.pool

        def leased_guide(crop: RGBImage) -> RGBImage | None:
            with pool.exclusive_vram_lease("beautygrpo"):
                return guide(crop)

        research = LocalComputeProvider(
            self.local_compute.model_hooks,
            model_manager=self.local_compute.model_manager,
            beautygrpo_guide=leased_guide,
        )
        return await asyncio.to_thread(
            compare_beautygrpo, research, working, preset, frozenset({0}), single_face_only=True,
        )

    def clear_preview_cache(self) -> None:
        with self._preview_cache_lock:
            self._cache_epoch += 1
            self._preview_builds.clear()
            self._fullres_builds.clear()
            self._semantic_mask_builds.clear()
            self._preview_cache.clear()
            self._fullres_cache.clear()
            self._color_match_cache.clear()
            self._fit_graded_cache.clear()
            self._preset_thumb_cache.clear()
            self._source_thumb_cache.clear()

    def _share_preview_build[K, T](
        self,
        builds: dict[K, asyncio.Task[T]],
        key: K,
        build: Callable[[], Coroutine[Any, Any, T]],
    ) -> asyncio.Task[T]:
        """Called under the cache lock so concurrent requests can join a single build."""
        existing = builds.get(key)
        if existing is not None:
            return existing
        task = asyncio.create_task(build())
        builds[key] = task

        def cleanup(done: asyncio.Task[T]) -> None:
            with self._preview_cache_lock:
                if builds.get(key) is done:
                    builds.pop(key, None)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(cleanup)
        return task

    async def _with_cleanup(self, source: Path, base: WorkingImage, cleanup_id: str | None) -> WorkingImage:
        if not cleanup_id:
            return base
        _, digest = await file_fingerprint(source)
        result, _ = await asyncio.to_thread(self.cleanup_store.apply, base, cleanup_id, digest)
        return result

    @staticmethod
    def _image_cache_key(source: Path, cleanup_id: str | None) -> tuple[str, int, int]:
        stat = source.stat()
        name = f"{source}\0{cleanup_id}" if cleanup_id else str(source)
        return name, stat.st_mtime_ns, stat.st_size

    async def _get_or_build_preview_entry(self, source: Path, cleanup_id: str | None = None) -> _PreviewCacheEntry:
        key = self._image_cache_key(source, cleanup_id)
        with self._preview_cache_lock:
            cached = self._preview_cache.get(key)
            if cached is not None:
                self._preview_cache.move_to_end(key)
                return cached
            epoch = self._cache_epoch
            task = self._share_preview_build(
                self._preview_builds, key, lambda: self._load_preview_entry(source, key, epoch, cleanup_id),
            )
        return await asyncio.shield(task)

    def _build_fit_entry(self, decoded: WorkingImage) -> _PreviewCacheEntry:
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
        bg_luma = estimate_background_luma(array) if analyzed_faces else 0.0
        array_sha = compute_array_sha256(array)
        return _PreviewCacheEntry(
            before=before,
            view=view,
            native_size=native_size,
            matte_source=(
                make_source(getattr(self.local_compute, "model_manager", None), decoded.rgb)
                if native_size != before.size else None
            ),
            face_summary=face_summary,
            analyzed_faces=analyzed_faces,
            base_face_metrics=base_face_metrics,
            source_sha256=array_sha,
            analyzed_bodies=bodies,
            background_luma=bg_luma,
        )

    async def _load_preview_entry(
        self, source: Path, key: tuple[str, int, int], epoch: int, cleanup_id: str | None = None,
    ) -> _PreviewCacheEntry:
        decoded = await self._load_source_working_srgb(source)
        entry = await asyncio.to_thread(self._build_fit_entry, await self._with_cleanup(source, decoded, cleanup_id))
        if cleanup_id:
            entry.original_view = await asyncio.to_thread(lambda: decoded.resized(_PREVIEW_MAX_EDGE).to_image())
        with self._preview_cache_lock:
            if self._cache_epoch == epoch and self._preview_cache_size > 0:
                self._preview_cache[key] = entry
                self._preview_cache.move_to_end(key)
                while len(self._preview_cache) > self._preview_cache_size:
                    self._preview_cache.popitem(last=False)
        return entry

    async def _get_or_build_fullres_entry(self, source: Path, cleanup_id: str | None = None) -> _FullResCacheEntry:
        key = self._image_cache_key(source, cleanup_id)
        with self._preview_cache_lock:
            cached = self._fullres_cache.get(key)
            if cached is not None:
                self._fullres_cache.move_to_end(key)
                return cached
            epoch = self._cache_epoch
            task = self._share_preview_build(
                self._fullres_builds, key, lambda: self._load_fullres_entry(source, key, epoch, cleanup_id),
            )
        return await asyncio.shield(task)

    def _build_fullres_entry(self, before: WorkingImage) -> _FullResCacheEntry:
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
        return _FullResCacheEntry(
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

    async def _load_fullres_entry(
        self, source: Path, key: tuple[str, int, int], epoch: int, cleanup_id: str | None = None,
    ) -> _FullResCacheEntry:
        before = await self._load_source_working_srgb(source)
        entry = await asyncio.to_thread(self._build_fullres_entry, await self._with_cleanup(source, before, cleanup_id))
        if cleanup_id:
            entry.original_view = await asyncio.to_thread(before.to_image)
        with self._preview_cache_lock:
            if self._cache_epoch == epoch:
                self._fullres_cache[key] = entry
                self._fullres_cache.move_to_end(key)
                self._trim_fullres_cache()
        return entry

    def _trim_fullres_cache(self) -> None:
        # Called under the preview lock. Keep at least the active native image.
        while len(self._fullres_cache) > 1:
            if len(self._fullres_cache) <= 3 and sum(
                item.base_buffer_bytes for item in self._fullres_cache.values()
            ) <= 768 * 1024**2:
                break
            self._fullres_cache.popitem(last=False)

    async def resolve_color_match(
        self,
        settings: ColorMatchSettings | None,
        *,
        include_write_roots: bool = True,
        allow_zero_strength: bool = False,
    ) -> PreparedColorMatch | None:
        """Resolve and decode raster or RAW color-match references using shared path security."""
        return await resolve_color_match_reference(
            self,
            settings,
            include_write_roots=include_write_roots,
            allow_zero_strength=allow_zero_strength,
        )

    async def export_color_match_lut(
        self,
        settings: ColorMatchSettings,
        *,
        input_path: str | None = None,
        name: str | None = None,
        save_to_library: bool = True,
    ) -> tuple[str, LutAsset | None]:
        """Generate a .cube 3D LUT from reference color match and optionally store in LutLibrary."""
        return await export_color_match_lut_asset(
            self,
            settings,
            input_path=input_path,
            name=name,
            save_to_library=save_to_library,
        )

    async def _resolve_color_match(
        self,
        settings: ColorMatchSettings | None,
    ) -> PreparedColorMatch | None:
        return await self.resolve_color_match(
            settings,
            include_write_roots=True,
            allow_zero_strength=False,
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
        if preset.export_format in {"jpg", "webp"} and preset.export_bit_depth != 8:
            label = "JPEG" if preset.export_format == "jpg" else "WebP"
            raise ValueError(f"{label} supports only 8-bit export; select 16-bit PNG or TIFF instead.")

    def _clothing_matte(
        self,
        preset: PresetConfig,
        results: list[SemanticMatte] | None = None,
    ) -> Callable[[RGBImage], NDArray[np.float32]] | None:
        if preset.adjustments.clothing == ColorAdjustments():
            return None

        def matte(image: RGBImage) -> NDArray[np.float32]:
            if not self.local_compute.clothing_segmenter.available:
                return np.zeros(image.shape[:2], dtype=np.float32)
            semantic = self.local_compute.clothing_segmenter.matte(image)
            if results is not None:
                results.append(semantic)
            return semantic.clothing

        return matte

    def _semantic_matte_resolver(self) -> Callable[[RGBImage], SemanticMatte | None]:
        def resolve(image: RGBImage) -> SemanticMatte | None:
            if not self.local_compute.clothing_segmenter.available:
                return None
            return self.local_compute.clothing_segmenter.matte(image, include_body_skin=True)

        return resolve

    def _remember_source_thumbnail(
        self, key: tuple[str, int, int, int], image: Image.Image,
    ) -> None:
        with self._preview_cache_lock:
            self._source_thumb_cache[key] = image
            self._source_thumb_cache.move_to_end(key)
            while len(self._source_thumb_cache) > 128:
                self._source_thumb_cache.popitem(last=False)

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

        if max_edge <= 1200:
            disk_hit = await asyncio.to_thread(
                self._disk_thumb_cache.get, source, stat.st_mtime_ns, stat.st_size, max_edge,
            )
            if disk_hit is not None:
                self._remember_source_thumbnail(cache_key, disk_hit)
                return disk_hit

        if source.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
            result: Image.Image | None = None
            if self._can_decode_raw_in_memory(source):
                result = await asyncio.to_thread(extract_fast_raw_thumbnail, source, max_edge)
            if result is None:
                working = await self._load_source_working_srgb(source, half_size=(max_edge <= 1600))
                result = await asyncio.to_thread(lambda: working.resized(max_edge).to_image())
        else:
            result = await asyncio.to_thread(decode_raster_thumbnail, source, max_edge)

        if max_edge <= 1200:
            self._remember_source_thumbnail(cache_key, result)
            await asyncio.to_thread(
                self._disk_thumb_cache.put, source, stat.st_mtime_ns, stat.st_size, max_edge, result,
            )
        return result

    async def render_preview(
        self,
        path: str,
        preset: PresetConfig,
    ) -> tuple[Image.Image, Image.Image, int, list[PreviewFaceRegion]]:
        preview = await self.render_preview_details(path, preset)
        return preview.before, preview.after, preview.faces, preview.face_regions

    async def prefetch_preview(
        self,
        path: str | Path,
        *,
        preset: PresetConfig | None = None,
        warm_stage1: bool = False,
    ) -> dict[str, Any]:
        """Low-priority, single-concurrency, preemptible neighbor prefetch for filmstrip ±1 switching."""
        started = time.perf_counter()
        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        if preset:
            preset = mix_ai_adjustments(preset)
        cleanup_id = preset.adjustments.cleanup_id if preset else None
        key = self._image_cache_key(source, cleanup_id)
        if self._preview_cache_size > 0:
            with self._preview_cache_lock:
                cached = self._preview_cache.get(key)
                if cached is not None:
                    self._preview_cache.move_to_end(key)
                    return {
                        "input_path": str(source),
                        "warmed": True,
                        "cached": True,
                        "cancelled": False,
                        "faces": cached.face_summary.faces_detected,
                        "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
                    }

        start_gen = self._foreground_generation
        epoch = self._cache_epoch
        async with self._prefetch_lock:
            if self._foreground_generation != start_gen or self._cache_epoch != epoch:
                return {
                    "input_path": str(source),
                    "warmed": False,
                    "cached": False,
                    "cancelled": True,
                    "faces": 0,
                    "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
                }
            if self._preview_cache_size > 0:
                with self._preview_cache_lock:
                    cached = self._preview_cache.get(key)
                    if cached is not None:
                        self._preview_cache.move_to_end(key)
                        return {
                            "input_path": str(source),
                            "warmed": True,
                            "cached": True,
                            "cancelled": False,
                            "faces": cached.face_summary.faces_detected,
                            "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
                        }

            decoded = await self._load_source_working_srgb(source)
            if self._foreground_generation != start_gen or self._cache_epoch != epoch:
                return {
                    "input_path": str(source),
                    "warmed": False,
                    "cached": False,
                    "cancelled": True,
                    "faces": 0,
                    "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
                }

            cleaned = await self._with_cleanup(source, decoded, cleanup_id)
            entry = await asyncio.to_thread(self._build_fit_entry, cleaned)
            if cleanup_id:
                entry.original_view = await asyncio.to_thread(lambda: decoded.resized(_PREVIEW_MAX_EDGE).to_image())
            if self._foreground_generation != start_gen or self._cache_epoch != epoch:
                return {
                    "input_path": str(source),
                    "warmed": False,
                    "cached": False,
                    "cancelled": True,
                    "faces": entry.face_summary.faces_detected,
                    "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
                }
            if self._preview_cache_size > 0:
                with self._preview_cache_lock:
                    self._preview_cache[key] = entry
                    self._preview_cache.move_to_end(key)
                    while len(self._preview_cache) > self._preview_cache_size:
                        self._preview_cache.popitem(last=False)
            if warm_stage1 and preset is not None and self._foreground_generation == start_gen:
                with contextlib.suppress(Exception):
                    await self._render_precision(
                        self.local_compute,
                        WorkingImage(entry.before.rgb.copy()),
                        preset,
                        entry.face_summary,
                        None,
                        None,
                        analyzed_faces=entry.analyzed_faces,
                        apply_post_crop_vignette=False,
                        stage1_cache_entry=entry,
                    )
            return {
                "input_path": str(source),
                "warmed": True,
                "cached": False,
                "cancelled": False,
                "faces": entry.face_summary.faces_detected,
                "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }

    async def _build_preview_semantic_mask(
        self, entry: _PreviewCacheEntry, preset: PresetConfig, mask_key: str,
    ) -> str | None:
        epoch = self._cache_epoch

        async def build() -> str | None:
            return await asyncio.to_thread(
                build_packed_semantic_mask_b64,
                entry, preset.adjustments.framing, self.local_compute.subject_masker,
                self.local_compute.clothing_segmenter, _geometry_signature(preset),
                reuse_source_matte=not _geometry_is_active(preset),
            )

        with self._preview_cache_lock:
            task = self._share_preview_build(self._semantic_mask_builds, mask_key, build)
        mask = await asyncio.shield(task)
        return mask if epoch == self._cache_epoch else None

    async def render_preview_semantic_mask(
        self, path: str, preset: PresetConfig, mask_key: str,
    ) -> str | None:
        """Return the packed mask for an existing fit preview without rendering the photo again."""
        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        key = self._image_cache_key(source, preset.adjustments.cleanup_id)
        with self._preview_cache_lock:
            entry = self._preview_cache.get(key)
        if entry is None or preview_semantic_mask_key(entry, preset, self._cache_epoch) != mask_key:
            return None
        return await self._build_preview_semantic_mask(entry, preset, mask_key)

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
        include_semantic_mask: bool = True,
        include_clothing_mask: bool = False,
    ) -> PreviewRender:
        preset = mix_ai_adjustments(preset)
        self._foreground_generation += 1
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

        epoch = self._cache_epoch
        entry = await self._get_or_build_preview_entry(source, preset.adjustments.cleanup_id)
        before = WorkingImage(entry.before.rgb.copy())
        view = entry.view
        faces = entry.face_summary
        clothing_results = [] if include_clothing_mask or preset.adjustments.clothing != ColorAdjustments() else None
        mask_preview = (
            (portrait_mask, np.zeros((view.height, view.width), dtype=np.uint8))
            if portrait_mask else None
        )

        geometry_key = _geometry_signature(preset)
        geometry_active = _geometry_is_active(preset)
        source_sha = None if geometry_active else entry.source_sha256
        view_arr = np.asarray(view, dtype=np.uint8)

        def cached_subject_matte(image: RGBImage) -> NDArray[np.float32]:
            with entry.lock:
                if (
                    entry.subject_matte is None
                    or entry.subject_matte.shape != image.shape[:2]
                    or entry.subject_geometry_key != geometry_key
                ):
                    if (
                        not geometry_active
                        and entry.pre_subject_matte is not None
                        and entry.pre_subject_matte.shape == image.shape[:2]
                    ):
                        entry.subject_matte = entry.pre_subject_matte
                    else:
                        entry.subject_matte = _invoke_subject_matte(
                            self.local_compute.subject_masker,
                            image if geometry_active else view_arr,
                            source_sha256=source_sha,
                            matte_source=None if geometry_active else entry.matte_source,
                        )
                        if not geometry_active:
                            entry.pre_subject_matte = entry.subject_matte
                    entry.subject_geometry_key = geometry_key
                return entry.subject_matte

        def cached_depth_map(image: RGBImage) -> NDArray[np.float32] | None:
            with entry.lock:
                if (
                    entry.depth_map is None
                    or entry.depth_map.shape != image.shape[:2]
                    or entry.depth_geometry_key != geometry_key
                ):
                    entry.depth_map = self.local_compute.depth_map(
                        image if geometry_active else view_arr, source_sha256=source_sha,
                    )
                    entry.depth_geometry_key = geometry_key
                return entry.depth_map

        def cached_surface_normals(image: RGBImage) -> NDArray[np.float32] | None:
            with entry.lock:
                if (
                    entry.surface_normals is None
                    or entry.surface_normals.shape[:2] != image.shape[:2]
                    or entry.surface_normals_geometry_key != geometry_key
                ):
                    entry.surface_normals = self.local_compute.surface_normals(
                        image if geometry_active else view_arr, source_sha256=source_sha,
                    )
                    entry.surface_normals_geometry_key = geometry_key
                return entry.surface_normals

        def cached_clothing_matte(image: RGBImage) -> NDArray[np.float32]:
            if not self.local_compute.clothing_segmenter.available:
                return np.zeros(image.shape[:2], dtype=np.float32)
            with entry.lock:
                if (
                    entry.clothing_matte is None
                    or entry.clothing_matte.clothing.shape != image.shape[:2]
                    or entry.clothing_geometry_key != geometry_key
                ):
                    if (
                        not geometry_active
                        and entry.pre_clothing_matte is not None
                        and entry.pre_clothing_matte.clothing.shape == image.shape[:2]
                    ):
                        entry.clothing_matte = entry.pre_clothing_matte
                    else:
                        entry.clothing_matte = _invoke_clothing_matte(
                            self.local_compute.clothing_segmenter,
                            image if geometry_active else view_arr,
                            include_body_skin=False,
                            source_sha256=source_sha,
                        )
                        if not geometry_active:
                            entry.pre_clothing_matte = entry.clothing_matte
                    entry.clothing_geometry_key = geometry_key
                matte_obj = entry.clothing_matte
            if clothing_results is not None:
                clothing_results.append(matte_obj)
            return matte_obj.clothing

        def cached_semantic_matte(image: RGBImage) -> SemanticMatte | None:
            if not self.local_compute.clothing_segmenter.available:
                return None
            with entry.lock:
                if (
                    entry.clothing_matte is None
                    or entry.clothing_matte.clothing.shape != image.shape[:2]
                    or entry.clothing_geometry_key != geometry_key
                    or entry.clothing_matte.body_skin is None
                ):
                    if (
                        not geometry_active
                        and entry.pre_clothing_matte is not None
                        and entry.pre_clothing_matte.clothing.shape == image.shape[:2]
                        and entry.pre_clothing_matte.body_skin is not None
                    ):
                        entry.clothing_matte = entry.pre_clothing_matte
                    else:
                        entry.clothing_matte = _invoke_clothing_matte(
                            self.local_compute.clothing_segmenter,
                            image if geometry_active else view_arr,
                            include_body_skin=True,
                            source_sha256=source_sha,
                        )
                        if not geometry_active:
                            entry.pre_clothing_matte = entry.clothing_matte
                    entry.clothing_geometry_key = geometry_key
                return entry.clothing_matte

        if _outer_flyaway_requested(preset):
            with entry.lock:
                if entry.pre_subject_matte is None or entry.pre_subject_matte.shape != view_arr.shape[:2]:
                    entry.pre_subject_matte = _invoke_subject_matte(
                        self.local_compute.subject_masker,
                        view_arr,
                        source_sha256=entry.source_sha256,
                        matte_source=entry.matte_source,
                    )
                pre_subject = entry.pre_subject_matte
        else:
            pre_subject = None
        need_clothing_for_retouch = (
            _clothing_matte_needed_for_retouch(preset)
            and self.local_compute.clothing_segmenter.available
        )
        if need_clothing_for_retouch:
            with entry.lock:
                if (
                    entry.pre_clothing_matte is None
                    or entry.pre_clothing_matte.clothing.shape != view_arr.shape[:2]
                ):
                    entry.pre_clothing_matte = _invoke_clothing_matte(
                        self.local_compute.clothing_segmenter,
                        view_arr,
                        include_body_skin=False,
                        source_sha256=entry.source_sha256,
                    )
                pre_clothing = entry.pre_clothing_matte.clothing
        else:
            pre_clothing = None

        with entry.lock:
            if (
                abs(preset.adjustments.dehaze) > 1e-4
                or local_layers_need_dehaze(preset.adjustments.local_adjustments)
            ) and entry.atmospheric_light is None:
                entry.atmospheric_light = estimate_atmospheric_light(before.rgb)
            entry_airlight = entry.atmospheric_light

        preview_geom_outputs: dict[str, Any] = {}
        local_preview = LocalMaskPreview(local_mask_layer_id) if local_mask_layer_id else None
        edited, _ = await self._render_precision(
            self.local_compute,
            before,
            preset,
            faces,
            clothing_results,
            mask_preview,
            analyzed_faces=entry.analyzed_faces,
            analyzed_bodies=entry.analyzed_bodies,
            subject_matte_fn=cached_subject_matte,
            clothing_matte_fn=cached_clothing_matte if clothing_results is not None else None,
            semantic_matte_fn=cached_semantic_matte,
            depth_map_fn=cached_depth_map,
            surface_normals_fn=cached_surface_normals,
            source_sha256=source_sha,
            precomputed_subject_matte=pre_subject,
            precomputed_clothing_matte=pre_clothing,
            atmospheric_light=entry_airlight,
            apply_post_crop_vignette=False,
            stage1_cache_entry=entry,
            capture_geom_outputs=preview_geom_outputs,
            local_preview=local_preview,
        )

        if include_clothing_mask and not clothing_results:
            # Neutral clothing color skips the adjustment callback. Only the
            # inspector requests this extra output, and it shares the fit cache.
            warped = preview_geom_outputs.get("warped_retouched")
            mask_source = np.asarray(warped.to_image(), dtype=np.uint8) if warped is not None else view_arr
            await asyncio.to_thread(cached_clothing_matte, mask_source)

        if prepared_color_match is not None and prepared_color_match.settings.strength > 0:
            stat = source.stat()
            preset_sig = preset.model_dump_json()
            pre_cm_key = (f"{source}:{stat.st_mtime_ns}:{stat.st_size}", preset_sig)
            edited_pre_cm_view = edited.to_image()
            with self._preview_cache_lock:
                self._fit_graded_cache[pre_cm_key] = edited_pre_cm_view
                self._fit_graded_cache.move_to_end(pre_cm_key)
                while len(self._fit_graded_cache) > 6:
                    self._fit_graded_cache.popitem(last=False)
            skin_mask = None
            subject_mask = None
            cm_faces = preview_geom_outputs.get("warped_faces") or entry.analyzed_faces
            if prepared_color_match.settings.protect_skin and cm_faces:
                skin_mask = (
                    np.maximum.reduce([face.skin_mask for face in cm_faces]).astype(np.float32)
                    / 255.0
                )
            if prepared_color_match.settings.region_match:
                subject_mask = preview_geom_outputs.get("subject_matte")
                if subject_mask is None:
                    subject_mask = cached_subject_matte(
                        np.asarray(edited_pre_cm_view, dtype=np.uint8) if geometry_active else view_arr
                    )
            edited = apply_color_match_to_working(
                edited,
                prepared_color_match,
                base_view=edited_pre_cm_view,
                skin_mask=skin_mask,
                subject_mask=subject_mask,
            )

        edited, _, _ = apply_post_grade_manual_edits(
            edited,
            preset,
            full_size=before.size,
            freq_sep_view=freq_sep_view,
            record_layers=False,
            inpainter=self.local_compute.engine.inpainter,
        )
        frame = Frame.create(before.size, preset.adjustments.framing)
        native_frame = Frame.create(entry.native_size, preset.adjustments.framing)
        framing_sig = preset.adjustments.framing.model_dump_json()
        with entry.lock:
            if entry.framed_before_cache is not None and entry.framed_before_cache[0] == framing_sig:
                framed_before = entry.framed_before_cache[1]
            else:
                framed_before = frame.apply(entry.original_view or view)
                entry.framed_before_cache = (framing_sig, framed_before)
        regions = build_framed_face_regions(faces.subject_regions, frame, framed_before.size)
        diagnostics = _build_face_diagnostics(
            regions, entry.base_face_metrics, preset, preview_geom_outputs.get("whitening_curves"),
            preview_geom_outputs.get("neutral_gray_maps"),
        )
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
        local_mask_overlay = (
            _local_preview_mask(local_preview.mask, frame)
            if local_preview is not None and local_preview.mask is not None else None
        )

        with entry.lock:
            entry.semantic_geometry = (
                geometry_key, preview_geom_outputs.get("warped_faces", entry.analyzed_faces),
                preview_geom_outputs.get("displacement_patch"),
            )
        include_semantic_mask = include_semantic_mask or self._preview_cache_size == 0
        semantic_mask_key = (
            preview_semantic_mask_key(entry, preset, epoch)
            if epoch == self._cache_epoch and (include_semantic_mask or freq_sep_view == "composite") else None
        )
        semantic_mask = (
            await self._build_preview_semantic_mask(entry, preset, semantic_mask_key)
            if include_semantic_mask and semantic_mask_key is not None else None
        )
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
            semantic_mask=semantic_mask,
            semantic_mask_key=semantic_mask_key,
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
        return await render_fullres_roi_preview(
            self,
            source,
            preset,
            portrait_mask=portrait_mask,
            color_match=color_match,
            crop_rect=crop_rect,
            freq_sep_view=freq_sep_view,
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
                or local_layers_need_semantic_context(preset.adjustments.local_adjustments)
            )
            else None,
            lut=lut,
            semantic_matte_fn=self._semantic_matte_resolver(),
        )
        return adjusted, append_adjustment_layer_plans(
            layers,
            preset,
            adjustments_changed=(adjusted is not graded),
            detail_notes="Global and masked color adjustments with image detail controls",
        )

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
        semantic_matte_fn: Callable[[RGBImage], SemanticMatte | None] | None = None,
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
        stage1_cache_entry: _PreviewCacheEntry | None = None,
        capture_geom_outputs: dict[str, Any] | None = None,
        local_preview: LocalMaskPreview | None = None,
    ) -> tuple[WorkingImage, list[LayerPlan]]:
        clothing_matte = clothing_matte_fn or self._clothing_matte(preset, clothing_results)
        raw_subject_matte = subject_matte_fn or self.local_compute.subject_masker.matte
        raw_depth_map = depth_map_fn or self.local_compute.depth_map
        raw_surface_normals = surface_normals_fn or self.local_compute.surface_normals
        geometry_active = _geometry_is_active(preset)
        original_u8: RGBImage | None = None

        def map_source(image: RGBImage) -> RGBImage:
            nonlocal original_u8
            if geometry_active or image.shape[:2] != base.rgb.shape[:2]:
                return image
            if original_u8 is None:
                view = stage1_cache_entry.view if stage1_cache_entry is not None else base.to_image()
                original_u8 = np.asarray(view, dtype=np.uint8)
            return original_u8

        cached_matte_holder: list[NDArray[np.float32]] = (
            [precomputed_subject_matte] if precomputed_subject_matte is not None else []
        )
        def subject_matte(arr: RGBImage) -> NDArray[np.float32]:
            if cached_matte_holder and cached_matte_holder[0].shape == arr.shape[:2]:
                return cached_matte_holder[0]
            computed = raw_subject_matte(map_source(arr))
            cached_matte_holder[:] = [computed]
            return computed

        def depth_map(image: RGBImage) -> NDArray[np.float32] | None:
            return raw_depth_map(map_source(image))

        def surface_normals(image: RGBImage) -> NDArray[np.float32] | None:
            return raw_surface_normals(map_source(image))
        resolved_semantic_matte_fn = semantic_matte_fn or self._semantic_matte_resolver()
        lut = self._selected_lut(preset)
        effective_provider = (
            provider.local
            if isinstance(provider, HybridComputeProvider) and provider.is_local_fallback
            else provider
        )
        if isinstance(effective_provider, LocalComputeProvider):
            def _run_local_precision() -> tuple[WorkingImage, list[LayerPlan], bool]:
                can_cache_stage1 = (
                    stage1_cache_entry is not None
                    and mask_preview is None
                    and session_tone_targets is None
                    and capture_retouch_stage is None
                    and capture_gray_canvas is None
                )
                s1_sig = build_stage1_retouch_signature(preset) if can_cache_stage1 else None
                entry_guard = stage1_cache_entry.lock if stage1_cache_entry is not None else contextlib.nullcontext()
                working_base = base
                restored_u8 = None
                with entry_guard, use_preview_maps(
                    stage1_cache_entry.preview_maps if stage1_cache_entry is not None else None
                ):
                    cached_retouched = (
                        stage1_cache_entry.stage1_retouched
                        if can_cache_stage1
                        and stage1_cache_entry is not None
                        and stage1_cache_entry.stage1_sig == s1_sig
                        else None
                    )
                    if cached_retouched is not None and stage1_cache_entry is not None:
                        retouched = WorkingImage(cached_retouched.rgb.copy())
                        layers_local = list(stage1_cache_entry.stage1_layers or ())
                        geom_outputs: dict[str, Any] = dict(stage1_cache_entry.stage1_geom_outputs or {})
                        pre_restored = stage1_cache_entry.stage1_pre_restored
                        restored_u8 = stage1_cache_entry.stage1_restored_u8
                    else:
                        pre_restored = False
                        if restore_is_active(preset.adjustments.restore):
                            restored_rgb, _ = apply_ai_restore(
                                base.rgb,
                                preset.adjustments.restore,
                                vision_suite=effective_provider.vision_suite,
                            )
                            working_base = WorkingImage(np.ascontiguousarray(restored_rgb, dtype=np.float32))
                            pre_restored = True

                        resolved_precomputed_matte = precomputed_subject_matte
                        outer_cfg = preset.adjustments.facial_details.outer_flyaway_removal
                        if resolved_precomputed_matte is None and outer_cfg.enabled and outer_cfg.strength > 0:
                            resolved_precomputed_matte = subject_matte(
                                np.asarray(working_base.to_image(), dtype=np.uint8)
                            )

                        geom_outputs = {}
                        resolved_bodies = analyzed_bodies
                        if resolved_bodies is None and not effective_provider.body_pose_available:
                            resolved_bodies = []
                        use_entry_caches = stage1_cache_entry is not None and not pre_restored
                        retouched, layers_local = effective_provider.retouch_precision(
                            working_base,
                            preset,
                            faces,
                            faces=analyzed_faces,
                            bodies=resolved_bodies,
                            mask_preview=mask_preview,
                            capture_gray_canvas=capture_gray_canvas,
                            background_luma_override=(
                                stage1_cache_entry.background_luma if use_entry_caches and stage1_cache_entry is not None else None
                            ),
                            face_crop_cache=(
                                stage1_cache_entry.face_crop_cache if use_entry_caches and stage1_cache_entry is not None else None
                            ),
                            subject_matte=resolved_precomputed_matte,
                            clothing_matte=precomputed_clothing_matte,
                            session_tone_targets=session_tone_targets,
                            capture_geometry_outputs=geom_outputs,
                            perception_cache=(
                                stage1_cache_entry.perception_cache if use_entry_caches and stage1_cache_entry is not None else None
                            ),
                        )
                        if can_cache_stage1 and stage1_cache_entry is not None:
                            stage1_cache_entry.stage1_retouched = WorkingImage(retouched.rgb.copy())
                            stage1_cache_entry.stage1_layers = list(layers_local)
                            stage1_cache_entry.stage1_geom_outputs = dict(geom_outputs)
                            stage1_cache_entry.stage1_pre_restored = pre_restored
                            if pre_restored:
                                restored_u8 = np.asarray(working_base.to_image(), dtype=np.uint8)
                            stage1_cache_entry.stage1_restored_u8 = restored_u8
                            stage1_cache_entry.stage1_sig = s1_sig
                if "warped_subject_matte" in geom_outputs:
                    cached_matte_holder[:] = [geom_outputs["warped_subject_matte"]]
                elif "displacement_patch" in geom_outputs and cached_matte_holder:
                    from portrait_craft.retouch.liquify import warp_mask_by_displacement

                    cached_matte_holder[:] = [
                        warp_mask_by_displacement(cached_matte_holder[0], geom_outputs["displacement_patch"])
                    ]

                if capture_retouch_stage is not None:
                    capture_retouch_stage.append(retouched)
                resolved_faces = geom_outputs.get("warped_faces", analyzed_faces)
                if preset.look == "vivid" and subject_matte_fn is not None:
                    from portrait_craft.retouch.look import apply_vivid_grade_float

                    pixels = retouched.to_image()
                    matte = subject_matte(np.asarray(pixels, dtype=np.uint8))
                    graded = WorkingImage(apply_vivid_grade_float(retouched.rgb, matte))
                else:
                    grade_skin_matte = (
                        build_grade_skin_matte(resolved_faces, retouched.rgb.shape[:2])
                        if (
                            preset.strengths.warmth_shift != 0
                            or preset.strengths.highlight_recovery > 0
                        )
                        else None
                    )
                    grade_matte = None
                    if needs_grade_subject(preset, grade_skin_matte):
                        if cached_matte_holder and cached_matte_holder[0].shape == retouched.rgb.shape[:2]:
                            grade_matte = cached_matte_holder[0]
                        else:
                            reference = (
                                stage1_cache_entry.view
                                if stage1_cache_entry is not None and not geometry_active else retouched.to_image()
                            )
                            grade_matte = subject_matte(np.asarray(reference, dtype=np.uint8))
                    try:
                        graded = effective_provider.color_grade_precision(
                            retouched, preset, subject_matte=grade_matte, skin_matte=grade_skin_matte,
                        )
                    except TypeError:
                        try:
                            graded = effective_provider.color_grade_precision(
                                retouched, preset, subject_matte=grade_matte,
                            )
                        except TypeError:
                            graded = effective_provider.color_grade_precision(retouched, preset)
                if resolved_faces is None and (
                    relight_is_active(preset.adjustments.relight)
                    or face_restore_is_active(preset.adjustments.restore)
                    or preset.adjustments.detail.sharpening > 0
                    or preset.adjustments.detail.clarity > 0
                    or local_layers_need_semantic_context(preset.adjustments.local_adjustments)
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
                        source_faces=geom_outputs.get("source_faces", analyzed_faces),
                        local_preview=local_preview,
                        full_source_u8=restored_u8 if restored_u8 is not None else np.asarray(working_base.to_image(), dtype=np.uint8),
                        displacement=geom_outputs.get("displacement_patch"),
                        source_sha256=None if pre_restored else source_sha256,
                        lut=lut,
                        atmospheric_light=atmospheric_light,
                        apply_post_crop_vignette=apply_post_crop_vignette,
                        skip_restore=pre_restored,
                        parsed_by_face=geom_outputs.get("parsed_by_face"),
                        semantic_matte_fn=resolved_semantic_matte_fn,
                    )
                )
                if capture_geom_outputs is not None:
                    capture_geom_outputs["displacement_patch"] = geom_outputs.get("displacement_patch")
                    capture_geom_outputs["whitening_curves"] = geom_outputs.get("whitening_curves")
                    capture_geom_outputs["neutral_gray_maps"] = geom_outputs.get("neutral_gray_maps")
                    if resolved_faces is not None:
                        capture_geom_outputs["warped_faces"] = resolved_faces
                    if cached_matte_holder:
                        capture_geom_outputs["subject_matte"] = cached_matte_holder[0]
                    if geometry_active:
                        capture_geom_outputs["warped_retouched"] = retouched
                return adjusted_local, layers_local, (adjusted_local.rgb is not graded.rgb) or pre_restored

            adjusted, layers, adjustments_changed = await asyncio.to_thread(_run_local_precision)
        else:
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
                or local_layers_need_semantic_context(preset.adjustments.local_adjustments)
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
                semantic_matte_fn=resolved_semantic_matte_fn,
            )
            adjusted = base.apply_8bit_edit(view, adjusted_view)
            adjustments_changed = adjusted_view is not graded_view

        return adjusted, append_adjustment_layer_plans(
            layers,
            preset,
            adjustments_changed=adjustments_changed,
            detail_notes="Floating-point global and masked color/detail adjustments",
        )

    async def analyze_autopilot(self, path: str, cleanup_id: str | None = None) -> AutoPilotResult:
        """Compute face-aware automatic exposure, white balance, and preset recommendation."""
        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        entry = await self._get_or_build_preview_entry(source, cleanup_id)
        view_arr = np.asarray(entry.view, dtype=np.uint8)

        def _run_autopilot() -> AutoPilotResult:
            with entry.lock:
                matte = entry.pre_subject_matte
                if matte is None or matte.shape != view_arr.shape[:2]:
                    matte = _invoke_subject_matte(
                        self.local_compute.subject_masker,
                        view_arr,
                        source_sha256=entry.source_sha256,
                        matte_source=entry.matte_source,
                    )
                    entry.pre_subject_matte = matte
            return compute_autopilot(
                entry.before.rgb,
                entry.analyzed_faces,
                vision_suite=self.local_compute.vision_suite,
                subject_matte=matte,
                source_sha256=entry.source_sha256,
            )

        return await asyncio.to_thread(_run_autopilot)

    async def analyze_auto_upright(self, path: str, cleanup_id: str | None = None) -> Any:
        """Estimate neural camera horizon roll (`straighten_angle`) and vertical keystone (`perspective_vertical`)."""
        from portrait_craft.core.framing import AutoUprightResult, estimate_auto_upright

        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        entry = await self._get_or_build_preview_entry(source, cleanup_id)
        view_arr = np.asarray(entry.view, dtype=np.uint8)

        def _run_upright() -> AutoUprightResult:
            with entry.lock:
                matte = entry.pre_subject_matte
                if matte is None or matte.shape != view_arr.shape[:2]:
                    matte = _invoke_subject_matte(
                        self.local_compute.subject_masker,
                        view_arr,
                        source_sha256=entry.source_sha256,
                        matte_source=entry.matte_source,
                    )
                    entry.pre_subject_matte = matte
            return estimate_auto_upright(entry.before.rgb, subject_matte=matte)

        return await asyncio.to_thread(_run_upright)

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
        entry = await self._get_or_build_preview_entry(source, preset.adjustments.cleanup_id)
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
            full_grade_skin = (
                build_grade_skin_matte(entry.analyzed_faces, (h, w))
                if (
                    preset.strengths.warmth_shift != 0
                    or preset.strengths.highlight_recovery > 0
                )
                else None
            )
            patch_skin = full_grade_skin[y0:y1, x0:x1] if full_grade_skin is not None else None
            patch_matte = (
                self.local_compute.subject_masker.matte(np.asarray(entry.view, dtype=np.uint8))[y0:y1, x0:x1]
                if needs_grade_subject(preset, patch_skin)
                else None
            )
            try:
                graded_patch = self.local_compute.color_grade_precision(
                    patch_img, preset, subject_matte=patch_matte, skin_matte=patch_skin,
                ).rgb
            except TypeError:
                try:
                    graded_patch = self.local_compute.color_grade_precision(
                        patch_img, preset, subject_matte=patch_matte,
                    ).rgb
                except TypeError:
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
        return await self.render_preset_configs_thumbnails(
            path,
            presets_to_render,
            max_edge=max_edge,
            cache_tokens=tuple(target_names),
        )

    async def render_preset_configs_thumbnails(
        self,
        path: str,
        presets_to_render: list[PresetConfig],
        *,
        max_edge: int = 180,
        cache_tokens: tuple[str, ...] | None = None,
    ) -> tuple[Path, dict[str, str]]:
        """Render small real-photo previews for arbitrary PresetConfig objects (v1 or v2)."""
        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        if not 80 <= max_edge <= 320:
            raise ValueError("Preset thumbnail max_edge must be between 80 and 320 pixels.")

        stat = source.stat()
        tokens = cache_tokens or tuple(p.name for p in presets_to_render)
        cache_key = (str(source), stat.st_mtime_ns, stat.st_size, max_edge, tokens)
        with self._preview_cache_lock:
            cached = self._preset_thumb_cache.get(cache_key)
            if cached is not None:
                self._preset_thumb_cache.move_to_end(cache_key)
                return source, dict(cached)

        preview_key = (str(source), stat.st_mtime_ns, stat.st_size)
        with self._preview_cache_lock:
            cached_preview = self._preview_cache.get(preview_key)
        if cached_preview is not None:
            with cached_preview.lock:
                thumb_working = cached_preview.before.resized(max_edge)
                ref_size = cached_preview.before.size
                ref_faces = cached_preview.analyzed_faces
                ref_subject = cached_preview.pre_subject_matte
        else:
            decoded = await self._load_source_working_srgb(source, half_size=True)
            det_working = decoded.resized(512)
            det_arr = np.asarray(det_working.to_image(), dtype=np.uint8)
            ref_size = det_working.size
            ref_faces = self.local_compute.engine.analyze(det_arr)
            ref_subject = None
            thumb_working = decoded.resized(max_edge)

        thumbnails = await asyncio.to_thread(
            render_preset_thumbnail_batch,
            local_compute=self.local_compute,
            thumb_working=thumb_working,
            ref_size=ref_size,
            ref_faces=ref_faces,
            ref_subject=ref_subject,
            presets_to_render=presets_to_render,
            lut_resolver=self._selected_lut,
        )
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
        return await inspect_session_identities_for_paths(
            self,
            paths,
            similarity_threshold=similarity_threshold,
        )

    async def render_full_precision_pair(
        self,
        input_path: str | Path,
        preset: PresetConfig,
        *,
        color_match_settings: ColorMatchSettings | None = None,
    ) -> tuple[WorkingImage, WorkingImage]:
        """Render full-resolution float32 (16-bit capable) before/after pair for lossless export."""
        preset = mix_ai_adjustments(preset)
        source_path = self.path_guard.validate_readable_path(
            input_path, must_exist=True, expect_dir=False,
        )
        if source_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source_path.suffix}")
        self.validate_export_preset(preset)
        validated_logo = validate_watermark_settings(preset.watermark, self.path_guard)
        color_match = (
            await self.resolve_color_match(color_match_settings)
            if color_match_settings is not None and color_match_settings.reference_path.strip()
            else None
        )

        provider = self.local_compute
        original_image = await self._load_source_working_srgb(source_path)
        base_image = await self._with_cleanup(source_path, original_image, preset.adjustments.cleanup_id)

        def _inspect_local() -> tuple[list[AnalyzedFace], list[Any], FaceDetectionSummary]:
            base_u8 = np.asarray(base_image.to_image(), dtype=np.uint8)
            f_list = provider.engine.analyze(base_u8)
            b_list = (
                provider.engine.analyze_bodies(base_u8)
                if provider.body_pose_available
                else []
            )
            summary = provider.engine.summarize(
                f_list,
                base_u8.shape,
                provider=provider.name,
                bodies=b_list,
            )
            return f_list, b_list, summary

        analyzed_faces, analyzed_bodies, face_summary = await asyncio.to_thread(_inspect_local)
        clothing_results = [] if preset.adjustments.clothing != ColorAdjustments() else None
        export_airlight = (
            estimate_atmospheric_light(base_image.rgb)
            if (
                abs(preset.adjustments.dehaze) > 1e-4
                or local_layers_need_dehaze(preset.adjustments.local_adjustments)
            )
            else None
        )
        pair_geom_outputs: dict[str, Any] = {}
        graded_image, _layers = await self._render_precision(
            provider,
            base_image,
            preset,
            face_summary,
            clothing_results,
            analyzed_faces=analyzed_faces,
            analyzed_bodies=analyzed_bodies,
            atmospheric_light=export_airlight,
            apply_post_crop_vignette=False,
            capture_geom_outputs=pair_geom_outputs,
        )
        if color_match is not None and color_match.settings.strength > 0:
            geom_warped = _geometry_is_active(preset) or bool(preset.adjustments.liquify_strokes)
            mask_view = graded_image.to_image() if geom_warped else base_image.to_image()
            skin_mask = None
            cm_faces = pair_geom_outputs.get("warped_faces") or analyzed_faces
            if color_match.settings.protect_skin:
                if cm_faces:
                    skin_mask = (
                        np.maximum.reduce([face.skin_mask for face in cm_faces]).astype(np.float32)
                        / 255.0
                    )
                else:
                    skin_mask = provider.skin_mask(mask_view, face_summary)
            subject_mask = None
            if color_match.settings.region_match:
                subject_mask = pair_geom_outputs.get("subject_matte")
                if subject_mask is None:
                    subject_mask = provider.subject_masker.matte(np.asarray(mask_view, dtype=np.uint8))
            graded_image = apply_color_match_to_working(
                graded_image,
                color_match,
                skin_mask=skin_mask,
                subject_mask=subject_mask,
            )

        graded_image, _freq_sep_result, _manual_layers = apply_post_grade_manual_edits(
            graded_image,
            preset,
            full_size=base_image.size,
            freq_sep_view="composite",
            record_layers=False,
            inpainter=self.local_compute.engine.inpainter,
        )
        frame = Frame.create(base_image.size, preset.adjustments.framing)
        before_framed = original_image.framed(frame).resized(preset.export_max_edge)
        after_framed = graded_image.framed(frame)
        if abs(preset.adjustments.vignette_amount) > 1e-4:
            after_framed = WorkingImage(
                apply_vignette(
                    after_framed.rgb,
                    preset.adjustments,
                    full_size=after_framed.size,
                    origin=(0, 0),
                )
            )
        after_export = after_framed.resized(preset.export_max_edge)
        if preset.watermark.enabled:
            after_export = apply_watermark(
                after_export,
                preset.watermark,
                logo_path=validated_logo,
            )
        return before_framed, after_export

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
        protected_sources: Sequence[Path] | None = None,
        protected_source_keys: frozenset[str] | None = None,
    ) -> ImageTaskResult:
        """Process one portrait image safely without altering the original file."""
        preset = mix_ai_adjustments(preset)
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

        effective_provider = (
            provider.local
            if isinstance(provider, HybridComputeProvider) and provider.is_local_fallback
            else provider
        )
        if isinstance(effective_provider, LocalComputeProvider) and self._can_decode_raw_in_memory(source_path):
            base_image = await self._load_source_working_srgb(source_path)
            working_path, intermediate_tiff = source_path, None
        else:
            working_path, intermediate_tiff = await self._stage_raw_decode(source_path, work_dir)
            base_image = await asyncio.to_thread(read_working_srgb, working_path)
        original_image = base_image
        base_image = await self._with_cleanup(source_path, original_image, preset.adjustments.cleanup_id)
        analyzed_faces: list[AnalyzedFace] | None = None
        analyzed_bodies: list[Any] | None = None
        # A path-based inspection would count a removed bystander and shift per-face edits.
        face_provider = self.local_compute if preset.adjustments.cleanup_id else effective_provider
        if isinstance(face_provider, LocalComputeProvider):
            def _inspect_local() -> tuple[list[AnalyzedFace], list[Any], FaceDetectionSummary]:
                base_u8 = np.asarray(base_image.to_image(), dtype=np.uint8)
                f_list = face_provider.engine.analyze(base_u8)
                b_list = (
                    face_provider.engine.analyze_bodies(base_u8)
                    if face_provider.body_pose_available
                    else []
                )
                summary = face_provider.engine.summarize(
                    f_list,
                    base_u8.shape,
                    provider=face_provider.name,
                    bodies=b_list,
                )
                return f_list, b_list, summary

            analyzed_faces, analyzed_bodies, face_summary = await asyncio.to_thread(_inspect_local)
        else:
            face_summary = await self._stage_face_inspect(provider, working_path)
        if face_summary.faces_detected == 0:
            warnings.append("No face detected; skin, facial detail, and local lighting stages skipped")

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
            if (
                abs(preset.adjustments.dehaze) > 1e-4
                or local_layers_need_dehaze(preset.adjustments.local_adjustments)
            )
            else None
        )
        export_geom_outputs: dict[str, Any] = {}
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
            capture_geom_outputs=export_geom_outputs,
        )
        for layer in layers:
            if layer.kind == "body_skin_tone" and not layer.visible:
                warnings.append(f"Body skin tone match skipped: {layer.notes}")
        if color_match is not None and color_match.settings.strength > 0:
            geom_warped = _geometry_is_active(preset) or bool(preset.adjustments.liquify_strokes)
            skin_mask = None
            subject_mask = None
            mask_view = graded_image.to_image() if geom_warped else base_image.to_image()
            cm_faces = export_geom_outputs.get("warped_faces") or analyzed_faces
            if color_match.settings.protect_skin:
                if cm_faces:
                    skin_mask = (
                        np.maximum.reduce([face.skin_mask for face in cm_faces]).astype(np.float32)
                        / 255.0
                    )
                else:
                    skin_mask = self.local_compute.skin_mask(mask_view, face_summary)
                if face_summary.faces_detected == 0:
                    warnings.append("No face detected; reference color match applied without skin protection")
            if color_match.settings.region_match:
                subject_mask = export_geom_outputs.get("subject_matte")
                if subject_mask is None:
                    subject_mask = self.local_compute.subject_masker.matte(
                        np.asarray(mask_view, dtype=np.uint8)
                    )
            graded_image = apply_color_match_to_working(
                graded_image,
                color_match,
                skin_mask=skin_mask,
                subject_mask=subject_mask,
            )
            layers.append(build_color_match_layer_plan(color_match))

        graded_image, freq_sep_result, manual_layers = apply_post_grade_manual_edits(
            graded_image,
            preset,
            full_size=base_image.size,
            freq_sep_view="composite",
            record_layers=True,
            inpainter=self.local_compute.engine.inpainter,
        )
        layers.extend(manual_layers)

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
        exif_summary = (
            extract_photo_exif_summary(source_path)
            if (preset.art_frame.enabled or preset.export_before_after)
            else None
        )
        if preset.art_frame.enabled and preset.art_frame.style != "none":
            export_image = apply_art_frame(export_image, exif_summary, preset.art_frame)

        stem = output_stem_override or source_path.stem
        ext = preset.export_format.lower()
        if ext in {"jpg", "webp"} and preset.export_bit_depth != 8:
            label = "JPEG" if ext == "jpg" else "WebP"
            raise ValueError(f"{label} supports only 8-bit export; select 16-bit PNG or TIFF instead.")
        if protected_source_keys is not None:
            guard_source_keys = protected_source_keys | self.path_guard.resolve_source_keys([source_path])
        else:
            guard_sources = list(protected_sources) if protected_sources else [source_path]
            if source_path not in guard_sources:
                guard_sources.append(source_path)
            guard_source_keys = self.path_guard.resolve_source_keys(guard_sources)
        export_path = self.path_guard.assert_target_not_source(
            exports_dir / f"{stem}.{ext}",
            (),
            resolved_source_keys=guard_source_keys,
        )
        source_exif = extract_source_exif(source_path) if preset.preserve_exif else None
        await asyncio.to_thread(
            save_working_image,
            export_image,
            export_path,
            export_format=ext,
            bit_depth=preset.export_bit_depth,
            quality=preset.export_quality,
            lossless=preset.webp_lossless,
            compression=preset.tiff_compression,
            export_color_space=preset.export_color_space,
            exif_bytes=source_exif,
        )

        before_after_path: Path | None = None
        if preset.export_before_after:
            before_for_promo = original_image.framed(frame).resized(preset.export_max_edge)
            after_for_promo = framed_export.resized(preset.export_max_edge)
            promo_working = build_before_after_promo(
                before_for_promo,
                after_for_promo,
                layout=preset.before_after_layout,
                exif_summary=exif_summary,
                signature=preset.art_frame.signature,
            )
            before_after_path = self.path_guard.assert_target_not_source(
                exports_dir / f"{stem}_compare.{ext}",
                (),
                resolved_source_keys=guard_source_keys,
            )
            await asyncio.to_thread(
                save_working_image,
                promo_working,
                before_after_path,
                export_format=ext,
                bit_depth=preset.export_bit_depth,
                quality=preset.export_quality,
                lossless=preset.webp_lossless,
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
                (),
                resolved_source_keys=guard_source_keys,
            )
            framed_before = original_image.framed(frame).to_image()
            framed_export_view = framed_export.to_image()
            proof_img = build_before_after_proof(framed_before, framed_export_view)
            proof_img.save(proof_path, format="JPEG", quality=92, subsampling=0, icc_profile=SRGB_ICC)

            proof_summary = face_summary.model_copy(
                update={"subject_regions": frame.regions(face_summary.subject_regions)},
            )
            detail_proof = build_facial_detail_proof(framed_before, framed_export_view, proof_summary)
            if detail_proof is not None:
                detail_proof_path = self.path_guard.assert_target_not_source(
                    proofs_dir / f"{stem}_face_100.jpg",
                    (),
                    resolved_source_keys=guard_source_keys,
                )
                detail_proof.save(detail_proof_path, format="JPEG", quality=95, subsampling=0, icc_profile=SRGB_ICC)
            else:
                warnings.append("No detected face inside the export framing; skipped 100% facial comparison")

        psd_path: Path | None = None
        if preset.create_psd:
            psd_dir.mkdir(parents=True, exist_ok=True)
            candidate_psd = self.path_guard.assert_target_not_source(
                psd_dir / f"{stem}.psd",
                (),
                resolved_source_keys=guard_source_keys,
            )
            psd_path = await assemble_export_psd(
                photocraft=self.photocraft,
                candidate_psd=candidate_psd,
                work_dir=work_dir,
                stem=stem,
                preset=preset,
                base_image=original_image,
                framed_export=framed_export,
                frame=frame,
                layers=layers,
                retouch_stage_holder=retouch_stage_holder,
                gray_canvas_holder=gray_canvas_holder,
                freq_sep_result=freq_sep_result,
                warnings=warnings,
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return ImageTaskResult(
            source_path=str(source_path),
            status="succeeded",
            output_export_path=str(export_path),
            output_psd_path=str(psd_path) if psd_path else None,
            output_proof_path=str(proof_path) if proof_path else None,
            output_detail_proof_path=str(detail_proof_path) if detail_proof_path else None,
            output_before_after_path=str(before_after_path) if before_after_path else None,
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
        target_tiff = work_dir / f"{uuid4().hex}_raw.tif"
        dt_is_custom = not isinstance(self.darktable, DarktableAdapter)
        dt_cli = None if dt_is_custom else self.darktable.discover_cli()
        if dt_is_custom or (xmp_candidate is not None and dt_cli is not None):
            developed = await self.darktable.develop_to_tiff(source_path, target_tiff, xmp_path=xmp_candidate)
            return developed, developed
        if self.raw_decoder.is_available():
            try:
                developed = await self.raw_decoder.develop_to_tiff(source_path, target_tiff)
                return developed, developed
            except Exception:
                if dt_cli is None:
                    raise
        developed = await self.darktable.develop_to_tiff(source_path, target_tiff, xmp_path=xmp_candidate)
        return developed, developed

    async def _stage_face_inspect(
        self,
        provider: ComputeProvider,
        working_path: Path,
    ) -> FaceDetectionSummary:
        return await provider.inspect_faces(working_path)
