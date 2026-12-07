"""Non-destructive portrait retouching pipeline and folder inspection."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.adapters.photocraft import PhotoCraftAdapter, PsdLayerArtifact
from portrait_craft.compute.base import ComputeProvider, ComputeRegistry
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.edit_settings import ColorAdjustments, PortraitMask
from portrait_craft.core.framing import Frame
from portrait_craft.core.luts import CubeLUT, LutLibrary
from portrait_craft.core.models import (
    ComputeMode,
    FaceDetectionSummary,
    FolderInspection,
    ImageFileInfo,
    ImageTaskResult,
    LayerPlan,
    PresetConfig,
    PreviewFaceRegion,
)
from portrait_craft.core.precision import (
    WorkingImage,
    read_working_srgb,
    save_working_image,
)
from portrait_craft.core.security import PathGuard
from portrait_craft.retouch.adjustments import apply_adjustments, apply_adjustments_float
from portrait_craft.retouch.clothing import SemanticMatte
from portrait_craft.retouch.color_match import PreparedColorMatch
from portrait_craft.retouch.engine import MaskPreview
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.manual_repair import apply_repairs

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
    return [
        LayerPlan(
            name=layer.name,
            kind="local_adjustment",
            opacity=layer.opacity,
            notes=f"{len(layer.strokes)} source-space brush strokes with feather and flow",
        )
        for layer in preset.adjustments.local_adjustments
        if layer.visible and layer.strokes
    ]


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
        layers.append(LayerPlan(
            name="Protected Background Blur",
            kind="background_blur",
            opacity=preset.adjustments.background_blur,
            notes="Overlapping-tile Gaussian blur outside the protected person matte",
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
    color = (240, 161, 92) if target == "skin" else (87, 190, 245)
    overlay = Image.new("RGBA", alpha.size, color)
    overlay.putalpha(alpha)
    return overlay


def _clothing_coverage(matte: NDArray[np.float32], frame: Frame) -> float:
    mask = _framed_clothing_mask(matte, frame)
    histogram = mask.histogram()
    return sum(histogram[89:]) / (mask.width * mask.height)


@dataclass(slots=True)
class PreviewRender:
    before: Image.Image
    after: Image.Image
    faces: int
    face_regions: list[PreviewFaceRegion]
    bodies: int
    body_face_indices: list[int | None]
    source_size: tuple[int, int]
    clothing_coverage: float | None = None
    clothing_mask: Image.Image | None = None
    portrait_mask: Image.Image | None = None


@dataclass(slots=True)
class _PreviewCacheEntry:
    """Cached 1200px decode + face/body inspection + lazy semantic mattes for snappy editing."""

    before: WorkingImage
    view: Image.Image
    face_summary: FaceDetectionSummary
    analyzed_faces: list[AnalyzedFace]
    subject_matte: NDArray[np.float32] | None = None
    subject_geometry_key: tuple[Any, ...] | None = None
    clothing_matte: SemanticMatte | None = None
    clothing_geometry_key: tuple[Any, ...] | None = None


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
            edit.overrides.head_scale,
            edit.overrides.shoulder_width,
            edit.overrides.waist_slim,
            edit.overrides.arm_slim,
            edit.overrides.hip_width,
            edit.overrides.leg_slim,
            edit.overrides.leg_length,
        )
        for edit in preset.face_edits
    )
    return (
        s.allow_liquify,
        s.allow_face_reshape,
        s.allow_body_reshape,
        s.eye_size,
        s.nose_width,
        s.mouth_width,
        s.jaw_slim,
        s.head_scale,
        s.shoulder_width,
        s.waist_slim,
        s.arm_slim,
        s.hip_width,
        s.leg_slim,
        s.leg_length,
        face_warps,
    )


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
        self._preview_cache_lock = threading.Lock()

    def clear_preview_cache(self) -> None:
        with self._preview_cache_lock:
            self._preview_cache.clear()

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
            before = read_working_srgb(working_path).resized(1200)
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
        entry = _PreviewCacheEntry(
            before=before,
            view=view,
            face_summary=face_summary,
            analyzed_faces=analyzed_faces,
        )
        if self._preview_cache_size > 0:
            with self._preview_cache_lock:
                self._preview_cache[key] = entry
                self._preview_cache.move_to_end(key)
                while len(self._preview_cache) > self._preview_cache_size:
                    self._preview_cache.popitem(last=False)
        return entry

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
        """Validate local LUT assets and depth/format compatibility before starting a job."""
        self._selected_lut(preset)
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
        with TemporaryDirectory(prefix="portrait-craft-source-preview-") as directory:
            working_path, _ = await self._stage_raw_decode(source, Path(directory))
            return read_working_srgb(working_path).resized(max_edge).to_image()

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
    ) -> PreviewRender:
        source = self.path_guard.validate_readable_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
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
                entry.subject_matte = self.local_compute.subject_masker.matte(image)
                entry.subject_geometry_key = geometry_key
            return entry.subject_matte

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
        )
        edited = WorkingImage(
            apply_repairs(
                edited.rgb,
                preset.adjustments.repairs,
                inpainter=self.local_compute.inpainter,
            )
        )
        frame = Frame.create(before.size, preset.adjustments.framing)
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
        return PreviewRender(
            before=framed_before,
            after=edited.framed(frame).to_image(),
            faces=faces.faces_detected,
            face_regions=regions,
            bodies=faces.bodies_detected,
            body_face_indices=faces.body_face_indices,
            source_size=before.size,
            portrait_mask=_portrait_preview_mask(mask_preview, frame) if mask_preview else None,
            clothing_coverage=(
                _clothing_coverage(clothing_results[-1].clothing, frame)
                if clothing_results else None
            ),
            clothing_mask=(
                _clothing_preview_mask(clothing_results[-1].clothing, frame)
                if clothing_results else None
            ),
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
        subject_matte_fn: Callable[[RGBImage], NDArray[np.float32]] | None = None,
        clothing_matte_fn: Callable[[RGBImage], NDArray[np.float32]] | None = None,
        capture_retouch_stage: list[WorkingImage] | None = None,
        capture_gray_canvas: list[RGBImage] | None = None,
    ) -> tuple[WorkingImage, list[LayerPlan]]:
        clothing_matte = clothing_matte_fn or self._clothing_matte(preset, clothing_results)
        subject_matte = subject_matte_fn or self.local_compute.subject_masker.matte
        lut = self._selected_lut(preset)
        if isinstance(provider, LocalComputeProvider):
            retouched, layers = provider.retouch_precision(
                base,
                preset,
                faces,
                faces=analyzed_faces,
                mask_preview=mask_preview,
                capture_gray_canvas=capture_gray_canvas,
            )
            if capture_retouch_stage is not None:
                capture_retouch_stage.append(retouched)
            if preset.look == "vivid" and subject_matte_fn is not None:
                from portrait_craft.retouch.look import apply_vivid_grade_float

                pixels = retouched.to_image()
                matte = subject_matte(np.asarray(pixels, dtype=np.uint8))
                graded = WorkingImage(apply_vivid_grade_float(retouched.rgb, matte))
            else:
                graded = provider.color_grade_precision(retouched, preset)
            adjusted = WorkingImage(
                apply_adjustments_float(
                    graded.rgb,
                    preset.adjustments,
                    subject_matte,
                    clothing_matte=clothing_matte,
                    lut=lut,
                )
            )
            adjustments_changed = adjusted.rgb is not graded.rgb
        else:
            # Existing external providers consume 8-bit views. Retain every source
            # level unaffected by their returned edits rather than upconverting a
            # fully quantized 8-bit result and calling it a high-depth master.
            view = base.to_image()
            retouched, layers = await provider.retouch_portrait(view, preset, faces)
            if capture_retouch_stage is not None:
                capture_retouch_stage.append(base.apply_8bit_edit(view, retouched))
            graded_view = await provider.color_grade(retouched, preset)
            graded = base.apply_8bit_edit(view, graded_view)
            adjusted_view = apply_adjustments(
                graded_view,
                preset.adjustments,
                subject_matte,
                clothing_matte=clothing_matte,
                lut=lut,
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
        return adjusted, [*layers, *_semantic_layers(preset), *_local_layers(preset)]

    async def process_image(
        self,
        source_path: Path,
        output_dir: Path,
        preset: PresetConfig,
        compute_mode: ComputeMode,
        color_match: PreparedColorMatch | None = None,
    ) -> ImageTaskResult:
        """Process one portrait image safely without altering the original file."""
        started = time.perf_counter()
        provider = self.compute_registry.get(compute_mode)
        corrections = preset.adjustments.mask_corrections
        if not isinstance(provider, LocalComputeProvider) and (corrections.skin or corrections.hairline):
            raise ValueError("Portrait mask corrections require Local compute.")
        warnings: list[str] = []

        work_dir = output_dir / "_work"
        exports_dir = output_dir / "exports"
        psd_dir = output_dir / "psd"
        proofs_dir = output_dir / "proofs"
        for directory in (work_dir, exports_dir):
            directory.mkdir(parents=True, exist_ok=True)

        # Stage 1: RAW decode (when applicable)
        working_path, intermediate_tiff = await self._stage_raw_decode(source_path, work_dir)

        # Stage 2: Face & subject inspection
        face_summary = await self._stage_face_inspect(provider, working_path)
        if face_summary.faces_detected == 0:
            warnings.append("No face detected; skin, facial detail, and local lighting stages skipped")

        # Stage 3 & 4: Retouch + Color Grade via selected ComputeProvider
        base_image = read_working_srgb(working_path)

        clothing_results = [] if preset.adjustments.clothing != ColorAdjustments() else None
        retouch_stage_holder: list[WorkingImage] = []
        gray_canvas_holder: list[RGBImage] = []
        want_psd = preset.create_psd and self.photocraft.discover_cli() is not None
        graded_image, layers = await self._render_precision(
            provider,
            base_image,
            preset,
            face_summary,
            clothing_results,
            capture_retouch_stage=retouch_stage_holder if want_psd else None,
            capture_gray_canvas=gray_canvas_holder if want_psd else None,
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
        frame = Frame.create(base_image.size, preset.adjustments.framing)
        if clothing_results is not None and (
            not clothing_results
            or _clothing_coverage(clothing_results[-1].clothing, frame) < 0.001
        ):
            warnings.append("No reliable clothing region detected; clothing adjustments may have no visible effect")
        framed_export = graded_image.framed(frame)
        export_image = framed_export.resized(preset.export_max_edge)

        # Stage 5: Export, Before/After Proof, and PhotoCraft Layered PSD assembly
        stem = source_path.stem
        ext = preset.export_format.lower()
        if ext == "jpg" and preset.export_bit_depth != 8:
            raise ValueError("JPEG supports only 8-bit export; select 16-bit PNG or TIFF instead.")
        export_path = self.path_guard.assert_target_not_source(
            exports_dir / f"{stem}.{ext}",
            [source_path],
        )
        save_working_image(
            export_image,
            export_path,
            export_format=ext,
            bit_depth=preset.export_bit_depth,
            quality=preset.export_quality,
            compression=preset.tiff_compression,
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
                base_image.to_image().save(base_png, format="PNG", icc_profile=SRGB_ICC)
                graded_image.to_image().save(retouch_png, format="PNG", icc_profile=SRGB_ICC)
                stage_artifacts: list[PsdLayerArtifact] = []
                if retouch_stage_holder:
                    retouch_stage_png = work_dir / f"{stem}_retouch_stage.png"
                    retouch_stage_holder[0].to_image().save(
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
                if gray_canvas_holder:
                    gray_png = work_dir / f"{stem}_neutral_gray.png"
                    Image.fromarray(gray_canvas_holder[0], mode="RGB").save(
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
                stage_artifacts.append(
                    PsdLayerArtifact(
                        path=retouch_png,
                        name=f"Color Grade & Final ({preset.display_name})",
                        blend_mode="Normal",
                        opacity=1.0,
                        visible=True,
                    )
                )
                await self.photocraft.assemble_layered_psd(
                    base_image_path=base_png,
                    retouched_image_path=retouch_png,
                    output_psd_path=candidate_psd,
                    layer_plans=layers,
                    extra_layers=stage_artifacts,
                )
                psd_path = candidate_psd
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
