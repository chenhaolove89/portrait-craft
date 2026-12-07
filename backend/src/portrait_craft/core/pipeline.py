"""Non-destructive portrait retouching pipeline and folder inspection."""

from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.compute.base import ComputeProvider, ComputeRegistry
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.color import SRGB_ICC, read_srgb
from portrait_craft.core.framing import Frame
from portrait_craft.core.models import (
    ComputeMode,
    FaceDetectionSummary,
    FolderInspection,
    ImageFileInfo,
    ImageTaskResult,
    LayerPlan,
    PresetConfig,
)
from portrait_craft.core.security import PathGuard
from portrait_craft.retouch.adjustments import apply_adjustments
from portrait_craft.retouch.color_match import PreparedColorMatch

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


class RetouchPipeline:
    """Executes non-destructive staged retouching from RAW/raster through PSD/export."""

    def __init__(
        self,
        *,
        compute_registry: ComputeRegistry,
        photocraft: PhotoCraftAdapter,
        darktable: DarktableAdapter,
        path_guard: PathGuard,
    ) -> None:
        self.compute_registry = compute_registry
        self.photocraft = photocraft
        self.darktable = darktable
        self.path_guard = path_guard
        local = compute_registry.local_provider
        self.local_compute = local if isinstance(local, LocalComputeProvider) else LocalComputeProvider()

    async def render_preview(
        self,
        path: str,
        preset: PresetConfig,
    ) -> tuple[Image.Image, Image.Image, int]:
        source = self.path_guard.validate_read_path(path, must_exist=True, expect_dir=False)
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        with TemporaryDirectory(prefix="portrait-craft-preview-") as directory:
            working_path, _ = await self._stage_raw_decode(source, Path(directory))
            before = read_srgb(working_path)
        before.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        faces = self.local_compute.inspect_image(before)
        edited, _ = await self._render(self.local_compute, before, preset, faces)
        frame = Frame.create(before.size, preset.adjustments.framing)
        return frame.apply(before), frame.apply(edited), faces.faces_detected

    async def _render(
        self,
        provider: ComputeProvider,
        base: Image.Image,
        preset: PresetConfig,
        faces: FaceDetectionSummary,
    ) -> tuple[Image.Image, list[LayerPlan]]:
        retouched, layers = await provider.retouch_portrait(base, preset, faces)
        graded = await provider.color_grade(retouched, preset)
        adjusted = apply_adjustments(graded, preset.adjustments, self.local_compute.subject_masker.matte)
        if adjusted is not graded:
            layers = [
                *layers,
                LayerPlan(
                    name="Tone, Color & Detail",
                    kind="color_grade",
                    notes="Global and masked color adjustments with image detail controls",
                ),
            ]
        return adjusted, layers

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
        base_image = read_srgb(working_path)

        graded_image, layers = await self._render(provider, base_image, preset, face_summary)
        if color_match is not None and color_match.settings.strength > 0:
            skin_mask = None
            if color_match.settings.protect_skin:
                skin_mask = self.local_compute.skin_mask(base_image, face_summary)
                if face_summary.faces_detected == 0:
                    warnings.append("No face detected; reference color match applied without skin protection")
            graded_image = color_match.apply(graded_image, skin_mask=skin_mask)
            layers.append(
                LayerPlan(
                    name="Reference Color Match",
                    kind="color_grade",
                    opacity=color_match.settings.strength,
                    notes=(
                        f"{color_match.settings.method} LAB transfer from "
                        f"{color_match.settings.reference_path}"
                    ),
                )
            )
        frame = Frame.create(base_image.size, preset.adjustments.framing)
        framed_export = frame.apply(graded_image)
        export_image = framed_export
        if preset.export_max_edge and max(export_image.size) > preset.export_max_edge:
            export_image = export_image.copy()
            export_image.thumbnail((preset.export_max_edge, preset.export_max_edge), Image.Resampling.LANCZOS)

        # Stage 5: Export, Before/After Proof, and PhotoCraft Layered PSD assembly
        stem = source_path.stem
        ext = preset.export_format.lower()
        export_path = self.path_guard.assert_target_not_source(
            exports_dir / f"{stem}.{ext}",
            [source_path],
        )
        if ext == "png":
            export_image.save(export_path, format="PNG", icc_profile=SRGB_ICC)
        else:
            export_image.save(
                export_path,
                format="JPEG",
                quality=preset.export_quality,
                icc_profile=SRGB_ICC,
            )

        proof_path: Path | None = None
        detail_proof_path: Path | None = None
        if preset.create_proof:
            proofs_dir.mkdir(parents=True, exist_ok=True)
            proof_path = self.path_guard.assert_target_not_source(
                proofs_dir / f"{stem}_proof.jpg",
                [source_path],
            )
            framed_before = frame.apply(base_image)
            proof_img = build_before_after_proof(framed_before, framed_export)
            proof_img.save(proof_path, format="JPEG", quality=92, icc_profile=SRGB_ICC)

            proof_summary = face_summary.model_copy(
                update={"subject_regions": frame.regions(face_summary.subject_regions)},
            )
            detail_proof = build_facial_detail_proof(framed_before, framed_export, proof_summary)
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
                base_image.save(base_png, format="PNG", icc_profile=SRGB_ICC)
                graded_image.save(retouch_png, format="PNG", icc_profile=SRGB_ICC)
                await self.photocraft.assemble_layered_psd(
                    base_image_path=base_png,
                    retouched_image_path=retouch_png,
                    output_psd_path=candidate_psd,
                    layer_plans=layers,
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
