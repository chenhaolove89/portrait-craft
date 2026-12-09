"""Non-destructive PhotoCraft layered PSD handoff helper for portrait exports."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_craft.adapters.photocraft import PhotoCraftAdapter, PsdLayerArtifact
from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.framing import Frame
from portrait_craft.core.models import LayerPlan, PresetConfig
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.freq_sep import FrequencySeparationResult


async def assemble_export_psd(
    *,
    photocraft: PhotoCraftAdapter,
    candidate_psd: Path,
    work_dir: Path,
    stem: str,
    preset: PresetConfig,
    base_image: WorkingImage,
    framed_export: WorkingImage,
    frame: Frame,
    layers: Sequence[LayerPlan],
    retouch_stage_holder: Sequence[WorkingImage],
    gray_canvas_holder: Sequence[RGBImage],
    freq_sep_result: FrequencySeparationResult | None,
    warnings: list[str],
) -> Path | None:
    """Assemble staged intermediate rasters into a non-destructive PhotoCraft PSD."""
    if photocraft.discover_cli() is None:
        warnings.append("photocraft-cli not found; skipped layered PSD assembly")
        return None

    base_png = work_dir / f"{stem}_base.png"
    retouch_png = work_dir / f"{stem}_retouch.png"
    base_image.framed(frame).to_image().save(base_png, format="PNG", icc_profile=SRGB_ICC)
    final_framed_img = framed_export.to_image()
    final_framed_img.save(retouch_png, format="PNG", icc_profile=SRGB_ICC)
    stage_artifacts: list[PsdLayerArtifact] = []
    retouch_framed_img: Image.Image | None = None

    if retouch_stage_holder:
        retouch_stage_png = work_dir / f"{stem}_retouch_stage.png"
        retouch_framed_img = retouch_stage_holder[0].framed(frame).to_image()
        retouch_framed_img.save(retouch_stage_png, format="PNG", icc_profile=SRGB_ICC)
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
        await photocraft.assemble_layered_psd(
            base_image_path=base_png,
            retouched_image_path=retouch_png,
            output_psd_path=candidate_psd,
            layer_plans=layers,
            extra_layers=stage_artifacts,
        )
        return candidate_psd
    finally:
        for tmp_png in temp_pngs:
            with contextlib.suppress(OSError):
                tmp_png.unlink(missing_ok=True)
