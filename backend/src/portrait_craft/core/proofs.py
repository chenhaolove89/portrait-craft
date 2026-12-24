"""Comparison proof rendering, layer plans, and preview mask overlays."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Callable, Sequence
from io import BytesIO
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.edit_settings import ColorAdjustments
from portrait_craft.core.framing import Frame
from portrait_craft.core.luts import CubeLUT
from portrait_craft.core.models import FaceDetectionSummary, LayerPlan, PresetConfig
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.adjustments import apply_adjustments_float
from portrait_craft.retouch.engine import MaskPreview
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.lighting import estimate_background_luma
from portrait_craft.retouch.local_masks import layer_has_active_mask
from portrait_craft.retouch.relight import relight_is_active
from portrait_craft.retouch.restore import face_restore_is_active, restore_is_active

from portrait_craft.compute.local_provider import build_grade_skin_matte

if TYPE_CHECKING:
    from portrait_craft.compute.local_provider import LocalComputeProvider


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
        elif layer.mask_type in ("face_skin", "body_skin", "hair", "lips", "eyes", "eyebrows", "clothing", "sky"):
            mod_tag = f" + {len(layer.modifiers)} boolean modifiers" if layer.modifiers else ""
            notes = f"AI {layer.mask_type} semantic mask{mod_tag}{stroke_tag}{range_tag}{inv_tag}"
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
        key_int = rl.key_light.intensity if (rl.key_light is not None and rl.key_light.enabled) else 0.0
        rim_int = rl.rim_light.intensity if (rl.rim_light is not None and rl.rim_light.enabled) else 0.0
        eff_op = max(rl.strength, rl.shadow_lift, min(rl.strength, max(key_int, rim_int))) / 100.0
        if rl.preset == "custom" or rl.key_light is not None or rl.rim_light is not None:
            layer_name = "3D Studio Dual Relight"
            layer_notes = "Interactive 3D key/rim low-frequency illumination ratio & dual color-gel field; 100% native high-freq detail preserved"
        else:
            layer_name = f"Low-Frequency Relight ({rl.preset})"
            layer_notes = "Low-frequency illumination ratio & gentle warmth field; 100% native high-freq detail preserved"
        layers.append(LayerPlan(
            name=layer_name,
            kind="relight",
            opacity=round(max(0.0, min(1.0, eff_op)), 2),
            notes=layer_notes,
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


def render_preset_thumbnail_batch(
    *,
    local_compute: LocalComputeProvider,
    thumb_working: WorkingImage,
    ref_size: tuple[int, int],
    ref_faces: Sequence[AnalyzedFace],
    ref_subject: NDArray[np.float32] | None,
    presets_to_render: Sequence[PresetConfig],
    lut_resolver: Callable[[PresetConfig], CubeLUT | None],
) -> dict[str, str]:
    """Render compact real-photo preset previews sharing one scaled face/matte analysis."""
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
        local_compute.engine.analyze_bodies(thumb_arr)
        if local_compute.body_pose_available
        else []
    )
    face_summary = local_compute.engine.summarize(
        scaled_faces, thumb_arr.shape, provider=local_compute.name, bodies=thumb_bodies,
    )
    if ref_subject is not None:
        thumb_subject = cv2.resize(ref_subject, (tw, th), interpolation=cv2.INTER_AREA)
    else:
        thumb_subject = local_compute.subject_masker.matte(thumb_arr)
    thumb_clothing = (
        local_compute.clothing_segmenter.matte(thumb_arr, include_body_skin=True)
        if local_compute.clothing_segmenter.available
        else None
    )

    out: dict[str, str] = {}
    bg_luma = estimate_background_luma(thumb_arr) if scaled_faces else 0.0
    for preset_cfg in presets_to_render:
        # Render without geometry warps for fast thumbnail generation while faithfully keeping tone, whitening & look.
        if preset_cfg.strengths.neutral_gray or preset_cfg.strengths.body_skin_tone:
            rendered, _ = local_compute.retouch_precision(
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
            eng_res = local_compute.engine.retouch(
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
            thumb_grade_skin = (
                build_grade_skin_matte(scaled_faces, rendered.rgb.shape[:2])
                if (
                    preset_cfg.strengths.warmth_shift != 0
                    or preset_cfg.strengths.highlight_recovery > 0
                )
                else None
            )
            try:
                graded = local_compute.color_grade_precision(
                    rendered, preset_cfg, subject_matte=thumb_subject, skin_matte=thumb_grade_skin,
                )
            except TypeError:
                try:
                    graded = local_compute.color_grade_precision(
                        rendered, preset_cfg, subject_matte=thumb_subject,
                    )
                except TypeError:
                    graded = local_compute.color_grade_precision(rendered, preset_cfg)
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
                lut=lut_resolver(preset_cfg),
            )
        )
        buf = BytesIO()
        adjusted.to_image().save(buf, format="JPEG", quality=82, icc_profile=SRGB_ICC)
        out[preset_cfg.name] = "data:image/jpeg;base64," + b64encode(buf.getvalue()).decode("ascii")
    return out


