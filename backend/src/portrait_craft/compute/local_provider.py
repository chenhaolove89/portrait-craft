"""Local compute provider with ML model hook registry and deterministic MVP pass."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from portrait_craft.compute.base import ComputeProvider
from portrait_craft.core.models import (
    ComputeMode,
    FaceDetectionSummary,
    LayerPlan,
    PresetConfig,
)


@dataclass(slots=True)
class LocalModelHooks:
    """Decoupled external ML model hook discovery (never bundles weights in repo)."""

    models_dir: Path | None = None
    expected_manifests: dict[str, str] = field(
        default_factory=lambda: {
            "face_landmarks": "mediapipe_face.json",
            "inpaint": "lama_inpaint.json",
            "color_lut": "adaint_lut.json",
            "matting": "birefnet_matting.json",
        }
    )

    @classmethod
    def from_env(cls) -> LocalModelHooks:
        raw_dir = os.environ.get("PORTRAIT_CRAFT_MODELS_DIR")
        return cls(models_dir=Path(raw_dir).expanduser() if raw_dir else None)

    def inspect_available(self) -> dict[str, bool]:
        if self.models_dir is None or not self.models_dir.exists():
            return {hook: False for hook in self.expected_manifests}
        return {
            hook: (self.models_dir / filename).is_file()
            for hook, filename in self.expected_manifests.items()
        }


class LocalComputeProvider(ComputeProvider):
    """Local workstation compute provider with clean ML hooks and Pillow/NumPy MVP pass."""

    name = "local"
    mode = ComputeMode.LOCAL

    def __init__(self, model_hooks: LocalModelHooks | None = None) -> None:
        self.model_hooks = model_hooks or LocalModelHooks.from_env()

    async def healthcheck(self) -> dict[str, Any]:
        hooks_status = self.model_hooks.inspect_available()
        return {
            "provider": self.name,
            "mode": self.mode.value,
            "status": "ready",
            "engine": "pillow-numpy-mvp",
            "models_dir": str(self.model_hooks.models_dir)
            if self.model_hooks.models_dir
            else None,
            "ml_hooks": hooks_status,
        }

    async def inspect_faces(self, image_path: Path) -> FaceDetectionSummary:
        with Image.open(image_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img).convert("RGB")
            arr = np.asarray(img, dtype=np.float32)

        height, width, _ = arr.shape
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        # Simple YCbCr-like skin-luminance heuristic for deterministic MVP face bounding.
        skin_mask = (
            (r > 80)
            & (g > 45)
            & (b > 25)
            & (r > g)
            & (r > b)
            & ((r - g) > 10)
            & (np.abs(r - b) > 15)
        )
        ys, xs = np.where(skin_mask)

        hooks = self.model_hooks.inspect_available()
        engine_note = (
            "mediapipe hook manifest present"
            if hooks.get("face_landmarks")
            else "deterministic luminance/skin heuristic (no ML weights loaded)"
        )

        if len(xs) >= max(16, int(width * height * 0.01)):
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            return FaceDetectionSummary(
                faces_detected=1,
                subject_regions=[
                    {
                        "x": x0,
                        "y": y0,
                        "width": max(1, x1 - x0),
                        "height": max(1, y1 - y0),
                    }
                ],
                provider=self.name,
                notes=engine_note,
            )

        return FaceDetectionSummary(
            faces_detected=0,
            subject_regions=[],
            provider=self.name,
            notes=engine_note,
        )

    async def retouch_portrait(
        self,
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
    ) -> tuple[Image.Image, list[LayerPlan]]:
        rgb = image.convert("RGB")
        strengths = preset.strengths
        base_arr = np.asarray(rgb, dtype=np.float32) / 255.0

        # Frequency-aware smoothing: soften low-frequency blotchiness while retaining pores/hair.
        blur_radius = max(1.0, min(rgb.size) * 0.008)
        low_freq_img = rgb.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        low_arr = np.asarray(low_freq_img, dtype=np.float32) / 255.0
        high_freq = base_arr - low_arr

        smooth_weight = float(
            min(0.65, strengths.skin_smoothing * 0.75 + strengths.blemish_removal * 0.20)
        )
        texture_keep = float(max(0.55, strengths.preserve_texture))

        # Blend toward low frequency slightly while restoring high-frequency texture.
        smoothed_low = base_arr * (1.0 - smooth_weight) + low_arr * smooth_weight
        retouched = smoothed_low + high_freq * texture_keep

        # Subtle under-eye / midtone lift and micro-dodge-burn contrast.
        if strengths.under_eye_cleanup > 0 or strengths.dodge_burn > 0:
            luma = 0.2126 * retouched[:, :, 0] + 0.7152 * retouched[:, :, 1] + 0.0722 * retouched[:, :, 2]
            mid_lift = strengths.under_eye_cleanup * 0.04 * (1.0 - luma)
            retouched = retouched + mid_lift[:, :, None]

            if strengths.dodge_burn > 0:
                contrast = 1.0 + strengths.dodge_burn * 0.08
                retouched = (retouched - 0.5) * contrast + 0.5

        clipped = np.clip(retouched * 255.0, 0, 255).astype(np.uint8)
        out_image = Image.fromarray(clipped, mode="RGB")

        face_note = (
            f"{face_summary.faces_detected} face region(s) inspected; "
            "identity & proportions locked (no liquify)"
        )
        layers = [
            LayerPlan(
                name="Original Base",
                kind="base",
                blend_mode="Normal",
                opacity=1.0,
                visible=True,
                notes="Untouched source frame",
            ),
            LayerPlan(
                name="Blemish Cleanup",
                kind="retouch_blemish",
                blend_mode="Normal",
                opacity=round(strengths.blemish_removal, 2),
                visible=True,
                notes="Temporary surface distraction cleanup",
            ),
            LayerPlan(
                name="Skin Frequency Balance",
                kind="retouch_skin",
                blend_mode="Normal",
                opacity=round(smooth_weight, 2),
                visible=True,
                notes=f"{face_note}; texture preservation={texture_keep:.2f}",
            ),
            LayerPlan(
                name="Dodge & Burn",
                kind="dodge_burn",
                blend_mode="Soft Light",
                opacity=round(strengths.dodge_burn, 2),
                visible=True,
                notes="Subtle under-eye & tonal contour",
            ),
            LayerPlan(
                name=f"Color Grade ({preset.name})",
                kind="color_grade",
                blend_mode="Normal",
                opacity=1.0,
                visible=True,
                notes="Preset tonal curve & warmth pass",
            ),
        ]
        return out_image, layers

    async def color_grade(
        self,
        image: Image.Image,
        preset: PresetConfig,
    ) -> Image.Image:
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        strengths = preset.strengths

        # Shadow lift (smooth toe lift in dark tones)
        if strengths.shadow_lift > 0:
            shadow_weight = np.clip(1.0 - arr * 2.0, 0.0, 1.0)
            arr = arr + shadow_weight * (strengths.shadow_lift * 0.12)

        # Highlight recovery (gentle compression in bright regions)
        if strengths.highlight_recovery > 0:
            over = np.maximum(0.0, arr - 0.70)
            arr = arr - over * (strengths.highlight_recovery * 0.35)

        # Natural warmth shift (+R, slightly -B)
        if strengths.warmth_shift != 0:
            w = strengths.warmth_shift
            arr[:, :, 0] = arr[:, :, 0] + w * 0.06
            arr[:, :, 1] = arr[:, :, 1] + w * 0.015
            arr[:, :, 2] = arr[:, :, 2] - w * 0.05

        clipped = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(clipped, mode="RGB")
