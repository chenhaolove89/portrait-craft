"""Fully local MediaPipe/OpenCV compute provider with optional future model hooks."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

from portrait_craft.compute.base import ComputeProvider
from portrait_craft.core.color import read_srgb
from portrait_craft.core.models import (
    ComputeMode,
    FaceDetectionSummary,
    LayerPlan,
    PresetConfig,
)
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.clothing import ClothingSegmenter, MediaPipeClothingSegmenter
from portrait_craft.retouch.engine import (
    LocalRetouchEngine,
    MaskPreview,
    corrected_face_skin,
    face_crop_bounds,
)
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer, RGBImage
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter
from portrait_craft.retouch.look import apply_vivid_grade, apply_vivid_grade_float
from portrait_craft.retouch.pose import BodyAnalyzer, MediaPipeBodyAnalyzer
from portrait_craft.retouch.skin_layers import (
    apply_neutral_gray,
    match_body_skin_tones,
    render_neutral_gray_psd_canvas,
)
from portrait_craft.retouch.skin_sculpt import build_accessory_guards
from portrait_craft.retouch.subject import MediaPipeSubjectMasker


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

    def manifest_path(self, hook: str) -> Path | None:
        if self.models_dir is None:
            return None
        filename = self.expected_manifests.get(hook)
        if not filename:
            return None
        candidate = self.models_dir / filename
        return candidate if candidate.is_file() else None

    def inspect_available(self) -> dict[str, bool]:
        if self.models_dir is None or not self.models_dir.exists():
            return {hook: False for hook in self.expected_manifests}
        return {
            hook: (self.models_dir / filename).is_file()
            for hook, filename in self.expected_manifests.items()
        }


def _skin_layers_requested(preset: PresetConfig) -> bool:
    return bool(preset.strengths.neutral_gray or preset.strengths.body_skin_tone) or any(
        edit.overrides.neutral_gray or edit.overrides.body_skin_tone for edit in preset.face_edits
    )


def _geometry_requested(preset: PresetConfig) -> bool:
    if preset.child_safe:
        return False
    overrides = [
        preset.strengths.model_copy(update=edit.overrides.model_dump(exclude_none=True))
        for edit in preset.face_edits
    ]
    for strengths in [preset.strengths, *overrides]:
        if strengths.allow_face_reshape and (
            strengths.eye_size or strengths.nose_width or strengths.mouth_width or strengths.jaw_slim
        ):
            return True
        if strengths.allow_body_reshape and (
            strengths.head_scale
            or strengths.shoulder_width
            or strengths.waist_slim
            or strengths.arm_slim
            or strengths.hip_width
            or strengths.leg_slim
            or strengths.leg_length
        ):
            return True
    return False


class LocalComputeProvider(ComputeProvider):
    """Local 478-landmark FaceMesh pipeline; no cloud API is used by any local stage."""

    name = "local"
    mode = ComputeMode.LOCAL

    def __init__(
        self,
        model_hooks: LocalModelHooks | None = None,
        *,
        face_analyzer: FaceAnalyzer | None = None,
        body_analyzer: BodyAnalyzer | None = None,
        clothing_segmenter: ClothingSegmenter | None = None,
    ) -> None:
        self.model_hooks = model_hooks or LocalModelHooks.from_env()
        self.inpainter = OptionalOnnxLamaInpainter(self.model_hooks.manifest_path("inpaint"))
        self.engine = LocalRetouchEngine(
            face_analyzer=face_analyzer,
            body_analyzer=body_analyzer,
            inpainter=self.inpainter,
        )
        self.subject_masker = MediaPipeSubjectMasker(
            onnx_manifest=self.model_hooks.manifest_path("matting"),
        )
        self.clothing_segmenter = clothing_segmenter or MediaPipeClothingSegmenter()

    async def healthcheck(self) -> dict[str, Any]:
        module_root = Path(mp.__file__).resolve().parent
        model_paths = (
            module_root / "modules/face_landmark/face_landmark_front_cpu.binarypb",
            module_root / "modules/face_landmark/face_landmark.tflite",
            module_root / "modules/face_landmark/face_landmark_with_attention.tflite",
            module_root / "modules/face_detection/face_detection_short_range.tflite",
        )
        subject_root = module_root / "modules/selfie_segmentation"
        subject_segmentation = (
            (subject_root / "selfie_segmentation_cpu.binarypb").is_file()
            and (subject_root / "selfie_segmentation.tflite").is_file()
        )
        models_ready = all(path.is_file() for path in model_paths)
        guided_filter = hasattr(cv2.ximgproc, "guidedFilter")
        iris_landmarks = getattr(self.engine.face_analyzer, "refine_landmarks", False)
        return {
            "provider": self.name,
            "mode": self.mode.value,
            "status": "ready" if models_ready and guided_filter else "unavailable",
            "engine": "mediapipe-facemesh-pose-opencv-v2",
            "working_precision": "float32-srgb; localized 8-bit ML deltas composited at source precision",
            "offline_only": True,
            "mediapipe_version": version("mediapipe"),
            "opencv_version": cv2.__version__,
            "guided_filter": guided_filter,
            "face_landmarks": 478 if iris_landmarks else 468,
            "iris_landmarks": iris_landmarks,
            "body_landmarks": 33,
            "body_pose_model": self.body_pose_available,
            "max_body_poses": self.engine.body_analyzer.max_poses
            if isinstance(self.engine.body_analyzer, MediaPipeBodyAnalyzer)
            else 0,
            "subject_segmentation": subject_segmentation,
            "subject_matting_backend": self.subject_masker.backend_name,
            "inpaint_backend": "onnx-lama" if self.inpainter.available else "texture-preserving-cv",
            "clothing_segmentation": self.clothing_segmenter.available,
            "clothing_classes": ["background", "hair", "body-skin", "face-skin", "clothes", "others"],
            "models_dir": str(self.model_hooks.models_dir)
            if self.model_hooks.models_dir
            else None,
            "ml_hooks": self.model_hooks.inspect_available(),
        }

    @property
    def body_pose_available(self) -> bool:
        analyzer = self.engine.body_analyzer
        return not isinstance(analyzer, MediaPipeBodyAnalyzer) or analyzer.model_path.is_file()

    async def inspect_faces(self, image_path: Path) -> FaceDetectionSummary:
        return self.inspect_image(read_srgb(image_path))

    def inspect_image(self, image: Image.Image) -> FaceDetectionSummary:
        array = np.asarray(image, dtype=np.uint8)
        faces = self.engine.analyze(array)
        bodies = self.engine.analyze_bodies(array) if self.body_pose_available else []
        return self.engine.summarize(faces, array.shape, provider=self.name, bodies=bodies)

    def skin_mask(
        self,
        image: Image.Image,
        face_summary: FaceDetectionSummary,
    ) -> np.ndarray:
        """Reuse inspected landmarks to build a soft full-frame skin-protection mask."""
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        faces = self.engine.restore_faces(array, face_summary)
        if not faces:
            return np.zeros(array.shape[:2], dtype=np.float32)
        mask = np.maximum.reduce([face.skin_mask for face in faces])
        return mask.astype(np.float32) / 255.0

    async def retouch_portrait(
        self,
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
    ) -> tuple[Image.Image, list[LayerPlan]]:
        if _skin_layers_requested(preset):
            rendered, layers = self.retouch_precision(
                WorkingImage.from_image(image), preset, face_summary,
            )
            return rendered.to_image(), layers
        result = self.engine.retouch(image, preset, face_summary)
        return result.image, result.layers

    def _skin_layers(
        self,
        image: WorkingImage,
        source: RGBImage,
        faces: list[AnalyzedFace],
        preset: PresetConfig,
        *,
        capture_gray_canvas: list[RGBImage] | None = None,
    ) -> tuple[WorkingImage, list[LayerPlan]]:
        overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
        gray_strengths = []
        tone_strengths = []
        for index in range(len(faces)):
            local = overrides.get(index)
            gray = local.neutral_gray if local is not None else None
            tone = local.body_skin_tone if local is not None else None
            gray_strengths.append(preset.strengths.neutral_gray if gray is None else gray)
            tone_strengths.append(preset.strengths.body_skin_tone if tone is None else tone)
        gray_max = max(gray_strengths, default=0.0)
        tone_max = max(tone_strengths, default=0.0)
        if max(gray_max, tone_max) <= 0:
            return image, []

        output = image.rgb.copy()
        layers = []
        strength_limit = 0.70 if preset.child_safe else 1.0
        gray_count = 0
        gray_crops: list[tuple[tuple[int, int, int, int], np.ndarray, float]] = []
        for strength, face in zip(gray_strengths, faces, strict=True):
            if strength <= 0:
                continue
            left, top, right, bottom = face_crop_bounds(face, source.shape)
            region = np.s_[top:bottom, left:right]
            origin = (left, top)
            local_landmarks = face.landmarks - np.asarray(origin, dtype=np.float32)
            mask = corrected_face_skin(
                face.skin_mask[region], local_landmarks,
                preset.adjustments.mask_corrections.skin, image.size, origin,
            )
            crop = output[region]
            crop_u8 = np.rint(np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8)
            working_mask = build_accessory_guards(crop_u8, local_landmarks, mask).working_skin_mask
            eff_strength = strength * strength_limit
            if capture_gray_canvas is not None:
                gray_crops.append(((left, top, right, bottom), working_mask, eff_strength))
            adjusted = apply_neutral_gray(crop, working_mask, eff_strength)
            if adjusted is not crop:
                output[region] = adjusted
                gray_count += 1
        if capture_gray_canvas is not None and gray_crops:
            psd_gray = render_neutral_gray_psd_canvas(image.rgb, gray_crops)
            if psd_gray is not None:
                capture_gray_canvas.append(psd_gray)
        if gray_max:
            layers.append(LayerPlan(
                name="Neutral Gray Skin", kind="neutral_gray", blend_mode="Soft Light (Luma)",
                opacity=gray_max, visible=gray_count > 0,
                notes=f"Local contrast correction on {gray_count} face(s), post-blemish at source resolution",
            ))

        if tone_max:
            models_ready = self.body_pose_available and self.clothing_segmenter.available
            tone_count = match_body_skin_tones(
                output, source, faces, [value * strength_limit for value in tone_strengths],
                self.engine.body_analyzer, self.clothing_segmenter,
            ) if models_ready else 0
            layers.append(LayerPlan(
                name="Face-to-Body Skin Tone", kind="body_skin_tone", opacity=tone_max,
                visible=tone_count > 0,
                notes=(
                    f"Matched exposed body skin on {tone_count} person(s)"
                    if models_ready else "MediaPipe body pose and semantic models are required"
                ),
            ))
        return WorkingImage(output), layers

    def retouch_precision(
        self,
        image: WorkingImage,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        faces: list[AnalyzedFace] | None = None,
        mask_preview: MaskPreview | None = None,
        capture_gray_canvas: list[RGBImage] | None = None,
    ) -> tuple[WorkingImage, list[LayerPlan]]:
        view = image.to_image()
        source = np.asarray(view, dtype=np.uint8)
        resolved_faces = faces if faces is not None else self.engine.restore_faces(source, face_summary)
        use_skin_layers = _skin_layers_requested(preset)
        defer_geometry = use_skin_layers and _geometry_requested(preset)
        # Run blemish/flyaway/special cleanup before float32 neutral-gray evening so
        # temporary blemishes never bleed into the low-frequency soft-light field, and
        # defer face/body geometry warps until after skin layers so masks stay aligned.
        result = self.engine.retouch(
            view,
            preset,
            face_summary,
            faces=resolved_faces,
            mask_preview=mask_preview,
            apply_geometry=not defer_geometry,
        )
        composited = image.apply_8bit_edit(view, result.image)
        skin_layers: list[LayerPlan] = []
        if use_skin_layers:
            cleaned_source = np.asarray(result.image, dtype=np.uint8)
            composited, skin_layers = self._skin_layers(
                composited,
                cleaned_source,
                resolved_faces,
                preset,
                capture_gray_canvas=capture_gray_canvas,
            )
        layers = [result.layers[0], *result.layers[1:3], *skin_layers, *result.layers[3:]]
        if defer_geometry:
            pre_warp_view = composited.to_image()
            warped_image, reshaped_bodies, body_op, face_op = self.engine.apply_geometry_pass(
                pre_warp_view,
                preset,
                face_summary,
                faces=resolved_faces,
            )
            composited = composited.apply_8bit_edit(pre_warp_view, warped_image)
            updated_layers: list[LayerPlan] = []
            for layer in layers:
                if layer.kind == "body_reshape":
                    updated_layers.append(
                        layer.model_copy(
                            update={
                                "opacity": round(body_op, 2),
                                "visible": reshaped_bodies > 0,
                                "notes": (
                                    f"{reshaped_bodies} poses locally warped; bounded head, "
                                    "shoulder, waist, hip, arm and leg proportions; no anatomy synthesis"
                                ),
                            }
                        )
                    )
                elif layer.kind == "face_reshape":
                    updated_layers.append(
                        layer.model_copy(
                            update={
                                "opacity": round(face_op, 2),
                                "visible": bool(resolved_faces) and face_op > 0,
                            }
                        )
                    )
                else:
                    updated_layers.append(layer)
            layers = updated_layers
        return composited, layers

    def color_grade_precision(
        self,
        image: WorkingImage,
        preset: PresetConfig,
    ) -> WorkingImage:
        if preset.look == "vivid":
            pixels = image.to_image()
            matte = self.subject_masker.matte(np.asarray(pixels, dtype=np.uint8))
            return WorkingImage(apply_vivid_grade_float(image.rgb, matte))
        arr = image.rgb.copy()
        strengths = preset.strengths
        if strengths.shadow_lift > 0:
            arr += np.clip(1.0 - arr * 2.0, 0.0, 1.0) * (strengths.shadow_lift * 0.12)
        if strengths.highlight_recovery > 0:
            arr -= np.maximum(0.0, arr - 0.70) * (strengths.highlight_recovery * 0.35)
        if strengths.warmth_shift != 0:
            warmth = strengths.warmth_shift
            arr[:, :, 0] += warmth * 0.06
            arr[:, :, 1] += warmth * 0.015
            arr[:, :, 2] -= warmth * 0.05
        return WorkingImage(arr)

    async def color_grade(
        self,
        image: Image.Image,
        preset: PresetConfig,
    ) -> Image.Image:
        rgb = image.convert("RGB")
        if preset.look == "vivid":
            pixels = np.asarray(rgb, dtype=np.uint8)
            return Image.fromarray(apply_vivid_grade(pixels, self.subject_masker.matte(pixels)))

        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        strengths = preset.strengths

        if strengths.shadow_lift > 0:
            shadow_weight = np.clip(1.0 - arr * 2.0, 0.0, 1.0)
            arr = arr + shadow_weight * (strengths.shadow_lift * 0.12)

        if strengths.highlight_recovery > 0:
            over = np.maximum(0.0, arr - 0.70)
            arr = arr - over * (strengths.highlight_recovery * 0.35)

        if strengths.warmth_shift != 0:
            warmth = strengths.warmth_shift
            arr[:, :, 0] = arr[:, :, 0] + warmth * 0.06
            arr[:, :, 1] = arr[:, :, 1] + warmth * 0.015
            arr[:, :, 2] = arr[:, :, 2] - warmth * 0.05

        clipped = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(clipped, mode="RGB")
