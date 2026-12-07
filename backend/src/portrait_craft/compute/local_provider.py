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
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import FaceAnalyzer
from portrait_craft.retouch.look import apply_vivid_grade, apply_vivid_grade_float
from portrait_craft.retouch.pose import BodyAnalyzer, MediaPipeBodyAnalyzer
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

    def inspect_available(self) -> dict[str, bool]:
        if self.models_dir is None or not self.models_dir.exists():
            return {hook: False for hook in self.expected_manifests}
        return {
            hook: (self.models_dir / filename).is_file()
            for hook, filename in self.expected_manifests.items()
        }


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
        self.engine = LocalRetouchEngine(
            face_analyzer=face_analyzer,
            body_analyzer=body_analyzer,
        )
        self.subject_masker = MediaPipeSubjectMasker()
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
        body_model_available = (
            not isinstance(self.engine.body_analyzer, MediaPipeBodyAnalyzer)
            or self.engine.body_analyzer.model_path.is_file()
        )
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
            "body_pose_model": body_model_available,
            "max_body_poses": self.engine.body_analyzer.max_poses
            if isinstance(self.engine.body_analyzer, MediaPipeBodyAnalyzer)
            else 0,
            "subject_segmentation": subject_segmentation,
            "clothing_segmentation": self.clothing_segmenter.available,
            "clothing_classes": ["background", "hair", "body-skin", "face-skin", "clothes", "others"],
            "models_dir": str(self.model_hooks.models_dir)
            if self.model_hooks.models_dir
            else None,
            "ml_hooks": self.model_hooks.inspect_available(),
        }

    async def inspect_faces(self, image_path: Path) -> FaceDetectionSummary:
        return self.inspect_image(read_srgb(image_path))

    def inspect_image(self, image: Image.Image) -> FaceDetectionSummary:
        array = np.asarray(image, dtype=np.uint8)
        faces = self.engine.analyze(array)
        if (
            isinstance(self.engine.body_analyzer, MediaPipeBodyAnalyzer)
            and not self.engine.body_analyzer.model_path.is_file()
        ):
            bodies = []
        else:
            bodies = self.engine.analyze_bodies(array)
        return self.engine.summarize(faces, array.shape, provider=self.name, bodies=bodies)

    def skin_mask(
        self,
        image: Image.Image,
        face_summary: FaceDetectionSummary,
    ) -> np.ndarray:
        """Reuse inspected landmarks to build a soft full-frame skin-protection mask."""
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        if face_summary.faces_detected == 0:
            return np.zeros(array.shape[:2], dtype=np.float32)
        if face_summary.landmark_points:
            faces = self.engine.face_analyzer.from_landmarks(
                array,
                face_summary.landmark_points,
            )
        else:
            faces = self.engine.analyze(array)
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
        result = self.engine.retouch(image, preset, face_summary)
        return result.image, result.layers

    def retouch_precision(
        self,
        image: WorkingImage,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
    ) -> tuple[WorkingImage, list[LayerPlan]]:
        view = image.to_image()
        result = self.engine.retouch(view, preset, face_summary)
        return image.apply_8bit_edit(view, result.image), result.layers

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
