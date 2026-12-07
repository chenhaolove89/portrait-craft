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
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import FaceAnalyzer
from portrait_craft.retouch.look import apply_vivid_grade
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
    ) -> None:
        self.model_hooks = model_hooks or LocalModelHooks.from_env()
        self.engine = LocalRetouchEngine(face_analyzer=face_analyzer)
        self.subject_masker = MediaPipeSubjectMasker()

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
        return {
            "provider": self.name,
            "mode": self.mode.value,
            "status": "ready" if models_ready and guided_filter else "unavailable",
            "engine": "mediapipe-facemesh-opencv-v1",
            "offline_only": True,
            "mediapipe_version": version("mediapipe"),
            "opencv_version": cv2.__version__,
            "guided_filter": guided_filter,
            "face_landmarks": 478 if getattr(self.engine.face_analyzer, "refine_landmarks", False) else 468,
            "iris_landmarks": getattr(self.engine.face_analyzer, "refine_landmarks", False),
            "subject_segmentation": subject_segmentation,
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
        return self.engine.summarize(faces, array.shape, provider=self.name)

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
