"""Local multi-person body landmarks, pose mattes and face-to-body association."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.foundation_models import resolve_foundation_model_path
from portrait_craft.retouch.mediapipe_runtime import task_resources

if TYPE_CHECKING:
    from mediapipe.tasks.python import vision

POSE_LANDMARKS = 33
POSE_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"
LEFT_ARM = (11, 13, 15)
RIGHT_ARM = (12, 14, 16)
LEFT_LEG = (23, 25, 27)
RIGHT_LEG = (24, 26, 28)


@dataclass(slots=True)
class BodyPose:
    """One pose in source pixels, with per-landmark visibility and a person matte."""

    landmarks: NDArray[np.float32]
    segmentation: NDArray[np.float32] | None
    bounds: tuple[int, int, int, int]

    @property
    def center_x(self) -> float:
        return float(np.mean(self.landmarks[[11, 12, 23, 24], 0]))


class BodyAnalyzer(ABC):
    """Replaceable local body-analysis boundary for deterministic algorithm tests."""

    name: str

    @abstractmethod
    def analyze(self, image: RGBImage) -> list[BodyPose]:
        """Return up to the configured number of visible human poses."""

    def close(self) -> None:
        return None


class StaticBodyAnalyzer(BodyAnalyzer):
    """Fixed poses used by synthetic tests and non-body provider fixtures."""

    name = "static-body-analyzer"

    def __init__(self, poses: list[BodyPose] | None = None) -> None:
        self.poses = poses or []

    def analyze(self, image: RGBImage) -> list[BodyPose]:
        del image
        return self.poses


class MediaPipeBodyAnalyzer(BodyAnalyzer):
    """MediaPipe Pose Landmarker with 33 landmarks and a matte for each person."""

    name = "mediapipe-pose-33-full"

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        max_poses: int = 12,
        detection_max_side: int = 1280,
        min_detection_confidence: float = 0.55,
        vision_suite: object | None = None,
    ) -> None:
        self._explicit_model_path = model_path
        self.max_poses = max_poses
        self.detection_max_side = detection_max_side
        self.min_detection_confidence = min_detection_confidence
        self._vision_suite = vision_suite
        self._landmarker: vision.PoseLandmarker | None = None
        self._lock = threading.Lock()

    @property
    def model_path(self) -> Path:
        return resolve_foundation_model_path(
            "pose_landmarker_full.task",
            self._explicit_model_path,
        )

    def _get_landmarker(self) -> vision.PoseLandmarker:
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Body pose model is missing: {self.model_path}. "
                "Install the optional MediaPipe Pose Landmarker model using the model manifest."
            )
        if self._landmarker is None:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            options = vision.PoseLandmarkerOptions(
                # Python opens the file so Windows can resolve non-ASCII paths.
                base_options=BaseOptions(model_asset_buffer=self.model_path.read_bytes()),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=self.max_poses,
                min_pose_detection_confidence=self.min_detection_confidence,
                min_pose_presence_confidence=0.55,
                min_tracking_confidence=0.55,
                output_segmentation_masks=True,
            )
            with task_resources():
                self._landmarker = vision.PoseLandmarker.create_from_options(options)
        return self._landmarker

    def analyze(self, image: RGBImage) -> list[BodyPose]:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Body analysis requires an RGB image")
        height, width = image.shape[:2]
        scale = min(1.0, self.detection_max_side / max(height, width))
        thumbnail = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        ) if scale < 1.0 else image
        import mediapipe as mp

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(thumbnail, dtype=np.uint8),
        )
        with self._lock:
            result = self._get_landmarker().detect(mp_image)

        pixel_scale = np.array([width - 1, height - 1], dtype=np.float32)
        poses: list[BodyPose] = []
        masks = result.segmentation_masks or []
        for index, detected in enumerate(result.pose_landmarks):
            if len(detected) != POSE_LANDMARKS:
                continue
            points = np.array(
                [(point.x, point.y, point.visibility) for point in detected],
                dtype=np.float32,
            )
            points[:, :2] *= pixel_scale
            visible = points[points[:, 2] >= 0.5]
            if len(visible) < 7:
                continue
            left, top = np.min(visible[:, :2], axis=0)
            right, bottom = np.max(visible[:, :2], axis=0)
            segmentation = None
            if index < len(masks):
                matte = np.asarray(masks[index].numpy_view(), dtype=np.float32).squeeze().copy()
                segmentation = cv2.resize(
                    np.clip(matte, 0.0, 1.0),
                    (width, height),
                    interpolation=cv2.INTER_LINEAR,
                )
            bounds_box = (
                max(0, int(np.floor(left))),
                max(0, int(np.floor(top))),
                min(width, int(np.ceil(right)) + 1),
                min(height, int(np.ceil(bottom)) + 1),
            )
            if self._vision_suite is not None:
                refine_fn = getattr(self._vision_suite, "refine_body_pose_rtmpose", None)
                if callable(refine_fn):
                    points = refine_fn(image, bounds_box, points)
            poses.append(
                BodyPose(
                    landmarks=points,
                    segmentation=segmentation,
                    bounds=bounds_box,
                )
            )
        return sorted(poses, key=lambda pose: pose.center_x)

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None


def associate_bodies_to_faces(
    bodies: list[BodyPose],
    faces: list[AnalyzedFace],
) -> dict[int, int]:
    """Match pose noses to nearby FaceMesh noses without guessing across people."""
    associations: dict[int, int] = {}
    claimed_faces: set[int] = set()
    for body_index, body in enumerate(bodies):
        shoulder_width = float(np.linalg.norm(body.landmarks[11, :2] - body.landmarks[12, :2]))
        maximum_distance = max(12.0, shoulder_width * 0.95)
        candidates: list[tuple[float, int]] = []
        for face_index, face in enumerate(faces):
            if face_index in claimed_faces:
                continue
            distance = float(np.linalg.norm(body.landmarks[0, :2] - face.landmarks[1]))
            if distance <= maximum_distance:
                candidates.append((distance, face_index))
        if candidates:
            _, face_index = min(candidates)
            associations[body_index] = face_index
            claimed_faces.add(face_index)
    return associations


def body_tone_reference_faces(
    faces: list[AnalyzedFace],
    tone_strengths: list[float],
    bodies: list[BodyPose] | None = None,
) -> set[int]:
    """Identify faces that serve as chroma/luma references for active body skin-tone matching."""
    if not any(value > 0 for value in tone_strengths):
        return set()
    if not bodies:
        return {idx for idx, value in enumerate(tone_strengths) if value > 0}
    sorted_bodies = sorted(bodies, key=lambda body: body.center_x)
    associations = associate_bodies_to_faces(sorted_bodies, faces)
    return {face_idx for face_idx in associations.values() if tone_strengths[face_idx] > 0}


def normalized_body_landmarks(
    bodies: list[BodyPose],
    image_shape: tuple[int, ...],
) -> list[list[list[float]]]:
    """Keep pose coordinates internal, as with the existing FaceMesh summary."""
    height, width = image_shape[:2]
    scale = np.array([max(1, width - 1), max(1, height - 1), 1.0], dtype=np.float32)
    return [(body.landmarks / scale).tolist() for body in bodies]
