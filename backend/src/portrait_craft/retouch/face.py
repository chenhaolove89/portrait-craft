"""Replaceable face analysis and MediaPipe FaceMesh landmark skin masks."""

from __future__ import annotations

import os
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.framework import calculator_pb2
from mediapipe.python._framework_bindings import resource_util
from mediapipe.python.solution_base import SolutionBase
from mediapipe.python.solutions import face_mesh
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from numpy.typing import NDArray

RGBImage = NDArray[np.uint8]
Mask = NDArray[np.uint8]
Landmarks = NDArray[np.float32]

FACE_OVAL: tuple[int, ...] = (
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
)
EYE_REGIONS = (FACEMESH_LEFT_EYE, FACEMESH_RIGHT_EYE)
_MEDIAPIPE_RESOURCE_LOCK = threading.Lock()


@dataclass(slots=True)
class AnalyzedFace:
    """Pixel landmarks and a feathered full-frame skin mask for one face."""

    landmarks: Landmarks
    skin_mask: Mask
    bounds: tuple[int, int, int, int]

    @property
    def face_height(self) -> int:
        return self.bounds[3] - self.bounds[1]


class FaceAnalyzer(ABC):
    """Replaceable face understanding boundary; implementations never call cloud services."""

    name: str

    @abstractmethod
    def analyze(self, image: RGBImage) -> list[AnalyzedFace]:
        """Return faces with pixel landmarks and precise skin masks."""

    def from_landmarks(
        self,
        image: RGBImage,
        landmark_points: Sequence[Sequence[Sequence[float]]],
    ) -> list[AnalyzedFace]:
        """Optionally reuse normalized landmarks from an earlier inspection pass."""
        del landmark_points
        return self.analyze(image)

    def close(self) -> None:
        """Release native resources when an implementation owns any."""
        return None


class LandmarkSkinMaskBuilder:
    """Build feathered skin masks while protecting facial features and the hairline."""

    def build(self, image_shape: tuple[int, ...], landmarks: Landmarks) -> AnalyzedFace:
        height, width = image_shape[:2]
        points = np.asarray(landmarks, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < max(FACE_OVAL) + 1:
            raise ValueError("FaceMesh landmarks must have shape (468, 2) or larger")

        points = points.copy()
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        oval_points = np.rint(points[list(FACE_OVAL)]).astype(np.int32)
        x, y, w, h = cv2.boundingRect(oval_points)
        bounds = (x, y, x + w, y + h)

        oval = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(oval, [oval_points], 255)
        feather = max(1.0, h * 0.012)
        soft_oval = cv2.GaussianBlur(oval, (0, 0), feather).astype(np.float32) / 255.0

        # The upper oval follows the hairline; fade it out before forehead skin begins.
        hairline_start = y + h * 0.045
        hairline_end = y + h * 0.16
        rows = np.arange(height, dtype=np.float32)[:, None]
        hairline_weight = np.clip(
            (rows - hairline_start) / max(1.0, hairline_end - hairline_start),
            0.0,
            1.0,
        )
        soft_oval *= hairline_weight

        exclusions = np.zeros((height, width), dtype=np.uint8)
        for connections in (
            FACEMESH_LEFT_EYE,
            FACEMESH_RIGHT_EYE,
            FACEMESH_LEFT_EYEBROW,
            FACEMESH_RIGHT_EYEBROW,
            FACEMESH_LIPS,
        ):
            indices = sorted({index for edge in connections for index in edge})
            feature_points = np.rint(points[indices]).astype(np.int32)
            hull = cv2.convexHull(feature_points)
            feature = np.zeros((height, width), dtype=np.uint8)
            cv2.fillConvexPoly(feature, hull, 255)
            padding = max(1, int(round(h * 0.012)))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (padding * 2 + 1, padding * 2 + 1),
            )
            exclusions = cv2.max(exclusions, cv2.dilate(feature, kernel))

        exclusion_soft = cv2.GaussianBlur(exclusions, (0, 0), max(0.8, h * 0.004))
        skin = soft_oval * (1.0 - exclusion_soft.astype(np.float32) / 255.0)
        skin_mask = np.rint(np.clip(skin, 0.0, 1.0) * 255.0).astype(np.uint8)
        return AnalyzedFace(landmarks=points, skin_mask=skin_mask, bounds=bounds)


class MediaPipeFaceAnalyzer(FaceAnalyzer):
    """Local MediaPipe FaceMesh analyzer producing exactly 468 landmarks per face."""

    name = "mediapipe-facemesh-468"

    def __init__(
        self,
        *,
        max_faces: int = 5,
        detection_max_side: int = 1024,
        min_detection_confidence: float = 0.5,
        mask_builder: LandmarkSkinMaskBuilder | None = None,
    ) -> None:
        self.max_faces = max_faces
        self.detection_max_side = detection_max_side
        self.min_detection_confidence = min_detection_confidence
        self.mask_builder = mask_builder or LandmarkSkinMaskBuilder()
        self._mesh: Any = None
        self._lock = threading.Lock()
        self._package_root = Path(mp.__file__).resolve().parent

    def _calculator_params(self) -> dict[str, float]:
        return {
            "facedetectionshortrangecpu__facedetectionshortrange__facedetection__"
            "TensorsToDetectionsCalculator.min_score_thresh": self.min_detection_confidence,
            "facelandmarkcpu__ThresholdingCalculator.threshold": 0.5,
        }

    @contextmanager
    def _ascii_resource_workdir(self) -> Iterator[None]:
        # MediaPipe 0.10's native file loader cannot open UTF-8 paths on Windows.
        with _MEDIAPIPE_RESOURCE_LOCK:
            previous = Path.cwd()
            try:
                os.chdir(self._package_root.parent)
                resource_util.set_resource_dir(".")
                yield
            finally:
                os.chdir(previous)
                resource_util.set_resource_dir(str(self._package_root.parent))

    def _initialize_unicode_safe_mesh(self) -> SolutionBase:
        graph_path = self._package_root.parent / face_mesh._BINARYPB_FILE_PATH
        config = calculator_pb2.CalculatorGraphConfig()
        config.ParseFromString(graph_path.read_bytes())
        with self._ascii_resource_workdir():
            mesh = SolutionBase(
                graph_config=config,
                side_inputs={
                    "num_faces": self.max_faces,
                    "with_attention": False,
                    "use_prev_landmarks": False,
                },
                calculator_params=self._calculator_params(),
                outputs=["multi_face_landmarks"],
            )
            resource_util.set_resource_dir(".")
            mesh.process(np.zeros((64, 64, 3), dtype=np.uint8))
        return mesh

    def _get_mesh(self) -> Any:
        if self._mesh is not None:
            return self._mesh
        if os.name == "nt" and not str(self._package_root).isascii():
            self._mesh = self._initialize_unicode_safe_mesh()
        else:
            self._mesh = face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=self.max_faces,
                refine_landmarks=False,
                min_detection_confidence=self.min_detection_confidence,
            )
        return self._mesh

    def _detect_landmarks(self, image: RGBImage) -> list[Landmarks]:
        height, width = image.shape[:2]
        scale = min(1.0, self.detection_max_side / max(height, width))
        if scale < 1.0:
            detection_image = cv2.resize(
                image,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            detection_image = image
        detection_image = np.ascontiguousarray(detection_image, dtype=np.uint8)

        results = self._get_mesh().process(detection_image)
        pixel_scale = np.array([width - 1, height - 1], dtype=np.float32)
        groups: list[Landmarks] = []
        for detected in results.multi_face_landmarks or []:
            if len(detected.landmark) != face_mesh.FACEMESH_NUM_LANDMARKS:
                continue
            normalized = np.array(
                [(point.x, point.y) for point in detected.landmark],
                dtype=np.float32,
            )
            groups.append(normalized * pixel_scale)
        return groups

    def _detect_from_tiles(self, image: RGBImage) -> list[Landmarks]:
        """Recover faces too small for the full-frame pass and merge tile overlaps."""
        height, width = image.shape[:2]
        tile_height, tile_width = max(1, round(height * 0.7)), max(1, round(width * 0.7))
        groups: list[Landmarks] = []
        boxes: list[tuple[int, int, int, int]] = []
        for top in (0, height - tile_height):
            for left in (0, width - tile_width):
                tile = image[top : top + tile_height, left : left + tile_width]
                offset = np.array([left, top], dtype=np.float32)
                for points in self._detect_landmarks(tile):
                    pixels = points + offset
                    groups.append(pixels)
                    boxes.append(cv2.boundingRect(pixels[list(FACE_OVAL)]))

        kept_indices = cv2.dnn.NMSBoxes(boxes, [1.0] * len(boxes), 0.0, 0.4)
        return [groups[index] for index in kept_indices[: self.max_faces]]

    def analyze(self, image: RGBImage) -> list[AnalyzedFace]:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Face analysis requires an RGB image")
        with self._lock:
            groups = self._detect_landmarks(image)
            if not groups and max(image.shape[:2]) > self.detection_max_side:
                groups = self._detect_from_tiles(image)
        return [self.mask_builder.build(image.shape, points) for points in groups]

    def from_landmarks(
        self,
        image: RGBImage,
        landmark_points: Sequence[Sequence[Sequence[float]]],
    ) -> list[AnalyzedFace]:
        height, width = image.shape[:2]
        faces: list[AnalyzedFace] = []
        for normalized in landmark_points:
            points = np.asarray(normalized, dtype=np.float32)
            if points.shape != (face_mesh.FACEMESH_NUM_LANDMARKS, 2):
                return self.analyze(image)
            pixels = points * np.array([width - 1, height - 1], dtype=np.float32)
            faces.append(self.mask_builder.build(image.shape, pixels))
        return faces

    def close(self) -> None:
        with self._lock:
            if self._mesh is not None:
                self._mesh.close()
                self._mesh = None
