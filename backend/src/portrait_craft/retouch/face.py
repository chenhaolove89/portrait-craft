"""Replaceable face analysis and MediaPipe FaceMesh landmark skin masks."""

from __future__ import annotations

import contextlib
import math
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.python.solution_base import SolutionBase
from mediapipe.python.solutions import face_mesh
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from numpy.typing import NDArray

from portrait_craft.retouch.mediapipe_runtime import load_solution, task_resources

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite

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
_OUTER_LIP_RING: tuple[int, ...] = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
)


@dataclass(slots=True)
class AnalyzedFace:
    """Pixel landmarks, feathered full-frame skin mask, and optional neural 3D/blendshape metadata."""

    landmarks: Landmarks
    skin_mask: Mask
    bounds: tuple[int, int, int, int]
    blendshapes: dict[str, float] | None = None
    pose_matrix: NDArray[np.float32] | None = None
    landmarks_z: NDArray[np.float32] | None = None

    @property
    def face_height(self) -> int:
        return self.bounds[3] - self.bounds[1]


def extract_head_euler_degrees(pose_matrix: NDArray[np.float32] | None) -> tuple[float, float, float] | None:
    """Extract 3D (yaw_deg, pitch_deg, roll_deg) from MediaPipe's 4x4 facial transformation matrix.

    Conventions match Portrait Craft culling & geometry:
      - `yaw_deg`: positive when nose turns toward viewer-right, negative toward viewer-left
      - `pitch_deg`: positive when chin tilts downward, negative when chin tilts upward
      - `roll_deg`: in-plane head tilt in degrees
    """
    if pose_matrix is None or pose_matrix.shape != (4, 4) or not np.all(np.isfinite(pose_matrix)):
        return None
    rot = np.asarray(pose_matrix[:3, :3], dtype=np.float64)
    col_norms = np.linalg.norm(rot, axis=0, keepdims=True)
    if np.any(col_norms < 1e-6):
        return None
    r_unit = rot / col_norms
    # MediaPipe canonical face frame: +X viewer-right, +Y up, +Z toward camera
    yaw_rad = math.atan2(float(r_unit[0, 2]), max(1e-6, abs(float(r_unit[2, 2]))) * (1.0 if r_unit[2, 2] >= 0 else -1.0))
    pitch_rad = math.asin(max(-1.0, min(1.0, -float(r_unit[1, 2]))))
    roll_rad = math.atan2(float(r_unit[1, 0]), float(r_unit[1, 1]))
    yaw_deg = max(-75.0, min(75.0, math.degrees(yaw_rad)))
    pitch_deg = max(-60.0, min(60.0, math.degrees(pitch_rad)))
    roll_deg = max(-90.0, min(90.0, math.degrees(roll_rad)))
    return round(yaw_deg, 1), round(pitch_deg, 1), round(roll_deg, 1)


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
        raster_points = np.rint(points[:468]).astype(np.int32)
        oval_points = raster_points[list(FACE_OVAL)]
        ox, oy, ow, oh = cv2.boundingRect(oval_points)
        # On 3/4 profile faces, MediaPipe's ear-to-chin FACE_OVAL ring can recede behind the
        # far-side cheek/brow/nose silhouette due to 3D self-occlusion. Unioning with the 2D
        # convex hull of valid interior FaceMesh points restores the visible far-side skin so
        # whitening/toning never leaves a sharp vertical mask edge across the eye/cheek.
        mesh_pts = points[: min(len(points), 468)]
        margin_x = max(8.0, ow * 0.35)
        margin_y = max(8.0, oh * 0.25)
        valid_mesh = (
            ((mesh_pts[:, 0] > 0.5) | (mesh_pts[:, 1] > 0.5))
            & (mesh_pts[:, 0] >= ox - margin_x)
            & (mesh_pts[:, 0] <= ox + ow + margin_x)
            & (mesh_pts[:, 1] >= oy - margin_y)
            & (mesh_pts[:, 1] <= oy + oh + margin_y)
        )
        hull_points: NDArray[np.int32] | None = None
        if int(np.count_nonzero(valid_mesh)) >= 3:
            hull_points = cv2.convexHull(raster_points[valid_mesh])
            hx, hy, hw, hh = cv2.boundingRect(hull_points)
            x0 = min(ox, hx)
            y0 = min(oy, hy)
            x1 = max(ox + ow, hx + hw)
            y1 = max(oy + oh, hy + hh)
            x, y, w, h = x0, y0, x1 - x0, y1 - y0
        else:
            x, y, w, h = ox, oy, ow, oh
        bounds = (x, y, x + w, y + h)

        # Round in full-image coordinates first (half-to-even rounding depends on the origin).
        # Include every feature plus the widest blur/dilation support. Clipping only at the
        # physical frame edge preserves OpenCV's border behavior on partially visible faces.
        feather = max(1.0, h * 0.012)
        halo = math.ceil(4 * feather) + 2
        mx, my, mw, mh = cv2.boundingRect(raster_points)
        left, top = max(0, mx - halo), max(0, my - halo)
        right, bottom = min(width, mx + mw + halo), min(height, my + mh + halo)
        origin = np.array([left, top], dtype=np.int32)
        local_points = raster_points - origin
        oval = np.zeros((bottom - top, right - left), dtype=np.uint8)
        cv2.fillPoly(oval, [oval_points - origin], 255)
        if hull_points is not None:
            cv2.fillConvexPoly(oval, hull_points - origin, 255)
        soft_oval = cv2.GaussianBlur(oval, (0, 0), feather).astype(np.float32) / 255.0

        # The upper oval approaches the hairline; keep a tight soft top taper so forehead skin
        # isn't harshly sliced off while still keeping the hairline edge strictly protected.
        hairline_start = y + h * 0.032
        hairline_end = y + h * 0.095
        rows = np.arange(top, bottom, dtype=np.float32)[:, None]
        hairline_weight = np.clip(
            (rows - hairline_start) / max(1.0, hairline_end - hairline_start),
            0.0,
            1.0,
        )
        soft_oval *= hairline_weight

        exclusions = np.zeros_like(oval)
        for connections in (
            FACEMESH_LEFT_EYE,
            FACEMESH_RIGHT_EYE,
            FACEMESH_LEFT_EYEBROW,
            FACEMESH_RIGHT_EYEBROW,
        ):
            indices = sorted({index for edge in connections for index in edge})
            cv2.fillConvexPoly(exclusions, cv2.convexHull(local_points[indices]), 255)
        padding = max(1, int(round(h * 0.012)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (padding * 2 + 1, padding * 2 + 1))
        exclusions = cv2.dilate(exclusions, kernel)

        # Exclude lips strictly along the concave Cupid's-bow outer lip contour with zero outward
        # dilation so perioral philtrum / mouth-corner skin stays inside tone_skin_mask (no dark ring).
        lip_indices = sorted({index for edge in FACEMESH_LIPS for index in edge})
        lip_points = local_points[lip_indices]
        lip_hull_mask = np.zeros_like(oval)
        if len(np.unique(lip_points, axis=0)) >= 3:
            cv2.fillConvexPoly(lip_hull_mask, cv2.convexHull(lip_points), 255)
        lip_outer_pts = local_points[list(_OUTER_LIP_RING)]
        lip_outer_mask = np.zeros_like(oval)
        if len(np.unique(lip_outer_pts, axis=0)) >= 8:
            cv2.fillPoly(lip_outer_mask, [lip_outer_pts], 255)
        hull_area = int(np.count_nonzero(lip_hull_mask))
        outer_area = int(np.count_nonzero(lip_outer_mask))
        lip_exact = (
            lip_outer_mask
            if hull_area >= 16 and outer_area >= int(hull_area * 0.62)
            else lip_hull_mask
        )

        exclusion_soft = cv2.GaussianBlur(exclusions, (0, 0), max(0.8, h * 0.004))
        lip_soft = cv2.GaussianBlur(lip_exact, (0, 0), max(0.7, h * 0.0028))
        combined_excl = np.maximum(exclusion_soft, lip_soft)
        skin = soft_oval * (1.0 - combined_excl.astype(np.float32) / 255.0)
        skin_mask = np.zeros((height, width), dtype=np.uint8)
        skin_mask[top:bottom, left:right] = np.rint(np.clip(skin, 0.0, 1.0) * 255.0).astype(np.uint8)
        return AnalyzedFace(landmarks=points, skin_mask=skin_mask, bounds=bounds)


class MediaPipeFaceAnalyzer(FaceAnalyzer):
    """Local MediaPipe FaceMesh analyzer with optional 478-point iris refinement."""

    name = "mediapipe-facemesh-478"

    def __init__(
        self,
        *,
        max_faces: int = 16,
        detection_max_side: int = 1024,
        min_detection_confidence: float = 0.5,
        refine_landmarks: bool = True,
        mask_builder: LandmarkSkinMaskBuilder | None = None,
        vision_suite: HeavyAIVisionSuite | None = None,
        landmarker_model_path: Path | None = None,
        enable_blendshapes: bool = True,
    ) -> None:
        self.max_faces = max_faces
        self.detection_max_side = detection_max_side
        self.min_detection_confidence = min_detection_confidence
        self.refine_landmarks = refine_landmarks
        self.enable_blendshapes = enable_blendshapes
        self.name = f"mediapipe-facemesh-{478 if refine_landmarks else 468}"
        self.mask_builder = mask_builder or LandmarkSkinMaskBuilder()
        self._vision_suite = vision_suite
        self._explicit_landmarker_path = landmarker_model_path
        self._mesh: SolutionBase | None = None
        self._landmarker: vision.FaceLandmarker | None = None
        self._landmarker_unavailable = False
        self._lock = threading.Lock()

    @property
    def landmarker_model_path(self) -> Path:
        from portrait_craft.retouch.foundation_models import resolve_foundation_model_path

        return resolve_foundation_model_path("face_landmarker.task", self._explicit_landmarker_path)

    def _get_face_landmarker(self) -> vision.FaceLandmarker | None:
        if not self.enable_blendshapes or self._landmarker_unavailable:
            return None
        if self._landmarker is not None:
            return self._landmarker
        path = self.landmarker_model_path
        if not path.is_file():
            return None
        try:
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=max(1, min(self.max_faces, 16)),
                min_face_detection_confidence=max(0.25, self.min_detection_confidence * 0.8),
                min_face_presence_confidence=0.35,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            with task_resources():
                self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        except Exception:
            self._landmarker_unavailable = True
            self._landmarker = None
        return self._landmarker

    def _calculator_params(self) -> dict[str, float]:
        return {
            "facedetectionshortrangecpu__facedetectionshortrange__facedetection__"
            "TensorsToDetectionsCalculator.min_score_thresh": self.min_detection_confidence,
            "facelandmarkcpu__ThresholdingCalculator.threshold": 0.5,
        }

    def _get_mesh(self) -> SolutionBase:
        if self._mesh is None:
            self._mesh = load_solution(
                face_mesh._BINARYPB_FILE_PATH,
                side_inputs={
                    "num_faces": self.max_faces,
                    "with_attention": self.refine_landmarks,
                    "use_prev_landmarks": False,
                },
                calculator_params=self._calculator_params(),
                outputs=["multi_face_landmarks"],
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
        expected_count = face_mesh.FACEMESH_NUM_LANDMARKS + (10 if self.refine_landmarks else 0)
        groups: list[Landmarks] = []
        for detected in results.multi_face_landmarks or []:
            if len(detected.landmark) != expected_count:
                continue
            normalized = np.array(
                [(point.x, point.y) for point in detected.landmark],
                dtype=np.float32,
            )
            groups.append(normalized * pixel_scale)
        return groups

    def _detect_from_tiles(
        self,
        image: RGBImage,
        initial: list[Landmarks] | None = None,
    ) -> list[Landmarks]:
        """Recover small faces with overlapping tiles and merge all detections."""
        height, width = image.shape[:2]
        tile_height, tile_width = max(1, round(height * 0.45)), max(1, round(width * 0.45))
        groups: list[Landmarks] = []
        boxes: list[tuple[int, int, int, int]] = []
        scores: list[float] = []
        for points in initial or []:
            groups.append(points)
            boxes.append(cv2.boundingRect(points[list(FACE_OVAL)]))
            scores.append(2.0)

        # Skip redundant tile scans when max_faces is already satisfied or a tile lies almost
        # wholly inside an already-detected closeup face box.
        if len(groups) >= self.max_faces:
            return groups[: self.max_faces]

        initial_boxes = list(boxes)
        tile_area = float(tile_height * tile_width)
        tops = sorted({0, (height - tile_height) // 2, height - tile_height})
        lefts = sorted({0, (width - tile_width) // 2, width - tile_width})
        for top in tops:
            for left in lefts:
                t_x1, t_y1 = left + tile_width, top + tile_height
                covered = False
                for bx, by, bw, bh in initial_boxes:
                    ix0, iy0 = max(left, bx), max(top, by)
                    ix1, iy1 = min(t_x1, bx + bw), min(t_y1, by + bh)
                    if ix1 > ix0 and iy1 > iy0 and ((ix1 - ix0) * (iy1 - iy0)) >= tile_area * 0.78:
                        covered = True
                        break
                if covered:
                    continue
                tile = image[top : top + tile_height, left : left + tile_width]
                offset = np.array([left, top], dtype=np.float32)
                for points in self._detect_landmarks(tile):
                    x, y, w, h = cv2.boundingRect(points[list(FACE_OVAL)])
                    clipped = (
                        (left > 0 and x < -0.06 * w)
                        or (top > 0 and y < -0.06 * h)
                        or (t_x1 < width and x + w > tile_width + 0.06 * w)
                        or (t_y1 < height and y + h > tile_height + 0.06 * h)
                    )
                    recovered = points + offset
                    box = (x + left, y + top, w, h)
                    if clipped and any(
                        self._is_face_fragment(recovered, box, full_points, full_box)
                        for full_points, full_box in zip(initial or (), initial_boxes, strict=True)
                    ):
                        continue
                    groups.append(recovered)
                    boxes.append(box)
                    scores.append(1.0)

        if not groups:
            return []
        kept_indices = cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.4)
        return [groups[int(index)] for index in kept_indices[: self.max_faces]]

    @staticmethod
    def _is_face_fragment(
        points: Landmarks,
        box: tuple[int, int, int, int],
        full_points: Landmarks,
        full_box: tuple[int, int, int, int],
    ) -> bool:
        """Recognize a clipped tile prediction nested in a detected face."""
        x, y, w, h = box
        fx, fy, fw, fh = full_box
        overlap_w = max(0, min(x + w, fx + fw) - max(x, fx))
        overlap_h = max(0, min(y + h, fy + fh) - max(y, fy))
        if overlap_w * overlap_h < 0.85 * w * h:
            return False
        # A partial mesh can hallucinate the hidden half. Compare like-for-like
        # eye corners, nose tip and mouth corners where a visible feature agrees.
        anchors = [33, 263, 1, 61, 291]
        distances = np.linalg.norm(points[anchors] - full_points[anchors], axis=1)
        return bool(np.min(distances) < 0.1 * min(w, h))

    @staticmethod
    def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return float(inter / max(1.0, area_a + area_b - inter))

    def _recover_missed_faces_with_detector(
        self,
        image: RGBImage,
        existing: list[Landmarks],
    ) -> list[Landmarks]:
        """Recover missed faces from supplemental detector crops with full FaceMesh landmarks."""
        if self._vision_suite is None or len(existing) >= self.max_faces:
            return existing
        detected = self._vision_suite.detect_faces(image)
        if not detected:
            return existing

        height, width = image.shape[:2]
        groups = list(existing)
        existing_boxes: list[tuple[float, float, float, float]] = []
        for pts in groups:
            bx, by, bw, bh = cv2.boundingRect(np.rint(pts[list(FACE_OVAL)]).astype(np.int32))
            existing_boxes.append((float(bx), float(by), float(bx + bw), float(by + bh)))

        expected_count = face_mesh.FACEMESH_NUM_LANDMARKS + (10 if self.refine_landmarks else 0)
        ordered = sorted(detected, key=lambda item: item.score, reverse=True)
        for det in ordered:
            if len(groups) >= self.max_faces:
                break
            dx0, dy0, dx1, dy1 = det.bounds
            dw, dh = dx1 - dx0, dy1 - dy0
            if dw < 12 or dh < 12:
                continue
            det_box = (float(dx0), float(dy0), float(dx1), float(dy1))
            det_area = float(dw * dh)
            already_found = False
            for ex in existing_boxes:
                if self._box_iou(det_box, ex) >= 0.28:
                    already_found = True
                    break
                ecx = 0.5 * (ex[0] + ex[2])
                ecy = 0.5 * (ex[1] + ex[3])
                ex_area = max(1.0, (ex[2] - ex[0]) * (ex[3] - ex[1]))
                if (
                    dx0 <= ecx <= dx1
                    and dy0 <= ecy <= dy1
                    and 0.35 <= (ex_area / max(1.0, det_area)) <= 2.8
                ):
                    already_found = True
                    break
            if already_found:
                continue

            # Expand the detection box and upsample small crops for FaceMesh.
            cx = 0.5 * (dx0 + dx1)
            cy = 0.5 * (dy0 + dy1)
            side = max(float(dw), float(dh)) * 1.9
            half = 0.5 * side
            rx0 = max(0, int(round(cx - half)))
            ry0 = max(0, int(round(cy - half)))
            rx1 = min(width, int(round(cx + half)))
            ry1 = min(height, int(round(cy + half)))
            cw, ch = rx1 - rx0, ry1 - ry0
            if cw < 16 or ch < 16:
                continue
            crop = image[ry0:ry1, rx0:rx1]
            min_side = min(cw, ch)
            if min_side < 384:
                up_scale = 384.0 / float(min_side)
                crop_in = np.ascontiguousarray(
                    cv2.resize(
                        crop,
                        (max(1, round(cw * up_scale)), max(1, round(ch * up_scale))),
                        interpolation=cv2.INTER_CUBIC,
                    ),
                    dtype=np.uint8,
                )
            else:
                crop_in = np.ascontiguousarray(crop, dtype=np.uint8)

            res = self._get_mesh().process(crop_in)
            scale_xy = np.array([max(1, cw - 1), max(1, ch - 1)], dtype=np.float32)
            offset_xy = np.array([rx0, ry0], dtype=np.float32)
            for landmark_list in res.multi_face_landmarks or []:
                if len(landmark_list.landmark) != expected_count:
                    continue
                norm = np.array([(p.x, p.y) for p in landmark_list.landmark], dtype=np.float32)
                pts = norm * scale_xy + offset_xy
                fx, fy, fw_f, fh_f = cv2.boundingRect(np.rint(pts[list(FACE_OVAL)]).astype(np.int32))
                cand_box = (float(fx), float(fy), float(fx + fw_f), float(fy + fh_f))
                if any(self._box_iou(cand_box, ex) >= 0.35 for ex in existing_boxes):
                    continue
                groups.append(pts)
                existing_boxes.append(cand_box)
                if len(groups) >= self.max_faces:
                    break

        return groups

    def _enrich_faces_with_landmarker(
        self,
        image: RGBImage,
        faces: list[AnalyzedFace],
    ) -> None:
        """Populate 52 neural blendshapes, 4x4 3D pose matrix, and 3D Z coords via FaceLandmarker v2."""
        if not faces or "_detect_landmarks" in self.__dict__:
            return
        landmarker = self._get_face_landmarker()
        if landmarker is None:
            return

        height, width = image.shape[:2]
        scale = min(1.0, self.detection_max_side / max(height, width))
        det_img = (
            cv2.resize(
                image,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1.0
            else image
        )
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(det_img, dtype=np.uint8))
        try:
            res = landmarker.detect(mp_img)
        except Exception:
            return

        pixel_scale = np.array([width - 1, height - 1], dtype=np.float32)
        cand_boxes: list[tuple[float, float, float, float]] = []
        cand_extras: list[tuple[dict[str, float] | None, NDArray[np.float32] | None, NDArray[np.float32]]] = []
        raw_lms = res.face_landmarks or []
        raw_bs = res.face_blendshapes or []
        raw_mats = res.facial_transformation_matrixes or []

        for idx, lm_list in enumerate(raw_lms):
            if len(lm_list) < max(FACE_OVAL) + 1:
                continue
            pts_xy = np.array([(p.x, p.y) for p in lm_list], dtype=np.float32) * pixel_scale
            pts_z = np.array([p.z for p in lm_list], dtype=np.float32)
            bx, by, bw, bh = cv2.boundingRect(np.rint(pts_xy[list(FACE_OVAL)]).astype(np.int32))
            cand_boxes.append((float(bx), float(by), float(bx + bw), float(by + bh)))
            bs_dict: dict[str, float] | None = None
            if idx < len(raw_bs) and raw_bs[idx]:
                bs_dict = {
                    str(cat.category_name): float(cat.score)
                    for cat in raw_bs[idx]
                    if getattr(cat, "category_name", None)
                }
            pose_mat: NDArray[np.float32] | None = None
            if idx < len(raw_mats) and raw_mats[idx] is not None:
                mat_arr = np.asarray(raw_mats[idx], dtype=np.float32)
                if mat_arr.shape == (4, 4) and np.all(np.isfinite(mat_arr)):
                    pose_mat = mat_arr.copy()
            cand_extras.append((bs_dict, pose_mat, pts_z))

        used_cands: set[int] = set()
        unmatched_faces: list[AnalyzedFace] = []
        for face in faces:
            fx0, fy0, fx1, fy1 = face.bounds
            fbox = (float(fx0), float(fy0), float(fx1), float(fy1))
            best_i = -1
            best_iou = 0.25
            for ci, cbox in enumerate(cand_boxes):
                if ci in used_cands:
                    continue
                iou = self._box_iou(fbox, cbox)
                if iou > best_iou:
                    best_iou = iou
                    best_i = ci
            if best_i >= 0:
                used_cands.add(best_i)
                face.blendshapes, face.pose_matrix, face.landmarks_z = cand_extras[best_i]
            else:
                unmatched_faces.append(face)

        # Per-crop recovery for distant/small faces in group shots missed by full-frame pass
        for face in unmatched_faces[:8]:
            fx0, fy0, fx1, fy1 = face.bounds
            fw, fh = max(1, fx1 - fx0), max(1, fy1 - fy0)
            cx, cy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
            half = 0.95 * max(fw, fh)
            rx0 = max(0, int(round(cx - half)))
            ry0 = max(0, int(round(cy - half)))
            rx1 = min(width, int(round(cx + half)))
            ry1 = min(height, int(round(cy + half)))
            if rx1 - rx0 < 16 or ry1 - ry0 < 16:
                continue
            crop = image[ry0:ry1, rx0:rx1]
            c_side = max(crop.shape[:2])
            if c_side > 384:
                s_c = 384.0 / float(c_side)
                crop = cv2.resize(
                    crop,
                    (max(1, round(crop.shape[1] * s_c)), max(1, round(crop.shape[0] * s_c))),
                    interpolation=cv2.INTER_AREA,
                )
            elif min(crop.shape[:2]) < 192:
                s_c = 192.0 / float(min(crop.shape[:2]))
                crop = cv2.resize(
                    crop,
                    (max(1, round(crop.shape[1] * s_c)), max(1, round(crop.shape[0] * s_c))),
                    interpolation=cv2.INTER_CUBIC,
                )
            with contextlib.suppress(Exception):
                c_res = landmarker.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop, dtype=np.uint8))
                )
                if c_res.face_landmarks:
                    face.landmarks_z = np.array([p.z for p in c_res.face_landmarks[0]], dtype=np.float32)
                    if c_res.face_blendshapes and c_res.face_blendshapes[0]:
                        face.blendshapes = {
                            str(cat.category_name): float(cat.score)
                            for cat in c_res.face_blendshapes[0]
                            if getattr(cat, "category_name", None)
                        }
                    if c_res.facial_transformation_matrixes and c_res.facial_transformation_matrixes[0] is not None:
                        m_arr = np.asarray(c_res.facial_transformation_matrixes[0], dtype=np.float32)
                        if m_arr.shape == (4, 4) and np.all(np.isfinite(m_arr)):
                            face.pose_matrix = m_arr.copy()

    def analyze(self, image: RGBImage) -> list[AnalyzedFace]:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Face analysis requires an RGB image")
        with self._lock:
            groups = self._detect_landmarks(image)
            if max(image.shape[:2]) > self.detection_max_side:
                groups = self._detect_from_tiles(image, initial=groups)
            groups = self._recover_missed_faces_with_detector(image, groups)
            faces = [self.mask_builder.build(image.shape, points) for points in groups]
            self._enrich_faces_with_landmarker(image, faces)
        return faces

    def from_landmarks(
        self,
        image: RGBImage,
        landmark_points: Sequence[Sequence[Sequence[float]]],
    ) -> list[AnalyzedFace]:
        height, width = image.shape[:2]
        faces: list[AnalyzedFace] = []
        valid_counts = {face_mesh.FACEMESH_NUM_LANDMARKS}
        if self.refine_landmarks:
            valid_counts.add(face_mesh.FACEMESH_NUM_LANDMARKS + 10)
        for normalized in landmark_points:
            points = np.asarray(normalized, dtype=np.float32)
            if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] not in valid_counts:
                return self.analyze(image)
            pixels = points * np.array([width - 1, height - 1], dtype=np.float32)
            faces.append(self.mask_builder.build(image.shape, pixels))
        return faces

    def close(self) -> None:
        with self._lock:
            if self._mesh is not None:
                self._mesh.close()
                self._mesh = None
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None
