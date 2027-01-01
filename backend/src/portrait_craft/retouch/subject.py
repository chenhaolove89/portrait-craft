"""Soft local person masks with v4 BiRefNet ONNX matting and MediaPipe fallback."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.ai_runtime.matte_source import MatteSource
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.matting import OptionalOnnxMattingSegmenter
from portrait_craft.retouch.mediapipe_runtime import load_solution
from portrait_craft.retouch.tonal_math import smoothstep

if TYPE_CHECKING:
    from mediapipe.python.solution_base import SolutionBase

    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite


class MediaPipeSubjectMasker:
    """Subject matting prioritizing v4 BiRefNet via ModelPool, with MediaPipe fallback."""

    def __init__(
        self,
        *,
        onnx_manifest: Path | None = None,
        vision_suite: HeavyAIVisionSuite | None = None,
    ) -> None:
        self._graph: SolutionBase | None = None
        self._lock = threading.Lock()
        self._onnx_matting = OptionalOnnxMattingSegmenter(onnx_manifest)
        self._vision_suite = vision_suite
        self._last_backend: str | None = None

    @property
    def backend_name(self) -> str:
        if self._vision_suite is not None and self._vision_suite.manager.resolve_slot_candidates("matte"):
            active = self._vision_suite.manager.resolve_slot_candidates("matte")[0][0].id
            return f"onnx-birefnet:{active}"
        return "onnx-matting" if self._onnx_matting.available else "mediapipe-selfie-guided"

    def matte(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
        matte_source: MatteSource | None = None,
    ) -> NDArray[np.float32]:
        if self._vision_suite is not None:
            if matte_source is None:
                predicted = self._vision_suite.predict_matte(image, source_sha256=source_sha256)
            else:
                predicted = self._vision_suite.predict_matte(
                    image, source_sha256=source_sha256, matte_source=matte_source,
                )
            if predicted is not None:
                alpha, model_id = predicted
                if alpha.shape == image.shape[:2] and np.all(np.isfinite(alpha)):
                    self._last_backend = model_id
                    return alpha

        onnx_matte = self._onnx_matting.matte(image)
        if onnx_matte is not None and onnx_matte.shape == image.shape[:2] and np.all(np.isfinite(onnx_matte)):
            self._last_backend = "onnx-matting-hook"
            return onnx_matte

        self._last_backend = "mediapipe-selfie-guided"
        height, width = image.shape[:2]
        scale = min(1.0, 768 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        thumbnail = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        with self._lock:
            if self._graph is None:
                from mediapipe.python.solutions import selfie_segmentation

                self._graph = load_solution(
                    selfie_segmentation._BINARYPB_FILE_PATH,
                    side_inputs={"model_selection": 0},
                    outputs=["segmentation_mask"],
                )
            confidence = self._graph.process(thumbnail).segmentation_mask

        if confidence is None:
            return np.zeros((height, width), dtype=np.float32)

        # Tighten MediaPipe's soft 256px probability tail and snap with a scale-aware guided radius
        # so background walls outside shoulders and arms never inherit bright foreground halo weights.
        conf_f = np.nan_to_num(confidence.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        alpha = smoothstep(conf_f, 0.36, 0.78)
        guide = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gf_radius = max(6, round(min(size) / 48))
        ximgproc = getattr(cv2, "ximgproc", None)
        if ximgproc is not None and hasattr(ximgproc, "guidedFilter"):
            refined = ximgproc.guidedFilter(guide, alpha, gf_radius, 0.001)
        else:
            ksize = (gf_radius * 2 + 1, gf_radius * 2 + 1)
            mean_g = cv2.boxFilter(guide, cv2.CV_32F, ksize)
            mean_p = cv2.boxFilter(alpha, cv2.CV_32F, ksize)
            corr_g = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
            corr_gp = cv2.boxFilter(guide * alpha, cv2.CV_32F, ksize)
            var_g = np.maximum(0.0, corr_g - mean_g * mean_g)
            cov_gp = corr_gp - mean_g * mean_p
            a_coef = cov_gp / (var_g + np.float32(0.001))
            b_coef = mean_p - a_coef * mean_g
            mean_a = cv2.boxFilter(a_coef, cv2.CV_32F, ksize)
            mean_b = cv2.boxFilter(b_coef, cv2.CV_32F, ksize)
            refined = (mean_a * guide + mean_b).astype(np.float32)
        if not np.all(np.isfinite(refined)):
            refined = np.nan_to_num(refined, nan=0.0, posinf=1.0, neginf=0.0)
        refined = np.clip((refined - 0.06) / 0.90, 0.0, 1.0).astype(np.float32)
        return cv2.resize(refined, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    def close(self) -> None:
        with self._lock:
            if self._graph is not None:
                self._graph.close()
                self._graph = None
