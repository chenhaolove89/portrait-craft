"""Local MediaPipe semantic masks for clothing and exposed body skin."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.foundation_models import resolve_foundation_model_path
from portrait_craft.retouch.mediapipe_runtime import task_resources
from portrait_craft.retouch.skin_sculpt import _normalized_gauss
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from mediapipe.tasks.python import vision

    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite

HAIR_CLASS_INDEX = 1
BODY_SKIN_CLASS_INDEX = 2
FACE_SKIN_CLASS_INDEX = 3
CLOTHING_CLASS_INDEX = 4
ACCESSORY_CLASS_INDEX = 5
SEMANTIC_CLASS_COUNT = 6
_MODEL_FILENAME = "selfie_multiclass_256x256.tflite"


@dataclass(frozen=True, slots=True)
class SemanticMatte:
    """Source-sized soft masks; accessories are deliberately not part of clothing."""

    clothing: NDArray[np.float32]
    person: NDArray[np.float32]
    clothing_coverage: float
    body_skin: NDArray[np.float32] | None = None
    hair: NDArray[np.float32] | None = None
    face_skin: NDArray[np.float32] | None = None
    hands_skin: NDArray[np.float32] | None = None
    accessories: NDArray[np.float32] | None = None


class ClothingSegmenter(Protocol):
    @property
    def available(self) -> bool: ...

    def matte(
        self,
        image: RGBImage,
        *,
        include_body_skin: bool = False,
        source_sha256: str | None = None,
    ) -> SemanticMatte: ...


def _guided_filter_safe(
    guide: NDArray[np.float32],
    src: NDArray[np.float32],
    radius: int,
    eps: float,
) -> NDArray[np.float32]:
    ximgproc = getattr(cv2, "ximgproc", None)
    if ximgproc is not None and hasattr(ximgproc, "guidedFilter"):
        return ximgproc.guidedFilter(guide, src, radius, eps)
    ksize = (max(1, int(radius) * 2 + 1), max(1, int(radius) * 2 + 1))
    g = guide.astype(np.float32, copy=False)
    p = src.astype(np.float32, copy=False)
    mean_g = cv2.boxFilter(g, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    corr_g = cv2.boxFilter(g * g, cv2.CV_32F, ksize)
    corr_gp = cv2.boxFilter(g * p, cv2.CV_32F, ksize)
    var_g = np.maximum(0.0, corr_g - mean_g * mean_g)
    cov_gp = corr_gp - mean_g * mean_p
    a = cov_gp / (var_g + np.float32(eps))
    b = mean_p - a * mean_g
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return (mean_a * g + mean_b).astype(np.float32)


def refine_semantic_matte(
    image: RGBImage,
    confidence_masks: NDArray[np.float32],
    category_mask: NDArray[np.uint8],
    *,
    output_size: tuple[int, int] | None = None,
    include_body_skin: bool = False,
    include_accessories: bool = False,
) -> SemanticMatte:
    """Refine model probabilities without inventing clothing from body landmarks.

    MediaPipe's Python API numbers classes from zero: background, hair, body skin,
    face skin, clothes, accessories. Its printed model card uses one-based labels.
    """
    if confidence_masks.ndim != 3 or confidence_masks.shape[0] != SEMANTIC_CLASS_COUNT:
        raise ValueError("The semantic segmenter must return exactly six confidence masks.")
    if category_mask.shape != confidence_masks.shape[1:]:
        raise ValueError("Category and confidence masks must have the same dimensions.")
    if not np.all(np.isfinite(confidence_masks)):
        raise ValueError("The semantic segmenter returned non-finite confidence values.")

    height, width = image.shape[:2]
    size = (width, height)
    category = cv2.resize(category_mask, size, interpolation=cv2.INTER_NEAREST)
    clothing_confidence = cv2.resize(
        np.clip(confidence_masks[CLOTHING_CLASS_INDEX], 0, 1),
        size,
        interpolation=cv2.INTER_LINEAR,
    )
    # Keep low-confidence transitions out of the editable area, then feather just
    # the predicted boundary instead of bleeding a torso-shaped mask onto the background.
    clothing_confidence *= category == CLOTHING_CLASS_INDEX
    clothing_confidence = cv2.GaussianBlur(clothing_confidence, (0, 0), 0.7)
    clothing = np.clip((clothing_confidence - 0.42) / 0.43, 0.0, 1.0)
    person = cv2.resize(
        np.clip(1.0 - confidence_masks[0], 0.0, 1.0),
        size,
        interpolation=cv2.INTER_LINEAR,
    )
    guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    radius = max(2, round(min(height, width) / 256))
    clothing = _guided_filter_safe(guide, clothing, radius, 0.001)
    person = _guided_filter_safe(guide, person, radius + 1, 0.002)
    destination = output_size or (width, height)
    hair_conf = cv2.resize(
        np.clip(confidence_masks[HAIR_CLASS_INDEX], 0, 1),
        size,
        interpolation=cv2.INTER_LINEAR,
    )
    hair_matte = _guided_filter_safe(guide, hair_conf, radius, 0.001)
    accessories = None
    if include_accessories:
        # This class is separate from both clothing and skin. The colour
        # matcher requests it only on its small, local analysis image.
        confidence = cv2.resize(
            np.clip(confidence_masks[ACCESSORY_CLASS_INDEX], 0, 1), size, interpolation=cv2.INTER_LINEAR,
        )
        accessories = _guided_filter_safe(guide, confidence, radius, 0.001)
        np.clip(accessories, 0.0, 1.0, out=accessories)
        if destination != size:
            accessories = cv2.resize(accessories, destination, interpolation=cv2.INTER_LINEAR)
    face_skin_conf = cv2.resize(
        np.clip(confidence_masks[FACE_SKIN_CLASS_INDEX], 0, 1),
        size,
        interpolation=cv2.INTER_LINEAR,
    )
    if destination != size:
        clothing = cv2.resize(clothing, destination, interpolation=cv2.INTER_LINEAR)
        person = cv2.resize(person, destination, interpolation=cv2.INTER_LINEAR)
        hair_matte = cv2.resize(hair_matte, destination, interpolation=cv2.INTER_LINEAR)
        face_skin_conf = cv2.resize(face_skin_conf, destination, interpolation=cv2.INTER_LINEAR)
    body_skin = None
    if include_body_skin:
        body_category = category == BODY_SKIN_CLASS_INDEX
        confidence = cv2.resize(
            np.clip(confidence_masks[BODY_SKIN_CLASS_INDEX], 0, 1),
            size,
            interpolation=cv2.INTER_LINEAR,
        )
        confidence = cv2.GaussianBlur(confidence * body_category, (0, 0), 0.75)
        body_skin = np.clip((confidence - 0.54) / 0.34, 0.0, 1.0)
        if destination != size:
            body_skin = cv2.resize(body_skin, destination, interpolation=cv2.INTER_LINEAR)
            body_category = cv2.resize(
                body_category.astype(np.uint8), destination, interpolation=cv2.INTER_NEAREST,
            ) != 0
        body_skin *= body_category
    clothing = np.ascontiguousarray(np.clip(clothing, 0, 1), dtype=np.float32)
    person = np.ascontiguousarray(np.clip(person, 0, 1), dtype=np.float32)
    hair_out = np.ascontiguousarray(np.clip(hair_matte, 0, 1), dtype=np.float32)
    face_skin_out = np.ascontiguousarray(np.clip(face_skin_conf, 0, 1), dtype=np.float32)
    return SemanticMatte(
        clothing=clothing,
        person=person,
        clothing_coverage=float(np.count_nonzero(clothing >= 0.35) / clothing.size),
        body_skin=body_skin,
        hair=hair_out,
        face_skin=face_skin_out,
        accessories=accessories,
    )


class MediaPipeClothingSegmenter:
    """Lazy, reusable selfie-multiclass segmenter with Unicode-safe model loading."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        vision_suite: HeavyAIVisionSuite | None = None,
    ) -> None:
        self._explicit_model_path = model_path
        self._vision_suite = vision_suite
        self._segmenter: vision.ImageSegmenter | None = None
        self._lock = threading.Lock()

    @property
    def model_path(self) -> Path:
        return resolve_foundation_model_path(_MODEL_FILENAME, self._explicit_model_path)

    @property
    def available(self) -> bool:
        if self._vision_suite is not None and bool(
            self._vision_suite.manager.resolve_slot_candidates("human_parsing")
        ):
            return True
        return self.model_path.is_file()

    def matte(
        self,
        image: RGBImage,
        *,
        include_body_skin: bool = False,
        source_sha256: str | None = None,
        local_only: bool = False,
        include_accessories: bool = False,
    ) -> SemanticMatte:
        """Use only the bundled segmenter when local_only is set, even with a cloud profile."""
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Clothing segmentation expects an RGB uint8 image.")
        if not local_only and self._vision_suite is not None:
            hp = self._vision_suite.predict_human_parsing(image, source_sha256=source_sha256)
            if hp is not None:
                body_skin = (
                    np.ascontiguousarray(
                        np.clip(hp.body_skin + hp.face_neck_skin * 0.35, 0.0, 1.0),
                        dtype=np.float32,
                    )
                    if include_body_skin
                    else None
                )
                return SemanticMatte(
                    clothing=hp.clothing,
                    person=hp.person,
                    clothing_coverage=float(np.count_nonzero(hp.clothing >= 0.35) / hp.clothing.size),
                    body_skin=body_skin,
                    hair=hp.hair,
                    face_skin=hp.face_neck_skin,
                    hands_skin=hp.hands_skin,
                )
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Clothing segmentation model not found: {self.model_path}")
        height, width = image.shape[:2]
        scale = min(1.0, 768 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        thumbnail = np.ascontiguousarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        with self._lock, task_resources():
            if self._segmenter is None:
                options = vision.ImageSegmenterOptions(
                    base_options=mp_tasks.BaseOptions(model_asset_buffer=self.model_path.read_bytes()),
                    running_mode=vision.RunningMode.IMAGE,
                    output_category_mask=True,
                    output_confidence_masks=True,
                )
                self._segmenter = vision.ImageSegmenter.create_from_options(options)
            result = self._segmenter.segment(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=thumbnail)
            )
            if not result.confidence_masks or len(result.confidence_masks) != SEMANTIC_CLASS_COUNT:
                raise RuntimeError("Clothing segmentation did not return all six semantic classes.")
            if result.category_mask is None:
                raise RuntimeError("Clothing segmentation did not return a category mask.")
            confidence = np.stack(
                [mask.numpy_view() for mask in result.confidence_masks]
            ).astype(np.float32)
            category = result.category_mask.numpy_view().astype(np.uint8)
        return refine_semantic_matte(
            thumbnail, confidence, category, output_size=(width, height),
            include_body_skin=include_body_skin, include_accessories=include_accessories,
        )

    def close(self) -> None:
        with self._lock:
            if self._segmenter is not None:
                self._segmenter.close()
                self._segmenter = None


def apply_clothing_dewrinkle(
    image: RGBImage,
    clothing_matte: NDArray[np.float32] | None,
    strength: float,
    *,
    roi_bounds: tuple[int, int, int, int] | None = None,
    person_mask: NDArray[np.float32] | None = None,
) -> RGBImage:
    """Soften mid-frequency garment creases while strictly preserving sharp prints and buttons."""
    if strength <= 0.0 or clothing_matte is None:
        return image.copy()

    height, width = image.shape[:2]
    if clothing_matte.shape[:2] != (height, width):
        return image.copy()

    w_full = smoothstep(np.clip(clothing_matte.astype(np.float32), 0.0, 1.0), 0.28, 0.76)
    if person_mask is not None and person_mask.shape[:2] == (height, width):
        w_full *= np.clip(person_mask.astype(np.float32), 0.0, 1.0)
    active = w_full > 0.02
    if not np.any(active):
        return image.copy()

    bx, by, bw, bh = cv2.boundingRect(active.astype(np.uint8))
    if bw < 8 or bh < 8:
        return image.copy()

    ref_scale = max(128.0, float(min(height, width)))
    sigma_fabric = max(16.0, ref_scale * 0.042)
    sigma_fine = max(1.0, ref_scale * 0.0020)
    sigma_mid = max(10.0, ref_scale * 0.024)
    pad = max(16, int(np.ceil(sigma_fabric * 3.0)))

    if roi_bounds is not None:
        rx0, ry0, rx1, ry1 = roi_bounds
        ix0, iy0 = max(bx, rx0), max(by, ry0)
        ix1, iy1 = min(bx + bw, rx1), min(by + bh, ry1)
        if ix1 <= ix0 or iy1 <= iy0:
            return image.copy()
        x0 = max(0, ix0 - pad)
        y0 = max(0, iy0 - pad)
        x1 = min(width, ix1 + pad)
        y1 = min(height, iy1 + pad)
    else:
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(width, bx + bw + pad)
        y1 = min(height, by + bh + pad)
        ix0, iy0, ix1, iy1 = x0, y0, x1, y1

    crop = image[y0:y1, x0:x1]
    w_crop = w_full[y0:y1, x0:x1]
    if not np.any(w_crop > 0.02):
        return image.copy()

    lab = rgb_to_lab(crop)
    light = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    # Isolate local garment base chroma/luma to detect buttons, logos, and sharp ink prints.
    l_base = _normalized_gauss(light, w_crop, sigma_fabric, light)
    a_base = _normalized_gauss(a_ch, w_crop, sigma_fabric, a_ch)
    b_base = _normalized_gauss(b_ch, w_crop, sigma_fabric, b_ch)

    chroma_diff = np.hypot(a_ch - a_base, b_ch - b_base)
    luma_diff = np.abs(light - l_base)
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_l = np.hypot(gx, gy)

    colored_feature = smoothstep(chroma_diff, 5.5, 13.0)
    high_contrast_print = smoothstep(luma_diff, 14.0, 28.0) * smoothstep(grad_l, 3.2, 9.0)
    extreme_ink = smoothstep(luma_diff, 22.0, 38.0)
    sharp_detail = smoothstep(grad_l, 7.0, 16.5)

    raw_guard = np.clip(
        np.maximum.reduce([colored_feature, high_contrast_print, extreme_ink, sharp_detail]),
        0.0,
        1.0,
    )
    pad_r = max(2, round(ref_scale * 0.0028))
    guard_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_r * 2 + 1, pad_r * 2 + 1))
    guard_bin = (raw_guard >= 0.18).astype(np.uint8) * 255
    guard_dilated = cv2.GaussianBlur(
        cv2.dilate(guard_bin, guard_k), (0, 0), max(0.8, pad_r * 0.55),
    ).astype(np.float32) / 255.0
    feature_guard = np.clip(np.maximum(raw_guard, guard_dilated), 0.0, 1.0)

    # Attenuate only mid-frequency garment creases while leaving fine weave micro-grain untouched.
    # Exclude protected print/button pixels from Gaussian support so dark ink never bleeds halos onto fabric.
    safe_cloth_w = w_crop * np.clip(1.0 - feature_guard * 1.4, 0.0, 1.0)
    l_fine = _normalized_gauss(light, safe_cloth_w, sigma_fine, light)
    l_mid = _normalized_gauss(light, safe_cloth_w, sigma_mid, light)
    crease_delta = np.clip(l_mid - l_fine, -18.0, 18.0)
    eff_alpha = w_crop * ((1.0 - feature_guard) ** 1.6) * min(0.84, float(strength) * 0.78)
    lab_out = lab.copy()
    lab_out[:, :, 0] = np.clip(light + crease_delta * eff_alpha, 0.0, 100.0)
    converted = lab_to_rgb(lab_out)

    # Fuse Megvii NAFNet (`pc_nafnet_dewrinkle_v1.onnx`) neural fabric crease-flattening residual
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_wrinkle = get_builtin_micro_suite().predict_nafnet_clothing_dewrinkle(crop, w_crop, feature_guard)
    if nn_wrinkle is not None:
        # Preserve fine weave micro-texture while applying NAFNet's dipole fold attenuation
        fine_rgb = crop.astype(np.float32) - cv2.GaussianBlur(crop.astype(np.float32), (0, 0), sigma_fine)
        nn_target = np.clip(crop.astype(np.float32) + nn_wrinkle * 255.0 + fine_rgb * 0.25, 0.0, 255.0)
        nn_blend = np.clip(eff_alpha * 0.68, 0.0, 0.68)[..., None]
        converted = np.rint(
            np.clip(converted.astype(np.float32) * (1.0 - nn_blend) + nn_target * nn_blend, 0.0, 255.0)
        ).astype(np.uint8)

    output = image.copy()
    inner_mask = (w_crop > 0.02) & (feature_guard < 0.30)
    inner_view = output[iy0:iy1, ix0:ix1]
    crop_mask = inner_mask[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    crop_converted = converted[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    inner_view[crop_mask] = crop_converted[crop_mask]
    return output


from portrait_craft.retouch.clothing_lint import apply_clothing_lint_removal  # noqa: E402, F401

