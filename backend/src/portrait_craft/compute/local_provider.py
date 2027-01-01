"""Fully local MediaPipe/OpenCV compute provider with optional future model hooks."""

from __future__ import annotations

import inspect
import os
from base64 import b64encode
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from portrait_craft.retouch.beautygrpo import BeautyGuide

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.ai_runtime.cache import preview_maps
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.compute.base import ComputeProvider
from portrait_craft.core.color import read_srgb
from portrait_craft.core.models import (
    ComputeMode,
    FaceDetectionSummary,
    LayerPlan,
    PresetConfig,
    SessionToneTarget,
    has_active_body_geometry,
)
from portrait_craft.core.precision import WorkingImage, analysis_rgb8
from portrait_craft.retouch.body import BodyRetouchResult
from portrait_craft.retouch.brush import exclude_protect_mask
from portrait_craft.retouch.clothing import ClothingSegmenter, MediaPipeClothingSegmenter
from portrait_craft.retouch.demographics import (
    FaceDemographics,
    adapt_strengths_for_demographics,
)
from portrait_craft.retouch.dodge_burn import (
    apply_manual_dodge_burn,
    merge_manual_offset_into_psd_gray,
)
from portrait_craft.retouch.engine import (
    CachedFaceCrop,
    LocalRetouchEngine,
    MaskPreview,
    _boxes_overlap,
    _slice_face_parsing,
    corrected_face_skin,
    face_crop_bounds,
    face_geometry_bounds,
    warp_analyzed_faces,
)
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer, RGBImage, color_match_skin_mask
from portrait_craft.retouch.geometry import face_geometry_strength
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter
from portrait_craft.retouch.liquify import (
    DisplacementPatch,
    aligned_protect_region,
    warp_mask_by_displacement,
)
from portrait_craft.retouch.look import apply_vivid_grade, apply_vivid_grade_float
from portrait_craft.retouch.portrait_grade import (
    FaceShadowReference,
    display_luma,
    face_shadow_references,
    guide_shadow_response,
    recover_skin_highlights,
)
from portrait_craft.retouch.pose import (
    BodyAnalyzer,
    BodyPose,
    MediaPipeBodyAnalyzer,
    body_tone_reference_faces,
)
from portrait_craft.retouch.skin_layers import (
    GrayReference,
    NeutralGrayCache,
    apply_neutral_gray,
    estimate_face_mesh_normals,
    gray_reference_for_face,
    match_body_skin_tones,
    render_neutral_gray_psd_canvas,
)
from portrait_craft.retouch.skin_sculpt import build_accessory_guards
from portrait_craft.retouch.subject import MediaPipeSubjectMasker
from portrait_craft.retouch.tonal_math import smoothstep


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


def _clothing_dewrinkle_requested(preset: PresetConfig) -> bool:
    return bool(preset.strengths.clothing_dewrinkle) or any(
        edit.overrides.clothing_dewrinkle for edit in preset.face_edits
    )


def _clothing_lint_requested(preset: PresetConfig) -> bool:
    return bool(preset.strengths.clothing_lint_removal) or any(
        edit.overrides.clothing_lint_removal for edit in preset.face_edits
    )


def _underarm_cleanup_requested(preset: PresetConfig) -> bool:
    return bool(
        preset.strengths.underarm_cleanup
        or preset.strengths.accessory_breast_removal
        or preset.strengths.hand_beautify
    ) or any(
        edit.overrides.underarm_cleanup
        or edit.overrides.accessory_breast_removal
        or edit.overrides.hand_beautify
        for edit in preset.face_edits
    )


def _body_skin_requested(preset: PresetConfig) -> bool:
    return bool(
        preset.strengths.body_skin_smoothing or preset.strengths.body_skin_evenness
    ) or any(
        edit.overrides.body_skin_smoothing or edit.overrides.body_skin_evenness
        for edit in preset.face_edits
    )


def _clothing_matte_needed_for_retouch(preset: PresetConfig) -> bool:
    return (
        _clothing_dewrinkle_requested(preset)
        or _clothing_lint_requested(preset)
        or _underarm_cleanup_requested(preset)
        or _body_skin_requested(preset)
    )


def _outer_flyaway_requested(preset: PresetConfig) -> bool:
    outer = preset.adjustments.facial_details.outer_flyaway_removal
    return bool(outer.enabled and outer.strength > 0)


def _body_geometry_requested(preset: PresetConfig) -> bool:
    if preset.child_safe:
        return False
    overrides = [
        preset.strengths.model_copy(update=edit.overrides.strength_updates())
        for edit in preset.face_edits
    ]
    return any(has_active_body_geometry(strengths) for strengths in [preset.strengths, *overrides])


def _geometry_requested(preset: PresetConfig) -> bool:
    if preset.child_safe:
        return False
    if _body_geometry_requested(preset):
        return True
    overrides = [
        preset.strengths.model_copy(update=edit.overrides.strength_updates())
        for edit in preset.face_edits
    ]
    return any(
        strengths.allow_face_reshape and face_geometry_strength(strengths) > 0
        for strengths in [preset.strengths, *overrides]
    )


def _preview_gray_map(
    crop: NDArray[np.float32],
    adjusted: NDArray[np.float32],
    strength: float,
    bounds: tuple[int, int, int, int],
    origin: tuple[int, int],
) -> str | None:
    """Pack the actual unit-strength soft-light offset, not the source pixels.

    One R8 64x64 tile per visible face. Soft light adds the same amount to
    all three channels. Encode signed deltas around 128 with 1/1536 steps.
    """
    x0, y0, x1, y1 = bounds
    x0, y0, x1, y1 = x0 - origin[0], y0 - origin[1], x1 - origin[0], y1 - origin[1]
    h, w = crop.shape[:2]
    if strength < 1e-4 or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        return None
    try:
        diff = adjusted[y0:y1, x0:x1, 0] - crop[y0:y1, x0:x1, 0]
        tile = cv2.resize(diff, (64, 64), interpolation=cv2.INTER_AREA)
        data = np.rint(np.clip(128.0 + tile * (1536.0 / strength), 0, 255)).astype(np.uint8)
        return b64encode(data.tobytes()).decode("ascii")
    except (MemoryError, cv2.error):
        return None


def needs_grade_subject(preset: PresetConfig, skin_matte: NDArray[np.float32] | None) -> bool:
    """Warmth and highlight recovery already have their own mask on a face.

    Shadows, vivid looks and regions with no valid skin still need the subject
    matte. This includes a zoomed patch outside a face in the same photograph.
    """
    strengths = preset.strengths
    if preset.look == "vivid" or strengths.shadow_lift > 0:
        return True
    return (strengths.highlight_recovery > 0 or strengths.warmth_shift != 0) and (
        skin_matte is None or not skin_matte.size or float(skin_matte.max()) <= 1e-3
    )


def build_grade_skin_matte(
    faces: Sequence[AnalyzedFace] | None,
    shape: tuple[int, int],
    *,
    region: tuple[int, int, int, int] | None = None,
) -> NDArray[np.float32] | None:
    """Feather skin at native scale. Only a globally empty matte permits subject fallback."""
    if not faces:
        return None
    h_g, w_g = shape
    valid_masks = [face.skin_mask for face in faces if face.skin_mask.shape == (h_g, w_g)]
    if not valid_masks:
        return None
    # A 21x21 float Gaussian at sigma 2.5 has a ten-pixel support.
    # A single central value of 11/255 guarantees a peak above 1e-3,
    # even if the requested crop misses that face. For lower-confidence
    # masks, keep the original full-frame decision before slicing.
    full = (0, 0, w_g, h_g)
    x0, y0, x1, y1 = region or full
    area = full
    if region is not None and region != full:
        peak = max(int(mask.max()) for mask in valid_masks)
        if peak == 0:
            return None
        if peak >= 11:
            # Align both ends with the full row so the Gaussian uses the
            # same SIMD lanes and scalar tail as a full-resolution export.
            block = 16
            left = max(0, x0 - 10) // block * block
            right = w_g - max(0, w_g - x1 - 10) // block * block
            area = (left, max(0, y0 - 10), right, min(h_g, y1 + 10))
    left, top, right, bottom = area
    window = np.s_[top:bottom, left:right]
    merged_u8 = valid_masks[0][window]
    if len(valid_masks) > 1:
        merged_u8 = merged_u8.copy()
        for mask in valid_masks[1:]:
            np.maximum(merged_u8, mask[window], out=merged_u8)
    if area == full and not np.any(merged_u8):
        return None
    skin_f = merged_u8.astype(np.float32)
    skin_f *= np.float32(1.0 / 255.0)
    cv2.GaussianBlur(skin_f, (21, 21), 2.5, dst=skin_f)
    if area == full and float(skin_f.max()) <= 1e-3:
        return None
    allocated = skin_f.size
    skin_f = skin_f[y0 - top:y1 - top, x0 - left:x1 - left]
    np.clip(skin_f, 0.0, 1.0, out=skin_f)
    if allocated > (y1 - y0 + 20) * (x1 - x0 + 20):
        return skin_f.copy()
    return skin_f


def grade_portrait_precision(
    provider: LocalComputeProvider,
    image: WorkingImage,
    preset: PresetConfig,
    *,
    source: WorkingImage,
    faces: Sequence[AnalyzedFace] | None,
    subject_matte: NDArray[np.float32] | Callable[[], NDArray[np.float32]] | None,
    origin: tuple[int, int] = (0, 0),
    source_faces: Sequence[AnalyzedFace] | None = None,
    displacement: DisplacementPatch | None = None,
) -> WorkingImage:
    """Share full-face metering and matte selection across export, preview and proofs."""
    x, y = origin
    width, height = image.size
    strengths = preset.strengths
    skin = None
    if strengths.warmth_shift != 0 or strengths.highlight_recovery > 0:
        skin = build_grade_skin_matte(faces, source.rgb.shape[:2], region=(x, y, x + width, y + height))
    if callable(subject_matte):
        subject_matte = subject_matte() if needs_grade_subject(preset, skin) else None
    references = (
        face_shadow_references(
            source.rgb, faces, (x, y, x + width, y + height), source_faces=source_faces,
        )
        if faces and strengths.shadow_lift > 0 else ()
    )
    # Older providers can implement a subset of the optional keywords. Do
    # not retry a failed render if the provider itself raised a TypeError.
    grade = provider.color_grade_precision
    options = {"subject_matte": subject_matte, "skin_matte": skin, "shadow_references": references}
    parameters = inspect.signature(grade).parameters
    if not any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        options = {key: value for key, value in options.items() if key in parameters}
    result = grade(image, preset, **options)
    strokes = preset.adjustments.mask_corrections.protect
    if strokes and preset.look != "vivid" and (
        strengths.shadow_lift > 0 or strengths.warmth_shift != 0 or strengths.highlight_recovery > 0
    ):
        # Mask just this portrait grade's contribution. Earlier skin edits
        # have already observed brush flow. Later manual colour edits and
        # creative looks still cover the whole photograph.
        protected = aligned_protect_region(strokes, source.size, (x, y, x + width, y + height), displacement)
        if protected is not None:
            (left, top, right, bottom), alpha = protected
            for row in range(top, bottom, 128):
                end = min(bottom, row + 128)
                weight = alpha[row - top:end - top, :, None]
                dst = result.rgb[row:end, left:right]
                dst[:] = dst * (1.0 - weight) + image.rgb[row:end, left:right] * weight
    return result


class LocalComputeProvider(ComputeProvider):
    """Local 478-landmark FaceMesh pipeline; no cloud API is used by any local stage."""

    name = "local"
    mode = ComputeMode.LOCAL

    def __init__(
        self,
        model_hooks: LocalModelHooks | None = None,
        *,
        model_manager: ModelManager | None = None,
        face_analyzer: FaceAnalyzer | None = None,
        body_analyzer: BodyAnalyzer | None = None,
        clothing_segmenter: ClothingSegmenter | None = None,
        beautygrpo_guide: BeautyGuide | None = None,
        strict_commercial_edition: bool | None = None,
    ) -> None:
        self.model_hooks = model_hooks or LocalModelHooks.from_env()
        self.model_manager = model_manager or ModelManager(
            models_dir=self.model_hooks.models_dir,
            strict_commercial_edition=strict_commercial_edition,
        )
        if strict_commercial_edition is True:
            self.model_manager.enforce_commercial_edition_lock()
        effective_beautygrpo = None if self.model_manager.strict_commercial_edition else beautygrpo_guide
        self.vision_suite = HeavyAIVisionSuite(self.model_manager)
        self.inpainter = OptionalOnnxLamaInpainter(
            self.model_hooks.manifest_path("inpaint"),
            vision_suite=self.vision_suite,
        )
        self.engine = LocalRetouchEngine(
            face_analyzer=face_analyzer,
            body_analyzer=body_analyzer,
            inpainter=self.inpainter,
            vision_suite=self.vision_suite,
            beautygrpo_guide=effective_beautygrpo,
        )
        self.subject_masker = MediaPipeSubjectMasker(
            onnx_manifest=self.model_hooks.manifest_path("matting"),
            vision_suite=self.vision_suite,
        )
        self.clothing_segmenter = clothing_segmenter or MediaPipeClothingSegmenter(
            vision_suite=self.vision_suite,
        )

    def depth_map(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
    ) -> NDArray[np.float32] | None:
        predicted = self.vision_suite.predict_depth(image, source_sha256=source_sha256)
        return predicted[0] if predicted is not None else None

    def surface_normals(
        self,
        image: RGBImage,
        *,
        source_sha256: str | None = None,
    ) -> NDArray[np.float32] | None:
        predicted = self.vision_suite.predict_surface_normals(image, source_sha256=source_sha256)
        return predicted[0] if predicted is not None else None

    async def healthcheck(self) -> dict[str, Any]:
        # A top-level spec lookup also works with PyInstaller's frozen importer.
        # Importing the package to read __file__ initializes its drawing stack.
        spec = find_spec("mediapipe")
        if spec is None or spec.origin is None:
            raise ModuleNotFoundError("mediapipe")
        module_root = Path(spec.origin).resolve().parent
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
        ximgproc = getattr(cv2, "ximgproc", None)
        guided_filter = ximgproc is not None and hasattr(ximgproc, "guidedFilter")
        iris_landmarks = getattr(self.engine.face_analyzer, "refine_landmarks", False)
        return {
            "provider": self.name,
            "mode": self.mode.value,
            "status": "ready" if models_ready else "unavailable",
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
            "inpaint_backend": (
                f"onnx-{self.inpainter.active_model_id}"
                if self.inpainter.available and self.inpainter.active_model_id
                else "texture-preserving-cv"
            ),
            "clothing_segmentation": self.clothing_segmenter.available,
            "clothing_classes": ["background", "hair", "body-skin", "face-skin", "clothes", "others"],
            "models_dir": str(self.model_hooks.models_dir)
            if self.model_hooks.models_dir
            else None,
            "ml_hooks": self.model_hooks.inspect_available(),
            "ai_runtime": self.model_manager.acceleration_status(),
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
        return color_match_skin_mask(faces)

    async def retouch_portrait(
        self,
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        session_tone_targets: Sequence[SessionToneTarget] | None = None,
    ) -> tuple[Image.Image, list[LayerPlan]]:
        if _skin_layers_requested(preset) or bool(preset.adjustments.dodge_burn_strokes):
            rendered, layers = self.retouch_precision(
                WorkingImage.from_image(image),
                preset,
                face_summary,
                session_tone_targets=session_tone_targets,
            )
            return rendered.to_image(), layers
        source = np.asarray(image.convert("RGB"), dtype=np.uint8)
        subject_matte = (
            self.subject_masker.matte(source)
            if _outer_flyaway_requested(preset)
            else None
        )
        clothing_matte = (
            self.clothing_segmenter.matte(source).clothing
            if (
                _clothing_dewrinkle_requested(preset)
                or _clothing_lint_requested(preset)
                or _underarm_cleanup_requested(preset)
            )
            and self.clothing_segmenter.available
            else None
        )
        result = self.engine.retouch(
            image,
            preset,
            face_summary,
            subject_matte=subject_matte,
            clothing_matte=clothing_matte,
            session_tone_targets=session_tone_targets,
        )
        return result.image, result.layers

    def _skin_layers(
        self,
        image: WorkingImage,
        source: RGBImage,
        faces: list[AnalyzedFace],
        preset: PresetConfig,
        *,
        capture_gray_canvas: list[RGBImage] | None = None,
        roi_bounds: tuple[int, int, int, int] | None = None,
        base_full_image: WorkingImage | None = None,
        view_full_image: Image.Image | None = None,
        cleaned_full_image: Image.Image | None = None,
        gray_layer_cache: NeutralGrayCache | None = None,
        bodies: list[BodyPose] | None = None,
        body_skin_override: np.ndarray | None = None,
        parsing_source: RGBImage | None = None,
        parsed_by_face: dict[int, tuple[tuple[int, int, int, int], Any]] | None = None,
        working_mask_by_face: dict[int, Any] | None = None,
        preview_gray_maps: dict[int, str] | None = None,
        demographics_by_face: dict[int, FaceDemographics] | None = None,
        reuse_composite: bool = False,
    ) -> tuple[WorkingImage, list[LayerPlan]]:
        overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
        gray_strengths = []
        tone_strengths = []
        for index in range(len(faces)):
            local = overrides.get(index)
            strengths = preset.strengths
            explicit_keys: set[str] = set()
            role_override = None
            if local is not None:
                vals = local.strength_updates()
                role_override = local.subject_role_override
                explicit_keys = set(vals.keys())
                if vals:
                    strengths = strengths.model_copy(update=vals)
            if demographics_by_face is not None and index in demographics_by_face:
                eff_for_adapt = (
                    strengths
                    if strengths.auto_subject_adaptation
                    else strengths.model_copy(update={"auto_subject_adaptation": True})
                )
                strengths = adapt_strengths_for_demographics(
                    eff_for_adapt,
                    demographics_by_face[index],
                    explicit_override_keys=explicit_keys,
                )
            elif role_override is not None and role_override != "auto":
                demo = FaceDemographics(
                    age_group="child"
                    if role_override == "child"
                    else ("senior" if role_override == "senior" else "adult"),
                    gender_hint="male"
                    if role_override == "male"
                    else ("female" if role_override == "female" else "neutral"),
                    source="manual-override",
                )
                strengths = adapt_strengths_for_demographics(
                    strengths.model_copy(update={"auto_subject_adaptation": True}),
                    demo,
                    explicit_override_keys=explicit_keys,
                )
            gray_strengths.append(strengths.neutral_gray)
            tone_strengths.append(strengths.body_skin_tone)
        gray_max = max(gray_strengths, default=0.0)
        tone_max = max(tone_strengths, default=0.0)
        if max(gray_max, tone_max) <= 0:
            return image, []

        full_h, full_w = source.shape[:2]
        rx0, ry0, rx1, ry1 = roi_bounds if roi_bounds is not None else (0, 0, full_w, full_h)
        # apply_8bit_edit owns its composite. The PSD gray canvas still
        # needs a snapshot of the pre-gray pixels, as do direct callers.
        output = image.rgb if reuse_composite and capture_gray_canvas is None else image.rgb.copy()
        layers = []
        strength_limit = 0.70 if preset.child_safe else 1.0
        tone_ref_faces = (
            body_tone_reference_faces(faces, tone_strengths, bodies)
            if roi_bounds is not None
            else set()
        )
        # Reuse already-decoded SegFormer-B5 face parsing maps from engine.retouch (0ms zero re-decode).
        parse_img = parsing_source if parsing_source is not None else source
        has_face_parsing = bool(
            faces and self.vision_suite.manager.resolve_slot_candidates("face_parsing")
        )
        resolved_parsed: dict[int, tuple[tuple[int, int, int, int], Any]] = (
            dict(parsed_by_face) if parsed_by_face else {}
        )
        if has_face_parsing:
            for face_index, face in enumerate(faces):
                if face_index in resolved_parsed:
                    continue
                # Avoid reconstructing all 19 full-resolution face maps when panning.
                # Body tone can still need a face outside the view as its reference.
                if (
                    roi_bounds is not None and not tone_max and face_index not in tone_ref_faces
                    and is_apple_silicon() and not _boxes_overlap(face_crop_bounds(face, source.shape), roi_bounds)
                ):
                    continue
                px0, py0, px1, py1 = self.vision_suite.face_parsing_crop_bounds(face, parse_img.shape)
                if px1 > px0 and py1 > py0:
                    parsed_wide = self.vision_suite.predict_face_parsing_for_crop(parse_img[py0:py1, px0:px1])
                    if parsed_wide is not None:
                        resolved_parsed[face_index] = ((px0, py0, px1, py1), parsed_wide)
        parsed_by_face = resolved_parsed

        tone_source = source
        gray_count = 0
        gray_crops: list[
            tuple[tuple[int, int, int, int], np.ndarray, float, np.ndarray | None, GrayReference]
        ] = []
        gray_boxes = [face_crop_bounds(face, source.shape) for face in faces] if gray_max else []
        for face_index, (strength, face) in enumerate(zip(gray_strengths, faces, strict=True)):
            if strength <= 0:
                continue
            left, top, right, bottom = gray_boxes[face_index]
            in_roi = roi_bounds is None or _boxes_overlap((left, top, right, bottom), roi_bounds)
            if not in_roi and face_index not in tone_ref_faces:
                continue
            region = np.s_[top:bottom, left:right]
            origin = (left, top)
            local_landmarks = face.landmarks - np.asarray(origin, dtype=np.float32)
            raw_mask = face.skin_mask[region]
            ix0, iy0 = max(left, rx0), max(top, ry0)
            ix1, iy1 = min(right, rx1), min(bottom, ry1)
            visible = np.s_[iy0 - top:iy1 - top, ix0 - left:ix1 - left]
            destination = np.s_[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0]
            contained = left >= rx0 and top >= ry0 and right <= rx1 and bottom <= ry1
            if contained:
                crop = output[destination]
            elif (
                base_full_image is not None
                and view_full_image is not None
                and cleaned_full_image is not None
            ):
                box = (left, top, right, bottom)
                face_base = WorkingImage(base_full_image.rgb[region].copy())
                crop = face_base.apply_8bit_edit(
                    view_full_image.crop(box), cleaned_full_image.crop(box),
                ).rgb
                del face_base
            else:
                crop = source[region].astype(np.float32) / 255.0
            if not contained and in_roi and gray_count:
                # A partial crop was rebuilt from pre-gray pixels. Preserve
                # earlier faces in its margin, just as the full-frame pass
                # reads the current composite before processing each face.
                crop[visible] = output[destination]
            if working_mask_by_face is not None and face_index in working_mask_by_face:
                working_mask = working_mask_by_face[face_index]
            else:
                crop_u8 = analysis_rgb8(crop)
                crop_parsing = None
                if face_index in parsed_by_face:
                    pbox, parsed_wide = parsed_by_face[face_index]
                    crop_parsing = _slice_face_parsing(parsed_wide, pbox, (left, top, right, bottom))
                working_mask = build_accessory_guards(
                    crop_u8, local_landmarks, raw_mask, face_parsing=crop_parsing,
                ).working_skin_mask
            if preset.adjustments.mask_corrections.skin:
                working_mask = corrected_face_skin(
                    working_mask, local_landmarks,
                    preset.adjustments.mask_corrections.skin, (full_w, full_h), origin,
                )
            working_mask = exclude_protect_mask(
                working_mask,
                preset.adjustments.mask_corrections.protect,
                (full_w, full_h),
                origin,
            )
            eff_strength = strength * strength_limit
            crop_normals = estimate_face_mesh_normals(
                local_landmarks, face.landmarks_z, crop.shape[:2]
            )
            reference = gray_reference_for_face(parse_img, gray_boxes, face_index)
            if capture_gray_canvas is not None and in_roi:
                gray_crops.append((gray_boxes[face_index], working_mask, eff_strength, crop_normals, reference))
            adjusted = apply_neutral_gray(
                crop, working_mask, eff_strength, reference=reference, normals=crop_normals,
                layer_cache=gray_layer_cache,
            )
            if adjusted is not crop:
                if preview_gray_maps is not None and in_roi:
                    tile = _preview_gray_map(crop, adjusted, strength, face.bounds, origin)
                    if tile:
                        preview_gray_maps[face_index] = tile
                if roi_bounds is not None and face_index in tone_ref_faces:
                    if tone_source is source:
                        tone_source = source.copy()
                    tone_source[region] = analysis_rgb8(adjusted)
                if in_roi:
                    output[destination] = adjusted[visible]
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
            per_face_neck_masks: dict[int, tuple[tuple[int, int, int, int], np.ndarray]] = {}
            for face_index, (pbox, parsed_wide) in parsed_by_face.items():
                if float(parsed_wide.neck.max()) > 0.15:
                    per_face_neck_masks[face_index] = (pbox, parsed_wide.neck)
            tone_count = match_body_skin_tones(
                output, tone_source, faces, [value * strength_limit for value in tone_strengths],
                self.engine.body_analyzer, self.clothing_segmenter,
                roi_bounds=roi_bounds,
                poses_override=bodies,
                body_skin_override=body_skin_override,
                per_face_neck_masks=per_face_neck_masks or None,
                protect_strokes=preset.adjustments.mask_corrections.protect,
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
        roi_bounds: tuple[int, int, int, int] | None = None,
        source_view: Image.Image | None = None,
        source_u8: RGBImage | None = None,
        gray_layer_cache: NeutralGrayCache | None = None,
        background_luma_override: float | None = None,
        face_crop_cache: dict[tuple[object, ...], CachedFaceCrop] | None = None,
        bodies: list[BodyPose] | None = None,
        body_skin_override: np.ndarray | None = None,
        body_result_override: BodyRetouchResult | None = None,
        subject_matte: NDArray[np.float32] | None = None,
        clothing_matte: NDArray[np.float32] | None = None,
        session_tone_targets: Sequence[SessionToneTarget] | None = None,
        capture_geometry_outputs: dict[str, Any] | None = None,
        capture_warped_subject: bool = True,
        research_adult_faces: frozenset[int] = frozenset(),
        perception_cache: dict[tuple[object, ...], Any] | None = None,
    ) -> tuple[WorkingImage, list[LayerPlan]]:
        view = source_view or image.to_image()
        if source_u8 is None:
            source = np.asarray(view if view.mode == "RGB" else view.convert("RGB"), dtype=np.uint8)
        else:
            if source_u8.shape != image.rgb.shape or source_u8.dtype != np.uint8 or view.size != image.size:
                raise ValueError("Cached RGB view must match the working image.")
            source = source_u8
        resolved_faces = faces if faces is not None else self.engine.restore_faces(source, face_summary)
        resolved_subject_matte = (
            subject_matte
            if subject_matte is not None
            else (self.subject_masker.matte(source) if _outer_flyaway_requested(preset) else None)
        )
        resolved_clothing_matte = (
            clothing_matte
            if clothing_matte is not None
            else (
                self.clothing_segmenter.matte(source).clothing
                if _clothing_matte_needed_for_retouch(preset)
                and self.clothing_segmenter.available
                else None
            )
        )
        use_skin_layers = _skin_layers_requested(preset)
        has_manual_liquify = bool(preset.adjustments.liquify_strokes)
        # Always run face/body/manual geometry warps in native float32 precision after skin layers
        # so 16-bit gradients never suffer 8-bit remap quantization or differential warp ghosting.
        defer_geometry = _geometry_requested(preset) or has_manual_liquify
        # If body geometry warps are active on a full image, compute full frame and slice ROI at the end.
        active_roi = None if _body_geometry_requested(preset) else roi_bounds
        # Run blemish/flyaway/special cleanup before float32 neutral-gray evening so
        # temporary blemishes never bleed into the low-frequency soft-light field, and
        # defer face/body geometry warps until after skin layers so masks stay aligned.
        result = self.engine.retouch(
            source,
            preset,
            face_summary,
            faces=resolved_faces,
            bodies=bodies,
            mask_preview=mask_preview,
            apply_geometry=not defer_geometry,
            roi_bounds=active_roi,
            background_luma_override=background_luma_override,
            face_crop_cache=face_crop_cache,
            body_result_override=body_result_override,
            subject_matte=resolved_subject_matte,
            clothing_matte=resolved_clothing_matte,
            session_tone_targets=session_tone_targets,
            research_adult_faces=research_adult_faces,
            perception_cache=perception_cache,
        )
        if active_roi is not None:
            rx0, ry0, rx1, ry1 = active_roi
            roi_working = WorkingImage(image.rgb[ry0:ry1, rx0:rx1].copy())
            composited = roi_working.apply_8bit_edit(
                view.crop(active_roi), result.image.crop(active_roi),
            )
        else:
            composited = image.apply_8bit_edit(view, result.image)
        skin_layers: list[LayerPlan] = []
        gray_start = len(capture_gray_canvas) if capture_gray_canvas is not None else 0
        gray_maps: dict[int, str] | None = (
            {} if capture_geometry_outputs is not None and preview_maps.get() is not None else None
        )
        if use_skin_layers:
            # A gray-only ROI reads cleaned pixels from the face crops below.
            # Body tone requires the entire cleaned view, including offscreen faces.
            need_cleaned_source = active_roi is None or preset.strengths.body_skin_tone or any(
                edit.overrides.body_skin_tone for edit in preset.face_edits
            )
            cleaned_source = np.asarray(result.image, dtype=np.uint8) if need_cleaned_source else source
            composited, skin_layers = self._skin_layers(
                composited,
                cleaned_source,
                resolved_faces,
                preset,
                capture_gray_canvas=capture_gray_canvas,
                roi_bounds=active_roi,
                base_full_image=image if active_roi is not None else None,
                view_full_image=view if active_roi is not None else None,
                cleaned_full_image=result.image if active_roi is not None else None,
                gray_layer_cache=gray_layer_cache if active_roi is not None else None,
                bodies=bodies,
                body_skin_override=body_skin_override,
                parsing_source=source,
                parsed_by_face=result.parsed_by_face,
                working_mask_by_face=result.working_mask_by_face,
                preview_gray_maps=gray_maps,
                demographics_by_face=result.demographics_by_face,
                reuse_composite=True,
            )
        layers = [result.layers[0], *result.layers[1:3], *skin_layers, *result.layers[3:]]
        if capture_geometry_outputs is not None:
            capture_geometry_outputs["parsed_by_face"] = result.parsed_by_face
            capture_geometry_outputs["whitening_curves"] = result.whitening_curves
            if gray_maps:
                capture_geometry_outputs["neutral_gray_maps"] = gray_maps
            capture_geometry_outputs["source_faces"] = resolved_faces
        if defer_geometry:
            displacement_capture: list[DisplacementPatch] = []
            if active_roi is not None:
                composited, face_op = self._apply_roi_face_geometry(
                    composited,
                    active_roi,
                    preset,
                    resolved_faces,
                    image,
                    view,
                    result.image,
                    bodies=bodies,
                    body_skin_override=body_skin_override,
                    parsed_by_face=result.parsed_by_face,
                    demographics_by_face=result.demographics_by_face,
                    displacement_out=displacement_capture if capture_geometry_outputs is not None else None,
                )
                if capture_geometry_outputs is not None and displacement_capture:
                    patch = displacement_capture[-1]
                    capture_geometry_outputs["displacement_patch"] = patch
                    capture_geometry_outputs["warped_faces"] = warp_analyzed_faces(resolved_faces, patch)
                reshaped_bodies = 0
                body_op = 0.0
            else:
                # Apply deferred face/body geometry directly in native float32 precision while reusing
                # original-pixel FaceParsing maps (eliminates 8-bit warp ghosting & redundant SegFormer pass).
                has_gray = capture_gray_canvas is not None and len(capture_gray_canvas) > gray_start
                need_patch = capture_geometry_outputs is not None or has_gray
                warped_rgb, reshaped_bodies, body_op, face_op = (
                    self.engine.apply_combined_geometry_array(
                        composited.rgb,
                        preset,
                        resolved_faces,
                        bodies=bodies,
                        roi_bounds=None,
                        image_origin=(0, 0),
                        full_size=composited.size,
                        parsed_by_face=result.parsed_by_face,
                        displacement_out=displacement_capture if need_patch else None,
                        demographics_by_face=result.demographics_by_face,
                    )
                )
                composited = WorkingImage(np.ascontiguousarray(warped_rgb))
                if has_gray and capture_gray_canvas is not None and displacement_capture:
                    # Automatic corrections are calculated on unwarped skin.
                    # Manual dodge and burn is painted in final coordinates below.
                    gray = capture_gray_canvas[gray_start]
                    warped_gray = warp_mask_by_displacement(gray[..., 0], displacement_capture[-1])
                    gray[:] = warped_gray[..., None]
                    del warped_gray
                if capture_geometry_outputs is not None and displacement_capture:
                    patch = displacement_capture[-1]
                    capture_geometry_outputs["displacement_patch"] = patch
                    capture_geometry_outputs["warped_faces"] = warp_analyzed_faces(resolved_faces, patch)
                    if (
                        capture_warped_subject and resolved_subject_matte is not None
                        and resolved_subject_matte.shape == composited.rgb.shape[:2]
                    ):
                        capture_geometry_outputs["warped_subject_matte"] = warp_mask_by_displacement(
                            resolved_subject_matte, patch
                        )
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
                elif layer.kind == "face_reshape" and layer.name == "Opt-in Facial Geometry":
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
        if roi_bounds is not None and active_roi is None:
            rx0, ry0, rx1, ry1 = roi_bounds
            composited = WorkingImage(np.ascontiguousarray(composited.rgb[ry0:ry1, rx0:rx1]))
        if preset.adjustments.dodge_burn_strokes:
            db_origin = (roi_bounds[0], roi_bounds[1]) if roi_bounds is not None else (0, 0)
            db_rgb, manual_offset = apply_manual_dodge_burn(
                composited.rgb,
                preset.adjustments.dodge_burn_strokes,
                full_size=image.size,
                origin=db_origin,
            )
            if manual_offset is not None:
                composited = WorkingImage(db_rgb)
                if capture_gray_canvas is not None and roi_bounds is None:
                    existing_gray = capture_gray_canvas[gray_start] if len(capture_gray_canvas) > gray_start else None
                    merged_gray = merge_manual_offset_into_psd_gray(existing_gray, manual_offset)
                    if existing_gray is not None:
                        capture_gray_canvas[gray_start] = merged_gray
                    else:
                        capture_gray_canvas.append(merged_gray)
                layers = [
                    *layers,
                    LayerPlan(
                        name="Manual Neutral Gray Dodge & Burn",
                        kind="dodge_burn",
                        blend_mode="Soft Light",
                        opacity=1.0,
                        visible=True,
                        notes=(
                            f"{len(preset.adjustments.dodge_burn_strokes)} manual soft-light "
                            "dodge/burn strokes composited at native pixel precision"
                        ),
                    ),
                ]
        return composited, layers

    def _apply_roi_face_geometry(
        self,
        composited_roi: WorkingImage,
        roi_bounds: tuple[int, int, int, int],
        preset: PresetConfig,
        faces: list[AnalyzedFace],
        base_full: WorkingImage,
        view_full: Image.Image,
        cleaned_full: Image.Image,
        *,
        bodies: list[BodyPose] | None = None,
        body_skin_override: np.ndarray | None = None,
        parsed_by_face: dict[int, tuple[tuple[int, int, int, int], Any]] | None = None,
        demographics_by_face: dict[int, Any] | None = None,
        displacement_out: list[DisplacementPatch] | None = None,
    ) -> tuple[WorkingImage, float]:
        """Apply bounded face geometry warps & manual liquify in a single float32 remap."""
        rx0, ry0, rx1, ry1 = roi_bounds
        overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
        cleaned_arr = np.asarray(cleaned_full, dtype=np.uint8)
        use_skin_layers = _skin_layers_requested(preset)

        cross_faces: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
        if not preset.child_safe:
            for face_index, face in enumerate(faces):
                local_overrides = overrides.get(face_index)
                strengths = preset.strengths
                explicit_keys: set[str] = set()
                role_override = None
                if local_overrides is not None:
                    vals = local_overrides.strength_updates()
                    role_override = local_overrides.subject_role_override
                    explicit_keys = set(vals.keys())
                    if vals:
                        strengths = strengths.model_copy(update=vals)
                if demographics_by_face is not None and face_index in demographics_by_face:
                    eff_for_adapt = (
                        strengths
                        if strengths.auto_subject_adaptation
                        else strengths.model_copy(update={"auto_subject_adaptation": True})
                    )
                    strengths = adapt_strengths_for_demographics(
                        eff_for_adapt,
                        demographics_by_face[face_index],
                        explicit_override_keys=explicit_keys,
                    )
                elif role_override is not None and role_override != "auto":
                    demo = FaceDemographics(
                        age_group="child"
                        if role_override == "child"
                        else ("senior" if role_override == "senior" else "adult"),
                        gender_hint="male"
                        if role_override == "male"
                        else ("female" if role_override == "female" else "neutral"),
                        source="manual-override",
                    )
                    strengths = adapt_strengths_for_demographics(
                        strengths.model_copy(update={"auto_subject_adaptation": True}),
                        demo,
                        explicit_override_keys=explicit_keys,
                    )
                if not strengths.allow_face_reshape:
                    continue
                if face_geometry_strength(strengths) <= 0:
                    continue
                cx0, cy0, cx1, cy1 = face_geometry_bounds(face, cleaned_arr.shape)
                if cx1 <= cx0 or cy1 <= cy0 or not _boxes_overlap((cx0, cy0, cx1, cy1), roi_bounds):
                    continue
                if cx0 >= rx0 and cy0 >= ry0 and cx1 <= rx1 and cy1 <= ry1:
                    continue
                box = (cx0, cy0, cx1, cy1)
                face_f = WorkingImage(base_full.rgb[cy0:cy1, cx0:cx1].copy()).apply_8bit_edit(
                    view_full.crop(box), cleaned_full.crop(box),
                )
                if use_skin_layers:
                    face_f, _ = self._skin_layers(
                        face_f,
                        cleaned_arr,
                        faces,
                        preset,
                        roi_bounds=box,
                        base_full_image=base_full,
                        view_full_image=view_full,
                        cleaned_full_image=cleaned_full,
                        bodies=bodies,
                        body_skin_override=body_skin_override,
                        parsing_source=np.asarray(view_full, dtype=np.uint8),
                        parsed_by_face=parsed_by_face,
                        demographics_by_face=demographics_by_face,
                        reuse_composite=True,
                    )
                cross_faces.append((box, face_f.rgb))

        if cross_faces:
            ex0 = min(rx0, *(b[0] for b, _ in cross_faces))
            ey0 = min(ry0, *(b[1] for b, _ in cross_faces))
            ex1 = max(rx1, *(b[2] for b, _ in cross_faces))
            ey1 = max(ry1, *(b[3] for b, _ in cross_faces))
            ext_box = (ex0, ey0, ex1, ey1)
            ext_buf = base_full.rgb[ey0:ey1, ex0:ex1].copy()
            for (cx0, cy0, cx1, cy1), face_rgb in cross_faces:
                ext_buf[cy0 - ey0:cy1 - ey0, cx0 - ex0:cx1 - ex0] = face_rgb
            ext_buf[ry0 - ey0:ry1 - ey0, rx0 - ex0:rx1 - ex0] = composited_roi.rgb
            warped_ext, _, _, face_op = self.engine.apply_combined_geometry_array(
                ext_buf,
                preset,
                faces,
                bodies=bodies,
                roi_bounds=ext_box,
                image_origin=(ex0, ey0),
                full_size=base_full.size,
                parsed_by_face=parsed_by_face,
                displacement_out=displacement_out,
                demographics_by_face=demographics_by_face,
            )
            return WorkingImage(
                np.ascontiguousarray(warped_ext[ry0 - ey0:ry1 - ey0, rx0 - ex0:rx1 - ex0]),
            ), face_op

        warped_roi, _, _, face_op = self.engine.apply_combined_geometry_array(
            composited_roi.rgb,
            preset,
            faces,
            bodies=bodies,
            roi_bounds=roi_bounds,
            image_origin=(rx0, ry0),
            full_size=base_full.size,
            parsed_by_face=parsed_by_face,
            displacement_out=displacement_out,
            demographics_by_face=demographics_by_face,
        )
        return WorkingImage(np.ascontiguousarray(warped_roi)), face_op

    def color_grade_precision(
        self,
        image: WorkingImage,
        preset: PresetConfig,
        *,
        subject_matte: NDArray[np.float32] | None = None,
        skin_matte: NDArray[np.float32] | None = None,
        shadow_references: Sequence[FaceShadowReference] = (),
    ) -> WorkingImage:
        if preset.look == "vivid":
            matte = (
                subject_matte
                if (subject_matte is not None and subject_matte.shape == image.rgb.shape[:2])
                else self.subject_masker.matte(analysis_rgb8(image.rgb))
            )
            return WorkingImage(apply_vivid_grade_float(image.rgb, matte))
        strengths = preset.strengths
        if (
            strengths.shadow_lift <= 0
            and strengths.highlight_recovery <= 0
            and strengths.warmth_shift == 0
        ):
            return WorkingImage(image.rgb.copy())

        # build_grade_skin_matte decides whether the full frame has usable skin.
        # A crop of that matte can contain only clothing or a faint feathered edge.
        # Rechecking its maximum here would apply a subject-wide grade on zoom.
        src = image.rgb
        arr = src.copy()
        if skin_matte is not None and skin_matte.shape != src.shape[:2]:
            skin_matte = None
        if subject_matte is not None and subject_matte.shape != src.shape[:2]:
            subject_matte = None

        def _blend_masked(target: NDArray[np.float32], base_arr: NDArray[np.float32], mask: NDArray[np.float32]) -> None:
            alpha = np.clip(mask, np.float32(0.0), np.float32(1.0))[..., None]
            target[:] = base_arr * (np.float32(1.0) - alpha) + target * alpha

        # Keep temporary arrays bounded on camera originals. Shadows use the
        # subject, while the later warmth/highlight pass uses just visible skin.
        rows = 192
        height, width = src.shape[:2]

        if strengths.shadow_lift > 0:
            shadow_mask = subject_matte if subject_matte is not None else skin_matte
            for y in range(0, height, rows):
                strip = arr[y:y + rows]
                luma = display_luma(strip)
                # Black protection uses the pixel itself, even on brightly lit faces.
                shadow_bell = smoothstep(luma, 0.025, 0.16)
                if shadow_references:
                    guide_shadow_response(luma, shadow_references, y)
                shadow_bell *= np.float32(1.0) - smoothstep(luma, 0.34, 0.70)
                shadow_bell *= np.float32(strengths.shadow_lift * 0.14)
                strip += shadow_bell[..., None]
                if skin_matte is not None and shadow_mask is not None:
                    _blend_masked(strip, src[y:y + rows], shadow_mask[y:y + rows])

        hl_lut = None
        if strengths.highlight_recovery > 0 and skin_matte is None:
            # 512-point (2 KB L1-resident) exact 1D LUT avoids allocating full-frame smoothstep temporaries.
            lut_x = np.linspace(0.0, 1.0, 512, dtype=np.float32)
            over = np.maximum(np.float32(0.0), lut_x - np.float32(0.68))
            roll = smoothstep(lut_x, 0.68, 0.96)
            hl_lut = (lut_x - over * roll * np.float32(strengths.highlight_recovery * 0.38)).astype(np.float32)
        warmth = strengths.warmth_shift
        if strengths.highlight_recovery > 0 or warmth != 0:
            left, top, w, h = 0, 0, width, height
            if skin_matte is not None:
                # Include every nonzero feather weight. No ROI-local threshold.
                left, top, w, h = cv2.boundingRect((skin_matte != 0).view(np.uint8))
            for y in range(top, top + h, rows):
                box = np.s_[y:min(y + rows, top + h), left:left + w]
                strip = arr[box]
                before = strip.copy() if skin_matte is not None and strengths.shadow_lift > 0 else src[box]
                if hl_lut is not None:
                    pos = np.clip(strip * np.float32(511.0), np.float32(0.0), np.float32(511.0))
                    fl = np.minimum(np.floor(pos), np.float32(510.0))
                    frac = pos - fl
                    idx = fl.astype(np.int32)
                    base = hl_lut[idx]
                    strip[:] = base + (hl_lut[idx + 1] - base) * frac
                if warmth != 0:
                    strip[:, :, 0] += np.float32(warmth * 0.06)
                    strip[:, :, 1] += np.float32(warmth * 0.015)
                    strip[:, :, 2] -= np.float32(warmth * 0.05)
                if skin_matte is not None:
                    if strengths.highlight_recovery > 0:
                        recover_skin_highlights(strip, strengths.highlight_recovery)
                    _blend_masked(strip, before, skin_matte[box])
        if skin_matte is None and subject_matte is not None:
            # No detected skin: constrain the combined grade to the subject once.
            for y in range(0, height, rows):
                _blend_masked(arr[y:y + rows], src[y:y + rows], subject_matte[y:y + rows])
        return WorkingImage(arr)

    async def color_grade(
        self,
        image: Image.Image,
        preset: PresetConfig,
    ) -> Image.Image:
        rgb = image.convert("RGB")
        pixels = np.asarray(rgb, dtype=np.uint8)
        if preset.look == "vivid":
            return Image.fromarray(apply_vivid_grade(pixels, self.subject_masker.matte(pixels)))

        strengths = preset.strengths
        if (
            strengths.shadow_lift <= 0
            and strengths.highlight_recovery <= 0
            and strengths.warmth_shift == 0
        ):
            return rgb

        src = pixels.astype(np.float32) / 255.0
        arr = src.copy()

        if strengths.shadow_lift > 0:
            luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
            shadow_bell = (
                smoothstep(luma, 0.025, 0.16) * (1.0 - smoothstep(luma, 0.34, 0.70))
            )[..., None]
            arr = arr + shadow_bell * (strengths.shadow_lift * 0.14)

        if strengths.highlight_recovery > 0:
            over = np.maximum(0.0, arr - 0.68)
            roll = smoothstep(arr, 0.68, 0.96)
            arr = arr - over * roll * (strengths.highlight_recovery * 0.38)

        if strengths.warmth_shift != 0:
            warmth = strengths.warmth_shift
            arr[:, :, 0] = arr[:, :, 0] + warmth * 0.06
            arr[:, :, 1] = arr[:, :, 1] + warmth * 0.015
            arr[:, :, 2] = arr[:, :, 2] - warmth * 0.05

        matte = self.subject_masker.matte(pixels)
        if matte.shape == arr.shape[:2]:
            alpha = np.clip(matte, 0.0, 1.0)[..., None]
            arr = src * (1.0 - alpha) + arr * alpha

        clipped = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(clipped, mode="RGB")
