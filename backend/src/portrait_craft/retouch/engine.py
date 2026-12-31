"""Staged local portrait retouching engine with child-safe defaults."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps, HeavyAIVisionSuite

from portrait_craft.ai_runtime.cache import cached_preview_filter, preview_maps
from portrait_craft.core.edit_settings import BrushStroke, PortraitMask
from portrait_craft.core.models import (
    FaceDetectionSummary,
    LayerPlan,
    PresetConfig,
    RetouchStrengths,
    SessionToneTarget,
)
from portrait_craft.core.preview_cancel import check_preview_cancelled

try:
    from portrait_craft.retouch.beautygrpo import (
        BeautyGuide,
        fuse_generative_portrait_guide,
        repair_residual_blemishes,
    )
except ModuleNotFoundError:
    BeautyGuide = Any  # type: ignore[misc, assignment]
    fuse_generative_portrait_guide = None  # type: ignore[assignment]
    repair_residual_blemishes = None  # type: ignore[assignment]
from portrait_craft.retouch.body import (
    BodyRetouchResult,
    apply_body_retouch,
    body_geometry_strength,
    body_processing_requested,
    build_body_geometry_warp,
    render_background_locked_warp,
)
from portrait_craft.retouch.brush import correct_mask, render_protect_mask, restore_protected_pixels
from portrait_craft.retouch.clothing import apply_clothing_dewrinkle, apply_clothing_lint_removal
from portrait_craft.retouch.commercial_specials import (
    refine_chin_and_neck,
    remove_eyeglass_glare,
)
from portrait_craft.retouch.demographics import (
    FaceDemographics,
    VisionSuiteFaceAttributeClassifier,
    adapt_strengths_for_demographics,
    estimate_face_demographics,
)
from portrait_craft.retouch.face import (
    FACE_OVAL,
    AnalyzedFace,
    FaceAnalyzer,
    Landmarks,
    Mask,
    MediaPipeFaceAnalyzer,
    RGBImage,
)
from portrait_craft.retouch.facial_details import (
    enhance_catchlights,
    remove_flyaways,
    remove_outer_flyaways,
    whiten_teeth,
)
from portrait_craft.retouch.features import apply_facial_features
from portrait_craft.retouch.geometry import (
    accumulate_face_reshape_displacement,
    face_geometry_strength,
)
from portrait_craft.retouch.hair import refine_hair
from portrait_craft.retouch.identity import apply_session_tone_consistency
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter
from portrait_craft.retouch.lighting import apply_local_lighting, estimate_background_luma
from portrait_craft.retouch.liquify import (
    DisplacementPatch,
    apply_displacement_single_remap,
    build_manual_liquify_displacement,
    compose_inverse_displacements,
    warp_mask_by_displacement,
)
from portrait_craft.retouch.look import apply_vivid_face_light, vivid_skin_mask
from portrait_craft.retouch.makeup import apply_manual_makeup
from portrait_craft.retouch.oral_and_eyes import refine_oral_details, remove_eye_redness
from portrait_craft.retouch.portrait_light import FaceLighting, meter_portrait_light
from portrait_craft.retouch.portrait_specials import (
    limit_skin_shadow_artifacts,
    reduce_eye_bags,
    remove_facial_shine,
    soften_nasolabial_folds,
)
from portrait_craft.retouch.pose import (
    BodyAnalyzer,
    BodyPose,
    MediaPipeBodyAnalyzer,
    associate_bodies_to_faces,
    body_tone_reference_faces,
    normalized_body_landmarks,
)
from portrait_craft.retouch.skin import remove_blemishes, smooth_skin
from portrait_craft.retouch.skin_sculpt import build_accessory_guards, effective_face_width
from portrait_craft.retouch.skin_spots import repair_skin_spots
from portrait_craft.retouch.skin_tone import (
    apply_adaptive_skin_tone,
    detect_makeup_and_contour_mask,
    sample_whitening_curve,
)
from portrait_craft.retouch.tonal_math import rgb_to_lab

_DEFAULT_REPAIR_RESIDUAL_BLEMISHES = repair_residual_blemishes


@dataclass(frozen=True, slots=True)
class WhiteningCurve:
    offsets: tuple[tuple[float, float, float], ...]
    group_lift: tuple[float, float, float] | None = None


def _preview_whitening_curve(
    source: RGBImage,
    crop: RGBImage,
    tone_mask: Mask,
    mask: Mask,
    eyeshadow: NDArray[np.float32],
    makeup: NDArray[np.float32],
    face_width: float,
    group_target_l: float | None,
    child_safe: bool,
) -> WhiteningCurve | None:
    if preview_maps.get() is None:
        return None
    # Sample contiguous patches with a halo. Downscaling smooths away
    # pores, while isolated nearest samples create false creases at edges.
    h, w = crop.shape[:2]
    step = max(1, (max(h, w) + 159) // 160)
    x, y, width, height = cv2.boundingRect(mask)

    def axis(start: int, span: int, limit: int) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
        if span <= 192:
            left = max(0, min(start + span // 2 - 96, limit - 192))
            index = np.arange(left, min(limit, left + 192), dtype=np.intp)
            return index, np.ones(len(index), dtype=bool)
        centers = start + np.array([1, 3, 5]) * span // 6
        offsets = np.arange(-32, 32)
        index = (centers[:, None] + offsets).ravel().astype(np.intp)
        return index, np.tile(np.abs(offsets) < 20, 3)

    try:
        xs, x_valid = axis(x, width, w)
        ys, y_valid = axis(y, height, h)

        def sample(arr: NDArray[Any]) -> NDArray[Any]:
            return arr[ys[:, None], xs]

        valid_skin = sample(mask)
        valid_skin[~(y_valid[:, None] & x_valid)] = 0
        curve = cached_preview_filter(
            sample_whitening_curve,
            sample(source), sample(crop), sample(tone_mask), valid_skin, sample(eyeshadow), sample(makeup),
            # Face-wide statistics remain independent of the patch locations.
            crop[::step, ::step], tone_mask[::step, ::step],
            face_width=min(384.0, face_width), group_target_l=group_target_l,
            child_safe=child_safe,
        )
    except (MemoryError, cv2.error):
        # Optional live hints must never block a full precision render.
        return None
    points = tuple((round(float(r), 3), round(float(g), 3), round(float(b), 3)) for r, g, b in curve)
    return WhiteningCurve(points[:4], points[4] if len(points) == 5 else None)


@dataclass(slots=True)
class CachedFaceCrop:
    image: RGBImage
    working_mask: Mask
    parsing: tuple[tuple[int, int, int, int], FaceParsingMaps] | None
    blemishes: int
    flyaways: int
    teeth: int
    catchlights: int
    whitening_curve: WhiteningCurve | None = None


@dataclass(slots=True)
class _CachedSkinRepair:
    signature: tuple[object, ...]
    skin_source: RGBImage
    repaired: RGBImage
    mark_guard: Mask | None
    blemishes: int
    flyaways: int


@dataclass(slots=True)
class EngineResult:
    image: Image.Image
    layers: list[LayerPlan]
    blemish_candidates: int
    parsed_by_face: dict[int, tuple[tuple[int, int, int, int], FaceParsingMaps]] = field(
        default_factory=dict
    )
    working_mask_by_face: dict[int, Mask] = field(default_factory=dict)
    whitening_curves: dict[int, WhiteningCurve] = field(default_factory=dict)
    demographics_by_face: dict[int, FaceDemographics] = field(default_factory=dict)


MaskPreview = tuple[PortraitMask, Mask]


def face_crop_bounds(face: AnalyzedFace, image_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Expanded face crop covering full forehead up to hairline and visible ears."""
    x0, y0, x1, y1 = face.bounds
    fw = x1 - x0
    fh = y1 - y0
    pad_x = round(fw * 0.22)
    pad_top = round(fh * 0.30)
    pad_bottom = round(fh * 0.16)
    return (
        max(0, x0 - pad_x), max(0, y0 - pad_top),
        min(image_shape[1], x1 + pad_x), min(image_shape[0], y1 + pad_bottom),
    )


def face_geometry_bounds(face: AnalyzedFace, image_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Expanded crop box ensuring wide smooth outer contour & head-tilt falloff never clips."""
    x0, y0, x1, y1 = face.bounds
    pad_x = round((x1 - x0) * 0.44) + 4
    pad_y = round((y1 - y0) * 0.42) + 4
    return (
        max(0, x0 - pad_x), max(0, y0 - pad_y),
        min(image_shape[1], x1 + pad_x), min(image_shape[0], y1 + pad_y),
    )


def corrected_face_skin(
    mask: Mask,
    landmarks: Landmarks,
    corrections: list[BrushStroke],
    source_size: tuple[int, int],
    origin: tuple[int, int],
) -> Mask:
    """Apply the workbench skin brush within the original face oval."""
    if not corrections:
        return mask
    oval = np.zeros_like(mask)
    cv2.fillPoly(oval, [np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)], 255)
    corrected = correct_mask(mask, corrections, source_size, origin)
    return np.minimum(corrected, np.maximum(mask, oval))


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


_SharedCrop = tuple[tuple[slice, slice], RGBImage]


def _shared_face_inputs(
    image: RGBImage,
    bounds: list[tuple[int, int, int, int]],
    *,
    copy_pixels: bool,
) -> list[list[_SharedCrop]]:
    """Share one pre-retouch sample of each overlap, even in a tightly packed group."""
    shared: list[list[_SharedCrop]] = [[] for _ in bounds]
    if len(bounds) < 2:
        return shared
    # Split only at crop edges. The first face in each tile already reads clean
    # pixels. Later faces reuse the same tile and keep earlier edits in the margin.
    edges = sorted({x for left, _, right, _ in bounds for x in (left, right)})
    for x0, x1 in pairwise(edges):
        active = [i for i, (left, _, right, _) in enumerate(bounds) if left <= x0 and x1 <= right]
        if len(active) < 2:
            continue
        rows = sorted({y for i in active for y in (bounds[i][1], bounds[i][3])})
        for y0, y1 in pairwise(rows):
            owners = [i for i in active if bounds[i][1] <= y0 and y1 <= bounds[i][3]]
            if len(owners) < 2:
                continue
            pixels = image[y0:y1, x0:x1]
            if copy_pixels:
                pixels = pixels.copy()
            for index in owners[1:]:
                left, top, _, _ = bounds[index]
                area = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
                shared[index].append((area, pixels))
    return shared


def _skin_repair_key(
    s: RetouchStrengths, preset: PresetConfig, role_override: str | None,
) -> tuple[object, ...]:
    """Inputs through smooth_skin, before adaptive tone, lighting and makeup."""
    details = preset.adjustments.facial_details
    corr = preset.adjustments.mask_corrections
    return (
        preset.look,
        preset.child_safe,
        role_override,
        s.auto_subject_adaptation,
        s.eyeglass_glare_removal,
        s.blemish_removal,
        s.freckle_reduction,
        s.mole_removal,
        s.shine_removal,
        s.eye_bag_removal,
        s.fine_wrinkle_removal,
        s.nasolabial_fold,
        s.smile_line_sculpt,
        s.skin_smoothing,
        s.preserve_texture,
        details.flyaway_removal.enabled,
        details.flyaway_removal.strength,
        corr.model_dump_json(),
    )


def _face_cache_key(
    face_index: int,
    strengths: RetouchStrengths,
    face_light_strength: float,
    preset: PresetConfig,
    use_detail_teeth: bool,
    background_luma: float,
    session_target: SessionToneTarget | None = None,
    group_target_l: float | None = None,
    dodge_burn_strength: float = 0.0,
    role_override: str | None = None,
    portrait_fill: float = 0.0,
) -> tuple[object, ...]:
    s = strengths
    details = preset.adjustments.facial_details
    target_sig = (
        (
            round(session_target.target_l_med, 2),
            round(session_target.target_a_med, 2),
            round(session_target.target_b_med, 2),
            round(session_target.strength, 3),
        )
        if session_target is not None
        else None
    )
    return (
        face_index,
        _skin_repair_key(s, preset, role_override),
        round(face_light_strength, 4),
        round(dodge_burn_strength, 4),
        round(background_luma, 4),
        use_detail_teeth,
        target_sig,
        round(group_target_l, 2) if group_target_l is not None else None,
        round(portrait_fill, 4),
        s.skin_whitening,
        s.skin_tone_unify,
        s.double_chin_removal,
        s.neck_wrinkle_removal,
        s.under_eye_cleanup,
        s.dodge_burn,
        s.warmth_shift if preset.look == "vivid" else None,
        s.shadow_lift,
        s.eye_white,
        s.eye_redness_removal,
        s.teeth_whitening,
        s.teeth_neatness,
        s.gummy_smile_reduce,
        s.lip_color,
        s.lip_wrinkle_smooth,
        s.eyebrow_detail,
        s.eye_size,
        s.nose_width,
        s.mouth_width,
        s.jaw_slim,
        s.cheekbone_slim,
        s.smooth_face_contour,
        s.chin_length,
        s.face_scale,
        s.smile_lift,
        s.hairline_height,
        s.hair_part_fill,
        s.hairline_fluff_fill,
        s.hair_shine,
        s.white_hair_darken,
        s.hair_root_touchup,
        s.hair_volume,
        s.eye_distance,
        s.eye_symmetry,
        s.brow_symmetry,
        s.head_tilt_correct,
        s.lipstick,
        s.lipstick_shade,
        s.lipstick_finish,
        s.blush,
        s.blush_shade,
        s.eyeshadow,
        s.aegyo_sal,
        s.contour,
        s.eyebrow_fill,
        s.iris_clarity,
        s.contact_lens_tint,
        s.contact_lens_shade,
        s.dewy_skin_highlight,
        s.allow_face_reshape,
        s.underarm_cleanup,
        s.hand_beautify,
        s.clothing_dewrinkle,
        s.clothing_lint_removal,
        details.outer_flyaway_removal.enabled,
        details.outer_flyaway_removal.strength,
        details.teeth_whitening.enabled,
        details.teeth_whitening.strength,
        details.catchlight.enabled,
        details.catchlight.strength,
        details.catchlight_style,
    )


def _slice_face_parsing(
    parsed: FaceParsingMaps,
    parse_box: tuple[int, int, int, int],
    crop_box: tuple[int, int, int, int],
) -> FaceParsingMaps | None:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

    px0, py0, px1, py1 = parse_box
    cx0, cy0, cx1, cy1 = crop_box
    ch, cw = cy1 - cy0, cx1 - cx0
    if ch <= 0 or cw <= 0:
        return None
    ix0, iy0 = max(px0, cx0), max(py0, cy0)
    ix1, iy1 = min(px1, cx1), min(py1, cy1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None

    def _align(arr: NDArray[Any], *, is_u8: bool = False) -> NDArray[Any]:
        out = np.zeros((ch, cw), dtype=np.uint8 if is_u8 else np.float32)
        out[iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0] = arr[
            iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0
        ]
        return out

    return FaceParsingMaps(
        classes_19=_align(parsed.classes_19, is_u8=True),
        skin=_align(parsed.skin),
        eyeglass_region=_align(parsed.eyeglass_region),
        eyeglass_frame=_align(parsed.eyeglass_frame),
        hair=_align(parsed.hair),
        makeup_protect=_align(parsed.makeup_protect),
        lips_and_brows=_align(parsed.lips_and_brows),
        earrings=_align(parsed.earrings),
        neck=_align(parsed.neck),
        neck_jewelry=_align(parsed.neck_jewelry),
        clothing=_align(parsed.clothing),
        hat=_align(parsed.hat),
        model_id=parsed.model_id,
        eyes=_align(parsed.eyes) if parsed.eyes is not None else None,
        ears=_align(parsed.ears) if parsed.ears is not None else None,
        lips=_align(parsed.lips) if parsed.lips is not None else None,
        eyebrows=_align(parsed.eyebrows) if parsed.eyebrows is not None else None,
    )


class LocalRetouchEngine:
    """Runs all portrait understanding and retouching stages on local CPU/GPU resources."""

    def __init__(
        self,
        face_analyzer: FaceAnalyzer | None = None,
        body_analyzer: BodyAnalyzer | None = None,
        inpainter: OptionalOnnxLamaInpainter | None = None,
        vision_suite: HeavyAIVisionSuite | None = None,
        beautygrpo_guide: BeautyGuide | None = None,
    ) -> None:
        self.face_analyzer = face_analyzer or MediaPipeFaceAnalyzer(vision_suite=vision_suite)
        self.body_analyzer = body_analyzer or MediaPipeBodyAnalyzer(vision_suite=vision_suite)
        self.inpainter = inpainter
        self.vision_suite = vision_suite
        self.beautygrpo_guide = beautygrpo_guide
        self.attribute_classifier = (
            VisionSuiteFaceAttributeClassifier(vision_suite) if vision_suite is not None else None
        )

    def analyze(self, image: RGBImage) -> list[AnalyzedFace]:
        return sorted(
            self.face_analyzer.analyze(image),
            key=lambda face: (face.bounds[0] + face.bounds[2]) / 2,
        )

    def restore_faces(
        self, image: RGBImage, summary: FaceDetectionSummary,
    ) -> list[AnalyzedFace]:
        if summary.faces_detected == 0:
            return []
        if summary.landmark_points:
            faces = self.face_analyzer.from_landmarks(image, summary.landmark_points)
            return sorted(faces, key=lambda face: (face.bounds[0] + face.bounds[2]) / 2)
        return self.analyze(image)

    def analyze_bodies(self, image: RGBImage) -> list[BodyPose]:
        return sorted(self.body_analyzer.analyze(image), key=lambda body: body.center_x)

    def summarize(
        self,
        faces: list[AnalyzedFace],
        image_shape: tuple[int, ...],
        *,
        provider: str,
        bodies: list[BodyPose] | None = None,
    ) -> FaceDetectionSummary:
        height, width = image_shape[:2]
        faces = sorted(faces, key=lambda face: (face.bounds[0] + face.bounds[2]) / 2)
        bodies = sorted(bodies or [], key=lambda body: body.center_x)
        associations = associate_bodies_to_faces(bodies, faces)
        regions: list[dict[str, int]] = []
        landmark_points: list[list[list[float]]] = []
        for face in sorted(faces, key=lambda item: (item.bounds[0] + item.bounds[2]) / 2):
            x0, y0, x1, y1 = face.bounds
            regions.append(
                {
                    "x": x0,
                    "y": y0,
                    "width": max(1, x1 - x0),
                    "height": max(1, y1 - y0),
                }
            )
            normalized = face.landmarks / np.array([width - 1, height - 1], dtype=np.float32)
            landmark_points.append(normalized.tolist())
        notes = (
            f"{self.face_analyzer.name}; local-only; precise skin masks exclude "
            "eyes, eyebrows, lips, and hairline"
            if faces
            else f"{self.face_analyzer.name}; no face detected; local retouch stages skipped"
        )
        return FaceDetectionSummary(
            faces_detected=len(faces),
            subject_regions=regions,
            provider=provider,
            notes=(
                notes
                + f"; {len(bodies)} body poses; "
                + (self.body_analyzer.name if bodies else "no reliable body pose")
            ),
            landmark_points=landmark_points,
            bodies_detected=len(bodies),
            body_face_indices=[associations.get(index) for index in range(len(bodies))],
            body_landmark_points=normalized_body_landmarks(bodies, image_shape),
        )

    def retouch(
        self,
        image: Image.Image | RGBImage,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        faces: list[AnalyzedFace] | None = None,
        bodies: list[BodyPose] | None = None,
        mask_preview: MaskPreview | None = None,
        apply_geometry: bool = True,
        roi_bounds: tuple[int, int, int, int] | None = None,
        background_luma_override: float | None = None,
        face_crop_cache: dict[tuple[object, ...], CachedFaceCrop] | None = None,
        body_result_override: BodyRetouchResult | None = None,
        subject_matte: NDArray[np.float32] | None = None,
        clothing_matte: NDArray[np.float32] | None = None,
        session_tone_targets: Sequence[SessionToneTarget] | None = None,
        research_adult_faces: frozenset[int] = frozenset(),
        perception_cache: dict[tuple[object, ...], Any] | None = None,
    ) -> EngineResult:
        # Precision rendering already has a read-only RGB view. Avoid another
        # full image conversion when only a native-resolution crop is wanted.
        source = np.asarray(image.convert("RGB"), dtype=np.uint8) if isinstance(image, Image.Image) else image
        if source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
            raise ValueError("Retouching requires an H x W x 3 uint8 RGB image.")
        if faces is None:
            faces = self.restore_faces(source, face_summary)

        output = source.copy()
        vivid = preset.look == "vivid"
        overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
        faces = sorted(faces, key=lambda face: (face.bounds[0] + face.bounds[2]) / 2)
        local_strengths = [
            preset.strengths.model_copy(update=local.strength_updates())
            for local in overrides.values()
        ]
        body_requested = body_processing_requested(preset.strengths) or any(
            body_processing_requested(strengths) for strengths in local_strengths
        )
        clothing_dewrinkle_requested = preset.strengths.clothing_dewrinkle > 0 or any(
            strengths.clothing_dewrinkle > 0 for strengths in local_strengths
        )
        body_geom_requested = (
            apply_geometry
            and not preset.child_safe
            and any(
                s.allow_body_reshape and body_geometry_strength(s) > 0
                for s in [preset.strengths, *local_strengths]
            )
        )
        body_result = BodyRetouchResult(output)
        resolved_bodies: list[BodyPose] | None = bodies
        associations: dict[int, int] = {}
        human_maps: Any = None
        human_maps_queried = False
        demographics_by_face: dict[int, FaceDemographics] = {}
        needs_demographics = preset.strengths.auto_subject_adaptation or any(
            edit.overrides.subject_role_override is not None and edit.overrides.subject_role_override != "auto"
            for edit in preset.face_edits
        )
        if needs_demographics and faces:
            for face_index, face in enumerate(faces):
                local_ov = overrides.get(face_index)
                role_override = local_ov.subject_role_override if local_ov is not None else None
                if preset.strengths.auto_subject_adaptation or (
                    role_override is not None and role_override != "auto"
                ):
                    demo_key = ("demo", face_index, role_override)
                    if perception_cache is not None and demo_key in perception_cache:
                        face_demo = perception_cache[demo_key]
                    else:
                        face_demo = estimate_face_demographics(
                            source,
                            face,
                            classifier=self.attribute_classifier,
                            role_override=role_override,
                        )
                        if perception_cache is not None:
                            perception_cache[demo_key] = face_demo
                    demographics_by_face[face_index] = face_demo
        if body_result_override is not None:
            body_result = body_result_override
            output = body_result.image.copy()
        elif body_requested:
            resolved_bodies = self.analyze_bodies(source) if resolved_bodies is None else sorted(
                resolved_bodies,
                key=lambda body: body.center_x,
            )
            associations = associate_bodies_to_faces(resolved_bodies, faces)
            if self.vision_suite is not None:
                if perception_cache is not None and ("human_parsing",) in perception_cache:
                    human_maps = perception_cache[("human_parsing",)]
                else:
                    human_maps = self.vision_suite.predict_human_parsing(source)
                    if perception_cache is not None:
                        perception_cache[("human_parsing",)] = human_maps
            else:
                human_maps = None
            human_maps_queried = True
            hand_beautify_req = preset.strengths.hand_beautify > 0 or any(
                s.hand_beautify > 0 for s in local_strengths
            )
            hand_detect_attempted = False
            if hand_beautify_req and self.vision_suite is not None:
                hand_detect_attempted = True
                if perception_cache is not None and ("hand_sem",) in perception_cache:
                    hand_sem = perception_cache[("hand_sem",)]
                else:
                    hand_sem = self.vision_suite._get_hand_analyzer().build_semantic_masks(source)
                    if perception_cache is not None:
                        perception_cache[("hand_sem",)] = hand_sem
            else:
                hand_sem = None
            eff_hands_mask = human_maps.hands_skin if human_maps is not None else None
            if hand_sem is not None and hand_sem.hands_skin.shape == source.shape[:2]:
                eff_hands_mask = (
                    np.maximum(eff_hands_mask, hand_sem.hands_skin).astype(np.float32)
                    if eff_hands_mask is not None
                    else hand_sem.hands_skin
                )
            # Defer body geometry until after clothing dewrinkle and outer-hair cleanup so
            # unwarped segmentation/pose masks never misalign on reshaped body pixels.
            body_result = apply_body_retouch(
                output,
                resolved_bodies,
                associations,
                faces,
                preset.strengths,
                overrides,
                geometry_allowed=False,
                skin_allowed=True,
                clothing_matte=clothing_matte,
                body_skin_mask=human_maps.body_skin if human_maps is not None else None,
                hands_skin_mask=eff_hands_mask,
                hand_ring_nail_guard=hand_sem.nail_and_ring_guard if hand_sem is not None else None,
                demographics_by_face=demographics_by_face or None,
                allow_hand_auto_detect=not hand_detect_attempted,
            )
            output = body_result.image
        if clothing_dewrinkle_requested and clothing_matte is not None:
            per_face_dewrinkle = any(
                (edit.overrides.clothing_dewrinkle is not None) for edit in preset.face_edits
            )
            if per_face_dewrinkle:
                if resolved_bodies is None:
                    resolved_bodies = sorted(
                        self.analyze_bodies(source),
                        key=lambda body: body.center_x,
                    )
                else:
                    resolved_bodies = sorted(
                        resolved_bodies,
                        key=lambda body: body.center_x,
                    )
            if per_face_dewrinkle and resolved_bodies:
                if not associations:
                    associations = associate_bodies_to_faces(resolved_bodies, faces)
                claimed_mask = np.zeros(source.shape[:2], dtype=np.float32)
                for b_idx, pose in enumerate(resolved_bodies):
                    if pose.segmentation is None:
                        continue
                    f_idx = associations.get(b_idx, -1)
                    local_ov = overrides.get(f_idx)
                    eff_dw = (
                        local_ov.clothing_dewrinkle
                        if local_ov is not None and local_ov.clothing_dewrinkle is not None
                        else preset.strengths.clothing_dewrinkle
                    )
                    person_m = np.clip(pose.segmentation.astype(np.float32), 0.0, 1.0)
                    claimed_mask = np.maximum(claimed_mask, person_m)
                    if eff_dw > 0:
                        output = apply_clothing_dewrinkle(
                            output,
                            clothing_matte,
                            eff_dw,
                            roi_bounds=roi_bounds,
                            person_mask=person_m,
                        )
                if preset.strengths.clothing_dewrinkle > 0:
                    unclaimed = np.clip(1.0 - claimed_mask, 0.0, 1.0)
                    if np.any(unclaimed > 0.1):
                        output = apply_clothing_dewrinkle(
                            output,
                            clothing_matte,
                            preset.strengths.clothing_dewrinkle,
                            roi_bounds=roi_bounds,
                            person_mask=unclaimed,
                        )
            elif preset.strengths.clothing_dewrinkle > 0:
                output = apply_clothing_dewrinkle(
                    output,
                    clothing_matte,
                    preset.strengths.clothing_dewrinkle,
                    roi_bounds=roi_bounds,
                )
        details = preset.adjustments.facial_details
        corrections = preset.adjustments.mask_corrections
        source_size = (source.shape[1], source.shape[0])
        candidate_count = 0
        beautygrpo_faces = 0
        flyaway_candidates = 0
        outer_flyaway_candidates = 0
        teeth_faces = 0
        catchlight_eyes = 0
        parsed_by_face: dict[int, tuple[tuple[int, int, int, int], FaceParsingMaps]] = {}
        working_mask_by_face: dict[int, Mask] = {}
        whitening_curves: dict[int, WhiteningCurve] = {}
        background_luma = (
            background_luma_override
            if background_luma_override is not None
            else (estimate_background_luma(source) if faces and not vivid else 0.0)
        )
        all_face_bounds = [face_crop_bounds(face, source.shape) for face in faces]
        body_tone_strengths = [
            preset.strengths.body_skin_tone
            if (local := overrides.get(face_index)) is None or local.body_skin_tone is None
            else local.body_skin_tone
            for face_index in range(len(faces))
        ]
        body_tone_ref_faces = (
            body_tone_reference_faces(faces, body_tone_strengths, resolved_bodies)
            if roi_bounds is not None
            else set()
        )
        # Reuse immutable source views when no body/clothing operator ran. A
        # processed body must be captured before the first overlapping face edit.
        editable = body_result_override is not None or body_requested or clothing_dewrinkle_requested
        shared_bounds = all_face_bounds
        if roi_bounds is not None:
            shared_bounds = [
                box if i in body_tone_ref_faces or _boxes_overlap(box, roi_bounds) else (0, 0, 0, 0)
                for i, box in enumerate(all_face_bounds)
            ]
        shared_inputs = _shared_face_inputs(
            output if editable else source, shared_bounds, copy_pixels=editable,
        )
        can_cache_face_crops = (
            face_crop_cache is not None
            and mask_preview is None
            and not body_geom_requested
            and not (self.beautygrpo_guide is not None and research_adult_faces)
        )
        body_skin_sig = (
            preset.strengths.body_skin_smoothing,
            preset.strengths.body_skin_evenness,
            preset.strengths.hand_beautify,
            preset.strengths.underarm_cleanup,
            preset.strengths.accessory_breast_removal,
            preset.strengths.clothing_dewrinkle,
            tuple(
                (
                    edit.face_index,
                    edit.overrides.body_skin_smoothing,
                    edit.overrides.body_skin_evenness,
                    edit.overrides.hand_beautify,
                    edit.overrides.underarm_cleanup,
                    edit.overrides.accessory_breast_removal,
                    edit.overrides.clothing_dewrinkle,
                )
                for edit in preset.face_edits
            ),
        ) if (body_result.skin_poses > 0 or clothing_dewrinkle_requested) else ()
        tone_target_by_face = {
            t.face_index: t for t in (session_tone_targets or ())
        }
        face_lighting = [FaceLighting()] * len(faces)
        if faces and not vivid and not preset.child_safe:
            excluded = frozenset(
                idx for idx, demo in demographics_by_face.items() if demo.age_group == "child"
            )
            face_lighting = meter_portrait_light(source, faces, excluded=excluded)
        resolved: list[tuple[RetouchStrengths, float, float]] = []
        for face_index, face in enumerate(faces):
            check_preview_cancelled()
            local_overrides = overrides.get(face_index)
            strengths = preset.strengths
            explicit_keys: set[str] = set()
            role_override = None
            if local_overrides is not None:
                ov_dict = local_overrides.model_dump(exclude_none=True)
                role_override = ov_dict.pop("subject_role_override", None)
                explicit_keys = set(ov_dict.keys())
                if ov_dict:
                    strengths = strengths.model_copy(update=ov_dict)
            face_demo: FaceDemographics | None = demographics_by_face.get(face_index)
            if strengths.auto_subject_adaptation or (role_override is not None and role_override != "auto"):
                if face_demo is None:
                    demo_key = ("demo", face_index, role_override)
                    if perception_cache is not None and demo_key in perception_cache:
                        face_demo = perception_cache[demo_key]
                    else:
                        face_demo = estimate_face_demographics(
                            source,
                            face,
                            classifier=self.attribute_classifier,
                            role_override=role_override,
                        )
                        if perception_cache is not None:
                            perception_cache[demo_key] = face_demo
                    demographics_by_face[face_index] = face_demo
                eff_for_adapt = (
                    strengths
                    if strengths.auto_subject_adaptation
                    else strengths.model_copy(update={"auto_subject_adaptation": True})
                )
                strengths = adapt_strengths_for_demographics(
                    eff_for_adapt,
                    face_demo,
                    explicit_override_keys=explicit_keys,
                )
            if strengths.mole_removal and (
                preset.child_safe or role_override == "child"
                or (face_demo is not None and face_demo.age_group == "child")
            ):
                # A per-face explicit slider can bypass demographic scaling.
                strengths = strengths.model_copy(update={"mole_removal": 0.0})
            lighting = face_lighting[face_index]
            eff_dodge_burn = strengths.dodge_burn
            face_light_strength = max(strengths.shadow_lift, strengths.dodge_burn * 0.35)
            if local_overrides is not None and local_overrides.dodge_burn is not None:
                # The person-specific face-light slider replaces both local light controls.
                # Global shadow recovery remains a separate, full-image grading operation.
                eff_dodge_burn = local_overrides.dodge_burn
                if local_overrides.dodge_burn == 0.0:
                    face_light_strength = 0.0
                    strengths = strengths.model_copy(update={"shadow_lift": 0.0})
                else:
                    face_light_strength = max(strengths.shadow_lift, local_overrides.dodge_burn * 0.35)
            use_detail_teeth = details.teeth_whitening.enabled and (
                local_overrides is None or local_overrides.teeth_whitening is None
            )
            if use_detail_teeth and strengths.teeth_whitening:
                # The detail pack replaces global whitening for faces without an override.
                strengths = strengths.model_copy(update={"teeth_whitening": 0.0})
            resolved.append((strengths, face_light_strength, eff_dodge_burn))

            cx0, cy0, cx1, cy1 = all_face_bounds[face_index]
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            in_roi = roi_bounds is None or _boxes_overlap((cx0, cy0, cx1, cy1), roi_bounds)
            if not in_roi and face_index not in body_tone_ref_faces:
                continue

            has_overlap_with_other_face = any(
                other_idx != face_index and _boxes_overlap((cx0, cy0, cx1, cy1), other_box)
                for other_idx, other_box in enumerate(all_face_bounds)
            )
            session_target = tone_target_by_face.get(face_index)
            cache_key: tuple[object, ...] | None = None
            if can_cache_face_crops and not has_overlap_with_other_face:
                cache_key = (
                    *_face_cache_key(
                        face_index,
                        strengths,
                        face_light_strength,
                        preset,
                        use_detail_teeth,
                        background_luma,
                        session_target=session_target,
                        group_target_l=lighting.target_l,
                        portrait_fill=lighting.fill,
                        dodge_burn_strength=eff_dodge_burn,
                        role_override=role_override,
                    ),
                    False,
                    body_skin_sig,
                )
                cached_crop = face_crop_cache.get(cache_key)
                if cached_crop is not None and cached_crop.image.shape == (cy1 - cy0, cx1 - cx0, 3):
                    output[cy0:cy1, cx0:cx1] = cached_crop.image
                    working_mask_by_face[face_index] = cached_crop.working_mask
                    if cached_crop.whitening_curve is not None:
                        whitening_curves[face_index] = cached_crop.whitening_curve
                    if cached_crop.parsing is not None:
                        parsed_by_face[face_index] = cached_crop.parsing
                    candidate_count += cached_crop.blemishes
                    flyaway_candidates += cached_crop.flyaways
                    teeth_faces += cached_crop.teeth
                    catchlight_eyes += cached_crop.catchlights
                    continue

            destination_crop = output[cy0:cy1, cx0:cx1]
            crop = destination_crop.copy()
            # Neighbouring edits must not enter this face's inference or skin statistics.
            intersections = shared_inputs[face_index]
            for region, initial in intersections:
                crop[region] = initial
            raw_source_crop = source[cy0:cy1, cx0:cx1]
            mask = face.skin_mask[cy0:cy1, cx0:cx1]
            local_landmarks = face.landmarks - np.array([cx0, cy0], dtype=np.float32)
            crop_parsing: FaceParsingMaps | None = None
            if self.vision_suite is not None and self.vision_suite.manager.resolve_slot_candidates("face_parsing"):
                px0, py0, px1, py1 = self.vision_suite.face_parsing_crop_bounds(face, source.shape)
                if px1 > px0 and py1 > py0:
                    fp_key = ("face_parsing_wide", face_index, px0, py0, px1, py1)
                    if perception_cache is not None and fp_key in perception_cache:
                        parsed_wide = perception_cache[fp_key]
                    else:
                        parsed_wide = self.vision_suite.predict_face_parsing_for_crop(
                            source[py0:py1, px0:px1],
                        )
                        if perception_cache is not None:
                            perception_cache[fp_key] = parsed_wide
                    if parsed_wide is not None:
                        parsed_by_face[face_index] = ((px0, py0, px1, py1), parsed_wide)
                        crop_parsing = _slice_face_parsing(
                            parsed_wide, (px0, py0, px1, py1), (cx0, cy0, cx1, cy1),
                        )
            elif self.vision_suite is not None and (
                strengths.lipstick > 0
                or strengths.eyeshadow > 0
                or strengths.eyebrow_fill > 0
                or strengths.eye_redness_removal > 0
            ):
                sp_key = ("synth_parsing", face_index, cx0, cy0, cx1, cy1)
                if perception_cache is not None and sp_key in perception_cache:
                    crop_parsing = perception_cache[sp_key]
                else:
                    crop_parsing = self.vision_suite.synthesize_foundation_face_parsing(
                        raw_source_crop, local_landmarks, mask,
                    )
                    if perception_cache is not None:
                        perception_cache[sp_key] = crop_parsing
            if vivid:
                mask = vivid_skin_mask(raw_source_crop, mask, local_landmarks)
            guards_key = ("guards", face_index, cx0, cy0, cx1, cy1, bool(vivid), crop_parsing is not None)
            if perception_cache is not None and not has_overlap_with_other_face and guards_key in perception_cache:
                guards = perception_cache[guards_key]
            else:
                guards = build_accessory_guards(
                    raw_source_crop if (perception_cache is not None and not has_overlap_with_other_face) else crop,
                    local_landmarks,
                    mask,
                    face_parsing=crop_parsing,
                )
                if perception_cache is not None and not has_overlap_with_other_face:
                    perception_cache[guards_key] = guards
            check_preview_cancelled()
            working_mask_by_face[face_index] = guards.working_skin_mask.copy()
            raw_tone_mask = (
                guards.tone_skin_mask.copy()
                if guards.tone_skin_mask is not None
                else guards.working_skin_mask.copy()
            )
            raw_working_mask = guards.working_skin_mask.copy()
            if corrections.skin:
                raw_tone_mask = corrected_face_skin(
                    raw_tone_mask, local_landmarks, corrections.skin, source_size, (cx0, cy0),
                )
                raw_working_mask = corrected_face_skin(
                    raw_working_mask, local_landmarks, corrections.skin, source_size, (cx0, cy0),
                )
            protect_float = render_protect_mask(
                corrections.protect, source_size, crop.shape[:2], (cx0, cy0),
            )
            # Keep fully protected pixels out of the analysis. Feather/flow is
            # applied to the combined edit below, including landmark-only effects.
            working_mask = raw_working_mask
            tone_mask = raw_tone_mask
            if corrections.protect:
                available = protect_float < 1.0 - 1e-6
                working_mask = raw_working_mask * available
                tone_mask = raw_tone_mask * available
            if face_demo is not None and face_demo.facial_hair_mask is not None:
                stubble_crop = face_demo.facial_hair_mask[cy0:cy1, cx0:cx1]
                working_mask = np.rint(
                    working_mask.astype(np.float32) * (1.0 - np.clip(stubble_crop * 0.88, 0.0, 0.88))
                ).astype(np.uint8)
            face_width = effective_face_width(local_landmarks, tone_mask)
            makeup_guard = detect_makeup_and_contour_mask(
                rgb_to_lab(crop),
                local_landmarks,
                tone_mask,
                face_width,
                face_parsing=crop_parsing,
            )

            # One previous repair per non-overlapping face in the fit preview.
            # Never retain native-size crops or share results across body edits,
            # mask inspection, research runs or other photos.
            repair_slot = ("skin_repair", face_index)
            repair_sig = None
            cached_repair: _CachedSkinRepair | None = None
            if (
                cache_key is not None
                and perception_cache is not None
                and roi_bounds is None
                and not body_requested
                and body_result_override is None
                and not clothing_dewrinkle_requested
            ):
                repair_sig = (guards_key, _skin_repair_key(strengths, preset, role_override))
                previous = perception_cache.get(repair_slot)
                if previous is not None and previous.signature == repair_sig:
                    cached_repair = previous

            if cached_repair is not None:
                skin_source = cached_repair.skin_source
                crop = cached_repair.repaired.copy()
                mark_guard = cached_repair.mark_guard
                face_blemishes = cached_repair.blemishes
                face_flyaways = cached_repair.flyaways
            else:
                flyaways = remove_flyaways(
                    crop,
                    local_landmarks,
                    enabled=details.flyaway_removal.enabled,
                    strength=details.flyaway_removal.strength,
                    edit_mask=partial(
                        correct_mask, strokes=corrections.hairline,
                        size=source_size, origin=(cx0, cy0),
                    ) if corrections.hairline else None,
                    face_parsing=crop_parsing,
                    inpainter=self.inpainter,
                )
                if mask_preview is not None and in_roi:
                    target, destination = mask_preview
                    if target in ("skin", "hairline"):
                        area = destination[cy0:cy1, cx0:cx1]
                        shown_mask = tone_mask if target == "skin" else flyaways.mask
                        if corrections.protect:
                            shown_mask = np.rint(shown_mask * (1.0 - protect_float)).astype(np.uint8)
                        np.maximum(area, shown_mask, out=area)
                crop = flyaways.image
                special_limit = 0.45 if preset.child_safe else 1.0
                if strengths.eyeglass_glare_removal > 0:
                    crop = remove_eyeglass_glare(
                        crop,
                        local_landmarks,
                        tone_mask,
                        strength=strengths.eyeglass_glare_removal * special_limit,
                        face_parsing=crop_parsing,
                        eyeglass_frame_mask=guards.eyeglass_frame_mask,
                        eyeglass_shadow_mask=guards.eyeglass_shadow_mask,
                        sticker_mask=guards.sticker_mask,
                        inpainter=self.inpainter,
                    )
                skin_source = crop
                check_preview_cancelled()
                mark_guard = None
                spot_count = 0
                pigment_requested = max(strengths.freckle_reduction, strengths.mole_removal) > 0
                spot_skin = None
                if pigment_requested or (not preset.child_safe and max(
                    strengths.blemish_removal, strengths.skin_smoothing, strengths.fine_wrinkle_removal,
                ) > 0):
                    spot_skin = working_mask.copy()
                    spot_skin[
                        (guards.anatomy_protect_mask > 0.25)
                        | (guards.sticker_mask > 0)
                        | (guards.eyeglass_frame_mask > 0)
                        | (guards.eyeglass_shadow_mask > 0.30)
                    ] = 0
                    # A red highlight in eye makeup or a lens reflection can
                    # look like a small blemish. Keep the same exclusion when
                    # either pigment slider crosses zero.
                    cosmetics = makeup_guard.eyeshadow_mask > 0.15
                    if guards.makeup_protect_mask is not None:
                        cosmetics |= guards.makeup_protect_mask > 0.5
                    spot_skin[cosmetics] = 0
                if not preset.child_safe and spot_skin is not None:
                    # Allow relief corrections in cheek blush only, never over
                    # eye makeup, parsed cosmetics or an accessory.
                    blush = makeup_guard.blush_mask.copy()
                    blush[cosmetics] = 0
                    crop, mark_guard, spot_count = repair_skin_spots(
                        crop, spot_skin, makeup_guard.makeup_mask, blush,
                        face_height=face.face_height, strength=strengths.blemish_removal,
                        preserve_marks=strengths.mole_removal == 0,
                        mole_strength=strengths.mole_removal,
                    )
                    if mark_guard is not None:
                        working_mask[mark_guard > 0] = 0
                blemishes = remove_blemishes(
                    crop,
                    working_mask,
                    strength=strengths.blemish_removal,
                    child_safe=preset.child_safe,
                    freckle_reduction=strengths.freckle_reduction * special_limit,
                    mole_removal=strengths.mole_removal,
                    pigment_skin_mask=spot_skin if pigment_requested else None,
                    inpainter=self.inpainter,
                    makeup_protect_map=makeup_guard.makeup_mask,
                )
                crop = blemishes.image
                if strengths.mole_removal > 0 and not preset.child_safe:
                    # Shadow suppression compares edits to a source baseline.
                    # Keep the requested repair at its chosen strength even
                    # when nearby highlights would otherwise restore the mole.
                    repaired = mark_guard
                    if blemishes.protected_mole_mask is not None and blemishes.candidate_count:
                        small = cv2.bitwise_and(blemishes.protected_mole_mask, blemishes.candidate_mask)
                        repaired = small if repaired is None else cv2.max(repaired, small)
                    if repaired is not None and np.any(repaired):
                        skin_source = cv2.copyTo(crop, repaired, skin_source.copy())
                guide = self.beautygrpo_guide
                eligible = (
                    guide is not None
                    and face_index in research_adult_faces
                    and strengths.blemish_removal > 0.0
                    and not preset.child_safe
                    and not has_overlap_with_other_face
                    and role_override not in ("child", "senior")
                    and (face_demo is None or face_demo.age_group == "adult")
                )
                # The normal retouch preset may skip demographics or override age
                # with a gender role. A known child or senior still vetoes research.
                research_demo = face_demo
                if (
                    eligible
                    and self.attribute_classifier is not None
                    and (face_demo is None or role_override in ("female", "male"))
                ):
                    research_demo = self.attribute_classifier.classify(source, face)
                if (
                    eligible
                    and guide is not None
                    and (
                        research_demo is None
                        or (
                            research_demo.age_group == "adult"
                            and (research_demo.estimated_years is None or research_demo.estimated_years >= 18.0)
                        )
                    )
                ):
                    protection = np.maximum(guards.anatomy_protect_mask, makeup_guard.eyeshadow_mask)
                    np.maximum(protection, makeup_guard.nose_highlight_mask, out=protection)
                    np.maximum(protection, protect_float, out=protection)
                    if guards.makeup_protect_mask is not None:
                        np.maximum(protection, guards.makeup_protect_mask, out=protection)
                    if mark_guard is not None:
                        protection[mark_guard > 0] = 1.0
                    if blemishes.protected_mole_mask is not None:
                        protection[blemishes.protected_mole_mask > 0] = 1.0
                    if blemishes.protected_pigment_mask is not None:
                        protection[blemishes.protected_pigment_mask > 0] = 1.0
                    if repair_residual_blemishes is _DEFAULT_REPAIR_RESIDUAL_BLEMISHES:
                        gen_strength = max(
                            strengths.blemish_removal,
                            strengths.skin_smoothing * 0.85,
                            strengths.under_eye_cleanup * 0.75,
                            strengths.nasolabial_fold * 0.75,
                        )
                        improved = fuse_generative_portrait_guide(
                            source[cy0:cy1, cx0:cx1],
                            crop,
                            working_mask,
                            protection,
                            face_height=face.face_height,
                            strength=gen_strength,
                            preserve_texture=strengths.preserve_texture,
                            generate=guide,
                            blush=makeup_guard.blush_mask,
                        )
                    else:
                        improved = repair_residual_blemishes(
                            source[cy0:cy1, cx0:cx1],
                            crop,
                            working_mask,
                            protection,
                            face_height=face.face_height,
                            strength=strengths.blemish_removal,
                            generate=guide,
                            blush=makeup_guard.blush_mask,
                        )
                    if improved is not None:
                        crop = improved
                        beautygrpo_faces += 1
                check_preview_cancelled()
                if strengths.shine_removal > 0:
                    crop = cached_preview_filter(
                        remove_facial_shine,
                        crop,
                        working_mask,
                        local_landmarks,
                        strength=strengths.shine_removal * special_limit,
                        nose_highlight_mask=makeup_guard.nose_highlight_mask,
                    )
                eff_eye_wrinkle = max(strengths.fine_wrinkle_removal, strengths.eye_bag_removal * 0.85)
                if max(strengths.eye_bag_removal, strengths.fine_wrinkle_removal) > 0:
                    check_preview_cancelled()
                    crop = cached_preview_filter(
                        reduce_eye_bags,
                        crop,
                        local_landmarks,
                        working_mask,
                        strength=strengths.eye_bag_removal * special_limit,
                        fine_wrinkle_strength=eff_eye_wrinkle * special_limit,
                        eyeglass_shadow_mask=guards.eyeglass_shadow_mask,
                        anatomy_protect_map=guards.anatomy_protect_mask,
                        dimple_protect_map=guards.dimple_protect_mask,
                        makeup_protect_map=makeup_guard.makeup_mask,
                    )
                eff_smile = max(strengths.smile_line_sculpt, strengths.nasolabial_fold * 0.85)
                if max(strengths.nasolabial_fold, strengths.smile_line_sculpt) > 0:
                    check_preview_cancelled()
                    crop = cached_preview_filter(
                        soften_nasolabial_folds,
                        crop,
                        local_landmarks,
                        working_mask,
                        strength=strengths.nasolabial_fold * special_limit,
                        smile_line_strength=eff_smile * special_limit,
                        anatomy_protect_map=guards.anatomy_protect_mask,
                        dimple_protect_map=guards.dimple_protect_mask,
                        makeup_protect_map=makeup_guard.makeup_mask,
                    )
                check_preview_cancelled()
                crop = cached_preview_filter(
                    smooth_skin,
                    crop,
                    working_mask,
                    strength=strengths.skin_smoothing,
                    preserve_texture=strengths.preserve_texture,
                    face_width=face_width,
                    wrinkle_strength=strengths.fine_wrinkle_removal * special_limit,
                    eyeglass_shadow_mask=guards.eyeglass_shadow_mask,
                    anatomy_protect_map=guards.anatomy_protect_mask,
                    dimple_protect_map=guards.dimple_protect_mask,
                    makeup_protect_map=makeup_guard.makeup_mask,
                )
                face_blemishes = blemishes.candidate_count + spot_count
                face_flyaways = flyaways.candidates
                if repair_sig is not None and perception_cache is not None:
                    perception_cache[repair_slot] = _CachedSkinRepair(
                        repair_sig, skin_source.copy(), crop.copy(), mark_guard, face_blemishes, face_flyaways,
                    )
            check_preview_cancelled()
            fill_skin_mask = None
            if mark_guard is not None:
                if lighting.fill > 0 and not vivid:
                    # Keep the same broad fill across a retained mark and its
                    # neighbours. Exclude it from smoothing and skin tone edits.
                    fill_skin_mask = tone_mask
                    tone_mask = tone_mask.copy()
                working_mask_by_face[face_index][mark_guard > 0] = 0
                working_mask[mark_guard > 0] = 0
                tone_mask[mark_guard > 0] = 0
            candidate_count += face_blemishes
            flyaway_candidates += face_flyaways
            eff_whiten = min(0.25, strengths.skin_whitening) if preset.child_safe else strengths.skin_whitening
            eff_unify = min(0.35, strengths.skin_tone_unify) if preset.child_safe else strengths.skin_tone_unify
            curve = _preview_whitening_curve(
                skin_source, crop, tone_mask, mask, makeup_guard.eyeshadow_mask, makeup_guard.makeup_mask,
                face_width, lighting.target_l, preset.child_safe,
            )
            if curve is not None:
                whitening_curves[face_index] = curve
            apply_vibrance = (not preset.child_safe) and (
                max(eff_whiten, eff_unify, strengths.skin_smoothing) > 0.25
            )
            if max(eff_whiten, eff_unify) > 0.0 or apply_vibrance:
                crop = apply_adaptive_skin_tone(
                    crop,
                    local_landmarks,
                    tone_mask,
                    whitening_strength=eff_whiten,
                    unify_strength=eff_unify,
                    makeup_guard=makeup_guard,
                    apply_makeup_vibrance=apply_vibrance,
                    group_target_l=lighting.target_l,
                )
            check_preview_cancelled()
            if vivid:
                crop = apply_vivid_face_light(crop, local_landmarks, tone_mask, strengths)
            else:
                crop = apply_local_lighting(
                    crop,
                    local_landmarks,
                    tone_mask,
                    under_eye_strength=strengths.under_eye_cleanup,
                    face_light_strength=face_light_strength,
                    background_luma=background_luma,
                    dodge_burn_strength=eff_dodge_burn * (0.35 if preset.child_safe else 1.0),
                    portrait_fill=lighting.fill,
                    fill_skin_mask=fill_skin_mask,
                )
            crop = limit_skin_shadow_artifacts(skin_source, crop, face_width)
            if session_target is not None:
                crop = apply_session_tone_consistency(
                    crop,
                    tone_mask,
                    session_target,
                    makeup_protect_map=makeup_guard.makeup_mask,
                    child_safe=preset.child_safe,
                )
            crop = apply_facial_features(crop, local_landmarks, strengths)
            if strengths.eye_redness_removal > 0:
                crop = remove_eye_redness(
                    crop,
                    local_landmarks,
                    strengths.eye_redness_removal,
                    face_parsing=crop_parsing,
                )
            eff_teeth_neat = (
                min(0.35, strengths.teeth_neatness) if preset.child_safe else strengths.teeth_neatness
            )
            eff_gummy = 0.0 if preset.child_safe else strengths.gummy_smile_reduce
            if eff_teeth_neat > 0 or eff_gummy > 0:
                crop = refine_oral_details(
                    crop,
                    local_landmarks,
                    teeth_neatness=eff_teeth_neat,
                    gummy_smile_reduce=eff_gummy,
                    face_parsing=crop_parsing,
                    inpainter=self.inpainter,
                )
            crop = apply_manual_makeup(
                crop,
                local_landmarks,
                working_mask,
                strengths,
                face_width=face_width,
                face_parsing=crop_parsing,
                child_safe=preset.child_safe,
            )
            teeth = whiten_teeth(
                crop,
                local_landmarks,
                enabled=use_detail_teeth,
                strength=details.teeth_whitening.strength,
            )
            teeth_faces += teeth.candidates
            crop = teeth.image
            catchlights = enhance_catchlights(
                crop,
                local_landmarks,
                enabled=details.catchlight.enabled,
                strength=details.catchlight.strength,
                style=details.catchlight_style,
            )
            catchlight_eyes += catchlights.candidates
            crop = catchlights.image
            if cache_key is not None and face_crop_cache is not None:
                face_crop_cache[cache_key] = CachedFaceCrop(
                    image=crop.copy(), working_mask=working_mask_by_face[face_index],
                    whitening_curve=curve, parsing=parsed_by_face.get(face_index), blemishes=face_blemishes,
                    flyaways=face_flyaways, teeth=teeth.candidates, catchlights=catchlights.candidates,
                )
            # Do not reset another face through the unchanged margin of this crop.
            for region, initial in intersections:
                unchanged = np.all(crop[region] == initial, axis=2)
                np.copyto(crop[region], destination_crop[region], where=unchanged[..., None])
            destination_crop[:] = crop
            intersections.clear()

        check_preview_cancelled()
        # Extended neck/submental & hair crown region pass (reuses wide FaceParsing maps, zero extra AI cost).
        for face_index, face in enumerate(faces):
            strengths, _, _ = resolved[face_index]
            eff_chin = 0.0 if preset.child_safe else strengths.double_chin_removal
            eff_neck = (
                min(0.25, strengths.neck_wrinkle_removal)
                if preset.child_safe
                else strengths.neck_wrinkle_removal
            )
            eff_hair_part = 0.0 if preset.child_safe else strengths.hair_part_fill
            eff_hairline_fluff = 0.0 if preset.child_safe else strengths.hairline_fluff_fill
            eff_hair_shine = (
                min(0.20, strengths.hair_shine) if preset.child_safe else strengths.hair_shine
            )
            eff_white_hair = 0.0 if preset.child_safe else strengths.white_hair_darken
            eff_hair_root = 0.0 if preset.child_safe else strengths.hair_root_touchup
            if (
                eff_chin <= 0.0
                and eff_neck <= 0.0
                and eff_hair_part <= 0.0
                and eff_hairline_fluff <= 0.0
                and eff_hair_shine <= 0.0
                and eff_white_hair <= 0.0
                and eff_hair_root <= 0.0
            ):
                continue
            if face_index in parsed_by_face:
                (nx0, ny0, nx1, ny1), wide_parsing = parsed_by_face[face_index]
            else:
                wide_parsing = None
                if self.vision_suite is not None and self.vision_suite.manager.resolve_slot_candidates("face_parsing"):
                    px0, py0, px1, py1 = self.vision_suite.face_parsing_crop_bounds(face, source.shape)
                    if px1 > px0 and py1 > py0:
                        fp_key = ("face_parsing_wide", face_index, px0, py0, px1, py1)
                        if perception_cache is not None and fp_key in perception_cache:
                            wide_parsing = perception_cache[fp_key]
                        else:
                            wide_parsing = self.vision_suite.predict_face_parsing_for_crop(
                                source[py0:py1, px0:px1],
                            )
                            if perception_cache is not None:
                                perception_cache[fp_key] = wide_parsing
                        if wide_parsing is not None:
                            nx0, ny0, nx1, ny1 = px0, py0, px1, py1
                            parsed_by_face[face_index] = ((nx0, ny0, nx1, ny1), wide_parsing)
                if wide_parsing is None:
                    fx0, fy0, fx1, fy1 = face.bounds
                    fw, fh = max(1, fx1 - fx0), max(1, fy1 - fy0)
                    nx0 = max(0, fx0 - round(fw * 0.42))
                    ny0 = max(0, fy0 - round(fh * 0.52))
                    nx1 = min(source.shape[1], fx1 + round(fw * 0.42))
                    ny1 = min(source.shape[0], fy1 + round(fh * 0.72))
            if nx1 <= nx0 or ny1 <= ny0:
                continue
            if roi_bounds is not None and not _boxes_overlap((nx0, ny0, nx1, ny1), roi_bounds):
                continue
            n_crop = output[ny0:ny1, nx0:nx1].copy()
            n_mask = face.skin_mask[ny0:ny1, nx0:nx1]
            n_lm = face.landmarks - np.array([nx0, ny0], dtype=np.float32)
            n_protect = (
                render_protect_mask(corrections.protect, source_size, n_crop.shape[:2], (nx0, ny0))
                if corrections.protect
                else None
            )
            if eff_chin > 0.0 or eff_neck > 0.0:
                n_crop = refine_chin_and_neck(
                    n_crop,
                    n_lm,
                    n_mask,
                    double_chin_strength=eff_chin,
                    neck_wrinkle_strength=eff_neck,
                    face_parsing=wide_parsing,
                )
            if (
                eff_hair_part > 0.0
                or eff_hairline_fluff > 0.0
                or eff_hair_shine > 0.0
                or eff_white_hair > 0.0
                or eff_hair_root > 0.0
            ):
                hair_parsing = wide_parsing
                if hair_parsing is None and self.vision_suite is not None:
                    if not human_maps_queried:
                        human_maps = self.vision_suite.predict_human_parsing(source)
                        human_maps_queried = True
                    if human_maps is not None and human_maps.hair.shape == source.shape[:2]:
                        from portrait_craft.ai_runtime.vision import FaceParsingMaps

                        ch, cw = n_crop.shape[:2]
                        z_map = np.zeros((ch, cw), dtype=np.float32)
                        hair_parsing = FaceParsingMaps(
                            classes_19=np.zeros((ch, cw), dtype=np.uint8),
                            skin=human_maps.face_neck_skin[ny0:ny1, nx0:nx1],
                            eyeglass_region=z_map,
                            eyeglass_frame=z_map,
                            hair=human_maps.hair[ny0:ny1, nx0:nx1],
                            makeup_protect=z_map,
                            lips_and_brows=z_map,
                            earrings=z_map,
                            neck=z_map,
                            neck_jewelry=z_map,
                            clothing=human_maps.clothing[ny0:ny1, nx0:nx1],
                            hat=z_map,
                            model_id=human_maps.model_id,
                        )
                    if hair_parsing is None:
                        hair_parsing = self.vision_suite.synthesize_foundation_face_parsing(
                            n_crop, n_lm, n_mask,
                        )
                n_crop = refine_hair(
                    n_crop,
                    n_lm,
                    n_mask,
                    part_fill_strength=eff_hair_part,
                    shine_strength=eff_hair_shine,
                    white_hair_darken_strength=eff_white_hair,
                    root_touchup_strength=eff_hair_root,
                    hairline_fluff_fill_strength=eff_hairline_fluff,
                    face_parsing=hair_parsing,
                    protect_mask=n_protect,
                    inpainter=self.inpainter,
                )
            output[ny0:ny1, nx0:nx1] = n_crop

        # Route H2: Dark suit & formalwear lint/dandruff removal with triple anti-false-positive guards.
        clothing_lint_requested = preset.strengths.clothing_lint_removal > 0 or any(
            s.clothing_lint_removal > 0 for s in local_strengths
        )
        if clothing_lint_requested and clothing_matte is not None:
            full_h, full_w = source.shape[:2]
            lint_protect = (
                render_protect_mask(corrections.protect, source_size, (full_h, full_w), (0, 0))
                if corrections.protect
                else None
            )
            lint_skin_excl = np.zeros((full_h, full_w), dtype=np.float32)
            lint_hair_excl = np.zeros((full_h, full_w), dtype=np.float32)
            lint_jewelry_excl = np.zeros((full_h, full_w), dtype=np.float32)
            for face_index, face in enumerate(faces):
                np.maximum(
                    lint_skin_excl,
                    face.skin_mask.astype(np.float32) / 255.0,
                    out=lint_skin_excl,
                )
                if (
                    face_index not in parsed_by_face
                    and self.vision_suite is not None
                    and self.vision_suite.manager.resolve_slot_candidates("face_parsing")
                ):
                    px0, py0, px1, py1 = self.vision_suite.face_parsing_crop_bounds(face, source.shape)
                    if px1 > px0 and py1 > py0:
                        fp_key = ("face_parsing_wide", face_index, px0, py0, px1, py1)
                        if perception_cache is not None and fp_key in perception_cache:
                            parsed_extra = perception_cache[fp_key]
                        else:
                            parsed_extra = self.vision_suite.predict_face_parsing_for_crop(
                                source[py0:py1, px0:px1],
                            )
                            if perception_cache is not None:
                                perception_cache[fp_key] = parsed_extra
                        if parsed_extra is not None:
                            parsed_by_face[face_index] = ((px0, py0, px1, py1), parsed_extra)
                if face_index in parsed_by_face:
                    (px0, py0, px1, py1), wp = parsed_by_face[face_index]
                    np.maximum(
                        lint_skin_excl[py0:py1, px0:px1],
                        np.clip(wp.skin + wp.neck, 0.0, 1.0),
                        out=lint_skin_excl[py0:py1, px0:px1],
                    )
                    np.maximum(
                        lint_hair_excl[py0:py1, px0:px1],
                        np.clip(wp.hair, 0.0, 1.0),
                        out=lint_hair_excl[py0:py1, px0:px1],
                    )
                    np.maximum(
                        lint_jewelry_excl[py0:py1, px0:px1],
                        np.clip(wp.neck_jewelry + wp.earrings, 0.0, 1.0),
                        out=lint_jewelry_excl[py0:py1, px0:px1],
                    )

            has_per_person_lint = any(
                edit.overrides.clothing_lint_removal is not None for edit in preset.face_edits
            )
            if has_per_person_lint and faces:
                if resolved_bodies is None:
                    resolved_bodies = sorted(
                        self.analyze_bodies(source),
                        key=lambda body: body.center_x,
                    )
                else:
                    resolved_bodies = sorted(
                        resolved_bodies,
                        key=lambda body: body.center_x,
                    )
            if has_per_person_lint and resolved_bodies and faces:
                if not associations:
                    associations = associate_bodies_to_faces(resolved_bodies, faces)
                claimed_lint = np.zeros((full_h, full_w), dtype=np.float32)
                for b_idx, pose in enumerate(resolved_bodies):
                    if pose.segmentation is None:
                        continue
                    f_idx = associations.get(b_idx, -1)
                    local_ov = overrides.get(f_idx)
                    eff_lint = (
                        local_ov.clothing_lint_removal
                        if local_ov is not None and local_ov.clothing_lint_removal is not None
                        else preset.strengths.clothing_lint_removal
                    )
                    person_m = np.clip(pose.segmentation.astype(np.float32), 0.0, 1.0)
                    claimed_lint = np.maximum(claimed_lint, person_m)
                    if eff_lint > 0:
                        output = apply_clothing_lint_removal(
                            output,
                            clothing_matte,
                            eff_lint,
                            roi_bounds=roi_bounds,
                            person_mask=person_m,
                            protect_mask=lint_protect,
                            skin_mask=lint_skin_excl,
                            hair_mask=lint_hair_excl,
                            jewelry_mask=lint_jewelry_excl,
                            inpainter=self.inpainter,
                        )
                if preset.strengths.clothing_lint_removal > 0:
                    unclaimed_lint = np.clip(1.0 - claimed_lint, 0.0, 1.0)
                    if np.any(unclaimed_lint > 0.1):
                        output = apply_clothing_lint_removal(
                            output,
                            clothing_matte,
                            preset.strengths.clothing_lint_removal,
                            roi_bounds=roi_bounds,
                            person_mask=unclaimed_lint,
                            protect_mask=lint_protect,
                            skin_mask=lint_skin_excl,
                            hair_mask=lint_hair_excl,
                            jewelry_mask=lint_jewelry_excl,
                            inpainter=self.inpainter,
                        )
            elif preset.strengths.clothing_lint_removal > 0:
                output = apply_clothing_lint_removal(
                    output,
                    clothing_matte,
                    preset.strengths.clothing_lint_removal,
                    roi_bounds=roi_bounds,
                    protect_mask=lint_protect,
                    skin_mask=lint_skin_excl,
                    hair_mask=lint_hair_excl,
                    jewelry_mask=lint_jewelry_excl,
                    inpainter=self.inpainter,
                )

        if mask_preview is not None and mask_preview[0] == "protect" and corrections.protect:
            full_protect = render_protect_mask(
                corrections.protect, source_size, source.shape[:2], (0, 0),
            )
            np.maximum(
                mask_preview[1],
                np.rint(full_protect * 255.0).astype(np.uint8),
                out=mask_preview[1],
            )

        if (
            details.outer_flyaway_removal.enabled
            and details.outer_flyaway_removal.strength > 0
            and faces
            and subject_matte is not None
        ):
            outer_res = remove_outer_flyaways(
                output,
                faces,
                subject_matte,
                enabled=True,
                strength=details.outer_flyaway_removal.strength,
                child_safe=preset.child_safe,
                roi_bounds=roi_bounds,
                inpainter=self.inpainter,
            )
            output = outer_res.image
            outer_flyaway_candidates = outer_res.candidates
            if mask_preview is not None and mask_preview[0] == "hairline":
                np.maximum(mask_preview[1], outer_res.mask, out=mask_preview[1])

        # Neural 3-channel dead-white highlight texture recovery (LaMa / MI-GAN):
        # When all 3 RGB channels clip to >=251 (e.g. blown wedding dress lace / veil / forehead hotspots)
        # and the user pulls Highlights <= -20, mathematical channel ratios have zero texture left—delegate
        # compact dead-white islands inside subject/foreground to 1:1 tiled neural inpainting!
        if (
            preset.adjustments.color.highlights <= -20.0
            and self.inpainter is not None
            and bool(getattr(self.inpainter, "has_neural_inpainter", False))
        ):
            output = _recover_three_channel_deadwhite_neural(
                output,
                faces,
                subject_matte=subject_matte,
                highlights_slider=float(preset.adjustments.color.highlights),
                inpainter=self.inpainter,
            )

        restore_protected_pixels(source, output, corrections.protect)
        if apply_geometry:
            output, reshaped_bodies, _, _ = self.apply_combined_geometry_array(
                output,
                preset,
                faces,
                bodies=resolved_bodies,
                associations=associations,
                roi_bounds=roi_bounds,
                image_origin=(0, 0),
                full_size=source_size,
                parsed_by_face=parsed_by_face,
                demographics_by_face=demographics_by_face,
            )
            if reshaped_bodies > 0:
                body_result = BodyRetouchResult(
                    output,
                    skin_poses=body_result.skin_poses,
                    reshaped_poses=reshaped_bodies,
                )

        has_faces = bool(faces)
        texture_keep = min(
            (max(0.85, strengths.preserve_texture) for strengths, _, _ in resolved),
            default=max(0.85, preset.strengths.preserve_texture),
        )
        lighting_opacity = max(
            (
                max(
                    strengths.under_eye_cleanup,
                    face_light_strength,
                    eff_dodge_burn,
                    strengths.skin_whitening,
                    strengths.skin_tone_unify,
                    abs(strengths.warmth_shift) if vivid else 0.0,
                )
                for strengths, face_light_strength, eff_dodge_burn in resolved
            ),
            default=0.0,
        )
        blemish_opacity = max(
            (max(strengths.blemish_removal, strengths.freckle_reduction, strengths.mole_removal) for strengths, _, _ in resolved),
            default=0.0,
        )
        specials_opacity = max(
            (
                max(
                    strengths.shine_removal,
                    strengths.eye_bag_removal,
                    strengths.nasolabial_fold,
                    strengths.fine_wrinkle_removal,
                    strengths.smile_line_sculpt,
                )
                for strengths, _, _ in resolved
            ),
            default=0.0,
        )
        smoothing_strength = max(
            (max(strengths.skin_smoothing, strengths.fine_wrinkle_removal * 0.5) for strengths, _, _ in resolved),
            default=0.0,
        )
        feature_opacity = max(
            (
                max(
                    strengths.eye_white,
                    strengths.eye_redness_removal,
                    strengths.teeth_whitening,
                    strengths.teeth_neatness,
                    strengths.gummy_smile_reduce,
                    strengths.lip_color,
                    strengths.eyebrow_detail,
                )
                for strengths, _, _ in resolved
            ),
            default=0.0,
        )
        makeup_opacity = max(
            (
                max(
                    strengths.lipstick,
                    strengths.blush,
                    strengths.eyeshadow,
                    0.0 if preset.child_safe else strengths.aegyo_sal,
                    strengths.contour,
                    0.0 if preset.child_safe else strengths.eyebrow_fill,
                    strengths.iris_clarity,
                    0.0 if preset.child_safe else strengths.contact_lens_tint,
                    0.0 if preset.child_safe else strengths.dewy_skin_highlight,
                )
                for strengths, _, _ in resolved
            ),
            default=0.0,
        )
        reshape_opacity = 0.0
        if apply_geometry and not preset.child_safe:
            reshape_opacity = max(
                (
                    face_geometry_strength(strengths)
                    for strengths, _, _ in resolved
                    if strengths.allow_face_reshape
                ),
                default=0.0,
            )
        body_skin_opacity = max(
            max(s.body_skin_smoothing, s.body_skin_evenness, s.underarm_cleanup)
            for s in [preset.strengths, *local_strengths]
        )
        body_reshape_opacity = (
            max(
                (
                    body_geometry_strength(s)
                    for s in [preset.strengths, *local_strengths]
                    if s.allow_body_reshape
                ),
                default=0.0,
            )
            if apply_geometry and not preset.child_safe
            else 0.0
        )
        layers = [
            LayerPlan(
                name="Original Base",
                kind="base",
                opacity=1.0,
                notes="Untouched source frame",
            ),
            LayerPlan(
                name="Conservative Blemish Cleanup",
                kind="retouch_blemish",
                opacity=round(blemish_opacity, 2),
                visible=has_faces and (blemish_opacity > 0 or beautygrpo_faces > 0),
                notes=(
                    f"{candidate_count} small temporary-looking candidates; "
                    "dark compact moles rejected; texture-preserving inpaint"
                    + (
                        f"; local BeautyGRPO multi-band AI retouch fusion on {beautygrpo_faces} adult face(s)"
                        if beautygrpo_faces else ""
                    )
                ),
            ),
            LayerPlan(
                name="Shine, Eye-Bag & Nasolabial Refinement",
                kind="retouch_specials",
                opacity=round(specials_opacity, 2),
                visible=has_faces and specials_opacity > 0,
                notes=(
                    "Frequency-separated specular shine control, tear-trough shadow & dark-circle "
                    "neutralization, and nasolabial crease softening with preserved pores"
                ),
            ),
            LayerPlan(
                name="Guided Skin Frequency Balance",
                kind="retouch_skin",
                opacity=round(min(0.94, smoothing_strength * 0.94), 2),
                visible=has_faces and smoothing_strength > 0,
                notes=(
                    "Face-scale adaptive multi-band skin balance; fine texture retention="
                    f"{texture_keep:.2f}; no liquify or face synthesis"
                ),
            ),
            LayerPlan(
                name="Adaptive Face Light & Warmth" if vivid else "Local Dodge - Under Eye & Backlit Face",
                kind="dodge_burn",
                opacity=round(lighting_opacity, 2),
                visible=has_faces and lighting_opacity > 0,
                notes=(
                    "Individual face exposure, warm skin tones, and lip color"
                    if vivid
                    else "Feathered landmark masks and low-strength gamma curves"
                ),
            ),
            LayerPlan(
                name="Pose-Constrained Body Skin",
                kind="body_skin",
                opacity=round(body_skin_opacity, 2),
                visible=body_result.skin_poses > 0,
                notes=(
                    f"{body_result.skin_poses} visible body skin regions; "
                    "pose limb capsules, person mattes and skin chroma; texture retained"
                ),
            ),
            LayerPlan(
                name="Opt-in Body Geometry",
                kind="body_reshape",
                opacity=round(body_reshape_opacity, 2),
                visible=body_result.reshaped_poses > 0,
                notes=(
                    f"{body_result.reshaped_poses} poses locally warped; bounded head, "
                    "shoulder, waist, hip, arm and leg proportions; no anatomy synthesis"
                ),
            ),
            LayerPlan(
                name="Eye, Teeth, Lip & Brow Detail",
                kind="facial_features",
                opacity=round(feature_opacity, 2),
                visible=has_faces and feature_opacity > 0,
                notes=(
                    "Landmark and color-gated eye whites, inner-mouth teeth, "
                    "lips and eyebrows; no facial geometry changes"
                ),
            ),
            LayerPlan(
                name="Manual Makeup & Contour",
                kind="facial_features",
                opacity=round(makeup_opacity, 2),
                visible=has_faces and makeup_opacity > 0,
                notes=(
                    "Texture-preserving lipstick, blush, eyelid shading and nose/cheek contour "
                    "using Soft Light & Multiply with lip-crease and eye-lash guards"
                ),
            ),
            LayerPlan(
                name="Opt-in Facial Geometry",
                kind="face_reshape",
                opacity=round(reshape_opacity, 2),
                visible=has_faces and reshape_opacity > 0,
                notes=(
                    "Single-remap local eye, nose, mouth, jaw, cheekbone, chin, face-scale, "
                    "smile-lift, hairline and eye-distance warps; adult preset required"
                ),
            ),
            LayerPlan(
                name="Manual Liquify & Freeze",
                kind="face_reshape",
                opacity=1.0,
                visible=bool(preset.adjustments.liquify_strokes),
                notes=(
                    f"{len(preset.adjustments.liquify_strokes)} manual liquify stroke(s), "
                    f"{len(preset.adjustments.liquify_freeze_strokes)} freeze mask stroke(s)"
                ),
            ),
            LayerPlan(
                name="Hairline & Outer Stray Hair Cleanup",
                kind="retouch_detail",
                opacity=max(
                    details.flyaway_removal.strength if details.flyaway_removal.enabled else 0.0,
                    details.outer_flyaway_removal.strength if details.outer_flyaway_removal.enabled else 0.0,
                ),
                visible=(flyaway_candidates + outer_flyaway_candidates) > 0,
                notes=(
                    f"{flyaway_candidates} forehead & {outer_flyaway_candidates} outer-silhouette "
                    "stray candidates; dense hair and architecture excluded"
                ),
            ),
            LayerPlan(
                name="Natural Teeth Whitening",
                kind="retouch_detail",
                opacity=details.teeth_whitening.strength,
                visible=teeth_faces > 0,
                notes=(
                    f"Visible tooth regions refined on {teeth_faces} face(s); closed or "
                    "toothless mouths skipped; lips and gingiva excluded; lift capped at 238"
                ),
            ),
            LayerPlan(
                name="Existing Catchlight Enhancement",
                kind="retouch_detail",
                opacity=details.catchlight.strength,
                visible=catchlight_eyes > 0,
                notes=(
                    f"Positive-only local iris lift on {catchlight_eyes} eye(s); original "
                    "catchlights retained; no eye synthesis and value capped at 244"
                ),
            ),
            LayerPlan(
                name=f"Color Grade ({preset.name})",
                kind="color_grade",
                opacity=1.0,
                notes=(
                    "Local person segmentation guides deeper background tones and cooler blues"
                    if vivid
                    else "Preset tonal curve and warmth pass"
                ),
            ),
        ]
        return EngineResult(
            image=Image.fromarray(output, mode="RGB"),
            layers=layers,
            blemish_candidates=candidate_count,
            parsed_by_face=parsed_by_face,
            working_mask_by_face=working_mask_by_face,
            whitening_curves=whitening_curves,
            demographics_by_face=demographics_by_face,
        )

    def apply_combined_geometry_array(
        self,
        image: NDArray[np.uint8] | NDArray[np.float32],
        preset: PresetConfig,
        faces: list[AnalyzedFace],
        *,
        bodies: list[BodyPose] | None = None,
        associations: dict[int, int] | None = None,
        roi_bounds: tuple[int, int, int, int] | None = None,
        image_origin: tuple[int, int] = (0, 0),
        full_size: tuple[int, int] | None = None,
        parsed_by_face: dict[int, tuple[tuple[int, int, int, int], FaceParsingMaps]] | None = None,
        displacement_out: list[DisplacementPatch] | None = None,
        demographics_by_face: dict[int, FaceDemographics] | None = None,
    ) -> tuple[NDArray[np.uint8] | NDArray[np.float32], int, float, float]:
        """Compose body, facial, and manual liquify warps into a single cv2.remap pass."""
        full_w, full_h = full_size if full_size is not None else (image.shape[1], image.shape[0])
        overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
        local_strengths = [
            preset.strengths.model_copy(update=local.strength_updates())
            for local in overrides.values()
        ]
        reshaped_bodies = 0
        body_reshape_opacity = 0.0
        face_reshape_opacity = 0.0

        ai_dx: NDArray[np.float32] | None = None
        ai_dy: NDArray[np.float32] | None = None
        ai_affected: NDArray[np.float32] | None = None
        ai_bounds: tuple[int, int, int, int] = roi_bounds if roi_bounds is not None else (0, 0, full_w, full_h)
        body_person_matte: NDArray[np.float32] | None = None

        if not preset.child_safe:
            body_reshape_opacity = max(
                (
                    body_geometry_strength(s)
                    for s in [preset.strengths, *local_strengths]
                    if s.allow_body_reshape
                ),
                default=0.0,
            )
            if body_reshape_opacity > 0:
                if bodies is None:
                    analysis_img = (
                        image if image.dtype == np.uint8 else np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
                    )
                    resolved_bodies = self.analyze_bodies(analysis_img)
                else:
                    resolved_bodies = sorted(bodies, key=lambda body: body.center_x)
                resolved_assoc = associations if associations else associate_bodies_to_faces(resolved_bodies, faces)
                ai_dx = np.zeros((full_h, full_w), dtype=np.float32)
                ai_dy = np.zeros((full_h, full_w), dtype=np.float32)
                ai_affected = np.zeros((full_h, full_w), dtype=np.float32)
                ai_bounds = (0, 0, full_w, full_h)
                for body_index, pose in enumerate(resolved_bodies):
                    face_index = resolved_assoc.get(body_index)
                    strengths = preset.strengths
                    local_ov = overrides.get(face_index) if face_index is not None else None
                    explicit_keys: set[str] = set()
                    role_override = None
                    if local_ov is not None:
                        vals = local_ov.strength_updates()
                        vals.pop("allow_face_reshape", None)
                        role_override = local_ov.subject_role_override
                        explicit_keys = set(vals.keys())
                        if vals:
                            strengths = strengths.model_copy(update=vals)
                    if (
                        face_index is not None
                        and demographics_by_face is not None
                        and face_index in demographics_by_face
                    ):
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
                    built = build_body_geometry_warp((full_h, full_w), pose, strengths)
                    if built is not None:
                        bdx, bdy, baff = built
                        ai_dx += bdx
                        ai_dy += bdy
                        np.maximum(ai_affected, baff, out=ai_affected)
                        if np.any(baff > 0.0001):
                            reshaped_bodies += 1
                            if pose.segmentation is not None and pose.segmentation.shape == (full_h, full_w):
                                if body_person_matte is None:
                                    body_person_matte = pose.segmentation.astype(np.float32).copy()
                                else:
                                    np.maximum(body_person_matte, pose.segmentation.astype(np.float32), out=body_person_matte)
                if reshaped_bodies == 0:
                    ai_dx = None
                    ai_dy = None
                    ai_affected = None
                    ai_bounds = roi_bounds if roi_bounds is not None else (0, 0, full_w, full_h)

            face_plans: list[tuple[int, AnalyzedFace, RetouchStrengths, tuple[int, int, int, int]]] = []
            for face_index, face in enumerate(faces):
                local_overrides = overrides.get(face_index)
                strengths = preset.strengths
                explicit_keys = set()
                role_override = None
                if local_overrides is not None:
                    ov_dict = local_overrides.model_dump(exclude_none=True)
                    role_override = ov_dict.pop("subject_role_override", None)
                    explicit_keys = set(ov_dict.keys())
                    if ov_dict:
                        strengths = strengths.model_copy(update=ov_dict)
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
                        age_group="child" if role_override == "child" else ("senior" if role_override == "senior" else "adult"),
                        gender_hint="male" if role_override == "male" else ("female" if role_override == "female" else "neutral"),
                        source="manual-override",
                    )
                    strengths = adapt_strengths_for_demographics(
                        strengths.model_copy(update={"auto_subject_adaptation": True}),
                        demo,
                        explicit_override_keys=explicit_keys,
                    )
                if not strengths.allow_face_reshape:
                    continue
                op = face_geometry_strength(strengths)
                if op <= 0:
                    continue
                face_reshape_opacity = max(face_reshape_opacity, op)
                cx0, cy0, cx1, cy1 = face_geometry_bounds(face, (full_h, full_w))
                if cx1 <= cx0 or cy1 <= cy0:
                    continue
                if roi_bounds is not None and not _boxes_overlap((cx0, cy0, cx1, cy1), roi_bounds):
                    continue
                face_plans.append((face_index, face, strengths, (cx0, cy0, cx1, cy1)))

            if face_plans:
                compute_bounds: tuple[int, int, int, int]
                if ai_dx is None:
                    plan_union = (
                        min(b[0] for _, _, _, b in face_plans),
                        min(b[1] for _, _, _, b in face_plans),
                        max(b[2] for _, _, _, b in face_plans),
                        max(b[3] for _, _, _, b in face_plans),
                    )
                    if roi_bounds is not None:
                        ai_bounds = roi_bounds
                        compute_bounds = (
                            min(roi_bounds[0], plan_union[0]),
                            min(roi_bounds[1], plan_union[1]),
                            max(roi_bounds[2], plan_union[2]),
                            max(roi_bounds[3], plan_union[3]),
                        )
                    else:
                        ai_bounds = plan_union
                        compute_bounds = plan_union
                    ah = compute_bounds[3] - compute_bounds[1]
                    aw = compute_bounds[2] - compute_bounds[0]
                    ai_dx = np.zeros((ah, aw), dtype=np.float32)
                    ai_dy = np.zeros((ah, aw), dtype=np.float32)
                    ai_affected = np.zeros((ah, aw), dtype=np.float32)
                else:
                    compute_bounds = ai_bounds
                has_face_parsing = bool(
                    self.vision_suite is not None
                    and self.vision_suite.manager.resolve_slot_candidates("face_parsing")
                )
                ox_img, oy_img = image_origin
                for face_index, face, strengths, (fx0, fy0, fx1, fy1) in face_plans:
                    # Jaw smoothing uses a reduced grid. Its sampling phase must
                    # depend only on this face, never on the viewport or other faces.
                    face_region = np.s_[
                        fy0 - compute_bounds[1] : fy1 - compute_bounds[1],
                        fx0 - compute_bounds[0] : fx1 - compute_bounds[0],
                    ]
                    rigid_protect: NDArray[np.float32] | None = None
                    parsed_g: FaceParsingMaps | None = None
                    px0 = py0 = px1 = py1 = 0
                    if parsed_by_face is not None and face_index in parsed_by_face:
                        (px0, py0, px1, py1), parsed_g = parsed_by_face[face_index]
                    elif has_face_parsing and self.vision_suite is not None:
                        px0, py0, px1, py1 = self.vision_suite.face_parsing_crop_bounds(face, (full_h, full_w))
                        lx0, ly0 = px0 - ox_img, py0 - oy_img
                        lx1, ly1 = px1 - ox_img, py1 - oy_img
                        if lx0 >= 0 and ly0 >= 0 and lx1 <= image.shape[1] and ly1 <= image.shape[0] and lx1 > lx0 and ly1 > ly0:
                            sub_img = image[ly0:ly1, lx0:lx1]
                            sub_u8 = (
                                sub_img
                                if sub_img.dtype == np.uint8
                                else np.rint(np.clip(sub_img, 0.0, 1.0) * 255.0).astype(np.uint8)
                            )
                            parsed_g = self.vision_suite.predict_face_parsing_for_crop(sub_u8)
                    if parsed_g is not None and float(parsed_g.eyeglass_frame.max()) > 0.25:
                        # Shield rigid eyeglass rims from bending during eye_size / contour warps.
                        pad_r = max(3, min(18, round(face.face_height * 0.014)))
                        rim_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_r * 2 + 1, pad_r * 2 + 1))
                        rim_hard = (parsed_g.eyeglass_frame > 0.25).astype(np.uint8) * 255
                        rim_soft = (
                            cv2.GaussianBlur(cv2.dilate(rim_hard, rim_k), (0, 0), max(1.5, pad_r * 0.65)).astype(
                                np.float32
                            )
                            / 255.0
                        )
                        rigid_protect = np.zeros((fy1 - fy0, fx1 - fx0), dtype=np.float32)
                        ix0, iy0 = max(px0, fx0), max(py0, fy0)
                        ix1, iy1 = min(px1, fx1), min(py1, fy1)
                        if ix1 > ix0 and iy1 > iy0:
                            rigid_protect[iy0 - fy0 : iy1 - fy0, ix0 - fx0 : ix1 - fx0] = rim_soft[
                                iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0
                            ]
                    accumulate_face_reshape_displacement(
                        ai_dx[face_region],
                        ai_dy[face_region],
                        ai_affected[face_region],
                        face.landmarks,
                        strengths,
                        offset=(fx0, fy0),
                        rigid_protect_mask=rigid_protect,
                        pose_matrix=face.pose_matrix,
                    )
                if compute_bounds != ai_bounds:
                    sx0 = ai_bounds[0] - compute_bounds[0]
                    sy0 = ai_bounds[1] - compute_bounds[1]
                    sx1 = ai_bounds[2] - compute_bounds[0]
                    sy1 = ai_bounds[3] - compute_bounds[1]
                    ai_dx = np.ascontiguousarray(ai_dx[sy0:sy1, sx0:sx1])
                    ai_dy = np.ascontiguousarray(ai_dy[sy0:sy1, sx0:sx1])
                    ai_affected = np.ascontiguousarray(ai_affected[sy0:sy1, sx0:sx1])

        manual_strokes = preset.adjustments.liquify_strokes
        man_patch = (
            build_manual_liquify_displacement(
                (full_w, full_h),
                manual_strokes,
                preset.adjustments.liquify_freeze_strokes,
                roi_bounds=roi_bounds,
            )
            if manual_strokes
            else None
        )

        if ai_dx is None and man_patch is None:
            return image, reshaped_bodies, body_reshape_opacity, face_reshape_opacity

        ox, oy = image_origin
        matte_for_image: NDArray[np.float32] | None = None
        if reshaped_bodies > 0 and body_person_matte is not None:
            ih, iw = image.shape[:2]
            if (
                oy >= 0
                and ox >= 0
                and oy + ih <= body_person_matte.shape[0]
                and ox + iw <= body_person_matte.shape[1]
            ):
                sliced_matte = body_person_matte[oy : oy + ih, ox : ox + iw]
                if sliced_matte.shape == (ih, iw):
                    matte_for_image = sliced_matte

        def _bounds_in_image(bounds: tuple[int, int, int, int]) -> bool:
            return (
                0 <= bounds[0] < bounds[2] <= image.shape[1]
                and 0 <= bounds[1] < bounds[3] <= image.shape[0]
            )

        if ai_dx is not None and man_patch is None:
            local_bounds = (
                ai_bounds[0] - ox,
                ai_bounds[1] - oy,
                ai_bounds[2] - ox,
                ai_bounds[3] - oy,
            )
            if displacement_out is not None:
                displacement_out.append(DisplacementPatch(bounds=ai_bounds, dx=ai_dx, dy=ai_dy, affected=ai_affected))
            if matte_for_image is not None and _bounds_in_image(local_bounds):
                warped = render_background_locked_warp(
                    image,
                    ai_dx,
                    ai_dy,
                    ai_affected,
                    matte_for_image,
                    bounds=local_bounds,
                    inpainter=self.inpainter,
                )
            else:
                warped = apply_displacement_single_remap(
                    image, ai_dx, ai_dy, ai_affected, bounds=local_bounds,
                )
            return warped, reshaped_bodies, body_reshape_opacity, face_reshape_opacity

        if ai_dx is None and man_patch is not None:
            local_bounds = (
                man_patch.bounds[0] - ox,
                man_patch.bounds[1] - oy,
                man_patch.bounds[2] - ox,
                man_patch.bounds[3] - oy,
            )
            if displacement_out is not None:
                displacement_out.append(man_patch)
            warped = apply_displacement_single_remap(
                image, man_patch.dx, man_patch.dy, man_patch.affected, bounds=local_bounds,
            )
            return warped, reshaped_bodies, body_reshape_opacity, face_reshape_opacity

        assert ai_dx is not None and ai_dy is not None and ai_affected is not None and man_patch is not None
        # Union bounding box of AI warp and manual liquify in full-image coordinates
        ux0 = min(ai_bounds[0], man_patch.bounds[0])
        uy0 = min(ai_bounds[1], man_patch.bounds[1])
        ux1 = max(ai_bounds[2], man_patch.bounds[2])
        uy1 = max(ai_bounds[3], man_patch.bounds[3])
        if roi_bounds is not None:
            ux0, uy0, ux1, uy1 = roi_bounds
        uw, uh = ux1 - ux0, uy1 - uy0
        full_ai_dx = np.zeros((uh, uw), dtype=np.float32)
        full_ai_dy = np.zeros((uh, uw), dtype=np.float32)
        full_ai_aff = np.zeros((uh, uw), dtype=np.float32)

        ax0, ay0 = max(ux0, ai_bounds[0]), max(uy0, ai_bounds[1])
        ax1, ay1 = min(ux1, ai_bounds[2]), min(uy1, ai_bounds[3])
        if ax1 > ax0 and ay1 > ay0:
            full_ai_dx[ay0 - uy0:ay1 - uy0, ax0 - ux0:ax1 - ux0] = ai_dx[
                ay0 - ai_bounds[1]:ay1 - ai_bounds[1], ax0 - ai_bounds[0]:ax1 - ai_bounds[0]
            ]
            full_ai_dy[ay0 - uy0:ay1 - uy0, ax0 - ux0:ax1 - ux0] = ai_dy[
                ay0 - ai_bounds[1]:ay1 - ai_bounds[1], ax0 - ai_bounds[0]:ax1 - ai_bounds[0]
            ]
            full_ai_aff[ay0 - uy0:ay1 - uy0, ax0 - ux0:ax1 - ux0] = ai_affected[
                ay0 - ai_bounds[1]:ay1 - ai_bounds[1], ax0 - ai_bounds[0]:ax1 - ai_bounds[0]
            ]

        full_man_dx = np.zeros((uh, uw), dtype=np.float32)
        full_man_dy = np.zeros((uh, uw), dtype=np.float32)
        full_man_aff = np.zeros((uh, uw), dtype=np.float32)
        mx0, my0 = max(ux0, man_patch.bounds[0]), max(uy0, man_patch.bounds[1])
        mx1, my1 = min(ux1, man_patch.bounds[2]), min(uy1, man_patch.bounds[3])
        if mx1 > mx0 and my1 > my0:
            full_man_dx[my0 - uy0:my1 - uy0, mx0 - ux0:mx1 - ux0] = man_patch.dx[
                my0 - man_patch.bounds[1]:my1 - man_patch.bounds[1], mx0 - man_patch.bounds[0]:mx1 - man_patch.bounds[0]
            ]
            full_man_dy[my0 - uy0:my1 - uy0, mx0 - ux0:mx1 - ux0] = man_patch.dy[
                my0 - man_patch.bounds[1]:my1 - man_patch.bounds[1], mx0 - man_patch.bounds[0]:mx1 - man_patch.bounds[0]
            ]
            full_man_aff[my0 - uy0:my1 - uy0, mx0 - ux0:mx1 - ux0] = man_patch.affected[
                my0 - man_patch.bounds[1]:my1 - man_patch.bounds[1], mx0 - man_patch.bounds[0]:mx1 - man_patch.bounds[0]
            ]

        total_dx, total_dy = compose_inverse_displacements(full_ai_dx, full_ai_dy, full_man_dx, full_man_dy)
        total_aff = np.maximum(full_ai_aff, full_man_aff)
        if displacement_out is not None:
            displacement_out.append(
                DisplacementPatch(bounds=(ux0, uy0, ux1, uy1), dx=total_dx, dy=total_dy, affected=total_aff)
            )
        local_bounds = (ux0 - ox, uy0 - oy, ux1 - ox, uy1 - oy)
        if matte_for_image is not None and _bounds_in_image(local_bounds):
            warped_ai = render_background_locked_warp(
                image,
                full_ai_dx,
                full_ai_dy,
                full_ai_aff,
                matte_for_image,
                bounds=local_bounds,
                inpainter=self.inpainter,
            )
            warped = apply_displacement_single_remap(
                warped_ai, full_man_dx, full_man_dy, full_man_aff, bounds=local_bounds,
            )
        else:
            warped = apply_displacement_single_remap(image, total_dx, total_dy, total_aff, bounds=local_bounds)
        return warped, reshaped_bodies, body_reshape_opacity, face_reshape_opacity

    def apply_geometry_pass(
        self,
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        faces: list[AnalyzedFace] | None = None,
        bodies: list[BodyPose] | None = None,
        roi_bounds: tuple[int, int, int, int] | None = None,
        parsed_by_face: dict[int, tuple[tuple[int, int, int, int], FaceParsingMaps]] | None = None,
    ) -> tuple[Image.Image, int, float, float]:
        """Apply bounded body/face geometry warps and manual liquify on already-retouched pixels."""
        rgb_image = image.convert("RGB")
        if preset.child_safe and not preset.adjustments.liquify_strokes:
            return rgb_image, 0, 0.0, 0.0
        output = np.asarray(rgb_image, dtype=np.uint8)
        if faces is None:
            faces = self.restore_faces(output, face_summary)
        faces = sorted(faces, key=lambda face: (face.bounds[0] + face.bounds[2]) / 2)
        warped, reshaped_bodies, body_op, face_op = self.apply_combined_geometry_array(
            output,
            preset,
            faces,
            bodies=bodies,
            roi_bounds=roi_bounds,
            image_origin=(0, 0),
            full_size=(output.shape[1], output.shape[0]),
            parsed_by_face=parsed_by_face,
        )
        return Image.fromarray(warped, mode="RGB"), reshaped_bodies, body_op, face_op


def _warp_landmarks(landmarks: NDArray[np.float32], patch: DisplacementPatch) -> NDArray[np.float32]:
    """Solve destination + inverse_offset(destination) = source at each landmark."""
    if not len(landmarks):
        return landmarks.copy()
    offset = np.asarray(patch.bounds[:2], dtype=np.float32)
    source = landmarks[:, :2] - offset
    target = source.copy()
    for _ in range(8):
        coords = np.ascontiguousarray(target[:, None, :], dtype=np.float32)
        active = cv2.remap(patch.affected, coords, None, cv2.INTER_NEAREST)[:, 0] > 1e-4
        next_target = source.copy()
        for axis, field_map in enumerate((patch.dx, patch.dy)):
            delta = cv2.remap(field_map, coords, None, cv2.INTER_LINEAR)[:, 0]
            next_target[active, axis] -= delta[active]
        if np.max(np.abs(next_target - target)) < 1 / 32:
            target = next_target
            break
        target = next_target
    result = landmarks.copy()
    result[:, :2] += target - source
    return result


def warp_analyzed_faces(
    faces: list[AnalyzedFace],
    patch: DisplacementPatch,
) -> list[AnalyzedFace]:
    """Move all pixel-space face data while preserving measured pose and blendshapes."""
    warped_faces: list[AnalyzedFace] = []
    for face in faces:
        new_mask = warp_mask_by_displacement(face.skin_mask, patch)
        bx, by, bw, bh = cv2.boundingRect((new_mask > 24).astype(np.uint8))
        new_bounds = (bx, by, bx + bw, by + bh) if bw > 0 and bh > 0 else face.bounds
        warped_faces.append(
            replace(
                face,
                landmarks=_warp_landmarks(face.landmarks, patch),
                skin_mask=new_mask,
                bounds=new_bounds,
            )
        )
    return warped_faces


def _recover_three_channel_deadwhite_neural(
    image: RGBImage,
    faces: list[AnalyzedFace],
    *,
    subject_matte: NDArray[np.float32] | None,
    highlights_slider: float,
    inpainter: Any,
) -> RGBImage:
    """Synthesize missing lace/fabric/skin texture in 3-channel dead-white blowouts via 1:1 tiled LaMa/MI-GAN."""
    inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None)
    if not callable(inpaint_tiles_fn):
        return image

    h, w = image.shape[:2]
    if h < 32 or w < 32:
        return image

    dead_white = np.min(image, axis=-1) >= 251
    if subject_matte is not None and subject_matte.shape == (h, w):
        dead_white = dead_white & (subject_matte >= 0.45)

    total_dead = int(np.count_nonzero(dead_white))
    # Skip if none, or if >3.5% of frame is pure white (e.g. intentional high-key white studio backdrop)
    if total_dead < 12 or total_dead > int(h * w * 0.035):
        return image

    # Protect pinpoint eye catchlights on all detected faces
    eye_guard = np.zeros((h, w), dtype=np.uint8)
    for face in faces:
        lm = face.landmarks
        if len(lm) >= 468:
            for e_ids in (
                (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
                (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),
            ):
                hull = cv2.convexHull(np.rint(lm[list(e_ids)]).astype(np.int32))
                cv2.fillConvexPoly(eye_guard, hull, 255)
    if np.any(eye_guard):
        dead_white = dead_white & (eye_guard == 0)

    cand_u8 = dead_white.astype(np.uint8)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
    if num_lbl <= 1:
        return image

    max_island = min(int(h * w * 0.015), 24_000)
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    luma_u8 = np.mean(image, axis=-1).astype(np.float32)
    approved = np.zeros((h, w), dtype=np.uint8)

    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 12 or area > max_island:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        sx0, sy0 = max(0, bx - 5), max(0, by - 5)
        sx1, sy1 = min(w, bx + bw + 5), min(h, by + bh + 5)
        comp = (labels[sy0:sy1, sx0:sx1] == lbl).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_k) - comp) > 0
        if int(np.count_nonzero(ring)) < 8:
            continue
        ring_med = float(np.median(luma_u8[sy0:sy1, sx0:sx1][ring]))
        if 155.0 <= ring_med <= 249.5:
            approved[sy0:sy1, sx0:sx1] = np.maximum(approved[sy0:sy1, sx0:sx1], comp * 255)

    if not np.any(approved):
        return image

    inpaint_mask = cv2.dilate(approved, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if np.any(eye_guard):
        inpaint_mask[eye_guard > 0] = 0

    synthesized = inpaint_tiles_fn(image, inpaint_mask, 4.0)
    strength = float(np.clip((abs(highlights_slider) - 15.0) / 75.0, 0.20, 0.88))
    alpha = (cv2.GaussianBlur(inpaint_mask.astype(np.float32) / 255.0, (0, 0), 1.4) * strength)[..., None]
    out_f = image.astype(np.float32) * (1.0 - alpha) + synthesized.astype(np.float32) * alpha
    return np.rint(np.clip(out_f, 0.0, 255.0)).astype(np.uint8)
