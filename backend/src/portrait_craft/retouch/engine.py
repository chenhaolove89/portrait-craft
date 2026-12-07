"""Staged local portrait retouching engine with child-safe defaults."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.edit_settings import BrushStroke, PortraitMask
from portrait_craft.core.models import (
    FaceDetectionSummary,
    LayerPlan,
    PresetConfig,
    RetouchStrengths,
    SessionToneTarget,
)
from portrait_craft.retouch.body import (
    BodyRetouchResult,
    apply_body_retouch,
    body_geometry_strength,
    body_processing_requested,
)
from portrait_craft.retouch.brush import correct_mask
from portrait_craft.retouch.clothing import apply_clothing_dewrinkle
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
from portrait_craft.retouch.geometry import apply_face_reshape
from portrait_craft.retouch.identity import apply_session_tone_consistency
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter
from portrait_craft.retouch.lighting import apply_local_lighting, estimate_background_luma
from portrait_craft.retouch.look import apply_vivid_face_light, vivid_skin_mask
from portrait_craft.retouch.portrait_specials import (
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
from portrait_craft.retouch.skin_tone import (
    apply_adaptive_skin_tone,
    detect_makeup_and_contour_mask,
)
from portrait_craft.retouch.tonal_math import rgb_to_lab


@dataclass(slots=True)
class EngineResult:
    image: Image.Image
    layers: list[LayerPlan]
    blemish_candidates: int


MaskPreview = tuple[PortraitMask, Mask]


def face_crop_bounds(face: AnalyzedFace, image_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = face.bounds
    pad_x = round((x1 - x0) * 0.14)
    pad_y = round((y1 - y0) * 0.14)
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


def _face_cache_key(
    face_index: int,
    strengths: RetouchStrengths,
    face_light_strength: float,
    preset: PresetConfig,
    use_detail_teeth: bool,
    background_luma: float,
    session_target: SessionToneTarget | None = None,
) -> tuple[object, ...]:
    s = strengths
    details = preset.adjustments.facial_details
    corr = preset.adjustments.mask_corrections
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
        preset.look,
        preset.child_safe,
        round(face_light_strength, 4),
        round(background_luma, 4),
        use_detail_teeth,
        target_sig,
        s.skin_smoothing,
        s.skin_whitening,
        s.skin_tone_unify,
        s.blemish_removal,
        s.shine_removal,
        s.eye_bag_removal,
        s.nasolabial_fold,
        s.fine_wrinkle_removal,
        s.smile_line_sculpt,
        s.under_eye_cleanup,
        s.dodge_burn,
        s.warmth_shift,
        s.shadow_lift,
        s.preserve_texture,
        s.eye_white,
        s.teeth_whitening,
        s.lip_color,
        s.eyebrow_detail,
        s.eye_size,
        s.nose_width,
        s.mouth_width,
        s.jaw_slim,
        s.allow_face_reshape,
        s.underarm_cleanup,
        s.clothing_dewrinkle,
        details.flyaway_removal.enabled,
        details.flyaway_removal.strength,
        details.outer_flyaway_removal.enabled,
        details.outer_flyaway_removal.strength,
        details.teeth_whitening.enabled,
        details.teeth_whitening.strength,
        details.catchlight.enabled,
        details.catchlight.strength,
        tuple((st.mode, st.size, st.feather, st.flow, tuple(st.points)) for st in corr.skin),
        tuple((st.mode, st.size, st.feather, st.flow, tuple(st.points)) for st in corr.hairline),
    )


class LocalRetouchEngine:
    """Runs all portrait understanding and retouching stages on local CPU resources."""

    def __init__(
        self,
        face_analyzer: FaceAnalyzer | None = None,
        body_analyzer: BodyAnalyzer | None = None,
        inpainter: OptionalOnnxLamaInpainter | None = None,
    ) -> None:
        self.face_analyzer = face_analyzer or MediaPipeFaceAnalyzer()
        self.body_analyzer = body_analyzer or MediaPipeBodyAnalyzer()
        self.inpainter = inpainter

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
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        faces: list[AnalyzedFace] | None = None,
        bodies: list[BodyPose] | None = None,
        mask_preview: MaskPreview | None = None,
        apply_geometry: bool = True,
        roi_bounds: tuple[int, int, int, int] | None = None,
        background_luma_override: float | None = None,
        face_crop_cache: dict[tuple[object, ...], RGBImage] | None = None,
        body_result_override: BodyRetouchResult | None = None,
        subject_matte: NDArray[np.float32] | None = None,
        clothing_matte: NDArray[np.float32] | None = None,
        session_tone_targets: Sequence[SessionToneTarget] | None = None,
    ) -> EngineResult:
        rgb_image = image.convert("RGB")
        source = np.asarray(rgb_image, dtype=np.uint8)
        if faces is None:
            faces = self.restore_faces(source, face_summary)

        output = source.copy()
        vivid = preset.look == "vivid"
        overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
        faces = sorted(faces, key=lambda face: (face.bounds[0] + face.bounds[2]) / 2)
        local_strengths = [
            preset.strengths.model_copy(update=local.model_dump(exclude_none=True))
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
        if body_result_override is not None:
            body_result = body_result_override
            output = body_result.image.copy()
        elif body_requested:
            resolved_bodies = self.analyze_bodies(source) if resolved_bodies is None else sorted(
                resolved_bodies,
                key=lambda body: body.center_x,
            )
            associations = associate_bodies_to_faces(resolved_bodies, faces)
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
        flyaway_candidates = 0
        outer_flyaway_candidates = 0
        teeth_faces = 0
        catchlight_eyes = 0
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
        can_cache_face_crops = (
            face_crop_cache is not None
            and mask_preview is None
            and not body_geom_requested
        )
        body_skin_sig = (
            preset.strengths.body_skin_smoothing,
            preset.strengths.body_skin_evenness,
            preset.strengths.underarm_cleanup,
            preset.strengths.clothing_dewrinkle,
            tuple(
                (
                    edit.face_index,
                    edit.overrides.body_skin_smoothing,
                    edit.overrides.body_skin_evenness,
                    edit.overrides.underarm_cleanup,
                    edit.overrides.clothing_dewrinkle,
                )
                for edit in preset.face_edits
            ),
        ) if (body_result.skin_poses > 0 or clothing_dewrinkle_requested) else ()
        tone_target_by_face = {
            t.face_index: t for t in (session_tone_targets or ())
        }
        resolved: list[tuple[RetouchStrengths, float]] = []
        for face_index, face in enumerate(faces):
            local_overrides = overrides.get(face_index)
            strengths = preset.strengths
            if local_overrides is not None:
                strengths = strengths.model_copy(
                    update=local_overrides.model_dump(exclude_none=True),
                )
            face_light_strength = max(strengths.dodge_burn, strengths.shadow_lift)
            if local_overrides is not None and local_overrides.dodge_burn is not None:
                # The person-specific face-light slider replaces both local light controls.
                # Global shadow recovery remains a separate, full-image grading operation.
                face_light_strength = local_overrides.dodge_burn
                strengths = strengths.model_copy(update={"shadow_lift": 0.0})
            use_detail_teeth = details.teeth_whitening.enabled and (
                local_overrides is None or local_overrides.teeth_whitening is None
            )
            if use_detail_teeth and strengths.teeth_whitening:
                # The detail pack replaces global whitening for faces without an override.
                strengths = strengths.model_copy(update={"teeth_whitening": 0.0})
            resolved.append((strengths, face_light_strength))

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
                    ),
                    False,
                    body_skin_sig,
                )
                cached_crop = face_crop_cache.get(cache_key)
                if cached_crop is not None and cached_crop.shape == (cy1 - cy0, cx1 - cx0, 3):
                    output[cy0:cy1, cx0:cx1] = cached_crop
                    continue

            crop = output[cy0:cy1, cx0:cx1].copy()
            mask = face.skin_mask[cy0:cy1, cx0:cx1]
            local_landmarks = face.landmarks - np.array([cx0, cy0], dtype=np.float32)
            if vivid:
                mask = vivid_skin_mask(crop, mask, local_landmarks)
            mask = corrected_face_skin(
                mask, local_landmarks, corrections.skin, source_size, (cx0, cy0),
            )
            guards = build_accessory_guards(crop, local_landmarks, mask)
            working_mask = guards.working_skin_mask
            face_width = effective_face_width(local_landmarks, working_mask)
            makeup_guard = detect_makeup_and_contour_mask(
                rgb_to_lab(crop), local_landmarks, working_mask, face_width,
            )

            flyaways = remove_flyaways(
                crop,
                local_landmarks,
                enabled=details.flyaway_removal.enabled,
                strength=details.flyaway_removal.strength,
                edit_mask=partial(
                    correct_mask, strokes=corrections.hairline,
                    size=source_size, origin=(cx0, cy0),
                ) if corrections.hairline else None,
            )
            if mask_preview is not None and in_roi:
                target, destination = mask_preview
                area = destination[cy0:cy1, cx0:cx1]
                np.maximum(area, working_mask if target == "skin" else flyaways.mask, out=area)
            flyaway_candidates += flyaways.candidates
            crop = flyaways.image
            blemishes = remove_blemishes(
                crop,
                working_mask,
                strength=strengths.blemish_removal,
                child_safe=preset.child_safe,
                inpainter=self.inpainter,
            )
            candidate_count += blemishes.candidate_count
            crop = blemishes.image
            special_limit = 0.45 if preset.child_safe else 1.0
            if strengths.shine_removal > 0:
                crop = remove_facial_shine(
                    crop,
                    working_mask,
                    local_landmarks,
                    strength=strengths.shine_removal * special_limit,
                    nose_highlight_mask=makeup_guard.nose_highlight_mask,
                )
            eff_eye_wrinkle = max(strengths.fine_wrinkle_removal, strengths.eye_bag_removal * 0.85)
            if max(strengths.eye_bag_removal, strengths.fine_wrinkle_removal) > 0:
                crop = reduce_eye_bags(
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
                crop = soften_nasolabial_folds(
                    crop,
                    local_landmarks,
                    working_mask,
                    strength=strengths.nasolabial_fold * special_limit,
                    smile_line_strength=eff_smile * special_limit,
                    anatomy_protect_map=guards.anatomy_protect_mask,
                    dimple_protect_map=guards.dimple_protect_mask,
                    makeup_protect_map=makeup_guard.makeup_mask,
                )
            crop = smooth_skin(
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
            eff_whiten = min(0.25, strengths.skin_whitening) if preset.child_safe else strengths.skin_whitening
            eff_unify = min(0.35, strengths.skin_tone_unify) if preset.child_safe else strengths.skin_tone_unify
            apply_vibrance = (not preset.child_safe) and (
                max(eff_whiten, eff_unify, strengths.skin_smoothing) > 0.25
            )
            if max(eff_whiten, eff_unify) > 0.0 or apply_vibrance:
                crop = apply_adaptive_skin_tone(
                    crop,
                    local_landmarks,
                    working_mask,
                    whitening_strength=eff_whiten,
                    unify_strength=eff_unify,
                    makeup_guard=makeup_guard,
                    apply_makeup_vibrance=apply_vibrance,
                )
            if vivid:
                crop = apply_vivid_face_light(crop, local_landmarks, working_mask, strengths)
            else:
                crop = apply_local_lighting(
                    crop,
                    local_landmarks,
                    working_mask,
                    under_eye_strength=strengths.under_eye_cleanup,
                    face_light_strength=face_light_strength,
                    background_luma=background_luma,
                )
            if session_target is not None:
                crop = apply_session_tone_consistency(
                    crop,
                    working_mask,
                    session_target,
                    makeup_protect_map=makeup_guard.makeup_mask,
                    child_safe=preset.child_safe,
                )
            crop = apply_facial_features(crop, local_landmarks, strengths)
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
            )
            catchlight_eyes += catchlights.candidates
            crop = catchlights.image
            if cache_key is not None and face_crop_cache is not None:
                face_crop_cache[cache_key] = crop.copy()
            output[cy0:cy1, cx0:cx1] = crop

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
            )
            output = outer_res.image
            outer_flyaway_candidates = outer_res.candidates
            if mask_preview is not None and mask_preview[0] == "hairline":
                np.maximum(mask_preview[1], outer_res.mask, out=mask_preview[1])

        if apply_geometry and not preset.child_safe:
            if body_geom_requested:
                if resolved_bodies is None:
                    resolved_bodies = self.analyze_bodies(source)
                else:
                    resolved_bodies = sorted(resolved_bodies, key=lambda body: body.center_x)
                if not associations:
                    associations = associate_bodies_to_faces(resolved_bodies, faces)
                geom_result = apply_body_retouch(
                    output,
                    resolved_bodies,
                    associations,
                    faces,
                    preset.strengths,
                    overrides,
                    geometry_allowed=True,
                    skin_allowed=False,
                )
                output = geom_result.image
                body_result = BodyRetouchResult(
                    output,
                    skin_poses=body_result.skin_poses,
                    reshaped_poses=geom_result.reshaped_poses,
                )
            for face_index, face in enumerate(faces):
                strengths = resolved[face_index][0]
                if not strengths.allow_face_reshape:
                    continue
                if not (
                    strengths.eye_size
                    or strengths.nose_width
                    or strengths.mouth_width
                    or strengths.jaw_slim
                ):
                    continue
                cx0, cy0, cx1, cy1 = all_face_bounds[face_index]
                if cx1 <= cx0 or cy1 <= cy0:
                    continue
                if roi_bounds is not None and not _boxes_overlap((cx0, cy0, cx1, cy1), roi_bounds):
                    continue
                local_landmarks = face.landmarks - np.array([cx0, cy0], dtype=np.float32)
                crop = output[cy0:cy1, cx0:cx1].copy()
                output[cy0:cy1, cx0:cx1] = apply_face_reshape(crop, local_landmarks, strengths)

        has_faces = bool(faces)
        texture_keep = min(
            (max(0.85, strengths.preserve_texture) for strengths, _ in resolved),
            default=max(0.85, preset.strengths.preserve_texture),
        )
        lighting_opacity = max(
            (
                max(
                    strengths.under_eye_cleanup,
                    face_light_strength,
                    strengths.skin_whitening,
                    strengths.skin_tone_unify,
                    abs(strengths.warmth_shift) if vivid else 0.0,
                )
                for strengths, face_light_strength in resolved
            ),
            default=0.0,
        )
        blemish_opacity = max(
            (strengths.blemish_removal for strengths, _ in resolved),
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
                for strengths, _ in resolved
            ),
            default=0.0,
        )
        smoothing_strength = max(
            (max(strengths.skin_smoothing, strengths.fine_wrinkle_removal * 0.5) for strengths, _ in resolved),
            default=0.0,
        )
        feature_opacity = max(
            (
                max(
                    strengths.eye_white,
                    strengths.teeth_whitening,
                    strengths.lip_color,
                    strengths.eyebrow_detail,
                )
                for strengths, _ in resolved
            ),
            default=0.0,
        )
        reshape_opacity = 0.0
        if apply_geometry and not preset.child_safe:
            reshape_opacity = max(
                (
                    max(
                        abs(strengths.eye_size),
                        abs(strengths.nose_width),
                        abs(strengths.mouth_width),
                        strengths.jaw_slim,
                    )
                    for strengths, _ in resolved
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
                visible=has_faces and blemish_opacity > 0,
                notes=(
                    f"{candidate_count} small temporary-looking candidates; "
                    "dark compact moles rejected; texture-preserving inpaint"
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
                name="Opt-in Facial Geometry",
                kind="face_reshape",
                opacity=round(reshape_opacity, 2),
                visible=has_faces and reshape_opacity > 0,
                notes=(
                    "Bounded local eye, nose, mouth and jaw inverse warps; "
                    "adult preset and explicit permission required"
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
        )

    def apply_geometry_pass(
        self,
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        faces: list[AnalyzedFace] | None = None,
        bodies: list[BodyPose] | None = None,
        roi_bounds: tuple[int, int, int, int] | None = None,
    ) -> tuple[Image.Image, int, float, float]:
        """Apply bounded body/face geometry warps on already-retouched pixels."""
        rgb_image = image.convert("RGB")
        if preset.child_safe:
            return rgb_image, 0, 0.0, 0.0
        output = np.asarray(rgb_image, dtype=np.uint8).copy()
        if faces is None:
            faces = self.restore_faces(output, face_summary)
        faces = sorted(faces, key=lambda face: (face.bounds[0] + face.bounds[2]) / 2)
        overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
        local_strengths = [
            preset.strengths.model_copy(update=local.model_dump(exclude_none=True))
            for local in overrides.values()
        ]
        reshaped_bodies = 0
        body_reshape_opacity = max(
            (
                body_geometry_strength(s)
                for s in [preset.strengths, *local_strengths]
                if s.allow_body_reshape
            ),
            default=0.0,
        )
        if body_reshape_opacity > 0:
            resolved_bodies = self.analyze_bodies(output) if bodies is None else sorted(
                bodies,
                key=lambda body: body.center_x,
            )
            associations = associate_bodies_to_faces(resolved_bodies, faces)
            body_result = apply_body_retouch(
                output,
                resolved_bodies,
                associations,
                faces,
                preset.strengths,
                overrides,
                geometry_allowed=True,
                skin_allowed=False,
            )
            output = body_result.image
            reshaped_bodies = body_result.reshaped_poses

        face_reshape_opacity = 0.0
        for face_index, face in enumerate(faces):
            local_overrides = overrides.get(face_index)
            strengths = preset.strengths
            if local_overrides is not None:
                strengths = strengths.model_copy(
                    update=local_overrides.model_dump(exclude_none=True),
                )
            if not strengths.allow_face_reshape:
                continue
            face_reshape_opacity = max(
                face_reshape_opacity,
                abs(strengths.eye_size),
                abs(strengths.nose_width),
                abs(strengths.mouth_width),
                strengths.jaw_slim,
            )
            cx0, cy0, cx1, cy1 = face_crop_bounds(face, output.shape)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            if roi_bounds is not None and not _boxes_overlap((cx0, cy0, cx1, cy1), roi_bounds):
                continue
            local_landmarks = face.landmarks - np.array([cx0, cy0], dtype=np.float32)
            crop = output[cy0:cy1, cx0:cx1].copy()
            output[cy0:cy1, cx0:cx1] = apply_face_reshape(crop, local_landmarks, strengths)

        return Image.fromarray(output, mode="RGB"), reshaped_bodies, body_reshape_opacity, face_reshape_opacity
