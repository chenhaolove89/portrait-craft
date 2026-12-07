"""Staged local portrait retouching engine with child-safe defaults."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from portrait_craft.core.models import FaceDetectionSummary, LayerPlan, PresetConfig
from portrait_craft.retouch.face import (
    AnalyzedFace,
    FaceAnalyzer,
    MediaPipeFaceAnalyzer,
    RGBImage,
)
from portrait_craft.retouch.facial_details import (
    enhance_catchlights,
    remove_flyaways,
    whiten_teeth,
)
from portrait_craft.retouch.lighting import apply_local_lighting, estimate_background_luma
from portrait_craft.retouch.look import apply_vivid_face_light, vivid_skin_mask
from portrait_craft.retouch.skin import remove_blemishes, smooth_skin


@dataclass(slots=True)
class EngineResult:
    image: Image.Image
    layers: list[LayerPlan]
    blemish_candidates: int


class LocalRetouchEngine:
    """Runs all portrait understanding and retouching stages on local CPU resources."""

    def __init__(self, face_analyzer: FaceAnalyzer | None = None) -> None:
        self.face_analyzer = face_analyzer or MediaPipeFaceAnalyzer()

    def analyze(self, image: RGBImage) -> list[AnalyzedFace]:
        return self.face_analyzer.analyze(image)

    def summarize(
        self,
        faces: list[AnalyzedFace],
        image_shape: tuple[int, ...],
        *,
        provider: str,
    ) -> FaceDetectionSummary:
        height, width = image_shape[:2]
        regions: list[dict[str, int]] = []
        landmark_points: list[list[list[float]]] = []
        for face in faces:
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
            notes=notes,
            landmark_points=landmark_points,
        )

    def retouch(
        self,
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        faces: list[AnalyzedFace] | None = None,
    ) -> EngineResult:
        rgb_image = image.convert("RGB")
        source = np.asarray(rgb_image, dtype=np.uint8)
        if faces is None:
            if face_summary.faces_detected == 0:
                faces = []
            elif face_summary.landmark_points:
                faces = self.face_analyzer.from_landmarks(source, face_summary.landmark_points)
            else:
                faces = self.face_analyzer.analyze(source)

        output = source.copy()
        strengths = preset.strengths
        vivid = preset.look == "vivid"
        face_light_strength = max(strengths.dodge_burn, strengths.shadow_lift)
        details = preset.adjustments.facial_details
        candidate_count = 0
        flyaway_candidates = 0
        teeth_faces = 0
        catchlight_eyes = 0
        background_luma = estimate_background_luma(source) if faces and not vivid else 0.0
        for face in faces:
            x0, y0, x1, y1 = face.bounds
            pad_x = round((x1 - x0) * 0.14)
            pad_y = round((y1 - y0) * 0.14)
            crop_bounds = (
                max(0, x0 - pad_x),
                max(0, y0 - pad_y),
                min(source.shape[1], x1 + pad_x),
                min(source.shape[0], y1 + pad_y),
            )
            cx0, cy0, cx1, cy1 = crop_bounds
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            crop = output[cy0:cy1, cx0:cx1].copy()
            mask = face.skin_mask[cy0:cy1, cx0:cx1]
            local_landmarks = face.landmarks - np.array([cx0, cy0], dtype=np.float32)
            if vivid:
                mask = vivid_skin_mask(crop, mask, local_landmarks)

            flyaways = remove_flyaways(
                crop,
                local_landmarks,
                enabled=details.flyaway_removal.enabled,
                strength=details.flyaway_removal.strength,
            )
            flyaway_candidates += flyaways.candidates
            crop = flyaways.image
            blemishes = remove_blemishes(
                crop,
                mask,
                strength=strengths.blemish_removal,
                child_safe=preset.child_safe,
            )
            candidate_count += blemishes.candidate_count
            crop = smooth_skin(
                blemishes.image,
                mask,
                strength=strengths.skin_smoothing,
                preserve_texture=strengths.preserve_texture,
            )
            if vivid:
                crop = apply_vivid_face_light(crop, local_landmarks, mask, strengths)
            else:
                crop = apply_local_lighting(
                    crop,
                    local_landmarks,
                    mask,
                    under_eye_strength=strengths.under_eye_cleanup,
                    face_light_strength=face_light_strength,
                    background_luma=background_luma,
                )
            teeth = whiten_teeth(
                crop,
                local_landmarks,
                enabled=details.teeth_whitening.enabled,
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
            output[cy0:cy1, cx0:cx1] = crop

        has_faces = bool(faces)
        texture_keep = max(0.85, strengths.preserve_texture)
        lighting_opacity = max(
            strengths.under_eye_cleanup,
            face_light_strength,
            abs(strengths.warmth_shift) if vivid else 0.0,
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
                opacity=round(strengths.blemish_removal, 2),
                visible=has_faces and strengths.blemish_removal > 0,
                notes=(
                    f"{candidate_count} small temporary-looking candidates; "
                    "dark compact moles rejected; cv2 Telea inpaint"
                ),
            ),
            LayerPlan(
                name="Guided Skin Frequency Balance",
                kind="retouch_skin",
                opacity=round(min(0.60, strengths.skin_smoothing * 0.70), 2),
                visible=has_faces and strengths.skin_smoothing > 0,
                notes=(
                    "Skin-only guided filter; fine texture retention="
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
                name="Hairline Flyaway Cleanup",
                kind="retouch_detail",
                opacity=details.flyaway_removal.strength,
                visible=flyaway_candidates > 0,
                notes=(
                    f"{flyaway_candidates} thin dark candidates inside the upper hairline band; "
                    "outer hairstyle silhouette excluded; cv2 Telea inpaint"
                ),
            ),
            LayerPlan(
                name="Natural Teeth Whitening",
                kind="retouch_detail",
                opacity=details.teeth_whitening.strength,
                visible=teeth_faces > 0,
                notes=(
                    f"Visible tooth regions refined on {teeth_faces} face(s); closed or "
                    "toothless mouths skipped; lips and gingiva excluded; value capped at 238"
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
