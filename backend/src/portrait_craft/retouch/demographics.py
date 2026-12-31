"""AI face demographics estimation (age group, gender hint, facial hair) & per-subject retouch adaptation.

Provides zero-weight anatomical + textural heuristics (plus a pluggable FaceAttributeClassifier
boundary for future commercial ONNX classifiers) so group portraits (couples, weddings, families)
automatically protect children, preserve male stubble/jawlines without feminine makeup, and keep
senior expressions authentic—while always respecting explicit per-face manual overrides.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from numpy.typing import NDArray

from portrait_craft.core.models import RetouchStrengths, SubjectRoleOverride
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, Landmarks, RGBImage
from portrait_craft.retouch.skin_sculpt import face_axes
from portrait_craft.retouch.tonal_math import rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps, HeavyAIVisionSuite

AgeGroup = Literal["child", "adult", "senior"]
GenderHint = Literal["female", "male", "neutral"]

_RIGHT_EYE_IDX: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_RIGHT_EYE for i in e}))
_LEFT_EYE_IDX: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_LEFT_EYE for i in e}))
_RIGHT_BROW_IDX: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_RIGHT_EYEBROW for i in e}))
_LEFT_BROW_IDX: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_LEFT_EYEBROW for i in e}))
_LIP_IDX: tuple[int, ...] = tuple(sorted({i for e in FACEMESH_LIPS for i in e}))

# Lower-jaw / mustache stubble zone landmarks
_MUSTACHE_POLY_IDX: tuple[int, ...] = (98, 2, 327, 291, 267, 0, 37, 61)
_CHIN_BEARD_POLY_IDX: tuple[int, ...] = (172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 291, 17, 61)


@dataclass(slots=True)
class FaceDemographics:
    """Inferred or user-overridden subject traits and optional facial-hair protection mask."""

    age_group: AgeGroup = "adult"
    gender_hint: GenderHint = "neutral"
    has_facial_hair: bool = False
    confidence: float = 0.0
    facial_hair_mask: NDArray[np.float32] | None = None
    estimated_years: float | None = None
    source: str = "geometric-prior"


class FaceAttributeClassifier(Protocol):
    """Pluggable commercial ONNX attribute classifier boundary (optional future upgrade)."""

    @property
    def name(self) -> str: ...

    def classify(self, image: RGBImage, face: AnalyzedFace) -> FaceDemographics | None: ...


class VisionSuiteFaceAttributeClassifier:
    """Neural ViT-Base age & gender classifier backed by HeavyAIVisionSuite."""

    name = "onnx-vit-age-gender"

    def __init__(self, vision_suite: HeavyAIVisionSuite) -> None:
        self._vision_suite = vision_suite

    def classify(self, image: RGBImage, face: AnalyzedFace) -> FaceDemographics | None:
        h, w = image.shape[:2]
        x0, y0, x1, y1 = face.bounds
        bw, bh = x1 - x0, y1 - y0
        if bw < 8 or bh < 8:
            return None
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        side = max(float(bw), float(bh)) * 1.30
        half = 0.5 * side
        rx0 = max(0, int(round(cx - half)))
        ry0 = max(0, int(round(cy - half)))
        rx1 = min(w, int(round(cx + half)))
        ry1 = min(h, int(round(cy + half)))
        if rx1 <= rx0 or ry1 <= ry0:
            return None
        pred = self._vision_suite.predict_face_demographics(image[ry0:ry1, rx0:rx1])
        if pred is None:
            return None
        return FaceDemographics(
            age_group=pred.age_group,
            gender_hint=pred.gender_hint,
            has_facial_hair=False,
            confidence=pred.confidence,
            estimated_years=pred.age_years,
            source=pred.model_id or self.name,
        )


def _poly_mask(shape: tuple[int, int], pts: NDArray[np.float32]) -> NDArray[np.uint8]:
    mask = np.zeros(shape, dtype=np.uint8)
    arr = np.rint(pts).astype(np.int32)
    if len(arr) >= 3:
        cv2.fillConvexPoly(mask, cv2.convexHull(arr), 255)
    return mask


def _detect_facial_hair_mask(
    lab: NDArray[np.float32],
    landmarks: Landmarks,
    face_width: float,
    skin_mask: NDArray[np.uint8],
) -> tuple[bool, NDArray[np.float32] | None]:
    """Detect mustache/chin/jaw stubble density compared against clean upper cheek/forehead skin."""
    shape = lab.shape[:2]
    if len(landmarks) < max(FACE_OVAL) + 1 or face_width < 32.0:
        return False, None

    light = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    mustache_zone = _poly_mask(shape, landmarks[list(_MUSTACHE_POLY_IDX)])
    beard_zone = _poly_mask(shape, landmarks[list(_CHIN_BEARD_POLY_IDX)])
    lip_excl = _poly_mask(shape, landmarks[list(_LIP_IDX)])
    pad_lip = max(2, int(round(face_width * 0.015)))
    lip_excl = cv2.dilate(lip_excl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_lip * 2 + 1, pad_lip * 2 + 1)))

    stubble_zone = cv2.max(mustache_zone, beard_zone)
    stubble_zone = cv2.bitwise_and(stubble_zone, cv2.bitwise_not(lip_excl))
    # Restrict to inside/near face oval
    oval_mask = _poly_mask(shape, landmarks[list(FACE_OVAL)])
    stubble_zone = cv2.bitwise_and(stubble_zone, oval_mask)
    zone_bool = stubble_zone > 128
    if int(np.count_nonzero(zone_bool)) < 36:
        return False, None

    # Reference clean upper-cheek / forehead skin (upper 55% of face skin mask)
    ys = np.where(skin_mask > 160)[0]
    if ys.size < 48:
        return False, None
    y_split = int(np.percentile(ys, 52))
    ref_bool = (skin_mask > 160) & (np.arange(shape[0])[:, None] <= y_split)
    if int(np.count_nonzero(ref_bool)) < 36:
        ref_bool = skin_mask > 160

    ref_l = float(np.median(light[ref_bool]))
    ref_c = float(np.median(np.hypot(a_ch[ref_bool], b_ch[ref_bool])))

    # High-frequency bristle energy (Sobel gradient magnitude normalized by face scale)
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad = np.hypot(gx, gy)

    ref_grad = max(0.85, float(np.median(grad[ref_bool])))
    zone_grad = float(np.percentile(grad[zone_bool], 72))
    zone_l_p30 = float(np.percentile(light[zone_bool], 30))
    zone_l_med = float(np.median(light[zone_bool]))

    # Dark dense beard pixels OR pervasive rough dark stubble bristles
    dark_ratio = float(np.mean(light[zone_bool] < min(40.0, ref_l - 18.0)))
    grad_ratio = zone_grad / ref_grad
    l_drop = ref_l - zone_l_med
    has_dense_beard = dark_ratio >= 0.24 and (ref_l - zone_l_p30) >= 16.0
    has_rough_stubble = grad_ratio >= 1.68 and l_drop >= 5.5 and (ref_l - zone_l_p30) >= 9.5

    if not (has_dense_beard or has_rough_stubble):
        return False, None

    # Build soft per-pixel stubble mask gated by dark/textured deviation relative to clean upper skin
    darkness = smoothstep(ref_l - light, 4.0, 18.0)
    roughness = smoothstep(grad / ref_grad, 1.25, 2.6)
    chroma_low = 1.0 - 0.5 * smoothstep(np.hypot(a_ch, b_ch), ref_c + 6.0, ref_c + 16.0)
    raw = np.maximum(darkness * 0.85, darkness * 0.45 + roughness * 0.65) * chroma_low
    zone_soft = cv2.GaussianBlur(stubble_zone.astype(np.float32) / 255.0, (0, 0), max(1.5, face_width * 0.016))
    hair_mask = cv2.GaussianBlur(np.clip(raw * zone_soft, 0.0, 1.0), (0, 0), max(1.2, face_width * 0.012))
    if float(hair_mask.max()) < 0.12:
        return False, None
    return True, np.clip(hair_mask, 0.0, 1.0).astype(np.float32)


def estimate_face_demographics(
    image: RGBImage,
    face: AnalyzedFace,
    *,
    face_parsing: FaceParsingMaps | None = None,
    classifier: FaceAttributeClassifier | None = None,
    role_override: SubjectRoleOverride | None = None,
) -> FaceDemographics:
    """Infer age group, gender hint, and facial-hair protection mask for one face."""
    del face_parsing  # Reserved for future hair/eyebrow semantic enrichment
    landmarks = face.landmarks
    x0, y0, x1, y1 = face.bounds
    h, w = image.shape[:2]
    pad = max(8, round(max(x1 - x0, y1 - y0) * 0.14))
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
    if cx1 <= cx0 or cy1 <= cy0:
        return FaceDemographics()

    crop = image[cy0:cy1, cx0:cx1]
    crop_skin = face.skin_mask[cy0:cy1, cx0:cx1]
    local_lm = landmarks - np.array([cx0, cy0], dtype=np.float32)
    lab = rgb_to_lab(crop)

    if len(local_lm) >= max(FACE_OVAL) + 1:
        right_axis, down_axis, face_width = face_axes(local_lm)
    else:
        right_axis = np.array([1.0, 0.0], dtype=np.float32)
        down_axis = np.array([0.0, 1.0], dtype=np.float32)
        face_width = float(max(16, x1 - x0))

    has_stubble, crop_stubble_mask = _detect_facial_hair_mask(lab, local_lm, face_width, crop_skin)
    full_stubble: NDArray[np.float32] | None = None
    if has_stubble and crop_stubble_mask is not None:
        full_stubble = np.zeros((h, w), dtype=np.float32)
        full_stubble[cy0:cy1, cx0:cx1] = crop_stubble_mask

    # Explicit user role override always takes precedence over automated inference
    if role_override is not None and role_override != "auto":
        if role_override == "child":
            return FaceDemographics(
                age_group="child",
                gender_hint="neutral",
                has_facial_hair=False,
                confidence=1.0,
                source="manual-override",
            )
        if role_override == "senior":
            return FaceDemographics(
                age_group="senior",
                gender_hint="male" if has_stubble else "neutral",
                has_facial_hair=has_stubble,
                confidence=1.0,
                facial_hair_mask=full_stubble,
                source="manual-override",
            )
        if role_override == "male":
            return FaceDemographics(
                age_group="adult",
                gender_hint="male",
                has_facial_hair=has_stubble,
                confidence=1.0,
                facial_hair_mask=full_stubble,
                source="manual-override",
            )
        if role_override == "female":
            return FaceDemographics(
                age_group="adult",
                gender_hint="female",
                has_facial_hair=False,
                confidence=1.0,
                source="manual-override",
            )

    # Pluggable commercial ONNX attribute classifier when configured
    if classifier is not None:
        pred = classifier.classify(image, face)
        if pred is not None:
            if pred.source == "geometric-prior":
                pred.source = getattr(classifier, "name", None) or "attribute-classifier"
            if has_stubble and full_stubble is not None:
                if pred.facial_hair_mask is None:
                    pred.facial_hair_mask = full_stubble
                if pred.gender_hint != "female" or pred.confidence < 0.72:
                    pred.has_facial_hair = True
                    if pred.gender_hint == "neutral":
                        pred.gender_hint = "male"
            return pred

    if len(local_lm) < max(FACE_OVAL) + 1 or face_width < 24.0:
        return FaceDemographics(
            age_group="adult",
            gender_hint="male" if has_stubble else "neutral",
            has_facial_hair=has_stubble,
            confidence=0.7 if has_stubble else 0.0,
            facial_hair_mask=full_stubble,
            source="geometric-prior",
        )

    def v_dist(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
        return abs(float(np.dot(a - b, down_axis)))

    def h_dist(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
        return abs(float(np.dot(a - b, right_axis)))

    face_h = max(face_width * 0.8, v_dist(local_lm[152], local_lm[10]))
    cheek_w = max(face_width * 0.7, h_dist(local_lm[454], local_lm[234]))
    jaw_w = h_dist(local_lm[397], local_lm[172])

    r_eye_pts = local_lm[list(_RIGHT_EYE_IDX)]
    l_eye_pts = local_lm[list(_LEFT_EYE_IDX)]
    r_eye_c = np.mean(r_eye_pts, axis=0)
    l_eye_c = np.mean(l_eye_pts, axis=0)
    r_eye_w = float((r_eye_pts @ right_axis).max() - (r_eye_pts @ right_axis).min())
    l_eye_w = float((l_eye_pts @ right_axis).max() - (l_eye_pts @ right_axis).min())
    avg_eye_w = 0.5 * (r_eye_w + l_eye_w)

    r_brow_c = np.mean(local_lm[list(_RIGHT_BROW_IDX)], axis=0)
    l_brow_c = np.mean(local_lm[list(_LEFT_BROW_IDX)], axis=0)
    brow_eye_v = 0.5 * (v_dist(r_eye_c, r_brow_c) + v_dist(l_eye_c, l_brow_c))

    nose_len = v_dist(local_lm[2], local_lm[6])
    lower_third = v_dist(local_lm[152], local_lm[2])

    # Craniofacial developmental ratios:
    # Children have noticeably shorter nose + lower-third chin, rounder face aspect, and proportionally larger eyes.
    lower_ratio = lower_third / face_h
    nose_ratio = nose_len / face_h
    eye_ratio = avg_eye_w / cheek_w
    aspect_ratio = cheek_w / face_h
    jaw_ratio = jaw_w / cheek_w
    brow_eye_ratio = brow_eye_v / face_h

    # Check vivid lip makeup (children/men rarely wear saturated lipstick)
    lip_mask = _poly_mask(lab.shape[:2], local_lm[list(_LIP_IDX)]) > 128
    skin_core = crop_skin > 160
    lip_a_delta = 0.0
    if int(np.count_nonzero(lip_mask)) >= 16 and int(np.count_nonzero(skin_core)) >= 32:
        lip_a_delta = float(np.median(lab[:, :, 1][lip_mask]) - np.median(lab[:, :, 1][skin_core]))

    age_group: AgeGroup = "adult"
    gender_hint: GenderHint = "neutral"
    confidence = 0.4

    # Conservative child score (requires multiple aligned anatomical cues + zero facial hair + no heavy lipstick)
    child_score = 0.0
    if not has_stubble and lip_a_delta < 12.0:
        if lower_ratio < 0.295:
            child_score += min(1.0, (0.295 - lower_ratio) / 0.045) * 0.40
        if nose_ratio < 0.285:
            child_score += min(1.0, (0.285 - nose_ratio) / 0.045) * 0.30
        if eye_ratio > 0.220:
            child_score += min(1.0, (eye_ratio - 0.220) / 0.045) * 0.20
        if aspect_ratio > 0.90:
            child_score += min(1.0, (aspect_ratio - 0.90) / 0.12) * 0.15

    if child_score >= 0.58:
        age_group = "child"
        gender_hint = "neutral"
        confidence = float(min(0.95, child_score))
        return FaceDemographics(
            age_group=age_group,
            gender_hint=gender_hint,
            has_facial_hair=False,
            confidence=confidence,
        )

    # Gender hint: strong facial hair immediately indicates male; otherwise combine jaw & makeup cues conservatively.
    if has_stubble:
        gender_hint = "male"
        confidence = 0.90
    else:
        male_score = 0.0
        female_score = 0.0
        if jaw_ratio > 0.855:
            male_score += min(1.0, (jaw_ratio - 0.855) / 0.07) * 0.45
        if brow_eye_ratio < 0.088:
            male_score += min(1.0, (0.088 - brow_eye_ratio) / 0.025) * 0.35
        if lip_a_delta < 4.5:
            male_score += 0.20

        if lip_a_delta >= 7.5:
            female_score += min(1.0, (lip_a_delta - 6.0) / 8.0) * 0.55
        if jaw_ratio < 0.815:
            female_score += min(1.0, (0.815 - jaw_ratio) / 0.07) * 0.30
        if brow_eye_ratio > 0.105:
            female_score += min(1.0, (brow_eye_ratio - 0.105) / 0.03) * 0.25

        if male_score >= 0.65 and male_score > female_score + 0.20:
            gender_hint = "male"
            confidence = float(min(0.88, male_score))
        elif female_score >= 0.55 and female_score > male_score + 0.15:
            gender_hint = "female"
            confidence = float(min(0.88, female_score))
        else:
            gender_hint = "neutral"
            confidence = 0.35

    return FaceDemographics(
        age_group=age_group,
        gender_hint=gender_hint,
        has_facial_hair=has_stubble,
        confidence=confidence,
        facial_hair_mask=full_stubble,
    )


def adapt_strengths_for_demographics(
    strengths: RetouchStrengths,
    demographics: FaceDemographics,
    *,
    explicit_override_keys: Collection[str] = (),
) -> RetouchStrengths:
    """Adapt per-face strengths safely for children, men (with/without stubble), and seniors.

    Guarantees:
    - Any slider explicitly overridden by the user in `face_edits` is NEVER altered.
    - Any slider at 0.0 remains 0.0 (never invents unsolicited edits).
    """
    if not strengths.auto_subject_adaptation:
        return strengths

    explicit = set(explicit_override_keys)
    updates: dict[str, float | bool] = {}

    def _cap(field: str, max_val: float) -> None:
        if field in explicit:
            return
        cur = float(getattr(strengths, field))
        if cur > max_val:
            updates[field] = round(max_val, 4)

    def _scale(field: str, factor: float) -> None:
        if field in explicit:
            return
        cur = float(getattr(strengths, field))
        if abs(cur) > 1e-5:
            updates[field] = round(cur * factor, 4)

    if demographics.age_group == "child":
        _cap("skin_smoothing", 0.20)
        _cap("neutral_gray", 0.15)
        _cap("skin_whitening", 0.18)
        _cap("skin_tone_unify", 0.22)
        _cap("blemish_removal", 0.25)
        _cap("freckle_reduction", 0.15)
        _cap("eye_bag_removal", 0.14)
        _cap("nasolabial_fold", 0.10)
        _cap("fine_wrinkle_removal", 0.10)
        _cap("smile_line_sculpt", 0.08)
        for zero_field in (
            "lipstick",
            "blush",
            "eyeshadow",
            "aegyo_sal",
            "contour",
            "eyebrow_fill",
            "iris_clarity",
            "contact_lens_tint",
            "dewy_skin_highlight",
            "lip_color",
            "double_chin_removal",
            "neck_wrinkle_removal",
            "hair_part_fill",
            "hairline_fluff_fill",
            "hair_volume",
            "eye_size",
            "jaw_slim",
            "cheekbone_slim",
            "smooth_face_contour",
            "smile_lift",
            "eye_symmetry",
            "brow_symmetry",
            "head_tilt_correct",
            "gummy_smile_reduce",
            "mole_removal",
            "swan_neck",
            "trapezius_slim",
            "accessory_breast_removal",
            "shoulder_balance",
            "full_body_height",
        ):
            _cap(zero_field, 0.0)
        if "allow_face_reshape" not in explicit:
            updates["allow_face_reshape"] = False
        if "allow_body_reshape" not in explicit:
            updates["allow_body_reshape"] = False
    elif demographics.gender_hint == "male" or demographics.has_facial_hair:
        # Suppress feminine makeup while preserving natural skin cleanup, jawline masculinity & stubble.
        for zero_field in (
            "lipstick",
            "blush",
            "eyeshadow",
            "aegyo_sal",
            "contact_lens_tint",
            "dewy_skin_highlight",
        ):
            _cap(zero_field, 0.0)
        _scale("eyebrow_fill", 0.35)
        _scale("iris_clarity", 0.55)
        _scale("lip_color", 0.15)
        _cap("skin_smoothing", 0.24)
        _cap("skin_whitening", 0.28)
        _cap("neutral_gray", 0.30)
        _scale("jaw_slim", 0.35)
        _scale("cheekbone_slim", 0.35)
        _scale("smooth_face_contour", 0.40)
        _scale("eye_size", 0.25)
        _scale("smile_lift", 0.35)
        _scale("contour", 0.55)
        _scale("swan_neck", 0.40)
        _scale("trapezius_slim", 0.40)
        _scale("accessory_breast_removal", 0.40)
    elif demographics.age_group == "senior":
        # Preserve dignified character lines & authentic mature skin texture.
        _cap("skin_smoothing", 0.26)
        _cap("neutral_gray", 0.30)
        _scale("fine_wrinkle_removal", 0.52)
        _scale("nasolabial_fold", 0.58)
        _scale("smile_line_sculpt", 0.52)
        _scale("eye_bag_removal", 0.65)
        _scale("neck_wrinkle_removal", 0.58)

    return strengths.model_copy(update=updates) if updates else strengths
