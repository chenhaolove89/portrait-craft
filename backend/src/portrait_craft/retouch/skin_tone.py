"""Adaptive CIE LAB ITA-angle skin whitening, reflectance tone unification, and makeup preservation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
)
from numpy.typing import NDArray

from portrait_craft.retouch.face import FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.portrait_specials import limit_skin_shadow_artifacts
from portrait_craft.retouch.skin_sculpt import (
    _normalized_gauss,
    effective_face_width,
    face_axes,
    infill_masked_channel,
    weighted_blur,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

FloatMap = NDArray[np.float32]

_RIGHT_EYE_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_RIGHT_EYE for i in edge}))
_LEFT_EYE_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_LEFT_EYE for i in edge}))
_LIP_INDICES: tuple[int, ...] = tuple(sorted({i for edge in FACEMESH_LIPS for i in edge}))
_NOSE_BRIDGE_INDICES: tuple[int, ...] = (6, 197, 195, 5, 4, 1)


@dataclass(slots=True)
class SkinToneMetrics:
    """Median CIE LAB skin color summary and Individual Typology Angle (ITA)."""

    l_med: float
    a_med: float
    b_med: float
    ita_deg: float


def classify_ita_tier(
    metrics: SkinToneMetrics,
    *,
    child_safe: bool = False,
) -> tuple[str, str]:
    """Classify CIE ITA degree into an interpretable skin-tone tier and adaptive whitening hint."""
    ita = metrics.ita_deg
    if ita > 55.0:
        tier = "very_light"
        hint = "冷白肤色 · 清透护妆" if metrics.l_med >= 74.0 else "白皙肤色 · 自然匀净"
    elif ita > 41.0:
        tier = "light"
        hint = "白皙偏暖 · 均衡提亮"
    elif ita > 28.0:
        tier = "intermediate"
        hint = "自然暖肤 · 通透提亮"
    elif ita > 10.0:
        tier = "tan"
        hint = "小麦肤色 · 柔和提亮"
    elif ita > -30.0:
        tier = "brown"
        hint = "深暖肤色 · 质感提亮"
    else:
        tier = "dark"
        hint = "深色肌肤 · 原生光泽保护"
    if child_safe:
        hint = f"儿童柔护 · {hint}"
    return tier, hint


@dataclass(slots=True)
class MakeupAndContourGuard:
    """Soft guards isolating authentic makeup regions and 3D nose contour highlights/shadows."""

    makeup_mask: FloatMap
    eyeshadow_mask: FloatMap
    blush_mask: FloatMap
    nose_highlight_mask: FloatMap
    nose_contour_mask: FloatMap


def _scalar_smoothstep(value: float, lower: float, upper: float) -> float:
    t = min(1.0, max(0.0, (value - lower) / max(upper - lower, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def compute_ita_metrics(lab: NDArray[np.float32], skin_mask: Mask) -> SkinToneMetrics:
    """Compute core clean skin LAB medians and CIE Individual Typology Angle (ITA degrees)."""
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    core = (skin_mask > 155) & (light > 22.0) & (light < 91.0)
    if int(np.count_nonzero(core)) < 32:
        core = (skin_mask > 80) & (light > 14.0) & (light < 96.0)
    if not np.any(core):
        core = skin_mask > 0
    if not np.any(core):
        return SkinToneMetrics(l_med=65.0, a_med=10.0, b_med=15.0, ita_deg=45.0)

    l_med = float(np.median(light[core]))
    a_med = float(np.median(red[core]))
    b_med = float(np.median(yellow[core]))
    ita_deg = math.atan2(l_med - 50.0, max(b_med, 1.0)) * (180.0 / math.pi)
    return SkinToneMetrics(l_med=l_med, a_med=a_med, b_med=b_med, ita_deg=ita_deg)


def compute_group_skin_tone_target(
    face_metrics: Sequence[SkinToneMetrics],
) -> float | None:
    """Compute a healthy upper-luminance anchor L* for multi-face collaborative brightening.

    In group portraits where one person stands in backlight or side-shadow (e.g. L*=68 vs L*=76),
    returns a clamped reference brightness toward which dimmer faces gently converge without
    over-exposing already bright faces or whitewashing natural multi-ethnic skin-tone differences.
    """
    if len(face_metrics) < 2:
        return None
    # Guard against pulling naturally deep/brown skin tones toward fair-skinned companions
    # in diverse multi-ethnic group shots (ITA spread > 28 deg indicates distinct natural complexions).
    eligible = [m for m in face_metrics if m.l_med >= 46.0 and m.ita_deg >= 20.0]
    if len(eligible) < 2:
        return None
    itas = [m.ita_deg for m in eligible]
    if (max(itas) - min(itas)) > 28.0:
        return None
    valid_l = [m.l_med for m in eligible]
    spread = max(valid_l) - min(valid_l)
    if spread < 1.2:
        return None
    ref_l = float(np.percentile(valid_l, 85))
    return float(min(77.2, max(68.0, ref_l)))


def adaptive_whitening_gains(
    metrics: SkinToneMetrics,
    whitening_strength: float,
    *,
    group_target_l: float | None = None,
    unify_strength: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return (gain_factor, target_delta_l, target_delta_a, target_delta_b) from ITA & L_med.

    - Already-fair skin (ITA >= 55 deg AND L_med >= 75): converges gain_factor to ~0.18x (Delta L* <= 1.2).
    - Medium / warm-yellow / backlit skin (ITA in [26, 55) deg or L_med in [52, 74)): delivers
      full soft brightening (+2.5..+5.5 L*) and gentle anti-yellow / rosy vitality balance.
    - Multi-face portraits: when `group_target_l` exceeds a dimmer person's `l_med`, applies
      collaborative brightening & anti-yellow pull while preserving deep-skin authenticity.
    - Deep skin (ITA < 22 deg): smoothly drops gain_factor to ~0.18x to preserve authentic tone.
    """
    strength = float(min(1.0, max(0.0, whitening_strength)))
    if strength <= 0.0:
        return 0.0, 0.0, 0.0, 0.0

    fair_ita = _scalar_smoothstep(metrics.ita_deg, 52.0, 62.0)
    fair_l = _scalar_smoothstep(metrics.l_med, 72.0, 75.0)
    already_fair = fair_ita * fair_l
    deep_protect = _scalar_smoothstep(metrics.ita_deg, 15.0, 26.0) * _scalar_smoothstep(
        metrics.l_med, 44.0, 52.0
    )
    gain_factor = float(min(1.0, max(0.16, (1.0 - 0.82 * already_fair) * (0.18 + 0.82 * deep_protect))))

    # Target healthy luminous skin around L*~74.8 without turning fair skin into chalky white.
    l_deficit = min(15.0, max(0.0, 74.8 - metrics.l_med))
    base_lift = (2.1 + 0.28 * l_deficit) * gain_factor * strength
    if already_fair > 0.55:
        base_lift = min(base_lift, (0.30 if metrics.l_med >= 75.0 else 0.45) * strength)

    # Preserve healthy warm peach hue (~b*=13.4): only reduce genuine yellow dullness above 13.4,
    # and gently restore natural warmth if fair skin is already cool/chalky (b* < 12.2).
    yellow_excess = max(0.0, metrics.b_med - 13.4)
    delta_b = -min(2.6, yellow_excess * 0.30) * gain_factor * strength
    cool_chalk_deficit = max(0.0, 12.4 - metrics.b_med)
    if cool_chalk_deficit > 0.0 and metrics.l_med >= 66.0:
        delta_b += min(1.1, cool_chalk_deficit * 0.45) * (0.45 + 0.55 * already_fair) * strength

    rosy_room = min(1.0, max(0.0, (14.8 - metrics.a_med) / 3.8))
    delta_a = (0.55 + 0.85 * rosy_room) * (0.50 + 0.50 * gain_factor) * strength * (0.35 + 0.65 * deep_protect)
    # Restore subtle warm peach-rose vitality on already-bright fair skin so it never looks chalky pale.
    if already_fair > 0.60 and metrics.l_med >= 74.5:
        delta_a = max(delta_a, 0.85 * strength)
        delta_b = max(delta_b, 0.25 * strength)

    # Multi-face collaborative brightening for subjects standing in darker/shadowed half of frame,
    # gently closing the luminance gap while keeping 3D facial depth & natural warm hue intact.
    if group_target_l is not None and metrics.l_med < group_target_l - 1.2:
        group_gap = min(12.0, group_target_l - metrics.l_med)
        coop_strength = max(strength, float(min(1.0, max(0.0, unify_strength))) * 0.78)
        coop_guard = deep_protect * (1.0 - 0.85 * already_fair)
        group_lift = group_gap * 0.52 * coop_guard * coop_strength
        base_lift = min(7.2, base_lift + group_lift)
        group_yellow = max(0.0, metrics.b_med - 13.4)
        delta_b -= min(1.0, group_yellow * 0.20) * coop_guard * coop_strength
        delta_a += 0.42 * rosy_room * coop_guard * coop_strength

    return gain_factor, base_lift, delta_a, delta_b


def detect_makeup_and_contour_mask(
    lab: NDArray[np.float32],
    landmarks: Landmarks | None,
    skin_mask: Mask,
    face_width: float,
    *,
    face_parsing: FaceParsingMaps | None = None,
) -> MakeupAndContourGuard:
    """Detect existing warm eye shadow, cheek blush, and 3D nose bridge highlight/contour bands."""
    shape = lab.shape[:2]
    zeros = np.zeros(shape, dtype=np.float32)
    if (
        landmarks is None
        or len(landmarks) < max(FACE_OVAL) + 1
        or not np.any(skin_mask > 20)
    ):
        return MakeupAndContourGuard(zeros, zeros, zeros, zeros, zeros)

    right_eye_pts = landmarks[list(_RIGHT_EYE_INDICES)]
    left_eye_pts = landmarks[list(_LEFT_EYE_INDICES)]
    right_eye = np.mean(right_eye_pts, axis=0)
    left_eye = np.mean(left_eye_pts, axis=0)
    eye_dist = float(np.linalg.norm(left_eye - right_eye))
    if eye_dist < 12.0:
        return MakeupAndContourGuard(zeros, zeros, zeros, zeros, zeros)

    right_axis, down_axis, _ = face_axes(landmarks)
    eye_mid = (right_eye + left_eye) * 0.5
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)

    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    skin_weight = skin_mask.astype(np.float32) / 255.0
    core = (skin_mask > 150) & (light > 24.0) & (light < 92.0)
    if not np.any(core):
        return MakeupAndContourGuard(zeros, zeros, zeros, zeros, zeros)

    # Use smoothly blurred chroma & lightness to isolate genuine makeup washes (warm coral, earthy brown, pearl aegyo-sal).
    chroma_sigma = max(1.8, face_width * 0.022)
    l_smooth = weighted_blur(light, np.maximum(skin_weight, 1e-4), chroma_sigma)
    a_smooth = weighted_blur(red, np.maximum(skin_weight, 1e-4), chroma_sigma)
    b_smooth = weighted_blur(yellow, np.maximum(skin_weight, 1e-4), chroma_sigma)
    l_base = float(np.median(l_smooth[core]))
    a_base = float(np.percentile(a_smooth[core], 40))
    b_base = float(np.percentile(b_smooth[core], 40))

    # 1) Eye shadow zone: upper lids + outer eye-corner triangle + lower-eyelid aegyo-sal wash.
    eye_zone = np.zeros(shape, dtype=np.uint8)
    for eye_pts, out_sign in ((right_eye_pts, -1.0), (left_eye_pts, 1.0)):
        eye_c = np.mean(eye_pts, axis=0)
        e_span = max(8.0, float(np.linalg.norm(eye_pts.max(axis=0) - eye_pts.min(axis=0))))
        outer_pt = eye_c + right_axis * (out_sign * e_span * 0.48)
        lower_outer = outer_pt + down_axis * (e_span * 0.44) + right_axis * (out_sign * e_span * 0.16)
        temple_wing = outer_pt + right_axis * (out_sign * e_span * 0.56) + down_axis * (e_span * 0.12)
        inner_lower = eye_c + down_axis * (e_span * 0.42)
        upper_center = eye_c - down_axis * (e_span * 0.26)
        poly = np.vstack(([inner_lower, lower_outer, temple_wing, upper_center],))
        cv2.fillConvexPoly(eye_zone, cv2.convexHull(np.rint(poly).astype(np.int32)), 255)
    eye_zone_soft = cv2.GaussianBlur(eye_zone, (0, 0), max(1.8, face_width * 0.022)).astype(np.float32) / 255.0
    warm_pigment = smoothstep(
        (a_smooth - a_base) + 0.35 * np.maximum(0.0, b_smooth - b_base),
        0.75,
        2.8,
    ) * (1.0 - smoothstep(b_base - b_smooth, 2.2, 5.5))
    earth_pigment = (
        smoothstep(b_smooth - b_base, 1.5, 4.2)
        * smoothstep(l_base - l_smooth, 1.6, 5.8)
    )
    pearl_highlight = smoothstep(l_smooth - l_base, 2.8, 7.0)
    eye_pigment = np.maximum.reduce([warm_pigment, earth_pigment * 0.95, pearl_highlight * 0.85])
    eyeshadow_mask = np.clip(eye_zone_soft * eye_pigment * skin_weight * 1.25, 0.0, 1.0)

    # 2) Cheek blush zone: wide warm-rose washes over the zygomatic apple cheeks, avoiding perioral/alar redness.
    blush_zone = np.zeros(shape, dtype=np.uint8)
    angle_deg = float(np.degrees(np.arctan2(right_axis[1], right_axis[0])))
    for side_sign in (-1.0, 1.0):
        blush_c = eye_mid + right_axis * (side_sign * eye_dist * 0.72) + down_axis * (eye_dist * 0.44)
        cv2.ellipse(
            blush_zone,
            (int(round(float(blush_c[0]))), int(round(float(blush_c[1])))),
            (max(4, int(round(face_width * 0.155))), max(4, int(round(face_width * 0.115)))),
            angle_deg,
            0,
            360,
            255,
            -1,
        )
    blush_zone_soft = cv2.GaussianBlur(blush_zone, (0, 0), max(2.2, face_width * 0.034)).astype(np.float32) / 255.0
    blush_pigment = smoothstep(a_smooth - a_base, 0.85, 3.0)
    blush_mask = np.clip(blush_zone_soft * blush_pigment * skin_weight * 1.2, 0.0, 1.0)

    makeup_mask = np.clip(np.maximum(eyeshadow_mask, blush_mask), 0.0, 1.0)
    if face_parsing is not None and face_parsing.makeup_protect.shape == shape:
        makeup_mask = np.clip(
            np.maximum(makeup_mask, face_parsing.makeup_protect),
            0.0,
            1.0,
        ).astype(np.float32)

    # 3) 3D nose bridge highlight spine + nose tip glow + bilateral nose-contour shadow bands.
    bridge_raw = np.zeros(shape, dtype=np.uint8)
    bridge_pts = landmarks[list(_NOSE_BRIDGE_INDICES)]
    if float(np.linalg.norm(bridge_pts[-1] - bridge_pts[0])) >= face_width * 0.08:
        cv2.polylines(
            bridge_raw,
            [np.rint(bridge_pts).astype(np.int32)],
            False,
            255,
            max(2, round(face_width * 0.022)),
            cv2.LINE_AA,
        )
        nose_tip = bridge_pts[-2]
        cv2.circle(
            bridge_raw,
            (int(round(float(nose_tip[0]))), int(round(float(nose_tip[1])))),
            max(2, round(face_width * 0.024)),
            255,
            -1,
        )
    nose_hi_soft = cv2.GaussianBlur(bridge_raw, (0, 0), max(1.0, face_width * 0.012)).astype(np.float32) / 255.0

    # Add inner-canthus pearl highlight dots right inside the orbital medial wall.
    for corner_idx in (133, 362):
        pt = landmarks[corner_idx]
        cv2.circle(
            bridge_raw,
            (int(round(float(pt[0]))), int(round(float(pt[1])))),
            max(2, round(face_width * 0.014)),
            210,
            -1,
        )
    nose_highlight_mask = np.clip(
        cv2.GaussianBlur(bridge_raw, (0, 0), max(1.0, face_width * 0.012)).astype(np.float32) / 255.0,
        0.0,
        1.0,
    )

    contour_raw = np.zeros(shape, dtype=np.uint8)
    if float(np.linalg.norm(bridge_pts[-1] - bridge_pts[0])) >= face_width * 0.08:
        for side_sign in (-1.0, 1.0):
            side_pts = bridge_pts + right_axis[None, :] * (side_sign * face_width * 0.040)
            cv2.polylines(
                contour_raw,
                [np.rint(side_pts).astype(np.int32)],
                False,
                255,
                max(2, round(face_width * 0.028)),
                cv2.LINE_AA,
            )
    nose_contour_soft = cv2.GaussianBlur(contour_raw, (0, 0), max(1.2, face_width * 0.014)).astype(np.float32) / 255.0
    nose_contour_mask = np.clip(np.maximum(nose_hi_soft * 0.85, nose_contour_soft), 0.0, 1.0)

    return MakeupAndContourGuard(
        makeup_mask=makeup_mask,
        eyeshadow_mask=eyeshadow_mask,
        blush_mask=blush_mask,
        nose_highlight_mask=nose_highlight_mask,
        nose_contour_mask=nose_contour_mask,
    )


def _apply_whitening(
    out_l_low: FloatMap,
    out_a_low: FloatMap,
    out_b_low: FloatMap,
    l_high: FloatMap,
    metrics: SkinToneMetrics,
    s_white: float,
    s_unify: float,
    group_target_l: float | None,
    eyeshadow_mask: FloatMap,
    makeup_mask: FloatMap,
) -> tuple[FloatMap, FloatMap, FloatMap]:
    """Share the exact ITA and protection math with the small interactive sample."""
    _, target_lift, delta_a, delta_b = adaptive_whitening_gains(
        metrics,
        s_white,
        group_target_l=group_target_l,
        unify_strength=s_unify,
    )
    if target_lift > 0.001 or abs(delta_a) > 0.001 or abs(delta_b) > 0.001:
        # Keep brightening optically proportional across midtones & contours so 3D shading
        # (jawline, cheek falloff, nose bridge) never collapses into a flat white mask,
        # while protecting fine dark anatomical creases (e.g. double eyelids) from washing out.
        shadow_room = smoothstep(metrics.l_med + 4.0 - out_l_low, -4.0, 14.0)
        highlight_headroom = 1.0 - smoothstep(out_l_low, 79.0, 93.0)
        dark_floor = smoothstep(out_l_low, 16.0, 32.0)
        fine_crease_keep = 1.0 - 0.58 * smoothstep(-l_high, 1.5, 4.5)
        is_backlit_member = group_target_l is not None and metrics.l_med < group_target_l - 1.5
        shadow_wrap = 0.34 if is_backlit_member else 0.18
        tone_lift = (
            target_lift * (0.88 + shadow_wrap * shadow_room) * highlight_headroom * dark_floor * fine_crease_keep
        )
        # Restrain brightening over eye shadow & lower-lid makeup so earthy/warm pigment stays rich.
        tone_lift *= 1.0 - 0.72 * eyeshadow_mask
        out_l_low = np.clip(out_l_low + tone_lift, 0.0, 100.0)

        makeup_chroma_keep = 1.0 - 0.85 * makeup_mask
        rosy_headroom = 0.48 + 0.52 * highlight_headroom
        out_a_low = out_a_low + delta_a * dark_floor * rosy_headroom * (1.0 - 0.70 * eyeshadow_mask)
        out_b_low = out_b_low + delta_b * dark_floor * makeup_chroma_keep
    return out_l_low, out_a_low, out_b_low


def sample_whitening_curve(
    source: RGBImage,
    image: RGBImage,
    tone_mask: Mask,
    face_mask: Mask,
    eyeshadow: FloatMap,
    makeup: FloatMap,
    metric_image: RGBImage,
    metric_mask: Mask,
    *,
    face_width: float,
    group_target_l: float | None,
    child_safe: bool,
) -> FloatMap:
    """Estimate signed RGB offsets per skin pixel at each quarter of the slider.

    Use a sparse sample prepared by the caller, with no model or extra full
    render. The shadow limiter is nonlinear, particularly on textured skin.
    The reference is the same unwhitened sample on every drag. For eligible
    group members a fifth row stores the extra lift per unit of cooperation.
    """
    result = np.zeros((4, 3), dtype=np.float32)
    valid = (face_mask > 125).astype(np.uint8)
    if not np.any(valid) or not np.any(tone_mask > 20):
        return result
    lab = rgb_to_lab(image)
    metrics = compute_ita_metrics(rgb_to_lab(metric_image), metric_mask)
    light = lab[..., 0]
    low = cv2.GaussianBlur(light, (0, 0), max(0.65, min(2.0, face_width * 0.0045)))
    high = light - low
    alpha = smoothstep(tone_mask.astype(np.float32) / 255.0, 0.04, 0.46)[..., None]
    original = limit_skin_shadow_artifacts(source, image, face_width)

    def response(whitening: float, unification: float) -> tuple[float, ...]:
        lifted, red, yellow = _apply_whitening(
            low, lab[..., 1], lab[..., 2], high, metrics, whitening,
            unification, None if child_safe else group_target_l, eyeshadow, makeup,
        )
        adjusted = lab_to_rgb(np.stack((np.clip(lifted + high, 0.0, 100.0), red, yellow), axis=-1))
        blended = np.rint(image * (1.0 - alpha) + adjusted * alpha).astype(np.uint8)
        protected = limit_skin_shadow_artifacts(source, blended, face_width)
        return cv2.mean(protected.astype(np.float32) - original, mask=valid)[:3]

    for index in range(1 if child_safe else 4):
        result[index] = response((index + 1) * 0.25, 0.0)
    if child_safe:
        result[1:] = result[0]
    elif group_target_l is not None and metrics.l_med < group_target_l - 1.2:
        # The group lift tracks max(whitening, 0.78 * unification). Sample
        # only its extra contribution, leaving the four base points reusable.
        full = np.asarray(response(0.25, 1.0), dtype=np.float32)
        slope = (full - result[0]) / (0.78 - 0.25)
        return np.vstack((result, slope))
    return result


def apply_adaptive_skin_tone(
    image: RGBImage,
    landmarks: Landmarks | None,
    clean_skin_mask: Mask,
    *,
    whitening_strength: float,
    unify_strength: float,
    makeup_guard: MakeupAndContourGuard | None = None,
    apply_makeup_vibrance: bool = False,
    group_target_l: float | None = None,
) -> RGBImage:
    """Apply ITA-adaptive skin brightening, reflectance tone evening, and makeup vibrance protection."""
    s_white = float(min(1.0, max(0.0, whitening_strength)))
    s_unify = float(min(1.0, max(0.0, unify_strength)))
    if (s_white <= 0.0 and s_unify <= 0.0 and not apply_makeup_vibrance) or not np.any(clean_skin_mask > 20):
        return image.copy()

    face_width = effective_face_width(landmarks, clean_skin_mask)
    lab = rgb_to_lab(image)
    light, red, yellow = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    guard = (
        makeup_guard
        if makeup_guard is not None
        else detect_makeup_and_contour_mask(lab, landmarks, clean_skin_mask, face_width)
    )
    skin_weight = clean_skin_mask.astype(np.float32) / 255.0
    pure_w = smoothstep(skin_weight, 0.25, 0.75)
    if float(pure_w.max()) < 0.05:
        pure_w = skin_weight

    # Extrapolate smooth edge skin prior to band separation so feathered hairline borders never collapse to zero.
    sigma_infill = max(2.2, face_width * 0.016)
    l_fill = infill_masked_channel(light, pure_w, sigma_infill)
    a_fill = infill_masked_channel(red, pure_w, sigma_infill)
    b_fill = infill_masked_channel(yellow, pure_w, sigma_infill)

    # Separate fine micro-pore band strictly untouched while adjusting low-frequency reflectance.
    sigma_pore = max(0.65, min(2.0, face_width * 0.0045))
    l_low = _normalized_gauss(light, pure_w, sigma_pore, l_fill)
    a_low = _normalized_gauss(red, pure_w, sigma_pore, a_fill)
    b_low = _normalized_gauss(yellow, pure_w, sigma_pore, b_fill)
    l_high = light - l_low
    a_high = red - a_low
    b_high = yellow - b_low

    out_l_low = l_low.copy()
    out_a_low = a_low.copy()
    out_b_low = b_low.copy()

    # Stage 1: Reflectance skin tone unification targeting blotchy perioral yellowness,
    # localized blotchy redness outside blush/eyeshadow, and broad corner dullness.
    if s_unify > 0.0:
        unify_ref_w = np.clip(
            pure_w * (1.0 - 0.85 * guard.makeup_mask) * (1.0 - 0.80 * guard.nose_contour_mask),
            0.0,
            1.0,
        )
        if float(unify_ref_w.max()) < 0.05:
            unify_ref_w = pure_w
        ref_sigma = max(4.0, face_width * 0.068)
        ref_l_field = _normalized_gauss(l_low, unify_ref_w, ref_sigma, l_fill)
        ref_a_field = _normalized_gauss(a_low, unify_ref_w, ref_sigma, a_fill)
        ref_b_field = _normalized_gauss(b_low, unify_ref_w, ref_sigma, b_fill)

        unify_protect = np.clip(
            (1.0 - np.clip(guard.makeup_mask * 1.35, 0.0, 1.0)) * (1.0 - 0.85 * guard.nose_contour_mask),
            0.0,
            1.0,
        )
        # Attenuate blotchy yellowness and non-blush blotchy redness without flattening cheek color.
        yellow_blotch = np.maximum(0.0, b_low - ref_b_field)
        yellow_gate = smoothstep(yellow_blotch, 0.9, 3.8)
        red_blotch = np.maximum(0.0, a_low - ref_a_field)
        red_gate = smoothstep(red_blotch, 1.8, 5.2)
        chroma_even = np.maximum(yellow_gate, red_gate) * unify_protect * s_unify * pure_w

        out_a_low = out_a_low + np.clip(ref_a_field - out_a_low, -5.5, 4.0) * chroma_even * 0.56
        out_b_low = out_b_low + np.clip(ref_b_field - out_b_low, -8.5, 5.5) * chroma_even * 0.66

        # Even out patchy dark & grayish-dull areas subtly while preserving natural 3D face shading.
        l_dip = ref_l_field - l_low
        l_blotch_gate = smoothstep(l_dip, 1.0, 4.8) * (1.0 - smoothstep(l_dip, 9.0, 17.0)) * pure_w
        out_l_low = out_l_low + np.clip(l_dip, 0.0, 9.0) * 0.32 * l_blotch_gate * unify_protect * s_unify
        # Neutralize dull greenish-gray shadow casts (low a* in darker lower cheek / perioral zones).
        gray_dull = (
            smoothstep(ref_a_field - a_low, 0.5, 2.6)
            * (0.35 + 0.65 * l_blotch_gate)
            * pure_w
            * unify_protect
            * s_unify
        )
        out_a_low = out_a_low + np.clip(ref_a_field - out_a_low, 0.0, 3.6) * gray_dull * 0.48

    # Stage 2: ITA-adaptive face brightening + multi-face collaborative lift + warm peach vitality.
    if s_white > 0.0:
        metrics = compute_ita_metrics(lab, clean_skin_mask)
        out_l_low, out_a_low, out_b_low = _apply_whitening(
            out_l_low, out_a_low, out_b_low, l_high, metrics, s_white, s_unify, group_target_l,
            guard.eyeshadow_mask, guard.makeup_mask,
        )

    # Stage 3: Pure-pigment vibrance restoration strictly where genuine makeup excess exists.
    if apply_makeup_vibrance and float(guard.makeup_mask.max()) > 0.02:
        core = clean_skin_mask > 150
        if np.any(core):
            base_a = float(np.percentile(a_low[core], 40))
            base_b = float(np.percentile(b_low[core], 40))
            a_excess = np.maximum(0.0, out_a_low - base_a)
            b_excess = np.maximum(0.0, out_b_low - base_b)
            # Only enrich pixels that natively carry higher blush/eyeshadow pigment (>1.1 LAB excess).
            vibrance_gate = smoothstep(a_excess, 1.1, 4.5) * np.clip(
                guard.eyeshadow_mask * 1.15 + guard.blush_mask * 0.90,
                0.0,
                1.0,
            )
            out_a_low = out_a_low + np.minimum(3.2, a_excess * 0.22) * vibrance_gate
            out_b_low = out_b_low + np.minimum(2.8, b_excess * 0.16) * vibrance_gate

    new_l = np.clip(out_l_low + l_high, 0.0, 100.0)
    new_a = out_a_low + a_high
    new_b = out_b_low + b_high

    converted = lab_to_rgb(np.stack((new_l, new_a, new_b), axis=-1))
    alpha = smoothstep(skin_weight, 0.04, 0.46)[..., None]
    blended = image.astype(np.float32) * (1.0 - alpha) + converted.astype(np.float32) * alpha
    out = image.copy()
    changed = skin_weight > 0.02
    out[changed] = np.rint(np.clip(blended[changed], 0.0, 255.0)).astype(np.uint8)
    return out
