"""AI Auto-Pilot: face-aware automatic exposure, white balance, and preset recommendation."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from portrait_craft.core.precision import analysis_rgb8
from portrait_craft.retouch.adjustments import lightness_before_tone
from portrait_craft.retouch.demographics import (
    FaceDemographics,
    VisionSuiteFaceAttributeClassifier,
    estimate_face_demographics,
)
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite, get_builtin_micro_suite
from portrait_craft.retouch.skin_tone import _scalar_smoothstep
from portrait_craft.retouch.tonal_math import rgb_to_lab_float, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite

SceneKind = Literal[
    "backlit",
    "overexposed",
    "underexposed",
    "warm_indoor",
    "cool_shade",
    "balanced",
]


class AutoPilotResult(BaseModel):
    """Recommended darkroom tone/WB offsets and scene diagnosis for one portrait."""

    exposure: float = Field(default=0.0, ge=-4.0, le=4.0)
    contrast: float = Field(default=0.0, ge=-1.0, le=1.0)
    highlights: float = Field(default=0.0, ge=-1.0, le=1.0)
    shadows: float = Field(default=0.0, ge=-1.0, le=1.0)
    whites: float = Field(default=0.0, ge=-1.0, le=1.0)
    blacks: float = Field(default=0.0, ge=-1.0, le=1.0)
    temperature: float = Field(default=0.0, ge=-1.0, le=1.0)
    tint: float = Field(default=0.0, ge=-1.0, le=1.0)
    recommended_preset: str = "natural_portrait"
    auto_subject_adaptation: bool = True
    scene_kind: SceneKind = "balanced"
    scene_diagnosis: str = ""
    faces_detected: int = Field(default=0, ge=0)
    face_luma_median: float | None = Field(default=None, ge=0.0, le=1.0)
    background_luma_median: float | None = Field(default=None, ge=0.0, le=1.0)
    aesthetic_score: float | None = Field(default=None, ge=0.0, le=100.0)
    ai_models_used: list[str] = Field(default_factory=list)


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, value)))


def _srgb_to_linear(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4)).astype(np.float32)


def _lstar_to_linear_y(l_star: float) -> float:
    level = max(0.0, min(100.0, l_star)) / 100.0
    if level > 0.08:
        return float(((level + 0.16) / 1.16) ** 3)
    return float((level * 100.0) / 903.3)


def _meter_faces(
    faces: Sequence[AnalyzedFace], src_h: int, src_w: int, lab: NDArray[np.float32],
) -> tuple[NDArray[np.bool_], tuple[float, float, float] | None, float]:
    """Measure each face independently so a tiny crop change cannot switch subjects."""
    dst_h, dst_w = lab.shape[:2]
    sx, sy = dst_w / src_w, dst_h / src_h
    union = np.zeros((dst_h, dst_w), dtype=np.bool_)
    samples, weights = [], []
    skin_weight = 0.0
    for face in faces:
        if face.skin_mask is not None and face.skin_mask.size:
            mask = cv2.resize(face.skin_mask, (dst_w, dst_h), interpolation=cv2.INTER_AREA) > 128
        else:
            mask = np.zeros_like(union)
        measured_skin = bool(np.any(mask))
        if not measured_skin:
            x0, y0, x1, y1 = face.bounds
            left, top = max(0, round(x0 * sx)), max(0, round(y0 * sy))
            right, bottom = min(dst_w, round(x1 * sx)), min(dst_h, round(y1 * sy))
            if left >= right or top >= bottom:
                continue
            mask[top:bottom, left:right] = True
        union |= mask
        pixels = lab[mask]
        n = len(pixels)
        # Trim bright glints and shadows. Weight by apparent face width,
        # discounting tiny detections with little reliable skin.
        trim = n // 4
        center = np.sort(pixels, axis=0)[trim:n - trim]
        samples.append(center.mean(axis=0, dtype=np.float64))
        weights.append(math.sqrt(n) * min(1.0, n / 64.0))
        if measured_skin:
            skin_weight += weights[-1]
    if np.count_nonzero(union) < 32:
        return union, None, 0.0
    light, a, b = np.average(samples, axis=0, weights=weights)
    return union, (float(light), float(a), float(b)), skin_weight / sum(weights)


def _estimate_shades_of_gray_wb(
    rgb_small: NDArray[np.float32],
    lab_small: NDArray[np.float32],
    exclude_mask: NDArray[np.bool_] | None = None,
) -> tuple[float, float, float]:
    """Estimate (temperature, tint, confidence) from Minkowski p=6 Shades-of-Gray illuminant."""
    lin = _srgb_to_linear(np.clip(rgb_small, 0.0, 1.0))
    l_ch = lab_small[:, :, 0]
    a_ch = lab_small[:, :, 1]
    b_ch = lab_small[:, :, 2]

    # Don't fall back to skin as a gray reference on a clipped white set.
    # Taper uncertain samples so a small cast change can't flip the illuminant.
    if exclude_mask is not None:
        weights = smoothstep(l_ch, 4, 16) * (1.0 - smoothstep(l_ch, 87, 99))
        weights *= smoothstep(np.min(rgb_small, axis=2), 0.0, 0.06)
        weights *= 1.0 - smoothstep(np.max(rgb_small, axis=2), 0.91, 1.0)
        weights[exclude_mask] = 0
        support = float(weights.sum())
        if support <= 1e-5:
            return 0.0, 0.0, 0.0
        confidence_scale = _scalar_smoothstep(support, 0.0, max(64.0, 0.12 * l_ch.size))
        weights /= support
        illuminant = np.sum(np.power(lin, 6) * weights[..., None], axis=(0, 1), dtype=np.float64) ** (1.0 / 6)
        chroma = np.hypot(a_ch, b_ch)
        scene_chroma = float(np.sum(chroma * weights))
        neutral_ratio = float(np.sum((1.0 - smoothstep(chroma, 15, 35)) * weights))
    else:
        valid = (l_ch >= 8.0) & (l_ch <= 94.0) & (np.max(rgb_small, axis=2) < 0.97) & (np.min(rgb_small, axis=2) > 0.02)
        if int(np.count_nonzero(valid)) < 32:
            valid = np.ones(rgb_small.shape[:2], dtype=np.bool_)
        lin_sel = np.clip(lin[valid], 1e-4, 1.0)
        illuminant = np.power(np.mean(np.power(lin_sel, 6.0), axis=0), 1.0 / 6.0)
        chroma_vals = np.hypot(a_ch[valid], b_ch[valid])
        scene_chroma = float(np.median(chroma_vals))
        neutral_ratio = float(np.mean(chroma_vals < 26.0))
        confidence_scale = 1.0
    mean_val = float(np.mean(illuminant))
    if mean_val <= 1e-4 or not np.all(np.isfinite(illuminant)):
        return 0.0, 0.0, 0.0

    # Normalize illuminant to mid-gray reflectance and inspect its Lab chromaticity
    norm_lin = np.clip(illuminant / mean_val * 0.22, 0.0, 1.0)
    norm_srgb = np.where(norm_lin <= 0.0031308, norm_lin * 12.92, 1.055 * np.power(norm_lin, 1.0 / 2.4) - 0.055)
    ill_lab = rgb_to_lab_float(norm_srgb.reshape(1, 1, 3).astype(np.float32))[0, 0]
    ill_a = float(ill_lab[1])
    ill_b = float(ill_lab[2])

    # Convert Lab neutral correction to darkroom slider units:
    # darkroom applies delta_b = 20 * temperature, delta_a = 10 * tint + 2.5 * temperature
    raw_temp = -ill_b / 20.0
    raw_tint = (-ill_a - 2.5 * raw_temp) / 10.0

    # Dampen confidence when scene is dominated by highly saturated color (e.g. foliage or red wall)
    sat_damping = _clamp(1.0 - max(0.0, scene_chroma - 18.0) / 36.0, 0.05, 1.0)
    confidence = _clamp(sat_damping * (0.25 + 0.75 * neutral_ratio), 0.04, 0.95)
    bounded_temp = _clamp(raw_temp * 0.72, -0.65, 0.65)
    bounded_tint = _clamp(raw_tint * 0.68, -0.45, 0.45)
    return bounded_temp * confidence_scale, bounded_tint * confidence_scale, confidence * confidence_scale


def _portrait_balance(
    red: float, yellow: float, env_temp: float, env_tint: float, confidence: float,
    fivek_temp: float | None, fivek_tint: float | None,
) -> tuple[float, float]:
    """Cross-check the illuminant against skin in Lab before mapping to the two controls."""
    # A naturally warm complexion can have both high a* and high b*.
    # Discount the shared warmth when deciding if skin alone suggests a
    # severe cast. Keep sensitivity to yellow light and green/magenta shifts.
    a0, b0 = 14.0 - red, 16.0 - yellow
    warm = min(0.0, max(a0, b0))
    distance = math.hypot(a0 - warm, b0 - 0.25 * warm)
    extreme = _scalar_smoothstep(distance, 9, 15)
    split = _scalar_smoothstep(abs(a0 - b0), 5, 11)

    def axis(skin: float, neutral: float, hint: float) -> float:
        strength = _scalar_smoothstep(abs(skin), 4.5, 11)
        agree = _scalar_smoothstep(skin * neutral, -4, 16)
        trust = confidence * _scalar_smoothstep(abs(neutral), 0.25, 2.5)
        # A large off-skin shift without comparable evidence on the face
        # is often a colourful background. Avoid neutralising that colour.
        joint = agree * _scalar_smoothstep(abs(skin) - abs(neutral), -4, 1)
        primary = 0.72 * extreme + (1 - extreme) * strength * (0.05 + 0.65 * trust * joint)
        ambient = trust * (0.24 + 0.76 * joint)
        delta = (primary * skin + ambient * neutral) / max(1.0, 0.95 * (primary + ambient))
        weight = 0.32 + 0.68 * max(strength, extreme, split)
        # A creative LUT can reinforce a cast correction but should not
        # tint a neutral scene by itself.
        return weight * (delta + 0.12 * hint * _scalar_smoothstep(hint * delta, 0, 4))

    fivek_temp = fivek_temp or 0.0
    fivek_tint = fivek_tint or 0.0
    a = axis(a0, 10 * env_tint + 2.5 * env_temp, 10 * fivek_tint + 2.5 * fivek_temp)
    b = axis(b0, 20 * env_temp, 20 * fivek_temp)
    # The temperature control also contributes 2.5 a* per unit.
    temp = _clamp(b / 20.0, -0.55, 0.55)
    return temp, (a - 2.5 * temp) / 10.0


def _recommend_preset(
    *,
    scene_kind: SceneKind,
    faces: Sequence[AnalyzedFace],
    demographics: Sequence[FaceDemographics],
    is_studio_backdrop: bool,
) -> str:
    has_child = any(d.age_group == "child" for d in demographics)
    if has_child:
        return "natural_family" if len(faces) >= 2 else "child_safe"
    if scene_kind == "backlit":
        return "backlit_warm"
    if is_studio_backdrop and len(faces) >= 1:
        return "studio_portrait"
    if len(faces) >= 2:
        return "natural_portrait"
    if len(faces) == 1:
        return "commercial_portrait"
    return "natural_portrait"


def _band(values: NDArray[np.float32], low: float, high: float) -> float:
    """Average a rank interval in a sorted luminance sample."""
    start = int(low * values.size)
    stop = max(start + 1, round(high * values.size))
    return float(np.mean(values[start:stop], dtype=np.float64))


def _portrait_scene(light: NDArray[np.float32]) -> tuple[float, ...]:
    # Use tail means instead of isolated percentiles. A small change in the
    # area of a white dress can otherwise flip the contrast and white point.
    sample = np.sort(light, axis=None)
    return (
        _band(sample, 0, 0.04), _band(sample, 0, 0.10), _band(sample, 0.35, 0.65),
        _band(sample, 0.80, 1), _band(sample, 0.90, 1), _band(sample, 0.96, 1),
    )


def _portrait_tone(
    light: float, *, scene: tuple[float, ...], bg_med: float, bg_p75: float,
    near_white: float, sky: float, peak: float, backlight_hint: float, exposure_hint: float,
) -> tuple[float, float, float, float, float, float]:
    """Meter the portrait separately from the hard thresholds used for scene names."""
    p02, p05, p50, p90, p95, p98 = scene
    spread = p95 - p05
    bright = max(_scalar_smoothstep(p50, 67, 81), _scalar_smoothstep(near_white, 0.04, 0.24) * _scalar_smoothstep(p90, 80, 96))
    low = 1 - _scalar_smoothstep(light, 35, 57)
    high = _scalar_smoothstep(light, 70, 90)
    backlit = (
        (1 - _scalar_smoothstep(light - backlight_hint, 44, 62))
        * max(_scalar_smoothstep(bg_p75 - light + backlight_hint, 11, 26), _scalar_smoothstep(bg_med - light, 8, 22))
        * max(_scalar_smoothstep(bg_p75, 58, 78), _scalar_smoothstep(near_white, 0, 0.12), _scalar_smoothstep(sky, 0.04, 0.24))
    )
    pressure = _clamp((p50 - 54) / 24 + near_white, 0, 1)
    deficit = _clamp((62.0 - light) / 30.0, 0, 1)
    dark = _clamp((40.0 - light) / 12.0, 0, 1)
    flat = _clamp((60.0 - spread) * 0.006, 0, 0.20)
    contrast = (1 - backlit) * (flat * (1.0 - 0.75 * bright) + low * 0.04) + backlit * (0.03 + 0.03 * deficit)
    shadows = max(0.14 * (1 - _scalar_smoothstep(p05, 5, 16)) * (1 - _scalar_smoothstep(light, 48, 63)),
                  low * (0.21 + 0.20 * dark), 0.012 * max(59 - light, 0) * bright)
    shadows = shadows * (1 - backlit) + backlit * (0.055 + 0.08 * deficit + 0.2 * dark + 0.07 * pressure)
    blacks = -_clamp((p02 - 11) * 0.01, 0, 0.22) * (1 - 0.9 * bright) * (1 - backlit)
    excess = _clamp((bg_p75 - 66) / 30, 0, 1)
    recovery = min(0.17, 0.10 + near_white * 0.4) * max(_scalar_smoothstep(p98, 89, 100), _scalar_smoothstep(near_white, 0, 0.15))
    highlights = -max(recovery, bright * min(0.13, 0.06 + 0.28 * near_white), 0.31 * high)
    highlights += backlit * (-min(0.64, 0.30 + 0.26 * excess + 0.35 * near_white) - highlights)
    whites = _clamp((84.0 - p98) * 0.008, 0, 0.20) * (1 - max(bright, low, high))
    whites -= max(bright * min(0.11, 0.055 + near_white * 0.15), 0.15 * high)
    whites += backlit * (-(0.205 + 0.27 * excess) - whites)

    # Keep normally exposed skin close to its original value. Lift shadows,
    # then roll off very bright faces without reversing their lightness order.
    target = float(np.interp(light, (0, 20, 42, 56, 73, 82, 100), (0, 32, 53, 56.7, 72, 74.7, 78)))
    target += 4.5 * low * (1 - _scalar_smoothstep(p90, 35, 75))
    target += backlit * (2.8 - 2.5 * pressure)
    target += 2.0 * exposure_hint * (1.0 - max(low, bright, high, backlit))

    def exposure_for_target() -> float:
        level = lightness_before_tone(
            target, contrast=contrast, shadows=shadows, highlights=highlights, blacks=blacks, whites=whites,
        )
        ev = math.log2(max(1e-5, _lstar_to_linear_y(level)) / max(0.002, _lstar_to_linear_y(light)))
        return _clamp(ev, 0.48 - 1.83 * _scalar_smoothstep(light, 23, 46), 1.55 - 0.85 * pressure)

    exposure = exposure_for_target()
    if exposure > 0:
        # In mixed backlight a large EV correction can raise the blacks
        # twice, especially on hair, pupils and spectacle frames. Reserve
        # shadow fill for a uniformly dark face. If the face already has
        # bright accents and the frame spans deep blacks to bright lights,
        # anchor the toe while keeping the same metered skin midtone.
        gray = 1.055 * _lstar_to_linear_y(light) ** (1.0 / 2.4) - 0.055
        anchor = (
            backlit * _scalar_smoothstep(exposure, 0.40, 1.0)
            * _scalar_smoothstep(peak - gray, 0.20, 0.44)
            * _scalar_smoothstep(spread, 56, 78)
            * (1.0 - _scalar_smoothstep(p05, 3, 16))
            * _scalar_smoothstep(light, 26, 40)
        )
        if anchor > 0.0:
            shadows += anchor * (-0.15 - shadows)
            contrast *= 1.0 - 0.5 * anchor
            exposure = exposure_for_target()
        # Warm skin may run out of red well before L* clips.
        risk = _scalar_smoothstep(peak * 2 ** (exposure / 2.4), 0.90, 1.03)
        highlights = min(highlights, -min(0.14, 1.6 * exposure) * risk)
        if whites > 0.0:
            whites *= 1 - risk * _scalar_smoothstep(exposure, 0.0, 0.08)
        exposure = exposure_for_target()
    return exposure, contrast, highlights, shadows, whites, blacks


def _bright_frame(median: float, p90: float, clip: float) -> bool:
    return median > 74.0 or (clip >= 0.14 and p90 > 88.0)


def _scene_tone(
    scene: tuple[float, ...], clip_hi: float, fivek_ev_hint: float,
) -> tuple[SceneKind, float, float, float, float, float, float]:
    """Keep whole-frame metering for landscapes and insufficient skin samples."""
    p02, p05, p50, p90, p95, p98 = scene
    spread = p95 - p05
    exposure = 0.0
    contrast = 0.0
    highlights = 0.0
    shadows = 0.0
    whites = 0.0
    blacks = 0.0

    if p50 > 74.0 or (clip_hi >= 0.14 and p90 > 88.0):
        scene_kind: SceneKind = "overexposed"
        target_l = 54.0
        current_y = max(0.04, _lstar_to_linear_y(p50))
        target_y = max(0.04, _lstar_to_linear_y(target_l))
        raw_ev = math.log2(target_y / current_y)
        exposure = _clamp(raw_ev * 0.78, -1.35, -0.22)
        highlights = _clamp(-(0.34 + 0.9 * clip_hi + max(0.0, p50 - 75.0) * 0.015), -0.80, -0.28)
        whites = _clamp(-(0.16 + 0.65 * clip_hi), -0.48, -0.12)
        blacks = _clamp(-0.08 - max(0.0, p02 - 14.0) * 0.01, -0.24, -0.04)
        contrast = 0.06 if spread < 60.0 else 0.0
    elif p50 < 36.0:
        scene_kind = "underexposed"
        target_l = 50.0
        current_y = max(0.012, _lstar_to_linear_y(p50))
        target_y = max(0.03, _lstar_to_linear_y(target_l))
        raw_ev = math.log2(target_y / current_y)
        exposure = _clamp(raw_ev * 0.72, 0.25, 1.55)
        shadows = _clamp(0.16 + max(0.0, 48.0 - p50) * 0.010, 0.14, 0.45)
        if p95 > 82.0 or clip_hi > 0.03:
            highlights = _clamp(-(0.18 + 0.8 * clip_hi), -0.45, -0.10)
        if p02 > 10.0:
            blacks = _clamp(-(p02 - 8.0) * 0.012, -0.18, 0.0)
        contrast = _clamp(0.04 + (0.08 if spread < 45.0 else 0.0), 0.0, 0.16)
    else:
        scene_kind = "balanced"
        target_l = 52.0
        if abs(target_l - p50) >= 3.5:
            current_y = max(0.02, _lstar_to_linear_y(p50))
            target_y = max(0.02, _lstar_to_linear_y(target_l))
            exposure = _clamp(math.log2(target_y / current_y) * 0.55 + fivek_ev_hint * 0.35, -0.38, 0.42)
        elif abs(fivek_ev_hint) >= 0.06:
            exposure = _clamp(fivek_ev_hint * 0.55, -0.25, 0.25)
        if spread < 56.0:
            contrast = _clamp((56.0 - spread) * 0.006, 0.05, 0.22)
        if clip_hi > 0.04 or p98 > 95.0:
            highlights = _clamp(-(0.14 + 0.9 * clip_hi), -0.42, -0.08)
        elif p98 < 84.0:
            whites = _clamp((84.0 - p98) * 0.008, 0.04, 0.20)
        if p02 > 13.0:
            blacks = _clamp(-(p02 - 11.0) * 0.010, -0.22, -0.04)
    return scene_kind, exposure, contrast, highlights, shadows, whites, blacks


def compute_autopilot(
    rgb_float: NDArray[np.float32],
    faces: Sequence[AnalyzedFace],
    *,
    vision_suite: HeavyAIVisionSuite | None = None,
    subject_matte: NDArray[np.float32] | None = None,
    micro_suite: BuiltinMicroModelSuite | None = None,
    source_sha256: str | None = None,
) -> AutoPilotResult:
    """Analyze tone, backlight/clipping, illuminant + skin WB, and recommend a preset using AI vision & micro-IQA."""
    arr = np.clip(np.asarray(rgb_float, dtype=np.float32), 0.0, 1.0)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("compute_autopilot expects an H x W x 3 float32 RGB image.")

    ai_models_used: list[str] = []
    src_h, src_w = arr.shape[:2]
    max_side = max(src_h, src_w)
    if max_side > 384:
        scale = 384.0 / float(max_side)
        dst_w = max(8, int(round(src_w * scale)))
        dst_h = max(8, int(round(src_h * scale)))
        rgb_small = cv2.resize(arr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
    else:
        dst_h, dst_w = src_h, src_w
        rgb_small = arr

    u8_small = np.rint(np.clip(rgb_small, 0.0, 1.0) * 255.0).astype(np.uint8)
    resolved_micro = micro_suite if micro_suite is not None else get_builtin_micro_suite()
    iqa_pred = resolved_micro.predict_portrait_iqa(u8_small) if resolved_micro is not None else None
    if iqa_pred is not None:
        ai_models_used.append(iqa_pred.model_id)

    # --- 0. Official Apache-2.0 MIT-Adobe FiveK Expert-C Adaptive 3D LUT Neural Prior ---
    fivek_pred = resolved_micro.predict_fivek_adaptive_3dlut(rgb_small) if resolved_micro is not None else None
    fivek_wb_temp: float | None = None
    fivek_wb_tint: float | None = None
    fivek_ev_hint: float = 0.0
    if fivek_pred is not None:
        _fk_weights, fk_lut33 = fivek_pred
        ai_models_used.append("pc_fivek_adaptive_3dlut_v1")
        gray_nodes_in = np.array([[[0.25, 0.25, 0.25], [0.50, 0.50, 0.50], [0.75, 0.75, 0.75]]], dtype=np.float32)
        gray_nodes_out = np.stack([fk_lut33[8, 8, 8], fk_lut33[16, 16, 16], fk_lut33[24, 24, 24]], axis=0)[None, ...]
        lab_in = rgb_to_lab_float(gray_nodes_in)[0]
        lab_out = rgb_to_lab_float(gray_nodes_out)[0]
        da_fk = float(0.25 * (lab_out[0, 1] - lab_in[0, 1]) + 0.50 * (lab_out[1, 1] - lab_in[1, 1]) + 0.25 * (lab_out[2, 1] - lab_in[2, 1]))
        db_fk = float(0.25 * (lab_out[0, 2] - lab_in[0, 2]) + 0.50 * (lab_out[1, 2] - lab_in[1, 2]) + 0.25 * (lab_out[2, 2] - lab_in[2, 2]))
        fivek_wb_temp = _clamp((db_fk / 20.0) * 0.65, -0.55, 0.55)
        fivek_wb_tint = _clamp(((da_fk - 2.5 * fivek_wb_temp) / 10.0) * 0.65, -0.40, 0.40)
        mid_lin_in = max(0.04, _lstar_to_linear_y(float(lab_in[1, 0])))
        mid_lin_out = max(0.04, _lstar_to_linear_y(float(lab_out[1, 0])))
        fivek_ev_hint = _clamp(math.log2(mid_lin_out / mid_lin_in) * 0.45, -0.35, 0.35)

    lab_small = rgb_to_lab_float(rgb_small)
    l_ch = lab_small[:, :, 0]
    a_ch = lab_small[:, :, 1]
    b_ch = lab_small[:, :, 2]

    p02, p05, p50, p90, p95, p98 = np.percentile(l_ch, [2.0, 5.0, 50.0, 90.0, 95.0, 98.0]).tolist()
    clip_hi = float(np.mean(l_ch > 94.0))

    face_mask, portrait, skin_support = _meter_faces(faces, src_h, src_w, lab_small)
    has_face_pixels = portrait is not None

    resolved_matte = subject_matte
    if resolved_matte is None and vision_suite is not None:
        matte_pred = vision_suite.predict_matte(u8_small, source_sha256=source_sha256)
        if matte_pred is not None:
            resolved_matte = matte_pred[0]
            ai_models_used.append(matte_pred[1])

    if resolved_matte is not None and resolved_matte.size > 0:
        matte_small = (
            resolved_matte
            if resolved_matte.shape == (dst_h, dst_w)
            else cv2.resize(resolved_matte.astype(np.float32), (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        )
        # True semantic background excludes clothing (e.g. bright white wedding dress) from background luma!
        cand_bg = (matte_small < 0.25) & (~face_mask)
        if int(np.count_nonzero(cand_bg)) >= 64:
            bg_mask = cand_bg
        elif has_face_pixels:
            k = max(3, int(round(min(dst_h, dst_w) * 0.04)) | 1)
            bg_mask = ~(cv2.dilate(face_mask.astype(np.uint8) * 255, np.ones((k, k), dtype=np.uint8)) > 0)
        else:
            bg_mask = np.ones((dst_h, dst_w), dtype=np.bool_)
    elif has_face_pixels:
        k = max(3, int(round(min(dst_h, dst_w) * 0.04)) | 1)
        dilated_face = cv2.dilate(face_mask.astype(np.uint8) * 255, np.ones((k, k), dtype=np.uint8)) > 0
        bg_mask = ~dilated_face
    else:
        bg_mask = np.ones((dst_h, dst_w), dtype=np.bool_)
    has_bg_pixels = int(np.count_nonzero(bg_mask)) >= 64

    scene_sky_ratio = 0.0
    if vision_suite is not None:
        scene_maps = vision_suite.predict_scene_parsing(u8_small, source_sha256=source_sha256)
        if scene_maps is not None:
            ai_models_used.append(scene_maps.model_id)
            sky_small = (
                scene_maps.sky
                if scene_maps.sky.shape == (dst_h, dst_w)
                else cv2.resize(scene_maps.sky, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
            )
            scene_sky_ratio = float((sky_small > 0.45).mean())

    bg_l_med = float(np.median(l_ch[bg_mask])) if has_bg_pixels else p50
    bg_l_p75 = float(np.percentile(l_ch[bg_mask], 75.0)) if has_bg_pixels else p90
    bg_l_std = float(np.std(l_ch[bg_mask])) if has_bg_pixels else float(np.std(l_ch))
    bg_chroma_std = (
        float(np.std(np.hypot(a_ch[bg_mask], b_ch[bg_mask])))
        if has_bg_pixels
        else float(np.std(np.hypot(a_ch, b_ch)))
    )
    geom_studio = has_bg_pixels and bg_l_std < 11.5 and bg_chroma_std < 8.5
    nn_studio = iqa_pred is not None and iqa_pred.studio_backdrop_prob >= 0.72 and bg_l_std < 15.0
    is_studio_backdrop = bool((geom_studio or nn_studio) and scene_sky_ratio < 0.08)

    # --- 1. Exposure & Tone Solver ---
    # Portrait recipes should vary continuously across scene labels. A bright
    # set or a white dress alone is not evidence of overexposed skin.
    scene_kind: SceneKind
    if portrait is None:
        scene_kind, exposure, contrast, highlights, shadows, whites, blacks = _scene_tone(
            (p02, p05, p50, p90, p95, p98), clip_hi, fivek_ev_hint,
        )
    else:
        face_light = portrait[0]
        nn_backlit_boost = 3.0 if (iqa_pred is not None and iqa_pred.backlight_prob >= 0.65) else 0.0
        is_backlit = (
            face_light < (54.0 + nn_backlit_boost)
            and (
                (bg_l_p75 - face_light) >= (18.0 - nn_backlit_boost)
                or (bg_l_med - face_light) >= (13.0 - nn_backlit_boost * 0.8)
            )
            and (bg_l_p75 >= 68.0 or clip_hi >= 0.04 or scene_sky_ratio >= 0.15)
        )
        if is_backlit:
            scene_kind = "backlit"
        elif face_light > 77.5:
            scene_kind = "overexposed"
        elif face_light < 47.0 and not _bright_frame(p50, p90, clip_hi):
            scene_kind = "underexposed"
        else:
            scene_kind = "balanced"
        background = np.sort(l_ch[bg_mask] if has_bg_pixels else l_ch.ravel())
        exposure, contrast, highlights, shadows, whites, blacks = _portrait_tone(
            face_light, scene=_portrait_scene(l_ch),
            bg_med=_band(background, 0.35, 0.65), bg_p75=_band(background, 0.60, 0.90), sky=scene_sky_ratio,
            near_white=float(np.mean(np.clip((l_ch - 90) / 8, 0, 1))),
            peak=_band(np.sort(np.max(rgb_small[face_mask], axis=1)), 0.98, 1.0),
            backlight_hint=3 * _scalar_smoothstep(iqa_pred.backlight_prob, 0.45, 0.85) if iqa_pred is not None else 0.0,
            exposure_hint=fivek_ev_hint,
        )

    # --- 2. White balance ---
    env_temp, env_tint, env_conf = _estimate_shades_of_gray_wb(
        rgb_small, lab_small, exclude_mask=face_mask if has_face_pixels else None
    )
    if portrait is not None:
        fused_temp, fused_tint = _portrait_balance(
            portrait[1], portrait[2], env_temp, env_tint, env_conf, fivek_wb_temp, fivek_wb_tint,
        )
    else:
        if fivek_wb_temp is not None and fivek_wb_tint is not None:
            env_temp = 0.68 * fivek_wb_temp + 0.32 * env_temp
            env_tint = 0.68 * fivek_wb_tint + 0.32 * env_tint
            env_conf = max(env_conf, 0.72)
        fused_temp = env_temp * env_conf
        fused_tint = env_tint * env_conf

    temperature = _clamp(fused_temp, -0.55, 0.55)
    tint_limit = 0.40
    if portrait is not None and abs(fused_tint) > tint_limit:
        # Extend the range only for a severe green/magenta cast. Red and yellow
        # rising together can be a warm complexion. Require independent evidence
        # outside the face, and discount box-only metering on unsegmented faces.
        red_shift, yellow_shift = 14.0 - portrait[1], 16.0 - portrait[2]
        separation = _scalar_smoothstep(abs(red_shift - yellow_shift), 9, 18)
        ambient_red = 10 * env_tint + 2.5 * env_temp
        agreement = _scalar_smoothstep(red_shift * ambient_red, 4, 28)
        tint_limit += 0.40 * separation * agreement * env_conf * skin_support
    tint = _clamp(fused_tint, -tint_limit, tint_limit)

    if portrait is not None:
        temperature *= _scalar_smoothstep(abs(temperature), 0.005, 0.04)
        tint *= _scalar_smoothstep(abs(tint), 0.005, 0.04)
    else:
        if abs(temperature) < 0.02:
            temperature = 0.0
        if abs(tint) < 0.02:
            tint = 0.0

    if scene_kind == "balanced":
        if temperature <= -0.14:
            scene_kind = "warm_indoor"
        elif temperature >= 0.14:
            scene_kind = "cool_shade"

    # --- 3. Demographics & Preset Recommendation ---
    demographics: list[FaceDemographics] = []
    attr_cls = VisionSuiteFaceAttributeClassifier(vision_suite) if vision_suite is not None else None
    if faces:
        u8_img = analysis_rgb8(arr)
        for face in faces:
            with contextlib.suppress(Exception):
                demo = estimate_face_demographics(u8_img, face, classifier=attr_cls)
                demographics.append(demo)
                if demo.source not in ("geometric-prior", "manual-override") and demo.source not in ai_models_used:
                    ai_models_used.append(demo.source)

    recommended_preset = _recommend_preset(
        scene_kind=scene_kind,
        faces=faces,
        demographics=demographics,
        is_studio_backdrop=is_studio_backdrop,
    )
    auto_subject_adaptation = len(faces) >= 1

    preset_labels = {
        "child_safe": "儿童原生保护",
        "natural_family": "自然家庭纪实",
        "backlit_warm": "暖阳逆光",
        "studio_portrait": "棚拍肖像",
        "natural_portrait": "自然质感人像",
        "commercial_portrait": "商业精修旗舰",
    }
    preset_cn = preset_labels.get(recommended_preset, recommended_preset)

    if scene_kind == "backlit":
        diagnosis = f"检测到逆光人像（主体偏暗、背景高光偏强），已自动压暗高光并提亮人物阴影，推荐「{preset_cn}」预设。"
    elif scene_kind == "overexposed":
        diagnosis = f"检测到画面过曝，已自动回拉曝光与高光以保护肤色和细节层次，推荐「{preset_cn}」预设。"
    elif scene_kind == "underexposed":
        diagnosis = f"检测到画面欠曝偏暗，已自动补偿曝光并温和提亮暗部，推荐「{preset_cn}」预设。"
    elif scene_kind == "warm_indoor":
        diagnosis = f"检测到室内偏暖黄光源，已结合人脸肤色锚定校正冷暖白平衡，推荐「{preset_cn}」预设。"
    elif scene_kind == "cool_shade":
        diagnosis = f"检测到阴影/冷调环境光，已温和增暖并优化肤色通透度，推荐「{preset_cn}」预设。"
    else:
        diagnosis = f"画面光比与白平衡较均衡，已完成微幅影调舒展与肤色校准，推荐「{preset_cn}」预设。"

    return AutoPilotResult(
        exposure=round(exposure, 3),
        contrast=round(contrast, 3),
        highlights=round(highlights, 3),
        shadows=round(shadows, 3),
        whites=round(whites, 3),
        blacks=round(blacks, 3),
        temperature=round(temperature, 3),
        tint=round(tint, 3),
        recommended_preset=recommended_preset,
        auto_subject_adaptation=auto_subject_adaptation,
        scene_kind=scene_kind,
        scene_diagnosis=diagnosis,
        faces_detected=len(faces),
        face_luma_median=round(float(np.median(l_ch[face_mask])) / 100.0, 4) if has_face_pixels else None,
        background_luma_median=round(bg_l_med / 100.0, 4) if has_bg_pixels else None,
        aesthetic_score=iqa_pred.aesthetic_score if iqa_pred is not None else None,
        ai_models_used=ai_models_used,
    )
