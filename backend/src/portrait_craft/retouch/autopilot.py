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

from portrait_craft.retouch.demographics import (
    FaceDemographics,
    VisionSuiteFaceAttributeClassifier,
    estimate_face_demographics,
)
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite, get_builtin_micro_suite
from portrait_craft.retouch.tonal_math import rgb_to_lab_float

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


def _build_face_skin_mask_small(
    faces: Sequence[AnalyzedFace],
    src_h: int,
    src_w: int,
    dst_h: int,
    dst_w: int,
) -> NDArray[np.bool_]:
    mask = np.zeros((dst_h, dst_w), dtype=np.uint8)
    sx = dst_w / max(1.0, float(src_w))
    sy = dst_h / max(1.0, float(src_h))
    for face in faces:
        if face.skin_mask is not None and face.skin_mask.size > 0 and int(np.count_nonzero(face.skin_mask > 128)) >= 16:
            resized = cv2.resize(face.skin_mask, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
            mask = np.maximum(mask, (resized > 128).astype(np.uint8) * 255)
        else:
            x0, y0, x1, y1 = face.bounds
            bx0 = max(0, min(dst_w - 1, int(round(x0 * sx))))
            by0 = max(0, min(dst_h - 1, int(round(y0 * sy))))
            bx1 = max(bx0 + 1, min(dst_w, int(round(x1 * sx))))
            by1 = max(by0 + 1, min(dst_h, int(round(y1 * sy))))
            mask[by0:by1, bx0:bx1] = 255
    return mask > 128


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

    valid = (l_ch >= 8.0) & (l_ch <= 94.0) & (np.max(rgb_small, axis=2) < 0.97) & (np.min(rgb_small, axis=2) > 0.02)
    if exclude_mask is not None and int(np.count_nonzero(valid & (~exclude_mask))) >= 64:
        sample_mask = valid & (~exclude_mask)
    else:
        sample_mask = valid
    if int(np.count_nonzero(sample_mask)) < 32:
        sample_mask = np.ones(rgb_small.shape[:2], dtype=np.bool_)

    lin_sel = np.clip(lin[sample_mask], 1e-4, 1.0)
    # Minkowski p=6 norm (Shades-of-Gray)
    p = 6.0
    illuminant = np.power(np.mean(np.power(lin_sel, p), axis=0), 1.0 / p)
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
    chroma_vals = np.hypot(a_ch[sample_mask], b_ch[sample_mask])
    chroma_med = float(np.median(chroma_vals))
    sat_damping = _clamp(1.0 - max(0.0, chroma_med - 18.0) / 36.0, 0.05, 1.0)
    neutral_ratio = float(np.mean(chroma_vals < 26.0))
    confidence = _clamp(sat_damping * (0.25 + 0.75 * neutral_ratio), 0.04, 0.95)
    bounded_temp = _clamp(raw_temp * 0.72, -0.65, 0.65)
    bounded_tint = _clamp(raw_tint * 0.68, -0.45, 0.45)
    return bounded_temp, bounded_tint, confidence


def _estimate_skin_anchor_wb(
    lab_small: NDArray[np.float32],
    face_mask: NDArray[np.bool_],
) -> tuple[float, float, float, float]:
    """Anchor white balance against natural human skin-tone ridge in CIE Lab."""
    a_med = float(np.median(lab_small[:, :, 1][face_mask]))
    b_med = float(np.median(lab_small[:, :, 2][face_mask]))

    # Natural portrait skin ridge across skin tones sits around a* in [9, 17], b* in [12, 22].
    # Keep a soft deadzone so healthy warm/fair skin is not over-neutralized.
    if b_med > 20.5:
        delta_b = 18.0 - b_med
    elif b_med < 11.0:
        delta_b = 14.0 - b_med
    else:
        delta_b = (16.0 - b_med) * 0.35

    if a_med < 7.5:
        delta_a = 10.5 - a_med
    elif a_med > 18.5:
        delta_a = 15.5 - a_med
    else:
        delta_a = (12.5 - a_med) * 0.28

    temp = delta_b / 20.0
    tint = (delta_a - 2.5 * temp) / 10.0
    return temp * 0.78, tint * 0.75, a_med, b_med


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

    p02, p05, p50, p90, p95, p98 = (
        float(v) for v in np.percentile(l_ch, [2.0, 5.0, 50.0, 90.0, 95.0, 98.0])
    )
    clip_hi = float(np.mean(l_ch > 94.0))
    spread = p95 - p05

    face_mask = _build_face_skin_mask_small(faces, src_h, src_w, dst_h, dst_w) if faces else np.zeros((dst_h, dst_w), dtype=np.bool_)
    has_face_pixels = int(np.count_nonzero(face_mask)) >= 32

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

    face_l_med = float(np.median(l_ch[face_mask])) if has_face_pixels else None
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
    exposure = 0.0
    contrast = 0.0
    highlights = 0.0
    shadows = 0.0
    whites = 0.0
    blacks = 0.0

    nn_backlit_boost = 3.0 if (iqa_pred is not None and iqa_pred.backlight_prob >= 0.65) else 0.0
    is_backlit = (
        face_l_med is not None
        and face_l_med < (54.0 + nn_backlit_boost)
        and (
            (bg_l_p75 - face_l_med) >= (18.0 - nn_backlit_boost)
            or (bg_l_med - face_l_med) >= (13.0 - nn_backlit_boost * 0.8)
        )
        and (bg_l_p75 >= 68.0 or clip_hi >= 0.04 or scene_sky_ratio >= 0.15)
    )
    is_overexposed = (
        (face_l_med is not None and face_l_med > 77.5)
        or p50 > 74.0
        or (clip_hi >= 0.14 and p90 > 88.0 and not is_backlit)
    )
    is_underexposed = (
        not is_backlit
        and not is_overexposed
        and (
            (face_l_med is not None and face_l_med < 47.0)
            or (face_l_med is None and p50 < 36.0)
        )
    )

    if is_backlit and face_l_med is not None:
        scene_kind: SceneKind = "backlit"
        deficit = max(0.0, 62.0 - face_l_med) / 30.0
        bg_excess = max(0.0, bg_l_p75 - 66.0) / 30.0
        exposure = _clamp(0.18 + 0.34 * deficit, 0.15, 0.55)
        shadows = _clamp(0.38 + 0.42 * deficit, 0.35, 0.80)
        highlights = _clamp(-(0.36 + 0.38 * bg_excess + 0.8 * clip_hi), -0.78, -0.32)
        whites = _clamp(-(0.12 + 0.25 * bg_excess), -0.35, -0.08)
        contrast = _clamp(0.06 + 0.06 * deficit, 0.04, 0.14)
        blacks = -0.04
    elif is_overexposed:
        scene_kind = "overexposed"
        cur_l = face_l_med if face_l_med is not None else p50
        target_l = 66.0 if face_l_med is not None else 54.0
        cur_lin = max(0.04, _lstar_to_linear_y(cur_l))
        tgt_lin = max(0.04, _lstar_to_linear_y(target_l))
        raw_ev = math.log2(tgt_lin / cur_lin)
        exposure = _clamp(raw_ev * 0.78, -1.35, -0.22)
        highlights = _clamp(-(0.34 + 0.9 * clip_hi + max(0.0, cur_l - 75.0) * 0.015), -0.80, -0.28)
        whites = _clamp(-(0.16 + 0.65 * clip_hi), -0.48, -0.12)
        blacks = _clamp(-0.08 - max(0.0, p02 - 14.0) * 0.01, -0.24, -0.04)
        contrast = 0.06 if spread < 60.0 else 0.0
    elif is_underexposed:
        scene_kind = "underexposed"
        cur_l = face_l_med if face_l_med is not None else p50
        target_l = 62.5 if face_l_med is not None else 50.0
        cur_lin = max(0.012, _lstar_to_linear_y(cur_l))
        tgt_lin = max(0.03, _lstar_to_linear_y(target_l))
        raw_ev = math.log2(tgt_lin / cur_lin)
        exposure = _clamp(raw_ev * 0.72, 0.25, 1.55)
        shadows = _clamp(0.16 + max(0.0, 48.0 - cur_l) * 0.010, 0.14, 0.45)
        if p95 > 82.0 or clip_hi > 0.03:
            highlights = _clamp(-(0.18 + 0.8 * clip_hi), -0.45, -0.10)
        if p02 > 10.0:
            blacks = _clamp(-(p02 - 8.0) * 0.012, -0.18, 0.0)
        contrast = _clamp(0.04 + (0.08 if spread < 45.0 else 0.0), 0.0, 0.16)
    else:
        scene_kind = "balanced"
        cur_l = face_l_med if face_l_med is not None else p50
        target_l = 64.0 if face_l_med is not None else 52.0
        if abs(target_l - cur_l) >= 3.5:
            cur_lin = max(0.02, _lstar_to_linear_y(cur_l))
            tgt_lin = max(0.02, _lstar_to_linear_y(target_l))
            exposure = _clamp(math.log2(tgt_lin / cur_lin) * 0.55 + fivek_ev_hint * 0.35, -0.38, 0.42)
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
        elif p05 < 10.0 and face_l_med is not None and face_l_med < 58.0:
            shadows = 0.14

    # --- 2. Neural FiveK Expert-C + Skin-Ridge Anchored White Balance ---
    env_temp, env_tint, env_conf = _estimate_shades_of_gray_wb(
        rgb_small, lab_small, exclude_mask=face_mask if has_face_pixels else None
    )
    if fivek_wb_temp is not None and fivek_wb_tint is not None:
        # Prefer 5,000-photo MIT-Adobe FiveK neural illuminant estimate over legacy p=6 gray-world
        env_temp = 0.68 * fivek_wb_temp + 0.32 * env_temp
        env_tint = 0.68 * fivek_wb_tint + 0.32 * env_tint
        env_conf = max(env_conf, 0.72)
    if has_face_pixels:
        skin_temp, skin_tint, _face_a, _face_b = _estimate_skin_anchor_wb(lab_small, face_mask)
        # Fuse illuminant and skin anchor; if opposite signs (colored backdrop bias), trust skin anchor.
        if env_temp * skin_temp < 0.0:
            fused_temp = skin_temp * 0.85 + env_temp * 0.15 * env_conf
        else:
            w_env = 0.38 * env_conf
            fused_temp = skin_temp * (1.0 - w_env) + env_temp * w_env

        if env_tint * skin_tint < 0.0:
            fused_tint = skin_tint * 0.88 + env_tint * 0.12 * env_conf
        else:
            w_env = 0.35 * env_conf
            fused_tint = skin_tint * (1.0 - w_env) + env_tint * w_env
    else:
        fused_temp = env_temp * env_conf
        fused_tint = env_tint * env_conf

    temperature = _clamp(fused_temp, -0.55, 0.55)
    tint = _clamp(fused_tint, -0.40, 0.40)

    # Zero out imperceptible micro-jitter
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
        u8_img = np.rint(arr * 255.0).astype(np.uint8)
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
        face_luma_median=round(face_l_med / 100.0, 4) if face_l_med is not None else None,
        background_luma_median=round(bg_l_med / 100.0, 4) if has_bg_pixels else None,
        aesthetic_score=iqa_pred.aesthetic_score if iqa_pred is not None else None,
        ai_models_used=ai_models_used,
    )
