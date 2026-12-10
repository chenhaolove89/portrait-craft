"""3D LUT White-Box Decomposer: fit human-editable sliders + lightweight residual LUT."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    ColorGradingSettings,
    ColorWheelSettings,
    HueBand,
)
from portrait_craft.core.luts import CubeLUT, apply_lut_float, serialize_cube
from portrait_craft.core.preset_v2 import PresetScope
from portrait_craft.migration.color_metrics import (
    COLORCHECKER_24_SRGB,
    ciede2000_srgb,
    r2_score_rgb,
)
from portrait_craft.retouch.adjustments import _adjust_color, _adjust_tone
from portrait_craft.retouch.pro_color import apply_color_grading, color_grading_is_active
from portrait_craft.retouch.tonal_math import rgb_to_lab_float, smoothstep

_HUE_ORDER: tuple[str, ...] = (
    "red",
    "orange",
    "yellow",
    "green",
    "aqua",
    "blue",
    "purple",
    "magenta",
)


@dataclass(slots=True)
class LutDecomposeResult:
    """Structured result of decomposing a 3D LUT into white-box sliders + optional residual LUT."""

    adjustments: dict[str, Any]
    scopes: list[PresetScope]
    residual_lut: CubeLUT
    residual_cube_text: str
    whitebox_delta_e: float
    whitebox_r2: float
    combined_delta_e: float
    combined_r2: float
    residual_energy: float
    mapped_summary: list[str] = field(default_factory=list)


def _apply_whitebox_forward(
    rgb: NDArray[np.float32],
    color: ColorAdjustments,
    grading: ColorGradingSettings | None = None,
) -> NDArray[np.float32]:
    """Run Portrait Craft's exact white-box color + 3-way grading forward model on (H, W, 3) float32."""
    out = _adjust_color(rgb, color)
    if grading is not None and color_grading_is_active(grading):
        out = apply_color_grading(out, grading)
    return np.clip(out.astype(np.float32, copy=False), 0.0, 1.0)


def _rgb_delta_to_wheel(dr: float, dg: float, db: float, scale: float = 160.0) -> ColorWheelSettings:
    avg = (dr + dg + db) / 3.0
    cr, cg, cb = dr - avg, dg - avg, db - avg
    x = cr - 0.5 * cg - 0.5 * cb
    y = (np.sqrt(3.0) / 2.0) * (cg - cb)
    chroma = float(np.hypot(x, y))
    if chroma < 0.008:
        return ColorWheelSettings()
    hue = float((np.degrees(np.arctan2(y, x)) + 360.0) % 360.0)
    sat = float(np.clip(chroma * scale, 0.0, 65.0))
    return ColorWheelSettings(hue=round(hue, 2), saturation=round(sat, 2), luminance=0.0)


def _build_sampling_patches() -> NDArray[np.float32]:
    """Construct compact representative sample image (9³ cube + 24 ColorChecker + 17 neutral ramp)."""
    axis9 = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    b, g, r = np.meshgrid(axis9, axis9, axis9, indexing="ij")
    cube_pts = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    neutrals = np.repeat(np.linspace(0.0, 1.0, 17, dtype=np.float32)[:, None], 3, axis=1)
    # Emphasize ColorChecker (includes skin tones) with 2x weight
    combined = np.concatenate([cube_pts, COLORCHECKER_24_SRGB, COLORCHECKER_24_SRGB, neutrals], axis=0)
    return combined.reshape(1, -1, 3).astype(np.float32)


def _compute_residual_lut(
    target_lut: CubeLUT,
    color: ColorAdjustments,
    grading: ColorGradingSettings,
    *,
    residual_size: int = 17,
) -> tuple[CubeLUT, float]:
    """Compute post-whitebox residual LUT `R` such that `R(WhiteBox(x)) ≈ TargetLUT(x)`.

    Uses vectorized damped fixed-point inversion of WhiteBox(u) = y over the `residual_size³` grid.
    """
    axis = np.linspace(0.0, 1.0, residual_size, dtype=np.float32)
    b_g, g_g, r_g = np.meshgrid(axis, axis, axis, indexing="ij")
    y_grid = np.stack([r_g, g_g, b_g], axis=-1).reshape(residual_size, residual_size * residual_size, 3)

    # Invert WhiteBox(u) = y via damped fixed-point iteration u_{k+1} = clip(u_k + alpha*(y - WB(u_k)))
    u = y_grid.copy()
    for step in range(8):
        wb_u = _apply_whitebox_forward(u, color, grading)
        err = y_grid - wb_u
        alpha = np.float32(0.75 if step < 4 else 0.5)
        u = np.clip(u + alpha * err, 0.0, 1.0)

    # Evaluate target LUT at inverted coordinates u => R(y) = TargetLUT(WB^{-1}(y))
    res_mapped = apply_lut_float(u, target_lut, strength=1.0)
    # Blend very slightly toward identity where inversion residual remained high (saturated clipping edges)
    wb_check = _apply_whitebox_forward(u, color, grading)
    inv_err = np.max(np.abs(y_grid - wb_check), axis=-1, keepdims=True)
    confidence = np.clip(1.0 - np.maximum(0.0, inv_err - 0.04) * 8.0, 0.25, 1.0).astype(np.float32)
    res_final = y_grid + (res_mapped - y_grid) * confidence

    residual_energy = float(np.mean(np.abs(res_final - y_grid)))
    table = np.ascontiguousarray(
        np.clip(res_final, 0.0, 1.0).reshape(residual_size, residual_size, residual_size, 3),
        dtype=np.float32,
    )
    table.setflags(write=False)
    res_title = f"{target_lut.title or 'Migrated'} Residual"[:100]
    return CubeLUT(size=residual_size, table=table, title=res_title), residual_energy


def _fixed_step_jacobian(
    fun: Any,
    lb: NDArray[np.float64],
    ub: NDArray[np.float64],
    step: float = 5e-3,
) -> Any:
    """Build a central-difference Jacobian with fixed absolute step (immune to x=0 float32 stalls)."""

    def _jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
        n = x.shape[0]
        cols: list[NDArray[np.float64]] = []
        for idx in range(n):
            xp = x.copy()
            xm = x.copy()
            xp[idx] = min(ub[idx], x[idx] + step)
            xm[idx] = max(lb[idx], x[idx] - step)
            span = xp[idx] - xm[idx]
            if span <= 1e-12:
                cols.append(np.zeros_like(fun(x)))
            else:
                cols.append((fun(xp) - fun(xm)) / span)
        return np.column_stack(cols)

    return _jac


def decompose_lut_to_whitebox(
    lut: CubeLUT,
    *,
    residual_size: int = 17,
) -> LutDecomposeResult:
    """Decompose a 3D LUT into regularized Portrait Craft white-box sliders + lightweight residual LUT."""
    patches = _build_sampling_patches()
    target_patches = apply_lut_float(patches, lut, strength=1.0)

    # --- Stage 1a: Achromatic L* Axis -> Pure Tone Sliders (orthogonal to chroma / white balance) ---
    ramp_x = np.linspace(0.0, 1.0, 33, dtype=np.float32)
    neutral_strip = np.repeat(ramp_x[:, None], 3, axis=1).reshape(1, 33, 3)
    neutral_lab_in = rgb_to_lab_float(neutral_strip)[0]  # (33, 3)
    neutral_l_in = neutral_lab_in[:, 0].astype(np.float32)
    target_neutral = apply_lut_float(neutral_strip, lut, strength=1.0)
    target_neutral_lab = rgb_to_lab_float(target_neutral)[0]  # (33, 3)
    target_l_norm = (target_neutral_lab[:, 0] / 100.0).astype(np.float64)

    lb_tone = np.asarray([-2.5, -0.85, -0.85, -0.85, -0.85, -0.85], dtype=np.float64)
    ub_tone = np.asarray([2.5, 0.85, 0.85, 0.85, 0.85, 0.85], dtype=np.float64)

    def stage1_tone_residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
        exp, con, hi, sh, wh, bl = [float(v) for v in params]
        c = ColorAdjustments(
            exposure=exp,
            contrast=con,
            highlights=hi,
            shadows=sh,
            whites=wh,
            blacks=bl,
        )
        pred_l_norm = (_adjust_tone(neutral_l_in, c) / 100.0).astype(np.float64)
        diff_l = pred_l_norm - target_l_norm
        # Mild hierarchical L2 regularization avoids collinearity between exposure and local bands
        reg = np.asarray(
            [exp * 0.015, con * 0.025, hi * 0.035, sh * 0.035, wh * 0.055, bl * 0.055],
            dtype=np.float64,
        )
        return np.concatenate([diff_l, reg])

    sol_tone = least_squares(
        stage1_tone_residuals,
        np.zeros(6, dtype=np.float64),
        jac=_fixed_step_jacobian(stage1_tone_residuals, lb_tone, ub_tone, step=5e-3),
        bounds=(lb_tone, ub_tone),
        max_nfev=120,
    )
    exp, con, hi, sh, wh, bl = [round(float(v), 4) for v in sol_tone.x]

    # --- Stage 1b: Closed-form Lab a*/b* White Balance on Neutral Axis ---
    # Mirrors adjustments.py exactly:
    #   weight = smoothstep(L, 2, 22) * (1 - 0.50 * smoothstep(L, 90, 100))
    #   red += (10 * tint + 2.5 * temperature) * weight
    #   yellow += 20 * temperature * weight
    tone_only = ColorAdjustments(
        exposure=exp, contrast=con, highlights=hi, shadows=sh, whites=wh, blacks=bl
    )
    pred_l_after_tone = _adjust_tone(neutral_l_in, tone_only)
    wb_weight = (
        smoothstep(pred_l_after_tone, 2.0, 22.0)
        * (np.float32(1.0) - np.float32(0.50) * smoothstep(pred_l_after_tone, 90.0, 100.0))
    ).astype(np.float64)
    # Focus white balance estimation on midtones so shadow/highlight split-toning doesn't bias global WB
    midtone_focus = (
        smoothstep(pred_l_after_tone, 18.0, 38.0)
        * (np.float32(1.0) - smoothstep(pred_l_after_tone, 68.0, 88.0))
    ).astype(np.float64)
    eff_w = wb_weight * (0.25 + 0.75 * midtone_focus)
    denom = float(np.sum(eff_w * wb_weight))
    if denom > 1e-6:
        raw_temp = float(np.sum(eff_w * target_neutral_lab[:, 2].astype(np.float64)) / (20.0 * denom))
        temp = round(float(np.clip(raw_temp, -0.85, 0.85)), 4)
        a_residual = target_neutral_lab[:, 1].astype(np.float64) - 2.5 * temp * wb_weight
        raw_tint = float(np.sum(eff_w * a_residual) / (10.0 * denom))
        tint = round(float(np.clip(raw_tint, -0.85, 0.85)), 4)
    else:
        temp, tint = 0.0, 0.0

    base_color = ColorAdjustments(
        exposure=exp,
        contrast=con,
        highlights=hi,
        shadows=sh,
        whites=wh,
        blacks=bl,
        temperature=temp,
        tint=tint,
    )

    # Fit 5-point residual luminance curve for remaining non-linear film fade/toe/shoulder
    pred_n1 = _adjust_color(neutral_strip, base_color)
    pred_n1_l = rgb_to_lab_float(pred_n1)[0, :, 0] / 100.0
    targ_n_l = target_neutral_lab[:, 0] / 100.0
    curve_pts = [0.0, 0.25, 0.5, 0.75, 1.0]
    anchor_indices = (0, 8, 16, 24, 32)
    for idx_i, ramp_idx in enumerate(anchor_indices):
        delta_l = float(targ_n_l[ramp_idx] - pred_n1_l[ramp_idx])
        # Damp slight noise & clamp within monotone natural range
        if abs(delta_l) > 0.008:
            curve_pts[idx_i] = round(float(np.clip(curve_pts[idx_i] + delta_l * 0.85, 0.0, 1.0)), 4)
    # Enforce monotonicity on the 5-point curve so sliders never invert tones
    for idx_i in range(1, 5):
        if curve_pts[idx_i] < curve_pts[idx_i - 1]:
            curve_pts[idx_i] = curve_pts[idx_i - 1]

    # Estimate shadow / highlight 3-way color grading wheels from neutral ramp residual chroma
    base_color = base_color.model_copy(
        update={"curve": (curve_pts[0], curve_pts[1], curve_pts[2], curve_pts[3], curve_pts[4])}
    )
    pred_n2 = _adjust_color(neutral_strip, base_color)[0]
    res_n2 = target_neutral[0] - pred_n2
    shadow_wheel = _rgb_delta_to_wheel(
        float(np.mean(res_n2[1:8, 0])),
        float(np.mean(res_n2[1:8, 1])),
        float(np.mean(res_n2[1:8, 2])),
    )
    mid_wheel = _rgb_delta_to_wheel(
        float(np.mean(res_n2[11:22, 0])),
        float(np.mean(res_n2[11:22, 1])),
        float(np.mean(res_n2[11:22, 2])),
    )
    high_wheel = _rgb_delta_to_wheel(
        float(np.mean(res_n2[25:32, 0])),
        float(np.mean(res_n2[25:32, 1])),
        float(np.mean(res_n2[25:32, 2])),
    )
    grading = ColorGradingSettings(
        shadows=shadow_wheel,
        midtones=mid_wheel,
        highlights=high_wheel,
        blending=55.0,
        balance=0.0,
    )

    # --- Stage 2: Global saturation/vibrance + 8-band HSL ---
    # Fast analytical init + nonlinear refinement on full 3D sample cube
    pred_s1 = _apply_whitebox_forward(patches, base_color, grading)
    pred_hls = cv2.cvtColor(pred_s1, cv2.COLOR_RGB2HLS)[0]
    targ_hls = cv2.cvtColor(target_patches, cv2.COLOR_RGB2HLS)[0]

    # Global saturation / vibrance optimization with fixed absolute step Jacobian
    lb_sat = np.asarray([-0.95, -0.95], dtype=np.float64)
    ub_sat = np.asarray([0.95, 0.95], dtype=np.float64)

    def stage2_sat_residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
        sat_v, vib_v = float(params[0]), float(params[1])
        c = base_color.model_copy(update={"saturation": sat_v, "vibrance": vib_v})
        pred = _apply_whitebox_forward(patches, c, grading)
        diff = (pred - target_patches).reshape(-1).astype(np.float64)
        reg = np.asarray([sat_v * 0.12, vib_v * 0.12], dtype=np.float64)
        return np.concatenate([diff, reg])

    sol_sat = least_squares(
        stage2_sat_residuals,
        np.asarray([0.0, 0.0], dtype=np.float64),
        jac=_fixed_step_jacobian(stage2_sat_residuals, lb_sat, ub_sat, step=5e-3),
        bounds=(lb_sat, ub_sat),
        max_nfev=35,
    )
    sat_val, vib_val = round(float(sol_sat.x[0]), 4), round(float(sol_sat.x[1]), 4)
    base_color = base_color.model_copy(update={"saturation": sat_val, "vibrance": vib_val})

    # Per-hue 8-band HSL estimation using Portrait Craft's exact hue windows
    pred_s2 = _apply_whitebox_forward(patches, base_color, grading)
    pred_hls = cv2.cvtColor(pred_s2, cv2.COLOR_RGB2HLS)[0]
    p_h, p_l, p_s = pred_hls[:, 0], pred_hls[:, 1], pred_hls[:, 2]
    t_h, t_l, t_s = targ_hls[:, 0], targ_hls[:, 1], targ_hls[:, 2]

    hue_centers = {
        "red": (0.0, 28.0),
        "orange": (30.0, 28.0),
        "yellow": (59.0, 32.0),
        "green": (120.0, 48.0),
        "aqua": (180.0, 35.0),
        "blue": (226.0, 38.0),
        "purple": (276.0, 34.0),
        "magenta": (323.0, 35.0),
    }

    hsl_bands: dict[str, HueBand] = {}
    chroma_mask = p_s > 0.14
    for hue_name in _HUE_ORDER:
        center, width = hue_centers[hue_name]
        dist = np.abs((p_h - center + 180.0) % 360.0 - 180.0)
        w = np.clip(1.0 - dist / width, 0.0, 1.0) * chroma_mask.astype(np.float32) * p_s
        w_sum = float(np.sum(w))
        if w_sum < 1e-3:
            continue
        dh = ((t_h - p_h + 180.0) % 360.0) - 180.0
        mean_dh = float(np.sum(dh * w) / w_sum)
        mean_ds = float(np.sum((t_s - p_s) * w) / w_sum)
        mean_dl = float(np.sum((t_l - p_l) * w) / w_sum)

        # Invert adjustments.py coefficients (hue * 1.0, sat * 0.65, light * 0.32) with shrinkage
        h_adj = round(float(np.clip(mean_dh * 0.78, -38.0, 38.0)), 3)
        s_adj = round(float(np.clip((mean_ds / 0.65) * 0.78, -0.85, 0.85)), 4)
        l_adj = round(float(np.clip((mean_dl / 0.32) * 0.75, -0.75, 0.75)), 4)

        if abs(h_adj) > 1.2 or abs(s_adj) > 0.03 or abs(l_adj) > 0.03:
            hsl_bands[hue_name] = HueBand(
                hue=h_adj if abs(h_adj) > 1.2 else 0.0,
                saturation=s_adj if abs(s_adj) > 0.03 else 0.0,
                lightness=l_adj if abs(l_adj) > 0.03 else 0.0,
                saturation_limit=1.0,
            )

    final_color = base_color.model_copy(update={"hsl": hsl_bands})

    # Verify white-box only accuracy against ColorChecker + full sample set
    wb_only_patches = _apply_whitebox_forward(patches, final_color, grading)
    wb_de = float(np.mean(ciede2000_srgb(target_patches, wb_only_patches)))
    wb_r2 = r2_score_rgb(target_patches, wb_only_patches)

    # --- Stage 3: Compute lightweight post-whitebox Residual LUT ---
    residual_lut, residual_energy = _compute_residual_lut(
        lut, final_color, grading, residual_size=residual_size
    )
    residual_cube_text = serialize_cube(residual_lut)

    combined_patches = apply_lut_float(wb_only_patches, residual_lut, strength=1.0)
    comb_de = float(np.mean(ciede2000_srgb(target_patches, combined_patches)))
    comb_r2 = r2_score_rgb(target_patches, combined_patches)

    # Assemble clean PresetV2 partial adjustments & scopes
    color_dict = final_color.model_dump(mode="json")
    adjustments: dict[str, Any] = {"color": color_dict}
    scopes: list[PresetScope] = ["scene.tone_color"]
    mapped_summary: list[str] = ["基础影调与白平衡", "5点亮度曲线"]

    if hsl_bands or color_grading_is_active(grading):
        scopes.append("scene.hsl_grading")
        if color_grading_is_active(grading):
            adjustments["color_grading"] = grading.model_dump(mode="json")
            mapped_summary.append("三向色轮分离色调")
        if hsl_bands:
            mapped_summary.append(f"8色 HSL（{len(hsl_bands)} 个色域）")

    return LutDecomposeResult(
        adjustments=adjustments,
        scopes=scopes,
        residual_lut=residual_lut,
        residual_cube_text=residual_cube_text,
        whitebox_delta_e=round(wb_de, 3),
        whitebox_r2=round(wb_r2, 4),
        combined_delta_e=round(comb_de, 3),
        combined_r2=round(comb_r2, 4),
        residual_energy=round(residual_energy, 5),
        mapped_summary=mapped_summary,
    )
