"""Before/After image-pair reverse inference engine for portrait & scene white-box presets."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.edit_settings import ColorAdjustments, HueBand
from portrait_craft.core.models import FACE_GEOMETRY_FIELDS
from portrait_craft.core.preset_v2 import (
    PresetOrigin,
    PresetPayload,
    PresetScope,
    PresetV2CreateRequest,
)
from portrait_craft.core.presets import (
    CHILD_SAFE_MAX_SKIN_SMOOTHING,
    CHILD_SAFE_MAX_WHITENING,
    CHILD_SAFE_MAX_WRINKLE_SCULPT,
)
from portrait_craft.importers._utils import clamp, round4, utc_now_iso
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.tonal_math import rgb_to_lab_float

PairInferMode = Literal["both", "portrait", "scene"]

MAX_PAIR_IMAGE_BYTES = 32_000_000
_ANALYSIS_MAX_EDGE = 1024

# MediaPipe 468/478 landmark indices for facial geometry & local detail measurement
_LEFT_EYE_OUTER = 33
_LEFT_EYE_INNER = 133
_LEFT_EYE_TOP = 159
_LEFT_EYE_BOT = 145
_RIGHT_EYE_INNER = 362
_RIGHT_EYE_OUTER = 263
_RIGHT_EYE_TOP = 386
_RIGHT_EYE_BOT = 374
_JAW_LEFT = 172
_JAW_RIGHT = 397
_CHEEK_LEFT = 234
_CHEEK_RIGHT = 454
_NOSE_LEFT = 129
_NOSE_RIGHT = 358
_MOUTH_LEFT = 61
_MOUTH_RIGHT = 291
_UPPER_LIP = 13
_LOWER_LIP = 14
_CHIN_TIP = 152
_FOREHEAD_TOP = 10


@dataclass(slots=True)
class PairInferenceResult:
    """Inferred white-box portrait and/or scene preset drafts with quantitative metrics."""

    portrait_request: PresetV2CreateRequest | None
    scene_request: PresetV2CreateRequest | None
    face_detected_before: bool
    face_detected_after: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _decode_rgb_bounded(raw_bytes: bytes, label: str) -> NDArray[np.uint8]:
    if not raw_bytes:
        raise ValueError(f"{label}图片为空。")
    if len(raw_bytes) > MAX_PAIR_IMAGE_BYTES:
        raise ValueError(f"{label}图片超出 32 MB 体积限制。")
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            longest = max(w, h)
            if longest > _ANALYSIS_MAX_EDGE:
                scale = _ANALYSIS_MAX_EDGE / float(longest)
                rgb = rgb.resize(
                    (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            return np.asarray(rgb, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"无法解码{label}图片：{exc}") from exc


def _fallback_skin_mask(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Fallback YCrCb skin probability mask when no face landmarks are detected (e.g. close-ups)."""
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    mask = ((cr >= 133) & (cr <= 175) & (cb >= 77) & (cb <= 127)).astype(np.float32)
    if float(np.mean(mask)) < 0.02:
        # Center portrait oval fallback for synthetic test charts
        h, w = rgb.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (w // 2, h // 2), (w // 4, h // 3), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (0, 0), 3.0)


def _high_freq_energy(luma: NDArray[np.float32], mask: NDArray[np.float32], sigma: float) -> float:
    low = cv2.GaussianBlur(luma, (0, 0), sigma)
    high = np.abs(luma - low)
    w_sum = float(np.sum(mask))
    if w_sum < 10.0:
        return 0.0
    return float(np.sum(high * mask) / w_sum)


def _ita_angle(mean_l: float, mean_b: float) -> float:
    """Individual Typology Angle (ITA°) measuring skin lightness/undertone."""
    return math.degrees(math.atan2(mean_l - 50.0, max(1.0, mean_b)))


def _sample_region_lab(
    lab: NDArray[np.float32],
    cx: float,
    cy: float,
    radius: int,
) -> tuple[float, float, float] | None:
    h, w = lab.shape[:2]
    x0 = max(0, int(round(cx)) - radius)
    x1 = min(w, int(round(cx)) + radius + 1)
    y0 = max(0, int(round(cy)) - radius)
    y1 = min(h, int(round(cy)) + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = lab[y0:y1, x0:x1]
    return (
        float(np.mean(patch[:, :, 0])),
        float(np.mean(patch[:, :, 1])),
        float(np.mean(patch[:, :, 2])),
    )


def _dist(pts: NDArray[np.float32], i: int, j: int) -> float:
    return float(np.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]))


def _infer_face_geometry(
    face_before: AnalyzedFace,
    face_after: AnalyzedFace,
) -> tuple[dict[str, float], dict[str, float]]:
    """Measure inter-pupillary-normalized facial landmark ratio deltas between before and after."""
    p0 = face_before.landmarks
    p1 = face_after.landmarks
    if len(p0) < 468 or len(p1) < 468:
        return {}, {}

    # Inter-ocular baseline distance (stable anchor against minor framing shifts)
    ipd0 = max(12.0, _dist(p0, _LEFT_EYE_OUTER, _RIGHT_EYE_OUTER))
    ipd1 = max(12.0, _dist(p1, _LEFT_EYE_OUTER, _RIGHT_EYE_OUTER))

    jaw_ratio_0 = _dist(p0, _JAW_LEFT, _JAW_RIGHT) / ipd0
    jaw_ratio_1 = _dist(p1, _JAW_LEFT, _JAW_RIGHT) / ipd1
    jaw_delta = (jaw_ratio_0 - jaw_ratio_1) / max(0.01, jaw_ratio_0)

    cheek_ratio_0 = _dist(p0, _CHEEK_LEFT, _CHEEK_RIGHT) / ipd0
    cheek_ratio_1 = _dist(p1, _CHEEK_LEFT, _CHEEK_RIGHT) / ipd1
    cheek_delta = (cheek_ratio_0 - cheek_ratio_1) / max(0.01, cheek_ratio_0)

    nose_ratio_0 = _dist(p0, _NOSE_LEFT, _NOSE_RIGHT) / ipd0
    nose_ratio_1 = _dist(p1, _NOSE_LEFT, _NOSE_RIGHT) / ipd1
    nose_delta = (nose_ratio_1 - nose_ratio_0) / max(0.01, nose_ratio_0)

    eye_h0 = 0.5 * (_dist(p0, _LEFT_EYE_TOP, _LEFT_EYE_BOT) + _dist(p0, _RIGHT_EYE_TOP, _RIGHT_EYE_BOT)) / ipd0
    eye_h1 = 0.5 * (_dist(p1, _LEFT_EYE_TOP, _LEFT_EYE_BOT) + _dist(p1, _RIGHT_EYE_TOP, _RIGHT_EYE_BOT)) / ipd1
    eye_delta = (eye_h1 - eye_h0) / max(0.01, eye_h0)

    # Mouth corner lift relative to lip center
    lip_mid0 = 0.5 * (p0[_UPPER_LIP, 1] + p0[_LOWER_LIP, 1])
    lip_mid1 = 0.5 * (p1[_UPPER_LIP, 1] + p1[_LOWER_LIP, 1])
    corner0 = 0.5 * (p0[_MOUTH_LEFT, 1] + p0[_MOUTH_RIGHT, 1])
    corner1 = 0.5 * (p1[_MOUTH_LEFT, 1] + p1[_MOUTH_RIGHT, 1])
    # Positive means corners moved upward (smaller y)
    smile_delta = ((corner0 - lip_mid0) / ipd0) - ((corner1 - lip_mid1) / ipd1)

    geom: dict[str, float] = {}
    if jaw_delta > 0.018:
        geom["jaw_slim"] = round4(clamp(jaw_delta * 4.2, 0.0, 0.85))
    if cheek_delta > 0.018:
        geom["cheekbone_slim"] = round4(clamp(cheek_delta * 4.0, 0.0, 0.75))
    if abs(nose_delta) > 0.025:
        geom["nose_width"] = round4(clamp(nose_delta * 3.5, -0.75, 0.75))
    if abs(eye_delta) > 0.03:
        geom["eye_size"] = round4(clamp(eye_delta * 2.4, -0.6, 0.75))
    if smile_delta > 0.012:
        geom["smile_lift"] = round4(clamp(smile_delta * 6.5, 0.0, 0.65))

    raw_metrics = {
        "jaw_shrink_ratio": round4(jaw_delta),
        "cheek_shrink_ratio": round4(cheek_delta),
        "nose_width_delta": round4(nose_delta),
        "eye_open_delta": round4(eye_delta),
        "smile_lift_delta": round4(smile_delta),
    }
    return geom, raw_metrics


def _fit_coupled_darkroom_sliders(
    before_f: NDArray[np.float32],
    after_f: NDArray[np.float32],
    bg_weight: NDArray[np.float32],
    candidates: list[ColorAdjustments],
) -> tuple[ColorAdjustments, float]:
    """Refine coupled white-box darkroom parameters directly against `_adjust_color` on a 48x48 grid (<5ms)."""
    from portrait_craft.retouch.adjustments import _adjust_color

    b48 = cv2.resize(before_f, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    a48 = cv2.resize(after_f, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    w48 = cv2.resize(bg_weight, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None]
    w_denom = max(1e-4, float(np.sum(w48) * 3.0))

    def _loss(adj: ColorAdjustments) -> float:
        pred = _adjust_color(b48, adj)
        reg = (
            0.0015 * (adj.whites * adj.whites + adj.blacks * adj.blacks)
            + 0.0008 * (adj.vibrance * adj.vibrance + adj.highlights * adj.highlights + adj.shadows * adj.shadows)
        )
        return float(np.sum(np.abs(pred - a48) * w48) / w_denom) + reg

    best_adj = ColorAdjustments()
    best_err = _loss(best_adj)
    for cand in candidates:
        err = _loss(cand)
        if err < best_err:
            best_err = err
            best_adj = cand

    if best_err < 0.0025:
        return best_adj, best_err

    specs: tuple[tuple[str, float, float, float], ...] = (
        ("exposure", 0.08, -2.2, 2.2),
        ("temperature", 0.05, -0.90, 0.90),
        ("tint", 0.05, -0.85, 0.85),
        ("contrast", 0.06, -0.85, 0.85),
        ("highlights", 0.08, -0.90, 0.90),
        ("shadows", 0.08, -0.90, 0.90),
        ("whites", 0.07, -0.75, 0.75),
        ("blacks", 0.07, -0.75, 0.75),
        ("saturation", 0.06, -0.85, 0.85),
        ("vibrance", 0.06, -0.85, 0.85),
    )
    cur_dict = best_adj.model_dump()
    for sweep in range(2):
        scale_h = 1.0 if sweep == 0 else 0.45
        for field_name, step_base, lo, hi in specs:
            h_step = step_base * scale_h
            val = float(cur_dict[field_name])
            vp = clamp(val + h_step, lo, hi)
            vm = clamp(val - h_step, lo, hi)
            if vp - vm < 1e-4:
                continue
            lp = _loss(ColorAdjustments.model_validate({**cur_dict, field_name: vp}))
            lm = _loss(ColorAdjustments.model_validate({**cur_dict, field_name: vm}))
            denom = max(1e-5, lp - 2.0 * best_err + lm)
            grad = (lp - lm) / (vp - vm)
            step = (
                -grad * ((0.5 * (vp - vm)) ** 2) / denom
                if (lp + lm > 2.0 * best_err + 1e-6)
                else (-float(np.sign(grad)) * h_step)
            )
            cand_v = clamp(val + float(np.clip(step, -h_step * 2.2, h_step * 2.2)), lo, hi)
            cand_adj = ColorAdjustments.model_validate({**cur_dict, field_name: cand_v})
            cand_err = _loss(cand_adj)
            if cand_err + 1e-6 < best_err:
                best_err = cand_err
                best_adj = cand_adj
                cur_dict[field_name] = cand_v
            elif lp + 1e-6 < best_err:
                best_err = lp
                cur_dict[field_name] = vp
                best_adj = ColorAdjustments.model_validate(cur_dict)
            elif lm + 1e-6 < best_err:
                best_err = lm
                cur_dict[field_name] = vm
                best_adj = ColorAdjustments.model_validate(cur_dict)

    return best_adj, best_err


def _infer_scene_color_from_pair(
    before_f: NDArray[np.float32],
    after_f: NDArray[np.float32],
    skin_mask: NDArray[np.float32],
    *,
    nn_params: dict[str, float] | None = None,
) -> tuple[dict[str, Any], list[PresetScope], dict[str, float]]:
    """Infer global white-box scene color sliders via Siamese ONNX prior + differentiable darkroom fitting."""
    from portrait_craft.retouch.adjustments import _adjust_color

    bg_weight = np.clip(1.0 - 0.75 * skin_mask, 0.25, 1.0).astype(np.float32)
    w_sum = float(np.sum(bg_weight))

    lab0 = rgb_to_lab_float(before_f)
    lab1 = rgb_to_lab_float(after_f)
    l0, a0, b0 = lab0[:, :, 0], lab0[:, :, 1], lab0[:, :, 2]
    l1, a1, b1 = lab1[:, :, 0], lab1[:, :, 1], lab1[:, :, 2]

    dl = float(np.sum((l1 - l0) * bg_weight) / w_sum)
    da = float(np.sum((a1 - a0) * bg_weight) / w_sum)
    db = float(np.sum((b1 - b0) * bg_weight) / w_sum)

    q_levels = [5, 25, 50, 75, 95]
    p0 = np.percentile(l0, q_levels)
    p1 = np.percentile(l1, q_levels)

    stat_exp = clamp(dl / 18.0, -2.0, 2.0)
    span0 = max(6.0, float(p0[3] - p0[1]))
    span1 = max(6.0, float(p1[3] - p1[1]))
    stat_con = clamp(math.log2(span1 / span0) * 0.75, -0.75, 0.75)
    stat_sh = clamp((float(p1[1] - p0[1]) - dl) / 28.0, -0.75, 0.75)
    stat_hi = clamp((float(p1[3] - p0[3]) - dl) / 28.0, -0.75, 0.75)
    stat_tmp = clamp(db / 20.0, -0.8, 0.8)
    stat_tnt = clamp((da - 2.5 * stat_tmp) / 10.0, -0.8, 0.8)

    hls_b = cv2.cvtColor(before_f, cv2.COLOR_RGB2HLS)
    hls_a = cv2.cvtColor(after_f, cv2.COLOR_RGB2HLS)
    sat_mask = (hls_b[:, :, 2] > 0.08) & (bg_weight > 0.4)
    if int(np.count_nonzero(sat_mask)) > 100:
        ms0 = float(np.mean(hls_b[:, :, 2][sat_mask]))
        ms1 = float(np.mean(hls_a[:, :, 2][sat_mask]))
        stat_sat = clamp((ms1 - ms0) / max(0.12, ms0) * 0.7, -0.85, 0.85)
    else:
        stat_sat = 0.0

    stat_cand = ColorAdjustments(
        exposure=stat_exp,
        contrast=stat_con,
        highlights=stat_hi,
        shadows=stat_sh,
        temperature=stat_tmp,
        tint=stat_tnt,
        saturation=stat_sat,
    )
    cands = [stat_cand]
    if nn_params is not None:
        nn_cand = ColorAdjustments(
            exposure=clamp(nn_params["exposure"], -2.2, 2.2),
            contrast=clamp(nn_params["contrast"], -0.90, 0.90),
            highlights=clamp(nn_params["highlights"], -0.90, 0.90),
            shadows=clamp(nn_params["shadows"], -0.90, 0.90),
            whites=clamp(nn_params["whites"], -0.80, 0.80),
            blacks=clamp(nn_params["blacks"], -0.80, 0.80),
            temperature=clamp(nn_params["temperature"], -0.90, 0.90),
            tint=clamp(nn_params["tint"], -0.85, 0.85),
            vibrance=clamp(nn_params["vibrance"], -0.85, 0.85),
            saturation=clamp(nn_params["saturation"], -0.85, 0.85),
        )
        blend_cand = ColorAdjustments(
            exposure=0.65 * nn_cand.exposure + 0.35 * stat_cand.exposure,
            contrast=0.65 * nn_cand.contrast + 0.35 * stat_cand.contrast,
            highlights=0.65 * nn_cand.highlights + 0.35 * stat_cand.highlights,
            shadows=0.65 * nn_cand.shadows + 0.35 * stat_cand.shadows,
            whites=nn_cand.whites * 0.65,
            blacks=nn_cand.blacks * 0.65,
            temperature=0.65 * nn_cand.temperature + 0.35 * stat_cand.temperature,
            tint=0.65 * nn_cand.tint + 0.35 * stat_cand.tint,
            vibrance=nn_cand.vibrance * 0.65,
            saturation=0.65 * nn_cand.saturation + 0.35 * stat_cand.saturation,
        )
        cands.extend([nn_cand, blend_cand])

    fitted, fit_mae = _fit_coupled_darkroom_sliders(before_f, after_f, bg_weight, cands)
    exposure = round4(fitted.exposure)
    contrast = round4(fitted.contrast)
    highlights = round4(fitted.highlights)
    shadows = round4(fitted.shadows)
    whites = round4(fitted.whites)
    blacks = round4(fitted.blacks)
    temperature = round4(fitted.temperature)
    tint = round4(fitted.tint)
    vibrance = round4(fitted.vibrance)
    saturation = round4(fitted.saturation)

    # Measure 8-band HSL residual AFTER factoring out fitted global exposure/WB/tone/saturation
    global_pred = _adjust_color(
        cv2.resize(before_f, (192, 192), interpolation=cv2.INTER_AREA),
        fitted,
    )
    after_192 = cv2.resize(after_f, (192, 192), interpolation=cv2.INTER_AREA)
    bg_192 = cv2.resize(bg_weight, (192, 192), interpolation=cv2.INTER_AREA)
    hls0 = cv2.cvtColor(global_pred, cv2.COLOR_RGB2HLS)
    hls1 = cv2.cvtColor(after_192, cv2.COLOR_RGB2HLS)
    h0, l_h0, s0 = hls0[:, :, 0], hls0[:, :, 1], hls0[:, :, 2]
    h1, l_h1, s1 = hls1[:, :, 0], hls1[:, :, 1], hls1[:, :, 2]

    hue_centers = {
        "red": (0.0, 26.0),
        "orange": (30.0, 26.0),
        "yellow": (59.0, 30.0),
        "green": (120.0, 44.0),
        "aqua": (180.0, 34.0),
        "blue": (226.0, 36.0),
        "purple": (276.0, 32.0),
        "magenta": (323.0, 32.0),
    }
    hsl_dict: dict[str, dict[str, float]] = {}
    for hue_name, (center, width) in hue_centers.items():
        dist = np.abs((h0 - center + 180.0) % 360.0 - 180.0)
        band_mask = (dist < width * 0.7) & (s0 > 0.16) & (bg_192 > 0.45)
        if int(np.count_nonzero(band_mask)) < 40:
            continue
        dh = float(np.mean(((h1[band_mask] - h0[band_mask] + 180.0) % 360.0) - 180.0))
        ds = float(np.mean(s1[band_mask] - s0[band_mask]))
        dl_h = float(np.mean(l_h1[band_mask] - l_h0[band_mask]))
        h_val = round4(clamp(dh * 0.75, -35.0, 35.0))
        s_val = round4(clamp((ds / 0.55) * 0.75, -0.7, 0.7))
        l_val = round4(clamp((dl_h / 0.30) * 0.75, -0.6, 0.6))
        if abs(h_val) > 2.0 or abs(s_val) > 0.05 or abs(l_val) > 0.05:
            hsl_dict[hue_name] = HueBand(
                hue=h_val if abs(h_val) > 2.0 else 0.0,
                saturation=s_val if abs(s_val) > 0.05 else 0.0,
                lightness=l_val if abs(l_val) > 0.05 else 0.0,
            ).model_dump(mode="json")

    color_adj = ColorAdjustments(
        exposure=exposure if abs(exposure) > 0.025 else 0.0,
        contrast=contrast if abs(contrast) > 0.025 else 0.0,
        highlights=highlights if abs(highlights) > 0.035 else 0.0,
        shadows=shadows if abs(shadows) > 0.035 else 0.0,
        whites=whites if abs(whites) > 0.035 else 0.0,
        blacks=blacks if abs(blacks) > 0.035 else 0.0,
        temperature=temperature if abs(temperature) > 0.025 else 0.0,
        tint=tint if abs(tint) > 0.025 else 0.0,
        vibrance=vibrance if abs(vibrance) > 0.035 else 0.0,
        saturation=saturation if abs(saturation) > 0.025 else 0.0,
    )
    color_dict = color_adj.model_dump(mode="json")
    if hsl_dict:
        color_dict["hsl"] = hsl_dict

    scopes: list[PresetScope] = ["scene.tone_color"]
    if hsl_dict:
        scopes.append("scene.hsl_grading")

    scene_metrics = {
        "global_delta_l": round4(dl),
        "global_delta_a": round4(da),
        "global_delta_b": round4(db),
        "inferred_exposure": color_adj.exposure,
        "inferred_contrast": color_adj.contrast,
        "inferred_temperature": color_adj.temperature,
        "inferred_saturation": color_adj.saturation,
        "fit_rgb_mae": round4(fit_mae),
        "neural_prior_used": nn_params is not None,
        "hsl_bands_detected": len(hsl_dict),
    }
    return {"color": color_dict}, scopes, scene_metrics


def infer_presets_from_image_pair(
    before_bytes: bytes,
    after_bytes: bytes,
    *,
    face_analyzer: FaceAnalyzer | None = None,
    mode: PairInferMode = "both",
    child_safe: bool = False,
    name_prefix: str = "双图反推预设",
) -> PairInferenceResult:
    """Infer white-box portrait and/or scene PresetV2 drafts from a (before, after) photo pair."""
    before_u8 = _decode_rgb_bounded(before_bytes, "原图")
    after_u8 = _decode_rgb_bounded(after_bytes, "成片")

    # Align after dimensions to before if target software resized on export
    if after_u8.shape[:2] != before_u8.shape[:2]:
        after_u8 = cv2.resize(
            after_u8,
            (before_u8.shape[1], before_u8.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    before_f = before_u8.astype(np.float32) / np.float32(255.0)
    after_f = after_u8.astype(np.float32) / np.float32(255.0)
    warnings: list[str] = []

    faces_before: list[AnalyzedFace] = []
    faces_after: list[AnalyzedFace] = []
    if face_analyzer is not None:
        try:
            faces_before = face_analyzer.analyze(before_u8)
            faces_after = face_analyzer.analyze(after_u8)
        except Exception:
            faces_before, faces_after = [], []

    face_b = faces_before[0] if faces_before else None
    face_a = faces_after[0] if faces_after else None

    if face_b is not None:
        skin_mask = (face_b.skin_mask.astype(np.float32) / np.float32(255.0))
    else:
        skin_mask = _fallback_skin_mask(before_u8)
        if mode in {"both", "portrait"}:
            warnings.append("未检测到完整 478 点正脸关键点，已自动切用肤色区域掩码估算肤质与美白（五官美型已跳过）。")

    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_params = get_builtin_micro_suite().predict_pair_parameters(before_f, after_f, skin_mask)

    metrics: dict[str, Any] = {}
    portrait_req: PresetV2CreateRequest | None = None
    scene_req: PresetV2CreateRequest | None = None

    # --- 1) Scene/Color channel ---
    if mode in {"both", "scene"}:
        scene_adj, scene_scopes, scene_metrics = _infer_scene_color_from_pair(
            before_f, after_f, skin_mask, nn_params=nn_params
        )
        metrics["scene"] = scene_metrics
        scene_req = PresetV2CreateRequest(
            kind="scene",
            name=f"{name_prefix[:48]} · 色彩" if mode == "both" else name_prefix[:60],
            category="双图反推",
            tags=["双图反推", "白盒调色", "像素蛋糕迁移"],
            description="由原图与目标成片自动反推的 100% 白盒场景色彩草稿，套用后右侧滑块可随时微调。",
            origin=PresetOrigin(
                source="image_pair_infer",
                imported_at=utc_now_iso(),
                fidelity_note="双图反推场景色彩（纯白盒可手调）",
            ),
            scopes=scene_scopes,
            payload=PresetPayload(strengths={}, adjustments=scene_adj),
        )

    # --- 2) Portrait Retouch channel ---
    if mode in {"both", "portrait"}:
        lab0 = rgb_to_lab_float(before_f)
        lab1 = rgb_to_lab_float(after_f)
        l0, a0, b0 = lab0[:, :, 0], lab0[:, :, 1], lab0[:, :, 2]
        l1, a1, b1 = lab1[:, :, 0], lab1[:, :, 1], lab1[:, :, 2]

        # Global non-skin exposure baseline so we separate skin-specific whitening from scene brightening
        bg_mask = np.clip(1.0 - skin_mask, 0.0, 1.0)
        bg_sum = float(np.sum(bg_mask))
        bg_dl = float(np.sum((l1 - l0) * bg_mask) / bg_sum) if bg_sum > 20.0 else 0.0
        bg_db = float(np.sum((b1 - b0) * bg_mask) / bg_sum) if bg_sum > 20.0 else 0.0

        skin_sum = max(10.0, float(np.sum(skin_mask)))
        skin_l0 = float(np.sum(l0 * skin_mask) / skin_sum)
        skin_l1 = float(np.sum(l1 * skin_mask) / skin_sum)
        skin_a0 = float(np.sum(a0 * skin_mask) / skin_sum)
        skin_a1 = float(np.sum(a1 * skin_mask) / skin_sum)
        skin_b0 = float(np.sum(b0 * skin_mask) / skin_sum)
        skin_b1 = float(np.sum(b1 * skin_mask) / skin_sum)

        # Skin-relative lightness & ITA gain (beyond global exposure lift)
        skin_dl_rel = (skin_l1 - skin_l0) - bg_dl * 0.75
        ita0 = _ita_angle(skin_l0, skin_b0)
        ita1 = _ita_angle(skin_l1, skin_b1)
        delta_ita = ita1 - ita0

        # High-frequency texture attenuation (fine pores sigma=2.0 vs mid blemishes/blotches sigma=6.0)
        hf_fine_0 = _high_freq_energy(l0, skin_mask, sigma=2.0)
        hf_fine_1 = _high_freq_energy(l1, skin_mask, sigma=2.0)
        hf_mid_0 = _high_freq_energy(l0, skin_mask, sigma=6.0)
        hf_mid_1 = _high_freq_energy(l1, skin_mask, sigma=6.0)

        fine_ratio = hf_fine_1 / max(1e-4, hf_fine_0)
        mid_ratio = hf_mid_1 / max(1e-4, hf_mid_0)

        # Skin tone variance convergence (neutral gray / tone unify)
        sel = skin_mask > 0.4
        if int(np.count_nonzero(sel)) > 50:
            var0 = float(np.std(l0[sel]) + np.std(a0[sel]) + np.std(b0[sel]))
            var1 = float(np.std(l1[sel]) + np.std(a1[sel]) + np.std(b1[sel]))
            var_converge = max(0.0, 1.0 - var1 / max(1e-4, var0))
        else:
            var_converge = 0.0

        # Map measured physical deltas -> RetouchStrengths
        smoothing_attenuation = max(0.0, 1.0 - fine_ratio)
        mid_attenuation = max(0.0, 1.0 - mid_ratio)

        skin_smoothing = round4(clamp(smoothing_attenuation * 1.35, 0.0, 0.85))
        neutral_gray = round4(clamp(max(0.0, mid_attenuation - smoothing_attenuation * 0.3) * 1.4, 0.0, 0.85))
        preserve_texture = round4(clamp(1.0 - smoothing_attenuation * 0.45, 0.72, 0.98))
        skin_whitening = round4(clamp(max(0.0, skin_dl_rel) / 14.0 + max(0.0, delta_ita) / 35.0, 0.0, 0.9))
        skin_tone_unify = round4(clamp(var_converge * 1.6, 0.0, 0.9))
        blemish_removal = round4(clamp(mid_attenuation * 1.25, 0.0, 0.85))
        warmth_shift = round4(clamp(((skin_b1 - skin_b0) - bg_db * 0.7) / 12.0, -0.5, 0.5))

        if nn_params is not None and float(np.max(np.abs(after_f - before_f))) > 0.004:
            # Fuse Siamese neural prior with full-resolution pore/ITA physical deltas
            skin_smoothing = round4(clamp(0.62 * skin_smoothing + 0.38 * clamp(nn_params["skin_smoothing"], 0.0, 0.85), 0.0, 0.85))
            neutral_gray = round4(clamp(0.62 * neutral_gray + 0.38 * clamp(nn_params["neutral_gray"], 0.0, 0.85), 0.0, 0.85))
            skin_whitening = round4(clamp(0.65 * skin_whitening + 0.35 * clamp(nn_params["skin_whitening"], 0.0, 0.90), 0.0, 0.90))
            skin_tone_unify = round4(clamp(0.62 * skin_tone_unify + 0.38 * clamp(nn_params["skin_tone_unify"], 0.0, 0.90), 0.0, 0.90))
            blemish_removal = round4(clamp(0.62 * blemish_removal + 0.38 * clamp(nn_params["blemish_removal"], 0.0, 0.85), 0.0, 0.85))
            warmth_shift = round4(clamp(0.65 * warmth_shift + 0.35 * clamp(nn_params["warmth_shift"], -0.50, 0.50), -0.50, 0.50))

        strengths: dict[str, float | bool | str] = {
            "skin_smoothing": skin_smoothing,
            "neutral_gray": neutral_gray,
            "skin_whitening": skin_whitening,
            "skin_tone_unify": skin_tone_unify,
            "blemish_removal": blemish_removal,
            "preserve_texture": preserve_texture,
            "warmth_shift": warmth_shift,
        }
        portrait_scopes: list[PresetScope] = ["portrait.skin"]

        # Local landmark-guided detail inference (under-eye, nasolabial, lips)
        wrinkle_details_active = False
        if face_b is not None and len(face_b.landmarks) >= 468:
            pts = face_b.landmarks
            rad = max(3, int(round(face_b.face_height * 0.035)))
            # Under-eye patches
            le_bot = pts[_LEFT_EYE_BOT]
            re_bot = pts[_RIGHT_EYE_BOT]
            ue0_l = _sample_region_lab(lab0, le_bot[0], le_bot[1] + rad * 1.4, rad)
            ue1_l = _sample_region_lab(lab1, le_bot[0], le_bot[1] + rad * 1.4, rad)
            ue0_r = _sample_region_lab(lab0, re_bot[0], re_bot[1] + rad * 1.4, rad)
            ue1_r = _sample_region_lab(lab1, re_bot[0], re_bot[1] + rad * 1.4, rad)
            if ue0_l and ue1_l and ue0_r and ue1_r:
                ue_lift = 0.5 * ((ue1_l[0] - ue0_l[0]) + (ue1_r[0] - ue0_r[0])) - (skin_l1 - skin_l0)
                if ue_lift > 1.2:
                    strengths["eye_bag_removal"] = round4(clamp(ue_lift / 9.0, 0.0, 0.85))
                    strengths["under_eye_cleanup"] = round4(clamp(ue_lift / 10.0, 0.0, 0.8))
                    wrinkle_details_active = True

            # Lip saturation / redness boost
            lip_cx = 0.5 * (pts[_UPPER_LIP, 0] + pts[_LOWER_LIP, 0])
            lip_cy = 0.5 * (pts[_UPPER_LIP, 1] + pts[_LOWER_LIP, 1])
            lip0 = _sample_region_lab(lab0, lip_cx, lip_cy, max(2, rad // 2))
            lip1 = _sample_region_lab(lab1, lip_cx, lip_cy, max(2, rad // 2))
            if lip0 and lip1:
                lip_red_gain = (lip1[1] - lip0[1]) - (skin_a1 - skin_a0)
                if lip_red_gain > 1.8:
                    strengths["lip_color"] = round4(clamp(lip_red_gain / 14.0, 0.0, 0.8))
                    wrinkle_details_active = True

        if wrinkle_details_active:
            portrait_scopes.append("portrait.wrinkle_detail")

        # Face geometry ratio inference
        geom_metrics: dict[str, float] = {}
        if face_b is not None and face_a is not None and not child_safe:
            geom_fields, geom_metrics = _infer_face_geometry(face_b, face_a)
            if geom_fields:
                strengths["allow_face_reshape"] = True
                strengths["allow_liquify"] = False
                strengths.update(geom_fields)
                portrait_scopes.append("portrait.face_reshape")

        # Enforce child-safe hard bounds unconditionally when child_safe=True
        if child_safe:
            strengths["allow_liquify"] = False
            strengths["allow_face_reshape"] = False
            strengths["allow_body_reshape"] = False
            for gf in FACE_GEOMETRY_FIELDS:
                strengths.pop(gf, None)
            strengths["skin_smoothing"] = min(float(strengths["skin_smoothing"]), CHILD_SAFE_MAX_SKIN_SMOOTHING)
            strengths["skin_whitening"] = min(float(strengths["skin_whitening"]), CHILD_SAFE_MAX_WHITENING)
            if "fine_wrinkle_removal" in strengths:
                strengths["fine_wrinkle_removal"] = min(
                    float(strengths["fine_wrinkle_removal"]), CHILD_SAFE_MAX_WRINKLE_SCULPT
                )
            portrait_scopes = [s for s in portrait_scopes if s != "portrait.face_reshape"]

        metrics["portrait"] = {
            "skin_delta_l_rel": round4(skin_dl_rel),
            "delta_ita_deg": round4(delta_ita),
            "fine_texture_ratio": round4(fine_ratio),
            "mid_texture_ratio": round4(mid_ratio),
            "skin_variance_convergence": round4(var_converge),
            "child_safe_enforced": child_safe,
            **geom_metrics,
        }

        portrait_req = PresetV2CreateRequest(
            kind="portrait",
            name=f"{name_prefix[:48]} · 人物" if mode == "both" else name_prefix[:60],
            category="双图反推",
            tags=["双图反推", "人物精修", "像素蛋糕迁移"] + (["护童锁"] if child_safe else []),
            description="由原图与目标成片反推的 100% 白盒人物精修草稿，所有滑块均为真实数值，可自由微调。",
            origin=PresetOrigin(
                source="image_pair_infer",
                imported_at=utc_now_iso(),
                fidelity_note="双图反推人物精修（真实滑块可手调）",
            ),
            scopes=portrait_scopes,
            child_safe=child_safe,
            payload=PresetPayload(strengths=strengths, adjustments={}),
        )

    return PairInferenceResult(
        portrait_request=portrait_req,
        scene_request=scene_req,
        face_detected_before=face_b is not None,
        face_detected_after=face_a is not None,
        metrics=metrics,
        warnings=warnings,
    )
