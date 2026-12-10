"""Capture One `.costyle` / `.copreset` XML white-box preset importer."""

from __future__ import annotations

import math
import re
from typing import Any

from portrait_craft.core.preset_v2 import (
    PresetOrigin,
    PresetPayload,
    PresetScope,
    PresetV2CreateRequest,
)
from portrait_craft.importers._utils import (
    clamp,
    clean_preset_name,
    is_identity_curve,
    kelvin_to_relative_temp,
    resample_curve_pchip,
    round4,
    safe_parse_xml,
    safe_source_filename,
    utc_now_iso,
)
from portrait_craft.importers.types import (
    ImportedPresetCandidate,
    ImportFieldDiagnostic,
)

# Capture One Basic Color Editor hue bucket mapping (index/name -> Portrait Craft 8 hues)
_C1_COLOR_EDITOR_HUES: tuple[tuple[str, str], ...] = (
    ("Red", "red"),
    ("Orange", "orange"),
    ("Yellow", "yellow"),
    ("Green", "green"),
    ("Cyan", "aqua"),
    ("Aqua", "aqua"),
    ("Blue", "blue"),
    ("Purple", "purple"),
    ("Magenta", "magenta"),
)

_C1_UNSUPPORTED_KEYS: dict[str, str] = {
    "ICCProfile": "Capture One 相机 ICC 色彩配置文件需由独立色彩管线管理",
    "FilmCurve": "Capture One 相机胶片曲线特性未内置，建议套用后微调对比度/曲线",
    "LumaCurveMode": "Capture One 曲线计算模式参数为内部元信息",
    "Layers": "Capture One 局部图层蒙版不可移植为全局预设",
    "LCC": "镜头光晕校准（LCC）为单机单镜单图数据，已自动跳过",
    "Keystone": "梯形透视校正为单图构图参数，已自动跳过",
    "Crop": "单图裁剪信息已自动剥离",
}


def _as_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _parse_c1_curve_points(raw: str) -> list[tuple[float, float]] | None:
    """Parse Capture One curve string formats (`x,y;x,y;...` or `x y; x y`, 0..1 or 0..255)."""
    text = raw.strip()
    if not text:
        return None
    # Split on ';' or '|'
    chunks = [c.strip() for c in re.split(r"[;|]", text) if c.strip()]
    pts: list[tuple[float, float]] = []
    for chunk in chunks:
        nums = [p.strip() for p in re.split(r"[,\s]+", chunk) if p.strip()]
        if len(nums) >= 2:
            x = _as_float(nums[0])
            y = _as_float(nums[1])
            if x is not None and y is not None:
                pts.append((x, y))
    if len(pts) < 2:
        return None
    return pts


def _resample_c1_curve(pts: list[tuple[float, float]]) -> tuple[float, float, float, float, float]:
    max_coord = max(max(x, y) for x, y in pts)
    domain_max = 1.0 if max_coord <= 1.05 else 255.0
    return resample_curve_pchip(pts, domain_max=domain_max)


def _parse_c1_color_wheel(raw: str) -> dict[str, float] | None:
    """Parse Capture One ColorBalance wheel string (`hue,sat` or `r,g,b` or `hue;sat;lum`)."""
    nums = [n for n in (_as_float(tok) for tok in re.split(r"[,;\s]+", raw.strip())) if n is not None]
    if len(nums) < 2:
        return None
    # Capture One ColorBalance typically stores (Hue 0..360, Saturation 0..100[, Lightness -100..100])
    hue = clamp(nums[0], 0.0, 360.0)
    sat = clamp(nums[1], 0.0, 100.0)
    lum = clamp(nums[2], -100.0, 100.0) if len(nums) >= 3 else 0.0
    if abs(sat) < 1e-4 and abs(lum) < 1e-4:
        return None
    return {"hue": round4(hue), "saturation": round4(sat), "luminance": round4(lum)}


def parse_capture_one_bytes(
    data: bytes | str,
    *,
    filename: str | None = None,
) -> ImportedPresetCandidate:
    """Parse Capture One `.costyle` / `.copreset` XML into a pure `scene` white-box PresetV2."""
    root = safe_parse_xml(data)
    is_copreset = bool(filename and filename.lower().endswith(".copreset"))
    detected_format = "capture_one_copreset" if is_copreset else "capture_one_costyle"

    kv: dict[str, str] = {}
    meta_name = root.attrib.get("Name") or root.attrib.get("name") or root.attrib.get("Title")

    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "E":
            key = elem.attrib.get("K") or elem.attrib.get("k")
            val = elem.attrib.get("V")
            if val is None:
                val = elem.attrib.get("v")
            if key and val is not None:
                kv[key.strip()] = val.strip()
        elif tag in {"Name", "Title"} and elem.text and elem.text.strip() and not meta_name:
            meta_name = elem.text.strip()

    if not kv:
        raise ValueError("未在该 Capture One 文件中找到 `<E K=\"...\" V=\"...\"/>` 参数条目。")

    diagnostics: list[ImportFieldDiagnostic] = []
    color: dict[str, Any] = {}
    hsl: dict[str, dict[str, float]] = {}
    grading: dict[str, Any] = {}
    detail: dict[str, float] = {}
    adjustments: dict[str, Any] = {}

    has_tone = False
    has_hsl_grading = False
    has_detail_effects = False

    def rec(src: str, target: str | None, status: str, note: str | None = None) -> None:
        diagnostics.append(
            ImportFieldDiagnostic(
                source_key=src,
                target_field=target,
                status=status,  # type: ignore[arg-type]
                note=note,
            )
        )

    # --- Basic Exposure & Tone ---
    exp = _as_float(kv.get("Exposure"))
    if exp is not None and abs(exp) > 1e-6:
        color["exposure"] = round4(clamp(exp, -4.0, 4.0))
        has_tone = True
        rec("Exposure", "color.exposure", "mapped")

    contrast = _as_float(kv.get("Contrast"))
    if contrast is not None and abs(contrast) > 1e-6:
        color["contrast"] = round4(clamp(contrast / 50.0, -1.0, 1.0))
        has_tone = True
        rec("Contrast", "color.contrast", "mapped")

    brightness = _as_float(kv.get("Brightness"))
    if brightness is not None and abs(brightness) > 1e-6:
        # Capture One Brightness shifts midtones non-linearly -> map approximately to gamma
        gamma_val = round4(clamp(1.0 + (brightness / 50.0) * 0.45, 0.5, 2.0))
        color["gamma"] = gamma_val
        has_tone = True
        rec(
            "Brightness",
            "color.gamma",
            "approximate",
            "Capture One 亮度 (Brightness) 已近似映射到中灰伽马，可在右侧微调",
        )

    sat = _as_float(kv.get("Saturation"))
    if sat is not None and abs(sat) > 1e-6:
        color["saturation"] = round4(clamp(sat / 100.0, -1.0, 1.0))
        has_tone = True
        rec("Saturation", "color.saturation", "mapped")

    # --- White Balance ---
    wb_temp = _as_float(kv.get("WhiteBalanceTemperature"))
    wb_temp_delta = _as_float(kv.get("WhiteBalanceTemperatureDelta"))
    if wb_temp_delta is not None and abs(wb_temp_delta) > 1e-6:
        color["temperature"] = round4(clamp(wb_temp_delta / 2500.0, -1.0, 1.0))
        has_tone = True
        rec("WhiteBalanceTemperatureDelta", "color.temperature", "approximate", "已按相对色温偏移转换")
    elif wb_temp is not None and wb_temp >= 1500.0:
        color["temperature"] = kelvin_to_relative_temp(wb_temp)
        has_tone = True
        rec(
            "WhiteBalanceTemperature",
            "color.temperature",
            "approximate",
            f"绝对色温 {int(round(wb_temp))}K 已按 5500K 基准折算为相对色温",
        )

    wb_tint = _as_float(kv.get("WhiteBalanceTint"))
    if wb_tint is not None and abs(wb_tint) > 1e-6:
        color["tint"] = round4(clamp(wb_tint / 50.0, -1.0, 1.0))
        has_tone = True
        rec("WhiteBalanceTint", "color.tint", "mapped")

    # --- HDR Recovery (Note sign convention: C1 HighlightRecovery > 0 pulls highlights down!) ---
    hi_rec = _as_float(kv.get("HighlightRecovery"))
    if hi_rec is None:
        hi_rec = _as_float(kv.get("HDRHighlight"))
    if hi_rec is not None and abs(hi_rec) > 1e-6:
        # HighlightRecovery (0..100) pulls highlights down -> negative highlights
        mapped_hi = -hi_rec / 100.0 if "HighlightRecovery" in kv else hi_rec / 100.0
        color["highlights"] = round4(clamp(mapped_hi, -1.0, 1.0))
        has_tone = True
        rec(
            "HighlightRecovery" if "HighlightRecovery" in kv else "HDRHighlight",
            "color.highlights",
            "mapped",
        )

    sh_rec = _as_float(kv.get("ShadowRecovery"))
    if sh_rec is None:
        sh_rec = _as_float(kv.get("HDRShadow"))
    if sh_rec is not None and abs(sh_rec) > 1e-6:
        color["shadows"] = round4(clamp(sh_rec / 100.0, -1.0, 1.0))
        has_tone = True
        rec(
            "ShadowRecovery" if "ShadowRecovery" in kv else "HDRShadow",
            "color.shadows",
            "mapped",
        )

    white_rec = _as_float(kv.get("WhiteRecovery")) or _as_float(kv.get("HDRWhite"))
    if white_rec is not None and abs(white_rec) > 1e-6:
        color["whites"] = round4(clamp(white_rec / 100.0, -1.0, 1.0))
        has_tone = True
        rec("HDRWhite", "color.whites", "mapped")

    black_rec = _as_float(kv.get("BlackRecovery")) or _as_float(kv.get("HDRBlack"))
    if black_rec is not None and abs(black_rec) > 1e-6:
        color["blacks"] = round4(clamp(black_rec / 100.0, -1.0, 1.0))
        has_tone = True
        rec("HDRBlack", "color.blacks", "mapped")

    # --- Curves (PCHIP 5-point resampling) ---
    for c1_key, target_key in (
        ("GradationCurve", "curve"),
        ("LumaCurve", "curve"),
        ("RedCurve", "curve_red"),
        ("GreenCurve", "curve_green"),
        ("BlueCurve", "curve_blue"),
    ):
        if target_key in color or c1_key not in kv:
            continue
        pts = _parse_c1_curve_points(kv[c1_key])
        if pts:
            curve = _resample_c1_curve(pts)
            if not is_identity_curve(curve):
                color[target_key] = list(curve)
                has_tone = True
                rec(c1_key, f"color.{target_key}", "mapped")

    # --- Color Editor (basic 8-hue HSL) ---
    for c1_hue, target_hue in _C1_COLOR_EDITOR_HUES:
        h = _as_float(kv.get(f"ColorEditor{c1_hue}Hue"))
        s = _as_float(kv.get(f"ColorEditor{c1_hue}Saturation"))
        lum = _as_float(kv.get(f"ColorEditor{c1_hue}Lightness"))
        if any(v is not None and abs(v) > 1e-6 for v in (h, s, lum)):
            hsl[target_hue] = {
                "hue": round4(clamp((h or 0.0) * 1.5, -45.0, 45.0)),
                "saturation": round4(clamp((s or 0.0) / 100.0, -1.0, 1.0)),
                "lightness": round4(clamp((lum or 0.0) / 100.0, -1.0, 1.0)),
                "saturation_limit": 1.0,
            }
            has_hsl_grading = True
            rec(f"ColorEditor.{c1_hue}", f"color.hsl.{target_hue}", "mapped")
    if hsl:
        color["hsl"] = hsl

    # --- Color Balance 3-Way Wheels ---
    for c1_key, wheel_key in (
        ("ColorBalanceShadow", "shadows"),
        ("ColorBalanceMidtone", "midtones"),
        ("ColorBalanceHighlight", "highlights"),
    ):
        if c1_key in kv:
            wheel = _parse_c1_color_wheel(kv[c1_key])
            if wheel is not None:
                grading[wheel_key] = wheel
                has_hsl_grading = True
                rec(c1_key, f"color_grading.{wheel_key}", "approximate", "Capture One 色彩平衡色轮已映射")

    # --- Clarity / Structure / Sharpness / NR / Grain / Dehaze / Vignetting ---
    clarity = _as_float(kv.get("Clarity"))
    structure = _as_float(kv.get("Structure"))
    if (clarity is not None and abs(clarity) > 1e-6) or (structure is not None and abs(structure) > 1e-6):
        combined = ((clarity or 0.0) + 0.5 * (structure or 0.0)) / 100.0
        detail["clarity"] = round4(clamp(combined, -1.0, 1.0))
        has_detail_effects = True
        if structure is not None and abs(structure) > 1e-6:
            rec(
                "Clarity+Structure",
                "detail.clarity",
                "approximate",
                "Capture One 结构 (Structure) 已按 0.5 权重融入清晰度滑块",
            )
        else:
            rec("Clarity", "detail.clarity", "mapped")

    sharp = _as_float(kv.get("SharpeningAmount"))
    if sharp is not None and sharp > 0:
        detail["sharpening"] = round4(clamp(sharp / 300.0, 0.0, 1.0))
        has_detail_effects = True
        rec("SharpeningAmount", "detail.sharpening", "mapped")

    nr = _as_float(kv.get("NoiseReductionLuminance"))
    if nr is not None and nr > 0:
        detail["noise_reduction"] = round4(clamp(nr / 100.0, 0.0, 1.0))
        has_detail_effects = True
        rec("NoiseReductionLuminance", "detail.noise_reduction", "mapped")

    grain = _as_float(kv.get("FilmGrainImpact"))
    if grain is not None and grain > 0:
        detail["grain"] = round4(clamp(grain / 100.0, 0.0, 1.0))
        has_detail_effects = True
        rec("FilmGrainImpact", "detail.grain", "mapped")

    dehaze = _as_float(kv.get("DehazeAmount"))
    if dehaze is not None and abs(dehaze) > 1e-6:
        adjustments["dehaze"] = round4(clamp(dehaze, -100.0, 100.0))
        has_detail_effects = True
        rec("DehazeAmount", "dehaze", "mapped")

    vig = _as_float(kv.get("Vignetting"))
    if vig is not None and abs(vig) > 1e-6:
        # Capture One Vignetting range is typically -100..100 (or -6..6 EV)
        scaled_vig = vig * 16.0 if abs(vig) <= 6.0 else vig
        adjustments["vignette_amount"] = round4(clamp(scaled_vig, -100.0, 100.0))
        has_detail_effects = True
        rec("Vignetting", "vignette_amount", "mapped")

    # --- Unsupported Capture One-specific entries ---
    for key, reason in _C1_UNSUPPORTED_KEYS.items():
        if key in kv and kv[key].strip().lower() not in {"", "0", "false", "none"}:
            rec(key, None, "skipped", reason)

    if not any(d.status in {"mapped", "approximate"} for d in diagnostics):
        raise ValueError("未在该 Capture One 样式文件中识别到有效的调色参数。")

    scopes: list[PresetScope] = []
    if has_tone:
        scopes.append("scene.tone_color")
    if has_hsl_grading:
        scopes.append("scene.hsl_grading")
    if has_detail_effects:
        scopes.append("scene.detail_effects")
    if not scopes:
        scopes.append("scene.tone_color")

    if color:
        adjustments["color"] = color
    if grading:
        adjustments["color_grading"] = grading
    if detail:
        adjustments["detail"] = detail

    name = clean_preset_name(meta_name, filename, "Capture One 样式")
    mapped_n = sum(1 for d in diagnostics if d.status == "mapped")
    approx_n = sum(1 for d in diagnostics if d.status == "approximate")
    skip_n = sum(1 for d in diagnostics if d.status == "skipped")
    fidelity_note = (
        f"已映射 {mapped_n} 项真实滑块"
        + (f" · {approx_n} 项近似转换" if approx_n else "")
        + (f" · {skip_n} 项 C1 专属参数已跳过" if skip_n else "")
    )

    request = PresetV2CreateRequest(
        kind="scene",
        name=name,
        category="Capture One 导入",
        tags=["Capture One", "白盒调色"],
        description=f"导入自 Capture One ({'.copreset' if is_copreset else '.costyle'})，{fidelity_note}。",
        origin=PresetOrigin(
            source="capture_one",
            imported_at=utc_now_iso(),
            fidelity_note=fidelity_note[:200],
            source_filename=safe_source_filename(filename),
        ),
        scopes=scopes,
        payload=PresetPayload(strengths={}, adjustments=adjustments),
    )
    return ImportedPresetCandidate(
        request=request,
        detected_format=detected_format,
        diagnostics=diagnostics,
    )
