"""Lightroom / Camera Raw importers: `.xmp`, `.lrtemplate` (safe Lua parser), and mobile `.dng`."""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from typing import Any

from portrait_craft.core.preset_v2 import (
    PresetOrigin,
    PresetOriginSource,
    PresetPayload,
    PresetScope,
    PresetV2CreateRequest,
)
from portrait_craft.importers._utils import (
    IDENTITY_CURVE,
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

CRS_NS = "http://ns.adobe.com/camera-raw-settings/1.0/"
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"

HSL_COLOR_MAP: tuple[tuple[str, str], ...] = (
    ("Red", "red"),
    ("Orange", "orange"),
    ("Yellow", "yellow"),
    ("Green", "green"),
    ("Aqua", "aqua"),
    ("Blue", "blue"),
    ("Purple", "purple"),
    ("Magenta", "magenta"),
)

# Lightroom-only structural/local/lens keys explicitly surfaced as skipped in diagnostics
_KNOWN_UNSUPPORTED_LR_KEYS: dict[str, str] = {
    "MaskGroupBasedCorrections": "Lightroom 专属 AI 局部蒙版（单图空间区域）不可移植为全局预设",
    "PaintBasedCorrections": "Lightroom 局部画笔调整不可移植",
    "GradientBasedCorrections": "Lightroom 渐变滤镜不可移植",
    "CircularGradientBasedCorrections": "Lightroom 径向滤镜不可移植",
    "RetouchAreas": "Lightroom 局部污点修复不可移植",
    "Look": "Lightroom 专属外部色彩配置文件 (.xmp Look/Profile) 未内置，建议另行导入对应 LUT",
    "LensProfileEnable": "镜头配置文件开关由本软件镜头模块独立控制",
    "AutoLateralCA": "镜头色差自动校正未映射到场景预设",
    "UprightVersion": "几何校正 Upright 为单图构图参数，已自动剥离",
    "CropTop": "单图裁剪参数已自动剥离",
    "CropLeft": "单图裁剪参数已自动剥离",
}

# ---------------------------------------------------------------------------
# 1. Shared Lightroom -> PresetV2 white-box mapper
# ---------------------------------------------------------------------------


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    return None


def map_lightroom_settings(
    scalars: dict[str, Any],
    curves: dict[str, list[tuple[float, float]]],
    *,
    name: str,
    category: str,
    origin_source: PresetOriginSource,
    detected_format: str,
    filename: str | None = None,
    extra_skipped: list[tuple[str, str]] | None = None,
) -> ImportedPresetCandidate:
    """Convert normalized Lightroom scalar/curve maps into a pure `scene` white-box PresetV2."""
    diagnostics: list[ImportFieldDiagnostic] = []
    warnings: list[str] = []

    color: dict[str, Any] = {}
    hsl: dict[str, dict[str, float]] = {}
    grading: dict[str, Any] = {}
    calibration: dict[str, float] = {}
    detail: dict[str, float] = {}
    adjustments: dict[str, Any] = {}

    has_tone = False
    has_hsl_grading = False
    has_detail_effects = False

    def rec(
        src: str,
        target: str | None,
        status: str,
        note: str | None = None,
    ) -> None:
        diagnostics.append(
            ImportFieldDiagnostic(
                source_key=src,
                target_field=target,
                status=status,  # type: ignore[arg-type]
                note=note,
            )
        )

    # --- Basic Tone ---
    exp = _as_float(scalars.get("Exposure2012"))
    exp_key = "Exposure2012"
    if exp is None:
        exp = _as_float(scalars.get("Exposure"))
        exp_key = "Exposure"
    if exp is not None:
        color["exposure"] = round4(clamp(exp, -4.0, 4.0))
        has_tone = True
        rec(exp_key, "color.exposure", "mapped")

    contrast = _as_float(scalars.get("Contrast2012"))
    contrast_key = "Contrast2012"
    if contrast is None:
        contrast = _as_float(scalars.get("Contrast"))
        contrast_key = "Contrast"
    if contrast is not None:
        color["contrast"] = round4(clamp(contrast / 100.0, -1.0, 1.0))
        has_tone = True
        rec(contrast_key, "color.contrast", "mapped")

    for lr_key, target_key in (
        ("Highlights2012", "highlights"),
        ("Shadows2012", "shadows"),
        ("Whites2012", "whites"),
        ("Blacks2012", "blacks"),
    ):
        val = _as_float(scalars.get(lr_key))
        if val is not None:
            color[target_key] = round4(clamp(val / 100.0, -1.0, 1.0))
            has_tone = True
            rec(lr_key, f"color.{target_key}", "mapped")

    # --- White Balance & Vibrance/Saturation ---
    inc_temp = _as_float(scalars.get("IncrementalTemperature"))
    abs_temp = _as_float(scalars.get("Temperature"))
    if inc_temp is not None:
        color["temperature"] = round4(clamp(inc_temp / 100.0, -1.0, 1.0))
        has_tone = True
        rec("IncrementalTemperature", "color.temperature", "mapped")
    elif abs_temp is not None:
        if abs_temp >= 1500.0:
            color["temperature"] = kelvin_to_relative_temp(abs_temp)
            rec(
                "Temperature",
                "color.temperature",
                "approximate",
                f"绝对色温 {int(round(abs_temp))}K 已按 5500K 基准折算为相对色温，可在右侧微调",
            )
        else:
            color["temperature"] = round4(clamp(abs_temp / 100.0, -1.0, 1.0))
            rec("Temperature", "color.temperature", "mapped")
        has_tone = True

    inc_tint = _as_float(scalars.get("IncrementalTint"))
    abs_tint = _as_float(scalars.get("Tint"))
    if inc_tint is not None:
        color["tint"] = round4(clamp(inc_tint / 100.0, -1.0, 1.0))
        has_tone = True
        rec("IncrementalTint", "color.tint", "mapped")
    elif abs_tint is not None:
        color["tint"] = round4(clamp(abs_tint / 100.0, -1.0, 1.0))
        has_tone = True
        rec("Tint", "color.tint", "mapped")

    for lr_key, target_key in (("Vibrance", "vibrance"), ("Saturation", "saturation")):
        val = _as_float(scalars.get(lr_key))
        if val is not None:
            color[target_key] = round4(clamp(val / 100.0, -1.0, 1.0))
            has_tone = True
            rec(lr_key, f"color.{target_key}", "mapped")

    # --- Tone Curves (PCHIP 5-point resampling) + Parametric Curve ---
    base_curve = IDENTITY_CURVE
    luma_pts = curves.get("ToneCurvePV2012") or curves.get("ToneCurve")
    if luma_pts:
        base_curve = resample_curve_pchip(luma_pts, domain_max=255.0)
        color["curve"] = list(base_curve)
        has_tone = True
        rec("ToneCurvePV2012", "color.curve", "mapped")

    p_shadows = _as_float(scalars.get("ParametricShadows")) or 0.0
    p_darks = _as_float(scalars.get("ParametricDarks")) or 0.0
    p_lights = _as_float(scalars.get("ParametricLights")) or 0.0
    p_highlights = _as_float(scalars.get("ParametricHighlights")) or 0.0
    if any(abs(v) > 1e-6 for v in (p_shadows, p_darks, p_lights, p_highlights)):
        merged_curve = [
            round4(clamp(base_curve[0] + (p_shadows / 100.0) * 0.08, 0.0, 1.0)),
            round4(
                clamp(
                    base_curve[1] + (p_darks / 100.0) * 0.14 + (p_shadows / 100.0) * 0.05,
                    0.0,
                    1.0,
                )
            ),
            round4(base_curve[2]),
            round4(
                clamp(
                    base_curve[3] + (p_lights / 100.0) * 0.14 + (p_highlights / 100.0) * 0.05,
                    0.0,
                    1.0,
                )
            ),
            round4(clamp(base_curve[4] + (p_highlights / 100.0) * 0.08, 0.0, 1.0)),
        ]
        color["curve"] = merged_curve
        has_tone = True
        rec(
            "ParametricCurve",
            "color.curve",
            "approximate",
            "参数化曲线已叠加融合到 5 点亮度曲线，可继续手动拖动曲线节点",
        )

    for lr_curve_key, target_key in (
        ("ToneCurvePV2012Red", "curve_red"),
        ("ToneCurvePV2012Green", "curve_green"),
        ("ToneCurvePV2012Blue", "curve_blue"),
    ):
        pts = curves.get(lr_curve_key)
        if pts:
            resampled = resample_curve_pchip(pts, domain_max=255.0)
            if not is_identity_curve(resampled):
                color[target_key] = list(resampled)
                has_tone = True
                rec(lr_curve_key, f"color.{target_key}", "mapped")

    # --- 8-Band HSL ---
    for xmp_hue, target_hue in HSL_COLOR_MAP:
        h_val = _as_float(scalars.get(f"HueAdjustment{xmp_hue}"))
        s_val = _as_float(scalars.get(f"SaturationAdjustment{xmp_hue}"))
        l_val = _as_float(scalars.get(f"LuminanceAdjustment{xmp_hue}"))
        if any(v is not None and abs(v) > 1e-6 for v in (h_val, s_val, l_val)):
            hsl[target_hue] = {
                "hue": round4(clamp((h_val or 0.0) * 0.45, -45.0, 45.0)),
                "saturation": round4(clamp((s_val or 0.0) / 100.0, -1.0, 1.0)),
                "lightness": round4(clamp((l_val or 0.0) / 100.0, -1.0, 1.0)),
                "saturation_limit": 1.0,
            }
            has_hsl_grading = True
            rec(f"HSL.{xmp_hue}", f"color.hsl.{target_hue}", "mapped")
    if hsl:
        color["hsl"] = hsl

    # --- 3-Way Color Grading (with legacy SplitToning fallback) ---
    def read_wheel(prefix: str, fallback_prefix: str | None = None) -> dict[str, float] | None:
        h = _as_float(scalars.get(f"{prefix}Hue"))
        if h is None and fallback_prefix:
            h = _as_float(scalars.get(f"{fallback_prefix}Hue"))
        s = _as_float(scalars.get(f"{prefix}Sat"))
        if s is None and fallback_prefix:
            s = _as_float(scalars.get(f"{fallback_prefix}Saturation"))
        lum = _as_float(scalars.get(f"{prefix}Lum"))
        if h is None and s is None and lum is None:
            return None
        if (s or 0.0) == 0.0 and (lum or 0.0) == 0.0 and (h or 0.0) == 0.0:
            return None
        return {
            "hue": round4(clamp(h or 0.0, 0.0, 360.0)),
            "saturation": round4(clamp(s or 0.0, 0.0, 100.0)),
            "luminance": round4(clamp(lum or 0.0, -100.0, 100.0)),
        }

    for wheel_key, prefix, fallback_prefix in (
        ("shadows", "ColorGradeShadow", "SplitToningShadow"),
        ("midtones", "ColorGradeMidtone", None),
        ("highlights", "ColorGradeHighlight", "SplitToningHighlight"),
    ):
        w = read_wheel(prefix, fallback_prefix)
        if w is not None:
            grading[wheel_key] = w
            has_hsl_grading = True
            rec(prefix, f"color_grading.{wheel_key}", "mapped")

    cg_blend = _as_float(scalars.get("ColorGradeBlending"))
    if cg_blend is not None and grading:
        grading["blending"] = round4(clamp(cg_blend, 0.0, 100.0))
    cg_balance = _as_float(scalars.get("SplitToningBalance"))
    if cg_balance is None:
        cg_balance = _as_float(scalars.get("ColorGradeBalance"))
    if cg_balance is not None and grading:
        grading["balance"] = round4(clamp(cg_balance, -100.0, 100.0))

    # --- Camera Calibration ---
    for lr_key, target_key in (
        ("ShadowTint", "shadow_tint"),
        ("RedHue", "red_hue"),
        ("RedSaturation", "red_saturation"),
        ("GreenHue", "green_hue"),
        ("GreenSaturation", "green_saturation"),
        ("BlueHue", "blue_hue"),
        ("BlueSaturation", "blue_saturation"),
    ):
        val = _as_float(scalars.get(lr_key))
        if val is not None and abs(val) > 1e-6:
            calibration[target_key] = round4(clamp(val, -100.0, 100.0))
            has_hsl_grading = True
            rec(lr_key, f"camera_calibration.{target_key}", "mapped")

    # --- Detail, Dehaze & Vignette ---
    clarity = _as_float(scalars.get("Clarity2012"))
    texture = _as_float(scalars.get("Texture"))
    if clarity is not None or texture is not None:
        detail["clarity"] = round4(
            clamp(((clarity or 0.0) + 0.5 * (texture or 0.0)) / 100.0, -1.0, 1.0)
        )
        has_detail_effects = True
        if texture is not None and abs(texture) > 1e-6:
            rec(
                "Clarity2012+Texture",
                "detail.clarity",
                "approximate",
                "Lightroom 纹理 (Texture) 已按 0.5 权重折算融入清晰度滑块",
            )
        else:
            rec("Clarity2012", "detail.clarity", "mapped")

    sharpness = _as_float(scalars.get("Sharpness"))
    if sharpness is not None and sharpness > 0:
        detail["sharpening"] = round4(clamp((sharpness - 25.0) / 100.0, 0.0, 1.0))
        has_detail_effects = True
        rec("Sharpness", "detail.sharpening", "mapped")

    nr = _as_float(scalars.get("LuminanceSmoothing"))
    if nr is not None and nr > 0:
        detail["noise_reduction"] = round4(clamp(nr / 100.0, 0.0, 1.0))
        has_detail_effects = True
        rec("LuminanceSmoothing", "detail.noise_reduction", "mapped")

    grain = _as_float(scalars.get("GrainAmount"))
    if grain is not None and grain > 0:
        detail["grain"] = round4(clamp(grain / 100.0, 0.0, 1.0))
        has_detail_effects = True
        rec("GrainAmount", "detail.grain", "mapped")

    dehaze = _as_float(scalars.get("Dehaze"))
    if dehaze is not None and abs(dehaze) > 1e-6:
        adjustments["dehaze"] = round4(clamp(dehaze, -100.0, 100.0))
        has_detail_effects = True
        rec("Dehaze", "dehaze", "mapped")

    vig_amt = _as_float(scalars.get("PostCropVignetteAmount"))
    if vig_amt is not None and abs(vig_amt) > 1e-6:
        adjustments["vignette_amount"] = round4(clamp(vig_amt, -100.0, 100.0))
        vig_mid = _as_float(scalars.get("PostCropVignetteMidpoint"))
        vig_fea = _as_float(scalars.get("PostCropVignetteFeather"))
        if vig_mid is not None:
            adjustments["vignette_midpoint"] = round4(clamp(vig_mid, 0.0, 100.0))
        if vig_fea is not None:
            adjustments["vignette_feather"] = round4(clamp(vig_fea, 0.0, 100.0))
        has_detail_effects = True
        rec("PostCropVignetteAmount", "vignette_amount", "mapped")

    # --- Detect unsupported Lightroom-only fields for honest diagnostics ---
    seen_skipped: set[str] = set()
    for key, reason in _KNOWN_UNSUPPORTED_LR_KEYS.items():
        if key in scalars and key not in seen_skipped:
            val = scalars[key]
            # Ignore disabled/zero flags
            if str(val).strip().lower() in {"0", "false", "", "none"}:
                continue
            seen_skipped.add(key)
            rec(key, None, "skipped", reason)
    for key, reason in extra_skipped or []:
        if key not in seen_skipped:
            seen_skipped.add(key)
            rec(key, None, "skipped", reason)

    mapped_or_approx = [d for d in diagnostics if d.status in {"mapped", "approximate"}]
    if not mapped_or_approx:
        raise ValueError("未在该 Lightroom 预设中识别到有效的调色参数（可能仅包含外部 Profile 或局部蒙版）。")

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
    if calibration:
        adjustments["camera_calibration"] = calibration
    if detail:
        adjustments["detail"] = detail

    tag_map: dict[PresetOriginSource, list[str]] = {
        "lightroom_xmp": ["Lightroom", "XMP", "白盒调色"],
        "lightroom_lrtemplate": ["Lightroom", "LRTemplate", "白盒调色"],
        "lightroom_dng": ["Lightroom Mobile", "DNG", "白盒调色"],
    }

    mapped_n = sum(1 for d in diagnostics if d.status == "mapped")
    approx_n = sum(1 for d in diagnostics if d.status == "approximate")
    skip_n = sum(1 for d in diagnostics if d.status == "skipped")
    fidelity_note = (
        f"已映射 {mapped_n} 项真实滑块"
        + (f" · {approx_n} 项近似转换" if approx_n else "")
        + (f" · {skip_n} 项专属参数已跳过" if skip_n else "")
    )

    request = PresetV2CreateRequest(
        kind="scene",
        name=name,
        category=category[:40] or "Lightroom 导入",
        tags=tag_map.get(origin_source, ["Lightroom", "白盒调色"]),
        description=f"导入自 Lightroom / Camera Raw，{fidelity_note}，不覆盖人像精修。",
        origin=PresetOrigin(
            source=origin_source,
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
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 2. `.xmp` XML parser (hardened against XXE)
# ---------------------------------------------------------------------------


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    if ":" in tag:
        return tag.rsplit(":", 1)[1]
    return tag


def _is_crs_tag(tag: str) -> bool:
    return tag.startswith(f"{{{CRS_NS}}}") or tag.startswith("crs:")


def parse_xmp_bytes(
    data: bytes | str,
    *,
    filename: str | None = None,
    origin_source: PresetOriginSource = "lightroom_xmp",
    detected_format: str = "lightroom_xmp",
) -> ImportedPresetCandidate:
    """Safely parse an Adobe Lightroom / Camera Raw `.xmp` file into a scene PresetV2 candidate."""
    root = safe_parse_xml(data)

    scalars: dict[str, Any] = {}
    curves: dict[str, list[tuple[float, float]]] = {}
    localized_name: str | None = None
    localized_group: str | None = None
    extra_skipped: list[tuple[str, str]] = []

    for elem in root.iter():
        # 1) crs:* attributes on rdf:Description or other elements
        for attr_name, attr_val in elem.attrib.items():
            if _is_crs_tag(attr_name):
                key = _local_tag(attr_name)
                val = attr_val.strip()
                if val:
                    scalars[key] = val

        # 2) crs:* child elements
        if not _is_crs_tag(elem.tag):
            continue
        key = _local_tag(elem.tag)

        if key == "Name":
            for li in elem.iter():
                if _local_tag(li.tag) == "li" and li.text and li.text.strip():
                    localized_name = li.text.strip()
                    break
            if not localized_name and elem.text and elem.text.strip():
                localized_name = elem.text.strip()
            continue

        if key == "Group":
            for li in elem.iter():
                if _local_tag(li.tag) == "li" and li.text and li.text.strip():
                    localized_group = li.text.strip()
                    break
            if not localized_group and elem.text and elem.text.strip():
                localized_group = elem.text.strip()
            continue

        if key in {
            "ToneCurvePV2012",
            "ToneCurve",
            "ToneCurvePV2012Red",
            "ToneCurvePV2012Green",
            "ToneCurvePV2012Blue",
        }:
            pts: list[tuple[float, float]] = []
            for li in elem.iter():
                if _local_tag(li.tag) == "li" and li.text:
                    parts = [p.strip() for p in li.text.split(",")]
                    if len(parts) == 2:
                        x = _as_float(parts[0])
                        y = _as_float(parts[1])
                        if x is not None and y is not None:
                            pts.append((clamp(x, 0.0, 255.0), clamp(y, 0.0, 255.0)))
            if len(pts) >= 2:
                curves[key] = pts
            continue

        if key in _KNOWN_UNSUPPORTED_LR_KEYS:
            extra_skipped.append((key, _KNOWN_UNSUPPORTED_LR_KEYS[key]))
            continue

        if len(elem) == 0 and elem.text and elem.text.strip() and key not in scalars:
            scalars[key] = elem.text.strip()

    resolved_name = clean_preset_name(
        localized_name or (str(scalars["Name"]) if "Name" in scalars else None),
        filename,
        "Lightroom 预设",
    )
    resolved_category = (
        localized_group
        or (str(scalars["Group"]).strip() if "Group" in scalars else "")
        or ("Lightroom 手机导入" if origin_source == "lightroom_dng" else "Lightroom 导入")
    )

    return map_lightroom_settings(
        scalars,
        curves,
        name=resolved_name,
        category=resolved_category,
        origin_source=origin_source,
        detected_format=detected_format,
        filename=filename,
        extra_skipped=extra_skipped,
    )


# ---------------------------------------------------------------------------
# 3. Safe `.lrtemplate` pure-lexical Lua table parser (strictly NO eval/exec)
# ---------------------------------------------------------------------------

MAX_LUA_BYTES = 2_000_000
MAX_LUA_TOKENS = 120_000
MAX_LUA_DEPTH = 32

_LUA_FORBIDDEN_KEYWORDS = frozenset(
    {
        "function",
        "return",
        "local",
        "for",
        "while",
        "repeat",
        "until",
        "if",
        "then",
        "else",
        "elseif",
        "end",
        "do",
        "goto",
        "require",
        "load",
        "loadstring",
        "dofile",
        "loadfile",
    }
)


@dataclass(frozen=True, slots=True)
class _LuaToken:
    kind: str  # IDENT, NUMBER, STRING, BOOL, NIL, SYMBOL, EOF
    value: Any
    pos: int


def _tokenize_lua_table(text: str) -> list[_LuaToken]:
    tokens: list[_LuaToken] = []
    n = len(text)
    i = 0

    while i < n:
        if len(tokens) > MAX_LUA_TOKENS:
            raise ValueError(".lrtemplate 文件结构过于庞大，超出安全解析上限。")
        ch = text[i]

        # Whitespace
        if ch.isspace():
            i += 1
            continue

        # Comments: --[[ ... ]] or -- ...
        if ch == "-" and i + 1 < n and text[i + 1] == "-":
            if text.startswith("--[[", i):
                end = text.find("]]", i + 4)
                if end == -1:
                    raise ValueError(".lrtemplate 多行注释未闭合。")
                i = end + 2
            else:
                newline = text.find("\n", i + 2)
                i = n if newline == -1 else newline + 1
            continue

        # Quoted strings
        if ch in {'"', "'"}:
            quote = ch
            start = i
            i += 1
            chars: list[str] = []
            while i < n and text[i] != quote:
                c = text[i]
                if c == "\\":
                    i += 1
                    if i >= n:
                        raise ValueError(".lrtemplate 字符串转义未闭合。")
                    esc = text[i]
                    esc_map = {
                        "n": "\n",
                        "r": "\r",
                        "t": "\t",
                        "\\": "\\",
                        '"': '"',
                        "'": "'",
                    }
                    if esc in esc_map:
                        chars.append(esc_map[esc])
                        i += 1
                    elif esc.isdigit():
                        # Lua decimal escape \ddd (up to 3 digits)
                        j = i
                        while j < min(i + 3, n) and text[j].isdigit():
                            j += 1
                        code = int(text[i:j])
                        chars.append(chr(code % 256))
                        i = j
                    else:
                        chars.append(esc)
                        i += 1
                else:
                    chars.append(c)
                    i += 1
            if i >= n or text[i] != quote:
                raise ValueError(".lrtemplate 字符串引号未闭合。")
            i += 1
            tokens.append(_LuaToken("STRING", "".join(chars), start))
            continue

        # Numbers (including signed numbers like -0.5 or +12)
        if ch.isdigit() or (
            ch in {"+", "-"}
            and i + 1 < n
            and (text[i + 1].isdigit() or (text[i + 1] == "." and i + 2 < n and text[i + 2].isdigit()))
        ) or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            start = i
            m = re.match(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text[i:])
            if not m:
                raise ValueError(f".lrtemplate 第 {i} 字节处数字格式无效。")
            raw_num = m.group(0)
            i += len(raw_num)
            num_val = float(raw_num) if ("." in raw_num or "e" in raw_num or "E" in raw_num) else int(raw_num)
            tokens.append(_LuaToken("NUMBER", num_val, start))
            continue

        # Symbols
        if ch in {"{", "}", "[", "]", "=", ",", ";"}:
            tokens.append(_LuaToken("SYMBOL", ch, i))
            i += 1
            continue

        # Reject parentheses / member access / method call operators immediately for safety
        if ch in {"(", ")", ".", ":"}:
            raise ValueError("出于安全防护，.lrtemplate 仅接受静态预设数据表，已拒绝包含函数调用或属性访问的脚本代码。")

        # Identifiers / keywords
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            ident = text[start:i]
            if ident in _LUA_FORBIDDEN_KEYWORDS:
                raise ValueError(
                    f"出于安全防护，.lrtemplate 仅接受静态预设数据表，已拒绝可执行关键字 '{ident}'。"
                )
            if ident == "true":
                tokens.append(_LuaToken("BOOL", True, start))
            elif ident == "false":
                tokens.append(_LuaToken("BOOL", False, start))
            elif ident == "nil":
                tokens.append(_LuaToken("NIL", None, start))
            else:
                tokens.append(_LuaToken("IDENT", ident, start))
            continue

        raise ValueError(f".lrtemplate 包含不受支持的字符 '{ch}'（位置 {i}）。")

    tokens.append(_LuaToken("EOF", None, n))
    return tokens


class _LuaTableParser:
    def __init__(self, tokens: list[_LuaToken]) -> None:
        self._tokens = tokens
        self._idx = 0

    def _peek(self, offset: int = 0) -> _LuaToken:
        pos = min(self._idx + offset, len(self._tokens) - 1)
        return self._tokens[pos]

    def _next(self) -> _LuaToken:
        tok = self._tokens[self._idx]
        if self._idx < len(self._tokens) - 1:
            self._idx += 1
        return tok

    def _expect_symbol(self, sym: str) -> None:
        tok = self._next()
        if tok.kind != "SYMBOL" or tok.value != sym:
            raise ValueError(f".lrtemplate 语法错误：期望 '{sym}'，实际为 '{tok.value}'。")

    def parse_root(self) -> dict[str, Any]:
        # Standard format: `s = { ... }` (optionally `z = ...` or direct `{ ... }`)
        if self._peek().kind == "IDENT" and self._peek(1).kind == "SYMBOL" and self._peek(1).value == "=":
            self._next()  # variable name (usually 's')
            self._next()  # '='
            val = self._parse_table(depth=1)
        elif self._peek().kind == "SYMBOL" and self._peek().value == "{":
            val = self._parse_table(depth=1)
        else:
            raise ValueError(".lrtemplate 根节点格式无效，期望 `s = { ... }`。")

        if self._peek().kind == "SYMBOL" and self._peek().value == ";":
            self._next()
        if self._peek().kind != "EOF":
            raise ValueError(".lrtemplate 末尾存在多余脚本内容，出于安全已拒绝解析。")
        if not isinstance(val, dict):
            raise ValueError(".lrtemplate 根节点必须是键值表。")
        return val

    def _parse_value(self, depth: int) -> Any:
        tok = self._peek()
        if tok.kind == "SYMBOL" and tok.value == "{":
            return self._parse_table(depth + 1)
        if tok.kind in {"STRING", "NUMBER", "BOOL", "NIL"}:
            return self._next().value
        raise ValueError(f".lrtemplate 包含不受支持的非常量值 '{tok.value}'。")

    def _parse_table(self, depth: int) -> dict[str, Any] | list[Any]:
        if depth > MAX_LUA_DEPTH:
            raise ValueError(".lrtemplate 嵌套层级过深，已拒绝解析。")
        self._expect_symbol("{")
        mapping: dict[Any, Any] = {}
        array: list[Any] = []
        has_named_keys = False

        while not (self._peek().kind == "SYMBOL" and self._peek().value == "}"):
            if self._peek().kind == "EOF":
                raise ValueError(".lrtemplate 数据表缺少闭合括号 '}'。")

            # Case 1: [key] = value
            if self._peek().kind == "SYMBOL" and self._peek().value == "[":
                has_named_keys = True
                self._next()
                key = self._parse_value(depth + 1)
                self._expect_symbol("]")
                self._expect_symbol("=")
                mapping[key] = self._parse_value(depth + 1)
            # Case 2: ident = value
            elif (
                self._peek().kind == "IDENT"
                and self._peek(1).kind == "SYMBOL"
                and self._peek(1).value == "="
            ):
                has_named_keys = True
                key_tok = self._next()
                self._next()  # '='
                mapping[str(key_tok.value)] = self._parse_value(depth + 1)
            # Case 3: positional array value
            else:
                array.append(self._parse_value(depth + 1))

            if self._peek().kind == "SYMBOL" and self._peek().value in {",", ";"}:
                self._next()

        self._expect_symbol("}")
        if has_named_keys:
            for idx, item in enumerate(array, start=1):
                mapping.setdefault(idx, item)
            return {str(k): v for k, v in mapping.items()}
        return array


def _extract_lrtemplate_curve(raw: Any) -> list[tuple[float, float]] | None:
    """Convert Lightroom `.lrtemplate` curve arrays (flat `[x0, y0, x1, y1, ...]` or pairs)."""
    if not isinstance(raw, list) or len(raw) < 4:
        return None
    # Flat numeric array `[0, 0, 64, 72, 255, 255]`
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
        if len(raw) % 2 != 0:
            return None
        pts: list[tuple[float, float]] = []
        for idx in range(0, len(raw), 2):
            pts.append((clamp(float(raw[idx]), 0.0, 255.0), clamp(float(raw[idx + 1]), 0.0, 255.0)))
        return pts if len(pts) >= 2 else None
    # Nested pairs `[[0, 0], [255, 255]]`
    pts_nested: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, list) and len(item) == 2:
            x = _as_float(item[0])
            y = _as_float(item[1])
            if x is not None and y is not None:
                pts_nested.append((clamp(x, 0.0, 255.0), clamp(y, 0.0, 255.0)))
    return pts_nested if len(pts_nested) >= 2 else None


def parse_lrtemplate_bytes(
    data: bytes | str,
    *,
    filename: str | None = None,
) -> ImportedPresetCandidate:
    """Safely parse a classic Lightroom `.lrtemplate` preset using a zero-eval Lua lexer."""
    if isinstance(data, bytes):
        if len(data) > MAX_LUA_BYTES:
            raise ValueError(".lrtemplate 文件超过 2 MB 安全限制。")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
    else:
        if len(data.encode("utf-8")) > MAX_LUA_BYTES:
            raise ValueError(".lrtemplate 文件超过 2 MB 安全限制。")
        text = data.lstrip("\ufeff")

    if not text.strip():
        raise ValueError(".lrtemplate 文件内容为空。")

    tokens = _tokenize_lua_table(text)
    root = _LuaTableParser(tokens).parse_root()

    # Locate the settings dictionary: standard is `s.value.settings`
    settings: dict[str, Any] | None = None
    value_node = root.get("value")
    if isinstance(value_node, dict) and isinstance(value_node.get("settings"), dict):
        settings = value_node["settings"]
    elif isinstance(root.get("settings"), dict):
        settings = root["settings"]
    elif isinstance(value_node, dict):
        settings = value_node
    else:
        settings = root

    scalars: dict[str, Any] = {}
    curves: dict[str, list[tuple[float, float]]] = {}
    extra_skipped: list[tuple[str, str]] = []

    curve_keys = {
        "ToneCurvePV2012",
        "ToneCurve",
        "ToneCurvePV2012Red",
        "ToneCurvePV2012Green",
        "ToneCurvePV2012Blue",
    }

    for key, val in settings.items():
        if key in curve_keys:
            pts = _extract_lrtemplate_curve(val)
            if pts:
                curves[key] = pts
        elif key in _KNOWN_UNSUPPORTED_LR_KEYS:
            if val not in (False, 0, None, "", [], {}):
                extra_skipped.append((key, _KNOWN_UNSUPPORTED_LR_KEYS[key]))
        elif isinstance(val, (int, float, str, bool)):
            scalars[key] = val

    raw_title = root.get("title") or root.get("internalName")
    resolved_name = clean_preset_name(
        str(raw_title) if isinstance(raw_title, str) else None,
        filename,
        "Lightroom 经典预设",
    )
    resolved_category = "Lightroom 经典导入"

    return map_lightroom_settings(
        scalars,
        curves,
        name=resolved_name,
        category=resolved_category,
        origin_source="lightroom_lrtemplate",
        detected_format="lightroom_lrtemplate",
        filename=filename,
        extra_skipped=extra_skipped,
    )


# ---------------------------------------------------------------------------
# 4. Lightroom Mobile `.dng` fast embedded XMP extractor (IFD0 Tag 700 / packet)
# ---------------------------------------------------------------------------

MAX_DNG_BYTES = 64_000_000
_XMP_TAG_ID = 700  # TIFF/EP XMLPacket tag (0x02BC)
_XMP_START_MARKERS = (b"<x:xmpmeta", b"<xmpmeta")
_XMP_END_MARKERS = (b"</x:xmpmeta>", b"</xmpmeta>")


def _extract_xmp_from_tiff_ifd0(data: bytes) -> bytes | None:
    """Read TIFF/DNG IFD0 Tag 700 (XMLPacket) directly without decoding RAW pixels."""
    if len(data) < 16:
        return None
    byte_order = data[:2]
    if byte_order == b"II":
        endian = "<"
    elif byte_order == b"MM":
        endian = ">"
    else:
        return None

    magic = struct.unpack_from(f"{endian}H", data, 2)[0]
    if magic == 42:
        # Classic TIFF / DNG
        ifd_offset = struct.unpack_from(f"{endian}I", data, 4)[0]
        if ifd_offset < 8 or ifd_offset + 2 > len(data):
            return None
        num_entries = struct.unpack_from(f"{endian}H", data, ifd_offset)[0]
        if num_entries > 4096:
            return None
        entry_base = ifd_offset + 2
        for idx in range(num_entries):
            pos = entry_base + idx * 12
            if pos + 12 > len(data):
                break
            tag, field_type, count, val_or_offset = struct.unpack_from(f"{endian}HHII", data, pos)
            if tag == _XMP_TAG_ID:
                if count == 0 or count > 4_000_000:
                    return None
                if count <= 4:
                    raw_val = data[pos + 8 : pos + 8 + count]
                else:
                    if val_or_offset + count > len(data):
                        return None
                    raw_val = data[val_or_offset : val_or_offset + count]
                return raw_val.rstrip(b"\x00")
    elif magic == 43:
        # BigTIFF
        offset_size, zero = struct.unpack_from(f"{endian}HH", data, 4)
        if offset_size != 8 or zero != 0:
            return None
        ifd_offset = struct.unpack_from(f"{endian}Q", data, 8)[0]
        if ifd_offset < 16 or ifd_offset + 8 > len(data):
            return None
        num_entries = struct.unpack_from(f"{endian}Q", data, ifd_offset)[0]
        if num_entries > 4096:
            return None
        entry_base = ifd_offset + 8
        for idx in range(num_entries):
            pos = entry_base + idx * 20
            if pos + 20 > len(data):
                break
            tag, _field_type, count, val_or_offset = struct.unpack_from(f"{endian}HHQQ", data, pos)
            if tag == _XMP_TAG_ID:
                if count == 0 or count > 4_000_000:
                    return None
                if count <= 8:
                    return data[pos + 12 : pos + 12 + count].rstrip(b"\x00")
                if val_or_offset + count > len(data):
                    return None
                return data[val_or_offset : val_or_offset + count].rstrip(b"\x00")
    return None


def _scan_xmp_packet(data: bytes) -> bytes | None:
    """Fallback byte scan for `<x:xmpmeta>...</x:xmpmeta>` in DNG files."""
    for start_marker, end_marker in zip(_XMP_START_MARKERS, _XMP_END_MARKERS, strict=True):
        start = data.find(start_marker)
        if start == -1:
            continue
        end = data.find(end_marker, start)
        if end == -1:
            continue
        packet = data[start : end + len(end_marker)]
        if 0 < len(packet) <= 4_000_000:
            return packet
    return None


def parse_dng_bytes(
    data: bytes,
    *,
    filename: str | None = None,
) -> ImportedPresetCandidate:
    """Extract embedded XMP preset from a Lightroom Mobile `.dng` file in milliseconds."""
    if not data:
        raise ValueError("DNG 文件为空。")
    if len(data) > MAX_DNG_BYTES:
        raise ValueError("DNG 文件超过 64 MB 安全限制。")

    xmp_bytes = _extract_xmp_from_tiff_ifd0(data)
    if xmp_bytes is None:
        xmp_bytes = _scan_xmp_packet(data)
    if xmp_bytes is None:
        raise ValueError("未在该 DNG 文件中找到内嵌的 Lightroom XMP 调色元数据（Tag 700 / xmpmeta）。")

    return parse_xmp_bytes(
        xmp_bytes,
        filename=filename,
        origin_source="lightroom_dng",
        detected_format="lightroom_dng",
    )
