"""DaVinci Resolve `.drx` Still XML experimental white-box primary grade extractor."""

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
    round4,
    safe_parse_xml,
    safe_source_filename,
    utc_now_iso,
)
from portrait_craft.importers.types import (
    ImportedPresetCandidate,
    ImportFieldDiagnostic,
)

_DRX_CUBE_ADVICE = (
    "建议在 DaVinci Resolve 中右键该节点组选择「生成 LUT (33 Point Cube)」导出 .cube 再拖入，可获得 100% 精准还原。"
)

_COMPLEX_NODE_KEYWORDS = (
    "ofx",
    "powerwindow",
    "window",
    "qualifier",
    "hslkey",
    "tracker",
    "magicmask",
    "nodegraph_lut",
    "lutpath",
    "film_look_creator",
)


def _local_lower(tag: str) -> str:
    if "}" in tag:
        tag = tag.rsplit("}", 1)[1]
    if ":" in tag:
        tag = tag.rsplit(":", 1)[1]
    return tag.lower()


def _parse_floats(text: str | None) -> list[float]:
    if not text:
        return []
    out: list[float] = []
    for tok in re.split(r"[,;\s]+", text.strip()):
        if not tok:
            continue
        try:
            val = float(tok)
            if math.isfinite(val):
                out.append(val)
        except ValueError:
            continue
    return out


def _rgb_offset_to_wheel(
    r: float, g: float, b: float, *, neutral: float, scale: float
) -> tuple[dict[str, float] | None, float]:
    """Convert DaVinci RGB primary wheel offsets to (ColorWheelSettings, luma_delta)."""
    dr = r - neutral
    dg = g - neutral
    db = b - neutral
    avg = (dr + dg + db) / 3.0
    cr = dr - avg
    cg = dg - avg
    cb = db - avg

    # Project opponent chroma onto hue angle (0=Red, 120=Green, 240=Blue)
    x = cr - 0.5 * cg - 0.5 * cb
    y = (math.sqrt(3.0) / 2.0) * (cg - cb)
    chroma = math.hypot(x, y)
    if chroma < 1e-4 and abs(avg) < 1e-4:
        return None, 0.0

    hue_deg = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    sat_pct = round4(clamp(chroma * scale * 100.0, 0.0, 100.0))
    lum_pct = round4(clamp(avg * scale * 60.0, -100.0, 100.0))
    if sat_pct < 0.2 and abs(lum_pct) < 0.2:
        return None, avg
    return {"hue": round4(hue_deg), "saturation": sat_pct, "luminance": lum_pct}, avg


def _extract_primary_vector(
    params: dict[str, str],
    prefix: str,
    *,
    neutral: float,
) -> tuple[float, float, float, float] | None:
    """Read Lift/Gamma/Gain from either vector string or separate R/G/B/Y keys."""
    if prefix in params:
        nums = _parse_floats(params[prefix])
        if len(nums) >= 3:
            y = nums[3] if len(nums) >= 4 else neutral
            return (nums[0], nums[1], nums[2], y)

    r_vals = _parse_floats(params.get(f"{prefix}r") or params.get(f"{prefix}_r"))
    g_vals = _parse_floats(params.get(f"{prefix}g") or params.get(f"{prefix}_g"))
    b_vals = _parse_floats(params.get(f"{prefix}b") or params.get(f"{prefix}_b"))
    y_vals = _parse_floats(params.get(f"{prefix}y") or params.get(f"{prefix}_y"))
    if r_vals or g_vals or b_vals or y_vals:
        return (
            r_vals[0] if r_vals else neutral,
            g_vals[0] if g_vals else neutral,
            b_vals[0] if b_vals else neutral,
            y_vals[0] if y_vals else neutral,
        )
    return None


def parse_drx_bytes(
    data: bytes | str,
    *,
    filename: str | None = None,
) -> ImportedPresetCandidate:
    """Experimentally extract primary color controls from a DaVinci Resolve `.drx` Still XML."""
    root = safe_parse_xml(data)

    params: dict[str, str] = {}
    meta_name: str | None = (
        root.attrib.get("StillName")
        or root.attrib.get("stillName")
        or root.attrib.get("name")
        or root.attrib.get("Name")
        or root.attrib.get("Label")
    )
    complex_features: set[str] = set()
    corrector_nodes = 0

    for elem in root.iter():
        tag = _local_lower(elem.tag)
        if tag in {"corrector", "grade", "node"}:
            corrector_nodes += 1
        if tag in {"label", "stillname", "name", "title"} and elem.text and elem.text.strip() and not meta_name:
            meta_name = elem.text.strip()

        for attr_k, attr_v in elem.attrib.items():
            kl = _local_lower(attr_k)
            val = attr_v.strip()
            if not val:
                continue
            if any(kw in kl for kw in _COMPLEX_NODE_KEYWORDS):
                if val.lower() not in {"0", "false", "none", ""}:
                    complex_features.add(attr_k)
            elif kl not in params:
                params[kl] = val

        if any(kw in tag for kw in _COMPLEX_NODE_KEYWORDS) and (
            (elem.text and elem.text.strip()) or len(elem) > 0 or elem.attrib
        ):
            complex_features.add(elem.tag.rsplit("}", 1)[-1])

        if len(elem) == 0 and elem.text and elem.text.strip() and tag not in params:
            params[tag] = elem.text.strip()

    diagnostics: list[ImportFieldDiagnostic] = []
    warnings: list[str] = []
    color: dict[str, Any] = {}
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

    # --- Lift / Gamma / Gain -> 3-way color wheels + shadow/gamma/highlight ---
    lift = _extract_primary_vector(params, "lift", neutral=0.0)
    if lift is not None:
        wheel, avg = _rgb_offset_to_wheel(lift[0], lift[1], lift[2], neutral=0.0, scale=2.2)
        if wheel is not None:
            grading["shadows"] = wheel
            has_hsl_grading = True
            rec("Lift", "color_grading.shadows", "approximate", "DaVinci Lift 已近似映射到阴影色轮")
        luma_lift = avg + lift[3]
        if abs(luma_lift) > 1e-4:
            color["shadows"] = round4(clamp(luma_lift * 1.6, -1.0, 1.0))
            has_tone = True

    gamma_vec = _extract_primary_vector(params, "gamma", neutral=0.0)
    if gamma_vec is not None:
        # Handle both 0-centered delta and 1-centered multiplier styles
        neutral_g = 1.0 if all(0.5 <= v <= 1.8 for v in gamma_vec[:3]) and abs(sum(gamma_vec[:3]) / 3.0 - 1.0) < 0.65 else 0.0
        wheel, avg = _rgb_offset_to_wheel(gamma_vec[0], gamma_vec[1], gamma_vec[2], neutral=neutral_g, scale=2.0)
        if wheel is not None:
            grading["midtones"] = wheel
            has_hsl_grading = True
            rec("Gamma", "color_grading.midtones", "approximate", "DaVinci Gamma 已近似映射到中间调色轮")
        if abs(avg) > 1e-4:
            color["gamma"] = round4(clamp(1.0 + avg * 0.9, 0.5, 2.0))
            has_tone = True

    gain = _extract_primary_vector(params, "gain", neutral=1.0)
    if gain is not None:
        wheel, avg = _rgb_offset_to_wheel(gain[0], gain[1], gain[2], neutral=1.0, scale=1.8)
        if wheel is not None:
            grading["highlights"] = wheel
            has_hsl_grading = True
            rec("Gain", "color_grading.highlights", "approximate", "DaVinci Gain 已近似映射到高光色轮")
        if abs(avg) > 1e-4:
            color["highlights"] = round4(clamp(avg * 1.1, -1.0, 1.0))
            has_tone = True

    # --- Contrast / Pivot ---
    contrast_vals = _parse_floats(params.get("contrast"))
    if contrast_vals:
        c = contrast_vals[0]
        if abs(c - 1.0) > 1e-4:
            color["contrast"] = round4(clamp((c - 1.0) * 0.85, -1.0, 1.0))
            has_tone = True
            rec("Contrast", "color.contrast", "approximate", "DaVinci Contrast(1.0中性) 已折算为白盒对比度")

    pivot_vals = _parse_floats(params.get("pivot"))
    if pivot_vals and abs(pivot_vals[0] - 0.435) > 0.02:
        p = pivot_vals[0]
        mid_shift = clamp((0.435 - p) * 0.45, -0.2, 0.2)
        color["curve"] = [
            0.0,
            round4(clamp(0.25 + mid_shift * 0.6, 0.0, 1.0)),
            round4(clamp(0.5 + mid_shift, 0.0, 1.0)),
            round4(clamp(0.75 + mid_shift * 0.6, 0.0, 1.0)),
            1.0,
        ]
        has_tone = True
        rec("Pivot", "color.curve", "approximate", "DaVinci Pivot 中轴已近似映射到亮度曲线")

    # --- Saturation (DaVinci neutral = 50.0, range 0..100) ---
    sat_vals = _parse_floats(params.get("saturation") or params.get("sat"))
    if sat_vals:
        s = sat_vals[0]
        if abs(s - 50.0) > 0.2:
            color["saturation"] = round4(clamp((s - 50.0) / 50.0, -1.0, 1.0))
            has_tone = True
            rec("Saturation", "color.saturation", "mapped")

    # --- Temp / Tint ---
    temp_vals = _parse_floats(params.get("colortemp") or params.get("temp") or params.get("temperature"))
    if temp_vals and abs(temp_vals[0]) > 1e-4:
        t = temp_vals[0]
        norm_t = t / 1000.0 if abs(t) > 10.0 else t / 10.0
        color["temperature"] = round4(clamp(norm_t, -1.0, 1.0))
        has_tone = True
        rec("ColorTemp", "color.temperature", "approximate", "DaVinci 色温参数已近似折算为白盒色温")

    tint_vals = _parse_floats(params.get("tint") or params.get("colortint"))
    if tint_vals and abs(tint_vals[0]) > 1e-4:
        ti = tint_vals[0]
        norm_ti = ti / 50.0 if abs(ti) > 2.0 else ti
        color["tint"] = round4(clamp(norm_ti, -1.0, 1.0))
        has_tone = True
        rec("Tint", "color.tint", "approximate", "DaVinci 色调参数已近似折算为白盒色调")

    # --- Midtone Detail -> Clarity ---
    md_vals = _parse_floats(params.get("midtonedetail") or params.get("md"))
    if md_vals and abs(md_vals[0]) > 1e-4:
        detail["clarity"] = round4(clamp(md_vals[0] / 100.0, -1.0, 1.0))
        has_detail_effects = True
        rec("MidtoneDetail", "detail.clarity", "approximate", "DaVinci 中间调细节已近似映射到清晰度")

    # --- Complex node / OFX detection ---
    for feat in sorted(complex_features):
        rec(feat, None, "skipped", f"达芬奇专属节点/效果 ({feat}) 无法直接白盒解析。{_DRX_CUBE_ADVICE}")
    if complex_features or corrector_nodes > 1:
        warnings.append(
            "该 .drx 包含多节点或 OFX/限定器/外部 LUT，白盒仅提取主调基础色彩。" + _DRX_CUBE_ADVICE
        )
    else:
        warnings.append(
            "DaVinci .drx 为实验性白盒提取，色彩科学略有差异；若追求 100% 像素级一致，" + _DRX_CUBE_ADVICE
        )

    if not any(d.status in {"mapped", "approximate"} for d in diagnostics):
        raise ValueError(
            "未在该 .drx 文件中识别到可解析的基础主调参数（Lift/Gamma/Gain/Contrast/Saturation）。"
            + _DRX_CUBE_ADVICE
        )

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

    name = clean_preset_name(meta_name, filename, "DaVinci 主调预设")
    approx_n = sum(1 for d in diagnostics if d.status == "approximate")
    mapped_n = sum(1 for d in diagnostics if d.status == "mapped")
    skip_n = sum(1 for d in diagnostics if d.status == "skipped")
    fidelity_note = (
        f"实验性提取：映射 {mapped_n} 项 · 近似 {approx_n} 项"
        + (f" · 跳过 {skip_n} 项复杂节点" if skip_n else "")
    )

    request = PresetV2CreateRequest(
        kind="scene",
        name=name,
        category="DaVinci 导入 (实验性)",
        tags=["DaVinci", "DRX", "白盒调色"],
        description=f"从 DaVinci Resolve .drx 提取主调白盒参数，{fidelity_note}。",
        origin=PresetOrigin(
            source="davinci_drx",
            imported_at=utc_now_iso(),
            fidelity_note=fidelity_note[:200],
            source_filename=safe_source_filename(filename),
        ),
        scopes=scopes,
        payload=PresetPayload(strengths={}, adjustments=adjustments),
    )
    return ImportedPresetCandidate(
        request=request,
        detected_format="davinci_drx",
        diagnostics=diagnostics,
        warnings=warnings,
    )
