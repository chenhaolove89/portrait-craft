"""Commercial retouch parameter panel screenshot OCR & open JSON mapping engine."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.core.models import BODY_GEOMETRY_FIELDS, FACE_GEOMETRY_FIELDS
from portrait_craft.core.preset_v2 import (
    PORTRAIT_SCOPES,
    SCENE_SCOPES,
    PresetKind,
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

SoftwareProfile = Literal["pixcake", "meitu", "xingtu", "generic"]

_PARAM_MAP_PATH = Path(__file__).with_name("pixcake_param_map.json")
_PAIR_LINE_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9/_\s]{0,20}?)\s*[:：=\t ]+\s*([+-]?\d+(?:\.\d+)?)\s*%?"
)


class MappedParameterRow(BaseModel):
    """One verified mapping row rendered in the desktop review table."""

    model_config = ConfigDict(extra="forbid")

    source_label: str
    source_value: float
    target_domain: str
    target_field: str
    target_label: str
    scope: PresetScope
    mapped_value: float
    child_safe_clamped: bool = False
    note: str | None = None


class PanelParseResult(BaseModel):
    """Structured panel OCR / recipe text mapping response."""

    model_config = ConfigDict(extra="forbid")

    software: SoftwareProfile
    ocr_engine: str
    extracted_text: str
    mapped_rows: list[MappedParameterRow] = Field(default_factory=list)
    unmatched_items: list[dict[str, Any]] = Field(default_factory=list)
    detected_slider_bars: int = 0
    warnings: list[str] = Field(default_factory=list)
    draft_preset: PresetV2CreateRequest | None = None


@lru_cache(maxsize=1)
def load_param_map() -> dict[str, Any]:
    """Load the open plain-text commercial parameter mapping JSON."""
    return json.loads(_PARAM_MAP_PATH.read_text(encoding="utf-8"))


def _normalize_alias(text: str) -> str:
    return re.sub(r"[\s\-_/·:：]+", "", text.strip().casefold())


def _apply_nonlinear_map(
    raw_val: float,
    src_range: tuple[float, float],
    dst_range: tuple[float, float],
    gamma: float,
) -> float:
    s_min, s_max = src_range
    d_min, d_max = dst_range
    v = clamp(raw_val, s_min, s_max)
    if s_min < 0.0 < s_max and d_min < 0.0 < d_max:
        # Signed symmetric mapping preserving sign with gamma calibration
        if v >= 0.0:
            norm = v / s_max
            return round4(clamp((norm**gamma) * d_max, d_min, d_max))
        norm = abs(v) / abs(s_min)
        return round4(clamp(-(norm**gamma) * abs(d_min), d_min, d_max))
    span = max(1e-6, s_max - s_min)
    norm = clamp((v - s_min) / span, 0.0, 1.0)
    return round4(clamp(d_min + (norm**gamma) * (d_max - d_min), d_min, d_max))


def _run_local_ocr_if_available(image_bytes: bytes) -> tuple[str, str, int, list[str]]:
    """Run local offline OCR if installed, plus OpenCV horizontal slider-bar detection."""
    warnings: list[str] = []
    if len(image_bytes) > 20_000_000:
        raise ValueError("截图文件超过 20 MB 限制。")
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"无法解码截图文件：{exc}") from exc

    # Count horizontal UI slider tracks via lightweight OpenCV edge projection
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    row_density = np.mean(edges > 0, axis=1)
    bar_rows = int(np.sum(row_density > 0.12)) // max(1, int(rgb.shape[0] * 0.025))
    detected_bars = min(40, max(0, bar_rows))

    # 0) Primary built-in ONNX Runtime (CUDA / CPU) Apache-2.0 PP-OCRv4 Chinese+English engine
    try:
        from portrait_craft.migration.ppocr_onnx import get_native_ppocr_engine

        allow_dl = not bool(os.environ.get("PYTEST_CURRENT_TEST"))
        pp_engine = get_native_ppocr_engine()
        pp_out = pp_engine.recognize(rgb, allow_download=allow_dl)
        if pp_out is not None:
            pp_text, pp_spans = pp_out
            if pp_text.strip():
                return (
                    pp_text.strip(),
                    f"ppocr_v4_onnx({pp_engine.provider})",
                    max(detected_bars, len(pp_spans) // 2),
                    warnings,
                )
    except Exception as exc:
        warnings.append(f"内置 PP-OCRv4 ONNX 推理降级：{exc}")

    # 1) Secondary RapidOCR ONNX Runtime package if present
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        engine = RapidOCR()
        result, _ = engine(rgb)
        if result:
            lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
            return "\n".join(lines), "rapidocr_onnxruntime", detected_bars, warnings
    except ImportError:
        pass
    except Exception as exc:
        warnings.append(f"RapidOCR 本地推理异常，已降级：{exc}")

    # 2) Secondary optional local pytesseract if installed
    try:
        import pytesseract  # type: ignore[import-not-found]

        text = pytesseract.image_to_string(Image.fromarray(rgb), lang="chi_sim+eng")
        if text and text.strip():
            return text.strip(), "pytesseract", detected_bars, warnings
    except Exception:
        pass

    warnings.append(
        "当前轻量离线环境未内置中文 OCR 权重（可安装 rapidocr-onnxruntime 解锁全自动读图）；"
        "您可直接在下方核对框粘贴/微调「参数名 数值」清单（如：中性灰磨皮 45），系统将实时按像素蛋糕校准曲线转换。"
    )
    return "", "opencv_layout_assist", detected_bars, warnings


def _extract_raw_pairs_from_text(text: str) -> list[tuple[str, float]]:
    """Extract (label, number) pairs from single-line, multi-line, or OCR-fragmented text."""
    pairs: list[tuple[str, float]] = []
    lines = [ln.strip() for ln in text.replace("，", "\n").replace(";", "\n").splitlines() if ln.strip()]

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        matches = list(_PAIR_LINE_RE.finditer(line))
        if matches:
            for m in matches:
                lbl = m.group(1).strip()
                try:
                    val = float(m.group(2))
                except ValueError:
                    continue
                if lbl:
                    pairs.append((lbl, val))
            idx += 1
            continue

        # Handle OCR layout where label is on line N and numeric value is on line N+1
        if idx + 1 < len(lines):
            num_match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*%?", lines[idx + 1])
            if num_match and re.search(r"[\u4e00-\u9fffA-Za-z]", line):
                pairs.append((line.strip(":：= "), float(num_match.group(1))))
                idx += 2
                continue
        idx += 1
    return pairs


def parse_commercial_panel(
    *,
    screenshot_bytes: bytes | None = None,
    recipe_text: str | None = None,
    software: SoftwareProfile = "pixcake",
    child_safe: bool = False,
    preset_name: str = "像素蛋糕迁移预设",
) -> PanelParseResult:
    """Parse a commercial retouch parameter panel screenshot and/or text pairs via open map."""
    extracted_text = ""
    ocr_engine = "text_direct"
    detected_bars = 0
    warnings: list[str] = []

    if screenshot_bytes:
        ocr_text, ocr_engine, detected_bars, ocr_warnings = _run_local_ocr_if_available(screenshot_bytes)
        warnings.extend(ocr_warnings)
        extracted_text = ocr_text

    if recipe_text and recipe_text.strip():
        extracted_text = (extracted_text + "\n" + recipe_text.strip()).strip()
        if ocr_engine == "opencv_layout_assist":
            ocr_engine = "hybrid_text_and_panel"

    param_map = load_param_map()
    rules = param_map.get("rules", [])

    # Build normalized alias lookup filtered/prioritized by selected software profile
    alias_index: dict[str, dict[str, Any]] = {}
    for rule in rules:
        sw_list = rule.get("software", [])
        if software != "generic" and software not in sw_list and "generic" not in sw_list:
            continue
        for alias in rule.get("aliases", []):
            alias_index[_normalize_alias(alias)] = rule

    raw_pairs = _extract_raw_pairs_from_text(extracted_text) if extracted_text else []
    mapped_rows: list[MappedParameterRow] = []
    unmatched: list[dict[str, Any]] = []
    strengths: dict[str, float | bool | str] = {}
    color_adj: dict[str, float] = {}
    scopes_set: set[PresetScope] = set()
    face_geom_set = set(FACE_GEOMETRY_FIELDS)
    body_geom_set = set(BODY_GEOMETRY_FIELDS)

    for src_label, src_value in raw_pairs:
        norm_key = _normalize_alias(src_label)
        rule = alias_index.get(norm_key)
        if rule is None:
            # Fuzzy containment match (e.g. "面部中性灰磨皮" matches "中性灰磨皮")
            for alias_key, candidate_rule in alias_index.items():
                if len(alias_key) >= 2 and (alias_key in norm_key or norm_key in alias_key):
                    rule = candidate_rule
                    break
        if rule is None:
            unmatched.append({"source_label": src_label, "source_value": src_value})
            continue

        s_range = (float(rule["source_range"][0]), float(rule["source_range"][1]))
        d_range = (float(rule["target_range"][0]), float(rule["target_range"][1]))
        gamma = float(rule.get("gamma", 1.0))
        mapped_val = _apply_nonlinear_map(src_value, s_range, d_range, gamma)
        field_name = str(rule["target_field"])
        domain = str(rule["target_domain"])
        scope: PresetScope = rule["scope"]
        clamped_flag = False
        note: str | None = None

        # Enforce child-safe invariants strictly
        if child_safe and domain == "strengths":
            if field_name in face_geom_set or field_name in body_geom_set:
                mapped_val = 0.0
                clamped_flag = True
                note = "护童锁已自动禁用美型塑形参数"
            elif field_name == "skin_smoothing" and mapped_val > CHILD_SAFE_MAX_SKIN_SMOOTHING:
                mapped_val = CHILD_SAFE_MAX_SKIN_SMOOTHING
                clamped_flag = True
                note = f"护童锁已将磨皮上限钳制至 {CHILD_SAFE_MAX_SKIN_SMOOTHING}"
            elif field_name == "skin_whitening" and mapped_val > CHILD_SAFE_MAX_WHITENING:
                mapped_val = CHILD_SAFE_MAX_WHITENING
                clamped_flag = True
                note = f"护童锁已将美白上限钳制至 {CHILD_SAFE_MAX_WHITENING}"
            elif field_name == "fine_wrinkle_removal" and mapped_val > CHILD_SAFE_MAX_WRINKLE_SCULPT:
                mapped_val = CHILD_SAFE_MAX_WRINKLE_SCULPT
                clamped_flag = True
                note = f"护童锁已将细纹上限钳制至 {CHILD_SAFE_MAX_WRINKLE_SCULPT}"

        mapped_rows.append(
            MappedParameterRow(
                source_label=src_label,
                source_value=src_value,
                target_domain=domain,
                target_field=field_name,
                target_label=str(rule.get("target_label") or field_name),
                scope=scope,
                mapped_value=mapped_val,
                child_safe_clamped=clamped_flag,
                note=note,
            )
        )

        if domain == "strengths":
            if not (clamped_flag and (field_name in face_geom_set or field_name in body_geom_set)):
                strengths[field_name] = mapped_val
                scopes_set.add(scope)
                if field_name in face_geom_set and abs(mapped_val) > 1e-4:
                    strengths["allow_face_reshape"] = True
                    strengths["allow_liquify"] = False
                if field_name in body_geom_set and abs(mapped_val) > 1e-4:
                    strengths["allow_body_reshape"] = True
        elif domain == "adjustments.color":
            color_adj[field_name] = mapped_val
            scopes_set.add(scope)

    draft_preset: PresetV2CreateRequest | None = None
    if scopes_set:
        ordered_scopes = [s for s in (*PORTRAIT_SCOPES, *SCENE_SCOPES) if s in scopes_set]
        has_p = any(s in PORTRAIT_SCOPES for s in ordered_scopes)
        has_s = any(s in SCENE_SCOPES for s in ordered_scopes)
        kind: PresetKind = "combo" if (has_p and has_s) else ("scene" if has_s else "portrait")
        adjustments: dict[str, Any] = {"color": color_adj} if color_adj else {}
        if child_safe:
            strengths["allow_liquify"] = False
            strengths["allow_face_reshape"] = False
            strengths["allow_body_reshape"] = False
        draft_preset = PresetV2CreateRequest(
            kind=kind,
            name=preset_name.strip()[:60] or "像素蛋糕迁移预设",
            category="参数面板迁移",
            tags=["像素蛋糕迁移", "参数映射", "白盒可调"] + (["护童锁"] if child_safe else []),
            description=f"已通过开放校准映射表转换 {len(mapped_rows)} 项真实参数，套用后可自由微调。",
            origin=PresetOrigin(
                source="screenshot_ocr",
                imported_at=utc_now_iso(),
                fidelity_note=f"参数面板映射（{software} · 共 {len(mapped_rows)} 项真实滑块）",
            ),
            scopes=ordered_scopes,
            child_safe=child_safe,
            payload=PresetPayload(strengths=strengths, adjustments=adjustments),
        )

    return PanelParseResult(
        software=software,
        ocr_engine=ocr_engine,
        extracted_text=extracted_text,
        mapped_rows=mapped_rows,
        unmatched_items=unmatched,
        detected_slider_bars=detected_bars,
        warnings=warnings,
        draft_preset=draft_preset,
    )
