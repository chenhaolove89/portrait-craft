"""Photoshop curve preset importers: binary `.acv` (anchor curves) and `.amp` (256-entry LUT)."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from portrait_craft.core.preset_v2 import (
    PresetKind,
    PresetOrigin,
    PresetPayload,
    PresetV2CreateRequest,
)
from portrait_craft.importers._utils import (
    clamp,
    clean_preset_name,
    is_identity_curve,
    resample_curve_pchip,
    round4,
    safe_source_filename,
    utc_now_iso,
)
from portrait_craft.importers.types import (
    ImportedPresetCandidate,
    ImportFieldDiagnostic,
)

MAX_CURVE_BYTES = 1_000_000
_CHANNEL_TARGETS: tuple[tuple[str, str], ...] = (
    ("Composite", "curve"),
    ("Red", "curve_red"),
    ("Green", "curve_green"),
    ("Blue", "curve_blue"),
)


def parse_acv_bytes(
    data: bytes,
    *,
    filename: str | None = None,
    preferred_kind: PresetKind = "scene",
) -> ImportedPresetCandidate:
    """Parse Adobe Photoshop `.acv` binary curves using PCHIP monotone cubic resampling."""
    if not data:
        raise ValueError("Photoshop .acv 文件为空。")
    if len(data) > MAX_CURVE_BYTES:
        raise ValueError("Photoshop .acv 文件超出 1 MB 安全限制。")
    if len(data) < 4:
        raise ValueError("Photoshop .acv 文件头不完整，无法解析。")

    version, curve_count = struct.unpack_from(">HH", data, 0)
    if version not in {1, 4}:
        raise ValueError(f"不支持的 Photoshop .acv 版本号：{version}（仅支持标准版本 1 或 4）。")
    if not (1 <= curve_count <= 19):
        raise ValueError(f"Photoshop .acv 曲线通道数异常：{curve_count}。")

    offset = 4
    raw_curves: list[list[tuple[float, float]]] = []
    for curve_idx in range(curve_count):
        if offset + 2 > len(data):
            raise ValueError(f"Photoshop .acv 第 {curve_idx + 1} 条曲线数据被截断。")
        (point_count,) = struct.unpack_from(">H", data, offset)
        offset += 2
        if not (2 <= point_count <= 256):
            raise ValueError(f"Photoshop .acv 第 {curve_idx + 1} 条曲线锚点数异常：{point_count}。")
        if offset + point_count * 4 > len(data):
            raise ValueError(f"Photoshop .acv 第 {curve_idx + 1} 条曲线锚点数据不完整。")
        points: list[tuple[float, float]] = []
        for _ in range(point_count):
            # Adobe Photoshop .acv spec: each pair is (output_y, input_x) as big-endian uint16
            out_y, in_x = struct.unpack_from(">HH", data, offset)
            offset += 4
            if out_y > 255 or in_x > 255:
                raise ValueError("Photoshop .acv 曲线锚点坐标超出 0–255 范围。")
            points.append((float(in_x), float(out_y)))
        raw_curves.append(points)

    diagnostics: list[ImportFieldDiagnostic] = []
    color: dict[str, Any] = {}

    for idx, (label, target_key) in enumerate(_CHANNEL_TARGETS):
        if idx >= len(raw_curves):
            break
        pts = raw_curves[idx]
        resampled = resample_curve_pchip(pts, domain_max=255.0)
        if not is_identity_curve(resampled):
            color[target_key] = list(resampled)
            if len(pts) > 5:
                diagnostics.append(
                    ImportFieldDiagnostic(
                        source_key=f"ACV.{label}({len(pts)}pts)",
                        target_field=f"color.{target_key}",
                        status="approximate",
                        note=f"原始 {len(pts)} 锚点曲线已通过 PCHIP 单调三次插值高保真重采样至 5 点白盒曲线",
                    )
                )
            else:
                diagnostics.append(
                    ImportFieldDiagnostic(
                        source_key=f"ACV.{label}",
                        target_field=f"color.{target_key}",
                        status="mapped",
                    )
                )

    if len(raw_curves) > 4:
        extra_non_id = any(
            not is_identity_curve(resample_curve_pchip(c, domain_max=255.0))
            for c in raw_curves[4:]
        )
        if extra_non_id:
            diagnostics.append(
                ImportFieldDiagnostic(
                    source_key="ACV.ExtraChannels",
                    target_field=None,
                    status="skipped",
                    note="第 5 及后续扩展通道（如 CMYK/Alpha）未映射到 RGB 曲线",
                )
            )

    if not color:
        raise ValueError("该 .acv 文件中的全部曲线均为默认直线，未包含有效调色变化。")

    kind: PresetKind = preferred_kind if preferred_kind in {"scene", "modifier"} else "scene"
    name = clean_preset_name(None, filename, "Photoshop 曲线预设")
    mapped_n = sum(1 for d in diagnostics if d.status == "mapped")
    approx_n = sum(1 for d in diagnostics if d.status == "approximate")
    note = f"已从 Photoshop .acv 转换 {len(color)} 条白盒曲线（PCHIP 重采样），套用后可自由微调"
    if approx_n:
        note = f"已映射 {mapped_n} 条 · PCHIP 重采样 {approx_n} 条高密度白盒曲线"

    request = PresetV2CreateRequest(
        kind=kind,
        name=name,
        category="Photoshop 曲线",
        tags=["Photoshop", "ACV", "曲线", "白盒调色"],
        description=note,
        origin=PresetOrigin(
            source="photoshop_acv",
            imported_at=utc_now_iso(),
            fidelity_note=note[:200],
            source_filename=safe_source_filename(filename),
        ),
        scopes=["scene.tone_color"],
        payload=PresetPayload(strengths={}, adjustments={"color": color}),
    )
    return ImportedPresetCandidate(
        request=request,
        detected_format="photoshop_acv",
        diagnostics=diagnostics,
    )


def _sample_amp_channel(table: bytes) -> tuple[tuple[float, float, float, float, float], float]:
    """Sample a 256-byte AMP channel table at 5 control points and estimate reconstruction error."""
    arr = np.frombuffer(table, dtype=np.uint8).astype(np.float64) / 255.0
    xs_256 = np.linspace(0.0, 1.0, 256)
    sample_xs = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    sampled = np.interp(sample_xs, xs_256, arr)
    curve = tuple(round4(clamp(float(v), 0.0, 1.0)) for v in sampled)
    # Estimate max deviation between 256-point LUT and 5-point PCHIP reconstruction
    reconstructed = np.interp(xs_256, sample_xs, sampled)
    max_err = float(np.max(np.abs(arr - reconstructed)))
    return (curve[0], curve[1], curve[2], curve[3], curve[4]), max_err


def parse_amp_bytes(
    data: bytes,
    *,
    filename: str | None = None,
    preferred_kind: PresetKind = "scene",
) -> ImportedPresetCandidate:
    """Parse Adobe Photoshop `.amp` arbitrary 256-byte-per-channel curve tables."""
    if not data:
        raise ValueError("Photoshop .amp 文件为空。")
    if len(data) > MAX_CURVE_BYTES:
        raise ValueError("Photoshop .amp 文件超出 1 MB 安全限制。")
    if len(data) < 256:
        raise ValueError("Photoshop .amp 文件长度不足 256 字节，不是有效的曲线表。")

    channel_count = len(data) // 256
    if channel_count == 3:
        # 768 bytes => R, G, B only
        channel_specs: list[tuple[str, str, bytes]] = [
            ("Red", "curve_red", data[0:256]),
            ("Green", "curve_green", data[256:512]),
            ("Blue", "curve_blue", data[512:768]),
        ]
    else:
        channel_specs = []
        for idx, (label, target_key) in enumerate(_CHANNEL_TARGETS):
            if idx >= channel_count:
                break
            channel_specs.append((label, target_key, data[idx * 256 : (idx + 1) * 256]))

    diagnostics: list[ImportFieldDiagnostic] = []
    warnings: list[str] = []
    color: dict[str, Any] = {}

    for label, target_key, chunk in channel_specs:
        curve, max_err = _sample_amp_channel(chunk)
        if is_identity_curve(curve) and max_err <= 0.01:
            continue
        color[target_key] = list(curve)
        if max_err > 0.04:
            diagnostics.append(
                ImportFieldDiagnostic(
                    source_key=f"AMP.{label}",
                    target_field=f"color.{target_key}",
                    status="approximate",
                    note=f"256 级查找表已重采样为 5 点白盒曲线（最大偏差 {max_err * 100:.1f}%）",
                )
            )
            warnings.append(f"{label} 通道曲线波动较复杂，已平滑映射至 5 点白盒曲线，可继续手动微调。")
        else:
            diagnostics.append(
                ImportFieldDiagnostic(
                    source_key=f"AMP.{label}",
                    target_field=f"color.{target_key}",
                    status="mapped",
                )
            )

    if not color:
        raise ValueError("该 .amp 文件未包含偏离恒等直线的有效调色曲线。")

    kind: PresetKind = preferred_kind if preferred_kind in {"scene", "modifier"} else "scene"
    name = clean_preset_name(None, filename, "Photoshop AMP 曲线")
    note = f"已从 Photoshop .amp 256 级映射表转换 {len(color)} 条白盒曲线"
    request = PresetV2CreateRequest(
        kind=kind,
        name=name,
        category="Photoshop 曲线",
        tags=["Photoshop", "AMP", "曲线", "白盒调色"],
        description=note,
        origin=PresetOrigin(
            source="photoshop_acv",
            imported_at=utc_now_iso(),
            fidelity_note=note[:200],
            source_filename=safe_source_filename(filename),
        ),
        scopes=["scene.tone_color"],
        payload=PresetPayload(strengths={}, adjustments={"color": color}),
    )
    return ImportedPresetCandidate(
        request=request,
        detected_format="photoshop_amp",
        diagnostics=diagnostics,
        warnings=warnings,
    )
