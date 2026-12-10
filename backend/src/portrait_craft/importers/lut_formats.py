"""Commercial 3D LUT format importers: `.cube` (3D & 1D+3D), Autodesk `.3dl`, and Adobe `.look`."""

from __future__ import annotations

import math
import re

import numpy as np

from portrait_craft.core.luts import (
    MAX_CUBE_CHARACTERS,
    CubeLUT,
    apply_lut_float,
    parse_cube,
    serialize_cube,
)
from portrait_craft.core.preset_v2 import (
    PresetOrigin,
    PresetPayload,
    PresetV2CreateRequest,
)
from portrait_craft.importers._utils import (
    clean_preset_name,
    safe_parse_xml,
    safe_source_filename,
    utc_now_iso,
)
from portrait_craft.importers.types import (
    ImportedPresetCandidate,
    ImportFieldDiagnostic,
)

_HEX_ONLY_RE = re.compile(r"^[0-9a-fA-F]+$")


def _local_tag_lower(tag: str) -> str:
    if "}" in tag:
        tag = tag.rsplit("}", 1)[1]
    if ":" in tag:
        tag = tag.rsplit(":", 1)[1]
    return tag.lower()


def _infer_3dl_divisor(max_val: float) -> float:
    """Infer standard Autodesk/Lustre/DaVinci integer bit-depth scale."""
    if max_val <= 1.0:
        return 1.0
    if max_val <= 255.0:
        return 255.0
    if max_val <= 1023.0:
        return 1023.0
    if max_val <= 4095.0:
        return 4095.0
    if max_val <= 16383.0:
        return 16383.0
    if max_val <= 65535.0:
        return 65535.0
    return max_val


def _resample_nonuniform_3d_table(
    table_bgr: np.ndarray,
    shaper_norm: np.ndarray,
) -> np.ndarray:
    """Re-sample a 3D LUT whose input axes follow a non-uniform shaper onto uniform [0, 1]."""
    size = table_bgr.shape[0]
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # Map each uniform [0, 1] coordinate to fractional index position in [0, 1] along shaper
    shaper_idx_norm = np.interp(
        axis,
        shaper_norm,
        np.linspace(0.0, 1.0, size, dtype=np.float64),
    ).astype(np.float32)
    b_grid, g_grid, r_grid = np.meshgrid(
        shaper_idx_norm, shaper_idx_norm, shaper_idx_norm, indexing="ij"
    )
    coords = np.stack([r_grid, g_grid, b_grid], axis=-1).reshape(size, size * size, 3)
    src_lut = CubeLUT(size=size, table=table_bgr.astype(np.float32))
    baked = apply_lut_float(coords, src_lut, strength=1.0).reshape(size, size, size, 3)
    return np.ascontiguousarray(baked, dtype=np.float32)


def parse_3dl_text(content: str) -> CubeLUT:
    """Parse Autodesk / Lustre / DaVinci `.3dl` into a red-fastest CubeLUT."""
    if len(content) > MAX_CUBE_CHARACTERS:
        raise ValueError(".3dl 文件超过 8 MB 安全限制。")

    title: str | None = None
    numeric_lines: list[tuple[int, list[float]]] = []

    for lineno, raw_line in enumerate(content.lstrip("\ufeff").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            comment = stripped.lstrip("#").strip()
            if comment.lower().startswith("title:") and not title:
                title = comment.split(":", 1)[1].strip().strip('"')[:100] or None
            continue

        line = stripped.partition("#")[0].strip()
        if not line:
            continue

        # Some Flame/Lustre files start with a `Mesh <inBits> <outBits>` header
        if line.lower().startswith("mesh "):
            continue

        tokens = line.split()
        try:
            vals = [float(tok) for tok in tokens]
        except ValueError as exc:
            raise ValueError(f".3dl 第 {lineno} 行包含非数字内容。") from exc
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f".3dl 第 {lineno} 行包含非有限数值。")
        numeric_lines.append((lineno, vals))

    if not numeric_lines:
        raise ValueError(".3dl 文件不包含有效的 3D LUT 数据行。")

    shaper: list[float] | None = None
    data_start_idx = 0
    first_lineno, first_vals = numeric_lines[0]
    remaining_count = len(numeric_lines) - 1

    # Detect 1D shaper header line: either >3 entries, or strictly increasing N entries where remaining == N^3
    is_strictly_increasing = len(first_vals) >= 2 and all(
        first_vals[i + 1] > first_vals[i] for i in range(len(first_vals) - 1)
    )
    if len(first_vals) > 3:
        if not is_strictly_increasing:
            raise ValueError(f".3dl 第 {first_lineno} 行 shaper 网格必须严格递增。")
        shaper = first_vals
        data_start_idx = 1
    elif is_strictly_increasing and remaining_count == len(first_vals) ** 3:
        shaper = first_vals
        data_start_idx = 1

    triplets: list[tuple[float, float, float]] = []
    for lineno, vals in numeric_lines[data_start_idx:]:
        if len(vals) != 3:
            raise ValueError(f".3dl 第 {lineno} 行格式不受支持（期望 3 个 RGB 数值）。")
        triplets.append((vals[0], vals[1], vals[2]))

    if not triplets:
        raise ValueError(".3dl 文件不包含有效的 3D LUT 数据行。")

    if shaper is not None:
        size = len(shaper)
        if len(triplets) != size**3:
            raise ValueError(
                f".3dl shaper 维度为 {size}，期望 {size**3} 条数据，实际为 {len(triplets)} 条。"
            )
    else:
        size = round(len(triplets) ** (1.0 / 3.0))
        if size**3 != len(triplets):
            raise ValueError(f".3dl 数据行数 {len(triplets)} 不是有效的立方数（N³）。")

    if not (2 <= size <= 64):
        raise ValueError(f".3dl 仅支持 2 至 64 阶 3D LUT，当前为 {size}。")

    arr = np.asarray(triplets, dtype=np.float32)
    max_val = float(np.max(arr))
    divisor = _infer_3dl_divisor(max_val)
    normalized = np.clip(arr / divisor, 0.0, 1.0)

    # Autodesk .3dl stores Blue fastest: index [r, g, b, c].
    # Portrait Craft CubeLUT stores Red fastest: index [b, g, r, c].
    table_rgb = normalized.reshape(size, size, size, 3)
    table_bgr = np.ascontiguousarray(table_rgb.transpose(2, 1, 0, 3), dtype=np.float32)

    if shaper is not None:
        s_arr = np.asarray(shaper, dtype=np.float64)
        s_norm = (s_arr - s_arr[0]) / (s_arr[-1] - s_arr[0])
        uniform = np.linspace(0.0, 1.0, size, dtype=np.float64)
        if float(np.max(np.abs(s_norm - uniform))) > 1e-3:
            table_bgr = _resample_nonuniform_3d_table(table_bgr, s_norm)

    table_bgr.setflags(write=False)
    return CubeLUT(size=size, table=table_bgr, title=title)


def parse_look_bytes(data: bytes | str) -> CubeLUT:
    """Parse Adobe SpeedGrade / Premiere / Photoshop `.look` XML 3D LUT safely."""
    root = safe_parse_xml(data, max_bytes=MAX_CUBE_CHARACTERS)

    title: str | None = None
    size: int | None = None
    raw_data_text: str | None = None
    in_min = (0.0, 0.0, 0.0)
    in_max = (1.0, 1.0, 1.0)

    for elem in root.iter():
        tag = _local_tag_lower(elem.tag)
        if tag in {"title", "name", "description"} and elem.text and elem.text.strip() and not title:
            title = elem.text.strip().strip('"')[:100]
        elif tag == "lut":
            for child in elem:
                ctag = _local_tag_lower(child.tag)
                ctext = (child.text or "").strip().strip('"')
                if ctag == "size" and ctext:
                    try:
                        size = int(ctext)
                    except ValueError as exc:
                        raise ValueError(f".look 文件中 LUT size 无效：{ctext}") from exc
                elif ctag == "data" and ctext:
                    raw_data_text = ctext
                elif ctag == "inputrange" and ctext:
                    parts = ctext.split()
                    if len(parts) == 2:
                        lo, hi = float(parts[0]), float(parts[1])
                        in_min, in_max = (lo, lo, lo), (hi, hi, hi)
                    elif len(parts) == 6:
                        nums = [float(p) for p in parts]
                        in_min = (nums[0], nums[1], nums[2])
                        in_max = (nums[3], nums[4], nums[5])

    if size is None or not raw_data_text:
        raise ValueError(".look 文件中缺少 <LUT><size> 或 <data> 节点。")
    if not (2 <= size <= 64):
        raise ValueError(f".look 仅支持 2 至 64 阶 3D LUT，当前为 {size}。")
    if any(hi <= lo for lo, hi in zip(in_min, in_max, strict=True)):
        raise ValueError(".look 输入域上下限无效。")

    expected_floats = size**3 * 3
    compact = "".join(raw_data_text.split())

    # Adobe SpeedGrade / Iridas `.look` encodes <data> as IEEE-754 little-endian float32 hex
    if len(compact) == expected_floats * 8 and _HEX_ONLY_RE.fullmatch(compact):
        raw_bytes = bytes.fromhex(compact)
        arr = np.frombuffer(raw_bytes, dtype="<f4").copy()
    else:
        tokens = raw_data_text.split()
        if len(tokens) != expected_floats:
            raise ValueError(
                f".look LUT 数据量不匹配：期望 {expected_floats} 个浮点（或 {expected_floats * 8} 位十六进制），"
                f"实际解析到 {len(tokens)} 项。"
            )
        try:
            arr = np.asarray([float(tok) for tok in tokens], dtype=np.float32)
        except ValueError as exc:
            raise ValueError(".look LUT 数据包含非数字项。") from exc

    if not np.all(np.isfinite(arr)):
        raise ValueError(".look LUT 数据包含 NaN 或无穷值。")

    table = np.clip(arr.reshape(size, size, size, 3), 0.0, 1.0)
    table = np.ascontiguousarray(table, dtype=np.float32)
    table.setflags(write=False)
    return CubeLUT(size=size, table=table, domain_min=in_min, domain_max=in_max, title=title)


def _wrap_lut_candidate(
    lut: CubeLUT,
    *,
    detected_format: str,
    format_label: str,
    filename: str | None,
    extra_note: str | None = None,
) -> ImportedPresetCandidate:
    """Wrap any normalized CubeLUT into a first-class `scene` PresetV2 candidate."""
    normalized_cube = serialize_cube(lut)
    name = clean_preset_name(lut.title, filename, f"{format_label} LUT 调色")
    diag_note = (
        extra_note
        or f"已转换为标准 {lut.size}³ 3D LUT 并封装为场景预设（支持槽位强度缩放与右侧白盒滑块叠加微调）"
    )
    diagnostics = [
        ImportFieldDiagnostic(
            source_key=f"{format_label}({lut.size}³)",
            target_field="lut",
            status="mapped",
            note=diag_note,
        )
    ]

    request = PresetV2CreateRequest(
        kind="scene",
        name=name,
        category="LUT / 达芬奇色彩",
        tags=["LUT", format_label, "场景色彩"],
        description=f"导入自 {format_label}（{lut.size}³ 3D LUT），可直接与人物预设叠加并微调右侧色彩滑块。",
        origin=PresetOrigin(
            source="davinci_lut",
            imported_at=utc_now_iso(),
            fidelity_note=diag_note[:200],
            source_filename=safe_source_filename(filename),
        ),
        scopes=["scene.lut"],
        payload=PresetPayload(strengths={}, adjustments={}),
    )
    return ImportedPresetCandidate(
        request=request,
        detected_format=detected_format,
        diagnostics=diagnostics,
        lut_cube_text=normalized_cube,
        lut_name=name,
        lut_strength=1.0,
    )


def parse_cube_as_preset(
    data: bytes | str,
    *,
    filename: str | None = None,
) -> ImportedPresetCandidate:
    """Import `.cube` (3D, 1D+3D combined, or pure 1D) as a first-class `scene` PresetV2."""
    text = data.decode("utf-8-sig", errors="replace") if isinstance(data, bytes) else data
    has_1d = "LUT_1D_SIZE" in text
    has_3d = "LUT_3D_SIZE" in text
    lut = parse_cube(text, allow_1d_only=True)
    extra_note: str | None = None
    if has_1d and has_3d:
        extra_note = f"已自动将 1D Shaper 预曲线烘焙进 {lut.size}³ 3D LUT 并封装为可叠加场景预设"
    elif has_1d and not has_3d:
        extra_note = f"已将纯 1D .cube 自动采样烘焙为 {lut.size}³ 3D LUT 并封装为可叠加场景预设"
    return _wrap_lut_candidate(
        lut,
        detected_format="lut_cube",
        format_label="CUBE",
        filename=filename,
        extra_note=extra_note,
    )


def parse_3dl_as_preset(
    data: bytes | str,
    *,
    filename: str | None = None,
) -> ImportedPresetCandidate:
    """Import Autodesk / DaVinci `.3dl` LUT as a first-class `scene` PresetV2."""
    text = data.decode("utf-8-sig", errors="replace") if isinstance(data, bytes) else data
    lut = parse_3dl_text(text)
    return _wrap_lut_candidate(
        lut,
        detected_format="lut_3dl",
        format_label="3DL",
        filename=filename,
        extra_note=f"已从 Autodesk .3dl 转置轴序并归一化为标准 {lut.size}³ 3D LUT 场景预设",
    )


def parse_look_as_preset(
    data: bytes | str,
    *,
    filename: str | None = None,
) -> ImportedPresetCandidate:
    """Import Adobe SpeedGrade / Premiere `.look` XML LUT as a first-class `scene` PresetV2."""
    lut = parse_look_bytes(data)
    return _wrap_lut_candidate(
        lut,
        detected_format="lut_look",
        format_label="LOOK",
        filename=filename,
        extra_note=f"已从 Adobe .look 解码 {lut.size}³ 3D LUT 并封装为可叠加场景预设",
    )
