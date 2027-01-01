"""Professional ID photo smart pupil framing and 300 DPI print sheet composition."""

from __future__ import annotations

import asyncio
import math
import re
from base64 import b64encode
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.edit_settings import BackdropSettings, Framing
from portrait_craft.core.framing import (
    _build_rectification_homography,
    _project_points,
    _safe_inscribed_box,
)
from portrait_craft.core.models import ColorMatchSettings, ComputeMode, PresetConfig
from portrait_craft.core.pipeline import SUPPORTED_IMAGE_EXTENSIONS
from portrait_craft.retouch.face import (
    FACEMESH_LEFT_EYE,
    FACEMESH_RIGHT_EYE,
    AnalyzedFace,
)

if TYPE_CHECKING:
    from portrait_craft.core.pipeline import PortraitPipeline

IdPhotoCategory = Literal["id_card", "visa_passport", "portrait_profile"]
IdPhotoExportFormat = Literal["jpg", "png"]

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


class IdPhotoSpec(BaseModel):
    """Standard 300 DPI ID photo / corporate portrait dimension and framing specification."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    display_names: dict[str, str] = Field(default_factory=dict)
    category: IdPhotoCategory
    width_mm: float
    height_mm: float
    width_px: int
    height_px: int
    dpi: int = 300
    head_top_margin_ratio: float
    eye_line_ratio: float
    head_height_ratio: float
    recommended_backdrops: tuple[str, ...]
    notes: str


class PrintSheetSpec(BaseModel):
    """Standard photographic paper sheet size at 300 DPI."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    display_names: dict[str, str] = Field(default_factory=dict)
    width_mm: float
    height_mm: float
    width_px: int
    height_px: int
    dpi: int = 300
    margin_px: int
    gap_px: int


class IdBackdropPreset(BaseModel):
    """Named studio backdrop color preset for ID and profile photos."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    display_names: dict[str, str] = Field(default_factory=dict)
    hex: str


class IdPhotoSpecsCatalog(BaseModel):
    """Catalog returned by GET /api/id-photo/specs."""

    model_config = ConfigDict(extra="forbid")

    specs: list[IdPhotoSpec]
    sheets: list[PrintSheetSpec]
    backdrops: list[IdBackdropPreset]


class IdPhotoAutoFrameResult(BaseModel):
    """Smart pupil-aligned framing and optional solid backdrop suggestion."""

    model_config = ConfigDict(extra="forbid")

    spec: IdPhotoSpec
    framing: Framing
    backdrop: BackdropSettings | None = None
    face_detected: bool
    straighten_angle: float
    eye_center_norm: tuple[float, float] | None = None
    notes: str


class PrintSheetLayout(BaseModel):
    """Computed grid geometry for a 300 DPI print sheet."""

    model_config = ConfigDict(extra="forbid")

    sheet_id: str
    sheet_name: str
    canvas_width_px: int
    canvas_height_px: int
    columns: int
    rows: int
    photo_count: int
    dpi: int = 300


class IdPhotoExportResult(BaseModel):
    """Exported single ID photo + print sheet paths, layout metadata, and sheet preview."""

    model_config = ConfigDict(extra="forbid")

    spec: IdPhotoSpec
    layout: PrintSheetLayout
    single_output_path: str
    sheet_output_path: str
    sheet_preview: str
    warnings: list[str] = Field(default_factory=list)


ID_PHOTO_SPECS: tuple[IdPhotoSpec, ...] = (
    IdPhotoSpec(
        id="one_inch",
        name="标准一寸",
        display_names={"en": "Standard one-inch", "zh-CN": "标准一寸", "ja": "標準 1 インチ"},
        category="id_card",
        width_mm=25.0,
        height_mm=35.0,
        width_px=295,
        height_px=413,
        dpi=300,
        head_top_margin_ratio=0.09,
        eye_line_ratio=0.43,
        head_height_ratio=0.60,
        recommended_backdrops=("white", "blue", "red"),
        notes="通用简历、毕业证、体检表与常规证件",
    ),
    IdPhotoSpec(
        id="small_one_inch",
        name="小一寸 / 驾驶证",
        display_names={"en": "Small one-inch / driver’s license", "zh-CN": "小一寸 / 驾驶证", "ja": "小 1 インチ・運転免許証"},
        category="id_card",
        width_mm=22.0,
        height_mm=32.0,
        width_px=260,
        height_px=378,
        dpi=300,
        head_top_margin_ratio=0.09,
        eye_line_ratio=0.43,
        head_height_ratio=0.60,
        recommended_backdrops=("white", "blue"),
        notes="中国机动车驾驶证、行驶证及各类资格证",
    ),
    IdPhotoSpec(
        id="large_one_inch",
        name="大一寸 / 中国护照签证",
        display_names={"en": "Large one-inch / Chinese passport or visa", "zh-CN": "大一寸 / 中国护照签证", "ja": "大 1 インチ・中国旅券 / ビザ"},
        category="visa_passport",
        width_mm=33.0,
        height_mm=48.0,
        width_px=390,
        height_px=567,
        dpi=300,
        head_top_margin_ratio=0.08,
        eye_line_ratio=0.44,
        head_height_ratio=0.62,
        recommended_backdrops=("white", "blue"),
        notes="中国护照、港澳通行证、入台证标准尺寸",
    ),
    IdPhotoSpec(
        id="two_inch",
        name="标准二寸",
        display_names={"en": "Standard two-inch", "zh-CN": "标准二寸", "ja": "標準 2 インチ"},
        category="id_card",
        width_mm=35.0,
        height_mm=49.0,
        width_px=413,
        height_px=579,
        dpi=300,
        head_top_margin_ratio=0.09,
        eye_line_ratio=0.43,
        head_height_ratio=0.60,
        recommended_backdrops=("white", "blue", "red"),
        notes="职称评定、毕业存档与国内常用大尺寸证件",
    ),
    IdPhotoSpec(
        id="small_two_inch",
        name="小二寸 / 通用签证",
        display_names={"en": "Small two-inch / visa", "zh-CN": "小二寸 / 通用签证", "ja": "小 2 インチ・ビザ"},
        category="visa_passport",
        width_mm=35.0,
        height_mm=45.0,
        width_px=413,
        height_px=531,
        dpi=300,
        head_top_margin_ratio=0.09,
        eye_line_ratio=0.44,
        head_height_ratio=0.62,
        recommended_backdrops=("white",),
        notes="申根、日韩、英国及东南亚等主流国际签证",
    ),
    IdPhotoSpec(
        id="cn_resident_id",
        name="居民身份证 / 社保卡",
        display_names={"en": "Chinese ID / social security card", "zh-CN": "居民身份证 / 社保卡", "ja": "中国身分証・社会保障カード"},
        category="id_card",
        width_mm=26.0,
        height_mm=32.0,
        width_px=358,
        height_px=441,
        dpi=300,
        head_top_margin_ratio=0.08,
        eye_line_ratio=0.45,
        head_height_ratio=0.64,
        recommended_backdrops=("white",),
        notes="二代身份证与全国社保卡标准 358×441 像素",
    ),
    IdPhotoSpec(
        id="us_visa",
        name="美国签证 / 方形证件",
        display_names={"en": "US visa / square ID", "zh-CN": "美国签证 / 方形证件", "ja": "米国ビザ・正方形証明写真"},
        category="visa_passport",
        width_mm=51.0,
        height_mm=51.0,
        width_px=600,
        height_px=600,
        dpi=300,
        head_top_margin_ratio=0.12,
        eye_line_ratio=0.44,
        head_height_ratio=0.58,
        recommended_backdrops=("white",),
        notes="美国 DS-160 签证、印度签证等 2×2 英寸白底方图",
    ),
    IdPhotoSpec(
        id="corporate_profile",
        name="职场形象照 / 领英简历",
        display_names={"en": "Professional profile / résumé", "zh-CN": "职场形象照 / 领英简历", "ja": "ビジネス・履歴書"},
        category="portrait_profile",
        width_mm=102.0,
        height_mm=127.0,
        width_px=1200,
        height_px=1500,
        dpi=300,
        head_top_margin_ratio=0.14,
        eye_line_ratio=0.38,
        head_height_ratio=0.40,
        recommended_backdrops=("gray", "white", "deep_blue"),
        notes="4:5 商业半身职业照，保留更舒展的肩部与构图呼吸感",
    ),
)

PRINT_SHEET_SPECS: tuple[PrintSheetSpec, ...] = (
    PrintSheetSpec(
        id="6_inch",
        name="六寸冲印相纸 (4R)",
        display_names={"en": "6-inch photo paper (4R)", "zh-CN": "六寸冲印相纸 (4R)", "ja": "6 インチ印画紙（4R）"},
        width_mm=152.4,
        height_mm=101.6,
        width_px=1800,
        height_px=1200,
        dpi=300,
        margin_px=48,
        gap_px=24,
    ),
    PrintSheetSpec(
        id="5_inch",
        name="五寸冲印相纸 (3R)",
        display_names={"en": "5-inch photo paper (3R)", "zh-CN": "五寸冲印相纸 (3R)", "ja": "5 インチ印画紙（3R）"},
        width_mm=127.0,
        height_mm=88.9,
        width_px=1500,
        height_px=1050,
        dpi=300,
        margin_px=42,
        gap_px=20,
    ),
)

ID_BACKDROP_PRESETS: dict[str, str] = {
    "white": "#FFFFFF",
    "blue": "#438EDB",
    "deep_blue": "#2B6CB0",
    "red": "#D93A32",
    "gray": "#E6E9EE",
}

_BACKDROP_LABELS: dict[str, dict[str, str]] = {
    "white": {"zh-CN": "证件纯白", "en": "White", "ja": "白"},
    "blue": {"zh-CN": "政务浅蓝", "en": "Light blue", "ja": "ライトブルー"},
    "deep_blue": {"zh-CN": "毕业深蓝", "en": "Deep blue", "ja": "濃い青"},
    "red": {"zh-CN": "证件正红", "en": "Red", "ja": "赤"},
    "gray": {"zh-CN": "形象高级灰", "en": "Gray", "ja": "グレー"},
}

_SPEC_BY_ID: dict[str, IdPhotoSpec] = {item.id: item for item in ID_PHOTO_SPECS}
_SHEET_BY_ID: dict[str, PrintSheetSpec] = {item.id: item for item in PRINT_SHEET_SPECS}


def get_id_photo_spec(spec_id: str) -> IdPhotoSpec:
    spec = _SPEC_BY_ID.get(spec_id)
    if spec is None:
        valid = ", ".join(_SPEC_BY_ID)
        raise ValueError(f"Unknown ID photo spec '{spec_id}'. Expected one of: {valid}")
    return spec


def get_print_sheet_spec(sheet_id: str) -> PrintSheetSpec:
    sheet = _SHEET_BY_ID.get(sheet_id)
    if sheet is None:
        valid = ", ".join(_SHEET_BY_ID)
        raise ValueError(f"Unknown print sheet spec '{sheet_id}'. Expected one of: {valid}")
    return sheet


def get_id_photo_specs_catalog() -> IdPhotoSpecsCatalog:
    return IdPhotoSpecsCatalog(
        specs=list(ID_PHOTO_SPECS),
        sheets=list(PRINT_SHEET_SPECS),
        backdrops=[
            IdBackdropPreset(id=key, name=_BACKDROP_LABELS[key]["zh-CN"], display_names=_BACKDROP_LABELS[key], hex=value)
            for key, value in ID_BACKDROP_PRESETS.items()
        ],
    )


def _resolve_backdrop_color(backdrop_color: str | None) -> BackdropSettings | None:
    if backdrop_color is None:
        return None
    cleaned = backdrop_color.strip()
    if not cleaned:
        return None
    if cleaned.lower() in ID_BACKDROP_PRESETS:
        hex_color = ID_BACKDROP_PRESETS[cleaned.lower()]
    elif _HEX_COLOR_RE.match(cleaned):
        hex_color = cleaned.upper()
    else:
        raise ValueError(f"Invalid backdrop color '{backdrop_color}'. Expected #RRGGBB or preset id.")
    return BackdropSettings(
        cleanup_strength=0.35,
        replace_mode="solid",
        replace_color=hex_color,
        decontaminate_edges=0.75,
        edge_match_strength=0.32,
    )


def _extract_pupil_pair(landmarks: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    if len(landmarks) >= 478:
        iris_a = np.mean(landmarks[468:473], axis=0)
        iris_b = np.mean(landmarks[473:478], axis=0)
        p_a = (float(iris_a[0]), float(iris_a[1]))
        p_b = (float(iris_b[0]), float(iris_b[1]))
    else:
        eye_a = np.mean(landmarks[list(FACEMESH_LEFT_EYE)], axis=0)
        eye_b = np.mean(landmarks[list(FACEMESH_RIGHT_EYE)], axis=0)
        p_a = (float(eye_a[0]), float(eye_a[1]))
        p_b = (float(eye_b[0]), float(eye_b[1]))
    return (p_a, p_b) if p_a[0] <= p_b[0] else (p_b, p_a)


def _clamp_normalized_box(
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    sx0: float,
    sy0: float,
    safe_w: float,
    safe_h: float,
) -> tuple[float, float, float, float]:
    nx1 = round(float(np.clip((rx0 - sx0) / max(1e-6, safe_w), 0.0, 0.999999)), 6)
    ny1 = round(float(np.clip((ry0 - sy0) / max(1e-6, safe_h), 0.0, 0.999999)), 6)
    nx2 = round(float(np.clip((rx1 - sx0) / max(1e-6, safe_w), nx1 + 1e-6, 1.0)), 6)
    ny2 = round(float(np.clip((ry1 - sy0) / max(1e-6, safe_h), ny1 + 1e-6, 1.0)), 6)
    return (nx1, ny1, nx2, ny2)


def solve_id_photo_framing(
    image_size: tuple[int, int],
    faces: Sequence[AnalyzedFace],
    spec_id: str,
    *,
    auto_straighten: bool = True,
    backdrop_color: str | None = None,
) -> IdPhotoAutoFrameResult:
    """Compute a non-destructive pupil-aligned Framing crop_box for the target ID photo spec."""
    w, h = int(image_size[0]), int(image_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image size: {image_size}")

    spec = get_id_photo_spec(spec_id)
    backdrop = _resolve_backdrop_color(backdrop_color)
    target_aspect = spec.width_px / float(spec.height_px)

    if not faces:
        max_h = min(float(h), float(w) / target_aspect)
        crop_h = max(1.0, max_h * 0.88)
        crop_w = crop_h * target_aspect
        rx0 = float(np.clip(w * 0.5 - crop_w * 0.5, 0.0, max(0.0, w - crop_w)))
        ry0 = float(np.clip(h * 0.46 - crop_h * 0.5, 0.0, max(0.0, h - crop_h)))
        crop_box = _clamp_normalized_box(rx0, ry0, rx0 + crop_w, ry0 + crop_h, 0.0, 0.0, float(w), float(h))
        return IdPhotoAutoFrameResult(
            spec=spec,
            framing=Framing(
                aspect_ratio="free",
                rotation=0,
                straighten_angle=0.0,
                crop_box=crop_box,
            ),
            backdrop=backdrop,
            face_detected=False,
            straighten_angle=0.0,
            eye_center_norm=None,
            notes="未检测到人脸，已按目标证件比例生成标准居中构图",
        )

    primary_face = max(
        faces,
        key=lambda f: max(1, f.face_height) * max(1, f.bounds[2] - f.bounds[0]),
    )
    pts = np.asarray(primary_face.landmarks, dtype=np.float64)
    eye_left, eye_right = _extract_pupil_pair(pts)

    straighten_angle = 0.0
    dx = eye_right[0] - eye_left[0]
    dy = eye_right[1] - eye_left[1]
    if auto_straighten and dx > 4.0:
        raw_angle = -math.degrees(math.atan2(dy, dx))
        clamped = round(float(np.clip(raw_angle, -12.0, 12.0)), 2)
        straighten_angle = 0.0 if abs(clamped) < 0.15 else clamped

    if abs(straighten_angle) > 1e-4:
        h_o2r = _build_rectification_homography(w, h, straighten_angle, 0.0, 0.0)
        safe_box = _safe_inscribed_box(w, h, h_o2r)
    else:
        h_o2r = np.eye(3, dtype=np.float64)
        safe_box = (0.0, 0.0, float(w), float(h))

    sx0, sy0, sx1, sy1 = safe_box
    safe_w = max(1.0, sx1 - sx0)
    safe_h = max(1.0, sy1 - sy0)

    forehead = (float(pts[10, 0]), float(pts[10, 1]))
    chin = (float(pts[152, 0]), float(pts[152, 1]))
    p_eye_l, p_eye_r, p_forehead, p_chin = _project_points(
        h_o2r,
        [eye_left, eye_right, forehead, chin],
    )

    eye_cx = 0.5 * (p_eye_l[0] + p_eye_r[0])
    eye_cy = 0.5 * (p_eye_l[1] + p_eye_r[1])
    face_span = max(16.0, p_chin[1] - p_forehead[1])
    crown_y = p_forehead[1] - 0.28 * face_span
    full_head_h = max(20.0, p_chin[1] - crown_y)

    max_h = min(safe_h, safe_w / target_aspect)
    min_h = min(max_h, max(64.0, float(spec.height_px) * 0.35))
    ideal_h = full_head_h / max(0.15, spec.head_height_ratio)
    crop_h = float(np.clip(ideal_h, min_h, max_h))
    crop_w = crop_h * target_aspect

    rx0 = eye_cx - 0.5 * crop_w
    ry0_top = crown_y - spec.head_top_margin_ratio * crop_h
    ry0_eye = eye_cy - spec.eye_line_ratio * crop_h
    ry0 = 0.55 * ry0_top + 0.45 * ry0_eye

    rx0 = float(np.clip(rx0, sx0, max(sx0, sx1 - crop_w)))
    ry0 = float(np.clip(ry0, sy0, max(sy0, sy1 - crop_h)))
    rx1 = rx0 + crop_w
    ry1 = ry0 + crop_h

    crop_box = _clamp_normalized_box(rx0, ry0, rx1, ry1, sx0, sy0, safe_w, safe_h)
    eye_norm_x = round(float(np.clip((eye_cx - rx0) / max(1e-6, crop_w), 0.0, 1.0)), 4)
    eye_norm_y = round(float(np.clip((eye_cy - ry0) / max(1e-6, crop_h), 0.0, 1.0)), 4)

    straighten_note = (
        f"，已自动水平摆正 {straighten_angle:+.1f}°"
        if abs(straighten_angle) >= 0.15
        else ""
    )
    backdrop_note = (
        f"，并联动纯色换背 {backdrop.replace_color}"
        if backdrop is not None
        else ""
    )
    notes = (
        f"已按「{spec.name}」({spec.width_px}×{spec.height_px}px / 300DPI) 完成双瞳居中与头顶留白构图"
        f"{straighten_note}{backdrop_note}"
    )
    return IdPhotoAutoFrameResult(
        spec=spec,
        framing=Framing(
            aspect_ratio="free",
            rotation=0,
            straighten_angle=straighten_angle,
            crop_box=crop_box,
        ),
        backdrop=backdrop,
        face_detected=True,
        straighten_angle=straighten_angle,
        eye_center_norm=(eye_norm_x, eye_norm_y),
        notes=notes,
    )


def _grid_capacity(
    canvas_w: int,
    canvas_h: int,
    photo_w: int,
    photo_h: int,
    margin_px: int,
    gap_px: int,
) -> tuple[int, int]:
    usable_w = canvas_w - 2 * margin_px
    usable_h = canvas_h - 2 * margin_px
    if usable_w < photo_w or usable_h < photo_h:
        return 0, 0
    cols = (usable_w + gap_px) // (photo_w + gap_px)
    rows = (usable_h + gap_px) // (photo_h + gap_px)
    return int(cols), int(rows)


def _draw_cut_guides(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    canvas_w: int,
    canvas_h: int,
    mark_len: int,
    offset: int = 2,
) -> None:
    guide_color = (184, 192, 204)
    # Four exterior corner crosshairs that stay strictly outside [x0, x1) x [y0, y1).
    corners = (
        (x0 - 1, y0 - 1, -1, -1),
        (x1, y0 - 1, 1, -1),
        (x0 - 1, y1, -1, 1),
        (x1, y1, 1, 1),
    )
    for cx, cy, sx, sy in corners:
        hx_start = max(0, min(canvas_w - 1, cx + sx * offset))
        hx_end = max(0, min(canvas_w - 1, cx + sx * (offset + mark_len)))
        vy_start = max(0, min(canvas_h - 1, cy + sy * offset))
        vy_end = max(0, min(canvas_h - 1, cy + sy * (offset + mark_len)))
        if 0 <= cy < canvas_h:
            draw.line([(hx_start, cy), (hx_end, cy)], fill=guide_color, width=1)
        if 0 <= cx < canvas_w:
            draw.line([(cx, vy_start), (cx, vy_end)], fill=guide_color, width=1)


def compose_print_sheet(
    single_photo: Image.Image,
    spec: IdPhotoSpec,
    sheet: PrintSheetSpec,
    *,
    cut_guides: bool = True,
) -> tuple[Image.Image, PrintSheetLayout]:
    """Tile a 300 DPI ID photo onto a standard photo paper sheet with maximum count."""
    tile = single_photo.convert("RGB")
    if tile.size != (spec.width_px, spec.height_px):
        tile = tile.resize((spec.width_px, spec.height_px), Image.Resampling.LANCZOS)

    pw, ph = tile.size
    land_cols, land_rows = _grid_capacity(
        sheet.width_px, sheet.height_px, pw, ph, sheet.margin_px, sheet.gap_px,
    )
    port_cols, port_rows = _grid_capacity(
        sheet.height_px, sheet.width_px, pw, ph, sheet.margin_px, sheet.gap_px,
    )

    if port_cols * port_rows > land_cols * land_rows:
        canvas_w, canvas_h = sheet.height_px, sheet.width_px
        cols, rows = port_cols, port_rows
    else:
        canvas_w, canvas_h = sheet.width_px, sheet.height_px
        cols, rows = land_cols, land_rows

    if cols == 0 or rows == 0:
        # Fallback: single centered copy scaled to fit sheet with margin if photo exceeds paper.
        canvas_w, canvas_h = sheet.height_px, sheet.width_px
        if spec.width_px >= spec.height_px:
            canvas_w, canvas_h = sheet.width_px, sheet.height_px
        usable_w = max(1, canvas_w - 2 * sheet.margin_px)
        usable_h = max(1, canvas_h - 2 * sheet.margin_px)
        scale = min(1.0, usable_w / pw, usable_h / ph)
        fit_w = max(1, round(pw * scale))
        fit_h = max(1, round(ph * scale))
        tile = tile.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
        pw, ph = tile.size
        cols, rows = 1, 1

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    grid_w = cols * pw + (cols - 1) * sheet.gap_px
    grid_h = rows * ph + (rows - 1) * sheet.gap_px
    start_x = (canvas_w - grid_w) // 2
    start_y = (canvas_h - grid_h) // 2

    tile_arr = np.asarray(tile, dtype=np.float32)
    border_pixels = np.concatenate(
        [tile_arr[0, :, :], tile_arr[-1, :, :], tile_arr[:, 0, :], tile_arr[:, -1, :]],
        axis=0,
    )
    needs_white_border = float(np.mean(border_pixels)) > 242.0
    mark_len = max(6, min(14, sheet.gap_px // 2 - 1))

    for row in range(rows):
        for col in range(cols):
            x0 = start_x + col * (pw + sheet.gap_px)
            y0 = start_y + row * (ph + sheet.gap_px)
            x1 = x0 + pw
            y1 = y0 + ph
            canvas.paste(tile, (x0, y0))
            if needs_white_border:
                draw.rectangle(
                    [max(0, x0 - 1), max(0, y0 - 1), min(canvas_w - 1, x1), min(canvas_h - 1, y1)],
                    outline=(226, 230, 236),
                    width=1,
                )
            if cut_guides:
                _draw_cut_guides(
                    draw,
                    x0,
                    y0,
                    x1,
                    y1,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                    mark_len=mark_len,
                )

    layout = PrintSheetLayout(
        sheet_id=sheet.id,
        sheet_name=sheet.name,
        canvas_width_px=canvas_w,
        canvas_height_px=canvas_h,
        columns=cols,
        rows=rows,
        photo_count=cols * rows,
        dpi=sheet.dpi,
    )
    return canvas, layout


def _encode_preview_jpeg(image: Image.Image, max_edge: int = 900) -> str:
    preview = image.convert("RGB")
    if max(preview.size) > max_edge:
        preview = preview.copy()
        preview.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=92, subsampling=0, icc_profile=SRGB_ICC)
    return "data:image/jpeg;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _save_300dpi_image(
    image: Image.Image,
    target_path: Path,
    *,
    export_format: IdPhotoExportFormat,
    dpi: int,
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    rgb = image.convert("RGB")
    try:
        if export_format == "png":
            rgb.save(tmp_path, format="PNG", dpi=(dpi, dpi), icc_profile=SRGB_ICC)
        else:
            rgb.save(
                tmp_path,
                format="JPEG",
                quality=96,
                subsampling=0,
                dpi=(dpi, dpi),
                icc_profile=SRGB_ICC,
            )
        tmp_path.replace(target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


async def auto_frame_for_pipeline(
    pipeline: PortraitPipeline,
    input_path: str,
    spec_id: str,
    *,
    auto_straighten: bool = True,
    backdrop_color: str | None = None,
) -> IdPhotoAutoFrameResult:
    """Resolve and validate input image, reuse cached face analysis, and compute ID framing."""
    source = pipeline.path_guard.validate_readable_path(input_path, must_exist=True, expect_dir=False)
    if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {source.suffix}")
    entry = await pipeline._get_or_build_preview_entry(source)
    return await asyncio.to_thread(
        solve_id_photo_framing,
        entry.before.size,
        entry.analyzed_faces,
        spec_id,
        auto_straighten=auto_straighten,
        backdrop_color=backdrop_color,
    )


async def export_id_photo_bundle(
    pipeline: PortraitPipeline,
    *,
    input_path: str,
    output_dir: str,
    preset: PresetConfig,
    color_match_settings: ColorMatchSettings | None = None,
    spec_id: str = "one_inch",
    sheet_id: str = "6_inch",
    cut_guides: bool = True,
    export_format: IdPhotoExportFormat = "jpg",
) -> IdPhotoExportResult:
    """Render full-precision retouched ID photo + 300 DPI print sheet non-destructively."""
    spec = get_id_photo_spec(spec_id)
    sheet = get_print_sheet_spec(sheet_id)
    source, resolved_out_dir = pipeline.path_guard.ensure_non_destructive_file(input_path, output_dir)
    if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {source.suffix}")

    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    prepared_color_match = await pipeline._resolve_color_match(color_match_settings)
    master_preset = preset.model_copy(
        update={
            "export_format": "png",
            "export_bit_depth": 16,
            "export_color_space": "srgb",
            "create_psd": False,
            "create_proof": False,
            "export_max_edge": None,
        },
    )

    ext = "png" if export_format == "png" else "jpg"
    stem = source.stem
    single_target = pipeline.path_guard.assert_target_not_source(
        resolved_out_dir / f"{stem}_{spec.id}_300dpi.{ext}",
        [source],
    )
    sheet_target = pipeline.path_guard.assert_target_not_source(
        resolved_out_dir / f"{stem}_{spec.id}_{sheet.id}_sheet_300dpi.{ext}",
        [source],
    )

    with TemporaryDirectory(prefix=".idphoto-work-", dir=resolved_out_dir) as tmp_dir:
        task_result = await pipeline.process_image(
            source,
            Path(tmp_dir),
            master_preset,
            ComputeMode.LOCAL,
            color_match=prepared_color_match,
        )
        if not task_result.output_export_path:
            raise RuntimeError("ID photo master render did not produce an output image.")

        def _finalize_outputs() -> tuple[PrintSheetLayout, str]:
            with Image.open(task_result.output_export_path) as rendered:
                single_img = rendered.convert("RGB").resize(
                    (spec.width_px, spec.height_px),
                    Image.Resampling.LANCZOS,
                )
            sheet_img, layout = compose_print_sheet(
                single_img,
                spec,
                sheet,
                cut_guides=cut_guides,
            )
            _save_300dpi_image(single_img, single_target, export_format=export_format, dpi=spec.dpi)
            _save_300dpi_image(sheet_img, sheet_target, export_format=export_format, dpi=sheet.dpi)
            return layout, _encode_preview_jpeg(sheet_img)

        layout, sheet_preview = await asyncio.to_thread(_finalize_outputs)

    return IdPhotoExportResult(
        spec=spec,
        layout=layout,
        single_output_path=str(single_target),
        sheet_output_path=str(sheet_target),
        sheet_preview=sheet_preview,
        warnings=list(task_result.warnings),
    )
