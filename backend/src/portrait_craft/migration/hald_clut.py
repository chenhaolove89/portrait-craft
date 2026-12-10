"""Standard Hald CLUT (Level 6 / Level 8) generator with alignment markers & 3D LUT extractor."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.luts import CubeLUT, apply_lut_float, serialize_cube

HaldLevel = Literal[6, 8]
MARKER_BORDER_PX = 16


@dataclass(frozen=True, slots=True)
class HaldExtractionResult:
    """Extracted 3D CubeLUT plus diagnostic metadata about alignment & compression noise."""

    lut: CubeLUT
    cube_text: str
    detected_level: HaldLevel
    marker_detected: bool
    compression_noise: float
    warnings: list[str] = field(default_factory=list)


def _core_side_for_level(level: HaldLevel) -> int:
    # Level 6 => grid=36, side=216; Level 8 => grid=64, side=512
    return level**3


def _grid_size_for_level(level: HaldLevel) -> int:
    return level * level


def generate_hald_clut_array(
    level: HaldLevel = 6,
    *,
    with_markers: bool = True,
) -> NDArray[np.uint8]:
    """Generate a standard sRGB identity Hald CLUT image (optionally framed with alignment markers)."""
    if level not in (6, 8):
        raise ValueError("Hald CLUT level 仅支持 6（216×216）或 8（512×512）。")
    grid = _grid_size_for_level(level)
    side = _core_side_for_level(level)

    # Standard Hald CLUT linear pixel ordering: Red fastest, Green middle, Blue slowest
    axis = np.linspace(0.0, 1.0, grid, dtype=np.float32)
    b_grid, g_grid, r_grid = np.meshgrid(axis, axis, axis, indexing="ij")
    core_float = np.stack([r_grid, g_grid, b_grid], axis=-1).reshape(side, side, 3)
    core_u8 = np.rint(core_float * 255.0).astype(np.uint8)

    if not with_markers:
        return core_u8

    border = MARKER_BORDER_PX
    full = side + border * 2
    canvas = np.full((full, full, 3), 24, dtype=np.uint8)

    # Embed identity Hald CLUT core in the center
    canvas[border : border + side, border : border + side] = core_u8

    # High-contrast orientation corner markers (do not touch core pixels):
    # Top-Left: White/Red square, Top-Right: Green square, Bottom-Left: Blue square, Bottom-Right: White
    m = border - 4
    canvas[2 : 2 + m, 2 : 2 + m] = (245, 245, 245)
    canvas[4 : border - 4, 4 : border - 4] = (235, 32, 32)
    canvas[2 : 2 + m, full - 2 - m : full - 2] = (32, 220, 48)
    canvas[full - 2 - m : full - 2, 2 : 2 + m] = (32, 96, 240)
    canvas[full - 2 - m : full - 2, full - 2 - m : full - 2] = (245, 245, 245)

    # Subtle 1px dark separator inside border so resize interpolation never bleeds marker into core
    canvas[border - 1, border - 1 : border + side + 1] = 0
    canvas[border + side, border - 1 : border + side + 1] = 0
    canvas[border - 1 : border + side + 1, border - 1] = 0
    canvas[border - 1 : border + side + 1, border + side] = 0

    return canvas


def generate_hald_clut_png(
    level: HaldLevel = 6,
    *,
    with_markers: bool = True,
) -> bytes:
    """Render an identity Hald CLUT card as an uncompressed sRGB PNG."""
    arr = generate_hald_clut_array(level=level, with_markers=with_markers)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=1, icc_profile=SRGB_ICC)
    return buf.getvalue()


def _detect_level_and_crop_core(
    rgb: NDArray[np.float32],
) -> tuple[NDArray[np.float32], HaldLevel, bool, list[str]]:
    """Detect whether the uploaded card has our marker frame or is raw Hald, and extract core."""
    h, w = rgb.shape[:2]
    warnings: list[str] = []

    if h < 128 or w < 128:
        raise ValueError("色卡图片分辨率过低（至少 216×216），请从目标软件无缩放原尺寸导出。")
    aspect = max(h, w) / max(1, min(h, w))
    if aspect > 1.04:
        raise ValueError(
            f"色卡图片宽高比异常（{w}×{h}），可能已被裁剪。请保持 1:1 完整画幅重新导出色卡。"
        )

    # Exact canonical framed dimensions: 248x248 (L6) or 544x544 (L8)
    for level in (8, 6):
        side = _core_side_for_level(level)  # type: ignore[arg-type]
        framed = side + 2 * MARKER_BORDER_PX
        if h == framed and w == framed:
            core = rgb[MARKER_BORDER_PX : MARKER_BORDER_PX + side, MARKER_BORDER_PX : MARKER_BORDER_PX + side]
            return core, level, True, warnings  # type: ignore[return-value]
        if h == side and w == side:
            return rgb, level, False, warnings  # type: ignore[return-value]

    # Scaled image: detect if marker border exists by checking dark separator/corner contrast
    # Sample top-left corner vs bottom-right corner brightness (both markers are bright ~0.95 vs dark 0.09 frame)
    scale_guess_l8 = w / float(_core_side_for_level(8) + 2 * MARKER_BORDER_PX)
    scale_guess_l6 = w / float(_core_side_for_level(6) + 2 * MARKER_BORDER_PX)
    detected_level: HaldLevel = 8 if w >= 400 else 6
    scale = scale_guess_l8 if detected_level == 8 else scale_guess_l6
    border_est = max(2, int(round(MARKER_BORDER_PX * scale)))

    tl_patch = rgb[0:border_est, 0:border_est]
    br_patch = rgb[h - border_est : h, w - border_est : w]
    top_mid_patch = rgb[0:border_est, w // 2 - border_est : w // 2 + border_est]
    marker_detected = bool(
        float(np.mean(br_patch)) > float(np.mean(top_mid_patch)) + 0.18
        and float(np.max(tl_patch)) > 0.55
    )

    target_side = _core_side_for_level(detected_level)
    if marker_detected:
        warnings.append(
            f"检测到色卡被目标软件缩放为 {w}×{h}，已按定位边框自动对齐并重采样至 {target_side}×{target_side}。"
        )
        cropped = rgb[border_est : h - border_est, border_est : w - border_est]
    else:
        warnings.append(
            f"未检测到标准定位边框（分辨率 {w}×{h}），已按无边框 Hald CLUT 自动重采样至 {target_side}×{target_side}。"
        )
        cropped = rgb

    resized = cv2.resize(cropped, (target_side, target_side), interpolation=cv2.INTER_AREA)
    return np.clip(resized.astype(np.float32), 0.0, 1.0), detected_level, marker_detected, warnings


def _estimate_lut_jitter(table: NDArray[np.float32]) -> float:
    """Estimate second-order Laplacian jitter across a 3D LUT grid caused by JPEG compression."""
    if table.shape[0] < 5:
        return 0.0
    lap_b = table[2:, 1:-1, 1:-1] - 2.0 * table[1:-1, 1:-1, 1:-1] + table[:-2, 1:-1, 1:-1]
    lap_g = table[1:-1, 2:, 1:-1] - 2.0 * table[1:-1, 1:-1, 1:-1] + table[1:-1, :-2, 1:-1]
    lap_r = table[1:-1, 1:-1, 2:] - 2.0 * table[1:-1, 1:-1, 1:-1] + table[1:-1, 1:-1, :-2]
    energy = (np.abs(lap_b) + np.abs(lap_g) + np.abs(lap_r)) / 3.0
    return float(np.percentile(energy, 90))


def _denoise_3d_table(table: NDArray[np.float32], alpha: float, passes: int = 2) -> NDArray[np.float32]:
    """Gentle multi-pass 3D 6-neighbor smoothing on interior grid points to suppress JPEG jitter."""
    if alpha <= 0.0 or table.shape[0] < 5:
        return table
    cur = table.copy()
    for _ in range(passes):
        nxt = cur.copy()
        neighbors = (
            cur[2:, 1:-1, 1:-1]
            + cur[:-2, 1:-1, 1:-1]
            + cur[1:-1, 2:, 1:-1]
            + cur[1:-1, :-2, 1:-1]
            + cur[1:-1, 1:-1, 2:]
            + cur[1:-1, 1:-1, :-2]
        ) / np.float32(6.0)
        nxt[1:-1, 1:-1, 1:-1] = (
            cur[1:-1, 1:-1, 1:-1] * np.float32(1.0 - alpha) + neighbors * np.float32(alpha)
        )
        cur = nxt
    return np.clip(cur, 0.0, 1.0)


def _resample_cube_lut(src: CubeLUT, target_size: int) -> CubeLUT:
    """Resample any CubeLUT to `target_size³` via exact trilinear interpolation."""
    if src.size == target_size:
        return src
    axis = np.linspace(0.0, 1.0, target_size, dtype=np.float32)
    b_g, g_g, r_g = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r_g, g_g, b_g], axis=-1).reshape(target_size, target_size * target_size, 3)
    mapped = apply_lut_float(grid, src, strength=1.0).reshape(target_size, target_size, target_size, 3)
    mapped = np.ascontiguousarray(mapped, dtype=np.float32)
    mapped.setflags(write=False)
    return CubeLUT(size=target_size, table=mapped, title=src.title)


def extract_lut_from_hald_image(
    image_bytes: bytes,
    *,
    target_size: int = 33,
    title: str = "Hald CLUT 克隆色彩",
) -> HaldExtractionResult:
    """Extract a standard 3D CubeLUT from a color-graded Hald CLUT image (PNG/JPG/TIFF)."""
    if not image_bytes:
        raise ValueError("上传的色卡图片为空。")
    if len(image_bytes) > 32_000_000:
        raise ValueError("色卡图片超出 32 MB 体积限制。")
    if target_size not in (17, 33, 64):
        raise ValueError("目标 3D LUT 阶数仅支持 17、33 或 64。")

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            rgb_u8 = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"无法解码色卡图片：{exc}") from exc

    rgb_float = rgb_u8.astype(np.float32) / np.float32(255.0)
    core, level, marker_detected, warnings = _detect_level_and_crop_core(rgb_float)
    grid = _grid_size_for_level(level)

    # Reshape core (side, side, 3) directly into red-fastest (grid, grid, grid, 3) [b, g, r, c]
    raw_table = core.reshape(grid, grid, grid, 3).astype(np.float32)
    jitter = _estimate_lut_jitter(raw_table)

    # Only apply gentle anti-compression denoising when JPEG/compression jitter is noticeable
    if jitter > 0.012:
        alpha = min(0.35, (jitter - 0.012) * 8.0)
        raw_table = _denoise_3d_table(raw_table, alpha)
        warnings.append(
            f"检测到色卡存在压缩抖动（指标 {jitter:.3f}），已自动启用抗压缩平滑。建议在源软件选择无损 PNG 导出以获得极致精度。"
        )

    raw_table = np.ascontiguousarray(np.clip(raw_table, 0.0, 1.0), dtype=np.float32)
    raw_table.setflags(write=False)
    native_lut = CubeLUT(size=grid, table=raw_table, title=title[:100])

    # Downsample 36³ -> 33³ (or 64³ -> 33³ unless 64 requested)
    final_size = min(target_size, grid)
    final_lut = _resample_cube_lut(native_lut, final_size)
    cube_text = serialize_cube(final_lut)

    return HaldExtractionResult(
        lut=final_lut,
        cube_text=cube_text,
        detected_level=level,
        marker_detected=marker_detected,
        compression_noise=round(jitter, 5),
        warnings=warnings,
    )
