"""Non-destructive export watermarking (text/logo) and path-safe batch filename templating."""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from portrait_craft.core.models import FilenameTemplate, WatermarkSettings
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.security import PathGuard, PathSecurityError, is_network_or_device_path

SUPPORTED_LOGO_EXTENSIONS: frozenset[str] = frozenset({
    ".png",
    ".webp",
    ".tif",
    ".tiff",
    ".jpg",
    ".jpeg",
})

_INVALID_FILENAME_CHARS_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_SEQ_TOKEN_RE = re.compile(r"\{seq(?::0?([1-8]))?\}")
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset({
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
})

_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def sanitize_filename_stem(raw: str, *, fallback: str = "portrait", max_length: int = 140) -> str:
    """Clean a candidate filename stem against traversal, illegal characters, and reserved names."""
    cleaned = raw.replace("\r", "").replace("\n", "").strip()
    # Neutralize any directory traversal tokens first
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip(" ._-")
    if not cleaned:
        fb = _INVALID_FILENAME_CHARS_RE.sub("_", fallback).replace("..", "_").strip(" ._-")
        cleaned = fb or "portrait"
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip(" ._-") or "portrait"
    return cleaned


def render_export_stem(
    template: FilenameTemplate | None,
    *,
    orig_stem: str,
    seq: int = 1,
    preset_name: str = "portrait",
    rating: int = 0,
    date_str: str | None = None,
) -> str:
    """Render and strictly sanitize an export filename stem from a FilenameTemplate."""
    safe_orig = sanitize_filename_stem(orig_stem, fallback="portrait")
    if template is None or not template.enabled:
        return safe_orig

    safe_preset = sanitize_filename_stem(preset_name, fallback="preset")
    resolved_date = template.date_str or date_str or datetime.now().strftime("%Y%m%d")
    safe_rating = f"{max(0, min(5, int(rating)))}star"

    pattern = template.pattern.strip() or "{orig}"
    rendered = pattern.replace("{orig}", safe_orig)
    rendered = rendered.replace("{date}", resolved_date)
    rendered = rendered.replace("{preset}", safe_preset)
    rendered = rendered.replace("{rating}", safe_rating)

    def _replace_seq(match: re.Match[str]) -> str:
        width_group = match.group(1)
        if width_group:
            width = int(width_group)
            return f"{max(0, seq):0{width}d}"
        return str(max(0, seq))

    rendered = _SEQ_TOKEN_RE.sub(_replace_seq, rendered)
    return sanitize_filename_stem(rendered, fallback=safe_orig)


def deduplicate_stem(
    stem: str,
    used_casefold: set[str],
    next_suffixes: dict[str, int] | None = None,
) -> str:
    """Guarantee unique case-insensitive stems within one batch delivery."""
    candidate = stem
    key = candidate.casefold()
    if key not in used_casefold:
        used_casefold.add(key)
        return candidate
    suffix_num = next_suffixes.get(key, 2) if next_suffixes is not None else 2
    while True:
        suffix = f"_{suffix_num}"
        trimmed = candidate[: max(1, 140 - len(suffix))]
        next_candidate = f"{trimmed}{suffix}"
        next_key = next_candidate.casefold()
        if next_key not in used_casefold:
            used_casefold.add(next_key)
            if next_suffixes is not None:
                next_suffixes[key] = suffix_num + 1
            return next_candidate
        suffix_num += 1


def validate_watermark_settings(
    watermark: WatermarkSettings | None,
    path_guard: PathGuard,
) -> Path | None:
    """Validate watermark parameters and return a PathGuard-verified local logo path if needed."""
    if watermark is None or not watermark.enabled:
        return None
    if watermark.kind == "logo":
        raw_logo = (watermark.logo_path or "").strip()
        if not raw_logo:
            raise ValueError("Logo watermark is enabled but logo_path is empty.")
        if is_network_or_device_path(raw_logo):
            raise PathSecurityError(
                "Network, UNC, and device paths are not permitted for watermark logos."
            )
        resolved = path_guard.validate_readable_path(
            raw_logo,
            must_exist=True,
            expect_dir=False,
        )
        if resolved.suffix.lower() not in SUPPORTED_LOGO_EXTENSIONS:
            raise ValueError(
                f"Unsupported watermark logo format '{resolved.suffix}'. Use PNG/WebP/TIFF/JPEG."
            )
        return resolved
    return None


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _load_watermark_font(pixel_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(10, int(round(pixel_size)))
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _build_text_stamp(watermark: WatermarkSettings, short_side: int) -> Image.Image | None:
    text = watermark.text.strip()
    if not text:
        return None
    font_px = max(12, int(round(short_side * watermark.font_scale)))
    font = _load_watermark_font(font_px)
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8), (0, 0, 0, 0)))
    bbox = probe.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    pad = max(6, int(round(font_px * 0.28)))
    stamp = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(stamp)
    r, g, b = _hex_to_rgb(watermark.color)
    # Subtle drop shadow for legibility on both highlights and dark shadows
    shadow_offset = max(1, int(round(font_px * 0.045)))
    draw.text(
        (pad - bbox[0] + shadow_offset, pad - bbox[1] + shadow_offset),
        text,
        font=font,
        fill=(0, 0, 0, 128),
    )
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(r, g, b, 255))
    return stamp


def _build_logo_stamp(
    watermark: WatermarkSettings,
    short_side: int,
    logo_path: Path,
) -> Image.Image | None:
    with Image.open(logo_path) as raw_logo:
        logo = raw_logo.convert("RGBA")
    if logo.width <= 0 or logo.height <= 0:
        return None
    # Scale logo proportionally to image short edge
    target_h = max(16, int(round(short_side * watermark.font_scale * 2.6)))
    scale = target_h / float(logo.height)
    target_w = max(16, int(round(logo.width * scale)))
    max_w = max(32, int(round(short_side * 0.72)))
    if target_w > max_w:
        shrink = max_w / float(target_w)
        target_w = max_w
        target_h = max(16, int(round(target_h * shrink)))
    return logo.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _anchor_coordinates(
    position: str,
    canvas_w: int,
    canvas_h: int,
    stamp_w: int,
    stamp_h: int,
    margin_x: int,
    margin_y: int,
) -> tuple[int, int]:
    if position.endswith("_left"):
        x = margin_x
    elif position.endswith("_right"):
        x = max(0, canvas_w - stamp_w - margin_x)
    else:
        x = (canvas_w - stamp_w) // 2

    if position.startswith("top_"):
        y = margin_y
    elif position.startswith("bottom_"):
        y = max(0, canvas_h - stamp_h - margin_y)
    else:
        y = (canvas_h - stamp_h) // 2
    return x, y


def apply_watermark(
    image: WorkingImage,
    watermark: WatermarkSettings | None,
    *,
    logo_path: Path | None = None,
) -> WorkingImage:
    """Composite a text or logo watermark onto float32 WorkingImage (preserves 8/16-bit depth)."""
    if watermark is None or not watermark.enabled or watermark.opacity <= 0.0:
        return image

    w, h = image.size
    short_side = min(w, h)
    if watermark.kind == "logo":
        if logo_path is None:
            return image
        stamp = _build_logo_stamp(watermark, short_side, logo_path)
    else:
        stamp = _build_text_stamp(watermark, short_side)
    if stamp is None:
        return image

    if abs(watermark.rotation) > 1e-3:
        stamp = stamp.rotate(
            watermark.rotation,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    margin = int(round(short_side * watermark.margin_ratio))

    if watermark.position == "tile":
        step_x = max(stamp.width + max(24, int(round(short_side * 0.14))), int(round(w / 3.2)))
        step_y = max(stamp.height + max(24, int(round(short_side * 0.14))), int(round(h / 3.2)))
        cols = math.ceil(w / step_x) + 1
        rows = math.ceil(h / step_y) + 1
        for row in range(rows):
            stagger = (step_x // 2) if (row % 2 == 1) else 0
            y = row * step_y + margin - stamp.height // 2
            for col in range(-1, cols):
                x = col * step_x + stagger + margin
                overlay.alpha_composite(stamp, dest=(x, y))
    else:
        x, y = _anchor_coordinates(
            watermark.position,
            w,
            h,
            stamp.width,
            stamp.height,
            margin,
            margin,
        )
        overlay.alpha_composite(stamp, dest=(x, y))

    overlay_arr = np.asarray(overlay, dtype=np.float32) / 255.0
    alpha = np.clip(overlay_arr[:, :, 3:4] * float(watermark.opacity), 0.0, 1.0)
    if float(alpha.max()) <= 1e-6:
        return image
    fg_rgb = overlay_arr[:, :, :3]
    composited = image.rgb * (1.0 - alpha) + fg_rgb * alpha
    return WorkingImage(np.clip(composited, 0.0, 1.0).astype(np.float32))
