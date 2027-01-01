"""Master EXIF gallery art frames and social-ready Before/After promo cards.

Renders print-grade gallery white borders, dark minimal exhibition frames,
and classic film-strip EXIF metadata bars with graceful fallback when EXIF
metadata is absent, plus Before/After split or side-by-side comparison cards.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from portrait_craft.core.exif_meta import PhotoExifSummary
from portrait_craft.core.messages import Locale
from portrait_craft.core.models import ArtFrameSettings, BeforeAfterLayout
from portrait_craft.core.precision import WorkingImage

_BOLD_FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

_REGULAR_FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _load_font(size_px: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    clamped = max(12, int(size_px))
    candidates = _BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES
    for candidate in candidates:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=clamped)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[int, int]:
    if not text:
        return 0, 0
    box = draw.textbbox((0, 0), text, font=font)
    return max(0, int(box[2] - box[0])), max(0, int(box[3] - box[1]))


def _truncate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    if not text or max_width <= 24:
        return text
    width, _ = _text_size(draw, text, font)
    if width <= max_width:
        return text
    ellipsis = "…"
    low, high = 0, len(text)
    best = ellipsis
    while low <= high:
        mid = (low + high) // 2
        candidate = text[:mid].rstrip() + ellipsis
        cw, _ = _text_size(draw, candidate, font)
        if cw <= max_width:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


@dataclass(frozen=True, slots=True)
class _FrameCopy:
    primary_left: str
    secondary_left: str
    primary_right: str
    secondary_right: str


def _format_camera_title(exif: PhotoExifSummary | None) -> str:
    if exif is None:
        return ""
    make = (exif.camera_make or "").strip()
    model = (exif.camera_model or "").strip()
    if make and model:
        if model.casefold().startswith(make.casefold()):
            return model
        return f"{make} {model}"
    return model or make


def _format_exposure_params(exif: PhotoExifSummary | None) -> str:
    if exif is None:
        return ""
    parts: list[str] = []
    focal = exif.focal_length_35mm or exif.focal_length_mm
    if focal is not None and focal > 0:
        parts.append(f"{focal:.0f}mm")
    if exif.aperture_f is not None and exif.aperture_f > 0:
        f_str = f"{exif.aperture_f:.1f}".rstrip("0").rstrip(".")
        parts.append(f"f/{f_str}")
    if exif.shutter_display:
        parts.append(exif.shutter_display)
    if exif.iso is not None and exif.iso > 0:
        parts.append(f"ISO {exif.iso}")
    return " · ".join(parts)


def _format_captured_date(exif: PhotoExifSummary | None) -> str:
    if exif is None or not exif.captured_at:
        return ""
    raw = exif.captured_at.strip()
    if len(raw) >= 10:
        date_part = raw[:10].replace(":", ".")
        return date_part
    return raw


def build_art_frame_copy(
    exif: PhotoExifSummary | None,
    settings: ArtFrameSettings,
) -> _FrameCopy:
    """Resolve typography lines with graceful fallback when EXIF metadata is absent."""
    custom_title = settings.custom_title.strip()
    custom_subtitle = settings.custom_subtitle.strip()
    signature = settings.signature.strip()

    camera = _format_camera_title(exif) if settings.show_camera else ""
    lens = (exif.lens_model or "").strip() if (exif is not None and settings.show_lens) else ""
    params = _format_exposure_params(exif) if settings.show_exif_params else ""
    date_str = _format_captured_date(exif) if settings.show_date else ""

    primary_left = custom_title or camera or signature or "PortraitCraft Studio"
    secondary_left = custom_subtitle or lens
    if not secondary_left and not camera and not params:
        secondary_left = "Fine Art Portrait Edition"

    primary_right = params or signature or "PORTRAIT EDITION"
    secondary_right_parts: list[str] = []
    if date_str:
        secondary_right_parts.append(date_str)
    if signature and signature != primary_left and signature != primary_right:
        secondary_right_parts.append(signature)
    elif not secondary_right_parts and params and not signature:
        secondary_right_parts.append("PortraitCraft Studio")
    secondary_right = "  ·  ".join(secondary_right_parts)

    return _FrameCopy(
        primary_left=primary_left,
        secondary_left=secondary_left,
        primary_right=primary_right,
        secondary_right=secondary_right,
    )


def _rgb_tuple_to_float(color: tuple[int, int, int]) -> np.ndarray:
    return np.asarray(color, dtype=np.float32) / 255.0


def apply_art_frame(
    image: WorkingImage,
    exif_summary: PhotoExifSummary | None,
    settings: ArtFrameSettings,
) -> WorkingImage:
    """Render a gallery/minimal/film-strip EXIF art frame while keeping photo pixels in float32."""
    if not settings.enabled or settings.style == "none":
        return image

    w, h = image.size
    short_side = max(120, min(w, h))
    scale = float(np.clip(settings.border_scale, 0.6, 1.6))
    style = settings.style

    if style == "film_strip":
        pad_side = 0
        pad_top = 0
        footer_h = max(68, int(round(short_side * 0.135 * scale)))
        bg_rgb = (18, 20, 24)
        primary_fg = (244, 246, 250)
        secondary_fg = (158, 166, 178)
        divider_fg = (74, 82, 96)
        accent_dot = (232, 68, 56)
        inner_border_rgb: tuple[int, int, int] | None = None
        drop_shadow = False
    elif style == "dark_minimal":
        pad_side = max(24, int(round(short_side * 0.052 * scale)))
        pad_top = pad_side
        footer_h = max(84, int(round(short_side * 0.155 * scale)))
        bg_rgb = (15, 17, 21)
        primary_fg = (242, 244, 248)
        secondary_fg = (152, 160, 174)
        divider_fg = (64, 71, 84)
        accent_dot = (212, 168, 102)
        inner_border_rgb = (56, 61, 72)
        drop_shadow = False
    else:  # gallery_white
        pad_side = max(26, int(round(short_side * 0.056 * scale)))
        pad_top = pad_side
        footer_h = max(88, int(round(short_side * 0.165 * scale)))
        bg_rgb = (250, 250, 248)
        primary_fg = (26, 28, 33)
        secondary_fg = (118, 123, 134)
        divider_fg = (208, 212, 219)
        accent_dot = (206, 54, 48)
        inner_border_rgb = (232, 232, 228)
        drop_shadow = True

    canvas_w = w + pad_side * 2
    canvas_h = h + pad_top + footer_h

    # Render background, optional subtle gallery drop shadow, and typography in 8-bit Pillow,
    # then paste exact float32 photo pixels into the photo window so 16-bit tonal precision is preserved.
    canvas_pil = Image.new("RGB", (canvas_w, canvas_h), bg_rgb)
    if drop_shadow and pad_side >= 16:
        shadow_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow_layer)
        offset = max(2, int(round(pad_side * 0.14)))
        blur_r = max(4, int(round(pad_side * 0.28)))
        shadow_draw.rectangle(
            (pad_side + offset, pad_top + offset, pad_side + w + offset, pad_top + h + offset),
            fill=(0, 0, 0, 38),
        )
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=blur_r))
        canvas_pil = Image.alpha_composite(canvas_pil.convert("RGBA"), shadow_layer).convert("RGB")

    draw = ImageDraw.Draw(canvas_pil)
    if inner_border_rgb is not None:
        draw.rectangle(
            (pad_side - 1, pad_top - 1, pad_side + w, pad_top + h),
            outline=inner_border_rgb,
            width=1,
        )
    if style == "film_strip":
        draw.line([(0, h), (canvas_w, h)], fill=(54, 59, 70), width=max(1, int(round(footer_h * 0.015))))

    copy = build_art_frame_copy(exif_summary, settings)
    primary_size = max(14, int(round(min(footer_h * 0.225, canvas_w * 0.0235))))
    right_primary_size = max(13, int(round(min(footer_h * 0.205, canvas_w * 0.0205))))
    secondary_size = max(11, int(round(min(footer_h * 0.16, canvas_w * 0.0165))))
    font_bold = _load_font(primary_size, bold=True)
    font_right_bold = _load_font(right_primary_size, bold=True)
    font_reg = _load_font(secondary_size, bold=False)

    margin_x = max(pad_side, int(round(canvas_w * 0.038)))
    footer_top = pad_top + h
    footer_center_y = footer_top + footer_h // 2
    usable_w = max(120, canvas_w - margin_x * 2)
    sep_reserve = max(24, int(round(footer_h * 0.28)))

    dot_r = max(4, int(round(primary_size * 0.24))) if style == "film_strip" else 0
    dot_gap = dot_r * 2 + max(8, int(round(primary_size * 0.42))) if dot_r > 0 else 0

    # Measure natural widths so complete EXIF telemetry never truncates unnecessarily.
    nat_rw1, _ = _text_size(draw, copy.primary_right, font_right_bold)
    nat_rw2, _ = _text_size(draw, copy.secondary_right, font_reg)
    right_needed = max(nat_rw1, nat_rw2)
    right_max_w = min(int(usable_w * 0.52), max(int(usable_w * 0.36), right_needed + 6))
    left_max_w = max(80, usable_w - right_max_w - sep_reserve)

    left_main = _truncate_text(draw, copy.primary_left, font_bold, max(40, left_max_w - dot_gap))
    left_sub = _truncate_text(draw, copy.secondary_left, font_reg, max(40, left_max_w - dot_gap))
    right_main = _truncate_text(draw, copy.primary_right, font_right_bold, max(40, right_max_w))
    right_sub = _truncate_text(draw, copy.secondary_right, font_reg, max(40, right_max_w))

    lw1, lh1 = _text_size(draw, left_main, font_bold)
    _, lh2 = _text_size(draw, left_sub, font_reg)
    rw1, rh1 = _text_size(draw, right_main, font_right_bold)
    rw2, rh2 = _text_size(draw, right_sub, font_reg)
    line_gap = max(4, int(round(footer_h * 0.08)))

    left_block_h = lh1 + (line_gap + lh2 if left_sub else 0)
    left_y = footer_center_y - left_block_h // 2
    text_x = margin_x + dot_gap
    if dot_r > 0:
        dot_cx = margin_x + dot_r
        dot_cy = left_y + lh1 // 2 + 1
        draw.ellipse(
            (dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r),
            fill=accent_dot,
        )
    draw.text((text_x, left_y), left_main, fill=primary_fg, font=font_bold)
    if left_sub:
        draw.text((text_x, left_y + lh1 + line_gap), left_sub, fill=secondary_fg, font=font_reg)

    right_block_h = rh1 + (line_gap + rh2 if right_sub else 0)
    right_y = footer_center_y - right_block_h // 2
    right_edge_x = canvas_w - margin_x
    draw.text((right_edge_x - rw1, right_y), right_main, fill=primary_fg, font=font_right_bold)
    if right_sub:
        draw.text((right_edge_x - rw2, right_y + rh1 + line_gap), right_sub, fill=secondary_fg, font=font_reg)

    # Subtle vertical separator bar between left camera block and right EXIF telemetry block.
    right_block_w = max(rw1, rw2)
    sep_x = right_edge_x - right_block_w - max(18, int(round(footer_h * 0.24)))
    if sep_x > text_x + lw1 + 16:
        sep_half_h = max(12, int(round(max(left_block_h, right_block_h) * 0.44)))
        draw.line(
            [(sep_x, footer_center_y - sep_half_h), (sep_x, footer_center_y + sep_half_h)],
            fill=divider_fg,
            width=max(1, int(round(footer_h * 0.015))),
        )

    out_rgb = np.asarray(canvas_pil, dtype=np.float32) / 255.0
    out_rgb[pad_top : pad_top + h, pad_side : pad_side + w] = image.rgb
    return WorkingImage(np.ascontiguousarray(out_rgb))


def _draw_pill_badge_rgba(
    overlay: Image.Image,
    text: str,
    *,
    x: int,
    y: int,
    align: Literal["left", "right"] = "left",
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    bg_rgba: tuple[int, int, int, int],
    fg_rgb: tuple[int, int, int],
) -> Image.Image:
    layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    tw, th = _text_size(draw, text, font)
    pad_x = max(12, int(round(th * 0.85)))
    pad_y = max(6, int(round(th * 0.42)))
    pill_w = tw + pad_x * 2
    pill_h = th + pad_y * 2
    left = x if align == "left" else x - pill_w
    right = left + pill_w
    bottom = y + pill_h
    radius = pill_h // 2
    draw.rounded_rectangle(
        (left, y, right, bottom),
        radius=radius,
        fill=bg_rgba,
        outline=(255, 255, 255, 72),
        width=1,
    )
    draw.text((left + pad_x, y + pad_y - 1), text, fill=(*fg_rgb, 255), font=font)
    return Image.alpha_composite(overlay, layer)


_PROMO_COPY = {
    "en": ("Before", "After", "Portrait Craft · Before and after", "16-bit non-destructive retouching"),
    "zh-CN": ("修前", "精修", "Portrait Craft · 人像精修对比", "16 位无损人像精修"),
    "ja": ("補正前", "補正後", "Portrait Craft · ポートレート比較", "16 ビット非破壊レタッチ"),
}


def _covers_text(font: ImageFont.FreeTypeFont | ImageFont.ImageFont, text: str) -> bool:
    """Compare rasterized glyphs against .notdef. A nonzero advance alone includes tofu."""
    try:
        missing = bytes(font.getmask("\U0010ffff", mode="L"))
        for char in set(text):
            if char.isspace():
                continue
            glyph = bytes(font.getmask(char, mode="L"))
            if not any(glyph) or glyph == missing:
                return False
    except (UnicodeError, OSError, ValueError):
        return False
    return True


def _promo_font(
    size: int, text: str, *, bold: bool, locale: Locale
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont | None:
    japanese = ("C:/Windows/Fonts/YuGothB.ttc", "C:/Windows/Fonts/meiryo.ttc",
                "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc")
    candidates = _BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES
    if locale == "ja":
        candidates = japanese + candidates
    for candidate in candidates:
        if not Path(candidate).is_file():
            continue
        try:
            font = ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
        if _covers_text(font, text):
            return font
    default = ImageFont.load_default()
    return default if _covers_text(default, text) else None


def build_before_after_promo(
    before: WorkingImage,
    after: WorkingImage,
    *,
    layout: BeforeAfterLayout = "split_vertical",
    exif_summary: PhotoExifSummary | None = None,
    signature: str = "",
    locale: Locale | None = None,
) -> WorkingImage:
    """Build a social-ready Before/After comparison promo image while preserving float32/16-bit precision."""
    if before.size != after.size:
        before_rgb = np.clip(
            cv2.resize(before.rgb, after.size, interpolation=cv2.INTER_AREA),
            0.0,
            1.0,
        ).astype(np.float32)
    else:
        before_rgb = before.rgb
    after_rgb = after.rgb

    w, h = after.size
    short_side = max(160, min(w, h))
    badge_size = max(14, int(round(short_side * 0.028)))
    title_size = max(14, int(round(short_side * 0.025)))
    subtitle_size = max(12, int(round(short_side * 0.020)))
    left_label = signature.strip() or _format_camera_title(exif_summary)
    right_label = _format_exposure_params(exif_summary)
    if locale is None:
        # Preserve the original mixed-language artwork for previously saved recipes.
        before_label, after_label = "修前 BEFORE", "精修 AFTER"
        left_label = left_label or "PortraitCraft 商业人像前后对比"
        right_label = right_label or "16-bit 非破坏性光学精修 · PortraitCraft Studio"
        badge_font = _load_font(badge_size, bold=True)
        footer_font_bold = _load_font(title_size, bold=True)
        footer_font_reg = _load_font(subtitle_size)
    else:
        before_label, after_label, title, subtitle = _PROMO_COPY.get(locale, _PROMO_COPY["en"])
        badge_font = _promo_font(badge_size, before_label + after_label, bold=True, locale=locale)
        if badge_font is None:
            before_label, after_label = _PROMO_COPY["en"][:2]
            badge_font = _load_font(badge_size, bold=True)
        left_label = left_label or title
        right_label = right_label or subtitle
        footer_font_bold = _promo_font(title_size, left_label, bold=True, locale=locale)
        footer_font_reg = _promo_font(subtitle_size, right_label, bold=False, locale=locale)
        if footer_font_bold is None:
            left_label = _PROMO_COPY["en"][2]
            footer_font_bold = _load_font(title_size, bold=True)
        if footer_font_reg is None:
            right_label = _PROMO_COPY["en"][3]
            footer_font_reg = _load_font(subtitle_size)

    bg_color = np.array([18.0 / 255.0, 20.0 / 255.0, 24.0 / 255.0], dtype=np.float32)

    if layout == "side_by_side":
        gap = max(10, int(round(short_side * 0.018)))
        pad = max(18, int(round(short_side * 0.032)))
        footer_h = max(56, int(round(short_side * 0.095)))
        canvas_w = pad * 2 + w * 2 + gap
        canvas_h = pad + h + footer_h

        out_rgb = np.empty((canvas_h, canvas_w, 3), dtype=np.float32)
        out_rgb[:, :] = bg_color
        out_rgb[pad : pad + h, pad : pad + w] = before_rgb
        out_rgb[pad : pad + h, pad + w + gap : pad + w + gap + w] = after_rgb

        overlay = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        margin = max(12, int(round(short_side * 0.024)))
        overlay = _draw_pill_badge_rgba(
            overlay,
            before_label,
            x=pad + margin,
            y=pad + margin,
            align="left",
            font=badge_font,
            bg_rgba=(16, 18, 24, 178),
            fg_rgb=(235, 238, 244),
        )
        overlay = _draw_pill_badge_rgba(
            overlay,
            after_label,
            x=pad + w + gap + w - margin,
            y=pad + margin,
            align="right",
            font=badge_font,
            bg_rgba=(22, 128, 102, 198),
            fg_rgb=(250, 252, 252),
        )
    else:
        footer_h = max(54, int(round(short_side * 0.092)))
        canvas_w = w
        canvas_h = h + footer_h
        split_x = w // 2

        out_rgb = np.empty((canvas_h, canvas_w, 3), dtype=np.float32)
        out_rgb[:, :] = bg_color
        out_rgb[:h, :split_x] = before_rgb[:, :split_x]
        out_rgb[:h, split_x:w] = after_rgb[:, split_x:w]

        overlay = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        line_w = max(2, int(round(short_side * 0.003)))
        draw.line([(split_x, 0), (split_x, h)], fill=(255, 255, 255, 255), width=line_w)
        knob_r = max(11, int(round(short_side * 0.022)))
        cy = h // 2
        draw.ellipse(
            (split_x - knob_r, cy - knob_r, split_x + knob_r, cy + knob_r),
            fill=(20, 24, 30, 255),
            outline=(255, 255, 255, 255),
            width=max(2, line_w),
        )
        arrow_span = max(4, knob_r // 2)
        draw.polygon(
            [(split_x - arrow_span - 2, cy), (split_x - 3, cy - arrow_span // 2), (split_x - 3, cy + arrow_span // 2)],
            fill=(255, 255, 255, 255),
        )
        draw.polygon(
            [(split_x + arrow_span + 2, cy), (split_x + 3, cy - arrow_span // 2), (split_x + 3, cy + arrow_span // 2)],
            fill=(255, 255, 255, 255),
        )

        margin = max(14, int(round(short_side * 0.026)))
        overlay = _draw_pill_badge_rgba(
            overlay,
            before_label,
            x=margin,
            y=margin,
            align="left",
            font=badge_font,
            bg_rgba=(16, 18, 24, 178),
            fg_rgb=(235, 238, 244),
        )
        overlay = _draw_pill_badge_rgba(
            overlay,
            after_label,
            x=w - margin,
            y=margin,
            align="right",
            font=badge_font,
            bg_rgba=(22, 128, 102, 198),
            fg_rgb=(250, 252, 252),
        )

    draw = ImageDraw.Draw(overlay)
    footer_top = canvas_h - footer_h
    footer_mid_y = footer_top + footer_h // 2
    text_margin = max(18, int(round(canvas_w * 0.032)))
    left_label = _truncate_text(draw, left_label, footer_font_bold, int(canvas_w * 0.48))
    right_label = _truncate_text(draw, right_label, footer_font_reg, int(canvas_w * 0.44))
    _, lh = _text_size(draw, left_label, footer_font_bold)
    rw, rh = _text_size(draw, right_label, footer_font_reg)

    draw.text((text_margin, footer_mid_y - lh // 2), left_label, fill=(242, 245, 249, 255), font=footer_font_bold)
    draw.text((canvas_w - text_margin - rw, footer_mid_y - rh // 2), right_label, fill=(158, 166, 178, 255), font=footer_font_reg)

    ov_arr = np.asarray(overlay, dtype=np.float32) / 255.0
    ov_alpha = ov_arr[:, :, 3:4]
    composited = out_rgb * (1.0 - ov_alpha) + ov_arr[:, :, :3] * ov_alpha
    return WorkingImage(np.ascontiguousarray(np.clip(composited, 0.0, 1.0), dtype=np.float32))
