"""Apply the same tone, color, and detail adjustments in preview and export."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.edit_settings import ColorAdjustments, DetailAdjustments, EditSettings
from portrait_craft.core.luts import CubeLUT, apply_lut_float
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.tonal_math import (
    lab_to_rgb,
    lab_to_rgb_float,
    rgb_to_lab,
    rgb_to_lab_float,
    smoothstep,
)

_NEUTRAL_COLOR = ColorAdjustments()
_NEUTRAL_DETAIL = DetailAdjustments()
_CURVE_INPUT = np.linspace(0.0, 1.0, 5, dtype=np.float32)
_HUE_RANGES = {
    "red": (0, 31), "orange": (30, 31), "yellow": (59, 35), "green": (120, 55),
    "aqua": (180, 39), "blue": (226, 42), "purple": (276, 37), "magenta": (323, 39),
}


def _adjust_tone(light: NDArray[np.float32], settings: ColorAdjustments) -> NDArray[np.float32]:
    level = light / 100
    linear = np.where(level > 0.08, ((level + 0.16) / 1.16) ** 3, light / 903.3)
    exposed = np.clip(linear * (2**settings.exposure), 0, 1)
    level = np.where(exposed > 0.008856, 1.16 * np.cbrt(exposed) - 0.16, exposed * 9.033)
    level = (level - 0.5) * (2**settings.contrast) + 0.5
    level += 0.28 * settings.shadows * (1 - smoothstep(level, 0.02, 0.64))
    level += 0.27 * settings.highlights * smoothstep(level, 0.37, 0.98)
    level += 0.17 * settings.blacks * (1 - smoothstep(level, 0.0, 0.28))
    level += 0.17 * settings.whites * smoothstep(level, 0.71, 1.0)
    normalized = np.clip((level - settings.black_point) / (settings.white_point - settings.black_point), 0, 1)
    normalized = normalized ** (1 / settings.gamma)
    return (np.interp(normalized, _CURVE_INPUT, settings.curve) * 100).astype(np.float32)


def _adjust_hsl(image: RGBImage, settings: ColorAdjustments) -> RGBImage:
    scale = 1.0 if image.dtype == np.float32 else 255.0
    hsl = cv2.cvtColor(image.astype(np.float32) / scale, cv2.COLOR_RGB2HLS)
    hue, light, saturation = hsl.transpose(2, 0, 1)
    original_hue = hue.copy()
    original_saturation = saturation.copy()
    chroma = smoothstep(original_saturation, 0.025, 0.18)
    for band_name, band in settings.hsl.items():
        center, width = _HUE_RANGES[band_name]
        distance = np.abs((original_hue - center + 180) % 360 - 180)
        influence = (1 - smoothstep(distance, 0, width)) * chroma
        if band.saturation_limit < 1:
            influence *= 1 - smoothstep(
                original_saturation, band.saturation_limit - 0.15, band.saturation_limit,
            )
        hue += influence * band.hue
        light += 0.32 * influence * band.lightness
        saturation += 0.65 * influence * band.saturation

    saturation *= 1 + settings.saturation + 0.7 * settings.vibrance * (1 - saturation)
    np.mod(hue, 360, out=hue)
    np.clip(light, 0, 1, out=light)
    np.clip(saturation, 0, 1, out=saturation)
    rgb = cv2.cvtColor(hsl, cv2.COLOR_HLS2RGB)
    if image.dtype == np.float32:
        return rgb.astype(np.float32)
    return np.rint(rgb * 255).astype(np.uint8)


def _adjust_color(image: RGBImage, settings: ColorAdjustments) -> RGBImage:
    if settings == _NEUTRAL_COLOR:
        return image

    floating = image.dtype == np.float32
    to_lab = rgb_to_lab_float if floating else rgb_to_lab
    from_lab = lab_to_rgb_float if floating else lab_to_rgb
    output = np.empty_like(image)
    for top in range(0, image.shape[0], 192):
        tile = image[top : top + 192]
        lab = to_lab(tile)
        light, red, yellow = lab.transpose(2, 0, 1)
        light[:] = _adjust_tone(light, settings)
        weight = smoothstep(light, 2, 22) * (1 - 0.50 * smoothstep(light, 90, 100))
        red += (10 * settings.tint + 2.5 * settings.temperature) * weight
        yellow += 20 * settings.temperature * weight
        tile = from_lab(lab)
        if settings.hsl or settings.vibrance or settings.saturation:
            tile = _adjust_hsl(tile, settings)
        output[top : top + 192] = tile
    return output


def _adjust_detail(
    image: RGBImage,
    settings: DetailAdjustments,
    *,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> RGBImage:
    if settings == _NEUTRAL_DETAIL:
        return image

    floating = image.dtype == np.float32
    lab = rgb_to_lab_float(image) if floating else rgb_to_lab(image)
    light = lab[:, :, 0].copy()
    ref_w, ref_h = reference_size if reference_size is not None else (image.shape[1], image.shape[0])
    if settings.noise_reduction:
        softened = cv2.bilateralFilter(light, 7, 5.5, 2.0)
        light += settings.noise_reduction * (softened - light)
    if settings.clarity:
        radius = max(2.0, min(ref_h, ref_w) * 0.004)
        local = cv2.GaussianBlur(light, (0, 0), radius)
        light += settings.clarity * 0.55 * np.clip(light - local, -15.0, 15.0)
    if settings.sharpening:
        soft = cv2.GaussianBlur(light, (0, 0), 0.95)
        fine = np.clip(light - soft, -7, 7)
        light += settings.sharpening * fine * smoothstep(np.abs(fine), 0.35, 2.0)
    if settings.grain:
        if reference_size is not None and (ref_w, ref_h) != (image.shape[1], image.shape[0]):
            full_grain = np.random.default_rng(42).standard_normal((ref_h, ref_w), dtype=np.float32)
            ox, oy = origin
            grain = full_grain[oy : oy + image.shape[0], ox : ox + image.shape[1]]
        else:
            grain = np.random.default_rng(42).standard_normal(light.shape, dtype=np.float32)
        light += grain * (settings.grain * 2.4)
    lab[:, :, 0] = np.clip(light, 0, 100)
    return lab_to_rgb_float(lab) if floating else lab_to_rgb(lab)


def _adjust_clothing(
    rgb: RGBImage,
    settings: ColorAdjustments,
    matte: NDArray[np.float32] | None,
) -> RGBImage:
    if matte is None or not np.any(matte):
        return rgb
    if matte.shape != rgb.shape[:2] or not np.all(np.isfinite(matte)):
        raise ValueError("Clothing matte must be finite and match the source dimensions.")
    output = rgb.copy()
    for top in range(0, rgb.shape[0], 192):
        tile = rgb[top : top + 192]
        alpha = np.clip(matte[top : top + 192, :, None], 0, 1)
        adjusted = _adjust_color(tile, settings)
        mixed = adjusted * alpha + tile * (1 - alpha)
        output[top : top + 192] = (
            mixed if rgb.dtype == np.float32 else np.rint(mixed).astype(np.uint8)
        )
    return output


def _blur_background(
    rgb: RGBImage,
    matte: NDArray[np.float32],
    amount: float,
    *,
    reference_size: tuple[int, int] | None = None,
) -> RGBImage:
    """Blur overlapping tiles without allocating a full-size second image."""
    if matte.shape != rgb.shape[:2] or not np.all(np.isfinite(matte)):
        raise ValueError("Person matte must be finite and match the source dimensions.")
    height, width = rgb.shape[:2]
    ref_w, ref_h = reference_size if reference_size is not None else (width, height)
    sigma = min(80.0, max(0.35, min(ref_h, ref_w) * 0.015 * amount))
    padding = max(8, int(np.ceil(sigma * 3.5)))
    output = rgb.copy()
    for top in range(0, height, 384):
        bottom = min(height, top + 384)
        pad_top, pad_bottom = max(0, top - padding), min(height, bottom + padding)
        for left in range(0, width, 384):
            right = min(width, left + 384)
            pad_left, pad_right = max(0, left - padding), min(width, right + padding)
            padded = rgb[pad_top:pad_bottom, pad_left:pad_right]
            blurred = cv2.GaussianBlur(
                padded, (0, 0), sigmaX=sigma, sigmaY=sigma,
                borderType=cv2.BORDER_REFLECT101,
            )
            y, x = top - pad_top, left - pad_left
            tile = padded[y : y + bottom - top, x : x + right - left]
            blur_tile = blurred[y : y + bottom - top, x : x + right - left]
            alpha = np.clip(matte[top:bottom, left:right, None], 0, 1)
            mixed = tile * alpha + blur_tile * (1 - alpha)
            output[top:bottom, left:right] = (
                mixed if rgb.dtype == np.float32 else np.rint(mixed).astype(np.uint8)
            )
    return output


def _apply_adjustment_array(
    rgb: np.ndarray,
    settings: EditSettings,
    subject_matte: Callable[[RGBImage], NDArray[np.float32]],
    clothing_matte: Callable[[RGBImage], NDArray[np.float32] | None] | None,
    lut: CubeLUT | None,
    *,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    graded = _adjust_color(rgb, settings.color)
    matte: NDArray[np.float32] | None = None
    analysis_view: RGBImage | None = None
    if settings.subject != _NEUTRAL_COLOR or settings.background != _NEUTRAL_COLOR:
        analysis_view = rgb if rgb.dtype == np.uint8 else np.rint(rgb * 255).astype(np.uint8)
        matte = subject_matte(analysis_view)
        foreground = _adjust_color(graded, settings.subject)
        backdrop = _adjust_color(graded, settings.background)
        blended = np.empty_like(graded)
        for top in range(0, rgb.shape[0], 192):
            alpha = matte[top : top + 192, :, None]
            fg, bg = foreground[top : top + 192], backdrop[top : top + 192]
            mixed = fg * alpha + bg * (1 - alpha)
            blended[top : top + 192] = (
                mixed if rgb.dtype == np.float32 else np.rint(mixed).astype(np.uint8)
            )
        graded = blended
    if settings.clothing != _NEUTRAL_COLOR and clothing_matte is not None:
        if analysis_view is None:
            analysis_view = rgb if rgb.dtype == np.uint8 else np.rint(rgb * 255).astype(np.uint8)
        graded = _adjust_clothing(graded, settings.clothing, clothing_matte(analysis_view))
    if settings.lut is not None and settings.lut.strength > 0:
        if lut is None:
            raise ValueError("A validated 3D LUT is required for the selected creative look.")
        if rgb.dtype == np.float32:
            graded = apply_lut_float(graded, lut, settings.lut.strength)
        else:
            graded = np.rint(
                apply_lut_float(graded.astype(np.float32) / 255, lut, settings.lut.strength) * 255
            ).astype(np.uint8)
    if settings.background_blur > 0:
        if matte is None:
            if analysis_view is None:
                analysis_view = rgb if rgb.dtype == np.uint8 else np.rint(rgb * 255).astype(np.uint8)
            matte = subject_matte(analysis_view)
        graded = _blur_background(
            graded,
            matte,
            settings.background_blur,
            reference_size=reference_size,
        )
    from portrait_craft.retouch.local_masks import apply_local_adjustments

    detailed = _adjust_detail(
        graded,
        settings.detail,
        reference_size=reference_size,
        origin=origin,
    )
    return apply_local_adjustments(
        detailed,
        settings.local_adjustments,
        full_size=reference_size,
        origin=origin,
    )


def _is_neutral(settings: EditSettings) -> bool:
    return (
        settings.color == settings.subject == settings.background == settings.clothing == _NEUTRAL_COLOR
        and settings.background_blur == 0
        and (settings.lut is None or settings.lut.strength == 0)
        and settings.detail == _NEUTRAL_DETAIL
        and not settings.local_adjustments
    )


def apply_adjustments(
    image: Image.Image,
    settings: EditSettings,
    subject_matte: Callable[[RGBImage], NDArray[np.float32]],
    *,
    clothing_matte: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    lut: CubeLUT | None = None,
) -> Image.Image:
    if _is_neutral(settings):
        return image
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return Image.fromarray(
        _apply_adjustment_array(rgb, settings, subject_matte, clothing_matte, lut)
    )


def apply_adjustments_float(
    image: NDArray[np.float32],
    settings: EditSettings,
    subject_matte: Callable[[RGBImage], NDArray[np.float32]],
    *,
    clothing_matte: Callable[[RGBImage], NDArray[np.float32] | None] | None = None,
    lut: CubeLUT | None = None,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> NDArray[np.float32]:
    """Apply the same controls to 0..1 float sRGB without intermediate quantization."""
    if _is_neutral(settings):
        return image
    return _apply_adjustment_array(
        image,
        settings,
        subject_matte,
        clothing_matte,
        lut,
        reference_size=reference_size,
        origin=origin,
    ).astype(np.float32)
