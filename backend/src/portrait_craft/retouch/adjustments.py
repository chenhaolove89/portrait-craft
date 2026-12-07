"""Apply the same tone, color, and detail adjustments in preview and export."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.edit_settings import ColorAdjustments, DetailAdjustments, EditSettings
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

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
    hsl = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2HLS)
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
    return np.rint(cv2.cvtColor(hsl, cv2.COLOR_HLS2RGB) * 255).astype(np.uint8)


def _adjust_color(image: RGBImage, settings: ColorAdjustments) -> RGBImage:
    if settings == _NEUTRAL_COLOR:
        return image

    output = np.empty_like(image)
    for top in range(0, image.shape[0], 192):
        tile = image[top : top + 192]
        lab = rgb_to_lab(tile)
        light, red, yellow = lab.transpose(2, 0, 1)
        light[:] = _adjust_tone(light, settings)
        weight = smoothstep(light, 2, 22) * (1 - 0.50 * smoothstep(light, 90, 100))
        red += (10 * settings.tint + 2.5 * settings.temperature) * weight
        yellow += 20 * settings.temperature * weight
        tile = lab_to_rgb(lab)
        if settings.hsl or settings.vibrance or settings.saturation:
            tile = _adjust_hsl(tile, settings)
        output[top : top + 192] = tile
    return output


def _adjust_detail(image: RGBImage, settings: DetailAdjustments) -> RGBImage:
    if settings == _NEUTRAL_DETAIL:
        return image

    lab = rgb_to_lab(image)
    light = lab[:, :, 0].copy()
    if settings.noise_reduction:
        softened = cv2.bilateralFilter(light, 7, 5.5, 2.0)
        light += settings.noise_reduction * (softened - light)
    if settings.clarity:
        radius = max(2.0, min(image.shape[:2]) * 0.004)
        local = cv2.GaussianBlur(light, (0, 0), radius)
        light += settings.clarity * 0.55 * np.clip(light - local, -15.0, 15.0)
    if settings.sharpening:
        soft = cv2.GaussianBlur(light, (0, 0), 0.95)
        fine = np.clip(light - soft, -7, 7)
        light += settings.sharpening * fine * smoothstep(np.abs(fine), 0.35, 2.0)
    if settings.grain:
        grain = np.random.default_rng(42).standard_normal(light.shape, dtype=np.float32)
        light += grain * (settings.grain * 2.4)
    lab[:, :, 0] = np.clip(light, 0, 100)
    return lab_to_rgb(lab)


def apply_adjustments(
    image: Image.Image,
    settings: EditSettings,
    subject_matte: Callable[[RGBImage], NDArray[np.float32]],
) -> Image.Image:
    global_color, subject, background, detail = (
        settings.color, settings.subject, settings.background, settings.detail
    )
    if global_color == subject == background == _NEUTRAL_COLOR and detail == _NEUTRAL_DETAIL:
        return image

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    graded = _adjust_color(rgb, global_color)
    if subject != _NEUTRAL_COLOR or background != _NEUTRAL_COLOR:
        matte = subject_matte(rgb)
        foreground = _adjust_color(graded, subject)
        backdrop = _adjust_color(graded, background)
        blended = np.empty_like(graded)
        for top in range(0, rgb.shape[0], 192):
            alpha = matte[top : top + 192, :, None]
            fg, bg = foreground[top : top + 192], backdrop[top : top + 192]
            blended[top : top + 192] = np.rint(fg * alpha + bg * (1 - alpha)).astype(np.uint8)
        graded = blended
    return Image.fromarray(_adjust_detail(graded, detail))
