"""Source-space, non-destructive composite local masks 2.0 & scale-normalized local texture operators.

Supports:
- 5 geometric/classic masks: brush, linear_gradient, radial_gradient, subject, background
- 8 AI fine-grained semantic masks: face_skin, body_skin, hair, lips, eyes, eyebrows, clothing, sky
- Physical-scale feathering, boolean modifiers (add/subtract/intersect), brush refine, invert,
  luminance & CIE Lab color range masks
- Extended LocalToneAdjustments including whites, blacks, hue_shift, clarity, sharpness, and dehaze
  using deterministic physical-scale 9-tap separable Gaussian kernels matched 1:1 with the desktop
  WebGL2 preview shader so Preview / 1:1 ROI / 16-bit Export satisfy MAE <= 1.0/255.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    InteractiveMaskPrompt,
    LinearGradientMask,
    LocalAdjustment,
    LocalMaskModifier,
    LocalToneAdjustments,
    RadialGradientMask,
    RangeMaskSettings,
)
from portrait_craft.core.framing import Frame
from portrait_craft.retouch.adjustments import _adjust_color, estimate_atmospheric_light
from portrait_craft.retouch.brush import paint_mask
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.semantic_masks import (
    SEMANTIC_LOCAL_MASK_TYPES,
    SemanticMaskContext,
    limit_sky_to_background,
)
from portrait_craft.retouch.tonal_math import (
    lab_to_rgb_float,
    rgb_to_lab,
    rgb_to_lab_float,
    smoothstep,
)

_NEUTRAL_LOCAL = LocalToneAdjustments()


@dataclass(slots=True)
class LocalMaskPreview:
    """Capture an overlay or its input color before this and all subsequent layers."""

    layer_id: str
    mask: NDArray[np.float32] | None = None
    sample_at: tuple[int, int] | None = None
    sample_rgb: tuple[float, float, float] | None = None

    @classmethod
    def for_color(cls, layer_id: str, point: tuple[float, float], frame: Frame) -> LocalMaskPreview:
        # Pointer coordinates span the canvas edges. Resolve the pixel under
        # the pointer first, then undo framing using pixel centre coordinates.
        def center(value: float, size: int) -> float:
            pixel = min(size - 1, math.floor(value * size + 1e-7))
            return pixel / max(1, size - 1)

        fw, fh = frame.framed_size
        nx, ny = frame.framed_to_source_norm(center(point[0], fw), center(point[1], fh))
        w, h = frame.size
        return cls(layer_id, sample_at=(round(nx * (w - 1)), round(ny * (h - 1))))

    def require_sample(self) -> tuple[float, float, float]:
        if self.sample_rgb is None:
            raise ValueError("Could not sample the selected color range.")
        return self.sample_rgb


# Shared 9-tap Gaussian weights (k = -4..+4, sigma_tap = 2.0) — bit-matched with WebGL2 darkroom shader.
GAUSS9_OFFSETS: tuple[int, ...] = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
_RAW_G9 = np.exp(-0.5 * (np.asarray(GAUSS9_OFFSETS, dtype=np.float64) / 2.0) ** 2)
GAUSS9_WEIGHTS: tuple[float, ...] = tuple(float(v) for v in (_RAW_G9 / np.sum(_RAW_G9)))

_SEMANTIC_MASK_TYPES = frozenset((*SEMANTIC_LOCAL_MASK_TYPES, "interactive_ai"))
_SKY_MASK_TYPES = frozenset({"sky"})
_NON_BRUSH_MASK_TYPES: frozenset[str] = frozenset(
    ("linear_gradient", "radial_gradient", "interactive_ai", "subject", "background", *SEMANTIC_LOCAL_MASK_TYPES)
)
_SUBJECT_DEPENDENT_MASK_TYPES: frozenset[str] = frozenset(
    ("subject", "background", "sky", "body_skin", "hair", "clothing")
)


def resolve_local_spatial_sigmas(reference_size: tuple[int, int]) -> dict[str, float]:
    """Compute canonical reference-pixel Gaussian sigmas shared by WebGL2, 1:1 ROI, and 16-bit export."""
    ref_w, ref_h = max(1, int(reference_size[0])), max(1, int(reference_size[1]))
    short_edge = float(min(ref_w, ref_h))
    return {
        "clarity_sigma": float(np.clip(short_edge * 0.0040, 2.0, 24.0)),
        "sharpness_sigma": float(np.clip(short_edge * 0.00085, 0.75, 4.0)),
        "dehaze_sigma": float(np.clip(short_edge * 0.0120, 4.0, 48.0)),
    }


def resolve_local_feather_sigma(feather: float, reference_size: tuple[int, int]) -> float:
    if feather <= 1e-4:
        return 0.0
    short_edge = float(max(1, min(int(reference_size[0]), int(reference_size[1]))))
    return float(np.clip(feather * short_edge * 0.0120, 0.5, 48.0))


def _texture_radius(adj: LocalToneAdjustments, sigmas: dict[str, float]) -> int:
    # The three separable filters run in order. Their support adds up, with
    # the outermost tap at 4 * sigma / 2 and a bilinear sample on each axis.
    return sum(
        math.ceil(2.0 * sigmas[name])
        for name, strength in (
            ("dehaze_sigma", abs(adj.dehaze)),
            ("clarity_sigma", abs(adj.clarity)),
            ("sharpness_sigma", adj.sharpness),
        )
        if strength > 1e-4
    )


def estimate_local_masks_roi_halo(
    layers: list[LocalAdjustment],
    reference_size: tuple[int, int],
    *,
    preview_layer_id: str | None = None,
) -> int:
    """Include feather support for the displayed mask even before its first adjustment."""
    sigmas = resolve_local_spatial_sigmas(reference_size)
    halo = 0
    support = 0
    for layer in reversed(layers):
        if layer_has_active_mask(layer):
            support += _texture_radius(layer.adjustments, sigmas)
        elif layer.id != preview_layer_id:
            continue
        halo = max(halo, support)
        if layer.feather > 1e-4:
            f_sig = resolve_local_feather_sigma(layer.feather, reference_size)
            halo = max(halo, support + math.ceil(f_sig * 4))
        for mod in layer.modifiers:
            if mod.feather > 1e-4:
                mf_sig = resolve_local_feather_sigma(mod.feather, reference_size)
                halo = max(halo, support + math.ceil(mf_sig * 4))
    return min(480, halo)


def _separable_9tap_gaussian_2d(
    field: NDArray[np.float32], sigma_px: float, origin: tuple[int, int] = (0, 0),
) -> NDArray[np.float32]:
    """Exact separable 9-tap bilinear Gaussian matching WebGL2 GL_LINEAR + GL_CLAMP_TO_EDGE."""
    h, w = field.shape
    if sigma_px <= 1e-4 or h <= 1 or w <= 1:
        return field.astype(np.float32, copy=True)
    step = float(sigma_px) * 0.5

    # Compute fractional sample positions in source coordinates. Otherwise
    # moving the preview or crossing a strip can change float32 rounding.
    ox, oy = origin
    xs = np.arange(w, dtype=np.float32) + np.float32(ox)
    horiz = np.zeros((h, w), dtype=np.float32)
    max_x = float(w - 1)
    for k, weight in zip(GAUSS9_OFFSETS, GAUSS9_WEIGHTS, strict=True):
        if k == 0:
            horiz += field * np.float32(weight)
            continue
        pos = np.clip(xs + np.float32(k * step) - np.float32(ox), np.float32(0.0), np.float32(max_x))
        lo = np.floor(pos).astype(np.int32)
        hi = np.minimum(w - 1, lo + 1)
        frac = (pos - lo.astype(np.float32))[None, :]
        sampled = field[:, lo] * (np.float32(1.0) - frac) + field[:, hi] * frac
        horiz += sampled * np.float32(weight)

    # Vertical pass with bilinear interpolation & edge clamping
    ys = np.arange(h, dtype=np.float32) + np.float32(oy)
    out = np.zeros((h, w), dtype=np.float32)
    max_y = float(h - 1)
    for k, weight in zip(GAUSS9_OFFSETS, GAUSS9_WEIGHTS, strict=True):
        if k == 0:
            out += horiz * np.float32(weight)
            continue
        pos = np.clip(ys + np.float32(k * step) - np.float32(oy), np.float32(0.0), np.float32(max_y))
        lo = np.floor(pos).astype(np.int32)
        hi = np.minimum(h - 1, lo + 1)
        frac = (pos - lo.astype(np.float32))[:, None]
        sampled = horiz[lo, :] * (np.float32(1.0) - frac) + horiz[hi, :] * frac
        out += sampled * np.float32(weight)
    return out


def _separable_9tap_gaussian_rgb(
    arr: NDArray[np.float32], sigma_px: float, origin: tuple[int, int],
) -> NDArray[np.float32]:
    out = np.empty_like(arr, dtype=np.float32)
    for ch in range(3):
        out[:, :, ch] = _separable_9tap_gaussian_2d(arr[:, :, ch], sigma_px, origin)
    return out


def layer_has_active_mask(layer: LocalAdjustment) -> bool:
    """Return True if this local adjustment layer contributes visible non-neutral masking."""
    if not layer.visible or layer.opacity <= 0 or layer.adjustments == _NEUTRAL_LOCAL:
        return False
    if layer.mask_type == "interactive_ai":
        prompt = layer.interactive_prompt
        has_prompt = prompt is not None and (bool(prompt.points) or prompt.box is not None)
        return has_prompt or bool(layer.strokes) or bool(layer.modifiers) or layer.invert
    if layer.mask_type in _NON_BRUSH_MASK_TYPES:
        return True
    return bool(layer.strokes) or bool(layer.modifiers) or layer.invert


def _layer_uses_kind(layer: LocalAdjustment, kinds: frozenset[str]) -> bool:
    if layer.mask_type in kinds:
        return True
    return any(mod.kind in kinds for mod in layer.modifiers)


def _active_layers_use(
    layers: list[LocalAdjustment],
    kinds: frozenset[str],
    preview_layer_id: str | None,
) -> bool:
    return any(
        _layer_uses_kind(layer, kinds)
        and (layer.id == preview_layer_id or layer_has_active_mask(layer))
        for layer in layers
    )


def local_layers_need_subject_matte(
    layers: list[LocalAdjustment],
    *,
    preview_layer_id: str | None = None,
) -> bool:
    """Whether a selected or active mask needs a subject/background matte."""
    return _active_layers_use(layers, _SUBJECT_DEPENDENT_MASK_TYPES, preview_layer_id)


def local_layers_need_semantic_context(
    layers: list[LocalAdjustment],
    *,
    preview_layer_id: str | None = None,
) -> bool:
    """Whether a selected or active mask needs AI parsing or point segmentation."""
    return _active_layers_use(layers, _SEMANTIC_MASK_TYPES, preview_layer_id)


def local_layers_need_sky(
    layers: list[LocalAdjustment],
    *,
    preview_layer_id: str | None = None,
) -> bool:
    return _active_layers_use(layers, _SKY_MASK_TYPES, preview_layer_id)


def local_layers_need_dehaze(layers: list[LocalAdjustment]) -> bool:
    return any(layer_has_active_mask(layer) and abs(layer.adjustments.dehaze) > 1e-4 for layer in layers)


def _linear_gradient_mask(
    grad: LinearGradientMask,
    size: tuple[int, int],
    target_size: tuple[int, int],
    origin: tuple[int, int],
) -> NDArray[np.float32]:
    width, height = size
    target_w, target_h = target_size
    ox, oy = origin
    sx = grad.start[0] * max(1, width - 1)
    sy = grad.start[1] * max(1, height - 1)
    ex = grad.end[0] * max(1, width - 1)
    ey = grad.end[1] * max(1, height - 1)
    vx = ex - sx
    vy = ey - sy
    len2 = vx * vx + vy * vy
    if len2 < 1e-6:
        return np.full((target_h, target_w), 0.5, dtype=np.float32)

    xs = (ox + np.arange(target_w, dtype=np.float32))[None, :]
    ys = (oy + np.arange(target_h, dtype=np.float32))[:, None]
    t = np.clip(((xs - sx) * vx + (ys - sy) * vy) / len2, 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)


def _radial_gradient_mask(
    rad: RadialGradientMask,
    size: tuple[int, int],
    target_size: tuple[int, int],
    origin: tuple[int, int],
) -> NDArray[np.float32]:
    width, height = size
    target_w, target_h = target_size
    ox, oy = origin
    cx = rad.center[0] * max(1, width - 1)
    cy = rad.center[1] * max(1, height - 1)
    rx = max(1.0, rad.radii[0] * max(1, width - 1))
    ry = max(1.0, rad.radii[1] * max(1, height - 1))
    theta = math.radians(-rad.angle)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    xs = (ox + np.arange(target_w, dtype=np.float32))[None, :] - cx
    ys = (oy + np.arange(target_h, dtype=np.float32))[:, None] - cy
    u = xs * cos_t - ys * sin_t
    v = xs * sin_t + ys * cos_t
    dist = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
    if rad.feather <= 1e-4:
        return (dist <= 1.0).astype(np.float32)
    inner = max(0.0, 1.0 - rad.feather)
    t = np.clip((dist - inner) / rad.feather, 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)


def _gradient_strips(
    kind: str,
    size: tuple[int, int],
    target_size: tuple[int, int],
    origin: tuple[int, int],
    linear: LinearGradientMask | None,
    radial: RadialGradientMask | None,
) -> Iterator[tuple[slice, NDArray[np.float32]]]:
    """Evaluate gradients in source coordinates, including through a cropped preview."""
    if kind == "linear_gradient":
        draw = partial(_linear_gradient_mask, linear or LinearGradientMask(), size)
    else:
        draw = partial(_radial_gradient_mask, radial or RadialGradientMask(), size)
    w, h = target_size
    ox, oy = origin
    for top in range(0, h, 64):
        height = min(64, h - top)
        yield slice(top, top + height), draw((w, height), (ox, oy + top))


def sample_mask_window(
    mask: NDArray[np.float32],
    target_size: tuple[int, int],
    origin: tuple[int, int],
    sigma: float,
) -> NDArray[np.float32]:
    """Return an independent, paintable mask with the same support as a full-frame blur."""
    w, h = target_size
    x, y = origin
    height, width = mask.shape
    if x < 0 or y < 0 or x + w > width or y + h > height:
        if sigma > 0.25:
            mask = cv2.GaussianBlur(mask, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
        resized = cv2.resize(mask, target_size, interpolation=cv2.INTER_LINEAR)
        return np.clip(resized, 0.0, 1.0, out=resized)

    if sigma <= 0.25:
        # A subsequent brush stroke must never modify the cached prediction.
        return np.clip(mask[y : y + h, x : x + w], 0.0, 1.0)

    # OpenCV uses a radius of up to four sigmas for float32. Only blur
    # that neighbourhood, keeping reflected borders at the actual image edges.
    pad = math.ceil(4 * sigma)
    left, top = max(0, x - pad), max(0, y - pad)
    region = mask[top : y + h + pad, left : x + w + pad]
    blurred = cv2.GaussianBlur(region, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
    window = blurred[y - top : y - top + h, x - left : x - left + w]
    return np.clip(window, 0.0, 1.0, out=window)


def _rasterize_base_kind(
    kind: str,
    size: tuple[int, int],
    target_size: tuple[int, int],
    origin: tuple[int, int],
    *,
    linear_gradient: LinearGradientMask | None,
    radial_gradient: RadialGradientMask | None,
    interactive_prompt: InteractiveMaskPrompt | None = None,
    subject_matte: NDArray[np.float32] | None,
    semantic_ctx: SemanticMaskContext | None,
    feather: float = 0.0,
) -> NDArray[np.float32]:
    target_w, target_h = target_size
    if kind in ("linear_gradient", "radial_gradient"):
        mask = np.empty((target_h, target_w), dtype=np.float32)
        for rows, strip in _gradient_strips(kind, size, target_size, origin, linear_gradient, radial_gradient):
            mask[rows] = strip
        return mask
    if kind == "interactive_ai":
        if (
            semantic_ctx is not None
            and interactive_prompt is not None
            and (interactive_prompt.points or interactive_prompt.box is not None)
        ):
            full_m, _mid, _iou = semantic_ctx.predict_interactive_full(
                interactive_prompt.points,
                interactive_prompt.labels,
                interactive_prompt.box,
            )
            return sample_mask_window(full_m, target_size, origin, resolve_local_feather_sigma(feather, size))
        return np.zeros((target_h, target_w), dtype=np.float32)
    elif kind == "subject":
        if subject_matte is not None and subject_matte.shape == (target_h, target_w):
            mask = np.clip(subject_matte, 0.0, 1.0).astype(np.float32, copy=False)
        elif semantic_ctx is not None:
            mask = semantic_ctx.get_crop("subject").copy()
        else:
            mask = np.zeros((target_h, target_w), dtype=np.float32)
    elif kind == "background":
        if subject_matte is not None and subject_matte.shape == (target_h, target_w):
            mask = (1.0 - subject_matte).astype(np.float32, copy=False)
            np.clip(mask, 0.0, 1.0, out=mask)
        elif semantic_ctx is not None:
            mask = semantic_ctx.get_crop("background").copy()
        else:
            mask = np.ones((target_h, target_w), dtype=np.float32)
    elif kind in SEMANTIC_LOCAL_MASK_TYPES:
        if semantic_ctx is None:
            return np.zeros((target_h, target_w), dtype=np.float32)
        sigma = resolve_local_feather_sigma(feather, size)
        mask = sample_mask_window(semantic_ctx.get_full(kind), target_size, origin, sigma)
        if kind == "sky" and sigma > 0.25:
            # Keep the guard on the base selection. Invert, strokes and
            # boolean modifiers below still have the final say.
            subject = semantic_ctx.subject_matte_full
            if subject is not None:
                x, y = origin
                subject = subject[y : y + target_h, x : x + target_w]
            limit_sky_to_background(mask, subject if subject is not None else subject_matte)
        return mask
    else:
        mask = np.zeros((target_h, target_w), dtype=np.float32)

    if feather > 1e-4 and kind != "brush":
        sigma = resolve_local_feather_sigma(feather, size)
        if sigma > 0.25:
            mask = cv2.GaussianBlur(mask, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
            np.clip(mask, 0.0, 1.0, out=mask)
    return mask


def compute_range_mask_weight(
    rgb: RGBImage,
    range_mask: RangeMaskSettings,
) -> NDArray[np.float32] | None:
    """Compute a smooth [0, 1] luminance or CIE Lab color range limiter for a local mask."""
    if range_mask.mode == "none":
        return None

    floating = rgb.dtype == np.float32
    if range_mask.mode == "luminance":
        arr = rgb if floating else (rgb.astype(np.float32) / 255.0)
        luma = (
            (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]) * 100.0
        ).astype(np.float32)
        min_l = float(range_mask.min_luma)
        max_l = float(range_mask.max_luma)
        feather = max(2.5, float(range_mask.smoothness) * 0.62)
        if min_l <= 0.0:
            low_w = np.ones_like(luma, dtype=np.float32)
        else:
            low_w = smoothstep(luma, min_l - feather, min_l + feather)
        if max_l >= 100.0:
            high_w = np.ones_like(luma, dtype=np.float32)
        else:
            high_w = 1.0 - smoothstep(luma, max_l - feather, max_l + feather)
        return np.clip(low_w * high_w, 0.0, 1.0).astype(np.float32)

    lab = rgb_to_lab_float(rgb) if floating else rgb_to_lab(rgb)
    target_pixel = np.array([[list(range_mask.target_rgb)]], dtype=np.float32)
    target_lab = rgb_to_lab_float(target_pixel)[0, 0]

    dl = lab[:, :, 0] - float(target_lab[0])
    da = lab[:, :, 1] - float(target_lab[1])
    db = lab[:, :, 2] - float(target_lab[2])
    delta_e = np.sqrt(0.32 * dl * dl + da * da + db * db).astype(np.float32)

    radius = 4.0 + float(range_mask.tolerance) * 0.68
    soft = max(2.0, radius * (0.14 + 0.86 * (float(range_mask.smoothness) / 100.0)))
    inner = max(0.0, radius - soft * 0.5)
    outer = radius + soft * 0.5
    return np.clip(1.0 - smoothstep(delta_e, inner, outer), 0.0, 1.0).astype(np.float32)


def _combine_mask(
    mask: NDArray[np.float32], sub: NDArray[np.float32], mod: LocalMaskModifier,
) -> None:
    # Both arrays are private to rasterization. In particular, a crop of a
    # semantic prediction has already been detached from its cache.
    if mod.invert:
        np.subtract(1.0, sub, out=sub)
    if mod.op == "add":
        for top in range(0, mask.shape[0], 192):
            rows = slice(top, top + 192)
            mask[rows] += (1.0 - mask[rows]) * sub[rows]
    else:
        if mod.op == "subtract":
            np.subtract(1.0, sub, out=sub)
        mask *= sub
    np.clip(mask, 0.0, 1.0, out=mask)


def _apply_boolean_modifier(
    mask: NDArray[np.float32],
    mod: LocalMaskModifier,
    size: tuple[int, int],
    target_size: tuple[int, int],
    origin: tuple[int, int],
    *,
    subject_matte: NDArray[np.float32] | None,
    semantic_ctx: SemanticMaskContext | None,
) -> NDArray[np.float32]:
    if mod.kind in ("linear_gradient", "radial_gradient"):
        for rows, strip in _gradient_strips(
            mod.kind, size, target_size, origin, mod.linear_gradient, mod.radial_gradient,
        ):
            _combine_mask(mask[rows], strip, mod)
        return mask

    sub = _rasterize_base_kind(
        mod.kind,
        size,
        target_size,
        origin,
        linear_gradient=mod.linear_gradient,
        radial_gradient=mod.radial_gradient,
        interactive_prompt=mod.interactive_prompt,
        subject_matte=subject_matte,
        semantic_ctx=semantic_ctx,
        feather=mod.feather,
    )
    _combine_mask(mask, sub, mod)
    return mask


def rasterize_local_mask(
    layer: LocalAdjustment,
    size: tuple[int, int],
    *,
    crop_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    subject_matte: NDArray[np.float32] | None = None,
    source_rgb: RGBImage | None = None,
    semantic_ctx: SemanticMaskContext | None = None,
) -> NDArray[np.float32]:
    """Rasterize composite local mask: base shape/8-class semantic matte + modifiers + strokes + invert + range mask."""
    width, height = size
    target_w, target_h = crop_size if crop_size is not None else size
    if width <= 0 or height <= 0 or target_w <= 0 or target_h <= 0:
        raise ValueError("Mask dimensions must be positive.")

    mask = _rasterize_base_kind(
        layer.mask_type,
        size,
        (target_w, target_h),
        origin,
        linear_gradient=layer.linear_gradient,
        radial_gradient=layer.radial_gradient,
        interactive_prompt=layer.interactive_prompt,
        subject_matte=subject_matte,
        semantic_ctx=semantic_ctx,
        feather=layer.feather,
    )

    for mod in layer.modifiers:
        mask = _apply_boolean_modifier(
            mask,
            mod,
            size,
            (target_w, target_h),
            origin,
            subject_matte=subject_matte,
            semantic_ctx=semantic_ctx,
        )

    # Every mask type supports boolean brush add/erase refinements in source space.
    if layer.strokes:
        paint_mask(mask, layer.strokes, size, origin=origin)

    if layer.invert:
        np.subtract(1.0, mask, out=mask)

    if source_rgb is not None and layer.range_mask.mode != "none":
        for top in range(0, target_h, 192):
            rows = slice(top, top + 192)
            if not np.any(mask[rows]):
                continue
            weight = compute_range_mask_weight(source_rgb[rows], layer.range_mask)
            if weight is not None and weight.shape == mask[rows].shape:
                mask[rows] *= weight

    mask *= np.float32(layer.opacity)
    return np.clip(mask, 0.0, 1.0, out=mask)


def _apply_local_hue_shift(rgb_f: NDArray[np.float32], hue_shift_deg: float) -> NDArray[np.float32]:
    if abs(hue_shift_deg) <= 1e-4:
        return rgb_f
    hls = cv2.cvtColor(np.clip(rgb_f, 0.0, 1.0), cv2.COLOR_RGB2HLS)
    hue, _light, sat = hls.transpose(2, 0, 1)
    chroma = smoothstep(sat, 0.025, 0.14)
    hue[:] = np.mod(hue + np.float32(hue_shift_deg) * chroma, np.float32(360.0))
    return np.clip(cv2.cvtColor(hls, cv2.COLOR_HLS2RGB), 0.0, 1.0).astype(np.float32)


def apply_local_dehaze_float(
    arr: NDArray[np.float32],
    dehaze_unit: float,
    *,
    reference_size: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
    atmospheric_light: tuple[float, float, float] | None = None,
) -> NDArray[np.float32]:
    """Scale-normalized local dehaze/haze matched bit-for-bit with WebGL2 preview shader."""
    amount = float(np.clip(dehaze_unit, -1.0, 1.0))
    if abs(amount) <= 1e-4:
        return arr
    sigmas = resolve_local_spatial_sigmas(reference_size)
    air = np.array(
        atmospheric_light if atmospheric_light is not None else estimate_atmospheric_light(arr),
        dtype=np.float32,
    )
    if amount > 0.0:
        norm = arr / np.maximum(air, np.float32(0.15))[None, None, :]
        dark = np.min(norm, axis=2).astype(np.float32)
        dark_smooth = _separable_9tap_gaussian_2d(dark, sigmas["dehaze_sigma"], origin)
        dark_mix = np.float32(0.55) * dark_smooth + np.float32(0.45) * dark
        t_safe = np.maximum(np.float32(0.30), np.float32(1.0) - np.float32(0.65 * amount) * dark_mix)
        recovered = (arr - air[None, None, :]) / t_safe[:, :, None] + air[None, None, :]
        recovered = np.where(
            recovered < 0.06,
            0.06 * np.tanh(np.maximum(np.float32(0.0), recovered) / np.float32(0.06)),
            recovered,
        )
        recovered = np.clip(recovered, 0.0, 1.0).astype(np.float32)
        src_chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
        rec_chroma = np.max(recovered, axis=2) - np.min(recovered, axis=2)
        rec_luma = (
            np.float32(0.2126) * recovered[:, :, 0]
            + np.float32(0.7152) * recovered[:, :, 1]
            + np.float32(0.0722) * recovered[:, :, 2]
        )[..., None]
        chroma_scale = np.minimum(
            np.float32(1.0),
            (src_chroma * np.float32(1.38) + np.float32(0.04)) / np.maximum(rec_chroma, np.float32(1e-4)),
        )[..., None]
        recovered = rec_luma + (recovered - rec_luma) * chroma_scale
        mix = np.float32(0.82 * amount)
        return np.clip(arr * (np.float32(1.0) - mix) + recovered * mix, 0.0, 1.0).astype(np.float32)

    haze = float(-amount) * 0.52
    glow = _separable_9tap_gaussian_rgb(arr, sigmas["dehaze_sigma"], origin)
    air_soft = np.maximum(air, np.float32(0.84))[None, None, :]
    veil = np.float32(0.65) * air_soft + np.float32(0.35) * glow
    blend = np.float32(haze * 0.65)
    return np.clip(arr * (np.float32(1.0) - blend) + veil * blend, 0.0, 1.0).astype(np.float32)


def apply_local_clarity_sharpness_float(
    arr: NDArray[np.float32],
    clarity: float,
    sharpness: float,
    *,
    reference_size: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
) -> NDArray[np.float32]:
    """Scale-normalized local clarity & edge-gated sharpening in CIE Lab L* matched with WebGL2."""
    if abs(clarity) <= 1e-4 and sharpness <= 1e-4:
        return arr
    sigmas = resolve_local_spatial_sigmas(reference_size)
    lab = rgb_to_lab_float(arr)
    light = lab[:, :, 0].copy()

    if abs(clarity) > 1e-4:
        local_l = _separable_9tap_gaussian_2d(light, sigmas["clarity_sigma"], origin)
        halo_guard = smoothstep(light, 3.0, 14.0) * (np.float32(1.0) - np.float32(0.35) * smoothstep(light, 86.0, 99.0))
        clarity_delta = (
            np.float32(clarity * 0.55)
            * np.clip(light - local_l, np.float32(-15.0), np.float32(15.0))
            * halo_guard
        )
        light = np.clip(light + clarity_delta, 0.0, 100.0)

    if sharpness > 1e-4:
        soft_l = _separable_9tap_gaussian_2d(light, sigmas["sharpness_sigma"], origin)
        fine = np.clip(light - soft_l, np.float32(-7.0), np.float32(7.0))
        edge_gate = smoothstep(np.abs(fine), 0.35, 2.0)
        light = np.clip(light + np.float32(sharpness) * fine * edge_gate, 0.0, 100.0)

    lab[:, :, 0] = light
    return np.clip(lab_to_rgb_float(lab), 0.0, 1.0).astype(np.float32)


def _apply_local_tone_and_texture(
    rgb: RGBImage,
    adj: LocalToneAdjustments,
    *,
    reference_size: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
    atmospheric_light: tuple[float, float, float] | None = None,
) -> RGBImage:
    floating = rgb.dtype == np.float32
    color_settings = ColorAdjustments(
        exposure=adj.exposure,
        contrast=adj.contrast,
        highlights=adj.highlights,
        shadows=adj.shadows,
        whites=adj.whites,
        blacks=adj.blacks,
        temperature=adj.temperature,
        tint=adj.tint,
        saturation=adj.saturation,
    )
    out = _adjust_color(rgb, color_settings)
    needs_extra = (
        abs(adj.hue_shift) > 1e-4
        or abs(adj.dehaze) > 1e-4
        or abs(adj.clarity) > 1e-4
        or adj.sharpness > 1e-4
    )
    if not needs_extra:
        return out

    arr = out if out.dtype == np.float32 else (out.astype(np.float32) / 255.0)
    if abs(adj.hue_shift) > 1e-4:
        arr = _apply_local_hue_shift(arr, adj.hue_shift)
    if abs(adj.dehaze) > 1e-4:
        arr = apply_local_dehaze_float(
            arr,
            adj.dehaze,
            reference_size=reference_size,
            origin=origin,
            atmospheric_light=atmospheric_light,
        )
    if abs(adj.clarity) > 1e-4 or adj.sharpness > 1e-4:
        arr = apply_local_clarity_sharpness_float(
            arr,
            adj.clarity,
            adj.sharpness,
            reference_size=reference_size,
            origin=origin,
        )
    if floating:
        return arr.astype(np.float32, copy=False)
    return np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


def _composite_local_layer(
    source: RGBImage,
    mask: NDArray[np.float32],
    adj: LocalToneAdjustments,
    size: tuple[int, int],
    origin: tuple[int, int],
    airlight: tuple[float, float, float] | None,
) -> RGBImage:
    """Evaluate only occupied regions and never read an already blended neighbour."""
    h, w = mask.shape
    radius = _texture_radius(adj, resolve_local_spatial_sigmas(size))
    # Standalone callers can request dehaze without supplying the global
    # illumination estimate. Its measurement must still see the whole layer.
    global_air = abs(adj.dehaze) > 1e-4 and airlight is None
    step_y, step_x = (h, w) if global_air else (384, 1536)
    out: RGBImage | None = None
    for y in range(0, h, step_y):
        bottom = min(h, y + step_y)
        for x in range(0, w, step_x):
            right = min(w, x + step_x)
            part = mask[y:bottom, x:right]
            cols = np.flatnonzero(np.any(part, axis=0))
            if not cols.size:
                continue
            if global_air:
                left, top, end_x, end_y = 0, 0, w, h
            else:
                rows = np.flatnonzero(np.any(part, axis=1))
                # Keep packed conversion blocks aligned to the source pixels.
                left = max(0, (x + int(cols[0]) - radius) // 32 * 32)
                top = max(0, y + int(rows[0]) - radius)
                end_x = min(w, (x + int(cols[-1]) + radius + 32) // 32 * 32)
                end_y = min(h, y + int(rows[-1]) + radius + 1)
            local = _apply_local_tone_and_texture(
                source[top:end_y, left:end_x],
                adj,
                reference_size=size,
                origin=(origin[0] + left, origin[1] + top),
                atmospheric_light=airlight,
            )
            if out is None:
                out = source.copy()
            x0, x1 = max(x, left), min(end_x, right)
            for y0 in range(max(y, top), min(end_y, bottom), 192):
                y1 = min(y0 + 192, end_y, bottom)
                alpha = mask[y0:y1, x0:x1, None]
                adjusted = local[y0 - top : y1 - top, x0 - left : x1 - left]
                mixed = adjusted * alpha + source[y0:y1, x0:x1] * (1.0 - alpha)
                out[y0:y1, x0:x1] = mixed if source.dtype == np.float32 else np.rint(mixed)
            del adjusted, local
    return out if out is not None else source


def apply_local_adjustments(
    rgb: RGBImage,
    layers: list[LocalAdjustment],
    *,
    full_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
    subject_matte: NDArray[np.float32] | None = None,
    semantic_ctx: SemanticMaskContext | None = None,
    preview: LocalMaskPreview | None = None,
    atmospheric_light: tuple[float, float, float] | None = None,
) -> RGBImage:
    """Composite local tonal and scale-normalized texture effects in layer order without touching unmasked pixels."""
    result = rgb
    canvas_size = (rgb.shape[1], rgb.shape[0])
    source_size = full_size or canvas_size
    for layer in layers:
        active = layer_has_active_mask(layer)
        requested = preview is not None and layer.id == preview.layer_id
        if requested and preview is not None and preview.sample_at is not None:
            # A range pick needs one pixel, never a retained image or a target mask.
            x, y = preview.sample_at
            x -= origin[0]
            y -= origin[1]
            if 0 <= x < canvas_size[0] and 0 <= y < canvas_size[1]:
                pixel = result[y, x]
                rgb = pixel / 255.0 if result.dtype == np.uint8 else pixel
                if np.isfinite(rgb).all():
                    r, g, b = np.clip(rgb, 0.0, 1.0)
                    preview.sample_rgb = (float(r), float(g), float(b))
            return result
        if not active and not requested:
            continue
        mask = rasterize_local_mask(
            layer,
            source_size,
            crop_size=canvas_size if full_size is not None else None,
            origin=origin,
            subject_matte=subject_matte,
            source_rgb=result,
            semantic_ctx=semantic_ctx,
        )
        if requested and preview is not None:
            preview.mask = mask
        if active and mask.size and float(mask.max()) > 1e-5:
            result = _composite_local_layer(
                result, mask, layer.adjustments, source_size, origin, atmospheric_light,
            )
        del mask
    return result
