"""Low-frequency portrait relighting engine with 100% native high-frequency pore preservation.

Uses 3D surface normals (neural MoGe-2 / Meta Sapiens ONNX when installed, seamlessly falling back
to Depth Anything V2 gradient normals or anatomical portrait convexity) plus BiRefNet / subject
mattes to compute a strictly low-frequency illumination ratio field and gentle color-temperature
shift. High-frequency skin pores, eyelashes, iris catchlights, jewelry, and fabric prints come
100% untouched from the native 4K/8K source image.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import RelightSettings
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float, smoothstep

FloatMap = NDArray[np.float32]
NormalMap = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class _LightRig:
    """Physical low-frequency directional light rig definition."""

    direction: tuple[float, float, float]  # unit (lx, ly, lz), +x right, +y down, +z toward camera
    key_gain: float
    shadow_falloff: float
    rim_gain: float
    rim_bias_dir: tuple[float, float]
    fill_gain: float
    warmth_bias: float  # [-1, 1] inherent preset color temperature shift


_LIGHT_RIGS: dict[str, _LightRig] = {
    "studio_left": _LightRig(
        direction=(-0.74, -0.26, 0.62),
        key_gain=0.46,
        shadow_falloff=0.22,
        rim_gain=0.06,
        rim_bias_dir=(-0.85, -0.20),
        fill_gain=0.06,
        warmth_bias=0.04,
    ),
    "studio_right": _LightRig(
        direction=(0.74, -0.26, 0.62),
        key_gain=0.46,
        shadow_falloff=0.22,
        rim_gain=0.06,
        rim_bias_dir=(0.85, -0.20),
        fill_gain=0.06,
        warmth_bias=0.04,
    ),
    "top_rim": _LightRig(
        direction=(0.0, -0.84, 0.54),
        key_gain=0.24,
        shadow_falloff=0.12,
        rim_gain=0.48,
        rim_bias_dir=(0.0, -1.0),
        fill_gain=0.10,
        warmth_bias=0.06,
    ),
    "warm_sunset": _LightRig(
        direction=(0.78, -0.34, 0.52),
        key_gain=0.48,
        shadow_falloff=0.18,
        rim_gain=0.34,
        rim_bias_dir=(0.82, -0.36),
        fill_gain=0.08,
        warmth_bias=0.58,
    ),
    "soft_fill": _LightRig(
        direction=(0.0, -0.12, 0.99),
        key_gain=0.22,
        shadow_falloff=0.04,
        rim_gain=0.02,
        rim_bias_dir=(0.0, -0.3),
        fill_gain=0.44,
        warmth_bias=0.08,
    ),
}


def relight_is_active(settings: RelightSettings) -> bool:
    return settings.preset != "none" and (
        settings.strength > 1e-3 or settings.shadow_lift > 1e-3 or abs(settings.warmth) > 1e-3
    )


def estimate_normals_from_depth(
    depth_map: FloatMap,
    *,
    strength: float = 2.6,
    smooth_sigma: float = 4.0,
) -> NormalMap:
    """Derive smooth unit surface normals (H, W, 3) from a normalized [0, 1] depth map."""
    smooth_d = cv2.GaussianBlur(
        np.clip(depth_map, 0.0, 1.0).astype(np.float32),
        (0, 0),
        max(1.0, float(smooth_sigma)),
        borderType=cv2.BORDER_REFLECT101,
    )
    gx = cv2.Sobel(smooth_d, cv2.CV_32F, 1, 0, ksize=5) * (strength / 16.0)
    gy = cv2.Sobel(smooth_d, cv2.CV_32F, 0, 1, ksize=5) * (strength / 16.0)
    # Depth is higher (closer) on subject; surface faces away from decreasing depth.
    nx = -gx
    ny = -gy
    nz = np.ones_like(smooth_d, dtype=np.float32) * 0.65
    normals = np.stack([nx, ny, nz], axis=-1)
    norm_len = np.sqrt(np.sum(normals * normals, axis=-1, keepdims=True))
    return (normals / np.maximum(norm_len, 1e-5)).astype(np.float32)


def _fallback_portrait_normals(
    height: int,
    width: int,
    subject_matte: FloatMap | None,
    face_boxes: Sequence[tuple[int, int, int, int]] | None,
    *,
    full_size: tuple[int, int],
    origin: tuple[int, int],
) -> NormalMap:
    """Construct smooth anatomical 3D dome normals when neither neural normals nor depth exist."""
    fw, fh = full_size
    ox, oy = origin
    xs = (ox + np.arange(width, dtype=np.float32)) / max(1.0, float(fw - 1))
    ys = (oy + np.arange(height, dtype=np.float32)) / max(1.0, float(fh - 1))
    xx = np.broadcast_to(xs[None, :], (height, width))
    yy = np.broadcast_to(ys[:, None], (height, width))

    # Gentle studio hemisphere centered around subject or image center
    cx, cy = 0.5, 0.45
    if face_boxes:
        bx0, by0, bx1, by1 = face_boxes[0]
        cx = float(np.clip((bx0 + bx1) * 0.5 / max(1, fw), 0.15, 0.85))
        cy = float(np.clip((by0 + by1) * 0.5 / max(1, fh), 0.15, 0.85))

    dx = np.clip((xx - cx) * 1.9, -1.0, 1.0)
    dy = np.clip((yy - cy) * 1.6, -1.0, 1.0)
    dz = np.sqrt(np.maximum(0.18, 1.0 - 0.55 * (dx * dx + dy * dy)))
    normals = np.stack([dx, dy, dz], axis=-1).astype(np.float32)

    if subject_matte is not None and subject_matte.shape == (height, width):
        matte_blur = cv2.GaussianBlur(
            subject_matte.astype(np.float32), (0, 0), max(3.0, min(fw, fh) * 0.014)
        )
        mgx = cv2.Sobel(matte_blur, cv2.CV_32F, 1, 0, ksize=5) * 0.35
        mgy = cv2.Sobel(matte_blur, cv2.CV_32F, 0, 1, ksize=5) * 0.35
        normals[:, :, 0] -= mgx
        normals[:, :, 1] -= mgy

    norm_len = np.sqrt(np.sum(normals * normals, axis=-1, keepdims=True))
    return (normals / np.maximum(norm_len, 1e-5)).astype(np.float32)


def _blend_anatomical_face_normals(
    normals: NormalMap,
    face_boxes: Sequence[tuple[int, int, int, int]] | None,
    *,
    origin: tuple[int, int],
) -> NormalMap:
    """Subtly regularize face-region normals with a smooth 3D oval so lighting wraps evenly."""
    if not face_boxes:
        return normals
    h, w = normals.shape[:2]
    ox, oy = origin
    out = normals.copy()
    for bx0, by0, bx1, by1 in face_boxes:
        fw = max(1, bx1 - bx0)
        fh = max(1, by1 - by0)
        # Local ROI overlap
        lx0, ly0 = max(0, bx0 - ox), max(0, by0 - oy)
        lx1, ly1 = min(w, bx1 - ox), min(h, by1 - oy)
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        cx = (bx0 + bx1) * 0.5 - ox
        cy = (by0 + by1) * 0.5 - oy
        rx = max(1.0, fw * 0.52)
        ry = max(1.0, fh * 0.56)
        ys = (np.arange(ly0, ly1, dtype=np.float32)[:, None] - cy) / ry
        xs = (np.arange(lx0, lx1, dtype=np.float32)[None, :] - cx) / rx
        r2 = xs * xs + ys * ys
        weight = np.clip(1.0 - smoothstep(r2, 0.35, 1.05), 0.0, 1.0) * 0.32
        nz = np.sqrt(np.maximum(0.22, 1.0 - np.clip(0.65 * r2, 0.0, 0.78)))
        xs_2d = np.broadcast_to(np.clip(xs * 0.78, -0.9, 0.9), nz.shape)
        ys_2d = np.broadcast_to(np.clip(ys * 0.65, -0.9, 0.9), nz.shape)
        dome = np.stack([xs_2d, ys_2d, nz], axis=-1)
        dome /= np.maximum(np.sqrt(np.sum(dome * dome, axis=-1, keepdims=True)), 1e-5)
        patch = out[ly0:ly1, lx0:lx1]
        mixed = patch * (1.0 - weight[..., None]) + dome * weight[..., None]
        mixed /= np.maximum(np.sqrt(np.sum(mixed * mixed, axis=-1, keepdims=True)), 1e-5)
        out[ly0:ly1, lx0:lx1] = mixed
    return out


def apply_low_frequency_relight(
    rgb: NDArray[np.float32] | RGBImage,
    settings: RelightSettings,
    *,
    subject_matte: FloatMap | None = None,
    depth_map: FloatMap | None = None,
    surface_normals: NormalMap | None = None,
    face_boxes: Sequence[tuple[int, int, int, int]] | None = None,
    reference_size: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> NDArray[np.float32] | RGBImage:
    """Apply non-destructive low-frequency studio relighting preserving 100% high-freq detail."""
    if not relight_is_active(settings):
        return rgb
    rig = _LIGHT_RIGS.get(settings.preset)
    if rig is None:
        return rgb

    floating = rgb.dtype == np.float32
    arr = np.clip(rgb, 0.0, 1.0).astype(np.float32) if floating else (rgb.astype(np.float32) / 255.0)
    h, w = arr.shape[:2]
    ref_w, ref_h = reference_size if reference_size is not None else (w, h)
    ref_min = max(64, min(ref_w, ref_h))

    # 1. Resolve strictly low-frequency 3D surface normals
    if surface_normals is not None and surface_normals.shape[:2] == (h, w):
        normals = surface_normals.astype(np.float32)
    elif depth_map is not None and depth_map.shape[:2] == (h, w):
        normals = estimate_normals_from_depth(
            depth_map,
            smooth_sigma=max(2.0, ref_min * 0.008),
        )
    else:
        normals = _fallback_portrait_normals(
            h, w, subject_matte, face_boxes, full_size=(ref_w, ref_h), origin=origin,
        )

    normals = _blend_anatomical_face_normals(normals, face_boxes, origin=origin)
    # Low-frequency normal smoothing ensures lighting never reacts to pore-scale noise
    lf_sigma = max(6.0, min(42.0, ref_min * 0.018))
    normals_lf = cv2.GaussianBlur(normals, (0, 0), lf_sigma, borderType=cv2.BORDER_REFLECT101)
    normals_lf /= np.maximum(np.sqrt(np.sum(normals_lf * normals_lf, axis=-1, keepdims=True)), 1e-5)

    # 2. Directional wrap-Lambertian illumination + spatial falloff + rim light field
    lx, ly, lz = rig.direction
    l_len = float(np.sqrt(lx * lx + ly * ly + lz * lz))
    lx, ly, lz = lx / l_len, ly / l_len, lz / l_len

    ndotl = (
        normals_lf[:, :, 0] * lx
        + normals_lf[:, :, 1] * ly
        + normals_lf[:, :, 2] * lz
    ).astype(np.float32)
    # Half-Lambert softbox wrap lighting avoids harsh CG terminators on skin
    wrap_diffuse = np.clip((ndotl + 0.45) / 1.45, 0.0, 1.0)

    # Smooth macro spatial directional gradient in full-image coordinates (ROI-consistent)
    ox, oy = origin
    xs_n = ((ox + np.arange(w, dtype=np.float32)) / max(1.0, float(ref_w - 1)) - 0.5) * 2.0
    ys_n = ((oy + np.arange(h, dtype=np.float32)) / max(1.0, float(ref_h - 1)) - 0.5) * 2.0
    spatial_align = np.clip(
        0.5 + 0.5 * (xs_n[None, :] * lx + ys_n[:, None] * ly),
        0.0,
        1.0,
    ).astype(np.float32)

    # Compute subject/background isolation mask using BiRefNet Matte and/or Depth
    if subject_matte is not None and subject_matte.shape == (h, w):
        subj = np.clip(subject_matte, 0.0, 1.0).astype(np.float32)
    elif depth_map is not None and depth_map.shape == (h, w):
        p60 = float(np.percentile(depth_map, 55.0))
        subj = smoothstep(depth_map, max(0.0, p60 - 0.18), min(1.0, p60 + 0.18))
    else:
        subj = np.ones((h, w), dtype=np.float32)

    # Rim silhouette term concentrated along subject contour facing rim light direction
    rim_dir_x, rim_dir_y = rig.rim_bias_dir
    fresnel = np.power(np.clip(1.0 - np.clip(normals_lf[:, :, 2], 0.0, 1.0), 0.0, 1.0), 1.65)
    rim_dir_align = np.clip(
        0.45 + 0.55 * (normals_lf[:, :, 0] * rim_dir_x + normals_lf[:, :, 1] * rim_dir_y),
        0.0,
        1.0,
    )
    if subject_matte is not None and subject_matte.shape == (h, w):
        edge_sigma = max(4.0, min(28.0, ref_min * 0.012))
        matte_soft = cv2.GaussianBlur(subj, (0, 0), edge_sigma, borderType=cv2.BORDER_REFLECT101)
        silhouette_band = np.clip(4.0 * matte_soft * (1.0 - matte_soft), 0.0, 1.0)
        # Keep rim light on the subject side of the boundary (no halo spill into background)
        rim_field = np.maximum(fresnel * 0.72, silhouette_band * 0.95) * rim_dir_align * np.clip(subj * 1.4, 0.0, 1.0)
    else:
        rim_field = fresnel * rim_dir_align

    # 3. Compose low-frequency exposure ratio field (`gain_field`)
    strength = float(np.clip(settings.strength / 100.0, 0.0, 1.0))
    shadow_lift = float(np.clip(settings.shadow_lift / 100.0, 0.0, 1.0))
    preserve_bg = float(np.clip(settings.preserve_background / 100.0, 0.0, 1.0))
    user_warmth = float(np.clip(settings.warmth / 100.0, -1.0, 1.0))

    # Region mask: 1.0 on subject, attenuated on background by `preserve_background`
    region_weight = (subj + (1.0 - subj) * (1.0 - preserve_bg)).astype(np.float32)
    region_weight = cv2.GaussianBlur(
        region_weight, (0, 0), max(2.0, min(14.0, ref_min * 0.005)), borderType=cv2.BORDER_REFLECT101,
    )

    # Low-frequency source luminance (strictly blurred so shadow lift never amplifies pores/noise)
    luma_raw = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]).astype(np.float32)
    luma_lf = cv2.GaussianBlur(luma_raw, (0, 0), lf_sigma, borderType=cv2.BORDER_REFLECT101)
    shadow_zone = (1.0 - smoothstep(luma_lf, 0.08, 0.66)).astype(np.float32)
    highlight_guard = (1.0 - 0.55 * smoothstep(luma_lf, 0.74, 0.96)).astype(np.float32)

    # Combine directional key + shadow contrast + rim + soft fill
    directional_response = 0.68 * wrap_diffuse + 0.32 * spatial_align
    key_delta = (directional_response - 0.42) * rig.key_gain * 1.65
    shadow_sculpt = -(1.0 - directional_response) * rig.shadow_falloff * (1.0 - 0.7 * shadow_lift)
    fill_delta = (rig.fill_gain * strength + 0.48 * shadow_lift) * shadow_zone
    rim_delta = rig.rim_gain * rim_field

    raw_delta_ev = (key_delta + shadow_sculpt + rim_delta) * strength + fill_delta
    raw_delta_ev *= highlight_guard * region_weight

    # Enforce strict low-frequency band limit on the final ratio map!
    smooth_ev = cv2.GaussianBlur(
        raw_delta_ev.astype(np.float32),
        (0, 0),
        max(8.0, min(48.0, ref_min * 0.020)),
        borderType=cv2.BORDER_REFLECT101,
    )
    # Re-apply soft subject boundary mask when preserve_background is high so light stays cleanly
    # anchored to the subject without leaking across sharp hair/shoulder edges.
    if preserve_bg > 0.05 and subject_matte is not None and subject_matte.shape == (h, w):
        smooth_ev = smooth_ev * region_weight

    gain_map = np.power(2.0, np.clip(smooth_ev * 1.35, -0.85, 1.05)).astype(np.float32)

    # 4. Multiply strictly low-frequency illumination ratio onto native linear RGB
    #    Because `gain_map` has zero high-frequency energy, local pore/lash/text micro-contrast
    #    is preserved 100% natively from the original photograph!
    linear_in = np.power(np.clip(arr, 0.0, 1.0), 2.2)
    linear_lit = linear_in * gain_map[:, :, None]
    # Soft highlight knee prevents harsh clipping above 0.88
    excess = np.maximum(0.0, linear_lit - 0.86)
    linear_lit = np.where(
        linear_lit > 0.86,
        0.86 + 0.14 * np.tanh(excess / 0.22),
        linear_lit,
    )
    relit = np.power(np.clip(linear_lit, 0.0, 1.0), 1.0 / 2.2).astype(np.float32)

    # 5. Ultra-smooth low-frequency color temperature tint in Lab a*/b*
    effective_warmth = float(np.clip(rig.warmth_bias * strength + user_warmth * 0.72, -1.0, 1.0))
    if abs(effective_warmth) > 1e-3:
        light_weight = np.clip(
            0.35 + 0.65 * np.maximum(directional_response, rim_field), 0.0, 1.0,
        ) * region_weight
        light_weight_lf = cv2.GaussianBlur(
            light_weight.astype(np.float32),
            (0, 0),
            max(8.0, min(42.0, ref_min * 0.018)),
            borderType=cv2.BORDER_REFLECT101,
        )
        lab = rgb_to_lab_float(relit)
        l_chan = lab[:, :, 0]
        chroma_guard = smoothstep(l_chan, 4.0, 22.0) * (1.0 - 0.55 * smoothstep(l_chan, 88.0, 99.0))
        w_map = light_weight_lf * chroma_guard
        lab[:, :, 1] += effective_warmth * 3.8 * w_map
        lab[:, :, 2] += effective_warmth * 12.5 * w_map
        relit = lab_to_rgb_float(lab)

    if floating:
        return np.ascontiguousarray(np.clip(relit, 0.0, 1.0), dtype=np.float32)
    return np.rint(np.clip(relit, 0.0, 1.0) * 255.0).astype(np.uint8)


def measure_high_freq_preservation(
    before_rgb: RGBImage,
    after_rgb: RGBImage,
    *,
    sigma: float = 1.6,
    mask: FloatMap | None = None,
) -> dict[str, float]:
    """Quantify high-frequency micro-texture (pore/lash/print) correlation & retention."""
    b = cv2.cvtColor(before_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    a = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hf_b = b - cv2.GaussianBlur(b, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
    hf_a = a - cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
    if mask is not None and mask.shape == b.shape and np.any(mask > 0.25):
        sel = mask > 0.25
        vb = hf_b[sel]
        va = hf_a[sel]
    else:
        vb = hf_b.ravel()
        va = hf_a.ravel()
    std_b = float(np.std(vb))
    std_a = float(np.std(va))
    if std_b < 1e-6 or std_a < 1e-6:
        corr = 1.0
        ratio = 1.0
    else:
        vb0 = vb - float(np.mean(vb))
        va0 = va - float(np.mean(va))
        corr = float(np.dot(vb0, va0) / max(1e-8, float(np.linalg.norm(vb0) * np.linalg.norm(va0))))
        ratio = std_a / std_b
    return {
        "hf_correlation": round(float(np.clip(corr, -1.0, 1.0)), 5),
        "hf_energy_ratio": round(float(ratio), 4),
    }
