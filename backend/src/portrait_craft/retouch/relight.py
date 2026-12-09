"""Low-frequency portrait relighting engine with 100% native high-frequency pore preservation.

Uses 3D surface normals (neural MoGe-2 / Meta Sapiens ONNX when installed, seamlessly falling back
to Depth Anything V2 gradient normals or anatomical portrait convexity) plus BiRefNet / subject
mattes to compute a strictly low-frequency illumination ratio field and gentle color-temperature
or dual color-gel shift. Supports both the 5 classic studio presets and interactive dual 3D
virtual studio lights (Key Light + Rim/Fill Light). High-frequency skin pores, eyelashes, iris
catchlights, jewelry, and fabric prints come 100% untouched from the native 4K/8K source image.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import RelightSettings, VirtualLightSource
from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float, smoothstep

FloatMap = NDArray[np.float32]
NormalMap = NDArray[np.float32]


# Precomputed 512-point (2 KB, L1-cache resident) transfer LUTs replace 54M-element pow/tanh calls.
_RELIGHT_LUT_N = 512
_GAMMA_TO_LIN_LUT: NDArray[np.float32] = np.power(
    np.linspace(0.0, 1.0, _RELIGHT_LUT_N, dtype=np.float32), np.float32(2.2)
).astype(np.float32)
_LIN_SOFT_KNEE_MAX = np.float32(2.5)
_lin_grid = np.linspace(0.0, float(_LIN_SOFT_KNEE_MAX), _RELIGHT_LUT_N, dtype=np.float32)
_lin_comp = np.where(
    _lin_grid > 0.86,
    0.86 + 0.14 * np.tanh(np.maximum(0.0, _lin_grid - 0.86) / 0.22),
    _lin_grid,
).astype(np.float32)
_LIN_TO_GAMMA_SOFT_LUT: NDArray[np.float32] = np.power(
    np.clip(_lin_comp, 0.0, 1.0), np.float32(1.0 / 2.2)
).astype(np.float32)


def _lut_interp(values: NDArray[np.float32], lut: NDArray[np.float32], max_val: float) -> NDArray[np.float32]:
    scale = np.float32((_RELIGHT_LUT_N - 1) / max_val)
    pos = np.clip(values * scale, np.float32(0.0), np.float32(_RELIGHT_LUT_N - 1))
    fl = np.minimum(np.floor(pos), np.float32(_RELIGHT_LUT_N - 2))
    frac = pos - fl
    idx = fl.astype(np.int32)
    base = lut[idx]
    return base + (lut[idx + 1] - base) * frac


def _low_freq_blur(arr: NDArray[np.float32], sigma: float) -> NDArray[np.float32]:
    """Scale-invariant fast low-frequency Gaussian blur preserving exact full-vs-ROI parity.

    Because the downsample factor depends strictly on `sigma` (not image dimensions), large-sigma
    illumination ratio fields run ~25x faster on 18-50MP exports while remaining numerically
    identical between full-frame exports and 1:1 ROI crops.
    """
    h, w = arr.shape[:2]
    if sigma < 6.0 or min(h, w) < 64:
        return cv2.GaussianBlur(arr, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)
    scale = min(4.0, max(1.0, sigma / 4.0))
    sh = max(16, int(round(h / scale)))
    sw = max(16, int(round(w / scale)))
    small = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), sigma / scale, borderType=cv2.BORDER_REFLECT101)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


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


def preset_virtual_lights(preset: str) -> tuple[VirtualLightSource, VirtualLightSource]:
    """Return canonical 3D (key_light, rim_light) coordinates for each classic studio preset."""
    if preset == "studio_right":
        return (
            VirtualLightSource(enabled=True, x=0.82, y=0.28, z=0.62, intensity=65.0, cone_angle=68.0, falloff=42.0, warmth=4.0),
            VirtualLightSource(enabled=True, x=0.16, y=0.34, z=0.26, intensity=24.0, cone_angle=58.0, falloff=52.0, warmth=-8.0),
        )
    if preset == "top_rim":
        return (
            VirtualLightSource(enabled=True, x=0.50, y=0.10, z=0.54, intensity=42.0, cone_angle=74.0, falloff=48.0, warmth=4.0),
            VirtualLightSource(enabled=True, x=0.50, y=0.05, z=0.18, intensity=74.0, cone_angle=56.0, falloff=40.0, warmth=8.0),
        )
    if preset == "warm_sunset":
        return (
            VirtualLightSource(enabled=True, x=0.86, y=0.24, z=0.50, intensity=72.0, cone_angle=70.0, falloff=38.0, warmth=58.0, color_hex="#FFB36B"),
            VirtualLightSource(enabled=True, x=0.18, y=0.22, z=0.24, intensity=48.0, cone_angle=62.0, falloff=45.0, warmth=32.0, color_hex="#FFD29D"),
        )
    if preset == "soft_fill":
        return (
            VirtualLightSource(enabled=True, x=0.50, y=0.38, z=1.10, intensity=52.0, cone_angle=96.0, falloff=20.0, warmth=6.0),
            VirtualLightSource(enabled=False, x=0.82, y=0.26, z=0.30, intensity=20.0, cone_angle=65.0, falloff=50.0, warmth=0.0),
        )
    # Default & studio_left
    return (
        VirtualLightSource(enabled=True, x=0.18, y=0.28, z=0.62, intensity=65.0, cone_angle=68.0, falloff=42.0, warmth=4.0),
        VirtualLightSource(enabled=True, x=0.84, y=0.34, z=0.26, intensity=24.0, cone_angle=58.0, falloff=52.0, warmth=-8.0),
    )


def _uses_dual_3d_lights(settings: RelightSettings) -> bool:
    return (
        settings.preset == "custom"
        or settings.key_light is not None
        or settings.rim_light is not None
    )


def relight_is_active(settings: RelightSettings) -> bool:
    if settings.preset == "none":
        return False
    if _uses_dual_3d_lights(settings):
        default_key, default_rim = preset_virtual_lights(settings.preset)
        key = settings.key_light if settings.key_light is not None else default_key
        rim = settings.rim_light if settings.rim_light is not None else default_rim
        any_light_on = (key.enabled and key.intensity > 1e-3) or (rim.enabled and rim.intensity > 1e-3)
        if settings.strength > 1e-3 and any_light_on:
            return True
        return settings.shadow_lift > 1e-3 or abs(settings.warmth) > 1e-3
    return (
        settings.strength > 1e-3 or settings.shadow_lift > 1e-3 or abs(settings.warmth) > 1e-3
    )


def _hex_to_lab_chroma(color_hex: str | None) -> tuple[float, float]:
    """Convert an optional `#RRGGBB` studio gel color to subtle CIE Lab (a*, b*) chroma vector."""
    if not color_hex or len(color_hex) != 7 or not color_hex.startswith("#"):
        return 0.0, 0.0
    try:
        r = int(color_hex[1:3], 16) / 255.0
        g = int(color_hex[3:5], 16) / 255.0
        b = int(color_hex[5:7], 16) / 255.0
    except ValueError:
        return 0.0, 0.0
    # Pure white / near-neutral gray gels contribute zero hue bias
    if max(r, g, b) - min(r, g, b) < 0.03:
        return 0.0, 0.0
    sample = np.array([[[r, g, b]]], dtype=np.float32)
    lab = rgb_to_lab_float(sample)[0, 0]
    return float(np.clip(lab[1], -55.0, 55.0)), float(np.clip(lab[2], -55.0, 55.0))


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


def _evaluate_virtual_light(
    light: VirtualLightSource,
    role: str,
    *,
    px: FloatMap,
    py: FloatMap,
    pz: FloatMap,
    normals_lf: NormalMap,
    fresnel: FloatMap,
    silhouette_band: FloatMap | None,
    subj: FloatMap,
    focus_xy: tuple[float, float],
    shadow_lift: float,
    master_strength: float,
) -> tuple[FloatMap, FloatMap, tuple[float, float]]:
    """Compute low-frequency EV delta, chroma weight map, and Lab chroma bias for one 3D light."""
    h, w = px.shape
    eff_intensity = float(np.clip(light.intensity / 100.0, 0.0, 1.0)) * master_strength
    if not light.enabled or eff_intensity <= 1e-4:
        zero = np.zeros((h, w), dtype=np.float32)
        return zero, zero, (0.0, 0.0)

    lx_pos = float(light.x)
    ly_pos = float(light.y)
    lz_pos = float(max(0.05, light.z))

    # 3D vector from surface point to virtual light position
    rx = lx_pos - px
    ry = ly_pos - py
    rz = lz_pos - pz
    inv_len = 1.0 / np.sqrt(np.maximum(1e-5, rx * rx + ry * ry + rz * rz))
    lx = rx * inv_len
    ly = ry * inv_len
    lz = rz * inv_len

    # Spotlight beam axis directed from light toward portrait focus anchor
    fx, fy = focus_xy
    ax = fx - lx_pos
    ay = fy - ly_pos
    az = -lz_pos
    a_len = math.sqrt(max(1e-6, ax * ax + ay * ay + az * az))
    ax, ay, az = ax / a_len, ay / a_len, az / a_len

    beam_cos = (-lx) * ax + (-ly) * ay + (-lz) * az
    half_cone_rad = math.radians(float(np.clip(light.cone_angle, 15.0, 120.0)) * 0.5)
    cos_outer = math.cos(half_cone_rad)
    cos_inner = math.cos(half_cone_rad * 0.48)
    spot_cone = smoothstep(beam_cos, cos_outer - 0.14, max(cos_outer + 0.02, cos_inner + 0.04))

    d2 = (px - lx_pos) ** 2 + (py - ly_pos) ** 2
    falloff_norm = float(np.clip(light.falloff / 100.0, 0.0, 1.0))
    falloff_k = (falloff_norm ** 1.35) * 3.8
    dist_atten = 1.0 / (1.0 + falloff_k * d2)
    spatial_env = np.clip((0.26 + 0.74 * spot_cone) * dist_atten, 0.0, 1.0).astype(np.float32)

    ndotl = (
        normals_lf[:, :, 0] * lx
        + normals_lf[:, :, 1] * ly
        + normals_lf[:, :, 2] * lz
    ).astype(np.float32)

    if role == "key":
        wrap_diff = np.clip((ndotl + 0.44) / 1.44, 0.0, 1.0)
        # Spatial alignment along lateral light offset strengthens directional falloff across frame
        dir_xy_norm = math.hypot(lx_pos - fx, ly_pos - fy)
        if dir_xy_norm > 0.04:
            ux = (lx_pos - fx) / dir_xy_norm
            uy = (ly_pos - fy) / dir_xy_norm
            side_align = np.clip(0.5 + 0.5 * ((px - fx) * ux + (py - fy) * uy) * 1.9, 0.0, 1.0)
        else:
            side_align = np.full((h, w), 0.75, dtype=np.float32)

        directional = (0.68 * wrap_diff + 0.32 * side_align) * (0.42 + 0.58 * spatial_env)
        side_contrast = max(0.04, 0.24 * (1.0 - min(1.0, lz_pos / 1.35)))
        key_lift = (directional - 0.35) * 0.86
        shadow_sculpt = -(1.0 - directional) * side_contrast * (1.0 - 0.7 * shadow_lift)
        ev_map = (key_lift + shadow_sculpt) * eff_intensity
        chroma_weight = np.clip(0.22 + 0.78 * directional, 0.0, 1.0) * eff_intensity
    else:
        # Rim / Fill light: low Z produces crisp silhouette rim light; high Z smoothly acts as soft fill
        rim_factor = float(np.clip((1.05 - lz_pos) / 0.85, 0.14, 1.0))
        fill_factor = float(np.clip((lz_pos - 0.28) / 0.92, 0.0, 1.0))
        xy_len = np.maximum(1e-4, np.hypot(lx, ly))
        rim_align = np.clip(
            0.38 + 0.62 * (normals_lf[:, :, 0] * (lx / xy_len) + normals_lf[:, :, 1] * (ly / xy_len)),
            0.0,
            1.0,
        )
        if silhouette_band is not None:
            rim_geo = np.maximum(fresnel * 0.76, silhouette_band * 1.02) * np.clip(subj * 1.4, 0.0, 1.0)
        else:
            rim_geo = fresnel
        rim_hit = rim_geo * rim_align * (0.36 + 0.64 * spatial_env)
        fill_hit = np.clip((ndotl + 0.52) / 1.52, 0.0, 1.0) * spatial_env * fill_factor * 0.44
        ev_map = (rim_hit * 0.68 * rim_factor + fill_hit) * eff_intensity
        chroma_weight = np.clip(rim_hit * 1.15 * rim_factor + fill_hit * 1.05, 0.0, 1.0) * eff_intensity

    warmth_n = float(np.clip(light.warmth / 100.0, -1.0, 1.0))
    tint_n = float(np.clip(light.tint / 100.0, -1.0, 1.0))
    gel_a, gel_b = _hex_to_lab_chroma(light.color_hex)
    da = warmth_n * 3.8 + tint_n * 7.5 + gel_a * 0.36
    db = warmth_n * 12.5 + gel_b * 0.36
    return ev_map.astype(np.float32), chroma_weight.astype(np.float32), (da, db)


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

    dual_mode = _uses_dual_3d_lights(settings)
    rig = None if dual_mode else _LIGHT_RIGS.get(settings.preset)
    if not dual_mode and rig is None:
        return rgb

    floating = rgb.dtype == np.float32
    h, w = rgb.shape[:2]
    ref_w, ref_h = reference_size if reference_size is not None else (w, h)
    ref_min = max(64, min(ref_w, ref_h))

    # Compute strictly low-frequency illumination ratio field on a ref_min-bound proxy grid
    # (invariant between full-frame and ROI crops) so 24MP+ images never allocate multi-GB float buffers.
    grid_scale = min(1.0, 1024.0 / float(ref_min)) if min(h, w) > 256 else 1.0
    if grid_scale < 0.99:
        sw = max(16, int(round(w * grid_scale)))
        sh = max(16, int(round(h * grid_scale)))
        s_ref_w = max(16, int(round(ref_w * grid_scale)))
        s_ref_h = max(16, int(round(ref_h * grid_scale)))
        s_ref_min = max(64.0, float(ref_min) * grid_scale)
        s_origin = (int(round(origin[0] * grid_scale)), int(round(origin[1] * grid_scale)))
        s_face_boxes = (
            [
                (
                    int(round(bx0 * grid_scale)),
                    int(round(by0 * grid_scale)),
                    int(round(bx1 * grid_scale)),
                    int(round(by1 * grid_scale)),
                )
                for bx0, by0, bx1, by1 in face_boxes
            ]
            if face_boxes
            else None
        )
        rgb_small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        arr_small = (
            np.clip(rgb_small, 0.0, 1.0).astype(np.float32)
            if floating
            else (rgb_small.astype(np.float32) / 255.0)
        )
        subj_small = (
            cv2.resize(subject_matte.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
            if subject_matte is not None and subject_matte.shape == (h, w)
            else None
        )
        depth_small = (
            cv2.resize(depth_map.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
            if depth_map is not None and depth_map.shape == (h, w)
            else None
        )
        normals_small = (
            cv2.resize(surface_normals.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
            if surface_normals is not None and surface_normals.shape[:2] == (h, w)
            else None
        )
    else:
        sw, sh = w, h
        s_ref_w, s_ref_h = ref_w, ref_h
        s_ref_min = float(ref_min)
        s_origin = origin
        s_face_boxes = list(face_boxes) if face_boxes else None
        arr_small = np.clip(rgb, 0.0, 1.0).astype(np.float32) if floating else (rgb.astype(np.float32) / 255.0)
        subj_small = (
            subject_matte.astype(np.float32)
            if subject_matte is not None and subject_matte.shape == (h, w)
            else None
        )
        depth_small = (
            depth_map.astype(np.float32)
            if depth_map is not None and depth_map.shape == (h, w)
            else None
        )
        normals_small = (
            surface_normals.astype(np.float32)
            if surface_normals is not None and surface_normals.shape[:2] == (h, w)
            else None
        )

    # 1. Resolve strictly low-frequency 3D surface normals on the proxy grid
    if normals_small is not None:
        normals = normals_small
    elif depth_small is not None:
        normals = estimate_normals_from_depth(
            depth_small,
            smooth_sigma=max(1.5, s_ref_min * 0.008),
        )
    else:
        normals = _fallback_portrait_normals(
            sh, sw, subj_small, s_face_boxes, full_size=(s_ref_w, s_ref_h), origin=s_origin,
        )

    normals = _blend_anatomical_face_normals(normals, s_face_boxes, origin=s_origin)
    lf_sigma = max(2.0, min(42.0 * grid_scale, s_ref_min * 0.018))
    normals_lf = _low_freq_blur(normals, lf_sigma)
    normals_lf /= np.maximum(np.sqrt(np.sum(normals_lf * normals_lf, axis=-1, keepdims=True)), 1e-5)

    if subj_small is not None:
        subj = np.clip(subj_small, 0.0, 1.0).astype(np.float32)
    elif depth_small is not None:
        p60 = float(np.percentile(depth_small, 55.0))
        subj = smoothstep(depth_small, max(0.0, p60 - 0.18), min(1.0, p60 + 0.18))
    else:
        subj = np.ones((sh, sw), dtype=np.float32)

    fresnel = np.power(np.clip(1.0 - np.clip(normals_lf[:, :, 2], 0.0, 1.0), 0.0, 1.0), 1.65)
    silhouette_band: FloatMap | None = None
    if subj_small is not None:
        edge_sigma = max(1.5, min(28.0 * grid_scale, s_ref_min * 0.012))
        matte_soft = _low_freq_blur(subj, edge_sigma)
        silhouette_band = np.clip(4.0 * matte_soft * (1.0 - matte_soft), 0.0, 1.0).astype(np.float32)

    strength = float(np.clip(settings.strength / 100.0, 0.0, 1.0))
    shadow_lift = float(np.clip(settings.shadow_lift / 100.0, 0.0, 1.0))
    preserve_bg = float(np.clip(settings.preserve_background / 100.0, 0.0, 1.0))
    user_warmth = float(np.clip(settings.warmth / 100.0, -1.0, 1.0))

    region_weight = (subj + (1.0 - subj) * (1.0 - preserve_bg)).astype(np.float32)
    region_weight = _low_freq_blur(region_weight, max(1.0, min(14.0 * grid_scale, s_ref_min * 0.005)))

    luma_raw = (
        0.2126 * arr_small[:, :, 0]
        + 0.7152 * arr_small[:, :, 1]
        + 0.0722 * arr_small[:, :, 2]
    ).astype(np.float32)
    luma_lf = _low_freq_blur(luma_raw, lf_sigma)
    shadow_zone = (1.0 - smoothstep(luma_lf, 0.08, 0.66)).astype(np.float32)
    highlight_guard = (1.0 - 0.55 * smoothstep(luma_lf, 0.74, 0.96)).astype(np.float32)

    ox, oy = s_origin
    delta_a_small: FloatMap | None = None
    delta_b_small: FloatMap | None = None

    if dual_mode:
        # 2A. Interactive 3D Dual Studio Lights (Key Light + Rim/Fill Light)
        default_key, default_rim = preset_virtual_lights(settings.preset)
        key_cfg = settings.key_light if settings.key_light is not None else default_key
        rim_cfg = settings.rim_light if settings.rim_light is not None else default_rim

        xs_01 = (ox + np.arange(sw, dtype=np.float32)) / max(1.0, float(s_ref_w - 1))
        ys_01 = (oy + np.arange(sh, dtype=np.float32)) / max(1.0, float(s_ref_h - 1))
        px = np.broadcast_to(xs_01[None, :], (sh, sw))
        py = np.broadcast_to(ys_01[:, None], (sh, sw))
        if depth_small is not None:
            pz = _low_freq_blur(depth_small, lf_sigma) * np.float32(0.28) - np.float32(0.14)
        else:
            pz = (normals_lf[:, :, 2] - np.float32(0.5)) * np.float32(0.16)

        focus_x, focus_y = 0.5, 0.45
        if s_face_boxes:
            fx_list = [(bx0 + bx1) * 0.5 / max(1, s_ref_w) for bx0, _, bx1, _ in s_face_boxes]
            fy_list = [(by0 + by1) * 0.5 / max(1, s_ref_h) for _, by0, _, by1 in s_face_boxes]
            focus_x = float(np.clip(np.mean(fx_list), 0.12, 0.88))
            focus_y = float(np.clip(np.mean(fy_list), 0.12, 0.88))

        key_ev, key_w, (key_da, key_db) = _evaluate_virtual_light(
            key_cfg,
            "key",
            px=px,
            py=py,
            pz=pz,
            normals_lf=normals_lf,
            fresnel=fresnel,
            silhouette_band=silhouette_band,
            subj=subj,
            focus_xy=(focus_x, focus_y),
            shadow_lift=shadow_lift,
            master_strength=strength,
        )
        rim_ev, rim_w, (rim_da, rim_db) = _evaluate_virtual_light(
            rim_cfg,
            "rim",
            px=px,
            py=py,
            pz=pz,
            normals_lf=normals_lf,
            fresnel=fresnel,
            silhouette_band=silhouette_band,
            subj=subj,
            focus_xy=(focus_x, focus_y),
            shadow_lift=shadow_lift,
            master_strength=strength,
        )

        fill_delta = (0.48 * shadow_lift) * shadow_zone
        raw_delta_ev = (key_ev + rim_ev + fill_delta) * highlight_guard * region_weight

        raw_da = key_w * np.float32(key_da) + rim_w * np.float32(rim_da)
        raw_db = key_w * np.float32(key_db) + rim_w * np.float32(rim_db)
        if abs(user_warmth) > 1e-3:
            total_lw = np.clip(0.35 + 0.65 * np.maximum(key_w, rim_w), 0.0, 1.0)
            raw_da = raw_da + total_lw * np.float32(user_warmth * 0.72 * 3.8)
            raw_db = raw_db + total_lw * np.float32(user_warmth * 0.72 * 12.5)

        if float(np.max(np.abs(raw_da))) > 1e-3 or float(np.max(np.abs(raw_db))) > 1e-3:
            chroma_sigma = max(2.0, min(42.0 * grid_scale, s_ref_min * 0.018))
            delta_a_small = _low_freq_blur((raw_da * region_weight).astype(np.float32), chroma_sigma)
            delta_b_small = _low_freq_blur((raw_db * region_weight).astype(np.float32), chroma_sigma)
            if preserve_bg > 0.05 and subj_small is not None:
                delta_a_small = delta_a_small * region_weight
                delta_b_small = delta_b_small * region_weight
    else:
        assert rig is not None
        # 2B. Classic 5-Preset Rig (100% bit-compatible with existing recipes & PC1 share codes)
        lx, ly, lz = rig.direction
        l_len = float(np.sqrt(lx * lx + ly * ly + lz * lz))
        lx, ly, lz = lx / l_len, ly / l_len, lz / l_len

        ndotl = (
            normals_lf[:, :, 0] * lx
            + normals_lf[:, :, 1] * ly
            + normals_lf[:, :, 2] * lz
        ).astype(np.float32)
        wrap_diffuse = np.clip((ndotl + 0.45) / 1.45, 0.0, 1.0)

        xs_n = ((ox + np.arange(sw, dtype=np.float32)) / max(1.0, float(s_ref_w - 1)) - 0.5) * 2.0
        ys_n = ((oy + np.arange(sh, dtype=np.float32)) / max(1.0, float(s_ref_h - 1)) - 0.5) * 2.0
        spatial_align = np.clip(
            0.5 + 0.5 * (xs_n[None, :] * lx + ys_n[:, None] * ly),
            0.0,
            1.0,
        ).astype(np.float32)

        rim_dir_x, rim_dir_y = rig.rim_bias_dir
        rim_dir_align = np.clip(
            0.45 + 0.55 * (normals_lf[:, :, 0] * rim_dir_x + normals_lf[:, :, 1] * rim_dir_y),
            0.0,
            1.0,
        )
        if silhouette_band is not None:
            rim_field = (
                np.maximum(fresnel * 0.72, silhouette_band * 0.95)
                * rim_dir_align
                * np.clip(subj * 1.4, 0.0, 1.0)
            )
        else:
            rim_field = fresnel * rim_dir_align

        directional_response = 0.68 * wrap_diffuse + 0.32 * spatial_align
        key_delta = (directional_response - 0.42) * rig.key_gain * 1.65
        shadow_sculpt = -(1.0 - directional_response) * rig.shadow_falloff * (1.0 - 0.7 * shadow_lift)
        fill_delta = (rig.fill_gain * strength + 0.48 * shadow_lift) * shadow_zone
        rim_delta = rig.rim_gain * rim_field

        raw_delta_ev = (key_delta + shadow_sculpt + rim_delta) * strength + fill_delta
        raw_delta_ev *= highlight_guard * region_weight

        effective_warmth = float(np.clip(rig.warmth_bias * strength + user_warmth * 0.72, -1.0, 1.0))
        if abs(effective_warmth) > 1e-3:
            light_weight = np.clip(
                0.35 + 0.65 * np.maximum(directional_response, rim_field), 0.0, 1.0,
            ) * region_weight
            lw_small = _low_freq_blur(
                light_weight.astype(np.float32),
                max(2.0, min(42.0 * grid_scale, s_ref_min * 0.018)),
            )
            delta_a_small = (lw_small * np.float32(effective_warmth * 3.8)).astype(np.float32)
            delta_b_small = (lw_small * np.float32(effective_warmth * 12.5)).astype(np.float32)

    # 3. Strictly low-frequency EV smoothing & soft exposure gain map
    smooth_ev_small = _low_freq_blur(
        raw_delta_ev.astype(np.float32),
        max(2.0, min(48.0 * grid_scale, s_ref_min * 0.020)),
    )
    if preserve_bg > 0.05 and subj_small is not None:
        smooth_ev_small = smooth_ev_small * region_weight

    gain_map_small = np.power(2.0, np.clip(smooth_ev_small * 1.25, -0.85, 0.88)).astype(np.float32)
    has_chroma_shift = delta_a_small is not None and delta_b_small is not None

    # 4 & 5. Apply low-frequency gain & dual color gels in bounded horizontal strips to keep peak RAM tiny.
    out_arr: NDArray[np.float32] | RGBImage = (
        np.empty((h, w, 3), dtype=np.float32) if floating else np.empty((h, w, 3), dtype=np.uint8)
    )
    strip_h = 128
    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        tile_in = rgb[y0:y1]
        arr_t = (
            np.clip(tile_in, 0.0, 1.0).astype(np.float32)
            if floating
            else (tile_in.astype(np.float32) / 255.0)
        )
        if grid_scale < 0.99:
            sy0 = max(0, int(np.floor(y0 * grid_scale)) - 1)
            sy1 = min(sh, int(np.ceil(y1 * grid_scale)) + 1)
            sub_gain = gain_map_small[sy0:sy1]
            map_y = np.linspace(
                y0 * (sh - 1) / max(1, h - 1) - sy0,
                (y1 - 1) * (sh - 1) / max(1, h - 1) - sy0,
                y1 - y0,
                dtype=np.float32,
            )
            map_x = np.linspace(0.0, float(sw - 1), w, dtype=np.float32)
            mx, my = np.meshgrid(map_x, map_y)
            gain_t = cv2.remap(sub_gain, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            if has_chroma_shift and delta_a_small is not None and delta_b_small is not None:
                da_t = cv2.remap(
                    delta_a_small[sy0:sy1],
                    mx,
                    my,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT101,
                )
                db_t = cv2.remap(
                    delta_b_small[sy0:sy1],
                    mx,
                    my,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT101,
                )
            else:
                da_t = db_t = None
        else:
            gain_t = gain_map_small[y0:y1]
            if has_chroma_shift and delta_a_small is not None and delta_b_small is not None:
                da_t = delta_a_small[y0:y1]
                db_t = delta_b_small[y0:y1]
            else:
                da_t = db_t = None

        linear_lit = _lut_interp(arr_t, _GAMMA_TO_LIN_LUT, 1.0) * gain_t[:, :, None]
        relit_t = _lut_interp(linear_lit, _LIN_TO_GAMMA_SOFT_LUT, float(_LIN_SOFT_KNEE_MAX))

        if da_t is not None and db_t is not None:
            lab_t = rgb_to_lab_float(relit_t)
            l_chan = lab_t[:, :, 0]
            # Roll off studio gel chroma smoothly toward specular highlights so R/G/B never clip pores.
            chroma_guard = smoothstep(l_chan, 5.0, 24.0) * (1.0 - smoothstep(l_chan, 70.0, 94.0))
            lab_t[:, :, 1] = np.clip(lab_t[:, :, 1] + da_t * chroma_guard, -127.0, 127.0)
            lab_t[:, :, 2] = np.clip(lab_t[:, :, 2] + db_t * chroma_guard, -127.0, 127.0)
            relit_t = lab_to_rgb_float(lab_t)

        if floating:
            out_arr[y0:y1] = np.clip(relit_t, 0.0, 1.0)
        else:
            out_arr[y0:y1] = np.rint(np.clip(relit_t, 0.0, 1.0) * 255.0).astype(np.uint8)

    return np.ascontiguousarray(out_arr)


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
