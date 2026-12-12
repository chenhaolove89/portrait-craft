"""AI semantic hair retouching (Route B-2): scalp hair-part filling & luminous hair shine.

Driven by AI FaceParsing hair/skin/hat masks and normalized 0..1 user parameters.
Zero slider always returns an untouched copy. Hair volume (crown lift) lives in geometry.py
so all warps compose in a single native float32 remap pass without double interpolation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import FACE_OVAL, Landmarks, Mask, RGBImage
from portrait_craft.retouch.skin_sculpt import (
    _fast_gaussian_blur,
    effective_face_width,
    face_axes,
    weighted_blur,
)
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

FloatMap = NDArray[np.float32]


def _build_forehead_skin_guard(
    lab: NDArray[np.float32],
    skin_mask: Mask,
    oval_mask: Mask,
    face_width: float,
    face_parsing: FaceParsingMaps | None,
) -> FloatMap:
    """Protect continuous bare forehead skin extending above FACE_OVAL without shielding narrow scalp slits."""
    h, w = lab.shape[:2]
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    skin_core = (skin_mask > 140) | (oval_mask > 128)
    if int(np.count_nonzero(skin_core)) < 24:
        return (oval_mask > 128).astype(np.float32)

    ref_sample = skin_mask > 160
    if int(np.count_nonzero(ref_sample)) < 24:
        ref_sample = skin_core
    skin_l = float(np.median(light[ref_sample]))
    skin_a = float(np.median(a_ch[ref_sample]))
    skin_b = float(np.median(b_ch[ref_sample]))

    chroma_dist = np.hypot(a_ch - skin_a, b_ch - skin_b)
    dark_hair_cut = max(24.0, min(46.0, skin_l - 22.0))
    skin_like = (
        (light >= max(34.0, skin_l - 17.0))
        & (light <= min(96.0, skin_l + 18.0))
        & (chroma_dist <= 15.5)
    )
    has_fp = (
        face_parsing is not None
        and face_parsing.skin.shape == (h, w)
        and face_parsing.hair.shape == (h, w)
    )
    if has_fp and face_parsing is not None:
        fp_skin = np.clip(face_parsing.skin, 0.0, 1.0)
        fp_hair = np.clip(face_parsing.hair, 0.0, 1.0)
        skin_like = (skin_like & (fp_hair < 0.55)) | ((fp_skin >= 0.45) & (fp_hair < 0.45))

    skin_domain = (skin_core | skin_like).astype(np.uint8) * 255
    # Morphological opening strips narrow crown scalp parting slits (width <= ~7% of face_width)
    # while keeping continuous open forehead skin intact above FACE_OVAL.
    r_open = max(5, min(16, int(round(face_width * 0.036))))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_open * 2 + 1, r_open * 2 + 1))
    opened = cv2.morphologyEx(skin_domain, cv2.MORPH_OPEN, k_open)

    num_lbl, labels, _, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    forehead_u8 = (oval_mask > 128).astype(np.uint8) * 255
    if num_lbl > 1:
        core_labels = labels[skin_core]
        core_labels = core_labels[core_labels > 0]
        if len(core_labels) > 0:
            vals, counts = np.unique(core_labels, return_counts=True)
            main_lbl = int(vals[int(np.argmax(counts))])
            forehead_u8 = np.maximum(forehead_u8, (labels == main_lbl).astype(np.uint8) * 255)

    # Restore curved hairline border slightly rounded by MORPH_OPEN without spilling into dark hair
    # or deep crown parting slits.
    r_dil = max(3, min(10, int(round(face_width * 0.022))))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_dil * 2 + 1, r_dil * 2 + 1))
    restored = cv2.dilate(forehead_u8, k_dil)
    if has_fp and face_parsing is not None:
        not_dark_hair = ((light > dark_hair_cut) & (face_parsing.hair < 0.65)).astype(np.uint8) * 255
    else:
        not_dark_hair = (light > dark_hair_cut).astype(np.uint8) * 255
    forehead_u8 = np.maximum(forehead_u8, cv2.bitwise_and(restored, not_dark_hair))

    blur_sig = max(1.0, face_width * 0.008)
    return np.clip(
        cv2.GaussianBlur(forehead_u8.astype(np.float32) / 255.0, (0, 0), blur_sig),
        0.0,
        1.0,
    ).astype(np.float32)


def _resolve_hair_mask(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    face_width: float,
    face_parsing: FaceParsingMaps | None,
) -> tuple[FloatMap, FloatMap, FloatMap, NDArray[np.float32], NDArray[np.float32]]:
    """Return (hair_weight, crown_region, forehead_guard, right_axis, down_axis) excluding face skin, hats & clips."""
    h, w = image.shape[:2]
    right_axis, down_axis, _ = face_axes(landmarks)

    oval_pts = np.rint(landmarks[list(FACE_OVAL)]).astype(np.int32)
    oval_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(oval_mask, [oval_pts], 255)
    oval_pad = max(2, round(face_width * 0.015))
    ok = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (oval_pad * 2 + 1, oval_pad * 2 + 1))
    oval_soft = cv2.GaussianBlur(cv2.dilate(oval_mask, ok).astype(np.float32) / 255.0, (0, 0), max(1.2, oval_pad * 0.7))

    lab = rgb_to_lab(image)
    forehead_guard = np.maximum(
        oval_soft,
        _build_forehead_skin_guard(lab, skin_mask, oval_mask, face_width, face_parsing),
    ).astype(np.float32)

    # Build crown/scalp-part search band above forehead top (landmark 10), strictly outside open forehead skin.
    forehead_top = landmarks[10]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rel_x = (xx - forehead_top[0]) * right_axis[0] + (yy - forehead_top[1]) * right_axis[1]
    rel_up = -((xx - forehead_top[0]) * down_axis[0] + (yy - forehead_top[1]) * down_axis[1])
    crown_h = smoothstep(rel_up, -face_width * 0.04, face_width * 0.08) * (
        1.0 - smoothstep(rel_up, face_width * 0.45, face_width * 0.75)
    )
    crown_w = 1.0 - smoothstep(np.abs(rel_x), face_width * 0.36, face_width * 0.58)
    crown_region = (crown_h * crown_w * (1.0 - forehead_guard)).astype(np.float32)

    if face_parsing is not None and float(face_parsing.hair.max()) > 0.25:
        hair_prob = np.clip(face_parsing.hair, 0.0, 1.0)
        excl = np.clip(
            face_parsing.hat * 1.4
            + face_parsing.earrings * 1.4
            + face_parsing.clothing
            + face_parsing.eyeglass_frame * 1.4,
            0.0,
            1.0,
        )
        hair_w = hair_prob * (1.0 - excl) * (1.0 - forehead_guard * 0.92)
    else:
        # Geometric fallback when SegFormer is not installed: dark/rich hair crown strictly outside bare forehead skin.
        light = lab[:, :, 0]
        core_skin = skin_mask > 170
        skin_l = float(np.median(light[core_skin])) if int(np.count_nonzero(core_skin)) >= 24 else 68.0
        # Hair around head crown extending slightly outward along sides & top
        head_hull = np.vstack((
            landmarks[list(FACE_OVAL)],
            forehead_top - down_axis * (face_width * 0.65) - right_axis * (face_width * 0.58),
            forehead_top - down_axis * (face_width * 0.65) + right_axis * (face_width * 0.58),
        ))
        head_bin = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(head_bin, cv2.convexHull(np.rint(head_hull).astype(np.int32)), 255)
        # Strict dark/chestnut luminance threshold so fair or slightly shaded forehead skin is NEVER classified as hair.
        dark_lo = max(20.0, min(44.0, skin_l - 26.0))
        dark_hi = max(34.0, min(58.0, skin_l - 13.0))
        hair_luma = 1.0 - smoothstep(light, dark_lo, dark_hi)
        head_region = (head_bin.astype(np.float32) / 255.0) * (1.0 - forehead_guard)
        dark_hair = head_region * hair_luma
        # Close narrow silver/white strands embedded inside darker hair without grabbing open bright sky or forehead.
        close_r = max(3, min(14, round(face_width * 0.025)))
        ck_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1))
        closed_bin = cv2.morphologyEx((dark_hair > 0.32).astype(np.uint8) * 255, cv2.MORPH_CLOSE, ck_h)
        closed_soft = cv2.GaussianBlur(closed_bin.astype(np.float32) / 255.0, (0, 0), 1.0)
        hair_w = np.maximum(dark_hair, closed_soft * head_region)

    return (
        np.clip(hair_w, 0.0, 1.0),
        np.clip(crown_region, 0.0, 1.0),
        np.clip(forehead_guard, 0.0, 1.0),
        right_axis,
        down_axis,
    )


_RIGHT_BROW_TOP_IDX: tuple[int, ...] = (70, 63, 105, 66, 107)
_LEFT_BROW_TOP_IDX: tuple[int, ...] = (336, 296, 334, 293, 300)


def _estimate_local_hair_tangent_angle(
    roi_l: FloatMap,
    border_mask: NDArray[np.bool_],
    fallback_angle: float,
) -> float:
    """Measure the true dominant hairline/strand tangent angle via structure tensor on real hair border pixels."""
    if int(np.count_nonzero(border_mask)) < 20:
        return fallback_angle
    gx = cv2.Sobel(roi_l, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(roi_l, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    jxx = float(np.mean((gx * gx)[border_mask]))
    jyy = float(np.mean((gy * gy)[border_mask]))
    jxy = float(np.mean((gx * gy)[border_mask]))
    trace = jxx + jyy
    if trace < 4.0:
        return fallback_angle
    coherency = float(np.hypot(jxx - jyy, 2.0 * jxy)) / (trace + 1e-4)
    if coherency < 0.14:
        return fallback_angle
    # Dominant gradient normal is 0.5 * atan2(2*jxy, jxx - jyy); strand/hairline tangent is perpendicular (+pi/2).
    grad_ang = 0.5 * float(np.arctan2(2.0 * jxy, jxx - jyy))
    return grad_ang + float(np.pi * 0.5)


def _filter_main_hair_components(
    hair_solid_u8: NDArray[np.uint8],
    d_rel: FloatMap,
    face_width: float,
) -> NDArray[np.bool_]:
    """Keep only true main hair masses connected to upper/side hairline crown; reject shadow-skin blobs & stray hairs."""
    rh, rw = hair_solid_u8.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(hair_solid_u8, connectivity=8)
    if num_labels <= 1:
        return np.zeros((rh, rw), dtype=np.bool_)

    min_area = max(48, int(round(face_width * face_width * 0.0012)))
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max()) if len(areas) > 0 else 0
    if max_area < min_area:
        return np.zeros((rh, rw), dtype=np.bool_)

    keep = np.zeros((rh, rw), dtype=np.bool_)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        touches_crown_border = (
            by <= 2
            or ((bx <= 2 or bx + bw >= rw - 2) and by < int(rh * 0.72))
        )
        cx_i = int(np.clip(round(float(centroids[lbl, 0])), 0, rw - 1))
        cy_i = int(np.clip(round(float(centroids[lbl, 1])), 0, rh - 1))
        upper_main_mass = (
            float(d_rel[cy_i, cx_i]) <= face_width * 0.02
            and area >= max(min_area, int(max_area * 0.25))
        )
        if touches_crown_border or upper_main_mass:
            keep |= labels == lbl
    return keep


def _sparse_unidirectional_wisps(
    shape: tuple[int, int],
    angle_rad: float,
    sigma_along: float,
    sigma_perp: float,
    *,
    seed: int,
    z_threshold: float = 1.08,
) -> FloatMap:
    """Non-periodic, single-axis, one-sided high-quantile sparse baby-hair wisps in [0, 1].

    Guarantees >=86% of pixels are strictly 0.0 (zero alternating light/dark wood-grain waves).
    """
    rh, rw = shape
    if rh < 4 or rw < 4:
        return np.zeros((rh, rw), dtype=np.float32)
    diag = int(np.ceil(np.hypot(rh, rw))) + 12
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=(diag, diag)).astype(np.float32)
    stretched = cv2.GaussianBlur(
        noise,
        (0, 0),
        sigmaX=float(max(1.6, sigma_along)),
        sigmaY=float(max(0.50, sigma_perp)),
    )
    center = (diag * 0.5, diag * 0.5)
    rot_m = cv2.getRotationMatrix2D(center, float(-np.degrees(angle_rad)), 1.0)
    rot_m[0, 2] += rw * 0.5 - center[0]
    rot_m[1, 2] += rh * 0.5 - center[1]
    aligned = cv2.warpAffine(
        stretched,
        rot_m,
        (rw, rh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    std = max(1e-4, float(aligned.std()))
    z = (aligned - float(aligned.mean())) / std
    return np.clip((z - z_threshold) / 1.35, 0.0, 1.0).astype(np.float32)


def _apply_hairline_fluff_fill(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    face_width: float,
    strength: float,
    right_axis: NDArray[np.float32],
    down_axis: NDArray[np.float32],
    *,
    face_parsing: FaceParsingMaps | None = None,
    protect_mask: FloatMap | None = None,
) -> RGBImage:
    """Restrained M-shaped receding hairline corner fluff & scalp micro-transition fill (Route H3).

    Anti-wig-edge & anti-temple-streak invariants:
    - Strictly zero geometric warping (preserves native facial thirds / bone structure 100%).
    - Strictly rejects shaded smooth temple skin and isolated stray hairs from `hair_solid` via
      semantic skin exclusion (or tight dark-threshold + crown-connected-component filtering).
    - Focuses on sparse scalp gaps between real hair roots plus a tightly bounded 3..8 px
      root-adjacent soft edge; root wisps (<= 5 px) follow the measured structure-tensor hair
      tangent angle and are gated by real local hair-edge gradients (strictly 0 on smooth skin).
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.001 or face_width < 24.0 or len(landmarks) <= 338:
        return image

    h, w = image.shape[:2]
    forehead_top = landmarks[10]
    brow_pts = landmarks[list(_RIGHT_BROW_TOP_IDX + _LEFT_BROW_TOP_IDX)]
    brow_min_down = float(np.min((brow_pts - forehead_top) @ down_axis))
    # Tight forehead + M-temple ROI (generous upward reach covers high M-shaped receding hairline arches).
    rx_span = face_width * 0.72
    up_span = face_width * 0.56
    dn_span = max(face_width * 0.26, brow_min_down + face_width * 0.06)
    corners = np.array([
        forehead_top - right_axis * rx_span - down_axis * up_span,
        forehead_top + right_axis * rx_span - down_axis * up_span,
        forehead_top - right_axis * rx_span + down_axis * dn_span,
        forehead_top + right_axis * rx_span + down_axis * dn_span,
    ], dtype=np.float32)
    x0 = max(0, int(np.floor(float(corners[:, 0].min()))))
    y0 = max(0, int(np.floor(float(corners[:, 1].min()))))
    x1 = min(w, int(np.ceil(float(corners[:, 0].max()))))
    y1 = min(h, int(np.ceil(float(corners[:, 1].max()))))
    if x1 - x0 < 16 or y1 - y0 < 12:
        return image

    rh, rw = y1 - y0, x1 - x0
    sub_rgb = image[y0:y1, x0:x1]
    sub_skin_u8 = skin_mask[y0:y1, x0:x1]
    lab = rgb_to_lab(sub_rgb)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Reference forehead skin lightness/chroma from clean lower-forehead skin.
    skin_core = sub_skin_u8 > 150
    if int(np.count_nonzero(skin_core)) < 24:
        return image
    skin_l_med = float(np.median(l_ch[skin_core]))
    skin_a_med = float(np.median(a_ch[skin_core]))
    skin_b_med = float(np.median(b_ch[skin_core]))

    # Build forehead anatomical coordinates (x_rel across temples, d_rel downward from landmark 10) first
    # so both SegFormer and geometric-fallback hair localization respect exact brow safety & 3/4 yaw temples.
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - float(forehead_top[0])
    dy = yy - float(forehead_top[1])
    x_rel = dx * float(right_axis[0]) + dy * float(right_axis[1])
    d_rel = dx * float(down_axis[0]) + dy * float(down_axis[1])

    # Build explicit eyebrow exclusion mask (protects both eyebrows + upper-brow skin margin without
    # clipping the curved M-temple hairline arches on high-forehead or 3/4 yaw portraits).
    brow_excl_u8 = np.zeros((rh, rw), dtype=np.uint8)
    for b_idx in (_RIGHT_BROW_TOP_IDX, _LEFT_BROW_TOP_IDX):
        b_local = np.rint(landmarks[list(b_idx)] - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
        if len(np.unique(b_local, axis=0)) >= 3:
            cv2.fillConvexPoly(brow_excl_u8, cv2.convexHull(b_local), 255)
    brow_pad = max(6, int(round(face_width * 0.055)))
    brow_excl_u8 = cv2.dilate(
        brow_excl_u8,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (brow_pad * 2 + 1, brow_pad * 2 + 1)),
    )
    brow_guard = 1.0 - cv2.GaussianBlur(brow_excl_u8.astype(np.float32) / 255.0, (0, 0), max(2.0, brow_pad * 0.35))

    # Obtain unclipped raw hair & skin semantic probability maps along the forehead boundary.
    has_parsing = (
        face_parsing is not None
        and face_parsing.hair.shape == (h, w)
        and float(face_parsing.hair[y0:y1, x0:x1].max()) > 0.25
    )
    if has_parsing and face_parsing is not None:
        fp_hair = np.clip(face_parsing.hair[y0:y1, x0:x1], 0.0, 1.0)
        fp_skin = np.clip(face_parsing.skin[y0:y1, x0:x1], 0.0, 1.0)
        excl = np.clip(
            face_parsing.hat[y0:y1, x0:x1] * 1.4
            + face_parsing.eyeglass_frame[y0:y1, x0:x1] * 1.4
            + face_parsing.clothing[y0:y1, x0:x1],
            0.0,
            1.0,
        )
        raw_hair = fp_hair * (1.0 - excl) * brow_guard
        raw_skin = np.clip(
            np.maximum(fp_skin, sub_skin_u8.astype(np.float32) / 255.0),
            0.0,
            1.0,
        )
        # Strict semantic gate: hair_solid must have high hair prob AND low skin prob (zero shaded-skin false positives).
        hair_solid_u8 = ((fp_hair >= 0.55) & (fp_skin < 0.48) & (raw_hair >= 0.50)).astype(np.uint8) * 255
    else:
        # Geometric fallback when SegFormer is absent: strict dark-hair luminance gate + crown connectivity
        # ensures shaded smooth temple skin (8..16 L* darker than mid-forehead) is NEVER misclassified as hair.
        oval_u8 = np.zeros((rh, rw), dtype=np.uint8)
        local_oval = np.rint(landmarks[list(FACE_OVAL)] - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
        if len(np.unique(local_oval, axis=0)) >= 3:
            cv2.fillPoly(oval_u8, [local_oval], 255)
        raw_skin = np.maximum(
            sub_skin_u8.astype(np.float32) / 255.0,
            cv2.GaussianBlur(oval_u8.astype(np.float32) / 255.0, (0, 0), max(1.5, face_width * 0.01)),
        )
        above_lower_face = 1.0 - smoothstep(
            d_rel,
            max(face_width * 0.16, brow_min_down * 0.92),
            max(face_width * 0.26, brow_min_down * 1.18),
        )
        dark_thr = min(36.0, skin_l_med - 18.0)
        dark_prob = 1.0 - smoothstep(l_ch, max(10.0, dark_thr - 12.0), dark_thr)
        raw_hair = np.clip(dark_prob * above_lower_face * brow_guard, 0.0, 1.0)
        hair_solid_u8 = ((raw_hair >= 0.50) & (l_ch <= dark_thr)).astype(np.uint8) * 255

    # Remove tiny dark skin specks / isolated single stray hairs via morphological open + main-crown CC filter.
    min_root_r = max(1, min(4, int(round(face_width * 0.0035))))
    if min_root_r >= 2:
        hair_solid_u8 = cv2.morphologyEx(
            hair_solid_u8,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min_root_r * 2 + 1, min_root_r * 2 + 1)),
        )
    hair_solid = _filter_main_hair_components(hair_solid_u8, d_rel, face_width)
    if int(np.count_nonzero(hair_solid)) < 24:
        return image

    # Pose-adaptive left/right M-temple lateral bounds anchored to actual FaceMesh temple landmarks
    # (103/54/21 on image-left temple, 332/284/251 on image-right temple) so 3/4 yaw portraits align accurately.
    r_outer_x = float(np.max(np.abs((landmarks[[103, 54, 21]] - forehead_top) @ right_axis))) / max(16.0, face_width)
    l_outer_x = float(np.max(np.abs((landmarks[[332, 284, 251]] - forehead_top) @ right_axis))) / max(16.0, face_width)
    r_outer_x = float(np.clip(r_outer_x, 0.30, 0.66))
    l_outer_x = float(np.clip(l_outer_x, 0.30, 0.66))

    x_norm = x_rel / max(16.0, face_width)
    r_side_peak = smoothstep(-x_norm, r_outer_x * 0.26, r_outer_x * 0.52) * (
        1.0 - smoothstep(-x_norm, r_outer_x * 1.06, r_outer_x * 1.26)
    )
    l_side_peak = smoothstep(x_norm, l_outer_x * 0.26, l_outer_x * 0.52) * (
        1.0 - smoothstep(x_norm, l_outer_x * 1.06, l_outer_x * 1.26)
    )
    temple_peak = np.maximum(r_side_peak, l_side_peak)
    abs_x_norm = np.abs(x_norm)
    center_whisper = (1.0 - smoothstep(abs_x_norm, 0.08, 0.20)) * 0.20
    lateral_w = np.clip(np.maximum(temple_peak, center_whisper), 0.0, 1.0)
    # Keep center mid-forehead strictly clean while following curved outer M-temple hairline arches smoothly.
    center_floor = max(face_width * 0.03, brow_min_down * 0.36)
    temple_floor = max(face_width * 0.14, brow_min_down * 0.92)
    lower_start = center_floor + temple_peak * (temple_floor - center_floor) * 0.78
    lower_end = lower_start + max(face_width * 0.055, 8.0)
    vertical_w = (
        smoothstep(d_rel, -face_width * 0.52, -face_width * 0.22)
        * (1.0 - smoothstep(d_rel - lower_start, 0.0, np.maximum(4.0, lower_end - lower_start)))
    )
    m_zone = lateral_w * vertical_w * brow_guard
    if float(m_zone.max()) < 0.05:
        return image

    # Protect bright hair accessories / glasses / pure white background.
    hair_l_med = float(np.median(l_ch[hair_solid]))
    hair_a_med = float(np.median(a_ch[hair_solid]))
    hair_b_med = float(np.median(b_ch[hair_solid]))
    # Very pale blonde/platinum hair has minimal scalp contrast -> keep ultra subtle.
    contrast_scale = 0.35 if skin_l_med - hair_l_med < 6.0 else 1.0

    # Tightly bounded root-adjacent outer transition band (4..7.5 px max -> NEVER spills onto open forehead skin!).
    edge_depth = float(np.clip(face_width * 0.0065, 4.0, 7.5))
    dist_out = cv2.distanceTransform((~hair_solid).astype(np.uint8), cv2.DIST_L2, 3)
    dist_norm = dist_out / max(2.0, edge_depth)

    # Local native hair-root density guard rejects isolated specks while locking onto real hairline edges.
    hair_sample_w = hair_solid.astype(np.float32)
    root_density = _fast_gaussian_blur(hair_sample_w, max(3.0, edge_depth * 1.2))
    density_gate = smoothstep(root_density, 0.06, 0.22)

    # Layer 1A (Tight outer anti-aliased root edge): strictly confined within 0 < dist_out <= edge_depth (<= 7.5 px).
    core_outer = np.exp(-2.8 * np.power(np.clip(dist_norm, 0.0, 2.0), 1.35)).astype(np.float32)
    core_outer *= (1.0 - smoothstep(dist_norm, 0.56, 0.98)) * (dist_out > 0.0).astype(np.float32)

    # Layer 1B (Sparse scalp show-through between real hairline roots/baby-hairs near main hair mass).
    # Strictly gated by morphological closing between real hair strands so open bare forehead skin stays 0.0!
    near_hair_r = max(8.0, min(28.0, face_width * 0.024))
    near_main_hair = (1.0 - smoothstep(dist_out, near_hair_r * 0.58, near_hair_r)).astype(np.float32)
    inner_sparse = smoothstep(raw_hair, 0.12, 0.52) * (1.0 - smoothstep(raw_hair, 0.62, 0.88)) * near_main_hair
    scalp_pale = smoothstep(
        l_ch,
        max(20.0, hair_l_med + 6.0),
        max(34.0, skin_l_med - 10.0),
    )

    # Morphological closing strictly between main hair & immediate fine root strands captures pale scalp gaps
    # inside sparse hairline fringes while remaining strictly 0.0 on open bare foundation skin.
    root_strands = (
        (l_ch <= min(54.0, skin_l_med - 9.0))
        & (dist_out <= near_hair_r)
        & (brow_guard > 0.5)
    )
    close_r = max(3, min(14, int(round(face_width * 0.012))))
    closed_roots = cv2.morphologyEx(
        (hair_solid | root_strands).astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1)),
    )
    scalp_gap = ((closed_roots > 128) & (~hair_solid)).astype(np.float32) * near_main_hair
    if float(scalp_gap.max()) > 0.0:
        scalp_gap = cv2.GaussianBlur(scalp_gap, (0, 0), max(1.0, min(2.4, edge_depth * 0.28)))

    inner_band = np.maximum(inner_sparse, scalp_gap * 0.95) * scalp_pale

    # Skin-side topology fence: grow skin-chromatic forehead/scalp pixels ONLY from the connected
    # face-skin domain (blocked by `hair_solid`). Reaches high foreheads & sparse root gaps above FACE_OVAL
    # while rejecting neutral white/gray studio walls via chroma floor + hair-wall topological barrier.
    chroma_dist = np.hypot(a_ch - skin_a_med, b_ch - skin_b_med)
    skin_chroma_ref = float(np.hypot(skin_a_med, skin_b_med))
    pix_chroma = np.hypot(a_ch, b_ch)
    chroma_floor_ok = (pix_chroma >= max(3.5, skin_chroma_ref * 0.35)) if skin_chroma_ref > 6.0 else np.ones_like(l_ch, dtype=np.bool_)
    skin_like = (
        (chroma_dist <= 14.5)
        & chroma_floor_ok
        & (l_ch >= max(20.0, hair_l_med + 5.0))
        & (l_ch <= min(92.0, skin_l_med + 16.0))
        & (~hair_solid)
    )
    skin_domain_u8 = (((raw_skin > 0.25) & chroma_floor_ok) | skin_like).astype(np.uint8) * 255
    skin_domain_u8[hair_solid] = 0
    s_num, s_lbl, _, _ = cv2.connectedComponentsWithStats(skin_domain_u8, connectivity=8)
    skin_connected_u8 = np.zeros((rh, rw), dtype=np.uint8)
    if s_num > 1:
        core_labels = s_lbl[skin_core & (~hair_solid)]
        core_labels = core_labels[core_labels > 0]
        if len(core_labels) > 0:
            vals, counts = np.unique(core_labels, return_counts=True)
            main_skin_lbl = int(vals[int(np.argmax(counts))])
            skin_connected_u8 = (s_lbl == main_skin_lbl).astype(np.uint8) * 255
    if int(np.count_nonzero(skin_connected_u8)) == 0:
        skin_connected_u8 = (raw_skin > 0.22).astype(np.uint8) * 255
    skin_dil_r = max(1, min(3, int(round(face_width * 0.0025))))
    skin_support = cv2.dilate(
        skin_connected_u8,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (skin_dil_r * 2 + 1, skin_dil_r * 2 + 1)),
    )
    skin_fence = cv2.GaussianBlur(skin_support.astype(np.float32) / 255.0, (0, 0), max(0.8, skin_dil_r * 0.45))

    # Sample local neighboring hair color smoothly via weighted blur from solid hair roots.
    sample_sigma = max(4.0, edge_depth * 2.4)
    w_support = _fast_gaussian_blur(hair_sample_w, sample_sigma)
    loc_hl = np.where(w_support > 1e-3, weighted_blur(l_ch, hair_sample_w, sample_sigma), hair_l_med)
    loc_ha = np.where(w_support > 1e-3, weighted_blur(a_ch, hair_sample_w, sample_sigma), hair_a_med)
    loc_hb = np.where(w_support > 1e-3, weighted_blur(b_ch, hair_sample_w, sample_sigma), hair_b_med)

    # Anti-muddy-gray chromatic target: warm translucent convergence between hair tone and skin tone.
    target_l = np.clip(loc_hl + np.maximum(6.0, (skin_l_med - loc_hl) * 0.24), 16.0, max(24.0, skin_l_med - 8.0))
    target_a = loc_ha * 0.68 + skin_a_med * 0.32
    target_b = loc_hb * 0.68 + skin_b_med * 0.32

    # Purely smooth core scalp convergence alpha (zero wave modulation, zero fingerprint/wood-grain ripples).
    core_raw = np.maximum(core_outer * density_gate, inner_band)
    core_raw = cv2.GaussianBlur(core_raw, (0, 0), max(0.8, min(1.8, edge_depth * 0.20)))
    core_alpha = np.clip(
        core_raw * m_zone * skin_fence * scalp_pale * np.float32(0.46 * s * contrast_scale),
        0.0,
        0.48,
    )

    # Layer 2 (Ultra-tight root-hugging micro-wisps): strictly <= 5 px from real hair roots,
    # aligned to the MEASURED structure-tensor tangent of neighboring real hair strands (never hardcoded +/-0.68),
    # and gated by real local hair-edge gradient so smooth bare forehead skin gets strictly 0.0 modification.
    wisp_max_d = min(5.0, edge_depth * 0.72)
    wisp_norm = dist_out / max(1.8, wisp_max_d)
    gx_l = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_l = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    local_hair_grad = cv2.GaussianBlur(
        np.hypot(gx_l, gy_l).astype(np.float32),
        (0, 0),
        max(1.2, wisp_max_d * 0.55),
    )
    hair_grad_gate = smoothstep(local_hair_grad, 2.0, 6.0)

    wisp_decay = (
        np.exp(-3.4 * np.clip(wisp_norm, 0.0, 2.0)).astype(np.float32)
        * (1.0 - smoothstep(wisp_norm, 0.48, 0.96))
        * (dist_out > 0.0).astype(np.float32)
        * density_gate
        * hair_grad_gate
        * m_zone
        * skin_fence
        * scalp_pale
    )
    sparse_wisp_map = np.zeros((rh, rw), dtype=np.float32)
    base_down_ang = float(np.arctan2(float(down_axis[1]), float(down_axis[0])))
    # Measure true local hair-strand tangent angle independently per temple side from real hairline border pixels.
    for side_idx, side_cond in (
        (0, x_rel < 0.0),
        (1, x_rel >= 0.0),
    ):
        side_active = (wisp_decay > 0.02) & side_cond
        if int(np.count_nonzero(side_active)) < 12:
            continue
        sy, sx = np.nonzero(side_active)
        sy0, sy1 = max(0, int(sy.min()) - 4), min(rh, int(sy.max()) + 5)
        sx0, sx1 = max(0, int(sx.min()) - 4), min(rw, int(sx.max()) + 5)
        border_sample = (
            (dist_out[sy0:sy1, sx0:sx1] <= max(4.0, edge_depth))
            & (local_hair_grad[sy0:sy1, sx0:sx1] >= 3.0)
            & side_cond[sy0:sy1, sx0:sx1]
        )
        flow_ang = _estimate_local_hair_tangent_angle(
            l_ch[sy0:sy1, sx0:sx1],
            border_sample,
            base_down_ang,
        )
        side_wisps = _sparse_unidirectional_wisps(
            (sy1 - sy0, sx1 - sx0),
            flow_ang,
            sigma_along=max(1.8, min(3.8, wisp_max_d * 0.72)),
            sigma_perp=max(0.50, min(0.80, face_width * 0.00075)),
            seed=20261210 + side_idx * 131,
            z_threshold=1.08,
        )
        sparse_wisp_map[sy0:sy1, sx0:sx1] = np.where(
            side_cond[sy0:sy1, sx0:sx1],
            side_wisps,
            sparse_wisp_map[sy0:sy1, sx0:sx1],
        )

    wisp_alpha = np.clip(
        wisp_decay * sparse_wisp_map * np.float32(0.24 * s * contrast_scale),
        0.0,
        0.26,
    )
    total_alpha = np.clip(core_alpha + wisp_alpha * (1.0 - core_alpha), 0.0, 0.52)

    if protect_mask is not None and protect_mask.shape == (h, w):
        p_sub = np.clip(protect_mask[y0:y1, x0:x1].astype(np.float32), 0.0, 1.0)
        keep = np.where(p_sub > 0.01, 0.0, 1.0 - p_sub).astype(np.float32)
        core_alpha = core_alpha * keep
        wisp_alpha = wisp_alpha * keep
        total_alpha = total_alpha * keep

    affected = total_alpha > 1e-3
    if not np.any(affected):
        return image

    # Frequency-separated forehead pore preservation: adjust low-frequency scalp tone smoothly,
    # add ONLY one-sided dark sparse root wisps (zero brightening crests), and keep 100% native forehead pores.
    sigma_pore = max(1.4, face_width * 0.011)
    l_low = _fast_gaussian_blur(l_ch, sigma_pore)
    l_high = l_ch - l_low

    delta_l_core = np.minimum(0.0, target_l - l_low) * core_alpha
    # Strictly one-sided dark wisp shading (never positive/brightening -> zero light-dark ripple waves).
    delta_l_wisp = np.minimum(0.0, target_l - 2.5 - (l_low + delta_l_core)) * (wisp_alpha * 0.60)
    l_out = np.clip(l_low + delta_l_core + delta_l_wisp + l_high, 0.0, 100.0)
    a_out = a_ch + (target_a - a_ch) * (total_alpha * 0.68)
    b_out = b_ch + (target_b - b_ch) * (total_alpha * 0.68)

    converted = lab_to_rgb(np.stack((l_out, a_out, b_out), axis=-1))
    out = image.copy()
    sub_out = out[y0:y1, x0:x1]
    sub_out[affected] = converted[affected]
    return out


def refine_hair(
    image: RGBImage,
    landmarks: Landmarks,
    skin_mask: Mask,
    *,
    part_fill_strength: float = 0.0,
    shine_strength: float = 0.0,
    white_hair_darken_strength: float = 0.0,
    root_touchup_strength: float = 0.0,
    hairline_fluff_fill_strength: float = 0.0,
    face_parsing: FaceParsingMaps | None = None,
    protect_mask: FloatMap | None = None,
    inpainter: Any = None,
) -> RGBImage:
    """Fill hair-part gaps, M-temple hairline micro-fluff, silver hairs, dyed roots, and silky shine."""
    s_part = float(np.clip(part_fill_strength, 0.0, 1.0))
    s_shine = float(np.clip(shine_strength, 0.0, 1.0))
    s_white = float(np.clip(white_hair_darken_strength, 0.0, 1.0))
    s_root = float(np.clip(root_touchup_strength, 0.0, 1.0))
    s_fluff = float(np.clip(hairline_fluff_fill_strength, 0.0, 1.0))
    if (
        s_part <= 0.0
        and s_shine <= 0.0
        and s_white <= 0.0
        and s_root <= 0.0
        and s_fluff <= 0.0
    ) or not np.any(skin_mask):
        return image.copy()

    h, w = image.shape[:2]
    face_width = effective_face_width(landmarks, skin_mask)
    if face_width < 24.0:
        return image.copy()

    working = image
    if s_fluff > 0.0:
        r_ax, d_ax, _ = face_axes(landmarks)
        working = _apply_hairline_fluff_fill(
            working,
            landmarks,
            skin_mask,
            face_width,
            s_fluff,
            r_ax,
            d_ax,
            face_parsing=face_parsing,
            protect_mask=protect_mask,
        )
        if s_part <= 0.0 and s_shine <= 0.0 and s_white <= 0.0 and s_root <= 0.0:
            return working.copy() if working is image else working

    hair_w, crown_region, forehead_guard, _, _ = _resolve_hair_mask(
        working, landmarks, skin_mask, face_width, face_parsing,
    )
    if float(hair_w.max()) < 0.15:
        return working.copy() if working is image else working

    # Tight ROI crop around hair mask for fast processing on 24MP portraits.
    ys, xs = np.nonzero((hair_w > 0.04) | (crown_region > 0.08))
    if len(ys) < 32:
        return working.copy() if working is image else working
    pad = max(12, round(face_width * 0.08))
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)

    sub_img = working[y0:y1, x0:x1]
    sub_hair = hair_w[y0:y1, x0:x1]
    sub_crown = crown_region[y0:y1, x0:x1]
    sub_forehead_guard = forehead_guard[y0:y1, x0:x1]

    lab = rgb_to_lab(sub_img)
    light, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    new_l = light.copy()
    new_a = a_ch.copy()
    new_b = b_ch.copy()
    changed_mask = np.zeros(light.shape, dtype=bool)

    # Protect bright crisp hairpins/clips/tiaras (wide bright solid objects; narrow white strands are not blocked).
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)
    clip_cand = smoothstep(light, 74.0, 88.0) * smoothstep(grad_mag, 6.0, 14.0)
    if float(clip_cand.max()) > 0.15:
        cp = max(2, min(10, round(face_width * 0.010)))
        open_r = max(2, min(8, round(face_width * 0.016)))
        ok_clip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_r * 2 + 1, open_r * 2 + 1))
        wide_clip = cv2.morphologyEx((clip_cand > 0.22).astype(np.uint8) * 255, cv2.MORPH_OPEN, ok_clip)
        if np.any(wide_clip):
            ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cp * 2 + 1, cp * 2 + 1))
            clip_guard = cv2.GaussianBlur(
                cv2.dilate(wide_clip, ck),
                (0, 0),
                max(1.0, cp * 0.6),
            ).astype(np.float32) / 255.0
        else:
            clip_guard = np.zeros_like(light)
    else:
        clip_guard = np.zeros_like(light)
    safe_hair = sub_hair * (1.0 - clip_guard)

    # 1) Hair-part scalp gap filling: locate narrow bright scalp slits bilaterally enclosed by dark hair.
    if s_part > 0.0 and float(sub_crown.max()) > 0.15:
        # Exclude bright scalp pixels when computing true surrounding dark-hair solidity so wide
        # forehead regions or hairline edges are never mistaken for enclosed hair-part slits.
        skin_core = skin_mask[y0:y1, x0:x1] > 160
        hair_core = safe_hair > 0.55
        if int(np.count_nonzero(hair_core)) >= 32:
            hair_l_p50 = float(np.percentile(light[hair_core], 40))
            if int(np.count_nonzero(skin_core)) >= 16:
                ref_skin_a = float(np.median(a_ch[skin_core]))
                ref_skin_b = float(np.median(b_ch[skin_core]))
                ref_skin_l = float(np.median(light[skin_core]))
            else:
                ref_skin_a, ref_skin_b, ref_skin_l = 10.0, 12.0, max(58.0, hair_l_p50 + 22.0)

            dark_solid_u8 = (
                (safe_hair > 0.45)
                & (light < min(max(36.0, hair_l_p50 + 18.0), max(38.0, ref_skin_l - 12.0)))
            ).astype(np.uint8) * 255
            if int(np.count_nonzero(dark_solid_u8)) >= 32:
                # Close narrow parting slits and verify bilateral enclosure (dense dark hair on BOTH
                # left & right, or BOTH up & down) so single-sided forehead hairline edges stay untouched.
                close_r = max(4, min(16, round(face_width * 0.032)))
                ck_part = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1))
                hair_closed = cv2.morphologyEx(dark_solid_u8, cv2.MORPH_CLOSE, ck_part)

                bi_r = max(5, min(18, round(face_width * 0.038)))
                k_left = np.zeros((3, bi_r * 2 + 1), dtype=np.uint8)
                k_left[:, bi_r + 1 :] = 1
                k_right = np.zeros((3, bi_r * 2 + 1), dtype=np.uint8)
                k_right[:, :bi_r] = 1
                k_up = np.zeros((bi_r * 2 + 1, 3), dtype=np.uint8)
                k_up[bi_r + 1 :, :] = 1
                k_down = np.zeros((bi_r * 2 + 1, 3), dtype=np.uint8)
                k_down[:bi_r, :] = 1
                enc_lr = (
                    (cv2.dilate(dark_solid_u8, k_left) > 128)
                    & (cv2.dilate(dark_solid_u8, k_right) > 128)
                )
                enc_ud = (
                    (cv2.dilate(dark_solid_u8, k_up) > 128)
                    & (cv2.dilate(dark_solid_u8, k_down) > 128)
                )
                bilateral_enc = (enc_lr | enc_ud).astype(np.float32)

                enclosed = (
                    (hair_closed.astype(np.float32) / 255.0)
                    * bilateral_enc
                    * sub_crown
                    * (1.0 - sub_forehead_guard)
                    * (1.0 - clip_guard)
                )

                scalp_chroma_dist = np.hypot(a_ch - ref_skin_a, b_ch - ref_skin_b)
                scalp_color_ok = 1.0 - smoothstep(scalp_chroma_dist, 14.0, 30.0)
                bright_over_hair = smoothstep(light - hair_l_p50, 9.0, 24.0) * smoothstep(
                    light, max(28.0, ref_skin_l * 0.45), max(45.0, ref_skin_l * 0.72)
                )
                hair_neighbor = _fast_gaussian_blur(
                    (dark_solid_u8 > 128).astype(np.float32),
                    max(3.5, face_width * 0.048),
                )
                surrounded_by_hair = smoothstep(hair_neighbor, 0.28, 0.54)

                part_raw = enclosed * bright_over_hair * scalp_color_ok * surrounded_by_hair
                part_soft = cv2.GaussianBlur(part_raw, (0, 0), max(0.9, face_width * 0.008)) * enclosed
                if protect_mask is not None and protect_mask.shape == (h, w):
                    p_sub = np.clip(protect_mask[y0:y1, x0:x1].astype(np.float32), 0.0, 1.0)
                    part_soft = part_soft * np.where(p_sub > 0.01, 0.0, 1.0 - p_sub).astype(np.float32)
                if float(part_soft.max()) >= 0.05:
                    # Prefer 1:1 native neural LaMa / MI-GAN strand synthesis across enclosed scalp parting slits!
                    inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None) if inpainter is not None else None
                    has_nn_inp = bool(getattr(inpainter, "has_neural_inpainter", False))
                    part_nn_mask = ((part_soft >= 0.16) & (enclosed > 0.30)).astype(np.uint8) * 255
                    if has_nn_inp and callable(inpaint_tiles_fn) and int(np.count_nonzero(part_nn_mask)) >= 8:
                        part_nn_dil = cv2.dilate(
                            part_nn_mask,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                        )
                        part_nn_dil = np.where((sub_forehead_guard < 0.35) & (clip_guard < 0.25), part_nn_dil, 0).astype(np.uint8)
                        nn_filled_rgb = inpaint_tiles_fn(
                            sub_img,
                            part_nn_dil,
                            max(3.0, face_width * 0.015),
                            reference_mask=None,
                        )
                        nn_lab = rgb_to_lab(nn_filled_rgb)
                        alpha_p = np.clip(part_soft * np.float32(s_part * 0.90), 0.0, 0.90)
                        # Only darken bright scalp gap toward synthesized hair strands (never brighten existing dark hair)
                        new_l = np.clip(
                            light + np.minimum(np.float32(0.0), nn_lab[:, :, 0] - light) * alpha_p,
                            0.0,
                            100.0,
                        )
                        new_a = a_ch + (nn_lab[:, :, 1] - a_ch) * alpha_p
                        new_b = b_ch + (nn_lab[:, :, 2] - b_ch) * alpha_p
                        changed_mask |= alpha_p > 0.005
                    else:
                        # T0 offline fallback when no neural inpaint model is installed
                        clean_hair_w = np.clip(
                            (dark_solid_u8.astype(np.float32) / 255.0)
                            * (1.0 - np.clip(part_soft * 2.5, 0.0, 1.0)),
                            0.0,
                            1.0,
                        )
                        if float(clean_hair_w.max()) > 0.08:
                            ref_sig = max(4.0, face_width * 0.055)
                            target_l = weighted_blur(light, clean_hair_w, ref_sig)
                            target_a = weighted_blur(a_ch, clean_hair_w, ref_sig)
                            target_b = weighted_blur(b_ch, clean_hair_w, ref_sig)
                            fine_sig = max(0.7, min(1.8, face_width * 0.0045))
                            strand_detail = light - _fast_gaussian_blur(light, fine_sig)
                            alpha_p = np.clip(part_soft * np.float32(s_part * 0.82), 0.0, 0.82)
                            delta_l = np.minimum(np.float32(0.0), target_l - light) * alpha_p
                            filled_l = np.clip(
                                light + delta_l + strand_detail * (alpha_p * np.float32(0.35)),
                                0.0,
                                100.0,
                            )
                            new_l = filled_l
                            new_a = a_ch + (target_a - a_ch) * alpha_p
                            new_b = b_ch + (target_b - b_ch) * alpha_p
                            changed_mask |= alpha_p > 0.005

    # 2) White/gray hair natural darkening (silver strands -> local healthy hair tone, keeping strand texture).
    if s_white > 0.0 and float(safe_hair.max()) >= 0.15:
        hair_core = safe_hair > 0.45
        if int(np.count_nonzero(hair_core)) >= 32:
            base_l = float(np.percentile(new_l[hair_core], 35))
            p55_l = float(np.percentile(new_l[hair_core], 55))
            if base_l < 58.0:
                dark_sel = hair_core & (new_l <= max(base_l + 6.0, p55_l))
                base_a = float(np.median(new_a[dark_sel])) if np.any(dark_sel) else 0.0
                base_b = float(np.median(new_b[dark_sel])) if np.any(dark_sel) else 0.0

                strand_r = max(2, min(12, round(face_width * 0.016)))
                k_strand = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strand_r * 2 + 1, strand_r * 2 + 1))
                opened_l = cv2.morphologyEx(new_l, cv2.MORPH_OPEN, k_strand)
                top_hat = np.maximum(np.float32(0.0), new_l - opened_l)

                # Local dark-hair envelope respects studio lighting falloff without turning hair flat black.
                erode_r = max(3, min(14, round(face_width * 0.022)))
                k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
                local_dark_l = _fast_gaussian_blur(cv2.erode(new_l, k_erode), max(2.0, erode_r * 0.8))
                local_dark_l = np.minimum(local_dark_l, np.float32(p55_l + 6.0))

                chroma_mag = np.hypot(new_a, new_b)
                achromatic = np.float32(1.0) - smoothstep(chroma_mag, 7.5, 17.5)
                over_base = smoothstep(new_l - local_dark_l, 8.0, 22.0)
                strand_gate = smoothstep(top_hat, 4.5, 14.0)
                w_silver = np.clip(
                    safe_hair * strand_gate * over_base * achromatic * np.float32(s_white * 0.92),
                    np.float32(0.0),
                    np.float32(0.92),
                )
                if float(w_silver.max()) >= 0.02:
                    fine_sig = max(0.7, min(1.8, face_width * 0.004))
                    micro_tex = new_l - _fast_gaussian_blur(new_l, fine_sig)
                    target_l = np.clip(local_dark_l + micro_tex * np.float32(0.35), np.float32(3.0), np.float32(100.0))
                    new_l = np.clip(new_l + (target_l - new_l) * w_silver, np.float32(0.0), np.float32(100.0))
                    new_a = new_a + (np.float32(base_a) - new_a) * w_silver
                    new_b = new_b + (np.float32(base_b) - new_b) * w_silver
                    changed_mask |= w_silver > 0.005

    # 3) Dyed-hair root regrowth touch-up (unify darker achromatic crown roots with main dyed hair hue/tone).
    if s_root > 0.0 and float(sub_crown.max()) > 0.15 and float(safe_hair.max()) >= 0.15:
        dyed_zone = (safe_hair > 0.55) & (sub_crown < 0.35)
        if int(np.count_nonzero(dyed_zone)) < 24:
            dyed_zone = safe_hair > 0.55
        if int(np.count_nonzero(dyed_zone)) >= 24:
            chroma_all = np.hypot(new_a, new_b)
            dyed_chromas = chroma_all[dyed_zone]
            c_lo = float(np.percentile(dyed_chromas, 55))
            c_hi = float(np.percentile(dyed_chromas, 90))
            rich_sel = dyed_zone & (chroma_all >= c_lo) & (chroma_all <= max(c_lo + 1.0, c_hi))
            if int(np.count_nonzero(rich_sel)) < 16:
                rich_sel = dyed_zone
            dyed_l = float(np.median(new_l[rich_sel]))
            dyed_a = float(np.median(new_a[rich_sel]))
            dyed_b = float(np.median(new_b[rich_sel]))
            dyed_c = float(np.hypot(dyed_a, dyed_b))
            if dyed_c >= 5.5 or dyed_l >= 28.0:
                chroma_gap = np.maximum(np.float32(0.0), np.float32(dyed_c) - chroma_all)
                luma_gap = np.maximum(np.float32(0.0), np.float32(dyed_l) - new_l)
                root_gate = sub_crown * safe_hair * smoothstep(
                    chroma_gap + luma_gap * np.float32(0.45),
                    3.5,
                    12.0,
                )
                alpha_r = np.clip(root_gate * np.float32(s_root * 0.85), np.float32(0.0), np.float32(0.85))
                if float(alpha_r.max()) >= 0.02:
                    strand_tex = new_l - _fast_gaussian_blur(new_l, max(0.8, face_width * 0.005))
                    # Retain subtle ~10% natural root depth so crown transition never looks flat or floating.
                    target_rl = np.float32(dyed_l * 0.90) + strand_tex * np.float32(0.45)
                    new_l = np.clip(
                        new_l + (target_rl - new_l) * (alpha_r * np.float32(0.72)),
                        np.float32(0.0),
                        np.float32(100.0),
                    )
                    new_a = new_a + (np.float32(dyed_a) - new_a) * alpha_r
                    new_b = new_b + (np.float32(dyed_b) - new_b) * alpha_r
                    changed_mask |= alpha_r > 0.005

    # 4) Silky hair shine & strand clarity inside safe_hair (angel-ring specular lift + rich depth).
    if s_shine > 0.0 and float(safe_hair.max()) >= 0.15:
        hair_core = safe_hair > 0.45
        if int(np.count_nonzero(hair_core)) >= 32:
            h_p50 = float(np.median(new_l[hair_core]))
            h_p85 = float(np.percentile(new_l[hair_core], 85))
            # Softly deepen mid-shadow hair richness while lifting existing natural hair highlights.
            fine_sig = max(0.75, min(2.0, face_width * 0.0045))
            mid_sig = max(2.5, face_width * 0.025)
            l_fine = new_l - _fast_gaussian_blur(new_l, fine_sig)
            l_mid = _fast_gaussian_blur(new_l, mid_sig)

            # Natural angel-ring band: highlights slightly above local hair median without clipping.
            hi_band = smoothstep(new_l, max(h_p50 + 3.0, h_p85 - 8.0), max(h_p50 + 14.0, h_p85 + 6.0)) * (
                1.0 - smoothstep(new_l, 76.0, 92.0)
            )
            # Subtle richness anchor on slightly washed mid-dark strands (prevents muddy gray hair).
            shadow_rich = smoothstep(new_l, 8.0, 22.0) * (1.0 - smoothstep(new_l, max(24.0, h_p50 + 4.0), max(38.0, h_p50 + 16.0)))
            gloss_delta = (
                hi_band * np.float32(5.2 * s_shine)
                - shadow_rich * np.float32(2.6 * s_shine)
                + np.clip(l_fine, -5.0, 5.0) * np.float32(0.28 * s_shine)
                + np.clip(new_l - l_mid, -4.0, 6.0) * np.float32(0.14 * s_shine)
            ) * safe_hair
            new_l = np.clip(new_l + gloss_delta, 0.0, 100.0)
            # Slightly enrich warm/dyed hair chroma without shifting neutral black hair.
            chroma_boost = np.float32(1.0 + 0.08 * s_shine) * safe_hair + (np.float32(1.0) - safe_hair)
            new_a = new_a * chroma_boost
            new_b = new_b * chroma_boost
            changed_mask |= safe_hair > 0.01

    if not np.any(changed_mask):
        return working.copy() if working is image else working

    if protect_mask is not None and protect_mask.shape == (h, w):
        p_sub = protect_mask[y0:y1, x0:x1]
        changed_mask &= p_sub <= 0.01

    if not np.any(changed_mask):
        return working.copy() if working is image else working

    converted = lab_to_rgb(np.stack((new_l, new_a, new_b), axis=-1))
    out = working.copy()
    sub_out = out[y0:y1, x0:x1]
    sub_out[changed_mask] = converted[changed_mask]
    return out
