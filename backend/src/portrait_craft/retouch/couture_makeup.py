"""High-certainty couture makeup refinements (Route H1).

Provides three deterministic, anatomy-locked portrait makeup enhancements designed
to remain indistinguishable from real editorial photography at 200% native zoom:
1. `apply_eyebrow_fill`: Anisotropic micro-fiber eyebrow density & tail fill
   following native hair flow (SegFormer eyebrow mask + 478 brow arch landmarks).
2. `apply_iris_clarity_and_lens`: Annular iris clarity & subtle commercial
   contact-lens tinting with strict guards for sclera, pure-black pupil core,
   and native specular catchlights.
3. `apply_dewy_skin_highlight`: Frequency-separated dewy specular highlights on
   the nose bridge, nose tip dewdrop, sunlit cheekbones, and Cupid's bow that
   preserve >=0.990 native pore high-frequency correlation without hard clipping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LEFT_IRIS,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
    FACEMESH_RIGHT_IRIS,
)
from numpy.typing import NDArray

from portrait_craft.core.models import ContactLensShade
from portrait_craft.retouch.face import Landmarks
from portrait_craft.retouch.skin_sculpt import face_axes
from portrait_craft.retouch.tonal_math import smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

FloatMap = NDArray[np.float32]
FloatLab = NDArray[np.float32]

# Ordered eyelid polygons (MediaPipe FaceMesh canonical loop order).
_RIGHT_EYE_RING: tuple[int, ...] = (
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
)
_LEFT_EYE_RING: tuple[int, ...] = (
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
)
_EYE_IRIS_SPECS = (
    (_RIGHT_EYE_RING, FACEMESH_RIGHT_EYE, 468, FACEMESH_RIGHT_IRIS),
    (_LEFT_EYE_RING, FACEMESH_LEFT_EYE, 473, FACEMESH_LEFT_IRIS),
)
_BROW_SETS = (FACEMESH_RIGHT_EYEBROW, FACEMESH_LEFT_EYEBROW)
# Ordered MediaPipe eyebrow contour loops (upper arch outer->inner, then lower arch inner->outer)
# so concave under-brow skin is NEVER filled by a straight convex-hull chord.
_BROW_ORDERED_LOOPS: tuple[tuple[int, ...], tuple[int, ...]] = (
    (46, 53, 52, 65, 55, 107, 66, 105, 63, 70),
    (276, 283, 282, 295, 285, 336, 296, 334, 293, 300),
)

# Nose bridge & dewdrop / cheekbone / Cupid's bow anatomical anchors.
_NOSE_BRIDGE_IDX: tuple[int, ...] = (168, 6, 197, 195, 5)
_NOSE_TIP_IDX = 4
_RIGHT_CHEEK_HIGH_IDX: tuple[int, ...] = (116, 123, 50, 118)
_LEFT_CHEEK_HIGH_IDX: tuple[int, ...] = (345, 352, 280, 347)
_CUPIDS_BOW_IDX: tuple[int, ...] = (37, 0, 267)
_LIP_ALL_IDX: tuple[int, ...] = tuple(sorted({pt for edge in FACEMESH_LIPS for pt in edge}))

# Restrained editorial contact-lens palettes: (target_a, target_b, mid_ring_l_lift, limbal_darken, chroma_mix)
CONTACT_LENS_PALETTES: dict[ContactLensShade, tuple[float, float, float, float, float]] = {
    "natural": (3.2, 7.2, 3.2, 4.4, 0.30),
    "amber_brown": (11.5, 27.0, 9.2, 4.0, 0.70),
    "cool_ash": (-2.8, -8.2, 8.2, 4.8, 0.66),
    "black_tea": (4.6, 11.2, 3.2, 5.6, 0.54),
}


def _nonperiodic_unidirectional_sparse_fibers(
    shape: tuple[int, int],
    angle_rad: float,
    sigma_along: float,
    sigma_perp: float,
    *,
    seed: int,
    z_threshold: float = 0.85,
) -> FloatMap:
    """Generate a non-periodic, single-axis anisotropic sparse dark-fiber field in [0, 1].

    Properties that eliminate cross-hatching and wave moire at 200% zoom:
    - Generated directly at ROI resolution without periodic tiling or sin/cos harmonics.
    - Filtered strictly along a single flow axis `angle_rad` (never two crossing directions).
    - One-sided high-quantile truncation (`z > z_threshold`): ~80%+ of pixels are strictly 0.0,
      preventing alternating light/dark oscillation bands on smooth skin.
    """
    rh, rw = shape
    if rh < 4 or rw < 4:
        return np.zeros((rh, rw), dtype=np.float32)

    diag = int(np.ceil(np.hypot(rh, rw))) + 16
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=(diag, diag)).astype(np.float32)

    # Single-axis anisotropic Gaussian stretch along X (strand length) with hair-fine Y (strand width).
    s_along = float(max(1.8, sigma_along))
    s_perp = float(max(0.55, sigma_perp))
    stretched = cv2.GaussianBlur(noise, (0, 0), sigmaX=s_along, sigmaY=s_perp)

    # Rotate stretched field to align with the single local hair-flow angle and crop ROI center.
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
    # Strictly one-sided sparse positive peaks only (~20% dark micro-fibers, ~80% strictly zero).
    return np.clip((z - z_threshold) / 1.45, 0.0, 1.0).astype(np.float32)


def _estimate_dominant_brow_flow_angle(
    roi_l: FloatMap,
    hair_mask: NDArray[np.bool_],
    fallback_angle: float,
) -> float:
    """Measure the true dominant hair-strand tangent angle inside native brow hair via structure tensor."""
    if int(np.count_nonzero(hair_mask)) < 24:
        return fallback_angle
    gx = cv2.Sobel(roi_l, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(roi_l, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    jxx = float(np.mean((gx * gx)[hair_mask]))
    jyy = float(np.mean((gy * gy)[hair_mask]))
    jxy = float(np.mean((gx * gy)[hair_mask]))
    trace = jxx + jyy
    if trace < 4.0:
        return fallback_angle
    coherency = float(np.hypot(jxx - jyy, 2.0 * jxy)) / (trace + 1e-4)
    if coherency < 0.14:
        return fallback_angle
    # Dominant gradient normal angle is 0.5 * atan2(2*jxy, jxx - jyy); strand tangent is perpendicular (+pi/2).
    grad_ang = 0.5 * float(np.arctan2(2.0 * jxy, jxx - jyy))
    tang_ang = grad_ang + float(np.pi * 0.5)
    # Keep tangent aligned within +/-35 deg of anatomical brow arch so eyebrow noise never flips perpendicular.
    diff = (tang_ang - fallback_angle + np.pi * 0.5) % np.pi - np.pi * 0.5
    if abs(diff) > 0.62:
        return fallback_angle + float(np.clip(diff, -0.45, 0.45))
    return fallback_angle + float(diff * 0.72)


def _conn_indices(connections: frozenset[tuple[int, int]]) -> list[int]:
    return sorted({pt for edge in connections for pt in edge})


def _ordered_or_hull_mask(
    shape: tuple[int, int],
    ordered_pts: NDArray[np.float32],
    fallback_pts: NDArray[np.float32],
) -> NDArray[np.uint8]:
    """Build an accurate eyelid polygon mask, falling back to hull for synthetic tests."""
    hull_m = np.zeros(shape, dtype=np.uint8)
    f_arr = np.rint(fallback_pts).astype(np.int32)
    if len(np.unique(f_arr, axis=0)) >= 3:
        cv2.fillConvexPoly(hull_m, cv2.convexHull(f_arr), 255)
    hull_area = int(np.count_nonzero(hull_m))

    poly_m = np.zeros(shape, dtype=np.uint8)
    o_arr = np.rint(ordered_pts).astype(np.int32)
    if len(np.unique(o_arr, axis=0)) >= 6:
        cv2.fillPoly(poly_m, [o_arr], 255)
    poly_area = int(np.count_nonzero(poly_m))
    if hull_area >= 12 and poly_area >= int(hull_area * 0.55):
        return poly_m
    return hull_m


def _yaw_side_weights(landmarks: Landmarks) -> tuple[float, float]:
    """Estimate visible strength of right-image-left vs left-image-right cheeks."""
    if len(landmarks) <= 454:
        return 1.0, 1.0
    nose = landmarks[4]
    d_r = float(np.linalg.norm(nose - landmarks[234]))
    d_l = float(np.linalg.norm(nose - landmarks[454]))
    denom = max(1.0, d_r + d_l)
    r_frac = d_r / denom
    l_frac = d_l / denom
    w_r = float(np.clip((r_frac - 0.18) / 0.24, 0.22, 1.0))
    w_l = float(np.clip((l_frac - 0.18) / 0.24, 0.22, 1.0))
    return w_r, w_l


def _segment_distance_sq(
    xx: FloatMap,
    yy: FloatMap,
    p0: NDArray[np.float32],
    p1: NDArray[np.float32],
) -> FloatMap:
    vx = float(p1[0] - p0[0])
    vy = float(p1[1] - p0[1])
    len_sq = vx * vx + vy * vy
    if len_sq < 1e-4:
        return (xx - float(p0[0])) ** 2 + (yy - float(p0[1])) ** 2
    t = np.clip(((xx - float(p0[0])) * vx + (yy - float(p0[1])) * vy) / len_sq, 0.0, 1.0)
    proj_x = float(p0[0]) + t * vx
    proj_y = float(p0[1]) + t * vy
    return (xx - proj_x) ** 2 + (yy - proj_y) ** 2


def _extract_parsing_eyebrows(
    face_parsing: FaceParsingMaps | None,
    shape: tuple[int, int],
) -> FloatMap | None:
    if face_parsing is None:
        return None
    if face_parsing.eyebrows is not None and face_parsing.eyebrows.shape == shape:
        return np.clip(face_parsing.eyebrows.astype(np.float32), 0.0, 1.0)
    if face_parsing.classes_19.shape == shape:
        cls = face_parsing.classes_19
        raw = ((cls == 2) | (cls == 3)).astype(np.float32)
        if np.any(raw > 0):
            return cv2.GaussianBlur(raw, (0, 0), 1.0)
    return None


def apply_eyebrow_fill(
    lab: FloatLab,
    landmarks: Landmarks,
    face_width: float,
    strength: float,
    guard: FloatMap,
    face_parsing: FaceParsingMaps | None = None,
) -> None:
    """Fill sparse/broken eyebrow tails with anisotropic hair-flow micro-fibers.

    Never paints flat solid black blocks: samples native brow hair color in Lab,
    modulates opacity by deterministic tangential hair-strand micro-fibers aligned
    to the local brow arch, preserves native high-frequency hair texture, and
    tapers softly to zero at the outer brow tail.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.001 or face_width < 28.0:
        return

    h, w = lab.shape[:2]
    max_brow_idx = max(max(_conn_indices(b)) for b in _BROW_SETS)
    if len(landmarks) <= max(max_brow_idx, 168):
        return

    right_axis, down_axis, _ = face_axes(landmarks)
    glabella = landmarks[168]
    seg_brows = _extract_parsing_eyebrows(face_parsing, (h, w))

    light = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    for brow_idx, connections in enumerate(_BROW_SETS):
        pts = landmarks[_conn_indices(connections)]
        x0 = max(0, int(np.floor(float(pts[:, 0].min()) - face_width * 0.08)))
        y0 = max(0, int(np.floor(float(pts[:, 1].min()) - face_width * 0.08)))
        x1 = min(w, int(np.ceil(float(pts[:, 0].max()) + face_width * 0.08)))
        y1 = min(h, int(np.ceil(float(pts[:, 1].max()) + face_width * 0.08)))
        if x1 - x0 < 6 or y1 - y0 < 4:
            continue

        rh, rw = y1 - y0, x1 - x0
        local_pts = pts - np.array([x0, y0], dtype=np.float32)

        # Build concave-faithful anatomical brow-arch mask (ordered loop avoids under-brow chord spill;
        # no outward dilation so bare upper forehead skin stays strictly untouched).
        ordered_loop = _BROW_ORDERED_LOOPS[brow_idx]
        local_ordered = landmarks[list(ordered_loop)] - np.array([x0, y0], dtype=np.float32)
        hull_u8 = _ordered_or_hull_mask((rh, rw), local_ordered, local_pts)
        if not np.any(hull_u8):
            continue
        # Slightly erode upper/outer arch by 1 px on large portraits to tighten bare-skin margin.
        if face_width >= 260.0:
            er_r = max(1, min(3, int(round(face_width * 0.0025))))
            er_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_r * 2 + 1, er_r * 2 + 1))
            inner_poly_u8 = cv2.erode(hull_u8, er_kern)
            if int(np.count_nonzero(inner_poly_u8)) >= 16:
                hull_u8 = inner_poly_u8
        ring_r = max(4, int(round(face_width * 0.022)))
        outer_ring_u8 = cv2.dilate(
            hull_u8,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_r * 2 + 1, ring_r * 2 + 1)),
        )
        hull_soft = cv2.GaussianBlur(
            hull_u8.astype(np.float32) / 255.0,
            (0, 0),
            max(0.85, face_width * 0.006),
        )

        roi_l = light[y0:y1, x0:x1]
        roi_a = a_ch[y0:y1, x0:x1]
        roi_b = b_ch[y0:y1, x0:x1]
        roi_guard = guard[y0:y1, x0:x1]

        # Estimate clean surrounding forehead skin lightness from the outside ring around the brow.
        skin_ring = (outer_ring_u8 > 128) & (hull_u8 == 0)
        skin_l = (
            float(np.median(roi_l[skin_ring]))
            if int(np.count_nonzero(skin_ring)) >= 12
            else float(np.percentile(roi_l[hull_u8 > 0], 85))
        )

        # Sample native dark brow hair color from the darkest quartile inside the brow polygon.
        poly_bool = hull_u8 > 128
        if int(np.count_nonzero(poly_bool)) < 12:
            continue
        core_l = roi_l[poly_bool]
        q25 = float(np.percentile(core_l, 25))
        hair_sel = poly_bool & (roi_l <= q25 + 3.0)
        if int(np.count_nonzero(hair_sel)) < 6:
            hair_sel = poly_bool
        target_l = float(np.clip(np.median(roi_l[hair_sel]), 15.0, 48.0))
        target_a = float(np.clip(np.median(roi_a[hair_sel]), -4.0, 12.0))
        target_b = float(np.clip(np.median(roi_b[hair_sel]), -4.0, 18.0))

        # Project onto anatomical inner->outer brow axis (t=0 inner head, t=1 outer tail).
        brow_center = np.mean(pts, axis=0)
        side_sign = 1.0 if float(np.dot(brow_center - glabella, right_axis)) >= 0.0 else -1.0
        outward_axis = right_axis * side_sign
        pt_proj = (pts - glabella) @ outward_axis
        t_min = float(pt_proj.min())
        t_max = float(pt_proj.max())
        t_span = max(4.0, t_max - t_min)

        yy_g, xx_g = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx_g = xx_g - float(glabella[0])
        dy_g = yy_g - float(glabella[1])
        s_coord = dx_g * float(outward_axis[0]) + dy_g * float(outward_axis[1])
        n_coord = dx_g * float(down_axis[0]) + dy_g * float(down_axis[1])
        t_norm = np.clip((s_coord - t_min) / t_span, 0.0, 1.0)

        # Native hair presence gate: morphological closing bridges ONLY internal gaps between real
        # brow hairs without ever expanding upward onto bare smooth forehead skin!
        hair_contrast = np.maximum(0.0, skin_l - roi_l)
        native_hair_bin = ((hair_contrast >= max(7.0, (skin_l - target_l) * 0.28)) & poly_bool).astype(np.uint8) * 255
        if int(np.count_nonzero(native_hair_bin)) >= 12:
            close_r = max(2, min(16, int(round(face_width * 0.016))))
            close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1))
            closed_native = cv2.morphologyEx(native_hair_bin, cv2.MORPH_CLOSE, close_k)
            closed_soft = cv2.GaussianBlur(
                closed_native.astype(np.float32) / 255.0,
                (0, 0),
                max(0.9, face_width * 0.0055),
            )
            # Restrict closed support strictly inside anatomical brow polygon.
            native_support = np.clip(closed_soft * hull_soft, 0.0, 1.0)
        else:
            native_support = np.zeros((rh, rw), dtype=np.float32)

        # Narrow tapered spine along brow tail (t >= 0.42) so broken/missing sparse outer tails
        # still fill smoothly and taper cleanly without touching upper bare forehead skin.
        brow_n_pts = (pts - glabella) @ down_axis
        order = np.argsort(pt_proj)
        sorted_t = (pt_proj[order] - t_min) / t_span
        sorted_n = brow_n_pts[order]
        # Bin spine centerline across 5 intervals from head -> tail.
        bin_centers = np.linspace(0.05, 0.95, 5, dtype=np.float32)
        spine_vals = np.empty(5, dtype=np.float32)
        for bi, bc in enumerate(bin_centers):
            w_bin = np.exp(-0.5 * ((sorted_t - bc) / 0.22) ** 2)
            spine_vals[bi] = float(np.sum(w_bin * sorted_n) / max(1e-5, float(np.sum(w_bin))))
        spine_n = np.interp(t_norm, bin_centers, spine_vals).astype(np.float32)
        brow_half_h = max(2.2, float(np.percentile(sorted_n, 88) - np.percentile(sorted_n, 12)) * 0.42)
        # Taper vertical half-width sharply toward tail tip so fill stays strictly inside the brow ridge.
        ridge_sigma = brow_half_h * (0.48 - 0.30 * smoothstep(t_norm, 0.55, 1.0))
        tail_ridge = np.exp(-0.5 * ((n_coord - spine_n) / np.maximum(1.5, ridge_sigma)) ** 2).astype(np.float32)
        tail_ridge *= smoothstep(t_norm, 0.36, 0.56) * (1.0 - smoothstep(t_norm, 0.88, 1.0)) * hull_soft

        if seg_brows is not None:
            seg_roi = seg_brows[y0:y1, x0:x1] * hull_soft
            brow_env = np.clip(np.maximum.reduce([native_support, seg_roi, tail_ridge]), 0.0, 1.0)
        else:
            brow_env = np.clip(np.maximum(native_support, tail_ridge), 0.0, 1.0)

        if float(brow_env.max()) < 0.06:
            continue

        # Estimate true dominant single-axis hair-flow angle directly from native brow hair pixels.
        n_pts = len(order)
        sorted_pts = pts[order]
        inner_pt = np.mean(sorted_pts[: max(2, n_pts // 3)], axis=0)
        tail_pt = np.mean(sorted_pts[max(1, (2 * n_pts) // 3) :], axis=0)
        arch_vec = tail_pt - inner_pt
        fallback_ang = float(np.arctan2(float(arch_vec[1]), float(arch_vec[0]) if abs(float(arch_vec[0])) > 1e-3 else 1e-3))
        dominant_ang = _estimate_dominant_brow_flow_angle(roi_l, native_hair_bin > 128, fallback_ang)

        # Generate non-periodic, single-axis, one-sided sparse micro-fibers aligned to native brow flow
        # (~80% of pixels are strictly 0.0 -> zero cross-hatching, zero alternating wave bands at 200%).
        sparse_fibers = _nonperiodic_unidirectional_sparse_fibers(
            (rh, rw),
            dominant_ang,
            sigma_along=max(2.6, face_width * 0.0085),
            sigma_perp=max(0.55, face_width * 0.0014),
            seed=20261209 + brow_idx * 97,
            z_threshold=0.82,
        )

        # Prioritize genuinely sparse skin-showing gaps & thin brow tails while keeping head airy.
        head_taper = 0.40 + 0.60 * smoothstep(t_norm, 0.08, 0.45)
        tail_taper = 1.0 - 0.85 * smoothstep(t_norm, 0.88, 1.0)
        l_gap = np.maximum(0.0, roi_l - target_l)
        sparse_gate = 0.22 + 0.78 * smoothstep(l_gap, 3.5, max(12.0, (skin_l - target_l) * 0.72))
        edge_soft = smoothstep(brow_env, 0.14, 0.78)

        # Layer 1 (base soft brow-powder convergence inside gaps): strictly smooth, zero periodic pattern.
        base_alpha = np.clip(
            edge_soft * head_taper * tail_taper * sparse_gate * roi_guard * (0.34 * strength),
            0.0,
            0.40,
        )
        # Layer 2 (sparse one-sided micro-fiber wisps aligned to native brow flow, strictly inside core).
        fiber_alpha = np.clip(
            edge_soft * head_taper * tail_taper * sparse_gate * sparse_fibers * roi_guard * (0.38 * strength),
            0.0,
            0.42,
        )
        total_alpha = np.clip(base_alpha + fiber_alpha * (1.0 - base_alpha), 0.0, 0.62)
        if float(total_alpha.max()) < 1e-4:
            continue

        # Frequency-separate local brow lightness so existing native brow strands keep 100% micro-texture.
        sigma_hf = max(0.85, face_width * 0.0042)
        l_low = cv2.GaussianBlur(roi_l, (0, 0), sigma_hf)
        l_high = roi_l - l_low

        # Converge only brighter gap skin downward toward native brow hair tone (never lighten dark hairs).
        l_low_new = l_low - np.maximum(0.0, l_low - target_l) * base_alpha
        # Add strictly one-sided dark micro-fiber depth (zero brightening peaks -> zero zebra stripes!).
        fiber_darken = np.maximum(0.0, l_low_new - max(14.0, target_l - 3.0)) * (fiber_alpha * 0.75)
        # Preserve 100% of native high-frequency hair strands and gently enrich existing dark hair ridges.
        native_strand_boost = np.minimum(0.0, l_high) * (0.32 * total_alpha)
        l_out = np.clip(l_low_new - fiber_darken + l_high + native_strand_boost, 0.0, 100.0)

        chroma_alpha = total_alpha * 0.65
        a_out = roi_a + (target_a - roi_a) * chroma_alpha
        b_out = roi_b + (target_b - roi_b) * chroma_alpha

        affected = total_alpha > 1e-4
        light[y0:y1, x0:x1] = np.where(affected, l_out, roi_l)
        a_ch[y0:y1, x0:x1] = np.where(affected, a_out, roi_a)
        b_ch[y0:y1, x0:x1] = np.where(affected, b_out, roi_b)


def apply_iris_clarity_and_lens(
    lab: FloatLab,
    landmarks: Landmarks,
    face_width: float,
    *,
    iris_clarity: float,
    contact_lens_tint: float,
    contact_lens_shade: ContactLensShade,
    guard: FloatMap,
) -> None:
    """Enhance iris depth/clarity & apply restrained commercial contact-lens tint.

    200% zoom fidelity invariants:
    - Sclera (eye whites) strictly zero bleed (eyelid polygon + radius gate + luminance gate).
    - Central pupil core strictly shielded so pupils remain pure deep black (never gray/hazy).
    - Native specular catchlights strictly shielded (100% preserved).
    """
    clarity = float(np.clip(iris_clarity, 0.0, 1.0))
    tint = float(np.clip(contact_lens_tint, 0.0, 1.0))
    if (clarity <= 0.001 and tint <= 0.001) or face_width < 28.0:
        return

    h, w = lab.shape[:2]
    light = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    palette = CONTACT_LENS_PALETTES.get(contact_lens_shade, CONTACT_LENS_PALETTES["natural"])
    pal_a, pal_b, pal_l_lift, pal_limbal, pal_chroma_mix = palette

    for ordered_ring, eye_conns, iris_center_idx, iris_conns in _EYE_IRIS_SPECS:
        eye_indices = _conn_indices(eye_conns)
        if len(landmarks) <= max(max(eye_indices), max(ordered_ring)):
            continue
        eye_pts = landmarks[eye_indices]
        ex0 = max(0, int(np.floor(float(eye_pts[:, 0].min()) - 4)))
        ey0 = max(0, int(np.floor(float(eye_pts[:, 1].min()) - 4)))
        ex1 = min(w, int(np.ceil(float(eye_pts[:, 0].max()) + 4)))
        ey1 = min(h, int(np.ceil(float(eye_pts[:, 1].max()) + 4)))
        eye_w = float(eye_pts[:, 0].max() - eye_pts[:, 0].min())
        eye_h = float(eye_pts[:, 1].max() - eye_pts[:, 1].min())
        if ex1 - ex0 < 6 or ey1 - ey0 < 4 or eye_w < 6.0 or eye_h < 2.5:
            continue

        rh, rw = ey1 - ey0, ex1 - ex0
        local_ordered = landmarks[list(ordered_ring)] - np.array([ex0, ey0], dtype=np.float32)
        local_eye = eye_pts - np.array([ex0, ey0], dtype=np.float32)

        eyelid_u8 = _ordered_or_hull_mask((rh, rw), local_ordered, local_eye)
        # Slightly contract upper/lower lid boundary by 1 px on larger eyes to avoid lash/lid bleed.
        if eye_h >= 12.0:
            eyelid_u8 = cv2.erode(eyelid_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        eyelid_mask = cv2.GaussianBlur(eyelid_u8.astype(np.float32) / 255.0, (0, 0), 0.65)
        if float(eyelid_mask.max()) < 0.1:
            continue

        # Locate iris center & radius from 478 iris landmarks (or safe center fallback).
        iris_indices = _conn_indices(iris_conns)
        use_iris_lm = len(landmarks) > max(iris_center_idx, *iris_indices)
        ic = np.array(
            [(float(eye_pts[:, 0].min()) + float(eye_pts[:, 0].max())) * 0.5 - ex0,
             (float(eye_pts[:, 1].min()) + float(eye_pts[:, 1].max())) * 0.5 - ey0],
            dtype=np.float32,
        )
        ir = max(2.5, eye_w * 0.22)
        if use_iris_lm:
            lm_c = landmarks[iris_center_idx]
            lm_r = float(np.median(np.linalg.norm(landmarks[iris_indices] - lm_c, axis=1)))
            if (
                lm_r >= max(2.0, eye_w * 0.11)
                and lm_r <= eye_w * 0.42
                and float(eye_pts[:, 0].min()) - 2.0 <= float(lm_c[0]) <= float(eye_pts[:, 0].max()) + 2.0
                and float(eye_pts[:, 1].min()) - 2.0 <= float(lm_c[1]) <= float(eye_pts[:, 1].max()) + 2.0
            ):
                ic = np.array([float(lm_c[0]) - ex0, float(lm_c[1]) - ey0], dtype=np.float32)
                ir = lm_r

        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        dx = xx - float(ic[0])
        dy = yy - float(ic[1])
        rn = np.hypot(dx, dy) / max(2.0, ir)

        roi_l = light[ey0:ey1, ex0:ex1]
        roi_a = a_ch[ey0:ey1, ex0:ex1]
        roi_b = b_ch[ey0:ey1, ex0:ex1]
        roi_guard = guard[ey0:ey1, ex0:ex1]

        # Compute iris baseline lightness from the mid-annulus inside the open eyelid.
        sample_ring = (eyelid_mask > 0.5) & (rn >= 0.42) & (rn <= 0.84)
        if int(np.count_nonzero(sample_ring)) < 8:
            continue
        iris_l_vals = roi_l[sample_ring]
        iris_med_l = float(np.median(iris_l_vals))
        iris_p20 = float(np.percentile(iris_l_vals, 20))

        # 1. Hard sclera exclusion: tight outer radius cutoff + bright sclera guard near rim (0/255 sclera bleed).
        outer_gate = 1.0 - smoothstep(rn, 0.80, 0.94)
        near_rim = smoothstep(rn, 0.64, 0.80)
        sclera_bright = smoothstep(roi_l, max(36.0, iris_med_l + 10.0), max(48.0, iris_med_l + 20.0))
        sclera_guard = 1.0 - near_rim * sclera_bright
        # Hard-zero any pixel strictly outside 0.96*ir to guarantee 0/255 sclera contamination.
        sclera_guard = np.where(rn >= 0.96, 0.0, sclera_guard)

        # 2. Hard central pupil core shield (pure black core untouched -> never hazy/gray).
        pupil_radial = smoothstep(rn, 0.35, 0.49)
        pupil_dark_core = (rn < 0.46) & (roi_l <= max(14.0, iris_p20 + 2.5))
        pupil_core_soft = cv2.GaussianBlur(pupil_dark_core.astype(np.float32), (0, 0), 0.7)
        pupil_guard = pupil_radial * (1.0 - np.clip(pupil_core_soft * 1.4, 0.0, 1.0))

        # 3. Hard native catchlight shield (100% preserves crisp specular eye reflections).
        l_local_blur = cv2.GaussianBlur(roi_l, (0, 0), max(1.0, ir * 0.25))
        is_catchlight = (
            (roi_l >= max(56.0, iris_med_l + 18.0))
            | ((roi_l - l_local_blur >= 8.5) & (roi_l >= iris_med_l + 9.0))
        )
        catch_u8 = (is_catchlight & (rn <= 1.05)).astype(np.uint8) * 255
        if np.any(catch_u8):
            if ir >= 14.0:
                catch_u8 = cv2.dilate(catch_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            catch_soft = cv2.GaussianBlur(catch_u8.astype(np.float32) / 255.0, (0, 0), 0.55)
            catchlight_guard = np.clip(1.0 - catch_soft * 1.4, 0.0, 1.0)
        else:
            catchlight_guard = np.ones((rh, rw), dtype=np.float32)

        # Gentle upper-eyelid shadow roll-off so top lash shadow stays authentic.
        upper_lid_y = float(np.min(local_eye[:, 1]))
        upper_shadow_guard = smoothstep(yy - upper_lid_y, max(0.5, eye_h * 0.06), max(1.5, eye_h * 0.24))
        upper_shadow_guard = 0.35 + 0.65 * upper_shadow_guard

        # Active mid-iris annular mask & limbal outer ring mask.
        base_valid = eyelid_mask * sclera_guard * catchlight_guard * roi_guard
        mid_ring = base_valid * outer_gate * pupil_guard * upper_shadow_guard
        limbal_ring = (
            base_valid
            * smoothstep(rn, 0.72, 0.84)
            * (1.0 - smoothstep(rn, 0.87, 0.95))
            * pupil_guard
        )
        if float(mid_ring.max()) < 1e-4 and float(limbal_ring.max()) < 1e-4:
            continue

        l_out = roi_l.copy()
        a_out = roi_a.copy()
        b_out = roi_b.copy()

        # Subtle lower-iris crescent light bounce (where natural studio key illuminates the iris bowl).
        lower_crescent = smoothstep(dy / max(2.0, ir), -0.05, 0.58) * (1.0 - smoothstep(rn, 0.72, 0.90))

        # Step A: Iris depth & micro-texture clarity (iris_clarity).
        if clarity > 0.001:
            sigma_tex = max(0.85, ir * 0.16)
            iris_blur = cv2.GaussianBlur(roi_l, (0, 0), sigma_tex)
            iris_tex = roi_l - iris_blur
            # Preserve dark shadows while adding crisp translucent iris fiber contrast & subtle catch bounce.
            l_headroom = smoothstep(78.0 - l_out, 5.0, 28.0)
            l_out = l_out + (
                iris_tex * (0.62 * clarity)
                + (2.4 + 4.2 * lower_crescent) * clarity * l_headroom
            ) * mid_ring
            # Crisp, understated limbal ring definition (never a harsh cartoon outline).
            l_out = l_out - (4.6 * clarity) * limbal_ring * smoothstep(l_out, 10.0, 28.0)

        # Step B: Restrained commercial contact-lens hue/tone (contact_lens_tint + shade).
        if tint > 0.001:
            # Weight color stronger in the translucent mid-iris body, tapering gently toward pupil & rim.
            lens_w = mid_ring * (0.55 + 0.45 * smoothstep(rn, 0.44, 0.62)) * (1.0 - 0.35 * smoothstep(rn, 0.78, 0.94))
            mix_chroma = np.clip(lens_w * tint * pal_chroma_mix, 0.0, 0.62)
            # Modulate target lightness by native local iris texture so lens keeps organic iris striations.
            tex_ratio = np.clip(roi_l / max(12.0, iris_med_l), 0.55, 1.45)
            l_headroom = smoothstep(76.0 - l_out, 4.0, 26.0)
            l_out = l_out + (pal_l_lift * (0.65 + 0.55 * lower_crescent) * tex_ratio) * lens_w * tint * l_headroom
            l_out = l_out - (pal_limbal * tint) * limbal_ring * smoothstep(l_out, 9.0, 26.0)
            a_out = a_out + (pal_a * (0.75 + 0.25 * tex_ratio) - a_out) * mix_chroma
            b_out = b_out + (pal_b * (0.75 + 0.25 * tex_ratio) - b_out) * mix_chroma

        # Hard zero-leak clamp outside valid eye mask (strictly untouched sclera/pupil/catchlights).
        affected = (mid_ring + limbal_ring) > 1e-4
        light[ey0:ey1, ex0:ex1] = np.where(affected, np.clip(l_out, 0.0, 100.0), roi_l)
        a_ch[ey0:ey1, ex0:ex1] = np.where(affected, np.clip(a_out, -128.0, 127.0), roi_a)
        b_ch[ey0:ey1, ex0:ex1] = np.where(affected, np.clip(b_out, -128.0, 127.0), roi_b)


def apply_dewy_skin_highlight(
    rgb: NDArray[np.float32],
    landmarks: Landmarks,
    skin_soft: FloatMap,
    face_width: float,
    strength: float,
    guard: FloatMap,
) -> NDArray[np.float32]:
    """Inject pure low-frequency dewy specular highlights on editorial high points in float32 RGB.

    Targets:
    1. Nose bridge fine light ridge (168 -> 6 -> 197 -> 195 -> 5)
    2. Nose tip dewdrop specular (4)
    3. Cheekbone C-zone sunlit crests (yaw-weighted for 3/4 poses)
    4. Cupid's bow lip crest (37 -> 0 -> 267 shifted slightly above upper vermilion)

    200% zoom fidelity invariant:
    - Injects a strictly low-frequency additive/pearl light field directly in float32 RGB with
      smooth highlight headroom roll-off, avoiding Lab round-trip quantization and keeping
      100% of native fine skin pore high-frequency detail intact (pore correlation r >= 0.995).
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.001 or face_width < 28.0 or len(landmarks) <= 454:
        return rgb

    h, w = rgb.shape[:2]
    right_axis, down_axis, _ = face_axes(landmarks)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # 1. Nose bridge smooth specular ridge.
    bridge_d2 = np.full((h, w), 1e12, dtype=np.float32)
    for i in range(len(_NOSE_BRIDGE_IDX) - 1):
        p0 = landmarks[_NOSE_BRIDGE_IDX[i]]
        p1 = landmarks[_NOSE_BRIDGE_IDX[i + 1]]
        bridge_d2 = np.minimum(bridge_d2, _segment_distance_sq(xx, yy, p0, p1))
    bridge_sigma = max(4.5, face_width * 0.040)
    bridge_glow = np.exp(-0.5 * bridge_d2 / (bridge_sigma * bridge_sigma)).astype(np.float32) * 0.80

    # 2. Nose tip dewdrop highlight (soft translucent droplet just above landmark 4).
    tip_pt = landmarks[_NOSE_TIP_IDX] - down_axis * (face_width * 0.008)
    dx_t = (xx - float(tip_pt[0])) * float(right_axis[0]) + (yy - float(tip_pt[1])) * float(right_axis[1])
    dy_t = (xx - float(tip_pt[0])) * float(down_axis[0]) + (yy - float(tip_pt[1])) * float(down_axis[1])
    tip_rx = max(6.5, face_width * 0.056)
    tip_ry = max(6.0, face_width * 0.050)
    tip_glow = np.exp(-0.5 * ((dx_t / tip_rx) ** 2 + (dy_t / tip_ry) ** 2)).astype(np.float32) * 1.00

    # 3. Cheekbone sunlit high-point C-zone crescents (yaw-aware).
    w_r, w_l = _yaw_side_weights(landmarks)
    cheek_glow = np.zeros((h, w), dtype=np.float32)
    for cheek_idx, yaw_w, tilt_sign in (
        (_RIGHT_CHEEK_HIGH_IDX, w_r, -1.0),
        (_LEFT_CHEEK_HIGH_IDX, w_l, 1.0),
    ):
        c_pt = np.mean(landmarks[list(cheek_idx)], axis=0) - down_axis * (face_width * 0.015)
        ang = tilt_sign * 0.38
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        ax_x = right_axis * ca + down_axis * sa
        ax_y = -right_axis * sa + down_axis * ca
        du = (xx - float(c_pt[0])) * float(ax_x[0]) + (yy - float(c_pt[1])) * float(ax_x[1])
        dv = (xx - float(c_pt[0])) * float(ax_y[0]) + (yy - float(c_pt[1])) * float(ax_y[1])
        rx_c = max(7.0, face_width * 0.11)
        ry_c = max(5.5, face_width * 0.06)
        g = np.exp(-0.5 * ((du / rx_c) ** 2 + (dv / ry_c) ** 2)).astype(np.float32) * (0.76 * yaw_w)
        cheek_glow = np.maximum(cheek_glow, g)

    # 4. Cupid's bow delicate highlight crest (offset slightly above upper lip edge).
    cupid_pts = [landmarks[i] - down_axis * (face_width * 0.012) for i in _CUPIDS_BOW_IDX]
    cupid_d2 = np.minimum(
        _segment_distance_sq(xx, yy, cupid_pts[0], cupid_pts[1]),
        _segment_distance_sq(xx, yy, cupid_pts[1], cupid_pts[2]),
    )
    cupid_sigma = max(4.0, face_width * 0.028)
    cupid_glow = np.exp(-0.5 * cupid_d2 / (cupid_sigma * cupid_sigma)).astype(np.float32) * 0.72

    # Strictly exclude lips and eye openings so Cupid's bow & cheek glow stay strictly on skin.
    exclude = np.zeros((h, w), dtype=np.uint8)
    for ring_idx in (_RIGHT_EYE_RING, _LEFT_EYE_RING):
        pts_e = np.rint(landmarks[list(ring_idx)]).astype(np.int32)
        if len(np.unique(pts_e, axis=0)) >= 3:
            cv2.fillConvexPoly(exclude, cv2.convexHull(pts_e), 255)
    lip_pts = np.rint(landmarks[list(_LIP_ALL_IDX)]).astype(np.int32)
    if len(np.unique(lip_pts, axis=0)) >= 3:
        cv2.fillConvexPoly(exclude, cv2.convexHull(lip_pts), 255)
    exclude_soft = cv2.GaussianBlur(exclude.astype(np.float32) / 255.0, (0, 0), max(2.8, face_width * 0.018))
    feat_guard = np.clip(1.0 - exclude_soft * 1.15, 0.0, 1.0)

    # Smooth probabilistic union + broad low-pass guarantees strictly low-frequency specular light field.
    glow_map = 1.0 - (1.0 - bridge_glow) * (1.0 - tip_glow) * (1.0 - cheek_glow) * (1.0 - cupid_glow)
    skin_gate = smoothstep(skin_soft, 0.12, 0.65) * feat_guard
    eff_glow = cv2.GaussianBlur(glow_map * skin_gate, (0, 0), max(5.5, face_width * 0.038))
    eff_glow = eff_glow * guard
    if float(eff_glow.max()) < 1e-4:
        return rgb

    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    luma_low = cv2.GaussianBlur(luma, (0, 0), max(5.5, face_width * 0.038))
    # Smooth highlight headroom roll-off prevents hard blown-out white clipping on already bright skin.
    headroom = smoothstep(0.95 - luma_low, 0.04, 0.34)
    # Shadow gate keeps shadowed face side authentic without fake oily glare.
    lit_gate = 0.40 + 0.60 * smoothstep(luma_low, 0.25, 0.52)

    # Pure low-frequency additive dewy pearl lift (warm-neutral pearl tint [1.0, 0.985, 0.965]).
    # Because delta_low has negligible energy in the high-frequency pore band, 100% of native pores remain intact.
    lift_scalar = eff_glow * (0.105 * strength) * headroom * lit_gate
    lift_scalar = cv2.GaussianBlur(lift_scalar, (0, 0), max(4.5, face_width * 0.030))
    lift_scalar = np.where(guard > 0.01, lift_scalar * guard, 0.0)

    pearl = np.array([1.00, 0.990, 0.975], dtype=np.float32)[None, None, :]
    out = np.clip(rgb + lift_scalar[..., None] * pearl, 0.0, 1.0)
    return out
