"""Dark suit & formalwear dandruff / lint / dust removal with triple anti-false-positive guards (Route H2).

Designed for dark commercial suiting and formal dresses under strict 200% zoom inspection:
1. Semantic & luminance boundary guard: operates strictly inside an eroded clothing matte
   in dark/mid-dark low-chroma fabric zones, hard-excluding face/neck/body skin, hair strands
   resting on shoulders, white shirt collars, and bright high-contrast garment edges.
2. Periodic weave & jewelry/sequin exemption guard:
   - Computes multi-scale structure-tensor directional coherency and local bright-feature density
     so pinstripe suits, herringbone wool, plaid/grid weaves, and densely sequined dresses are
     automatically exempted without blurring weave lines.
   - Evaluates every candidate connected component by area, skeleton thickness, Lab chroma,
     specular cluster density, and surround uniformity to protect buttons, brooches, necklaces,
     pearl trims, sequins, and colored embroidery.
3. Manual protect brush linkage: any pixel covered by `protect_mask` has strictly `0` output delta.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab, smoothstep

FloatMap = NDArray[np.float32]


def _align_optional_mask(
    mask: FloatMap | None,
    shape: tuple[int, int],
) -> FloatMap | None:
    if mask is None:
        return None
    if mask.shape == shape:
        return np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0)
    resized = cv2.resize(
        mask.astype(np.float32, copy=False),
        (shape[1], shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    return np.clip(resized, 0.0, 1.0)


def _compute_periodic_weave_exemption(
    l_ch: FloatMap,
    tophat: FloatMap,
    valid_fabric: NDArray[np.bool_],
    lint_r: int,
) -> FloatMap:
    """Return a [0, 1] exemption map where 1.0 suppresses lint removal on striped/patterned/sequin fabrics."""
    # Mild pre-denoise suppresses isotropic 24MP camera sensor grain while keeping real pinstripes/herringbone crisp.
    l_den = cv2.GaussianBlur(l_ch, (0, 0), 0.85)
    gx = cv2.Sobel(l_den, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(l_den, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)

    # Adaptive fabric grain floor so normal wool/cotton micro-grain on dark suits never triggers stripe exemption.
    valid_vals = tophat[valid_fabric]
    grain_floor = float(np.percentile(valid_vals, 85)) if valid_vals.size >= 64 else 2.0
    peak_thresh = max(4.5, min(9.5, grain_floor * 1.85 + 2.2))

    # 1. Local top-hat peak density & gradient-coverage map over a multi-period context window:
    # A single isolated lint fiber occupies <10% of a 25+ px window, whereas pinstripe suits,
    # herringbone wool, plaid grids, and sequined gowns fill >=22-55% of the window.
    bright_peaks = ((tophat >= peak_thresh) & valid_fabric).astype(np.float32)
    ctx_k = max(25, lint_r * 9) | 1
    local_density = cv2.boxFilter(bright_peaks, cv2.CV_32F, (ctx_k, ctx_k), normalize=True)
    density_exempt = smoothstep(local_density, 0.14, 0.23)

    grad_vals = grad_mag[valid_fabric]
    grad_floor = float(np.percentile(grad_vals, 80)) if grad_vals.size >= 64 else 1.5
    grad_thresh = max(4.2, min(10.0, grad_floor * 1.85 + 1.8))
    grad_active = ((grad_mag >= grad_thresh) & valid_fabric).astype(np.float32)
    grad_coverage = cv2.boxFilter(grad_active, cv2.CV_32F, (ctx_k, ctx_k), normalize=True)

    # 2. Structure-tensor directional coherency gated by repeating coverage (exempts pinstripes/twills
    # while NEVER misclassifying a single isolated straight lint fiber or soft fabric fold as a pinstripe!).
    jxx = gx * gx
    jyy = gy * gy
    jxy = gx * gy

    coherency_max = np.zeros_like(l_ch, dtype=np.float32)
    for sigma_st in (max(4.5, lint_r * 2.0), max(8.5, lint_r * 3.8)):
        sxx = cv2.GaussianBlur(jxx, (0, 0), sigma_st)
        syy = cv2.GaussianBlur(jyy, (0, 0), sigma_st)
        sxy = cv2.GaussianBlur(jxy, (0, 0), sigma_st)
        trace = sxx + syy
        coh = np.sqrt(np.maximum(0.0, (sxx - syy) ** 2 + 4.0 * sxy * sxy)) / (trace + 1e-4)
        energy_gate = smoothstep(trace, 14.0, 38.0)
        coherency_max = np.maximum(coherency_max, coh * energy_gate)

    # Require sustained repeating fabric pattern coverage (>=32% strong gradient area OR >=12% peak density)
    # together with directional coherency so a single hair/lint strand is cleaned while pinstripes stay 100% crisp.
    repeat_gate = np.maximum(smoothstep(grad_coverage, 0.30, 0.46), smoothstep(local_density, 0.11, 0.18))
    stripe_exempt = smoothstep(coherency_max, 0.48, 0.66) * repeat_gate

    # 3. Also detect densely packed high-energy specular fields (sequin dresses / beaded lace).
    spec_peaks = ((tophat >= max(9.5, peak_thresh + 3.5)) & valid_fabric).astype(np.float32)
    spec_k = max(21, lint_r * 8) | 1
    spec_density = cv2.boxFilter(spec_peaks, cv2.CV_32F, (spec_k, spec_k), normalize=True)
    sequin_exempt = smoothstep(spec_density, 0.055, 0.11)

    exempt = np.maximum.reduce([stripe_exempt, density_exempt, sequin_exempt])
    # Slightly dilate/feather exemption so weave borders & sequin edges stay 100% protected.
    exempt_dil = cv2.dilate(
        exempt,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, lint_r * 2 + 1), max(5, lint_r * 2 + 1))),
    )
    return cv2.GaussianBlur(exempt_dil, (0, 0), max(1.5, lint_r * 0.8))


def apply_clothing_lint_removal(
    image: RGBImage,
    clothing_matte: FloatMap | None,
    strength: float,
    *,
    roi_bounds: tuple[int, int, int, int] | None = None,
    person_mask: FloatMap | None = None,
    protect_mask: FloatMap | None = None,
    skin_mask: FloatMap | None = None,
    hair_mask: FloatMap | None = None,
    jewelry_mask: FloatMap | None = None,
    inpainter: Any = None,
) -> RGBImage:
    """Remove isolated dandruff, lint fibers, and dust specks on dark suiting/formalwear.

    Triple anti-false-positive guarantees:
    1. Semantic erosion + dark low-chroma fabric gate (protects skin, shoulder hair, white collars).
    2. Periodic weave coherency/density exemption + connected-component button/jewelry/sequin checks.
    3. Strict 0.0 modification wherever `protect_mask` is painted.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.001 or clothing_matte is None:
        return image.copy()

    h, w = image.shape[:2]
    if h < 16 or w < 16:
        return image.copy()

    matte = _align_optional_mask(clothing_matte, (h, w))
    if matte is None or float(matte.max()) < 0.25:
        return image.copy()

    if person_mask is not None:
        pm = _align_optional_mask(person_mask, (h, w))
        if pm is not None:
            matte = matte * pm

    if float(matte.max()) < 0.25:
        return image.copy()

    # Scale spatial kernels to full image physical dimensions for Preview / ROI / Export consistency.
    short_edge = float(min(h, w))
    lint_r = max(2, min(6, int(round(short_edge * 0.0022))))
    erode_r = max(3, min(14, int(round(short_edge * 0.0045))))
    pad = max(24, erode_r * 3 + lint_r * 5)

    ys, xs = np.where(matte > 0.35)
    if ys.size < 64:
        return image.copy()
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)

    if roi_bounds is not None:
        rx0, ry0, rx1, ry1 = roi_bounds
        x0 = max(x0, rx0 - pad)
        y0 = max(y0, ry0 - pad)
        x1 = min(x1, rx1 + pad)
        y1 = min(y1, ry1 + pad)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return image.copy()

    crop_rgb = image[y0:y1, x0:x1]
    crop_matte = matte[y0:y1, x0:x1]
    rh, rw = crop_rgb.shape[:2]

    # --- Guard 1: Semantic erosion + exclusion of skin, shoulder hair, jewelry, and protect brush ---
    matte_bin = (crop_matte >= 0.62).astype(np.uint8) * 255
    erode_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
    safe_cloth_u8 = cv2.erode(matte_bin, erode_kern)
    if not np.any(safe_cloth_u8):
        return image.copy()

    exclusion_u8 = np.zeros((rh, rw), dtype=np.uint8)
    for opt_m, dil_scale in (
        (skin_mask, max(4, erode_r)),
        (hair_mask, max(4, erode_r + 1)),
        (jewelry_mask, max(6, erode_r * 2)),
    ):
        aligned = _align_optional_mask(opt_m, (h, w))
        if aligned is not None:
            sub = aligned[y0:y1, x0:x1]
            if float(sub.max()) > 0.05:
                m_bin = (sub > 0.12).astype(np.uint8) * 255
                d_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_scale * 2 + 1, dil_scale * 2 + 1))
                exclusion_u8 = cv2.bitwise_or(exclusion_u8, cv2.dilate(m_bin, d_kern))

    protect_sub: FloatMap | None = None
    if protect_mask is not None:
        aligned_p = _align_optional_mask(protect_mask, (h, w))
        if aligned_p is not None:
            protect_sub = aligned_p[y0:y1, x0:x1]
            if float(protect_sub.max()) > 0.01:
                exclusion_u8 = cv2.bitwise_or(exclusion_u8, (protect_sub > 0.01).astype(np.uint8) * 255)

    safe_cloth = (safe_cloth_u8 > 128) & (exclusion_u8 == 0)
    if int(np.count_nonzero(safe_cloth)) < 64:
        return image.copy()

    lab = rgb_to_lab(crop_rgb)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]
    chroma = np.hypot(a_ch, b_ch)

    # Morphological opening strips small bright lint/dandruff specks while keeping fabric & white collars intact.
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lint_r * 2 + 1, lint_r * 2 + 1))
    l_open = cv2.morphologyEx(l_ch, cv2.MORPH_OPEN, open_k)
    med_k = max(3, (lint_r * 2 + 1) | 1)
    # OpenCV medianBlur with ksize > 5 requires CV_8U; quantizing Lab a*/b* (+128) is exact to 0.5 and AVX2-fast.
    a_u8 = np.clip(np.rint(a_ch + 128.0), 0.0, 255.0).astype(np.uint8)
    b_u8 = np.clip(np.rint(b_ch + 128.0), 0.0, 255.0).astype(np.uint8)
    a_med = cv2.medianBlur(a_u8, med_k).astype(np.float32) - 128.0
    b_med = cv2.medianBlur(b_u8, med_k).astype(np.float32) - 128.0
    c_fabric = np.hypot(a_med, b_med)

    # Dark/mid-dark low-chroma fabric gate + steep collar/edge exclusion.
    l_fabric_smooth = cv2.GaussianBlur(l_open, (0, 0), max(2.0, lint_r * 1.1))
    gx_f = cv2.Sobel(l_fabric_smooth, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_f = cv2.Sobel(l_fabric_smooth, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_fabric = np.hypot(gx_f, gy_f)

    # White shirt collar / bright garment border guard: dilate bright zones (>52 L*) and steep bright-edge
    # transitions away from dark cloth without blocking soft natural dark-suit creases.
    bright_garment = ((l_open > 52.0) | ((grad_fabric > 11.0) & (l_open > 38.0))).astype(np.uint8) * 255
    collar_pad = max(3, lint_r + 2)
    collar_guard_excl = cv2.dilate(
        bright_garment,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (collar_pad * 2 + 1, collar_pad * 2 + 1)),
    ) > 0

    # Extra fallback skin-chroma exclusion (protects unmasked wrists/collarbones near dark sleeves).
    skin_like = (l_open > 38.0) & (a_med > 5.0) & (b_med > 7.5)

    valid_fabric = (
        safe_cloth
        & (l_open <= 48.0)
        & (c_fabric <= 22.0)
        & (~collar_guard_excl)
        & (~skin_like)
    )
    if int(np.count_nonzero(valid_fabric)) < 48:
        return image.copy()

    # White Top-Hat isolates small bright specks & thin lint fibers against dark fabric.
    tophat = np.maximum(0.0, l_ch - l_open)

    # --- Guard 2A: Periodic weave (pinstripe/herringbone/grid) & dense sequin field exemption ---
    periodic_exempt = _compute_periodic_weave_exemption(l_ch, tophat, valid_fabric, lint_r)
    not_periodic = periodic_exempt < 0.35

    # Adaptive top-hat threshold based on strength + local fabric sensor-grain floor so 24MP ISO grain
    # never floods connected-component screening or bridges nearby lint fibers.
    valid_th = tophat[valid_fabric]
    grain_p96 = float(np.percentile(valid_th, 96)) if valid_th.size >= 128 else 2.0
    thresh_l = max(float(11.5 - 4.8 * s), min(18.0, grain_p96 * 1.45 + 5.5))
    cand_bin = (
        valid_fabric
        & not_periodic
        & (tophat >= thresh_l)
        # Preliminary pixel chroma guard: dandruff/lint/dust is achromatic whitish-gray, never colorful.
        & (chroma <= 15.5)
        & ((chroma - c_fabric) <= 9.5)
    ).astype(np.uint8)

    if not np.any(cand_bin):
        return image.copy()

    # --- Guard 2B: Connected-component screening (exempts buttons, brooches, necklaces, sequins) ---
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_bin, connectivity=8)
    if num_labels <= 1:
        return image.copy()

    # Compute local distance transform (half-thickness) of all candidates in one fast call.
    dist_map = cv2.distanceTransform(cand_bin, cv2.DIST_L2, 3)

    # Strict geometric bounds for genuine dandruff specks & thin lint fibers.
    max_speck_area = max(48, int(round((short_edge * 0.0060) ** 2)))
    max_fiber_area = max(110, int(round((short_edge * 0.0105) ** 2)))
    max_thickness = max(2.8, min(5.5, short_edge * 0.0024))
    ring_r = max(3, lint_r + 1)
    ring_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_r * 2 + 1, ring_r * 2 + 1))

    # Build cluster-density list ONLY from genuine bright specular components (L_max >= 78, area >= 3)
    # so micro fabric grain never falsely classifies an isolated dandruff speck as a sequin/necklace cluster.
    cluster_radius = max(18.0, lint_r * 6.5)
    specular_centers_list: list[tuple[float, float]] = []
    for lbl_i in range(1, num_labels):
        if int(stats[lbl_i, cv2.CC_STAT_AREA]) < 3:
            continue
        bx_i = int(stats[lbl_i, cv2.CC_STAT_LEFT])
        by_i = int(stats[lbl_i, cv2.CC_STAT_TOP])
        bw_i = int(stats[lbl_i, cv2.CC_STAT_WIDTH])
        bh_i = int(stats[lbl_i, cv2.CC_STAT_HEIGHT])
        sub_l = l_ch[by_i : by_i + bh_i, bx_i : bx_i + bw_i]
        sub_m = labels[by_i : by_i + bh_i, bx_i : bx_i + bw_i] == lbl_i
        if float(sub_l[sub_m].max()) >= 78.0:
            specular_centers_list.append((float(centroids[lbl_i, 0]), float(centroids[lbl_i, 1])))
    specular_centers = (
        np.array(specular_centers_list, dtype=np.float32)
        if specular_centers_list
        else np.zeros((0, 2), dtype=np.float32)
    )

    approved_mask = np.zeros((rh, rw), dtype=np.uint8)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 1 or area > max_fiber_area:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        # Tight padded local slice for fast per-component inspection.
        sx0 = max(0, bx - ring_r - 2)
        sy0 = max(0, by - ring_r - 2)
        sx1 = min(rw, bx + bw + ring_r + 2)
        sy1 = min(rh, by + bh + ring_r + 2)

        comp = labels[sy0:sy1, sx0:sx1] == lbl
        comp_u8 = comp.astype(np.uint8)

        # 1. Thickness / shape gate: thick blobs (buttons, pearl studs, printed dots) are exempted.
        peak_thick = float(dist_map[sy0:sy1, sx0:sx1][comp].max())
        if peak_thick > max_thickness:
            continue
        # Larger areas are accepted ONLY if they are genuinely thin elongated lint/hair fibers.
        if area > max_speck_area:
            elongation = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if peak_thick > max(2.2, max_thickness * 0.68) or (elongation < 2.2 and area / max(1, bw * bh) > 0.45):
                continue

        # 2. Component chroma & metallic-specular gate (exempts gold/colored buttons, embroidery, jewelry).
        comp_l = l_ch[sy0:sy1, sx0:sx1][comp]
        comp_c = chroma[sy0:sy1, sx0:sx1][comp]
        comp_bg_c = c_fabric[sy0:sy1, sx0:sx1][comp]
        if float(np.percentile(comp_c, 75)) > 13.5 or float(np.median(comp_c - comp_bg_c)) > 7.5:
            continue

        # 3. Surround ring uniformity & button/necklace highlight guard:
        # Genuine lint sits directly on uniform dark low-chroma fabric; button speculars sit inside
        # a brighter/colored/structured button halo, and jewelry glints sit on bright/metallic chains.
        ring_u8 = cv2.dilate(comp_u8, ring_kern) - comp_u8
        ring_bool = ring_u8 > 0
        if int(np.count_nonzero(ring_bool)) < 4:
            continue
        ring_l = l_open[sy0:sy1, sx0:sx1][ring_bool]
        ring_c = chroma[sy0:sy1, sx0:sx1][ring_bool]
        ring_l_med = float(np.median(ring_l))
        ring_l_std = float(np.std(ring_l))
        ring_c_p80 = float(np.percentile(ring_c, 80))

        # Exempt if sitting on a colored button/ornament or bright structured object rather than dark cloth.
        if ring_c_p80 > 15.0 or ring_l_med > 46.0 or ring_l_std > 11.5:
            continue

        # Exempt ultra-bright metallic specular pinpoints surrounded by many sibling glints (necklace/sequins).
        if float(comp_l.max()) > 84.0 and len(specular_centers) >= 6:
            cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])
            dists = np.hypot(specular_centers[:, 0] - cx, specular_centers[:, 1] - cy)
            neighbors = int(np.count_nonzero((dists > 0.5) & (dists <= cluster_radius)))
            if neighbors >= 5:
                continue

        # Check periodic exemption at component centroid as final safeguard.
        if float(periodic_exempt[sy0:sy1, sx0:sx1][comp].mean()) >= 0.30:
            continue

        approved_mask[sy0:sy1, sx0:sx1] = np.maximum(approved_mask[sy0:sy1, sx0:sx1], comp_u8 * 255)

    if not np.any(approved_mask):
        return image.copy()

    # --- Guard 3: Texture-matched dark fabric infill + strict 0.0 manual protect linkage ---
    # Dilate approved lint slightly by 1 px so bright anti-aliased fringe pixels are cleanly absorbed.
    infill_bin = cv2.dilate(approved_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if protect_sub is not None:
        infill_bin[protect_sub > 0.01] = 0
    infill_bin[exclusion_u8 > 0] = 0
    if not np.any(infill_bin):
        return image.copy()

    alpha = cv2.GaussianBlur(infill_bin.astype(np.float32) / 255.0, (0, 0), 0.75)
    alpha = np.clip(alpha * (0.72 + 0.28 * s) * (1.0 - periodic_exempt), 0.0, 1.0)
    if protect_sub is not None:
        # Hard zero out every protected pixel before blending.
        alpha = np.where(protect_sub > 0.01, 0.0, alpha)
    alpha = np.where(exclusion_u8 > 0, 0.0, alpha)

    affected = alpha > 1e-3
    if not np.any(affected):
        return image.copy()

    # Prefer 1:1 native-resolution neural fabric weave synthesis (LaMa / MI-GAN) when installed!
    inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None) if inpainter is not None else None
    has_nn_inp = bool(getattr(inpainter, "has_neural_inpainter", False))
    if has_nn_inp and callable(inpaint_tiles_fn):
        nn_crop = inpaint_tiles_fn(
            crop_rgb,
            infill_bin,
            float(max(2, lint_r)),
            reference_mask=safe_cloth_u8,
        )
        blended_nn = (
            crop_rgb.astype(np.float32) * (1.0 - alpha[..., None])
            + nn_crop.astype(np.float32) * alpha[..., None]
        )
        converted = np.rint(np.clip(blended_nn, 0.0, 255.0)).astype(np.uint8)
    else:
        # T0 offline fallback when no neural inpaint model is installed
        clean_weight = (infill_bin == 0).astype(np.float32) * (crop_matte > 0.35).astype(np.float32)
        sigma_fill = max(2.2, lint_r * 1.35)
        w_blur = cv2.GaussianBlur(clean_weight, (0, 0), sigma_fill) + 1e-5
        l_fill = cv2.GaussianBlur(l_ch * clean_weight, (0, 0), sigma_fill) / w_blur
        a_fill = cv2.GaussianBlur(a_ch * clean_weight, (0, 0), sigma_fill) / w_blur
        b_fill = cv2.GaussianBlur(b_ch * clean_weight, (0, 0), sigma_fill) / w_blur

        l_hf = l_ch - cv2.GaussianBlur(l_ch, (0, 0), max(1.2, lint_r * 0.6))
        shift_px = max(4, lint_r * 2 + 1)
        l_hf_clean = l_hf * clean_weight
        l_hf_shifted = np.roll(l_hf_clean, shift=shift_px, axis=0)
        w_shifted = np.roll(clean_weight, shift=shift_px, axis=0)
        grain_reinject = np.where(w_shifted > 0.5, np.clip(l_hf_shifted, -2.5, 2.5), 0.0) * 0.65

        lab_out = lab.copy()
        lab_out[:, :, 0] = np.clip(l_ch + (l_fill + grain_reinject - l_ch) * alpha, 0.0, 100.0)
        lab_out[:, :, 1] = np.clip(a_ch + (a_fill - a_ch) * alpha, -128.0, 127.0)
        lab_out[:, :, 2] = np.clip(b_ch + (b_fill - b_ch) * alpha, -128.0, 127.0)
        converted = lab_to_rgb(lab_out)
    out = image.copy()
    out_crop = out[y0:y1, x0:x1]
    out_crop[affected] = converted[affected]
    return out
