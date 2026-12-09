"""Conservative blemish cleanup and texture-preserving guided skin smoothing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import Mask, RGBImage
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter, texture_preserving_inpaint
from portrait_craft.retouch.skin_sculpt import effective_face_width, sculpt_skin_bands


@dataclass(slots=True)
class BlemishResult:
    image: RGBImage
    candidate_mask: Mask
    candidate_count: int


def _odd_kernel(value: int, *, minimum: int = 3, maximum: int = 15) -> int:
    value = max(minimum, min(maximum, value))
    return value if value % 2 else value + 1


def _component_circularity(sub_comp: NDArray[np.bool_], area: int) -> float:
    if area < 4:
        return 1.0
    contours, _ = cv2.findContours(sub_comp.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    perim = float(cv2.arcLength(contours[0], True))
    if perim <= 1e-4:
        return 1.0
    return float(min(1.0, (4.0 * np.pi * float(area)) / (perim * perim)))


def remove_blemishes(
    image: RGBImage,
    skin_mask: Mask,
    *,
    strength: float,
    child_safe: bool,
    freckle_reduction: float = 0.0,
    mole_removal: float = 0.0,
    inpainter: OptionalOnnxLamaInpainter | None = None,
) -> BlemishResult:
    """Three-way classified skin cleanup: acne/red marks vs freckles/sunspots vs protected moles."""
    empty = np.zeros(image.shape[:2], dtype=np.uint8)
    s_acne = float(np.clip(strength, 0.0, 1.0))
    s_freckle = float(np.clip(freckle_reduction, 0.0, 1.0))
    s_mole = 0.0 if child_safe else float(np.clip(mole_removal, 0.0, 1.0))
    if max(s_acne, s_freckle, s_mole) <= 0.0 or not np.any(skin_mask):
        return BlemishResult(image=image.copy(), candidate_mask=empty, candidate_count=0)

    x, y, w, h = cv2.boundingRect(skin_mask)
    del x, y, w
    face_height = max(h, 1)
    erosion_radius = max(1, min(9, round(face_height * 0.006)))
    erosion = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (erosion_radius * 2 + 1, erosion_radius * 2 + 1),
    )
    core = cv2.erode(skin_mask, erosion) > 220
    if not np.any(core):
        return BlemishResult(image=image.copy(), candidate_mask=empty, candidate_count=0)

    max_radius = max(2.0 if child_safe else 2.5, face_height * (0.005 if child_safe else 0.008))
    median_kernel = _odd_kernel(round(max_radius * 2 + 1), minimum=5, maximum=25)
    local = cv2.medianBlur(image, median_kernel)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    local_lab = cv2.cvtColor(local, cv2.COLOR_RGB2LAB).astype(np.float32)
    dark_delta = local_lab[:, :, 0] - lab[:, :, 0]
    red_delta = lab[:, :, 1] - local_lab[:, :, 1]
    color_distance = np.linalg.norm(lab - local_lab, axis=2)

    core_darkness = dark_delta[core]
    median_darkness = float(np.median(core_darkness))
    mad = float(np.median(np.abs(core_darkness - median_darkness)))
    threshold = max(12.2 + (2.5 if child_safe else 0.0), 4.0 * max(1.0, mad))
    threshold -= min(1.8, max(s_acne, s_mole) * 1.8)

    candidates = (
        core
        & (color_distance > threshold * 0.8)
        & ((dark_delta > threshold) | ((red_delta > threshold * 0.7) & (dark_delta > 1.5)))
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates.astype(np.uint8),
        connectivity=8,
    )
    max_area = max(6, int(np.pi * max_radius**2))
    min_area = 2 if face_height < 500 else 15
    skin_l_median = float(np.median(lab[:, :, 0][core]))
    # Adapt the dark-mole floor for deep skin tones while protecting dark moles on lighter skin.
    mole_floor = min(36.0, max(14.0, skin_l_median * 0.28))
    contrast_scale = float(np.clip(skin_l_median / 150.0, 0.72, 1.15))
    contrast_limit = (48.0 if child_safe else 68.0) * contrast_scale

    acne_accepted: list[tuple[float, int]] = []
    mole_accepted: list[tuple[float, int]] = []
    protected_mole_mask = np.zeros(image.shape[:2], dtype=np.uint8)

    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not min_area <= area <= max_area:
            continue
        bx = int(stats[label, cv2.CC_STAT_LEFT])
        by = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        sub_comp = labels[by : by + bh, bx : bx + bw] == label
        darkest = float(np.min(lab[by : by + bh, bx : bx + bw, 0][sub_comp]))
        local_light = float(np.median(local_lab[by : by + bh, bx : bx + bw, 0][sub_comp]))
        contrast = local_light - darkest
        mean_red = float(np.mean(red_delta[by : by + bh, bx : bx + bw][sub_comp]))
        circ = _component_circularity(sub_comp, area)

        is_true_mole = (
            darkest < mole_floor
            or contrast > contrast_limit
            or (
                darkest < min(88.0, skin_l_median * 0.52)
                and contrast > max(34.0, contrast_limit * 0.62)
                and mean_red < 4.5
                and circ >= 0.45
            )
        )
        if is_true_mole:
            protected_mole_mask[by : by + bh, bx : bx + bw][sub_comp] = 255
            if s_mole > 0.0:
                mole_accepted.append((contrast, label))
            continue
        if s_acne > 0.0:
            acne_accepted.append((contrast + max(0.0, mean_red * 1.4), label))

    limit = 32 if child_safe else 64
    acne_accepted.sort(key=lambda item: item[0])
    mole_accepted.sort(key=lambda item: item[0])
    selected_acne = acne_accepted[-limit:]
    selected_moles = mole_accepted[-24:]

    acne_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mole_remove_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for _, label in selected_acne:
        bx = int(stats[label, cv2.CC_STAT_LEFT])
        by = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        sub_comp = labels[by : by + bh, bx : bx + bw] == label
        acne_mask[by : by + bh, bx : bx + bw][sub_comp] = 255
    for _, label in selected_moles:
        bx = int(stats[label, cv2.CC_STAT_LEFT])
        by = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        sub_comp = labels[by : by + bh, bx : bx + bw] == label
        mole_remove_mask[by : by + bh, bx : bx + bw][sub_comp] = 255

    candidate_mask = cv2.max(acne_mask, mole_remove_mask)
    total_count = len(selected_acne) + len(selected_moles)
    work = image.copy()

    # Stage A & B: Texture-preserving inpaint for selected acne marks and (optionally) user-requested moles
    if total_count > 0:
        inpaint_radius = max(2.0, min(9.0, float(round(face_height * 0.0045))))
        inpaint_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        inpaint_mask = cv2.dilate(candidate_mask, inpaint_kernel)
        inpaint_mask[skin_mask == 0] = 0
        if inpainter is not None:
            cleaned = inpainter.inpaint(work, inpaint_mask, inpaint_radius, reference_mask=skin_mask)
        else:
            cleaned = texture_preserving_inpaint(
                work, inpaint_mask, inpaint_radius, reference_mask=skin_mask,
            )

        acne_dil = cv2.dilate(acne_mask, inpaint_kernel)
        mole_dil = cv2.dilate(mole_remove_mask, inpaint_kernel)
        acne_blend = (cv2.GaussianBlur(acne_dil, (0, 0), 0.65).astype(np.float32) / 255.0) * (
            0.30 + s_acne * 0.70 if s_acne > 0.0 else 0.0
        )
        mole_blend = (cv2.GaussianBlur(mole_dil, (0, 0), 0.75).astype(np.float32) / 255.0) * (
            0.25 + s_mole * 0.75 if s_mole > 0.0 else 0.0
        )
        blend = np.maximum(acne_blend, mole_blend) * (skin_mask.astype(np.float32) / 255.0)
        # Never bleed acne repair over protected moles when mole_removal == 0
        if s_mole <= 0.0 and np.any(protected_mole_mask):
            mole_guard = cv2.GaussianBlur(
                cv2.dilate(protected_mole_mask, inpaint_kernel), (0, 0), 0.85,
            ).astype(np.float32) / 255.0
            blend *= 1.0 - mole_guard
        out_f = work.astype(np.float32) * (1.0 - blend[:, :, None]) + cleaned.astype(np.float32) * blend[:, :, None]
        work = np.rint(np.clip(out_f, 0, 255)).astype(np.uint8)

    # Stage C: Freckle / sunspot selective softening (preserves fine pore high-frequency & protected moles)
    if s_freckle > 0.0:
        f_lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB).astype(np.float32)
        f_local_rgb = cv2.medianBlur(work, median_kernel)
        f_local_lab = cv2.cvtColor(f_local_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        f_dark = f_local_lab[:, :, 0] - f_lab[:, :, 0]
        f_red = f_lab[:, :, 1] - f_local_lab[:, :, 1]
        f_yellow = f_lab[:, :, 2] - f_local_lab[:, :, 2]

        excl = np.zeros(image.shape[:2], dtype=np.uint8)
        if s_mole <= 0.0 and np.any(protected_mole_mask):
            excl = cv2.dilate(protected_mole_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        freckle_raw = (
            core
            & (excl == 0)
            & (f_dark >= 3.8)
            & (f_dark <= contrast_limit * 0.92)
            & ((f_yellow >= 1.5) | ((f_dark >= 6.0) & (f_red < 11.0)))
        )
        f_cnt, f_lbl, f_stats, _ = cv2.connectedComponentsWithStats(freckle_raw.astype(np.uint8), connectivity=8)
        max_freckle_area = max(8, int(max_area * 0.90))
        freckle_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        freckle_found = 0
        for fid in range(1, f_cnt):
            f_area = int(f_stats[fid, cv2.CC_STAT_AREA])
            if 2 <= f_area <= max_freckle_area:
                bx = int(f_stats[fid, cv2.CC_STAT_LEFT])
                by = int(f_stats[fid, cv2.CC_STAT_TOP])
                bw = int(f_stats[fid, cv2.CC_STAT_WIDTH])
                bh = int(f_stats[fid, cv2.CC_STAT_HEIGHT])
                sub_f = f_lbl[by : by + bh, bx : bx + bw] == fid
                freckle_mask[by : by + bh, bx : bx + bw][sub_f] = 255
                freckle_found += 1

        if freckle_found > 0:
            freckle_soft = (
                cv2.GaussianBlur(
                    cv2.dilate(freckle_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))),
                    (0, 0),
                    0.9,
                ).astype(np.float32)
                / 255.0
            )
            freckle_soft *= skin_mask.astype(np.float32) / 255.0
            if np.any(excl):
                excl_soft = cv2.GaussianBlur(excl, (0, 0), 0.9).astype(np.float32) / 255.0
                freckle_soft *= 1.0 - excl_soft

            # Preserve fine micro-pore high frequency while lifting warm-brown freckle pigment
            l_orig = f_lab[:, :, 0]
            l_low = cv2.GaussianBlur(l_orig, (0, 0), 0.9)
            pore_high = l_orig - l_low
            alpha_f = freckle_soft * (0.78 * s_freckle)
            f_lab[:, :, 0] = np.clip(
                l_low + (f_local_lab[:, :, 0] - l_low) * alpha_f + pore_high * (1.0 - 0.12 * alpha_f),
                0.0,
                255.0,
            )
            f_lab[:, :, 1] = np.clip(f_lab[:, :, 1] + (f_local_lab[:, :, 1] - f_lab[:, :, 1]) * (alpha_f * 0.85), 0.0, 255.0)
            f_lab[:, :, 2] = np.clip(f_lab[:, :, 2] + (f_local_lab[:, :, 2] - f_lab[:, :, 2]) * (alpha_f * 0.90), 0.0, 255.0)
            work = cv2.cvtColor(np.rint(f_lab).astype(np.uint8), cv2.COLOR_LAB2RGB)
            candidate_mask = cv2.max(candidate_mask, freckle_mask)
            total_count += freckle_found

    return BlemishResult(
        image=work,
        candidate_mask=candidate_mask,
        candidate_count=total_count,
    )


def smooth_skin(
    image: RGBImage,
    skin_mask: Mask,
    *,
    strength: float,
    preserve_texture: float,
    face_width: float | None = None,
    wrinkle_strength: float = 0.0,
    eyeglass_shadow_mask: NDArray[np.float32] | None = None,
    anatomy_protect_map: NDArray[np.float32] | None = None,
    dimple_protect_map: NDArray[np.float32] | None = None,
    makeup_protect_map: NDArray[np.float32] | None = None,
) -> RGBImage:
    """Face-scale adaptive multi-band frequency balance preserving fine pore texture."""
    eff_smooth = float(np.clip(strength, 0.0, 1.0))
    eff_wrinkle = float(np.clip(wrinkle_strength, 0.0, 1.0))
    if (eff_smooth <= 0.0 and eff_wrinkle <= 0.0) or not np.any(skin_mask):
        return image.copy()

    resolved_w = face_width if face_width is not None else effective_face_width(None, skin_mask)
    # Keep skin smoothing focused purely on mid/high-frequency texture balance; do not inject
    # broad eyeglass shadow brightening here (which created patchy white halos inside lenses).
    del eyeglass_shadow_mask
    return sculpt_skin_bands(
        image,
        skin_mask,
        face_width=resolved_w,
        smooth_mid_strength=float(np.clip(eff_smooth * 0.85, 0.0, 0.85)),
        wrinkle_strength=eff_wrinkle,
        preserve_texture=float(np.clip(preserve_texture, 0.72, 1.0)),
        valley_lift_map=None,
        anatomy_protect_map=anatomy_protect_map,
        dimple_protect_map=dimple_protect_map,
        makeup_protect_map=makeup_protect_map,
    )
