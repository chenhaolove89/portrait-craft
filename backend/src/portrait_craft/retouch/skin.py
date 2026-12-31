"""Conservative blemish cleanup and texture-preserving guided skin smoothing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import Mask, RGBImage
from portrait_craft.retouch.foundation_vision import SkinLesionSegMaps, get_builtin_micro_suite
from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter, texture_preserving_inpaint
from portrait_craft.retouch.skin_sculpt import effective_face_width, sculpt_skin_bands
from portrait_craft.retouch.tonal_math import smoothstep


@dataclass(slots=True)
class BlemishResult:
    image: RGBImage
    candidate_mask: Mask
    candidate_count: int
    protected_mole_mask: Mask | None = None
    protected_pigment_mask: Mask | None = None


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


def _apply_lab_delta(
    image: RGBImage,
    affected: NDArray[np.bool_],
    original_lab: NDArray[np.float32],
    adjusted_lab: NDArray[np.float32],
) -> None:
    # Subtract the same conversion of the unedited values so quantization is
    # never applied as an edit. Pixels outside the feather are left byte-exact.
    before = cv2.cvtColor(np.rint(original_lab[:, None]).astype(np.uint8), cv2.COLOR_LAB2RGB)
    after = cv2.cvtColor(np.rint(np.clip(adjusted_lab[:, None], 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2RGB)
    delta = after[:, 0].astype(np.int16) - before[:, 0].astype(np.int16)
    image[affected] = np.clip(image[affected].astype(np.int16) + delta, 0, 255).astype(np.uint8)


def _reduce_skin_redness(
    image: RGBImage,
    skin_mask: Mask,
    candidates: Mask,
    protected_moles: Mask,
    *,
    face_height: int,
    strength: float,
    child_safe: bool,
    makeup_protect_map: NDArray[np.float32] | None,
    nn_acne_prob: NDArray[np.float32] | None = None,
) -> tuple[Mask, int]:
    """Reduce compact, red-dominant discoloration without replacing its texture."""
    weights = smoothstep(skin_mask.astype(np.float32) / 255.0, 0.36, 0.82)
    if makeup_protect_map is not None:
        weights *= 1.0 - smoothstep(makeup_protect_map, 0.25, 0.8)
    weights[protected_moles > 0] = 0.0
    if float(weights.max()) < 0.35:
        return candidates, 0

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    chroma = lab[:, :, 1:]
    # Estimate the neighboring skin color at two scales. Normalized support
    # prevents hair, shadow beyond the jaw, and the background from serving as references.
    detail_sigma = max(0.65, face_height * 0.0017)
    context_sigma = max(3.0, face_height * 0.015)
    weighted_chroma = chroma * weights[:, :, None]
    detail_weight = cv2.GaussianBlur(weights, (0, 0), detail_sigma)
    context_weight = cv2.GaussianBlur(weights, (0, 0), context_sigma)
    detail = cv2.GaussianBlur(weighted_chroma, (0, 0), detail_sigma)
    detail /= np.maximum(detail_weight[..., None], 1e-4)
    context = cv2.GaussianBlur(weighted_chroma, (0, 0), context_sigma)
    context /= np.maximum(context_weight[..., None], 1e-4)
    detail -= context
    red, yellow = cv2.split(detail)
    del weighted_chroma, detail, context, detail_weight
    threshold = 4.5 if child_safe else 3.2
    core = (
        (weights > 0.3)
        & (context_weight > 0.32)
        & (red >= threshold)
        & (red > 1.15 * np.maximum(yellow, 0.0) + 1.5)
        & (candidates == 0)
    )
    if nn_acne_prob is not None and nn_acne_prob.shape == image.shape[:2]:
        nn_red_core = (
            (weights > 0.3)
            & (context_weight > 0.32)
            & (nn_acne_prob >= (0.52 if child_safe else 0.38))
            & (red >= threshold * 0.65)
            & (red > 0.95 * np.maximum(yellow, 0.0) + 0.8)
            & (candidates == 0)
        )
        core = core | nn_red_core
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
    selected = np.zeros_like(candidates)
    min_area = max(3, round((face_height * 0.0025) ** 2))
    max_span = max(9, face_height * 0.078)
    accepted = 0
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < min_area or max(w, h) > max_span or max(w, h) > 3 * min(w, h):
            continue
        box = np.s_[y : y + h, x : x + w]
        selected[box][labels[box] == label] = 255
        accepted += 1
    if accepted == 0:
        return candidates, 0

    feather = cv2.GaussianBlur(selected.astype(np.float32) / 255.0, (0, 0), detail_sigma)
    alpha = feather * weights * strength * (0.50 if child_safe else 0.92)
    alpha[(candidates > 0) | (red <= 0.0)] = 0.0
    affected = alpha > 1e-3
    old_lab = lab[affected].astype(np.float32)
    adjusted = old_lab.copy()
    adjusted[:, 1] -= np.minimum(red[affected], 14.0) * alpha[affected]
    if np.any(affected):
        _apply_lab_delta(image, affected, old_lab, adjusted)
    return cv2.max(candidates, selected), accepted


def _pigment_support(
    local_lab: NDArray[np.uint8],
    core: NDArray[np.bool_],
    skin_l_median: float,
    face_height: int,
) -> NDArray[np.bool_]:
    """Veto frame and hair fragments even inside an imperfect face mask."""
    # Use the median-filtered donor skin, not the darkness of the mark itself.
    light = local_lab[:, :, 0]
    radius = max(2, min(12, round(face_height * 0.008)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    span = cv2.morphologyEx(light, cv2.MORPH_GRADIENT, kernel)
    support = (light > 0.56 * skin_l_median) & (span < 48)
    for channel in (1, 2):
        hue = local_lab[:, :, channel]
        typical = float(np.median(hue[core]))
        support &= np.abs(np.subtract(hue, typical, dtype=np.float32)) < 17.0
    return support


def _freckle_regions(
    lab: NDArray[np.uint8],
    local_lab: NDArray[np.uint8],
    allowed: NDArray[np.bool_],
    *,
    face_height: int,
    max_area: int,
    contrast_limit: float,
    lesion_seg: SkinLesionSegMaps | None,
) -> tuple[Mask, int]:
    """Find coherent pigment at face scale, before clipping to skin or makeup."""
    # Single dark pixels and pores have high median contrast too. Average the
    # signed deviations first so adjacent dark/light pore edges cancel.
    sigma = float(np.clip(face_height * 0.00135, 0.58, 2.8))
    delta = cv2.subtract(local_lab, lab, dtype=cv2.CV_32F)
    cv2.GaussianBlur(delta, (0, 0), sigma, dst=delta)
    dark = delta[:, :, 0]
    seeds = dark > 3.0
    confident = None
    if lesion_seg is not None:
        confident = (lesion_seg.freckle_pigment >= 0.42) & allowed
        seeds |= confident & (dark >= 2.5)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8))
    areas = stats[:, cv2.CC_STAT_AREA]
    min_area = max(3, round((face_height * 0.003) ** 2))
    # Blurring grows the connected outline by roughly one sigma, especially
    # on small faces. Compare it with the correspondingly enlarged area.
    footprint = np.pi * (np.sqrt(max_area / np.pi) + sigma) ** 2
    max_span = max(8, face_height * 0.028)
    limit = min(40.0, contrast_limit * 0.92)
    selected = np.zeros_like(allowed, dtype=np.uint8)
    count = 0
    for index in np.flatnonzero((areas >= min_area) & (areas <= footprint)):
        if not index:
            continue
        x, y, w, h, area = stats[index]
        if max(w, h) > min(max_span, min(w, h) * 2.35) or area < 0.39 * w * h:
            continue
        box = np.s_[y : y + h, x : x + w]
        region = labels[box] == index
        if np.count_nonzero(allowed[box] & region) < 0.90 * area:
            continue
        values = delta[box][region]
        peak = float(np.max(values[:, 0]))
        supported = confident is not None and np.count_nonzero(confident[box] & region) > 0.5 * area
        if not (3.5 if supported else 5.8) <= peak < limit:
            continue
        red, yellow = -np.mean(values[:, 1:], axis=0)
        # Both neutral brown and warm pigment occur under foundation. Avoid
        # red-dominant inflammation even where the luminance drop is similar.
        if red > max(2.2, yellow + 0.25):
            continue
        selected[box][region & allowed[box]] = 255
        count += 1
    return selected, count


def remove_blemishes(
    image: RGBImage,
    skin_mask: Mask,
    *,
    strength: float,
    child_safe: bool,
    freckle_reduction: float = 0.0,
    mole_removal: float = 0.0,
    inpainter: OptionalOnnxLamaInpainter | None = None,
    makeup_protect_map: NDArray[np.float32] | None = None,
    pigment_skin_mask: Mask | None = None,
) -> BlemishResult:
    """Three-way classified skin cleanup: acne/red marks vs freckles/sunspots vs protected moles."""
    empty = np.zeros(image.shape[:2], dtype=np.uint8)
    s_acne = float(np.clip(strength, 0.0, 1.0))
    s_freckle = float(np.clip(freckle_reduction, 0.0, 1.0))
    s_mole = 0.0 if child_safe else float(np.clip(mole_removal, 0.0, 1.0))
    if max(s_acne, s_freckle, s_mole) <= 0.0 or not np.any(skin_mask):
        return BlemishResult(image=image.copy(), candidate_mask=empty, candidate_count=0)
    if makeup_protect_map is not None:
        protection = smoothstep(makeup_protect_map, 0.65, 0.97)
        skin_mask = np.rint(skin_mask * (1.0 - protection)).astype(np.uint8)

    _, _, _, h = cv2.boundingRect(skin_mask)
    face_height = max(h, 1)
    erosion_radius = max(1, min(9, round(face_height * 0.006)))
    erosion = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (erosion_radius * 2 + 1, erosion_radius * 2 + 1),
    )
    core = cv2.erode(skin_mask, erosion) > 220
    if not np.any(core):
        return BlemishResult(image=image.copy(), candidate_mask=empty, candidate_count=0)

    pigment_allowed = None
    if max(s_mole, s_freckle) > 0.0:
        pigment_allowed = skin_mask > 140
        if pigment_skin_mask is not None:
            pigment_allowed &= pigment_skin_mask > 140
        if makeup_protect_map is not None:
            pigment_allowed &= makeup_protect_map < 0.60

    max_radius = max(2.0 if child_safe else 2.5, face_height * (0.005 if child_safe else 0.008))
    median_kernel = _odd_kernel(round(max_radius * 2 + 1), minimum=5, maximum=25)
    # Keep OpenCV's 8-bit Lab buffers. Only differences and selected
    # samples need floating point. Avoid a full RGB-sized norm temporary.
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    local_lab = cv2.cvtColor(cv2.medianBlur(image, median_kernel), cv2.COLOR_RGB2LAB)
    dark_delta = np.subtract(local_lab[:, :, 0], lab[:, :, 0], dtype=np.float32)
    red_delta = np.subtract(lab[:, :, 1], local_lab[:, :, 1], dtype=np.float32)
    color_distance = np.subtract(lab[:, :, 2], local_lab[:, :, 2], dtype=np.float32)
    np.square(color_distance, out=color_distance)
    color_distance += dark_delta * dark_delta
    color_distance += red_delta * red_delta
    np.sqrt(color_distance, out=color_distance)

    core_darkness = dark_delta[core]
    median_darkness = float(np.median(core_darkness))
    mad = float(np.median(np.abs(core_darkness - median_darkness)))
    threshold = max(12.2 + (2.5 if child_safe else 0.0), 4.0 * max(1.0, mad))
    threshold -= min(1.8, s_acne * 1.8)

    candidates = (
        core
        & (color_distance > threshold * 0.8)
        & ((dark_delta > threshold) | ((red_delta > threshold * 0.7) & (dark_delta > 1.5)))
    )
    micro = get_builtin_micro_suite()
    neural_skin = micro.predict_skin_unet(image, skin_mask)
    lesion_seg = micro.predict_skin_lesion_seg(image, skin_mask)
    if neural_skin is not None:
        nn_thresh = 0.62 if child_safe else 0.48
        nn_cands = (
            core
            & (neural_skin[0] >= nn_thresh)
            & (color_distance > threshold * 0.52)
            & ((dark_delta > 1.2) | (red_delta > threshold * 0.42))
        )
        candidates |= nn_cands
        del nn_cands
    if lesion_seg is not None:
        seg_thresh = 0.56 if child_safe else 0.42
        seg_acne_or_mole = (
            core
            & ((lesion_seg.acne_redness >= seg_thresh) | (lesion_seg.mole_nevus >= 0.48))
            & (lesion_seg.decal_sequin < 0.42)
            & (color_distance > threshold * 0.48)
            & ((dark_delta > 1.0) | (red_delta > threshold * 0.38))
        )
        candidates = (candidates | seg_acne_or_mole) & (~(lesion_seg.decal_sequin >= 0.52))
        del seg_acne_or_mole
    del color_distance, dark_delta, core_darkness

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates.astype(np.uint8),
        connectivity=8,
    )
    max_area = max(6, int(np.pi * max_radius**2))
    # Area follows the square of a linear face scale. Keep the existing noise
    # floor for small portraits and the detail limit for large close-ups.
    min_repair_area = max(2, min(15, round((face_height * 0.004) ** 2)))
    skin_l_median = float(np.median(lab[:, :, 0][core]))
    if pigment_allowed is not None:
        pigment_allowed &= _pigment_support(local_lab, core, skin_l_median, face_height)
    # Adapt the dark-mole floor for deep skin tones while protecting dark moles on lighter skin.
    mole_floor = min(36.0, max(14.0, skin_l_median * 0.28))
    contrast_scale = float(np.clip(skin_l_median / 150.0, 0.72, 1.15))
    contrast_limit = (48.0 if child_safe else 68.0) * contrast_scale

    acne_accepted: list[tuple[float, int]] = []
    mole_accepted: list[tuple[float, int]] = []
    protected_mole_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    pigment_mask = np.zeros_like(protected_mole_mask)

    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not 2 <= area <= max_area:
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

        nn_mole_p = (
            float(np.mean(lesion_seg.mole_nevus[by : by + bh, bx : bx + bw][sub_comp]))
            if lesion_seg is not None
            else 0.0
        )
        is_true_mole = (
            darkest < mole_floor
            or contrast > contrast_limit
            or (
                darkest < min(88.0, skin_l_median * 0.52)
                and contrast > max(34.0, contrast_limit * 0.62)
                and mean_red < 4.5
                and _component_circularity(sub_comp, area) >= 0.45
            )
            or (nn_mole_p >= 0.55 and contrast > max(26.0, contrast_limit * 0.48) and mean_red < 4.2)
        )
        if is_true_mole:
            protected_mole_mask[by : by + bh, bx : bx + bw][sub_comp] = 255
            if (
                s_mole > 0.0 and area >= min_repair_area
                and max(bw, bh) <= 2 * min(bw, bh) and area >= 0.50 * bw * bh
                and _component_circularity(sub_comp, area) >= 0.45
                and pigment_allowed is not None
                and np.all(pigment_allowed[by : by + bh, bx : bx + bw][sub_comp])
            ):
                mole_accepted.append((contrast, label))
            continue
        if area < min_repair_area:
            continue
        # Warm brown spots can have as much luminance contrast as acne. Use
        # local chroma, so a yellow-dominant spot stays under freckle control
        # even without a lesion model. Do not veto red-dominant marks.
        box = np.s_[by : by + bh, bx : bx + bw]
        yellow = np.subtract(lab[box][..., 2], local_lab[box][..., 2], dtype=np.float32)
        mean_yellow = float(np.mean(yellow[sub_comp]))
        pigment = mean_yellow >= max(2.5, mean_red + 1.5)
        if lesion_seg is not None and not pigment and mean_red < threshold * 0.45:
            pigment_score = float(np.mean(lesion_seg.freckle_pigment[box][sub_comp]))
            pigment = pigment_score >= 0.42 and pigment_score > float(np.mean(lesion_seg.acne_redness[box][sub_comp]))
        if pigment:
            pigment_mask[box][sub_comp] = 255
            continue
        if s_acne > 0.0 and (mean_red >= threshold * 0.45 or contrast >= threshold * 2.0):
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

    del candidates, labels, red_delta
    candidate_mask = cv2.max(acne_mask, mole_remove_mask)
    keep_moles = cv2.subtract(protected_mole_mask, mole_remove_mask)
    preserve = cv2.max(keep_moles, pigment_mask)
    total_count = len(selected_acne) + len(selected_moles)
    work = image.copy()
    # A standalone freckle edit can reuse both unmodified source buffers.
    pigment_source = (lab, local_lab) if s_freckle > 0 and not total_count and not s_acne else None
    del lab, local_lab

    # Stage A & B: Texture-preserving inpaint for selected acne marks and (optionally) user-requested moles
    if total_count > 0:
        inpaint_radius = max(2.0, min(9.0, float(round(face_height * 0.0045))))
        inpaint_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        inpaint_mask = cv2.dilate(candidate_mask, inpaint_kernel)
        inpaint_mask[(skin_mask == 0) | (preserve > 0)] = 0
        if inpainter is not None:
            inpaint_tiles_fn = getattr(inpainter, "inpaint_native_tiles", None)
            if callable(inpaint_tiles_fn):
                cleaned = inpaint_tiles_fn(work, inpaint_mask, inpaint_radius, reference_mask=skin_mask)
            else:
                cleaned = inpainter.inpaint(work, inpaint_mask, inpaint_radius, reference_mask=skin_mask)
        else:
            cleaned = texture_preserving_inpaint(
                work, inpaint_mask, inpaint_radius, reference_mask=skin_mask,
            )
        blend = cv2.GaussianBlur(cv2.dilate(acne_mask, inpaint_kernel), (0, 0), 0.65).astype(np.float32)
        blend /= 255.0
        blend *= 0.30 + s_acne * 0.70
        if selected_moles:
            dilated = cv2.dilate(mole_remove_mask, inpaint_kernel)
            mole_blend = cv2.GaussianBlur(dilated, (0, 0), 0.75).astype(np.float32) / 255.0
            mole_blend *= s_mole
            if pigment_allowed is not None:
                mole_blend[~pigment_allowed] = 0.0
            np.maximum(blend, mole_blend, out=blend)
            del mole_blend
        blend *= skin_mask.astype(np.float32) / 255.0
        if np.any(preserve):
            guard = cv2.GaussianBlur(
                cv2.dilate(preserve, inpaint_kernel), (0, 0), 0.85,
            ).astype(np.float32) / 255.0
            blend *= 1.0 - guard
            blend[preserve > 0] = 0.0
            del guard
        # There are at most a few dozen repairs even in a multi-megapixel
        # face crop. Fuse the neural residual only on the nonzero feather.
        active = blend > 0
        alpha = blend[active, None]
        source = work[active].astype(np.float32)
        fill = cleaned[active].astype(np.float32)
        if neural_skin is not None:
            nn_rgb = np.clip(source + neural_skin[1][active] * 255.0, 0.0, 255.0)
            fill = np.rint(np.clip(0.78 * fill + 0.22 * nn_rgb, 0.0, 255.0))
        adjusted = source * (1.0 - alpha) + fill * alpha
        work[active] = np.rint(np.clip(adjusted, 0.0, 255.0)).astype(np.uint8)
        del inpaint_mask, cleaned, active, blend
    del neural_skin, acne_mask, mole_remove_mask, preserve

    if s_acne > 0.0:
        candidate_mask, redness_count = _reduce_skin_redness(
            work, skin_mask, candidate_mask, cv2.max(protected_mole_mask, pigment_mask),
            face_height=face_height, strength=s_acne, child_safe=child_safe,
            makeup_protect_map=makeup_protect_map,
            nn_acne_prob=lesion_seg.acne_redness if lesion_seg is not None else None,
        )
        total_count += redness_count

    # Stage C: Freckle / sunspot selective softening (preserves fine pore high-frequency & protected moles)
    if s_freckle > 0.0:
        if pigment_source is None:
            f_lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)
            f_local_lab = cv2.cvtColor(cv2.medianBlur(work, median_kernel), cv2.COLOR_RGB2LAB)
        else:
            f_lab, f_local_lab = pigment_source
        # Keep both retained and partially repaired moles independent of
        # the freckle slider. Clip the final feather to the same exclusions.
        excl = cv2.dilate(protected_mole_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        allowed = core & (excl == 0)
        if pigment_allowed is not None:
            allowed &= pigment_allowed
        if lesion_seg is not None:
            allowed &= (lesion_seg.decal_sequin < 0.40) & (lesion_seg.mole_nevus < 0.45)
        freckle_mask, freckle_found = _freckle_regions(
            f_lab, f_local_lab, allowed, face_height=face_height, max_area=max_area,
            contrast_limit=contrast_limit, lesion_seg=lesion_seg,
        )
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
            freckle_soft[~allowed] = 0.0
            if np.any(excl):
                excl_soft = cv2.GaussianBlur(excl, (0, 0), 0.9).astype(np.float32) / 255.0
                freckle_soft *= 1.0 - excl_soft

            # Preserve fine micro-pore high frequency while lifting warm-brown freckle pigment
            l_orig = f_lab[:, :, 0].astype(np.float32)
            l_low = cv2.GaussianBlur(l_orig, (0, 0), 0.9)
            pore_high = l_orig - l_low
            affected = freckle_soft > 0.0
            alpha_f = freckle_soft[affected] * (0.78 * s_freckle)
            original_lab = f_lab[affected].astype(np.float32)
            local_values = f_local_lab[affected].astype(np.float32)
            adjusted = original_lab + (local_values - original_lab) * alpha_f[:, None] * np.array(
                [1.0, 0.85, 0.90], dtype=np.float32,
            )
            adjusted[:, 0] += 0.88 * alpha_f * pore_high[affected]
            _apply_lab_delta(work, affected, original_lab, adjusted)
            candidate_mask = cv2.max(candidate_mask, freckle_mask)
            total_count += freckle_found

    return BlemishResult(
        image=work,
        candidate_mask=candidate_mask,
        candidate_count=total_count,
        protected_mole_mask=protected_mole_mask,
        protected_pigment_mask=pigment_mask,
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
    sculpted = sculpt_skin_bands(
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
    if eff_smooth > 0.08:
        neural_skin = get_builtin_micro_suite().predict_skin_unet(sculpted, skin_mask)
        if neural_skin is not None:
            _bprob, skin_res = neural_skin
            # Extract strictly mid/low-frequency neural smoothing residual so native pores remain 100% locked!
            pore_sigma = max(1.0, min(4.0, float(resolved_w) * 0.0055))
            mid_res = cv2.GaussianBlur(skin_res, (0, 0), pore_sigma)
            mid_res = np.clip(mid_res, -10.0 / 255.0, 10.0 / 255.0)
            w_skin = smoothstep(skin_mask.astype(np.float32) / 255.0, 0.25, 0.85)
            if anatomy_protect_map is not None and anatomy_protect_map.shape == w_skin.shape:
                w_skin *= 1.0 - np.clip(anatomy_protect_map, 0.0, 1.0)
            if dimple_protect_map is not None and dimple_protect_map.shape == w_skin.shape:
                w_skin *= 1.0 - np.clip(dimple_protect_map, 0.0, 1.0)
            if makeup_protect_map is not None and makeup_protect_map.shape == w_skin.shape:
                w_skin *= 1.0 - np.clip(makeup_protect_map, 0.0, 1.0)
            nn_gain = float(0.28 * eff_smooth * (1.12 - 0.32 * float(np.clip(preserve_texture, 0.72, 1.0))))
            fused = sculpted.astype(np.float32) + (mid_res * 255.0) * (w_skin * nn_gain)[:, :, None]
            sculpted = np.rint(np.clip(fused, 0.0, 255.0)).astype(np.uint8)
    return sculpted
