"""Local contrast corrections for faint spots and relief under blush."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import Mask, RGBImage
from portrait_craft.retouch.inpaint import texture_preserving_inpaint
from portrait_craft.retouch.tonal_math import smoothstep

FloatMap = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Spot:
    x: int
    y: int
    radius: int
    relief: bool = False
    redness: float = 0.0


def _locate(
    image: RGBImage,
    skin: Mask,
    makeup: FloatMap,
    blush: FloatMap,
    height: int,
) -> tuple[list[Spot], Mask | None]:
    # Analyse at a common scale so a tiny spot on a full-resolution portrait
    # and its fit preview are judged against the same surrounding skin.
    scale = 600.0 / height
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    weights = cv2.resize(skin, size)
    cosmetics = cv2.resize(makeup, size)
    cheeks = cv2.resize(blush, size)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    surrounding = cv2.GaussianBlur(lab, (0, 0), 8.0)
    detail = cv2.GaussianBlur(lab, (0, 0), 1.1) - surrounding
    pigment_depth = None
    if scale > 1.0:
        # Area sampling and bilinear enlargement have already blurred small
        # faces. Account for their kernel variances only when checking the
        # peak of a coherent mark. Keep the original contour and redness map.
        sigma = max(0.55**2, 1.1**2 - (scale**2 - 1.0) / 4.0) ** 0.5
        pigment_depth = surrounding[:, :, 0] - cv2.GaussianBlur(lab[:, :, 0], (0, 0), sigma)
    del surrounding
    light, red, yellow = cv2.split(detail)
    spots: list[Spot] = []
    _, top, _, _ = cv2.boundingRect(weights)
    dark = np.zeros_like(weights)

    def add(
        cx: float, cy: float, radius: float, *, relief: bool = False, redness: float = 0.0,
    ) -> None:
        spots.append(
            Spot(
                round((cx + 0.5) / scale - 0.5),
                round((cy + 0.5) / scale - 0.5),
                max(3, round(radius / scale)),
                relief,
                redness,
            )
        )

    # Segment *before* clipping to skin. Otherwise the end of a hair or
    # glasses rim clipped by a soft boundary looks like an isolated dot.
    _, labels, stats, centers = cv2.connectedComponentsWithStats((light < -6).astype(np.uint8))
    areas = stats[:, cv2.CC_STAT_AREA]
    for index in np.flatnonzero((areas >= 12) & (areas <= 250)):
        if index == 0:
            continue
        x, y, w, h, area = stats[index]
        span = max(w, h)
        if span > 23 or span > 2.5 * min(w, h) or area < 0.42 * w * h:
            continue
        cx, cy = centers[index]
        ix, iy = round(cx), round(cy)
        # Only the upper forehead has a deliberate soft hairline taper.
        if weights[iy, ix] < (20 if iy < top + 90 else 160) or cosmetics[iy, ix] > 0.5:
            continue
        box = np.s_[y : y + h, x : x + w]
        region = labels[box] == index
        peak = -float(light[box][region].min())
        a = float(red[box][region].mean())
        b = float(yellow[box][region].mean())
        # Compact, deep contrast without a strong red cast is more likely
        # a persistent pigment mark. Keep it out of later skin smoothing.
        depth = peak
        if pigment_depth is not None and area >= 6 * scale**2 and a <= 1.1:
            # Never promote a single dark pore or an inflamed red spot.
            depth = max(depth, float(pigment_depth[box][region].max()))
        if depth >= 26 and a < min(6.0, peak * 0.15) and span <= 2 * min(w, h):
            # Frames, glitter and hair also contain small dark islands. A
            # pigment mark needs skin on all sides, including beyond the blob.
            around = weights[max(0, iy - 12) : iy + 13, max(0, ix - 12) : ix + 13]
            if around.size == 25 * 25 and np.mean(around > 140) >= 0.96:
                dark[box][region] = 255
            continue
        if not (10 <= peak < 26 and a > 1.1 and a > b + 0.7):
            continue
        if area < 22 or float(red[box][region].max()) < 1.9:
            continue
        # Attenuate the extra correction near the warm-pigment boundary.
        # Keep the original response for uncertain, nearly yellow marks.
        redness = min(1.0, (a - b - 0.7) / 1.5)
        add(cx, cy, min(16, max(9, span)), redness=redness)

    # A tiny convex bump in blusher has closely paired light and dark
    # lobes. Require both, unlike a freckle, glitter or a wash of colour.
    maxima = (
        (light == cv2.dilate(light, np.ones((7, 7), np.uint8)))
        & (light > 9)
        & (light < 26)
        & (cheeks > 0.55)
        & (weights > 235)
    )
    for y, x in zip(*np.nonzero(maxima), strict=True):
        if x < 10 or y < 10 or x + 10 >= size[0] or y + 10 >= size[1]:
            continue
        box = np.s_[y - 8 : y + 9, x - 8 : x + 9]
        patch = light[box]
        iy, ix = np.unravel_index(patch.argmin(), patch.shape)
        if not -23 < patch[iy, ix] < -8 or (iy - 8) ** 2 + (ix - 8) ** 2 > 52:
            continue
        if np.max(np.abs(detail[box][:, :, 1:])) > 5 or np.min(weights[box]) < 185:
            continue
        if (
            np.count_nonzero(patch > 5) > patch.size * 0.30
            or np.count_nonzero(patch < -5) > patch.size * 0.30
        ):
            continue
        add(x + (ix - 8) * 0.5, y + (iy - 8) * 0.5, 11, relief=True)

    protection = None
    if np.any(dark):
        dark = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        protection = cv2.resize(
            dark, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    return spots, protection


def _match_mark_lighting(
    patch: RGBImage,
    filled: RGBImage,
    mask: Mask,
    reference: NDArray[np.bool_],
    radius: int,
) -> tuple[RGBImage, NDArray[np.bool_]]:
    """Restore a broad light gradient without spreading a raised spot's bright rim."""
    inside = mask > 0
    outside = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
    ring = (outside >= 1.5 * radius) & (outside <= 3.5 * radius)
    donors = reference & ring
    if np.count_nonzero(donors) < max(20, 0.65 * np.count_nonzero(ring)):
        return filled, inside

    rows, cols = np.nonzero(donors)
    basis = np.column_stack((cols, rows, np.ones(rows.size)))
    colors = patch[donors].astype(np.float32)
    plane = np.linalg.lstsq(basis, colors, rcond=None)[0]
    # Downweight hairs and local glints, without letting a few surviving
    # pixels on just one side set the level for an entire repair.
    for cutoff in (18, 11, 8):
        keep = np.max(np.abs(basis @ plane - colors), axis=1) < cutoff
        if np.count_nonzero(keep) < 0.55 * rows.size:
            break
        plane = np.linalg.lstsq(basis[keep], colors[keep], rcond=None)[0]
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    target = plane[0] * xx[..., None] + plane[1] * yy[..., None] + plane[2]
    low = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), max(1.1, radius * 0.4))
    delta = low - target
    if np.median(np.max(np.abs(delta[inside]), axis=1)) > 18.0:
        return filled, inside
    interior = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    alpha = smoothstep(interior, 0.0, 1.25 * radius)
    bright = np.mean(delta, axis=2)
    # Only a soft, near-neutral highlight attached to the repair can
    # continue beyond it. Leave saturated glitter and unrelated edges alone.
    rim = reference & (outside <= 3 * radius) & (bright > 1.0) & (bright < 40)
    rim &= (np.std(delta, axis=2) < 9) & (np.max(patch, axis=2) < 248)
    _, segments = cv2.connectedComponents(rim.astype(np.uint8))
    adjacent = np.unique(segments[rim & (outside <= 1.5)])
    rim &= np.isin(segments, adjacent)
    if np.count_nonzero(rim & (outside <= radius) & (bright > 6.0)) >= radius * 2:
        weight = (1.0 - smoothstep(outside, 0.0, 3.0 * radius)) * np.clip((bright - 1.0) / 6.0, 0.0, 1.0)
        alpha = np.maximum(alpha, weight * (rim | inside))
    corrected = np.rint(np.clip(filled - alpha[..., None] * delta, 0, 255)).astype(np.uint8)
    return corrected, inside | np.any(corrected != filled, axis=2)


def _repair_dark_marks(
    image: RGBImage,
    skin: Mask,
    makeup: FloatMap,
    marks: Mask,
    height: int,
    strength: float,
) -> tuple[RGBImage, Mask, int]:
    """Use the same isolated marks as the keep path, with a local donor ring."""
    output, protection = image, marks
    count = 0
    radius = max(2, min(9, round(height * 0.0045)))
    pad = 4 * radius + 2
    contours, _ = cv2.findContours(marks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # Two touching marks or a strand joined to a dark point can become
        # one irregular component after dilation. Keep those intact.
        if max(w, h) > min(2 * min(w, h), height * 0.046) or x < pad or y < pad:
            continue
        if y + h + pad > skin.shape[0] or x + w + pad > skin.shape[1]:
            continue
        box = np.s_[y - pad : y + h + pad, x - pad : x + w + pad]
        mask = np.zeros_like(marks[box])
        cv2.drawContours(mask, [contour], -1, 255, -1, offset=(pad - x, pad - y))
        cv2.bitwise_and(mask, marks[box], dst=mask)
        selected = mask > 0
        valid = (skin[box] > 140) & (makeup[box] <= 0.5)
        if np.count_nonzero(selected) < w * h * 0.48 or not np.all(valid[selected]):
            continue
        # Reject surrounding hair, frame and makeup even if the dark core
        # itself is clear. Sample the original, never a previous repair.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        ring = (cv2.dilate(mask, kernel) != 0) & ~selected
        donors = ring & valid & (marks[box] == 0)
        if np.count_nonzero(donors) < max(12, 0.9 * np.count_nonzero(ring)):
            continue
        patch = image[box]
        colors = patch[donors].astype(np.float32)
        rows, cols = np.nonzero(donors)
        basis = np.column_stack((cols, rows, np.ones(rows.size)))
        plane = np.linalg.lstsq(basis, colors, rcond=None)[0]
        fitted = basis @ plane
        # A smooth light gradient across a cheek is a valid reference, a
        # high-contrast frame, hair or double edge is not.
        if np.ptp(fitted, axis=0).max() > 72.0:
            continue
        if np.mean(np.max(np.abs(colors - fitted), axis=1) < 20.0) < 0.90:
            continue
        yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
        base = plane[0] * xx[..., None] + plane[1] * yy[..., None] + plane[2]
        flat = np.rint(np.clip(patch - base + 128.0, 0, 255)).astype(np.uint8)
        reference = valid & (marks[box] == 0)
        flat[~reference & ~selected] = 128
        filled = texture_preserving_inpaint(flat, mask, radius, reference_mask=reference.astype(np.uint8) * 255)
        filled = np.rint(np.clip(filled + base - 128.0, 0, 255)).astype(np.uint8)
        filled, selected = _match_mark_lighting(patch, filled, mask, reference, radius)
        if output is image:
            output = image.copy()
            protection = marks.copy()
        protection[box][selected] = 255
        output[box][selected] = cv2.addWeighted(
            patch, 1.0 - strength, filled, strength, 0.0,
        )[selected]
        count += 1
    return output, protection, count


def repair_skin_spots(
    image: RGBImage,
    skin: Mask,
    makeup: FloatMap,
    blush: FloatMap,
    *,
    face_height: int,
    strength: float,
    preserve_marks: bool,
    mole_strength: float = 0.0,
) -> tuple[RGBImage, Mask | None, int]:
    """Reduce only local deviations. Retain pores, makeup hue and lighting slope."""
    mole_strength = float(np.clip(mole_strength, 0.0, 1.0))
    if face_height < 160 or (max(strength, mole_strength) <= 0 and not preserve_marks) or not np.any(skin):
        return image, None, 0
    spots, protection = _locate(image, skin, makeup, blush, face_height)
    result, repaired = image, 0
    if mole_strength > 0 and protection is not None:
        result, protection, repaired = _repair_dark_marks(
            image, skin, makeup, protection, face_height, mole_strength,
        )
        # Keep these locations out of subsequent acne, freckle and smoothing
        # passes so they cannot amplify a partial slider adjustment.
    elif not preserve_marks:
        protection = None
    if strength <= 0:
        return result, protection, repaired
    accepted: list[Spot] = []
    gain = strength * (2.0 - strength)
    for spot in spots:
        x, y, r = spot.x, spot.y, spot.radius
        if x < r or y < r or x + r >= skin.shape[1] or y + r >= skin.shape[0]:
            continue
        if any((s.x - x) ** 2 + (s.y - y) ** 2 < max(s.radius, r) ** 2 for s in accepted):
            continue
        box = np.s_[y - r : y + r + 1, x - r : x + r + 1]
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        distance = np.sqrt(xx * xx + yy * yy).astype(np.float32) / r
        valid = skin[box] > 8
        valid &= (blush[box] > 0.35) if spot.relief else (makeup[box] < 0.5)
        if protection is not None:
            valid &= protection[box] == 0
        ring = (distance >= 0.75) & (distance <= 1.0) & valid
        if np.count_nonzero(ring) < 0.6 * r * r or not valid[r, r]:
            continue
        original = image[box].astype(np.float32)
        low = cv2.GaussianBlur(original, (0, 0), max(0.55, r * 0.075))
        surround = low[ring]
        base = np.median(surround, axis=0)
        # Reject borders, hair and non-skin neighbours. Fit the remaining
        # ring so normal light falloff isn't turned into a flat patch.
        use = np.max(np.abs(surround - base), axis=1) < 16
        if np.mean(use) < 0.75:
            continue
        rows, cols = np.nonzero(ring)
        coords = np.column_stack((cols[use] - r, rows[use] - r, np.ones(use.sum())))
        plane = np.linalg.lstsq(coords, surround[use], rcond=None)[0].astype(np.float32)
        residual = low - (
            plane[0] * xx.astype(np.float32)[..., None]
            + plane[1] * yy.astype(np.float32)[..., None]
            + plane[2]
        )
        if spot.relief:
            residual = residual.mean(axis=2, keepdims=True)
        weight = np.clip((1.0 - distance) / 0.55, 0.0, 1.0)
        weight *= weight * (3.0 - 2.0 * weight)
        weight[~valid | (np.max(np.abs(residual), axis=2) > 32)] = 0.0
        if result is image:
            result = image.copy()
        # A bounded midrange boost leaves zero and full strength unchanged.
        confidence = 1.0 if spot.relief else spot.redness
        local_gain = gain * (1.0 + 0.3 * confidence * (1.0 - gain))
        corrected = original - residual * (local_gain * weight[..., None])
        result[box][weight > 0] = np.clip(np.rint(corrected[weight > 0]), 0, 255).astype(np.uint8)
        accepted.append(spot)
    return result, protection, repaired + len(accepted)
