"""Local luminance and chroma layers for texture-preserving skin corrections."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.ai_runtime.cache import cached_preview_filter, compute_array_sha256
from portrait_craft.core.edit_settings import BrushStroke
from portrait_craft.core.precision import FloatRGB
from portrait_craft.retouch.brush import render_protect_mask
from portrait_craft.retouch.clothing import ClothingSegmenter
from portrait_craft.retouch.face import AnalyzedFace, Mask, RGBImage
from portrait_craft.retouch.pose import BodyAnalyzer, associate_bodies_to_faces
from portrait_craft.retouch.tonal_math import smoothstep

FloatMask = NDArray[np.float32]
NeutralGrayCache = OrderedDict[tuple[str, str, str | None], FloatMask]


def _bounded_size(shape: tuple[int, ...], max_edge: int) -> tuple[int, int]:
    height, width = shape[:2]
    scale = min(1.0, max_edge / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def _skin_mean(values: FloatMask, weights: FloatMask, sigma: float) -> FloatMask:
    total = cv2.GaussianBlur(weights, (0, 0), sigma)
    weighted = cv2.GaussianBlur(values * weights, (0, 0), sigma)
    return weighted / np.maximum(total, 1e-5)


def _without_directional_light(luma: FloatMask, weights: FloatMask) -> FloatMask:
    """Remove the fitted lighting slope before estimating local corrections."""
    height, width = luma.shape
    stride = max(1, max(height, width) // 64)
    sampled_luma = luma[::stride, ::stride]
    sampled_weights = weights[::stride, ::stride]
    y, x = np.nonzero((sampled_weights > 0.5) & (sampled_luma > 0.06) & (sampled_luma < 0.96))
    if x.size < 12:
        return luma
    columns = np.linspace(-0.5, 0.5, width, dtype=np.float32)
    rows = np.linspace(-0.5, 0.5, height, dtype=np.float32)
    positions = np.column_stack((columns[x * stride], rows[y * stride], np.ones(x.size, dtype=np.float32)))
    sample_weight = np.sqrt(sampled_weights[y, x])
    coefficients, _, rank, _ = np.linalg.lstsq(
        positions * sample_weight[:, None], sampled_luma[y, x] * sample_weight, rcond=None,
    )
    if rank < 3:
        return luma
    return luma - coefficients[0] * columns[None, :] - coefficients[1] * rows[:, None]


def estimate_face_mesh_normals(
    local_landmarks: NDArray[np.float32],
    landmarks_z: NDArray[np.float32] | None,
    shape: tuple[int, int],
) -> NDArray[np.float32] | None:
    """Reconstruct a smooth camera-space 3D facial bone normal map `(H, W, 3)` (+Z facing camera) from 478-pt 3D FaceMesh."""
    h, w = shape[:2]
    if (
        landmarks_z is None
        or h < 16
        or w < 16
        or local_landmarks.ndim != 2
        or local_landmarks.shape[0] < 32
        or landmarks_z.shape[0] != local_landmarks.shape[0]
    ):
        return None
    gw, gh = _bounded_size((h, w), 96)
    if gw < 8 or gh < 8:
        return None
    sx = float(gw) / float(w)
    sy = float(gh) / float(h)
    xs = np.clip(np.rint(local_landmarks[:, 0] * sx).astype(np.int32), 0, gw - 1)
    ys = np.clip(np.rint(local_landmarks[:, 1] * sy).astype(np.int32), 0, gh - 1)
    # MediaPipe landmarks_z < 0 is closer to camera (nose tip ~ -0.10, cheeks ~ 0.0)
    elev_pts = (-landmarks_z.astype(np.float32)) * float(max(gw, gh)) * 0.85

    val_grid = np.zeros((gh, gw), dtype=np.float32)
    w_grid = np.zeros((gh, gw), dtype=np.float32)
    np.add.at(val_grid, (ys, xs), elev_pts)
    np.add.at(w_grid, (ys, xs), 1.0)

    sigma = max(2.4, float(min(gw, gh)) * 0.075)
    elev = _skin_mean(val_grid, w_grid, sigma)
    gx = cv2.Sobel(elev, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(elev, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    raw_n = np.stack((-gx, -gy, np.ones_like(elev)), axis=-1)
    norm_len = np.sqrt(np.sum(raw_n * raw_n, axis=-1, keepdims=True))
    unit_n = (raw_n / np.maximum(norm_len, 1e-5)).astype(np.float32)
    if (gh, gw) != (h, w):
        unit_n = cv2.resize(unit_n, (w, h), interpolation=cv2.INTER_LINEAR)
        u_len = np.sqrt(np.sum(unit_n * unit_n, axis=-1, keepdims=True))
        unit_n = (unit_n / np.maximum(u_len, 1e-5)).astype(np.float32)
    return unit_n


def _local_unevenness(
    neighborhood: FloatMask, difference: FloatMask, weights: FloatMask,
) -> FloatMask:
    """Separate compact patches from broad shading and long ridges in detrended skin."""
    # The input already has a 1.3%-of-face low pass. A small grid is enough
    # to measure direction and extent without another native-resolution pyramid.
    size = _bounded_size(neighborhood.shape, 256)
    local = cv2.resize(neighborhood, size, interpolation=cv2.INTER_AREA)
    valid = cv2.resize(weights, size, interpolation=cv2.INTER_AREA)
    wide = cv2.resize(difference, size, interpolation=cv2.INTER_AREA)
    radius = max(1.1, min(size) * 0.034)
    near = _skin_mean(local, valid, radius) - local
    # A compact blemish is visible against both rings. Curved cheek lighting
    # produces little change on the inner ring, even if the outer one is bright.
    agreement = near * wide / (wide * wide + np.float32(0.008**2))
    compact = smoothstep(agreement, 0.16, 0.44) * smoothstep(np.abs(near), 0.004, 0.021)

    # A narrow nose highlight or orbital shadow has a dominant gradient
    # direction. The normalized determinant of its structure tensor is small.
    gx = cv2.Sobel(local, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(local, cv2.CV_32F, 0, 1, scale=0.125)
    xx = cv2.GaussianBlur(gx * gx * valid, (0, 0), radius)
    yy = cv2.GaussianBlur(gy * gy * valid, (0, 0), radius)
    xy = cv2.GaussianBlur(gx * gy * valid, (0, 0), radius)
    isotropy = 4.0 * (xx * yy - xy * xy) / ((xx + yy) ** 2 + 1e-14)
    # A dark patch with a flat center can fill the inner ring. In that
    # case rely on strong surrounding edges, still gated by their isotropy.
    edge_energy = np.sqrt(xx + yy) * radius
    compact = np.maximum(compact, smoothstep(wide, 0.05, 0.10) * smoothstep(edge_energy, 0.02, 0.046))
    weight = 0.16 + 0.84 * compact * (0.15 + 0.85 * smoothstep(isotropy, 0.15, 0.75))
    weight = cv2.GaussianBlur(weight, (0, 0), max(0.7, radius * 0.44))
    return cv2.resize(weight, (weights.shape[1], weights.shape[0]), interpolation=cv2.INTER_LINEAR)


def neutral_gray_layer(
    rgb: FloatRGB,
    skin: Mask,
    *,
    normals: NDArray[np.float32] | None = None,
    layer_cache: NeutralGrayCache | None = None,
) -> FloatMask:
    """Estimate a native-scale 3D-bone-aware neutral-gray Soft-Light layer via Megvii NAFNet (`pc_nafnet_face_sculpt_v1`)."""
    size = _bounded_size(rgb.shape, 1024)
    if size == (rgb.shape[1], rgb.shape[0]):
        reduced = rgb
        weights = skin.astype(np.float32) / 255.0
        norm_small = normals
    else:
        reduced = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        weights = cv2.resize(skin.astype(np.float32) / 255.0, size, interpolation=cv2.INTER_AREA)
        norm_small = (
            cv2.resize(normals, size, interpolation=cv2.INTER_LINEAR)
            if normals is not None and normals.shape[:2] == rgb.shape[:2]
            else None
        )
    if layer_cache is None:
        return _estimate_gray_layer(reduced, weights, norm_small)

    # Native ROIs can show different parts of the same face. Reuse the layer
    # only for identical inputs, before blending at native scale and strength.
    key = (
        compute_array_sha256(reduced),
        compute_array_sha256(weights),
        compute_array_sha256(norm_small) if norm_small is not None else None,
    )
    if key in layer_cache:
        layer_cache.move_to_end(key)
        return layer_cache[key]
    layer = _estimate_gray_layer(reduced, weights, norm_small)
    layer_cache[key] = layer
    # Four float32 layers at most 1024 x 1024 each, per native image.
    while len(layer_cache) > 4:
        layer_cache.popitem(last=False)
    return layer


def _estimate_gray_layer(
    reduced: FloatRGB,
    weights: FloatMask,
    norm_small: NDArray[np.float32] | None,
) -> FloatMask:
    luma_raw = cv2.cvtColor(reduced, cv2.COLOR_RGB2GRAY)
    sample_weights = smoothstep(weights, 0.35, 0.85)
    if float(sample_weights.max()) < 0.05:
        sample_weights = weights
    luma = _without_directional_light(luma_raw, sample_weights)
    side = min(reduced.shape[:2])
    neighborhood = _skin_mean(luma, sample_weights, max(1.0, side * 0.013))
    broader_mid = _skin_mean(luma, sample_weights, max(2.2, side * 0.068))
    broader_macro = _skin_mean(luma, sample_weights, max(4.0, side * 0.145))
    broader = 0.62 * broader_mid + 0.38 * broader_macro
    difference = broader - neighborhood
    pos_guard = 1.0 - smoothstep(difference, 0.11, 0.24)
    neg_guard = 1.0 - smoothstep(-difference, 0.06, 0.16)
    shift = np.where(
        difference >= 0.0,
        np.clip(difference * 1.65, 0.0, 0.115) * pos_guard,
        np.clip(difference * 1.30, -0.075, 0.0) * neg_guard,
    )
    unevenness = _local_unevenness(neighborhood, difference, sample_weights)

    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    # Detrend global linear side-light slope before NAFNet inference so studio key/rim gradients stay untouched
    detrended_rgb = np.clip(reduced + (luma - luma_raw)[..., None], 0.0, 1.0).astype(np.float32)
    nn_sculpt = get_builtin_micro_suite().predict_nafnet_face_sculpt(detrended_rgb, weights, norm_small)
    if nn_sculpt is not None:
        nn_ng, _ = nn_sculpt
        # Use the same spatial safeguards for learned and analytical corrections.
        planar_gate = smoothstep(np.abs(difference), 0.0020, 0.0120)
        nn_shift = (nn_ng - 0.5) * sample_weights
        fused = 0.82 * shift + 0.48 * nn_shift
        # A learned contour shadow can cancel the recovery of a compact
        # dark patch. Trust the measured lift where both rings agree and
        # the edges are round. Leave ridges and broad side light alone.
        confidence = smoothstep(unevenness, 0.4, 1.0) * smoothstep(difference, 0.012, 0.05)
        shift = (fused + confidence * np.maximum(shift - fused, 0.0)) * planar_gate
    return np.clip(0.5 + shift * unevenness, 0.36, 0.64).astype(np.float32)


# Only original pixels from the intersection of two face crops. The views
# share the source buffer and can be reused to build the PSD layer.
GrayReference = tuple[tuple[slice, slice, RGBImage], ...]


def gray_reference_for_face(
    source: RGBImage, boxes: list[tuple[int, int, int, int]], index: int,
) -> GrayReference:
    x0, y0, x1, y1 = boxes[index]
    margins = []
    for i, (left, top, right, bottom) in enumerate(boxes):
        if i == index:
            continue
        x, y = max(x0, left), max(y0, top)
        end_x, end_y = min(x1, right), min(y1, bottom)
        if x < end_x and y < end_y:
            margins.append((slice(y - y0, end_y - y0), slice(x - x0, end_x - x0), source[y:end_y, x:end_x]))
    return tuple(margins)


def _gray_input(rgb: FloatRGB, skin: Mask, reference: GrayReference) -> FloatRGB:
    # The learned layer reads outside the skin mask. Use the untouched scene
    # there so a neighbour's retouch cannot influence the current subject.
    if not reference:
        return rgb
    sample = rgb.copy()
    for rows, cols, original in reference:
        outside = (skin[rows, cols] == 0)[..., None]
        np.divide(original, np.float32(255.0), out=sample[rows, cols], where=outside)
    return sample


def apply_neutral_gray(
    rgb: FloatRGB,
    skin: Mask,
    strength: float,
    *,
    reference: GrayReference = (),
    normals: NDArray[np.float32] | None = None,
    layer_cache: NeutralGrayCache | None = None,
) -> FloatRGB:
    """Apply soft light to native-resolution luma, keeping source chroma and fine detail."""
    if strength <= 0 or min(skin.shape) < 16 or not np.any(skin > 127):
        return rgb
    sample = _gray_input(rgb, skin, reference)
    if layer_cache is None:
        layer = cached_preview_filter(neutral_gray_layer, sample, skin, normals=normals)
    else:
        layer = neutral_gray_layer(sample, skin, normals=normals, layer_cache=layer_cache)
    layer = cv2.resize(layer, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # W3C Compositing and Blending, soft-light mode. Use its luma change as a
    # common RGB offset so the gray layer does not change the subject's hue.
    dodge = np.where(luma <= 0.25, ((16.0 * luma - 12.0) * luma + 4.0) * luma, np.sqrt(luma))
    signed = 2.0 * (layer - 0.5)
    response = np.where(signed >= 0.0, dodge - luma, luma * (1.0 - luma))
    fade = smoothstep(skin.astype(np.float32) / 255.0, 0.08, 0.88)
    delta = signed * response * fade * strength
    delta = np.clip(delta, -rgb.min(axis=2), 1.0 - rgb.max(axis=2))
    return rgb + delta[..., None]


def render_neutral_gray_psd_canvas(
    rgb: FloatRGB,
    skin_crops: Sequence[
        tuple[tuple[int, int, int, int], Mask, float]
        | tuple[tuple[int, int, int, int], Mask, float, NDArray[np.float32] | None]
        | tuple[tuple[int, int, int, int], Mask, float, NDArray[np.float32] | None, GrayReference]
    ],
) -> RGBImage | None:
    """Render a 50%-gray Soft Light PSD canvas encoding all active neutral-gray face corrections."""
    if not skin_crops:
        return None
    canvas = np.full(rgb.shape[:2], 0.5, dtype=np.float32)
    applied = False
    for item in skin_crops:
        (left, top, right, bottom), mask, strength = item[:3]
        crop_normals = item[3] if len(item) >= 4 else None
        reference = item[4] if len(item) == 5 else ()
        if strength <= 0 or min(mask.shape) < 16 or not np.any(mask > 127):
            continue
        crop = _gray_input(rgb[top:bottom, left:right], mask, reference)
        layer = neutral_gray_layer(crop, mask, normals=crop_normals)
        del crop
        layer = cv2.resize(layer, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
        fade = smoothstep(mask.astype(np.float32) / 255.0, 0.08, 0.88)
        canvas[top:bottom, left:right] += (layer - 0.5) * fade * strength
        applied = True
    if not applied:
        return None
    np.clip(canvas, 0.0, 1.0, out=canvas)
    canvas *= 255.0
    np.rint(canvas, out=canvas)
    gray = np.empty(rgb.shape, dtype=np.uint8)
    gray[:] = canvas[..., None]
    return gray


def _face_tone_reference(channels: FloatRGB, mask: Mask) -> NDArray[np.float32] | None:
    light = channels[:, :, 0]
    usable = (mask > 210) & (light > 0.08) & (light < 0.94)
    if np.count_nonzero(usable) < 24:
        return None
    return np.median(channels[usable], axis=0)


def _body_tone_shift(
    channels: FloatRGB,
    weight: FloatMask,
    reference: NDArray[np.float32],
    strength: float,
    *,
    trusted_neck_weight: FloatMask | None = None,
) -> NDArray[np.float32]:
    # Align broad body/neck luma and chroma smoothly toward the face's post-whitening target while
    # preserving local freckles, limb shading, and micro-pore skin texture.
    sigma = max(2.0, min(weight.shape) * 0.045)
    luma = _skin_mean(channels[:, :, 0], weight, sigma)
    red = _skin_mean(channels[:, :, 1], weight, sigma)
    blue = _skin_mean(channels[:, :, 2], weight, sigma)
    drift_chroma = reference[1:] - np.stack((red, blue), axis=2)
    distance = np.linalg.norm(drift_chroma, axis=2)
    body_guard = 1.0 - smoothstep(distance, 0.11, 0.22)
    if trusted_neck_weight is not None:
        neck_guard = 1.0 - smoothstep(distance, 0.16, 0.28)
        neck_mix = np.clip(trusted_neck_weight, 0.0, 1.0)
        color_guard = body_guard * (1.0 - neck_mix) + neck_guard * neck_mix
    else:
        color_guard = body_guard
    gain = weight * color_guard * strength * np.minimum(1.0, 0.068 / np.maximum(distance, 1e-6))
    chroma_shift = drift_chroma * gain[..., None]

    drift_luma = reference[0] - luma
    has_luma_gap = smoothstep(np.abs(drift_luma), 0.018, 0.045)
    headroom_guard = (1.0 - smoothstep(channels[:, :, 0], 0.78, 0.93)) * smoothstep(channels[:, :, 0], 0.10, 0.24)
    luma_shift = (
        np.clip(drift_luma, -0.045, 0.135)
        * weight
        * color_guard
        * strength
        * 0.72
        * headroom_guard
        * has_luma_gap
    )
    return np.concatenate((luma_shift[..., None], chroma_shift), axis=2)


def _add_tone_in_place(rgb: FloatRGB, ycrcb_delta: NDArray[np.float32]) -> None:
    # The body can occupy most of a full-resolution portrait. Keep the
    # gamut and channel temporaries local to a strip, even for strided ROIs.
    rows = max(1, min(160, 256 * 1024 // max(1, rgb.shape[1])))
    for top in range(0, rgb.shape[0], rows):
        _add_tone_strip(rgb[top:top + rows], ycrcb_delta[top:top + rows])


def _add_tone_strip(rgb: FloatRGB, ycrcb_delta: NDArray[np.float32]) -> None:
    luma_delta = ycrcb_delta[:, :, 0]
    cr_part = 1.403 * ycrcb_delta[:, :, 1]
    cb_part = 1.773 * ycrcb_delta[:, :, 2]
    red = luma_delta + cr_part
    blue = luma_delta + cb_part
    green = luma_delta - (0.299 * cr_part + 0.114 * cb_part) / 0.587
    delta = np.stack((red, green, blue), axis=2)
    headroom = np.where(delta >= 0, 1.0 - rgb, rgb)
    magnitude = np.abs(delta)
    limit = np.divide(headroom, magnitude, out=np.ones_like(delta), where=magnitude > 1e-7)
    rgb += delta * np.minimum(1.0, limit.min(axis=2, keepdims=True))


def _scale_poses(
    poses: list,
    to_small: np.ndarray,
    width: int,
    height: int,
) -> list:
    """Scale native-resolution cached poses to the 1024-pixel skin-analysis grid without mutating cache."""
    from portrait_craft.retouch.pose import BodyPose

    sx, sy = float(to_small[0]), float(to_small[1])
    scaled: list[BodyPose] = []
    for pose in poses:
        seg = pose.segmentation
        if seg is not None and seg.shape[:2] != (height, width):
            seg = cv2.resize(seg, (width, height), interpolation=cv2.INTER_AREA)
        if sx == 1.0 and sy == 1.0:
            scaled.append(
                pose
                if seg is pose.segmentation
                else BodyPose(landmarks=pose.landmarks, segmentation=seg, bounds=pose.bounds)
            )
            continue
        landmarks = pose.landmarks.copy()
        landmarks[:, 0] *= sx
        landmarks[:, 1] *= sy
        px0, py0, px1, py1 = pose.bounds
        bounds = (
            max(0, min(width, round(px0 * sx))),
            max(0, min(height, round(py0 * sy))),
            max(0, min(width, round(px1 * sx))),
            max(0, min(height, round(py1 * sy))),
        )
        scaled.append(BodyPose(landmarks=landmarks, segmentation=seg, bounds=bounds))
    return scaled


def match_body_skin_tones(
    rgb: FloatRGB,
    source: RGBImage,
    faces: list[AnalyzedFace],
    strengths: list[float],
    body_analyzer: BodyAnalyzer,
    segmenter: ClothingSegmenter,
    *,
    roi_bounds: tuple[int, int, int, int] | None = None,
    poses_override: list | None = None,
    body_skin_override: FloatMask | None = None,
    neck_mask_override: FloatMask | None = None,
    per_face_neck_masks: dict[int, tuple[tuple[int, int, int, int], FloatMask]] | None = None,
    protect_strokes: list[BrushStroke] | None = None,
) -> int:
    """Match exposed body & neck skin to the associated person's face, at native pixel precision."""
    full_h, full_w = source.shape[:2]
    width, height = _bounded_size(source.shape, 1024)
    to_small = np.array([width / full_w, height / full_h], dtype=np.float32)
    if poses_override is not None:
        poses = _scale_poses(poses_override, to_small, width, height)
    else:
        thumbnail = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
        poses = sorted(body_analyzer.analyze(thumbnail), key=lambda pose: pose.center_x)

    scaled_faces = []
    for face in faces:
        x0, y0, x1, y1 = face.bounds
        scaled_faces.append(AnalyzedFace(
            landmarks=face.landmarks * to_small,
            skin_mask=cv2.resize(face.skin_mask, (width, height), interpolation=cv2.INTER_AREA),
            bounds=(
                round(x0 * to_small[0]), round(y0 * to_small[1]),
                round(x1 * to_small[0]), round(y1 * to_small[1]),
            ),
        ))

    # Project per-face SegFormer neck probabilities onto the 1024 analysis grid so tightly grouped
    # subjects retain 100% dedicated neck ownership without colliding Pose mattes zeroing them out.
    small_necks: dict[int, FloatMask] = {}
    if per_face_neck_masks:
        for f_idx, (pbox, neck_crop) in per_face_neck_masks.items():
            if not (0 <= f_idx < len(scaled_faces)) or neck_crop.size == 0:
                continue
            px0, py0, px1, py1 = pbox
            sx0 = max(0, min(width, round(px0 * to_small[0])))
            sy0 = max(0, min(height, round(py0 * to_small[1])))
            sx1 = max(0, min(width, round(px1 * to_small[0])))
            sy1 = max(0, min(height, round(py1 * to_small[1])))
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            canvas = np.zeros((height, width), dtype=np.float32)
            canvas[sy0:sy1, sx0:sx1] = cv2.resize(
                np.clip(neck_crop, 0.0, 1.0).astype(np.float32),
                (sx1 - sx0, sy1 - sy0),
                interpolation=cv2.INTER_LINEAR,
            )
            if float(canvas.max()) >= 0.20:
                small_necks[f_idx] = canvas

    associations = associate_bodies_to_faces(poses, scaled_faces) if poses else {}
    face_to_pose: dict[int, int] = {face_idx: pose_idx for pose_idx, face_idx in associations.items()}
    candidate_face_indices = sorted(
        {
            *(f_idx for f_idx in face_to_pose if strengths[f_idx] > 0),
            *(f_idx for f_idx in small_necks if strengths[f_idx] > 0),
        }
    )
    if not candidate_face_indices:
        return 0

    if body_skin_override is not None:
        semantic = body_skin_override
    else:
        thumbnail = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
        semantic = segmenter.matte(thumbnail, include_body_skin=True).body_skin
    if neck_mask_override is not None:
        neck_small = (
            neck_mask_override
            if neck_mask_override.shape[:2] == (height, width)
            else cv2.resize(neck_mask_override, (width, height), interpolation=cv2.INTER_LINEAR)
        )
        semantic = np.clip(neck_small, 0.0, 1.0) if semantic is None else np.maximum(semantic, np.clip(neck_small, 0.0, 1.0))
    if (semantic is None or not np.any(semantic >= 0.3)) and not small_necks:
        return 0

    if roi_bounds is None:
        channels = cv2.cvtColor(
            cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2YCrCb,
        )
    else:
        # Estimate face references directly from native cleaned source (faces already post-whitening).
        normalized = np.empty(source.shape, dtype=np.float32)
        np.divide(source, np.float32(255.0), out=normalized)
        channels = cv2.cvtColor(
            cv2.resize(normalized, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2YCrCb,
        )
        del normalized
    face_mask = np.maximum.reduce([face.skin_mask for face in scaled_faces])
    non_face = 1.0 - face_mask.astype(np.float32) / 255.0
    body_skin = (semantic * non_face) if semantic is not None else np.zeros((height, width), dtype=np.float32)
    rx0, ry0, rx1, ry1 = roi_bounds if roi_bounds is not None else (0, 0, full_w, full_h)
    completed = 0
    for face_index in candidate_face_indices:
        strength = strengths[face_index]
        if strength <= 0:
            continue
        reference = _face_tone_reference(channels, scaled_faces[face_index].skin_mask)
        if reference is None:
            continue

        body_weight = np.zeros((height, width), dtype=np.float32)
        pose_idx = face_to_pose.get(face_index)
        if pose_idx is not None and poses[pose_idx].segmentation is not None:
            matte = poses[pose_idx].segmentation
            assert matte is not None
            body_weight = body_skin * smoothstep(matte, 0.50, 0.88)
            for other, pose in enumerate(poses):
                if other != pose_idx and pose.segmentation is not None:
                    body_weight *= smoothstep(matte - pose.segmentation, 0.10, 0.38)

        neck_weight = np.zeros((height, width), dtype=np.float32)
        own_neck = small_necks.get(face_index)
        if own_neck is not None:
            # Resolve any direct neck-to-neck overlap smoothly against other subjects' necks only,
            # never letting overlapping coarse body poses zero out this face's own SegFormer neck.
            neck_weight = own_neck * non_face
            for other_face_idx, other_neck in small_necks.items():
                if other_face_idx != face_index:
                    neck_weight *= smoothstep(own_neck - other_neck, -0.08, 0.25)

        weight = np.maximum(body_weight, neck_weight)
        x, y, w, h = cv2.boundingRect((weight > 0.005).astype(np.uint8))
        if min(w, h) < 4:
            continue
        selection = np.s_[y:y + h, x:x + w]
        trusted_neck = neck_weight[selection] if own_neck is not None else None
        shift = _body_tone_shift(
            channels[selection],
            weight[selection],
            reference,
            strength,
            trusted_neck_weight=trusted_neck,
        )
        left, top = np.floor(np.array([x, y]) / to_small).astype(int)
        right, bottom = np.ceil(np.array([x + w, y + h]) / to_small).astype(int)
        right, bottom = min(right, full_w), min(bottom, full_h)
        ix0, iy0 = max(left, rx0), max(top, ry0)
        ix1, iy1 = min(right, rx1), min(bottom, ry1)
        if ix1 <= ix0 or iy1 <= iy0:
            completed += 1
            continue
        size = (right - left, bottom - top)
        hard_skin = cv2.resize(
            (weight[selection] > 0.005).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST,
        )
        native_shift = cv2.resize(shift, size, interpolation=cv2.INTER_LINEAR)
        native_shift *= hard_skin[..., None]
        crop_shift = native_shift[iy0 - top:iy1 - top, ix0 - left:ix1 - left]
        if protect_strokes:
            protect = render_protect_mask(protect_strokes, (full_w, full_h), crop_shift.shape[:2], (ix0, iy0))
            crop_shift *= (1.0 - protect[..., None])
        _add_tone_in_place(rgb[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0], crop_shift)
        completed += 1
    return completed
