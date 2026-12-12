"""v4.2 High-fidelity restoration: adaptive tiled denoise/deblur + CodeFormer on-demand face rescue."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.edit_settings import BrushStroke, RestoreSettings
from portrait_craft.retouch.brush import render_protect_mask
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.liquify import DisplacementPatch, warp_mask_by_displacement
from portrait_craft.retouch.tonal_math import lab_to_rgb_float, rgb_to_lab_float

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps, HeavyAIVisionSuite

FloatRGB = NDArray[np.float32]

# Standard 5-point FFHQ / CodeFormer alignment target template in 512x512 coordinates:
# [left_eye, right_eye, nose_tip, left_mouth_corner, right_mouth_corner]
_FFHQ_5PT_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

# MediaPipe FaceMesh 468/478 landmark indices for 5-point canonical alignment
# Note: in image coordinates, viewer-left eye is person's right eye (indices 33, 133, 159, 145)
_MP_VIEWER_LEFT_EYE = (33, 133, 159, 145)
_MP_VIEWER_RIGHT_EYE = (362, 263, 386, 374)
_MP_NOSE_TIP = 1
_MP_VIEWER_LEFT_MOUTH = 61
_MP_VIEWER_RIGHT_MOUTH = 291


def restore_is_active(settings: RestoreSettings) -> bool:
    return settings.mode != "off" and settings.strength > 1e-3


def face_restore_is_active(settings: RestoreSettings) -> bool:
    return settings.face_restore_enabled and settings.face_restore_strength > 1e-3


def _fallback_denoise_deblur(
    arr: FloatRGB,
    mode: str,
    strength: float,
) -> FloatRGB:
    """Engineering-grade edge-preserving guided denoise / mild deblur when ONNX is absent (T0)."""
    lab = rgb_to_lab_float(arr)
    l_chan = lab[:, :, 0]
    a_chan = lab[:, :, 1]
    b_chan = lab[:, :, 2]
    h, w = l_chan.shape[:2]
    scale = max(1.0, min(h, w) / 1200.0)

    if mode == "deblur":
        # Mild multi-scale deblur with resolution-adaptive kernels & ringing clamp
        sigma_fine = min(3.4, 1.15 * (scale ** 0.72))
        sigma_mid = min(7.2, 2.4 * (scale ** 0.72))
        blur_fine = cv2.GaussianBlur(l_chan, (0, 0), sigma_fine, borderType=cv2.BORDER_REFLECT101)
        blur_mid = cv2.GaussianBlur(l_chan, (0, 0), sigma_mid, borderType=cv2.BORDER_REFLECT101)
        detail_fine = np.clip(l_chan - blur_fine, -10.0, 10.0)
        detail_mid = np.clip(blur_fine - blur_mid, -8.0, 8.0)
        # Suppress amplifying tiny sensor noise below threshold
        gate = np.clip((np.abs(detail_fine) - 0.55) / 1.8, 0.0, 1.0)
        l_out = np.clip(l_chan + (detail_fine * 0.95 + detail_mid * 0.45) * gate * (0.45 + 0.55 * strength), 0.0, 100.0)
        lab[:, :, 0] = l_out
        return lab_to_rgb_float(lab)

    # High-ISO color + luminance guided/bilateral denoise (scale-adaptive across preview vs 4K/6K export)
    bi_d = min(13, max(7, int(round(7.0 * (scale ** 0.5))) | 1))
    bi_sigma_chroma = min(16.0, 6.0 * (scale ** 0.65))
    bi_sigma_luma = min(8.5, 3.0 * (scale ** 0.65))
    a_den = cv2.bilateralFilter(a_chan.astype(np.float32), bi_d, 14.0 + 16.0 * strength, bi_sigma_chroma)
    b_den = cv2.bilateralFilter(b_chan.astype(np.float32), bi_d, 14.0 + 16.0 * strength, bi_sigma_chroma)
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        l_norm = np.clip(l_chan / 100.0, 0.0, 1.0).astype(np.float32)
        eps = float((0.002 + 0.010 * strength) ** 2)
        guided_r = min(9, max(3, int(round(3.0 * (scale ** 0.65)))))
        l_guided = cv2.ximgproc.guidedFilter(l_norm, l_norm, radius=guided_r, eps=eps)
        l_den = np.clip(l_guided * 100.0, 0.0, 100.0)
    else:
        l_den = cv2.bilateralFilter(l_chan.astype(np.float32), bi_d, 4.5 + 7.5 * strength, bi_sigma_luma)

    lab[:, :, 0] = l_den
    lab[:, :, 1] = a_den
    lab[:, :, 2] = b_den
    return lab_to_rgb_float(lab)


def apply_ai_restore(
    rgb: FloatRGB | RGBImage,
    settings: RestoreSettings,
    *,
    vision_suite: HeavyAIVisionSuite | None = None,
    source_sha256: str | None = None,
) -> tuple[FloatRGB | RGBImage, str]:
    """Apply tiled AI denoise/deblur (with T0 guided fallback) and micro-texture preservation."""
    if not restore_is_active(settings):
        return rgb, "off"

    floating = rgb.dtype == np.float32
    arr = np.clip(rgb, 0.0, 1.0).astype(np.float32) if floating else (rgb.astype(np.float32) / 255.0)
    strength = float(np.clip(settings.strength / 100.0, 0.0, 1.0))
    detail_preserve = float(np.clip(settings.detail_preserve / 100.0, 0.0, 1.0))

    backend_used = "v3-guided-denoise" if settings.mode == "denoise" else "v3-mild-deblur"
    restored: FloatRGB | None = None
    if vision_suite is not None:
        ai_res = vision_suite.restore_image_tiled(
            arr,
            mode=settings.mode,
            # Preserve source detail with SCUNet / NAFNet. Never run full-frame diffusion.
            local_onnx_only=True,
            source_sha256=source_sha256,
        )
        if ai_res is not None:
            restored, model_id, tile_sz = ai_res
            backend_used = f"{model_id}@tile{tile_sz}"

    if restored is None:
        restored = _fallback_denoise_deblur(arr, settings.mode, strength)

    # Preserve delicate skin micro-grain / hair strands when denoising so skin never looks waxy
    if settings.mode == "denoise" and detail_preserve > 1e-3:
        orig_luma = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]).astype(np.float32)
        rest_luma = (0.2126 * restored[:, :, 0] + 0.7152 * restored[:, :, 1] + 0.0722 * restored[:, :, 2]).astype(np.float32)
        hf_scale = max(1.0, min(arr.shape[0], arr.shape[1]) / 1200.0)
        hf_sigma = min(3.2, 1.1 * (hf_scale ** 0.72))
        hf_orig = orig_luma - cv2.GaussianBlur(orig_luma, (0, 0), hf_sigma, borderType=cv2.BORDER_REFLECT101)
        hf_rest = rest_luma - cv2.GaussianBlur(rest_luma, (0, 0), hf_sigma, borderType=cv2.BORDER_REFLECT101)
        # Soft-clamp residual so extreme high-ISO impulse spikes aren't reinjected
        delta_hf = np.clip(hf_orig - hf_rest, -0.045, 0.045)
        reinject = delta_hf * (detail_preserve * 0.42)
        restored = np.clip(restored + reinject[:, :, None], 0.0, 1.0).astype(np.float32)

    mixed = np.clip(arr * (1.0 - strength) + restored * strength, 0.0, 1.0).astype(np.float32)
    if floating:
        return np.ascontiguousarray(mixed, dtype=np.float32), backend_used
    return np.rint(mixed * 255.0).astype(np.uint8), backend_used


def extract_five_point_landmarks(face: AnalyzedFace) -> NDArray[np.float32]:
    """Extract canonical 5-point facial landmarks (viewer-left/right eyes, nose, mouth corners)."""
    pts = face.landmarks
    if pts.shape[0] > max(_MP_VIEWER_RIGHT_EYE + (_MP_VIEWER_RIGHT_MOUTH,)):
        left_eye = np.mean(pts[list(_MP_VIEWER_LEFT_EYE)], axis=0)
        right_eye = np.mean(pts[list(_MP_VIEWER_RIGHT_EYE)], axis=0)
        nose = pts[_MP_NOSE_TIP]
        left_mouth = pts[_MP_VIEWER_LEFT_MOUTH]
        right_mouth = pts[_MP_VIEWER_RIGHT_MOUTH]
        five = np.stack([left_eye, right_eye, nose, left_mouth, right_mouth], axis=0).astype(np.float32)
        # Ensure viewer-left eye is left of viewer-right eye
        if five[0, 0] > five[1, 0]:
            five[[0, 1]] = five[[1, 0]]
        if five[3, 0] > five[4, 0]:
            five[[3, 4]] = five[[4, 3]]
        return five

    # Geometric fallback from bounding box if custom synthetic analyzer has fewer points
    x0, y0, x1, y1 = face.bounds
    fw = max(1.0, float(x1 - x0))
    fh = max(1.0, float(y1 - y0))
    return np.array(
        [
            [x0 + fw * 0.34, y0 + fh * 0.38],
            [x0 + fw * 0.66, y0 + fh * 0.38],
            [x0 + fw * 0.50, y0 + fh * 0.56],
            [x0 + fw * 0.36, y0 + fh * 0.74],
            [x0 + fw * 0.64, y0 + fh * 0.74],
        ],
        dtype=np.float32,
    )


def _feathered_face_ellipse_mask(size: int = 512) -> NDArray[np.float32]:
    """Soft inner elliptical mask in 512x512 aligned space so pasted faces never show box seams."""
    mask = np.zeros((size, size), dtype=np.float32)
    center = (size // 2, int(round(size * 0.52)))
    axes = (int(round(size * 0.37)), int(round(size * 0.43)))
    cv2.ellipse(mask, center, axes, 0.0, 0.0, 360.0, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), size * 0.055, borderType=cv2.BORDER_CONSTANT)
    # Zero out outer 8px border strictly
    border = max(4, size // 64)
    mask[:border, :] = 0.0
    mask[-border:, :] = 0.0
    mask[:, :border] = 0.0
    mask[:, -border:] = 0.0
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def _match_lab_color_statistics(source_512: RGBImage, restored_512: RGBImage, mask_512: NDArray[np.float32]) -> RGBImage:
    """Align restored face Lab mean softly to source to prevent color cast or bright patch seams."""
    sel = mask_512 > 0.35
    if not np.any(sel):
        return restored_512
    src_lab = rgb_to_lab_float(source_512.astype(np.float32) / 255.0)
    dst_lab = rgb_to_lab_float(restored_512.astype(np.float32) / 255.0)
    out_lab = dst_lab.copy()
    for ch, damp in ((0, 0.75), (1, 0.85), (2, 0.85)):
        src_med = float(np.median(src_lab[:, :, ch][sel]))
        dst_med = float(np.median(dst_lab[:, :, ch][sel]))
        shift = float(np.clip((src_med - dst_med) * damp, -12.0, 12.0))
        out_lab[:, :, ch] = dst_lab[:, :, ch] + shift
    out_lab[:, :, 0] = np.clip(out_lab[:, :, 0], 0.0, 100.0)
    out_rgb = lab_to_rgb_float(out_lab)
    return np.rint(np.clip(out_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _fallback_face_rescue_512(aligned_512: RGBImage, fidelity_w: float) -> RGBImage:
    """Built-in Apache-2.0 neural face clarity UNet (`pc_face_restore_unet_v1.onnx`) when heavy slot is absent."""
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    neural_out = get_builtin_micro_suite().predict_face_restore_512(
        aligned_512,
        fidelity_w=fidelity_w,
    )
    if neural_out is not None and neural_out.shape == aligned_512.shape:
        return neural_out

    arr = aligned_512.astype(np.float32) / 255.0
    lab = rgb_to_lab_float(arr)
    l_chan = lab[:, :, 0]
    smooth = cv2.GaussianBlur(l_chan, (0, 0), 1.4, borderType=cv2.BORDER_REFLECT101)
    detail = np.clip(l_chan - smooth, -9.0, 9.0)
    # Higher fidelity_w means gentler intervention
    gain = 0.55 + (1.0 - float(np.clip(fidelity_w, 0.65, 0.95))) * 1.4
    lab[:, :, 0] = np.clip(l_chan + detail * gain, 0.0, 100.0)
    out = lab_to_rgb_float(lab)
    return np.rint(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_face_restore(
    rgb: FloatRGB | RGBImage,
    settings: RestoreSettings,
    faces: Sequence[AnalyzedFace],
    *,
    vision_suite: HeavyAIVisionSuite | None = None,
    origin: tuple[int, int] = (0, 0),
    full_source_u8: RGBImage | None = None,
    parsed_by_face: dict[int, tuple[tuple[int, int, int, int], FaceParsingMaps]] | None = None,
    protect_strokes: list[BrushStroke] | None = None,
    displacement: DisplacementPatch | None = None,
) -> tuple[FloatRGB | RGBImage, str]:
    """On-demand CodeFormer face restoration with 5-point alignment, high-fidelity `w`, and ROI parity.

    When rendering a 1:1 ROI crop (`origin != (0, 0)`), pass `full_source_u8` so each overlapping
    face is aligned from the exact same full-frame pixels as full-res export, guaranteeing 0-seam
    parity between 100% ROI preview and final export.
    """
    if not face_restore_is_active(settings) or not faces:
        return rgb, "off"

    floating = rgb.dtype == np.float32
    work = np.clip(rgb, 0.0, 1.0).astype(np.float32) if floating else (rgb.astype(np.float32) / 255.0)
    h, w = work.shape[:2]
    ox, oy = origin
    roi_box = (ox, oy, ox + w, oy + h)

    source_canvas = (
        full_source_u8
        if full_source_u8 is not None
        else (np.rint(work * 255.0).astype(np.uint8) if floating else rgb)
    )
    canvas_h, canvas_w = source_canvas.shape[:2]
    protect = None
    if protect_strokes:
        if displacement is None:
            protect = render_protect_mask(protect_strokes, (canvas_w, canvas_h), (h, w), origin)
        else:
            full_mask = render_protect_mask(protect_strokes, (canvas_w, canvas_h), (canvas_h, canvas_w))
            protect = warp_mask_by_displacement(full_mask, displacement)[oy:oy + h, ox:ox + w]
    strength = float(np.clip(settings.face_restore_strength / 100.0, 0.0, 1.0))
    fidelity_w = float(np.clip(settings.face_restore_fidelity, 0.65, 0.95))
    ellipse_512 = _feathered_face_ellipse_mask(512)
    used_backend = "v3-unsharp-preserve"
    restored_any = False

    for face_index, face in enumerate(faces):
        fx0, fy0, fx1, fy1 = face.bounds
        fw = max(1, fx1 - fx0)
        fh = max(1, fy1 - fy0)
        # Expand face box generously to check overlap with current ROI
        pad = round(max(fw, fh) * 0.55)
        exp_box = (
            max(0, fx0 - pad),
            max(0, fy0 - pad),
            min(canvas_w, fx1 + pad),
            min(canvas_h, fy1 + pad),
        )
        if exp_box[0] >= roi_box[2] or exp_box[2] <= roi_box[0] or exp_box[1] >= roi_box[3] or exp_box[3] <= roi_box[1]:
            continue

        five_pts = extract_five_point_landmarks(face)
        # Map full-image coordinates -> 512x512 FFHQ aligned face
        affine_full_to_512, _ = cv2.estimateAffinePartial2D(
            five_pts, _FFHQ_5PT_512, method=cv2.LMEDS,
        )
        if affine_full_to_512 is None:
            continue

        aligned_512 = cv2.warpAffine(
            source_canvas,
            affine_full_to_512,
            (512, 512),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT101,
        )

        pred_512: RGBImage | None = None
        if vision_suite is not None:
            ai_face = vision_suite.restore_face_crop(aligned_512, fidelity_w=fidelity_w)
            if ai_face is not None:
                pred_512, model_id = ai_face
                used_backend = model_id

        if pred_512 is None:
            pred_512 = _fallback_face_rescue_512(aligned_512, fidelity_w)

        # Match Lab color statistics and enforce subtle identity fidelity anchor
        pred_512 = _match_lab_color_statistics(aligned_512, pred_512, ellipse_512)
        # Additional identity-preserving blend scaling gently with fidelity_w (0.65..0.95)
        identity_keep = float(np.clip((fidelity_w - 0.65) / 0.30 * 0.25, 0.0, 0.25))
        if identity_keep > 1e-3:
            pred_512 = np.rint(
                pred_512.astype(np.float32) * (1.0 - identity_keep)
                + aligned_512.astype(np.float32) * identity_keep
            ).astype(np.uint8)

        # Warp restored 512 face & feathered mask into ROI local coordinates `(x - ox, y - oy)`
        affine_roi_to_512 = affine_full_to_512.copy()
        affine_roi_to_512[:, 2] += affine_full_to_512[:, :2] @ np.array([ox, oy], dtype=np.float64)

        inv_affine = cv2.invertAffineTransform(affine_roi_to_512)
        warped_face = cv2.warpAffine(
            pred_512.astype(np.float32) / 255.0,
            inv_affine,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
        )
        warped_mask = cv2.warpAffine(
            ellipse_512,
            inv_affine,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

        # Occlusion-aware protection: shield rigid eyeglass frames and foreground hair/bangs
        # from CodeFormer re-synthesis using cached FaceParsing maps when available.
        if parsed_by_face is not None and face_index in parsed_by_face:
            (px0, py0, px1, py1), parsed_map = parsed_by_face[face_index]
            ix0, iy0 = max(px0, ox), max(py0, oy)
            ix1, iy1 = min(px1, ox + w), min(py1, oy + h)
            if ix1 > ix0 and iy1 > iy0:
                occ_crop = np.clip(
                    np.maximum(parsed_map.eyeglass_frame, parsed_map.hair * 0.92),
                    0.0,
                    1.0,
                ).astype(np.float32)
                if float(occ_crop.max()) > 0.05:
                    pad_r = max(1, min(8, round(max(fw, fh) * 0.010)))
                    occ_soft = cv2.GaussianBlur(occ_crop, (0, 0), float(pad_r))
                    occ_roi = np.zeros((h, w), dtype=np.float32)
                    occ_roi[iy0 - oy : iy1 - oy, ix0 - ox : ix1 - ox] = occ_soft[
                        iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0
                    ]
                    warped_mask = warped_mask * (1.0 - np.clip(occ_roi * 0.95, 0.0, 0.95))

        if protect is not None:
            warped_mask *= 1.0 - protect
        alpha = np.clip(warped_mask * strength, 0.0, 1.0)[..., None]
        work = work * (1.0 - alpha) + warped_face * alpha
        restored_any = True

    if not restored_any:
        return rgb, "off"

    if floating:
        return np.ascontiguousarray(np.clip(work, 0.0, 1.0), dtype=np.float32), used_backend
    return np.rint(np.clip(work, 0.0, 1.0) * 255.0).astype(np.uint8), used_backend
