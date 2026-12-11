"""Lossless fusion guards for heavy generative relighting and identity-preserving restoration.

Provides two core quality shields so heavyweight local/cloud models (LBM Relighting,
IC-Light, FLUX, OSDFace, SeedVR2, MiniMax H3) never destroy 4K/8K camera pores or drift
facial identity:
  1. `fuse_illumination_ratio_field`: Transfers smooth low-frequency studio lighting ratios
     and color temperature shifts onto the full-resolution source in linear RGB / CIE-LAB,
     leaving ultra-high-frequency camera pores and micro-textures 100% intact.
  2. `evaluate_generative_identity_gate` & `apply_identity_gated_blend`: Wraps the
     existing `OptionalOnnxArcFaceEmbedder` to verify cosine identity similarity before
     and after generative restoration/editing, attenuating or blocking face drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.identity import OptionalOnnxArcFaceEmbedder
from portrait_craft.retouch.tonal_math import lab_to_rgb, rgb_to_lab

FloatImage = NDArray[np.float32]


def _srgb_to_linear(img_01: FloatImage) -> FloatImage:
    clipped = np.clip(img_01, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(
        clipped <= 0.04045,
        clipped / 12.92,
        np.power((clipped + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def _linear_to_srgb(linear: FloatImage) -> FloatImage:
    clipped = np.clip(linear, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(
        clipped <= 0.0031308,
        clipped * 12.92,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def _edge_preserving_field(
    guide_y: FloatImage,
    target: FloatImage,
    sigma: float,
) -> FloatImage:
    """Extract smooth low-frequency scalar field guided by `guide_y` without edge halo bleed."""
    h, w = target.shape[:2]
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        max_dim = max(h, w)
        scale = min(1.0, 512.0 / float(max_dim)) if max_dim > 512 else 1.0
        if scale < 1.0:
            sw = max(16, int(round(w * scale)))
            sh = max(16, int(round(h * scale)))
            g_small = cv2.resize(guide_y, (sw, sh), interpolation=cv2.INTER_AREA)
            t_small = cv2.resize(target, (sw, sh), interpolation=cv2.INTER_AREA)
            r = max(4, int(round(sigma * scale * 1.4)))
            filtered_small = cv2.ximgproc.guidedFilter(g_small, t_small, r, 0.025)
            filtered = cv2.resize(filtered_small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            r = max(4, int(round(sigma * 1.4)))
            filtered = cv2.ximgproc.guidedFilter(guide_y, target, r, 0.025)
        return filtered.astype(np.float32)
    return cv2.GaussianBlur(target, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101).astype(np.float32)


def _edge_preserving_illumination(
    guide_y: FloatImage,
    target_y: FloatImage,
    sigma: float,
) -> FloatImage:
    """Extract non-negative low-frequency illumination without halo bleed across high-contrast edges."""
    return np.maximum(_edge_preserving_field(guide_y, target_y, sigma), 0.0).astype(np.float32)


def _masked_gaussian_lab(lab: FloatImage, support: FloatImage, sigma: float) -> FloatImage:
    """Normalized Gaussian blur over `support` so background/hair pixels never bleed into skin."""
    weighted = lab * support[..., None]
    denom = cv2.GaussianBlur(support, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    blurred = cv2.GaussianBlur(weighted, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    return (blurred / np.maximum(denom[..., None], 1e-4)).astype(np.float32)


def fuse_illumination_ratio_field(
    source: RGBImage,
    relit_guide: RGBImage,
    *,
    subject_mask: np.ndarray | None = None,
    protection: FloatImage | None = None,
    strength: float = 0.85,
    sigma_ratio: float = 0.032,
    ratio_bounds: tuple[float, float] = (0.55, 1.65),
    chroma_strength: float = 0.55,
) -> RGBImage:
    """Transfer studio lighting from `relit_guide` via a smooth edge-aware low-frequency ratio field.

    Uses `source` luminance as the structural guide for edge-preserving illumination extraction so
    dark hair against bright backdrops never develops glowing halos, while native high-frequency
    camera skin pores and fabric micro-grain remain 100% locked in linear light.
    """
    eff_strength = float(np.clip(strength, 0.0, 1.0))
    if eff_strength <= 0.0:
        return source.copy()

    h, w = source.shape[:2]
    if relit_guide.shape[:2] != (h, w):
        guide_resized = cv2.resize(
            relit_guide, (w, h), interpolation=cv2.INTER_CUBIC
        )
    else:
        guide_resized = relit_guide

    sigma = max(6.0, min(h, w) * float(sigma_ratio))
    src_lin = _srgb_to_linear(source.astype(np.float32) / 255.0)
    guide_lin = _srgb_to_linear(guide_resized.astype(np.float32) / 255.0)

    # Rec.709 linear luminance for edge-preserving illumination ratio extraction
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    src_y = np.sum(src_lin * weights[None, None, :], axis=2)
    guide_y = np.sum(guide_lin * weights[None, None, :], axis=2)

    src_low_y = _edge_preserving_illumination(src_y, src_y, sigma)
    guide_low_y = _edge_preserving_illumination(src_y, guide_y, sigma)

    eps = 0.035
    min_r, max_r = float(ratio_bounds[0]), float(ratio_bounds[1])
    raw_ratio = (guide_low_y + eps) / (src_low_y + eps)
    clamped_ratio = np.clip(raw_ratio, min_r, max_r).astype(np.float32)

    # Build spatial alpha mask combining optional subject_mask and protection shield
    alpha = np.full((h, w), eff_strength, dtype=np.float32)
    if subject_mask is not None:
        m = subject_mask.astype(np.float32)
        if m.max() > 1.0:
            m = m / 255.0
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha *= np.clip(m, 0.0, 1.0)
    if protection is not None:
        p = protection.astype(np.float32)
        if p.shape[:2] != (h, w):
            p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha *= 1.0 - 0.65 * np.clip(p, 0.0, 1.0)

    blended_ratio = 1.0 + (clamped_ratio - 1.0) * alpha
    raw_relit_lin = np.maximum(src_lin * blended_ratio[..., None], 0.0).astype(np.float32)
    # Filmic C1 soft-knee highlight roll-off above 0.85 linear luminance when brightening:
    # prevents chalky hard-clipped specular highlights on forehead/nose while keeping
    # untouched or darkened highlights exact.
    knee_floor = np.maximum(np.minimum(src_lin, 1.0), 0.85).astype(np.float32)
    headroom = np.maximum(1.0 - knee_floor, 1e-5).astype(np.float32)
    excess = np.maximum(raw_relit_lin - knee_floor, 0.0).astype(np.float32)
    rolled_lin = knee_floor + headroom * (excess / (excess + headroom))
    relit_lin = np.where(raw_relit_lin > knee_floor, rolled_lin, raw_relit_lin)
    relit_lin = np.clip(relit_lin, 0.0, 1.0).astype(np.float32)
    relit_srgb = np.clip(np.round(_linear_to_srgb(relit_lin) * 255.0), 0, 255).astype(np.uint8)

    eff_chroma = float(np.clip(chroma_strength, 0.0, 1.0))
    if eff_chroma <= 1e-3:
        return relit_srgb

    # Transfer smooth edge-aware low-frequency light color cast (a/b channels in CIE-LAB)
    src_lab = rgb_to_lab(source)
    guide_lab = rgb_to_lab(guide_resized)
    relit_lab = rgb_to_lab(relit_srgb)

    chroma_sigma = sigma * 1.25
    ab_delta = np.empty((h, w, 2), dtype=np.float32)
    for ch_idx in range(2):
        src_ch = _edge_preserving_field(src_y, src_lab[..., ch_idx + 1], chroma_sigma)
        guide_ch = _edge_preserving_field(src_y, guide_lab[..., ch_idx + 1], chroma_sigma)
        ab_delta[..., ch_idx] = np.clip(guide_ch - src_ch, -14.0, 14.0)
    relit_lab[..., 1:3] = np.clip(
        relit_lab[..., 1:3] + ab_delta * (alpha[..., None] * eff_chroma),
        -128.0,
        127.0,
    )
    return lab_to_rgb(relit_lab)


@dataclass(frozen=True, slots=True)
class IdentityGateDecision:
    """Outcome of ArcFace cosine similarity verification on a generative face output."""

    status: Literal["pass", "attenuated", "blocked", "skipped"]
    similarity: float | None
    blend_weight: float
    pass_threshold: float
    reject_threshold: float
    message: str


def evaluate_generative_identity_gate(
    source: RGBImage,
    generated: RGBImage,
    face: AnalyzedFace,
    embedder: OptionalOnnxArcFaceEmbedder | None,
    *,
    pass_threshold: float = 0.85,
    reject_threshold: float = 0.72,
) -> IdentityGateDecision:
    """Verify facial identity preservation via ArcFace embeddings before merging a generative guide.

    Thresholds:
      - similarity >= 0.85 -> full pass (blend_weight = 1.0)
      - 0.72 <= similarity < 0.85 -> smooth attenuation (0.0 .. 1.0)
      - similarity < 0.72 -> blocked against face drift (blend_weight = 0.0)
    """
    if embedder is None:
        return IdentityGateDecision(
            status="skipped",
            similarity=None,
            blend_weight=1.0,
            pass_threshold=pass_threshold,
            reject_threshold=reject_threshold,
            message="未配置 ArcFace 身份嵌入器，跳过身份门禁校验。",
        )

    h, w = source.shape[:2]
    gen_aligned = (
        cv2.resize(generated, (w, h), interpolation=cv2.INTER_CUBIC)
        if generated.shape[:2] != (h, w)
        else generated
    )
    src_vec = embedder.embed(source, face)
    gen_vec = embedder.embed(gen_aligned, face)
    if src_vec is None or gen_vec is None:
        return IdentityGateDecision(
            status="skipped",
            similarity=None,
            blend_weight=1.0,
            pass_threshold=pass_threshold,
            reject_threshold=reject_threshold,
            message="未能提取有效 ArcFace 特征向量，已跳过身份门禁。",
        )

    similarity = float(np.clip(np.dot(src_vec, gen_vec), -1.0, 1.0))
    if similarity >= pass_threshold:
        return IdentityGateDecision(
            status="pass",
            similarity=similarity,
            blend_weight=1.0,
            pass_threshold=pass_threshold,
            reject_threshold=reject_threshold,
            message=f"身份一致性校验通过（余弦相似度 {similarity:.3f} >= {pass_threshold:.2f}）。",
        )
    if similarity < reject_threshold:
        return IdentityGateDecision(
            status="blocked",
            similarity=similarity,
            blend_weight=0.0,
            pass_threshold=pass_threshold,
            reject_threshold=reject_threshold,
            message=(
                f"检测到生成结果可能存在换脸漂移（余弦相似度 {similarity:.3f} < {reject_threshold:.2f}），"
                "已自动拦截五官替换以锁定本人身份。"
            ),
        )

    span = max(pass_threshold - reject_threshold, 1e-4)
    weight = float(np.clip((similarity - reject_threshold) / span, 0.0, 1.0))
    return IdentityGateDecision(
        status="attenuated",
        similarity=similarity,
        blend_weight=weight,
        pass_threshold=pass_threshold,
        reject_threshold=reject_threshold,
        message=(
            f"身份相似度处于警戒区间（{similarity:.3f}），已自动将融合权重衰减至 {weight:.0%} 以保护五官。"
        ),
    )


def apply_identity_gated_blend(
    source: RGBImage,
    generated: RGBImage,
    decision: IdentityGateDecision,
    *,
    mask: np.ndarray | None = None,
) -> RGBImage:
    """Blend `generated` into `source` honoring the identity gate weight and optional mask."""
    if decision.blend_weight <= 0.0:
        return source.copy()

    h, w = source.shape[:2]
    gen = (
        cv2.resize(generated, (w, h), interpolation=cv2.INTER_CUBIC)
        if generated.shape[:2] != (h, w)
        else generated
    )
    if decision.blend_weight >= 1.0 and mask is None:
        return gen.copy()

    alpha = np.full((h, w), float(decision.blend_weight), dtype=np.float32)
    if mask is not None:
        m = mask.astype(np.float32)
        if m.max() > 1.0:
            m = m / 255.0
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha *= np.clip(m, 0.0, 1.0)

    out = source.astype(np.float32) * (1.0 - alpha[..., None]) + gen.astype(np.float32) * alpha[..., None]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _three_band_lab_fuse(
    source: RGBImage,
    gen_resized: RGBImage,
    *,
    strength: float,
    preserve_texture: float,
    support_mask: FloatImage | None = None,
) -> RGBImage:
    """Core 3-band CIE-LAB frequency fusion anchoring ultra-high-frequency camera pores to `source`."""
    h, w = source.shape[:2]
    src_lab = rgb_to_lab(source)
    gen_lab = rgb_to_lab(gen_resized)
    min_dim = max(32, min(h, w))
    sigma_pore = max(0.9, min(4.0, min_dim * 0.0055))
    sigma_low = max(4.5, min(28.0, min_dim * 0.045))

    if support_mask is not None and float(support_mask.sum()) >= 32.0:
        sup = np.clip(support_mask.astype(np.float32), 0.0, 1.0)
        src_mid_low = _masked_gaussian_lab(src_lab, sup, sigma_pore)
        gen_mid_low = _masked_gaussian_lab(gen_lab, sup, sigma_pore)
        src_low = _masked_gaussian_lab(src_lab, sup, sigma_low)
        gen_low = _masked_gaussian_lab(gen_lab, sup, sigma_low)
        raw_low_diff = gen_low - src_low
        w_sum = max(float(sup.sum()), 1e-4)
        global_shift = (np.sum(raw_low_diff * sup[..., None], axis=(0, 1)) / w_sum)[None, None, :]
    else:
        src_mid_low = cv2.GaussianBlur(src_lab, (0, 0), sigma_pore, borderType=cv2.BORDER_REFLECT_101)
        gen_mid_low = cv2.GaussianBlur(gen_lab, (0, 0), sigma_pore, borderType=cv2.BORDER_REFLECT_101)
        src_low = cv2.GaussianBlur(src_lab, (0, 0), sigma_low, borderType=cv2.BORDER_REFLECT_101)
        gen_low = cv2.GaussianBlur(gen_lab, (0, 0), sigma_low, borderType=cv2.BORDER_REFLECT_101)
        raw_low_diff = gen_low - src_low
        global_shift = np.mean(raw_low_diff, axis=(0, 1), keepdims=True)

    src_mid = src_mid_low - src_low
    gen_mid = gen_mid_low - gen_low
    src_high = src_lab - src_mid_low
    gen_high = gen_lab - gen_mid_low

    local_low_delta = raw_low_diff - global_shift
    local_low_delta[..., 0] = np.clip(local_low_delta[..., 0], -9.5, 11.5)
    local_low_delta[..., 1] = np.clip(local_low_delta[..., 1], -7.5, 7.5)
    local_low_delta[..., 2] = np.clip(local_low_delta[..., 2], -7.5, 7.5)

    mid_delta = gen_mid - src_mid
    mid_delta[..., 0] = np.clip(mid_delta[..., 0], -12.0, 14.0)
    mid_delta[..., 1] = np.clip(mid_delta[..., 1], -14.0, 10.0)
    mid_delta[..., 2] = np.clip(mid_delta[..., 2], -10.0, 10.0)

    tex_keep = float(np.clip(preserve_texture, 0.72, 1.0))
    high_transfer = (1.0 - tex_keep) * 0.35
    high_delta = np.clip((gen_high - src_high) * high_transfer, -3.0, 3.0)

    low_weight = min(0.78, strength * 0.75)
    mid_weight = min(0.92, strength * 0.95)
    adjusted = src_lab + low_weight * local_low_delta + mid_weight * mid_delta + strength * high_delta
    adjusted[..., 0] = np.clip(adjusted[..., 0], 0.0, 100.0)
    return lab_to_rgb(adjusted)


def fuse_multiband_skin_generative(
    source: RGBImage,
    generated: RGBImage,
    *,
    faces: tuple[AnalyzedFace, ...] | list[AnalyzedFace] = (),
    strength: float = 0.85,
    preserve_texture: float = 0.90,
) -> RGBImage:
    """Apply 3-Band CIE-LAB pore-preserving skin fusion for generative retouching.

    When analyzed faces are available, applies `fuse_generative_portrait_guide` per face
    inside the semantic skin support shielded by `build_accessory_guards` (eyes, brows,
    lips, teeth, hair, glasses, jewelry, and background stay strictly byte-exact).
    If phase-correlation rejects a heavily stylized guide for a detected face, falls back
    strictly inside `(working_skin_mask > 0) & (anatomy_protect_mask < 0.55)` using skin-
    masked frequency separation and inward feathering so background color shifts never
    contaminate skin tone and eyes/lips/hair/background stay 100% byte-exact.
    """
    from portrait_craft.retouch.beautygrpo import fuse_generative_portrait_guide
    from portrait_craft.retouch.skin_guards import build_accessory_guards

    eff_strength = float(np.clip(strength, 0.0, 1.0))
    if eff_strength <= 0.0:
        return source.copy()

    h, w = source.shape[:2]
    gen_resized = (
        cv2.resize(generated, (w, h), interpolation=cv2.INTER_CUBIC)
        if generated.shape[:2] != (h, w)
        else generated
    )

    if faces:
        out = source.copy()
        for face in faces:
            x0, y0, x1, y1 = face.bounds
            pad = max(16, int(round(face.face_height * 0.35)))
            cx0 = max(0, x0 - pad)
            cy0 = max(0, y0 - pad)
            cx1 = min(w, x1 + pad)
            cy1 = min(h, y1 + pad)
            if cx1 - cx0 < 72 or cy1 - cy0 < 72:
                continue
            src_crop = source[cy0:cy1, cx0:cx1]
            out_crop = out[cy0:cy1, cx0:cx1]
            gen_crop = gen_resized[cy0:cy1, cx0:cx1]
            skin_crop = face.skin_mask[cy0:cy1, cx0:cx1]
            local_landmarks = face.landmarks - np.array([cx0, cy0], dtype=np.float32)
            guards = build_accessory_guards(out_crop, local_landmarks, skin_crop)

            def _return_crop(_src: RGBImage, *, _crop: RGBImage = gen_crop) -> RGBImage:
                return _crop

            fused_crop = fuse_generative_portrait_guide(
                src_crop,
                out_crop,
                guards.working_skin_mask,
                guards.anatomy_protect_mask,
                face_height=face.face_height,
                strength=eff_strength,
                generate=_return_crop,
                preserve_texture=preserve_texture,
            )
            if fused_crop is not None:
                out[cy0:cy1, cx0:cx1] = fused_crop
                continue

            # Guarded face-skin 3-band fallback: keeps eyes, lips, brows, hair, glasses,
            # and background 100% byte-exact while preventing background bleed into skin tone.
            allow = (guards.working_skin_mask > 0) & (guards.anatomy_protect_mask < 0.55)
            if not np.any(allow):
                continue
            skin_w = (guards.working_skin_mask.astype(np.float32) / 255.0) * np.clip(
                1.0 - guards.anatomy_protect_mask.astype(np.float32), 0.0, 1.0
            )
            if np.all(allow):
                alpha_skin = np.clip(skin_w, 0.0, 1.0).astype(np.float32)
            else:
                dist = cv2.distanceTransform(allow.astype(np.uint8), cv2.DIST_L2, 5)
                feather_r = max(1.5, min(6.0, face.face_height * 0.015, max(1.0, float(dist.max()) * 0.5)))
                ramp = np.clip((dist - 0.5) / feather_r, 0.0, 1.0).astype(np.float32)
                smooth_ramp = ramp * ramp * (3.0 - 2.0 * ramp)
                alpha_skin = np.where(allow, np.clip(skin_w * smooth_ramp, 0.0, 1.0), 0.0).astype(np.float32)

            fallback_crop = _three_band_lab_fuse(
                src_crop,
                gen_crop,
                strength=eff_strength,
                preserve_texture=preserve_texture,
                support_mask=alpha_skin,
            )
            blended_crop = out_crop.copy()
            mixed = (
                out_crop[allow].astype(np.float32) * (1.0 - alpha_skin[allow, None])
                + fallback_crop[allow].astype(np.float32) * alpha_skin[allow, None]
            )
            blended_crop[allow] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
            out[cy0:cy1, cx0:cx1] = blended_crop
        return out

    # Non-face shot (e.g. back/shoulder/patch): full-frame 3-band CIE-LAB fusion.
    return _three_band_lab_fuse(
        source,
        gen_resized,
        strength=eff_strength,
        preserve_texture=preserve_texture,
    )


def apply_localized_mask_composite(
    source: RGBImage,
    edited: RGBImage,
    mask_u8: np.ndarray,
    *,
    feather_px: float | None = None,
) -> RGBImage:
    """Composite `edited` onto `source` strictly inside `mask_u8 > 0` with true inward feathering.

    Uses Euclidean distance-transform inward ramp (`0` at mask edge -> `1` inside) so binary
    masks transition seamlessly with zero 0.5->0.0 boundary step seam, while every pixel where
    `mask_u8 == 0` stays 100% byte-exact from `source`.
    """
    h, w = source.shape[:2]
    edited_resized = (
        cv2.resize(edited, (w, h), interpolation=cv2.INTER_CUBIC)
        if edited.shape[:2] != (h, w)
        else edited
    )
    m = np.asarray(mask_u8)
    if m.ndim == 3:
        m = m[..., 0]
    m_u8 = m.astype(np.uint8)
    if m_u8.shape[:2] != (h, w):
        m_u8 = cv2.resize(m_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    active = m_u8 > 0
    if not np.any(active):
        return source.copy()

    mask_strength = m_u8.astype(np.float32) / 255.0
    if np.all(active):
        alpha = np.clip(mask_strength, 0.0, 1.0).astype(np.float32)
    else:
        sigma = (
            float(feather_px)
            if feather_px is not None
            else max(1.5, min(10.0, min(h, w) * 0.01))
        )
        dist = cv2.distanceTransform(active.astype(np.uint8), cv2.DIST_L2, 5)
        dist_max = float(dist.max())
        feather_radius = max(1.0, min(max(2.0, sigma * 2.2), max(1.0, dist_max * 0.65)))
        ramp = np.clip((dist - 0.5) / feather_radius, 0.0, 1.0).astype(np.float32)
        smooth_ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        alpha = np.where(active, np.clip(smooth_ramp * mask_strength, 0.0, 1.0), 0.0).astype(np.float32)

    out = source.copy()
    blended = (
        source[active].astype(np.float32) * (1.0 - alpha[active, None])
        + edited_resized[active].astype(np.float32) * alpha[active, None]
    )
    out[active] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return out
