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
    """Transfer studio lighting from `relit_guide` via a smooth low-frequency ratio field.

    Because the ratio `R_low = GaussianLow(guide) / GaussianLow(source)` is strictly
    low-frequency and applied multiplicatively in linear light, native high-frequency
    camera skin pores, hair strands, and fabric micro-grain are preserved verbatim.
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

    # Rec.709 linear luminance for illumination ratio extraction
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    src_y = np.sum(src_lin * weights[None, None, :], axis=2)
    guide_y = np.sum(guide_lin * weights[None, None, :], axis=2)

    src_low_y = cv2.GaussianBlur(src_y, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    guide_low_y = cv2.GaussianBlur(guide_y, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)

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
    relit_lin = np.clip(src_lin * blended_ratio[..., None], 0.0, 1.0)
    relit_srgb = np.clip(np.round(_linear_to_srgb(relit_lin) * 255.0), 0, 255).astype(np.uint8)

    eff_chroma = float(np.clip(chroma_strength, 0.0, 1.0))
    if eff_chroma <= 1e-3:
        return relit_srgb

    # Transfer smooth low-frequency light color cast (a/b channels in CIE-LAB)
    src_lab = rgb_to_lab(source)
    guide_lab = rgb_to_lab(guide_resized)
    relit_lab = rgb_to_lab(relit_srgb)

    src_ab_low = cv2.GaussianBlur(
        src_lab[..., 1:3], (0, 0), sigma * 1.25, borderType=cv2.BORDER_REFLECT_101
    )
    guide_ab_low = cv2.GaussianBlur(
        guide_lab[..., 1:3], (0, 0), sigma * 1.25, borderType=cv2.BORDER_REFLECT_101
    )
    ab_delta = np.clip(guide_ab_low - src_ab_low, -14.0, 14.0)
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

    src_vec = embedder.embed(source, face)
    gen_vec = embedder.embed(generated, face)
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
