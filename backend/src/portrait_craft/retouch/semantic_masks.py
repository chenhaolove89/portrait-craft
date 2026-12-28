"""Fine-grained 8-class AI semantic mask extraction for Local Masking 2.0.

Reuses locally installed SegFormer 19-class face parsing, MediaPipe multiclass
selfie/clothing segmentation, FaceMesh 468/478 anatomical polygons, BiRefNet
subject mattes, and Depth Anything V2 relative depth maps to synthesize clean,
ROI-consistent [0, 1] float32 masks for:
  1. face_skin  2. body_skin  3. hair      4. lips
  5. eyes       6. eyebrows   7. clothing  8. sky
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
)
from numpy.typing import NDArray

from portrait_craft.retouch.clothing import SemanticMatte
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.liquify import DisplacementPatch, warp_mask_by_displacement
from portrait_craft.retouch.tonal_math import rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps, HeavyAIVisionSuite

FloatMask = NDArray[np.float32]

SEMANTIC_LOCAL_MASK_TYPES: tuple[str, ...] = (
    "face_skin",
    "body_skin",
    "hair",
    "lips",
    "eyes",
    "eyebrows",
    "clothing",
    "sky",
)


def _ordered_loop_indices(connections: frozenset[tuple[int, int]]) -> list[int]:
    """Trace an ordered polygon loop from MediaPipe edge connections."""
    adj: dict[int, list[int]] = {}
    for a, b in connections:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if not adj:
        return []
    start = min(adj)
    loop = [start]
    visited = {start}
    cur = start
    while True:
        neighbors = [n for n in adj.get(cur, ()) if n not in visited]
        if not neighbors:
            break
        nxt = neighbors[0]
        loop.append(nxt)
        visited.add(nxt)
        cur = nxt
    return loop


def _unique_indices(connections: frozenset[tuple[int, int]]) -> tuple[int, ...]:
    return tuple(sorted({idx for edge in connections for idx in edge}))


_LEFT_EYE_LOOP = _ordered_loop_indices(FACEMESH_LEFT_EYE)
_RIGHT_EYE_LOOP = _ordered_loop_indices(FACEMESH_RIGHT_EYE)
_LEFT_BROW_IDX = _unique_indices(FACEMESH_LEFT_EYEBROW)
_RIGHT_BROW_IDX = _unique_indices(FACEMESH_RIGHT_EYEBROW)
_LIPS_IDX = _unique_indices(FACEMESH_LIPS)

# Outer lip ring ordered clockwise (MediaPipe FaceMesh canonical outer contour)
_OUTER_LIP_LOOP: tuple[int, ...] = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
)
_INNER_LIP_LOOP: tuple[int, ...] = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95,
)


def _draw_landmark_hull_or_loop(
    canvas: NDArray[np.uint8],
    landmarks: NDArray[np.float32],
    indices: Sequence[int],
    *,
    use_convex_hull: bool = False,
    value: int = 255,
    offset: tuple[int, int] = (0, 0),
) -> None:
    if len(landmarks) == 0 or not indices:
        return
    valid = [i for i in indices if 0 <= i < len(landmarks)]
    if len(valid) < 3:
        return
    ox, oy = offset
    pts = np.rint(landmarks[valid] - np.array([[ox, oy]], dtype=np.float32)).astype(np.int32)
    if use_convex_hull:
        pts = cv2.convexHull(pts).reshape(-1, 2)
    cv2.fillPoly(canvas, [pts], int(value), lineType=cv2.LINE_AA)


def _guided_refine(guide_u8: RGBImage, mask: FloatMask, *, radius_scale: float = 1 / 220) -> FloatMask:
    h, w = mask.shape[:2]
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        guide = cv2.cvtColor(guide_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        r = max(2, min(12, round(min(h, w) * radius_scale)))
        refined = cv2.ximgproc.guidedFilter(guide, mask.astype(np.float32), r, 1e-3)
        return np.clip(refined, 0.0, 1.0).astype(np.float32)
    return np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2), 0.0, 1.0).astype(np.float32)


def _estimate_sky_mask_full(
    source_u8: RGBImage,
    subject_matte: FloatMask | None,
    depth_map: FloatMask | None,
) -> FloatMask:
    """Estimate a clean, edge-aware sky mask from background, depth, color, and top-edge connectivity."""
    h, w = source_u8.shape[:2]
    max_side = max(h, w)
    scale = min(1.0, 512.0 / max(1, max_side))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small_u8 = (
        cv2.resize(source_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        if scale < 0.99
        else source_u8
    )

    if subject_matte is not None and subject_matte.shape == (h, w):
        subj_s = cv2.resize(subject_matte, (sw, sh), interpolation=cv2.INTER_AREA)
        bg_weight = np.clip(1.0 - subj_s, 0.0, 1.0).astype(np.float32)
    else:
        bg_weight = np.ones((sh, sw), dtype=np.float32)

    has_depth = depth_map is not None and depth_map.shape == (h, w)
    if has_depth and depth_map is not None:
        depth_s = cv2.resize(depth_map, (sw, sh), interpolation=cv2.INTER_AREA)
        # Depth Anything V2: 1=near, 0=far; real sky sits tightly in the farthest background band.
        far_weight = (1.0 - smoothstep(depth_s, 0.14, 0.38)).astype(np.float32)
    else:
        far_weight = np.ones((sh, sw), dtype=np.float32)

    # Spatial vertical prior: sky lives primarily in the upper 65% of the frame.
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
    vertical_prior = np.broadcast_to(1.0 - smoothstep(ys, 0.35, 0.70), (sh, sw)).astype(np.float32)

    # Chromatic & smoothness sky score in CIE Lab + HSV (covers blue sky, overcast clouds, sunset sky).
    lab = rgb_to_lab(small_u8)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    hsv = cv2.cvtColor(small_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue_deg = hsv[:, :, 0] * 2.0  # [0, 360]
    sat_n = hsv[:, :, 1] / 255.0

    # Local texture smoothness (sky has low high-frequency texture compared to foliage/buildings)
    gray = cv2.cvtColor(small_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), max(1.0, min(sw, sh) * 0.008))
    smooth_score = (1.0 - smoothstep(grad_mag, 0.035, 0.14)).astype(np.float32)

    # 1) Blue / cyan clear sky: b* negative or hue in [175, 250], bright & low-texture
    blue_hue = (1.0 - smoothstep(np.abs(((hue_deg - 210.0 + 180.0) % 360.0) - 180.0), 22.0, 52.0))
    blue_sky = (
        np.maximum(smoothstep(-b_ch, 2.0, 18.0), blue_hue * smoothstep(sat_n, 0.08, 0.30))
        * smoothstep(l_ch, 34.0, 58.0)
        * (0.25 + 0.75 * smooth_score)
    )
    # 2) Bright overcast / white-gray sky: high L*, low chroma, low texture, strictly upper frame
    chroma = np.hypot(a_ch, b_ch)
    overcast_sky = (
        smoothstep(l_ch, 68.0, 86.0)
        * (1.0 - smoothstep(chroma, 7.0, 18.0))
        * smooth_score
        * (1.0 - smoothstep(ys, 0.26, 0.50))
    )
    # 3) Sunset / golden-hour / pastel pink sky in upper frame: bright warm low-texture sky
    sunset_sky = (
        smoothstep(l_ch, 50.0, 74.0)
        * smoothstep(b_ch, 6.0, 22.0)
        * (1.0 - smoothstep(a_ch, 34.0, 52.0))
        * smooth_score
        * (1.0 - smoothstep(ys, 0.22, 0.52))
    )

    color_sky = np.clip(np.maximum.reduce([blue_sky, overcast_sky * 0.88, sunset_sky * 0.85]), 0.0, 1.0)
    depth_gate = (0.08 + 0.92 * far_weight) if has_depth else far_weight
    raw_sky = (
        color_sky
        * bg_weight
        * depth_gate
        * (0.10 + 0.90 * vertical_prior)
    ).astype(np.float32)

    # Top-down horizon occlusion gate: real sky sits above solid roofs/structures.
    # If a column passes through a thick non-sky band (> 8% of height), anything underneath
    # (e.g. white railings, bright glass floors below an opaque dome/building) is rejected.
    non_sky_bin = (raw_sky < 0.22).astype(np.int32)
    occluder_run = np.cumsum(non_sky_bin, axis=0)
    # Allow only minor overhead gaps (tree branches/wires < 7% height) before closing horizon
    max_overhead_gap = max(4, int(round(sh * 0.07)))
    above_horizon = (occluder_run <= max_overhead_gap).astype(np.float32)
    above_horizon = cv2.GaussianBlur(above_horizon, (0, 0), max(1.0, min(sw, sh) * 0.008))
    raw_sky = raw_sky * np.clip(above_horizon * 1.35, 0.0, 1.0)

    # Keep 4-connected components anchored to the top border (top 8% rows)
    candidate_bin = (raw_sky > 0.34).astype(np.uint8)
    top_band_h = max(2, int(round(sh * 0.08)))
    num_labels, labels = cv2.connectedComponents(candidate_bin, connectivity=4)
    if num_labels > 1:
        top_labels = set(np.unique(labels[:top_band_h, :]).tolist())
        top_labels.discard(0)
        if top_labels:
            keep = np.isin(labels, list(top_labels)).astype(np.float32)
            keep = cv2.GaussianBlur(keep, (0, 0), max(1.2, min(sw, sh) * 0.009))
            raw_sky = raw_sky * np.clip(keep * 1.45, 0.0, 1.0)
        else:
            raw_sky = raw_sky * 0.0

    refined_s = _guided_refine(small_u8, raw_sky, radius_scale=1 / 140)
    refined_s = np.clip(refined_s * bg_weight, 0.0, 1.0).astype(np.float32)
    if scale < 0.99:
        return cv2.resize(refined_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return refined_s


def _fallback_edge_guided_interactive_mask(
    source_u8: RGBImage,
    points_px: list[tuple[float, float]],
    labels: list[int],
    box_px: tuple[float, float, float, float] | None,
) -> tuple[FloatMask, float]:
    """Fast edge-aware CIE-Lab + GrabCut/geodesic fallback when SAM 2.1 ONNX is not yet installed."""
    h, w = source_u8.shape[:2]
    max_side = max(h, w)
    scale = min(1.0, 512.0 / max(1, max_side))
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    small = cv2.resize(source_u8, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 0.99 else source_u8
    lab = rgb_to_lab(small)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)

    pos_pts = [(px * scale, py * scale) for (px, py), lb in zip(points_px, labels, strict=False) if lb == 1]
    neg_pts = [(px * scale, py * scale) for (px, py), lb in zip(points_px, labels, strict=False) if lb == 0]

    # Try OpenCV GrabCut when a valid non-degenerate box or positive seed exists
    if box_px is not None:
        bx0 = max(0, min(sw - 2, int(round(box_px[0] * scale))))
        by0 = max(0, min(sh - 2, int(round(box_px[1] * scale))))
        bx1 = max(bx0 + 2, min(sw, int(round(box_px[2] * scale))))
        by1 = max(by0 + 2, min(sh, int(round(box_px[3] * scale))))
    elif pos_pts:
        xs_p = [p[0] for p in pos_pts]
        ys_p = [p[1] for p in pos_pts]
        pad = max(18, round(min(sw, sh) * 0.22))
        bx0 = max(0, int(round(min(xs_p) - pad)))
        by0 = max(0, int(round(min(ys_p) - pad)))
        bx1 = min(sw, int(round(max(xs_p) + pad)))
        by1 = min(sh, int(round(max(ys_p) + pad)))
    else:
        return np.zeros((h, w), dtype=np.float32), 0.0

    # Color + spatial affinity from positive seeds minus negative seeds
    fg_scores = np.zeros((sh, sw), dtype=np.float32)
    if pos_pts:
        for sx, sy in pos_pts:
            ix = max(0, min(sw - 1, int(round(sx))))
            iy = max(0, min(sh - 1, int(round(sy))))
            r0, r1 = max(0, iy - 2), min(sh, iy + 3)
            c0, c1 = max(0, ix - 2), min(sw, ix + 3)
            seed_lab = np.median(lab[r0:r1, c0:c1].reshape(-1, 3), axis=0)
            de = np.sqrt(
                0.35 * (lab[:, :, 0] - seed_lab[0]) ** 2
                + (lab[:, :, 1] - seed_lab[1]) ** 2
                + (lab[:, :, 2] - seed_lab[2]) ** 2
            )
            sp = np.hypot((xx - sx) / max(1.0, sw), (yy - sy) / max(1.0, sh))
            aff = (1.0 - smoothstep(de, 8.0, 28.0)) * (1.0 - smoothstep(sp, 0.16, 0.55))
            fg_scores = np.maximum(fg_scores, aff)
    else:
        # Box-only: compare interior center 50% vs outer border ring
        cx0 = bx0 + max(1, (bx1 - bx0) // 4)
        cx1 = max(cx0 + 1, bx1 - (bx1 - bx0) // 4)
        cy0 = by0 + max(1, (by1 - by0) // 4)
        cy1 = max(cy0 + 1, by1 - (by1 - by0) // 4)
        seed_lab = np.median(lab[cy0:cy1, cx0:cx1].reshape(-1, 3), axis=0)
        de = np.sqrt(
            0.35 * (lab[:, :, 0] - seed_lab[0]) ** 2
            + (lab[:, :, 1] - seed_lab[1]) ** 2
            + (lab[:, :, 2] - seed_lab[2]) ** 2
        )
        fg_scores = 1.0 - smoothstep(de, 10.0, 32.0)

    if box_px is not None:
        in_box = (xx >= bx0) & (xx < bx1) & (yy >= by0) & (yy < by1)
        fg_scores *= in_box.astype(np.float32)

    for nx, ny in neg_pts:
        ix = max(0, min(sw - 1, int(round(nx))))
        iy = max(0, min(sh - 1, int(round(ny))))
        neg_lab = lab[iy, ix]
        de_n = np.sqrt(
            0.35 * (lab[:, :, 0] - neg_lab[0]) ** 2
            + (lab[:, :, 1] - neg_lab[1]) ** 2
            + (lab[:, :, 2] - neg_lab[2]) ** 2
        )
        sp_n = np.hypot((xx - nx) / max(1.0, sw), (yy - ny) / max(1.0, sh))
        repel = (1.0 - smoothstep(de_n, 5.0, 18.0)) * (1.0 - smoothstep(sp_n, 0.08, 0.30))
        fg_scores *= 1.0 - np.clip(repel * 1.15, 0.0, 1.0)

    # Keep connected components touching positive points (when points are given)
    cand_bin = (fg_scores >= 0.36).astype(np.uint8)
    if pos_pts and np.any(cand_bin):
        n_cc, cc_lbls = cv2.connectedComponents(cand_bin, connectivity=8)
        if n_cc > 1:
            kept = np.zeros_like(cand_bin)
            for sx, sy in pos_pts:
                lb = int(cc_lbls[max(0, min(sh - 1, int(round(sy)))), max(0, min(sw - 1, int(round(sx))))])
                if lb > 0:
                    kept[cc_lbls == lb] = 1
            if np.any(kept):
                keep_soft = cv2.GaussianBlur(kept.astype(np.float32), (0, 0), 2.0)
                fg_scores *= np.clip(keep_soft * 1.4, 0.0, 1.0)

    refined = _guided_refine(small, fg_scores, radius_scale=1 / 160)
    if scale < 0.99:
        full_m = cv2.resize(refined, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        full_m = refined
    return np.ascontiguousarray(np.clip(full_m, 0.0, 1.0), dtype=np.float32), 0.72


@dataclass
class SemanticMaskContext:
    """Lazy, ROI-consistent provider for all 8 fine-grained AI semantic local masks."""

    full_size: tuple[int, int]  # (W, H) of reference full image
    origin: tuple[int, int] = (0, 0)
    crop_size: tuple[int, int] | None = None
    full_source_u8: RGBImage | None = None
    subject_matte_full: FloatMask | None = None
    subject_matte_crop: FloatMask | None = None
    clothing_matte_full: SemanticMatte | None = None
    clothing_matte_fn: Callable[[RGBImage], SemanticMatte | None] | None = None
    depth_map_full: FloatMask | None = None
    depth_map_fn: Callable[[RGBImage], FloatMask | None] | None = None
    faces: Sequence[AnalyzedFace] | None = None
    face_displacement: DisplacementPatch | None = None
    vision_suite: HeavyAIVisionSuite | None = None
    parsed_by_face: dict[int, tuple[tuple[int, int, int, int], FaceParsingMaps]] | None = None
    source_sha256: str | None = None
    _full_cache: dict[str, FloatMask] = field(default_factory=dict)
    _parsed_cache: dict[int, tuple[tuple[int, int, int, int], FaceParsingMaps]] = field(default_factory=dict)

    def _target_hw(self) -> tuple[int, int]:
        if self.crop_size is not None:
            return self.crop_size[1], self.crop_size[0]
        return self.full_size[1], self.full_size[0]

    def _slice_to_crop(self, full_mask: FloatMask) -> FloatMask:
        th, tw = self._target_hw()
        ox, oy = self.origin
        if full_mask.shape == (th, tw) and ox == 0 and oy == 0:
            return np.ascontiguousarray(np.clip(full_mask, 0.0, 1.0), dtype=np.float32)
        if ox >= 0 and oy >= 0 and oy + th <= full_mask.shape[0] and ox + tw <= full_mask.shape[1]:
            return np.ascontiguousarray(
                np.clip(full_mask[oy : oy + th, ox : ox + tw], 0.0, 1.0),
                dtype=np.float32,
            )
        return cv2.resize(full_mask, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    def _ensure_clothing_full(self) -> SemanticMatte | None:
        if self.clothing_matte_full is not None:
            return self.clothing_matte_full
        if self.clothing_matte_fn is not None and self.full_source_u8 is not None:
            self.clothing_matte_full = self.clothing_matte_fn(self.full_source_u8)
        return self.clothing_matte_full

    def _ensure_depth_full(self) -> FloatMask | None:
        if self.depth_map_full is not None:
            return self.depth_map_full
        if self.depth_map_fn is not None and self.full_source_u8 is not None:
            self.depth_map_full = self.depth_map_fn(self.full_source_u8)
        return self.depth_map_full

    def _ensure_parsed_faces(self) -> dict[int, tuple[tuple[int, int, int, int], FaceParsingMaps]]:
        if self.parsed_by_face:
            return self.parsed_by_face
        if self._parsed_cache:
            return self._parsed_cache
        if not self.faces or self.vision_suite is None or self.full_source_u8 is None:
            return {}
        for idx, face in enumerate(self.faces):
            bounds = self.vision_suite.face_parsing_crop_bounds(face, self.full_source_u8.shape)
            bx0, by0, bx1, by1 = bounds
            if bx1 <= bx0 or by1 <= by0:
                continue
            crop = self.full_source_u8[by0:by1, bx0:bx1]
            crop_sha = (
                f"{self.source_sha256}:fp:{idx}:{bx0}_{by0}_{bx1}_{by1}"
                if self.source_sha256
                else None
            )
            parsed = self.vision_suite.predict_face_parsing_for_crop(
                crop,
                crop_sha256=crop_sha,
            )
            if parsed is None:
                local_lm = face.landmarks - np.array([[bx0, by0]], dtype=np.float32)
                skin_sub = face.skin_mask[by0:by1, bx0:bx1]
                parsed = self.vision_suite.synthesize_foundation_face_parsing(
                    crop, local_lm, skin_sub,
                )
            if parsed is not None:
                self._parsed_cache[idx] = (bounds, parsed)
        return self._parsed_cache

    def _paste_face_parsing_channel(
        self,
        extractor: Callable[[FaceParsingMaps], FloatMask | None],
    ) -> FloatMask | None:
        parsed_map = self._ensure_parsed_faces()
        if not parsed_map:
            return None
        fw, fh = self.full_size
        out = np.zeros((fh, fw), dtype=np.float32)
        found_any = False
        for bounds, parsed in parsed_map.values():
            ch = extractor(parsed)
            if ch is None:
                continue
            bx0, by0, bx1, by1 = bounds
            bx0, by0 = max(0, bx0), max(0, by0)
            bx1, by1 = min(fw, bx1), min(fh, by1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            pw, ph = bx1 - bx0, by1 - by0
            resized = (
                ch if ch.shape == (ph, pw) else cv2.resize(ch, (pw, ph), interpolation=cv2.INTER_LINEAR)
            )
            out[by0:by1, bx0:bx1] = np.maximum(out[by0:by1, bx0:bx1], np.clip(resized, 0.0, 1.0))
            found_any = True
        return out if found_any else None

    def _build_face_skin_full(self) -> FloatMask:
        fw, fh = self.full_size
        out = np.zeros((fh, fw), dtype=np.float32)
        parsed_skin = self._paste_face_parsing_channel(lambda p: p.skin)
        if parsed_skin is not None:
            out = np.maximum(out, parsed_skin)
        elif self.faces:
            for face in self.faces:
                sm = face.skin_mask
                if sm.shape == (fh, fw):
                    out = np.maximum(out, sm.astype(np.float32) / 255.0)
                else:
                    out = np.maximum(
                        out,
                        cv2.resize(sm.astype(np.float32) / 255.0, (fw, fh), interpolation=cv2.INTER_LINEAR),
                    )
        else:
            cm = self._ensure_clothing_full()
            if cm is not None and cm.face_skin is not None and cm.face_skin.shape == (fh, fw):
                out = cm.face_skin.copy()
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def _build_lips_full(self) -> FloatMask:
        fw, fh = self.full_size
        parsed_lips = self._paste_face_parsing_channel(
            lambda p: p.lips
            if p.lips is not None
            else ((p.classes_19 == 11) | (p.classes_19 == 12)).astype(np.float32),
        )
        if parsed_lips is not None and float(parsed_lips.max()) > 0.05:
            return np.clip(parsed_lips, 0.0, 1.0).astype(np.float32)
        canvas = np.zeros((fh, fw), dtype=np.uint8)
        for face in self.faces or ():
            lm = face.landmarks
            if len(lm) >= 468:
                _draw_landmark_hull_or_loop(canvas, lm, _OUTER_LIP_LOOP, value=255)
                _draw_landmark_hull_or_loop(canvas, lm, _INNER_LIP_LOOP, value=0)
            else:
                _draw_landmark_hull_or_loop(canvas, lm, _LIPS_IDX, use_convex_hull=True, value=255)
        sigma = max(0.8, min(fw, fh) * 0.0014)
        return np.clip(cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), sigma), 0.0, 1.0)

    def _build_eyes_full(self) -> FloatMask:
        fw, fh = self.full_size
        parsed_eyes = self._paste_face_parsing_channel(
            lambda p: p.eyes
            if p.eyes is not None
            else ((p.classes_19 == 4) | (p.classes_19 == 5)).astype(np.float32),
        )
        if parsed_eyes is not None and float(parsed_eyes.max()) > 0.05:
            return np.clip(parsed_eyes, 0.0, 1.0).astype(np.float32)
        canvas = np.zeros((fh, fw), dtype=np.uint8)
        for face in self.faces or ():
            lm = face.landmarks
            if len(lm) >= 468:
                _draw_landmark_hull_or_loop(canvas, lm, _LEFT_EYE_LOOP, value=255)
                _draw_landmark_hull_or_loop(canvas, lm, _RIGHT_EYE_LOOP, value=255)
        sigma = max(0.7, min(fw, fh) * 0.0012)
        return np.clip(cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), sigma), 0.0, 1.0)

    def _build_eyebrows_full(self) -> FloatMask:
        fw, fh = self.full_size
        parsed_brows = self._paste_face_parsing_channel(
            lambda p: p.eyebrows
            if p.eyebrows is not None
            else ((p.classes_19 == 6) | (p.classes_19 == 7)).astype(np.float32),
        )
        if parsed_brows is not None and float(parsed_brows.max()) > 0.05:
            return np.clip(parsed_brows, 0.0, 1.0).astype(np.float32)
        canvas = np.zeros((fh, fw), dtype=np.uint8)
        for face in self.faces or ():
            lm = face.landmarks
            if len(lm) >= 468:
                _draw_landmark_hull_or_loop(canvas, lm, _LEFT_BROW_IDX, use_convex_hull=True, value=255)
                _draw_landmark_hull_or_loop(canvas, lm, _RIGHT_BROW_IDX, use_convex_hull=True, value=255)
        sigma = max(0.9, min(fw, fh) * 0.0016)
        return np.clip(cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), sigma), 0.0, 1.0)

    def _build_hair_full(self) -> FloatMask:
        fw, fh = self.full_size
        out = np.zeros((fh, fw), dtype=np.float32)
        cm = self._ensure_clothing_full()
        if cm is not None and cm.hair is not None:
            hair_cm = cm.hair if cm.hair.shape == (fh, fw) else cv2.resize(cm.hair, (fw, fh))
            out = np.maximum(out, np.clip(hair_cm, 0.0, 1.0))
        parsed_hair = self._paste_face_parsing_channel(lambda p: p.hair)
        if parsed_hair is not None:
            out = np.maximum(out, self._warp_face_channel(parsed_hair))
        if float(out.max()) <= 0.02 and self.faces and self.subject_matte_full is not None:
            # Graceful anatomical fallback: dark upper-crown band inside subject matte above eyebrows
            subj = self.subject_matte_full
            if subj.shape == (fh, fw):
                for face in self.faces:
                    bx0, by0, bx1, by1 = face.bounds
                    fw_face = max(1, bx1 - bx0)
                    fh_face = max(1, by1 - by0)
                    hy0 = max(0, int(by0 - fh_face * 0.55))
                    hy1 = min(fh, int(by0 + fh_face * 0.45))
                    hx0 = max(0, int(bx0 - fw_face * 0.35))
                    hx1 = min(fw, int(bx1 + fw_face * 0.35))
                    crown = np.zeros((fh, fw), dtype=np.float32)
                    crown[hy0:hy1, hx0:hx1] = 1.0
                    face_skin = self.get_full("face_skin")
                    out = np.maximum(out, subj * crown * np.clip(1.0 - face_skin * 1.3, 0.0, 1.0))
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def _build_body_skin_full(self) -> FloatMask:
        fw, fh = self.full_size
        out = np.zeros((fh, fw), dtype=np.float32)
        cm = self._ensure_clothing_full()
        if cm is not None and cm.body_skin is not None:
            bs = cm.body_skin if cm.body_skin.shape == (fh, fw) else cv2.resize(cm.body_skin, (fw, fh))
            out = np.maximum(out, np.clip(bs, 0.0, 1.0))
        parsed_neck = self._paste_face_parsing_channel(lambda p: p.neck)
        if parsed_neck is not None:
            out = np.maximum(out, self._warp_face_channel(parsed_neck))
        face_skin = self.get_full("face_skin")
        if float(out.max()) <= 0.02 and self.full_source_u8 is not None and self.subject_matte_full is not None:
            # Skin-color similarity fallback inside subject matte outside face skin
            subj = self.subject_matte_full
            if subj.shape == (fh, fw) and np.any(face_skin > 0.45):
                lab = rgb_to_lab(self.full_source_u8)
                ref = lab[face_skin > 0.45]
                med_a = float(np.median(ref[:, 1]))
                med_b = float(np.median(ref[:, 2]))
                med_l = float(np.median(ref[:, 0]))
                dist = np.sqrt(
                    0.25 * (lab[:, :, 0] - med_l) ** 2
                    + (lab[:, :, 1] - med_a) ** 2
                    + (lab[:, :, 2] - med_b) ** 2
                )
                skin_like = 1.0 - smoothstep(dist, 9.0, 22.0)
                out = subj * skin_like
        out = out * np.clip(1.0 - face_skin * 1.25, 0.0, 1.0)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def _build_clothing_full(self) -> FloatMask:
        fw, fh = self.full_size
        out = np.zeros((fh, fw), dtype=np.float32)
        cm = self._ensure_clothing_full()
        if cm is not None and cm.clothing is not None:
            cl = cm.clothing if cm.clothing.shape == (fh, fw) else cv2.resize(cm.clothing, (fw, fh))
            out = np.maximum(out, np.clip(cl, 0.0, 1.0))
        parsed_cloth = self._paste_face_parsing_channel(lambda p: p.clothing)
        if parsed_cloth is not None:
            out = np.maximum(out, self._warp_face_channel(parsed_cloth))
        if float(out.max()) <= 0.02 and self.subject_matte_full is not None and self.faces:
            # Lower-torso fallback below lowest chin inside subject matte
            subj = self.subject_matte_full
            if subj.shape == (fh, fw):
                chin_y = max(face.bounds[3] for face in self.faces)
                torso = np.zeros((fh, fw), dtype=np.float32)
                torso[min(fh, chin_y) :, :] = 1.0
                body_skin = self.get_full("body_skin")
                hair = self.get_full("hair")
                out = subj * torso * np.clip(1.0 - np.maximum(body_skin, hair), 0.0, 1.0)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def _build_sky_full(self) -> FloatMask:
        fw, fh = self.full_size
        if self.full_source_u8 is None:
            return np.zeros((fh, fw), dtype=np.float32)
        if self.vision_suite is not None:
            scene = self.vision_suite.predict_scene_parsing(
                self.full_source_u8,
                source_sha256=self.source_sha256,
            )
            if scene is not None and scene.sky.shape == (fh, fw):
                if self.subject_matte_full is not None and self.subject_matte_full.shape == (fh, fw):
                    bg_weight = np.clip(1.0 - self.subject_matte_full, 0.0, 1.0).astype(np.float32)
                else:
                    bg_weight = np.ones((fh, fw), dtype=np.float32)
                return np.ascontiguousarray(np.clip(scene.sky * bg_weight, 0.0, 1.0), dtype=np.float32)
        return _estimate_sky_mask_full(
            self.full_source_u8,
            self.subject_matte_full,
            self._ensure_depth_full(),
        )

    def _warp_face_channel(self, mask: FloatMask) -> FloatMask:
        if self.face_displacement is None:
            return mask
        return warp_mask_by_displacement(mask, self.face_displacement)

    def get_full(self, kind: str) -> FloatMask:
        cached = self._full_cache.get(kind)
        if cached is not None:
            return cached
        if kind == "face_skin":
            mask = self._build_face_skin_full()
        elif kind == "body_skin":
            mask = self._build_body_skin_full()
        elif kind == "hair":
            mask = self._build_hair_full()
        elif kind == "lips":
            mask = self._build_lips_full()
        elif kind == "eyes":
            mask = self._build_eyes_full()
        elif kind == "eyebrows":
            mask = self._build_eyebrows_full()
        elif kind == "clothing":
            mask = self._build_clothing_full()
        elif kind == "sky":
            mask = self._build_sky_full()
        elif kind == "subject":
            if self.subject_matte_full is not None:
                mask = np.clip(self.subject_matte_full, 0.0, 1.0).astype(np.float32)
            else:
                mask = np.zeros((self.full_size[1], self.full_size[0]), dtype=np.float32)
        elif kind == "background":
            if self.subject_matte_full is not None:
                mask = np.clip(1.0 - self.subject_matte_full, 0.0, 1.0).astype(np.float32)
            else:
                mask = np.ones((self.full_size[1], self.full_size[0]), dtype=np.float32)
        else:
            mask = np.zeros((self.full_size[1], self.full_size[0]), dtype=np.float32)
        # Parsing and landmark fallbacks are in source coordinates. Transform
        # once, before slicing any ROI. Segmentation callbacks already use the
        # post-geometry canvas, including the no-face clothing fallback.
        if kind in {"face_skin", "eyes", "lips", "eyebrows"} and (self.faces or self.parsed_by_face):
            mask = self._warp_face_channel(mask)
        self._full_cache[kind] = mask
        return mask

    def predict_interactive_full(
        self,
        points_norm: Sequence[tuple[float, float]],
        labels: Sequence[int],
        box_norm: Sequence[float] | None,
    ) -> tuple[FloatMask, str, float]:
        """Predict full-frame [0, 1] interactive mask via SAM 2.1 (`interactive_seg`) or edge-guided fallback."""
        fw, fh = self.full_size
        if self.full_source_u8 is None or (not points_norm and box_norm is None):
            return np.zeros((fh, fw), dtype=np.float32), "empty", 0.0

        cache_key = (
            "interactive:"
            + repr(tuple((round(px, 4), round(py, 4)) for px, py in points_norm))
            + ":"
            + repr(tuple(int(lb) for lb in labels))
            + ":"
            + (repr(tuple(round(v, 4) for v in box_norm)) if box_norm is not None else "none")
        )
        cached = self._full_cache.get(cache_key)
        if cached is not None:
            return cached, "cached", 0.90

        sx = float(max(1, fw - 1))
        sy = float(max(1, fh - 1))
        pts_px = [(float(px) * sx, float(py) * sy) for px, py in points_norm]
        lbl_list = [int(lb) for lb in labels]
        box_px = (
            (
                float(box_norm[0]) * sx,
                float(box_norm[1]) * sy,
                float(box_norm[2]) * sx,
                float(box_norm[3]) * sy,
            )
            if box_norm is not None and len(box_norm) == 4
            else None
        )

        if self.vision_suite is not None:
            sam_res = self.vision_suite.predict_interactive_mask(
                self.full_source_u8,
                points=pts_px,
                labels=lbl_list,
                box=box_px,
                source_sha256=self.source_sha256,
            )
            if sam_res is not None and sam_res.mask.shape == (fh, fw):
                self._full_cache[cache_key] = sam_res.mask
                return sam_res.mask, sam_res.model_id, sam_res.iou_score

        fb_mask, fb_iou = _fallback_edge_guided_interactive_mask(
            self.full_source_u8, pts_px, lbl_list, box_px,
        )
        self._full_cache[cache_key] = fb_mask
        return fb_mask, "v3-edge-guided-interactive", fb_iou

    def get_crop(self, kind: str) -> FloatMask:
        if kind == "subject" and self.subject_matte_crop is not None:
            th, tw = self._target_hw()
            if self.subject_matte_crop.shape == (th, tw):
                return np.clip(self.subject_matte_crop, 0.0, 1.0).astype(np.float32)
        if kind == "background" and self.subject_matte_crop is not None:
            th, tw = self._target_hw()
            if self.subject_matte_crop.shape == (th, tw):
                return np.clip(1.0 - self.subject_matte_crop, 0.0, 1.0).astype(np.float32)
        return self._slice_to_crop(self.get_full(kind))
