"""Fine-grained 8-class AI semantic mask extraction for Local Masking 2.0.

Reuses locally installed SegFormer 19-class face parsing, MediaPipe multiclass
selfie/clothing segmentation, FaceMesh 468/478 anatomical polygons, BiRefNet
subject mattes, and Depth Anything V2 relative depth maps to synthesize clean,
ROI-consistent [0, 1] float32 masks for:
  1. face_skin  2. body_skin  3. hair      4. lips
  5. eyes       6. eyebrows   7. clothing  8. sky
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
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
from portrait_craft.retouch.interactive_masks import _fallback_edge_guided_interactive_mask
from portrait_craft.retouch.liquify import (
    DisplacementPatch,
    apply_displacement_single_remap,
    warp_mask_by_displacement,
)
from portrait_craft.retouch.sky_masks import _estimate_sky_mask_full
from portrait_craft.retouch.sky_masks import limit_sky_to_background as limit_sky_to_background
from portrait_craft.retouch.tonal_math import rgb_to_lab, smoothstep

if TYPE_CHECKING:
    from portrait_craft.ai_runtime.heavy_perception import SceneBackground, SceneParsingMaps
    from portrait_craft.ai_runtime.vision import FaceParsingMaps, HeavyAIVisionSuite

FloatMask = NDArray[np.float32]
_InteractiveResult = tuple[FloatMask, str, float]
_INTERACTIVE_CACHE_BYTES = 64 * 1024 * 1024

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

    scene_source_fn: Callable[[], RGBImage] | None = None
    _interactive_cache: OrderedDict[tuple[object, ...], _InteractiveResult] = field(
        default_factory=OrderedDict, init=False,
    )
    _scene_checked: bool = field(default=False, init=False)
    _scene_sky: FloatMask | None = field(default=None, init=False)

    @cached_property
    def scene_source(self) -> RGBImage | None:
        """Ungraded canvas for segmentation. Face parsing still needs the original crop."""
        if self.scene_source_fn is not None:
            # A loupe's displacement covers only the requested area. Estimating
            # a horizon, depth or garment from that partial warp changes the mask.
            return self.scene_source_fn()
        pixels = self.full_source_u8
        patch = self.face_displacement
        if pixels is None or patch is None:
            return pixels
        return apply_displacement_single_remap(
            pixels, patch.dx, patch.dy, patch.affected, bounds=patch.bounds,
        )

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
        if self.clothing_matte_fn is not None and self.scene_source is not None:
            self.clothing_matte_full = self.clothing_matte_fn(self.scene_source)
        return self.clothing_matte_full

    def _ensure_depth_full(self) -> FloatMask | None:
        if self.depth_map_full is not None:
            return self.depth_map_full
        if self.depth_map_fn is not None and self.scene_source is not None:
            self.depth_map_full = self.depth_map_fn(self.scene_source)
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
        if float(out.max()) <= 0.02 and self.subject_matte_full is not None and self.scene_source is not None:
            # Skin-color similarity fallback inside subject matte outside face skin
            subj = self.subject_matte_full
            if subj.shape == (fh, fw) and np.any(face_skin > 0.45):
                lab = rgb_to_lab(self.scene_source)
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

    def _predict_scene(self, *, include_sky: bool) -> SceneBackground | SceneParsingMaps | None:
        if self.vision_suite is None or self.scene_source is None:
            return None
        predict = getattr(self.vision_suite, "predict_scene_background", None)
        if callable(predict):
            return predict(
                self.scene_source,
                include_sky=include_sky,
                source_sha256=self.source_sha256 if self.scene_source is self.full_source_u8 else None,
            )
        return self.vision_suite.predict_scene_parsing(
            self.scene_source,
            source_sha256=self.source_sha256 if self.scene_source is self.full_source_u8 else None,
        )

    def predict_signboard(self, *, keep_sky: bool) -> FloatMask | None:
        """Share one scene pass between background cooling and a local sky edit."""
        scene = self._predict_scene(include_sky=keep_sky)
        if keep_sky:
            self._scene_checked = True
            self._scene_sky = scene.sky if scene is not None else None
        return scene.signboard if scene is not None else None

    def _build_sky_full(self) -> FloatMask:
        fw, fh = self.full_size
        if self.scene_source is None:
            return np.zeros((fh, fw), dtype=np.float32)
        if self._scene_checked:
            sky = self._scene_sky
            self._scene_sky = None
        else:
            scene = self._predict_scene(include_sky=True)
            sky = scene.sky if scene is not None else None
            del scene
        if sky is not None and sky.shape == (fh, fw):
            if self.subject_matte_full is not None and self.subject_matte_full.shape == (fh, fw):
                bg = np.subtract(1.0, self.subject_matte_full, dtype=np.float32)
                np.clip(bg, 0.0, 1.0, out=bg)
                np.multiply(sky, bg, out=bg)
                return np.clip(bg, 0.0, 1.0, out=bg)
            return np.ascontiguousarray(np.clip(sky, 0.0, 1.0), dtype=np.float32)
        return _estimate_sky_mask_full(
            self.scene_source,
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
        if (not points_norm and box_norm is None) or self.scene_source is None:
            return np.zeros((fh, fw), dtype=np.float32), "empty", 0.0

        # Two nearby clicks can be on opposite sides of a fine edge.
        # Never merge them by rounding to a normalized decimal grid.
        cache_key = (
            tuple((float(x), float(y)) for x, y in points_norm),
            tuple(int(label) for label in labels),
            tuple(box_norm) if box_norm is not None else None,
        )
        cached = self._interactive_cache.get(cache_key)
        if cached is not None:
            self._interactive_cache.move_to_end(cache_key)
            return cached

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

        sam_res = None
        if self.vision_suite is not None:
            sam_res = self.vision_suite.predict_interactive_mask(
                self.scene_source,
                points=pts_px,
                labels=lbl_list,
                box=box_px,
                source_sha256=self.source_sha256 if self.scene_source is self.full_source_u8 else None,
            )
        if sam_res is not None and sam_res.mask.shape == (fh, fw):
            result = (sam_res.mask, sam_res.model_id, sam_res.iou_score)
        else:
            mask, confidence = _fallback_edge_guided_interactive_mask(
                self.scene_source, pts_px, lbl_list, box_px,
            )
            result = (mask, "v3-edge-guided-interactive", confidence)

        # A stack can contain dozens of different point/box prompts. Keep
        # recent masks only while their full-resolution buffers fit.
        budget = _INTERACTIVE_CACHE_BYTES - result[0].nbytes
        if budget >= 0:
            cache = self._interactive_cache
            while len(cache) >= 8 or sum(entry[0].nbytes for entry in cache.values()) > budget:
                cache.popitem(last=False)
            cache[cache_key] = result
        return result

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
