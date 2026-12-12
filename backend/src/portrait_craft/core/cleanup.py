"""Source-bound local removal layers. Only an inpainting model sees the context crop."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from portrait_craft.core.edit_settings import BrushStroke
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.brush import paint_mask
from portrait_craft.retouch.face import AnalyzedFace, Mask, RGBImage
from portrait_craft.retouch.pose import BodyPose

Target = Literal["object", "bystander"]
Box = tuple[int, int, int, int]
Outline = list[list[tuple[float, float]]]


@dataclass
class Removal:
    pixels: RGBImage
    mask: Mask
    model: str
    fraction: float


def _check_faces(
    mask: Mask, faces: list[Box], target: Target, *, after: bool = False,
) -> None:
    h, w = mask.shape
    largest = max(((right - left) * (bottom - top) for left, top, right, bottom in faces), default=0)
    for left, top, right, bottom in faces:
        fw, fh = max(1, right - left), max(1, bottom - top)
        pad = max(3, round(max(fw, fh) * 0.24))
        region = mask[max(top - pad, 0):bottom + pad, max(left - pad, 0):right + pad]
        if not np.any(region):
            continue
        if after:
            raise ValueError("消除区域出现或残留人脸，已丢弃结果。")
        if target != "bystander" or fw * fh > min(largest * 0.36, w * h * 0.008):
            raise ValueError("选区触及受保护的人脸，请避开人物面部。")
        # A small, fully enclosed background face must be part of a whole-person removal.
        torso = mask[bottom:bottom + 3 * fh, left:right]
        if (not np.all(region) or torso.shape[0] < 3 * fh
                or not np.all(np.mean(torso > 0, axis=1) >= 0.75)):
            raise ValueError("只能完整移除远处路人，请涂满头部和身体，不能单独修改脸部。")


def _boxes(faces: list[AnalyzedFace], x: int = 0, y: int = 0) -> list[Box]:
    return [(left + x, top + y, right + x, bottom + y) for left, top, right, bottom in (face.bounds for face in faces)]


def match_face_indices(
    before: list[AnalyzedFace], after: list[AnalyzedFace], indices: list[int],
) -> list[int]:
    """Attach individual adjustments only to a unique, overlapping face on the same source."""
    def overlaps(a: Box, b: Box) -> bool:
        x, y, r, d = a
        u, v, s, t = b
        intersection = max(0, min(r, s) - max(x, u)) * max(0, min(d, t) - max(y, v))
        union = (r - x) * (d - y) + (s - u) * (t - v) - intersection
        return intersection > 0.50 * union

    mapped: list[int] = []
    for index in indices:
        matches = [
            j for j, face in enumerate(after)
            if 0 <= index < len(before) and overlaps(before[index].bounds, face.bounds)
        ]
        if len(matches) != 1 or sum(overlaps(face.bounds, after[matches[0]].bounds) for face in before) != 1:
            raise ValueError(f"无法确认第 {index + 1} 张脸的逐人精修归属，请调整选区或先清除该脸的单独设置。")
        mapped.append(matches[0])
    return mapped


def selection_view(pixels: RGBImage) -> RGBImage:
    """Bound per-instance matte memory even for a group shot on a large sensor."""
    h, w = pixels.shape[:2]
    scale = min(1.0, 1280 / max(w, h))
    if scale == 1:
        return pixels
    return cv2.resize(pixels, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def selection_outline(matte: np.ndarray, point: tuple[int, int] | None = None) -> Outline:
    """Vectorise connected foreground and holes for the same even-odd fill in the editor and export."""
    h, w = matte.shape
    mask = (matte >= 0.5).astype(np.uint8)
    if point is not None:
        _, labels = cv2.connectedComponents(mask)
        label = labels[point[1], point[0]]
        if not label:
            return []
        mask = (labels == label).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rings: Outline = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:16]:
        if cv2.contourArea(contour) < 5:
            continue
        epsilon = 0.75
        poly = cv2.approxPolyDP(contour, epsilon, True)
        while len(poly) > 1024:
            epsilon *= 1.5
            poly = cv2.approxPolyDP(contour, epsilon, True)
        if len(poly) >= 3:
            rings.append([(int(x) / max(1, w - 1), int(y) / max(1, h - 1)) for x, y in poly[:, 0]])
    return rings


def body_outlines(bodies: list[BodyPose]) -> list[Outline]:
    outlines = []
    for body in bodies:
        if body.segmentation is None:
            continue
        rings = selection_outline(body.segmentation)
        if rings:
            outlines.append(rings)
    return outlines


def selection_mask(
    size: tuple[int, int], strokes: list[BrushStroke], outline: Outline | None = None, expand: float = 0,
) -> Mask:
    """Apply margin before manual corrections so erasures are respected."""
    w, h = size
    alpha = np.zeros((h, w), dtype=np.float32)
    if outline:
        paths = [np.rint(np.asarray(ring) * (w - 1, h - 1)).astype(np.int32) for ring in outline]
        cv2.fillPoly(alpha, paths, 1.0)
        radius = round(expand * min(w, h))
        if radius > 0:
            cv2.polylines(alpha, paths, True, 1.0, thickness=2 * radius)
    # For a freehand-only selection, expand the painted radius, never the eraser.
    hard_brushes = [
        s.model_copy(update={
            "feather": 0, "flow": 1,
            "size": s.size + (2 * expand if not outline and s.mode == "paint" else 0),
        })
        for s in strokes
    ]
    paint_mask(alpha, hard_brushes, size)
    return (alpha >= 0.5).astype(np.uint8) * 255


def remove_local(
    source: RGBImage, previous: Mask, strokes: list[BrushStroke], target: Target,
    analyze: Callable[[RGBImage], list[AnalyzedFace]],
    inpaint: Callable[[RGBImage, Mask], tuple[RGBImage, str] | None],
    *,
    outline: Outline | None = None,
    expand: float = 0,
) -> Removal:
    h, w = source.shape[:2]
    mask = selection_mask((w, h), strokes, outline, expand)
    area = cv2.countNonZero(mask)
    if area < 8:
        raise ValueError("请先涂抹需要消除的路人或杂物。")
    x, y, width, height = cv2.boundingRect(mask)
    if area > w * h * 0.10 or width * height > w * h * 0.22 or width > w * 0.65 or height > h * 0.65:
        raise ValueError("单次最多消除画面 10%，请只涂抹一个局部目标。")
    combined = cv2.bitwise_or(mask, previous)
    if cv2.countNonZero(combined) > w * h * 0.15:
        raise ValueError("这张照片累计消除范围超过 15%，请先撤销部分消除。")
    pad = max(16, round(max(width, height) * 0.48))
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(w, x + width + pad), min(h, y + height + pad)
    if (right - left) * (bottom - top) > w * h * 0.60:
        # Avoid feeding a whole photograph even on a small canvas.
        pad = max(1, round(min(width, height) * 0.25))
        left, top = max(0, x - pad), max(0, y - pad)
        right, bottom = min(w, x + width + pad), min(h, y + height + pad)
    crop = source[top:bottom, left:right].copy()
    local = mask[top:bottom, left:right].copy()
    faces = _boxes(analyze(source)) + _boxes(analyze(crop), left, top)
    _check_faces(mask, faces, target)
    prediction = inpaint(crop.copy(), local.copy())
    if prediction is None:
        raise ValueError("本机 AI 消除不可用，请在模型中心安装或检查 LaMa / MI-GAN。")
    filled, model = prediction
    if filled.shape != crop.shape or filled.dtype != np.uint8:
        raise ValueError("模型返回的消除区域尺寸或格式有误。")
    inside = local > 0
    edge = cv2.distanceTransform(local, cv2.DIST_L2, 3)
    weight = np.minimum(1.0, edge[inside] / max(1.5, min(w, h) * 0.0015))[:, None]
    crop[inside] = np.rint(crop[inside] * (1 - weight) + filled[inside] * weight).astype(np.uint8)
    if np.array_equal(crop, source[top:bottom, left:right]):
        raise ValueError("模型未产生有效改动，请调整涂抹范围。")
    pixels = source.copy()
    pixels[top:bottom, left:right] = crop
    _check_faces(mask, _boxes(analyze(crop), left, top) + _boxes(analyze(pixels)), target, after=True)
    return Removal(pixels, combined, model, area / (w * h))


class CleanupStore:
    """Immutable sparse PNGs keyed by both source bytes and layer bytes, independent of the LRU."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def _key(source_sha: str, data: bytes) -> str:
        return hashlib.sha256(source_sha.encode("ascii") + data).hexdigest()

    def persist(self, source_sha: str, removal: Removal) -> str:
        rgba = np.zeros((*removal.mask.shape, 4), np.uint8)
        inside = removal.mask > 0
        rgba[inside, :3] = removal.pixels[inside]
        rgba[..., 3] = removal.mask
        stream = BytesIO()
        Image.fromarray(rgba).save(stream, "PNG", compress_level=3)
        data = stream.getvalue()
        key = self._key(source_sha, data)
        self.root.mkdir(exist_ok=True, parents=True)
        temp = self.root / f".{uuid4().hex}.tmp"
        temp.write_bytes(data)
        temp.replace(self.root / f"{key}.png")
        return key

    def verify(self, key: str, source_sha: str) -> bytes:
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("无效的 AI 消除图层。")
        try:
            data = (self.root / f"{key}.png").read_bytes()
        except OSError as exc:
            raise ValueError("找不到 AI 消除图层，请恢复图层文件或撤销消除。") from exc
        if self._key(source_sha, data) != key:
            raise ValueError("AI 消除图层损坏或原片不匹配，已停止处理。")
        return data

    def apply(self, base: WorkingImage, key: str, source_sha: str) -> tuple[WorkingImage, Mask]:
        data = self.verify(key, source_sha)
        with Image.open(BytesIO(data)) as img:
            if img.size != base.size or img.mode != "RGBA":
                raise ValueError("AI 消除图层与原片尺寸不一致。")
            rgba = np.asarray(img)
        mask = rgba[..., 3].copy()
        inside = mask > 0
        if np.count_nonzero(inside) > mask.size * 0.15:
            raise ValueError("AI 消除图层超过画面 15%。")
        pixels = base.rgb.copy()
        pixels[inside] = rgba[inside, :3].astype(np.float32) / 255
        return WorkingImage(pixels), mask
