"""Preview & ROI cache entries, geometry/Stage-1 signatures, and ROI halo helpers."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
import threading
from base64 import b64encode
from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.ai_runtime.cache import AssetMapCache, new_preview_cache
from portrait_craft.ai_runtime.matte_source import MatteSource
from portrait_craft.core.edit_settings import PREVIEW_MAX_EDGE, Framing, FreqSepSoloView
from portrait_craft.core.framing import Frame
from portrait_craft.core.models import (
    FaceDetectionSummary,
    FaceDiagnostic,
    LayerPlan,
    PresetConfig,
    PreviewCropRect,
    PreviewFaceRegion,
    build_geometry_strength_signature,
    has_active_body_geometry,
)
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.body import BodyRetouchResult
from portrait_craft.retouch.clothing import SemanticMatte
from portrait_craft.retouch.engine import CachedFaceCrop, WhiteningCurve, face_crop_bounds
from portrait_craft.retouch.face import AnalyzedFace, RGBImage
from portrait_craft.retouch.freq_sep import estimate_freq_sep_roi_halo
from portrait_craft.retouch.geometry import face_geometry_strength
from portrait_craft.retouch.identity import (
    FaceEmbedder,
    SessionPhotoFaces,
    cluster_session_identities,
    extract_photo_identities,
)
from portrait_craft.retouch.liquify import (
    DisplacementPatch,
    apply_displacement_single_remap,
    estimate_liquify_roi_halo,
)
from portrait_craft.retouch.local_masks import estimate_local_masks_roi_halo
from portrait_craft.retouch.pose import BodyPose
from portrait_craft.retouch.pro_color import defringe_is_active
from portrait_craft.retouch.relight import relight_is_active
from portrait_craft.retouch.restore import restore_is_active
from portrait_craft.retouch.skin_layers import NeutralGrayCache
from portrait_craft.retouch.skin_tone import (
    SkinToneMetrics,
    adaptive_whitening_gains,
    classify_ita_tier,
    compute_ita_metrics,
)
from portrait_craft.retouch.tonal_math import rgb_to_lab

_PREVIEW_MAX_EDGE = PREVIEW_MAX_EDGE
_ROI_MAX_EDGE = 2200


@dataclass(slots=True)
class PreviewRender:
    before: Image.Image
    after: Image.Image
    faces: int
    face_regions: list[PreviewFaceRegion]
    bodies: int
    body_face_indices: list[int | None]
    source_size: tuple[int, int]
    framed_size: tuple[int, int] = (0, 0)
    roi_box: tuple[int, int, int, int] | None = None
    full_resolution_roi: bool = False
    face_diagnostics: list[FaceDiagnostic] = field(default_factory=list)
    clothing_coverage: float | None = None
    clothing_mask: Image.Image | None = None
    portrait_mask: Image.Image | None = None
    local_mask: Image.Image | None = None
    semantic_mask: str | None = None
    semantic_mask_key: str | None = None


@dataclass(frozen=True, slots=True)
class _PreviewGeometry:
    key: tuple[Any, ...]
    faces: list[AnalyzedFace]
    displacement: DisplacementPatch | None
    restored_source: RGBImage | None


class _FaceCropCache(OrderedDict[tuple[object, ...], CachedFaceCrop]):
    """Keep native zoom crops from monopolizing unified memory.

    Only count the crop and mask. Parsing maps are shared with the photo's
    perception cache, and do not multiply with slider positions.
    """

    max_bytes = 32 * 1024**2
    max_items = 24

    def __setitem__(self, key: tuple[object, ...], item: CachedFaceCrop) -> None:
        if item.image.nbytes + item.working_mask.nbytes > self.max_bytes:
            self.pop(key, None)
            return
        super().__setitem__(key, item)
        self.move_to_end(key)
        total = sum(value.image.nbytes + value.working_mask.nbytes for value in self.values())
        while len(self) > self.max_items or total > self.max_bytes:
            _, evicted = self.popitem(last=False)
            total -= evicted.image.nbytes + evicted.working_mask.nbytes


@dataclass(slots=True)
class _PreviewCacheEntry:
    """Cached 1440px decode + face/body inspection + lazy semantic mattes for snappy editing."""

    before: WorkingImage
    view: Image.Image
    native_size: tuple[int, int]
    face_summary: FaceDetectionSummary
    analyzed_faces: list[AnalyzedFace]
    base_face_metrics: list[SkinToneMetrics]
    original_view: Image.Image | None = None
    matte_source: MatteSource | None = None
    subject_matte: NDArray[np.float32] | None = None
    subject_geometry_key: tuple[Any, ...] | None = None
    clothing_matte: SemanticMatte | None = None
    clothing_geometry_key: tuple[Any, ...] | None = None
    pre_subject_matte: NDArray[np.float32] | None = None
    pre_clothing_matte: SemanticMatte | None = None
    depth_map: NDArray[np.float32] | None = None
    depth_geometry_key: tuple[Any, ...] | None = None
    surface_normals: NDArray[np.float32] | None = None
    surface_normals_geometry_key: tuple[Any, ...] | None = None
    source_sha256: str | None = None
    atmospheric_light: tuple[float, float, float] | None = None
    stage1_sig: tuple[Any, ...] | None = None
    stage1_retouched: WorkingImage | None = None
    stage1_layers: list[LayerPlan] | None = None
    stage1_geom_outputs: dict[str, Any] | None = None
    stage1_pre_restored: bool = False
    stage1_restored_u8: RGBImage | None = None
    semantic_geometry: _PreviewGeometry | None = None
    semantic_pack: tuple[tuple[Any, ...], Image.Image] | None = None
    analyzed_bodies: list[BodyPose] = field(default_factory=list)
    background_luma: float | None = None
    face_crop_cache: _FaceCropCache = field(default_factory=_FaceCropCache)
    perception_cache: dict[tuple[object, ...], Any] = field(default_factory=dict)
    framed_before_cache: tuple[str, Image.Image] | None = None
    preview_maps: AssetMapCache = field(default_factory=new_preview_cache)
    lock: threading.RLock = field(default_factory=threading.RLock)


@dataclass(slots=True)
class _FullResCacheEntry:
    """Cached native-resolution decode, landmarks, body poses & face-crop LRU for 1:1/2:1 ROI."""

    before: WorkingImage
    view: Image.Image
    source_u8: RGBImage
    face_summary: FaceDetectionSummary
    analyzed_faces: list[AnalyzedFace]
    bodies: list[BodyPose]
    background_luma: float
    base_face_metrics: list[SkinToneMetrics]
    original_view: Image.Image | None = None
    face_crop_cache: _FaceCropCache = field(default_factory=_FaceCropCache)
    perception_cache: dict[tuple[object, ...], Any] = field(default_factory=dict)
    body_cache: OrderedDict[tuple[object, ...], BodyRetouchResult] = field(default_factory=OrderedDict)
    gray_layer_cache: NeutralGrayCache = field(default_factory=OrderedDict)
    retouch_roi_cache: OrderedDict[tuple[object, ...], WorkingImage] = field(default_factory=OrderedDict)
    retouch_roi_geom_cache: OrderedDict[tuple[object, ...], dict[str, Any]] = field(default_factory=OrderedDict)
    subject_matte: NDArray[np.float32] | None = None
    subject_geometry_key: tuple[Any, ...] | None = None
    clothing_matte: SemanticMatte | None = None
    clothing_geometry_key: tuple[Any, ...] | None = None
    pre_subject_matte: NDArray[np.float32] | None = None
    pre_clothing_matte: SemanticMatte | None = None
    depth_map: NDArray[np.float32] | None = None
    depth_geometry_key: tuple[Any, ...] | None = None
    surface_normals: NDArray[np.float32] | None = None
    surface_normals_geometry_key: tuple[Any, ...] | None = None
    source_sha256: str | None = None
    body_skin_small: NDArray[np.float32] | None = None
    atmospheric_light: tuple[float, float, float] | None = None
    restored: tuple[tuple[str, float, float], _FullResCacheEntry] | None = None
    restore_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    preview_maps: AssetMapCache = field(default_factory=new_preview_cache)
    lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def base_buffer_bytes(self) -> int:
        total = self.before.rgb.nbytes + self.source_u8.nbytes + self.view.width * self.view.height * 4
        return total + (self.restored[1].base_buffer_bytes if self.restored else 0)


def _compute_face_metrics(array: RGBImage, faces: list[AnalyzedFace]) -> list[SkinToneMetrics]:
    metrics: list[SkinToneMetrics] = []
    for face in faces:
        cx0, cy0, cx1, cy1 = face_crop_bounds(face, array.shape)
        if cx1 <= cx0 or cy1 <= cy0:
            metrics.append(SkinToneMetrics(l_med=65.0, a_med=10.0, b_med=15.0, ita_deg=45.0))
            continue
        lab = rgb_to_lab(array[cy0:cy1, cx0:cx1])
        metrics.append(compute_ita_metrics(lab, face.skin_mask[cy0:cy1, cx0:cx1]))
    return metrics


def _build_face_diagnostics(
    regions: list[PreviewFaceRegion],
    base_metrics: list[SkinToneMetrics],
    preset: PresetConfig,
    whitening_curves: dict[int, WhiteningCurve] | None = None,
    neutral_gray_maps: dict[int, str] | None = None,
) -> list[FaceDiagnostic]:
    # A tile is in the original face box. Never project it into a rotated,
    # clipped, or warped face using just the new bounding rectangle.
    if neutral_gray_maps and (preset.adjustments.framing != Framing() or _geometry_is_active(preset)):
        neutral_gray_maps = None
    overrides = {edit.face_index: edit.overrides for edit in preset.face_edits}
    diagnostics: list[FaceDiagnostic] = []
    for region in regions:
        idx = region.face_index
        if idx >= len(base_metrics):
            continue
        metrics = base_metrics[idx]
        local = overrides.get(idx)
        raw_white = local.skin_whitening if (local is not None and local.skin_whitening is not None) else preset.strengths.skin_whitening
        eff_white = min(0.25, raw_white) if preset.child_safe else raw_white
        gain_factor, _, _, _ = adaptive_whitening_gains(metrics, eff_white if eff_white > 0 else 0.5)
        tier, hint = classify_ita_tier(metrics, child_safe=preset.child_safe)
        curve = whitening_curves.get(idx) if whitening_curves else None
        diagnostics.append(
            FaceDiagnostic(
                face_index=idx,
                box=region,
                l_med=round(metrics.l_med, 1),
                ita_deg=round(metrics.ita_deg, 1),
                skin_tone_tier=tier,  # type: ignore[arg-type]
                whitening_hint=hint,
                effective_whitening_gain=round(gain_factor, 2),
                whitening_curve=curve.offsets if curve else None,
                whitening_group_lift=curve.group_lift if curve and not preset.child_safe else None,
                child_safe=preset.child_safe,
                neutral_gray_map=neutral_gray_maps.get(idx) if neutral_gray_maps else None,
                vivid_face_light=preset.look == "vivid",
            )
        )
    return diagnostics


def _fit_axis_with_padding(
    req0: int,
    req1: int,
    axis_limit: int,
    default_pad: int,
    max_total: int,
) -> tuple[int, int]:
    """Expand a requested axis span by up to default_pad on each side without clipping req0..req1."""
    span = max(1, req1 - req0)
    if span >= max_total:
        return req0, req1
    pad_budget = min(default_pad * 2, max_total - span)
    left_pad = min(req0, pad_budget // 2)
    right_pad = min(axis_limit - req1, pad_budget - left_pad)
    extra_left = min(req0 - left_pad, pad_budget - left_pad - right_pad)
    return req0 - left_pad - extra_left, req1 + right_pad


def _resolve_framed_roi(
    framed_size: tuple[int, int],
    crop_rect: PreviewCropRect | None,
) -> tuple[int, int, int, int]:
    """Compute a padded native-pixel rectangle inside framed space without clipping requested bounds."""
    fw, fh = framed_size
    if crop_rect is None:
        rw = min(fw, 1440)
        rh = min(fh, 1080)
        x0 = max(0, (fw - rw) // 2)
        y0 = max(0, (fh - rh) // 2)
        return x0, y0, x0 + rw, y0 + rh

    req_w = max(16.0, crop_rect.width * fw)
    req_h = max(16.0, crop_rect.height * fh)
    req_x = max(0.0, min(fw - 1.0, crop_rect.x * fw))
    req_y = max(0.0, min(fh - 1.0, crop_rect.y * fh))

    req_x0 = max(0, int(math.floor(req_x)))
    req_y0 = max(0, int(math.floor(req_y)))
    req_x1 = min(fw, int(math.ceil(req_x + req_w)))
    req_y1 = min(fh, int(math.ceil(req_y + req_h)))
    if req_x1 <= req_x0:
        req_x1 = min(fw, req_x0 + 1)
    if req_y1 <= req_y0:
        req_y1 = min(fh, req_y0 + 1)

    pad_x = int(math.ceil(min(280.0, max(48.0, req_w * 0.25))))
    pad_y = int(math.ceil(min(280.0, max(48.0, req_h * 0.25))))
    fx0, fx1 = _fit_axis_with_padding(req_x0, req_x1, fw, pad_x, _ROI_MAX_EDGE)
    fy0, fy1 = _fit_axis_with_padding(req_y0, req_y1, fh, pad_y, _ROI_MAX_EDGE)
    return fx0, fy0, fx1, fy1


def _roi_halo_pixels(
    preset: PresetConfig,
    source_size: tuple[int, int],
    *,
    freq_sep_view: FreqSepSoloView = "composite",
    local_mask_layer_id: str | None = None,
) -> int:
    w, h = source_size
    halo = 0
    if relight_is_active(preset.adjustments.relight):
        # Include the depth gradient, key-light occlusion and final EV smoothing
        # around the requested crop. Otherwise, edges reflect into the light.
        halo = max(20, int(math.ceil(min(w, h) * 0.082)))
    if preset.adjustments.background_blur > 0:
        scale = 0.018 if preset.adjustments.background_blur_mode == "depth_3d" else 0.015
        sigma = min(80.0, max(1.2, min(w, h) * scale * preset.adjustments.background_blur))
        halo = max(halo, int(math.ceil(sigma * 3.5)) + 12)
    backdrop = preset.adjustments.backdrop
    if backdrop.replace_mode != "none":
        bg_sigma = max(4.0, min(32.0, min(w, h) * 0.016))
        halo = max(halo, int(math.ceil(bg_sigma * 3.0)) + 16)
    if backdrop.cleanup_strength > 1e-4:
        broad_sig = max(12.0, min(96.0, min(w, h) * 0.055))
        halo = max(halo, int(math.ceil(broad_sig * 2.5)) + 16)
    if backdrop.edge_extend > 1e-4:
        edge_sig = max(8.0, min(48.0, min(w, h) * 0.025))
        halo = max(halo, int(math.ceil(edge_sig * 2.5)) + 16)
    detail = preset.adjustments.detail
    if detail.clarity != 0:
        radius = max(2.0, min(w, h) * 0.004)
        halo = max(halo, int(math.ceil(radius * 3.5)) + 8)
    if detail.sharpening > 0 or detail.noise_reduction > 0:
        halo = max(halo, 16)
    if defringe_is_active(preset.adjustments.defringe):
        halo = max(halo, 32)
    if abs(preset.adjustments.dehaze) > 1e-4:
        halo = max(halo, min(80, max(24, int(math.ceil(min(w, h) * 0.02)))))
    if preset.adjustments.liquify_strokes:
        halo = max(halo, estimate_liquify_roi_halo(preset.adjustments.liquify_strokes, source_size))
    fs_halo = estimate_freq_sep_roi_halo(
        preset.adjustments.frequency_separation,
        source_size,
        solo_view=freq_sep_view,
    )
    if fs_halo > 0:
        halo = max(halo, fs_halo)
    local_halo = estimate_local_masks_roi_halo(
        preset.adjustments.local_adjustments, source_size, preview_layer_id=local_mask_layer_id,
    )
    if local_halo > 0:
        halo = max(halo, local_halo)
    return min(480, halo)


def _geometry_is_active(preset: PresetConfig) -> bool:
    if preset.adjustments.liquify_strokes:
        return True
    if preset.child_safe:
        return False
    strengths_list = [
        preset.strengths,
        *(
            preset.strengths.model_copy(update=edit.overrides.strength_updates())
            for edit in preset.face_edits
        ),
    ]
    for s in strengths_list:
        if s.allow_face_reshape and face_geometry_strength(s) > 0:
            return True
        if has_active_body_geometry(s):
            return True
    return False


def _geometry_signature(preset: PresetConfig) -> tuple[Any, ...]:
    """Build a comparable key for retouch parameters that warp the subject silhouette."""
    manual_liquify = tuple(
        (st.mode, st.radius, st.strength, tuple(st.points))
        for st in preset.adjustments.liquify_strokes
    )
    manual_freeze = tuple(
        (
            st.mode,
            st.size,
            st.feather,
            st.flow,
            tuple(st.points),
            tuple(st.pressures) if st.pressures is not None else None,
        )
        for st in preset.adjustments.liquify_freeze_strokes
    )
    geometry = (
        build_geometry_strength_signature(preset),
        manual_liquify,
        manual_freeze,
    )
    # Segmentation sees the original until geometry is enabled. A displaced
    # canvas is restored first, so different restore settings must not share
    # clothing, depth, normals or packed WebGL masks.
    restore = preset.adjustments.restore
    if restore_is_active(restore) and _geometry_is_active(preset):
        return (*geometry, restore.mode, restore.strength, restore.detail_preserve)
    return geometry


def build_stage1_retouch_signature(preset: PresetConfig) -> tuple[Any, ...]:
    """Cache only the inputs consumed *before* color_grade_precision."""
    # Vivid also applies warmth locally before the global grade. Global
    # highlights can activate neural reconstruction of clipped pixels.
    grade_only = {"highlight_recovery"}
    if preset.look != "vivid":
        grade_only.add("warmth_shift")
    highlights = preset.adjustments.color.highlights
    return (
        preset.look,
        preset.child_safe,
        highlights if highlights <= -20.0 else None,
        preset.strengths.model_dump_json(exclude=grade_only),
        tuple((e.face_index, e.overrides.model_dump_json()) for e in preset.face_edits),
        (
            preset.adjustments.restore.model_dump_json()
            if restore_is_active(preset.adjustments.restore)
            else ""
        ),
        preset.adjustments.facial_details.model_dump_json(),
        preset.adjustments.mask_corrections.model_dump_json(),
        tuple(
            (
                st.mode,
                st.radius,
                st.feather,
                st.flow,
                st.range,
                tuple(st.points),
                tuple(st.pressures) if st.pressures is not None else None,
            )
            for st in preset.adjustments.dodge_burn_strokes
        ),
        tuple(
            (st.mode, st.radius, st.strength, tuple(st.points))
            for st in preset.adjustments.liquify_strokes
        ),
        tuple(
            (
                st.mode,
                st.size,
                st.feather,
                st.flow,
                tuple(st.points),
                tuple(st.pressures) if st.pressures is not None else None,
            )
            for st in preset.adjustments.liquify_freeze_strokes
        ),
    )


def _invoke_subject_matte(
    masker: Any,
    image: RGBImage,
    *,
    source_sha256: str | None = None,
    matte_source: MatteSource | None = None,
) -> NDArray[np.float32]:
    """Only pass source information accepted by the configured masker."""
    kwargs: dict[str, Any] = {}
    if source_sha256 is not None or matte_source is not None:
        with contextlib.suppress(TypeError, ValueError):
            params = inspect.signature(masker.matte).parameters
            if matte_source is not None and "matte_source" in params:
                kwargs["matte_source"] = matte_source
            if source_sha256 is not None and ("source_sha256" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )):
                kwargs["source_sha256"] = source_sha256
    return masker.matte(image, **kwargs)


def _invoke_clothing_matte(
    segmenter: Any,
    image: RGBImage,
    *,
    include_body_skin: bool = False,
    source_sha256: str | None = None,
) -> SemanticMatte:
    """Pass `include_body_skin` and `source_sha256` safely based on the segmenter's signature."""
    kwargs: dict[str, Any] = {}
    with contextlib.suppress(TypeError, ValueError):
        params = inspect.signature(segmenter.matte).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if include_body_skin and ("include_body_skin" in params or has_var_kw):
            kwargs["include_body_skin"] = True
        if source_sha256 is not None and ("source_sha256" in params or has_var_kw):
            kwargs["source_sha256"] = source_sha256
        return segmenter.matte(image, **kwargs)
    if include_body_skin:
        return segmenter.matte(image, include_body_skin=True)
    return segmenter.matte(image)


@dataclass(slots=True)
class SessionPhotoPreview:
    """Small cross-photo features only. Never retain the decoded image or its masks."""

    input_path: str
    identities: SessionPhotoFaces
    regions: list[PreviewFaceRegion]


def extract_session_photo(
    raw: str, key: str, entry: _PreviewCacheEntry, embedder: FaceEmbedder,
) -> SessionPhotoPreview:
    arr = np.asarray(entry.view, dtype=np.uint8)
    vw, vh = entry.view.size
    identities = extract_photo_identities(key, arr, entry.analyzed_faces, embedder=embedder)
    regions = [
        PreviewFaceRegion(
            face_index=face_index,
            x=region["x"] / max(1, vw),
            y=region["y"] / max(1, vh),
            width=region["width"] / max(1, vw),
            height=region["height"] / max(1, vh),
        )
        for face_index, region in enumerate(entry.face_summary.subject_regions)
    ]
    return SessionPhotoPreview(raw, identities, regions)


def build_session_identities_response(
    photos: list[SessionPhotoPreview],
    *,
    similarity_threshold: float,
) -> dict[str, Any]:
    """Cluster compact session features into the API response."""
    clustered = cluster_session_identities(
        [photo.identities for photo in photos], similarity_threshold=similarity_threshold,
    )
    photos_payload: list[dict[str, Any]] = []
    for photo in photos:
        raw, key, regions = photo.input_path, photo.identities.photo_id, photo.regions
        items = clustered.assignments.get(key, [])
        faces_payload = [
            {
                "face_index": item.face_index,
                "person_id": item.person_id,
                "person_label": item.person_label,
                "similarity": item.similarity,
                "l_med": round(item.skin_metrics.l_med, 2),
                "ita_deg": round(item.skin_metrics.ita_deg, 2),
                "box": regions[item.face_index].model_dump(mode="json") if item.face_index < len(regions) else None,
            }
            for item in items
        ]
        photos_payload.append({"input_path": raw, "path": key, "faces": faces_payload})

    clusters_payload = [
        {
            "person_id": c.person_id,
            "person_label": c.person_label,
            "occurrences": c.occurrences,
            "target_l_med": c.target_l_med,
            "target_a_med": c.target_a_med,
            "target_b_med": c.target_b_med,
            "target_ita_deg": c.target_ita_deg,
        }
        for c in clustered.clusters
    ]
    return {"photos": photos_payload, "clusters": clusters_payload}


def preview_semantic_mask_key(entry: _PreviewCacheEntry, preset: PresetConfig, epoch: int) -> str:
    return semantic_mask_key_for_geometry(entry, _geometry_signature(preset), preset.adjustments.framing, epoch)


def semantic_mask_key_for_geometry(
    entry: _PreviewCacheEntry, geometry: tuple[Any, ...], framing: Framing, epoch: int,
) -> str:
    identity = (epoch, entry.source_sha256, geometry, framing.model_dump_json())
    return sha256(repr(identity).encode("utf-8")).hexdigest()


def build_packed_semantic_mask_b64(
    entry: _PreviewCacheEntry,
    framing: Framing,
    subject_masker: Any,
    clothing_segmenter: Any,
    geometry_key: tuple[Any, ...],
    *,
    max_edge: int = 320,
    reuse_source_matte: bool = False,
) -> str | None:
    """Build a compact ~10KB packed RGB PNG mask (R=Subject, G=Clothing, B=Skin) aligned with framing."""
    try:
        with entry.lock:
            cached = entry.semantic_pack
            geometry = entry.semantic_geometry
            cached_subj = (
                entry.subject_matte
                if entry.subject_matte is not None and entry.subject_geometry_key == geometry_key
                else None
            )
            cached_cloth = (
                entry.clothing_matte.clothing
                if entry.clothing_matte is not None and entry.clothing_geometry_key == geometry_key
                else None
            )
        if cached is not None and cached[0] == geometry_key:
            packed_image = cached[1]
        else:
            if geometry is not None and geometry.key != geometry_key:
                # A delayed request for a superseded preview must not be
                # satisfied with the newer preview's geometry.
                return None
            faces = geometry.faces if geometry is not None else entry.analyzed_faces
            patch = geometry.displacement if geometry is not None else None
            vw, vh = entry.view.size
            scale = min(1.0, float(max_edge) / float(max(1, vw, vh)))
            sw = max(8, int(round(vw * scale)))
            sh = max(8, int(round(vh * scale)))
            source = geometry.restored_source if geometry is not None else None
            if source is None:
                source = np.asarray(entry.view, dtype=np.uint8)
            if patch is not None and (cached_subj is None or cached_cloth is None):
                source = apply_displacement_single_remap(
                    source, patch.dx, patch.dy, patch.affected, bounds=patch.bounds,
                )
            small_u8 = cv2.resize(
                source,
                (sw, sh),
                interpolation=cv2.INTER_AREA,
            )

            # Build an unwarped subject matte once on the fit source. Feeding
            # the 320px packing thumbnail back to the model would miss the
            # source cache and repeat inference on the first shadow change.
            if cached_subj is None and reuse_source_matte and patch is None:
                with entry.lock:
                    if entry.pre_subject_matte is None:
                        entry.pre_subject_matte = _invoke_subject_matte(
                            subject_masker, source,
                            source_sha256=entry.source_sha256, matte_source=entry.matte_source,
                        )
                    cached_subj = entry.pre_subject_matte

            # R channel: Subject matte (reuse cached matte when available)
            if cached_subj is not None:
                subj = cv2.resize(
                    np.clip(cached_subj, 0.0, 1.0).astype(np.float32),
                    (sw, sh),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                subj = np.clip(subject_masker.matte(small_u8), 0.0, 1.0).astype(np.float32)

            # G channel: Clothing matte (reuse cached or fast-extract if model available)
            if cached_cloth is not None:
                cloth = cv2.resize(
                    np.clip(cached_cloth, 0.0, 1.0).astype(np.float32),
                    (sw, sh),
                    interpolation=cv2.INTER_AREA,
                )
            elif getattr(clothing_segmenter, "available", False):
                cloth = np.clip(clothing_segmenter.matte(small_u8).clothing, 0.0, 1.0).astype(np.float32)
            else:
                cloth = np.zeros((sh, sw), dtype=np.float32)

            # B channel: Merged face skin mask
            if faces:
                merged_skin = np.maximum.reduce([face.skin_mask for face in faces])
                skin = (
                    cv2.resize(merged_skin, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
                    / 255.0
                )
            else:
                skin = np.zeros((sh, sw), dtype=np.float32)

            packed = np.stack(
                [
                    np.rint(np.clip(subj, 0.0, 1.0) * 255.0).astype(np.uint8),
                    np.rint(np.clip(cloth, 0.0, 1.0) * 255.0).astype(np.uint8),
                    np.rint(np.clip(skin, 0.0, 1.0) * 255.0).astype(np.uint8),
                ],
                axis=-1,
            )
            packed_image = Image.fromarray(packed, mode="RGB")
            with entry.lock:
                entry.semantic_pack = (geometry_key, packed_image)

        small_frame = Frame.create(packed_image.size, framing)
        aligned = small_frame.apply(packed_image)
        buf = BytesIO()
        aligned.save(buf, format="PNG", optimize=True)
        return f"data:image/png;base64,{b64encode(buf.getvalue()).decode('ascii')}"
    except Exception:
        return None




