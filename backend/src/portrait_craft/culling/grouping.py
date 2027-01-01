"""Perceptual visual signatures, burst grouping, champion ranking, and strategy decisions."""

from __future__ import annotations

import contextlib
import math
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.culling.models import (
    BurstGroup,
    BurstRole,
    CullApplyResponse,
    CullingDecisionSnapshot,
    CullStrategy,
    FaceCullMetrics,
    PhotoCullAnalysis,
    _natural_sort_key,
    _VisualSignature,
)
from portrait_craft.retouch.face import RGBImage


def _build_visual_signature(
    rgb: RGBImage,
    faces: list[FaceCullMetrics],
    *,
    captured_at: datetime | None,
    path: str,
    semantic_embedding: NDArray[np.float32] | None = None,
    embedding_model: str | None = None,
) -> _VisualSignature:
    gray_small = cv2.cvtColor(
        cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2GRAY,
    )
    # 64-bit dHash from 9x8 thumbnail
    dhash_img = cv2.resize(gray_small, (9, 8), interpolation=cv2.INTER_AREA)
    dhash_bits = (dhash_img[:, 1:] > dhash_img[:, :-1]).ravel()
    dhash = 0
    for bit in dhash_bits:
        dhash = (dhash << 1) | int(bool(bit))

    # 64-bit DCT pHash from top-left 8x8 low frequencies (excluding DC)
    dct = cv2.dct(gray_small.astype(np.float32))
    low = dct[:8, :8].ravel()
    median = float(np.median(low[1:]))
    phash = 0
    for val in low:
        phash = (phash << 1) | int(float(val) > median)

    # 16x16 HS color histogram
    hsv_small = cv2.cvtColor(
        cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2HSV,
    )
    hist = cv2.calcHist([hsv_small], [0, 1], None, [16, 16], [0, 180, 0, 256]).astype(np.float32)
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)

    centers = [
        (fm.face_box[0] + 0.5 * fm.face_box[2], fm.face_box[1] + 0.5 * fm.face_box[3])
        for fm in faces
    ]
    mtime_ns = 0
    with contextlib.suppress(OSError):
        mtime_ns = Path(path).stat().st_mtime_ns

    return _VisualSignature(
        dhash=dhash,
        phash=phash,
        hist=hist.ravel(),
        face_centers=centers,
        captured_ts=captured_at.timestamp() if captured_at else None,
        mtime_ns=mtime_ns,
        filename=Path(path).name,
        embedding=semantic_embedding,
        embedding_model=embedding_model,
    )


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _hist_similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    # Histogram intersection in [0, 1]
    return float(np.sum(np.minimum(a, b)))


def _face_layout_close(
    centers_a: list[tuple[float, float]],
    centers_b: list[tuple[float, float]],
) -> bool:
    if not centers_a or len(centers_a) != len(centers_b):
        return False
    dists = [math.hypot(ax - bx, ay - by) for (ax, ay), (bx, by) in zip(centers_a, centers_b, strict=True)]
    return max(dists) < 0.22


def _semantic_similarity(
    emb_a: NDArray[np.float32] | None,
    emb_b: NDArray[np.float32] | None,
) -> float | None:
    if emb_a is None or emb_b is None:
        return None
    if emb_a.ndim != 1 or emb_b.ndim != 1 or emb_a.size == 0 or emb_a.shape != emb_b.shape:
        return None
    na = float(np.linalg.norm(emb_a))
    nb = float(np.linalg.norm(emb_b))
    if na <= 1e-6 or nb <= 1e-6:
        return None
    return float(np.clip(np.dot(emb_a, emb_b) / (na * nb), -1.0, 1.0))


def _same_burst_pair(sig_a: _VisualSignature, sig_b: _VisualSignature) -> bool:
    d_dist = _hamming(sig_a.dhash, sig_b.dhash)
    p_dist = _hamming(sig_a.phash, sig_b.phash)
    h_sim = _hist_similarity(sig_a.hist, sig_b.hist)
    face_match = _face_layout_close(sig_a.face_centers, sig_b.face_centers)
    sem_sim = _semantic_similarity(sig_a.embedding, sig_b.embedding)

    # Primary path when SigLIP 2 (`culling_iq`) neural embeddings are available:
    # handles zoom shifts, slight camera pans, and flash-recycle brightness jumps accurately.
    if sem_sim is not None:
        if sig_a.captured_ts is not None and sig_b.captured_ts is not None:
            dt = abs(sig_b.captured_ts - sig_a.captured_ts)
            if dt <= 4.5 and (sem_sim >= 0.76 or face_match):
                return True
            if dt <= 16.0 and (sem_sim >= 0.84 or (sem_sim >= 0.78 and face_match)):
                return True
            if sem_sim < 0.68:
                return False
        else:
            same_face_count = len(sig_a.face_centers) == len(sig_b.face_centers)
            if sem_sim >= 0.86 and (same_face_count or len(sig_a.face_centers) == 0):
                return True
            if sem_sim >= 0.80 and (face_match or (same_face_count and h_sim >= 0.62)):
                return True
            if sem_sim < 0.66:
                return False

    if sig_a.captured_ts is not None and sig_b.captured_ts is not None:
        dt = abs(sig_b.captured_ts - sig_a.captured_ts)
        if dt <= 4.5 and (h_sim >= 0.62 or d_dist <= 22 or face_match):
            return True
        return bool(dt <= 14.0 and ((h_sim >= 0.72 and d_dist <= 20) or (face_match and h_sim >= 0.66)))

    # No EXIF timestamps (e.g. WeChat / stripped JPEGs): rely on multi-cue visual similarity
    same_face_count = len(sig_a.face_centers) == len(sig_b.face_centers)
    if d_dist <= 18 and h_sim >= 0.70:
        return True
    if p_dist <= 14 and h_sim >= 0.74:
        return True
    if same_face_count and len(sig_a.face_centers) > 0 and h_sim >= 0.65 and (d_dist <= 24 or p_dist <= 22):
        return True
    return bool(face_match and h_sim >= 0.62 and d_dist <= 24)


def _rating_for_score(score: float, *, role: BurstRole) -> int:
    if role == "reject_candidate":
        return 1 if score < 40.0 else 2
    if score >= 82.0:
        return 5
    if score >= 68.0:
        return 4
    if score >= 52.0:
        return 3
    return 2


def group_and_rank_photos(
    analyses: list[PhotoCullAnalysis],
    signatures: dict[str, _VisualSignature],
) -> tuple[list[PhotoCullAnalysis], list[BurstGroup]]:
    """Cluster analyzed photos into burst sequences and rank winners inside each burst."""
    if not analyses:
        return [], []

    ordered = sorted(
        analyses,
        key=lambda item: (
            0 if item.captured_at else 1,
            item.captured_at or "",
            _natural_sort_key(item.filename),
            item.path,
        ),
    )

    clusters: list[list[PhotoCullAnalysis]] = []
    for photo in ordered:
        sig = signatures.get(photo.path)
        if not clusters or sig is None:
            clusters.append([photo])
            continue
        last_group = clusters[-1]
        # Compare with both the previous frame and the anchor frame of current burst
        anchor_sig = signatures.get(last_group[0].path)
        prev_sig = signatures.get(last_group[-1].path)
        matches_prev = prev_sig is not None and _same_burst_pair(prev_sig, sig)
        matches_anchor = anchor_sig is not None and _same_burst_pair(anchor_sig, sig)
        if matches_prev or matches_anchor:
            last_group.append(photo)
        else:
            clusters.append([photo])

    updated_by_path: dict[str, PhotoCullAnalysis] = {}
    groups: list[BurstGroup] = []

    for g_idx, members in enumerate(clusters, start=1):
        group_id = f"burst_{g_idx}"
        is_burst = len(members) > 1
        label = f"连拍组 #{g_idx}" if is_burst else f"单拍 #{g_idx}"

        ranked = sorted(
            members,
            key=lambda p: (
                0 if p.has_closed_eye else 1,
                0 if p.has_blurry_eye else 1,
                0 if p.has_awkward_mouth else 1,
                p.overall_score,
                p.focus_score,
            ),
            reverse=True,
        )
        best = ranked[0]
        closed_peers = sum(1 for p in members if p.has_closed_eye)
        blurry_peers = sum(1 for p in members if p.has_blurry_eye)

        if is_burst:
            if not best.has_closed_eye and closed_peers == len(members) - 1 and best.face_count > 0:
                best_code = "only_eyes_open"
                best_reason = f"组内 {len(members)} 张中唯一全员睁眼且眼部合焦最锐（锐度 {best.focus_score:.0f}）"
            elif not best.has_closed_eye and not best.has_blurry_eye:
                best_code = "best_overall"
                best_reason = f"连拍 {len(members)} 张中综合最佳（眼部锐度 {best.focus_score:.0f} · 总分 {best.overall_score:.0f}）"
            else:
                best_code = "best_with_issues"
                best_reason = f"组内 {len(members)} 张中相对最优，但仍存在 {', '.join(best.tags[:2])}"
        else:
            if not best.has_closed_eye and not best.has_blurry_eye:
                best_code = "single_sharp"
                best_reason = f"单拍人像 · 全员睁眼且合焦清晰（总分 {best.overall_score:.0f}）"
            else:
                best_code = "single_review"
                best_reason = f"单拍存在缺陷：{', '.join(best.tags[:2]) or '需人工复核'}"

        backup_paths: list[str] = []
        reject_paths: list[str] = []

        for rank_idx, item in enumerate(ranked, start=1):
            if rank_idx == 1 and not item.has_closed_eye and not item.has_blurry_eye:
                role: BurstRole = "recommended_best"
                rec_flag: Literal["keep", "reject", "none"] = "keep"
                reason_code = best_code
                reason = best_reason
            elif item.has_closed_eye or item.has_blurry_eye or item.overall_score < 52.0:
                role = "reject_candidate"
                rec_flag = "reject"
                reject_paths.append(item.path)
                if item.has_closed_eye:
                    names = "、".join(f"人物{i + 1}" for i in item.closed_eye_faces)
                    reason_code = "reject_closed_eyes"
                    reason = f"检测到闭眼（{names}），建议弃片"
                elif item.has_blurry_eye:
                    reason_code = "reject_focus"
                    reason = f"眼部跑焦失焦（锐度 {item.focus_score:.0f}），建议弃片"
                else:
                    reason_code = "reject_score"
                    reason = f"综合表现较弱（{item.overall_score:.0f} 分），建议弃片"
            elif item.has_awkward_mouth or (best.overall_score - item.overall_score > 16.0 and is_burst):
                role = "reject_candidate"
                rec_flag = "reject"
                reject_paths.append(item.path)
                reason_code = "reject_mouth" if item.has_awkward_mouth else "reject_rank"
                reason = "非自然张嘴抓拍，综合低于组内冠军" if item.has_awkward_mouth else f"组内第 {rank_idx} 名，明显逊于同组冠军"
            else:
                role = "backup"
                rec_flag = "none"
                backup_paths.append(item.path)
                reason_code = "backup"
                reason = f"组内优质备选（第 {rank_idx} 名 · 总分 {item.overall_score:.0f}）"

            rec_rating = _rating_for_score(item.overall_score, role=role)
            updated_by_path[item.path] = item.model_copy(
                update={
                    "burst_group_id": group_id,
                    "burst_rank": rank_idx,
                    "burst_role": role,
                    "recommended_flag": rec_flag,
                    "recommended_rating": rec_rating,
                    "recommendation_reason": reason,
                    "recommendation_code": reason_code,
                }
            )

        avg_group_score = round(sum(p.overall_score for p in members) / len(members), 1)
        group_reason = best_reason
        group_codes = [best_code]
        if is_burst and (closed_peers or blurry_peers):
            parts = []
            if closed_peers:
                group_codes.append("closed_eyes_present")
                parts.append(f"{closed_peers} 张闭眼")
            if blurry_peers:
                group_codes.append("blur_present")
                parts.append(f"{blurry_peers} 张跑焦")
            group_reason = f"{best_reason}；组内检出 {'、'.join(parts)}"

        groups.append(
            BurstGroup(
                group_id=group_id,
                label=label,
                photo_paths=[p.path for p in members],
                best_path=best.path,
                backup_paths=backup_paths,
                reject_paths=reject_paths,
                reason=group_reason,
                reason_codes=group_codes,
                closed_eye_count=closed_peers,
                blurry_count=blurry_peers,
                avg_score=avg_group_score,
                is_burst=is_burst,
            )
        )

    final_photos = [updated_by_path[p.path] for p in ordered]
    return final_photos, groups


def compute_apply_decisions(
    analyses: list[PhotoCullAnalysis],
    *,
    strategy: CullStrategy = "best_per_burst",
    current_culling: dict[str, CullingDecisionSnapshot] | None = None,
    score_threshold: float = 75.0,
    overwrite_manual: bool = False,
) -> CullApplyResponse:
    """Map AI analysis to keep/reject flags and 1-5 star ratings with full undo snapshot."""
    existing = current_culling or {}
    updated: dict[str, CullingDecisionSnapshot] = {}
    previous_snapshot: dict[str, CullingDecisionSnapshot] = {}
    kept = 0
    rejected = 0

    for item in analyses:
        prev = existing.get(item.path, CullingDecisionSnapshot())
        if not overwrite_manual and (prev.flag != "none" or prev.rating > 0):
            continue

        new_flag: Literal["none", "keep", "reject"] = "none"
        new_rating = item.recommended_rating

        if item.manual_best:
            # Unconditionally honor photographer's explicit "set as group champion" choice
            new_flag = "keep"
            new_rating = max(4, item.recommended_rating)
        elif strategy == "best_per_burst":
            if item.burst_role == "recommended_best" and not item.has_closed_eye:
                new_flag = "keep"
            elif item.burst_role == "reject_candidate":
                new_flag = "reject"
            else:
                new_flag = "none"
        elif strategy == "strict":
            if (
                item.burst_role == "recommended_best"
                and not item.has_closed_eye
                and not item.has_blurry_eye
                and item.overall_score >= max(72.0, score_threshold)
            ):
                new_flag = "keep"
            else:
                new_flag = "reject"
        elif strategy == "balanced":
            if (
                (item.burst_role == "recommended_best" and not item.has_closed_eye)
                or (item.burst_role == "backup" and item.overall_score >= 72.0)
            ):
                new_flag = "keep"
            elif item.burst_role == "reject_candidate":
                new_flag = "reject"
            else:
                new_flag = "none"
        elif strategy == "keep_above_score":
            if item.overall_score >= score_threshold and not item.has_closed_eye and not item.has_blurry_eye:
                new_flag = "keep"
            elif item.has_closed_eye or item.has_blurry_eye or item.overall_score < 50.0:
                new_flag = "reject"
        elif strategy == "reject_blinks_and_blur":
            if item.has_closed_eye or item.has_blurry_eye:
                new_flag = "reject"
            elif item.burst_role == "recommended_best":
                new_flag = "keep"
            else:
                new_flag = prev.flag
                new_rating = prev.rating

        previous_snapshot[item.path] = prev
        updated[item.path] = CullingDecisionSnapshot(flag=new_flag, rating=new_rating)
        if new_flag == "keep":
            kept += 1
        elif new_flag == "reject":
            rejected += 1

    return CullApplyResponse(
        strategy=strategy,
        updated=updated,
        previous_snapshot=previous_snapshot,
        applied_count=len(updated),
        kept_count=kept,
        rejected_count=rejected,
    )


