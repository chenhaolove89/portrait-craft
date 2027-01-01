"""Unit and integration tests for AI Smart Culling, eye loupe crop endpoint, CLI, and MCP."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from portrait_craft.api.app import create_app
from portrait_craft.cli.main import app as cli_app
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.security import PathGuard
from portrait_craft.culling.ai_cull import (
    SmartCullService,
    analyze_photo_array,
    compute_apply_decisions,
    group_and_rank_photos,
)
from portrait_craft.mcp_server.server import create_mcp_server
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


@dataclass(slots=True)
class _SyntheticFaceSpec:
    center_x: float
    center_y: float
    face_w: float
    face_h: float
    eye_open_ratio: float = 0.34
    mouth_open_ratio: float = 0.04
    smile_lift: float = 0.05
    blur_eyes: bool = False
    closed_eyelid_only: bool = False


def _build_478_landmarks(width: int, height: int, spec: _SyntheticFaceSpec) -> np.ndarray:
    lm = np.zeros((478, 2), dtype=np.float32)
    cx = spec.center_x * width
    cy = spec.center_y * height
    fw = spec.face_w * width
    fh = spec.face_h * height
    lm[:, 0] = cx
    lm[:, 1] = cy

    # Oval points around perimeter
    for k, idx in enumerate(FACE_OVAL):
        ang = 2.0 * np.pi * k / len(FACE_OVAL) - np.pi / 2.0
        lm[idx] = [cx + 0.5 * fw * np.cos(ang), cy + 0.5 * fh * np.sin(ang)]
    lm[234] = [cx - 0.50 * fw, cy]
    lm[454] = [cx + 0.50 * fw, cy]
    lm[10] = [cx, cy - 0.50 * fh]
    lm[152] = [cx, cy + 0.50 * fh]
    lm[6] = [cx, cy - 0.16 * fh]
    lm[1] = [cx, cy + 0.04 * fh]
    lm[2] = [cx, cy + 0.09 * fh]

    # Eyes: right (viewer's left) and left (viewer's right)
    eye_dx = 0.19 * fw
    eye_y = cy - 0.10 * fh
    eye_w = 0.16 * fw
    half_h = max(0.8, 0.5 * eye_w * spec.eye_open_ratio)

    def _fill_eye(center_ex: float, corners: tuple[int, int], upper: tuple[int, int, int], lower: tuple[int, int, int], ring: tuple[int, ...], iris: tuple[int, ...]) -> None:
        lm[corners[0]] = [center_ex - 0.5 * eye_w, eye_y]
        lm[corners[1]] = [center_ex + 0.5 * eye_w, eye_y]
        xs = (-0.22 * eye_w, 0.0, 0.22 * eye_w)
        for dx, u_idx, l_idx in zip(xs, upper, lower, strict=True):
            lm[u_idx] = [center_ex + dx, eye_y - half_h]
            lm[l_idx] = [center_ex + dx, eye_y + half_h]
        for r_idx in ring:
            if r_idx not in corners and r_idx not in upper and r_idx not in lower:
                lm[r_idx] = [center_ex, eye_y]
        for ir_idx in iris:
            lm[ir_idx] = [center_ex, eye_y]

    _fill_eye(
        cx - eye_dx,
        (33, 133),
        (160, 159, 158),
        (144, 145, 153),
        (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
        (469, 470, 471, 472),
    )
    _fill_eye(
        cx + eye_dx,
        (362, 263),
        (385, 386, 387),
        (380, 374, 373),
        (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),
        (474, 475, 476, 477),
    )

    # Mouth landmarks
    mouth_y = cy + 0.24 * fh
    mouth_w = (0.39 if spec.smile_lift > 0.02 else 0.31) * fw
    inner_w = 0.78 * mouth_w
    inner_h = spec.mouth_open_ratio * mouth_w
    lift_px = spec.smile_lift * mouth_w
    lm[61] = [cx - 0.5 * mouth_w, mouth_y - lift_px]
    lm[291] = [cx + 0.5 * mouth_w, mouth_y - lift_px]
    lm[78] = [cx - 0.5 * inner_w, mouth_y]
    lm[308] = [cx + 0.5 * inner_w, mouth_y]
    lm[13] = [cx, mouth_y - 0.5 * inner_h]
    lm[14] = [cx, mouth_y + 0.5 * inner_h]
    lm[0] = [cx, mouth_y - 0.5 * inner_h - 4.0]
    lm[17] = [cx, mouth_y + 0.5 * inner_h + 4.0]
    return lm


def _render_portrait_scene(
    specs: list[_SyntheticFaceSpec],
    *,
    width: int = 800,
    height: int = 600,
    bg_color: tuple[int, int, int] = (34, 48, 66),
    smooth_background: bool = True,
) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = bg_color
    if smooth_background:
        # Soft bokeh gradient background (must NOT fail eye-targeted sharpness check!)
        yy, xx = np.mgrid[0:height, 0:width]
        glow = np.exp(-(((xx - width * 0.2) ** 2 + (yy - height * 0.2) ** 2) / (2.0 * 160.0 ** 2)))
        img[:, :, 0] = np.clip(bg_color[0] + glow * 55, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(bg_color[1] + glow * 45, 0, 255).astype(np.uint8)

    for spec in specs:
        cx = int(spec.center_x * width)
        cy = int(spec.center_y * height)
        fw = int(spec.face_w * width)
        fh = int(spec.face_h * height)
        cv2.ellipse(img, (cx, cy), (fw // 2, fh // 2), 0, 0, 360, (218, 174, 150), -1)

        eye_dx = int(0.19 * fw)
        eye_y = int(cy - 0.10 * fh)
        eye_r_w = max(8, int(0.08 * fw))
        eye_r_h = max(3, int(eye_r_w * max(0.12, spec.eye_open_ratio * 1.1)))

        for ex in (cx - eye_dx, cx + eye_dx):
            if spec.closed_eyelid_only or spec.eye_open_ratio < 0.16:
                # Closed eyelid crease
                cv2.line(img, (ex - eye_r_w, eye_y), (ex + eye_r_w, eye_y), (125, 86, 70), 2)
            else:
                # Crisp sclera + dark pupil + bright catchlight + eyelashes
                cv2.ellipse(img, (ex, eye_y), (eye_r_w, eye_r_h), 0, 0, 360, (244, 244, 242), -1)
                cv2.circle(img, (ex, eye_y), max(3, int(eye_r_h * 0.82)), (22, 18, 16), -1)
                cv2.circle(img, (ex - 2, eye_y - 2), max(1, eye_r_h // 3), (255, 255, 255), -1)
                cv2.ellipse(img, (ex, eye_y), (eye_r_w, eye_r_h), 0, 190, 350, (28, 22, 20), 2)

            if spec.blur_eyes:
                x0 = max(0, ex - eye_r_w * 2)
                y0 = max(0, eye_y - eye_r_w * 2)
                x1 = min(width, ex + eye_r_w * 2)
                y1 = min(height, eye_y + eye_r_w * 2)
                img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (21, 21), 6.5)

        # Mouth
        my = int(cy + 0.24 * fh)
        mw = int(0.16 * fw)
        mh = max(2, int(mw * spec.mouth_open_ratio))
        cv2.ellipse(img, (cx, my), (mw, mh), 0, 0, 360, (165, 76, 82), -1)

    return img


class _SyntheticCullFaceAnalyzer(FaceAnalyzer):
    name = "synthetic-cull-478"

    def __init__(self, registry: dict[tuple[int, int, int], list[_SyntheticFaceSpec]]) -> None:
        self._registry = registry

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        h, w = image.shape[:2]
        # Identify test frame by nearest corner tag (robust across JPEG compression)
        pixel = np.mean(image[1:5, 1:5], axis=(0, 1))
        specs: list[_SyntheticFaceSpec] = []
        best_dist = 18.0
        for key, candidate in self._registry.items():
            dist = float(np.linalg.norm(pixel - np.asarray(key, dtype=np.float32)))
            if dist < best_dist:
                best_dist = dist
                specs = candidate
        faces: list[AnalyzedFace] = []
        for spec in specs:
            lm = _build_478_landmarks(w, h, spec)
            oval = np.rint(lm[list(FACE_OVAL)]).astype(np.int32)
            x, y, bw, bh = cv2.boundingRect(oval)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [oval], 255)
            faces.append(AnalyzedFace(landmarks=lm, skin_mask=mask, bounds=(x, y, x + bw, y + bh)))
        return faces


def _tag_image(rgb: np.ndarray, tag: tuple[int, int, int]) -> np.ndarray:
    tagged = rgb.copy()
    tagged[0:6, 0:6] = tag
    return tagged


def test_eye_openness_focus_and_mouth_metrics() -> None:
    open_sharp_spec = _SyntheticFaceSpec(0.5, 0.45, 0.26, 0.42, eye_open_ratio=0.35, smile_lift=0.08)
    closed_spec = _SyntheticFaceSpec(
        0.5, 0.45, 0.26, 0.42, eye_open_ratio=0.09, closed_eyelid_only=True, smile_lift=0.02
    )
    blurry_spec = _SyntheticFaceSpec(
        0.5, 0.45, 0.26, 0.42, eye_open_ratio=0.34, blur_eyes=True, smile_lift=0.06
    )
    awkward_mouth_spec = _SyntheticFaceSpec(
        0.5, 0.45, 0.26, 0.42, eye_open_ratio=0.34, mouth_open_ratio=0.48, smile_lift=-0.02
    )

    t_open = (11, 22, 33)
    t_closed = (11, 22, 34)
    t_blur = (11, 22, 35)
    t_mouth = (11, 22, 36)

    analyzer = _SyntheticCullFaceAnalyzer(
        {
            t_open: [open_sharp_spec],
            t_closed: [closed_spec],
            t_blur: [blurry_spec],
            t_mouth: [awkward_mouth_spec],
        }
    )

    a_open, _ = analyze_photo_array(
        "open.jpg", _tag_image(_render_portrait_scene([open_sharp_spec]), t_open), analyzer
    )
    a_closed, _ = analyze_photo_array(
        "closed.jpg", _tag_image(_render_portrait_scene([closed_spec]), t_closed), analyzer
    )
    a_blur, _ = analyze_photo_array(
        "blur.jpg", _tag_image(_render_portrait_scene([blurry_spec]), t_blur), analyzer
    )
    a_mouth, _ = analyze_photo_array(
        "mouth.jpg", _tag_image(_render_portrait_scene([awkward_mouth_spec]), t_mouth), analyzer
    )

    assert not a_open.has_closed_eye
    assert not a_open.has_blurry_eye
    assert a_open.faces[0].eye_status == "open"
    assert a_open.faces[0].focus_status == "sharp"
    assert a_open.overall_score > 75.0

    assert a_closed.has_closed_eye
    assert a_closed.closed_eye_faces == [0]
    assert a_closed.faces[0].eye_status == "closed"
    assert a_closed.overall_score <= 48.0
    assert "人物1闭眼" in a_closed.tags

    assert a_blur.has_blurry_eye
    assert a_blur.faces[0].focus_status == "blurry"
    assert a_blur.focus_score < a_open.focus_score - 30.0
    assert a_blur.overall_score < a_open.overall_score

    assert a_mouth.has_awkward_mouth
    assert "张嘴抓拍" in a_mouth.tags
    assert a_mouth.expression_score < a_open.expression_score


def test_group_photo_penalizes_single_closed_eye_and_ranks_burst_champion() -> None:
    good_pair = [
        _SyntheticFaceSpec(0.34, 0.45, 0.22, 0.38, eye_open_ratio=0.35, smile_lift=0.07),
        _SyntheticFaceSpec(0.66, 0.46, 0.22, 0.38, eye_open_ratio=0.34, smile_lift=0.08),
    ]
    blink_pair = [
        _SyntheticFaceSpec(0.34, 0.45, 0.22, 0.38, eye_open_ratio=0.35, smile_lift=0.07),
        _SyntheticFaceSpec(
            0.66, 0.46, 0.22, 0.38, eye_open_ratio=0.08, closed_eyelid_only=True, smile_lift=0.02
        ),
    ]
    other_scene = [_SyntheticFaceSpec(0.50, 0.45, 0.24, 0.40, eye_open_ratio=0.33, smile_lift=0.05)]

    t_good = (41, 42, 43)
    t_blink = (41, 42, 44)
    t_other = (41, 42, 45)
    analyzer = _SyntheticCullFaceAnalyzer(
        {t_good: good_pair, t_blink: blink_pair, t_other: other_scene}
    )

    base_dt = datetime(2026, 12, 7, 10, 0, 0)
    a1, s1 = analyze_photo_array(
        "burst_1.jpg",
        _tag_image(_render_portrait_scene(blink_pair, bg_color=(30, 42, 58)), t_blink),
        analyzer,
        captured_at=base_dt,
    )
    a2, s2 = analyze_photo_array(
        "burst_2.jpg",
        _tag_image(_render_portrait_scene(good_pair, bg_color=(30, 42, 58)), t_good),
        analyzer,
        captured_at=base_dt + timedelta(seconds=1),
    )
    a3, s3 = analyze_photo_array(
        "other_3.jpg",
        _tag_image(_render_portrait_scene(other_scene, bg_color=(180, 145, 110)), t_other),
        analyzer,
        captured_at=base_dt + timedelta(seconds=90),
    )

    ranked, groups = group_and_rank_photos([a1, a2, a3], {a1.path: s1, a2.path: s2, a3.path: s3})
    assert len(groups) == 2
    assert groups[0].is_burst is True
    assert groups[0].best_path == "burst_2.jpg"
    assert "burst_1.jpg" in groups[0].reject_paths
    assert groups[1].is_burst is False

    by_path = {item.path: item for item in ranked}
    assert by_path["burst_2.jpg"].burst_role == "recommended_best"
    assert by_path["burst_2.jpg"].recommended_flag == "keep"
    assert by_path["burst_1.jpg"].closed_eye_faces == [1]
    assert by_path["burst_1.jpg"].burst_role == "reject_candidate"
    assert by_path["burst_1.jpg"].recommended_flag == "reject"

    # Strategy apply + full undo snapshot
    applied = compute_apply_decisions(ranked, strategy="best_per_burst")
    assert applied.updated["burst_2.jpg"].flag == "keep"
    assert applied.updated["burst_1.jpg"].flag == "reject"
    assert applied.previous_snapshot["burst_2.jpg"].flag == "none"
    assert applied.kept_count == 2
    assert applied.rejected_count == 1

    strict_applied = compute_apply_decisions(ranked, strategy="strict", score_threshold=70.0)
    assert strict_applied.updated["burst_2.jpg"].flag == "keep"
    assert strict_applied.updated["burst_1.jpg"].flag == "reject"


def test_culling_api_eye_crop_security_cli_and_mcp(tmp_path: Path) -> None:
    in_dir = tmp_path / "burst_shoot"
    out_dir = tmp_path / "reports"
    in_dir.mkdir()
    out_dir.mkdir()

    good_spec = _SyntheticFaceSpec(0.5, 0.45, 0.26, 0.42, eye_open_ratio=0.35, smile_lift=0.07)
    blink_spec = _SyntheticFaceSpec(
        0.5, 0.45, 0.26, 0.42, eye_open_ratio=0.08, closed_eyelid_only=True
    )
    t_good = (40, 210, 70)
    t_blink = (210, 40, 70)

    p_good = in_dir / "IMG_001.jpg"
    p_blink = in_dir / "IMG_002.jpg"
    Image.fromarray(_tag_image(_render_portrait_scene([blink_spec]), t_blink)).save(p_blink, quality=95)
    Image.fromarray(_tag_image(_render_portrait_scene([good_spec]), t_good)).save(p_good, quality=95)

    analyzer = _SyntheticCullFaceAnalyzer({t_good: [good_spec], t_blink: [blink_spec]})
    local_compute = LocalComputeProvider(face_analyzer=analyzer, body_analyzer=StaticBodyAnalyzer())
    container = create_container(
        read_roots=[in_dir],
        write_roots=[out_dir],
        local_compute=local_compute,
    )
    app = create_app(container=container)

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        # 1. Analyze endpoint (sync)
        resp = client.post("/api/culling/analyze", json={"folder": str(in_dir)})
        assert resp.status_code == 200
        report = resp.json()
        assert report["summary"]["total_photos"] == 2
        assert report["summary"]["burst_groups"] == 1
        assert report["summary"]["closed_eye_count"] == 1
        good_photo = next(p for p in report["photos"] if p["filename"] == "IMG_001.jpg")
        assert good_photo["burst_role"] == "recommended_best"
        assert good_photo["recommendation_code"] == "only_eyes_open"
        assert "closed_eyes_present" in report["groups"][0]["reason_codes"]
        blink = next(item for item in report["photos"] if item["has_closed_eye"])
        assert "eyes_closed" in blink["reason_codes"]
        assert "eyes_closed" in blink["faces"][0]["reason_codes"]

        # 2. Eye-crop native loupe endpoint
        box = good_photo["faces"][0]["eye_crop_box"]
        crop_resp = client.get(
            "/api/culling/eye-crop",
            params={
                "path": good_photo["path"],
                "x": box[0],
                "y": box[1],
                "w": box[2],
                "h": box[3],
                "max_edge": 240,
            },
        )
        assert crop_resp.status_code == 200
        assert crop_resp.headers["content-type"] == "image/jpeg"
        with Image.open(BytesIO(crop_resp.content)) as cropped:
            assert max(cropped.size) <= 240
            assert min(cropped.size) >= 16

        # 3. Security: UNC / device / outside-root / out-of-bounds validation
        for bad_path in (r"\\fileserver\share\IMG_001.jpg", r"\??\C:\Windows\win.ini", str(tmp_path / "outside.jpg")):
            sec_resp = client.get(
                "/api/culling/eye-crop",
                params={"path": bad_path, "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2},
            )
            assert sec_resp.status_code == 403

        bad_coord = client.get(
            "/api/culling/eye-crop",
            params={"path": good_photo["path"], "x": 1.5, "y": 0.1, "w": 0.2, "h": 0.2},
        )
        assert bad_coord.status_code == 422

        bad_edge = client.get(
            "/api/culling/eye-crop",
            params={"path": good_photo["path"], "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2, "max_edge": 4096},
        )
        assert bad_edge.status_code == 422

        # 4. Apply endpoint + snapshot
        apply_resp = client.post(
            "/api/culling/apply",
            json={"analyses": report["photos"], "strategy": "best_per_burst"},
        )
        assert apply_resp.status_code == 200
        applied = apply_resp.json()
        assert applied["updated"][str(p_good)]["flag"] == "keep"
        assert applied["updated"][str(p_blink)]["flag"] == "reject"
        assert applied["previous_snapshot"][str(p_good)]["flag"] == "none"

        # 5. Async analyze job polling
        async_resp = client.post(
            "/api/culling/analyze",
            json={"folder": str(in_dir), "async_mode": True},
        )
        assert async_resp.status_code == 202
        job_id = async_resp.json()["job_id"]
        final_job = None
        import time

        for _ in range(40):
            poll = client.get(f"/api/culling/jobs/{job_id}")
            assert poll.status_code == 200
            final_job = poll.json()
            if final_job["status"] == "completed":
                break
            time.sleep(0.05)
        assert final_job is not None and final_job["status"] == "completed"
        assert final_job["report"]["summary"]["total_photos"] == 2

    # 6. CLI `portrait-craft cull`
    runner = CliRunner()
    out_json = out_dir / "cull.json"
    cli_res = runner.invoke(
        cli_app,
        [
            "cull",
            str(in_dir),
            "--apply",
            "--strategy",
            "best_per_burst",
            "--json",
            "--output",
            str(out_json),
            "--read-root",
            str(in_dir),
            "--write-root",
            str(out_dir),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    cli_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_payload["summary"]["total_photos"] == 2
    assert cli_payload["applied"]["kept_count"] == 1
    assert "reason_codes" not in cli_payload["photos"][0]
    assert "reason_codes" not in cli_payload["groups"][0]
    plain = runner.invoke(cli_app, ["cull", str(in_dir), "--read-root", str(in_dir)])
    assert plain.exit_code == 0 and "best=" in plain.output
    assert "冠军" not in plain.output and "闭眼" not in plain.output

    # Refuse overwriting original file via CLI --output
    overwrite_res = runner.invoke(
        cli_app,
        [
            "cull",
            str(in_dir),
            "--output",
            str(p_good),
            "--read-root",
            str(in_dir),
            "--write-root",
            str(in_dir),
        ],
    )
    assert overwrite_res.exit_code == 1

    # 7. MCP smart_cull tool
    mcp = create_mcp_server(container.tools)
    mcp_res = asyncio.run(
        mcp.call_tool(
            "smart_cull",
            {"folder": str(in_dir), "apply_recommendations": True, "strategy": "balanced"},
        )
    )
    mcp_payload = json.loads(mcp_res[0][0].text)
    assert mcp_payload["summary"]["total_photos"] == 2
    assert "applied" in mcp_payload

    # SmartCullService unit cache test
    svc = SmartCullService(path_guard=PathGuard(read_roots=[in_dir]), face_analyzer=analyzer)
    first_run = asyncio.run(svc.analyze(folder=str(in_dir)))
    second_run = asyncio.run(svc.analyze(folder=str(in_dir)))
    assert all(not item.cached for item in first_run.photos)
    assert all(item.cached for item in second_run.photos)

    # WebP eye-crop response test
    webp_bytes = asyncio.run(
        svc.render_eye_crop(
            str(p_good),
            x=box[0],
            y=box[1],
            w=box[2],
            h=box[3],
            max_edge=200,
            fmt="webp",
        )
    )
    with Image.open(BytesIO(webp_bytes)) as webp_im:
        assert webp_im.format == "WEBP"
        assert max(webp_im.size) <= 200


def test_burst_grouping_without_exif_and_apply_strategies() -> None:
    spec_a = _SyntheticFaceSpec(0.5, 0.45, 0.25, 0.40, eye_open_ratio=0.35, smile_lift=0.07)
    spec_b = _SyntheticFaceSpec(0.51, 0.45, 0.25, 0.40, eye_open_ratio=0.34, smile_lift=0.05)
    spec_blur = _SyntheticFaceSpec(0.5, 0.45, 0.25, 0.40, eye_open_ratio=0.34, blur_eyes=True)
    spec_diff = _SyntheticFaceSpec(0.5, 0.45, 0.25, 0.40, eye_open_ratio=0.34, smile_lift=0.06)

    t1, t2, t3, t4 = (50, 120, 40), (50, 120, 41), (50, 120, 42), (200, 60, 190)
    analyzer = _SyntheticCullFaceAnalyzer(
        {t1: [spec_a], t2: [spec_b], t3: [spec_blur], t4: [spec_diff]}
    )
    scene_base = _render_portrait_scene([spec_a], bg_color=(28, 44, 68))
    scene_b = _render_portrait_scene([spec_b], bg_color=(28, 44, 68))
    scene_blur = _render_portrait_scene([spec_blur], bg_color=(28, 44, 68))
    scene_diff = _render_portrait_scene([spec_diff], bg_color=(210, 180, 130), smooth_background=False)
    cv2.rectangle(scene_diff, (40, 40), (760, 560), (40, 90, 140), 18)

    a1, s1 = analyze_photo_array("seq_1.jpg", _tag_image(scene_base, t1), analyzer, captured_at=None)
    a2, s2 = analyze_photo_array("seq_2.jpg", _tag_image(scene_b, t2), analyzer, captured_at=None)
    a3, s3 = analyze_photo_array("seq_3.jpg", _tag_image(scene_blur, t3), analyzer, captured_at=None)
    a4, s4 = analyze_photo_array("other_4.jpg", _tag_image(scene_diff, t4), analyzer, captured_at=None)

    ranked, groups = group_and_rank_photos(
        [a1, a2, a3, a4],
        {a1.path: s1, a2.path: s2, a3.path: s3, a4.path: s4},
    )
    assert len(groups) == 2
    seq_group = next(g for g in groups if g.is_burst)
    assert len(seq_group.photo_paths) == 3
    assert seq_group.best_path in {"seq_1.jpg", "seq_2.jpg"}
    assert "seq_3.jpg" in seq_group.reject_paths

    # Preserve manual ratings/flags when overwrite_manual=False
    from portrait_craft.culling.ai_cull import CullingDecisionSnapshot

    preserved = compute_apply_decisions(
        ranked,
        strategy="reject_blinks_and_blur",
        current_culling={"seq_2.jpg": CullingDecisionSnapshot(flag="keep", rating=5)},
        overwrite_manual=False,
    )
    assert "seq_2.jpg" not in preserved.updated
    assert preserved.updated["seq_3.jpg"].flag == "reject"

    above = compute_apply_decisions(ranked, strategy="keep_above_score", score_threshold=70.0)
    assert above.updated["seq_1.jpg"].flag == "keep"
    assert above.updated["seq_3.jpg"].flag == "reject"


def test_culling_analyze_blocks_symlink_escape_inside_allowed_folder(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    import pytest

    read_root = tmp_path / "allowed"
    outside = tmp_path / "outside"
    read_root.mkdir()
    outside.mkdir()
    outside_secret = outside / "secret.jpg"
    Image.new("RGB", (64, 64), (120, 120, 120)).save(outside_secret)
    escape_link = read_root / "escape.jpg"
    escape_link.write_bytes(b"placeholder")

    orig_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == escape_link:
            return outside_secret
        return orig_resolve(self, strict=strict)

    mp = pytest.MonkeyPatch()
    mp.setattr(Path, "resolve", fake_resolve)
    try:
        container = create_container(read_roots=[read_root], write_roots=[tmp_path / "out"])
        app = create_app(container=container)
        with TestClient(app, client=("127.0.0.1", 50000)) as client:
            resp_folder = client.post("/api/culling/analyze", json={"folder": str(read_root)})
            assert resp_folder.status_code == 403
            resp_paths = client.post("/api/culling/analyze", json={"paths": [str(read_root)]})
            assert resp_paths.status_code == 403
    finally:
        mp.undo()


def test_manual_best_overrides_closed_eye_and_strict_strategies() -> None:
    from portrait_craft.culling.ai_cull import CullingDecisionSnapshot, PhotoCullAnalysis

    forced_blink_champ = PhotoCullAnalysis(
        path="manual_champ_blink.jpg",
        filename="manual_champ_blink.jpg",
        overall_score=46.0,
        eye_open_score=14.0,
        focus_score=82.0,
        expression_score=74.0,
        exposure_composition_score=88.0,
        face_count=1,
        closed_eye_faces=[0],
        has_closed_eye=True,
        has_blurry_eye=True,
        manual_best=True,
        burst_group_id="g1",
        burst_rank=1,
        burst_role="recommended_best",
        recommended_flag="keep",
        recommended_rating=3,
    )
    demoted_healthy = PhotoCullAnalysis(
        path="demoted_healthy.jpg",
        filename="demoted_healthy.jpg",
        overall_score=86.0,
        eye_open_score=94.0,
        focus_score=88.0,
        expression_score=84.0,
        exposure_composition_score=90.0,
        face_count=1,
        has_closed_eye=False,
        manual_best=False,
        burst_group_id="g1",
        burst_rank=2,
        burst_role="backup",
        recommended_flag="none",
        recommended_rating=4,
    )

    for strategy in ("best_per_burst", "strict", "balanced", "keep_above_score", "reject_blinks_and_blur"):
        res = compute_apply_decisions(
            [forced_blink_champ, demoted_healthy],
            strategy=strategy,  # type: ignore[arg-type]
            current_culling={
                "manual_champ_blink.jpg": CullingDecisionSnapshot(flag="none", rating=0),
                "demoted_healthy.jpg": CullingDecisionSnapshot(flag="none", rating=0),
            },
            score_threshold=85.0,
            overwrite_manual=False,
        )
        assert res.updated["manual_champ_blink.jpg"].flag == "keep", strategy
        assert res.updated["manual_champ_blink.jpg"].rating >= 4, strategy
        assert res.kept_count >= 1


def test_culling_high_res_multi_face_bounded_memory_and_decode_budget(tmp_path: Path) -> None:
    import tracemalloc

    import pytest

    from portrait_craft.culling import ai_cull

    # Construct an ~80MP frame (10000 x 8000) with 8 tiny group faces (<11% width each)
    h, w = 8000, 10000
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)

    class _Group8TinyFaceAnalyzer(FaceAnalyzer):
        def __init__(self) -> None:
            self.seen_shapes: list[tuple[int, int]] = []

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            ih, iw = image.shape[:2]
            self.seen_shapes.append((iw, ih))
            faces: list[AnalyzedFace] = []
            for idx in range(8):
                cx = 0.08 + idx * 0.12
                spec = _SyntheticFaceSpec(cx, 0.48, 0.08, 0.18, eye_open_ratio=0.33, smile_lift=0.05)
                lm = _build_478_landmarks(iw, ih, spec)
                mask = np.zeros((ih, iw), dtype=np.uint8)
                x0 = max(0, int((cx - 0.04) * iw))
                y0 = max(0, int((0.48 - 0.09) * ih))
                x1 = min(iw, int((cx + 0.04) * iw))
                y1 = min(ih, int((0.48 + 0.09) * ih))
                mask[y0:y1, x0:x1] = 255
                faces.append(AnalyzedFace(landmarks=lm, skin_mask=mask, bounds=(x0, y0, x1, y1)))
            return faces

    analyzer = _Group8TinyFaceAnalyzer()
    orig_resize = ai_cull.cv2.resize
    orig_cvt_color = ai_cull.cv2.cvtColor
    max_resize_dst_pixels = 0
    max_cvt_pixels = 0

    def spy_resize(src: np.ndarray, dsize: tuple[int, int], *args: object, **kwargs: object) -> np.ndarray:
        nonlocal max_resize_dst_pixels
        max_resize_dst_pixels = max(max_resize_dst_pixels, int(dsize[0]) * int(dsize[1]))
        return orig_resize(src, dsize, *args, **kwargs)  # type: ignore[arg-type]

    def spy_cvt_color(src: np.ndarray, code: int, *args: object, **kwargs: object) -> np.ndarray:
        nonlocal max_cvt_pixels
        sh, sw = src.shape[:2]
        max_cvt_pixels = max(max_cvt_pixels, sh * sw)
        return orig_cvt_color(src, code, *args, **kwargs)  # type: ignore[arg-type]

    mp = pytest.MonkeyPatch()
    mp.setattr(ai_cull.cv2, "resize", spy_resize)
    mp.setattr(ai_cull.cv2, "cvtColor", spy_cvt_color)
    tracemalloc.start()
    try:
        analysis, _sig = analyze_photo_array("group_80mp.jpg", rgb, analyzer)
        _current, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        mp.undo()

    assert analysis.face_count == 8
    # Detector never runs on >2400px view even when tiny faces trigger the high-res retry pass
    assert all(max(sw, sh) <= 2400 for sw, sh in analyzer.seen_shapes)
    # Never resizes skin_mask back to 80MP (w, h) or runs cvtColor on an 80MP full frame
    assert max_resize_dst_pixels <= 2400 * 2400
    assert max_cvt_pixels <= 2400 * 2400
    # Extra working heap during 80MP 8-face analysis stays strictly bounded (far below >1.1 GiB OOM)
    assert peak_bytes < 96 * 1024 * 1024

    # Raster decode caps oversized images to bounded working edge and rejects bomb-scale dimensions
    big_jpg = tmp_path / "oversized_5000px.jpg"
    Image.new("RGB", (5000, 3200), (140, 130, 120)).save(big_jpg, quality=80)
    decoded = ai_cull._read_bounded_raster_rgb(big_jpg, max_edge=2048)
    assert max(decoded.size) <= 2048

    mp2 = pytest.MonkeyPatch()
    mp2.setattr(ai_cull, "_MAX_SOURCE_IMAGE_PIXELS", 4_000_000)
    try:
        with pytest.raises(ValueError, match="safe culling pixel limit"):
            ai_cull._read_bounded_raster_rgb(big_jpg)
    finally:
        mp2.undo()


def test_eye_crop_preserves_native_resolution_and_exif_orientation(tmp_path: Path) -> None:
    import pytest

    from portrait_craft.culling import ai_cull

    # Create a 5000x3200 (>3840) image where one 320x320 crop holds sharp bright vertical stripes
    # (which disappear into flat gray if pre-downsampled before cropping) and force direct crop path.
    w, h = 5000, 3200
    arr = np.full((h, w, 3), 30, dtype=np.uint8)
    # Place 2px-period sharp zebra stripes in normalized region x=[0.40, 0.464], y=[0.30, 0.40] (320x320 px)
    x0, x1 = int(0.40 * w), int(0.464 * w)
    y0, y1 = int(0.30 * h), int(0.40 * h)
    arr[y0:y1, x0:x1] = 20
    arr[y0:y1, x0:x1:2] = 245

    native_png = tmp_path / "native_5000.png"
    Image.fromarray(arr, mode="RGB").save(native_png)

    # Also write an EXIF orientation=6 rotated JPEG (stored 400x800 -> displays as 800x400) with bright green quadrant
    disp_arr = np.full((400, 800, 3), (20, 40, 180), dtype=np.uint8)
    # Bright green block strictly inside display normalized box [0.1, 0.1, 0.2, 0.2] -> pixels (80..240, 40..120)
    disp_arr[40:120, 80:240] = (20, 235, 30)
    # Store rotated by +90 deg CCW (ROTATE_90) and mark EXIF Orientation=6 (clockwise 90 deg needed to restore display)
    stored_for_orient6 = Image.fromarray(disp_arr, mode="RGB").transpose(Image.Transpose.ROTATE_90)
    exif_o6 = Image.Exif()
    exif_o6[274] = 6
    orient_jpg = tmp_path / "orient6.jpg"
    stored_for_orient6.save(orient_jpg, format="JPEG", quality=95, exif=exif_o6)

    service = SmartCullService(path_guard=PathGuard([tmp_path], [tmp_path]))
    mp = pytest.MonkeyPatch()
    # Force non-cached direct crop path on native_5000 without needing an >25MP file on disk
    mp.setattr(ai_cull, "_MAX_CROP_SOURCE_CACHE_PIXELS", 1_000_000)
    try:
        crop_bytes = asyncio.run(
            service.render_eye_crop(
                str(native_png),
                x=0.40,
                y=0.30,
                w=0.064,
                h=0.10,
                max_edge=360,
                fmt="jpeg",
            )
        )
        with Image.open(BytesIO(crop_bytes)) as out_im:
            out_arr = np.asarray(out_im.convert("L"))
            # Native pre-crop retains high contrast zebra peaks; pre-downsampled source would crush std below 20
            assert out_im.size == (320, 320)
            assert float(np.std(out_arr)) > 55.0
        # Huge direct-cropped photo must not reside in _crop_source_cache
        assert not service._crop_source_cache

        orient_bytes = asyncio.run(
            service.render_eye_crop(
                str(orient_jpg),
                x=0.10,
                y=0.10,
                w=0.20,
                h=0.20,
                max_edge=300,
                fmt="jpeg",
            )
        )
        with Image.open(BytesIO(orient_bytes)) as orient_im:
            o_arr = np.asarray(orient_im)
            # Must hit the bright green quadrant rather than blue background
            assert float(np.mean(o_arr[:, :, 1])) > 190.0
            assert float(np.mean(o_arr[:, :, 2])) < 60.0
    finally:
        mp.undo()


def test_raw_fallback_preview_scan_is_size_bounded(tmp_path: Path) -> None:
    import pytest

    from portrait_craft.culling import ai_cull

    # Create a non-TIFF container (.cr3) containing malformed SOI noise + a >25KB valid embedded JPEG
    jpg_buf = BytesIO()
    noise_rgb = np.random.default_rng(7).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    Image.fromarray(noise_rgb, mode="RGB").save(jpg_buf, format="JPEG", quality=92)
    valid_jpeg = jpg_buf.getvalue()
    assert len(valid_jpeg) > 25000

    cr3_path = tmp_path / "sample.cr3"
    # Malformed huge SOI prefix (> chunk size) followed by valid embedded preview JPEG
    cr3_path.write_bytes(b"ftypcrx " + b"\xff\xd8\xff" + (b"\x00" * 70_000) + valid_jpeg + b"\x00" * 4096)

    mp = pytest.MonkeyPatch()

    def _forbid_read_bytes(self: Path) -> bytes:
        raise AssertionError("unbounded read_bytes() must not be called on RAW files")

    mp.setattr(Path, "read_bytes", _forbid_read_bytes)
    mp.setattr(ai_cull, "_RAW_SCAN_CHUNK_BYTES", 16 * 1024)
    mp.setattr(ai_cull, "_MAX_RAW_PREVIEW_BYTES", 512 * 1024)
    try:
        preview, _captured = ai_cull._extract_raw_preview_and_exif(cr3_path)
        assert preview is not None
        assert preview.size == (640, 480)

        # Oversized RAW beyond file budget fails cleanly before reading contents
        mp.setattr(ai_cull, "_MAX_RAW_FILE_BYTES", 4096)
        with pytest.raises(ValueError, match="safe culling size budget"):
            ai_cull._extract_raw_preview_and_exif(cr3_path)
    finally:
        mp.undo()

    # RAW container orientation=6 applies to scanned fallback JPEGs lacking EXIF orientation
    import tifffile

    rot_dng = tmp_path / "rotated_fallback.dng"
    tifffile.imwrite(
        rot_dng,
        np.zeros((16, 16), dtype=np.uint16),
        photometric="minisblack",
        extratags=[("Orientation", "H", 1, 6, False)],
    )
    # Append untagged >25KB landscape JPEG (width=640, height=480); orientation=6 -> (480, 640)
    with rot_dng.open("ab") as fh:
        fh.write(valid_jpeg)
    rot_preview, _ = ai_cull._extract_raw_preview_and_exif(rot_dng)
    assert rot_preview is not None
    assert rot_preview.size == (480, 640)


def test_source_preview_preserves_16bit_grayscale_tonality(tmp_path: Path) -> None:
    gray16 = np.full((320, 480), 32768, dtype=np.uint16)
    png16_path = tmp_path / "midtone_16bit.png"
    ok, encoded = cv2.imencode(".png", gray16)
    assert ok
    png16_path.write_bytes(encoded.tobytes())

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    thumb = asyncio.run(container.pipeline.source_preview(png16_path, max_edge=320))
    assert max(thumb.size) == 320
    mean_luma = float(np.mean(np.asarray(thumb)))
    assert 95.0 <= mean_luma <= 165.0


def test_culling_16bit_tonality_concurrent_eye_crop_and_lossless_budget(tmp_path: Path) -> None:
    import pytest

    from portrait_craft.culling import ai_cull

    gray16 = np.full((320, 480), 32768, dtype=np.uint16)
    png16_path = tmp_path / "midtone_cull_16bit.png"
    ok, encoded = cv2.imencode(".png", gray16)
    assert ok
    png16_path.write_bytes(encoded.tobytes())

    decoded_rgb = ai_cull._read_bounded_raster_rgb(png16_path, max_edge=320)
    assert max(decoded_rgb.size) == 320
    assert 95.0 <= float(np.mean(np.asarray(decoded_rgb))) <= 165.0

    # Concurrent 8x eye-crop requests on the same photo serialize/share source decode once
    decode_calls = 0
    orig_decode = ai_cull._decode_native_source_for_crop

    async def tracked_decode(path: Path, *, darktable: object | None = None) -> Image.Image:
        nonlocal decode_calls
        decode_calls += 1
        return await orig_decode(path, darktable=darktable)  # type: ignore[arg-type]

    svc = SmartCullService(path_guard=PathGuard([tmp_path], [tmp_path]))
    mp = pytest.MonkeyPatch()
    mp.setattr(ai_cull, "_decode_native_source_for_crop", tracked_decode)
    try:
        async def _run_8_crops() -> list[bytes]:
            return await asyncio.gather(
                *[
                    svc.render_eye_crop(
                        str(png16_path),
                        x=0.10 + i * 0.05,
                        y=0.20,
                        w=0.15,
                        h=0.15,
                        max_edge=128,
                    )
                    for i in range(8)
                ]
            )

        crops = asyncio.run(_run_8_crops())
        assert len(crops) == 8
        assert decode_calls == 1
        for raw in crops:
            with Image.open(BytesIO(raw)) as out_im:
                assert 95.0 <= float(np.mean(np.asarray(out_im))) <= 165.0

        # Non-JPEG lossless rasters exceeding _MAX_LOSSLESS_SOURCE_PIXELS fail before decoding pixels
        svc_fresh = SmartCullService(path_guard=PathGuard([tmp_path], [tmp_path]))
        mp.setattr(ai_cull, "_MAX_LOSSLESS_SOURCE_PIXELS", 100_000)
        with pytest.raises(ValueError, match="safe culling pixel limit"):
            asyncio.run(
                svc_fresh.render_eye_crop(
                    str(png16_path),
                    x=0.1,
                    y=0.1,
                    w=0.2,
                    h=0.2,
                    max_edge=128,
                )
            )
    finally:
        mp.undo()


def test_raw_decoding_runs_off_asyncio_event_loop(tmp_path: Path) -> None:
    import threading

    import pytest

    from portrait_craft.culling import ai_cull

    jpg_buf = BytesIO()
    noise = np.random.default_rng(11).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    Image.fromarray(noise, mode="RGB").save(jpg_buf, format="JPEG", quality=92)
    assert len(jpg_buf.getvalue()) > 25000
    cr3_path = tmp_path / "async_offload.cr3"
    cr3_path.write_bytes(b"ftypcrx " + b"\x00" * 30_000 + jpg_buf.getvalue())

    orig_extract = ai_cull._extract_raw_preview_and_exif
    call_threads: list[int] = []
    collect_threads: list[int] = []

    def tracked_extract(raw_path: Path) -> tuple[Image.Image | None, datetime | None]:
        call_threads.append(threading.get_ident())
        return orig_extract(raw_path)

    svc = SmartCullService(
        path_guard=PathGuard([tmp_path], [tmp_path]),
        face_analyzer=_SyntheticCullFaceAnalyzer({}),
    )
    orig_collect = svc._collect_targets

    def tracked_collect(**kwargs: object) -> tuple[str, list[Path]]:
        collect_threads.append(threading.get_ident())
        return orig_collect(**kwargs)  # type: ignore[arg-type]

    mp = pytest.MonkeyPatch()
    mp.setattr(ai_cull, "_extract_raw_preview_and_exif", tracked_extract)
    mp.setattr(svc, "_collect_targets", tracked_collect)
    try:
        async def _verify() -> int:
            loop_tid = threading.get_ident()
            rgb, _ = await ai_cull._decode_source_for_culling(cr3_path)
            crop_src = await ai_cull._decode_native_source_for_crop(cr3_path)
            assert rgb.shape[:2] == (480, 640)
            assert crop_src.size == (640, 480)
            job = await svc.start_job(paths=[str(cr3_path)])
            while job.status in {"queued", "running"}:
                await asyncio.sleep(0.01)
                job = svc.get_job(job.job_id)
            assert job.status == "completed"
            return loop_tid

        loop_thread_id = asyncio.run(_verify())
    finally:
        mp.undo()

    assert len(call_threads) >= 2
    assert all(tid != loop_thread_id for tid in call_threads)
    assert len(collect_threads) >= 2
    assert all(tid != loop_thread_id for tid in collect_threads)


def test_malformed_raster_fallback_enforces_byte_budget(tmp_path: Path) -> None:
    import pytest

    from portrait_craft.culling import ai_cull

    malformed_jpg = tmp_path / "malformed_huge.jpg"
    malformed_jpg.write_bytes(b"NOT_A_VALID_JPEG_HEADER_" * 1024)

    mp = pytest.MonkeyPatch()

    def _forbid_fromfile(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("unbounded np.fromfile() must not be used on malformed raster fallback")

    mp.setattr(np, "fromfile", _forbid_fromfile)
    mp.setattr(ai_cull, "_MAX_RASTER_FALLBACK_BYTES", 2048)
    try:
        with pytest.raises(ValueError, match="safe culling size budget"):
            ai_cull._read_bounded_raster_rgb(malformed_jpg)

        svc = SmartCullService(path_guard=PathGuard([tmp_path], [tmp_path]))
        with pytest.raises(ValueError, match="safe culling size budget"):
            asyncio.run(svc.render_eye_crop(str(malformed_jpg), x=0.1, y=0.1, w=0.2, h=0.2))
    finally:
        mp.undo()


def test_culling_preserves_display_path_for_allowed_image_symlink(tmp_path: Path) -> None:
    import pytest

    album = tmp_path / "album"
    originals = tmp_path / "originals"
    album.mkdir()
    originals.mkdir()

    spec = _SyntheticFaceSpec(0.5, 0.45, 0.25, 0.40, eye_open_ratio=0.35, smile_lift=0.06)
    tag = (60, 180, 90)
    real_target = originals / "a.jpg"
    alias_link = album / "alias.jpg"
    img_arr = _tag_image(_render_portrait_scene([spec]), tag)
    Image.fromarray(img_arr).save(real_target, quality=95)
    alias_link.write_bytes(b"symlink-placeholder")

    orig_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == alias_link:
            return real_target
        return orig_resolve(self, strict=strict)

    analyzer = _SyntheticCullFaceAnalyzer({tag: [spec]})
    svc = SmartCullService(
        path_guard=PathGuard([album, originals], [tmp_path / "out"]),
        face_analyzer=analyzer,
    )
    mp = pytest.MonkeyPatch()
    mp.setattr(Path, "resolve", fake_resolve)
    try:
        report = asyncio.run(svc.analyze(folder=str(album)))
        assert len(report.photos) == 1
        assert report.photos[0].path == str(alias_link)
        assert report.photos[0].filename == "alias.jpg"
        assert report.groups[0].best_path == str(alias_link)

        applied = asyncio.run(svc.apply_strategy(analyses=report.photos, strategy="best_per_burst"))
        assert str(alias_link) in applied.updated
        assert str(real_target) not in applied.updated
    finally:
        mp.undo()

