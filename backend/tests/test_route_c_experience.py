"""Route C tests: ID photo smart pupil framing, 300 DPI print sheets & sidecar entrypoint."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft import sidecar_main
from portrait_craft.api.app import create_app
from portrait_craft.core.framing import _build_rectification_homography, _project_points
from portrait_craft.core.id_photo import (
    ID_PHOTO_SPECS,
    PRINT_SHEET_SPECS,
    compose_print_sheet,
    get_id_photo_spec,
    get_print_sheet_spec,
    solve_id_photo_framing,
)
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.runtime import create_container


def _make_tilted_face(
    width: int,
    height: int,
    *,
    cx: float,
    cy: float,
    face_h: float = 260.0,
    tilt_deg: float = 6.0,
) -> AnalyzedFace:
    """Create a 478-point synthetic AnalyzedFace with tilted pupils and realistic head proportions."""
    pts = np.zeros((478, 2), dtype=np.float32)
    rad = math.radians(tilt_deg)
    cos_t, sin_t = math.cos(rad), math.sin(rad)

    def _rot(dx: float, dy: float) -> tuple[float, float]:
        return cx + dx * cos_t - dy * sin_t, cy + dx * sin_t + dy * cos_t

    # Default neutral face body
    pts[:, 0] = cx
    pts[:, 1] = cy
    pts[10] = _rot(0.0, -0.52 * face_h)
    pts[152] = _rot(0.0, 0.48 * face_h)

    eye_dx = 0.24 * face_h
    eye_dy = -0.10 * face_h
    l_eye = _rot(-eye_dx, eye_dy)
    r_eye = _rot(eye_dx, eye_dy)
    pts[468:473] = l_eye
    pts[473:478] = r_eye

    skin_mask = np.zeros((height, width), dtype=np.uint8)
    x0 = max(0, int(cx - face_h * 0.45))
    y0 = max(0, int(cy - face_h * 0.55))
    x1 = min(width, int(cx + face_h * 0.45))
    y1 = min(height, int(cy + face_h * 0.50))
    skin_mask[y0:y1, x0:x1] = 255
    return AnalyzedFace(landmarks=pts, skin_mask=skin_mask, bounds=(x0, y0, x1, y1))


def test_id_photo_and_print_sheet_catalog_dimensions() -> None:
    specs = {spec.id: spec for spec in ID_PHOTO_SPECS}
    assert len(specs) == 8
    assert (specs["one_inch"].width_px, specs["one_inch"].height_px, specs["one_inch"].dpi) == (295, 413, 300)
    assert (specs["small_one_inch"].width_px, specs["small_one_inch"].height_px) == (260, 378)
    assert (specs["large_one_inch"].width_px, specs["large_one_inch"].height_px) == (390, 567)
    assert (specs["two_inch"].width_px, specs["two_inch"].height_px) == (413, 579)
    assert (specs["small_two_inch"].width_px, specs["small_two_inch"].height_px) == (413, 531)
    assert (specs["cn_resident_id"].width_px, specs["cn_resident_id"].height_px) == (358, 441)
    assert (specs["us_visa"].width_px, specs["us_visa"].height_px) == (600, 600)
    assert (specs["corporate_profile"].width_px, specs["corporate_profile"].height_px) == (1200, 1500)

    sheets = {sheet.id: sheet for sheet in PRINT_SHEET_SPECS}
    assert (sheets["6_inch"].width_px, sheets["6_inch"].height_px, sheets["6_inch"].dpi) == (1800, 1200, 300)
    assert (sheets["5_inch"].width_px, sheets["5_inch"].height_px, sheets["5_inch"].dpi) == (1500, 1050, 300)


def test_solve_id_photo_framing_levels_tilted_pupils_and_centers_subject() -> None:
    w, h = 1200, 1600
    face = _make_tilted_face(w, h, cx=660.0, cy=740.0, face_h=280.0, tilt_deg=6.0)
    result = solve_id_photo_framing(
        (w, h),
        [face],
        "one_inch",
        auto_straighten=True,
        backdrop_color="#438EDB",
    )

    assert result.face_detected is True
    assert result.backdrop is not None
    assert result.backdrop.replace_mode == "solid"
    assert result.backdrop.replace_color == "#438EDB"
    assert abs(result.straighten_angle + 6.0) < 0.25

    # Verify projected pupils are level after applying straighten_angle.
    h_o2r = _build_rectification_homography(w, h, result.straighten_angle, 0.0, 0.0)
    l_proj, r_proj = _project_points(
        h_o2r,
        [tuple(face.landmarks[468]), tuple(face.landmarks[473])],
    )
    assert abs(l_proj[1] - r_proj[1]) < 0.5

    assert result.framing.aspect_ratio == "free"
    assert result.framing.crop_box is not None
    nx1, ny1, nx2, ny2 = result.framing.crop_box
    assert 0.0 <= nx1 < nx2 <= 1.0
    assert 0.0 <= ny1 < ny2 <= 1.0
    assert result.eye_center_norm is not None
    assert 0.48 <= result.eye_center_norm[0] <= 0.52


def test_solve_id_photo_framing_fallback_without_face() -> None:
    result = solve_id_photo_framing((1200, 800), [], "us_visa")
    assert result.face_detected is False
    assert result.straighten_angle == 0.0
    assert result.framing.crop_box is not None
    nx1, ny1, nx2, ny2 = result.framing.crop_box
    box_w = (nx2 - nx1) * 1200
    box_h = (ny2 - ny1) * 800
    assert abs(box_w / box_h - 1.0) < 1e-3


def test_compose_print_sheet_maximizes_photo_count_and_preserves_dimensions() -> None:
    spec = get_id_photo_spec("one_inch")
    sheet = get_print_sheet_spec("6_inch")
    single = Image.new("RGB", (spec.width_px, spec.height_px), (67, 142, 219))
    canvas, layout = compose_print_sheet(single, spec, sheet, cut_guides=True)
    assert canvas.size == (layout.canvas_width_px, layout.canvas_height_px)
    assert canvas.size in {(1800, 1200), (1200, 1800)}
    assert layout.photo_count >= 8
    assert layout.dpi == 300


def test_id_photo_api_endpoints_export_300dpi_and_enforce_path_guard(tmp_path: Path) -> None:
    src_dir = tmp_path / "source"
    out_dir = tmp_path / "export"
    src_dir.mkdir()
    out_dir.mkdir()

    src_photo = src_dir / "portrait.jpg"
    Image.new("RGB", (640, 800), (210, 185, 168)).save(src_photo, format="JPEG", quality=92)

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    client = TestClient(create_app(container), client=("127.0.0.1", 50000))

    specs_resp = client.get("/api/id-photo/specs")
    assert specs_resp.status_code == 200
    specs_data = specs_resp.json()
    assert len(specs_data["specs"]) == 8
    assert len(specs_data["sheets"]) == 2
    assert len(specs_data["backdrops"]) == 5

    frame_resp = client.post(
        "/api/id-photo/auto-frame",
        json={
            "input_path": str(src_photo),
            "spec_id": "one_inch",
            "auto_straighten": True,
            "backdrop_color": "blue",
        },
    )
    assert frame_resp.status_code == 200
    frame_data = frame_resp.json()
    assert frame_data["spec"]["id"] == "one_inch"
    assert frame_data["backdrop"]["replace_color"] == "#438EDB"
    assert frame_data["framing"]["crop_box"] is not None

    # Non-destructive guard: exporting into source directory must be rejected with HTTP 403.
    blocked_resp = client.post(
        "/api/id-photo/export-sheet",
        json={
            "input_path": str(src_photo),
            "output_dir": str(src_dir),
            "spec_id": "one_inch",
            "sheet_id": "6_inch",
            "cut_guides": True,
            "export_format": "jpg",
            "preset": "natural_family",
        },
    )
    assert blocked_resp.status_code == 403

    export_resp = client.post(
        "/api/id-photo/export-sheet",
        json={
            "input_path": str(src_photo),
            "output_dir": str(out_dir),
            "spec_id": "one_inch",
            "sheet_id": "6_inch",
            "cut_guides": True,
            "export_format": "jpg",
            "preset": "natural_family",
        },
    )
    assert export_resp.status_code == 200, export_resp.text
    exported = export_resp.json()
    assert exported["layout"]["photo_count"] >= 8
    assert exported["sheet_preview"].startswith("data:image/jpeg;base64,")

    single_path = Path(exported["single_output_path"])
    sheet_path = Path(exported["sheet_output_path"])
    assert single_path.is_file()
    assert sheet_path.is_file()

    with Image.open(single_path) as single_img:
        assert single_img.size == (295, 413)
        dpi = single_img.info.get("dpi")
        assert dpi is not None
        assert (round(dpi[0]), round(dpi[1])) == (300, 300)
        assert single_img.info.get("icc_profile")

    with Image.open(sheet_path) as sheet_img:
        assert sheet_img.size in {(1800, 1200), (1200, 1800)}
        dpi = sheet_img.info.get("dpi")
        assert dpi is not None
        assert (round(dpi[0]), round(dpi[1])) == (300, 300)
        assert sheet_img.info.get("icc_profile")


def test_sidecar_main_self_test_and_null_stdio_safety(tmp_path: Path) -> None:
    data_dir = tmp_path / "sidecar_data"
    assert sidecar_main.main(["--self-test", "--data-dir", str(data_dir)]) == 0

    # Simulate Windows PyInstaller --noconsole where sys.stdout/sys.stderr are None.
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    try:
        sys.stdout = None  # type: ignore[assignment]
        sys.stderr = None  # type: ignore[assignment]
        rc = sidecar_main.main(["--self-test", "--data-dir", str(tmp_path / "noconsole_data")])
        assert rc == 0
        assert sys.stdout is not None
        assert sys.stderr is not None
    finally:
        if sys.stdout is not orig_stdout and hasattr(sys.stdout, "close"):
            sys.stdout.close()
        if sys.stderr is not orig_stderr and sys.stderr is not sys.stdout and hasattr(sys.stderr, "close"):
            sys.stderr.close()
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
