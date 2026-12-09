"""Route A foundation tests: rawpy 16-bit RAW decoder, AI Auto-Pilot & 3D semantic LUT color match."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.adapters.rawpy_decoder import (
    RawpyAdapter,
    linear_prophoto_to_working_srgb,
    soft_highlight_rolloff,
)
from portrait_craft.api.app import create_app
from portrait_craft.core.luts import apply_lut_float, parse_cube, serialize_cube
from portrait_craft.core.models import ColorMatchSettings
from portrait_craft.retouch.autopilot import compute_autopilot
from portrait_craft.retouch.color_match import (
    SemanticLut3DColorMatchTransform,
    prepare_color_match,
)
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.tonal_math import rgb_to_lab_float
from portrait_craft.runtime import create_container


def _make_synthetic_face(h: int, w: int, *, child_proportions: bool = False) -> tuple[AnalyzedFace, np.ndarray]:
    cx, cy = w * 0.5, h * 0.48
    rx, ry = (w * 0.24, h * 0.18) if child_proportions else (w * 0.16, h * 0.22)
    # Start from a centered neutral cloud and place key anatomical landmarks cleanly
    landmarks = np.tile(np.array([[cx, cy]], dtype=np.float32), (468, 1))
    # Face oval & anatomical anchor indices used by face_axes & estimate_face_demographics
    landmarks[10] = [cx, cy - ry]  # forehead top
    landmarks[152] = [cx, cy + ry]  # chin bottom
    landmarks[234] = [cx - rx, cy]  # right cheek outer
    landmarks[454] = [cx + rx, cy]  # left cheek outer
    landmarks[172] = [cx - rx * 0.78, cy + ry * 0.55]  # jaw right
    landmarks[397] = [cx + rx * 0.78, cy + ry * 0.55]  # jaw left
    if child_proportions:
        landmarks[6] = [cx, cy + ry * 0.12]
        landmarks[2] = [cx, cy + ry * 0.56]  # short lower third (0.22) & short nose (0.22)
        eye_span = rx * 0.62
    else:
        landmarks[6] = [cx, cy - ry * 0.28]  # adult bridge
        landmarks[2] = [cx, cy + ry * 0.18]  # adult nose base (~0.36 lower third)
        eye_span = rx * 0.26

    # Place left/right eye clusters around realistic horizontal positions
    from mediapipe.python.solutions.face_mesh_connections import (
        FACEMESH_LEFT_EYE,
        FACEMESH_LEFT_EYEBROW,
        FACEMESH_RIGHT_EYE,
        FACEMESH_RIGHT_EYEBROW,
    )

    for idx_i, pt_idx in enumerate(sorted({i for e in FACEMESH_RIGHT_EYE for i in e})):
        t = (idx_i / 15.0) - 0.5
        landmarks[pt_idx] = [cx - rx * 0.42 + t * eye_span, cy - ry * 0.18]
    for idx_i, pt_idx in enumerate(sorted({i for e in FACEMESH_LEFT_EYE for i in e})):
        t = (idx_i / 15.0) - 0.5
        landmarks[pt_idx] = [cx + rx * 0.42 + t * eye_span, cy - ry * 0.18]
    for pt_idx in {i for e in FACEMESH_RIGHT_EYEBROW for i in e}:
        landmarks[pt_idx] = [cx - rx * 0.42, cy - ry * 0.34]
    for pt_idx in {i for e in FACEMESH_LEFT_EYEBROW for i in e}:
        landmarks[pt_idx] = [cx + rx * 0.42, cy - ry * 0.34]

    yy, xx = np.ogrid[:h, :w]
    ell = ((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2
    skin_bool = ell <= 1.0
    skin_mask = np.where(skin_bool, 255, 0).astype(np.uint8)
    bounds = (
        max(0, int(cx - rx)),
        max(0, int(cy - ry)),
        min(w, int(cx + rx)),
        min(h, int(cy + ry)),
    )
    return AnalyzedFace(landmarks=landmarks, skin_mask=skin_mask, bounds=bounds), skin_bool


# ---------------------------------------------------------------------------
# 1. Built-in rawpy 16-bit Linear RAW Decoder & Routing
# ---------------------------------------------------------------------------


def test_soft_highlight_rolloff_is_monotonic_and_preserves_headroom() -> None:
    ramp = np.linspace(0.0, 2.0, 201, dtype=np.float32).reshape(201, 1, 1)
    rgb = np.repeat(ramp, 3, axis=2)
    rolled = soft_highlight_rolloff(rgb, threshold=0.80)

    # Below threshold: identity; above threshold: strictly increasing and bounded < 1.0
    below = rolled[:81, 0, 0]
    np.testing.assert_allclose(below, ramp[:81, 0, 0], atol=1e-6)
    above = rolled[80:, 0, 0]
    assert np.all(np.diff(above) > 0.0)
    assert float(above[-1]) < 1.0
    assert float(above[-1]) > 0.94

    working = linear_prophoto_to_working_srgb(rgb)
    assert working.rgb.dtype == np.float32
    assert float(working.rgb.min()) >= 0.0
    assert float(working.rgb.max()) <= 1.0


async def test_rawpy_adapter_uses_file_handle_for_chinese_paths_and_outputs_16bit_tiff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cn_dir = tmp_path / "客户原片_婚礼"
    cn_dir.mkdir(parents=True)
    raw_file = cn_dir / "新娘特写.arw"
    raw_file.write_bytes(b"FAKE-ARW-BYTES")

    received_args: list[Any] = []
    received_kwargs: list[dict[str, Any]] = []

    class _FakeRawContext:
        def __enter__(self) -> _FakeRawContext:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def postprocess(self, **kwargs: Any) -> np.ndarray:
            received_kwargs.append(kwargs)
            # 16-bit linear ProPhoto gradient with bright highlights
            grad = np.linspace(2000, 65000, 32 * 24, dtype=np.uint16).reshape(24, 32)
            return np.stack([grad, (grad * 0.92).astype(np.uint16), (grad * 0.85).astype(np.uint16)], axis=-1)

    fake_rawpy = SimpleNamespace(
        __version__="0.28.0-fake",
        libraw_version=(0, 22, 2),
        ColorSpace=SimpleNamespace(ProPhoto=4),
        HighlightMode=SimpleNamespace(Clip=0, Ignore=1, Blend=2, ReconstructDefault=5),
        imread=lambda src: (received_args.append(src), _FakeRawContext())[1],
    )
    monkeypatch.setattr("portrait_craft.adapters.rawpy_decoder._import_rawpy", lambda: fake_rawpy)

    adapter = RawpyAdapter()
    assert adapter.is_available() is True

    # Must refuse writing into RAW source directory
    with pytest.raises(ValueError, match="Refusing to write"):
        await adapter.develop_to_tiff(raw_file, cn_dir / "bad.tif")

    out_dir = tmp_path / "_work"
    out_tif = await adapter.develop_to_tiff(raw_file, out_dir / "新娘特写_raw.tif")
    assert out_tif.is_file()
    assert len(received_args) == 1
    # Verify a binary file stream was passed (safe on Windows non-ASCII paths), never raw str/Path
    assert isinstance(received_args[0], io.BufferedIOBase)
    assert received_kwargs[0]["output_bps"] == 16
    assert received_kwargs[0]["gamma"] == (1, 1)
    assert received_kwargs[0]["no_auto_bright"] is True
    assert received_kwargs[0]["highlight_mode"] == 5

    data = tifffile.imread(out_tif)
    assert data.dtype == np.uint16
    assert data.shape == (24, 32, 3)


async def test_pipeline_raw_decode_routes_rawpy_by_default_and_darktable_for_xmp(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    src_dir.mkdir()
    work_dir.mkdir()
    raw_plain = src_dir / "shot_plain.dng"
    raw_xmp = src_dir / "shot_xmp.dng"
    raw_plain.write_bytes(b"RAW")
    raw_xmp.write_bytes(b"RAW")
    (src_dir / "shot_xmp.dng.xmp").write_text("<x:xmpmeta/>", encoding="utf-8")

    calls: list[str] = []

    class _StubRawpy(RawpyAdapter):
        def is_available(self) -> bool:
            return True

        async def develop_to_tiff(self, raw_path: Path, output_tiff_path: Path, **_: Any) -> Path:
            calls.append(f"rawpy:{raw_path.name}")
            output_tiff_path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(output_tiff_path, np.full((8, 8, 3), 32000, dtype=np.uint16))
            return output_tiff_path

    class _StubDarktable(DarktableAdapter):
        def discover_cli(self) -> Path | None:
            return tmp_path / "fake-darktable-cli"

        async def develop_to_tiff(self, raw_path: Path, output_tiff_path: Path, **_: Any) -> Path:
            calls.append(f"darktable:{raw_path.name}")
            output_tiff_path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(output_tiff_path, np.full((8, 8, 3), 32000, dtype=np.uint16))
            return output_tiff_path

    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path],
        darktable=_StubDarktable(),
        raw_decoder=_StubRawpy(),
    )
    await container.pipeline._stage_raw_decode(raw_plain, work_dir)
    await container.pipeline._stage_raw_decode(raw_xmp, work_dir)
    assert calls == ["rawpy:shot_plain.dng", "darktable:shot_xmp.dng"]


def test_health_endpoint_reports_rawpy_available(tmp_path: Path) -> None:
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert "rawpy" in body["tools"]
        assert body["tools"]["rawpy"]["available"] is True
        assert body["tools"]["rawpy"]["highlight_reconstruction"] is True


# ---------------------------------------------------------------------------
# 2. AI Auto-Pilot: Backlit, Overexposed, Underexposed & WB Skin Anchoring
# ---------------------------------------------------------------------------


def test_autopilot_detects_backlit_overexposed_underexposed_and_wb_scenarios() -> None:
    h, w = 180, 140
    face, skin_bool = _make_synthetic_face(h, w)

    # A. Backlit portrait: bright background + dark face
    backlit = np.full((h, w, 3), 0.90, dtype=np.float32)
    backlit[skin_bool] = np.array([0.34, 0.25, 0.21], dtype=np.float32)
    res_backlit = compute_autopilot(backlit, [face])
    assert res_backlit.scene_kind == "backlit"
    assert res_backlit.shadows > 0.30
    assert res_backlit.highlights < -0.30
    assert res_backlit.recommended_preset == "backlit_warm"
    assert res_backlit.auto_subject_adaptation is True
    assert "逆光" in res_backlit.scene_diagnosis

    # B. Overexposed portrait
    over = np.full((h, w, 3), 0.92, dtype=np.float32)
    over[skin_bool] = np.array([0.94, 0.87, 0.82], dtype=np.float32)
    res_over = compute_autopilot(over, [face])
    assert res_over.scene_kind == "overexposed"
    assert res_over.exposure < -0.20
    assert res_over.highlights < -0.25

    # C. Underexposed portrait
    under = np.full((h, w, 3), 0.14, dtype=np.float32)
    under[skin_bool] = np.array([0.24, 0.17, 0.14], dtype=np.float32)
    res_under = compute_autopilot(under, [face])
    assert res_under.scene_kind == "underexposed"
    assert res_under.exposure > 0.25
    assert res_under.shadows > 0.10

    # D. Warm indoor cast -> negative temperature cooling
    warm = np.full((h, w, 3), [0.68, 0.56, 0.34], dtype=np.float32)
    warm[skin_bool] = np.array([0.82, 0.66, 0.40], dtype=np.float32)
    res_warm = compute_autopilot(warm, [face])
    assert res_warm.temperature < -0.10

    # E. Saturated green foliage background + healthy neutral skin -> skin anchor prevents extreme magenta shift
    green_bg = np.full((h, w, 3), [0.22, 0.64, 0.24], dtype=np.float32)
    green_bg[skin_bool] = np.array([0.82, 0.65, 0.56], dtype=np.float32)
    res_green = compute_autopilot(green_bg, [face])
    assert abs(res_green.tint) < 0.18

    # F. Child-proportioned subject prioritizes child_safe preset protection
    child_face, _ = _make_synthetic_face(h, w, child_proportions=True)
    res_child = compute_autopilot(backlit, [child_face])
    assert res_child.recommended_preset == "child_safe"


def test_autopilot_api_endpoint_returns_valid_diagnosis(tmp_path: Path) -> None:
    photo = tmp_path / "portrait_dark.png"
    arr = np.full((120, 120, 3), 42, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(photo)

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        res = client.post("/api/edit/autopilot", json={"input_path": str(photo)})
        assert res.status_code == 200
        data = res.json()
        assert data["scene_kind"] == "underexposed"
        assert data["exposure"] > 0.2
        assert isinstance(data["scene_diagnosis"], str) and len(data["scene_diagnosis"]) > 4


# ---------------------------------------------------------------------------
# 3. Semantic 3D LUT Color Match & .cube Roundtrip + Export to Library
# ---------------------------------------------------------------------------


def _make_teal_orange_reference() -> Image.Image:
    h, w = 96, 96
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Dark half: deep teal shadows; Bright half: warm golden-orange highlights
    img[: h // 2, :, :] = np.array([18, 52, 74], dtype=np.uint8)
    img[h // 2 :, :, :] = np.array([236, 178, 122], dtype=np.uint8)
    return Image.fromarray(img, mode="RGB")


def test_semantic_3d_lut_split_toning_skin_protection_and_cube_roundtrip() -> None:
    ref = _make_teal_orange_reference()
    transform = SemanticLut3DColorMatchTransform(ref, histogram_match=False, lut_size=17)

    # Neutral grayscale gradient target
    grad = np.linspace(12, 240, 96, dtype=np.uint8)
    target_arr = np.repeat(grad[:, None, None], 96, axis=1)
    target_arr = np.repeat(target_arr, 3, axis=2)
    target = Image.fromarray(target_arr, mode="RGB")

    stats = transform.estimate_source_stats(target)
    lut_protected = transform.build_cube_lut(stats, protect_skin=True, strength=1.0, title="TealOrange Safe")
    lut_unprotected = transform.build_cube_lut(stats, protect_skin=False, strength=1.0, title="TealOrange Raw")

    # Standard .cube serialization roundtrip
    cube_text = serialize_cube(lut_protected)
    reparsed = parse_cube(cube_text)
    assert reparsed.size == 17
    assert reparsed.title == "TealOrange Safe"
    np.testing.assert_allclose(reparsed.table, lut_protected.table, atol=1e-5)

    # Split-toning check: shadows shift cooler/teal (b* < 0), highlights shift warmer/orange (b* > 0)
    mapped_float = apply_lut_float(target_arr.astype(np.float32) / 255.0, reparsed, strength=1.0)
    mapped_lab = rgb_to_lab_float(mapped_float)
    shadow_b = float(np.mean(mapped_lab[:24, :, 2]))
    highlight_b = float(np.mean(mapped_lab[72:, :, 2]))
    assert shadow_b < -2.0
    assert highlight_b > 2.0

    # In-lattice skin protection: a healthy skin sample shifts significantly less when protect_skin=True
    skin_patch = np.full((16, 16, 3), [216.0 / 255.0, 174.0 / 255.0, 152.0 / 255.0], dtype=np.float32)
    orig_lab = rgb_to_lab_float(skin_patch)[0, 0]
    prot_lab = rgb_to_lab_float(apply_lut_float(skin_patch, lut_protected, strength=1.0))[0, 0]
    raw_lab = rgb_to_lab_float(apply_lut_float(skin_patch, lut_unprotected, strength=1.0))[0, 0]
    chroma_shift_prot = float(np.hypot(prot_lab[1] - orig_lab[1], prot_lab[2] - orig_lab[2]))
    chroma_shift_raw = float(np.hypot(raw_lab[1] - orig_lab[1], raw_lab[2] - orig_lab[2]))
    assert chroma_shift_prot < chroma_shift_raw * 0.65

    # prepare_color_match dispatcher supports lut_3d end-to-end
    prepared = prepare_color_match(
        ref,
        ColorMatchSettings(reference_path="ref.png", method="lut_3d", strength=0.8, protect_skin=True),
    )
    out = prepared.apply(target)
    assert out.size == target.size


def test_export_color_match_lut_api_saves_to_library(tmp_path: Path) -> None:
    ref_path = tmp_path / "cinematic_ref.png"
    src_path = tmp_path / "subject.png"
    _make_teal_orange_reference().save(ref_path)
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8), mode="RGB").save(src_path)

    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path],
        asset_dir=tmp_path / "luts",
    )
    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        res = client.post(
            "/api/color-match/export-lut",
            json={
                "color_match": {
                    "reference_path": str(ref_path),
                    "strength": 0.85,
                    "histogram_match": False,
                    "protect_skin": True,
                    "region_match": False,
                    "method": "lut_3d",
                },
                "input_path": str(src_path),
                "name": "Cinematic Portrait Match",
                "save_to_library": True,
            },
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["filename"].endswith(".cube")
        parsed = parse_cube(payload["cube_content"])
        assert parsed.size == 17
        assert payload["asset"] is not None
        assert payload["asset"]["name"] == "Cinematic Portrait Match"

        listed = client.get("/assets/luts")
        assert listed.status_code == 200
        ids = [item["id"] for item in listed.json()]
        assert payload["asset"]["id"] in ids
