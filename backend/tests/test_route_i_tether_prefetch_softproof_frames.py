"""Route I automated verification: Live Auto-Grade Tether, preemptible ±1 prefetch,
ICC soft-proofing & gamut warning, WebP+ICC+EXIF export, Master EXIF art frames & Before/After promo.
"""

from __future__ import annotations

import asyncio
import hashlib
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import ExifTags, Image, ImageCms

from portrait_craft.api.app import create_app
from portrait_craft.core.art_frame import (
    apply_art_frame,
    build_art_frame_copy,
    build_before_after_promo,
)
from portrait_craft.core.exif_meta import PhotoExifSummary
from portrait_craft.core.models import (
    ArtFrameSettings,
    ComputeMode,
    TetherRequest,
    TetherSettingsUpdate,
)
from portrait_craft.core.precision import WorkingImage, extract_source_exif, save_working_image
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.soft_proof import evaluate_soft_proof, render_soft_proof_overlay
from portrait_craft.runtime import create_container


def _make_sample_jpeg_with_exif(path: Path, size: tuple[int, int] = (320, 240)) -> str:
    """Create a synthetic portrait-like JPEG with valid camera EXIF metadata and return SHA-256."""
    h, w = size[1], size[0]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(110 + (x / w) * 90, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(95 + (y / h) * 80, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(85 + ((x + y) / (w + h)) * 70, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "SONY"
    exif[ExifTags.Base.Model] = "ILCE-7RM5"
    exif[ExifTags.Base.DateTime] = "2026:12:09 14:30:00"
    exif[ExifTags.Base.Orientation] = 1
    img.save(path, format="JPEG", quality=94, exif=exif.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_soft_proof_flags_wide_gamut_crimson_and_preserves_neutral_gray() -> None:
    rgb = np.zeros((64, 64, 3), dtype=np.float32)
    # Left half: neutral gray (in gamut for both Display P3 and sRGB)
    rgb[:, :32, :] = np.array([0.48, 0.48, 0.48], dtype=np.float32)
    # Right half: Display P3 vivid primary red (exceeds sRGB gamut)
    rgb[:, 32:, :] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    ev = evaluate_soft_proof(rgb, target_space="srgb", source_space="display_p3")
    assert ev.total_pixels == 64 * 64
    assert ev.gamut_mask[:, :32].sum() == 0
    assert ev.gamut_mask[:, 32:].all()
    assert ev.out_of_gamut_pct == pytest.approx(50.0, abs=0.1)

    overlay, ev2 = render_soft_proof_overlay(
        rgb,
        target_space="srgb",
        source_space="display_p3",
        warn_gamut=True,
    )
    assert ev2.out_of_gamut_pixels == 64 * 32
    # Neutral gray half remains untouched; out-of-gamut half is visibly tinted toward fluorescent cyan.
    assert np.allclose(overlay[:, :32, :], rgb[:, :32, :], atol=1e-2)
    assert float(overlay[:, 32:, 1].mean()) > 0.55


@pytest.mark.parametrize(
    ("color_space", "expected_desc"),
    [
        ("srgb", "srgb"),
        ("display_p3", "display p3"),
        ("adobe_rgb", "adobe rgb"),
    ],
)
def test_webp_export_embeds_target_icc_profile_and_exif(
    tmp_path: Path,
    color_space: str,
    expected_desc: str,
) -> None:
    src = tmp_path / "src.jpg"
    _make_sample_jpeg_with_exif(src, size=(160, 120))
    source_exif = extract_source_exif(src)
    assert source_exif is not None

    arr = np.linspace(0.08, 0.92, 120 * 160 * 3, dtype=np.float32).reshape(120, 160, 3)
    working = WorkingImage(arr.copy())
    out_lossy = tmp_path / f"export_{color_space}.webp"
    save_working_image(
        working,
        out_lossy,
        export_format="webp",
        bit_depth=8,
        quality=92,
        lossless=False,
        export_color_space=color_space,
        exif_bytes=source_exif,
    )
    assert out_lossy.is_file()
    with Image.open(out_lossy) as opened:
        assert opened.format == "WEBP"
        icc = opened.info.get("icc_profile")
        assert icc is not None and len(icc) > 100
        desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(icc))).casefold()
        assert expected_desc in desc
        loaded_exif = opened.getexif()
        assert loaded_exif.get(ExifTags.Base.Model) == "ILCE-7RM5"

    # Lossless WebP in sRGB must preserve exact 8-bit quantized pixels with MAE == 0.
    if color_space == "srgb":
        out_lossless = tmp_path / "export_lossless.webp"
        save_working_image(
            working,
            out_lossless,
            export_format="webp",
            bit_depth=8,
            quality=100,
            lossless=True,
            export_color_space="srgb",
            exif_bytes=source_exif,
        )
        expected_u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        with Image.open(out_lossless) as opened:
            actual_u8 = np.asarray(opened.convert("RGB"), dtype=np.uint8)
            assert opened.info.get("icc_profile") is not None
        assert float(np.abs(actual_u8.astype(np.float32) - expected_u8.astype(np.float32)).mean()) == 0.0


def test_webp_rejects_16bit_export(tmp_path: Path) -> None:
    arr = np.full((32, 32, 3), 0.5, dtype=np.float32)
    with pytest.raises(ValueError, match="WebP supports only 8-bit"):
        save_working_image(
            WorkingImage(arr),
            tmp_path / "bad.webp",
            export_format="webp",
            bit_depth=16,
        )


@pytest.mark.parametrize("style", ["gallery_white", "dark_minimal", "film_strip"])
def test_art_frame_styles_and_exif_fallback(style: str) -> None:
    rng = np.random.default_rng(7)
    arr = rng.uniform(0.15, 0.85, size=(240, 320, 3)).astype(np.float32)
    working = WorkingImage(arr.copy())
    exif = PhotoExifSummary(
        camera_make="SONY",
        camera_model="ILCE-7RM5",
        lens_model="FE 50mm F1.2 GM",
        focal_length_mm=50.0,
        aperture_f=1.4,
        shutter_display="1/250s",
        iso=100,
        captured_at="2026:12:09 14:30:00",
        display_line="ILCE-7RM5 · FE 50mm F1.2 GM · 50mm · f/1.4 · 1/250s · ISO 100",
    )
    settings = ArtFrameSettings(
        enabled=True,
        style=style,  # type: ignore[arg-type]
        show_camera=True,
        show_lens=True,
        show_exif_params=True,
        show_date=True,
        signature="PortraitCraft QA",
    )
    framed = apply_art_frame(working, exif, settings)
    fw, fh = framed.size
    assert fh > 240
    if style == "film_strip":
        assert fw == 320
        # Film strip keeps photo pixels verbatim at top-left (0, 0).
        assert np.allclose(framed.rgb[:240, :320], arr, atol=1e-6)
    else:
        assert fw > 320

    # Graceful fallback when EXIF is completely missing
    fallback_copy = build_art_frame_copy(
        None,
        ArtFrameSettings(enabled=True, style=style, custom_title="", signature="陈浩摄影工作室"),  # type: ignore[arg-type]
    )
    assert fallback_copy.primary_left == "陈浩摄影工作室"
    framed_no_exif = apply_art_frame(working, None, ArtFrameSettings(enabled=True, style=style))  # type: ignore[arg-type]
    assert framed_no_exif.size[1] > 240


@pytest.mark.parametrize("layout", ["split_vertical", "side_by_side"])
def test_before_after_promo_builds_clean_card(layout: str) -> None:
    before = WorkingImage(np.full((240, 320, 3), 0.35, dtype=np.float32))
    after = WorkingImage(np.full((240, 320, 3), 0.72, dtype=np.float32))
    promo = build_before_after_promo(
        before,
        after,
        layout=layout,  # type: ignore[arg-type]
        signature="PortraitCraft Studio",
    )
    pw, ph = promo.size
    assert ph > 240
    if layout == "side_by_side":
        assert pw > 640
    else:
        assert pw == 320
        # Left side reflects darker before image, right side reflects brighter after image.
        assert float(promo.rgb[120, 60].mean()) < float(promo.rgb[120, 260].mean())


@pytest.mark.asyncio
async def test_pipeline_end_to_end_webp_art_frame_and_before_after(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    src = in_dir / "portrait_01.jpg"
    src_sha = _make_sample_jpeg_with_exif(src, size=(320, 240))

    container = create_container(read_roots=[in_dir], write_roots=[out_dir])
    preset = resolve_preset(
        "natural_portrait",
        export_format="webp",
        export_bit_depth=8,
        export_color_space="display_p3",
        export_quality=90,
        webp_lossless=False,
        create_psd=False,
        create_proof=False,
        art_frame=ArtFrameSettings(enabled=True, style="gallery_white", signature="Studio Test"),
        export_before_after=True,
        before_after_layout="split_vertical",
    )
    result = await container.pipeline.process_image(src, out_dir, preset, ComputeMode.LOCAL)
    assert result.status == "succeeded"
    assert result.output_export_path is not None
    assert result.output_before_after_path is not None

    export_file = Path(result.output_export_path)
    compare_file = Path(result.output_before_after_path)
    assert export_file.suffix == ".webp" and export_file.is_file()
    assert compare_file.suffix == ".webp" and compare_file.is_file()

    with Image.open(export_file) as im:
        assert im.format == "WEBP"
        assert im.size[0] > 320 and im.size[1] > 240
        icc = im.info.get("icc_profile")
        assert icc is not None
        assert "display p3" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(icc))).casefold()

    # Source original remains strictly untouched.
    assert hashlib.sha256(src.read_bytes()).hexdigest() == src_sha


@pytest.mark.asyncio
async def test_tether_live_auto_grade_and_settings_hot_update(tmp_path: Path) -> None:
    watch_dir = tmp_path / "camera_hot"
    session_dir = tmp_path / "session_imports"
    watch_dir.mkdir()
    container = create_container(read_roots=[watch_dir, session_dir], write_roots=[session_dir])
    container.tether_manager.poll_interval = 0.05
    container.tether_manager.stable_polls = 1

    session = await container.tether_manager.start_session(
        TetherRequest(
            watch_dir=str(watch_dir),
            session_dir=str(session_dir),
            recursive=False,
            auto_grade=True,
            auto_advance=True,
            live_preset="natural_portrait",
        )
    )
    assert session.auto_grade is True
    assert session.auto_advance is True
    assert session.live_preset == "natural_portrait"

    received = []

    async def _collect_one() -> None:
        async for update in container.tether_manager.subscribe(session.session_id):
            received.append(update)
            if update.event_type == "capture":
                return

    sub_task = asyncio.create_task(_collect_one())
    await asyncio.sleep(0.08)

    incoming = watch_dir / "shot_001.jpg"
    incoming_sha = _make_sample_jpeg_with_exif(incoming, size=(240, 180))

    await asyncio.wait_for(sub_task, timeout=10.0)
    captures = [u.capture for u in received if u.capture is not None]
    assert len(captures) == 1
    cap = captures[0]
    assert cap.auto_graded is True
    assert cap.grade_preset == "natural_portrait"
    assert cap.preview_warmed is True
    assert cap.sha256 == incoming_sha
    assert hashlib.sha256(incoming.read_bytes()).hexdigest() == incoming_sha

    updated = await container.tether_manager.update_settings(
        session.session_id,
        TetherSettingsUpdate(auto_advance=False, live_preset="commercial_portrait"),
    )
    assert updated.auto_advance is False
    assert updated.live_preset == "commercial_portrait"

    await container.tether_manager.stop_session(session.session_id)


@pytest.mark.asyncio
async def test_neighbor_prefetch_caches_and_yields_to_foreground(tmp_path: Path) -> None:
    in_dir = tmp_path / "photos"
    in_dir.mkdir()
    p1 = in_dir / "frame_01.jpg"
    p2 = in_dir / "frame_02.jpg"
    _make_sample_jpeg_with_exif(p1, size=(320, 240))
    _make_sample_jpeg_with_exif(p2, size=(320, 240))

    container = create_container(read_roots=[in_dir], write_roots=[tmp_path])
    pipeline = container.pipeline

    first = await pipeline.prefetch_preview(p1)
    assert first["warmed"] is True
    assert first["cached"] is False
    assert first["cancelled"] is False

    second = await pipeline.prefetch_preview(p1)
    assert second["warmed"] is True
    assert second["cached"] is True

    # Simulate foreground preemption occurring during background decode: prefetch must cancel cleanly.
    orig_loader = pipeline._load_source_working_srgb

    async def _preempted_loader(source_path: Path, *, half_size: bool = False) -> WorkingImage:
        img = await orig_loader(source_path, half_size=half_size)
        pipeline._foreground_generation += 1
        return img

    pipeline._load_source_working_srgb = _preempted_loader  # type: ignore[method-assign]
    preempted = await pipeline.prefetch_preview(p2)
    assert preempted["cancelled"] is True
    assert preempted["warmed"] is False


async def test_concurrent_previews_share_one_decode_per_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "frame.jpg"
    _make_sample_jpeg_with_exif(source)
    pipeline = create_container(read_roots=[tmp_path]).pipeline
    loader = AsyncMock(wraps=pipeline._load_source_working_srgb)
    monkeypatch.setattr(pipeline, "_load_source_working_srgb", loader)
    for get_entry in (pipeline._get_or_build_preview_entry, pipeline._get_or_build_fullres_entry):
        loader.reset_mock()
        entries = await asyncio.gather(*(get_entry(source) for _ in range(4)))
        assert loader.await_count == 1
        assert all(entry is entries[0] for entry in entries)


async def test_disk_thumbnail_hits_respect_memory_cache_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = create_container(read_roots=[tmp_path]).pipeline
    thumb = Image.new("RGB", (64, 48))
    monkeypatch.setattr(pipeline._disk_thumb_cache, "get", lambda *args: thumb)
    for index in range(132):
        source = tmp_path / f"frame-{index}.jpg"
        source.touch()
        assert await pipeline.source_preview(source, max_edge=64) is thumb
    assert len(pipeline._source_thumb_cache) == 128
    assert next(iter(pipeline._source_thumb_cache))[0] == str(tmp_path / "frame-4.jpg")


def test_api_prefetch_and_social_card_routes(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    src = in_dir / "hero.jpg"
    _make_sample_jpeg_with_exif(src, size=(280, 210))

    container = create_container(read_roots=[in_dir], write_roots=[out_dir])
    api = create_app(container, review_admin_token="route-i-test-token")
    headers = {"X-Review-Admin-Token": "route-i-test-token"}
    with TestClient(api, headers=headers) as client:
        pf = client.post("/api/preview/prefetch", json={"input_path": str(src)})
        assert pf.status_code == 200
        pf_body = pf.json()
        assert pf_body["warmed"] is True
        assert pf_body["cancelled"] is False

        card = client.post(
            "/api/export/social-card",
            json={
                "input_path": str(src),
                "mode": "art_frame",
                "output_dir": str(out_dir),
                "preview_only": False,
                "export_format": "webp",
                "export_color_space": "display_p3",
                "art_frame": {
                    "enabled": True,
                    "style": "dark_minimal",
                    "signature": "PortraitCraft API Test",
                },
            },
        )
        assert card.status_code == 200
        body = card.json()
        assert body["preview_data_url"].startswith("data:image/jpeg;base64,")
        assert body["format"] == "webp"
        assert body["has_icc"] is True
        assert body["output_path"] and Path(body["output_path"]).is_file()
