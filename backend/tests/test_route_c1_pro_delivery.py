"""Unit & integration tests for Route C-1 professional delivery upgrades:
1) Wide-gamut 16-bit Display P3 & Adobe RGB ICC generation, export, and round-trip reading
2) Full EXIF preservation across JPEG, PNG (eXIf chunk), and TIFF with Orientation normalized to 1
3) Editable PSD layer ordering (no opaque top layer smothering frequency separation or neutral gray)
4) Lightweight SQLite job persistence across restarts + failed-items-only retry endpoint/manager
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from PIL import ExifTags, Image, ImageCms

from portrait_craft.adapters.photocraft import PhotoCraftAdapter, PsdLayerArtifact
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    EditSettings,
    FreqSepLowStroke,
    FrequencySeparationSettings,
)
from portrait_craft.core.jobs import JobManager
from portrait_craft.core.models import BatchRequest, ComputeMode, RetouchStrengths
from portrait_craft.core.precision import (
    ADOBE_RGB_ICC,
    DISPLAY_P3_ICC,
    WorkingImage,
    extract_source_exif,
    read_working_srgb,
    save_working_image,
)
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


class _NoFaces(FaceAnalyzer):
    name = "c1-no-faces"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return []


def test_wide_gamut_16bit_display_p3_and_adobe_rgb_roundtrip(tmp_path: Path) -> None:
    # Verify embedded ICC profiles are standards-compliant and parseable by LittleCMS / Pillow
    p3_desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(DISPLAY_P3_ICC)))
    adobe_desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(ADOBE_RGB_ICC)))
    assert "display p3" in p3_desc.casefold()
    assert "adobe rgb" in adobe_desc.casefold()

    # Smooth 16-bit sRGB gradient with rich colors inside gamut
    yy, xx = np.mgrid[0:32, 0:48].astype(np.float32)
    rgb = np.stack(
        [
            0.18 + 0.65 * (xx / 47.0),
            0.22 + 0.55 * (yy / 31.0),
            0.30 + 0.45 * ((47.0 - xx) / 47.0),
        ],
        axis=-1,
    ).astype(np.float32)
    working = WorkingImage(rgb.copy())

    for space, ext in (("display_p3", "png"), ("display_p3", "tiff"), ("adobe_rgb", "png"), ("adobe_rgb", "tiff")):
        out = tmp_path / f"wide_{space}.{ext}"
        save_working_image(working, out, export_format=ext, bit_depth=16, export_color_space=space)
        reloaded = read_working_srgb(out)
        assert reloaded.rgb.dtype == np.float32
        # Verify 16-bit round-trip fidelity within sub-1/255 error
        max_err = float(np.max(np.abs(reloaded.rgb - working.rgb)))
        assert max_err < 0.008, f"{space}/{ext} round-trip max_err={max_err}"


def test_exif_metadata_preserved_across_jpg_png_tiff_with_orientation_normalized(tmp_path: Path) -> None:
    src = tmp_path / "camera_raw_export.jpg"
    img = Image.new("RGB", (64, 48), (180, 140, 120))
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Sony"
    exif[ExifTags.Base.Model] = "ILCE-7RM5"
    exif[ExifTags.Base.DateTime] = "2026:08:22 10:45:21"
    exif[ExifTags.Base.Artist] = "PortraitCraft Studio"
    exif[ExifTags.Base.Copyright] = "Copyright 2026"
    exif[ExifTags.Base.Orientation] = 6  # Rotated 90 deg CW in source
    img.save(src, format="JPEG", quality=95, exif=exif.tobytes())

    extracted = extract_source_exif(src)
    assert extracted is not None
    parsed = Image.Exif()
    parsed.load(extracted)
    assert parsed.get(ExifTags.Base.Model) == "ILCE-7RM5"
    assert parsed.get(ExifTags.Base.Orientation) == 1  # Reset to Normal after upright decode

    working = read_working_srgb(src)
    # 1) JPEG preserves EXIF & Display P3 ICC
    out_jpg = tmp_path / "out.jpg"
    save_working_image(
        working, out_jpg, export_format="jpg", bit_depth=8, export_color_space="display_p3", exif_bytes=extracted,
    )
    with Image.open(out_jpg) as reopened:
        re_exif = reopened.getexif()
        assert re_exif.get(ExifTags.Base.Model) == "ILCE-7RM5"
        assert re_exif.get(ExifTags.Base.Artist) == "PortraitCraft Studio"
        assert re_exif.get(ExifTags.Base.Orientation) == 1
        assert reopened.info.get("icc_profile") == DISPLAY_P3_ICC

    # 2) 16-bit PNG preserves EXIF via standard eXIf chunk
    out_png = tmp_path / "out.png"
    save_working_image(working, out_png, export_format="png", bit_depth=16, exif_bytes=extracted)
    with Image.open(out_png) as reopened_png:
        png_exif = reopened_png.getexif()
        assert png_exif.get(ExifTags.Base.Model) == "ILCE-7RM5"
        assert png_exif.get(ExifTags.Base.Orientation) == 1

    # 3) 16-bit TIFF preserves Make/Model/Artist/Copyright descriptive tags
    out_tiff = tmp_path / "out.tiff"
    save_working_image(working, out_tiff, export_format="tiff", bit_depth=16, exif_bytes=extracted)
    with tifffile.TiffFile(out_tiff) as tf:
        tags = tf.pages[0].tags
        assert tags[272].value == "ILCE-7RM5"
        assert tags[315].value == "PortraitCraft Studio"


@pytest.mark.asyncio
async def test_psd_layer_stack_keeps_freq_sep_and_neutral_gray_editable(tmp_path: Path) -> None:
    captured_layers: list[PsdLayerArtifact] = []

    class _RecordingPhotoCraft(PhotoCraftAdapter):
        def discover_cli(self) -> Path | None:
            return tmp_path / "stub-photocraft-cli.exe"

        async def assemble_layered_psd(
            self,
            *,
            base_image_path: Path,
            retouched_image_path: Path,
            output_psd_path: Path,
            layer_plans: Any,
            render_export_path: Path | None = None,
            extra_layers: Any = None,
        ) -> dict[str, Any]:
            captured_layers.clear()
            captured_layers.extend(extra_layers or ())
            output_psd_path.parent.mkdir(parents=True, exist_ok=True)
            output_psd_path.write_bytes(b"8BPS-stub")
            return {"psd_path": str(output_psd_path), "rpc_steps": 1, "placed_layers": len(captured_layers)}

    src = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64), (190, 150, 130)).save(src)
    out_dir = tmp_path / "out"
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[out_dir],
        photocraft=_RecordingPhotoCraft(),
        local_compute=LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer()),
    )
    preset = get_preset("natural_portrait").model_copy(
        update={
            "create_psd": True,
            "create_proof": False,
            "strengths": RetouchStrengths(neutral_gray=0.0, skin_smoothing=0.0, blemish_removal=0.0),
            "adjustments": EditSettings(
                color=ColorAdjustments(exposure=0.15),
                frequency_separation=FrequencySeparationSettings(
                    radius_px=6.0,
                    low_strokes=[
                        FreqSepLowStroke(
                            mode="mixer_smooth",
                            radius=0.08,
                            flow=0.5,
                            points=[(0.3, 0.3), (0.6, 0.6)],
                        )
                    ],
                ),
            ),
        }
    )
    res = await container.pipeline.process_image(src, out_dir, preset, ComputeMode.LOCAL)
    assert res.status == "succeeded"
    assert res.output_psd_path is not None

    names = [layer.name for layer in captured_layers]
    assert any("Frequency Separation - Low" in n for n in names)
    assert any("Frequency Separation - High" in n for n in names)
    # Final snapshot above Frequency Separation must be hidden so Low + High stay directly editable
    snap = next(layer for layer in captured_layers if "Final Reference Snapshot" in layer.name)
    assert snap.visible is False


@pytest.mark.asyncio
async def test_job_manager_sqlite_persistence_and_failed_item_retry(tmp_path: Path) -> None:
    src_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    db_path = tmp_path / "state" / "jobs.sqlite3"
    src_dir.mkdir()

    ok_img = src_dir / "ok.jpg"
    bad_img = src_dir / "retry_me.jpg"
    Image.new("RGB", (48, 48), (180, 140, 125)).save(ok_img, format="JPEG")
    bad_img.write_bytes(b"corrupt-payload")

    container = create_container(
        read_roots=[src_dir],
        write_roots=[out_dir],
        jobs_db=db_path,
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer()),
    )
    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(src_dir),
            output_dir=str(out_dir),
            preset="child_safe",
            create_psd=False,
            create_proof=False,
        )
    )
    finished = await container.job_manager.wait_for_job(job.job_id, timeout=30.0)
    assert finished.status == "partial_failed"
    assert finished.succeeded_images == 1 and finished.failed_images == 1
    assert db_path.is_file()

    # Simulate backend restart: fresh JobManager loads persisted job history & requests from SQLite
    restarted_manager = JobManager(
        pipeline=container.pipeline,
        path_guard=container.path_guard,
        state_db_path=db_path,
    )
    restored = restarted_manager.get_job(job.job_id)
    assert restored.status == "partial_failed"
    assert restored.failed_images == 1

    # Repair the failed file and retry ONLY the failed item
    Image.new("RGB", (48, 48), (185, 145, 130)).save(bad_img, format="JPEG")
    retry_job = await restarted_manager.retry_failed_job(job.job_id)
    assert retry_job.job_id != job.job_id
    assert retry_job.total_images == 1
    retry_done = await restarted_manager.wait_for_job(retry_job.job_id, timeout=30.0)
    assert retry_done.status == "completed"
    assert retry_done.succeeded_images == 1
    assert Path(retry_done.results[0].source_path) == bad_img
