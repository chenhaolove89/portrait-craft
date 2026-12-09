"""Regression tests for cross-module review audit fixes (P1 & P2)."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import ExifTags, Image, ImageCms
from typer.testing import CliRunner

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.cli import main as cli_main
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.edit_settings import BackdropSettings, EditSettings, ManualLiquifyStroke
from portrait_craft.core.models import (
    BatchRequest,
    DeliveryItem,
    DeliveryRequest,
    ExportRecipe,
    FaceDetectionSummary,
    FaceEdit,
    FaceRetouchOverrides,
    FilenameTemplate,
)
from portrait_craft.core.pipeline import _geometry_signature, _roi_halo_pixels
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset, resolve_preset
from portrait_craft.retouch.engine import LocalRetouchEngine
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import BodyPose, StaticBodyAnalyzer
from portrait_craft.runtime import create_container


class _NoFaces(FaceAnalyzer):
    name = "no-faces"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return []


def test_serve_cli_enables_default_and_custom_jobs_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_jobs_db: list[Path | None] = []
    real_create_container = cli_main.create_container

    def _spy_create_container(*args: Any, **kwargs: Any) -> Any:
        raw = kwargs.get("jobs_db")
        captured_jobs_db.append(Path(raw) if raw is not None else None)
        return real_create_container(*args, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_main, "create_container", _spy_create_container)
    monkeypatch.setattr(cli_main.uvicorn, "run", lambda *a, **kw: None)

    runner = CliRunner()
    res_default = runner.invoke(cli_main.app, ["serve"])
    assert res_default.exit_code == 0, res_default.output
    expected_default = tmp_path / ".portrait-craft" / "jobs.sqlite3"
    assert captured_jobs_db[-1] == expected_default
    assert expected_default.is_file()

    custom_db = tmp_path / "custom" / "my_jobs.sqlite3"
    res_custom = runner.invoke(cli_main.app, ["serve", "--jobs-db", str(custom_db)])
    assert res_custom.exit_code == 0, res_custom.output
    assert captured_jobs_db[-1] == custom_db
    assert custom_db.is_file()


@pytest.mark.asyncio
async def test_retry_preserves_seq_offset_without_overwriting_succeeded(tmp_path: Path) -> None:
    src_dir = tmp_path / "in"
    out_batch = tmp_path / "out_batch"
    out_deliv = tmp_path / "out_deliv"
    src_dir.mkdir()

    img1 = src_dir / "a_first.jpg"
    img2 = src_dir / "b_second.jpg"
    Image.new("RGB", (48, 48), (220, 60, 60)).save(img1, format="JPEG", quality=95)
    img2.write_bytes(b"broken-jpeg")

    container = create_container(
        read_roots=[src_dir],
        write_roots=[out_batch, out_deliv],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer()),
    )
    tpl = FilenameTemplate(enabled=True, pattern="shot_{seq:03}", seq_start=1)

    # 1) Batch retry preserves original seq_offset (002) and keeps 001 intact
    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(src_dir),
            output_dir=str(out_batch),
            preset="child_safe",
            create_psd=False,
            create_proof=False,
            filename_template=tpl,
        )
    )
    done = await container.job_manager.wait_for_job(job.job_id, timeout=30.0)
    assert done.status == "partial_failed"
    first_out = out_batch / "exports" / "shot_001.jpg"
    assert first_out.is_file()
    first_digest = hashlib.sha256(first_out.read_bytes()).hexdigest()

    Image.new("RGB", (48, 48), (40, 180, 220)).save(img2, format="JPEG", quality=95)
    retry = await container.job_manager.retry_failed_job(job.job_id)
    retry_done = await container.job_manager.wait_for_job(retry.job_id, timeout=30.0)
    assert retry_done.status == "completed"
    second_out = out_batch / "exports" / "shot_002.jpg"
    assert second_out.is_file()
    assert hashlib.sha256(first_out.read_bytes()).hexdigest() == first_digest

    # 2) Selection delivery retry also preserves original seq_offset
    img2.write_bytes(b"broken-again")
    deliv = await container.job_manager.submit_delivery(
        DeliveryRequest(
            output_dir=str(out_deliv),
            items=[
                DeliveryItem(
                    input_path=str(img1),
                    recipe=ExportRecipe(
                        preset="child_safe",
                        create_psd=False,
                        create_proof=False,
                        filename_template=tpl,
                    ),
                ),
                DeliveryItem(
                    input_path=str(img2),
                    recipe=ExportRecipe(
                        preset="child_safe",
                        create_psd=False,
                        create_proof=False,
                        filename_template=tpl,
                    ),
                ),
            ],
        )
    )
    deliv_done = await container.job_manager.wait_for_job(deliv.job_id, timeout=30.0)
    assert deliv_done.status == "partial_failed"
    d_first = out_deliv / "exports" / "shot_001.jpg"
    d_first_digest = hashlib.sha256(d_first.read_bytes()).hexdigest()

    Image.new("RGB", (48, 48), (40, 180, 220)).save(img2, format="JPEG", quality=95)
    deliv_retry = await container.job_manager.retry_failed_job(deliv.job_id)
    deliv_retry_done = await container.job_manager.wait_for_job(deliv_retry.job_id, timeout=30.0)
    assert deliv_retry_done.status == "completed"
    assert (out_deliv / "exports" / "shot_002.jpg").is_file()
    assert hashlib.sha256(d_first.read_bytes()).hexdigest() == d_first_digest


@pytest.mark.asyncio
async def test_retry_recursive_batch_preserves_subdirectories_and_same_stems(tmp_path: Path) -> None:
    src_dir = tmp_path / "shoot"
    out_dir = tmp_path / "exports"
    sub_a = src_dir / "day1"
    sub_b = src_dir / "day2"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)

    file_a = sub_a / "IMG_0001.jpg"
    file_b = sub_b / "IMG_0001.jpg"
    file_a.write_bytes(b"corrupt-a")
    file_b.write_bytes(b"corrupt-b")

    container = create_container(
        read_roots=[src_dir],
        write_roots=[out_dir],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer()),
    )
    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(src_dir),
            output_dir=str(out_dir),
            preset="child_safe",
            recursive=True,
            create_psd=False,
            create_proof=False,
        )
    )
    done = await container.job_manager.wait_for_job(job.job_id, timeout=30.0)
    assert done.status == "failed"
    assert done.failed_images == 2

    Image.new("RGB", (48, 48), (180, 120, 100)).save(file_a, format="JPEG")
    Image.new("RGB", (48, 48), (100, 140, 200)).save(file_b, format="JPEG")

    retry = await container.job_manager.retry_failed_job(job.job_id)
    retry_done = await container.job_manager.wait_for_job(retry.job_id, timeout=30.0)
    assert retry_done.status == "completed"
    assert (out_dir / "day1" / "exports" / "IMG_0001.jpg").is_file()
    assert (out_dir / "day2" / "exports" / "IMG_0001.jpg").is_file()


@pytest.mark.asyncio
async def test_retry_single_failed_item_keeps_session_exposure_wb_reference(tmp_path: Path) -> None:
    src_dir = tmp_path / "session"
    out_sync = tmp_path / "out_sync"
    out_plain = tmp_path / "out_plain"
    src_dir.mkdir()

    bright1 = src_dir / "01_bright.jpg"
    bright2 = src_dir / "02_bright.jpg"
    dark3 = src_dir / "03_dark.jpg"
    Image.new("RGB", (64, 64), (195, 195, 195)).save(bright1, format="JPEG", quality=95)
    Image.new("RGB", (64, 64), (195, 195, 195)).save(bright2, format="JPEG", quality=95)
    dark3.write_bytes(b"corrupt-dark")

    container = create_container(
        read_roots=[src_dir],
        write_roots=[out_sync, out_plain],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer()),
    )
    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(src_dir),
            output_dir=str(out_sync),
            preset="child_safe",
            create_psd=False,
            create_proof=False,
            session_exposure_wb_sync=True,
            session_exposure_wb_strength=0.85,
        )
    )
    done = await container.job_manager.wait_for_job(job.job_id, timeout=30.0)
    assert done.status == "partial_failed"
    assert done.succeeded_images == 2 and done.failed_images == 1

    # Repair the dark frame and retry ONLY the single failed item
    Image.new("RGB", (64, 64), (95, 95, 95)).save(dark3, format="JPEG", quality=95)
    retry = await container.job_manager.retry_failed_job(job.job_id)
    assert retry.total_images == 1
    retry_done = await container.job_manager.wait_for_job(retry.job_id, timeout=30.0)
    assert retry_done.status == "completed"

    # Compare against exporting dark3 alone without session exposure sync
    plain_job = await container.job_manager.submit_batch(
        BatchRequest(
            input_paths=[str(dark3)],
            output_dir=str(out_plain),
            preset="child_safe",
            create_psd=False,
            create_proof=False,
            session_exposure_wb_sync=False,
        )
    )
    await container.job_manager.wait_for_job(plain_job.job_id, timeout=30.0)

    synced_luma = float(np.asarray(Image.open(out_sync / "exports" / "03_dark.jpg"), dtype=np.float32).mean())
    plain_luma = float(np.asarray(Image.open(out_plain / "exports" / "03_dark.jpg"), dtype=np.float32).mean())
    assert synced_luma > plain_luma + 12.0


def test_geometry_signature_and_backdrop_roi_halo() -> None:
    base = resolve_preset("studio_portrait")
    base_sig = _geometry_signature(base)

    for field, val in (
        ("smooth_face_contour", 0.45),
        ("double_chin_removal", 0.50),
        ("hair_volume", 0.35),
        ("auto_subject_adaptation", False),
    ):
        updated = resolve_preset("studio_portrait", {field: val})
        assert _geometry_signature(updated) != base_sig, f"Missing {field} in _geometry_signature"

    role_override = resolve_preset(
        "studio_portrait",
        face_edits=[FaceEdit(face_index=0, overrides=FaceRetouchOverrides(subject_role_override="child"))],
    )
    assert _geometry_signature(role_override) != base_sig

    # Backdrop cleanup / replacement must contribute non-trivial convolution halo
    neutral_backdrop = get_preset("natural_portrait").model_copy(
        update={"adjustments": EditSettings()}
    )
    assert _roi_halo_pixels(neutral_backdrop, (3000, 2000)) == 0

    cleanup_preset = neutral_backdrop.model_copy(
        update={"adjustments": EditSettings(backdrop=BackdropSettings(cleanup_strength=0.35))}
    )
    assert _roi_halo_pixels(cleanup_preset, (3000, 2000)) > 120

    replace_preset = neutral_backdrop.model_copy(
        update={"adjustments": EditSettings(backdrop=BackdropSettings(replace_mode="solid"))}
    )
    assert _roi_halo_pixels(replace_preset, (3000, 2000)) > 60


def test_body_locked_background_preserved_with_manual_liquify() -> None:
    h, w = 480, 320
    image = np.full((h, w, 3), (45, 58, 72), dtype=np.uint8)
    # Straight vertical railings near waist
    image[:, 104:108] = (235, 228, 210)
    image[:, 212:216] = (235, 228, 210)
    # Distinct bright patch near bottom-right corner where user paints manual liquify
    image[390:430, 250:280] = (220, 80, 60)

    seg = np.zeros((h, w), dtype=np.float32)
    cv2.rectangle(seg, (122, 100), (198, 340), 1.0, -1)
    cv2.circle(seg, (160, 70), 26, 1.0, -1)
    image[seg > 0.5] = (188, 128, 118)

    landmarks = np.zeros((33, 3), dtype=np.float32)
    landmarks[0] = (160, 70, 1.0)
    landmarks[11] = (122, 120, 1.0)
    landmarks[12] = (198, 120, 1.0)
    landmarks[23] = (128, 260, 1.0)
    landmarks[24] = (192, 260, 1.0)
    pose = BodyPose(landmarks=landmarks, segmentation=seg, bounds=(122, 44, 198, 340))

    preset = resolve_preset(
        "studio_portrait",
        {"waist_slim": 1.0, "allow_body_reshape": True, "allow_face_reshape": False},
        adjustments=EditSettings(
            liquify_strokes=[
                ManualLiquifyStroke(
                    mode="push",
                    radius=0.07,
                    strength=0.85,
                    points=[(265 / (w - 1), 410 / (h - 1)), (240 / (w - 1), 410 / (h - 1))],
                )
            ]
        ),
    )

    engine = LocalRetouchEngine(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer([pose]))
    warped, reshaped_bodies, _, _ = engine.apply_combined_geometry_array(
        image, preset, [], bodies=[pose]
    )
    assert reshaped_bodies == 1
    # 1) Waist actually slimmed
    before_waist_px = int(np.count_nonzero(image[210, 118:202, 0] > 150))
    after_waist_px = int(np.count_nonzero(warped[210, 118:202, 0] > 150))
    assert 0 < after_waist_px < before_waist_px - 4
    # 2) Background railings outside manual liquify stroke stayed 100% locked
    np.testing.assert_array_equal(warped[120:320, 104:108], image[120:320, 104:108])
    np.testing.assert_array_equal(warped[120:320, 212:216], image[120:320, 212:216])
    # 3) Manual liquify stroke near bottom-right still took effect on background patch
    assert not np.array_equal(warped[380:440, 225:285], image[380:440, 225:285])


def test_roi_retouch_precision_captures_warped_faces() -> None:
    h, w = 240, 240
    img = np.full((h, w, 3), (180, 150, 130), dtype=np.uint8)
    skin_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(skin_mask, (120, 120), 40, 255, -1)
    landmarks = np.full((478, 2), [120.0, 120.0], dtype=np.float32)
    face = AnalyzedFace(landmarks=landmarks, skin_mask=skin_mask, bounds=(80, 80, 160, 160))

    preset = resolve_preset(
        "studio_portrait",
        {"allow_face_reshape": False, "skin_smoothing": 0.0, "blemish_removal": 0.0, "neutral_gray": 0.0},
        adjustments=EditSettings(
            liquify_strokes=[
                ManualLiquifyStroke(
                    mode="push",
                    radius=0.14,
                    strength=0.90,
                    points=[(120 / (w - 1), 120 / (h - 1)), (145 / (w - 1), 120 / (h - 1))],
                )
            ]
        ),
    )
    provider = LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer())
    working = WorkingImage(img.astype(np.float32) / 255.0)
    summary = FaceDetectionSummary(
        faces_detected=1,
        subject_regions=[{"x": 80, "y": 80, "width": 80, "height": 80}],
    )
    geom_out: dict[str, Any] = {}
    provider.retouch_precision(
        working,
        preset,
        summary,
        faces=[face],
        roi_bounds=(40, 40, 200, 200),
        capture_geometry_outputs=geom_out,
    )
    assert "displacement_patch" in geom_out
    assert "warped_faces" in geom_out
    warped_faces = geom_out["warped_faces"]
    assert len(warped_faces) == 1
    assert not np.array_equal(warped_faces[0].skin_mask, skin_mask)


def test_cli_batch_forwards_recipe_color_space_and_strip_exif(tmp_path: Path) -> None:
    src_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    src_img = src_dir / "exif_photo.jpg"
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "SecretCam"
    exif[ExifTags.Base.Model] = "ModelX"
    Image.new("RGB", (48, 48), (180, 140, 120)).save(src_img, format="JPEG", exif=exif.tobytes())

    recipe_file = tmp_path / "recipe.json"
    recipe = ExportRecipe(
        preset="child_safe",
        export_format="jpg",
        export_color_space="display_p3",
        preserve_exif=False,
        create_psd=False,
        create_proof=False,
    )
    recipe_file.write_text(recipe.model_dump_json(), encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        cli_main.app,
        [
            "batch",
            str(src_dir),
            str(out_dir),
            "--recipe",
            str(recipe_file),
            "--no-psd",
            "--no-proof",
        ],
    )
    assert res.exit_code == 0, res.output
    exported = out_dir / "exports" / "exif_photo.jpg"
    assert exported.is_file()
    with Image.open(exported) as opened:
        icc = opened.info.get("icc_profile")
        assert icc is not None
        desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(icc)))
        assert "display p3" in desc.casefold()
        out_exif = opened.getexif()
        assert ExifTags.Base.Make not in out_exif
        assert ExifTags.Base.Model not in out_exif
