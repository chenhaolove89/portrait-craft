"""End-to-end synthetic batch job tests including per-image fault isolation."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.color import SRGB_ICC, read_srgb
from portrait_craft.core.models import BatchRequest, ColorMatchSettings, ComputeMode
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


class _BatchSyntheticFaceAnalyzer(FaceAnalyzer):
    name = "batch-synthetic-face-analyzer"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[20:100, 45:115] = 255
        landmarks = np.tile(np.array([80.0, 60.0], dtype=np.float32), (468, 1))
        return [AnalyzedFace(landmarks=landmarks, skin_mask=mask, bounds=(45, 20, 115, 100))]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_portrait(path: Path, color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (160, 120), (45, 55, 70))
    for y in range(20, 100):
        for x in range(45, 115):
            img.putpixel((x, y), color)
    img.save(path, format="JPEG", quality=92)


async def test_same_stem_raw_decodes_use_separate_intermediates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SyntheticRawDeveloper:
        async def develop_to_tiff(self, source: Path, target: Path, *, xmp_path: Path | None) -> Path:
            color = (160, 100, 70) if source.parent.name == "card-a" else (110, 150, 180)
            Image.new("RGB", (16, 16), color).save(target)
            return target

    pipeline = create_container().pipeline
    monkeypatch.setattr(pipeline, "darktable", SyntheticRawDeveloper())
    first, second = await asyncio.gather(
        pipeline._stage_raw_decode(tmp_path / "card-a" / "frame.arw", tmp_path),
        pipeline._stage_raw_decode(tmp_path / "card-b" / "frame.arw", tmp_path),
    )
    assert first[0] != second[0]
    with Image.open(first[0]) as red, Image.open(second[0]) as blue:
        assert red.getpixel((0, 0)) == (160, 100, 70)
        assert blue.getpixel((0, 0)) == (110, 150, 180)


async def test_end_to_end_synthetic_batch_and_fault_isolation(tmp_path: Path) -> None:
    input_dir = tmp_path / "originals"
    output_dir = tmp_path / "retouched"
    input_dir.mkdir()

    img1 = input_dir / "IMG_001.jpg"
    img2 = input_dir / "IMG_002.jpg"
    corrupt = input_dir / "IMG_003_corrupt.jpg"

    _write_synthetic_portrait(img1, (215, 165, 138))
    _write_synthetic_portrait(img2, (200, 150, 125))
    corrupt.write_bytes(b"not-a-valid-jpeg-file")

    before_hashes = {
        img1: _sha256(img1),
        img2: _sha256(img2),
        corrupt: _sha256(corrupt),
    }

    # Point PhotoCraftAdapter at a missing path so PSD creation skips cleanly without external GUI deps
    container = create_container(
        read_roots=[input_dir],
        write_roots=[output_dir],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing-photocraft.exe"),
        local_compute=LocalComputeProvider(
            face_analyzer=_BatchSyntheticFaceAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        ),
    )

    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            preset="child_safe",
            compute_mode=ComputeMode.LOCAL,
            create_psd=True,
            create_proof=True,
        )
    )

    observed_statuses: list[str] = []
    async for snap in container.job_manager.subscribe(job.job_id):
        observed_statuses.append(snap.status)

    final_job = container.job_manager.get_job(job.job_id)
    assert final_job.status == "partial_failed"
    assert final_job.total_images == 3
    assert final_job.completed_images == 3
    assert final_job.succeeded_images == 2
    assert final_job.failed_images == 1
    assert "partial_failed" in observed_statuses

    succeeded = [r for r in final_job.results if r.status == "succeeded"]
    failed = [r for r in final_job.results if r.status == "failed"]
    assert len(succeeded) == 2
    assert len(failed) == 1
    assert failed[0].source_path.endswith("IMG_003_corrupt.jpg")
    assert failed[0].error

    for item in succeeded:
        assert item.output_export_path is not None
        assert Path(item.output_export_path).exists()
        assert item.output_proof_path is not None
        assert Path(item.output_proof_path).exists()
        assert item.output_detail_proof_path is not None
        assert Path(item.output_detail_proof_path).exists()
        assert len(item.layers) >= 4
        for path in (item.output_export_path, item.output_proof_path, item.output_detail_proof_path):
            with Image.open(path) as output:
                assert output.info["icc_profile"] == SRGB_ICC

    # Originals must remain byte-for-byte untouched
    for original, expected_hash in before_hashes.items():
        assert _sha256(original) == expected_hash


def test_read_srgb_converts_dcf_adobe_rgb_and_applies_exif_orientation(tmp_path: Path) -> None:
    source = tmp_path / "adobe_rgb.jpg"
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 8
    exif[ExifTags.IFD.Exif] = {
        0xA001: 65535,
        ExifTags.IFD.Interop: {1: "R03"},
    }
    Image.new("RGB", (16, 8), (180, 120, 70)).save(source, quality=100, exif=exif)

    image = read_srgb(source)

    assert image.size == (8, 16)
    np.testing.assert_allclose(image.getpixel((4, 8)), (199, 121, 65), atol=1)


async def test_recursive_batch_reuses_reference_and_preserves_subfolders(tmp_path: Path) -> None:
    input_dir = tmp_path / "originals"
    nested_dir = input_dir / "nested"
    output_dir = tmp_path / "matched"
    nested_dir.mkdir(parents=True)
    root_image = input_dir / "same.jpg"
    nested_image = nested_dir / "same.jpg"
    reference = tmp_path / "reference.jpg"
    _write_synthetic_portrait(root_image, (210, 160, 130))
    _write_synthetic_portrait(nested_image, (190, 145, 120))
    Image.new("RGB", (160, 120), (95, 125, 175)).save(reference, format="JPEG")
    originals = [root_image, nested_image, reference]
    before_hashes = {path: _sha256(path) for path in originals}

    container = create_container(
        read_roots=[tmp_path],
        write_roots=[output_dir],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing-photocraft.exe"),
        local_compute=LocalComputeProvider(
            face_analyzer=_BatchSyntheticFaceAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        ),
    )
    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            preset="child_safe",
            recursive=True,
            create_psd=False,
            create_proof=True,
            color_match=ColorMatchSettings(
                reference_path=str(reference),
                strength=0.8,
                histogram_match=True,
                protect_skin=True,
            ),
        )
    )
    async for _ in container.job_manager.subscribe(job.job_id):
        pass

    final_job = container.job_manager.get_job(job.job_id)
    assert final_job.status == "completed"
    assert final_job.color_match is not None
    assert final_job.color_match.reference_path == str(reference)
    assert {Path(item.output_export_path or "") for item in final_job.results} == {
        output_dir / "exports" / "same.jpg",
        output_dir / "nested" / "exports" / "same.jpg",
    }
    for item in final_job.results:
        assert item.status == "succeeded"
        assert item.color_match_method == "reinhard"
        assert any(layer.name == "Reference Color Match" for layer in item.layers)
        assert item.output_proof_path is not None
        assert Path(item.output_proof_path).is_file()
    for original, expected_hash in before_hashes.items():
        assert _sha256(original) == expected_hash


async def test_output_initialization_failure_publishes_terminal_status(tmp_path: Path) -> None:
    input_dir = tmp_path / "originals"
    input_dir.mkdir()
    _write_synthetic_portrait(input_dir / "portrait.jpg", (210, 160, 130))
    output_dir = tmp_path / "destination-is-a-file"
    output_dir.write_text("not a directory", encoding="utf-8")
    container = create_container(read_roots=[input_dir], write_roots=[tmp_path])

    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            preset="child_safe",
        )
    )

    async def collect_updates() -> list[str]:
        return [snapshot.status async for snapshot in container.job_manager.subscribe(job.job_id)]

    observed_statuses = await asyncio.wait_for(collect_updates(), timeout=2.0)
    final_job = container.job_manager.get_job(job.job_id)
    assert observed_statuses[-1] == "failed"
    assert final_job.status == "failed"
    assert final_job.error is not None
    assert "Unable to initialize output directory" in final_job.error
    assert final_job.completed_images == 0


async def test_submit_batch_preserves_explicit_input_paths_above_delivery_limit(tmp_path: Path) -> None:
    folder_a = tmp_path / "folder_a"
    folder_b = tmp_path / "folder_b"
    out_dir = tmp_path / "out"
    folder_a.mkdir()
    folder_b.mkdir()

    # Include an unimported sibling inside folder_a that must NOT be exported.
    ignored = folder_a / "unimported_sibling.jpg"
    ignored.write_bytes(b"placeholder")

    imported_paths: list[str] = []
    for idx in range(520):
        target_dir = folder_a if idx < 510 else folder_b
        file_path = target_dir / f"img_{idx:04d}.jpg"
        file_path.write_bytes(b"placeholder")
        imported_paths.append(str(file_path))

    container = create_container(read_roots=[tmp_path], write_roots=[out_dir])
    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_paths=imported_paths,
            output_dir=str(out_dir),
            preset="child_safe",
        )
    )
    assert job.kind == "batch"
    assert job.total_images == 520
    assert [item.source_path for item in job.results] == [str(Path(p).resolve()) for p in imported_paths]
    assert str(ignored.resolve()) not in {item.source_path for item in job.results}
    await container.job_manager.cancel_job(job.job_id)
