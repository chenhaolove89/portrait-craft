"""End-to-end synthetic batch job tests including per-image fault isolation."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.core.models import BatchRequest, ComputeMode
from portrait_craft.runtime import create_container


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_portrait(path: Path, color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (160, 120), (45, 55, 70))
    for y in range(20, 100):
        for x in range(45, 115):
            img.putpixel((x, y), color)
    img.save(path, format="JPEG", quality=92)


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
        assert len(item.layers) >= 4

    # Originals must remain byte-for-byte untouched
    for original, expected_hash in before_hashes.items():
        assert _sha256(original) == expected_hash
