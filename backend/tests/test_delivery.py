"""Selected-image exports, per-photo recipes, and delivery integrity checks."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageStat

from portrait_craft.api.app import create_app
from portrait_craft.core.jobs import JobManager
from portrait_craft.core.models import (
    DeliveryItem,
    DeliveryRequest,
    ExportRecipe,
    SingleRetouchRequest,
)
from portrait_craft.core.security import PathSecurityError
from portrait_craft.runtime import create_container


def _photo(path: Path, value: int) -> None:
    Image.new("RGB", (160, 120), (value, value - 20, value - 40)).save(path, quality=95)


def _item(path: Path, exposure: float) -> DeliveryItem:
    return DeliveryItem(
        input_path=str(path),
        rating=5,
        flag="keep",
        recipe=ExportRecipe(
            adjustments={"color": {"exposure": exposure}},
            create_psd=False,
            create_proof=False,
            export_max_edge=160,
        ),
    )


async def test_delivery_uses_individual_recipes_and_verifies_real_files(tmp_path: Path) -> None:
    originals = tmp_path / "originals"
    originals.mkdir()
    first = originals / "first.jpg"
    second = originals / "second.jpg"
    _photo(first, 160)
    _photo(second, 160)
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (first, second)]
    container = create_container(read_roots=[originals], write_roots=[tmp_path / "delivery"])

    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        response = client.post("/deliveries", json={
            "output_dir": str(tmp_path / "delivery"),
            "compute_mode": "local",
            "items": [_item(first, 0.5).model_dump(mode="json"), _item(second, -0.2).model_dump(mode="json")],
        })
        assert response.status_code == 202, response.text
        submitted = response.json()
        assert submitted["kind"] == "selection"
        assert submitted["preset"] == "Per-image recipes"
        with client.websocket_connect(f"/ws/jobs/{submitted['job_id']}") as socket:
            while (job := socket.receive_json())["status"] not in {
                "completed", "partial_failed", "failed", "cancelled",
            }:
                pass
        assert job["status"] == "completed", job
        assert job["succeeded_images"] == 2
        manifest_path = Path(job["delivery_manifest_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert [entry["recipe"]["adjustments"]["color"]["exposure"] for entry in manifest["items"]] == [0.5, -0.2]
        assert [entry["rating"] for entry in manifest["items"]] == [5, 5]
        assert [entry["flag"] for entry in manifest["items"]] == ["keep", "keep"]
        assert all(entry["source_sha256"] == expected for entry, expected in zip(manifest["items"], before, strict=True))
        assert all(Path(entry["outputs"][0]["relative_path"]).parent == Path("exports") for entry in manifest["items"])
        brightness = [
            ImageStat.Stat(Image.open(manifest_path.parent / entry["outputs"][0]["relative_path"])).mean[0]
            for entry in manifest["items"]
        ]
        assert brightness[0] > brightness[1]

        report = client.get(f"/deliveries/{submitted['job_id']}/verify")
        assert report.status_code == 200
        assert report.json()["valid"] is True
        assert report.json()["checked_files"] == 2

        exported = manifest_path.parent / manifest["items"][0]["outputs"][0]["relative_path"]
        exported.write_bytes(b"changed after delivery")
        report = client.get(f"/deliveries/{submitted['job_id']}/verify")
        assert report.status_code == 200
        assert report.json()["valid"] is False
        assert any("SHA-256 mismatch" in issue for issue in report.json()["issues"])

    assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in (first, second)] == before


async def test_delivery_rejects_collisions_and_unsafe_paths_before_export(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "same.jpg"
    second = second_dir / "same.cr2"
    _photo(first, 150)
    second.write_bytes(b"source")
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "delivery"])
    collision = DeliveryRequest(
        output_dir=str(tmp_path / "delivery"),
        items=[_item(first, 0), _item(second, 0)],
    )
    with pytest.raises(ValueError, match="Duplicate output filename stem"):
        await container.job_manager.submit_delivery(collision)
    with pytest.raises(PathSecurityError):
        await container.job_manager.submit_delivery(DeliveryRequest(
            output_dir=str(first_dir), items=[_item(first, 0)],
        ))
    assert not (tmp_path / "delivery").exists()
    assert container.job_manager.list_jobs() == []


async def test_failed_delivery_is_recorded_and_not_certified(tmp_path: Path) -> None:
    originals = tmp_path / "originals"
    originals.mkdir()
    source = originals / "damaged.jpg"
    source.write_bytes(b"not a decodable portrait")
    output = tmp_path / "delivery"
    container = create_container(read_roots=[originals], write_roots=[output])
    job = await container.job_manager.submit_delivery(DeliveryRequest(
        output_dir=str(output), items=[_item(source, 0)],
    ))
    job = await container.job_manager.wait_for_job(job.job_id)
    assert job.status == "failed"
    assert job.failed_images == 1
    assert job.delivery_manifest_path is not None
    manifest = json.loads(Path(job.delivery_manifest_path).read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["items"][0]["status"] == "failed"
    assert manifest["items"][0]["error"]
    assert manifest["items"][0]["outputs"] == []
    verification = await container.job_manager.verify_delivery(job.job_id)
    assert verification.valid is False
    assert verification.checked_files == 0
    assert source.read_bytes() == b"not a decodable portrait"


async def test_delivery_retry_preserves_original_filename_plan_after_restart(tmp_path: Path) -> None:
    first = tmp_path / "card-a" / "frame001.jpg"
    second = tmp_path / "card-b" / first.name
    first.parent.mkdir()
    second.parent.mkdir()
    _photo(first, 160)
    second.write_bytes(b"incomplete photo")
    output = tmp_path / "delivery"
    db_path = tmp_path / "jobs.sqlite3"
    container = create_container(read_roots=[tmp_path], write_roots=[output], jobs_db=db_path)
    items = [_item(first, 0), _item(second, 0)]
    for item in items:
        item.recipe.filename_template.enabled = True
        item.recipe.filename_template.pattern = "{orig}"

    job = await container.job_manager.submit_delivery(DeliveryRequest(output_dir=str(output), items=items))
    job = await container.job_manager.wait_for_job(job.job_id)
    assert job.status == "partial_failed"
    first_export = output / "exports" / "frame001.jpg"
    first_bytes = first_export.read_bytes()
    assert job.results[1].planned_output_stem == "frame001_2"

    _photo(second, 200)
    restarted = JobManager(container.pipeline, container.path_guard, state_db_path=db_path)
    retry = await restarted.retry_failed_job(job.job_id)
    retry = await restarted.wait_for_job(retry.job_id)

    assert retry.status == "completed"
    assert len(retry.results) == 1
    assert retry.results[0].output_export_path == str(output / "exports" / "frame001_2.jpg")
    assert first_export.read_bytes() == first_bytes
    assert (await restarted.verify_delivery(retry.job_id)).valid


async def test_concurrent_jobs_reserve_outputs_and_share_worker_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "originals" / "frame.jpg"
    source.parent.mkdir()
    _photo(source, 160)
    output = tmp_path / "delivery"
    container = create_container(read_roots=[tmp_path], write_roots=[output])
    manager = JobManager(container.pipeline, container.path_guard, max_concurrency=1)
    process_image = container.pipeline.process_image
    active = peak = 0

    async def track_workers(**kwargs):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            await asyncio.sleep(0.02)
            return await process_image(**kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(container.pipeline, "process_image", track_workers)
    first = await manager.submit_single(SingleRetouchRequest(
        input_path=str(source), output_dir=str(output), create_psd=False, create_proof=False,
    ))
    second = await manager.submit_delivery(DeliveryRequest(
        output_dir=str(output), items=[_item(source, 0.5)],
    ))
    first, second = await asyncio.gather(manager.wait_for_job(first.job_id), manager.wait_for_job(second.job_id))
    assert first.status == second.status == "completed"
    assert peak == 1
    assert first.results[0].output_export_path == str(output / "exports" / "frame.jpg")
    assert second.results[0].output_export_path == str(output / "exports" / "frame_2.jpg")
    assert (await manager.verify_delivery(second.job_id)).valid


async def test_manifest_write_failure_ends_job_and_releases_output_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "originals" / "frame.jpg"
    source.parent.mkdir()
    _photo(source, 160)
    output = tmp_path / "delivery"
    manager = create_container(read_roots=[tmp_path], write_roots=[output]).job_manager
    request = DeliveryRequest(output_dir=str(output), items=[_item(source, 0)])

    async def disk_unavailable(*args):
        raise OSError("Delivery drive is unavailable")

    with monkeypatch.context() as patch:
        patch.setattr("portrait_craft.core.jobs.write_manifest", disk_unavailable)
        job = await manager.submit_delivery(request)
        job = await manager.wait_for_job(job.job_id)
    assert job.status == "failed"
    assert job.failed_images == 1
    assert job.error == "Delivery drive is unavailable"

    retry = await manager.retry_failed_job(job.job_id)
    retry = await manager.wait_for_job(retry.job_id)
    assert retry.status == "completed"
    assert retry.results[0].output_export_path == str(output / "exports" / "frame.jpg")


async def test_cancelled_queued_delivery_can_retry_its_reserved_name(tmp_path: Path) -> None:
    source = tmp_path / "originals" / "frame.jpg"
    source.parent.mkdir()
    _photo(source, 160)
    output = tmp_path / "delivery"
    manager = create_container(read_roots=[source.parent], write_roots=[output]).job_manager
    job = await manager.submit_delivery(DeliveryRequest(output_dir=str(output), items=[_item(source, 0)]))
    cancelled = await manager.cancel_job(job.job_id)
    assert cancelled.status == "cancelled"
    retry = await manager.retry_failed_job(job.job_id)
    retry = await manager.wait_for_job(retry.job_id)
    assert retry.status == "completed"
    assert retry.results[0].output_export_path == str(output / "exports" / "frame.jpg")
