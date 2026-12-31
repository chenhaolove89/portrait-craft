"""Selected-image exports, per-photo recipes, and delivery integrity checks."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageStat

from portrait_craft.api.app import create_app
from portrait_craft.core import jobs
from portrait_craft.core.jobs import JobManager
from portrait_craft.core.models import (
    BatchRequest,
    DeliveryItem,
    DeliveryRequest,
    ExportRecipe,
    ImageTaskResult,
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


async def _copy_export(*, source_path: Path, output_dir: Path, output_stem_override: str, **kwargs):
    target = output_dir / "exports" / f"{output_stem_override}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source_path.read_bytes())
    return ImageTaskResult(
        source_path=str(source_path), status="succeeded", output_export_path=str(target),
    )


@pytest.mark.parametrize("selection", [False, True])
async def test_restart_replays_completed_items_and_retries_only_remaining_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selection: bool,
) -> None:
    sources = [tmp_path / "in" / f"photo{i}.jpg" for i in range(4)]
    sources[0].parent.mkdir()
    for i, source in enumerate(sources):
        _photo(source, 150 + i)
    output = tmp_path / "delivery"
    db = tmp_path / "jobs.sqlite3"
    container = create_container(read_roots=[tmp_path], write_roots=[output])
    manager = JobManager(container.pipeline, container.path_guard, state_db_path=db, max_concurrency=1)
    paused = asyncio.Event()
    release = asyncio.Event()
    notify = manager._notify_result

    async def checkpoint(job, index):
        await notify(job, index)
        if index == 1:
            paused.set()
            await release.wait()

    async def fail_second(**kwargs):
        if kwargs["source_path"] == sources[1]:
            raise ValueError("Unreadable input")
        return await _copy_export(**kwargs)

    monkeypatch.setattr(manager, "_notify_result", checkpoint)
    monkeypatch.setattr(container.pipeline, "process_image", fail_second)
    if selection:
        submitted = await manager.submit_delivery(DeliveryRequest(
            output_dir=str(output), items=[_item(source, i / 10) for i, source in enumerate(sources)],
        ))
    else:
        submitted = await manager.submit_batch(BatchRequest(
            output_dir=str(output), input_paths=[str(source) for source in sources],
        ))
    job_id = submitted.job_id
    try:
        await asyncio.wait_for(paused.wait(), 10)
        with contextlib.closing(sqlite3.connect(db)) as conn:
            assert conn.execute("SELECT count(*) FROM job_item_updates").fetchone() == (2,)
            snapshot, request = conn.execute("SELECT status_json, request_json FROM job_snapshots").fetchone()
            assert json.loads(snapshot)["completed_images"] == 0
            assert json.loads(request)["output_dir"] == str(output)
        restarted = JobManager(container.pipeline, container.path_guard, state_db_path=db)
        interrupted = restarted.get_job(job_id)
        assert interrupted.status == "partial_failed"
        assert (interrupted.succeeded_images, interrupted.failed_images, interrupted.completed_images) == (1, 3, 4)
        assert interrupted.results[1].error == "Unreadable input"
        assert "Interrupted" in interrupted.results[2].error
        if selection:
            verification = await restarted.verify_delivery(job_id)
            assert not verification.valid
            assert verification.checked_files == 1
            journal = next(output.glob("*.progress.jsonl"))
            entries = [json.loads(line) for line in journal.read_bytes().splitlines()]
            assert [entry["index"] for entry in entries] == [0, 1]
            assert all("recipe" not in entry for entry in entries)
            assert entries[0]["source_sha256"] == hashlib.sha256(sources[0].read_bytes()).hexdigest()
    finally:
        await manager.cancel_job(job_id)
        release.set()
        stopped = await manager.wait_for_job(job_id)
    assert stopped.status == "cancelled"
    assert stopped.completed_images == 2
    assert not list(output.glob("*.progress.jsonl"))
    with contextlib.closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT count(*) FROM job_item_updates").fetchone() == (0,)
    if selection:
        assert not (await manager.verify_delivery(job_id)).valid
    monkeypatch.setattr(container.pipeline, "process_image", _copy_export)
    retry = await restarted.retry_failed_job(job_id)
    retry = await restarted.wait_for_job(retry.job_id)
    assert retry.status == "completed"
    assert [result.planned_output_stem for result in retry.results] == ["photo1", "photo2", "photo3"]
    assert (output / "exports" / "photo0.jpg").read_bytes() == sources[0].read_bytes()
    if selection:
        manifest = json.loads(Path(retry.delivery_manifest_path).read_bytes())
        assert [e["recipe"]["adjustments"]["color"]["exposure"] for e in manifest["items"]] == [0.1, 0.2, 0.3]


@pytest.mark.parametrize("fail_final", [False, True])
async def test_manifest_is_published_twice_and_incomplete_journal_never_certifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_final: bool,
) -> None:
    sources = [tmp_path / "in" / f"photo{i}.jpg" for i in range(8)]
    sources[0].parent.mkdir()
    for i, source in enumerate(sources):
        _photo(source, 150 + i)
    output = tmp_path / "delivery"
    container = create_container(read_roots=[tmp_path], write_roots=[output])
    db = tmp_path / "jobs.sqlite3" if fail_final else None
    manager = JobManager(container.pipeline, container.path_guard, state_db_path=db, max_concurrency=4)
    writes = []
    publish = jobs.write_manifest

    async def traced(path, manifest, *args):
        writes.append(manifest.status)
        if fail_final and manifest.status == "completed":
            raise OSError("Cannot publish final manifest")
        await publish(path, manifest, *args)

    monkeypatch.setattr(jobs, "write_manifest", traced)
    monkeypatch.setattr(container.pipeline, "process_image", _copy_export)
    job = await manager.submit_delivery(DeliveryRequest(
        output_dir=str(output), items=[_item(source, 0) for source in sources],
    ))
    finished = await manager.wait_for_job(job.job_id)
    assert writes == ["running", "completed"]
    assert not list(output.glob("*.tmp"))
    if fail_final:
        assert finished.status == "failed"
        assert finished.error == "Cannot publish final manifest"
        journal = next(output.glob("*.progress.jsonl"))
        with journal.open("ab") as stream:
            stream.write(b'{"index":')
    else:
        assert finished.status == "completed"
        assert not list(output.glob("*.progress.jsonl"))
    verification = await manager.verify_delivery(job.job_id)
    assert verification.checked_files == len(sources)
    assert verification.valid is not fail_final
    exported = output / "exports" / "photo0.jpg"
    exported.write_bytes(b"changed")
    assert any("SHA-256 mismatch" in issue for issue in (await manager.verify_delivery(job.job_id)).issues)
    if fail_final:
        restarted = JobManager(container.pipeline, container.path_guard, state_db_path=db)
        with pytest.raises(ValueError, match="交付文件已变化"):
            await restarted.retry_failed_job(job.job_id)
        assert restarted.get_job(job.job_id).status == "failed"
        assert journal.is_file()
        exported.write_bytes(sources[0].read_bytes())
        saved = journal.read_bytes()
        journal.write_bytes(saved.splitlines(keepends=True)[0])
        with pytest.raises(ValueError, match="进度记录不完整"):
            await restarted.retry_failed_job(job.job_id)
        journal.write_bytes(saved)
        mtimes = {p: p.stat().st_mtime_ns for p in (output / "exports").iterdir()}
        recovered = await restarted.retry_failed_job(job.job_id)
        assert recovered.job_id == job.job_id
        assert recovered.status == "completed" and recovered.error is None
        assert not journal.exists()
        assert mtimes == {p: p.stat().st_mtime_ns for p in (output / "exports").iterdir()}
        final = JobManager(container.pipeline, container.path_guard, state_db_path=db)
        assert final.get_job(job.job_id).status == "completed"
        assert (await final.verify_delivery(job.job_id)).valid
        with pytest.raises(ValueError, match="no failed"):
            await final.retry_failed_job(job.job_id)


async def test_precomputed_delivery_sources_still_protect_every_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = [tmp_path / "in" / f"photo{i}.jpg" for i in range(2)]
    sources[0].parent.mkdir()
    for source in sources:
        _photo(source, 150)
    output = tmp_path / "delivery"
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])

    async def wrong_path(**kwargs):
        return ImageTaskResult(
            source_path=str(kwargs["source_path"]), status="succeeded", output_export_path=str(sources[1]),
        )

    monkeypatch.setattr(container.pipeline, "process_image", wrong_path)
    job = await container.job_manager.submit_delivery(DeliveryRequest(
        output_dir=str(output), items=[_item(source, 0) for source in sources],
    ))
    finished = await container.job_manager.wait_for_job(job.job_id)
    assert finished.status == "failed"
    assert all("Refusing to overwrite original" in item.error for item in finished.results)
