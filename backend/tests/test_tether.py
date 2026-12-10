"""Real hot-folder captures, stable-write handling, and failure reporting."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.core.models import TetherRequest
from portrait_craft.core.security import PathSecurityError
from portrait_craft.runtime import create_container


def test_tether_imports_only_new_stable_images_and_stops(tmp_path: Path) -> None:
    watch = tmp_path / "camera"
    captures = tmp_path / "captures"
    watch.mkdir()
    Image.new("RGB", (48, 32), (140, 100, 90)).save(watch / "existing.jpg")
    container = create_container(read_roots=[watch], write_roots=[captures])
    container.tether_manager.poll_interval = 0.02
    container.tether_manager.stable_polls = 2
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        started = client.post("/tether/sessions", json={
            "watch_dir": str(watch), "session_dir": str(captures),
        })
        assert started.status_code == 201, started.text
        session_id = started.json()["session_id"]
        assert client.get("/tether/sessions").json()[0]["captured_count"] == 0

        source = watch / "new-capture.jpg"
        Image.new("RGB", (48, 32), (180, 140, 100)).save(source)
        for _ in range(150):
            snapshot = client.get(f"/tether/sessions/{session_id}").json()
            if snapshot["captured_count"] == 1:
                break
            # TestClient runs the server event loop in its own worker thread.
            time.sleep(0.02)
        assert snapshot["captured_count"] == 1, snapshot
        audit_path = captures / "_tether" / f"{session_id}.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        assert len(audit["captures"]) == 1
        capture = audit["captures"][0]
        imported = Path(capture["imported_path"])
        assert imported.is_file()
        assert capture["filename"] == "new-capture.jpg"
        assert capture["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert capture["sha256"] == hashlib.sha256(imported.read_bytes()).hexdigest()
        assert capture["size_bytes"] == imported.stat().st_size
        assert not capture["is_raw"]
        inspected = client.post("/inspect", json={"folder": str(captures)})
        assert inspected.status_code == 200
        assert inspected.json()["supported_images"] == 1
        preview = client.post("/edit/preview", json={"input_path": str(imported)})
        assert preview.status_code == 200, preview.text
        assert preview.json()["source_size"] == [48, 32]
        stopped = client.delete(f"/tether/sessions/{session_id}")
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"
        assert json.loads(audit_path.read_text(encoding="utf-8"))["session"]["status"] == "stopped"


async def test_tether_retries_changed_images_and_rejects_unsafe_directories(tmp_path: Path) -> None:
    watch = tmp_path / "camera"
    watch.mkdir()
    captures = tmp_path / "captures"
    manager = create_container(read_roots=[watch], write_roots=[captures]).tether_manager
    manager.poll_interval = 0.02
    manager.stable_polls = 1
    with pytest.raises(PathSecurityError):
        await manager.start_session(TetherRequest(watch_dir=str(watch), session_dir=str(watch)))
    session = await manager.start_session(TetherRequest(
        watch_dir=str(watch), session_dir=str(captures),
    ))
    updates: list = []

    async def collect() -> None:
        async for update in manager.subscribe(session.session_id):
            updates.append(update)

    subscriber = asyncio.create_task(collect())
    source = watch / "partial.jpg"
    source.write_bytes(b"camera is still writing this file")
    for _ in range(100):
        if manager.get_session(session.session_id).failed_count == 1:
            break
        await asyncio.sleep(0.02)
    failed = manager.get_session(session.session_id)
    assert failed.failed_count == 1
    assert failed.captured_count == 0
    assert failed.last_error and "partial.jpg" in failed.last_error

    # A stable but undecodable version is reported once, then retried after the camera writes more.
    await asyncio.sleep(0.10)
    assert manager.get_session(session.session_id).failed_count == 1
    Image.new("RGB", (48, 32), (140, 100, 90)).save(source)
    for _ in range(100):
        if manager.get_session(session.session_id).captured_count == 1:
            break
        await asyncio.sleep(0.02)
    snapshot = await manager.stop_session(session.session_id)
    await asyncio.wait_for(subscriber, timeout=1)
    await manager.close()
    assert snapshot.failed_count == 1
    assert snapshot.captured_count == 1
    assert updates[0].event_type == "session"
    assert sum(update.event_type == "error" for update in updates) == 1
    assert updates[-1].event_type == "stopped"
    audit = json.loads((captures / "_tether" / f"{session.session_id}.json").read_text(encoding="utf-8"))
    assert len(audit["captures"]) == 1
    assert Path(audit["captures"][0]["imported_path"]).read_bytes() == source.read_bytes()


async def test_tether_stop_drains_capture_audit_before_publishing_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    watch = tmp_path / "camera"
    watch.mkdir()
    captures = tmp_path / "captures"
    manager = create_container(read_roots=[watch], write_roots=[captures]).tether_manager
    manager.poll_interval = 0.02
    manager.stable_polls = 1
    entered, finish = threading.Event(), threading.Event()
    audit = manager._audit

    def delay_capture_audit(session, capture, error, snapshot=None):
        if capture is not None:
            entered.set()
            assert finish.wait(3)
        audit(session, capture, error, snapshot)

    monkeypatch.setattr(manager, "_audit", delay_capture_audit)
    session = await manager.start_session(TetherRequest(watch_dir=str(watch), session_dir=str(captures)))
    Image.new("RGB", (48, 32)).save(watch / "frame.jpg")
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        stop = asyncio.create_task(manager.stop_session(session.session_id))
        await asyncio.sleep(0)
        finish.set()
        stopped = await asyncio.wait_for(stop, timeout=3)
        assert stopped.status == "stopped"
        assert stopped.captured_count == 1
    finally:
        finish.set()
        await manager.close()
