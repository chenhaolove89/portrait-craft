"""Tests for resumable 2 MB binary chunked mobile uploads & stale cleanup."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

from portrait_craft.api.app import create_app
from portrait_craft.api.remote_mobile import _cleanup_stale_chunk_sessions
from portrait_craft.runtime import create_container


def _make_client(tmp_path: Path) -> tuple[TestClient, Path, dict[str, str]]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    token = "chunk_upload_admin_token_0123456789abcdef01234567"
    container = create_container(
        read_roots=[workspace],
        write_roots=[workspace],
    )
    app = create_app(container=container, review_admin_token=token, require_admin_token=True)
    return TestClient(app), workspace, {"X-Review-Admin-Token": token}


def test_chunked_upload_out_of_order_retry_and_resume(tmp_path: Path) -> None:
    client, _workspace, headers = _make_client(tmp_path)

    chunk_size = 64 * 1024
    # 3 full chunks + 1 partial chunk (~210 KB simulating multi-chunk RAW)
    raw = os.urandom(chunk_size * 3 + 17_321)
    expected_sha = hashlib.sha256(raw).hexdigest()

    init_res = client.post(
        "/api/remote/upload/init",
        headers=headers,
        json={
            "filename": "DSC09876.ARW",
            "total_bytes": len(raw),
            "chunk_size": chunk_size,
            "total_chunks": 4,
        },
    )
    assert init_res.status_code == 200, init_res.text
    upload_id = init_res.json()["upload_id"]

    # Send chunks out-of-order: 2, 0, then duplicate idempotent retry of 0, skipping 1 & 3
    for idx in (2, 0, 0):
        part = raw[idx * chunk_size : (idx + 1) * chunk_size]
        r = client.put(
            f"/api/remote/upload/{upload_id}/chunk?index={idx}",
            headers={**headers, "Content-Type": "application/octet-stream"},
            content=part,
        )
        assert r.status_code == 200, r.text

    # Completing while chunks 1 & 3 are missing must fail 400 WITHOUT deleting existing chunks
    premature = client.post(
        f"/api/remote/upload/{upload_id}/complete",
        headers=headers,
        json={"expected_sha256": expected_sha},
    )
    assert premature.status_code == 400
    assert "Missing chunks" in premature.json()["detail"]

    # Resume by uploading missing chunks 3 and 1
    for idx in (3, 1):
        part = raw[idx * chunk_size : (idx + 1) * chunk_size]
        r = client.put(
            f"/api/remote/upload/{upload_id}/chunk?index={idx}",
            headers={**headers, "Content-Type": "application/octet-stream"},
            content=part,
        )
        assert r.status_code == 200, r.text

    done = client.post(
        f"/api/remote/upload/{upload_id}/complete",
        headers=headers,
        json={"expected_sha256": expected_sha},
    )
    assert done.status_code == 200, done.text
    body = done.json()
    assert body["sha256"] == expected_sha
    assert body["size_bytes"] == len(raw)
    assert body["is_raw"] is True
    staged = Path(body["staged_path"])
    assert staged.is_file()
    assert staged.read_bytes() == raw

    # Temp chunk session directory must be cleaned up after completion
    chunks_dir = staged.parent / ".chunks" / upload_id
    assert not chunks_dir.exists()


def test_chunked_upload_50mb_scale_streaming_assembly(tmp_path: Path) -> None:
    client, _workspace, headers = _make_client(tmp_path)

    # 50 MB realistic Sony A7/ZV-E10 ARW payload in 2 MB chunks (25 chunks)
    chunk_size = 2 * 1024 * 1024
    total_chunks = 25
    total_bytes = chunk_size * total_chunks

    init_res = client.post(
        "/api/remote/upload/init",
        headers=headers,
        json={
            "filename": "A7M4_50MB.ARW",
            "total_bytes": total_bytes,
            "chunk_size": chunk_size,
            "total_chunks": total_chunks,
        },
    )
    assert init_res.status_code == 200
    upload_id = init_res.json()["upload_id"]

    hasher = hashlib.sha256()
    for idx in range(total_chunks):
        block = bytes([idx % 256]) * chunk_size
        hasher.update(block)
        r = client.put(
            f"/api/remote/upload/{upload_id}/chunk?index={idx}",
            headers={**headers, "Content-Type": "application/octet-stream"},
            content=block,
        )
        assert r.status_code == 200

    expected_sha = hasher.hexdigest()
    done = client.post(
        f"/api/remote/upload/{upload_id}/complete",
        headers=headers,
        json={"expected_sha256": expected_sha},
    )
    assert done.status_code == 200, done.text
    body = done.json()
    assert body["size_bytes"] == total_bytes
    assert body["sha256"] == expected_sha
    assert Path(body["staged_path"]).stat().st_size == total_bytes


def test_chunked_upload_sha256_mismatch_rolls_back_and_cleans_up(tmp_path: Path) -> None:
    client, workspace, headers = _make_client(tmp_path)

    chunk_size = 64 * 1024
    raw = b"A" * chunk_size
    init_res = client.post(
        "/api/remote/upload/init",
        headers=headers,
        json={
            "filename": "portrait.jpg",
            "total_bytes": len(raw),
            "chunk_size": chunk_size,
            "total_chunks": 1,
        },
    )
    assert init_res.status_code == 200
    upload_id = init_res.json()["upload_id"]

    put_res = client.put(
        f"/api/remote/upload/{upload_id}/chunk?index=0",
        headers={**headers, "Content-Type": "application/octet-stream"},
        content=raw,
    )
    assert put_res.status_code == 200

    bad = client.post(
        f"/api/remote/upload/{upload_id}/complete",
        headers=headers,
        json={"expected_sha256": "0" * 64},
    )
    assert bad.status_code == 422
    assert "SHA-256" in bad.json()["detail"]

    inbox = workspace / "_mobile_remote" / "inbox"
    assert not (inbox / ".chunks" / upload_id).exists()
    assert list(inbox.glob("*.jpg")) == []
    assert list(inbox.glob(".assemble_*.tmp")) == []


def test_stale_orphan_chunk_sessions_are_cleaned_automatically(tmp_path: Path) -> None:
    chunks_root = tmp_path / ".chunks"
    stale_dir = chunks_root / "up_stale_0001"
    fresh_dir = chunks_root / "up_fresh_0002"
    stale_dir.mkdir(parents=True)
    fresh_dir.mkdir(parents=True)
    stale_meta = stale_dir / "meta.json"
    fresh_meta = fresh_dir / "meta.json"
    stale_meta.write_text("{}", encoding="utf-8")
    fresh_meta.write_text("{}", encoding="utf-8")

    old_ts = time.time() - 7200
    os.utime(stale_meta, (old_ts, old_ts))

    removed = _cleanup_stale_chunk_sessions(chunks_root, max_age_seconds=3600)
    assert removed == 1
    assert not stale_dir.exists()
    assert fresh_dir.exists()
