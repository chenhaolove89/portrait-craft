"""Phase 2 standalone commercial server tests:
- AssetRef unified resolution (chunked upload + SHA-256 dedup + read-only NAS mount + path traversal block)
- Preemptive GPU priority scheduler (P0 interactive preview jumps ahead of P1/P2 batch)
- RTX 5090 32GB Blackwell hardware tier & VRAM hot-residency budget
- Offline Ed25519 commercial license signing, tamper/expiry/rollback/hardware/seat enforcement
- End-to-end one-way commercial private repo export + isolated subprocess `--self-check` boot test
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.ai_runtime.hardware import (
    GPUDeviceInfo,
    build_tier_profiles,
    is_blackwell_or_newer,
)
from portrait_craft.api.app import create_app
from portrait_craft.core.asset_gateway import AssetRef
from portrait_craft.core.licensing import (
    LicenseEnforcer,
    LicensePayload,
    generate_ed25519_keypair,
    sign_license,
    verify_license_document,
)
from portrait_craft.core.scheduler import GpuPriorityScheduler, PriorityLevel
from portrait_craft.core.security import PathSecurityError
from portrait_craft.runtime import create_container
from portrait_craft.server_main import build_server_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_sample_jpeg_bytes(color: tuple[int, int, int] = (180, 140, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (192, 192), color=color).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_asset_gateway_chunked_upload_dedup_nas_and_preview_integration(tmp_path: Path) -> None:
    nas_root = tmp_path / "studio_nas"
    nas_sub = nas_root / "2026-12"
    nas_sub.mkdir(parents=True)
    nas_photo = nas_sub / "DSC0001.jpg"
    nas_photo.write_bytes(_make_sample_jpeg_bytes((200, 160, 140)))

    container = create_container(
        data_dir=tmp_path / "server_data",
        nas_mounts={"studio_raw": nas_root},
        allow_local_asset_paths=False,
        edition="commercial",
        server_mode="all-in-one",
    )
    app = create_app(container, require_admin_token=False)
    client = TestClient(app, client=("127.0.0.1", 50000))

    # 1. NAS mounts endpoint lists alias without leaking host path
    mounts_resp = client.get("/api/assets/mounts")
    assert mounts_resp.status_code == 200
    assert mounts_resp.json()["mounts"] == [{"name": "studio_raw", "available": True, "read_only": True}]

    # 2. NAS traversal is blocked; valid NAS asset renders preview directly (zero upload)
    assert container.asset_gateway is not None
    with pytest.raises(PathSecurityError):
        container.asset_gateway.resolve_to_local_path(
            AssetRef(kind="nas_path", nas_mount="studio_raw", rel_path="../escape.jpg")
        )
    nas_preview = client.post(
        "/api/edit/preview",
        json={
            "asset": {"kind": "nas_path", "nas_mount": "studio_raw", "rel_path": "2026-12/DSC0001.jpg"},
            "preset": "natural_portrait",
        },
    )
    assert nas_preview.status_code == 200
    assert "after" in nas_preview.json()

    # 3. Direct local_path is refused when allow_local_asset_paths=False
    local_blocked = client.post(
        "/api/edit/preview",
        json={
            "asset": {"kind": "local_path", "path": str(nas_photo)},
            "preset": "natural_portrait",
        },
    )
    assert local_blocked.status_code == 403

    # 4. Chunked upload -> SHA-256 verification -> instant dedup -> preview via object_key
    raw_bytes = _make_sample_jpeg_bytes((150, 120, 110))
    sha = hashlib.sha256(raw_bytes).hexdigest()
    init_resp = client.post(
        "/api/assets/upload/init",
        json={
            "filename": "proxy_001.jpg",
            "total_bytes": len(raw_bytes),
            "variant": "proxy_2k",
            "sha256": sha,
            "chunk_size": 65536,
        },
    )
    assert init_resp.status_code == 200
    init_data = init_resp.json()
    assert init_data["already_exists"] is False
    upload_id = init_data["upload_id"]

    put_resp = client.put(
        f"/api/assets/upload/{upload_id}/chunk?chunk_index=0",
        content=raw_bytes,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert put_resp.status_code == 200

    done_resp = client.post(
        f"/api/assets/upload/{upload_id}/complete",
        json={"expected_sha256": sha},
    )
    assert done_resp.status_code == 200
    asset_ref = done_resp.json()["asset"]
    assert asset_ref["kind"] == "object_key"
    assert asset_ref["asset_id"] == sha

    # Second init with same SHA-256 deduplicates immediately without re-uploading
    dedup_resp = client.post(
        "/api/assets/upload/init",
        json={
            "filename": "proxy_001.jpg",
            "total_bytes": len(raw_bytes),
            "variant": "proxy_2k",
            "sha256": sha,
        },
    )
    assert dedup_resp.status_code == 200
    assert dedup_resp.json()["already_exists"] is True

    # Preview via uploaded object_key succeeds
    obj_preview = client.post(
        "/api/edit/preview",
        json={"asset": asset_ref, "preset": "commercial_portrait"},
    )
    assert obj_preview.status_code == 200
    assert "after" in obj_preview.json()


@pytest.mark.asyncio
async def test_gpu_priority_scheduler_preempts_batch_for_p0_preview() -> None:
    scheduler = GpuPriorityScheduler(max_concurrent=1)
    order: list[str] = []
    holder_entered = asyncio.Event()
    release_holder = asyncio.Event()

    async def holder() -> None:
        async with scheduler.acquire(PriorityLevel.BATCH_EXPORT, label="holder"):
            holder_entered.set()
            await release_holder.wait()

    async def worker(prio: PriorityLevel, name: str) -> None:
        async with scheduler.acquire(prio, label=name):
            order.append(name)

    t_holder = asyncio.create_task(holder())
    await holder_entered.wait()

    t_p2_a = asyncio.create_task(worker(PriorityLevel.BATCH_EXPORT, "p2_a"))
    t_p2_b = asyncio.create_task(worker(PriorityLevel.BATCH_EXPORT, "p2_b"))
    await asyncio.sleep(0.01)
    t_p1 = asyncio.create_task(worker(PriorityLevel.SINGLE_RENDER, "p1"))
    t_p0 = asyncio.create_task(worker(PriorityLevel.INTERACTIVE_PREVIEW, "p0"))
    await asyncio.sleep(0.01)

    release_holder.set()
    await asyncio.gather(t_holder, t_p2_a, t_p2_b, t_p1, t_p0)

    assert order == ["p0", "p1", "p2_a", "p2_b"]
    stats = scheduler.stats()
    assert stats["p0_preemptions"] >= 1
    assert stats["completed_total"] == 5


def test_rtx_5090_32gb_blackwell_tier_and_hot_residency() -> None:
    gpu = GPUDeviceInfo(
        name="NVIDIA GeForce RTX 5090",
        vendor="nvidia",
        vram_total_mb=32768,
        vram_free_mb=31200,
        discrete=True,
        compute_capability="12.0",
        fp16_supported=True,
        bf16_supported=True,
        backend="cuda",
    )
    assert is_blackwell_or_newer(gpu) is True
    profiles = build_tier_profiles(gpu)
    ultra = profiles["ultra"]
    assert ultra.vram_budget_mb >= 28000
    assert ultra.max_loaded_models == 9
    assert ultra.keep_resident is True


def test_ed25519_offline_license_verification_and_fastapi_seat_enforcement(tmp_path: Path) -> None:
    priv, pub = generate_ed25519_keypair()
    now = datetime.now(UTC)

    valid_payload = LicensePayload(
        license_id="LIC-2026-5090-01",
        customer="Flagship Studio",
        edition="commercial_onprem_5090",
        max_concurrent_seats=2,
        features=["batch_export", "psd_handoff", "nas_mount"],
        hardware_fingerprints=["GPU-TEST-5090"],
        issued_at=(now - timedelta(days=1)).isoformat().replace("+00:00", "Z"),
        expires_at=(now + timedelta(days=30)).isoformat().replace("+00:00", "Z"),
    )
    signed = sign_license(valid_payload, priv)

    # 1. Valid verification with matching hardware fingerprint
    ok = verify_license_document(
        signed,
        pub,
        now=now,
        local_fingerprints={"GPU-TEST-5090"},
        required_feature="nas_mount",
        clock_watermark_path=tmp_path / "clock.wm",
    )
    assert ok.valid is True
    assert ok.customer == "Flagship Studio"
    assert ok.max_concurrent_seats == 2

    # 2. Tampering payload breaks Ed25519 signature
    tampered = signed.model_copy(update={"payload_b64": signed.payload_b64[:-2] + "AA"})
    assert verify_license_document(tampered, pub, now=now, local_fingerprints={"GPU-TEST-5090"}).reason == "invalid_signature"

    # 3. Hardware mismatch rejected
    assert (
        verify_license_document(signed, pub, now=now, local_fingerprints={"GPU-OTHER"}).reason
        == "hardware_fingerprint_mismatch"
    )

    # 4. Clock rollback rejected via watermark
    assert (
        verify_license_document(
            signed,
            pub,
            now=now - timedelta(hours=2),
            local_fingerprints={"GPU-TEST-5090"},
            clock_watermark_path=tmp_path / "clock.wm",
        ).reason
        == "clock_rollback_detected"
    )

    # 5. Expired license rejected
    expired_payload = valid_payload.model_copy(
        update={
            "hardware_fingerprints": [],
            "expires_at": (now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
        }
    )
    expired_doc = sign_license(expired_payload, priv)
    assert verify_license_document(expired_doc, pub, now=now).reason == "license_expired"

    # 6. FastAPI enforcement: 402 on expired license, 200 on valid, 429 on seat overflow
    lic_file = tmp_path / "license.lic"
    lic_file.write_text(expired_doc.model_dump_json(), encoding="utf-8")
    enforcer = LicenseEnforcer(enforced=True, license_path=lic_file, public_key_b64=pub)
    container = create_container(
        data_dir=tmp_path / "data",
        edition="commercial",
        server_mode="all-in-one",
        license_enforcer=enforcer,
    )
    app = create_app(container, require_admin_token=False)
    client = TestClient(app, client=("127.0.0.1", 50000))

    assert client.get("/api/license/status").json()["valid"] is False
    assert client.get("/api/models").status_code == 402

    # Swap in valid (non-hardware-bound) license with max_concurrent_seats=2
    active_doc = sign_license(valid_payload.model_copy(update={"hardware_fingerprints": []}), priv)
    lic_file.write_text(active_doc.model_dump_json(), encoding="utf-8")
    assert client.get("/api/models", headers={"X-Client-Seat-Id": "retoucher-1"}).status_code == 200
    assert client.get("/api/models", headers={"X-Client-Seat-Id": "retoucher-2"}).status_code == 200
    assert client.get("/api/models", headers={"X-Client-Seat-Id": "retoucher-3"}).status_code == 429


def test_commercial_private_repo_export_boots_isolated_with_build_lock(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        from export_commercial_repo import EXCLUDED_REL_FILES, export_commercial_tree
    finally:
        sys.path.pop(0)

    exported = tmp_path / "portrait-craft-commercial"
    receipt = export_commercial_tree(REPO_ROOT, exported, force=True)
    assert receipt["leaked_excluded_files"] == []
    assert receipt["locked_by_build"] is True
    for rel in EXCLUDED_REL_FILES:
        assert not (exported / rel).exists()
    assert "opencv-python-headless" in (exported / "backend" / "pyproject.toml").read_text(encoding="utf-8")

    # Boot server_main --self-check purely from the exported commercial tree even when env asks for personal!
    env = os.environ.copy()
    env["PYTHONPATH"] = str(exported / "backend" / "src")
    env["PORTRAIT_CRAFT_EDITION"] = "personal"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "portrait_craft.server_main",
            "--self-check",
            "--mode",
            "all-in-one",
            "--data-dir",
            str(tmp_path / "isolated_data"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    out = json.loads(proc.stdout)
    assert out["status"] == "ok"
    assert out["edition"] == "commercial"
    assert out["locked_by_build"] is True
    assert out["server_mode"] == "all-in-one"


def test_server_main_worker_mode_forces_commercial_only(tmp_path: Path) -> None:
    token = "w" * 32
    worker_app = build_server_app(
        mode="worker",
        edition="commercial",
        data_dir=tmp_path / "w",
        admin_token=token,
    )
    client = TestClient(worker_app)
    resp = client.get("/v1/capabilities", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert resp.json()["commercial_only"] is True
