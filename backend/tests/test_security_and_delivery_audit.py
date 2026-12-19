"""Regression tests for full-project audit findings (P1 & P2 backend fixes)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from portrait_craft.api.app import create_app
from portrait_craft.core.models import (
    BatchRequest,
    DeliveryItem,
    DeliveryRequest,
    ExportRecipe,
    FilenameTemplate,
)
from portrait_craft.mcp_server.server import (
    build_mcp_http_app,
    create_mcp_server,
    resolve_mcp_http_auth_token,
    run_mcp_server,
)
from portrait_craft.runtime import create_container


def _write_solid_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (96, 96)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    fmt = "PNG" if path.suffix.lower() == ".png" else "JPEG"
    img.save(path, format=fmt)


async def test_batch_folder_same_stem_different_extensions_never_overwrite(tmp_path: Path) -> None:
    """P1-1a: Folder batch export with same-stem files (.jpg & .png) produces distinct outputs."""
    src_dir = tmp_path / "originals"
    out_dir = tmp_path / "exports_out"
    jpg_src = src_dir / "IMG_001.jpg"
    png_src = src_dir / "IMG_001.png"
    _write_solid_image(jpg_src, (210, 160, 140))
    _write_solid_image(png_src, (80, 130, 190))
    before_hashes = [
        hashlib.sha256(jpg_src.read_bytes()).hexdigest(),
        hashlib.sha256(png_src.read_bytes()).hexdigest(),
    ]

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    job = await container.job_manager.submit_batch(
        BatchRequest(
            input_dir=str(src_dir),
            output_dir=str(out_dir),
            preset="natural_portrait",
            export_format="jpg",
            create_psd=False,
            create_proof=False,
        )
    )
    done = await container.job_manager.wait_for_job(job.job_id)
    assert done.status == "completed"
    assert done.succeeded_images == 2

    exported_paths = [Path(r.output_export_path) for r in done.results if r.output_export_path]
    assert len(exported_paths) == 2
    assert len({str(p).casefold() for p in exported_paths}) == 2
    for p in exported_paths:
        assert p.is_file()
    disk_files = sorted((out_dir / "exports").glob("*.jpg"))
    assert len(disk_files) == 2

    assert [
        hashlib.sha256(jpg_src.read_bytes()).hexdigest(),
        hashlib.sha256(png_src.read_bytes()).hexdigest(),
    ] == before_hashes


async def test_delivery_mixed_original_and_template_names_never_overwrite_and_pass_sha256(
    tmp_path: Path,
) -> None:
    """P1-1b: Selection delivery mixing original stem and colliding template output passes SHA-256 verify."""
    src_dir = tmp_path / "shoot"
    out_dir = tmp_path / "delivery"
    first = src_dir / "hero_01.jpg"
    second = src_dir / "raw_clip.png"
    third = src_dir / "hero_01_compare.png"
    _write_solid_image(first, (220, 175, 155))
    _write_solid_image(second, (120, 170, 210))
    _write_solid_image(third, (160, 200, 140))

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    req = DeliveryRequest(
        output_dir=str(out_dir),
        items=[
            # Item 0: template disabled -> wants "hero_01" + "hero_01_compare"
            DeliveryItem(
                input_path=str(first),
                recipe=ExportRecipe(
                    preset="natural_portrait",
                    export_format="jpg",
                    create_psd=False,
                    create_proof=False,
                    export_before_after=True,
                ),
            ),
            # Item 1: template enabled -> renders identically to "hero_01"!
            DeliveryItem(
                input_path=str(second),
                recipe=ExportRecipe(
                    preset="natural_portrait",
                    export_format="jpg",
                    create_psd=False,
                    create_proof=False,
                    filename_template=FilenameTemplate(enabled=True, pattern="hero_01"),
                ),
            ),
            # Item 2: template disabled -> wants "hero_01_compare", colliding with item 0's compare promo!
            DeliveryItem(
                input_path=str(third),
                recipe=ExportRecipe(
                    preset="natural_portrait",
                    export_format="jpg",
                    create_psd=False,
                    create_proof=False,
                ),
            ),
        ],
    )
    job = await container.job_manager.submit_delivery(req)
    done = await container.job_manager.wait_for_job(job.job_id)
    assert done.status == "completed"
    assert done.succeeded_images == 3

    all_written: list[str] = []
    for res in done.results:
        assert res.output_export_path
        all_written.append(str(Path(res.output_export_path)).casefold())
        if res.output_before_after_path:
            all_written.append(str(Path(res.output_before_after_path)).casefold())
    assert len(all_written) == 4
    assert len(set(all_written)) == 4

    verification = await container.job_manager.verify_delivery(done.job_id)
    assert verification.valid is True, verification.issues
    assert verification.checked_files == 4


def test_admin_websocket_rejects_untrusted_browser_origin_even_on_loopback(tmp_path: Path) -> None:
    """P1-4a: Browser CSWSH defense rejects untrusted Origin headers on loopback WS."""
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    app = create_app(container=container)
    client = TestClient(app, client=("127.0.0.1", 50000))

    with (
        pytest.raises(WebSocketDisconnect) as exc_info,
        client.websocket_connect("/ws/agent", headers={"Origin": "https://evil.example"}),
    ):
        pass
    assert exc_info.value.code == 1008

    with (
        pytest.raises(WebSocketDisconnect) as spoof_exc,
        client.websocket_connect("/ws/agent", headers={"Origin": "http://localhost.evil.example"}),
    ):
        pass
    assert spoof_exc.value.code == 1008

    # Trusted desktop Tauri / localhost origins are allowed on loopback
    with client.websocket_connect("/ws/agent", headers={"Origin": "http://localhost:1420"}) as ws:
        assert ws is not None

    # Defense-in-depth: pairing-info rejects requests marked as mobile-p2p proxy
    resp = client.get(
        "/api/remote/pairing-info",
        headers={"X-Portrait-Craft-Client": "mobile-p2p"},
    )
    assert resp.status_code == 403


def test_fastmcp_http_requires_strong_token_for_non_loopback_and_enforces_bearer_auth(
    tmp_path: Path,
) -> None:
    """P1-4c: FastMCP streamable-http refuses unauthenticated non-loopback bind and enforces Bearer."""
    with pytest.raises(ValueError, match="non-loopback"):
        resolve_mcp_http_auth_token("0.0.0.0", explicit_token="")

    with pytest.raises(ValueError, match="non-loopback"):
        run_mcp_server(transport="streamable-http", host="0.0.0.0", auth_token="short")

    secret = "mcp_prod_secret_token_0123456789abcdef"
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    mcp = create_mcp_server(container.tools, host="0.0.0.0", port=8766)
    http_app = build_mcp_http_app(mcp, host="0.0.0.0", auth_token=secret)

    with TestClient(http_app) as client:
        unauth = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert unauth.status_code == 401
        assert unauth.headers.get("www-authenticate") == "Bearer"

        wrong = client.post(
            "/mcp",
            headers={"Authorization": "Bearer wrong_token"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        assert wrong.status_code == 401

        bad_origin = client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {secret}", "Origin": "https://evil.example"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        assert bad_origin.status_code == 403

        ok = client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {secret}",
                "Accept": "application/json, text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert ok.status_code not in (401, 403)


def test_social_card_16bit_tiff_export_preserves_full_resolution_and_true_16bit_precision(
    tmp_path: Path,
) -> None:
    """P2-5: Disk social card export uses full-precision float32 pipeline rather than 8-bit 1440px preview."""
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()
    src_tiff = src_dir / "grad16.tif"

    # Build a true 16-bit horizontal ramp wider than the 1440px preview limit (1600 x 180)
    ramp = np.linspace(4096, 61440, 1600, dtype=np.uint16)
    img16 = np.broadcast_to(ramp[None, :, None], (180, 1600, 3)).copy()
    tifffile.imwrite(str(src_tiff), img16)

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    client = TestClient(create_app(container=container), client=("127.0.0.1", 50000))

    resp = client.post(
        "/api/export/social-card",
        json={
            "input_path": str(src_tiff),
            "output_dir": str(out_dir),
            "mode": "art_frame",
            "preview_only": False,
            "preset": "natural_portrait",
            "export_format": "tiff",
            "export_bit_depth": 16,
            "art_frame": {"enabled": True, "style": "film_strip"},
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["output_path"] is not None
    # Film-strip style has 0 side padding -> exported width matches true source width (>= 1600, NOT 1440!)
    assert body["width"] >= 1600

    written = tifffile.imread(body["output_path"])
    assert written.dtype == np.uint16
    assert written.shape[1] >= 1600
    photo_region = written[:180, :1600, 0]
    non_8bit_multiples = int(np.count_nonzero(photo_region % 257 != 0))
    assert non_8bit_multiples > photo_region.size // 2, (
        "Expected genuine 16-bit tonal levels, not 8-bit values multiplied by 257"
    )


def test_model_manager_defaults_to_commercial_safe_recommendations_and_allows_unlock(
    tmp_path: Path,
) -> None:
    """P2-7: Recommended models and auto-routing default to commercial_ok weights, with manual unlock."""
    from portrait_craft.ai_runtime.hardware import GPUDeviceInfo, HardwareProfiler
    from portrait_craft.ai_runtime.manager import ModelManager, ModelSecurityError
    from portrait_craft.ai_runtime.manifest import ModelCatalog, ModelSpec

    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 24000),
        ort_probe=lambda: (True, "1.20.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: GPUDeviceInfo(
            name="NVIDIA GeForce RTX 4090",
            vendor="nvidia",
            vram_total_mb=24576,
            vram_free_mb=22000,
            discrete=True,
            fp16_supported=True,
            backend="cuda",
        ),
    )
    # Attach a synthetic non-commercial overlay (simulating Personal Track overlay) to verify
    # strict commercial_only=True guardrails + explicit unlock behavior.
    nc_overlay = ModelCatalog(
        version=2,
        models=[
            ModelSpec(
                id="personal-da2-base-nc",
                name="Personal Depth Base (CC-BY-NC-4.0)",
                slot="depth",
                tier="pro",
                recommended_tiers=["pro", "ultra"],
                min_vram_gb=4.0,
                est_vram_mb=1024,
                size_mb=180.0,
                size_bytes=188_743_680,
                license="CC-BY-NC-4.0",
                license_tier="personal_non_commercial",
                commercial_ok=False,
                sha256="b" * 64,
                url="https://huggingface.co/example/da2-base/resolve/main/model.onnx",
                filename="personal_da2_base.onnx",
                input_size=518,
            ),
            ModelSpec(
                id="personal-scrfd-10g-nc",
                name="Personal SCRFD-10G (Non-Commercial)",
                slot="face_detector",
                tier="pro",
                recommended_tiers=["pro", "ultra"],
                min_vram_gb=2.0,
                est_vram_mb=512,
                size_mb=16.0,
                size_bytes=16_777_216,
                license="Non-Commercial Research-Only",
                license_tier="personal_non_commercial",
                commercial_ok=False,
                sha256="c" * 64,
                url="https://huggingface.co/example/scrfd/resolve/main/det_10g.onnx",
                filename="personal_scrfd_10g.onnx",
                input_size=640,
            ),
        ],
    )
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=profiler,
        extra_catalog=nc_overlay,
    )
    # Personal edition defaults to extended weights unlocked (`commercial_only=False`) and serial orchestration.
    assert mgr.config.commercial_only is False
    assert mgr.config.execution_mode == "serial"
    # Enabling commercial_only enforces strict commercial-safe recommendations and blocks non-commercial overrides.
    mgr.set_runtime_config(commercial_only=True)
    assert mgr.config.commercial_only is True
    assert mgr.snapshot.effective_tier == "ultra"
    assert mgr.snapshot.ultra_memory_class == "24gb_plus"

    rec_safe = mgr.recommended_models_for_tier("ultra")
    for mid in rec_safe.values():
        if mid is not None:
            spec = mgr.catalog.get(mid)
            assert spec is not None and spec.is_commercial_safe is True
    assert rec_safe["depth"] == "depth-anything-v3-mono-large-fp16"
    assert rec_safe["face_parsing"] is None
    assert rec_safe["face_detector"] == "yunet-face-detector"
    assert rec_safe["human_parsing"] == "schp-atr-18-int8"
    assert rec_safe["demographics"] == "fairface-age-vit-fp16"
    assert rec_safe["scene_parsing"] == "upernet-convnext-tiny-ade20k"
    assert rec_safe["relight"] == "metric3d-v2-vitl-normal-fp16"
    assert rec_safe["face_restore"] is None
    assert rec_safe["interactive_seg"] == "sam2-1-hiera-tiny"
    assert rec_safe["culling_iq"] == "siglip2-so400m-vision-fp16"

    mgr.set_runtime_config(model_preference="efficiency")
    assert mgr.snapshot.effective_tier == "ultra"
    assert mgr.recommended_models_for_tier()["relight"] == "metric3d-v2-vits-normal-fp16"
    assert mgr.recommended_models_for_tier()["matte"] == "birefnet-lite-fp16"
    restarted = ModelManager(
        models_dir=mgr.models_dir,
        cache_dir=tmp_path / "cache",
        profiler=profiler,
        extra_catalog=nc_overlay,
    )
    assert restarted.config.model_preference == "efficiency"
    assert restarted.config.commercial_only is True
    mgr.set_runtime_config(model_preference="quality")

    # Blocking non-commercial slot override while commercial_only=True
    with pytest.raises(ModelSecurityError, match="non-commercial"):
        mgr.set_runtime_config(slot_overrides={"depth": "personal-da2-base-nc"})

    for model_id in ("personal-da2-base-nc", "personal-scrfd-10g-nc"):
        spec = mgr.catalog.get(model_id)
        assert spec is not None and not spec.commercial_ok
        path = mgr.resolve_model_path(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-nc-weight")
        assert mgr.resolve_slot_candidates(spec.slot) == []

    # Manual unlock (commercial_only=False) exposes overlay models and permits override
    mgr.set_runtime_config(commercial_only=False, slot_overrides={"depth": "personal-da2-base-nc"})
    assert mgr.config.commercial_only is False
    candidates = mgr.resolve_slot_candidates("depth")
    assert candidates and candidates[0][0].id == "personal-da2-base-nc"

    # Older commercial configs could explicitly select SCRFD before its license was corrected.
    legacy = mgr.config.model_copy(update={
        "commercial_only": True, "slot_overrides": {"face_detector": "scrfd-10g-kps"},
    })
    (mgr.models_dir / "ai_runtime_config.json").write_text(legacy.model_dump_json(), encoding="utf-8")
    migrated = ModelManager(models_dir=mgr.models_dir, cache_dir=tmp_path / "cache", profiler=profiler)
    assert migrated.config.slot_overrides == {}
    detector = migrated.active_slot_states()["face_detector"]
    assert detector["target_model_id"] == "yunet-face-detector"
    assert detector["active_model_id"] is None


def test_ws_agent_plain_text_does_not_crash_or_leak_previous_context(tmp_path: Path) -> None:
    """P2-9: Plain text messages on /ws/agent must not raise UnboundLocalError or reuse prior context."""
    from portrait_craft.core.models import AgentEvent

    captured_calls: list[tuple[str, object]] = []

    class _RecordingRunner:
        async def run(self, message: str, *, history=None, session_id=None, edit_context=None):
            captured_calls.append((message, edit_context))
            yield AgentEvent(event_type="assistant_delta", content=f"echo:{message}", session_id=session_id)

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    container.agent_runner = _RecordingRunner()  # type: ignore[assignment]
    client = TestClient(create_app(container=container), client=("127.0.0.1", 50000))

    with client.websocket_connect("/ws/agent") as ws:
        # 1) First message is plain non-JSON text -> previously crashed with UnboundLocalError!
        ws.send_text("hello plain text first")
        first_reply = ws.receive_json()
        assert first_reply["content"] == "echo:hello plain text first"

        # 2) Second message is JSON with edit context
        ws.send_json({"message": "brighten", "context": {"input_path": str(tmp_path / "a.jpg")}})
        second_reply = ws.receive_json()
        assert second_reply["content"] == "echo:brighten"

        # 3) Third message is plain non-JSON text -> must NOT inherit second message's context!
        ws.send_text("plain text after json")
        third_reply = ws.receive_json()
        assert third_reply["content"] == "echo:plain text after json"

    assert captured_calls[0][1] is None
    assert captured_calls[1][1] is not None
    assert captured_calls[2][1] is None


def test_cors_preflight_and_403_headers_survive_admin_token_middleware(tmp_path: Path) -> None:
    """Tauri Windows WebView2 (http://tauri.localhost) sends OPTIONS preflights without custom auth headers.

    CORSMiddleware must wrap protect_private_api so preflights succeed with 200 and 403 responses still
    carry Access-Control-Allow-Origin rather than collapsing into browser 'Failed to fetch'.
    """
    token = "a" * 64
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    app = create_app(
        container=container,
        review_admin_token=token,
        require_admin_token=True,
    )
    client = TestClient(app, client=("127.0.0.1", 50000))
    tauri_origin = "http://tauri.localhost"

    for path in ("/health", "/projects", "/api/models"):
        preflight = client.options(
            path,
            headers={
                "Origin": tauri_origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "content-type, x-review-admin-token",
            },
        )
        assert preflight.status_code == 200, f"OPTIONS {path} failed: {preflight.status_code} {preflight.text}"
        assert preflight.headers.get("access-control-allow-origin") == tauri_origin
        allow_headers = (preflight.headers.get("access-control-allow-headers") or "").lower()
        assert "x-review-admin-token" in allow_headers

    denied = client.get("/api/models", headers={"Origin": tauri_origin})
    assert denied.status_code == 403
    assert denied.headers.get("access-control-allow-origin") == tauri_origin

    allowed = client.get(
        "/api/models",
        headers={"Origin": tauri_origin, "X-Review-Admin-Token": token},
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == tauri_origin
