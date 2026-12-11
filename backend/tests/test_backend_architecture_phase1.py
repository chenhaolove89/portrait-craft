"""Phase 1 backend architecture guardrails & regression tests.

Covers:
1. Geometry field registry single source of truth vs active face/body warp math.
2. Fit preview Stage-1 retouch cache hit/miss & bit-exact parity vs cold render.
3. AI model download mirror rewriting (`hf-mirror.com`), auto fallback & API persistence.
4. Legacy facade imports resolve to the shared module implementations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.ai_runtime.hardware import GPUDeviceInfo, HardwareProfiler
from portrait_craft.ai_runtime.manager import (
    ModelManager,
    ModelSecurityError,
    resolve_download_urls,
)
from portrait_craft.ai_runtime.manifest import ModelCatalog, ModelSpec
from portrait_craft.api.app import create_app
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.models import (
    ALL_GEOMETRY_STRENGTH_FIELDS,
    BODY_GEOMETRY_FIELDS,
    FACE_GEOMETRY_FIELDS,
    FaceEdit,
    FaceRetouchOverrides,
    RetouchStrengths,
    has_active_body_geometry,
)
from portrait_craft.core.pipeline import _geometry_is_active, _geometry_signature
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.body import body_geometry_strength
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.geometry import face_geometry_strength
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


class _DeterministicPortraitAnalyzer(FaceAnalyzer):
    """Lightweight deterministic face analyzer so Stage-1 retouch executes predictably in tests."""

    name = "deterministic-phase1-face"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        h, w = image.shape[:2]
        cx, cy = w * 0.5, h * 0.45
        rx, ry = w * 0.18, h * 0.24
        # Build a smooth 468-point synthetic landmark cloud centered in the frame.
        angles = np.linspace(0.0, 2.0 * np.pi, 468, endpoint=False, dtype=np.float32)
        radii = 0.45 + 0.50 * (np.arange(468, dtype=np.float32) / 468.0)
        xs = np.clip(cx + np.cos(angles) * rx * radii, 2.0, w - 3.0)
        ys = np.clip(cy + np.sin(angles) * ry * radii, 2.0, h - 3.0)
        landmarks = np.stack([xs, ys], axis=-1).astype(np.float32)

        yy, xx = np.ogrid[:h, :w]
        ell = ((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2
        skin_mask = np.where(ell <= 1.0, 255, 0).astype(np.uint8)
        bounds = (
            max(0, int(cx - rx)),
            max(0, int(cy - ry)),
            min(w, int(cx + rx)),
            min(h, int(cy + ry)),
        )
        return [AnalyzedFace(landmarks=landmarks, skin_mask=skin_mask, bounds=bounds)]


def _make_portrait_test_image(path: Path, size: tuple[int, int] = (240, 300)) -> Path:
    w, h = size
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    bg_r = 185.0 + 25.0 * (yy / max(1, h - 1))
    bg_g = 192.0 + 20.0 * (xx / max(1, w - 1))
    bg_b = 205.0 - 15.0 * (yy / max(1, h - 1))
    img = np.stack([bg_r, bg_g, bg_b], axis=-1)

    cx, cy = w * 0.5, h * 0.45
    rx, ry = w * 0.18, h * 0.24
    face_mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    # Warm skin-like patch with subtle texture variation so smoothing actually alters pixels.
    texture = 8.0 * np.sin(xx * 0.35) * np.cos(yy * 0.35)
    img[face_mask, 0] = 216.0 + texture[face_mask]
    img[face_mask, 1] = 174.0 + texture[face_mask] * 0.8
    img[face_mask, 2] = 152.0 + texture[face_mask] * 0.6

    rgb = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# 1. Geometry Field Single Source of Truth Guardrail
# ---------------------------------------------------------------------------


def test_geometry_field_registry_covers_all_active_warp_fields() -> None:
    zero_updates: dict[str, Any] = {}
    float_fields: list[str] = []
    for name, info in RetouchStrengths.model_fields.items():
        if info.annotation is float:
            zero_updates[name] = 0.0
            float_fields.append(name)
        elif info.annotation is bool:
            zero_updates[name] = False

    zero_strengths = RetouchStrengths.model_validate(zero_updates)
    assert face_geometry_strength(zero_strengths) == 0.0
    assert body_geometry_strength(zero_strengths) == 0.0
    assert not has_active_body_geometry(zero_strengths)

    discovered_face: set[str] = set()
    discovered_body: set[str] = set()
    for field_name in float_fields:
        candidate = zero_strengths.model_copy(update={field_name: 0.5})
        if face_geometry_strength(candidate) > 0.0:
            discovered_face.add(field_name)
        if body_geometry_strength(candidate) > 0.0:
            discovered_body.add(field_name)

    assert discovered_face == set(FACE_GEOMETRY_FIELDS)
    assert discovered_body == set(BODY_GEOMETRY_FIELDS)
    assert ALL_GEOMETRY_STRENGTH_FIELDS == FACE_GEOMETRY_FIELDS + BODY_GEOMETRY_FIELDS
    assert set(ALL_GEOMETRY_STRENGTH_FIELDS).issubset(FaceRetouchOverrides.model_fields.keys())

    # Every registered geometry field must invalidate `_geometry_signature` and trigger `_geometry_is_active`
    # both globally and via per-face overrides when reshaping is enabled.
    base_preset = get_preset("natural_portrait").model_copy(
        update={
            "child_safe": False,
            "strengths": zero_strengths.model_copy(
                update={"allow_face_reshape": True, "allow_body_reshape": True}
            ),
            "face_edits": [],
        }
    )
    base_sig = _geometry_signature(base_preset)
    assert not _geometry_is_active(base_preset)

    for field_name in ALL_GEOMETRY_STRENGTH_FIELDS:
        global_preset = base_preset.model_copy(
            update={"strengths": base_preset.strengths.model_copy(update={field_name: 0.5})}
        )
        assert _geometry_is_active(global_preset), f"Global {field_name} failed to activate geometry"
        assert _geometry_signature(global_preset) != base_sig, (
            f"Global {field_name} failed to change geometry signature"
        )

        local_preset = base_preset.model_copy(
            update={
                "face_edits": [
                    FaceEdit(
                        face_index=0,
                        overrides=FaceRetouchOverrides(**{field_name: 0.5}),
                    )
                ]
            }
        )
        assert _geometry_is_active(local_preset), f"Local {field_name} failed to activate geometry"
        assert _geometry_signature(local_preset) != base_sig, (
            f"Local {field_name} failed to change geometry signature"
        )


# ---------------------------------------------------------------------------
# 2. Fit Preview Stage-1 Retouch Cache Hit/Miss & Bit-Exact Parity
# ---------------------------------------------------------------------------


async def test_fit_preview_stage1_cache_skips_retouch_on_darkroom_edits_with_bit_exact_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _make_portrait_test_image(tmp_path / "portrait_stage1.png")

    def _build_container(subdir: str):
        root = tmp_path / subdir
        local = LocalComputeProvider(
            face_analyzer=_DeterministicPortraitAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        )
        return create_container(
            read_roots=[tmp_path],
            write_roots=[root],
            local_compute=local,
            asset_dir=root / "luts",
            review_dir=root / "reviews",
            project_dir=root / "projects",
            jobs_db=root / "jobs.sqlite3",
        )

    warm_container = _build_container("warm")
    pipeline = warm_container.pipeline

    retouch_calls = 0
    orig_retouch = pipeline.local_compute.retouch_precision

    def _counted_retouch(*args: Any, **kwargs: Any) -> Any:
        nonlocal retouch_calls
        retouch_calls += 1
        return orig_retouch(*args, **kwargs)

    monkeypatch.setattr(pipeline.local_compute, "retouch_precision", _counted_retouch)

    base_preset = get_preset("natural_portrait")
    first_render = await pipeline.render_preview_details(str(source), base_preset)
    assert first_render.after.size == first_render.before.size
    assert retouch_calls == 1

    # Stage-2 darkroom edits (tone, shadows, backdrop cleanup, post-crop vignette, rotation)
    # must reuse cached Stage-1 retouch pixels without calling `retouch_precision` again.
    darkroom_preset = base_preset.model_copy(
        update={
            "adjustments": base_preset.adjustments.model_copy(
                update={
                    "color": base_preset.adjustments.color.model_copy(
                        update={"exposure": 0.45, "shadows": 25.0}
                    ),
                    "backdrop": base_preset.adjustments.backdrop.model_copy(
                        update={"cleanup_strength": 0.4}
                    ),
                    "vignette_amount": -22.0,
                    "framing": base_preset.adjustments.framing.model_copy(
                        update={"rotate_deg": 2.5}
                    ),
                }
            )
        }
    )
    warm_darkroom = await pipeline.render_preview_details(str(source), darkroom_preset)
    assert retouch_calls == 1

    # Additional sequential darkroom tweak must still hit Stage-1 cache.
    darkroom_preset_2 = darkroom_preset.model_copy(
        update={
            "adjustments": darkroom_preset.adjustments.model_copy(
                update={
                    "color": darkroom_preset.adjustments.color.model_copy(
                        update={"contrast": 16.0, "highlights": -18.0}
                    ),
                    "vignette_amount": -35.0,
                }
            )
        }
    )
    await pipeline.render_preview_details(str(source), darkroom_preset_2)
    assert retouch_calls == 1

    # Verify strict bit-exact pixel parity against an independent cold-start pipeline.
    cold_container = _build_container("cold")
    cold_darkroom = await cold_container.pipeline.render_preview_details(str(source), darkroom_preset)
    np.testing.assert_array_equal(
        np.asarray(warm_darkroom.after, dtype=np.uint8),
        np.asarray(cold_darkroom.after, dtype=np.uint8),
    )

    # Modifying a Stage-1 retouch strength must invalidate the Stage-1 cache and re-run retouch.
    stage1_changed = darkroom_preset.model_copy(
        update={
            "strengths": darkroom_preset.strengths.model_copy(
                update={"skin_smoothing": 0.72}
            )
        }
    )
    await pipeline.render_preview_details(str(source), stage1_changed)
    assert retouch_calls == 2


# ---------------------------------------------------------------------------
# 3. AI Model Center Mirror Rewrite, Auto Fallback & API Persistence
# ---------------------------------------------------------------------------


async def test_model_manager_mirror_rewrite_and_auto_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PORTRAIT_CRAFT_HF_MIRROR", raising=False)
    hf_url = "https://huggingface.co/org/repo/resolve/main/model.onnx"
    mirror_url = "https://hf-mirror.com/org/repo/resolve/main/model.onnx"

    assert resolve_download_urls(hf_url, "official") == [hf_url]
    assert resolve_download_urls(hf_url, "hf_mirror") == [mirror_url]
    assert resolve_download_urls(hf_url, "auto") == [hf_url, mirror_url]
    assert resolve_download_urls(hf_url, "auto", env_mirror_host="hf-mirror.com") == [
        mirror_url,
        hf_url,
    ]
    assert resolve_download_urls(hf_url, "auto", env_mirror_host="https://hf-mirror.com") == [
        mirror_url,
        hf_url,
    ]

    with pytest.raises(ModelSecurityError):
        resolve_download_urls(hf_url, "auto", env_mirror_host="evil.example.com")

    payload = b"ONNX-PHASE1-MIRROR-FALLBACK-WEIGHTS" * 64
    digest = hashlib.sha256(payload).hexdigest()
    spec = ModelSpec(
        id="phase1-test-matte",
        name="Phase1 Test Matte",
        slot="matte",
        tier="lite",
        recommended_tiers=["lite"],
        min_vram_gb=0.0,
        est_vram_mb=128,
        size_mb=1.0,
        size_bytes=len(payload),
        license="MIT",
        commercial_ok=True,
        sha256=digest,
        url=hf_url,
        filename="model.onnx",
        input_size=256,
        precision="fp16",
    )
    catalog = ModelCatalog(version=1, models=[spec])
    requested_urls: list[str] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if url == hf_url:
            return httpx.Response(502, request=request)
        if url == mirror_url:
            return httpx.Response(
                200,
                content=payload,
                headers={"content-length": str(len(payload))},
                request=request,
            )
        return httpx.Response(404, request=request)

    transport = httpx.MockTransport(_mock_handler)
    profiler = HardwareProfiler(
        ram_probe=lambda: (16384, 12000),
        ort_probe=lambda: (False, None, []),
        gpu_probe=lambda _r, _p: GPUDeviceInfo(
            name="CPU",
            vendor="cpu",
            vram_total_mb=0,
            vram_free_mb=0,
            discrete=False,
            fp16_supported=False,
            backend="cpu",
        ),
    )
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        catalog=catalog,
        profiler=profiler,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport, follow_redirects=True),
    )

    progress = await mgr.download_model(spec.id)
    assert progress.status == "completed"
    assert progress.verified_sha256 == digest
    assert requested_urls == [hf_url, mirror_url]
    assert mgr.is_installed(spec.id)

    # Also verify transport timeout fallback from huggingface.co to hf-mirror.com.
    requested_urls.clear()

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if url == hf_url:
            raise httpx.ConnectTimeout("simulated timeout", request=request)
        if url == mirror_url:
            return httpx.Response(
                200,
                content=payload,
                headers={"content-length": str(len(payload))},
                request=request,
            )
        return httpx.Response(404, request=request)

    timeout_transport = httpx.MockTransport(_timeout_handler)
    mgr_timeout = ModelManager(
        models_dir=tmp_path / "models_timeout",
        cache_dir=tmp_path / "cache_timeout",
        catalog=catalog,
        profiler=profiler,
        http_client_factory=lambda: httpx.AsyncClient(transport=timeout_transport, follow_redirects=True),
    )
    progress_timeout = await mgr_timeout.download_model(spec.id)
    assert progress_timeout.status == "completed"
    assert requested_urls == [hf_url, mirror_url]

    # Verify API persistence via POST /api/system/acceleration.
    monkeypatch.setenv("PORTRAIT_CRAFT_MODELS_DIR", str(tmp_path / "api_models"))
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path],
        local_compute=LocalComputeProvider(
            face_analyzer=_DeterministicPortraitAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        ),
        asset_dir=tmp_path / "luts",
        review_dir=tmp_path / "reviews",
        project_dir=tmp_path / "projects",
        jobs_db=tmp_path / "jobs.sqlite3",
    )
    with TestClient(create_app(container), client=("127.0.0.1", 50000)) as client:
        resp = client.post("/api/system/acceleration", json={"download_mirror": "hf_mirror"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["runtime_config"]["download_mirror"] == "hf_mirror"

    persisted = json.loads((tmp_path / "api_models" / "ai_runtime_config.json").read_text(encoding="utf-8"))
    assert persisted["download_mirror"] == "hf_mirror"


async def test_model_manager_parallel_range_download_resume_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import re

    monkeypatch.delenv("PORTRAIT_CRAFT_HF_MIRROR", raising=False)
    hf_url = "https://huggingface.co/org/repo/resolve/main/large_model.onnx"
    mirror_url = "https://hf-mirror.com/org/repo/resolve/main/large_model.onnx"
    payload = bytes((i * 31 + 17) % 251 for i in range(64 * 1024))
    digest = hashlib.sha256(payload).hexdigest()

    spec = ModelSpec(
        id="phase1-parallel-model",
        name="Phase1 Parallel Model",
        slot="relight",
        tier="pro_max",
        recommended_tiers=["pro_max"],
        min_vram_gb=4.0,
        est_vram_mb=1200,
        size_mb=0.06,
        size_bytes=len(payload),
        license="BSD-2-Clause",
        commercial_ok=True,
        sha256=digest,
        url=hf_url,
        filename="large_model.onnx",
        input_size=518,
        precision="fp16",
    )
    catalog = ModelCatalog(version=1, models=[spec])
    profiler = HardwareProfiler(
        ram_probe=lambda: (16384, 12000),
        ort_probe=lambda: (False, None, []),
        gpu_probe=lambda _r, _p: GPUDeviceInfo(
            name="CPU",
            vendor="cpu",
            vram_total_mb=0,
            vram_free_mb=0,
            discrete=False,
            fp16_supported=False,
            backend="cpu",
        ),
    )

    range_headers: list[str] = []
    range_re = re.compile(r"^bytes=(\d+)-(\d*)$")

    def _range_handler(request: httpx.Request) -> httpx.Response:
        hdr = request.headers.get("range")
        if hdr:
            range_headers.append(hdr)
            m = range_re.match(hdr)
            assert m is not None
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else len(payload) - 1
            chunk = payload[start : end + 1]
            return httpx.Response(
                206,
                content=chunk,
                headers={
                    "content-range": f"bytes {start}-{end}/{len(payload)}",
                    "content-length": str(len(chunk)),
                },
                request=request,
            )
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
            request=request,
        )

    # 1) Fresh multi-connection parallel download splits file into 4 ranges and verifies SHA-256.
    mgr = ModelManager(
        models_dir=tmp_path / "models_parallel",
        cache_dir=tmp_path / "cache_parallel",
        catalog=catalog,
        profiler=profiler,
        http_client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_range_handler),
            follow_redirects=True,
        ),
    )
    mgr._parallel_min_bytes = 16 * 1024
    mgr._parallel_min_segment_bytes = 8 * 1024
    mgr._parallel_connections_default = 4

    prog = await mgr.download_model(spec.id)
    assert prog.status == "completed"
    assert prog.verified_sha256 == digest
    assert range_headers[0] == "bytes=0-0"
    assert len(range_headers) == 5  # 1 probe + 4 parallel segments
    target_path = mgr.resolve_model_path(spec)
    assert target_path.read_bytes() == payload
    assert not target_path.with_suffix(".onnx.part").exists()
    assert not target_path.with_suffix(".onnx.part.meta").exists()

    # 2) Legacy contiguous `.part` file upgrades cleanly into parallel ranged resume for remaining half.
    range_headers.clear()
    mgr_resume = ModelManager(
        models_dir=tmp_path / "models_resume",
        cache_dir=tmp_path / "cache_resume",
        catalog=catalog,
        profiler=profiler,
        http_client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_range_handler),
            follow_redirects=True,
        ),
    )
    mgr_resume._parallel_min_bytes = 16 * 1024
    mgr_resume._parallel_min_segment_bytes = 8 * 1024
    mgr_resume._parallel_connections_default = 4

    resume_target = mgr_resume.resolve_model_path(spec)
    resume_target.parent.mkdir(parents=True, exist_ok=True)
    half = len(payload) // 2
    resume_target.with_suffix(".onnx.part").write_bytes(payload[:half])

    prog_resume = await mgr_resume.download_model(spec.id)
    assert prog_resume.status == "completed"
    assert resume_target.read_bytes() == payload
    # Only the probe and segments starting at or after `half` should be requested.
    seg_ranges = range_headers[1:]
    assert len(seg_ranges) == 4
    for rh in seg_ranges:
        m = range_re.match(rh)
        assert m is not None and int(m.group(1)) >= half

    # 3) Server ignoring Range (returns 200 on probe) finishes cleanly in a single request.
    no_range_calls = 0

    def _no_range_handler(request: httpx.Request) -> httpx.Response:
        nonlocal no_range_calls
        no_range_calls += 1
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
            request=request,
        )

    mgr_no_range = ModelManager(
        models_dir=tmp_path / "models_no_range",
        cache_dir=tmp_path / "cache_no_range",
        catalog=catalog,
        profiler=profiler,
        http_client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_no_range_handler),
            follow_redirects=True,
        ),
    )
    mgr_no_range._parallel_min_bytes = 16 * 1024
    prog_no_range = await mgr_no_range.download_model(spec.id)
    assert prog_no_range.status == "completed"
    assert no_range_calls == 1

    # 4) Slow stream on huggingface.co auto-switches to hf-mirror.com and remembers mirror affinity.
    class _SlowByteStream(httpx.AsyncByteStream):
        def __init__(self, data: bytes, delay: float) -> None:
            self._data = data
            self._delay = delay

        async def __aiter__(self):
            step = 1024
            for pos in range(0, len(self._data), step):
                await asyncio.sleep(self._delay)
                yield self._data[pos : pos + step]

    spec2_url = "https://huggingface.co/org/repo/resolve/main/second_model.onnx"
    spec2_mirror = "https://hf-mirror.com/org/repo/resolve/main/second_model.onnx"
    spec2 = spec.model_copy(update={"id": "phase1-second-model", "url": spec2_url, "filename": "second.onnx"})
    catalog_two = ModelCatalog(version=1, models=[spec, spec2])
    slow_hosts_seen: list[str] = []

    def _slow_hf_handler(request: httpx.Request) -> httpx.Response:
        host = (request.url.host or "").lower()
        slow_hosts_seen.append(host)
        hdr = request.headers.get("range")
        if hdr == "bytes=0-0":
            return httpx.Response(
                206,
                content=payload[:1],
                headers={"content-range": f"bytes 0-0/{len(payload)}", "content-length": "1"},
                request=request,
            )
        assert hdr is not None
        m = range_re.match(hdr)
        assert m is not None
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else len(payload) - 1
        chunk = payload[start : end + 1]
        if host == "huggingface.co":
            return httpx.Response(
                206,
                stream=_SlowByteStream(chunk, delay=0.03),
                headers={
                    "content-range": f"bytes {start}-{end}/{len(payload)}",
                    "content-length": str(len(chunk)),
                },
                request=request,
            )
        return httpx.Response(
            206,
            content=chunk,
            headers={
                "content-range": f"bytes {start}-{end}/{len(payload)}",
                "content-length": str(len(chunk)),
            },
            request=request,
        )

    mgr_slow = ModelManager(
        models_dir=tmp_path / "models_slow",
        cache_dir=tmp_path / "cache_slow",
        catalog=catalog_two,
        profiler=profiler,
        http_client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_slow_hf_handler),
            follow_redirects=True,
        ),
    )
    mgr_slow._parallel_min_bytes = 16 * 1024
    mgr_slow._parallel_min_segment_bytes = 8 * 1024
    mgr_slow._parallel_connections_default = 2
    mgr_slow._slow_switch_grace_seconds = 0.04
    mgr_slow._slow_switch_min_bps = 10 * 1024 * 1024  # force slow failover during test

    prog_slow = await mgr_slow.download_model(spec.id)
    assert prog_slow.status == "completed"
    assert "huggingface.co" in slow_hosts_seen
    assert "hf-mirror.com" in slow_hosts_seen
    assert mgr_slow._preferred_auto_host == "hf-mirror.com"

    # Subsequent download in the same session should go directly to hf-mirror.com first.
    slow_hosts_seen.clear()
    prog_second = await mgr_slow.download_model(spec2.id)
    assert prog_second.status == "completed"
    assert slow_hosts_seen and all(h == "hf-mirror.com" for h in slow_hosts_seen)
    assert spec2_mirror.startswith("https://hf-mirror.com/")

    # 5) Live mid-download mirror switch immediately re-routes to hf-mirror.com and preserves progress.
    switch_hosts: list[str] = []
    switched_once = False

    def _live_switch_handler(request: httpx.Request) -> httpx.Response:
        nonlocal switched_once
        host = (request.url.host or "").lower()
        switch_hosts.append(host)
        hdr = request.headers.get("range")
        if hdr == "bytes=0-0":
            return httpx.Response(
                206,
                content=payload[:1],
                headers={"content-range": f"bytes 0-0/{len(payload)}", "content-length": "1"},
                request=request,
            )
        assert hdr is not None
        m = range_re.match(hdr)
        assert m is not None
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else len(payload) - 1
        chunk = payload[start : end + 1]
        if host == "huggingface.co":
            class _SwitchTriggerStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    nonlocal switched_once
                    yield chunk[:2048]
                    if not switched_once:
                        switched_once = True
                        mgr_switch.set_runtime_config(download_mirror="hf_mirror")
                    yield chunk[2048:]

            return httpx.Response(
                206,
                stream=_SwitchTriggerStream(),
                headers={
                    "content-range": f"bytes {start}-{end}/{len(payload)}",
                    "content-length": str(len(chunk)),
                },
                request=request,
            )
        return httpx.Response(
            206,
            content=chunk,
            headers={
                "content-range": f"bytes {start}-{end}/{len(payload)}",
                "content-length": str(len(chunk)),
            },
            request=request,
        )

    mgr_switch = ModelManager(
        models_dir=tmp_path / "models_switch",
        cache_dir=tmp_path / "cache_switch",
        catalog=catalog,
        profiler=profiler,
        http_client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_live_switch_handler),
            follow_redirects=True,
        ),
    )
    mgr_switch._parallel_min_bytes = 16 * 1024
    mgr_switch._parallel_min_segment_bytes = 8 * 1024
    mgr_switch._parallel_connections_default = 2

    prog_switch = await mgr_switch.download_model(spec.id)
    assert prog_switch.status == "completed"
    assert "huggingface.co" in switch_hosts
    assert "hf-mirror.com" in switch_hosts
    assert mgr_switch.resolve_model_path(spec).read_bytes() == payload

    # 6) Redirect SSRF protection applies to parallel ranged segments as well.
    def _ssrf_seg_handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("range") == "bytes=0-0":
            return httpx.Response(
                206,
                content=payload[:1],
                headers={"content-range": f"bytes 0-0/{len(payload)}", "content-length": "1"},
                request=request,
            )
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"Location": "https://127.0.0.1/steal.onnx"}, request=request)
        return httpx.Response(206, content=payload[:1024], request=request)

    mgr_ssrf = ModelManager(
        models_dir=tmp_path / "models_ssrf",
        cache_dir=tmp_path / "cache_ssrf",
        catalog=catalog,
        profiler=profiler,
        http_client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_ssrf_seg_handler),
            follow_redirects=True,
        ),
    )
    mgr_ssrf._parallel_min_bytes = 16 * 1024
    mgr_ssrf._parallel_min_segment_bytes = 8 * 1024
    with pytest.raises(ModelSecurityError, match="redirect blocked"):
        await mgr_ssrf.download_model(spec.id)
    assert mirror_url.startswith("https://hf-mirror.com/")


# ---------------------------------------------------------------------------
# 4. Legacy Facade Compatibility
# ---------------------------------------------------------------------------


def test_modular_split_preserves_legacy_imports() -> None:
    from portrait_craft.core import inspect as photo_inspect
    from portrait_craft.core import pipeline, preview_cache, proofs
    from portrait_craft.culling import ai_cull
    from portrait_craft.culling import models as culling_models
    from portrait_craft.culling import scoring as culling_scoring
    from portrait_craft.culling import service as culling_service
    from portrait_craft.retouch import skin_guards, skin_sculpt

    assert pipeline.PreviewRender is preview_cache.PreviewRender
    assert pipeline._geometry_is_active is preview_cache._geometry_is_active
    assert pipeline._geometry_signature is preview_cache._geometry_signature
    assert pipeline._resolve_framed_roi is preview_cache._resolve_framed_roi
    assert pipeline._roi_halo_pixels is preview_cache._roi_halo_pixels
    assert pipeline.build_stage1_retouch_signature is preview_cache.build_stage1_retouch_signature
    assert pipeline.build_before_after_proof is proofs.build_before_after_proof
    assert pipeline.build_facial_detail_proof is proofs.build_facial_detail_proof
    assert pipeline.inspect_directory is photo_inspect.inspect_directory
    assert pipeline.inspect_paths is photo_inspect.inspect_paths

    assert ai_cull.BurstGroup is culling_models.BurstGroup
    assert ai_cull.CullAnalyzeReport is culling_models.CullAnalyzeReport
    assert ai_cull.PhotoCullAnalysis is culling_models.PhotoCullAnalysis
    assert ai_cull.SmartCullService is culling_service.SmartCullService
    assert ai_cull.analyze_photo_array is culling_scoring.analyze_photo_array

    assert skin_sculpt.build_accessory_guards is skin_guards.build_accessory_guards
    assert skin_sculpt.face_axes is skin_guards.face_axes
