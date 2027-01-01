"""Tests for physical studio/flash relighting optics and optional BYO Cloud GPU worker/API."""

from __future__ import annotations

import secrets
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.api.app import create_app
from portrait_craft.api.cloud_worker import create_cloud_worker_app
from portrait_craft.compute.cloud_provider import (
    CloudComputeProvider,
    CloudEndpointValidationError,
    validate_cloud_endpoint_url,
)
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.edit_settings import RelightSettings, VirtualLightSource
from portrait_craft.core.models import FaceDetectionSummary
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.retouch.relight import (
    apply_low_frequency_relight,
    fuse_normals_with_depth,
    measure_high_freq_preservation,
)
from portrait_craft.runtime import create_container


def _make_portrait_with_depth(size: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261210)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xn = (xx - size * 0.5) / (size * 0.26)
    yn = (yy - size * 0.50) / (size * 0.30)
    r2 = xn * xn + yn * yn
    inside = r2 < 1.0

    bg = np.full((size, size, 3), (0.38, 0.42, 0.48), dtype=np.float32)
    nz = np.sqrt(np.maximum(0.06, 1.0 - np.clip(r2, 0.0, 0.94)))
    skin_base = np.stack([0.64 + 0.12 * nz, 0.49 + 0.10 * nz, 0.41 + 0.08 * nz], axis=-1)
    pores = rng.normal(0.0, 0.022, size=(size, size, 1)).astype(np.float32)
    subject_rgb = np.clip(skin_base + pores, 0.04, 0.96)
    matte = np.clip(1.0 - np.maximum(0.0, (np.sqrt(r2) - 0.90) / 0.10), 0.0, 1.0).astype(np.float32)
    rgb = (bg * (1.0 - matte[..., None]) + subject_rgb * matte[..., None]).astype(np.float32)

    # 3D depth map: foreground subject near camera (~0.82), backdrop far (~0.18)
    depth = np.clip(0.18 + matte * (0.48 + 0.24 * nz), 0.0, 1.0).astype(np.float32)

    normals = np.zeros((size, size, 3), dtype=np.float32)
    normals[..., 0] = np.where(inside, xn * 0.85, 0.0)
    normals[..., 1] = np.where(inside, yn * 0.85, 0.0)
    normals[..., 2] = np.where(inside, nz, 1.0)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-5)
    return rgb, matte, depth, normals


def test_physical_flash_and_studio_presets_differentiate_optics_and_preserve_pores() -> None:
    rgb, matte, depth, normals = _make_portrait_with_depth(256)
    rgb_u8 = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Verify depth-guided normal fusion produces normalized vectors with relief detail
    fused_normals = fuse_normals_with_depth(normals, depth, smooth_sigma=3.0)
    lengths = np.linalg.norm(fused_normals, axis=-1)
    np.testing.assert_allclose(lengths, 1.0, atol=1e-4)

    outputs: dict[str, np.ndarray] = {}
    for preset_name in ("direct_flash", "softbox_key", "octabox_beauty", "rim_contour", "ring_fill"):
        settings = RelightSettings(preset=preset_name, strength=85.0)
        relit = apply_low_frequency_relight(
            rgb,
            settings,
            subject_matte=matte,
            depth_map=depth,
            surface_normals=normals,
        )
        assert relit.shape == rgb.shape and relit.dtype == np.float32
        assert np.all(np.isfinite(relit))
        relit_u8 = np.rint(np.clip(relit, 0.0, 1.0) * 255.0).astype(np.uint8)
        metrics = measure_high_freq_preservation(rgb_u8, relit_u8, mask=matte)
        assert metrics["hf_correlation"] >= 0.994, f"{preset_name} degraded pores: {metrics}"
        outputs[preset_name] = relit

    # Direct flash creates stronger subject-vs-background separation, darker flash-drag backdrop,
    # and higher 3D facial modeling contrast than even coaxial ring fill.
    fg = matte > 0.85
    bg = matte < 0.05
    flash_sep = float(outputs["direct_flash"][fg].mean() - outputs["direct_flash"][bg].mean())
    ring_sep = float(outputs["ring_fill"][fg].mean() - outputs["ring_fill"][bg].mean())
    assert flash_sep > ring_sep + 0.01
    assert float(outputs["direct_flash"][bg].mean()) < float(outputs["ring_fill"][bg].mean()) - 0.03
    assert float(outputs["direct_flash"][fg].mean(axis=-1).std()) > float(
        outputs["ring_fill"][fg].mean(axis=-1).std()
    )

    # Explicit ambient_dim darkens distant background cleanly (flash-drag effect)
    no_dim = apply_low_frequency_relight(
        rgb,
        RelightSettings(preset="softbox_key", strength=75.0, ambient_dim=0.0),
        subject_matte=matte,
        depth_map=depth,
        surface_normals=normals,
    )
    high_dim = apply_low_frequency_relight(
        rgb,
        RelightSettings(preset="softbox_key", strength=75.0, ambient_dim=70.0),
        subject_matte=matte,
        depth_map=depth,
        surface_normals=normals,
    )
    assert float(high_dim[bg].mean()) < float(no_dim[bg].mean()) - 0.03


def test_depth_raymarched_shadow_contrast_differs_between_direct_flash_and_ring_light() -> None:
    rgb, matte, depth, normals = _make_portrait_with_depth(256)
    # Place a steep foreground ridge at center (depth=0.95) casting shadow to the right under left key
    ridge_depth = depth.copy()
    ridge_depth[96:160, 118:132] = 0.96

    flash_side = apply_low_frequency_relight(
        rgb,
        RelightSettings(
            preset="custom",
            strength=90.0,
            shadow_contrast=85.0,
            key_light=VirtualLightSource(
                enabled=True,
                modifier="direct_flash",
                x=0.08,
                y=0.50,
                z=0.35,
                intensity=85.0,
                softness=10.0,
                specular=40.0,
            ),
            rim_light=VirtualLightSource(enabled=False, intensity=0.0),
        ),
        subject_matte=matte,
        depth_map=ridge_depth,
        surface_normals=normals,
    )
    ring_side = apply_low_frequency_relight(
        rgb,
        RelightSettings(
            preset="custom",
            strength=90.0,
            shadow_contrast=85.0,
            key_light=VirtualLightSource(
                enabled=True,
                modifier="ring_light",
                x=0.08,
                y=0.50,
                z=0.35,
                intensity=85.0,
                softness=90.0,
                specular=20.0,
            ),
            rim_light=VirtualLightSource(enabled=False, intensity=0.0),
        ),
        subject_matte=matte,
        depth_map=ridge_depth,
        surface_normals=normals,
    )
    # Pixels immediately to the right of the raised ridge are darker under hard direct flash than ring fill
    occluded_zone = (slice(108, 148), slice(134, 152))
    assert float(flash_side[occluded_zone].mean()) < float(ring_side[occluded_zone].mean()) - 0.02


@pytest.mark.parametrize(
    "valid_url",
    [
        "",
        "https://portrait-craft-gpu-abcd.a.run.app/",
        "https://gpu.myfamily.example:8443",
        "http://127.0.0.1:8443",
        "http://localhost:8080",
    ],
)
def test_cloud_endpoint_url_validation_accepts_safe_urls(valid_url: str) -> None:
    cleaned = validate_cloud_endpoint_url(valid_url)
    assert not cleaned.endswith("/")


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://169.254.169.254/computeMetadata/v1/",
        "https://metadata.google.internal",
        "http://gpu.example.com",
        "https://user:secret@gpu.example.com",
        "ftp://gpu.example.com",
        "https://gpu.example.com?token=leak",
        "http://0.0.0.0:8080",
    ],
)
def test_cloud_endpoint_url_validation_blocks_ssrf_and_plaintext_remote(unsafe_url: str) -> None:
    with pytest.raises(CloudEndpointValidationError):
        validate_cloud_endpoint_url(unsafe_url)


class _StubFaceAnalyzer(FaceAnalyzer):
    name = "stub-worker-analyzer"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[20:76, 20:76] = 255
        landmarks = np.tile(np.array([48.0, 48.0], dtype=np.float32), (468, 1))
        return [AnalyzedFace(landmarks=landmarks, skin_mask=mask, bounds=(20, 20, 76, 76))]


async def test_cloud_worker_server_auth_health_and_provider_roundtrip(tmp_path: Path) -> None:
    local = LocalComputeProvider(
        model_manager=ModelManager(models_dir=tmp_path / "worker-models", cache_dir=tmp_path / "worker-cache"),
        face_analyzer=_StubFaceAnalyzer(),
        body_analyzer=StaticBodyAnalyzer(),
    )
    worker_token = secrets.token_urlsafe(32)
    worker_app = create_cloud_worker_app(
        local_compute=local,
        worker_token=worker_token,
    )

    sample_path = tmp_path / "family.png"
    img = Image.new("RGB", (96, 96), (185, 140, 118))
    img.save(sample_path, format="PNG")

    transport = httpx.ASGITransport(app=worker_app)
    async with httpx.AsyncClient(transport=transport, base_url="https://gcp-l4.example.test") as client:
        # Unauthenticated & wrong-token probes fail closed with 401
        assert (await client.get("/v1/health")).status_code == 401
        assert (
            await client.get("/v1/health", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401

        cloud = CloudComputeProvider(
            base_url="https://gcp-l4.example.test",
            token=worker_token,
            client=client,
        )
        probe = await cloud.test_connection()
        assert probe["ok"] is True
        assert probe["status"] == "ready"
        assert probe["remote"]["worker"] == "portrait-craft-cloud-gpu"

        faces = await cloud.inspect_faces(sample_path)
        assert faces.faces_detected == 1
        assert faces.provider == "cloud"

        preset = get_preset("natural_family")
        retouched, layers = await cloud.retouch_portrait(img, preset, FaceDetectionSummary(faces_detected=1))
        assert retouched.size == img.size
        assert len(layers) >= 1

        graded = await cloud.color_grade(retouched, preset)
        assert graded.size == img.size


def test_api_system_cloud_compute_local_only_persistence_and_no_secret_echo(tmp_path: Path) -> None:
    local = LocalComputeProvider(
        model_manager=ModelManager(models_dir=tmp_path / "models", cache_dir=tmp_path / "cache"),
    )
    container = create_container(
        local_compute=local,
        asset_dir=tmp_path / "luts",
        review_dir=tmp_path / "reviews",
        project_dir=tmp_path / "projects",
        jobs_db=tmp_path / "jobs.sqlite3",
        collaboration_db=tmp_path / "collaboration.sqlite3",
    )
    app = create_app(container, require_admin_token=False)

    # Remote caller must be blocked (HTTP 403)
    with TestClient(app, base_url="http://127.0.0.1", client=("192.0.2.1", 41000)) as remote_client:
        assert remote_client.get("/api/system/cloud-compute").status_code == 403
        assert (
            remote_client.put(
                "/api/system/cloud-compute",
                json={"enabled": True, "base_url": "https://gpu.example.test"},
            ).status_code
            == 403
        )
        assert remote_client.post("/api/system/cloud-compute/test", json={}).status_code == 403

    # Local desktop caller sees disabled-by-default status, can configure, persists without echoing secret
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 41000)) as local_client:
        initial = local_client.get("/api/system/cloud-compute")
        assert initial.status_code == 200
        assert initial.json()["enabled"] is False
        assert initial.json()["configured"] is False
        assert initial.json()["has_token"] is False

        # SSRF metadata URL rejected with 422
        blocked = local_client.put(
            "/api/system/cloud-compute",
            json={"enabled": True, "base_url": "http://169.254.169.254"},
        )
        assert blocked.status_code == 422

        saved = local_client.put(
            "/api/system/cloud-compute",
            json={
                "enabled": True,
                "provider_kind": "gcp_cloud_run",
                "base_url": "https://portrait-craft-gpu-demo.a.run.app/",
                "token": "top-secret-bearer-token-value",
            },
        )
        assert saved.status_code == 200
        body = saved.json()
        assert body["enabled"] is True
        assert body["configured"] is True
        assert body["base_url"] == "https://portrait-craft-gpu-demo.a.run.app"
        assert body["has_token"] is True
        assert "top-secret-bearer-token-value" not in saved.text

        # Reloading CloudComputeProvider from disk restores persisted config
        reloaded = CloudComputeProvider(config_path=local.model_manager.models_dir / "cloud_compute_config.json")
        assert reloaded.is_configured is True
        assert reloaded.base_url == "https://portrait-craft-gpu-demo.a.run.app"
        assert reloaded.public_status()["has_token"] is True

        # Turning off restores 100% local mode while preserving draft URL
        disabled = local_client.put("/api/system/cloud-compute", json={"enabled": False})
        assert disabled.status_code == 200
        assert disabled.json()["enabled"] is False
        assert disabled.json()["configured"] is False
