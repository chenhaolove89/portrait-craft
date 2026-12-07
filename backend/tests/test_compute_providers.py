"""Tests for LocalComputeProvider, CloudComputeProvider, and HybridComputeProvider routing."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from portrait_craft.compute.base import ComputeRegistry
from portrait_craft.compute.cloud_provider import (
    CloudComputeProvider,
    CloudProviderNotConfiguredError,
)
from portrait_craft.compute.local_provider import LocalComputeProvider, LocalModelHooks
from portrait_craft.core.models import ComputeMode, FaceDetectionSummary
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer


class _SyntheticFaceAnalyzer(FaceAnalyzer):
    name = "synthetic-face-analyzer"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[25:95, 30:90] = 255
        landmarks = np.tile(np.array([60.0, 60.0], dtype=np.float32), (468, 1))
        return [AnalyzedFace(landmarks=landmarks, skin_mask=mask, bounds=(30, 25, 90, 95))]


def _make_portrait_image(path: Path | None = None) -> Image.Image:
    img = Image.new("RGB", (120, 120), (35, 45, 60))
    # Draw synthetic warm skin-toned center oval/box for skin detection smoke test
    for y in range(25, 95):
        for x in range(30, 90):
            img.putpixel((x, y), (212, 160, 130))
    if path is not None:
        img.save(path, format="PNG")
    return img


def _image_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def test_local_compute_provider_mvp_pipeline(tmp_path: Path) -> None:
    sample_path = tmp_path / "portrait.png"
    img = _make_portrait_image(sample_path)
    provider = LocalComputeProvider(
        model_hooks=LocalModelHooks(models_dir=tmp_path / "models"),
        face_analyzer=_SyntheticFaceAnalyzer(),
        body_analyzer=StaticBodyAnalyzer(),
    )

    health = await provider.healthcheck()
    assert health["status"] == "ready"
    assert health["ml_hooks"]["face_landmarks"] is False

    faces = await provider.inspect_faces(sample_path)
    assert faces.faces_detected == 1
    assert faces.provider == "local"
    assert len(faces.subject_regions) == 1

    preset = get_preset("natural_family")
    retouched, layers = await provider.retouch_portrait(img, preset, faces)
    assert retouched.size == img.size
    assert len(layers) >= 4
    assert any(layer.kind == "base" for layer in layers)

    graded = await provider.color_grade(retouched, get_preset("backlit_warm"))
    assert graded.size == img.size


async def test_cloud_compute_provider_requires_config() -> None:
    unconfigured = CloudComputeProvider(base_url="", token="")
    health = await unconfigured.healthcheck()
    assert health["configured"] is False
    assert health["status"] == "unconfigured"

    with pytest.raises(CloudProviderNotConfiguredError):
        await unconfigured.color_grade(_make_portrait_image(), get_preset("natural_family"))


async def test_cloud_compute_provider_http_contract_and_retry(tmp_path: Path) -> None:
    sample_path = tmp_path / "portrait.png"
    img = _make_portrait_image(sample_path)
    expected_b64 = _image_to_b64(img)
    calls: list[tuple[str, str, str | None]] = []
    retouch_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal retouch_attempts
        calls.append((request.method, request.url.path, request.headers.get("authorization")))
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/v1/inspect-faces":
            return httpx.Response(
                200,
                json={
                    "faces_detected": 1,
                    "subject_regions": [{"x": 10, "y": 10, "width": 50, "height": 60}],
                    "notes": "remote mediapipe",
                },
            )
        if request.url.path == "/v1/retouch":
            retouch_attempts += 1
            if retouch_attempts == 1:
                return httpx.Response(503, json={"detail": "warm up"})
            return httpx.Response(
                200,
                json={
                    "image_b64": expected_b64,
                    "layers": [
                        {
                            "name": "Remote Skin Cleanup",
                            "kind": "retouch_skin",
                            "blend_mode": "Normal",
                            "opacity": 0.85,
                        }
                    ],
                },
            )
        if request.url.path == "/v1/color-grade":
            body = json.loads(request.content.decode("utf-8"))
            assert body["preset"]["name"] == "natural_family"
            return httpx.Response(200, json={"image_b64": expected_b64})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        cloud = CloudComputeProvider(
            base_url="https://cloud.example.test",
            token="test-secret-token",
            retry_backoff_seconds=0.01,
            client=client,
        )
        local = LocalComputeProvider(
            face_analyzer=_SyntheticFaceAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        )
        registry = ComputeRegistry(local_provider=local, cloud_provider=cloud)

        health = await registry.get(ComputeMode.CLOUD).healthcheck()
        assert health["status"] == "healthy"

        faces = await registry.get(ComputeMode.CLOUD).inspect_faces(sample_path)
        assert faces.provider == "cloud"
        assert faces.faces_detected == 1

        preset = get_preset("natural_family")
        retouched, layers = await registry.get(ComputeMode.CLOUD).retouch_portrait(
            img,
            preset,
            FaceDetectionSummary(faces_detected=1),
        )
        assert retouched.size == img.size
        assert layers[0].name == "Remote Skin Cleanup"
        assert retouch_attempts == 2

        # Hybrid routes face inspection locally and retouch/grade to cloud when configured.
        hybrid = registry.get(ComputeMode.HYBRID)
        hybrid_faces = await hybrid.inspect_faces(sample_path)
        assert hybrid_faces.provider == "hybrid:local"
        graded = await hybrid.color_grade(retouched, preset)
        assert graded.size == img.size

    assert all(auth == "Bearer test-secret-token" for _, _, auth in calls)
