"""Compatibility tests for mismatched container extensions (e.g., HEIC saved as .jpg)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import tifffile
from fastapi.testclient import TestClient
from PIL import Image, ImageCms

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.api.app import create_app
from portrait_craft.compute.cloud_provider import CloudComputeProvider
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.color import SRGB_ICC, detect_image_format, read_srgb
from portrait_craft.core.models import ComputeMode
from portrait_craft.core.precision import read_working_srgb
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


class _NoFaces(FaceAnalyzer):
    name = "compat-no-faces"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return []


def test_heic_disguised_as_jpg_decodes_and_converts_icc_to_srgb(tmp_path: Path) -> None:
    sample = tmp_path / "wechat_export.jpg"
    # Build a synthetic Display P3/custom RGB profile or valid sRGB profile to test ICC path.
    p3_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    img = Image.new("RGB", (120, 90), (205, 155, 130))
    img.save(sample, format="HEIF", icc_profile=p3_icc)

    assert sample.read_bytes()[4:8] == b"ftyp"
    assert detect_image_format(sample) == "HEIF"

    srgb = read_srgb(sample)
    assert srgb.size == (120, 90)
    assert srgb.mode == "RGB"

    working = read_working_srgb(sample)
    assert working.size == (120, 90)
    assert working.rgb.dtype == np.float32


def test_mismatched_extension_formats_and_corrupt_icc_fallback(tmp_path: Path) -> None:
    tiff_as_jpg = tmp_path / "misnamed_tiff.jpg"
    arr16 = np.full((32, 48, 3), 32768, dtype=np.uint16)
    tifffile.imwrite(tiff_as_jpg, arr16, photometric="rgb")
    assert detect_image_format(tiff_as_jpg) == "TIFF"
    working = read_working_srgb(tiff_as_jpg)
    assert working.size == (48, 32)
    assert float(working.rgb.mean()) > 0.49

    jpg_as_heic = tmp_path / "misnamed_jpeg.heic"
    Image.new("RGB", (64, 48), (120, 160, 200)).save(jpg_as_heic, format="JPEG")
    assert detect_image_format(jpg_as_heic) == "JPEG"
    assert read_srgb(jpg_as_heic).size == (64, 48)

    corrupt_icc_heic = tmp_path / "corrupt_icc.jpg"
    Image.new("RGB", (40, 30), (180, 130, 110)).save(
        corrupt_icc_heic,
        format="HEIF",
        icc_profile=b"not-a-valid-icc-profile",
    )
    recovered = read_srgb(corrupt_icc_heic)
    assert recovered.size == (40, 30)
    assert recovered.mode == "RGB"


async def test_pipeline_cloud_and_preview_handle_heic_with_jpg_extension(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    misnamed = in_dir / "wechat_photo.jpg"
    Image.new("RGB", (180, 120), (195, 148, 125)).save(misnamed, format="HEIF")

    container = create_container(
        read_roots=[in_dir],
        write_roots=[out_dir],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=LocalComputeProvider(
            face_analyzer=_NoFaces(),
            body_analyzer=StaticBodyAnalyzer(),
        ),
    )
    preset = get_preset("natural_family").model_copy(
        update={"create_psd": False, "create_proof": False}
    )
    result = await container.pipeline.process_image(misnamed, out_dir, preset, ComputeMode.LOCAL)
    assert result.status == "succeeded"
    assert Path(result.output_export_path).exists()

    app = create_app(container=container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.get("/files/preview", params={"path": str(misnamed)})
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"
        with Image.open(BytesIO(resp.content)) as preview:
            assert preview.format == "JPEG"
            assert preview.size == (180, 120)
            assert preview.info["icc_profile"] == SRGB_ICC

    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url)})
        return httpx.Response(200, json={"faces_detected": 0, "subject_regions": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cloud = CloudComputeProvider(
            base_url="https://cloud.example.test",
            token="tok",
            client=http_client,
        )
        summary = await cloud.inspect_faces(misnamed)
        assert summary.faces_detected == 0
        assert len(seen) == 1
