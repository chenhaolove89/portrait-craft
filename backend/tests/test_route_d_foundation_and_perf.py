"""Route D tests: foundation model auto-installer, disk LRU thumbnail cache, RAW fast-path & concurrent batch jobs."""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.adapters.rawpy_decoder import RawpyAdapter
from portrait_craft.api.app import create_app
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.delivery import verify_manifest
from portrait_craft.core.jobs import JobManager
from portrait_craft.core.models import (
    BatchRequest,
    ComputeMode,
    DeliveryItem,
    DeliveryRequest,
    ExportRecipe,
    FilenameTemplate,
)
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset
from portrait_craft.core.thumbnail_cache import DiskThumbnailCache
from portrait_craft.retouch.clothing import MediaPipeClothingSegmenter
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.foundation_models import (
    FoundationModelSpec,
    get_foundation_models_status,
    install_foundation_models,
    resolve_foundation_model_path,
)
from portrait_craft.retouch.pose import MediaPipeBodyAnalyzer, StaticBodyAnalyzer
from portrait_craft.runtime import create_container


class _NoFaces(FaceAnalyzer):
    name = "route-d-no-faces"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return []


def _light_provider() -> LocalComputeProvider:
    return LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer())


def _write_test_jpeg(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (120, 90)) -> None:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)


async def test_foundation_models_explicit_override_and_dynamic_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "user_models"
    monkeypatch.setenv("PORTRAIT_CRAFT_MODELS_DIR", str(models_dir))

    # 1) Explicit path must never silently fall back to user/repo directories.
    explicit_missing = tmp_path / "explicit_missing.task"
    assert resolve_foundation_model_path("pose_landmarker_full.task", explicit_path=explicit_missing) == explicit_missing
    assert MediaPipeBodyAnalyzer(model_path=explicit_missing).model_path == explicit_missing
    assert not MediaPipeClothingSegmenter(model_path=explicit_missing).available

    # 2) Mock upstream download with SHA-256 verification and live dynamic discovery.
    pose_bytes = b"synthetic-mediapipe-pose-model-payload"
    seg_bytes = b"synthetic-mediapipe-selfie-multiclass-payload"
    pose_sha = hashlib.sha256(pose_bytes).hexdigest()
    seg_sha = hashlib.sha256(seg_bytes).hexdigest()

    specs = (
        FoundationModelSpec(
            id="mediapipe-pose-full",
            filename="pose_landmarker_full.task",
            name="Test Pose",
            url="https://storage.googleapis.com/mediapipe-models/test/pose_landmarker_full.task",
            sha256=pose_sha,
            size_bytes=len(pose_bytes),
            enables="body",
        ),
        FoundationModelSpec(
            id="mediapipe-selfie-multiclass",
            filename="selfie_multiclass_256x256.tflite",
            name="Test Multiclass",
            url="https://storage.googleapis.com/mediapipe-models/test/selfie_multiclass_256x256.tflite",
            sha256=seg_sha,
            size_bytes=len(seg_bytes),
            enables="clothing",
        ),
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("pose_landmarker_full.task"):
            return httpx.Response(200, content=pose_bytes)
        if request.url.path.endswith("selfie_multiclass_256x256.tflite"):
            return httpx.Response(200, content=seg_bytes)
        return httpx.Response(404)

    body_analyzer = MediaPipeBodyAnalyzer()
    clothing_seg = MediaPipeClothingSegmenter()

    result = await install_foundation_models(
        target_dir=models_dir,
        transport=httpx.MockTransport(_handler),
        specs=specs,
    )
    assert result["all_installed"] is True
    assert [entry["status"] for entry in result["results"]] == ["downloaded", "downloaded"]
    # Dynamic properties must immediately discover downloaded assets in PORTRAIT_CRAFT_MODELS_DIR.
    assert body_analyzer.model_path == (models_dir / "pose_landmarker_full.task").resolve()
    assert body_analyzer.model_path.is_file()
    assert clothing_seg.model_path == (models_dir / "selfie_multiclass_256x256.tflite").resolve()
    assert clothing_seg.available is True

    # Re-running without force skips already-verified files.
    second = await install_foundation_models(
        target_dir=models_dir,
        transport=httpx.MockTransport(_handler),
        specs=specs,
    )
    assert [entry["status"] for entry in second["results"]] == ["already_installed", "already_installed"]


async def test_foundation_models_rejects_sha256_mismatch_and_untrusted_host(tmp_path: Path) -> None:
    target = tmp_path / "models_bad"
    bad_spec = (
        FoundationModelSpec(
            id="bad-sha",
            filename="pose_landmarker_full.task",
            name="Tampered",
            url="https://storage.googleapis.com/mediapipe-models/test/pose.task",
            sha256="0" * 64,
            size_bytes=16,
            enables="body",
        ),
    )
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=b"corrupted-data"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        await install_foundation_models(target_dir=target, transport=transport, specs=bad_spec)
    assert not (target / "pose_landmarker_full.task").exists()
    assert not (target / ".pose_landmarker_full.task.part").exists()

    untrusted_spec = (
        FoundationModelSpec(
            id="bad-host",
            filename="pose_landmarker_full.task",
            name="Untrusted",
            url="https://evil.example.com/pose.task",
            sha256="0" * 64,
            size_bytes=16,
            enables="body",
        ),
    )
    with pytest.raises(ValueError, match="Blocked unapproved foundation model host"):
        await install_foundation_models(target_dir=target, transport=transport, specs=untrusted_spec)


def test_foundation_models_api_status_endpoint(tmp_path: Path) -> None:
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path / "out"],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=_light_provider(),
    )
    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        res = client.get("/api/models/foundation")
        assert res.status_code == 200
        payload = res.json()
        assert "all_installed" in payload
        assert "models" in payload
        filenames = {m["filename"] for m in payload["models"]}
        assert filenames == {
            "pose_landmarker_full.task",
            "selfie_multiclass_256x256.tflite",
            "face_landmarker.task",
            "hand_landmarker.task",
            "hair_segmenter.tflite",
        }
        direct = get_foundation_models_status()
        assert direct["total_size_bytes"] == payload["total_size_bytes"]


def test_disk_thumbnail_cache_hit_invalidation_and_lru_eviction(tmp_path: Path) -> None:
    cache_dir = tmp_path / "thumb_cache"
    src = tmp_path / "portrait.jpg"
    _write_test_jpeg(src, (180, 120, 90), size=(64, 48))
    stat = src.stat()

    cache_a = DiskThumbnailCache(cache_dir=cache_dir, max_entries=16, max_cached_edge=1200)
    thumb = Image.new("RGB", (64, 48), (180, 120, 90))
    cache_a.put(src, stat.st_mtime_ns, stat.st_size, 320, thumb)

    # New cache instance pointing at same directory must hit persisted JPEG.
    cache_b = DiskThumbnailCache(cache_dir=cache_dir, max_entries=16, max_cached_edge=1200)
    hit = cache_b.get(src, stat.st_mtime_ns, stat.st_size, 320)
    assert hit is not None
    assert hit.size == (64, 48)

    # Changed mtime invalidates cache entry.
    assert cache_b.get(src, stat.st_mtime_ns + 1, stat.st_size, 320) is None
    # Requests above max_cached_edge bypass cache.
    assert cache_b.get(src, stat.st_mtime_ns, stat.st_size, 1800) is None

    # Exceeding max_entries triggers LRU eviction.
    evict_dir = tmp_path / "thumb_evict"
    small_cache = DiskThumbnailCache(cache_dir=evict_dir, max_entries=16, max_cached_edge=1200)
    for idx in range(22):
        fake_src = tmp_path / f"img_{idx:02d}.jpg"
        small_cache.put(fake_src, 1000 + idx, 512, 240, thumb)
        # Space out mtimes slightly so LRU order is deterministic
        entry = small_cache._entry_path(fake_src, 1000 + idx, 512, 240)
        if entry.exists():
            os.utime(entry, (1_700_000_000 + idx, 1_700_000_000 + idx))
    remaining = list(evict_dir.glob("*.jpg"))
    assert len(remaining) <= 16


async def test_raw_in_memory_fast_path_skips_temp_tiff(tmp_path: Path) -> None:
    class _InMemoryRawpy(RawpyAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.decode_calls = 0

        def is_available(self) -> bool:
            return True

        def decode_to_working_srgb(self, raw_path: Path, *, half_size: bool = False) -> WorkingImage:
            del raw_path, half_size
            self.decode_calls += 1
            arr = np.full((64, 80, 3), 0.55, dtype=np.float32)
            return WorkingImage(arr)

        async def develop_to_tiff(self, raw_path: Path, output_tiff_path: Path, **kwargs: object) -> Path:
            raise AssertionError("RAW in-memory fast-path must not write temporary TIFF files")

    raw_src = tmp_path / "studio.arw"
    raw_src.write_bytes(b"synthetic-raw-bytes")
    out_dir = tmp_path / "exports_out"
    fake_rawpy = _InMemoryRawpy()

    container = create_container(
        read_roots=[tmp_path],
        write_roots=[out_dir],
        darktable=DarktableAdapter(cli_path=tmp_path / "missing-darktable.exe"),
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing-photocraft.exe"),
        local_compute=_light_provider(),
    )
    container.pipeline.raw_decoder = fake_rawpy
    container.pipeline._disk_thumb_cache = DiskThumbnailCache(cache_dir=tmp_path / "thumbs")

    # 1) source_preview decodes RAW in memory without writing temp TIFF.
    preview = await container.pipeline.source_preview(raw_src, max_edge=640)
    assert preview.size == (80, 64)
    assert fake_rawpy.decode_calls == 1

    # 2) process_image decodes RAW directly into memory and leaves intermediate_tiff_path=None.
    preset = get_preset("natural_portrait").model_copy(
        update={"create_psd": False, "create_proof": False}
    )
    result = await container.pipeline.process_image(
        raw_src,
        out_dir,
        preset,
        ComputeMode.LOCAL,
    )
    assert result.status == "succeeded"
    assert result.intermediate_tiff_path is None
    assert result.output_export_path is not None and Path(result.output_export_path).is_file()
    assert fake_rawpy.decode_calls == 2
    # _work directory should contain zero temporary TIFF intermediates
    assert list((out_dir / "_work").glob("*.tif*")) == []


async def test_concurrent_batch_and_delivery_deterministic_names_and_fault_isolation(tmp_path: Path) -> None:
    src_dir = tmp_path / "batch_src"
    src_dir.mkdir()
    img1 = src_dir / "a_01.jpg"
    img2 = src_dir / "a_02.jpg"
    img3 = src_dir / "a_03.jpg"
    corrupt = src_dir / "a_04_corrupt.jpg"
    _write_test_jpeg(img1, (190, 150, 120))
    _write_test_jpeg(img2, (160, 140, 130))
    _write_test_jpeg(img3, (140, 170, 160))
    corrupt.write_bytes(b"not-a-valid-jpeg-stream")

    out_batch = tmp_path / "out_batch"
    out_delivery = tmp_path / "out_delivery"

    container = create_container(
        read_roots=[tmp_path],
        write_roots=[out_batch, out_delivery],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=_light_provider(),
    )
    jobs = JobManager(container.pipeline, container.path_guard, max_concurrency=3)

    # 1) Concurrent batch with 3 valid + 1 corrupt image and sequential filename template.
    req = BatchRequest(
        input_paths=[str(img1), str(img2), str(corrupt), str(img3)],
        output_dir=str(out_batch),
        preset="natural_portrait",
        compute_mode=ComputeMode.LOCAL,
        create_psd=False,
        create_proof=False,
        filename_template=FilenameTemplate(
            enabled=True,
            pattern="client_{seq:03}",
            seq_start=1,
        ),
    )
    submitted = await jobs.submit_batch(req)
    final_status = await jobs.wait_for_job(submitted.job_id)

    assert final_status.status == "partial_failed"
    assert final_status.succeeded_images == 3
    assert final_status.failed_images == 1
    by_source = {Path(item.source_path).name: item for item in final_status.results}
    assert by_source["a_01.jpg"].status == "succeeded"
    assert by_source["a_02.jpg"].status == "succeeded"
    assert by_source["a_03.jpg"].status == "succeeded"
    assert by_source["a_04_corrupt.jpg"].status == "failed"

    # Deterministic pre-assigned sequence stems regardless of concurrent finish order.
    assert Path(by_source["a_01.jpg"].output_export_path or "").stem == "client_001"
    assert Path(by_source["a_02.jpg"].output_export_path or "").stem == "client_002"
    assert Path(by_source["a_03.jpg"].output_export_path or "").stem == "client_004"

    # 2) Concurrent delivery pipeline produces valid SHA-256 manifest without race corruption.
    delivery_req = DeliveryRequest(
        output_dir=str(out_delivery),
        compute_mode=ComputeMode.LOCAL,
        items=[
            DeliveryItem(
                input_path=str(p),
                recipe=ExportRecipe(
                    preset="natural_portrait",
                    export_format="jpg",
                    export_quality=90,
                    create_psd=False,
                    create_proof=False,
                ),
                rating=5,
                flag="keep",
            )
            for p in (img1, img2, img3)
        ],
    )
    deliv_submitted = await jobs.submit_delivery(delivery_req)
    deliv_final = await jobs.wait_for_job(deliv_submitted.job_id)
    assert deliv_final.status == "completed"
    assert deliv_final.succeeded_images == 3
    assert deliv_final.failed_images == 0

    manifest_path = Path(deliv_final.delivery_manifest_path or (out_delivery / "manifest.json"))
    assert manifest_path.is_file()
    verification = await verify_manifest(manifest_path, container.path_guard)
    assert verification.valid is True
    assert verification.checked_files == 3
    await asyncio.sleep(0)
