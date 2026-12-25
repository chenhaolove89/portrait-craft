"""Regression tests for Windows GPU FP16 NaN fallback and CORS cache headers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.ai_runtime.cache import AssetMapCache
from portrait_craft.ai_runtime.hardware import (
    GPUDeviceInfo,
    HardwareProfiler,
)
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.manifest import ModelCatalog, ModelSpec
from portrait_craft.ai_runtime.pool import ModelPool
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.api.app import create_app
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite
from portrait_craft.retouch.subject import MediaPipeSubjectMasker


class _FakeIO:
    def __init__(self, name: str, shape: list[int | str], type_str: str = "tensor(float16)") -> None:
        self.name = name
        self.shape = shape
        self.type = type_str


class _NanOnGpuSession:
    """Mock ONNX session that outputs NaN on CUDA/DirectML and valid values on CPU."""

    def __init__(self, model_path: Path, providers: list[str], kind: str, call_log: list[str]) -> None:
        self.model_path = model_path
        self.providers = list(providers)
        self.kind = kind
        self.call_log = call_log
        if kind == "matte":
            self._inputs = [_FakeIO("input_image", [1, 3, 128, 128], "tensor(float16)")]
        elif kind == "face_parsing":
            self._inputs = [_FakeIO("pixel_values", [1, 3, 128, 128], "tensor(float16)")]
        elif kind == "human_parsing":
            self._inputs = [_FakeIO("pixel_values", [1, 3, 128, 96], "tensor(float16)")]
        else:
            self._inputs = [_FakeIO("pixel_values", [1, 3, 128, 128], "tensor(float16)")]

    def get_inputs(self) -> list[_FakeIO]:
        return self._inputs

    def get_providers(self) -> list[str]:
        return self.providers

    def run(self, _output_names: None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        provider = self.providers[0] if self.providers else "CPUExecutionProvider"
        self.call_log.append(f"{self.kind}:{provider}")
        tensor = next(iter(feeds.values()))
        _, _, h, w = tensor.shape
        is_gpu = provider != "CPUExecutionProvider"

        if self.kind == "matte":
            if is_gpu:
                return [np.full((1, 1, h, w), np.nan, dtype=np.float32)]
            yy, xx = np.ogrid[:h, :w]
            dist = np.sqrt(((xx - w * 0.5) / (w * 0.25)) ** 2 + ((yy - h * 0.5) / (h * 0.35)) ** 2)
            logits = np.clip((1.0 - dist) * 6.0, -8.0, 8.0).astype(np.float32)
            return [logits[None, None, ...]]

        if self.kind == "face_parsing":
            if is_gpu:
                return [np.full((1, 19, h // 4, w // 4), np.nan, dtype=np.float32)]
            logits = np.full((1, 19, h // 4, w // 4), -4.0, dtype=np.float32)
            logits[0, 1, :, :] = 4.0
            return [logits]

        if self.kind == "human_parsing":
            if is_gpu:
                return [np.full((1, 28, h // 4, w // 4), np.nan, dtype=np.float32)]
            logits = np.full((1, 28, h // 4, w // 4), -5.0, dtype=np.float32)
            logits[0, 1, :, :] = 4.0
            return [logits]

        # scene_parsing (ADE20K 150-class)
        if is_gpu:
            return [np.full((1, 150, h // 4, w // 4), np.nan, dtype=np.float32)]
        logits = np.full((1, 150, h // 4, w // 4), -5.0, dtype=np.float32)
        logits[0, 2, :, :] = 4.0
        return [logits]


def _make_windows_cuda_profiler() -> HardwareProfiler:
    return HardwareProfiler(
        ram_probe=lambda: (32768, 24576),
        ort_probe=lambda: (True, "1.20.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _ram, _p: GPUDeviceInfo(
            vendor="nvidia",
            name="NVIDIA GeForce GTX 1660 Ti",
            backend="cuda",
            vram_total_mb=6144,
            vram_free_mb=5120,
        ),
    )


def _make_spec(model_id: str, slot: str, filename: str, sha256: str, size: int) -> ModelSpec:
    return ModelSpec(
        id=model_id,
        name=model_id,
        slot=slot,  # type: ignore[arg-type]
        tier="standard",
        recommended_tiers=("standard", "pro"),
        min_vram_gb=2.0,
        est_vram_mb=1200,
        size_mb=1.0,
        size_bytes=size,
        license="MIT",
        license_tier="commercial_safe",
        commercial_ok=True,
        url="https://huggingface.co/example/model.onnx",
        filename=filename,
        sha256=sha256,
        input_size=128,
        precision="fp16",
    )


def _build_suite(tmp_path: Path) -> tuple[HeavyAIVisionSuite, list[str], dict[str, ModelSpec]]:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    call_log: list[str] = []

    specs_info = [
        ("birefnet-lite-fp16", "matte", "birefnet_lite_fp16.onnx", "matte"),
        ("segformer-face-fp16", "face_parsing", "segformer_face_fp16.onnx", "face_parsing"),
        ("sapiens-seg-fp16", "human_parsing", "sapiens_seg_fp16.onnx", "human_parsing"),
        ("ade20k-scene-fp16", "scene_parsing", "ade20k_scene_fp16.onnx", "scene_parsing"),
    ]
    kind_by_file: dict[str, str] = {}
    specs: list[ModelSpec] = []
    specs_by_slot: dict[str, ModelSpec] = {}
    for mid, slot, fname, kind in specs_info:
        model_dir = models_dir / mid
        model_dir.mkdir(parents=True, exist_ok=True)
        fpath = model_dir / fname
        payload = f"dummy-{mid}".encode()
        fpath.write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        spec = _make_spec(mid, slot, fname, sha, len(payload))
        specs.append(spec)
        specs_by_slot[slot] = spec
        kind_by_file[fname] = kind

    catalog = ModelCatalog(version=2, models=specs)
    cache = AssetMapCache(cache_dir=tmp_path / "cache")

    def session_factory(model_path: Path, providers: Any) -> _NanOnGpuSession:
        provs = list(providers) if providers else ["CPUExecutionProvider"]
        return _NanOnGpuSession(model_path, provs, kind_by_file[model_path.name], call_log)

    pool = ModelPool(vram_budget_mb=4096, session_factory=session_factory)
    manager = ModelManager(
        models_dir=models_dir,
        catalog=catalog,
        profiler=_make_windows_cuda_profiler(),
        pool=pool,
        map_cache=cache,
    )
    return HeavyAIVisionSuite(manager), call_log, specs_by_slot


def test_gpu_fp16_nan_matte_falls_back_to_cpu_and_blocks_repeat_gpu_runs(tmp_path: Path) -> None:
    suite, call_log, _ = _build_suite(tmp_path)
    img1 = np.full((96, 80, 3), 140, dtype=np.uint8)
    img2 = np.full((96, 80, 3), 180, dtype=np.uint8)

    res1 = suite.predict_matte(img1)
    assert res1 is not None
    matte1, model_id1 = res1
    assert model_id1 == "birefnet-lite-fp16"
    assert matte1.shape == (96, 80)
    assert np.all(np.isfinite(matte1))
    assert float(matte1.max()) > 0.5
    assert call_log == ["matte:CUDAExecutionProvider", "matte:CPUExecutionProvider"]

    # Second distinct image skips broken CUDA FP16 directly and runs on CPU without retrying GPU.
    call_log.clear()
    res2 = suite.predict_matte(img2)
    assert res2 is not None
    assert np.all(np.isfinite(res2[0]))
    assert call_log == ["matte:CPUExecutionProvider"]


def test_predict_matte_discards_stale_nan_cache_entry(tmp_path: Path) -> None:
    suite, _, _ = _build_suite(tmp_path)
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    sha = "deadbeef"
    suite.manager.map_cache.put(
        sha,
        "matte",
        "birefnet-lite-fp16",
        {"matte": np.full((64, 64), np.nan, dtype=np.float32)},
        "source-v2_64x64",
    )

    res = suite.predict_matte(img, source_sha256=sha)
    assert res is not None
    matte, _ = res
    assert np.all(np.isfinite(matte))
    assert float(matte.max()) > 0.5


def test_gpu_fp16_nan_parsing_models_fall_back_to_cpu(tmp_path: Path) -> None:
    suite, call_log, _ = _build_suite(tmp_path)
    img = np.full((96, 96, 3), 130, dtype=np.uint8)

    face_maps = suite.predict_face_parsing_for_crop(img)
    assert face_maps is not None
    assert np.all(np.isfinite(face_maps.skin))
    assert "face_parsing:CUDAExecutionProvider" in call_log
    assert "face_parsing:CPUExecutionProvider" in call_log

    human_maps = suite.predict_human_parsing(img)
    assert human_maps is not None
    assert np.all(np.isfinite(human_maps.clothing))
    assert "human_parsing:CUDAExecutionProvider" in call_log
    assert "human_parsing:CPUExecutionProvider" in call_log

    scene_maps = suite.predict_scene_parsing(img)
    assert scene_maps is not None
    assert np.all(np.isfinite(scene_maps.sky))
    assert "scene_parsing:CUDAExecutionProvider" in call_log
    assert "scene_parsing:CPUExecutionProvider" in call_log


def test_builtin_micro_model_suite_retries_on_cpu_when_gpu_returns_nan(tmp_path: Path) -> None:
    suite = BuiltinMicroModelSuite(models_dir=tmp_path)

    class _FakeGpuMicroSession:
        def __init__(self, provider: str, emit_nan: bool) -> None:
            self._provider = provider
            self._emit_nan = emit_nan
            self.runs = 0

        def get_providers(self) -> list[str]:
            return [self._provider]

        def run(self, _names: None, _feeds: dict[str, Any]) -> list[np.ndarray]:
            self.runs += 1
            if self._emit_nan:
                return [np.full((1, 3, 8, 8), np.nan, dtype=np.float32)]
            return [np.full((1, 3, 8, 8), 0.25, dtype=np.float32)]

    gpu_sess = _FakeGpuMicroSession("CUDAExecutionProvider", emit_nan=True)
    cpu_sess = _FakeGpuMicroSession("CPUExecutionProvider", emit_nan=False)
    suite._force_cpu_session = lambda _fname: cpu_sess  # type: ignore[method-assign]

    outs = suite._run_session("pc_skin_unet_v2.onnx", gpu_sess, {"x": np.zeros((1, 4, 8, 8), dtype=np.float32)})
    assert gpu_sess.runs == 1
    assert cpu_sess.runs == 1
    assert np.all(np.isfinite(outs[0]))


def test_working_image_and_subject_masker_defend_against_nan(tmp_path: Path) -> None:
    arr = np.full((16, 16, 3), 0.5, dtype=np.float32)
    arr[0, 0, :] = np.nan
    arr[0, 1, :] = np.inf
    wi = WorkingImage(arr)
    assert np.all(np.isfinite(wi.rgb))
    img = wi.to_image()
    assert np.asarray(img)[1, 1, 0] > 100

    class _BadVisionSuite:
        def predict_matte(self, image: np.ndarray, *, source_sha256: str | None = None) -> tuple[np.ndarray, str]:
            return np.full(image.shape[:2], np.nan, dtype=np.float32), "broken-gpu"

    masker = MediaPipeSubjectMasker(vision_suite=_BadVisionSuite())  # type: ignore[arg-type]
    sample = np.full((64, 64, 3), 128, dtype=np.uint8)
    matte = masker.matte(sample)
    assert matte.shape == (64, 64)
    assert np.all(np.isfinite(matte))
    assert masker._last_backend != "broken-gpu"


def test_preview_endpoints_emit_vary_origin_for_webview2_cors_cache(tmp_path: Path) -> None:
    from portrait_craft.runtime import create_container

    photo = tmp_path / "sample.jpg"
    Image.new("RGB", (64, 64), (160, 120, 96)).save(photo, format="JPEG")

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "out"])
    app = create_app(container=container)
    frame_url = app.state.preview_frames.put_bytes(photo.read_bytes(), "image/jpeg")
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        frame_res = client.get(frame_url, headers={"Origin": "http://tauri.localhost"})
        assert frame_res.status_code == 200
        assert "Origin" in frame_res.headers.get("vary", "")
        assert frame_res.headers.get("access-control-allow-origin") == "http://tauri.localhost"

        file_res = client.get(
            "/files/preview",
            params={"path": str(photo)},
            headers={"Origin": "http://tauri.localhost"},
        )
        assert file_res.status_code == 200
        assert "Origin" in file_res.headers.get("vary", "")
        assert file_res.headers.get("access-control-allow-origin") == "http://tauri.localhost"

        thumb_res = client.get(
            "/files/preview",
            params={"path": str(photo), "max_edge": 64},
            headers={"Origin": "http://tauri.localhost"},
        )
        assert thumb_res.status_code == 200
        assert "Origin" in thumb_res.headers.get("vary", "")
