"""Unit & integration tests for Desktop Heavy AI Engine v4.2 (GPU-free CI safe)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from portrait_craft.ai_runtime.hardware import (
    ALL_CAPABILITY_SLOTS,
    GPUDeviceInfo,
    HardwareProfiler,
)
from portrait_craft.ai_runtime.manager import ModelManager, ModelSecurityError
from portrait_craft.ai_runtime.manifest import ModelCatalog, ModelSpec, load_builtin_manifest
from portrait_craft.ai_runtime.pool import ModelPool
from portrait_craft.ai_runtime.tiled import (
    make_cosine_blend_window,
    run_tiled_rgb_inference,
    select_adaptive_tile_size,
)
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.api.app import create_app
from portrait_craft.core.edit_settings import (
    BrushStroke,
    EditSettings,
    RelightSettings,
    RestoreSettings,
)
from portrait_craft.retouch.adjustments import apply_adjustments_float
from portrait_craft.retouch.face import AnalyzedFace
from portrait_craft.retouch.liquify import DisplacementPatch
from portrait_craft.retouch.relight import (
    apply_low_frequency_relight,
    estimate_normals_from_depth,
    measure_high_freq_preservation,
)
from portrait_craft.retouch.restore import apply_ai_restore, apply_face_restore
from portrait_craft.runtime import create_container


class _FakeIO:
    def __init__(self, name: str, shape: list[int | str], type_str: str = "tensor(float)") -> None:
        self.name = name
        self.shape = shape
        self.type = type_str


class _FakeV42Session:
    """In-memory mock ONNX session for relight (normals), restore (tiled), and face_restore (CodeFormer)."""

    def __init__(
        self,
        model_path: Path,
        providers: list[str] | tuple[str, ...],
        *,
        oom_above_tile: int | None = None,
    ) -> None:
        self.model_path = model_path
        self.providers = list(providers)
        self.oom_above_tile = oom_above_tile
        self.last_feeds: dict[str, Any] = {}
        self.tile_shapes: list[tuple[int, int]] = []
        name = str(model_path).lower()

        if "metric3d" in name:
            self.kind = "metric3d"
            self._inputs = [_FakeIO("pixel_values", [1, 3, "h", "w"], "tensor(float)")]
            self._outputs = [
                _FakeIO("predicted_depth", [1, "h", "w"], "tensor(float)"),
                _FakeIO("predicted_normal", [1, 3, "h", "w"], "tensor(float)"),
                _FakeIO("normal_confidence", [1, "h", "w"], "tensor(float)"),
            ]
        elif "moge" in name or "sapiens" in name or "normal" in name:
            self.kind = "relight"
            self._inputs = [
                _FakeIO("image", ["batch", 3, "h", "w"], "tensor(float)"),
                _FakeIO("num_tokens", [], "tensor(int64)"),
            ]
            self._outputs = [
                _FakeIO("points", [1, "h", "w", 3], "tensor(float)"),
                _FakeIO("normal", [1, "h", "w", 3], "tensor(float)"),
            ]
        elif "codeformer" in name:
            self.kind = "face_restore"
            self._inputs = [
                _FakeIO("x", [1, 3, 512, 512], "tensor(float16)"),
                _FakeIO("w", [], "tensor(double)"),
            ]
            self._outputs = [_FakeIO("y", [1, 3, 512, 512], "tensor(float16)")]
        else:
            self.kind = "restore"
            self._inputs = [_FakeIO("input", ["b", 3, "h", "w"], "tensor(float)")]
            self._outputs = [_FakeIO("output", ["b", 3, "h", "w"], "tensor(float)")]

    def get_inputs(self) -> list[_FakeIO]:
        return self._inputs

    def get_outputs(self) -> list[_FakeIO]:
        return self._outputs

    def get_providers(self) -> list[str]:
        return self.providers

    def run(self, _output_names: None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.last_feeds = feeds
        if self.kind == "metric3d":
            img = feeds[self._inputs[0].name]
            _, _, h, w = img.shape
            xs = np.linspace(-0.7, 0.7, w, dtype=np.float32)[None, :]
            ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
            nx = np.broadcast_to(xs, (h, w))
            ny = np.broadcast_to(ys, (h, w))
            nz = np.sqrt(np.maximum(0.2, 1.0 - 0.5 * (nx * nx + ny * ny)))
            normal = np.stack([nx, ny, nz], axis=0)[None, ...].astype(np.float32)
            depth = np.ones((1, h, w), dtype=np.float32)
            conf = np.ones((1, h, w), dtype=np.float32)
            return [depth, normal, conf]

        if self.kind == "relight":
            img = feeds[self._inputs[0].name]
            _, _, h, w = img.shape
            xs = np.linspace(-0.7, 0.7, w, dtype=np.float32)[None, :]
            ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
            nx = np.broadcast_to(xs, (h, w))
            ny = np.broadcast_to(ys, (h, w))
            nz = -np.sqrt(np.maximum(0.2, 1.0 - 0.5 * (nx * nx + ny * ny)))
            normal = np.stack([nx, ny, nz], axis=-1)[None, ...]
            points = np.zeros_like(normal)
            return [points, normal]

        if self.kind == "face_restore":
            x = feeds["x"].astype(np.float32)  # [-1, 1]
            w_val = float(feeds["w"])
            # Mild detail contrast boost scaled inversely with fidelity_w
            boost = 1.0 + (1.0 - w_val) * 0.45
            y = np.clip(x * boost, -1.0, 1.0).astype(np.float16)
            return [y]

        # restore: simulate smooth denoising & optional OOM above tile threshold
        inp = feeds["input"]
        _, _, h, w = inp.shape
        self.tile_shapes.append((h, w))
        if self.oom_above_tile is not None and max(h, w) > self.oom_above_tile:
            raise RuntimeError("CUDA out of memory: BFCArena failed to allocate tile buffer")
        rgb = inp[0].transpose(1, 2, 0).astype(np.float32)
        denoised = cv2.GaussianBlur(rgb, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT101)
        return [denoised.transpose(2, 0, 1)[None, ...].astype(np.float32)]

    def close(self) -> None:
        return None


def _make_synthetic_portrait(h: int = 256, w: int = 256) -> tuple[np.ndarray, AnalyzedFace, np.ndarray]:
    """Build a crisp textured synthetic portrait with pores/grid detail and valid face landmarks."""
    rng = np.random.default_rng(20261208)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    bg = np.stack(
        [
            np.full((h, w), 0.22, dtype=np.float32),
            np.full((h, w), 0.26, dtype=np.float32),
            np.full((h, w), 0.34, dtype=np.float32),
        ],
        axis=-1,
    )
    cx, cy = w * 0.5, h * 0.48
    rx, ry = w * 0.24, h * 0.30
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    matte = np.clip(1.0 - np.clip((dist - 0.85) / 0.22, 0.0, 1.0), 0.0, 1.0).astype(np.float32)

    # Skin base + deterministic fine pore/lash high-frequency texture
    skin_base = np.array([0.74, 0.58, 0.49], dtype=np.float32)[None, None, :]
    pores = (
        0.025 * np.sin(xx * 1.45) * np.cos(yy * 1.45)
        + rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32)
    )
    subject = np.clip(skin_base + pores[:, :, None], 0.05, 0.95)
    img_f = bg * (1.0 - matte[:, :, None]) + subject * matte[:, :, None]
    img_u8 = np.rint(np.clip(img_f, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Construct 478-point landmark array with canonical 5 points placed accurately
    landmarks = np.zeros((478, 2), dtype=np.float32)
    x0, y0, x1, y1 = int(cx - rx), int(cy - ry), int(cx + rx), int(cy + ry)
    landmarks[:, 0] = cx
    landmarks[:, 1] = cy
    for idx in (33, 133, 159, 145):
        landmarks[idx] = [cx - rx * 0.34, cy - ry * 0.16]
    for idx in (362, 263, 386, 374):
        landmarks[idx] = [cx + rx * 0.34, cy - ry * 0.16]
    landmarks[1] = [cx, cy + ry * 0.08]
    landmarks[61] = [cx - rx * 0.28, cy + ry * 0.38]
    landmarks[291] = [cx + rx * 0.28, cy + ry * 0.38]

    skin_mask = (matte > 0.5).astype(np.uint8) * 255
    face = AnalyzedFace(
        bounds=(x0, y0, x1, y1),
        landmarks=landmarks,
        skin_mask=skin_mask,
    )
    return img_u8, face, matte


def _legacy_codeformer_overlay() -> ModelCatalog:
    payload = b"FAKE-V42-codeformer-fp16"
    return ModelCatalog(
        version=2,
        models=[
            ModelSpec(
                id="codeformer-fp16",
                name="CodeFormer (Personal Overlay Test)",
                slot="face_restore",
                tier="pro",
                recommended_tiers=["pro", "ultra"],
                min_vram_gb=4.0,
                est_vram_mb=1500,
                size_mb=0.1,
                size_bytes=len(payload),
                license="NTU S-Lab License 1.0 (Non-Commercial)",
                license_tier="personal_non_commercial",
                commercial_ok=False,
                sha256=hashlib.sha256(payload).hexdigest(),
                url="https://huggingface.co/example/codeformer/resolve/main/codeformer_fp16.onnx",
                filename="codeformer_fp16.onnx",
                input_size=512,
                precision="fp16",
                preprocess={"pipeline_style": "codeformer_512", "range": "neg1_1"},
            )
        ],
    )


def _install_fake_models(
    tmp_path: Path,
    model_ids: list[str],
    *,
    extra_catalog: ModelCatalog | None = None,
) -> tuple[ModelManager, ModelCatalog]:
    base = load_builtin_manifest()
    if extra_catalog is not None:
        base = base.merged(extra_catalog)
    specs: list[ModelSpec] = []
    for spec in base.models:
        payload = f"FAKE-V42-{spec.id}".encode()
        digest = hashlib.sha256(payload).hexdigest()
        specs.append(
            spec.model_copy(
                update={
                    "sha256": digest,
                    "size_bytes": len(payload),
                    "size_mb": 0.1,
                }
            )
        )
    catalog = ModelCatalog(version=base.version, models=specs)
    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 20000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _ram, _p: GPUDeviceInfo(
            name="NVIDIA GeForce RTX 2080",
            vendor="nvidia",
            vram_total_mb=8192,
            vram_free_mb=7200,
            discrete=True,
            compute_capability="7.5",
            fp16_supported=True,
            backend="cuda",
        ),
    )
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=profiler,
        catalog=catalog,
    )
    has_noncommercial = False
    for mid in model_ids:
        spec = catalog.get(mid)
        assert spec is not None
        if not spec.commercial_ok:
            has_noncommercial = True
        path = mgr.resolve_model_path(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"FAKE-V42-{spec.id}".encode())
    if has_noncommercial:
        mgr.set_runtime_config(commercial_only=False)
    return mgr, catalog


# ---------------------------------------------------------------------------
# 1. Manifest, Security & Commercial Slot Routing Tests
# ---------------------------------------------------------------------------


def test_v42_manifest_registers_all_seven_slots_with_valid_licenses_and_hashes() -> None:
    catalog = load_builtin_manifest(require_commercial=True)
    slots_present = {m.slot for m in catalog.models}
    # Commercial manifest ships pure MIT/Apache-2.0/BSD-2-Clause weights across active commercial slots
    assert {
        "matte",
        "depth",
        "inpaint",
        "relight",
        "restore",
        "face_detector",
        "human_parsing",
        "demographics",
        "scene_parsing",
        "interactive_seg",
        "culling_iq",
        "generative_edit",
        "vlm_agent",
    }.issubset(slots_present)
    assert all(m.is_commercial_safe for m in catalog.models)

    scunet = catalog.get("scunet-psnr-denoise")
    assert scunet is not None and scunet.slot == "restore" and scunet.commercial_ok is True

    nafnet = catalog.get("nafnet-sidd-width64")
    assert nafnet is not None and nafnet.slot == "restore" and nafnet.commercial_ok is True

    metric3d = catalog.get("metric3d-v2-vits-normal-fp16")
    assert metric3d is not None and metric3d.slot == "relight" and metric3d.commercial_ok is True
    assert metric3d.license == "BSD-2-Clause"

    # Reject unregistered model ID & SSRF host attempts
    with pytest.raises(ValueError, match="allowlist"):
        ModelSpec(
            id="evil-model",
            name="Evil",
            slot="restore",
            tier="pro",
            min_vram_gb=2.0,
            est_vram_mb=500,
            size_mb=10.0,
            size_bytes=1024,
            license="MIT",
            sha256="a" * 64,
            url="https://127.0.0.1/evil.onnx",
            filename="evil.onnx",
            input_size=512,
        )


def test_edit_settings_v42_defaults_off_and_backward_compatible() -> None:
    # Legacy JSON payload without relight / restore deserializes cleanly with both disabled
    legacy = EditSettings.model_validate({"background_blur": 0.25})
    assert legacy.relight.preset == "none"
    assert legacy.relight.strength == 0.0
    assert legacy.restore.mode == "off"
    assert legacy.restore.face_restore_enabled is False
    assert legacy.restore.face_restore_fidelity == pytest.approx(0.80)

    # Guardrail bounds on fidelity_w (0.65..0.95)
    with pytest.raises(ValueError):
        RestoreSettings(face_restore_fidelity=0.40)
    with pytest.raises(ValueError):
        RestoreSettings(face_restore_fidelity=1.0)


# ---------------------------------------------------------------------------
# 2. Adaptive Tiled Cosine-Feather Inference & OOM Tile Shrink Tests
# ---------------------------------------------------------------------------


def test_adaptive_tiled_inference_is_seamless_and_handles_odd_dimensions() -> None:
    # Adaptive VRAM sizing
    assert select_adaptive_tile_size(2000, 1024)[0] == 512
    assert select_adaptive_tile_size(5200, 1024)[0] == 768
    assert select_adaptive_tile_size(12000, 1024)[0] == 1024

    # Outer border stays 1.0 on cosine window
    win = make_cosine_blend_window(
        128, 128, 32, has_top=False, has_bottom=True, has_left=False, has_right=True,
    )
    assert float(win[0, 0]) == pytest.approx(1.0)
    assert float(win[-1, -1]) < 0.05

    # Odd non-aligned dimensions (423 x 371) with identity tile function -> zero seam error
    rng = np.random.default_rng(7)
    src = rng.uniform(0.05, 0.95, size=(371, 423, 3)).astype(np.float32)
    seen_shapes: list[tuple[int, int]] = []

    def _identity_tile(patch: np.ndarray) -> np.ndarray:
        seen_shapes.append(patch.shape[:2])
        assert patch.shape[0] % 64 == 0 and patch.shape[1] % 64 == 0
        return patch

    out = run_tiled_rgb_inference(src, _identity_tile, tile_size=192, overlap=32, align_multiple=64)
    assert out.shape == src.shape
    assert len(seen_shapes) >= 4
    assert float(np.max(np.abs(out - src))) < 1e-5


def test_scunet_directml_binds_actual_tiles_and_reuses_same_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.ai_runtime import pool

    sizes: list[tuple[int, ...]] = []
    axes = ["batch", "channels", "height", "width"]

    class Session:
        def __init__(self, dimensions: dict[str, int]) -> None:
            self.shape = [dimensions.get(axis, axis) for axis in axes]

        def get_inputs(self):
            return [_FakeIO("input", self.shape)]

        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

        def run(self, _outputs, feeds):
            assert tuple(self.shape) == feeds["input"].shape
            return [feeds["input"]]

    def open_session(_path, _providers, dimensions=None):
        if dimensions:
            sizes.append(tuple(dimensions[axis] for axis in axes))
        return Session(dimensions or {})

    monkeypatch.setattr(pool, "_open_onnx_session", open_session)
    session = pool.default_onnx_session_factory(tmp_path / "scunet_psnr.onnx", ["DmlExecutionProvider"])
    for w in (128, 128, 64):
        tile = np.zeros((1, 3, 64, w), np.float32)
        assert session.run(None, {"input": tile})[0] is tile
    assert sizes == [(1, 3, 64, 128), (1, 3, 64, 64)]


def test_scunet_8gb_directml_uses_overlapping_native_scale_tiles(tmp_path: Path) -> None:
    manager, _ = _install_fake_models(tmp_path, ["scunet-psnr-denoise"])
    model_path = manager.installed_path("scunet-psnr-denoise")
    assert model_path is not None
    session = _FakeV42Session(model_path, ["DmlExecutionProvider", "CPUExecutionProvider"])
    manager.pool = ModelPool(vram_budget_mb=5632, session_factory=lambda _path, _providers: session)
    pixels = np.random.default_rng(42).random((319, 547, 3), dtype=np.float32)
    restored = HeavyAIVisionSuite(manager).restore_image_tiled(pixels)
    assert restored is not None
    assert len(session.tile_shapes) > 1 and set(session.tile_shapes) == {(256, 256)}
    full = cv2.GaussianBlur(pixels, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT101)
    np.testing.assert_allclose(restored[0], full, atol=1 / 255, rtol=0)


@pytest.mark.parametrize(
    ("ram", "model", "cap", "limit", "actual"),
    [
        (16384, "scunet-psnr-denoise", 384, None, 384),
        (32768, "nafnet-sidd-width64", 512, None, 512),
        (16384, "scunet-psnr-denoise", 384, 256, 256),
        (32768, "nafnet-sidd-width64", 512, 256, 256),
    ],
)
def test_apple_restore_retries_at_distinct_sizes_and_caches_actual_tile(
    tmp_path: Path, ram: int, model: str, cap: int, limit: int | None, actual: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.ai_runtime.coreml import COREML, CPU
    from portrait_craft.ai_runtime.mlx_provider import MLX

    monkeypatch.delenv("PORTRAIT_CRAFT_APPLE_BACKEND", raising=False)
    _, catalog = _install_fake_models(tmp_path, [model])
    profiler = HardwareProfiler(
        ram_probe=lambda: (ram, ram * 3 // 4),
        ort_probe=lambda: (True, "1.32.0", [COREML, CPU]),
        gpu_probe=lambda *_: GPUDeviceInfo(
            name="Apple M3", vendor="apple", backend="coreml", vram_total_mb=ram * 3 // 5,
            vram_free_mb=ram // 2, fp16_supported=True,
        ),
    )
    manager = ModelManager(
        models_dir=tmp_path / "models", cache_dir=tmp_path / "cache", profiler=profiler, catalog=catalog,
    )
    sessions = []

    def fake(path, providers):
        assert providers[0] == MLX
        session = _FakeV42Session(path, providers, oom_above_tile=limit)
        sessions.append(session)
        return session

    manager.pool._session_factory = fake
    # Smooth low-noise detail isolates the geometry test from SIDD high-noise protection.
    pixels = cv2.GaussianBlur(np.random.default_rng(13).random((575, 619, 3), dtype=np.float32), (0, 0), 1.6)
    original = pixels.copy()
    suite = HeavyAIVisionSuite(manager)
    if model == "nafnet-sidd-width64":
        from portrait_craft.ai_runtime.cache import compute_array_sha256

        digest = compute_array_sha256(pixels)
        old = f"float32_v2_denoise_{digest}_sidd_v6_mlx_block_{cap}_v1"
        manager.map_cache.put(digest, "restore", model, {"restored_rgb": np.zeros_like(pixels)}, old)
    result = suite.restore_image_tiled(pixels, local_onnx_only=True)
    assert result is not None and result[1:] == (model, actual)
    shapes = [shape for session in sessions for shape in session.tile_shapes]
    retries = [(n, n) for n in (512, 384) if actual < n <= cap]
    assert shapes[:len(retries)] == retries and manager.pool.status().oom_events == len(retries)
    assert len(shapes) - len(retries) > 1 and set(shapes[len(retries):]) == {(actual, actual)}
    np.testing.assert_array_equal(pixels, original)
    reference = cv2.GaussianBlur(pixels, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT101)
    if model == "scunet-psnr-denoise":
        from portrait_craft.ai_runtime.tiled import preserve_scunet_texture

        reference = preserve_scunet_texture(pixels, reference)
    else:
        from portrait_craft.ai_runtime.tiled import preserve_sidd_texture

        reference = preserve_sidd_texture(pixels, reference, 0.0)
    np.testing.assert_allclose(result[0], reference, atol=1 / 255, rtol=0)
    cached = suite.restore_image_tiled(pixels, local_onnx_only=True)
    assert cached is not None and cached[1:] == result[1:]
    np.testing.assert_array_equal(result[0], cached[0])
    assert shapes == [shape for session in sessions for shape in session.tile_shapes]


def test_scunet_retains_dark_woven_detail_and_denoises_adjacent_flat_areas() -> None:
    from portrait_craft.ai_runtime.tiled import preserve_scunet_texture

    rng = np.random.default_rng(121)
    yy, xx = np.mgrid[:149, :256]
    # A smooth series of dark ridges and a noisy flat patch in the same tile.
    pattern = 0.16 + 0.07 * np.cos(xx / 2 + np.sin(yy / 4))
    pixels = np.repeat(pattern.astype(np.float32)[..., None], 3, axis=2)
    target = np.full_like(pixels, 0.16)
    pixels[:, 128:] = np.clip(0.16 + rng.normal(0, 28 / 255, pixels[:, 128:].shape), 0, 1)
    original = pixels.copy()
    output = preserve_scunet_texture(pixels, target)
    np.testing.assert_array_equal(pixels, original)
    assert np.mean(np.abs(pixels[:, :110] - target[:, :110])) > 0.04
    assert np.mean(np.abs(pixels[:, :110] - output[:, :110])) < 0.012
    assert np.mean(np.abs(output[:, 150:] - target[:, 150:])) < 0.002
    assert output.dtype == np.float32
    assert preserve_scunet_texture(pixels, pixels) is pixels
    with pytest.raises(ValueError, match="SCUNet"):
        preserve_scunet_texture(pixels, target * 255)


def test_sidd_uses_one_noise_level_per_photo_without_changing_normal_images() -> None:
    from portrait_craft.ai_runtime.tiled import check_nafnet_tile, nafnet_noise_mix

    ramp = np.linspace(0.05, 0.95, 521, dtype=np.float32)
    image = np.broadcast_to(ramp[None, :, None], (373, 521, 3)).copy()
    rng = np.random.default_rng(23)
    assert nafnet_noise_mix(image) == 0.0 and nafnet_noise_mix(image[:1]) == 0.0
    assert nafnet_noise_mix(image + rng.standard_normal(image.shape, dtype=np.float32) * (4 / 255)) == 0.0
    noisy = np.clip(image + rng.standard_normal(image.shape, dtype=np.float32) * (28 / 255), 0, 1)
    assert nafnet_noise_mix(noisy) == 1.0
    assert check_nafnet_tile(image, image, 0) is image
    corrected = check_nafnet_tile(image + 0.03, image, 1)
    np.testing.assert_allclose(corrected, image, atol=1e-6)
    for value in (image + 0.2, image * 255, image * 0, -2 * image, image * np.nan):
        with pytest.raises(ValueError, match="NAFNet"):
            check_nafnet_tile(value, image, 1)


def test_sidd_chroma_preserves_luminance_and_does_not_blur_color_boundaries() -> None:
    import cv2

    from portrait_craft.ai_runtime.tiled import _reduce_sidd_chroma

    rng = np.random.default_rng(99)
    rgb = np.full((120, 128, 3), 0.5, np.float32)
    rgb[:, 64:, 0] += 0.3
    rgb[:, 64:, 1] -= 0.3 * 0.299 / 0.587
    noisy = rgb + rng.standard_normal(rgb.shape, dtype=np.float32) * 0.008
    noisy[30:34] += 0.15
    before = noisy.copy()
    assert _reduce_sidd_chroma(noisy, 0) is noisy
    filtered = _reduce_sidd_chroma(noisy, 1.0)
    np.testing.assert_array_equal(noisy, before)
    np.testing.assert_allclose(
        cv2.cvtColor(filtered, cv2.COLOR_RGB2GRAY), cv2.cvtColor(noisy, cv2.COLOR_RGB2GRAY), atol=2e-6,
    )
    for region in (slice(5, 50), slice(78, 118)):
        crop = filtered[:, region]
        assert (crop[..., 0] - crop[..., 1]).std() < 0.006
    assert np.abs(filtered[:, 63:65] - noisy[:, 63:65]).max() < 0.01


def test_sidd_retries_finite_local_color_spikes_but_preserves_small_corrections() -> None:
    from portrait_craft.ai_runtime.tiled import check_nafnet_tile, run_nafnet_tile

    # A few bright threads can let an otherwise dark tile take the direct route.
    image = np.full((256, 256, 3), 0.12, dtype=np.float32)
    image[15, 20] = 0.31
    damaged = image.copy()
    damaged[110:134:2, 120:144, 0] += 0.10
    damaged[111:135:2, 120:144, 0] -= 0.10
    assert np.abs(damaged - image).mean() < 0.001
    with pytest.raises(ValueError, match="local NAFNet"):
        check_nafnet_tile(damaged, image, 0)
    calls = []

    def predict(work):
        calls.append(float(work.min()))
        return damaged if work.min() < 0.2 else work.copy()

    np.testing.assert_allclose(run_nafnet_tile(image, predict, 0), image, atol=1e-6)
    assert len(calls) == 2 and calls[0] < 0.2 < calls[1]
    clean = image.copy()
    clean[27, 99, 0] += 0.09  # an isolated correction on the dark background
    assert check_nafnet_tile(clean, image, 0) is clean
    assert np.isfinite(check_nafnet_tile(damaged, image, 1.0)).all()


def test_sidd_dark_tiles_use_an_invertible_input_transform_and_recheck_output() -> None:
    from portrait_craft.ai_runtime.tiled import run_nafnet_tile

    dark = np.full((128, 128, 3), 0.12, np.float32)
    history = []

    def sensitive(image):
        history.append(float(image.min()))
        if image.min() < 0.2:
            return image * 150
        return image.copy()

    result = run_nafnet_tile(dark, sensitive, 0)
    assert len(history) == 1 and history[0] > 0.3
    np.testing.assert_allclose(result, dark, atol=2e-6)
    dark[48:55, :2] = 1.0
    history.clear()
    result = run_nafnet_tile(dark, sensitive, 0)
    assert len(history) == 2 and history[0] < 0.2 < history[1]
    np.testing.assert_allclose(result, dark, atol=2e-6)
    with pytest.raises(ValueError, match="NAFNet"):
        run_nafnet_tile(dark, lambda image: image * 255, 0)

    def oom(_image):
        raise MemoryError("not enough memory")

    with pytest.raises(MemoryError):
        run_nafnet_tile(dark, oom, 0)


def test_sidd_rejects_corrupt_output_before_clipping_or_caching(tmp_path: Path) -> None:
    model = "nafnet-sidd-width64"
    manager, _ = _install_fake_models(tmp_path, [model])
    manager.set_runtime_config(tier_override="ultra")
    image = np.random.default_rng(42).random((256, 256, 3), dtype=np.float32)
    original = image.copy()
    calls = []

    class Broken(_FakeV42Session):
        def run(self, outputs, feeds):
            calls.append(feeds["input"].copy())
            return [feeds["input"] * 255.0]

    manager.pool._session_factory = Broken
    suite = HeavyAIVisionSuite(manager)
    assert suite.restore_image_tiled(image, local_onnx_only=True) is None
    assert calls
    assert "NAFNet" in manager.pool.status().last_fallback_reason
    np.testing.assert_array_equal(image, original)
    np.testing.assert_allclose(calls[0][0].transpose(1, 2, 0), cv2.medianBlur(image, 3))
    manager.pool.unload_all()
    manager.pool._session_factory = _FakeV42Session
    valid = suite.restore_image_tiled(image, local_onnx_only=True)
    assert valid is not None and valid[1] == model
    assert 0 < float(valid[0].std()) < float(image.std())


def test_tiled_restore_reuses_fallback_but_retries_primary_first(tmp_path: Path) -> None:
    primary, alternate = "nafnet-sidd-width64", "scunet-psnr-denoise"
    manager, _ = _install_fake_models(tmp_path, [primary, alternate])
    manager.set_runtime_config(tier_override="ultra")
    pixels = np.full((320, 400, 3), 0.5, np.float32)
    calls = []
    broken = True

    class Intermittent(_FakeV42Session):
        def run(self, outputs, feeds):
            model = self.model_path.parent.name
            calls.append(model)
            if model == primary and broken:
                raise ValueError("primary unavailable")
            return super().run(outputs, feeds)

    manager.pool._session_factory = Intermittent
    suite = HeavyAIVisionSuite(manager)
    first = suite.restore_image_tiled(pixels, local_onnx_only=True)
    assert first is not None and first[1] == alternate and alternate in calls
    calls.clear()
    second = suite.restore_image_tiled(pixels, local_onnx_only=True)
    assert second is not None and second[1:] == first[1:]
    np.testing.assert_array_equal(second[0], first[0])
    assert calls and set(calls) == {primary}
    assert "primary unavailable" in manager.pool.status().last_fallback_reason
    broken = False
    calls.clear()
    recovered = suite.restore_image_tiled(pixels, local_onnx_only=True)
    assert recovered is not None and recovered[1] == primary and calls == [primary]
    calls.clear()
    assert suite.restore_image_tiled(pixels, local_onnx_only=True)[1] == primary
    assert not calls


def test_tiled_restore_oom_circuit_breaker_shrinks_tile_and_recovers(tmp_path: Path) -> None:
    mgr, _ = _install_fake_models(tmp_path, ["scunet-psnr-denoise"])
    created_sessions: list[_FakeV42Session] = []

    def _oom_factory(path: Path, providers: list[str] | tuple[str, ...]) -> _FakeV42Session:
        sess = _FakeV42Session(path, providers, oom_above_tile=512)
        created_sessions.append(sess)
        return sess

    mgr.pool = ModelPool(
        vram_budget_mb=5632,
        max_loaded_models=2,
        session_factory=_oom_factory,  # type: ignore[arg-type]
    )
    suite = HeavyAIVisionSuite(mgr)

    # Image larger than 512 triggers tile=768 first -> CUDA OOM -> automatic shrink to tile=512 -> succeeds!
    noisy = np.random.default_rng(11).uniform(0.2, 0.8, size=(600, 620, 3)).astype(np.float32)
    res = suite.restore_image_tiled(noisy, mode="denoise")
    assert res is not None
    restored, model_id, used_tile = res
    assert model_id == "scunet-psnr-denoise"
    assert used_tile == 512
    assert restored.shape == noisy.shape
    assert mgr.pool.status().oom_events >= 1
    # Noise variance reduced without producing NaN
    assert float(np.std(restored)) < float(np.std(noisy))


# ---------------------------------------------------------------------------
# 3. Low-Frequency Portrait Relight: 100% High-Frequency Pore Preservation
# ---------------------------------------------------------------------------


def test_low_frequency_relight_preserves_high_frequency_pores_and_respects_directions(
    tmp_path: Path,
) -> None:
    img_u8, face, matte = _make_synthetic_portrait(256, 256)
    depth = np.clip(matte * 0.85 + 0.10, 0.0, 1.0).astype(np.float32)

    # Studio Left vs Studio Right directional asymmetry
    left_out = apply_low_frequency_relight(
        img_u8,
        RelightSettings(preset="studio_left", strength=75.0, warmth=0.0, shadow_lift=15.0, preserve_background=95.0),
        subject_matte=matte,
        depth_map=depth,
        face_boxes=[face.bounds],
    )
    right_out = apply_low_frequency_relight(
        img_u8,
        RelightSettings(preset="studio_right", strength=75.0, warmth=0.0, shadow_lift=15.0, preserve_background=95.0),
        subject_matte=matte,
        depth_map=depth,
        face_boxes=[face.bounds],
    )

    # Left half of subject should be brighter under studio_left than studio_right
    subj_left = (matte > 0.7) & (np.arange(256)[None, :] < 128)
    subj_right = (matte > 0.7) & (np.arange(256)[None, :] >= 128)
    assert float(left_out[subj_left].mean()) > float(right_out[subj_left].mean()) + 3.0
    assert float(right_out[subj_right].mean()) > float(left_out[subj_right].mean()) + 3.0

    # Background strictly protected when preserve_background=95
    bg_region = matte < 0.05
    bg_mae = float(np.mean(np.abs(left_out[bg_region].astype(np.float32) - img_u8[bg_region].astype(np.float32))))
    assert bg_mae < 2.5

    # CORE FIDELITY IRON LAW: high-frequency micro-texture correlation >= 0.985 (zero face-swap / zero plastic blur)
    metrics = measure_high_freq_preservation(img_u8, left_out, mask=matte)
    assert metrics["hf_correlation"] >= 0.985, f"High-frequency pore detail degraded: {metrics}"

    # Warm sunset shifts subject warmer (+R / -B relative to studio_left)
    sunset_out = apply_low_frequency_relight(
        img_u8,
        RelightSettings(preset="warm_sunset", strength=70.0, warmth=35.0, preserve_background=90.0),
        subject_matte=matte,
        depth_map=depth,
        face_boxes=[face.bounds],
    )
    sunset_rb = float(sunset_out[matte > 0.7, 0].mean() - sunset_out[matte > 0.7, 2].mean())
    orig_rb = float(img_u8[matte > 0.7, 0].mean() - img_u8[matte > 0.7, 2].mean())
    assert sunset_rb > orig_rb + 6.0

    # Neural normal prediction via mock Metric3D v2 ONNX (BSD-2-Clause commercial) caches cleanly
    mgr, _ = _install_fake_models(tmp_path, ["metric3d-v2-vits-normal-fp16"])
    mgr.pool = ModelPool(
        vram_budget_mb=5632,
        max_loaded_models=2,
        session_factory=lambda p, prov: _FakeV42Session(p, prov),  # type: ignore[arg-type]
    )
    suite = HeavyAIVisionSuite(mgr)
    pred = suite.predict_surface_normals(img_u8)
    assert pred is not None
    normals, mid = pred
    assert mid == "metric3d-v2-vits-normal-fp16"
    assert normals.shape == (256, 256, 3)
    assert float(np.median(normals[:, :, 2])) > 0.0

    # Depth fallback normals are unit-length
    d_normals = estimate_normals_from_depth(depth)
    lengths = np.sqrt(np.sum(d_normals * d_normals, axis=-1))
    assert float(np.max(np.abs(lengths - 1.0))) < 1e-4


# ---------------------------------------------------------------------------
# 4. CodeFormer High-Fidelity Face Rescue (Personal Overlay), ROI Parity & T0 Fallback
# ---------------------------------------------------------------------------


def test_codeformer_face_restore_respects_fidelity_w_and_roi_parity(tmp_path: Path) -> None:
    img_u8, face, matte = _make_synthetic_portrait(320, 320)
    mgr, _ = _install_fake_models(
        tmp_path,
        ["codeformer-fp16"],
        extra_catalog=_legacy_codeformer_overlay(),
    )
    sessions: list[_FakeV42Session] = []

    def _cf_factory(p: Path, prov: list[str] | tuple[str, ...]) -> _FakeV42Session:
        s = _FakeV42Session(p, prov)
        sessions.append(s)
        return s

    mgr.pool = ModelPool(
        vram_budget_mb=5632,
        max_loaded_models=2,
        session_factory=_cf_factory,  # type: ignore[arg-type]
    )
    suite = HeavyAIVisionSuite(mgr)

    # Disabled by default -> returns exact input untouched
    off_out, off_backend = apply_face_restore(
        img_u8,
        RestoreSettings(face_restore_enabled=False),
        [face],
        vision_suite=suite,
    )
    assert off_backend == "off"
    assert np.array_equal(off_out, img_u8)

    # Enabled with fidelity w=0.82 -> feeds exact scalar `w` to CodeFormer & leaves background untouched
    cfg = RestoreSettings(
        face_restore_enabled=True,
        face_restore_fidelity=0.82,
        face_restore_strength=70.0,
    )
    full_f32 = img_u8.astype(np.float32) / 255.0
    full_out, backend = apply_face_restore(full_f32, cfg, [face], vision_suite=suite)
    assert backend == "codeformer-fp16"
    assert sessions and float(sessions[0].last_feeds["w"]) == pytest.approx(0.82)

    # Corners far outside face ellipse are 100% untouched
    assert float(np.max(np.abs(full_out[:20, :20] - full_f32[:20, :20]))) < 1e-6

    # ROI crop parity: rendering a 1:1 ROI box must match slicing the full-resolution output!
    bx0, by0, bx1, by1 = 60, 50, 260, 270
    roi_out, roi_backend = apply_face_restore(
        full_f32[by0:by1, bx0:bx1],
        cfg,
        [face],
        vision_suite=suite,
        origin=(bx0, by0),
        full_source_u8=img_u8,
    )
    assert roi_backend == "codeformer-fp16"
    mae = float(np.mean(np.abs(roi_out - full_out[by0:by1, bx0:bx1])))
    assert mae < 1e-5, f"ROI vs full-frame face_restore mismatch MAE={mae}"

    # A protected feature follows the face warp in both full and cropped coordinates.
    stroke = BrushStroke(size=0.07, feather=0.0, flow=1.0, points=[(0.5, 0.5)])
    dx = np.full((100, 100), 20.0, dtype=np.float32)
    patch = DisplacementPatch((100, 100, 200, 200), dx, np.zeros_like(dx), np.ones_like(dx))
    inputs = dict(vision_suite=suite, full_source_u8=img_u8, protect_strokes=[stroke], displacement=patch)
    protected, _ = apply_face_restore(full_f32, cfg, [face], **inputs)
    protected_roi, _ = apply_face_restore(
        full_f32[by0:by1, bx0:bx1], cfg, [face], origin=(bx0, by0), **inputs,
    )
    center = np.s_[157:164, 137:144]
    assert np.abs(full_out[center] - full_f32[center]).max() > 0.001
    np.testing.assert_array_equal(protected[center], full_f32[center])
    np.testing.assert_array_equal(protected_roi[157-by0:164-by0, 137-bx0:144-bx0], full_f32[center])
    # Away from the moved brush, each render must retain its own unprotected result.
    np.testing.assert_array_equal(protected_roi[:, 165-bx0:], roi_out[:, 165-bx0:])
    assert float(np.abs(protected_roi - protected[by0:by1, bx0:bx1]).mean()) < 1e-5


def test_graceful_t0_fallback_without_any_onnx_weights(tmp_path: Path) -> None:
    img_u8, face, matte = _make_synthetic_portrait(192, 192)
    # Empty models dir -> no ONNX files installed
    mgr, _ = _install_fake_models(tmp_path, [])
    suite = HeavyAIVisionSuite(mgr)

    noisy = np.clip(
        img_u8.astype(np.float32) / 255.0
        + np.random.default_rng(3).normal(0.0, 0.04, size=img_u8.shape).astype(np.float32),
        0.0,
        1.0,
    )
    denoised, d_backend = apply_ai_restore(
        noisy,
        RestoreSettings(mode="denoise", strength=70.0, detail_preserve=30.0),
        vision_suite=suite,
    )
    assert d_backend == "v3-guided-denoise"
    assert denoised.shape == noisy.shape

    rescued, f_backend = apply_face_restore(
        noisy,
        RestoreSettings(face_restore_enabled=True, face_restore_fidelity=0.80, face_restore_strength=60.0),
        [face],
        vision_suite=suite,
    )
    assert f_backend == "v3-unsharp-preserve"
    assert rescued.shape == noisy.shape

    # Combined adjustments float pipeline with all v4.2 features enabled runs cleanly with zero ONNX
    settings = EditSettings(
        relight=RelightSettings(preset="soft_fill", strength=50.0, shadow_lift=25.0),
        restore=RestoreSettings(
            mode="denoise",
            strength=55.0,
            face_restore_enabled=True,
            face_restore_fidelity=0.85,
            face_restore_strength=50.0,
        ),
    )
    combined = apply_adjustments_float(
        noisy,
        settings,
        lambda _im: matte,
        depth_map=lambda _im: matte,
        surface_normals=lambda _im: None,
        vision_suite=suite,
        faces=[face],
    )
    assert combined.shape == noisy.shape
    assert np.all(np.isfinite(combined))


def test_api_models_and_acceleration_expose_all_seven_v42_slots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORTRAIT_CRAFT_MODELS_DIR", str(tmp_path / "models"))
    out_dir = tmp_path / "exports"
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[out_dir],
    )
    container.local_compute.model_manager.set_runtime_config(commercial_only=True)
    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.get("/api/models")
        assert resp.status_code == 200
        payload = resp.json()
        slots = payload["acceleration"]["slots"]
        for slot in ALL_CAPABILITY_SLOTS:
            assert slot in slots, f"Missing slot {slot} in /api/models acceleration status"
        model_ids = {m["id"] for m in payload["models"]}
        assert {
            "metric3d-v2-vits-normal-fp16",
            "scunet-psnr-denoise",
            "nafnet-sidd-width64",
            "sam2-1-hiera-tiny",
            "siglip2-base-vision-fp16",
        }.issubset(model_ids)
        assert all(m["commercial_ok"] for m in payload["models"])

        # Security check: downloading an unregistered model id returns 422
        bad = client.post("/api/models/download", json={"model_id": "nonexistent_evil_model"})
        assert bad.status_code == 422
        with pytest.raises(ModelSecurityError):
            container.local_compute.model_manager.verify_model("nonexistent_evil_model")


# ---------------------------------------------------------------------------
# 6. Regression Tests: LayerPlan v4.2 Kinds & Corrupted Disk Cache Self-Heal
# ---------------------------------------------------------------------------


def test_restore_cache_distinguishes_float_tiles_from_same_source(tmp_path: Path) -> None:
    manager, _ = _install_fake_models(tmp_path, ["scunet-psnr-denoise"])
    manager.pool = ModelPool(vram_budget_mb=5632, session_factory=_FakeV42Session)
    suite = HeavyAIVisionSuite(manager)
    for level in (0.4001, 0.4003, 0.4001):
        tile = np.full((64, 64, 3), level, np.float32)
        result = suite.restore_image_tiled(tile, source_sha256="a" * 64)
        assert result is not None
        np.testing.assert_allclose(result[0], tile, atol=1e-6, rtol=0)
        result[0][:] = 0  # Mutating the caller's result must not alter the warm cache.
    assert manager.map_cache.stats()["hits"] == 1


async def test_restored_roi_matches_export_when_panning_and_changing_strength(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    from portrait_craft.compute.local_provider import LocalComputeProvider
    from portrait_craft.core.edit_settings import ColorAdjustments
    from portrait_craft.core.models import PreviewCropRect
    from portrait_craft.core.presets import get_preset

    manager, _ = _install_fake_models(tmp_path, ["scunet-psnr-denoise"])
    manager.pool = ModelPool(vram_budget_mb=5632, max_loaded_models=2, session_factory=_FakeV42Session)
    provider = LocalComputeProvider(model_manager=manager)
    pipeline = create_container(read_roots=[tmp_path], write_roots=[tmp_path], local_compute=provider).pipeline
    # Both viewports intersect the same face and have distinct brightness and texture.
    pixels, face, _ = _make_synthetic_portrait(256, 512)
    pixels[:, :256] //= 2
    monkeypatch.setattr(provider.engine, "analyze", lambda _image: [face])
    image = Image.fromarray(pixels)
    path = tmp_path / "pan.png"
    image.save(path)
    preset = get_preset("natural_family").model_copy(deep=True)
    preset.adjustments.subject = ColorAdjustments(exposure=0.25)

    def subject_matte(source: np.ndarray, *, source_sha256: str | None = None) -> np.ndarray:
        np.testing.assert_array_equal(source, pixels)
        return source[..., 0].astype(np.float32) / 255.0

    monkeypatch.setattr(provider.subject_masker, "matte", subject_matte)
    for strength in (100, 25, 0):
        preset.adjustments.restore = RestoreSettings(mode="denoise", strength=strength, detail_preserve=0)
        previews = []
        for x in (0.20, 0.70, 0.20):
            preview = await pipeline.render_preview_details(
                str(path), preset, full_resolution_roi=True,
                crop_rect=PreviewCropRect(x=x, y=0.3, width=0.12, height=0.30),
            )
            previews.append(preview)
        _, exported = await pipeline.render_full_precision_pair(path, preset)
        export_view = exported.to_image()
        for preview in previews:
            assert preview.roi_box is not None
            x0, y0, w, h = preview.roi_box
            box = (x0, y0, x0 + w, y0 + h)
            np.testing.assert_array_equal(preview.before, image.crop(box))
            np.testing.assert_array_equal(preview.after, export_view.crop(box))


def test_pipeline_and_preview_accept_relight_restore_and_face_restore_layers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabling relight, restore, and face_restore must pass LayerPlan validation in preview & export."""
    import asyncio

    from PIL import Image

    from portrait_craft.core.models import ComputeMode
    from portrait_craft.core.presets import resolve_preset

    monkeypatch.setenv("PORTRAIT_CRAFT_MODELS_DIR", str(tmp_path / "models"))
    src_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    src_dir.mkdir(parents=True, exist_ok=True)
    img_u8, _face, _matte = _make_synthetic_portrait(192, 192)
    src_path = src_dir / "portrait_v42.jpg"
    Image.fromarray(img_u8).save(src_path, format="JPEG", quality=92)

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    adjustments = EditSettings(
        relight=RelightSettings(preset="soft_fill", strength=25.0, shadow_lift=12.0),
        restore=RestoreSettings(
            mode="denoise",
            strength=35.0,
            detail_preserve=45.0,
            face_restore_enabled=True,
            face_restore_fidelity=0.82,
            face_restore_strength=50.0,
        ),
    )
    preset = resolve_preset(
        "natural_family",
        adjustments=adjustments,
        create_psd=False,
        create_proof=False,
    )

    before_img, after_img, _faces, _regions = asyncio.run(
        container.pipeline.render_preview(str(src_path), preset)
    )
    assert before_img.size == after_img.size
    assert after_img.size[0] > 0

    result = asyncio.run(
        container.pipeline.process_image(
            source_path=src_path,
            output_dir=out_dir,
            preset=preset,
            compute_mode=ComputeMode.LOCAL,
        )
    )
    assert result.status == "succeeded"
    assert result.output_export_path is not None and Path(result.output_export_path).is_file()
    layer_kinds = {layer.kind for layer in result.layers}
    assert {"relight", "restore", "face_restore"}.issubset(layer_kinds)


def test_asset_map_cache_self_heals_corrupted_npz_and_writes_atomically(tmp_path: Path) -> None:
    """Corrupted .npz (BadZipFile CRC-32 / zlib error) must self-heal as cache miss instead of 500."""
    import zipfile
    import zlib

    from portrait_craft.ai_runtime.cache import AssetMapCache

    cache = AssetMapCache(cache_dir=tmp_path / "cache")
    sha = "a" * 64
    key = cache.make_key(sha, "depth", "depth-anything-v2-base-fp16", "256x256")
    disk_path = cache._disk_path(key)
    assert disk_path is not None
    disk_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Atomic write leaves no lingering .tmp.npz files
    valid_arr = np.linspace(0.0, 1.0, 256, dtype=np.float32).reshape(16, 16)
    cache.put(sha, "depth", "depth-anything-v2-base-fp16", {"depth": valid_arr}, variant="256x256")
    assert disk_path.is_file()
    assert not list(disk_path.parent.glob("*.tmp.npz"))

    # 2. Corrupt deflate payload bytes -> triggers zlib.error / BadZipFile -> self-heals & unlinks
    cache.clear(include_disk=False)
    raw_bytes = bytearray(disk_path.read_bytes())
    assert len(raw_bytes) > 64
    for offset in range(len(raw_bytes) // 3, len(raw_bytes) // 3 + 16):
        raw_bytes[offset] ^= 0xFF
    disk_path.write_bytes(bytes(raw_bytes))

    with (
        pytest.raises((zipfile.BadZipFile, zlib.error, OSError, ValueError, EOFError)),
        np.load(disk_path, allow_pickle=False) as loaded,
    ):
        _ = [np.array(loaded[name], copy=True) for name in loaded.files]

    assert cache.get(sha, "depth", "depth-anything-v2-base-fp16", "256x256") is None
    assert not disk_path.exists()

    # 3. Uncompressed .npz with flipped payload byte -> triggers zipfile.BadZipFile (Bad CRC-32)
    np.savez(disk_path, depth=valid_arr)
    stored_bytes = bytearray(disk_path.read_bytes())
    stored_bytes[len(stored_bytes) // 2] ^= 0xFF
    disk_path.write_bytes(bytes(stored_bytes))

    with pytest.raises(zipfile.BadZipFile), np.load(disk_path, allow_pickle=False) as loaded:
        _ = np.array(loaded["depth"], copy=True)

    assert cache.get(sha, "depth", "depth-anything-v2-base-fp16", "256x256") is None
    assert not disk_path.exists()

    # 4. Subsequent put() + cold disk get() succeeds cleanly
    cache.put(sha, "depth", "depth-anything-v2-base-fp16", {"depth": valid_arr}, variant="256x256")
    cache.clear(include_disk=False)
    recovered = cache.get(sha, "depth", "depth-anything-v2-base-fp16", "256x256")
    assert recovered is not None
    np.testing.assert_allclose(recovered["depth"], valid_arr)

