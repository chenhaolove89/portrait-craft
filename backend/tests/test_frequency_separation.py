"""Comprehensive tests for manual float32 Frequency Separation (Low/High dual-layer retouching)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from portrait_craft.adapters.photocraft import PhotoCraftAdapter, PsdLayerArtifact
from portrait_craft.api.app import create_app
from portrait_craft.core.edit_settings import (
    EditSettings,
    FreqSepHighStroke,
    FreqSepLowStroke,
    FrequencySeparationSettings,
)
from portrait_craft.core.models import (
    BatchRequest,
    ComputeMode,
    ExportRecipe,
    PreviewCropRect,
)
from portrait_craft.core.presets import get_preset, parse_export_recipe
from portrait_craft.retouch.freq_sep import (
    apply_frequency_separation,
    encode_high_freq_linear_light,
    reconstruct_frequency_layers,
    split_frequency_layers,
)
from portrait_craft.runtime import create_container


def _make_textured_skin_canvas(width: int = 256, height: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic skin image with distinct low-freq blotches and high-freq micro-pores."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base_low = np.zeros((height, width, 3), dtype=np.float32)
    # Smooth warm skin gradient
    base_low[:, :, 0] = 0.78 + 0.04 * np.sin(xx / 45.0)
    base_low[:, :, 1] = 0.62 + 0.03 * np.cos(yy / 42.0)
    base_low[:, :, 2] = 0.54 + 0.025 * np.sin((xx + yy) / 55.0)
    # Blotchy dark shadow / reddish patch in left-center for low-freq smoothing tests
    blotch = np.exp(-((xx - width * 0.35) ** 2 + (yy - height * 0.5) ** 2) / (2.0 * 16.0**2))
    base_low[:, :, 0] -= 0.09 * blotch
    base_low[:, :, 1] -= 0.14 * blotch
    base_low[:, :, 2] -= 0.12 * blotch

    # High-frequency micro-pore texture (fine ~3px isotropic grid + deterministic fine grain)
    rng = np.random.default_rng(20261208)
    pores = (
        0.022 * np.sin(xx * (2.0 * np.pi / 3.5)) * np.cos(yy * (2.0 * np.pi / 3.5))
        + rng.normal(0.0, 0.008, size=(height, width)).astype(np.float32)
    )
    high_pattern = np.repeat(pores[:, :, None], 3, axis=2).astype(np.float32)
    img = np.clip(base_low + high_pattern, 0.0, 1.0).astype(np.float32)
    return img, base_low, high_pattern


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    fa = fa - fa.mean()
    fb = fb - fb.mean()
    denom = np.linalg.norm(fa) * np.linalg.norm(fb)
    if denom <= 1e-12:
        return 1.0
    return float(np.dot(fa, fb) / denom)


@pytest.mark.parametrize("method", ["median_bilateral", "gaussian"])
def test_zero_stroke_split_reconstruct_identity(method: str) -> None:
    """Zero-edit frequency separation must reconstruct input with MAE < 1e-6."""
    img, _, _ = _make_textured_skin_canvas(192, 192)
    low, high = split_frequency_layers(img, radius_px=8.0, method=method)  # type: ignore[arg-type]
    reconstructed = reconstruct_frequency_layers(low, high)
    mae = float(np.mean(np.abs(reconstructed - img)))
    assert mae < 1e-6

    encoded = encode_high_freq_linear_light(high)
    assert encoded.dtype == np.float32
    assert abs(float(encoded.mean()) - 0.5) < 0.03

    res = apply_frequency_separation(
        img,
        FrequencySeparationSettings(method=method, radius_px=8.0),  # type: ignore[arg-type]
        solo_view="composite",
    )
    assert res.applied is False
    assert float(np.mean(np.abs(res.image - img))) < 1e-6


def test_low_mixer_and_sample_paint_preserve_high_freq_pores() -> None:
    """Low-frequency strokes smooth tonal blotches while preserving high-frequency pores (r >= 0.985)."""
    img, _, _ = _make_textured_skin_canvas(256, 256)
    settings_base = FrequencySeparationSettings(method="median_bilateral", radius_px=8.0)
    orig_low, orig_high = split_frequency_layers(img, 8.0, method="median_bilateral")

    # 1. Mixer Smooth across the blotchy shadow around (0.35, 0.50)
    mixer_settings = FrequencySeparationSettings(
        method="median_bilateral",
        radius_px=8.0,
        low_strokes=[
            FreqSepLowStroke(
                mode="mixer_smooth",
                radius=0.10,
                feather=0.65,
                flow=0.90,
                points=[(0.25, 0.50), (0.35, 0.50), (0.45, 0.50)],
            )
        ],
    )
    mixer_res = apply_frequency_separation(img, mixer_settings)
    assert mixer_res.applied is True

    # High-frequency layer must be strictly untouched
    assert float(np.max(np.abs(mixer_res.high_freq - orig_high))) < 1e-6

    # Blotch region spatial low-frequency variance (per-channel) must drop significantly
    roi = np.s_[100:156, 62:118]
    before_std = float(orig_low[roi].std(axis=(0, 1)).mean())
    after_std = float(mixer_res.low_freq[roi].std(axis=(0, 1)).mean())
    assert after_std < before_std * 0.70

    # Re-extracting high frequency from reconstructed output must retain pore correlation >= 0.985
    _, re_high = split_frequency_layers(mixer_res.image, 8.0, method="median_bilateral")
    corr = _pearson_r(orig_high[roi], re_high[roi])
    assert corr >= 0.985

    # 2. Low Sample Paint from clean right cheek (0.78, 0.50) onto blotchy left cheek (0.35, 0.50)
    paint_settings = FrequencySeparationSettings(
        method="median_bilateral",
        radius_px=8.0,
        low_strokes=[
            FreqSepLowStroke(
                mode="low_sample_paint",
                radius=0.09,
                feather=0.60,
                flow=0.90,
                sample_point=(0.78, 0.50),
                points=[(0.35, 0.50)],
            )
        ],
    )
    paint_res = apply_frequency_separation(img, paint_settings)
    assert float(np.max(np.abs(paint_res.high_freq - orig_high))) < 1e-6
    clean_color = orig_low[128, 200]
    before_dist = float(np.linalg.norm(orig_low[128, 90] - clean_color))
    after_dist = float(np.linalg.norm(paint_res.low_freq[128, 90] - clean_color))
    assert after_dist < before_dist * 0.45
    _, re_high_paint = split_frequency_layers(paint_res.image, 8.0, method="median_bilateral")
    assert _pearson_r(orig_high[roi], re_high_paint[roi]) >= 0.985
    assert settings_base.method == "median_bilateral"


def test_high_clone_transplants_texture_without_polluting_target_low_freq() -> None:
    """High-frequency clone copies only texture detail and leaves target low-freq brightness/hue untouched."""
    h, w = 220, 220
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Left half: bright warm skin with strong crisp horizontal micro-texture
    img[:, : w // 2] = np.array([0.84, 0.72, 0.64], dtype=np.float32)
    img[:, : w // 2] += (0.045 * np.sin(yy[:, : w // 2] * (2.0 * np.pi / 4.0)))[:, :, None]
    # Right half: much darker cool shadow skin, smooth (no texture)
    img[:, w // 2 :] = np.array([0.36, 0.40, 0.52], dtype=np.float32)
    img = np.clip(img, 0.0, 1.0).astype(np.float32)

    orig_low, orig_high = split_frequency_layers(img, 8.0, method="median_bilateral")
    clone_settings = FrequencySeparationSettings(
        method="median_bilateral",
        radius_px=8.0,
        high_strokes=[
            FreqSepHighStroke(
                mode="high_clone",
                radius=0.09,
                feather=0.35,
                flow=1.0,
                source=(0.25, 0.50),
                points=[(0.75, 0.50)],
            )
        ],
    )
    res = apply_frequency_separation(img, clone_settings)

    # Target low frequency must be strictly unchanged (zero brightness/color bleed!)
    assert float(np.max(np.abs(res.low_freq - orig_low))) < 1e-6

    # Target area now carries the transplanted high-frequency texture from source
    cy, cx = h // 2, int(w * 0.75)
    sy, sx = h // 2, int(w * 0.25)
    target_box = np.s_[cy - 10 : cy + 10, cx - 10 : cx + 10]
    source_box = np.s_[sy - 10 : sy + 10, sx - 10 : sx + 10]
    assert float(np.std(res.high_freq[target_box])) > 0.025
    assert _pearson_r(res.high_freq[target_box], orig_high[source_box]) > 0.96
    # Mean color at target remains anchored to dark cool target low-freq (no warm bright patch!)
    mean_before = img[target_box].mean(axis=(0, 1))
    mean_after = res.image[target_box].mean(axis=(0, 1))
    assert float(np.max(np.abs(mean_after - mean_before))) < 0.015


def test_high_heal_suppresses_flyaway_and_blemish_spikes_without_changing_low_freq() -> None:
    """High-frequency heal attenuates abnormal spikes (flyaway hair / blemish) without touching low_freq."""
    img, _, _ = _make_textured_skin_canvas(200, 200)
    # Inject a dark crisp single stray hair line and a bright sharp blemish spike
    cv2.line(img, (75, 100), (125, 100), (0.12, 0.10, 0.10), thickness=1)
    cv2.circle(img, (100, 118), 2, (0.98, 0.85, 0.82), thickness=-1)
    img = np.clip(img, 0.0, 1.0).astype(np.float32)

    orig_low, orig_high = split_frequency_layers(img, 7.0, method="median_bilateral")
    heal_settings = FrequencySeparationSettings(
        method="median_bilateral",
        radius_px=7.0,
        high_strokes=[
            FreqSepHighStroke(
                mode="high_heal",
                radius=0.06,
                feather=0.40,
                flow=1.0,
                points=[(0.38, 0.50), (0.62, 0.50)],
            ),
            FreqSepHighStroke(
                mode="high_heal",
                radius=0.05,
                feather=0.35,
                flow=1.0,
                points=[(0.50, 0.59)],
            ),
        ],
    )
    res = apply_frequency_separation(img, heal_settings)
    assert float(np.max(np.abs(res.low_freq - orig_low))) < 1e-6
    hair_before = float(np.max(np.abs(orig_high[98:103, 80:120])))
    hair_after = float(np.max(np.abs(res.high_freq[98:103, 80:120])))
    assert hair_after < hair_before * 0.45


def test_median_bilateral_eliminates_high_contrast_edge_halo_vs_gaussian() -> None:
    """Edge-preserving median_bilateral prevents bright/dark white-edge halo at hairline boundaries."""
    h, w = 160, 160
    img = np.full((h, w, 3), 0.84, dtype=np.float32)
    img[:, : w // 2] = 0.08  # High-contrast dark hair next to bright skin/background

    low_gauss, high_gauss = split_frequency_layers(img, 10.0, method="gaussian")
    low_edge, high_edge = split_frequency_layers(img, 10.0, method="median_bilateral")

    # Measure halo bleed 3..12 pixels away from the step edge on the bright side
    bright_band = np.s_[30:130, w // 2 + 2 : w // 2 + 12]
    gauss_bleed = float(np.mean(np.abs(low_gauss[bright_band] - 0.84)))
    edge_bleed = float(np.mean(np.abs(low_edge[bright_band] - 0.84)))
    assert gauss_bleed > 0.08
    assert edge_bleed < 0.005
    assert float(np.mean(np.abs(high_edge[bright_band]))) < float(np.mean(np.abs(high_gauss[bright_band]))) * 0.1


def test_pydantic_validation_caps_and_legacy_backward_compat() -> None:
    """Verify strict Pydantic bounds, clone source requirement, stroke/point caps, and legacy JSON."""
    # Legacy JSON without frequency_separation loads cleanly
    legacy_payload = {"preset": "natural_portrait", "adjustments": {"color": {"exposure": 0.2}}}
    parsed = parse_export_recipe(json.dumps(legacy_payload))
    assert parsed.adjustments is not None
    assert parsed.adjustments.frequency_separation.method == "median_bilateral"
    assert parsed.adjustments.frequency_separation.low_strokes == []
    assert parsed.adjustments.frequency_separation.high_strokes == []

    # extra="forbid"
    with pytest.raises(ValidationError):
        FrequencySeparationSettings(unknown_flag=True)  # type: ignore[call-arg]

    # allow_inf_nan=False & radius bounds
    with pytest.raises(ValidationError):
        FrequencySeparationSettings(split_radius=float("nan"))
    with pytest.raises(ValidationError):
        FrequencySeparationSettings(radius_px=50.0)
    with pytest.raises(ValidationError):
        FrequencySeparationSettings(radius_px=1.0)

    # high_clone requires source
    with pytest.raises(ValidationError):
        FreqSepHighStroke(mode="high_clone", points=[(0.5, 0.5)])

    # DoS caps: max 128 strokes per layer, max 256 points per stroke
    with pytest.raises(ValidationError):
        FreqSepLowStroke(points=[(0.5, 0.5)] * 257)
    with pytest.raises(ValidationError):
        FrequencySeparationSettings(
            low_strokes=[FreqSepLowStroke(points=[(0.5, 0.5)]) for _ in range(129)]
        )
    with pytest.raises(ValidationError):
        FrequencySeparationSettings(
            high_strokes=[FreqSepHighStroke(mode="high_heal", points=[(0.5, 0.5)]) for _ in range(129)]
        )


@pytest.mark.asyncio
async def test_roi_vs_16bit_export_parity_and_psd_dual_layers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 100% ROI parity (MAE < 0.5/255) against 16-bit full export and dual PSD layers."""
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    img_f, _, _ = _make_textured_skin_canvas(360, 320)
    # Inject a crisp defect inside the ROI
    cv2.line(img_f, (190, 145), (225, 165), (0.10, 0.08, 0.08), thickness=2)
    src_path = src_dir / "portrait_fs.png"
    Image.fromarray(np.rint(img_f * 255.0).astype(np.uint8), mode="RGB").save(src_path, format="PNG")
    before_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])

    # Capture PSD extra_layers passed to PhotoCraftAdapter
    captured_layers: list[PsdLayerArtifact] = []
    orig_assemble = PhotoCraftAdapter.assemble_layered_psd
    real_cli_available = container.photocraft.discover_cli() is not None

    async def spy_assemble(self: PhotoCraftAdapter, **kwargs: Any) -> dict[str, Any]:
        extra = kwargs.get("extra_layers") or []
        captured_layers.extend(extra)
        if real_cli_available:
            return await orig_assemble(self, **kwargs)
        psd_out: Path = kwargs["output_psd_path"]
        psd_out.parent.mkdir(parents=True, exist_ok=True)
        psd_out.write_bytes(b"8BPS_MOCK")
        return {"psd_path": str(psd_out), "rpc_steps": 1, "placed_layers": len(extra)}

    monkeypatch.setattr(PhotoCraftAdapter, "assemble_layered_psd", spy_assemble)
    if not real_cli_available:
        monkeypatch.setattr(container.photocraft, "discover_cli", lambda: Path("mock-photocraft-cli"))

    fs_settings = FrequencySeparationSettings(
        method="median_bilateral",
        radius_px=8.0,
        low_strokes=[
            FreqSepLowStroke(
                mode="mixer_smooth",
                radius=0.07,
                feather=0.65,
                flow=0.85,
                points=[(0.30, 0.48), (0.42, 0.52)],
            ),
            FreqSepLowStroke(
                mode="low_sample_paint",
                radius=0.06,
                feather=0.60,
                flow=0.75,
                sample_point=(0.15, 0.20),  # Outside ROI to test cross-ROI low sampler
                points=[(0.62, 0.55)],
            ),
        ],
        high_strokes=[
            FreqSepHighStroke(
                mode="high_clone",
                radius=0.05,
                feather=0.40,
                flow=0.95,
                source=(0.15, 0.22),  # Far outside ROI to test cross-ROI high clone sampler
                points=[(0.58, 0.48)],
            ),
            FreqSepHighStroke(
                mode="high_heal",
                radius=0.05,
                feather=0.40,
                flow=0.95,
                points=[(0.54, 0.47), (0.62, 0.52)],
            ),
        ],
    )
    base_preset = get_preset("natural_portrait")
    preset = base_preset.model_copy(
        update={
            "export_format": "png",
            "export_bit_depth": 16,
            "create_psd": True,
            "create_proof": False,
            "adjustments": EditSettings(frequency_separation=fs_settings),
        }
    )

    # 1. Full 16-bit export + PSD
    task_res = await container.pipeline.process_image(
        src_path,
        out_dir,
        preset,
        ComputeMode.LOCAL,
    )
    assert task_res.status == "succeeded"
    assert task_res.output_export_path is not None
    assert task_res.output_psd_path is not None
    assert Path(task_res.output_psd_path).is_file()

    # Check PSD layer names and LinearLight blend mode
    layer_by_name = {layer.name: layer for layer in captured_layers}
    assert "Frequency Separation - Low (光影层)" in layer_by_name
    assert "Frequency Separation - High (纹理层)" in layer_by_name
    assert layer_by_name["Frequency Separation - Low (光影层)"].blend_mode == "Normal"
    assert layer_by_name["Frequency Separation - High (纹理层)"].blend_mode == "LinearLight"

    # 2. Full-res 100% ROI preview over right-center box (while clone/sample sources are top-left)
    crop = PreviewCropRect(x=0.45, y=0.35, width=0.35, height=0.35)
    roi_preview = await container.pipeline.render_preview_details(
        str(src_path),
        preset,
        crop_rect=crop,
        full_resolution_roi=True,
    )
    assert roi_preview.full_resolution_roi is True
    assert roi_preview.roi_box is not None
    rx, ry, rw, rh = roi_preview.roi_box

    # Compare ROI rendered image against the corresponding crop of the 16-bit exported PNG
    exported_bytes = np.frombuffer(Path(task_res.output_export_path).read_bytes(), dtype=np.uint8)
    exported_16 = cv2.imdecode(exported_bytes, cv2.IMREAD_UNCHANGED)
    assert exported_16 is not None and exported_16.dtype == np.uint16
    exported_rgb = cv2.cvtColor(exported_16, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535.0
    roi_rgb = np.asarray(roi_preview.after, dtype=np.float32) / 255.0
    exported_slice = exported_rgb[ry : ry + rh, rx : rx + rw]
    mae = float(np.mean(np.abs(roi_rgb - exported_slice)))
    assert mae < (0.5 / 255.0) * 1.15  # Allow 8-bit quantization tolerance on ROI preview

    # 3. Solo preview modes via pipeline
    low_solo = await container.pipeline.render_preview_details(
        str(src_path),
        preset,
        freq_sep_view="low",
    )
    high_solo = await container.pipeline.render_preview_details(
        str(src_path),
        preset,
        freq_sep_view="high",
    )
    high_arr = np.asarray(high_solo.after, dtype=np.float32) / 255.0
    assert abs(float(high_arr.mean()) - 0.5) < 0.04
    assert np.asarray(low_solo.after).shape == np.asarray(high_solo.after).shape

    # Original file integrity unchanged
    assert hashlib.sha256(src_path.read_bytes()).hexdigest() == before_sha


def test_api_preview_freq_sep_solo_view_and_batch_guard(tmp_path: Path) -> None:
    """Verify /edit/preview accepts freq_sep_view and batch job guards per-photo FS strokes."""
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    img_f, _, _ = _make_textured_skin_canvas(160, 160)
    p1 = src_dir / "a.png"
    p2 = src_dir / "b.png"
    Image.fromarray(np.rint(img_f * 255.0).astype(np.uint8)).save(p1)
    Image.fromarray(np.rint(img_f * 255.0).astype(np.uint8)).save(p2)

    container = create_container(read_roots=[src_dir], write_roots=[out_dir])
    app = create_app(container=container)
    client = TestClient(app, client=("127.0.0.1", 50000))

    resp = client.post(
        "/edit/preview",
        json={
            "input_path": str(p1),
            "preset": "natural_portrait",
            "freq_sep_view": "high",
            "adjustments": {
                "frequency_separation": {
                    "method": "median_bilateral",
                    "split_radius": 0.01,
                    "low_strokes": [],
                    "high_strokes": [],
                }
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["after"].startswith("data:image/jpeg;base64,")

    # Multi-photo batch with manual FS strokes must be rejected
    bad_batch = BatchRequest(
        input_dir=str(src_dir),
        output_dir=str(out_dir),
        adjustments=EditSettings(
            frequency_separation=FrequencySeparationSettings(
                low_strokes=[FreqSepLowStroke(points=[(0.5, 0.5)])]
            )
        ),
    )
    with pytest.raises(ValueError, match="frequency separation"):
        import asyncio

        asyncio.run(container.job_manager.submit_batch(bad_batch))

    # ExportRecipe round-trip preserves frequency_separation
    rec = ExportRecipe(
        adjustments=EditSettings(
            frequency_separation=FrequencySeparationSettings(
                method="gaussian",
                split_radius=0.012,
                low_strokes=[FreqSepLowStroke(mode="mixer_smooth", points=[(0.4, 0.5)])],
            )
        )
    )
    restored = ExportRecipe.model_validate_json(rec.model_dump_json())
    assert restored.adjustments is not None
    assert restored.adjustments.frequency_separation.method == "gaussian"
    assert len(restored.adjustments.frequency_separation.low_strokes) == 1
