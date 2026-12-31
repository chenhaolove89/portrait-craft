"""3D LUT parsing, asset persistence, interpolation, and pipeline regressions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.edit_settings import EditSettings, LutSettings
from portrait_craft.core.luts import LutLibrary, apply_lut_float, parse_cube
from portrait_craft.core.models import ComputeMode, FaceDetectionSummary, RetouchStrengths
from portrait_craft.core.pipeline import RetouchPipeline
from portrait_craft.core.precision import WorkingImage, save_working_image
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.adjustments import apply_adjustments, apply_adjustments_float
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container

IDENTITY_CUBE = """TITLE "Identity"
LUT_3D_SIZE 2
DOMAIN_MIN 0 0 0
DOMAIN_MAX 1 1 1
0 0 0
1 0 0
0 1 0
1 1 0
0 0 1
1 0 1
0 1 1
1 1 1
"""


def _never_segment(_: np.ndarray) -> np.ndarray:
    raise AssertionError("A global LUT must not invoke semantic segmentation")


def test_identity_interpolation_is_red_fastest_and_uses_float_samples() -> None:
    lut = parse_cube(IDENTITY_CUBE)
    source = np.array([[[0.25, 0.5, 0.75], [0.1, 0.9, 0.2]]], dtype=np.float32)
    np.testing.assert_allclose(apply_lut_float(source, lut), source, atol=1e-6)
    ranged = parse_cube(IDENTITY_CUBE.replace(
        "DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1",
        "LUT_3D_INPUT_RANGE -1 -1 -1 1 1 1",
    ))
    # The input range changes sampling coordinates; it does not remap output RGB.
    np.testing.assert_allclose(apply_lut_float(source, ranged), (source + 1) / 2, atol=1e-6)


def test_lut_strength_blends_exact_source_samples_and_preserves_uint8_identity() -> None:
    red = parse_cube("LUT_3D_SIZE 2\n" + "1 0 0\n" * 8)
    source = np.array([[[0.2, 0.4, 0.6], [0.1234, 0.5678, 0.8765]]], dtype=np.float32)
    np.testing.assert_allclose(apply_lut_float(source, red, 0.5)[0, 0], [0.6, 0.2, 0.3])
    settings = EditSettings(lut=LutSettings(asset_id="0" * 64, strength=0.5))
    floating = apply_adjustments_float(source, settings, _never_segment, lut=red)
    assert floating.dtype == np.float32
    assert floating[0, 1, 0] != np.float32(round(float(source[0, 1, 0]) * 255) / 255)
    with pytest.raises(ValueError, match="validated 3D LUT"):
        apply_adjustments_float(source, settings, _never_segment)

    identity = parse_cube(IDENTITY_CUBE)
    pixels = np.arange(16 * 32 * 3, dtype=np.uint8).reshape(16, 32, 3)
    output = apply_adjustments(
        Image.fromarray(pixels),
        EditSettings(lut=LutSettings(asset_id="0" * 64)), _never_segment, lut=identity,
    )
    np.testing.assert_array_equal(np.asarray(output), pixels)


@pytest.mark.parametrize("content, message", [
    ("LUT_1D_SIZE 16\n0 0 0\n", "Only 3D"),
    ("0 0 0\n", "no LUT_3D_SIZE"),
    (IDENTITY_CUBE.strip().rsplit("\n", 1)[0], "Expected 8"),
    (IDENTITY_CUBE.replace("LUT_3D_SIZE 2", "LUT_3D_SIZE 65"), "between 2 and 64"),
    (IDENTITY_CUBE.replace("1 0 0", "nan 0 0", 1), "finite"),
    (IDENTITY_CUBE + "DOMAIN_MIN 0 0 0\n", "only once"),
    ("LUT_3D_SIZE 2\nUNKNOWN_DIRECTIVE 1\n", "Unsupported"),
])
def test_invalid_cube_content_is_rejected(content: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_cube(content)


def test_asset_library_persists_hash_addressed_files_and_blocks_path_traversal(tmp_path: Path) -> None:
    library = LutLibrary(tmp_path / "managed" / "luts")
    assert library.list() == []
    asset = library.import_cube(IDENTITY_CUBE, "  婚礼中性色  ")
    assert asset.name == "婚礼中性色"
    assert len(asset.id) == 64
    assert library.import_cube(IDENTITY_CUBE, "Duplicate").id == asset.id
    restored = LutLibrary(tmp_path / "managed" / "luts")
    assert restored.list()[0].size == 2
    assert restored.get(asset.id).title == "Identity"
    with pytest.raises(ValueError, match="SHA-256"):
        restored.get("../outside.cube")
    with pytest.raises(FileNotFoundError, match="not installed"):
        restored.get("0" * 64)
    assert restored.delete(asset.id) is True
    assert restored.delete(asset.id) is False
    assert restored.list() == []


class _NoFaces(FaceAnalyzer):
    name = "lut-test-no-faces"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return []


async def test_precision_pipeline_applies_selected_lut_and_records_layer(tmp_path: Path) -> None:
    library = LutLibrary(tmp_path / "luts")
    asset = library.import_cube("LUT_3D_SIZE 2\n" + "1 0 0\n" * 8, "Red test")
    provider = LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer())
    pipeline = object.__new__(RetouchPipeline)
    pipeline.local_compute = provider
    pipeline.lut_library = library
    source = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)
    preset = get_preset("natural_family").model_copy(update={
        "strengths": RetouchStrengths(
            skin_smoothing=0, blemish_removal=0, under_eye_cleanup=0, dodge_burn=0,
            warmth_shift=0, highlight_recovery=0, shadow_lift=0, preserve_texture=1,
        ),
        "adjustments": EditSettings(lut=LutSettings(asset_id=asset.id, strength=0.5)),
    })
    adjusted, layers = await pipeline._render_precision(
        provider, WorkingImage(source), preset, FaceDetectionSummary(),
    )
    np.testing.assert_allclose(adjusted.rgb[0, 0], [0.6, 0.2, 0.3])
    assert any(layer.kind == "creative_lut" and layer.opacity == 0.5 for layer in layers)


async def test_selected_lut_changes_real_sixteen_bit_tiff_export(tmp_path: Path) -> None:
    library = LutLibrary(tmp_path / "luts")
    asset = library.import_cube("LUT_3D_SIZE 2\n" + "1 0 0\n" * 8, "Red export")
    pixels = np.array(
        [[[12349, 34567, 54321], [65535, 32768, 257], [13107, 8738, 43690]]],
        dtype=np.uint16,
    )
    source = tmp_path / "source.tiff"
    save_working_image(
        WorkingImage(pixels.astype(np.float32) / 65535), source,
        export_format="tiff", bit_depth=16,
    )
    provider = LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer())
    container = create_container(
        read_roots=[tmp_path], write_roots=[tmp_path / "output"],
        local_compute=provider, asset_dir=library.root,
    )
    preset = get_preset("natural_family").model_copy(update={
        "strengths": RetouchStrengths(
            skin_smoothing=0, blemish_removal=0, under_eye_cleanup=0, dodge_burn=0,
            warmth_shift=0, highlight_recovery=0, shadow_lift=0, preserve_texture=1,
        ),
        "adjustments": EditSettings(lut=LutSettings(asset_id=asset.id, strength=0.5)),
        "export_format": "tiff", "export_bit_depth": 16,
        "create_psd": False, "create_proof": False,
    })

    result = await container.pipeline.process_image(
        source, tmp_path / "output", preset, ComputeMode.LOCAL,
    )

    expected = pixels.astype(np.float32)
    expected[:, :, 0] += (65535 - expected[:, :, 0]) * 0.5
    expected[:, :, 1:] *= 0.5
    actual = tifffile.imread(result.output_export_path)
    assert actual.dtype == np.uint16
    np.testing.assert_allclose(actual, np.rint(expected), atol=1)
    assert np.any(actual % 257 != 0)
    assert any(layer.kind == "creative_lut" for layer in result.layers)


def test_lut_api_validates_imports_recipe_references_and_deletion(tmp_path: Path) -> None:
    client = TestClient(
        create_app(container=create_container(asset_dir=tmp_path / "luts")),
        client=("127.0.0.1", 50000),
    )
    assert client.get("/assets/luts").json() == []
    assert client.post("/assets/luts", json={"content": "not a cube"}).status_code == 422
    response = client.post("/assets/luts", json={"content": IDENTITY_CUBE, "name": "API identity"})
    assert response.status_code == 201
    asset = response.json()
    assert client.get("/assets/luts").json() == [asset]
    missing = {
        "adjustments": {"lut": {"asset_id": "0" * 64, "strength": 1}},
    }
    assert client.post("/edit/recipe", json=missing).status_code == 422
    assert client.delete("/assets/luts/not-a-digest").status_code == 422
    assert client.delete(f"/assets/luts/{asset['id']}").json() == {"deleted": True}
    assert client.get("/assets/luts").json() == []


@pytest.mark.parametrize("strength", [0, 0.75, 1])
def test_lut_strips_respect_channel_order_clipping_and_non_finite_input(strength: float) -> None:
    from dataclasses import replace

    values = np.random.default_rng(132).uniform(-0.02, 1.02, (169, 1461, 3)).astype(np.float32)
    src = values[:, ::-1]
    src[127:130, 41:44] = (1, 0, 0.5)
    src.setflags(write=False)
    lut = parse_cube(IDENTITY_CUBE)
    shifted = lut.table[..., [1, 2, 0]]
    transformed = replace(lut, table=shifted)
    before = src.clip(0, 1)
    expected = before + (before[..., [1, 2, 0]] - before) * strength
    result = apply_lut_float(src, transformed, strength=strength)
    assert result.dtype == np.float32 and not np.shares_memory(result, src)
    np.testing.assert_allclose(result, expected, atol=3e-7)
    for invalid in [np.nan, np.inf, -np.inf]:
        data = src.copy()
        data[-1, -1, -1] = invalid
        with pytest.raises(ValueError, match="finite"):
            apply_lut_float(data, transformed, strength=strength)


@pytest.mark.parametrize("accelerated", [True, False])
def test_metal_lut_uses_validated_tiles_and_can_fall_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch, accelerated: bool,
) -> None:
    from types import SimpleNamespace

    from portrait_craft.core import luts, metal_lut

    src = np.random.default_rng(77).uniform(-0.2, 1.2, (263, 256, 3)).astype(np.float32)[:, ::-1]
    lut = parse_cube(IDENTITY_CUBE)
    calls = []

    def dispatch(image, cube, strength):
        calls.append(strength)
        assert image.dtype == np.float32 and image.flags.c_contiguous
        np.testing.assert_array_equal(image, src.clip(0, 1))
        assert cube is lut
        return np.full_like(image, 0.25) if accelerated else None

    monkeypatch.setattr(luts, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(metal_lut, "try_metal_lut", dispatch)
    actual = apply_lut_float(src, lut, 0.63)
    expected = np.full_like(src, 0.25) if accelerated else luts._apply_lut_cpu(src, lut, 0.63)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(apply_lut_float(src, lut, 0), src.clip(0, 1))
    src[-1, -1, -1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        apply_lut_float(src, lut)
    assert calls == [0.63]
