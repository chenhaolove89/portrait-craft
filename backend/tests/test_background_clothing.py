"""Semantic clothing, protected background blur, and precision regressions."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

import portrait_craft.retouch.clothing as clothing_module
from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings, HueBand
from portrait_craft.core.framing import Frame, Framing
from portrait_craft.core.models import ComputeMode, FaceDetectionSummary, RetouchStrengths
from portrait_craft.core.pipeline import (
    RetouchPipeline,
    _clothing_coverage,
    _clothing_preview_mask,
)
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.adjustments import (
    apply_adjustments,
    apply_adjustments_float,
)
from portrait_craft.retouch.clothing import (
    MediaPipeClothingSegmenter,
    SemanticMatte,
    refine_semantic_matte,
)
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


def _never_segment(_: np.ndarray) -> np.ndarray:
    raise AssertionError("A neutral or unavailable mask must not invoke segmentation")


def _rectangular_matte(width: int, height: int) -> np.ndarray:
    matte = np.zeros((height, width), dtype=np.float32)
    matte[:, : width // 2] = 1
    return matte


def test_background_blur_preserves_person_and_softens_only_background() -> None:
    rng = np.random.default_rng(42)
    source = rng.integers(0, 256, size=(420, 900, 3), dtype=np.uint8)
    matte = _rectangular_matte(900, 420)
    settings = EditSettings(background_blur=0.75)
    output = np.asarray(apply_adjustments(Image.fromarray(source), settings, lambda _: matte))
    np.testing.assert_array_equal(output[:, :450], source[:, :450])
    assert not np.array_equal(output[:, 500:], source[:, 500:])
    # A strip near the center of a tile must not reveal the tiling implementation.
    assert float(output[185:205, 700:800].std()) < float(source[185:205, 700:800].std())


def test_float_blur_preserves_every_protected_source_level() -> None:
    source = np.random.default_rng(14).random((70, 90, 3), dtype=np.float32)
    matte = _rectangular_matte(90, 70)
    output = apply_adjustments_float(
        source, EditSettings(background_blur=0.5), lambda _: matte
    )
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output[:, :45], source[:, :45])
    assert not np.array_equal(output[20, 80], source[20, 80])


def test_clothing_tone_and_hsl_only_change_class_four_matte() -> None:
    source = np.full((64, 96, 3), (175, 75, 40), dtype=np.uint8)
    source[:, 48:] = (50, 100, 220)
    matte = np.zeros((64, 96), dtype=np.float32)
    matte[:, 48:] = 1
    settings = EditSettings(clothing=ColorAdjustments(
        exposure=0.6,
        hsl={"blue": HueBand(hue=25, saturation=0.15)},
    ))
    output = np.asarray(apply_adjustments(
        Image.fromarray(source), settings, _never_segment,
        clothing_matte=lambda _: matte,
    ))
    np.testing.assert_array_equal(output[:, :48], source[:, :48])
    assert np.abs(output[:, 48:].astype(int) - source[:, 48:]).mean() > 15


def test_clothing_float_keeps_untouched_samples_and_is_visually_equivalent() -> None:
    pixels = np.arange(64 * 96 * 3, dtype=np.uint32).reshape(64, 96, 3) % 65536
    source = pixels.astype(np.float32) / 65535
    matte = np.zeros((64, 96), dtype=np.float32)
    matte[:, 48:] = 1
    settings = EditSettings(clothing=ColorAdjustments(exposure=0.45, saturation=0.15))
    floating = apply_adjustments_float(
        source, settings, _never_segment, clothing_matte=lambda _: matte
    )
    legacy = np.asarray(apply_adjustments(
        Image.fromarray((pixels // 257).astype(np.uint8)), settings, _never_segment,
        clothing_matte=lambda _: matte,
    ), dtype=np.float32) / 255
    np.testing.assert_array_equal(floating[:, :48], source[:, :48])
    assert float(np.max(np.abs(floating - legacy))) <= 2 / 255


def test_neutral_and_missing_clothing_masks_are_safe_no_ops() -> None:
    source = Image.new("RGB", (40, 32), (20, 120, 170))
    assert apply_adjustments(
        source, EditSettings(), _never_segment, clothing_matte=_never_segment
    ) is source
    pixels = np.full((32, 40, 3), 0.371, dtype=np.float32)
    assert apply_adjustments_float(
        pixels, EditSettings(), _never_segment, clothing_matte=_never_segment
    ) is pixels
    result = apply_adjustments(
        source,
        EditSettings(clothing=ColorAdjustments(exposure=1)),
        _never_segment,
        clothing_matte=lambda _: None,
    )
    np.testing.assert_array_equal(np.asarray(result), np.asarray(source))


def test_background_blur_does_not_invoke_clothing_model() -> None:
    source = Image.new("RGB", (40, 32), (20, 120, 170))
    matte = np.ones((32, 40), dtype=np.float32)
    result = apply_adjustments(
        source, EditSettings(background_blur=0.5), lambda _: matte,
        clothing_matte=_never_segment,
    )
    np.testing.assert_array_equal(np.asarray(result), np.asarray(source))


def test_legacy_edit_settings_receive_neutral_semantic_controls() -> None:
    legacy = EditSettings.model_validate({"background": {"exposure": 0.2}})
    assert legacy.background_blur == 0
    assert legacy.clothing == ColorAdjustments()
    assert EditSettings.model_validate(legacy.model_dump(mode="json")) == legacy
    with pytest.raises(ValueError):
        EditSettings.model_validate({"background_blur": 1.1})


def test_semantic_refinement_uses_clothes_not_accessories_and_restores_size() -> None:
    confidence = np.zeros((6, 8, 8), dtype=np.float32)
    confidence[0] = 1
    category = np.zeros((8, 8), dtype=np.uint8)
    confidence[0, :, 4:] = 0
    confidence[4, :, 4:] = 1
    category[:, 4:] = 4
    image = np.full((16, 20, 3), (100, 115, 120), dtype=np.uint8)
    matte = refine_semantic_matte(image, confidence, category, output_size=(48, 32))
    assert matte.clothing.shape == matte.person.shape == (32, 48)
    assert matte.clothing.dtype == matte.person.dtype == np.float32
    assert 0.4 < matte.clothing_coverage < 0.6
    np.testing.assert_array_equal(matte.clothing[:, :10], 0)
    assert float(matte.clothing[:, 36:].mean()) > 0.99

    category[:] = 5
    confidence[:] = 0
    confidence[5] = 1
    accessories = refine_semantic_matte(image, confidence, category)
    assert accessories.clothing_coverage == 0
    np.testing.assert_array_equal(accessories.clothing, 0)
    np.testing.assert_array_equal(accessories.person, 1)


class _ArrayView:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def numpy_view(self) -> np.ndarray:
        return self.array


class _FakeSegmenterTask:
    def __init__(self) -> None:
        self.confidence = np.zeros((6, 8, 8), dtype=np.float32)
        self.confidence[4] = 1
        self.category = np.full((8, 8), 4, dtype=np.uint8)
        self.inputs: list[Any] = []
        self.close_calls = 0

    def segment(self, image: Any) -> Any:
        self.inputs.append(image)
        return SimpleNamespace(
            confidence_masks=[_ArrayView(mask) for mask in self.confidence],
            category_mask=_ArrayView(self.category),
        )

    def close(self) -> None:
        self.close_calls += 1


def test_model_adapter_lazy_loads_six_classes_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _FakeSegmenterTask()
    options_seen = []
    creations = []

    class _FakeFactory:
        @staticmethod
        def create_from_options(options: Any) -> _FakeSegmenterTask:
            options_seen.append(options)
            creations.append(task)
            return task

    from mediapipe.tasks.python import vision

    monkeypatch.setattr(vision, "ImageSegmenter", _FakeFactory)
    model_path = tmp_path / "衣物模型.tflite"
    model_path.write_bytes(b"synthetic test model; native inference is covered separately")
    segmenter = MediaPipeClothingSegmenter(model_path)
    image = np.full((32, 48, 3), (40, 80, 120), dtype=np.uint8)
    matte = segmenter.matte(image)
    second = segmenter.matte(image)
    assert matte.clothing.shape == second.clothing.shape == (32, 48)
    assert matte.clothing_coverage == 1
    assert len(creations) == 1
    assert len(task.inputs) == 2
    assert options_seen[0].base_options.model_asset_buffer == model_path.read_bytes()
    assert options_seen[0].output_category_mask is True
    assert options_seen[0].output_confidence_masks is True
    segmenter.close()
    segmenter.close()
    assert task.close_calls == 1


_CLOTHING_MODEL_DIR = Path(clothing_module.__file__).resolve().parent.parent / "models"


def test_bundled_model_notices_and_manifest_present() -> None:
    assert "Apache License" in (_CLOTHING_MODEL_DIR / "Apache-2.0.txt").read_text(encoding="utf-8")
    notice = (_CLOTHING_MODEL_DIR / "NOTICE.md").read_text(encoding="utf-8")
    assert "class indices 0–5" in notice
    assert "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0" in notice
    readme = (_CLOTHING_MODEL_DIR / "README.md").read_text(encoding="utf-8")
    assert "pose_landmarker_full.task" in readme
    assert "selfie_multiclass_256x256.tflite" in readme


@pytest.mark.skipif(
    not (_CLOTHING_MODEL_DIR / "selfie_multiclass_256x256.tflite").is_file()
    or not (_CLOTHING_MODEL_DIR / "multiclass-segmentation-model-card.pdf").is_file(),
    reason="Optional MediaPipe Selfie Multiclass weights/model-card are not downloaded locally.",
)
def test_bundled_model_hash_license_and_model_card() -> None:
    models = _CLOTHING_MODEL_DIR
    model = models / "selfie_multiclass_256x256.tflite"
    assert sha256(model.read_bytes()).hexdigest() == (
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
    )
    assert (models / "multiclass-segmentation-model-card.pdf").read_bytes().startswith(b"%PDF")
    assert "Apache License" in (models / "Apache-2.0.txt").read_text(encoding="utf-8")
    assert "class indices 0–5" in (models / "NOTICE.md").read_text(encoding="utf-8")


async def test_missing_clothing_model_does_not_disable_unrelated_features(tmp_path: Path) -> None:
    provider = LocalComputeProvider(
        face_analyzer=_NoFaces(),
        body_analyzer=StaticBodyAnalyzer(),
        clothing_segmenter=MediaPipeClothingSegmenter(tmp_path / "missing.tflite"),
    )
    health = await provider.healthcheck()
    assert health["status"] == "ready"
    assert health["subject_segmentation"] is True
    assert health["clothing_segmentation"] is False


class _NoFaces(FaceAnalyzer):
    name = "semantic-test-no-faces"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return []


class _StubClothingSegmenter:
    available = True

    def __init__(self, matte: np.ndarray) -> None:
        self._matte = matte
        self.calls = 0

    def matte(self, image: np.ndarray) -> SemanticMatte:
        self.calls += 1
        return SemanticMatte(
            clothing=self._matte,
            person=np.ones_like(self._matte),
            clothing_coverage=float(
                np.count_nonzero(self._matte >= 0.35) / self._matte.size
            ),
        )


@pytest.mark.parametrize("present", [True, False])
async def test_neutral_clothing_inspector_is_on_demand_and_cached(tmp_path: Path, present: bool) -> None:
    source = tmp_path / "shirt.png"
    Image.new("RGB", (48, 32), (90, 120, 160)).save(source)
    matte = np.zeros((32, 48), dtype=np.float32)
    if present:
        matte[:, 24:] = 1
    segmenter = _StubClothingSegmenter(matte)
    pipeline = create_container(
        read_roots=[tmp_path], write_roots=[tmp_path / "output"],
        local_compute=LocalComputeProvider(
            face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer(), clothing_segmenter=segmenter,
        ),
    ).pipeline
    preset = get_preset("natural_family").model_copy(update={"adjustments": EditSettings()})
    plain = await pipeline.render_preview_details(str(source), preset, include_semantic_mask=False)
    assert plain.clothing_coverage is None and plain.clothing_mask is None and segmenter.calls == 0
    for exposure in (0.0, 0.1, 0.0):
        preset.adjustments.clothing.exposure = exposure
        result = await pipeline.render_preview_details(
            str(source), preset, include_semantic_mask=False, include_clothing_mask=True,
        )
        assert result.clothing_coverage == (0.5 if present else 0.0)
        assert result.clothing_mask is not None
        if not exposure:
            np.testing.assert_array_equal(np.asarray(plain.after), np.asarray(result.after))
    assert segmenter.calls == 1


async def test_precision_pipeline_reports_clothing_coverage_and_layer() -> None:
    matte = np.zeros((32, 48), dtype=np.float32)
    matte[:, 24:] = 1
    segmenter = _StubClothingSegmenter(matte)
    provider = LocalComputeProvider(
        face_analyzer=_NoFaces(),
        body_analyzer=StaticBodyAnalyzer(),
        clothing_segmenter=segmenter,
    )
    pipeline = object.__new__(RetouchPipeline)
    pipeline.local_compute = provider
    pixels = np.arange(32 * 48 * 3, dtype=np.uint32).reshape(32, 48, 3) % 65536
    source = pixels.astype(np.float32) / 65535
    preset = get_preset("natural_family").model_copy(update={
        "strengths": RetouchStrengths(
            skin_smoothing=0, blemish_removal=0, under_eye_cleanup=0,
            dodge_burn=0, warmth_shift=0, highlight_recovery=0, shadow_lift=0,
            preserve_texture=1,
        ),
        "adjustments": EditSettings(clothing=ColorAdjustments(exposure=0.4)),
    })
    results: list[SemanticMatte] = []
    adjusted, layers = await pipeline._render_precision(
        provider, WorkingImage(source), preset, FaceDetectionSummary(), results
    )
    assert segmenter.calls == len(results) == 1
    assert results[0].clothing_coverage == 0.5
    np.testing.assert_array_equal(adjusted.rgb[:, :24], source[:, :24])
    assert any(layer.kind == "clothing_color" for layer in layers)

    overlay = _clothing_preview_mask(
        matte, Frame.create((48, 32), Framing(rotation=90, aspect_ratio="1:1"))
    )
    assert overlay.mode == "RGBA"
    assert overlay.size == (32, 32)
    assert overlay.getchannel("A").getextrema()[1] > 0
    cropped = np.zeros_like(matte)
    cropped[:, 8:16] = 1
    assert _clothing_coverage(
        cropped, Frame.create((48, 32), Framing(aspect_ratio="1:1"))
    ) == 0.25


async def test_export_warns_when_cropping_removes_all_clothing(tmp_path: Path) -> None:
    source = tmp_path / "portrait.png"
    Image.new("RGB", (48, 32), (90, 120, 160)).save(source)
    matte = np.zeros((32, 48), dtype=np.float32)
    matte[:, 40:] = 1
    output = tmp_path / "output"
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[output],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=LocalComputeProvider(
            face_analyzer=_NoFaces(),
            body_analyzer=StaticBodyAnalyzer(),
            clothing_segmenter=_StubClothingSegmenter(matte),
        ),
    )
    preset = get_preset("natural_family").model_copy(update={
        "create_psd": False,
        "create_proof": False,
        "adjustments": EditSettings(
            clothing=ColorAdjustments(exposure=0.4),
            framing=Framing(aspect_ratio="1:1"),
        ),
    })
    result = await container.pipeline.process_image(source, output, preset, ComputeMode.LOCAL)
    assert result.status == "succeeded"
    assert Path(result.output_export_path).is_file()
    assert any("No reliable clothing region detected" in warning for warning in result.warnings)
