"""Synthetic numerical tests for replaceable reference-image color matching."""

from __future__ import annotations

import numpy as np
from PIL import Image

from portrait_craft.core.models import ColorMatchSettings
from portrait_craft.retouch.color_match import prepare_color_match
from portrait_craft.retouch.tonal_math import rgb_to_lab


def _solid(color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (48, 32), color)


def _settings(reference: str = "reference.jpg", **updates: object) -> ColorMatchSettings:
    values: dict[str, object] = {
        "reference_path": reference,
        "strength": 1.0,
        "protect_skin": False,
    }
    values.update(updates)
    return ColorMatchSettings.model_validate(values)


def test_reinhard_transfer_strength_and_zero_noop() -> None:
    target = _solid((70, 110, 150))
    reference = _solid((190, 120, 80))

    matched = prepare_color_match(reference, _settings()).apply(target)
    np.testing.assert_allclose(np.asarray(matched), np.asarray(reference), atol=2)

    unchanged = prepare_color_match(reference, _settings(strength=0.0)).apply(target)
    np.testing.assert_array_equal(np.asarray(unchanged), np.asarray(target))

    partial = prepare_color_match(reference, _settings(strength=0.5)).apply(target)
    assert not np.array_equal(np.asarray(partial), np.asarray(target))
    assert not np.array_equal(np.asarray(partial), np.asarray(matched))


def test_skin_mask_preserves_protected_pixels() -> None:
    target = _solid((70, 110, 150))
    reference = _solid((190, 120, 80))
    skin_mask = np.zeros((target.height, target.width), dtype=np.float32)
    skin_mask[8:24, 12:36] = 1.0

    matched = prepare_color_match(reference, _settings(protect_skin=True)).apply(
        target,
        skin_mask=skin_mask,
    )
    pixels = np.asarray(matched)
    np.testing.assert_array_equal(pixels[8:24, 12:36], np.asarray(target)[8:24, 12:36])
    np.testing.assert_allclose(pixels[0, 0], np.asarray(reference)[0, 0], atol=2)


def test_optional_histogram_matching_aligns_lab_quantiles() -> None:
    ramp = np.linspace(0.0, 1.0, 64, dtype=np.float32)[None, :, None]
    target_array = np.concatenate(
        (
            20 + 180 * ramp,
            40 + 100 * ramp,
            220 - 140 * ramp,
        ),
        axis=2,
    )
    target_array = np.repeat(target_array, 64, axis=0).astype(np.uint8)
    reference_ramp = ramp**2
    reference_array = np.concatenate(
        (
            30 + 120 * reference_ramp,
            150 - 80 * reference_ramp,
            60 + 160 * reference_ramp,
        ),
        axis=2,
    )
    reference_array = np.repeat(reference_array, 64, axis=0).astype(np.uint8)
    target = Image.fromarray(target_array)
    reference = Image.fromarray(reference_array)

    matched = prepare_color_match(reference, _settings(histogram_match=True)).apply(target)
    reinhard = prepare_color_match(reference, _settings(histogram_match=False)).apply(target)
    assert not np.array_equal(np.asarray(matched), np.asarray(reinhard))

    quantiles = np.linspace(0.0, 1.0, 17)
    matched_lab = rgb_to_lab(np.asarray(matched)).reshape(-1, 3)
    reference_lab = rgb_to_lab(np.asarray(reference)).reshape(-1, 3)
    matched_quantiles = np.quantile(matched_lab, quantiles, axis=0)
    reference_quantiles = np.quantile(reference_lab, quantiles, axis=0)
    assert np.mean(np.abs(matched_quantiles - reference_quantiles)) < 8.0


def test_strength_and_mask_validation() -> None:
    target = _solid((70, 110, 150))
    reference = _solid((190, 120, 80))
    prepared = prepare_color_match(reference, _settings())

    try:
        prepared.transform.apply(target, strength=1.1)
        raise AssertionError("Expected strength validation to fail")
    except ValueError as exc:
        assert "between 0 and 1" in str(exc)

    try:
        prepared.transform.apply(
            target,
            strength=1.0,
            skin_mask=np.zeros((2, 2), dtype=np.float32),
        )
        raise AssertionError("Expected mask dimension validation to fail")
    except ValueError as exc:
        assert "dimensions" in str(exc)
