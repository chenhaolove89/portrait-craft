"""The fast paths must return the original OpenCV mask, including border and SIMD tails."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from portrait_craft.retouch import mask_ops


@pytest.fixture
def large_apple_mask(monkeypatch):
    monkeypatch.setattr(mask_ops, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(mask_ops, "_LARGE_MASK_PIXELS", 256 * 256)


def test_only_large_apple_masks_use_local_paths(monkeypatch):
    monkeypatch.setattr(mask_ops, "is_apple_silicon", lambda: False)
    assert not mask_ops._use_local(2773 * 3269)
    monkeypatch.setattr(mask_ops, "is_apple_silicon", lambda: True)
    assert not mask_ops._use_local(444 * 524)
    assert not mask_ops._use_local(667 * 785)
    assert mask_ops._use_local(2773 * 3269)


@pytest.mark.parametrize("radius", [1, 12, 13, 22, 33, 56, 87])
@pytest.mark.parametrize("mode", ["disk", "dots", "empty", "ones", "edges"])
def test_contact_exact_discrete_ellipse(large_apple_mask, radius, mode):
    rng = np.random.default_rng(572 + radius)
    src = np.zeros((383, 401), np.uint8)
    candidates = rng.random(src.shape) > 0.35
    if mode == "disk":
        cv2.circle(src, (135, 213), 101, 1, -1)
    elif mode == "dots":
        src[47, 49] = src[337, 394] = src[188, 200] = 1
        candidates[:] = True
    elif mode == "ones":
        src.fill(1)
    elif mode == "edges":
        src[0, 0] = src[-1, -1] = src[18, 0] = 1
        candidates[:] = True
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    expected = (cv2.dilate(src, kernel) > 0) & candidates
    got = mask_ops.touches_border(src > 0, candidates, radius)
    np.testing.assert_array_equal(got, expected)
    assert got.dtype == np.bool_


@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
@pytest.mark.parametrize("location", ["left", "bottom", "center", "empty", "edge", "full"])
@pytest.mark.parametrize("sigma", [1.85, 14.7, 44.13])
def test_local_blur_and_dilation_match_original(large_apple_mask, dtype, location, sigma):
    rng = np.random.default_rng(447)
    image = np.zeros((491, 505), dtype)
    tile = rng.integers(0, 256, (31, 71), np.uint8).astype(dtype)
    if dtype == np.float32:
        tile *= 1 / 255
    if location == "left":
        image[40:71, :71] = tile
    elif location == "bottom":
        image[-31:, -71:] = tile
    elif location == "center":
        image[199:230, 220:291] = tile
    elif location == "edge":
        image[-2, 194] = 1
    elif location == "full":
        image[0, :] = image[-1, :] = 1
    saved = image.copy()
    np.testing.assert_array_equal(mask_ops.blur(image, sigma), cv2.GaussianBlur(image, (0, 0), sigma))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    np.testing.assert_array_equal(mask_ops.dilate(image, kernel), cv2.dilate(image, kernel))
    np.testing.assert_array_equal(saved, image)
