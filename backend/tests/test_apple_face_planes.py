"""Check every full-resolution semantic map against the dense implementation."""

from dataclasses import fields

import cv2
import numpy as np
import pytest

from portrait_craft.ai_runtime import vision


@pytest.mark.parametrize("scheme", ["celeba_segformer", "celeba_bisenet"])
def test_large_face_maps_match_dense_order_and_guidance(monkeypatch, scheme):
    rng = np.random.default_rng(73)
    rgb = rng.integers(0, 255, (1101, 962, 3), np.uint8)[:, ::-1]
    logits = rng.normal(-1, 0.75, (19, 39, 53)).astype(np.float32)
    ids = vision._BISENET_IDS if scheme == "celeba_bisenet" else vision._SEGFORMER_IDS
    logits[ids["eye_g"], 14:18, 7:47] = 7
    logits[ids["l_lip"], 26:27, 18:33] = 6
    # Exact ties must choose the first canonical channel, including background.
    logits[:, :6] = 0
    logits[ids["nose"], 7:10, :] = 12
    logits[ids["skin"], 7:10, :] = 12
    original = logits.copy()
    kw = dict(scheme=scheme, model_id="known")
    monkeypatch.setattr(vision, "is_apple_silicon", lambda: False)
    dense = vision._build_face_parsing_maps(rgb, logits, **kw)
    monkeypatch.setattr(vision, "is_apple_silicon", lambda: True)

    def no_dense(*args, **kw):
        raise AssertionError("Full-resolution argmax should not run on large faces")

    with monkeypatch.context() as patch:
        patch.setattr(np, "argmax", no_dense)
        result = vision._build_face_parsing_maps(rgb, logits[None], **kw)
    np.testing.assert_array_equal(logits, original)
    assert np.all(result.classes_19[0] == 0) and np.all(result.classes_19[230] == 1)
    for field in fields(dense):
        expected = getattr(dense, field.name)
        got = getattr(result, field.name)
        if isinstance(got, np.ndarray):
            assert got.shape == rgb.shape[:2] and got.dtype == expected.dtype
            np.testing.assert_array_equal(got, expected)
        else:
            assert got == expected


@pytest.mark.parametrize(("height", "width"), [(1024, 1024), (163, 97), (1129, 945)])
def test_every_plane_wins_in_canonical_order(height, width, monkeypatch):
    monkeypatch.setattr(vision, "is_apple_silicon", lambda: True)
    classes = np.empty((height, width), np.uint8)
    names = vision._CANONICAL_CLASS_ORDER
    probs = np.zeros((19, 3, 19), np.float32)
    for i, key in enumerate(names):
        probs[vision._BISENET_IDS[key], :, i] = 1
    planes = vision._face_planes(probs, vision._BISENET_IDS, (width, height), classes)
    for name, p in zip(names[1:], planes, strict=True):
        expected = cv2.resize(probs[vision._BISENET_IDS[name]], (width, height), interpolation=cv2.INTER_LINEAR)
        np.testing.assert_array_equal(p, expected)
    centers = ((np.arange(19) + 0.5) * width / 19).astype(int)
    np.testing.assert_array_equal(classes[height // 2, centers], np.arange(19))
