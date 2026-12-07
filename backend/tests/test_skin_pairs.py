"""Pairing, source precision, registration and non-overlapping photo splits."""

import cv2
import numpy as np
import pytest

from portrait_craft.retouch.face import FACE_OVAL
from portrait_craft.skin_training.prepare import (
    aligned_geometry,
    pair_files,
    registration,
    save_face,
    validation_photos,
)
from portrait_craft.skin_training.workspace import private_dir


def test_pair_keys_exclude_previews_and_refuse_missing_or_ambiguous_targets(tmp_path):
    bases = tmp_path / "02_darktable_tiff"
    finals = tmp_path / "04_final"
    bases.mkdir()
    finals.mkdir()
    for name in ("a-base16.TIF", "a-neutral-16bit.tif", "a-preview.jpg", "b-base16.tiff"):
        (bases / name).touch()
    (finals / "A-final.JPEG").touch()
    with pytest.raises(ValueError, match="Unpaired"):
        pair_files(tmp_path)
    (finals / "B-final.jpg").touch()
    assert list(pair_files(tmp_path)) == ["a", "b"]
    (finals / "b-final.jpeg").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        pair_files(tmp_path)


def test_photo_split_reproducible_regardless_of_input_order():
    keys = [f"photo-{i}" for i in range(9)]
    val = validation_photos(keys, 2, seed=59)
    assert len(val) == 2
    assert val == validation_photos(list(reversed(keys)), 2, seed=59)
    with pytest.raises(ValueError, match="Both splits"):
        validation_photos(keys, len(keys), seed=59)


def test_private_storage_is_worktree_scoped(tmp_path, monkeypatch):
    (tmp_path / ".git").touch()
    subdir = tmp_path / "backend"
    subdir.mkdir()
    monkeypatch.chdir(subdir)
    assert private_dir("runs", "smoke-01") == tmp_path / ".skin-model" / "runs" / "smoke-01"
    with pytest.raises(ValueError):
        private_dir("runs", "../photos")


def face_points():
    pts = np.full((468, 2), 128, dtype=np.float32)
    phi = np.linspace(-np.pi / 2, 1.5 * np.pi, len(FACE_OVAL), endpoint=False)
    pts[list(FACE_OVAL)] = np.stack((128 + 65 * np.cos(phi), 128 + 80 * np.sin(phi)), axis=1)
    pts[[33, 133]] = (94, 103)
    pts[[362, 263]] = (157, 125)
    return pts


def test_same_affine_levels_eyes_and_preserves_rgb16(tmp_path):
    rng = np.random.default_rng(59)
    source = rng.integers(0, 65536, (256, 256, 3), dtype=np.uint16)
    final = np.rint(source.astype(float) / 257).astype(np.uint8)
    points = face_points()
    (x, y, _, _), matrix = aligned_geometry(points, source.shape)
    eyes = cv2.transform((points[[33, 263]] - [x, y]).astype(np.float32)[None], matrix)[0]
    assert eyes[0, 1] == pytest.approx(eyes[1, 1], abs=1e-4)
    row = save_face(tmp_path, "face", source, final, points, native=True)
    crop = cv2.imdecode(np.fromfile(tmp_path / "face" / "base.png", np.uint8), cv2.IMREAD_UNCHANGED)
    assert crop.dtype == np.uint16 and crop.shape == (512, 512, 3)
    assert np.any(crop % 257)
    assert np.linalg.norm(row["registration_xy_response"][:2]) < 0.1
    assert (tmp_path / "face" / "native_base.png").is_file()


def test_registration_rejects_same_size_shift():
    src = np.random.default_rng(4).integers(0, 256, (512, 512, 3), np.uint8)
    with pytest.raises(ValueError, match="do not register"):
        registration(src, np.roll(src, 6, axis=1))
