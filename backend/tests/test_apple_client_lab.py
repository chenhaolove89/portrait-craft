"""Reject stale, partial or misaligned desktop client measurements."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("apple_client_lab")


def test_client_uses_only_project_photos_and_normalized_embeddings(tmp_path, lab):
    photos = lab._fixtures(tmp_path)
    assert len({lab._sha(p) for p in photos}) == 3
    for path in photos:
        assert path.is_relative_to(tmp_path)
        with Image.open(path) as img:
            assert img.size == (720, 960)
    folder = tmp_path / "cache/maps"
    folder.mkdir(parents=True)
    np.savez(folder / "matte.npz", matte=np.ones((2, 2)))
    np.savez(folder / "vector.npz", embedding=np.array([0, 1], dtype=np.float32))
    assert len(lab._embedding_hashes(tmp_path)) == 1
    for bad in (np.zeros(8), np.array([np.nan]), np.array([[1, 0]])):
        np.savez(folder / "bad.npz", embedding=bad)
        with pytest.raises(ValueError, match="vector"):
            lab._embedding_hashes(tmp_path)


@pytest.mark.parametrize("fault", ["none", "cache", "score", "stale", "progress", "partial", "group", "missing"])
def test_client_selection_and_cached_decisions(lab, fault):
    def result(cached):
        return {
            "steps": [0, 3], "ms": 2,
            "photos": [{"index": i, "size": [720, 960], "cached": cached, "faces": 1,
                        "score": 85 - i, "rank": i + 1} for i in range(3)],
            "groups": [{"indices": [0, 1, 2], "best": 0}],
        }

    first, repeat = result(False), result(True)
    if fault == "none":
        return lab._check_selection(first, repeat)
    if fault == "cache":
        repeat["photos"][1]["cached"] = False
    if fault == "score":
        first["photos"][0]["score"] = float("nan")
    if fault == "stale":
        repeat["photos"][0]["rank"] = 2
    if fault == "progress":
        first["steps"] = [0, 2, 1, 3]
    if fault == "partial":
        repeat["steps"] = [0, 1]
    if fault == "group":
        first["groups"][0]["best"] = 3
    if fault == "missing":
        repeat["groups"][0]["indices"].pop()
    with pytest.raises(ValueError):
        lab._check_selection(first, repeat)


@pytest.mark.parametrize("fault", ["none", "switched", "wrong", "size", "unchanged", "stale", "exposure"])
def test_client_editor_frames(lab, fault):
    views = [
        {"index": i, "exposure": e, "size": [720, 960], "source": [720, 960], "mean": 65 + 10 * e,
         "ms": 123, "before": str(i), "after": f"{i}/{e}", "faces": 1}
        for i, e in lab.SEQUENCE
    ]
    if fault == "none":
        return lab._check_views(views)
    if fault == "switched":
        views[2]["before"] = views[1]["before"]
    if fault == "wrong":
        views[2]["index"] = 0
    if fault == "size":
        views[3]["size"] = [960, 720]
    if fault == "unchanged":
        views[0]["after"] = views[0]["before"]
    if fault == "stale":
        views[-1]["after"] = views[0]["after"]
    if fault == "exposure":
        views[1]["mean"] = 65
    with pytest.raises(ValueError):
        lab._check_views(views)
