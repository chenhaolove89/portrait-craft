"""Exercise the face/semantic-mask experiment without Apple hardware."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_parsing_lab

    return apple_parsing_lab


@pytest.mark.parametrize("col,error,passed", [(0, 1, False), (4, 0.01, False), (7, 0.02, False), (7, 0.001, True)])
def test_check_all_face_boxes_scores_and_landmarks(lab, col, error, passed):
    faces = np.ones((2, 15), np.float32)
    changed = faces.copy()
    changed[1, col] += error
    assert lab._editor_error("face_detector", changed, faces)["passed"] is passed
    assert not lab._editor_error("face_detector", changed[:1], faces)["passed"]


def test_sparse_body_mask_must_not_hide_behind_the_main_subject(lab):
    masks = np.zeros((7, 100, 100), np.float32)
    masks[:4] = 1
    changed = masks.copy()
    changed[4, 0, 0] = 1
    result = lab._editor_error("human_parsing", changed, masks)
    assert result["editor_masks"]["passed"] and not result["planes"]["body_skin"]["passed"]
    assert not result["passed"]
    with pytest.raises(ValueError):
        lab._editor_error("human_parsing", changed[:-1], masks[:-1])


def test_incomplete_or_mixed_measurements_are_rejected(lab):
    items = [{
        "trial": name, "model": "model", "slot": "face_detector", "weights": "a" * 64,
        "samples": [{
            "label": label, "input": label, "output": "f" * 64, "warm_ms": 3,
            "raw": {"within_review_tolerance": True}, "editor": {"passed": True},
            "calls": [{"provider": p, "kernels": {p: 1}, "input": "c", "shape": [1, 3, 64, 64]}],
        } for label in lab.SAMPLES],
    } for name in lab.ORDER for p in [lab.CPU if name.startswith("cpu") else lab.MLX]]
    assert all(row["editor_pass"] for row in lab._compare(items).values())
    with pytest.raises(ValueError):
        lab._compare(items[:-1])
    bad = deepcopy(items)
    bad[1]["samples"][0]["raw"]["within_review_tolerance"] = False
    checked = lab._compare(bad)["fixed-1"]
    assert checked["editor_pass"] and not checked["raw_pass"]
    for key, value in (("calls", []), ("input", "d"), ("output", "e"), ("label", "different")):
        bad = deepcopy(items)
        bad[2]["samples"][0][key] = value
        with pytest.raises(ValueError):
            lab._compare(bad)
    for key, value in (("provider", lab.CPU), ("input", "other"), ("kernels", {lab.CPU: 12}), ("shape", [1])):
        bad = deepcopy(items)
        bad[2]["samples"][0]["calls"][0][key] = value
        with pytest.raises(ValueError):
            lab._compare(bad)
