"""Match the package and development renderer on the same inputs, including the localized error check."""

import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def parity(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_preview_parity

    monkeypatch.setattr(apple_preview_parity, "OUT", tmp_path)
    return apple_preview_parity


def test_preview_comparison_reveals_small_local_damage(parity):
    a = np.zeros((256, 256, 3), np.uint8)
    b = a.copy()
    b[40:55, 20:35, 1] = 12
    diff = parity._difference(a, b)
    assert diff["p99"] == 0 and diff["mae"] < 0.02
    assert diff["max_15px_mean"] == 12 and diff["max"] == 12
    with pytest.raises(ValueError):
        parity._difference(a, b[:-1])


@pytest.mark.parametrize("fault", ["same", "cache", "input", "model", "before", "after", "nose"])
def test_preview_sidecars_keep_inputs_and_measure_changed_output(parity, tmp_path, fault):
    a = np.zeros((24, 24, 3), np.uint8)
    sig = hashlib.sha256(a).hexdigest()
    first = {
        "models": {"matte": "test"}, "sources": ["a", "b"], "chip": "M1", "ram_mb": 7168,
        "runtime": {}, "foundation": {}, "cache": {"a": 1},
        "stages": {s: {"before": "input", "after": sig, "faces": 1} for s in parity.STAGES},
    }
    second = copy.deepcopy(first)
    for mode in ("bundle", "source"):
        for stage in parity.STAGES:
            pixels = a.copy()
            if mode == "source" and stage == "nose" and fault == "nose":
                pixels[0, 15, 1] = 7
                second["stages"][stage]["after"] = hashlib.sha256(pixels).hexdigest()
            Image.fromarray(pixels).save(tmp_path / f"{mode}-{stage}.png")
    if fault in ("before", "after"):
        second["stages"]["nose"][fault] = "different"
    elif fault == "model":
        second["models"]["matte"] = "other"
    elif fault == "input":
        second["sources"].reverse()
    elif fault == "cache":
        second["cache"]["a"] = 2
    if fault in ("input", "model", "before", "after"):
        with pytest.raises(ValueError):
            parity._assess(first, second, tmp_path, "pro")
        return
    result = parity._assess(first, second, tmp_path, "pro")
    assert result["controls"]["cache"] is (fault != "cache")
    assert result["stages"]["nose"]["difference"]["max"] == (7 if fault == "nose" else 0)
    assert (tmp_path / "pro-nose.png").exists() is (fault == "nose")
