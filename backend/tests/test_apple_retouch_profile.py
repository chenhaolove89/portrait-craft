"""Validate cache measurements independently of model availability or speed."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_retouch_profile

    return apple_retouch_profile


def test_each_control_starts_from_same_recipe(probe):
    starter = {
        "adjustments": {"restore": {"mode": "off"}, "facial_details": {"flyaway_removal": {"enabled": True}}},
        "strength_overrides": {"skin_whitening": .14, "blemish_removal": .45, "preserve_texture": .9, "role": "auto"},
        "face_edits": [],
    }
    initial = deepcopy(starter)
    white = probe._settings(starter, "skin_whitening", .5)
    assert white["strength_overrides"] == {**initial["strength_overrides"], "skin_whitening": .5}
    assert white["adjustments"] == initial["adjustments"]
    only = probe._settings(starter, "only", .5)
    assert only["strength_overrides"] == {**white["strength_overrides"], "blemish_removal": 0}
    assert not only["adjustments"]["facial_details"]["flyaway_removal"]["enabled"]
    assert probe._settings(starter, "face", .6)["strength_overrides"] == initial["strength_overrides"]
    base = probe._settings(starter, "denoise", 80)
    base["strength_overrides"]["skin_whitening"] = .65
    assert probe._settings(starter, "mix", .65) == base and starter == initial


@pytest.mark.parametrize("large", [False, True])
def test_require_actual_inference_and_matching_frames(probe, large):
    data = dict.fromkeys(["product", "chip", "tier", "fixture", "recipe", "revision", "foundation", "models", "ram_mb"], 1)
    steps = []
    for step, field, value in probe.BASIC if large else probe.BASIC + probe.EXTRA:
        steps.append({
            "step": step, "faces": 1, "ms": 1, "rgb": f"{field}-{value}",
            "calls": [], "maps": [], "stages": {},
        })
    package = {**data, "engine": "digest", "steps": steps, "large": large, "completed": True}
    source = deepcopy(package)
    source["engine"] = None
    cold = source["steps"][0]
    cold.update(calls=[{"action": "run"}], stages={"analyze": [1]})
    probe._compare(source, package)
    for field in ("fixture", "recipe", "models", "product", "tier", "engine"):
        with pytest.raises(ValueError):
            probe._compare(source, {**package, field: None})
    with pytest.raises(ValueError):
        probe._compare(source, {**package, "steps": steps[:-1]})
    for index, target in ((3, 2), (4, 1), (9, 0), (7, 5)):
        broken = deepcopy(package)
        broken["steps"][index]["rgb"] = steps[target]["rgb"]
        with pytest.raises(ValueError):
            probe._compare(source, broken)
    cold["calls"] = [{"action": "open"}]
    with pytest.raises(ValueError):
        probe._compare(source, package)
