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
    for step, field, value in probe._plan(large):
        steps.append({
            "step": step, "faces": 1, "ms": 1, "rgb": f"{field}-{value}",
            "calls": [], "maps": [], "stages": {},
        })
    package = {**data, "engine": "digest", "steps": steps, "large": large, "completed": True}
    if not large:
        package["group"] = {"fixture": "test", "steps": [
            {"step": name, "halves": halves, "group_lift": [[5, 5, 5], None]}
            for name, halves in (("start", [1, 2]), ("all", [3, 4]), ("left", [3, 2]),
                                 ("right", [1, 4]), ("back", [1, 2]))
        ]}
    source = deepcopy(package)
    source["engine"] = None
    if not large:
        for i, row in enumerate(source["group"]["steps"]):
            row.update(stages={"analyze": [1]} if i == 0 else {}, calls=[])
    cold = source["steps"][0]
    cold.update(calls=[{"action": "run", "model": "lama_fp32.onnx"}], stages={"analyze": [1]})
    for row in source["steps"][1:4]:
        row["maps"] = [{"slot": "inpaint", "hit": True}]
    for row in source["steps"][-len(probe.GRADE):]:
        row["stages"] = {"color_grade_precision": [1]}
    probe._compare(source, package)
    if not large:
        for index, patch in ((1, {"calls": cold["calls"]}), (2, {"halves": [3, 4]}), (4, {"group_lift": []})):
            broken = deepcopy(source)
            broken["group"]["steps"][index].update(patch)
            with pytest.raises(ValueError):
                probe._compare(broken, package)
    for index, patch in (
        (0, {"calls": [{"action": "run", "model": "other.onnx"}]}),
        (1, {"maps": [{"slot": "inpaint", "hit": False}]}), (2, {"maps": []}),
        (3, {"calls": cold["calls"]}), (4, {"calls": [{"action": "open", "model": "other.onnx"}]}),
        (-2, {"stages": {"color_grade_precision": [1], "retouch_precision": [2]}}),
        (-1, {"calls": cold["calls"]}),
    ):
        broken = deepcopy(source)
        broken["steps"][index].update(patch)
        with pytest.raises(ValueError):
            probe._compare(broken, package)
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


def test_paired_engines_require_interleaved_identity_and_pixel_parity(probe):
    first, second = ("old", "old-engine"), ("new", "new-engine")
    shared = dict.fromkeys(("tier", "revision", "recipe", "fixture", "platform", "foundation", "models",
                           "chip", "ram_mb"), 1)
    reports = [
        dict(shared, large=False, completed=True, scope="paired_portrait_reuse",
             product=rev, engine=engine, oom=0, fallback=None,
             steps=[dict(step=name, ms=leg + 1, faces=1, rgb=f"{field}-{value}")
                    for name, field, value in probe.PAIRED])
        for leg, (rev, engine) in enumerate((first, second, second, first))
    ]
    probe._compare_paired(reports, first, second)
    with pytest.raises(ValueError):
        probe._compare_paired(reports[1:] + reports[:1], first, second)
    for key, value in (("engine", "wrong"), ("recipe", 2), ("fixture", 2), ("oom", 1), ("fallback", "cpu"),
                       ("completed", False), ("large", True)):
        broken = deepcopy(reports)
        broken[2][key] = value
        with pytest.raises(ValueError):
            probe._compare_paired(broken, first, second)
    reports[-1]["steps"][2]["rgb"] = "wrong"
    with pytest.raises(ValueError):
        probe._compare_paired(reports, first, second)
