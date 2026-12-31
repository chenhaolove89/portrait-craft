"""The workbench must show real completion, correct memory labels and a decoded project frame."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    module = importlib.import_module("apple_workbench_lab")
    assert Path(__file__).resolve().parents[2] / "apps/desktop/dist" == module.SITE
    return module


def state(tier):
    first = tier == "pro"
    code, count = ("T2", 14) if first else ("T4", 5)
    return {
        "tier": tier, "completed": True, "errors": 0, "selected": code, "rows": 14, "initial": "T0" if first else "T2",
        "snapshots": (["first"] if first else []) + ["settings", "ready", "gallery", "source", "preview"],
        "cta": f"一键下载 {code} 推荐包 ({count} · 2.6 GB)", "steps": [{"name": "done"}],
        "profiles": [f"建议 {gb} GB 统一内存" for gb in (8, 12, 16, 24, 32)],
        "execution": "严格串行", "ready": "全部 14 项核心 AI 能力已生效",
        "before_pack": f"推荐模型已安装 {14 - count} / 14",
        "source_ms": 420, "source_size": [720, 960],
        "imported": 3, "size": [720, 960], "download_ms": 30000, "preview_ms": 20000,
    }


@pytest.mark.parametrize("tier", ["pro", "ultra"])
def test_large_editor_source_and_render_must_match_the_selected_full_photo(lab, tier):
    large = {**state(tier), "size": [960, 1440], "source_size": [800, 1200],
             "original_size": [4000, 6000], "faces": 1}
    lab._check_ui(large, tier, large=True)
    for wrong in ({"size": [800, 1200]}, {"source_size": [720, 960]}, {"original_size": [960, 1440]},
                  {"faces": 0}, {"source_ms": 20001}, {"errors": 1}):
        with pytest.raises(ValueError):
            lab._check_ui({**large, **wrong}, tier, large=True)
    with pytest.raises(ValueError):
        lab._check_ui(large, tier)


def test_large_workbench_opens_the_editor_fixture_and_preserves_the_remaining_photos(lab, tmp_path):
    from PIL import Image

    from portrait_craft.core.thumbnail_cache import decode_raster_thumbnail

    normal, large = tmp_path / "small", tmp_path / "large"
    normal.mkdir()
    large.mkdir()
    first, *others = lab._project_photos(normal, False)
    photo, *rest = lab._project_photos(large, True)
    assert first.name == photo.name and lab._sha(first) != lab._sha(photo)
    assert [lab._sha(p) for p in rest] == [lab._sha(p) for p in others]
    with Image.open(photo) as image:
        assert image.format == "JPEG" and image.size == (4000, 6000)
    assert decode_raster_thumbnail(photo, 1200).size == (800, 1200)


def test_cache_groups_partition_real_map_names(lab):
    entries = {"a": {"matte.npy": [100, 9]}, "b": {"logits_small.npy": [101, 11]}, "c": {"skin.npy": [1, 2]}}
    assert lab._select_cache(entries, "cold") == set()
    assert lab._select_cache(entries, "face-only") == {"b"}
    assert lab._select_cache(entries, "except-face") == {"a", "c"}
    assert lab._select_cache(entries, "all") == {"a", "b", "c"}
    with pytest.raises(ValueError, match="cache"):
        lab._select_cache({"a": entries["a"]}, "all")


@pytest.mark.parametrize("tier", ["pro", "ultra"])
def test_rendered_tiers_require_their_own_controls(lab, tier):
    lab._check_ui(state(tier), tier)
    with pytest.raises(ValueError):
        lab._check_ui(state(tier), "ultra" if tier == "pro" else "pro")


@pytest.mark.parametrize("bad", [
    {"source_ms": 0}, {"source_ms": 20000}, {"source_size": [1, 1]},
    {"completed": False}, {"errors": 1}, {"rows": 13}, {"steps": [{"name": "download"}]},
    {"before_pack": "全部 14 项核心 AI 能力已生效"},
    {"profiles": ["8 GB 显存"]}, {"snapshots": ["first", "settings"]}, {"imported": 2},
    {"execution": "多模型常驻"}, {"size": [320, 240]}, {"cta": "一键下载 T2 推荐包 (5 · 2.6 GB)"},
])
def test_ui_measurement_rejects_incomplete_or_misleading_results(lab, bad):
    with pytest.raises(ValueError):
        lab._check_ui({**state("pro"), **bad}, "pro")


def test_disk_confirmation_requires_every_model_and_auxiliary_weight(lab, monkeypatch, tmp_path):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    targets = [{
        "slot": s, "runtime": "onnx", "id": "id_" + s, "installed": True, "active_for_slot": True,
        "recommended_for_current_tier": True, "disk_bytes": 1, "sha256": f"{i:064x}",
        "auxiliary_files": [{}] if i < 2 else [],
    } for i, s in enumerate(lab.SLOTS)]
    targets[0]["disk_bytes"] = lab.SIZES["pro"] - 13
    accel = {
        "hardware": {"effective_tier": "pro"}, "models_dir": str(tmp_path / "models"),
        "runtime_config": {"tier_override": "pro", "execution_mode": "serial", "model_preference": "quality"},
        "slots": {m["slot"]: {"active_model_id": m["id"]} for m in targets},
    }
    bad_aux = False

    def response(port, url, payload=None):
        if url == "/api/models":
            return {"models": targets, "acceleration": accel}
        entry = next(item for item in targets if url == "/api/models/" + item["id"] + "/verify")
        return {"verified": True, "actual_sha256": entry["sha256"],
                "auxiliary_files": [{"verified": not bad_aux} for _ in entry["auxiliary_files"]]}

    monkeypatch.setattr(lab, "request", response)
    assert lab._catalog(0, "pro", {})["files"] == 16
    bad_aux = True
    with pytest.raises(ValueError, match="verification"):
        lab._catalog(0, "pro", {})
    bad_aux = False
    targets[-1]["active_for_slot"] = False
    with pytest.raises(ValueError, match="selected"):
        lab._catalog(0, "pro", {})


def test_slider_fixture_is_reproducible_and_separate_from_the_workbench(lab, tmp_path):
    from PIL import Image

    photo, *_ = lab._project_photos(tmp_path, False)
    untouched = lab._sha(photo)
    copy = tmp_path / "copy.jpg"
    lab.marked_portrait(copy)
    with Image.open(copy) as frame:
        assert frame.size == (720, 960) and min(frame.getpixel((60, 44))) > 200
    checksum = lab._sha(copy)
    lab.marked_portrait(copy)
    assert untouched == lab._sha(photo) != checksum == lab._sha(copy)
    script = lab.slider_scenario(tmp_path).read_text(encoding="utf-8")
    assert "function installWorkbenchLab(" in script and "async function exerciseSliders(" in script


def test_slider_qa_requires_real_changes_in_each_tool(lab):
    import numpy as np
    from apple_slider_lab import CONTROLS, _check_effects, _effects

    baseline = np.zeros((960, 720, 3), dtype=np.uint8)
    baseline[33:56, 49:72] = 235
    images = {"baseline": baseline, "applied": np.zeros_like(baseline)}
    for key in CONTROLS:
        images[key + "-0"] = baseline
        images[key + "-100"] = baseline + 3
    _check_effects(_effects(images))
    for wrong in ("denoise-100", "color-100", "skin-100", "applied"):
        with pytest.raises(ValueError):
            _check_effects(_effects({**images, wrong: baseline}))
    with pytest.raises(ValueError):
        _check_effects(_effects({**images, "color-0": baseline + 1}))


def test_slider_qa_rejects_stale_frames_untrusted_input_and_wrong_masks(lab):
    from copy import deepcopy

    from apple_slider_lab import CONTROLS, _check_interactions, _states

    shown, frames = {}, {}
    for i, (name, vals) in enumerate(_states().items()):
        denoise, skin, color, layer = vals
        shown[name] = {"values": vals, "width": 720, "height": 960}
        frames[name] = {"route": f"/api/preview/frame/abc-{i}", "payload": {
            "full_resolution_roi": False,
            "adjustments": {
                "restore": {"mode": "off" if denoise is None else "denoise", "strength": denoise},
                "ai_skin": skin, "ai_color": {"strength": color}, "cleanup_id": "a" * 64 if layer else None,
            },
        }}
    drags = {f"{k}-{v}": v for k in CONTROLS for v in (0, 100)}
    shots = [*drags, "brush-small", "brush-large", "expanded", "removed", "applied", "cleared"]
    drags.update({"brush-small": 2, "paint-small": None, "brush-large": 7, "paint-large": None,
                  "expand": 30, "contract": 0, "expand-again": 30})
    stats = {
        "shots": shots, "displayed": shown,
        "masks": {"smallSize": 2, "largeSize": 7, "small": 1000, "afterResize": 1000, "large": 4100,
                  "contracted": 4100, "expanded": 10000, "repeated": 10000, "model": "lama-inpaint-large",
                  "percent": 1.45},
        "drags": [{"name": k, "inputs": [1, v] if v is not None else [], "value": v,
                   "moves": 8, "down": 1, "up": 1} for k, v in drags.items()],
    }
    _check_interactions(stats, frames)
    for bad in ({"expanded": 4100}, {"afterResize": 4100}, {"contracted": 10000}, {"percent": 9}):
        with pytest.raises(ValueError):
            _check_interactions({**stats, "masks": {**stats["masks"], **bad}}, frames)
    for bad in ({"down": 0}, {"moves": 0}, {"up": 0}, {"inputs": []}, {"inputs": [0, 0]}):
        altered = deepcopy(stats)
        altered["drags"][0].update(bad)
        with pytest.raises(ValueError):
            _check_interactions(altered, frames)
    frames["color-100"] = frames["color-0"]
    with pytest.raises(ValueError, match="stale"):
        _check_interactions(stats, frames)


def test_slider_export_comparison_checks_identical_encoded_pixels(lab):
    import numpy as np
    from apple_slider_lab import _as_preview, _delta
    from PIL import Image

    noise = np.random.default_rng(472).integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    preview = _as_preview(Image.fromarray(noise))
    assert _delta(noise, preview)["mae"] > 1
    assert _delta(_as_preview(Image.fromarray(noise)), preview)["pixels"] == 0
    noise[44:80, 24:56] = 0
    assert _delta(_as_preview(Image.fromarray(noise)), preview)["pixels"] > 0


def test_manual_live_preview_requires_stable_engine_frame_and_final_requests(lab):
    from copy import deepcopy

    import apple_portrait_ui as ui

    data = {
        "initial": [.14, .22], "blocked": False,
        "gestures": [{"name": name, "moves": 2, "pointerdown": 10, "pointerup": 32,
                      "inputs": [[.4, 11], [int(name.endswith("high")), 30]]} for name in ui.DRAGS],
        "shots": [{"name": name, "requests": max(0, i - 4), "on": i in (0, 6), "box": [5, 5, 480, 640], "ms": 2000}
                  for i, name in enumerate(ui.SHOTS)],
        "frames": {name: {"size": [720, 960], "values": [value, .22]}
                   for name, value in (("portrait-base", .14), ("white-final", 1), ("white-auto", 0))},
        "requests": [{"path": "preview", "status": 200, "values": [n, .22], "ms": ms, "end": ms + 100}
                     for n, ms in ((1, 50), (0, 1100))],
    }
    data["gestures"][-1].update(
        pointerdown=200, pointerup=1000, inputs=[[.4, 210], [0, 250]],
        held={"ms": 900, "end": 950, "requests": 1, "box": data["shots"][-2]["box"]}, **{"from": 1},
    )
    ui._check_gestures(data)
    extra = deepcopy(data)
    extra["requests"].insert(1, {**extra["requests"][1], "ms": 700, "status": 0})
    with pytest.raises(ValueError):
        ui._check_gestures(extra)
    for key, index, attr, value in (
        ("shots", 2, "requests", 1), ("shots", 3, "on", True), ("gestures", 0, "moves", 0),
        ("gestures", 2, "inputs", [[0, 12]]), ("requests", -1, "status", 0),
        ("frames", "white-final", "values", [0, .22]), ("requests", -1, "ms", 980),
        ("gestures", -1, "pointerup", 940), ("gestures", -1, "inputs", [[.4, 210], [0, 820]]),
    ):
        broken = deepcopy(data)
        broken[key][index][attr] = value
        with pytest.raises(ValueError):
            ui._check_gestures(broken)


def test_held_controls_verify_input_range_and_capture_before_release(lab, tmp_path, monkeypatch):
    from copy import deepcopy

    import apple_portrait_ui as ui
    import numpy as np

    box = [200, 50, 540, 720]
    items = []
    for key in ui.CONTROLS:
        lo = {"texture": .72, "warmth": -1}.get(key, 0)
        for edge, target in (("low", lo), ("high", 1)):
            items.append({
                "name": f"{key}-{edge}", "moves": 8, "pointerdown": 10, "pointerup": 62,
                "held": {"ms": 35, "end": 57, "active": key != "unify", "box": box, "requests": 0},
                "inputs": [[.9, 20], [target, 30]],
            })
    live = {"extra": items[:-4], "gestures": items[-4:], "requests": [{"ms": 100}], "shots": [{"box": box}]}

    def area(path, _):
        bright = "high" in path.name and not path.name.startswith("texture")
        return np.full((40, 50, 3), int(bright), np.uint8)

    monkeypatch.setattr(ui, "_photo", area)
    checks = ui._held_controls(tmp_path, live)
    assert checks["white"]["observed"] and checks["smooth"]["observed"]
    assert not checks["unify"]["observed"] and not checks["texture"]["observed"]
    for patch in ({"pointerup": 56}, {"moves": 0}, {"inputs": [[.9, 20], [.95, 30]]}, {"name": "unknown"}):
        bad = deepcopy(live)
        bad["extra"][0].update(patch)
        with pytest.raises(ValueError):
            ui._held_controls(tmp_path, bad)
    for patch in ({"ms": 29}, {"end": 63}, {"requests": 1}, {"box": [220, 70, 540, 720]}):
        bad = deepcopy(live)
        bad["gestures"][0]["held"].update(patch)
        with pytest.raises(ValueError):
            ui._held_controls(tmp_path, bad)


def test_repeat_drag_checks_the_new_frame_and_blocks_stale_traffic(lab, tmp_path, monkeypatch):
    import apple_portrait_ui as ui
    import numpy as np

    box = [200, 50, 540, 720]
    drag = {"name": "repeat-high", "from": 0, "moves": 8, "pointerdown": 10, "pointerup": 62,
            "held": {"ms": 35, "end": 57, "active": True, "box": box, "requests": 2},
            "inputs": [[.9, 20], [1, 30]]}
    live = {"repeat": [drag], "requests": [{}, {}], "shots": [{"box": box, "ms": 8}]}

    def frame(path, _):
        return np.full((48, 64, 3), int(path.name == "repeat-high-held.png"), np.uint8)

    monkeypatch.setattr(ui, "_photo", frame)
    assert ui._repeat(tmp_path, live)["observed"]
    drag["held"]["active"] = False
    assert not ui._repeat(tmp_path, live)["observed"]
    for patch in ({"from": .8}, {"moves": 0}, {"pointerdown": 4}, {"pointerup": 41}):
        with pytest.raises(ValueError):
            ui._repeat(tmp_path, {**live, "repeat": [{**drag, **patch}]})
    with pytest.raises(ValueError):
        ui._repeat(tmp_path, {**live, "requests": [{}, {}, {}]})
