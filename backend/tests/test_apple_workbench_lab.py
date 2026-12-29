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
