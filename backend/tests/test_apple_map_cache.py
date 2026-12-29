"""Ensure Apple tier switches reuse maps without degrading the visible result."""

from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

from portrait_craft.ai_runtime.cache import AssetMapCache
from portrait_craft.ai_runtime.heavy_perception import predict_human_parsing
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite


def test_status_handles_concurrent_map_writes_and_evictions(tmp_path, monkeypatch):
    cache = AssetMapCache(tmp_path)
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / ".writing.tmp.npz").touch()
    (maps / "ready.npz").write_bytes(b"x" * 1024**2)
    stale = maps / "stale.npz"
    stale.touch()
    check = type(stale).is_file

    def evict(item):
        result = check(item)
        if item == stale:
            stale.unlink()
        return result

    monkeypatch.setattr(type(stale), "is_file", evict)
    state = cache.stats()
    assert not stale.exists()
    assert state["disk_items"] == 1 and state["disk_mb"] == 1


def _manager(tmp_path, slot, vendor="apple"):
    face = slot == "face_parsing"
    spec = SimpleNamespace(
        id="segformer-test" if face else "schp-atr-18-int8",
        preprocess={} if face else {"pipeline_style": "schp_atr_18"},
        input_size=512,
    )
    meta = SimpleNamespace(name="image", shape=[1, 3, 512, 512], type="tensor(float)")
    calls = []

    def run(_, inputs):
        assert inputs["image"].shape == (1, 3, 512, 512)
        calls.append(spec.id)
        if face:
            # Rounding the scores to FP16 ties the first two classes.
            scores = np.zeros((1, 19, 32, 32), np.float32)
            scores[:, 0] = 3.0
            scores[:, 1] = 3.0001
        else:
            scores = np.random.default_rng(5).normal(size=(1, 18, 512, 512)).astype(np.float32)
        return [scores]

    session = SimpleNamespace(get_inputs=lambda: [meta], run=run)
    loaded = SimpleNamespace(model_id=spec.id, session=session, provider="CPUExecutionProvider")

    def guarded(candidates, callback, **kwargs):
        return SimpleNamespace(model_id=spec.id, value=callback(loaded, 512))

    return SimpleNamespace(
        calls=calls,
        spec=spec,
        snapshot=SimpleNamespace(
            gpu=SimpleNamespace(vendor=vendor),
            active_profile=SimpleNamespace(tile_size=512),
            available_providers=("CPUExecutionProvider",),
            selected_provider="CPUExecutionProvider",
        ),
        resolve_slot_candidates=lambda key: [(spec, None)] if key == slot else [],
        catalog={spec.id: spec},
        pool=SimpleNamespace(run_with_oom_guard=guarded),
        map_cache=AssetMapCache(tmp_path),
    )


def _predict(manager, slot, rgb):
    if slot == "face_parsing":
        return HeavyAIVisionSuite(manager).predict_face_parsing_for_crop(rgb, crop_sha256="sample")
    return predict_human_parsing(manager, ("CPUExecutionProvider",), rgb, source_sha256="sample")


def _equal(first, second):
    assert first.model_id == second.model_id
    for field in fields(first):
        np.testing.assert_array_equal(getattr(first, field.name), getattr(second, field.name))


@pytest.mark.parametrize("slot, shape", [
    ("face_parsing", (95, 147)),
    ("human_parsing", (79, 117)),
    ("human_parsing", (512, 512)),
    ("human_parsing", (591, 483)),
    ("human_parsing", (577, 613)),
])
def test_reuse_after_tier_switch_preserves_every_plane(tmp_path, slot, shape):
    rgb = np.random.default_rng(43).integers(256, size=(*shape, 3), dtype=np.uint8)
    manager = _manager(tmp_path, slot)
    variant = f"{shape[0]}x{shape[1]}"
    # Simulate an existing disk cache from the previous version.
    legacy = _manager(tmp_path, slot, "nvidia")
    _predict(legacy, slot, rgb)
    old = manager.map_cache.get("sample", slot, manager.spec.id, variant)
    assert old and all(a.dtype == (np.float16 if slot == "face_parsing" else np.uint8) for a in old.values())
    _predict(legacy, slot, rgb)
    assert len(legacy.calls) == 1

    cold = _predict(manager, slot, rgb)
    hot = _predict(manager, slot, rgb)
    assert len(manager.calls) == 1
    _equal(cold, hot)
    rebooted = _manager(tmp_path, slot)
    restored = _predict(rebooted, slot, rgb)
    assert not rebooted.calls
    _equal(cold, restored)
    data = rebooted.map_cache.get("sample", slot, manager.spec.id, "fp32_" + variant)
    assert data and all(a.dtype == np.float32 for a in data.values())
    if slot == "human_parsing":
        assert len(data) == 7
        assert sum(a.nbytes for a in data.values()) == 7 * 4 * min(512**2, shape[0] * shape[1])
    else:
        assert set(data) == {"logits_small"}
        assert data["logits_small"][1, 0, 0] > data["logits_small"][0, 0, 0]


@pytest.mark.parametrize("slot", ["face_parsing", "human_parsing"])
@pytest.mark.parametrize("defect", ["nan", "shape", "dtype", "missing"])
def test_invalid_cached_maps_are_recomputed_once(tmp_path, slot, defect):
    rgb = np.zeros((65, 97, 3), np.uint8)
    manager = _manager(tmp_path, slot)
    expected = _predict(manager, slot, rgb)
    key = ("sample", slot, manager.spec.id)
    data = manager.map_cache.get(*key, "fp32_65x97")
    field = "logits_small" if slot == "face_parsing" else "hair"
    if defect == "nan":
        data[field].flat[0] = np.nan
    elif defect == "shape":
        data[field] = data[field][:-1]
    elif defect == "dtype":
        data[field] = data[field].astype(np.float16)
    else:
        data["unexpected"] = data.pop(field)
    manager.map_cache.put(*key, data, "fp32_65x97")
    _equal(expected, _predict(manager, slot, rgb))
    _equal(expected, _predict(manager, slot, rgb))
    assert len(manager.calls) == 2
