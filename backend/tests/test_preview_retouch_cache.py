"""Preview-only portrait reuse must never alter export or mask semantics."""
from __future__ import annotations

from base64 import b64decode
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from portrait_craft.ai_runtime.cache import (
    cached_preview_filter,
    new_preview_cache,
    pack_preview_crop,
    preview_maps,
    unpack_preview_crop,
    use_preview_maps,
)
from portrait_craft.ai_runtime.pool import PoolExecutionResult
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.compute.local_provider import _preview_gray_map, needs_grade_subject
from portrait_craft.core.edit_settings import Framing
from portrait_craft.core.models import FaceDetectionSummary, PreviewFaceRegion
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset
from portrait_craft.core.preview_cache import (
    _build_face_diagnostics,
    _FaceCropCache,
    _PreviewCacheEntry,
    build_packed_semantic_mask_b64,
    build_stage1_retouch_signature,
)
from portrait_craft.retouch.engine import CachedFaceCrop, _preview_whitening_curve
from portrait_craft.retouch.skin_tone import SkinToneMetrics


@pytest.fixture
def setup(tmp_path):
    path = tmp_path / "repair.onnx"
    path.write_bytes(b"fixture")
    model = SimpleNamespace(id="lama-inpaint-large", sha256="weight-1")
    slots = [(model, path)]
    pool = SimpleNamespace(unified_memory=False, calls=0, fallback=False, fail=False)

    def run(candidates, _fn, *, providers, initial_tile_size):
        pool.calls += 1
        if pool.fail:
            return None
        return PoolExecutionResult(
            np.full((24, 32, 3), pool.calls, dtype=np.uint8),
            candidates[0][0].id,
            "CPUExecutionProvider" if pool.fallback else providers[0],
            initial_tile_size,
            downgraded_from=candidates[0][0].id if pool.fallback else None,
        )

    pool.run_with_oom_guard = run
    manager = SimpleNamespace(
        pool=pool,
        snapshot=SimpleNamespace(
            active_profile=SimpleNamespace(tile_size=512),
            selected_provider="CUDAExecutionProvider",
            available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        ),
        config=SimpleNamespace(commercial_only=False),
        resolve_slot_candidates=lambda slot: slots,
    )
    image = np.full((24, 32, 3), 128, dtype=np.uint8)
    mask = np.zeros((24, 32), dtype=np.uint8)
    mask[2:6, 3:5] = 255
    return HeavyAIVisionSuite(manager), image, mask, slots


def test_repairs_are_bound_to_the_preview_and_binary_selection(setup):
    suite, pixels, mask, _ = setup
    maps = new_preview_cache()
    assert preview_maps.get() is None
    with use_preview_maps(maps):
        first, name = suite.inpaint_roi(pixels, mask)
        first[:] = 99
        same, which = suite.inpaint_roi(pixels.copy(), mask // 255)
        assert name == which and np.all(same == 1)
        same[:] = 55
        assert np.all(suite.inpaint_roi(pixels, mask)[0] == 1)
        assert suite.inpaint_roi(pixels, np.zeros_like(mask)) is None
        assert suite.inpaint_roi(pixels, mask, engine_mode="cv") is None
        assert suite.manager.pool.calls == 1
        with use_preview_maps(new_preview_cache()):
            assert np.all(suite.inpaint_roi(pixels, mask)[0] == 2)
        assert np.all(suite.inpaint_roi(pixels, mask)[0] == 1)
    assert preview_maps.get() is None
    # The export path has no preview scope.
    assert np.all(suite.inpaint_roi(pixels, mask)[0] == 3)
    assert maps.stats()["disk_items"] == 0


def test_repairs_only_reuse_a_successful_local_route(setup):
    suite, pixels, mask, slots = setup
    manager = suite.manager
    with use_preview_maps(new_preview_cache()):
        manager.pool.fail = True
        assert suite.inpaint_roi(pixels, mask) is None
        manager.pool.fail = False
        manager.pool.fallback = True
        suite.inpaint_roi(pixels, mask)
        manager.pool.fallback = False
        assert np.all(suite.inpaint_roi(pixels, mask)[0] == 3)
        suite.cloud_bridge = SimpleNamespace(inpaint_roi=lambda *a, **k: (pixels, "cloud:model"))
        assert suite.inpaint_roi(pixels, mask)[1] == "cloud:model"
        assert np.all(suite.inpaint_roi(pixels, mask, local_only=True)[0] == 4)
        suite.cloud_bridge = None
        for n, change in enumerate(("rgb", "mask", "provider", "weight", "file", "policy"), 5):
            if change == "rgb":
                pixels[0, 0, 2] += 1
            elif change == "mask":
                mask[0, 1] = 255
            elif change == "provider":
                manager.snapshot.selected_provider = "CPUExecutionProvider"
            elif change == "weight":
                slots[0][0].sha256 = "weight-2"
            elif change == "file":
                slots[0][1].write_bytes(b"new")
            else:
                manager.config.commercial_only = True
            assert np.all(suite.inpaint_roi(pixels, mask)[0] == n)
        assert np.all(suite.inpaint_roi(pixels, mask, engine_mode="ai")[0] == 11)
        slots.clear()
        assert suite.inpaint_roi(pixels, mask) is None


def test_preview_filters_only_reuse_exact_protection_masks_and_parameters():
    calls = []

    def filter_crop(crop, mask, *, amount, guard):
        calls.append(amount)
        return crop + (amount * mask * (1.0 - guard))[..., None]

    a = np.zeros((80, 120, 3), dtype=np.float32)
    m = np.ones(a.shape[:2], dtype=np.uint8)
    g = np.zeros(m.shape, dtype=np.float32)
    maps = new_preview_cache()
    with pytest.raises(RuntimeError, match="cancel"), use_preview_maps(maps):
        def render(amount=0.4):
            return cached_preview_filter(filter_crop, a, m, amount=amount, guard=g)

        render()[:] = -1
        assert np.allclose(render(), 0.4)
        m[0, 1] = 0
        assert render()[0, 1, 0] == 0
        g[0, 3] = 0.7
        assert render()[0, 3, 0] == pytest.approx(0.12)
        a[0, 0, 1] = 0.1
        assert render()[0, 0, 1] == pytest.approx(0.5)
        assert render(0.5)[0, 0, 1] == pytest.approx(0.6)
        assert len(calls) == 5
        raise RuntimeError("cancel")
    assert preview_maps.get() is None


def test_large_filters_and_memory_pressure_do_not_displace_the_whole_cache(monkeypatch, setup):
    suite, pixels, mask, _ = setup
    cache = new_preview_cache()
    with use_preview_maps(cache):
        for i in range(14):
            cached_preview_filter(np.negative, np.full((512, 512, 3), i, np.uint8))
        assert 0 < cache.stats()["memory_mb"] <= 8.0
        assert cache.stats()["memory_items"] <= cache.max_memory_items
        count = cache.stats()["memory_items"]
        cached_preview_filter(np.negative, np.full((1024, 1024, 3), 123, np.uint8))
        assert cache.stats()["memory_items"] == count

        def fail(*args, **kwargs):
            raise MemoryError

        monkeypatch.setattr(cache, "get", fail)
        monkeypatch.setattr(cache, "put", fail)
        assert np.all(suite.inpaint_roi(pixels, mask)[0] == 1)
        assert np.array_equal(cached_preview_filter(np.negative, pixels), -pixels)


def test_grade_only_sliders_reuse_retouch_but_vivid_and_clipped_recovery_do_not():
    preset = get_preset("natural_family").model_copy(deep=True)
    key = build_stage1_retouch_signature(preset)
    preset.strengths.warmth_shift = -0.1
    preset.strengths.highlight_recovery = 0.63
    assert build_stage1_retouch_signature(preset) == key
    preset.adjustments.color.highlights = -19
    assert build_stage1_retouch_signature(preset) == key
    preset.adjustments.color.highlights = -20
    assert build_stage1_retouch_signature(preset) != key
    preset.adjustments.color.highlights = 0
    preset.strengths.skin_whitening = 0.6
    assert build_stage1_retouch_signature(preset) != key
    preset.look = "vivid"
    vivid = build_stage1_retouch_signature(preset)
    preset.strengths.warmth_shift = 0.33
    assert build_stage1_retouch_signature(preset) != vivid


def test_sparse_preview_deltas_preserve_every_channel_and_noncontiguous_input():
    src = np.random.default_rng(42).integers(0, 256, (600, 840, 3), dtype=np.uint8)[:, ::-1]
    copy = src.copy()
    result = copy.copy()
    result[180:223, 30:90, 1] ^= 255
    packed = pack_preview_crop(src, result)
    assert packed["delta"].nbytes < src.nbytes // 10
    view = unpack_preview_crop(src, packed)
    assert np.array_equal(view, result)
    view[0] = 0
    assert np.array_equal(unpack_preview_crop(src, packed), result)
    assert np.array_equal(src, copy)
    assert "pixels" in pack_preview_crop(src, src[..., 0].astype(np.float32))


def test_preview_sampling_protects_children_and_never_runs_on_export():
    crop = np.full((365, 427, 3), [188, 141, 115], np.uint8)
    mask = np.zeros(crop.shape[:2], np.uint8)
    mask[30:320, 65:363] = 255
    guard = np.zeros_like(mask, np.float32)
    args = (crop, crop, mask, mask, guard, guard, 302.0, None)
    assert _preview_whitening_curve(*args, False) is None
    maps = new_preview_cache()
    with use_preview_maps(maps):
        normal = _preview_whitening_curve(*args, False)
        assert normal and len(normal.offsets) == 4 and normal.offsets[3][0] > normal.offsets[0][0] > 0
        assert normal.group_lift is None
        assert _preview_whitening_curve(*args, False) == normal
        assert maps.stats()["hits"] == 1
        limited = _preview_whitening_curve(*args, True)
        assert limited and limited.offsets == (normal.offsets[0],) * 4 and limited.group_lift is None
        empty = _preview_whitening_curve(crop, crop, mask * 0, *args[3:], False)
        assert empty and empty.offsets == ((0, 0, 0),) * 4 and empty.group_lift is None
        assert maps.stats()["misses"] == 3


def test_group_fill_stays_with_the_eligible_face_and_is_disabled_in_child_safe_mode():
    crop = np.full((110, 180, 3), [194, 139, 119], np.uint8)
    mask = np.full(crop.shape[:2], 255, np.uint8)
    guard = np.zeros_like(mask, np.float32)
    args = (crop, crop, mask, mask, guard, guard, 124.0)
    with use_preview_maps(new_preview_cache()):
        backlit = _preview_whitening_curve(*args, 74.0, False)
        bright = _preview_whitening_curve(*args, 45.0, False)
        limited = _preview_whitening_curve(*args, 74.0, True)
    assert backlit and backlit.group_lift and min(backlit.group_lift) > 0
    assert bright and bright.group_lift is None
    assert limited and limited.group_lift is None
    preset = get_preset("natural_family").model_copy(deep=True)
    metrics = [SkinToneMetrics(62, 14, 16, 37), SkinToneMetrics(75, 14, 16, 57)]
    regions = [PreviewFaceRegion(face_index=i, x=i * 0.5, y=0.1, width=0.3, height=0.55) for i in (1, 0)]
    curves = {0: backlit, 1: bright}
    diag = _build_face_diagnostics(regions, metrics, preset, curves)
    assert diag[0].whitening_group_lift is None
    assert diag[1].whitening_group_lift == backlit.group_lift and diag[1].whitening_curve == backlit.offsets
    preset.child_safe = True
    assert all(d.child_safe and d.whitening_group_lift is None
               for d in _build_face_diagnostics(regions, metrics, preset, curves))


def test_gray_soft_light_tile_is_signed_strength_independent_and_omitted_on_reframe():
    base = np.full((80, 96, 3), 0.5, np.float32)
    output = base.copy()
    output[8:72, 16:48] += 0.25 * 0.04
    output[8:72, 48:80] -= 0.25 * 0.04
    bounds, origin = (36, 20, 100, 84), (20, 12)
    encoded = _preview_gray_map(base, output, 0.25, bounds, origin)
    assert encoded
    offset = (np.frombuffer(b64decode(encoded), np.uint8).reshape(64, 64).astype(np.float32) - 128) / 1536
    assert np.max(np.abs(offset[:, :32] - 0.04)) < 1 / 1536
    assert np.max(np.abs(offset[:, 32:] + 0.04)) < 1 / 1536
    assert _preview_gray_map(base, output, 0, bounds, origin) is None
    assert _preview_gray_map(base, output, 0.25, bounds, (100, 200)) is None

    preset = get_preset("natural_family").model_copy(deep=True)
    metrics = [SkinToneMetrics(63, 14, 16, 39)]
    regions = [PreviewFaceRegion(face_index=0, x=0.1, y=0.1, width=0.5, height=0.55)]
    maps = {0: encoded}
    diag = _build_face_diagnostics(regions, metrics, preset, neutral_gray_maps=maps)
    assert diag[0].neutral_gray_map == encoded
    preset.adjustments.framing.rotation = 90
    assert _build_face_diagnostics(regions, metrics, preset, neutral_gray_maps=maps)[0].neutral_gray_map is None


def test_subject_segmentation_is_only_required_when_the_grade_consumes_it():
    preset = get_preset("natural_family").model_copy(deep=True)
    skin = np.ones((20, 18), np.float32)
    preset.strengths.shadow_lift = 0
    preset.strengths.warmth_shift = -0.2
    preset.strengths.highlight_recovery = 0.9
    assert not needs_grade_subject(preset, skin)
    assert needs_grade_subject(preset, None)
    assert needs_grade_subject(preset, skin * 0)
    preset.strengths.shadow_lift = 0.2
    assert needs_grade_subject(preset, skin)
    preset.strengths.shadow_lift = 0
    preset.look = "vivid"
    assert needs_grade_subject(preset, skin)


def test_pending_mask_build_reuses_source_matte_without_replacing_the_warped_one():
    calls = []
    pixels = np.zeros((360, 440, 3), np.uint8)
    view = Image.fromarray(pixels)
    payload = np.ones((360, 440), np.float32)

    def predict(image, source_sha256):
        calls.append((image.shape, source_sha256))
        return payload

    entry = _PreviewCacheEntry(
        before=WorkingImage(pixels.astype(np.float32)),
        view=view, native_size=view.size, face_summary=FaceDetectionSummary(),
        analyzed_faces=[], base_face_metrics=[], source_sha256="a" * 64,
    )
    warped = payload * 0.5
    entry.subject_matte = warped
    entry.subject_geometry_key = ("previous",)
    for key in [("a",), ("b",)]:
        uri = build_packed_semantic_mask_b64(
            entry, Framing(), SimpleNamespace(matte=predict), None, key, reuse_source_matte=True,
        )
        assert uri and uri.startswith("data:image/png;base64,")
        assert entry.pre_subject_matte is payload
        assert entry.subject_matte is warped
    assert calls == [(pixels.shape, "a" * 64)]


def test_native_crop_cache_limits_pixels_as_well_as_history():
    cache = _FaceCropCache()
    cache.max_bytes = 128
    cache.max_items = 2

    def crop(edge):
        return CachedFaceCrop(
            np.zeros((edge, edge, 3), np.uint8), np.ones((edge, edge), np.uint8), None, 0, 0, 0, 0,
        )

    cache[(1,)] = crop(4)
    cache[(2,)] = crop(4)
    cache[(3,)] = crop(4)
    assert list(cache) == [(2,), (3,)]
    cache[(4,)] = crop(5)
    assert list(cache) == [(4,)]
    cache[(5,)] = crop(6)
    assert list(cache) == [(4,)]
