"""Exercise native-grid reuse with real resampling, cache I/O and final edge refinement."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from portrait_craft.ai_runtime import matte_source
from portrait_craft.ai_runtime.cache import AssetMapCache, compute_array_sha256
from portrait_craft.ai_runtime.coreml import COREML, CPU
from portrait_craft.ai_runtime.mlx_provider import MLX
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.preview_cache import _invoke_subject_matte
from portrait_craft.retouch.subject import MediaPipeSubjectMasker

PORTRAIT = "birefnet-portrait-fp16"
HR = "birefnet-hr-matting"


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("PORTRAIT_CRAFT_APPLE_BACKEND", "auto")
    monkeypatch.setattr(matte_source, "is_apple_silicon", lambda: True)
    monkeypatch.setitem(matte_source.MODEL_SIDES, PORTRAIT, 96)
    monkeypatch.setitem(matte_source.MODEL_SIDES, HR, 160)


def _create(root, model_id=PORTRAIT):
    side = matte_source.MODEL_SIDES[model_id]
    meta = SimpleNamespace(name="image", shape=[1, 3, side, side], type="tensor(float)")
    spec = SimpleNamespace(id=model_id, input_size=side, preprocess={})
    calls = []

    def run(_, feeds):
        x = feeds["image"]
        assert x.shape == (1, 3, side, side)
        calls.append(x.copy())
        return [x[:, 0:1]]

    session = SimpleNamespace(get_inputs=lambda: [meta], run=run)
    loaded = SimpleNamespace(session=session, provider=MLX, model_id=model_id)

    def guarded(candidates, callback, **kw):
        return SimpleNamespace(model_id=model_id, value=callback(loaded, kw["initial_tile_size"]))

    return HeavyAIVisionSuite(SimpleNamespace(
        snapshot=SimpleNamespace(
            selected_provider=COREML, available_providers=(COREML, CPU),
            active_profile=SimpleNamespace(tile_size=side), gpu=SimpleNamespace(vendor="apple"),
        ),
        resolve_slot_candidates=lambda slot: [(spec, None)] if slot == "matte" else [],
        catalog={model_id: spec}, calls=calls, pool=SimpleNamespace(run_with_oom_guard=guarded),
        map_cache=AssetMapCache(root),
    ))


def _images(shape):
    work = WorkingImage(np.random.default_rng(1234).random((*shape, 3), np.float32))
    full = np.asarray(work.to_image())
    fit = np.asarray(work.resized(125).to_image())
    return work, full, fit


@pytest.mark.parametrize("model_id", [PORTRAIT, HR])
@pytest.mark.parametrize("shape", [(681, 413), (493, 779), (177, 182), (189, 108)])
def test_fit_and_original_use_identical_network_input_and_original_result(tmp_path, model_id, shape):
    work, full, fit = _images(shape)
    control = _create(tmp_path / "control", model_id)
    before = control.predict_matte(full)[0]
    tested = _create(tmp_path / "trial", model_id)
    source = matte_source.make_source(tested.manager, work.rgb)
    assert source.digest == compute_array_sha256(full)
    assert source.pixels.nbytes == 3 * matte_source.MODEL_SIDES[model_id] ** 2
    assert not source.pixels.flags.writeable
    view = _invoke_subject_matte(
        MediaPipeSubjectMasker(vision_suite=tested), fit,
        source_sha256=compute_array_sha256(fit), matte_source=source,
    )
    assert view.shape == fit.shape[:2] and np.ptp(view) > 0
    np.testing.assert_array_equal(control.manager.calls[0], tested.manager.calls[0])
    assert len(tested.manager.calls) == 1
    reopened = _create(tmp_path / "trial", model_id)
    after = reopened.predict_matte(full)[0]
    np.testing.assert_array_equal(before, after)
    assert not reopened.manager.calls
    np.testing.assert_array_equal(after, reopened.predict_matte(full)[0])
    assert not reopened.manager.calls


def test_original_grid_does_not_leak_to_another_fit_or_tier(tmp_path):
    work, full, fit = _images((300, 400))
    suite = _create(tmp_path)
    source = matte_source.make_source(suite.manager, work.rgb)
    suite.predict_matte(fit, matte_source=source)
    modified = work.rgb[::-1].copy()
    other = matte_source.make_source(suite.manager, modified)
    suite.predict_matte(fit, matte_source=other)
    assert len(suite.manager.calls) == 2
    assert not np.array_equal(*suite.manager.calls)
    warped = np.roll(full, 2, axis=0)
    suite.predict_matte(warped)
    assert len(suite.manager.calls) == 3
    higher = _create(tmp_path, HR)
    higher.predict_matte(fit, matte_source=source)
    higher.predict_matte(full)
    assert len(higher.manager.calls) == 2
    control = _create(tmp_path / "ref", HR)
    control.predict_matte(fit)
    np.testing.assert_array_equal(higher.manager.calls[0], control.manager.calls[0])


@pytest.mark.parametrize("defect", ["nan", "bounds", "shape", "missing", "precision"])
def test_invalid_native_alpha_falls_back_to_real_inference(tmp_path, defect):
    work, full, _ = _images((319, 243))
    suite = _create(tmp_path)
    source = matte_source.make_source(suite.manager, work.rgb)
    alpha = np.zeros((96, 96), np.float32)
    if defect in ("nan", "bounds"):
        alpha[7, 7] = np.nan if defect == "nan" else 1.01
    if defect == "shape":
        alpha = alpha[:, :-1]
    if defect == "precision":
        alpha = alpha.astype(np.float16)
    suite.manager.map_cache.put(
        source.digest, "matte", PORTRAIT, {"other" if defect == "missing" else "alpha": alpha},
        matte_source.grid_key(*full.shape[:2]),
    )
    result = suite.predict_matte(full)[0]
    assert np.ptp(result) > 0 and len(suite.manager.calls) == 1
    np.testing.assert_array_equal(result, _create(tmp_path / "ref").predict_matte(full)[0])


def test_no_op_on_another_platform_small_view_or_missing_weights(tmp_path, monkeypatch):
    work, full, _ = _images((240, 320))
    suite = _create(tmp_path)
    assert matte_source.make_source(None, work.rgb) is None
    assert matte_source.make_source(suite.manager, work.rgb[:60, :50]) is None
    monkeypatch.setattr(matte_source, "is_apple_silicon", lambda: False)
    assert matte_source.make_source(suite.manager, work.rgb) is None
    monkeypatch.setattr(matte_source, "is_apple_silicon", lambda: True)
    saved = full.copy()
    monkeypatch.setattr(cv2, "resize", lambda *a, **k: (_ for _ in ()).throw(MemoryError()))
    assert matte_source.make_source(suite.manager, work.rgb) is None
    np.testing.assert_array_equal(saved, full)
    suite.manager.resolve_slot_candidates = lambda slot: []
    assert matte_source.make_source(suite.manager, work.rgb) is None


def test_native_comparison_requires_equal_inputs_and_export(monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    lab = importlib.import_module("apple_matte_reuse_lab")
    rows = []
    for trial in lab.ORDER:
        reuse = "reuse" in trial
        stages = []
        for i, stage in enumerate(lab.profile.STAGES):
            calls = [{"action": "run", "model": "matte", "provider": MLX}] if i in (0, 4) or (
                i == 2 and not reuse
            ) else []
            stages.append({
                "stage": stage, "ms": 10, "calls": calls, "decoded_rgb_sha256": "same",
                "cpu_mae": 0, "mean_rgb": 11 if i else 9,
            })
        rows.append({
            "trial": trial, "tier": "pro", "platform": "test", "revision": "test", "recipe_sha256": "recipe",
            "chip": "test", "ram_mb": 7168, "models": {"matte": PORTRAIT}, "matte": "matte",
            "inputs": [], "foundation": {}, "completed": True, "steps": stages,
            "masks": [
                {"shape": [1440, 960], "model": PORTRAIT, "native_input": reuse,
                 "inputs": ["original" if reuse else "fit"]},
                {"shape": [6000, 4000], "model": PORTRAIT, "inputs": [] if reuse else ["original"],
                 "output": "mask", "boundary": 1, "fit_mae": 0.01, "edge_mae": 0.1},
            ],
            "export": {"decoded_rgb_sha256": "export", "seconds": 30, "peak_mb": 3400, "fit_mae": 1, "fit_p99": 2},
        })
    assert lab._compare(rows)["native_mask"] == "mask"
    for row in rows:
        item = {"shape": [1120, 1040], "masks": {str(i): str(i) for i in range(16)}}
        row["timings"] = {
            "nose": {"_build_face_parsing_maps": [item]},
            "knit": {} if "reuse" in row["trial"] else {"_build_face_parsing_maps": [item]},
        }
    assert lab._compare(rows)["native_mask"] == "mask"
    rows[2]["timings"]["nose"]["_build_face_parsing_maps"][0]["masks"]["7"] = "different"
    with pytest.raises(ValueError, match="face masks changed"):
        lab._compare(rows)
    rows[2]["timings"]["nose"]["_build_face_parsing_maps"][0]["masks"]["7"] = "7"
    rows[2]["timings"]["knit"] = rows[0]["timings"]["knit"]
    with pytest.raises(ValueError, match="panning"):
        lab._compare(rows)
    rows[2]["timings"]["knit"] = {}
    rows[1]["masks"][0]["inputs"] = ["fit"]
    with pytest.raises(ValueError, match="tensor"):
        lab._compare(rows)
    rows[1]["masks"][0]["inputs"] = ["original"]
    rows[1]["export"]["decoded_rgb_sha256"] = "another file"
    with pytest.raises(ValueError, match="export"):
        lab._compare(rows)
    rows[1]["export"]["decoded_rgb_sha256"] = "export"
    rows[2]["masks"][1]["output"] = "changed"
    with pytest.raises(ValueError, match="mask"):
        lab._compare(rows)
    rows[2]["masks"][1]["output"] = "mask"
    rows[1]["steps"][2]["calls"] = rows[0]["steps"][2]["calls"]
    with pytest.raises(ValueError, match="reuse"):
        lab._compare(rows)


@pytest.mark.parametrize(("apple", "tone", "overlap", "expected"), [
    (True, 0.0, False, 0),
    (False, 0.0, False, 1),
    (True, 0.3, False, 1),
    (True, 0.0, True, 1),
])
def test_skip_offscreen_parse_only_without_body_reference(monkeypatch, apple, tone, overlap, expected):
    from portrait_craft.compute import local_provider as local
    from portrait_craft.core.presets import get_preset
    from portrait_craft.retouch.face import AnalyzedFace

    monkeypatch.setattr(local, "is_apple_silicon", lambda: apple)
    calls = []
    provider = SimpleNamespace(
        vision_suite=SimpleNamespace(
            manager=SimpleNamespace(resolve_slot_candidates=lambda slot: [slot]),
            face_parsing_crop_bounds=HeavyAIVisionSuite.face_parsing_crop_bounds,
            predict_face_parsing_for_crop=lambda arr: calls.append(arr.shape),
        ),
        body_pose_available=False,
    )
    preset = get_preset("natural_family")
    preset = preset.model_copy(update={
        "strengths": preset.strengths.model_copy(update={"neutral_gray": 0.2, "body_skin_tone": tone}),
    })
    src = np.random.default_rng(334).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    face = AnalyzedFace(
        landmarks=np.zeros((478, 2), np.float32), bounds=(24, 32, 72, 96),
        skin_mask=np.zeros((256, 256), np.uint8),
    )
    roi = (80, 40, 99, 64) if overlap else (160, 160, 179, 184)
    x, y, right, bottom = roi
    crop = WorkingImage(src[y:bottom, x:right].astype(np.float32) / 255)
    if overlap:
        # The padded face still intersects this view even though the detected box does not.
        monkeypatch.setattr(local, "build_accessory_guards", lambda *args, **kw: SimpleNamespace(
            working_skin_mask=args[2],
        ))
        monkeypatch.setattr(local, "estimate_face_mesh_normals", lambda *args: None)
        monkeypatch.setattr(local, "apply_neutral_gray", lambda data, *a, **k: data)
    rendered, _ = local.LocalComputeProvider._skin_layers(provider, crop, src, [face], preset, roi_bounds=roi)
    np.testing.assert_array_equal(rendered.rgb, crop.rgb)
    assert len(calls) == expected


@pytest.mark.parametrize(("provider", "backend"), [(CPU, "auto"), (COREML, "cpu"), (COREML, "coreml")])
def test_explicit_provider_does_not_prepare_or_reuse_mlx_grid(tmp_path, monkeypatch, provider, backend):
    work, full, fit = _images((320, 200))
    original = _create(tmp_path)
    source = matte_source.make_source(original.manager, work.rgb)
    original.predict_matte(fit, matte_source=source)
    other = _create(tmp_path)
    other.manager.snapshot.selected_provider = provider
    monkeypatch.setenv("PORTRAIT_CRAFT_APPLE_BACKEND", backend)
    assert matte_source.make_source(other.manager, work.rgb) is None
    other.predict_matte(full)
    assert len(other.manager.calls) == 1


def test_cpu_retry_does_not_poison_native_fit_cache(tmp_path):
    work, full, fit = _images((330, 236))
    suite = _create(tmp_path)
    source = matte_source.make_source(suite.manager, work.rgb)
    guarded = suite.manager.pool.run_with_oom_guard

    def retry(candidates, callback, **options):
        def cpu_attempt(loaded, tile):
            loaded.provider = CPU
            return callback(loaded, tile)

        return guarded(candidates, cpu_attempt, **options)

    suite.manager.pool.run_with_oom_guard = retry
    cpu_mask = suite.predict_matte(fit, matte_source=source)[0]
    assert len(suite.manager.calls) == 1
    np.testing.assert_array_equal(cpu_mask, suite.predict_matte(fit)[0])
    assert len(suite.manager.calls) == 1
    restored = _create(tmp_path)
    restored.predict_matte(fit, matte_source=source)
    assert len(restored.manager.calls) == 1
    assert not np.array_equal(restored.manager.calls[0], suite.manager.calls[0])
    check = _create(tmp_path / "control")
    expected = check.predict_matte(full)[0]
    np.testing.assert_array_equal(restored.predict_matte(full)[0], expected)
    np.testing.assert_array_equal(restored.manager.calls[0], check.manager.calls[0])
    assert len(restored.manager.calls) == 1


@pytest.mark.parametrize("failure", ["get", "put", "disk"])
def test_optional_grid_cache_pressure_preserves_successful_inference(tmp_path, failure, monkeypatch):
    work, full, fit = _images((344, 245))
    suite = _create(tmp_path / "trial")
    reference = _create(tmp_path / "control")
    source = matte_source.make_source(suite.manager, work.rgb)
    method = "put" if failure == "disk" else failure
    original = getattr(suite.manager.map_cache, method)
    key = matte_source.grid_key(*full.shape[:2])
    errors = []

    def constrained(*args, **kwargs):
        if args[-1] == key:
            errors.append(key)
            if failure == "disk":
                raise OSError("No space for optional cache")
            raise MemoryError
        return original(*args, **kwargs)

    monkeypatch.setattr(suite.manager.map_cache, method, constrained)
    got = suite.predict_matte(fit, matte_source=source)[0]
    np.testing.assert_array_equal(got, reference.predict_matte(fit, matte_source=source)[0])
    assert len(suite.manager.calls) == 1 and errors == [key]
    np.testing.assert_array_equal(suite.predict_matte(full)[0], reference.predict_matte(full)[0])
    assert len(suite.manager.calls) == 2


def test_masker_receives_only_supported_options(tmp_path):
    work, _, fit = _images((340, 256))
    suite = _create(tmp_path)
    source = matte_source.make_source(suite.manager, work.rgb)
    for fn, expected in [
        (lambda rgb: rgb, fit),
        (lambda rgb, *, matte_source: matte_source, source),
        (lambda rgb, *, source_sha256: source_sha256, source.digest),
    ]:
        result = _invoke_subject_matte(
            SimpleNamespace(matte=fn), fit, source_sha256=source.digest, matte_source=source,
        )
        assert result is expected
