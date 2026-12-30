"""Verify camera-format test fixtures and rejection of malformed deliveries."""

from pathlib import Path

import numpy as np
import pytest
import tifffile


@pytest.fixture
def camera(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_camera_lab

    return apple_camera_lab


@pytest.mark.parametrize("index", (0, 1, 2))
def test_camera_to_p3_roundtrip(camera, index, tmp_path):
    from portrait_craft.core.precision import save_working_image

    path = tmp_path / list(camera.CASES)[index]
    row, expected = camera._fixture(path, edge=960)
    assert row["size"] == [720, 960] and expected.shape == (960, 720, 3)
    assert row["bits"] == (10, 16, 12)[index] and row["decoded_levels"] > 256
    if index == 2:
        source = camera.RawpyAdapter().decode_to_working_srgb(path)
    else:
        source = camera.read_working_srgb(path)
    target = tmp_path / "result.tiff"
    save_working_image(source, target, export_format="tiff", compression="deflate",
                       bit_depth=16, export_color_space="display_p3")
    data, rgb = camera._inspect_tiff(target, row["size"], expected)
    assert data["passed"] and data["decoded_levels"] > 256
    assert data["littlecms_error"]["mae"] < 1 and data["preview_error"]["mae"] < 0.1
    assert rgb.shape == expected.shape
    assert camera._sha(path) == row["file_sha256"]
    if index == 0:
        rejected, _ = camera._inspect_tiff(target, row["size"], 255 - expected)
        assert not rejected["passed"]


@pytest.mark.parametrize("fault", ("precision", "profile", "orientation", "size", "quantization"))
def test_delivery_requires_color_orientation_depth_and_native_pixels(camera, tmp_path, fault):
    path = tmp_path / "wrong.tiff"
    profile = camera.DISPLAY_P3_ICC
    data = np.arange(256 * 256 * 3, dtype=np.uint16).reshape(256, 256, 3)
    if fault == "precision":
        data = data.astype(np.uint8)
    if fault == "quantization":
        data = (data // 257) * 257
    tags = [(34675, "B", len(profile), profile, False)] if fault != "profile" else []
    if fault == "orientation":
        tags.append((274, "H", 1, 6, False))
    tifffile.imwrite(path, data, photometric="rgb", compression="deflate", metadata=None, extratags=tags)
    with pytest.raises(ValueError):
        camera._inspect_tiff(path, [256 if fault != "size" else 255, 256], np.zeros(data.shape, np.uint8))


def test_dng_rejects_a_partial_bayer_cell(camera, tmp_path):
    with pytest.raises(ValueError, match="even Bayer"):
        camera._write_dng(tmp_path / "incomplete.dng", np.zeros((255, 512, 3), np.uint8))


def test_samples_allow_only_known_images_and_named_sites(camera):
    text = """
    private path
    Sort by top of stack, same collapsed (when >= 5):
           __psynch_cvwait (in libsystem_kernel.dylib) 1830
           _PyEval_EvalFrameDefault  (in Python) 34
           cv::blur(float* input)  (in cv2.abi3.so) 32
           blas_thread_server (in libopenblas64_.0.dylib) 25
           0x0ef15a (in Python) 84
           foo (in private) 99
           /private/path (in Python) 32
    Binary Images:
           0x1ab (in Python) 183
    """
    assert camera._top_sites(text) == [
        ["libsystem_kernel.dylib", "__psynch_cvwait", 1830], ["Python", "_PyEval_EvalFrameDefault", 34],
        ["cv2.abi3.so", "cv::blur", 32], ["libopenblas64_.0.dylib", "blas_thread_server", 25],
    ]
    assert camera._top_sites("private") == []


def test_watch_redacts_unrelated_processes_and_stack_text(camera, tmp_path, monkeypatch):
    engine = tmp_path / "Sensitive Name" / "portrait-craft-backend"
    table = f"""
        41 22 1024 0.0 {engine}
        42 41 6144 87.3 {engine}
        43 22 1024 0.0 {engine}-other
        44 31 1024 0.0 {engine}
        45 44 1024 0.0 {engine}
    """
    assert camera._process_snapshot(table, 22, engine) == {
        41: {"rss_mib": 1, "cpu_pct": 0.0}, 42: {"rss_mib": 6, "cpu_pct": 87.3},
    }
    (tmp_path / "engine.log").write_text("/edit/preview /system/acceleration /system/acceleration private")
    maps = tmp_path / "cache/maps"
    maps.mkdir(parents=True)
    (maps / "abc.npz").touch()
    monkeypatch.setattr(camera.os, "getpid", lambda: 22)
    monkeypatch.setattr(camera.subprocess, "check_output", lambda *a, **k: table)

    def sample(args, **kwargs):
        assert args[:2] == ["/usr/bin/sample", "42"]
        Path(args[-1]).write_text("private rawpy\nCall graph: libraw private mlx mlx lock\nBinary Images: Metal")

    monkeypatch.setattr(camera.subprocess, "run", sample)
    data = camera._progress(tmp_path, engine, True, "abc")
    assert data["maps"] == 1 and data["alpha_present"]
    assert data["state_responses"] == 2 and data["preview_responses"] == 1
    frames = data["processes"][1]["frames"]
    assert frames["mlx"] == 2 and frames["libraw"] == 1 and sum(frames.values()) == 3
    assert "private" not in str(data) and "Sensitive Name" not in str(data)
    assert not (tmp_path / "sample.txt").exists()


@pytest.mark.parametrize("fault", ("models", "rawpy", "foundation", "order", "preview_sha256",
                                   "before_sha256", "size", "file_sha256", "decoded_rgb_sha256", "faces",
                                   "missing_poll", "long_poll", "control_poll"))
def test_control_requires_same_engine_inputs_order_and_pixels(camera, fault):
    from copy import deepcopy

    scenario = {"completed": True, "models": {"matte": "m"}, "rawpy": "1", "foundation": {"f": "a"},
                "concurrent_polling": False, "chip": "M1", "ram_mb": 7168, "photos": {}}
    for kind in ("heic", "tiff", "dng"):
        scenario["photos"][kind] = {
            "size": [384, 512], "file_sha256": "a", "decoded_rgb_sha256": "b", "faces": 1,
            "before_sha256": "c", "preview_sha256": "d", "preview_s": 30,
        }
    control = deepcopy(scenario)
    for photo in scenario["photos"].values():
        photo["matte_evidence"] = {"polls_s": [0.1, 0.3]}
    scenario["control"] = control
    camera._verify_control(scenario)
    if fault == "order":
        control["photos"]["heic"] = control["photos"].pop("heic")
    elif fault == "missing_poll":
        scenario["photos"]["dng"]["matte_evidence"]["polls_s"] = []
    elif fault == "long_poll":
        scenario["photos"]["dng"]["matte_evidence"]["polls_s"] = [31]
    elif fault == "control_poll":
        control["photos"]["dng"]["matte_evidence"] = {"polls_s": [0.5]}
    elif fault in control:
        control[fault] = None
    else:
        control["photos"]["dng"][fault] = None
    with pytest.raises(ValueError):
        camera._verify_control(scenario)


def test_unpolled_control_does_not_query_pool_until_both_frames(camera, monkeypatch, tmp_path):
    event_order = []
    original = tmp_path / "source"
    original.write_bytes(b"test")
    images = np.full((8, 8, 3), 100, np.uint8)
    item = {"kind": "dng", "size": [8, 8], "file_sha256": camera._sha(original), "decoded_rgb_sha256": "a" * 64}

    def preview(port, route, payload, *, timeout):
        assert timeout == 1500 and route == "/edit/preview?delivery=url"
        assert payload["input_path"] == str(original)
        event_order.append("preview")
        return {"before": "before", "after": "after", "source_size": [8, 8], "faces": 2}

    def frame(port, route):
        event_order.append(route)
        return images + (10 if route == "after" else 0)

    def pool(port, tier):
        event_order.append("pool")
        return {}

    monkeypatch.setattr(camera, "request", preview)
    monkeypatch.setattr(camera, "_frame", frame)
    monkeypatch.setattr(camera, "_inspect_pool", pool)
    monkeypatch.setattr(camera, "_preview_with_matte", lambda *a, **kw: pytest.fail("polling during control"))
    report = {"control": {"models": {"matte": "model"}}}
    fixtures = {original: (item, images)}
    args = (1, tmp_path, tmp_path / "engine", "pro", {}, report, tmp_path / "report.json", fixtures)
    assert camera._previews(*args, poll=False) == {}
    assert event_order == ["preview", "before", "after", "pool"]
    assert report["control"]["photos"]["dng"]["edit_mae"] == 10 and "photos" not in report
    assert "edit_mae" not in item
    (tmp_path / "cache/maps").mkdir(parents=True)
    (tmp_path / "cache/maps/stale.npz").touch()
    with pytest.raises(ValueError, match="empty camera cache"):
        camera._previews(*args, poll=False)


def _catalog(expected):
    return {
        "models": [{"id": model, "slot": slot, "active_for_slot": True, "installed": True,
                    "recommended_for_current_tier": True} for slot, model in expected.items()],
        "acceleration": {
            "hardware": {"effective_tier": "pro"},
            "runtime_config": {"tier_override": "pro", "model_preference": "quality", "execution_mode": "serial"},
            "slots": {k: {"active_model_id": v} for k, v in expected.items()},
            "pool": {"oom_events": 0, "last_fallback_reason": None, "loaded_models": [
                {"model_id": expected["matte"], "provider": "MLXExecutionProvider"},
            ]},
        },
    }


@pytest.mark.parametrize("fault", ("inactive", "absent", "stale", "duplicate", "installed", "recommended_for_current_tier",
                                   "tier_override", "execution_mode", "model_preference", "oom_events", "last_fallback_reason"))
def test_model_center_must_keep_the_whole_pack_active(camera, fault):
    expected = {k: k + "_model" for k in camera.SLOTS}
    info = _catalog(expected)
    assert camera._check_catalog(info, "pro", expected) == {"matte_model": "MLXExecutionProvider"}
    state = info["acceleration"]
    if fault == "inactive":
        info["models"][0]["active_for_slot"] = False
    elif fault == "absent":
        info["models"].pop()
    elif fault == "stale":
        state["slots"]["matte"]["active_model_id"] = "old"
    elif fault == "duplicate":
        info["models"].append(info["models"][0])
    elif fault in state["pool"]:
        state["pool"][fault] = 1
    elif fault in state["runtime_config"]:
        state["runtime_config"][fault] = None
    else:
        info["models"][0][fault] = False
    with pytest.raises(ValueError):
        camera._check_catalog(info, "pro", expected)


@pytest.mark.parametrize("fault", (None, "repeated_input", "stale_exposure", "wrong_reopen", "no_poll", "alpha"))
def test_album_switches_photos_with_live_status_and_returns_to_originals(camera, tmp_path, monkeypatch, fault):
    import hashlib
    from threading import Event

    original = np.full((8, 8, 3), 120, np.uint8)
    expected = {k: k + "_model" for k in camera.SLOTS}
    first = tmp_path / "first.tif"
    first.write_bytes(b"test")
    item = {"size": [8, 8], "decoded_rgb_sha256": "1" * 64, "kind": "tiff", "file_sha256": camera._sha(first),
            "before_sha256": hashlib.sha256(original).hexdigest(), "preview_sha256": hashlib.sha256(original + 8).hexdigest()}
    report = {"models": expected, "photos": {"tiff": item}}
    monkeypatch.setitem(camera.MODEL_SIDES, expected["matte"], 4)
    queried = Event()
    alpha = {}

    def fixture(file, *, edge):
        file.write_bytes(str(edge).encode())
        queried.clear()
        return {"size": [8, 8], "kind": camera.CASES[file.name][0], "file_sha256": camera._sha(file),
                "decoded_rgb_sha256": "1" * 64 if fault == "repeated_input" else camera._sha(file)}, original

    def request(port, route, payload=None, *, timeout):
        if route == "/api/models":
            queried.set()
            return _catalog(expected)
        assert route == "/edit/preview?delivery=url"
        fresh = Path(payload["input_path"]) != first
        adjusted = payload["adjustments"]["color"]["exposure"] < 0
        if fresh and not adjusted and fault != "no_poll":
            assert queried.wait(3)
        drop = (adjusted and fault != "stale_exposure") or (not fresh and fault == "wrong_reopen")
        return {"before": original, "after": original + (1 if drop else 8), "source_size": [8, 8], "faces": 1}

    def snapshot(cache, key, side):
        alpha[key] = alpha.get(key, 0) + 1
        return {"key": key, "inode": alpha[key] if fault == "alpha" else 1}

    def wait(futures, *, timeout):
        from concurrent.futures import wait as actual_wait
        assert timeout == 0.7
        return actual_wait(futures, timeout=2 if fault == "no_poll" else 0.005)

    monkeypatch.setattr(camera, "_fixture", fixture)
    monkeypatch.setattr(camera, "_frame", lambda port, image: image)
    monkeypatch.setattr(camera, "_alpha_snapshot", snapshot)
    monkeypatch.setattr(camera, "request", request)
    monkeypatch.setattr(camera, "wait", wait)
    monkeypatch.setattr(camera, "_write_report", lambda *args: None)
    recipe = {"adjustments": {"color": {"exposure": 0.25}}}
    args = (1, tmp_path, tmp_path / "engine", "pro", recipe, report, tmp_path / "report.json", {first: (item, original)})
    if fault:
        with pytest.raises(ValueError):
            camera._album(*args)
        assert not report["album"]["completed"]
    else:
        camera._album(*args)
        out = report["album"]
        assert out["completed"] and len(alpha) == len(out["new"]) == 6
        assert all(v["model_center_s"] and v["exposure_drop"] == 7 for v in out["new"])
        assert out["reopened"]["tiff"]["preview_sha256"] == item["preview_sha256"]
        assert recipe["adjustments"]["color"]["exposure"] == 0.25
