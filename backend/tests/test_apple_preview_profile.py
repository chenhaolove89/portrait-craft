"""Keep the source timing probe tied to the same input, controls and complete outputs."""

import hashlib
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def timing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_preview_profile

    return apple_preview_profile


@pytest.mark.parametrize("fault", ["good", "missing", "foreign", "changed", "duplicate", "uninstalled", "empty"])
def test_verified_foundation_files_match_the_sidecar(timing, tmp_path, monkeypatch, fault):
    file = tmp_path / "face.task"
    data = b"model"
    digest = hashlib.sha256(data).hexdigest()
    spec = SimpleNamespace(filename=file.name, sha256=digest, size_bytes=len(data))
    monkeypatch.setattr(timing, "FOUNDATION_MODELS", (spec,))
    file.write_bytes(b"other" if fault == "changed" else data)
    if fault == "missing":
        file.unlink()
    entry = {
        "filename": "extra.task" if fault == "foreign" else file.name,
        "local_path": str(file), "installed": fault != "uninstalled", "sha256": digest,
    }
    entries = {"empty": [], "duplicate": [entry, entry]}.get(fault, [entry])

    class Client:
        def get(self, route):
            assert route == "/models/foundation"
            return self

        def raise_for_status(self):
            return self

        def json(self):
            return {"models": entries}

    if fault == "good":
        assert timing._foundation_hashes(Client()) == {file.name: digest}
    else:
        with pytest.raises(ValueError):
            timing._foundation_hashes(Client())


def test_timing_rejects_incomplete_or_inconsistent_profiles(timing):
    rows = []
    for trial in timing.ORDER:
        cpu = trial.startswith("cpu")
        steps = []
        for i, stage in enumerate(timing.STAGES):
            steps.append({
                "stage": stage, "ms": i + 1, "mean_rgb": 10 + 3 * min(1, i),
                "decoded_rgb_sha256": ("a" if cpu else "b") * 64, "cpu_mae": 0 if cpu else 0.1,
                "calls": [{"model": "matte.onnx", "provider": timing.CPU if cpu else timing.MLX, "action": "run"}],
            })
        rows.append({
            "trial": trial, "completed": True, "tier": "pro", "steps": steps, "inputs": ["a", "b"],
            "foundation": {"face.task": "f" * 64},
            "models": {"matte": "test"}, "matte": "matte.onnx", "platform": "macOS",
            "chip": "Apple M1", "ram_mb": 16384, "revision": "a" * 40, "recipe_sha256": "d" * 64,
        })
    assert timing._compare(rows)["knit"] == [4] * 4
    for bad in (rows[:3], rows[::-1]):
        with pytest.raises(ValueError):
            timing._compare(bad)
    for key, value in [
        ("completed", False), ("chip", "different"), ("revision", "c" * 40), ("inputs", ["b", "a"]),
        ("models", {}), ("foundation", {}), ("recipe_sha256", "c" * 64), ("steps", steps[:-1]),
    ]:
        bad = deepcopy(rows)
        bad[2][key] = value
        with pytest.raises(ValueError):
            timing._compare(bad)
    for i, j, key, value in [
        (0, 0, "calls", []), (1, 2, "calls", steps[2]["calls"]), (1, 4, "cpu_mae", 9),
        (1, 0, "ms", -1), (1, 1, "mean_rgb", 10), (3, 5, "decoded_rgb_sha256", "f" * 64),
        (2, 3, "decoded_rgb_sha256", "e" * 64),
    ]:
        bad = deepcopy(rows)
        bad[i]["steps"][j][key] = value
        with pytest.raises(ValueError):
            timing._compare(bad)


def test_native_frame_cannot_be_replaced_by_scaled_or_stale_image(timing):
    response = {
        "faces": 1, "roi_box": [1275, 1950, 750, 900], "source_size": [4000, 6000], "full_resolution_roi": True,
    }
    image = Image.new("RGB", (750, 900))
    image.putpixel((0, 0), (200, 90, 40))
    timing._check_frame(response, "nose", image)
    for step in ("knit", "switch", "return"):
        with pytest.raises(ValueError):
            timing._check_frame(response, step, image)
    with pytest.raises(ValueError):
        timing._check_frame(response, "nose", Image.new("RGB", image.size))


def test_ort_probe_restores_original_methods_and_omits_paths_and_pixels(timing, monkeypatch):
    import onnxruntime as ort

    class Session:
        def __init__(self, model):
            self.provider = timing.CPU

        def get_providers(self):
            return [self.provider]

        def run(self, outputs, feed):
            return feed

    monkeypatch.setattr(ort, "InferenceSession", Session)
    before = Session.__init__, Session.run
    events = []
    inputs = {"input": np.ones((16, 16), dtype=np.float32)}
    with timing._record(events):
        session = Session(Path("private") / "file.onnx")
        assert session.run(None, inputs) is inputs
    assert before == (Session.__init__, Session.run)
    assert [r["action"] for r in events] == ["open", "run"]
    assert all(set(r) == {"model", "action", "provider", "ms"} and r["model"] == "file.onnx" for r in events)
