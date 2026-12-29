"""Exercise the export checker without reading private photos or loading a Mac package."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_export_lab

    return apple_export_lab


def test_headers_only(lab, tmp_path, monkeypatch):
    np.savez(tmp_path / "alpha.npz", matte=np.zeros((15, 21), dtype=np.float32))
    np.savez(tmp_path / "photo.npz", restored_rgb=np.zeros((15, 21, 3), dtype=np.float32))
    np.savez(tmp_path / "extra.npz", other=[1])
    with monkeypatch.context() as context:
        context.setattr(np, "load", lambda *a, **k: pytest.fail("Avoid loading large images"))
        assert lab._cache_shapes(tmp_path) == {"matte": [[15, 21]], "restored_rgb": [[15, 21, 3]]}
    np.savez(tmp_path / "invalid.npz", matte=np.zeros((15, 21), dtype=np.uint8))
    with pytest.raises(ValueError, match="precision"):
        lab._cache_shapes(tmp_path)


@pytest.mark.parametrize("issue", ["none", "changed", "exposure", "small", "fallback", "missing", "warnings", "drift", "replaced"])
def test_editor_workload_protects_input_and_compares_export(lab, tmp_path, monkeypatch, issue):
    cache = tmp_path / "cache/maps"
    cache.mkdir(parents=True)
    size = (24, 36)
    selected = {"matte": "birefnet-portrait-fp16", "restore": "scunet-psnr-denoise"}
    report = {"tier": "pro"}
    exported = None

    def frame(port, name):
        level = 50 if name != "edited" or issue == "exposure" else 64
        return Image.new("RGB", size, (level, level, level))

    def reply(port, route, payload=None, **kwargs):
        nonlocal exported
        if route == "/system/acceleration":
            return {
                "hardware": {"gpu": {"name": "test"}, "ram_total_mb": 16384, "effective_tier": "pro"},
                "slots": {k: {"active_model_id": v} for k, v in selected.items()},
                "pool": {"loaded_models": [], "oom_events": 0, "last_fallback_reason": "CPU" if issue == "fallback" else None},
            }
        if route.startswith("/edit/preview"):
            assert "delivery=url" in route
            changed = issue == "replaced" and payload["adjustments"]["color"]["exposure"] > 0
            np.savez(cache / "matte.npz", matte=np.full((36, 24), float(changed), np.float32))
            if issue != "missing":
                np.savez(cache / "restore.npz", restored_rgb=np.zeros((36, 24, 3), np.float32))
            adjusted = payload["adjustments"]["color"]["exposure"] > 0
            return {"before": "source", "after": "edited" if adjusted else "base", "source_size": list(size), "faces": 1}
        if route == "/jobs":
            assert not payload["create_psd"] and payload.get("export_max_edge") is None
            if issue == "changed":
                next(Path(payload["input_dir"]).glob("*.png")).write_bytes(b"modified")
            exported = Path(payload["output_dir"]) / "result.jpg"
            exported.parent.mkdir()
            image = frame(port, "base" if issue == "drift" else "edited")
            if issue == "small":
                image = image.resize((12, 18))
            image.save(exported)
            return {"job_id": "example"}
        assert route == "/jobs/example"
        result = {"output_export_path": str(exported), "warnings": ["warning"] if issue == "warnings" else []}
        return {"status": "completed", "results": [result]}

    monkeypatch.setattr(lab, "_frame", frame)
    monkeypatch.setattr(lab, "request", reply)
    args = (1234, tmp_path, tmp_path / "pro.json", report, np.zeros((36, 24, 3), np.uint8))
    if issue != "none":
        with pytest.raises(ValueError):
            lab.exercise(*args)
    else:
        lab.exercise(*args)
        assert report["steps"][-1]["preview_mae"] == 0
        assert report["steps"][-1]["source_unchanged"]
        assert (tmp_path / "pro-preview.png").is_file()
        assert (tmp_path / "pro-export.png").is_file()


@pytest.mark.parametrize("page,elapsed", [("tauri://localhost/", 153240), ("about:blank", 4), ("tauri://localhost/", 0)])
def test_webkit_preview_uses_desktop_scheme(lab, monkeypatch, page, elapsed):
    import json
    from types import SimpleNamespace

    def probe(cmd, *, input, stdout, text, check, timeout):
        assert cmd == [Path("probe")] and text and check and timeout >= 1500
        assert json.loads(input) == {"port": 4321, "route": "/edit/preview", "payload": {"input_path": "人像.png"}}
        return SimpleNamespace(stdout=json.dumps({"webkit": {"page": page, "milliseconds": elapsed}}))

    monkeypatch.setattr(lab.subprocess, "run", probe)
    args = (4321, "/edit/preview", {"input_path": "人像.png"}, Path("probe"))
    if page == "tauri://localhost/" and elapsed:
        assert lab._preview(*args)["webkit"]["milliseconds"] == elapsed
    else:
        with pytest.raises(ValueError, match="WebKit"):
            lab._preview(*args)
