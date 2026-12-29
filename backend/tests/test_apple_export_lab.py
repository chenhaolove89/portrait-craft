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
        packet = json.loads(input)
        assert packet.pop("sessionHeader") == lab._TEST_SESSION
        assert packet == {"port": 4321, "route": "/edit/preview", "payload": {"input_path": "人像.png"}}
        return SimpleNamespace(stdout=json.dumps({"webkit": {"page": page, "milliseconds": elapsed}}))

    monkeypatch.setattr(lab.subprocess, "run", probe)
    args = (4321, "/edit/preview", {"input_path": "人像.png"}, Path("probe"))
    if page == "tauri://localhost/" and elapsed:
        assert lab._preview(*args)["webkit"]["milliseconds"] == elapsed
    else:
        with pytest.raises(ValueError, match="WebKit"):
            lab._preview(*args)


@pytest.mark.parametrize("defect", ["none", "single", "orange", "blue", "both", "small_cluster"])
def test_project_sample_local_color_catches_bad_export_despite_low_overall_mae(lab, defect):
    preview = Image.new("RGB", (960, 1440), (20, 22, 24))
    exported = preview.copy()
    if defect != "none":
        side = {"single": 1, "small_cluster": 5}.get(defect, 20)
        color = (20, 22, 60) if defect == "blue" else (60, 22, 24)
        exported.paste(color, (800, 1130, 800 + side, 1130 + side))
        if defect == "both":
            preview = exported.copy()
    assert np.abs(np.asarray(exported, np.float32) - np.asarray(preview, np.float32)).mean() < 0.01
    checks = lab._knit_check(preview, exported)
    assert checks["knit_right"]["passed"] is (defect in {"none", "single"})
    assert checks["knit_lower"]["passed"]


def test_fixed_reference_crops_require_known_geometry(lab, tmp_path):
    tiny = Image.new("RGB", (24, 36))
    with pytest.raises(ValueError, match="960"):
        lab._knit_check(tiny, tiny)
    with pytest.raises(ValueError, match="24 MP"):
        lab._native_details(tiny, tmp_path / "pro.json", "pro")


def test_fresh_and_incremental_installs_use_the_real_download_routes(lab, tmp_path, monkeypatch):
    import hashlib
    import time
    from types import SimpleNamespace

    import httpx
    from fastapi.testclient import TestClient

    from portrait_craft.ai_runtime.manager import ModelManager
    from portrait_craft.ai_runtime.manifest import (
        load_builtin_manifest,
        load_extended_onnx_manifest,
    )
    from portrait_craft.api.app import create_app
    from portrait_craft.compute.local_provider import LocalComputeProvider
    from portrait_craft.runtime import create_container

    # Retain the real recommendations, auxiliary files and paths. Only the HTTP
    # bodies and their manifest sizes/hashes are tiny deterministic fixtures.
    catalog = load_builtin_manifest().merged(load_extended_onnx_manifest())
    payload = b"offline weight fixture"
    stamp = {"size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    catalog.models = [
        spec.model_copy(update={
            **stamp, "auxiliary_files": [a.model_copy(update=stamp) for a in spec.auxiliary_files],
        })
        for spec in catalog.models
    ]
    transfers = []

    def respond(req):
        transfers.append(req.url.path)
        return httpx.Response(200, content=payload)

    manager = ModelManager(
        models_dir=tmp_path / "models", catalog=catalog, strict_commercial_edition=False,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    container = create_container(
        data_dir=tmp_path / "app", edition="personal", server_mode="all-in-one",
        local_compute=LocalComputeProvider(model_manager=manager, strict_commercial_edition=False),
    )
    monkeypatch.setattr(lab, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: time.sleep(0.01)))
    app = create_app(container, review_admin_token=lab._TEST_SESSION, require_admin_token=True)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        def engine_request(_port, route, payload=None, *, headers, timeout):
            assert headers["X-Review-Admin-Token"] == lab._TEST_SESSION and timeout > 0
            response = client.get(route, headers=headers) if payload is None else client.post(route, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()

        monkeypatch.setattr(lab, "engine_request", engine_request)
        report = {}
        lab._install_both(1, tmp_path / "install.json", report, manager.models_dir)
        assert lab._TEST_SESSION not in (tmp_path / "install.json").read_text(encoding="utf-8")
        pro, ultra = report["packs"]
        assert pro["attempts"] == [{"requested": 14, "failed": []}]
        assert pro["new_bytes"] == 16 * len(payload)
        assert pro["reused"] == []
        assert ultra["reused"] == sorted(set(pro["models"]) & set(ultra["models"]))
        assert ultra["attempts"] == [{"requested": 14 - len(ultra["reused"]), "failed": []}]
        assert len(transfers) * len(payload) == pro["new_bytes"] + ultra["new_bytes"]
        with pytest.raises(ValueError, match="destination"):
            lab._install_pack(1, "pro", tmp_path / "elsewhere", {})
        with pytest.raises(ValueError, match="Previously installed"):
            lab._install_pack(1, "pro", manager.models_dir, {})
