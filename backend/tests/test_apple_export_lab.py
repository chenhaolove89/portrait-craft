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


@pytest.mark.parametrize(("tier", "ram", "edge", "mode"), [
    ("pro", 7168, 256, "fp16"), ("ultra", 7168, 256, "block"),
    ("pro", 16384, 384, "fp16"), ("ultra", 32768, 512, "block"),
])
def test_export_records_only_successful_denoising_calls(lab, tier, ram, edge, mode):
    report = {"tier": tier, "ram_mb": ram}
    sample = {"shape": [1, 3, edge, edge], "precision": mode, "calls": 5}
    verified = lab._verify_export_tiles(report, [sample, {**sample, "calls": 121}])
    assert verified == {"edge": edge, "precision": mode, "max_observed_calls": 121, "observations": 2}
    for invalid in ([], [{"calls": 30}], [{**sample, "calls": 1}], [sample, {**sample, "precision": "fp32"}],
                    [{**sample, "shape": [1, 3, 128, 128]}], [{**sample, "calls": True}]):
        with pytest.raises(ValueError):
            lab._verify_export_tiles(report, invalid)


def test_rgb_digest_covers_all_rows_and_ignores_metadata(lab):
    import hashlib

    picture = Image.fromarray(np.random.default_rng(5).integers(0, 256, size=(259, 201, 3), dtype=np.uint8))
    expected = hashlib.sha256(picture.tobytes()).hexdigest()
    picture.info["comment"] = "local test"
    assert lab._rgb_sha(picture) == expected
    picture.putpixel((200, 258), (0, 0, 0))
    assert lab._rgb_sha(picture) != expected


@pytest.mark.parametrize("issue", ["ok", "failed", "missing", "duplicate", "changed", "cache", "warning", "flat", "size"])
def test_followup_batch_requires_two_preserved_sources_and_distinct_full_outputs(lab, tmp_path, monkeypatch, issue):
    inputs = {768: (31, 37), 1024: (41, 53)}
    rows = []
    cache = tmp_path / "cache/maps"
    cache.mkdir(parents=True)

    def sample(i, edge, noise_sigma):
        w, h = inputs[edge]
        return np.random.default_rng(i).integers(0, 256, size=(h, w, 3), dtype=np.uint8)

    def reply(port, route, payload=None, **kwargs):
        if route == "/jobs":
            assert payload["export_format"] == "jpg" and payload["preset"] == "vivid_portrait"
            folder = Path(payload["output_dir"])
            folder.mkdir()
            for i, original in enumerate(sorted(Path(payload["input_dir"]).glob("*.png"))):
                out = folder / f"{i}.jpg"
                with Image.open(original) as photo:
                    width, height = photo.size
                    if issue == "size":
                        photo.resize((width // 2, height // 2)).save(out)
                    elif issue == "flat":
                        Image.new("RGB", photo.size, "white").save(out)
                    else:
                        photo.save(out)
                if issue == "changed":
                    original.write_bytes(b"changed")
                if issue != "cache":
                    np.savez(cache / f"test{i}.npz", matte=np.zeros((height, width), np.float32),
                             restored_rgb=np.zeros((height, width, 3), np.float32))
                rows.append({"source_path": str(original), "output_export_path": str(out),
                             "status": "succeeded", "warnings": ["test"] if issue == "warning" else []})
            return {"job_id": "batch"}
        if route == "/jobs/batch":
            return {"status": "failed" if issue == "failed" else "completed", "succeeded_images": 2,
                    "results": rows[:1] if issue == "missing" else ([rows[0]] * 2 if issue == "duplicate" else rows[::-1])}
        assert route == "/system/acceleration"
        return {"pool": {"oom_events": 0, "last_fallback_reason": None, "loaded_models": []},
                "hardware": {"effective_tier": "pro"}}

    monkeypatch.setattr(lab, "sample_image", sample)
    monkeypatch.setattr(lab, "request", reply)
    args = (1234, tmp_path, "pro", {"preset": "vivid_portrait"})
    if issue == "ok":
        result = lab._followup_batch(*args)
        assert result["sources_unchanged"] and result["warning_count"] == 0
        assert [row["size"] for row in result["images"]] == [[31, 37], [41, 53]]
    else:
        with pytest.raises(RuntimeError if issue == "failed" else ValueError):
            lab._followup_batch(*args)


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


@pytest.mark.parametrize("issue", [
    "ok", "retry", "partial", "mixed", "input", "pixels", "batch", "models", "missing",
    "engine_id", "tier", "fallback", "precision", "incomplete",
])
def test_compare_actual_pixels_across_mac_versions_and_retries(issue, tmp_path, monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import compare_mac_exports

    for suffix, platform, attempt in (("", "15", 2), ("-current", "26", 1)):
        meta = {"platform": platform, "revision": "b" * 40, "engine_sha256": "a" * 64, "completed": True}
        if issue == "engine_id":
            meta["engine_sha256"] = ""
        if issue == "mixed" and suffix:
            meta["engine_sha256"] = "c" * 64
        packs = []
        for tier in ("pro", "ultra"):
            packs.append({"tier": tier, "verified": True, "models": {tier: "c" if issue == "models" and suffix else "a"}})
            source = "f" * 64 if issue == "input" and suffix else "a" * 64
            rgb = "0" * 64 if issue == "pixels" and suffix else "1" * 64
            followup = "2" * 64 if issue == "batch" and suffix else "3" * 64
            precision = {"pro": "fp16", "ultra": "block"}[tier]
            row = {
                **meta, "tier": "pro" if issue == "tier" else tier, "source_sha256": source,
                "steps": [{"name": "export", "size": [4000, 6000], "source_unchanged": True,
                           "warning_count": 0, "decoded_rgb_sha256": rgb, "sha256": platform * 32,
                           "oom": 0, "fallback": "cpu" if issue == "fallback" else None,
                           "denoise_export": {"max_observed_calls": 1 if issue == "incomplete" else 5,
                                              "precision": "fp32" if issue == "precision" else precision}}],
                "followup_batch": {
                    "sources_unchanged": True, "warning_count": 0, "oom": 0, "fallback": None,
                    "images": [{"size": size, "source_sha256": "4" * 64, "decoded_rgb_sha256": followup}
                               for size in ([576, 768], [768, 1024])],
                },
            }
            if issue == "missing" and suffix:
                row["followup_batch"]["images"].pop()
            p = tmp_path / f"editor-{tier}{suffix}-{attempt}"
            p.mkdir()
            (p / f"{tier}.json").write_text(json.dumps(row))
        p = tmp_path / f"editor-install{suffix}-{attempt}"
        p.mkdir()
        (p / "install.json").write_text(json.dumps({**meta, "packs": packs}))

    if issue in {"retry", "partial"}:
        (tmp_path / f"editor-pro-{1 if issue == 'retry' else 3}").mkdir()
    if issue not in {"ok", "retry", "pixels", "batch"}:
        with pytest.raises(ValueError):
            compare_mac_exports.compare(tmp_path)
        return
    review = compare_mac_exports.compare(tmp_path)
    assert review["attempts"] == {"15": 2, "26": 1}
    assert review["all_pixels_equal"] is (issue not in {"pixels", "batch"})
