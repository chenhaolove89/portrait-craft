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


@pytest.mark.parametrize("fault", [
    "ok", "evicted", "new_mtime", "wrong_key", "wrong_type", "wrong_size", "nan", "constant", "out_of_range",
    "stale", "cpu_preview", "late_cpu", "rewritten", "changed", "no_native", "wrong_native", "direct", "no_direct",
])
def test_matte_evidence_requires_a_fresh_model_specific_grid_and_native_map(lab, monkeypatch, tmp_path, fault):
    model = "birefnet-hr-matting"
    monkeypatch.setitem(lab.MODEL_SIDES, model, 12)
    direct = fault in {"direct", "no_direct"}
    w, h = (9, 12) if direct else (18, 24)
    digest = "7" * 64
    key = lab.AssetMapCache.make_key(digest, "matte", model, lab.grid_key(h, w))
    alpha = np.linspace(0, 1, 144, dtype=np.float32).reshape(12, 12)
    target = tmp_path / (key + ".npz")
    if fault == "stale":
        np.savez(target, alpha=alpha)
    if fault == "wrong_size":
        alpha = alpha[:10]
    if fault == "wrong_type":
        alpha = alpha.astype(np.float16)
    if fault == "nan":
        alpha[0, 0] = np.nan
    if fault == "constant":
        alpha[:] = 0
    if fault == "out_of_range":
        alpha[0, 0] = -1

    def preview(port, route, payload, webkit):
        if not direct:
            np.savez(tmp_path / "wrong.npz" if fault == "wrong_key" else target, alpha=alpha)
        return {"faces": 1}

    provider = "CPUExecutionProvider" if fault == "cpu_preview" else lab.MLX
    providers = {} if fault in {"evicted", "no_direct"} else {model: provider}
    monkeypatch.setattr(lab, "_preview", preview)
    monkeypatch.setattr(lab, "_inspect_pool", lambda port, tier: {"providers": providers})

    def exercise():
        response, info = lab._preview_with_matte(
            1, "/edit/preview", {}, None, cache=tmp_path, tier="ultra", model=model, original=digest, size=[w, h],
        )
        assert response["faces"] and info["preview_provider"] == providers.get(model)
        if fault == "new_mtime":
            target.touch()
        if fault == "rewritten":
            np.savez(tmp_path / "replacement.npz", alpha=alpha)
            (tmp_path / "replacement.npz").replace(target)
        lab._verify_matte(tmp_path, info, "exposure")
        if fault == "changed":
            np.savez(target, alpha=1 - alpha)
        if fault == "late_cpu":
            lab._observe_matte({model: lab.MLX}, {model: "CPUExecutionProvider"}, model)
        if fault != "no_native":
            native = lab.AssetMapCache.make_key(digest, "matte", model, f"source-v2_{h}x{w}")
            matte = np.zeros((h, w), np.float32)
            np.savez(tmp_path / (native + ".npz"), matte=matte.T if fault == "wrong_native" else matte)
        lab._verify_matte(tmp_path, info, "export")
        assert info["native_matte_verified"]
        if direct:
            assert info["alpha"] is None and "alpha_unchanged_after_export" not in info
        else:
            assert info["alpha_unchanged_after_exposure"] and info["alpha_unchanged_after_export"]

    if fault in {"ok", "evicted", "new_mtime", "direct"}:
        exercise()
    else:
        with pytest.raises(ValueError):
            exercise()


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
    "engine_id", "tier", "fallback", "precision", "incomplete", "preview", "grid", "provider", "unverified",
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
                "matte_evidence": {
                    "model": "birefnet-portrait-fp16" if tier == "pro" else "birefnet-hr-matting",
                    "preview_provider": "CPUExecutionProvider" if issue == "provider" else None,
                    "original_size": [4000, 6000], "native_matte_key": "d" * 64,
                    "alpha": {"key": "2" * 64, "shape": [1024 if tier == "pro" else 2048] * 2,
                              "sha256": "8" * 64 if issue == "grid" and suffix else "7" * 64},
                    "alpha_unchanged_after_exposure": True, "alpha_unchanged_after_export": True,
                    "native_matte_verified": issue != "unverified",
                },
                "steps": [{"name": "preview", "decoded_rgb_sha256": "9" * 64 if issue == "preview" and suffix else "6" * 64},
                          {"name": "exposure", "decoded_rgb_sha256": "a" * 64},
                          {"name": "export", "size": [4000, 6000], "source_unchanged": True,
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
    if issue not in {"ok", "retry", "pixels", "batch", "preview", "grid"}:
        with pytest.raises(ValueError):
            compare_mac_exports.compare(tmp_path)
        return
    review = compare_mac_exports.compare(tmp_path)
    assert review["attempts"] == {"15": 2, "26": 1}
    assert review["all_pixels_equal"] is (issue not in {"pixels", "batch", "preview", "grid"})


def test_new_workspace_recipe_keeps_restoration_off(lab, tmp_path):
    import json

    edits = {"restore": {"mode": "off", "strength": 0, "face_restore_enabled": False}, "color": {"exposure": 0}}
    recipe = {
        "preset": "natural_family", "strength_overrides": {"skin_smoothing": 0.22},
        "adjustments": edits, "face_edits": [],
    }
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))
    assert lab._starter_recipe(path) == recipe
    for mutated in (
        {"preset": "vivid_portrait"}, {"face_edits": [{}]}, {"strength_overrides": {}}, {"input_path": "other.jpg"},
        {"adjustments": {**edits, "color": {"exposure": 0.25}}},
        {"adjustments": {**edits, "restore": {"mode": "denoise"}}},
    ):
        path.write_text(json.dumps({**recipe, **mutated}))
        with pytest.raises(ValueError, match="initial"):
            lab._starter_recipe(path)


def test_native_preview_must_cover_the_view_and_match_the_reported_size(lab):
    response = {
        "roi_box": [1275, 1950, 750, 900], "source_size": [4000, 6000], "framed_size": [4000, 6000],
        "full_resolution_roi": True, "webkit": {"sizes": [[750, 900]] * 2},
    }
    crop = {"x": 0.35, "y": 0.35, "width": 0.125, "height": 0.10}
    assert lab._check_zoom(response, crop, (750, 900)) == (1275, 1950, 2025, 2850)
    for changed in (
        {"roi_box": None}, {"roi_box": [1275, 1950, 749, 900]}, {"roi_box": [1410, 1950, 750, 900]},
        {"roi_box": [1275, 1770, 750, 900]}, {"source_size": [960, 1440]}, {"framed_size": [400, 600]},
        {"full_resolution_roi": False}, {"webkit": {"sizes": [[750, 900], [750, 800]]}},
    ):
        with pytest.raises(ValueError, match="native"):
            lab._check_zoom({**response, **changed}, crop, (750, 900))


def test_zoom_comparison_reads_only_the_matching_export_pixels(lab, tmp_path):
    frame = Image.new("RGB", (10, 15), "white")
    view = Image.new("RGB", (3, 5), "black")
    box = (7, 8, 10, 13)
    frame.paste(view, box)
    regions = {"left": (view, box)}
    result = lab._zoom_deltas(frame, regions, tmp_path / "pro.json", "pro")
    assert result["left"]["max"] == 0 and result["left"]["decoded_rgb_sha256"] == lab._rgb_sha(view)
    frame.putpixel((9, 12), (255, 0, 0))
    changed = lab._zoom_deltas(frame, regions, tmp_path / "pro.json", "pro")
    assert changed["left"]["max"] == 255 and changed["left"]["mae"] > 5


@pytest.mark.parametrize("issue", ["ok", "stale", "changed", "wrong_source", "wrong_box", "missing_face"])
def test_editor_navigates_two_views_and_back_to_the_same_edit(lab, monkeypatch, tmp_path, issue):
    photo = tmp_path / "first.jpg"
    after = Image.new("RGB", (960, 1440), "white")
    recipe = {"preset": "natural_family", "adjustments": {"color": {"exposure": 0.25}}}
    report = {"tier": "pro"}
    calls = []
    frames = {}

    def preview(port, route, payload, webkit):
        assert payload["adjustments"] == recipe["adjustments"] and webkit.name == "probe"
        active = Path(payload["input_path"])
        index = len(calls)
        assert (active == photo) == (index != 2)
        calls.append(index)
        zoom = index < 2
        if zoom:
            assert payload["full_resolution_roi"] and payload["crop_rect"]
            box = [1275, 1950, 750, 900] if index == 0 else [2995, 4410, 750, 900]
            if issue == "wrong_box":
                box[0] = 0
            size = (750, 900)
        else:
            assert "crop_rect" not in payload
            box = None
            size = (720, 960) if index == 2 else after.size
            if issue == "changed" and index == 2:
                active.write_bytes(b"modified")
        frames[index] = Image.new("RGB", size, "black" if issue == "stale" and index == 3 else "white")
        return {
            "source_size": [720, 960] if index == 2 and issue != "wrong_source" else [4000, 6000],
            "framed_size": [4000, 6000], "after": index, "faces": int(issue != "missing_face"),
            "full_resolution_roi": zoom, "roi_box": box, "webkit": {"sizes": [list(size)] * 2, "milliseconds": 25},
        }

    monkeypatch.setattr(lab, "_preview", preview)
    monkeypatch.setattr(lab, "_frame", lambda port, route: frames[route])
    monkeypatch.setattr(lab, "_inspect_pool", lambda port, tier: {"oom": 0})
    args = (1234, tmp_path, photo, recipe, after, Path("probe"), tmp_path / "pro.json", report)
    if issue == "ok":
        regions = lab._navigate(*args)
        assert set(regions) == {"nose", "knit"}
        assert [s["name"] for s in report["navigation"]] == ["nose", "knit", "switch", "return"]
        assert report["navigation"][-1]["decoded_rgb_sha256"] == lab._rgb_sha(after)
    else:
        with pytest.raises(ValueError):
            lab._navigate(*args)
