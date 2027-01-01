"""Personal local cleanup, source-bound delivery, diagnostics and cloud worker self-check."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloud_worker.model_registry import (  # noqa: E402
    CloudGpuInfo,
    classify_cloud_tier,
)
from cloud_worker.self_check import run_local_self_check  # noqa: E402

from portrait_craft.ai_runtime.hardware import GPUDeviceInfo, HardwareProfiler  # noqa: E402
from portrait_craft.ai_runtime.manager import ModelManager  # noqa: E402
from portrait_craft.ai_runtime.personal_catalog import load_personal_catalog  # noqa: E402
from portrait_craft.ai_runtime.personal_doctor import (  # noqa: E402
    find_arcface_onnx_path,
    format_doctor_report,
    run_personal_doctor,
)
from portrait_craft.api.app import create_app  # noqa: E402
from portrait_craft.compute.cloud_provider import CloudComputeProvider  # noqa: E402
from portrait_craft.compute.local_provider import LocalComputeProvider  # noqa: E402
from portrait_craft.retouch.face import AnalyzedFace  # noqa: E402
from portrait_craft.runtime import create_container  # noqa: E402


def _rtx2080_gpu() -> GPUDeviceInfo:
    return GPUDeviceInfo(
        name="NVIDIA GeForce RTX 2080",
        vendor="nvidia",
        vram_total_mb=8192,
        vram_free_mb=7200,
        discrete=True,
        compute_capability="7.5",
        fp16_supported=True,
        bf16_supported=False,
        backend="cuda",
    )


def _make_cloud_gpu(name: str, vram_mb: int) -> CloudGpuInfo:
    tier, code, resident = classify_cloud_tier(vram_mb)
    return CloudGpuInfo(
        name=name,
        vram_total_mb=vram_mb,
        vram_free_mb=int(vram_mb * 0.9),
        cloud_tier=tier,
        tier_code=code,
        resident_mode=resident,
    )


def _build_test_app(
    tmp_path: Path,
    *,
    cloud: CloudComputeProvider | None = None,
):
    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: _rtx2080_gpu(),
    )
    local = LocalComputeProvider(
        model_manager=ModelManager(models_dir=tmp_path / "models", profiler=profiler),
    )
    return create_app(
        create_container(
            local_compute=local,
            cloud_compute=cloud,
            asset_dir=tmp_path / "luts",
            review_dir=tmp_path / "reviews",
            project_dir=tmp_path / "projects",
            jobs_db=tmp_path / "jobs.sqlite3",
            collaboration_db=tmp_path / "collaboration.sqlite3",
        ),
        require_admin_token=False,
    )


def test_personal_gate_finds_model_center_arcface_path(tmp_path: Path) -> None:
    manager = ModelManager(models_dir=tmp_path / "models")
    manager.set_runtime_config(commercial_only=False)
    spec = manager.catalog.get("insightface-antelopev2-glintr100")
    assert spec is not None
    installed_path = manager.resolve_model_path(spec)
    installed_path.parent.mkdir(exist_ok=True)
    installed_path.touch()
    assert find_arcface_onnx_path(manager.models_dir) == installed_path


def test_ai_finish_is_independent_and_reversible_without_baking_into_the_recipe() -> None:
    from portrait_craft.core.edit_settings import AutoColorMix, EditSettings
    from portrait_craft.core.presets import mix_ai_adjustments, resolve_preset

    raw = EditSettings(color={"exposure": .3, "contrast": .95}, ai_skin=50,
                       ai_color=AutoColorMix(strength=50, exposure=.8, contrast=.3, tint=-.4))
    base = resolve_preset("natural_portrait", {"skin_smoothing": .2}, adjustments=raw)
    rendered = mix_ai_adjustments(base)
    assert rendered.strengths.skin_smoothing == pytest.approx(.4)
    assert rendered.adjustments.color.exposure == pytest.approx(.7)
    assert rendered.adjustments.color.contrast == 1
    assert rendered.adjustments.color.tint == pytest.approx(-.2)
    assert rendered.adjustments.ai_skin is None and rendered.adjustments.ai_color is None
    assert mix_ai_adjustments(rendered) == rendered
    assert base.adjustments == raw and base.adjustments.color.exposure == .3
    assert base.strengths.skin_smoothing == .2
    off = base.model_copy(deep=True)
    off.adjustments.ai_color.strength = 0
    off.adjustments.ai_skin = 0
    assert mix_ai_adjustments(off) is off
    child = resolve_preset("child_safe", adjustments=EditSettings(ai_skin=100))
    assert mix_ai_adjustments(child).strengths.skin_smoothing <= .35
    for options in ({"ai_skin": 101}, {"ai_color": {"strength": -5}}, {"ai_color": {"strength": 50, "tint": 2}}):
        with pytest.raises(ValueError):
            EditSettings(**options)


def test_outline_expansion_and_brush_edits_preserve_holes_and_limit_the_union() -> None:
    from portrait_craft.core.cleanup import remove_local, selection_mask, selection_outline
    from portrait_craft.core.edit_settings import BrushStroke

    matte = np.zeros((500, 600), np.uint8)
    matte[100:200, 120:180] = 255
    matte[135:165, 135:165] = 0
    matte[300:320, 330:350] = 255
    ring = selection_outline(matte, (125, 115))
    assert len(ring) == 2
    base = selection_mask((600, 500), [], ring)
    assert base[115, 125] and not base[150, 150] and not base[310, 340]
    corrections = [
        BrushStroke(mode="paint", size=.02, points=[(.33, .25)]),
        BrushStroke(mode="erase", size=.02, points=[(.25, .23)]),
    ]
    larger = selection_mask((600, 500), corrections, ring, .01)
    assert larger[98, 125] and larger[125, 198] and not larger[115, 150]
    assert not larger[150, 150] and not base[98, 125]
    manual = selection_mask((600, 500), corrections, [], .01)
    assert manual.sum() > selection_mask((600, 500), corrections).sum()
    assert not manual[115, 150]
    full = [[(0., 0.), (1., 0.), (1., 1.), (0., 1.)]]
    with pytest.raises(ValueError, match="10%"):
        remove_local(np.zeros((500, 600, 3), np.uint8), np.zeros_like(matte), [], "object",
                     lambda _: [], lambda *_: pytest.fail("oversized selection reached model"), outline=full)


def test_choose_one_person_and_click_masks_never_generate_until_preview(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from portrait_craft.retouch.pose import BodyPose, StaticBodyAnalyzer

    photo = tmp_path / "group.png"
    Image.new("RGB", (600, 500), (110, 110, 110)).save(photo)
    app = _build_test_app(tmp_path)
    local = app.state.container.local_compute
    poses = []
    for x in (60, 340):
        mask = np.zeros((500, 600), np.float32)
        mask[80:245, x:x + 65] = 1
        pts = np.full((33, 3), [x + 30, 155, 1], np.float32)
        poses.append(BodyPose(pts, mask, (x, 80, x + 65, 245)))
    monkeypatch.setattr(local.engine, "body_analyzer", StaticBodyAnalyzer(poses))
    monkeypatch.setattr(local.engine.face_analyzer, "analyze", lambda _image: [])
    calls = []

    def fill(crop, mask, **kwargs):
        calls.append(mask.shape)
        assert kwargs["local_only"]
        return np.full_like(crop, 200), "lama"

    def pick(image, *, points, labels):
        assert points == [(90, 100)] and labels == [1]
        return SimpleNamespace(binary_mask=np.maximum(*(p.segmentation for p in poses)), model_id="sam-test")

    monkeypatch.setattr(local.vision_suite, "inpaint_roi", fill)
    monkeypatch.setattr(local.vision_suite, "predict_interactive_mask", pick)
    url = "/api/models/personal/generative/"
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45120)) as client:
        source = {"input_path": str(photo)}
        sha = client.post(url + "base", json=source).json()["source_sha256"]
        request = {**source, "source_sha256": sha}
        group = client.post(url + "select", json=request)
        assert group.status_code == 200, group.text
        outlines = group.json()["outlines"]
        assert len(outlines) == 2
        single = client.post(url + "select", json={**request, "point": [.15, .2]}).json()
        assert single["outlines"] == [outlines[0]]
        assert not calls
        assert client.post(url + "select", json={**request, "point": [1.2, 0]}).status_code == 422
        assert client.post(url + "select", json={**request, "source_sha256": "0" * 64}).status_code == 422
        payload = {**request, "target": "bystander", "outline": outlines[0], "strokes": [], "expand": .01}
        for invalid in ({"outline": [[(0, 0)]]}, {"expand": .04}, {"outline": [outlines[0][0] * 420]}):
            assert client.post(url + "run", json={**payload, **invalid}).status_code == 422
        assert not calls
        run = client.post(url + "run", json=payload)
        assert run.status_code == 200, run.text
        assert len(calls) == 1
        material = client.post(url + "download-png", json={
            "source_path": str(photo), "result_id": run.json()["result_id"],
        })
        output = np.asarray(Image.open(io.BytesIO(material.content)))
        assert output[100, 90, 0] == 200 and output[100, 370, 0] == 110
        assert np.all(output[:, 200:] == 110)


def test_cleanup_rejects_full_frame_instructions_and_reference_photos(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    endpoint = "/api/models/personal/generative/run"
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 44002)) as client:
        photo = tmp_path / "portrait.png"
        Image.new("RGB", (240, 160), (80, 90, 110)).save(photo)
        base = client.post("/api/models/personal/generative/base", json={"input_path": str(photo)}).json()
        request = {
            "input_path": str(photo), "source_sha256": base["source_sha256"],
            "target": "object", "strokes": [{"size": .08, "points": [[.5, .5]]}],
        }
        for override in (
            {"prompt": "replace face"}, {"ref_paths": [str(photo)]}, {"slot": "face_restore"},
            {"enforce_identity_gate": False}, {"strokes": []}, {"target": "redraw"},
            {"strokes": [{"size": .5, "points": [[.2, .5], [.8, .5]]}]},
            {"strokes": [{"size": .02, "points": [[.05, .05], [.95, .95]]}]},
            {"strokes": [{"mode": "erase", "points": [[.3, .3]]}]},
            {"source_sha256": "a" * 64},
        ):
            assert client.post(endpoint, json={**request, **override}).status_code == 422
        assert not list(tmp_path.rglob("*-layer.png"))


def test_local_removal_keeps_every_unmasked_pixel_and_protects_faces(tmp_path: Path) -> None:
    from portrait_craft.core.cleanup import remove_local
    from portrait_craft.core.edit_settings import BrushStroke

    src = np.full((500, 600, 3), 110, np.uint8)
    previous = np.zeros((500, 600), np.uint8)
    calls = []

    def fill(crop, mask):
        calls.append(crop.shape)
        assert crop.shape[0] < 500 and crop.shape[1] < 600
        assert np.any(mask == 0)
        return np.full_like(crop, 200), "lama"

    def face(bounds):
        return AnalyzedFace(landmarks=np.zeros((468, 2), np.float32), skin_mask=previous, bounds=bounds)

    main = face((250, 80, 380, 220))
    distant = face((80, 100, 100, 120))

    def detect(image):
        if image.shape != src.shape:
            return []
        return [main, distant] if image[110, 90, 0] == 110 else [main]

    def brush(x, first, last, size=.09):
        return BrushStroke(size=size, points=[(x / 600, first / 500), (x / 600, last / 500)])

    for target in ("object", "bystander"):
        with pytest.raises(ValueError, match="人脸"):
            remove_local(src, previous, [brush(300, 140, 160)], target, detect, fill)
    with pytest.raises(ValueError, match="头部和身体"):
        remove_local(src, previous, [brush(90, 105, 115)], "bystander", detect, fill)
    full = [brush(90, 100, 230)]
    with pytest.raises(ValueError, match="人脸"):
        remove_local(src, previous, full, "object", detect, fill)
    assert not calls
    result = remove_local(src, previous, full, "bystander", detect, fill)
    assert result.pixels[110, 90, 0] == 200
    assert np.array_equal(src[result.mask == 0], result.pixels[result.mask == 0])
    assert np.all(result.pixels[80:220, 250:380] == 110)
    with pytest.raises(ValueError, match="残留人脸"):
        remove_local(src, previous, full, "bystander", lambda img: detect(src) if img.shape == src.shape else [], fill)
    previous[:74] = 255
    with pytest.raises(ValueError, match="累计"):
        remove_local(src, previous, full, "bystander", detect, fill)


def test_cleanup_matches_edits_by_location_and_refuses_ambiguous_or_missing_people() -> None:
    from portrait_craft.core.cleanup import match_face_indices

    def face(left):
        return AnalyzedFace(
            landmarks=np.zeros((468, 2), np.float32), skin_mask=np.zeros((120, 300), np.uint8),
            bounds=(left, 20, left + 50, 90),
        )

    before = [face(30), face(130), face(220)]
    after = [face(132), face(218)]
    assert match_face_indices(before, after, [2, 1]) == [1, 0]
    assert match_face_indices(after, before, [0]) == [1]
    for index in (0, -1, 3):
        with pytest.raises(ValueError, match="逐人精修"):
            match_face_indices(before, after, [index])
    with pytest.raises(ValueError, match="逐人精修"):
        match_face_indices(before, [face(130), face(131)], [1])
    with pytest.raises(ValueError, match="逐人精修"):
        match_face_indices([face(130), face(131)], after, [0])


def test_editing_restore_ignores_cloud_and_diffusion_even_with_an_override(tmp_path: Path, monkeypatch) -> None:
    from portrait_craft.core.edit_settings import RestoreSettings
    from portrait_craft.retouch.restore import apply_ai_restore

    suite = _build_test_app(tmp_path).state.container.local_compute.vision_suite

    def unexpected(*_args, **_kwargs):
        pytest.fail("Generative restoration must not run in normal edits")

    class Cloud:
        resolve_slot_model = unexpected

    monkeypatch.setattr(suite, "cloud_bridge", Cloud())
    monkeypatch.setattr(suite, "_try_restore_with_sdcpp_gguf", unexpected)
    monkeypatch.setitem(suite.manager.config.slot_overrides, "restore", "seedvr2-3b-q4km")
    pixels = np.full((96, 128, 3), 110, np.uint8)
    for mode in ("denoise", "deblur"):
        _, backend = apply_ai_restore(pixels, RestoreSettings(mode=mode, strength=60), vision_suite=suite)
        assert backend.startswith("v3-")


def test_apply_cleanup_is_source_bound_and_survives_cache_and_project_reload(tmp_path: Path) -> None:
    from portrait_craft.core.cleanup import CleanupStore
    from portrait_craft.core.precision import WorkingImage

    app = _build_test_app(tmp_path)
    local = app.state.container.local_compute
    local.engine.face_analyzer.analyze = lambda _image: []
    local.vision_suite.inpaint_roi = lambda *_args, **_kw: (np.full_like(_args[0], 200), "lama")
    photo = tmp_path / "photo.png"
    Image.new("RGB", (300, 200), (90, 120, 130)).save(photo)
    url = "/api/models/personal/generative/"
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 44002)) as client:
        source = {"input_path": str(photo)}
        base = client.post(url + "base", json=source).json()
        payload = {
            **source, "source_sha256": base["source_sha256"], "target": "object",
            "strokes": [{"size": 0.1, "points": [[.3, .6]]}],
        }
        response = client.post(url + "run", json=payload)
        assert response.status_code == 200
        first = response.json()
        app_store = app.state.container.pipeline.cleanup_store
        assert not app_store.root.exists()
        candidate = {**source, "result_id": first["result_id"]}
        assert client.post(url + "apply", json={**candidate, "cleanup_id": "0" * 64}).status_code == 422
        key = client.post(url + "apply", json=candidate).json()["cleanup_id"]
        payload.update(cleanup_id=key, strokes=[{"size": 0.1, "points": [[.7, .6]]}])
        second = client.post(url + "run", json=payload).json()
        next_key = client.post(url + "apply", json={
            **source, "result_id": second["result_id"], "cleanup_id": key,
        }).json()["cleanup_id"]
        assert key != next_key
        assert client.post(url + "run", json=payload).status_code == 200
        assert client.post(url + "apply", json=candidate).status_code == 422

    store = CleanupStore(app_store.root)
    raw = WorkingImage(np.full((200, 300, 3), 0.37521, np.float32))
    for layer, expected in ((key, False), (next_key, True)):
        restored, mask = store.apply(raw, layer, base["source_sha256"])
        assert mask[120, 90] and bool(mask[120, 210]) == expected
        assert np.array_equal(restored.rgb[mask == 0], raw.rgb[mask == 0])
    with pytest.raises(ValueError, match="原片不匹配"):
        store.apply(raw, next_key, "f" * 64)
    (store.root / f"{next_key}.png").write_bytes(b"broken")
    with pytest.raises(ValueError, match="损坏"):
        store.apply(raw, next_key, base["source_sha256"])


def test_cleanup_and_grade_remain_per_photo_after_restart_and_batch_delivery(tmp_path: Path) -> None:
    originals = tmp_path / "originals"
    originals.mkdir()
    output = tmp_path / "exports"
    first, second = originals / "a.png", originals / "b.png"
    Image.new("RGB", (240, 160), (75, 90, 115)).save(first)
    second.write_bytes(first.read_bytes())
    app = _build_test_app(tmp_path)
    local = app.state.container.local_compute
    local.engine.face_analyzer.analyze = lambda _image: []
    local.vision_suite.inpaint_roi = lambda crop, *_args, **_kw: (np.full_like(crop, 185), "lama")
    prefix = "/api/models/personal/generative/"
    conn = {"base_url": "http://127.0.0.1", "client": ("127.0.0.1", 45034)}
    with TestClient(app, **conn) as client:
        source = {"input_path": str(first)}
        base = client.post(prefix + "base", json=source).json()
        preview = client.post(prefix + "run", json={
            **source, "source_sha256": base["source_sha256"], "target": "object",
            "strokes": [{"size": .12, "points": [[.25, .25]]}],
        }).json()
        layer_id = client.post(prefix + "apply", json={**source, "result_id": preview["result_id"]}).json()["cleanup_id"]
        saved = client.post("/projects/snapshots", json={
            "input_dir": str(originals), "output_dir": str(output), "selected_path": str(first),
            "images": [{
                "source_path": str(path), "flag": "keep", "edited": True,
                "recipe": {
                    "adjustments": {
                        "cleanup_id": key, "color": {"exposure": .25},
                        "ai_skin": 35, "ai_color": {"strength": 60, "exposure": .2},
                    },
                    "export_format": "png", "create_psd": False, "create_proof": False,
                },
            } for path, key in [(first, layer_id), (second, None)]],
        })
        assert saved.status_code == 201, saved.text
        record = saved.json()
        restore = f"/projects/{record['project']['project_id']}/versions/{record['snapshot']['version_id']}/restore"

    restarted = _build_test_app(tmp_path)
    with TestClient(restarted, **conn) as client:
        restored = client.post(restore).json()
        assert restored["can_restore"]
        items = restored["snapshot"]["images"]
        assert [item["recipe"]["adjustments"]["cleanup_id"] for item in items] == [layer_id, None]
        adjustment = items[0]["recipe"]["adjustments"]
        assert adjustment["ai_skin"] == 35 and adjustment["ai_color"]["strength"] == 60
        assert adjustment["color"]["exposure"] == .25
        submit = client.post("/deliveries", json={
            "output_dir": str(output), "compute_mode": "local", "items": [
                {"input_path": item["source_path"], "recipe": item["recipe"]} for item in items
            ],
        })
        assert submit.status_code == 202, submit.text
        job_id = submit.json()["job_id"]
        with client.websocket_connect(f"/ws/jobs/{job_id}") as socket:
            while (job := socket.receive_json())["status"] not in {"completed", "partial_failed", "failed", "cancelled"}:
                pass
        assert job["status"] == "completed" and job["succeeded_images"] == 2, job
        assert client.get(f"/deliveries/{job_id}/verify").json()["valid"]
        manifest = Path(job["delivery_manifest_path"])
        results = []
        for item in json.loads(manifest.read_text(encoding="utf-8"))["items"]:
            with Image.open(manifest.parent / item["outputs"][0]["relative_path"]) as img:
                results.append(np.array(img.convert("RGB")))
        assert results[0].shape == results[1].shape == (160, 240, 3)
        assert int(results[0][40, 60, 0]) > int(results[1][40, 60, 0]) + 60
        assert np.array_equal(results[0][:, 120:], results[1][:, 120:])
        assert first.read_bytes() == second.read_bytes()
        layer = restarted.state.container.pipeline.cleanup_store.root / f"{layer_id}.png"
        layer.write_bytes(b"broken")
        rejected = client.post(restore).json()
        assert not rejected["can_restore"] and "消除图层" in rejected["issues"][0]


async def test_cloud_delivery_detects_faces_on_cleaned_pixels_instead_of_source_path(tmp_path: Path, monkeypatch) -> None:
    from portrait_craft.core.cleanup import Removal
    from portrait_craft.core.delivery import file_fingerprint
    from portrait_craft.core.models import ComputeMode
    from portrait_craft.core.presets import resolve_preset

    deps = _build_test_app(tmp_path).state.container
    photo = tmp_path / "photo.png"
    pixels = np.full((160, 240, 3), 120, np.uint8)
    Image.fromarray(pixels).save(photo)
    mask = np.zeros(pixels.shape[:2], np.uint8)
    mask[40:50, 60:70] = 255
    pixels[mask > 0] = 190
    _, digest = await file_fingerprint(photo)
    key = deps.pipeline.cleanup_store.persist(digest, Removal(pixels, mask, "lama", .0026))
    seen = []

    def analyze(image):
        seen.append(int(image[45, 65, 0]))
        return []

    async def retouch(image, preset, faces):
        assert faces.faces_detected == 0 and image.getpixel((65, 45))[0] == 190
        return image, []

    async def grade(image, preset):
        return image

    monkeypatch.setattr(deps.local_compute.engine, "analyze", analyze)
    monkeypatch.setattr(deps.cloud_compute, "retouch_portrait", retouch)
    monkeypatch.setattr(deps.cloud_compute, "color_grade", grade)
    preset = resolve_preset("natural_portrait", {}, create_psd=False, create_proof=False)
    preset.adjustments.cleanup_id = key
    result = await deps.pipeline.process_image(photo, tmp_path / "out", preset, ComputeMode.CLOUD)
    assert result.status == "succeeded" and seen == [190]


def test_personal_doctor_reports_rtx2080_turing_guard_weights_and_arcface(tmp_path: Path) -> None:
    """Personal doctor inspects RTX 2080 Turing guard, sd-cli weights, ArcFace ONNX, and /doctor API."""
    models_dir = tmp_path / "models"
    arcface_path = models_dir / "antelopev2" / "glintr100.onnx"
    arcface_path.parent.mkdir(parents=True, exist_ok=True)
    arcface_path.write_bytes(b"fake-arcface-onnx")

    rt = tmp_path / "sdcpp_rt"
    rt.mkdir()
    (rt / "sd-cli").write_bytes(b"fake-cli")
    wt = tmp_path / "sdcpp_wt"
    seedvr2 = load_personal_catalog().get("seedvr2-3b-q4")
    assert seedvr2 is not None and seedvr2.sdcpp_recipe is not None
    for w in seedvr2.sdcpp_recipe.weights:
        wp = wt / w.relative_path
        wp.parent.mkdir(parents=True, exist_ok=True)
        wp.write_bytes(b"fake-seedvr2")

    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: _rtx2080_gpu(),
    )
    report = run_personal_doctor(
        models_dir=models_dir,
        runtime_dir=rt,
        weights_dir=wt,
        profiler=profiler,
    )
    assert report.local_tier == "pro"
    assert report.local_tier_code == "T2"
    assert report.turing_guard_active is True
    assert report.hardware_plan.attention_arg == "auto"
    assert report.sdcpp_runtime_ready is True
    assert report.arcface.ready is True
    assert report.arcface.model_path == str(arcface_path.resolve())

    seed_rec = next(r for r in report.recipes if r.recipe_id == "seedvr2-3b-q4")
    assert seed_rec.ready is True and seed_rec.missing_count == 0
    qwen_rec = next(r for r in report.recipes if r.recipe_id == "qwen-image-2.1-7b-q4")
    assert qwen_rec.ready is False and qwen_rec.missing_count > 0

    rendered = format_doctor_report(report)
    assert "RTX 2080" in rendered
    assert "Turing 护栏" in rendered
    assert "[OK] seedvr2-3b-q4" in rendered

    # Also test GET /api/models/personal/doctor endpoint
    app = _build_test_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 44003)) as client:
        res = client.get("/api/models/personal/doctor")
        assert res.status_code == 200
        body = res.json()
        assert body["turing_guard_active"] is True
        assert body["arcface"]["ready"] is True
        assert len(body["recipes"]) >= 4


async def test_cloud_worker_self_check_local_loopback_passes_for_colab_g4() -> None:
    """cloud_worker.self_check runs GPU tiering, auth enforcement, matte, and multi-ref smoke tests."""
    gpu_g4 = _make_cloud_gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition", 98304)
    report = await run_local_self_check(gpu_info=gpu_g4, commercial_only=False)
    assert report["ok"] is True
    assert report["gpu"]["tier_code"] == "T6"
    assert report["gpu"]["resident_mode"] is True
    assert report["checks"]["health"] is True
    assert report["checks"]["auth_enforced"] is True
    assert report["checks"]["capabilities"] is True
    assert report["checks"]["matte_roundtrip"] is True
    assert report["checks"]["multi_ref_roundtrip"] is True
    assert report["unlocked_slot_count"] >= 8

    # Commercial-only mode strictly reports only commercial_safe models
    comm_report = await run_local_self_check(gpu_info=gpu_g4, commercial_only=True)
    assert comm_report["ok"] is True
    assert all(m["license_tier"] == "commercial_safe" for m in comm_report["unlocked_models"])
    # Ensure JSON-serializable for --json CLI output
    assert json.loads(json.dumps(comm_report))["ok"] is True


def test_round9_cloud_probe_syncs_model_manager_tier_and_blocks_local_cloud_slot_pack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 9: GET ?probe=true syncs cloud VRAM tier, unreachable resets to local, and T6 never queues cloud_slot locally."""
    from portrait_craft.compute.cloud_provider import CloudCapabilities, CloudProviderError

    cloud = CloudComputeProvider(base_url="https://gpu.example.com", token="secret")
    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.32.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: _rtx2080_gpu(),
    )
    mgr = ModelManager(models_dir=tmp_path / "models", profiler=profiler)
    local = LocalComputeProvider(model_manager=mgr)
    app = create_app(
        create_container(
            local_compute=local,
            cloud_compute=cloud,
            asset_dir=tmp_path / "luts",
            review_dir=tmp_path / "reviews",
            project_dir=tmp_path / "projects",
            jobs_db=tmp_path / "jobs.sqlite3",
            collaboration_db=tmp_path / "collaboration.sqlite3",
        ),
        require_admin_token=False,
    )

    fake_caps = CloudCapabilities(
        ok=True,
        gpu_name="NVIDIA RTX PRO 6000 Blackwell",
        vram_total_mb=98304,
        vram_free_mb=90000,
        cloud_tier="cloud_flagship",
        tier_code="T6",
        resident_mode=True,
        commercial_only=False,
        slots=[],
    )

    async def _ok_caps(*, force: bool = False):  # noqa: ARG001
        cloud._cached_capabilities = fake_caps
        return fake_caps

    monkeypatch.setattr(cloud, "fetch_slot_capabilities", _ok_caps)

    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 44009)) as client:
        # 1. GET ?probe=true updates model_manager effective_tier to cloud_flagship (T6)
        probe_res = client.get("/api/models/personal/cloud?probe=true")
        assert probe_res.status_code == 200
        assert probe_res.json()["status"] == "ready"
        models_res = client.get("/api/models")
        assert models_res.status_code == 200
        assert models_res.json()["acceleration"]["hardware"]["effective_tier"] == "cloud_flagship"

        # 2. Direct local download of cloud_slot model is still blocked even on T6
        dl_res = client.post("/api/models/download", json={"model_id": "gemma-4-31b-q8"})
        assert dl_res.status_code == 422, dl_res.text

        # 3. install_recommended_pack on T6 must exclude all cloud_slot models
        queued_ids: list[str] = []
        from portrait_craft.ai_runtime.manager import DownloadProgress

        def _fake_start(model_id: str, *, force: bool = False, on_installed=None, _allow_cloud_slot: bool = False):  # noqa: ARG001
            spec = mgr.catalog.get(model_id)
            assert spec is not None
            assert spec.runtime != "cloud_slot", f"cloud_slot model {model_id} must not be queued locally"
            queued_ids.append(model_id)
            return DownloadProgress(model_id=model_id, status="queued", total_bytes=spec.size_bytes)

        monkeypatch.setattr(mgr, "start_download_task", _fake_start)
        pack_res = client.post("/api/models/install-recommended", json={"tier": "cloud_flagship"})
        assert pack_res.status_code == 202, pack_res.text
        assert len(queued_ids) > 0
        for mid in queued_ids:
            spec = mgr.catalog.get(mid)
            assert spec is not None and spec.runtime == "onnx"

        # 3b. Round 10: T4 (ultra) pack must also exclude hidden sdcpp_gguf (qwen-image-edit-2511-q4km)
        queued_ids.clear()
        pack_t4 = client.post("/api/models/install-recommended", json={"tier": "ultra"})
        assert pack_t4.status_code == 202, pack_t4.text
        assert len(queued_ids) > 0
        assert "qwen-image-edit-2511-q4km" not in queued_ids
        for mid in queued_ids:
            spec = mgr.catalog.get(mid)
            assert spec is not None and spec.runtime == "onnx"

        # 4. Unreachable probe resets model_manager back to local tier (pro / T2) AND clears cached capabilities
        async def _fail_caps(*, force: bool = False):  # noqa: ARG001
            raise CloudProviderError("tunnel offline?token=NOT_PUBLIC")

        monkeypatch.setattr(cloud, "fetch_slot_capabilities", _fail_caps)
        fail_res = client.get("/api/models/personal/cloud?probe=true")
        assert fail_res.status_code == 200
        assert fail_res.json()["status"] == "unreachable"
        assert cloud.cached_capabilities is None
        # Reopening dialog (probe=false) must NOT resurrect the dead cloud GPU as ready
        reopen_res = client.get("/api/models/personal/cloud?probe=false")
        assert reopen_res.status_code == 200
        assert reopen_res.json()["status"] == "unconfigured"
        assert reopen_res.json()["capabilities"] is None
        cat_after_fail = client.get("/api/models/personal/catalog")
        assert cat_after_fail.status_code == 200
        assert cat_after_fail.json()["cloud_tier"] is None
        models_after_fail = client.get("/api/models")
        assert models_after_fail.status_code == 200
        assert models_after_fail.json()["acceleration"]["hardware"]["effective_tier"] == "pro"

        # 5. Re-upgrade then fail PUT /api/models/personal/cloud -> also resets back to local tier
        monkeypatch.setattr(cloud, "fetch_slot_capabilities", _ok_caps)
        assert client.get("/api/models/personal/cloud?probe=true").json()["status"] == "ready"
        assert client.get("/api/models").json()["acceleration"]["hardware"]["effective_tier"] == "cloud_flagship"

        monkeypatch.setattr(cloud, "fetch_slot_capabilities", _fail_caps)
        put_fail = client.put(
            "/api/models/personal/cloud",
            json={"base_url": "https://dead.example.com", "token": "bad"},
        )
        assert put_fail.status_code == 200
        assert put_fail.json()["status"] == "unreachable"
        assert client.get("/api/models").json()["acceleration"]["hardware"]["effective_tier"] == "pro"

        # 6. Round 11: extended-mode install_recommended_pack (commercial_only=False) must exclude hidden face_restore ONNX models
        queued_ids.clear()
        ext_pack = client.post(
            "/api/models/install-recommended",
            json={"tier": "ultra", "commercial_only": False},
        )
        assert ext_pack.status_code == 202, ext_pack.text
        assert len(queued_ids) > 0
        for mid in queued_ids:
            spec = mgr.catalog.get(mid)
            assert spec is not None
            assert spec.runtime == "onnx"
            assert spec.slot != "face_restore", f"hidden face_restore model {mid} must not be queued"

        # 7. Round 11: GET /api/models/personal/doctor?probe_cloud=true syncs model_manager tier on ready and clears cache on failure
        monkeypatch.setattr(cloud, "fetch_slot_capabilities", _ok_caps)
        doc_ok = client.get("/api/models/personal/doctor?probe_cloud=true")
        assert doc_ok.status_code == 200, doc_ok.text
        assert doc_ok.json()["cloud_status"] == "ready"
        assert client.get("/api/models").json()["acceleration"]["hardware"]["effective_tier"] == "cloud_flagship"

        monkeypatch.setattr(cloud, "fetch_slot_capabilities", _fail_caps)
        doc_fail = client.get("/api/models/personal/doctor?probe_cloud=true", headers={"Accept-Language": "ja"})
        assert doc_fail.status_code == 200, doc_fail.text
        assert doc_fail.json()["cloud_status"] == "unreachable"
        assert "NOT_PUBLIC" not in doc_fail.text
        assert doc_fail.headers["Content-Language"] == "ja"
        assert doc_fail.json()["code"] == "model.cloud"
        assert doc_fail.json()["message"] == doc_fail.json()["cloud_error"]
        assert "クラウド" in doc_fail.json()["message"]
        assert cloud.cached_capabilities is None
        assert client.get("/api/models").json()["acceleration"]["hardware"]["effective_tier"] == "pro"

        # 8. Round 12: /api/system/cloud-compute/test with unsaved draft URL must NOT mutate hardware tier,
        # and PUT /api/system/cloud-compute switching base_url must clear preview cache and reset stale cloud VRAM.
        from portrait_craft.compute.cloud_provider import CloudSlotModelInfo

        coerced = CloudSlotModelInfo(
            slot="matte", model_id="custom", license_tier="unknown_custom_tier"
        )
        assert coerced.license_tier == "personal_non_commercial"

        # Start with configured server A at T6
        monkeypatch.setattr(cloud, "fetch_slot_capabilities", _ok_caps)
        assert client.get("/api/models/personal/cloud?probe=true").json()["status"] == "ready"
        assert client.get("/api/models").json()["acceleration"]["hardware"]["effective_tier"] == "cloud_flagship"

        # Draft test against a DIFFERENT URL returning 24GB must NOT overwrite T6 tier
        async def _fake_test_conn(
            *, base_url: str | None = None, token: str | None = None, timeout_seconds: float = 15.0  # noqa: ARG001
        ):
            return {"ok": True, "remote": {"gpu": "L4", "vram_total_mb": 24576}}

        monkeypatch.setattr(cloud, "test_connection", _fake_test_conn)
        draft_test = client.post(
            "/api/system/cloud-compute/test",
            json={"base_url": "https://other-worker.example.com"},
        )
        assert draft_test.status_code == 200, draft_test.text
        assert client.get("/api/models").json()["acceleration"]["hardware"]["effective_tier"] == "cloud_flagship"

        # Switching base_url via PUT /api/system/cloud-compute clears preview cache & resets stale cloud VRAM to local pro
        cache_cleared: list[bool] = []
        orig_clear = app.state.container.pipeline.clear_preview_cache
        monkeypatch.setattr(
            app.state.container.pipeline,
            "clear_preview_cache",
            lambda: (cache_cleared.append(True), orig_clear())[1],
        )
        switch_res = client.put(
            "/api/system/cloud-compute",
            json={"enabled": True, "base_url": "https://new-worker.example.com"},
        )
        assert switch_res.status_code == 200, switch_res.text
        assert len(cache_cleared) == 1
        assert client.get("/api/models").json()["acceleration"]["hardware"]["effective_tier"] == "pro"



