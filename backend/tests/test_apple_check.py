"""The on-device acceptance check must not silently accept a CPU-only or virtual run."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from portrait_craft.ai_runtime import apple_check, mlx_provider
from portrait_craft.ai_runtime.coreml import CPU
from portrait_craft.ai_runtime.mlx_provider import MLX


def _report() -> dict:
    return {
        "packaged": True, "backend_mode": "auto", "platform": "macOS-15.0-arm64-arm-64bit",
        "build": {"version": "0.4.2b2", "revision": "b" * 40, "engine_sha256": "a" * 64},
        "ram_mb": 16384, "chip": "Apple M2 Unified GPU", "cpu_only": False,
        "complete": True, "metal_device": [10000, 256, False], "hardware_model": "Mac14,2",
        "tier": "pro", "cycles": 2, "fixture": "portrait", "compare_cpu": True,
        "results": [
            {
                "slot": slot, "cycle": i, "expected": MLX, "comparison": {"passed": True},
                "memory_mb": [5000, 1300, 5000], "oom": 0, "last_fallback": None,
                "noise_sigma": 28 if slot == "restore" and i == 1 else 0, "quality": {"gain_db": 8, "passed": True},
                "calls": [{"graph": slot, "provider": MLX, "shapes": [[1, 3]], "first_kernel_calls": {MLX: 1}}],
                "cpu_calls": [{"graph": slot, "provider": CPU, "shapes": [[1, 3]]}],
            }
            for slot in apple_check.SLOTS for i in (1, 2)
        ],
        "photo_24mp": [
            {
                "slot": slot, "calls": 2, "provider": MLX, "first_kernel_calls": {MLX: 1},
                "shape": [6000, 4000, 3] if slot == "restore" else [6000, 4000],
                "cache_equal": True, "memory_mb": [5200, 1300, 5600], "worst_patch_mae": 0.002,
                "worst_channel_mae_15px": 0.005,
            }
            for slot in apple_check.PHOTO_SLOTS
        ],
        "after_unload_mb": [9200, 400, 5000], "errors": [],
    }


@pytest.mark.parametrize("tier", ["pro", "pro_max", "ultra"])
def test_device_check_covers_the_real_editor_download_pack(tier: str, tmp_path: Path) -> None:
    from portrait_craft.ai_runtime.manager import _NON_EDITOR_PACK_SLOTS, ModelManager

    manager = ModelManager(models_dir=tmp_path / "models", strict_commercial_edition=False)
    specs = [
        manager.catalog.get(mid) for mid in manager.recommended_models_for_tier(tier).values() if mid
    ]
    editor = [m for m in specs if m and m.runtime == "onnx" and m.slot not in _NON_EDITOR_PACK_SLOTS]
    assert set(apple_check.SLOTS) == {m.slot for m in editor}
    assert sum(1 + len(m.auxiliary_files) for m in editor) == 16
    assert "face_restore" in apple_check.AVAILABLE_CHECKS and "face_restore" not in apple_check.SLOTS


def test_even_a_complete_tile_experiment_is_not_device_acceptance() -> None:
    report = _report()
    report["target_tile_edge"] = 384
    result = apple_check.summarize(report)
    assert not result["device_check_passed"]
    assert "target_tile_experiment" in result["limitations"]
    report.pop("photo_24mp")
    report["target_restore_24mp"] = {"memory_mb": [2000, 4300, 11000]}
    result = apple_check.summarize(report)
    assert result["peak_footprint_mb"] == 11000
    assert not result["photo_24mp_passed"] and not result["device_check_passed"]
    assert "insufficient_memory_headroom" in result["limitations"]
    assert "missing_large_photo_check" in result["limitations"]


def test_device_check_rejects_source_build_forced_backend_and_missing_identity() -> None:
    report = _report()
    report.update(packaged=False, backend_mode="mlx")
    assert set(apple_check.summarize(report)["limitations"]) == {"unidentified_package", "nondefault_backend"}
    report.update(packaged=True, backend_mode="auto")
    for field in ("version", "revision", "engine_sha256"):
        copy = {**report, "build": {**report["build"], field: None}}
        assert "unidentified_package" in apple_check.summarize(copy)["limitations"]


def test_package_identity_reads_the_signed_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    from portrait_craft.ai_runtime.apple_benchmark import build_identity

    engine = tmp_path / "MacOS" / "sidecar"
    engine.parent.mkdir()
    engine.write_bytes(b"test-engine")
    monkeypatch.setattr(sys, "executable", str(engine))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    assert build_identity()["revision"] is None
    revision = tmp_path / "Resources" / "portrait-craft-revision.txt"
    revision.parent.mkdir()
    revision.write_text("b" * 40 + "\n", encoding="ascii")
    identity = build_identity()
    assert identity["revision"] == "b" * 40
    assert identity["engine_sha256"] == hashlib.sha256(engine.read_bytes()).hexdigest()
    assert str(tmp_path) not in json.dumps(identity)


def test_review_requires_both_real_model_packs_and_the_same_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import assess_mac_reports as review

    args = ["--revision", "b" * 40]
    builtin_names = [Path(m["filename"]).stem for m in review._read(review.MODELS / "builtin_micro_models.json").values()]
    for tier, ram in (("pro", 16384), ("pro_max", 24576), ("ultra", 32768)):
        directory = tmp_path / tier
        directory.mkdir()
        if tier in ("pro", "ultra"):
            args.extend([f"--{tier}", str(directory)])
        report = _report()
        report.update(tier=tier, ram_mb=ram, sample_edge=768, noise_sigma=0)
        catalog = review._expected(tier)
        precision = "fp16" if tier == "pro" else "block"
        edge = 384 if tier == "pro" else 512
        for item in report["results"]:
            slot = item["slot"]
            item["model"], graphs = catalog[slot]
            item["cpu_ms"] = 1000
            item["quality"].update(input_psnr_db=20, output_psnr_db=28)
            item["comparison"].update(
                max_abs=0, mean_abs=0, p99_abs=0, cosine=1, iou=1, edge_mean_abs=0,
                mean_degrees=0, max_degrees=0, p99_degrees=0,
            )
            item["expected"] = CPU if slot in apple_check.CPU_ALLOWED else MLX
            item["calls"] = [
                {**item["calls"][0], "graph": graph, "provider": item["expected"]} for graph in sorted(graphs)
            ]
            if slot == "restore":
                item["calls"][0].update(shapes=[[1, 3, edge, edge]], tile_precision=precision)
            item["cpu_calls"] = [{**c, "provider": CPU} for c in item["calls"]]
        for item in report["photo_24mp"]:
            item["graph"] = next(iter(catalog[item["slot"]][1]))
            item["total_ms"] = 1000
            item["cache_ms"] = 1
            edges = {"depth": 728, "matte": 2048 if tier == "ultra" else 1024, "restore": edge}
            item["input_shapes"] = [[1, 3, edges[item["slot"]], edges[item["slot"]]]]
            if item["slot"] == "restore":
                item["tile_precision"] = precision
                item["calls"] = 204 if tier == "pro" else 117
        builtin = {
            "packaged": True, "build": report["build"], "issues": [], "runs": 3,
            "lut": {"metal": {"max_abs": 0}}, "unified_memory_mb": ram, "chip": report["chip"],
            "platform": report["platform"],
            "models": {n: {
                MLX: {"within_review_tolerance": True, "ort_kernel_calls": {MLX: 1}, "median_ms": 2},
                "cpu": {"within_review_tolerance": True, "ort_kernel_calls": {CPU: 1}, "median_ms": 4},
            } for n in builtin_names},
        }
        for filename in mlx_provider._METAL_MICRO_MODELS:
            builtin["models"][Path(filename).stem][f"{MLX}_fixed"] = {
                "input_shapes": {"input": [1, 4, 512, 512]}, "median_ms": 12.0,
                "within_review_tolerance": True, "ort_kernel_calls": {MLX: 1},
            }
        (directory / "models.json").write_text(json.dumps(report))
        (directory / "builtin.json").write_text(json.dumps(builtin))
        single = [*args[:2], "--single", str(directory)]
        assert review.main(single) == 0
        result = json.loads(capsys.readouterr().out)
        assert set(result) == {"scope", "device_passed", "device"}
        assert result["scope"] == "single_device" and result["device_passed"]
        assert result["device"]["tier"] == tier and result["device"]["at_target_memory"]
    for invalid in ([*args, "--single", str(directory)], args[:-2], args[:2]):
        with pytest.raises(SystemExit) as error:
            review.main(invalid)
        assert error.value.code == 2
    assert review.main(args) == 0
    import zipfile

    packed = args[:2]
    for tier in ("pro", "ultra"):
        path = tmp_path / f"{tier}.zip"
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as zip_out:
            for name in ("models.json", "builtin.json"):
                zip_out.write(tmp_path / tier / name, name)
        assert review.main([*args[:2], "--single", str(path)]) == 0
        assert review.main([*args[:2], "--single", str(path), "--engine-sha256", "f" * 64]) == 1
        packed.extend([f"--{tier}", str(path)])
    assert review.main(packed) == 0
    assert review.main([*packed, "--engine-sha256", "f" * 64]) == 1
    with zipfile.ZipFile(path, "a") as zip_out:
        zip_out.writestr("other.jpg", b"unexpected")
    assert review.main(packed) == 2
    path.write_bytes(b"broken")
    assert review.main(packed) == 2
    assert review.main([*args, "--engine-sha256", "a" * 64]) == 0
    assert review.main([*args, "--engine-sha256", "f" * 64]) == 1
    with pytest.raises(SystemExit) as exc:
        review.main([*args, "--engine-sha256", "abc"])
    assert exc.value.code == 2
    for token in ("NaN", "Infinity", "-Infinity", "1e999"):
        invalid = tmp_path / "invalid.json"
        invalid.write_text('{"number": ' + token + "}")
        with pytest.raises(ValueError):
            review._read(invalid)
    depth = next(r for r in report["results"] if r["slot"] == "depth" and r["cycle"] == 1)
    restore = next(r for r in report["results"] if r["slot"] == "restore" and r["cycle"] == 1)
    for field, key, invalid_value, reason in (
        (report, "after_unload_mb", [0, -1, 2], "invalid_memory_measurement"),
        (report, "after_unload_mb", [103, 87, 24000], "insufficient_memory_headroom"),
        (depth, "memory_mb", [0, 1500, 1], "invalid_memory_measurement"),
        (depth["calls"][0]["first_kernel_calls"], MLX, -1, "invalid_mlx_calls"),
        (depth["comparison"], "max_abs", 0.2, "invalid_comparison_depth"),
        (depth["comparison"], "passed", "false", "invalid_comparison_depth"),
        (restore["quality"], "output_psnr_db", 15, "invalid_comparison_restore"),
        (restore["calls"][0], "tile_precision", "fp32", "unexpected_denoise_tile"),
        (restore["calls"][0], "shapes", [[1, 3, 256, 256]], "unexpected_denoise_tile"),
        (report["photo_24mp"][-1], "tile_precision", None, "unexpected_denoise_precision"),
        (report["photo_24mp"][0], "cache_ms", -60, "invalid_photo_measurement"),
        (builtin, "platform", "macOS-15.0-x86_64", "hardware_mismatch"),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(field, key, invalid_value)
            assert reason in review.assess("ultra", report, builtin, args[1])["limitations"]
    assert review.assess("ultra", report, builtin, args[1])["limitations"] == []
    with monkeypatch.context() as patch:
        patch.setitem(report, "ram_mb", 7168)
        patch.setitem(builtin, "unified_memory_mb", 7168)
        patch.setitem(report["photo_24mp"][-1], "input_shapes", [[1, 3, 256, 256]])
        patch.setitem(report["photo_24mp"][-1], "calls", 486)
        for row in report["results"]:
            if row["slot"] == "restore":
                for call in row["calls"] + row["cpu_calls"]:
                    patch.setitem(call, "shapes", [[1, 3, 256, 256]])
        checked = review.assess("ultra", report, builtin, args[1])
        assert checked["denoise"] == {"calls": 486, "input_shapes": [[1, 3, 256, 256]], "tile_precision": "block"}
        assert set(checked["limitations"]) == {"below_target_memory", "insufficient_memory_headroom"}
        patch.setitem(report["photo_24mp"][-1], "calls", 485)
        assert "unexpected_photo_resolution" in review.assess("ultra", report, builtin, args[1])["limitations"]
    assert review.main(["--revision", "c" * 40, *args[2:]]) == 1
    fixed = builtin["models"]["pc_skin_unet_v2"][f"{MLX}_fixed"]
    fixed["input_shapes"]["input"] = [1, 4, 256, 256]
    assert "builtin_or_lut_issue" in review.assess("ultra", report, builtin, args[1])["limitations"]
    fixed["input_shapes"]["input"] = [1, 4, 512, 512]
    for photo in report["photo_24mp"]:
        photo["input_shapes"], original = [[1, 3, 256, 256]], photo["input_shapes"]
        assert "unexpected_photo_resolution" in review.assess("ultra", report, builtin, args[1])["limitations"]
        photo["input_shapes"] = original
    report["photo_24mp"][-1]["calls"] = 116
    assert "unexpected_photo_resolution" in review.assess("ultra", report, builtin, args[1])["limitations"]
    report["photo_24mp"][-1]["calls"] = 117
    report["results"][-1]["model"] = "birefnet-portrait-fp16"
    assert "unexpected_model_matte" in review.assess("ultra", report, builtin, args[1])["limitations"]
    report["build"]["engine_sha256"] = "c" * 64
    report["results"][-1]["model"] = catalog["matte"][0]
    (directory / "models.json").write_text(json.dumps(report))
    (directory / "builtin.json").write_text(json.dumps(builtin))
    assert review.main(args) == 1
    builtin["models"].pop(builtin_names[0])
    assert "builtin_or_lut_issue" in review.assess("ultra", report, builtin, args[1])["limitations"]
    (directory / "models.json").write_text("{}")
    assert review.main(args) == 2


def test_device_report_distinguishes_hardware_and_scope() -> None:
    report = _report()
    assert apple_check.summarize(report)["device_check_passed"]
    report["tier"] = "ultra"
    assert apple_check.summarize(report)["limitations"] == ["below_target_memory"]
    report["ram_mb"] = 32768
    assert apple_check.summarize(report)["device_check_passed"]
    report.update(chip="Apple M1 (Virtual) Unified GPU", ram_mb=7168)
    failures = apple_check.summarize(report)["limitations"]
    assert "physical_m_series_unconfirmed" in failures and "below_target_memory" in failures
    report.update(chip="Apple M3", ram_mb=32768, cpu_only=True)
    assert "cpu_reference" in apple_check.summarize(report)["limitations"]
    report["cpu_only"] = False
    report["results"].pop()
    assert "incomplete_slot_coverage" in apple_check.summarize(report)["limitations"]


def test_denoising_must_improve_the_photo_even_when_it_matches_cpu() -> None:
    clean = apple_check.sample_image(0, 512)
    noisy = apple_check.sample_image(0, 512, noise_sigma=28)
    good = apple_check.denoise_quality(noisy, clean.astype(np.float32) / 255, clean)
    assert good["passed"] and good["gain_db"] > 3
    for bad in (np.zeros_like(noisy, np.float32), noisy.astype(np.float32) / 255):
        assert apple_check.compare_output("restore", bad, bad)["passed"]
        assert not apple_check.denoise_quality(noisy, bad, clean)["passed"]
    report = _report()
    next(i for i in report["results"] if i["slot"] == "restore" and i["cycle"] == 1)["quality"]["gain_db"] = 0
    assert "missing_denoise_improvement" in apple_check.summarize(report)["limitations"]


def test_device_report_requires_a_complete_large_photo_sequence() -> None:
    report = _report()
    assert apple_check.summarize(report)["photo_24mp_passed"]
    report["photo_24mp"][-1]["worst_patch_mae"] = 0.15
    assert not apple_check.summarize(report)["photo_24mp_passed"]
    report["photo_24mp"][-1]["worst_patch_mae"] = 0.005
    report["photo_24mp"][-1]["worst_channel_mae_15px"] = 0.08
    assert not apple_check.summarize(report)["photo_24mp_passed"]
    report["photo_24mp"][-1]["worst_channel_mae_15px"] = 0.006
    report["photo_24mp"][-1]["calls"] = 1
    assert "missing_large_photo_check" in apple_check.summarize(report)["limitations"]
    report["photo_24mp"] = []
    assert not apple_check.summarize(report)["device_check_passed"]


def test_local_channel_check_matches_the_full_frame_across_strip_edges() -> None:
    import cv2

    image = np.full((267, 153, 3), 27, dtype=np.uint8)
    clean = image.astype(np.float32) / 255
    result = clean.copy()
    result[121:136, 47:62, 0] += 0.12
    patch, channel = apple_check._photo_restore_error(image, result)
    assert patch < 0.001
    assert channel == pytest.approx(float(cv2.blur(np.abs(result - clean), (15, 15)).max()))
    assert channel == pytest.approx(0.12)


@pytest.mark.parametrize("fault", [
    "none", "changed", "rerun", "cpu", "mutation", "oom", "damaged_patch", "color", "tile_size", "precision", "retry",
])
def test_photo_check_verifies_cache_model_and_input(
    fault: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = apple_check.sample_image(0, 512)
    events = []
    count = 0
    graph = "scunet_psnr.onnx"

    def simulate(_suite, pixels, slot, portrait):
        nonlocal count
        count += 1
        assert portrait and slot == "restore"
        if count == 1 or fault == "rerun":
            events.extend([{
                "graph": graph, "shapes": [[1, 3, 384, 384]], "provider": CPU if fault == "cpu" else MLX,
                "first_kernel_calls": {MLX: 1}, "tile_precision": "fp16",
            } for _ in range(2)])
            if fault == "tile_size":
                events[1]["shapes"] = [[1, 3, 256, 256]]
            if fault == "precision":
                events[1]["tile_precision"] = "fp32"
            if fault == "retry":
                events[1]["precision_fallback"] = "RuntimeError"
        value = pixels.astype(np.float32) / 255
        if fault == "damaged_patch":
            value[:128, :128] = 0.6
        if fault == "color":
            value[121:136, 45:62, 0] = np.clip(value[121:136, 45:62, 0] + 0.14, 0.0, 1.0)
        if count == 2 and fault == "changed":
            value[0, 0] = 0
        if fault == "mutation" and count == 2:
            pixels[0, 0] = 0
        return value

    monkeypatch.setattr(apple_check, "exercise", simulate)
    monkeypatch.setattr(apple_check, "memory_info", lambda: [8900, 1400, 3200])
    stats = SimpleNamespace(oom_events=int(fault == "oom"), last_fallback_reason=None)
    suite = SimpleNamespace(manager=SimpleNamespace(pool=SimpleNamespace(status=lambda: stats)))
    if fault != "none":
        with pytest.raises(ValueError):
            apple_check._photo_result(suite, image, "restore", events, graph)
        return
    measured = apple_check._photo_result(suite, image, "restore", events, graph)
    assert measured["cache_equal"] and measured["calls"] == 2 and measured["shape"] == list(image.shape)
    assert measured["tile_precision"] == "fp16"


@pytest.mark.parametrize("version", ["macOS-14.0-arm64-arm-64bit", "macOS-14.4.1-arm64", "macOS-15.3-x86_64", ""])
def test_device_check_enforces_arm64_deployment_target_and_unload_peak(version):
    report = _report()
    report["platform"] = version
    assert "unsupported_macos_or_architecture" in apple_check.summarize(report)["limitations"]
    report["platform"] = "macOS-14.5-arm64-arm-64bit"
    assert apple_check.summarize(report)["device_check_passed"]
    report["after_unload_mb"] = [100, 900, 12345]
    result = apple_check.summarize(report)
    assert result["peak_footprint_mb"] == 12345
    assert result["limitations"] == ["insufficient_memory_headroom"]


def test_device_report_rejects_unknown_hardware_or_excess_memory() -> None:
    report = _report()
    report.update(hardware_model="VirtualMac2,1", metal_device=None)
    report["results"][1]["memory_mb"][2] = 13000
    found = apple_check.summarize(report)["limitations"]
    assert "missing_metal_device" in found and "physical_m_series_unconfirmed" in found
    assert "insufficient_memory_headroom" in found


def test_device_report_requires_heavy_gpu_coverage_and_matching_references() -> None:
    report = _report()
    report["results"][0]["cpu_calls"][0]["shapes"] = [[2, 3]]
    report["results"][2]["expected"] = CPU
    report["results"][3]["error"] = "inference error"
    summary = apple_check.summarize(report)
    assert "missing_cpu_parity" in summary["limitations"]
    assert "heavy_model_not_accelerated" in summary["limitations"]
    assert summary["slots_passed"] == len(apple_check.SLOTS) - 1


def test_portrait_diagnostic_rejects_wrong_face_and_blank_mask() -> None:
    image = apple_check.sample_image(0, 512)
    fake = SimpleNamespace(detect_faces=lambda *_: [SimpleNamespace(bounds=(0, 0, 20, 20), score=0.9)])
    with pytest.raises(ValueError, match="detection"):
        apple_check.exercise(fake, image, "face_detector", portrait=True)
    mask = np.zeros(image.shape[:2], np.float32)
    fake.predict_scene_parsing = lambda *_: SimpleNamespace(
        person=mask, sky=mask, building_structure=mask, vegetation=mask,
    )
    with pytest.raises(ValueError, match="person"):
        apple_check.exercise(fake, image, "scene_parsing", portrait=True)


def test_device_report_catches_registration_without_dispatch_and_fallback() -> None:
    report = _report()
    for item in report["results"]:
        item["calls"][0]["first_kernel_calls"] = {CPU: 1}
    report["results"][0]["last_fallback"] = "CPU retry"
    report["results"][-1]["oom"] = 1
    found = apple_check.summarize(report)
    assert not found["device_check_passed"]
    assert "no_mlx_execution" in found["limitations"]
    assert "inference_error_or_fallback" in found["limitations"]


def test_check_rejects_an_output_next_to_weights_and_preserves_settings(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    saved = models / "ai_runtime_config.json"
    saved.write_text('{"tier_override": "lite"}')
    args = ["--models-dir", str(models), "--cpu-only", "--slot", "face_detector", "--output"]
    with pytest.raises(SystemExit):
        apple_check.main([*args, str(saved)])
    out = tmp_path / "report.json"
    assert apple_check.main([*args, str(out)]) == 1
    assert json.loads(out.read_text())["errors"]
    assert list(models.iterdir()) == [saved]
    assert saved.read_text() == '{"tier_override": "lite"}'


@pytest.mark.parametrize("tier", ["pro", "pro_max", "ultra"])
def test_large_photo_lab_uses_the_complete_pack_without_explicit_slot_filters(
    tier: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import apple_vision_smoke as smoke

    downloaded = []
    measured = []

    async def prepare(requested, slots):
        downloaded.append((requested, slots))

    monkeypatch.setattr(smoke, "prepare", prepare)
    monkeypatch.setattr(smoke, "check", lambda args: measured.extend(args) or 0)
    monkeypatch.setattr(sys, "argv", [
        "apple_vision_smoke.py", "--download", "--tier", tier, "--portrait",
        "--compare-cpu", "--denoise-control", "--large-photo", "--cycles", "2",
    ])
    assert smoke.main() == 0
    assert downloaded == [(tier, list(apple_check.SLOTS))]
    assert "--slot" not in measured and "--portrait" in measured and "--large-photo" in measured
    assert "--compare-cpu" in measured and "--denoise-control" in measured
    frozen = []

    def run(argv, *, check):
        assert not check
        frozen.append(argv)
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(smoke, "subprocess", SimpleNamespace(run=run))
    engine = Path("Preview App/Contents/MacOS/portrait-craft-backend")
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--engine", str(engine)])
    assert smoke.main() == 3
    assert frozen == [[engine, "--apple-model-check", *measured]]
    assert downloaded == [(tier, list(apple_check.SLOTS))] * 2
    monkeypatch.setattr(sys, "argv", ["apple_vision_smoke.py", "--slot", "matte", "--tier", tier])
    measured.clear()
    assert smoke.main() == 0
    assert measured[-2:] == ["--slot", "matte"]


def test_saved_samples_are_only_the_builtin_portrait_and_visual_outputs(tmp_path: Path) -> None:
    import cv2

    folder = tmp_path / "samples"
    original = apple_check.sample_image(0, 512)
    pixels = original.astype(np.float32) / 255
    mask = np.zeros(original.shape[:2], dtype=np.float32)
    mask[:128] = 1
    apple_check._save_sample(folder, "face_embed", original, np.ones(512))
    assert not folder.exists()
    apple_check._save_sample(folder, "matte", original, mask)
    apple_check._save_sample(folder, "depth", original, mask)
    apple_check._save_sample(folder, "restore", original, pixels)
    assert sorted(p.stem for p in folder.iterdir()) == [
        "alpha", "cutout", "depth", "portrait", "restore-input", "restore-output",
    ]

    def read(name):
        return cv2.imdecode(np.frombuffer((folder / f"{name}.png").read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)

    np.testing.assert_array_equal(read("alpha"), mask * 255)
    np.testing.assert_array_equal(read("depth"), mask * 255)
    np.testing.assert_array_equal(read("cutout")[:128, :, ::-1], original[:128])
    for item in ("portrait", "restore-input", "restore-output"):
        np.testing.assert_array_equal(read(item)[:, :, ::-1], original)
    with pytest.raises(FileExistsError):
        apple_check._save_sample(folder, "matte", original, mask)


def test_samples_vary_without_user_images() -> None:
    a = apple_check.sample_image(0, 768)
    b = apple_check.sample_image(1, 768)
    noisy = apple_check.sample_image(0, 768, noise_sigma=24)
    assert np.array_equal(noisy, apple_check.sample_image(0, 768, noise_sigma=24))
    assert 18 < (noisy.astype(np.float32) - a).std() < 25
    assert max(a.shape) == 768 and a.shape == b.shape and a.shape[2] == 3
    assert a.dtype == np.uint8 and a.flags.c_contiguous and not np.array_equal(a, b)


def test_diagnostic_rejects_mlx_registration_without_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Fake:
        def __init__(self, path, sess_options, providers):
            self.profile = Path(sess_options.profile_file_prefix).with_suffix(".json")

        def disable_fallback(self):
            pass

        def get_providers(self):
            return [MLX, CPU]

        def get_inputs(self):
            return ["input"]

        def get_outputs(self):
            return ["output"]

        def run(self, outputs, feeds):
            return [feeds["input"]]

        def end_profiling(self):
            self.profile.write_text(json.dumps([{"cat": "Node", "args": {"provider": CPU}}]))
            return str(self.profile)

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        InferenceSession=Fake, SessionOptions=SimpleNamespace,
    ))
    monkeypatch.setattr(mlx_provider, "configure_mlx", lambda opts: None)
    session = mlx_provider.AppleSession(tmp_path / "model.onnx", profile=True)
    try:
        path = session._session.profile
        with pytest.raises(RuntimeError, match="no MLX kernel"):
            session.run(None, {"input": np.ones(1)})
    finally:
        session.close()
    assert not path.exists()


def test_exact_512_crop_does_not_resize_small_or_portrait_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = []

    class Options:
        def __init__(self):
            self.sizes = {}

        def add_free_dimension_override_by_name(self, name, value):
            self.sizes[name] = value

    class Session:
        def __init__(self, path, sess_options, providers):
            self.shape = [sess_options.sizes.get(n, n) for n in ("batch", 4, "height", "width")]
            history.append(self.shape)

        def disable_fallback(self):
            pass

        def get_providers(self):
            return [MLX, CPU]

        def get_inputs(self):
            return [SimpleNamespace(name="input", shape=self.shape)]

        def get_outputs(self):
            return ["alpha", "residual"]

        def run(self, outputs, feeds):
            if isinstance(self.shape[-1], int):
                assert list(feeds["input"].shape) == self.shape
            return [feeds["input"][:, :1], feeds["input"][:, 1:]]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Session, SessionOptions=Options))
    monkeypatch.setattr(mlx_provider, "configure_mlx", lambda opts: None)
    session = mlx_provider.AppleSession(tmp_path / "pc_skin_unet_v2.onnx")
    dynamic = ["batch", 4, "height", "width"]
    try:
        for h, w in [(128, 256), (512, 512), (512, 512), (512, 384), (256, 256)]:
            result = session.run(None, {"input": np.ones((1, 4, h, w), np.float32)})
            assert result[0].shape == (1, 1, h, w) and result[1].shape == (1, 3, h, w)
            assert session.get_inputs()[0].shape == dynamic
        assert history == [dynamic, [1, 4, 512, 512], dynamic]
    finally:
        session.close()


def test_apple_routes_match_the_validated_model_packs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from portrait_craft.ai_runtime.coreml import COREML
    from portrait_craft.ai_runtime.manager import ModelManager

    monkeypatch.delenv("PORTRAIT_CRAFT_APPLE_BACKEND", raising=False)
    manager = ModelManager(models_dir=tmp_path / "models", strict_commercial_edition=False)
    for tier in ("pro", "pro_max", "ultra"):
        targets = manager.recommended_models_for_tier(tier)
        for slot in apple_check.SLOTS:
            expected = CPU if slot in apple_check.CPU_ALLOWED else MLX
            assert mlx_provider.apple_providers(targets[slot], (COREML, CPU))[0] == expected


def test_replaced_weight_is_not_rewritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    path = tmp_path / "codeformer_fp16.onnx"
    path.write_bytes(b"catalog")
    expected = (7, hashlib.sha256(b"catalog").hexdigest())
    monkeypatch.setattr(mlx_provider, "_catalog_weights", lambda: {path.name: expected})
    mlx_provider._verify_weight(path)
    update = tmp_path / "replacement"
    update.write_bytes(b"unknown")
    update.replace(path)
    with pytest.raises(ValueError, match="original"):
        mlx_provider._verify_weight(path)


@pytest.mark.parametrize("slot", ["matte", "depth", "relight", "face_restore", "interactive_seg", "culling_iq"])
def test_output_tolerances_reject_broken_results(slot: str) -> None:
    value = np.array([0.0, 0.6, 0.8], np.float32)
    assert apple_check.compare_output(slot, value.copy(), value)["passed"]
    assert not apple_check.compare_output(slot, -value, value)["passed"]
    with pytest.raises(ValueError):
        apple_check.compare_output(slot, value * np.nan, value)


@pytest.mark.parametrize(
    ("name", "dims"),
    [("scunet_psnr.onnx", ["unk__0", "unk__1", "unk__2", "unk__3"]),
     ("nafnet_sidd_width64.onnx", ["batch", 3, "width", "height"])],
)
def test_apple_tile_binding_preserves_real_dimensions(
    name: str, dims: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[tuple[int, ...]] = []

    class Options:
        def __init__(self):
            self.sizes = {}

        def add_free_dimension_override_by_name(self, key, value):
            self.sizes[key] = value

    class Fake:
        def __init__(self, path, sess_options, providers):
            self.shape = tuple(sess_options.sizes.get(v, v) for v in dims)
            opened.append(self.shape)

        def disable_fallback(self):
            pass

        def get_providers(self):
            return [MLX, CPU]

        def get_inputs(self):
            return [SimpleNamespace(shape=self.shape)]

        def run(self, outputs, feeds):
            assert feeds["input"].shape == self.shape
            return [feeds["input"].copy()]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Fake, SessionOptions=Options))
    limits = []
    trimmed = []
    monkeypatch.setattr(mlx_provider, "configure_mlx", lambda opts, cache_mb: limits.append(cache_mb))
    monkeypatch.setattr(mlx_provider, "_trim_tile_cache", lambda: trimmed.append(True))
    monkeypatch.setattr(mlx_provider, "_verify_weight", lambda p: None)
    monkeypatch.setattr("portrait_craft.core.metal_lut.memory_info", lambda: (6500, 300, 900))
    monkeypatch.setattr("portrait_craft.core.metal_lut.device_info", lambda: (8000, 300, False))
    monkeypatch.setattr(
        "portrait_craft.ai_runtime.apple_precision.prepare_denoiser", lambda src, out, mode: out.write_bytes(b"tile"),
    )
    from portrait_craft.ai_runtime.pool import ModelPool

    session = mlx_provider.AppleSession(tmp_path / name)
    pool = ModelPool(unified_memory=True, session_factory=lambda *_: session)
    spec = SimpleNamespace(id="test", tier="pro", slot="restore", est_vram_mb=200)
    pool.acquire(spec, tmp_path / name, providers=[MLX, CPU])
    assert "last_tile" not in pool.status().loaded_models[0]
    try:
        for h, w, calls in [(256, 256, 1), (256, 256, 2), (192, 128, 1), (256, 256, 1)]:
            image = np.zeros((1, 3, h, w), dtype=np.float32)
            assert session.get_inputs()[0].shape == dims
            assert session.run(None, {"input": image})[0].shape == image.shape
            tile = pool.status().loaded_models[0]["last_tile"]
            assert tile == {
                "shape": list(image.shape), "calls": calls,
                "precision": mlx_provider.denoiser_precision(name, image.shape),
            }
        assert opened == [(1, 3, 256, 256), (1, 3, 192, 128), (1, 3, 256, 256)]
        assert limits == [128, 128, 128] and not trimmed
        edge = 384 if name == "scunet_psnr.onnx" else 512
        for size in (edge, edge, 256, edge):
            session.run(None, {"input": np.zeros((1, 3, size, size), np.float32)})
        assert limits[-3:] == [512, 128, 512] and len(trimmed) == 1
    finally:
        session.close()
    assert len(trimmed) == 2


@pytest.mark.parametrize("ram,gpu", [
    (None, (8192, 128, False)), ((6000, 256, 512), None),
    ((3000, 256, 512), (8192, 128, False)), ((6000, 256, 512), (4600, 1450, False)),
])
def test_use_small_cache_when_memory_is_tight_or_unknown(monkeypatch, ram, gpu):
    monkeypatch.setattr("portrait_craft.core.metal_lut.memory_info", lambda: ram)
    monkeypatch.setattr("portrait_craft.core.metal_lut.device_info", lambda: gpu)
    assert mlx_provider._tile_cache_mb("scunet_psnr.onnx", (1, 3, 384, 384)) == 128
    assert mlx_provider._tile_cache_mb("nafnet_sidd_width64.onnx", (1, 3, 512, 512)) == 128
    assert mlx_provider._tile_cache_mb("other.onnx", (1, 3, 512, 512)) == 128


@pytest.mark.parametrize(("filename", "precision"), [("scunet_psnr.onnx", "fp16"), ("nafnet_sidd_width64.onnx", "block")])
@pytest.mark.parametrize("failure", ["none", "convert", "inference", "nan", "dimensions", "range_or_dtype", "both", "oom", "unknown_weight"])
def test_compact_tile_can_retry_the_original_on_the_same_thread(tmp_path, monkeypatch, failure, filename, precision):
    import threading

    original = tmp_path / filename
    original.write_bytes(b"catalog weight")
    calls = []
    thread_ids = set()
    working_files = []

    class Options:
        def add_free_dimension_override_by_name(self, *_args):
            pass

    def verify(source):
        assert source == original and source.read_bytes() == b"catalog weight"
        if failure == "unknown_weight":
            raise ValueError("weight mismatch")

    def prepare(source, target, requested):
        assert source == original and requested == precision and source.parent != target.parent
        thread_ids.add(threading.get_ident())
        working_files.append(target)
        if failure == "convert":
            raise RuntimeError("failed conversion")
        target.write_bytes(b"compact")

    class Fake:
        def __init__(self, path, sess_options, providers):
            assert providers == [MLX, CPU]
            self.compact = Path(path) != original
            thread_ids.add(threading.get_ident())

        def get_inputs(self):
            return [SimpleNamespace(shape=[1, 3, 256, 256])]

        def get_providers(self):
            return [MLX, CPU]

        def disable_fallback(self):
            pass

        def run(self, _outputs, feeds):
            thread_ids.add(threading.get_ident())
            calls.append(self.compact)
            image = feeds["input"]
            if failure == "both":
                raise RuntimeError("both failed")
            if self.compact:
                if failure == "oom":
                    raise MemoryError()
                if failure == "inference":
                    raise RuntimeError("unsupported graph")
                if failure == "nan":
                    return [image * np.nan]
                if failure == "dimensions":
                    return [image[:, :, :128, :128]]
                if failure == "range_or_dtype":
                    # SIDD validates intensity-conditioned ranges in run_nafnet_tile.
                    return [image * 4] if precision == "fp16" else [image.astype(np.float16)]
            return [image.copy()]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Fake, SessionOptions=Options))
    monkeypatch.setattr(mlx_provider, "_verify_weight", verify)
    monkeypatch.setattr(mlx_provider, "configure_mlx", lambda *args, **kwargs: None)
    monkeypatch.setattr("portrait_craft.ai_runtime.apple_precision.prepare_denoiser", prepare)
    session = mlx_provider.AppleSession(original)
    inputs = {"input": np.ones((1, 3, 256, 256), dtype=np.float32)}
    try:
        if failure == "unknown_weight":
            with pytest.raises(ValueError, match="weight mismatch"):
                session.run(None, inputs)
            assert not working_files and not calls
        elif failure == "oom":
            with pytest.raises(MemoryError):
                session.run(None, inputs)
            assert calls == [True] and session.precision_fallback is None
            assert session.last_tile is None
        elif failure == "both":
            with pytest.raises(RuntimeError, match="both failed"):
                session.run(None, inputs)
            assert calls == [True, False]
        else:
            for _ in range(2):
                np.testing.assert_array_equal(session.run(None, inputs)[0], inputs["input"])
            if failure == "none":
                assert calls == [True, True] and session.tile_precision == precision
                assert session.precision_fallback is None
            else:
                assert calls == ([False, False] if failure == "convert" else [True, False, False])
                assert session.tile_precision == "fp32" and session.precision_fallback
            assert session.last_tile == {"calls": 2, "shape": [1, 3, 256, 256], "precision": session.tile_precision}
    finally:
        session.close()
    assert len(thread_ids) <= 1 and threading.get_ident() not in thread_ids
    assert len(working_files) <= 1 and all(not p.parent.exists() for p in working_files)
    assert original.read_bytes() == b"catalog weight"


def test_same_device_precision_retry_is_reported_separately_from_cpu_fallback():
    report = _report()
    row = next(r for r in report["results"] if r["slot"] == "restore")
    row["calls"][0]["precision_fallback"] = "NonFiniteOutputError"
    summary = apple_check.summarize(report)
    assert "unexpected_precision_fallback" in summary["limitations"]
    assert "unexpected_cpu_execution" not in summary["limitations"]
    assert not summary["device_check_passed"]


def test_only_validated_denoiser_shapes_can_run_reduced_precision():
    select = mlx_provider.denoiser_precision
    for edge in (256, 384, 512):
        shape = (1, 3, edge, edge)
        assert select("scunet_psnr.onnx", shape) == "fp16"
        assert select("nafnet_sidd_width64.onnx", shape) == "block"
        assert select("other.onnx", shape) == "fp32"
    for shape in ((), (1, 3, 256, 320), (1, 3, 128, 128), (2, 3, 384, 384), (1, 3, 640, 640)):
        for name in mlx_provider._DENOISE_DIMS:
            assert select(name, shape) == "fp32"
