"""Exercise the app copied from the read-only disk image on an isolated CI host."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import platform
import plistlib
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from PIL import Image


def _report_native_failure(binary: str, started: float) -> None:
    # Restrict diagnostics to the crashing sidecar on this disposable runner. Never
    # publish the complete IPS, paths, environment, registers or other processes.
    if os.environ.get("GITHUB_ACTIONS") != "true" or binary not in {
        "portrait-craft-backend", "portrait-craft-backend-aarch64-apple-darwin",
    }:
        return
    folder = Path.home() / "Library/Logs/DiagnosticReports"
    for _ in range(15):
        for path in folder.glob(f"{binary}*.ips"):
            try:
                if path.stat().st_mtime < started - 1:
                    continue
                data = json.loads(path.read_text().split("\n", 1)[1])
                if data.get("procName") != binary:
                    continue
                images = data["usedImages"]
                thread = data["threads"][data["faultingThread"]]
                print("macOS crash", data["exception"]["type"], thread.get("queue"))
                for frame in thread["frames"][:30]:
                    library = images[frame["imageIndex"]].get("name")
                    print(library, frame.get("symbol", "?")[:160], frame.get("imageOffset"))
                return
            except (IndexError, KeyError, ValueError, OSError, TypeError):
                continue
        time.sleep(1)
    # A hosted runner may not persist .ips reports. Show only runtime warnings
    # and errors of this test process from the last minute.
    subprocess.run([
        "/usr/bin/log", "show", "--last", "1m", "--style", "compact", "--predicate",
        f'process == "{binary}" AND (messageType == "Error" OR messageType == "Fault")',
    ], check=False, timeout=30)


def run(*args, timeout=180):
    started = time.time()
    try:
        subprocess.run(args, check=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        if exc.returncode < 0:
            _report_native_failure(Path(args[0]).name, started)
        raise


def request(port, route, payload=None, *, timeout=90, headers=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(f"http://127.0.0.1:{port}{route}", data=body, headers={"Content-Type": "application/json", **(headers or {})})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def launched(args, port, log, *, env=None, show_log=True):
    with log.open("wb") as output:
        proc = subprocess.Popen(args, stdout=output, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"{args[0]} exited {proc.returncode}")
                try:
                    info = request(port, "/health?fast=true")
                except URLError:
                    pass
                else:
                    if info["status"] == "ok" and info["mcp"]["server_name"] == "portrait-craft":
                        yield info
                        break
                time.sleep(0.5)
            else:
                raise RuntimeError("Timed out waiting for app readiness")
        except Exception:
            if show_log:
                print(log.read_text(errors="replace")[-3000:])
            raise
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=10)


def exercise_restore(port, work, *, tier, provider="MLXExecutionProvider"):
    """Check selection, preview and export with both tiers installed on the same device."""
    import numpy as np
    from portrait_craft.ai_runtime.apple_check import sample_image

    def frame(data):
        with Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[1]))) as photo:
            return np.asarray(photo.convert("RGB"), np.float32)

    def pool():
        state = request(port, "/system/acceleration")["pool"]
        assert not state["oom_events"] and not state["last_fallback_reason"], state
        return {(m["model_id"], m["provider"]) for m in state["loaded_models"]}

    model = "scunet-psnr-denoise" if tier == "pro" else "nafnet-sidd-width64"
    state = request(port, "/system/acceleration", {"tier_override": tier, "execution_mode": "serial"})
    assert state["hardware"]["effective_tier"] == tier
    work = work / tier
    work.mkdir()
    source = work / "模型 预览"
    source.mkdir()
    image = source / "带噪人像.png"
    Image.fromarray(sample_image(0, 512, noise_sigma=28)).save(image)
    original = image.read_bytes()
    base = {"preset": "vivid_portrait", "export_max_edge": 512}
    recipe = {**base, "adjustments": {"restore": {"mode": "denoise", "strength": 100, "detail_preserve": 0}}}
    clean_path = work / "无噪样片.png"
    Image.fromarray(sample_image(0, 512)).save(clean_path)
    clean = frame(request(port, "/edit/preview", {"input_path": str(clean_path), **base})["after"])
    control = request(port, "/edit/preview", {"input_path": str(image), **base})
    assert (model, provider) not in pool()
    preview = request(port, "/edit/preview", {"input_path": str(image), **recipe})
    assert preview["source_size"] == [384, 512]
    assert (model, provider) in pool(), pool()
    after = frame(preview["after"])
    noisy = frame(control["after"])
    change = float(np.mean(np.abs(after - noisy)))
    before_error = float(np.mean(np.abs(noisy - clean)))
    after_error = float(np.mean(np.abs(after - clean)))
    print(f"{model} {provider} MAE to clean preview {before_error:.3f} -> {after_error:.3f}", flush=True)
    assert after_error < 0.7 * before_error, (before_error, after_error)
    assert 0.5 < change < 80, change
    out = work / "模型 导出"
    job = request(port, "/jobs", {"input_dir": str(source), "output_dir": str(out), **recipe})
    for _ in range(360):
        status = request(port, "/jobs/" + job["job_id"])
        if status["status"] in {"failed", "partial_failed", "cancelled", "completed"}:
            break
        time.sleep(0.5)
    assert status["status"] == "completed", str(status)[:1100]
    exported = Path(status["results"][0]["output_export_path"]).resolve()
    assert exported.is_relative_to(out.resolve()) and image.read_bytes() == original
    with Image.open(exported) as result:
        assert result.size == (384, 512), result.size
        diff = float(np.mean(np.abs(after - np.asarray(result.convert("RGB"), np.float32))))
    assert diff < 2 and diff < change, (diff, change)
    pool()
    print(f"{model} {provider}: preview MAE vs disabled={change:.3f}, vs export={diff:.3f}", flush=True)
    if tier == "ultra":
        # A smooth, dim background crop caused a finite but corrupt SIDD result.
        dark = work / "深灰背景.png"
        Image.fromarray(sample_image(0, 6000)[:512, 250:634]).save(dark)
        dim_control = request(port, "/edit/preview", {"input_path": str(dark), **base})
        dim_after = request(port, "/edit/preview", {"input_path": str(dark), **recipe})
        delta = np.abs(frame(dim_control["after"]) - frame(dim_after["after"]))
        assert (model, provider) in pool(), pool()
        print(f"Dark region change: mean={delta.mean():.3f}, p99={np.percentile(delta, 99):.3f}", flush=True)
        assert delta.mean() < 3 and np.percentile(delta, 99) <= 10


def exercise_portrait_preview(port, work, *, tier, provider="MLXExecutionProvider"):
    """Exercise the editor with the entire pack installed, then move the exposure slider."""
    import numpy as np
    from portrait_craft.ai_runtime.apple_check import sample_image

    model = "birefnet-portrait-fp16" if tier == "pro" else "birefnet-hr-matting"
    request(port, "/system/acceleration", {"tier_override": tier, "execution_mode": "serial"})
    source = work / f"{tier} 人像样片.png"
    Image.fromarray(sample_image(0, 768)).save(source)
    original = source.read_bytes()
    frames = []
    times = []
    counts = []
    for exposure in (0.0, 0.25):
        started = time.monotonic()
        preview = request(port, "/edit/preview?include_semantic_mask=false", {
            "input_path": str(source), "preset": "vivid_portrait",
            "adjustments": {"color": {"exposure": exposure}},
        }, timeout=780)
        times.append(round(time.monotonic() - started, 3))
        assert preview["source_size"] == [576, 768] and preview["faces"] >= 1
        with Image.open(io.BytesIO(base64.b64decode(preview["after"].split(",", 1)[1]))) as frame:
            assert frame.size == (576, 768)
            frames.append(np.asarray(frame.convert("RGB"), dtype=np.float32))
        state = request(port, "/system/acceleration")
        pool = state["pool"]
        assert state["hardware"]["effective_tier"] == tier
        assert not pool["oom_events"] and not pool["last_fallback_reason"], pool
        used = [m for m in pool["loaded_models"] if m["model_id"] == model and m["provider"] == provider]
        assert len(used) == 1, pool
        counts.append(used[0]["use_count"])
    assert counts[0] == counts[1] >= 1 and source.read_bytes() == original
    assert float(frames[1].mean() - frames[0].mean()) > 1.0
    print(f"Portrait preview {tier} {model} {provider}: {times[0]}s, exposure change {times[1]}s", flush=True)
    return {"model": model, "provider": provider, "first_seconds": times[0],
            "exposure_seconds": times[1], "matte_uses": counts}


def exercise_installed_packs(port):
    """Match the actual first-run download endpoint, without starting any downloads."""
    from portrait_craft.ai_runtime.apple_check import SLOTS

    for tier in ("pro", "pro_max", "ultra"):
        request(port, "/system/acceleration", {
            "tier_override": tier, "model_preference": "quality", "execution_mode": "serial",
        })
        state = request(port, "/models")
        acceleration = state["acceleration"]
        assert acceleration["hardware"]["effective_tier"] == tier
        selected = [
            m for m in state["models"]
            if m["runtime"] == "onnx" and m["slot"] in SLOTS and m["recommended_for_current_tier"]
        ]
        assert len(selected) == len(SLOTS) == 14 and {m["slot"] for m in selected} == set(SLOTS)
        assert sum(1 + len(m["auxiliary_files"]) for m in selected) == 16
        assert all(m["installed"] and m["active_for_slot"] for m in selected)
        assert all(acceleration["slots"][m["slot"]]["active_model_id"] == m["id"] for m in selected)
        tasks = request(port, "/models/install-recommended", {"tier": tier, "include_heavy_generative": False})["tasks"]
        assert len(tasks) == len(selected) and all(t["status"] == "completed" for t in tasks)
        assert {t["model_id"]: t["verified_sha256"] for t in tasks} == {m["id"]: m["sha256"] for m in selected}
        print(f"Model Center {tier}: 14 verified tools, 16 files, no pending downloads", flush=True)


def exercise_engine(port, work):
    source = work / "测试 images"
    source.mkdir()
    image = source / "色彩测试.jpg"
    Image.new("RGB", (480, 320), (97, 117, 150)).save(image)
    original = image.read_bytes()
    recipe = {"preset": "vivid_portrait", "adjustments": {"color": {"exposure": 0.6}}, "export_max_edge": 240}
    preview = request(port, "/edit/preview", {"input_path": str(image), **recipe})
    assert preview["source_size"] == [480, 320]
    colors = []
    for field in ("before", "after"):
        with Image.open(io.BytesIO(base64.b64decode(preview[field].split(",", 1)[1]))) as frame:
            colors.append(frame.convert("RGB").getpixel((frame.width // 2, frame.height // 2)))
    before, after = colors
    # The vivid preset increases saturation. Individual channels may decrease despite +EV.
    assert max(abs(a - b) for a, b in zip(after, before, strict=True)) > 10, colors
    out = work / "导出"
    job = request(port, "/jobs", {"input_dir": str(source), "output_dir": str(out), **recipe})
    for _ in range(180):
        status = request(port, "/jobs/" + job["job_id"])
        if status["status"] in {"failed", "partial_failed", "cancelled", "completed"}:
            break
        time.sleep(0.5)
    assert status["status"] == "completed", str(status)[:1500]
    exported = Path(status["results"][0]["output_export_path"]).resolve()
    assert exported.is_relative_to(out.resolve()) and image.read_bytes() == original
    with Image.open(exported) as result:
        assert result.size == (240, 160), result.size
        exported_color = result.convert("RGB").getpixel((120, 80))
        assert max(abs(a - b) for a, b in zip(after, exported_color, strict=True)) <= 5, (after, exported_color)
    print("Preview, batch export, non-ASCII paths and source preservation passed")


def verify_engine(engine, work):
    os.environ["PORTRAIT_CRAFT_PREVIEW_SMOKE"] = "1"
    report = work / "report.json"
    run(engine, "--self-test", "--self-test-out", report, "--data-dir", work / "selftest")
    info = json.loads(report.read_text())
    assert info["frozen"] and "CoreMLExecutionProvider" in info["dependencies"]["ort_providers"]
    assert info["metal_device"] and info["memory_mb"] and info["mlx_plugin"]
    assert info["skin_session"]["pc_skin_unet_v2.onnx"] == "MLXExecutionProvider"
    return info


def verify(path, work):
    mount = work / "mounted"
    app = work / "Portrait Craft Preview.app"
    run("hdiutil", "attach", path, "-readonly", "-nobrowse", "-mountpoint", mount)
    try:
        instructions = Path("docs/mac-preview-test.txt").read_bytes()
        assert (mount / "README.zh-CN.txt").read_bytes() == (path.parent / "README.zh-CN.txt").read_bytes() == instructions
        diagnostic = mount / "Check AI Models.command"
        assert os.access(diagnostic, os.X_OK) and diagnostic.read_bytes() == Path("scripts/check_mac_models.command").read_bytes()
        run("bash", "-n", diagnostic)
        run("ditto", mount / app.name, app)
    finally:
        run("hdiutil", "detach", mount)
    plist = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    assert plist["LSMinimumSystemVersion"] == "14.5"
    assert plist["CFBundleIdentifier"] == "dev.portraitcraft.studio.macpreview"
    binaries = app / "Contents/MacOS"
    engine = binaries / "portrait-craft-backend"
    bridge = binaries / "portrait-craft-tsnet"
    desktop = binaries / plist["CFBundleExecutable"]
    run("codesign", "--verify", "--deep", "--strict", "--verbose=2", app)
    for binary in (desktop, engine, bridge):
        run("lipo", binary, "-verify_arch", "arm64")
        run("codesign", "--verify", "--strict", binary)
    info = verify_engine(engine, work)
    with engine.open("rb") as stream:
        identity = {
            "version": info["version"],
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "engine_sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }
    print("Checked package identity", identity, flush=True)
    if models := os.environ.get("PC_TEST_MODELS"):
        from portrait_craft.ai_runtime.apple_check import _check_target_photo

        output = Path(os.environ.get("PC_TEST_REPORT", work / "packaged.json"))
        for tier in ("pro", "ultra"):
            report = output.with_name(f"packaged-{tier}-full.json")
            run(engine, "--apple-model-check", "--models-dir", models, "--tier", tier,
                "--cycles", "2", "--edge", "768", "--portrait", "--denoise-control",
                "--compare-cpu", "--large-photo", "--save-samples", "--output", report, timeout=6000)
            folder = report.with_name(report.stem + "-samples")
            for name in ("portrait", "alpha", "cutout", "depth", "restore-input", "restore-output"):
                with Image.open(folder / f"{name}.png") as sample:
                    assert sample.size == (576, 768)
                    sample.verify()
            measured = json.loads(report.read_text())
            assert measured["packaged"] and measured["build"] == identity and measured["backend_mode"] == "auto"
            assert measured["complete"] and not measured["errors"] and len(measured["results"]) == 28
            summary = measured["summary"]
            assert summary["slots_passed"] == 14 and len(summary["mlx_graphs"]) == 14, summary
            assert len(summary["mlx_slots"]) == 12 and summary["cpu_slots"] == ["face_detector", "human_parsing"]
            assert all(item["oom"] == 0 and not item["last_fallback"] for item in measured["results"])
            assert len({c["graph"] for item in measured["results"] for c in item["calls"]}) == 16
            repairs = [call for item in measured["results"] if item["slot"] == "inpaint" for call in item["calls"]]
            assert len(repairs) == 2 and all(
                c["graph"] == "lama_fp32.onnx" and c["shapes"] == [[1, 3, 512, 512], [1, 1, 512, 512]]
                and c["first_kernel_calls"] == {"MLXExecutionProvider": 1} for c in repairs
            ), repairs
            normals = [call for item in measured["results"] if item["slot"] == "relight" for call in item["calls"]]
            backbone = "vits" if tier == "pro" else "vitl"
            assert len(normals) == 2 and all(
                c["graph"] == f"metric3d_v2_{backbone}_fp16.onnx" and c["shapes"] == [[1, 3, 518, 518]]
                and c["first_kernel_calls"] == {"MLXExecutionProvider": 1} for c in normals
            ), normals
            expected_precision = {"pro": "fp16", "ultra": "block"}[tier]
            restore_calls = [c for item in measured["results"] if item["slot"] == "restore" for c in item["calls"]]
            assert restore_calls and all(
                c["tile_precision"] == expected_precision and not c["precision_fallback"] for c in restore_calls
            ), restore_calls
            denoised = next(item for item in measured["photo_24mp"] if item["slot"] == "restore")
            assert denoised["tile_precision"] == expected_precision, denoised
            assert measured["compare_cpu"] and summary["photo_24mp_passed"], summary
            assert set(summary["limitations"]) <= {
                "physical_m_series_unconfirmed", "below_target_memory", "insufficient_memory_headroom",
            }, summary
            print(f"Packaged {tier}: 14 tools, two cycles, 12 MLX and two CPU routes, 24 MP passed", flush=True)
            # Hosted runners have only 7 GiB and were exercising 256px tiles.
            # Reopen the actual packaged engine for both larger input sizes.
            target_report = output.with_name(f"packaged-{tier}-target-tiles.json")
            run(engine, "--apple-model-check", "--models-dir", models, "--tier", tier,
                "--target-tiles", "--output", target_report, timeout=900)
            target = json.loads(target_report.read_text())
            edge = 384 if tier == "pro" else 512
            assert target["packaged"] and target["build"] == identity and target["backend_mode"] == "auto"
            assert target["ram_mb"] == measured["ram_mb"] and target["chip"] == measured["chip"]
            assert target["target_tile_edge"] == edge and target["complete"] and not target["errors"]
            assert target["tier"] == tier and target["cycles"] == 2 and len(target["results"]) == 2
            assert not target["summary"]["device_check_passed"]
            assert "target_tile_experiment" in target["summary"]["limitations"]
            assert target["results"][0]["comparison"]["passed"] and target["results"][0]["quality"]["passed"]
            for cycle, row in enumerate(target["results"], 1):
                assert row["cycle"] == cycle and row["slot"] == "restore" and row["shape"] == [768, 576, 3]
                assert not row["last_fallback"] and not row["oom"] and len(row["calls"]) >= (6 if edge == 384 else 4)
                for call in row["calls"]:
                    assert call["provider"] == "MLXExecutionProvider" and call["shapes"] == [[1, 3, edge, edge]]
                    assert call["first_kernel_calls"]["MLXExecutionProvider"] > 0
                    assert call["tile_precision"] == expected_precision and not call["precision_fallback"]
            assert "photo_24mp" not in target and not target["summary"]["photo_24mp_passed"]
            _check_target_photo(tier, target["target_restore_24mp"])
            print(f"Packaged {tier}: {edge}px tiles passed at 24 MP, physical memory unconfirmed", flush=True)
        # CodeFormer is optional. Measure its two precision variants separately
        # and keep them out of the default editor's 14-tool download packs.
        for tier, model in (("pro", "codeformer-fp16"), ("ultra", "codeformer-fp32")):
            extra = output.with_name(f"packaged-{tier}-face-restore.json")
            run(engine, "--apple-model-check", "--models-dir", models, "--tier", tier,
                "--slot", "face_restore", "--cycles", "2", "--portrait", "--compare-cpu",
                "--require-mlx", "--output", extra, timeout=720)
            result = json.loads(extra.read_text())
            assert result["packaged"] and result["build"] == identity and result["backend_mode"] == "auto"
            assert result["complete"] and not result["errors"] and len(result["results"]) == 2
            assert result["results"][0]["comparison"]["passed"]
            assert all(row["model"] == model and not row["last_fallback"] and not row["oom"]
                       for row in result["results"])
            print(f"Optional {model} passed in the packaged engine", flush=True)
        # Pro Max has one graph not covered by either of the other two tiers.
        culling = output.with_name("packaged-pro-max-culling.json")
        run(engine, "--apple-model-check", "--models-dir", models, "--tier", "pro_max",
            "--slot", "culling_iq", "--cycles", "2", "--portrait", "--compare-cpu",
            "--require-mlx", "--output", culling, timeout=480)
        large = json.loads(culling.read_text())
        assert large["build"] == identity and large["complete"] and not large["errors"]
        assert large["backend_mode"] == "auto" and large["results"][0]["comparison"]["passed"]
        assert len(large["results"]) == 2 and all(
            row["model"] == "siglip2-large-vision-fp16" for row in large["results"]
        )
        noisy = output.with_name("packaged-ultra-noise.json")
        run(engine, "--apple-model-check", "--models-dir", models, "--tier", "ultra",
            "--slot", "restore", "--cycles", "2", "--edge", "512", "--portrait",
            "--noise-sigma", "28", "--compare-cpu", "--require-mlx", "--output", noisy, timeout=500)
        detail = json.loads(noisy.read_text())
        assert detail["build"] == identity and detail["complete"] and not detail["errors"]
        assert detail["results"][0]["comparison"]["passed"]
        assert len(detail["results"]) == 2 and all(
            row["model"] == "nafnet-sidd-width64" and row["quality"]["passed"]
            and not row["last_fallback"] and row["oom"] == 0 for row in detail["results"]
        )
        print("Packaged Ultra NAFNet passed the CPU and clean-portrait comparisons")
    benchmark = Path(os.environ.get("PC_TEST_REPORT", work / "packaged.json")).with_name("packaged-builtin.json")
    run(engine, "--apple-benchmark", "--mlx", "--edge", "512", "--fixed-crops", "--runs", "3",
        "--output", benchmark, timeout=720)
    reference = json.loads(benchmark.read_text())
    assert reference["packaged"] and reference["build"] == identity
    assert len(reference["models"]) >= 13 and not reference["issues"] and reference["lut"]["cpu"]
    assert reference["lut"]["metal"]["max_abs"] <= 2e-6
    assert all(
        row["MLXExecutionProvider"]["ort_kernel_calls"].get("MLXExecutionProvider", 0) > 0
        for row in reference["models"].values()
    )
    print("Bundled diagnostics passed on all model references, MLX and Metal LUT")
    run(bridge, "--self-test")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = os.environ.copy()
    if models:
        # Keep diagnostics and the desktop API off the user's real settings and cached maps.
        isolated = work / "isolated-models"
        for model, name in (
            ("scunet-psnr-denoise", "scunet_psnr.onnx"), ("nafnet-sidd-width64", "nafnet_sidd_width64.onnx"),
        ):
            (isolated / model).mkdir(parents=True)
            shutil.copyfile(Path(models) / model / name, isolated / model / name)
        env["PORTRAIT_CRAFT_MODELS_DIR"] = str(isolated)
        env["PORTRAIT_CRAFT_DATA_DIR"] = str(work / "engine")
    with launched([engine, "--port", str(port), "--data-dir", work / "engine"], port, work / "engine.log", env=env):
        exercise_engine(port, work)
        if models:
            for tier in ("pro", "ultra"):
                exercise_restore(port, work, tier=tier)
    if models:
        # Use the same frozen engine with both complete packs, but no saved
        # overrides from the preparation, benchmark or individual route tests.
        combined = work / "combined-models"
        for source in Path(models).glob("*/*.onnx"):
            if source.parent.name in {"codeformer-fp16", "codeformer-fp32"}:
                continue
            target = combined / source.parent.name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        env["PORTRAIT_CRAFT_MODELS_DIR"] = str(combined)
        env["PORTRAIT_CRAFT_DATA_DIR"] = str(work / "model-center")
        args = [engine, "--port", str(port), "--data-dir", work / "model-center"]
        with launched(args, port, work / "model-center.log", env=env):
            exercise_installed_packs(port)
            timings = {tier: exercise_portrait_preview(port, work, tier=tier) for tier in ("pro", "ultra")}
            output.with_name("packaged-preview.json").write_text(
                json.dumps({"build": identity, "previews": timings}, indent=2) + "\n", encoding="utf-8",
            )
    exercise_desktop(desktop, work, info["version"])


def exercise_desktop(desktop, work, version, *, env=None):
    log = work / "desktop.log"
    with launched([desktop], 8765, log, env=env) as health:
        if health["version"] != version:
            raise ValueError("Desktop did not start the expected engine version")
        for _ in range(90):
            if "webview requested backend status" in log.read_text(errors="replace"):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("No WebKit IPC from the packaged frontend")
    print("Desktop launch, WebKit IPC and bundled backend health passed")


if __name__ == "__main__":
    if sys.platform != "darwin" or platform.machine() != "arm64" or not __debug__:
        raise SystemExit("Run with regular arm64 Python on a clean macOS test host")
    with tempfile.TemporaryDirectory(prefix="pc-dmg-") as tmp:
        if sys.argv[1] == "--engine":
            verify_engine(Path(sys.argv[2]).resolve(strict=True), Path(tmp))
        else:
            verify(Path(sys.argv[1]).resolve(strict=True), Path(tmp))
