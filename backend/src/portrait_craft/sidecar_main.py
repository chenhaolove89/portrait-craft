"""Frozen standalone sidecar entrypoint for Tauri offline desktop installers."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def resolve_default_data_dir(explicit: str | None = None) -> Path:
    """Resolve a writable per-user data directory suitable for read-only install folders."""
    raw = (explicit or os.getenv("PORTRAIT_CRAFT_DATA_DIR") or "").strip()
    if raw:
        return Path(raw).expanduser().resolve(strict=False)
    if os.name == "nt":
        local_app_data = os.getenv("LOCALAPPDATA")
        if local_app_data:
            return (Path(local_app_data) / "PortraitCraft").resolve(strict=False)
    return (Path.home() / ".portrait-craft").resolve(strict=False)


def _log_sidecar(message: str) -> None:
    stream = sys.stderr or sys.stdout
    if stream is not None:
        with contextlib.suppress(Exception):
            stream.write(f"[sidecar] {message}\n")
            stream.flush()


def _configure_matplotlib(data_dir: Path) -> None:
    """Reuse the font index across onefile extractions, respecting explicit overrides."""
    if not getattr(sys, "frozen", False):
        return
    os.environ.setdefault("MPLBACKEND", "Agg")
    if "MPLCONFIGDIR" in os.environ:
        return
    cache = data_dir / "cache" / "matplotlib"
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Matplotlib has its own fallback. A cache failure must not prevent startup.
        _log_sidecar("Matplotlib cache unavailable; using library default")
        return
    os.environ["MPLCONFIGDIR"] = str(cache)


def _ensure_safe_stdio(data_dir: Path) -> None:
    """Guard against Windows GUI/noconsole frozen processes where stdout/stderr are None."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_stream: Any
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        log_path = data_dir / "sidecar.log"
        log_stream = log_path.open("a", encoding="utf-8", buffering=1)
    except OSError:
        log_stream = io.StringIO()
    if sys.stdout is None:
        sys.stdout = log_stream
    if sys.stderr is None:
        sys.stderr = log_stream


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="portrait-craft-backend",
        description="Portrait Craft standalone offline FastAPI sidecar backend.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Writable directory for jobs.sqlite3, LUT assets, and logs",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verify bundled imaging dependencies and FastAPI wiring, then exit 0",
    )
    parser.add_argument(
        "--self-test-out",
        default=None,
        help="Optional UTF-8 JSON file path to write the --self-test report (useful for console=False Windows builds)",
    )
    return parser


def _run_self_test(data_dir: Path) -> dict[str, Any]:
    import cv2
    import mediapipe
    import rawpy
    from PIL import Image

    from portrait_craft import __version__
    from portrait_craft.ai_runtime.cuda_loader import preload_nvidia_cuda_runtime
    from portrait_craft.api.app import create_app
    from portrait_craft.runtime import create_container

    if os.environ.get("PORTRAIT_CRAFT_CUDA_ARCHIVE", "").strip():
        preload_nvidia_cuda_runtime(extract_archive=True)

    try:
        import onnxruntime as ort

        ort_version = getattr(ort, "__version__", "unknown")
        ort_providers = list(ort.get_available_providers())
    except Exception:
        ort_version = "missing"
        ort_providers = []

    data_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PORTRAIT_CRAFT_DATA_DIR", str(data_dir))
    container = create_container(
        asset_dir=data_dir / "luts",
        preset_dir=data_dir / "presets",
        review_dir=data_dir / "reviews",
        project_dir=data_dir / "projects",
        jobs_db=data_dir / "jobs.sqlite3",
        collaboration_db=data_dir / "collaboration.sqlite3",
    )
    api = create_app(container=container)
    tel_cfg = container.telemetry.config if container.telemetry is not None else None
    apple_checks: dict[str, Any] = {}
    if sys.platform == "darwin" and os.getenv("PORTRAIT_CRAFT_PREVIEW_SMOKE") == "1":
        import numpy as np

        from portrait_craft.core.metal_lut import _native_library, device_info, memory_info
        from portrait_craft.retouch.foundation_vision import BuiltinMicroModelSuite

        _log_sidecar("Apple self-test: native Metal library")
        _native_library()  # The dylib must load even on a VM without a Metal device.
        apple_checks["metal_device"] = device_info() is not None
        apple_checks["memory_mb"] = memory_info()
        _log_sidecar("Apple self-test: ONNX and MLX libraries")
        import onnx
        import onnxruntime_ep_mlx

        apple_checks["onnx"] = onnx.__version__
        apple_checks["mlx_plugin"] = Path(onnxruntime_ep_mlx.library_path()).is_file()
        if apple_checks["metal_device"]:
            from portrait_craft.ai_runtime.apple_benchmark import _measure_lut

            _log_sidecar("Apple self-test: Metal LUT")
            result = _measure_lut(1, cpu_only=False)["metal"]
            if result["max_abs"] > 2e-6:
                raise RuntimeError("Metal LUT parity failure")
            apple_checks["metal_lut"] = result
        from portrait_craft.ai_runtime.mlx_provider import _bind_embedded_metal

        if getattr(sys, "frozen", False):
            _log_sidecar("Apple self-test: embedded MLX shader library")
            _bind_embedded_metal(Path(onnxruntime_ep_mlx.library_path()))
        _log_sidecar("Apple self-test: skin inference")
        suite = BuiltinMicroModelSuite()
        try:
            prediction = suite.predict_skin_unet(
                np.full((96, 128, 3), 125, np.uint8), np.full((96, 128), 255, np.uint8),
            )
            if prediction is None or prediction[0].shape != (96, 128):
                raise RuntimeError("Packaged skin inference failed")
            apple_checks["skin_session"] = suite.active_providers()
        finally:
            _log_sidecar("Apple self-test: release inference sessions")
            suite.close()
        _log_sidecar("Apple self-test: complete")
    return {
        **apple_checks,
        "status": "ok",
        "version": __version__,
        "frozen": bool(getattr(sys, "frozen", False)),
        "data_dir": str(data_dir),
        "routes": len(api.routes),
        "telemetry_configured": bool(tel_cfg and tel_cfg.endpoint_url and tel_cfg.api_key),
        "dependencies": {
            "cv2": getattr(cv2, "__version__", "unknown"),
            "mediapipe": getattr(mediapipe, "__version__", "unknown"),
            "pillow": getattr(Image, "__version__", "unknown"),
            "rawpy": getattr(rawpy, "__version__", "unknown"),
            "onnxruntime": ort_version,
            "ort_providers": ort_providers,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    cli_args = list(sys.argv[1:] if argv is None else argv)
    if sys.platform == "darwin" and cli_args and cli_args[0] in {"--apple-model-check", "--apple-benchmark"}:
        _configure_matplotlib(resolve_default_data_dir())
        if cli_args[0] == "--apple-model-check":
            from portrait_craft.ai_runtime.apple_check import main as apple_command
        else:
            from portrait_craft.ai_runtime.apple_benchmark import main as apple_command

        return apple_command(cli_args[1:])
    args = build_parser().parse_args(cli_args)
    data_dir = resolve_default_data_dir(args.data_dir)
    _ensure_safe_stdio(data_dir)

    try:
        _configure_matplotlib(data_dir)
        if args.self_test:
            report = _run_self_test(data_dir)
            payload = json.dumps(report, ensure_ascii=False)
            if args.self_test_out:
                out_path = Path(args.self_test_out).expanduser()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(payload + "\n", encoding="utf-8")
            print(payload, flush=True)
            return 0

        _log_sidecar(
            f"boot pid={os.getpid()} frozen={bool(getattr(sys, 'frozen', False))} "
            f"target=http://{args.host}:{args.port}"
        )
        data_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PORTRAIT_CRAFT_DATA_DIR", str(data_dir))

        import uvicorn

        from portrait_craft.ai_runtime.cuda_loader import start_cuda_runtime_background_warmup
        from portrait_craft.api.app import create_app
        from portrait_craft.core.security import (
            is_loopback_host,
            resolve_admin_token_requirement,
        )
        from portrait_craft.runtime import create_container

        imported = time.perf_counter()
        _log_sidecar(f"imports ready in {imported - t0:.2f}s")
        requested_admin_token = True if not is_loopback_host(args.host) else None
        admin_required = resolve_admin_token_requirement(
            requested_admin_token,
            os.getenv("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN"),
        )
        container = create_container(
            asset_dir=data_dir / "luts",
            preset_dir=data_dir / "presets",
            review_dir=data_dir / "reviews",
            project_dir=data_dir / "projects",
            jobs_db=data_dir / "jobs.sqlite3",
            collaboration_db=data_dir / "collaboration.sqlite3",
        )
        _log_sidecar(f"container built in {time.perf_counter() - imported:.2f}s")
        fastapi_app = create_app(container=container, require_admin_token=admin_required)
        _log_sidecar(
            f"app wired in {time.perf_counter() - t0:.2f}s; starting uvicorn on {args.host}:{args.port}"
        )
        # Warm up bundled CUDA/cuDNN archive asynchronously after FastAPI is ready so
        # port binding never stalls behind gigabyte-scale LZMA extraction.
        start_cuda_runtime_background_warmup()

        config = uvicorn.Config(
            fastapi_app,
            host=args.host,
            port=args.port,
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(config)
        server.run()
        return 0
    except KeyboardInterrupt:
        return 0
    except SystemExit:
        raise
    except BaseException as exc:
        _log_sidecar(f"fatal startup error: {type(exc).__name__}: {exc}")
        _log_sidecar(traceback.format_exc().rstrip())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
