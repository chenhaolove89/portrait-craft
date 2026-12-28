"""Exercise the same model selection, processing and cache as the offline editor on local test images."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from portrait_craft.ai_runtime.apple_metrics import compare_output
from portrait_craft.ai_runtime.coreml import COREML, CPU, is_apple_silicon
from portrait_craft.ai_runtime.hardware import GPUDeviceInfo, HardwareProfiler
from portrait_craft.ai_runtime.manager import ModelManager, RuntimeConfig, default_models_root
from portrait_craft.ai_runtime.mlx_provider import MLX, AppleSession, apple_providers
from portrait_craft.ai_runtime.pool import default_onnx_session_factory
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.metal_lut import memory_info, task_gpu_counter
from portrait_craft.retouch.face import AnalyzedFace

SLOTS = (
    "face_detector",
    "demographics",
    "face_parsing",
    "face_embed",
    "body_pose",
    "human_parsing",
    "scene_parsing",
    "interactive_seg",
    "culling_iq",
    "relight",
    "inpaint",
    "face_restore",
    "restore",
    "depth",
    "matte",
)


class ObservedSession:
    def __init__(self, path: Path, providers, events: list[dict]) -> None:
        self.inner = (
            AppleSession(path, profile=True)
            if providers and providers[0] == MLX
            else default_onnx_session_factory(path, providers)
        )
        self.name = path.name
        self.events = events

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def run(self, outputs, feeds):
        before = task_gpu_counter()
        t0 = time.perf_counter()
        result = self.inner.run(outputs, feeds)
        elapsed = (time.perf_counter() - t0) * 1000
        after = task_gpu_counter()
        self.events.append(
            {
                "graph": self.name,
                "provider": self.inner.get_providers()[0],
                "first_kernel_calls": getattr(self.inner, "kernel_calls", None),
                "elapsed_ms": round(elapsed, 2),
                "gpu_delta": after - before
                if after is not None and before is not None
                else None,
                "shapes": [list(t.shape) for t in feeds.values()],
            }
        )
        return result


def exercise(suite: HeavyAIVisionSuite, image: np.ndarray, slot: str) -> np.ndarray:
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[130:165, 120:177] = 255
    bounds = (0, 0, w, h)
    face = AnalyzedFace(
        landmarks=np.empty((0, 2), np.float32), skin_mask=mask, bounds=bounds
    )
    crop = cv2.resize(image, (512, 512))
    def demographics() -> np.ndarray:
        prediction = suite.predict_face_demographics(crop)
        return np.asarray([prediction.age_years, prediction.female_prob, prediction.confidence])

    actions = {
        "face_detector": lambda: np.asarray([len(suite.detect_faces(image))]),
        "face_parsing": lambda: suite.predict_face_parsing_for_crop(crop).skin,
        "face_restore": lambda: suite.restore_face_crop(crop)[0],
        "face_embed": lambda: suite.embed_face(image, face)[0],
        "body_pose": lambda: suite.refine_body_pose_rtmpose(
            image, bounds, np.zeros((33, 3), np.float32)
        ),
        "demographics": demographics,
        "human_parsing": lambda: suite.predict_human_parsing(image).person,
        "scene_parsing": lambda: suite.predict_scene_parsing(image).sky,
        "interactive_seg": lambda: (
            suite.predict_interactive_mask(
                image,
                points=[(w / 2, h / 2), (5, 5)],
                labels=[1, 0],
            ).mask
        ),
        "culling_iq": lambda: suite.predict_culling_embedding(image).embedding,
        "matte": lambda: suite.predict_matte(image)[0],
        "depth": lambda: suite.predict_depth(image)[0],
        "relight": lambda: suite.predict_surface_normals(image)[0],
        "inpaint": lambda: suite.inpaint_roi(
            image, mask, engine_mode="ai", local_only=True
        )[0],
        "restore": lambda: suite.restore_image_tiled(
            image.astype(np.float32) / 255,
            local_onnx_only=True,
        )[0],
    }
    result = actions[slot]()
    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError("Empty or non-finite result")
    if slot in {"depth", "matte", "human_parsing", "scene_parsing", "interactive_seg"} and (
        result.shape != (h, w) or result.min() < -1e-4 or result.max() > 1.0001
    ):
        raise ValueError("Mask size or range mismatch")
    if slot in {"relight", "inpaint", "restore"} and result.shape != image.shape:
        raise ValueError("Image size mismatch")
    if slot in {"face_embed", "culling_iq"} and abs(np.linalg.norm(result) - 1) > 0.01:
        raise ValueError("Invalid embedding")
    return result


def synthetic(index: int) -> np.ndarray:
    y, x = np.mgrid[:353, :291]
    rng = np.random.default_rng(98 + index)
    rgb = np.stack((x * 0.65 + 30, 120 + 60 * np.sin(y / 48), (x + y) / 3), axis=-1)
    return np.clip(rgb + rng.normal(0, 8, rgb.shape), 0, 255).astype(np.uint8)


def sample_image(index: int, edge: int) -> np.ndarray:
    """Read only the repository's sample. Change the exposure slightly to avoid map cache hits."""
    if getattr(sys, "frozen", False):
        source = Path(__file__).with_name("sample-portrait.jpg")
    else:
        source = Path(__file__).resolve().parents[4] / "apps/mobile/public/assets/sample-portrait.jpg"
    rgb = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError("Missing or invalid built-in portrait sample")
    h, w = rgb.shape[:2]
    scale = edge / max(h, w)
    target = (round(w * scale), round(h * scale))
    image = cv2.resize(rgb, target, interpolation=cv2.INTER_CUBIC if scale >= 1 else cv2.INTER_AREA)
    if index:
        image = cv2.convertScaleAbs(image, alpha=1.0 - index * 0.005)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    results = report["results"]
    seen = {item["slot"] for item in results if not item.get("error")}
    graphs = {
        call["graph"] for item in results for call in item["calls"]
        if call["provider"] == MLX and (call.get("first_kernel_calls") or {}).get(MLX)
    }
    peak = max((item["memory_mb"][2] for item in results if item["memory_mb"]), default=0)
    failures = []
    if report["cpu_only"]:
        failures.append("cpu_reference")
    if "virtual" in report["chip"].lower() or not report["chip"].startswith("Apple M"):
        failures.append("physical_m_series_unconfirmed")
    if report["ram_mb"] < (16384 if report["tier"] == "pro" else 32768):
        failures.append("below_target_memory")
    if report["cycles"] < 2 or report["fixture"] != "portrait":
        failures.append("two_portrait_cycles_required")
    counts = {slot: {item["cycle"] for item in results if item["slot"] == slot} for slot in SLOTS}
    if seen != set(SLOTS) or any(cycles != set(range(1, report["cycles"] + 1)) for cycles in counts.values()):
        failures.append("incomplete_slot_coverage")
    if not peak or not report.get("after_unload_mb"):
        failures.append("missing_memory_measurement")
    if not graphs:
        failures.append("no_mlx_execution")
    if any(
        item.get("expected") == MLX and (not item["calls"] or any(
            c["provider"] != MLX or not (c.get("first_kernel_calls") or {}).get(MLX) for c in item["calls"]
        ))
        for item in results
    ):
        failures.append("unexpected_cpu_execution")
    if not report.get("compare_cpu") or any(
        item.get("cycle") == 1 and item.get("expected") != CPU and not item.get("comparison", {}).get("passed")
        for item in results
    ):
        failures.append("missing_cpu_parity")
    if report["errors"] or any(item["oom"] or item["last_fallback"] for item in results):
        failures.append("inference_error_or_fallback")
    return {
        "slots_passed": len(seen),
        "mlx_graphs": sorted(graphs),
        "peak_footprint_mb": peak,
        "device_check_passed": not failures,
        "limitations": failures,
    }


def _write_report(path: Path, data: dict[str, Any]) -> None:
    # Replace a complete file only. A crash leaves the previous progress readable.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as temp:
        temp.write(json.dumps(data, allow_nan=False, indent=2) + "\n")
    Path(temp.name).replace(path)


def _redact(detail: str, locations: tuple[Path, ...]) -> str:
    for location in locations:
        detail = detail.replace(str(location), "[local]")
    return detail[-350:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=["pro", "ultra"], default="pro")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--slot", action="append", choices=SLOTS)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--models-dir", type=Path, default=default_models_root())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-mlx", action="store_true")
    parser.add_argument("--portrait", action="store_true", help="Use the built-in portrait sample")
    parser.add_argument("--edge", type=int, default=768, help="Long edge of the sample, 512 to 6000 px")
    parser.add_argument("--compare-cpu", action="store_true", help="Compare each accelerated tool's first result to CPU")
    parser.add_argument("--device-check", action="store_true", help="Require the complete on-device diagnostic")
    args = parser.parse_args(argv)
    if args.device_check:
        if args.slot or args.cpu_only or args.cycles < 2 or args.require_mlx:
            parser.error("Device check uses all slots and the automatic providers for at least two cycles")
        args.portrait = True
        args.compare_cpu = True
    if args.compare_cpu and args.cpu_only:
        parser.error("Comparison needs an accelerated run")
    if not 512 <= args.edge <= 6000:
        parser.error("Expected a portrait edge of 512 to 6000 px")
    if args.require_mlx and args.cpu_only:
        parser.error("Choose either CPU-only or MLX diagnostics")
    if not args.models_dir.expanduser().is_dir():
        parser.error("Install the requested AI models in Model Center first")
    if not args.output.name.endswith(".json"):
        parser.error("Choose a JSON report path")
    if not is_apple_silicon() and not args.cpu_only:
        parser.error("Apple Silicon required for GPU tests")
    if not 1 <= args.cycles <= 20:
        parser.error("Expected 1 to 20 cycles")
    profiler = HardwareProfiler()
    if args.cpu_only:
        profiler = HardwareProfiler(
            gpu_probe=lambda *_: GPUDeviceInfo(vendor="cpu", backend="cpu"),
            ort_probe=lambda: (True, None, [CPU]),
        )
    slots = tuple(dict.fromkeys(args.slot or SLOTS))
    report: dict[str, Any] = {
        "platform": platform.platform(),
        "tier": args.tier,
        "fixture": "portrait" if args.portrait else "synthetic",
        "sample_edge": args.edge if args.portrait else None,
        "complete": False,
        "compare_cpu": args.compare_cpu,
        "cpu_only": args.cpu_only,
        "cycles": args.cycles,
        "results": [],
        "errors": [],
    }
    output = args.output.expanduser().resolve()
    if output.is_relative_to(args.models_dir.expanduser().resolve()):
        parser.error("Choose a report location outside your models directory")

    class DiagnosticManager(ModelManager):
        _write_receipts = False

        def _load_config(self) -> RuntimeConfig:
            # Preserve the installed license policy, never change saved tier/slot choices.
            return RuntimeConfig(
                commercial_only=super()._load_config().commercial_only, tier_override=args.tier,
                execution_mode="serial",
            )

    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="pc-check-") as cache:
        manager = DiagnosticManager(
            models_dir=args.models_dir.expanduser(), cache_dir=Path(cache), profiler=profiler,
        )
        snap = manager.snapshot
        locations = (manager.models_dir, Path(cache), Path.home(), Path(tempfile.gettempdir()))
        events: list[dict] = []
        manager.pool._session_factory = lambda p, eps: ObservedSession(p, eps, events)
        report.update(
            chip=snap.gpu.name,
            ram_mb=snap.ram_total_mb,
            budget_mb=manager.pool.vram_budget_mb,
        )
        suite = HeavyAIVisionSuite(manager)
        targets = manager.recommended_models_for_tier()
        baseline = None
        if args.compare_cpu:
            # Match Apple tile sizing, preprocessing, recipe and license policy. Only the
            # session factory differs, even for auxiliary graphs. Never overlap two pools.
            baseline = DiagnosticManager(
                models_dir=manager.models_dir, cache_dir=Path(cache) / "cpu", profiler=profiler,
            )
            baseline.pool._session_factory = lambda p, eps: default_onnx_session_factory(p, [CPU])
        _write_report(output, report)
        for slot in slots:
            expected = targets[slot]
            spec = manager.catalog.get(expected) if expected else None
            if not spec or spec.runtime != "onnx" or not manager.verify_model(spec.id)["verified"]:
                report["errors"].append(f"{slot}: missing or unverified {expected}")
                continue
            graphs = {f.filename for f in [spec, *spec.auxiliary_files]}
            route = CPU if args.cpu_only else apple_providers(spec.id, (COREML, CPU))[0]
            for i in range(args.cycles):
                image = sample_image(i, args.edge) if args.portrait else synthetic(i)
                original = hashlib.sha256(image).digest()
                events.clear()
                record = {"slot": slot, "model": expected, "cycle": i + 1, "expected": route}
                start = time.perf_counter()
                reference = None
                try:
                    if i == 0 and baseline is not None and route != CPU:
                        manager.pool.unload_all()
                        try:
                            reference = exercise(HeavyAIVisionSuite(baseline), image.copy(), slot)
                            if baseline.pool.status().last_fallback_reason:
                                raise ValueError("CPU baseline fell back to another model")
                        finally:
                            baseline.pool.unload_all()
                        record["cpu_ms"] = round((time.perf_counter() - start) * 1000, 2)
                        start = time.perf_counter()
                    value = exercise(suite, image, slot)
                    if original != hashlib.sha256(image).digest():
                        raise ValueError("Input modified")
                    if graphs != {e["graph"] for e in events}:
                        raise ValueError("Missing graph execution or alternate model used")
                    if (args.require_mlx or route == MLX) and any(
                        e["provider"] != MLX or not (e["first_kernel_calls"] or {}).get(MLX) for e in events
                    ):
                        raise ValueError("MLX kernel execution missing or CPU fallback occurred")
                    if manager.pool.status().oom_events:
                        raise ValueError("Memory exhaustion occurred during this run")
                    if route == CPU and any(e["provider"] != CPU for e in events):
                        raise ValueError("A CPU reference was requested")
                    if slot == "relight" and not np.allclose(np.linalg.norm(value, axis=2), 1.0, atol=0.01):
                        raise ValueError("Invalid surface normals")
                    if args.portrait and slot in {"matte", "depth"} and np.ptp(value) < 0.1:
                        raise ValueError("Unexpectedly flat portrait prediction")
                    record.update(shape=list(value.shape), mean=float(value.mean()))
                    if reference is not None:
                        metrics = compare_output(slot, value, reference)
                        record["comparison"] = metrics
                        if not metrics["passed"]:
                            raise ValueError("Editor result outside CPU tolerance")
                except Exception as exc:  # noqa: BLE001 - independent checks must continue
                    record["error"] = f"{type(exc).__name__}: {_redact(str(exc), locations)}"
                    report["errors"].append(f"{slot}: {record['error']}")
                stats = manager.pool.status()
                record.update(
                    total_ms=round(1000 * (time.perf_counter() - start), 2),
                    calls=list(events),
                    memory_mb=memory_info(),
                    pool_size=stats.loaded_count,
                    oom=stats.oom_events,
                    last_fallback=_redact(stats.last_fallback_reason, locations) if stats.last_fallback_reason else None,
                )
                report["results"].append(record)
                print(
                    slot,
                    i + 1,
                    record["total_ms"],
                    record.get("error", "ok"),
                    flush=True,
                )
                _write_report(output, report)
        manager.pool.unload_all()
        report["after_unload_mb"] = memory_info()
    report["complete"] = True
    report["summary"] = summarize(report)
    _write_report(output, report)
    print(json.dumps(report["summary"], indent=2))
    return int(bool(report["errors"]) or (args.device_check and not report["summary"]["device_check_passed"]))


if __name__ == "__main__":
    sys.exit(main())
