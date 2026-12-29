"""Exercise the same model selection, processing and cache as the offline editor on local test images."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from portrait_craft.ai_runtime.apple_benchmark import build_identity
from portrait_craft.ai_runtime.apple_metrics import compare_output, denoise_quality
from portrait_craft.ai_runtime.coreml import COREML, CPU, is_apple_silicon
from portrait_craft.ai_runtime.hardware import GPUDeviceInfo, HardwareProfiler
from portrait_craft.ai_runtime.manager import ModelManager, RuntimeConfig, default_models_root
from portrait_craft.ai_runtime.mlx_provider import (
    _DENOISE_DIMS,
    MLX,
    AppleSession,
    apple_providers,
    denoiser_precision,
)
from portrait_craft.ai_runtime.pool import default_onnx_session_factory
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.metal_lut import device_info, memory_info, task_gpu_counter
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
    "restore",
    "depth",
    "matte",
)
PHOTO_SLOTS = ("depth", "matte", "restore")
# CodeFormer is available for an explicit lab test, outside the editor download pack.
AVAILABLE_CHECKS = (*SLOTS, "face_restore")
# YuNet is fast on the CPU. SCHP INT8 stays there for numerical parity.
CPU_ALLOWED = frozenset({"face_detector", "human_parsing"})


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
                "tile_precision": getattr(self.inner, "tile_precision", None) if self.name in _DENOISE_DIMS else None,
                "precision_fallback": getattr(self.inner, "precision_fallback", None),
                "elapsed_ms": round(elapsed, 2),
                "gpu_delta": after - before
                if after is not None and before is not None
                else None,
                "shapes": [list(t.shape) for t in feeds.values()],
            }
        )
        if len(self.events) % 24 == 0:
            print(f"{self.name}  {len(self.events)} calls ...", flush=True)
        return result


def _mask_stack(shape: tuple[int, int], *arrays: np.ndarray) -> np.ndarray:
    # Keep each plane separate. In the bundled portrait the sky plane is almost empty.
    for plane in arrays:
        if plane.shape != shape or not np.isfinite(plane).all() or plane.min() < -1e-4 or plane.max() > 1.0001:
            raise ValueError("Invalid semantic mask")
    return np.stack(arrays)


def exercise(
    suite: HeavyAIVisionSuite, image: np.ndarray, slot: str, *, portrait: bool = False,
) -> np.ndarray:
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[130:165, 120:177] = 255
    bounds = (0, 0, w, h)
    # The fixture's face lies near (0.46 w, 0.36 h). Use the same square crop on CPU
    # and GPU without involving an extra model or relying on a cached detection.
    face_bounds = (w // 8, h // 10, w * 19 // 24, h * 6 // 10) if portrait else bounds
    x0, y0, x1, y1 = face_bounds
    face = AnalyzedFace(
        landmarks=np.empty((0, 2), np.float32), skin_mask=mask, bounds=face_bounds,
    )
    crop = cv2.resize(image[y0:y1, x0:x1], (512, 512))

    def face_detector() -> np.ndarray:
        detections = suite.detect_faces(image)
        if detections is None:
            raise ValueError("Face detector unavailable")
        if not detections:
            if portrait:
                raise ValueError("No face detected in portrait")
            return np.zeros(5, np.float32)
        best = max(detections, key=lambda item: item.score)
        left, top, right, bottom = best.bounds
        if portrait and not (left < 0.46 * w < right and top < 0.36 * h < bottom and best.score >= 0.5):
            raise ValueError("Unexpected portrait detection")
        return np.asarray([len(detections), *best.bounds], dtype=np.float32)

    def face_parsing() -> np.ndarray:
        maps = suite.predict_face_parsing_for_crop(crop)
        return _mask_stack(crop.shape[:2], maps.skin, maps.hair, maps.lips_and_brows)

    def human_parsing() -> np.ndarray:
        maps = suite.predict_human_parsing(image)
        return _mask_stack((h, w), maps.person, maps.hair, maps.clothing, maps.face_neck_skin)

    def scene_parsing() -> np.ndarray:
        maps = suite.predict_scene_parsing(image)
        return _mask_stack((h, w), maps.person, maps.sky, maps.building_structure, maps.vegetation)

    def demographics() -> np.ndarray:
        prediction = suite.predict_face_demographics(crop)
        return np.asarray([prediction.age_years, prediction.female_prob, prediction.confidence])

    actions = {
        "face_detector": face_detector,
        "face_parsing": face_parsing,
        "face_restore": lambda: suite.restore_face_crop(crop)[0],
        "face_embed": lambda: suite.embed_face(image, face)[0],
        "body_pose": lambda: suite.refine_body_pose_rtmpose(
            image, bounds, np.zeros((33, 3), np.float32)
        ),
        "demographics": demographics,
        "human_parsing": human_parsing,
        "scene_parsing": scene_parsing,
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
    if result is None or result.size == 0 or not np.isfinite(result).all():
        raise ValueError("Empty or non-finite result")
    if portrait and slot in {"face_parsing", "human_parsing", "scene_parsing"} and result[0].max() < 0.5:
        raise ValueError("No person or face mask on the portrait")
    if slot in {"depth", "matte", "interactive_seg"} and (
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


def sample_image(index: int, edge: int, *, noise_sigma: int = 0) -> np.ndarray:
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
    if noise_sigma:
        # Use repeatable sensor-like noise to exercise restoration. The reference
        # and accelerated runs receive the same decoded pixels.
        rng = np.random.default_rng(875 + index)
        noise = rng.standard_normal(image.shape, dtype=np.float32)
        image = np.clip(np.rint(image + noise * noise_sigma), 0, 255).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def photo_sample() -> np.ndarray:
    """The same repository image enlarged and cropped, never a user's original."""
    image = sample_image(0, 6000)
    if image.shape[:2] != (6000, 4500):
        raise ValueError("Unexpected portrait aspect ratio")
    return image[:, 250:4250].copy()


def _save_sample(folder: Path, slot: str, image: np.ndarray, result: np.ndarray) -> None:
    """Export only the packaged portrait and its first-cycle outputs for visual inspection."""
    if slot not in PHOTO_SLOTS:
        return
    folder.mkdir(parents=True, exist_ok=True)

    def save(name: str, array: np.ndarray) -> None:
        pixels = cv2.cvtColor(array, cv2.COLOR_RGB2BGR) if array.ndim == 3 else array
        ok, stream = cv2.imencode(".png", pixels)
        if not ok:
            raise ValueError("Sample PNG encoding failed")
        with (folder / f"{name}.png").open("xb") as handle:
            handle.write(stream)

    def as_u8(array: np.ndarray) -> np.ndarray:
        return np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)

    if slot == "restore":
        save("restore-input", image)
        save("restore-output", as_u8(result))
    elif slot == "matte":
        save("portrait", image)
        save("alpha", as_u8(result))
        alpha = result[..., None]
        foreground = image.astype(np.float32) / 255
        background = np.array([0.76, 0.82, 0.88], dtype=np.float32)
        save("cutout", as_u8(alpha * foreground + (1 - alpha) * background))
    elif slot == "depth":
        save("depth", as_u8(result))


def _photo_restore_error(image: np.ndarray, restored: np.ndarray) -> tuple[float, float]:
    """Reject a damaged region even if the rest of the enlarged clean portrait looks fine."""
    # Keep the comparison to one strip. On a 24 MP image a second full-size RGB
    # float buffer alone would artificially inflate the memory peak by 275 MiB.
    worst = channel = 0.0
    for y in range(0, image.shape[0], 128):
        # Include the neighboring seven rows so a 15 px color defect straddling
        # two strips cannot hide within a much larger RGB patch average.
        start = max(0, y - 7)
        region = slice(start, y + 128 + 7)
        delta = image[region].astype(np.float32)
        delta /= 255.0
        delta -= restored[region]
        np.abs(delta, out=delta)
        center = slice(y - start, y - start + 128)
        channel = max(channel, float(cv2.blur(delta, (15, 15))[center].max()))
        for x in range(0, image.shape[1], 128):
            worst = max(worst, float(delta[center, x:x + 128].mean()))
    return worst, channel


def _photo_result(
    suite: HeavyAIVisionSuite, image: np.ndarray, slot: str, events: list[dict], filename: str,
) -> dict[str, Any]:
    """Check full resolution and a subsequent cache hit without keeping two large outputs."""
    events.clear()
    original = hashlib.sha256(image).digest()
    started = time.perf_counter()
    value = exercise(suite, image, slot, portrait=True)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    shape = image.shape if slot == "restore" else image.shape[:2]
    if value.shape != shape or value.min() < -1e-4 or value.max() > 1.0001 or np.ptp(value) < 0.1:
        raise ValueError("Invalid full-resolution output")
    if not events or any(
        event["graph"] != filename or event["provider"] != MLX
        or not (event.get("first_kernel_calls") or {}).get(MLX)
        for event in events
    ):
        raise ValueError("Wrong full-resolution model or missing MLX kernel")
    calls = len(events)
    if slot == "restore" and calls < 2:
        raise ValueError("Large photo did not exercise tiled restoration")
    result = {
        "slot": slot, "graph": filename, "provider": MLX, "calls": calls,
        "shape": list(shape), "input_shapes": events[0]["shapes"],
        "first_kernel_calls": events[0]["first_kernel_calls"], "total_ms": elapsed_ms,
    }
    if slot == "restore":
        tile_shape, = result["input_shapes"]
        precision = denoiser_precision(filename, tuple(tile_shape))
        if any(
            event["shapes"] != [tile_shape] or event.get("tile_precision") != precision or event.get("precision_fallback")
            for event in events
        ):
            raise ValueError("Unexpected denoiser input or precision fallback")
        result["tile_precision"] = precision
        patch, channel = _photo_restore_error(image, value)
        result.update(worst_patch_mae=patch, worst_channel_mae_15px=channel)
        if patch > 0.04 or channel > 0.06:
            raise ValueError(f"Excessive local change on the clean portrait (RGB {patch:.6f}, channel {channel:.6f})")
    checksum = hashlib.sha256(np.ascontiguousarray(value)).digest()
    del value
    events.clear()
    started = time.perf_counter()
    cached = exercise(suite, image, slot, portrait=True)
    result["cache_ms"] = round((time.perf_counter() - started) * 1000, 2)
    if (
        events or cached.shape != shape or hashlib.sha256(np.ascontiguousarray(cached)).digest() != checksum
        or hashlib.sha256(image).digest() != original
    ):
        raise ValueError("Input changed, cache recomputed or cached result changed")
    stats = suite.manager.pool.status()
    if stats.last_fallback_reason or stats.oom_events:
        raise ValueError("Full-resolution check encountered memory pressure or fallback")
    result.update(cache_equal=True, memory_mb=memory_info())
    return result


def _photo_passed(rows: list[dict]) -> bool:
    return [r["slot"] for r in rows] == list(PHOTO_SLOTS) and all(
        r.get("provider") == MLX and (r.get("first_kernel_calls") or {}).get(MLX)
        and r.get("memory_mb") and r.get("cache_equal")
        and r["shape"] == ([6000, 4000, 3] if r["slot"] == "restore" else [6000, 4000])
        and r["calls"] >= (2 if r["slot"] == "restore" else 1)
        and (r["slot"] != "restore" or (
            0 <= r.get("worst_patch_mae", -1) <= 0.04 and 0 <= r.get("worst_channel_mae_15px", -1) <= 0.06
        ))
        for r in rows
    )


def _required_ram(tier: str) -> int:
    return {"pro": 16384, "pro_max": 24576, "ultra": 32768}[tier]


class _TargetTileSuite(HeavyAIVisionSuite):
    """Change the requested tile only. Keep the real device, memory budget and retry behavior."""

    def __init__(self, manager: ModelManager, tier: str) -> None:
        super().__init__(manager)
        self.edge = self._target_edge(tier)

    @staticmethod
    def _target_edge(tier: str) -> int:
        return {"pro": 384, "pro_max": 512, "ultra": 512}[tier]

    def _apple_restore_limit(self, ram_mb: int) -> int:
        return self.edge


def _check_target_tiles(tier: str, calls: list[dict]) -> None:
    edge = _TargetTileSuite._target_edge(tier)
    filename, precision = (
        ("scunet_psnr.onnx", "fp16") if tier == "pro" else ("nafnet_sidd_width64.onnx", "block")
    )
    # For the 576 x 768 portrait, SCUNet covers 2 x 3 overlapping regions
    # and SIDD covers 2 x 2. Its dark-region retry may add calls.
    if len(calls) < (6 if tier == "pro" else 4) or any(
        c.get("graph") != filename or c.get("provider") != MLX or c.get("shapes") != [[1, 3, edge, edge]]
        or c.get("tile_precision") != precision or c.get("precision_fallback")
        or not (c.get("first_kernel_calls") or {}).get(MLX) for c in calls
    ):
        raise ValueError("Target tile was missing, resized or used a different route or precision")


def _check_target_photo(tier: str, result: dict) -> None:
    """Independent counts for the full 4000 x 6000 workload, including dark-tile retries."""
    edge = _TargetTileSuite._target_edge(tier)
    graph, precision, tiles = (
        ("scunet_psnr.onnx", "fp16", 204) if tier == "pro" else ("nafnet_sidd_width64.onnx", "block", 117)
    )
    memory = result.get("memory_mb")
    kernels = result.get("first_kernel_calls")
    metrics = ("total_ms", "cache_ms", "worst_patch_mae", "worst_channel_mae_15px")
    if not (
        result.get("slot") == "restore" and result.get("graph") == graph and result.get("shape") == [6000, 4000, 3]
        and result.get("input_shapes") == [[1, 3, edge, edge]] and result.get("tile_precision") == precision
        and type(result.get("calls")) is int and tiles <= result["calls"] <= tiles * (1 if tier == "pro" else 2)
        and result.get("provider") == MLX and kernels == {MLX: 1} and type(kernels[MLX]) is int
        and not result.get("precision_fallback") and result.get("cache_equal") is True
        and isinstance(memory, (list, tuple)) and len(memory) == 3
        and all(type(n) is int and n >= 0 for n in memory) and memory[2] >= memory[1] > 0
        and all(type(result.get(k)) in (int, float) and math.isfinite(result[k]) for k in metrics)
        and result["total_ms"] > 0 and result["cache_ms"] > 0
        and 0 <= result["worst_patch_mae"] <= 0.04 and 0 <= result["worst_channel_mae_15px"] <= 0.06
    ):
        raise ValueError("Unexpected 24 MP MLX target tile result")


def _hardware_model() -> str | None:
    if not is_apple_silicon():
        return None
    try:
        model = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.model"], text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return model or None


def _same_inputs(reference: list[dict], measured: list[dict]) -> bool:
    return bool(reference) and [(e["graph"], e["shapes"]) for e in reference] == [
        (e["graph"], e["shapes"]) for e in measured
    ] and all(e["provider"] == CPU for e in reference)


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    results = report["results"]
    cycles = set(range(1, report["cycles"] + 1))
    seen = {
        slot for slot in SLOTS if {
            item["cycle"] for item in results if item["slot"] == slot and not item.get("error")
        } == cycles
    }
    graphs = {
        call["graph"] for item in results for call in item["calls"]
        if call["provider"] == MLX and (call.get("first_kernel_calls") or {}).get(MLX)
    }
    photo_rows = report.get("photo_24mp", [])
    readings = [item["memory_mb"] for item in [*results, *photo_rows]]
    if target := report.get("target_restore_24mp"):
        readings.append(target.get("memory_mb"))
    readings.append(report.get("after_unload_mb"))
    peak = max((row[2] for row in readings if row), default=0)
    failures = []
    if report.get("target_tile_edge") is not None or "target_restore_24mp" in report:
        failures.append("target_tile_experiment")
    if report["cpu_only"]:
        failures.append("cpu_reference")
    build = report.get("build") or {}
    if (
        not report.get("packaged") or not build.get("version")
        or not re.fullmatch("[0-9a-f]{40}", build.get("revision") or "")
        or not re.fullmatch("[0-9a-f]{64}", build.get("engine_sha256") or "")
    ):
        failures.append("unidentified_package")
    if report.get("backend_mode") != "auto":
        failures.append("nondefault_backend")
    os_version = re.match(r"macOS-(\d+)\.(\d+)(?:\.\d+)?-arm64(?:-|$)", report.get("platform", ""))
    if not os_version or tuple(map(int, os_version.groups())) < (14, 5):
        failures.append("unsupported_macos_or_architecture")
    hardware = report.get("hardware_model") or ""
    if (
        "virtual" in (report["chip"] + hardware).lower()
        or not report["chip"].startswith("Apple M") or not hardware.startswith(("Mac", "iMac"))
    ):
        failures.append("physical_m_series_unconfirmed")
    if not any(
        i["slot"] == "restore" and i["cycle"] == 1 and i.get("noise_sigma") == 28
        and i.get("quality", {}).get("passed") and i["quality"].get("gain_db", 0) >= 3.0 for i in results
    ):
        failures.append("missing_denoise_improvement")
    if not _photo_passed(photo_rows):
        failures.append("missing_large_photo_check")
    if report["ram_mb"] < _required_ram(report["tier"]):
        failures.append("below_target_memory")
    if report["cycles"] < 2 or report["fixture"] != "portrait":
        failures.append("two_portrait_cycles_required")
    if not report.get("complete") or seen != set(SLOTS) or len(results) != len(SLOTS) * len(cycles):
        failures.append("incomplete_slot_coverage")
    if not peak or not report.get("after_unload_mb") or any(not i["memory_mb"] for i in results):
        failures.append("missing_memory_measurement")
    if not graphs:
        failures.append("no_mlx_execution")
    if any(i.get("expected") != MLX and i["slot"] not in CPU_ALLOWED for i in results):
        failures.append("heavy_model_not_accelerated")
    if not report.get("metal_device"):
        failures.append("missing_metal_device")
    if peak > report["ram_mb"] * 0.65:
        failures.append("insufficient_memory_headroom")
    if any(
        item.get("expected") == MLX and (not item["calls"] or any(
            c["provider"] != MLX or not (c.get("first_kernel_calls") or {}).get(MLX) for c in item["calls"]
        ))
        for item in results
    ):
        failures.append("unexpected_cpu_execution")
    if any(c.get("precision_fallback") for item in results for c in item["calls"]):
        failures.append("unexpected_precision_fallback")
    if not report.get("compare_cpu") or any(
        item.get("cycle") == 1 and item.get("expected") != CPU and (
            not item.get("comparison", {}).get("passed")
            or not _same_inputs(item.get("cpu_calls", []), item["calls"])
        )
        for item in results
    ):
        failures.append("missing_cpu_parity")
    if report["errors"] or any(item["oom"] or item["last_fallback"] for item in results):
        failures.append("inference_error_or_fallback")
    return {
        "slots_passed": len(seen),
        "mlx_graphs": sorted(graphs),
        "cpu_slots": sorted({item["slot"] for item in results if item["expected"] == CPU}),
        "mlx_slots": sorted({
            slot for slot in seen if all(
                i["expected"] == MLX and i["calls"] and all(
                    c["provider"] == MLX and (c.get("first_kernel_calls") or {}).get(MLX)
                    for c in i["calls"]
                ) for i in results if i["slot"] == slot
            )
        }),
        "peak_footprint_mb": peak,
        "photo_24mp_passed": _photo_passed(photo_rows),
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
    detail = re.sub(r"https?://[^\s'\"]+", "[url]", detail)
    return detail[-350:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=["pro", "pro_max", "ultra"], default="pro")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--slot", action="append", choices=AVAILABLE_CHECKS)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--models-dir", type=Path, default=default_models_root())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-mlx", action="store_true")
    parser.add_argument("--portrait", action="store_true", help="Use the built-in portrait sample")
    parser.add_argument("--edge", type=int, default=768, help="Long edge of the sample, 512 to 6000 px")
    parser.add_argument("--compare-cpu", action="store_true", help="Compare each accelerated tool's first result to CPU")
    parser.add_argument("--noise-sigma", type=int, default=0, help="Add reproducible noise to the built-in sample")
    parser.add_argument("--denoise-control", action="store_true", help="Add noise only to the first restore test")
    parser.add_argument("--save-samples", action="store_true", help="Save visual results for the packaged portrait")
    parser.add_argument("--large-photo", action="store_true", help="Include the 24 MP workload on a lab Mac")
    parser.add_argument("--device-check", action="store_true", help="Require the complete on-device diagnostic")
    parser.add_argument("--target-tiles", action="store_true",
                        help="Lab only: test target tiles on a small portrait and a 24 MP photo without changing hardware readings")
    args = parser.parse_args(argv)
    if args.target_tiles:
        if (args.device_check or args.cpu_only or args.large_photo or args.slot or args.save_samples
                or args.cycles < 2 or args.noise_sigma or args.edge != 768):
            parser.error("Use --target-tiles separately with the standard portrait and at least two cycles")
        args.slot = ["restore"]
        args.portrait = args.compare_cpu = args.denoise_control = args.require_mlx = True
    if args.device_check:
        if args.slot or args.cpu_only or args.cycles < 2 or args.require_mlx or args.noise_sigma:
            parser.error("Device check uses all slots and the automatic providers for at least two cycles")
        if os.environ.get("PORTRAIT_CRAFT_APPLE_BACKEND", "auto").lower() != "auto":
            parser.error("Device check requires the default Apple backend")
        args.portrait = True
        args.compare_cpu = True
        args.denoise_control = True
    if args.large_photo and (args.cpu_only or args.device_check or args.slot or not args.portrait):
        parser.error("Use --large-photo with the complete --portrait pack on an Apple lab host")
    if args.save_samples and (not args.portrait or args.noise_sigma or args.edge > 1536):
        parser.error("Use --save-samples with the built-in portrait up to 1536 px and no global noise")
    if args.denoise_control and (args.noise_sigma or not args.portrait):
        parser.error("Use --denoise-control with --portrait and without --noise-sigma")
    if not 0 <= args.noise_sigma <= 64 or (args.noise_sigma and not args.portrait):
        parser.error("Use --portrait and --noise-sigma from 0 to 64")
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
        "build": build_identity(),
        "hardware_model": _hardware_model(),
        "metal_device": device_info(),
        "packaged": bool(getattr(sys, "frozen", False)),
        "backend_mode": os.environ.get("PORTRAIT_CRAFT_APPLE_BACKEND", "auto").lower(),
        "tier": args.tier,
        "fixture": "portrait" if args.portrait else "synthetic",
        "sample_edge": args.edge if args.portrait else None,
        "noise_sigma": args.noise_sigma,
        "complete": False,
        "compare_cpu": args.compare_cpu,
        "cpu_only": args.cpu_only,
        "cycles": args.cycles,
        "results": [],
        "errors": [],
    }
    if args.target_tiles:
        report["target_tile_edge"] = _TargetTileSuite._target_edge(args.tier)
    output = args.output.expanduser().resolve()
    if output.is_relative_to(args.models_dir.expanduser().resolve()):
        parser.error("Choose a report location outside your models directory")

    samples = output.with_name(output.stem + "-samples")
    if args.save_samples and samples.exists():
        parser.error("Choose a new output name to avoid replacing an existing sample directory")

    class DiagnosticManager(ModelManager):
        _write_receipts = False

        def _load_config(self) -> RuntimeConfig:
            # Preserve the installed license policy, never change saved tier/slot choices.
            return RuntimeConfig(
                commercial_only=super()._load_config().commercial_only, tier_override=args.tier,
                execution_mode="serial",
            )

    def make_suite(instance: ModelManager) -> HeavyAIVisionSuite:
        return _TargetTileSuite(instance, args.tier) if args.target_tiles else HeavyAIVisionSuite(instance)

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
        suite = make_suite(manager)
        targets = manager.recommended_models_for_tier()
        baseline = None
        if args.compare_cpu:
            # Match Apple tile sizing, preprocessing, recipe and license policy. Only the
            # session factory differs, even for auxiliary graphs. Never overlap two pools.
            baseline = DiagnosticManager(
                models_dir=manager.models_dir, cache_dir=Path(cache) / "cpu", profiler=profiler,
            )
            cpu_events: list[dict] = []
            baseline.pool._session_factory = lambda p, eps: ObservedSession(p, [CPU], cpu_events)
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
                noise = 28 if args.denoise_control and slot == "restore" and i == 0 else args.noise_sigma
                image = sample_image(i, args.edge, noise_sigma=noise) if args.portrait else synthetic(i)
                original = hashlib.sha256(image).digest()
                events.clear()
                record = {"slot": slot, "model": expected, "cycle": i + 1, "expected": route}
                start = time.perf_counter()
                reference = None
                value = None
                try:
                    if i == 0 and baseline is not None and route != CPU:
                        manager.pool.unload_all()
                        try:
                            print(f"{slot} CPU reference ...", flush=True)
                            cpu_events.clear()
                            reference = exercise(
                                make_suite(baseline), image.copy(), slot, portrait=args.portrait,
                            )
                            record["cpu_calls"] = list(cpu_events)
                            status = baseline.pool.status()
                            if status.last_fallback_reason or status.oom_events:
                                raise ValueError("CPU baseline encountered memory or inference failure")
                            if graphs != {e["graph"] for e in cpu_events} or any(
                                e["provider"] != CPU for e in cpu_events
                            ):
                                raise ValueError("CPU baseline used the wrong graph or provider")
                        finally:
                            baseline.pool.unload_all()
                        record["cpu_ms"] = round((time.perf_counter() - start) * 1000, 2)
                        start = time.perf_counter()
                    print(f"{slot} {route} {i + 1}/{args.cycles} ...", flush=True)
                    value = exercise(suite, image, slot, portrait=args.portrait)
                    if args.target_tiles:
                        _check_target_tiles(args.tier, events)
                    if original != hashlib.sha256(image).digest():
                        raise ValueError("Input modified")
                    if graphs != {e["graph"] for e in events}:
                        raise ValueError("Missing graph execution or alternate model used")
                    if (args.require_mlx or route == MLX) and any(
                        e["provider"] != MLX or not (e["first_kernel_calls"] or {}).get(MLX) for e in events
                    ):
                        raise ValueError("MLX kernel execution missing or CPU fallback occurred")
                    if manager.pool.status().oom_events or manager.pool.status().last_fallback_reason:
                        raise ValueError("Memory exhaustion or fallback occurred during this run")
                    if route == CPU and any(e["provider"] != CPU for e in events):
                        raise ValueError("A CPU reference was requested")
                    if slot == "relight" and not np.allclose(np.linalg.norm(value, axis=2), 1.0, atol=0.01):
                        raise ValueError("Invalid surface normals")
                    if args.portrait and slot in {"matte", "depth"} and np.ptp(value) < 0.1:
                        raise ValueError("Unexpectedly flat portrait prediction")
                    record.update(shape=list(value.shape), mean=float(value.mean()))
                    if slot == "restore" and noise >= 16:
                        record["noise_sigma"] = noise
                        record["quality"] = denoise_quality(image, value, sample_image(i, args.edge))
                        if not record["quality"]["passed"]:
                            raise ValueError("Denoising did not improve the noisy portrait by 3 dB")
                    if reference is not None:
                        if not _same_inputs(cpu_events, events):
                            raise ValueError("CPU and accelerated inputs used different graphs or shapes")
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
                if i == 0 and args.save_samples and value is not None and "error" not in record:
                    try:
                        _save_sample(samples, slot, image, value)
                    except (OSError, ValueError, cv2.error) as exc:
                        report["errors"].append(f"{slot} sample: {_redact(str(exc), locations)}")
                report["results"].append(record)
                print(
                    slot,
                    i + 1,
                    record["total_ms"],
                    record.get("error", "ok"),
                    flush=True,
                )
                _write_report(output, report)
        check_large = args.large_photo or (args.device_check and snap.ram_total_mb >= _required_ram(args.tier))
        if args.target_tiles and not report["errors"]:
            # Do not populate photo_24mp, which is reserved for the unmodified
            # hardware policy running all three stages on the device.
            manager.pool.unload_all()
            print("4000 x 6000  target restore ...", flush=True)
            try:
                spec = manager.catalog.get(targets["restore"])
                row = _photo_result(suite, photo_sample(), "restore", events, spec.filename)
                report["target_restore_24mp"] = row
                _check_target_photo(args.tier, row)
                print("Target restore", row["total_ms"], "ms,", row["calls"], "calls", flush=True)
            except Exception as exc:  # noqa: BLE001 - preserve the two short cycles on failure
                report["errors"].append(f"24mp target restore: {_redact(str(exc), locations)}")
            _write_report(output, report)
        if check_large and not report["errors"]:
            # Release the previous 768px test session. The large-photo sequence uses
            # the same pool as the app and must switch models without manual eviction.
            manager.pool.unload_all()
            image = photo_sample()
            report["photo_24mp"] = []
            for slot in PHOTO_SLOTS:
                print(f"4000 x 6000  {slot} ...", flush=True)
                try:
                    spec = manager.catalog.get(targets[slot])
                    row = _photo_result(suite, image, slot, events, spec.filename)
                    report["photo_24mp"].append(row)
                    print(slot, row["total_ms"], "ms,", row["calls"], "calls", flush=True)
                except Exception as exc:  # noqa: BLE001 - keep partial measurements if a stage fails
                    report["errors"].append(f"24mp {slot}: {_redact(str(exc), locations)}")
                    break
                finally:
                    _write_report(output, report)
            del image
        manager.pool.unload_all()
        report["after_unload_mb"] = memory_info()
    report["complete"] = True
    report["summary"] = summarize(report)
    _write_report(output, report)
    print(json.dumps(report["summary"], indent=2))
    return int(bool(report["errors"]) or (args.device_check and not report["summary"]["device_check_passed"]))


if __name__ == "__main__":
    sys.exit(main())
