"""Measure the editor outputs of the two CPU-routed models without changing production routing."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from apple_vision_smoke import LAB
from portrait_craft.ai_runtime import apple_check, heavy_perception
from portrait_craft.ai_runtime.apple_benchmark import _errors, _execution_counts
from portrait_craft.ai_runtime.apple_metrics import compare_output
from portrait_craft.ai_runtime.coreml import CPU, is_apple_silicon
from portrait_craft.ai_runtime.manager import ModelManager, RuntimeConfig
from portrait_craft.ai_runtime.mlx_provider import MLX, configure_mlx
from portrait_craft.ai_runtime.pool import default_onnx_session_factory
from portrait_craft.core.metal_lut import device_info, memory_info

SAMPLES = ("portrait", "fit", "dark", "pair", "original")
ORDER = ("cpu-1", "fixed-1", "eager-1", "eager-2", "fixed-2", "cpu-2")
PLANES = ("person", "hair", "clothing", "face_neck_skin", "body_skin", "footwear", "hands_skin")
OUT = LAB / "reports/face-and-body"


def _samples():
    yield "portrait", apple_check.sample_image(0, 768)
    yield "fit", cv2.resize(apple_check.photo_sample(), (960, 1440), interpolation=cv2.INTER_AREA)
    yield "dark", cv2.convertScaleAbs(apple_check.sample_image(1, 768, noise_sigma=7)[:, ::-1], alpha=0.52)
    half = apple_check.sample_image(2, 512)
    yield "pair", np.concatenate([half, half[:, ::-1]], axis=1)
    yield "original", apple_check.sample_image(0, 960)


def _editor_error(slot: str, result: np.ndarray, baseline: np.ndarray) -> dict:
    if slot == "face_detector":
        if result.shape != baseline.shape:
            return {"passed": False, "count": len(result), "expected": len(baseline)}
        delta = np.abs(result - baseline)
        box = compare_output(slot, result[:, :4], baseline[:, :4])
        score, landmarks = float(delta[:, 4].max()), float(delta[:, 5:].max())
        return {
            "passed": box["passed"] and score <= 1e-4 and landmarks <= 0.01,
            "boxes": box, "count": len(result), "score_max": score, "landmark_max_px": landmarks,
        }
    masks = {k: compare_output(slot, a, b) for k, a, b in zip(PLANES, result, baseline, strict=True)}
    grouped = compare_output(slot, result[:4], baseline[:4])
    return {"passed": grouped["passed"] and all(m["passed"] for m in masks.values()),
            "editor_masks": grouped, "planes": masks}


class _Probe:
    """Run the real editor preprocessing and decoding, recording numeric arrays only in temporary storage."""

    def __init__(self, path: Path, trial: str, folder: Path, inputs):
        self.path = path
        self.trial = trial
        self.folder = folder
        self.inputs = inputs
        self.sessions = {}
        self.calls = []
        self.outputs = []

    def get_inputs(self):
        return self.inputs

    def get_providers(self):
        return [CPU] if self.trial.startswith("cpu") else [MLX, CPU]

    def run(self, names, feeds):
        import onnxruntime as ort

        value, = feeds.values()
        dims = value.shape
        provider = self.get_providers()[0]
        key = () if provider == CPU else dims
        first = key not in self.sessions
        start = time.perf_counter()
        if first:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.enable_profiling = True
            opts.profile_file_prefix = str(self.folder / f"trace-{len(self.sessions)}")
            if provider == MLX:
                configure_mlx(opts)
                if self.trial.startswith("eager"):
                    opts.add_session_config_entry("ep.mlx.enable_compile", "0")
                for axis, size in zip(self.inputs[0].shape, dims, strict=True):
                    if isinstance(axis, str) and axis:
                        opts.add_free_dimension_override_by_name(axis, size)
            engine = ort.InferenceSession(str(self.path), sess_options=opts, providers=self.get_providers())
            engine.disable_fallback()
            if engine.get_providers()[0] != provider:
                raise ValueError("Provider silently changed")
            self.sessions[key] = engine
        engine = self.sessions[key]
        if provider == MLX and tuple(engine.get_inputs()[0].shape) != dims:
            raise ValueError("Failed to bind editor input")
        loaded = time.perf_counter()
        raw = engine.run(names, feeds)
        finished = time.perf_counter()
        kernels = None
        if first:
            trace = Path(engine.end_profiling())
            kernels = _execution_counts(json.loads(trace.read_text()))
            if not kernels.get(provider):
                raise ValueError("Missing measured dispatch")
        warm = []
        for _ in range(3):
            started = time.perf_counter()
            repeated = engine.run(names, feeds)
            warm.append(round((time.perf_counter() - started) * 1000, 4))
            if any(not np.array_equal(a, b) for a, b in zip(raw, repeated, strict=True)):
                raise ValueError("Inconsistent output for identical inputs")
        self.calls.append({
            "provider": provider, "kernels": kernels, "shape": list(dims),
            "input": hashlib.sha256(np.ascontiguousarray(value)).hexdigest(),
            "load_ms": round((loaded - start) * 1000, 3) if first else 0,
            "run_ms": round((finished - loaded) * 1000, 3), "warm_ms": warm,
        })
        self.outputs.extend(raw)
        return raw


def _run_editor(manager, slot, providers, image):
    if slot == "face_detector":
        faces = heavy_perception.detect_faces(manager, providers, image)
        if not faces or any(face.keypoints_5 is None for face in faces):
            raise ValueError("Missing portrait or facial keypoints")
        return np.asarray([[*f.bounds, f.score, *f.keypoints_5.flat] for f in faces], np.float32)
    masks = heavy_perception.predict_human_parsing(manager, providers, image)
    if masks is None or masks.person.max() < 0.5:
        raise ValueError("No subject")
    return apple_check._mask_stack(image.shape[:2], *(getattr(masks, k) for k in PLANES))


def _trial(slot: str, trial: str, temp: Path) -> dict:
    class Manager(ModelManager):
        _write_receipts = False

        def _load_config(self):
            return RuntimeConfig(tier_override="pro", execution_mode="serial")

    folder = temp / trial
    folder.mkdir()
    manager = Manager(models_dir=LAB / "models", cache_dir=folder, strict_commercial_edition=False)
    target = manager.recommended_models_for_tier("pro")[slot]
    if not manager.verify_model(target)["verified"]:
        raise ValueError("Missing verified model")
    spec = manager.catalog.get(target)
    path = manager.resolve_model_path(spec)
    # Read the actual model metadata before binding each distinct editor input.
    inputs = default_onnx_session_factory(path, [CPU]).get_inputs()
    probe = _Probe(path, trial, folder, inputs)

    def open_probe(actual, requested):
        if actual != path or requested[0] != probe.get_providers()[0]:
            raise ValueError("Unexpected fallback or model")
        return probe

    manager.pool._session_factory = open_probe
    rows = []
    try:
        for label, image in _samples():
            before = hashlib.sha256(image).hexdigest()
            probe.calls.clear()
            probe.outputs.clear()
            result = _run_editor(manager, slot, tuple(probe.get_providers()), image)
            if not probe.calls or hashlib.sha256(image).hexdigest() != before or not np.isfinite(result).all():
                raise ValueError("Cache hit, changed fixture or invalid output")
            if slot == "face_detector" and label == "pair" and len(result) < 2:
                raise ValueError("Expected two faces")
            ref = temp / f"{label}.npz"
            if trial == ORDER[0]:
                with ref.open("xb") as fh:
                    np.savez(fh, result, *probe.outputs)
            with np.load(ref, allow_pickle=False) as saved:
                editor = _editor_error(slot, result, saved["arr_0"])
                raw = _errors(probe.outputs, [saved[key] for key in saved.files[1:]])
            rows.append({
                "label": label, "input": before, "output": hashlib.sha256(result).hexdigest(),
                "raw": raw, "editor": editor, "calls": list(probe.calls),
                "warm_ms": round(sum(statistics.median(c["warm_ms"]) for c in probe.calls), 4),
            })
        state = manager.pool.status()
        if state.oom_events or state.last_fallback_reason:
            raise ValueError("Unexpected memory or execution failure")
    finally:
        manager.pool.unload_all()
        probe.sessions.clear()
    return {"trial": trial, "slot": slot, "model": target, "weights": spec.sha256, "samples": rows}


def _compare(trials):
    if [r["trial"] for r in trials] != list(ORDER):
        raise ValueError("Missing face or body trials")
    base = trials[0]
    if tuple(s["label"] for s in base["samples"]) != SAMPLES:
        raise ValueError("Missing or reordered fixture")
    counts = {}
    for t in trials:
        if any(t[k] != base[k] for k in ("model", "slot", "weights")):
            raise ValueError("Model changed")
        expected = CPU if t["trial"].startswith("cpu") else MLX
        seen = set()
        for sample, ref in zip(t["samples"], base["samples"], strict=True):
            if sample["input"] != ref["input"] or sample["label"] != ref["label"]:
                raise ValueError("Sample changed")
            for c, prev in zip(sample["calls"], ref["calls"], strict=True):
                if (c["shape"], c["input"]) != (prev["shape"], prev["input"]) or c["provider"] != expected:
                    raise ValueError("Model input or provider changed")
                key = () if expected == CPU else tuple(c["shape"])
                if key not in seen and not (c["kernels"] or {}).get(expected):
                    raise ValueError("Dispatch proof missing")
                seen.add(key)
        if not seen:
            raise ValueError("Missing samples")
        counts[t["trial"]] = {
            "raw_pass": all(i["raw"]["within_review_tolerance"] for i in t["samples"]),
            "editor_pass": all(i["editor"]["passed"] for i in t["samples"]),
            "warm_ms": round(sum(i["warm_ms"] for i in t["samples"]), 4),
            "opens": len(seen),
        }
    if not all(counts[key][k] for key in ("cpu-1", "cpu-2") for k in ("raw_pass", "editor_pass")):
        raise ValueError("Unstable CPU reference")
    for pair in zip(*(t["samples"] for t in trials), strict=True):
        if any(pair[a]["output"] != pair[b]["output"] for a, b in [(0, 5), (1, 4), (2, 3)]):
            raise ValueError("Different editor output on repeat")
    return counts


def main():
    if not is_apple_silicon() or not device_info():
        raise RuntimeError("Use native Apple Silicon with Metal")
    OUT.mkdir(parents=True, exist_ok=True)
    hw = ModelManager(models_dir=LAB / "models").snapshot
    for slot in ("face_detector", "human_parsing"):
        report = {
            "scope": "forced_cpu_slot_comparison", "device_check_passed": False,
            "revision": os.environ.get("GITHUB_SHA"), "platform": platform.platform(),
            "ram_mb": hw.ram_total_mb, "chip": hw.gpu.name, "trials": [], "completed": False,
        }
        output = OUT / f"{slot}.json"
        with tempfile.TemporaryDirectory(prefix="pc-face-") as temp:
            for trial in ORDER:
                row = _trial(slot, trial, Path(temp))
                report["trials"].append(row)
                report["memory_mb"] = memory_info()
                apple_check._write_report(output, report)
                print(slot, trial, [s["warm_ms"] for s in row["samples"]], flush=True)
        report["summary"] = _compare(report["trials"])
        report["completed"] = True
        apple_check._write_report(output, report)
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
