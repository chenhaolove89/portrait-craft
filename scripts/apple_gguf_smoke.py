"""Exercise the optional SeedVR2 recipe on a runner using only the project portrait."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from portrait_craft.ai_runtime.apple_check import sample_image
from portrait_craft.ai_runtime.coreml import is_apple_silicon
from portrait_craft.ai_runtime.hardware import HardwareProfiler
from portrait_craft.ai_runtime.personal_catalog import load_personal_catalog
from portrait_craft.ai_runtime.sdcpp_runner import SdCppRunner, compute_aspect_aligned_dimensions

TARGET = 288
LAB = Path(__file__).resolve().parents[1] / "backend/build/apple-lab"
RUNTIME = LAB / "gguf"
WEIGHTS = LAB / "seedvr-weights"
FILES = (
    (
        "Comfy-Org/SeedVR2", "a31b4bb015e3c4c5e0f518cfbe071c808e3929ce",
        "seedvr2_3b_int8_convrot.safetensors", 3458259704,
        "c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157",
    ),
    (
        "numz/SeedVR2_comfyUI", "09ced71023636e9bc8cdf9cdecfb2625d1e691e8",
        "ema_vae_fp16.safetensors", 501324814,
        "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
    ),
)


def portrait_pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match the editor's aspect bucket without stretching or padding the reference."""
    full = sample_image(0, 704)
    width, height = compute_aspect_aligned_dimensions(256, 320, TARGET)
    assert (width, height) == (256, 320)
    y, x = full.shape[0] // 2 - height, full.shape[1] // 2 - width
    assert x >= 0 and y >= 0
    reference = full[y : y + height * 2, x : x + width * 2].copy()
    image = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
    bicubic = cv2.resize(image, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)
    assert bicubic.shape == reference.shape == (640, 512, 3)
    return image, reference, bicubic


def download_models() -> None:
    folder = WEIGHTS / "seedvr2"
    folder.mkdir(exist_ok=True, parents=True)
    for repo, revision, name, size, expected in FILES:
        target = folder / name
        transient = target.with_suffix(".part")
        directory = "diffusion_models/" if repo == "Comfy-Org/SeedVR2" else ""
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{directory}{name}"
        if not target.exists():
            subprocess.run(
                ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                 "--max-time", "360", "--output", str(transient), url], timeout=900, check=True,
            )
        candidate = target if target.exists() else transient
        with candidate.open("rb") as data:
            if candidate.stat().st_size != size or hashlib.file_digest(data, "sha256").hexdigest() != expected:
                raise ValueError(f"Incorrect model file: {name}")
        if candidate != target:
            transient.rename(target)
        print(f"Verified {name}", flush=True)


class ObservedRunner(SdCppRunner):
    mode = "default"
    output: Path
    evidence: dict

    def build_command(self, *args, **kwargs):
        cmd, plan = super().build_command(*args, **kwargs)
        self.output = kwargs["output_path"]
        if self.mode == "default":
            return [*cmd, "--verbose"], plan
        # Keep this experiment local to its disposable copy of a verified program.
        # Assign DiT and VAE explicitly so their device choices can be measured separately.
        source = Path(cmd[cmd.index("--script") + 1]).read_text(encoding="utf8")
        for op in ("vae", "dit"):
            device = "cpu" if self.mode == "cpu" or op == "vae" else "metal"
            params = "cpu" if op == "vae" else "disk"
            original = f"load_{op}({op}_path)"
            assert source.count(original) == 1
            source = source.replace(
                original, f'load_{op}({op}_path, backend = "{device}", params_backend = "{params}")',
            )
        program = LAB / f"seedvr-{self.mode}.dgl"
        program.write_text(source, encoding="utf8")
        cmd[cmd.index("--script") + 1] = str(program)
        cmd[cmd.index("--backend") + 1] = "cpu"
        if self.mode == "cpu":
            # The CPU reference loads all DiT weights as one host segment (3.22 GiB).
            # Do not inherit the Metal plan's smaller host staging budget.
            cmd[cmd.index("--max-ram") + 1] = "4.00"
        return [*cmd, "--verbose"], plan

    def _execute_command(self, command, **kwargs):
        start = time.monotonic()
        result = super()._execute_command(command, **kwargs)
        self.evidence = {"elapsed_s": round(time.monotonic() - start, 2)}
        if result is None:
            self.evidence.update(completed=False, timeout=True)
            return None
        code, raw = result
        lines = raw.decode(errors="replace").splitlines()
        workspaces = list(dict.fromkeys(
            line[:220] for line in lines
            if re.search(r"compute buffer.*(?:MTL[0-9]+|CPU)", line, re.I) and "/" not in line
        ))
        self.evidence.update(
            exit=code, workspaces=workspaces[:24],
            sampling_started=any("sampling started" in line.lower() for line in lines),
            nil_view=any("buffer is nil" in line.lower() for line in lines),
            gpu_timeout=any("gpu timeout" in line.lower() for line in lines),
            vae_failed=any("vae encode failed" in line.lower() for line in lines),
        )
        if code:
            print("\n".join([s for s in lines if "[E]" in s or "sampling started" in s][-8:])[-2000:])
        elif self.output.is_file():
            with Image.open(self.output) as picture:
                self.full = np.asarray(picture.convert("RGB"))
        return result


def measure(spec, image, snapshot, mode, reference, reference_rgb):
    runner = ObservedRunner(RUNTIME, WEIGHTS, gpu=snapshot.gpu, tier="pro")
    runner.mode = mode
    if mode == "serial":
        runner._env = {**os.environ, "GGML_METAL_GRAPH_OPTIMIZE_DISABLE": "1",
                       "GGML_METAL_CONCURRENCY_DISABLE": "1", "GGML_METAL_FUSION_DISABLE": "1"}
    sample = LAB / "人像 sample.png"
    Image.fromarray(image).save(sample)
    command, plan = runner.build_command(
        spec, ref_images=[sample], output_path=LAB / "upscaled.png", size=TARGET,
        width=image.shape[1], height=image.shape[0],
    )
    assert plan.backend == "metal" and "dgl" in command
    subprocess.run([*command, "--check"], check=True, timeout=45)
    print("Starting", mode, flush=True)
    result = runner.run(spec, image.copy(), size=TARGET, timeout_seconds=1150)
    row = runner.evidence
    row["max_ram_gib"] = float(command[command.index("--max-ram") + 1])
    row["mode"] = mode
    row["completed"] = False
    if result is None:
        print("Run failed", mode, str(runner.last_error)[:320], flush=True)
        return row, None
    assert result.image.shape == image.shape and result.image.dtype == np.uint8
    assert runner.full.shape == reference_rgb.shape and runner.full.dtype == np.uint8
    change = float(np.abs(result.image.astype(np.float32) - image).mean())
    assert 0.01 < change < 80 and result.image.std() > 10
    row.update(
        completed=True, mean_change=change, output_sha256=hashlib.sha256(runner.full).hexdigest(),
        metal_buffer=any("MTL0" in line for line in row["workspaces"]),
        cpu_buffer=any("CPU" in line for line in row["workspaces"]),
    )
    row["edit_sha256"] = hashlib.sha256(np.ascontiguousarray(result.image)).hexdigest()
    row["project_mae"] = float(cv2.absdiff(runner.full, reference_rgb).mean())
    if reference is not None:
        for key, candidate, base in (("native", runner.full, reference[0]), ("edit", result.image, reference[1])):
            diff = np.abs(candidate.astype(np.float32) - base)
            row[key] = {
                "mae": float(diff.mean()), "p99": float(np.percentile(diff, 99)), "max": int(diff.max()),
                "max_15px_mean": float(cv2.blur(diff, (15, 15)).max()),
            }
    return row, (runner.full, result.image)


def main():
    if not is_apple_silicon() or os.getenv("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Use the isolated Apple Silicon lab")
    import resource

    image, reference_rgb, bicubic = portrait_pair()
    download_models()
    base = load_personal_catalog().get("seedvr2-3b-q4")
    assert base and base.sdcpp_recipe
    spec = base.model_copy(deep=True)
    spec.id = spec.sdcpp_recipe.recipe_id = "seedvr2-3b-int8-metal"
    spec.precision = "int8"
    for weight, (_, _, name, _, digest) in zip(spec.sdcpp_recipe.weights, FILES, strict=True):
        weight.relative_path = f"seedvr2/{name}"
        weight.sha256 = digest
    snapshot = HardwareProfiler().profile(tier_override="pro")
    report = {
        "chip": snapshot.gpu.name, "ram_mb": snapshot.ram_total_mb, "platform": platform.platform(),
        "runtime": json.loads((RUNTIME / "runtime/metal/runtime_manifest.json").read_text(encoding="utf8")),
        "weights": {name: sha for _, _, name, _, sha in FILES}, "recipe": spec.id,
        "fixture_sha256": hashlib.sha256(image).hexdigest(), "input": [256, 320], "raw_output": [512, 640],
        "reference_sha256": hashlib.sha256(reference_rgb).hexdigest(),
        "scope": "seedvr_experiment", "device_check_passed": False, "results": [],
    }
    reference = None
    reproduced = False
    report["bicubic_mae"] = float(cv2.absdiff(bicubic, reference_rgb).mean())
    for mode in ("cpu", "default", "mixed", "serial"):
        row, frames = measure(spec, image, snapshot, mode, reference, reference_rgb)
        if mode == "cpu":
            reference = frames
            if reference is None:
                report["results"].append(row)
                (LAB / "seedvr-smoke.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                raise RuntimeError("The CPU reference must be available before testing Metal")
            if row["metal_buffer"] or not row["cpu_buffer"] or not row["sampling_started"]:
                raise RuntimeError("Invalid CPU control")
        if frames is not None and mode != "cpu" and row["metal_buffer"] and reference is not None:
            row["repeat"] = False
            report["results"].append(row)
            Image.fromarray(np.concatenate([
                np.concatenate([reference_rgb, bicubic], axis=1),
                np.concatenate([reference[0], frames[0]], axis=1),
            ], axis=0)).save(LAB / "seedvr-compare.png")
            repeat, again = measure(spec, image, snapshot, mode, reference, reference_rgb)
            repeat["repeat"] = True
            reproduced = (
                again is not None and repeat["metal_buffer"] and row["sampling_started"] and repeat["sampling_started"]
                and np.array_equal(again[0], frames[0])
                and np.array_equal(again[1], frames[1])
            )
            row = repeat
        report["results"].append(row)
        report["repeat_equal"] = reproduced
        report["max_child_rss_mb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20)
        (LAB / "seedvr-smoke.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(row, indent=2), flush=True)
        if reproduced:
            break
    if not reproduced:
        raise SystemExit("No repeatable Metal output with a valid CPU control. Keep this recipe disabled.")


if __name__ == "__main__":
    main()
