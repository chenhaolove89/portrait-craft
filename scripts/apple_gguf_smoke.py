"""Exercise the optional SeedVR2 recipe on a runner, without uploading weights or images."""

from __future__ import annotations

import hashlib
import json
import re
import resource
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
from portrait_craft.ai_runtime.sdcpp_runner import SdCppRunner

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
    def build_command(self, *args, **kwargs):
        cmd, plan = super().build_command(*args, **kwargs)
        # DGL loaders in this pinned revision do not honor CLI component mappings.
        # Only edit a lab copy of the already verified upstream graph.
        source = Path(cmd[cmd.index("--script") + 1]).read_text(encoding="utf-8")
        for op, backend, params in (("vae", "cpu", "cpu"), ("dit", "metal", "metal")):
            original = f"load_{op}({op}_path)"
            assert source.count(original) == 1
            source = source.replace(
                original, f'load_{op}({op}_path, backend = "{backend}", params_backend = "{params}")',
            )
        program = LAB / "seedvr-metal-lab.dgl"
        program.write_text(source, encoding="utf-8")
        cmd[cmd.index("--script") + 1] = str(program)
        # Leave the input tensor graph on CPU. Only the diffusion component uses Metal.
        cmd[cmd.index("--backend") + 1] = "cpu"
        cmd.remove("--mmap")
        return [*cmd, "--verbose"], plan

    def _execute_command(self, command, **kwargs):
        result = super()._execute_command(command, **kwargs)
        if result is None:
            return result
        code, output = result
        lines = output.decode(errors="replace").splitlines()
        self.workspaces = [
            line[:220] for line in lines if re.search(r"compute buffer.*(?:MTL[0-9]+|CPU)", line, re.IGNORECASE)
        ]
        print("\n".join(self.workspaces[:12]), flush=True)
        self.evidence = [
            line[:220] for line in lines
            if re.search(r"metal|backend|compute buffer|params buffer|[Vv][Aa][Ee] (en|de)code|sampl.* s|MTL0",
                         line, re.IGNORECASE) and "[E]" not in line
        ]
        self.evidence = list(dict.fromkeys(self.evidence))[-65:]
        if code:
            print("\n".join([s for s in lines if "pipeline:" not in s][-50:])[-6500:])
            print("\n".join([line for line in lines if "[E]" in line][:8] + lines[-25:])[-5000:])
        print("\n".join(self.evidence), flush=True)
        return result


def main() -> None:
    if not is_apple_silicon():
        raise RuntimeError("Use the isolated Apple Silicon lab")
    download_models()
    # Check the upstream DGL format before offering it through the Mac model center.
    # The old GGUF lacks positive_conditioning and cannot be loaded as SeedVR2.
    base = load_personal_catalog().get("seedvr2-3b-q4")
    assert base and base.sdcpp_recipe
    spec = base.model_copy(deep=True)
    spec.id = spec.sdcpp_recipe.recipe_id = "seedvr2-3b-int8-metal"
    spec.precision = "int8"
    for weight, (_, _, name, _, digest) in zip(spec.sdcpp_recipe.weights, FILES, strict=True):
        weight.relative_path = f"seedvr2/{name}"
        weight.sha256 = digest
    snapshot = HardwareProfiler().profile(tier_override="pro")
    runner = ObservedRunner(RUNTIME, WEIGHTS, gpu=snapshot.gpu, tier="pro")
    image = cv2.resize(sample_image(0, 512), (256, 256), interpolation=cv2.INTER_AREA)
    sample = LAB / "人像 sample.png"
    Image.fromarray(image).save(sample)
    command, plan = runner.build_command(spec, ref_images=[sample], output_path=LAB / "upscaled.png", size=256)
    assert plan.backend == "metal" and "dgl" in command
    subprocess.run([*command, "--check"], check=True, timeout=45)
    start = time.monotonic()
    result = runner.run(spec, image.copy(), size=256, timeout_seconds=2200)
    if result is None:
        raise RuntimeError(runner.last_error or "SeedVR2 failed")
    assert result.image.shape == image.shape and result.image.dtype == np.uint8
    difference = float(np.abs(result.image.astype(np.float32) - image).mean())
    assert 0.01 < difference < 80 and result.image.std() > 10
    if not all(any(device in line for line in runner.workspaces) for device in ("MTL0", "CPU")):
        raise ValueError("Missing Metal or CPU workspace evidence in the inference log")
    report = {
        "chip": snapshot.gpu.name, "ram_mb": snapshot.ram_total_mb,
        "backend": plan.backend, "vae": "cpu", "runtime": "sd-cli", "recipe": spec.id,
        "input": [256, 256], "raw_output": [512, 512], "restored": list(result.image.shape),
        "mean_change_8bit": difference, "elapsed_s": round(time.monotonic() - start, 2),
        "peak_child_rss_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20),
        "workspace_evidence": runner.workspaces[:16],
    }
    print(json.dumps(report, indent=2))
    (LAB / "seedvr-smoke.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
