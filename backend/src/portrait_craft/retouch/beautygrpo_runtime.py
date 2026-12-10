"""Local, opt-in adapter for the non-commercial BeautyGRPO research bundle."""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from portrait_craft.retouch.face import RGBImage

_LOG = logging.getLogger(__name__)
_SIZE = 768
_PROMPT = "Beautify this person's face while maintaining a natural and realistic appearance."
_WEIGHTS = {
    "modelscope-downloads/flux1-kontext-dev-Q4_K_M.gguf": "ebd4e92c44c47f104ad64e4353692f37addf06eb99420c9b459334d871c8b750",
    "modelscope-downloads/t5-v1_1-xxl-encoder-Q4_K_M.gguf": "6be2b0b7e2de7cf2919340c88cb802a103a997ce46c53131cec91958c1db1af4",
    "modelscope-downloads/clip_l.safetensors": "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd",
    "modelscope-downloads/ae.safetensors": "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
    "weights/eval-lora/beautygrpo.safetensors": "60f140febe1da9acb255cca79a47f7446a1154377a3da3d77e781019ccae53ac",
}
# Windows CUDA 12 binaries from the pinned stable-diffusion.cpp release 1f84309.
_WINDOWS_BINARIES = {
    "sd-cli.exe": "55855b9960d3add189493af5340662b15fdddd23f363e8f57a751ad5e36c2fa8",
    "stable-diffusion.dll": "25327d49b0e5ff903ca97e5283caf2feda0d120034cfefcef3882a3618ecb952",
    "ggml-base.dll": "81eea8f665e74c9bcab9dadfc43f7f05cd34f4c49634b8a6cbf24b867d01d4a6",
    "ggml.dll": "a2e8d83f4baef66da5153f0fd3c9712062ba1bc8b61b1f6dbdbbceadb894ebee",
    "ggml-cpu-alderlake.dll": "73b9263cd7300ab3fc2232fb23ceceb62442116326fa6f608448d99a9563c6ba",
    "ggml-cpu-cannonlake.dll": "0e123d1133d7a9b6f82399320e5120180c8ca4858b6208a0c88673337d549c30",
    "ggml-cpu-cascadelake.dll": "1514df7810441f41cf3f0ae92d9acec28096c7a9057cbc0af1c5ef1be667eeee",
    "ggml-cpu-haswell.dll": "db51411b282d041930d453dfec3e9d9888121d58645a1393e61d00d2e5721d15",
    "ggml-cpu-icelake.dll": "dfb466af038f51bd8e77046939b1999e6610fb8d88cf96bcb39a34ef5bd63e30",
    "ggml-cpu-sandybridge.dll": "8f2f406edf01f062709946a61537f2b54b82782fcf11302dc2b14fd3e2445765",
    "ggml-cpu-skylakex.dll": "3926223127a35e845c96d8ea0165b5a6cca1227cc158a1d2c75ff0e8bd9967e4",
    "ggml-cpu-sse42.dll": "a2ef982facc61244dab7e146f62c35c3e688b08d845834abf681333bcdb42fbc",
    "ggml-cpu-x64.dll": "44efd4bd9c5ce26112bebd25bfe9a2af4f7c7016afb5faac81c346f88c0946bc",
    "ggml-cuda.dll": "05c8d84ad55786aeb4fb9c732cccda7a5b282dff1066af9b3e10ea9cb851ad0b",
    "cublas64_12.dll": "9513540e4ec4c51ee9e7304138c2cc255c29a8c181f9e80c38efa25738becd99",
    "cublasLt64_12.dll": "b199d1ff892a81b7fd3d57ba1781549609b41500b36008fef326038393ad46c7",
    "cudart64_12.dll": "c2c9a9c22a9bcba90e261825968836787b331038047a26770cffb7a583c28344",
    "libsharpyuv.dll": "8b24ecec237be0d218cf127b642386a547a13b661cb4793e0f3b34270ba189de",
    "libwebp.dll": "bd228cd648f37fae9483fd6a7dd29cceee8c83407872c43f552043d92e9a043b",
    "libwebpdemux.dll": "c071e914a3ca551221f5f134c82dc7afff25f87a6a9baf1e88b8be73a90674bf",
    "libwebpmux.dll": "994aabe89bce0c8ea15a11c3c95464745442f27c280e972a4abd1e7ca20c6b54",
    "webm.dll": "f4a9cb7ff282220945409b8be7bc9ae4a6c0da3926271be290804fc40f62971d",
}
_RUNTIME_DIR = Path("runtime/cuda")


def windows_bundle_present(bundle: Path) -> bool:
    return all((bundle / path).is_file() for path in _WEIGHTS) and all(
        (bundle / _RUNTIME_DIR / path).is_file() for path in _WINDOWS_BINARIES
    )


class LocalBeautyGRPO:
    """Run the verified sd.cpp setup used for the same-photo evaluation."""

    def __init__(self, bundle: Path) -> None:
        self.root = bundle.resolve(strict=True)
        program = "sd-cli.exe" if os.name == "nt" else "sd-cli"
        self.cli = self.root / _RUNTIME_DIR / program
        if not self.cli.is_file():
            raise FileNotFoundError(f"缺少 BeautyGRPO 运行程序 {self.cli}")
        self._env = None
        if os.name == "nt":
            allowed_libraries = {name.lower() for name in _WINDOWS_BINARIES}
            for entry in self.cli.parent.iterdir():
                if entry.suffix.lower() == ".dll" and entry.name.lower() not in allowed_libraries:
                    raise ValueError(f"BeautyGRPO 目录含有未经校验的运行库 {entry.name}")
            for name, expected in _WINDOWS_BINARIES.items():
                self._verify(_RUNTIME_DIR / name, expected)
            windows_dir = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"))
            self._env = {**os.environ, "PATH": str(windows_dir / "System32")}
        for name, expected in _WEIGHTS.items():
            self._verify(Path(name), expected)

    def _verify(self, relative: Path, expected: str) -> None:
        path = (self.root / relative).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError(f"BeautyGRPO 文件必须位于所选目录内 {relative}")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"BeautyGRPO 文件校验失败 {relative}")

    def __call__(self, source: RGBImage) -> RGBImage | None:
        height, width = source.shape[:2]
        side = max(height, width)
        top, left = (side - height) // 2, (side - width) // 2
        square = cv2.copyMakeBorder(
            source, top, side - height - top, left, side - width - left,
            cv2.BORDER_REPLICATE,
        )
        weights = self.root / "modelscope-downloads"
        with TemporaryDirectory(prefix="portrait-craft-beautygrpo-") as directory:
            input_path = Path(directory) / "reference.png"
            output_path = Path(directory) / "guide.png"
            Image.fromarray(square).resize((_SIZE, _SIZE), Image.Resampling.LANCZOS).save(input_path)
            command = [
                str(self.cli),
                "--diffusion-model", str(weights / "flux1-kontext-dev-Q4_K_M.gguf"),
                "--vae", str(weights / "ae.safetensors"),
                "--clip_l", str(weights / "clip_l.safetensors"),
                "--t5xxl", str(weights / "t5-v1_1-xxl-encoder-Q4_K_M.gguf"),
                "--backend", "cuda0",
                "--params-backend", "disk",
                "--max-vram", "-0.5",
                "--max-ram", "3.5",
                "--mmap",
                "--attn-type", "auto,diffusion=flash",
                "--lora-model-dir", str(self.root / "weights" / "eval-lora"),
                "--lora-apply-mode", "forward",
                "--ref-image", str(input_path),
                "-p", f"{_PROMPT} <lora:beautygrpo:1>",
                "--cfg-scale", "1",
                "--guidance", "2.5",
                "--sampling-method", "euler",
                "--scheduler", "flux",
                "--steps", "28",
                "--seed", "42",
                "--width", str(_SIZE),
                "--height", str(_SIZE),
                "-o", str(output_path),
            ]
            try:
                run = subprocess.run(
                    command,
                    cwd=self.cli.parent,
                    env=self._env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=900,
                    check=False,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                if (
                    run.returncode != 0
                    or b"(760 / 760) LoRA tensors have been applied" not in run.stdout
                    or b"incompatible LoRA tensors" in run.stdout
                    or b"unused lora tensor" in run.stdout
                ):
                    _LOG.warning("BeautyGRPO guide unavailable or adapter incomplete (%s)", run.returncode)
                    return None
                with Image.open(output_path) as guide:
                    if guide.size != (_SIZE, _SIZE):
                        _LOG.warning("Unexpected BeautyGRPO guide size %s", guide.size)
                        return None
                    restored = np.asarray(
                        guide.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
                    )
            except (OSError, subprocess.TimeoutExpired) as exc:
                _LOG.warning("BeautyGRPO guide failed: %s", exc)
                return None
        return restored[top:top + height, left:left + width].copy()
