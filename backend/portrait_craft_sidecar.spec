"""PyInstaller spec for building the standalone Portrait Craft Tauri sidecar backend."""

# ruff: noqa: F821 -- PyInstaller injects SPECPATH, Analysis, PYZ and EXE.
import os
import platform
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

SPEC_DIR = Path(SPECPATH).resolve()
SRC_DIR = SPEC_DIR / "src"
ENTRY_SCRIPT = SRC_DIR / "portrait_craft" / "sidecar_main.py"
BINARY_NAME = os.environ.get("PORTRAIT_CRAFT_SIDECAR_NAME", "portrait-craft-backend")

datas = []
binaries = []
if sys.platform == "darwin" and platform.machine() == "arm64":
    metal_lib = SPEC_DIR / "build" / "apple-metal" / "libPortraitCraftMetal.dylib"
    binaries.append((str(metal_lib), "portrait_craft/core"))
    portrait_sample = SPEC_DIR.parent / "apps/mobile/public/assets/sample-portrait.jpg"
    datas.append((str(portrait_sample), "portrait_craft/ai_runtime"))
hiddenimports = [
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "portrait_craft.api.app",
    "portrait_craft.runtime",
    "portrait_craft.core.id_photo",
    "portrait_craft.adapters.camera_profiles",
    "portrait_craft.adapters.rawpy_decoder",
    "portrait_craft.ai_runtime.cuda_loader",
    "onnxruntime",
    "onnxruntime.capi.onnxruntime_pybind11_state",
]

if sys.platform == "darwin" and platform.machine() == "arm64":
    # Keep libmlx, the plugin and its Metal library adjacent inside the onefile app.
    # The loader resolves the plugin next to the Python module, not via the host PATH.
    hiddenimports.extend(["onnxruntime_ep_mlx", "onnx", "onnx.numpy_helper"])
    binaries.extend(collect_dynamic_libs("onnxruntime_ep_mlx"))
    datas.extend(collect_data_files("onnxruntime_ep_mlx", includes=["*.metallib", "NOTICE"]))

for pkg in ("mediapipe", "rawpy", "imagecodecs", "pillow_heif", "cv2", "onnxruntime", "portrait_craft"):
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas.extend(pkg_datas)
        binaries.extend(pkg_bins)
        hiddenimports.extend(pkg_hidden)
    except Exception:
        datas.extend(collect_data_files(pkg))
        binaries.extend(collect_dynamic_libs(pkg))

# Explicitly include build-injected official telemetry defaults (gitignored; generated only when
# PORTRAIT_CRAFT_TELEMETRY_KEY is provided in release CI or local release builds).
TELEMETRY_DEFAULTS_JSON = SRC_DIR / "portrait_craft" / "core" / "telemetry_defaults.json"
if TELEMETRY_DEFAULTS_JSON.is_file():
    _td_entry = (str(TELEMETRY_DEFAULTS_JSON), "portrait_craft/core")
    if not any(Path(src).resolve() == TELEMETRY_DEFAULTS_JSON.resolve() for src, _ in datas):
        datas.append(_td_entry)

EXTERNAL_CUDA = os.environ.get("PORTRAIT_CRAFT_EXTERNAL_CUDA", "").strip().lower() in (
    "1",
    "true",
    "yes",
)

# Bundle NVIDIA CUDA 12 / cuDNN 9 runtime DLLs inside --onefile only when external staging is not used.
# When staged externally via Tauri bundle.resources (PORTRAIT_CRAFT_EXTERNAL_CUDA=1), the sidecar stays
# well below Windows MSI/NSIS 2 GiB single-file limits and avoids unpacking >2 GiB into %TEMP% on launch.
if not EXTERNAL_CUDA:
    for nv_pkg in (
        "nvidia.cuda_runtime",
        "nvidia.cublas",
        "nvidia.cudnn",
        "nvidia.cufft",
        "nvidia.curand",
        "nvidia.cuda_nvrtc",
    ):
        try:
            nv_datas, nv_bins, nv_hidden = collect_all(nv_pkg)
            datas.extend(nv_datas)
            binaries.extend(nv_bins)
            hiddenimports.extend(nv_hidden)
        except Exception:
            pass

_base_excludes = ["pytest", "ruff", "tkinter", "IPython", "jupyter"]
if EXTERNAL_CUDA:
    _base_excludes.append("nvidia")

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_base_excludes,
    noarchive=False,
    optimize=0,
)

# Keep drawing_utils, matplotlib and its data. Only skip the runtime hook that
# unconditionally replaces MPLCONFIGDIR with a fresh temporary directory before
# sidecar_main can honor an explicit override or select its persistent cache.
a.scripts = [entry for entry in a.scripts if entry[0] != "pyi_rth_mplconfig"]

if EXTERNAL_CUDA:
    _cuda_dll_prefixes = (
        "cublas",
        "cudnn",
        "cufft",
        "cudart",
        "curand",
        "nvrtc",
        "nvjitlink",
        "nvblas",
    )
    a.binaries = [
        entry
        for entry in a.binaries
        if not os.path.basename(entry[0]).lower().startswith(_cuda_dll_prefixes)
    ]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name=BINARY_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
