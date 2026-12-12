# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the standalone Portrait Craft Tauri sidecar backend."""

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

SPEC_DIR = Path(SPECPATH).resolve()
SRC_DIR = SPEC_DIR / "src"
ENTRY_SCRIPT = SRC_DIR / "portrait_craft" / "sidecar_main.py"
BINARY_NAME = os.environ.get("PORTRAIT_CRAFT_SIDECAR_NAME", "portrait-craft-backend")

datas = []
binaries = []
hiddenimports = [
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
    "portrait_craft.core.id_photo",
    "portrait_craft.adapters.camera_profiles",
    "portrait_craft.adapters.rawpy_decoder",
    "portrait_craft.ai_runtime.cuda_loader",
    "onnxruntime",
    "onnxruntime.capi.onnxruntime_pybind11_state",
]

for pkg in ("mediapipe", "rawpy", "imagecodecs", "pillow_heif", "cv2", "onnxruntime", "portrait_craft"):
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas.extend(pkg_datas)
        binaries.extend(pkg_bins)
        hiddenimports.extend(pkg_hidden)
    except Exception:
        datas.extend(collect_data_files(pkg))
        binaries.extend(collect_dynamic_libs(pkg))

# Bundle NVIDIA CUDA 12 / cuDNN 9 runtime DLLs when building a native CUDA sidecar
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

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "ruff", "tkinter", "IPython", "jupyter"],
    noarchive=False,
    optimize=0,
)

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
