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
EDITION = os.environ.get("PORTRAIT_CRAFT_EDITION", "personal").strip().lower()
IS_COMMERCIAL_EDITION = EDITION == "commercial"

COMMERCIAL_EXCLUDED_MODULES = [
    "portrait_craft.api.personal_models",
    "portrait_craft.ai_runtime.personal_catalog",
    "portrait_craft.ai_runtime.personal_doctor",
    "portrait_craft.ai_runtime.sdcpp_runner",
    "portrait_craft.retouch.beautygrpo",
    "portrait_craft.retouch.beautygrpo_runtime",
    "portrait_craft.compute.beautygrpo_preview",
]

COMMERCIAL_EXCLUDED_DATA_FILES = frozenset(
    {
        "extended_onnx_manifest.json",
        "personal_models_manifest.json",
        "pc_fivek_adaptive_3dlut_v1.onnx",
        "pc_nafnet_face_sculpt_v1.onnx",
        "pc_nafnet_dewrinkle_v1.onnx",
        "pc_skin_lesion_seg_v1.onnx",
        "pc_pair_param_regressor_v1.onnx",
        "pc_neural_dehaze_v1.onnx",
        "pc_horizon_upright_v1.onnx",
    }
)

datas = []
binaries = []
if sys.platform == "darwin" and platform.machine() == "arm64":
    metal_lib = SPEC_DIR / "build" / "apple-metal" / "libPortraitCraftMetal.dylib"
    binaries.append((str(metal_lib), "portrait_craft/core"))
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

if IS_COMMERCIAL_EDITION:
    hiddenimports = [
        mod
        for mod in hiddenimports
        if not any(
            mod == blocked or mod.startswith(f"{blocked}.")
            for blocked in COMMERCIAL_EXCLUDED_MODULES
        )
    ]
    datas = [
        entry
        for entry in datas
        if os.path.basename(entry[0]).lower() not in COMMERCIAL_EXCLUDED_DATA_FILES
    ]

_base_excludes = ["pytest", "ruff", "tkinter", "IPython", "jupyter"]
if EXTERNAL_CUDA:
    _base_excludes.append("nvidia")
if IS_COMMERCIAL_EDITION:
    _base_excludes.extend(COMMERCIAL_EXCLUDED_MODULES)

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

if IS_COMMERCIAL_EDITION:
    a.datas = [
        entry
        for entry in a.datas
        if os.path.basename(entry[0]).lower() not in COMMERCIAL_EXCLUDED_DATA_FILES
    ]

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
