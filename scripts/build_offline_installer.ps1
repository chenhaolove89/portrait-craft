[CmdletBinding()]
param(
    [switch]$SidecarOnly,
    [switch]$SkipSelfTest,
    [ValidateSet("personal", "commercial")]
    [string]$Edition = "personal",
    [switch]$ThinClient,
    [ValidateSet("local_sidecar", "lan_server", "cloud_saas")]
    [string]$BackendMode = "local_sidecar",
    [string]$BackendUrl = "",
    [switch]$BuildAllCommercialThin,
    [string]$TargetTriple = "",
    [ValidateSet("auto", "cuda", "directml")]
    [string]$GpuBackend = "auto"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendDir = Join-Path $RepoRoot "backend"
$DesktopDir = Join-Path $RepoRoot "apps\desktop"
$TauriBinariesDir = Join-Path $DesktopDir "src-tauri\binaries"
$TauriResourcesDir = Join-Path $DesktopDir "src-tauri\resources"
$TauriNvidiaResourcesDir = Join-Path $TauriResourcesDir "nvidia"
$TauriCudaArchivePath = Join-Path $TauriResourcesDir "cuda-runtime.zip"
$TauriCudaManifestPath = Join-Path $TauriResourcesDir "cuda-runtime.zip.manifest.json"
$SpecPath = Join-Path $BackendDir "portrait_craft_sidecar.spec"
$BuildEditionLockPath = Join-Path $BackendDir "src\portrait_craft\_build_edition.py"

function Resolve-EditionConfigFile {
    param([string]$Ed, [string]$Mode)
    if ($Ed -ne "commercial") {
        return "src-tauri/tauri.edition.personal.conf.json"
    }
    if ($Mode -eq "lan_server") {
        return "src-tauri/tauri.edition.commercial-lan.conf.json"
    }
    if ($Mode -eq "cloud_saas") {
        return "src-tauri/tauri.edition.commercial-cloud.conf.json"
    }
    return "src-tauri/tauri.edition.commercial.conf.json"
}

function Invoke-ThinClientBuild {
    param(
        [string]$Ed,
        [string]$Mode,
        [string]$ApiUrl,
        [string]$StageOutDir = ""
    )
    $CfgFile = Resolve-EditionConfigFile -Ed $Ed -Mode $Mode
    Write-Host "==> Building lightweight thin client | Edition=$Ed | BackendMode=$Mode | Config=$CfgFile" -ForegroundColor Cyan
    Push-Location $DesktopDir
    try {
        $env:VITE_EDITION = $Ed
        $env:VITE_BACKEND_MODE = $Mode
        if ($ApiUrl) {
            $env:VITE_API_BASE_URL = $ApiUrl
        } else {
            Remove-Item Env:VITE_API_BASE_URL -ErrorAction SilentlyContinue
        }
        & npx tauri build --config $CfgFile
        if ($LASTEXITCODE -ne 0) {
            throw "Thin client Tauri build failed ($Ed / $Mode) with exit code $LASTEXITCODE."
        }
    }
    finally {
        Remove-Item Env:VITE_EDITION -ErrorAction SilentlyContinue
        Remove-Item Env:VITE_BACKEND_MODE -ErrorAction SilentlyContinue
        Remove-Item Env:VITE_API_BASE_URL -ErrorAction SilentlyContinue
        Pop-Location
    }
    if ($StageOutDir) {
        New-Item -ItemType Directory -Force -Path $StageOutDir | Out-Null
        $BundleDir = Join-Path $DesktopDir "src-tauri\target\release\bundle"
        $Files = Get-ChildItem -Path $BundleDir -Recurse -File -Include *.msi, *.exe
        foreach ($f in $Files) {
            Copy-Item -Path $f.FullName -Destination (Join-Path $StageOutDir $f.Name) -Force
        }
    }
}

if ($BuildAllCommercialThin) {
    $StageDir = Join-Path $RepoRoot "release-commercial-thin"
    Write-Host "==> Building ALL commercial thin client packages (LAN 5090 + Cloud SaaS)..." -ForegroundColor Cyan
    Invoke-ThinClientBuild -Ed "commercial" -Mode "lan_server" -ApiUrl "" -StageOutDir $StageDir
    Invoke-ThinClientBuild -Ed "commercial" -Mode "cloud_saas" -ApiUrl $BackendUrl -StageOutDir $StageDir
    Write-Host "==> All commercial thin client packages staged in: $StageDir" -ForegroundColor Green
    Get-ChildItem $StageDir
    exit 0
}

$EditionConfigFile = Resolve-EditionConfigFile -Ed $Edition -Mode $BackendMode
Write-Host "==> Edition: $Edition | BackendMode: $BackendMode | ThinClient: $ThinClient" -ForegroundColor Cyan

if ($ThinClient) {
    $ResolvedThinMode = if ($BackendMode -eq "local_sidecar") { "lan_server" } else { $BackendMode }
    Invoke-ThinClientBuild -Ed $Edition -Mode $ResolvedThinMode -ApiUrl $BackendUrl
    Write-Host "==> Lightweight $Edition ($ResolvedThinMode) thin client installer build completed!" -ForegroundColor Green
    exit 0
}

if (-not $TargetTriple) {
    $rustcInfo = & rustc -vV
    if ($LASTEXITCODE -ne 0) {
        throw "rustc -vV failed; install Rust toolchain or pass -TargetTriple explicitly."
    }
    $hostLine = $rustcInfo | Where-Object { $_ -like "host:*" } | Select-Object -First 1
    if (-not $hostLine) {
        throw "Could not parse host target triple from rustc -vV."
    }
    $TargetTriple = ($hostLine -replace "^host:\s*", "").Trim()
}

$IsWindowsTarget = $TargetTriple -like "*windows*"
$ExeExt = if ($IsWindowsTarget) { ".exe" } else { "" }
$BinaryBaseName = "portrait-craft-backend-$TargetTriple"
$TargetBinaryPath = Join-Path $TauriBinariesDir "$BinaryBaseName$ExeExt"

Write-Host "==> Target triple: $TargetTriple" -ForegroundColor Cyan
Write-Host "==> Ensuring Apache-2.0 MediaPipe foundation models are bundled..." -ForegroundColor Cyan

$FoundationModelsDir = Join-Path $BackendDir "src\portrait_craft\models"
New-Item -ItemType Directory -Force -Path $FoundationModelsDir | Out-Null

$FoundationAssets = @(
    @{
        Name   = "pose_landmarker_full.task"
        Url    = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
        Sha256 = "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad"
    },
    @{
        Name   = "selfie_multiclass_256x256.tflite"
        Url    = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
        Sha256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
    },
    @{
        Name   = "face_landmarker.task"
        Url    = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
        Sha256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    },
    @{
        Name   = "hand_landmarker.task"
        Url    = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        Sha256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
    },
    @{
        Name   = "hair_segmenter.tflite"
        Url    = "https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/latest/hair_segmenter.tflite"
        Sha256 = "2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84"
    }
)

foreach ($asset in $FoundationAssets) {
    $destPath = Join-Path $FoundationModelsDir $asset.Name
    $needsDownload = $true
    if (Test-Path $destPath) {
        $existingHash = (Get-FileHash -Path $destPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($existingHash -eq $asset.Sha256) {
            Write-Host "    [OK] $($asset.Name) verified." -ForegroundColor DarkGreen
            $needsDownload = $false
        }
    }
    if ($needsDownload) {
        Write-Host "    Downloading $($asset.Name) from Google MediaPipe CDN..." -ForegroundColor Yellow
        $partPath = "$destPath.part"
        Invoke-WebRequest -Uri $asset.Url -OutFile $partPath -UseBasicParsing
        $actualHash = (Get-FileHash -Path $partPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $asset.Sha256) {
            Remove-Item -Force $partPath -ErrorAction SilentlyContinue
            throw "SHA-256 mismatch for $($asset.Name): expected $($asset.Sha256), got $actualHash"
        }
        Move-Item -Force $partPath $destPath
        Write-Host "    [OK] $($asset.Name) downloaded and verified." -ForegroundColor Green
    }
}

Write-Host "==> Building standalone Python sidecar binary via PyInstaller..." -ForegroundColor Cyan

New-Item -ItemType Directory -Force -Path $TauriBinariesDir | Out-Null

$ResolvedGpu = $GpuBackend
if ($ResolvedGpu -eq "auto") {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $ResolvedGpu = "cuda"
    } else {
        $ResolvedGpu = "cuda"
    }
}

$TelemetryDefaultsPath = Join-Path $BackendDir "src\portrait_craft\core\telemetry_defaults.json"
$PrepareTelemetryScript = Join-Path $RepoRoot "scripts\prepare_telemetry_defaults.py"
$TelemetryInjectedByBuild = $false

Push-Location $BackendDir
try {
    Write-Host "==> Configuring sidecar GPU runtime backend: $ResolvedGpu" -ForegroundColor Cyan
    if ($ResolvedGpu -eq "directml") {
        & uv pip install --reinstall onnxruntime-directml
    } else {
        & uv sync --extra cuda
    }
    if ($env:PORTRAIT_CRAFT_TELEMETRY_KEY) {
        & uv run python $PrepareTelemetryScript --output $TelemetryDefaultsPath
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to prepare build-time telemetry defaults."
        }
        $TelemetryInjectedByBuild = (Test-Path $TelemetryDefaultsPath)
    }
    $env:PORTRAIT_CRAFT_SIDECAR_NAME = $BinaryBaseName
    $env:PORTRAIT_CRAFT_EDITION = $Edition
    if ($Edition -eq "commercial") {
        Set-Content -Path $BuildEditionLockPath -Value 'LOCKED_EDITION = "commercial"' -Encoding UTF8
    }
    if ($ResolvedGpu -eq "cuda") {
        $env:PORTRAIT_CRAFT_EXTERNAL_CUDA = "1"
    }
    & uv run --with pyinstaller pyinstaller `
        --noconfirm `
        --clean `
        --distpath $TauriBinariesDir `
        $SpecPath
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller sidecar build failed with exit code $LASTEXITCODE."
    }
}
finally {
    if ($TelemetryInjectedByBuild) {
        Remove-Item -Force $TelemetryDefaultsPath -ErrorAction SilentlyContinue
    }
    Remove-Item Env:PORTRAIT_CRAFT_SIDECAR_NAME -ErrorAction SilentlyContinue
    Remove-Item Env:PORTRAIT_CRAFT_EXTERNAL_CUDA -ErrorAction SilentlyContinue
    Remove-Item Env:PORTRAIT_CRAFT_EDITION -ErrorAction SilentlyContinue
    Remove-Item -Force $BuildEditionLockPath -ErrorAction SilentlyContinue
    Pop-Location
}

if (Test-Path $TauriNvidiaResourcesDir) {
    Remove-Item -Recurse -Force $TauriNvidiaResourcesDir
}

if ($ResolvedGpu -eq "cuda") {
    Write-Host "==> Packaging external NVIDIA CUDA 12 / cuDNN 9 runtime archive for Tauri resources..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $TauriResourcesDir | Out-Null
    Push-Location $BackendDir
    try {
        $PackScript = @'
import concurrent.futures
import json
import lzma
import os
import pathlib
import sys
import time
import zipfile

venv_nvidia = pathlib.Path(".venv/Lib/site-packages/nvidia").resolve()
archive_path = pathlib.Path(sys.argv[1]).resolve()
manifest_path = pathlib.Path(sys.argv[2]).resolve()

stage_map = {
    "cublas": ["cublas64_12.dll", "cublasLt64_12.dll"],
    "cuda_runtime": ["cudart64_12.dll"],
    "cudnn": ["*.dll"],
    "cufft": ["cufft64_11.dll"],
}

files: list[tuple[pathlib.Path, str]] = []
for pkg, patterns in stage_map.items():
    src_bin = venv_nvidia / pkg / "bin"
    if not src_bin.is_dir():
        raise SystemExit(f"Expected CUDA wheel runtime directory missing: {src_bin}")
    matched: list[pathlib.Path] = []
    for pat in patterns:
        matched.extend(sorted(src_bin.glob(pat)))
    seen = set()
    for f in matched:
        if f.is_file() and f not in seen:
            seen.add(f)
            rel = f.relative_to(venv_nvidia).as_posix()
            files.append((f, rel))

if not files:
    raise SystemExit(f"No CUDA runtime DLLs found under {venv_nvidia}")

expected_manifest = [
    {"rel": rel, "size": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns}
    for f, rel in files
]

if archive_path.is_file() and manifest_path.is_file():
    try:
        if json.loads(manifest_path.read_text(encoding="utf-8")) == expected_manifest:
            size_mb = archive_path.stat().st_size / 1048576
            print(f"    [OK] Reusing cached CUDA runtime archive: {archive_path} ({size_mb:.1f} MiB)")
            raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        pass

raw_bytes = sum(f.stat().st_size for f, _ in files)
print(f"    Compressing {len(files)} CUDA/cuDNN DLLs ({raw_bytes / 1048576:.1f} MiB) with parallel LZMA...")
t0 = time.perf_counter()

def compress_one(item: tuple[pathlib.Path, str]) -> tuple[str, bytes]:
    src, rel = item
    return f"{rel}.xz", lzma.compress(src.read_bytes(), format=lzma.FORMAT_XZ, preset=3)

workers = min(max(os.cpu_count() or 4, 2), 8, len(files))
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    compressed = list(ex.map(compress_one, files))

tmp_archive = archive_path.with_suffix(".zip.tmp")
with zipfile.ZipFile(tmp_archive, "w", compression=zipfile.ZIP_STORED) as zf:
    for member_name, payload in compressed:
        zf.writestr(member_name, payload)
os.replace(tmp_archive, archive_path)
manifest_path.write_text(json.dumps(expected_manifest, indent=2), encoding="utf-8")
dt = time.perf_counter() - t0
out_mb = archive_path.stat().st_size / 1048576
print(f"    [OK] Built CUDA runtime archive: {archive_path} ({out_mb:.1f} MiB in {dt:.1f}s)")
'@
        $PackScript | & uv run python - $TauriCudaArchivePath $TauriCudaManifestPath
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to build CUDA runtime archive."
        }
    }
    finally {
        Pop-Location
    }
}
else {
    Remove-Item -Force $TauriCudaArchivePath -ErrorAction SilentlyContinue
    Remove-Item -Force $TauriCudaManifestPath -ErrorAction SilentlyContinue
}

if (-not (Test-Path $TargetBinaryPath)) {
    throw "Expected sidecar binary not found at: $TargetBinaryPath"
}

$SidecarSizeMB = [math]::Round((Get-Item $TargetBinaryPath).Length / 1MB, 1)
Write-Host "==> Sidecar built: $TargetBinaryPath ($SidecarSizeMB MiB)" -ForegroundColor Green

if (-not $SkipSelfTest) {
    Write-Host "==> Running sidecar --self-test smoke verification..." -ForegroundColor Cyan
    $TempDataDir = Join-Path ([System.IO.Path]::GetTempPath()) "portrait-craft-sidecar-selftest"
    $SelfTestReportPath = Join-Path $TempDataDir "self-test-report.json"
    $SavedTelUrl = $env:PORTRAIT_CRAFT_TELEMETRY_URL
    $SavedTelKey = $env:PORTRAIT_CRAFT_TELEMETRY_KEY
    try {
        New-Item -ItemType Directory -Force -Path $TempDataDir | Out-Null
        if ($ResolvedGpu -eq "cuda") {
            $env:PORTRAIT_CRAFT_CUDA_ARCHIVE = $TauriCudaArchivePath
            $env:PORTRAIT_CRAFT_DATA_DIR = $TempDataDir
        }
        Remove-Item Env:PORTRAIT_CRAFT_TELEMETRY_URL -ErrorAction SilentlyContinue
        Remove-Item Env:PORTRAIT_CRAFT_TELEMETRY_KEY -ErrorAction SilentlyContinue
        # Sidecar is built with console=False (Windows GUI subsystem), so PowerShell `&` returns
        # immediately without waiting or capturing stdout. Use Start-Process -Wait + --self-test-out.
        $SelfTestArgs = @(
            "--self-test",
            "--data-dir", "`"$TempDataDir`"",
            "--self-test-out", "`"$SelfTestReportPath`""
        )
        $SelfTestProc = Start-Process -FilePath $TargetBinaryPath -ArgumentList $SelfTestArgs -Wait -PassThru -NoNewWindow
        if ($SelfTestProc.ExitCode -ne 0) {
            $SidecarLogPath = Join-Path $TempDataDir "sidecar.log"
            if (Test-Path $SidecarLogPath) {
                Write-Host (Get-Content -Raw -Encoding UTF8 $SidecarLogPath) -ForegroundColor Yellow
            }
            throw "Sidecar --self-test failed with exit code $($SelfTestProc.ExitCode)."
        }
        if (-not (Test-Path $SelfTestReportPath)) {
            $SidecarLogPath = Join-Path $TempDataDir "sidecar.log"
            if (Test-Path $SidecarLogPath) {
                Write-Host (Get-Content -Raw -Encoding UTF8 $SidecarLogPath) -ForegroundColor Yellow
            }
            throw "Sidecar --self-test did not write expected report file: $SelfTestReportPath"
        }
        $SelfTestJson = Get-Content -Raw -Encoding UTF8 $SelfTestReportPath
        Write-Host $SelfTestJson
        $SelfTestObj = $SelfTestJson | ConvertFrom-Json
        if ($SelfTestObj.status -ne "ok") {
            throw "Sidecar --self-test returned non-ok status: $($SelfTestObj.status)"
        }
        if ($TelemetryInjectedByBuild -and (-not $SelfTestObj.telemetry_configured)) {
            throw "Sidecar --self-test failed: bundled telemetry_defaults.json was not loaded."
        }
    }
    finally {
        if ($null -ne $SavedTelUrl) { $env:PORTRAIT_CRAFT_TELEMETRY_URL = $SavedTelUrl }
        if ($null -ne $SavedTelKey) { $env:PORTRAIT_CRAFT_TELEMETRY_KEY = $SavedTelKey }
        Remove-Item Env:PORTRAIT_CRAFT_CUDA_ARCHIVE -ErrorAction SilentlyContinue
        Remove-Item Env:PORTRAIT_CRAFT_DATA_DIR -ErrorAction SilentlyContinue
        Remove-Item -Recurse -Force $TempDataDir -ErrorAction SilentlyContinue
    }
    Write-Host "==> Sidecar --self-test passed." -ForegroundColor Green
}

Write-Host "==> Building embedded Tailscale (tsnet) sidecar binary via Go..." -ForegroundColor Cyan
$TsnetBridgeDir = Join-Path $RepoRoot "native\tsnet-bridge"
$TsnetBinaryBase = "portrait-craft-tsnet-$TargetTriple"
$TsnetTargetPath = Join-Path $TauriBinariesDir "$TsnetBinaryBase$ExeExt"

Push-Location $TsnetBridgeDir
try {
    & go build -trimpath -ldflags="-s -w" -o $TsnetTargetPath ./cmd/portrait-craft-tsnet
    if ($LASTEXITCODE -ne 0) {
        throw "Go tsnet sidecar build failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}

if (-not (Test-Path $TsnetTargetPath)) {
    throw "Expected tsnet sidecar binary not found at: $TsnetTargetPath"
}
Write-Host "==> Embedded Tailscale sidecar built: $TsnetTargetPath" -ForegroundColor Green

if (-not $SkipSelfTest) {
    Write-Host "==> Running tsnet sidecar --self-test smoke verification..." -ForegroundColor Cyan
    & $TsnetTargetPath --self-test
    if ($LASTEXITCODE -ne 0) {
        throw "tsnet sidecar --self-test failed with exit code $LASTEXITCODE."
    }
    Write-Host "==> tsnet sidecar --self-test passed." -ForegroundColor Green
}

if ($SidecarOnly) {
    Write-Host "==> -SidecarOnly specified; skipping Tauri desktop installer build." -ForegroundColor Yellow
    exit 0
}

Write-Host "==> Building Tauri offline desktop installer with bundled externalBin sidecar..." -ForegroundColor Cyan
Push-Location $DesktopDir
try {
    $env:VITE_EDITION = $Edition
    $env:VITE_BACKEND_MODE = "local_sidecar"
    $TauriConfPath = Join-Path $DesktopDir "src-tauri\tauri.conf.json"
    $TauriConf = Get-Content -Raw -Encoding UTF8 $TauriConfPath | ConvertFrom-Json
    $AppVersion = [string]$TauriConf.version
    $HasNonNumericPreRelease = ($AppVersion -match '-(.+)$') -and ($Matches[1] -notmatch '^\d+$')

    $TauriArgs = @("tauri", "build", "--config", $EditionConfigFile, "--config", "src-tauri/tauri.sidecar.conf.json")
    if ($ResolvedGpu -eq "cuda") {
        $TauriArgs += @("--config", "src-tauri/tauri.cuda-resources.conf.json")
    }
    if ($HasNonNumericPreRelease) {
        Write-Host "==> Pre-release version ($AppVersion) detected; using NSIS (-setup.exe) bundle (WiX MSI requires numeric-only prerelease)." -ForegroundColor Yellow
        $TauriArgs += @("--bundles", "nsis")
    }
    & npx @TauriArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Tauri installer build failed with exit code $LASTEXITCODE."
    }
}
finally {
    Remove-Item Env:VITE_EDITION -ErrorAction SilentlyContinue
    Remove-Item Env:VITE_BACKEND_MODE -ErrorAction SilentlyContinue
    Pop-Location
}

Write-Host "==> Offline installer build completed successfully!" -ForegroundColor Green
