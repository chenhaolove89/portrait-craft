[CmdletBinding()]
param(
    [switch]$SidecarOnly,
    [switch]$SkipSelfTest,
    [string]$TargetTriple = "",
    [ValidateSet("auto", "cuda", "directml")]
    [string]$GpuBackend = "auto"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendDir = Join-Path $RepoRoot "backend"
$DesktopDir = Join-Path $RepoRoot "apps\desktop"
$TauriBinariesDir = Join-Path $DesktopDir "src-tauri\binaries"
$SpecPath = Join-Path $BackendDir "portrait_craft_sidecar.spec"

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

Push-Location $BackendDir
try {
    $ResolvedGpu = $GpuBackend
    if ($ResolvedGpu -eq "auto") {
        if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
            $ResolvedGpu = "cuda"
        } else {
            $ResolvedGpu = "cuda"
        }
    }
    Write-Host "==> Configuring sidecar GPU runtime backend: $ResolvedGpu" -ForegroundColor Cyan
    if ($ResolvedGpu -eq "directml") {
        & uv pip install --reinstall onnxruntime-directml
    } else {
        & uv sync --extra cuda
    }
    $env:PORTRAIT_CRAFT_SIDECAR_NAME = $BinaryBaseName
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
    Remove-Item Env:PORTRAIT_CRAFT_SIDECAR_NAME -ErrorAction SilentlyContinue
    Pop-Location
}

if (-not (Test-Path $TargetBinaryPath)) {
    throw "Expected sidecar binary not found at: $TargetBinaryPath"
}

Write-Host "==> Sidecar built: $TargetBinaryPath" -ForegroundColor Green

if (-not $SkipSelfTest) {
    Write-Host "==> Running sidecar --self-test smoke verification..." -ForegroundColor Cyan
    $TempDataDir = Join-Path ([System.IO.Path]::GetTempPath()) "portrait-craft-sidecar-selftest"
    & $TargetBinaryPath --self-test --data-dir $TempDataDir
    if ($LASTEXITCODE -ne 0) {
        throw "Sidecar --self-test failed with exit code $LASTEXITCODE."
    }
    Remove-Item -Recurse -Force $TempDataDir -ErrorAction SilentlyContinue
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
    & npx tauri build --config src-tauri/tauri.sidecar.conf.json
    if ($LASTEXITCODE -ne 0) {
        throw "Tauri installer build failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}

Write-Host "==> Offline installer build completed successfully!" -ForegroundColor Green
