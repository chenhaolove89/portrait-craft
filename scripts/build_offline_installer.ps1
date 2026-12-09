[CmdletBinding()]
param(
    [switch]$SidecarOnly,
    [switch]$SkipSelfTest,
    [string]$TargetTriple = ""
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
Write-Host "==> Building standalone Python sidecar binary via PyInstaller..." -ForegroundColor Cyan

New-Item -ItemType Directory -Force -Path $TauriBinariesDir | Out-Null

Push-Location $BackendDir
try {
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
