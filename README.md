English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# Portrait Craft

[![Release](https://img.shields.io/github/v/release/chenhaolove89/portrait-craft)](https://github.com/chenhaolove89/portrait-craft/releases/latest)
[![CI](https://github.com/chenhaolove89/portrait-craft/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chenhaolove89/portrait-craft/actions/workflows/ci.yml)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Portrait Craft is a **local-first, non-destructive portrait editor** for Windows, Apple silicon Macs and Android. Compare frames, retouch each person and export a batch to a separate folder. Automate repeat jobs with the [CLI or MCP server](#engine-and-automation). Android can edit on the device or connect to a desktop for heavier processing.

[Download](https://chenhaolove89.github.io/portrait-craft/#download) · [GitHub Releases](https://github.com/chenhaolove89/portrait-craft/releases) · [Support](SUPPORT.md) · [Contribute](CONTRIBUTING.md)

[![A portrait lit by a window, from the Portrait Craft skin texture film](website/public/assets/window-light.jpg)](website/public/videos/promo-trueskin.mp4)

*Still from the [original film](website/public/videos/promo-trueskin.mp4) with Chinese captions.* If Portrait Craft helps you deliver a shoot, give the repository a star.

## Download

**Client languages** — The desktop and Android packages below are primarily in Simplified Chinese. The website and README are available in English, Simplified Chinese and Japanese. Client translations are in progress.

| Channel on 2027-01-01 | Windows x64 | Apple Silicon | Android arm64 |
| --- | --- | --- | --- |
| [Stable v0.4.1](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.1) | NSIS EXE or MSI | Personal DMG, macOS 14.0+ | APK |
| [Beta v0.4.2-beta.2](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.2-beta.2) | NSIS EXE | Separate release below | APK |
| [Mac Metal preview b7b9d2e4](https://github.com/chenhaolove89/portrait-craft/releases/tag/mac-metal-0.4.2-beta.2-b7b9d2e4) | — | Preview DMG, macOS 14.5+ | — |

- **Windows** — Download one installer. The packaged engine and Go bridge run without a developer toolchain. Check `Get-FileHash .\installer.exe -Algorithm SHA256` against the same release's `SHA256SUMS.txt`, substituting the actual filename.
- **Mac** — Match the [stable DMG](https://github.com/chenhaolove89/portrait-craft/blob/mac-stable-0.4.1/docs/apple-silicon-gpu.md) against `SHA256SUMS_macOS.txt`. For the slider preview, download the DMG and `SHA256SUMS.txt` from the **same Mac Metal release**, run `shasum -a 256 -c SHA256SUMS.txt` in that directory, then drag the app into Applications. Both DMGs are ad hoc signed and lack Developer ID signing and Apple notarization. Stop if the checksum differs or the source cannot be verified. Read the [Mac installation and hardware checks](docs/apple-silicon-gpu.md) before testing.
- **Android** — Choose the versioned `arm64-v8a.apk`, verify its SHA-256 and install on a compatible device. The second APK name in each release is a convenience download. Update both devices together for cross-device editing. Test on copies and back up projects before using a beta.

The [changelog](CHANGELOG.md) tracks development. Source on `main` can include unreleased changes. [Microsoft Store packaging](docs/windows-store.md) is still in preparation.

## From shoot to delivery

| Stage | What you can do |
| --- | --- |
| Organize | Import files or folders, link RAW companions, group bursts, review sharpness and blinks, compare faces, rate picks, save projects and versions. |
| Edit | Decode RAW with rawpy/LibRaw. Combine built-in presets, personal recipes, brush and region masks, face-specific skin and detail controls, lighting, clothing and background adjustments. Use `child_safe` for restricted reshaping and smoothing. |
| Check detail | Compare the original, interactive preview and rendered result. Inspect native-resolution crops before export. Drag previews approximate the final render. Latency varies by image, device and model. |
| Deliver | Synchronize settings across a selection, match a reference, export a 3D LUT, create ID photo sheets or queue JPEG, PNG, TIFF and WebP. Use PNG or TIFF for 16-bit output. Check delivery manifests and recover missing outputs. |
| Connect | Use [Android](apps/mobile/README.md) for mobile projects, USB camera adapters and FTP ingest. Use review links, optional account-based collaboration or a paired desktop for shared work. Test the actual camera, firmware and connection first. |

The desktop app uses a React 18 WebGL2 workbench, a Tauri 2 shell and a Python 3.12 engine. PhotoCraft is optional for layered PSD handoff. darktable is optional for external RAW development with XMP. Set `PHOTOCRAFT_CLI` or `DARKTABLE_CLI` for custom executable paths. The [architecture and usage guide](docs/architecture-and-usage.md) covers the API, presets, storage, CI and system boundaries.

## Models and permissions

This repository builds one open-source [Personal edition](backend/src/portrait_craft/core/edition.py). Personal catalogs, FiveK-related operators and experimental generative routes require compatible hardware, weights, runtimes and appropriate usage rights.

| Source | Contents at `9dbab24` |
| --- | --- |
| [Tracked weights](backend/src/portrait_craft/models/README.md) | 13 ONNX micro-models and one SigLIP 2 IQA head (NPZ), **12,427,805 bytes** in total (11.85 MiB). |
| [MediaPipe foundation assets](backend/src/portrait_craft/retouch/foundation_models.py) | Five additional files fetched and checked by the desktop installer scripts. Source users can install them separately. |
| [Base manifest](backend/src/portrait_craft/ai_runtime/models_manifest.json) | 35 entries tagged `commercial_safe`. |
| [Personal catalog](backend/src/portrait_craft/ai_runtime/personal_models_manifest.json) | 28 entries, including conditional, non-commercial and cloud options. |
| [Extended ONNX catalog](backend/src/portrait_craft/ai_runtime/extended_onnx_manifest.json) | 14 entries tagged `personal_non_commercial`. |

Use the desktop Model Center to check hardware and install a recommended pack. Catalog counts include variants and an overlapping ID. Some entries require multiple files or a separate runtime. Recommended packs may contain restricted weights. On Apple Silicon, the Pro, Pro Max and Ultra quality packs each cover 14 functions, with 12 using MLX and two on CPU in the published preview tests. The GitHub M1 VM had 7 GiB. Validation on physical 16 GB and 32 GB machines remains open.

The repository's code is under [Apache-2.0](LICENSE). Review [third-party terms](THIRD_PARTY_LICENSES.md) and [model notices](backend/src/portrait_craft/models/NOTICE.md) before using or distributing weights. The [paired skin model experiment](docs/skin-model/README.md) is paused.

## Develop from source

Use Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 22 with npm and stable Rust with [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/). Packaging also needs Go as specified in [go.mod](native/tsnet-bridge/go.mod). Start each block at the repository root. Replace sample photo paths with your own.

### Engine and automation

```powershell
cd backend
uv sync --frozen --dev
uv run portrait-craft doctor
uv run portrait-craft inspect D:\Photos\Shoot --recursive
uv run portrait-craft cull D:\Photos\Shoot --apply --strategy best_per_burst --json
uv run portrait-craft batch D:\Photos\Shoot D:\Exports\Shoot --preset natural_family --compute local --format tiff --bit-depth 16
uv run portrait-craft benchmark D:\Photos\Shoot --preset commercial_portrait --json
```

For repeatable edits, use `batch --recipe` with an exported recipe or `--reference` with `--match-strength 0.75 --protect-skin`. Keep exports outside the source directory. For a standalone service or an MCP client, run the appropriate command from `backend`.

```powershell
uv run portrait-craft serve --host 127.0.0.1 --port 8765
uv run portrait-craft mcp --read-root D:\Photos --write-root D:\Exports
```

The desktop shell manages its own backend connection. Standalone `serve` exposes FastAPI and WebSockets. MCP defaults to stdio. See the [CLI and MCP reference](docs/architecture-and-usage.md) for HTTP authentication and a client configuration.

### Desktop and tests

```powershell
cd apps/desktop
npm ci
npm run typecheck
npm test
npm run build
npm run tauri dev
```

For the Python checks used by Linux CI, install the CPU PyTorch wheel **after** syncing and use `--no-sync` for pytest. PyTorch is outside the regular dependency set.

```bash
cd backend
uv sync --frozen --dev
uv run ruff check src tests
uv pip install 'torch==2.8.0+cpu' --index https://download.pytorch.org/whl/cpu
uv run --no-sync pytest -v
```

### Package and build

Install desktop npm dependencies first. The installer scripts download the foundation assets, freeze and test the Python engine, build the tsnet sidecar and invoke Tauri. A network connection is needed during the build.

| Target | From the repository root |
| --- | --- |
| Windows | `pwsh -File scripts/build_offline_installer.ps1`. Add `-SidecarOnly` to stop before packaging. The current prerelease selects NSIS. |
| macOS | `bash scripts/build_offline_installer_macos.sh`. Use `--sidecar-only` for the engines. The dedicated [preview workflow](.github/workflows/mac-preview.yml) handles preview packaging and verification. |
| Android | Follow the [mobile build guide](apps/mobile/README.md) for Android SDK/NDK, tsnet AAR, bridge preparation and signing. |
| Website | `cd website`, then `npm ci`, `npm test` and `npm run build`. Run `npm ci` and `npm run typecheck` separately in [website/worker](website/worker). |

[Release automation](.github/workflows/release.yml) builds Windows and Android on `v*` tags or manual dispatch. [Mac stable](.github/workflows/mac-stable.yml), Mac preview and [standalone APK](.github/workflows/mobile-apk.yml) have separate manual workflows. [Pages](.github/workflows/pages.yml) builds the website with a same-origin release snapshot.

## Optional network services

Local editing can run offline once required assets are available. Model downloads and update checks use the network. Remote editing, review and cloud inference can transmit image data. Use authorized photos and trusted endpoints. Telemetry defaults to off. Opt-in export statistics exclude image content, paths, EXIF and recipes.

- [Cloud GPU slot worker](cloud_worker/README.md) and [Google Cloud deployment](deploy/gcp-gpu-worker/README.md) have different entry points and credentials.
- [Telemetry receiver](deploy/oracle-telemetry/README.md) covers opt-in modes, credentials and data handling.
- The [architecture guide](docs/architecture-and-usage.md) distinguishes local storage from S3-compatible storage, which has only been tested with a fake client here.

## Community

[Get help](SUPPORT.md) · [Report a translation issue](https://github.com/chenhaolove89/portrait-craft/issues/new?template=translation.yml) · [Contribute](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md)

Use the website’s private feedback form for a private follow-up. GitHub issues and shared presets are public. Review names, descriptions, metadata and photo rights before sharing.
