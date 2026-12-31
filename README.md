# Portrait Craft

Non-destructive, AI-assisted commercial portrait retouching studio with **built-in 16-bit LibRaw (`rawpy`) RAW decoding**, **WebGL2 60fps real-time darkroom preview**, **3D semantic LUT color matching**, **professional ID photo smart pupil framing & 300 DPI print sheets**, and **standalone Tauri 2 offline desktop packaging**. Powered by a Python 3.12 FastAPI + FastMCP backend, optional **PhotoCraft** multi-layer PSD handoff, optional **darktable** `.xmp` workflow integration, and a React 18 + TypeScript 3-tab desktop UI.

For a full module inventory, API/MCP/CLI reference, model hook specification, and engineering boundaries, see the [Architecture & User Guide](docs/architecture-and-usage.md). For competitive benchmarking against commercial tools and the staged roadmap, see [Commercial Benchmark Roadmap](docs/commercial-benchmark-roadmap.md).

## Download & Offline Desktop Installer

- **End users (Windows, zero Python/Node setup)**: Download the latest standalone `.msi` or `-setup.exe` installer from [GitHub Releases](https://github.com/chenhaolove89/portrait-craft/releases). The installer bundles the frozen Python backend sidecar (`portrait-craft-backend.exe`) with built-in LibRaw RAW decoding and MediaPipe portrait models, and supports **automatic GitHub Release update checks** (with one-click check, dismiss version, and 4-hour startup throttle in the header status dialog).
- **Build an offline installer locally (Windows PowerShell)**:
  ```powershell
  # Build standalone frozen Python sidecar + run --self-test + package Tauri .msi/.exe installer
  .\scripts\build_offline_installer.ps1

  # Or build and smoke-test the sidecar binary only
  .\scripts\build_offline_installer.ps1 -SidecarOnly
  ```
- **Automated GitHub Releases**: Pushing a version tag (e.g. `git tag v0.1.0 && git push origin v0.1.0`) triggers [`.github/workflows/release.yml`](.github/workflows/release.yml) on `windows-latest` to build, verify, hash (`SHA256SUMS.txt`), and publish the standalone installers automatically.

## Core Principles

- **Non-destructive by default**: Original RAW/JPEG/HEIC files are never overwritten. `PathGuard` strictly refuses in-place writes (`output_dir == input_dir` or writing back to source files) and enforces optional `read_roots` / `write_roots` allowlists.
- **Identity & child safety**: Built-in `child_safe` presets forbid liquify/face/body reshaping and cap `skin_smoothing` at `0.35` and `fine_wrinkle_removal` / `smile_line_sculpt` at `0.45`, preserving freckles, pores, and natural anatomy.
- **Multi-stage layered handoff**: Pipelines assemble layered `.psd` documents (including independent `Portrait Retouch & Skin`, optional 50%-gray `SoftLight` dodge & burn, and final color-grade layers) alongside 8/16-bit sRGB `.jpg`/`.png`/`.tiff` exports and native-pixel `*_face_100.jpg` proofs, ready to open in PhotoCraft.
- **Unified Agent & MCP tools**: External MCP clients (Claude Desktop, Cursor, Antigravity, etc.) and the desktop app's native AI agent (OpenAI-compatible or deterministic offline parser) call the exact same `PortraitTools` service.

## Architecture

```text
+------------------------------------------------------------------------------+
|                  Tauri 2 + React 18 + TypeScript Desktop UI                  |
|   图库 (Library): Smart Culling (Burst/100% Eye Loupe/Colors), Multi-Select Sync|
|   精修 (Edit):    WebGL2 60fps Darkroom, 1:1/200% ROI, Auto-Pilot, ID Photos   |
|   交付 (Delivery): Batch & Selection Export, 3D LUT Match, 300DPI Sheets, PSD  |
+-----------------------------+--------------------------+---------------------+
                              | REST + WebSocket         | External MCP Clients
                              v (/jobs, /ws/jobs, /ws/*) | (stdio / streamable-http)
                     +--------+--------+                 v
                     |   FastAPI App   |        +--------+--------+
                     |  & Agent Runner |        | FastMCP Server  |
                     +--------+--------+        +--------+--------+
                              |                          |
                              +------------+-------------+
                                           |
                                           v
                     +---------------------+---------------------+
                     |      Unified Tool Registry (PortraitTools)|
                     | inspect_folder, list_presets, prepare_edit|
                     | retouch_batch, get_job_status,            |
                     | retouch_single, open_in_editor, smart_cull|
                     +---------------------+---------------------+
                                           |
                                           v
                     +---------------------+---------------------+
                     |         Backend Core & JobManager         |
                     |  PathGuard | Presets | Precision Pipeline |
                     |  ID Photo  | Updater | Snapshots | Reviews|
                     |  Delivery  | Tether  | Collaboration      |
                     +-----------+--------------------+----------+
                                 |                    |
               +-----------------+--+              +--+------------------+
               |  ComputeProvider   |              |    Tool Adapters    |
               | - LocalCompute     |              | - RawpyAdapter (built-in)
               | - CloudCompute     |              | - PhotoCraftAdapter |
               +--------------------+              | - DarktableAdapter  |
                                                   | - LightCraftAdapter |
                                                   +---------------------+
```

## Prerequisites (For Running From Source)

> **Out-of-the-box RAW decoding**: Portrait Craft ships with **`rawpy` (LibRaw)** built in for 16-bit linear ProPhoto RAW decoding with $C^1$ highlight shoulder roll-off—**darktable and PhotoCraft are optional enhancements**, not required to launch or retouch RAW/JPEG/HEIC photos.

### 1. Optional External Imaging Tools
- **PhotoCraft** (optional layered `.psd` assembly & external editor handoff):
  - Default CLI path checked on Windows: `%LOCALAPPDATA%\Programs\PhotoCraft\photocraft-cli.exe`
  - Override with `PHOTOCRAFT_CLI=/path/to/photocraft-cli`
- **darktable** (optional external RAW development when `.xmp` sidecars are present):
  - Default CLI path checked on Windows: `%LOCALAPPDATA%\Programs\darktable\bin\darktable-cli.exe`
  - Override with `DARKTABLE_CLI=/path/to/darktable-cli`

### 2. Developer Runtimes (Not Needed for Standalone Release Installers)
- Python `3.12` and [`uv`](https://docs.astral.sh/uv/) (the local AI dependency set intentionally targets 3.12)
- Node.js `>= 20` and `npm`
- Rust toolchain (`cargo`) for Tauri 2 native desktop compilation (automatically prefers a bundled `portrait-craft-backend` sidecar and falls back to `uv run` in dev mode)

## Capabilities Overview

### Local AI Retouching & Precision Engine
- **478-landmark FaceMesh & large-image recovery**: `LocalComputeProvider` runs locally with MediaPipe FaceMesh (with overlapping-tile second pass on large frames to recover small or side-profile faces). If no face is detected, color grading proceeds cleanly and records that local face retouching was skipped.
- **Engineered Retouching v1 & Specialized Portrait Controls**:
  - **Multi-band skin & wrinkle sculpting (`skin_sculpt.py`, `skin.py`, `skin_tone.py`)**: Face-width adaptive 4-band frequency decomposition (`H` micro-pores preserved outside creases, `M_fine` texture-gated dry-line & blemish evening, `M_struct` graduated fold lifting, `L` mid-face lift) paired with 2D principal-curvature **dimple/pear-dimple protection**, CIE LAB **$\text{ITA}^\circ$ adaptive skin whitening & reflectance unification** (`skin_whitening`, `skin_tone_unify`), and makeup/nose-contour preservation shields.
  - **3-way blemish, freckle & mole control (`skin.py`, `oral_and_eyes.py`)**: Independently controls temporary blemishes (`blemish_removal`), freckles/sunspots (`freckle_reduction`), and true moles (`mole_removal`, protected by default), plus sclera eye-redness reduction (`eye_redness_removal` sparing irises/caruncle), 6 optical catchlight templates (`natural`, `crescent`, `octabox`, `ring`, `window`, `dual_dot`), and oral detail refinement (`teeth_gap_fill`, `gummy_smile_reduce`).
  - **3D yaw-compensated facial symmetry & posture (`face_symmetry.py`)**: Balances eye size (`eye_symmetry`) and brow height (`brow_symmetry`) while compensating for 3D head yaw perspective, plus seamless neck-pivoted head tilt leveling (`head_tilt_correct`).
  - **Commercial body & background-locked height sculpting (`body.py`, `body_pro.py`)**: Aligns exposed body skin tone to each person's face, supports `swan_neck`, `trapezius_slim`, `accessory_breast_removal` (with crease cleanup), `shoulder_balance`, and segmented `full_body_height` (48% calves / 34% thighs / 18% waist, 0% head stretch) with bit-exact background-locked warping (`render_background_locked_warp`), alongside `underarm_cleanup` and `clothing_dewrinkle`.
  - **AI Auto-Pilot & 3D Semantic LUT Color Match (`autopilot.py`, `color_match.py`, `luts.py`)**: Face-vs-background luminance scene diagnosis (backlit / overexposed / underexposed / warm indoor / cool shadow) with skin-ridge-anchored Shades-of-Gray white balance and preset recommendation (`POST /api/edit/autopilot`), plus 3D semantic LUT color transfer (`SemanticLut3DColorMatchTransform`) with skin-ellipsoid protection and standard `.cube` LUT library export (`POST /api/color-match/export-lut`).
  - **Professional ID Photo & 300 DPI Print Sheet Suite (`core/id_photo.py`)**: 8 standard 300 DPI ID/visa/corporate specs (one-inch, small/large one-inch, two-inch, small two-inch, CN resident ID, US visa, 4:5 corporate profile), pupil-aligned smart framing with auto-leveling and one-click solid studio backdrops, plus automated maximum-yield 6-inch (4R `1800×1200`) / 5-inch (3R) 300 DPI sRGB print sheet export with exterior cut guides (`GET /api/id-photo/specs`, `POST /api/id-photo/auto-frame`, `POST /api/id-photo/export-sheet`).
  - **WebGL2 Darkroom & AI Model Center** supports interactive previews and 16-bit backend rendering. The personal edition includes the extended model catalog by default. Recommended packs may include weights with usage restrictions. Review each model's license before commercial use. The Model Center verifies downloaded weights with SHA-256 and checks every required file in multi-file models. See the restrictions for [InsightFace SCRFD](https://github.com/deepinsight/insightface#license), [CelebAMask-HQ BiSeNet](https://github.com/yakhyo/face-parsing#license), and [UTKFace ViT](https://susanqq.github.io/UTKFace/).
  - **Quality and efficiency**: Quality uses the models recommended for the selected hardware tier and checks up to two image scales (1280 and 768 pixels) with [YuNet](https://github.com/opencv/opencv_zoo/tree/26cc381e4d2594bb9f47a26eb8fd96c94a13660d/models/face_detection_yunet) when installed. Efficiency favors the standard model set on higher hardware tiers and checks one scale (up to 768 pixels). Both modes use MediaPipe landmarks for retouching.
  - **Surface normals for relighting**: Quality recommends [MoGe-2 ViT-B](https://github.com/microsoft/MoGe/blob/main/docs/onnx.md#pretrained-models) on Pro and Ultra commercial tiers. The standard model set uses MoGe-2 ViT-S.
  - **Dependency Advisory Note**: Runtime `protobuf` is currently constrained to `<5` by upstream `mediapipe` compatibility; upgrading past `protobuf 4.25.x` (GHSA-7gcm-g887-7qv7) requires coordinated verification once a `mediapipe` release supports `protobuf >=5`.
  - **Built-in LibRaw RAW & Format Compatibility**: Decodes camera RAW files (`.arw`, `.cr2`, `.cr3`, `.nef`, `.dng`, `.raf`, `.orf`, `.rw2`) directly via built-in `rawpy` (16-bit linear ProPhoto with highlight shoulder recovery, falling back to `darktable` when `.xmp` sidecars exist), plus 16-bit TIFF/PNG and HEIC/HEIF with full sRGB ICC profile management.

### Presets & 3-Tab Desktop Workbench (`apps/desktop`)
- **Built-in Presets**: 8 presets ranging from lifelike restraint (`natural_family`, `natural_portrait`, `child_safe`, `backlit_warm`) to studio & commercial glamour (`cool_glow_portrait`, `vivid_portrait`, `studio_portrait`, `commercial_portrait` — featuring ITA-adaptive whitening, graduated dimple-safe wrinkle sculpting, makeup protection, crisp 80%+ pore grain, and subtle natural jawline slimming), plus **My presets** library and continuous workbench sliders (`skin_whitening`, `skin_tone_unify`, `fine_wrinkle_removal`, `smile_line_sculpt`, `skin_smoothing`, etc.).
- **图库 (Library)**: Directory or drag-and-drop file/folder import (`POST /inspect/paths`, recursive + companion RAW tracking), **AI 智能选片** (Burst-group view, flat grid, 2–4 candidate **side-by-side eye-sharpness compare**, quick AI filters + 5 color-label pills, one-click strategy apply with full undo, **100% Face & Eye Loupe** panel, and **Send Kept Photos to Edit**), **full manual takeover** (force-override group champion, dismiss/restore AI tags, merge/split burst groups, `P`/`X`/`U`/`1–5`/`6–0`/`←`/`→` speed-culling shortcuts), Ctrl/Cmd/Shift multi-selection, **批量同步参数** 5-category sync (with undo & direct enqueue to delivery), **项目版本** snapshots, **联机热文件夹 (Tether)**, **客户协同选片 (/share/{token})**, and **多人协作** account/project sync.
- **精修 (Edit)**: Neutral `#141518` darkroom canvas, Original / Edited / **interactive wipe-split** / synced side-by-side comparison, hold-`\` view original, mouse-wheel zoom & `Space+drag` pan, **100% / 200% native-resolution WYSIWYG ROI preview** (`full_resolution_roi` + live `color_match` preview + LRU caching), **real-photo preset thumbnail cards (`POST /presets/thumbnails`)**, **cropped face-avatar switcher + $\text{ITA}^\circ$ & `person_id` skin-tone diagnostics**, collapsible filmstrip with edited/rating badges, accordion tool groups (Presets with 4 tier filters, Face Switcher, Skin & ITA Whitening, Wrinkles/Makeup/Details including outer flyaway & underarm/clothing cleanup, Reshape with `child_safe` lock, Color Grading/Subject-Background-Clothing HSL/LUT/ColorMatch/Brushes/Framing), retoucher shortcut overlay (`?`), and double-click / amber-dot reset to the active preset baseline.
- **交付 (Delivery) & 跨图同步**: Batch queue and per-photo selection delivery (`--format jpg|png|tiff`, 8/16-bit, None/LZW/Deflate TIFF) with optional **按人物身份匹配单人参数** and **同场次肤色一致 (`session_tone_consistency`)**, PhotoCraft PSD handoff, **AI 仿色 (Reference Color Match)** with LAB Reinhard transfer, optional histogram matching, skin protection, and foreground/background **region-aware matching (`region_match`)**, plus SHA-256 **交付清单校验**.

### Batch Queue, Reference Color Matching & Engineering Boundaries
```powershell
# Default output goes to sibling folder '<input>_retouched'
uv run portrait-craft batch D:/Photos/SampleShoot --preset natural_family --recursive

# Match exports to a reference image with skin protection and region-aware separation
uv run portrait-craft batch D:/Photos/SampleShoot D:/Exports/Matched --preset vivid_portrait --reference D:/Photos/Reference/final.jpg --match-strength 0.75 --protect-skin

# Apply a desktop-exported recipe JSON with detail pack overrides
uv run portrait-craft batch D:/Photos/Shoot D:/Exports/Shoot --recipe ./cool-glow.json --teeth-whitening --teeth-strength 0.16 --catchlight --catchlight-strength 0.12
```
`ColorMatcher` and `ColorMatchTransform` in `retouch/color_match.py` support both classic Reinhard LAB transfer (`reinhard`) and 3D semantic LUT transfer (`lut_3d`: 257-point luminance quantiles, 3-band split toning, 8-sector hue mapping, skin-ellipsoid protection, and `.cube` export), while preserving a clean boundary for future learned AdaInt LUT models.

## Quickstart & Verification

### Backend Setup & Verification
```powershell
cd backend
uv sync --dev
# Optional: CPU/CUDA PyTorch for offline skin_training & its tests
uv pip install 'torch==2.8.0+cpu' --index https://download.pytorch.org/whl/cpu

uv run ruff check src tests
uv run pytest -v
uv run portrait-craft doctor
```

### CLI Commands
```powershell
# Check local PhotoCraft, darktable, MediaPipe, ONNX hooks, and compute readiness
uv run portrait-craft doctor

# Inspect a source folder without modifying anything
uv run portrait-craft inspect D:\Photos\SampleShoot --recursive

# Run a batch retouch job to a separate output directory
uv run portrait-craft batch D:\Photos\SampleShoot D:\Exports\SampleShoot --preset child_safe --compute local

# Start the FastAPI + WebSocket backend server (default 127.0.0.1:8765)
uv run portrait-craft serve --host 127.0.0.1 --port 8765

# Start the FastMCP server over stdio (with optional path guardrails)
uv run portrait-craft mcp --read-root D:\Photos --write-root D:\Exports

# Run quantifiable objective portrait benchmark & baseline regression check
uv run portrait-craft benchmark D:\Photos\SampleShoot --preset commercial_portrait --session-tone-consistency --json --output D:\Exports\benchmark.json

# Run AI Smart Culling (burst grouping, eye openness, eye sharpness & best pick)
uv run portrait-craft cull D:\Photos\SampleShoot --apply --strategy best_per_burst --json --output D:\Exports\culling_report.json
```

### Desktop UI (`apps/desktop`)
```powershell
cd apps/desktop
npm ci
npm run typecheck
npm test
npm run build
npm run tauri dev
```
Note: `npm run build` also generates the web bundle served by the backend for public `/share/{token}` client review pages.

## External MCP Client Configuration

Example `mcpServers` configuration for stdio clients (Claude Desktop / Cursor / Antigravity):

```json
{
  "mcpServers": {
    "portrait-craft": {
      "command": "uv",
      "args": [
        "--directory",
        "D:/portrait-craft/backend",
        "run",
        "portrait-craft",
        "mcp",
        "--read-root",
        "D:/Photos",
        "--write-root",
        "D:/Exports"
      ]
    }
  }
}
```

## Collaboration, Original Storage & Cloud/Agent Configuration

- **Collaboration & Private Original Storage**: Pass `--collaboration-db D:/PortraitCraftServer/private/collaboration.sqlite3` along with `--object-dir D:/PortraitCraftServer/private/originals` (or `--object-s3-bucket`, `--object-s3-endpoint`, `--object-s3-region`, `--object-s3-prefix` using `boto3`'s standard credential chain; S3 adapter tests currently use a fake client pending live bucket integration). For non-loopback servers, set `PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN` (or `--require-admin-token`) and deploy behind HTTPS.
- **Cloud Compute & LLM Agent (Optional)**:
  - `PORTRAIT_CRAFT_CLOUD_URL` / `PORTRAIT_CRAFT_CLOUD_TOKEN`: Remote `CloudComputeProvider` endpoint and bearer token.
  - `PORTRAIT_CRAFT_AGENT_BASE_URL` / `PORTRAIT_CRAFT_AGENT_API_KEY` / `PORTRAIT_CRAFT_AGENT_MODEL`: Optional OpenAI-compatible LLM endpoint for the in-app AI agent (falls back to deterministic offline bilingual intent routing when unset).
- **Offline Skin Training (`skin_training/`)**: Experimental paired training & native-pixel evaluation pipeline. See [Skin Training & Results](docs/skin-model/README.md) for dataset prep, RTX 2080 benchmark findings, and why production keeps engineered v1 retouching.

## License & Model Weight Separation

- All source code in this repository is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).
- **Model assets**: FaceMesh and person-segmentation models are supplied by the pinned `mediapipe==0.10.21` wheel. Optional local models (`pose_landmarker_full.task`, `selfie_multiclass_256x256.tflite`) and external ONNX/PyTorch weights are excluded from Git history (`.gitignore`). See the [MediaPipe model manifest](backend/src/portrait_craft/models/README.md) and [`NOTICE.md`](backend/src/portrait_craft/models/NOTICE.md) for official download URLs, SHA-256 checksums, and licenses.
