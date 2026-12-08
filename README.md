# Portrait Craft

Non-destructive, AI-assisted batch portrait retouching studio built around **PhotoCraft** (multi-layer PSD composition) and **darktable** (16-bit RAW development), featuring a Python 3.12 FastAPI + FastMCP backend, pluggable local/cloud compute providers, a unified tool registry shared between external MCP clients and an in-app AI agent, and a Tauri 2 + React 18 + TypeScript 3-tab desktop studio UI.

For a full module inventory, API/MCP/CLI reference, model hook specification, and engineering boundaries, see the [Architecture & User Guide](docs/architecture-and-usage.md). For competitive benchmarking against commercial tools and the staged roadmap, see [Commercial Benchmark Roadmap](docs/commercial-benchmark-roadmap.md).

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
|   精修 (Edit):    1:1/200% WYSIWYG ROI, ITA Face Cards, Live ColorMatch, Shortcuts|
|   交付 (Delivery): Batch & Selection Export, Color Match, Proofs, PSD        |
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
                     |  Delivery | Tether | Snapshots | Reviews  |
                     |  Collaboration (SQLite + Local/S3 Store)  |
                     +-----------+--------------------+----------+
                                 |                    |
               +-----------------+--+              +--+------------------+
               |  ComputeProvider   |              |    Tool Adapters    |
               | - LocalCompute     |              | - PhotoCraftAdapter |
               | - CloudCompute     |              | - DarktableAdapter  |
               +--------------------+              | - LightCraftAdapter |
                                                   +---------------------+
```

## Prerequisites

### 1. Local Imaging Tools
- **PhotoCraft** (layered PSD engine & editor):
  - Default CLI path checked on Windows: `C:\Users\陈浩\AppData\Local\Programs\PhotoCraft\photocraft-cli.exe`
  - Override with `PHOTOCRAFT_CLI=/path/to/photocraft-cli`
- **darktable** (RAW 16-bit TIFF development):
  - Default CLI path checked on Windows: `%LOCALAPPDATA%\Programs\darktable\bin\darktable-cli.exe`
  - Override with `DARKTABLE_CLI=/path/to/darktable-cli`

### 2. Runtimes
- Python `3.12` and [`uv`](https://docs.astral.sh/uv/) (the local AI v1 dependency set intentionally targets 3.12)
- Node.js `>= 20` and `npm`
- Rust toolchain (`cargo`) for Tauri 2 native desktop compilation (with automatic backend detection/autostart in `src-tauri`)

## Capabilities Overview

### Local AI Retouching & Precision Engine
- **478-landmark FaceMesh & large-image recovery**: `LocalComputeProvider` runs locally with MediaPipe FaceMesh (with overlapping-tile second pass on large frames to recover small or side-profile faces). If no face is detected, color grading proceeds cleanly and records that local face retouching was skipped.
- **Engineered Retouching v1 & Specialized Portrait Controls**:
  - **Multi-band skin & wrinkle sculpting (`skin_sculpt.py`, `skin.py`, `skin_tone.py`)**: Face-width adaptive 4-band frequency decomposition (`H` micro-pores preserved outside creases, `M_fine` texture-gated dry-line & blemish evening, `M_struct` graduated fold lifting, `L` mid-face lift) paired with 2D principal-curvature **dimple/pear-dimple protection**, CIE LAB **$\text{ITA}^\circ$ adaptive skin whitening & reflectance unification** (`skin_whitening`, `skin_tone_unify`), and makeup/nose-contour preservation shields.
  - **Blemish removal & texture-preserving inpaint**: Removes temporary spots while protecting dark moles (`skin.py` adapts safely across skin tones) and reconstructs surrounding skin pore grain (`inpaint.py`).
  - **Portrait specials (`portrait_specials.py`)**: Highlight-protected specular **shine removal**, lower-eyeshadow-safe tear-trough & crow's-feet **eye-bag & dark-circle reduction**, and graduated **nasolabial / outer laugh-bracket fold softening** (softening primary structural grooves gently while clearing fine dry creases and sparing detected dimples).
  - **Neutral-gray skin evening (`skin_layers.py`)**: Native-resolution low-frequency Soft Light correction applied post-blemish, plus optional hidden 50%-gray Soft Light layer export inside PhotoCraft PSDs.
  - **Body skin tone matching, underarm & clothing cleanup**: Aligns exposed body skin tone to each person's face, supports body smoothing/evenness plus explicit adult pose geometry controls via MediaPipe Pose, and adds `underarm_cleanup` (shadow softening around raised arms without distorting straight background structures) alongside `clothing_dewrinkle` (mid-frequency crease smoothing inside semantic clothing mattes that preserves sharp prints, logos, and buttons 100%).
  - **Conservative & outer detail pack**: Independent inner & outer-silhouette flyaway cleanup (`--flyaway-removal`, `outer_flyaway_removal` clearing isolated sky/background stray strands with background-normalized patching while keeping `child_safe` conservative), visible-teeth whitening, and catchlight enhancement (`--teeth-whitening`, `--catchlight`).
  - **Cross-photo session identity consistency (`retouch/identity.py`)**: Pure local zero-weight 478-landmark phase-encoded proportions + high-pass aligned appearance embeddings + Hungarian 1-to-1 clustering to track `person_id` across swapped-position group shots, remap `face_edits` by person identity, and gently converge cross-exposure skin tone drift (`session_tone_consistency`) in batches/deliveries.
  - **AI Smart Culling (`culling/ai_cull.py`)**: Pure local MediaPipe 478-point eye openness (pose-compensated EAR + pupil contrast across multi-person groups), eye-targeted native-pixel focus sharpness (Tenengrad + Laplacian on eye ROIs, immune to shallow-DoF background bokeh), smile/awkward-mouth/iris-gaze scoring, EXIF + perceptual hash + color-histogram burst grouping with best-pick ranking, native-pixel `/api/culling/eye-crop` loupe streaming, and reversible one-click strategy apply.
  - **Under-eye & per-person lighting**: Roll-angle-aware under-eye brightening, eye white/lip/eyebrow feature refinement, and independent per-face overrides (`face_edits`, indexed left-to-right `0..31`).
- **Optional ONNX Hooks (`PORTRAIT_CRAFT_MODELS_DIR`)**: Discovers `birefnet_matting.json` (BiRefNet/MODNet high-res person matting) and `lama_inpaint.json` (LaMa ONNX inpainting) when configured with user-supplied weights; otherwise falls back seamlessly to built-in MediaPipe + texture-preserving OpenCV stages.
- **Format & Color Compatibility**: Reads 16-bit darktable TIFF / 16-bit PNG / float32 sRGB, plus HEIC/HEIF including containers misnamed as `.jpg` (detected via magic bytes / `pillow_heif`, with corrupt-ICC fallback). Converts embedded ICC profiles and DCF R03 Adobe RGB JPEGs to sRGB and embeds sRGB ICC profiles on exports and proofs.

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
`ColorMatcher` and `ColorMatchTransform` in `retouch/color_match.py` define the replacement boundary for a future learned AdaInt LUT. The current baseline transfers global or foreground/background LAB statistics, not semantic relighting, local contrast, or commercial spatially adaptive models (such as 像素蛋糕).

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
