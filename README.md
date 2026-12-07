# Portrait Craft

Non-destructive, AI-assisted batch portrait retouching studio built around **PhotoCraft** (layered PSD composition) and **darktable** (RAW development), featuring a Python 3.12 FastAPI + FastMCP backend, pluggable local/cloud compute providers, a unified tool registry shared between external MCP clients and an in-app AI agent, and a Tauri 2 + React 18 desktop studio UI.

## Core Principles

- **Non-destructive by default**: Original RAW/JPEG files are never overwritten. `PathGuard` strictly refuses in-place writes (`output_dir == input_dir` or writing back to source files) and enforces optional `read_roots` / `write_roots` allowlists.
- **Identity & child safety**: The built-in presets preserve facial geometry and keep skin texture realistic.
- **Layered handoff**: Pipelines assemble layered `.psd` documents alongside sRGB `.jpg`/`.png` exports and side-by-side before/after comparison proofs, ready to open directly in PhotoCraft.
- **Unified Agent & MCP tools**: External MCP clients (Claude Desktop, Cursor, Antigravity, etc.) and the desktop app's native AI agent call the exact same `PortraitTools` service.

## Architecture

```
+------------------------------------------------------------------------------+
|                         Tauri 2 + React 18 Desktop UI                        |
|   Left: Batch Input, Presets, Compute Mode & Live Job Queue                  |
|   Center: Before/After Proof Viewport & "Open in PhotoCraft"                 |
|   Right: Native Agent Chat Drawer (/ws/agent), Health & MCP Status           |
+-----------------------------+--------------------------+---------------------+
                              | REST + WebSocket         | External MCP Clients
                              v (/jobs, /ws/jobs,        | (stdio / streamable-http)
                     +--------+--------+                 v
                     |   FastAPI App   |        +--------+--------+
                     |  & Agent Runner |        | FastMCP Server  |
                     +--------+--------+        +--------+--------+
                              |                          |
                              +------------+-------------+
                                           |
                                           v
                     +---------------------+---------------------+
                     |       Unified Tool Registry (PortraitTools)|
                     | inspect_folder, list_presets, retouch_batch|
                     | get_job_status, retouch_single, open_in_editor
                     +---------------------+---------------------+
                                           |
                                           v
                     +---------------------+---------------------+
                     |         Backend Core & JobManager         |
                     |  PathGuard | Presets | Pipeline | Jobs    |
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
- Rust toolchain (`cargo`) for Tauri 2 native desktop compilation

### Local AI retouching

`LocalComputeProvider` runs on the workstation. MediaPipe FaceMesh supplies 478 landmarks per face (468 when iris refinement is disabled), and OpenCV handles small blemish candidates, skin texture, and light shaping.

The Portrait detail pack adds independent flyaway-removal, teeth-whitening, and catchlight controls to the workbench and recipe JSON. Built-in presets keep flyaway cleanup conservative and leave teeth whitening and catchlight enhancement off; the CLI can opt in with `--teeth-whitening --teeth-strength 0.16 --catchlight --catchlight-strength 0.12`. Flyaway cleanup is similarly controlled with `--flyaway-removal/--no-flyaway-removal` and `--flyaway-strength`.

**Vivid Portrait** (`vivid_portrait`) is available in the desktop preset picker. It uses bundled MediaPipe person segmentation to deepen the background and cool its blues while protecting the subjects. Each face gets its own light adjustment, with feathered protection near the eyes and a light lip-color adjustment. Pass `--preset vivid_portrait --compute local` to select this look in the CLI.

Each proof-enabled job writes a full before/after proof and, when faces are detected, a native-pixel `proofs/*_face_100.jpg` with a row for each face. These proofs accompany the JPEG/PNG export and optional PhotoCraft PSD.

On large images, a second pass over overlapping crops helps recover small or side-profile faces missed by the full-frame pass. If FaceMesh still cannot locate a face, the job exports the color grade and records that local retouching was skipped.

The pipeline reads HEIC/HEIF, including HEIC files named `.jpg`. Embedded ICC profiles and DCF Adobe RGB camera JPEGs are converted to sRGB. Exports and proofs include an sRGB ICC profile.

### Editing workbench

Select a photo from the inspected folder and click **Preview** to check an adjustment before running the batch. The workbench includes portrait strengths, exposure and levels, a five-point tone curve, white balance and HSL, sharpening, noise reduction, grain, crop, rotation, and export dimensions. Light and Color can target the whole image, the person matte, or the background. The edited preview includes a luminance histogram.

**Cool Glow Portrait** (`cool_glow_portrait`) combines the Vivid look with restrained facial shadow and blue-gray background adjustments. Save a recipe in **My presets** to apply the same settings to another batch. Recipe JSON can be imported in the desktop or passed to the CLI.

```powershell
uv run portrait-craft batch D:/Photos/Shoot D:/Exports/Shoot --recipe ./cool-glow.json
```

JPEG and PNG follow the selected framing and output size. The PSD master retains the full canvas for later edits.

### Batch queue and reference color matching

Run a folder through the complete decode, portrait retouch, color grade, export, PSD, and proof pipeline. Each frame has queued/running/succeeded/failed state; a failed frame is recorded without stopping later frames. The desktop exposes folder inspection, optional recursive scanning, presets, live per-frame status, exports, and proofs. Recursive outputs mirror source subfolders beneath the unified output directory to prevent same-name collisions.

```powershell
# The output defaults to a sibling folder named SampleShoot_retouched.
uv run portrait-craft batch D:/Photos/SampleShoot --preset natural_family --recursive

# Match every export to one reference image after retouching and grading.
uv run portrait-craft batch D:/Photos/SampleShoot D:/Exports/Matched --preset vivid_portrait --reference D:/Photos/Reference/final.jpg --match-strength 0.75 --protect-skin
```

The desktop **AI Color Match** panel accepts the same reference image, 0–100% strength, optional histogram matching, and skin protection. The engineered baseline uses per-channel LAB Reinhard transfer; histogram matching substitutes a global quantile mapping estimated on a bounded preview sample. Reference statistics are prepared once per job and reused. FaceMesh skin masks protect facial skin with feathered edges, and each output records the reference method in its layer plan and job result.

`ColorMatcher` and `ColorMatchTransform` in `retouch/color_match.py` are the replacement boundary for a future learned AdaInt LUT. The current baseline matches global color statistics, not semantic lighting, local contrast, film grain, subject-specific color grading, or the learned spatially adaptive results of commercial tools such as 像素蛋糕. A future AdaInt implementation, trained LUT weights, and semantic/local reference alignment are intentionally not bundled.

## Quickstart

For offline skin-model experiments, see the paired-data preparation, GPU smoke, native-pixel comparison, and data licensing notes. [Skin training and results](docs/skin-model/README.md)

### Backend Setup & Verification

```powershell
cd backend
uv sync --dev
uv run pytest
uv run portrait-craft doctor
```

### CLI Commands

```powershell
# Check local PhotoCraft, darktable, and compute provider readiness
uv run portrait-craft doctor

# Inspect a source folder without modifying anything
uv run portrait-craft inspect D:\Photos\SampleShoot

# Run a batch retouch job to a separate output directory
uv run portrait-craft batch D:\Photos\SampleShoot D:\Exports\SampleShoot --preset child_safe --compute local

# Start the FastAPI + WebSocket backend server (default 127.0.0.1:8765)
uv run portrait-craft serve --host 127.0.0.1 --port 8765

# Start the FastMCP server over stdio (with optional path guardrails)
uv run portrait-craft mcp --read-root D:\Photos --write-root D:\Exports
```

### Desktop UI (`apps/desktop`)

```powershell
cd apps/desktop
npm install
npm run typecheck
npm run build
npm run tauri dev
```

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

## Cloud Compute Configuration (Optional)

To route `compute_mode="cloud"` or `hybrid` stages to a remote inference service, configure environment variables (never hardcode tokens):

- `PORTRAIT_CRAFT_CLOUD_URL`: Base URL of the remote inference endpoint
- `PORTRAIT_CRAFT_CLOUD_TOKEN`: Bearer authentication token
- `PORTRAIT_CRAFT_AGENT_BASE_URL` / `PORTRAIT_CRAFT_AGENT_API_KEY` / `PORTRAIT_CRAFT_AGENT_MODEL`: Optional OpenAI-compatible LLM endpoint for the native in-app agent (falls back to a deterministic offline tool-routing parser when unset).

## License & Model Weight Separation

- All source code in this repository is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).
- **Model assets**. The FaceMesh and person-segmentation models are supplied by the pinned MediaPipe wheel. Optional external models use local manifests in the Git-ignored `models/` directory. Keep proprietary binaries and externally licensed model weights separate and follow the licenses for those tools and weights.
