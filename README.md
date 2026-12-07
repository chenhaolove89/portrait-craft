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
|   Library: Folder Import, Culling, and Project Versions                     |
|   Retouch: Live Canvas, Before/After, Filmstrip, and Adjustment Tools        |
|   Delivery: Export Settings, Job Queue, Proofs, and PhotoCraft Handoff       |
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

The detail pack's natural teeth whitening sets the global whitening effect when enabled. An explicit per-person whitening setting takes priority for that person, including a strength of zero.

**Vivid Portrait** (`vivid_portrait`) is available in the desktop preset picker. It uses bundled MediaPipe person segmentation to deepen the background and cool its blues while protecting the subjects. Each face gets its own light adjustment, with feathered protection near the eyes and a light lip-color adjustment. Pass `--preset vivid_portrait --compute local` to select this look in the CLI.

Each proof-enabled job writes a full before/after proof and, when faces are detected, a native-pixel `proofs/*_face_100.jpg` with a row for each face. These proofs accompany the JPEG/PNG export and optional PhotoCraft PSD.

On large images, a second pass over overlapping crops helps recover small or side-profile faces missed by the full-frame pass. If FaceMesh still cannot locate a face, the job exports the color grade and records that local retouching was skipped.

The pipeline reads HEIC/HEIF, including HEIC files named `.jpg`. Embedded ICC profiles and DCF Adobe RGB camera JPEGs are converted to sRGB. Exports and proofs include an sRGB ICC profile.

### Editing workbench

Open a photo in **精修** to render its adjustments automatically. The image toolbar has original, edited, and side-by-side views. Use **实时** to pause automatic updates and **刷新预览** to render on demand. **光线** includes a luminance histogram, and **光线** and **色彩** can target the whole image, the subject, the background, or clothing.

**Cool Glow Portrait** (`cool_glow_portrait`) combines the Vivid look with restrained facial shadow and blue-gray background adjustments. Save a recipe in **My presets** to apply the same settings to another batch. Recipe JSON can be imported in the desktop or passed to the CLI.

Use the person selector for independent facial settings. **身体** uses optional local
MediaPipe pose landmarks for skin adjustments and explicit adult geometry controls.
**光线 / 色彩 → 衣物** applies adjustments to the clothing matte from the optional
Selfie Multiclass model. Both models have download instructions and SHA-256 checksums in
the [model manifest](backend/src/portrait_craft/models/README.md).

**色彩 → 全图 → 3D LUT** imports a `.cube` look into the local LUT library
(`.portrait-craft/luts`). **局部** adds source-space brush or eraser strokes for selective
tone adjustments. Each stroke is undoable, and its mask follows crop, flip, and rotation.
The preset library can export multiple recipes with optional brush masks.

The **助手** can preview a recipe from a text request for the selected photo.
Choose **应用调节** to save the reviewed recipe as an edit step.

### High-depth output and selection delivery

The darktable adapter validates 16-bit RGB TIFF before the float32 editing pipeline.
Choose 8- or 16-bit PNG/TIFF in **交付 → 导出设置**. TIFF offers uncompressed, LZW, and Deflate modes.
CLI equivalents include `--format tiff --bit-depth 16 --tiff-compression deflate`.

**图库** supports directory import, ratings, and keep/reject flags. Double-click a photo to enter **精修**.
Use Ctrl/Cmd-click to select individual photos or Shift-click to select a range in the gallery or filmstrip.
**同步参数** copies checked adjustments from the current photo to the selected targets. **撤销上次同步** reverses the batch.
**导出选中** opens delivery for the selected photos. **按选片导出** uses each photo’s saved edits with the format, size, and artifact options from **导出设置**.
**校验交付文件** checks the outputs against the selection delivery manifest.

Client review links share resized previews and collect independent ratings, flags, and comments.
Build the desktop bundle with `npm run build` so the backend can serve the review page.
For a non-loopback server, configure `PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN` and use HTTPS for network access.

Use **项目版本** to save and restore project settings, photo recipes, and culling decisions.
The tether panel watches a capture folder and imports verified copies of newly completed photos.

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

The Portrait controls include **中性灰匀肤** (neutral-gray skin). It uses the existing face mask and applies a low-frequency soft-light correction at the working image's native resolution. The Body controls include **全身肤色统一** (face-to-body skin tone), which matches exposed skin to the same person's face using pose and semantic masks. It requires the [local MediaPipe models](backend/src/portrait_craft/models/README.md).

Both controls default to zero, support per-person and per-photo edits, and use the same render path in preview and 16-bit export. To sync them across photos, use **人像精修** for neutral gray and **肤色** for body tone.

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

## Collaboration and original storage

Enable the optional collaboration service with a persistent SQLite database. Run this from `backend/`:

```powershell
uv run portrait-craft serve --host 127.0.0.1 --port 8765 `
  --collaboration-db D:/PortraitCraftServer/private/collaboration.sqlite3
```

In the desktop **多人协作** panel, initialize an administrator, create participant accounts, and sign in.
A project owner can invite editors and viewers. Editors can share adjustments, local masks,
ratings, flags, and comments. Viewers can read the project and download available originals.
Each shared photo has its own revision. Conflicting edits appear as pending updates and
receiving a peer's adjustments creates an undoable history entry.

The desktop matches photos by the SHA-256 and size of local originals. Reference-color
image paths stay on the workstation where they were selected. Collaborators can select
their own reference and install matching LUT assets in their local LUT library.

With the default loopback server, bootstrap the administrator locally. A server with
review-admin protection requires the configured `X-Review-Admin-Token` for first setup
through `POST /collaboration/bootstrap`. Collaboration sessions use individual bearer tokens.
Use HTTPS for non-loopback clients. The included WebSocket notification service runs within
one application process. Reconnecting clients can replay missed project events.

For private original storage, add `--object-dir D:/PortraitCraftServer/private/originals`,
or select an existing private S3-compatible bucket with `--object-s3-bucket YOUR_PRIVATE_BUCKET`.
The S3 endpoint, region, and key prefix can be configured through
`--object-s3-endpoint`, `--object-s3-region`, and `--object-s3-prefix`. Boto3 uses its standard
credential chain. Keep the original directory and SQLite database outside the web static
directory and back them up together.

The **选择并上传原图** action verifies the received bytes and can attach them to a previously shared
photo with the same fingerprint. The default upload limit is 1 GiB per file, configurable
with `--max-original-bytes`. The built-in private-directory store is covered by upload,
download, migration, and permission tests. S3 adapter tests use a fake client.
Unbound uploads remain in storage pending a retention or cleanup policy.

## Cloud Compute Configuration (Optional)

To route `compute_mode="cloud"` or `hybrid` stages to a remote inference service, configure environment variables (never hardcode tokens):

- `PORTRAIT_CRAFT_CLOUD_URL`: Base URL of the remote inference endpoint
- `PORTRAIT_CRAFT_CLOUD_TOKEN`: Bearer authentication token
- `PORTRAIT_CRAFT_AGENT_BASE_URL` / `PORTRAIT_CRAFT_AGENT_API_KEY` / `PORTRAIT_CRAFT_AGENT_MODEL`: Optional OpenAI-compatible LLM endpoint for the native in-app agent (falls back to a deterministic offline tool-routing parser when unset).

## License & Model Weight Separation

- All source code in this repository is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).
- **Model assets**. The FaceMesh and person-segmentation models are supplied by the pinned MediaPipe wheel. Optional external models use local manifests in the Git-ignored `models/` directory. Keep proprietary binaries and externally licensed model weights separate and follow the licenses for those tools and weights.
- **Local pose and clothing models**. See the [MediaPipe model manifest](backend/src/portrait_craft/models/README.md) for official download sources, checksums, and attribution.
