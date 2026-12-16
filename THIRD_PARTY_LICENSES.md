# Third-Party Open Source & Model Notices (Commercial Distribution)

This notice accompanies commercial distributions of **Portrait Craft Commercial** (desktop thin client and standalone commercial backend / Docker images).

All components listed below are permissively licensed or dynamically linked in compliance with their respective licenses. **No non-commercial, CC-BY-NC, academic-research-only, or MIT-Adobe FiveK-derived weights are included or enabled in Commercial Edition.**

---

## 1. Weak-Copyleft Dynamically Linked Imaging Libraries (LGPL / CDDL)

The following imaging decoders are used strictly via dynamic linking (`.so` / `.dll` / `.pyd`) so users may replace or relink the underlying shared libraries in accordance with LGPL/CDDL obligations:

| Component | Python / Native Binding | Upstream License | Source / Project URL |
| :--- | :--- | :--- | :--- |
| **LibRaw** | `rawpy` (MIT wrapper) | **LGPL-2.1-only OR CDDL-1.0** (dual-licensed; Commercial Edition elects CDDL-1.0 / dynamic LGPL-2.1 compliance) | https://www.libraw.org/ / https://github.com/LibRaw/LibRaw |
| **libheif** | `pillow-heif` (BSD-3-Clause wrapper) | **LGPL-3.0-or-later** (dynamically linked shared library) | https://github.com/strukturag/libheif |

> **Relinking & Source Offer**: Unmodified upstream source archives for the bundled `LibRaw` and `libheif` versions are publicly available from their upstream repositories above and can also be provided upon written request in accordance with LGPL §4 / CDDL §3.

---

## 2. Permissive Core Backend & Native Runtime Libraries

| Component | License | Purpose |
| :--- | :--- | :--- |
| **FastAPI / Starlette / Uvicorn / Pydantic** | MIT / BSD-3-Clause | REST & WebSocket API framework |
| **MediaPipe** (`mediapipe`) | Apache-2.0 | Face, pose, hand & hair landmark/segmentation runtime |
| **ONNX Runtime** (`onnxruntime` / `onnxruntime-gpu`) | MIT | Local & server GPU/CPU neural inference runtime |
| **OpenCV** (`opencv-python-headless` recommended for commercial server) | Apache-2.0 | Image processing primitives (no nonfree/patented modules enabled) |
| **NumPy / Pillow / tifffile / imagecodecs / httpx / boto3 / typer / websockets** | BSD / MIT / HPND / Apache-2.0 | Array math, 16-bit TIFF/PNG/JPEG IO, HTTP & S3 storage client |
| **Tauri 2 / React 18 / TypeScript / Lucide / serde / tokio / iroh** | MIT / Apache-2.0 | Desktop shell, WebGL2 UI, native networking & serialization |
| **NVIDIA CUDA Runtime / cuDNN / cuBLAS Redistributables** | NVIDIA CUDA Toolkit EULA | Redistributable GPU runtime libraries (Linux official `nvidia/cuda` runtime base or externalized runtime bundle) |

---

## 3. Built-in Foundation & Self-Owned Commercial Models

1. **Google MediaPipe Foundation Models (Apache-2.0)** — unmodified upstream assets; full attribution, SHA-256 hashes, and model cards are preserved in `backend/src/portrait_craft/models/NOTICE.md` and `backend/src/portrait_craft/models/Apache-2.0.txt`:
   - `face_landmarker.task`
   - `pose_landmarker_full.task`
   - `hand_landmarker.task`
   - `hair_segmenter.tflite`
   - `selfie_multiclass_256x256.tflite`
2. **Portrait Craft Self-Owned Synthetic Micro-Models (Apache-2.0, zero third-party photographic training datasets)**:
   - `pc_skin_unet_v2.onnx` (procedural synthetic degradations)
   - `pc_neural_color_lut_v1.onnx` (procedural synthetic transforms)
   - `pc_eyeglass_deglare_v1.onnx` (procedural synthetic glare)
   - `pc_portrait_iqa_v1.onnx` (procedural synthetic quality regression)
   - `pc_face_restore_unet_v1.onnx` (procedural synthetic restoration)
   - `pc_intent_router_v1.onnx` (synthetic CN/EN text intent routing)
3. **Excluded Research-Provenance Micro-Models**: The 7 built-in micro-models derived from MIT-Adobe FiveK (`pc_fivek_adaptive_3dlut_v1.onnx`, `pc_nafnet_face_sculpt_v1.onnx`, `pc_nafnet_dewrinkle_v1.onnx`, `pc_skin_lesion_seg_v1.onnx`, `pc_pair_param_regressor_v1.onnx`, `pc_neural_dehaze_v1.onnx`, `pc_horizon_upright_v1.onnx`) are **excluded** from Commercial Edition builds and hard-blocked at runtime.

---

## 4. Optional Downloadable Commercial Model Catalog

All optional weights listed in `backend/src/portrait_craft/ai_runtime/models_manifest.json` carry strictly permissive commercial licenses (**MIT**, **Apache-2.0**, or **BSD-2-Clause**) verified via SHA-256 checksums and automated compliance tests (`scripts/commercial_compliance_gate.py`).
