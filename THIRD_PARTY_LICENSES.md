# Third-party software and model notices

This notice describes the public **Portrait Craft Personal** source tree at `9dbab24`. The project code uses the [Apache License 2.0](LICENSE). Dependencies, model weights, training data, codecs and optional services have their own terms. Review those terms for the intended use, target platform and distribution method.

[Edition policy](backend/src/portrait_craft/core/edition.py) enables personal routes, personal manifests, FiveK-related operators and experimental generation. The `commercial_only` catalog filter can restrict model selection. It does not change the edition or remove files from a build. The private `portrait-craft-commercial` repository and its packages are outside this notice.

## What ships and what requires a download

| Source | What to check |
| --- | --- |
| [Files in Git](backend/src/portrait_craft/models/README.md) | 13 ONNX files totaling 12,415,953 bytes and one 11,852-byte NPZ head. [Model notices](backend/src/portrait_craft/models/NOTICE.md) record individual hashes, credits and provenance. |
| Desktop engine | [Windows](scripts/build_offline_installer.ps1) and [macOS](scripts/build_offline_installer_macos.sh) builds fetch five MediaPipe assets and verify their SHA-256 digests. [PyInstaller](backend/portrait_craft_sidecar.spec) collects package data and runtime libraries. Inspect the target artifact for the exact binaries. |
| Store packaging | [MSIX payload](scripts/package_windows_store.py) includes the project license, MediaPipe license text and model NOTICE alongside the app, sidecars and CUDA archive. Distribution review is pending. |
| Optional features | The Model Center, personal recipes, OCR and remote workers can obtain additional assets. Review each selected file, including auxiliary weights, adapters, encoders and any separately installed executables. |

The five ONNX operators for skin, color, glasses, quality and face restoration have a [synthetic training script](scripts/train_and_export_builtin_onnx.py). The bilingual intent router is included with the [third group of operators](scripts/train_tier3_neural_operators.py). [SigLIP 2 head calibration](scripts/calibrate_siglip2_iqa_head.py) produces the small regression head. The full vision encoder is a separate download.

**Seven FiveK-related ONNX files are included** in the public tree. [Tier 2](scripts/train_tier2_nafnet_real_portraits.py) covers the adaptive 3D LUT, face sculpting and garment dewrinkling. [Tier 3](scripts/train_tier3_neural_operators.py) covers lesion segmentation, pair regression, dehazing and horizon correction. Review the original pretrained weights, the [MIT-Adobe FiveK dataset](https://data.csail.mit.edu/graphics/fivek/) and the rights to underlying photographs separately. An implementation's license alone cannot establish those rights.

## Catalog metadata

Counts are JSON `models` array entries at `9dbab24`. The columns use the exact `license_tier` values. Only rows tagged `commercial_safe` have `commercial_ok: true` in these files.

| Catalog | Version | Entries | `commercial_safe` | `conditional_community` | `personal_non_commercial` |
| --- | ---: | ---: | ---: | ---: | ---: |
| [models_manifest.json](backend/src/portrait_craft/ai_runtime/models_manifest.json) | 2 | 35 | 35 | 0 | 0 |
| [personal_models_manifest.json](backend/src/portrait_craft/ai_runtime/personal_models_manifest.json) | 1 | 28 | 8 | 12 | 8 |
| [extended_onnx_manifest.json](backend/src/portrait_craft/ai_runtime/extended_onnx_manifest.json) | 2 | 14 | 0 | 0 | 14 |

- The base manifest records 24 Apache-2.0, 9 MIT and 2 BSD-2-Clause entries. Check `license_url` and `attribution_notice` where present.
- The personal catalog includes local recipes and cloud targets. Conditional entries can have community, attribution, scale or other restrictions. Check `license`, `license_notice` and the upstream model cards.
- The extended catalog includes restricted InsightFace, CelebAMask-HQ, CodeFormer and other weights. Some recommended packs use these models.
- The three catalogs contain 77 records and 76 distinct IDs. `insightface-antelopev2-glintr100` occurs in both the personal and extended catalogs. One record can refer to multiple files or require a remote runtime.

These labels describe repository policy. SHA-256 checks establish file identity. Neither provides a legal determination about training data, commercial use, redistribution or outputs.

## Runtime software

Use [pyproject.toml](backend/pyproject.toml) and [uv.lock](backend/uv.lock) for Python dependency selection. See the [desktop](apps/desktop/package.json) and [mobile](apps/mobile/package.json) frontend manifests, the [desktop](apps/desktop/src-tauri/Cargo.toml) and [mobile](apps/mobile/src-tauri/Cargo.toml) Rust manifests and the [Go bridge](native/tsnet-bridge/go.mod) for native dependencies. The [cloud worker](cloud_worker/requirements.txt), [website](website/package.json) and [feedback worker](website/worker/package.json) have separate dependency sets.

| Component | Licensing and distribution considerations |
| --- | --- |
| [rawpy](https://github.com/letmaik/rawpy) and [LibRaw](https://www.libraw.org/) | MIT wrapper. LibRaw offers LGPL 2.1 or CDDL terms. Check the actual wheel and native linkage. |
| [pillow-heif](https://github.com/bigcat88/pillow_heif) and [libheif](https://github.com/strukturag/libheif) | Review wrapper, LGPL library and individual HEIF codec licenses, including any enabled plugins. |
| FastAPI, Starlette, Uvicorn, Pydantic, Typer, MCP, HTTPX, websockets, boto3 | Python service and client stack. Retain the applicable MIT, BSD and Apache notices supplied with the selected packages. |
| MediaPipe 0.10.21, OpenCV contrib, NumPy, Pillow, tifffile, imagecodecs | Image processing and inference. Check Apache, BSD, Pillow and bundled codec notices individually. The desktop dependency is `opencv-contrib-python`. |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime), ONNX, MLX provider | Platform-dependent builds include different providers. Check MIT, Apache and provider-specific notices, including the MLX plugin NOTICE on Apple Silicon. |
| NVIDIA CUDA libraries and cuDNN | Windows GPU builds may carry a separate CUDA archive. Check the [CUDA EULA](https://docs.nvidia.com/cuda/eula/) and [cuDNN terms](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html) for the selected versions and components. |
| React, TypeScript, Lucide, Tauri, serde, Tokio, iroh, Tailscale tsnet | UI, shell and networking libraries have separate notices, including MIT, Apache, BSD and icon attributions. Check the matching lockfiles and upstream distributions. |

For redistribution, inventory the shipped binaries and preserve all required copyright, license and attribution notices. Check source availability, replacement or relinking requirements for the particular builds of weak-copyleft components. This summary does not certify a binary distribution or make a source offer.
