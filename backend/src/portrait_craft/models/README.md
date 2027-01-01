# Portrait Craft model assets

Three sources of weights are used by the desktop engine. The [license summary](../../../../THIRD_PARTY_LICENSES.md) covers provenance and restrictions. [NOTICE.md](NOTICE.md) contains filenames, credits, upstream URLs and SHA-256 digests.

## Tracked weights

At `9dbab24` this directory contains **14 weight files totaling 12,427,805 bytes (11.85 MiB)**.

| Files | Bytes | Verification |
| --- | ---: | --- |
| 13 `pc_*.onnx` micro-models | 12,415,953 | [builtin_micro_models.json](builtin_micro_models.json) lists the size and SHA-256 of each file. |
| `siglip2_iqa_head.npz` | 11,852 | [Calibration script](../../../../scripts/calibrate_siglip2_iqa_head.py) and digest in the notice. The vision encoder is separate. |

The directory at that commit had 18 tracked files totaling 12,459,258 bytes when counting the JSON, [Apache license](Apache-2.0.txt) and both Markdown files. The directory total changes with documentation edits. The weight total excludes all four metadata files.

## MediaPipe foundation files

[Foundation model definitions](../retouch/foundation_models.py) specify five additional assets totaling 38,129,354 bytes. Desktop packaging fetches them before freezing the engine. A clean checkout contains their definitions and notices. The MediaPipe Python wheel also supplies its own runtime assets.

| Filename | Purpose |
| --- | --- |
| `pose_landmarker_full.task` | Body landmarks and pose |
| `selfie_multiclass_256x256.tflite` | Skin and clothing segmentation |
| `face_landmarker.task` | Face landmarks, expressions and pose |
| `hand_landmarker.task` | Hand landmarks |
| `hair_segmenter.tflite` | Hair mask |

From a [running backend](../api/app.py), use `GET /api/models/foundation` to inspect status and `POST /api/models/install-foundation` to fetch and verify the files. To supply them manually, place the unmodified files together in `PORTRAIT_CRAFT_MODELS_DIR` and check their SHA-256 values against the notice. The resolver also checks the user model root, frozen package data and this source directory. Explicit file overrides take priority. The optional PDF model card is linked in the notice.

## Model Center and personal recipes

The [download manager](../ai_runtime/manager.py) uses `PORTRAIT_CRAFT_MODELS_DIR` when set, then a `PortraitCraft/models` directory under `LOCALAPPDATA`, `XDG_DATA_HOME` or `~/.local/share`. The [base](../ai_runtime/models_manifest.json), [personal](../ai_runtime/personal_models_manifest.json) and [extended ONNX](../ai_runtime/extended_onnx_manifest.json) files describe 35, 28 and 14 entries respectively. Check the selected tier, runtime, license and auxiliary files. These catalogs are separate from the tracked micro-models and the five foundation assets.
