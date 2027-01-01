# Paired skin training

> **Historical experiment · 2026-12-07 · Training paused.** The recorded run predates the [current architecture](../architecture-and-usage.md). As of 2027-01-01, this private paired checkpoint has no production rollout. The tracked `pc_skin_unet_v2.onnx` has a [separate synthetic training path](../../scripts/train_and_export_builtin_onnx.py). See the [model inventory](../../backend/src/portrait_craft/models/README.md) and [change history](../../CHANGELOG.md).

This offline experiment learns a masked RGB correction from a base16 TIFF and its retouched JPEG. The first 1,000-step smoke favored keeping the engineered skin stages in the application. The network matched the look of the final exports but increased error on known blemishes.

## Run locally

From the repository root, enter the backend and install the optional PyTorch wheel in its virtual environment. The commands below illustrate the original Python 3.12 setup. Reproducing the historical measurements requires the same private photo pairs, annotations, software and hardware. For CPU training use the `cpu` index, `torch==2.8.0+cpu` and `--device cpu`. [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/)

```powershell
cd backend
uv sync --frozen --dev
uv pip install 'torch==2.8.0+cu128' --index https://download.pytorch.org/whl/cu128

uv run --no-sync python -m portrait_craft.skin_training.prepare D:/path/to/shoot --dataset pairs --val-photos 2 --seed 59
uv run --no-sync python -m portrait_craft.skin_training.train --dataset pairs --run smoke-1k --device cuda --steps 1000
uv run --no-sync python -m portrait_craft.skin_training.evaluate --dataset pairs --run smoke-1k

uv run --no-sync ruff check src tests
uv run --no-sync pytest -q
```

The shoot contains `02_darktable_tiff/<key>-base16.tif` and `04_final/<key>-final.jpg`. Use matching, orientation-baked exports on the same pixel grid. The reader preserves tagged standard sRGB base samples at 16 bits and converts the target to 8-bit sRGB through the production color reader. Missing counterparts, duplicate content, mismatched sizes and poor local registration stop preparation. SHA-256 digests of the source files remain in the private manifest.

The [current analyzer](../../backend/src/portrait_craft/retouch/face.py) defaults to 478 landmarks with iris refinement. The skin mask uses the first 468 points. [Preparation](../../backend/src/portrait_craft/skin_training/prepare.py) checks source previews and overlapping tiles. For a group portrait, an optional `--regions ../.skin-model/regions.json` supplies the retoucher's rough face boxes. Use one case-folded photo key per entry, e.g. `{"frame-a":[[0.10,0.15,0.45,0.60]]}`, with normalized left, top, right and bottom coordinates. This option checks that every annotated face has its own detection. Eye landmarks set the roll angle. One affine transform samples both images and the v1 skin mask into a 512 × 512 square. A high-pass phase-correlation check rejects a shift over two aligned pixels or a response below 0.15.

The seed ranks source-photo keys before face extraction. All faces and augmentations of one photo share its split. Training samples photos uniformly, then faces within each photo. Thirty percent of draws apply a red mark and a colored patch to the clean final, supervised by that same final. Other draws use the real base/final pair. Validation uses the clean, unflipped recorded pairs. People can recur across different photos from the same shoot.

## Model and evaluation

The original width-16 U-Net has 118,451 parameters and starts as the identity. Its RGB residual is bounded to ±0.20 in normalized sRGB. The output adds the residual to the base through the feathered mask at strength α in [0, 1]. The smoke uses α = 1, batch 2, AdamW at 0.0005, weight decay 0.001 and FP16 CUDA AMP. With FP32 loss arithmetic, the objective is `masked L1 + 0.20 × (1 − masked SSIM) + 0.25 × masked gradient L1`. SSIM uses weighted 7 × 7 windows, sampled every four pixels. Adjacent gradients share the smaller of the two mask weights.

Validation at step 0 and every 100 steps averages faces within each photo, then photos equally. The lowest validation objective selects the checkpoint. Evaluation checks the dataset digest and reports four native-resolution variants. The historical v1 column used the `natural_family` blemish and guided-smoothing stages of that revision. The tint baseline learns one RGB offset using training photos. The network projects only its 512-pixel residual onto the native face and blends it into the original pixels. These comparisons isolate the skin stage.

| Local output under `.skin-model/` | Contents |
| --- | --- |
| `datasets/<dataset>/manifest.json` | Photo groups, source hashes, crop transforms and registration |
| `runs/<run>/config.json`, `summary.json`, `history.csv` | Configuration, best step, measured memory, train and validation history |
| `runs/<run>/best.pt` | Local checkpoint for this dataset |
| `runs/<run>/evaluation/proofs/*.png` | One native-pixel strip per validation face, ordered base, v1, U-Net, target |
| `runs/<run>/evaluation/metrics.json`, `loss.png` | Per-face and per-photo-averaged metrics, blemish challenge and learning curve |

Use a fresh dataset or run name to preserve earlier experiments. Open the lossless proof PNGs at 100% in an image viewer.

## First smoke · historical RTX 2080 measurements

Nine photo pairs from one shoot yielded 20 aligned faces. Retoucher-provided rough boxes guided the MediaPipe detections. Seven training photos contained 15 faces and two held-out photos contained five. The largest measured registration shift was 0.08 aligned pixels. On an RTX 2080 the 1,000 steps took 33.9 seconds and peaked at 410 MiB of PyTorch-allocated GPU memory.

| Optimizer step | Mean training objective over previous 100 steps | Clean validation objective |
| ---: | ---: | ---: |
| 0 | — | 0.10754 |
| 100 | 0.08265 | **0.05581** |
| 300 | 0.05620 | 0.06400 |
| 500 | 0.05671 | 0.05756 |
| 1,000 | 0.05110 | 0.05858 |

Native-pixel metrics below use the step-100 checkpoint and the same two held-out photos. RGB MAE and gradient MAE use a 0–1 scale. Centered chroma MAE removes each face's mean Lab a*/b* error and measures the remaining spatial color mismatch.

| Output | Skin RGB MAE ↓ | Skin SSIM ↑ | Gradient MAE ↓ | Centered chroma MAE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.09282 | 0.92260 | 0.00468 | 0.8356 |
| v1 skin | 0.09407 | 0.92296 | 0.00469 | 0.8645 |
| Training-set tint | 0.05142 | 0.94596 | 0.00506 | 0.8825 |
| Residual U-Net | 0.04653 | 0.95437 | 0.00497 | 0.8649 |

Every final contains global grading and face-light adjustments. The export recipe lists spot healing on two training photos. The held-out photos have no recorded spot-healing edits. A constant tint recovered 89% of the RGB MAE improvement from base to U-Net. The U-Net also matched v1 closely on centered chroma error and altered no pixels at zero mask weight.

To measure actual blemish recovery, four deterministic sets of synthetic marks were applied to each held-out final. Against the clean final, marked-region RGB MAE on the 0–255 scale was 5.38 for the corrupted input, 5.25 for v1 and 10.29 for the U-Net. Error on initially untouched skin was 0.97 for v1 and 8.45 for the U-Net. This check covers the tested synthetic marks. Identity preservation, natural texture and visible edge halos still need an owner's 100% visual review.

**Decision.** Keep v1 in the product and pause longer training on this shoot. For the next pilot, budget **200–300 owner-approved photo pairs** from multiple sessions and roughly 50 people, including both genuine blemish corrections and clean skin. Capture the intermediate immediately before skin retouching with the final color grade and exposure already applied. Reserve 40–60 photos from unseen people and sessions for validation and a separately untouched test set. This is a collection estimate. Reassess the learning curve, localized blemish error, collateral changes and blinded native-pixel comparisons before allocating a longer run.

## Data and licenses

The photo owner retains control of originals, finals, aligned faces, masks, annotations, proofs and trained weights. Keep them on the workstation in the ignored `.skin-model/` tree. Use owner-authorized self-produced retouches as targets. The repository and CI distribute code and generated synthetic test fixtures. Private imagery and checkpoints have no distribution license in this project.

The training code, synthetic corruption and U-Net implementation use the repository's Apache-2.0 license. The network trains from scratch. PyTorch uses BSD-3-Clause with bundled component notices, and MediaPipe and OpenCV 4.10 use Apache-2.0. The project depends on `opencv-contrib-python`. The OpenCV Python wheel packaging has its own MIT notice and includes third-party notices. [Project license](../../LICENSE) · [PyTorch](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE) · [MediaPipe](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/LICENSE) · [OpenCV](https://github.com/opencv/opencv/blob/4.10.0/LICENSE) · [Wheel notices](https://github.com/opencv/opencv-python#licensing)
