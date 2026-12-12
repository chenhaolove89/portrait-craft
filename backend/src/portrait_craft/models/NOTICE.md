# Bundled MediaPipe model notices

The complete Apache License 2.0 text is included in `Apache-2.0.txt`. The files below are unmodified upstream model assets, not models trained by Portrait Craft.

## MediaPipe Selfie Multiclass segmentation model

The unmodified `selfie_multiclass_256x256.tflite` model is supplied by Google's MediaPipe project.

- Model: MediaPipe Selfie Multiclass, 256 × 256 RGB input, float32
- Author listed by the model card: Adel Ahmadyan, Google
- Model date: May 10, 2023
- File size: 16,371,837 bytes
- Upstream download: https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
- SHA-256 of the bundled file: `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0`
- Documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter
- Model card: https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf
- A verbatim copy of the model card is included as `multiclass-segmentation-model-card.pdf`.
- License stated by the model card: Apache License, Version 2.0
- Upstream license: https://www.apache.org/licenses/LICENSE-2.0

The Python Image Segmenter API returns class indices 0–5: background, hair, body skin, face skin, clothes, and others (accessories). The printed model card numbers the same list 1–6. Portrait Craft edits only class index 4 for clothing controls; accessories are not silently included. Background blur uses the separate person matte.

The model supports prominent people in selfies and full-body frames, but it is not a garment parsing or instance-segmentation model. It does not distinguish tops, trousers, dresses, or shoes, and its 256 × 256 output is not pixel-perfect. Occlusion, dark or low-chroma clothing, unusual poses, backlighting, noise, and distant or overlapping people can degrade predictions. Inspect the preview coverage and mask before export; this feature is not intended for identity recognition, surveillance, or life-critical decisions.

## MediaPipe Pose Landmarker model

The unmodified `pose_landmarker_full.task` bundle is supplied by Google's MediaPipe project.

- Model: MediaPipe Pose Landmarker (full), float16
- Upstream download: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
- SHA-256 of the bundled file: `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad`
- Documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python
- Model card: https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf
- License stated by the model card: Apache License 2.0
- Upstream license: https://www.apache.org/licenses/LICENSE-2.0

This model provides body landmarks and person confidence masks, not identity, age, or body-measurement certification. Occlusion, unusual poses, distant people, and poor lighting can degrade its predictions. Portrait Craft uses visibility thresholds and declines unsupported local operations rather than synthesizing missing anatomy.

## MediaPipe Face Landmarker v2 model

The unmodified `face_landmarker.task` bundle is supplied by Google's MediaPipe project.

- Model: MediaPipe Face Landmarker (with 52 Blendshapes & 3D Facial Transformation Matrix), float16
- File size: 3,758,596 bytes
- Upstream download: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
- SHA-256 of the bundled file: `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`
- Documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- License stated by the model card: Apache License 2.0
- Upstream license: https://www.apache.org/licenses/LICENSE-2.0

## MediaPipe Hand Landmarker model

The unmodified `hand_landmarker.task` bundle is supplied by Google's MediaPipe project.

- Model: MediaPipe Hand Landmarker (21 3D hand keypoints + handedness), float16
- File size: 7,819,105 bytes
- Upstream download: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
- SHA-256 of the bundled file: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`
- Documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
- License stated by the model card: Apache License 2.0
- Upstream license: https://www.apache.org/licenses/LICENSE-2.0

## MediaPipe Hair Segmenter model

The unmodified `hair_segmenter.tflite` model is supplied by Google's MediaPipe project.

- Model: MediaPipe Hair Segmenter, 512 × 512 / 256 × 256 float32
- File size: 781,618 bytes
- Upstream download: https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/latest/hair_segmenter.tflite
- SHA-256 of the bundled file: `2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84`
- Documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter
- License stated by the model card: Apache License 2.0
- Upstream license: https://www.apache.org/licenses/LICENSE-2.0

## Portrait Craft Self-Owned Micro-Models (Apache-2.0)

The lightweight ONNX micro-models below are trained from scratch by Portrait Craft exclusively on procedural synthetic degradations (`scripts/train_and_export_builtin_onnx.py`, zero third-party image datasets) and released under the Apache License 2.0:

- `pc_skin_unet_v2.onnx` (749,393 bytes, SHA-256 `5f2c52348d96e9a79b9aee251985101184653ed5e7cdabc21ec98b55faa5f8b8`) — Dual-head blemish probability & skin retouch residual UNet
- `pc_neural_color_lut_v1.onnx` (1,467,566 bytes, SHA-256 `fbdc79ed371632728c6704fc0a45d50c2144491d46fd68940bb3e5f4b82390f6`) — 17×17×17 Neural 3D Color LUT predictor
- `pc_eyeglass_deglare_v1.onnx` (750,032 bytes, SHA-256 `3d2550861b13785e6a11a9a1c910b217f01e9dac348047af6489536fecb00465`) — Eyeglass specular glare detector & residual suppressor
- `pc_portrait_iqa_v1.onnx` (156,741 bytes, SHA-256 `f95c7083f51866ea3580659bd1ee4094d1fb092282297a78eced1d3ac13a831f`) — Multi-head portrait aesthetics, sharpness, exposure & scene-lighting classifier
- `pc_face_restore_unet_v1.onnx` (749,941 bytes, SHA-256 `98a5585cbc0bf53838e096813a71e3d206befe3b73b74145d1a3c98e8165a406`) — Fidelity-conditioned 512px aligned face clarity residual UNet

## Tier-2 Bundled Real-Photographer & Real-RAW-Portrait Neural Micro-Models (Apache-2.0 / MIT)

Built and exported reproducibly by `scripts/train_tier2_nafnet_real_portraits.py`:

- `pc_fivek_adaptive_3dlut_v1.onnx` (2,380,385 bytes, SHA-256 `bbd5c7dc6e909d5936475747108d1eae782d2458737c6a627498b332e464929e`) — Exported from official `HuiZeng/Image-Adaptive-3DLUT` (`pretrained_models/sRGB/classifier.pth` + `LUTs.pth`, pre-trained on 5,000 real MIT-Adobe FiveK Expert-C photographer retouched images). Upstream license: Apache License 2.0 (Copyright Hui Zeng et al., TPAMI 2020).
- `pc_nafnet_face_sculpt_v1.onnx` (688,337 bytes, SHA-256 `225ae7ff8b5ddb46653518dedffad26ae53b3d7c05dbea0a9e35bc57df00f4a9`) — Megvii `NAFNet` (`megvii-research/NAFNet`, MIT License, Copyright 2022 Megvii Research) trained on real 16-bit MIT-Adobe FiveK DSLR RAW human portraits (`NemanTeam/mit-adobe-5k`, MIT License) with 3D surface normals (`(RGB, Normal_XYZ, Skin_Mask) -> (neutral_gray_layer, fold_residual)`).
- `pc_nafnet_dewrinkle_v1.onnx` (567,733 bytes, SHA-256 `28dd47e29671eda4fc7cbc04b9d390b75e576757d477c7eebb26ad84bdda666b`) — Megvii `NAFNet` (`megvii-research/NAFNet`, MIT License) trained on real 16-bit MIT-Adobe FiveK DSLR RAW garment crops (`(RGB, Cloth_Mask, Print_Guard) -> wrinkle_residual`).
- `siglip2_iqa_head.npz` — Linear Ridge aesthetic/culling projection calibrated on real Google `SigLIP 2` (`Apache-2.0`) portrait embeddings.

## Tier-3 Bundled Real-RAW-Portrait & Bilingual Intent Neural Micro-Models (Apache-2.0 / MIT)

Built and exported reproducibly by `scripts/train_tier3_neural_operators.py`:

- `pc_skin_lesion_seg_v1.onnx` (567,518 bytes, SHA-256 `de2b1e3a89a736afdb29b6605e4bfbd9ca6fe29a3f1d862efc2fbfaa7b792611`) — Megvii `NAFNet` (`MIT`) 5-class semantic skin lesion & decal segmenter (`acne_redness`, `freckle_pigment`, `mole_nevus`, `decal_sequin`, `oil_shine`) trained on real 16-bit MIT-Adobe FiveK DSLR RAW human portraits (`NemanTeam/mit-adobe-5k`, `MIT`).
- `pc_pair_param_regressor_v1.onnx` (1,400,033 bytes, SHA-256 `0baf10dc528948d9a72614094cdee42fb636596ad32a81ff628c4ae1e308c959`) — Siamese `NAFNet` (`MIT`) Before/After white-box darkroom & portrait parameter regressor trained on real 16-bit MIT-Adobe FiveK DSLR RAW renders.
- `pc_neural_dehaze_v1.onnx` (575,745 bytes, SHA-256 `3ca02c3dd918ddcec766f172a3188e093eaaf2923183fe807612e9989e00c89b`) — Megvii `NAFNet` (`MIT`) depth-coupled white-garment-safe atmospheric transmission & airlight predictor trained on real 16-bit MIT-Adobe FiveK DSLR scenes.
- `pc_horizon_upright_v1.onnx` (1,486,796 bytes, SHA-256 `3344e643232e3fe186520649c6b1d0a4da0cfa9f0786cb95ca1a1f88084461e6`) — `NAFNet` (`MIT`) camera gravity horizon roll & vertical perspective keystone estimator trained on real MIT-Adobe FiveK DSLR scenes.
- `pc_intent_router_v1.onnx` (875,733 bytes, SHA-256 `c6e6bae20062c444c4bfffe7571c42470e2a2eb48f8ea1a91a5bb6f04040444b`) — Portrait Craft self-owned bilingual CN/EN FNV-1a character-ngram semantic edit intent neural router (`Apache-2.0`).

---

# Optional Downloadable Commercial-Safe AI Models (`models_manifest.json` v2)

All optional weights registered in `backend/src/portrait_craft/ai_runtime/models_manifest.json` are strictly verified under permissive commercial open-source licenses (`MIT`, `Apache-2.0`, or `BSD-2-Clause`) with SHA-256 integrity checks enforced on download. They are NOT bundled inside the Git repository and are downloaded on user request to a controlled local directory.

| Slot | Model Family | Upstream Repository | License | Attribution / Copyright Notice |
| :--- | :--- | :--- | :--- | :--- |
| `matte` | BiRefNet (`lite`, `portrait`, `HR-matting`) | `ZhengPeng7/BiRefNet_lite`, `ZhengPeng7/BiRefNet-portrait`, `ZhengPeng7/BiRefNet_HR-matting` | MIT | Copyright Peng Zheng et al. (BiRefNet) |
| `depth` | Depth Anything V2 Small | `depth-anything/Depth-Anything-V2-Small` | Apache-2.0 | Lihe Yang et al. (Depth Anything V2) |
| `depth` | Depth Anything 3 (`DA3-SMALL`, `DA3MONO-LARGE`) | `depth-anything/DA3-SMALL`, `depth-anything/DA3MONO-LARGE` | Apache-2.0 | Copyright 2025 ByteDance Ltd. (Depth Anything 3 Monocular) |
| `inpaint` | MI-GAN | `Picsart-AI-Research/MI-GAN` | MIT | Picsart AI Research (MI-GAN) |
| `inpaint` | LaMa | `advimman/lama` | Apache-2.0 | Samsung AI Center Moscow (LaMa) |
| `relight` | Metric3D v2 (`ViT-Small`, `ViT-Large`) | `YvanYin/Metric3D` | BSD-2-Clause | Copyright 2024 Wei Yin and Mu Hu (Metric3D v2) |
| `restore` | SCUNet | `cszn/SCUNet` | Apache-2.0 | Kai Zhang et al. (SCUNet) |
| `restore` | NAFNet (`SIDD`, `GoPro`) | `megvii-research/NAFNet` | MIT | Copyright 2022 Megvii Research (NAFNet) |
| `restore` | SeedVR2 (`3B`, `7B` GGUF) | `ByteDance-Seed/SeedVR2-3B`, `ByteDance-Seed/SeedVR2-7B` | Apache-2.0 | Copyright ByteDance Seed (SeedVR2) |
| `face_detector` | YuNet Face Detection | `opencv/opencv_zoo` | MIT | OpenCV Zoo / Shiqi Yu (YuNet) |
| `human_parsing` | SCHP ATR-18 | `pirocheto/schp-atr-18` | MIT | Copyright 2020 Peike Li (Self-Correction for Human Parsing) |
| `demographics` | FairFace ViT Age & Gender | `dima806/fairface_age_image_detection`, `dima806/fairface_gender_image_detection` | Apache-2.0 (model) / CC-BY-4.0 (FairFace dataset) | Fine-tuned on `google/vit-base-patch16-224-in21k` (Apache-2.0) and FairFace (Kärkkäinen & Joo, CC-BY-4.0) |
| `scene_parsing` | UperNet + ConvNeXt-Tiny ADE20K | `openmmlab/upernet-convnext-tiny` | MIT (model) / BSD-3-Clause (ADE20K) | OpenMMLab / Meta ConvNeXt; ADE20K dataset (MIT CSAIL, BSD-3-Clause) |
| `interactive_seg` | Segment Anything 2.1 (`Hiera-Tiny`) | `facebook/sam2.1-hiera-tiny` | Apache-2.0 | Copyright Meta Platforms, Inc. (SAM 2.1) |
| `culling_iq` | SigLIP 2 (`Base`, `Large`, `SO400M`) | `google/siglip2-base-patch16-224`, `google/siglip2-large-patch16-384`, `google/siglip2-so400m-patch14-384` | Apache-2.0 | Copyright Google LLC (SigLIP 2) |
| `body_pose` | ViTPose (`Base` COCO 17-pt) | `usyd-community/vitpose-base-simple` | Apache-2.0 | Yufei Xu et al., University of Sydney (ViTPose) |
| `face_embed` | DINOv2 (`ViT-S/14` visual identity) | `facebook/dinov2-small` | Apache-2.0 | Copyright Meta Platforms, Inc. (DINOv2) |
| `ocr` (on-demand) | PaddleOCR `PP-OCRv4` (`det` + `rec`) | `PaddlePaddle/PaddleOCR`, `SWHL/RapidOCR` | Apache-2.0 | Copyright PaddlePaddle Authors (PP-OCRv4) |
| `generative_edit` | Qwen-Image-Edit-2511 (20B GGUF) | `Qwen/Qwen-Image-Edit-2511` | Apache-2.0 | Alibaba Qwen Team (Qwen-Image-Edit-2511) |
| `vlm_agent` | Gemma 4 (`E4B`, `26B-A4B`, `31B` GGUF) | `google/gemma-4-E4B-it`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it` | Apache-2.0 | Copyright Google DeepMind (Gemma 4) |
| `vlm_agent` | Qwen3-VL (`8B` + `mmproj` GGUF) | `Qwen/Qwen3-VL-8B-Instruct` | Apache-2.0 | Alibaba Qwen Team (Qwen3-VL) |

## Compliance Exclusions (Not Included in Default Commercial Manifest)

The following models were explicitly audited and excluded from `models_manifest.json` due to non-commercial, research-only, copyleft, or gated/conditional upstream licenses:
- `microsoft/moge-2-*` / `microsoft/moge-3-*` (weights licensed under CC-BY-NC-SA 4.0)
- `iitolstykh/mivolo_v2` (weights licensed under CC-BY-NC 4.0)
- `facebook/sapiens-*` (Meta Sapiens / Sapiens2 License with biometric/surveillance restrictions; non-commercial research weights for v1)
- `InsightFace` pretrained weights (`SCRFD`, `AntelopeV2`, `glintr100` — non-commercial research use only)
- `CodeFormer` (`NTU S-Lab License 1.0`, non-commercial only)
- `SegFormer-B5` / `BiSeNet` CelebAMask-HQ checkpoints (NVIDIA Source Code License-NC / CelebAMask-HQ non-commercial dataset)
- `Real-ESRGAN` (`BSD-3-Clause` code with `DF2K`/`OST` research-only or non-commercial training dependencies)
- `Depth Anything V2 Base/Large` and `DA3-LARGE-1.1`/`GIANT-1.1` (`CC-BY-NC-4.0`)
- `Qwen-Image-2.1` (`Qwen Research License Agreement`, non-commercial only)
- `mahmoudnafifi/Deep_White_Balance` (`CC-BY-NC-SA-4.0`, non-commercial only)
- `pixend82/portrait-retouching-compositing-samples` (evaluation-only license prohibiting AI training and commercial use)

