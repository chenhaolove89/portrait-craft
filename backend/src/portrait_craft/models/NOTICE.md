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

