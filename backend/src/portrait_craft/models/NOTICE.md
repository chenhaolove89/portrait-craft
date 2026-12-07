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
