# MediaPipe Model Assets (Downloaded Locally)

Portrait Craft keeps binary model weights (`.task`, `.tflite`, and PDF model cards) out of Git history.
Attribution, licensing (`Apache-2.0.txt`), SHA-256 checksums, and known limitations are documented in [`NOTICE.md`](NOTICE.md).

## Optional Local Bundles

Place the unmodified upstream MediaPipe Apache-2.0 files in this directory to enable local body pose and semantic clothing segmentation:

1. **MediaPipe Pose Landmarker (full, float16)** — `pose_landmarker_full.task`
   - URL: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task`
   - SHA-256: `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad`
2. **MediaPipe Selfie Multiclass (256x256, float32)** — `selfie_multiclass_256x256.tflite`
   - URL: `https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite`
   - SHA-256: `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0`
   - Model card (`multiclass-segmentation-model-card.pdf`): `https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf`

FaceMesh, selfie person segmentation, global/masked color grading, and 16-bit precision exports continue to operate normally even when these optional `.task` / `.tflite` files are not downloaded.
