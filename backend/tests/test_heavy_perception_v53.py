"""Unit & integration tests for v5.3 heavy perception slots (Sapiens 28, SCRFD, ViT Age-Gender, ADE20K)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from portrait_craft.ai_runtime.hardware import (
    ALL_CAPABILITY_SLOTS,
    GPUDeviceInfo,
    HardwareProfiler,
    build_tier_profiles,
)
from portrait_craft.ai_runtime.heavy_perception import (
    DemographicsPrediction,
    DetectedFaceBox,
    HumanParsingMaps,
    SceneParsingMaps,
)
from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.ai_runtime.manifest import (
    ALLOWED_DOWNLOAD_HOSTS,
    ModelCatalog,
    ModelSpec,
    load_builtin_manifest,
)
from portrait_craft.ai_runtime.pool import ModelPool
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings
from portrait_craft.retouch.adjustments import apply_adjustments
from portrait_craft.retouch.body import build_body_skin_mask
from portrait_craft.retouch.body_pro import apply_hand_beautify
from portrait_craft.retouch.clothing import MediaPipeClothingSegmenter
from portrait_craft.retouch.demographics import (
    VisionSuiteFaceAttributeClassifier,
    estimate_face_demographics,
)
from portrait_craft.retouch.face import AnalyzedFace, MediaPipeFaceAnalyzer
from portrait_craft.retouch.pose import BodyPose
from portrait_craft.retouch.semantic_masks import SemanticMaskContext


class _FakeIO:
    def __init__(self, name: str, shape: list[int | str], type_str: str = "tensor(float)") -> None:
        self.name = name
        self.shape = shape
        self.type = type_str


class _HeavyPerceptionFakeSession:
    """In-memory mock ONNX session covering Sapiens-Seg 28, SCRFD (static/dynamic), ViT Age-Gender, ADE20K."""

    def __init__(self, model_path: Path, providers: list[str] | tuple[str, ...]) -> None:
        self.model_path = model_path
        self.providers = list(providers)
        self.closed = False
        name = str(model_path).lower()
        if "sapiens_seg" in name:
            self.kind = "sapiens_seg"
            self._inputs = [_FakeIO("pixel_values", [1, 3, 256, 192], "tensor(float16)")]
        elif "yunet" in name:
            self.kind = "yunet"
            self._inputs = [_FakeIO("input", [1, 3, "height", "width"])]
        elif "scrfd_10g" in name:
            self.kind = "scrfd_dynamic"
            self._inputs = [_FakeIO("input.1", [1, 3, "?", "?"], "tensor(float)")]
        elif "scrfd_2_5g" in name:
            self.kind = "scrfd_batched"
            self._inputs = [_FakeIO("input.1", [1, 3, 640, 640], "tensor(float)")]
        elif "scrfd" in name:
            self.kind = "scrfd_static"
            self._inputs = [_FakeIO("input.1", [1, 3, 640, 640], "tensor(float)")]
        elif "vit_age_gender" in name:
            self.kind = "vit_age_gender"
            self._inputs = [_FakeIO("pixel_values", [1, 3, 224, 224], "tensor(float)")]
        elif "ade20k" in name:
            self.kind = "ade20k"
            self._inputs = [_FakeIO("pixel_values", [1, 3, 640, 640], "tensor(float)")]
        else:
            raise AssertionError(f"Unexpected mock model path: {model_path}")

    def get_inputs(self) -> list[_FakeIO]:
        return self._inputs

    def get_providers(self) -> list[str]:
        return self.providers

    def run(self, output_names: list[str] | None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        tensor = next(iter(feeds.values()))
        _, _, h, w = tensor.shape

        if self.kind == "yunet":
            assert output_names is not None
            assert h % 32 == w % 32 == 0
            assert tuple(tensor[0, :, 0, 0]) == (20, 90, 150)
            outputs = []
            for name in output_names:
                field, raw_stride = name.split("_")
                stride = int(raw_stride)
                cols = w // stride
                channels = {"cls": 1, "obj": 1, "bbox": 4, "kps": 10}[field]
                head = np.zeros((1, (h // stride) * cols, channels), dtype=np.float32)
                if stride == 8:
                    anchor = 10 * cols + 14
                    head[0, anchor] = {
                        "cls": 0.9,
                        "obj": 0.9,
                        "bbox": [0.5, 0.5, np.log(4), np.log(6)],
                        "kps": [0.5, 0.5] * 5,
                    }[field]
                outputs.append(head)
            return outputs

        if self.kind == "sapiens_seg":
            # 28-class logits at 1/4 spatial grid (matches Sapiens output contract)
            gh, gw = max(16, h // 4), max(16, w // 4)
            logits = np.full((1, 28, gh, gw), -6.0, dtype=np.float32)
            logits[0, 0, :, :] = 4.0  # Background default
            # Hair band at top-center
            logits[0, 3, : gh // 6, gw // 4 : (3 * gw) // 4] = 9.0
            # Face Neck
            logits[0, 2, gh // 6 : gh // 3, gw // 3 : (2 * gw) // 3] = 9.0
            # Exposed torso/arm body skin (id=21 Torso, id=6 Left Lower Arm)
            logits[0, 21, gh // 3 : gh // 2, gw // 4 : (3 * gw) // 4] = 9.0
            # Upper Clothing dress strap / bodice (id=22)
            logits[0, 22, gh // 2 : (3 * gh) // 4, gw // 4 : (3 * gw) // 4] = 9.5
            # Left Hand & Right Hand (id=5, id=14)
            logits[0, 5, gh // 2 : (2 * gh) // 3, gw // 8 : gw // 4] = 9.5
            logits[0, 14, gh // 2 : (2 * gh) // 3, (3 * gw) // 4 : (7 * gw) // 8] = 9.5
            # Left Shoe (id=8) at bottom
            logits[0, 8, (3 * gh) // 4 : gh - 2, gw // 3 : (2 * gw) // 3] = 9.0
            return [logits]

        if self.kind in {"scrfd_dynamic", "scrfd_batched", "scrfd_static"}:
            strides = (8, 16, 32)
            scores_list: list[np.ndarray] = []
            bbox_list: list[np.ndarray] = []
            kps_list: list[np.ndarray] = []
            for stride in strides:
                fh, fw = h // stride, w // stride
                n = fh * fw * 2
                sc = np.zeros((n, 1), dtype=np.float32)
                bb = np.zeros((n, 4), dtype=np.float32)
                kp = np.zeros((n, 10), dtype=np.float32)
                if stride == 16:
                    # Place a crisp face detection centered around (w * 0.25, h * 0.30)
                    r = min(fh - 1, max(1, int(round((h * 0.30) / stride))))
                    c = min(fw - 1, max(1, int(round((w * 0.25) / stride))))
                    anchor_idx = (r * fw + c) * 2
                    sc[anchor_idx, 0] = 0.93
                    # Distance in stride units: half-width ~ 40px, half-height ~ 48px
                    bb[anchor_idx] = [40.0 / stride, 48.0 / stride, 40.0 / stride, 48.0 / stride]
                    kp[anchor_idx] = [
                        -15.0 / stride, -12.0 / stride,
                        15.0 / stride, -12.0 / stride,
                        0.0, 2.0 / stride,
                        -12.0 / stride, 18.0 / stride,
                        12.0 / stride, 18.0 / stride,
                    ]
                if self.kind == "scrfd_batched":
                    scores_list.append(sc[None, ...])
                    bbox_list.append(bb[None, ...])
                    kps_list.append(kp[None, ...])
                else:
                    scores_list.append(sc)
                    bbox_list.append(bb)
                    kps_list.append(kp)
            return scores_list + bbox_list + kps_list

        if self.kind == "vit_age_gender":
            # Use mean red channel intensity on normalized tensor to deterministically control test cases:
            # bright (>0.5) => child (8.2 yrs, female 0.78), mid => adult male (31.5 yrs, female 0.12), dark => senior (67.0 yrs, female 0.88)
            r_mean = float(np.mean(tensor[0, 0]))
            if r_mean > 0.6:
                return [np.array([[8.2, 0.78]], dtype=np.float32)]
            if r_mean < -0.6:
                return [np.array([[67.0, 0.88]], dtype=np.float32)]
            return [np.array([[31.5, 0.12]], dtype=np.float32)]

        if self.kind == "ade20k":
            gh, gw = max(16, h // 4), max(16, w // 4)
            logits = np.full((1, 150, gh, gw), -6.0, dtype=np.float32)
            logits[0, 1, :, :] = 3.0  # building default
            # True sky in top-right quadrant (id=2)
            logits[0, 2, : gh // 2, gw // 2 :] = 9.0
            # White street signboard in top-left quadrant (id=43 signboard)
            logits[0, 43, : gh // 2, : gw // 2] = 9.5
            # Grass/trees in lower-right (id=4 tree)
            logits[0, 4, gh // 2 :, gw // 2 :] = 8.5
            return [logits]

        raise AssertionError(f"Unhandled mock kind: {self.kind}")


def _legacy_personal_overlay_catalog() -> ModelCatalog:
    """Synthetic Personal-Track overlay specs to keep legacy ONNX decoders regression-tested."""
    return ModelCatalog(
        version=2,
        models=[
            ModelSpec(
                id="sapiens-seg-03b-fp16",
                name="Sapiens-Seg 0.3B (Overlay Test)",
                slot="human_parsing",
                tier="pro",
                recommended_tiers=["pro", "ultra"],
                min_vram_gb=4.0,
                est_vram_mb=1400,
                size_mb=600.0,
                size_bytes=1024,
                license="Non-Commercial Research-Only",
                license_tier="personal_non_commercial",
                commercial_ok=False,
                sha256="a" * 64,
                url="https://huggingface.co/example/sapiens/resolve/main/sapiens_seg_03b_fp16.onnx",
                filename="sapiens_seg_03b_fp16.onnx",
                input_size=1024,
                precision="fp16",
                preprocess={"pipeline_style": "sapiens_seg_28", "input_hw": [1024, 768]},
            ),
            ModelSpec(
                id="scrfd-10g-kps",
                name="SCRFD-10G (Overlay Test)",
                slot="face_detector",
                tier="pro",
                recommended_tiers=["pro", "ultra"],
                min_vram_gb=2.0,
                est_vram_mb=400,
                size_mb=16.0,
                size_bytes=1024,
                license="Non-Commercial Research-Only",
                license_tier="personal_non_commercial",
                commercial_ok=False,
                sha256="b" * 64,
                url="https://huggingface.co/example/scrfd/resolve/main/scrfd_10g_kps.onnx",
                filename="scrfd_10g_kps.onnx",
                input_size=640,
                precision="fp32",
                preprocess={"pipeline_style": "scrfd_kps", "strides": [8, 16, 32]},
            ),
            ModelSpec(
                id="scrfd-2-5g-kps",
                name="SCRFD-2.5G (Overlay Test)",
                slot="face_detector",
                tier="standard",
                recommended_tiers=["standard", "pro"],
                min_vram_gb=1.0,
                est_vram_mb=200,
                size_mb=3.0,
                size_bytes=1024,
                license="Non-Commercial Research-Only",
                license_tier="personal_non_commercial",
                commercial_ok=False,
                sha256="c" * 64,
                url="https://huggingface.co/example/scrfd/resolve/main/scrfd_2_5g_kps.onnx",
                filename="scrfd_2_5g_kps.onnx",
                input_size=640,
                precision="fp32",
                preprocess={"pipeline_style": "scrfd_kps", "strides": [8, 16, 32]},
            ),
            ModelSpec(
                id="vit-age-gender-base",
                name="ViT Age Gender Base (Overlay Test)",
                slot="demographics",
                tier="pro",
                recommended_tiers=["pro", "ultra"],
                min_vram_gb=2.0,
                est_vram_mb=500,
                size_mb=330.0,
                size_bytes=1024,
                license="CC-BY-NC-4.0",
                license_tier="personal_non_commercial",
                commercial_ok=False,
                sha256="d" * 64,
                url="https://huggingface.co/example/vit-age/resolve/main/vit_age_gender.onnx",
                filename="vit_age_gender.onnx",
                input_size=224,
                precision="fp32",
                preprocess={"pipeline_style": "vit_age_gender"},
            ),
        ],
    )


def _build_manager(tmp_path: Path, model_ids: list[str]) -> tuple[ModelManager, ModelPool]:
    base_catalog = load_builtin_manifest().merged(_legacy_personal_overlay_catalog())
    blobs: dict[str, bytes] = {}
    patched_specs = []
    for spec in base_catalog.models:
        if spec.id in model_ids:
            payload = f"fake-onnx-v53-{spec.id}".encode()
            blobs[spec.id] = payload
            patched_specs.append(
                spec.model_copy(
                    update={
                        "size_bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                )
            )
        else:
            patched_specs.append(spec)
    catalog = ModelCatalog(version=base_catalog.version, models=patched_specs)
    profiler = HardwareProfiler(
        ram_probe=lambda: (32768, 22000),
        ort_probe=lambda: (True, "1.20.0", ["DmlExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: GPUDeviceInfo(
            name="NVIDIA GeForce RTX 2080",
            vendor="nvidia",
            vram_total_mb=8192,
            vram_free_mb=7200,
            discrete=True,
            compute_capability="7.5",
            fp16_supported=True,
            bf16_supported=False,
            backend="directml",
        ),
    )
    pool = ModelPool(
        vram_budget_mb=5632,
        max_loaded_models=4,
        session_factory=lambda path, provs: _HeavyPerceptionFakeSession(path, provs),
    )
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=profiler,
        catalog=catalog,
        pool=pool,
    )
    has_noncommercial = False
    for mid in model_ids:
        spec = mgr.catalog.get(mid)
        assert spec is not None
        if not spec.commercial_ok:
            has_noncommercial = True
        path = mgr.resolve_model_path(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blobs[mid])
    if has_noncommercial:
        mgr.set_runtime_config(commercial_only=False)
    return mgr, pool


def test_eleven_slots_manifest_and_tier_profiles_contract() -> None:
    assert len(ALL_CAPABILITY_SLOTS) == 20
    for new_slot in (
        "human_parsing",
        "face_detector",
        "demographics",
        "scene_parsing",
        "interactive_seg",
        "culling_iq",
        "generative_edit",
        "vlm_agent",
    ):
        assert new_slot in ALL_CAPABILITY_SLOTS

    catalog = load_builtin_manifest(require_commercial=True)
    expected_commercial_ids = {
        "schp-atr-18-int8",
        "yunet-face-detector",
        "fairface-age-vit-int8",
        "fairface-age-vit-fp16",
        "upernet-convnext-tiny-ade20k",
        "depth-anything-v3-small-int8",
        "depth-anything-v3-mono-large-q4f16",
        "depth-anything-v3-mono-large-fp16",
        "metric3d-v2-vits-normal-fp16",
        "metric3d-v2-vitl-normal-fp16",
        "sam2-1-hiera-tiny",
        "siglip2-base-vision-fp16",
    }
    catalog_ids = {spec.id for spec in catalog.models}
    assert expected_commercial_ids.issubset(catalog_ids)

    for mid in expected_commercial_ids:
        spec = catalog.get(mid)
        assert spec is not None
        assert spec.is_commercial_safe
        assert len(spec.sha256) == 64
        assert spec.url.startswith("https://")
        assert any(host in spec.url for host in ALLOWED_DOWNLOAD_HOSTS)

    gpu = GPUDeviceInfo(name="RTX 2080", vendor="nvidia", vram_total_mb=8192, discrete=True, backend="directml")
    profiles = build_tier_profiles(gpu)
    for tier_name, profile in profiles.items():
        assert set(profile.recommended_models.keys()) == set(ALL_CAPABILITY_SLOTS), f"Tier {tier_name} missing slots"
        for slot, rec_id in profile.recommended_models.items():
            if rec_id is not None:
                rec_spec = catalog.get(rec_id)
                assert rec_spec is not None and rec_spec.slot == slot and rec_spec.is_commercial_safe
    assert profiles["pro"].recommended_models["human_parsing"] == "schp-atr-18-int8"
    assert profiles["pro"].recommended_models["face_detector"] == "yunet-face-detector"
    assert profiles["pro"].recommended_models["demographics"] == "fairface-age-vit-fp16"
    assert profiles["pro"].recommended_models["scene_parsing"] == "upernet-convnext-tiny-ade20k"
    assert profiles["ultra"].recommended_models["human_parsing"] == "schp-atr-18-int8"
    assert profiles["ultra"].recommended_models["face_detector"] == "yunet-face-detector"


def test_sapiens_28_human_parsing_clothing_body_and_hands_integration(tmp_path: Path) -> None:
    mgr, pool = _build_manager(tmp_path, ["sapiens-seg-03b-fp16"])
    suite = HeavyAIVisionSuite(mgr)

    # 3:4 portrait test image matching Sapiens aspect ratio cleanly
    img = np.full((192, 144, 3), 180, dtype=np.uint8)
    img[96:144, 36:108] = (45, 55, 85)  # dark dress
    img[64:96, 36:108] = (210, 175, 155)  # exposed collarbone/torso skin
    img[96:128, 18:36] = (205, 165, 148)  # left hand skin

    hp = suite.predict_human_parsing(img)
    assert isinstance(hp, HumanParsingMaps)
    assert hp.model_id == "sapiens-seg-03b-fp16"
    assert hp.clothing.shape == (192, 144)
    # Torso skin vs dress vs hands vs footwear cleanly separated
    assert float(hp.body_skin[80, 72]) > 0.70
    assert float(hp.clothing[120, 72]) > 0.70
    assert float(hp.body_skin[120, 72]) < 0.15  # dress strictly excluded from body skin
    assert float(hp.hands_skin[112, 27]) > 0.65
    assert float(hp.footwear[165, 72]) > 0.65
    assert float(hp.body_skin[165, 72]) < 0.15  # shoe strictly excluded from body skin

    # Second call hits AssetMapCache without incrementing ONNX session use_count
    uses_before = pool.status().loaded_models[0]["use_count"]
    hp_cached = suite.predict_human_parsing(img)
    assert hp_cached is not None
    assert pool.status().loaded_models[0]["use_count"] == uses_before

    # ClothingSegmenter upgrades transparently via Sapiens without needing local MediaPipe tflite
    seg = MediaPipeClothingSegmenter(model_path=tmp_path / "missing.tflite", vision_suite=suite)
    assert seg.available is True
    matte = seg.matte(img, include_body_skin=True)
    assert matte.body_skin is not None
    assert matte.hands_skin is not None
    assert float(matte.clothing[120, 72]) > 0.70
    assert float(matte.hands_skin[112, 27]) > 0.65

    # Verify body_skin_mask and apply_hand_beautify accept Sapiens masks cleanly
    landmarks = np.zeros((33, 3), dtype=np.float32)
    landmarks[11] = [44.0, 68.0, 0.95]
    landmarks[12] = [100.0, 68.0, 0.95]
    landmarks[13] = [32.0, 92.0, 0.95]
    landmarks[14] = [112.0, 92.0, 0.95]
    landmarks[15] = [27.0, 108.0, 0.95]
    landmarks[17] = [24.0, 118.0, 0.95]
    landmarks[19] = [27.0, 120.0, 0.95]
    landmarks[21] = [30.0, 116.0, 0.95]
    landmarks[23] = [52.0, 136.0, 0.95]
    landmarks[24] = [92.0, 136.0, 0.95]
    pose = BodyPose(
        landmarks=landmarks,
        bounds=(16, 40, 128, 180),
        segmentation=np.ones((192, 144), dtype=np.float32),
    )
    body_mask = build_body_skin_mask(
        img,
        pose,
        clothing_matte=hp.clothing,
        body_skin_mask=hp.body_skin,
    )
    assert int(body_mask[80, 72]) > 80
    assert int(body_mask[120, 72]) < 25

    hand_out, hand_changed = apply_hand_beautify(
        img,
        pose,
        strength=0.75,
        clothing_matte=hp.clothing,
        hands_skin_mask=hp.hands_skin,
    )
    assert hand_out.shape == img.shape
    assert hand_changed is True


def test_scrfd_static_batched_dynamic_decode_and_missed_face_recovery(tmp_path: Path) -> None:
    # Verify both dynamic 10g (unbatched outputs) and static 2.5g (batched [1, N, C] outputs)
    for mid in ("scrfd-10g-kps", "scrfd-2-5g-kps"):
        mgr, _ = _build_manager(tmp_path / mid, [mid])
        suite = HeavyAIVisionSuite(mgr)
        img = np.full((320, 320, 3), 130, dtype=np.uint8)
        boxes = suite.detect_faces(img)
        assert boxes is not None and len(boxes) == 1
        det = boxes[0]
        assert isinstance(det, DetectedFaceBox)
        assert det.model_id == mid
        assert det.score > 0.90
        assert det.keypoints_5 is not None and det.keypoints_5.shape == (5, 2)
        cx = 0.5 * (det.bounds[0] + det.bounds[2])
        cy = 0.5 * (det.bounds[1] + det.bounds[3])
        assert abs(cx - 80.0) < 12.0
        assert abs(cy - 96.0) < 12.0

    # Verify MediaPipeFaceAnalyzer recovers a small face missed by full-frame FaceMesh via SCRFD box
    mgr, _ = _build_manager(tmp_path / "recover", ["scrfd-10g-kps"])
    suite = HeavyAIVisionSuite(mgr)
    analyzer = MediaPipeFaceAnalyzer(vision_suite=suite)
    calls: list[tuple[int, int]] = []

    class _MockMesh:
        def process(self, crop_img: np.ndarray) -> SimpleNamespace:
            calls.append((crop_img.shape[0], crop_img.shape[1]))
            # Generate valid 478 normalized points tightly around crop center
            pts = [SimpleNamespace(x=0.5 + 0.14 * np.cos(i), y=0.5 + 0.16 * np.sin(i)) for i in range(478)]
            return SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=pts)])

    analyzer._mesh = _MockMesh()  # type: ignore[assignment]
    # Simulate full-frame detection returning 0 faces (missed small face) while SCRFD finds 1 face
    img = np.full((640, 640, 3), 120, dtype=np.uint8)
    recovered = analyzer._recover_missed_faces_with_detector(img, existing=[])
    assert len(recovered) == 1
    assert recovered[0].shape == (478, 2)
    # Small SCRFD crop was upsampled to >=384px before calling FaceMesh
    assert len(calls) == 1 and min(calls[0]) >= 384


def test_yunet_rescales_detections_and_separates_profile_caches(tmp_path: Path) -> None:
    mgr, pool = _build_manager(tmp_path, ["yunet-face-detector"])
    suite = HeavyAIVisionSuite(mgr)
    image = np.full((601, 1280, 3), (150, 90, 20), dtype=np.uint8)

    quality = suite.detect_faces(image)
    assert quality is not None and len(quality) == 2
    assert all(face.model_id == "yunet-face-detector" for face in quality)
    assert quality[0].bounds == (100, 60, 132, 108)
    assert quality[1].bounds == (167, 100, 220, 180)
    np.testing.assert_array_equal(quality[0].keypoints_5, [[116, 84]] * 5)

    mgr.set_runtime_config(model_preference="efficiency")
    efficiency = suite.detect_faces(image)
    assert efficiency and efficiency[0].bounds == (167, 100, 220, 180)
    uses = pool.status().loaded_models[0]["use_count"]
    assert uses == 2
    mgr.set_runtime_config(model_preference="quality")
    cached = suite.detect_faces(image)
    assert cached and cached[0].bounds == quality[0].bounds
    assert pool.status().loaded_models[0]["use_count"] == uses


def test_vit_age_gender_polarity_and_stubble_fusion(tmp_path: Path) -> None:
    mgr, _ = _build_manager(tmp_path, ["vit-age-gender-base"])
    suite = HeavyAIVisionSuite(mgr)

    child_crop = np.full((128, 128, 3), 235, dtype=np.uint8)
    pred_child = suite.predict_face_demographics(child_crop)
    assert isinstance(pred_child, DemographicsPrediction)
    assert pred_child.age_group == "child"
    assert pred_child.gender_hint == "female"
    assert pred_child.confidence > 0.75

    adult_male_crop = np.full((128, 128, 3), 128, dtype=np.uint8)
    pred_male = suite.predict_face_demographics(adult_male_crop)
    assert pred_male is not None
    assert pred_male.age_group == "adult"
    assert pred_male.gender_hint == "male"
    assert pred_male.confidence > 0.85

    senior_crop = np.full((128, 128, 3), 25, dtype=np.uint8)
    pred_senior = suite.predict_face_demographics(senior_crop)
    assert pred_senior is not None
    assert pred_senior.age_group == "senior"
    assert pred_senior.gender_hint == "female"

    # End-to-end estimate_face_demographics with VisionSuiteFaceAttributeClassifier
    classifier = VisionSuiteFaceAttributeClassifier(suite)
    lm = np.zeros((478, 2), dtype=np.float32)
    angles = np.linspace(0, 2 * np.pi, 478, endpoint=False)
    lm[:, 0] = 64.0 + 30.0 * np.cos(angles)
    lm[:, 1] = 64.0 + 36.0 * np.sin(angles)
    skin = np.zeros((128, 128), dtype=np.uint8)
    skin[28:100, 34:94] = 255
    face = AnalyzedFace(landmarks=lm, skin_mask=skin, bounds=(34, 28, 94, 100))
    demo = estimate_face_demographics(adult_male_crop, face, classifier=classifier)
    assert demo.age_group == "adult"
    assert demo.gender_hint == "male"
    assert demo.confidence > 0.85


def test_ade20k_scene_parsing_sky_excludes_white_signboard_and_protects_bg_grade(tmp_path: Path) -> None:
    mgr, _ = _build_manager(tmp_path, ["upernet-convnext-tiny-ade20k"])
    suite = HeavyAIVisionSuite(mgr)

    # Top-left: bright white street signboard; top-right: light blue sky
    img = np.full((160, 160, 3), 120, dtype=np.uint8)
    img[:80, :80] = (242, 242, 242)  # white signboard
    img[:80, 80:] = (165, 200, 238)  # true sky
    img[80:, 80:] = (90, 145, 72)    # trees

    scene = suite.predict_scene_parsing(img)
    assert isinstance(scene, SceneParsingMaps)
    assert scene.model_id == "upernet-convnext-tiny-ade20k"
    assert float(scene.sky[30, 125]) > 0.75
    assert float(scene.signboard[30, 35]) > 0.75
    assert float(scene.sky[30, 35]) < 0.05  # signboard strictly excluded from sky mask!

    # SemanticMaskContext._build_sky_full routes through ADE20K scene parsing
    ctx = SemanticMaskContext(
        full_size=(160, 160),
        full_source_u8=img,
        subject_matte_full=np.zeros((160, 160), dtype=np.float32),
        vision_suite=suite,
    )
    sky_mask = ctx.get_full("sky")
    assert float(sky_mask[30, 125]) > 0.75
    assert float(sky_mask[30, 35]) < 0.05

    # Cooling the background (sky blue enhancement) must keep the white signboard neutral (B - R stays small)
    graded_pil = apply_adjustments(
        Image.fromarray(img),
        EditSettings(background=ColorAdjustments(temperature=-0.65, saturation=0.25)),
        lambda _rgb: np.zeros((160, 160), dtype=np.float32),
        vision_suite=suite,
    )
    graded = np.asarray(graded_pil)
    sign_pixel = graded[30, 35].astype(np.float32)
    sky_pixel = graded[30, 125].astype(np.float32)
    # White signboard stays neutral (blue channel does not surge ahead of red), while sky cools noticeably
    assert abs(float(sign_pixel[2]) - float(sign_pixel[0])) < 6.0
    assert float(sky_pixel[2]) - float(sky_pixel[0]) > 45.0


def test_four_new_slots_graceful_fallback_without_installed_weights(tmp_path: Path) -> None:
    mgr, _ = _build_manager(tmp_path, [])
    suite = HeavyAIVisionSuite(mgr)
    img = np.full((128, 128, 3), 150, dtype=np.uint8)

    assert suite.predict_human_parsing(img) is None
    assert suite.detect_faces(img) is None
    assert suite.predict_face_demographics(img) is None
    assert suite.predict_scene_parsing(img) is None
    slots = mgr.active_slot_states()
    assert slots["human_parsing"]["fallback_engine"] == "v3-mediapipe-multiclass"
    assert slots["face_detector"]["fallback_engine"] == "v3-mediapipe-facemesh"
    assert slots["demographics"]["fallback_engine"] == "v3-geometric-demographics"
    assert slots["scene_parsing"]["fallback_engine"] == "v4-depth-color-sky"


def test_ade20k_preserves_tv_monitor_and_signboard_without_reusing_legacy_maps(tmp_path, monkeypatch) -> None:
    model = "upernet-convnext-tiny-ade20k"
    manager, _ = _build_manager(tmp_path, [model])
    suite = HeavyAIVisionSuite(manager)
    calls = []

    def scene(_session, _names, _inputs):
        calls.append(1)
        logits = np.full((1, 150, 96, 96), -8.0, dtype=np.float32)
        for i, class_id in enumerate((89, 143, 43, 2)):
            logits[0, class_id, :, i * 24:(i + 1) * 24] = 8.0
        return [logits]

    monkeypatch.setattr(_HeavyPerceptionFakeSession, "run", scene)
    image = np.full((192, 192, 3), 214, np.uint8)
    stale = {name: np.zeros((192, 192), np.uint8) for name in (
        "sky", "signboard", "building_structure", "water", "vegetation", "person",
    )}
    manager.map_cache.put("display", "scene_parsing", model, stale, "192x192")
    for _ in range(2):
        result = suite.predict_scene_parsing(image, source_sha256="display")
        assert result is not None
        for x in (24, 72, 120):
            assert result.signboard[45, x] > 0.97
            assert result.sky[45, x] < 0.01
        assert result.sky[45, 168] > 0.97
        assert result.signboard[45, 168] < 0.01
    assert len(calls) == 1


def test_scene_cache_replays_full_precision_and_only_expands_requested_masks(tmp_path, monkeypatch) -> None:
    from portrait_craft.ai_runtime import heavy_perception as perception

    manager, _ = _build_manager(tmp_path, ["upernet-convnext-tiny-ade20k"])
    suite = HeavyAIVisionSuite(manager)
    image = np.random.default_rng(811).integers(0, 255, (377, 613, 3), dtype=np.uint8)
    calls = []
    expand = perception._expand_scene_channel

    def record(grid, size):
        calls.append((grid.shape, size))
        return expand(grid, size)

    monkeypatch.setattr(perception, "_expand_scene_channel", record)
    ctx = SemanticMaskContext(full_size=(613, 377), full_source_u8=image, vision_suite=suite)
    sign = ctx.predict_signboard(keep_sky=False)
    assert sign is not None and len(calls) == 1
    assert calls[0][0][0] < 377 and calls[0][1] == (377, 613)
    ctx = SemanticMaskContext(full_size=(613, 377), full_source_u8=image, vision_suite=suite)
    np.testing.assert_array_equal(sign, ctx.predict_signboard(keep_sky=True))
    assert len(calls) == 2
    sky = ctx.get_full("sky")
    assert len(calls) == 2
    full = suite.predict_scene_parsing(image)
    assert full is not None
    np.testing.assert_array_equal(sky, full.sky)
    np.testing.assert_array_equal(sign, full.signboard)
    full.sky.fill(0.5)
    full.signboard.fill(0.25)
    replay = suite.predict_scene_parsing(image)
    assert replay is not None
    np.testing.assert_array_equal(sky, replay.sky)
    np.testing.assert_array_equal(sign, replay.signboard)
    np.testing.assert_array_equal(full.person, replay.person)
    np.testing.assert_array_equal(full.water, replay.water)
    assert manager.pool.status().loaded_models[0]["use_count"] == 1


def test_scene_cache_keeps_the_model_grid_even_with_a_small_memory_budget(tmp_path: Path) -> None:
    from portrait_craft.ai_runtime.cache import AssetMapCache

    manager, pool = _build_manager(tmp_path, ["upernet-convnext-tiny-ade20k"])
    suite = HeavyAIVisionSuite(manager)
    image = np.full((177, 251, 3), 210, np.uint8)
    for items in (1, 2, 3):
        manager.map_cache = AssetMapCache(max_memory_items=items, max_memory_bytes=4 << 20)
        for _ in range(2):
            scene = suite.predict_scene_background(image, include_sky=True)
            assert scene is not None and scene.sky is not None
        assert pool.status().loaded_models[0]["use_count"] == items

    manager.map_cache = AssetMapCache(cache_dir=tmp_path / "scores")
    initial = suite.predict_scene_background(image, include_sky=True)
    assert initial is not None and initial.sky is not None
    assert len(list((tmp_path / "scores" / "maps").glob("*.npz"))) == 1
    manager.map_cache.clear()
    replay = suite.predict_scene_background(image, include_sky=True)
    assert replay is not None and replay.sky is not None
    assert pool.status().loaded_models[0]["use_count"] == 4
    np.testing.assert_array_equal(initial.sky, replay.sky)
    np.testing.assert_array_equal(initial.signboard, replay.signboard)


def test_perception_softmax_preserves_read_only_logits_and_float32_probabilities() -> None:
    from portrait_craft.ai_runtime.heavy_perception import _softmax_logits

    rng = np.random.default_rng(232)
    for channels in (18, 19, 28, 150):
        logits = rng.normal(0, 14, (channels, 23, 37)).astype(np.float32)[:, ::-1, :]
        logits.setflags(write=False)
        shifted = logits - np.max(logits, axis=0, keepdims=True)
        weights = np.exp(np.clip(shifted, -30.0, 30.0))
        expected = weights / np.maximum(weights.sum(axis=0, keepdims=True), 1e-6)
        np.testing.assert_array_equal(_softmax_logits(logits), expected)


def test_interactive_mask_reuses_exact_features_across_memory_and_disk_hits(tmp_path: Path) -> None:
    from portrait_craft.ai_runtime.cache import AssetMapCache

    model = SimpleNamespace(id="sam2", input_size=128, preprocess={})
    names = ("image_embed", "high_res_0", "high_res_1")
    outputs = [np.full((1, 2, 8, 8), 1.00017 + i, np.float32) for i in range(3)]
    count = []

    def encode(_names, _feed):
        count.append(1)
        return outputs

    def decode(_names, feed):
        for key, reference in zip(names, outputs, strict=True):
            np.testing.assert_array_equal(feed[key], reference)
        return [np.full((1, 1, 32, 32), 0.5, np.float32), np.array([[0.87]], np.float32)]

    features = [_FakeIO(k, list(value.shape)) for k, value in zip(names, outputs, strict=True)]
    encoder = SimpleNamespace(
        get_inputs=lambda: [_FakeIO("image", [1, 3, 128, 128])],
        get_outputs=lambda: features, run=encode,
    )
    decoder = SimpleNamespace(
        get_inputs=lambda: [*features, _FakeIO("point_coords", [1, 1, 2])],
        get_outputs=lambda: [_FakeIO("mask_logits", [1, 1, 32, 32]), _FakeIO("iou", [1, 1])],
        run=decode,
    )
    provider = "CPUExecutionProvider"
    loaded = SimpleNamespace(session=encoder, model_id=model.id, provider=provider)
    pool = SimpleNamespace(
        acquire_auxiliary=lambda *args, **kwargs: decoder,
        run_with_oom_guard=lambda _candidates, run, **kwargs: SimpleNamespace(value=run(loaded, 0)),
    )
    cache = AssetMapCache(cache_dir=tmp_path)
    suite = HeavyAIVisionSuite(SimpleNamespace(
        catalog={model.id: model}, pool=pool, map_cache=cache,
        snapshot=SimpleNamespace(
            active_profile=SimpleNamespace(tile_size=256), selected_provider=provider, available_providers=[],
        ),
        resolve_slot_candidates=lambda _slot: [(model, tmp_path)],
        resolve_auxiliary_by_role=lambda _spec, _role: tmp_path / "decoder",
    ))
    image = np.full((92, 155, 3), 87, np.uint8)
    for index in range(3):
        if index == 2:
            cache.clear()
        result = suite.predict_interactive_mask(image, points=[(51.0 + index, 23.5)], labels=[1])
        assert result is not None and result.model_id == model.id
        assert len(count) == 1
