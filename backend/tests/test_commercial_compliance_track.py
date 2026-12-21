"""Comprehensive tests for the Commercial Compliance Track (T0-T6 shared schema,
strictly permissive commercial manifest, new commercial ONNX adapters, auxiliary weight
lifecycle, and shared `/v1/capabilities` + `/v1/slots/{slot}` cloud worker protocol).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from portrait_craft.ai_runtime import (
    ALL_CAPABILITY_SLOTS,
    TIER_CODE_MAP,
    TIER_ORDER,
    AuxiliaryWeightFile,
    CommercialComplianceError,
    CullingEmbeddingResult,
    GPUDeviceInfo,
    HardwareProfiler,
    InteractiveMaskResult,
    ModelCatalog,
    ModelManager,
    ModelPool,
    ModelSecurityError,
    ModelSpec,
    build_tier_profiles,
    is_cloud_tier,
    load_builtin_manifest,
    recommend_cloud_tier,
    resolve_ultra_memory_class,
    validate_commercial_compliance,
)
from portrait_craft.ai_runtime.manifest import (
    ALLOWED_DOWNLOAD_HOSTS,
    PERMISSIVE_COMMERCIAL_LICENSES,
)
from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
from portrait_craft.api.app import create_app
from portrait_craft.api.cloud_worker import create_cloud_worker_app
from portrait_craft.compute.cloud_provider import (
    CloudComputeProvider,
    CloudProviderError,
    decode_slot_depth_u16_b64,
    decode_slot_mask_b64,
    decode_slot_normals_b64,
)
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.runtime import create_container


class _MockIO:
    def __init__(self, name: str, shape: list[int | str], type_str: str = "tensor(float)") -> None:
        self.name = name
        self.shape = shape
        self.type = type_str


class _CommercialAdaptersMockSession:
    """In-memory mock ORT session verifying exact I/O contracts of every new commercial adapter."""

    def __init__(self, model_path: Path, providers: list[str] | tuple[str, ...]) -> None:
        self.model_path = model_path
        self.providers = list(providers)
        self.calls: list[dict[str, np.ndarray]] = []
        name = model_path.name.lower()

        if "da3_s_" in name or "depth-anything-v3-small" in name:
            self.kind = "da3_small_rel"
            self._inputs = [_MockIO("images", [1, 3, 378, 504], "tensor(float)")]
            self._outputs = [_MockIO("depth", [1, 378, 504], "tensor(float)")]
        elif "da3_mono_large" in name or "depth-anything-v3-mono" in name:
            self.kind = "da3_mono_large"
            self._inputs = [_MockIO("pixel_values", [1, 3, "h", "w"], "tensor(float16)")]
            self._outputs = [_MockIO("predicted_depth", [1, 1, "h", "w"], "tensor(float16)")]
        elif "metric3d" in name:
            self.kind = "metric3d"
            self._inputs = [_MockIO("pixel_values", [1, 3, "h", "w"], "tensor(float)")]
            self._outputs = [
                _MockIO("predicted_depth", [1, "h", "w"], "tensor(float)"),
                _MockIO("predicted_normal", [1, 3, "h", "w"], "tensor(float)"),
                _MockIO("normal_confidence", [1, "h", "w"], "tensor(float)"),
            ]
        elif "schp" in name:
            self.kind = "schp_atr_18"
            self._inputs = [_MockIO("input", [1, 3, 512, 512], "tensor(float)")]
            self._outputs = [_MockIO("output", [1, 18, 128, 128], "tensor(float)")]
        elif "fairface_gender" in name:
            self.kind = "fairface_gender"
            self._inputs = [_MockIO("pixel_values", [1, 3, 224, 224], "tensor(float)")]
            self._outputs = [_MockIO("logits", [1, 2], "tensor(float)")]
        elif "fairface_age" in name:
            self.kind = "fairface_age"
            self._inputs = [_MockIO("pixel_values", [1, 3, 224, 224], "tensor(float)")]
            self._outputs = [_MockIO("logits", [1, 9], "tensor(float)")]
        elif "sam2_1_hiera_tiny_decoder" in name:
            self.kind = "sam2_decoder"
            self._inputs = [
                _MockIO("image_embed", [1, 256, 64, 64], "tensor(float)"),
                _MockIO("high_res_0", [1, 32, 256, 256], "tensor(float)"),
                _MockIO("high_res_1", [1, 64, 128, 128], "tensor(float)"),
                _MockIO("point_coords", [1, "n", 2], "tensor(float)"),
                _MockIO("point_labels", [1, "n"], "tensor(int64)"),
            ]
            self._outputs = [
                _MockIO("mask_logits", [1, 4, 256, 256], "tensor(float)"),
                _MockIO("iou", [1, 4], "tensor(float)"),
            ]
        elif "sam2" in name:
            self.kind = "sam2_encoder"
            self._inputs = [_MockIO("image", [1, 3, 1024, 1024], "tensor(float)")]
            self._outputs = [
                _MockIO("image_embed", [1, 256, 64, 64], "tensor(float)"),
                _MockIO("high_res_0", [1, 32, 256, 256], "tensor(float)"),
                _MockIO("high_res_1", [1, 64, 128, 128], "tensor(float)"),
            ]
        elif "siglip2" in name:
            self.kind = "siglip2"
            self._inputs = [_MockIO("pixel_values", [1, 3, 224, 224], "tensor(float)")]
            self._outputs = [
                _MockIO("last_hidden_state", [1, 196, 768], "tensor(float)"),
                _MockIO("pooler_output", [1, 768], "tensor(float)"),
            ]
        elif "birefnet" in name:
            self.kind = "matte"
            self._inputs = [_MockIO("input_image", [1, 3, 256, 256], "tensor(float16)")]
            self._outputs = [_MockIO("matte", [1, 1, 256, 256], "tensor(float)")]
        else:
            raise AssertionError(f"Unexpected mock model path: {model_path}")

    def get_inputs(self) -> list[_MockIO]:
        return self._inputs

    def get_outputs(self) -> list[_MockIO]:
        return self._outputs

    def get_providers(self) -> list[str]:
        return self.providers

    def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append({k: np.array(v, copy=True) for k, v in feeds.items()})
        if self.kind == "da3_small_rel":
            t = feeds["images"]
            assert t.shape == (1, 3, 378, 504)
            # Relative depth: small value (0.5) on right half (which becomes bottom of portrait after CCW),
            # large value (10.0) on left half (far sky/top of portrait).
            depth = np.full((1, 378, 504), 10.0, dtype=np.float32)
            depth[0, :, 252:] = 0.5
            return [depth]

        if self.kind == "da3_mono_large":
            t = feeds["pixel_values"]
            assert t.dtype == np.float16
            _, _, h, w = t.shape
            assert h == w and h in {252, 364, 518, 728, 1036}
            # Disparity: near center = 4.0, far border = 0.1, inject one NaN to test robustness
            disp = np.full((1, 1, h, w), 0.1, dtype=np.float16)
            disp[0, 0, h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = np.float16(4.0)
            disp[0, 0, 0, 0] = np.float16(np.nan)
            return [disp]

        if self.kind == "metric3d":
            t = feeds["pixel_values"]
            _, _, h, w = t.shape
            assert h % 14 == 0 and w % 14 == 0
            # Verify raw 0..255 float RGB input (NOT divided by 255!)
            assert float(t.max()) > 50.0, f"Metric3D expects raw 0..255 float RGB, got max={t.max()}"
            normal = np.zeros((1, 3, h, w), dtype=np.float32)
            normal[0, 0, :, :] = 0.2
            normal[0, 1, :, :] = -0.1
            normal[0, 2, :, :] = 0.97
            depth = np.ones((1, h, w), dtype=np.float32)
            conf = np.full((1, h, w), 0.99, dtype=np.float32)
            return [depth, normal, conf]

        if self.kind == "schp_atr_18":
            logits = np.full((1, 18, 128, 128), -5.0, dtype=np.float32)
            logits[0, 0, :, :] = 3.0  # background
            logits[0, 2, 0:24, 40:88] = 8.0  # hair
            logits[0, 11, 24:48, 44:84] = 8.0  # face
            logits[0, 4, 48:96, 36:92] = 8.0  # upper-clothes
            logits[0, 14, 56:88, 16:36] = 8.0  # left-arm skin
            logits[0, 9, 108:124, 44:60] = 8.0  # left-shoe
            return [logits]

        if self.kind == "fairface_age":
            t = feeds["pixel_values"]
            mean_v = float(np.mean(t))
            logits = np.full((1, 9), -4.0, dtype=np.float32)
            if mean_v > 0.5:
                logits[0, 1] = 8.0  # "3-9" child
            elif mean_v < -0.5:
                logits[0, 7] = 8.0  # "60-69" senior
            else:
                logits[0, 3] = 8.0  # "20-29" adult
            return [logits]

        if self.kind == "fairface_gender":
            t = feeds["pixel_values"]
            mean_v = float(np.mean(t))
            # id2label: 0=Female, 1=Male
            if mean_v > 0.0:
                return [np.array([[4.0, -3.0]], dtype=np.float32)]  # Female
            return [np.array([[-3.0, 4.0]], dtype=np.float32)]  # Male

        if self.kind == "sam2_encoder":
            return [
                np.ones((1, 256, 64, 64), dtype=np.float32) * 0.25,
                np.ones((1, 32, 256, 256), dtype=np.float32) * 0.5,
                np.ones((1, 64, 128, 128), dtype=np.float32) * 0.75,
            ]

        if self.kind == "sam2_decoder":
            coords = feeds["point_coords"]
            labels = feeds["point_labels"]
            assert coords.ndim == 3 and coords.shape[2] == 2
            assert labels.ndim == 2 and labels.shape[1] == coords.shape[1]
            masks = np.full((1, 4, 256, 256), -6.0, dtype=np.float32)
            # Make mask index 2 have highest IoU and highlight a circle around the first prompt point
            px = int(np.clip(coords[0, 0, 0] / 4.0, 16, 239))
            py = int(np.clip(coords[0, 0, 1] / 4.0, 16, 239))
            masks[0, 2, max(0, py - 32) : min(256, py + 32), max(0, px - 32) : min(256, px + 32)] = 7.0
            iou = np.array([[0.42, 0.55, 0.94, 0.61]], dtype=np.float32)
            return [masks, iou]

        if self.kind == "siglip2":
            t = feeds["pixel_values"]
            assert float(t.min()) >= -1.05 and float(t.max()) <= 1.05
            vec = np.linspace(1.0, 2.0, 768, dtype=np.float32)[None, :]
            hidden = np.zeros((1, 196, 768), dtype=np.float32)
            return [hidden, vec]

        if self.kind == "matte":
            logits = np.full((1, 1, 256, 256), -5.0, dtype=np.float32)
            logits[0, 0, 64:192, 64:192] = 6.0
            return [logits]

        raise AssertionError(f"Unhandled mock kind {self.kind}")

    def close(self) -> None:
        return None


def _make_profiler(vram_total_mb: int, *, gpu_name: str = "NVIDIA GeForce RTX 2080") -> HardwareProfiler:
    return HardwareProfiler(
        ram_probe=lambda: (32768, 24000),
        ort_probe=lambda: (True, "1.20.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        gpu_probe=lambda _r, _p: GPUDeviceInfo(
            name=gpu_name,
            vendor="nvidia" if vram_total_mb > 0 else "cpu",
            vram_total_mb=vram_total_mb,
            vram_free_mb=max(0, vram_total_mb - 512),
            discrete=vram_total_mb >= 3584,
            compute_capability="7.5" if vram_total_mb == 8192 else "8.9",
            fp16_supported=vram_total_mb > 0,
            bf16_supported=vram_total_mb >= 12288,
            backend="cuda" if vram_total_mb > 0 else "cpu",
        ),
    )


# ---------------------------------------------------------------------------
# 1. Strict Commercial Manifest & License Schema Guardrails
# ---------------------------------------------------------------------------


def test_builtin_manifest_is_100_percent_commercial_safe_and_verified() -> None:
    catalog = load_builtin_manifest(require_commercial=True)
    assert catalog.version == 2
    assert len(catalog.models) >= 29
    assert validate_commercial_compliance(catalog) == []

    for spec in catalog.models:
        assert spec.commercial_ok is True
        assert spec.license_tier == "commercial_safe"
        assert spec.license in PERMISSIVE_COMMERCIAL_LICENSES
        assert spec.is_commercial_safe is True
        assert len(spec.sha256) == 64
        assert spec.url.startswith("https://")
        assert any(h in spec.url for h in ALLOWED_DOWNLOAD_HOSTS)
        assert spec.attribution_notice, f"Missing attribution_notice for {spec.id}"
        for aux in spec.auxiliary_files:
            assert len(aux.sha256) == 64
            assert aux.size_bytes > 0
            assert aux.url.startswith("https://")


def test_commercial_compliance_validator_rejects_nc_and_conditional_models() -> None:
    # Cannot mark a CC-BY-NC-4.0 model as commercial_ok=True
    with pytest.raises(ValueError):
        ModelSpec(
            id="bad-nc-claimed-ok",
            name="Bad NC",
            slot="relight",
            tier="pro",
            min_vram_gb=4.0,
            est_vram_mb=1200,
            size_mb=100.0,
            size_bytes=1024,
            license="CC-BY-NC-SA-4.0",
            license_tier="commercial_safe",
            commercial_ok=True,
            sha256="a" * 64,
            url="https://huggingface.co/example/moge/resolve/main/model.onnx",
            filename="moge.onnx",
            input_size=518,
        )

    # Non-commercial and conditional community specs are valid in overlay catalogs,
    # but MUST fail validate_commercial_compliance().
    overlay = ModelCatalog(
        version=2,
        models=[
            ModelSpec(
                id="overlay-cond-sapiens2",
                name="Sapiens2 (Conditional)",
                slot="human_parsing",
                tier="pro",
                min_vram_gb=4.0,
                est_vram_mb=1200,
                size_mb=400.0,
                size_bytes=1024,
                license="Meta Sapiens2 License",
                license_tier="conditional_community",
                commercial_ok=False,
                sha256="b" * 64,
                url="https://huggingface.co/example/sapiens2/resolve/main/seg.onnx",
                filename="sapiens2_seg.onnx",
                input_size=1024,
            ),
            ModelSpec(
                id="overlay-nc-objectclear",
                name="ObjectClear (NC)",
                slot="inpaint",
                tier="ultra",
                min_vram_gb=12.0,
                est_vram_mb=8000,
                size_mb=1200.0,
                size_bytes=1024,
                license="NTU S-Lab License 1.0",
                license_tier="personal_non_commercial",
                commercial_ok=False,
                sha256="c" * 64,
                url="https://huggingface.co/example/objectclear/resolve/main/model.onnx",
                filename="objectclear.onnx",
                input_size=1024,
            ),
        ],
    )
    violations = validate_commercial_compliance(overlay)
    assert len(violations) >= 2
    assert any("overlay-cond-sapiens2" in v for v in violations)
    assert any("overlay-nc-objectclear" in v for v in violations)
    assert overlay.commercial_subset().models == []

    # CommercialComplianceError raised when strict commercial validation fails
    with pytest.raises(CommercialComplianceError):
        if violations:
            raise CommercialComplianceError("; ".join(violations))


# ---------------------------------------------------------------------------
# 2. Shared T0-T6 Local & Cloud VRAM Thresholds (Section 0.1 Contract)
# ---------------------------------------------------------------------------


def test_shared_t0_to_t6_local_and_cloud_thresholds_match_section_0_contract() -> None:
    assert TIER_ORDER == (
        "lite",
        "standard",
        "pro",
        "pro_max",
        "ultra",
        "cloud_studio",
        "cloud_flagship",
    )
    assert [TIER_CODE_MAP[t] for t in TIER_ORDER] == ["T0", "T1", "T2", "T3", "T4", "T5", "T6"]
    assert len(ALL_CAPABILITY_SLOTS) == 20

    # Local boundaries
    assert _make_profiler(2048).profile().recommended_tier == "lite"
    assert _make_profiler(3584).profile().recommended_tier == "standard"
    assert _make_profiler(7168).profile().recommended_tier == "pro"
    assert _make_profiler(8192).profile().recommended_tier == "pro"
    assert _make_profiler(10752).profile().recommended_tier == "pro_max"
    assert _make_profiler(12288).profile().recommended_tier == "pro_max"

    snap_16g = _make_profiler(16384, gpu_name="RTX 4080").profile()
    assert snap_16g.recommended_tier == "ultra"
    assert snap_16g.ultra_memory_class == "16gb"

    snap_24g = _make_profiler(24576, gpu_name="RTX 4090").profile()
    assert snap_24g.recommended_tier == "ultra"
    assert snap_24g.ultra_memory_class == "24gb_plus"
    assert resolve_ultra_memory_class(21504) == "24gb_plus"

    # Cloud boundaries (Colab L4 24G, A100 40G / L40S 48G, A100 80G / G4 96G / H100 80G)
    assert recommend_cloud_tier(24576) == ("ultra", "24gb_plus")
    assert recommend_cloud_tier(40960) == ("cloud_studio", None)
    assert recommend_cloud_tier(49152) == ("cloud_studio", None)
    assert recommend_cloud_tier(81920) == ("cloud_flagship", None)
    assert recommend_cloud_tier(98304) == ("cloud_flagship", None)

    assert is_cloud_tier("cloud_studio") is True
    assert is_cloud_tier("cloud_flagship") is True
    assert is_cloud_tier("ultra") is False

    # Profiling local RTX 2080 8GB with remote 96GB G4 cloud GPU upgrades recommended tier to T6
    local_plus_cloud = _make_profiler(8192).profile(cloud_vram_total_mb=98304)
    assert local_plus_cloud.recommended_tier == "cloud_flagship"
    assert local_plus_cloud.active_profile.tier_code == "T6"

    # Every tier T0..T6 has all 20 slots and only commercial-safe recommended models
    catalog = load_builtin_manifest(require_commercial=True)
    profiles = build_tier_profiles(snap_24g.gpu)
    for tier in TIER_ORDER:
        prof = profiles[tier]
        assert set(prof.recommended_models.keys()) == set(ALL_CAPABILITY_SLOTS)
        for slot, mid in prof.recommended_models.items():
            if mid is not None:
                spec = catalog.get(mid)
                assert spec is not None and spec.slot == slot and spec.is_commercial_safe


# ---------------------------------------------------------------------------
# 3. Auxiliary Weight Multi-File Download, Verify & Delete + Commercial Download Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auxiliary_files_download_verify_delete_and_nc_download_guard(tmp_path: Path) -> None:
    enc_bytes = b"SAM2-ENCODER-FAKE-ONNX"
    dec_bytes = b"SAM2-DECODER-FAKE-ONNX"
    sam_spec = ModelSpec(
        id="sam2-1-hiera-tiny",
        name="SAM 2.1 Test",
        slot="interactive_seg",
        tier="pro",
        recommended_tiers=["pro"],
        min_vram_gb=2.0,
        est_vram_mb=500,
        size_mb=0.1,
        size_bytes=len(enc_bytes),
        license="Apache-2.0",
        license_tier="commercial_safe",
        commercial_ok=True,
        sha256=hashlib.sha256(enc_bytes).hexdigest(),
        url="https://huggingface.co/cstr/sam2.1-hiera-tiny-ONNX/resolve/main/encoder.onnx",
        filename="sam2_1_hiera_tiny_encoder.onnx",
        auxiliary_files=[
            AuxiliaryWeightFile(
                filename="sam2_1_hiera_tiny_decoder.onnx",
                url="https://huggingface.co/cstr/sam2.1-hiera-tiny-ONNX/resolve/main/decoder.onnx",
                sha256=hashlib.sha256(dec_bytes).hexdigest(),
                size_bytes=len(dec_bytes),
                role="mask_decoder",
            )
        ],
        input_size=1024,
    )
    nc_spec = ModelSpec(
        id="personal-only-nc",
        name="Personal NC Model",
        slot="depth",
        tier="pro",
        min_vram_gb=4.0,
        est_vram_mb=1200,
        size_mb=0.1,
        size_bytes=8,
        license="CC-BY-NC-4.0",
        license_tier="personal_non_commercial",
        commercial_ok=False,
        sha256=hashlib.sha256(b"nc-bytes").hexdigest(),
        url="https://huggingface.co/example/nc/resolve/main/model.onnx",
        filename="nc.onnx",
        input_size=518,
    )

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("encoder.onnx"):
            return httpx.Response(200, content=enc_bytes, headers={"content-length": str(len(enc_bytes))})
        if request.url.path.endswith("decoder.onnx"):
            return httpx.Response(200, content=dec_bytes, headers={"content-length": str(len(dec_bytes))})
        return httpx.Response(404)

    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=_make_profiler(8192),
        catalog=ModelCatalog(version=2, models=[sam_spec]),
        extra_catalog=ModelCatalog(version=2, models=[nc_spec]),
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport)),
    )

    # Commercial-only mode blocks downloading non-commercial overlay models
    mgr.set_runtime_config(commercial_only=True)
    with pytest.raises(ModelSecurityError, match="commercial_only"):
        await mgr.download_model("personal-only-nc")

    # Downloading SAM 2.1 fetches & SHA-256-verifies both encoder.onnx and decoder.onnx
    prog = await mgr.download_model("sam2-1-hiera-tiny")
    assert prog.status == "completed"
    assert mgr.is_installed("sam2-1-hiera-tiny") is True
    aux_path = mgr.resolve_auxiliary_by_role(sam_spec, "mask_decoder")
    assert aux_path is not None and aux_path.read_bytes() == dec_bytes
    assert mgr.verify_model("sam2-1-hiera-tiny")["verified"] is True

    # Corrupting auxiliary file causes verify_model() to fail cleanly
    aux_path.write_bytes(b"corrupted")
    assert mgr.verify_model("sam2-1-hiera-tiny")["verified"] is False

    # Deleting model removes both primary and auxiliary weights cleanly
    assert mgr.delete_model("sam2-1-hiera-tiny")["deleted"] is True
    assert not aux_path.exists()
    assert mgr.is_installed("sam2-1-hiera-tiny") is False


# ---------------------------------------------------------------------------
# 4. New Commercial ONNX Adapters (DA3, Metric3D v2, SCHP ATR-18, FairFace, SAM 2.1, SigLIP 2)
# ---------------------------------------------------------------------------


def _setup_commercial_suite(tmp_path: Path, model_ids: list[str], *, include_aux: bool = True) -> tuple[ModelManager, HeavyAIVisionSuite, list[_CommercialAdaptersMockSession]]:
    catalog = load_builtin_manifest(require_commercial=True)
    sessions: list[_CommercialAdaptersMockSession] = []

    def _factory(path: Path, provs: Any) -> _CommercialAdaptersMockSession:
        sess = _CommercialAdaptersMockSession(path, provs)
        sessions.append(sess)
        return sess

    pool = ModelPool(vram_budget_mb=14336, max_loaded_models=6, session_factory=_factory)
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=_make_profiler(16384, gpu_name="RTX 4080"),
        catalog=catalog,
        pool=pool,
        strict_commercial_edition=True,
    )
    for mid in model_ids:
        spec = catalog.get(mid)
        assert spec is not None
        p = mgr.resolve_model_path(spec)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fake-commercial-onnx")
        if include_aux:
            for aux in spec.auxiliary_files:
                ap = mgr.resolve_auxiliary_path(spec, aux)
                ap.parent.mkdir(parents=True, exist_ok=True)
                ap.write_bytes(b"fake-commercial-aux-onnx")
    return mgr, HeavyAIVisionSuite(mgr), sessions


def test_commercial_da3_depth_adapters_mono_disparity_and_portrait_relative_inversion(tmp_path: Path) -> None:
    # 1) DA3 Mono-Large (Apache-2.0): float16 + discrete supported_sizes snapping + NaN-safe disparity
    mgr1, suite1, sessions1 = _setup_commercial_suite(tmp_path / "mono", ["depth-anything-v3-mono-large-q4f16"])
    img = np.full((120, 160, 3), 140, dtype=np.uint8)
    res1 = suite1.predict_depth(img)
    assert res1 is not None
    dmap1, mid1 = res1
    assert mid1 == "depth-anything-v3-mono-large-q4f16"
    assert dmap1.shape == (120, 160)
    assert np.all(np.isfinite(dmap1))
    assert float(dmap1[60, 80]) > 0.85  # near center
    assert float(dmap1[5, 5]) < 0.15  # far corner
    assert sessions1[0].calls[0]["pixel_values"].dtype == np.float16

    # 2) DA3 Small (Apache-2.0): static 378x504 + portrait CW/CCW rotation + relative->disparity inversion
    mgr2, suite2, _ = _setup_commercial_suite(tmp_path / "small", ["depth-anything-v3-small-int8"])
    portrait = np.full((240, 160, 3), 120, dtype=np.uint8)  # H > W portrait triggers rotation
    res2 = suite2.predict_depth(portrait)
    assert res2 is not None
    dmap2, mid2 = res2
    assert mid2 == "depth-anything-v3-small-int8"
    assert dmap2.shape == (240, 160)
    # In mock da3_small_rel, right half of rotated image (low depth=0.5 -> high disparity after inversion)
    # unrotates CCW to TOP half of portrait! Verify near > far properly inverted.
    assert float(dmap2[30, 80]) > 0.85
    assert float(dmap2[210, 80]) < 0.15
    assert mgr1.config.commercial_only is True and mgr2.config.commercial_only is True


def test_commercial_metric3d_schp_fairface_sam2_and_siglip2_adapters(tmp_path: Path) -> None:
    mgr, suite, sessions = _setup_commercial_suite(
        tmp_path / "all",
        [
            "metric3d-v2-vits-normal-fp16",
            "schp-atr-18-int8",
            "fairface-age-vit-fp16",
            "sam2-1-hiera-tiny",
            "siglip2-base-vision-fp16",
        ],
        include_aux=True,
    )
    img = np.full((192, 192, 3), 180, dtype=np.uint8)

    # 1) Metric3D v2 (BSD-2-Clause): raw 0..255 float RGB input & unit +Z normals
    norm_res = suite.predict_surface_normals(img)
    assert norm_res is not None
    normals, norm_id = norm_res
    assert norm_id == "metric3d-v2-vits-normal-fp16"
    assert normals.shape == (192, 192, 3)
    assert float(np.median(normals[:, :, 2])) > 0.9
    lengths = np.sqrt(np.sum(normals * normals, axis=-1))
    assert float(np.max(np.abs(lengths - 1.0))) < 1e-4

    # 2) SCHP ATR-18 (MIT): 18-class human parsing
    hp = suite.predict_human_parsing(img)
    assert hp is not None and hp.model_id == "schp-atr-18-int8"
    assert float(hp.hair[12, 96]) > 0.70
    assert float(hp.face_neck_skin[54, 96]) > 0.70
    assert float(hp.clothing[108, 96]) > 0.70
    assert float(hp.body_skin[108, 40]) > 0.70
    assert float(hp.body_skin[108, 96]) < 0.15  # clothing excluded from body skin
    assert float(hp.footwear[172, 78]) > 0.70

    # 3) FairFace ViT Age + Auxiliary Gender (Apache-2.0)
    child_crop = np.full((128, 128, 3), 240, dtype=np.uint8)
    pred_child = suite.predict_face_demographics(child_crop)
    assert pred_child is not None
    assert pred_child.model_id == "fairface-age-vit-fp16"
    assert pred_child.age_group == "child"
    assert pred_child.age_years < 10.0
    assert pred_child.gender_hint == "female"  # auxiliary gender head ran (0=Female)

    senior_crop = np.full((128, 128, 3), 15, dtype=np.uint8)
    pred_senior = suite.predict_face_demographics(senior_crop)
    assert pred_senior is not None
    assert pred_senior.age_group == "senior"
    assert pred_senior.gender_hint == "male"  # auxiliary gender head ran (1=Male)

    # FairFace without auxiliary gender file degrades cleanly to gender_hint="neutral"
    _, suite_no_aux, _ = _setup_commercial_suite(
        tmp_path / "no_aux", ["fairface-age-vit-fp16"], include_aux=False,
    )
    pred_neutral = suite_no_aux.predict_face_demographics(child_crop)
    assert pred_neutral is not None
    assert pred_neutral.age_group == "child"
    assert pred_neutral.gender_hint == "neutral"
    assert pred_neutral.confidence > 0.85

    # 4) SAM 2.1 Hiera Tiny (Apache-2.0): point + box prompts + cached encoder on second click
    sam_res1 = suite.predict_interactive_mask(
        img,
        points=[(96.0, 96.0)],
        labels=[1],
        box=(32.0, 32.0, 160.0, 160.0),
    )
    assert isinstance(sam_res1, InteractiveMaskResult)
    assert sam_res1.model_id == "sam2-1-hiera-tiny"
    assert sam_res1.iou_score == pytest.approx(0.94, abs=1e-3)
    assert float(sam_res1.mask[96, 96]) > 0.80
    assert int(sam_res1.binary_mask[96, 96]) == 255
    assert float(sam_res1.mask[4, 4]) < 0.20

    enc_sessions = [s for s in sessions if s.kind == "sam2_encoder"]
    assert len(enc_sessions) == 1 and len(enc_sessions[0].calls) == 1
    # Second click on same image hits cached encoder embeddings (zero extra encoder calls!)
    sam_res2 = suite.predict_interactive_mask(img, points=[(48.0, 48.0)], labels=[1])
    assert sam_res2 is not None
    assert len(enc_sessions[0].calls) == 1

    # 5) SigLIP 2 Vision (Apache-2.0): L2 unit-normalized embedding + cache hit
    cull_res = suite.predict_culling_embedding(img)
    assert isinstance(cull_res, CullingEmbeddingResult)
    assert cull_res.model_id == "siglip2-base-vision-fp16"
    assert cull_res.embedding.shape == (768,)
    assert float(np.linalg.norm(cull_res.embedding)) == pytest.approx(1.0, abs=1e-4)
    sig_sessions = [s for s in sessions if s.kind == "siglip2"]
    assert len(sig_sessions) == 1 and len(sig_sessions[0].calls) == 1
    cull_cached = suite.predict_culling_embedding(img)
    assert cull_cached is not None and len(sig_sessions[0].calls) == 1
    assert mgr.pool.unload_all() >= 1


# ---------------------------------------------------------------------------
# 5. Shared Cloud Slot Protocol (`/v1/capabilities` + `/v1/slots/{slot}`) & Compliance API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shared_cloud_slot_protocol_capabilities_slots_and_commercial_guardrails(
    tmp_path: Path,
) -> None:
    # Simulate a 96 GB Colab G4 / Cloud Flagship commercial worker with an overlay NC model present
    nc_spec = ModelSpec(
        id="overlay-nc-depth",
        name="NC Depth Overlay",
        slot="depth",
        tier="pro",
        min_vram_gb=4.0,
        est_vram_mb=1200,
        size_mb=100.0,
        size_bytes=16,
        license="CC-BY-NC-4.0",
        license_tier="personal_non_commercial",
        commercial_ok=False,
        sha256="d" * 64,
        url="https://huggingface.co/example/nc-depth/resolve/main/model.onnx",
        filename="nc_depth.onnx",
        input_size=518,
    )
    pool = ModelPool(
        vram_budget_mb=88000,
        max_loaded_models=6,
        session_factory=lambda p, provs: _CommercialAdaptersMockSession(p, provs),
    )
    mgr = ModelManager(
        models_dir=tmp_path / "worker_models",
        cache_dir=tmp_path / "worker_cache",
        profiler=_make_profiler(98304, gpu_name="NVIDIA RTX PRO 6000 Blackwell 96GB"),
        extra_catalog=ModelCatalog(version=2, models=[nc_spec]),
        pool=pool,
    )
    # Install commercial models + one non-commercial overlay file on disk
    for mid in (
        "birefnet-portrait-fp16",
        "depth-anything-v3-mono-large-fp16",
        "metric3d-v2-vitl-normal-fp16",
        "sam2-1-hiera-tiny",
        "siglip2-so400m-vision-fp16",
        "overlay-nc-depth",
    ):
        spec = mgr.catalog.get(mid)
        assert spec is not None
        p = mgr.resolve_model_path(spec)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"worker-weight")
        for aux in spec.auxiliary_files:
            ap = mgr.resolve_auxiliary_path(spec, aux)
            ap.parent.mkdir(parents=True, exist_ok=True)
            ap.write_bytes(b"worker-aux")

    local_compute = LocalComputeProvider(model_manager=mgr)
    worker_app = create_cloud_worker_app(
        local_compute=local_compute,
        worker_token="test-secret-token",
        commercial_only=True,
    )

    transport = httpx.ASGITransport(app=worker_app)
    async with httpx.AsyncClient(transport=transport, base_url="https://cloud.example.test") as client:
        # Missing auth rejected with 401
        unauth = await client.get("/v1/capabilities")
        assert unauth.status_code == 401

        provider = CloudComputeProvider(
            base_url="https://cloud.example.test",
            token="test-secret-token",
            client=client,
        )

        # 1) GET /v1/capabilities reports 96GB -> cloud_flagship (T6), commercial_only=True,
        #    and strictly hides overlay-nc-depth from installed_models!
        cap_res = await provider.fetch_capabilities()
        assert cap_res["ok"] is True
        caps = cap_res["capabilities"]
        assert caps["protocol_version"] == "2.0"
        assert caps["remote_tier"] == "cloud_flagship"
        assert caps["commercial_only"] is True
        assert caps["allowed_license_tiers"] == ["commercial_safe"]
        reported_ids = {m["id"] for m in caps["installed_models"]}
        assert "birefnet-portrait-fp16" in reported_ids
        assert "overlay-nc-depth" not in reported_ids

        # 2) POST /v1/slots/{slot} roundtrips for matte, depth (16-bit), relight, interactive_seg, culling_iq
        img = np.full((128, 128, 3), 160, dtype=np.uint8)

        matte_resp = await provider.run_slot("matte", img)
        assert matte_resp["model_id"] == "birefnet-portrait-fp16"
        assert matte_resp["commercial_ok"] is True
        matte_arr = decode_slot_mask_b64(matte_resp["output"]["matte_png_b64"])
        assert matte_arr.shape == (128, 128) and float(matte_arr[64, 64]) > 0.8

        depth_resp = await provider.run_slot("depth", img)
        assert depth_resp["model_id"] == "depth-anything-v3-mono-large-fp16"
        depth_arr = decode_slot_depth_u16_b64(depth_resp["output"]["depth_png_b64"])
        assert depth_arr.shape == (128, 128) and float(depth_arr[64, 64]) > 0.8

        relight_resp = await provider.run_slot("relight", img)
        assert relight_resp["model_id"] == "metric3d-v2-vitl-normal-fp16"
        normals_arr = decode_slot_normals_b64(relight_resp["output"]["normals_png_b64"])
        assert normals_arr.shape == (128, 128, 3) and float(np.median(normals_arr[:, :, 2])) > 0.85

        sam_resp = await provider.run_slot(
            "interactive_seg",
            img,
            params={"points": [[64, 64]], "labels": [1]},
        )
        assert sam_resp["model_id"] == "sam2-1-hiera-tiny"
        assert sam_resp["output"]["iou_score"] == pytest.approx(0.94, abs=1e-3)

        cull_resp = await provider.run_slot("culling_iq", img)
        assert cull_resp["model_id"] == "siglip2-so400m-vision-fp16"
        assert cull_resp["output"]["dim"] == 768

        # 3) Explicit request for a non-commercial model is blocked with HTTP 403 by commercial worker
        with pytest.raises(CloudProviderError, match="403"):
            await provider.run_slot("depth", img, model_id="overlay-nc-depth")

        # 4) Unknown slot returns HTTP 404
        bad_slot = await client.post(
            "/v1/slots/nonexistent_slot",
            json={"image_b64": "a" * 32},
            headers={"Authorization": "Bearer test-secret-token"},
        )
        assert bad_slot.status_code == 404

    # 5) Client-side guardrail rejects rogue non-commercial responses even from an untrusted remote worker
    rogue_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={
                "slot": "depth",
                "model_id": "rogue-nc-model",
                "license": "CC-BY-NC-4.0",
                "license_tier": "personal_non_commercial",
                "commercial_ok": False,
                "output": {},
            },
        )
    )
    async with httpx.AsyncClient(transport=rogue_transport) as rogue_client:
        rogue_provider = CloudComputeProvider(
            base_url="https://rogue.example.test",
            token="tok",
            client=rogue_client,
        )
        with pytest.raises(CloudProviderError, match="Commercial compliance guardrail"):
            await rogue_provider.run_slot("depth", np.zeros((32, 32, 3), dtype=np.uint8), require_commercial=True)


def test_api_system_compliance_endpoint_reports_clean_commercial_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PORTRAIT_CRAFT_MODELS_DIR", str(tmp_path / "models"))
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path / "out"],
        edition="commercial",
    )
    app = create_app(container, require_admin_token=False)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.get("/api/system/compliance")
        assert resp.status_code == 200
        body = resp.json()
        assert body["manifest_version"] == 2
        assert body["commercial_only"] is True
        assert body["audit"]["catalog_commercial_compliant"] is True
        assert body["audit"]["active_policy_compliant"] is True
        assert body["audit"]["violations"] == []
        assert body["audit"]["catalog_model_count"] == body["audit"]["commercial_safe_count"]
        assert body["notice_file"].endswith("NOTICE.md")


def test_extended_onnx_overlay_unlocks_face_parsing_and_face_restore_when_commercial_only_disabled(
    tmp_path: Path,
) -> None:
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        profiler=_make_profiler(12288, gpu_name="RTX 4070 12GB"),
    )
    # 1) Personal edition starts with extended weights unlocked; switching to commercial_only=True strips them
    assert mgr.config.commercial_only is False
    assert mgr.catalog.get("segformer-b5-face-parsing-fp16") is not None
    assert mgr.catalog.get("codeformer-fp16") is not None
    mgr.set_runtime_config(commercial_only=True)
    assert mgr.config.commercial_only is True
    assert mgr.catalog.get("segformer-b5-face-parsing-fp16") is None
    assert mgr.catalog.get("codeformer-fp16") is None
    assert mgr.active_slot_states()["face_parsing"]["target_model_id"] is None
    assert mgr.active_slot_states()["face_restore"]["target_model_id"] is None

    # 2) Pre-place user's existing extended weights on disk
    fp_path = mgr.models_dir / "segformer-b5-face-parsing-fp16" / "segformer_b5_face_parsing_fp16.onnx"
    cf_path = mgr.models_dir / "codeformer-fp16" / "codeformer_fp16.onnx"
    fp_path.parent.mkdir(parents=True, exist_ok=True)
    cf_path.parent.mkdir(parents=True, exist_ok=True)
    fp_path.write_bytes(b"fake-segformer-weights")
    cf_path.write_bytes(b"fake-codeformer-weights")

    # 3) Disabling commercial_only immediately loads extended ONNX overlay and activates installed models
    mgr.set_runtime_config(commercial_only=False)
    assert mgr.catalog.get("segformer-b5-face-parsing-fp16") is not None
    assert mgr.catalog.get("codeformer-fp16") is not None
    states = mgr.active_slot_states()
    assert states["face_parsing"]["target_model_id"] == "segformer-b5-face-parsing-fp16"
    assert states["face_parsing"]["active_model_id"] == "segformer-b5-face-parsing-fp16"
    assert states["face_parsing"]["installed"] is True
    assert states["face_restore"]["target_model_id"] == "codeformer-fp16"
    assert states["face_restore"]["active_model_id"] == "codeformer-fp16"
    assert states["face_restore"]["installed"] is True

    # 4) Switching back to commercial_only=True immediately restores strict commercial catalog
    mgr.set_runtime_config(commercial_only=True)
    assert mgr.catalog.get("segformer-b5-face-parsing-fp16") is None
    assert mgr.compliance_audit()["catalog_commercial_compliant"] is True
    assert mgr.compliance_audit()["violations"] == []
