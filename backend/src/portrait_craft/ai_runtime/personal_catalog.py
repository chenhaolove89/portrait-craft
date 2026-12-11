"""Personal Max-Quality model overlay catalog with explicit 3-tier license classification.

Kept strictly separate from `models_manifest.json` so the Personal Max-Quality track
and the parallel Commercial-Safe track evolve and merge with zero conflicts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from portrait_craft.ai_runtime.hardware import (
    ALL_CAPABILITY_SLOTS,
    TIER_ORDER,
    GPUDeviceInfo,
    HardwareTier,
    is_turing_or_older,
)

MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

LicenseTier = Literal[
    "commercial_safe",        # Green: Apache-2.0 / MIT / BSD (code + weights)
    "conditional_community",  # Yellow: custom community / DINOv3 / Sapiens2 / revenue or MAU terms
    "personal_non_commercial",  # Red: strictly non-commercial / research-only / CC-BY-NC
]

PersonalRuntime = Literal["onnx", "sdcpp_gguf", "cloud_slot", "torch_local"]

PersonalPrecision = Literal[
    "fp32",
    "fp16",
    "bf16",
    "fp8",
    "int8",
    "q8_0",
    "q6_k",
    "q5_k_m",
    "q4_k_m",
    "int4",
]

FusionMode = Literal[
    "none",
    "multiband_skin",
    "illumination_ratio",
    "identity_gated_restore",
    "alpha_matte",
    "depth_map",
    "normal_map",
    "semantic_mask",
    "inpaint_feather",
]

ExtendedCapabilitySlot = Literal[
    # Existing 11 capability slots
    "matte",
    "face_parsing",
    "human_parsing",
    "face_detector",
    "demographics",
    "scene_parsing",
    "depth",
    "inpaint",
    "relight",
    "restore",
    "face_restore",
    # Personal / Max-Quality extended slots
    "face_embed",
    "body_pose",
    "interactive_seg",
    "generative_retouch",
    "generative_edit",
    "generative_relight",
    "neural_color_match",
    "culling_iq",
    "vlm_agent",
]

EXTENDED_CAPABILITY_SLOTS: tuple[ExtendedCapabilitySlot, ...] = (
    *ALL_CAPABILITY_SLOTS,
    "face_embed",
    "body_pose",
    "interactive_seg",
    "generative_retouch",
    "generative_edit",
    "generative_relight",
    "neural_color_match",
    "culling_iq",
    "vlm_agent",
)


class SdCppWeightFile(BaseModel):
    """Single weight/encoder/LoRA artifact required by an `sd-cli` recipe."""

    role: Literal[
        "diffusion_model",
        "vae",
        "clip_l",
        "t5xxl",
        "llm_encoder",
        "lora",
        "controlnet",
        "upscaler",
    ]
    relative_path: str = Field(min_length=1, max_length=240)
    sha256: str | None = None
    optional: bool = False

    @field_validator("relative_path")
    @classmethod
    def _validate_relative_path(cls, value: str) -> str:
        p = Path(value)
        if p.is_absolute() or ".." in p.parts or "\\" in value:
            raise ValueError(f"Unsafe weight relative path: {value!r}")
        if p.suffix.lower() not in {".gguf", ".safetensors", ".bin", ".pt", ".pth"}:
            raise ValueError(f"Unsupported sd-cli weight extension: {p.suffix!r}")
        return value

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not SHA256_RE.match(normalized):
            raise ValueError(f"Invalid SHA-256 digest: {value!r}")
        return normalized


class SdCppRecipeSpec(BaseModel):
    """Declarative recipe executed by the unified `SdCppRunner` (`sd-cli` GGUF engine)."""

    recipe_id: str = Field(min_length=2, max_length=64)
    architecture: Literal[
        "flux1_kontext",
        "flux2",
        "flux3_klein",
        "qwen_image_21",
        "qwen_image_edit",
        "seedvr2",
        "krea2",
        "generic",
    ] = "generic"
    input_mode: Literal["ref_image", "init_img", "vid_upscale"] = "ref_image"
    weights: list[SdCppWeightFile] = Field(min_length=1)
    default_size: int = Field(default=1024, ge=256, le=4096)
    default_prompt: str = ""
    steps: int = Field(default=20, ge=1, le=100)
    cfg_scale: float = Field(default=1.0, ge=0.0, le=20.0)
    guidance: float | None = Field(default=2.5, ge=0.0, le=20.0)
    sampling_method: str = "euler"
    scheduler: str = "flux"
    lora_dir: str | None = None
    lora_tag: str | None = None
    supports_ref_images: int = Field(default=1, ge=0, le=16)
    supports_rgba_output: bool = False
    extra_args: list[str] = Field(default_factory=list)
    expected_log_marker: str | None = None
    forbidden_log_markers: list[str] = Field(default_factory=list)


class PersonalModelSpec(BaseModel):
    """Overlay model entry for personal local/cloud max-quality inference."""

    id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=2, max_length=120)
    slot: ExtendedCapabilitySlot
    min_tier: HardwareTier
    recommended_tiers: list[HardwareTier] = Field(default_factory=list)
    min_vram_gb: float = Field(ge=0.0)
    est_vram_mb: int = Field(ge=0)
    runtime: PersonalRuntime
    precision: PersonalPrecision
    input_size: int = Field(default=1024, ge=112, le=8192)
    license: str = Field(min_length=2, max_length=96)
    license_tier: LicenseTier
    commercial_ok: bool
    conditional_commercial: bool = False
    license_notice: str = ""
    hf_repo: str = ""
    fusion_mode: FusionMode = "none"
    turing_compatible: bool = True
    turing_notes: str = ""
    cloud_preferred: bool = False
    sdcpp_recipe: SdCppRecipeSpec | None = None
    description: str = ""

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not MODEL_ID_RE.match(value):
            raise ValueError(f"Invalid personal model id: {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_license_consistency(self) -> PersonalModelSpec:
        # Strict unambiguous invariant: commercial_ok=True ONLY for unconditional commercial_safe (MIT/Apache-2.0).
        if self.license_tier == "commercial_safe":
            if not self.commercial_ok:
                raise ValueError(f"Model {self.id!r} marked commercial_safe must set commercial_ok=True")
        else:
            if self.commercial_ok:
                raise ValueError(
                    f"Model {self.id!r} ({self.license_tier}) must set commercial_ok=False "
                    "(use conditional_commercial=True for yellow community licenses)."
                )
        if self.license_tier == "personal_non_commercial" and self.conditional_commercial:
            raise ValueError(
                f"Model {self.id!r} marked personal_non_commercial cannot set conditional_commercial=True"
            )
        if self.runtime == "sdcpp_gguf" and self.sdcpp_recipe is None:
            raise ValueError(f"sdcpp_gguf model {self.id!r} must include an sdcpp_recipe")
        return self


class PersonalModelCatalog(BaseModel):
    """Overlay collection loaded from `personal_models_manifest.json`."""

    version: int = 1
    models: list[PersonalModelSpec]

    def get(self, model_id: str) -> PersonalModelSpec | None:
        for spec in self.models:
            if spec.id == model_id:
                return spec
        return None

    def get_by_recipe_id(self, recipe_id: str) -> PersonalModelSpec | None:
        for spec in self.models:
            if spec.sdcpp_recipe is not None and spec.sdcpp_recipe.recipe_id == recipe_id:
                return spec
        return None

    def for_slot(self, slot: ExtendedCapabilitySlot) -> list[PersonalModelSpec]:
        return [spec for spec in self.models if spec.slot == slot]

    def by_license_tier(self, license_tier: LicenseTier) -> list[PersonalModelSpec]:
        return [spec for spec in self.models if spec.license_tier == license_tier]

    def sdcpp_recipes(self, *, commercial_only: bool = False) -> list[PersonalModelSpec]:
        return [
            spec
            for spec in self.models
            if spec.runtime == "sdcpp_gguf"
            and spec.sdcpp_recipe is not None
            and (not commercial_only or spec.license_tier == "commercial_safe")
        ]

    def cloud_slot_models(
        self,
        cloud_tier: HardwareTier | None = None,
        *,
        commercial_only: bool = False,
    ) -> list[PersonalModelSpec]:
        max_idx = TIER_ORDER.index(cloud_tier) if cloud_tier is not None else len(TIER_ORDER) - 1
        results: list[PersonalModelSpec] = []
        for spec in self.models:
            if commercial_only and spec.license_tier != "commercial_safe":
                continue
            if spec.runtime != "cloud_slot" and not spec.cloud_preferred:
                continue
            if TIER_ORDER.index(spec.min_tier) <= max_idx:
                results.append(spec)
        return results

    def for_tier(
        self,
        tier: HardwareTier,
        *,
        include_cloud: bool = False,
        commercial_only: bool = False,
    ) -> list[PersonalModelSpec]:
        max_idx = TIER_ORDER.index(tier)
        results: list[PersonalModelSpec] = []
        for spec in self.models:
            if commercial_only and spec.license_tier != "commercial_safe":
                continue
            if not include_cloud and spec.runtime == "cloud_slot":
                continue
            if TIER_ORDER.index(spec.min_tier) <= max_idx:
                results.append(spec)
        return results

    def recommend_matrix(
        self,
        local_tier: HardwareTier,
        *,
        cloud_tier: HardwareTier | None = None,
        gpu: GPUDeviceInfo | None = None,
        commercial_only: bool = False,
    ) -> dict[ExtendedCapabilitySlot, dict[str, Any]]:
        """Select best model per slot considering local GPU (incl. Turing guard) & optional cloud tier."""
        effective_tier = cloud_tier or local_tier
        effective_idx = TIER_ORDER.index(effective_tier)
        turing_local = cloud_tier is None and gpu is not None and is_turing_or_older(gpu)

        matrix: dict[ExtendedCapabilitySlot, dict[str, Any]] = {}
        for slot in EXTENDED_CAPABILITY_SLOTS:
            candidates: list[PersonalModelSpec] = []
            for spec in self.for_slot(slot):
                if commercial_only and spec.license_tier != "commercial_safe":
                    continue
                if cloud_tier is None and spec.runtime == "cloud_slot":
                    continue
                if turing_local and not spec.turing_compatible:
                    continue
                if TIER_ORDER.index(spec.min_tier) <= effective_idx:
                    candidates.append(spec)

            if not candidates:
                continue

            def _score(spec: PersonalModelSpec) -> tuple[int, int, int, int]:
                exact_tier = 1 if effective_tier in spec.recommended_tiers else 0
                cloud_bonus = 1 if (cloud_tier is not None and spec.runtime == "cloud_slot") else 0
                tier_rank = TIER_ORDER.index(spec.min_tier)
                return (exact_tier, cloud_bonus, tier_rank, spec.input_size)

            candidates.sort(key=_score, reverse=True)
            best = candidates[0]
            matrix[slot] = {
                "model_id": best.id,
                "name": best.name,
                "runtime": best.runtime,
                "precision": best.precision,
                "license": best.license,
                "license_tier": best.license_tier,
                "commercial_ok": best.commercial_ok,
                "conditional_commercial": best.conditional_commercial,
                "fusion_mode": best.fusion_mode,
                "execution_target": "cloud" if (cloud_tier and best.runtime == "cloud_slot") else "local",
                "turing_notes": best.turing_notes if turing_local else "",
            }
        return matrix


def default_personal_manifest_path() -> Path:
    return Path(__file__).with_name("personal_models_manifest.json")


def load_personal_catalog(path: Path | None = None) -> PersonalModelCatalog:
    target = path or default_personal_manifest_path()
    data = json.loads(target.read_text(encoding="utf-8"))
    return PersonalModelCatalog.model_validate(data)
