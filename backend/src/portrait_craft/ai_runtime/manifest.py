"""Manifest registry and commercial compliance schema for downloadable AI weights."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator, model_validator

from portrait_craft.ai_runtime.hardware import CapabilitySlot, HardwareTier

MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
        "hf-mirror.com",
        "media.githubusercontent.com",
    }
)
ALLOWED_WEIGHT_EXTENSIONS: frozenset[str] = frozenset(
    {".onnx", ".onnx_data", ".task", ".tflite", ".safetensors", ".pth", ".gguf", ".zip"}
)

LicenseTier = Literal[
    "commercial_safe",
    "conditional_community",
    "personal_non_commercial",
]
ModelRuntime = Literal["onnx", "sdcpp_gguf", "cloud_slot", "torch_local"]
ModelPrecision = Literal[
    "fp32",
    "fp16",
    "bf16",
    "fp8",
    "int8",
    "q8_0",
    "q6_k",
    "q4_k_m",
    "q4f16",
]

PERMISSIVE_COMMERCIAL_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
    }
)
_NON_COMMERCIAL_LICENSE_TOKENS: tuple[str, ...] = (
    "non-commercial",
    "noncommercial",
    "cc-by-nc",
    "research",
    "s-lab",
    "agpl",
    "gpl",
    "gated",
)


class CommercialComplianceError(ValueError):
    """Raised when a model catalog violates commercial-safe licensing policy."""


class AuxiliaryWeightFile(BaseModel):
    """Additional weight artifact co-installed with a primary model (e.g. SAM decoder or mmproj)."""

    role: str = Field(min_length=2, max_length=48)
    filename: str = Field(min_length=3, max_length=180)
    url: str
    sha256: str
    size_bytes: int = Field(gt=0)

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not SHA256_RE.match(normalized):
            raise ValueError(f"Invalid SHA-256 digest: {value!r}")
        return normalized

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme != "https":
            raise ValueError(f"Auxiliary model URL must use HTTPS: {value!r}")
        host = (parsed.hostname or "").lower()
        if host not in ALLOWED_DOWNLOAD_HOSTS:
            raise ValueError(f"Auxiliary model host {host!r} is not in allowlist.")
        return value

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        p = Path(value)
        if p.is_absolute() or ".." in p.parts or "\\" in value:
            raise ValueError(f"Unsafe auxiliary relative filename: {value!r}")
        if p.suffix.lower() not in ALLOWED_WEIGHT_EXTENSIONS:
            raise ValueError(f"Unsupported auxiliary weight extension: {p.suffix!r}")
        return value


class ModelSpec(BaseModel):
    """Immutable metadata entry describing one registered AI model weight."""

    id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=2, max_length=120)
    slot: CapabilitySlot
    tier: HardwareTier
    recommended_tiers: list[HardwareTier] = Field(default_factory=list)
    min_vram_gb: float = Field(ge=0.0)
    est_vram_mb: int = Field(ge=0)
    size_mb: float = Field(gt=0.0)
    size_bytes: int = Field(gt=0)
    license: str = Field(min_length=2, max_length=96)
    license_tier: LicenseTier = "commercial_safe"
    commercial_ok: bool = True
    license_url: str = ""
    upstream_repo: str = ""
    attribution_notice: str = ""
    sha256: str
    url: str
    filename: str = Field(min_length=3, max_length=180)
    auxiliary_files: list[AuxiliaryWeightFile] = Field(default_factory=list)
    runtime: ModelRuntime = "onnx"
    input_size: int = Field(ge=128, le=8192)
    precision: ModelPrecision = "fp16"
    preprocess: dict[str, Any] = Field(default_factory=dict)
    description: str = ""

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not MODEL_ID_RE.match(value):
            raise ValueError(f"Invalid model id: {value!r}")
        return value

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not SHA256_RE.match(normalized):
            raise ValueError(f"Invalid SHA-256 digest: {value!r}")
        return normalized

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme != "https":
            raise ValueError(f"Model URL must use HTTPS: {value!r}")
        host = (parsed.hostname or "").lower()
        if host not in ALLOWED_DOWNLOAD_HOSTS:
            raise ValueError(f"Model host {host!r} is not in allowlist.")
        return value

    @field_validator("license_url")
    @classmethod
    def _validate_license_url(cls, value: str) -> str:
        if not value:
            return value
        parsed = urlparse(value)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError(f"License URL must be a valid HTTPS URL: {value!r}")
        return value

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        p = Path(value)
        if p.is_absolute() or ".." in p.parts or "\\" in value:
            raise ValueError(f"Unsafe model relative filename: {value!r}")
        if p.suffix.lower() not in ALLOWED_WEIGHT_EXTENSIONS:
            raise ValueError(f"Unsupported model weight extension: {p.suffix!r}")
        return value

    @model_validator(mode="after")
    def _validate_license_consistency(self) -> ModelSpec:
        if self.license_tier == "personal_non_commercial" and self.commercial_ok:
            raise ValueError(
                f"Model '{self.id}' marked personal_non_commercial cannot set commercial_ok=True."
            )
        if not self.commercial_ok and self.license_tier == "commercial_safe":
            self.license_tier = "personal_non_commercial"
        if self.commercial_ok and self.license not in PERMISSIVE_COMMERCIAL_LICENSES:
            raise ValueError(
                f"Model '{self.id}' with non-permissive license {self.license!r} cannot set commercial_ok=True."
            )
        return self

    @property
    def is_commercial_safe(self) -> bool:
        """True only when the model is cleared for commercial distribution/inference."""
        return bool(self.commercial_ok and self.license_tier == "commercial_safe")


class ModelCatalog(BaseModel):
    """Collection of registered models loaded from models_manifest.json (plus optional overlay)."""

    version: int = 2
    models: list[ModelSpec]

    def get(self, model_id: str) -> ModelSpec | None:
        for spec in self.models:
            if spec.id == model_id:
                return spec
        return None

    def for_slot(
        self,
        slot: CapabilitySlot,
        *,
        commercial_only: bool = False,
        runtime: ModelRuntime | None = None,
    ) -> list[ModelSpec]:
        out: list[ModelSpec] = []
        for spec in self.models:
            if spec.slot != slot:
                continue
            if commercial_only and not spec.is_commercial_safe:
                continue
            if runtime is not None and spec.runtime != runtime:
                continue
            out.append(spec)
        return out

    def commercial_subset(self) -> ModelCatalog:
        """Return a filtered catalog containing only verified commercial-safe entries."""
        return ModelCatalog(
            version=self.version,
            models=[spec for spec in self.models if spec.is_commercial_safe],
        )

    def merged(self, overlay: ModelCatalog) -> ModelCatalog:
        """Overlay a secondary catalog (e.g. personal_models_manifest.json) without mutating base."""
        by_id: dict[str, ModelSpec] = {spec.id: spec for spec in self.models}
        for spec in overlay.models:
            by_id[spec.id] = spec
        return ModelCatalog(version=max(self.version, overlay.version), models=list(by_id.values()))


def validate_commercial_compliance(catalog: ModelCatalog) -> list[str]:
    """Audit a catalog for strict commercial-safe licensing compliance.

    Returns a list of human-readable compliance violation strings (empty means fully compliant).
    """
    violations: list[str] = []
    seen_ids: set[str] = set()
    for spec in catalog.models:
        if spec.id in seen_ids:
            violations.append(f"Duplicate model id: '{spec.id}'")
        seen_ids.add(spec.id)
        if not spec.commercial_ok:
            violations.append(f"Model '{spec.id}' has commercial_ok=False (license={spec.license!r}).")
        if spec.license_tier != "commercial_safe":
            violations.append(
                f"Model '{spec.id}' has license_tier={spec.license_tier!r}; "
                "commercial manifest requires 'commercial_safe'."
            )
        lowered = spec.license.lower()
        if any(tok in lowered for tok in _NON_COMMERCIAL_LICENSE_TOKENS):
            violations.append(
                f"Model '{spec.id}' declares disallowed license token in {spec.license!r}."
            )
        if spec.license not in PERMISSIVE_COMMERCIAL_LICENSES:
            violations.append(
                f"Model '{spec.id}' license {spec.license!r} is not in approved permissive set "
                f"{sorted(PERMISSIVE_COMMERCIAL_LICENSES)}."
            )
    return violations


def default_manifest_path() -> Path:
    return Path(__file__).resolve().with_name("models_manifest.json")


def default_extended_manifest_path() -> Path:
    return Path(__file__).resolve().with_name("extended_onnx_manifest.json")


def load_builtin_manifest(
    path: Path | None = None,
    *,
    require_commercial: bool = True,
) -> ModelCatalog:
    """Load and validate the bundled commercial-safe model catalog JSON."""
    target = path or default_manifest_path()
    data = json.loads(target.read_text(encoding="utf-8"))
    catalog = ModelCatalog.model_validate(data)
    if require_commercial:
        violations = validate_commercial_compliance(catalog)
        if violations:
            raise CommercialComplianceError(
                "Commercial manifest compliance check failed:\n- " + "\n- ".join(violations)
            )
    return catalog


def load_extended_onnx_manifest(path: Path | None = None) -> ModelCatalog:
    """Load optional extended/non-commercial ONNX models enabled when commercial_only is False."""
    target = path or default_extended_manifest_path()
    if not target.is_file():
        return ModelCatalog(version=2, models=[])
    data = json.loads(target.read_text(encoding="utf-8"))
    return ModelCatalog.model_validate(data)
