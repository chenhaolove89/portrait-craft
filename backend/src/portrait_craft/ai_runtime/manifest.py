"""Manifest registry and security schema for downloadable local v4 AI weights."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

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
    license: str = Field(min_length=2, max_length=64)
    commercial_ok: bool = True
    sha256: str
    url: str
    filename: str = Field(min_length=3, max_length=180)
    runtime: Literal["onnx"] = "onnx"
    input_size: int = Field(ge=128, le=4096)
    precision: Literal["fp16", "fp32", "int8"] = "fp16"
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

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        p = Path(value)
        if p.is_absolute() or ".." in p.parts or "\\" in value:
            raise ValueError(f"Unsafe model relative filename: {value!r}")
        if p.suffix.lower() not in {".onnx", ".task", ".tflite", ".safetensors", ".pth"}:
            raise ValueError(f"Unsupported model weight extension: {p.suffix!r}")
        return value


class ModelCatalog(BaseModel):
    """Collection of registered models loaded from models_manifest.json."""

    version: int = 1
    models: list[ModelSpec]

    def get(self, model_id: str) -> ModelSpec | None:
        for spec in self.models:
            if spec.id == model_id:
                return spec
        return None

    def for_slot(self, slot: CapabilitySlot) -> list[ModelSpec]:
        return [spec for spec in self.models if spec.slot == slot]


def default_manifest_path() -> Path:
    return Path(__file__).resolve().with_name("models_manifest.json")


def load_builtin_manifest(path: Path | None = None) -> ModelCatalog:
    """Load and validate the bundled model catalog JSON."""
    target = path or default_manifest_path()
    data = json.loads(target.read_text(encoding="utf-8"))
    return ModelCatalog.model_validate(data)
