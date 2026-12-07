"""Abstract ComputeProvider interface and routing registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from portrait_craft.core.models import (
    ComputeMode,
    FaceDetectionSummary,
    LayerPlan,
    PresetConfig,
    SessionToneTarget,
)


class ComputeProvider(ABC):
    """Contract implemented by local, cloud, and hybrid retouching backends."""

    name: str
    mode: ComputeMode

    @abstractmethod
    async def healthcheck(self) -> dict[str, Any]:
        """Return provider readiness and capability metadata."""

    @abstractmethod
    async def inspect_faces(self, image_path: Path) -> FaceDetectionSummary:
        """Analyze portrait subjects and facial regions without modifying source files."""

    @abstractmethod
    async def retouch_portrait(
        self,
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        session_tone_targets: Sequence[SessionToneTarget] | None = None,
    ) -> tuple[Image.Image, list[LayerPlan]]:
        """Apply non-destructive retouching pass and return image + PSD layer plan."""

    @abstractmethod
    async def color_grade(
        self,
        image: Image.Image,
        preset: PresetConfig,
    ) -> Image.Image:
        """Apply color grading pass according to preset strengths."""


class HybridComputeProvider(ComputeProvider):
    """Routes lightweight face inspection locally and heavy stages to cloud when available."""

    name = "hybrid"
    mode = ComputeMode.HYBRID

    def __init__(self, local: ComputeProvider, cloud: ComputeProvider) -> None:
        self.local = local
        self.cloud = cloud

    def _cloud_is_configured(self) -> bool:
        return bool(getattr(self.cloud, "is_configured", False))

    @property
    def is_local_fallback(self) -> bool:
        return not self._cloud_is_configured()

    async def healthcheck(self) -> dict[str, Any]:
        local_health = await self.local.healthcheck()
        cloud_health = await self.cloud.healthcheck()
        return {
            "provider": self.name,
            "mode": self.mode.value,
            "status": "ready",
            "local": local_health,
            "cloud": cloud_health,
            "routing": "local+cloud" if self._cloud_is_configured() else "local-fallback",
        }

    async def inspect_faces(self, image_path: Path) -> FaceDetectionSummary:
        summary = await self.local.inspect_faces(image_path)
        summary.provider = f"hybrid:{summary.provider}"
        return summary

    async def retouch_portrait(
        self,
        image: Image.Image,
        preset: PresetConfig,
        face_summary: FaceDetectionSummary,
        *,
        session_tone_targets: Sequence[SessionToneTarget] | None = None,
    ) -> tuple[Image.Image, list[LayerPlan]]:
        target = self.cloud if self._cloud_is_configured() else self.local
        if session_tone_targets is not None:
            return await target.retouch_portrait(
                image,
                preset,
                face_summary,
                session_tone_targets=session_tone_targets,
            )
        return await target.retouch_portrait(image, preset, face_summary)

    async def color_grade(
        self,
        image: Image.Image,
        preset: PresetConfig,
    ) -> Image.Image:
        target = self.cloud if self._cloud_is_configured() else self.local
        return await target.color_grade(image, preset)


class ComputeRegistry:
    """Resolves a ComputeMode to its configured ComputeProvider."""

    def __init__(
        self,
        local_provider: ComputeProvider,
        cloud_provider: ComputeProvider,
        hybrid_provider: ComputeProvider | None = None,
    ) -> None:
        self.local_provider = local_provider
        self.cloud_provider = cloud_provider
        self.hybrid_provider = hybrid_provider or HybridComputeProvider(
            local=local_provider,
            cloud=cloud_provider,
        )

    def get(self, mode: ComputeMode) -> ComputeProvider:
        if mode == ComputeMode.LOCAL:
            return self.local_provider
        if mode == ComputeMode.CLOUD:
            return self.cloud_provider
        if mode == ComputeMode.HYBRID:
            return self.hybrid_provider
        raise ValueError(f"Unsupported compute mode: {mode}")
