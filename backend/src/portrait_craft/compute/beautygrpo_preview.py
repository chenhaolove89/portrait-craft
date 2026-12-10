"""Compare a locally rendered portrait with and without the research guide."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.models import PresetConfig
from portrait_craft.core.precision import WorkingImage


@dataclass(frozen=True)
class BeautyGRPOComparison:
    baseline: WorkingImage
    evaluated: WorkingImage
    face_count: int
    applied: bool


def compare_beautygrpo(
    provider: LocalComputeProvider,
    working: WorkingImage,
    preset: PresetConfig,
    adult_faces: frozenset[int],
    *,
    single_face_only: bool = False,
) -> BeautyGRPOComparison:
    view = working.to_image()
    pixels = np.asarray(view, dtype=np.uint8)
    faces = provider.engine.analyze(pixels)
    if single_face_only and len(faces) != 1:
        return BeautyGRPOComparison(working, working, len(faces), False)
    if any(index >= len(faces) for index in adult_faces):
        raise ValueError(f"Adult face number exceeds {len(faces)} detected faces")
    summary = provider.engine.summarize(faces, pixels.shape, provider=provider.name)
    baseline, _ = provider.retouch_precision(working, preset, summary, faces=faces, source_view=view)
    if preset.child_safe or not adult_faces:
        return BeautyGRPOComparison(baseline, baseline, len(faces), False)

    evaluated, layers = provider.retouch_precision(
        working, preset, summary, faces=faces, source_view=view, research_adult_faces=adult_faces,
    )
    applied = any(
        layer.kind == "retouch_blemish" and "BeautyGRPO contrast repair" in layer.notes
        for layer in layers
    )
    return BeautyGRPOComparison(baseline, evaluated if applied else baseline, len(faces), applied)
