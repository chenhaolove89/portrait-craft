"""Built-in portrait retouching presets with strict child-safe defaults."""

from __future__ import annotations

import json

from portrait_craft.core.edit_settings import (
    ColorAdjustments,
    DetailAdjustments,
    EditSettings,
    FacialDetailModule,
    FacialDetailSettings,
    HueBand,
)
from portrait_craft.core.models import (
    ComputeMode,
    ExportRecipe,
    FaceEdit,
    PresetConfig,
    RetouchStrengths,
)

CHILD_SAFE_MAX_SKIN_SMOOTHING = 0.35


def parse_export_recipe(serialized: str) -> ExportRecipe:
    """Read a legacy recipe or one preset from a desktop preset-library bundle."""
    document = json.loads(serialized)
    if isinstance(document, dict) and document.get("kind") == "portrait-craft.preset-library":
        entries = document.get("presets")
        if document.get("version") != 1 or not isinstance(entries, list) or len(entries) != 1:
            raise ValueError("The CLI accepts a version 1 library containing exactly one preset.")
        entry = entries[0]
        document = entry.get("recipe") if isinstance(entry, dict) else None
    if not isinstance(document, dict):
        raise ValueError("The preset file must contain a recipe object.")
    return ExportRecipe.model_validate(document)


def _detail_pack(flyaway_strength: float) -> FacialDetailSettings:
    return FacialDetailSettings(
        flyaway_removal=FacialDetailModule(enabled=True, strength=flyaway_strength),
    )

BUILTIN_PRESETS: dict[str, PresetConfig] = {
    "cool_glow_portrait": PresetConfig(
        name="cool_glow_portrait",
        display_name="Cool Glow Portrait",
        description="Cool architectural blues, brighter facial shadows, and warm natural skin.",
        strengths=RetouchStrengths(
            skin_smoothing=0.32,
            blemish_removal=0.62,
            under_eye_cleanup=0.23,
            dodge_burn=0.64,
            warmth_shift=0.135,
            highlight_recovery=0.25,
            shadow_lift=0.30,
            preserve_texture=0.97,
        ),
        look="vivid",
        adjustments=EditSettings(
            subject=ColorAdjustments(exposure=0.045, shadows=0.16, highlights=-0.075),
            background=ColorAdjustments(
                hsl={
                    "aqua": HueBand(hue=8, saturation=-0.065, saturation_limit=0.66),
                    "blue": HueBand(hue=5, saturation=-0.025, saturation_limit=0.66),
                },
            ),
            detail=DetailAdjustments(sharpening=0.08, noise_reduction=0.04),
            facial_details=_detail_pack(0.16),
        ),
    ),
    "vivid_portrait": PresetConfig(
        name="vivid_portrait",
        display_name="Vivid Portrait",
        description="Deeper backgrounds, warmer skin, and a separate light adjustment for each face.",
        strengths=RetouchStrengths(
            skin_smoothing=0.33,
            blemish_removal=0.62,
            under_eye_cleanup=0.24,
            dodge_burn=0.58,
            warmth_shift=0.16,
            highlight_recovery=0.25,
            shadow_lift=0.28,
            preserve_texture=0.96,
        ),
        look="vivid",
        adjustments=EditSettings(facial_details=_detail_pack(0.18)),
    ),
    "natural_family": PresetConfig(
        name="natural_family",
        display_name="Natural Family",
        description=(
            "Balanced family-documentary look with natural skin texture preservation, "
            "gentle blemish cleanup, and warm daylight tones."
        ),
        strengths=RetouchStrengths(
            skin_smoothing=0.22,
            blemish_removal=0.45,
            under_eye_cleanup=0.22,
            dodge_burn=0.20,
            warmth_shift=0.08,
            highlight_recovery=0.30,
            shadow_lift=0.20,
            preserve_texture=0.88,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=True,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(facial_details=_detail_pack(0.18)),
    ),
    "child_safe": PresetConfig(
        name="child_safe",
        display_name="Child Safe",
        description=(
            "Extra-conservative preset for children and infants: preserves freckles, pores, "
            "and facial proportions while removing only temporary surface distractions."
        ),
        strengths=RetouchStrengths(
            skin_smoothing=0.08,
            blemish_removal=0.15,
            under_eye_cleanup=0.08,
            dodge_burn=0.12,
            warmth_shift=0.05,
            highlight_recovery=0.25,
            shadow_lift=0.18,
            preserve_texture=0.95,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=True,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(facial_details=_detail_pack(0.10)),
    ),
    "backlit_warm": PresetConfig(
        name="backlit_warm",
        display_name="Backlit Warm",
        description=(
            "Golden-hour and backlit portrait preset that recovers highlights, lifts "
            "facial shadows, and adds a clean warm finish without orange-teal distortion."
        ),
        strengths=RetouchStrengths(
            skin_smoothing=0.25,
            blemish_removal=0.45,
            under_eye_cleanup=0.28,
            dodge_burn=0.25,
            warmth_shift=0.18,
            highlight_recovery=0.45,
            shadow_lift=0.42,
            preserve_texture=0.85,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=True,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(facial_details=_detail_pack(0.16)),
    ),
    "studio_portrait": PresetConfig(
        name="studio_portrait",
        display_name="Studio Portrait",
        description=(
            "Adult studio retouching with optional, explicitly enabled local face geometry. "
            "Geometry remains off until allow_face_reshape is enabled."
        ),
        strengths=RetouchStrengths(
            skin_smoothing=0.28,
            blemish_removal=0.50,
            under_eye_cleanup=0.25,
            dodge_burn=0.30,
            warmth_shift=0.08,
            highlight_recovery=0.30,
            shadow_lift=0.20,
            preserve_texture=0.92,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
    ),
}


def list_presets() -> list[PresetConfig]:
    """Return all built-in presets in deterministic order."""
    return [preset.model_copy(deep=True) for preset in BUILTIN_PRESETS.values()]


def get_preset(name: str) -> PresetConfig:
    """Look up a built-in preset by name."""
    preset = BUILTIN_PRESETS.get(name)
    if preset is None:
        valid = ", ".join(BUILTIN_PRESETS)
        raise ValueError(f"Unknown preset '{name}'. Available presets: {valid}")
    return preset.model_copy(deep=True)


def resolve_preset(
    name: str,
    overrides: dict[str, float | bool] | None = None,
    *,
    adjustments: EditSettings | None = None,
    face_edits: list[FaceEdit] | None = None,
    export_format: str | None = None,
    export_bit_depth: int | None = None,
    tiff_compression: str | None = None,
    export_quality: int | None = None,
    export_max_edge: int | None = None,
    create_psd: bool | None = None,
    create_proof: bool | None = None,
) -> PresetConfig:
    """Resolve a preset with validated overrides while enforcing child-safe invariants."""
    preset = get_preset(name)
    strength_data = preset.strengths.model_dump()

    if overrides:
        unknown_keys = set(overrides) - set(strength_data)
        if unknown_keys:
            raise ValueError(f"Unknown strength override(s): {sorted(unknown_keys)}")
        strength_data.update(overrides)

    strengths = RetouchStrengths.model_validate(strength_data)

    if preset.child_safe:
        if (
            strengths.allow_liquify
            or strengths.allow_face_reshape
            or strengths.allow_body_reshape
        ):
            raise ValueError(
                f"Preset '{preset.name}' is child-safe and forbids liquify or face reshape, "
                "and forbids body reshape."
            )
        if strengths.skin_smoothing > CHILD_SAFE_MAX_SKIN_SMOOTHING:
            raise ValueError(
                f"Preset '{preset.name}' enforces skin_smoothing <= "
                f"{CHILD_SAFE_MAX_SKIN_SMOOTHING}."
            )

    updates: dict[str, object] = {"strengths": strengths}
    if face_edits is not None:
        indices = [edit.face_index for edit in face_edits]
        if len(indices) != len(set(indices)):
            raise ValueError("Each face_index may have only one local override.")
        if preset.child_safe and any(
            (edit.overrides.skin_smoothing or 0) > CHILD_SAFE_MAX_SKIN_SMOOTHING
            for edit in face_edits
        ):
            raise ValueError(
                f"Preset '{preset.name}' enforces per-face skin_smoothing <= "
                f"{CHILD_SAFE_MAX_SKIN_SMOOTHING}."
            )
        updates["face_edits"] = [edit.model_copy(deep=True) for edit in face_edits]
    if adjustments is not None:
        updates["adjustments"] = adjustments
    if export_format is not None:
        updates["export_format"] = export_format
    if export_bit_depth is not None:
        updates["export_bit_depth"] = export_bit_depth
    if tiff_compression is not None:
        updates["tiff_compression"] = tiff_compression
    if export_quality is not None:
        updates["export_quality"] = export_quality
    if export_max_edge is not None:
        updates["export_max_edge"] = export_max_edge
    if create_psd is not None:
        updates["create_psd"] = create_psd
    if create_proof is not None:
        updates["create_proof"] = create_proof

    return preset.model_copy(update=updates)
