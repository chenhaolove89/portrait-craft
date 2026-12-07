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
CHILD_SAFE_MAX_WRINKLE_SCULPT = 0.45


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
            neutral_gray=0.36,
            blemish_removal=0.62,
            shine_removal=0.42,
            eye_bag_removal=0.36,
            nasolabial_fold=0.32,
            fine_wrinkle_removal=0.34,
            smile_line_sculpt=0.28,
            under_eye_cleanup=0.26,
            dodge_burn=0.64,
            warmth_shift=0.135,
            highlight_recovery=0.25,
            shadow_lift=0.30,
            preserve_texture=0.96,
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
            neutral_gray=0.38,
            blemish_removal=0.62,
            shine_removal=0.45,
            eye_bag_removal=0.38,
            nasolabial_fold=0.34,
            fine_wrinkle_removal=0.36,
            smile_line_sculpt=0.30,
            under_eye_cleanup=0.26,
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
            neutral_gray=0.18,
            blemish_removal=0.45,
            shine_removal=0.24,
            eye_bag_removal=0.18,
            nasolabial_fold=0.14,
            fine_wrinkle_removal=0.18,
            smile_line_sculpt=0.12,
            under_eye_cleanup=0.22,
            dodge_burn=0.20,
            warmth_shift=0.08,
            highlight_recovery=0.30,
            shadow_lift=0.20,
            preserve_texture=0.90,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=True,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(facial_details=_detail_pack(0.18)),
    ),
    "natural_portrait": PresetConfig(
        name="natural_portrait",
        display_name="Natural Portrait",
        description=(
            "Authentic natural-texture portrait preset: lightly softens under-eye fatigue "
            "and distractions while retaining lifelike skin relief and micro-pores."
        ),
        strengths=RetouchStrengths(
            skin_smoothing=0.20,
            neutral_gray=0.22,
            blemish_removal=0.48,
            shine_removal=0.30,
            eye_bag_removal=0.24,
            nasolabial_fold=0.18,
            fine_wrinkle_removal=0.22,
            smile_line_sculpt=0.16,
            under_eye_cleanup=0.24,
            dodge_burn=0.24,
            warmth_shift=0.08,
            highlight_recovery=0.28,
            shadow_lift=0.22,
            preserve_texture=0.94,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=True,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(facial_details=_detail_pack(0.16)),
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
            neutral_gray=0.24,
            blemish_removal=0.45,
            shine_removal=0.25,
            eye_bag_removal=0.24,
            nasolabial_fold=0.18,
            fine_wrinkle_removal=0.22,
            smile_line_sculpt=0.16,
            under_eye_cleanup=0.28,
            dodge_burn=0.25,
            warmth_shift=0.18,
            highlight_recovery=0.45,
            shadow_lift=0.42,
            preserve_texture=0.88,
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
            "Adult studio portrait retouching with balanced crease sculpting, neutral-gray evening, "
            "and optional explicitly enabled face geometry."
        ),
        strengths=RetouchStrengths(
            skin_smoothing=0.42,
            neutral_gray=0.66,
            blemish_removal=0.60,
            shine_removal=0.70,
            eye_bag_removal=0.70,
            nasolabial_fold=0.66,
            fine_wrinkle_removal=0.72,
            smile_line_sculpt=0.68,
            under_eye_cleanup=0.40,
            dodge_burn=0.46,
            warmth_shift=0.08,
            highlight_recovery=0.28,
            shadow_lift=0.24,
            preserve_texture=0.95,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
    ),
    "commercial_portrait": PresetConfig(
        name="commercial_portrait",
        display_name="Commercial Glamour",
        description=(
            "Flagship commercial studio finish: deeply clears under-eye creases, laugh brackets, "
            "nasolabial folds, and mid-frequency texture bumps while preserving crisp fine pores."
        ),
        strengths=RetouchStrengths(
            skin_smoothing=0.64,
            neutral_gray=0.80,
            body_skin_tone=0.88,
            body_skin_smoothing=0.46,
            body_skin_evenness=0.56,
            blemish_removal=0.70,
            shine_removal=0.82,
            eye_bag_removal=0.90,
            nasolabial_fold=0.90,
            fine_wrinkle_removal=0.94,
            smile_line_sculpt=0.92,
            under_eye_cleanup=0.52,
            dodge_burn=0.62,
            warmth_shift=0.10,
            highlight_recovery=0.28,
            shadow_lift=0.30,
            preserve_texture=0.95,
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
        if (
            strengths.fine_wrinkle_removal > CHILD_SAFE_MAX_WRINKLE_SCULPT
            or strengths.smile_line_sculpt > CHILD_SAFE_MAX_WRINKLE_SCULPT
        ):
            raise ValueError(
                f"Preset '{preset.name}' enforces fine_wrinkle_removal and smile_line_sculpt <= "
                f"{CHILD_SAFE_MAX_WRINKLE_SCULPT}."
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
        if preset.child_safe and any(
            max(edit.overrides.fine_wrinkle_removal or 0, edit.overrides.smile_line_sculpt or 0)
            > CHILD_SAFE_MAX_WRINKLE_SCULPT
            for edit in face_edits
        ):
            raise ValueError(
                f"Preset '{preset.name}' enforces per-face wrinkle/smile sculpt <= "
                f"{CHILD_SAFE_MAX_WRINKLE_SCULPT}."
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
