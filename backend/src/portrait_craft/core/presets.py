"""Built-in portrait retouching presets with strict child-safe defaults."""

from __future__ import annotations

import json

from portrait_craft.core.edit_settings import (
    BackdropSettings,
    ColorAdjustments,
    DetailAdjustments,
    EditSettings,
    FacialDetailModule,
    FacialDetailSettings,
    HueBand,
    RelightSettings,
)
from portrait_craft.core.models import (
    ArtFrameSettings,
    ComputeMode,
    ExportRecipe,
    FaceEdit,
    FilenameTemplate,
    PresetConfig,
    RetouchStrengths,
    WatermarkSettings,
)

CHILD_SAFE_MAX_SKIN_SMOOTHING = 0.35
CHILD_SAFE_MAX_WRINKLE_SCULPT = 0.45
CHILD_SAFE_MAX_WHITENING = 0.25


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


def _detail_pack(
    flyaway_strength: float,
    *,
    outer_enabled: bool = False,
    outer_strength: float = 0.0,
    catchlight_enabled: bool = False,
    catchlight_strength: float = 0.10,
) -> FacialDetailSettings:
    return FacialDetailSettings(
        flyaway_removal=FacialDetailModule(enabled=True, strength=flyaway_strength),
        outer_flyaway_removal=FacialDetailModule(enabled=outer_enabled, strength=outer_strength),
        catchlight=FacialDetailModule(enabled=catchlight_enabled, strength=catchlight_strength),
    )

BUILTIN_PRESETS: dict[str, PresetConfig] = {
    "cool_glow_portrait": PresetConfig(
        name="cool_glow_portrait",
        display_name="Cool Glow Portrait",
        description="Cool architectural blues, brighter facial shadows, and warm natural skin.",
        strengths=RetouchStrengths(
            skin_smoothing=0.28,
            neutral_gray=0.32,
            skin_whitening=0.25,
            skin_tone_unify=0.34,
            blemish_removal=0.60,
            shine_removal=0.38,
            eye_bag_removal=0.36,
            nasolabial_fold=0.32,
            fine_wrinkle_removal=0.34,
            smile_line_sculpt=0.28,
            under_eye_cleanup=0.26,
            dodge_burn=0.52,
            warmth_shift=0.12,
            highlight_recovery=0.25,
            shadow_lift=0.28,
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
            facial_details=_detail_pack(0.16, outer_enabled=True, outer_strength=0.28),
        ),
    ),
    "vivid_portrait": PresetConfig(
        name="vivid_portrait",
        display_name="Vivid Portrait",
        description="Deeper backgrounds, warmer skin, and a separate light adjustment for each face.",
        strengths=RetouchStrengths(
            skin_smoothing=0.29,
            neutral_gray=0.34,
            skin_whitening=0.25,
            skin_tone_unify=0.34,
            blemish_removal=0.60,
            shine_removal=0.40,
            eye_bag_removal=0.36,
            nasolabial_fold=0.34,
            fine_wrinkle_removal=0.36,
            smile_line_sculpt=0.30,
            under_eye_cleanup=0.26,
            dodge_burn=0.50,
            warmth_shift=0.14,
            highlight_recovery=0.25,
            shadow_lift=0.26,
            preserve_texture=0.96,
        ),
        look="vivid",
        adjustments=EditSettings(facial_details=_detail_pack(0.18, outer_enabled=True, outer_strength=0.28)),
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
            skin_whitening=0.14,
            skin_tone_unify=0.22,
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
            skin_smoothing=0.18,
            neutral_gray=0.20,
            skin_whitening=0.18,
            skin_tone_unify=0.26,
            blemish_removal=0.48,
            shine_removal=0.26,
            eye_bag_removal=0.24,
            nasolabial_fold=0.18,
            fine_wrinkle_removal=0.22,
            smile_line_sculpt=0.16,
            under_eye_cleanup=0.22,
            dodge_burn=0.22,
            warmth_shift=0.07,
            highlight_recovery=0.28,
            shadow_lift=0.20,
            preserve_texture=0.95,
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
            skin_smoothing=0.24,
            neutral_gray=0.24,
            skin_whitening=0.20,
            skin_tone_unify=0.24,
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
            "Adult studio portrait retouching with balanced graduated crease sculpting, ITA-adaptive "
            "brightening, high pore texture retention, and subtle natural jawline slimming."
        ),
        strengths=RetouchStrengths(
            skin_smoothing=0.14,
            neutral_gray=0.36,
            skin_whitening=0.46,
            skin_tone_unify=0.58,
            blemish_removal=0.36,
            shine_removal=0.44,
            eyeglass_glare_removal=0.25,
            eye_bag_removal=0.42,
            nasolabial_fold=0.32,
            fine_wrinkle_removal=0.38,
            smile_line_sculpt=0.24,
            neck_wrinkle_removal=0.20,
            under_eye_cleanup=0.32,
            dodge_burn=0.32,
            warmth_shift=0.06,
            highlight_recovery=0.26,
            shadow_lift=0.22,
            preserve_texture=0.97,
            hair_shine=0.14,
            jaw_slim=0.18,
            allow_liquify=False,
            allow_face_reshape=True,
            auto_subject_adaptation=True,
        ),
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            backdrop=BackdropSettings(cleanup_strength=0.25),
            facial_details=_detail_pack(0.16, outer_enabled=True, outer_strength=0.40),
        ),
    ),
    "commercial_portrait": PresetConfig(
        name="commercial_portrait",
        display_name="Commercial Glamour",
        description=(
            "Flagship commercial finish: full-subject low-frequency optical fill & warm peach "
            "vitality, dual-track full-face/neck semantic tone matching, creamy mid-frequency "
            "skin polish preserving 3D facial depth & micro-pores, and golden oval contour smoothing."
        ),
        strengths=RetouchStrengths(
            skin_smoothing=0.38,
            neutral_gray=0.46,
            skin_whitening=0.50,
            skin_tone_unify=0.68,
            body_skin_tone=0.88,
            body_skin_smoothing=0.34,
            body_skin_evenness=0.46,
            underarm_cleanup=0.52,
            clothing_dewrinkle=0.36,
            blemish_removal=0.60,
            shine_removal=0.72,
            eyeglass_glare_removal=0.45,
            eye_bag_removal=0.58,
            nasolabial_fold=0.42,
            fine_wrinkle_removal=0.50,
            smile_line_sculpt=0.34,
            double_chin_removal=0.28,
            neck_wrinkle_removal=0.38,
            under_eye_cleanup=0.28,
            dodge_burn=0.30,
            warmth_shift=0.04,
            highlight_recovery=0.16,
            shadow_lift=0.22,
            preserve_texture=0.93,
            eye_white=0.38,
            eyebrow_detail=0.16,
            lip_color=0.34,
            blush=0.18,
            blush_shade="peach",
            aegyo_sal=0.18,
            contour=0.22,
            eye_size=0.18,
            jaw_slim=0.34,
            cheekbone_slim=0.22,
            smooth_face_contour=0.56,
            smile_lift=0.30,
            hair_part_fill=0.30,
            hair_shine=0.20,
            hair_volume=0.14,
            allow_liquify=False,
            allow_face_reshape=True,
            auto_subject_adaptation=True,
        ),
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            subject=ColorAdjustments(
                exposure=0.08,
                contrast=-0.04,
                highlights=-0.10,
                shadows=0.18,
                temperature=0.025,
                tint=0.02,
                vibrance=0.11,
            ),
            background=ColorAdjustments(
                exposure=-0.08,
                contrast=0.05,
                highlights=-0.22,
                blacks=-0.03,
                vibrance=0.08,
            ),
            backdrop=BackdropSettings(cleanup_strength=0.35),
            relight=RelightSettings(
                preset="soft_fill",
                strength=26.0,
                warmth=8.0,
                shadow_lift=22.0,
                preserve_background=92.0,
            ),
            detail=DetailAdjustments(sharpening=0.10, noise_reduction=0.06, clarity=-0.04),
            facial_details=_detail_pack(
                0.18,
                outer_enabled=True,
                outer_strength=0.62,
                catchlight_enabled=True,
                catchlight_strength=0.48,
            ),
        ),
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
    overrides: dict[str, float | bool | str] | None = None,
    *,
    adjustments: EditSettings | None = None,
    face_edits: list[FaceEdit] | None = None,
    export_format: str | None = None,
    export_bit_depth: int | None = None,
    export_color_space: str | None = None,
    preserve_exif: bool | None = None,
    tiff_compression: str | None = None,
    export_quality: int | None = None,
    webp_lossless: bool | None = None,
    export_max_edge: int | None = None,
    create_psd: bool | None = None,
    create_proof: bool | None = None,
    watermark: WatermarkSettings | None = None,
    filename_template: FilenameTemplate | None = None,
    art_frame: ArtFrameSettings | None = None,
    export_before_after: bool | None = None,
    before_after_layout: str | None = None,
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
        if strengths.skin_whitening > CHILD_SAFE_MAX_WHITENING:
            raise ValueError(
                f"Preset '{preset.name}' enforces skin_whitening <= "
                f"{CHILD_SAFE_MAX_WHITENING}."
            )
        if strengths.smooth_face_contour > 0.0:
            strengths = strengths.model_copy(update={"smooth_face_contour": 0.0})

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
        if preset.child_safe and any(
            (edit.overrides.skin_whitening or 0) > CHILD_SAFE_MAX_WHITENING
            for edit in face_edits
        ):
            raise ValueError(
                f"Preset '{preset.name}' enforces per-face skin_whitening <= "
                f"{CHILD_SAFE_MAX_WHITENING}."
            )
        updates["face_edits"] = [edit.model_copy(deep=True) for edit in face_edits]
    if adjustments is not None:
        updates["adjustments"] = adjustments
    if export_format is not None:
        updates["export_format"] = export_format
    if export_bit_depth is not None:
        updates["export_bit_depth"] = export_bit_depth
    if export_color_space is not None:
        updates["export_color_space"] = export_color_space
    if preserve_exif is not None:
        updates["preserve_exif"] = preserve_exif
    if tiff_compression is not None:
        updates["tiff_compression"] = tiff_compression
    if export_quality is not None:
        updates["export_quality"] = export_quality
    if webp_lossless is not None:
        updates["webp_lossless"] = webp_lossless
    if export_max_edge is not None:
        updates["export_max_edge"] = export_max_edge
    if create_psd is not None:
        updates["create_psd"] = create_psd
    if create_proof is not None:
        updates["create_proof"] = create_proof
    if watermark is not None:
        updates["watermark"] = watermark
    if filename_template is not None:
        updates["filename_template"] = filename_template
    if art_frame is not None:
        updates["art_frame"] = art_frame
    if export_before_after is not None:
        updates["export_before_after"] = export_before_after
    if before_after_layout is not None:
        updates["before_after_layout"] = before_after_layout

    return preset.model_copy(update=updates)
