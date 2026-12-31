"""Open, composable Preset Schema v2 (.pcpreset) domain models and scope registry."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings
from portrait_craft.core.models import (
    BODY_GEOMETRY_FIELDS,
    FACE_GEOMETRY_FIELDS,
    ComputeMode,
    PresetConfig,
    RetouchStrengths,
)
from portrait_craft.core.presets import (
    CHILD_SAFE_MAX_SKIN_SMOOTHING,
    CHILD_SAFE_MAX_WHITENING,
    CHILD_SAFE_MAX_WRINKLE_SCULPT,
)

PresetKind = Literal["portrait", "scene", "combo", "modifier"]

PresetScope = Literal[
    "portrait.skin",
    "portrait.wrinkle_detail",
    "portrait.makeup",
    "portrait.face_reshape",
    "portrait.body_reshape",
    "portrait.clothing",
    "scene.tone_color",
    "scene.hsl_grading",
    "scene.regions",
    "scene.lighting_backdrop",
    "scene.lut",
    "scene.detail_effects",
]

PresetOriginSource = Literal[
    "native",
    "lightroom_xmp",
    "lightroom_lrtemplate",
    "lightroom_dng",
    "capture_one",
    "photoshop_acv",
    "davinci_lut",
    "davinci_drx",
    "hald_clut",
    "image_pair_infer",
    "screenshot_ocr",
    "legacy_v1",
    "community",
]

SubjectRoleKey = Literal["female", "male", "child", "senior"]

PORTRAIT_SCOPES: tuple[PresetScope, ...] = (
    "portrait.skin",
    "portrait.wrinkle_detail",
    "portrait.makeup",
    "portrait.face_reshape",
    "portrait.body_reshape",
    "portrait.clothing",
)

SCENE_SCOPES: tuple[PresetScope, ...] = (
    "scene.tone_color",
    "scene.hsl_grading",
    "scene.regions",
    "scene.lighting_backdrop",
    "scene.lut",
    "scene.detail_effects",
)

ALL_PRESET_SCOPES: tuple[PresetScope, ...] = (*PORTRAIT_SCOPES, *SCENE_SCOPES)

SCOPE_STRENGTH_FIELDS: dict[PresetScope, tuple[str, ...]] = {
    "portrait.skin": (
        "skin_smoothing",
        "neutral_gray",
        "skin_whitening",
        "skin_tone_unify",
        "body_skin_tone",
        "body_skin_smoothing",
        "body_skin_evenness",
        "hand_beautify",
        "blemish_removal",
        "freckle_reduction",
        "mole_removal",
        "preserve_texture",
        "warmth_shift",
        "highlight_recovery",
        "shadow_lift",
        "auto_subject_adaptation",
    ),
    "portrait.wrinkle_detail": (
        "shine_removal",
        "eyeglass_glare_removal",
        "eye_bag_removal",
        "nasolabial_fold",
        "fine_wrinkle_removal",
        "smile_line_sculpt",
        "double_chin_removal",
        "neck_wrinkle_removal",
        "under_eye_cleanup",
        "dodge_burn",
        "eye_white",
        "eye_redness_removal",
        "teeth_whitening",
        "teeth_neatness",
        "gummy_smile_reduce",
        "lip_color",
        "lip_wrinkle_smooth",
        "eyebrow_detail",
        "hair_part_fill",
        "hairline_fluff_fill",
        "hair_shine",
        "white_hair_darken",
        "hair_root_touchup",
        "underarm_cleanup",
    ),
    "portrait.makeup": (
        "lipstick",
        "lipstick_shade",
        "lipstick_finish",
        "blush",
        "blush_shade",
        "eyeshadow",
        "aegyo_sal",
        "contour",
        "eyebrow_fill",
        "iris_clarity",
        "contact_lens_tint",
        "contact_lens_shade",
        "dewy_skin_highlight",
    ),
    "portrait.face_reshape": (
        "allow_face_reshape",
        "allow_liquify",
        *(f for f in FACE_GEOMETRY_FIELDS if f != "double_chin_removal"),
    ),
    "portrait.body_reshape": (
        "allow_body_reshape",
        *BODY_GEOMETRY_FIELDS,
    ),
    "portrait.clothing": (
        "clothing_dewrinkle",
        "clothing_lint_removal",
    ),
    "scene.tone_color": (),
    "scene.hsl_grading": (),
    "scene.regions": (),
    "scene.lighting_backdrop": (),
    "scene.lut": (),
    "scene.detail_effects": (),
}

COLOR_TONE_KEYS: tuple[str, ...] = (
    "exposure",
    "contrast",
    "highlights",
    "shadows",
    "whites",
    "blacks",
    "temperature",
    "tint",
    "vibrance",
    "saturation",
    "black_point",
    "white_point",
    "gamma",
    "curve",
    "curve_red",
    "curve_green",
    "curve_blue",
)

NON_PORTABLE_ADJUSTMENT_KEYS: frozenset[str] = frozenset(
    {
        "cleanup_id",
        "framing",
        "local_adjustments",
        "repairs",
        "mask_corrections",
        "dodge_burn_strokes",
        "frequency_separation",
        "liquify_strokes",
        "liquify_freeze_strokes",
    }
)

_PRESET_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9:_-]{1,95}$")
_DATA_THUMBNAIL_PATTERN = re.compile(r"^data:image/jpeg;base64,[A-Za-z0-9+/]+={0,2}$")
_VALID_STRENGTH_KEYS = frozenset(RetouchStrengths.model_fields.keys())


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class PresetAuthor(BaseModel):
    """Attribution metadata for open presets."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="Local Studio", min_length=1, max_length=60)
    url: str | None = Field(default=None, max_length=300)
    license: str | None = Field(default="CC0-1.0", max_length=60)


class PresetOrigin(BaseModel):
    """Provenance metadata describing how a preset was created or imported."""

    model_config = ConfigDict(extra="forbid")

    source: PresetOriginSource = "native"
    imported_at: str | None = Field(default=None, max_length=40)
    fidelity_note: str | None = Field(default=None, max_length=200)
    source_filename: str | None = Field(default=None, max_length=160)


class RoleProfileConfig(BaseModel):
    """Per-role adaptive multipliers & overrides for multi-subject portrait presets."""

    model_config = ConfigDict(extra="forbid")

    auto_adapt: bool = True
    multipliers: dict[SubjectRoleKey, float] = Field(
        default_factory=lambda: {
            "female": 1.0,
            "male": 0.65,
            "child": 0.35,
            "senior": 0.60,
        }
    )
    role_overrides: dict[SubjectRoleKey, dict[str, float | bool | str]] = Field(
        default_factory=dict
    )

    @field_validator("multipliers")
    @classmethod
    def _validate_multipliers(
        cls, value: dict[SubjectRoleKey, float]
    ) -> dict[SubjectRoleKey, float]:
        for role, gain in value.items():
            if not (0.0 <= gain <= 1.5):
                raise ValueError(
                    f"Role multiplier for '{role}' must be between 0.0 and 1.5."
                )
        return value

    @field_validator("role_overrides")
    @classmethod
    def _validate_role_overrides(
        cls, value: dict[SubjectRoleKey, dict[str, float | bool | str]]
    ) -> dict[SubjectRoleKey, dict[str, float | bool | str]]:
        for role, overrides in value.items():
            unknown = set(overrides) - _VALID_STRENGTH_KEYS
            if unknown:
                raise ValueError(
                    f"Unknown strength key(s) in role_overrides[{role}]: {sorted(unknown)}"
                )
        return value


class PresetLutBundle(BaseModel):
    """Portable 3D LUT reference embedded or linked from a scene preset."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    name: str = Field(min_length=1, max_length=100)
    strength: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    embedded_cube_relpath: str | None = Field(default=None, max_length=160)


class ComboRefs(BaseModel):
    """Explicit portrait + scene slot references for a composable combo preset."""

    model_config = ConfigDict(extra="forbid")

    portrait_id: str | None = Field(default=None, max_length=96)
    portrait_strength: float = Field(default=1.0, ge=0.0, le=1.5, allow_inf_nan=False)
    scene_id: str | None = Field(default=None, max_length=96)
    scene_strength: float = Field(default=1.0, ge=0.0, le=1.5, allow_inf_nan=False)


class PresetPayload(BaseModel):
    """Partial white-box parameter payload scoped by PresetV2.scopes."""

    model_config = ConfigDict(extra="forbid")

    strengths: dict[str, float | bool | str] = Field(default_factory=dict)
    adjustments: dict[str, Any] = Field(default_factory=dict)
    lut_bundle: PresetLutBundle | None = None

    @field_validator("strengths")
    @classmethod
    def _validate_strengths(
        cls, value: dict[str, float | bool | str]
    ) -> dict[str, float | bool | str]:
        unknown = set(value) - _VALID_STRENGTH_KEYS
        if unknown:
            raise ValueError(f"Unknown strength field(s): {sorted(unknown)}")
        if value:
            # Validate field bounds & enum values against RetouchStrengths.
            RetouchStrengths.model_validate(value)
        return value

    @field_validator("adjustments")
    @classmethod
    def _validate_adjustments(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            return value
        forbidden = set(value) & NON_PORTABLE_ADJUSTMENT_KEYS
        if forbidden:
            raise ValueError(
                f"Non-portable single-photo adjustment key(s) cannot be stored in presets: {sorted(forbidden)}"
            )
        # Validate partial adjustments by projecting onto EditSettings.
        EditSettings.model_validate(value)
        return value


class PresetV2(BaseModel):
    """Open, composable Portrait Craft Preset v2 (.pcpreset)."""

    model_config = ConfigDict(extra="forbid")

    schema_name: Literal["portrait-craft.preset"] = Field(
        default="portrait-craft.preset", alias="schema"
    )
    version: Literal[2] = 2
    id: str = Field(min_length=2, max_length=96)
    kind: PresetKind
    name: str = Field(min_length=1, max_length=60)
    category: str = Field(default="自定义", min_length=1, max_length=40)
    tags: list[str] = Field(default_factory=list, max_length=16)
    description: str = Field(default="", max_length=240)
    builtin: bool = False
    favorite: bool = False
    swatch: str | None = Field(default=None, max_length=64)
    author: PresetAuthor = Field(default_factory=PresetAuthor)
    origin: PresetOrigin = Field(default_factory=PresetOrigin)
    scopes: list[PresetScope] = Field(min_length=1, max_length=12)
    default_strength: float = Field(default=1.0, ge=0.0, le=1.5, allow_inf_nan=False)
    child_safe: bool = False
    look: Literal["natural", "vivid"] | None = None
    role_profiles: RoleProfileConfig | None = None
    payload: PresetPayload = Field(default_factory=PresetPayload)
    combo_refs: ComboRefs | None = None
    thumbnail: str | None = Field(default=None, max_length=96_000)
    created_at: str = Field(default_factory=_utc_now_iso, max_length=40)
    updated_at: str = Field(default_factory=_utc_now_iso, max_length=40)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not _PRESET_ID_PATTERN.fullmatch(value) or ".." in value:
            raise ValueError(
                "Preset id must contain only ASCII letters, digits, ':', '_', or '-'."
            )
        return value

    @field_validator("tags")
    @classmethod
    def _normalize_tags(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            item = raw.strip()[:24]
            if item and item.casefold() not in seen:
                seen.add(item.casefold())
                cleaned.append(item)
        return cleaned

    @field_validator("thumbnail")
    @classmethod
    def _validate_thumbnail(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if not _DATA_THUMBNAIL_PATTERN.fullmatch(value):
            raise ValueError("Preset thumbnail must be a base64 JPEG data URL.")
        return value

    @model_validator(mode="after")
    def _validate_domain_invariants(self) -> PresetV2:
        # Deduplicate scopes preserving order
        deduped: list[PresetScope] = []
        for scope in self.scopes:
            if scope not in deduped:
                deduped.append(scope)
        self.scopes = deduped

        portrait_set = set(PORTRAIT_SCOPES)
        scene_set = set(SCENE_SCOPES)
        scope_set = set(self.scopes)

        if self.kind == "portrait" and (scope_set - portrait_set):
            raise ValueError("Portrait presets may only declare portrait.* scopes.")
        if self.kind == "scene" and (scope_set - scene_set):
            raise ValueError("Scene presets may only declare scene.* scopes.")

        if self.child_safe:
            enforce_preset_v2_child_safe(self.payload.strengths, preset_name=self.name)
        return self

    def dump_public(self) -> dict[str, Any]:
        """Serialize using the canonical `schema` alias."""
        return self.model_dump(mode="json", by_alias=True)


def enforce_preset_v2_child_safe(
    strengths: dict[str, float | bool | str],
    *,
    preset_name: str = "child_safe",
) -> None:
    """Enforce strict child-safe invariants on any portrait preset payload."""
    if (
        strengths.get("allow_liquify") is True
        or strengths.get("allow_face_reshape") is True
        or strengths.get("allow_body_reshape") is True
    ):
        raise ValueError(
            f"Preset '{preset_name}' is child-safe and forbids liquify, face reshape, and body reshape."
        )
    smoothing = strengths.get("skin_smoothing")
    if isinstance(smoothing, (int, float)) and smoothing > CHILD_SAFE_MAX_SKIN_SMOOTHING:
        raise ValueError(
            f"Preset '{preset_name}' enforces skin_smoothing <= {CHILD_SAFE_MAX_SKIN_SMOOTHING}."
        )
    for wrinkle_key in ("fine_wrinkle_removal", "smile_line_sculpt"):
        val = strengths.get(wrinkle_key)
        if isinstance(val, (int, float)) and val > CHILD_SAFE_MAX_WRINKLE_SCULPT:
            raise ValueError(
                f"Preset '{preset_name}' enforces {wrinkle_key} <= {CHILD_SAFE_MAX_WRINKLE_SCULPT}."
            )
    whitening = strengths.get("skin_whitening")
    if isinstance(whitening, (int, float)) and whitening > CHILD_SAFE_MAX_WHITENING:
        raise ValueError(
            f"Preset '{preset_name}' enforces skin_whitening <= {CHILD_SAFE_MAX_WHITENING}."
        )


def allowed_strength_keys_for_scopes(scopes: list[PresetScope]) -> set[str]:
    allowed: set[str] = set()
    for scope in scopes:
        allowed.update(SCOPE_STRENGTH_FIELDS.get(scope, ()))
    return allowed


def filter_payload_by_scopes(
    payload: PresetPayload,
    scopes: list[PresetScope],
) -> PresetPayload:
    """Strip any payload keys outside the declared scopes to enforce strict orthogonality."""
    scope_set = set(scopes)
    allowed_strengths = allowed_strength_keys_for_scopes(scopes)
    strengths = {
        key: value
        for key, value in payload.strengths.items()
        if key in allowed_strengths
    }

    raw_adj = payload.adjustments or {}
    adj: dict[str, Any] = {}

    if "portrait.wrinkle_detail" in scope_set and "facial_details" in raw_adj:
        adj["facial_details"] = raw_adj["facial_details"]

    color_in = raw_adj.get("color")
    if isinstance(color_in, dict):
        color_out: dict[str, Any] = {}
        if "scene.tone_color" in scope_set:
            for key in COLOR_TONE_KEYS:
                if key in color_in:
                    color_out[key] = color_in[key]
        if "scene.hsl_grading" in scope_set and "hsl" in color_in:
            color_out["hsl"] = color_in["hsl"]
        if color_out:
            adj["color"] = color_out

    if "scene.hsl_grading" in scope_set:
        for key in ("color_grading", "camera_calibration", "defringe"):
            if key in raw_adj:
                adj[key] = raw_adj[key]

    if "scene.regions" in scope_set:
        for key in ("subject", "background", "clothing"):
            if key in raw_adj:
                adj[key] = raw_adj[key]

    if "scene.lighting_backdrop" in scope_set:
        for key in (
            "relight",
            "backdrop",
            "background_blur",
            "background_blur_mode",
            "depth_focal_plane",
            "depth_auto_focus",
            "depth_aperture",
        ):
            if key in raw_adj:
                adj[key] = raw_adj[key]

    lut_bundle = payload.lut_bundle if "scene.lut" in scope_set else None
    if "scene.lut" in scope_set and "lut" in raw_adj:
        adj["lut"] = raw_adj["lut"]

    if "scene.detail_effects" in scope_set:
        for key in (
            "detail",
            "dehaze",
            "vignette_amount",
            "vignette_midpoint",
            "vignette_feather",
            "restore",
        ):
            if key in raw_adj:
                adj[key] = raw_adj[key]

    return PresetPayload(strengths=strengths, adjustments=adj, lut_bundle=lut_bundle)


def _merge_dict_deep(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict_deep(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_preset_v2_to_config(
    preset: PresetV2,
    *,
    preset_lookup: dict[str, PresetV2] | None = None,
) -> PresetConfig:
    """Materialize a PresetV2 (portrait/scene/combo/modifier) into a renderable PresetConfig."""
    neutral_strengths = RetouchStrengths(
        skin_smoothing=0.0,
        blemish_removal=0.0,
        under_eye_cleanup=0.0,
        dodge_burn=0.0,
        warmth_shift=0.0,
        highlight_recovery=0.0,
        shadow_lift=0.0,
        preserve_texture=0.92,
    ).model_dump()
    neutral_adjustments = EditSettings().model_dump()

    strength_updates: dict[str, Any] = {}
    adjustment_updates: dict[str, Any] = {}
    look: Literal["natural", "vivid"] = preset.look or "natural"
    child_safe = preset.child_safe

    if preset.kind == "combo" and preset.combo_refs and preset_lookup:
        if preset.combo_refs.portrait_id and preset.combo_refs.portrait_id in preset_lookup:
            p_item = preset_lookup[preset.combo_refs.portrait_id]
            strength_updates.update(p_item.payload.strengths)
            adjustment_updates = _merge_dict_deep(
                adjustment_updates, p_item.payload.adjustments
            )
            child_safe = child_safe or p_item.child_safe
            if p_item.look:
                look = p_item.look
        if preset.combo_refs.scene_id and preset.combo_refs.scene_id in preset_lookup:
            s_item = preset_lookup[preset.combo_refs.scene_id]
            adjustment_updates = _merge_dict_deep(
                adjustment_updates, s_item.payload.adjustments
            )
            if s_item.look:
                look = s_item.look

    # Apply direct payload on top (or as sole source for portrait/scene/modifier)
    strength_updates.update(preset.payload.strengths)
    adjustment_updates = _merge_dict_deep(adjustment_updates, preset.payload.adjustments)

    # For pure scene presets rendered alone (e.g. thumbnail preview), keep zero retouch distortion
    merged_strengths = {**neutral_strengths, **strength_updates}
    merged_adjustments = _merge_dict_deep(neutral_adjustments, adjustment_updates)

    return PresetConfig(
        name=preset.id,
        display_name=preset.name,
        description=preset.description or preset.name,
        strengths=RetouchStrengths.model_validate(merged_strengths),
        look=look,
        adjustments=EditSettings.model_validate(merged_adjustments),
        child_safe=child_safe,
        recommended_compute=ComputeMode.LOCAL,
    )


def resolve_preset_v2_slots_to_config(
    preset_lookup: dict[str, PresetV2],
    *,
    portrait_id: str | None = None,
    scene_id: str | None = None,
    combo_id: str | None = None,
) -> tuple[PresetConfig, PresetV2 | None, PresetV2 | None] | None:
    """Resolve explicit portrait/scene/combo PresetV2 IDs into one composed PresetConfig.

    Returns ``None`` if none of the requested IDs exist in ``preset_lookup``.
    """
    eff_portrait_id = (portrait_id or "").strip() or None
    eff_scene_id = (scene_id or "").strip() or None
    combo_item = preset_lookup.get((combo_id or "").strip()) if combo_id else None

    if combo_item is not None and combo_item.combo_refs is not None:
        if not eff_portrait_id and combo_item.combo_refs.portrait_id:
            eff_portrait_id = combo_item.combo_refs.portrait_id
        if not eff_scene_id and combo_item.combo_refs.scene_id:
            eff_scene_id = combo_item.combo_refs.scene_id

    portrait_item = preset_lookup.get(eff_portrait_id) if eff_portrait_id else None
    scene_item = preset_lookup.get(eff_scene_id) if eff_scene_id else None

    if portrait_item is None and scene_item is None and combo_item is None:
        return None

    neutral_strengths = RetouchStrengths(
        skin_smoothing=0.0,
        blemish_removal=0.0,
        under_eye_cleanup=0.0,
        dodge_burn=0.0,
        warmth_shift=0.0,
        highlight_recovery=0.0,
        shadow_lift=0.0,
        preserve_texture=0.92,
    ).model_dump()
    neutral_adjustments = EditSettings().model_dump()

    strength_updates: dict[str, Any] = {}
    adjustment_updates: dict[str, Any] = {}
    look: Literal["natural", "vivid"] = "natural"
    child_safe = False

    if combo_item is not None and portrait_item is None and scene_item is None:
        strength_updates.update(combo_item.payload.strengths)
        adjustment_updates = _merge_dict_deep(adjustment_updates, combo_item.payload.adjustments)
        child_safe = child_safe or combo_item.child_safe
        if combo_item.look:
            look = combo_item.look

    if portrait_item is not None:
        strength_updates.update(portrait_item.payload.strengths)
        adjustment_updates = _merge_dict_deep(adjustment_updates, portrait_item.payload.adjustments)
        child_safe = child_safe or portrait_item.child_safe
        if portrait_item.look:
            look = portrait_item.look

    if scene_item is not None:
        adjustment_updates = _merge_dict_deep(adjustment_updates, scene_item.payload.adjustments)
        if scene_item.look:
            look = scene_item.look

    if child_safe:
        strength_updates["allow_face_reshape"] = False
        strength_updates["allow_body_reshape"] = False
        strength_updates["allow_liquify"] = False
        if isinstance(strength_updates.get("skin_smoothing"), (int, float)):
            strength_updates["skin_smoothing"] = min(
                float(strength_updates["skin_smoothing"]),
                CHILD_SAFE_MAX_SKIN_SMOOTHING,
            )
        if isinstance(strength_updates.get("skin_whitening"), (int, float)):
            strength_updates["skin_whitening"] = min(
                float(strength_updates["skin_whitening"]),
                CHILD_SAFE_MAX_WHITENING,
            )

    merged_strengths = {**neutral_strengths, **strength_updates}
    merged_adjustments = _merge_dict_deep(neutral_adjustments, adjustment_updates)

    primary = combo_item or portrait_item or scene_item
    assert primary is not None
    display_parts = [item.name for item in (portrait_item, scene_item) if item is not None]
    display_name = " + ".join(display_parts) if display_parts else primary.name

    config = PresetConfig(
        name=primary.id,
        display_name=display_name,
        description=primary.description or display_name,
        strengths=RetouchStrengths.model_validate(merged_strengths),
        look=look,
        adjustments=EditSettings.model_validate(merged_adjustments),
        child_safe=child_safe,
        recommended_compute=ComputeMode.LOCAL,
    )
    return config, portrait_item, scene_item


def detect_non_neutral_scopes(
    strengths: dict[str, Any],
    adjustments: dict[str, Any],
) -> list[PresetScope]:
    """Infer which scopes carry meaningful non-neutral values from a legacy recipe."""
    neutral_s = RetouchStrengths(
        skin_smoothing=0.0,
        blemish_removal=0.0,
        under_eye_cleanup=0.0,
        dodge_burn=0.0,
        warmth_shift=0.0,
        highlight_recovery=0.0,
        shadow_lift=0.0,
        preserve_texture=0.92,
    ).model_dump()
    neutral_a = EditSettings().model_dump()
    neutral_color = ColorAdjustments().model_dump()

    scopes: list[PresetScope] = []
    for scope in PORTRAIT_SCOPES:
        keys = SCOPE_STRENGTH_FIELDS[scope]
        changed = any(
            key in strengths and strengths[key] != neutral_s.get(key)
            for key in keys
        )
        if not changed and scope == "portrait.wrinkle_detail":
            fd = adjustments.get("facial_details")
            if isinstance(fd, dict) and fd != neutral_a["facial_details"]:
                changed = True
        if changed:
            scopes.append(scope)

    color = adjustments.get("color")
    if isinstance(color, dict):
        if any(
            key in color and color[key] != neutral_color.get(key)
            for key in COLOR_TONE_KEYS
        ):
            scopes.append("scene.tone_color")
        if color.get("hsl"):
            scopes.append("scene.hsl_grading")

    if "scene.hsl_grading" not in scopes and any(
        adjustments.get(k) not in (None, neutral_a[k])
        for k in ("color_grading", "camera_calibration", "defringe")
    ):
        scopes.append("scene.hsl_grading")

    if any(
        adjustments.get(k) not in (None, neutral_a[k])
        for k in ("subject", "background", "clothing")
    ):
        scopes.append("scene.regions")

    if any(
        adjustments.get(k) not in (None, neutral_a[k])
        for k in ("relight", "backdrop", "background_blur")
    ):
        scopes.append("scene.lighting_backdrop")

    if adjustments.get("lut"):
        scopes.append("scene.lut")

    if any(
        adjustments.get(k) not in (None, neutral_a[k])
        for k in ("detail", "dehaze", "vignette_amount", "restore")
    ):
        scopes.append("scene.detail_effects")

    return scopes or ["portrait.skin", "scene.tone_color"]


def sanitize_preset_id(raw_id: str) -> str:
    """Convert any arbitrary string into a safe preset id."""
    cleaned = re.sub(r"[^a-zA-Z0-9:_-]+", "_", raw_id.strip()).strip("_:-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"p_{cleaned or 'preset'}"
    return cleaned[:96]


class PresetV2CreateRequest(BaseModel):
    """Create or upsert a local user PresetV2."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, max_length=96)
    kind: PresetKind
    name: str = Field(min_length=1, max_length=60)
    category: str = Field(default="自定义", min_length=1, max_length=40)
    tags: list[str] = Field(default_factory=list, max_length=16)
    description: str = Field(default="", max_length=240)
    favorite: bool = False
    swatch: str | None = Field(default=None, max_length=64)
    author: PresetAuthor = Field(default_factory=PresetAuthor)
    origin: PresetOrigin = Field(default_factory=PresetOrigin)
    scopes: list[PresetScope] = Field(min_length=1, max_length=12)
    default_strength: float = Field(default=1.0, ge=0.0, le=1.5, allow_inf_nan=False)
    child_safe: bool = False
    look: Literal["natural", "vivid"] | None = None
    role_profiles: RoleProfileConfig | None = None
    payload: PresetPayload = Field(default_factory=PresetPayload)
    combo_refs: ComboRefs | None = None
    thumbnail: str | None = Field(default=None, max_length=96_000)


class PresetV2UpdateRequest(BaseModel):
    """Mutable fields when updating an existing local PresetV2."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=60)
    category: str | None = Field(default=None, min_length=1, max_length=40)
    tags: list[str] | None = Field(default=None, max_length=16)
    description: str | None = Field(default=None, max_length=240)
    favorite: bool | None = None
    scopes: list[PresetScope] | None = Field(default=None, min_length=1, max_length=12)
    default_strength: float | None = Field(default=None, ge=0.0, le=1.5, allow_inf_nan=False)
    child_safe: bool | None = None
    role_profiles: RoleProfileConfig | None = None
    payload: PresetPayload | None = None
    combo_refs: ComboRefs | None = None
    thumbnail: str | None = Field(default=None, max_length=96_000)


class LegacyPresetItem(BaseModel):
    """One v1 SavedRecipe entry sent by the desktop app during auto-migration."""

    model_config = ConfigDict(extra="ignore")

    id: str | None = None
    name: str = Field(min_length=1, max_length=60)
    category: str = Field(default="旧版迁移", max_length=40)
    favorite: bool = False
    thumbnail: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    recipe: dict[str, Any]


class LegacyMigrationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entries: list[LegacyPresetItem] = Field(min_length=1, max_length=256)


class PresetPackExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset_ids: list[str] = Field(min_length=1, max_length=128)
    pack_name: str = Field(default="portrait-craft-pack", min_length=1, max_length=80)


class PresetV2ThumbnailsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_path: str = Field(min_length=1, max_length=4096)
    preset_ids: list[str] = Field(min_length=1, max_length=128)
    max_edge: int = Field(default=192, ge=80, le=320)
