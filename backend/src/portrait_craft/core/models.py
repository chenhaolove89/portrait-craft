"""Pydantic v2 domain models for Portrait Craft."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from portrait_craft.core.asset_gateway import AssetRef
from portrait_craft.core.edit_settings import (
    EditSettings,
    Framing,
    FreqSepSoloView,
    InteractiveMaskPrompt,
    PortraitMask,
    Unit,
)
from portrait_craft.core.messages import Locale

LipstickShade = Literal["bean_paste", "peach", "crimson", "brick_red"]
LipstickFinish = Literal["satin", "matte", "gloss"]
BlushShade = Literal["peach", "rose", "apricot", "berry"]
ContactLensShade = Literal["natural", "amber_brown", "cool_ash", "black_tea"]
SubjectRoleOverride = Literal["auto", "child", "female", "male", "senior"]
ExportColorSpace = Literal["srgb", "display_p3", "adobe_rgb"]
ExportFormat = Literal["jpg", "png", "tiff", "webp"]
ArtFrameStyle = Literal["none", "gallery_white", "dark_minimal", "film_strip"]
BeforeAfterLayout = Literal["split_vertical", "side_by_side"]
WatermarkPosition = Literal[
    "top_left",
    "top_center",
    "top_right",
    "middle_left",
    "center",
    "middle_right",
    "bottom_left",
    "bottom_center",
    "bottom_right",
    "tile",
]


class WatermarkSettings(BaseModel):
    """Non-destructive export watermark configuration (text or local transparent PNG logo)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    kind: Literal["text", "logo"] = "text"
    text: str = Field(default="© PortraitCraft Studio", max_length=120)
    logo_path: str | None = Field(default=None, max_length=4096)
    font_scale: float = Field(default=0.036, ge=0.01, le=0.18, allow_inf_nan=False)
    color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    opacity: float = Field(default=0.45, ge=0.0, le=1.0, allow_inf_nan=False)
    position: WatermarkPosition = "bottom_right"
    margin_ratio: float = Field(default=0.04, ge=0.0, le=0.25, allow_inf_nan=False)
    rotation: float = Field(default=0.0, ge=-180.0, le=180.0, allow_inf_nan=False)


class FilenameTemplate(BaseModel):
    """Composable batch delivery filename template with strict path sanitization."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    pattern: str = Field(default="{orig}", min_length=1, max_length=160)
    seq_start: int = Field(default=1, ge=0, le=999999)
    date_str: str | None = Field(default=None, pattern=r"^\d{8}$")


class ArtFrameSettings(BaseModel):
    """Master EXIF gallery border & typography frame applied during social/print export."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    style: ArtFrameStyle = "gallery_white"
    show_camera: bool = True
    show_lens: bool = True
    show_exif_params: bool = True
    show_date: bool = False
    custom_title: str = Field(default="", max_length=80)
    custom_subtitle: str = Field(default="", max_length=120)
    signature: str = Field(default="", max_length=60)
    border_scale: float = Field(default=1.0, ge=0.6, le=1.6, allow_inf_nan=False)


class ComputeMode(StrEnum):
    """Execution backend selection for compute-intensive stages."""

    LOCAL = "local"
    CLOUD = "cloud"
    HYBRID = "hybrid"


class RetouchStrengths(BaseModel):
    """Normalized non-destructive retouching parameters."""

    skin_smoothing: float = Field(default=0.22, ge=0.0, le=1.0)
    neutral_gray: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    skin_whitening: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    skin_tone_unify: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    body_skin_tone: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    blemish_removal: float = Field(default=0.45, ge=0.0, le=1.0)
    freckle_reduction: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    mole_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    shine_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    eyeglass_glare_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    eye_bag_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    nasolabial_fold: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    fine_wrinkle_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    smile_line_sculpt: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    double_chin_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    neck_wrinkle_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    under_eye_cleanup: float = Field(default=0.22, ge=0.0, le=1.0)
    dodge_burn: float = Field(default=0.20, ge=0.0, le=1.0)
    warmth_shift: float = Field(default=0.08, ge=-1.0, le=1.0)
    highlight_recovery: float = Field(default=0.30, ge=0.0, le=1.0)
    shadow_lift: float = Field(default=0.20, ge=0.0, le=1.0)
    preserve_texture: float = Field(default=0.88, ge=0.0, le=1.0)
    eye_white: float = Field(default=0.0, ge=0.0, le=1.0)
    eye_redness_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    teeth_whitening: float = Field(default=0.0, ge=0.0, le=1.0)
    teeth_neatness: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    gummy_smile_reduce: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    lip_color: float = Field(default=0.0, ge=0.0, le=1.0)
    lip_wrinkle_smooth: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    eyebrow_detail: float = Field(default=0.0, ge=0.0, le=1.0)
    eye_size: float = Field(default=0.0, ge=-1.0, le=1.0)
    nose_width: float = Field(default=0.0, ge=-1.0, le=1.0)
    mouth_width: float = Field(default=0.0, ge=-1.0, le=1.0)
    jaw_slim: float = Field(default=0.0, ge=0.0, le=1.0)
    cheekbone_slim: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    smooth_face_contour: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    chin_length: float = Field(default=0.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    face_scale: float = Field(default=0.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    smile_lift: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    hairline_height: float = Field(default=0.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    hair_part_fill: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    hairline_fluff_fill: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    hair_shine: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    white_hair_darken: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    hair_root_touchup: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    hair_volume: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    eye_distance: float = Field(default=0.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    eye_symmetry: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    brow_symmetry: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    head_tilt_correct: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    lipstick: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    lipstick_shade: LipstickShade = "bean_paste"
    lipstick_finish: LipstickFinish = "satin"
    blush: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    blush_shade: BlushShade = "peach"
    eyeshadow: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    aegyo_sal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    contour: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    eyebrow_fill: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    iris_clarity: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    contact_lens_tint: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    contact_lens_shade: ContactLensShade = "natural"
    dewy_skin_highlight: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    body_skin_smoothing: float = Field(default=0.0, ge=0.0, le=1.0)
    body_skin_evenness: float = Field(default=0.0, ge=0.0, le=1.0)
    hand_beautify: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    underarm_cleanup: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    clothing_dewrinkle: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    clothing_lint_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    head_scale: float = Field(default=0.0, ge=-1.0, le=1.0)
    shoulder_width: float = Field(default=0.0, ge=-1.0, le=1.0)
    waist_slim: float = Field(default=0.0, ge=0.0, le=1.0)
    arm_slim: float = Field(default=0.0, ge=0.0, le=1.0)
    hip_width: float = Field(default=0.0, ge=-1.0, le=1.0)
    leg_slim: float = Field(default=0.0, ge=0.0, le=1.0)
    leg_length: float = Field(default=0.0, ge=-1.0, le=1.0)
    swan_neck: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    trapezius_slim: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    accessory_breast_removal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    shoulder_balance: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    full_body_height: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    allow_liquify: bool = Field(default=False)
    allow_face_reshape: bool = Field(default=False)
    allow_body_reshape: bool = Field(default=False)
    auto_subject_adaptation: bool = Field(default=False)


class FaceRetouchOverrides(BaseModel):
    """Optional local overrides for one left-to-right indexed face."""

    skin_smoothing: float | None = Field(default=None, ge=0.0, le=1.0)
    neutral_gray: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    skin_whitening: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    skin_tone_unify: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    body_skin_tone: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    blemish_removal: float | None = Field(default=None, ge=0.0, le=1.0)
    freckle_reduction: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    mole_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    shine_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    eyeglass_glare_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    eye_bag_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    nasolabial_fold: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    fine_wrinkle_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    smile_line_sculpt: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    double_chin_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    neck_wrinkle_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    under_eye_cleanup: float | None = Field(default=None, ge=0.0, le=1.0)
    dodge_burn: float | None = Field(default=None, ge=0.0, le=1.0)
    preserve_texture: float | None = Field(default=None, ge=0.0, le=1.0)
    eye_white: float | None = Field(default=None, ge=0.0, le=1.0)
    eye_redness_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    teeth_whitening: float | None = Field(default=None, ge=0.0, le=1.0)
    teeth_neatness: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    gummy_smile_reduce: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    lip_color: float | None = Field(default=None, ge=0.0, le=1.0)
    lip_wrinkle_smooth: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    eyebrow_detail: float | None = Field(default=None, ge=0.0, le=1.0)
    eye_size: float | None = Field(default=None, ge=-1.0, le=1.0)
    nose_width: float | None = Field(default=None, ge=-1.0, le=1.0)
    mouth_width: float | None = Field(default=None, ge=-1.0, le=1.0)
    jaw_slim: float | None = Field(default=None, ge=0.0, le=1.0)
    cheekbone_slim: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    smooth_face_contour: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    chin_length: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    face_scale: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    smile_lift: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    hairline_height: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    hair_part_fill: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    hairline_fluff_fill: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    hair_shine: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    white_hair_darken: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    hair_root_touchup: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    hair_volume: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    eye_distance: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    eye_symmetry: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    brow_symmetry: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    head_tilt_correct: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    lipstick: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    lipstick_shade: LipstickShade | None = None
    lipstick_finish: LipstickFinish | None = None
    blush: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    blush_shade: BlushShade | None = None
    eyeshadow: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    aegyo_sal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    contour: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    eyebrow_fill: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    iris_clarity: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    contact_lens_tint: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    contact_lens_shade: ContactLensShade | None = None
    dewy_skin_highlight: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    body_skin_smoothing: float | None = Field(default=None, ge=0.0, le=1.0)
    body_skin_evenness: float | None = Field(default=None, ge=0.0, le=1.0)
    hand_beautify: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    underarm_cleanup: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    clothing_dewrinkle: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    clothing_lint_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    head_scale: float | None = Field(default=None, ge=-1.0, le=1.0)
    shoulder_width: float | None = Field(default=None, ge=-1.0, le=1.0)
    waist_slim: float | None = Field(default=None, ge=0.0, le=1.0)
    arm_slim: float | None = Field(default=None, ge=0.0, le=1.0)
    hip_width: float | None = Field(default=None, ge=-1.0, le=1.0)
    leg_slim: float | None = Field(default=None, ge=0.0, le=1.0)
    leg_length: float | None = Field(default=None, ge=-1.0, le=1.0)
    swan_neck: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    trapezius_slim: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    accessory_breast_removal: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    shoulder_balance: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    full_body_height: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    subject_role_override: SubjectRoleOverride | None = None

    def strength_updates(self) -> dict[str, Any]:
        """Return only non-None fields that belong on RetouchStrengths."""
        return self.model_dump(exclude_none=True, exclude={"subject_role_override"})


class FaceEdit(BaseModel):
    """Local retouch settings assigned to a stable, left-to-right face index."""

    face_index: int = Field(ge=0, le=31)
    overrides: FaceRetouchOverrides = Field(default_factory=FaceRetouchOverrides)


class PresetConfig(BaseModel):
    """Named portrait retouching preset configuration."""

    name: str
    display_name: str
    description: str
    strengths: RetouchStrengths
    look: Literal["natural", "vivid"] = "natural"
    adjustments: EditSettings = Field(default_factory=EditSettings)
    face_edits: list[FaceEdit] = Field(default_factory=list, max_length=32)
    child_safe: bool = True
    export_format: ExportFormat = "jpg"
    export_bit_depth: Literal[8, 16] = 8
    export_color_space: ExportColorSpace = "srgb"
    preserve_exif: bool = True
    tiff_compression: Literal["none", "lzw", "deflate"] = "none"
    export_quality: int = Field(default=95, ge=1, le=100)
    webp_lossless: bool = False
    export_max_edge: int | None = Field(default=None, ge=160, le=12000)
    create_psd: bool = True
    create_proof: bool = True
    watermark: WatermarkSettings = Field(default_factory=WatermarkSettings)
    filename_template: FilenameTemplate = Field(default_factory=FilenameTemplate)
    art_frame: ArtFrameSettings = Field(default_factory=ArtFrameSettings)
    export_before_after: bool = False
    before_after_layout: BeforeAfterLayout = "split_vertical"
    locale: Locale | None = Field(default=None, exclude_if=lambda value: value is None)
    recommended_compute: ComputeMode = ComputeMode.LOCAL


FACE_GEOMETRY_FIELDS: tuple[str, ...] = (
    "eye_size",
    "nose_width",
    "mouth_width",
    "jaw_slim",
    "cheekbone_slim",
    "smooth_face_contour",
    "chin_length",
    "face_scale",
    "smile_lift",
    "hairline_height",
    "hair_volume",
    "double_chin_removal",
    "eye_distance",
    "eye_symmetry",
    "brow_symmetry",
    "head_tilt_correct",
)
BODY_GEOMETRY_FIELDS: tuple[str, ...] = (
    "head_scale",
    "shoulder_width",
    "waist_slim",
    "arm_slim",
    "hip_width",
    "leg_slim",
    "leg_length",
    "swan_neck",
    "trapezius_slim",
    "accessory_breast_removal",
    "shoulder_balance",
    "full_body_height",
)
ALL_GEOMETRY_STRENGTH_FIELDS: tuple[str, ...] = (
    *FACE_GEOMETRY_FIELDS,
    *BODY_GEOMETRY_FIELDS,
)


def has_active_body_geometry(strengths: RetouchStrengths) -> bool:
    """Return True when adult body reshape is enabled and any body warp field is non-zero."""
    return bool(
        strengths.allow_body_reshape
        and any(bool(getattr(strengths, field)) for field in BODY_GEOMETRY_FIELDS)
    )


def build_geometry_strength_signature(preset: PresetConfig) -> tuple[Any, ...]:
    """Build a canonical cache key covering all global and per-face geometry-affecting fields."""
    s = preset.strengths
    global_vals = tuple(getattr(s, field) for field in ALL_GEOMETRY_STRENGTH_FIELDS)
    face_warps = tuple(
        (
            edit.face_index,
            *(getattr(edit.overrides, field) for field in ALL_GEOMETRY_STRENGTH_FIELDS),
            edit.overrides.subject_role_override,
        )
        for edit in preset.face_edits
    )
    return (
        preset.child_safe,
        s.allow_liquify,
        s.allow_face_reshape,
        s.allow_body_reshape,
        s.auto_subject_adaptation,
        global_vals,
        face_warps,
    )


class LayerPlan(BaseModel):
    """Planned layer inside the layered PSD handoff document."""

    name: str
    kind: Literal[
        "base",
        "raw_developed",
        "retouch_blemish",
        "retouch_specials",
        "retouch_skin",
        "neutral_gray",
        "body_skin_tone",
        "retouch_detail",
        "dodge_burn",
        "frequency_separation",
        "facial_features",
        "face_reshape",
        "body_skin",
        "body_reshape",
        "color_grade",
        "clothing_color",
        "creative_lut",
        "background_blur",
        "relight",
        "restore",
        "face_restore",
        "local_adjustment",
    ]
    blend_mode: str = "Normal"
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    visible: bool = True
    notes: str = ""


class EditRecipe(BaseModel):
    """Portable editing parameters used by the desktop and command line."""

    preset: str = "natural_family"
    strength_overrides: dict[str, float | bool | str] = Field(default_factory=dict)
    adjustments: EditSettings | None = None
    face_edits: list[FaceEdit] = Field(default_factory=list, max_length=32)


class PreviewCropRect(BaseModel):
    """Normalized viewport crop inside the framed image space for full-res ROI rendering."""

    x: float = Field(ge=0.0, lt=1.0, allow_inf_nan=False)
    y: float = Field(ge=0.0, lt=1.0, allow_inf_nan=False)
    width: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    height: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)


ColorMatchArea = Literal["all", "subject", "background"]


class ColorMatchSettings(BaseModel):
    """Reference-image color transfer settings shared by CLI, API, and desktop."""

    reference_path: str
    strength: float = Field(default=0.75, ge=0.0, le=1.0)
    histogram_match: bool = False
    protect_skin: bool = True
    region_match: bool = False
    match_area: ColorMatchArea = "all"
    method: Literal["reinhard", "lut_3d", "neural_lut"] = "reinhard"
    # Legacy recipes use one linked strength. An explicit zero on either
    # axis must survive loading, syncing, reopening and exporting.
    tone_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    color_strength: float | None = Field(default=None, ge=0.0, le=1.0)

    @property
    def uses_regions(self) -> bool:
        return self.region_match or self.match_area != "all"

    @property
    def channel_strengths(self) -> tuple[float, float]:
        return (
            self.strength if self.tone_strength is None else self.tone_strength,
            self.strength if self.color_strength is None else self.color_strength,
        )

    @property
    def effective_strength(self) -> float:
        return max(self.channel_strengths)


class InteractiveMaskRequest(InteractiveMaskPrompt):
    """SAM 2.1 interactive local mask prediction request in normalized [0, 1] source coordinates."""

    input_path: str
    semantic_mask_key: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    cleanup_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    framing: Framing | None = None
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    invert: bool = False
    feather: float = Field(default=0.0, ge=0.0, le=1.0)


class InteractiveMaskResponse(BaseModel):
    """SAM 2.1 interactive local mask overlay & confidence summary."""

    mask_png: str
    iou_score: float = Field(ge=0.0, le=1.0)
    model_id: str
    source_size: tuple[int, int]
    coverage_ratio: float = Field(ge=0.0, le=1.0)


class PreviewSourceRequest(EditRecipe):
    input_path: str = ""
    asset: AssetRef | None = None
    color_match: ColorMatchSettings | None = None

    @model_validator(mode="after")
    def _ensure_source_specified(self) -> PreviewSourceRequest:
        if self.asset is None and not self.input_path.strip():
            raise ValueError(f"{type(self).__name__} requires either `input_path` or `asset`.")
        return self


class SampleLocalColorRequest(PreviewSourceRequest):
    full_resolution_roi: bool = False
    local_mask_layer_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    point: tuple[Unit, Unit]


class EditPreviewRequest(PreviewSourceRequest):
    export_max_edge: int | None = Field(default=None, ge=160, le=12000)
    portrait_mask: PortraitMask | None = None
    local_mask_layer_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    crop_rect: PreviewCropRect | None = None
    full_resolution_roi: bool = False
    untrimmed_framing: bool = False
    freq_sep_view: FreqSepSoloView = "composite"


class SampleWhiteBalanceRequest(EditRecipe):
    input_path: str
    point: tuple[
        float,
        float,
    ]
    space: Literal["source", "framed"] = "source"
    color_match: ColorMatchSettings | None = None

    @model_validator(mode="after")
    def validate_point(self) -> SampleWhiteBalanceRequest:
        px, py = self.point
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
            raise ValueError("Sample point coordinates must be normalized within [0, 1].")
        return self


class PreviewFaceRegion(BaseModel):
    """Normalized face bounds inside the currently framed preview image."""

    face_index: int = Field(ge=0, le=31)
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(ge=0.0, le=1.0)
    height: float = Field(ge=0.0, le=1.0)


class FaceDiagnostic(BaseModel):
    """Lightweight skin-tone & adaptive whitening diagnostic summary per face."""

    face_index: int = Field(ge=0, le=31)
    box: PreviewFaceRegion
    l_med: float
    ita_deg: float
    skin_tone_tier: Literal["very_light", "light", "intermediate", "tan", "brown", "dark"]
    whitening_hint: str
    effective_whitening_gain: float = Field(ge=0.0, le=1.0)
    whitening_curve: tuple[tuple[float, float, float], ...] | None = None
    whitening_group_lift: tuple[float, float, float] | None = None
    child_safe: bool = False
    neutral_gray_map: str | None = None
    vivid_face_light: bool = False
    person_id: str | None = None
    person_label: str | None = None


class SessionToneTarget(BaseModel):
    """Session-level target skin tone statistics for one clustered identity."""

    person_id: str
    face_index: int = Field(ge=0, le=31)
    target_l_med: float
    target_a_med: float
    target_b_med: float
    target_ita_deg: float
    strength: float = Field(default=0.65, ge=0.0, le=1.0, allow_inf_nan=False)
    norm_cx: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    norm_cy: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)


class ExportRecipe(EditRecipe):
    export_format: ExportFormat = "jpg"
    export_bit_depth: Literal[8, 16] = 8
    export_color_space: ExportColorSpace = "srgb"
    preserve_exif: bool = True
    tiff_compression: Literal["none", "lzw", "deflate"] = "none"
    export_quality: int = Field(default=95, ge=1, le=100)
    webp_lossless: bool = False
    export_max_edge: int | None = Field(default=None, ge=160, le=12000)
    create_psd: bool = True
    create_proof: bool = True
    color_match: ColorMatchSettings | None = None
    watermark: WatermarkSettings = Field(default_factory=WatermarkSettings)
    filename_template: FilenameTemplate = Field(default_factory=FilenameTemplate)
    art_frame: ArtFrameSettings = Field(default_factory=ArtFrameSettings)
    export_before_after: bool = False
    before_after_layout: BeforeAfterLayout = "split_vertical"
    locale: Locale | None = Field(default=None, exclude_if=lambda value: value is None)


class BatchRequest(ExportRecipe):
    """Request to run a non-destructive batch portrait retouching job."""

    input_dir: str = ""
    input_paths: list[str] | None = Field(default=None, min_length=1, max_length=10000)
    source_root_dir: str | None = Field(default=None, max_length=4096)
    input_seq_offsets: list[int] | None = Field(default=None, max_length=10000)
    output_dir: str
    compute_mode: ComputeMode = ComputeMode.LOCAL
    recursive: bool = False
    max_images: int | None = Field(default=None, ge=1)
    session_tone_consistency: bool = False
    session_tone_strength: float = Field(default=0.65, ge=0.0, le=1.0, allow_inf_nan=False)
    session_exposure_wb_sync: bool = False
    session_exposure_wb_strength: float = Field(default=0.65, ge=0.0, le=1.0, allow_inf_nan=False)
    session_source_paths: list[str] | None = Field(default=None, min_length=2, max_length=20000)

    @model_validator(mode="after")
    def _require_input_source(self) -> BatchRequest:
        if self.input_paths is None and not self.input_dir.strip():
            raise ValueError("Provide either input_dir or non-empty input_paths.")
        if self.input_seq_offsets is not None:
            if self.input_paths is None or len(self.input_seq_offsets) != len(self.input_paths):
                raise ValueError("input_seq_offsets must match input_paths length.")
            if any(offset < 0 or offset > 999999 for offset in self.input_seq_offsets):
                raise ValueError("input_seq_offsets values must be between 0 and 999999.")
        return self


class SingleRetouchRequest(ExportRecipe):
    """Request to retouch a single portrait image non-destructively."""

    input_path: str
    output_dir: str
    compute_mode: ComputeMode = ComputeMode.LOCAL


class DeliveryItem(BaseModel):
    """One explicitly selected image, its culling decision, and its own recipe."""

    input_path: str = Field(min_length=1, max_length=4096)
    recipe: ExportRecipe = Field(default_factory=ExportRecipe)
    rating: int = Field(default=0, ge=0, le=5)
    flag: Literal["none", "keep", "reject"] = "none"
    seq_offset: int | None = Field(default=None, ge=0, le=999999)


class DeliveryRequest(BaseModel):
    """Export a chosen set without replacing individual edits with one global preset."""

    output_dir: str = Field(min_length=1, max_length=4096)
    items: list[DeliveryItem] = Field(min_length=1, max_length=500)
    compute_mode: ComputeMode = ComputeMode.LOCAL
    session_tone_consistency: bool = False
    session_tone_strength: float = Field(default=0.65, ge=0.0, le=1.0, allow_inf_nan=False)
    session_exposure_wb_sync: bool = False
    session_exposure_wb_strength: float = Field(default=0.65, ge=0.0, le=1.0, allow_inf_nan=False)
    session_source_paths: list[str] | None = Field(default=None, min_length=2, max_length=20000)
    session_whitening_strength: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )


class DeliveryFile(BaseModel):
    """Portable output locator and its integrity fingerprint."""

    kind: Literal["export", "psd", "proof", "face_proof", "social_compare"]
    relative_path: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DeliveryManifestItem(BaseModel):
    source_path: str
    source_size_bytes: int | None = Field(default=None, ge=0)
    source_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    rating: int = Field(ge=0, le=5)
    flag: Literal["none", "keep", "reject"]
    recipe: ExportRecipe
    status: Literal["pending", "running", "succeeded", "failed"] = "pending"
    outputs: list[DeliveryFile] = Field(default_factory=list)
    error: str | None = None


class DeliveryManifest(BaseModel):
    schema_version: Literal[1] = 1
    job_id: str
    status: Literal["queued", "running", "completed", "partial_failed", "failed", "cancelled"]
    created_at: datetime
    updated_at: datetime
    items: list[DeliveryManifestItem]


class DeliveryVerification(BaseModel):
    job_id: str
    manifest_path: str
    valid: bool
    checked_files: int = 0
    issues: list[str] = Field(default_factory=list)


class TetherRequest(BaseModel):
    """Watch a camera-software hot folder and import only newly arriving images."""

    watch_dir: str = Field(min_length=1, max_length=4096)
    session_dir: str = Field(min_length=1, max_length=4096)
    recursive: bool = False
    auto_grade: bool = False
    auto_advance: bool = True
    live_preset: str | None = Field(default=None, max_length=64)
    live_recipe: EditRecipe | None = None


class TetherSettingsUpdate(BaseModel):
    """Hot-update live auto-grade and auto-advance toggles for an active tether session."""

    auto_grade: bool | None = None
    auto_advance: bool | None = None
    live_preset: str | None = Field(default=None, max_length=64)
    live_recipe: EditRecipe | None = None


class TetherCapture(BaseModel):
    capture_id: str
    filename: str
    source_path: str
    imported_path: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    is_raw: bool
    captured_at: datetime
    auto_graded: bool = False
    grade_preset: str | None = None
    preview_warmed: bool = False


class TetherSession(BaseModel):
    session_id: str
    status: Literal["watching", "stopped", "error"]
    watch_dir: str
    session_dir: str
    recursive: bool = False
    auto_grade: bool = False
    auto_advance: bool = True
    live_preset: str | None = None
    captured_count: int = 0
    failed_count: int = 0
    last_error: str | None = None
    created_at: datetime


class PreviewPrefetchRequest(BaseModel):
    """Low-priority neighbor prefetch request for filmstrip ±1 instant switching."""

    input_path: str = Field(min_length=1, max_length=4096)
    preset: str | None = Field(default=None, max_length=64)
    strength_overrides: dict[str, float | bool | str] | None = None
    adjustments: EditSettings | None = None
    face_edits: list[FaceEdit] | None = Field(default=None, max_length=32)
    warm_stage1: bool = False


class PreviewPrefetchResponse(BaseModel):
    """Outcome of a preemptible neighbor prefetch task."""

    input_path: str
    warmed: bool
    cached: bool = False
    cancelled: bool = False
    faces: int = 0
    duration_ms: float = 0.0


class TetherUpdate(BaseModel):
    event_type: Literal["session", "capture", "error", "stopped"]
    session: TetherSession
    capture: TetherCapture | None = None
    message: str = ""


class ImageFileInfo(BaseModel):
    """Inventory metadata for a discovered image file."""

    filename: str
    path: str
    extension: str
    size_bytes: int
    is_raw: bool
    has_companion_raw: bool = False


class FolderInspection(BaseModel):
    """Read-only folder inventory summary returned by inspect_folder."""

    folder: str
    exists: bool
    total_files: int = 0
    supported_images: int = 0
    raw_count: int = 0
    raster_count: int = 0
    images: list[ImageFileInfo] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FaceDetectionSummary(BaseModel):
    """Structured face/region analysis returned by a compute provider."""

    faces_detected: int = 0
    subject_regions: list[dict[str, int]] = Field(default_factory=list)
    provider: str = "local"
    notes: str = ""
    landmark_points: list[list[list[float]]] = Field(default_factory=list, exclude=True)
    bodies_detected: int = 0
    body_face_indices: list[int | None] = Field(default_factory=list)
    body_landmark_points: list[list[list[float]]] = Field(default_factory=list, exclude=True)


class ImageTaskResult(BaseModel):
    """Per-image execution outcome within a batch or single-image job."""

    source_path: str
    status: Literal["pending", "running", "succeeded", "failed"] = "pending"
    planned_output_stem: str | None = None
    output_export_path: str | None = None
    output_psd_path: str | None = None
    output_proof_path: str | None = None
    output_detail_proof_path: str | None = None
    output_before_after_path: str | None = None
    intermediate_tiff_path: str | None = None
    compute_provider: str | None = None
    color_match_method: str | None = None
    layers: list[LayerPlan] = Field(default_factory=list)
    face_summary: FaceDetectionSummary | None = None
    warnings: list[str] = Field(default_factory=list)
    duration_ms: float | None = None
    error: str | None = None


class BatchJobStatus(BaseModel):
    """Live state snapshot for an asynchronous batch or single-image job."""

    job_id: str
    kind: Literal["batch", "single", "selection"] = "batch"
    status: Literal[
        "queued",
        "running",
        "completed",
        "partial_failed",
        "failed",
        "cancelled",
    ] = "queued"
    preset: str
    compute_mode: ComputeMode
    color_match: ColorMatchSettings | None = None
    input_target: str
    output_dir: str
    total_images: int = 0
    completed_images: int = 0
    succeeded_images: int = 0
    failed_images: int = 0
    current_file: str | None = None
    results: list[ImageTaskResult] = Field(default_factory=list)
    error: str | None = None
    delivery_manifest_path: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentEditContext(BaseModel):
    """Trusted desktop selection forwarded locally to prepare_edit."""

    input_path: str
    recipe: ExportRecipe = Field(default_factory=ExportRecipe)


class AgentEvent(BaseModel):
    """Streaming event emitted by the native in-app AI agent."""

    event_type: Literal["assistant_delta", "tool_call", "tool_result", "done", "error"]
    content: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: Any | None = None
    session_id: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
