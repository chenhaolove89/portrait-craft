"""Editable, non-destructive photo adjustments shared by preview and export."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Preview and full-size interactive analysis must agree on the reference grid.
PREVIEW_MAX_EDGE = 1440

Signed = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
PercentSigned = Annotated[float, Field(ge=-100, le=100, allow_inf_nan=False)]
PercentUnit = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
Hue = Literal["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"]
AspectRatio = Literal["free", "original", "1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "16:9"]
ToneCurvePoints = tuple[Unit, Unit, Unit, Unit, Unit]


class HueBand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hue: float = Field(0, ge=-45, le=45, allow_inf_nan=False)
    saturation: Signed = 0
    lightness: Signed = 0
    saturation_limit: Unit = 1


class ColorAdjustments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exposure: float = Field(0, ge=-4, le=4, allow_inf_nan=False)
    contrast: Signed = 0
    highlights: Signed = 0
    shadows: Signed = 0
    whites: Signed = 0
    blacks: Signed = 0
    temperature: Signed = 0
    tint: Signed = 0
    vibrance: Signed = 0
    saturation: Signed = 0
    black_point: Annotated[float, Field(ge=0, le=0.45, allow_inf_nan=False)] = 0
    white_point: Annotated[float, Field(ge=0.55, le=1, allow_inf_nan=False)] = 1
    gamma: Annotated[float, Field(ge=0.5, le=2, allow_inf_nan=False)] = 1
    curve: ToneCurvePoints = (0, 0.25, 0.5, 0.75, 1)
    curve_red: ToneCurvePoints = (0, 0.25, 0.5, 0.75, 1)
    curve_green: ToneCurvePoints = (0, 0.25, 0.5, 0.75, 1)
    curve_blue: ToneCurvePoints = (0, 0.25, 0.5, 0.75, 1)
    hsl: dict[Hue, HueBand] = Field(default_factory=dict)


class ColorWheelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hue: float = Field(0.0, ge=0.0, le=360.0, allow_inf_nan=False)
    saturation: PercentUnit = 0.0
    luminance: PercentSigned = 0.0


class ColorGradingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shadows: ColorWheelSettings = Field(default_factory=ColorWheelSettings)
    midtones: ColorWheelSettings = Field(default_factory=ColorWheelSettings)
    highlights: ColorWheelSettings = Field(default_factory=ColorWheelSettings)
    blending: PercentUnit = 50.0
    balance: PercentSigned = 0.0


class CameraCalibrationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shadow_tint: PercentSigned = 0.0
    red_hue: PercentSigned = 0.0
    red_saturation: PercentSigned = 0.0
    green_hue: PercentSigned = 0.0
    green_saturation: PercentSigned = 0.0
    blue_hue: PercentSigned = 0.0
    blue_saturation: PercentSigned = 0.0


class DefringeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purple_amount: PercentUnit = 0.0
    purple_hue_low: float = Field(265.0, ge=0.0, le=360.0, allow_inf_nan=False)
    purple_hue_high: float = Field(335.0, ge=0.0, le=360.0, allow_inf_nan=False)
    green_amount: PercentUnit = 0.0
    green_hue_low: float = Field(85.0, ge=0.0, le=360.0, allow_inf_nan=False)
    green_hue_high: float = Field(165.0, ge=0.0, le=360.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_hue_bounds(self) -> DefringeSettings:
        if self.purple_hue_low > self.purple_hue_high:
            raise ValueError("purple_hue_low must be <= purple_hue_high.")
        if self.green_hue_low > self.green_hue_high:
            raise ValueError("green_hue_low must be <= green_hue_high.")
        return self


class DetailAdjustments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clarity: Signed = 0
    sharpening: Unit = 0
    noise_reduction: Unit = 0
    grain: Unit = 0


class LocalToneAdjustments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exposure: float = Field(0, ge=-4, le=4, allow_inf_nan=False)
    contrast: Signed = 0
    highlights: Signed = 0
    shadows: Signed = 0
    whites: Signed = 0
    blacks: Signed = 0
    temperature: Signed = 0
    tint: Signed = 0
    saturation: Signed = 0
    hue_shift: Annotated[float, Field(ge=-180.0, le=180.0, allow_inf_nan=False)] = 0.0
    clarity: Signed = 0
    sharpness: Unit = 0
    dehaze: Signed = 0


class BrushPath(BaseModel):
    model_config = ConfigDict(extra="forbid")

    size: float = Field(0.08, ge=0.002, le=0.5, allow_inf_nan=False)
    feather: Unit = 0.5
    flow: float = Field(0.7, gt=0, le=1, allow_inf_nan=False)
    points: list[tuple[Unit, Unit]] = Field(min_length=1, max_length=1024)
    pressures: list[Unit] | None = Field(default=None, min_length=1, max_length=1024)

    @model_validator(mode="after")
    def validate_pressures_length(self) -> BrushPath:
        if self.pressures is not None and len(self.pressures) != len(self.points):
            raise ValueError("pressures must have the same length as points.")
        return self


class BrushStroke(BrushPath):
    mode: Literal["paint", "erase"] = "paint"


class RepairStroke(BrushPath):
    kind: Literal["heal", "clone"]
    source: tuple[Unit, Unit] | None = None
    engine: Literal["auto", "ai", "cv"] = "auto"

    @model_validator(mode="after")
    def clone_has_source(self) -> RepairStroke:
        if self.kind == "clone" and self.source is None:
            raise ValueError("A clone stroke needs a source point.")
        return self


PortraitMask = Literal["skin", "hairline", "protect"]


class MaskCorrections(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skin: list[BrushStroke] = Field(default_factory=list, max_length=64)
    hairline: list[BrushStroke] = Field(default_factory=list, max_length=64)
    protect: list[BrushStroke] = Field(default_factory=list, max_length=64)


class LinearGradientMask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: tuple[Unit, Unit] = (0.5, 0.15)
    end: tuple[Unit, Unit] = (0.5, 0.65)


class RadialGradientMask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    center: tuple[Unit, Unit] = (0.5, 0.45)
    radii: tuple[
        Annotated[float, Field(ge=0.01, le=2.0, allow_inf_nan=False)],
        Annotated[float, Field(ge=0.01, le=2.0, allow_inf_nan=False)],
    ] = (0.28, 0.35)
    angle: float = Field(0.0, ge=-180.0, le=180.0, allow_inf_nan=False)
    feather: Unit = 0.5


class RangeMaskSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["none", "luminance", "color"] = "none"
    min_luma: PercentUnit = 0.0
    max_luma: PercentUnit = 100.0
    target_rgb: tuple[Unit, Unit, Unit] = (0.5, 0.5, 0.5)
    tolerance: PercentUnit = 35.0
    smoothness: PercentUnit = 25.0

    @model_validator(mode="after")
    def validate_luma_range(self) -> RangeMaskSettings:
        if self.min_luma > self.max_luma:
            raise ValueError("Range mask min_luma must be <= max_luma.")
        return self


class InteractiveMaskPrompt(BaseModel):
    """Normalized [0, 1] source-space point & box prompts for SAM 2.1 interactive local masking."""

    model_config = ConfigDict(extra="forbid")

    points: list[tuple[Unit, Unit]] = Field(default_factory=list, max_length=64)
    labels: list[Literal[0, 1]] = Field(default_factory=list, max_length=64)
    box: list[Unit] | None = Field(default=None, min_length=4, max_length=4)

    @model_validator(mode="after")
    def validate_prompts(self) -> InteractiveMaskPrompt:
        if len(self.points) != len(self.labels):
            raise ValueError("interactive_prompt points and labels must have the same length.")
        if self.box is not None:
            x0, y0, x1, y1 = self.box
            # Subtracting normalized coordinates can move an exact 0.5% box
            # just below the threshold (e.g. 0.105 - 0.1).
            if min(x1 - x0, y1 - y0) < 0.005 - 1e-12:
                raise ValueError("interactive_prompt box must have width and height >= 0.005.")
        return self


SemanticLocalMaskType = Literal[
    "face_skin",
    "body_skin",
    "hair",
    "lips",
    "eyes",
    "eyebrows",
    "clothing",
    "sky",
]
LocalMaskType = Literal[
    "brush",
    "linear_gradient",
    "radial_gradient",
    "interactive_ai",
    "subject",
    "background",
    "face_skin",
    "body_skin",
    "hair",
    "lips",
    "eyes",
    "eyebrows",
    "clothing",
    "sky",
]
LocalMaskBoolOp = Literal["add", "subtract", "intersect"]


class LocalMaskModifier(BaseModel):
    """Composable boolean modifier (gradient, interactive AI, or semantic mask) combined with the base mask."""

    model_config = ConfigDict(extra="forbid")

    op: LocalMaskBoolOp = "subtract"
    kind: Literal[
        "linear_gradient",
        "radial_gradient",
        "interactive_ai",
        "subject",
        "background",
        "face_skin",
        "body_skin",
        "hair",
        "lips",
        "eyes",
        "eyebrows",
        "clothing",
        "sky",
    ] = "linear_gradient"
    invert: bool = False
    feather: Unit = 0.0
    linear_gradient: LinearGradientMask | None = None
    radial_gradient: RadialGradientMask | None = None
    interactive_prompt: InteractiveMaskPrompt | None = None


class LocalAdjustment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(default="Local adjustment", min_length=1, max_length=80)
    visible: bool = True
    opacity: Unit = 1
    mask_type: LocalMaskType = "brush"
    feather: Unit = 0.0
    invert: bool = False
    adjustments: LocalToneAdjustments = Field(default_factory=LocalToneAdjustments)
    strokes: list[BrushStroke] = Field(default_factory=list, max_length=64)
    linear_gradient: LinearGradientMask | None = None
    radial_gradient: RadialGradientMask | None = None
    interactive_prompt: InteractiveMaskPrompt | None = None
    modifiers: list[LocalMaskModifier] = Field(default_factory=list, max_length=8)
    range_mask: RangeMaskSettings = Field(default_factory=RangeMaskSettings)


class ManualLiquifyStroke(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["push", "reconstruct"] = "push"
    radius: float = Field(0.06, ge=0.004, le=0.35, allow_inf_nan=False)
    strength: float = Field(0.45, gt=0.0, le=1.0, allow_inf_nan=False)
    points: list[tuple[Unit, Unit]] = Field(min_length=1, max_length=256)


class DodgeBurnStroke(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["dodge", "burn"] = "dodge"
    radius: float = Field(0.04, ge=0.002, le=0.35, allow_inf_nan=False)
    feather: Unit = 0.65
    flow: float = Field(0.35, gt=0.0, le=1.0, allow_inf_nan=False)
    range: Literal["midtones", "shadows", "highlights"] = "midtones"
    points: list[tuple[Unit, Unit]] = Field(min_length=1, max_length=256)
    pressures: list[Unit] | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def validate_pressures_length(self) -> DodgeBurnStroke:
        if self.pressures is not None and len(self.pressures) != len(self.points):
            raise ValueError("pressures must have the same length as points.")
        return self


FreqSepMethod = Literal["median_bilateral", "gaussian"]
FreqSepLowMode = Literal["mixer_smooth", "low_sample_paint"]
FreqSepHighMode = Literal["high_clone", "high_heal"]
FreqSepSoloView = Literal["composite", "low", "high"]


class FreqSepLowStroke(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: FreqSepLowMode = "mixer_smooth"
    radius: float = Field(0.045, ge=0.002, le=0.35, allow_inf_nan=False)
    feather: Unit = 0.72
    flow: float = Field(0.45, gt=0.0, le=1.0, allow_inf_nan=False)
    sample_point: tuple[Unit, Unit] | None = None
    points: list[tuple[Unit, Unit]] = Field(min_length=1, max_length=256)
    pressures: list[Unit] | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def validate_pressures_length(self) -> FreqSepLowStroke:
        if self.pressures is not None and len(self.pressures) != len(self.points):
            raise ValueError("pressures must have the same length as points.")
        return self


class FreqSepHighStroke(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: FreqSepHighMode = "high_heal"
    radius: float = Field(0.018, ge=0.002, le=0.25, allow_inf_nan=False)
    feather: Unit = 0.45
    flow: float = Field(0.85, gt=0.0, le=1.0, allow_inf_nan=False)
    source: tuple[Unit, Unit] | None = None
    points: list[tuple[Unit, Unit]] = Field(min_length=1, max_length=256)
    pressures: list[Unit] | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def high_clone_has_source(self) -> FreqSepHighStroke:
        if self.mode == "high_clone" and self.source is None:
            raise ValueError("A high-frequency clone stroke needs a source point.")
        if self.pressures is not None and len(self.pressures) != len(self.points):
            raise ValueError("pressures must have the same length as points.")
        return self


class FrequencySeparationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: FreqSepMethod = "median_bilateral"
    split_radius: float = Field(0.008, ge=0.002, le=0.025, allow_inf_nan=False)
    radius_px: float | None = Field(default=None, ge=2.0, le=24.0, allow_inf_nan=False)
    low_strokes: list[FreqSepLowStroke] = Field(default_factory=list, max_length=128)
    high_strokes: list[FreqSepHighStroke] = Field(default_factory=list, max_length=128)


CatchlightStyle = Literal["natural", "crescent", "octabox", "ring", "window", "dual_dot"]


class FacialDetailModule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    strength: Unit = 0.15


class FacialDetailSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flyaway_removal: FacialDetailModule = Field(default_factory=FacialDetailModule)
    outer_flyaway_removal: FacialDetailModule = Field(default_factory=FacialDetailModule)
    teeth_whitening: FacialDetailModule = Field(
        default_factory=lambda: FacialDetailModule(strength=0.16),
    )
    catchlight: FacialDetailModule = Field(
        default_factory=lambda: FacialDetailModule(strength=0.12),
    )
    catchlight_style: CatchlightStyle = "natural"


class Framing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rotation: Literal[0, 90, 180, 270] = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    straighten_angle: float = Field(0.0, ge=-45.0, le=45.0, allow_inf_nan=False)
    perspective_horizontal: PercentSigned = 0.0
    perspective_vertical: PercentSigned = 0.0
    lens_distortion: PercentSigned = 0.0
    aspect_ratio: AspectRatio = "original"
    crop_box: list[Unit] | None = Field(default=None, min_length=4, max_length=4)

    @model_validator(mode="after")
    def validate_crop_box(self) -> Framing:
        if self.crop_box is not None:
            x1, y1, x2, y2 = self.crop_box
            if x2 - x1 < 0.02 or y2 - y1 < 0.02:
                raise ValueError("crop_box must satisfy x2 - x1 >= 0.02 and y2 - y1 >= 0.02.")
        return self


class LutSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    strength: Unit = 1


LightModifier = Literal[
    "softbox",
    "octabox",
    "direct_flash",
    "strip_rim",
    "ring_light",
    "point",
]

RelightPreset = Literal[
    "none",
    "studio_left",
    "studio_right",
    "top_rim",
    "warm_sunset",
    "soft_fill",
    "direct_flash",
    "softbox_key",
    "octabox_beauty",
    "rim_contour",
    "ring_fill",
    "custom",
]
RestoreMode = Literal["off", "denoise", "deblur"]


class VirtualLightSource(BaseModel):
    """Interactive 3D studio / flash light source (Key Light or Rim/Fill Light)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    modifier: LightModifier = "softbox"
    x: Annotated[float, Field(ge=-0.25, le=1.25, allow_inf_nan=False)] = 0.22
    y: Annotated[float, Field(ge=-0.25, le=1.25, allow_inf_nan=False)] = 0.28
    z: Annotated[float, Field(ge=0.05, le=1.5, allow_inf_nan=False)] = 0.62
    intensity: PercentUnit = 55.0
    cone_angle: Annotated[float, Field(ge=15.0, le=120.0, allow_inf_nan=False)] = 65.0
    falloff: PercentUnit = 45.0
    softness: PercentUnit = 55.0
    specular: PercentUnit = 28.0
    warmth: PercentSigned = 0.0
    tint: PercentSigned = 0.0
    color_hex: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")


class RelightSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: RelightPreset = "none"
    strength: PercentUnit = 0.0
    warmth: PercentSigned = 0.0
    shadow_lift: PercentUnit = 0.0
    preserve_background: PercentUnit = 85.0
    ambient_dim: PercentUnit = 0.0
    shadow_contrast: PercentUnit = 35.0
    key_light: VirtualLightSource | None = None
    rim_light: VirtualLightSource | None = None

    @model_validator(mode="after")
    def default_custom_strength(self) -> RelightSettings:
        has_active_light = (
            self.key_light is not None and self.key_light.enabled and self.key_light.intensity > 0
        ) or (
            self.rim_light is not None and self.rim_light.enabled and self.rim_light.intensity > 0
        )
        if self.preset == "custom" and "strength" not in self.model_fields_set and has_active_light:
            self.strength = 100.0
        return self


BackdropReplaceMode = Literal["none", "solid", "studio_gradient"]


class BackdropSettings(BaseModel):
    """Studio backdrop cleanup, edge extension & decontaminated solid/gradient background replacement."""

    model_config = ConfigDict(extra="forbid")

    cleanup_strength: Unit = 0.0
    edge_extend: Unit = 0.0
    replace_mode: BackdropReplaceMode = "none"
    replace_color: str = Field(default="#E6E9EE", pattern=r"^#[0-9A-Fa-f]{6}$")
    gradient_edge_darken: Unit = 0.25
    decontaminate_edges: Unit = 0.65
    edge_match_strength: Unit = 0.30


class RestoreSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: RestoreMode = "off"
    strength: PercentUnit = 0.0
    detail_preserve: PercentUnit = 35.0
    face_restore_enabled: bool = False
    face_restore_fidelity: Annotated[float, Field(ge=0.65, le=0.95, allow_inf_nan=False)] = 0.80
    face_restore_strength: PercentUnit = 65.0


class AutoColorMix(BaseModel):
    """Frozen scene recommendation, independent of the manual tone controls."""

    model_config = ConfigDict(extra="forbid")
    strength: PercentUnit
    exposure: float = Field(0, ge=-4, le=4, allow_inf_nan=False)
    contrast: Signed = 0
    highlights: Signed = 0
    shadows: Signed = 0
    whites: Signed = 0
    blacks: Signed = 0
    temperature: Signed = 0
    tint: Signed = 0


class EditSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    color: ColorAdjustments = Field(default_factory=ColorAdjustments)
    color_grading: ColorGradingSettings = Field(default_factory=ColorGradingSettings)
    camera_calibration: CameraCalibrationSettings = Field(default_factory=CameraCalibrationSettings)
    defringe: DefringeSettings = Field(default_factory=DefringeSettings)
    subject: ColorAdjustments = Field(default_factory=ColorAdjustments)
    background: ColorAdjustments = Field(default_factory=ColorAdjustments)
    backdrop: BackdropSettings = Field(default_factory=BackdropSettings)
    background_blur: Unit = 0
    background_blur_mode: Literal["gaussian_2d", "depth_3d"] = "depth_3d"
    depth_focal_plane: Unit = 0.78
    depth_auto_focus: bool = True
    depth_aperture: Unit = 0.65
    clothing: ColorAdjustments = Field(default_factory=ColorAdjustments)
    lut: LutSettings | None = None
    detail: DetailAdjustments = Field(default_factory=DetailAdjustments)
    relight: RelightSettings = Field(default_factory=RelightSettings)
    restore: RestoreSettings = Field(default_factory=RestoreSettings)
    dehaze: PercentSigned = 0.0
    vignette_amount: PercentSigned = 0.0
    vignette_midpoint: PercentUnit = 50.0
    vignette_feather: PercentUnit = 50.0
    facial_details: FacialDetailSettings = Field(default_factory=FacialDetailSettings)
    framing: Framing = Field(default_factory=Framing)
    local_adjustments: list[LocalAdjustment] = Field(default_factory=list, max_length=8)
    ai_skin: PercentUnit | None = None
    ai_color: AutoColorMix | None = None
    cleanup_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    repairs: list[RepairStroke] = Field(default_factory=list, max_length=64)
    mask_corrections: MaskCorrections = Field(default_factory=MaskCorrections)
    dodge_burn_strokes: list[DodgeBurnStroke] = Field(default_factory=list, max_length=128)
    frequency_separation: FrequencySeparationSettings = Field(
        default_factory=FrequencySeparationSettings,
    )
    liquify_strokes: list[ManualLiquifyStroke] = Field(default_factory=list, max_length=128)
    liquify_freeze_strokes: list[BrushStroke] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def unique_local_adjustment_ids(self) -> EditSettings:
        identifiers = [layer.id for layer in self.local_adjustments]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Each local adjustment must have a unique id.")
        return self
