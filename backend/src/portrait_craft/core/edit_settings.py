"""Editable, non-destructive photo adjustments shared by preview and export."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
    temperature: Signed = 0
    tint: Signed = 0
    saturation: Signed = 0


class BrushPath(BaseModel):
    model_config = ConfigDict(extra="forbid")

    size: float = Field(0.08, ge=0.002, le=0.5, allow_inf_nan=False)
    feather: Unit = 0.5
    flow: float = Field(0.7, gt=0, le=1, allow_inf_nan=False)
    points: list[tuple[Unit, Unit]] = Field(min_length=1, max_length=1024)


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


class LocalAdjustment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(default="Local adjustment", min_length=1, max_length=80)
    visible: bool = True
    opacity: Unit = 1
    mask_type: Literal["brush", "linear_gradient", "radial_gradient"] = "brush"
    invert: bool = False
    adjustments: LocalToneAdjustments = Field(default_factory=LocalToneAdjustments)
    strokes: list[BrushStroke] = Field(default_factory=list, max_length=64)
    linear_gradient: LinearGradientMask | None = None
    radial_gradient: RadialGradientMask | None = None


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


class Framing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rotation: Literal[0, 90, 180, 270] = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    straighten_angle: float = Field(0.0, ge=-45.0, le=45.0, allow_inf_nan=False)
    perspective_horizontal: PercentSigned = 0.0
    perspective_vertical: PercentSigned = 0.0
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


RelightPreset = Literal[
    "none",
    "studio_left",
    "studio_right",
    "top_rim",
    "warm_sunset",
    "soft_fill",
]
RestoreMode = Literal["off", "denoise", "deblur"]


class RelightSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: RelightPreset = "none"
    strength: PercentUnit = 0.0
    warmth: PercentSigned = 0.0
    shadow_lift: PercentUnit = 0.0
    preserve_background: PercentUnit = 85.0


class RestoreSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: RestoreMode = "off"
    strength: PercentUnit = 0.0
    detail_preserve: PercentUnit = 35.0
    face_restore_enabled: bool = False
    face_restore_fidelity: Annotated[float, Field(ge=0.65, le=0.95, allow_inf_nan=False)] = 0.80
    face_restore_strength: PercentUnit = 65.0


class EditSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    color: ColorAdjustments = Field(default_factory=ColorAdjustments)
    subject: ColorAdjustments = Field(default_factory=ColorAdjustments)
    background: ColorAdjustments = Field(default_factory=ColorAdjustments)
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
    repairs: list[RepairStroke] = Field(default_factory=list, max_length=64)
    mask_corrections: MaskCorrections = Field(default_factory=MaskCorrections)
    dodge_burn_strokes: list[DodgeBurnStroke] = Field(default_factory=list, max_length=128)
    liquify_strokes: list[ManualLiquifyStroke] = Field(default_factory=list, max_length=128)
    liquify_freeze_strokes: list[BrushStroke] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def unique_local_adjustment_ids(self) -> EditSettings:
        identifiers = [layer.id for layer in self.local_adjustments]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Each local adjustment must have a unique id.")
        return self
