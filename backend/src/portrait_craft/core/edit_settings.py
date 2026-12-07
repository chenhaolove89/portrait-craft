"""Editable, non-destructive photo adjustments shared by preview and export."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Signed = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Hue = Literal["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"]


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
    curve: tuple[Unit, Unit, Unit, Unit, Unit] = (0, 0.25, 0.5, 0.75, 1)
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

    @model_validator(mode="after")
    def clone_has_source(self) -> RepairStroke:
        if self.kind == "clone" and self.source is None:
            raise ValueError("A clone stroke needs a source point.")
        return self


PortraitMask = Literal["skin", "hairline"]


class MaskCorrections(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skin: list[BrushStroke] = Field(default_factory=list, max_length=64)
    hairline: list[BrushStroke] = Field(default_factory=list, max_length=64)


class LocalAdjustment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(default="Local adjustment", min_length=1, max_length=80)
    visible: bool = True
    opacity: Unit = 1
    adjustments: LocalToneAdjustments = Field(default_factory=LocalToneAdjustments)
    strokes: list[BrushStroke] = Field(default_factory=list, max_length=64)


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
    aspect_ratio: Literal["original", "1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "16:9"] = "original"


class LutSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    strength: Unit = 1


class EditSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    color: ColorAdjustments = Field(default_factory=ColorAdjustments)
    subject: ColorAdjustments = Field(default_factory=ColorAdjustments)
    background: ColorAdjustments = Field(default_factory=ColorAdjustments)
    background_blur: Unit = 0
    clothing: ColorAdjustments = Field(default_factory=ColorAdjustments)
    lut: LutSettings | None = None
    detail: DetailAdjustments = Field(default_factory=DetailAdjustments)
    facial_details: FacialDetailSettings = Field(default_factory=FacialDetailSettings)
    framing: Framing = Field(default_factory=Framing)
    local_adjustments: list[LocalAdjustment] = Field(default_factory=list, max_length=8)
    repairs: list[RepairStroke] = Field(default_factory=list, max_length=64)
    mask_corrections: MaskCorrections = Field(default_factory=MaskCorrections)

    @model_validator(mode="after")
    def unique_local_adjustment_ids(self) -> EditSettings:
        identifiers = [layer.id for layer in self.local_adjustments]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Each local adjustment must have a unique id.")
        return self
