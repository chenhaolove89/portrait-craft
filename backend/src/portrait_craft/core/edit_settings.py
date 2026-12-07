"""Editable, non-destructive photo adjustments shared by preview and export."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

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


class FacialDetailModule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    strength: Unit = 0.15


class FacialDetailSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flyaway_removal: FacialDetailModule = Field(default_factory=FacialDetailModule)
    teeth_whitening: FacialDetailModule = Field(default_factory=FacialDetailModule)
    catchlight: FacialDetailModule = Field(default_factory=FacialDetailModule)


class Framing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rotation: Literal[0, 90, 180, 270] = 0
    flip_horizontal: bool = False
    aspect_ratio: Literal["original", "1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "16:9"] = "original"


class EditSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    color: ColorAdjustments = Field(default_factory=ColorAdjustments)
    subject: ColorAdjustments = Field(default_factory=ColorAdjustments)
    background: ColorAdjustments = Field(default_factory=ColorAdjustments)
    detail: DetailAdjustments = Field(default_factory=DetailAdjustments)
    facial_details: FacialDetailSettings = Field(default_factory=FacialDetailSettings)
    framing: Framing = Field(default_factory=Framing)
