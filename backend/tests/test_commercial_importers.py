"""Comprehensive unit, security, and API tests for Phase 2 commercial preset importers."""

from __future__ import annotations

import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.api.app import create_app
from portrait_craft.core.luts import apply_lut_float, parse_cube
from portrait_craft.core.preset_v2 import resolve_preset_v2_to_config
from portrait_craft.importers import (
    ImporterRegistry,
    parse_3dl_text,
    parse_acv_bytes,
    parse_amp_bytes,
    parse_capture_one_bytes,
    parse_cube_as_preset,
    parse_dng_bytes,
    parse_drx_bytes,
    parse_look_bytes,
    parse_lrtemplate_bytes,
    parse_xmp_bytes,
    sniff_format,
)
from portrait_craft.runtime import create_container

# =============================================================================
# Fixture builders (3+ realistic samples per commercial format)
# =============================================================================

XMP_SAMPLES: list[tuple[str, str]] = [
    (
        "lr_editorial_warm.xmp",
        """<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
   xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:PresetType="Normal"
   crs:Exposure2012="+0.45"
   crs:Contrast2012="+18"
   crs:Highlights2012="-32"
   crs:Shadows2012="+24"
   crs:Whites2012="+10"
   crs:Blacks2012="-8"
   crs:Temperature="6400"
   crs:Tint="+6"
   crs:Vibrance="+15"
   crs:Saturation="-6"
   crs:HueAdjustmentOrange="+8"
   crs:SaturationAdjustmentOrange="-10"
   crs:LuminanceAdjustmentOrange="+14"
   crs:HueAdjustmentGreen="-25"
   crs:SaturationAdjustmentGreen="-30"
   crs:ColorGradeShadowHue="210"
   crs:ColorGradeShadowSat="14"
   crs:ColorGradeHighlightHue="42"
   crs:ColorGradeHighlightSat="18"
   crs:ColorGradeBlending="62"
   crs:RedHue="+12"
   crs:BlueSaturation="-15"
   crs:Clarity2012="+12"
   crs:Texture="+10"
   crs:Sharpness="45"
   crs:LuminanceSmoothing="18"
   crs:GrainAmount="15"
   crs:Dehaze="+8"
   crs:PostCropVignetteAmount="-22"
   crs:PostCropVignetteMidpoint="45"
   crs:PostCropVignetteFeather="65">
   <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">暖金棚拍人像</rdf:li></rdf:Alt></crs:Name>
   <crs:Group><rdf:Alt><rdf:li xml:lang="x-default">商业人像集</rdf:li></rdf:Alt></crs:Group>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>""",
    ),
    (
        "lr_airy_curves.xmp",
        """<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">
   <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">日系清透空气感</rdf:li></rdf:Alt></crs:Name>
   <crs:Exposure2012>+0.35</crs:Exposure2012>
   <crs:IncrementalTemperature>-14</crs:IncrementalTemperature>
   <crs:IncrementalTint>+5</crs:IncrementalTint>
   <crs:ParametricShadows>+12</crs:ParametricShadows>
   <crs:ParametricHighlights>-15</crs:ParametricHighlights>
   <crs:ToneCurvePV2012>
    <rdf:Seq>
     <rdf:li>0, 14</rdf:li>
     <rdf:li>64, 72</rdf:li>
     <rdf:li>128, 138</rdf:li>
     <rdf:li>192, 198</rdf:li>
     <rdf:li>255, 248</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012>
   <crs:ToneCurvePV2012Blue>
    <rdf:Seq>
     <rdf:li>0, 18</rdf:li>
     <rdf:li>128, 130</rdf:li>
     <rdf:li>255, 245</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012Blue>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>""",
    ),
    (
        "lr_with_masks_and_split_toning.xmp",
        """<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description
   xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:Contrast2012="-10"
   crs:SplitToningShadowHue="195"
   crs:SplitToningShadowSaturation="22"
   crs:SplitToningHighlightHue="40"
   crs:SplitToningHighlightSaturation="16"
   crs:SplitToningBalance="-12"
   crs:LensProfileEnable="1">
   <crs:MaskGroupBasedCorrections><rdf:Seq><rdf:li>mask1</rdf:li></rdf:Seq></crs:MaskGroupBasedCorrections>
   <crs:Look><rdf:Description crs:Name="Custom Camera Look"/></crs:Look>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>""",
    ),
]

LRTEMPLATE_SAMPLES: list[tuple[str, str]] = [
    (
        "classic_film_portra.lrtemplate",
        """-- Classic Lightroom 6 preset
s = {
    id = "A1B2C3D4-0001",
    internalName = "Kodak Portra 400 Classic",
    title = "柯达暖金胶片",
    type = "Develop",
    value = {
        settings = {
            Exposure2012 = 0.25,
            Contrast2012 = 12,
            Highlights2012 = -28,
            Shadows2012 = 22,
            Temperature = 5900,
            Tint = 4,
            Vibrance = 14,
            Saturation = -5,
            HueAdjustmentOrange = 6,
            LuminanceAdjustmentOrange = 10,
            ToneCurvePV2012 = {
                0, 12,
                64, 68,
                128, 134,
                192, 198,
                255, 246,
            },
            GrainAmount = 20,
            PostCropVignetteAmount = -15,
        },
        uuid = "1111-2222",
    },
    version = 0,
}""",
    ),
    (
        "classic_forest_wedding.lrtemplate",
        """--[[
Multi-line comment in Lightroom template
]]
s = {
    title = "森系婚礼冷绿",
    value = {
        settings = {
            IncrementalTemperature = -8,
            IncrementalTint = 6,
            Highlights2012 = -40,
            Shadows2012 = 30,
            HueAdjustmentGreen = -35,
            SaturationAdjustmentGreen = -42,
            LuminanceAdjustmentGreen = -12,
            SplitToningShadowHue = 175,
            SplitToningShadowSaturation = 14,
            Clarity2012 = -8,
            Texture = 12,
            Dehaze = -6,
        },
    },
}""",
    ),
    (
        "classic_moody_bw.lrtemplate",
        """s = {
    title = "银盐黑白 \\"高反差\\"",
    value = {
        settings = {
            Exposure2012 = -0.15,
            Contrast2012 = 42,
            Blacks2012 = -24,
            Whites2012 = 18,
            Saturation = -100,
            Clarity2012 = 28,
            GrainAmount = 35,
            ToneCurvePV2012Red = { 0, 0, 128, 140, 255, 255 },
            LensProfileEnable = 1,
        },
    },
}""",
    ),
]


def _build_minimal_dng(
    xmp_text: str,
    *,
    endian: str = "<",
    bigtiff: bool = False,
    embed_in_ifd0: bool = True,
) -> bytes:
    """Build a spec-compliant minimal TIFF/DNG header with embedded XMP Tag 700 or raw packet."""
    xmp_bytes = xmp_text.encode("utf-8")
    if not embed_in_ifd0:
        # Non-standard file with raw TIFF header + appended XMP packet (tests fallback scanner)
        return b"II*\x00\x08\x00\x00\x00\x00\x00\x00\x00" + b"\x00" * 64 + xmp_bytes

    byte_order = b"II" if endian == "<" else b"MM"
    if not bigtiff:
        # Header (8 bytes) + IFD0 (2 + 12 + 4 = 18 bytes) => XMP starts at offset 26
        xmp_offset = 26
        header = byte_order + struct.pack(f"{endian}HI", 42, 8)
        ifd0 = struct.pack(f"{endian}H", 1)
        entry = struct.pack(f"{endian}HHII", 700, 1, len(xmp_bytes), xmp_offset)
        next_ifd = struct.pack(f"{endian}I", 0)
        return header + ifd0 + entry + next_ifd + xmp_bytes

    # BigTIFF: Header (16 bytes) + IFD0 (8 + 20 + 8 = 36 bytes) => XMP starts at offset 52
    xmp_offset = 52
    header = byte_order + struct.pack(f"{endian}HHHQ", 43, 8, 0, 16)
    ifd0 = struct.pack(f"{endian}Q", 1)
    entry = struct.pack(f"{endian}HHQQ", 700, 1, len(xmp_bytes), xmp_offset)
    next_ifd = struct.pack(f"{endian}Q", 0)
    return header + ifd0 + entry + next_ifd + xmp_bytes


def _build_acv(curves: list[list[tuple[int, int]]], *, version: int = 4) -> bytes:
    """Build Adobe Photoshop `.acv` binary payload (`(in_x, out_y)` serialized as `(out_y, in_x)`)."""
    buf = bytearray(struct.pack(">HH", version, len(curves)))
    for curve in curves:
        buf.extend(struct.pack(">H", len(curve)))
        for in_x, out_y in curve:
            buf.extend(struct.pack(">HH", out_y, in_x))
    return bytes(buf)


def _build_amp_channels(channels: list[bytes]) -> bytes:
    return b"".join(channels)


def _build_identity_cube_rows(size: int) -> list[tuple[float, float, float]]:
    rows: list[tuple[float, float, float]] = []
    for b in range(size):
        for g in range(size):
            for r in range(size):
                rows.append((r / (size - 1), g / (size - 1), b / (size - 1)))
    return rows


def _build_3dl_text(
    size: int,
    *,
    max_int: int = 1023,
    shaper: list[int] | None = None,
    swap_rg: bool = False,
    title: str | None = None,
) -> str:
    """Build Autodesk `.3dl` (Blue-fastest: r outer, g middle, b inner)."""
    lines: list[str] = []
    if title:
        lines.append(f"# Title: {title}")
    if shaper is not None:
        lines.append(" ".join(str(v) for v in shaper))
    for r in range(size):
        for g in range(size):
            for b in range(size):
                rn = r / (size - 1)
                gn = g / (size - 1)
                bn = b / (size - 1)
                out_r, out_g, out_b = (gn, rn, bn) if swap_rg else (rn, gn, bn)
                lines.append(
                    f"{round(out_r * max_int)} {round(out_g * max_int)} {round(out_b * max_int)}"
                )
    return "\n".join(lines) + "\n"


def _build_look_xml(
    size: int,
    *,
    hex_mode: bool = True,
    title: str = "SpeedGrade Teal Orange",
    scale_r: float = 1.0,
    scale_b: float = 1.0,
    input_range: str | None = None,
) -> str:
    rows = _build_identity_cube_rows(size)
    floats: list[float] = []
    for r, g, b in rows:
        floats.extend([min(1.0, r * scale_r), g, min(1.0, b * scale_b)])
    if hex_mode:
        arr = np.asarray(floats, dtype="<f4")
        data_text = arr.tobytes().hex()
    else:
        data_text = " ".join(f"{v:.6f}" for v in floats)
    range_xml = f"<inputRange>{input_range}</inputRange>" if input_range else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<look>
  <title>{title}</title>
  <LUT>
    <size>{size}</size>
    {range_xml}
    <data>{data_text}</data>
  </LUT>
</look>"""


CAPTURE_ONE_SAMPLES: list[tuple[str, str]] = [
    (
        "c1_studio_editorial.costyle",
        """<?xml version="1.0" encoding="utf-8"?>
<SL Engine="1400" Name="影棚高定胶片">
  <E K="Exposure" V="0.35" />
  <E K="Contrast" V="15" />
  <E K="Saturation" V="-8" />
  <E K="WhiteBalanceTemperature" V="6100" />
  <E K="WhiteBalanceTint" V="5" />
  <E K="HighlightRecovery" V="40" />
  <E K="ShadowRecovery" V="25" />
  <E K="Clarity" V="18" />
  <E K="Vignetting" V="-2" />
  <E K="GradationCurve" V="0,0.04;0.25,0.23;0.5,0.54;0.75,0.78;1,0.97" />
  <E K="ColorEditorOrangeSaturation" V="-12" />
  <E K="ColorEditorOrangeLightness" V="14" />
  <E K="ColorEditorGreenHue" V="-15" />
</SL>""",
    ),
    (
        "c1_creamy_warm.costyle",
        """<?xml version="1.0" encoding="utf-8"?>
<SL Engine="1500" Name="奶油暖阳法式">
  <E K="Exposure" V="0.20" />
  <E K="Brightness" V="14" />
  <E K="Structure" V="-16" />
  <E K="WhiteBalanceTemperatureDelta" V="450" />
  <E K="HDRWhite" V="12" />
  <E K="HDRBlack" V="-10" />
  <E K="ColorBalanceShadow" V="215,16,-4" />
  <E K="ColorBalanceHighlight" V="38,22,6" />
  <E K="FilmGrainImpact" V="18" />
  <E K="DehazeAmount" V="-10" />
</SL>""",
    ),
    (
        "c1_with_icc_and_layers.copreset",
        """<?xml version="1.0" encoding="utf-8"?>
<SL Engine="1600" Name="人像商业精修底色">
  <E K="Exposure" V="-0.15" />
  <E K="Contrast" V="20" />
  <E K="SharpeningAmount" V="120" />
  <E K="NoiseReductionLuminance" V="25" />
  <E K="ICCProfile" V="SonyA7RM5-Portrait.icm" />
  <E K="FilmCurve" V="Linear Response" />
  <E K="Layers" V="2" />
</SL>""",
    ),
]

DRX_SAMPLES: list[tuple[str, str]] = [
    (
        "resolve_teal_orange.drx",
        """<?xml version="1.0" encoding="UTF-8"?>
<DRX StillName="电影青橙主调">
  <Grade>
    <Corrector>
      <Lift>-0.06 0.02 0.08 0.0</Lift>
      <Gamma>0.02 0.01 -0.02 0.0</Gamma>
      <Gain>1.12 1.03 0.90 1.0</Gain>
      <Contrast>1.18</Contrast>
      <Saturation>58.0</Saturation>
    </Corrector>
  </Grade>
</DRX>""",
    ),
    (
        "resolve_cool_editorial.drx",
        """<?xml version="1.0" encoding="UTF-8"?>
<DRX Name="冷峻杂志感">
  <Node Contrast="1.25" Pivot="0.38" Saturation="38" ColorTemp="-320" Tint="6" MidtoneDetail="18" />
</DRX>""",
    ),
    (
        "resolve_complex_ofx.drx",
        """<?xml version="1.0" encoding="UTF-8"?>
<DRX Name="含胶片OFX复杂节点">
  <Grade>
    <Corrector Lift="0.02 0.01 -0.01 0.0" Contrast="1.10" Saturation="44" />
    <Corrector>
      <OFXPlugin Name="FilmLookCreator" />
      <PowerWindow Enabled="true" />
      <Qualifier Enabled="true" />
    </Corrector>
  </Grade>
</DRX>""",
    ),
]


# =============================================================================
# 1. Lightroom: .xmp, .lrtemplate, .dng (3+ samples each)
# =============================================================================


@pytest.mark.parametrize("filename, content", XMP_SAMPLES)
def test_xmp_three_samples_produce_pure_scene_whitebox(filename: str, content: str) -> None:
    cand = parse_xmp_bytes(content, filename=filename)
    assert cand.detected_format == "lightroom_xmp"
    assert cand.request.kind == "scene"
    assert cand.request.origin.source == "lightroom_xmp"
    assert cand.request.payload.strengths == {}
    assert all(scope.startswith("scene.") for scope in cand.request.scopes)
    assert any(d.status in {"mapped", "approximate"} for d in cand.diagnostics)


def test_xmp_field_values_and_skipped_diagnostics() -> None:
    cand1 = parse_xmp_bytes(XMP_SAMPLES[0][1], filename=XMP_SAMPLES[0][0])
    assert cand1.request.name == "暖金棚拍人像"
    assert cand1.request.category == "商业人像集"
    color = cand1.request.payload.adjustments["color"]
    assert color["exposure"] == pytest.approx(0.45)
    assert color["highlights"] == pytest.approx(-0.32)
    assert color["hsl"]["orange"]["lightness"] == pytest.approx(0.14)
    assert cand1.request.payload.adjustments["color_grading"]["shadows"]["hue"] == 210.0
    assert cand1.request.payload.adjustments["camera_calibration"]["red_hue"] == 12.0
    assert cand1.request.payload.adjustments["vignette_amount"] == -22.0

    cand3 = parse_xmp_bytes(XMP_SAMPLES[2][1], filename=XMP_SAMPLES[2][0])
    skipped = {d.source_key for d in cand3.diagnostics if d.status == "skipped"}
    assert "MaskGroupBasedCorrections" in skipped
    assert "Look" in skipped


@pytest.mark.parametrize("filename, content", LRTEMPLATE_SAMPLES)
def test_lrtemplate_three_samples_parse_safely_without_eval(filename: str, content: str) -> None:
    cand = parse_lrtemplate_bytes(content, filename=filename)
    assert cand.detected_format == "lightroom_lrtemplate"
    assert cand.request.kind == "scene"
    assert cand.request.origin.source == "lightroom_lrtemplate"
    assert cand.request.payload.strengths == {}
    assert all(scope.startswith("scene.") for scope in cand.request.scopes)


def test_lrtemplate_flat_curve_and_escaped_quotes() -> None:
    cand1 = parse_lrtemplate_bytes(LRTEMPLATE_SAMPLES[0][1], filename=LRTEMPLATE_SAMPLES[0][0])
    assert cand1.request.name == "柯达暖金胶片"
    curve = cand1.request.payload.adjustments["color"]["curve"]
    assert len(curve) == 5
    assert curve[0] == pytest.approx(12 / 255, abs=1e-3)
    assert curve[4] == pytest.approx(246 / 255, abs=1e-3)

    cand3 = parse_lrtemplate_bytes(LRTEMPLATE_SAMPLES[2][1], filename=LRTEMPLATE_SAMPLES[2][0])
    assert cand3.request.name == '银盐黑白 "高反差"'
    assert cand3.request.payload.adjustments["color"]["saturation"] == -1.0


@pytest.mark.parametrize(
    "label, endian, bigtiff, embed_ifd0, xmp_idx",
    [
        ("mobile_le.dng", "<", False, True, 0),
        ("mobile_be.dng", ">", False, True, 1),
        ("mobile_bigtiff.dng", "<", True, True, 2),
        ("mobile_packet_fallback.dng", "<", False, False, 0),
    ],
)
def test_dng_extracts_embedded_xmp_in_all_tiff_variants(
    label: str, endian: str, bigtiff: bool, embed_ifd0: bool, xmp_idx: int
) -> None:
    dng_bytes = _build_minimal_dng(
        XMP_SAMPLES[xmp_idx][1],
        endian=endian,
        bigtiff=bigtiff,
        embed_in_ifd0=embed_ifd0,
    )
    assert sniff_format(label, dng_bytes) == "lightroom_dng"
    cand = parse_dng_bytes(dng_bytes, filename=label)
    assert cand.detected_format == "lightroom_dng"
    assert cand.request.origin.source == "lightroom_dng"
    assert cand.request.kind == "scene"
    assert cand.request.payload.strengths == {}


# =============================================================================
# 2. Photoshop: .acv and .amp (3+ samples each)
# =============================================================================


def test_photoshop_acv_three_samples_and_xy_orientation() -> None:
    # Sample 1: v4 4-channel S-curve + warm red boost + cool blue lift in shadows
    acv1 = _build_acv(
        [
            [(0, 12), (64, 52), (128, 136), (192, 206), (255, 248)],
            [(0, 0), (128, 144), (255, 255)],
            [(0, 0), (255, 255)],  # identity -> omitted
            [(0, 18), (128, 120), (255, 240)],
        ],
        version=4,
    )
    cand1 = parse_acv_bytes(acv1, filename="ps_film_fade.acv")
    color1 = cand1.request.payload.adjustments["color"]
    assert cand1.request.origin.source == "photoshop_acv"
    assert color1["curve"][0] == pytest.approx(12 / 255, abs=1e-3)
    assert color1["curve"][2] == pytest.approx(136 / 255, abs=1e-2)
    assert color1["curve_red"][2] == pytest.approx(144 / 255, abs=1e-2)
    assert "curve_green" not in color1
    assert color1["curve_blue"][0] == pytest.approx(18 / 255, abs=1e-3)

    # Sample 2: dense 8-point PCHIP fade curve (marked approximate due to >5 points)
    acv2 = _build_acv(
        [
            [(0, 15), (32, 34), (64, 58), (96, 94), (128, 134), (160, 170), (192, 202), (255, 245)],
            [(0, 0), (255, 255)],
            [(0, 0), (255, 255)],
            [(0, 0), (255, 255)],
        ],
        version=4,
    )
    cand2 = parse_acv_bytes(acv2, filename="ps_dense_pchip.acv")
    assert any(d.status == "approximate" for d in cand2.diagnostics)
    # PCHIP must stay monotone (no overshoot above 1.0 or inversion)
    c2 = cand2.request.payload.adjustments["color"]["curve"]
    assert all(c2[i] <= c2[i + 1] for i in range(4))

    # Sample 3: v1 legacy single-channel lift curve
    acv3 = _build_acv([[(0, 0), (128, 154), (255, 255)]], version=1)
    cand3 = parse_acv_bytes(acv3, filename="ps_v1_lift.acv")
    assert cand3.request.payload.adjustments["color"]["curve"][2] > 0.58


def test_photoshop_amp_three_samples() -> None:
    ident = bytes(range(256))
    bright = bytes(min(255, int(round((i / 255.0) ** 0.78 * 255))) for i in range(256))
    warm_r = bytes(min(255, int(round(i * 1.08))) for i in range(256))
    cool_b = bytes(max(0, int(round(i * 0.90))) for i in range(256))
    # Complex wave table to trigger approximate error note
    wave = bytes(
        max(0, min(255, int(round(i + 26 * np.sin(i / 255.0 * 4.0 * np.pi))))) for i in range(256)
    )

    # Sample 1: 256-byte single master table
    cand1 = parse_amp_bytes(_build_amp_channels([bright]), filename="ps_bright.amp")
    assert cand1.request.payload.adjustments["color"]["curve"][2] > 0.56

    # Sample 2: 768-byte RGB 3-channel table
    cand2 = parse_amp_bytes(_build_amp_channels([warm_r, ident, cool_b]), filename="ps_warm_rgb.amp")
    c2 = cand2.request.payload.adjustments["color"]
    assert "curve_red" in c2 and "curve_blue" in c2 and "curve_green" not in c2

    # Sample 3: 1024-byte 4-channel with high-frequency wave warning
    cand3 = parse_amp_bytes(
        _build_amp_channels([wave, ident, ident, ident]), filename="ps_solarize.amp"
    )
    assert any(d.status == "approximate" for d in cand3.diagnostics)
    assert cand3.warnings


# =============================================================================
# 3. LUT Formats: .cube (3D / 1D+3D / 1D), .3dl, .look (3+ samples each)
# =============================================================================


def test_cube_three_variants_3d_combined_1d3d_and_pure_1d() -> None:
    # Sample 1: standard 3D .cube
    cube_3d = (
        'TITLE "Warm 3D"\nLUT_3D_SIZE 2\n'
        "0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n"
    )
    cand1 = parse_cube_as_preset(cube_3d, filename="warm_3d.cube")
    assert cand1.lut_cube_text is not None
    assert cand1.request.scopes == ["scene.lut"]

    # Sample 2: 1D Shaper (gamma 0.5 -> sqrt) + 3D LUT (swap R & B)
    # Combined output at input (0.25, 0.0, 0.0): shaper(0.25) = 0.5 -> swap R&B -> (0.0, 0.0, 0.5)
    shaper_rows = "\n".join(
        f"{(i / 4.0) ** 0.5:.6f} {(i / 4.0) ** 0.5:.6f} {(i / 4.0) ** 0.5:.6f}" for i in range(5)
    )
    # 3D size 2 swapping R and B (red-fastest: b, g, r)
    cube_rows = []
    for b in range(2):
        for g in range(2):
            for r in range(2):
                cube_rows.append(f"{b} {g} {r}")
    combined_cube = (
        'TITLE "Combined Shaper"\nLUT_1D_SIZE 5\nLUT_3D_SIZE 2\n'
        + shaper_rows
        + "\n"
        + "\n".join(cube_rows)
        + "\n"
    )
    lut_combined = parse_cube(combined_cube)
    assert lut_combined.size == 2
    sample = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    np.testing.assert_allclose(apply_lut_float(sample, lut_combined)[0, 0], [0.0, 0.0, 1.0], atol=1e-4)
    cand2 = parse_cube_as_preset(combined_cube, filename="combined_1d_3d.cube")
    assert "1D Shaper" in (cand2.diagnostics[0].note or "")

    # Sample 3: pure 1D .cube -> auto-baked to 3D when imported via commercial importer
    pure_1d = "TITLE \"Pure 1D Lift\"\nLUT_1D_SIZE 3\n0.1 0.1 0.1\n0.55 0.55 0.55\n1.0 1.0 1.0\n"
    # Verify legacy strict parse_cube still rejects pure 1D by default!
    with pytest.raises(ValueError, match="Only 3D"):
        parse_cube(pure_1d)
    cand3 = parse_cube_as_preset(pure_1d, filename="pure_1d.cube")
    baked = parse_cube(cand3.lut_cube_text or "")
    assert baked.size == 33
    mid = apply_lut_float(np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32), baked)
    np.testing.assert_allclose(mid[0, 0], [0.55, 0.55, 0.55], atol=1e-3)


def test_3dl_three_samples_verify_blue_fastest_axis_transposition() -> None:
    # Sample 1: 10-bit uniform shaper with R<->G swap verifies Blue-fastest -> Red-fastest transpose!
    text1 = _build_3dl_text(3, max_int=1023, shaper=[0, 512, 1023], swap_rg=True, title="SwapRG 10bit")
    lut1 = parse_3dl_text(text1)
    assert lut1.size == 3
    # Pure red (1, 0, 0) MUST map to pure green (0, 1, 0), NOT blue!
    mapped_red = apply_lut_float(np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32), lut1)
    np.testing.assert_allclose(mapped_red[0, 0], [0.0, 1.0, 0.0], atol=1e-3)

    # Sample 2: 12-bit (0..4095) without shaper line
    text2 = _build_3dl_text(4, max_int=4095, shaper=None, swap_rg=False)
    lut2 = parse_3dl_text(text2)
    assert lut2.size == 4
    probe = np.array([[[0.25, 0.6, 0.85]]], dtype=np.float32)
    np.testing.assert_allclose(apply_lut_float(probe, lut2), probe, atol=2e-3)

    # Sample 3: Non-uniform log-like shaper
    text3 = _build_3dl_text(5, max_int=1023, shaper=[0, 120, 340, 680, 1023], title="Log Shaper 3DL")
    lut3 = parse_3dl_text(text3)
    assert lut3.size == 5
    # Non-uniform shaper shifts midtone 0.5 (511.5) above index 2 (340/1023=0.332) => output > 0.5
    mid = apply_lut_float(np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32), lut3)
    assert float(mid[0, 0, 0]) > 0.55


def test_look_three_samples_hex_ascii_and_input_range() -> None:
    # Sample 1: Adobe SpeedGrade IEEE-754 little-endian float32 hex encoding
    xml1 = _build_look_xml(3, hex_mode=True, title="SG Warm Hex", scale_r=1.0, scale_b=0.8)
    lut1 = parse_look_bytes(xml1)
    assert lut1.size == 3 and lut1.title == "SG Warm Hex"
    res1 = apply_lut_float(np.array([[[1.0, 0.5, 1.0]]], dtype=np.float32), lut1)
    np.testing.assert_allclose(res1[0, 0], [1.0, 0.5, 0.8], atol=1e-4)

    # Sample 2: ASCII float triples encoding
    xml2 = _build_look_xml(2, hex_mode=False, title="SG ASCII", scale_r=0.7, scale_b=1.0)
    lut2 = parse_look_bytes(xml2)
    res2 = apply_lut_float(np.array([[[1.0, 0.5, 1.0]]], dtype=np.float32), lut2)
    np.testing.assert_allclose(res2[0, 0], [0.7, 0.5, 1.0], atol=1e-4)

    # Sample 3: Custom inputRange
    xml3 = _build_look_xml(2, hex_mode=True, title="SG Ranged", input_range="0.0 1.0")
    lut3 = parse_look_bytes(xml3)
    assert lut3.domain_min == (0.0, 0.0, 0.0) and lut3.domain_max == (1.0, 1.0, 1.0)


# =============================================================================
# 4. Capture One: .costyle & .copreset (3 samples)
# =============================================================================


@pytest.mark.parametrize("filename, content", CAPTURE_ONE_SAMPLES)
def test_capture_one_three_samples(filename: str, content: str) -> None:
    cand = parse_capture_one_bytes(content, filename=filename)
    assert cand.request.kind == "scene"
    assert cand.request.origin.source == "capture_one"
    assert cand.request.payload.strengths == {}


def test_capture_one_highlight_sign_and_skipped_fields() -> None:
    cand1 = parse_capture_one_bytes(CAPTURE_ONE_SAMPLES[0][1], filename=CAPTURE_ONE_SAMPLES[0][0])
    color1 = cand1.request.payload.adjustments["color"]
    # Capture One HighlightRecovery=+40 pulls highlights down => negative highlights (-0.4)
    assert color1["highlights"] == pytest.approx(-0.4)
    assert color1["shadows"] == pytest.approx(0.25)
    assert color1["hsl"]["orange"]["lightness"] == pytest.approx(0.14)
    assert cand1.request.payload.adjustments["vignette_amount"] == pytest.approx(-32.0)

    cand3 = parse_capture_one_bytes(CAPTURE_ONE_SAMPLES[2][1], filename=CAPTURE_ONE_SAMPLES[2][0])
    assert cand3.detected_format == "capture_one_copreset"
    skipped = {d.source_key for d in cand3.diagnostics if d.status == "skipped"}
    assert {"ICCProfile", "FilmCurve", "Layers"} <= skipped


# =============================================================================
# 5. DaVinci Resolve: .drx (3 samples)
# =============================================================================


@pytest.mark.parametrize("filename, content", DRX_SAMPLES)
def test_davinci_drx_three_samples_and_cube_advice(filename: str, content: str) -> None:
    cand = parse_drx_bytes(content, filename=filename)
    assert cand.detected_format == "davinci_drx"
    assert cand.request.origin.source == "davinci_drx"
    assert cand.request.kind == "scene"
    assert any(".cube" in w for w in cand.warnings)


def test_davinci_drx_primary_wheels_and_ofx_skip() -> None:
    cand1 = parse_drx_bytes(DRX_SAMPLES[0][1], filename=DRX_SAMPLES[0][0])
    assert cand1.request.name == "电影青橙主调"
    grading = cand1.request.payload.adjustments["color_grading"]
    assert "shadows" in grading and "highlights" in grading
    assert cand1.request.payload.adjustments["color"]["saturation"] == pytest.approx(0.16)

    cand3 = parse_drx_bytes(DRX_SAMPLES[2][1], filename=DRX_SAMPLES[2][0])
    skipped = {d.source_key for d in cand3.diagnostics if d.status == "skipped"}
    assert "OFXPlugin" in skipped or "PowerWindow" in skipped


# =============================================================================
# 6. Security hardening: XXE, Billion Laughs, Lua code injection, Zip traversal/Bomb
# =============================================================================


def test_security_blocks_xxe_and_billion_laughs_across_all_xml_importers() -> None:
    xxe_payload = """<?xml version="1.0"?>
<!DOCTYPE foo [ <!ENTITY xxe SYSTEM "file:///etc/passwd"> ]>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Name="&xxe;" crs:Exposure2012="0.5"/>
</rdf:RDF></x:xmpmeta>"""

    billion_laughs = """<?xml version="1.0"?>
<!DOCTYPE lolz [
  <!ENTITY lol "lol">
  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
]>
<SL><E K="Exposure" V="&lol2;"/></SL>"""

    with pytest.raises(ValueError, match="XXE|DOCTYPE|实体"):
        parse_xmp_bytes(xxe_payload, filename="evil.xmp")
    with pytest.raises(ValueError, match="XXE|DOCTYPE|实体"):
        parse_capture_one_bytes(billion_laughs, filename="evil.costyle")
    with pytest.raises(ValueError, match="XXE|DOCTYPE|实体"):
        parse_look_bytes(xxe_payload)
    with pytest.raises(ValueError, match="XXE|DOCTYPE|实体"):
        parse_drx_bytes(xxe_payload, filename="evil.drx")


@pytest.mark.parametrize(
    "malicious_lua",
    [
        'os.execute("calc.exe")\ns = { value = { settings = { Exposure2012 = 1 } } }',
        's = { value = { settings = { Exposure2012 = (function() return 1 end)() } } }',
        'loadstring("print(1)")()',
        's = { title = require("io") }',
    ],
)
def test_security_blocks_lua_code_execution_in_lrtemplate(malicious_lua: str) -> None:
    with pytest.raises(ValueError, match="安全|函数|可执行"):
        parse_lrtemplate_bytes(malicious_lua, filename="malicious.lrtemplate")


def test_security_blocks_zip_path_traversal_nested_zip_and_zip_bomb(tmp_path: Path) -> None:
    container = create_container(asset_dir=tmp_path / "luts", preset_dir=tmp_path / "presets")
    registry = ImporterRegistry(container.preset_library, container.lut_library)

    # 1) Path traversal + nested zip + macOS metadata noise + 1 valid preset
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("../../outside.xmp", XMP_SAMPLES[0][1])
        zf.writestr("C:/Windows/evil.xmp", XMP_SAMPLES[0][1])
        zf.writestr("nested/inner.zip", b"PK\x03\x04fake")
        zf.writestr("__MACOSX/._ghost.xmp", b"garbage")
        zf.writestr("good/editorial.xmp", XMP_SAMPLES[0][1])

    res = registry.import_batch([("mixed_security.zip", buf.getvalue())])
    assert res.imported_count == 1
    assert res.failed_count == 3  # 2 traversals + 1 nested zip (macOS junk ignored cleanly)
    assert any("路径穿越" in err.error for err in res.errors)
    assert any("Zip Bomb" in err.error for err in res.errors)

    # 2) Zip Bomb: tiny compressed archive expanding to > 64 MB
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 5 files x 15 MB of zeros = 75 MB uncompressed, ~80 KB compressed!
        zeros = b"0" * (15_000_000)
        for idx in range(5):
            zf.writestr(f"bomb_{idx}.cube", zeros)
    assert len(bomb_buf.getvalue()) < 500_000
    bomb_res = registry.import_batch([("bomb.zip", bomb_buf.getvalue())])
    assert bomb_res.imported_count == 0
    assert bomb_res.failed_count >= 1
    assert any("Zip Bomb" in err.error or "安全上限" in err.error for err in bomb_res.errors)

    # 3) Too many entries (> 128)
    many_buf = io.BytesIO()
    with zipfile.ZipFile(many_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx in range(135):
            zf.writestr(f"p_{idx}.xmp", XMP_SAMPLES[0][1])
    many_res = registry.import_batch([("too_many.zip", many_buf.getvalue())])
    assert many_res.imported_count == 0
    assert any("128" in err.error for err in many_res.errors)


# =============================================================================
# 7. FastAPI `/api/presets/v2/import` batch upload + real LUT thumbnail rendering
# =============================================================================


def test_api_batch_import_all_formats_and_render_lut_thumbnail(tmp_path: Path) -> None:
    photo = tmp_path / "portrait.jpg"
    rng = np.random.default_rng(7)
    img = rng.integers(40, 215, size=(120, 120, 3), dtype=np.uint8)
    Image.fromarray(img).save(photo, format="JPEG", quality=92)

    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path / "out"],
        asset_dir=tmp_path / "luts",
        preset_dir=tmp_path / "presets",
    )
    client = TestClient(create_app(container=container), client=("127.0.0.1", 50000))

    fmt_resp = client.get("/api/presets/v2/import/formats")
    assert fmt_resp.status_code == 200
    assert ".lrtemplate" in fmt_resp.json()["extensions"]
    assert ".costyle" in fmt_resp.json()["extensions"]

    # Pack multiple commercial formats into a ZIP + upload standalone files in one batch
    pack_buf = io.BytesIO()
    with zipfile.ZipFile(pack_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("lr/portra.lrtemplate", LRTEMPLATE_SAMPLES[0][1])
        zf.writestr("c1/editorial.costyle", CAPTURE_ONE_SAMPLES[0][1])
        zf.writestr("lut/swap_rg.3dl", _build_3dl_text(3, max_int=1023, shaper=[0, 512, 1023], swap_rg=True))
        zf.writestr("README.txt", "ignored readme")

    acv_bytes = _build_acv([[(0, 10), (128, 145), (255, 250)]])
    dng_bytes = _build_minimal_dng(XMP_SAMPLES[1][1])
    look_bytes = _build_look_xml(2, hex_mode=True, title="API Look").encode("utf-8")

    files_payload = [
        ("files", ("commercial_bundle.zip", pack_buf.getvalue(), "application/zip")),
        ("files", ("ps_curve.acv", acv_bytes, "application/octet-stream")),
        ("files", ("mobile_preset.dng", dng_bytes, "application/octet-stream")),
        ("files", ("speedgrade.look", look_bytes, "application/xml")),
        ("files", ("resolve_still.drx", DRX_SAMPLES[0][1].encode("utf-8"), "application/xml")),
        ("files", ("broken.acv", b"\x00\x01", "application/octet-stream")),
    ]

    resp = client.post("/api/presets/v2/import", files=files_payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["imported_count"] == 7
    assert body["imported_luts"] == 2  # .3dl + .look
    assert body["failed_count"] == 1  # broken.acv handled cleanly without crashing
    assert "broken.acv" in body["errors"][0]["filename"]

    # Verify all imported presets are persisted in library and LUT presets render real thumbnails
    lut_presets = [p for p in body["presets"] if "scene.lut" in p["scopes"]]
    assert len(lut_presets) == 2
    for lp in lut_presets:
        assert lp["kind"] == "scene"
        assert lp["payload"]["lut_bundle"]["asset_id"] == lp["payload"]["adjustments"]["lut"]["asset_id"]
        # Ensure it resolves cleanly to PresetConfig
        preset_obj = container.preset_library.get(lp["id"])
        cfg = resolve_preset_v2_to_config(preset_obj)
        assert cfg.adjustments.lut is not None

    thumb_resp = client.post(
        "/api/presets/v2/thumbnails",
        json={
            "input_path": str(photo),
            "preset_ids": [p["id"] for p in body["presets"]],
            "max_edge": 96,
        },
    )
    assert thumb_resp.status_code == 200, thumb_resp.text
    thumbs = thumb_resp.json()["thumbnails"]
    assert len(thumbs) == 7
    assert all(url.startswith("data:image/jpeg;base64,") for url in thumbs.values())
