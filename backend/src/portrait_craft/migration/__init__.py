"""Phase 4 Migration Engine: Hald CLUT cloning, LUT white-box decomposition, pair inference & panel mapping."""

from portrait_craft.migration.color_metrics import (
    COLORCHECKER_24_SRGB,
    ciede2000_lab,
    ciede2000_srgb,
    r2_score_rgb,
)
from portrait_craft.migration.hald_clut import (
    HaldExtractionResult,
    HaldLevel,
    extract_lut_from_hald_image,
    generate_hald_clut_array,
    generate_hald_clut_png,
)
from portrait_craft.migration.lut_decompose import (
    LutDecomposeResult,
    decompose_lut_to_whitebox,
)
from portrait_craft.migration.pair_infer import (
    PairInferenceResult,
    PairInferMode,
    infer_presets_from_image_pair,
)
from portrait_craft.migration.panel_ocr import (
    MappedParameterRow,
    PanelParseResult,
    SoftwareProfile,
    load_param_map,
    parse_commercial_panel,
)

__all__ = [
    "COLORCHECKER_24_SRGB",
    "HaldExtractionResult",
    "HaldLevel",
    "LutDecomposeResult",
    "MappedParameterRow",
    "PairInferMode",
    "PairInferenceResult",
    "PanelParseResult",
    "SoftwareProfile",
    "ciede2000_lab",
    "ciede2000_srgb",
    "decompose_lut_to_whitebox",
    "extract_lut_from_hald_image",
    "generate_hald_clut_array",
    "generate_hald_clut_png",
    "infer_presets_from_image_pair",
    "load_param_map",
    "parse_commercial_panel",
    "r2_score_rgb",
]
