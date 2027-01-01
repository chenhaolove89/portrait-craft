import { tr } from "../../i18n";
import { OpticalSlider } from "../OpticalSlider";
import type { ExportColorSpace, ExportFormat, WorkbenchRecipe } from "../../types/api";

export interface ExportSettingsProps {
  recipe: WorkbenchRecipe;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
}

export function ExportSettings({ recipe, onChange }: ExportSettingsProps) {
  const is8BitOnly = recipe.export_format === "jpg" || recipe.export_format === "webp";
  const isWebp = recipe.export_format === "webp";
  const webpLossless = recipe.webp_lossless === true;

  return (
    <div className="export-settings">
      <div className="edit-fields">
        <label className="field">
          <span>{tr("exportSettings.fileFormat")}</span>
          <select
            aria-label={tr("exportSettings.fileFormat")}
            value={recipe.export_format}
            onChange={(event) => {
              const nextFmt = event.target.value as ExportFormat;
              onChange({
                ...recipe,
                export_format: nextFmt,
                export_bit_depth: nextFmt === "jpg" || nextFmt === "webp" ? 8 : recipe.export_bit_depth,
              }, tr("exportSettings.fileFormat"));
            }}
          >
            <option value="jpg">{tr("exportSettings.jpeg8Bit")}</option>
            <option value="webp">{tr("exportSettings.webp8BitHighQualityIcc")}</option>
            <option value="png">PNG</option>
            <option value="tiff">TIFF</option>
          </select>
        </label>
        <label className="field">
          <span>{tr("exportSettings.limitLongestEdge")}</span>
          <select
            value={recipe.export_max_edge ?? ""}
            onChange={(event) => onChange(
              { ...recipe, export_max_edge: Number(event.target.value) || null },
              tr("exportSettings.longEdge"),
            )}
          >
            <option value="">{tr("exportSettings.originalSize")}</option>
            {[1080, 1920, 2560, 3840, 6000].map((size) => <option key={size} value={size}>{size} px</option>)}
          </select>
        </label>
        {!is8BitOnly && (
          <label className="field">
            <span>{tr("exportSettings.bitDepth")}</span>
            <select
              value={recipe.export_bit_depth}
              onChange={(event) => onChange(
                { ...recipe, export_bit_depth: Number(event.target.value) as 8 | 16 },
                tr("exportSettings.exportBitDepth"),
              )}
            >
              <option value={8}>{tr("exportSettings.8BitsChannel")}</option>
              <option value={16}>{tr("exportSettings.16BitsChannel")}</option>
            </select>
          </label>
        )}
        {recipe.export_format === "tiff" && (
          <label className="field">
            <span>{tr("exportSettings.tiffCompression")}</span>
            <select
              value={recipe.tiff_compression}
              onChange={(event) => onChange(
                { ...recipe, tiff_compression: event.target.value as WorkbenchRecipe["tiff_compression"] },
                tr("exportSettings.tiffCompression"),
              )}
            >
              <option value="none">{tr("localBrushControls.none")}</option>
              <option value="lzw">LZW</option>
              <option value="deflate">Deflate</option>
            </select>
          </label>
        )}
        <label className="field">
          <span>{tr("exportSettings.colorSpaceIcc")}</span>
          <select
            aria-label={tr("exportSettings.outputColorSpace")}
            value={recipe.export_color_space ?? "srgb"}
            onChange={(event) => onChange(
              { ...recipe, export_color_space: event.target.value as ExportColorSpace },
              tr("exportSettings.outputColorSpace"),
            )}
          >
            <option value="srgb">{tr("exportSettings.srgbWebGeneral")}</option>
            <option value="display_p3">{tr("exportSettings.displayP3AppleWideGamut")}</option>
            <option value="adobe_rgb">{tr("exportSettings.adobeRgbPrintStudio")}</option>
          </select>
        </label>
      </div>

      {isWebp && (
        <div className="webp-export-options">
          <label className="geometry-toggle">
            <input
              type="checkbox"
              checked={webpLossless}
              onChange={(event) => onChange({ ...recipe, webp_lossless: event.target.checked }, tr("exportSettings.losslessWebp"))}
            />
            {tr("exportSettings.losslessWebpWithEmbeddedIccAnd")}
          </label>
        </div>
      )}

      {(recipe.export_format === "jpg" || (isWebp && !webpLossless)) && (
        <OpticalSlider
          label={isWebp ? tr("exportSettings.webpQuality") : tr("exportSettings.jpegQuality")}
          value={recipe.export_quality ?? 95}
          min={1}
          max={100}
          step={1}
          scale={1}
          defaultValue={95}
          onChange={(value) => onChange({ ...recipe, export_quality: value }, isWebp ? tr("exportSettings.webpQuality") : tr("exportSettings.jpegQuality"))}
        />
      )}

      <div className="edit-checks">
        <label>
          <input
            type="checkbox"
            checked={recipe.preserve_exif !== false}
            onChange={(event) => onChange({ ...recipe, preserve_exif: event.target.checked }, tr("exportSettings.keepOriginalExif"))}
          />
          {tr("exportSettings.keepExif")}
        </label>
        <label>
          <input
            type="checkbox"
            checked={recipe.create_proof}
            onChange={(event) => onChange({ ...recipe, create_proof: event.target.checked }, tr("exportSettings.createComparison"))}
          />
          {tr("exportSettings.create100Comparison")}
        </label>
        <label>
          <input
            type="checkbox"
            checked={recipe.create_psd}
            onChange={(event) => onChange({ ...recipe, create_psd: event.target.checked }, tr("exportSettings.createPsd"))}
          />
          {tr("exportSettings.createLayeredPsd")}
        </label>
      </div>
    </div>
  );
}
