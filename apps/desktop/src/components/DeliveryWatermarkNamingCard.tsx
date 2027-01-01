import { historyMessage, type HistoryLabel } from "../i18n/history";
import { tr } from "../i18n";
import { useMemo } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { FileText, FolderOpen, Grid3X3, Image as ImageIcon, Stamp, Tag } from "lucide-react";
import { previewDeliveryFilenames } from "../services/deliveryNaming";
import type { FilenamePreviewInput } from "../services/deliveryNaming";
import { defaultFilenameTemplate, defaultWatermarkSettings } from "../services/recipes";
import type {
  FilenameTemplate,
  WatermarkPosition,
  WatermarkSettings,
  WorkbenchRecipe,
} from "../types/api";
import { OpticalSlider } from "./OpticalSlider";

interface DeliveryWatermarkNamingCardProps {
  recipe: WorkbenchRecipe;
  onRecipe: (recipe: WorkbenchRecipe, label?: HistoryLabel) => void;
  previewItems: readonly FilenamePreviewInput[];
  onNotice?: (message: string) => void;
}

const GRID_POSITIONS: Array<{ id: Exclude<WatermarkPosition, "tile">; label: string }> = [
  { id: "top_left", get label() { return tr("deliveryWatermarkNamingCard.topLeft"); } },
  { id: "top_center", get label() { return tr("deliveryWatermarkNamingCard.topCenter"); } },
  { id: "top_right", get label() { return tr("deliveryWatermarkNamingCard.topRight"); } },
  { id: "middle_left", get label() { return tr("deliveryWatermarkNamingCard.middleLeft"); } },
  { id: "center", get label() { return tr("deliveryWatermarkNamingCard.center"); } },
  { id: "middle_right", get label() { return tr("deliveryWatermarkNamingCard.middleRight"); } },
  { id: "bottom_left", get label() { return tr("deliveryWatermarkNamingCard.bottomLeft"); } },
  { id: "bottom_center", get label() { return tr("deliveryWatermarkNamingCard.bottomCenter"); } },
  { id: "bottom_right", get label() { return tr("deliveryWatermarkNamingCard.bottomRight"); } },
];

const WATERMARK_SWATCHES = [
  { hex: "#FFFFFF", get label() { return tr("deliveryWatermarkNamingCard.white"); } },
  { hex: "#D6B88D", get label() { return tr("deliveryWatermarkNamingCard.champagne"); } },
  { hex: "#E4E7EC", get label() { return tr("deliveryWatermarkNamingCard.platinum"); } },
  { hex: "#14161A", get label() { return tr("deliveryWatermarkNamingCard.charcoal"); } },
] as const;

const NAMING_TOKENS = [
  { token: "{orig}", get label() { return tr("deliveryWatermarkNamingCard.originalFilename"); } },
  { token: "{seq:03}", get label() { return tr("deliveryWatermarkNamingCard.3DigitSequence"); } },
  { token: "{date}", get label() { return tr("deliveryWatermarkNamingCard.date"); } },
  { token: "{preset}", get label() { return tr("deliveryWatermarkNamingCard.presetName"); } },
  { token: "{rating}", get label() { return tr("deliveryWatermarkNamingCard.rating"); } },
] as const;

const NAMING_PRESETS = [
  { get label() { return tr("deliveryWatermarkNamingCard.studioStandard"); }, pattern: "{date}_{preset}_{seq:03}_{orig}" },
  { get label() { return tr("deliveryWatermarkNamingCard.clientByRating"); }, pattern: "{date}_{rating}_{seq:03}_{orig}" },
  { get label() { return tr("deliveryWatermarkNamingCard.simpleSequence"); }, pattern: "{orig}_{seq:03}" },
] as const;

function anchorPreviewStyle(position: WatermarkPosition, marginRatio: number): React.CSSProperties {
  const pct = Math.round(marginRatio * 100);
  const style: React.CSSProperties = {};
  if (position.startsWith("top_")) style.top = `${Math.max(8, pct)}%`;
  else if (position.startsWith("bottom_")) style.bottom = `${Math.max(8, pct)}%`;
  else style.top = "50%";

  if (position.endsWith("_left")) style.left = `${Math.max(8, pct)}%`;
  else if (position.endsWith("_right")) style.right = `${Math.max(8, pct)}%`;
  else style.left = "50%";

  const tx = position.endsWith("_left") || position.endsWith("_right") ? "0" : "-50%";
  const ty = position.startsWith("top_") || position.startsWith("bottom_") ? "0" : "-50%";
  style.transform = `translate(${tx}, ${ty})`;
  return style;
}

export function DeliveryWatermarkNamingCard({
  recipe,
  onRecipe,
  previewItems,
  onNotice,
}: DeliveryWatermarkNamingCardProps) {
  const watermark: WatermarkSettings = recipe.watermark ?? defaultWatermarkSettings();
  const template: FilenameTemplate = recipe.filename_template ?? defaultFilenameTemplate();

  const updateWatermark = (patch: Partial<WatermarkSettings>, label: HistoryLabel = historyMessage("deliveryWatermarkNamingCard.watermark")) => {
    onRecipe({ ...recipe, watermark: { ...watermark, ...patch } }, label);
  };

  const updateTemplate = (patch: Partial<FilenameTemplate>, label: HistoryLabel = historyMessage("deliveryWatermarkNamingCard.batchNaming")) => {
    onRecipe({ ...recipe, filename_template: { ...template, ...patch } }, label);
  };

  async function pickLogoFile() {
    if (!isTauri()) return;
    try {
      const selected = await open({
        title: tr("deliveryWatermarkNamingCard.chooseTransparentPngLogo"),
        directory: false,
        multiple: false,
        filters: [{ name: tr("deliveryWatermarkNamingCard.logoImage"), extensions: ["png", "webp", "tif", "tiff", "jpg", "jpeg"] }],
      });
      if (typeof selected === "string" && selected) {
        updateWatermark({ kind: "logo", logo_path: selected }, tr("deliveryWatermarkNamingCard.chooseWatermarkLogo"));
      }
    } catch (error) {
      onNotice?.(error instanceof Error ? error.message : tr("deliveryWatermarkNamingCard.couldNotSelectLogoFile"));
    }
  }

  const fallbackSamples: FilenamePreviewInput[] = useMemo(() => {
    if (previewItems.length > 0) return [...previewItems];
    return [
      { path: "DSC08211.ARW", presetName: recipe.preset, rating: 5 },
      { path: "DSC08214.ARW", presetName: recipe.preset, rating: 4 },
      { path: "DSC08219.ARW", presetName: recipe.preset, rating: 5 },
    ];
  }, [previewItems, recipe.preset]);

  const filenamePreviews = useMemo(
    () => previewDeliveryFilenames(fallbackSamples, template, recipe.export_format, { limit: 3 }),
    [fallbackSamples, recipe.export_format, template],
  );

  const appendToken = (token: string) => {
    const trimmed = template.pattern.trim();
    const next = trimmed ? `${trimmed}_${token}` : token;
    updateTemplate({ enabled: true, pattern: next.slice(0, 160) }, historyMessage("deliveryWatermarkNamingCard.addFilenameToken", { token }));
  };

  const cleanLogoPath = typeof watermark.logo_path === "string"
    ? watermark.logo_path.trim().replace(/^"(.*)"$/, "$1").trim()
    : "";
  const previewLabel = watermark.kind === "logo"
    ? (cleanLogoPath ? cleanLogoPath.split(/[\\/]/).pop() || "LOGO.PNG" : "LOGO.PNG")
    : (watermark.text.trim() || "© PortraitCraft Studio");

  return (
    <>
      <details className="panel-section inspector-details delivery-watermark-card" open>
        <summary>
          <span className="summary-title-text"><Stamp size={13} aria-hidden="true" /> {tr("deliveryWatermarkNamingCard.watermark")}</span>
          <small>{watermark.enabled ? (watermark.kind === "logo" ? tr("deliveryWatermarkNamingCard.logoOverlay") : tr("deliveryWatermarkNamingCard.textWatermark")) : tr("deliveryWatermarkNamingCard.disabled")}</small>
        </summary>

        <div className="slider-stack">
          <label className="geometry-toggle">
            <input
              type="checkbox"
              aria-label={tr("deliveryWatermarkNamingCard.watermarkExportedPhotos")}
              checked={watermark.enabled}
              onChange={(event) => updateWatermark({ enabled: event.target.checked }, tr("deliveryWatermarkNamingCard.toggleWatermark"))}
            />
            {tr("deliveryWatermarkNamingCard.watermarkExportsOnlyOriginalsStayUntouched")}
          </label>

          {watermark.enabled && (
            <>
              <div className="edit-tabs" role="group" aria-label={tr("deliveryWatermarkNamingCard.watermarkType")}>
                <button
                  type="button"
                  aria-pressed={watermark.kind === "text"}
                  onClick={() => updateWatermark({ kind: "text" }, tr("deliveryWatermarkNamingCard.textWatermark"))}
                >
                  <FileText size={13} aria-hidden="true" /> {tr("deliveryWatermarkNamingCard.textWatermark")}
                </button>
                <button
                  type="button"
                  aria-pressed={watermark.kind === "logo"}
                  onClick={() => updateWatermark({ kind: "logo" }, tr("deliveryWatermarkNamingCard.logoWatermark"))}
                >
                  <ImageIcon size={13} aria-hidden="true" /> {tr("deliveryWatermarkNamingCard.logoPng")}
                </button>
              </div>

              {watermark.kind === "text" ? (
                <>
                  <label className="field">
                    <span>{tr("deliveryWatermarkNamingCard.watermarkText120CharactersMax")}</span>
                    <input
                      type="text"
                      maxLength={120}
                      value={watermark.text}
                      placeholder="© PortraitCraft Studio"
                      onChange={(event) => updateWatermark({ text: event.target.value })}
                    />
                  </label>
                  <div className="watermark-color-row">
                    <span>{tr("deliveryWatermarkNamingCard.textColor")}</span>
                    <div className="watermark-swatches" role="group" aria-label={tr("deliveryWatermarkNamingCard.watermarkPalette")}>
                      {WATERMARK_SWATCHES.map((swatch) => (
                        <button
                          key={swatch.hex}
                          type="button"
                          className={`wm-color-dot ${watermark.color.toUpperCase() === swatch.hex ? "active" : ""}`}
                          title={swatch.label}
                          aria-label={swatch.label}
                          aria-pressed={watermark.color.toUpperCase() === swatch.hex}
                          style={{ backgroundColor: swatch.hex }}
                          onClick={() => updateWatermark({ color: swatch.hex }, historyMessage("deliveryWatermarkNamingCard.watermarkColor", { label: swatch.label }))}
                        />
                      ))}
                      <input
                        type="color"
                        aria-label={tr("deliveryWatermarkNamingCard.customColor")}
                        className="wm-color-picker"
                        value={watermark.color}
                        onChange={(event) => updateWatermark({ color: event.target.value.toUpperCase() })}
                      />
                    </div>
                  </div>
                </>
              ) : (
                <div className="folder-field">
                  <label className="field">
                    <span>{tr("deliveryWatermarkNamingCard.localTransparentPngPath")}</span>
                    <input
                      type="text"
                      value={watermark.logo_path ?? ""}
                      placeholder="D:\Brand\studio-logo.png"
                      onChange={(event) => {
                        const raw = event.target.value;
                        const quoted = /^\s*"(.*)"\s*$/.exec(raw);
                        const next = quoted ? quoted[1] : raw;
                        updateWatermark({ logo_path: next || null });
                      }}
                      onBlur={(event) => {
                        const raw = event.target.value;
                        const cleaned = raw.trim().replace(/^"(.*)"$/, "$1").trim() || null;
                        if (cleaned !== (watermark.logo_path ?? null)) {
                          updateWatermark({ logo_path: cleaned });
                        }
                      }}
                    />
                  </label>
                  {isTauri() && (
                    <button
                      type="button"
                      className="btn btn-glass btn-icon"
                      title={tr("deliveryWatermarkNamingCard.browseTransparentPngFiles")}
                      aria-label={tr("deliveryWatermarkNamingCard.selectLogo")}
                      onClick={() => void pickLogoFile()}
                    >
                      <FolderOpen size={15} aria-hidden="true" />
                    </button>
                  )}
                </div>
              )}

              <div className="watermark-position-row">
                <div className="watermark-anchor-wrap">
                  <span className="watermark-sub-label">{tr("deliveryWatermarkNamingCard.anchorTile")}</span>
                  <div className="watermark-anchor-grid" role="group" aria-label={tr("deliveryWatermarkNamingCard.watermarkGrid")}>
                    {GRID_POSITIONS.map((pos) => (
                      <button
                        key={pos.id}
                        type="button"
                        className={`wm-anchor-cell ${watermark.position === pos.id ? "active" : ""}`}
                        aria-pressed={watermark.position === pos.id}
                        title={pos.label}
                        aria-label={tr("deliveryWatermarkNamingCard.position", { label: pos.label })}
                        onClick={() => updateWatermark({ position: pos.id }, historyMessage("deliveryWatermarkNamingCard.position", { label: pos.label }))}
                      >
                        <span className="wm-anchor-dot" aria-hidden="true" />
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    className={`btn btn-xs wm-tile-btn ${watermark.position === "tile" ? "btn-accent" : "btn-glass"}`}
                    aria-pressed={watermark.position === "tile"}
                    onClick={() => updateWatermark({
                      position: watermark.position === "tile" ? "bottom_right" : "tile",
                      rotation: watermark.position === "tile" ? 0 : (watermark.rotation || -24),
                    }, tr("deliveryWatermarkNamingCard.toggleTiledWatermark"))}
                  >
                    <Grid3X3 size={12} aria-hidden="true" /> {watermark.position === "tile" ? tr("deliveryWatermarkNamingCard.diagonalTilingOn") : tr("deliveryWatermarkNamingCard.tileAcrossImage")}
                  </button>
                </div>

                <div className="watermark-preview-stage" aria-label={tr("deliveryWatermarkNamingCard.liveWatermarkPreview")}>
                  <div className="watermark-preview-backdrop" />
                  {watermark.position === "tile" ? (
                    <div
                      className="watermark-preview-tile"
                      style={{
                        color: watermark.kind === "text" ? watermark.color : "#E4E7EC",
                        opacity: watermark.opacity,
                        transform: `rotate(${-watermark.rotation}deg)`,
                      }}
                    >
                      {[0, 1, 2, 3].map((idx) => (
                        <span key={idx}>{previewLabel}</span>
                      ))}
                    </div>
                  ) : (
                    <span
                      className="watermark-preview-stamp"
                      style={{
                        ...anchorPreviewStyle(watermark.position, watermark.margin_ratio),
                        color: watermark.kind === "text" ? watermark.color : "#E4E7EC",
                        opacity: watermark.opacity,
                        fontSize: `${Math.max(8, Math.min(18, Math.round(watermark.font_scale * 260)))}px`,
                      }}
                    >
                      <span style={{ display: "inline-block", transform: `rotate(${-watermark.rotation}deg)` }}>
                        {previewLabel}
                      </span>
                    </span>
                  )}
                </div>
              </div>

              <OpticalSlider
                label={watermark.kind === "logo" ? tr("deliveryWatermarkNamingCard.logoScale") : tr("deliveryWatermarkNamingCard.textScale")}
                min={0.012}
                max={0.14}
                step={0.002}
                suffix="%"
                defaultValue={0.036}
                value={watermark.font_scale}
                hint={tr("deliveryWatermarkNamingCard.watermarkSizeRelativeToImageWidth")}
                onChange={(val) => updateWatermark({ font_scale: val })}
              />
              <OpticalSlider
                label={tr("deliveryWatermarkNamingCard.opacity")}
                min={0.05}
                max={1}
                step={0.02}
                defaultValue={0.45}
                value={watermark.opacity}
                onChange={(val) => updateWatermark({ opacity: val })}
              />
              <OpticalSlider
                label={tr("deliveryWatermarkNamingCard.safeMargin")}
                min={0}
                max={0.2}
                step={0.01}
                suffix="%"
                defaultValue={0.04}
                value={watermark.margin_ratio}
                hint={tr("deliveryWatermarkNamingCard.watermarkInsetFromImageEdges")}
                onChange={(val) => updateWatermark({ margin_ratio: val })}
              />
              <OpticalSlider
                label={tr("deliveryWatermarkNamingCard.rotation")}
                min={-180}
                max={180}
                step={1}
                scale={1}
                defaultValue={0}
                value={watermark.rotation}
                onChange={(val) => updateWatermark({ rotation: Math.round(val) })}
              />
            </>
          )}
        </div>
      </details>

      <details className="panel-section inspector-details delivery-naming-card" open>
        <summary>
          <span className="summary-title-text"><Tag size={13} aria-hidden="true" /> {tr("deliveryWatermarkNamingCard.batchFilenameTemplate")}</span>
          <small>{template.enabled ? tr("deliveryWatermarkNamingCard.custom") : tr("deliveryWatermarkNamingCard.originalFilename")}</small>
        </summary>

        <div className="slider-stack">
          <label className="geometry-toggle">
            <input
              type="checkbox"
              aria-label={tr("deliveryWatermarkNamingCard.enableBatchNaming")}
              checked={template.enabled}
              onChange={(event) => updateTemplate({
                enabled: event.target.checked,
                pattern: event.target.checked && template.pattern === "{orig}"
                  ? "{date}_{preset}_{seq:03}_{orig}"
                  : template.pattern,
              }, tr("deliveryWatermarkNamingCard.toggleBatchNaming"))}
            />
            {tr("deliveryWatermarkNamingCard.renameExportsWithSafePathsAnd")}
          </label>

          <div className="naming-pattern-row">
            <label className="field">
              <span>{tr("deliveryWatermarkNamingCard.filenamePattern")}</span>
              <input
                type="text"
                aria-label={tr("deliveryWatermarkNamingCard.filenamePattern")}
                maxLength={160}
                value={template.pattern}
                placeholder="{date}_{preset}_{seq:03}_{orig}"
                onChange={(event) => updateTemplate({ enabled: true, pattern: event.target.value })}
                onBlur={(event) => {
                  if (!event.target.value.trim()) {
                    updateTemplate({ pattern: "{orig}" }, tr("deliveryWatermarkNamingCard.restoreDefaultPattern"));
                  }
                }}
              />
            </label>
            <label className="field naming-seq-field">
              <span>{tr("deliveryWatermarkNamingCard.startNumber")}</span>
              <input
                type="number"
                aria-label={tr("deliveryWatermarkNamingCard.startNumber")}
                min={0}
                max={999999}
                step={1}
                value={template.seq_start}
                onChange={(event) => updateTemplate({
                  seq_start: Math.max(0, Math.min(999999, Math.floor(Number(event.target.value) || 0))),
                })}
              />
            </label>
          </div>

          <div className="naming-token-bar" role="group" aria-label={tr("deliveryWatermarkNamingCard.insertFilenameToken")}>
            {NAMING_TOKENS.map(({ token, label }) => (
              <button
                key={token}
                type="button"
                className="btn btn-glass btn-xs naming-token-chip"
                title={tr("deliveryWatermarkNamingCard.insert", { token, label })}
                onClick={() => appendToken(token)}
              >
                <span className="mono">{token}</span>
                <small>{label}</small>
              </button>
            ))}
          </div>

          <div className="naming-preset-bar" role="group" aria-label={tr("deliveryWatermarkNamingCard.namingPresets")}>
            {NAMING_PRESETS.map((presetItem) => (
              <button
                key={presetItem.label}
                type="button"
                className="link-btn"
                onClick={() => updateTemplate({ enabled: true, pattern: presetItem.pattern }, historyMessage("deliveryWatermarkNamingCard.applyNamingPreset", { label: presetItem.label }))}
              >
                {presetItem.label}
              </button>
            ))}
          </div>

          <div className="naming-preview-box" aria-label={tr("deliveryWatermarkNamingCard.previewFirst3Filenames")}>
            <div className="naming-preview-head">
              <span>{tr("deliveryWatermarkNamingCard.previewFirst")} {filenamePreviews.length} {tr("deliveryPanel.photos2")}</span>
              <span className="mono">.{recipe.export_format}</span>
            </div>
            <ul className="naming-preview-list">
              {filenamePreviews.map((entry, idx) => (
                <li key={`${entry.sourceName}-${idx}`} className="naming-preview-item">
                  <span className="naming-src" title={entry.sourceName}>{entry.sourceName}</span>
                  <span className="naming-arrow" aria-hidden="true">→</span>
                  <span className="naming-dst mono" title={entry.outputName}>{entry.outputName}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </details>
    </>
  );
}
