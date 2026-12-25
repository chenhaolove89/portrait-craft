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
  onRecipe: (recipe: WorkbenchRecipe, label?: string) => void;
  previewItems: readonly FilenamePreviewInput[];
  onNotice?: (message: string) => void;
}

const GRID_POSITIONS: Array<{ id: Exclude<WatermarkPosition, "tile">; label: string }> = [
  { id: "top_left", label: "左上" },
  { id: "top_center", label: "中上" },
  { id: "top_right", label: "右上" },
  { id: "middle_left", label: "左中" },
  { id: "center", label: "居中" },
  { id: "middle_right", label: "右中" },
  { id: "bottom_left", label: "左下" },
  { id: "bottom_center", label: "中下" },
  { id: "bottom_right", label: "右下" },
];

const WATERMARK_SWATCHES = [
  { hex: "#FFFFFF", label: "纯白" },
  { hex: "#D6B88D", label: "香槟金" },
  { hex: "#E4E7EC", label: "冷铂金" },
  { hex: "#14161A", label: "炭黑" },
] as const;

const NAMING_TOKENS = [
  { token: "{orig}", label: "原文件名" },
  { token: "{seq:03}", label: "三位序号" },
  { token: "{date}", label: "日期" },
  { token: "{preset}", label: "预设名" },
  { token: "{rating}", label: "星级" },
] as const;

const NAMING_PRESETS = [
  { label: "商业精修标准", pattern: "{date}_{preset}_{seq:03}_{orig}" },
  { label: "客片星级交付", pattern: "{date}_{rating}_{seq:03}_{orig}" },
  { label: "极简序号", pattern: "{orig}_{seq:03}" },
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

  const updateWatermark = (patch: Partial<WatermarkSettings>, label = "水印设置") => {
    onRecipe({ ...recipe, watermark: { ...watermark, ...patch } }, label);
  };

  const updateTemplate = (patch: Partial<FilenameTemplate>, label = "批量命名模板") => {
    onRecipe({ ...recipe, filename_template: { ...template, ...patch } }, label);
  };

  async function pickLogoFile() {
    if (!isTauri()) return;
    try {
      const selected = await open({
        title: "选择透明 PNG 水印徽标",
        directory: false,
        multiple: false,
        filters: [{ name: "徽标图像", extensions: ["png", "webp", "tif", "tiff", "jpg", "jpeg"] }],
      });
      if (typeof selected === "string" && selected) {
        updateWatermark({ kind: "logo", logo_path: selected }, "选择水印 Logo");
      }
    } catch (error) {
      onNotice?.(error instanceof Error ? error.message : "无法选择水印徽标文件。");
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
    updateTemplate({ enabled: true, pattern: next.slice(0, 160) }, `添加命名标签 ${token}`);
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
          <span className="summary-title-text"><Stamp size={13} aria-hidden="true" /> 水印设置</span>
          <small>{watermark.enabled ? (watermark.kind === "logo" ? "Logo 叠加" : "文字水印") : "未启用"}</small>
        </summary>

        <div className="slider-stack">
          <label className="geometry-toggle">
            <input
              type="checkbox"
              aria-label="导出成片添加自定义水印"
              checked={watermark.enabled}
              onChange={(event) => updateWatermark({ enabled: event.target.checked }, "开关自定义水印")}
            />
            导出成片自动叠加自定义水印（原片保持零改动）
          </label>

          {watermark.enabled && (
            <>
              <div className="edit-tabs" role="group" aria-label="水印类型">
                <button
                  type="button"
                  aria-pressed={watermark.kind === "text"}
                  onClick={() => updateWatermark({ kind: "text" }, "文字水印")}
                >
                  <FileText size={13} aria-hidden="true" /> 文字水印
                </button>
                <button
                  type="button"
                  aria-pressed={watermark.kind === "logo"}
                  onClick={() => updateWatermark({ kind: "logo" }, "Logo 水印")}
                >
                  <ImageIcon size={13} aria-hidden="true" /> Logo 徽标 (PNG)
                </button>
              </div>

              {watermark.kind === "text" ? (
                <>
                  <label className="field">
                    <span>水印文字内容（限 120 字）</span>
                    <input
                      type="text"
                      maxLength={120}
                      value={watermark.text}
                      placeholder="© PortraitCraft Studio"
                      onChange={(event) => updateWatermark({ text: event.target.value })}
                    />
                  </label>
                  <div className="watermark-color-row">
                    <span>文字颜色</span>
                    <div className="watermark-swatches" role="group" aria-label="水印文字色板">
                      {WATERMARK_SWATCHES.map((swatch) => (
                        <button
                          key={swatch.hex}
                          type="button"
                          className={`wm-color-dot ${watermark.color.toUpperCase() === swatch.hex ? "active" : ""}`}
                          title={swatch.label}
                          aria-label={swatch.label}
                          aria-pressed={watermark.color.toUpperCase() === swatch.hex}
                          style={{ backgroundColor: swatch.hex }}
                          onClick={() => updateWatermark({ color: swatch.hex }, `水印颜色 ${swatch.label}`)}
                        />
                      ))}
                      <input
                        type="color"
                        aria-label="自定义水印颜色"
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
                    <span>本地透明 PNG 徽标路径</span>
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
                      title="浏览选择本地透明 PNG 徽标"
                      aria-label="选择水印徽标"
                      onClick={() => void pickLogoFile()}
                    >
                      <FolderOpen size={15} aria-hidden="true" />
                    </button>
                  )}
                </div>
              )}

              <div className="watermark-position-row">
                <div className="watermark-anchor-wrap">
                  <span className="watermark-sub-label">锚点位置 / 平铺</span>
                  <div className="watermark-anchor-grid" role="group" aria-label="水印九宫格位置">
                    {GRID_POSITIONS.map((pos) => (
                      <button
                        key={pos.id}
                        type="button"
                        className={`wm-anchor-cell ${watermark.position === pos.id ? "active" : ""}`}
                        aria-pressed={watermark.position === pos.id}
                        title={pos.label}
                        aria-label={`水印位置：${pos.label}`}
                        onClick={() => updateWatermark({ position: pos.id }, `水印位置：${pos.label}`)}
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
                    }, "切换平铺水印")}
                  >
                    <Grid3X3 size={12} aria-hidden="true" /> {watermark.position === "tile" ? "已启用斜向平铺" : "全图平铺防盗"}
                  </button>
                </div>

                <div className="watermark-preview-stage" aria-label="水印效果实时预览">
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
                label={watermark.kind === "logo" ? "徽标比例" : "字体缩放"}
                min={0.012}
                max={0.14}
                step={0.002}
                suffix="%"
                defaultValue={0.036}
                value={watermark.font_scale}
                hint="水印相对画面宽度的尺寸比例"
                onChange={(val) => updateWatermark({ font_scale: val })}
              />
              <OpticalSlider
                label="水印不透明度"
                min={0.05}
                max={1}
                step={0.02}
                defaultValue={0.45}
                value={watermark.opacity}
                onChange={(val) => updateWatermark({ opacity: val })}
              />
              <OpticalSlider
                label="安全边距比例"
                min={0}
                max={0.2}
                step={0.01}
                suffix="%"
                defaultValue={0.04}
                value={watermark.margin_ratio}
                hint="水印距画面四边的安全留白比例"
                onChange={(val) => updateWatermark({ margin_ratio: val })}
              />
              <OpticalSlider
                label="旋转角度 (°)"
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
          <span className="summary-title-text"><Tag size={13} aria-hidden="true" /> 批量文件命名模板</span>
          <small>{template.enabled ? "已自定义" : "原文件名"}</small>
        </summary>

        <div className="slider-stack">
          <label className="geometry-toggle">
            <input
              type="checkbox"
              aria-label="启用批量文件命名模板"
              checked={template.enabled}
              onChange={(event) => updateTemplate({
                enabled: event.target.checked,
                pattern: event.target.checked && template.pattern === "{orig}"
                  ? "{date}_{preset}_{seq:03}_{orig}"
                  : template.pattern,
              }, "开关批量命名模板")}
            />
            按规则自动重命名交付成片（防重名 + 路径安全清洗）
          </label>

          <div className="naming-pattern-row">
            <label className="field">
              <span>命名模板表达式</span>
              <input
                type="text"
                aria-label="命名模板表达式"
                maxLength={160}
                value={template.pattern}
                placeholder="{date}_{preset}_{seq:03}_{orig}"
                onChange={(event) => updateTemplate({ enabled: true, pattern: event.target.value })}
                onBlur={(event) => {
                  if (!event.target.value.trim()) {
                    updateTemplate({ pattern: "{orig}" }, "恢复默认命名模板");
                  }
                }}
              />
            </label>
            <label className="field naming-seq-field">
              <span>起始序号</span>
              <input
                type="number"
                aria-label="起始序号"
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

          <div className="naming-token-bar" role="group" aria-label="插入命名占位符标签">
            {NAMING_TOKENS.map(({ token, label }) => (
              <button
                key={token}
                type="button"
                className="btn btn-glass btn-xs naming-token-chip"
                title={`点击插入 ${token}（${label}）`}
                onClick={() => appendToken(token)}
              >
                <span className="mono">{token}</span>
                <small>{label}</small>
              </button>
            ))}
          </div>

          <div className="naming-preset-bar" role="group" aria-label="快捷命名预设">
            {NAMING_PRESETS.map((presetItem) => (
              <button
                key={presetItem.label}
                type="button"
                className="link-btn"
                onClick={() => updateTemplate({ enabled: true, pattern: presetItem.pattern }, `套用命名预设：${presetItem.label}`)}
              >
                {presetItem.label}
              </button>
            ))}
          </div>

          <div className="naming-preview-box" aria-label="前 3 张导出文件名实时预览">
            <div className="naming-preview-head">
              <span>实时预览（前 {filenamePreviews.length} 张）</span>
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
