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
          <span>文件格式</span>
          <select
            aria-label="文件格式"
            value={recipe.export_format}
            onChange={(event) => {
              const nextFmt = event.target.value as ExportFormat;
              onChange({
                ...recipe,
                export_format: nextFmt,
                export_bit_depth: nextFmt === "jpg" || nextFmt === "webp" ? 8 : recipe.export_bit_depth,
              }, "文件格式");
            }}
          >
            <option value="jpg">JPEG 8-bit</option>
            <option value="webp">WebP 8-bit（高画质 · 含 ICC）</option>
            <option value="png">PNG</option>
            <option value="tiff">TIFF</option>
          </select>
        </label>
        <label className="field">
          <span>限制最长边</span>
          <select
            value={recipe.export_max_edge ?? ""}
            onChange={(event) => onChange(
              { ...recipe, export_max_edge: Number(event.target.value) || null },
              "最长边",
            )}
          >
            <option value="">原图尺寸</option>
            {[1080, 1920, 2560, 3840, 6000].map((size) => <option key={size} value={size}>{size} px</option>)}
          </select>
        </label>
        {!is8BitOnly && (
          <label className="field">
            <span>位深</span>
            <select
              value={recipe.export_bit_depth}
              onChange={(event) => onChange(
                { ...recipe, export_bit_depth: Number(event.target.value) as 8 | 16 },
                "导出位深",
              )}
            >
              <option value={8}>8 位 / 通道</option>
              <option value={16}>16 位 / 通道</option>
            </select>
          </label>
        )}
        {recipe.export_format === "tiff" && (
          <label className="field">
            <span>TIFF 压缩</span>
            <select
              value={recipe.tiff_compression}
              onChange={(event) => onChange(
                { ...recipe, tiff_compression: event.target.value as WorkbenchRecipe["tiff_compression"] },
                "TIFF 压缩",
              )}
            >
              <option value="none">无</option>
              <option value="lzw">LZW</option>
              <option value="deflate">Deflate</option>
            </select>
          </label>
        )}
        <label className="field">
          <span>色彩空间 (ICC)</span>
          <select
            aria-label="导出色彩空间"
            value={recipe.export_color_space ?? "srgb"}
            onChange={(event) => onChange(
              { ...recipe, export_color_space: event.target.value as ExportColorSpace },
              "导出色彩空间",
            )}
          >
            <option value="srgb">sRGB（网页 / 通用）</option>
            <option value="display_p3">Display P3（苹果 / 广色域屏）</option>
            <option value="adobe_rgb">Adobe RGB（专业印刷 / 影楼）</option>
          </select>
        </label>
      </div>

      {isWebp && (
        <div className="webp-export-options">
          <label className="geometry-toggle">
            <input
              type="checkbox"
              checked={webpLossless}
              onChange={(event) => onChange({ ...recipe, webp_lossless: event.target.checked }, "WebP 无损模式")}
            />
            WebP 无损压缩（像素级零损 · 自动嵌入目标 ICC & EXIF）
          </label>
        </div>
      )}

      {(recipe.export_format === "jpg" || (isWebp && !webpLossless)) && (
        <OpticalSlider
          label={isWebp ? "WebP 质量" : "JPEG 质量"}
          value={recipe.export_quality ?? 95}
          min={1}
          max={100}
          step={1}
          scale={1}
          defaultValue={95}
          onChange={(value) => onChange({ ...recipe, export_quality: value }, isWebp ? "WebP 质量" : "JPEG 质量")}
        />
      )}

      <div className="edit-checks">
        <label>
          <input
            type="checkbox"
            checked={recipe.preserve_exif !== false}
            onChange={(event) => onChange({ ...recipe, preserve_exif: event.target.checked }, "保留原图 EXIF 元数据")}
          />
          保留 EXIF 元数据
        </label>
        <label>
          <input
            type="checkbox"
            checked={recipe.create_proof}
            onChange={(event) => onChange({ ...recipe, create_proof: event.target.checked }, "生成对照图")}
          />
          生成 100% 对照图
        </label>
        <label>
          <input
            type="checkbox"
            checked={recipe.create_psd}
            onChange={(event) => onChange({ ...recipe, create_psd: event.target.checked }, "生成 PSD")}
          />
          生成分层 PSD
        </label>
      </div>
    </div>
  );
}
