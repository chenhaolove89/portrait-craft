import { useEffect, useRef, useState } from "react";
import { Download, Eye, Frame, Columns2, SplitSquareHorizontal } from "lucide-react";
import { exportSocialCard } from "../services/client";
import { defaultArtFrameSettings } from "../services/recipes";
import type {
  ArtFrameSettings,
  ArtFrameStyle,
  BeforeAfterLayout,
  WorkbenchRecipe,
} from "../types/api";
import { OpticalSlider } from "./OpticalSlider";

export interface DeliveryArtFrameCardProps {
  recipe: WorkbenchRecipe;
  onRecipe: (recipe: WorkbenchRecipe, label?: string) => void;
  currentPhotoPath?: string;
  outputDir?: string;
  onNotice?: (message: string) => void;
}

const FRAME_STYLES: ReadonlyArray<{
  id: Exclude<ArtFrameStyle, "none">;
  label: string;
  desc: string;
  swatchClass: string;
}> = [
  {
    id: "gallery_white",
    label: "纯白艺廊留白",
    desc: "美术馆画框 · 微投影",
    swatchClass: "is-gallery-white",
  },
  {
    id: "dark_minimal",
    label: "暗黑极简影廊",
    desc: "深邃炭黑 · 银灰细框",
    swatchClass: "is-dark-minimal",
  },
  {
    id: "film_strip",
    label: "底部胶片参数条",
    desc: "经典红点 · EXIF 铭牌",
    swatchClass: "is-film-strip",
  },
];

export function DeliveryArtFrameCard({
  recipe,
  onRecipe,
  currentPhotoPath = "",
  outputDir = "",
  onNotice,
}: DeliveryArtFrameCardProps) {
  const frame: ArtFrameSettings = recipe.art_frame ?? defaultArtFrameSettings();
  const exportBeforeAfter = recipe.export_before_after === true;
  const beforeAfterLayout: BeforeAfterLayout = recipe.before_after_layout ?? "split_vertical";

  const [previewBusy, setPreviewBusy] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewCaption, setPreviewCaption] = useState<string>("");
  const reqSeqRef = useRef(0);

  useEffect(() => {
    reqSeqRef.current += 1;
    setPreviewUrl(null);
    setPreviewCaption("");
    setPreviewBusy(false);
  }, [currentPhotoPath]);

  useEffect(() => {
    return () => {
      reqSeqRef.current += 1;
    };
  }, []);

  const updateFrame = (patch: Partial<ArtFrameSettings>, label = "大师 EXIF 艺术画框") => {
    onRecipe({
      ...recipe,
      art_frame: { ...frame, ...patch },
    }, label);
  };

  const cleanOutputDir = outputDir.trim().replace(/^"(.*)"$/, "$1").trim();

  async function runSocialCard(mode: "art_frame" | "before_after", exportToDisk: boolean) {
    if (!currentPhotoPath) {
      onNotice?.("请先在图库或精修台选中一张照片。");
      return;
    }
    if (exportToDisk && !cleanOutputDir) {
      onNotice?.("请先设置导出文件夹路径后再一键直出宣传图。");
      return;
    }
    const seq = ++reqSeqRef.current;
    setPreviewBusy(true);
    try {
      const safeFilenameTemplate = recipe.filename_template
        ? {
            ...recipe.filename_template,
            pattern: (typeof recipe.filename_template.pattern === "string" ? recipe.filename_template.pattern.trim() : "") || "{orig}",
            seq_start: Math.max(0, Math.min(999999, Math.floor(Number(recipe.filename_template.seq_start) || 0))),
          }
        : recipe.filename_template;
      const safeWatermark = recipe.watermark
        ? {
            ...recipe.watermark,
            logo_path: typeof recipe.watermark.logo_path === "string"
              ? (recipe.watermark.logo_path.trim().replace(/^"(.*)"$/, "$1").trim() || null)
              : recipe.watermark.logo_path,
          }
        : recipe.watermark;
      const effectiveRecipe: WorkbenchRecipe = mode === "art_frame"
        ? {
            ...recipe,
            ...(safeFilenameTemplate ? { filename_template: safeFilenameTemplate } : {}),
            ...(safeWatermark ? { watermark: safeWatermark } : {}),
            art_frame: {
              ...frame,
              enabled: true,
              style: frame.style === "none" ? "gallery_white" : frame.style,
            },
          }
        : {
            ...recipe,
            ...(safeFilenameTemplate ? { filename_template: safeFilenameTemplate } : {}),
            ...(safeWatermark ? { watermark: safeWatermark } : {}),
          };
      const res = await exportSocialCard({
        input_path: currentPhotoPath,
        recipe: effectiveRecipe,
        mode,
        output_dir: exportToDisk ? cleanOutputDir : null,
        preview_only: !exportToDisk,
        preview_max_edge: 1080,
      });
      if (reqSeqRef.current !== seq) return;
      setPreviewUrl(res.preview_data_url);
      const modeName = mode === "before_after" ? "前后对比宣传图" : "大师 EXIF 艺术画框";
      setPreviewCaption(`${modeName} · ${res.width}×${res.height} · ${res.format.toUpperCase()} (${res.color_space})`);
      if (exportToDisk && res.output_path) {
        onNotice?.(`已直出${modeName}（ICC 已嵌入）：${res.output_path}`);
      }
    } catch (error) {
      if (reqSeqRef.current !== seq) return;
      onNotice?.(error instanceof Error ? error.message : "生成社交画框卡片失败，请重试。");
    } finally {
      if (reqSeqRef.current === seq) {
        setPreviewBusy(false);
      }
    }
  }

  return (
    <details className="panel-section inspector-details art-frame-card" open>
      <summary>
        <span><Frame size={13} aria-hidden="true" /> 大师 EXIF 艺术画框与对比宣传图</span>
        {(frame.enabled || exportBeforeAfter) && (
          <span className="summary-badge is-active">
            {frame.enabled && exportBeforeAfter
              ? "画框 + 对比图"
              : frame.enabled
                ? "EXIF 画框"
                : "前后对比图"}
          </span>
        )}
      </summary>

      <div className="art-frame-body">
        <label className="geometry-toggle">
          <input
            type="checkbox"
            checked={frame.enabled}
            onChange={(event) => updateFrame({
              enabled: event.target.checked,
              style: event.target.checked && frame.style === "none" ? "gallery_white" : frame.style,
            }, event.target.checked ? "启用大师 EXIF 画框" : "关闭大师 EXIF 画框")}
          />
          导出成片自动套用大师 EXIF 艺术留白画框
        </label>

        <div className="art-frame-style-grid" role="radiogroup" aria-label="大师 EXIF 画框版式">
          {FRAME_STYLES.map((item) => {
            const active = frame.style === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="radio"
                aria-checked={active}
                className={`art-frame-style-card ${active ? "is-active" : ""}`}
                onClick={() => updateFrame({ enabled: true, style: item.id }, `画框版式：${item.label}`)}
              >
                <span className={`art-frame-mini-preview ${item.swatchClass}`} aria-hidden="true">
                  <span className="mini-photo" />
                  <span className="mini-caption" />
                </span>
                <strong>{item.label}</strong>
                <small>{item.desc}</small>
              </button>
            );
          })}
        </div>

        {frame.enabled && (
          <div className="art-frame-options">
            <div className="edit-checks art-frame-checks">
              <label>
                <input
                  type="checkbox"
                  checked={frame.show_camera}
                  onChange={(event) => updateFrame({ show_camera: event.target.checked }, "画框相机机型")}
                />
                相机机型
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={frame.show_lens}
                  onChange={(event) => updateFrame({ show_lens: event.target.checked }, "画框镜头型号")}
                />
                镜头型号
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={frame.show_exif_params}
                  onChange={(event) => updateFrame({ show_exif_params: event.target.checked }, "画框曝光参数")}
                />
                焦距/光圈/快门/ISO
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={frame.show_date}
                  onChange={(event) => updateFrame({ show_date: event.target.checked }, "画框拍摄日期")}
                />
                拍摄日期
              </label>
            </div>

            <div className="art-frame-custom-fields">
              <label className="field">
                <span>自定义标题（无 EXIF 时自动降级显示）</span>
                <input
                  type="text"
                  maxLength={80}
                  value={frame.custom_title}
                  placeholder="留空自动读取 EXIF 机型，如 Sony A7R V"
                  onChange={(event) => updateFrame({ custom_title: event.target.value }, "画框自定义标题")}
                />
              </label>
              <label className="field">
                <span>摄影师 / 工作室署名</span>
                <input
                  type="text"
                  maxLength={60}
                  value={frame.signature}
                  placeholder="例如：@光影人像工作室"
                  onChange={(event) => updateFrame({ signature: event.target.value }, "画框摄影师署名")}
                />
              </label>
            </div>

            <OpticalSlider
              label="画框留白比例"
              value={frame.border_scale}
              min={0.6}
              max={1.6}
              step={0.05}
              scale={100}
              defaultValue={1.0}
              onChange={(value) => updateFrame({ border_scale: value }, "画框留白比例")}
            />
          </div>
        )}

        <div className="art-frame-divider" />

        <div className="before-after-export-box">
          <label className="geometry-toggle">
            <input
              type="checkbox"
              checked={exportBeforeAfter}
              onChange={(event) => onRecipe({
                ...recipe,
                export_before_after: event.target.checked,
              }, event.target.checked ? "同步导出前后对比宣传图" : "关闭前后对比宣传图")}
            />
            同步直出 Before / After 前后对比宣传图（小红书/朋友圈获客）
          </label>

          <div className="before-after-layout-row" role="group" aria-label="前后对比宣传图版式">
            <button
              type="button"
              className={`btn btn-xs ${beforeAfterLayout === "split_vertical" ? "btn-glass-accent" : "btn-glass"}`}
              aria-pressed={beforeAfterLayout === "split_vertical"}
              onClick={() => onRecipe({ ...recipe, before_after_layout: "split_vertical" }, "对比图：中线分割")}
            >
              <SplitSquareHorizontal size={12} aria-hidden="true" /> 中线分割对比
            </button>
            <button
              type="button"
              className={`btn btn-xs ${beforeAfterLayout === "side_by_side" ? "btn-glass-accent" : "btn-glass"}`}
              aria-pressed={beforeAfterLayout === "side_by_side"}
              onClick={() => onRecipe({ ...recipe, before_after_layout: "side_by_side" }, "对比图：左右双拼")}
            >
              <Columns2 size={12} aria-hidden="true" /> 左右并排双拼
            </button>
          </div>
        </div>

        <div className="art-frame-action-bar">
          <button
            type="button"
            className="btn btn-glass btn-xs"
            disabled={!currentPhotoPath || previewBusy}
            onClick={() => void runSocialCard("art_frame", false)}
          >
            <Eye size={12} aria-hidden="true" /> {previewBusy ? "生成中…" : "预览 EXIF 画框"}
          </button>
          <button
            type="button"
            className="btn btn-glass btn-xs"
            disabled={!currentPhotoPath || previewBusy}
            onClick={() => void runSocialCard("before_after", false)}
          >
            <SplitSquareHorizontal size={12} aria-hidden="true" /> 预览对比图
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-xs"
            disabled={!currentPhotoPath || !cleanOutputDir || previewBusy}
            onClick={() => void runSocialCard(exportBeforeAfter && !frame.enabled ? "before_after" : "art_frame", true)}
          >
            <Download size={12} aria-hidden="true" /> 一键直出单张
          </button>
        </div>

        {previewUrl && (
          <div className="art-frame-live-preview">
            <img src={previewUrl} alt="大师 EXIF 画框与宣传图实时预览" />
            {previewCaption && <small>{previewCaption}</small>}
          </div>
        )}
      </div>
    </details>
  );
}
