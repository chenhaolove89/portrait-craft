import { tr } from "../i18n";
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
    get label() { return tr("deliveryArtFrameCard.whiteGallery"); },
    get desc() { return tr("deliveryArtFrameCard.museumFrameSoftShadow"); },
    swatchClass: "is-gallery-white",
  },
  {
    id: "dark_minimal",
    get label() { return tr("deliveryArtFrameCard.darkGallery"); },
    get desc() { return tr("deliveryArtFrameCard.charcoalSilverHairline"); },
    swatchClass: "is-dark-minimal",
  },
  {
    id: "film_strip",
    get label() { return tr("deliveryArtFrameCard.filmDataStrip"); },
    get desc() { return tr("deliveryArtFrameCard.redDotExifPlaque"); },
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

  const updateFrame = (patch: Partial<ArtFrameSettings>, label = tr("deliveryArtFrameCard.fineArtExifFrame")) => {
    onRecipe({
      ...recipe,
      art_frame: { ...frame, ...patch },
    }, label);
  };

  const cleanOutputDir = outputDir.trim().replace(/^"(.*)"$/, "$1").trim();

  async function runSocialCard(mode: "art_frame" | "before_after", exportToDisk: boolean) {
    if (!currentPhotoPath) {
      onNotice?.(tr("deliveryArtFrameCard.selectAPhotoInTheLibrary"));
      return;
    }
    if (exportToDisk && !cleanOutputDir) {
      onNotice?.(tr("deliveryArtFrameCard.chooseAnOutputFolderBeforeExporting"));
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
      const modeName = mode === "before_after" ? tr("deliveryArtFrameCard.beforeAfterPromo") : tr("deliveryArtFrameCard.fineArtExifFrame");
      setPreviewCaption(`${modeName} · ${res.width}×${res.height} · ${res.format.toUpperCase()} (${res.color_space})`);
      if (exportToDisk && res.output_path) {
        onNotice?.(tr("deliveryArtFrameCard.exportedWithEmbeddedIcc", { modeName, output_path: res.output_path }));
      }
    } catch (error) {
      if (reqSeqRef.current !== seq) return;
      onNotice?.(error instanceof Error ? error.message : tr("deliveryArtFrameCard.couldNotCreateSocialCardRetry"));
    } finally {
      if (reqSeqRef.current === seq) {
        setPreviewBusy(false);
      }
    }
  }

  return (
    <details className="panel-section inspector-details art-frame-card" open>
      <summary>
        <span><Frame size={13} aria-hidden="true" /> {tr("deliveryArtFrameCard.exifFramesAndComparisonImages")}</span>
        {(frame.enabled || exportBeforeAfter) && (
          <span className="summary-badge is-active">
            {frame.enabled && exportBeforeAfter
              ? tr("deliveryArtFrameCard.framesAndComparisons")
              : frame.enabled
                ? tr("deliveryArtFrameCard.exifFrame")
                : tr("deliveryArtFrameCard.beforeAfter")}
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
            }, event.target.checked ? tr("deliveryArtFrameCard.enableExifFrame") : tr("deliveryArtFrameCard.disableExifFrame"))}
          />
          {tr("deliveryArtFrameCard.applyAnExifArtFrameOn")}
        </label>

        <div className="art-frame-style-grid" role="radiogroup" aria-label={tr("deliveryArtFrameCard.exifFrameLayout")}>
          {FRAME_STYLES.map((item) => {
            const active = frame.style === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="radio"
                aria-checked={active}
                className={`art-frame-style-card ${active ? "is-active" : ""}`}
                onClick={() => updateFrame({ enabled: true, style: item.id }, tr("deliveryArtFrameCard.frame", { label: item.label }))}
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
                  onChange={(event) => updateFrame({ show_camera: event.target.checked }, tr("deliveryArtFrameCard.frameCameraModel"))}
                />
                {tr("deliveryArtFrameCard.cameraModel")}
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={frame.show_lens}
                  onChange={(event) => updateFrame({ show_lens: event.target.checked }, tr("deliveryArtFrameCard.frameLensModel"))}
                />
                {tr("deliveryArtFrameCard.lensModel")}
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={frame.show_exif_params}
                  onChange={(event) => updateFrame({ show_exif_params: event.target.checked }, tr("deliveryArtFrameCard.frameExposureData"))}
                />
                {tr("deliveryArtFrameCard.focalLengthApertureShutterIso")}
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={frame.show_date}
                  onChange={(event) => updateFrame({ show_date: event.target.checked }, tr("deliveryArtFrameCard.frameCaptureDate"))}
                />
                {tr("deliveryArtFrameCard.captureDate")}
              </label>
            </div>

            <div className="art-frame-custom-fields">
              <label className="field">
                <span>{tr("deliveryArtFrameCard.customTitleWhenExifIsMissing")}</span>
                <input
                  type="text"
                  maxLength={80}
                  value={frame.custom_title}
                  placeholder={tr("deliveryArtFrameCard.leaveBlankForExifCameraE")}
                  onChange={(event) => updateFrame({ custom_title: event.target.value }, tr("deliveryArtFrameCard.frameTitle"))}
                />
              </label>
              <label className="field">
                <span>{tr("deliveryArtFrameCard.photographerOrStudioCredit")}</span>
                <input
                  type="text"
                  maxLength={60}
                  value={frame.signature}
                  placeholder={tr("deliveryArtFrameCard.eGLightStudio")}
                  onChange={(event) => updateFrame({ signature: event.target.value }, tr("deliveryArtFrameCard.frameCredit"))}
                />
              </label>
            </div>

            <OpticalSlider
              label={tr("deliveryArtFrameCard.frameMargin")}
              value={frame.border_scale}
              min={0.6}
              max={1.6}
              step={0.05}
              scale={100}
              defaultValue={1.0}
              onChange={(value) => updateFrame({ border_scale: value }, tr("deliveryArtFrameCard.frameMargin"))}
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
              }, event.target.checked ? tr("deliveryArtFrameCard.alsoExportComparison") : tr("deliveryArtFrameCard.disableComparisonExport"))}
            />
            {tr("deliveryArtFrameCard.exportABeforeAfterImageFor")}
          </label>

          <div className="before-after-layout-row" role="group" aria-label={tr("deliveryArtFrameCard.comparisonLayout")}>
            <button
              type="button"
              className={`btn btn-xs ${beforeAfterLayout === "split_vertical" ? "btn-glass-accent" : "btn-glass"}`}
              aria-pressed={beforeAfterLayout === "split_vertical"}
              onClick={() => onRecipe({ ...recipe, before_after_layout: "split_vertical" }, tr("deliveryArtFrameCard.comparisonSplit"))}
            >
              <SplitSquareHorizontal size={12} aria-hidden="true" /> {tr("deliveryArtFrameCard.centerSplit")}
            </button>
            <button
              type="button"
              className={`btn btn-xs ${beforeAfterLayout === "side_by_side" ? "btn-glass-accent" : "btn-glass"}`}
              aria-pressed={beforeAfterLayout === "side_by_side"}
              onClick={() => onRecipe({ ...recipe, before_after_layout: "side_by_side" }, tr("deliveryArtFrameCard.comparisonSideBySide"))}
            >
              <Columns2 size={12} aria-hidden="true" /> {tr("deliveryArtFrameCard.sideBySide")}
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
            <Eye size={12} aria-hidden="true" /> {previewBusy ? tr("colorMatchPanel.generating") : tr("deliveryArtFrameCard.previewExifFrame")}
          </button>
          <button
            type="button"
            className="btn btn-glass btn-xs"
            disabled={!currentPhotoPath || previewBusy}
            onClick={() => void runSocialCard("before_after", false)}
          >
            <SplitSquareHorizontal size={12} aria-hidden="true" /> {tr("deliveryArtFrameCard.previewComparison")}
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-xs"
            disabled={!currentPhotoPath || !cleanOutputDir || previewBusy}
            onClick={() => void runSocialCard(exportBeforeAfter && !frame.enabled ? "before_after" : "art_frame", true)}
          >
            <Download size={12} aria-hidden="true" /> {tr("deliveryArtFrameCard.exportOne")}
          </button>
        </div>

        {previewUrl && (
          <div className="art-frame-live-preview">
            <img src={previewUrl} alt={tr("deliveryArtFrameCard.liveFrameAndComparisonPreview")} />
            {previewCaption && <small>{previewCaption}</small>}
          </div>
        )}
      </div>
    </details>
  );
}
