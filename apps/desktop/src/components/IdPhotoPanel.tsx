import { tr, photoUnit, locale } from "../i18n";
import { useEffect, useMemo, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { FolderOpen, Printer, ScanFace, Sparkles } from "lucide-react";
import { autoFrameIdPhoto, exportIdPhotoSheet, fetchIdPhotoSpecs } from "../services/client";
import { normalizeFraming } from "../services/framing";
import type {
  BackdropSettings,
  Framing,
  IdBackdropPreset,
  IdPhotoExportFormat,
  IdPhotoExportResult,
  IdPhotoSpec,
  PrintSheetSpec,
  WorkbenchRecipe,
} from "../types/api";

const DEFAULT_BACKDROP: BackdropSettings = {
  cleanup_strength: 0,
  replace_mode: "none",
  replace_color: "#E6E9EE",
  gradient_edge_darken: 0.25,
  decontaminate_edges: 0.65,
  edge_match_strength: 0.3,
};

export const DEFAULT_ID_PHOTO_SPECS: IdPhotoSpec[] = [
  {
    id: "one_inch",
    get name() { return tr("idPhotoPanel.standard1Inch"); },
    category: "id_card",
    width_mm: 25,
    height_mm: 35,
    width_px: 295,
    height_px: 413,
    dpi: 300,
    head_top_margin_ratio: 0.09,
    eye_line_ratio: 0.43,
    head_height_ratio: 0.6,
    recommended_backdrops: ["white", "blue", "red"],
    get notes() { return tr("idPhotoPanel.rSumSDiplomasMedicalForms"); },
  },
  {
    id: "small_one_inch",
    get name() { return tr("idPhotoPanel.small1InchDrivingLicense"); },
    category: "id_card",
    width_mm: 22,
    height_mm: 32,
    width_px: 260,
    height_px: 378,
    dpi: 300,
    head_top_margin_ratio: 0.09,
    eye_line_ratio: 0.43,
    head_height_ratio: 0.6,
    recommended_backdrops: ["white", "blue"],
    get notes() { return tr("idPhotoPanel.chineseDrivingVehicleAndQualificationDocuments"); },
  },
  {
    id: "large_one_inch",
    get name() { return tr("idPhotoPanel.large1InchChinaPassport"); },
    category: "visa_passport",
    width_mm: 33,
    height_mm: 48,
    width_px: 390,
    height_px: 567,
    dpi: 300,
    head_top_margin_ratio: 0.08,
    eye_line_ratio: 0.44,
    head_height_ratio: 0.62,
    recommended_backdrops: ["white", "blue"],
    get notes() { return tr("idPhotoPanel.chinesePassportHongKongMacaoAnd"); },
  },
  {
    id: "two_inch",
    get name() { return tr("idPhotoPanel.standard2Inch"); },
    category: "id_card",
    width_mm: 35,
    height_mm: 49,
    width_px: 413,
    height_px: 579,
    dpi: 300,
    head_top_margin_ratio: 0.09,
    eye_line_ratio: 0.43,
    head_height_ratio: 0.6,
    recommended_backdrops: ["white", "blue", "red"],
    get notes() { return tr("idPhotoPanel.professionalQualificationsAndGraduationRecordsIn"); },
  },
  {
    id: "small_two_inch",
    get name() { return tr("idPhotoPanel.small2InchVisa"); },
    category: "visa_passport",
    width_mm: 35,
    height_mm: 45,
    width_px: 413,
    height_px: 531,
    dpi: 300,
    head_top_margin_ratio: 0.09,
    eye_line_ratio: 0.44,
    head_height_ratio: 0.62,
    recommended_backdrops: ["white"],
    get notes() { return tr("idPhotoPanel.schengenJapanKoreaUkAndSoutheast"); },
  },
  {
    id: "cn_resident_id",
    get name() { return tr("idPhotoPanel.chinaIdSocialSecurity"); },
    category: "id_card",
    width_mm: 26,
    height_mm: 32,
    width_px: 358,
    height_px: 441,
    dpi: 300,
    head_top_margin_ratio: 0.08,
    eye_line_ratio: 0.45,
    head_height_ratio: 0.64,
    recommended_backdrops: ["white"],
    get notes() { return tr("idPhotoPanel.358441PxForChineseId"); },
  },
  {
    id: "us_visa",
    get name() { return tr("idPhotoPanel.usVisaSquare"); },
    category: "visa_passport",
    width_mm: 51,
    height_mm: 51,
    width_px: 600,
    height_px: 600,
    dpi: 300,
    head_top_margin_ratio: 0.12,
    eye_line_ratio: 0.44,
    head_height_ratio: 0.58,
    recommended_backdrops: ["white"],
    get notes() { return tr("idPhotoPanel.22InchWhiteBackgroundFor"); },
  },
  {
    id: "corporate_profile",
    get name() { return tr("idPhotoPanel.professionalLinkedin"); },
    category: "portrait_profile",
    width_mm: 102,
    height_mm: 127,
    width_px: 1200,
    height_px: 1500,
    dpi: 300,
    head_top_margin_ratio: 0.14,
    eye_line_ratio: 0.38,
    head_height_ratio: 0.4,
    recommended_backdrops: ["gray", "white", "deep_blue"],
    get notes() { return tr("idPhotoPanel.45HeadshotWithSpaceAround"); },
  },
];

export const DEFAULT_PRINT_SHEETS: PrintSheetSpec[] = [
  {
    id: "6_inch",
    get name() { return tr("idPhotoPanel.6InchPaper4r"); },
    width_mm: 152.4,
    height_mm: 101.6,
    width_px: 1800,
    height_px: 1200,
    dpi: 300,
    margin_px: 48,
    gap_px: 24,
  },
  {
    id: "5_inch",
    get name() { return tr("idPhotoPanel.5InchPaper3r"); },
    width_mm: 127,
    height_mm: 88.9,
    width_px: 1500,
    height_px: 1050,
    dpi: 300,
    margin_px: 42,
    gap_px: 20,
  },
];

export const DEFAULT_ID_BACKDROPS: IdBackdropPreset[] = [
  { id: "white", get name() { return tr("idPhotoPanel.white"); }, hex: "#FFFFFF" },
  { id: "blue", get name() { return tr("idPhotoPanel.lightBlue"); }, hex: "#438EDB" },
  { id: "deep_blue", get name() { return tr("idPhotoPanel.deepBlue"); }, hex: "#2B6CB0" },
  { id: "red", get name() { return tr("idPhotoPanel.red"); }, hex: "#D93A32" },
  { id: "gray", get name() { return tr("idPhotoPanel.studioGray"); }, hex: "#E6E9EE" },
];

export function estimateSheetLayout(spec: IdPhotoSpec, sheet: PrintSheetSpec): {
  orientation: string;
  columns: number;
  rows: number;
  count: number;
} {
  const cap = (cw: number, ch: number) => {
    const uw = cw - 2 * sheet.margin_px;
    const uh = ch - 2 * sheet.margin_px;
    if (uw < spec.width_px || uh < spec.height_px) return { cols: 0, rows: 0 };
    return {
      cols: Math.floor((uw + sheet.gap_px) / (spec.width_px + sheet.gap_px)),
      rows: Math.floor((uh + sheet.gap_px) / (spec.height_px + sheet.gap_px)),
    };
  };
  const land = cap(sheet.width_px, sheet.height_px);
  const port = cap(sheet.height_px, sheet.width_px);
  if (port.cols * port.rows > land.cols * land.rows) {
    return { orientation: tr("idPhotoPanel.portrait"), columns: port.cols, rows: port.rows, count: port.cols * port.rows };
  }
  const landCount = land.cols * land.rows;
  if (landCount === 0) {
    return { orientation: spec.width_px >= spec.height_px ? tr("idPhotoPanel.landscape") : tr("idPhotoPanel.portrait"), columns: 1, rows: 1, count: 1 };
  }
  return { orientation: tr("idPhotoPanel.landscape"), columns: land.cols, rows: land.rows, count: landCount };
}

export interface IdPhotoPanelProps {
  recipe: WorkbenchRecipe;
  inputPath?: string;
  activeVirtualCopyId?: string;
  outputDir?: string;
  previewReady: boolean;
  cropMode?: boolean;
  draftFraming?: Framing | null;
  onDraftFramingChange?: (framing: Framing) => void;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
  onNotice?: (message: string) => void;
}

export function IdPhotoPanel({
  recipe,
  inputPath,
  activeVirtualCopyId,
  outputDir,
  previewReady,
  cropMode = false,
  draftFraming = null,
  onDraftFramingChange,
  onChange,
  onNotice,
}: IdPhotoPanelProps) {
  const [specs, setSpecs] = useState<IdPhotoSpec[]>(DEFAULT_ID_PHOTO_SPECS);
  const [sheets, setSheets] = useState<PrintSheetSpec[]>(DEFAULT_PRINT_SHEETS);
  const [backdrops, setBackdrops] = useState<IdBackdropPreset[]>(DEFAULT_ID_BACKDROPS);
  const [specId, setSpecId] = useState<string>("one_inch");
  const [sheetId, setSheetId] = useState<string>("6_inch");
  const [backdropHex, setBackdropHex] = useState<string>("");
  const [autoStraighten, setAutoStraighten] = useState<boolean>(true);
  const [cutGuides, setCutGuides] = useState<boolean>(true);
  const [exportFormat, setExportFormat] = useState<IdPhotoExportFormat>("jpg");
  const [localOutputDir, setLocalOutputDir] = useState<string>(outputDir ?? "");
  const [framingBusy, setFramingBusy] = useState<boolean>(false);
  const [exportBusy, setExportBusy] = useState<boolean>(false);
  const [exportResult, setExportResult] = useState<IdPhotoExportResult | null>(null);
  const [panelError, setPanelError] = useState<string | null>(null);
  const preBackdropCleanupRef = useRef<number | null>(null);

  const prevOutputDirRef = useRef(outputDir ?? "");
  useEffect(() => {
    const nextProp = outputDir ?? "";
    if (nextProp !== prevOutputDirRef.current) {
      if (nextProp && (!localOutputDir || localOutputDir === prevOutputDirRef.current)) {
        setLocalOutputDir(nextProp);
      }
      prevOutputDirRef.current = nextProp;
    }
  }, [localOutputDir, outputDir]);

  const recipeBackdropHex =
    recipe.adjustments.backdrop?.replace_mode === "solid"
      ? (recipe.adjustments.backdrop.replace_color ?? "").toUpperCase()
      : "";
  useEffect(() => {
    setBackdropHex(recipeBackdropHex);
  }, [recipeBackdropHex]);

  useEffect(() => {
    let active = true;
    void fetchIdPhotoSpecs()
      .then((catalog) => {
        if (!active) return;
        if (catalog.specs.length) setSpecs(catalog.specs.map((item) => {
          const local = DEFAULT_ID_PHOTO_SPECS.find((entry) => entry.id === item.id);
          return local ? { ...item, get name() { return local.name; }, get notes() { return local.notes; } } : item;
        }));
        if (catalog.sheets.length) setSheets(catalog.sheets.map((item) => {
          const local = DEFAULT_PRINT_SHEETS.find((entry) => entry.id === item.id);
          return local ? { ...item, get name() { return local.name; } } : item;
        }));
        if (catalog.backdrops.length) setBackdrops(catalog.backdrops.map((item) => {
          const local = DEFAULT_ID_BACKDROPS.find((entry) => entry.id === item.id);
          return local ? { ...item, get name() { return local.name; } } : item;
        }));
      })
      .catch(() => {
        // Keep built-in offline catalog when backend is unavailable.
      });
    return () => {
      active = false;
    };
  }, []);

  const activeSpec = useMemo(
    () => specs.find((item) => item.id === specId) ?? specs[0],
    [specId, specs],
  );
  const activeSheet = useMemo(
    () => sheets.find((item) => item.id === sheetId) ?? sheets[0],
    [sheetId, sheets],
  );
  const estimatedLayout = useMemo(
    () => estimateSheetLayout(activeSpec, activeSheet),
    [locale(), activeSheet, activeSpec],
  );

  const cleanLocalOutputDir = localOutputDir.trim().replace(/^"(.*)"$/, "$1").trim();
  const cleanFallbackOutputDir = (outputDir ?? "").trim().replace(/^"(.*)"$/, "$1").trim();
  const effectiveOutputDir = cleanLocalOutputDir || cleanFallbackOutputDir;

  function handleSelectBackdrop(hex: string, label: string) {
    setBackdropHex(hex.toUpperCase());
    const currentBackdrop: BackdropSettings = {
      ...DEFAULT_BACKDROP,
      ...(recipe.adjustments.backdrop ?? {}),
    };
    if (hex && currentBackdrop.replace_mode !== "solid" && preBackdropCleanupRef.current === null) {
      preBackdropCleanupRef.current = currentBackdrop.cleanup_strength;
    }
    const restoredCleanup = preBackdropCleanupRef.current ?? currentBackdrop.cleanup_strength;
    if (!hex) {
      preBackdropCleanupRef.current = null;
    }
    const nextBackdrop: BackdropSettings = hex
      ? {
          ...currentBackdrop,
          cleanup_strength: Math.max(0.35, currentBackdrop.cleanup_strength),
          replace_mode: "solid",
          replace_color: hex,
          decontaminate_edges: Math.max(0.7, currentBackdrop.decontaminate_edges),
          edge_match_strength: Math.max(0.3, currentBackdrop.edge_match_strength),
        }
      : {
          ...currentBackdrop,
          cleanup_strength: restoredCleanup,
          replace_mode: "none",
        };
    onChange(
      {
        ...recipe,
        adjustments: {
          ...recipe.adjustments,
          backdrop: nextBackdrop,
        },
      },
      hex ? tr("idPhotoPanel.idBackdrop", { label }) : tr("idPhotoPanel.idBackdropOriginal"),
    );
  }

  const frameAbortRef = useRef<AbortController | null>(null);
  const latestIdPhotoRef = useRef({
    inputPath,
    activeVirtualCopyId,
    recipe,
    cropMode,
    onDraftFramingChange,
    onChange,
    onNotice,
  });
  latestIdPhotoRef.current = {
    inputPath,
    activeVirtualCopyId,
    recipe,
    cropMode,
    onDraftFramingChange,
    onChange,
    onNotice,
  };

  useEffect(() => {
    setExportResult(null);
    setPanelError(null);
    preBackdropCleanupRef.current = null;
    return () => {
      frameAbortRef.current?.abort();
      frameAbortRef.current = null;
      setFramingBusy(false);
    };
  }, [inputPath, activeVirtualCopyId]);

  async function handleSmartAutoFrame() {
    if (!inputPath) {
      const msg = tr("idPhotoPanel.loadAPortraitBeforeAligningThe");
      setPanelError(msg);
      onNotice?.(msg);
      return;
    }
    const reqPath = inputPath;
    const reqCopyId = activeVirtualCopyId;
    frameAbortRef.current?.abort();
    const controller = new AbortController();
    frameAbortRef.current = controller;
    setFramingBusy(true);
    setPanelError(null);
    try {
      const res = await autoFrameIdPhoto(
        {
          input_path: reqPath,
          spec_id: specId,
          auto_straighten: autoStraighten,
          backdrop_color: backdropHex || null,
        },
        controller.signal,
      );
      const current = latestIdPhotoRef.current;
      if (
        controller.signal.aborted ||
        current.inputPath !== reqPath ||
        current.activeVirtualCopyId !== reqCopyId
      ) {
        return;
      }
      const nextFraming = normalizeFraming(res.framing);
      if (current.cropMode && current.onDraftFramingChange) {
        current.onDraftFramingChange(nextFraming);
        if (res.backdrop) {
          current.onChange(
            {
              ...current.recipe,
              adjustments: {
                ...current.recipe.adjustments,
                backdrop: res.backdrop,
              },
            },
            tr("idPhotoPanel.idBackground", { name: res.spec.name }),
          );
        }
      } else {
        current.onChange(
          {
            ...current.recipe,
            adjustments: {
              ...current.recipe.adjustments,
              framing: nextFraming,
              ...(res.backdrop ? { backdrop: res.backdrop } : {}),
            },
          },
          tr("idPhotoPanel.idFraming", { name: res.spec.name }),
        );
      }
      current.onNotice?.(res.notes);
    } catch (err) {
      if (controller.signal.aborted) return;
      const msg = err instanceof Error ? err.message : tr("idPhotoPanel.eyeAlignmentFailed");
      setPanelError(msg);
      latestIdPhotoRef.current.onNotice?.(msg);
    } finally {
      if (frameAbortRef.current === controller) {
        frameAbortRef.current = null;
        setFramingBusy(false);
      }
    }
  }

  async function handlePickOutputDir() {
    if (!isTauri()) return;
    try {
      const picked = await openDialog({ directory: true, multiple: false, title: tr("idPhotoPanel.chooseIdAndPrintOutputFolder") });
      if (typeof picked === "string" && picked.trim()) {
        setLocalOutputDir(picked);
      }
    } catch {
      // Ignore canceled dialog
    }
  }

  async function handleExportSheet() {
    if (exportBusy) return;
    if (!inputPath) {
      const msg = tr("idPhotoPanel.openAPortraitFirst");
      setPanelError(msg);
      onNotice?.(msg);
      return;
    }
    if (!effectiveOutputDir) {
      const msg = tr("idPhotoPanel.chooseASeparateFolderOutsideThe");
      setPanelError(msg);
      onNotice?.(msg);
      return;
    }
    const reqPath = inputPath;
    const reqCopyId = activeVirtualCopyId;
    const exportRecipe: WorkbenchRecipe =
      cropMode && draftFraming
        ? {
            ...recipe,
            adjustments: {
              ...recipe.adjustments,
              framing: normalizeFraming(draftFraming),
            },
          }
        : recipe;
    setExportBusy(true);
    setPanelError(null);
    try {
      const res = await exportIdPhotoSheet({
        input_path: reqPath,
        output_dir: effectiveOutputDir,
        recipe: exportRecipe,
        spec_id: specId,
        sheet_id: sheetId,
        cut_guides: cutGuides,
        export_format: exportFormat,
      });
      if (
        latestIdPhotoRef.current.inputPath === reqPath &&
        latestIdPhotoRef.current.activeVirtualCopyId === reqCopyId
      ) {
        setExportResult(res);
      }
      latestIdPhotoRef.current.onNotice?.(
        tr("idPhotoPanel.exported300DpiAndCopies", { name: res.spec.name, sheet_name: res.layout.sheet_name, columns: res.layout.columns, rows: res.layout.rows, photo_count: res.layout.photo_count }),
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : tr("idPhotoPanel.idPrintExportFailed");
      if (
        latestIdPhotoRef.current.inputPath === reqPath &&
        latestIdPhotoRef.current.activeVirtualCopyId === reqCopyId
      ) {
        setPanelError(msg);
      }
      latestIdPhotoRef.current.onNotice?.(msg);
    } finally {
      setExportBusy(false);
    }
  }

  return (
    <div className="id-photo-panel" aria-label={tr("idPhotoPanel.idPhotosAndPrintLayouts")}>
      <div className="edit-fields">
        <label className="field">
          <span>{tr("idPhotoPanel.idPortraitSize")}</span>
          <select
            aria-label={tr("idPhotoPanel.idPhotoSize")}
            value={specId}
            onChange={(event) => setSpecId(event.target.value)}
          >
            {specs.map((spec) => (
              <option key={spec.id} value={spec.id}>
                {spec.name} · {spec.width_mm}×{spec.height_mm}mm ({spec.width_px}×{spec.height_px}px)
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>{tr("idPhotoPanel.printPaper")}</span>
          <select
            aria-label={tr("idPhotoPanel.paperSize")}
            value={sheetId}
            onChange={(event) => setSheetId(event.target.value)}
          >
            {sheets.map((sheet) => (
              <option key={sheet.id} value={sheet.id}>
                {sheet.name} ({sheet.width_px}×{sheet.height_px})
              </option>
            ))}
          </select>
        </label>
      </div>

      <p className="id-photo-meta-hint">
        {activeSpec.notes} · {activeSheet.name} · {estimatedLayout.orientation} · {tr("idPhotoPanel.estimated")}{" "}
        <strong>
          {estimatedLayout.columns}×{estimatedLayout.rows} = {estimatedLayout.count} {photoUnit(estimatedLayout.count)}
        </strong>
        （300 DPI sRGB）
      </p>

      <div className="id-photo-backdrop-row" role="group" aria-label={tr("idPhotoPanel.changeIdBackdrop")}>
        <button
          type="button"
          className={`btn btn-xs ${backdropHex === "" ? "btn-accent" : "btn-glass"}`}
          aria-pressed={backdropHex === ""}
          onClick={() => handleSelectBackdrop("", tr("idPhotoPanel.keepOriginal"))}
        >
          {tr("idPhotoPanel.originalBackground")}
        </button>
        {backdrops.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`btn btn-xs id-backdrop-chip ${backdropHex.toUpperCase() === item.hex.toUpperCase() ? "btn-accent" : "btn-glass"}`}
            aria-pressed={backdropHex.toUpperCase() === item.hex.toUpperCase()}
            title={`${item.name} (${item.hex})`}
            onClick={() => handleSelectBackdrop(item.hex, item.name)}
          >
            <span
              className="id-backdrop-swatch"
              style={{ backgroundColor: item.hex }}
              aria-hidden="true"
            />
            {item.name}
          </button>
        ))}
      </div>

      <div className="edit-checks framing-flips-row">
        <label className="atelier-switch-row">
          <span>{tr("idPhotoPanel.levelEyesAutomatically")}</span>
          <input
            type="checkbox"
            checked={autoStraighten}
            onChange={(event) => setAutoStraighten(event.target.checked)}
          />
        </label>
        <label className="atelier-switch-row">
          <span>{tr("idPhotoPanel.cutGuides")}</span>
          <input
            type="checkbox"
            checked={cutGuides}
            onChange={(event) => setCutGuides(event.target.checked)}
          />
        </label>
      </div>

      <div className="id-photo-actions-row">
        <button
          type="button"
          className="btn btn-accent btn-xs"
          disabled={framingBusy || (!previewReady && !inputPath)}
          onClick={() => void handleSmartAutoFrame()}
        >
          <ScanFace size={12} aria-hidden="true" />{" "}
          {framingBusy ? tr("idPhotoPanel.aligningEyes") : tr("idPhotoPanel.alignByEyes")}
        </button>
        <select
          aria-label={tr("idPhotoPanel.idPhotoFormat")}
          className="id-format-select"
          value={exportFormat}
          onChange={(event) => setExportFormat(event.target.value as IdPhotoExportFormat)}
        >
          <option value="jpg">{tr("idPhotoPanel.jpgForPrint")}</option>
          <option value="png">{tr("idPhotoPanel.losslessPng")}</option>
        </select>
      </div>

      <div className="id-photo-export-row">
        <input
          type="text"
          aria-label={tr("idPhotoPanel.idOutputFolder")}
          placeholder={tr("idPhotoPanel.separateFolderEGDExports")}
          value={localOutputDir}
          onChange={(event) => setLocalOutputDir(event.target.value)}
        />
        {isTauri() && (
          <button
            type="button"
            className="btn btn-glass btn-xs"
            aria-label={tr("idPhotoPanel.browseOutputFolders")}
            onClick={() => void handlePickOutputDir()}
          >
            <FolderOpen size={12} aria-hidden="true" />
          </button>
        )}
      </div>

      <button
        type="button"
        className="btn btn-primary btn-xs id-photo-export-btn"
        disabled={exportBusy || !inputPath}
        onClick={() => void handleExportSheet()}
      >
        <Printer size={12} aria-hidden="true" />{" "}
        {exportBusy ? tr("idPhotoPanel.rendering300DpiCropAndLayout") : tr("idPhotoPanel.export300DpiIdAndSheet")}
      </button>

      {panelError && (
        <p className="id-photo-error" role="alert">
          {panelError}
        </p>
      )}

      {exportResult && (
        <div className="id-photo-result-card" role="status" aria-label={tr("idPhotoPanel.printLayoutResults")}>
          <div className="id-photo-result-head">
            <Sparkles size={12} aria-hidden="true" />
            <span>
              {specs.find(item => item.id === exportResult.spec.id)?.name ?? exportResult.spec.name} · {sheets.find(item => item.id === exportResult.layout.sheet_id)?.name ?? exportResult.layout.sheet_name} (
              {exportResult.layout.columns}×{exportResult.layout.rows} = {exportResult.layout.photo_count} {tr("collaborationPanel.photos")} {" "}
              {exportResult.layout.dpi} DPI)
            </span>
          </div>
          <img
            src={exportResult.sheet_preview}
            alt={tr("idPhotoPanel.300DpiPrintPreview")}
            className="id-photo-sheet-preview"
          />
          <div className="id-photo-result-paths">
            <small title={exportResult.single_output_path}>
              {tr("idPhotoPanel.photo")} {exportResult.single_output_path.split(/[\\/]/).pop()}
            </small>
            <small title={exportResult.sheet_output_path}>
              {tr("idPhotoPanel.sheet")} {exportResult.sheet_output_path.split(/[\\/]/).pop()}
            </small>
          </div>
        </div>
      )}
    </div>
  );
}
