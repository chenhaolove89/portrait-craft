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
    name: "标准一寸",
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
    notes: "通用简历、毕业证、体检表与常规证件",
  },
  {
    id: "small_one_inch",
    name: "小一寸 / 驾驶证",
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
    notes: "中国机动车驾驶证、行驶证及各类资格证",
  },
  {
    id: "large_one_inch",
    name: "大一寸 / 中国护照签证",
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
    notes: "中国护照、港澳通行证、入台证标准尺寸",
  },
  {
    id: "two_inch",
    name: "标准二寸",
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
    notes: "职称评定、毕业存档与国内常用大尺寸证件",
  },
  {
    id: "small_two_inch",
    name: "小二寸 / 通用签证",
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
    notes: "申根、日韩、英国及东南亚等主流国际签证",
  },
  {
    id: "cn_resident_id",
    name: "居民身份证 / 社保卡",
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
    notes: "二代身份证与全国社保卡标准 358×441 像素",
  },
  {
    id: "us_visa",
    name: "美国签证 / 方形证件",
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
    notes: "美国 DS-160 签证、印度签证等 2×2 英寸白底方图",
  },
  {
    id: "corporate_profile",
    name: "职场形象照 / 领英简历",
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
    notes: "4:5 商业半身职业照，保留更舒展的肩部与构图呼吸感",
  },
];

export const DEFAULT_PRINT_SHEETS: PrintSheetSpec[] = [
  {
    id: "6_inch",
    name: "六寸冲印相纸 (4R)",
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
    name: "五寸冲印相纸 (3R)",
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
  { id: "white", name: "证件纯白", hex: "#FFFFFF" },
  { id: "blue", name: "政务浅蓝", hex: "#438EDB" },
  { id: "deep_blue", name: "毕业深蓝", hex: "#2B6CB0" },
  { id: "red", name: "证件正红", hex: "#D93A32" },
  { id: "gray", name: "形象高级灰", hex: "#E6E9EE" },
];

export function estimateSheetLayout(spec: IdPhotoSpec, sheet: PrintSheetSpec): {
  orientation: "横版" | "竖版";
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
    return { orientation: "竖版", columns: port.cols, rows: port.rows, count: port.cols * port.rows };
  }
  const landCount = land.cols * land.rows;
  if (landCount === 0) {
    return { orientation: spec.width_px >= spec.height_px ? "横版" : "竖版", columns: 1, rows: 1, count: 1 };
  }
  return { orientation: "横版", columns: land.cols, rows: land.rows, count: landCount };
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
        if (catalog.specs.length) setSpecs(catalog.specs);
        if (catalog.sheets.length) setSheets(catalog.sheets);
        if (catalog.backdrops.length) setBackdrops(catalog.backdrops);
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
    [activeSheet, activeSpec],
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
      hex ? `证件换背：${label}` : "证件换背：保持原背景",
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
      const msg = "请先在工作台载入一张人像照片后再执行智能瞳孔构图。";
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
            `证件照背景：${res.spec.name}`,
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
          `证件照构图：${res.spec.name}`,
        );
      }
      current.onNotice?.(res.notes);
    } catch (err) {
      if (controller.signal.aborted) return;
      const msg = err instanceof Error ? err.message : "智能瞳孔构图失败";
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
      const picked = await openDialog({ directory: true, multiple: false, title: "选择证件照与冲印排版输出目录" });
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
      const msg = "请先打开待导出的人像照片。";
      setPanelError(msg);
      onNotice?.(msg);
      return;
    }
    if (!effectiveOutputDir) {
      const msg = "请先指定独立的输出目录（不可与原图所在目录相同），再导出 300DPI 证件照与冲印排版。";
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
        `已导出 300DPI「${res.spec.name}」单张与${res.layout.sheet_name}（${res.layout.columns}×${res.layout.rows} 共 ${res.layout.photo_count} 张）`,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "证件照冲印排版导出失败";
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
    <div className="id-photo-panel" aria-label="专业证件照与冲印排版套件">
      <div className="edit-fields">
        <label className="field">
          <span>证件 / 形象规格</span>
          <select
            aria-label="证件照规格"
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
          <span>冲印相纸</span>
          <select
            aria-label="冲印相纸规格"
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
        {activeSpec.notes} · {activeSheet.name}{estimatedLayout.orientation}预估排{" "}
        <strong>
          {estimatedLayout.columns}×{estimatedLayout.rows} = {estimatedLayout.count} 张
        </strong>
        （300 DPI sRGB）
      </p>

      <div className="id-photo-backdrop-row" role="group" aria-label="一键证件换背底色">
        <button
          type="button"
          className={`btn btn-xs ${backdropHex === "" ? "btn-accent" : "btn-glass"}`}
          aria-pressed={backdropHex === ""}
          onClick={() => handleSelectBackdrop("", "保持原背")}
        >
          原背景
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
            {item.name.replace(/^证件|^政务|^毕业|^形象/, "")}
          </button>
        ))}
      </div>

      <div className="edit-checks framing-flips-row">
        <label className="atelier-switch-row">
          <span>自动瞳孔水平摆正</span>
          <input
            type="checkbox"
            checked={autoStraighten}
            onChange={(event) => setAutoStraighten(event.target.checked)}
          />
        </label>
        <label className="atelier-switch-row">
          <span>冲印裁切引导线</span>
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
          {framingBusy ? "正在智能对齐双瞳…" : "智能瞳孔构图"}
        </button>
        <select
          aria-label="证件照导出格式"
          className="id-format-select"
          value={exportFormat}
          onChange={(event) => setExportFormat(event.target.value as IdPhotoExportFormat)}
        >
          <option value="jpg">JPG 冲印直出</option>
          <option value="png">PNG 无损</option>
        </select>
      </div>

      <div className="id-photo-export-row">
        <input
          type="text"
          aria-label="证件照导出目录"
          placeholder="独立输出目录（如 D:\exports\id_photos）"
          value={localOutputDir}
          onChange={(event) => setLocalOutputDir(event.target.value)}
        />
        {isTauri() && (
          <button
            type="button"
            className="btn btn-glass btn-xs"
            aria-label="浏览输出目录"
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
        {exportBusy ? "正在渲染 300DPI 精裁与排版…" : "导出 300DPI 证件照 + 冲印排版"}
      </button>

      {panelError && (
        <p className="id-photo-error" role="alert">
          {panelError}
        </p>
      )}

      {exportResult && (
        <div className="id-photo-result-card" role="status" aria-label="冲印排版导出结果">
          <div className="id-photo-result-head">
            <Sparkles size={12} aria-hidden="true" />
            <span>
              {exportResult.spec.name} · {exportResult.layout.sheet_name}（
              {exportResult.layout.columns}×{exportResult.layout.rows} = {exportResult.layout.photo_count} 张 ·{" "}
              {exportResult.layout.dpi} DPI）
            </span>
          </div>
          <img
            src={exportResult.sheet_preview}
            alt="300DPI 冲印排版预览图"
            className="id-photo-sheet-preview"
          />
          <div className="id-photo-result-paths">
            <small title={exportResult.single_output_path}>
              单张：{exportResult.single_output_path.split(/[\\/]/).pop()}
            </small>
            <small title={exportResult.sheet_output_path}>
              排版：{exportResult.sheet_output_path.split(/[\\/]/).pop()}
            </small>
          </div>
        </div>
      )}
    </div>
  );
}
