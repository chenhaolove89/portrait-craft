import { tr } from "../i18n";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, DragEvent, PointerEvent as ReactPointerEvent } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  BookOpen,
  Brush,
  Columns2,
  Contrast,
  Crop,
  Eye,
  FolderOpen,
  Hand,
  Image as ImageIcon,
  Layers2,
  MonitorCheck,
  MoveHorizontal,
  Palette,
  Pipette,
  RefreshCw,
  ScanFace,
  ShieldCheck,
  SplitSquareHorizontal,
  Sun,
  WandSparkles,
  Waves,
  X,
  Zap,
} from "lucide-react";
import { getPreviewUrl } from "../services/client";
import { isMacDesktop } from "../services/macPreviewTransport";
import { analyzeClippingPixels, formatSignedLab, srgbToLab } from "../services/colorMath";
import type { ClippingStats, PixelReadout } from "../services/colorMath";
import { renderSoftProofPixels, SOFT_PROOF_LABELS } from "../services/softProof";
import type { SoftProofMode, SoftProofStats } from "../services/softProof";
import { parseDroppedUriList } from "../services/fileDrop";
import { resolveBrushCanvasActive } from "../services/local";
import { isRecipeUnretouched } from "../services/presetStack";
import { computeDarkroomGpuDelta } from "../services/webglDarkroom";
import { maskForTool } from "../services/manualRepair";
import type { RepairEditorState } from "../services/manualRepair";
import { isNetworkOrDevicePath } from "../services/recipes";
import {
  clampPan,
  computeFitScale,
  computeMinCustomScale,
  computeVisibleCropRect,
  isCropContainedInRoi,
  resolveEffectiveScale,
  scheduleRoiRequest,
} from "../services/viewport";
import type { ViewportSize, ZoomMode } from "../services/viewport";
import type {
  BrushStroke,
  DodgeBurnStroke,
  EditPreview,
  Framing,
  FreqSepHighStroke,
  FreqSepLowStroke,
  FreqSepSoloView,
  LocalAdjustment,
  ManualLiquifyStroke,
  PreviewCropRect,
  RelightSettings,
  SourcePoint,
  WorkbenchRecipe,
} from "../types/api";
import { CropFloatingBar, CropStraightenOverlay } from "./CropStraightenOverlay";
import { DodgeBurnCanvas } from "./DodgeBurnCanvas";
import type { DodgeBurnEditorState } from "./DodgeBurnCanvas";
import { FrequencySeparationCanvas } from "./FrequencySeparationCanvas";
import type { FrequencySeparationEditorState } from "./FrequencySeparationCanvas";
import { LiquifyCanvas } from "./LiquifyCanvas";
import type { LiquifyEditorState } from "./LiquifyCanvas";
import { LocalGradientOverlay } from "./LocalGradientOverlay";
import { LocalInteractiveOverlay } from "./LocalInteractiveOverlay";
import { LocalMaskCanvas } from "./LocalMaskCanvas";
import type { LocalEditorState } from "./LocalBrushControls";
import { RelightGizmoOverlay } from "./RelightGizmoOverlay";
import { WebglDarkroomCanvas } from "./WebglDarkroomCanvas";

interface CenterViewportProps {
  sourcePath: string;
  editPreview: EditPreview | null;
  fitPreview: EditPreview | null;
  renderedFraming: Framing;
  previewBusy: boolean;
  previewCurrent: boolean;
  previewReady: boolean;
  stagedPreviewActive?: boolean;
  backendState?: "connecting" | "ready" | "offline";
  previewError?: string | null;
  onRetryBackend?: () => void;
  livePreview: boolean;
  onLivePreview: (enabled: boolean) => void;
  onPreview: () => void;
  zoomMode: ZoomMode;
  onZoomMode: (mode: ZoomMode) => void;
  holdingBefore: boolean;
  onHoldingBefore: (holding: boolean) => void;
  panKeyActive: boolean;
  onRequestRoi?: (cropRect: PreviewCropRect) => void | (() => void);
  onRequestSemanticMask?: () => void;
  onDropFiles: (paths: string[], rawFiles?: File[]) => void;
  isDraggingOver?: boolean;
  recipe: WorkbenchRecipe;
  renderedRecipe?: WorkbenchRecipe | null;
  localEditorState: LocalEditorState;
  showClothingMask: boolean;
  onLocalStroke: (layerId: string, stroke: BrushStroke) => void;
  repairEditor: RepairEditorState;
  onRepairStroke: (stroke: BrushStroke) => void;
  onPickCloneSource: (source: SourcePoint) => void;
  selectedFace: number | null;
  onSelectFace: (faceIndex: number) => void;
  onQuickToolAction?: (kind: "hand" | "heal" | "protect" | "dodge_burn" | "frequency_separation" | "local" | "crop" | "liquify" | "eyedropper") => void;
  cropMode?: boolean;
  draftFraming?: Framing;
  onDraftFramingChange?: (framing: Framing) => void;
  onConfirmCrop?: () => void;
  onCancelCrop?: () => void;
  onResetCrop?: () => void;
  liquifyState?: LiquifyEditorState;
  onLiquifyStroke?: (stroke: ManualLiquifyStroke) => void;
  onFreezeStroke?: (stroke: BrushStroke) => void;
  dodgeBurnState?: DodgeBurnEditorState;
  onDodgeBurnStroke?: (stroke: DodgeBurnStroke) => void;
  freqSepState?: FrequencySeparationEditorState;
  onFreqSepLowStroke?: (stroke: FreqSepLowStroke) => void;
  onFreqSepHighStroke?: (stroke: FreqSepHighStroke) => void;
  onFreqSepPickCloneSource?: (source: SourcePoint) => void;
  onFreqSepPickLowSample?: (sample: SourcePoint) => void;
  onFreqSepSoloView?: (view: FreqSepSoloView) => void;
  onLocalUpdateLayer?: (layer: LocalAdjustment, commit: boolean, label: string) => void;
  wbEyedropperActive?: boolean;
  onSampleWhiteBalance?: (point: SourcePoint) => void;
  clippingWarning?: boolean;
  onToggleClippingWarning?: () => void;
  softProofMode?: SoftProofMode;
  onChangeSoftProofMode?: (mode: SoftProofMode) => void;
  gamutWarning?: boolean;
  onToggleGamutWarning?: () => void;
  referencePath?: string | null;
  onChangeReferencePath?: (path: string | null) => void;
  onPickRangeColor?: (point: SourcePoint, fullResolutionRoi: boolean) => void;
  relightGizmoVisible?: boolean;
  onToggleRelightGizmo?: (visible: boolean) => void;
  onUpdateRelight?: (next: RelightSettings, commit: boolean, label: string) => void;
  onNotice?: (message: string) => void;
}

type ComparisonView = "after" | "split" | "compare" | "reference" | "before";

function LocalMaskOverlay({ src, detail, rect }: {
  src: string;
  detail: string | null;
  rect?: [number, number, number, number];
}) {
  const [loaded, setLoaded] = useState<string | null>(null);
  useEffect(() => {
    if (!detail) setLoaded(null);
  }, [detail]);
  const available = Boolean(detail && rect && loaded === detail);
  const [x, y, width, height] = rect ?? [0, 0, 0, 0];
  const left = `${100 * x}%`;
  const top = `${100 * y}%`;
  const right = `${100 * (x + width)}%`;
  const bottom = `${100 * (y + height)}%`;
  // Leave the fit mask intact until the new tile loads. Inside the tile
  // replace it completely, including pixels whose new alpha is zero.
  const clipPath = available
    ? `polygon(evenodd, 0 0, 100% 0, 100% 100%, 0 100%, 0 0, ${left} ${top}, ${right} ${top}, ${right} ${bottom}, ${left} ${bottom}, ${left} ${top})`
    : undefined;
  return (
    <>
      <img src={src} alt={tr("centerViewport.compositeMaskPreview")} className="clothing-mask-overlay" style={{ clipPath }} />
      {detail && rect && (
        <img
          key={detail}
          src={detail}
          alt=""
          className="clothing-mask-overlay"
          style={{ left, top, width: `${width * 100}%`, height: `${height * 100}%`, visibility: available ? "visible" : "hidden" }}
          onLoad={() => setLoaded(detail)}
          onError={() => setLoaded(null)}
        />
      )}
    </>
  );
}

export function CenterViewport({
  sourcePath,
  editPreview,
  fitPreview,
  renderedFraming,
  previewBusy,
  previewCurrent,
  previewReady,
  stagedPreviewActive,
  backendState = "ready",
  previewError = null,
  onRetryBackend,
  livePreview,
  onLivePreview,
  onPreview,
  zoomMode,
  onZoomMode,
  holdingBefore,
  onHoldingBefore,
  panKeyActive,
  onRequestRoi,
  onRequestSemanticMask,
  onDropFiles,
  isDraggingOver = false,
  recipe,
  renderedRecipe = null,
  localEditorState,
  showClothingMask,
  onLocalStroke,
  repairEditor,
  onRepairStroke,
  onPickCloneSource,
  selectedFace,
  onSelectFace,
  onQuickToolAction,
  cropMode = false,
  draftFraming,
  onDraftFramingChange,
  onConfirmCrop,
  onCancelCrop,
  onResetCrop,
  liquifyState,
  onLiquifyStroke,
  onFreezeStroke,
  dodgeBurnState,
  onDodgeBurnStroke,
  freqSepState,
  onFreqSepLowStroke,
  onFreqSepHighStroke,
  onFreqSepPickCloneSource,
  onFreqSepPickLowSample,
  onFreqSepSoloView,
  onLocalUpdateLayer,
  wbEyedropperActive = false,
  onSampleWhiteBalance,
  clippingWarning = false,
  onToggleClippingWarning,
  softProofMode = "off",
  onChangeSoftProofMode,
  gamutWarning = false,
  onToggleGamutWarning,
  referencePath = null,
  onChangeReferencePath,
  onPickRangeColor,
  relightGizmoVisible = false,
  onToggleRelightGizmo,
  onUpdateRelight,
  onNotice,
}: CenterViewportProps) {
  const [view, setView] = useState<ComparisonView>("after");
  const [wipePercent, setWipePercent] = useState(50);
  const [isDraggingSplit, setIsDraggingSplit] = useState(false);
  const [splitDiffLevel, setSplitDiffLevel] = useState<"identical" | "subtle" | "visible" | null>(null);
  const [showFaceOverlay, setShowFaceOverlay] = useState(true);
  const [panToolLocked, setPanToolLocked] = useState(false);
  const [customScale, setCustomScale] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [domDragOver, setDomDragOver] = useState(false);
  const [refDragOver, setRefDragOver] = useState(false);
  const [refInputOpen, setRefInputOpen] = useState(false);
  const [refInputValue, setRefInputValue] = useState("");
  const [refLoadError, setRefLoadError] = useState(false);
  const [paneSize, setPaneSize] = useState<ViewportSize>({ width: 900, height: 640 });
  const [pixelReadout, setPixelReadout] = useState<PixelReadout | null>(null);
  const [clippingStats, setClippingStats] = useState<ClippingStats | null>(null);
  const [fullSoftProofStats, setFullSoftProofStats] = useState<SoftProofStats | null>(null);
  const [roiSoftProofStats, setRoiSoftProofStats] = useState<SoftProofStats | null>(null);
  const [roiSoftProofReady, setRoiSoftProofReady] = useState(false);
  const [sampleVersion, setSampleVersion] = useState(0);
  const [beforeSampleVersion, setBeforeSampleVersion] = useState(0);
  const [gpuLiveActive, setGpuLiveActive] = useState(false);

  const sampleCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sampleImageDataRef = useRef<ImageData | null>(null);
  const beforeSampleCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const beforeSampleImageDataRef = useRef<ImageData | null>(null);
  const hoverNormRef = useRef<[number, number] | null>(null);
  const clippingCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const softProofCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const roiSoftProofCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [paneElement, setPaneElement] = useState<HTMLDivElement | null>(null);
  const primaryPaneRef = useRef<HTMLDivElement | null>(null);
  const attachPrimaryPane = useCallback((node: HTMLDivElement | null) => {
    primaryPaneRef.current = node;
    setPaneElement((current) => (current === node ? current : node));
  }, []);
  const primaryWheelPaneRef = useRef<HTMLDivElement | null>(null);
  const compareWheelPaneRef = useRef<HTMLDivElement | null>(null);
  const splitWrapRef = useRef<HTMLDivElement>(null);
  const draggingSplit = useRef(false);
  const splitDragPointerIdRef = useRef<number | null>(null);
  const splitDragCaptureTargetRef = useRef<HTMLElement | null>(null);
  const panDragRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    origPanX: number;
    origPanY: number;
    captureTarget: HTMLElement | null;
    fromComparePane: boolean;
  } | null>(null);

  const basePreview = fitPreview ?? editPreview;
  // WebKit can wait for the first large MLX model for quite a while. Keep
  // the unedited thumbnail independent of rendered frames, masks and ROIs.
  const pendingSource = !basePreview && sourcePath && isMacDesktop() ? getPreviewUrl(sourcePath, 1200) : null;
  const [sourceFrame, setSourceFrame] = useState<{ url: string; size: [number, number] } | null>(null);
  const sourceSize = pendingSource && sourceFrame?.url === pendingSource ? sourceFrame.size : null;
  useEffect(() => {
    if (!pendingSource) setSourceFrame(null);
  }, [pendingSource]);
  const framedSize: [number, number] = useMemo(() => {
    if (editPreview?.framed_size && editPreview.framed_size[0] > 0) return editPreview.framed_size;
    if (fitPreview?.framed_size && fitPreview.framed_size[0] > 0) return fitPreview.framed_size;
    if (basePreview?.source_size && basePreview.source_size[0] > 0) return basePreview.source_size;
    return sourceSize ?? [1440, 960];
  }, [basePreview, editPreview, fitPreview, sourceSize]);

  useEffect(() => {
    setWipePercent(50);
    setPan({ x: 0, y: 0 });
    hoverNormRef.current = null;
    setPixelReadout(null);
  }, [sourcePath]);

  useEffect(() => {
    if (zoomMode === "fit") {
      setPan({ x: 0, y: 0 });
    }
  }, [zoomMode]);

  useEffect(() => {
    const node = paneElement;
    if (!node || typeof ResizeObserver === "undefined") return;
    const updateSize = () => {
      const rect = node.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setPaneSize({ width: rect.width, height: rect.height });
      }
    };
    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(node);
    return () => observer.disconnect();
  }, [paneElement]);

  const { tool } = repairEditor;
  const localLayer = recipe.adjustments.local_adjustments.find((layer) => layer.id === localEditorState.layerId);
  const localMaskType = localLayer?.mask_type ?? "brush";
  const localBrushRefine = Boolean(localEditorState.brushRefine && localMaskType !== "brush");
  const colorRangePickerActive = Boolean(
    localEditorState.colorRangePicker &&
    localLayer &&
    localLayer.range_mask?.mode === "color" &&
    !cropMode &&
    !wbEyedropperActive,
  );
  const cropActive = Boolean(cropMode && draftFraming && onDraftFramingChange && onConfirmCrop && onCancelCrop && onResetCrop);
  const eyedropperActive = Boolean(wbEyedropperActive && !cropActive);
  const liquifyActive = Boolean(liquifyState?.active && !cropActive && !eyedropperActive && !colorRangePickerActive);
  const dodgeBurnActive = Boolean(dodgeBurnState?.active && !cropActive && !eyedropperActive && !liquifyActive && !colorRangePickerActive);
  const freqSepActive = Boolean(freqSepState?.active && !cropActive && !eyedropperActive && !liquifyActive && !dodgeBurnActive && !colorRangePickerActive);
  const localActive = localEditorState.toolActive && !!localLayer && !cropActive && !liquifyActive && !dodgeBurnActive && !freqSepActive && !eyedropperActive;
  const mask = maskForTool(tool);
  const repairActive = tool !== null && !cropActive && !liquifyActive && !dodgeBurnActive && !freqSepActive && !eyedropperActive && !colorRangePickerActive;
  const hairline = recipe.adjustments.facial_details.flyaway_removal;
  const repairCount = mask
    ? (recipe.adjustments.mask_corrections[mask]?.length ?? 0)
    : recipe.adjustments.repairs.length;
  const relightSettings = recipe.adjustments.relight;
  const relightGizmoActive = Boolean(
    relightGizmoVisible &&
    onUpdateRelight &&
    relightSettings &&
    relightSettings.preset !== "none" &&
    !cropActive &&
    !eyedropperActive &&
    !colorRangePickerActive &&
    !liquifyActive &&
    !dodgeBurnActive &&
    !freqSepActive &&
    !repairActive &&
    !localActive,
  );
  const canRepair = repairActive && repairCount < 64 &&
    (!mask || mask === "protect" || !!basePreview?.faces) &&
    (mask !== "hairline" || (hairline.enabled && hairline.strength > 0));

  useEffect(() => {
    if (localActive || tool || cropActive || liquifyActive || dodgeBurnActive || freqSepActive || eyedropperActive || colorRangePickerActive || relightGizmoActive) {
      setView((current) => (current === "reference" ? current : "after"));
      setPanToolLocked(false);
    }
  }, [colorRangePickerActive, cropActive, dodgeBurnActive, eyedropperActive, freqSepActive, liquifyActive, localActive, relightGizmoActive, tool]);

  const fitScale = useMemo(() => computeFitScale(framedSize, paneSize), [framedSize, paneSize]);
  const effectiveScale = useMemo(
    () => resolveEffectiveScale(zoomMode, customScale, framedSize, paneSize),
    [customScale, framedSize, paneSize, zoomMode],
  );
  const clampedPan = useMemo(
    () => clampPan(pan.x, pan.y, framedSize, effectiveScale, paneSize),
    [effectiveScale, framedSize, pan.x, pan.y, paneSize],
  );
  const visibleCropRect = useMemo(
    () => computeVisibleCropRect(framedSize, paneSize, effectiveScale, clampedPan.panX, clampedPan.panY),
    [clampedPan.panX, clampedPan.panY, effectiveScale, framedSize, paneSize],
  );

  const highResActive = zoomMode === "100" || zoomMode === "200" || (zoomMode === "custom" && effectiveScale >= Math.max(0.62, fitScale * 1.45));
  const roiMaskLayerId = localActive && localLayer && basePreview?.local_mask_layer_id === localLayer.id
    ? localLayer.id
    : null;
  const roiMaskSrc = highResActive && editPreview?.full_resolution_roi && editPreview.roi_box &&
    roiMaskLayerId && editPreview.roi_local_mask?.layerId === roiMaskLayerId
    ? editPreview.roi_local_mask.src
    : null;
  const roiReady = Boolean(
    editPreview?.full_resolution_roi &&
      editPreview.roi_box &&
      (!roiMaskLayerId || roiMaskSrc) &&
      isCropContainedInRoi(visibleCropRect, framedSize, editPreview.roi_box),
  );

  const hasStagedPreview = stagedPreviewActive ?? (previewCurrent && !previewBusy && !previewReady);

  const [roiRetryTick, setRoiRetryTick] = useState(0);

  const handleRetryPreview = () => {
    setRoiRetryTick((tick) => tick + 1);
    onPreview();
  };

  const handleRetryBackend = () => {
    setRoiRetryTick((tick) => tick + 1);
    onRetryBackend?.();
  };

  // Keep the same request through unrelated renders and small pan movements.
  // The editor stays mounted behind the library, where onRequestRoi is absent.
  const requestRoiRef = useRef({ onRequestRoi, visibleCropRect });
  requestRoiRef.current = { onRequestRoi, visibleCropRect };
  const needsRoi = Boolean(
    onRequestRoi && sourcePath && highResActive && basePreview && previewCurrent &&
    !hasStagedPreview && !cropActive && !previewError && !roiReady,
  );
  const cropKey = needsRoi ? [
    visibleCropRect.x, visibleCropRect.y, visibleCropRect.width, visibleCropRect.height,
  ].map((v) => Math.round(v * 200)).join(",") : null;
  useEffect(() => {
    if (!cropKey) return;
    return scheduleRoiRequest(() => {
      const latest = requestRoiRef.current;
      return latest.onRequestRoi?.(latest.visibleCropRect);
    });
  }, [basePreview?.after, cropKey, roiMaskLayerId, roiRetryTick, sourcePath, zoomMode]);

  const effectiveView = holdingBefore && basePreview ? "before" : view;
  const showingBefore = !basePreview || effectiveView === "before";
  const comparing = !!basePreview && effectiveView === "compare";
  const referencing = effectiveView === "reference";
  const splitting = !!basePreview && effectiveView === "split";

  const fallbackSource = pendingSource ?? (sourcePath ? getPreviewUrl(sourcePath) : null);
  const baseBeforeSrc = basePreview?.before ?? fallbackSource;
  const baseAfterSrc = basePreview?.after ?? fallbackSource;
  const inspectedSrc = showingBefore ? baseBeforeSrc : baseAfterSrc;
  const activeRoiBox = editPreview?.full_resolution_roi ? editPreview.roi_box : null;
  const safeReferenceUrl = useMemo(() => {
    if (!referencePath || isNetworkOrDevicePath(referencePath)) return null;
    return getPreviewUrl(referencePath, 1800);
  }, [referencePath]);

  useEffect(() => {
    setRefLoadError(false);
  }, [referencePath]);

  // Decode currently inspected preview into a lightweight offscreen buffer for Lab readout & clipping warning.
  useEffect(() => {
    sampleImageDataRef.current = null;
    setSampleVersion((v) => v + 1);
    if (!inspectedSrc || typeof document === "undefined") {
      setClippingStats(null);
      setFullSoftProofStats(null);
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      const nw = img.naturalWidth;
      const nh = img.naturalHeight;
      if (nw <= 0 || nh <= 0) {
        sampleImageDataRef.current = null;
        setClippingStats(null);
        setFullSoftProofStats(null);
        setSampleVersion((v) => v + 1);
        return;
      }
      const maxDim = 960;
      const scale = Math.min(1, maxDim / Math.max(nw, nh));
      const sw = Math.max(1, Math.round(nw * scale));
      const sh = Math.max(1, Math.round(nh * scale));
      const canvas = sampleCanvasRef.current ?? document.createElement("canvas");
      sampleCanvasRef.current = canvas;
      canvas.width = sw;
      canvas.height = sh;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) {
        sampleImageDataRef.current = null;
        setClippingStats(null);
        setFullSoftProofStats(null);
        setSampleVersion((v) => v + 1);
        return;
      }
      ctx.drawImage(img, 0, 0, sw, sh);
      try {
        sampleImageDataRef.current = ctx.getImageData(0, 0, sw, sh);
        setSampleVersion((v) => v + 1);
      } catch {
        sampleImageDataRef.current = null;
        setClippingStats(null);
        setFullSoftProofStats(null);
        setSampleVersion((v) => v + 1);
      }
    };
    img.onerror = () => {
      if (!cancelled) {
        sampleImageDataRef.current = null;
        setClippingStats(null);
        setFullSoftProofStats(null);
        setSampleVersion((v) => v + 1);
      }
    };
    img.src = inspectedSrc;
    return () => {
      cancelled = true;
    };
  }, [inspectedSrc]);

  // Keep a lightweight offscreen sample of the before image while split-curtain is active so hover RGB/Lab matches each side.
  useEffect(() => {
    beforeSampleImageDataRef.current = null;
    setBeforeSampleVersion((v) => v + 1);
    if (!splitting || !baseBeforeSrc || typeof document === "undefined") return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      const nw = img.naturalWidth;
      const nh = img.naturalHeight;
      if (nw <= 0 || nh <= 0) {
        beforeSampleImageDataRef.current = null;
        setBeforeSampleVersion((v) => v + 1);
        return;
      }
      const maxDim = 960;
      const scale = Math.min(1, maxDim / Math.max(nw, nh));
      const sw = Math.max(1, Math.round(nw * scale));
      const sh = Math.max(1, Math.round(nh * scale));
      const canvas = beforeSampleCanvasRef.current ?? document.createElement("canvas");
      beforeSampleCanvasRef.current = canvas;
      canvas.width = sw;
      canvas.height = sh;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) {
        beforeSampleImageDataRef.current = null;
        setBeforeSampleVersion((v) => v + 1);
        return;
      }
      ctx.drawImage(img, 0, 0, sw, sh);
      try {
        beforeSampleImageDataRef.current = ctx.getImageData(0, 0, sw, sh);
      } catch {
        beforeSampleImageDataRef.current = null;
      }
      setBeforeSampleVersion((v) => v + 1);
    };
    img.onerror = () => {
      if (!cancelled) {
        beforeSampleImageDataRef.current = null;
        setBeforeSampleVersion((v) => v + 1);
      }
    };
    img.src = baseBeforeSrc;
    return () => {
      cancelled = true;
    };
  }, [baseBeforeSrc, splitting]);

  // Paint highlight/shadow clipping overlay canvas whenever clippingWarning, view mode, or sampled image updates.
  useEffect(() => {
    const overlay = clippingCanvasRef.current;
    const srcData = sampleImageDataRef.current;
    if (!clippingWarning || !overlay || !srcData) {
      if (overlay) {
        const ctx = overlay.getContext("2d");
        ctx?.clearRect(0, 0, overlay.width, overlay.height);
      }
      setClippingStats(null);
      return;
    }
    overlay.width = srcData.width;
    overlay.height = srcData.height;
    const ctx = overlay.getContext("2d");
    if (!ctx) return;
    const out = ctx.createImageData(srcData.width, srcData.height);
    const stats = analyzeClippingPixels(srcData.data, out.data);
    ctx.putImageData(out, 0, 0);
    setClippingStats(stats);
  }, [clippingWarning, effectiveView, sampleVersion, splitting]);

  const softProofActive = softProofMode !== "off" || gamutWarning;
  const useRoiSoftProof = Boolean(
    softProofActive &&
    softProofMode !== "off" &&
    highResActive &&
    activeRoiBox &&
    editPreview?.after &&
    !showingBefore,
  );
  const roiSoftProofSrc = useRoiSoftProof ? (editPreview?.after ?? null) : null;
  const softProofStats = softProofActive
    ? (useRoiSoftProof && roiSoftProofReady
        ? (roiSoftProofStats ?? fullSoftProofStats)
        : fullSoftProofStats)
    : null;

  // Paint full-frame ICC Soft Proofing simulation and/or Out-of-Gamut fluorescent warning canvas.
  useEffect(() => {
    const overlay = softProofCanvasRef.current;
    if (!softProofActive || !overlay) {
      if (overlay) {
        const ctx = overlay.getContext("2d");
        ctx?.clearRect(0, 0, overlay.width, overlay.height);
      }
      if (!softProofActive) setFullSoftProofStats(null);
      return;
    }

    const srcData = sampleImageDataRef.current;
    if (!srcData) {
      const ctx = overlay.getContext("2d");
      ctx?.clearRect(0, 0, overlay.width, overlay.height);
      setFullSoftProofStats(null);
      return;
    }
    overlay.width = srcData.width;
    overlay.height = srcData.height;
    const ctx = overlay.getContext("2d");
    if (!ctx) return;
    const out = ctx.createImageData(srcData.width, srcData.height);
    const stats = renderSoftProofPixels(srcData.data, out.data, {
      mode: softProofMode,
      gamutWarning,
    });
    ctx.putImageData(out, 0, 0);
    setFullSoftProofStats(stats);
  }, [effectiveView, gamutWarning, sampleVersion, softProofActive, softProofMode, splitting, useRoiSoftProof]);

  // Paint optional high-resolution ROI ICC Soft Proofing overlay on top of the full-frame canvas.
  useEffect(() => {
    setRoiSoftProofReady(false);
    setRoiSoftProofStats(null);
    const target = roiSoftProofCanvasRef.current;
    if (target) {
      const tctx = target.getContext("2d");
      tctx?.clearRect(0, 0, target.width, target.height);
    }
    if (!roiSoftProofSrc || typeof document === "undefined") {
      return undefined;
    }

    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      const canvas = roiSoftProofCanvasRef.current;
      if (!canvas) return;
      const nw = img.naturalWidth;
      const nh = img.naturalHeight;
      if (nw <= 0 || nh <= 0) {
        setRoiSoftProofReady(false);
        setRoiSoftProofStats(null);
        return;
      }
      const maxDim = 1600;
      const scale = Math.min(1, maxDim / Math.max(nw, nh));
      const sw = Math.max(1, Math.round(nw * scale));
      const sh = Math.max(1, Math.round(nh * scale));
      const scratch = document.createElement("canvas");
      scratch.width = sw;
      scratch.height = sh;
      const sctx = scratch.getContext("2d", { willReadFrequently: true });
      if (!sctx) {
        setRoiSoftProofReady(false);
        setRoiSoftProofStats(null);
        return;
      }
      sctx.drawImage(img, 0, 0, sw, sh);
      try {
        const roiData = sctx.getImageData(0, 0, sw, sh);
        canvas.width = sw;
        canvas.height = sh;
        const cctx = canvas.getContext("2d");
        if (!cctx) {
          setRoiSoftProofReady(false);
          setRoiSoftProofStats(null);
          return;
        }
        const out = cctx.createImageData(sw, sh);
        const stats = renderSoftProofPixels(roiData.data, out.data, {
          mode: softProofMode,
          gamutWarning,
        });
        cctx.putImageData(out, 0, 0);
        setRoiSoftProofReady(true);
        setRoiSoftProofStats(stats);
      } catch {
        setRoiSoftProofReady(false);
        setRoiSoftProofStats(null);
      }
    };
    img.onerror = () => {
      if (!cancelled) {
        setRoiSoftProofReady(false);
        setRoiSoftProofStats(null);
      }
    };
    img.src = roiSoftProofSrc;
    return () => {
      cancelled = true;
    };
  }, [effectiveView, gamutWarning, roiSoftProofSrc, softProofMode, splitting]);

  const samplePixelAtNormalized = useCallback((nx: number, ny: number, useBefore = false): PixelReadout | null => {
    const imgData = useBefore ? (beforeSampleImageDataRef.current ?? sampleImageDataRef.current) : sampleImageDataRef.current;
    if (!imgData || imgData.width <= 0 || imgData.height <= 0) return null;
    const px = Math.max(0, Math.min(imgData.width - 1, Math.round(nx * (imgData.width - 1))));
    const py = Math.max(0, Math.min(imgData.height - 1, Math.round(ny * (imgData.height - 1))));
    const offset = (py * imgData.width + px) * 4;
    const r = imgData.data[offset];
    const g = imgData.data[offset + 1];
    const b = imgData.data[offset + 2];
    return {
      r,
      g,
      b,
      lab: srgbToLab(r, g, b),
      normX: nx,
      normY: ny,
    };
  }, []);

  const handleStageHoverMove = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = (event.clientX - rect.left) / rect.width;
    const ny = (event.clientY - rect.top) / rect.height;
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) {
      hoverNormRef.current = null;
      setPixelReadout(null);
      return;
    }
    hoverNormRef.current = [nx, ny];
    const useBeforeSide = splitting && nx * 100 < wipePercent;
    setPixelReadout(samplePixelAtNormalized(nx, ny, useBeforeSide));
  }, [samplePixelAtNormalized, splitting, wipePercent]);

  useEffect(() => {
    const hovered = hoverNormRef.current;
    if (!hovered || !sampleImageDataRef.current) {
      setPixelReadout(null);
      return;
    }
    const [nx, ny] = hovered;
    setPixelReadout(samplePixelAtNormalized(nx, ny, splitting && nx * 100 < wipePercent));
  }, [sampleVersion, beforeSampleVersion, splitting, wipePercent, samplePixelAtNormalized]);

  const assignReferencePath = useCallback((rawPath: string) => {
    const cleaned = rawPath.trim().replace(/^"(.*)"$/, "$1");
    if (!cleaned) return;
    if (isNetworkOrDevicePath(cleaned)) {
      onNotice?.(tr("centerViewport.networkAndDevicePathsAreBlocked"));
      return;
    }
    onChangeReferencePath?.(cleaned);
    setRefInputOpen(false);
    setRefInputValue("");
  }, [onChangeReferencePath, onNotice]);

  const handlePickReferenceFile = useCallback(async () => {
    if (isTauri()) {
      try {
        const picked = await openDialog({
          title: tr("centerViewport.chooseAReference"),
          directory: false,
          multiple: false,
          filters: [
            {
              name: tr("centerViewport.imageFiles"),
              extensions: ["jpg", "jpeg", "png", "webp", "tif", "tiff", "heic", "heif", "dng", "arw", "cr2", "cr3", "nef", "raf", "orf", "rw2"],
            },
          ],
        });
        if (typeof picked === "string" && picked) {
          assignReferencePath(picked);
        }
        return;
      } catch (error) {
        onNotice?.(error instanceof Error ? error.message : tr("centerViewport.couldNotOpenTheReferencePicker"));
      }
    }
    setRefInputValue(referencePath ?? "");
    setRefInputOpen(true);
  }, [assignReferencePath, onNotice, referencePath]);

  const handleReferenceDrop = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setRefDragOver(false);
    const paths: string[] = [];
    const files = Array.from(event.dataTransfer.files ?? []);
    for (const file of files) {
      const withPath = (file as File & { path?: string }).path;
      if (withPath) paths.push(withPath);
    }
    const uriList = event.dataTransfer.getData("text/uri-list") || event.dataTransfer.getData("text/plain");
    if (paths.length === 0 && uriList) {
      paths.push(...parseDroppedUriList(uriList));
    }
    if (paths.length > 0) {
      assignReferencePath(paths[0]);
    } else if (files.length > 0) {
      onNotice?.(tr("centerViewport.yourBrowserHidesLocalPathsUse"));
    }
  }, [assignReferencePath, onNotice]);

  const dispW = Math.max(1, Math.round(framedSize[0] * effectiveScale));
  const dispH = Math.max(1, Math.round(framedSize[1] * effectiveScale));
  const stageTransformStyle: CSSProperties = {
    width: `${dispW}px`,
    height: `${dispH}px`,
    transform: `translate3d(${Math.round(clampedPan.panX)}px, ${Math.round(clampedPan.panY)}px, 0)`,
  };
  const roiOverlayStyle: CSSProperties | null = activeRoiBox
    ? {
        left: `${(activeRoiBox[0] / framedSize[0]) * 100}%`,
        top: `${(activeRoiBox[1] / framedSize[1]) * 100}%`,
        width: `${(activeRoiBox[2] / framedSize[0]) * 100}%`,
        height: `${(activeRoiBox[3] / framedSize[1]) * 100}%`,
      }
    : null;
  const roiUvRect: [number, number, number, number] | undefined = activeRoiBox
    ? [
        activeRoiBox[0] / framedSize[0],
        activeRoiBox[1] / framedSize[1],
        activeRoiBox[2] / framedSize[0],
        activeRoiBox[3] / framedSize[1],
      ]
    : undefined;
  const semanticMaskSrc = fitPreview?.semantic_mask ?? editPreview?.semantic_mask ?? null;
  const activeLocalMaskSrc =
    basePreview?.local_mask && basePreview.local_mask_layer_id
      ? basePreview.local_mask
      : null;
  const activeLocalMaskLayerId =
    basePreview?.local_mask && basePreview.local_mask_layer_id
      ? basePreview.local_mask_layer_id
      : null;
  const canRequestSemanticMask = Boolean(fitPreview?.semantic_mask_key && onRequestSemanticMask);
  const creativeLutB64 = basePreview?.active_lut_3d_b64 ?? fitPreview?.active_lut_3d_b64 ?? null;
  const creativeLutAssetId = basePreview?.active_lut_asset_id ?? fitPreview?.active_lut_asset_id ?? null;
  const cmLutB64 = basePreview?.active_color_match_lut_b64 ?? fitPreview?.active_color_match_lut_b64 ?? null;
  const cmLutKey = basePreview?.active_color_match_key ?? fitPreview?.active_color_match_key ?? null;
  const cmMaskSrc = basePreview?.active_color_match_mask ?? null;
  const needsPhotoSkin = Boolean(renderedRecipe?.color_match?.protect_skin && basePreview?.faces);
  const desiredGpuDelta = useMemo(
    () =>
      computeDarkroomGpuDelta(recipe, renderedRecipe, {
        disabled:
          hasStagedPreview ||
          cropActive ||
          Boolean(previewError) ||
          (freqSepState?.soloView ?? "composite") !== "composite",
        hasSemanticMask: Boolean(semanticMaskSrc) || canRequestSemanticMask,
        hasLocalMask: Boolean(activeLocalMaskSrc),
        hasBeforeImage: Boolean(baseBeforeSrc),
        faceDiagnostics: basePreview?.face_diagnostics ?? fitPreview?.face_diagnostics,
        localMaskLayerId: activeLocalMaskLayerId,
        hasCreativeLut3D: Boolean(creativeLutB64),
        creativeLutAssetId,
        hasColorMatchLut3D: Boolean(cmLutB64 && (!needsPhotoSkin || cmMaskSrc)),
        hasColorMatchMask: Boolean(cmMaskSrc),
        colorMatchKey: cmLutKey,
      }),
    [
      activeLocalMaskLayerId,
      activeLocalMaskSrc,
      baseBeforeSrc,
      basePreview?.face_diagnostics,
      fitPreview?.face_diagnostics,
      canRequestSemanticMask,
      cmLutB64,
      cmLutKey,
      cmMaskSrc,
      needsPhotoSkin,
      creativeLutAssetId,
      creativeLutB64,
      cropActive,
      freqSepState?.soloView,
      hasStagedPreview,
      previewError,
      recipe,
      renderedRecipe,
      semanticMaskSrc,
    ],
  );
  const waitingForSemanticMask = !semanticMaskSrc && canRequestSemanticMask &&
    Boolean(desiredGpuDelta?.needsSemanticMask || desiredGpuDelta?.retouchDelta?.useSemanticMask);
  const gpuDelta = waitingForSemanticMask ? null : desiredGpuDelta;
  const gpuMaskSrc = gpuDelta?.usesColorMatchMask ? cmMaskSrc : activeLocalMaskSrc ?? cmMaskSrc;
  const gpuRoiMaskSrc = gpuDelta?.usesColorMatchMask ? null : roiMaskSrc;
  useEffect(() => {
    if (waitingForSemanticMask) onRequestSemanticMask?.();
  }, [onRequestSemanticMask, waitingForSemanticMask]);

  const recipeUnretouched = useMemo(() => isRecipeUnretouched(recipe), [recipe]);

  // Measure whether the rendered before/after pair has a noticeable visual difference when split-curtain is open,
  // so users never mistake an untouched or ultra-subtle default look for a stalled backend or frozen curtain.
  useEffect(() => {
    if (!splitting || !baseBeforeSrc || !baseAfterSrc || typeof document === "undefined") {
      setSplitDiffLevel(null);
      return;
    }
    if (baseBeforeSrc === baseAfterSrc) {
      setSplitDiffLevel("identical");
      return;
    }
    let cancelled = false;
    const loadImg = (src: string) =>
      new Promise<HTMLImageElement | null>((resolve) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => resolve(img);
        img.onerror = () => resolve(null);
        img.src = src;
      });
    void Promise.all([loadImg(baseBeforeSrc), loadImg(baseAfterSrc)]).then(([beforeImg, afterImg]) => {
      if (cancelled) return;
      if (!beforeImg || !afterImg) {
        setSplitDiffLevel(null);
        return;
      }
      try {
        const size = 64;
        const canvas = document.createElement("canvas");
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) {
          setSplitDiffLevel(null);
          return;
        }
        ctx.drawImage(beforeImg, 0, 0, size, size);
        const beforeData = ctx.getImageData(0, 0, size, size).data;
        ctx.clearRect(0, 0, size, size);
        ctx.drawImage(afterImg, 0, 0, size, size);
        const afterData = ctx.getImageData(0, 0, size, size).data;
        let totalAbs = 0;
        let maxDiff = 0;
        const pixels = size * size;
        for (let i = 0; i < beforeData.length; i += 4) {
          const dr = Math.abs(beforeData[i] - afterData[i]);
          const dg = Math.abs(beforeData[i + 1] - afterData[i + 1]);
          const db = Math.abs(beforeData[i + 2] - afterData[i + 2]);
          const d = (dr + dg + db) / 3;
          totalAbs += d;
          if (dr > maxDiff) maxDiff = dr;
          if (dg > maxDiff) maxDiff = dg;
          if (db > maxDiff) maxDiff = db;
        }
        const meanAbs = totalAbs / Math.max(1, pixels);
        if (meanAbs < 0.35 && maxDiff < 3) {
          setSplitDiffLevel("identical");
        } else if (meanAbs < 2.6 && maxDiff < 24) {
          setSplitDiffLevel("subtle");
        } else {
          setSplitDiffLevel("visible");
        }
      } catch {
        setSplitDiffLevel(null);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [baseAfterSrc, baseBeforeSrc, splitting]);

  const updateWipeFromClientX = useCallback((clientX: number) => {
    const rect = splitWrapRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    setWipePercent(pct);
  }, []);

  const endSplitDrag = useCallback((pointerId?: number) => {
    if (!draggingSplit.current) return;
    if (
      pointerId !== undefined &&
      splitDragPointerIdRef.current !== null &&
      splitDragPointerIdRef.current !== pointerId
    ) {
      return;
    }
    draggingSplit.current = false;
    const activeId = splitDragPointerIdRef.current;
    const captureTarget = splitDragCaptureTargetRef.current;
    splitDragPointerIdRef.current = null;
    splitDragCaptureTargetRef.current = null;
    setIsDraggingSplit(false);
    if (captureTarget && activeId !== null) {
      try {
        if (captureTarget.hasPointerCapture(activeId)) {
          captureTarget.releasePointerCapture(activeId);
        }
      } catch {
        // Ignore release errors when pointer was already canceled or node unmounted
      }
    }
  }, []);

  useEffect(() => {
    if (!isDraggingSplit || typeof window === "undefined") return;
    const onWindowPointerMove = (event: PointerEvent) => {
      if (!draggingSplit.current) return;
      if (splitDragPointerIdRef.current !== null && event.pointerId !== splitDragPointerIdRef.current) return;
      updateWipeFromClientX(event.clientX);
    };
    const onWindowPointerEnd = (event: PointerEvent) => {
      endSplitDrag(event.pointerId);
    };
    const onWindowBlur = () => {
      endSplitDrag();
    };
    window.addEventListener("pointermove", onWindowPointerMove);
    window.addEventListener("pointerup", onWindowPointerEnd);
    window.addEventListener("pointercancel", onWindowPointerEnd);
    window.addEventListener("blur", onWindowBlur);
    return () => {
      window.removeEventListener("pointermove", onWindowPointerMove);
      window.removeEventListener("pointerup", onWindowPointerEnd);
      window.removeEventListener("pointercancel", onWindowPointerEnd);
      window.removeEventListener("blur", onWindowBlur);
    };
  }, [endSplitDrag, isDraggingSplit, updateWipeFromClientX]);

  useEffect(() => {
    if (!splitting && draggingSplit.current) {
      endSplitDrag();
    }
  }, [endSplitDrag, splitting]);

  function startSplitDrag(event: ReactPointerEvent<HTMLElement>, allowWhenPanLocked = false) {
    if (event.button !== 0) return;
    if (draggingSplit.current || !event.isPrimary) return;
    if (panKeyActive) return;
    if (!allowWhenPanLocked && panToolLocked) return;
    event.preventDefault();
    event.stopPropagation();
    draggingSplit.current = true;
    splitDragPointerIdRef.current = event.pointerId;
    splitDragCaptureTargetRef.current = event.currentTarget;
    setIsDraggingSplit(true);
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Window-level pointermove/pointerup fallback handles dragging seamlessly
    }
    updateWipeFromClientX(event.clientX);
  }

  function handleSplitPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    startSplitDrag(event, false);
  }

  function handleSplitPointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    if (!draggingSplit.current) return;
    if (splitDragPointerIdRef.current !== null && event.pointerId !== splitDragPointerIdRef.current) return;
    updateWipeFromClientX(event.clientX);
  }

  function handleSplitPointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    endSplitDrag(event.pointerId);
  }

  const handlePaneWheelLatestRef = useRef<(event: WheelEvent, paneNode: HTMLDivElement) => void>(() => {});
  handlePaneWheelLatestRef.current = (event: WheelEvent, paneNode: HTMLDivElement) => {
    if (!sourcePath || !basePreview) return;
    if ((event.target as HTMLElement | null)?.closest(".relight-light-handle")) return;
    event.preventDefault();
    const boundsNode = paneNode.querySelector<HTMLElement>(".viewer-safe-bounds") ?? paneNode;
    const rect = boundsNode.getBoundingClientRect();
    const pointerX = event.clientX - (rect.left + rect.width * 0.5);
    const pointerY = event.clientY - (rect.top + rect.height * 0.5);
    const factor = Math.exp(-event.deltaY * 0.0014);
    const minScale = computeMinCustomScale(framedSize, paneSize);
    const nextScale = Math.max(minScale, Math.min(4, effectiveScale * factor));
    const ratio = nextScale / effectiveScale;
    const nextPanX = pointerX - (pointerX - clampedPan.panX) * ratio;
    const nextPanY = pointerY - (pointerY - clampedPan.panY) * ratio;

    if (Math.abs(nextScale - fitScale) / Math.max(0.05, fitScale) < 0.04 && factor < 1) {
      onZoomMode("fit");
      setPan({ x: 0, y: 0 });
    } else {
      onZoomMode("custom");
      setCustomScale(nextScale);
      const bounded = clampPan(nextPanX, nextPanY, framedSize, nextScale, paneSize);
      setPan({ x: bounded.panX, y: bounded.panY });
    }
  };

  useEffect(() => {
    const nodes = [primaryWheelPaneRef.current, compareWheelPaneRef.current].filter(
      (node): node is HTMLDivElement => Boolean(node),
    );
    if (!nodes.length) return;
    const cleanups = nodes.map((node) => {
      const listener = (event: WheelEvent) => {
        handlePaneWheelLatestRef.current(event, node);
      };
      node.addEventListener("wheel", listener, { passive: false });
      return () => node.removeEventListener("wheel", listener);
    });
    return () => {
      cleanups.forEach((fn) => fn());
    };
  }, [comparing, sourcePath]);

  const effectivePanActive = panKeyActive || panToolLocked;
  const canDragPan = effectivePanActive || (zoomMode !== "fit" && !localActive && !repairActive && !cropActive && !liquifyActive && !dodgeBurnActive && !freqSepActive && !eyedropperActive && !colorRangePickerActive);

  const endPanDrag = useCallback((pointerId?: number) => {
    const drag = panDragRef.current;
    if (!drag) return;
    if (pointerId !== undefined && drag.pointerId !== pointerId) return;
    const target = drag.captureTarget;
    panDragRef.current = null;
    setIsPanning(false);
    if (target) {
      try {
        if (target.hasPointerCapture?.(drag.pointerId)) {
          target.releasePointerCapture(drag.pointerId);
        }
      } catch {
        // Ignore already-released capture.
      }
    }
  }, []);

  useEffect(() => {
    if (!isPanning || typeof window === "undefined") return;
    const onWindowPointerEnd = (event: PointerEvent) => {
      endPanDrag(event.pointerId);
    };
    const onWindowBlur = () => {
      endPanDrag();
    };
    window.addEventListener("pointerup", onWindowPointerEnd);
    window.addEventListener("pointercancel", onWindowPointerEnd);
    window.addEventListener("blur", onWindowBlur);
    return () => {
      window.removeEventListener("pointerup", onWindowPointerEnd);
      window.removeEventListener("pointercancel", onWindowPointerEnd);
      window.removeEventListener("blur", onWindowBlur);
    };
  }, [endPanDrag, isPanning]);

  useEffect(() => {
    endPanDrag();
  }, [endPanDrag, sourcePath]);

  useEffect(() => {
    if (!comparing && panDragRef.current?.fromComparePane) {
      endPanDrag();
    }
  }, [comparing, endPanDrag]);

  function handlePanePointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.button !== 0 && event.button !== 1) return;
    if (panDragRef.current || (event.pointerType === "touch" && !event.isPrimary)) return;
    const target = event.target as HTMLElement;
    if (target.closest("button, .split-divider, .floating-canvas-pill, .crop-floating-bar")) return;
    if (!effectivePanActive && event.button !== 1 && target.closest(".crop-overlay-stage, .local-gradient-overlay")) return;
    if (!canDragPan && event.button !== 1) return;
    if (splitting && !effectivePanActive && event.button === 0) return;
    event.preventDefault();
    panDragRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      origPanX: clampedPan.panX,
      origPanY: clampedPan.panY,
      captureTarget: event.currentTarget,
      fromComparePane: event.currentTarget === compareWheelPaneRef.current,
    };
    setIsPanning(true);
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
  }

  function handlePanePointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const drag = panDragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const nextX = drag.origPanX + (event.clientX - drag.startX);
    const nextY = drag.origPanY + (event.clientY - drag.startY);
    const bounded = clampPan(nextX, nextY, framedSize, effectiveScale, paneSize);
    setPan({ x: bounded.panX, y: bounded.panY });
  }

  function handlePanePointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    endPanDrag(event.pointerId);
  }

  function handleDrop(event: DragEvent<HTMLElement>) {
    event.preventDefault();
    setDomDragOver(false);
    const paths: string[] = [];
    const files = Array.from(event.dataTransfer.files ?? []);
    for (const file of files) {
      const withPath = (file as File & { path?: string }).path;
      if (withPath) paths.push(withPath);
    }
    const uriList = event.dataTransfer.getData("text/uri-list") || event.dataTransfer.getData("text/plain");
    if (paths.length === 0 && uriList) {
      paths.push(...parseDroppedUriList(uriList));
    }
    onDropFiles(paths, files);
  }

  const zoomPercent = Math.round(effectiveScale * 100);
  const showOverlayControls = !comparing && !showingBefore && !!basePreview && !hasStagedPreview;
  const hasBackendLocalMask = Boolean(
    basePreview?.local_mask && localLayer && basePreview.local_mask_layer_id === localLayer.id,
  );
  const renderedLocalLayer = renderedRecipe?.adjustments.local_adjustments.find(
    (item) => item.id === localLayer?.id,
  );
  const localMaskSig = (item: LocalAdjustment) => JSON.stringify([
    item.mask_type ?? "brush",
    item.invert === true,
    item.feather ?? 0,
    item.opacity,
    item.strokes,
    item.linear_gradient ?? null,
    item.radial_gradient ?? null,
    item.interactive_prompt ?? null,
    item.range_mask ?? null,
    item.modifiers ?? null,
  ]);
  const localMaskMatchesRendered = Boolean(
    hasBackendLocalMask && localLayer && (
      renderedRecipe == null
        ? previewCurrent
        : Boolean(renderedLocalLayer && localMaskSig(renderedLocalLayer) === localMaskSig(localLayer))
    ),
  );
  const isPureBrushLayer = Boolean(
    localLayer &&
    localMaskType === "brush" &&
    !localLayer.invert &&
    (!localLayer.range_mask || localLayer.range_mask.mode === "none") &&
    !(localLayer.modifiers && localLayer.modifiers.length > 0),
  );
  const canLiveReplaceLocalMask =
    isPureBrushLayer ||
    (!localBrushRefine &&
      (localMaskType === "interactive_ai" || localMaskType === "linear_gradient" || localMaskType === "radial_gradient"));
  const showBackendLocalMask = hasBackendLocalMask && (!canLiveReplaceLocalMask || localMaskMatchesRendered);
  const hasBackendProtectMask = Boolean(
    mask === "protect" && basePreview?.portrait_mask_target === "protect" && basePreview.portrait_mask,
  );
  const protectMaskMatchesRendered = Boolean(
    hasBackendProtectMask &&
      (renderedRecipe == null
        ? previewCurrent
        : JSON.stringify(renderedRecipe.adjustments.mask_corrections.protect ?? []) ===
          JSON.stringify(recipe.adjustments.mask_corrections.protect ?? [])),
  );
  const showBackendProtectMask = hasBackendProtectMask && protectMaskMatchesRendered;
  const liquifyModeLabel: Record<string, string> = {
    push: tr("centerViewport.warpBrush"),
    reconstruct: tr("centerViewport.reconstruct"),
    freeze_paint: tr("centerViewport.freeze"),
    freeze_erase: tr("centerViewport.thaw"),
  };
  const freqSepToolLabel: Record<string, string> = {
    mixer_smooth: tr("centerViewport.lowMixerBrush"),
    low_sample_paint: tr("centerViewport.lowSampleAndPaint"),
    high_clone: tr("centerViewport.highCloneAltToSample"),
    high_heal: tr("centerViewport.highSpotsAndFlyaways"),
  };
  const freqSepSoloLabel: Record<FreqSepSoloView, string> = {
    composite: "",
    low: " " + tr("centerViewport.lowOnly"),
    high: " " + tr("centerViewport.highOnly50Gray"),
  };
  const activeBrushLabel = cropActive
    ? null
    : colorRangePickerActive
      ? tr("centerViewport.colorRangeSampleATargetSuch")
      : eyedropperActive
        ? tr("centerViewport.whiteBalanceClickNeutralGrayOr")
        : liquifyActive && liquifyState
          ? tr("centerViewport.liquify", { value: liquifyModeLabel[liquifyState.mode] ?? tr("centerViewport.warp") })
          : dodgeBurnActive && dodgeBurnState
            ? tr("centerViewport.dodgeAndBurn", { value: dodgeBurnState.mode === "dodge" ? tr("centerViewport.dodge") : tr("centerViewport.burn"), value2: { shadows: tr("centerViewport.shadows"), midtones: tr("centerViewport.midtones"), highlights: tr("centerViewport.highlights") }[dodgeBurnState.range] })
            : freqSepActive && freqSepState
              ? tr("centerViewport.frequencySeparation", { value: freqSepToolLabel[freqSepState.tool] ?? tr("centerViewport.twoLayerRetouch"), freqSepSoloLabel: freqSepSoloLabel[freqSepState.soloView] })
              : repairActive
                ? ({ protect: tr("centerViewport.protectMolesAndMakeupFromAi"), heal: tr("centerViewport.heal"), clone: tr("centerViewport.cloneStamp"), skin: tr("centerViewport.skinMask"), hairline: tr("centerViewport.hairlineMask") }[tool!] ?? tr("centerViewport.repairTools"))
                : localActive
                  ? tr("centerViewport.localEdit", { value: localLayer?.name ?? tr("centerViewport.layer"), value2: localBrushRefine ? (localEditorState.brush.mode === "erase" ? tr("centerViewport.subtract") : tr("centerViewport.add")) : "" })
                  : null;

  function renderLayerStack(kind: "before" | "after") {
    const baseSrc = kind === "before" ? baseBeforeSrc : baseAfterSrc;
    const roiSrc = kind === "before" ? editPreview?.before : editPreview?.after;
    return (
      <>
        {baseSrc && (
          <img
            key={pendingSource ?? undefined}
            src={baseSrc}
            onLoad={pendingSource ? (event) => {
              const { naturalWidth, naturalHeight } = event.currentTarget;
              if (naturalWidth && naturalHeight) {
                setSourceFrame({ url: pendingSource, size: [naturalWidth, naturalHeight] });
              }
            } : undefined}
            alt={kind === "before" ? tr("centerViewport.originalPreview") : tr("centerViewport.retouchPreview")}
            className="viewer-photo viewer-base-photo"
            crossOrigin="anonymous"
            draggable={false}
          />
        )}
        {kind === "after" && baseSrc && (
          <WebglDarkroomCanvas
            baseSrc={baseSrc}
            beforeSrc={baseBeforeSrc}
            semanticMaskSrc={semanticMaskSrc}
            localMaskSrc={gpuMaskSrc}
            creativeLut3dB64={creativeLutB64}
            colorMatchLut3dB64={cmLutB64}
            delta={gpuDelta}
            refSize={framedSize}
            className="viewer-photo viewer-webgl-layer"
            onActiveChange={setGpuLiveActive}
          />
        )}
        {highResActive && activeRoiBox && roiSrc && roiOverlayStyle && (
          <>
            <img
              src={roiSrc}
              alt={kind === "before" ? tr("centerViewport.originalAt11") : tr("centerViewport.editedAt11")}
              className="viewer-roi-layer"
              style={roiOverlayStyle}
              crossOrigin="anonymous"
              draggable={false}
            />
            {kind === "after" && (
              <WebglDarkroomCanvas
                baseSrc={roiSrc}
                beforeSrc={editPreview?.before ?? null}
                semanticMaskSrc={semanticMaskSrc}
                localMaskSrc={gpuRoiMaskSrc ?? gpuMaskSrc}
                localMaskInRoi={Boolean(gpuRoiMaskSrc)}
                creativeLut3dB64={creativeLutB64}
                colorMatchLut3dB64={cmLutB64}
                delta={gpuDelta}
                uvRect={roiUvRect}
                refSize={framedSize}
                className="viewer-roi-layer viewer-roi-webgl-layer"
                style={roiOverlayStyle}
              />
            )}
          </>
        )}
      </>
    );
  }

  const clampedWipe = Math.max(0, Math.min(100, wipePercent));
  const wipePctCss = `${clampedWipe.toFixed(3)}%`;
  const clipRightCss = `${(100 - clampedWipe).toFixed(3)}%`;
  const roundedWipe = Math.round(clampedWipe);

  const splitHintText = splitting && basePreview
    ? isDraggingSplit
      ? tr("centerViewport.originalEdited", { roundedWipe, roundedWipe2: 100 - roundedWipe })
      : previewBusy
        ? tr("centerViewport.renderingComparison")
        : gpuLiveActive && gpuDelta !== null
          ? tr("centerViewport.dragTheDividerToCompareBefore")
          : recipeUnretouched || splitDiffLevel === "identical"
            ? tr("centerViewport.noChangesYetChooseAPreset")
            : splitDiffLevel === "subtle"
              ? tr("centerViewport.editsAreSubtleIncreaseStrengthOr")
              : tr("centerViewport.dragOrClickToCompareOriginal", { roundedWipe, roundedWipe2: 100 - roundedWipe })
    : null;

  const showEngineConnectingMask = !basePreview && backendState === "connecting";
  const showEngineOfflineMask = !basePreview && backendState === "offline";
  const showPreviewErrorMask = !basePreview && backendState === "ready" && Boolean(previewError) && !previewBusy;
  const showingPendingSource = !!sourceSize && backendState === "ready" && !previewError && (livePreview || previewBusy);
  const showPreviewLoadingMask =
    !showingPendingSource &&
    !showEngineConnectingMask &&
    !showEngineOfflineMask &&
    !showPreviewErrorMask &&
    !basePreview &&
    (previewBusy || (backendState === "ready" && livePreview && !previewError));

  return (
    <section
      className={`edit-viewer ${domDragOver || isDraggingOver ? "is-drop-active" : ""}`}
      aria-label={tr("centerViewport.editingCanvas")}
      onDragOver={(event) => {
        event.preventDefault();
        if (!domDragOver) setDomDragOver(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node)) {
          setDomDragOver(false);
        }
      }}
      onDrop={handleDrop}
    >
      {sourcePath ? (
        <div
          className={`viewer-stage ${comparing || referencing ? "comparing" : ""} ${canDragPan ? "can-pan" : ""} ${isPanning ? "is-panning" : ""}`}
          aria-busy={previewBusy}
        >
          {comparing && basePreview && (
            <div
              ref={compareWheelPaneRef}
              className="viewer-pane viewer-pane-linked"
              onPointerDown={handlePanePointerDown}
              onPointerMove={handlePanePointerMove}
              onPointerUp={handlePanePointerUp}
              onPointerCancel={handlePanePointerUp}
              onLostPointerCapture={handlePanePointerUp}
            >
              <div className="viewer-safe-bounds" aria-hidden="true" />
              <span className="viewer-image-label">{tr("centerViewport.original")} {zoomPercent}%</span>
              <div className="preview-image-wrap viewport-canvas-stage" style={stageTransformStyle}>
                {renderLayerStack("before")}
              </div>
            </div>
          )}

          {referencing && (
            <div
              className={`viewer-pane viewer-reference-pane ${refDragOver ? "is-ref-drop" : ""}`}
              aria-label={tr("centerViewport.referencePanel")}
              onDragOver={(event) => {
                event.preventDefault();
                event.stopPropagation();
                if (!refDragOver) setRefDragOver(true);
              }}
              onDragLeave={(event) => {
                if (!event.currentTarget.contains(event.relatedTarget as Node)) {
                  setRefDragOver(false);
                }
              }}
              onDrop={handleReferenceDrop}
            >
              <div className="reference-pane-bar pc-glass-l2">
                <span className="reference-pane-title">
                  <BookOpen size={12} aria-hidden="true" />
                  {referencePath ? tr("centerViewport.reference2", { value: referencePath.split(/[\\/]/).pop() }) : tr("centerViewport.referenceView")}
                </span>
                <div className="reference-pane-actions">
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    onClick={() => void handlePickReferenceFile()}
                  >
                    <FolderOpen size={11} aria-hidden="true" /> {referencePath ? tr("centerViewport.replace") : tr("centerViewport.choosePhoto")}
                  </button>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    onClick={() => {
                      setRefInputValue(referencePath ?? "");
                      setRefInputOpen((open) => !open);
                    }}
                  >
                    {tr("centerViewport.path")}
                  </button>
                  {referencePath && (
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      aria-label={tr("centerViewport.clearReference")}
                      onClick={() => onChangeReferencePath?.(null)}
                    >
                      <X size={11} aria-hidden="true" />
                    </button>
                  )}
                </div>
              </div>

              {refInputOpen && (
                <form
                  className="reference-path-form pc-glass-l2"
                  onSubmit={(event) => {
                    event.preventDefault();
                    assignReferencePath(refInputValue);
                  }}
                >
                  <input
                    type="text"
                    aria-label={tr("centerViewport.localReferencePath")}
                    placeholder={tr("centerViewport.localPathOnlyNoUncOr")}
                    value={refInputValue}
                    onChange={(event) => setRefInputValue(event.target.value)}
                    autoFocus
                  />
                  <button type="submit" className="btn btn-accent btn-xs">{tr("centerViewport.load")}</button>
                  <button type="button" className="btn btn-glass btn-xs" onClick={() => setRefInputOpen(false)}>{tr("aiModelCenterDialog.cancel")}</button>
                </form>
              )}

              {safeReferenceUrl && !refLoadError ? (
                <div className="reference-image-wrap">
                  <img
                    src={safeReferenceUrl}
                    alt={tr("centerViewport.referencePhoto")}
                    className="viewer-photo reference-photo"
                    draggable={false}
                    onError={() => setRefLoadError(true)}
                  />
                </div>
              ) : (
                <div className="reference-empty">
                  <BookOpen size={24} aria-hidden="true" />
                  <strong>{refLoadError ? tr("centerViewport.referenceUnavailableOrOutsideAllowedFolders") : tr("centerViewport.dropOrChooseAReferencePhoto")}</strong>
                  <small>{tr("centerViewport.keepTheReferenceOnTheLeft")}</small>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    onClick={() => void handlePickReferenceFile()}
                  >
                    <FolderOpen size={12} aria-hidden="true" /> {tr("centerViewport.chooseLocalPhoto")}
                  </button>
                </div>
              )}
            </div>
          )}

          <div
            ref={primaryWheelPaneRef}
            className="viewer-pane viewer-pane-linked"
            onPointerDown={handlePanePointerDown}
            onPointerMove={handlePanePointerMove}
            onPointerUp={handlePanePointerUp}
            onPointerCancel={handlePanePointerUp}
            onLostPointerCapture={handlePanePointerUp}
          >
            <div ref={attachPrimaryPane} className="viewer-safe-bounds" aria-hidden="true" />
            {(comparing || referencing) && <span className="viewer-image-label viewer-label-after">{tr("centerViewport.currentEdit")} {zoomPercent}%</span>}
            {splitting && basePreview ? (
              <div
                ref={splitWrapRef}
                className={`preview-image-wrap viewport-canvas-stage split-curtain ${isDraggingSplit ? "is-dragging" : ""} ${effectivePanActive ? "is-pan-override" : ""}`}
                style={{ ...stageTransformStyle, "--wipe": wipePctCss } as CSSProperties}
                onDragStart={(event) => event.preventDefault()}
                onPointerDown={handleSplitPointerDown}
                onPointerMove={(event) => {
                  handleSplitPointerMove(event);
                  handleStageHoverMove(event);
                }}
                onPointerUp={handleSplitPointerUp}
                onPointerCancel={handleSplitPointerUp}
                onLostPointerCapture={(event) => endSplitDrag(event.pointerId)}
                onPointerLeave={() => {
                  hoverNormRef.current = null;
                  setPixelReadout(null);
                }}
              >
                {renderLayerStack("after")}
                {(softProofActive || clippingWarning) && (
                  <div
                    className="split-after-overlays"
                    style={{
                      position: "absolute",
                      inset: 0,
                      clipPath: `inset(0 0 0 ${wipePctCss})`,
                      pointerEvents: "none",
                      zIndex: 4,
                    }}
                  >
                    {softProofActive && (
                      <>
                        <canvas
                          ref={softProofCanvasRef}
                          className="viewer-softproof-canvas"
                          aria-label={tr("centerViewport.iccSoftProofAndGamutWarning")}
                          style={gpuLiveActive && gpuDelta !== null ? { opacity: 0 } : undefined}
                        />
                        {useRoiSoftProof && roiOverlayStyle && (
                          <canvas
                            ref={roiSoftProofCanvasRef}
                            className="viewer-softproof-canvas"
                            aria-hidden="true"
                            style={{
                              inset: "auto",
                              ...roiOverlayStyle,
                              ...(!roiSoftProofReady || (gpuLiveActive && gpuDelta !== null) ? { opacity: 0 } : {}),
                            }}
                          />
                        )}
                      </>
                    )}
                    {clippingWarning && (
                      <canvas
                        ref={clippingCanvasRef}
                        className="viewer-clipping-canvas"
                        aria-label={tr("centerViewport.clippingOverlay")}
                      />
                    )}
                  </div>
                )}
                <div
                  className="split-before-clip"
                  style={{ clipPath: `inset(0 ${clipRightCss} 0 0)` }}
                  aria-hidden="true"
                >
                  {renderLayerStack("before")}
                </div>
                <span
                  className={`viewer-image-label ${clampedWipe < 10 ? "is-edge-hidden" : ""}`}
                >
                  {tr("centerViewport.original2")}
                </span>
                <span
                  className={`viewer-image-label viewer-label-after viewer-label-right ${clampedWipe > 90 ? "is-edge-hidden" : ""}`}
                >
                  {tr("burstEyeMatrixView.retouch")}
                </span>
                <div
                  className={`split-divider ${isDraggingSplit ? "is-dragging" : ""}`}
                  style={{ left: wipePctCss }}
                  role="slider"
                  tabIndex={0}
                  aria-label={tr("centerViewport.dragTheComparisonDividerOrUse")}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={roundedWipe}
                  onDragStart={(event) => event.preventDefault()}
                  onPointerDown={(event) => startSplitDrag(event, true)}
                  onPointerMove={(event) => {
                    if (!draggingSplit.current) return;
                    if (splitDragPointerIdRef.current !== null && event.pointerId !== splitDragPointerIdRef.current) return;
                    updateWipeFromClientX(event.clientX);
                  }}
                  onPointerUp={(event) => endSplitDrag(event.pointerId)}
                  onPointerCancel={(event) => endSplitDrag(event.pointerId)}
                  onLostPointerCapture={(event) => endSplitDrag(event.pointerId)}
                  onKeyDown={(event) => {
                    if (event.key === "ArrowLeft") {
                      event.preventDefault();
                      event.stopPropagation();
                      setWipePercent((v) => Math.max(0, v - 5));
                    }
                    if (event.key === "ArrowRight") {
                      event.preventDefault();
                      event.stopPropagation();
                      setWipePercent((v) => Math.min(100, v + 5));
                    }
                    if (event.key === "Home") {
                      event.preventDefault();
                      event.stopPropagation();
                      setWipePercent(0);
                    }
                    if (event.key === "End") {
                      event.preventDefault();
                      event.stopPropagation();
                      setWipePercent(100);
                    }
                  }}
                >
                  <span className="split-handle">
                    <MoveHorizontal size={15} aria-hidden="true" />
                  </span>
                  {isDraggingSplit && (
                    <span className="split-wipe-badge tnum" aria-hidden="true">
                      {tr("centerViewport.original2")} {roundedWipe}{tr("centerViewport.edited2")} {100 - roundedWipe}%
                    </span>
                  )}
                </div>
              </div>
            ) : (
              <div
                className="preview-image-wrap viewport-canvas-stage"
                style={stageTransformStyle}
                onPointerMove={handleStageHoverMove}
                onPointerLeave={() => {
                  hoverNormRef.current = null;
                  setPixelReadout(null);
                }}
              >
                {holdingBefore && <span className="viewer-image-label">{tr("centerViewport.originalReleaseToRestoreEdits")}</span>}
                {renderLayerStack(showingBefore ? "before" : "after")}
                {softProofActive && (
                  <>
                    <canvas
                      ref={softProofCanvasRef}
                      className="viewer-softproof-canvas"
                      aria-label={tr("centerViewport.iccSoftProofAndGamutWarning")}
                      style={gpuLiveActive && gpuDelta !== null && !showingBefore ? { opacity: 0 } : undefined}
                    />
                    {useRoiSoftProof && roiOverlayStyle && (
                      <canvas
                        ref={roiSoftProofCanvasRef}
                        className="viewer-softproof-canvas"
                        aria-hidden="true"
                        style={{
                          inset: "auto",
                          ...roiOverlayStyle,
                          ...(!roiSoftProofReady || (gpuLiveActive && gpuDelta !== null && !showingBefore) ? { opacity: 0 } : {}),
                        }}
                      />
                    )}
                  </>
                )}
                {clippingWarning && (
                  <canvas
                    ref={clippingCanvasRef}
                    className="viewer-clipping-canvas"
                    aria-label={tr("centerViewport.clippingOverlay")}
                  />
                )}
                {cropActive && basePreview && draftFraming && onDraftFramingChange && (
                  <CropStraightenOverlay
                    key={sourcePath}
                    sourceSize={basePreview.source_size}
                    draftFraming={draftFraming}
                    suspended={effectivePanActive || isPanning}
                    onDraftChange={onDraftFramingChange}
                  />
                )}
                {colorRangePickerActive && onPickRangeColor && (
                  <div
                    className="wb-eyedropper-overlay"
                    role="button"
                    tabIndex={0}
                    aria-label={tr("centerViewport.colorRangeSamplingArea")}
                    style={effectivePanActive || isPanning ? { pointerEvents: "none" } : undefined}
                    onPointerDown={(event) => {
                      if (effectivePanActive || event.button !== 0) return;
                      event.preventDefault();
                      event.stopPropagation();
                      const rect = event.currentTarget.getBoundingClientRect();
                      if (rect.width <= 0 || rect.height <= 0) return;
                      const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
                      const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
                      if (!basePreview || hasStagedPreview || !previewCurrent) return;
                      // Use the same pixel cells as the sampler, including at the ROI boundary.
                      const px = Math.min(framedSize[0] - 1, Math.floor(nx * framedSize[0] + 1e-7));
                      const py = Math.min(framedSize[1] - 1, Math.floor(ny * framedSize[1] + 1e-7));
                      const native = Boolean(
                        highResActive && activeRoiBox &&
                        px >= activeRoiBox[0] && px < activeRoiBox[0] + activeRoiBox[2] &&
                        py >= activeRoiBox[1] && py < activeRoiBox[1] + activeRoiBox[3],
                      );
                      onPickRangeColor([nx, ny], native);
                    }}
                  />
                )}
                {eyedropperActive && onSampleWhiteBalance && (
                  <div
                    className="wb-eyedropper-overlay"
                    role="button"
                    tabIndex={0}
                    aria-label={tr("centerViewport.whiteBalanceSamplingArea")}
                    style={effectivePanActive || isPanning ? { pointerEvents: "none" } : undefined}
                    onPointerDown={(event) => {
                      if (effectivePanActive || event.button !== 0) return;
                      event.preventDefault();
                      event.stopPropagation();
                      const rect = event.currentTarget.getBoundingClientRect();
                      if (rect.width <= 0 || rect.height <= 0) return;
                      const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
                      const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
                      onSampleWhiteBalance([Math.round(nx * 10000) / 10000, Math.round(ny * 10000) / 10000]);
                    }}
                  />
                )}
                {showOverlayControls && basePreview && !cropActive && !eyedropperActive && (
                  <>
                    {showClothingMask && !repairActive && !liquifyActive && !dodgeBurnActive && !freqSepActive && basePreview.clothing_mask && (
                      <img src={basePreview.clothing_mask} alt={tr("centerViewport.clothingMask")} className="clothing-mask-overlay" />
                    )}
                    {mask && repairEditor.showMask && !liquifyActive && !dodgeBurnActive && !freqSepActive &&
                      (mask !== "protect" || showBackendProtectMask) &&
                      basePreview.portrait_mask_target === mask && basePreview.portrait_mask && (
                        <img src={basePreview.portrait_mask} alt={tr("centerViewport.portraitCorrectionMask")} className="clothing-mask-overlay" />
                      )}
                    {!repairActive && !liquifyActive && !dodgeBurnActive && !freqSepActive && localActive && localLayer && localEditorState.showMask &&
                      showBackendLocalMask && basePreview.local_mask && (
                        <LocalMaskOverlay src={basePreview.local_mask} detail={roiMaskSrc} rect={roiUvRect} />
                      )}
                    {liquifyActive && liquifyState && onLiquifyStroke && onFreezeStroke ? (
                      <LiquifyCanvas
                        key={sourcePath}
                        preview={basePreview}
                        framing={renderedFraming}
                        liquifyStrokes={recipe.adjustments.liquify_strokes ?? []}
                        freezeStrokes={recipe.adjustments.liquify_freeze_strokes ?? []}
                        state={liquifyState}
                        suspended={effectivePanActive || isPanning}
                        onLiquifyStroke={onLiquifyStroke}
                        onFreezeStroke={onFreezeStroke}
                      />
                    ) : dodgeBurnActive && dodgeBurnState && onDodgeBurnStroke ? (
                      <DodgeBurnCanvas
                        key={sourcePath}
                        preview={basePreview}
                        framing={renderedFraming}
                        strokes={recipe.adjustments.dodge_burn_strokes ?? []}
                        state={dodgeBurnState}
                        suspended={effectivePanActive || isPanning}
                        onStroke={onDodgeBurnStroke}
                      />
                    ) : freqSepActive && freqSepState && onFreqSepLowStroke && onFreqSepHighStroke && onFreqSepPickCloneSource && onFreqSepPickLowSample ? (
                      <FrequencySeparationCanvas
                        key={sourcePath}
                        preview={basePreview}
                        framing={renderedFraming}
                        lowStrokes={recipe.adjustments.frequency_separation?.low_strokes ?? []}
                        highStrokes={recipe.adjustments.frequency_separation?.high_strokes ?? []}
                        state={freqSepState}
                        suspended={effectivePanActive || isPanning}
                        onLowStroke={onFreqSepLowStroke}
                        onHighStroke={onFreqSepHighStroke}
                        onPickCloneSource={onFreqSepPickCloneSource}
                        onPickLowSample={onFreqSepPickLowSample}
                      />
                    ) : !repairActive && localActive && localLayer && !localBrushRefine && localMaskType === "interactive_ai" && onLocalUpdateLayer ? (
                      <LocalInteractiveOverlay
                        key={`${sourcePath}:${localLayer.id}`}
                        sourcePath={sourcePath}
                        preview={basePreview}
                        cleanupId={renderedRecipe?.adjustments.cleanup_id}
                        framing={renderedFraming}
                        layer={localLayer}
                        pointLabelMode={localEditorState.interactivePointLabel ?? 1}
                        showMask={localEditorState.showMask && !showBackendLocalMask}
                        suspended={effectivePanActive || isPanning}
                        onUpdateLayer={onLocalUpdateLayer}
                      />
                    ) : !repairActive && localActive && localLayer && !localBrushRefine && (localMaskType === "linear_gradient" || localMaskType === "radial_gradient") && onLocalUpdateLayer ? (
                      <LocalGradientOverlay
                        key={`${sourcePath}:${localLayer.id}`}
                        preview={basePreview}
                        framing={renderedFraming}
                        layer={localLayer}
                        showMask={localEditorState.showMask && !showBackendLocalMask}
                        suspended={effectivePanActive || isPanning}
                        onUpdateLayer={onLocalUpdateLayer}
                      />
                    ) : (
                      <LocalMaskCanvas
                        key={`${sourcePath}:${tool ?? `${localLayer?.id ?? "local"}_${localBrushRefine ? "refine" : "base"}`}`}
                        preview={basePreview}
                        framing={renderedFraming}
                        strokes={
                          tool === "protect"
                            ? (recipe.adjustments.mask_corrections.protect ?? [])
                            : (!repairActive && localLayer?.visible ? localLayer.strokes : undefined)
                        }
                        maskColor={tool === "protect" ? "#48d48a" : "#ee6c5c"}
                        opacity={repairActive ? 1 : localLayer?.opacity}
                        brush={repairActive ? repairEditor.brush : localEditorState.brush}
                        pressureSensitivity={
                          repairActive
                            ? repairEditor.pressureSensitivity
                            : localEditorState.pressureSensitivity
                        }
                        active={resolveBrushCanvasActive({
                          panKeyActive: effectivePanActive,
                          isPanning,
                          repairActive,
                          canRepair,
                          localActive,
                          localLayerVisible: !!localLayer?.visible,
                          localStrokeCount: localLayer?.strokes.length ?? 0,
                          localMaskType,
                          brushRefineMode: localBrushRefine,
                        })}
                        showMask={
                          repairActive
                            ? (repairEditor.showMask && !(tool === "protect" && showBackendProtectMask))
                            : (localEditorState.showMask && !showBackendLocalMask)
                        }
                        hasExternalMask={
                          tool === "skin" ||
                          tool === "hairline" ||
                          (!repairActive && localMaskType !== "brush")
                        }
                        cloneSource={tool === "clone" ? repairEditor.cloneSource : undefined}
                        onPickSource={tool === "clone" ? onPickCloneSource : undefined}
                        label={tool === "protect" ? tr("centerViewport.aiProtectionCanvas") : repairActive ? tr("centerViewport.repairCanvas") : tr("centerViewport.localMaskCanvas")}
                        onStroke={repairActive ? onRepairStroke : (stroke) => {
                          if (localLayer) onLocalStroke(localLayer.id, stroke);
                        }}
                      />
                    )}
                    {relightGizmoActive && relightSettings && onUpdateRelight && (
                      <RelightGizmoOverlay
                        key={sourcePath}
                        preview={basePreview}
                        framing={renderedFraming}
                        relight={relightSettings}
                        suspended={effectivePanActive || isPanning}
                        onUpdateRelight={onUpdateRelight}
                      />
                    )}
                    {showFaceOverlay && !localActive && !repairActive && !liquifyActive && !dodgeBurnActive && !freqSepActive && !relightGizmoActive && basePreview.face_regions.map((region) => (
                      <div
                        key={region.face_index}
                        className={`face-box-overlay ${selectedFace === region.face_index ? "active" : ""} ${selectedFace !== null && selectedFace !== region.face_index ? "is-dimmed" : ""}`}
                        style={{
                          left: `${region.x * 100}%`,
                          top: `${region.y * 100}%`,
                          width: `${region.width * 100}%`,
                          height: `${region.height * 100}%`,
                        }}
                      >
                        <span className="face-corner tl" aria-hidden="true" />
                        <span className="face-corner tr" aria-hidden="true" />
                        <span className="face-corner bl" aria-hidden="true" />
                        <span className="face-corner br" aria-hidden="true" />
                        <button
                          type="button"
                          className={`face-marker ${selectedFace === region.face_index ? "active" : ""}`}
                          title={tr("centerViewport.retouchPersonSeparately", { value: region.face_index + 1 })}
                          aria-label={tr("centerViewport.editPerson", { value: region.face_index + 1 })}
                          aria-pressed={selectedFace === region.face_index}
                          onClick={() => onSelectFace(region.face_index)}
                        >
                          {region.face_index + 1}
                        </button>
                      </div>
                    ))}
                  </>
                )}
              </div>
            )}
            {showEngineConnectingMask && (
              <div
                className="viewer-retouch-loading-mask"
                role="status"
                aria-live="polite"
                data-testid="retouch-loading-mask"
              >
                <div className="viewer-retouch-loading-card pc-glass-l2">
                  <span className="viewer-retouch-spinner" aria-hidden="true" />
                  <div className="viewer-retouch-loading-copy">
                    <strong>{tr("centerViewport.startingLocalEngine")}</strong>
                    <span>{tr("centerViewport.aiLoadsOnFirstLaunchPreview")}</span>
                  </div>
                </div>
              </div>
            )}
            {showEngineOfflineMask && (
              <div
                className="viewer-retouch-loading-mask is-interactive"
                role="alert"
                data-testid="backend-offline-mask"
              >
                <div className="viewer-retouch-loading-card pc-glass-l2">
                  <AlertTriangle size={20} className="viewer-retouch-warn-icon" aria-hidden="true" />
                  <div className="viewer-retouch-loading-copy">
                    <strong>{tr("centerViewport.localEngineDisconnected")}</strong>
                    <span>{previewError || tr("centerViewport.serviceUnavailableWaitOrReconnect")}</span>
                  </div>
                  {onRetryBackend && (
                    <button
                      type="button"
                      className="btn btn-glass-accent btn-xs"
                      onClick={handleRetryBackend}
                    >
                      {tr("centerViewport.reconnect")}
                    </button>
                  )}
                </div>
              </div>
            )}
            {showPreviewErrorMask && (
              <div
                className="viewer-retouch-loading-mask is-interactive"
                role="alert"
                data-testid="preview-error-mask"
              >
                <div className="viewer-retouch-loading-card pc-glass-l2">
                  <AlertTriangle size={20} className="viewer-retouch-warn-icon" aria-hidden="true" />
                  <div className="viewer-retouch-loading-copy">
                    <strong>{tr("centerViewport.previewFailed")}</strong>
                    <span>{previewError}</span>
                  </div>
                  <button
                    type="button"
                    className="btn btn-glass-accent btn-xs"
                    onClick={handleRetryPreview}
                  >
                    {tr("centerViewport.retryRender")}
                  </button>
                </div>
              </div>
            )}
            {showPreviewLoadingMask && (
              <div
                className="viewer-retouch-loading-mask"
                role="status"
                aria-live="polite"
                data-testid="retouch-loading-mask"
              >
                <div className="viewer-retouch-loading-card pc-glass-l2">
                  <span className="viewer-retouch-spinner" aria-hidden="true" />
                  <div className="viewer-retouch-loading-copy">
                    <strong>
                      {!basePreview
                        ? tr("centerViewport.analyzingFacesAndLoadingPreview")
                        : highResActive
                          ? tr("centerViewport.retouching11Details")
                          : tr("centerViewport.retouching")}
                    </strong>
                    <span>{tr("centerViewport.previewWillRefreshAutomatically")}</span>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* ── 画布顶部悬浮像素读数仪（RGB + CIE Lab）、软打样与死白死黑警示徽标 ── */}
          {(pixelReadout || clippingWarning || softProofActive) && (
            <div className="viewer-hud-readout pc-glass-l2" role="status" aria-label={tr("centerViewport.pixelColorProofAndExposureMonitor")}>
              {pixelReadout ? (
                <div className="hud-color-metrics tnum">
                  <span
                    className="hud-swatch-dot"
                    style={{ backgroundColor: `rgb(${pixelReadout.r}, ${pixelReadout.g}, ${pixelReadout.b})` }}
                    aria-hidden="true"
                  />
                  <span className="hud-rgb-group">
                    <em>R</em>{pixelReadout.r} <em>G</em>{pixelReadout.g} <em>B</em>{pixelReadout.b}
                  </span>
                  <span className="hud-sep" aria-hidden="true" />
                  <span className="hud-lab-group">
                    <em>L*</em>{pixelReadout.lab.l.toFixed(1)} <em>a*</em>{formatSignedLab(pixelReadout.lab.a)} <em>b*</em>{formatSignedLab(pixelReadout.lab.b)}
                  </span>
                </div>
              ) : (
                <div className="hud-color-metrics hud-placeholder">
                  <span>{tr("centerViewport.hoverForRgbCieLab")}</span>
                </div>
              )}
              {softProofActive && (
                <>
                  <span className="hud-sep" aria-hidden="true" />
                  <span className="hud-softproof-legend tnum" aria-label={tr("centerViewport.iccProofAndGamutStatistics")}>
                    <span className="softproof-chip">
                      {softProofMode === "off" ? tr("centerViewport.srgbGamutCheck") : SOFT_PROOF_LABELS[softProofMode]}
                    </span>
                    {gamutWarning && (
                      <span className="hud-gamut-stat">
                        <span className="clip-dot clip-gamut" aria-hidden="true" />
                        {tr("centerViewport.outOfGamut")} {softProofStats ? `${softProofStats.outOfGamutPct.toFixed(1)}%` : "0.0%"}
                      </span>
                    )}
                  </span>
                </>
              )}
              {clippingWarning && (
                <>
                  <span className="hud-sep" aria-hidden="true" />
                  <span className="hud-clip-legend tnum" aria-label={tr("centerViewport.clippingStatistics")}>
                    <span className="clip-dot clip-hi" aria-hidden="true" />
                    {tr("centerViewport.clippedWhites")} {clippingStats && clippingStats.totalPixels > 0 ? `${((clippingStats.highlightPixels / clippingStats.totalPixels) * 100).toFixed(1)}%` : "0.0%"}
                    <span className="clip-dot clip-lo" aria-hidden="true" />
                    {tr("centerViewport.clippedBlacks")} {clippingStats && clippingStats.totalPixels > 0 ? `${((clippingStats.shadowPixels / clippingStats.totalPixels) * 100).toFixed(1)}%` : "0.0%"}
                  </span>
                </>
              )}
            </div>
          )}

          {effectivePanActive && (
            <div className="viewer-pan-hint" role="status">
              <Hand size={13} aria-hidden="true" /> {tr("centerViewport.handDragToPan")}
            </div>
          )}

          {(showingPendingSource || previewBusy || (basePreview && !previewCurrent) || (gpuLiveActive && gpuDelta !== null)) && (
            <div className="viewer-render-state" role="status">
              <span className={`render-pulse ${previewBusy || showingPendingSource ? "busy" : ""}`} aria-hidden="true" />
              <span>
                {showingPendingSource ? tr("centerViewport.originalRetouching") : gpuLiveActive && gpuDelta !== null
                  ? (previewBusy ? tr("centerViewport.livePreviewRetouching") : tr("centerViewport.livePreview"))
                  : previewBusy
                    ? (highResActive ? tr("centerViewport.renderingAt11") : tr("centerViewport.renderingEdits"))
                    : tr("centerViewport.settingsChangedRefreshPending")}
              </span>
            </div>
          )}

          {activeBrushLabel && (
            <div className="viewer-brush-pill pc-glass-l2" role="status">
              <span>{activeBrushLabel}</span>
              {freqSepState && freqSepState.soloView !== "composite" && onFreqSepSoloView && (
                <button
                  type="button"
                  className="pill-solo-reset-btn"
                  title={tr("centerViewport.showBothFrequencyLayers")}
                  onClick={() => onFreqSepSoloView("composite")}
                >
                  {tr("centerViewport.composite")}
                </button>
              )}
              {onQuickToolAction && (
                <button
                  type="button"
                  className="pill-close-btn"
                  aria-label={tr("centerViewport.leaveBrushAndReturnToHand")}
                  title={tr("centerViewport.exitBrush")}
                  onClick={() => onQuickToolAction("hand")}
                >
                  <X size={12} aria-hidden="true" />
                </button>
              )}
            </div>
          )}

          {!activeBrushLabel && freqSepState && freqSepState.soloView !== "composite" && onFreqSepSoloView && (
            <div className="viewer-brush-pill pc-glass-l2" role="status">
              <span>
                {freqSepState.soloView === "low" ? tr("centerViewport.lowOnlyLightAndColor") : tr("centerViewport.highOnlyTextureOn50Gray")}
              </span>
              <button
                type="button"
                className="pill-solo-reset-btn"
                onClick={() => onFreqSepSoloView("composite")}
              >
                {tr("centerViewport.restoreComposite")}
              </button>
            </div>
          )}

          {!activeBrushLabel && splitHintText && (!freqSepState || freqSepState.soloView === "composite") && (
            <div
              className={`viewer-split-pill pc-glass-l2 ${isDraggingSplit ? "is-dragging" : ""} ${
                !previewBusy && (recipeUnretouched || splitDiffLevel === "identical" || splitDiffLevel === "subtle")
                  ? "is-notice"
                  : ""
              }`}
              role="status"
              aria-live="polite"
              data-testid="split-curtain-hint"
            >
              <SplitSquareHorizontal size={12} aria-hidden="true" />
              <span className="tnum">{splitHintText}</span>
            </div>
          )}

          {cropActive && basePreview && draftFraming && onDraftFramingChange && onConfirmCrop && onCancelCrop && onResetCrop && (
            <CropFloatingBar
              sourceSize={basePreview.source_size}
              draftFraming={draftFraming}
              onDraftChange={onDraftFramingChange}
              onConfirm={onConfirmCrop}
              onCancel={onCancelCrop}
              onReset={onResetCrop}
            />
          )}

          {/* ── 画布底部居中悬浮毛玻璃工具胶囊 ── */}
          <div
            className="floating-canvas-pill pc-glass-l2"
            role="toolbar"
            aria-label={tr("centerViewport.floatingCanvasToolbar")}
            {...({ focusgroup: "toolbar wrap" } as Record<string, unknown>)}
            onKeyDown={(event) => {
              if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) return;
              const buttons = Array.from(
                event.currentTarget.querySelectorAll<HTMLButtonElement>("button:not(:disabled)"),
              );
              if (!buttons.length) return;
              const currentIndex = buttons.indexOf(document.activeElement as HTMLButtonElement);
              if (currentIndex < 0) return;
              event.stopPropagation();
              if (typeof HTMLElement !== "undefined" && "focusGroup" in HTMLElement.prototype) return;
              event.preventDefault();
              const nextIndex =
                event.key === "Home"
                  ? 0
                  : event.key === "End"
                    ? buttons.length - 1
                    : (currentIndex + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
              buttons[nextIndex].focus();
            }}
          >
            <div className="pill-group" role="group" aria-label={tr("centerViewport.zoom")}>
              <button
                type="button"
                className={`pill-btn ${zoomMode === "fit" ? "active" : ""}`}
                aria-pressed={zoomMode === "fit"}
                disabled={!basePreview}
                title={tr("centerViewport.fitToScreen0")}
                onClick={() => {
                  onZoomMode("fit");
                  setPan({ x: 0, y: 0 });
                }}
              >
                {tr("centerViewport.fit")}
              </button>
              <button
                type="button"
                className={`pill-btn tnum ${zoomMode === "100" ? "active" : ""}`}
                aria-pressed={zoomMode === "100"}
                disabled={!basePreview}
                title={tr("centerViewport.100NativePixels1")}
                onClick={() => onZoomMode("100")}
              >
                100%
              </button>
              <button
                type="button"
                className={`pill-btn tnum ${zoomMode === "200" ? "active" : ""}`}
                aria-pressed={zoomMode === "200"}
                disabled={!basePreview}
                title={tr("centerViewport.inspectAt2002")}
                onClick={() => onZoomMode("200")}
              >
                200%
              </button>
              {(zoomMode === "fit" || zoomMode === "custom") && (
                <span className="pill-zoom-readout tnum" aria-label={tr("centerViewport.currentZoom")}>{zoomPercent}%</span>
              )}
            </div>

            <span className="pill-divider" role="separator" aria-orientation="vertical" />

            <div className="pill-group" role="group" aria-label={tr("centerViewport.compare")}>
              <button
                type="button"
                className={`pill-btn ${(basePreview ? view : "before") === "after" ? "active" : ""}`}
                aria-pressed={(basePreview ? view : "before") === "after"}
                disabled={!sourcePath || !basePreview}
                onClick={() => setView("after")}
              >
                {tr("centerViewport.edited")}
              </button>
              <button
                type="button"
                className={`pill-btn ${view === "split" ? "active" : ""}`}
                aria-pressed={view === "split"}
                disabled={!sourcePath || !basePreview || localActive || repairActive || cropActive || liquifyActive || dodgeBurnActive || freqSepActive || eyedropperActive || colorRangePickerActive || relightGizmoActive}
                title={
                  !basePreview
                    ? (backendState === "connecting" ? tr("centerViewport.wipeAvailableOnceTheEngineStarts") : tr("centerViewport.waitForPreviewToCompare"))
                    : tr("centerViewport.dragDividerOrClickToCompare")
                }
                onClick={() => {
                  const next = view === "split" ? "after" : "split";
                  if (next === "split") setPanToolLocked(false);
                  setView(next);
                }}
              >
                <SplitSquareHorizontal size={13} aria-hidden="true" />
                <span>{tr("centerViewport.wipe")}</span>
              </button>
              <button
                type="button"
                className={`pill-btn ${view === "compare" ? "active" : ""}`}
                aria-pressed={view === "compare"}
                disabled={!sourcePath || !basePreview || localActive || repairActive || cropActive || liquifyActive || dodgeBurnActive || freqSepActive || eyedropperActive || colorRangePickerActive || relightGizmoActive}
                title={tr("centerViewport.linkedSideBySideComparison")}
                onClick={() => setView((v) => (v === "compare" ? "after" : "compare"))}
              >
                <Columns2 size={13} aria-hidden="true" />
                <span>{tr("centerViewport.sideBySide")}</span>
              </button>
              <button
                type="button"
                className={`pill-btn ${view === "reference" ? "accent-active" : ""}`}
                aria-pressed={view === "reference"}
                disabled={!sourcePath}
                title={tr("centerViewport.lockReferenceOnLeftAndMatch")}
                onClick={() => setView((v) => (v === "reference" ? "after" : "reference"))}
              >
                <BookOpen size={13} aria-hidden="true" />
                <span>{tr("centerViewport.reference")}</span>
              </button>
              {basePreview && view !== "before" && (
                <button
                  type="button"
                  className={`pill-btn hold-orig-btn ${holdingBefore ? "accent-active" : ""}`}
                  title={tr("centerViewport.holdForOriginal")}
                  aria-label={tr("centerViewport.holdForOriginal2")}
                  onPointerDown={(event) => {
                    if (event.button !== 0) return;
                    onHoldingBefore(true);
                  }}
                  onPointerUp={() => onHoldingBefore(false)}
                  onPointerLeave={() => onHoldingBefore(false)}
                  onPointerCancel={() => onHoldingBefore(false)}
                >
                  <Eye size={13} aria-hidden="true" />
                  <span>{tr("centerViewport.original2")}</span>
                </button>
              )}
            </div>

            <span className="pill-divider" role="separator" aria-orientation="vertical" />

            <div className="pill-group" role="group" aria-label={tr("centerViewport.canvasTools")}>
              <button
                type="button"
                className={`pill-btn pill-icon-btn ${effectivePanActive || (!repairActive && !localActive && !cropActive && !liquifyActive && !dodgeBurnActive && !freqSepActive && !eyedropperActive && zoomMode !== "fit") ? "active" : ""}`}
                aria-pressed={panToolLocked}
                title={tr("centerViewport.panWithSpaceOrDragWhen")}
                aria-label={tr("centerViewport.pan")}
                onClick={() => {
                  if (repairActive || localActive || cropActive || liquifyActive || dodgeBurnActive || freqSepActive || eyedropperActive) {
                    onQuickToolAction?.("hand");
                    setPanToolLocked(true);
                  } else {
                    setPanToolLocked((locked) => !locked);
                  }
                }}
              >
                <Hand size={14} aria-hidden="true" />
              </button>
              {onQuickToolAction && (
                <>
                  <button
                    type="button"
                    className={`pill-btn pill-icon-btn ${cropActive ? "accent-active" : ""}`}
                    aria-pressed={cropActive}
                    disabled={!basePreview}
                    title={tr("centerViewport.cropStraightenAndCorrectPerspectiveC")}
                    aria-label={tr("centerViewport.cropAndStraighten")}
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(cropActive ? "hand" : "crop");
                    }}
                  >
                    <Crop size={14} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    className={`pill-btn pill-icon-btn ${liquifyActive ? "accent-active" : ""}`}
                    aria-pressed={liquifyActive}
                    disabled={!basePreview}
                    title={tr("centerViewport.liquifyAndFreezeL")}
                    aria-label={tr("centerViewport.liquify2")}
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(liquifyActive ? "hand" : "liquify");
                    }}
                  >
                    <Waves size={14} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    className={`pill-btn pill-icon-btn ${dodgeBurnActive ? "accent-active" : ""}`}
                    aria-pressed={dodgeBurnActive}
                    disabled={!basePreview}
                    title={tr("centerViewport.dodgeAndBurnBrush")}
                    aria-label={tr("centerViewport.dodgeAndBurn2")}
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(dodgeBurnActive ? "hand" : "dodge_burn");
                    }}
                  >
                    <Contrast size={14} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    className={`pill-btn pill-icon-btn ${freqSepActive ? "accent-active" : ""}`}
                    aria-pressed={freqSepActive}
                    disabled={!basePreview}
                    title={tr("centerViewport.twoLayerFrequencyBrushF")}
                    aria-label={tr("centerViewport.frequenciesF")}
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(freqSepActive ? "hand" : "frequency_separation");
                    }}
                  >
                    <Layers2 size={14} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    className={`pill-btn pill-icon-btn ${repairActive && tool === "protect" ? "accent-active" : ""}`}
                    aria-pressed={repairActive && tool === "protect"}
                    disabled={!basePreview}
                    title={tr("centerViewport.protectMolesAndMakeupFromAi2")}
                    aria-label={tr("centerViewport.protectionBrush")}
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(repairActive && tool === "protect" ? "hand" : "protect");
                    }}
                  >
                    <ShieldCheck size={14} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    className={`pill-btn pill-icon-btn ${repairActive && tool !== "protect" ? "accent-active" : ""}`}
                    aria-pressed={repairActive && tool !== "protect"}
                    title={tr("centerViewport.healCloneOrRefineMasks")}
                    aria-label={tr("centerViewport.healingBrush")}
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(repairActive && tool !== "protect" ? "hand" : "heal");
                    }}
                  >
                    <WandSparkles size={14} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    className={`pill-btn pill-icon-btn ${localActive ? "accent-active" : ""}`}
                    aria-pressed={localActive}
                    title={tr("centerViewport.brushLinearAndRadialMasks")}
                    aria-label={tr("centerViewport.localMasks")}
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(localActive ? "hand" : "local");
                    }}
                  >
                    <Brush size={14} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    className={`pill-btn pill-icon-btn ${eyedropperActive ? "accent-active" : ""}`}
                    aria-pressed={eyedropperActive}
                    disabled={!basePreview}
                    title={tr("centerViewport.sampleWhiteBalanceI")}
                    aria-label={tr("centerViewport.whiteBalancePicker")}
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(eyedropperActive ? "hand" : "eyedropper");
                    }}
                  >
                    <Pipette size={14} aria-hidden="true" />
                  </button>
                  {onToggleRelightGizmo && (
                    <button
                      type="button"
                      className={`pill-btn pill-icon-btn ${relightGizmoActive ? "accent-active" : ""}`}
                      aria-pressed={relightGizmoActive}
                      disabled={!basePreview}
                      title={tr("centerViewport.dual3dStudioLightHandles")}
                      aria-label={tr("centerViewport.3dLightHandles")}
                      onClick={() => {
                        setPanToolLocked(false);
                        onToggleRelightGizmo(!relightGizmoActive);
                      }}
                    >
                      <Sun size={14} aria-hidden="true" />
                    </button>
                  )}
                </>
              )}
              {onChangeSoftProofMode && (
                <button
                  type="button"
                  className={`pill-btn ${softProofMode !== "off" ? "accent-active" : ""}`}
                  aria-pressed={softProofMode !== "off"}
                  disabled={!basePreview}
                  title={tr("centerViewport.cycleIccProofOffSrgbDisplay")}
                  aria-label={tr("centerViewport.iccSoftProof")}
                  onClick={() => {
                    const next: SoftProofMode =
                      softProofMode === "off" ? "srgb" : softProofMode === "srgb" ? "display_p3" : "off";
                    onChangeSoftProofMode(next);
                  }}
                >
                  <MonitorCheck size={13} aria-hidden="true" />
                  <span>{softProofMode === "off" ? tr("centerViewport.softProof") : softProofMode === "srgb" ? "sRGB" : "P3"}</span>
                </button>
              )}
              {onToggleGamutWarning && (
                <button
                  type="button"
                  className={`pill-btn pill-icon-btn ${gamutWarning ? "gamut-active" : ""}`}
                  aria-pressed={gamutWarning}
                  disabled={!basePreview}
                  title={tr("centerViewport.highlightColorsOutsideSrgbIncludingSaturated")}
                  aria-label={tr("centerViewport.gamutWarning")}
                  onClick={onToggleGamutWarning}
                >
                  <Palette size={14} aria-hidden="true" />
                </button>
              )}
              {onToggleClippingWarning && (
                <button
                  type="button"
                  className={`pill-btn pill-icon-btn ${clippingWarning ? "accent-active" : ""}`}
                  aria-pressed={clippingWarning}
                  disabled={!basePreview}
                  title={tr("centerViewport.clippedHighlightsInRedShadowsIn")}
                  aria-label={tr("centerViewport.clippingWarning")}
                  onClick={onToggleClippingWarning}
                >
                  <AlertTriangle size={14} aria-hidden="true" />
                </button>
              )}
              <button
                type="button"
                className={`pill-btn pill-icon-btn ${showFaceOverlay ? "active" : ""}`}
                aria-pressed={showFaceOverlay}
                title={tr("centerViewport.showOrHideFaceBrackets")}
                aria-label={tr("centerViewport.toggleFaceBrackets")}
                disabled={!basePreview?.face_regions.length}
                onClick={() => setShowFaceOverlay((v) => !v)}
              >
                <ScanFace size={14} aria-hidden="true" />
              </button>
              <button
                type="button"
                className={`pill-btn pill-icon-btn ${livePreview ? "accent-active" : ""}`}
                aria-pressed={livePreview}
                title={tr("centerViewport.refreshAutomaticallyAfterEdits")}
                aria-label={tr("centerViewport.livePreview")}
                onClick={() => onLivePreview(!livePreview)}
              >
                <Zap size={13} aria-hidden="true" />
              </button>
              <button
                type="button"
                className={`pill-btn pill-icon-btn ${previewBusy ? "is-spinning" : ""}`}
                aria-label={tr("centerViewport.refreshPreview")}
                title={tr("centerViewport.renderNow")}
                disabled={!sourcePath || previewBusy}
                onClick={handleRetryPreview}
              >
                <RefreshCw size={13} aria-hidden="true" />
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="library-empty empty-atelier-stage">
          <div className="empty-atelier-frame">
            <span className="atelier-corner tl" aria-hidden="true" />
            <span className="atelier-corner tr" aria-hidden="true" />
            <span className="atelier-corner bl" aria-hidden="true" />
            <span className="atelier-corner br" aria-hidden="true" />
            <div className="empty-icon-ring"><ImageIcon size={24} aria-hidden="true" /></div>
            <h2 className="empty-atelier-title">{tr("centerViewport.dropPhotosOrAFolderTo")}</h2>
            <p className="empty-atelier-sub">{tr("centerViewport.fastRawConversion16BitGrading")}</p>
            <div className="empty-atelier-formats" aria-label={tr("centerViewport.supportedFormats")}>
              <span>ARW</span>
              <span>CR3</span>
              <span>NEF</span>
              <span>RAF</span>
              <span>DNG</span>
              <span>{tr("centerViewport.tiff16Bit")}</span>
              <span>JPEG</span>
            </div>
          </div>
        </div>
      )}

      {(domDragOver || isDraggingOver) && (
        <div className="canvas-drop-overlay" aria-live="polite">
          <div className="canvas-drop-card">
            <ImageIcon size={28} aria-hidden="true" />
            <strong>{tr("centerViewport.dropToImportPhotosOrFolders")}</strong>
            <small>{tr("centerViewport.addsToFilmstripOriginalsStayUntouched")}</small>
          </div>
        </div>
      )}
    </section>
  );
}
