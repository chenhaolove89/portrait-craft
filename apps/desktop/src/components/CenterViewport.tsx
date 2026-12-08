import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, DragEvent, PointerEvent as ReactPointerEvent, WheelEvent as ReactWheelEvent } from "react";
import {
  Brush,
  Columns2,
  Contrast,
  Crop,
  Eye,
  Hand,
  Image as ImageIcon,
  MoveHorizontal,
  Pipette,
  RefreshCw,
  ScanFace,
  ShieldCheck,
  SplitSquareHorizontal,
  WandSparkles,
  Waves,
  X,
  Zap,
} from "lucide-react";
import { getPreviewUrl } from "../services/client";
import { parseDroppedUriList } from "../services/fileDrop";
import { resolveBrushCanvasActive } from "../services/local";
import { maskForTool } from "../services/manualRepair";
import type { RepairEditorState } from "../services/manualRepair";
import {
  clampPan,
  computeFitScale,
  computeVisibleCropRect,
  isCropContainedInRoi,
  resolveEffectiveScale,
} from "../services/viewport";
import type { ViewportSize, ZoomMode } from "../services/viewport";
import type {
  BrushStroke,
  DodgeBurnStroke,
  EditPreview,
  Framing,
  LocalAdjustment,
  ManualLiquifyStroke,
  PreviewCropRect,
  SourcePoint,
  WorkbenchRecipe,
} from "../types/api";
import { CropFloatingBar, CropStraightenOverlay } from "./CropStraightenOverlay";
import { DodgeBurnCanvas } from "./DodgeBurnCanvas";
import type { DodgeBurnEditorState } from "./DodgeBurnCanvas";
import { LiquifyCanvas } from "./LiquifyCanvas";
import type { LiquifyEditorState } from "./LiquifyCanvas";
import { LocalGradientOverlay } from "./LocalGradientOverlay";
import { LocalMaskCanvas } from "./LocalMaskCanvas";
import type { LocalEditorState } from "./LocalBrushControls";

interface CenterViewportProps {
  sourcePath: string;
  editPreview: EditPreview | null;
  fitPreview: EditPreview | null;
  renderedFraming: Framing;
  previewBusy: boolean;
  previewCurrent: boolean;
  previewReady: boolean;
  livePreview: boolean;
  onLivePreview: (enabled: boolean) => void;
  onPreview: () => void;
  zoomMode: ZoomMode;
  onZoomMode: (mode: ZoomMode) => void;
  holdingBefore: boolean;
  onHoldingBefore: (holding: boolean) => void;
  panKeyActive: boolean;
  onRequestRoi: (cropRect: PreviewCropRect) => void;
  onDropFiles: (paths: string[], rawFiles?: File[]) => void;
  isDraggingOver?: boolean;
  recipe: WorkbenchRecipe;
  localEditorState: LocalEditorState;
  showClothingMask: boolean;
  onLocalStroke: (layerId: string, stroke: BrushStroke) => void;
  repairEditor: RepairEditorState;
  onRepairStroke: (stroke: BrushStroke) => void;
  onPickCloneSource: (source: SourcePoint) => void;
  selectedFace: number | null;
  onSelectFace: (faceIndex: number) => void;
  onQuickToolAction?: (kind: "hand" | "heal" | "protect" | "dodge_burn" | "local" | "crop" | "liquify" | "eyedropper") => void;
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
  onLocalUpdateLayer?: (layer: LocalAdjustment, commit: boolean, label: string) => void;
  wbEyedropperActive?: boolean;
  onSampleWhiteBalance?: (point: SourcePoint) => void;
}

const VIEWS = [
  ["after", "效果"],
  ["split", "卷帘"],
  ["compare", "双屏"],
] as const;

export function CenterViewport({
  sourcePath,
  editPreview,
  fitPreview,
  renderedFraming,
  previewBusy,
  previewCurrent,
  previewReady,
  livePreview,
  onLivePreview,
  onPreview,
  zoomMode,
  onZoomMode,
  holdingBefore,
  onHoldingBefore,
  panKeyActive,
  onRequestRoi,
  onDropFiles,
  isDraggingOver = false,
  recipe,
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
  onLocalUpdateLayer,
  wbEyedropperActive = false,
  onSampleWhiteBalance,
}: CenterViewportProps) {
  const [view, setView] = useState<(typeof VIEWS)[number][0] | "before">("after");
  const [wipePercent, setWipePercent] = useState(50);
  const [showFaceOverlay, setShowFaceOverlay] = useState(true);
  const [panToolLocked, setPanToolLocked] = useState(false);
  const [customScale, setCustomScale] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [domDragOver, setDomDragOver] = useState(false);
  const [paneSize, setPaneSize] = useState<ViewportSize>({ width: 900, height: 640 });

  const [paneElement, setPaneElement] = useState<HTMLDivElement | null>(null);
  const primaryPaneRef = useRef<HTMLDivElement | null>(null);
  const attachPrimaryPane = useCallback((node: HTMLDivElement | null) => {
    primaryPaneRef.current = node;
    setPaneElement((current) => (current === node ? current : node));
  }, []);
  const splitWrapRef = useRef<HTMLDivElement>(null);
  const draggingSplit = useRef(false);
  const panDragRef = useRef<{ startX: number; startY: number; origPanX: number; origPanY: number } | null>(null);
  const lastRoiRequestKey = useRef("");
  const onRequestRoiRef = useRef(onRequestRoi);
  onRequestRoiRef.current = onRequestRoi;

  const basePreview = fitPreview ?? editPreview;
  const framedSize: [number, number] = useMemo(() => {
    if (editPreview?.framed_size && editPreview.framed_size[0] > 0) return editPreview.framed_size;
    if (fitPreview?.framed_size && fitPreview.framed_size[0] > 0) return fitPreview.framed_size;
    if (basePreview?.source_size && basePreview.source_size[0] > 0) return basePreview.source_size;
    return [1440, 960];
  }, [basePreview, editPreview, fitPreview]);

  useEffect(() => {
    setWipePercent(50);
    setPan({ x: 0, y: 0 });
    lastRoiRequestKey.current = "";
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
  const cropActive = Boolean(cropMode && draftFraming && onDraftFramingChange && onConfirmCrop && onCancelCrop && onResetCrop);
  const eyedropperActive = Boolean(wbEyedropperActive && !cropActive);
  const liquifyActive = Boolean(liquifyState?.active && !cropActive && !eyedropperActive);
  const dodgeBurnActive = Boolean(dodgeBurnState?.active && !cropActive && !eyedropperActive && !liquifyActive);
  const localActive = localEditorState.toolActive && !!localLayer && !cropActive && !liquifyActive && !dodgeBurnActive && !eyedropperActive;
  const mask = maskForTool(tool);
  const repairActive = tool !== null && !cropActive && !liquifyActive && !dodgeBurnActive && !eyedropperActive;
  const hairline = recipe.adjustments.facial_details.flyaway_removal;
  const repairCount = mask
    ? (recipe.adjustments.mask_corrections[mask]?.length ?? 0)
    : recipe.adjustments.repairs.length;
  const canRepair = repairActive && repairCount < 64 &&
    (!mask || mask === "protect" || !!basePreview?.faces) &&
    (mask !== "hairline" || (hairline.enabled && hairline.strength > 0));

  useEffect(() => {
    if (localActive || tool || cropActive || liquifyActive || dodgeBurnActive || eyedropperActive) {
      setView("after");
      setPanToolLocked(false);
    }
  }, [cropActive, dodgeBurnActive, eyedropperActive, liquifyActive, localActive, tool]);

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
  const roiReady = Boolean(
    editPreview?.full_resolution_roi &&
      editPreview.roi_box &&
      isCropContainedInRoi(visibleCropRect, framedSize, editPreview.roi_box),
  );

  useEffect(() => {
    lastRoiRequestKey.current = "";
  }, [basePreview?.after, previewCurrent]);

  useEffect(() => {
    if (!sourcePath || !highResActive || !basePreview || !previewCurrent) return;
    if (roiReady) return;
    const reqKey = JSON.stringify([
      sourcePath,
      basePreview.after.slice(-48),
      Math.round(visibleCropRect.x * 200),
      Math.round(visibleCropRect.y * 200),
      Math.round(visibleCropRect.width * 200),
      Math.round(visibleCropRect.height * 200),
      zoomMode,
    ]);
    if (reqKey === lastRoiRequestKey.current) return;
    const timer = window.setTimeout(() => {
      lastRoiRequestKey.current = reqKey;
      onRequestRoiRef.current(visibleCropRect);
    }, 110);
    return () => window.clearTimeout(timer);
  }, [basePreview, highResActive, previewCurrent, roiReady, sourcePath, visibleCropRect, zoomMode]);

  const effectiveView = holdingBefore && basePreview ? "before" : view;
  const showingBefore = !basePreview || effectiveView === "before";
  const comparing = !!basePreview && effectiveView === "compare";
  const splitting = !!basePreview && effectiveView === "split";

  const fallbackSource = sourcePath ? getPreviewUrl(sourcePath) : null;
  const baseBeforeSrc = basePreview?.before ?? fallbackSource;
  const baseAfterSrc = basePreview?.after ?? fallbackSource;
  const activeRoiBox = editPreview?.full_resolution_roi ? editPreview.roi_box : null;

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

  function updateWipeFromClientX(clientX: number) {
    const rect = splitWrapRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    setWipePercent(pct);
  }

  function handleSplitPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (panKeyActive || panToolLocked) return;
    draggingSplit.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    updateWipeFromClientX(event.clientX);
  }

  function handleSplitPointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    if (!draggingSplit.current) return;
    updateWipeFromClientX(event.clientX);
  }

  function handleSplitPointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    if (!draggingSplit.current) return;
    draggingSplit.current = false;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  }

  function handlePaneWheel(event: ReactWheelEvent<HTMLDivElement>) {
    if (!sourcePath || !basePreview) return;
    event.preventDefault();
    const boundsNode = primaryPaneRef.current ?? event.currentTarget;
    const rect = boundsNode.getBoundingClientRect();
    const pointerX = event.clientX - (rect.left + rect.width * 0.5);
    const pointerY = event.clientY - (rect.top + rect.height * 0.5);
    const factor = Math.exp(-event.deltaY * 0.0014);
    const nextScale = Math.max(Math.min(fitScale * 0.5, 0.25), Math.min(4, effectiveScale * factor));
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
  }

  const effectivePanActive = panKeyActive || panToolLocked;
  const canDragPan = effectivePanActive || (zoomMode !== "fit" && !localActive && !repairActive && !cropActive && !liquifyActive && !dodgeBurnActive && !eyedropperActive);

  function handlePanePointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.button !== 0 && event.button !== 1) return;
    const target = event.target as HTMLElement;
    if (target.closest("button, .split-divider, .floating-canvas-pill, .crop-floating-bar, .crop-overlay-stage, .local-gradient-overlay")) return;
    if (!canDragPan && event.button !== 1) return;
    if (splitting && !effectivePanActive && event.button === 0) return;
    event.preventDefault();
    panDragRef.current = {
      startX: event.clientX,
      startY: event.clientY,
      origPanX: clampedPan.panX,
      origPanY: clampedPan.panY,
    };
    setIsPanning(true);
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function handlePanePointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const drag = panDragRef.current;
    if (!drag) return;
    const nextX = drag.origPanX + (event.clientX - drag.startX);
    const nextY = drag.origPanY + (event.clientY - drag.startY);
    const bounded = clampPan(nextX, nextY, framedSize, effectiveScale, paneSize);
    setPan({ x: bounded.panX, y: bounded.panY });
  }

  function handlePanePointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    if (!panDragRef.current) return;
    panDragRef.current = null;
    setIsPanning(false);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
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
  const showOverlayControls = previewReady && !comparing && !showingBefore && !!basePreview;
  const liquifyModeLabel: Record<string, string> = {
    push: "推拉刷",
    reconstruct: "重建刷",
    freeze_paint: "冻结保护",
    freeze_erase: "擦除冻结",
  };
  const activeBrushLabel = cropActive
    ? null
    : eyedropperActive
      ? "白平衡吸管 · 请点击画面中性灰或白色区域"
      : liquifyActive && liquifyState
        ? `手工液化 · ${liquifyModeLabel[liquifyState.mode] ?? "推拉"}`
        : dodgeBurnActive && dodgeBurnState
          ? `中性灰 · ${dodgeBurnState.mode === "dodge" ? "减淡提亮 (Dodge)" : "加深修容 (Burn)"} · ${{ shadows: "阴影", midtones: "中间调", highlights: "高光" }[dodgeBurnState.range]}`
          : repairActive
            ? ({ protect: "护痣 / 护妆保护画笔（AI 免疫区）", heal: "修复瑕疵", clone: "仿制图章", skin: "皮肤蒙版", hairline: "发际蒙版" }[tool!] ?? "修复工具")
            : localActive
              ? `局部调整 · ${localLayer?.name ?? "图层"}`
              : null;

  function renderLayerStack(kind: "before" | "after") {
    const baseSrc = kind === "before" ? baseBeforeSrc : baseAfterSrc;
    const roiSrc = kind === "before" ? editPreview?.before : editPreview?.after;
    return (
      <>
        {baseSrc && (
          <img
            src={baseSrc}
            alt={kind === "before" ? "原图预览" : "精修效果预览"}
            className="viewer-photo viewer-base-photo"
            draggable={false}
          />
        )}
        {highResActive && activeRoiBox && roiSrc && roiOverlayStyle && (
          <img
            src={roiSrc}
            alt={kind === "before" ? "原图 1:1 高清区域" : "精修 1:1 高清区域"}
            className="viewer-roi-layer"
            style={roiOverlayStyle}
            draggable={false}
          />
        )}
      </>
    );
  }

  return (
    <section
      className={`edit-viewer ${domDragOver || isDraggingOver ? "is-drop-active" : ""}`}
      aria-label="编辑画布"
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
          className={`viewer-stage ${comparing ? "comparing" : ""} ${canDragPan ? "can-pan" : ""} ${isPanning ? "is-panning" : ""}`}
          aria-busy={previewBusy}
        >
          {comparing && basePreview && (
            <div
              className="viewer-pane viewer-pane-linked"
              onWheel={handlePaneWheel}
              onPointerDown={handlePanePointerDown}
              onPointerMove={handlePanePointerMove}
              onPointerUp={handlePanePointerUp}
              onPointerCancel={handlePanePointerUp}
            >
              <span className="viewer-image-label">原图 · {zoomPercent}%</span>
              <div className="preview-image-wrap viewport-canvas-stage" style={stageTransformStyle}>
                {renderLayerStack("before")}
              </div>
            </div>
          )}

          <div
            className="viewer-pane viewer-pane-linked"
            onWheel={handlePaneWheel}
            onPointerDown={handlePanePointerDown}
            onPointerMove={handlePanePointerMove}
            onPointerUp={handlePanePointerUp}
            onPointerCancel={handlePanePointerUp}
          >
            <div ref={attachPrimaryPane} className="viewer-safe-bounds" aria-hidden="true" />
            {comparing && <span className="viewer-image-label viewer-label-after">精修 · {zoomPercent}%</span>}
            {splitting && basePreview ? (
              <div
                ref={splitWrapRef}
                className="preview-image-wrap viewport-canvas-stage split-curtain"
                style={{ ...stageTransformStyle, "--wipe": `${wipePercent}%` } as CSSProperties}
                onPointerDown={handleSplitPointerDown}
                onPointerMove={handleSplitPointerMove}
                onPointerUp={handleSplitPointerUp}
                onPointerCancel={handleSplitPointerUp}
              >
                {renderLayerStack("after")}
                <div className="split-before-clip" aria-hidden="true">
                  {renderLayerStack("before")}
                </div>
                <span className="viewer-image-label">原图</span>
                <span className="viewer-image-label viewer-label-after viewer-label-right">精修</span>
                <div
                  className="split-divider"
                  role="slider"
                  tabIndex={0}
                  aria-label="前后对比卷帘位置"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(wipePercent)}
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
                  }}
                >
                  <span className="split-handle"><MoveHorizontal size={14} aria-hidden="true" /></span>
                </div>
              </div>
            ) : (
              <div className="preview-image-wrap viewport-canvas-stage" style={stageTransformStyle}>
                {holdingBefore && <span className="viewer-image-label">原图对比 · 松开恢复精修</span>}
                {renderLayerStack(showingBefore ? "before" : "after")}
                {cropActive && basePreview && draftFraming && onDraftFramingChange && (
                  <CropStraightenOverlay
                    sourceSize={basePreview.source_size}
                    draftFraming={draftFraming}
                    onDraftChange={onDraftFramingChange}
                  />
                )}
                {eyedropperActive && onSampleWhiteBalance && (
                  <div
                    className="wb-eyedropper-overlay"
                    role="button"
                    tabIndex={0}
                    aria-label="白平衡吸管取点区域"
                    onPointerDown={(event) => {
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
                    {showClothingMask && !repairActive && !liquifyActive && !dodgeBurnActive && basePreview.clothing_mask && (
                      <img src={basePreview.clothing_mask} alt="衣物蒙版" className="clothing-mask-overlay" />
                    )}
                    {mask && repairEditor.showMask && !liquifyActive && !dodgeBurnActive &&
                      basePreview.portrait_mask_target === mask && basePreview.portrait_mask && (
                        <img src={basePreview.portrait_mask} alt="人像修正蒙版" className="clothing-mask-overlay" />
                      )}
                    {liquifyActive && liquifyState && onLiquifyStroke && onFreezeStroke ? (
                      <LiquifyCanvas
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
                        preview={basePreview}
                        framing={renderedFraming}
                        strokes={recipe.adjustments.dodge_burn_strokes ?? []}
                        state={dodgeBurnState}
                        suspended={effectivePanActive || isPanning}
                        onStroke={onDodgeBurnStroke}
                      />
                    ) : !repairActive && localActive && localLayer && (localMaskType === "linear_gradient" || localMaskType === "radial_gradient") && onLocalUpdateLayer ? (
                      <LocalGradientOverlay
                        preview={basePreview}
                        framing={renderedFraming}
                        layer={localLayer}
                        showMask={localEditorState.showMask}
                        suspended={effectivePanActive || isPanning}
                        onUpdateLayer={onLocalUpdateLayer}
                      />
                    ) : (
                      <LocalMaskCanvas
                        key={tool ?? localLayer?.id ?? "local"}
                        preview={basePreview}
                        framing={renderedFraming}
                        strokes={
                          tool === "protect"
                            ? (recipe.adjustments.mask_corrections.protect ?? [])
                            : (!repairActive && localLayer?.visible ? localLayer.strokes : undefined)
                        }
                        maskColor={tool === "protect" ? "#48d48a" : "#f0a15c"}
                        opacity={repairActive ? 1 : localLayer?.opacity}
                        brush={repairActive ? repairEditor.brush : localEditorState.brush}
                        active={resolveBrushCanvasActive({
                          panKeyActive: effectivePanActive,
                          isPanning,
                          repairActive,
                          canRepair,
                          localActive,
                          localLayerVisible: !!localLayer?.visible,
                          localStrokeCount: localLayer?.strokes.length ?? 0,
                          localMaskType,
                        })}
                        showMask={repairActive ? repairEditor.showMask : localEditorState.showMask}
                        cloneSource={tool === "clone" ? repairEditor.cloneSource : undefined}
                        onPickSource={tool === "clone" ? onPickCloneSource : undefined}
                        label={tool === "protect" ? "AI 保护画布" : repairActive ? "手动修复画布" : "局部蒙版画布"}
                        onStroke={repairActive ? onRepairStroke : (stroke) => {
                          if (localLayer) onLocalStroke(localLayer.id, stroke);
                        }}
                      />
                    )}
                    {showFaceOverlay && !localActive && !repairActive && !liquifyActive && !dodgeBurnActive && basePreview.face_regions.map((region) => (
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
                          title={`点击独立精修人物 ${region.face_index + 1}`}
                          aria-label={`调节人物 ${region.face_index + 1}`}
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
          </div>

          {effectivePanActive && (
            <div className="viewer-pan-hint" role="status">
              <Hand size={13} aria-hidden="true" /> 抓手模式 · 拖动平移画布
            </div>
          )}

          {(previewBusy || (basePreview && !previewCurrent)) && (
            <div className="viewer-render-state" role="status">
              <span className={`render-pulse ${previewBusy ? "busy" : ""}`} aria-hidden="true" />
              <span>{previewBusy ? (highResActive ? "正在渲染 1:1 高清区域…" : "正在精修渲染…") : "参数已更新，待刷新"}</span>
            </div>
          )}

          {activeBrushLabel && (
            <div className="viewer-brush-pill pc-glass-l2" role="status">
              <span>{activeBrushLabel}</span>
              {onQuickToolAction && (
                <button
                  type="button"
                  className="pill-close-btn"
                  aria-label="退出画笔模式回到抓手"
                  title="退出画笔模式"
                  onClick={() => onQuickToolAction("hand")}
                >
                  <X size={12} aria-hidden="true" />
                </button>
              )}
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
          <div className="floating-canvas-pill pc-glass-l2" role="toolbar" aria-label="画布悬浮工具栏">
            <div className="pill-group" role="group" aria-label="画布缩放">
              <button
                type="button"
                className={`pill-btn ${zoomMode === "fit" ? "active" : ""}`}
                aria-pressed={zoomMode === "fit"}
                disabled={!basePreview}
                title="适应屏幕 (快捷键 0)"
                onClick={() => {
                  onZoomMode("fit");
                  setPan({ x: 0, y: 0 });
                }}
              >
                适应
              </button>
              <button
                type="button"
                className={`pill-btn tnum ${zoomMode === "100" ? "active" : ""}`}
                aria-pressed={zoomMode === "100"}
                disabled={!basePreview}
                title="100% 原生像素高清 ROI (快捷键 1)"
                onClick={() => onZoomMode("100")}
              >
                100%
              </button>
              <button
                type="button"
                className={`pill-btn tnum ${zoomMode === "200" ? "active" : ""}`}
                aria-pressed={zoomMode === "200"}
                disabled={!basePreview}
                title="200% 超清局部检视 (快捷键 2)"
                onClick={() => onZoomMode("200")}
              >
                200%
              </button>
              {(zoomMode === "fit" || zoomMode === "custom") && (
                <span className="pill-zoom-readout tnum" aria-label="当前缩放倍率">{zoomPercent}%</span>
              )}
            </div>

            <span className="pill-divider" aria-hidden="true" />

            <div className="pill-group" role="group" aria-label="比对模式">
              <button
                type="button"
                className={`pill-btn ${(basePreview ? view : "before") === "after" ? "active" : ""}`}
                aria-pressed={(basePreview ? view : "before") === "after"}
                disabled={!sourcePath || !basePreview}
                onClick={() => setView("after")}
              >
                效果
              </button>
              <button
                type="button"
                className={`pill-btn ${view === "split" ? "active" : ""}`}
                aria-pressed={view === "split"}
                disabled={!sourcePath || !basePreview || localActive || repairActive || cropActive || liquifyActive || dodgeBurnActive || eyedropperActive}
                title="开启可拖动卷帘分屏对比"
                onClick={() => setView((v) => (v === "split" ? "after" : "split"))}
              >
                <SplitSquareHorizontal size={13} aria-hidden="true" />
                <span>卷帘</span>
              </button>
              <button
                type="button"
                className={`pill-btn ${view === "compare" ? "active" : ""}`}
                aria-pressed={view === "compare"}
                disabled={!sourcePath || !basePreview || localActive || repairActive || cropActive || liquifyActive || dodgeBurnActive || eyedropperActive}
                title="左右双屏联动对比"
                onClick={() => setView((v) => (v === "compare" ? "after" : "compare"))}
              >
                <Columns2 size={13} aria-hidden="true" />
                <span>双屏</span>
              </button>
              {basePreview && view !== "before" && (
                <button
                  type="button"
                  className={`pill-btn hold-orig-btn ${holdingBefore ? "accent-active" : ""}`}
                  title="按住快速查看原图 (快捷键 \ )"
                  aria-label="按住看原图"
                  onPointerDown={() => onHoldingBefore(true)}
                  onPointerUp={() => onHoldingBefore(false)}
                  onPointerLeave={() => onHoldingBefore(false)}
                  onPointerCancel={() => onHoldingBefore(false)}
                >
                  <Eye size={13} aria-hidden="true" />
                  <span>原图</span>
                </button>
              )}
            </div>

            <span className="pill-divider" aria-hidden="true" />

            <div className="pill-group" role="group" aria-label="画布工具">
              <button
                type="button"
                className={`pill-btn pill-icon-btn ${effectivePanActive || (!repairActive && !localActive && !cropActive && !liquifyActive && !dodgeBurnActive && !eyedropperActive && zoomMode !== "fit") ? "active" : ""}`}
                aria-pressed={panToolLocked}
                title="抓手平移（长按 Space 或放大后拖动）"
                aria-label="抓手平移"
                onClick={() => {
                  if (repairActive || localActive || cropActive || liquifyActive || dodgeBurnActive || eyedropperActive) {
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
                    title="构图裁切、任意拉直与透视校正 (快捷键 C)"
                    aria-label="裁切拉直"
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
                    title="画布手工液化推拉与冻结保护 (快捷键 L)"
                    aria-label="手工液化"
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
                    title="手工中性灰加深 / 减淡画笔 (Dodge & Burn)"
                    aria-label="中性灰加深减淡"
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(dodgeBurnActive ? "hand" : "dodge_burn");
                    }}
                  >
                    <Contrast size={14} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    className={`pill-btn pill-icon-btn ${repairActive && tool === "protect" ? "accent-active" : ""}`}
                    aria-pressed={repairActive && tool === "protect"}
                    disabled={!basePreview}
                    title="护痣 / 护妆保护画笔（AI 免疫保护区）"
                    aria-label="护痣保护画笔"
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
                    title="修复画笔 / 克隆 / 蒙版修正"
                    aria-label="修复画笔"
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
                    title="局部调整蒙版（画笔 / 线性 / 径向）"
                    aria-label="局部蒙版"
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
                    title="白平衡吸管取点 (快捷键 I)"
                    aria-label="白平衡吸管"
                    onClick={() => {
                      setPanToolLocked(false);
                      onQuickToolAction(eyedropperActive ? "hand" : "eyedropper");
                    }}
                  >
                    <Pipette size={14} aria-hidden="true" />
                  </button>
                </>
              )}
              <button
                type="button"
                className={`pill-btn pill-icon-btn ${showFaceOverlay ? "active" : ""}`}
                aria-pressed={showFaceOverlay}
                title="显示 / 隐藏人物四角取景标"
                aria-label="人脸取景标开关"
                disabled={!basePreview?.face_regions.length}
                onClick={() => setShowFaceOverlay((v) => !v)}
              >
                <ScanFace size={14} aria-hidden="true" />
              </button>
              <button
                type="button"
                className={`pill-btn pill-icon-btn ${livePreview ? "accent-active" : ""}`}
                aria-pressed={livePreview}
                title="参数变动后自动刷新预览"
                aria-label="实时预览"
                onClick={() => onLivePreview(!livePreview)}
              >
                <Zap size={13} aria-hidden="true" />
              </button>
              <button
                type="button"
                className={`pill-btn pill-icon-btn ${previewBusy ? "is-spinning" : ""}`}
                aria-label="刷新预览"
                title="立即刷新渲染"
                disabled={!sourcePath || previewBusy}
                onClick={onPreview}
              >
                <RefreshCw size={13} aria-hidden="true" />
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="library-empty">
          <div className="empty-icon-ring"><ImageIcon size={26} aria-hidden="true" /></div>
          <p>将照片或文件夹拖入此处，或在图库点击任意照片开始精修</p>
        </div>
      )}

      {(domDragOver || isDraggingOver) && (
        <div className="canvas-drop-overlay" aria-live="polite">
          <div className="canvas-drop-card">
            <ImageIcon size={28} aria-hidden="true" />
            <strong>松开立即导入照片 / 文件夹</strong>
            <small>自动加载至底部胶片带 · 绝不修改任何原图文件</small>
          </div>
        </div>
      )}
    </section>
  );
}
