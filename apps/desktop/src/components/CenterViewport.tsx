import { useEffect, useRef, useState } from "react";
import type { CSSProperties, PointerEvent as ReactPointerEvent, SyntheticEvent } from "react";
import { Eye, Image as ImageIcon, MoveHorizontal, RefreshCw, Users, Zap } from "lucide-react";
import { getPreviewUrl } from "../services/client";
import { maskForTool } from "../services/manualRepair";
import type { RepairEditorState } from "../services/manualRepair";
import type { BrushStroke, EditPreview, Framing, SourcePoint, WorkbenchRecipe } from "../types/api";
import { LocalMaskCanvas } from "./LocalMaskCanvas";
import type { LocalEditorState } from "./LocalBrushControls";

interface CenterViewportProps {
  sourcePath: string;
  editPreview: EditPreview | null;
  renderedFraming: Framing;
  previewBusy: boolean;
  previewCurrent: boolean;
  previewReady: boolean;
  livePreview: boolean;
  onLivePreview: (enabled: boolean) => void;
  onPreview: () => void;
  recipe: WorkbenchRecipe;
  localEditorState: LocalEditorState;
  showClothingMask: boolean;
  onLocalStroke: (layerId: string, stroke: BrushStroke) => void;
  repairEditor: RepairEditorState;
  onRepairStroke: (stroke: BrushStroke) => void;
  onPickCloneSource: (source: SourcePoint) => void;
  selectedFace: number | null;
  onSelectFace: (faceIndex: number) => void;
}

const VIEWS = [
  ["before", "原图"],
  ["after", "效果"],
  ["split", "卷帘"],
  ["compare", "并排"],
] as const;

function sizeToFit(event: SyntheticEvent<HTMLImageElement>) {
  const photo = event.currentTarget;
  photo.style.setProperty("--photo-ratio", String(photo.naturalWidth / photo.naturalHeight));
}

export function CenterViewport({
  sourcePath, editPreview, renderedFraming, previewBusy, previewCurrent, previewReady,
  livePreview, onLivePreview, onPreview, recipe, localEditorState, showClothingMask,
  onLocalStroke, repairEditor, onRepairStroke, onPickCloneSource, selectedFace, onSelectFace,
}: CenterViewportProps) {
  const [view, setView] = useState<(typeof VIEWS)[number][0]>("after");
  const [actualSize, setActualSize] = useState(false);
  const [wipePercent, setWipePercent] = useState(50);
  const [holdingBefore, setHoldingBefore] = useState(false);
  const splitWrapRef = useRef<HTMLDivElement>(null);
  const draggingSplit = useRef(false);

  useEffect(() => {
    setActualSize(false);
    setWipePercent(50);
  }, [sourcePath]);

  const { tool } = repairEditor;
  const localLayer = recipe.adjustments.local_adjustments.find((layer) => layer.id === localEditorState.layerId);
  const localActive = localEditorState.toolActive && !!localLayer;
  const mask = maskForTool(tool);
  const repairActive = tool !== null;
  const hairline = recipe.adjustments.facial_details.flyaway_removal;
  const repairCount = mask
    ? recipe.adjustments.mask_corrections[mask].length : recipe.adjustments.repairs.length;
  const canRepair = repairActive && repairCount < 64 &&
    (!mask || !!editPreview?.faces) && (mask !== "hairline" || (hairline.enabled && hairline.strength > 0));

  useEffect(() => {
    if (localActive || tool) setView("after");
  }, [localActive, tool]);

  const effectiveView = holdingBefore && editPreview ? "before" : view;
  const showingBefore = !editPreview || effectiveView === "before";
  const comparing = !!editPreview && effectiveView === "compare";
  const splitting = !!editPreview && effectiveView === "split";
  const filename = sourcePath.split(/[\\/]/).pop() || sourcePath;
  const source = editPreview
    ? (showingBefore ? editPreview.before : editPreview.after)
    : sourcePath ? getPreviewUrl(sourcePath) : null;

  function updateWipeFromClientX(clientX: number) {
    const rect = splitWrapRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    setWipePercent(pct);
  }

  function handleSplitPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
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

  return (
    <section className="edit-viewer" aria-label="编辑画布">
      <header className="viewer-toolbar">
        <div className="viewer-file" title={sourcePath}>
          <strong>{filename || "未选中照片"}</strong>
          <div className="viewer-meta-chips">
            {editPreview && <span className="meta-pill">{editPreview.source_size.join(" × ")}</span>}
            {editPreview && editPreview.faces > 0 && (
              <span className="meta-pill meta-pill-accent">
                <Users size={11} aria-hidden="true" />{editPreview.faces} 人
              </span>
            )}
          </div>
        </div>
        <div className="viewer-tools">
          <div className="workbench-segments" role="group" aria-label="对比视图">
            {VIEWS.map(([key, label]) => (
              <button type="button" key={key} aria-pressed={(editPreview ? view : "before") === key}
                disabled={!sourcePath || (!editPreview && key !== "before") || ((localActive || repairActive) && (key === "split" || key === "compare"))}
                onClick={() => setView(key)}>{label}</button>
            ))}
          </div>
          {editPreview && view !== "before" && (
            <button
              type="button"
              className={`btn btn-secondary hold-compare-btn ${holdingBefore ? "active" : ""}`}
              title="按住快速对比原图"
              aria-label="按住对比原图"
              onPointerDown={() => setHoldingBefore(true)}
              onPointerUp={() => setHoldingBefore(false)}
              onPointerLeave={() => setHoldingBefore(false)}
              onPointerCancel={() => setHoldingBefore(false)}
            >
              <Eye size={13} /><span>原图</span>
            </button>
          )}
          <div className="workbench-segments zoom-tools" role="group" aria-label="预览缩放">
            <button type="button" aria-pressed={!actualSize || comparing} disabled={!source || comparing}
              onClick={() => setActualSize(false)}>适应</button>
            <button type="button" title="按预览图的实际像素显示" aria-pressed={actualSize && !comparing}
              disabled={!source || comparing} onClick={() => setActualSize(true)}>1:1</button>
          </div>
          <button type="button" className="btn btn-secondary live-toggle" aria-pressed={livePreview}
            title="参数变动后自动刷新" onClick={() => onLivePreview(!livePreview)}>
            <Zap size={13} /><span>实时</span>
          </button>
          <button type="button" className={`btn btn-secondary btn-icon ${previewBusy ? "is-spinning" : ""}`}
            aria-label="刷新预览" title="刷新预览"
            disabled={!sourcePath || previewBusy} onClick={onPreview}><RefreshCw size={14} /></button>
        </div>
      </header>

      {source ? (
        <div className={`viewer-stage ${comparing ? "comparing" : ""}`} aria-busy={previewBusy}>
          {comparing && (
            <div className="viewer-pane">
              <span className="viewer-image-label">原图</span>
              <img className="viewer-photo" src={editPreview.before} alt="原图对照" onLoad={sizeToFit} draggable={false} />
            </div>
          )}
          <div className={`viewer-pane ${actualSize && !comparing ? "actual-size" : ""}`}>
            {comparing && <span className="viewer-image-label viewer-label-after">精修</span>}
            {splitting && editPreview ? (
              <div
                ref={splitWrapRef}
                className="preview-image-wrap split-curtain"
                style={{ "--wipe": `${wipePercent}%` } as CSSProperties}
                onPointerDown={handleSplitPointerDown}
                onPointerMove={handleSplitPointerMove}
                onPointerUp={handleSplitPointerUp}
                onPointerCancel={handleSplitPointerUp}
              >
                <img src={editPreview.after} alt="精修效果预览" className="viewer-photo" onLoad={sizeToFit} draggable={false} />
                <img src={editPreview.before} alt="原图卷帘对比" className="viewer-photo split-before-layer" onLoad={sizeToFit} draggable={false} />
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
                    if (event.key === "ArrowLeft") setWipePercent((v) => Math.max(0, v - 5));
                    if (event.key === "ArrowRight") setWipePercent((v) => Math.min(100, v + 5));
                  }}
                >
                  <span className="split-handle"><MoveHorizontal size={14} aria-hidden="true" /></span>
                </div>
              </div>
            ) : (
              <div className="preview-image-wrap">
                {holdingBefore && <span className="viewer-image-label">原图</span>}
                <img src={source} alt={showingBefore ? "原图预览" : "精修效果预览"}
                  className="viewer-photo" onLoad={sizeToFit} draggable={false} />
                {previewReady && !comparing && !showingBefore && editPreview && (
                  <>
                    {showClothingMask && !repairActive && editPreview.clothing_mask && (
                      <img src={editPreview.clothing_mask} alt="衣物蒙版" className="clothing-mask-overlay" />
                    )}
                    {mask && repairEditor.showMask &&
                      editPreview.portrait_mask_target === mask && editPreview.portrait_mask && (
                      <img src={editPreview.portrait_mask} alt="人像修正蒙版" className="clothing-mask-overlay" />
                    )}
                    <LocalMaskCanvas key={tool ?? localLayer?.id ?? "local"}
                      preview={editPreview} framing={renderedFraming}
                      strokes={!repairActive && localLayer?.visible ? localLayer.strokes : undefined}
                      opacity={repairActive ? 1 : localLayer?.opacity}
                      brush={repairActive ? repairEditor.brush : localEditorState.brush}
                      active={repairActive ? canRepair : localActive && !!localLayer.visible && localLayer.strokes.length < 64}
                      showMask={repairActive ? repairEditor.showMask : localEditorState.showMask}
                      cloneSource={tool === "clone" ? repairEditor.cloneSource : undefined}
                      onPickSource={tool === "clone" ? onPickCloneSource : undefined}
                      label={repairActive ? "手动修复画布" : "局部蒙版画布"}
                      onStroke={repairActive ? onRepairStroke : (stroke) => {
                        if (localLayer) onLocalStroke(localLayer.id, stroke);
                      }} />
                    {!localActive && !repairActive && editPreview.face_regions.map((region) => (
                      <button type="button" key={region.face_index}
                        className={`face-marker ${selectedFace === region.face_index ? "active" : ""}`}
                        style={{
                          left: `${(region.x + region.width / 2) * 100}%`,
                          top: `${(region.y + region.height * 0.14) * 100}%`,
                        }}
                        title={`点击独立精修人物 ${region.face_index + 1}`}
                        aria-label={`调节人物 ${region.face_index + 1}`}
                        aria-pressed={selectedFace === region.face_index}
                        onClick={() => onSelectFace(region.face_index)}>{region.face_index + 1}</button>
                    ))}
                  </>
                )}
              </div>
            )}
          </div>
          {(previewBusy || (editPreview && !previewCurrent)) && (
            <div className="viewer-render-state" role="status">
              <span className={`render-pulse ${previewBusy ? "busy" : ""}`} aria-hidden="true" />
              <span>{previewBusy ? "正在精修渲染…" : "参数已更新，待刷新"}</span>
            </div>
          )}
        </div>
      ) : (
        <div className="library-empty">
          <div className="empty-icon-ring"><ImageIcon size={26} /></div>
          <p>在图库双击或选一张照片开始精修</p>
        </div>
      )}
    </section>
  );
}
