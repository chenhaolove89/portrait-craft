import { useEffect, useState } from "react";
import type { SyntheticEvent } from "react";
import { Image as ImageIcon, RefreshCw, Zap } from "lucide-react";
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
  ["compare", "并排对比"],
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
  useEffect(() => setActualSize(false), [sourcePath]);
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

  const showingBefore = !editPreview || view === "before";
  const comparing = !!editPreview && view === "compare";
  const filename = sourcePath.split(/[\\/]/).pop() || sourcePath;
  const source = editPreview
    ? (showingBefore ? editPreview.before : editPreview.after)
    : sourcePath ? getPreviewUrl(sourcePath) : null;

  return (
    <section className="edit-viewer" aria-label="编辑画布">
      <header className="viewer-toolbar">
        <div className="viewer-file" title={sourcePath}>
          <strong>{filename || "未选中照片"}</strong>
          {editPreview && <span>{editPreview.source_size.join(" × ")}</span>}
        </div>
        <div className="viewer-tools">
          <div className="workbench-segments" role="group" aria-label="对比视图">
            {VIEWS.map(([key, label]) => (
              <button type="button" key={key} aria-pressed={(editPreview ? view : "before") === key}
                disabled={!sourcePath || (!editPreview && key !== "before")} onClick={() => setView(key)}>{label}</button>
            ))}
          </div>
          <div className="workbench-segments zoom-tools" role="group" aria-label="预览缩放">
            <button type="button" aria-pressed={!actualSize || comparing} disabled={!source || comparing}
              onClick={() => setActualSize(false)}>适应</button>
            <button type="button" title="按预览图的实际像素显示" aria-pressed={actualSize && !comparing}
              disabled={!source || comparing} onClick={() => setActualSize(true)}>1:1</button>
          </div>
          <button type="button" className="btn btn-secondary live-toggle" aria-pressed={livePreview}
            title="参数变动后自动刷新" onClick={() => onLivePreview(!livePreview)}><Zap size={14} /> 实时</button>
          <button type="button" className="btn btn-secondary btn-icon" aria-label="刷新预览" title="刷新预览"
            disabled={!sourcePath || previewBusy} onClick={onPreview}><RefreshCw size={15} /></button>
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
            {comparing && <span className="viewer-image-label">效果</span>}
            <div className="preview-image-wrap">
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
                        top: `${(region.y + region.height * 0.16) * 100}%`,
                      }}
                      title={`调节人物 ${region.face_index + 1}`}
                      aria-label={`调节人物 ${region.face_index + 1}`}
                      aria-pressed={selectedFace === region.face_index}
                      onClick={() => onSelectFace(region.face_index)}>{region.face_index + 1}</button>
                  ))}
                </>
              )}
            </div>
          </div>
          {(previewBusy || (editPreview && !previewCurrent)) && (
            <div className="viewer-render-state" role="status">{previewBusy ? "正在生成预览…" : "效果待刷新"}</div>
          )}
        </div>
      ) : (
        <div className="library-empty"><ImageIcon size={28} /><p>在图库选一张照片开始精修</p></div>
      )}
    </section>
  );
}
