import { useEffect, useState } from "react";
import { ExternalLink, Eye, Focus, Grid2X2, Image as ImageIcon, Layers, Sparkles } from "lucide-react";
import { getPreviewUrl } from "../services/client";
import type { CullFilter, CullingPatch, CullingState } from "../services/culling";
import type {
  BatchJobStatus,
  BrushStroke,
  EditPreview,
  FolderInspection,
  ImageTaskResult,
  WorkbenchRecipe,
} from "../types/api";
import { LocalMaskCanvas } from "./LocalMaskCanvas";
import type { LocalEditorState } from "./LocalBrushControls";
import { PhotoLibrary } from "./PhotoLibrary";
import type { DeliveryPanelProps } from "./DeliveryPanel";
import type { TetherPanelProps } from "./TetherPanel";

interface CenterViewportProps {
  activeJob: BatchJobStatus | null;
  selectedResult: ImageTaskResult | null;
  editorFeedback: string | null;
  editPreview: EditPreview | null;
  recipe: WorkbenchRecipe;
  localEditorState: LocalEditorState;
  showClothingMask: boolean;
  onLocalStroke: (layerId: string, stroke: BrushStroke) => void;
  selectedFace: number | null;
  sourcePath: string;
  inspection: FolderInspection | null;
  culling: CullingState;
  cullFilter: CullFilter;
  onCullFilter: (filter: CullFilter) => void;
  onCull: (path: string, patch: CullingPatch) => void;
  onPreviewPath: (path: string) => void;
  onSelectFace: (faceIndex: number) => void;
  onClosePreview: () => void;
  onSelectResult: (result: ImageTaskResult) => void;
  onOpenInPhotoCraft: (targetPath: string) => void;
  delivery: Omit<DeliveryPanelProps, "images" | "culling">;
  tether: TetherPanelProps;
}

export function CenterViewport({
  activeJob,
  selectedResult,
  editorFeedback,
  editPreview,
  recipe,
  localEditorState,
  showClothingMask,
  onLocalStroke,
  selectedFace,
  sourcePath,
  inspection,
  culling,
  cullFilter,
  onCullFilter,
  onCull,
  onPreviewPath,
  onSelectFace,
  onClosePreview,
  onSelectResult,
  onOpenInPhotoCraft,
  delivery,
  tether,
}: CenterViewportProps) {
  const [viewMode, setViewMode] = useState<"proof" | "face" | "after" | "before">("proof");
  const [showLibrary, setShowLibrary] = useState(true);
  const localLayer = recipe.adjustments.local_adjustments.find(
    (layer) => layer.id === localEditorState.layerId,
  );
  const localActive = localEditorState.toolActive && !!localLayer;
  useEffect(() => {
    if (localActive && editPreview) setViewMode("after");
  }, [editPreview, localActive]);
  const sourceActive = !!sourcePath && sourcePath !== selectedResult?.source_path;

  const editorTarget = sourceActive ? null :
    selectedResult?.output_psd_path || selectedResult?.output_export_path || null;
  const faceProof = sourceActive ? undefined : selectedResult?.output_detail_proof_path;
  const activeView = viewMode === "face" && !faceProof ? "proof" : viewMode;
  const showingBefore = activeView === "before";

  const previewPath = (() => {
    if (sourceActive) return sourcePath;
    if (!selectedResult) return null;
    if (activeView === "face") return faceProof;
    if (activeView === "proof" && selectedResult.output_proof_path) {
      return selectedResult.output_proof_path;
    }
    if (activeView === "before") {
      return selectedResult.source_path;
    }
    return selectedResult.output_export_path || selectedResult.output_proof_path;
  })();
  const previewSrc = editPreview
    ? (showingBefore ? editPreview.before : editPreview.after)
    : previewPath ? getPreviewUrl(previewPath) : null;
  const peak = editPreview ? Math.max(...editPreview.histogram, 1) : 1;

  return (
    <main className="panel panel-center">
      <header className="viewport-toolbar">
        {editPreview ? (
          <div className="toolbar-group">
            <button type="button" className={`tab-btn ${showingBefore ? "active" : ""}`}
              onClick={() => setViewMode("before")}>Original</button>
            <button type="button" className={`tab-btn ${!showingBefore ? "active" : ""}`}
              onClick={() => setViewMode("after")}>Adjusted Preview</button>
          </div>
        ) : <div className="toolbar-group">
          <button
            type="button"
            className={`tab-btn ${activeView === "proof" ? "active" : ""}`}
            onClick={() => setViewMode("proof")}
          >
            <Eye size={14} /> Before / After
          </button>
          {faceProof && (
            <button
              type="button"
              className={`tab-btn ${activeView === "face" ? "active" : ""}`}
              onClick={() => setViewMode("face")}
            >
              <Focus size={14} /> Face Detail
            </button>
          )}
          <button
            type="button"
            className={`tab-btn ${activeView === "after" ? "active" : ""}`}
            onClick={() => setViewMode("after")}
          >
            <Sparkles size={14} /> Retouched
          </button>
          <button
            type="button"
            className={`tab-btn ${activeView === "before" ? "active" : ""}`}
            onClick={() => setViewMode("before")}
          >
            <ImageIcon size={14} /> Original
          </button>
        </div>}

        <button type="button" className={`tab-btn ${showLibrary ? "active" : ""}`}
          disabled={!inspection || inspection.images.length === 0}
          aria-pressed={showLibrary} onClick={() => setShowLibrary((visible) => !visible)}>
          <Grid2X2 size={14} /> Library
        </button>

        {editPreview ? (
          <button type="button" className="btn btn-secondary" onClick={onClosePreview}>Close Preview</button>
        ) : <button
          type="button"
          className="btn btn-accent"
          disabled={!editorTarget}
          onClick={() => editorTarget && onOpenInPhotoCraft(editorTarget)}
        >
          <ExternalLink size={15} />
          <span>Open in PhotoCraft</span>
        </button>}
      </header>

      {editorFeedback && <div className="feedback-banner">{editorFeedback}</div>}

      <div className="comparison-stage">
        {previewSrc ? (
          <div className="preview-frame">
            <div className="preview-image-wrap">
              <img
                src={previewSrc}
                alt="Portrait comparison preview"
                className="preview-image"
              />
              {showClothingMask && !showingBefore && editPreview?.clothing_mask && (
                <img src={editPreview.clothing_mask} alt="Detected clothing mask"
                  className="preview-image clothing-mask-overlay" />
              )}
              {editPreview && (
                <LocalMaskCanvas preview={editPreview} framing={recipe.adjustments.framing}
                  layer={localLayer} brush={localEditorState.brush}
                  active={localActive && !showingBefore} showMask={localEditorState.showMask}
                  onStroke={onLocalStroke} />
              )}
              {!localActive && editPreview?.face_regions.map((region) => (
                <button
                  type="button"
                  key={region.face_index}
                  className={`face-marker ${selectedFace === region.face_index ? "active" : ""}`}
                  style={{
                    left: `${(region.x + region.width / 2) * 100}%`,
                    top: `${(region.y + region.height * 0.16) * 100}%`,
                  }}
                  title={`Adjust person ${region.face_index + 1}`}
                  aria-label={`Adjust person ${region.face_index + 1}`}
                  aria-pressed={selectedFace === region.face_index}
                  onClick={() => onSelectFace(region.face_index)}
                >
                  {region.face_index + 1}
                </button>
              ))}
            </div>
            {editPreview ? (
              !showingBefore && <div className="exposure-histogram" role="img" aria-label="Adjusted luminance histogram">
                {editPreview.histogram.map((value, index) => (
                  <span key={index} style={{ height: `${100 * Math.sqrt(value / peak)}%` }} />
                ))}
              </div>
            ) : <div className="preview-caption mono">{previewPath}</div>}
          </div>
        ) : (
          <div className="placeholder-stage">
            <div className="placeholder-box">
              <ImageIcon size={36} className="muted-icon" />
              <h2>Before / After Portrait Workspace</h2>
              <p>
                Select a completed portrait or run a non-destructive batch job to inspect
                skin texture preservation, side-by-side proofs, and layered PSD structure.
              </p>
            </div>
          </div>
        )}
      </div>

      {showLibrary && inspection && inspection.images.length > 0 ? (
        <PhotoLibrary images={inspection.images} selectedPath={sourcePath} culling={culling}
          filter={cullFilter} onFilter={onCullFilter} onCull={onCull} onSelect={onPreviewPath}
          delivery={delivery} tether={tether} />
      ) : (
      <div className="viewport-bottom-grid">
        <section className="detail-card">
          <div className="section-label">
            <Layers size={13} /> PSD Layer Plan & Export Summary
          </div>
          {selectedResult ? (
            <div className="layer-summary">
              <div className="artifact-paths">
                <div>
                  <span className="key">Status:</span>{" "}
                  <span className={`status-pill status-${selectedResult.status}`}>{selectedResult.status}</span>
                </div>
                <div>
                  <span className="key">Provider:</span>{" "}
                  <span className="mono">{selectedResult.compute_provider || "-"}</span>
                </div>
                {selectedResult.color_match_method && <div>
                  <span className="key">Color match:</span>{" "}
                  <span className="mono">{selectedResult.color_match_method}</span>
                </div>}
                {selectedResult.error && <div className="feedback-banner">{selectedResult.error}</div>}
                <div>
                  <span className="key">PSD:</span>{" "}
                  <span className="mono">
                    {selectedResult.output_psd_path || "Not generated (CLI unavailable)"}
                  </span>
                </div>
                <div>
                  <span className="key">Export:</span>{" "}
                  <span className="mono">{selectedResult.output_export_path || "-"}</span>
                </div>
              </div>
              <ul className="layer-list">
                {selectedResult.layers.map((layer) => (
                  <li key={layer.name} className="layer-row">
                    <span className="layer-name">{layer.name}</span>
                    <span className="layer-meta">
                      {layer.blend_mode} · {Math.round(layer.opacity * 100)}%
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <div className="empty-muted">No portrait frame selected.</div>
          )}
        </section>

        <section className="detail-card">
          <div className="section-label">
            Batch Frames {activeJob ? `(${activeJob.results.length})` : ""}
          </div>
          {activeJob && activeJob.results.length > 0 ? (
            <div className="frame-strip">
              {activeJob.results.map((item) => {
                const name = item.source_path.split(/[\\/]/).pop() || item.source_path;
                const isSelected = selectedResult?.source_path === item.source_path;
                return (
                  <button
                    key={item.source_path}
                    type="button"
                    className={`frame-pill ${isSelected ? "active" : ""}`}
                    onClick={() => onSelectResult(item)}
                  >
                    <span className="frame-name">{name}</span>
                    <span className={`status-dot dot-${item.status}`} />
                    <span className="frame-status">{item.status}</span>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="empty-muted">Run a job to inspect individual frame outputs.</div>
          )}
        </section>
      </div>
      )}
    </main>
  );
}
