import { tr, photoUnit } from "../i18n";
import { useEffect, useRef } from "react";
import { Check, ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Plus, Sparkles, Star, UserMinus, X } from "lucide-react";
import { getCulling } from "../services/culling";
import { isPhotoEdited } from "../services/workflowPipeline";
import type { CullingState } from "../services/culling";
import type { SelectionModifiers } from "../services/photoSelection";
import type { ImageEditHistory } from "../services/workspace";
import type { FolderInspection } from "../types/api";
import { PhotoThumbnail } from "./PhotoLibrary";

interface FilmstripProps {
  images: FolderInspection["images"];
  totalLibraryCount?: number;
  currentPath: string;
  selectedPaths: ReadonlySet<string>;
  culling: CullingState;
  histories: Record<string, ImageEditHistory>;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onSelect: (path: string, modifiers: SelectionModifiers) => void;
  onNavigate: (path: string) => void;
  onSelectAll: () => void;
  onRemoveFromPool?: (path: string) => void;
  onBackToLibrary?: () => void;
}

export function computeFilmstripWheelDelta(
  event: Pick<WheelEvent, "deltaX" | "deltaY" | "deltaMode">,
  clientWidth: number,
): number {
  const raw = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
  if (raw === 0) return 0;
  if (event.deltaMode === 1) return raw * 32;
  if (event.deltaMode === 2) return raw * Math.max(120, clientWidth * 0.85);
  return raw;
}

export function Filmstrip({
  images,
  totalLibraryCount,
  currentPath,
  selectedPaths,
  culling,
  histories,
  collapsed,
  onToggleCollapse,
  onSelect,
  onNavigate,
  onSelectAll,
  onRemoveFromPool,
  onBackToLibrary,
}: FilmstripProps) {
  const dockRef = useRef<HTMLElement>(null);
  const stripRef = useRef<HTMLDivElement>(null);
  const selectedRef = useRef<HTMLButtonElement>(null);
  const index = images.findIndex((photo) => photo.path === currentPath);
  const previous = images[index <= 0 ? images.length - 1 : index - 1];
  const next = images[index >= images.length - 1 ? 0 : index + 1];

  useEffect(() => {
    if (!collapsed) {
      selectedRef.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }, [collapsed, index, currentPath]);

  // Translate vertical mouse wheel scrolling on the filmstrip into smooth horizontal scrolling
  // and prevent wheel events from leaking to the canvas zoom layer underneath.
  useEffect(() => {
    const dock = dockRef.current;
    if (!dock || collapsed) return;
    const handleWheel = (event: WheelEvent) => {
      if (event.ctrlKey) return;
      const strip = stripRef.current;
      if (!strip) return;
      const delta = computeFilmstripWheelDelta(event, strip.clientWidth);
      if (delta === 0) return;
      event.preventDefault();
      event.stopPropagation();
      if (strip.scrollWidth > strip.clientWidth) {
        strip.scrollLeft += delta;
      }
    };
    dock.addEventListener("wheel", handleWheel, { passive: false });
    return () => dock.removeEventListener("wheel", handleWheel);
  }, [collapsed, images.length]);

  if (images.length < 1) return null;

  return (
    <section
      ref={dockRef}
      className={`workbench-filmstrip pc-glass-l1 ${collapsed ? "is-collapsed" : ""}`}
      aria-label={tr("filmstrip.filmstrip")}
    >
      <div className="filmstrip-bar">
        <div className="filmstrip-controls">
          <button
            type="button"
            className="btn btn-glass btn-icon"
            title={tr("filmstrip.previous")}
            aria-label={tr("publicReviewApp.previous")}
            disabled={images.length <= 1}
            onClick={() => previous && onNavigate(previous.path)}
          >
            <ChevronLeft size={15} aria-hidden="true" />
          </button>
          <span className="filmstrip-counter tnum" aria-live="polite">
            <span className="filmstrip-pool-tag">{tr("deliveryPanel.retouchQueue")}</span>
            {index < 0 ? tr("filmstrip.photos", { count: images.length }) : `${index + 1} / ${images.length}`}
            {typeof totalLibraryCount === "number" && totalLibraryCount > images.length && (
              <span className="filmstrip-total-hint">{tr("filmstrip.libraryCount", { count: totalLibraryCount })}</span>
            )}
          </span>
          <button
            type="button"
            className="btn btn-glass btn-icon"
            title={tr("filmstrip.next")}
            aria-label={tr("publicReviewApp.next")}
            disabled={images.length <= 1}
            onClick={() => next && onNavigate(next.path)}
          >
            <ChevronRight size={15} aria-hidden="true" />
          </button>
        </div>

        <div className="filmstrip-meta-actions">
          {selectedPaths.size > 1 && (
            <span className="filmstrip-sel-badge tnum">{tr("app.selected")} {selectedPaths.size} {photoUnit(selectedPaths.size)}</span>
          )}
          {onRemoveFromPool && currentPath && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => onRemoveFromPool(currentPath)}
              title={tr("filmstrip.removeFromRetouchQueueOriginalStays")}
            >
              <UserMinus size={12} aria-hidden="true" />
              <span>{tr("filmstrip.removeFromQueue")}</span>
            </button>
          )}
          {onBackToLibrary && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onBackToLibrary}
              title={tr("filmstrip.returnToLibraryToPickMore")}
            >
              <Plus size={12} aria-hidden="true" />
              <span>{tr("filmstrip.addPicks")}</span>
            </button>
          )}
          <button type="button" className="btn btn-glass btn-xs" onClick={onSelectAll} title={tr("filmstrip.selectAllQueuedPhotosCtrlA")}>
            {tr("filmstrip.selectAll")}{images.length})
          </button>
          <button
            type="button"
            className="btn btn-glass btn-xs filmstrip-collapse-btn"
            aria-expanded={!collapsed}
            onClick={onToggleCollapse}
            title={collapsed ? tr("filmstrip.expandFilmstrip") : tr("filmstrip.collapseFilmstripForMoreCanvasSpace")}
          >
            {collapsed ? <ChevronUp size={13} aria-hidden="true" /> : <ChevronDown size={13} aria-hidden="true" />}
            <span>{collapsed ? tr("filmstrip.showStrip") : tr("cloudGpuCard.collapse")}</span>
          </button>
        </div>
      </div>

      {!collapsed && (
        <div ref={stripRef} className="strip-photos">
          {images.map((photo) => {
            const current = photo.path === currentPath;
            const selected = selectedPaths.has(photo.path);
            const { flag, rating } = getCulling(culling, photo.path);
            const isEdited = isPhotoEdited(histories, photo.path);
            return (
              <button
                type="button"
                key={photo.path}
                ref={current ? selectedRef : undefined}
                className={`strip-photo ${isEdited ? "is-edited" : ""}`}
                aria-current={current ? "true" : undefined}
                aria-pressed={selected}
                aria-label={photo.filename}
                title={tr("filmstrip.ctrlMultipleShiftRange", { filename: photo.filename, value: isEdited ? " " + tr("filmstrip.edited") : "" })}
                onClick={(event) => onSelect(photo.path, event)}
              >
                <div className="strip-thumbnail">
                  <PhotoThumbnail path={photo.path} edge={160} />
                  {isEdited && (
                    <span className="edited-badge" title={tr("filmstrip.adjusted")} aria-label={tr("deliveryPanel.retouched")}>
                      <Sparkles size={10} aria-hidden="true" />
                    </span>
                  )}
                  {rating > 0 && (
                    <span className="strip-rating-badge tnum" aria-label={tr("publicReviewApp.stars2", { rating })}>
                      <Star size={9} fill="currentColor" aria-hidden="true" />{rating}
                    </span>
                  )}
                  {flag !== "none" && (
                    <span className={`flag-badge flag-${flag}`}>
                      {flag === "keep" ? <Check size={10} aria-hidden="true" /> : <X size={10} aria-hidden="true" />}
                    </span>
                  )}
                </div>
                <span>{photo.filename}</span>
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
