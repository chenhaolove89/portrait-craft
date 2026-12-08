import { useEffect, useRef } from "react";
import { Check, ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Sparkles, Star, X } from "lucide-react";
import { getCulling } from "../services/culling";
import type { CullingState } from "../services/culling";
import type { SelectionModifiers } from "../services/photoSelection";
import type { ImageEditHistory } from "../services/workspace";
import type { FolderInspection } from "../types/api";
import { PhotoThumbnail } from "./PhotoLibrary";

interface FilmstripProps {
  images: FolderInspection["images"];
  currentPath: string;
  selectedPaths: ReadonlySet<string>;
  culling: CullingState;
  histories: Record<string, ImageEditHistory>;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onSelect: (path: string, modifiers: SelectionModifiers) => void;
  onNavigate: (path: string) => void;
  onSelectAll: () => void;
}

export function Filmstrip({
  images,
  currentPath,
  selectedPaths,
  culling,
  histories,
  collapsed,
  onToggleCollapse,
  onSelect,
  onNavigate,
  onSelectAll,
}: FilmstripProps) {
  const selectedRef = useRef<HTMLButtonElement>(null);
  const index = images.findIndex((photo) => photo.path === currentPath);
  const previous = images[index <= 0 ? images.length - 1 : index - 1];
  const next = images[index >= images.length - 1 ? 0 : index + 1];

  useEffect(() => {
    if (!collapsed) {
      selectedRef.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }, [collapsed, index, currentPath]);

  if (images.length < 1) return null;

  return (
    <section
      className={`workbench-filmstrip pc-glass-l1 ${collapsed ? "is-collapsed" : ""}`}
      aria-label="底部胶片缩略带"
    >
      <div className="filmstrip-bar">
        <div className="filmstrip-controls">
          <button
            type="button"
            className="btn btn-glass btn-icon"
            title="上一张 (←)"
            aria-label="上一张"
            disabled={images.length <= 1}
            onClick={() => previous && onNavigate(previous.path)}
          >
            <ChevronLeft size={15} aria-hidden="true" />
          </button>
          <span className="filmstrip-counter tnum" aria-live="polite">
            {index < 0 ? `${images.length} 张` : `${index + 1} / ${images.length}`}
          </span>
          <button
            type="button"
            className="btn btn-glass btn-icon"
            title="下一张 (→)"
            aria-label="下一张"
            disabled={images.length <= 1}
            onClick={() => next && onNavigate(next.path)}
          >
            <ChevronRight size={15} aria-hidden="true" />
          </button>
        </div>

        <div className="filmstrip-meta-actions">
          {selectedPaths.size > 1 && (
            <span className="filmstrip-sel-badge tnum">已选 {selectedPaths.size} 张</span>
          )}
          <button type="button" className="btn btn-glass btn-xs" onClick={onSelectAll} title="全选胶片带照片 (Ctrl+A)">
            全选 ({images.length})
          </button>
          <button
            type="button"
            className="btn btn-glass btn-xs filmstrip-collapse-btn"
            aria-expanded={!collapsed}
            onClick={onToggleCollapse}
            title={collapsed ? "展开胶片带" : "收起胶片带以最大化画布"}
          >
            {collapsed ? <ChevronUp size={13} aria-hidden="true" /> : <ChevronDown size={13} aria-hidden="true" />}
            <span>{collapsed ? "展开胶片" : "收起"}</span>
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="strip-photos">
          {images.map((photo) => {
            const current = photo.path === currentPath;
            const selected = selectedPaths.has(photo.path);
            const { flag, rating } = getCulling(culling, photo.path);
            const history = histories[photo.path];
            const isEdited = Boolean(history && history.index > 0);
            return (
              <button
                type="button"
                key={photo.path}
                ref={current ? selectedRef : undefined}
                className={`strip-photo ${isEdited ? "is-edited" : ""}`}
                aria-current={current ? "true" : undefined}
                aria-pressed={selected}
                aria-label={photo.filename}
                title={`${photo.filename}${isEdited ? " · 已精修" : ""} · Ctrl 多选 · Shift 连选`}
                onClick={(event) => onSelect(photo.path, event)}
              >
                <div className="strip-thumbnail">
                  <PhotoThumbnail path={photo.path} edge={160} />
                  {isEdited && (
                    <span className="edited-badge" title="已调整参数" aria-label="已精修">
                      <Sparkles size={10} aria-hidden="true" />
                    </span>
                  )}
                  {rating > 0 && (
                    <span className="strip-rating-badge tnum" aria-label={`${rating} 星`}>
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
