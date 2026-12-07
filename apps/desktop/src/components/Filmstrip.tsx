import { useEffect, useRef } from "react";
import { Check, ChevronLeft, ChevronRight, X } from "lucide-react";
import { getCulling } from "../services/culling";
import type { CullingState } from "../services/culling";
import type { SelectionModifiers } from "../services/photoSelection";
import type { FolderInspection } from "../types/api";
import { PhotoThumbnail } from "./PhotoLibrary";

interface FilmstripProps {
  images: FolderInspection["images"];
  currentPath: string;
  selectedPaths: ReadonlySet<string>;
  culling: CullingState;
  onSelect: (path: string, modifiers: SelectionModifiers) => void;
  onNavigate: (path: string) => void;
}

export function Filmstrip({ images, currentPath, selectedPaths, culling, onSelect, onNavigate }: FilmstripProps) {
  const selectedRef = useRef<HTMLButtonElement>(null);
  const index = images.findIndex((photo) => photo.path === currentPath);
  const previous = images[index < 0 ? images.length - 1 : index - 1];
  const next = images[index + 1];

  useEffect(() => {
    selectedRef.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [index, currentPath]);

  if (images.length < 1) return null;
  return (
    <div className="workbench-filmstrip" aria-label="底部照片列表">
      <div className="filmstrip-controls">
        <button type="button" className="btn btn-secondary btn-icon" title="上一张" aria-label="上一张"
          disabled={!previous} onClick={() => previous && onNavigate(previous.path)}><ChevronLeft size={17} /></button>
        <span aria-live="polite">{index < 0 ? images.length : `${index + 1} / ${images.length}`}</span>
        <button type="button" className="btn btn-secondary btn-icon" title="下一张" aria-label="下一张"
          disabled={!next} onClick={() => next && onNavigate(next.path)}><ChevronRight size={17} /></button>
      </div>
      <div className="strip-photos">
        {images.map((photo) => {
          const current = photo.path === currentPath;
          const selected = selectedPaths.has(photo.path);
          const { flag } = getCulling(culling, photo.path);
          return (
            <button type="button" key={photo.path} ref={current ? selectedRef : undefined}
              className="strip-photo" aria-current={current ? "true" : undefined} aria-pressed={selected}
              aria-label={photo.filename} title={`${photo.filename} · Ctrl 多选 · Shift 连选`}
              onClick={(event) => onSelect(photo.path, event)}>
              <div className="strip-thumbnail">
                <PhotoThumbnail path={photo.path} edge={160} />
                {flag !== "none" && <span className={`flag-badge flag-${flag}`}>
                  {flag === "keep" ? <Check size={11} /> : <X size={11} />}
                </span>}
              </div>
              <span>{photo.filename}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
