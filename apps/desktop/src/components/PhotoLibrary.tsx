import { useEffect, useState } from "react";
import { Check, Image as ImageIcon, MessageSquare, Star, X } from "lucide-react";
import { DeliveryPanel } from "./DeliveryPanel";
import type { DeliveryPanelProps } from "./DeliveryPanel";
import { TetherPanel } from "./TetherPanel";
import type { TetherPanelProps } from "./TetherPanel";
import { getPreviewUrl } from "../services/client";
import { filterLibrary, getCulling } from "../services/culling";
import type { CullFilter, CullingPatch, CullingState } from "../services/culling";
import type { FolderInspection } from "../types/api";

interface PhotoLibraryProps {
  images: FolderInspection["images"];
  selectedPath: string;
  culling: CullingState;
  filter: CullFilter;
  onFilter: (filter: CullFilter) => void;
  onCull: (path: string, patch: CullingPatch) => void;
  onSelect: (path: string) => void;
  delivery: Omit<DeliveryPanelProps, "images" | "culling">;
  tether: TetherPanelProps;
}

function Thumbnail({ path, filename }: { path: string; filename: string }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [path]);
  if (failed) {
    return <div className="library-thumbnail-fallback"><ImageIcon size={25} /><span>Preview unavailable</span></div>;
  }
  return <img src={getPreviewUrl(path, 320)} alt={filename} loading="lazy" onError={() => setFailed(true)} />;
}

export function PhotoLibrary({
  images, selectedPath, culling, filter, onFilter, onCull, onSelect, delivery, tether,
}: PhotoLibraryProps) {
  const visible = filterLibrary(images, culling, filter);
  const kept = images.filter((image) => getCulling(culling, image.path).flag === "keep").length;
  const rejected = images.filter((image) => getCulling(culling, image.path).flag === "reject").length;
  return (
    <section className="photo-library" aria-label="Photo library">
      <header className="library-header">
        <div className="section-label">Library <span className="library-count">{visible.length} / {images.length}</span></div>
        <div className="library-summary"><span>{kept} kept</span><span>{rejected} rejected</span>
          <select aria-label="Library filter" value={filter} onChange={(event) => onFilter(event.target.value as CullFilter)}>
            <option value="all">All photos</option><option value="unrated">Unrated</option>
            <option value="keep">Kept</option><option value="reject">Rejected</option>
            <option value="fourPlus">4 stars & up</option><option value="five">5 stars</option>
          </select>
        </div>
      </header>
      {visible.length === 0 ? (
        <div className="library-empty">No photos match this filter. Your ratings and source files are unchanged.</div>
      ) : (
        <div className="library-grid">
          {visible.map((image) => {
            const entry = getCulling(culling, image.path);
            return (
              <article key={image.path} className={`library-card ${selectedPath === image.path ? "selected" : ""} flag-${entry.flag}`}>
                <button type="button" className="library-thumbnail" onClick={() => onSelect(image.path)} title={`Edit ${image.filename}`}>
                  <Thumbnail path={image.path} filename={image.filename} />
                  {image.is_raw && <span className="raw-badge">RAW</span>}
                  {entry.flag !== "none" && <span className={`flag-badge flag-${entry.flag}`}>
                    {entry.flag === "keep" ? <Check size={13} /> : <X size={13} />}
                  </span>}
                </button>
                <div className="library-filename" title={entry.comment || image.path}>{image.filename}
                  {entry.comment && <MessageSquare className="library-comment" size={12} aria-label={`客户意见：${entry.comment}`} />}</div>
                <div className="library-card-controls">
                  <div className="library-stars" role="group" aria-label={`Rating for ${image.filename}`}>
                    {([1, 2, 3, 4, 5] as const).map((rating) => (
                      <button key={rating} type="button" aria-label={`${image.filename}: ${rating} stars`}
                        title={`${rating} stars; click again to clear`}
                        aria-pressed={entry.rating === rating}
                        onClick={() => onCull(image.path, { rating: entry.rating === rating ? 0 : rating })}>
                        <Star size={12} fill={rating <= entry.rating ? "currentColor" : "none"} />
                      </button>
                    ))}
                  </div>
                  <div className="library-flags" role="group" aria-label={`Selection for ${image.filename}`}>
                    <button type="button" title="Keep; click again to clear" aria-label={`Keep ${image.filename}`}
                      aria-pressed={entry.flag === "keep"}
                      onClick={() => onCull(image.path, { flag: entry.flag === "keep" ? "none" : "keep" })}><Check size={13} /></button>
                    <button type="button" title="Reject; click again to clear" aria-label={`Reject ${image.filename}`}
                      aria-pressed={entry.flag === "reject"}
                      onClick={() => onCull(image.path, { flag: entry.flag === "reject" ? "none" : "reject" })}><X size={13} /></button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
      <DeliveryPanel images={images} culling={culling} {...delivery} />
      <TetherPanel {...tether} />
    </section>
  );
}
