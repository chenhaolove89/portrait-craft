import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { Check, Image as ImageIcon, MessageSquare, Star, X } from "lucide-react";
import { getPreviewUrl } from "../services/client";
import { filterLibrary, getCulling } from "../services/culling";
import type { CullFilter, CullingPatch, CullingState } from "../services/culling";
import type { SelectionModifiers } from "../services/photoSelection";
import type { FolderInspection } from "../types/api";

interface PhotoLibraryProps {
  images: FolderInspection["images"];
  currentPath: string;
  selectedPaths: ReadonlySet<string>;
  groupActions?: ReactNode;
  culling: CullingState;
  filter: CullFilter;
  onFilter: (filter: CullFilter) => void;
  onCull: (path: string, patch: CullingPatch) => void;
  onSelect: (path: string, modifiers: SelectionModifiers) => void;
  onEdit: (path: string) => void;
}

export function PhotoThumbnail({ path, edge = 320 }: { path: string; edge?: number }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [path]);
  if (failed) {
    return <div className="library-thumbnail-fallback"><ImageIcon size={25} /><span>无法预览</span></div>;
  }
  return <img src={getPreviewUrl(path, edge)} alt="" loading="lazy" onError={() => setFailed(true)} />;
}

export function PhotoLibrary({
  images, currentPath, selectedPaths, groupActions, culling, filter, onFilter, onCull, onSelect, onEdit,
}: PhotoLibraryProps) {
  const visible = filterLibrary(images, culling, filter);
  const kept = images.filter((image) => getCulling(culling, image.path).flag === "keep").length;
  const rejected = images.filter((image) => getCulling(culling, image.path).flag === "reject").length;
  return (
    <section className="photo-library" aria-label="照片图库">
      <header className="library-header">
        <h1>照片图库 <small>{visible.length === images.length ? images.length : `${visible.length} / ${images.length}`} 张</small></h1>
        <div className="library-summary"><span>保留 {kept}</span><span>淘汰 {rejected}</span>
          <select aria-label="筛选照片" value={filter} onChange={(event) => onFilter(event.target.value as CullFilter)}>
            <option value="all">全部照片</option><option value="unrated">未评级</option>
            <option value="keep">已保留</option><option value="reject">已淘汰</option>
            <option value="fourPlus">四星及以上</option><option value="five">五星</option>
          </select>
        </div>
      </header>
      {groupActions}
      {visible.length === 0 ? (
        <div className="library-empty"><ImageIcon size={28} /><p>{images.length ? "没有符合筛选条件的照片" : "从右侧载入照片文件夹"}</p></div>
      ) : (
        <div className="library-grid">
          {visible.map((image) => {
            const entry = getCulling(culling, image.path);
            const current = currentPath === image.path;
            const selected = selectedPaths.has(image.path);
            return (
              <article key={image.path} className={`library-card ${selected ? "selected" : ""} ${current ? "current" : ""} flag-${entry.flag}`}>
                <button type="button" className="library-thumbnail" aria-label={`选择 ${image.filename}`}
                  aria-pressed={selected} aria-current={current ? "true" : undefined}
                  onClick={(event) => onSelect(image.path, event)}
                  onDoubleClick={(event) => {
                    if (!event.ctrlKey && !event.metaKey && !event.shiftKey) onEdit(image.path);
                  }} title="Ctrl 多选 · Shift 连选 · 双击精修">
                  <PhotoThumbnail path={image.path} />
                  {image.is_raw && <span className="raw-badge">RAW</span>}
                  {entry.flag !== "none" && <span className={`flag-badge flag-${entry.flag}`}>
                    {entry.flag === "keep" ? <Check size={13} /> : <X size={13} />}
                  </span>}
                </button>
                <div className="library-filename" title={entry.comment || image.path}>{image.filename}
                  {entry.comment && <MessageSquare className="library-comment" size={12} aria-label={`客户意见：${entry.comment}`} />}</div>
                <div className="library-card-controls">
                  <div className="library-stars" role="group" aria-label={`${image.filename} 评级`}>
                    {([1, 2, 3, 4, 5] as const).map((rating) => (
                      <button key={rating} type="button" aria-label={`${image.filename} ${rating} 星`}
                        title={`${rating} 星，再点一次取消`}
                        aria-pressed={entry.rating === rating}
                        onClick={() => onCull(image.path, { rating: entry.rating === rating ? 0 : rating })}>
                        <Star size={12} fill={rating <= entry.rating ? "currentColor" : "none"} />
                      </button>
                    ))}
                  </div>
                  <div className="library-flags" role="group" aria-label={`${image.filename} 选片标记`}>
                    <button type="button" title="保留，再点一次取消" aria-label={`保留 ${image.filename}`}
                      aria-pressed={entry.flag === "keep"}
                      onClick={() => onCull(image.path, { flag: entry.flag === "keep" ? "none" : "keep" })}><Check size={13} /></button>
                    <button type="button" title="淘汰，再点一次取消" aria-label={`淘汰 ${image.filename}`}
                      aria-pressed={entry.flag === "reject"}
                      onClick={() => onCull(image.path, { flag: entry.flag === "reject" ? "none" : "reject" })}><X size={13} /></button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}