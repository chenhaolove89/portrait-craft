import { useEffect, useState } from "react";
import { Check, Layers, Pencil, Plus, Trash2, X } from "lucide-react";
import type { VirtualCopy } from "../../services/virtualCopies";

interface VirtualCopiesStripProps {
  inputPath?: string;
  virtualCopies: VirtualCopy[];
  activeVirtualCopyId?: string;
  onCreateVirtualCopy: () => void;
  onSelectVirtualCopy: (copyId: string) => void;
  onRenameVirtualCopy?: (copyId: string, name: string) => void;
  onDeleteVirtualCopy?: (copyId: string) => void;
}

export function VirtualCopiesStrip({
  inputPath,
  virtualCopies,
  activeVirtualCopyId,
  onCreateVirtualCopy,
  onSelectVirtualCopy,
  onRenameVirtualCopy,
  onDeleteVirtualCopy,
}: VirtualCopiesStripProps) {
  const [editingCopyId, setEditingCopyId] = useState<string | null>(null);
  const [editingCopyName, setEditingCopyName] = useState("");

  useEffect(() => {
    setEditingCopyId(null);
  }, [inputPath]);

  const commitRename = (copyId: string) => {
    const trimmed = editingCopyName.trim();
    if (trimmed) {
      onRenameVirtualCopy?.(copyId, trimmed);
    }
    setEditingCopyId(null);
  };

  if (virtualCopies.length === 0) return null;

  return (
    <div className="vc-bar" aria-label="同图虚拟副本（A/B 风格快照）">
      <span className="vc-bar-title" title="同图虚拟副本 (A/B 风格快照)">
        <Layers size={11} aria-hidden="true" />
        <span className="pc-sr-only">虚拟副本 (A/B)</span>
        <span aria-hidden="true">快照</span>
      </span>

      <div className="vc-pills" role="tablist" aria-label="虚拟副本切换条">
        {virtualCopies.map((copy) => {
          const isActive = copy.id === activeVirtualCopyId;
          const isEditing = editingCopyId === copy.id;
          if (isEditing) {
            return (
              <form
                key={copy.id}
                className="vc-rename-form"
                onSubmit={(event) => {
                  event.preventDefault();
                  commitRename(copy.id);
                }}
              >
                <input
                  type="text"
                  aria-label="重命名虚拟副本"
                  value={editingCopyName}
                  maxLength={48}
                  autoFocus
                  onChange={(event) => setEditingCopyName(event.target.value)}
                  onBlur={() => commitRename(copy.id)}
                  onKeyDown={(event) => {
                    if (event.key === "Escape") {
                      event.stopPropagation();
                      setEditingCopyId(null);
                    }
                  }}
                />
                <button
                  type="submit"
                  className="vc-mini-action"
                  aria-label="确认重命名"
                  onMouseDown={(event) => event.preventDefault()}
                >
                  <Check size={11} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="vc-mini-action"
                  aria-label="取消重命名"
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => setEditingCopyId(null)}
                >
                  <X size={11} aria-hidden="true" />
                </button>
              </form>
            );
          }

          return (
            <div
              key={copy.id}
              className={`vc-pill ${isActive ? "is-active" : ""}`}
              role="tab"
              aria-selected={isActive}
            >
              <button
                type="button"
                className="vc-pill-label"
                title={`切换到「${copy.name}」· 双击重命名`}
                onClick={() => {
                  if (!isActive) onSelectVirtualCopy(copy.id);
                }}
                onDoubleClick={() => {
                  setEditingCopyId(copy.id);
                  setEditingCopyName(copy.name);
                }}
              >
                {copy.name}
              </button>
              {isActive && onRenameVirtualCopy && (
                <button
                  type="button"
                  className="vc-mini-action"
                  aria-label={`重命名 ${copy.name}`}
                  title="重命名副本"
                  onClick={(event) => {
                    event.stopPropagation();
                    setEditingCopyId(copy.id);
                    setEditingCopyName(copy.name);
                  }}
                >
                  <Pencil size={10} aria-hidden="true" />
                </button>
              )}
              {virtualCopies.length > 1 && onDeleteVirtualCopy && (
                <button
                  type="button"
                  className="vc-mini-action is-danger"
                  aria-label={`删除 ${copy.name}`}
                  title="删除虚拟副本"
                  onClick={(event) => {
                    event.stopPropagation();
                    onDeleteVirtualCopy(copy.id);
                  }}
                >
                  <Trash2 size={10} aria-hidden="true" />
                </button>
              )}
            </div>
          );
        })}
      </div>

      <button
        type="button"
        className="vc-add-icon-btn"
        disabled={virtualCopies.length >= 12}
        title="以当前手调参数派生轻量虚拟副本（绝不复制原片文件）"
        aria-label="新建副本"
        onClick={onCreateVirtualCopy}
      >
        <Plus size={12} aria-hidden="true" />
      </button>
    </div>
  );
}
