import { tr } from "../../i18n";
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
    <div className="vc-bar" aria-label={tr("virtualCopiesStrip.virtualCopiesForThisPhotoA")}>
      <span className="vc-bar-title" title={tr("virtualCopiesStrip.virtualCopiesABStyles")}>
        <Layers size={11} aria-hidden="true" />
        <span className="pc-sr-only">{tr("virtualCopiesStrip.virtualCopiesAB")}</span>
        <span aria-hidden="true">{tr("virtualCopiesStrip.snapshot")}</span>
      </span>

      <div className="vc-pills" role="tablist" aria-label={tr("virtualCopiesStrip.switchVirtualCopies")}>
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
                  aria-label={tr("virtualCopiesStrip.renameVirtualCopy")}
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
                  aria-label={tr("virtualCopiesStrip.confirmRename")}
                  onMouseDown={(event) => event.preventDefault()}
                >
                  <Check size={11} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="vc-mini-action"
                  aria-label={tr("virtualCopiesStrip.cancelRename")}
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
                title={tr("virtualCopiesStrip.switchToDoubleClickToRename", { name: copy.name })}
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
                  aria-label={tr("virtualCopiesStrip.rename", { name: copy.name })}
                  title={tr("virtualCopiesStrip.renameCopy")}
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
                  aria-label={tr("aiModelCenterDialog.delete", { modelName: copy.name })}
                  title={tr("virtualCopiesStrip.deleteVirtualCopy")}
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
        title={tr("virtualCopiesStrip.createASettingsSnapshotWithoutDuplicating")}
        aria-label={tr("virtualCopiesStrip.newCopy")}
        onClick={onCreateVirtualCopy}
      >
        <Plus size={12} aria-hidden="true" />
      </button>
    </div>
  );
}
