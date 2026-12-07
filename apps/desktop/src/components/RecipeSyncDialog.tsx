import { useEffect, useRef, useState } from "react";
import { ArrowRight, CheckSquare, Upload } from "lucide-react";
import { SYNC_CATEGORIES } from "../services/recipeSync";
import type { SyncField } from "../services/recipeSync";

interface RecipeSyncDialogProps {
  sourceName: string;
  targetCount: number;
  onClose: () => void;
  onSync: (fields: SyncField[], enqueueDelivery?: boolean) => void;
}

export function RecipeSyncDialog({ sourceName, targetCount, onClose, onSync }: RecipeSyncDialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [fields, setFields] = useState<SyncField[]>([
    "presetBase",
    "skinAndWhitening",
    "wrinklesAndDetails",
    "colorAndRegions",
  ]);
  useEffect(() => {
    const node = dialog.current;
    node?.showModal();
    return () => node?.close();
  }, []);

  const allSelected = SYNC_CATEGORIES.every(([key]) => fields.includes(key));

  return (
    <dialog
      ref={dialog}
      className="recipe-sync-dialog"
      aria-labelledby="sync-title"
      {...({ closedby: "any" } as Record<string, unknown>)}
      onCancel={(event) => { event.preventDefault(); onClose(); }}
    >
      <form onSubmit={(event) => { event.preventDefault(); if (fields.length) onSync(fields, false); }}>
        <div className="sync-dialog-header">
          <h1 id="sync-title">批量同步参数</h1>
          <button
            type="button"
            className="link-btn"
            onClick={() => setFields(allSelected ? [] : SYNC_CATEGORIES.map(([key]) => key))}
          >
            <CheckSquare size={13} /> {allSelected ? "全部取消" : "全选类别"}
          </button>
        </div>

        <div className="sync-destination">
          <strong title={sourceName}>{sourceName}</strong>
          <ArrowRight size={15} aria-hidden="true" />
          <span>应用到 {targetCount} 张选中照片</span>
        </div>

        <div className="sync-fields sync-category-list" role="group" aria-label="要同步的参数类别">
          {SYNC_CATEGORIES.map(([key, label, hint]) => {
            const checked = fields.includes(key);
            return (
              <label key={key} className="sync-category-item">
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={(event) => {
                    const isChecked = event.target.checked;
                    setFields((current) => isChecked ? [...current, key] : current.filter((field) => field !== key));
                  }}
                />
                <span className="sync-category-copy">
                  <strong>{label}</strong>
                  <small>{hint}</small>
                </span>
              </label>
            );
          })}
        </div>

        <div className="sync-dialog-actions">
          <button type="button" className="btn btn-secondary" onClick={onClose}>取消</button>
          <button type="submit" className="btn btn-secondary" disabled={!fields.length || !targetCount}>
            同步到 {targetCount} 张
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!fields.length || !targetCount}
            onClick={() => { if (fields.length) onSync(fields, true); }}
          >
            <Upload size={14} /> 同步并送入批量导出
          </button>
        </div>
      </form>
    </dialog>
  );
}
