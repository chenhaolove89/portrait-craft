import { useEffect, useRef, useState } from "react";
import { ArrowRight } from "lucide-react";
import { SYNC_FIELDS } from "../services/recipeSync";
import type { SyncField } from "../services/recipeSync";

interface RecipeSyncDialogProps {
  sourceName: string;
  targetCount: number;
  onClose: () => void;
  onSync: (fields: SyncField[]) => void;
}

export function RecipeSyncDialog({ sourceName, targetCount, onClose, onSync }: RecipeSyncDialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [fields, setFields] = useState<SyncField[]>(["exposure", "skin"]);
  useEffect(() => {
    const node = dialog.current;
    node?.showModal();
    return () => node?.close();
  }, []);

  return (
    <dialog ref={dialog} className="recipe-sync-dialog" aria-labelledby="sync-title"
      onCancel={(event) => { event.preventDefault(); onClose(); }}>
      <form onSubmit={(event) => { event.preventDefault(); if (fields.length) onSync(fields); }}>
        <h2 id="sync-title">同步参数</h2>
        <div className="sync-destination">
          <strong title={sourceName}>{sourceName}</strong>
          <ArrowRight size={15} aria-hidden="true" />
          <span>{targetCount} 张目标照片</span>
        </div>
        <div className="sync-fields" role="group" aria-label="要同步的参数">
          {SYNC_FIELDS.map(([key, label]) => (
            <label key={key} className="inline-check">
              <input type="checkbox" checked={fields.includes(key)}
                onChange={(event) => {
                  const checked = event.target.checked;
                  setFields((current) => checked ? [...current, key] : current.filter((field) => field !== key));
                }} /> {label}
            </label>
          ))}
        </div>
        <div className="sync-dialog-actions">
          <button type="button" className="btn btn-secondary" onClick={onClose}>取消</button>
          <button type="submit" className="btn btn-primary" disabled={!fields.length || !targetCount}>
            同步到 {targetCount} 张
          </button>
        </div>
      </form>
    </dialog>
  );
}
