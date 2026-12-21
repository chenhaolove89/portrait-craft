import { useEffect, useRef, useState } from "react";
import { ArrowRight, CheckSquare, Sparkles, Upload, Users } from "lucide-react";
import { SYNC_CATEGORIES } from "../services/recipeSync";
import type { SyncField } from "../services/recipeSync";

export interface SyncRunOptions {
  matchFaceByIdentity: boolean;
  sessionToneConsistency: boolean;
}

interface RecipeSyncDialogProps {
  sourceName: string;
  targetCount: number;
  hasFaceEdits?: boolean;
  defaultSessionConsistency?: boolean;
  busy?: boolean;
  onClose: () => void;
  onSync: (fields: SyncField[], enqueueDelivery?: boolean, options?: SyncRunOptions) => void;
}

export function RecipeSyncDialog({
  sourceName,
  targetCount,
  hasFaceEdits = false,
  defaultSessionConsistency = false,
  busy = false,
  onClose,
  onSync,
}: RecipeSyncDialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const backdropPointerDownRef = useRef(false);
  const [fields, setFields] = useState<SyncField[]>([
    "presetBase",
    "skinAndWhitening",
    "wrinklesAndDetails",
    "colorAndRegions",
  ]);
  const [matchFaceByIdentity, setMatchFaceByIdentity] = useState(true);
  const [sessionToneConsistency, setSessionToneConsistency] = useState(defaultSessionConsistency);

  useEffect(() => {
    const node = dialog.current;
    if (!node) return;
    if (!node.open) {
      try {
        node.showModal?.();
      } catch {
        node.setAttribute("open", "true");
      }
    }
  }, []);

  const isPointerOutsideDialog = (event: React.PointerEvent<HTMLDialogElement>): boolean => {
    if (event.target !== event.currentTarget) return false;
    const rect = event.currentTarget.getBoundingClientRect();
    return (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    );
  };

  const allSelected = SYNC_CATEGORIES.every(([key]) => fields.includes(key));
  const canSubmit = !busy && (fields.length > 0 || (matchFaceByIdentity && hasFaceEdits)) && targetCount > 0;
  const runOptions: SyncRunOptions = { matchFaceByIdentity, sessionToneConsistency };

  return (
    <dialog
      ref={dialog}
      className="recipe-sync-dialog pc-glass-dialog"
      aria-labelledby="sync-title"
      {...({ closedby: busy ? "none" : "any" } as Record<string, unknown>)}
      onPointerDown={(event) => {
        backdropPointerDownRef.current = !busy && isPointerOutsideDialog(event);
      }}
      onPointerUp={(event) => {
        const shouldClose = backdropPointerDownRef.current && !busy && isPointerOutsideDialog(event);
        backdropPointerDownRef.current = false;
        if (shouldClose) onClose();
      }}
      onPointerCancel={() => {
        backdropPointerDownRef.current = false;
      }}
      onKeyDown={(event) => event.stopPropagation()}
      onCancel={(event) => { event.preventDefault(); if (!busy) onClose(); }}
      onClose={(event) => {
        if (event.currentTarget.open) return;
        if (busy) {
          const node = event.currentTarget;
          try {
            node.showModal?.();
          } catch {
            node.setAttribute("open", "true");
          }
          return;
        }
        onClose();
      }}
    >
      <form onSubmit={(event) => { event.preventDefault(); if (canSubmit) onSync(fields, false, runOptions); }}>
        <div className="sync-dialog-header">
          <h1 id="sync-title">批量同步参数</h1>
          <button
            type="button"
            className="link-btn"
            disabled={busy}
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
                  disabled={busy}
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

        <div className="sync-identity-options" role="group" aria-label="跨图身份与肤色一致性">
          <label className="sync-category-item sync-identity-item">
            <input
              type="checkbox"
              disabled={busy}
              checked={matchFaceByIdentity}
              onChange={(event) => setMatchFaceByIdentity(event.target.checked)}
            />
            <span className="sync-category-copy">
              <strong><Users size={13} aria-hidden="true" /> 按人物身份匹配单人参数</strong>
              <small>
                {hasFaceEdits
                  ? "按脸部身份向量聚类匹配（多人站位互换也不错位套用单人参数）。"
                  : "当前照片未设单人覆盖；开启后将在存在单人微调时自动按身份匹配。"}
              </small>
            </span>
          </label>
          <label className="sync-category-item sync-identity-item">
            <input
              type="checkbox"
              disabled={busy}
              checked={sessionToneConsistency}
              onChange={(event) => setSessionToneConsistency(event.target.checked)}
            />
            <span className="sync-category-copy">
              <strong><Sparkles size={13} aria-hidden="true" /> 同场次肤色一致</strong>
              <small>批量导出时统计整组同人目标 L* / ITA°，温和拉齐逆光或闪光肤色偏差。</small>
            </span>
          </label>
        </div>

        <div className="sync-dialog-actions">
          <button type="button" className="btn btn-glass" disabled={busy} onClick={onClose}>取消</button>
          <button type="submit" className="btn btn-glass" disabled={!canSubmit}>
            {busy ? "正在匹配人物…" : `同步到 ${targetCount} 张`}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!canSubmit}
            onClick={() => { if (canSubmit) onSync(fields, true, runOptions); }}
          >
            <Upload size={14} aria-hidden="true" /> {busy ? "正在处理…" : "同步并送入批量导出"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
